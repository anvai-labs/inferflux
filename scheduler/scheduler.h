#pragma once

#include "model/tokenizer/simple_tokenizer.h"
#include "runtime/backends/cpu/cpu_backend.h"
#include "runtime/backends/llama/llama_cpp_backend.h"
#include "runtime/disaggregated/kv_channel.h"
#include "runtime/kv_cache/paged_kv_cache.h"
#include "runtime/logprob.h"
#include "runtime/prefix_cache/prompt_checkpoint.h"
#include "runtime/prefix_cache/radix_prefix_cache.h"
#include "runtime/scheduler/sequence_slot_manager.h"
#include "runtime/speculative/speculative_decoder.h"
#include "scheduler/batch_selection_policy.h"
#include "scheduler/fairness_controller.h"
#include "scheduler/model_router.h"
#include "scheduler/model_selection.h"
#include "scheduler/request_batch.h"
#include "scheduler/session_handle_manager.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace inferflux {

class BatchExecutor;
class MetricsRegistry;

enum class SchedulerBatchPolicy {
  kPriorityAge,
  kLpmPriority,
  kThroughputBalanced,
};

std::string SchedulerBatchPolicyToString(SchedulerBatchPolicy policy);
bool IsSchedulerBatchPolicyValue(const std::string &value);
SchedulerBatchPolicy ParseSchedulerBatchPolicy(
    const std::string &value,
    SchedulerBatchPolicy default_policy = SchedulerBatchPolicy::kPriorityAge);

// Disaggregated prefill/decode configuration (§2.5).
struct DisaggregatedConfig {
  int prefill_pool_size{0}; // 0 = unified
  int decode_pool_size{0};  // 0 = unified
  std::shared_ptr<disaggregated::IKVTransport> kv_transport;
  // Maximum number of kv_transport enqueue rejections tolerated before failing
  // the request with a deterministic distributed-overload error.
  int kv_enqueue_max_retries{3};
};

// Scheduler: handles request queuing, batch selection, and fairness.
class Scheduler {
#ifdef INFERFLUX_TESTING
  friend class SchedulerTestAccess;
#endif
public:
  struct Config {
    struct SessionHandleConfig {
      bool enabled{false};
      int ttl_ms{300000};
      int max_sessions{1024};
    };

    // Default batch limits optimized for concurrent throughput.
    // max_batch_size=32 allows GPU to process more concurrent requests without
    // queueing.
    Config()
        : max_batch_size(32), max_batch_tokens(16384), min_batch_size(1),
          batch_accumulation_ms(2) {}
    int max_batch_size;
    int max_batch_tokens;
    int min_batch_size; // Preferred batch target during accumulation windows
    int batch_accumulation_ms; // Max wait time after first work item arrives
    SchedulerBatchPolicy batch_policy{SchedulerBatchPolicy::kPriorityAge};
    int decode_burst_tokens{0};
    bool decode_refill{false};
    bool interleave_refill_prefill{false};
    bool batch_refill_prefill{false};
    // Maximum later prompt admissions while this request decodes. Zero is
    // unlimited.
    int max_decode_refill_requests{0};
    // Positive values allow one replacement per N completed decode steps.
    int min_decode_steps_per_refill{0};
    int chunked_prefill_tokens{512};
    double mixed_prefill_budget_ratio{1.0};
    SessionHandleConfig session_handles{};
    std::size_t prefix_checkpoint_mib{0};
    bool adaptive_prefix_retention{false};
    // Optional metrics registry for dependency injection.
    // nullptr (default) falls back to GlobalMetrics().
    MetricsRegistry *metrics{nullptr};
  };

  explicit Scheduler(
      SimpleTokenizer &tokenizer, std::shared_ptr<CPUDeviceContext> device,
      std::shared_ptr<PagedKVCache> cache, std::shared_ptr<ModelRouter> router,
      std::shared_ptr<SpeculativeDecoder> speculative_decoder = nullptr,
      std::shared_ptr<RadixPrefixCache> prefix_cache = nullptr,
      const FairnessConfig &fairness_config = {},
      const DisaggregatedConfig &disagg_config = {},
      const ModelSelectionOptions &model_selection_options =
          ModelSelectionOptions{/*allow_capability_fallback_for_default=*/true,
                                /*require_ready_backend=*/true},
      Config config = Config());
  ~Scheduler();

  // Non-blocking admission: adds request to queue and returns a future result.
  std::future<InferenceResult> Generate(InferenceRequest request);
  std::future<InferenceResult> Embed(InferenceRequest request);

  // Update fairness policy at runtime.
  void UpdateFairnessConfig(const FairnessConfig &config);
  void UpdateModelSelectionOptions(const ModelSelectionOptions &options);
  ModelSelectionOptions ModelSelectionOptionsSnapshot() const;

  // Status accessors.
  int QueueDepth() const;
  int LiveDecodeWorkers() const;
  int ConfiguredDecodeWorkers() const {
    return disagg_config_.decode_pool_size;
  }
  bool HasKVTransport() const { return disagg_config_.kv_transport != nullptr; }
  SchedulerBatchPolicy BatchPolicy() const { return config_.batch_policy; }
  int DecodeBurstTokens() const { return config_.decode_burst_tokens; }
  int ChunkedPrefillTokens() const { return config_.chunked_prefill_tokens; }
  double MixedPrefillBudgetRatio() const {
    return config_.mixed_prefill_budget_ratio;
  }
  ModelRouter *Router() const { return router_.get(); }
  RadixPrefixCache *PrefixCache() const { return prefix_cache_.get(); }
  PagedKVCache *Cache() const { return cache_.get(); }
  bool SessionHandlesEnabled() const { return config_.session_handles.enabled; }
  bool PrefixReuseEnabled() const;
  PrefixPolicyStatus PrefixCacheStatus() const;

  // Sequence slot allocator for §2.5 phased prefill/decode.
  // Slots are borrowed during Prefill() and returned after full request
  // completion. AllocSeqSlot() is called from worker/decode loops.
  // FreeSeqSlot() may also be called from DecodeWorkerLoop or RadixPrefixCache
  // eviction — callers must hold queue_mutex_ when calling from a
  // non-worker-loop context. retired_sequence_ids, when non-null, collects
  // the radix donor sequences retired to satisfy this allocation so callers
  // can tell a bystander eviction from the loss of their matched donor.
  int AllocSeqSlot(int64_t request_id = -1, uint64_t *generation_out = nullptr,
                   int sequence_capacity = 0, int *evicted_sequences = nullptr,
                   std::vector<int> *retired_sequence_ids = nullptr,
                   const BackendInterface *backend = nullptr);
  void FreeSeqSlot(int slot, uint64_t generation = 0,
                   std::shared_ptr<LlamaCppBackend> backend = nullptr);

  // Sequence slot manager for universal KV cache slot tracking.
  scheduler::SequenceSlotManager *SlotManager() { return slot_manager_.get(); }
  const scheduler::SequenceSlotManager *SlotManager() const {
    return slot_manager_.get();
  }

  // PendingRequest and BatchSelection are implementation details exposed
  // under INFERFLUX_TESTING to enable friend-class test access without the
  // `#define private public` hack.
#ifdef INFERFLUX_TESTING
public:
#else
private:
#endif
  struct PendingRequest {
    InferenceRequest inference;
    std::promise<InferenceResult> promise;
    // True until the promise is satisfied; guards double set_value when a
    // dying worker loop drains the queues (FailAllQueuedLocked).
    bool promise_valid{true};
    // Cold full batches can displace the entire prefix cache on admission.
    bool allow_prefix_donation{true};
    std::size_t refill_requests_seen{0};
    std::chrono::steady_clock::time_point enqueue_time;
    int priority{0};
    int priority_level{0};
    uint64_t sequence{0};
    std::shared_ptr<LlamaCppBackend> resolved_backend;
  };

  struct BatchSelection {
    RequestBatch batch;
    std::vector<std::shared_ptr<PendingRequest>> pending;
    std::size_t total_tokens{0};
  };

private:
  void WorkerLoop();
  void ProcessBatch(BatchSelection selection);
  using PendingList = std::vector<std::shared_ptr<PendingRequest>>;
  struct StandalonePrefill;
  void FinishStandalonePrefill(StandalonePrefill &row,
                               PrefillResult result = {});
  void RunRefillPrefills(std::vector<StandalonePrefill> &rows);
  PendingList PrepareBatch(BatchSelection selection, std::size_t active);
  // Returns true once a selection has consumed a refill opportunity.
  bool RefillLocalBatch(std::vector<InferenceRequest *> &rows,
                        PendingList &owners, PendingList &deferred,
                        const std::shared_ptr<LlamaCppBackend> &backend);
  void
  CompleteLocalRequest(const std::shared_ptr<PendingRequest> &pending,
                       InferenceResult result,
                       std::vector<std::shared_ptr<PendingRequest>> &requeue);
  void DecodeWorkerLoop();
  void StartDecodeWorkers();
  void StopDecodeWorkers();
  void ApplyFairness(BatchSelection *selection);
  void FailAllQueuedLocked();
  void UpdateQueueDepthLocked() const;
  void
  ResolveBackends(const std::vector<std::shared_ptr<PendingRequest>> &batch);
  void ReleaseStaleSequenceLease(int slot, uint64_t generation);
  bool RequestUsesSessionHandle(const InferenceRequest &request) const;
  void ReleaseSessionState(const scheduler::SessionHandleState &state,
                           std::shared_ptr<LlamaCppBackend> backend_hint);
  void FinalizeSessionLease(PendingRequest *pending, bool commit_state);
  // Release a finished request's session lease OR its paged-block reference,
  // sequence slot, and sequence lease. Callers own the queue mutex decision
  // (decode-worker sites hold queue_mutex_; ProcessBatch sites must not).
  void ReleasePendingRequestResources(PendingRequest *pending,
                                      bool lease_success);
  bool BackendUsesSplitDecodeWorkers(
      const std::shared_ptr<LlamaCppBackend> &backend) const;
  bool CanAppendToStickyStepBatchLocked(
      const std::shared_ptr<PendingRequest> &pending,
      const std::shared_ptr<LlamaCppBackend> &sticky_step_backend) const;
  std::size_t AppendCompatiblePendingDecodeLocked(
      std::vector<std::shared_ptr<PendingRequest>> *batch,
      const std::shared_ptr<LlamaCppBackend> &sticky_step_backend,
      std::size_t max_batch_size);
  std::size_t CountCompatiblePendingDecodeLocked(
      const std::shared_ptr<LlamaCppBackend> &sticky_step_backend) const;
  void PollDeferredSequenceRetirements();
  void RefreshNativeKvMemoryMetrics() const;
  void SyncSequenceSlotProgress(const InferenceRequest &request) const;

  struct DeferredSequenceRetirement {
    std::shared_ptr<LlamaCppBackend> backend;
    scheduler::SequenceLease lease;
    SequenceReleaseFence fence;
    std::chrono::steady_clock::time_point retired_at;
  };

  struct RefillBudget {
    std::size_t slots;
    std::size_t reserved_tokens;
    const std::string &model;
  };
  BatchSelection BuildBatchLocked(const RefillBudget *refill = nullptr);

  // Restore queued requests that already carry host handles.
  bool TrySwapIn(InferenceRequest &inf);

  SimpleTokenizer &tokenizer_;
  std::shared_ptr<CPUDeviceContext> device_;
  std::shared_ptr<PagedKVCache> cache_;
  std::shared_ptr<ModelRouter> router_;
  std::shared_ptr<SpeculativeDecoder> speculative_decoder_;
  std::shared_ptr<RadixPrefixCache> prefix_cache_;
  std::vector<std::shared_ptr<PendingRequest>> pending_prefill_;
  std::vector<std::shared_ptr<PendingRequest>> pending_decode_;
  // Split-decode requests registered before their transport packet can become
  // visible. Decode workers use this registry only for packet matching; a
  // request enters pending_decode_ after Enqueue() succeeds.
  std::vector<std::shared_ptr<PendingRequest>> publishing_decode_;

  // Lock ordering (acquire in this order to prevent deadlock):
  //   1. queue_mutex_
  //   2. model_selection_options_mutex_  (never co-held with queue_mutex_)
  //   3. deferred_sequence_retirements_mutex_
  //   4. eviction_mutex_
  // Cross-component: HttpServer locks are never held when calling Scheduler.
  mutable std::mutex queue_mutex_;
  // Prefill and decode workers have disjoint wake predicates. Separate
  // condition variables prevent a notification intended for one pool from
  // waking the other pool and leaving the eligible worker asleep.
  std::condition_variable prefill_cv_;
  std::condition_variable decode_cv_;
  std::thread worker_;
  std::vector<std::thread> decode_workers_;
  bool use_decode_workers_{false};
  std::atomic<bool> stop_{false};
  // The executor borrows the same slot pool for standalone generation.
  std::unique_ptr<scheduler::SequenceSlotManager> slot_manager_;
  std::unique_ptr<BatchExecutor> executor_;
  std::atomic<uint64_t> next_batch_id_{0};
  std::atomic<uint64_t> next_sequence_{0};
  FairnessController fairness_controller_;
  FairnessConfig fairness_config_;
  DisaggregatedConfig disagg_config_;
  Config config_;
  PromptCheckpointCache checkpoints_;
  std::unique_ptr<IBatchSelectionPolicy> batch_policy_;
  MetricsRegistry *metrics_; // Non-owning; defaults to &GlobalMetrics().
  mutable std::mutex model_selection_options_mutex_;
  ModelSelectionOptions model_selection_options_;

  std::atomic<int> live_decode_workers_{
      0}; // live thread count; 0 = no pool or all exited

  std::mutex deferred_sequence_retirements_mutex_;
  std::vector<DeferredSequenceRetirement> deferred_sequence_retirements_;
  std::unique_ptr<scheduler::SessionHandleManager> session_handle_manager_;
  std::thread eviction_thread_;
  std::atomic<bool> eviction_running_{false};
  std::mutex eviction_mutex_;
  std::condition_variable eviction_cv_;
  void EvictionWorkerLoop();
};

} // namespace inferflux
