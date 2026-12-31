#include <catch2/catch_amalgamated.hpp>

#include "runtime/backends/llama/llama_cpp_backend.h"
#include "runtime/disaggregated/kv_channel.h"
#include "runtime/execution/batch_executor.h"
#include "runtime/prefix_cache/radix_prefix_cache.h"
#include "scheduler/fairness_controller.h"
#include "scheduler/request_requeue.h"
#include "scheduler/scheduler.h"
#include "scheduler/single_model_router.h"
#include "server/metrics/metrics.h"
#include "support/scheduler_test_access.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <thread>
#include <unordered_map>

using namespace inferflux;

namespace {

int64_t ReadBatchTokenBudgetSkipsTotal() {
  const std::string output = GlobalMetrics().RenderPrometheus();
  const std::string key =
      "inferflux_scheduler_batch_token_budget_skips_total{backend=\"cpu\"} ";
  auto pos = output.find(key);
  if (pos == std::string::npos) {
    return 0;
  }
  pos += key.size();
  auto line_end = output.find('\n', pos);
  const std::string value = output.substr(
      pos, line_end == std::string::npos ? std::string::npos : line_end - pos);
  try {
    return std::stoll(value);
  } catch (const std::exception &) {
    return 0;
  }
}

int64_t ReadDisaggTicketStageTotal(const std::string &stage) {
  const std::string output = GlobalMetrics().RenderPrometheus();
  const std::string key = "inferflux_disagg_kv_tickets_total{backend=\"cpu\","
                          "stage=\"" +
                          stage + "\"} ";
  auto pos = output.find(key);
  if (pos == std::string::npos) {
    return 0;
  }
  pos += key.size();
  auto line_end = output.find('\n', pos);
  const std::string value = output.substr(
      pos, line_end == std::string::npos ? std::string::npos : line_end - pos);
  try {
    return std::stoll(value);
  } catch (const std::exception &) {
    return 0;
  }
}

int64_t ReadScalarMetric(const std::string &key) {
  const std::string output = GlobalMetrics().RenderPrometheus();
  std::istringstream stream(output);
  std::string line;
  while (std::getline(stream, line)) {
    if (line.rfind(key, 0) != 0) {
      continue;
    }
    const std::string value = line.substr(key.size());
    try {
      return std::stoll(value);
    } catch (const std::exception &) {
      return 0;
    }
  }
  return 0;
}

bool WaitForCondition(
    const std::function<bool()> &predicate,
    std::chrono::milliseconds timeout = std::chrono::milliseconds(1000)) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  while (std::chrono::steady_clock::now() < deadline) {
    if (predicate()) {
      return true;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  return predicate();
}

class ReadyStubBackend : public LlamaCppBackend {
public:
  explicit ReadyStubBackend(std::string output) : output_(std::move(output)) {}

  std::string Name() const override { return "inferflux_cuda"; }

  bool LoadModel(const std::filesystem::path &,
                 const LlamaBackendConfig &) override {
    return true;
  }

  bool IsReady() const override { return true; }
  bool SupportsSplitPrefillDecodeHandoff() const override { return true; }

  PrefillResult Prefill(const std::string &, int) override {
    PrefillResult out;
    out.n_past = 1;
    out.ok = true;
    return out;
  }

  PrefillResult PrefillPartial(const std::string &, int,
                               int n_past_start) override {
    PrefillResult out;
    out.n_past = n_past_start + 1;
    out.ok = true;
    return out;
  }

  std::string
  Decode(int, int, int,
         const std::function<bool(const std::string &, const TokenLogprob *)>
             &on_chunk,
         const std::function<bool()> &, int,
         std::vector<TokenLogprob> *out_logprobs, int,
         const std::vector<std::string> &, int * = nullptr) override {
    if (out_logprobs) {
      TokenLogprob lp;
      lp.token = output_;
      lp.logprob = -0.1f;
      out_logprobs->push_back(lp);
    }
    if (on_chunk && !on_chunk(output_, nullptr)) {
      return {};
    }
    return output_;
  }

  std::string
  Generate(const std::string &, int,
           const std::function<bool(const std::string &, const TokenLogprob *)>
               &on_chunk,
           const std::function<bool()> &, int,
           std::vector<TokenLogprob> *out_logprobs,
           const std::vector<std::string> &, int * = nullptr) override {
    if (out_logprobs) {
      TokenLogprob lp;
      lp.token = output_;
      lp.logprob = -0.1f;
      out_logprobs->push_back(lp);
    }
    if (on_chunk && !on_chunk(output_, nullptr)) {
      return {};
    }
    return output_;
  }

  void FreeSequence(int) override {}

  int TokenCount(const std::string &text) const override {
    return static_cast<int>(text.size());
  }

  std::vector<int> TokenizeForCache(const std::string &) const override {
    return {1, 2, 3};
  }

private:
  std::string output_;
};

class ProcessLocalSplitStubBackend final : public ReadyStubBackend {
public:
  explicit ProcessLocalSplitStubBackend(std::string output)
      : ReadyStubBackend(std::move(output)) {}

  bool SupportsProcessLocalSequenceTransfer() const override { return true; }

  std::vector<uint8_t> SerializeSequence(int sequence_id) override {
    ++serialize_calls_;
    return {static_cast<uint8_t>(sequence_id & 0xff), 0x42};
  }

  bool HydrateSequence(int, const std::vector<uint8_t> &blob) override {
    ++hydrate_calls_;
    return !blob.empty();
  }

  int SerializeCalls() const { return serialize_calls_.load(); }
  int HydrateCalls() const { return hydrate_calls_.load(); }

private:
  std::atomic<int> serialize_calls_{0};
  std::atomic<int> hydrate_calls_{0};
};

class AsyncLaneStubBackend : public ReadyStubBackend {
public:
  explicit AsyncLaneStubBackend(std::string output)
      : ReadyStubBackend(std::move(output)) {}

  bool SupportsAsyncUnifiedBatch() const override { return true; }

  UnifiedBatchHandle
  SubmitUnifiedBatchAsync(const std::vector<UnifiedBatchInput> &inputs,
                          UnifiedBatchLane lane) override {
    const int submission_ticket =
        global_submission_ticket_.fetch_add(1, std::memory_order_relaxed) + 1;
    int expected_ticket = 0;
    first_submission_ticket_.compare_exchange_strong(
        expected_ticket, submission_ticket, std::memory_order_relaxed,
        std::memory_order_relaxed);

    if (lane == UnifiedBatchLane::kPrefill) {
      prefill_submissions_.fetch_add(1, std::memory_order_relaxed);
    } else if (lane == UnifiedBatchLane::kDecode) {
      decode_submissions_.fetch_add(1, std::memory_order_relaxed);
    } else {
      auto_submissions_.fetch_add(1, std::memory_order_relaxed);
    }

    const auto handle =
        next_handle_.fetch_add(1, std::memory_order_relaxed) + 1;
    std::lock_guard<std::mutex> lock(async_mutex_);
    async_results_[handle] = BuildOutputs(inputs, lane);
    return handle;
  }

  bool TryCollectUnifiedBatchAsync(
      UnifiedBatchHandle handle,
      std::vector<UnifiedBatchOutput> *outputs) override {
    if (!outputs || handle == 0) {
      return false;
    }
    std::lock_guard<std::mutex> lock(async_mutex_);
    auto it = async_results_.find(handle);
    if (it == async_results_.end()) {
      return false;
    }
    *outputs = std::move(it->second);
    async_results_.erase(it);
    return true;
  }

  std::vector<UnifiedBatchOutput>
  ExecuteUnifiedBatch(const std::vector<UnifiedBatchInput> &inputs) override {
    return BuildOutputs(inputs, UnifiedBatchLane::kAuto);
  }

  PrefillResult Prefill(const std::string &prompt, int sequence_id) override {
    prefill_fallback_calls_.fetch_add(1, std::memory_order_relaxed);
    return ReadyStubBackend::Prefill(prompt, sequence_id);
  }

  PrefillResult PrefillPartial(const std::string &prompt, int sequence_id,
                               int n_past_start) override {
    prefill_partial_fallback_calls_.fetch_add(1, std::memory_order_relaxed);
    return ReadyStubBackend::PrefillPartial(prompt, sequence_id, n_past_start);
  }

  std::vector<int> TokenizeForCache(const std::string &) const override {
    return {1, 2, 3, 4};
  }

  int PrefillSubmissions() const {
    return prefill_submissions_.load(std::memory_order_relaxed);
  }
  int DecodeSubmissions() const {
    return decode_submissions_.load(std::memory_order_relaxed);
  }
  int PrefillFallbackCalls() const {
    return prefill_fallback_calls_.load(std::memory_order_relaxed);
  }
  int PrefillPartialFallbackCalls() const {
    return prefill_partial_fallback_calls_.load(std::memory_order_relaxed);
  }
  int FirstSubmissionTicket() const {
    return first_submission_ticket_.load(std::memory_order_relaxed);
  }
  std::vector<int> PrefillBatchSizes() const {
    std::lock_guard<std::mutex> lock(batch_size_mutex_);
    return prefill_batch_sizes_;
  }
  std::vector<int> DecodeBatchSizes() const {
    std::lock_guard<std::mutex> lock(batch_size_mutex_);
    return decode_batch_sizes_;
  }

private:
  std::vector<UnifiedBatchOutput>
  BuildOutputs(const std::vector<UnifiedBatchInput> &inputs,
               UnifiedBatchLane lane) const {
    {
      std::lock_guard<std::mutex> lock(batch_size_mutex_);
      if (lane == UnifiedBatchLane::kPrefill) {
        prefill_batch_sizes_.push_back(static_cast<int>(inputs.size()));
      } else if (lane == UnifiedBatchLane::kDecode) {
        decode_batch_sizes_.push_back(static_cast<int>(inputs.size()));
      } else {
        auto_batch_sizes_.push_back(static_cast<int>(inputs.size()));
      }
    }
    std::vector<UnifiedBatchOutput> outputs(inputs.size());
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      outputs[i].ok = true;
      if (!inputs[i].request_logits) {
        continue;
      }
      const bool prefill_lane =
          lane == UnifiedBatchLane::kPrefill || inputs[i].tokens.size() > 1;
      outputs[i].token = prefill_lane ? 100 : 101;
      outputs[i].piece = prefill_lane ? "p" : "d";
    }
    return outputs;
  }

  std::atomic<uint64_t> next_handle_{0};
  mutable std::mutex async_mutex_;
  std::unordered_map<UnifiedBatchHandle, std::vector<UnifiedBatchOutput>>
      async_results_;
  std::atomic<int> prefill_submissions_{0};
  std::atomic<int> decode_submissions_{0};
  std::atomic<int> auto_submissions_{0};
  std::atomic<int> prefill_fallback_calls_{0};
  std::atomic<int> prefill_partial_fallback_calls_{0};
  std::atomic<int> first_submission_ticket_{0};
  mutable std::mutex batch_size_mutex_;
  mutable std::vector<int> prefill_batch_sizes_;
  mutable std::vector<int> decode_batch_sizes_;
  mutable std::vector<int> auto_batch_sizes_;

  static std::atomic<int> global_submission_ticket_;
};

class PromptRecordingSliceBackend final : public LlamaCppBackend {
public:
  explicit PromptRecordingSliceBackend(std::vector<std::string> outputs)
      : outputs_(std::move(outputs)) {}

  bool IsReady() const override { return true; }

  std::string Generate(
      const std::string &prompt, int,
      const std::function<bool(const std::string &, const TokenLogprob *)> &,
      const std::function<bool()> &, int, std::vector<TokenLogprob> *,
      const std::vector<std::string> &, int * = nullptr) override {
    seen_prompts_.push_back(prompt);
    if (next_output_ >= outputs_.size()) {
      return {};
    }
    return outputs_[next_output_++];
  }

  int TokenCount(const std::string &text) const override {
    return static_cast<int>(text.size());
  }

  std::vector<int> TokenizeForCache(const std::string &) const override {
    ++tokenize_calls;
    return std::vector<int>(40, 7);
  }

  mutable int tokenize_calls = 0;

  const std::vector<std::string> &SeenPrompts() const { return seen_prompts_; }

private:
  std::vector<std::string> outputs_;
  std::vector<std::string> seen_prompts_;
  std::size_t next_output_{0};
};

std::atomic<int> AsyncLaneStubBackend::global_submission_ticket_{0};

class SessionLeaseStubBackend final : public ReadyStubBackend {
public:
  explicit SessionLeaseStubBackend(std::string output)
      : ReadyStubBackend(std::move(output)) {}

  void FreeSequence(int) override {
    free_sequence_calls_.fetch_add(1, std::memory_order_relaxed);
  }

  int FreeSequenceCalls() const {
    return free_sequence_calls_.load(std::memory_order_relaxed);
  }

private:
  std::atomic<int> free_sequence_calls_{0};
};

class NonSplitHandoffStubBackend final : public ReadyStubBackend {
public:
  explicit NonSplitHandoffStubBackend(std::string output)
      : ReadyStubBackend(std::move(output)) {}

  bool SupportsSplitPrefillDecodeHandoff() const override { return false; }
};

class DeferredFreeStubBackend final : public ReadyStubBackend {
public:
  explicit DeferredFreeStubBackend(std::string output)
      : ReadyStubBackend(std::move(output)) {}

  SequenceReleaseFence BeginFreeSequence(int sequence_id) override {
    last_sequence_id_.store(sequence_id, std::memory_order_relaxed);
    begin_calls_.fetch_add(1, std::memory_order_relaxed);
    SequenceReleaseFence fence;
    fence.token = 1;
    fence.pending = true;
    return fence;
  }

  bool PollFreeSequence(const SequenceReleaseFence &) override {
    poll_calls_.fetch_add(1, std::memory_order_relaxed);
    return ready_.load(std::memory_order_relaxed);
  }

  void SetReady(bool ready) { ready_.store(ready, std::memory_order_relaxed); }
  int BeginCalls() const {
    return begin_calls_.load(std::memory_order_relaxed);
  }
  int PollCalls() const { return poll_calls_.load(std::memory_order_relaxed); }
  int LastSequenceId() const {
    return last_sequence_id_.load(std::memory_order_relaxed);
  }

private:
  std::atomic<bool> ready_{false};
  std::atomic<int> begin_calls_{0};
  std::atomic<int> poll_calls_{0};
  std::atomic<int> last_sequence_id_{-1};
};

class RejectingKVTransport final : public disaggregated::IKVTransport {
public:
  bool Enqueue(disaggregated::KVPacket packet) override {
    (void)packet;
    enqueue_calls_.fetch_add(1, std::memory_order_relaxed);
    return false;
  }

  std::optional<disaggregated::KVPacket> TryDequeue() override {
    return std::nullopt;
  }

  std::size_t Size() const override { return 0; }
  std::size_t Capacity() const override { return 0; }

  int EnqueueCalls() const {
    return enqueue_calls_.load(std::memory_order_relaxed);
  }

private:
  std::atomic<int> enqueue_calls_{0};
};

class CapturingKVTransport final : public disaggregated::IKVTransport {
public:
  explicit CapturingKVTransport(bool process_local = false)
      : process_local_(process_local) {}

  bool Enqueue(disaggregated::KVPacket packet) override {
    std::unique_lock<std::mutex> lock(mutex_);
    if (packet.ticket_id > 0) {
      ticket_stages_[packet.ticket_id] = packet.ticket_stage;
    }
    packets_.push_back(packet);
    queue_.push_back(std::move(packet));
    if (pause_enqueue_after_publish_) {
      enqueue_visible_ = true;
      cv_.notify_all();
      cv_.wait(lock, [&] { return release_enqueue_; });
    }
    return true;
  }

  std::optional<disaggregated::KVPacket> TryDequeue() override {
    std::lock_guard<std::mutex> lock(mutex_);
    if (queue_.empty()) {
      return std::nullopt;
    }
    auto pkt = std::move(queue_.front());
    queue_.erase(queue_.begin());
    if (rewrite_dequeued_request_id_) {
      pkt.request_id = rewritten_request_id_;
    }
    dequeued_ = true;
    cv_.notify_all();
    return pkt;
  }

  std::size_t Size() const override {
    std::lock_guard<std::mutex> lock(mutex_);
    return queue_.size();
  }

  std::size_t Capacity() const override { return 1024; }
  bool IsProcessLocal() const override { return process_local_; }

  bool UpdateTicketStage(uint64_t ticket_id,
                         disaggregated::KVTicketStage stage) override {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = ticket_stages_.find(ticket_id);
    if (it == ticket_stages_.end()) {
      return false;
    }
    it->second = stage;
    return true;
  }

  disaggregated::KVTicketStage
  GetTicketStage(uint64_t ticket_id) const override {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = ticket_stages_.find(ticket_id);
    if (it == ticket_stages_.end()) {
      return disaggregated::KVTicketStage::kNone;
    }
    return it->second;
  }

  std::vector<disaggregated::KVPacket> Snapshot() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return packets_;
  }

  void RewriteDequeuedRequestId(uint64_t request_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    rewrite_dequeued_request_id_ = true;
    rewritten_request_id_ = request_id;
  }

  void InjectPacket(disaggregated::KVPacket packet) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (packet.ticket_id > 0) {
      ticket_stages_[packet.ticket_id] = packet.ticket_stage;
    }
    queue_.push_back(std::move(packet));
  }

  // Makes a packet visible while keeping Enqueue() blocked, widening the
  // transport/request publication window deterministically.
  void EnablePublicationBarrier() {
    std::lock_guard<std::mutex> lock(mutex_);
    pause_enqueue_after_publish_ = true;
  }

  bool WaitUntilVisible(std::chrono::milliseconds timeout) {
    std::unique_lock<std::mutex> lock(mutex_);
    return cv_.wait_for(lock, timeout, [&] { return enqueue_visible_; });
  }

  bool WaitUntilDequeued(std::chrono::milliseconds timeout) {
    std::unique_lock<std::mutex> lock(mutex_);
    return cv_.wait_for(lock, timeout, [&] { return dequeued_; });
  }

  void ReleaseEnqueue() {
    std::lock_guard<std::mutex> lock(mutex_);
    release_enqueue_ = true;
    cv_.notify_all();
  }

private:
  mutable std::mutex mutex_;
  std::condition_variable cv_;
  std::vector<disaggregated::KVPacket> packets_;
  std::vector<disaggregated::KVPacket> queue_;
  std::unordered_map<uint64_t, disaggregated::KVTicketStage> ticket_stages_;
  bool rewrite_dequeued_request_id_{false};
  uint64_t rewritten_request_id_{0};
  bool process_local_{false};
  bool pause_enqueue_after_publish_{false};
  bool enqueue_visible_{false};
  bool dequeued_{false};
  bool release_enqueue_{false};
};

class CountingRouter final : public ModelRouter {
public:
  void AddModel(const ModelInfo &info,
                std::shared_ptr<LlamaCppBackend> backend) {
    models_[info.id] = info;
    backends_[info.id] = std::move(backend);
    if (default_model_id_.empty()) {
      default_model_id_ = info.id;
    }
  }

  std::vector<ModelInfo> ListModels() const override {
    std::vector<ModelInfo> out;
    out.reserve(models_.size());
    for (const auto &entry : models_) {
      out.push_back(entry.second);
    }
    return out;
  }

  std::string LoadModel(const std::string &, const std::string &,
                        const std::string &, const std::string &) override {
    return "";
  }

  bool UnloadModel(const std::string &id) override {
    backends_.erase(id);
    return models_.erase(id) > 0;
  }

  ModelInfo *Resolve(const std::string &requested_model) override {
    resolve_calls_.fetch_add(1, std::memory_order_relaxed);
    if (models_.empty()) {
      return nullptr;
    }
    const std::string &key =
        requested_model.empty() ? default_model_id_ : requested_model;
    auto it = models_.find(key);
    return it == models_.end() ? nullptr : &it->second;
  }

  ModelInfo *ResolveExact(const std::string &model_id) override {
    resolve_calls_.fetch_add(1, std::memory_order_relaxed);
    auto it = models_.find(model_id);
    return it == models_.end() ? nullptr : &it->second;
  }

  std::shared_ptr<BackendInterface>
  GetBackend(const std::string &model_id) override {
    auto it = backends_.find(model_id);
    return it == backends_.end() ? nullptr : it->second;
  }

  bool SetDefaultModel(const std::string &model_id) override {
    if (models_.find(model_id) == models_.end()) {
      return false;
    }
    default_model_id_ = model_id;
    return true;
  }

  std::string DefaultModelId() const override { return default_model_id_; }
  std::string Name() const override { return "counting_router"; }

  int ResolveCalls() const {
    return resolve_calls_.load(std::memory_order_relaxed);
  }

private:
  std::unordered_map<std::string, ModelInfo> models_;
  std::unordered_map<std::string, std::shared_ptr<LlamaCppBackend>> backends_;
  std::string default_model_id_;
  std::atomic<int> resolve_calls_{0};
};

} // namespace

TEST_CASE("Scheduler stub response with no backend", "[scheduler]") {
  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      4, 1024, PagedKVCache::EvictionPolicy::kLRU);

  // No router → no backend → should return no_backend flag.
  Scheduler scheduler(tokenizer, device, cache, nullptr);

  InferenceRequest req;
  req.prompt = "Hello world";
  req.max_tokens = 10;
  auto fut = scheduler.Generate(req);
  auto resp = fut.get();

  REQUIRE(resp.no_backend);
  REQUIRE(!resp.completion.empty());
  // Usage telemetry: duration is measured from accept even on the stub path;
  // no prefix cache is attached so the cache split reports an explicit 0.
  REQUIRE(resp.duration_ms >= 0.0);
  REQUIRE(resp.cached_prompt_tokens == 0);
  REQUIRE(resp.prompt_tokens ==
          static_cast<int>(tokenizer.Encode(req.prompt).size()));
}

TEST_CASE("Scheduler with empty SingleModelRouter returns no_backend",
          "[scheduler]") {
  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      4, 1024, PagedKVCache::EvictionPolicy::kLRU);

  auto router = std::make_shared<SingleModelRouter>();
  Scheduler scheduler(tokenizer, device, cache, router);

  InferenceRequest req;
  req.prompt = "Hello";
  req.max_tokens = 5;
  auto fut = scheduler.Generate(req);
  auto resp = fut.get();

  REQUIRE(resp.no_backend);
}

TEST_CASE("on_token callback fires on prefix cache hit", "[scheduler]") {
  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      4, 1024, PagedKVCache::EvictionPolicy::kLRU);
  auto prefix_cache = std::make_shared<RadixPrefixCache>(
      cache, [](int, std::shared_ptr<inferflux::BackendInterface>) {},
      RadixPrefixCacheLimits{1024, 12});

  const std::string prompt = "cached prompt";
  auto prompt_tokens = tokenizer.Encode(prompt);
  prefix_cache->Insert(prompt_tokens, {100}, 0, nullptr);

  Scheduler scheduler(tokenizer, device, cache, nullptr, nullptr, prefix_cache);

  std::vector<std::string> tokens_received;
  InferenceRequest req;
  req.prompt = prompt;
  req.max_tokens = 8;
  req.stream = true;
  req.on_token = [&](const std::string &tok, const TokenLogprob *) {
    tokens_received.push_back(tok);
  };

  auto fut = scheduler.Generate(std::move(req));
  auto resp = fut.get();

  REQUIRE(resp.no_backend);
  REQUIRE(!resp.completion.empty());
  // Prefix matching happens in the backend's BPE token space, which needs a
  // resolved backend; with none, the usage split reports an explicit 0.
  REQUIRE(resp.cached_prompt_tokens == 0);
  REQUIRE(resp.duration_ms >= 0.0);
}

namespace {
int64_t ReadPrefixCounter(const std::string &name) {
  const std::string output = GlobalMetrics().RenderPrometheus();
  std::string key = name + "{backend=\"cpu\"} ";
  auto pos = output.find(key);
  if (pos == std::string::npos) {
    return 0;
  }
  pos += key.size();
  const auto line_end = output.find('\n', pos);
  return std::stoll(output.substr(pos, line_end - pos));
}
} // namespace

TEST_CASE("Scheduler records prefix lookup metrics per trie consultation",
          "[scheduler]") {
  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      4, 1024, PagedKVCache::EvictionPolicy::kLRU);
  auto prefix_cache = std::make_shared<RadixPrefixCache>(
      cache, [](int, std::shared_ptr<inferflux::BackendInterface>) {},
      RadixPrefixCacheLimits{1024, 12});
  auto router = std::make_shared<SingleModelRouter>();
  auto backend = std::make_shared<ReadyStubBackend>("ok");

  ModelInfo info;
  info.id = "prefix-metrics-model";
  info.path = "/tmp/prefix-metrics.gguf";
  info.backend = "cpu";
  REQUIRE(router->RegisterModel(info, backend));
  REQUIRE(router->SetDefaultModel(info.id));

  Scheduler scheduler(tokenizer, device, cache, router, nullptr, prefix_cache);

  GlobalMetrics().SetBackend("cpu");
  const int64_t misses_before =
      ReadPrefixCounter("inferflux_prefix_misses_total");
  const int64_t hits_before = ReadPrefixCounter("inferflux_prefix_hits_total");
  const int64_t matched_before =
      ReadPrefixCounter("inferflux_prefix_matched_tokens_total");

  // Empty trie: the first request must consult and miss it.
  InferenceRequest cold;
  cold.model = info.id;
  cold.prompt = "anything";
  cold.max_tokens = 2;
  auto cold_resp = scheduler.Generate(std::move(cold)).get();
  REQUIRE_FALSE(cold_resp.no_backend);
  REQUIRE(ReadPrefixCounter("inferflux_prefix_misses_total") ==
          misses_before + 1);
  REQUIRE(ReadPrefixCounter("inferflux_prefix_hits_total") == hits_before);

  // Prime the trie with the stub backend's fixed BPE sequence.
  prefix_cache->Insert(backend->TokenizeForCache("seed"), {100}, 0, backend);

  InferenceRequest warm;
  warm.model = info.id;
  warm.prompt = "prefix cached prompt";
  warm.max_tokens = 2;
  auto warm_resp = scheduler.Generate(std::move(warm)).get();
  REQUIRE_FALSE(warm_resp.no_backend);
  // The exact-length hit records one hit plus its matched token count even
  // though the full-prefill fallback still reports zero accepted reuse.
  REQUIRE(ReadPrefixCounter("inferflux_prefix_hits_total") == hits_before + 1);
  REQUIRE(ReadPrefixCounter("inferflux_prefix_matched_tokens_total") ==
          matched_before + 3);
}

TEST_CASE("Scheduler does not report lookup hits after full prefill fallback",
          "[scheduler]") {
  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      4, 1024, PagedKVCache::EvictionPolicy::kLRU);
  auto prefix_cache = std::make_shared<RadixPrefixCache>(
      cache, [](int, std::shared_ptr<inferflux::BackendInterface>) {},
      RadixPrefixCacheLimits{1024, 12});
  auto router = std::make_shared<SingleModelRouter>();
  auto backend = std::make_shared<ReadyStubBackend>("ok");

  ModelInfo info;
  info.id = "cached-model";
  info.path = "/tmp/cached.gguf";
  info.backend = "cpu";
  REQUIRE(router->RegisterModel(info, backend));
  REQUIRE(router->SetDefaultModel(info.id));

  // Prime the trie with the exact BPE token sequence the stub backend's
  // TokenizeForCache produces, on the same backend object the scheduler will
  // resolve (node reuse requires backend identity).
  prefix_cache->Insert(backend->TokenizeForCache("seed"), {100}, 0, backend);

  Scheduler scheduler(tokenizer, device, cache, router, nullptr, prefix_cache);

  InferenceRequest req;
  req.prompt = "prefix cached prompt";
  req.max_tokens = 2;
  auto resp = scheduler.Generate(std::move(req)).get();

  REQUIRE_FALSE(resp.no_backend);
  // This stub cannot copy or execute a phased prefill. Its full Prefill
  // fallback succeeds, so the exact lookup must not be reported as reuse.
  REQUIRE(resp.cached_prompt_tokens == 0);
  REQUIRE(resp.cached_prompt_tokens <= resp.prompt_tokens);
  REQUIRE(resp.duration_ms >= 0.0);
}

TEST_CASE("Scheduler clamps max_tokens=0 to 1", "[scheduler]") {
  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      4, 1024, PagedKVCache::EvictionPolicy::kLRU);
  Scheduler scheduler(tokenizer, device, cache, nullptr);

  InferenceRequest req;
  req.prompt = "test";
  req.max_tokens = 0;
  auto fut = scheduler.Generate(std::move(req));
  auto resp = fut.get();

  REQUIRE(resp.no_backend);
}

TEST_CASE("Scheduler slot manager mirrors alloc/free lifecycle",
          "[scheduler]") {
  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      4, 1024, PagedKVCache::EvictionPolicy::kLRU);
  Scheduler scheduler(tokenizer, device, cache, nullptr);

  auto *slot_manager = scheduler.SlotManager();
  REQUIRE(slot_manager != nullptr);
  REQUIRE(slot_manager->GetUsedSlotCount() == 0);

  uint64_t generation = 0;
  const int slot = scheduler.AllocSeqSlot(4242, &generation);
  REQUIRE(slot >= 0);
  REQUIRE(generation == 1);
  REQUIRE(slot_manager->GetUsedSlotCount() == 1);

  bool found = false;
  for (const auto &status : slot_manager->GetSlotStatus()) {
    if (status.slot_id == slot) {
      REQUIRE(status.request_id == 4242);
      REQUIRE(status.generation == generation);
      REQUIRE(status.state == scheduler::SequenceState::kPrefilling);
      found = true;
      break;
    }
  }
  REQUIRE(found);

  scheduler.FreeSeqSlot(slot, generation);
  REQUIRE(slot_manager->GetUsedSlotCount() == 0);
}

TEST_CASE("Scheduler rejects stale sequence lease release after slot reuse",
          "[scheduler]") {
  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      4, 1024, PagedKVCache::EvictionPolicy::kLRU);
  Scheduler scheduler(tokenizer, device, cache, nullptr);

  auto *slot_manager = scheduler.SlotManager();
  REQUIRE(slot_manager != nullptr);

  uint64_t first_generation = 0;
  const int slot = scheduler.AllocSeqSlot(6001, &first_generation);
  REQUIRE(slot >= 0);
  REQUIRE(first_generation == 1);
  scheduler.FreeSeqSlot(slot, first_generation);

  uint64_t second_generation = 0;
  const int reused_slot = scheduler.AllocSeqSlot(6002, &second_generation);
  REQUIRE(reused_slot == slot);
  REQUIRE(second_generation > first_generation);
  REQUIRE(slot_manager->GetUsedSlotCount() == 1);

  scheduler.FreeSeqSlot(slot, first_generation);
  REQUIRE(slot_manager->GetUsedSlotCount() == 1);

  bool found = false;
  for (const auto &status : slot_manager->GetSlotStatus()) {
    if (status.slot_id == slot) {
      REQUIRE(status.request_id == 6002);
      REQUIRE(status.generation == second_generation);
      REQUIRE(status.state == scheduler::SequenceState::kPrefilling);
      found = true;
      break;
    }
  }
  REQUIRE(found);

  scheduler.FreeSeqSlot(reused_slot, second_generation);
  REQUIRE(slot_manager->GetUsedSlotCount() == 0);
}

TEST_CASE("Scheduler defers slot reuse until backend free fence is ready",
          "[scheduler]") {
  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      4, 1024, PagedKVCache::EvictionPolicy::kLRU);
  Scheduler scheduler(tokenizer, device, cache, nullptr);

  auto backend = std::make_shared<DeferredFreeStubBackend>("deferred");
  auto *slot_manager = scheduler.SlotManager();
  REQUIRE(slot_manager != nullptr);
  GlobalMetrics().SetBackend("cpu");
  const int64_t deferred_completed_before = ReadScalarMetric(
      "inferflux_scheduler_deferred_sequence_retirements_completed_total{"
      "backend=\"cpu\"} ");

  uint64_t generation = 0;
  const int slot = scheduler.AllocSeqSlot(7001, &generation);
  REQUIRE(slot >= 0);
  REQUIRE(generation == 1);

  scheduler.FreeSeqSlot(slot, generation, backend);
  REQUIRE(slot_manager->GetRetiringSlotCount() == 1);
  REQUIRE(slot_manager->GetUsedSlotCount() == 0);
  // Free = max_slots - retiring(1).  Retiring slots are not counted as free.
  const int remaining_free = static_cast<int>(slot_manager->GetMaxSlots()) - 1;
  REQUIRE(slot_manager->GetFreeSlotCount() ==
          static_cast<size_t>(remaining_free));
  REQUIRE(GlobalMetrics().GetSchedulerDeferredSequenceRetirements() == 1);
  REQUIRE(backend->BeginCalls() == 1);
  REQUIRE(backend->LastSequenceId() == slot);

  std::vector<std::pair<int, uint64_t>> held_slots;
  held_slots.reserve(remaining_free);
  for (int i = 0; i < remaining_free; ++i) {
    uint64_t held_generation = 0;
    const int held_slot = scheduler.AllocSeqSlot(7100 + i, &held_generation);
    REQUIRE(held_slot >= 0);
    REQUIRE(held_slot != slot);
    held_slots.push_back({held_slot, held_generation});
  }

  uint64_t blocked_generation = 0;
  REQUIRE(scheduler.AllocSeqSlot(7002, &blocked_generation) == -1);
  REQUIRE(slot_manager->GetRetiringSlotCount() == 1);
  REQUIRE(backend->PollCalls() >= 1);

  backend->SetReady(true);
  uint64_t reacquired_generation = 0;
  const int reacquired_slot =
      scheduler.AllocSeqSlot(7003, &reacquired_generation);
  REQUIRE(reacquired_slot == slot);
  REQUIRE(reacquired_generation > generation);
  REQUIRE(slot_manager->GetRetiringSlotCount() == 0);
  REQUIRE(GlobalMetrics().GetSchedulerDeferredSequenceRetirements() == 0);
  REQUIRE(ReadScalarMetric(
              "inferflux_scheduler_deferred_sequence_retirements_completed_"
              "total{backend=\"cpu\"} ") == deferred_completed_before + 1);

  scheduler.FreeSeqSlot(reacquired_slot, reacquired_generation);
  for (const auto &[held_slot, held_generation] : held_slots) {
    scheduler.FreeSeqSlot(held_slot, held_generation);
  }
}

TEST_CASE("Scheduler prefill uses async unified prefill lane when available",
          "[scheduler]") {
  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      4, 1024, PagedKVCache::EvictionPolicy::kLRU);
  auto router = std::make_shared<SingleModelRouter>();
  auto backend = std::make_shared<AsyncLaneStubBackend>("ok");

  ModelInfo info;
  info.id = "lane-model";
  info.path = "/tmp/lane.gguf";
  info.backend = "cuda";
  REQUIRE(router->RegisterModel(info, backend));
  REQUIRE(router->SetDefaultModel(info.id));

  Scheduler scheduler(tokenizer, device, cache, router);

  InferenceRequest req;
  req.prompt = "lane activity";
  req.max_tokens = 2;
  auto resp = scheduler.Generate(std::move(req)).get();

  REQUIRE_FALSE(resp.no_backend);
  REQUIRE_FALSE(resp.completion.empty());
  REQUIRE(backend->PrefillSubmissions() > 0);
  REQUIRE(backend->DecodeSubmissions() > 0);
  REQUIRE(backend->PrefillFallbackCalls() == 0);
  REQUIRE(backend->PrefillPartialFallbackCalls() == 0);
}

TEST_CASE("Scheduler routes decode-ready prefill requests directly to decode",
          "[scheduler]") {
  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      4, 1024, PagedKVCache::EvictionPolicy::kLRU);
  auto router = std::make_shared<SingleModelRouter>();
  auto backend = std::make_shared<AsyncLaneStubBackend>("ok");

  ModelInfo info;
  info.id = "decode-ready-model";
  info.path = "/tmp/decode-ready.gguf";
  info.backend = "cuda";
  REQUIRE(router->RegisterModel(info, backend));
  REQUIRE(router->SetDefaultModel(info.id));

  Scheduler scheduler(tokenizer, device, cache, router);

  auto pending = std::make_shared<Scheduler::PendingRequest>();
  pending->inference.id = 7;
  pending->inference.model = info.id;
  pending->inference.resolved_model = info.id;
  pending->inference.prompt = "decode ready";
  pending->inference.prompt_tokens =
      tokenizer.Encode(pending->inference.prompt);
  pending->inference.bpe_prompt_tokens = {1, 2, 3, 4};
  pending->inference.max_tokens = 2;
  pending->inference.fairness.remaining_decode_tokens = 2;
  pending->inference.phase = RequestPhase::kPrefill;
  pending->enqueue_time = std::chrono::steady_clock::now();
  pending->inference.enqueue_time = pending->enqueue_time;
  pending->resolved_backend = backend;
  pending->priority = 0;
  pending->priority_level = 0;
  pending->sequence = 7;

  uint64_t generation = 0;
  const int seq_id = scheduler.AllocSeqSlot(pending->inference.id, &generation);
  REQUIRE(seq_id >= 0);
  pending->inference.sequence_id = seq_id;
  pending->inference.sequence_generation = generation;
  pending->inference.n_past = 4;
  pending->inference.first_token = 100;
  pending->inference.first_piece = "p";

  Scheduler::BatchSelection selection;
  selection.pending.push_back(pending);
  selection.batch.requests.push_back(&pending->inference);
  selection.total_tokens = pending->inference.prompt_tokens.size();

  auto future = pending->promise.get_future();
  SchedulerTestAccess(scheduler).ProcessBatch(std::move(selection));
  auto result = future.get();

  REQUIRE_FALSE(result.no_backend);
  REQUIRE(result.completion == "pd");
  REQUIRE(backend->PrefillSubmissions() == 0);
  REQUIRE(backend->PrefillFallbackCalls() == 0);
  REQUIRE(backend->PrefillPartialFallbackCalls() == 0);
  REQUIRE(backend->DecodeSubmissions() > 0);
}

TEST_CASE("Scheduler accumulates decode batches up to min_batch_size",
          "[scheduler]") {
  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      4, 1024, PagedKVCache::EvictionPolicy::kLRU);
  auto router = std::make_shared<SingleModelRouter>();
  auto backend = std::make_shared<AsyncLaneStubBackend>("ok");

  ModelInfo info;
  info.id = "decode-accumulate-model";
  info.path = "/tmp/decode-accumulate.gguf";
  info.backend = "cuda";
  REQUIRE(router->RegisterModel(info, backend));
  REQUIRE(router->SetDefaultModel(info.id));

  Scheduler::Config scheduler_config;
  scheduler_config.max_batch_size = 4;
  scheduler_config.min_batch_size = 2;
  scheduler_config.batch_accumulation_ms = 20;

  DisaggregatedConfig disagg_config;
  disagg_config.decode_pool_size = 1;

  Scheduler scheduler(tokenizer, device, cache, router, nullptr, nullptr,
                      FairnessConfig{}, disagg_config, ModelSelectionOptions{},
                      scheduler_config);

  auto make_request = [&]() {
    InferenceRequest req;
    req.model = info.id;
    req.prompt = "decode accumulation check";
    req.max_tokens = 2;
    return req;
  };

  auto first = scheduler.Generate(make_request());
  auto second = scheduler.Generate(make_request());

  auto first_resp = first.get();
  auto second_resp = second.get();

  REQUIRE_FALSE(first_resp.no_backend);
  REQUIRE_FALSE(second_resp.no_backend);
  REQUIRE(backend->DecodeSubmissions() > 0);

  const auto decode_batch_sizes = backend->DecodeBatchSizes();
  REQUIRE(std::any_of(decode_batch_sizes.begin(), decode_batch_sizes.end(),
                      [](int size) { return size >= 2; }));
}

TEST_CASE("Scheduler wakes the correct pool for sequential split requests",
          "[scheduler][distributed]") {
  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      128, 1024, PagedKVCache::EvictionPolicy::kLRU);
  auto router = std::make_shared<SingleModelRouter>();
  auto backend = std::make_shared<AsyncLaneStubBackend>("ok");

  ModelInfo info;
  info.id = "sequential-split-model";
  info.path = "/tmp/sequential-split.gguf";
  info.backend = "cpu";
  REQUIRE(router->RegisterModel(info, backend));
  REQUIRE(router->SetDefaultModel(info.id));

  Scheduler::Config scheduler_config;
  scheduler_config.batch_accumulation_ms = 0;
  DisaggregatedConfig disagg_config;
  disagg_config.decode_pool_size = 1;

  Scheduler scheduler(tokenizer, device, cache, router, nullptr, nullptr,
                      FairnessConfig{}, disagg_config, ModelSelectionOptions{},
                      scheduler_config);

  // A shared condition variable could wake the decode worker for new prefill
  // work (or vice versa). Rapid concurrent submissions masked that defect, so
  // exercise the user-visible sequential request pattern explicitly.
  for (int i = 0; i < 32; ++i) {
    InferenceRequest req;
    req.model = info.id;
    req.prompt = "sequential split request " + std::to_string(i);
    req.max_tokens = 2;
    auto future = scheduler.Generate(std::move(req));
    REQUIRE(future.wait_for(std::chrono::milliseconds(500)) ==
            std::future_status::ready);
    REQUIRE_FALSE(future.get().no_backend);
  }
}

TEST_CASE("Scheduler decode worker rebuilds stepwise decode cohorts",
          "[scheduler]") {
  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      4, 1024, PagedKVCache::EvictionPolicy::kLRU);
  auto router = std::make_shared<SingleModelRouter>();
  auto backend = std::make_shared<AsyncLaneStubBackend>("ok");

  ModelInfo info;
  info.id = "stepwise-decode-model";
  info.path = "/tmp/stepwise-decode.gguf";
  info.backend = "cuda";
  REQUIRE(router->RegisterModel(info, backend));
  REQUIRE(router->SetDefaultModel(info.id));

  Scheduler::Config scheduler_config;
  scheduler_config.max_batch_size = 4;
  scheduler_config.min_batch_size = 2;
  scheduler_config.batch_accumulation_ms = 10;
  scheduler_config.decode_burst_tokens = 0;

  DisaggregatedConfig disagg_config;
  disagg_config.decode_pool_size = 1;

  const int64_t bucket2_before = ReadScalarMetric(
      "inferflux_scheduler_decode_worker_batch_size_total{bucket=\"2\"} ");
  const int64_t bucket1_before = ReadScalarMetric(
      "inferflux_scheduler_decode_worker_batch_size_total{bucket=\"1\"} ");
  const int64_t direct_before =
      ReadScalarMetric("inferflux_scheduler_decode_worker_execution_path_total{"
                       "path=\"direct_stepwise\"} ");
  const int64_t general_before =
      ReadScalarMetric("inferflux_scheduler_decode_worker_execution_path_total{"
                       "path=\"general\"} ");

  Scheduler scheduler(tokenizer, device, cache, router, nullptr, nullptr,
                      FairnessConfig{}, disagg_config, ModelSelectionOptions{},
                      scheduler_config);

  auto make_request = [&]() {
    InferenceRequest req;
    req.model = info.id;
    req.prompt = "stepwise decode lane";
    req.max_tokens = 3;
    return req;
  };

  auto first = scheduler.Generate(make_request());
  auto second = scheduler.Generate(make_request());

  auto first_resp = first.get();
  auto second_resp = second.get();

  REQUIRE_FALSE(first_resp.no_backend);
  REQUIRE_FALSE(second_resp.no_backend);
  REQUIRE(first_resp.completion == "pdd");
  REQUIRE(second_resp.completion == "pdd");

  const int64_t bucket2_after = ReadScalarMetric(
      "inferflux_scheduler_decode_worker_batch_size_total{bucket=\"2\"} ");
  const int64_t bucket1_after = ReadScalarMetric(
      "inferflux_scheduler_decode_worker_batch_size_total{bucket=\"1\"} ");
  const int64_t direct_after =
      ReadScalarMetric("inferflux_scheduler_decode_worker_execution_path_total{"
                       "path=\"direct_stepwise\"} ");
  const int64_t general_after =
      ReadScalarMetric("inferflux_scheduler_decode_worker_execution_path_total{"
                       "path=\"general\"} ");
  REQUIRE(bucket2_after - bucket2_before == 2);
  REQUIRE(bucket1_after - bucket1_before == 0);
  REQUIRE(direct_after - direct_before == 2);
  REQUIRE(general_after - general_before == 0);
}

TEST_CASE("Scheduler sticky decode fill skips incompatible queue head",
          "[scheduler]") {
  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      4, 1024, PagedKVCache::EvictionPolicy::kLRU);
  auto router = std::make_shared<SingleModelRouter>();

  Scheduler scheduler(tokenizer, device, cache, router);

  auto backend_a = std::make_shared<AsyncLaneStubBackend>("a");
  auto backend_b = std::make_shared<AsyncLaneStubBackend>("b");

  auto make_pending = [](int id, int sequence_id,
                         const std::shared_ptr<LlamaCppBackend> &backend) {
    auto pending = std::make_shared<Scheduler::PendingRequest>();
    pending->inference.id = id;
    pending->inference.model = "sticky-model";
    pending->inference.resolved_model = "sticky-model";
    pending->inference.prompt = "sticky decode";
    pending->inference.phase = RequestPhase::kDecode;
    pending->inference.sequence_id = sequence_id;
    pending->inference.sequence_generation = 1;
    pending->inference.n_past = 4;
    pending->inference.first_token = 101;
    pending->inference.response_format.supported = true;
    pending->resolved_backend = backend;
    return pending;
  };

  auto active = make_pending(1, 11, backend_a);
  auto incompatible = make_pending(2, 12, backend_b);
  auto compatible_one = make_pending(3, 13, backend_a);
  auto compatible_two = make_pending(4, 14, backend_a);

  std::vector<std::shared_ptr<Scheduler::PendingRequest>> batch{active};
  const int64_t sticky_merge_events_before = ReadScalarMetric(
      "inferflux_scheduler_decode_worker_sticky_merge_total{merged=\"2\"} ");
  const int64_t sticky_merged_requests_before = ReadScalarMetric(
      "inferflux_scheduler_decode_worker_sticky_merged_requests_total ");

  {
    SchedulerTestAccess acc(scheduler);
    std::lock_guard<std::mutex> lock(acc.queue_mutex());
    acc.pending_decode() = {incompatible, compatible_one, compatible_two};
    const std::size_t merged =
        acc.AppendCompatiblePendingDecodeLocked(&batch, backend_a, 3);
    REQUIRE(merged == 2);
  }

  {
    SchedulerTestAccess acc(scheduler);
    REQUIRE(batch.size() == 3);
    REQUIRE(batch[0] == active);
    REQUIRE(batch[1] == compatible_one);
    REQUIRE(batch[2] == compatible_two);
    REQUIRE(acc.pending_decode().size() == 1);
    REQUIRE(acc.pending_decode()[0] == incompatible);
  }
  REQUIRE(ReadScalarMetric("inferflux_scheduler_decode_worker_sticky_merge_"
                           "total{merged=\"2\"} ") -
              sticky_merge_events_before ==
          1);
  REQUIRE(
      ReadScalarMetric(
          "inferflux_scheduler_decode_worker_sticky_merged_requests_total ") -
          sticky_merged_requests_before ==
      2);
}

TEST_CASE("Scheduler preserves bound backend for in-flight decode requests",
          "[scheduler]") {
  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      4, 1024, PagedKVCache::EvictionPolicy::kLRU);
  auto router = std::make_shared<CountingRouter>();
  auto backend = std::make_shared<ReadyStubBackend>("ok");

  ModelInfo info;
  info.id = "bound-decode-model";
  info.path = "/tmp/bound-decode.gguf";
  info.backend = "cuda";
  router->AddModel(info, backend);
  REQUIRE(router->SetDefaultModel(info.id));

  Scheduler scheduler(tokenizer, device, cache, router);

  auto decode_pending = std::make_shared<Scheduler::PendingRequest>();
  decode_pending->inference.id = 7;
  decode_pending->inference.model = info.id;
  decode_pending->inference.resolved_model = info.id;
  decode_pending->inference.prompt = "decode binding";
  decode_pending->inference.phase = RequestPhase::kDecode;
  decode_pending->inference.sequence_id = 3;
  decode_pending->inference.sequence_generation = 1;
  decode_pending->inference.n_past = 4;
  decode_pending->inference.first_token = 42;
  decode_pending->resolved_backend = backend;

  SchedulerTestAccess sched_acc(scheduler);
  std::vector<std::shared_ptr<Scheduler::PendingRequest>> decode_batch{
      decode_pending};
  sched_acc.ResolveBackends(decode_batch);

  REQUIRE(router->ResolveCalls() == 0);
  REQUIRE(decode_pending->resolved_backend.get() == backend.get());
  REQUIRE(decode_pending->inference.resolved_model == info.id);

  auto fresh_pending = std::make_shared<Scheduler::PendingRequest>();
  fresh_pending->inference.id = 8;
  fresh_pending->inference.model = info.id;
  fresh_pending->inference.prompt = "fresh routing";
  fresh_pending->inference.phase = RequestPhase::kPending;

  std::vector<std::shared_ptr<Scheduler::PendingRequest>> fresh_batch{
      fresh_pending};
  sched_acc.ResolveBackends(fresh_batch);

  REQUIRE(router->ResolveCalls() == 1);
  REQUIRE(fresh_pending->resolved_backend.get() == backend.get());
  REQUIRE(fresh_pending->inference.resolved_model == info.id);
}

TEST_CASE("Scheduler batch selection deduplicates one pending request leaked "
          "into both queues",
          "[scheduler]") {
  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      4, 1024, PagedKVCache::EvictionPolicy::kLRU);
  auto router = std::make_shared<SingleModelRouter>();

  Scheduler scheduler(tokenizer, device, cache, router);

  auto pending = std::make_shared<Scheduler::PendingRequest>();
  pending->inference.id = 42;
  pending->inference.prompt = "duplicate queue entry";
  pending->inference.prompt_tokens =
      tokenizer.Encode(pending->inference.prompt);
  pending->inference.phase = RequestPhase::kPending;
  pending->priority = 0;
  pending->priority_level = 0;
  pending->sequence = 42;
  pending->enqueue_time = std::chrono::steady_clock::now();

  {
    SchedulerTestAccess acc(scheduler);
    std::lock_guard<std::mutex> lock(acc.queue_mutex());
    acc.pending_prefill().push_back(pending);
    acc.pending_decode().push_back(pending);
    auto selection = acc.BuildBatchLocked();

    REQUIRE(selection.pending.size() == 1);
    REQUIRE(selection.pending.front().get() == pending.get());
    REQUIRE(acc.pending_prefill().empty());
    REQUIRE(acc.pending_decode().empty());
  }
}

TEST_CASE("Scheduler token budget accounts decode slices, not full prompts",
          "[scheduler]") {
  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      4, 1024, PagedKVCache::EvictionPolicy::kLRU);
  auto router = std::make_shared<SingleModelRouter>();
  auto backend = std::make_shared<ReadyStubBackend>(" next");

  ModelInfo info;
  info.id = "decode-budget-model";
  info.path = "/tmp/decode-budget.gguf";
  info.backend = "cpu";
  REQUIRE(router->RegisterModel(info, backend));
  REQUIRE(router->SetDefaultModel(info.id));

  FairnessConfig fairness_config;
  fairness_config.max_timeslice_tokens = 1;
  fairness_config.high_priority_threshold = 5;

  Scheduler::Config scheduler_config;
  scheduler_config.max_batch_size = 2;
  scheduler_config.max_batch_tokens = 12;
  scheduler_config.min_batch_size = 2;
  scheduler_config.batch_accumulation_ms = 20;

  Scheduler scheduler(
      tokenizer, device, cache, router, nullptr, nullptr, fairness_config,
      DisaggregatedConfig{},
      ModelSelectionOptions{/*allow_capability_fallback_for_default=*/true,
                            /*require_ready_backend=*/true},
      scheduler_config);

  GlobalMetrics().SetBackend("cpu");
  const int64_t skips_before = ReadBatchTokenBudgetSkipsTotal();

  auto make_request = []() {
    InferenceRequest req;
    req.prompt = "alpha beta gamma delta epsilon";
    req.max_tokens = 20;
    req.priority = 0;
    return req;
  };

  auto fut1 = scheduler.Generate(make_request());
  auto fut2 = scheduler.Generate(make_request());
  auto resp1 = fut1.get();
  auto resp2 = fut2.get();

  REQUIRE_FALSE(resp1.no_backend);
  REQUIRE_FALSE(resp2.no_backend);
  REQUIRE_FALSE(resp1.completion.empty());
  REQUIRE_FALSE(resp2.completion.empty());

  const int64_t skips_after = ReadBatchTokenBudgetSkipsTotal();
  REQUIRE(skips_after == skips_before);
}

TEST_CASE("Scheduler charges stateless admission prompt plus decode budget",
          "[scheduler]") {
  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      4, 1024, PagedKVCache::EvictionPolicy::kLRU);
  auto router = std::make_shared<SingleModelRouter>();
  auto backend = std::make_shared<ReadyStubBackend>(" ok");

  ModelInfo info;
  info.id = "stateless-budget-model";
  info.path = "/tmp/stateless-budget.gguf";
  info.backend = "cpu";
  REQUIRE(router->RegisterModel(info, backend));
  REQUIRE(router->SetDefaultModel(info.id));

  Scheduler::Config scheduler_config;
  // min_batch_size 2 (like the sibling budget test) holds the worker's
  // accumulation window until BOTH requests are queued, so they share one
  // BuildBatchLocked pass and the budget skip is deterministic.
  scheduler_config.max_batch_size = 2;
  scheduler_config.max_batch_tokens = 12;
  scheduler_config.min_batch_size = 2;
  scheduler_config.batch_accumulation_ms = 20;

  Scheduler scheduler(
      tokenizer, device, cache, router, nullptr, nullptr, FairnessConfig{},
      DisaggregatedConfig{},
      ModelSelectionOptions{/*allow_capability_fallback_for_default=*/true,
                            /*require_ready_backend=*/true},
      scheduler_config);

  GlobalMetrics().SetBackend("cpu");
  const int64_t skips_before = ReadBatchTokenBudgetSkipsTotal();

  // Both prompts tokenize to five tokens. The structured-output request
  // runs the stateless legacy Generate() path and executes its whole decode
  // budget in the admitted pass, so admission must charge prompt +
  // max_tokens (25), not the prompt width alone (5). With a 12-token batch
  // budget the pair no longer fits in one selection once the plain request
  // is admitted. (Logprobs requests joined the phased path in ADR-0007
  // Stage 1 and reverted to prompt-width admission — covered by their own
  // test.)
  auto make_request = []() {
    InferenceRequest req;
    req.prompt = "alpha beta gamma delta epsilon";
    req.max_tokens = 20;
    req.priority = 0;
    return req;
  };
  auto plain = make_request();
  auto stateless = make_request();
  stateless.response_format.has_format = true;

  auto fut_plain = scheduler.Generate(std::move(plain));
  auto fut_stateless = scheduler.Generate(std::move(stateless));
  auto resp_plain = fut_plain.get();
  auto resp_stateless = fut_stateless.get();
  REQUIRE_FALSE(resp_plain.no_backend);
  REQUIRE_FALSE(resp_stateless.no_backend);
  // The skipped request is not starved: it is selected alone on the next
  // batch and completes.
  REQUIRE_FALSE(resp_stateless.completion.empty());

  const int64_t skips_after = ReadBatchTokenBudgetSkipsTotal();
  REQUIRE(skips_after == skips_before + 1);
}

TEST_CASE("Scheduler unified mode records decode assembly selection metrics",
          "[scheduler]") {
  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      4, 1024, PagedKVCache::EvictionPolicy::kLRU);
  auto router = std::make_shared<SingleModelRouter>();

  Scheduler scheduler(tokenizer, device, cache, router);

  auto make_pending = [&](int id) {
    auto pending = std::make_shared<Scheduler::PendingRequest>();
    pending->inference.id = id;
    pending->inference.prompt = "decode assembly";
    pending->inference.prompt_tokens =
        tokenizer.Encode(pending->inference.prompt);
    pending->inference.phase = RequestPhase::kDecode;
    pending->inference.n_past = 4;
    pending->priority = 0;
    pending->priority_level = 0;
    pending->sequence = static_cast<uint64_t>(id);
    pending->enqueue_time = std::chrono::steady_clock::now();
    return pending;
  };

  const int64_t ready_before =
      ReadScalarMetric("inferflux_scheduler_decode_assembly_ready_total{mode="
                       "\"unified\",bucket=\"2\"} ");
  const int64_t selected_before =
      ReadScalarMetric("inferflux_scheduler_decode_assembly_selected_total{"
                       "mode=\"unified\",bucket=\"2\"} ");

  {
    SchedulerTestAccess acc(scheduler);
    std::lock_guard<std::mutex> lock(acc.queue_mutex());
    acc.pending_decode().push_back(make_pending(1));
    acc.pending_decode().push_back(make_pending(2));
    auto selection = acc.BuildBatchLocked();
    REQUIRE(selection.pending.size() == 2);
  }

  REQUIRE(ReadScalarMetric("inferflux_scheduler_decode_assembly_ready_total{"
                           "mode=\"unified\",bucket=\"2\"} ") -
              ready_before ==
          1);
  REQUIRE(ReadScalarMetric("inferflux_scheduler_decode_assembly_selected_total{"
                           "mode=\"unified\",bucket=\"2\"} ") -
              selected_before ==
          1);
}

TEST_CASE("Scheduler session handles preserve sequence until lease release",
          "[scheduler]") {
  auto backend = std::make_shared<SessionLeaseStubBackend>("ok");

  {
    SimpleTokenizer tokenizer;
    auto device = std::make_shared<CPUDeviceContext>();
    auto cache = std::make_shared<PagedKVCache>(
        16, 1024, PagedKVCache::EvictionPolicy::kLRU);
    auto router = std::make_shared<SingleModelRouter>();

    ModelInfo info;
    info.id = "session-model";
    info.path = "/tmp/session.gguf";
    info.backend = "cpu";
    REQUIRE(router->RegisterModel(info, backend));
    REQUIRE(router->SetDefaultModel(info.id));

    Scheduler::Config cfg;
    cfg.session_handles.enabled = true;
    cfg.session_handles.ttl_ms = 60000;
    cfg.session_handles.max_sessions = 64;

    Scheduler scheduler(tokenizer, device, cache, router, nullptr, nullptr,
                        FairnessConfig{}, DisaggregatedConfig{},
                        ModelSelectionOptions{}, cfg);

    InferenceRequest req1;
    req1.model = info.id;
    req1.session_id = "session-a";
    req1.prompt = "hello session";
    req1.max_tokens = 2;
    auto resp1 = scheduler.Generate(std::move(req1)).get();
    REQUIRE_FALSE(resp1.no_backend);

    InferenceRequest req2;
    req2.model = info.id;
    req2.session_id = "session-a";
    req2.prompt = "hello session";
    req2.max_tokens = 2;
    auto resp2 = scheduler.Generate(std::move(req2)).get();
    REQUIRE_FALSE(resp2.no_backend);

    // Session-owned sequences should reduce per-request sequence teardown.
    REQUIRE(backend->FreeSequenceCalls() < 2);
  }

  // Scheduler teardown drains session handles and frees retained sequence
  // state.
  REQUIRE(backend->FreeSequenceCalls() >= 1);
}

TEST_CASE("PrepareFairnessDecodeRequeue preserves original prompt state",
          "[scheduler]") {
  InferenceRequest req;
  req.id = 42;
  req.prompt = "seed prompt";
  req.phase = RequestPhase::kPending;
  req.sequence_id = 7;
  req.sequence_generation = 3;
  req.n_past = 11;
  req.fairness.remaining_decode_tokens = 2;
  req.accumulated_output = "AB";

  const auto now = std::chrono::steady_clock::now();
  PrepareFairnessDecodeRequeue(&req, now);

  REQUIRE(req.prompt == "seed prompt");
  REQUIRE(req.accumulated_output == "AB");
  REQUIRE(req.phase == RequestPhase::kDecode);
  REQUIRE(req.enqueue_time == now);
  REQUIRE(req.sequence_id == 7);
  REQUIRE(req.sequence_generation == 3);
}

TEST_CASE("Scheduler runs stateless full-Generate requests in one pass",
          "[scheduler]") {
  // collect_logprobs keeps the request on the legacy Generate() path, which
  // re-prefills the whole prompt per executor pass and cannot resume from KV
  // state. Timeslice slicing such a request made every slice re-evaluate the
  // entire prompt and concatenated independent slice continuations, so the
  // scheduler must run the full decode budget in a single pass.
  auto backend = std::make_shared<PromptRecordingSliceBackend>(
      std::vector<std::string>{"A", "B", "C"});

  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      16, 1024, PagedKVCache::EvictionPolicy::kLRU);
  auto router = std::make_shared<SingleModelRouter>();

  ModelInfo info;
  info.id = "fairness-prompt";
  info.path = "/tmp/fairness-prompt.gguf";
  info.backend = "cpu";
  REQUIRE(router->RegisterModel(info, backend));
  REQUIRE(router->SetDefaultModel(info.id));

  FairnessConfig fairness_config;
  fairness_config.max_timeslice_tokens = 1;

  MetricsRegistry metrics;
  Scheduler::Config scheduler_config;
  scheduler_config.max_batch_size = 1;
  scheduler_config.max_batch_tokens = 8;
  scheduler_config.metrics = &metrics;

  Scheduler scheduler(tokenizer, device, cache, router, nullptr, nullptr,
                      fairness_config, DisaggregatedConfig{},
                      ModelSelectionOptions{}, scheduler_config);

  InferenceRequest req;
  req.model = info.id;
  req.prompt = "seed prompt";
  req.max_tokens = 3;
  req.collect_logprobs = true; // Keep the request on the full Generate path.

  auto result = scheduler.Generate(std::move(req)).get();
  REQUIRE_FALSE(result.no_backend);
  REQUIRE(result.completion == "A");
  REQUIRE(result.prompt_tokens == 40);
  REQUIRE(result.completion_tokens == 1);
  REQUIRE(backend->tokenize_calls == 1);
  // The original prompt is charged exactly once for the single unsliced pass.
  REQUIRE(metrics.RenderPrometheus().find(
              "inferflux_fairness_tokens_total{priority=\"0\"} 41\n") !=
          std::string::npos);
  REQUIRE(backend->SeenPrompts() == std::vector<std::string>{"seed prompt"});
}

TEST_CASE("Scheduler fails fast when distributed enqueue retries are exhausted",
          "[scheduler][distributed]") {
  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      16, 1024, PagedKVCache::EvictionPolicy::kLRU);
  auto router = std::make_shared<SingleModelRouter>();
  auto backend = std::make_shared<SessionLeaseStubBackend>("ok");

  ModelInfo info;
  info.id = "dist-retry-model";
  info.path = "/tmp/dist-retry.gguf";
  info.backend = "cpu";
  REQUIRE(router->RegisterModel(info, backend));
  REQUIRE(router->SetDefaultModel(info.id));

  auto rejecting_transport = std::make_shared<RejectingKVTransport>();
  DisaggregatedConfig disagg_config;
  disagg_config.decode_pool_size = 1;
  disagg_config.kv_transport = rejecting_transport;
  disagg_config.kv_enqueue_max_retries = 1;

  Scheduler scheduler(tokenizer, device, cache, router, nullptr, nullptr,
                      FairnessConfig{}, disagg_config);

  InferenceRequest req;
  req.model = info.id;
  req.prompt = "distributed retry test";
  req.max_tokens = 4;

  auto resp = scheduler.Generate(std::move(req)).get();
  REQUIRE(resp.no_backend);
  REQUIRE(resp.completion.find("distributed_overloaded") != std::string::npos);
  REQUIRE(rejecting_transport->EnqueueCalls() >= 2);
  REQUIRE(backend->FreeSequenceCalls() >= 1);
}

TEST_CASE("Scheduler stamps distributed KV packets with transport ticket ids",
          "[scheduler][distributed]") {
  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      16, 1024, PagedKVCache::EvictionPolicy::kLRU);
  auto router = std::make_shared<SingleModelRouter>();
  auto backend = std::make_shared<SessionLeaseStubBackend>("ok");

  ModelInfo info;
  info.id = "dist-ticket-model";
  info.path = "/tmp/dist-ticket.gguf";
  info.backend = "cpu";
  REQUIRE(router->RegisterModel(info, backend));
  REQUIRE(router->SetDefaultModel(info.id));

  auto transport = std::make_shared<CapturingKVTransport>();
  DisaggregatedConfig disagg_config;
  disagg_config.decode_pool_size = 1;
  disagg_config.kv_transport = transport;
  disagg_config.kv_enqueue_max_retries = 1;

  Scheduler scheduler(tokenizer, device, cache, router, nullptr, nullptr,
                      FairnessConfig{}, disagg_config);

  InferenceRequest req;
  req.model = info.id;
  req.prompt = "distributed ticket test";
  req.max_tokens = 4;

  auto resp = scheduler.Generate(std::move(req)).get();
  REQUIRE_FALSE(resp.no_backend);

  const auto packets = transport->Snapshot();
  REQUIRE_FALSE(packets.empty());
  REQUIRE(packets.front().ticket_id > 0);
  REQUIRE(packets.front().ticket_stage ==
          disaggregated::KVTicketStage::kEnqueued);
  REQUIRE(transport->GetTicketStage(packets.front().ticket_id) ==
          disaggregated::KVTicketStage::kCommitted);
}

TEST_CASE("Scheduler publishes distributed KV request before packet handling",
          "[scheduler][distributed]") {
  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      16, 1024, PagedKVCache::EvictionPolicy::kLRU);
  auto router = std::make_shared<SingleModelRouter>();
  auto backend = std::make_shared<SessionLeaseStubBackend>("ok");

  ModelInfo info;
  info.id = "dist-publication-model";
  info.path = "/tmp/dist-publication.gguf";
  info.backend = "cpu";
  REQUIRE(router->RegisterModel(info, backend));
  REQUIRE(router->SetDefaultModel(info.id));

  auto transport = std::make_shared<CapturingKVTransport>();
  transport->EnablePublicationBarrier();
  DisaggregatedConfig disagg_config;
  disagg_config.decode_pool_size = 1;
  disagg_config.kv_transport = transport;

  GlobalMetrics().SetBackend("cpu");
  const int64_t enqueued_before = ReadDisaggTicketStageTotal("enqueued");
  const int64_t acknowledged_before =
      ReadDisaggTicketStageTotal("acknowledged");
  const int64_t committed_before = ReadDisaggTicketStageTotal("committed");
  const int64_t timed_out_before = ReadDisaggTicketStageTotal("timed_out");

  Scheduler scheduler(tokenizer, device, cache, router, nullptr, nullptr,
                      FairnessConfig{}, disagg_config);
  REQUIRE(WaitForCondition([&] { return scheduler.LiveDecodeWorkers() == 1; }));

  InferenceRequest req;
  req.model = info.id;
  req.prompt = "distributed publication test";
  req.max_tokens = 4;

  auto future = scheduler.Generate(std::move(req));
  const bool packet_visible =
      transport->WaitUntilVisible(std::chrono::milliseconds(1000));
  const bool dequeued_while_publication_paused =
      packet_visible &&
      transport->WaitUntilDequeued(std::chrono::milliseconds(1000));
  const auto packets = transport->Snapshot();
  const uint64_t ticket_id = packets.empty() ? 0 : packets.front().ticket_id;
  const bool matched_while_publication_paused =
      dequeued_while_publication_paused && WaitForCondition([&] {
        return transport->GetTicketStage(ticket_id) ==
               disaggregated::KVTicketStage::kCommitted;
      });
  transport->ReleaseEnqueue();

  const auto resp = future.get();
  const bool ticket_committed = WaitForCondition([&] {
    return transport->GetTicketStage(ticket_id) ==
           disaggregated::KVTicketStage::kCommitted;
  });

  REQUIRE(packet_visible);
  REQUIRE(dequeued_while_publication_paused);
  REQUIRE(matched_while_publication_paused);
  REQUIRE_FALSE(resp.no_backend);
  REQUIRE(ticket_id > 0);
  REQUIRE(ticket_committed);
  REQUIRE(ReadDisaggTicketStageTotal("enqueued") - enqueued_before == 1);
  REQUIRE(ReadDisaggTicketStageTotal("acknowledged") - acknowledged_before ==
          1);
  REQUIRE(ReadDisaggTicketStageTotal("committed") - committed_before == 1);
  REQUIRE(ReadDisaggTicketStageTotal("timed_out") - timed_out_before == 0);
}

TEST_CASE("Scheduler keeps non-split backends on local decode lane",
          "[scheduler][distributed]") {
  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      16, 1024, PagedKVCache::EvictionPolicy::kLRU);
  auto router = std::make_shared<SingleModelRouter>();
  auto backend = std::make_shared<NonSplitHandoffStubBackend>("local-safe");

  ModelInfo info;
  info.id = "local-safe-model";
  info.path = "/tmp/local-safe.gguf";
  info.backend = "cuda";
  REQUIRE(router->RegisterModel(info, backend));
  REQUIRE(router->SetDefaultModel(info.id));

  auto transport = std::make_shared<CapturingKVTransport>();
  DisaggregatedConfig disagg_config;
  disagg_config.decode_pool_size = 1;
  disagg_config.kv_transport = transport;

  GlobalMetrics().SetBackend("cpu");
  const int64_t enqueued_before = ReadDisaggTicketStageTotal("enqueued");

  Scheduler scheduler(tokenizer, device, cache, router, nullptr, nullptr,
                      FairnessConfig{}, disagg_config);

  InferenceRequest req;
  req.model = info.id;
  req.prompt = "split lane safety test";
  req.max_tokens = 4;

  auto resp = scheduler.Generate(std::move(req)).get();
  REQUIRE_FALSE(resp.no_backend);
  REQUIRE(resp.completion == "local-safe");
  REQUIRE(transport->Snapshot().empty());
  REQUIRE(ReadDisaggTicketStageTotal("enqueued") - enqueued_before == 0);
}

TEST_CASE("Split handoff releases source and destination leases",
          "[scheduler][distributed][cache_ownership]") {
  const bool local = GENERATE(false, true);
  CAPTURE(local);
  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      16, 1024, PagedKVCache::EvictionPolicy::kLRU);
  auto router = std::make_shared<SingleModelRouter>();
  auto backend = std::make_shared<ProcessLocalSplitStubBackend>("ok");

  ModelInfo info;
  info.id = "process-local-split-model";
  info.path = "/tmp/process-local-split.gguf";
  info.backend = "cuda";
  REQUIRE(router->RegisterModel(info, backend));
  REQUIRE(router->SetDefaultModel(info.id));

  auto transport = std::make_shared<CapturingKVTransport>(local);
  DisaggregatedConfig disagg_config;
  disagg_config.decode_pool_size = 1;
  disagg_config.kv_transport = transport;
  disagg_config.kv_enqueue_max_retries = 1;

  Scheduler scheduler(tokenizer, device, cache, router, nullptr, nullptr,
                      FairnessConfig{}, disagg_config);

  const auto initial_slots = scheduler.SlotManager()->GetFreeSlotCount();
  InferenceRequest req;
  req.model = info.id;
  req.prompt = "process local split handoff test";
  req.max_tokens = 4;

  auto resp = scheduler.Generate(std::move(req)).get();
  REQUIRE_FALSE(resp.no_backend);
  REQUIRE(resp.completion == "ok");

  const auto packets = transport->Snapshot();
  REQUIRE_FALSE(packets.empty());
  REQUIRE(packets.front().sequence_id >= 0);
  REQUIRE(packets.front().kv_blob.empty() == local);
  REQUIRE(backend->SerializeCalls() == (local ? 0 : 1));
  REQUIRE(backend->HydrateCalls() == (local ? 0 : 1));
  CHECK(scheduler.SlotManager()->GetFreeSlotCount() == initial_slots);
  CHECK(cache->NumFreeBlocks() == 16);
}

TEST_CASE("Scheduler advances distributed KV ticket to committed on dequeue",
          "[scheduler][distributed]") {
  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      16, 1024, PagedKVCache::EvictionPolicy::kLRU);
  auto router = std::make_shared<SingleModelRouter>();
  auto backend = std::make_shared<SessionLeaseStubBackend>("ok");

  ModelInfo info;
  info.id = "dist-ticket-stage-model";
  info.path = "/tmp/dist-ticket-stage.gguf";
  info.backend = "cpu";
  REQUIRE(router->RegisterModel(info, backend));
  REQUIRE(router->SetDefaultModel(info.id));

  auto transport = std::make_shared<CapturingKVTransport>();
  DisaggregatedConfig disagg_config;
  disagg_config.decode_pool_size = 1;
  disagg_config.kv_transport = transport;
  disagg_config.kv_enqueue_max_retries = 1;

  Scheduler scheduler(tokenizer, device, cache, router, nullptr, nullptr,
                      FairnessConfig{}, disagg_config);

  GlobalMetrics().SetBackend("cpu");
  const int64_t enqueued_before = ReadDisaggTicketStageTotal("enqueued");
  const int64_t acknowledged_before =
      ReadDisaggTicketStageTotal("acknowledged");
  const int64_t committed_before = ReadDisaggTicketStageTotal("committed");

  InferenceRequest req;
  req.model = info.id;
  req.prompt = "distributed ticket stage test";
  req.max_tokens = 4;

  auto resp = scheduler.Generate(std::move(req)).get();
  REQUIRE_FALSE(resp.no_backend);

  const auto packets = transport->Snapshot();
  REQUIRE_FALSE(packets.empty());
  REQUIRE(transport->GetTicketStage(packets.front().ticket_id) ==
          disaggregated::KVTicketStage::kCommitted);
  REQUIRE(ReadDisaggTicketStageTotal("enqueued") - enqueued_before == 1);
  REQUIRE(ReadDisaggTicketStageTotal("acknowledged") - acknowledged_before ==
          1);
  REQUIRE(ReadDisaggTicketStageTotal("committed") - committed_before == 1);
}

TEST_CASE("Scheduler marks unmatched distributed KV tickets as timed out",
          "[scheduler][distributed]") {
  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      16, 1024, PagedKVCache::EvictionPolicy::kLRU);
  auto router = std::make_shared<SingleModelRouter>();
  auto backend = std::make_shared<SessionLeaseStubBackend>("ok");
  auto transport = std::make_shared<CapturingKVTransport>();

  ModelInfo info;
  info.id = "dist-ticket-timeout-model";
  info.path = "/tmp/dist-ticket-timeout.gguf";
  info.backend = "cpu";
  REQUIRE(router->RegisterModel(info, backend));
  REQUIRE(router->SetDefaultModel(info.id));

  DisaggregatedConfig disagg_config;
  disagg_config.decode_pool_size = 1;
  disagg_config.kv_transport = transport;
  disagg_config.kv_enqueue_max_retries = 1;

  Scheduler scheduler(tokenizer, device, cache, router, nullptr, nullptr,
                      FairnessConfig{}, disagg_config);

  GlobalMetrics().SetBackend("cpu");
  const int64_t enqueued_before = ReadDisaggTicketStageTotal("enqueued");
  const int64_t acknowledged_before =
      ReadDisaggTicketStageTotal("acknowledged");
  const int64_t timed_out_before = ReadDisaggTicketStageTotal("timed_out");
  transport->RewriteDequeuedRequestId(999999);

  InferenceRequest req;
  req.model = info.id;
  req.prompt = "distributed ticket timeout test";
  req.max_tokens = 4;

  auto resp = scheduler.Generate(std::move(req)).get();
  REQUIRE_FALSE(resp.no_backend);

  const auto packets = transport->Snapshot();
  REQUIRE_FALSE(packets.empty());
  REQUIRE(transport->GetTicketStage(packets.front().ticket_id) ==
          disaggregated::KVTicketStage::kTimedOut);
  REQUIRE(ReadDisaggTicketStageTotal("enqueued") - enqueued_before == 1);
  REQUIRE(ReadDisaggTicketStageTotal("acknowledged") - acknowledged_before ==
          1);
  REQUIRE(ReadDisaggTicketStageTotal("timed_out") - timed_out_before == 1);
}

TEST_CASE(
    "Scheduler drains transport-only KV tickets without decode queue work",
    "[scheduler][distributed]") {
  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      16, 1024, PagedKVCache::EvictionPolicy::kLRU);
  auto transport = std::make_shared<CapturingKVTransport>();

  DisaggregatedConfig disagg_config;
  disagg_config.decode_pool_size = 1;
  disagg_config.kv_transport = transport;

  Scheduler scheduler(tokenizer, device, cache, nullptr, nullptr, nullptr,
                      FairnessConfig{}, disagg_config);

  GlobalMetrics().SetBackend("cpu");
  const int64_t acknowledged_before =
      ReadDisaggTicketStageTotal("acknowledged");
  const int64_t timed_out_before = ReadDisaggTicketStageTotal("timed_out");

  disaggregated::KVPacket packet;
  packet.request_id = 424242;
  packet.ticket_id = 888;
  packet.ticket_stage = disaggregated::KVTicketStage::kEnqueued;
  packet.n_past = 3;
  transport->InjectPacket(std::move(packet));

  REQUIRE(WaitForCondition([&]() {
    return transport->GetTicketStage(888) ==
           disaggregated::KVTicketStage::kTimedOut;
  }));
  REQUIRE(WaitForCondition([&]() {
    return ReadDisaggTicketStageTotal("acknowledged") - acknowledged_before ==
               1 &&
           ReadDisaggTicketStageTotal("timed_out") - timed_out_before == 1;
  }));
}

TEST_CASE("FairnessController evaluation", "[fairness]") {
  FairnessConfig cfg;
  cfg.enable_preemption = true;
  cfg.high_priority_threshold = 5;
  FairnessController controller(cfg);

  InferenceRequest low, high;
  low.fairness.priority_level = 1;
  high.fairness.priority_level = 10;

  std::vector<FairnessEntry> batch{{&low, 1, 0}};
  std::vector<FairnessEntry> queue{{&high, 10, 0}};

  auto decision = controller.Evaluate(batch, queue);
  REQUIRE(decision.swap);
}

TEST_CASE("Scheduler fairness preemption keeps decode requests on decode queue",
          "[scheduler][fairness]") {
  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      4, 1024, PagedKVCache::EvictionPolicy::kLRU);

  FairnessConfig cfg;
  cfg.enable_preemption = true;
  cfg.high_priority_threshold = 5;

  Scheduler scheduler(tokenizer, device, cache, nullptr, nullptr, nullptr, cfg);

  auto decode_pending = std::make_shared<Scheduler::PendingRequest>();
  decode_pending->priority = 1;
  decode_pending->inference.priority = 1;
  decode_pending->inference.fairness.priority_level = 1;
  decode_pending->inference.id = 101;
  decode_pending->inference.phase = RequestPhase::kDecode;
  decode_pending->inference.sequence_id = 6;
  decode_pending->inference.sequence_generation = 7;
  decode_pending->inference.n_past = 12;
  decode_pending->inference.fairness.remaining_decode_tokens = 16;

  auto high_pending = std::make_shared<Scheduler::PendingRequest>();
  high_pending->priority = 10;
  high_pending->inference.priority = 10;
  high_pending->inference.fairness.priority_level = 10;
  high_pending->inference.id = 202;
  high_pending->inference.phase = RequestPhase::kPending;

  SchedulerTestAccess acc(scheduler);
  // The Scheduler constructor starts WorkerLoop, which drains these queues
  // under queue_mutex_. Drive ApplyFairness and assert under the same lock
  // — otherwise the worker races the assertions (deterministically lost on
  // the macOS CI runners; won on Linux by scheduling luck).
  std::lock_guard<std::mutex> queue_lock(acc.queue_mutex());
  acc.pending_prefill().push_back(high_pending);

  Scheduler::BatchSelection selection;
  selection.pending.push_back(decode_pending);

  acc.ApplyFairness(&selection);

  REQUIRE(selection.pending.size() == 1);
  REQUIRE(selection.pending[0] == high_pending);
  REQUIRE(acc.pending_prefill().empty());
  REQUIRE(acc.pending_decode().size() == 1);
  REQUIRE(acc.pending_decode()[0] == decode_pending);
  REQUIRE(decode_pending->inference.phase == RequestPhase::kDecode);
  REQUIRE(decode_pending->inference.sequence_id == 6);
  REQUIRE(decode_pending->inference.sequence_generation == 7);
  REQUIRE(decode_pending->inference.n_past == 12);
  REQUIRE(decode_pending->inference.fairness.remaining_decode_tokens == 16);
}

TEST_CASE(
    "Scheduler falls back to compatible backend for default model routing",
    "[scheduler]") {
  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      4, 1024, PagedKVCache::EvictionPolicy::kLRU);
  auto router = std::make_shared<SingleModelRouter>();

  ModelInfo cuda_info;
  cuda_info.id = "shared-cuda";
  cuda_info.path = "/tmp/shared.gguf";
  cuda_info.backend = "cuda";
  REQUIRE(router->RegisterModel(
      cuda_info, std::make_shared<ReadyStubBackend>("from-cuda")));

  ModelInfo cpu_info;
  cpu_info.id = "shared-cpu";
  cpu_info.path = "/tmp/shared.gguf";
  cpu_info.backend = "cpu";
  REQUIRE(router->RegisterModel(
      cpu_info, std::make_shared<ReadyStubBackend>("from-cpu")));
  REQUIRE(router->SetDefaultModel("shared-cuda"));

  auto *primary = router->Resolve("shared-cuda");
  REQUIRE(primary != nullptr);
  primary->capabilities.supports_logprobs = false;

  Scheduler scheduler(tokenizer, device, cache, router);

  InferenceRequest req;
  req.prompt = "hello";
  req.max_tokens = 4;
  req.collect_logprobs = true;

  auto resp = scheduler.Generate(req).get();
  REQUIRE_FALSE(resp.no_backend);
  REQUIRE(resp.model_id == "shared-cpu");
  REQUIRE_FALSE(resp.completion.empty());
}

TEST_CASE("Scheduler routes streaming requests to streaming-capable backend",
          "[scheduler]") {
  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      4, 1024, PagedKVCache::EvictionPolicy::kLRU);
  auto router = std::make_shared<SingleModelRouter>();

  ModelInfo cuda_info;
  cuda_info.id = "shared-cuda";
  cuda_info.path = "/tmp/shared.gguf";
  cuda_info.backend = "cuda";
  REQUIRE(router->RegisterModel(
      cuda_info, std::make_shared<ReadyStubBackend>("from-cuda")));

  ModelInfo cpu_info;
  cpu_info.id = "shared-cpu";
  cpu_info.path = "/tmp/other.gguf";
  cpu_info.backend = "cpu";
  REQUIRE(router->RegisterModel(
      cpu_info, std::make_shared<ReadyStubBackend>("from-cpu")));
  REQUIRE(router->SetDefaultModel("shared-cuda"));

  auto *primary = router->Resolve("shared-cuda");
  REQUIRE(primary != nullptr);
  primary->capabilities.supports_streaming = false;

  Scheduler scheduler(tokenizer, device, cache, router);

  InferenceRequest req;
  req.prompt = "hello";
  req.max_tokens = 4;
  req.stream = true;

  auto resp = scheduler.Generate(req).get();
  REQUIRE_FALSE(resp.no_backend);
  REQUIRE(resp.model_id == "shared-cpu");
  REQUIRE_FALSE(resp.completion.empty());
}

TEST_CASE("Scheduler respects same-path fallback routing scope",
          "[scheduler]") {
  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      4, 1024, PagedKVCache::EvictionPolicy::kLRU);
  auto router = std::make_shared<SingleModelRouter>();

  ModelInfo primary;
  primary.id = "default-cuda";
  primary.path = "/tmp/shared.gguf";
  primary.backend = "cuda";
  REQUIRE(router->RegisterModel(
      primary, std::make_shared<ReadyStubBackend>("from-cuda")));

  ModelInfo cross_path_fallback;
  cross_path_fallback.id = "other-cpu";
  cross_path_fallback.path = "/tmp/other.gguf";
  cross_path_fallback.backend = "cpu";
  REQUIRE(router->RegisterModel(
      cross_path_fallback, std::make_shared<ReadyStubBackend>("from-cpu")));
  REQUIRE(router->SetDefaultModel(primary.id));

  auto *resolved_primary = router->Resolve(primary.id);
  REQUIRE(resolved_primary != nullptr);
  resolved_primary->capabilities.supports_logprobs = false;

  ModelSelectionOptions selection_options;
  selection_options.allow_capability_fallback_for_default = true;
  selection_options.require_ready_backend = true;
  selection_options.capability_fallback_scope =
      CapabilityFallbackScope::kSamePathOnly;

  Scheduler scheduler(tokenizer, device, cache, router, nullptr, nullptr,
                      FairnessConfig{}, DisaggregatedConfig{},
                      selection_options);

  InferenceRequest req;
  req.prompt = "hello";
  req.max_tokens = 4;
  req.collect_logprobs = true;

  auto resp = scheduler.Generate(req).get();
  REQUIRE(resp.no_backend);
  REQUIRE(resp.model_id.empty());
  REQUIRE(resp.completion.find("logprobs") != std::string::npos);
}

TEST_CASE("Scheduler applies runtime routing policy updates", "[scheduler]") {
  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      4, 1024, PagedKVCache::EvictionPolicy::kLRU);
  auto router = std::make_shared<SingleModelRouter>();

  ModelInfo primary;
  primary.id = "default-cuda";
  primary.path = "/tmp/shared.gguf";
  primary.backend = "cuda";
  REQUIRE(router->RegisterModel(
      primary, std::make_shared<ReadyStubBackend>("from-cuda")));

  ModelInfo cross_path_fallback;
  cross_path_fallback.id = "other-cpu";
  cross_path_fallback.path = "/tmp/other.gguf";
  cross_path_fallback.backend = "cpu";
  REQUIRE(router->RegisterModel(
      cross_path_fallback, std::make_shared<ReadyStubBackend>("from-cpu")));
  REQUIRE(router->SetDefaultModel(primary.id));

  auto *resolved_primary = router->Resolve(primary.id);
  REQUIRE(resolved_primary != nullptr);
  resolved_primary->capabilities.supports_logprobs = false;

  ModelSelectionOptions selection_options;
  selection_options.allow_capability_fallback_for_default = true;
  selection_options.require_ready_backend = true;
  selection_options.capability_fallback_scope =
      CapabilityFallbackScope::kAnyCompatible;

  Scheduler scheduler(tokenizer, device, cache, router, nullptr, nullptr,
                      FairnessConfig{}, DisaggregatedConfig{},
                      selection_options);

  InferenceRequest req_before;
  req_before.prompt = "hello";
  req_before.max_tokens = 4;
  req_before.collect_logprobs = true;
  auto resp_before = scheduler.Generate(req_before).get();
  REQUIRE_FALSE(resp_before.no_backend);
  REQUIRE(resp_before.model_id == "other-cpu");

  ModelSelectionOptions tightened = selection_options;
  tightened.capability_fallback_scope = CapabilityFallbackScope::kSamePathOnly;
  scheduler.UpdateModelSelectionOptions(tightened);

  auto snapshot = scheduler.ModelSelectionOptionsSnapshot();
  REQUIRE(snapshot.capability_fallback_scope ==
          CapabilityFallbackScope::kSamePathOnly);

  InferenceRequest req_after;
  req_after.prompt = "hello";
  req_after.max_tokens = 4;
  req_after.collect_logprobs = true;
  auto resp_after = scheduler.Generate(req_after).get();
  REQUIRE(resp_after.no_backend);
  REQUIRE(resp_after.completion.find("logprobs") != std::string::npos);
}

TEST_CASE("Scheduler does not auto-fallback for explicit model requests",
          "[scheduler]") {
  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      4, 1024, PagedKVCache::EvictionPolicy::kLRU);
  auto router = std::make_shared<SingleModelRouter>();

  ModelInfo cuda_info;
  cuda_info.id = "shared-cuda";
  cuda_info.path = "/tmp/shared.gguf";
  cuda_info.backend = "cuda";
  REQUIRE(router->RegisterModel(
      cuda_info, std::make_shared<ReadyStubBackend>("from-cuda")));

  ModelInfo cpu_info;
  cpu_info.id = "shared-cpu";
  cpu_info.path = "/tmp/shared.gguf";
  cpu_info.backend = "cpu";
  REQUIRE(router->RegisterModel(
      cpu_info, std::make_shared<ReadyStubBackend>("from-cpu")));
  REQUIRE(router->SetDefaultModel("shared-cuda"));

  auto *primary = router->Resolve("shared-cuda");
  REQUIRE(primary != nullptr);
  primary->capabilities.supports_logprobs = false;

  Scheduler scheduler(tokenizer, device, cache, router);

  InferenceRequest req;
  req.model = "shared-cuda";
  req.prompt = "hello";
  req.max_tokens = 4;
  req.collect_logprobs = true;

  auto resp = scheduler.Generate(req).get();
  REQUIRE(resp.no_backend);
  REQUIRE(resp.model_id.empty());
  REQUIRE(resp.completion.find("logprobs") != std::string::npos);
}

TEST_CASE("Scheduler batch policy parse and stringify are stable",
          "[scheduler]") {
  REQUIRE(SchedulerBatchPolicyToString(SchedulerBatchPolicy::kPriorityAge) ==
          "priority_age");
  REQUIRE(SchedulerBatchPolicyToString(SchedulerBatchPolicy::kLpmPriority) ==
          "lpm_priority");
  REQUIRE(
      SchedulerBatchPolicyToString(SchedulerBatchPolicy::kThroughputBalanced) ==
      "throughput_balanced");

  REQUIRE(IsSchedulerBatchPolicyValue("priority_age"));
  REQUIRE(IsSchedulerBatchPolicyValue("LPM_PRIORITY"));
  REQUIRE(IsSchedulerBatchPolicyValue("throughput_balanced"));
  REQUIRE_FALSE(IsSchedulerBatchPolicyValue("unknown_policy"));

  REQUIRE(ParseSchedulerBatchPolicy("priority_age") ==
          SchedulerBatchPolicy::kPriorityAge);
  REQUIRE(ParseSchedulerBatchPolicy("lpm_priority") ==
          SchedulerBatchPolicy::kLpmPriority);
  REQUIRE(ParseSchedulerBatchPolicy("THROUGHPUT_BALANCED") ==
          SchedulerBatchPolicy::kThroughputBalanced);
  REQUIRE(ParseSchedulerBatchPolicy(
              "invalid", SchedulerBatchPolicy::kThroughputBalanced) ==
          SchedulerBatchPolicy::kThroughputBalanced);
}

TEST_CASE("Scheduler preserves configured batch policy", "[scheduler]") {
  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      4, 1024, PagedKVCache::EvictionPolicy::kLRU);

  Scheduler::Config cfg;
  cfg.batch_policy = SchedulerBatchPolicy::kLpmPriority;
  cfg.decode_burst_tokens = 3;
  cfg.chunked_prefill_tokens = 96;
  cfg.mixed_prefill_budget_ratio = 0.4;
  Scheduler scheduler(tokenizer, device, cache, nullptr, nullptr, nullptr,
                      FairnessConfig{}, DisaggregatedConfig{},
                      ModelSelectionOptions{}, cfg);

  REQUIRE(scheduler.BatchPolicy() == SchedulerBatchPolicy::kLpmPriority);
  REQUIRE(scheduler.DecodeBurstTokens() == 3);
  REQUIRE(scheduler.ChunkedPrefillTokens() == 96);
  REQUIRE(scheduler.MixedPrefillBudgetRatio() ==
          Catch::Approx(0.4).epsilon(1e-6));
}

TEST_CASE("Scheduler normalizes mixed-step tuning bounds", "[scheduler]") {
  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      4, 1024, PagedKVCache::EvictionPolicy::kLRU);

  Scheduler::Config cfg;
  cfg.decode_burst_tokens = -7;
  cfg.chunked_prefill_tokens = 0;
  cfg.mixed_prefill_budget_ratio = 2.5;
  Scheduler scheduler(tokenizer, device, cache, nullptr, nullptr, nullptr,
                      FairnessConfig{}, DisaggregatedConfig{},
                      ModelSelectionOptions{}, cfg);

  REQUIRE(scheduler.DecodeBurstTokens() == 0);
  REQUIRE(scheduler.ChunkedPrefillTokens() == 1);
  REQUIRE(scheduler.MixedPrefillBudgetRatio() ==
          Catch::Approx(1.0).epsilon(1e-6));
}

TEST_CASE("Scheduler lpm policy prioritizes prefix-affinity request",
          "[scheduler]") {
  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      8, 1024, PagedKVCache::EvictionPolicy::kLRU);
  auto router = std::make_shared<SingleModelRouter>();
  auto prefix_cache = std::make_shared<RadixPrefixCache>(
      cache, [](int, std::shared_ptr<inferflux::BackendInterface>) {},
      RadixPrefixCacheLimits{1024, 32});

  auto cold_backend = std::make_shared<AsyncLaneStubBackend>("cold");
  auto hot_backend = std::make_shared<AsyncLaneStubBackend>("hot");

  ModelInfo cold_info;
  cold_info.id = "cold-model";
  cold_info.path = "/tmp/cold.gguf";
  cold_info.backend = "cpu";
  REQUIRE(router->RegisterModel(cold_info, cold_backend));

  ModelInfo hot_info;
  hot_info.id = "hot-model";
  hot_info.path = "/tmp/hot.gguf";
  hot_info.backend = "cpu";
  REQUIRE(router->RegisterModel(hot_info, hot_backend));
  REQUIRE(router->SetDefaultModel(cold_info.id));

  const std::string hot_prompt = "prefix hot prompt";
  auto hot_tokens = tokenizer.Encode(hot_prompt);
  prefix_cache->Insert(hot_tokens, {101}, 7, hot_backend);

  Scheduler::Config cfg;
  cfg.max_batch_size = 1;
  cfg.batch_policy = SchedulerBatchPolicy::kLpmPriority;

  Scheduler scheduler(tokenizer, device, cache, router, nullptr, prefix_cache,
                      FairnessConfig{}, DisaggregatedConfig{},
                      ModelSelectionOptions{}, cfg);

  // Both candidates must be visible at the same selection boundary. A
  // one-slot worker is free to dispatch immediately after Generate().
  SchedulerTestAccess access(scheduler);
  auto candidate = [&](const std::string &model, const std::string &prompt,
                       int sequence) {
    auto pending = SchedulerTestAccess::MakePendingRequest();
    auto &req = pending->inference;
    req.id = pending->sequence = sequence;
    req.model = model;
    req.prompt = prompt;
    req.prompt_tokens = tokenizer.Encode(prompt);
    req.max_tokens = req.fairness.remaining_decode_tokens = 2;
    req.enqueue_time = pending->enqueue_time = std::chrono::steady_clock::now();
    return pending;
  };
  auto cold = candidate(cold_info.id, "cold request prompt", 1);
  auto hot = candidate(hot_info.id, hot_prompt, 2);
  auto cold_future = cold->promise.get_future();
  auto hot_future = hot->promise.get_future();
  {
    std::lock_guard<std::mutex> lock(access.queue_mutex());
    access.pending_prefill().push_back(cold);
    access.pending_prefill().push_back(hot);
  }
  access.notify_prefill();

  auto cold_resp = cold_future.get();
  auto hot_resp = hot_future.get();
  REQUIRE_FALSE(cold_resp.no_backend);
  REQUIRE_FALSE(hot_resp.no_backend);

  REQUIRE(hot_backend->FirstSubmissionTicket() > 0);
  REQUIRE(cold_backend->FirstSubmissionTicket() > 0);
  REQUIRE(hot_backend->FirstSubmissionTicket() <
          cold_backend->FirstSubmissionTicket());
}

TEST_CASE("Scheduler rejects requests exceeding the KV context budget",
          "[scheduler]") {
  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      4, 1024, PagedKVCache::EvictionPolicy::kLRU);
  auto router = std::make_shared<SingleModelRouter>();
  auto backend = std::make_shared<ReadyStubBackend>("ok");

  ModelInfo info;
  info.id = "cap-model";
  info.path = "/tmp/cap.gguf";
  info.backend = "cuda";
  REQUIRE(router->RegisterModel(info, backend));
  REQUIRE(router->SetDefaultModel(info.id));

  MetricsRegistry metrics;
  metrics.SetInferfluxCudaKvMaxSeq(/*max_seq=*/16);

  Scheduler::Config config;
  config.metrics = &metrics;
  config.session_handles.enabled = true;
  Scheduler scheduler(tokenizer, device, cache, router,
                      /*speculative_decoder=*/nullptr,
                      /*prefix_cache=*/nullptr, /*fairness_config=*/{},
                      /*disagg_config=*/{},
                      /*model_selection_options=*/ModelSelectionOptions{},
                      config);

  InferenceRequest req;
  req.session_id = "retry";
  req.prompt = "hello";
  req.max_tokens = 1 << 20;
  auto resp = scheduler.Generate(std::move(req)).get();

  REQUIRE(resp.no_backend);
  REQUIRE(resp.completion.find("context_overflow") != std::string::npos);

  // A rejected request must leave the session available for a smaller retry.
  const auto slots = scheduler.SlotManager()->GetFreeSlotCount();
  InferenceRequest retry;
  retry.session_id = "retry";
  retry.prompt = "hello";
  retry.max_tokens = 1;
  REQUIRE_FALSE(scheduler.Generate(std::move(retry)).get().no_backend);
  CHECK(scheduler.SlotManager()->GetFreeSlotCount() == slots - 1);
}

TEST_CASE("Scheduler clamps admission to native KV slot capacity",
          "[scheduler]") {
  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      4, 1024, PagedKVCache::EvictionPolicy::kLRU);

  MetricsRegistry metrics;
  metrics.SetInferfluxCudaKvCacheOccupancy(/*active=*/0, /*max=*/16);

  Scheduler::Config config;
  config.max_batch_size = 32;
  config.metrics = &metrics;
  Scheduler scheduler(tokenizer, device, cache, nullptr,
                      /*speculative_decoder=*/nullptr,
                      /*prefix_cache=*/nullptr, /*fairness_config=*/{},
                      /*disagg_config=*/{},
                      /*model_selection_options=*/ModelSelectionOptions{},
                      config);

  SchedulerTestAccess access(scheduler);
  // The slot manager — not just the batch width — is bounded by the published
  // KV capacity: raw slot ids index the native KV cache without a bounds
  // check, and retained leases keep high ids circulating.
  REQUIRE(access.slot_manager() != nullptr);
  REQUIRE(access.slot_manager()->GetMaxSlots() == 16);
  REQUIRE(access.max_batch_size() == 16);
}

TEST_CASE("Scheduler keeps default admission without a native KV capacity",
          "[scheduler]") {
  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      4, 1024, PagedKVCache::EvictionPolicy::kLRU);

  MetricsRegistry metrics;
  // No native backend published a capacity (stays 0).

  Scheduler::Config config;
  config.max_batch_size = 32;
  config.metrics = &metrics;
  Scheduler scheduler(tokenizer, device, cache, nullptr,
                      /*speculative_decoder=*/nullptr,
                      /*prefix_cache=*/nullptr, /*fairness_config=*/{},
                      /*disagg_config=*/{},
                      /*model_selection_options=*/ModelSelectionOptions{},
                      config);

  SchedulerTestAccess access(scheduler);
  REQUIRE(access.slot_manager()->GetMaxSlots() == 128);
  REQUIRE(access.max_batch_size() == 32);
}

TEST_CASE("Scheduler fits all model capacities independently of load order",
          "[scheduler]") {
  class CapacityBackend : public ReadyStubBackend {
  public:
    explicit CapacityBackend(int capacity)
        : ReadyStubBackend("ok"), capacity_(capacity) {}
    int SequenceCapacity() const override { return capacity_; }

  private:
    int capacity_;
  };
  for (const bool small_first : {true, false}) {
    SimpleTokenizer tokenizer;
    auto router = std::make_shared<SingleModelRouter>();
    for (int capacity :
         (small_first ? std::vector<int>{16, 32} : std::vector<int>{32, 16})) {
      ModelInfo info;
      info.id = std::to_string(capacity);
      info.ready = true;
      REQUIRE(router->RegisterModel(
          info, std::make_shared<CapacityBackend>(capacity)));
    }
    MetricsRegistry metrics;
    metrics.SetInferfluxCudaKvMaxSequences(32);
    Scheduler::Config config;
    config.max_batch_size = 32;
    config.metrics = &metrics;
    Scheduler scheduler(tokenizer, std::make_shared<CPUDeviceContext>(),
                        std::make_shared<PagedKVCache>(
                            4, 1024, PagedKVCache::EvictionPolicy::kLRU),
                        router, nullptr, nullptr, {}, {},
                        ModelSelectionOptions{}, config);
    SchedulerTestAccess access(scheduler);
    REQUIRE(access.slot_manager()->GetMaxSlots() == 16);
    REQUIRE(access.max_batch_size() == 16);
  }
}

// ---------------------------------------------------------------------------
// Issue #161: sequence-position consistency across slot reuse
// ---------------------------------------------------------------------------

// Simulates llama.cpp's batch-init position check: a chunk submitted at
// n_past is only valid when the sequence's resident KV ends exactly at
// n_past - 1. Records violations instead of failing so the invariant can be
// asserted. Optionally models hybrid (conv/recurrent) memory whose partial
// trims fail, mirroring LFM2.5-8B-A1B.
class PositionCheckingBackend : public LlamaCppBackend {
public:
  std::map<int, int> pos_max; // seq -> last resident position (-1 = empty)
  bool clear_zero_on_generate = false;
  bool hybrid_trim_fails = false;
  bool defer_prefill = false;
  bool split_decode = false;
  bool fail_phased_prefill = false;
  bool fail_full_prefill = false;
  int full_prefill_calls = 0;
  int position_violations = 0;
  int unified_calls = 0;
  int generate_calls = 0;

  std::string Name() const override { return "position_checking"; }
  bool LoadModel(const std::filesystem::path &,
                 const LlamaBackendConfig &) override {
    return true;
  }
  bool IsReady() const override { return true; }
  int TokenCount(const std::string &) const override { return 5; }
  std::vector<int> TokenizeForCache(const std::string &) const override {
    // 40 tokens: above kMinPrefixTokens (32) so radix donation genuinely
    // happens in the scheduler flow.
    return std::vector<int>(40, 7);
  }
  int UnifiedBatchTokenCapacity() const override { return 512; }
  bool SupportsAsyncUnifiedBatch() const override { return defer_prefill; }
  bool SupportsSplitPrefillDecodeHandoff() const override {
    return split_decode;
  }

  PrefillResult PrefillPartial(const std::string &, int, int) override {
    return {}; // Exercise the final full-prompt recovery when phased fails.
  }

  PrefillResult Prefill(const std::string &, int sequence) override {
    ++full_prefill_calls;
    if (fail_full_prefill) {
      return {};
    }
    pos_max[sequence] = 39;
    PrefillResult out;
    out.ok = true;
    out.n_past = 40;
    out.first_token = 42;
    out.first_piece = "x";
    return out;
  }

  bool CopySequencePrefix(int, int dst_seq, int n_tokens) override {
    if (hybrid_trim_fails) {
      // Hybrid memory: full clear succeeds, the partial trim cannot.
      pos_max[dst_seq] = -1;
      return false;
    }
    pos_max[dst_seq] = n_tokens - 1;
    return true;
  }

  bool TruncateSequence(int sequence_id, int keep_from) override {
    if (keep_from > 0 && hybrid_trim_fails) {
      pos_max[sequence_id] = -1;
      return false;
    }
    pos_max[sequence_id] = keep_from - 1;
    return true;
  }

  void FreeSequence(int sequence_id) override { pos_max[sequence_id] = -1; }

  std::vector<UnifiedBatchOutput>
  ExecuteUnifiedBatch(const std::vector<UnifiedBatchInput> &inputs) override {
    ++unified_calls;
    std::vector<UnifiedBatchOutput> outputs;
    for (const auto &in : inputs) {
      if (fail_phased_prefill && in.tokens.size() > 1) {
        return {};
      }
      const int xmax =
          pos_max.count(in.sequence_id) ? pos_max[in.sequence_id] : -1;
      if (in.n_past != xmax + 1) {
        // llama-batch.cpp would reject: "inconsistent sequence positions".
        ++position_violations;
        return {};
      }
      pos_max[in.sequence_id] =
          in.n_past + static_cast<int>(in.tokens.size()) - 1;
      UnifiedBatchOutput out;
      out.ok = true;
      if (in.request_logits) {
        out.token = 42;
        out.piece = "x";
        if (in.logprob_top_n >= 0) {
          out.step_logprob.token = "x";
          out.step_logprob.logprob = -1.0f;
          out.has_step_logprob = true;
        }
      }
      outputs.push_back(out);
    }
    return outputs;
  }

  std::string
  Generate(const std::string &, int,
           const std::function<bool(const std::string &, const TokenLogprob *)>
               &on_chunk,
           const std::function<bool()> &, int, std::vector<TokenLogprob> *,
           const std::vector<std::string> &, int * = nullptr) override {
    ++generate_calls;
    if (clear_zero_on_generate)
      FreeSequence(0); // Standalone llama.cpp generation starts at position 0.
    if (on_chunk && !on_chunk("x", nullptr)) {
      return {};
    }
    return "x";
  }
};

TEST_CASE("Scheduler keeps sequence positions consistent across radix "
          "donation and eviction (issue #161)",
          "[scheduler]") {
  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      4, 1024, PagedKVCache::EvictionPolicy::kLRU);
  auto router = std::make_shared<SingleModelRouter>();
  auto backend = std::make_shared<PositionCheckingBackend>();

  ModelInfo info;
  info.id = "position-model";
  info.path = "/tmp/position.gguf";
  info.backend = "cpu";
  REQUIRE(router->RegisterModel(info, backend));
  REQUIRE(router->SetDefaultModel(info.id));

  auto prefix_cache = std::make_shared<RadixPrefixCache>(
      cache,
      [&](int seq_id, std::shared_ptr<BackendInterface> be) {
        if (auto *llama_be = dynamic_cast<LlamaCppBackend *>(be.get())) {
          llama_be->FreeSequence(seq_id);
        }
      },
      RadixPrefixCacheLimits{1024, 12});
  Scheduler scheduler(tokenizer, device, cache, router, nullptr, prefix_cache);

  // Prime the trie the way a completed request would (same tokens the stub
  // tokenizes), then drive two same-prompt requests: the first donates its
  // KV, eviction recycles it, and the second must never see stale positions.
  prefix_cache->Insert(backend->TokenizeForCache("seed"), {100}, 0, backend);

  InferenceRequest first;
  first.prompt = "prefix cached prompt";
  first.max_tokens = 2;
  auto resp1 = scheduler.Generate(std::move(first)).get();
  REQUIRE_FALSE(resp1.no_backend);
  REQUIRE(resp1.completion_tokens > 0);

  // The 40-token prompt clears kMinPrefixTokens: the completed request must
  // have donated its KV — the trie owns the sequence and the slot stays
  // occupied with KV resident.
  REQUIRE(prefix_cache->LiveSequences() == 1);
  REQUIRE(backend->pos_max.at(0) != -1);

  // Evict the donated entry: with the fix the callback carries the backend
  // so the backend KV is cleared before the slot is reusable.
  REQUIRE(prefix_cache->EvictOneSequence());
  REQUIRE(backend->pos_max.at(0) == -1);
  REQUIRE_FALSE(prefix_cache->EvictOneSequence()); // nothing left to evict

  InferenceRequest second;
  second.prompt = "prefix cached prompt";
  second.max_tokens = 2;
  auto resp2 = scheduler.Generate(std::move(second)).get();
  REQUIRE_FALSE(resp2.no_backend);
  REQUIRE(resp2.completion_tokens > 0);

  REQUIRE(backend->position_violations == 0);
  REQUIRE(backend->generate_calls == 0);
}

TEST_CASE("Scheduler falls back to full phased prefill when the hybrid prefix "
          "trim fails (issue #161)",
          "[scheduler]") {
  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      4, 1024, PagedKVCache::EvictionPolicy::kLRU);
  auto router = std::make_shared<SingleModelRouter>();
  auto backend = std::make_shared<PositionCheckingBackend>();
  backend->hybrid_trim_fails = true; // LFM2.5-style hybrid memory

  ModelInfo info;
  info.id = "hybrid-model";
  info.path = "/tmp/hybrid.gguf";
  info.backend = "cpu";
  REQUIRE(router->RegisterModel(info, backend));
  REQUIRE(router->SetDefaultModel(info.id));

  auto prefix_cache = std::make_shared<RadixPrefixCache>(
      cache, [](int, std::shared_ptr<BackendInterface>) {},
      RadixPrefixCacheLimits{1024, 12});
  Scheduler scheduler(tokenizer, device, cache, router, nullptr, prefix_cache);

  prefix_cache->Insert(backend->TokenizeForCache("seed"), {100}, 0, backend);

  InferenceRequest req;
  req.prompt = "prefix cached prompt";
  req.max_tokens = 2;
  auto resp = scheduler.Generate(std::move(req)).get();

  // The prefix copy reports failure, the slot is cleared, and the whole
  // prompt is re-prefilled inside the phased step — no stale positions, no
  // sequential degradation.
  REQUIRE_FALSE(resp.no_backend);
  REQUIRE(resp.completion_tokens > 0);
  REQUIRE(backend->position_violations == 0);
  REQUIRE(backend->generate_calls == 0);
  REQUIRE(backend->unified_calls > 0);
}

TEST_CASE("Phased logprobs join the cache path with a kill switch",
          "[scheduler][cache_usage]") {
  // ADR-0007 Stage 1 contract: logprobs requests on llama-family backends
  // take the phased path (sequence admitted, prefix lookup performed,
  // accepted reuse reported) behind a live kill switch that restores the
  // legacy full-generate routing.
  const char *kSwitch = "INFERFLUX_DISABLE_PHASED_LOGPROBS";
  ::unsetenv(kSwitch);
  struct EnvGuard {
    const char *name;
    ~EnvGuard() { ::unsetenv(name); }
  } env_guard{kSwitch};
  for (const std::string mode : {"phased", "kill_switch"}) {
    CAPTURE(mode);
    if (mode == "kill_switch") {
      ::setenv(kSwitch, "1", 1);
    }
    SimpleTokenizer tokenizer;
    auto cache = std::make_shared<PagedKVCache>(
        32, 1024, PagedKVCache::EvictionPolicy::kLRU);
    auto router = std::make_shared<SingleModelRouter>();
    auto backend = std::make_shared<PositionCheckingBackend>();
    ModelInfo info;
    info.id = "phased-logprobs";
    info.backend = "cpu";
    REQUIRE(router->RegisterModel(info, backend));
    auto prefix_cache = std::make_shared<RadixPrefixCache>(
        cache, [](int, std::shared_ptr<BackendInterface>) {},
        RadixPrefixCacheLimits{1024, 12});
    REQUIRE(prefix_cache->Insert(backend->TokenizeForCache("seed"),
                                 {10, 11, 12}, 7, backend));
    MetricsRegistry metrics;
    Scheduler::Config config;
    config.metrics = &metrics;
    Scheduler scheduler(tokenizer, std::make_shared<CPUDeviceContext>(), cache,
                        router, nullptr, prefix_cache, FairnessConfig{},
                        DisaggregatedConfig{}, {}, config);
    InferenceRequest request;
    request.prompt = "cache usage";
    request.max_tokens = 2;
    request.collect_logprobs = true;
    request.logprob_top_n = 3;
    const auto result = scheduler.Generate(std::move(request)).get();
    REQUIRE_FALSE(result.no_backend);
    if (mode == "phased") {
      REQUIRE(backend->unified_calls > 0);
      REQUIRE(backend->generate_calls == 0);
      // Exact donor accepted: logprobs traffic now reports reuse.
      REQUIRE(result.cached_prompt_tokens == 39);
      REQUIRE(result.logprobs.size() ==
              static_cast<std::size_t>(result.completion_tokens));
      for (const auto &lp : result.logprobs) {
        REQUIRE_FALSE(lp.token.empty());
      }
    } else {
      REQUIRE(backend->generate_calls > 0);
      REQUIRE(backend->unified_calls == 0);
      REQUIRE(result.cached_prompt_tokens == 0);
    }
    REQUIRE(backend->position_violations == 0);
  }
  ::unsetenv(kSwitch);
}

TEST_CASE("Scheduler reports only accepted cache reuse",
          "[scheduler][cache_usage]") {
  for (const std::string mode : {"synchronous", "deferred", "split_decode"}) {
    const bool deferred = mode == "deferred";
    for (const std::string scenario :
         {"exact", "copy_failure", "no_donor", "full_recovery", "full_generate",
          "logprobs", "structured"}) {
      // Full recovery is synchronous; deferred failures terminate the request.
      if (deferred &&
          (scenario == "full_recovery" || scenario == "full_generate")) {
        continue;
      }
      CAPTURE(mode, scenario);
      SimpleTokenizer tokenizer;
      auto cache = std::make_shared<PagedKVCache>(
          32, 1024, PagedKVCache::EvictionPolicy::kLRU);
      auto router = std::make_shared<SingleModelRouter>();
      auto backend = std::make_shared<PositionCheckingBackend>();
      backend->defer_prefill = deferred;
      backend->split_decode = mode == "split_decode";
      backend->hybrid_trim_fails = scenario == "copy_failure";
      backend->fail_phased_prefill =
          scenario == "full_recovery" || scenario == "full_generate";
      backend->fail_full_prefill = scenario == "full_generate";
      ModelInfo info;
      info.id = "cache-usage";
      info.backend = "cpu";
      REQUIRE(router->RegisterModel(info, backend));
      auto prefix_cache = std::make_shared<RadixPrefixCache>(
          cache, [](int, std::shared_ptr<BackendInterface>) {},
          RadixPrefixCacheLimits{1024, 12});
      auto tokens = backend->TokenizeForCache("seed");
      if (scenario == "full_recovery" || scenario == "full_generate") {
        tokens.resize(32); // A suffix chunk must fail before full recovery.
      }
      REQUIRE(prefix_cache->Insert(tokens, {10, 11, 12},
                                   scenario == "no_donor" ? -1 : 7, backend));
      MetricsRegistry metrics;
      Scheduler::Config config;
      config.metrics = &metrics;
      DisaggregatedConfig disagg;
      disagg.decode_pool_size = backend->split_decode ? 1 : 0;
      FairnessConfig fairness;
      fairness.max_timeslice_tokens = 1;
      Scheduler scheduler(tokenizer, std::make_shared<CPUDeviceContext>(),
                          cache, router, nullptr, prefix_cache, fairness,
                          disagg, {}, config);
      InferenceRequest request;
      request.prompt = "cache usage";
      request.client_request_id = "cache-usage-" + scenario;
      request.collect_logprobs = scenario == "logprobs";
      request.response_format.has_format = scenario == "structured";
      request.max_tokens = 2;
      const auto result = scheduler.Generate(std::move(request)).get();
      REQUIRE_FALSE(result.no_backend);
      REQUIRE(result.completion_tokens > 0);
      CHECK(result.prompt_tokens == 40);
      // "logprobs" is phased since ADR-0007 Stage 1 and behaves like the
      // plain scenarios (exact donor => accepted reuse).
      const bool exact_hit = scenario == "exact" || scenario == "logprobs";
      REQUIRE(result.cached_prompt_tokens == (exact_hit ? 39 : 0));
      const auto rendered = metrics.RenderPrometheus();
      REQUIRE(rendered.find("inferflux_kv_prefix_reuse_tokens_total " +
                            std::to_string(result.cached_prompt_tokens) +
                            "\n") != std::string::npos);
      REQUIRE(rendered.find("inferflux_kv_prefix_reuse_total " +
                            std::to_string(exact_hit ? 1 : 0) + "\n") !=
              std::string::npos);
      REQUIRE(backend->position_violations == 0);
      if (scenario == "logprobs") {
        // ADR-0007 Stage 1: logprobs runs the phased unified path.
        REQUIRE(backend->unified_calls > 0);
        REQUIRE(backend->generate_calls == 0);
      }
      if (scenario == "structured") {
        REQUIRE(backend->generate_calls > 0);
        REQUIRE(backend->unified_calls == 0);
      }
      if (scenario == "full_recovery" || scenario == "full_generate") {
        REQUIRE(backend->full_prefill_calls == 1);
      }
    }
  }
}

TEST_CASE("Individual decode preserves the scheduler's prompt page references",
          "[scheduler][page_pressure][cache_ownership]") {
  SimpleTokenizer tokenizer;
  auto cache = std::make_shared<PagedKVCache>(
      8, 1024, PagedKVCache::EvictionPolicy::kLRU);
  auto backend = std::make_shared<ReadyStubBackend>("ok");
  BatchExecutor executor(&tokenizer, std::make_shared<CPUDeviceContext>(),
                         cache, nullptr, nullptr);
  InferenceRequest request;
  request.sequence_id = 1;
  request.n_past = 40;
  // A backend can finish prefill without sampling the first token. Decode
  // then runs individually while the scheduler still owns all prompt pages.
  request.first_token = -1;
  request.max_tokens = 1;
  request.block_table = cache->ReserveBlocks(4);
  auto pages = request.block_table;
  RequestBatch batch;
  batch.requests.push_back(&request);
  auto result = executor.ExecuteBatch(batch, {backend});
  REQUIRE(result.size() == 1);
  REQUIRE(result.front().completion == "ok");
  CHECK(request.block_table == pages);
  cache->ReleaseBlocksRef(request.block_table);
  CHECK(cache->NumFreeBlocks() == 8);
}

TEST_CASE("Scheduler releases blocks when admission or donation is declined",
          "[scheduler][cache_ownership]") {
  class TwoSequenceBackend : public PositionCheckingBackend {
  public:
    int SequenceCapacity() const override { return 2; }
  };
  for (const std::string scenario :
       {"donation_disabled", "slots_full", "pages_full"}) {
    CAPTURE(scenario);
    const bool slots_full = scenario == "slots_full";
    SimpleTokenizer tokenizer;
    auto cache = std::make_shared<PagedKVCache>(
        32, 1024, PagedKVCache::EvictionPolicy::kLRU);
    auto router = std::make_shared<SingleModelRouter>();
    auto backend = std::make_shared<TwoSequenceBackend>();
    ModelInfo info;
    info.id = "ownership";
    info.backend = "cpu";
    REQUIRE(router->RegisterModel(info, backend));
    auto prefix = std::make_shared<RadixPrefixCache>(
        cache, [](int, std::shared_ptr<BackendInterface>) {},
        RadixPrefixCacheLimits{scenario == "donation_disabled" ? 0u : 64u, 8});
    MetricsRegistry metrics;
    Scheduler::Config config;
    config.metrics = &metrics;
    Scheduler scheduler(tokenizer, std::make_shared<CPUDeviceContext>(), cache,
                        router, nullptr, prefix, {}, {}, {}, config);
    if (slots_full) {
      REQUIRE(scheduler.AllocSeqSlot(100, nullptr, 2) >= 0);
      REQUIRE(scheduler.AllocSeqSlot(101, nullptr, 2) >= 0);
    }
    const auto held = scenario == "pages_full" ? cache->ReserveBlocks(29)
                                               : std::vector<int>{};
    InferenceRequest request;
    request.prompt = "ownership";
    request.max_tokens = 2;
    const auto result = scheduler.Generate(std::move(request)).get();
    CHECK(result.no_backend == slots_full);
    CHECK(result.sequence_overloaded == slots_full);
    REQUIRE(result.cached_prompt_tokens == 0);
    if (slots_full) {
      CHECK(backend->generate_calls == 0);
      CHECK(scheduler.SlotManager()->GetFreeSlotCount() == 0);
    } else if (scenario == "pages_full") {
      REQUIRE(backend->generate_calls == 1);
    }
    cache->ReleaseBlocksRef(held);
    REQUIRE(cache->NumFreeBlocks() == 32);
  }
}

TEST_CASE("Scheduler rejects a prefix donor evicted during slot admission",
          "[scheduler][cache_ownership]") {
  class OneSequenceBackend : public PositionCheckingBackend {
  public:
    int copy_calls = 0;
    int SequenceCapacity() const override { return 1; }
    bool CopySequencePrefix(int source, int target, int tokens) override {
      ++copy_calls;
      return PositionCheckingBackend::CopySequencePrefix(source, target,
                                                         tokens);
    }
  };
  for (const bool deferred : {false, true}) {
    CAPTURE(deferred);
    SimpleTokenizer tokenizer;
    auto cache = std::make_shared<PagedKVCache>(
        32, 1024, PagedKVCache::EvictionPolicy::kLRU);
    auto router = std::make_shared<SingleModelRouter>();
    auto backend = std::make_shared<OneSequenceBackend>();
    backend->defer_prefill = deferred;
    ModelInfo info;
    info.id = "single-slot";
    info.backend = "cpu";
    REQUIRE(router->RegisterModel(info, backend));
    Scheduler *owner = nullptr;
    auto prefix = std::make_shared<RadixPrefixCache>(
        cache,
        [&](int sequence, std::shared_ptr<BackendInterface>) {
          owner->FreeSeqSlot(sequence);
        },
        RadixPrefixCacheLimits{64, 8});
    Scheduler scheduler(tokenizer, std::make_shared<CPUDeviceContext>(), cache,
                        router, nullptr, prefix);
    owner = &scheduler;
    for (int i = 0; i < 3; ++i) {
      InferenceRequest request;
      request.prompt = "single-slot repeated prompt";
      request.prompt_tokens = backend->TokenizeForCache(request.prompt);
      request.max_tokens = 2;
      const auto result = scheduler.Generate(std::move(request)).get();
      REQUIRE_FALSE(result.no_backend);
      REQUIRE(result.completion_tokens > 0);
      REQUIRE(result.cached_prompt_tokens == 0);
      REQUIRE(backend->copy_calls == 0);
      REQUIRE(cache->NumFreeBlocks() == 28);
    }
    REQUIRE(prefix->EvictOneSequence());
    REQUIRE(cache->NumFreeBlocks() == 32);
  }
}

TEST_CASE(
    "Scheduler keeps prefix reuse when admission evicts an unrelated donor",
    "[scheduler][cache_ownership]") {
  class TwoSequenceDistinctBackend : public PositionCheckingBackend {
  public:
    int copy_calls = 0;
    int SequenceCapacity() const override { return 2; }
    std::vector<int> TokenizeForCache(const std::string &text) const override {
      // Distinct token identity per prompt so two donations occupy separate
      // trie nodes instead of aliasing one donor.
      const int seed = text.empty() ? 7 : static_cast<int>(text[0]);
      return std::vector<int>(40, seed);
    }
    bool CopySequencePrefix(int source, int target, int tokens) override {
      ++copy_calls;
      return PositionCheckingBackend::CopySequencePrefix(source, target,
                                                         tokens);
    }
  };
  for (const bool deferred : {false, true}) {
    CAPTURE(deferred);
    SimpleTokenizer tokenizer;
    auto cache = std::make_shared<PagedKVCache>(
        32, 1024, PagedKVCache::EvictionPolicy::kLRU);
    auto router = std::make_shared<SingleModelRouter>();
    auto backend = std::make_shared<TwoSequenceDistinctBackend>();
    backend->defer_prefill = deferred;
    ModelInfo info;
    info.id = "two-slot";
    info.backend = "cpu";
    REQUIRE(router->RegisterModel(info, backend));
    Scheduler *owner = nullptr;
    auto prefix = std::make_shared<RadixPrefixCache>(
        cache,
        [&](int sequence, std::shared_ptr<BackendInterface>) {
          owner->FreeSeqSlot(sequence);
        },
        RadixPrefixCacheLimits{64, 8});
    Scheduler scheduler(tokenizer, std::make_shared<CPUDeviceContext>(), cache,
                        router, nullptr, prefix);
    owner = &scheduler;

    const std::string prompt_a(40, 'a');
    const std::string prompt_b(40, 'b');
    for (const std::string *seed : {&prompt_a, &prompt_b}) {
      InferenceRequest request;
      request.prompt = *seed;
      request.prompt_tokens = backend->TokenizeForCache(request.prompt);
      request.max_tokens = 2;
      const auto result = scheduler.Generate(std::move(request)).get();
      REQUIRE_FALSE(result.no_backend);
      REQUIRE(result.completion_tokens > 0);
      REQUIRE(result.cached_prompt_tokens == 0); // cold seeds
    }
    // Both slots now park radix donors; neither seed had a copy candidate.
    REQUIRE(prefix->LiveSequences() == 2);
    REQUIRE(backend->copy_calls == 0);
    REQUIRE(cache->NumFreeBlocks() == 24); // two 4-block donations

    // Repeat prompt A: Lookup refreshes A's donor timestamp, so admission
    // pressure retires the bystander B. The candidate survives and the
    // accepted reuse must proceed instead of being conservatively dropped.
    InferenceRequest repeat;
    repeat.prompt = prompt_a;
    repeat.prompt_tokens = backend->TokenizeForCache(prompt_a);
    repeat.max_tokens = 2;
    const auto result = scheduler.Generate(std::move(repeat)).get();
    REQUIRE_FALSE(result.no_backend);
    REQUIRE(result.completion_tokens > 0);
    REQUIRE(backend->copy_calls == 1);
    REQUIRE(result.cached_prompt_tokens == 39); // exact hit replays one token
    REQUIRE(backend->position_violations == 0);
    // The bystander was retired; the matched donor line survived. B's four
    // blocks returned to the pool; A's donation keeps its four.
    REQUIRE(prefix->LiveSequences() == 1);
    REQUIRE(cache->NumFreeBlocks() == 28);
  }
}

TEST_CASE("Scheduler discards failed deferred prefill instead of retaining it",
          "[scheduler][cache_ownership]") {
  for (const bool session : {false, true}) {
    for (const int chunk : {16, 512}) {
      CAPTURE(session, chunk);
      SimpleTokenizer tokenizer;
      auto cache = std::make_shared<PagedKVCache>(
          32, 1024, PagedKVCache::EvictionPolicy::kLRU);
      auto router = std::make_shared<SingleModelRouter>();
      auto backend = std::make_shared<PositionCheckingBackend>();
      backend->defer_prefill = true;
      backend->fail_phased_prefill = true;
      ModelInfo info;
      info.id = "failed-prefill";
      info.backend = "cpu";
      REQUIRE(router->RegisterModel(info, backend));
      auto prefix = std::make_shared<RadixPrefixCache>(
          cache, [](int, std::shared_ptr<BackendInterface>) {},
          RadixPrefixCacheLimits{64, 8});
      Scheduler::Config config;
      config.session_handles.enabled = session;
      config.chunked_prefill_tokens = chunk;
      Scheduler scheduler(tokenizer, std::make_shared<CPUDeviceContext>(),
                          cache, router, nullptr, prefix, {}, {}, {}, config);
      auto request = [&] {
        InferenceRequest req;
        req.prompt = "deferred failure";
        req.prompt_tokens = backend->TokenizeForCache(req.prompt);
        req.session_id = "failed-prefill-session";
        req.max_tokens = 2;
        return req;
      };
      const auto failed = scheduler.Generate(request()).get();
      REQUIRE(failed.cached_prompt_tokens == 0);
      REQUIRE(prefix->LiveSequences() == 0);
      REQUIRE(cache->NumFreeBlocks() == 32);
      backend->fail_phased_prefill = false;
      const auto next = scheduler.Generate(request()).get();
      REQUIRE_FALSE(next.no_backend);
      REQUIRE(next.completion_tokens > 0);
      REQUIRE(next.cached_prompt_tokens == 0);
    }
  }
}

TEST_CASE("Scheduler retires warm session state after failed extension",
          "[scheduler][cache_ownership][session_handles]") {
  class WarmFailureBackend : public PositionCheckingBackend {
  public:
    int prompt_length = 40;
    std::string failure;
    std::shared_ptr<std::atomic<bool>> cancellation;
    std::vector<int> TokenizeForCache(const std::string &) const override {
      return std::vector<int>(prompt_length, 7);
    }
    std::vector<UnifiedBatchOutput>
    ExecuteUnifiedBatch(const std::vector<UnifiedBatchInput> &inputs) override {
      if (!failure.empty()) {
        if (failure == "cancel") {
          cancellation->store(true);
        }
        return failure == "error"
                   ? std::vector<UnifiedBatchOutput>(inputs.size())
                   : std::vector<UnifiedBatchOutput>{};
      }
      return PositionCheckingBackend::ExecuteUnifiedBatch(inputs);
    }
  };
  for (const int chunk : {16, 512}) {
    for (const std::string failure : {"empty", "error", "cancel"}) {
      for (const bool retry : {false, true}) {
        CAPTURE(chunk, failure, retry);
        SimpleTokenizer tokenizer;
        auto cache = std::make_shared<PagedKVCache>(
            32, 1024, PagedKVCache::EvictionPolicy::kLRU);
        auto router = std::make_shared<SingleModelRouter>();
        auto backend = std::make_shared<WarmFailureBackend>();
        backend->defer_prefill = true;
        backend->cancellation = std::make_shared<std::atomic<bool>>(false);
        ModelInfo info;
        info.id = "warm-failure";
        info.backend = "cpu";
        REQUIRE(router->RegisterModel(info, backend));
        std::vector<int> recycled;
        {
          Scheduler::Config config;
          config.session_handles.enabled = true;
          config.chunked_prefill_tokens = chunk;
          Scheduler scheduler(tokenizer, std::make_shared<CPUDeviceContext>(),
                              cache, router, nullptr, nullptr, {}, {}, {},
                              config);
          auto request = [&] {
            InferenceRequest req;
            req.prompt = "warm extension";
            req.prompt_tokens = backend->TokenizeForCache(req.prompt);
            req.session_id = "warm-failure-session";
            req.cancellation_flag = backend->cancellation;
            req.max_tokens = 1;
            return req;
          };
          REQUIRE(scheduler.Generate(request()).get().completion_tokens == 1);
          REQUIRE(cache->NumFreeBlocks() == 28);
          backend->prompt_length = 64;
          backend->failure = failure;
          REQUIRE(scheduler.Generate(request()).get().cached_prompt_tokens ==
                  0);
          REQUIRE(cache->NumFreeBlocks() == 32);
          if (retry) {
            backend->failure.clear();
            backend->cancellation->store(false);
            const auto next = scheduler.Generate(request()).get();
            REQUIRE_FALSE(next.no_backend);
            REQUIRE(next.completion_tokens == 1);
            REQUIRE(next.cached_prompt_tokens == 0);
            REQUIRE(backend->generate_calls == 0);
            REQUIRE(cache->NumFreeBlocks() == 27);
          } else {
            // Recycle all freed pages before session-manager teardown. A stale
            // retained table must not release another owner's references.
            recycled = cache->ReserveBlocks(32);
          }
        }
        REQUIRE(cache->NumFreeBlocks() == (retry ? 32 : 0));
        cache->ReleaseBlocksRef(recycled);
        REQUIRE(cache->NumFreeBlocks() == 32);
      }
    }
  }
}

TEST_CASE("Scheduler never reuses one model's session KV in another model",
          "[scheduler][placement][cache_ownership]") {
  SimpleTokenizer tokenizer;
  auto cache = std::make_shared<PagedKVCache>(
      32, 1024, PagedKVCache::EvictionPolicy::kLRU);
  auto router = std::make_shared<SingleModelRouter>();
  auto amd = std::make_shared<PositionCheckingBackend>();
  auto nvidia = std::make_shared<PositionCheckingBackend>();
  for (const auto &[id, backend] : std::vector<
           std::pair<std::string, std::shared_ptr<PositionCheckingBackend>>>{
           {"amd", amd}, {"nvidia", nvidia}}) {
    ModelInfo info;
    info.id = id;
    info.backend = "cpu";
    REQUIRE(router->RegisterModel(info, backend));
  }
  Scheduler::Config config;
  config.session_handles.enabled = true;
  DisaggregatedConfig disagg;
  disagg.decode_pool_size = 0;
  Scheduler scheduler(tokenizer, std::make_shared<CPUDeviceContext>(), cache,
                      router, nullptr, nullptr, {}, disagg, {}, config);
  std::shared_ptr<PositionCheckingBackend> prior;
  for (const auto *model : {"amd", "nvidia", "amd"}) {
    InferenceRequest request;
    request.model = model;
    request.session_id = "same-client-session";
    request.prompt = "identical prefix across vendors";
    request.max_tokens = 2;
    const auto result = scheduler.Generate(std::move(request)).get();
    REQUIRE_FALSE(result.no_backend);
    REQUIRE(result.model_id == model);
    REQUIRE(result.cached_prompt_tokens == 0);
    if (prior)
      CHECK(prior->pos_max.at(0) == -1);
    prior = result.model_id == "amd" ? amd : nvidia;
  }
  REQUIRE(amd->position_violations == 0);
  REQUIRE(nvidia->position_violations == 0);
}

TEST_CASE("Embedding slices share admission with chat and preserve usage",
          "[scheduler][embeddings_admission]") {
  class EmbeddingBackend : public PositionCheckingBackend {
  public:
    std::mutex mutex;
    std::condition_variable cv;
    bool first_started{false};
    std::size_t block_call{1};
    bool release{false};
    bool fail{false};
    std::vector<std::size_t> batch_sizes;
    std::vector<std::string> order;
    std::vector<std::vector<float>>
    EmbedBatch(const std::vector<std::string> &texts) override {
      std::unique_lock<std::mutex> lock(mutex);
      batch_sizes.push_back(texts.size());
      order.push_back("embedding");
      if (batch_sizes.size() == block_call) {
        first_started = true;
        cv.notify_all();
        cv.wait_for(lock, std::chrono::seconds(3), [&] { return release; });
      }
      if (fail)
        throw std::runtime_error("simulated embedding allocation failure");
      return std::vector<std::vector<float>>(texts.size(), {1.0f, 2.0f});
    }
    int EmbeddingTokenCount(const std::string &) const override { return 7; }
    std::vector<UnifiedBatchOutput>
    ExecuteUnifiedBatch(const std::vector<UnifiedBatchInput> &inputs) override {
      {
        std::lock_guard<std::mutex> lock(mutex);
        order.push_back("chat");
      }
      return PositionCheckingBackend::ExecuteUnifiedBatch(inputs);
    }
  };
  // Keep one owner for admission, slice accounting and cancellation. The former
  // 33-input/first-slice case hid cancellation in the final native call.
  struct Scenario {
    std::string mode;
    std::size_t inputs;
    std::size_t block_call;
    int completed_tokens;
  };
  const auto scenario =
      GENERATE(Scenario{"ok", 33, 1, 231}, Scenario{"cancel", 33, 1, 224},
               Scenario{"failure", 33, 1, 0}, Scenario{"cancel", 1, 1, 7},
               Scenario{"cancel", 33, 2, 231});
  const auto &mode = scenario.mode;
  CAPTURE(mode, scenario.inputs, scenario.block_call);
  const bool cancel = mode == "cancel";
  const bool fail = mode == "failure";
  SimpleTokenizer tokenizer;
  auto cache = std::make_shared<PagedKVCache>(
      32, 1024, PagedKVCache::EvictionPolicy::kLRU);
  auto router = std::make_shared<SingleModelRouter>();
  auto backend = std::make_shared<EmbeddingBackend>();
  backend->fail = fail;
  backend->block_call = scenario.block_call;
  ModelInfo info;
  info.id = "shared-model";
  info.backend = "cpu";
  REQUIRE(router->RegisterModel(info, backend));
  Scheduler::Config config;
  config.max_batch_size = 1;
  config.batch_accumulation_ms = 0;
  config.session_handles.enabled = true;
  Scheduler scheduler(tokenizer, std::make_shared<CPUDeviceContext>(), cache,
                      router, nullptr, nullptr, {}, {}, {}, config);
  InferenceRequest embedding;
  embedding.model = info.id;
  embedding.embedding_inputs.assign(scenario.inputs, "input");
  embedding.session_id = "same-session-as-chat";
  auto cancellation = std::make_shared<std::atomic<bool>>(false);
  embedding.cancellation_flag = cancellation;
  auto embedded = scheduler.Embed(std::move(embedding));
  {
    std::unique_lock<std::mutex> lock(backend->mutex);
    REQUIRE(backend->cv.wait_for(lock, std::chrono::seconds(2),
                                 [&] { return backend->first_started; }));
  }
  InferenceRequest chat;
  chat.model = info.id;
  chat.prompt = "chat";
  chat.session_id = "same-session-as-chat";
  chat.max_tokens = 1;
  auto generated = scheduler.Generate(std::move(chat));
  cancellation->store(cancel);
  {
    std::lock_guard<std::mutex> lock(backend->mutex);
    backend->release = true;
  }
  backend->cv.notify_all();
  REQUIRE(embedded.wait_for(std::chrono::seconds(3)) ==
          std::future_status::ready);
  REQUIRE(generated.wait_for(std::chrono::seconds(3)) ==
          std::future_status::ready);
  const auto result = embedded.get();
  REQUIRE_FALSE(generated.get().no_backend);
  REQUIRE(result.no_backend == (cancel || fail));
  REQUIRE(result.completion_tokens == 0);
  REQUIRE(result.prompt_tokens == scenario.completed_tokens);
  REQUIRE(result.cached_prompt_tokens == 0);
  if (!cancel && !fail) {
    REQUIRE(result.model_id == info.id);
    REQUIRE(result.embeddings.size() == 33);
    REQUIRE(result.prompt_tokens == 33 * 7);
    REQUIRE(backend->batch_sizes == std::vector<std::size_t>{32, 1});
    REQUIRE(backend->order.front() == "embedding");
    REQUIRE(backend->order.back() == "embedding");
    REQUIRE(std::find(backend->order.begin(), backend->order.end(), "chat") !=
            backend->order.end());
  } else {
    REQUIRE(result.embeddings.empty());
    const auto expected = scenario.block_call == 2
                              ? std::vector<std::size_t>{32, 1}
                              : std::vector<std::size_t>{
                                    std::min<std::size_t>(32, scenario.inputs)};
    REQUIRE(backend->batch_sizes == expected);
    if (cancel) {
      REQUIRE(result.completion == "[cancelled]");
    }
  }
  REQUIRE(backend->position_violations == 0);
}

namespace {
class LocalBatchBackend final : public PositionCheckingBackend {
public:
  bool in_place = false;
  int prefix_copies = 0;
  bool SupportsInPlacePrefixReuse() const override { return in_place; }
  bool CopySequencePrefix(int source, int target, int tokens) override {
    ++prefix_copies;
    return PositionCheckingBackend::CopySequencePrefix(source, target, tokens);
  }
  int capacity = 2;
  int token_cap = 512;
  std::function<void(const std::vector<UnifiedBatchInput> &,
                     std::vector<UnifiedBatchOutput> &)>
      after_step;
  int UnifiedBatchTokenCapacity() const override { return token_cap; }
  std::function<void(const std::vector<UnifiedBatchInput> &)> on_step;
  int SequenceCapacity() const override { return capacity; }
  std::vector<int> TokenizeForCache(const std::string &prompt) const override {
    return std::vector<int>(40, prompt.front());
  }
  std::function<void()> on_decode;
  std::vector<UnifiedBatchOutput>
  ExecuteUnifiedBatch(const std::vector<UnifiedBatchInput> &inputs) override {
    if (on_step)
      on_step(inputs);
    if (on_decode && !inputs.empty() && inputs.front().tokens.size() == 1)
      on_decode();
    auto outputs = PositionCheckingBackend::ExecuteUnifiedBatch(inputs);
    if (after_step)
      after_step(inputs, outputs);
    return outputs;
  }
};

struct LocalBatchFixture {
  SimpleTokenizer tokenizer;
  MetricsRegistry metrics;
  std::shared_ptr<LocalBatchBackend> backend =
      std::make_shared<LocalBatchBackend>();
  std::shared_ptr<PagedKVCache> cache = std::make_shared<PagedKVCache>(
      32, 1024, PagedKVCache::EvictionPolicy::kLRU);
  std::shared_ptr<SingleModelRouter> router =
      std::make_shared<SingleModelRouter>();
  std::shared_ptr<RadixPrefixCache> prefix;
  std::unique_ptr<Scheduler> scheduler;

  explicit LocalBatchFixture(bool reuse = false, int accumulation_ms = 2,
                             bool refill = false, int budget = 16384,
                             int workers = 0, int refill_limit = 0,
                             int slots = 2, bool interleave = false,
                             int spacing = 0, bool batch_prompts = false,
                             int chunk = 512, std::size_t page_limit = 0,
                             bool sessions = false) {
    if (page_limit)
      cache = std::make_shared<PagedKVCache>(
          2, 1024, PagedKVCache::EvictionPolicy::kLRU, page_limit);
    backend->capacity = slots;
    ModelInfo info;
    info.id = "local";
    info.backend = "cpu";
    REQUIRE(router->RegisterModel(info, backend));
    if (reuse) {
      prefix = std::make_shared<RadixPrefixCache>(
          cache, [this](int seq, std::shared_ptr<BackendInterface>) {
            scheduler->FreeSeqSlot(seq, 0, backend);
          });
    }
    Scheduler::Config config;
    config.metrics = &metrics;
    config.min_batch_size = 8;
    config.batch_accumulation_ms = accumulation_ms;
    config.decode_refill = refill;
    config.interleave_refill_prefill = interleave;
    config.max_decode_refill_requests = refill_limit;
    config.min_decode_steps_per_refill = spacing;
    config.batch_refill_prefill = batch_prompts;
    config.chunked_prefill_tokens = chunk;
    config.max_batch_tokens = budget;
    config.session_handles.enabled = sessions;
    DisaggregatedConfig pools;
    pools.decode_pool_size = workers;
    scheduler = std::make_unique<Scheduler>(
        tokenizer, std::make_shared<CPUDeviceContext>(), cache, router, nullptr,
        prefix, FairnessConfig{}, pools, ModelSelectionOptions{}, config);
  }

  Scheduler::BatchSelection selection;
  std::future<InferenceResult> add(int id, const std::string &prompt,
                                   int tokens) {
    auto p = SchedulerTestAccess::MakePendingRequest();
    p->inference.id = p->sequence = id;
    p->inference.prompt = prompt;
    p->inference.model = "local";
    p->inference.prompt_tokens = backend->TokenizeForCache(prompt);
    p->inference.max_tokens = tokens;
    p->inference.fairness.remaining_decode_tokens = tokens;
    p->inference.phase = RequestPhase::kPrefill;
    p->inference.enqueue_time = p->enqueue_time =
        std::chrono::steady_clock::now();
    selection.pending.push_back(p);
    selection.batch.requests.push_back(&p->inference);
    return p->promise.get_future();
  }
  void run() {
    SchedulerTestAccess(*scheduler).ProcessBatch(std::move(selection));
    selection = {};
  }
};
} // namespace

TEST_CASE("Longer prompts grow host pages to keep both rows active",
          "[scheduler][local_batch][page_growth]") {
  LocalBatchFixture f(false, 2, false, 16384, 0, 0, 2, false, 0, false, 512, 8);
  auto first = f.add(1, "first", 3);
  auto second = f.add(2, "second", 3);
  std::size_t active = 0;
  f.backend->on_decode = [&] {
    active = std::max(active, f.cache->GetUsageSnapshot().used_blocks);
  };
  f.run();
  CHECK(first.get().completion == "xxx");
  CHECK(second.get().completion == "xxx");
  CHECK(active == 8);
  CHECK(f.cache->NumFreeBlocks() == 8);
  CHECK(f.cache->NumAvailableHostBlocks() == 16);
}

TEST_CASE("A full page pool keeps selected rows resident across waves",
          "[scheduler][local_batch][page_growth][page_pressure]") {
  // Each 40-token prompt needs four pages. The first row finishes without
  // requeueing, so only the second row should use individual generation.
  LocalBatchFixture f(false, 2, false, 16384, 0, 0, 2, false, 0, false, 512, 4);
  for (int wave = 0; wave < 3; ++wave) {
    CAPTURE(wave);
    auto first = f.add(2 * wave + 1, "first", 3);
    auto second = f.add(2 * wave + 2, "second", 3);
    f.run();
    CHECK(first.get().completion == "xxx");
    CHECK(second.get().completion == "x");
    CHECK(f.backend->generate_calls == wave + 1);
    CHECK(f.cache->NumFreeBlocks() == 4);
    CHECK(f.cache->NumAvailableHostBlocks() == 8);
    CHECK(f.scheduler->SlotManager()->GetFreeSlotCount() == 2);
  }
}

TEST_CASE("Page pressure cannot overwrite a yielded sequence zero",
          "[scheduler][local_batch][page_pressure][cache_ownership]") {
  LocalBatchFixture f(false, 2, false, 16384, 0, 0, 2, false, 0, false, 512, 4);
  f.backend->clear_zero_on_generate = true;
  auto owner = f.add(1, "first", 3);
  f.selection.pending.back()->inference.fairness.timeslice_tokens = 1;
  auto overflow = f.add(2, "second", 3);
  f.run();
  const auto rejected = overflow.get();
  CHECK(rejected.no_backend);
  CHECK(rejected.sequence_overloaded);
  CHECK(rejected.completion == "sequence_overloaded");
  REQUIRE(owner.wait_for(std::chrono::seconds(2)) == std::future_status::ready);
  CHECK(owner.get().completion == "xxx");
  CHECK(f.backend->generate_calls == 0);
  CHECK(f.backend->position_violations == 0);
  CHECK(f.cache->NumFreeBlocks() == 4);
  CHECK(f.scheduler->SlotManager()->GetFreeSlotCount() == 2);
}

TEST_CASE("Page pressure cannot overwrite a retained session on sequence zero",
          "[scheduler][local_batch][page_pressure][session_handles]") {
  LocalBatchFixture f(false, 2, false, 16384, 0, 0, 2, false, 0, false, 512, 4,
                      true);
  f.backend->clear_zero_on_generate = true;
  auto session = [&](int id) {
    auto owner = f.add(id, "first", 3);
    f.selection.pending.back()->inference.session_id = "retained";
    f.run();
    return owner.get();
  };
  REQUIRE(session(1).completion == "xxx");
  REQUIRE(f.cache->NumFreeBlocks() == 0);
  REQUIRE(f.scheduler->SlotManager()->GetFreeSlotCount() == 1);
  const auto position = f.backend->pos_max.at(0);
  auto overflow = f.add(2, "second", 3);
  f.run();
  const auto rejected = overflow.get();
  CHECK(rejected.no_backend);
  CHECK(rejected.sequence_overloaded);
  CHECK(rejected.completion == "sequence_overloaded");
  CHECK(f.backend->generate_calls == 0);
  CHECK(f.backend->pos_max.at(0) == position);
  const auto resumed = session(3);
  CHECK(resumed.completion == "xxx");
  CHECK(resumed.cached_prompt_tokens == 39);
  CHECK(f.backend->position_violations == 0);
  f.scheduler.reset();
  CHECK(f.cache->NumFreeBlocks() == 4);
}

TEST_CASE("Local phased batches publish shorter replies before the next decode",
          "[scheduler][local_batch]") {
  LocalBatchFixture f;
  const int short_limit = GENERATE(1, 2);
  auto slow = f.add(1, "long", 4);
  auto fast = f.add(2, "short", short_limit);
  int steps = 0;
  bool early = false;
  f.backend->on_decode = [&] {
    if (++steps == short_limit) {
      early =
          fast.wait_for(std::chrono::seconds(0)) == std::future_status::ready &&
          slow.wait_for(std::chrono::seconds(0)) != std::future_status::ready &&
          f.scheduler->SlotManager()->GetUsedSlotCount() == 1;
    }
  };
  f.run();
  CHECK(early);
  auto reply = fast.get();
  CHECK(reply.completion == std::string(short_limit, 'x'));
  CHECK(reply.prompt_tokens == 40);
  CHECK(reply.completion_tokens == short_limit);
  CHECK(slow.get().completion == "xxxx");
  CHECK(f.scheduler->SlotManager()->GetUsedSlotCount() == 0);
  CHECK(f.cache->NumFreeBlocks() == 32);
}

TEST_CASE("Phased replies distinguish an early stop from a full token budget",
          "[scheduler][local_batch][generation_usage]") {
  LocalBatchFixture f;
  auto early = f.add(1, "early", 4);
  f.selection.pending.front()->inference.stop = {"xx"};
  auto full = f.add(2, "full", 4);
  f.run();
  const auto stopped = early.get();
  const auto limited = full.get();
  CHECK(stopped.completion_tokens == 2);
  CHECK_FALSE(stopped.finish_reason_length);
  CHECK(limited.completion_tokens == 4);
  CHECK(limited.finish_reason_length);
}

TEST_CASE("Saturated exact repeats reuse each completed slot in place",
          "[scheduler][cache_ownership][prefix_transfer]") {
  // A configured worker does not imply this backend uses split decode.
  LocalBatchFixture f(true, 2, false, 16384, 1, 0, 8);
  f.backend->in_place = true;
  for (int wave = 0; wave < 4; ++wave) {
    CAPTURE(wave);
    // A backend that normally supports trimming can still reject a suffix.
    f.backend->hybrid_trim_fails = wave == 3;
    std::vector<std::future<InferenceResult>> replies;
    for (int i = 0; i < 8; ++i) {
      const int prompt = wave % 2 ? 7 - i : i;
      replies.push_back(
          f.add(1 + 8 * wave + i, std::string(1, 'a' + prompt), 2));
    }
    f.run();
    for (auto &reply : replies) {
      const auto result = reply.get();
      REQUIRE(result.completion == "xx");
      CHECK(result.cached_prompt_tokens == (wave == 1 || wave == 2 ? 39 : 0));
    }
    CHECK(f.backend->prefix_copies == 0);
    CHECK(f.backend->position_violations == 0);
    CHECK(f.backend->generate_calls == 0);
    REQUIRE(f.prefix->LiveSequences() == 8);
    CHECK(f.cache->NumFreeBlocks() == 0);
    for (const auto &slot : f.scheduler->SlotManager()->GetSlotStatus()) {
      CHECK(slot.generation == static_cast<uint64_t>(wave + 1));
    }
  }
  while (f.prefix->LiveSequences() > 0)
    REQUIRE(f.prefix->EvictOneSequence());
  CHECK(f.scheduler->SlotManager()->GetFreeSlotCount() == 8);
  CHECK(f.cache->NumFreeBlocks() == 32);
}

TEST_CASE("Matching prompts from different principals cannot share KV",
          "[scheduler][cache_ownership][prefix_isolation]") {
  const int slots = GENERATE(1, 2);
  LocalBatchFixture f(true, 2, false, 16384, 0, 0, slots);
  f.backend->in_place = true;
  auto run = [&](int id, const std::string &subject) {
    auto response = f.add(id, "same", 2);
    f.selection.pending.back()->inference.cache_subject = subject;
    f.run();
    return response.get();
  };
  CHECK(run(1, "alice").cached_prompt_tokens == 0);
  CHECK(run(2, "bob").cached_prompt_tokens == 0);
  CHECK(f.backend->prefix_copies == 0);
  CHECK(run(3, "bob").cached_prompt_tokens == 39);
  CHECK(run(4, "alice").cached_prompt_tokens == 0);
  CHECK(f.backend->position_violations == 0);
  while (f.prefix->LiveSequences() > 0)
    REQUIRE(f.prefix->EvictOneSequence());
  CHECK(f.cache->NumFreeBlocks() == 32);
}

TEST_CASE(
    "Standalone writers exclude phased slot zero only on their own backend",
    "[slot_manager][page_pressure]") {
  scheduler::SequenceSlotManager slots(2);
  LocalBatchBackend a;
  LocalBatchBackend b;
  REQUIRE(slots.TryBeginStandalone(&a));
  CHECK_FALSE(slots.TryBeginStandalone(&a));
  REQUIRE(slots.TryBeginStandalone(&b));
  CHECK_FALSE(slots.AcquireLease(1, 1, &a));
  const auto second = slots.AcquireLease(2, 2, &a);
  REQUIRE(second);
  CHECK(second->slot_id == 1);
  slots.EndStandalone(&b);
  const auto first = slots.AcquireLease(3, 1, &b);
  REQUIRE(first);
  CHECK(first->slot_id == 0);
  CHECK_FALSE(slots.TryBeginStandalone(&b));
  slots.EndStandalone(&a);
  REQUIRE(slots.ReleaseLease(*first));
  REQUIRE(slots.ReleaseLease(*second));
  REQUIRE(slots.TryBeginStandalone(&b));
  slots.EndStandalone(&b);
}

TEST_CASE("Retained sessions use the authenticated cache subject",
          "[scheduler][cache_ownership][session_handles]") {
  LocalBatchFixture f(false, 2, false, 16384, 0, 0, 2, false, 0, false, 512, 0,
                      true);
  auto run = [&](int id, const char *subject) {
    auto future = f.add(id, "repeat", 2);
    auto &req = f.selection.pending.back()->inference;
    req.session_id = "shared-name";
    req.cache_subject = subject;
    f.run();
    return future.get();
  };
  REQUIRE(run(1, "alice").cached_prompt_tokens == 0);
  CHECK(run(2, "bob").cached_prompt_tokens == 0);
  CHECK(run(3, "alice").cached_prompt_tokens == 39);
  CHECK(run(4, "bob").cached_prompt_tokens == 39);
  CHECK(f.scheduler->SlotManager()->GetFreeSlotCount() == 0);
  f.scheduler.reset();
  CHECK(f.cache->NumFreeBlocks() == 32);
}

TEST_CASE("Standalone generation preserves sequence zero on another model",
          "[scheduler][page_pressure][cache_ownership]") {
  LocalBatchFixture f(true, 2, false, 16384, 0, 0, 1);
  f.backend->in_place = true;
  auto other = std::make_shared<LocalBatchBackend>();
  ModelInfo info;
  info.id = "other";
  info.backend = "cpu";
  REQUIRE(f.router->RegisterModel(info, other));
  auto first = f.add(1, "alpha", 2);
  f.run();
  REQUIRE(first.get().completion == "xx");
  REQUIRE(f.prefix->LiveSequences() == 1);
  auto legacy = f.add(2, "beta", 2);
  f.selection.pending.back()->inference.model = info.id;
  f.selection.pending.back()->inference.response_format.has_format = true;
  f.run();
  CHECK_FALSE(legacy.get().no_backend);
  CHECK(other->generate_calls == 1);
  CHECK(f.prefix->LiveSequences() == 1);
  auto repeat = f.add(3, "alpha", 2);
  f.run();
  CHECK(repeat.get().cached_prompt_tokens == 39);
  CHECK(f.backend->position_violations == 0);
  REQUIRE(f.prefix->EvictOneSequence());
  CHECK(f.cache->NumFreeBlocks() == 32);
}

TEST_CASE("Legacy generation invalidates retained sequence zero",
          "[scheduler][cache_ownership][prefix_isolation]") {
  LocalBatchFixture f(true, 2, false, 16384, 0, 0, 1);
  f.backend->in_place = true;
  auto first = f.add(1, "alpha", 2);
  f.run();
  REQUIRE(first.get().completion == "xx");
  REQUIRE(f.prefix->LiveSequences() == 1);
  auto legacy = f.add(2, "beta", 2);
  f.selection.pending.back()->inference.response_format.has_format = true;
  f.run();
  CHECK_FALSE(legacy.get().no_backend);
  CHECK(f.backend->generate_calls == 1);
  CHECK(f.prefix->LiveSequences() == 0);
  auto repeat = f.add(3, "alpha", 2);
  f.run();
  CHECK(repeat.get().cached_prompt_tokens == 0);
  CHECK(f.backend->position_violations == 0);
  REQUIRE(f.prefix->EvictOneSequence());
  CHECK(f.cache->NumFreeBlocks() == 32);
}

TEST_CASE("Deferred device results cannot donate overwritten sequence zero",
          "[scheduler][cache_ownership][prefix_isolation]") {
  class PlacedBackend final : public PositionCheckingBackend {
  public:
    explicit PlacedBackend(std::string name) : name_(std::move(name)) {}
    DevicePlacement Placement() const override {
      DevicePlacement p;
      p.state = "verified_weights";
      p.effective = name_;
      return p;
    }

  private:
    std::string name_;
  };
  auto a = std::make_shared<PlacedBackend>("rocm:0");
  auto b = std::make_shared<PlacedBackend>("cuda:0");
  SimpleTokenizer tokenizer;
  BatchExecutor executor(&tokenizer, std::make_shared<CPUDeviceContext>(),
                         nullptr, nullptr, nullptr);
  InferenceRequest first, other, legacy;
  for (auto *req : {&first, &other}) {
    req->sequence_id = 0;
    req->phase = RequestPhase::kPrefill;
    req->n_past = 0;
    req->bpe_prompt_tokens = {1, 2, 3};
    req->max_tokens = 2;
  }
  legacy.prompt = "structured";
  legacy.max_tokens = 2;
  legacy.response_format.has_format = true;
  RequestBatch batch;
  batch.requests = {&first, &other, &legacy};
  const auto replies = executor.ExecuteBatch(batch, {a, b, a});
  REQUIRE(replies.size() == 3);
  REQUIRE(a->generate_calls == 1);
  CHECK_FALSE(first.cache_prefill_complete);
  CHECK(other.cache_prefill_complete);
}

TEST_CASE("Cold full batches avoid immediately replacing every evicted donor",
          "[scheduler][local_batch]") {
  LocalBatchFixture f(true);
  for (int wave = 0; wave < 2; ++wave) {
    auto first = f.add(2 * wave + 1, wave ? "c" : "a", 2);
    auto second = f.add(2 * wave + 2, wave ? "d" : "b", 2);
    f.run();
    CHECK(first.get().completion == "xx");
    CHECK(second.get().completion == "xx");
    CHECK(f.prefix->LiveSequences() == (wave ? 0 : 2));
  }
  CHECK(f.cache->NumFreeBlocks() == 32);
  CHECK(f.scheduler->SlotManager()->GetUsedSlotCount() == 0);
  CHECK(f.backend->position_violations == 0);
}

TEST_CASE(
    "Phased batches measure scheduler prefill and cap the accumulation target",
    "[scheduler][local_batch]") {
  LocalBatchFixture f;
  CHECK(SchedulerTestAccess(*f.scheduler).min_batch_size() == 2);
  auto result = f.add(1, "test", 2);
  f.run();
  CHECK(result.get().completion == "xx");
  const auto text = f.metrics.RenderPrometheus();
  CHECK(text.find("inferflux_prefill_duration_ms_count{backend=\"cpu\"} 1\n") !=
        std::string::npos);
}

TEST_CASE("An aged request does not wait for a second batch window",
          "[scheduler][local_batch][queue_budget]") {
  using namespace std::chrono_literals;
  LocalBatchFixture f(false, 5000);
  auto result = f.add(1, "aged", 2);
  auto pending = f.selection.pending.front();
  pending->inference.phase = RequestPhase::kPending;
  pending->inference.enqueue_time = pending->enqueue_time =
      std::chrono::steady_clock::now() - 10s;
  SchedulerTestAccess access(*f.scheduler);
  {
    std::lock_guard<std::mutex> lock(access.queue_mutex());
    access.pending_prefill().push_back(pending);
  }
  access.notify_prefill();
  REQUIRE(result.wait_for(1s) == std::future_status::ready);
  CHECK(result.get().completion == "xx");
}

TEST_CASE("A cancelled peer releases its lease without a prefix donation",
          "[scheduler][local_batch]") {
  LocalBatchFixture f(true);
  auto cancelled = f.add(1, "abandoned", 3);
  auto flag = std::make_shared<std::atomic<bool>>(false);
  f.selection.pending.front()->inference.cancellation_flag = flag;
  auto other = f.add(2, "complete", 4);
  f.backend->on_decode = [flag] { flag->store(true); };
  f.run();
  CHECK(cancelled.get().completion_tokens < 3);
  CHECK(other.get().completion == "xxxx");
  CHECK(f.prefix->LiveSequences() == 1);
  CHECK(f.prefix->EvictOneSequence());
  CHECK(f.cache->NumFreeBlocks() == 32);
}

TEST_CASE("Local decode refills a free slot without restarting its peer",
          "[scheduler][local_batch][decode_refill]") {
  using namespace std::chrono_literals;
  const bool refill = GENERATE(false, true);
  const int budget = GENERATE(64, 160);
  const int workers = GENERATE(0, 1);
  std::string streamed;
  std::future<InferenceResult> replacement;
  bool observed = false;
  int issued_at = -1;
  LocalBatchFixture f(false, 10, refill, budget, workers);
  f.backend->on_decode = [&] {
    if (!replacement.valid()) {
      InferenceRequest next;
      next.model = "local";
      next.prompt = "third";
      next.priority = 3;
      next.prompt_tokens.assign(40, 3);
      next.max_tokens = 2;
      next.on_token = [&](const auto &, const auto *) {
        if (issued_at < 0)
          issued_at = static_cast<int>(streamed.size());
      };
      replacement = f.scheduler->Generate(std::move(next));
    } else if (replacement.wait_for(0s) == std::future_status::ready) {
      observed = true;
    }
  };
  InferenceRequest slow;
  slow.model = "local";
  slow.prompt = "long";
  slow.prompt_tokens.assign(40, 1);
  slow.max_tokens = 8;
  slow.on_token = [&](const std::string &piece, const auto *) {
    streamed += piece;
  };
  InferenceRequest fast;
  fast.model = "local";
  fast.prompt = "short";
  fast.prompt_tokens.assign(20, 2);
  fast.max_tokens = 1;
  auto first = f.scheduler->Generate(std::move(slow));
  auto second = f.scheduler->Generate(std::move(fast));
  REQUIRE(first.wait_for(2s) == std::future_status::ready);
  auto reply = first.get();
  REQUIRE(second.wait_for(2s) == std::future_status::ready);
  CHECK(second.get().completion == "x");
  REQUIRE(replacement.valid());
  REQUIRE(replacement.wait_for(2s) == std::future_status::ready);
  CHECK(replacement.get().completion == "xx");
  CHECK(reply.completion == "xxxxxxxx");
  CHECK(reply.completion_tokens == 8);
  CHECK(streamed == reply.completion);
  CHECK(f.metrics.RenderPrometheus().find(
            "inferflux_fairness_tokens_total{priority=\"3\"} 42\n") !=
        std::string::npos);
  CHECK(observed == (refill && budget >= 80));
  CHECK((issued_at < 8) == (refill && budget >= 80));
  CHECK(f.backend->position_violations == 0);
  CHECK(f.scheduler->SlotManager()->GetUsedSlotCount() == 0);
  CHECK(f.cache->NumFreeBlocks() == 32);
}

TEST_CASE("An initially single decode can reuse the other row multiple times",
          "[scheduler][local_batch][decode_refill]") {
  using namespace std::chrono_literals;
  std::vector<std::future<InferenceResult>> replacements;
  int completed_early = 0;
  LocalBatchFixture f(false, 0, true);
  f.backend->on_decode = [&] {
    if (replacements.empty()) {
      for (int limit : {1, 2, 1}) {
        InferenceRequest req;
        req.model = "local";
        req.prompt = "replacement";
        req.max_tokens = limit;
        replacements.push_back(f.scheduler->Generate(std::move(req)));
      }
    }
    completed_early = static_cast<int>(std::count_if(
        replacements.begin(), replacements.end(), [](auto &reply) {
          return reply.wait_for(0s) == std::future_status::ready;
        }));
  };
  InferenceRequest first;
  first.model = "local";
  first.prompt = "long";
  first.max_tokens = 12;
  auto slow = f.scheduler->Generate(std::move(first));
  REQUIRE(slow.wait_for(2s) == std::future_status::ready);
  CHECK(slow.get().completion == std::string(12, 'x'));
  REQUIRE(replacements.size() == 3);
  REQUIRE(completed_early == 3);
  CHECK(replacements[0].get().completion == "x");
  CHECK(replacements[1].get().completion == "xx");
  CHECK(replacements[2].get().completion == "x");
  CHECK(f.backend->position_violations == 0);
  CHECK(f.scheduler->SlotManager()->GetUsedSlotCount() == 0);
  CHECK(f.cache->NumFreeBlocks() == 32);
  CHECK(f.metrics.RenderPrometheus().find(
            "inferflux_scheduler_decode_assembly_selected_total{mode=\"local_"
            "refill\"") != std::string::npos);
}

TEST_CASE("Refill honors ranked queue barriers and preemption settings",
          "[scheduler][local_batch][decode_refill]") {
  using namespace std::chrono_literals;
  const bool preemption = GENERATE(false, true);
  std::vector<std::future<InferenceResult>> waiting;
  std::string order;
  LocalBatchFixture f(false, 0, true);
  if (preemption) {
    FairnessConfig rules;
    rules.enable_preemption = true;
    f.scheduler->UpdateFairnessConfig(rules);
  }
  auto submit = [&](char label, int priority, int limit) {
    InferenceRequest req;
    req.model = "local";
    req.prompt = std::string(1, label);
    req.max_tokens = limit;
    req.priority = priority;
    // This request needs ordinary admission even when preemption is off.
    if (label == 'H' && !preemption)
      req.session_id = "session";
    req.on_token = [&, label](const auto &, const auto *) { order += label; };
    return f.scheduler->Generate(std::move(req));
  };
  f.backend->on_decode = [&] {
    if (waiting.empty()) {
      waiting.push_back(submit('L', 1, 1));
      waiting.push_back(submit('H', 9, 1));
    }
  };
  auto first = submit('A', 0, 5);
  REQUIRE(first.wait_for(2s) == std::future_status::ready);
  CHECK(first.get().completion_tokens == 5);
  REQUIRE(waiting.size() == 2);
  for (auto &result : waiting) {
    REQUIRE(result.wait_for(2s) == std::future_status::ready);
    CHECK(result.get().completion_tokens == 1);
  }
  CHECK(order == "AAAAAHL");
  CHECK(f.backend->position_violations == 0);
  CHECK(f.scheduler->SlotManager()->GetUsedSlotCount() == 0);
}

TEST_CASE("A running decode limits new prompts across all vacant rows",
          "[scheduler][decode_refill][bounded_refill]") {
  using namespace std::chrono_literals;
  const int slots = GENERATE(2, 4);
  const int limit = GENERATE(0, 1, 2);
  std::vector<std::future<InferenceResult>> waiting;
  std::string order;
  LocalBatchFixture f(false, 0, true, 16384, 1, limit, slots);
  f.backend->on_decode = [&] {
    if (!waiting.empty())
      return;
    for (int i = 0; i < 3; ++i) {
      InferenceRequest next;
      next.model = "local";
      next.prompt = "new";
      next.max_tokens = 1;
      next.on_token = [&](const auto &, const auto *) { order += 'B'; };
      waiting.push_back(f.scheduler->Generate(std::move(next)));
    }
  };
  InferenceRequest long_req;
  long_req.model = "local";
  long_req.prompt = "original";
  long_req.max_tokens = 9;
  long_req.on_token = [&](const auto &, const auto *) { order += 'A'; };
  auto first = f.scheduler->Generate(std::move(long_req));
  REQUIRE(first.wait_for(2s) == std::future_status::ready);
  CHECK(first.get().completion == std::string(9, 'x'));
  REQUIRE(waiting.size() == 3);
  for (auto &result : waiting) {
    REQUIRE(result.wait_for(2s) == std::future_status::ready);
    CHECK(result.get().completion == "x");
  }
  REQUIRE(order.size() == 12);
  CAPTURE(order);
  const auto last = std::find(order.rbegin(), order.rend(), 'A');
  REQUIRE(last != order.rend());
  CHECK(std::count(order.begin(), last.base(), 'B') ==
        (limit == 0 ? 3 : limit));
  CHECK(f.backend->position_violations == 0);
  CHECK(f.scheduler->SlotManager()->GetUsedSlotCount() == 0);
  CHECK(f.cache->NumFreeBlocks() == 32);
}

TEST_CASE("A replacement has its own allowance when the older row finishes",
          "[scheduler][decode_refill][bounded_refill]") {
  using namespace std::chrono_literals;
  std::vector<std::future<InferenceResult>> waiting;
  std::string order;
  LocalBatchFixture f(false, 0, true, 16384, 1, 1, 4);
  auto submit = [&](char label, int tokens) {
    InferenceRequest req;
    req.model = "local";
    req.prompt = std::string(1, label);
    req.max_tokens = tokens;
    req.on_token = [&, label](const auto &, const auto *) { order += label; };
    return f.scheduler->Generate(std::move(req));
  };
  f.backend->on_decode = [&] {
    if (!waiting.empty())
      return;
    waiting.push_back(submit('B', 8));
    waiting.push_back(submit('C', 1));
    waiting.push_back(submit('D', 1));
  };
  auto first = submit('A', 4);
  REQUIRE(first.wait_for(2s) == std::future_status::ready);
  CHECK(first.get().completion == "xxxx");
  REQUIRE(waiting.size() == 3);
  for (auto &result : waiting) {
    REQUIRE(result.wait_for(2s) == std::future_status::ready);
    CHECK_FALSE(result.get().no_backend);
  }
  CAPTURE(order);
  REQUIRE(order.size() == 14);
  CHECK(order.find('B') < order.rfind('A'));
  CHECK(order.rfind('A') < order.find('C'));
  CHECK(order.find('C') < order.rfind('B'));
  CHECK(order.rfind('B') < order.find('D'));
  CHECK(f.backend->position_violations == 0);
  CHECK(f.scheduler->SlotManager()->GetUsedSlotCount() == 0);
  CHECK(f.cache->NumFreeBlocks() == 32);
}

TEST_CASE("Refill pacing reserves decode progress across all vacant rows",
          "[scheduler][decode_refill][paced_refill]") {
  using namespace std::chrono_literals;
  const bool interleave = GENERATE(false, true);
  const int workers = GENERATE(0, 1);
  struct Scenario {
    int spacing;
    int enqueue_at;
    int limit;
    std::vector<int> expected;
  };
  const auto scenario =
      GENERATE(Scenario{0, 1, 0, {1, 1, 1}}, Scenario{3, 1, 0, {3, 6, 9}},
               Scenario{2, 5, 0, {5, 7, 9}}, Scenario{3, 1, 2, {3, 6, 11}},
               Scenario{20, 1, 0, {11, 11, 11}});
  CAPTURE(workers, interleave, scenario.spacing, scenario.enqueue_at,
          scenario.limit);
  int steps = 0;
  std::vector<int> admissions;
  std::vector<std::future<InferenceResult>> waiting;
  LocalBatchFixture f(false, 0, true, 16384, workers, scenario.limit, 4,
                      interleave, scenario.spacing);
  f.backend->on_step = [&](const auto &inputs) {
    bool decoding = false;
    for (const auto &in : inputs) {
      if (in.n_past == 0 && in.tokens.front() == 'B')
        admissions.push_back(steps);
      if (in.n_past >= 40)
        decoding = true;
    }
    if (!decoding || ++steps != scenario.enqueue_at)
      return;
    for (int i = 0; i < 3; ++i) {
      InferenceRequest next;
      next.prompt = "B";
      next.model = "local";
      next.max_tokens = 1;
      waiting.push_back(f.scheduler->Generate(std::move(next)));
    }
  };
  InferenceRequest original;
  original.model = "local";
  original.prompt = "A";
  original.max_tokens = 12;
  auto first = f.scheduler->Generate(std::move(original));
  REQUIRE(first.wait_for(2s) == std::future_status::ready);
  REQUIRE(first.get().completion == std::string(12, 'x'));
  REQUIRE(waiting.size() == 3);
  for (auto &future : waiting) {
    REQUIRE(future.wait_for(2s) == std::future_status::ready);
    CHECK(future.get().completion == "x");
  }
  f.scheduler.reset();
  CHECK(admissions == scenario.expected);
  CHECK(steps == 11);
  CHECK(f.backend->position_violations == 0);
  CHECK(f.cache->NumFreeBlocks() == 32);
  const auto text = f.metrics.RenderPrometheus();
  for (const std::string phase : {"backend", "admission", "other"}) {
    CHECK(text.find("inferflux_scheduler_phased_time_us_total{phase=\"" +
                    phase + "\"} ") != std::string::npos);
  }
}

TEST_CASE("Synchronous refill splits prompt chunks around live decode tokens",
          "[scheduler][decode_refill][mixed_refill]") {
  using namespace std::chrono_literals;
  const bool interleave = GENERATE(false, true);
  const int workers = GENERATE(0, 1);
  const int capacity = GENERATE(2, 13);
  std::vector<std::future<InferenceResult>> waiting;
  int mixed = 0, mixed_prompt_tokens = 0, max_submitted = 0;
  bool correct_logits = true;
  LocalBatchFixture f(false, 0, true, 16384, workers, 0, 3, interleave);
  f.backend->token_cap = capacity;
  f.backend->on_step = [&](const auto &inputs) {
    int prompts = 0, decodes = 0;
    for (const auto &in : inputs) {
      int count = static_cast<int>(in.tokens.size());
      if (in.n_past < 40)
        prompts += count;
      else
        decodes += count;
      correct_logits &= in.request_logits == (in.n_past + count >= 40);
    }
    max_submitted = std::max(max_submitted, prompts + decodes);
    if (prompts && decodes) {
      ++mixed;
      mixed_prompt_tokens += prompts;
    }
    if (decodes && waiting.empty()) {
      for (int i = 0; i < 2; ++i) {
        InferenceRequest next;
        next.prompt = "replacement";
        next.model = "local";
        next.max_tokens = 2;
        waiting.push_back(f.scheduler->Generate(std::move(next)));
      }
    }
  };
  InferenceRequest req;
  req.model = "local";
  req.prompt = "long";
  req.max_tokens = 16;
  auto first = f.scheduler->Generate(std::move(req));
  REQUIRE(first.wait_for(2s) == std::future_status::ready);
  CHECK(first.get().completion == std::string(16, 'x'));
  REQUIRE(waiting.size() == 2);
  for (auto &reply : waiting) {
    REQUIRE(reply.wait_for(2s) == std::future_status::ready);
    auto result = reply.get();
    CHECK(result.completion == "xx");
    CHECK(result.prompt_tokens == 40);
  }
  if (!interleave) {
    CHECK(mixed == 0);
  } else if (capacity == 13) {
    // One decode token leaves six tokens for each 40-token prompt.
    CHECK(mixed == 7);
    CHECK(mixed_prompt_tokens == 80);
  } else {
    // Only one new row fits. The other waits for the next vacancy.
    CHECK(mixed > 0);
    CHECK(mixed_prompt_tokens == mixed);
  }
  CHECK(max_submitted <= capacity);
  CHECK(correct_logits);
  CHECK(f.backend->position_violations == 0);
  CHECK(f.scheduler->SlotManager()->GetUsedSlotCount() == 0);
  CHECK(f.cache->NumFreeBlocks() == 32);
  // The last promise is delivered before the executor publishes group
  // metrics. Join the worker before checking the final step count.
  f.scheduler.reset();
  if (mixed > 0) {
    const auto metric =
        "inferflux_scheduler_decode_step_loops_total{mode=\"mixed_refill\"} " +
        std::to_string(mixed) + "\n";
    CHECK(f.metrics.RenderPrometheus().find(metric) != std::string::npos);
  }
}

TEST_CASE("Cancelling a partial refill preserves the original decode and cache",
          "[scheduler][decode_refill][mixed_refill]") {
  using namespace std::chrono_literals;
  std::future<InferenceResult> replacement;
  auto cancel = std::make_shared<std::atomic<bool>>(false);
  int mixed = 0;
  LocalBatchFixture f(true, 0, true, 16384, 1, 1, 2, true);
  f.backend->token_cap = 12;
  f.backend->on_step = [&](const auto &inputs) {
    if (inputs.size() == 2) {
      ++mixed;
      cancel->store(true);
    }
    if (!replacement.valid() && inputs.front().n_past >= 40) {
      InferenceRequest req;
      req.model = "local";
      req.prompt = "cancel";
      req.max_tokens = 3;
      req.cancellation_flag = cancel;
      replacement = f.scheduler->Generate(std::move(req));
    }
  };
  InferenceRequest req;
  req.model = "local";
  req.prompt = "original";
  req.max_tokens = 10;
  auto first = f.scheduler->Generate(std::move(req));
  REQUIRE(first.wait_for(2s) == std::future_status::ready);
  CHECK(first.get().completion == std::string(10, 'x'));
  REQUIRE(replacement.valid());
  REQUIRE(replacement.wait_for(2s) == std::future_status::ready);
  auto cancelled = replacement.get();
  CHECK(cancelled.completion_tokens == 0);
  CHECK(cancelled.cached_prompt_tokens == 0);
  CHECK(mixed == 1);
  CHECK(f.backend->position_violations == 0);
  CHECK(f.prefix->LiveSequences() == 1);
  CHECK(f.prefix->EvictOneSequence());
  CHECK(f.scheduler->SlotManager()->GetUsedSlotCount() == 0);
  CHECK(f.cache->NumFreeBlocks() == 32);
}

TEST_CASE("Mixed refill replays the correct suffix after a prefix lookup",
          "[scheduler][decode_refill][mixed_refill]") {
  using namespace std::chrono_literals;
  const bool copy_fails = GENERATE(false, true);
  std::future<InferenceResult> replacement;
  int prompt_tokens_in_mixed_calls = 0;
  LocalBatchFixture f(true, 0, true, 16384, 1, 1, 3, true);
  f.backend->token_cap = 12;
  auto submit = [&](const std::string &prompt, int tokens) {
    InferenceRequest req;
    req.model = "local";
    req.prompt = prompt;
    req.max_tokens = tokens;
    return f.scheduler->Generate(std::move(req));
  };
  auto seed = submit("seed", 1);
  REQUIRE(seed.wait_for(2s) == std::future_status::ready);
  REQUIRE(seed.get().completion == "x");
  REQUIRE(f.prefix->LiveSequences() == 1);
  f.backend->hybrid_trim_fails = copy_fails;
  f.backend->on_step = [&](const auto &inputs) {
    if (!replacement.valid() && inputs.front().n_past >= 40)
      replacement = submit("seed", 2);
    if (inputs.size() == 2) {
      for (const auto &in : inputs)
        if (in.n_past < 40)
          prompt_tokens_in_mixed_calls += static_cast<int>(in.tokens.size());
    }
  };
  auto original = submit("long", 12);
  REQUIRE(original.wait_for(2s) == std::future_status::ready);
  CHECK(original.get().completion_tokens == 12);
  REQUIRE(replacement.valid());
  REQUIRE(replacement.wait_for(2s) == std::future_status::ready);
  auto result = replacement.get();
  CHECK(result.completion == "xx");
  CHECK(result.cached_prompt_tokens == (copy_fails ? 0 : 39));
  CHECK(prompt_tokens_in_mixed_calls == (copy_fails ? 40 : 1));
  CHECK(f.backend->position_violations == 0);
  while (f.prefix->LiveSequences() > 0)
    REQUIRE(f.prefix->EvictOneSequence());
  CHECK(f.scheduler->SlotManager()->GetUsedSlotCount() == 0);
  CHECK(f.cache->NumFreeBlocks() == 32);
}

TEST_CASE("Standalone refill batches complete prompts within both token caps",
          "[scheduler][decode_refill][batched_refill]") {
  using namespace std::chrono_literals;
  struct Scenario {
    bool enabled;
    int capacity;
    int chunk;
    std::vector<int> widths;
  };
  const auto scenario = GENERATE(
      Scenario{false, 120, 512, {1, 1, 1}}, Scenario{true, 120, 512, {3}},
      Scenario{true, 80, 512, {2, 1}}, Scenario{true, 120, 80, {2, 1}},
      Scenario{true, 79, 512, {1, 1, 1}},
      Scenario{true, 120, 25, {1, 1, 1, 1, 1, 1}});
  const int workers = GENERATE(0, 1);
  CAPTURE(workers, scenario.enabled, scenario.capacity, scenario.chunk);
  std::vector<std::future<InferenceResult>> waiting;
  std::vector<int> widths;
  bool valid = true;
  LocalBatchFixture f(false, 0, true, 16384, workers, 0, 4, false, 0,
                      scenario.enabled, scenario.chunk);
  f.backend->token_cap = scenario.capacity;
  f.backend->after_step = [&](const auto &inputs, auto &outputs) {
    if (inputs.front().n_past >= 40 && waiting.empty()) {
      for (char c : std::string("BCD")) {
        InferenceRequest req;
        req.prompt = std::string(1, c);
        req.client_request_id = req.prompt;
        req.sampling.seed = c;
        req.model = "local";
        req.max_tokens = 2;
        waiting.push_back(f.scheduler->Generate(std::move(req)));
      }
      return;
    }
    if (waiting.empty() || inputs.front().n_past >= 40)
      return;
    widths.push_back(static_cast<int>(inputs.size()));
    int total = 0;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      const auto &in = inputs[i];
      const char token = static_cast<char>(in.tokens.front());
      total += static_cast<int>(in.tokens.size());
      valid &= in.n_past < 40 && in.sequence_generation != 0 &&
               in.sampling.seed == static_cast<unsigned>(token) &&
               in.request_logits == (in.n_past + in.tokens.size() == 40);
      if (inputs.size() > 1)
        valid &= in.client_request_id == std::string(1, token);
      if (in.request_logits && i < outputs.size())
        outputs[i].piece = std::string(1, token);
    }
    valid &= total <= std::min(scenario.capacity, scenario.chunk);
  };
  InferenceRequest req;
  req.model = "local";
  req.prompt = "A";
  req.max_tokens = 8;
  auto first = f.scheduler->Generate(std::move(req));
  REQUIRE(first.wait_for(2s) == std::future_status::ready);
  REQUIRE(first.get().completion == "xxxxxxxx");
  REQUIRE(waiting.size() == 3);
  for (int i = 0; i < 3; ++i) {
    REQUIRE(waiting[i].wait_for(2s) == std::future_status::ready);
    CHECK(waiting[i].get().completion == std::string(1, 'B' + i) + "x");
  }
  CHECK(widths == scenario.widths);
  CHECK(valid);
  CHECK(f.backend->position_violations == 0);
  CHECK(f.scheduler->SlotManager()->GetUsedSlotCount() == 0);
  CHECK(f.cache->NumFreeBlocks() == 32);
}

TEST_CASE("A failed batched prompt restarts from clean KV without replaying "
          "successful peers",
          "[scheduler][decode_refill][batched_refill]") {
  using namespace std::chrono_literals;
  const bool missing_output = GENERATE(false, true);
  std::vector<std::future<InferenceResult>> waiting;
  std::string replayed;
  int batches = 0;
  LocalBatchFixture f(false, 0, true, 16384, 1, 0, 3, false, 0, true);
  f.backend->after_step = [&](const auto &inputs, auto &outputs) {
    if (inputs.front().n_past >= 40 && waiting.empty()) {
      for (const char c : std::string("BC")) {
        InferenceRequest next;
        next.model = "local";
        next.prompt = std::string(1, c);
        next.max_tokens = 2;
        waiting.push_back(f.scheduler->Generate(std::move(next)));
      }
    } else if (!waiting.empty() && inputs.front().n_past == 0) {
      if (inputs.size() == 2 && outputs.size() == 2) {
        ++batches;
        if (missing_output)
          outputs.pop_back();
        else
          outputs.back().ok = false;
      } else {
        replayed += static_cast<char>(inputs.front().tokens.front());
      }
    }
  };
  InferenceRequest req;
  req.model = "local";
  req.prompt = "A";
  req.max_tokens = 8;
  auto first = f.scheduler->Generate(std::move(req));
  REQUIRE(first.wait_for(2s) == std::future_status::ready);
  REQUIRE(first.get().completion == "xxxxxxxx");
  REQUIRE(waiting.size() == 2);
  for (auto &reply : waiting) {
    REQUIRE(reply.wait_for(2s) == std::future_status::ready);
    CHECK(reply.get().completion == "xx");
  }
  const auto metrics = f.metrics.RenderPrometheus();
  CHECK(metrics.find("inferflux_scheduler_refill_prefill_batches_total 1\n") !=
        std::string::npos);
  CHECK(metrics.find("inferflux_scheduler_refill_prefill_rows_total 2\n") !=
        std::string::npos);
  CHECK(metrics.find("inferflux_scheduler_refill_prefill_retries_total " +
                     std::to_string(missing_output ? 2 : 1) + "\n") !=
        std::string::npos);
  CHECK(batches == 1);
  CHECK(replayed == (missing_output ? "BC" : "C"));
  CHECK(f.backend->position_violations == 0);
  CHECK(f.scheduler->SlotManager()->GetUsedSlotCount() == 0);
  CHECK(f.cache->NumFreeBlocks() == 32);
}

TEST_CASE("Batched refill charges only the replayed suffix against the cap",
          "[scheduler][decode_refill][batched_refill]") {
  using namespace std::chrono_literals;
  const bool copy_fails = GENERATE(false, true);
  std::vector<std::future<InferenceResult>> waiting;
  std::vector<int> sizes;
  LocalBatchFixture f(true, 0, true, 16384, 1, 0, 4, false, 0, true);
  f.backend->token_cap = 41;
  auto submit = [&](const std::string &prompt, int tokens) {
    InferenceRequest req;
    req.model = "local";
    req.prompt = prompt;
    req.max_tokens = tokens;
    return f.scheduler->Generate(std::move(req));
  };
  auto seed = submit("seed", 1);
  REQUIRE(seed.wait_for(2s) == std::future_status::ready);
  REQUIRE(seed.get().completion == "x");
  REQUIRE(f.prefix->LiveSequences() == 1);
  f.backend->hybrid_trim_fails = copy_fails;
  f.backend->on_step = [&](const auto &inputs) {
    if (inputs.front().n_past >= 40 && waiting.empty()) {
      waiting.push_back(submit("seed", 2));
      waiting.push_back(submit("new", 2));
    } else if (inputs.size() == 2 && inputs.front().n_past < 40) {
      for (const auto &in : inputs)
        sizes.push_back(static_cast<int>(in.tokens.size()));
    }
  };
  auto original = submit("long", 10);
  REQUIRE(original.wait_for(2s) == std::future_status::ready);
  REQUIRE(original.get().completion_tokens == 10);
  REQUIRE(waiting.size() == 2);
  for (int i = 0; i < 2; ++i) {
    REQUIRE(waiting[i].wait_for(2s) == std::future_status::ready);
    auto answer = waiting[i].get();
    CHECK(answer.completion == "xx");
    CHECK(answer.cached_prompt_tokens == (i == 0 && !copy_fails ? 39 : 0));
  }
  CHECK(sizes == (copy_fails ? std::vector<int>{} : std::vector<int>{1, 40}));
  CHECK(f.backend->position_violations == 0);
  while (f.prefix->LiveSequences() > 0)
    REQUIRE(f.prefix->EvictOneSequence());
  CHECK(f.scheduler->SlotManager()->GetUsedSlotCount() == 0);
  CHECK(f.cache->NumFreeBlocks() == 32);
}
