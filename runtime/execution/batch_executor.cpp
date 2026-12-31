#include "runtime/execution/batch_executor.h"
#include "runtime/backends/backend_utils.h"
#include "runtime/backends/llama/llama_cpp_backend.h"
#include "server/logging/logger.h"
#include "server/metrics/metrics.h"
#include <future>
#include <map>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <thread>
#include <unordered_map>

using json = nlohmann::json;

namespace inferflux {

namespace {

// Stamps the first-token timestamp only if unset, so later blanket stamps
// (slice/step finalizers, Generate() return) never overwrite the genuine
// first emission recorded by the per-chunk callback or first decode step.
void MarkFirstTokenIfUnset(InferenceRequest &req) {
  if (req.first_token_time == std::chrono::steady_clock::time_point{}) {
    req.first_token_time = std::chrono::steady_clock::now();
  }
}

bool IsNonAccumulatingCompletion(std::string_view text) {
  return text == "[batch state error]" || IsBackendEmptyResponse(text);
}

bool IsVisibleGeneratedPiece(std::string_view piece) { return !piece.empty(); }

bool AppendGeneratedPiece(InferenceRequest *req, std::string_view raw_piece,
                          std::string *completion, MetricsRegistry *metrics,
                          const TokenLogprob *lp = nullptr) {
  if (!req || !completion || !metrics) {
    return false;
  }
  auto assembled = req->output_utf8.Append(raw_piece);
  metrics->RecordOutputUtf8Replacements(assembled.replacements);
  if (assembled.text.empty()) {
    return false;
  }

  completion->append(assembled.text);
  // First visible piece = the perceived first token; stamp before the
  // on_token emission so TTFT reflects when the client could first see it.
  MarkFirstTokenIfUnset(*req);
  std::string emit_piece;
  const bool stop_hit =
      ApplyStop(assembled.text, *completion, req->stop, &emit_piece);
  if (req->on_token && !emit_piece.empty()) {
    metrics->RecordStreamTokens(1);
    req->on_token(emit_piece, lp);
  }
  return stop_hit;
}

void FinishGeneratedText(InferenceRequest *req, std::string *completion,
                         MetricsRegistry *metrics) {
  if (!req || !completion || !metrics) {
    return;
  }
  auto assembled = req->output_utf8.Finish();
  metrics->RecordOutputUtf8Replacements(assembled.replacements);
  if (assembled.text.empty()) {
    return;
  }
  completion->append(assembled.text);
  MarkFirstTokenIfUnset(*req);
  if (req->on_token) {
    metrics->RecordStreamTokens(1);
    req->on_token(assembled.text, nullptr);
  }
}

int MaxNonEmittingSteps(int max_tokens) { return std::max(max_tokens * 8, 32); }

// Per-slice fairness plan shared by the phased executors: seeds the result
// identity, consumes the granted timeslice, and computes this slice's decode
// limit from the request budget, remaining budget, timeslice, and decode-burst
// tuning. Previously duplicated (drifted) across ExecuteBatchDecodePhased and
// ExecuteUnifiedBatchPhased.
struct FairnessSlicePlan {
  int decode_limit{1};
  int max_non_emitting_steps{32};
  bool slice_active{false};
};

FairnessSlicePlan PlanFairnessSlice(InferenceRequest *req, InferenceResult *out,
                                    int decode_burst_tokens) {
  req->fairness.yielded = false;
  out->model_id =
      req->resolved_model.empty() ? req->model : req->resolved_model;
  out->prompt_tokens = req->fairness.reported_prompt_tokens >= 0
                           ? req->fairness.reported_prompt_tokens
                           : static_cast<int>(req->prompt_tokens.size());
  int limit = req->max_tokens;
  if (req->fairness.remaining_decode_tokens >= 0) {
    limit = std::min(limit, req->fairness.remaining_decode_tokens);
  }
  int slice = req->fairness.timeslice_tokens;
  req->fairness.last_timeslice_tokens = slice;
  req->fairness.timeslice_tokens = 0;
  if (slice > 0) {
    limit = std::min(limit, slice);
  }
  if (decode_burst_tokens > 0) {
    limit = std::min(limit, decode_burst_tokens);
  }
  if (limit <= 0) {
    limit = 1;
  }
  FairnessSlicePlan plan;
  plan.decode_limit = limit;
  plan.max_non_emitting_steps = MaxNonEmittingSteps(req->max_tokens);
  plan.slice_active = (slice > 0) || (decode_burst_tokens > 0);
  return plan;
}

// Shared fairness accounting for one finished executor slice: token charge
// (prompt component on the first slice), the yield-vs-finish decision, output
// accumulation, and the remaining-decode-budget update. Previously duplicated
// across the two phased executors (the service-token charge already drifted
// once in a third copy).
void FinalizeFairnessSlice(InferenceRequest *req, InferenceResult *out, int gen,
                           bool slice_active, int decode_limit,
                           int current_token, MetricsRegistry *metrics) {
  bool first_slice = (req->fairness.total_completion_tokens == 0);
  int fairness_delta = gen;
  if (first_slice) {
    int prompt_comp = out->prompt_tokens;
    if (prompt_comp <= 0 && req->fairness.reported_prompt_tokens >= 0) {
      prompt_comp = req->fairness.reported_prompt_tokens;
    }
    fairness_delta += prompt_comp;
  }
  if (fairness_delta > 0) {
    metrics->RecordFairnessTokens(req->fairness.priority_level, fairness_delta);
  }
  req->fairness.service_tokens += gen;
  req->fairness.total_completion_tokens += gen;
  out->finish_reason_length = !out->no_backend && req->ReachedTokenLimit();

  bool exhausted = slice_active && gen >= decode_limit;
  const int remaining_after_slice =
      (req->fairness.remaining_decode_tokens >= 0)
          ? std::max(0, req->fairness.remaining_decode_tokens - gen)
          : -1;
  if (slice_active && exhausted && remaining_after_slice > 0) {
    req->fairness.yielded = true;
    metrics->RecordFairnessYield(req->fairness.priority_level, gen,
                                 remaining_after_slice);
    req->phase = RequestPhase::kPending;
    req->first_token = current_token;
  } else {
    req->phase = RequestPhase::kFinished;
    req->first_token = -1;
    FinishGeneratedText(req, &out->completion, metrics);
  }
  req->first_piece.clear();

  if (!out->completion.empty() &&
      !IsNonAccumulatingCompletion(out->completion)) {
    req->accumulated_output.append(out->completion);
  }
  if (req->fairness.remaining_decode_tokens >= 0) {
    req->fairness.remaining_decode_tokens = remaining_after_slice;
  }
}

bool HasValidUnifiedPhasedState(const InferenceRequest &req) {
  if (req.n_past < 0 || req.sequence_id < 0) {
    return false;
  }
  if (req.first_token >= 0) {
    return true;
  }
  if (req.n_past == 0 && !req.bpe_prompt_tokens.empty()) {
    return true;
  }
  return req.n_past > 0 && !req.bpe_prompt_tokens.empty() &&
         req.prefill_offset > 0 &&
         req.prefill_offset < static_cast<int>(req.bpe_prompt_tokens.size());
}

bool UnifiedAssemblyDebugEnabled() {
  static const bool enabled = []() {
    const char *value = std::getenv("INFERFLUX_DEBUG_UNIFIED_ASSEMBLY");
    return value && std::string_view(value) != "0" &&
           std::string_view(value) != "false" &&
           std::string_view(value) != "FALSE";
  }();
  return enabled;
}

int UnifiedAssemblyDebugLimit() {
  static const int limit = []() {
    const char *value = std::getenv("INFERFLUX_DEBUG_UNIFIED_ASSEMBLY_LIMIT");
    if (!value || *value == '\0') {
      return 200;
    }
    try {
      return std::max(1, std::stoi(value));
    } catch (const std::exception &) {
      return 200;
    }
  }();
  return limit;
}

bool ConsumeUnifiedAssemblyBudget() {
  static std::atomic<int> budget{UnifiedAssemblyDebugLimit()};
  int current = budget.load(std::memory_order_relaxed);
  while (current > 0) {
    if (budget.compare_exchange_weak(current, current - 1,
                                     std::memory_order_relaxed)) {
      return true;
    }
  }
  return false;
}

std::string DebugSnippet(std::string_view text, std::size_t max_len = 96) {
  if (text.size() <= max_len) {
    return std::string(text);
  }
  return std::string(text.substr(0, max_len)) + "...";
}

void LogUnifiedAssemblyState(std::string_view stage,
                             const InferenceRequest &req,
                             std::string_view piece,
                             std::string_view completion, int token,
                             int tokens_generated, int n_past, bool stop_hit,
                             bool active) {
  if (!UnifiedAssemblyDebugEnabled() || !ConsumeUnifiedAssemblyBudget()) {
    return;
  }
  log::Info("batch_executor",
            "unified_assembly[" + std::string(stage) +
                "]: request_id=" + std::to_string(req.id) +
                ", sequence_id=" + std::to_string(req.sequence_id) +
                ", n_past=" + std::to_string(n_past) +
                ", token=" + std::to_string(token) +
                ", generated=" + std::to_string(tokens_generated) +
                ", stop_hit=" + std::string(stop_hit ? "true" : "false") +
                ", active=" + std::string(active ? "true" : "false") +
                ", piece=" + json(DebugSnippet(piece)).dump() +
                ", completion=" + json(DebugSnippet(completion)).dump());
}

LlamaCppBackend::UnifiedBatchInput
MakeUnifiedBatchInput(const InferenceRequest &req, int n_past,
                      std::vector<int> tokens, bool request_logits) {
  LlamaCppBackend::UnifiedBatchInput input;
  input.sequence_id = req.sequence_id;
  input.n_past = n_past;
  input.tokens = std::move(tokens);
  input.request_logits = request_logits;
  input.sampling = req.sampling;
  input.request_id = static_cast<int64_t>(req.id);
  input.client_request_id = req.client_request_id;
  input.sequence_generation = req.sequence_generation;
  input.logprob_top_n = req.collect_logprobs ? req.logprob_top_n : -1;
  return input;
}

// Burst decode is eligible for a step when every request is past prefill and
// every input is a single-token greedy decode — the exact set the direct
// step path already routes here (grammar/logprobs/response-format requests
// are excluded upstream by the scheduler).
bool BurstStepEligible(
    const std::vector<InferenceRequest *> &active_reqs,
    const std::vector<LlamaCppBackend::UnifiedBatchInput> &batch_inputs) {
  if (batch_inputs.empty() || active_reqs.size() != batch_inputs.size()) {
    return false;
  }
  for (auto *req : active_reqs) {
    if (!req || req->execution.in_prefill) {
      return false;
    }
  }
  for (const auto &input : batch_inputs) {
    if (input.tokens.size() != 1 || !input.request_logits ||
        input.sampling.temperature > 0.0f || input.logprob_top_n >= 0) {
      // logprob-carrying requests are burst-ineligible (ADR-0007 Stage 1):
      // the burst fast path does not produce per-token logprobs.
      return false;
    }
  }
  return true;
}

// RAII guard that calls SetupSampler before execution and TeardownSampler on
// scope exit.  Always sets up a sampler chain (grammar optional), so sampling
// params (temperature, top_p, …) are always in effect.
class SamplerScope {
public:
  SamplerScope(const InferenceRequest &req,
               const std::shared_ptr<BackendInterface> &backend)
      : backend_(backend ? backend.get() : nullptr) {
    if (!backend_)
      return;
    const auto &c = req.response_format.constraint;
    backend_->SetupSampler(c.has_grammar ? c.grammar : "",
                           c.has_grammar ? c.root : "", req.sampling);
    active_ = true;
  }

  // Alternate constructor for unified batch phased execution where grammar and
  // sampling params are provided directly (not via InferenceRequest).
  SamplerScope(BackendInterface *backend, const std::string &grammar,
               const std::string &root, const SamplingParams &sp)
      : backend_(backend) {
    if (!backend_)
      return;
    backend_->SetupSampler(grammar, root, sp);
    active_ = true;
  }

  SamplerScope(const SamplerScope &) = delete;
  SamplerScope &operator=(const SamplerScope &) = delete;

  ~SamplerScope() {
    if (active_ && backend_) {
      backend_->TeardownSampler();
    }
  }

private:
  BackendInterface *backend_{nullptr};
  bool active_{false};
};

// Partition unified-batch inputs into prefill/decode lanes, submit both
// async lanes before waiting (so async backends can overlap them), then
// collect each lane and scatter outputs back by position. Shared by the
// phased executor (scratch vectors reused across steps) and the stepwise
// executor; previously an exact duplicate. Returns false when a lane submit
// fails or returns a mismatched output count; outputs may be partially
// filled on failure and callers own their failure policy.
bool RunAsyncUnifiedLanes(
    LlamaCppBackend *backend,
    const std::vector<LlamaCppBackend::UnifiedBatchInput> &batch_inputs,
    const std::function<bool(std::size_t)> &is_prefill,
    std::vector<LlamaCppBackend::UnifiedBatchInput> *decode_inputs,
    std::vector<LlamaCppBackend::UnifiedBatchInput> *prefill_inputs,
    std::vector<std::size_t> *decode_positions,
    std::vector<std::size_t> *prefill_positions,
    std::vector<LlamaCppBackend::UnifiedBatchOutput> *outputs) {
  decode_inputs->clear();
  prefill_inputs->clear();
  decode_positions->clear();
  prefill_positions->clear();
  for (std::size_t j = 0; j < batch_inputs.size(); ++j) {
    if (is_prefill(j)) {
      prefill_positions->push_back(j);
      prefill_inputs->push_back(batch_inputs[j]);
    } else {
      decode_positions->push_back(j);
      decode_inputs->push_back(batch_inputs[j]);
    }
  }
  outputs->resize(batch_inputs.size());
  bool ok = true;
  LlamaCppBackend::UnifiedBatchHandle decode_handle = 0;
  LlamaCppBackend::UnifiedBatchHandle prefill_handle = 0;
  if (!decode_inputs->empty()) {
    decode_handle = backend->SubmitUnifiedBatchAsync(
        *decode_inputs, LlamaCppBackend::UnifiedBatchLane::kDecode);
    if (decode_handle == 0) {
      ok = false;
    }
  }
  if (ok && !prefill_inputs->empty()) {
    prefill_handle = backend->SubmitUnifiedBatchAsync(
        *prefill_inputs, LlamaCppBackend::UnifiedBatchLane::kPrefill);
    if (prefill_handle == 0) {
      ok = false;
    }
  }
  const auto collect_lane = [&](LlamaCppBackend::UnifiedBatchHandle handle,
                                const std::vector<std::size_t> &positions) {
    if (handle == 0) {
      return;
    }
    std::vector<LlamaCppBackend::UnifiedBatchOutput> lane_outputs;
    if (!WaitForUnifiedBatchAsync(backend, handle, &lane_outputs) ||
        lane_outputs.size() != positions.size()) {
      ok = false;
      return;
    }
    for (std::size_t i = 0; i < positions.size(); ++i) {
      (*outputs)[positions[i]] = std::move(lane_outputs[i]);
    }
  };
  collect_lane(decode_handle, *decode_positions);
  collect_lane(prefill_handle, *prefill_positions);
  return ok;
}

BatchExecutor::UnifiedBatchTuning
NormalizeUnifiedBatchTuning(BatchExecutor::UnifiedBatchTuning raw) {
  raw.decode_burst_tokens = std::max(0, raw.decode_burst_tokens);
  raw.chunked_prefill_tokens = std::max(1, raw.chunked_prefill_tokens);
  if (!std::isfinite(raw.mixed_prefill_budget_ratio)) {
    raw.mixed_prefill_budget_ratio = 1.0;
  }
  raw.mixed_prefill_budget_ratio =
      std::clamp(raw.mixed_prefill_budget_ratio, 0.0, 1.0);
  return raw;
}

int ComputePrefillChunkCap(int backend_step_token_cap, int active_decode_reqs,
                           int active_prefill_reqs,
                           const BatchExecutor::UnifiedBatchTuning &tuning) {
  const int bounded_chunk_limit = std::max(
      1, std::min(tuning.chunked_prefill_tokens, backend_step_token_cap));
  const int scaled_prefill_budget = std::max(
      1,
      static_cast<int>(std::floor(static_cast<double>(backend_step_token_cap) *
                                  tuning.mixed_prefill_budget_ratio)));
  const int prefill_token_budget =
      std::max(1, std::min(bounded_chunk_limit, scaled_prefill_budget) -
                      active_decode_reqs);
  if (active_prefill_reqs <= 0) {
    return bounded_chunk_limit;
  }
  return std::max(1, std::min(bounded_chunk_limit,
                              prefill_token_budget / active_prefill_reqs));
}

} // namespace

BatchExecutor::BatchExecutor(
    SimpleTokenizer *tokenizer, std::shared_ptr<CPUDeviceContext> device,
    std::shared_ptr<PagedKVCache> cache, std::shared_ptr<ModelRouter> router,
    std::shared_ptr<SpeculativeDecoder> speculative_decoder,
    MetricsRegistry *metrics)
    : BatchExecutor(tokenizer, std::move(device), std::move(cache),
                    std::move(router), std::move(speculative_decoder),
                    UnifiedBatchTuning{}, metrics) {}

BatchExecutor::BatchExecutor(
    SimpleTokenizer *tokenizer, std::shared_ptr<CPUDeviceContext> device,
    std::shared_ptr<PagedKVCache> cache, std::shared_ptr<ModelRouter> router,
    std::shared_ptr<SpeculativeDecoder> speculative_decoder,
    UnifiedBatchTuning tuning, MetricsRegistry *metrics,
    std::shared_ptr<RadixPrefixCache> prefix_cache,
    scheduler::SequenceSlotManager *slots)
    : tokenizer_(tokenizer), device_(std::move(device)),
      cache_(std::move(cache)), router_(std::move(router)),
      speculative_decoder_(std::move(speculative_decoder)),
      tuning_(NormalizeUnifiedBatchTuning(tuning)),
      metrics_(metrics ? *metrics : GlobalMetrics()),
      prefix_cache_(std::move(prefix_cache)), slots_(slots) {}

std::vector<InferenceResult> BatchExecutor::ExecuteBatch(
    const RequestBatch &batch,
    const std::vector<std::shared_ptr<LlamaCppBackend>> &backend_overrides) {
  std::vector<InferenceResult> results(batch.requests.size());
  ExecuteBatch(batch, backend_overrides,
               [&](std::size_t i, InferenceResult result) {
                 results[i] = std::move(result);
               });
  return results;
}

bool BatchExecutor::CanRefill(const InferenceRequest &req) {
  return !req.embedding_request && HasValidUnifiedPhasedState(req) &&
         !req.response_format.constraint.has_grammar &&
         !req.response_format.has_format;
}

void BatchExecutor::ExecuteBatch(
    const RequestBatch &batch,
    const std::vector<std::shared_ptr<LlamaCppBackend>> &backend_overrides,
    const ResultSink &deliver, const RefillPolicy *refill) {
  // Keep the existing per-backend execution path, but run independent verified
  // devices concurrently within an admitted batch. One task per device keeps
  // same-device models serialized; no process visibility settings are changed.
  // SpeculativeDecoder is shared and has no cross-device concurrency contract.
  struct DeviceBatch {
    RequestBatch batch;
    std::vector<std::shared_ptr<LlamaCppBackend>> backends;
    std::vector<size_t> indices;
  };
  std::map<std::string, DeviceBatch> device_batches;
  bool all_placed = !speculative_decoder_;
  for (size_t i = 0; all_placed && i < batch.requests.size(); ++i) {
    auto backend =
        i < backend_overrides.size() ? backend_overrides[i] : nullptr;
    auto placement_backend = batch.requests[i]->direct_backend;
    if (!placement_backend) {
      placement_backend =
          backend ? backend : ResolveBackend(batch.requests[i]->model, nullptr);
      if (!backend)
        backend = std::dynamic_pointer_cast<LlamaCppBackend>(placement_backend);
    }
    const auto placement =
        placement_backend ? placement_backend->Placement() : DevicePlacement{};
    if (!placement_backend || placement.state != "verified_weights" ||
        placement.effective.empty()) {
      all_placed = false;
      break;
    }
    auto &group = device_batches[placement.effective];
    group.batch.batch_id = batch.batch_id;
    group.batch.requests.push_back(batch.requests[i]);
    group.backends.push_back(std::move(backend));
    group.indices.push_back(i);
  }
  if (all_placed && device_batches.size() > 1) {
    std::vector<std::future<std::vector<InferenceResult>>> tasks;
    for (const auto &entry : device_batches) {
      // C++17 lambdas cannot capture structured bindings.
      const auto &device = entry.first;
      const auto &group = entry.second;
      tasks.push_back(std::async(std::launch::async, [this, group, device] {
        const auto started = std::chrono::steady_clock::now();
        struct Diagnostic {
          std::function<void()> emit;
          ~Diagnostic() { emit(); }
        } diagnostic{[&] {
          const char *enabled = std::getenv("INFERFLUX_PLACEMENT_DIAGNOSTICS");
          if (!enabled || std::string(enabled) != "1")
            return;
          json ids = json::array();
          for (const auto *request : group.batch.requests)
            ids.push_back(request->client_request_id);
          const auto ended = std::chrono::steady_clock::now();
          log::Info("placement_execution",
                    json({{"scope", "host_backend_call"},
                          {"device", device},
                          {"request_ids", ids},
                          {"start_ns",
                           std::chrono::duration_cast<std::chrono::nanoseconds>(
                               started.time_since_epoch())
                               .count()},
                          {"end_ns",
                           std::chrono::duration_cast<std::chrono::nanoseconds>(
                               ended.time_since_epoch())
                               .count()}})
                        .dump());
        }};
        try {
          auto results = ExecuteBatch(group.batch, group.backends);
          // Cross-device delivery is deferred until all groups join. A full
          // generation in this group may have overwritten sequence zero
          // after phased decode but before the scheduler receives its row.
          for (size_t i = 0; i < group.batch.requests.size(); ++i) {
            auto *row = group.batch.requests[i];
            if (row->sequence_id != 0 || !row->cache_prefill_complete)
              continue;
            for (size_t j = 0; j < group.batch.requests.size(); ++j) {
              const auto &path = group.batch.requests[j]->cache_execution_path;
              if (!results[j].sequence_overloaded &&
                  group.backends[j] == group.backends[i] &&
                  (path == "full_generate" || path == "full_generate_images"))
                row->cache_prefill_complete = false;
            }
          }
          return results;
        } catch (const std::exception &) {
          std::vector<InferenceResult> failed(group.batch.requests.size());
          for (size_t i = 0; i < failed.size(); ++i) {
            auto &request = *group.batch.requests[i];
            failed[i].no_backend = true;
            failed[i].model_id = request.resolved_model.empty()
                                     ? request.model
                                     : request.resolved_model;
            failed[i].completion = "backend execution failed";
            request.phase = RequestPhase::kFinished;
            request.fairness.yielded = false;
            request.cache_prefill_complete = false;
            request.cache_reused_tokens = 0;
          }
          return failed;
        }
      }));
    }
    // Keep asynchronous device tasks isolated from scheduler-owned state.
    // Join all of them before releasing any leases on the caller's thread.
    for (auto &task : tasks)
      task.wait();
    size_t task = 0;
    for (const auto &[device, group] : device_batches) {
      auto responses = tasks[task++].get();
      for (size_t j = 0; j < group.indices.size(); ++j)
        deliver(group.indices[j], std::move(responses[j]));
    }
    return;
  }
  std::size_t n = batch.requests.size();
  std::vector<bool> handled(n, false);
  double total_prefill_ms = 0.0;
  double total_decode_ms = 0.0;

  // Identify requests eligible for multi-sequence batch decode and group them
  // by backend instance so mixed-model/multi-hardware batches still benefit
  // from unified phased execution per backend.
  // Eligibility: phased decode (n_past >= 0, seq_id >= 0), no grammar
  // constraints, no logprob collection, no response format.
  // Grammar uses per-backend grammar_sampler_ — not safe to interleave across
  // backends.
  struct EligibleGroup {
    std::shared_ptr<LlamaCppBackend> backend;
    std::vector<std::size_t> indices;
  };
  std::vector<EligibleGroup> eligible_groups;
  std::unordered_map<LlamaCppBackend *, std::size_t> group_index_by_backend;

  for (std::size_t i = 0; i < n; ++i) {
    auto *req = batch.requests[i];
    auto be = (i < backend_overrides.size()) ? backend_overrides[i] : nullptr;
    if (!CanRefill(*req) || req->direct_backend)
      continue;
    if (!be)
      be = std::dynamic_pointer_cast<LlamaCppBackend>(
          ResolveBackend(req->model, nullptr));
    if (be && be->IsReady()) {
      auto *key = be.get();
      auto it = group_index_by_backend.find(key);
      if (it == group_index_by_backend.end()) {
        group_index_by_backend.emplace(key, eligible_groups.size());
        eligible_groups.push_back({be, {}});
        it = group_index_by_backend.find(key);
      }
      eligible_groups[it->second].indices.push_back(i);
    }
  }

  if (refill && eligible_groups.size() == 1 &&
      eligible_groups.front().indices.size() == n) {
    auto rows = batch.requests;
    const double elapsed = ExecuteUnifiedBatchPhased(
        rows, eligible_groups.front().backend, deliver, refill);
    metrics_.RecordDecodeDuration(elapsed);
    return;
  }

  for (const auto &group : eligible_groups) {
    std::vector<InferenceRequest *> eligible_reqs;
    eligible_reqs.reserve(group.indices.size());
    for (auto idx : group.indices) {
      eligible_reqs.push_back(batch.requests[idx]);
    }
    // Use the unified execution path (§P1b) to interleave prefill and decode
    // tokens.
    total_decode_ms +=
        ExecuteUnifiedBatchPhased(eligible_reqs, group.backend,
                                  [&](std::size_t j, InferenceResult result) {
                                    const auto index = group.indices[j];
                                    handled[index] = true;
                                    deliver(index, std::move(result));
                                  });
  }

  // Process remaining requests individually (non-eligible).
  for (std::size_t i = 0; i < n; ++i) {
    if (handled[i])
      continue;
    auto *request = batch.requests[i];
    std::shared_ptr<LlamaCppBackend> backend_override;
    if (i < backend_overrides.size()) {
      backend_override = backend_overrides[i];
    }
    auto outcome = ExecuteRequest(*request, backend_override);
    deliver(i, std::move(outcome.result));
    total_prefill_ms += outcome.prefill_ms;
    total_decode_ms += outcome.decode_ms;
  }

  if (total_prefill_ms > 0) {
    metrics_.RecordPrefillDuration(total_prefill_ms);
  }
  if (total_decode_ms > 0) {
    metrics_.RecordDecodeDuration(total_decode_ms);
  }
}

BatchExecutor::ExecutionOutcome BatchExecutor::ExecuteRequest(
    InferenceRequest &inference,
    std::shared_ptr<LlamaCppBackend> backend_override) {
  ExecutionOutcome outcome;
  auto &response = outcome.result;
  response.prompt_tokens = static_cast<int>(inference.prompt_tokens.size());
  inference.fairness.yielded = false;

  if (inference.cancellation_flag && inference.cancellation_flag->load()) {
    inference.phase = RequestPhase::kAborted;
    MarkFirstTokenIfUnset(inference);
    response.no_backend = true;
    response.completion = "[cancelled]";
    return outcome;
  }

  std::string resolved_model = inference.resolved_model;
  std::shared_ptr<BackendInterface> backend = inference.direct_backend;
  if (!backend)
    backend = std::move(backend_override);
  if (!backend) {
    backend = ResolveBackend(inference.model, &resolved_model);
    inference.resolved_model = resolved_model;
  }
  if (resolved_model.empty()) {
    resolved_model = inference.model;
  }
  response.model_id = resolved_model;

  bool backend_ready = backend && backend->IsReady();
  if (inference.embedding_request) {
    try {
      if (!backend || !backend->IsReady() ||
          inference.embedding_offset >= inference.embedding_inputs.size()) {
        throw std::runtime_error("embedding backend unavailable");
      }
      const auto end =
          std::min(inference.embedding_inputs.size(),
                   inference.embedding_offset + inference.embedding_slice_size);
      std::vector<std::string> inputs(inference.embedding_inputs.begin() +
                                          inference.embedding_offset,
                                      inference.embedding_inputs.begin() + end);
      response.embeddings = backend->EmbedBatch(inputs);
      if (response.embeddings.size() != inputs.size() ||
          std::any_of(response.embeddings.begin(), response.embeddings.end(),
                      [](const auto &value) { return value.empty(); })) {
        throw std::runtime_error("embedding execution failed");
      }
      response.prompt_tokens = 0;
      for (const auto &input : inputs) {
        response.prompt_tokens += backend->EmbeddingTokenCount(input);
      }
    } catch (const std::exception &error) {
      response.no_backend = true;
      response.completion = error.what();
      response.embeddings.clear();
      response.prompt_tokens = 0;
    } catch (...) {
      response.no_backend = true;
      response.completion = "embedding execution failed";
      response.embeddings.clear();
      response.prompt_tokens = 0;
    }
    inference.phase = RequestPhase::kFinished;
    return outcome;
  }
  bool backend_empty_generation = false;
  int slice_limit = inference.fairness.timeslice_tokens;
  inference.fairness.last_timeslice_tokens = slice_limit;
  inference.fairness.timeslice_tokens =
      0; // consumed; refreshed on next fairness pass.
  // Slice caps assume the request can resume cheaply from retained KV state
  // (n_past/sequence_id, i.e. the Decode() continuation below). The legacy
  // Generate()/GenerateWithImages() paths re-prefill the whole prompt on
  // every executor pass and carry no cross-pass context, so slicing them
  // multiplies prompt compute by max_tokens/slice and concatenates
  // independent slice continuations into garbage output. Never slice a
  // stateless pass.
  const bool slice_resumable =
      inference.n_past >= 0 && inference.sequence_id >= 0;
  int decode_limit = inference.max_tokens;
  if (inference.fairness.remaining_decode_tokens >= 0) {
    decode_limit =
        std::min(decode_limit, inference.fairness.remaining_decode_tokens);
  }
  if (slice_limit > 0 && slice_resumable) {
    decode_limit = std::min(decode_limit, slice_limit);
  }
  if (tuning_.decode_burst_tokens > 0 && slice_resumable) {
    decode_limit = std::min(decode_limit, tuning_.decode_burst_tokens);
    if (slice_limit <= 0) {
      // Reuse fairness-yield semantics for bounded decode bursts.
      slice_limit = tuning_.decode_burst_tokens;
    }
  }
  if (decode_limit <= 0) {
    decode_limit = 1;
  }

  // Prefill phase: prompt token counting (mirrors what the backend will
  // evaluate).
  {
    ExecutionTimer prefill_timer;
    if (backend_ready) {
      response.prompt_tokens =
          !inference.has_images && !inference.bpe_prompt_tokens.empty()
              ? static_cast<int>(inference.bpe_prompt_tokens.size())
              : backend->TokenCount(inference.prompt);
    }
    if (inference.fairness.total_completion_tokens == 0) {
      inference.fairness.reported_prompt_tokens = response.prompt_tokens;
      if (inference.fairness.service_tokens == 0) {
        inference.fairness.service_tokens = response.prompt_tokens;
      }
    }
    outcome.prefill_ms = prefill_timer.ElapsedMs();
  }

  // Image generation is a llama.cpp extension, outside BackendInterface.
  // Validate it before reserving a page or configuring the sampler.
  std::shared_ptr<LlamaCppBackend> vision;
  if (inference.has_images && backend_ready && backend->SupportsVision()) {
    vision = std::dynamic_pointer_cast<LlamaCppBackend>(backend);
    if (!vision) {
      response.no_backend = true;
      response.completion = "Image generation unavailable for this backend";
      return outcome;
    }
  }

  // Generate clears sequence zero. A yielded row or a retained session
  // can still own it after the other rows in this batch have returned.
  struct FallbackLease {
    scheduler::SequenceSlotManager *slots;
    const BackendInterface *owner{nullptr};
    ~FallbackLease() {
      if (owner)
        slots->EndStandalone(owner);
    }
  } fallback{slots_};
  if (backend_ready &&
      (inference.n_past < 0 || inference.sequence_id < 0 ||
       (speculative_decoder_ && speculative_decoder_->Enabled()))) {
    if (prefix_cache_)
      prefix_cache_->EvictSequence(backend.get(), 0);
    if (slots_ && inference.sequence_id != 0 &&
        dynamic_cast<LlamaCppBackend *>(backend.get())) {
      if (!slots_->TryBeginStandalone(backend.get())) {
        inference.phase = RequestPhase::kAborted;
        response.no_backend = true;
        response.sequence_overloaded = true;
        response.completion = "sequence_overloaded";
        return outcome;
      }
      fallback.owner = backend.get();
    }
  }

  // A prefilled row owns its prompt pages until the scheduler retires it.
  // Only full generation without an existing table needs a temporary page.
  struct ScratchPage {
    PagedKVCache *cache;
    int id{-1};
    ~ScratchPage() {
      if (id >= 0)
        cache->ReleasePage(id);
    }
  } scratch{cache_.get()};
  if (cache_ && inference.block_table.empty()) {
    try {
      scratch.id = cache_->ReservePage();
    } catch (const std::exception &ex) {
      log::Error("batch_executor",
                 std::string("KV cache reserve failed: ") + ex.what());
    }
  }

  // Decode phase: token generation (speculative or direct).
  inference.phase = RequestPhase::kDecode;
  ExecutionTimer decode_timer;
  int generated_tokens = -1;

  SamplerScope sampler_scope(inference, backend);

  if (speculative_decoder_ && speculative_decoder_->Enabled() &&
      !inference.response_format.has_format &&
      (!inference.cancellation_flag || !inference.cancellation_flag->load())) {
    auto draft =
        speculative_decoder_->Draft(inference.prompt_tokens, decode_limit);
    auto validated = speculative_decoder_->Validate(
        inference.prompt_tokens, draft, decode_limit, backend);
    response.speculative.total_chunks =
        static_cast<int>(validated.metrics.total_chunks);
    response.speculative.accepted_chunks =
        static_cast<int>(validated.metrics.accepted_chunks);
    response.speculative.reused_tokens =
        static_cast<int>(validated.metrics.reused_tokens);
    response.completion = tokenizer_->Decode(validated.completion_tokens);
    inference.output_tokens = validated.completion_tokens;
  }

  if (response.completion.empty() &&
      (!inference.cancellation_flag || !inference.cancellation_flag->load())) {
    if (backend && backend->IsReady()) {
      std::function<bool(const std::string &, const TokenLogprob *)> chunk_cb;
      if (inference.on_token) {
        auto on_token = inference.on_token;
        auto cancel_flag = inference.cancellation_flag;
        auto *metrics_ptr = &metrics_;
        auto *req_ptr = &inference;
        chunk_cb = [on_token, cancel_flag, metrics_ptr, req_ptr](
                       const std::string &token_chunk, const TokenLogprob *lp) {
          // Stamp the true first-token time on the first emitted chunk. The
          // legacy Generate() path emits every chunk before returning, so a
          // return-time stamp would report TTFT ≈ total duration.
          MarkFirstTokenIfUnset(*req_ptr);
          metrics_ptr->RecordStreamTokens(1);
          on_token(token_chunk, lp);
          if (cancel_flag && cancel_flag->load()) {
            return false;
          }
          return true;
        };
      }
      std::function<bool()> should_stop;
      if (inference.cancellation_flag) {
        auto flag = inference.cancellation_flag;
        should_stop = [flag]() { return flag->load(); };
      }
      std::string text;
      const int logprob_top_n = inference.logprob_top_n;
      // Use collect_logprobs (not logprob_top_n > 0) so that logprobs=true
      // with top_logprobs=0 still records the selected token's log-probability
      // without the O(V log V) partial-sort for alternatives.
      std::vector<TokenLogprob> *lp_out =
          inference.collect_logprobs ? &response.logprobs : nullptr;
      if (inference.n_past >= 0 && inference.sequence_id >= 0) {
        // Phased path: prompt was already prefilled by the scheduler; run
        // decode only.  Pass first_token so Decode() starts from the
        // pre-sampled token rather than re-sampling from a potentially stale
        // logit buffer.
        text = backend->Decode(inference.n_past, inference.sequence_id,
                               decode_limit, chunk_cb, should_stop,
                               logprob_top_n, lp_out, inference.first_token,
                               inference.stop, &generated_tokens);
      } else if (vision) {
        inference.cache_execution_path = "full_generate_images";
        metrics_.RecordCacheExecutionPath(inference.cache_execution_path);
        inference.cache_reused_tokens = 0;
        inference.cache_prefill_complete = false;
        text = vision->GenerateWithImages(inference.prompt, inference.images,
                                          decode_limit, chunk_cb, should_stop,
                                          inference.stop);
      } else {
        inference.cache_execution_path = "full_generate";
        inference.cache_reused_tokens = 0;
        inference.cache_prefill_complete = false;
        text = backend->Generate(inference.prompt, decode_limit, chunk_cb,
                                 should_stop, logprob_top_n, lp_out,
                                 inference.stop, &generated_tokens);
      }
      // Record GGML-native perf counters (P1b).
      {
        auto perf = backend->TakePerf();
        if (perf.generated_tokens > 0) {
          metrics_.RecordLlamaPerf(perf.prefill_ms, perf.decode_ms,
                                   perf.prompt_tokens, perf.generated_tokens);
        }
      }
      if (text.empty()) {
        backend_empty_generation = true;
        response.completion = std::string(kBackendEmptyResponseText);
        response.completion_tokens = 0;
        inference.output_tokens.clear();
        metrics_.RecordEmptyGeneration();
      } else {
        response.completion = text;
      }
    } else {
      response.no_backend = true;
      // INFERFLUX_STUB_COMPLETION overrides the canned text so model-free CI
      // can exercise payload shapes end-to-end (e.g. a <think> block for
      // reasoning separation). Tool-stub detection in the HTTP layer keys on
      // the canned text and intentionally does not fire for custom stubs.
      if (const char *stub = std::getenv("INFERFLUX_STUB_COMPLETION")) {
        response.completion = stub;
      } else {
        response.completion =
            "No model backend is loaded. Set INFERFLUX_MODEL_PATH or configure "
            "model.path in server.yaml.";
      }
    }
  }

  outcome.decode_ms = decode_timer.ElapsedMs();

  if (backend_ready && !backend_empty_generation) {
    // A decoded string can re-encode to fewer or more token IDs. Use the
    // request-local generation count for both usage and scheduler budgets.
    response.completion_tokens = generated_tokens >= 0
                                     ? generated_tokens
                                     : backend->TokenCount(response.completion);
  } else {
    if (IsBackendEmptyResponse(response.completion)) {
      response.completion_tokens = 0;
      inference.output_tokens.clear();
    } else {
      auto completion_tokens = tokenizer_->Encode(response.completion);
      response.completion_tokens = static_cast<int>(completion_tokens.size());
      inference.output_tokens = std::move(completion_tokens);
    }
  }
  // Advance n_past so the next fairness slice continues from the right KV
  // position.
  if (inference.n_past >= 0 && response.completion_tokens > 0) {
    inference.n_past += response.completion_tokens;
  }
  bool first_slice = (inference.fairness.total_completion_tokens == 0);
  int fairness_delta = response.completion_tokens;
  if (first_slice) {
    int prompt_component = response.prompt_tokens;
    if (prompt_component <= 0 &&
        inference.fairness.reported_prompt_tokens >= 0) {
      prompt_component = inference.fairness.reported_prompt_tokens;
    }
    fairness_delta += prompt_component;
  }
  if (fairness_delta > 0) {
    metrics_.RecordFairnessTokens(inference.fairness.priority_level,
                                  fairness_delta);
  }
  inference.fairness.service_tokens += response.completion_tokens;
  inference.fairness.total_completion_tokens += response.completion_tokens;
  response.finish_reason_length =
      !response.no_backend && inference.ReachedTokenLimit();
  bool fairness_active = slice_limit > 0 && slice_resumable;
  bool exhausted_slice =
      fairness_active && response.completion_tokens >= decode_limit;
  const int remaining_after_slice =
      (inference.fairness.remaining_decode_tokens >= 0)
          ? std::max(0, inference.fairness.remaining_decode_tokens -
                            response.completion_tokens)
          : -1;
  if (fairness_active && exhausted_slice && remaining_after_slice > 0) {
    inference.fairness.yielded = true;
    metrics_.RecordFairnessYield(inference.fairness.priority_level,
                                 response.completion_tokens,
                                 remaining_after_slice);
    inference.phase = RequestPhase::kPending;
  } else {
    inference.phase = RequestPhase::kFinished;
  }

  bool needs_json_validation =
      inference.json_mode ||
      inference.response_format.constraint.require_json_object;
  if (needs_json_validation) {
    try {
      auto parsed = json::parse(response.completion);
      if (inference.response_format.constraint.require_json_object &&
          !parsed.is_object()) {
        throw std::runtime_error("model output was not a JSON object");
      }
      response.completion = parsed.dump();
    } catch (const std::exception &) {
      if (inference.response_format.constraint.require_json_object &&
          !response.no_backend) {
        response.no_backend = true;
        response.completion =
            "Model output violated response_format constraints";
        response.completion_tokens = 0;
        inference.output_tokens.clear();
        inference.phase = RequestPhase::kFinished;
        inference.fairness.yielded = false;
        MarkFirstTokenIfUnset(inference);
        return outcome;
      }
      response.completion = json({{"output", response.completion}}).dump();
    }
    auto retokens = tokenizer_->Encode(response.completion);
    if (generated_tokens < 0)
      response.completion_tokens = static_cast<int>(retokens.size());
    inference.output_tokens = std::move(retokens);
  }

  // Accumulate after json_mode so ProcessBatch sees the final post-processed
  // text.
  if (!response.completion.empty() &&
      !IsNonAccumulatingCompletion(response.completion)) {
    inference.accumulated_output.append(response.completion);
    if (inference.fairness.remaining_decode_tokens >= 0) {
      inference.fairness.remaining_decode_tokens = remaining_after_slice;
    }
  }

  if (inference.output_tokens.empty() &&
      !IsNonAccumulatingCompletion(response.completion)) {
    inference.output_tokens = tokenizer_->Encode(response.completion);
  }

  MarkFirstTokenIfUnset(inference);

  // KV memory release and slot bookkeeping (FreeSequence + FreeSeqSlot) are
  // intentionally handled by the scheduler (ProcessBatch / DecodeWorkerLoop)
  // so they always happen together.  The executor only manages the compute
  // path; leaving sequence_id set here allows the scheduler to act on it.

  return outcome;
}

std::vector<BatchExecutor::ExecutionOutcome>
BatchExecutor::ExecuteBatchDecodePhased(
    std::vector<InferenceRequest *> &eligible,
    std::shared_ptr<LlamaCppBackend> backend) {
  std::size_t n = eligible.size();
  std::vector<ExecutionOutcome> outcomes(n);

  // Per-request runtime state for the decode loop.
  struct ReqState {
    bool active{true};
    int tokens_generated{0};
    int non_emitting_steps{0};
    int max_non_emitting_steps{32};
    int decode_limit{0};
    int current_token{-1}; // token to feed in the next BatchDecodeStep
    bool slice_active{false};
  };
  std::vector<ReqState> states(n);

  ExecutionTimer decode_timer;
  std::size_t decode_step_loops = 0;

  for (std::size_t i = 0; i < n; ++i) {
    auto *req = eligible[i];
    auto &out = outcomes[i].result;
    const FairnessSlicePlan plan =
        PlanFairnessSlice(req, &out, tuning_.decode_burst_tokens);
    states[i].decode_limit = plan.decode_limit;
    states[i].max_non_emitting_steps = plan.max_non_emitting_steps;
    states[i].slice_active = plan.slice_active;

    // Emit the first token (pre-sampled by Prefill while its logits were
    // fresh).
    if (req->first_token >= 0) {
      states[i].current_token = req->first_token;
      std::string piece = req->first_piece;
      if (IsVisibleGeneratedPiece(piece)) {
        states[i].tokens_generated = 1;
        const bool stop_hit =
            AppendGeneratedPiece(req, piece, &out.completion, &metrics_);

        if (stop_hit ||
            (req->cancellation_flag && req->cancellation_flag->load())) {
          states[i].active = false;
        }
      } else {
        states[i].non_emitting_steps++;
      }
    } else {
      // EOS at prefill time — nothing to generate.
      states[i].active = false;
      out.completion = std::string(kBackendEmptyResponseText);
      metrics_.RecordEmptyGeneration();
    }
  }

  // Multi-sequence decode loop: one llama_decode() per token step.
  while (true) {
    std::vector<LlamaCppBackend::BatchDecodeInput> batch_inputs;
    std::vector<std::size_t> active_idx;

    for (std::size_t i = 0; i < n; ++i) {
      if (!states[i].active)
        continue;
      auto *req = eligible[i];
      if (req->cancellation_flag && req->cancellation_flag->load()) {
        states[i].active = false;
        continue;
      }
      if (states[i].tokens_generated >= states[i].decode_limit) {
        states[i].active = false;
        continue;
      }
      batch_inputs.push_back(
          {req->sequence_id, req->n_past, states[i].current_token});
      active_idx.push_back(i);
    }

    if (active_idx.empty())
      break;
    ++decode_step_loops;

    auto step = backend->BatchDecodeStep(batch_inputs);
    if (step.empty())
      break; // llama_decode failed

    for (std::size_t j = 0; j < active_idx.size(); ++j) {
      std::size_t i = active_idx[j];
      auto *req = eligible[i];
      req->n_past =
          batch_inputs[j].n_past; // updated in-place by BatchDecodeStep

      const auto &sr = step[j];
      if (sr.token < 0) {
        states[i].active = false; // EOS
        continue;
      }
      states[i].current_token = sr.token;
      if (IsVisibleGeneratedPiece(sr.piece)) {
        states[i].tokens_generated++;
        const bool stop_hit = AppendGeneratedPiece(
            req, sr.piece, &outcomes[i].result.completion, &metrics_);
        if (stop_hit ||
            (req->cancellation_flag && req->cancellation_flag->load())) {
          states[i].active = false;
        }
      } else if (++states[i].non_emitting_steps >=
                 states[i].max_non_emitting_steps) {
        states[i].active = false;
        log::Warn("batch_executor",
                  "phased decode stopped after too many non-emitting tokens");
      }
    }
  }

  double decode_ms = decode_timer.ElapsedMs();

  // Finalise per-request results.
  for (std::size_t i = 0; i < n; ++i) {
    auto *req = eligible[i];
    auto &out = outcomes[i].result;
    int gen = states[i].tokens_generated;
    out.completion_tokens = gen;
    outcomes[i].decode_ms = decode_ms / static_cast<double>(n);

    // Fairness token accounting.
    FinalizeFairnessSlice(req, &out, gen, states[i].slice_active,
                          states[i].decode_limit, states[i].current_token,
                          &metrics_);

    MarkFirstTokenIfUnset(*req);
    // sequence_id left intact — scheduler handles FreeSequence + FreeSeqSlot.
  }

  metrics_.RecordDecodeDuration(decode_ms);
  metrics_.RecordDecodeStepLoops("decode_phased", decode_step_loops);
  return outcomes;
}

double BatchExecutor::ExecuteUnifiedBatchPhased(
    std::vector<InferenceRequest *> &eligible,
    std::shared_ptr<LlamaCppBackend> backend, const ResultSink &deliver,
    const RefillPolicy *refill) {
  const std::size_t initial = eligible.size();
  const std::size_t n = refill ? std::max(initial, refill->width) : initial;
  eligible.resize(n, nullptr);
  std::vector<InferenceResult> results(n);

  struct ReqState {
    bool active{true};
    bool delivered{true};
    int steps{0};
    int tokens_generated{0};
    int non_emitting_steps{0};
    int max_non_emitting_steps{32};
    int decode_limit{0};
    int current_token{-1};
    bool slice_active{false};
    bool in_prefill{false};
  };
  std::vector<ReqState> states(n);

  ExecutionTimer exec_timer;
  std::size_t decode_step_loops = 0;
  std::size_t mixed_refill_steps = 0;

  auto initialize = [&](std::size_t i) {
    states[i] = {};
    states[i].delivered = false;
    results[i] = {};
    auto *req = eligible[i];
    auto &out = results[i];
    const FairnessSlicePlan plan =
        PlanFairnessSlice(req, &out, tuning_.decode_burst_tokens);
    states[i].decode_limit = plan.decode_limit;
    states[i].max_non_emitting_steps = plan.max_non_emitting_steps;
    states[i].slice_active = plan.slice_active;

    // If n_past is 0 and bpe_prompt_tokens is not empty, this is a fresh
    // prefill. (Note: In the current scheduler, Prefill() is called BEFORE
    // ExecuteBatch, so req->n_past > 0 and req->first_token is already set. We
    // handle both cases for future flexibility where Prefill might be
    // interleaved).
    if (req->n_past >= 0 && req->first_token >= 0) {
      states[i].current_token = req->first_token;

      const TokenLogprob *seed_lp = nullptr;
      if (req->collect_logprobs && req->has_first_logprob) {
        req->accumulated_logprobs.push_back(req->first_logprob);
        seed_lp = &req->accumulated_logprobs.back();
        req->has_first_logprob = false;
      }

      std::string piece = req->first_piece;
      bool stop_hit = false;
      if (IsVisibleGeneratedPiece(piece)) {
        states[i].tokens_generated = 1;
        stop_hit = AppendGeneratedPiece(req, piece, &out.completion, &metrics_,
                                        seed_lp);

        if (stop_hit ||
            (req->cancellation_flag && req->cancellation_flag->load())) {
          states[i].active = false;
        }
      } else {
        states[i].non_emitting_steps++;
      }
      LogUnifiedAssemblyState("seeded_decode", *req, piece, out.completion,
                              req->first_token, states[i].tokens_generated,
                              req->n_past, stop_hit, states[i].active);
    } else if (req->n_past == 0 && !req->bpe_prompt_tokens.empty()) {
      states[i].in_prefill = true;
    } else if (req->n_past > 0 && !req->bpe_prompt_tokens.empty() &&
               req->prefill_offset > 0 &&
               req->prefill_offset <
                   static_cast<int>(req->bpe_prompt_tokens.size())) {
      // Deferred scheduler prefill path: prefill_offset may already skip a
      // copied KV prefix. Continue unified prefill from that offset.
      req->n_past = req->prefill_offset;
      states[i].in_prefill = true;
    } else {
      states[i].active = false;
      out.completion = "[batch state error]";
    }
  };
  for (std::size_t i = 0; i < initial; ++i)
    initialize(i);

  // The scheduler may return the sequence to the cache or release it in
  // deliver(). Never access a delivered row again, even on the error path.
  auto finish = [&](std::size_t i) {
    states[i].active = false;
    states[i].delivered = true;
    auto *req = eligible[i];
    auto &out = results[i];
    int gen = states[i].tokens_generated;
    if (gen == 0 && out.completion.empty()) {
      out.completion = std::string(kBackendEmptyResponseText);
      metrics_.RecordEmptyGeneration();
    }
    out.completion_tokens = gen;

    FinalizeFairnessSlice(req, &out, gen, states[i].slice_active,
                          states[i].decode_limit, states[i].current_token,
                          &metrics_);
    LogUnifiedAssemblyState("finalize", *req, std::string_view{},
                            out.completion, -1, gen, req->n_past, false,
                            states[i].active);
    MarkFirstTokenIfUnset(*req);
    eligible[i] = nullptr;
    deliver(i, std::move(out));
  };

  double admission_ms = 0;
  double backend_ms = 0;
  int decode_steps_since_refill = 0;

  // Pre-allocate batch input vectors outside the decode loop to avoid
  // per-token heap allocations (~1ms savings per token on tight loops).
  std::vector<LlamaCppBackend::UnifiedBatchInput> batch_inputs;
  std::vector<std::size_t> active_idx;
  std::vector<LlamaCppBackend::UnifiedBatchOutput> step;
  std::vector<LlamaCppBackend::UnifiedBatchInput> decode_inputs;
  std::vector<LlamaCppBackend::UnifiedBatchInput> prefill_inputs;
  std::vector<std::size_t> decode_positions;
  std::vector<std::size_t> prefill_positions;
  batch_inputs.reserve(n);
  active_idx.reserve(n);

  while (true) {
    batch_inputs.clear();
    active_idx.clear();

    int active_prefill_reqs = 0;
    int active_decode_reqs = 0;
    for (std::size_t i = 0; i < n; ++i) {
      if (states[i].delivered)
        continue;
      auto *req = eligible[i];
      // A rolling group can live longer than any single generation.
      if (++states[i].steps > 10000) {
        log::Error("batch_executor", "Unified row exceeded 10000 iterations");
        states[i].active = false;
      }
      if (!states[i].active ||
          (!states[i].in_prefill &&
           states[i].tokens_generated >= states[i].decode_limit) ||
          (req->cancellation_flag && req->cancellation_flag->load())) {
        finish(i);
        continue;
      }
      if (states[i].in_prefill) {
        active_prefill_reqs++;
      } else {
        active_decode_reqs++;
      }
    }

    // Refill only between backend calls, after completed leases have been
    // released. Let an empty group return to normal queue accumulation.
    if (refill && active_decode_reqs > 0 && active_prefill_reqs == 0 &&
        static_cast<std::size_t>(active_decode_reqs) < n &&
        decode_steps_since_refill >= refill->min_decode_steps) {
      ExecutionTimer admission;
      // A missed queue lock or an empty queue leaves the next step eligible.
      if (refill->admit(eligible))
        decode_steps_since_refill = 0;
      admission_ms += admission.ElapsedMs();
      for (std::size_t i = 0; i < n; ++i) {
        if (!states[i].delivered || !eligible[i])
          continue;
        initialize(i);
        if (!states[i].active ||
            states[i].tokens_generated >= states[i].decode_limit) {
          finish(i);
        } else if (states[i].in_prefill) {
          ++active_prefill_reqs;
        } else {
          ++active_decode_reqs;
        }
      }
    }

    const int backend_step_token_cap =
        std::max(1, backend->UnifiedBatchTokenCapacity());
    const int prefill_chunk_cap =
        ComputePrefillChunkCap(backend_step_token_cap, active_decode_reqs,
                               active_prefill_reqs, tuning_);

    for (std::size_t i = 0; i < n; ++i) {
      if (states[i].delivered || !states[i].active)
        continue;
      auto *req = eligible[i];
      if (req->cancellation_flag && req->cancellation_flag->load()) {
        states[i].active = false;
        continue;
      }

      if (states[i].in_prefill) {
        // Slice the next chunk of the prompt (§P1d).
        int remaining = static_cast<int>(req->bpe_prompt_tokens.size()) -
                        req->prefill_offset;
        int chunk_size = std::min(remaining, prefill_chunk_cap);
        if (remaining > chunk_size) {
          metrics_.RecordPrefillChunkTruncation(
              "unified_phased",
              static_cast<std::size_t>(remaining - chunk_size));
        }
        if (chunk_size <= 0) {
          states[i].in_prefill = false; // Safety
          continue;
        }
        bool is_last_chunk = (req->prefill_offset + chunk_size >=
                              static_cast<int>(req->bpe_prompt_tokens.size()));

        std::vector<int> chunk(
            req->bpe_prompt_tokens.begin() + req->prefill_offset,
            req->bpe_prompt_tokens.begin() + req->prefill_offset + chunk_size);

        // Only request logits on the final chunk of the prefill.
        batch_inputs.push_back(MakeUnifiedBatchInput(
            *req, req->prefill_offset, std::move(chunk), is_last_chunk));
        active_idx.push_back(i);
      } else if (states[i].tokens_generated < states[i].decode_limit) {
        batch_inputs.push_back(MakeUnifiedBatchInput(
            *req, req->n_past, {states[i].current_token}, true));
        active_idx.push_back(i);
      } else {
        states[i].active = false;
      }
    }

    if (active_idx.empty())
      break;
    const bool mixed =
        refill && !backend->SupportsAsyncUnifiedBatch() &&
        std::any_of(active_idx.begin(), active_idx.end(),
                    [&](auto i) { return states[i].in_prefill; }) &&
        std::any_of(active_idx.begin(), active_idx.end(),
                    [&](auto i) { return !states[i].in_prefill; });
    if (mixed)
      ++mixed_refill_steps;
    else
      ++decode_step_loops;

    step.clear();
    ExecutionTimer backend_timer;
    bool step_ok = true;
    if (backend->SupportsAsyncUnifiedBatch()) {
      step_ok = RunAsyncUnifiedLanes(
          backend.get(), batch_inputs,
          [&states, &active_idx](std::size_t j) {
            return states[active_idx[j]].in_prefill;
          },
          &decode_inputs, &prefill_inputs, &decode_positions,
          &prefill_positions, &step);
    } else {
      step = backend->ExecuteUnifiedBatch(batch_inputs);
      step_ok = !step.empty();
    }

    backend_ms += backend_timer.ElapsedMs();
    if (!step_ok || step.size() != active_idx.size()) {
      // Do not index a partial batch of responses.
      for (auto idx : active_idx)
        states[idx].active = false;
      break;
    }
    // A mixed call counts once if it advanced a decode. Prefill-only calls
    // earn no credit, and unused opportunities never accumulate into a burst.
    if (refill && active_decode_reqs > 0 &&
        decode_steps_since_refill < refill->min_decode_steps)
      ++decode_steps_since_refill;

    for (std::size_t j = 0; j < active_idx.size(); ++j) {
      std::size_t i = active_idx[j];
      auto *req = eligible[i];
      const auto &res = step[j];

      if (states[i].in_prefill) {
        int chunk_processed = static_cast<int>(batch_inputs[j].tokens.size());
        // A failed INTERMEDIATE no-logits chunk leaves a KV hole — advancing
        // would decode over missing context with no error signal. Deactivate
        // instead (the final-chunk branch below handles the last chunk).
        if (!res.ok && req->prefill_offset + chunk_processed <
                           static_cast<int>(req->bpe_prompt_tokens.size())) {
          states[i].active = false;
          states[i].in_prefill = false;
          continue;
        }
        req->prefill_offset += chunk_processed;
        req->n_past = req->prefill_offset;

        if (req->prefill_offset >=
            static_cast<int>(req->bpe_prompt_tokens.size())) {
          states[i].in_prefill = false;
          if (res.ok) {
            req->cache_reused_tokens = req->cache_reuse_pending_tokens;
            req->cache_prefill_complete = true;
          }
          // After final chunk, the 'res' contains the first generated token.
          if (!res.ok || res.token < 0) {
            states[i].active = false;
            continue;
          }
          states[i].current_token = res.token;
          if (req->collect_logprobs && res.has_step_logprob) {
            req->accumulated_logprobs.push_back(res.step_logprob);
          }
          std::string piece = res.piece;
          bool stop_hit = false;
          if (IsVisibleGeneratedPiece(piece)) {
            states[i].tokens_generated++;
            stop_hit = AppendGeneratedPiece(
                req, piece, &results[i].completion, &metrics_,
                res.has_step_logprob ? &res.step_logprob : nullptr);

            if (stop_hit) {
              states[i].active = false;
            }
          } else if (++states[i].non_emitting_steps >=
                     states[i].max_non_emitting_steps) {
            states[i].active = false;
            log::Warn(
                "batch_executor",
                "unified prefill stopped after too many non-emitting tokens");
          }
          LogUnifiedAssemblyState("prefill_emit", *req, piece,
                                  results[i].completion, res.token,
                                  states[i].tokens_generated, req->n_past,
                                  stop_hit, states[i].active);
        }
      } else {
        // Decode step processing.
        req->n_past += 1;
        if (!res.ok || res.token < 0) {
          states[i].active = false;
          continue;
        }

        states[i].current_token = res.token;
        if (req->collect_logprobs && res.has_step_logprob) {
          req->accumulated_logprobs.push_back(res.step_logprob);
        }
        std::string piece = res.piece;
        bool stop_hit = false;
        if (IsVisibleGeneratedPiece(piece)) {
          states[i].tokens_generated++;
          stop_hit = AppendGeneratedPiece(
              req, piece, &results[i].completion, &metrics_,
              res.has_step_logprob ? &res.step_logprob : nullptr);
          if (req->cancellation_flag && req->cancellation_flag->load()) {
            states[i].active = false;
          }

          if (stop_hit) {
            states[i].active = false;
          }
        } else if (++states[i].non_emitting_steps >=
                   states[i].max_non_emitting_steps) {
          states[i].active = false;
          log::Warn(
              "batch_executor",
              "unified decode stopped after too many non-emitting tokens");
        }
        LogUnifiedAssemblyState("decode_emit", *req, piece,
                                results[i].completion, res.token,
                                states[i].tokens_generated, req->n_past,
                                stop_hit, states[i].active);
      }
    }
  }

  // Also drain rows stopped by the loop guard or a failed backend step.
  for (std::size_t i = 0; i < n; ++i) {
    if (!states[i].delivered)
      finish(i);
  }
  metrics_.RecordDecodeStepLoops("unified_phased", decode_step_loops);
  metrics_.RecordDecodeStepLoops("mixed_refill", mixed_refill_steps);
  const double decode_ms = exec_timer.ElapsedMs() - admission_ms;
  metrics_.RecordPhasedTime(backend_ms, admission_ms,
                            std::max(0.0, decode_ms - backend_ms));
  return decode_ms;
}

std::shared_ptr<BackendInterface>
BatchExecutor::ResolveBackend(const std::string &requested_model,
                              std::string *resolved_id) {
  if (!router_) {
    return nullptr;
  }
  auto *info = router_->Resolve(requested_model);
  if (!info) {
    return nullptr;
  }
  if (resolved_id) {
    *resolved_id = info->id;
  }
  return router_->GetBackend(info->id);
}

void BatchExecutor::ExecuteUnifiedBatchStep(
    RequestBatch &batch, std::shared_ptr<LlamaCppBackend> backend) {
  if (!backend || batch.empty())
    return;

  int active_prefill_reqs = 0;
  int active_decode_reqs = 0;
  for (auto *req : batch.requests) {
    if (!req->execution.active || req->phase == RequestPhase::kFinished ||
        req->phase == RequestPhase::kAborted) {
      continue;
    }
    if (req->cancellation_flag && req->cancellation_flag->load()) {
      continue;
    }
    if (req->execution.in_prefill) {
      active_prefill_reqs++;
    } else if (req->execution.tokens_generated < req->execution.decode_limit) {
      active_decode_reqs++;
    }
  }
  const int backend_step_token_cap =
      std::max(1, backend->UnifiedBatchTokenCapacity());
  const int prefill_chunk_cap = ComputePrefillChunkCap(
      backend_step_token_cap, active_decode_reqs, active_prefill_reqs, tuning_);

  std::vector<LlamaCppBackend::UnifiedBatchInput> batch_inputs;
  std::vector<InferenceRequest *> active_reqs;

  for (auto *req : batch.requests) {
    if (!req->execution.active || req->phase == RequestPhase::kFinished ||
        req->phase == RequestPhase::kAborted) {
      continue;
    }

    if (req->cancellation_flag && req->cancellation_flag->load()) {
      req->execution.active = false;
      req->phase = RequestPhase::kAborted;
      continue;
    }

    if (req->execution.in_prefill) {
      int remaining =
          static_cast<int>(req->bpe_prompt_tokens.size()) - req->prefill_offset;
      int chunk_size = std::min(remaining, prefill_chunk_cap);
      if (remaining > chunk_size) {
        metrics_.RecordPrefillChunkTruncation(
            "unified_step", static_cast<std::size_t>(remaining - chunk_size));
      }
      if (chunk_size <= 0) {
        req->execution.in_prefill = false;
        continue;
      }
      bool is_last_chunk = (req->prefill_offset + chunk_size >=
                            static_cast<int>(req->bpe_prompt_tokens.size()));
      std::vector<int> chunk(
          req->bpe_prompt_tokens.begin() + req->prefill_offset,
          req->bpe_prompt_tokens.begin() + req->prefill_offset + chunk_size);
      batch_inputs.push_back(MakeUnifiedBatchInput(
          *req, req->prefill_offset, std::move(chunk), is_last_chunk));
      active_reqs.push_back(req);
    } else if (req->execution.tokens_generated < req->execution.decode_limit) {
      batch_inputs.push_back(MakeUnifiedBatchInput(
          *req, req->n_past, {req->execution.current_token}, true));
      active_reqs.push_back(req);
    } else {
      req->execution.active = false;
      req->phase = RequestPhase::kFinished;
    }
  }

  if (active_reqs.empty()) {
    return;
  }
  metrics_.RecordDecodeStepLoops("unified_step", 1);
  const bool native_step_backend = backend->Name() == "inferflux_cuda";

  if (active_prefill_reqs == 0 && active_decode_reqs == 1) {
    InferenceRequest *burst_req = nullptr;
    for (auto *req : active_reqs) {
      if (!req->execution.in_prefill && !req->collect_logprobs &&
          req->execution.tokens_generated < req->execution.decode_limit) {
        // logprob-carrying requests skip the single-request greedy burst
        // (ADR-0007 Stage 1): it produces no per-token logprobs.
        burst_req = req;
        break;
      }
    }
    if (burst_req) {
      std::vector<LlamaCppBackend::BurstDecodeOutput> burst_outputs;
      std::string burst_reason;
      const int remaining_tokens =
          std::max(1, burst_req->execution.decode_limit -
                          burst_req->execution.tokens_generated);
      if (backend->TryGreedyBurstDecodeTokens(
              burst_req->sequence_id, burst_req->n_past,
              burst_req->execution.current_token, burst_req->sampling,
              remaining_tokens, &burst_outputs, &burst_reason)) {
        metrics_.RecordDecodeWorkerExecutionPath(
            "direct_stepwise_native_burst");
        for (const auto &burst_out : burst_outputs) {
          burst_req->n_past += 1;
          burst_req->execution.current_token = burst_out.token;

          if (burst_out.terminal || burst_out.token < 0) {
            burst_req->execution.active = false;
            break;
          }

          bool stop_hit = false;
          if (IsVisibleGeneratedPiece(burst_out.piece)) {
            burst_req->execution.tokens_generated++;
            stop_hit = AppendGeneratedPiece(
                burst_req, burst_out.piece,
                &burst_req->execution.result.completion, &metrics_);
            if (burst_req->cancellation_flag &&
                burst_req->cancellation_flag->load()) {
              burst_req->execution.active = false;
            }
          } else if (++burst_req->execution.non_emitting_steps >=
                     burst_req->execution.max_non_emitting_steps) {
            burst_req->execution.active = false;
            log::Warn(
                "batch_executor",
                "unified burst stopped after too many non-emitting tokens");
          }
          if (stop_hit) {
            burst_req->execution.active = false;
          }
          if (burst_req->execution.tokens_generated >=
              burst_req->execution.decode_limit) {
            burst_req->execution.active = false;
          }
          if (!burst_req->execution.active) {
            break;
          }
        }
        return;
      }
      (void)burst_reason;
    }
  }

  if (native_step_backend) {
    for (auto *req : batch.requests) {
      if (!req || !req->execution.active || req->execution.in_prefill ||
          req->phase == RequestPhase::kFinished ||
          req->phase == RequestPhase::kAborted) {
        continue;
      }
      if (req->cancellation_flag && req->cancellation_flag->load()) {
        continue;
      }
      if (req->execution.tokens_generated < req->execution.decode_limit) {
        metrics_.RecordInferfluxCudaBurstDecodeIneligible("decode",
                                                          "scheduler_stepwise");
      }
    }
  }

  std::vector<LlamaCppBackend::UnifiedBatchOutput> step_outputs;
  if (backend->SupportsAsyncUnifiedBatch()) {
    std::vector<LlamaCppBackend::UnifiedBatchInput> decode_inputs;
    std::vector<LlamaCppBackend::UnifiedBatchInput> prefill_inputs;
    std::vector<std::size_t> decode_positions;
    std::vector<std::size_t> prefill_positions;
    if (!RunAsyncUnifiedLanes(
            backend.get(), batch_inputs,
            [&active_reqs](std::size_t j) {
              return active_reqs[j]->execution.in_prefill;
            },
            &decode_inputs, &prefill_inputs, &decode_positions,
            &prefill_positions, &step_outputs)) {
      step_outputs.clear();
    }
  } else if (backend->SupportsUnifiedBatchBurst() &&
             BurstStepEligible(active_reqs, batch_inputs)) {
    // Burst-pipelined decode: the backend runs several tokens per call and
    // streams them through the sink below (emission logic mirrors the
    // per-step loop). On burst failure fall through to the normal path.
    UnifiedBurstOptions burst_options;
    const BurstTokenSink sink = [&](const BurstTokenEvent &ev) -> bool {
      if (ev.input_idx >= active_reqs.size()) {
        return false;
      }
      auto *req = active_reqs[ev.input_idx];
      req->n_past += 1;
      req->execution.current_token = ev.token_id;
      const std::string piece(ev.piece);
      bool stop_hit = false;
      if (IsVisibleGeneratedPiece(piece)) {
        req->execution.tokens_generated++;
        stop_hit = AppendGeneratedPiece(
            req, piece, &req->execution.result.completion, &metrics_);
        if (req->cancellation_flag && req->cancellation_flag->load()) {
          req->execution.active = false;
          return false;
        }
      } else if (++req->execution.non_emitting_steps >=
                 req->execution.max_non_emitting_steps) {
        req->execution.active = false;
        log::Warn("batch_executor",
                  "unified batch burst stopped after too many non-emitting "
                  "tokens");
        return false;
      }
      if (stop_hit) {
        req->execution.active = false;
        return false;
      }
      if (req->execution.tokens_generated >= req->execution.decode_limit) {
        req->execution.active = false;
        return false;
      }
      LogUnifiedAssemblyState("burst_decode_emit", *req, piece,
                              req->execution.result.completion, ev.token_id,
                              req->execution.tokens_generated, req->n_past,
                              stop_hit, req->execution.active);
      return true;
    };
    const UnifiedBurstResult burst =
        backend->ExecuteUnifiedBatchBurst(batch_inputs, burst_options, sink);
    if (burst.ok) {
      // Post-burst bookkeeping: sequences the executor marked finished
      // (device EOS or sink stop) deactivate here; the sink already did
      // per-token emission, n_past, and execution.current_token.
      for (std::size_t j = 0; j < active_reqs.size(); ++j) {
        if (j < burst.finished.size() && burst.finished[j]) {
          active_reqs[j]->execution.active = false;
        }
      }
      return;
    }
    log::Warn("batch_executor",
              "Unified batch burst failed; falling back to per-step decode");
    step_outputs = backend->ExecuteUnifiedBatch(batch_inputs);
  } else {
    step_outputs = backend->ExecuteUnifiedBatch(batch_inputs);
  }
  if (step_outputs.empty()) {
    for (auto *req : active_reqs)
      req->execution.active = false;
    return;
  }

  for (std::size_t j = 0; j < active_reqs.size(); ++j) {
    auto *req = active_reqs[j];
    const auto &res = step_outputs[j];

    if (req->execution.in_prefill) {
      int chunk_processed = static_cast<int>(batch_inputs[j].tokens.size());
      if (!res.ok && req->prefill_offset + chunk_processed <
                         static_cast<int>(req->bpe_prompt_tokens.size())) {
        // Failed intermediate chunk: deactivate rather than decode over the
        // KV hole (see the phased-executor note above).
        req->execution.active = false;
        req->execution.in_prefill = false;
        continue;
      }
      req->prefill_offset += chunk_processed;
      if (req->prefill_offset >=
          static_cast<int>(req->bpe_prompt_tokens.size())) {
        req->execution.in_prefill = false;
        if (res.ok) {
          req->cache_reused_tokens = req->cache_reuse_pending_tokens;
          req->cache_prefill_complete = true;
        }
        if (!res.ok || res.token < 0) {
          req->execution.active = false;
          continue;
        }
        req->execution.current_token = res.token;
        req->n_past = req->prefill_offset;
        if (res.has_step_logprob && req->collect_logprobs) {
          req->accumulated_logprobs.push_back(res.step_logprob);
        }

        std::string piece = res.piece;
        bool stop_hit = false;
        if (IsVisibleGeneratedPiece(piece)) {
          req->execution.tokens_generated++;
          stop_hit = AppendGeneratedPiece(
              req, piece, &req->execution.result.completion, &metrics_,
              res.has_step_logprob ? &res.step_logprob : nullptr);
          if (stop_hit)
            req->execution.active = false;
        } else if (++req->execution.non_emitting_steps >=
                   req->execution.max_non_emitting_steps) {
          req->execution.active = false;
          log::Warn("batch_executor", "unified prefill step stopped after too "
                                      "many non-emitting tokens");
        }
        if (req->execution.tokens_generated >= req->execution.decode_limit) {
          req->execution.active = false;
        }
        LogUnifiedAssemblyState("step_prefill_emit", *req, piece,
                                req->execution.result.completion, res.token,
                                req->execution.tokens_generated, req->n_past,
                                stop_hit, req->execution.active);
      }
    } else {
      req->n_past += 1;
      if (!res.ok || res.token < 0) {
        req->execution.active = false;
        continue;
      }
      req->execution.current_token = res.token;
      if (res.has_step_logprob && req->collect_logprobs) {
        req->accumulated_logprobs.push_back(res.step_logprob);
      }

      std::string piece = res.piece;
      bool stop_hit = false;
      if (IsVisibleGeneratedPiece(piece)) {
        req->execution.tokens_generated++;
        stop_hit = AppendGeneratedPiece(
            req, piece, &req->execution.result.completion, &metrics_,
            res.has_step_logprob ? &res.step_logprob : nullptr);
        if (req->cancellation_flag && req->cancellation_flag->load()) {
          req->execution.active = false;
        }
      } else if (++req->execution.non_emitting_steps >=
                 req->execution.max_non_emitting_steps) {
        req->execution.active = false;
        log::Warn(
            "batch_executor",
            "unified decode step stopped after too many non-emitting tokens");
      }
      if (stop_hit)
        req->execution.active = false;
      if (req->execution.tokens_generated >= req->execution.decode_limit) {
        req->execution.active = false;
      }
      LogUnifiedAssemblyState("step_decode_emit", *req, piece,
                              req->execution.result.completion, res.token,
                              req->execution.tokens_generated, req->n_past,
                              stop_hit, req->execution.active);
    }
  }
}

} // namespace inferflux
