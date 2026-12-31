#include "runtime/backends/llama/llama_cpp_backend.h"
#include "runtime/execution/batch_executor.h"
#include "scheduler/single_model_router.h"
#include "server/metrics/metrics.h"
#include <algorithm>
#include <catch2/catch_amalgamated.hpp>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

using namespace inferflux;

TEST_CASE("Burst ring consumption respects heterogeneous sequence budgets",
          "[unified_batching]") {
  REQUIRE(BurstSlotWithinBudget(0, 1));
  REQUIRE_FALSE(BurstSlotWithinBudget(1, 1));
  REQUIRE(BurstSlotWithinBudget(2, 3));
  REQUIRE_FALSE(BurstSlotWithinBudget(3, 3));
  REQUIRE_FALSE(BurstSlotWithinBudget(-1, 3));
}

// Mock backend to intercept ExecuteUnifiedBatch calls.
class MockUnifiedBackend : public LlamaCppBackend {
public:
  struct CallInfo {
    std::vector<UnifiedBatchInput> inputs;
  };
  std::vector<CallInfo> calls;
  int token_capacity{512};

  std::vector<UnifiedBatchOutput>
  ExecuteUnifiedBatch(const std::vector<UnifiedBatchInput> &inputs) override {
    calls.push_back({inputs});
    std::vector<UnifiedBatchOutput> outputs;
    for (const auto &in : inputs) {
      UnifiedBatchOutput out;
      out.ok = true;
      if (in.request_logits) {
        out.token = 42; // Always return token 42
        out.piece = "x";
      }
      outputs.push_back(out);
    }
    return outputs;
  }

  bool IsReady() const override { return true; }
  int TokenCount(const std::string &) const override { return 5; }
  int UnifiedBatchTokenCapacity() const override { return token_capacity; }
};

class MockAsyncUnifiedBackend : public LlamaCppBackend {
public:
  enum class EventType {
    kSubmitDecode,
    kSubmitPrefill,
    kSubmitAuto,
    kCollect,
  };

  struct SubmitCall {
    UnifiedBatchLane lane{UnifiedBatchLane::kAuto};
    std::vector<UnifiedBatchInput> inputs;
  };

  bool supports_async{true};
  int token_capacity{512};
  std::vector<SubmitCall> submit_calls;
  std::vector<EventType> events;
  UnifiedBatchHandle next_handle{1};
  std::unordered_map<UnifiedBatchHandle, std::vector<UnifiedBatchOutput>>
      pending_outputs;

  bool SupportsAsyncUnifiedBatch() const override { return supports_async; }
  int UnifiedBatchTokenCapacity() const override { return token_capacity; }

  UnifiedBatchHandle
  SubmitUnifiedBatchAsync(const std::vector<UnifiedBatchInput> &inputs,
                          UnifiedBatchLane lane) override {
    submit_calls.push_back({lane, inputs});
    if (lane == UnifiedBatchLane::kDecode) {
      events.push_back(EventType::kSubmitDecode);
    } else if (lane == UnifiedBatchLane::kPrefill) {
      events.push_back(EventType::kSubmitPrefill);
    } else {
      events.push_back(EventType::kSubmitAuto);
    }
    std::vector<UnifiedBatchOutput> outputs;
    outputs.reserve(inputs.size());
    for (const auto &in : inputs) {
      UnifiedBatchOutput out;
      out.ok = true;
      if (in.request_logits) {
        out.token = 42;
        out.piece = "x";
      }
      outputs.push_back(out);
    }
    const auto handle = next_handle++;
    pending_outputs.emplace(handle, std::move(outputs));
    return handle;
  }

  bool TryCollectUnifiedBatchAsync(
      UnifiedBatchHandle handle,
      std::vector<UnifiedBatchOutput> *outputs) override {
    events.push_back(EventType::kCollect);
    if (!outputs) {
      return false;
    }
    auto it = pending_outputs.find(handle);
    if (it == pending_outputs.end()) {
      return false;
    }
    *outputs = std::move(it->second);
    pending_outputs.erase(it);
    return true;
  }

  std::vector<UnifiedBatchOutput>
  ExecuteUnifiedBatch(const std::vector<UnifiedBatchInput> &inputs) override {
    std::vector<UnifiedBatchOutput> outputs;
    outputs.reserve(inputs.size());
    for (const auto &in : inputs) {
      UnifiedBatchOutput out;
      out.ok = true;
      if (in.request_logits) {
        out.token = 42;
        out.piece = "x";
      }
      outputs.push_back(out);
    }
    return outputs;
  }

  bool IsReady() const override { return true; }
  int TokenCount(const std::string &) const override { return 5; }
};

class MockBurstUnifiedBackend : public LlamaCppBackend {
public:
  int burst_calls{0};
  int unified_calls{0};
  bool burst_enabled{true};
  std::vector<BurstDecodeOutput> burst_outputs;

  std::string Name() const override { return "inferflux_cuda"; }

  bool TryGreedyBurstDecodeTokens(int sequence_id, int n_past_start,
                                  int first_token_id,
                                  const SamplingParams &sampling,
                                  int max_tokens,
                                  std::vector<BurstDecodeOutput> *outputs,
                                  std::string *reason) override {
    (void)sequence_id;
    (void)n_past_start;
    (void)first_token_id;
    (void)sampling;
    (void)max_tokens;
    ++burst_calls;
    if (!burst_enabled) {
      if (outputs) {
        outputs->clear();
      }
      if (reason) {
        *reason = "disabled";
      }
      return false;
    }
    if (outputs) {
      *outputs = burst_outputs;
    }
    if (reason) {
      reason->clear();
    }
    return true;
  }

  std::vector<UnifiedBatchOutput>
  ExecuteUnifiedBatch(const std::vector<UnifiedBatchInput> &inputs) override {
    ++unified_calls;
    std::vector<UnifiedBatchOutput> outputs;
    outputs.reserve(inputs.size());
    for (const auto &in : inputs) {
      UnifiedBatchOutput out;
      out.ok = true;
      if (in.request_logits) {
        out.token = 42;
        out.piece = "x";
      }
      outputs.push_back(out);
    }
    return outputs;
  }

  bool IsReady() const override { return true; }
  int TokenCount(const std::string &text) const override {
    return static_cast<int>(text.size());
  }
};

class EmptyGenerateBackend : public LlamaCppBackend {
public:
  bool IsReady() const override { return true; }

  std::string Generate(
      const std::string &, int,
      const std::function<bool(const std::string &, const TokenLogprob *)> &,
      const std::function<bool()> &, int, std::vector<TokenLogprob> *,
      const std::vector<std::string> &, int * = nullptr) override {
    return {};
  }

  int TokenCount(const std::string &text) const override {
    return static_cast<int>(text.size());
  }
};

class SequencedAsyncUnifiedBackend : public LlamaCppBackend {
public:
  struct SequencePlan {
    std::deque<UnifiedBatchOutput> outputs;
  };

  bool SupportsAsyncUnifiedBatch() const override { return true; }
  bool IsReady() const override { return true; }
  int TokenCount(const std::string &text) const override {
    return static_cast<int>(text.size());
  }

  void SetSequencePlan(int sequence_id,
                       std::initializer_list<UnifiedBatchOutput> outputs) {
    plans_[sequence_id].outputs = std::deque<UnifiedBatchOutput>(outputs);
  }

  void SetSequencePlan(int sequence_id,
                       const std::vector<UnifiedBatchOutput> &outputs) {
    plans_[sequence_id].outputs =
        std::deque<UnifiedBatchOutput>(outputs.begin(), outputs.end());
  }

  UnifiedBatchHandle
  SubmitUnifiedBatchAsync(const std::vector<UnifiedBatchInput> &inputs,
                          UnifiedBatchLane) override {
    std::vector<UnifiedBatchOutput> outputs;
    outputs.reserve(inputs.size());
    for (const auto &input : inputs) {
      auto it = plans_.find(input.sequence_id);
      REQUIRE(it != plans_.end());
      REQUIRE_FALSE(it->second.outputs.empty());
      outputs.push_back(it->second.outputs.front());
      it->second.outputs.pop_front();
    }
    const auto handle = next_handle_++;
    pending_[handle] = std::move(outputs);
    return handle;
  }

  bool TryCollectUnifiedBatchAsync(
      UnifiedBatchHandle handle,
      std::vector<UnifiedBatchOutput> *outputs) override {
    auto it = pending_.find(handle);
    if (it == pending_.end() || !outputs) {
      return false;
    }
    *outputs = std::move(it->second);
    pending_.erase(it);
    return true;
  }

private:
  std::unordered_map<int, SequencePlan> plans_;
  std::unordered_map<UnifiedBatchHandle, std::vector<UnifiedBatchOutput>>
      pending_;
  UnifiedBatchHandle next_handle_{1};
};

int64_t ReadEmptyGenerationsTotal() {
  const std::string output = GlobalMetrics().RenderPrometheus();
  const std::string key = "inferflux_empty_generations_total{backend=\"cpu\"} ";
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

int64_t ReadMetricTotal(const std::string &key) {
  const std::string output = GlobalMetrics().RenderPrometheus();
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

TEST_CASE("BatchExecutor: Unified Batching & Chunked Prefill",
          "[unified_batch]") {
  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      10, 1024, PagedKVCache::EvictionPolicy::kLRU);
  auto prefix_cache = std::make_shared<RadixPrefixCache>(
      cache, [](int, std::shared_ptr<inferflux::BackendInterface>) {},
      RadixPrefixCacheLimits{1024, 12});
  auto router = std::make_shared<SingleModelRouter>();
  auto executor = std::make_unique<BatchExecutor>(&tokenizer, device, cache,
                                                  router, nullptr);

  auto mock_backend = std::make_shared<MockUnifiedBackend>();

  SECTION("Completed rows keep their original indices during delivery") {
    InferenceRequest rows[3];
    RequestBatch batch;
    for (int i = 0; i < 3; ++i) {
      auto &req = rows[i];
      req.phase = RequestPhase::kDecode;
      req.n_past = 10;
      req.sequence_id = i;
      req.first_token = 42;
      req.first_piece = "x";
      req.max_tokens = i == 1 ? 1 : 3;
      req.block_table = {i};
      batch.requests.push_back(&req);
    }
    SECTION("The vector adapter preserves input order") {
      const auto results = executor->ExecuteBatch(
          batch, {mock_backend, mock_backend, mock_backend});
      REQUIRE(results.size() == 3);
      CHECK(results[0].completion == "xxx");
      CHECK(results[1].completion == "x");
      CHECK(results[2].completion == "xxx");
    }
    SECTION("A partial step drains only the remaining rows") {
      struct PartialBackend final : MockUnifiedBackend {
        std::vector<UnifiedBatchOutput> ExecuteUnifiedBatch(
            const std::vector<UnifiedBatchInput> &inputs) override {
          auto outputs = MockUnifiedBackend::ExecuteUnifiedBatch(inputs);
          outputs.pop_back();
          return outputs;
        }
      };
      auto backend = std::make_shared<PartialBackend>();
      std::vector<std::size_t> delivered;
      executor->ExecuteBatch(batch, {backend, backend, backend},
                             [&](std::size_t index, InferenceResult) {
                               delivered.push_back(index);
                             });
      REQUIRE(backend->calls.size() == 1);
      CHECK(backend->calls[0].inputs.size() == 2);
      REQUIRE(delivered.size() == 3);
      CHECK(delivered.front() == 1);
      std::sort(delivered.begin(), delivered.end());
      CHECK(delivered == std::vector<std::size_t>{0, 1, 2});
    }
  }

  SECTION("Chunked Prefill for a large prompt") {
    InferenceRequest req;
    req.model = "mock";
    req.phase = RequestPhase::kPrefill;
    req.n_past = 0;      // Required for eligibility
    req.sequence_id = 0; // Required for eligibility
    // Large prompt: 1200 tokens (will take 3 chunks of 512, 512, 176)
    req.bpe_prompt_tokens.assign(1200, 1);
    req.max_tokens = 5;
    req.block_table = {1, 2, 3};

    RequestBatch batch;
    batch.requests = {&req};

    auto results = executor->ExecuteBatch(batch, {mock_backend});

    // kMaxPrefillChunkSize is 512.
    // 1200 tokens -> 512 (chunk 0), 512 (chunk 1), 176 (chunk 2 + first token
    // sampled). Then 4 more tokens to reach max_tokens=5. Total steps in while
    // loop: 3 (prefill) + 4 (remaining decode) = 7 steps.
    REQUIRE(mock_backend->calls.size() == 7);

    // First call: 512 tokens, request_logits=false
    REQUIRE(mock_backend->calls[0].inputs[0].tokens.size() == 512);
    REQUIRE_FALSE(mock_backend->calls[0].inputs[0].request_logits);

    // Third call: 176 tokens, request_logits=true (final chunk)
    REQUIRE(mock_backend->calls[2].inputs[0].tokens.size() == 176);
    REQUIRE(mock_backend->calls[2].inputs[0].request_logits);

    REQUIRE(req.phase == RequestPhase::kFinished);
    REQUIRE(req.fairness.total_completion_tokens == 5);
  }

  SECTION("Interleaved Prefill and Decode") {
    InferenceRequest req_prefill;
    req_prefill.phase = RequestPhase::kPrefill;
    req_prefill.n_past = 0;
    req_prefill.sequence_id = 1;
    req_prefill.bpe_prompt_tokens = {1, 2, 3};
    req_prefill.max_tokens = 5;
    req_prefill.block_table = {4};

    InferenceRequest req_decode;
    req_decode.phase = RequestPhase::kDecode;
    req_decode.n_past = 10;
    req_decode.first_token = 42;
    req_decode.first_piece = "x";
    req_decode.max_tokens = 5;
    req_decode.sequence_id = 2;
    req_decode.block_table = {5};

    RequestBatch batch;
    batch.requests = {&req_prefill, &req_decode};

    executor->ExecuteBatch(batch, {mock_backend, mock_backend});

    // Step 1: prefill (chunk 0), decode (step 0) -> 2 inputs
    // Step 2: prefill-now-decode (step 1), decode (step 1) -> 2 inputs
    REQUIRE(mock_backend->calls.size() >= 2);
    REQUIRE(mock_backend->calls[0].inputs.size() == 2);
    REQUIRE(mock_backend->calls[1].inputs.size() == 2);
  }

  SECTION("Adaptive prefill chunking respects backend token capacity") {
    auto bounded_backend = std::make_shared<MockUnifiedBackend>();
    bounded_backend->token_capacity = 8;

    InferenceRequest req_a;
    req_a.model = "mock";
    req_a.phase = RequestPhase::kPrefill;
    req_a.n_past = 0;
    req_a.sequence_id = 21;
    req_a.bpe_prompt_tokens.assign(10, 1);
    req_a.max_tokens = 1;
    req_a.block_table = {21};

    InferenceRequest req_b;
    req_b.model = "mock";
    req_b.phase = RequestPhase::kPrefill;
    req_b.n_past = 0;
    req_b.sequence_id = 22;
    req_b.bpe_prompt_tokens.assign(10, 2);
    req_b.max_tokens = 1;
    req_b.block_table = {22};

    RequestBatch batch;
    batch.requests = {&req_a, &req_b};

    executor->ExecuteBatch(batch, {bounded_backend, bounded_backend});

    REQUIRE_FALSE(bounded_backend->calls.empty());
    REQUIRE(bounded_backend->calls.front().inputs.size() == 2);
    REQUIRE(bounded_backend->calls.front().inputs[0].tokens.size() == 4);
    REQUIRE(bounded_backend->calls.front().inputs[1].tokens.size() == 4);
    for (const auto &call : bounded_backend->calls) {
      std::size_t total_tokens = 0;
      for (const auto &input : call.inputs) {
        total_tokens += input.tokens.size();
      }
      REQUIRE(total_tokens <=
              static_cast<std::size_t>(bounded_backend->token_capacity));
    }
    REQUIRE(req_a.phase == RequestPhase::kFinished);
    REQUIRE(req_b.phase == RequestPhase::kFinished);
  }

  SECTION("Executor tuning caps prefill chunk size") {
    auto bounded_backend = std::make_shared<MockUnifiedBackend>();
    bounded_backend->token_capacity = 128;

    BatchExecutor::UnifiedBatchTuning tuning;
    tuning.chunked_prefill_tokens = 16;
    auto tuned_executor = std::make_unique<BatchExecutor>(
        &tokenizer, device, cache, router, nullptr, tuning);

    InferenceRequest req;
    req.model = "mock";
    req.phase = RequestPhase::kPrefill;
    req.n_past = 0;
    req.sequence_id = 41;
    req.bpe_prompt_tokens.assign(40, 1);
    req.max_tokens = 1;
    req.fairness.remaining_decode_tokens = 1;
    req.block_table = {41};

    RequestBatch batch;
    batch.requests = {&req};

    auto results = tuned_executor->ExecuteBatch(batch, {bounded_backend});

    REQUIRE(results.size() == 1);
    REQUIRE(bounded_backend->calls.size() >= 3);
    REQUIRE(bounded_backend->calls[0].inputs[0].tokens.size() == 16);
    REQUIRE(bounded_backend->calls[1].inputs[0].tokens.size() == 16);
    REQUIRE(bounded_backend->calls[2].inputs[0].tokens.size() == 8);
  }

  SECTION("Executor tuning applies mixed prefill budget ratio") {
    auto bounded_backend = std::make_shared<MockUnifiedBackend>();
    bounded_backend->token_capacity = 10;

    BatchExecutor::UnifiedBatchTuning tuning;
    tuning.chunked_prefill_tokens = 16;
    tuning.mixed_prefill_budget_ratio = 0.5;
    auto tuned_executor = std::make_unique<BatchExecutor>(
        &tokenizer, device, cache, router, nullptr, tuning);

    InferenceRequest req_prefill_a;
    req_prefill_a.model = "mock";
    req_prefill_a.phase = RequestPhase::kPrefill;
    req_prefill_a.n_past = 0;
    req_prefill_a.sequence_id = 51;
    req_prefill_a.bpe_prompt_tokens.assign(10, 1);
    req_prefill_a.max_tokens = 1;
    req_prefill_a.fairness.remaining_decode_tokens = 1;
    req_prefill_a.block_table = {51};

    InferenceRequest req_prefill_b;
    req_prefill_b.model = "mock";
    req_prefill_b.phase = RequestPhase::kPrefill;
    req_prefill_b.n_past = 0;
    req_prefill_b.sequence_id = 52;
    req_prefill_b.bpe_prompt_tokens.assign(10, 2);
    req_prefill_b.max_tokens = 1;
    req_prefill_b.fairness.remaining_decode_tokens = 1;
    req_prefill_b.block_table = {52};

    InferenceRequest req_decode;
    req_decode.model = "mock";
    req_decode.phase = RequestPhase::kDecode;
    req_decode.n_past = 7;
    req_decode.first_token = 42;
    req_decode.first_piece = "x";
    req_decode.max_tokens = 2;
    req_decode.fairness.remaining_decode_tokens = 2;
    req_decode.sequence_id = 53;
    req_decode.block_table = {53};

    RequestBatch batch;
    batch.requests = {&req_prefill_a, &req_prefill_b, &req_decode};

    auto results = tuned_executor->ExecuteBatch(
        batch, {bounded_backend, bounded_backend, bounded_backend});

    REQUIRE(results.size() == 3);
    REQUIRE_FALSE(bounded_backend->calls.empty());
    REQUIRE(bounded_backend->calls.front().inputs.size() == 3);
    REQUIRE(bounded_backend->calls.front().inputs[0].tokens.size() == 2);
    REQUIRE(bounded_backend->calls.front().inputs[1].tokens.size() == 2);
    REQUIRE(bounded_backend->calls.front().inputs[2].tokens.size() == 1);
  }

  SECTION("Executor tuning enforces continuous decode-step slices") {
    auto bounded_backend = std::make_shared<MockUnifiedBackend>();

    BatchExecutor::UnifiedBatchTuning tuning;
    tuning.decode_burst_tokens = 2;
    auto tuned_executor = std::make_unique<BatchExecutor>(
        &tokenizer, device, cache, router, nullptr, tuning);

    InferenceRequest req;
    req.model = "mock";
    req.phase = RequestPhase::kPrefill;
    req.n_past = 0;
    req.sequence_id = 61;
    req.bpe_prompt_tokens = {1, 2, 3, 4};
    req.max_tokens = 5;
    req.fairness.remaining_decode_tokens = 5;
    req.block_table = {61};

    RequestBatch batch;
    batch.requests = {&req};

    auto results = tuned_executor->ExecuteBatch(batch, {bounded_backend});

    REQUIRE(results.size() == 1);
    REQUIRE(req.fairness.yielded);
    REQUIRE(req.phase == RequestPhase::kPending);
    REQUIRE(req.fairness.total_completion_tokens == 2);
    REQUIRE(req.fairness.remaining_decode_tokens == 3);
    REQUIRE(results[0].completion_tokens == 2);
  }

  SECTION("Deferred prefill resumes from non-zero prefill_offset") {
    auto async_backend = std::make_shared<MockAsyncUnifiedBackend>();

    InferenceRequest req_prefill;
    req_prefill.model = "mock";
    req_prefill.phase = RequestPhase::kPrefill;
    req_prefill.n_past = 4;
    req_prefill.prefill_offset = 4;
    req_prefill.sequence_id = 6;
    req_prefill.bpe_prompt_tokens = {1, 2, 3, 4, 5, 6, 7, 8};
    req_prefill.max_tokens = 2;
    req_prefill.block_table = {16};

    RequestBatch batch;
    batch.requests = {&req_prefill};

    auto results = executor->ExecuteBatch(batch, {async_backend});

    REQUIRE_FALSE(async_backend->submit_calls.empty());
    REQUIRE(async_backend->submit_calls.front().lane ==
            LlamaCppBackend::UnifiedBatchLane::kPrefill);
    REQUIRE(async_backend->submit_calls.front().inputs.size() == 1);
    REQUIRE(async_backend->submit_calls.front().inputs[0].n_past == 4);
    REQUIRE(async_backend->submit_calls.front().inputs[0].tokens.size() == 4);
    REQUIRE(req_prefill.phase == RequestPhase::kFinished);
    REQUIRE(results.size() == 1);
    REQUIRE(results[0].completion != "[batch state error]");
  }

  SECTION("Groups phased unified execution by backend instance") {
    auto mock_backend_a = std::make_shared<MockUnifiedBackend>();
    auto mock_backend_b = std::make_shared<MockUnifiedBackend>();

    InferenceRequest req_a;
    req_a.model = "model-a";
    req_a.phase = RequestPhase::kPrefill;
    req_a.n_past = 0;
    req_a.sequence_id = 3;
    req_a.bpe_prompt_tokens = {1, 2, 3};
    req_a.max_tokens = 2;
    req_a.block_table = {10};

    InferenceRequest req_b;
    req_b.model = "model-b";
    req_b.phase = RequestPhase::kPrefill;
    req_b.n_past = 0;
    req_b.sequence_id = 4;
    req_b.bpe_prompt_tokens = {4, 5, 6};
    req_b.max_tokens = 2;
    req_b.block_table = {11};

    RequestBatch batch;
    batch.requests = {&req_a, &req_b};

    executor->ExecuteBatch(batch, {mock_backend_a, mock_backend_b});

    REQUIRE_FALSE(mock_backend_a->calls.empty());
    REQUIRE_FALSE(mock_backend_b->calls.empty());
    REQUIRE(mock_backend_a->calls.front().inputs.size() == 1);
    REQUIRE(mock_backend_b->calls.front().inputs.size() == 1);
    REQUIRE(req_a.phase == RequestPhase::kFinished);
    REQUIRE(req_b.phase == RequestPhase::kFinished);
  }

  SECTION("Async lane split prefers decode lane in mixed-phase steps") {
    auto async_backend = std::make_shared<MockAsyncUnifiedBackend>();

    InferenceRequest req_prefill;
    req_prefill.model = "mock";
    req_prefill.phase = RequestPhase::kPrefill;
    req_prefill.n_past = 0;
    req_prefill.sequence_id = 7;
    req_prefill.bpe_prompt_tokens.assign(640, 1); // > one chunk and prefill
    req_prefill.max_tokens = 2;
    req_prefill.block_table = {12};

    InferenceRequest req_decode;
    req_decode.model = "mock";
    req_decode.phase = RequestPhase::kDecode;
    req_decode.n_past = 10;
    req_decode.sequence_id = 8;
    req_decode.first_token = 42;
    req_decode.first_piece = "x";
    req_decode.max_tokens = 2;
    req_decode.block_table = {13};

    RequestBatch batch;
    batch.requests = {&req_prefill, &req_decode};

    executor->ExecuteBatch(batch, {async_backend, async_backend});

    bool saw_decode_lane = false;
    bool saw_prefill_lane = false;
    for (const auto &call : async_backend->submit_calls) {
      if (call.lane == LlamaCppBackend::UnifiedBatchLane::kDecode) {
        saw_decode_lane = true;
      }
      if (call.lane == LlamaCppBackend::UnifiedBatchLane::kPrefill) {
        saw_prefill_lane = true;
      }
    }
    REQUIRE(saw_decode_lane);
    REQUIRE(saw_prefill_lane);
    REQUIRE(req_prefill.phase == RequestPhase::kFinished);
    REQUIRE(req_decode.phase == RequestPhase::kFinished);
  }

  SECTION("Async mixed-phase step submits both lanes before first collection") {
    auto async_backend = std::make_shared<MockAsyncUnifiedBackend>();

    InferenceRequest req_prefill;
    req_prefill.model = "mock";
    req_prefill.phase = RequestPhase::kPrefill;
    req_prefill.n_past = 0;
    req_prefill.sequence_id = 9;
    req_prefill.bpe_prompt_tokens.assign(640, 1);
    req_prefill.max_tokens = 2;
    req_prefill.block_table = {14};

    InferenceRequest req_decode;
    req_decode.model = "mock";
    req_decode.phase = RequestPhase::kDecode;
    req_decode.n_past = 10;
    req_decode.sequence_id = 10;
    req_decode.first_token = 42;
    req_decode.first_piece = "x";
    req_decode.max_tokens = 2;
    req_decode.block_table = {15};

    RequestBatch batch;
    batch.requests = {&req_prefill, &req_decode};

    executor->ExecuteBatch(batch, {async_backend, async_backend});

    REQUIRE(async_backend->events.size() >= 3);
    REQUIRE(async_backend->events[0] ==
            MockAsyncUnifiedBackend::EventType::kSubmitDecode);
    REQUIRE(async_backend->events[1] ==
            MockAsyncUnifiedBackend::EventType::kSubmitPrefill);
    REQUIRE(async_backend->events[2] ==
            MockAsyncUnifiedBackend::EventType::kCollect);
  }

  SECTION("ExecuteUnifiedBatchStep splits async submissions by lane") {
    auto async_backend = std::make_shared<MockAsyncUnifiedBackend>();

    InferenceRequest req_prefill;
    req_prefill.model = "mock";
    req_prefill.sequence_id = 11;
    req_prefill.n_past = 0;
    req_prefill.execution.active = true;
    req_prefill.execution.in_prefill = true;
    req_prefill.prefill_offset = 0;
    req_prefill.execution.decode_limit = 2;
    req_prefill.execution.tokens_generated = 0;
    req_prefill.bpe_prompt_tokens.assign(48, 1);

    InferenceRequest req_decode;
    req_decode.model = "mock";
    req_decode.sequence_id = 12;
    req_decode.n_past = 8;
    req_decode.execution.active = true;
    req_decode.execution.in_prefill = false;
    req_decode.execution.decode_limit = 2;
    req_decode.execution.tokens_generated = 0;
    req_decode.execution.current_token = 42;

    RequestBatch step_batch;
    step_batch.requests = {&req_prefill, &req_decode};

    executor->ExecuteUnifiedBatchStep(step_batch, async_backend);

    bool saw_decode_lane = false;
    bool saw_prefill_lane = false;
    bool saw_auto_lane = false;
    for (const auto &call : async_backend->submit_calls) {
      if (call.lane == LlamaCppBackend::UnifiedBatchLane::kDecode) {
        saw_decode_lane = true;
      } else if (call.lane == LlamaCppBackend::UnifiedBatchLane::kPrefill) {
        saw_prefill_lane = true;
      } else {
        saw_auto_lane = true;
      }
    }
    REQUIRE(saw_decode_lane);
    REQUIRE(saw_prefill_lane);
    REQUIRE_FALSE(saw_auto_lane);
  }

  SECTION(
      "ExecuteUnifiedBatchStep respects backend token capacity for prefill") {
    auto async_backend = std::make_shared<MockAsyncUnifiedBackend>();
    async_backend->token_capacity = 6;

    InferenceRequest req_prefill_a;
    req_prefill_a.model = "mock";
    req_prefill_a.sequence_id = 30;
    req_prefill_a.n_past = 0;
    req_prefill_a.execution.active = true;
    req_prefill_a.execution.in_prefill = true;
    req_prefill_a.prefill_offset = 0;
    req_prefill_a.execution.decode_limit = 1;
    req_prefill_a.execution.tokens_generated = 0;
    req_prefill_a.bpe_prompt_tokens.assign(12, 1);

    InferenceRequest req_prefill_b;
    req_prefill_b.model = "mock";
    req_prefill_b.sequence_id = 31;
    req_prefill_b.n_past = 0;
    req_prefill_b.execution.active = true;
    req_prefill_b.execution.in_prefill = true;
    req_prefill_b.prefill_offset = 0;
    req_prefill_b.execution.decode_limit = 1;
    req_prefill_b.execution.tokens_generated = 0;
    req_prefill_b.bpe_prompt_tokens.assign(12, 2);

    RequestBatch step_batch;
    step_batch.requests = {&req_prefill_a, &req_prefill_b};

    executor->ExecuteUnifiedBatchStep(step_batch, async_backend);

    REQUIRE_FALSE(async_backend->submit_calls.empty());
    REQUIRE(async_backend->submit_calls.front().lane ==
            LlamaCppBackend::UnifiedBatchLane::kPrefill);
    REQUIRE(async_backend->submit_calls.front().inputs.size() == 2);
    REQUIRE(async_backend->submit_calls.front().inputs[0].tokens.size() == 3);
    REQUIRE(async_backend->submit_calls.front().inputs[1].tokens.size() == 3);
  }

  SECTION(
      "ExecuteUnifiedBatchStep uses native burst helper for singleton decode") {
    GlobalMetrics().Reset();
    auto burst_backend = std::make_shared<MockBurstUnifiedBackend>();
    LlamaCppBackend::BurstDecodeOutput burst0;
    burst0.token = 43;
    burst0.piece = "x";
    burst0.terminal = false;
    LlamaCppBackend::BurstDecodeOutput burst1;
    burst1.token = 44;
    burst1.piece = "y";
    burst1.terminal = false;
    burst_backend->burst_outputs = {burst0, burst1};

    InferenceRequest req_decode;
    req_decode.model = "mock";
    req_decode.sequence_id = 12;
    req_decode.n_past = 8;
    req_decode.execution.active = true;
    req_decode.execution.in_prefill = false;
    req_decode.execution.decode_limit = 3;
    req_decode.execution.tokens_generated = 0;
    req_decode.execution.current_token = 42;

    RequestBatch step_batch;
    step_batch.requests = {&req_decode};

    executor->ExecuteUnifiedBatchStep(step_batch, burst_backend);

    REQUIRE(burst_backend->burst_calls == 1);
    REQUIRE(burst_backend->unified_calls == 0);
    REQUIRE(req_decode.n_past == 10);
    REQUIRE(req_decode.execution.tokens_generated == 2);
    REQUIRE(req_decode.execution.current_token == 44);
    REQUIRE(req_decode.execution.result.completion == "xy");
    REQUIRE(req_decode.execution.active);
    REQUIRE(ReadMetricTotal(
                "inferflux_scheduler_decode_worker_execution_path_total{path=\""
                "direct_stepwise_native_burst\"} ") == 1);
    REQUIRE(ReadMetricTotal(
                "inferflux_cuda_burst_decode_ineligible_total{phase=\"decode\","
                "reason=\"scheduler_stepwise\"} ") == 0);
  }

  SECTION("ExecuteUnifiedBatchStep records scheduler_stepwise only when burst "
          "is blocked by batch shape") {
    GlobalMetrics().Reset();
    auto burst_backend = std::make_shared<MockBurstUnifiedBackend>();

    InferenceRequest req_a;
    req_a.model = "mock";
    req_a.sequence_id = 12;
    req_a.n_past = 8;
    req_a.execution.active = true;
    req_a.execution.in_prefill = false;
    req_a.execution.decode_limit = 3;
    req_a.execution.tokens_generated = 0;
    req_a.execution.current_token = 42;

    InferenceRequest req_b = req_a;
    req_b.sequence_id = 13;
    req_b.execution.current_token = 52;

    RequestBatch step_batch;
    step_batch.requests = {&req_a, &req_b};

    executor->ExecuteUnifiedBatchStep(step_batch, burst_backend);

    REQUIRE(burst_backend->burst_calls == 0);
    REQUIRE(burst_backend->unified_calls == 1);
    REQUIRE(ReadMetricTotal(
                "inferflux_cuda_burst_decode_ineligible_total{phase=\"decode\","
                "reason=\"scheduler_stepwise\"} ") == 2);
    REQUIRE(ReadMetricTotal(
                "inferflux_scheduler_decode_worker_execution_path_total{path=\""
                "direct_stepwise_native_burst\"} ") == 0);
  }
}

TEST_CASE("BatchExecutor keeps async phased completions isolated per request",
          "[unified_batch]") {
  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      10, 1024, PagedKVCache::EvictionPolicy::kLRU);
  auto router = std::make_shared<SingleModelRouter>();
  auto executor = std::make_unique<BatchExecutor>(&tokenizer, device, cache,
                                                  router, nullptr);
  auto backend = std::make_shared<SequencedAsyncUnifiedBackend>();

  LlamaCppBackend::UnifiedBatchOutput a0;
  a0.token = 501;
  a0.piece = "A0";
  a0.ok = true;
  LlamaCppBackend::UnifiedBatchOutput a1;
  a1.token = 502;
  a1.piece = "A1";
  a1.ok = true;
  LlamaCppBackend::UnifiedBatchOutput b1;
  b1.token = 601;
  b1.piece = "B1";
  b1.ok = true;
  backend->SetSequencePlan(101, {a0, a1});
  backend->SetSequencePlan(202, {b1});

  InferenceRequest req_prefill;
  req_prefill.id = 1;
  req_prefill.model = "mock";
  req_prefill.phase = RequestPhase::kPrefill;
  req_prefill.n_past = 0;
  req_prefill.sequence_id = 101;
  req_prefill.bpe_prompt_tokens = {1, 2};
  req_prefill.max_tokens = 2;
  req_prefill.block_table = {101};

  InferenceRequest req_decode;
  req_decode.id = 2;
  req_decode.model = "mock";
  req_decode.phase = RequestPhase::kDecode;
  req_decode.n_past = 10;
  req_decode.sequence_id = 202;
  req_decode.first_token = 600;
  req_decode.first_piece = "B0";
  req_decode.max_tokens = 2;
  req_decode.block_table = {202};

  RequestBatch batch;
  batch.requests = {&req_prefill, &req_decode};

  auto results = executor->ExecuteBatch(batch, {backend, backend});

  REQUIRE(results.size() == 2);
  REQUIRE(results[0].completion == "A0A1");
  REQUIRE(results[1].completion == "B0B1");
  REQUIRE(req_prefill.accumulated_output == "A0A1");
  REQUIRE(req_decode.accumulated_output == "B0B1");
  REQUIRE(req_prefill.phase == RequestPhase::kFinished);
  REQUIRE(req_decode.phase == RequestPhase::kFinished);
}

TEST_CASE(
    "BatchExecutor resumes fairness-sliced seeded decode without re-emitting"
    " first_piece",
    "[unified_batch]") {
  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      10, 1024, PagedKVCache::EvictionPolicy::kLRU);
  auto router = std::make_shared<SingleModelRouter>();
  BatchExecutor::UnifiedBatchTuning tuning;
  tuning.decode_burst_tokens = 1;
  auto executor = std::make_unique<BatchExecutor>(&tokenizer, device, cache,
                                                  router, nullptr, tuning);
  auto backend = std::make_shared<SequencedAsyncUnifiedBackend>();

  LlamaCppBackend::UnifiedBatchOutput b1;
  b1.token = 601;
  b1.piece = "B1";
  b1.ok = true;
  LlamaCppBackend::UnifiedBatchOutput b2;
  b2.token = 602;
  b2.piece = "B2";
  b2.ok = true;
  backend->SetSequencePlan(404, {b1, b2});

  InferenceRequest req;
  req.id = 4;
  req.model = "mock";
  req.phase = RequestPhase::kDecode;
  req.n_past = 10;
  req.sequence_id = 404;
  req.first_token = 600;
  req.first_piece = "B0";
  req.max_tokens = 3;
  req.fairness.remaining_decode_tokens = 3;
  req.block_table = {404};

  RequestBatch batch;
  batch.requests = {&req};

  auto first = executor->ExecuteBatch(batch, {backend});
  REQUIRE(first.size() == 1);
  REQUIRE(first[0].completion == "B0");
  CHECK_FALSE(first[0].finish_reason_length);
  REQUIRE(req.accumulated_output == "B0");
  REQUIRE(req.phase == RequestPhase::kPending);
  REQUIRE(req.fairness.remaining_decode_tokens == 2);

  auto second = executor->ExecuteBatch(batch, {backend});
  REQUIRE(second.size() == 1);
  REQUIRE(second[0].completion == "B1");
  CHECK_FALSE(second[0].finish_reason_length);
  REQUIRE(req.accumulated_output == "B0B1");
  REQUIRE(req.phase == RequestPhase::kPending);
  REQUIRE(req.fairness.remaining_decode_tokens == 1);

  auto third = executor->ExecuteBatch(batch, {backend});
  REQUIRE(third.size() == 1);
  REQUIRE(third[0].completion == "B2");
  CHECK(third[0].finish_reason_length);
  REQUIRE(req.accumulated_output == "B0B1B2");
  REQUIRE(req.phase == RequestPhase::kFinished);
  REQUIRE(req.fairness.total_completion_tokens == 3);
}

TEST_CASE("BatchExecutor resumes fairness-sliced unified prefill decode with"
          " current token carryover",
          "[unified_batch]") {
  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      10, 1024, PagedKVCache::EvictionPolicy::kLRU);
  auto router = std::make_shared<SingleModelRouter>();
  BatchExecutor::UnifiedBatchTuning tuning;
  tuning.decode_burst_tokens = 1;
  auto executor = std::make_unique<BatchExecutor>(&tokenizer, device, cache,
                                                  router, nullptr, tuning);
  auto backend = std::make_shared<SequencedAsyncUnifiedBackend>();

  LlamaCppBackend::UnifiedBatchOutput a0;
  a0.token = 700;
  a0.piece = "A0";
  a0.ok = true;
  LlamaCppBackend::UnifiedBatchOutput a1;
  a1.token = 701;
  a1.piece = "A1";
  a1.ok = true;
  backend->SetSequencePlan(505, {a0, a1});

  InferenceRequest req;
  req.id = 5;
  req.model = "mock";
  req.phase = RequestPhase::kPrefill;
  req.n_past = 0;
  req.sequence_id = 505;
  req.bpe_prompt_tokens = {1, 2};
  req.max_tokens = 2;
  req.fairness.remaining_decode_tokens = 2;
  req.block_table = {505};

  RequestBatch batch;
  batch.requests = {&req};

  auto first = executor->ExecuteBatch(batch, {backend});
  REQUIRE(first.size() == 1);
  REQUIRE(first[0].completion == "A0");
  CHECK_FALSE(first[0].finish_reason_length);
  REQUIRE(req.accumulated_output == "A0");
  REQUIRE(req.phase == RequestPhase::kPending);
  REQUIRE(req.fairness.remaining_decode_tokens == 1);

  auto second = executor->ExecuteBatch(batch, {backend});
  REQUIRE(second.size() == 1);
  REQUIRE(second[0].completion == "A1");
  CHECK(second[0].finish_reason_length);
  REQUIRE(req.accumulated_output == "A0A1");
  REQUIRE(req.phase == RequestPhase::kFinished);
  REQUIRE(req.fairness.total_completion_tokens == 2);
}

TEST_CASE("BatchExecutor keeps interleaved fairness-sliced phased requests"
          " isolated across resumes",
          "[unified_batch]") {
  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      10, 1024, PagedKVCache::EvictionPolicy::kLRU);
  auto router = std::make_shared<SingleModelRouter>();
  BatchExecutor::UnifiedBatchTuning tuning;
  tuning.decode_burst_tokens = 1;
  auto executor = std::make_unique<BatchExecutor>(&tokenizer, device, cache,
                                                  router, nullptr, tuning);
  auto backend = std::make_shared<SequencedAsyncUnifiedBackend>();

  LlamaCppBackend::UnifiedBatchOutput a0;
  a0.token = 800;
  a0.piece = "A0";
  a0.ok = true;
  LlamaCppBackend::UnifiedBatchOutput a1;
  a1.token = 801;
  a1.piece = "A1";
  a1.ok = true;
  LlamaCppBackend::UnifiedBatchOutput b1;
  b1.token = 901;
  b1.piece = "B1";
  b1.ok = true;
  LlamaCppBackend::UnifiedBatchOutput b2;
  b2.token = 902;
  b2.piece = "B2";
  b2.ok = true;
  backend->SetSequencePlan(606, {a0, a1});
  backend->SetSequencePlan(707, {b1, b2});

  InferenceRequest req_prefill;
  req_prefill.id = 6;
  req_prefill.model = "mock";
  req_prefill.phase = RequestPhase::kPrefill;
  req_prefill.n_past = 0;
  req_prefill.sequence_id = 606;
  req_prefill.bpe_prompt_tokens = {1, 2};
  req_prefill.max_tokens = 2;
  req_prefill.fairness.remaining_decode_tokens = 2;
  req_prefill.block_table = {606};

  InferenceRequest req_decode;
  req_decode.id = 7;
  req_decode.model = "mock";
  req_decode.phase = RequestPhase::kDecode;
  req_decode.n_past = 12;
  req_decode.sequence_id = 707;
  req_decode.first_token = 900;
  req_decode.first_piece = "B0";
  req_decode.max_tokens = 3;
  req_decode.fairness.remaining_decode_tokens = 3;
  req_decode.block_table = {707};

  RequestBatch batch;
  batch.requests = {&req_prefill, &req_decode};

  auto first = executor->ExecuteBatch(batch, {backend, backend});
  REQUIRE(first.size() == 2);
  REQUIRE(first[0].completion == "A0");
  REQUIRE(first[1].completion == "B0");
  REQUIRE(req_prefill.accumulated_output == "A0");
  REQUIRE(req_decode.accumulated_output == "B0");
  REQUIRE(req_prefill.phase == RequestPhase::kPending);
  REQUIRE(req_decode.phase == RequestPhase::kPending);

  auto second = executor->ExecuteBatch(batch, {backend, backend});
  REQUIRE(second.size() == 2);
  REQUIRE(second[0].completion == "A1");
  REQUIRE(second[1].completion == "B1");
  REQUIRE(req_prefill.accumulated_output == "A0A1");
  REQUIRE(req_decode.accumulated_output == "B0B1");
  REQUIRE(req_prefill.phase == RequestPhase::kFinished);
  REQUIRE(req_decode.phase == RequestPhase::kPending);

  auto third = executor->ExecuteBatch(batch, {backend, backend});
  REQUIRE(third.size() == 2);
  REQUIRE(third[1].completion == "B2");
  REQUIRE(req_prefill.accumulated_output == "A0A1");
  REQUIRE(req_decode.accumulated_output == "B0B1B2");
  REQUIRE(req_prefill.phase == RequestPhase::kFinished);
  REQUIRE(req_decode.phase == RequestPhase::kFinished);
}

TEST_CASE("BatchExecutor threads request and lease identity into unified batch"
          " inputs",
          "[unified_batch]") {
  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      10, 1024, PagedKVCache::EvictionPolicy::kLRU);
  auto router = std::make_shared<SingleModelRouter>();
  BatchExecutor::UnifiedBatchTuning tuning;
  tuning.decode_burst_tokens = 1;
  auto executor = std::make_unique<BatchExecutor>(&tokenizer, device, cache,
                                                  router, nullptr, tuning);
  auto backend = std::make_shared<MockAsyncUnifiedBackend>();

  InferenceRequest req;
  req.id = 77;
  req.model = "mock";
  req.phase = RequestPhase::kDecode;
  req.n_past = 5;
  req.sequence_id = 909;
  req.sequence_generation = 12;
  req.first_token = 808;
  req.max_tokens = 1;
  req.fairness.remaining_decode_tokens = 1;
  req.block_table = {909};

  RequestBatch batch;
  batch.requests = {&req};

  auto results = executor->ExecuteBatch(batch, {backend});
  REQUIRE(results.size() == 1);
  REQUIRE_FALSE(backend->submit_calls.empty());
  REQUIRE(backend->submit_calls.front().inputs.size() == 1);
  const auto &input = backend->submit_calls.front().inputs.front();
  REQUIRE(input.request_id == 77);
  REQUIRE(input.sequence_generation == 12);
  REQUIRE(input.sequence_id == 909);
}

TEST_CASE("BatchExecutor ignores invisible control-token steps in async phased "
          "generation",
          "[unified_batch]") {
  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      10, 1024, PagedKVCache::EvictionPolicy::kLRU);
  auto router = std::make_shared<SingleModelRouter>();
  auto executor = std::make_unique<BatchExecutor>(&tokenizer, device, cache,
                                                  router, nullptr);
  auto backend = std::make_shared<SequencedAsyncUnifiedBackend>();

  LlamaCppBackend::UnifiedBatchOutput a;
  a.token = 700;
  a.piece = "A";
  a.ok = true;
  LlamaCppBackend::UnifiedBatchOutput control;
  control.token = 151643;
  control.piece = "";
  control.ok = true;
  LlamaCppBackend::UnifiedBatchOutput b;
  b.token = 701;
  b.piece = "B";
  b.ok = true;
  backend->SetSequencePlan(303, {a, control, b});

  std::vector<std::string> streamed;
  InferenceRequest req;
  req.id = 3;
  req.model = "mock";
  req.phase = RequestPhase::kPrefill;
  req.n_past = 0;
  req.sequence_id = 303;
  req.bpe_prompt_tokens = {1, 2};
  req.max_tokens = 2;
  req.block_table = {303};
  req.on_token = [&](const std::string &piece, const TokenLogprob *) {
    streamed.push_back(piece);
  };

  RequestBatch batch;
  batch.requests = {&req};

  auto results = executor->ExecuteBatch(batch, {backend});

  REQUIRE(results.size() == 1);
  REQUIRE(results[0].completion == "AB");
  REQUIRE(results[0].completion_tokens == 2);
  REQUIRE(req.accumulated_output == "AB");
  REQUIRE(req.fairness.total_completion_tokens == 2);
  REQUIRE(req.phase == RequestPhase::kFinished);
  REQUIRE(streamed == std::vector<std::string>{"A", "B"});
}

TEST_CASE("BatchExecutor bounds repeated non-emitting tokens in async phased "
          "generation",
          "[unified_batch]") {
  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      10, 1024, PagedKVCache::EvictionPolicy::kLRU);
  auto router = std::make_shared<SingleModelRouter>();
  auto executor = std::make_unique<BatchExecutor>(&tokenizer, device, cache,
                                                  router, nullptr);
  auto backend = std::make_shared<SequencedAsyncUnifiedBackend>();

  LlamaCppBackend::UnifiedBatchOutput first;
  first.token = 700;
  first.piece = "A";
  first.ok = true;
  LlamaCppBackend::UnifiedBatchOutput control;
  control.token = 151643;
  control.piece = "";
  control.ok = true;
  std::vector<LlamaCppBackend::UnifiedBatchOutput> outputs{first};
  outputs.insert(outputs.end(), 32, control);
  backend->SetSequencePlan(304, outputs);

  InferenceRequest req;
  req.id = 4;
  req.model = "mock";
  req.phase = RequestPhase::kPrefill;
  req.n_past = 0;
  req.sequence_id = 304;
  req.bpe_prompt_tokens = {1, 2};
  req.max_tokens = 2;
  req.block_table = {304};

  RequestBatch batch;
  batch.requests = {&req};
  auto results = executor->ExecuteBatch(batch, {backend});

  REQUIRE(results.size() == 1);
  REQUIRE(results[0].completion == "A");
  REQUIRE(results[0].completion_tokens == 1);
  REQUIRE(req.phase == RequestPhase::kFinished);
}

TEST_CASE("BatchExecutor preserves UTF-8 split across native token pieces",
          "[unified_batch][utf8]") {
  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      10, 1024, PagedKVCache::EvictionPolicy::kLRU);
  auto router = std::make_shared<SingleModelRouter>();
  MetricsRegistry metrics;
  auto executor = std::make_unique<BatchExecutor>(&tokenizer, device, cache,
                                                  router, nullptr, &metrics);
  auto backend = std::make_shared<SequencedAsyncUnifiedBackend>();

  LlamaCppBackend::UnifiedBatchOutput middle;
  middle.token = 701;
  middle.piece = "\x82";
  middle.ok = true;
  LlamaCppBackend::UnifiedBatchOutput last;
  last.token = 702;
  last.piece = "\xAC";
  last.ok = true;
  backend->SetSequencePlan(305, {middle, last});

  std::string streamed;
  InferenceRequest req;
  req.model = "mock";
  req.phase = RequestPhase::kDecode;
  req.n_past = 5;
  req.sequence_id = 305;
  req.first_token = 700;
  req.first_piece = "\xE2";
  req.max_tokens = 3;
  req.block_table = {305};
  req.on_token = [&](const std::string &piece, const TokenLogprob *) {
    streamed.append(piece);
  };

  RequestBatch batch;
  batch.requests = {&req};
  const auto results = executor->ExecuteBatch(batch, {backend});

  REQUIRE(results.size() == 1);
  REQUIRE(results[0].completion == "\xE2\x82\xAC");
  REQUIRE(results[0].completion_tokens == 3);
  REQUIRE(streamed == results[0].completion);
  REQUIRE(req.accumulated_output == results[0].completion);
  REQUIRE(metrics.RenderPrometheus().find(
              "inferflux_output_utf8_replacements_total{backend=\"cpu\"} 0") !=
          std::string::npos);
}

TEST_CASE("BatchExecutor replaces incomplete terminal native token pieces",
          "[unified_batch][utf8]") {
  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      10, 1024, PagedKVCache::EvictionPolicy::kLRU);
  auto router = std::make_shared<SingleModelRouter>();
  MetricsRegistry metrics;
  auto executor = std::make_unique<BatchExecutor>(&tokenizer, device, cache,
                                                  router, nullptr, &metrics);
  auto backend = std::make_shared<SequencedAsyncUnifiedBackend>();

  std::string streamed;
  InferenceRequest req;
  req.model = "mock";
  req.phase = RequestPhase::kDecode;
  req.n_past = 5;
  req.sequence_id = 306;
  req.first_token = 700;
  req.first_piece = "\xE2\x82";
  req.max_tokens = 1;
  req.block_table = {306};
  req.on_token = [&](const std::string &piece, const TokenLogprob *) {
    streamed.append(piece);
  };

  RequestBatch batch;
  batch.requests = {&req};
  const auto results = executor->ExecuteBatch(batch, {backend});

  REQUIRE(results.size() == 1);
  REQUIRE(results[0].completion == "\xEF\xBF\xBD");
  REQUIRE(streamed == results[0].completion);
  REQUIRE(metrics.RenderPrometheus().find(
              "inferflux_output_utf8_replacements_total{backend=\"cpu\"} 1") !=
          std::string::npos);
}

TEST_CASE("BatchExecutor retains incomplete UTF-8 across fairness slices",
          "[unified_batch][utf8][fairness]") {
  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      10, 1024, PagedKVCache::EvictionPolicy::kLRU);
  auto router = std::make_shared<SingleModelRouter>();
  BatchExecutor::UnifiedBatchTuning tuning;
  tuning.decode_burst_tokens = 1;
  auto executor = std::make_unique<BatchExecutor>(&tokenizer, device, cache,
                                                  router, nullptr, tuning);
  auto backend = std::make_shared<SequencedAsyncUnifiedBackend>();

  LlamaCppBackend::UnifiedBatchOutput middle;
  middle.token = 701;
  middle.piece = "\x82";
  middle.ok = true;
  LlamaCppBackend::UnifiedBatchOutput last;
  last.token = 702;
  last.piece = "\xAC";
  last.ok = true;
  backend->SetSequencePlan(307, {middle, last});

  std::string streamed;
  InferenceRequest req;
  req.model = "mock";
  req.phase = RequestPhase::kDecode;
  req.n_past = 5;
  req.sequence_id = 307;
  req.first_token = 700;
  req.first_piece = "\xE2";
  req.max_tokens = 3;
  req.fairness.remaining_decode_tokens = 3;
  req.block_table = {307};
  req.on_token = [&](const std::string &piece, const TokenLogprob *) {
    streamed.append(piece);
  };

  RequestBatch batch;
  batch.requests = {&req};
  const auto first = executor->ExecuteBatch(batch, {backend});
  REQUIRE(first[0].completion.empty());
  REQUIRE(req.output_utf8.HasPendingBytes());
  REQUIRE(req.phase == RequestPhase::kPending);

  const auto second = executor->ExecuteBatch(batch, {backend});
  REQUIRE(second[0].completion.empty());
  REQUIRE(req.output_utf8.HasPendingBytes());
  REQUIRE(req.phase == RequestPhase::kPending);

  const auto third = executor->ExecuteBatch(batch, {backend});
  REQUIRE(third[0].completion == "\xE2\x82\xAC");
  REQUIRE_FALSE(req.output_utf8.HasPendingBytes());
  REQUIRE(req.accumulated_output == third[0].completion);
  REQUIRE(streamed == third[0].completion);
  REQUIRE(req.phase == RequestPhase::kFinished);
}

TEST_CASE(
    "BatchExecutor treats empty backend generation as zero-token sentinel",
    "[unified_batch]") {
  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      10, 1024, PagedKVCache::EvictionPolicy::kLRU);
  auto router = std::make_shared<SingleModelRouter>();
  auto executor = std::make_unique<BatchExecutor>(&tokenizer, device, cache,
                                                  router, nullptr);
  auto backend = std::make_shared<EmptyGenerateBackend>();

  GlobalMetrics().SetBackend("cpu");
  const int64_t empty_before = ReadEmptyGenerationsTotal();

  InferenceRequest req;
  req.model = "mock";
  req.prompt = "empty generation";
  req.max_tokens = 4;

  RequestBatch batch;
  batch.requests = {&req};

  auto results = executor->ExecuteBatch(batch, {backend});
  REQUIRE(results.size() == 1);
  REQUIRE_FALSE(results[0].no_backend);
  REQUIRE(results[0].completion == kBackendEmptyResponseText);
  REQUIRE(results[0].completion_tokens == 0);
  REQUIRE(req.accumulated_output.empty());
  REQUIRE(ReadEmptyGenerationsTotal() - empty_before == 1);
}

namespace {
// Backend standing in for the legacy Generate() path (n_past = -1). Records
// every call so tests can assert prompt/budget slicing behavior.
class RecordingGenerateBackend : public LlamaCppBackend {
public:
  struct GenerateCall {
    std::string prompt;
    int max_tokens;
  };
  std::vector<GenerateCall> generate_calls;

  bool IsReady() const override { return true; }

  std::string Generate(
      const std::string &prompt, int max_tokens,
      const std::function<bool(const std::string &, const TokenLogprob *)> &,
      const std::function<bool()> &, int, std::vector<TokenLogprob> *,
      const std::vector<std::string> &, int * = nullptr) override {
    generate_calls.push_back({prompt, max_tokens});
    // Deterministic filler longer than any burst slice so TokenCount()
    // reports a non-trivial completion.
    return std::string(static_cast<std::size_t>(max_tokens), 'x');
  }

  int TokenCount(const std::string &text) const override {
    return static_cast<int>(text.size());
  }
};
} // namespace

namespace {
// The generated tokens can merge or split if their text is encoded again.
class UsageBackend final : public LlamaCppBackend {
public:
  bool IsReady() const override { return true; }
  int TokenCount(const std::string &text) const override {
    return static_cast<int>(text.size());
  }

  std::string Generate(
      const std::string &prompt, int,
      const std::function<bool(const std::string &, const TokenLogprob *)> &,
      const std::function<bool()> &, int, std::vector<TokenLogprob> *,
      const std::vector<std::string> &, int *generated) override {
    if (generated)
      *generated = prompt == "early" ? 2 : 4;
    return prompt == "early" ? "several bytes" : "x";
  }
};
} // namespace

TEST_CASE("Direct generation charges the actual count even when text "
          "re-encodes differently",
          "[unified_batch][generation_usage]") {
  SimpleTokenizer tokenizer;
  BatchExecutor executor(&tokenizer, std::make_shared<CPUDeviceContext>(),
                         nullptr, std::make_shared<SingleModelRouter>(),
                         nullptr);
  auto backend = std::make_shared<UsageBackend>();
  InferenceRequest early, full;
  early.prompt = "early";
  full.prompt = "full";
  for (auto *req : {&early, &full}) {
    req->max_tokens = 4;
    req->fairness.remaining_decode_tokens = 4;
  }
  RequestBatch batch;
  batch.requests = {&early, &full};
  const auto results = executor.ExecuteBatch(batch, {backend, backend});
  REQUIRE(results.size() == 2);
  CHECK(results[0].completion_tokens == 2);
  CHECK_FALSE(results[0].finish_reason_length);
  CHECK(early.fairness.remaining_decode_tokens == 2);
  CHECK(early.fairness.service_tokens == results[0].prompt_tokens + 2);
  CHECK(results[1].completion_tokens == 4);
  CHECK(results[1].finish_reason_length);
  CHECK(full.fairness.remaining_decode_tokens == 0);
  CHECK(full.fairness.total_completion_tokens == 4);
}

TEST_CASE("BatchExecutor does not burst-slice legacy Generate() requests",
          "[unified_batch][decode_burst]") {
  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      10, 1024, PagedKVCache::EvictionPolicy::kLRU);
  auto router = std::make_shared<SingleModelRouter>();

  BatchExecutor::UnifiedBatchTuning tuning;
  tuning.decode_burst_tokens = 8;
  auto executor = std::make_unique<BatchExecutor>(&tokenizer, device, cache,
                                                  router, nullptr, tuning);
  auto backend = std::make_shared<RecordingGenerateBackend>();

  GlobalMetrics().SetBackend("cpu");

  InferenceRequest req;
  req.model = "mock";
  req.prompt = "stateless generation request";
  req.max_tokens = 64;
  req.fairness.remaining_decode_tokens = 64;

  RequestBatch batch;
  batch.requests = {&req};

  auto results = executor->ExecuteBatch(batch, {backend});
  REQUIRE(results.size() == 1);
  // The legacy Generate() path re-prefills the entire prompt on every
  // executor pass and cannot resume from KV state. Burst slicing it made
  // each pass re-prefill for a handful of tokens and requeue (max_tokens /
  // burst full prefills per request), so the slice cap must not apply.
  REQUIRE(backend->generate_calls.size() == 1);
  REQUIRE(backend->generate_calls[0].max_tokens == 64);
  REQUIRE(backend->generate_calls[0].prompt == req.prompt);
  REQUIRE_FALSE(req.fairness.yielded);
  REQUIRE(req.phase == RequestPhase::kFinished);
  REQUIRE(results[0].completion_tokens == 64);
  // service_tokens is charged once per pass: the seeded prompt component
  // plus this slice's completions (a second stray add used to double-count
  // every completion on this path).
  REQUIRE(req.fairness.service_tokens ==
          results[0].prompt_tokens + results[0].completion_tokens);
}

TEST_CASE("BatchExecutor does not timeslice legacy Generate() requests",
          "[unified_batch][decode_burst]") {
  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      10, 1024, PagedKVCache::EvictionPolicy::kLRU);
  auto router = std::make_shared<SingleModelRouter>();
  auto executor = std::make_unique<BatchExecutor>(&tokenizer, device, cache,
                                                  router, nullptr);
  auto backend = std::make_shared<RecordingGenerateBackend>();

  GlobalMetrics().SetBackend("cpu");

  InferenceRequest req;
  req.model = "mock";
  req.prompt = "stateless generation request";
  req.max_tokens = 64;
  req.fairness.remaining_decode_tokens = 64;
  // Fairness timeslice granted for this pass (ApplyTimeslice sets this on
  // the scheduler side; the executor consumes it).
  req.fairness.timeslice_tokens = 8;

  RequestBatch batch;
  batch.requests = {&req};

  auto results = executor->ExecuteBatch(batch, {backend});
  REQUIRE(results.size() == 1);
  REQUIRE(backend->generate_calls.size() == 1);
  REQUIRE(backend->generate_calls[0].max_tokens == 64);
  REQUIRE_FALSE(req.fairness.yielded);
  REQUIRE(req.phase == RequestPhase::kFinished);
}

namespace {
// Vision backend standing in for the stateless GenerateWithImages() branch
// (has_images requests whose phased prefill did not establish step state).
class RecordingVisionGenerateBackend : public LlamaCppBackend {
public:
  struct VisionCall {
    std::string prompt;
    int max_tokens;
  };
  std::vector<VisionCall> vision_calls;

  bool IsReady() const override { return true; }
  bool SupportsVision() const override { return true; }

  std::string GenerateWithImages(
      const std::string &prompt, const std::vector<DecodedImage> &,
      int max_tokens,
      const std::function<bool(const std::string &, const TokenLogprob *)> &,
      const std::function<bool()> &,
      const std::vector<std::string> &) override {
    vision_calls.push_back({prompt, max_tokens});
    return std::string(static_cast<std::size_t>(max_tokens), 'y');
  }

  int TokenCount(const std::string &text) const override {
    return static_cast<int>(text.size());
  }
};
} // namespace

TEST_CASE("BatchExecutor does not burst-slice stateless image generation",
          "[unified_batch][decode_burst]") {
  SimpleTokenizer tokenizer;
  auto device = std::make_shared<CPUDeviceContext>();
  auto cache = std::make_shared<PagedKVCache>(
      10, 1024, PagedKVCache::EvictionPolicy::kLRU);
  auto router = std::make_shared<SingleModelRouter>();

  BatchExecutor::UnifiedBatchTuning tuning;
  tuning.decode_burst_tokens = 8;
  auto executor = std::make_unique<BatchExecutor>(&tokenizer, device, cache,
                                                  router, nullptr, tuning);
  auto backend = std::make_shared<RecordingVisionGenerateBackend>();

  GlobalMetrics().SetBackend("cpu");

  InferenceRequest req;
  req.model = "mock";
  req.prompt = "describe the attached image";
  req.has_images = true;
  req.max_tokens = 64;
  req.fairness.remaining_decode_tokens = 64;

  RequestBatch batch;
  batch.requests = {&req};

  auto results = executor->ExecuteBatch(batch, {backend});
  REQUIRE(results.size() == 1);
  // GenerateWithImages() re-prefills prompt plus image embeddings on every
  // pass with no KV resume, so it must also run unsliced.
  REQUIRE(backend->vision_calls.size() == 1);
  REQUIRE(backend->vision_calls[0].max_tokens == 64);
  REQUIRE(backend->vision_calls[0].prompt == req.prompt);
  REQUIRE_FALSE(req.fairness.yielded);
  REQUIRE(req.phase == RequestPhase::kFinished);
  REQUIRE(results[0].completion_tokens == 64);
}

TEST_CASE("Distinct verified devices execute concurrently and isolate failure",
          "[unified_batch][placement]") {
  struct Rendezvous {
    std::mutex mutex;
    std::condition_variable cv;
    int entered{0};
    bool overlapped{false};
  } rendezvous;
  class PlacedBackend : public MockUnifiedBackend {
  public:
    PlacedBackend(Rendezvous &r, std::string device, bool fail)
        : rendezvous_(r), device_(std::move(device)), fail_(fail) {}
    DevicePlacement Placement() const override {
      DevicePlacement p;
      p.effective = device_;
      p.state = "verified_weights";
      return p;
    }
    std::vector<UnifiedBatchOutput>
    ExecuteUnifiedBatch(const std::vector<UnifiedBatchInput> &inputs) override {
      if (!entered_) {
        entered_ = true;
        std::unique_lock<std::mutex> lock(rendezvous_.mutex);
        ++rendezvous_.entered;
        rendezvous_.cv.notify_all();
        if (rendezvous_.cv.wait_for(lock, std::chrono::milliseconds(500), [&] {
              return rendezvous_.overlapped || rendezvous_.entered == 2;
            }))
          rendezvous_.overlapped = true;
        --rendezvous_.entered;
        rendezvous_.cv.notify_all();
      }
      if (fail_)
        throw std::runtime_error("simulated device allocation failure");
      return MockUnifiedBackend::ExecuteUnifiedBatch(inputs);
    }

  private:
    Rendezvous &rendezvous_;
    std::string device_;
    bool fail_;
    bool entered_{false};
  };
  const bool fail_amd = GENERATE(false, true);
  auto amd = std::make_shared<PlacedBackend>(rendezvous, "rocm:0", fail_amd);
  auto nvidia = std::make_shared<PlacedBackend>(rendezvous, "cuda:0", false);
  SimpleTokenizer tokenizer;
  BatchExecutor executor(&tokenizer, std::make_shared<CPUDeviceContext>(),
                         nullptr, nullptr, nullptr);
  InferenceRequest a, b;
  int id = 0;
  for (auto *req : {&a, &b}) {
    req->model = std::to_string(id);
    req->sequence_id = id++;
    req->phase = RequestPhase::kPrefill;
    req->n_past = 0;
    req->bpe_prompt_tokens = {1, 2, 3};
    req->max_tokens = 2;
  }
  RequestBatch batch;
  batch.requests = {&a, &b};
  const auto results = executor.ExecuteBatch(batch, {amd, nvidia});
  REQUIRE(rendezvous.overlapped);
  REQUIRE(results.size() == 2);
  REQUIRE(results[0].no_backend == fail_amd);
  REQUIRE_FALSE(results[1].no_backend);
  REQUIRE(results[1].model_id == "1");
  REQUIRE_FALSE(results[1].completion.empty());
}
