#include "scheduler/scheduler.h"
#include "scheduler/single_model_router.h"
#include <catch2/catch_amalgamated.hpp>
#include <map>

namespace {
using namespace inferflux;

// A recurrent sequence accepts a full state restore but cannot erase a suffix.
class RecurrentModel final : public LlamaCppBackend {
public:
  std::map<int, int> positions;
  size_t bytes{600000};
  int writes{}, reads{}, wrong_positions{};
  bool reject_write{}, reject_read{}, fail_replay{}, exhausted{};
  std::string Name() const override { return "checkpoint_test"; }
  bool IsReady() const override { return true; }
  bool RequiresPromptCheckpoint() const override { return true; }
  int SequenceCapacity() const override { return 2; }
  int UnifiedBatchTokenCapacity() const override { return 16; }
  std::vector<int> TokenizeForCache(const std::string &s) const override {
    return std::vector<int>(s.begin(), s.end());
  }
  void FreeSequence(int slot) override { positions[slot] = 0; }
  bool TruncateSequence(int, int) override { return false; }
  size_t PromptCheckpointSize(int seq, int count) const override {
    return positions.at(seq) == count ? bytes : 0;
  }
  bool WritePromptCheckpoint(int seq, uint8_t *data, size_t size) override {
    ++writes;
    if (reject_write || size != bytes)
      return false;
    data[0] = positions[seq];
    return true;
  }
  bool ReadPromptCheckpoint(int seq, const uint8_t *data, size_t size,
                            int count) override {
    ++reads;
    if (exhausted)
      throw std::bad_alloc();
    positions[seq] = data[0];
    return !reject_read && size == bytes && positions[seq] == count;
  }
  std::vector<UnifiedBatchOutput>
  ExecuteUnifiedBatch(const std::vector<UnifiedBatchInput> &inputs) override {
    std::vector<UnifiedBatchOutput> results;
    for (const auto &in : inputs) {
      if (positions[in.sequence_id] != in.n_past) {
        ++wrong_positions;
        return {};
      }
      positions[in.sequence_id] += in.tokens.size();
      if (fail_replay && reads && in.n_past == 39) {
        fail_replay = false;
        return {};
      }
      UnifiedBatchOutput out;
      out.ok = true;
      if (in.request_logits) {
        out.token = 42;
        out.piece = "x";
      }
      results.push_back(out);
    }
    return results;
  }
};
struct Serving {
  SimpleTokenizer tokenizer;
  std::shared_ptr<RecurrentModel> model = std::make_shared<RecurrentModel>();
  std::shared_ptr<PagedKVCache> pages = std::make_shared<PagedKVCache>(
      32, 1024, PagedKVCache::EvictionPolicy::kLRU);
  std::shared_ptr<RadixPrefixCache> radix;
  std::unique_ptr<Scheduler> scheduler;
  explicit Serving(size_t budget = 1, bool adaptive = false,
                   size_t capacity = 256) {
    auto router = std::make_shared<SingleModelRouter>();
    ModelInfo info;
    info.id = "recurrent";
    info.path = "/tmp/test.gguf";
    info.backend = "cpu";
    REQUIRE(router->RegisterModel(info, model));
    REQUIRE(router->SetDefaultModel(info.id));
    radix = std::make_shared<RadixPrefixCache>(
        pages,
        [this](int seq, std::shared_ptr<BackendInterface>) {
          scheduler->FreeSeqSlot(seq, 0, model);
        },
        RadixPrefixCacheLimits{capacity, 2});
    Scheduler::Config cfg;
    cfg.prefix_checkpoint_mib = budget;
    cfg.adaptive_prefix_retention = adaptive;
    scheduler = std::make_unique<Scheduler>(
        tokenizer, std::make_shared<CPUDeviceContext>(), pages, router, nullptr,
        radix, FairnessConfig{}, DisaggregatedConfig{},
        ModelSelectionOptions{true, true}, cfg);
  }
  int run(char token = 'a', std::string subject = "alice", size_t length = 40) {
    InferenceRequest req;
    req.prompt = std::string(length, token);
    req.cache_subject = std::move(subject);
    req.max_tokens = 1;
    auto result = scheduler->Generate(std::move(req)).get();
    REQUIRE_FALSE(result.no_backend);
    REQUIRE(result.completion == "x");
    REQUIRE(model->wrong_positions == 0);
    return result.cached_prompt_tokens;
  }
};
TEST_CASE("Hybrid checkpoints restore the prefix and replay the last token",
          "[scheduler][checkpoint]") {
  Serving s;
  REQUIRE(s.run() == 0);
  REQUIRE(s.run() == 39);
  REQUIRE(s.run('a', "bob") == 0);
  REQUIRE(s.run('b', "bob") == 0);
  REQUIRE(s.run() == 0);
  auto status = s.scheduler->PrefixCacheStatus();
  REQUIRE(status.checkpoint_entries == 1);
  REQUIRE(status.checkpoint_saves == 4);
  REQUIRE(status.checkpoint_restores == 1);
  REQUIRE(status.checkpoint_bytes <= status.checkpoint_budget_bytes);
  REQUIRE(s.radix->LiveSequences() == 0);
}
TEST_CASE("Disabled or oversized checkpoints avoid serialization",
          "[scheduler][checkpoint]") {
  SECTION("No budget") {
    Serving s(0);
    REQUIRE(s.run() == 0);
    REQUIRE(s.model->writes == 0);
  }
  SECTION("Disabled prefix cache") {
    Serving s(1, false, 0);
    REQUIRE(s.run() == 0);
    REQUIRE(s.model->writes == 0);
  }
  SECTION("Too large") {
    Serving s;
    s.model->bytes = 1024 * 1024 + 1;
    REQUIRE(s.run() == 0);
    REQUIRE(s.model->writes == 0);
  }
  SECTION("Short prompt") {
    Serving s;
    REQUIRE(s.run('a', "alice", 10) == 0);
    REQUIRE(s.model->writes == 0);
  }
}
TEST_CASE("Hybrid state failures revert to a clean prefill",
          "[scheduler][checkpoint]") {
  Serving s;
  SECTION("Writing fails") {
    s.model->reject_write = true;
    REQUIRE(s.run() == 0);
    REQUIRE(s.scheduler->PrefixCacheStatus().checkpoint_entries == 0);
  }
  SECTION("Restore advances then fails") {
    REQUIRE(s.run() == 0);
    s.model->reject_read = true;
    REQUIRE(s.run() == 0);
    REQUIRE(s.model->reads == 1);
  }
  SECTION("Out of memory during restore") {
    REQUIRE(s.run() == 0);
    s.model->exhausted = true;
    REQUIRE(s.run() == 0);
    REQUIRE(s.scheduler->PrefixCacheStatus().checkpoint_restores == 0);
  }
  SECTION("Suffix replay fails") {
    REQUIRE(s.run() == 0);
    s.model->fail_replay = true;
    REQUIRE(s.run() == 0);
    REQUIRE(s.model->reads == 1);
    REQUIRE(s.scheduler->PrefixCacheStatus().checkpoint_restores == 0);
    REQUIRE(s.scheduler->PrefixCacheStatus().checkpoint_entries == 0);
    REQUIRE(s.run() == 0);
    REQUIRE(s.run() == 39);
  }
}
TEST_CASE("Adaptive checkpoints admit repeated prompts only",
          "[scheduler][checkpoint]") {
  Serving s(1, true);
  REQUIRE(s.run() == 0);
  REQUIRE(s.model->writes == 0);
  REQUIRE(s.run() == 0);
  REQUIRE(s.model->writes == 1);
  REQUIRE(s.run() == 39);
  REQUIRE(s.scheduler->PrefixCacheStatus().skipped_donations >= 1);
}
TEST_CASE("A released backend cannot strand a checkpoint on later cache access",
          "[scheduler][checkpoint]") {
  PromptCheckpointCache cache(2, 4, false);
  InferenceRequest r;
  r.bpe_prompt_tokens.assign(40, 1);
  auto model = std::make_shared<RecurrentModel>();
  model->positions[0] = 39;
  cache.Save(model, 0, r);
  REQUIRE(cache.Status().checkpoint_entries == 1);
  model = std::make_shared<RecurrentModel>();
  REQUIRE_FALSE(cache.Restore(model, 0, r));
  REQUIRE(cache.Status().checkpoint_entries == 0);
  REQUIRE(cache.Status().checkpoint_bytes == 0);
}
TEST_CASE("Adaptive retention samples cold pressure and recovers on new demand",
          "[scheduler][checkpoint]") {
  PromptCheckpointCache cache(0, 16, true);
  InferenceRequest r;
  r.prompt = "one";
  r.cache_subject = "first";
  REQUIRE_FALSE(cache.ShouldRetain(r, true));
  REQUIRE(cache.ShouldRetain(r, true));
  r.cache_subject = "second";
  REQUIRE_FALSE(cache.ShouldRetain(r, true));
  r.prompt = "spare";
  REQUIRE(cache.ShouldRetain(r, false));
  for (int i = 0; i < 128; ++i) {
    r.prompt = std::to_string(i);
    REQUIRE_FALSE(cache.ShouldRetain(r, true));
  }
  r.prompt = "one";
  r.cache_subject = "first";
  REQUIRE_FALSE(cache.ShouldRetain(r, true));
}
} // namespace
