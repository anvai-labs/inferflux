#include "runtime/backends/common/backend_interface.h"
#include "runtime/backends/llama/llama_cpp_backend.h"
#include "runtime/kv_cache/paged_kv_cache.h"
#include "runtime/prefix_cache/radix_prefix_cache.h"

#include <catch2/catch_amalgamated.hpp>

#include <atomic>
#include <thread>
#include <vector>

using namespace inferflux;

TEST_CASE("Radix donations release all blocks after a shared edge splits",
          "[radix_cache][cache_ownership]") {
  auto pages = std::make_shared<PagedKVCache>(
      32, 1024, PagedKVCache::EvictionPolicy::kLRU);
  RadixPrefixCache cache(
      pages, [](int, std::shared_ptr<BackendInterface>) {},
      RadixPrefixCacheLimits{64, 8});
  std::vector<int> first(40, 1);
  auto second = first;
  second[20] = 2; // Shared prefix crosses a block boundary before divergence.
  for (int sequence = 0; sequence < 2; ++sequence) {
    const auto blocks = pages->ReserveBlocks(4);
    pages->AcquireBlocks(blocks); // Scheduler donates its full block table.
    REQUIRE(cache.Insert(sequence == 0 ? first : second, blocks, sequence, {}));
    pages->ReleaseBlocksRef(blocks); // Scheduler releases its own reference.
  }
  REQUIRE(pages->NumFreeBlocks() == 24);
  REQUIRE(cache.MemorySnapshot().unique_retained_blocks == 8);
  REQUIRE(cache.EvictOneSequence());
  REQUIRE(cache.EvictOneSequence());
  REQUIRE(pages->NumFreeBlocks() == 32);
}

TEST_CASE("Radix transfer leaves the exact donor's references with the caller",
          "[radix_cache][prefix_transfer]") {
  auto pages = std::make_shared<PagedKVCache>(
      8, 1024, PagedKVCache::EvictionPolicy::kLRU);
  int evictions = 0;
  RadixPrefixCache cache(
      pages, [&](int, std::shared_ptr<BackendInterface>) { ++evictions; });
  auto backend = std::make_shared<LlamaCppBackend>();
  auto other = std::make_shared<LlamaCppBackend>();
  const auto blocks = pages->ReserveBlocks(4);
  const auto child = pages->ReserveBlocks(4);
  REQUIRE(cache.Insert({1, 2}, blocks, 5, backend, 42));
  REQUIRE(cache.Insert({1, 2, 3}, child, 6, backend));
  int attempts = 0;
  const auto claim = [&](uint64_t generation) {
    ++attempts;
    return generation == 42;
  };
  CHECK_FALSE(cache.TransferExact({1}, backend.get(), 5, blocks, claim));
  CHECK_FALSE(cache.TransferExact({1, 2}, backend.get(), 6, blocks, claim));
  CHECK_FALSE(cache.TransferExact({1, 2}, backend.get(), 5, child, claim));
  CHECK_FALSE(cache.TransferExact({1, 2, 3}, backend.get(), 6, child, claim));
  CHECK_FALSE(cache.TransferExact({1, 2}, other.get(), 5, blocks, claim));
  CHECK(attempts == 0);
  CHECK_FALSE(cache.TransferExact({1, 2}, backend.get(), 5, blocks,
                                  [](uint64_t) { return false; }));
  REQUIRE(cache.LiveSequences() == 2);
  REQUIRE(cache.TransferExact({1, 2}, backend.get(), 5, blocks, claim));
  CHECK_FALSE(cache.TransferExact({1, 2}, backend.get(), 5, blocks, claim));
  CHECK(attempts == 1);
  CHECK(evictions == 0);
  CHECK(cache.LiveSequences() == 1);
  CHECK(pages->NumFreeBlocks() == 0);
  RadixLookupResult lookup;
  CHECK_FALSE(cache.Lookup({1, 2}, backend.get(), &lookup));
  REQUIRE(cache.Lookup({1, 2, 3}, backend.get(), &lookup));
  CHECK(lookup.sequence_id == 6);
  REQUIRE(cache.EvictOneSequence());
  CHECK(evictions == 1);
  CHECK(pages->NumFreeBlocks() == 4);
  pages->ReleaseBlocksRef(blocks);
  CHECK(pages->NumFreeBlocks() == 8);
}

TEST_CASE("Administrative cache warming cannot adopt pages or retire a donor",
          "[radix_cache][prefix_isolation]") {
  auto pages = std::make_shared<PagedKVCache>(
      8, 1024, PagedKVCache::EvictionPolicy::kLRU);
  auto backend = std::make_shared<LlamaCppBackend>();
  RadixPrefixCache cache(pages, nullptr, RadixPrefixCacheLimits{1, 1});
  const auto blocks = pages->ReserveBlocks(4);
  REQUIRE(cache.Insert({1}, {}, -1, nullptr));
  RadixLookupResult lookup;
  CHECK_FALSE(cache.Lookup({1}, backend.get(), &lookup));
  CHECK(lookup.block_table.empty());
  CHECK(cache.LiveSequences() == 0);
  REQUIRE(cache.Insert({1}, blocks, -1, nullptr));
  REQUIRE(cache.Insert({1}, blocks, -1, nullptr));
  REQUIRE(cache.Insert({2}, blocks, 0, backend));
  CHECK(pages->NumFreeBlocks() == 4);
  CHECK_FALSE(cache.Insert({2}, blocks, -1, nullptr));
  CHECK_FALSE(cache.Insert({3}, blocks, -1, nullptr));
  CHECK_FALSE(cache.Insert({2}, {}, -1, nullptr));
  CHECK_FALSE(cache.Insert({3}, {}, -1, nullptr));
  REQUIRE(cache.Lookup({2}, backend.get(), &lookup));
  CHECK(lookup.sequence_id == 0);
  CHECK(lookup.block_table == blocks);
  CHECK(cache.LiveSequences() == 1);
  REQUIRE(cache.EvictOneSequence());
  CHECK(pages->NumFreeBlocks() == 8);
}

TEST_CASE("Warming a shorter prefix respects radix node capacity",
          "[radix_cache][prefix_isolation]") {
  RadixPrefixCache cache(nullptr, nullptr, RadixPrefixCacheLimits{1, 1});
  REQUIRE(cache.Insert({1, 2, 3}, {}, -1, nullptr));
  REQUIRE(cache.Insert({1, 2}, {}, -1, nullptr));
  REQUIRE(cache.Insert({1}, {}, -1, nullptr));
  CHECK(cache.Size() == 1);
}

TEST_CASE("Donating to warmed prefixes respects the live sequence limit",
          "[radix_cache][prefix_isolation]") {
  RadixPrefixCache cache(nullptr, nullptr, RadixPrefixCacheLimits{4, 1});
  REQUIRE(cache.Insert({1}, {}, -1, nullptr));
  REQUIRE(cache.Insert({2}, {}, -1, nullptr));
  REQUIRE(cache.Insert({1}, {3}, 0, nullptr));
  REQUIRE(cache.Insert({2}, {4}, 1, nullptr));
  CHECK(cache.LiveSequences() == 1);
  RadixLookupResult lookup;
  CHECK_FALSE(cache.Lookup({1}, nullptr, &lookup));
  REQUIRE(cache.Lookup({2}, nullptr, &lookup));
  CHECK(lookup.sequence_id == 1);
}

TEST_CASE("Prefix lookup and transfer both require matching subject",
          "[radix_cache][prefix_isolation]") {
  auto backend = std::make_shared<LlamaCppBackend>();
  RadixPrefixCache cache(nullptr, nullptr);
  REQUIRE(cache.Insert({1, 2}, {3}, 0, backend, 9, "tom"));
  REQUIRE(cache.Insert({1, 2, 3}, {4}, 1, backend, 8, "sam"));
  RadixLookupResult lookup;
  CHECK_FALSE(cache.Lookup({1, 2}, backend.get(), &lookup, "sam"));
  CHECK_FALSE(cache.Lookup({1, 2}, backend.get(), &lookup));
  REQUIRE(cache.Lookup({1, 2, 3}, backend.get(), &lookup, "sam"));
  REQUIRE(lookup.sequence_id == 1);
  CHECK_FALSE(cache.TransferExact(
      {1, 2, 3}, backend.get(), 1, {4}, [](uint64_t) { return true; }, "tom"));
  CHECK(cache.LiveSequences() == 2);
  cache.EvictSequence(backend.get(), 0);
  CHECK(cache.LiveSequences() == 1);
  REQUIRE(cache.Lookup({1, 2, 3}, backend.get(), &lookup, "sam"));
}

TEST_CASE("RadixPrefixCache: miss on empty cache", "[radix_cache]") {
  RadixPrefixCache cache(
      nullptr, [](int, std::shared_ptr<inferflux::BackendInterface>) {},
      RadixPrefixCacheLimits{16, 12});
  RadixLookupResult lookup;
  lookup.matched_tokens = -1;
  REQUIRE_FALSE(cache.Lookup({1, 2, 3}, nullptr, &lookup));
  REQUIRE(lookup.matched_tokens == 0);
}

TEST_CASE("RadixPrefixCache: exact hit after insert", "[radix_cache]") {
  RadixPrefixCache cache(
      nullptr, [](int, std::shared_ptr<inferflux::BackendInterface>) {},
      RadixPrefixCacheLimits{16, 12});
  // Assume [1, 2, 3] covered by block 100, computed in seq 5.
  cache.Insert({1, 2, 3}, {100}, 5, nullptr);
  RadixLookupResult lookup;
  bool hit = cache.Lookup({1, 2, 3}, nullptr, &lookup);
  UNSCOPED_INFO("hit=" << hit << " matched=" << lookup.matched_tokens
                       << " out_seq=" << lookup.sequence_id);
  REQUIRE(hit);
  REQUIRE(lookup.block_table == std::vector<int>{100});
  REQUIRE(lookup.sequence_id == 5);
  REQUIRE(lookup.matched_tokens == 3);
}

TEST_CASE("RadixPrefixCache: partial prefix match reports matched_tokens",
          "[radix_cache]") {
  RadixPrefixCache cache(
      nullptr, [](int, std::shared_ptr<inferflux::BackendInterface>) {},
      RadixPrefixCacheLimits{16, 12});
  cache.Insert({1, 2, 3}, {100}, 5, nullptr);

  RadixLookupResult lookup;
  lookup.matched_tokens = -1;
  // Query [1, 2, 4] — [1, 2] shares a prefix but divergences mid-edge [1, 2,
  // 3]. Correctness Fix (§ Item 3): matched_tokens should be 2, but hit is
  // false (no full node).
  bool hit = cache.Lookup({1, 2, 4}, nullptr, &lookup);
  REQUIRE_FALSE(hit);
  REQUIRE(lookup.matched_tokens == 2);
}

TEST_CASE("RadixPrefixCache: deep radix tree with progressive prefixes",
          "[radix_cache]") {
  RadixPrefixCache cache(
      nullptr, [](int, std::shared_ptr<inferflux::BackendInterface>) {},
      RadixPrefixCacheLimits{32, 12});
  // Blocks of 16 tokens each.
  cache.Insert({1, 2}, {10}, 1, nullptr);
  cache.Insert({1, 2, 3, 4}, {10, 11}, 2, nullptr);

  RadixLookupResult lookup;
  bool hit1 = cache.Lookup({1, 2}, nullptr, &lookup);
  UNSCOPED_INFO("hit1=" << hit1 << " matched=" << lookup.matched_tokens
                        << " out_seq=" << lookup.sequence_id);
  REQUIRE(hit1);
  REQUIRE(lookup.matched_tokens == 2);
  REQUIRE(lookup.sequence_id == 1);

  bool hit2 = cache.Lookup({1, 2, 3, 4}, nullptr, &lookup);
  UNSCOPED_INFO("hit2=" << hit2 << " matched=" << lookup.matched_tokens
                        << " out_seq=" << lookup.sequence_id);
  REQUIRE(hit2);
  REQUIRE(lookup.matched_tokens == 4);
  REQUIRE(lookup.sequence_id == 2);
}

TEST_CASE("RadixPrefixCache: reinserting existing node selects the complete "
          "donor table",
          "[radix_cache]") {
  RadixPrefixCache cache(
      nullptr, [](int, std::shared_ptr<inferflux::BackendInterface>) {},
      RadixPrefixCacheLimits{64, 12});

  std::vector<int> prefix_tokens;
  std::vector<int> full_tokens;
  for (int i = 1; i <= 16; ++i) {
    prefix_tokens.push_back(i);
    full_tokens.push_back(i);
  }
  for (int i = 17; i <= 32; ++i) {
    full_tokens.push_back(i);
  }

  cache.Insert(prefix_tokens, {100}, 1, nullptr);
  cache.Insert(full_tokens, {100, 200}, 2, nullptr);
  cache.Insert(full_tokens, {100, 201}, 3, nullptr);

  RadixLookupResult lookup;
  bool hit = cache.Lookup(full_tokens, nullptr, &lookup);

  REQUIRE(hit);
  REQUIRE(lookup.matched_tokens == 32);
  REQUIRE(lookup.block_table == std::vector<int>{100, 201});
  REQUIRE(lookup.sequence_id == 3);
}

TEST_CASE("RadixPrefixCache: sequence slot capping and eviction",
          "[radix_cache]") {
  int evicted_seq = -1;
  RadixPrefixCache cache(
      nullptr,
      [&](int seq, std::shared_ptr<inferflux::BackendInterface>) {
        evicted_seq = seq;
      },
      RadixPrefixCacheLimits{100, 2});

  cache.Insert({1}, {10}, 101, nullptr);
  cache.Insert({2}, {11}, 102, nullptr);
  REQUIRE(cache.LiveSequences() == 2);

  // Inserting 3rd sequence should trigger eviction of the oldest (101).
  cache.Insert({3}, {12}, 103, nullptr);
  REQUIRE(cache.LiveSequences() == 2);
  REQUIRE(evicted_seq == 101);
}

TEST_CASE("RadixPrefixCache: memory snapshot reports unique retained blocks",
          "[radix_cache]") {
  auto paged_kv = std::make_shared<PagedKVCache>(
      8, 1024, PagedKVCache::EvictionPolicy::kLRU);
  RadixPrefixCache cache(
      paged_kv, [](int, std::shared_ptr<inferflux::BackendInterface>) {},
      RadixPrefixCacheLimits{64, 12});

  cache.Insert({1, 2, 3}, {10}, 1001, nullptr);
  cache.Insert({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17},
               {10, 20}, 1002, nullptr);

  const auto snapshot = cache.MemorySnapshot();
  REQUIRE(snapshot.unique_retained_blocks == 2);
  REQUIRE(snapshot.retained_bytes == 2048);
  REQUIRE(snapshot.live_sequences == 2);
}

TEST_CASE("RadixPrefixCache Insert reports honest success (issue #161)",
          "[radix_cache]") {
  RadixPrefixCache cache(
      nullptr, [](int, std::shared_ptr<inferflux::BackendInterface>) {},
      RadixPrefixCacheLimits{16, 12});
  // Empty block_table: the trie would own nothing, so callers must free the
  // sequence slot normally instead of treating it as radix-owned.
  REQUIRE_FALSE(cache.Insert({1, 2}, {}, 7, nullptr));
  REQUIRE_FALSE(cache.Insert({}, {10}, 7, nullptr));
  REQUIRE(cache.Insert({1, 2}, {10}, 7, nullptr));
  REQUIRE(cache.LiveSequences() == 1);
}

TEST_CASE("RadixPrefixCache EvictOneSequence clears backend and releases the "
          "sequence (issue #161)",
          "[radix_cache]") {
  class RecordingBackend : public inferflux::BackendInterface {
  public:
    std::vector<int> freed;
    std::string Name() const override { return "recording"; }
    bool LoadModel(const std::filesystem::path &,
                   const LlamaBackendConfig &) override {
      return true;
    }
    std::vector<UnifiedBatchOutput>
    ExecuteUnifiedBatch(const std::vector<UnifiedBatchInput> &inputs) override {
      (void)inputs;
      return {};
    }
    void FreeSequence(int sequence_id) override {
      freed.push_back(sequence_id);
    }
  };

  RecordingBackend backend;
  int callback_seq = -1;
  std::shared_ptr<inferflux::BackendInterface> callback_backend;
  RadixPrefixCache cache(
      nullptr,
      [&](int seq_id, std::shared_ptr<inferflux::BackendInterface> be) {
        callback_seq = seq_id;
        callback_backend = be;
      },
      RadixPrefixCacheLimits{16, 12});

  std::shared_ptr<inferflux::BackendInterface> backend_ptr(
      &backend, [](inferflux::BackendInterface *) {});
  cache.Insert({1, 2}, {10}, 5, backend_ptr);
  REQUIRE(cache.LiveSequences() == 1);

  cache.EvictOneSequence();
  REQUIRE(backend.freed == std::vector<int>{5});
  REQUIRE(callback_seq == 5);
  REQUIRE(callback_backend.get() == &backend);
  REQUIRE(cache.LiveSequences() == 0);
}
