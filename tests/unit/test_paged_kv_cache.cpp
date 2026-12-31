#include "runtime/kv_cache/paged_kv_cache.h"
#include <catch2/catch_amalgamated.hpp>
#include <limits>
#include <vector>

using namespace inferflux;

TEST_CASE("PagedKVCache: multi-block allocation", "[paged_kv]") {
  // 10 pages total, 1KB each.
  PagedKVCache cache(10, 1024, PagedKVCache::EvictionPolicy::kLRU);

  SECTION("Reserve multiple blocks") {
    auto blocks = cache.ReserveBlocks(3);
    REQUIRE(blocks.size() == 3);
    REQUIRE(cache.NumFreeBlocks() == 7);

    // Ensure blocks are unique.
    REQUIRE(blocks[0] != blocks[1]);
    REQUIRE(blocks[1] != blocks[2]);
    REQUIRE(blocks[0] != blocks[2]);
  }

  SECTION("Exhaustion throws") {
    REQUIRE_NOTHROW(cache.ReserveBlocks(10));
    REQUIRE(cache.NumFreeBlocks() == 0);
    REQUIRE_THROWS_AS(cache.ReserveBlocks(1), std::runtime_error);
  }

  SECTION("Release blocks") {
    auto blocks = cache.ReserveBlocks(5);
    REQUIRE(cache.NumFreeBlocks() == 5);
    cache.ReleaseBlocks(blocks);
    REQUIRE(cache.NumFreeBlocks() == 10);
  }
}

TEST_CASE("PagedKVCache: host swapping", "[paged_kv]") {
  // 4 pages primary, 8 pages host (default 2x).
  PagedKVCache cache(4, 1024, PagedKVCache::EvictionPolicy::kLRU);

  SECTION("Swap out blocks to host") {
    auto blocks = cache.ReserveBlocks(2);
    std::vector<float> data(256, 1.23f); // 1KB
    cache.Write(blocks[0], data);
    cache.Write(blocks[1], data);

    auto host_handles = cache.SwapOut(blocks);
    REQUIRE(host_handles.size() == 2);
    REQUIRE(cache.NumFreeBlocks() == 4);          // Primary blocks freed
    REQUIRE(cache.NumAvailableHostBlocks() == 6); // 2 of 8 host blocks used

    // Swap in to new blocks.
    auto target_blocks = cache.ReserveBlocks(2);
    REQUIRE_NOTHROW(cache.SwapIn(host_handles, target_blocks));

    auto read_data = cache.Read(target_blocks[0]);
    REQUIRE(read_data.size() == 256);
    REQUIRE(read_data[0] == 1.23f);

    REQUIRE(cache.NumAvailableHostBlocks() == 8); // Host blocks freed
  }

  SECTION("SwapOut invalid blocks is safe") {
    auto handles = cache.SwapOut({99, -1});
    REQUIRE(handles.empty());
  }

  SECTION("SwapIn size mismatch throws") {
    REQUIRE_THROWS_AS(cache.SwapIn({1}, {1, 2}), std::invalid_argument);
  }
}

TEST_CASE("PagedKVCache: capacity reporting", "[paged_kv]") {
  PagedKVCache cache(5, 1024, PagedKVCache::EvictionPolicy::kLRU);
  REQUIRE(cache.NumFreeBlocks() == 5);
  REQUIRE(cache.NumAvailableHostBlocks() == 10);
}

TEST_CASE("PagedKVCache: usage snapshot reports block and byte ownership",
          "[paged_kv]") {
  PagedKVCache cache(5, 1024, PagedKVCache::EvictionPolicy::kLRU);

  auto snapshot = cache.GetUsageSnapshot();
  REQUIRE(snapshot.total_blocks == 5);
  REQUIRE(snapshot.used_blocks == 0);
  REQUIRE(snapshot.free_blocks == 5);
  REQUIRE(snapshot.page_size_bytes == 1024);
  REQUIRE(snapshot.total_bytes() == 5120);
  REQUIRE(snapshot.used_bytes() == 0);
  REQUIRE(snapshot.free_bytes() == 5120);

  auto blocks = cache.ReserveBlocks(2);
  snapshot = cache.GetUsageSnapshot();
  REQUIRE(snapshot.used_blocks == 2);
  REQUIRE(snapshot.free_blocks == 3);
  REQUIRE(snapshot.used_bytes() == 2048);
  REQUIRE(snapshot.free_bytes() == 3072);

  cache.ReleaseBlocks(blocks);
  snapshot = cache.GetUsageSnapshot();
  REQUIRE(snapshot.used_blocks == 0);
  REQUIRE(snapshot.free_blocks == 5);
}

TEST_CASE("Scheduler pages grow only on demand and preserve live references",
          "[paged_kv][page_growth]") {
  for (auto policy : {PagedKVCache::EvictionPolicy::kLRU,
                      PagedKVCache::EvictionPolicy::kClock}) {
    PagedKVCache cache(32, 64, policy, 520);
    REQUIRE(cache.GetUsageSnapshot().total_blocks == 32);
    REQUIRE(cache.GetUsageSnapshot().max_blocks == 520);
    auto first = cache.ReserveBlocks(17);
    REQUIRE(cache.GetUsageSnapshot().total_blocks == 32);
    cache.Write(first.front(), {1, 2});
    cache.AcquireBlocks(first);
    cache.ReleaseBlocksRef(first);
    auto rest = cache.TryReserveBlocks(503);
    REQUIRE(rest.size() == 503);
    REQUIRE(cache.Read(first.front()) == std::vector<float>{1, 2});
    REQUIRE(cache.GetUsageSnapshot().used_blocks == 520);
    REQUIRE(cache.TryReserveBlocks(1).empty());
    REQUIRE_THROWS_AS(cache.ReservePage(), std::runtime_error);
    cache.ReleaseBlocks(rest);
    REQUIRE(cache.TryReserveBlocks(504).empty());
    REQUIRE(cache.NumFreeBlocks() == 503);
    cache.ReleaseBlocksRef(first);
    REQUIRE(cache.NumFreeBlocks() == 520);
    for (int i = 0; i < 8; ++i)
      REQUIRE(cache.ReserveBlocks(65).size() == 65);
  }
}

TEST_CASE("Page ceilings preserve explicit budgets and pending swaps",
          "[paged_kv][page_growth]") {
  using Policy = PagedKVCache::EvictionPolicy;
  PagedKVCache fixed(2, 64);
  REQUIRE(fixed.TryReserveBlocks(3).empty());
  REQUIRE(fixed.GetUsageSnapshot().total_blocks == 2);
  REQUIRE_THROWS_AS(PagedKVCache(3, 64, Policy::kLRU, 2),
                    std::invalid_argument);
  PagedKVCache cache(2, 64, Policy::kClock, 10);
  auto id = cache.ReservePage();
  cache.Write(id, {5});
  auto handles = cache.SwapOut({id});
  auto target = cache.ReserveBlocks(5);
  REQUIRE(cache.GetUsageSnapshot().total_blocks == 5);
  cache.SwapIn(handles, {target.front()});
  REQUIRE(cache.Read(target.front()) == std::vector<float>{5});
  REQUIRE(cache.NumAvailableHostBlocks() == 10);
  REQUIRE(
      cache.TryReserveBlocks(std::numeric_limits<std::size_t>::max()).empty());
  REQUIRE(cache.GetUsageSnapshot().total_blocks == 5);
}

TEST_CASE("Prompt page budget includes partial blocks and a decode page",
          "[paged_kv][page_growth]") {
  CHECK(PagedKVCache::PromptBlocks(16) == 2);
  CHECK(PagedKVCache::PromptBlocks(17) == 3);
  CHECK(8 * PagedKVCache::PromptBlocks(256) == 136);
  CHECK(8 * PagedKVCache::PromptBlocks(1024) == 520);
}
