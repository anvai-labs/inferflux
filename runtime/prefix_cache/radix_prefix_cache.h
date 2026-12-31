#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace inferflux {

class PagedKVCache;
class BackendInterface;

struct RadixNode {
  std::vector<int> edge;
  std::unordered_map<int, std::unique_ptr<RadixNode>> children;
  RadixNode *parent{nullptr};

  // Complete donated sequence table. This node owns one reference per block,
  // including prefix blocks shared with other donors.
  std::vector<int> block_table;
  // The sequence_id where these blocks were originally computed (§P1b).
  int sequence_id{-1};
  uint64_t sequence_generation{0};
  std::string subject;
  // The backend that owns the sequence_id.
  std::weak_ptr<BackendInterface> backend;

  // Total BPE tokens covered by the prefix at this node (including edges up to
  // here).
  int n_tokens{0};

  std::atomic<uint64_t> last_used{0}; // relaxed LRU clock (shared-lock touch)

  int NumTokens() const { return static_cast<int>(edge.size()); }
};

struct RadixPrefixCacheLimits {
  std::size_t capacity{1024};
  std::size_t max_sequences{12};
};

struct RadixLookupResult {
  std::vector<int> block_table;
  int sequence_id{-1};
  int matched_tokens{0};
};

struct RadixPrefixMemorySnapshot {
  std::size_t unique_retained_blocks{0};
  std::size_t retained_bytes{0};
  std::size_t live_sequences{0};
};

class RadixPrefixCache {
public:
  using EvictCallback = std::function<void(
      int seq_id, std::shared_ptr<BackendInterface> backend)>;

  explicit RadixPrefixCache(std::shared_ptr<PagedKVCache> kv_cache,
                            EvictCallback on_evict_seq,
                            const RadixPrefixCacheLimits &limits = {});

  // Returns true if a full node match was found (allowing CopySequencePrefix).
  // matched_tokens is the usable donor extent on a hit, or the tokenized
  // common-prefix length on a miss (including partial edge matches).
  bool Lookup(const std::vector<int> &tokens, BackendInterface *backend,
              RadixLookupResult *result, const std::string &subject = {});

  // Insert a sequence of tokens and its corresponding block_table. Returns
  // false when nothing was inserted (zero capacity, empty tokens, or empty
  // block_table) — callers must then release the sequence slot normally
  // instead of treating it as radix-owned. Administrative inserts (negative
  // sequence IDs) own no pages and cannot displace live donations.
  bool Insert(const std::vector<int> &tokens,
              const std::vector<int> &block_table, int sequence_id,
              const std::shared_ptr<BackendInterface> &backend,
              uint64_t sequence_generation = 0,
              const std::string &subject = {});

  // Revalidate a lookup under the write lock. On success the caller owns
  // the donor's block references and its KV. The callback must claim the
  // supplied slot generation without re-entering this cache.
  bool TransferExact(const std::vector<int> &tokens, BackendInterface *backend,
                     int sequence_id, const std::vector<int> &blocks,
                     const std::function<bool(uint64_t)> &claim,
                     const std::string &subject = {});

  // A legacy full generation writes sequence zero without acquiring a lease.
  void EvictSequence(BackendInterface *backend, int sequence_id);

  std::size_t Capacity() const { return capacity_; }
  bool ReuseEnabled() const { return capacity_ > 0 && max_sequences_ > 0; }
  std::size_t Size() const; // total nodes in tree
  std::size_t LiveSequences() const;
  RadixPrefixMemorySnapshot MemorySnapshot() const;

private:
  void DetachSequenceLocked(RadixNode *node);
  void EvictSequenceLocked(RadixNode *node);

  struct SplitEdgeSpec {
    int first_token{0};
    std::size_t split_at{0};
  };

  // Split the child edge of parent keyed by first_token at split_at tokens in.
  void SplitEdge(RadixNode *parent, const SplitEdgeSpec &spec);

  // Evict the leaf node with the smallest last_used timestamp.
  void EvictOne();

public:
  // Evict the sequence-holding node with the smallest last_used timestamp (§
  // Item 1). Clears backend KV via the eviction callback and releases the
  // slot — used as the admission pressure valve when all slots are warm.
  // Takes the cache lock. Returns true when a sequence was evicted; when
  // retired_sequence_id is non-null it receives the retired sequence so
  // callers can distinguish losing their own donor from a bystander
  // eviction (Lookup refreshes last_used, so a just-matched donor is only
  // retired when no other donor exists).
  bool EvictOneSequence(int *retired_sequence_id = nullptr);

private:
  // Locking variant: callers must hold mutex_ exclusively (Insert uses this
  // under its unique_lock).
  bool EvictOneSequenceLocked(int *retired_sequence_id = nullptr);

  // DFS: collect nodes matching a criteria.
  void CollectNodes(RadixNode *node,
                    const std::function<bool(const RadixNode *)> &criteria,
                    std::vector<std::pair<uint64_t, RadixNode *>> &out) const;

  std::shared_ptr<PagedKVCache> kv_cache_;
  EvictCallback on_evict_seq_;
  std::size_t capacity_;
  std::size_t max_sequences_;
  std::size_t size_{0};
  std::size_t live_sequences_{0};
  std::atomic<uint64_t> clock_{0}; // relaxed LRU clock
  std::unique_ptr<RadixNode> root_;
  mutable std::shared_mutex mutex_;
};

} // namespace inferflux
