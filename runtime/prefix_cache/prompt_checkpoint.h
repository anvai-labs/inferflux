#pragma once

#include <array>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace inferflux {
class LlamaCppBackend;
struct InferenceRequest;

struct PrefixPolicyStatus {
  bool adaptive_prefix_retention{false};
  std::size_t checkpoint_budget_bytes{0};
  std::size_t checkpoint_bytes{0};
  std::size_t checkpoint_entries{0};
  uint64_t checkpoint_restores{0};
  uint64_t checkpoint_saves{0};
  uint64_t skipped_donations{0};
};

// Scheduler-owned host snapshots. A restored sequence owns its own KV and
// never borrows the source slot. Only the prefill worker mutates entries.
class PromptCheckpointCache {
public:
  PromptCheckpointCache(std::size_t budget_mib, std::size_t capacity,
                        bool adaptive);
  PrefixPolicyStatus Status() const;
  bool Enabled() const { return budget_ != 0; }
  bool ShouldRetain(const InferenceRequest &request, bool under_pressure);
  bool Restore(const std::shared_ptr<LlamaCppBackend> &backend, int slot,
               const InferenceRequest &request);
  // Called immediately after the restored prefix has been replayed.
  void FinishRestore(bool accepted);
  void Save(const std::shared_ptr<LlamaCppBackend> &backend, int slot,
            const InferenceRequest &request);

private:
  struct Entry {
    std::weak_ptr<LlamaCppBackend> backend;
    uint64_t epoch;
    std::string subject;
    std::vector<int> prefix;
    std::vector<uint8_t> data;
    std::size_t Charge() const;
  };
  void PruneExpired();
  const std::size_t budget_;
  const std::size_t capacity_;
  const bool adaptive_;
  std::list<Entry> entries_;
  // Fingerprints affect admission only. Reuse always checks actual tokens.
  std::array<std::size_t, 128> recent_{};
  std::size_t cursor_{0};
  mutable std::mutex mutex_;
  PrefixPolicyStatus status_;
};
} // namespace inferflux
