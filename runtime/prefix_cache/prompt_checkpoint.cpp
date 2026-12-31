#include "runtime/prefix_cache/prompt_checkpoint.h"
#include "runtime/backends/llama/llama_cpp_backend.h"

#include <algorithm>
#include <functional>
#include <limits>

namespace inferflux {
namespace {
constexpr std::size_t kMiB = 1024 * 1024;
}

PromptCheckpointCache::PromptCheckpointCache(std::size_t budget_mib,
                                             std::size_t capacity,
                                             bool adaptive)
    : budget_(capacity && budget_mib <=
                              std::numeric_limits<std::size_t>::max() / kMiB
                  ? budget_mib * kMiB
                  : 0),
      capacity_(capacity), adaptive_(adaptive && capacity) {
  status_.checkpoint_budget_bytes = budget_;
  status_.adaptive_prefix_retention = adaptive_;
}

PrefixPolicyStatus PromptCheckpointCache::Status() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return status_;
}

bool PromptCheckpointCache::ShouldRetain(const InferenceRequest &request,
                                         bool under_pressure) {
  if (!adaptive_)
    return true;
  // Admit on a second observation when keeping a donor costs a live slot
  // or a host snapshot. Continue sampling misses even while bypassing.
  const auto fingerprint =
      std::hash<std::string>{}(request.prompt) ^
      (std::hash<std::string>{}(request.cache_subject) << 1);
  auto end = recent_.begin() + std::min(cursor_, recent_.size());
  const bool seen = std::find(recent_.begin(), end, fingerprint) != end;
  recent_[cursor_++ % recent_.size()] = fingerprint;
  if (seen || !under_pressure)
    return true;
  std::lock_guard<std::mutex> lock(mutex_);
  ++status_.skipped_donations;
  return false;
}

std::size_t PromptCheckpointCache::Entry::Charge() const {
  return sizeof(Entry) + subject.size() + prefix.size() * sizeof(int) +
         data.size();
}

void PromptCheckpointCache::PruneExpired() {
  for (auto it = entries_.begin(); it != entries_.end();) {
    auto owner = it->backend.lock();
    if (owner && owner->PromptCheckpointEpoch() == it->epoch) {
      ++it;
      continue;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    status_.checkpoint_bytes -= it->Charge();
    --status_.checkpoint_entries;
    it = entries_.erase(it);
  }
}

bool PromptCheckpointCache::Restore(
    const std::shared_ptr<LlamaCppBackend> &backend, int slot,
    const InferenceRequest &request) {
  PruneExpired();
  const auto &tokens = request.bpe_prompt_tokens;
  for (auto it = entries_.begin(); it != entries_.end(); ++it) {
    if (it->prefix.size() + 1 != tokens.size() ||
        it->subject != request.cache_subject || it->backend.lock() != backend ||
        !std::equal(it->prefix.begin(), it->prefix.end(), tokens.begin()))
      continue;
    entries_.splice(entries_.begin(), entries_, it);
    try {
      if (backend->ReadPromptCheckpoint(slot, it->data.data(), it->data.size(),
                                        static_cast<int>(it->prefix.size())))
        return true;
    } catch (const std::bad_alloc &) {
      // Restore may have consumed part of the state before failing.
    }
    backend->FreeSequence(slot);
    FinishRestore(false);
    return false;
  }
  return false;
}

void PromptCheckpointCache::FinishRestore(bool accepted) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (accepted) {
    ++status_.checkpoint_restores;
  } else if (!entries_.empty()) {
    status_.checkpoint_bytes -= entries_.front().Charge();
    --status_.checkpoint_entries;
    entries_.pop_front();
  }
}

void PromptCheckpointCache::Save(
    const std::shared_ptr<LlamaCppBackend> &backend, int slot,
    const InferenceRequest &request) {
  const auto &tokens = request.bpe_prompt_tokens;
  if (!budget_ || tokens.size() < 2)
    return;
  const auto count = tokens.size() - 1;
  std::size_t bytes;
  try {
    bytes = backend->PromptCheckpointSize(slot, static_cast<int>(count));
  } catch (const std::bad_alloc &) {
    return;
  }
  const auto overhead =
      sizeof(Entry) + request.cache_subject.size() + count * sizeof(int);
  if (!bytes || overhead >= budget_ || bytes > budget_ - overhead)
    return;
  // Make room before allocating the state. No second copy is made for
  // serialization or restoration. Protect status reads independently of GPU
  // I/O.
  {
    std::lock_guard<std::mutex> lock(mutex_);
    while (entries_.size() >= capacity_ ||
           status_.checkpoint_bytes > budget_ - overhead - bytes) {
      status_.checkpoint_bytes -= entries_.back().Charge();
      entries_.pop_back();
      --status_.checkpoint_entries;
    }
  }
  try {
    Entry entry{backend,
                backend->PromptCheckpointEpoch(),
                request.cache_subject,
                {tokens.begin(), tokens.end() - 1},
                std::vector<uint8_t>(bytes)};
    if (!backend->WritePromptCheckpoint(slot, entry.data.data(),
                                        entry.data.size()))
      return;
    entries_.push_front(std::move(entry));
  } catch (const std::bad_alloc &) {
    // Host pressure must not fail the active generation.
    return;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  status_.checkpoint_bytes += entries_.front().Charge();
  ++status_.checkpoint_entries;
  ++status_.checkpoint_saves;
}
} // namespace inferflux
