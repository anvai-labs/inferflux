#include "scheduler/batch_selection_policy.h"

#include "scheduler/scheduler.h"

#include <algorithm>

namespace inferflux {

std::chrono::steady_clock::duration
RemainingBatchWait(std::chrono::milliseconds window,
                   std::chrono::steady_clock::duration age, std::size_t queued,
                   std::size_t target) {
  using Clock = std::chrono::steady_clock;
  if (queued >= target || window.count() <= 0)
    return Clock::duration::zero();
  // The last peer's replacement can arrive just after the worker becomes
  // available. Give a half-full queue a short chance to fill, without
  // restarting the entire configured window behind a long generation.
  constexpr auto kRefillGrace = std::chrono::milliseconds(5);
  const Clock::duration grace = queued >= target - target / 2
                                    ? std::min(kRefillGrace, window)
                                    : std::chrono::milliseconds::zero();
  return std::max(grace, window - age);
}

namespace {

// Every 2 seconds of queue wait adds +1 to effective priority.
constexpr double kFairnessAgingDivisorMs = 2000.0;

class PriorityAgeBatchPolicy final : public IBatchSelectionPolicy {
public:
  double Score(const ScoringItem &item) const override {
    return static_cast<double>(item.priority) +
           item.age_ms / kFairnessAgingDivisorMs;
  }
  bool UsesPrefixAffinity() const override { return false; }
  const char *Name() const override { return "priority_age"; }
};

class LpmPriorityBatchPolicy final : public IBatchSelectionPolicy {
public:
  double Score(const ScoringItem &item) const override {
    return static_cast<double>(item.priority) +
           item.age_ms / kFairnessAgingDivisorMs +
           item.prefix_affinity_tokens / 32.0;
  }
  bool UsesPrefixAffinity() const override { return true; }
  const char *Name() const override { return "lpm_priority"; }
};

class ThroughputBalancedBatchPolicy final : public IBatchSelectionPolicy {
public:
  double Score(const ScoringItem &item) const override {
    return static_cast<double>(item.priority) +
           item.age_ms / kFairnessAgingDivisorMs +
           item.prefix_affinity_tokens / 64.0;
  }
  bool UsesPrefixAffinity() const override { return true; }
  const char *Name() const override { return "throughput_balanced"; }
};

} // namespace

std::unique_ptr<IBatchSelectionPolicy>
CreateBatchSelectionPolicy(SchedulerBatchPolicy policy) {
  switch (policy) {
  case SchedulerBatchPolicy::kLpmPriority:
    return std::make_unique<LpmPriorityBatchPolicy>();
  case SchedulerBatchPolicy::kThroughputBalanced:
    return std::make_unique<ThroughputBalancedBatchPolicy>();
  case SchedulerBatchPolicy::kPriorityAge:
  default:
    return std::make_unique<PriorityAgeBatchPolicy>();
  }
}

} // namespace inferflux
