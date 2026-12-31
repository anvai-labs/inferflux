#pragma once

#include "runtime/backends/common/backend_types.h"

#include <algorithm>
#include <cstddef>
#include <numeric>
#include <vector>

namespace inferflux {

// In a per-sequence KV cache llama.cpp's split_equal groups consecutive
// stream IDs. Recycled slots can arrive in any order. Return the original
// request index for each packed row, or no permutation for the common case.
inline std::vector<std::size_t>
LlamaDecodeOrder(const std::vector<UnifiedBatchInput> &inputs) {
  bool ordered = true;
  int previous = -1;
  for (const auto &input : inputs) {
    if (input.tokens.size() != 1 || input.n_past <= 0 ||
        input.sequence_id < 0 || !input.request_logits) {
      return {};
    }
    ordered &= previous <= input.sequence_id;
    previous = input.sequence_id;
  }
  if (ordered) {
    return {};
  }

  std::vector<std::size_t> order(inputs.size());
  std::iota(order.begin(), order.end(), std::size_t{0});
  auto slot = [&](std::size_t i) { return inputs[i].sequence_id; };
  std::sort(order.begin(), order.end(),
            [&](std::size_t a, std::size_t b) { return slot(a) < slot(b); });
  for (std::size_t i = 1; i < order.size(); ++i) {
    if (slot(order[i - 1]) == slot(order[i])) {
      return {};
    }
  }
  return order;
}

} // namespace inferflux
