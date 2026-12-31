#pragma once

#include "runtime/backends/common/backend_config.h"

#include <llama.h>

#include <algorithm>
#include <cstdint>

namespace inferflux {

inline void ConfigureGenerationBatch(llama_context_params &params,
                                     const LlamaBackendConfig &config) {
  params.n_batch = config.batch_size;
  params.n_seq_max =
      static_cast<uint32_t>(std::max(config.max_parallel_sequences, 1));
  // Generation requests logits only for the last token of each sequence.
  // Leaving n_outputs_max at zero reserves a vocabulary row for every
  // prompt token in n_batch. Embedding contexts use their own parameters.
  params.n_outputs_max = params.n_seq_max;
  params.n_outputs_max_per_seq = 1;
}

} // namespace inferflux
