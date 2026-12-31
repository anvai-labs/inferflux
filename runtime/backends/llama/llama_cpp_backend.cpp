#include "runtime/backends/llama/llama_cpp_backend.h"

#include "model/chat_template_renderer.h"
#include "runtime/backends/backend_utils.h"
#include "runtime/execution/parallel_context.h"
#include "server/logging/logger.h"
#include "server/metrics/metrics.h"
#include <cctype>

#include "runtime/backends/llama/llama_batch_order.h"
#include "runtime/backends/llama/llama_context_config.h"
#include "runtime/backends/llama/llama_device_placement.h"
#include <llama.h>
#ifdef INFERFLUX_HAS_MTMD
#include <mtmd-helper.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

void BatchClear(llama_batch &batch) { batch.n_tokens = 0; }

struct BatchTokenInput {
  llama_token id;
  llama_pos pos;
  bool logits{false};
};

void BatchAdd(llama_batch &batch, const BatchTokenInput &input) {
  if (!batch.seq_id[batch.n_tokens]) {
    throw std::runtime_error("llama_batch capacity exceeded");
  }
  batch.token[batch.n_tokens] = input.id;
  batch.pos[batch.n_tokens] = input.pos;
  batch.n_seq_id[batch.n_tokens] = 1;
  batch.seq_id[batch.n_tokens][0] = 0;
  batch.logits[batch.n_tokens] = input.logits ? 1 : 0;
  batch.n_tokens++;
}

// Sequence-aware variant for phased prefill/decode (§2.5 Option A).
struct BatchSeqTokenInput {
  llama_token id;
  llama_pos pos;
  llama_seq_id seq_id;
  bool logits{false};
};

// Batched-embedding geometry: concurrent sequences per decode and the
// per-sequence context (bge-small class models train at 512 tokens).
constexpr std::size_t kEmbedBatchCtxPerSeq =
    inferflux::EmbeddingBatchGeometry::kTokensPerSequence;

// Each context owns its sequence capacity. A process-wide last-loaded model
// bound can permit an out-of-range id into a smaller model's KV cache.
void BatchAddSeq(llama_batch &batch, const llama_context *context,
                 const BatchSeqTokenInput &input) {
  if (!batch.seq_id[batch.n_tokens]) {
    throw std::runtime_error("llama_batch capacity exceeded");
  }
  const int kv_seq_bound = static_cast<int>(llama_n_seq_max(context));
  if (input.seq_id < 0 || input.seq_id >= kv_seq_bound) {
    throw std::runtime_error("sequence id " + std::to_string(input.seq_id) +
                             " outside llama KV pool (n_seq_max=" +
                             std::to_string(kv_seq_bound) + ")");
  }
  batch.token[batch.n_tokens] = input.id;
  batch.pos[batch.n_tokens] = input.pos;
  batch.n_seq_id[batch.n_tokens] = 1;
  batch.seq_id[batch.n_tokens][0] = input.seq_id;
  batch.logits[batch.n_tokens] = input.logits ? 1 : 0;
  batch.n_tokens++;
}

int EffectiveBatchTokenCap(const llama_context *ctx, int config_batch_size) {
  int cap = std::max(1, config_batch_size);
  if (ctx) {
    int per_sequence_cap = static_cast<int>(llama_n_ctx_seq(ctx));
    if (per_sequence_cap > 1) {
      // Keep one KV position free to avoid edge-case slot exhaustion on
      // full-capacity submissions.
      cap = std::min(cap, per_sequence_cap - 1);
    } else if (per_sequence_cap > 0) {
      cap = std::min(cap, per_sequence_cap);
    }
  }
  return std::max(1, cap);
}

} // namespace

namespace inferflux {
namespace {

// Map a KV cache type name to its ggml element type for llama.cpp contexts.
ggml_type KvCacheGgmlType(const std::string &name) {
  const std::string lower = [&] {
    std::string out;
    out.reserve(name.size());
    for (char c : name) {
      out.push_back(
          static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    return out;
  }();
  if (lower == "q8_0" || lower == "q8") {
    return GGML_TYPE_Q8_0;
  }
  if (lower == "q4_0" || lower == "q4") {
    return GGML_TYPE_Q4_0;
  }
  return GGML_TYPE_F16;
}

} // namespace

bool CanSampleGreedyArgmax(const SamplingParams &sp) {
  return sp.temperature <= 0.0f && sp.frequency_penalty == 0.0f &&
         sp.presence_penalty == 0.0f && sp.repetition_penalty == 1.0f &&
         sp.logit_bias.empty();
}

namespace {
std::mutex g_llama_init_mutex;
int g_llama_init_refcount = 0;
using BackendStateLock = std::lock_guard<std::recursive_mutex>;

bool SizeToInt32(std::size_t value, int32_t *out) {
  if (!out) {
    return false;
  }
  if (value > static_cast<std::size_t>(std::numeric_limits<int32_t>::max())) {
    return false;
  }
  *out = static_cast<int32_t>(value);
  return true;
}

bool TokenTraceDebugEnabled() {
  static const bool enabled =
      std::getenv("INFERFLUX_DEBUG_TOKEN_TRACE") != nullptr;
  return enabled;
}

// Process-wide debug-trace budget: parsed once from an env var (positive
// integers only, clamped to int), then consumed atomically until exhausted.
// Shared by the token-trace and logits debug paths; previously duplicated.
class EnvDebugBudget {
public:
  EnvDebugBudget(const char *env_name, int default_budget)
      : remaining_(ParseInitialBudget(env_name, default_budget)) {}

  bool TryConsume() {
    int current = remaining_.load(std::memory_order_relaxed);
    while (current > 0) {
      if (remaining_.compare_exchange_weak(current, current - 1,
                                           std::memory_order_relaxed,
                                           std::memory_order_relaxed)) {
        return true;
      }
    }
    return false;
  }

private:
  static int ParseInitialBudget(const char *env_name, int default_budget) {
    int parsed = default_budget;
    if (const char *env = std::getenv(env_name)) {
      char *end = nullptr;
      const long value = std::strtol(env, &end, 10);
      if (end != env && *end == '\0' && value > 0 &&
          value <= static_cast<long>(std::numeric_limits<int>::max())) {
        parsed = static_cast<int>(value);
      }
    }
    return parsed;
  }

  std::atomic<int> remaining_;
};

bool ConsumeTokenTraceBudget() {
  static EnvDebugBudget budget("INFERFLUX_DEBUG_TOKEN_TRACE_LIMIT", 128);
  return budget.TryConsume();
}

bool LogitsDebugEnabled() {
  static const bool enabled = std::getenv("INFERFLUX_DEBUG_LOGITS") != nullptr;
  return enabled;
}

// Kill switch for the unified-batch greedy argmax fast path. The fast path
// picks the same token as llama's greedy chain (first max over the logits
// row, up to exact-tie order); this exists only to restore the
// llama_sampler_sample path for validation.
bool GreedyArgmaxDisabled() {
  static const bool disabled = [] {
    if (const char *env = std::getenv("INFERFLUX_DISABLE_GREEDY_ARGMAX")) {
      const std::string value = [&] {
        std::string out(env);
        for (char &c : out) {
          c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        }
        return out;
      }();
      return value != "0" && value != "false" && value != "off";
    }
    return false;
  }();
  return disabled;
}

bool ConsumeLogitsDebugBudget() {
  static EnvDebugBudget budget("INFERFLUX_DEBUG_LOGITS_LIMIT", 64);
  return budget.TryConsume();
}

void LogTokenTrace(std::string_view stage, int64_t request_id, int sequence_id,
                   std::string_view client_request_id,
                   uint64_t sequence_generation, int n_past, int token_id,
                   const std::string &piece) {
  if (!TokenTraceDebugEnabled() || !ConsumeTokenTraceBudget()) {
    return;
  }
  const std::string client_prefix =
      client_request_id.empty()
          ? std::string()
          : "client_request_id=" + std::string(client_request_id) + ", ";
  log::Info("llama_backend",
            "token_trace[" + std::string(stage) + "]: " + client_prefix +
                "request_id=" + std::to_string(request_id) +
                ", sequence_id=" + std::to_string(sequence_id) +
                ", sequence_generation=" + std::to_string(sequence_generation) +
                ", n_past=" + std::to_string(n_past) + ", sampled_token=" +
                std::to_string(token_id) + ", piece=" + piece);
}

void LogTopLogits(std::string_view stage, const float *logits, int vocab_size,
                  int64_t request_id, std::string_view client_request_id,
                  int sequence_id, uint64_t sequence_generation, int n_past) {
  if (!LogitsDebugEnabled() || !ConsumeLogitsDebugBudget() || !logits ||
      vocab_size <= 0) {
    return;
  }
  constexpr std::size_t kTopK = 5;
  std::array<std::pair<float, int>, kTopK> top{};
  for (auto &entry : top) {
    entry = {std::numeric_limits<float>::lowest(), -1};
  }
  for (int i = 0; i < vocab_size; ++i) {
    const float value = logits[i];
    for (std::size_t slot = 0; slot < kTopK; ++slot) {
      if (value > top[slot].first) {
        for (std::size_t shift = kTopK - 1; shift > slot; --shift) {
          top[shift] = top[shift - 1];
        }
        top[slot] = {value, i};
        break;
      }
    }
  }
  std::string payload;
  for (std::size_t i = 0; i < kTopK; ++i) {
    if (top[i].second < 0) {
      continue;
    }
    if (!payload.empty()) {
      payload += " ";
    }
    payload += "[" + std::to_string(top[i].second) +
               "]=" + std::to_string(top[i].first);
  }
  const std::string client_prefix =
      client_request_id.empty()
          ? std::string()
          : "client_request_id=" + std::string(client_request_id) + ", ";
  log::Info("llama_backend",
            "debug_logits[" + std::string(stage) + "]: " + client_prefix +
                "request_id=" + std::to_string(request_id) +
                ", sequence_id=" + std::to_string(sequence_id) +
                ", sequence_generation=" + std::to_string(sequence_generation) +
                ", n_past=" + std::to_string(n_past) + " top-5: " + payload);
}

void LlamaBackendAcquire() {
  std::lock_guard<std::mutex> lock(g_llama_init_mutex);
  if (g_llama_init_refcount++ == 0) {
    llama_backend_init();
  }
}

void LlamaBackendRelease() {
  std::lock_guard<std::mutex> lock(g_llama_init_mutex);
  if (--g_llama_init_refcount == 0) {
    llama_backend_free();
  }
}
} // namespace

LlamaCppBackend::LlamaCppBackend() : LlamaCppBackend(true) {}

LlamaCppBackend::LlamaCppBackend(bool acquire_backend)
    : llama_backend_acquired_(acquire_backend) {
  if (llama_backend_acquired_) {
    LlamaBackendAcquire();
  }
}

LlamaCppBackend::~LlamaCppBackend() {
  TeardownSamplerImpl();
#ifdef INFERFLUX_HAS_MTMD
  if (mtmd_ctx_) {
    mtmd_free(mtmd_ctx_);
    mtmd_ctx_ = nullptr;
  }
#endif
  if (embed_ctx_ != nullptr) {
    llama_free(embed_ctx_);
    embed_ctx_ = nullptr;
  }
  if (embed_batch_ctx_ != nullptr) {
    llama_free(embed_batch_ctx_);
    embed_batch_ctx_ = nullptr;
  }
  if (context_ != nullptr) {
    llama_free(context_);
    context_ = nullptr;
  }
  if (model_ != nullptr) {
    llama_model_free(model_);
    model_ = nullptr;
  }
  vocab_ = nullptr;
  if (llama_backend_acquired_) {
    LlamaBackendRelease();
  }
}

DevicePlacement LlamaCppBackend::Placement() const {
  BackendStateLock lock(backend_state_mutex_);
  return placement_;
}

BackendCapabilities LlamaCppBackend::ReportCapabilities() const {
  BackendStateLock lock(backend_state_mutex_);
  BackendCapabilities capabilities;
  // Encoder-only GGUFs (for example BGE/BERT) cannot execute generation.
  capabilities.supports_generation =
      !model_ || LlamaModelSupportsGeneration(model_);
  return capabilities;
}
std::string LlamaCppBackend::LoadError() const {
  BackendStateLock lock(backend_state_mutex_);
  return load_error_;
}

std::string
LlamaCppBackend::EmbeddingLoadError(const LlamaBackendConfig &config) const {
  BackendStateLock lock(backend_state_mutex_);
  if (!EmbeddingBatchGeometry::Resolve(config.embedding_batch_size))
    return "embedding_batch_size must be between 1 and 32";
  if (model_ && (config_.embedding_batch_size || config.embedding_batch_size))
    return "embedding geometry reload requires a fresh backend";
  return {};
}

bool LlamaCppBackend::LoadModel(const std::filesystem::path &model_path,
                                const LlamaBackendConfig &config) {
  BackendStateLock lock(backend_state_mutex_);
  if (const auto error = EmbeddingLoadError(config); !error.empty()) {
    load_error_ = error;
    return false;
  }
  test_ready_ = false;
  const auto embedding_geometry =
      EmbeddingBatchGeometry::Resolve(config.embedding_batch_size);
  if (!std::filesystem::exists(model_path)) {
    log::Error("llama_backend",
               "model path does not exist: " + model_path.string());
    return false;
  }
  llama_model_params model_params = llama_model_default_params();
  load_error_.clear();
  placement_ = {};
  placement_.requested = config.device;
  placement_.requested_gpu_layers = config.gpu_layers;
  placement_.context_size = config.ctx_size;
  placement_.max_parallel_sequences = config.max_parallel_sequences;
  placement_.kv_cache_type = config.llama_kv_cache_type;

  model_params.n_gpu_layers = config.gpu_layers == -1
                                  ? std::numeric_limits<int>::max()
                                  : config.gpu_layers;
  std::array<ggml_backend_dev_t, 2> devices{nullptr, nullptr};
  if (!config.device.empty()) {
    devices[0] = ResolveLlamaDevice(config.device, &load_error_);
    if (!devices[0]) {
      log::Error("llama_backend", load_error_);
      return false;
    }
    model_params.devices = devices.data();
    model_params.split_mode = LLAMA_SPLIT_MODE_NONE;
    model_params.main_gpu = 0; // index in the explicitly restricted device list
  } else if (config.gpu_layers == 0) {
    model_params.devices = devices.data(); // empty list: CPU only
  }
  if (config.kv_cache_type_explicit && config.llama_kv_cache_type != "f16" &&
      !config.use_flash_attention) {
    load_error_ = "placement_invalid: quantized KV requires flash attention";
    return false;
  }

  ++checkpoint_epoch_;
  model_ =
      llama_model_load_from_file(model_path.string().c_str(), model_params);
  if (!model_) {
    log::Error("llama_backend",
               "failed to load model from " + model_path.string());
    return false;
  }

  if (!ObserveLlamaWeightPlacement(model_, devices[0], &placement_,
                                   &load_error_)) {
    log::Error("llama_backend", load_error_);
    llama_model_free(model_);
    model_ = nullptr;
    placement_.state = "error";
    return false;
  }

  llama_context_params ctx_params = llama_context_default_params();
  ctx_params.n_ctx = config.ctx_size;
  ConfigureGenerationBatch(ctx_params, config);

  // Wire Flash Attention (§2.7): set llama.cpp context parameter directly.
  // LLAMA_FLASH_ATTN_TYPE_ENABLED lets llama.cpp choose FA on any supported
  // backend (Metal, CUDA); the tile parameter is stored for future FA3 CUDA
  // integration.
  // KV cache element type (both K and V). llama.cpp defaults to f16;
  // q8_0 halves KV memory at a small quality cost, q4_0 quarters it.
  ctx_params.type_k = KvCacheGgmlType(config.llama_kv_cache_type);
  ctx_params.type_v = KvCacheGgmlType(config.llama_kv_cache_type);

  ctx_params.flash_attn_type = config.use_flash_attention
                                   ? LLAMA_FLASH_ATTN_TYPE_ENABLED
                                   : LLAMA_FLASH_ATTN_TYPE_DISABLED;
  if (config.use_flash_attention) {
    log::Info("llama_backend", "FlashAttention enabled (tile=" +
                                   std::to_string(config.flash_attention_tile) +
                                   ")");
  }

  context_ = llama_init_from_model(model_, ctx_params);
  if (!context_) {
    log::Error("llama_backend", "failed to create context");
    llama_model_free(model_);
    model_ = nullptr;
    placement_.state = "error";
    return false;
  }
  vocab_ = llama_model_get_vocab(model_);
  if (!vocab_) {
    log::Error("llama_backend", "failed to obtain vocabulary");
    return false;
  }
  n_vocab_ = llama_vocab_n_tokens(vocab_);
  placement_.context_size = static_cast<int>(llama_n_ctx(context_));
  placement_.max_parallel_sequences =
      static_cast<int>(llama_n_seq_max(context_));
  if (!config.device_explicit)
    placement_.requested.clear();
  config_ = config;
  embedding_batch_geometry_ = *embedding_geometry;
  if (config.embedding_batch_size)
    placement_.embedding_batch = embedding_batch_geometry_;

  // Scheduler admission reads each backend's SequenceCapacity(), rather than
  // overwriting a process-global CUDA metric with the last llama model loaded.

  // §P1f: Initialize Expert Parallel dispatcher.
  if (IsMoE()) {
    int n_experts = ExpertCount();
    auto &pc = ParallelContext::Get();
    if (pc.IsInitialized() && pc.WorldSize() > 1) {
      ep_dispatch_ = std::make_shared<DistributedEPDispatch>(
          pc.Rank(), pc.WorldSize(), n_experts);
    } else {
      ep_dispatch_ = std::make_shared<LocalEPDispatch>(n_experts);
    }
  }

  return true;
}

int LlamaCppBackend::TokenCount(const std::string &text) const {
  auto tokens = Tokenize(text, /*add_bos=*/false);
  return static_cast<int>(tokens.size());
}

std::vector<int>
LlamaCppBackend::TokenizeForCache(const std::string &prompt) const {
  // Returns the BPE token sequence (with BOS) for use in the KV prefix store.
  // Returns empty when no model is loaded so the caller can skip prefix reuse.
  return Tokenize(prompt, /*add_bos=*/true);
}

std::vector<int> LlamaCppBackend::Tokenize(const std::string &prompt,
                                           bool add_bos) const {
  if (!model_) {
    return {};
  }
  if (!vocab_) {
    return {};
  }
  std::vector<llama_token> tokens;
  tokens.resize(prompt.size() + 8);
  int32_t prompt_len = 0;
  int32_t token_capacity = 0;
  if (!SizeToInt32(prompt.size(), &prompt_len) ||
      !SizeToInt32(tokens.size(), &token_capacity)) {
    log::Error("llama_backend", "Prompt/token capacity exceeds int32 range");
    return {};
  }
  int n = llama_tokenize(vocab_, prompt.c_str(), prompt_len, tokens.data(),
                         token_capacity, add_bos, true);
  if (n < 0) {
    tokens.resize(static_cast<std::size_t>(-n));
    if (!SizeToInt32(tokens.size(), &token_capacity)) {
      log::Error("llama_backend", "Token capacity exceeds int32 range");
      return {};
    }
    n = llama_tokenize(vocab_, prompt.c_str(), prompt_len, tokens.data(),
                       token_capacity, add_bos, true);
  }
  tokens.resize(n);
  return {tokens.begin(), tokens.end()};
}

void LlamaCppBackend::SetupSampler(const std::string &grammar,
                                   const std::string &root,
                                   const SamplingParams &sp) {
  BackendStateLock lock(backend_state_mutex_);
  log::Debug("llama_backend",
             "SetupSampler: grammar_bytes=" + std::to_string(grammar.size()) +
                 " root='" + root + "'");
  TeardownSampler();
  if (!vocab_) {
    return;
  }
  auto params = llama_sampler_chain_default_params();
  auto *chain = llama_sampler_chain_init(params);

  // Grammar constraint (if provided).
  if (!grammar.empty()) {
    auto *grammar_sampler =
        llama_sampler_init_grammar(vocab_, grammar.c_str(), root.c_str());
    if (grammar_sampler == nullptr) {
      // llama_sampler_init_grammar returns NULL when grammar_str fails to
      // parse; falling through would sample unconstrained while the request
      // still reports structured output, so surface it.
      log::Error("llama_backend", "grammar parse failed (root='" + root +
                                      "', " + std::to_string(grammar.size()) +
                                      " bytes); sampling unconstrained");
    } else {
      llama_sampler_chain_add(chain, grammar_sampler);
      log::Debug("llama_backend", "grammar attached (root='" + root + "', " +
                                      std::to_string(grammar.size()) +
                                      " bytes): " + grammar);
    }
  }

  // Repetition / frequency / presence penalties.
  bool has_penalties =
      (sp.frequency_penalty != 0.0f || sp.presence_penalty != 0.0f ||
       sp.repetition_penalty != 1.0f);
  if (has_penalties) {
    llama_sampler_chain_add(
        chain, llama_sampler_init_penalties(
                   n_vocab_, sp.penalty_last_n, sp.repetition_penalty,
                   sp.frequency_penalty, sp.presence_penalty));
  }

  // Logit bias: bias specific tokens.
  if (!sp.logit_bias.empty()) {
    std::vector<llama_logit_bias> llama_logit_biases;
    llama_logit_biases.reserve(sp.logit_bias.size());
    for (const auto &[token_id, bias] : sp.logit_bias) {
      llama_logit_biases.push_back({static_cast<llama_token>(token_id), bias});
    }
    llama_sampler_chain_add(
        chain, llama_sampler_init_logit_bias(llama_vocab_n_tokens(vocab_),
                                             llama_logit_biases.size(),
                                             llama_logit_biases.data()));
  }

  // Top-K filtering.
  if (sp.top_k > 0) {
    llama_sampler_chain_add(chain, llama_sampler_init_top_k(sp.top_k));
  }

  // Min-P filtering.
  if (sp.min_p > 0.0f) {
    llama_sampler_chain_add(chain, llama_sampler_init_min_p(sp.min_p, 1));
  }

  // Top-P (nucleus) filtering.
  if (sp.top_p < 1.0f) {
    llama_sampler_chain_add(chain, llama_sampler_init_top_p(sp.top_p, 1));
  }

  // Terminal: greedy when temperature <= 0, stochastic otherwise.
  if (sp.temperature <= 0.0f) {
    llama_sampler_chain_add(chain, llama_sampler_init_greedy());
  } else {
    llama_sampler_chain_add(chain, llama_sampler_init_temp(sp.temperature));
    llama_sampler_chain_add(chain, llama_sampler_init_dist(sp.seed));
  }

  active_sampler_ = chain;
}

void LlamaCppBackend::TeardownSampler() {
  BackendStateLock lock(backend_state_mutex_);
  TeardownSamplerImpl();
}

void LlamaCppBackend::TeardownSamplerImpl() {
  if (active_sampler_) {
    llama_sampler_free(active_sampler_);
    active_sampler_ = nullptr;
  }
}

std::string LlamaCppBackend::TokenToString(int token) const {
  if (!vocab_) {
    return {};
  }
  std::string buf;
  buf.resize(16);
  int32_t buf_capacity = 0;
  if (!SizeToInt32(buf.size(), &buf_capacity)) {
    return {};
  }
  int written =
      llama_token_to_piece(vocab_, token, buf.data(), buf_capacity, 0, false);
  if (written < 0) {
    buf.resize(static_cast<std::size_t>(-written));
    if (!SizeToInt32(buf.size(), &buf_capacity)) {
      return {};
    }
    if (llama_token_to_piece(vocab_, token, buf.data(), buf_capacity, 0,
                             false) < 0) {
      return {};
    }
  } else {
    buf.resize(static_cast<std::size_t>(written));
  }
  return buf;
}

bool LlamaCppBackend::IsTerminalGeneratedToken(int token) const {
  if (token < 0 || !vocab_) {
    return token < 0;
  }
  return llama_vocab_is_eog(vocab_, static_cast<llama_token>(token));
}

std::string LlamaCppBackend::Generate(
    const std::string &prompt, int max_tokens,
    const std::function<bool(const std::string &, const TokenLogprob *)>
        &on_chunk,
    const std::function<bool()> &should_stop, int logprob_top_n,
    std::vector<TokenLogprob> *out_logprobs,
    const std::vector<std::string> &stop_seqs, int *out_generated_tokens) {
  if (out_generated_tokens)
    *out_generated_tokens = 0;
  BackendStateLock lock(backend_state_mutex_);
  log::Debug("llama_backend",
             "Generate() called: prompt_len=" + std::to_string(prompt.size()) +
                 ", max_tokens=" + std::to_string(max_tokens));

  if (!IsReady()) {
    log::Error("llama_backend", "Generate() called but backend not ready");
    return {};
  }

  auto tokenization_start = std::chrono::high_resolution_clock::now();
  auto prompt_tokens = Tokenize(prompt, true);
  auto tokenization_end = std::chrono::high_resolution_clock::now();
  auto tokenization_ms = std::chrono::duration<float, std::milli>(
                             tokenization_end - tokenization_start)
                             .count();

  log::Debug("llama_backend",
             "Tokenization complete: " + std::to_string(prompt_tokens.size()) +
                 " tokens in " + std::to_string(tokenization_ms) + "ms");

  if (prompt_tokens.empty()) {
    log::Warn("llama_backend", "Tokenization returned empty tokens");
    return {};
  }

  // Generate() always uses sequence 0; clear it so each request starts with a
  // consistent KV position baseline.
  llama_memory_seq_rm(llama_get_memory(context_), 0, -1, -1);
  log::Debug("llama_backend", "KV cache cleared for sequence 0");

  const int32_t token_cap = static_cast<int32_t>(
      EffectiveBatchTokenCap(context_, config_.batch_size));
  log::Debug("llama_backend", "Batch token cap: " + std::to_string(token_cap));

  llama_batch batch = llama_batch_init(token_cap, 0, 1);
  llama_pos position = 0;

  // Process prompt tokens in batches
  auto prefill_start = std::chrono::high_resolution_clock::now();
  int batch_count = 0;
  for (std::size_t start = 0; start < prompt_tokens.size();
       start += static_cast<std::size_t>(token_cap)) {
    std::size_t end = std::min(prompt_tokens.size(),
                               start + static_cast<std::size_t>(token_cap));
    log::Debug("llama_backend", "Processing prompt batch " +
                                    std::to_string(batch_count) + ": tokens [" +
                                    std::to_string(start) + "-" +
                                    std::to_string(end) + "]");

    for (std::size_t i = start; i < end; ++i) {
      BatchAdd(batch,
               {prompt_tokens[i], position++, i == prompt_tokens.size() - 1});
    }

    log::Debug("llama_backend", "Calling llama_decode for prompt batch " +
                                    std::to_string(batch_count) + " (" +
                                    std::to_string(end - start) + " tokens)");
    auto decode_start = std::chrono::high_resolution_clock::now();

    if (llama_decode(context_, batch) != 0) {
      log::Error("llama_backend", "llama_decode failed for prompt");
      llama_batch_free(batch);
      return {};
    }

    auto decode_end = std::chrono::high_resolution_clock::now();
    auto decode_ms =
        std::chrono::duration<float, std::milli>(decode_end - decode_start)
            .count();
    log::Debug("llama_backend", "llama_decode completed for batch " +
                                    std::to_string(batch_count) + " in " +
                                    std::to_string(decode_ms) + "ms");

    BatchClear(batch);
    batch_count++;
  }

  auto prefill_end = std::chrono::high_resolution_clock::now();
  auto prefill_ms =
      std::chrono::duration<float, std::milli>(prefill_end - prefill_start)
          .count();
  const float prefill_per_token_ms =
      prefill_ms / static_cast<float>(prompt_tokens.size());
  log::Info("llama_backend",
            "Prefill complete: " + std::to_string(prompt_tokens.size()) +
                " tokens in " + std::to_string(prefill_ms) + "ms (" +
                std::to_string(prefill_per_token_ms) + "ms/token)");

  std::string output;
  int tokens_remaining = std::max(max_tokens, 1);

  log::Debug("llama_backend", "Starting generation loop: max_tokens=" +
                                  std::to_string(tokens_remaining));

  auto generation_start = std::chrono::high_resolution_clock::now();
  int generated_count = 0;

  while (tokens_remaining-- > 0) {
    if (should_stop && should_stop()) {
      log::Debug("llama_backend", "Generation stopped by should_stop callback");
      break;
    }

    LogTopLogits("generate", llama_get_logits(context_), n_vocab_, -1, "", 0, 0,
                 static_cast<int>(position));
    auto sample_start = std::chrono::high_resolution_clock::now();
    int token = llama_sampler_sample(active_sampler_, context_, -1);
    auto sample_end = std::chrono::high_resolution_clock::now();
    auto sample_ms =
        std::chrono::duration<float, std::milli>(sample_end - sample_start)
            .count();

    if (IsTerminalGeneratedToken(token)) {
      log::Debug("llama_backend", "EOS token received at position " +
                                      std::to_string(generated_count));
      break;
    }

    std::string piece = TokenToString(token);
    LogTokenTrace("generate", -1, 0, "", 0, static_cast<int>(position), token,
                  piece);
    // Collect logprob before the next llama_decode invalidates the logits ptr.
    if (out_logprobs) {
      out_logprobs->push_back(CollectLogprob(token, piece, logprob_top_n));
    }
    output += piece;
    const int emitted_index = generated_count;
    generated_count++;

    if (emitted_index == 0 || emitted_index % 10 == 0) {
      log::Debug("llama_backend",
                 "Generated token " + std::to_string(emitted_index) +
                     ": sample_ms=" + std::to_string(sample_ms) +
                     ", output_len=" + std::to_string(output.size()));
    }

    // Check stop sequences: trim output and compute the streaming-safe portion.
    std::string emit_piece;
    bool stop_triggered = ApplyStop(piece, output, stop_seqs, &emit_piece);
    if (on_chunk && !emit_piece.empty()) {
      const TokenLogprob *lp_ptr = (out_logprobs && !out_logprobs->empty())
                                       ? &out_logprobs->back()
                                       : nullptr;
      if (!on_chunk(emit_piece, lp_ptr)) {
        log::Debug("llama_backend", "Generation stopped by on_chunk callback");
        break;
      }
    }
    if (stop_triggered) {
      log::Debug("llama_backend", "Stop sequence triggered at token " +
                                      std::to_string(generated_count));
      break;
    }
    if (should_stop && should_stop()) {
      log::Debug("llama_backend",
                 "Generation stopped by should_stop callback (post-chunk)");
      break;
    }
    if (tokens_remaining <= 0) {
      break;
    }
    // Context-window management: sliding-window KV eviction when the next
    // token would exceed n_ctx.  We discard the oldest half of the KV cache
    // and shift the remaining positions so generation can continue.
    {
      // Per-sequence capacity is n_ctx_seq (llama_n_ctx is the KV pool total
      // across all slot sequences); overflowing n_ctx_seq is what makes
      // llama_decode fail.
      llama_pos n_ctx = static_cast<llama_pos>(llama_n_ctx_seq(context_));
      if (position >= n_ctx - 1 && n_ctx > 1) {
        llama_pos keep = n_ctx / 2;
        llama_pos discard = position - keep + 1;
        if (discard > 0) {
          log::Debug("llama_backend",
                     "Sliding window KV eviction: discarding " +
                         std::to_string(discard) + " positions, keeping " +
                         std::to_string(keep));
          llama_memory_seq_rm(llama_get_memory(context_), 0, 0, discard);
          llama_memory_seq_add(llama_get_memory(context_), 0, discard,
                               static_cast<llama_pos>(-1), -discard);
          position -= discard;
        }
      }
    }
    BatchAdd(batch, {token, position++, true});

    auto decode_start = std::chrono::high_resolution_clock::now();
    if (llama_decode(context_, batch) != 0) {
      log::Error("llama_backend",
                 "llama_decode failed while generating at token " +
                     std::to_string(generated_count));
      break;
    }
    auto decode_end = std::chrono::high_resolution_clock::now();
    auto decode_ms =
        std::chrono::duration<float, std::milli>(decode_end - decode_start)
            .count();

    if (generated_count == 0 || generated_count % 10 == 0) {
      log::Debug("llama_backend", "llama_decode for generated token: " +
                                      std::to_string(decode_ms) + "ms");
    }

    BatchClear(batch);
  }

  auto generation_end = std::chrono::high_resolution_clock::now();
  auto generation_ms = std::chrono::duration<float, std::milli>(
                           generation_end - generation_start)
                           .count();
  const float generation_token_count =
      static_cast<float>(std::max(1, generated_count));
  log::Info("llama_backend",
            "Generation complete: " + std::to_string(generated_count) +
                " tokens in " + std::to_string(generation_ms) + "ms (" +
                std::to_string(generation_ms / generation_token_count) +
                "ms/token)");

  llama_batch_free(batch);

  // Capture GGML-native timing (t_p_eval_ms = prefill, t_eval_ms = decode).
  if (context_) {
    auto raw = llama_perf_context(context_);
    last_perf_ = {raw.t_p_eval_ms, raw.t_eval_ms, raw.n_p_eval, raw.n_eval};
    llama_perf_context_reset(context_);
  }

  if (out_generated_tokens)
    *out_generated_tokens = generated_count;
  return output;
}

bool LlamaCppBackend::LoadMmproj(const std::filesystem::path &mmproj_path) {
  BackendStateLock lock(backend_state_mutex_);
#ifdef INFERFLUX_HAS_MTMD
  if (!model_) {
    log::Error("llama_backend", "LoadMmproj: text model must be loaded first");
    return false;
  }
  if (mtmd_ctx_) {
    mtmd_free(mtmd_ctx_);
    mtmd_ctx_ = nullptr;
    vision_ready_ = false;
  }
  auto params = mtmd_context_params_default();
  params.use_gpu = (config_.gpu_layers > 0);
  params.n_threads = 4;
  params.print_timings = false;
  params.warmup = false;
  mtmd_ctx_ = mtmd_init_from_file(mmproj_path.string().c_str(), model_, params);
  if (!mtmd_ctx_) {
    log::Error("llama_backend",
               "failed to load mmproj from " + mmproj_path.string());
    return false;
  }
  vision_ready_ = mtmd_support_vision(mtmd_ctx_);
  log::Info("llama_backend", "mmproj loaded from " + mmproj_path.string() +
                                 " (vision=" + std::to_string(vision_ready_) +
                                 ")");
  return vision_ready_;
#else
  (void)mmproj_path;
  log::Error("llama_backend", "ENABLE_MTMD=OFF; vision support unavailable");
  return false;
#endif
}

#ifdef INFERFLUX_HAS_MTMD
mtmd::bitmap DecodeImageBitmap(const mtmd_context *context,
                               const DecodedImage &image) {
  if (image.raw_bytes.empty())
    return {};
  const auto decoded = mtmd_helper_bitmap_init_from_buf(
      context, image.raw_bytes.data(), image.raw_bytes.size(),
      /*placeholder=*/false, mtmd_helper_init_opt_default());
  // The generic decoder can also return a separately owned video context.
  mtmd_helper::video_ptr video(decoded.video_ctx);
  mtmd::bitmap bitmap(decoded.bitmap);
  if (!bitmap.ptr || video || mtmd_bitmap_is_audio(bitmap.ptr.get()))
    return {};
  if (!image.image_id.empty())
    bitmap.set_id(image.image_id.c_str());
  return bitmap;
}
#endif

std::string LlamaCppBackend::GenerateWithImages(
    const std::string &prompt, const std::vector<DecodedImage> &images,
    int max_tokens,
    const std::function<bool(const std::string &, const TokenLogprob *)>
        &on_chunk,
    const std::function<bool()> &should_stop,
    const std::vector<std::string> &stop_seqs) {
  BackendStateLock lock(backend_state_mutex_);
#ifdef INFERFLUX_HAS_MTMD
  if (!IsReady() || !vision_ready_ || !mtmd_ctx_ || images.empty()) {
    return Generate(prompt, max_tokens, on_chunk, should_stop, 0, nullptr,
                    stop_seqs);
  }

  // Build bitmap list from raw image bytes.
  mtmd::bitmaps bitmaps;
  bitmaps.entries.reserve(images.size());
  for (const auto &img : images) {
    if (img.raw_bytes.empty())
      continue;
    auto bitmap = DecodeImageBitmap(mtmd_ctx_, img);
    if (!bitmap.ptr) {
      log::Error("llama_backend",
                 "failed to decode image bitmap; falling back to text-only");
      return Generate(prompt, max_tokens, on_chunk, should_stop, 0, nullptr,
                      stop_seqs);
    }
    bitmaps.entries.push_back(std::move(bitmap));
  }

  if (bitmaps.entries.empty()) {
    return Generate(prompt, max_tokens, on_chunk, should_stop, 0, nullptr,
                    stop_seqs);
  }

  // Tokenize prompt + image bitmaps into interleaved chunks.
  auto *chunks = mtmd_input_chunks_init();
  mtmd_input_text input_text;
  input_text.text = prompt.c_str();
  input_text.add_special = true;
  input_text.parse_special = true;
  const auto pointers = bitmaps.c_ptr();
  int32_t rc = mtmd_tokenize(mtmd_ctx_, chunks, &input_text, pointers.data(),
                             pointers.size());
  bitmaps.entries.clear();
  if (rc != 0) {
    log::Error("llama_backend", "mtmd_tokenize failed (rc=" +
                                    std::to_string(rc) + "); falling back");
    mtmd_input_chunks_free(chunks);
    return Generate(prompt, max_tokens, on_chunk, should_stop, 0, nullptr,
                    stop_seqs);
  }

  // As in Generate(), this request starts at position zero on sequence 0.
  llama_memory_seq_rm(llama_get_memory(context_), 0, -1, -1);
  llama_pos n_past = 0;
  const int32_t token_cap = static_cast<int32_t>(
      EffectiveBatchTokenCap(context_, config_.batch_size));
  rc =
      mtmd_helper_eval_chunks(mtmd_ctx_, context_, chunks, n_past, 0, token_cap,
                              /*logits_last=*/true, &n_past);
  mtmd_input_chunks_free(chunks);
  if (rc != 0) {
    log::Error("llama_backend", "mtmd_helper_eval_chunks failed (rc=" +
                                    std::to_string(rc) + ")");
    return {};
  }

  // The decode loop submits one token at a time after image prefill.
  llama_batch batch = llama_batch_init(1, 0, 1);

  std::string output;
  int tokens_remaining = std::max(max_tokens, 1);

  while (tokens_remaining-- > 0) {
    if (should_stop && should_stop())
      break;
    int token = llama_sampler_sample(active_sampler_, context_, -1);
    if (IsTerminalGeneratedToken(token))
      break;
    std::string piece = TokenToString(token);
    output += piece;
    std::string emit_piece;
    bool stop_triggered = ApplyStop(piece, output, stop_seqs, &emit_piece);
    if (on_chunk && !emit_piece.empty() && !on_chunk(emit_piece, nullptr))
      break;
    if (stop_triggered)
      break;
    if (should_stop && should_stop())
      break;
    BatchAdd(batch, {token, n_past++, true});
    if (llama_decode(context_, batch) != 0) {
      log::Error("llama_backend", "llama_decode failed (vision decode loop)");
      break;
    }
    BatchClear(batch);
  }

  llama_batch_free(batch);
  return output;
#else
  (void)images;
  return Generate(prompt, max_tokens, on_chunk, should_stop, 0, nullptr,
                  stop_seqs);
#endif
}

LlamaCppBackend::PrefillResult
LlamaCppBackend::Prefill(const std::string &prompt, int sequence_id) {
  BackendStateLock lock(backend_state_mutex_);
  if (!context_ || !vocab_) {
    return {};
  }
  auto prompt_tokens = Tokenize(prompt, /*add_bos=*/true);
  if (prompt_tokens.empty()) {
    return {};
  }
  // Clear any previous KV state for this sequence slot before filling it.
  llama_memory_seq_rm(llama_get_memory(context_),
                      static_cast<llama_seq_id>(sequence_id), -1, -1);

  const int32_t token_cap = static_cast<int32_t>(
      EffectiveBatchTokenCap(context_, config_.batch_size));
  llama_batch batch = llama_batch_init(token_cap, 0, 1);
  for (std::size_t start = 0; start < prompt_tokens.size();
       start += static_cast<std::size_t>(token_cap)) {
    std::size_t end = std::min(prompt_tokens.size(),
                               start + static_cast<std::size_t>(token_cap));
    for (std::size_t i = start; i < end; ++i) {
      BatchAddSeq(batch, context_,
                  {prompt_tokens[i], static_cast<llama_pos>(i),
                   static_cast<llama_seq_id>(sequence_id),
                   /*logits=*/i == prompt_tokens.size() - 1});
    }
    if (llama_decode(context_, batch) != 0) {
      log::Error("llama_backend", "Prefill: llama_decode failed for seq " +
                                      std::to_string(sequence_id));
      llama_batch_free(batch);
      return {};
    }
    BatchClear(batch);
  }
  // Sample the first output token while the logit buffer is fresh.
  // This must happen before any subsequent Prefill() call, which would
  // overwrite the buffer and cause a logit-buffer race in multi-seq batches.
  // Greedy sampling is used here (not per-request params) because
  // active_sampler_ is set up by SamplerScope in batch_executor only for the
  // Decode() phase.
  PrefillResult result;
  result.n_past = static_cast<int>(prompt_tokens.size());
  result.ok = true;
  {
    const float *logits = llama_get_logits(context_);
    int first_tok = -1;
    if (logits) {
      LogTopLogits("prefill", logits, n_vocab_, -1, "", sequence_id, 0,
                   static_cast<int>(prompt_tokens.size()) - 1);
      auto max_it = std::max_element(logits, logits + n_vocab_);
      first_tok = static_cast<int>(std::distance(logits, max_it));
    }
    if (!IsTerminalGeneratedToken(first_tok)) {
      result.first_token = first_tok;
      result.first_piece = TokenToString(first_tok);
      LogTokenTrace("prefill", -1, sequence_id, "", 0, result.n_past, first_tok,
                    result.first_piece);
    }
  }
  llama_batch_free(batch);
  return result;
}

uint64_t LlamaCppBackend::PromptCheckpointEpoch() const {
  BackendStateLock lock(backend_state_mutex_);
  return checkpoint_epoch_;
}

bool LlamaCppBackend::RequiresPromptCheckpoint() const {
  BackendStateLock lock(backend_state_mutex_);
  return model_ &&
         (llama_model_is_hybrid(model_) || llama_model_is_recurrent(model_));
}

bool LlamaCppBackend::SupportsInPlacePrefixReuse() const {
  BackendStateLock lock(backend_state_mutex_);
  // Sliding windows may already have discarded positions needed to replay.
  return context_ && model_ && llama_model_n_swa(model_) == 0 &&
         !RequiresPromptCheckpoint();
}

std::size_t LlamaCppBackend::PromptCheckpointSize(int sequence_id,
                                                  int tokens) const {
  BackendStateLock lock(backend_state_mutex_);
  if (!context_ || tokens <= 0 ||
      llama_memory_seq_pos_max(llama_get_memory(context_), sequence_id) !=
          tokens - 1)
    return 0;
  return llama_state_seq_get_size(context_, sequence_id);
}

bool LlamaCppBackend::WritePromptCheckpoint(int sequence_id, uint8_t *data,
                                            std::size_t size) {
  BackendStateLock lock(backend_state_mutex_);
  return context_ && data && size &&
         llama_state_seq_get_data(context_, data, size, sequence_id) == size;
}

bool LlamaCppBackend::ReadPromptCheckpoint(int sequence_id, const uint8_t *data,
                                           std::size_t size, int tokens) {
  BackendStateLock lock(backend_state_mutex_);
  return context_ && data && size && tokens > 0 &&
         llama_state_seq_set_data(context_, data, size, sequence_id) == size &&
         llama_memory_seq_pos_max(llama_get_memory(context_), sequence_id) ==
             tokens - 1;
}

bool LlamaCppBackend::CopySequencePrefix(int src_seq, int dst_seq,
                                         int n_tokens) {
  BackendStateLock lock(backend_state_mutex_);
  if (!context_)
    return false;
  // Clear dst slot first so no stale KV cells survive from a previous request.
  llama_memory_seq_rm(llama_get_memory(context_),
                      static_cast<llama_seq_id>(dst_seq), -1, -1);
  if (n_tokens <= 0) {
    return true;
  }
  // Partial seq_cp can assert on cross-stream KV layouts; copy full source KV
  // state first, then trim the destination to [0, n_tokens) via seq_rm.
  llama_memory_seq_cp(llama_get_memory(context_),
                      static_cast<llama_seq_id>(src_seq),
                      static_cast<llama_seq_id>(dst_seq),
                      static_cast<llama_pos>(0), static_cast<llama_pos>(-1));
  // Hybrid/recurrent memory cannot partially erase a suffix that includes its
  // final cell: the trim can fail, leaving the stale source tail resident.
  // Full-clear and report so the caller falls back to a full prefill.
  if (!llama_memory_seq_rm(
          llama_get_memory(context_), static_cast<llama_seq_id>(dst_seq),
          static_cast<llama_pos>(n_tokens), static_cast<llama_pos>(-1))) {
    log::Warn("llama_backend",
              "CopySequencePrefix trim failed (hybrid memory); seq " +
                  std::to_string(dst_seq) +
                  " cleared for full-prefill fallback");
    llama_memory_seq_rm(llama_get_memory(context_),
                        static_cast<llama_seq_id>(dst_seq), -1, -1);
    return false;
  }
  return true;
}

// Legacy API shape retained for backend compatibility.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
LlamaCppBackend::PrefillResult
LlamaCppBackend::PrefillPartial(const std::string &prompt, int sequence_id,
                                int n_past_start) {
  BackendStateLock lock(backend_state_mutex_);
  if (!context_ || !vocab_)
    return {};
  auto prompt_tokens = Tokenize(prompt, /*add_bos=*/true);
  if (prompt_tokens.empty())
    return {};
  int n_total = static_cast<int>(prompt_tokens.size());
  if (n_past_start >= n_total) {
    // Prefix covers the entire prompt; no suffix tokens to evaluate and no
    // fresh logits from which to sample first_token.
    PrefillResult r;
    r.ok = true;
    r.n_past = n_total;
    return r;
  }
  const int32_t token_cap = static_cast<int32_t>(
      EffectiveBatchTokenCap(context_, config_.batch_size));
  llama_batch batch = llama_batch_init(token_cap, 0, 1);
  for (int start = n_past_start; start < n_total; start += token_cap) {
    int end = std::min(n_total, start + token_cap);
    for (int i = start; i < end; ++i) {
      BatchAddSeq(batch, context_,
                  {prompt_tokens[static_cast<std::size_t>(i)],
                   static_cast<llama_pos>(i),
                   static_cast<llama_seq_id>(sequence_id),
                   /*logits=*/i == n_total - 1});
    }
    if (llama_decode(context_, batch) != 0) {
      log::Error("llama_backend", "PrefillPartial: llama_decode failed seq " +
                                      std::to_string(sequence_id));
      llama_batch_free(batch);
      return {};
    }
    BatchClear(batch);
  }
  PrefillResult result;
  result.n_past = n_total;
  result.ok = true;
  {
    const float *logits = llama_get_logits(context_);
    int first_tok = -1;
    if (logits) {
      LogTopLogits("prefill_partial", logits, n_vocab_, -1, "", sequence_id, 0,
                   n_total - 1);
      auto max_it = std::max_element(logits, logits + n_vocab_);
      first_tok = static_cast<int>(std::distance(logits, max_it));
    }
    if (!IsTerminalGeneratedToken(first_tok)) {
      result.first_token = first_tok;
      result.first_piece = TokenToString(first_tok);
      LogTokenTrace("prefill_partial", -1, sequence_id, "", 0, result.n_past,
                    first_tok, result.first_piece);
    }
  }
  llama_batch_free(batch);
  return result;
}

std::string LlamaCppBackend::Decode(
    int n_past, int sequence_id, int max_tokens,
    const std::function<bool(const std::string &, const TokenLogprob *)>
        &on_chunk,
    const std::function<bool()> &should_stop, int logprob_top_n,
    std::vector<TokenLogprob> *out_logprobs, int first_token,
    const std::vector<std::string> &stop_seqs, int *out_generated_tokens) {
  if (out_generated_tokens)
    *out_generated_tokens = 0;
  BackendStateLock lock(backend_state_mutex_);
  if (!context_ || !vocab_ || n_past < 0) {
    return {};
  }
  int32_t batch_cap = std::max<int32_t>(config_.batch_size, max_tokens + 1);
  llama_batch batch = llama_batch_init(batch_cap, 0, 1);
  llama_pos position = static_cast<llama_pos>(n_past);

  std::string output;
  int tokens_remaining = std::max(max_tokens, 1);

  // If a first token was pre-sampled by Prefill() (to avoid the logit-buffer
  // race in multi-sequence prefill), emit and feed it before the loop.
  if (!IsTerminalGeneratedToken(first_token) && tokens_remaining > 0) {
    std::string piece = TokenToString(first_token);
    LogTokenTrace("decode_seed", -1, sequence_id, "", 0,
                  static_cast<int>(position), first_token, piece);
    if (out_logprobs) {
      out_logprobs->push_back(
          CollectLogprob(first_token, piece, logprob_top_n));
    }
    output += piece;
    if (out_generated_tokens)
      ++*out_generated_tokens;
    tokens_remaining--;
    std::string emit_ft;
    bool ft_stop = ApplyStop(piece, output, stop_seqs, &emit_ft);
    if (on_chunk && !emit_ft.empty()) {
      const TokenLogprob *ft_lp = (out_logprobs && !out_logprobs->empty())
                                      ? &out_logprobs->back()
                                      : nullptr;
      if (!on_chunk(emit_ft, ft_lp)) {
        llama_batch_free(batch);
        return output;
      }
    }
    if (ft_stop) {
      llama_batch_free(batch);
      return output;
    }
    if (should_stop && should_stop()) {
      llama_batch_free(batch);
      return output;
    }
    BatchAddSeq(batch, context_,
                {first_token, position++,
                 static_cast<llama_seq_id>(sequence_id), true});
    if (llama_decode(context_, batch) != 0) {
      llama_batch_free(batch);
      return output;
    }
    BatchClear(batch);
  }

  while (tokens_remaining-- > 0) {
    if (should_stop && should_stop())
      break;
    LogTopLogits("decode", llama_get_logits(context_), n_vocab_, -1, "",
                 sequence_id, 0, static_cast<int>(position) - 1);
    int token = llama_sampler_sample(active_sampler_, context_, -1);
    if (IsTerminalGeneratedToken(token))
      break;
    std::string piece = TokenToString(token);
    LogTokenTrace("decode", -1, sequence_id, "", 0, static_cast<int>(position),
                  token, piece);
    if (out_logprobs) {
      out_logprobs->push_back(CollectLogprob(token, piece, logprob_top_n));
    }
    output += piece;
    if (out_generated_tokens)
      ++*out_generated_tokens;
    std::string emit_piece;
    bool stop_triggered = ApplyStop(piece, output, stop_seqs, &emit_piece);
    if (on_chunk && !emit_piece.empty()) {
      const TokenLogprob *lp_ptr = (out_logprobs && !out_logprobs->empty())
                                       ? &out_logprobs->back()
                                       : nullptr;
      if (!on_chunk(emit_piece, lp_ptr))
        break;
    }
    if (stop_triggered)
      break;
    if (should_stop && should_stop())
      break;
    // Context-window management: sliding-window KV eviction (same as
    // Generate(), but scoped to the sequence slot for phased decode).
    {
      // Per-sequence capacity is n_ctx_seq (llama_n_ctx is the KV pool total
      // across all slot sequences); overflowing n_ctx_seq is what makes
      // llama_decode fail.
      llama_pos n_ctx = static_cast<llama_pos>(llama_n_ctx_seq(context_));
      if (position >= n_ctx - 1 && n_ctx > 1) {
        llama_pos keep = n_ctx / 2;
        llama_pos discard = position - keep + 1;
        if (discard > 0) {
          llama_memory_seq_rm(llama_get_memory(context_),
                              static_cast<llama_seq_id>(sequence_id), 0,
                              discard);
          llama_memory_seq_add(llama_get_memory(context_),
                               static_cast<llama_seq_id>(sequence_id), discard,
                               static_cast<llama_pos>(-1), -discard);
          position -= discard;
        }
      }
    }
    BatchAddSeq(
        batch, context_,
        {token, position++, static_cast<llama_seq_id>(sequence_id), true});
    if (llama_decode(context_, batch) != 0) {
      log::Error("llama_backend", "Decode: llama_decode failed for seq " +
                                      std::to_string(sequence_id));
      break;
    }
    BatchClear(batch);
  }

  llama_batch_free(batch);

  // Capture GGML-native timing for Decode phase.
  if (context_) {
    auto raw = llama_perf_context(context_);
    last_perf_ = {raw.t_p_eval_ms, raw.t_eval_ms, raw.n_p_eval, raw.n_eval};
    llama_perf_context_reset(context_);
  }

  return output;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

std::vector<LlamaCppBackend::BatchDecodeOutput>
LlamaCppBackend::BatchDecodeStep(std::vector<BatchDecodeInput> &inputs) {
  BackendStateLock lock(backend_state_mutex_);
  if (!context_ || !vocab_ || inputs.empty()) {
    return {};
  }
  if (inputs.size() > llama_n_seq_max(context_)) {
    log::Error("llama_backend", "BatchDecodeStep: too many output rows");
    return {};
  }
  int n = static_cast<int>(inputs.size());
  llama_batch batch = llama_batch_init(n, 0, 1);

  for (int i = 0; i < n; ++i) {
    auto &inp = inputs[i];
    // Per-sequence context-window eviction (mirrors the logic in Decode()).
    // Per-sequence capacity is n_ctx_seq (llama_n_ctx is the KV pool total
    // across all slot sequences); overflowing n_ctx_seq is what makes
    // llama_decode fail.
    llama_pos n_ctx = static_cast<llama_pos>(llama_n_ctx_seq(context_));
    if (inp.n_past >= static_cast<int>(n_ctx) - 1 && n_ctx > 1) {
      llama_pos keep = n_ctx / 2;
      llama_pos discard = static_cast<llama_pos>(inp.n_past) - keep + 1;
      if (discard > 0) {
        llama_memory_seq_rm(llama_get_memory(context_),
                            static_cast<llama_seq_id>(inp.sequence_id), 0,
                            discard);
        llama_memory_seq_add(llama_get_memory(context_),
                             static_cast<llama_seq_id>(inp.sequence_id),
                             discard, static_cast<llama_pos>(-1), -discard);
        inp.n_past -= static_cast<int>(discard);
      }
    }
    BatchAddSeq(batch, context_,
                {inp.feed_token, static_cast<llama_pos>(inp.n_past),
                 static_cast<llama_seq_id>(inp.sequence_id),
                 /*logits=*/true});
  }

  if (llama_decode(context_, batch) != 0) {
    log::Error("llama_backend", "BatchDecodeStep: llama_decode failed");
    llama_batch_free(batch);
    return {};
  }
  llama_batch_free(batch);

  std::vector<BatchDecodeOutput> results(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) {
    inputs[i].n_past++; // advance position for the next step
    const float *logits = llama_get_logits_ith(context_, i);
    if (!logits) {
      results[static_cast<std::size_t>(i)].token = -1;
      continue;
    }
    LogTopLogits("batch_decode", logits, n_vocab_, -1, "",
                 inputs[i].sequence_id, 0, inputs[i].n_past - 1);
    auto max_it = std::max_element(logits, logits + n_vocab_);
    int tok = static_cast<int>(std::distance(logits, max_it));
    if (IsTerminalGeneratedToken(tok)) {
      results[static_cast<std::size_t>(i)].token = -1;
    } else {
      results[static_cast<std::size_t>(i)].token = tok;
      results[static_cast<std::size_t>(i)].piece = TokenToString(tok);
      LogTokenTrace("batch_decode", -1, inputs[i].sequence_id, "", 0,
                    inputs[i].n_past, tok,
                    results[static_cast<std::size_t>(i)].piece);
    }
  }
  return results;
}

bool LlamaCppBackend::SupportsAsyncUnifiedBatch() const { return false; }

int LlamaCppBackend::UnifiedBatchTokenCapacity() const {
  return EffectiveBatchTokenCap(context_, config_.batch_size);
}

int LlamaCppBackend::SequenceCapacity() const {
  return context_ ? static_cast<int>(llama_n_seq_max(context_)) : 0;
}

int LlamaCppBackend::SequenceContextCapacity() const {
  return context_ ? static_cast<int>(llama_n_ctx_seq(context_)) : 0;
}

LlamaCppBackend::UnifiedBatchHandle LlamaCppBackend::SubmitUnifiedBatchAsync(
    const std::vector<UnifiedBatchInput> &inputs, UnifiedBatchLane /*lane*/) {
  auto outputs = ExecuteUnifiedBatch(inputs);
  std::lock_guard<std::mutex> lock(async_results_mutex_);
  const UnifiedBatchHandle handle = next_async_handle_++;
  async_results_[handle] = std::move(outputs);
  return handle;
}

bool LlamaCppBackend::TryCollectUnifiedBatchAsync(
    UnifiedBatchHandle handle, std::vector<UnifiedBatchOutput> *outputs) {
  if (!outputs || handle == 0) {
    return false;
  }
  std::lock_guard<std::mutex> lock(async_results_mutex_);
  auto it = async_results_.find(handle);
  if (it == async_results_.end()) {
    return false;
  }
  *outputs = std::move(it->second);
  async_results_.erase(it);
  return true;
}

bool LlamaCppBackend::TryGreedyBurstDecodeTokens(
    int sequence_id, int n_past_start, int first_token_id,
    const SamplingParams &sampling, int max_tokens,
    std::vector<BurstDecodeOutput> *outputs, std::string *reason) {
  (void)sequence_id;
  (void)n_past_start;
  (void)first_token_id;
  (void)sampling;
  (void)max_tokens;
  if (outputs) {
    outputs->clear();
  }
  if (reason) {
    *reason = "unsupported";
  }
  return false;
}

std::vector<LlamaCppBackend::UnifiedBatchOutput>
LlamaCppBackend::ExecuteUnifiedBatch(
    const std::vector<UnifiedBatchInput> &inputs) {
  BackendStateLock lock(backend_state_mutex_);
  log::Debug("llama_backend", "ExecuteUnifiedBatch called with " +
                                  std::to_string(inputs.size()) + " inputs");

  if (!context_ || !vocab_ || inputs.empty()) {
    log::Warn("llama_backend",
              "ExecuteUnifiedBatch: context/vocab not ready or inputs empty");
    return {};
  }
  std::vector<UnifiedBatchOutput> results(inputs.size());

  // Count total tokens and requests for logits.
  int total_tokens = 0;
  int requests_with_logits = 0;
  for (const auto &inp : inputs) {
    total_tokens += static_cast<int>(inp.tokens.size());
    if (inp.request_logits && !inp.tokens.empty()) {
      requests_with_logits++;
    }
  }

  log::Debug(
      "llama_backend",
      "ExecuteUnifiedBatch: total_tokens=" + std::to_string(total_tokens) +
          ", requests_with_logits=" + std::to_string(requests_with_logits));

  if (total_tokens == 0) {
    log::Debug("llama_backend", "ExecuteUnifiedBatch: no tokens to process");
    return std::vector<UnifiedBatchOutput>(inputs.size());
  }

  // llama.cpp asserts on output overflow. Reject it before touching the KV
  // cache, independently of the (typically much larger) prompt token cap.
  if (requests_with_logits > static_cast<int>(llama_n_seq_max(context_))) {
    log::Error("llama_backend", "ExecuteUnifiedBatch: too many output rows");
    return results;
  }
  const int token_cap = EffectiveBatchTokenCap(context_, config_.batch_size);
  if (total_tokens > token_cap) {
    log::Error("llama_backend", "ExecuteUnifiedBatch: token batch exceeds cap "
                                "(" +
                                    std::to_string(total_tokens) + " > " +
                                    std::to_string(token_cap) + ")");
    return results;
  }

  const auto order = LlamaDecodeOrder(inputs);
  std::vector<int> logit_indices(inputs.size(), -1);
  llama_batch batch = llama_batch_init(total_tokens, 0, 1);
  int token_offset = 0;

  // Only the physical rows move. Index logits and sample in request order.
  for (std::size_t row = 0; row < inputs.size(); ++row) {
    const auto i = order.empty() ? row : order[row];
    const auto &inp = inputs[i];
    if (inp.tokens.empty())
      continue;

    log::Debug("llama_backend",
               "Input " + std::to_string(i) +
                   ": seq_id=" + std::to_string(inp.sequence_id) +
                   ", n_past=" + std::to_string(inp.n_past) +
                   ", tokens=" + std::to_string(inp.tokens.size()));

    for (std::size_t j = 0; j < inp.tokens.size(); ++j) {
      bool is_last = (j == inp.tokens.size() - 1);
      bool should_request = is_last && inp.request_logits;

      BatchAddSeq(batch, context_,
                  {inp.tokens[j], static_cast<llama_pos>(inp.n_past + j),
                   static_cast<llama_seq_id>(inp.sequence_id), should_request});

      if (should_request) {
        // llama_get_logits_ith() / llama_sampler_sample(..., ith) expects the
        // token index within the submitted batch, not the ordinal index among
        // logits-enabled requests.
        logit_indices[i] = token_offset;
      }
      token_offset++;
    }
  }

  log::Debug("llama_backend", "Calling llama_decode with " +
                                  std::to_string(total_tokens) + " tokens...");
  auto decode_start = std::chrono::high_resolution_clock::now();

  if (llama_decode(context_, batch) != 0) {
    log::Error("llama_backend", "ExecuteUnifiedBatch: llama_decode failed");
    llama_batch_free(batch);
    return results;
  }

  auto decode_end = std::chrono::high_resolution_clock::now();
  auto decode_ms =
      std::chrono::duration<float, std::milli>(decode_end - decode_start)
          .count();
  const float token_count = static_cast<float>(std::max(1, total_tokens));
  log::Info("llama_backend",
            "llama_decode completed: " + std::to_string(decode_ms) + "ms for " +
                std::to_string(total_tokens) + " tokens (" +
                std::to_string(decode_ms / token_count) + "ms/token)");

  llama_batch_free(batch);

  for (std::size_t i = 0; i < inputs.size(); ++i) {
    if (logit_indices[i] >= 0) {
      const auto &inp = inputs[i];

      // Greedy fast path: when sampling is exactly argmax over the raw
      // logits row, skip llama_sampler_sample's full-vocab token_data
      // materialization (3.6 MB on a 152k vocab) per request per step.
      // First-max over the float row selects the same token as the greedy
      // chain; exact ties between bit-equal maximum logits may resolve to a
      // different equal-logit token than llama's unstable sorts.
      if (!GreedyArgmaxDisabled() && CanSampleGreedyArgmax(inp.sampling)) {
        const float *logits = llama_get_logits_ith(context_, logit_indices[i]);
        LogTopLogits("unified_batch", logits, n_vocab_, inp.request_id,
                     inp.client_request_id, inp.sequence_id,
                     inp.sequence_generation,
                     inp.n_past + static_cast<int>(inp.tokens.size()) - 1);
        if (logits) {
          const int tok = static_cast<int>(std::distance(
              logits, std::max_element(logits, logits + n_vocab_)));
          FinalizeUnifiedToken(inp, tok, logits, &results[i]);
        } else {
          results[i].ok = false;
        }
        // Keep the "ExecuteUnifiedBatch leaves no sampler behind" invariant
        // (a no-op while active_sampler_ is null).
        TeardownSampler();
        continue;
      }

      // Correctness Fix (§P1b): Use per-request sampling parameters.
      // We leverage SetupSampler to prepare the backend's active_sampler_
      // for this specific sequence's logit set.
      SetupSampler("", "", inp.sampling);

      if (active_sampler_) {
        const float *logits = llama_get_logits_ith(context_, logit_indices[i]);
        LogTopLogits("unified_batch", logits, n_vocab_, inp.request_id,
                     inp.client_request_id, inp.sequence_id,
                     inp.sequence_generation,
                     inp.n_past + static_cast<int>(inp.tokens.size()) - 1);
        int tok =
            llama_sampler_sample(active_sampler_, context_, logit_indices[i]);
        llama_sampler_accept(active_sampler_, tok);

        FinalizeUnifiedToken(inp, tok, logits, &results[i]);
      } else {
        // Fallback to greedy if SetupSampler failed.
        const float *logits = llama_get_logits_ith(context_, logit_indices[i]);
        if (logits) {
          LogTopLogits("unified_batch_fallback", logits, n_vocab_,
                       inp.request_id, inp.client_request_id, inp.sequence_id,
                       inp.sequence_generation,
                       inp.n_past + static_cast<int>(inp.tokens.size()) - 1);
          auto max_it = std::max_element(logits, logits + n_vocab_);
          int tok = static_cast<int>(std::distance(logits, max_it));
          results[i].ok = true;
          if (IsTerminalGeneratedToken(tok)) {
            results[i].token = -1;
          } else {
            results[i].token = tok;
            results[i].piece = TokenToString(tok);
            LogTokenTrace("unified_batch_fallback", inp.request_id,
                          inp.sequence_id, inp.client_request_id,
                          inp.sequence_generation,
                          inp.n_past + static_cast<int>(inp.tokens.size()), tok,
                          results[i].piece);
          }
        }
      }
      TeardownSampler();
    } else if (inputs[i].request_logits) {
      // Requested logits but no tokens were provided in this batch step.
      results[i].ok = false;
    } else {
      results[i].ok = true; // No logits requested, step succeeded.
    }
  }

  return results;
}

// Full-range seq_rm cannot fail on recurrent/hybrid memory (only partial
// erases that include the final cell can), so the void return is correct.
void LlamaCppBackend::FreeSequence(int sequence_id) {
  BackendStateLock lock(backend_state_mutex_);
  if (!context_)
    return;
  llama_memory_seq_rm(llama_get_memory(context_),
                      static_cast<llama_seq_id>(sequence_id), -1, -1);
}

bool LlamaCppBackend::TruncateSequence(int sequence_id, int keep_from) {
  BackendStateLock lock(backend_state_mutex_);
  if (!context_)
    return false;
  auto *mem = llama_get_memory(context_);
  const auto seq = static_cast<llama_seq_id>(sequence_id);
  if (keep_from <= 0) {
    llama_memory_seq_rm(mem, seq, -1, -1);
    return true;
  }
  if (SupportsInPlacePrefixReuse() &&
      (llama_memory_seq_pos_min(mem, seq) != 0 ||
       llama_memory_seq_pos_max(mem, seq) < keep_from - 1)) {
    llama_memory_seq_rm(mem, seq, -1, -1);
    return false;
  }
  if (llama_memory_seq_rm(mem, seq, static_cast<llama_pos>(keep_from),
                          static_cast<llama_pos>(-1))) {
    return true;
  }
  // Hybrid/conv/recurrent memory cannot partially erase a suffix that
  // includes its final cell. Full-clear and tell the caller to prefill
  // from position 0.
  log::Warn("llama_backend", "TruncateSequence partial trim failed (hybrid "
                             "memory); seq " +
                                 std::to_string(sequence_id) +
                                 " cleared for full-prefill fallback");
  llama_memory_seq_rm(mem, seq, -1, -1);
  return false;
}

LlamaCppBackend::SequenceReleaseFence
LlamaCppBackend::BeginFreeSequence(int sequence_id) {
  FreeSequence(sequence_id);
  (void)sequence_id;
  return {};
}

bool LlamaCppBackend::PollFreeSequence(const SequenceReleaseFence &fence) {
  (void)fence;
  return true;
}

std::vector<uint8_t> LlamaCppBackend::SerializeSequence(int sequence_id) {
  BackendStateLock lock(backend_state_mutex_);
  if (!context_)
    return {};
  std::size_t size = llama_state_seq_get_size(
      context_, static_cast<llama_seq_id>(sequence_id));
  if (size == 0)
    return {};
  std::vector<uint8_t> buf(size);
  std::size_t written = llama_state_seq_get_data(
      context_, buf.data(), buf.size(), static_cast<llama_seq_id>(sequence_id));
  if (written == 0)
    return {};
  buf.resize(written);
  return buf;
}

bool LlamaCppBackend::HydrateSequence(int dest_sequence_id,
                                      const std::vector<uint8_t> &blob) {
  BackendStateLock lock(backend_state_mutex_);
  if (!context_ || blob.empty())
    return false;
  std::size_t read =
      llama_state_seq_set_data(context_, blob.data(), blob.size(),
                               static_cast<llama_seq_id>(dest_sequence_id));
  return read > 0;
}

bool LlamaCppBackend::IsMoE() const { return ExpertCount() > 0; }

int LlamaCppBackend::ExpertCount() const {
  if (!model_)
    return 0;
  char buf[32] = {};
  int32_t len =
      llama_model_meta_val_str(model_, "llm.expert_count", buf, sizeof(buf));
  if (len <= 0)
    return 0;
  return std::atoi(buf);
}

int LlamaCppBackend::ActiveExperts() const {
  if (!model_)
    return 0;
  char buf[32] = {};
  int32_t len = llama_model_meta_val_str(model_, "llm.expert_used_count", buf,
                                         sizeof(buf));
  if (len <= 0)
    return 0;
  return std::atoi(buf);
}

BackendInterface::ModelMetadata LlamaCppBackend::GetModelMetadata() const {
  ModelMetadata meta;
  if (!model_)
    return meta;
  auto get_str = [&](const char *key) -> std::string {
    char buf[4096] = {};
    int32_t len = llama_model_meta_val_str(model_, key, buf, sizeof(buf));
    return len > 0 ? std::string(buf, static_cast<size_t>(len)) : "";
  };
  auto get_int = [&](const char *key) -> int {
    char buf[32] = {};
    int32_t len = llama_model_meta_val_str(model_, key, buf, sizeof(buf));
    return len > 0 ? std::atoi(buf) : 0;
  };

  // Architecture name (e.g., "qwen2", "llama", "gemma")
  meta.architecture = get_str("general.architecture");
  std::string arch = meta.architecture; // prefix for arch-specific keys

  // Quantization: general.file_type is a u32 enum in GGUF, map to string.
  // See llama.cpp ggml/include/ggml.h enum ggml_ftype for values.
  {
    int ft = get_int("general.file_type");
    switch (ft) {
    case 0:
      meta.quantization = "F32";
      break;
    case 1:
      meta.quantization = "F16";
      break;
    case 2:
      meta.quantization = "Q4_0";
      break;
    case 3:
      meta.quantization = "Q4_1";
      break;
    case 7:
      meta.quantization = "Q8_0";
      break;
    case 8:
      meta.quantization = "Q5_0";
      break;
    case 9:
      meta.quantization = "Q5_1";
      break;
    case 10:
      meta.quantization = "Q2_K";
      break;
    case 11:
      meta.quantization = "Q3_K_S";
      break;
    case 12:
      meta.quantization = "Q3_K_M";
      break;
    case 13:
      meta.quantization = "Q3_K_L";
      break;
    case 14:
      meta.quantization = "Q4_K_S";
      break;
    case 15:
      meta.quantization = "Q4_K_M";
      break;
    case 16:
      meta.quantization = "Q5_K_S";
      break;
    case 17:
      meta.quantization = "Q5_K_M";
      break;
    case 18:
      meta.quantization = "Q6_K";
      break;
    default:
      meta.quantization = get_str("general.size_label");
      if (meta.quantization.empty())
        meta.quantization = "unknown(" + std::to_string(ft) + ")";
    }
  }

  // Architecture-prefixed keys (GGUF stores as "{arch}.block_count" etc.)
  meta.context_length = get_int((arch + ".context_length").c_str());
  meta.embedding_length = get_int((arch + ".embedding_length").c_str());
  meta.num_layers = get_int((arch + ".block_count").c_str());
  meta.num_heads = get_int((arch + ".attention.head_count").c_str());
  meta.num_kv_heads = get_int((arch + ".attention.head_count_kv").c_str());

  // Fallback to llama context size if metadata didn't have context_length
  if (meta.context_length == 0 && context_) {
    meta.context_length = static_cast<int>(llama_n_ctx(context_));
  }

  meta.chat_template = get_str("tokenizer.chat_template");

  // Rough parameter count from model dimensions
  if (meta.embedding_length > 0 && meta.num_layers > 0) {
    meta.parameter_count = static_cast<int64_t>(meta.embedding_length) *
                           meta.embedding_length * meta.num_layers * 12;
  }
  return meta;
}

LlamaCppBackend::PerfSnapshot LlamaCppBackend::TakePerf() {
  BackendStateLock lock(backend_state_mutex_);
  auto snap = last_perf_;
  last_perf_ = {};
  return snap;
}

void LlamaCppBackend::EnableGrammarConstraint(const std::string &grammar,
                                              const std::string &root) {
  SetupSampler(grammar, root, {});
}

void LlamaCppBackend::DisableGrammarConstraint() { TeardownSampler(); }

TokenLogprob LlamaCppBackend::CollectLogprob(int token_id,
                                             const std::string &token_str,
                                             int top_n) const {
  const float *logits = llama_get_logits(context_);
  return ComputeLogprob(logits, n_vocab_, token_id, token_str, top_n,
                        [this](int32_t id) { return TokenToString(id); });
}

void LlamaCppBackend::FinalizeUnifiedToken(const UnifiedBatchInput &inp,
                                           int token, const float *logits,
                                           UnifiedBatchOutput *out) {
  out->ok = true;
  if (IsTerminalGeneratedToken(token)) {
    out->token = -1;
  } else {
    out->token = token;
    out->piece = TokenToString(token);
    if (inp.logprob_top_n >= 0) {
      out->step_logprob =
          CollectLogprobFromRow(logits, token, out->piece, inp.logprob_top_n);
      out->has_step_logprob = true;
    }
    LogTokenTrace("unified_batch", inp.request_id, inp.sequence_id,
                  inp.client_request_id, inp.sequence_generation,
                  inp.n_past + static_cast<int>(inp.tokens.size()), token,
                  out->piece);
  }
}
// Row-parameterized variant for the unified batch sampling block, where the
// per-sequence row comes from llama_get_logits_ith (ADR-0007 Stage 1). Same
// math derivation as CollectLogprob.
TokenLogprob
LlamaCppBackend::CollectLogprobFromRow(const float *row, int token_id,
                                       const std::string &token_str,
                                       int top_n) const {
  return ComputeLogprob(row, n_vocab_, token_id, token_str, top_n,
                        [this](int32_t id) { return TokenToString(id); });
}

std::vector<TopLogitEntry> LlamaCppBackend::TopLogitsForParity(int top_n) {
  BackendStateLock lock(backend_state_mutex_);
  const float *logits = context_ ? llama_get_logits(context_) : nullptr;
  return ComputeTopLogits(logits, n_vocab_, top_n,
                          [this](int32_t id) { return TokenToString(id); });
}

// §2.3 — model-native chat template formatting.
// Uses llama_chat_apply_template() from llama.h (built into the llama lib,
// no extra compilation units required).  Supported models include Llama
// 3.x, Mistral/Mixtral, Qwen 2/2.5, Hermes, DeepSeek, Phi-3, ChatML, and
// others in the predefined list.
//
// The tmpl argument is NOT auto-detected from the model when NULL — despite
// llama.h's own doc comment suggesting otherwise, llama_chat_apply_template
// treats a NULL tmpl as the literal 6-byte string "chatml"
// (external/llama.cpp/src/llama.cpp), unconditionally forcing ChatML
// rendering regardless of what template the model actually declares. Fetch
// the model's real template via llama_model_chat_template() and pass that
// instead, so llama.cpp's own (much larger) family list gets a real chance.
//
// gpt-oss/harmony is a special case: llama.cpp's own built-in
// LLM_CHAT_TEMPLATE_OPENAI_MOE renderer is missing the system preamble and
// per-message channel tags the model was actually trained on (see
// model/chat_template_renderer.cpp's RenderHarmony, transcribed directly
// from gpt-oss-20b's embedded jinja template) — route harmony through
// InferFlux's own renderer instead. The same renderer is also the final
// fallback for any template neither list recognizes.
LlamaCppBackend::ChatTemplateResult LlamaCppBackend::FormatChatMessages(
    const std::vector<std::pair<std::string, std::string>> &messages,
    bool add_assistant_prefix) {
  ChatTemplateResult result;
  if (!model_ || messages.empty()) {
    return result;
  }

  const char *raw_tmpl = llama_model_chat_template(model_, /*name=*/nullptr);
  if (raw_tmpl && *raw_tmpl &&
      DetectChatTemplateFamily(raw_tmpl) == ChatTemplateFamily::kHarmony) {
    result.prompt =
        RenderChatTemplate(raw_tmpl, messages, add_assistant_prefix);
    result.valid = !result.prompt.empty();
    result.family = ChatTemplateFamily::kHarmony;
    return result;
  }

  if (!raw_tmpl || !*raw_tmpl) {
    // Genuinely no discoverable template. Do NOT call
    // llama_chat_apply_template(nullptr, ...) here — llama.cpp's own NULL
    // handling substitutes the literal string "chatml" internally and
    // succeeds silently, reproducing (one level down) the exact bug this
    // function exists to fix. Go straight to InferFlux's own fallback,
    // which defaults to ChatML explicitly and traceably instead.
    result.prompt = RenderChatTemplate("", messages, add_assistant_prefix);
    result.valid = !result.prompt.empty();
    result.family = ChatTemplateFamily::kChatML;
    return result;
  }

  // Keep content strings alive for the duration of the C-struct array.
  std::vector<std::string> contents;
  contents.reserve(messages.size());
  std::vector<llama_chat_message> chat;
  chat.reserve(messages.size());
  for (const auto &[role, content] : messages) {
    contents.push_back(content);
    chat.push_back({role.c_str(), contents.back().c_str()});
  }

  // Initial buffer: 2× total content length + headroom for role tokens.
  int total_chars = 0;
  for (const auto &[r, c] : messages) {
    total_chars += static_cast<int>(r.size() + c.size());
  }
  int buf_size = std::max(4096, total_chars * 2 + 512);
  std::vector<char> buf(buf_size);

  int32_t n =
      llama_chat_apply_template(raw_tmpl, chat.data(), chat.size(),
                                add_assistant_prefix, buf.data(), buf_size);
  if (n < 0) {
    // raw_tmpl is guaranteed non-NULL/non-empty here (the earlier check
    // routed that case out already), so this means the template genuinely
    // isn't in llama.cpp's predefined family list. Fall back to InferFlux's
    // own smaller family detector rather than giving up outright — it
    // still covers ChatML/Llama/Mistral/Gemma/Harmony.
    result.prompt =
        RenderChatTemplate(raw_tmpl, messages, add_assistant_prefix);
    result.valid = !result.prompt.empty();
    result.family = DetectChatTemplateFamily(raw_tmpl);
    return result;
  }
  if (n > buf_size) {
    // Buffer was too small; retry with exact size.
    buf.resize(static_cast<std::size_t>(n) + 1);
    n = llama_chat_apply_template(raw_tmpl, chat.data(), chat.size(),
                                  add_assistant_prefix, buf.data(), n);
    if (n < 0) {
      return result;
    }
  }

  result.prompt = std::string(buf.data(), static_cast<std::size_t>(n));
  result.valid = true;
  // llama.cpp's own template list is much larger than InferFlux's family
  // detector (Llama 3.x/Mistral/Qwen/Hermes/DeepSeek/Phi-3/many others);
  // report our closest-matching family from the same template string for
  // response-splitter selection rather than leaving the struct default
  // (kChatML) — harmless for non-reasoning families today (ResponseSplitter
  // only branches on kHarmony vs. everything else), but avoids silently
  // mislabeling a Llama/Mistral/Gemma template as ChatML for any future
  // consumer that reads the family field more precisely.
  result.family = DetectChatTemplateFamily(raw_tmpl);
  return result;
}

bool LlamaCppBackend::EnsureEmbedCtx() {
  if (embed_ctx_)
    return true;
  if (!model_)
    return false;
  auto ep = llama_context_default_params();
  ep.embeddings = true;
  // Honor the model's own pooling type (e.g. CLS for BGE-family embedding
  // models, declared in GGUF metadata) instead of forcing MEAN, which
  // silently changes the embedding semantics vs the reference runtime.
  ep.pooling_type = LLAMA_POOLING_TYPE_UNSPECIFIED;
  ep.n_ctx = 512;
  embed_ctx_ = llama_init_from_model(model_, ep);
  return embed_ctx_ != nullptr;
}

bool LlamaCppBackend::EnsureEmbedBatchCtx() {
  if (embed_batch_ctx_)
    return true;
  if (!model_)
    return false;
  auto ep = llama_context_default_params();
  ep.embeddings = true;
  ep.pooling_type = LLAMA_POOLING_TYPE_UNSPECIFIED;
  ep.n_seq_max = embedding_batch_geometry_.max_sequences;
  ep.n_ctx = embedding_batch_geometry_.max_batch_tokens;
  ep.n_batch = embedding_batch_geometry_.max_batch_tokens;
  ep.n_ubatch = embedding_batch_geometry_.max_batch_tokens;
  embed_batch_ctx_ = llama_init_from_model(model_, ep);
  return embed_batch_ctx_ != nullptr;
}

int LlamaCppBackend::EmbedDims() const {
  if (!model_)
    return 0;
  return llama_model_n_embd(model_);
}

int LlamaCppBackend::EmbeddingTokenCount(const std::string &text) const {
  return std::min(TokenCount(text), static_cast<int>(kEmbedBatchCtxPerSeq));
}

std::vector<float> LlamaCppBackend::Embed(const std::string &text) {
  BackendStateLock lock(backend_state_mutex_);
  if (!EnsureEmbedCtx())
    return {};
  if (!vocab_)
    return {};

  // Tokenize without BOS — standard for embedding models.
  auto tokens = Tokenize(text, /*add_bos=*/false);
  if (tokens.empty())
    return {};

  int32_t batch_cap = std::max<int32_t>(
      config_.batch_size, static_cast<int32_t>(tokens.size()) + 1);
  llama_batch batch = llama_batch_init(batch_cap, 0, 1);
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    BatchAddSeq(batch, embed_ctx_,
                {tokens[i], static_cast<llama_pos>(i),
                 /*seq_id=*/0,
                 /*logits=*/i == tokens.size() - 1});
  }

  if (llama_decode(embed_ctx_, batch) != 0) {
    log::Error("llama_backend", "Embed: llama_decode failed");
    llama_batch_free(batch);
    return {};
  }
  llama_batch_free(batch);

  float *emb = llama_get_embeddings_seq(embed_ctx_, 0);
  if (!emb) {
    log::Error("llama_backend",
               "Embed: llama_get_embeddings_seq returned null");
    // Reset context state for this sequence.
    llama_memory_seq_rm(llama_get_memory(embed_ctx_), 0, -1, -1);
    return {};
  }

  int n_embd = llama_model_n_embd(model_);
  std::vector<float> result(emb, emb + n_embd);

  // Clear KV state for the sequence so the context can be reused.
  llama_memory_seq_rm(llama_get_memory(embed_ctx_), 0, -1, -1);
  return result;
}

std::vector<std::vector<float>>
LlamaCppBackend::EmbedBatch(const std::vector<std::string> &texts) {
  std::vector<std::vector<float>> results(texts.size());
  BackendStateLock lock(backend_state_mutex_);
  if (!EnsureEmbedBatchCtx() || !vocab_)
    return results;

  const int n_embd = llama_model_n_embd(model_);
  const std::size_t group_token_cap =
      static_cast<std::size_t>(embedding_batch_geometry_.max_batch_tokens);
  std::size_t idx = 0;
  while (idx < texts.size()) {
    // Assemble the next group using the resolved geometry, bounded by
    // per-sequence and whole-batch token budgets. `orig` tracks the result
    // index of each sequence so empty-token inputs can be skipped without
    // shifting the output mapping.
    std::vector<std::vector<llama_token>> group;
    std::vector<std::size_t> orig;
    std::size_t group_tokens = 0;
    while (idx < texts.size() && static_cast<int>(group.size()) <
                                     embedding_batch_geometry_.max_sequences) {
      auto tokens = Tokenize(texts[idx], /*add_bos=*/false);
      if (tokens.size() > kEmbedBatchCtxPerSeq) {
        tokens.resize(kEmbedBatchCtxPerSeq);
      }
      if (tokens.empty()) {
        ++idx; // leave results[idx] empty; caller reports unsupported input
        continue;
      }
      if (!group.empty() && group_tokens + tokens.size() > group_token_cap) {
        break; // flush current group before starting a new one
      }
      group_tokens += tokens.size();
      orig.push_back(idx);
      group.push_back(std::move(tokens));
      ++idx;
    }
    if (group.empty())
      continue;

    llama_batch batch = llama_batch_init(static_cast<int32_t>(group_tokens),
                                         /*embd=*/0, /*n_seq_max=*/1);
    struct BatchCleanup {
      llama_batch &batch;
      llama_memory_t memory;
      ~BatchCleanup() {
        llama_batch_free(batch);
        if (memory)
          llama_memory_clear(memory, false);
      }
    } cleanup{batch, llama_get_memory(embed_batch_ctx_)};
    bool decode_ok = true;
    try {
      for (std::size_t s = 0; s < group.size(); ++s) {
        const auto &tokens = group[s];
        for (std::size_t i = 0; i < tokens.size(); ++i) {
          BatchAddSeq(batch, embed_batch_ctx_,
                      {tokens[i], static_cast<llama_pos>(i),
                       static_cast<llama_seq_id>(s),
                       /*logits=*/i == tokens.size() - 1});
        }
      }
    } catch (const std::exception &ex) {
      log::Error("llama_backend", std::string("EmbedBatch: ") + ex.what());
      decode_ok = false;
    }
    if (decode_ok && llama_decode(embed_batch_ctx_, batch) != 0) {
      log::Error("llama_backend", "EmbedBatch: llama_decode failed");
      decode_ok = false;
    }
    if (decode_ok) {
      for (std::size_t s = 0; s < group.size(); ++s) {
        float *emb = llama_get_embeddings_seq(embed_batch_ctx_,
                                              static_cast<llama_seq_id>(s));
        if (emb) {
          results[orig[s]].assign(emb, emb + n_embd);
        }
      }
    }
  }
  return results;
}

std::string LlamaCppBackend::Name() const { return "llama_cpu"; }

} // namespace inferflux
