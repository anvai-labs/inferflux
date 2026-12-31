#include <catch2/catch_amalgamated.hpp>

// Host-side configuration and model layout decisions run on CPU CI too.
#include "runtime/backends/cuda/native/model_loader.h"
#include "runtime/backends/cuda/native/native_bootstrap_config.h"
#include "support/scoped_env.h"

#include <cstdlib>
#include <string>

namespace inferflux {
using test::ScopedEnvVar;

TEST_CASE("Native RoPE follows the checkpoint query and key layout",
          "[native_bootstrap][rope_layout]") {
  using namespace runtime::cuda::native;
  CHECK(InferRopeType("llama") == RopeType::kNorm);
  CHECK(InferSafetensorsRopeType("llama") == RopeType::kNeox);
  CHECK(InferSafetensorsRopeType("LlamaForCausalLM") == RopeType::kNeox);
  CHECK(InferRopeType("qwen2") == RopeType::kNeox);
  CHECK(InferSafetensorsRopeType("qwen2") == RopeType::kNeox);
}

TEST_CASE("NativeBootstrapConfig: uses hinted KV precision and default sizing",
          "[native_bootstrap]") {
  ScopedEnvVar dtype("INFERFLUX_CUDA_DTYPE", nullptr);
  ScopedEnvVar kv_dtype("INFERFLUX_CUDA_KV_DTYPE", nullptr);
  ScopedEnvVar kv_batch("INFERFLUX_CUDA_KV_MAX_BATCH", nullptr);
  ScopedEnvVar kv_seq("INFERFLUX_CUDA_KV_MAX_SEQ", nullptr);
  ScopedEnvVar kv_auto("INFERFLUX_CUDA_KV_AUTO_TUNE", nullptr);
  ScopedEnvVar kv_budget("INFERFLUX_CUDA_KV_BUDGET_MB", nullptr);
  ScopedEnvVar kv_ratio("INFERFLUX_CUDA_KV_FREE_MEM_RATIO", nullptr);

  const auto config = NativeBootstrapConfig::FromEnv("bf16");
  REQUIRE(config.dtype_override.empty());
  REQUIRE(config.kv_precision_choice == "bf16");
  REQUIRE(config.kv_max_batch == 16);
  REQUIRE(config.kv_max_seq == 1024);
  REQUIRE_FALSE(config.kv_max_seq_overridden);
  REQUIRE(config.kv_auto_tune);
  REQUIRE(config.kv_budget_bytes == 0);
  REQUIRE(config.kv_budget_ratio == Catch::Approx(0.20));
}

TEST_CASE(
    "NativeBootstrapConfig: records valid overrides and invalid raw values",
    "[native_bootstrap]") {
  ScopedEnvVar dtype("INFERFLUX_CUDA_DTYPE", "FP16");
  ScopedEnvVar kv_dtype("INFERFLUX_CUDA_KV_DTYPE", "bf16");
  ScopedEnvVar kv_batch("INFERFLUX_CUDA_KV_MAX_BATCH", "bad");
  ScopedEnvVar kv_seq("INFERFLUX_CUDA_KV_MAX_SEQ", "8192");
  ScopedEnvVar kv_auto("INFERFLUX_CUDA_KV_AUTO_TUNE", "0");
  ScopedEnvVar kv_budget("INFERFLUX_CUDA_KV_BUDGET_MB", "256");
  ScopedEnvVar kv_ratio("INFERFLUX_CUDA_KV_FREE_MEM_RATIO", "bad");

  const auto config = NativeBootstrapConfig::FromEnv("auto");
  REQUIRE(config.dtype_override == "fp16");
  REQUIRE(config.ForceFp16());
  REQUIRE(config.kv_precision_choice == "bf16");
  REQUIRE(config.kv_max_batch == 16);
  REQUIRE(config.invalid_kv_max_batch == "bad");
  REQUIRE(config.kv_max_seq == 8192);
  REQUIRE(config.kv_max_seq_overridden);
  REQUIRE_FALSE(config.kv_auto_tune);
  REQUIRE(config.kv_budget_bytes ==
          static_cast<std::size_t>(256) * 1024U * 1024U);
  REQUIRE(config.kv_budget_ratio == Catch::Approx(0.20));
  REQUIRE(config.invalid_kv_free_mem_ratio == "bad");
}

TEST_CASE("NativeBootstrapConfig: flags max_batch override separately",
          "[native_bootstrap]") {
  {
    ScopedEnvVar kv_batch("INFERFLUX_CUDA_KV_MAX_BATCH", nullptr);
    ScopedEnvVar kv_seq("INFERFLUX_CUDA_KV_MAX_SEQ", nullptr);
    const auto config = NativeBootstrapConfig::FromEnv("auto");
    REQUIRE(config.kv_max_batch == 16);
    REQUIRE_FALSE(config.kv_max_batch_overridden);
  }
  {
    ScopedEnvVar kv_batch("INFERFLUX_CUDA_KV_MAX_BATCH", "8");
    ScopedEnvVar kv_seq("INFERFLUX_CUDA_KV_MAX_SEQ", nullptr);
    const auto config = NativeBootstrapConfig::FromEnv("auto");
    REQUIRE(config.kv_max_batch == 8);
    REQUIRE(config.kv_max_batch_overridden);
  }
  {
    ScopedEnvVar kv_batch("INFERFLUX_CUDA_KV_MAX_BATCH", "nope");
    ScopedEnvVar kv_seq("INFERFLUX_CUDA_KV_MAX_SEQ", nullptr);
    const auto config = NativeBootstrapConfig::FromEnv("auto");
    REQUIRE(config.kv_max_batch == 16);
    REQUIRE_FALSE(config.kv_max_batch_overridden);
    REQUIRE(config.invalid_kv_max_batch == "nope");
  }
}

} // namespace inferflux
