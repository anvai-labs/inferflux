---
title: InferFlux — Open-source multi-backend LLM inference server
---

# InferFlux

**InferFlux** is an open-source C++17 inference server exposing an
OpenAI-compatible REST API (SSE streaming included) across **CUDA, ROCm,
Metal (MPS), Vulkan, and CPU**, backed by first-party quantized kernels
*and* an integrated llama.cpp runtime behind one scheduler, auth, policy,
and monitoring surface.

```mermaid
flowchart LR
    A[OpenAI-compatible clients] --> B[InferFlux server]
    B --> C[scheduler + batch executor]
    C --> D[inferflux_cuda native kernels]
    C --> E[llama.cpp wrapper]
    C --> F["ROCm / MPS / Vulkan / CPU"]
    B --> G[auth + policy + metrics]
```

## Measured results

**At eight clients, the RTX 4000 Ada led on new 1,024-token prompts. The R9700 led on exact repeats with live reuse enabled.**

We served the same Qwen2.5 3B Instruct Q4_K_M file to eight concurrent
clients on one workstation, using InferFlux with llama.cpp v1.3.0.
Each cell gives **aggregate output tokens/s** followed by **p95 response time in seconds**.

| Input per request | AMD R9700 | NVIDIA RTX 4000 Ada |
| --- | ---: | ---: |
| 40 tokens | 541.93 / 0.493 | 516.63 / 0.506 |
| 256 tokens | 374.44 / 0.703 | 377.70 / 0.705 |
| 1,024 tokens | 164.46 / 1.628 | 180.84 / 1.438 |
| 1,024 tokens, exact repeat | 643.35 / 0.401 | 536.27 / 0.494 |

The first three rows disable reuse. The last row reuses 1,023 prompt
tokens per request from live slots. Each setting covers 32 responses
across two server starts with 32 generated tokens per response.

[See the 1, 4 and 8 client results](QWEN25_GPU_COMPARISON.md)
for memory, standalone llama-server comparisons and reproduction steps.
The [scheduler diagram](Architecture.md#prompt-state-under-slot-pressure)
shows how InferFlux reuses completed slots.

[Compare InferFlux, llama-server, Ollama and LM Studio](QWEN25_GPU_COMPARISON.md#ollama-and-lm-studio)
with reuse enabled. On changing 1,024-token prompts at eight clients,
InferFlux averaged 164.48 tokens/s on AMD and 176.75 on NVIDIA.
Ollama averaged 127.91 and 137.99, respectively. LM Studio ran on
Windows with CUDA and logged slow prompt-cache updates. Cache policies differ.

[Earlier multi-model comparisons](LOCAL_SERVING.md) include Ollama and
native CUDA. See the [cache study](CACHE_BENCHMARK.md) for hybrid Qwen4
checkpoints and the [archive](benchmarks.md) for earlier releases.

## Scheduling and operations

- Continuous batching with priority/age, LPM, and throughput-balanced
  selection, chunked prefill, and wave-gathering admission
- Per-tenant fairness with yield/resume, prefix-cache reuse (radix trie),
  speculative decoding hooks, disaggregated prefill/decode pools
- API-key + OIDC auth, policy/guardrail enforcement, Prometheus metrics,
  audit logging, crash diagnostics
- OpenAI-compatible surface: [API reference](API_SURFACE.md)

## Where to go next

| Goal | Start here |
|---|---|
| Run it locally | [Quickstart](Quickstart.md) |
| Reuse the dashboard from a C desktop app | [Desktop integration](DESKTOP_INTEGRATION.md) |
| Serve on an AMD GPU | [ROCm on WSL2](ROCM_INSTALLATION_GUIDE_WSL.md) |
| Configure everything | [Configuration Reference](CONFIG_REFERENCE.md) |
| Understand the architecture | [Architecture](Architecture.md) |
| Compare against other servers | [Competitive Positioning](COMPETITIVE_POSITIONING.md) |
