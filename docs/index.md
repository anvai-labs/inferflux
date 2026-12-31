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

On the R9700 at eight clients, short Qwen4 requests averaged **164.39
output tokens/s** on InferFlux, 65.62 on Ollama and 59.77 on llama-server.
Disabling llama-server's RAM prompt cache and checkpoints raised it to
176.40. The optimized InferFlux build used 339 MiB less dedicated GPU
memory than its predecessor in this test. On the 1,024-token Qwen4
workload, InferFlux led at 45.21 tokens/s compared with 37.06 for the
faster llama-server configuration. See [host page sizing](CONFIG_REFERENCE.md#kv-cache)
for the admission limits behind these measurements.

The [December comparison](LOCAL_SERVING.md) covers Qwen4 on AMD and
Qwen2.5 and TinyLlama on AMD and NVIDIA. It reports latency, memory
and throughput for short, 256-token and 1,024-token inputs, with separate
mixed tasks and native CUDA results. A [later verification](LOCAL_SERVING.md#timed-verification-after-the-token-fixes)
on the corrected InferFlux build includes four- and eight-client rates
and memory usage for each provider.

The [September benchmarks](benchmarks.md) cover the older 16-client
R9700 sweep and RTX 4000 Ada results. Workloads, models and backends
differ between campaigns.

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
