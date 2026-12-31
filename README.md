# InferFlux

> High-throughput inference server for edge and on-premise AI workloads.
> OpenAI-compatible APIs · Native CUDA kernels + llama.cpp · Continuous batching on AMD and NVIDIA

**Documentation: https://anvai-labs.github.io/inferflux/**

**Why InferFlux?** Serve multiple clients on one GPU with continuous batching, admission control, prefix caching, authentication and Prometheus metrics. Throughput depends on model size, the backend and how many requests overlap. See the [local serving comparison](docs/LOCAL_SERVING.md) for measured rates and latency.

**Use cases:**
- **Parallel email/document analysis** — 8 agents processing inboxes simultaneously on one RTX 4000
- **Support agent routing** — real-time intent classification and response drafting at scale
- **Market event scanning** — concurrent alert evaluation across multiple data feeds
- **Cybersecurity** — parallel log analysis, threat detection, and anomaly scoring on edge devices
- **IoT / video analytics** — edge inference for camera feeds, sensor fusion, real-time alerting
- **Task orchestration** — multiple AI agents making independent decisions in parallel

**Integration:** Drop-in replacement for any OpenAI-compatible client. Point `OPENAI_BASE_URL` at InferFlux and existing code works unchanged:
- **[Victor](https://github.com/anvai-labs/victor)** — agentic AI framework with 24 providers. InferFlux as the local provider
- **LangChain / LlamaIndex / openai-python** — use InferFlux as any OpenAI-compatible endpoint
- **NVIDIA RTX 4000 Ada** — workstation GPUs serving quantized models from 3B dense to 30B MoE at high concurrency

```mermaid
flowchart TD
    clients["Apps, agents and inferctl"] --> api["OpenAI-compatible HTTP API"]
    api --> gate["Authentication, policy and rate limits"]
    gate --> queue["Scheduler ranks queued requests"]
    queue --> route{"Select a ready model and backend"}
    route --> cuda["Native CUDA"]
    route --> llama["llama.cpp on CUDA or ROCm"]
    route --> others["Other configured backends"]
    cuda --> batch["Prefill prompts and decode active sequences"]
    llama --> batch
    others --> batch
    batch --> done["Return each completed response"]
    done -.->|"Optional local refill"| queue
    batch -.-> metrics["Prometheus metrics"]
    classDef serve fill:#e1f3f0,stroke:#146157,color:#113833
    classDef gpu fill:#eaf0fc,stroke:#3b61a7,color:#163465
    class queue,batch,done serve
    class cuda,llama,others gpu
```

## Local serving benchmarks

**Eight clients, short prompts.** Each cell shows aggregate output
tokens/s and peak dedicated GPU MiB above idle. All servers used the
same Q4_K_M file per row. InferFlux used llama.cpp on ROCm or CUDA.

| GPU · model | InferFlux | llama-server | Ollama 0.40.26 |
| --- | ---: | ---: | ---: |
| R9700 · Qwen4 35B-A3B | 164.39 / 21,274 | 59.77 / 21,360 | 65.62 / 21,288 |
| R9700 · Qwen2.5 3B | 529.31 / 2,679 | 506.15 / 2,688 | 443.84 / 2,718 |
| R9700 · TinyLlama 1.1B | 1021.92 / 1,154 | 1064.26 / 1,158 | 711.85 / 1,158 |
| RTX 4000 Ada · Qwen2.5 3B | 473.37 / 2,684 | 466.40 / 2,690 | 462.95 / 2,688 |
| RTX 4000 Ada · TinyLlama 1.1B | 1017.31 / 1,190 | 1146.87 / 1,194 | 885.32 / 1,190 |

For Qwen4, InferFlux delivered **2.51× Ollama's throughput** with a
similar GPU footprint. Cache settings changed the winner. Disabling
llama-server's RAM prompt cache and context checkpoints raised it to
**176.40 tokens/s at 21,337 MiB**, ahead of InferFlux. Standalone
llama-server also led on TinyLlama in this short test.

With **1,024 input tokens** and eight clients on the R9700, Qwen4
reached **45.21 tokens/s** on InferFlux versus 37.06 on llama-server
with those caches disabled, 24.75 with standard cache settings and
26.10 on Ollama. The respective peaks were 21,356, 21,407, 21,355 and
21,299 MiB above idle. That comparison used 1,024 fixed scheduler pages.
With [automatic page growth](docs/LOCAL_SERVING.md#automatic-page-growth),
InferFlux reached **44.86 tokens/s** and grew to 585 host pages.

A [follow-up on the corrected build](docs/LOCAL_SERVING.md#timed-verification-after-the-token-fixes)
measured 157.98 tokens/s on short Qwen4 prompts and 43.40 at 1,024
tokens with eight clients. This run used automatic growth and a
different client order. The competitor figures above come from the
original comparison.

We ran two warmed passes per setting on one WSL2 workstation, with
16 short or eight padded requests per pass and 32 output tokens each.
The [December 31 measurements](docs/LOCAL_SERVING.md)
include the isolated Qwen4 build, per-pass rates, longer prompts, mixed
tasks, native CUDA, p95 latency and host memory. The [architecture
diagrams](docs/Architecture.md#local-phased-completion) show how InferFlux
admits requests and sizes output buffers.

[Historical benchmarks](docs/benchmarks.md) cover different models and
workloads, including the September 16-client ROCm sweep and RTX 4000 Ada
CUDA results. Compare measurements within the same test.

### Scheduling and deployment

- Priority and age, prefix affinity and throughput-based selection
- Optional decode refill, chunked prefill and per-request fairness
- Radix prefix caching with backend-verified KV reuse
- Auth, guardrails, metrics, audit logging and an optional [desktop dashboard](docs/DESKTOP_INTEGRATION.md)

## OSS Release Snapshot

| Area | What ships in this repo |
|---|---|
| Server binary | `inferfluxd` |
| CLI binary | `inferctl` |
| API surface | `/v1/completions`, `/v1/chat/completions`, `/v1/models`, `/v1/models/{id}`, `/v1/embeddings`, `/v1/admin/*` |
| Runtime options | CPU + optional CUDA/ROCm/MPS/Vulkan/MLX |
| Ops endpoints | `/livez`, `/readyz`, `/healthz`, `/metrics`, optional `/ui` |
| OSS metadata | `LICENSE`, `CONTRIBUTING.md`, `SECURITY.md`, `CODE_OF_CONDUCT.md` |

## Current Reality

| State | Reading |
|---|---|
| ROCm | [R9700 throughput and latency by model and client count](docs/LOCAL_SERVING.md) |
| CUDA | Fused GEMV kernels, FlashAttention-2 and MMA decode. See [RTX 4000 Ada measurements](docs/LOCAL_SERVING.md). |
| Strong today | API/admin/CLI contracts, backend identity, chat template rendering, GGUF metadata API, fairness, prefix cache |
| Still open | Safetensors decode gap vs vLLM/SGLang (measured, profiled — see docs/benchmarks.md), native structured output |

## Design Principles

| Principle | Reading |
|---|---|
| Throughput | Continuous batching with wave-gathering admission keeps decode batches full |
| Quality | Chat template auto-detected from GGUF metadata; greedy determinism verified; per-request sampling |
| Memory | Quantized GGUF stays quantized; KV budgets sized per slot; honest slot lifecycle |
| Backend selection | `llama_cpp_*` for the broadest model coverage; native `inferflux_cuda` for first-party kernel work |

## 3-Minute Bring-Up

```bash
# 1) Build
./scripts/build.sh

# Optional: target Ada RTX 4000 specifically
# INFERFLUX_CUDA_ARCHS=89 ./scripts/build.sh

# 2) Run server
INFERFLUX_MODEL_PATH=models/Meta-Llama-3-8B-Instruct.Q4_K_M.gguf \
  ./build/inferfluxd --config config/server.yaml

# 3) Send request
./build/inferctl completion \
  --prompt "Explain why batching improves throughput" \
  --max-tokens 64 \
  --api-key dev-key-123
```

## API Surface

| Scope | Endpoint | Method |
|---|---|---|
| Health | `/livez`, `/readyz`, `/healthz` | `GET` |
| Metrics | `/metrics` | `GET` |
| OpenAI | `/v1/completions`, `/v1/chat/completions` | `POST` |
| OpenAI | `/v1/models`, `/v1/models/{id}` | `GET` |
| OpenAI | `/v1/embeddings` | `POST` |
| Admin | `/v1/admin/guardrails` | `GET`, `PUT` |
| Admin | `/v1/admin/rate_limit` | `GET`, `PUT` |
| Admin | `/v1/admin/api_keys` | `GET`, `POST`, `DELETE` |
| Admin | `/v1/admin/models` | `GET`, `POST`, `DELETE` |
| Admin | `/v1/admin/models/default` | `PUT` |
| Admin | `/v1/admin/routing` | `GET`, `PUT` |
| Admin | `/v1/admin/cache`, `/v1/admin/cache/warm` | `GET`, `POST` |

Full API map: [docs/API_SURFACE.md](docs/API_SURFACE.md)

## CLI Surface

```mermaid
graph TD
    A[inferctl] --> B[serve / status / completion / chat / models]
    A --> C[server\nstart/stop/status/restart/logs]
    A --> D[admin\nguardrails/rate-limit/routing/pools/models/cache/api-keys]
    A --> E[pull / quickstart]

    style A fill:#f2c14e
```

## Documentation

Start here: [docs/INDEX.md](docs/INDEX.md)

Performance and runtime:
- [docs/benchmarks.md](docs/benchmarks.md)
- [docs/MONITORING.md](docs/MONITORING.md)
- [docs/TechDebt_and_Competitive_Roadmap.md](docs/TechDebt_and_Competitive_Roadmap.md)
- [docs/Roadmap.md](docs/Roadmap.md)

Architecture:
- [docs/GEMV_KERNEL_ARCHITECTURE.md](docs/GEMV_KERNEL_ARCHITECTURE.md)
- [docs/GGUF_NATIVE_KERNEL_IMPLEMENTATION.md](docs/GGUF_NATIVE_KERNEL_IMPLEMENTATION.md)
- [docs/Architecture.md](docs/Architecture.md)

## Project Status

- Done: production-ready HTTP server with OpenAI-compatible APIs
- Done: multi-backend runtime across CPU and optional GPU providers
- Done: operator-grade auth, RBAC, metrics, audit, and admin surfaces
- Published [local serving comparisons](docs/LOCAL_SERVING.md) with per-model concurrency results
- In progress: `inferflux_cuda` concurrency work, especially decode down-proj row-pair and row-quad kernels
- In progress: distributed runtime ownership and failure maturity

## Quick Links

- Benchmarks: [docs/benchmarks.md](docs/benchmarks.md)
- Configuration: [config/server.yaml](config/server.yaml)
- Build: [scripts/build.sh](scripts/build.sh)
- Tests: `ctest --test-dir build`

## License

Apache License 2.0. See [LICENSE](LICENSE).
