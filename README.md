# InferFlux

> High-throughput inference server for edge and on-premise AI workloads.
> OpenAI-compatible APIs · Native CUDA kernels + llama.cpp · Continuous batching on AMD and NVIDIA

**Documentation: https://anvai-labs.github.io/inferflux/**

**Why InferFlux?** Share one GPU across concurrent requests with continuous batching, admission control and prompt reuse. Inspect the selected backend, cache activity and memory usage with `inferctl` and Prometheus. [Compare AMD and NVIDIA on the same model](docs/QWEN25_GPU_COMPARISON.md).

**Use cases:**
- **Parallel document analysis** — summarize separate documents for multiple users
- **Support agent routing** — real-time intent classification and response drafting at scale
- **Market event scanning** — concurrent alert evaluation across multiple data feeds
- **Cybersecurity** — parallel log analysis, threat detection, and anomaly scoring on edge devices
- **IoT / video analytics** — edge inference for camera feeds, sensor fusion, real-time alerting
- **Task orchestration** — multiple AI agents making independent decisions in parallel

Connect clients using the [supported OpenAI-compatible endpoints](docs/API_SURFACE.md). Set the base URL and API key in your client.
- **[Victor](https://github.com/anvai-labs/victor)** — use InferFlux as the local inference provider
- **LangChain / LlamaIndex / openai-python** — use InferFlux as any OpenAI-compatible endpoint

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

[See the 1, 4 and 8 client results](docs/QWEN25_GPU_COMPARISON.md)
for memory, standalone llama-server comparisons and reproduction steps.
The [scheduler diagram](docs/Architecture.md#prompt-state-under-slot-pressure)
shows how InferFlux reuses completed slots.

[Compare InferFlux, llama-server, Ollama and LM Studio](docs/QWEN25_GPU_COMPARISON.md#ollama-and-lm-studio)
with reuse enabled. On changing 1,024-token prompts at eight clients,
InferFlux averaged 164.48 tokens/s on AMD and 176.75 on NVIDIA.
Ollama averaged 127.91 and 137.99, respectively. LM Studio ran on
Windows with CUDA and logged slow prompt-cache updates. Cache policies differ.

[Earlier measurements](docs/LOCAL_SERVING.md) cover Ollama, Qwen4,
TinyLlama and native CUDA. Their server versions and workloads differ
from this comparison.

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

## Backend capabilities

| State | Reading |
|---|---|
| ROCm | [R9700 throughput and latency by client count](docs/QWEN25_GPU_COMPARISON.md) |
| CUDA | RTX 4000 Ada results for [GGUF with llama_cpp_cuda](docs/QWEN25_GPU_COMPARISON.md) and [BF16 safetensors with native CUDA](docs/LOCAL_SERVING.md#native-bf16-safetensors-on-the-rtx-4000-ada) |
| Strong today | API/admin/CLI contracts, backend identity, chat template rendering, GGUF metadata API, fairness, prefix cache |
| Still open | Safetensors decode gap vs vLLM/SGLang (measured, profiled — see docs/benchmarks.md), native structured output |

## Design Principles

| Principle | Reading |
|---|---|
| Throughput | Continuous batching can admit new requests as active requests finish |
| Quality | Per-request sampling and [answer routing checks](docs/CACHE_BENCHMARK.md#check-that-replies-stay-with-their-requests). Wording can vary with the execution path. |
| Memory | Per-slot KV budgets, bounded host checkpoints and [automatic page growth](docs/CONFIG_REFERENCE.md#kv-cache) |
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

- [Qwen2.5 serving benchmarks](docs/QWEN25_GPU_COMPARISON.md)
- Configuration: [config/server.yaml](config/server.yaml)
- Build: [scripts/build.sh](scripts/build.sh)
- Tests: `ctest --test-dir build`

## License

Apache License 2.0. See [LICENSE](LICENSE).
