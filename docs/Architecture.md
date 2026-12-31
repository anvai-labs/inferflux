# InferFlux Architecture

**Status:** Canonical (OSS)  
**Local scheduling update** · December 31, 2026

## 1) One-Screen Runtime Map

```mermaid
flowchart TD
    A["Client / SDK / inferctl"] --> B[HTTP Server]
    B --> C[Auth + Scope + Rate Limit]
    C --> D[Scheduler]
    D --> E[Model Router]
    E --> F[Backend Instance]
    F --> G[Runtime Execution]
    G --> H["Prefill / Decode"]
    G --> I["KV Cache / Prefix Reuse"]
    G --> J["Sampling / Structured Output"]
    D --> K[Metrics + Traces]
    B --> L[Admin API]
    L --> M[Model + Routing + Cache + Pools Control]
```

## 2) Request Lifecycle Contract

```mermaid
sequenceDiagram
    participant C as Client
    participant H as HTTP
    participant S as Scheduler
    participant R as Router
    participant B as Backend

    C->>H: POST /v1/chat/completions
    H->>H: Auth + scope check
    H->>H: Optional fail-closed admission check
    H->>S: Enqueue InferenceRequest
    S->>R: Resolve(model_id, capabilities, policy)
    R-->>S: backend handle + exposure metadata
    S->>B: Prefill phase
    S->>B: Decode phase (iterative)
    B-->>S: tokens + usage
    S-->>H: result or stream events
    H-->>C: JSON / SSE
```

## 3) Core Contracts by Layer

| Layer | Contract | Key files |
|---|---|---|
| HTTP + Auth | OpenAI-compatible endpoints with scope enforcement and optional fail-closed generation admission | `server/http/http_server.cpp`, `server/auth/*` |
| Scheduler | Fair, phase-aware batch construction and execution | `scheduler/scheduler.cpp`, `runtime/execution/batch_executor.cpp` |
| Model routing | Capability and policy-driven backend resolution | `scheduler/model_router.h`, `scheduler/single_model_router.cpp` |
| Backend runtime | Prefill/decode execution with per-sequence state | `runtime/backends/*` |
| Policy/admin | Guardrails, rate-limit, API keys, routing, models, cache, pools | `policy/*`, `/v1/admin/*` handlers |
| Observability | Prometheus metrics + traces for queueing/runtime and distributed transport health | `server/metrics/*`, `server/observability/*` |

## 4) Scheduler and Runtime Execution Model

| Concern | Current contract |
|---|---|
| Request admission | HTTP-layer async admission into scheduler queues; optional fail-closed policy on degraded distributed transport |
| Throughput core | Sync-first batched execution inside the runtime |
| Phase model | Prefill and decode remain explicit |
| Mixed workloads | Prefill/decode overlap exists for InferFlux CUDA in the sync path |
| Batch quality | Prefix-affinity scoring and mixed-step knobs influence batch construction |
| Async backend API | InferFlux CUDA intentionally returns `SupportsAsyncUnifiedBatch()==false` today because the sync path preserves throughput better |
| Decode-worker mode | Optional for split prefill/decode deployments |
| Cancellation/streaming | Request-scoped cancellation and SSE token callbacks are preserved through decode |

### Local phased completion

When requests have different output lengths, a short response can finish
while other sequences still need decode steps. In the local synchronous
path, the scheduler can reuse the vacant slot before the group finishes.
The diagram follows a single group with optional decode refill.

```mermaid
flowchart TD
    Q["Rank requests and check routing"] --> T["Count rendered prompt pages after prefix reuse"]
    T --> V{"Enough free pages?"}
    V -->|No| W["Grow if the request fits under the host limit"]
    W --> G{"Sequence slot and scheduler pages available?"}
    V -->|Yes| G
    G -->|Yes| P["Reserve resources and prefill prompts"]
    G -->|No| H{"Can fallback reserve sequence zero?"}
    H -->|Yes| I["Run individually and release the lease"]
    H -->|No| J["Return sequence_overloaded"]
    P --> D["Run one decode step on the active rows"]
    D --> F{"Any rows finished?"}
    F -->|No| D
    F -->|Yes| R["Deliver results and release completed slots"]
    R --> L{"Any live rows?"}
    L -->|No| E["End group and dispatch the next batch"]
    L -->|Yes| C{"Refill enabled and compatible work queued?"}
    C -->|No| D
    C -->|Yes| B["Check token budget and acquire a free slot"]
    B --> A["Prefill the new prompt and join the group"]
    A --> D
    classDef core fill:#e1f3f0,stroke:#146157,color:#113833
    class D,R,A core
```

Refill can keep more rows active on uneven requests. A replacement
prompt also adds prefill time while existing requests wait. Equal-length
responses can finish together and leave little opportunity for refill.
See [measured throughput, latency and memory](LOCAL_SERVING.md) for the
limits of the performance evidence.

Client concurrency and the width of a GPU decode step are separate
measurements. A request needs a sequence slot and enough logical pages
to enter phased execution. With eight new 1,024-token prompts, the
scheduler requests 520 pages before prefix reuse. With a fixed
256-page limit we observed individual generation on the llama.cpp providers.
Check the [page sizing rule](CONFIG_REFERENCE.md#kv-cache) and the
decode step counters when increasing the prompt length. The
[TinyLlama controls](LOCAL_SERVING.md#page-budget-controls-on-tinyllama)
compare individual and phased execution on the same GPUs.

The paged cache checks aggregate demand under a mutex. When a request
fits within the configured ceiling, the cache extends the page table,
CLOCK reference bits and host swap handles before returning page IDs.
Live IDs remain stable. When a request cannot reserve pages, selected
rows keep their references. Individual llama.cpp generation clears sequence
zero, so the executor must reserve that slot first. A paused request or a
retained session can still own it. In that case the server returns
[`sequence_overloaded`](API_SURFACE.md#sequence-overload).
Extra buffers are released on the last reference. The table can stay large without keeping all
those buffers allocated. In the [automatic growth experiment](LOCAL_SERVING.md#automatic-page-growth),
capacity rose from 32 to 153 to 585 pages on both GPUs. At 1,024 tokens
the extra 65 pages covered one incoming reservation before the scheduler
retired a retained prefix. All 160 responses matched the fixed-pool runs.

The executor invokes a synchronous result callback with the original request
index when a sequence finishes its slice. The scheduler accounts for tokens,
requeues yielded slices and releases or transfers completed leases before
fulfilling each promise. A short response can reach its caller while a longer
sequence continues. By default new prompts enter at the next scheduler
dispatch.

With `runtime.scheduler.decode_refill` enabled, a local group running on
one backend can admit replacements between decode steps. The executor
exposes vacant rows only after delivery. The scheduler checks its ranked
queue without waiting, reserves the live rows' token budget, and prepares
new prompts through the same routing, prefix lookup and lease acquisition
path as an initial dispatch. Each replacement starts with fresh token
and output state. The loop guard applies per request. A group with no
live rows returns to normal batch accumulation.

When `max_decode_refill_requests` is positive, the scheduler limits new
admissions to the smallest remaining allowance among all active requests.
It also respects vacant slot count and the batch token budget. Each
selected prompt counts against every active request before prefill begins,
including failed prefill attempts. An empty queue or a skipped admission
costs nothing. The count belongs to the request and disappears with it
when a different request takes that slot.

An optional group-wide interval, `min_decode_steps_per_refill`, spaces
admissions independently of each request's lifetime limit. A positive
interval allows one replacement after the group completes that many
decode steps. A mixed step with active decodes counts once. Prompt-only
steps do not count. The executor stops counting at the interval and
resets the count only when the scheduler selects a prompt. A queue lock
miss leaves the group eligible to retry at the next boundary. A new
group starts at zero. No thread sleeps to enforce this interval.

With `batch_refill_prefill` enabled, synchronous local refills can use a
standalone multi-prompt backend call. The scheduler first prepares each
sequence lease and copies any reusable prefix. It groups consecutive rows
for the same backend while their remaining tokens fit the prefill budget.
Every row has its own sampling settings, positions and logits. A failed
row restarts with empty KV and zero reuse credit. If the backend returns
the wrong number of results, the entire call is replayed individually.
Initial dispatches, split handoffs and asynchronous lanes retain their
existing execution paths. The mixed prefill option takes precedence.

The scheduler keeps ownership of each request until delivery. If a
replacement needs a different backend or its prefill falls back to
standalone generation, the group drains before that request runs.
The executor does not interrupt an outstanding backend call.

An opt-in synchronous path defers replacement prompts to the unified
executor. It clears a cold slot or verifies that the backend can trim a
copied prefix before using its offset. Each mixed call submits one input
per active sequence, requests prompt logits only on the last chunk, and
advances each decode by one step. Further admission waits for the current
prefills to finish. The configured asynchronous lanes and split handoff
paths retain their existing behavior.

The ordered vector interface collects results by index. Multi-device tasks
finish before the scheduler receives their results. During HTTP shutdown,
scoped registrations let the listener wake pending reads and TLS handshakes.
Workers retain ownership of the sockets and finish responses already in progress.

For local phased batches, `inferflux_prefill_duration_ms` records the sum
of scheduler prompt evaluation and recovery time once per batch that runs
prefill. `inferflux_decode_duration_ms` covers group execution, including
result delivery and excluding inline replacement admission. Synchronous
mixed calls count as group execution. Their prompt work is not also
charged to the standalone prefill timer. With refill
enabled, one group can span many admission batches. Use client timings
for individual response latency.

### Prompt state under slot pressure

The scheduler can reuse a completed prompt on an eligible synchronous
llama.cpp backend. The number of live sequence slots stays fixed. Host
checkpoints use a separate, opt-in byte budget shared across the scheduler.
Neither feature increases the GPU context or the scheduler page ceiling.

```mermaid
flowchart TD
    A[Tokenized text request] --> B{Eligible hybrid model with checkpoints?}
    B -->|Yes| C{Matching host state?}
    C -->|Yes| D[Restore into an empty slot]
    D --> E[Replay final token for fresh logits]
    C -->|No| F[Prefill and consider saving before final token]
    B -->|No| G{Reusable radix donor?}
    G -->|No| H[Prefill empty slot]
    G -->|Yes| I{Exact match and eligible full pool?}
    I -->|Yes| J[Transfer completed slot and page references]
    I -->|No| K[Copy surviving prefix into another slot]
    J --> L[Trim safely and evaluate remaining tokens]
    K --> L
    D -->|Restore failed| H
    E -->|Replay failed| H
    L -->|Trim failed| H
    H --> M[Decode]
    F --> M
    E --> M
    L --> M
```

A live transfer claims a completed generation and gives the incoming
request a fresh lease. A stale completion cannot release the next owner's
slot. The donor leaves the radix tree and the request takes its existing
page references. Full generation paths that overwrite sequence zero must
invalidate its idle donor. The scheduler checks the authenticated subject
and backend for reuse. Anonymous traffic shares one subject.

Hybrid and recurrent models may be unable to remove a generated suffix.
With a host budget, the scheduler stores the sequence immediately before
the final prompt token. A hit needs an equal token count and identical
saved prefix on the same backend and subject. A successful suffix replay
earns reuse credit. A failed restore or replay clears the slot and
recomputes the prompt. This path excludes sessions, split decode workers,
asynchronous execution and prompts shorter than 32 tokens. Host snapshot
selection uses least-recently-used eviction. Adaptive retention consults
the last 128 prompt observations before saving a snapshot or donating a
radix sequence under pressure. A fingerprint informs admission only.

A full pool can produce decode rows in arbitrary slot order. For one
token per distinct slot, the llama.cpp backend packs the rows in ascending
slot order to group consecutive KV streams. Each original request retains
its own logits index. Sampling follows the original request order.

Use [cache configuration](CONFIG_REFERENCE.md) to select a budget and
[cache replays](CACHE_BENCHMARK.md) to compare throughput, host RSS and
accepted reuse. The status command is `inferctl admin cache --table`.

### Completion token accounting

The batched executor counts tokens per active sequence. For individual
text generation and resumed decode the backend returns its count to
the caller alongside the text. This keeps usage, scheduler charges and
the remaining budget consistent when adjacent pieces merge or split
during re-tokenization. Direct and phased paths compare the cumulative
count across all fairness slices with the original `max_tokens` limit
to report `length`. An early stop below the limit reports `stop`.
The executor can still estimate usage for providers that omit the count.
See the [backend contract](BACKEND_DEVELOPMENT.md#counting-tokens-in-direct-generation)
and [GPU replay](LOCAL_SERVING.md#direct-generation-token-counts).

### Generation memory in the llama.cpp providers

Prompt processing and sampling have different capacity requirements.
A batch of 512 prompt tokens across eight slots needs up to eight
vocabulary rows when only the last position of each sequence requests
logits. The generation context sets `n_outputs_max = n_seq_max` and
`n_outputs_max_per_seq = 1`. The backend checks the row count before
submitting either a unified batch or a batched decode step. Separate
embedding contexts retain their own output policy.

```mermaid
flowchart LR
    P["512 prompt tokens"] --> F["Prefill across 8 sequences"]
    F --> KV["KV state for every position"]
    F --> L["Logits for 8 final positions"]
    L --> S["Sample up to 8 next tokens"]
    S --> D["Batched decode"]
    KV --> D
```

The cap reduces the worst-case compute graph reservation. The model
weights, KV precision, context and prompt batch size stay unchanged.
The effect depends on vocabulary size and the other buffers needed by
the model. The [local serving results](LOCAL_SERVING.md) distinguish
llama.cpp's compute buffer from sampled adapter memory. Native CUDA
allocates its own workspaces and weight layouts.

On the [R9700 Qwen4 run](LOCAL_SERVING.md#what-changed-in-memory), the
compute buffer fell from 511.95 to 173.19 MiB. The two GPU KV buffers
still used 320 and 80 MiB, and recurrent state used 504.75 MiB. At eight
clients the sampled dedicated memory peak above idle fell by 339 MiB.
The same output limit saved about 232 MiB of compute space on Qwen2.5
and 30 MiB on TinyLlama. This change targets temporary computation.
Sequence capacity still depends on the allocated KV and recurrent state.

The startup advisor estimates capacity independently. For a verified
single dense Llama or Qwen2 model with uniform F16 attention, the KV
estimate per slot is
`2 × tokens per slot × layers × KV heads × head width × 2 bytes`.
The factors of two represent keys plus values and the F16 scalar width.
The tested Qwen2.5 model uses 72 MiB per slot and TinyLlama uses 44 MiB
at 2,048 tokens. A hybrid model can also need recurrent state. Do not
apply the dense formula to Qwen4. Advisor estimates are planning aids
and do not measure allocations or resize the running server.

## 5) Model Routing and Capability Semantics

| Contract point | Behavior |
|---|---|
| Explicit model ID | Resolve exact model or fail fast |
| Default model path | Use configured default, then policy-governed compatible fallback if allowed |
| Capability gating | Reject incompatible backends before execution |
| Identity exposure | API/CLI expose requested backend, selected backend, provider, fallback, and reason |
| Strict-native policy | Requests can require native execution and return deterministic `backend_policy_violation` errors |

## 6) Backend Identity Contract

| Field | Meaning |
|---|---|
| `requested_backend` | backend hint from config/admin intent |
| `exposed_backend` | backend actually selected |
| `provider` | runtime provider path (`inferflux` or `llama_cpp`) |
| `fallback` | `true` when routing/policy changed the selected backend |
| `fallback_reason` | machine-visible reason for changed selection |

This contract is reflected in `/v1/models`, `/v1/models/{id}`, and `inferctl models`.

## 6.1) Backend Value Matrix

```mermaid
flowchart LR
    A[cuda request] --> B{inferflux ready + policy allows?}
    B -->|yes| C[inferflux_cuda]
    B -->|no| D[llama_cpp_cuda]
    E[rocm request] --> F[llama.cpp HIP behind the scheduler]
    G[mlx request] --> H{MLX build available?}
    H -->|yes| I[MLX-native loader + engine]
    H -->|no| J[llama.cpp compatibility fallback]
```

| Axis | `inferflux_cuda` provider | `llama_cpp_cuda` provider | `rocm` (llama.cpp HIP) | `mlx` |
|---|---|---|---|---|
| Primary value | Throughput/control path owned by InferFlux | Stable compatibility baseline and deterministic fallback | AMD GPU serving behind the InferFlux scheduler | Apple Silicon / Metal-aligned hardware breadth |
| Runtime core | `InferfluxCudaRuntime` + InferFlux CUDA loaders + metrics | llama.cpp runtime behind InferFlux control plane | llama.cpp GGML_HIP runtime behind InferFlux control plane | `MlxWeightLoader` + `MlxExecutionEngine`; GGUF delegates to the llama.cpp base |
| Strong today | Native safetensors path, [historical CUDA measurements](benchmarks.md), memory-first dequant policy, KV auto-tune metrics, explicit provider identity | Mature GGUF behavior, lower operational risk, broad compatibility | [R9700 concurrency results](LOCAL_SERVING.md), radix prefix cache and configurable admission | Real backend with factory selection and capability-guarded tests |
| Current limits | Async unified batch intentionally off (sync batched execution is faster); safetensors decode trails vLLM/SGLang — tracked as the open target | Lower headroom for first-party kernel/runtime innovation | Performance tuning is newer than the CUDA path | Not the current optimization focus; perf maturity behind CUDA |
| Operational role | Preferred when native is ready and policy allows | Compatibility/safety net when policy permits fallback | Primary AMD serving path | Hardware-breadth path |

The provider identifies the execution engine. The model file determines
the stored weight format and precision. Native `inferflux_cuda` can load
GGUF or FP16/BF16 safetensors. In the [RTX comparison](LOCAL_SERVING.md#timed-verification-after-the-token-fixes)
both `inferflux_cuda` and `llama_cpp_cuda` loaded identical Q4_K_M GGUF
weights. KV cache precision is a separate setting.
The [BF16 comparison](LOCAL_SERVING.md#native-bf16-safetensors-on-the-rtx-4000-ada)
also exercises original Hugging Face checkpoints. Native CUDA selects
the tokenizer and rotary layout when it loads the model. For Llama,
the original Q/K projections use split-half rotary pairs. The GGUF
converter reorders those rows for adjacent pairs.

```mermaid
flowchart LR
    HF["BF16 safetensors directory"] --> S["Safetensors loader and HF tokenizer"]
    G["Q4_K_M GGUF file"] --> N["Native GGUF loader and llama.cpp tokenizer"]
    G --> L["llama_cpp_cuda"]
    S --> C["inferflux_cuda"]
    N --> C
    C --> K["InferFlux CUDA kernels"]
    L --> P["llama.cpp CUDA kernels"]
```

The diagram shows the tested text-generation paths with fallback
disabled. A tokenizer log alone cannot identify the generation kernels.

Backend parity principles (from the retired Backend Parity design note):

1. Single control-plane path — scheduler, executor, and router do not branch on backend internals.
2. Sharded backend policy modules — backend selection and tuning live outside concrete backend implementations.
3. Hardware optimization stays local — CUDA/MLX/ROCm optimization hooks remain inside their backend classes.
4. Capability-first evolution — new backend features surface via traits/capabilities, not hard-coded checks.

## 6.2) Memory and State Lifecycle Contract

| Area | Current contract |
|---|---|
| Model format detection | Loader is selected from artifact structure and GGUF metadata rather than filename guesses |
| Model weights | Loaded once per model instance; treated as shared runtime state |
| Dequantized projections | Policy-scoped as `none`, `batch`, or `model`; native quantized path defaults to memory-first `none` |
| KV cache | Separate lifecycle from weights; precision is fixed at model-load scope |
| KV sizing | InferFlux CUDA can auto-tune max sequence length against a VRAM budget and exports planning metrics |
| Prefix reuse | Radix-trie prefix cache (`RadixPrefixCache`) with backend-verified KV consistency and balanced acquire/release accounting |
| Session reuse | Optional leases keyed by cache subject and `session_id`, bound to the original backend and disabled in decode-worker mode |
| Slot lifecycle | Universal slot manager with generation counters; stale-KV reuse and hybrid-memory trim fixed (#162) |

## 7) Distributed Runtime Status

| Area | Current state |
|---|---|
| Topology foundation | `ParallelContext` and split prefill/decode roles exist |
| KV transport | In-process channel path plus SHM-backed transport exist |
| Ticket lifecycle | Enqueue, acknowledge, commit, and timeout states are tracked and exported |
| Health semantics | Decode nodes gate on loaded model, live workers, transport timeout streak/debt, and admin pools visibility |
| Admission semantics | Optional fail-closed generation admission can stop new work when distributed transport is degraded |
| Missing for maturity | Sequence ownership cleanup, decode-worker session reuse, multi-process proof, and CI fault matrix |

## 8) Admin Control Plane Contract

| Domain | Endpoint family |
|---|---|
| Guardrails | `/v1/admin/guardrails` |
| Rate limits | `/v1/admin/rate_limit` |
| API keys | `/v1/admin/api_keys` |
| Model operations | `/v1/admin/models`, `/v1/admin/models/default` |
| Routing policy | `/v1/admin/routing` |
| Cache operations | `/v1/admin/cache`, `/v1/admin/cache/warm` |
| Pool/runtime health | `/v1/admin/pools` |

See [API Surface](API_SURFACE.md) for the full method matrix.

## 9) Operational Invariants

1. No request enters backend execution before auth/scope checks pass.
2. Scheduler enforces batch/token limits before dispatch.
3. Capability mismatches are rejected during routing, not discovered late in streaming.
4. Backend/provider identity remains machine-visible across API and CLI surfaces.
5. Native throughput optimization must not rely on per-step async fragmentation.
6. Decode-node readiness requires both loaded weights and all configured workers alive.
7. Distributed transport degradation can surface in `/readyz`, `/v1/admin/pools`, and optionally generation admission.

## 10) Extension Points

| Extension | Where to add it |
|---|---|
| New backend provider | `runtime/backends/` + backend factory + capability map |
| New routing policy | scheduler/router + `/v1/admin/routing` |
| New admin domain | HTTP admin handlers + `inferctl admin` |
| New metrics family | `server/metrics/*` + [MONITORING](MONITORING.md) |
| New request feature | request schema + scheduler requirements + capability gating |

## 11) What This Doc Does Not Do

This doc is the runtime contract, not the benchmark log. Historical perf snapshots and one-off evidence belong in [ARCHIVE_INDEX](ARCHIVE_INDEX.md).

## 12) Related Docs

- [PRODUCT](PRODUCT.md) (vision + product envelope)
- [Roadmap](Roadmap.md)
- [TechDebt_and_Competitive_Roadmap](TechDebt_and_Competitive_Roadmap.md)
- [MONITORING](MONITORING.md)
- Historical safetensors performance plan: [ARCHIVE_INDEX](ARCHIVE_INDEX.md) (deleted; findings in [benchmarks](benchmarks.md))
