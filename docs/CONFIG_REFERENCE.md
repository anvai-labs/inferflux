# Configuration Reference

**Status:** Canonical (OSS)

## 1) Config Map (Infographic First)

```mermaid
mindmap
  root((InferFlux Config))
    server
      host
      http_port
      max_concurrent
      enable_metrics
    models
      id
      path
      format
      backend
      default
    runtime
      backend_priority
      backend_exposure
      capability_routing
      scheduler
      paged_kv
      cuda
    auth
      api_keys
      rate_limit_per_minute
      oidc_issuer
      oidc_audience
    guardrails
      blocklist
      opa_endpoint
    logging
      level
      format
      audit_log
```

## 2) File + Precedence Contract

| Source | Typical path / usage | Priority |
|---|---|---:|
| Environment variables | `INFERFLUX_*`, `INFERCTL_API_KEY` | 1 (highest) |
| CLI flags | `--config ...` and runtime command flags | 2 |
| YAML config | `config/server.yaml` or custom file | 3 |
| Built-in defaults | compile/runtime defaults | 4 |

```mermaid
flowchart LR
    A[Env Vars] --> D[Active Config]
    B[CLI Flags] --> D
    C[YAML File] --> D
    E[Defaults] --> D
```

## 3) Top-Level Schema (What Matters Most)

| Key | Required | Purpose |
|---|---|---|
| `server` | Yes | host/port/metrics/tracing switches |
| `models` | Yes | one or more model definitions |
| `runtime` | Yes | backend selection, batching, cache, CUDA |
| `auth` | Yes | API keys, OIDC, rate limits |
| `guardrails` | Recommended | blocklist and optional OPA policy endpoint |
| `logging` | Yes | level/format/audit log path |
| `registry` | Optional | hot-reload model registry polling |
| `tls` | Optional | TLS listeners — dedicated HTTPS listener (`port`) or legacy same-port wrap (`enabled`) |

## 4) Minimal Working Profiles

### CPU profile

```yaml
server:
  host: 0.0.0.0
  http_port: 8080
  enable_metrics: true

models:
  - id: llama3-8b
    path: models/Meta-Llama-3-8B-Instruct.Q4_K_M.gguf
    format: gguf
    backend: cpu
    default: true

runtime:
  backend_priority: [cpu]
  scheduler:
    max_batch_size: 4
    max_batch_tokens: 8192
    min_batch_size: 1
    batch_accumulation_ms: 0
    session_handles:
      enabled: false
      ttl_ms: 300000
      max_sessions: 1024
  paged_kv:
    cpu_pages: 4096
    eviction: lru

auth:
  api_keys:
    - key: dev-key-123
      scopes: [generate, read, admin]
  rate_limit_per_minute: 120
```

### Optional endpoint request admission on one listener

`auth.endpoint_limits` adds startup-only per-subject buckets to the existing
shared request ceiling. It does not create another listener or change model/GPU
placement. Omit the field to retain existing admission and response defaults.

```yaml
auth:
  rate_limit_per_minute: 600
  endpoint_limits:
    generation: {requests_per_minute: 120, burst: 2}
    embeddings: {requests_per_minute: 480, burst: 8}
```

These are illustrative policy values, **not measured model capacity**. Both exact
POST routes `/v1/completions` and `/v1/chat/completions` share `generation`;
`POST /v1/embeddings` uses `embeddings`. Other authenticated routes use only the
shared bucket. Each admitted call costs one request from every applicable bucket;
a rejection debits none. Invalid credentials are rejected before rate admission.
An authenticated call with insufficient route scope or malformed input is still
subject to admission, as before. Readiness/liveness and CORS preflight retain
their existing exemption.

A configured class requires integer `requests_per_minute` and `burst`, with
`0 < burst <= requests_per_minute`. Unknown classes/fields, duplicate keys,
empty/null mappings, missing fields and invalid values fail startup explicitly.
Duplicate enclosing `auth`, `endpoint_limits`, or `rate_limit_per_minute` keys
also fail when endpoint policy is present anywhere in the document.
One class may be omitted; its requests still consume the shared bucket. With any
endpoint policy, the effective shared limit must be positive; disabling it through
the legacy admin API is rejected. Endpoint caps are never written to PolicyStore
or changed through that API. Restart with an updated YAML to change them.

The shared ceiling is per authenticated subject across endpoints, not an overall
server/GPU ceiling. It retains the existing burst equal to its per-minute limit.
An endpoint bucket refills at `requests_per_minute / 60` requests/s up to `burst`.
Limits are in-memory and reset on restart; replicas have independent buckets.
A gateway using one upstream identity shares that identity's origin allowance.

For the shared ceiling, a positive persisted PolicyStore value overrides the
YAML/environment setting; the environment overrides YAML. Inspect the effective
admin response before sizing a test. A persisted shared limit of 120/minute still
restricts combined sustained traffic to 2/s, even with a 480/minute embedding cap.
Changing the shared ceiling preserves endpoint balances. Requests already admitted
are unaffected by later policy updates.

This increment controls request rate and burst only. Keep the existing scheduler,
HTTP worker and queue controls; endpoint-specific concurrent execution limits and
model overrides are not configured by this field. See
[AdminGuide](AdminGuide.md#endpoint-admission-rollout) for capacity acceptance.

### NVIDIA CUDA + GGUF llama.cpp compatibility profile

```yaml
models:
  - id: llama3-8b
    path: models/Meta-Llama-3-8B-Instruct.Q4_K_M.gguf
    format: gguf
    backend: llama_cpp_cuda
    default: true

runtime:
  backend_priority: [cuda, cpu]
  cuda:
    enabled: true
    attention:
      kernel: auto
    flash_attention:
      enabled: true
      tile_size: 128
  scheduler:
    max_batch_size: 16
    max_batch_tokens: 8192
    min_batch_size: 1
    batch_accumulation_ms: 5
    session_handles:
      enabled: false
      ttl_ms: 300000
      max_sessions: 1024
```

### NVIDIA CUDA + safetensors native profile

```yaml
models:
  - id: qwen2.5-3b
    path: models/qwen2.5-3b-safetensors/
    format: safetensors
    backend: inferflux_cuda
    default: true

runtime:
  backend_priority: [cuda, cpu]
  backend_exposure:
    prefer_inferflux: true
    allow_llama_cpp_fallback: true
    strict_inferflux_request: false
```

## 5) Model Format / Backend Contract

| Model format | Recommended backend | Notes |
|---|---|---|
| `gguf` | `llama_cpp_cuda` or `cpu` | `inferflux_cuda` also has a native GGUF loader for supported models |
| `safetensors` | `inferflux_cuda` | point to the model directory with the checkpoint, configuration and tokenizer |
| `hf` | `cuda` or `cpu` | resolved to local model format |
| `auto` | `cuda`/`cpu` | format inferred from path |

### Verify native CUDA precision

`backend: inferflux_cuda` selects the execution engine. For a native
BF16 run, select `format: safetensors` and point `path` at a directory
with BF16 tensors and `torch_dtype: bfloat16` in `config.json`. A
`.gguf` file instead selects the native GGUF loader. Setting
`runtime.cuda.kv_cache_dtype` controls the key/value cache only.

Use `inferctl models --id "$MODEL" --json` to check `backend`, `format`,
`effective_load_path` and `backend_exposure.fallback`. Check the server
log for the loader, weight upload and `Inference dtype` line. For the
BF16 path on a supported GPU, look for `uploading weights as BF16` and
`Inference dtype: bf16`. Verify `kv_dtype` separately. The safetensors
container alone does not establish the stored precision. See the
[RTX 4000 Ada results](LOCAL_SERVING.md#native-bf16-safetensors-on-the-rtx-4000-ada)
for the measured throughput and memory cost of each path.

## 6) Backend Exposure Policy Contract

```yaml
runtime:
  backend_exposure:
    prefer_inferflux: true
    allow_llama_cpp_fallback: true
    strict_inferflux_request: false
```

| Key | Behavior |
|---|---|
| `prefer_inferflux` | choose inferflux provider when eligible |
| `allow_llama_cpp_fallback` | allow fallback to llama.cpp path when inferflux is unavailable |
| `strict_inferflux_request` | explicit `inferflux_cuda` requests fail fast if the inferflux path is not ready |

Legacy backend ids still canonicalize to `inferflux_cuda` and `llama_cpp_cuda`, but legacy backend-exposure keys have been removed. Use `prefer_inferflux` and `strict_inferflux_request` in active configs.

When strict mode is enabled, unsupported explicit native requests fail with `422 backend_policy_violation`.

For `backend: cuda` requests, runtime fallback order is:
`inferflux_cuda` -> `llama_cpp_cuda` -> `rocm` (if compiled) -> `mlx` (if compiled) -> `mps` (if compiled) -> `cpu`.

`runtime.backend_priority` accepts two forms: a YAML sequence
(`[inferflux_cuda, llama_cpp_cuda, cpu]`) or a scalar comma-separated string
(`"inferflux_cuda,llama_cpp_cuda,cpu"`) — the same syntax as the
`INFERFLUX_BACKEND_PRIORITY` environment variable, which overrides both.

## 7) Runtime Tuning Cheat Sheet

### Scheduler

| Key | Default pattern | Tuning intent |
|---|---|---|
| `runtime.scheduler.max_batch_size` | 4-16 | raise for throughput if latency budget allows |
| `runtime.scheduler.max_batch_tokens` | 8192 | cap per-batch token memory pressure |
| `runtime.scheduler.min_batch_size` | 1 | keep low for responsiveness or raise toward `max_batch_size` to group concurrent GPU requests |
| `runtime.scheduler.batch_accumulation_ms` | 0-5 | small wait to form better batches; **GPU concurrent serving: 50-100 ms** so a gathering wave can arrive (measured on the R9700: `min_batch_size=16, batch_accumulation_ms=100` took the 48×256 c=16 battery from 741 to 1067 tok/s, +44%, vs 992 for stock llama-server on the same hardware; cost is up to the window in first-token latency for a lone request — measured TTFT ~170 ms). Single-stream latency-sensitive deployments keep the low defaults |
| `runtime.scheduler.policy` | `priority_age` | queue ranking policy (`priority_age`, `lpm_priority`, `throughput_balanced`) |
| `runtime.scheduler.decode_refill` | `false` | allow queued text prompts to use vacant rows between local decode steps |
| `runtime.scheduler.batch_refill_prefill` | `false` | evaluate consecutive replacement prompts together on a synchronous local backend when their complete suffixes fit |
| `runtime.scheduler.interleave_refill_prefill` | `false` | include replacement prompt chunks in synchronous local decode calls when refill is enabled |
| `runtime.scheduler.max_decode_refill_requests` | `0` | maximum number of later prompt admissions while an individual request is decoding. Zero allows unlimited admissions when refill is enabled |
| `runtime.scheduler.min_decode_steps_per_refill` | `0` | positive values require this many decode steps before each single replacement. Zero permits multiple replacements at any eligible step |
| `runtime.scheduler.decode_burst_tokens` | `0` | decode burst cap per executor pass (`0` disables burst slicing); applies only to KV-resumable phased decode — requests on the legacy full-`Generate()` path (logprobs/structured output) always run their whole decode budget in one pass |
| `runtime.scheduler.decode_pool_size` | `1` | dedicated decode lane count (0 = inline on worker loop, 1+ = decode threads; 1 is default/arch recommendation) |
| `runtime.scheduler.chunked_prefill_tokens` | `512` | max tokens submitted per prefill chunk in mixed execution |
| `runtime.scheduler.mixed_prefill_budget_ratio` | `1.0` | fraction (`0.0-1.0`) of token budget reserved for prefill in mixed steps |
| `runtime.scheduler.session_handles.enabled` | `false` | optional `session_id -> sequence slot` mapping layer |
| `runtime.scheduler.session_handles.ttl_ms` | `300000` | TTL for idle session mappings |
| `runtime.scheduler.session_handles.max_sessions` | `1024` | upper bound on concurrently tracked sessions |

The scheduler caps the preferred batch size at the effective maximum after
applying backend sequence limits. In the prefill queue the oldest waiting
request sets the accumulation deadline. Time spent behind an executing batch
counts toward that window. Once the queue reaches half the target, the
worker allows up to 5 ms for replacements, capped by the configured window.
A full batch or a local resumed decode skips the extra wait.

Set `INFERFLUX_SCHED_DECODE_REFILL=true` to try refill without changing
YAML. The environment variable takes precedence. Set it to `false` and
restart to return to dispatch-only admission. Refill applies to a single
local backend with no split handoff, session handles, distributed ranks,
decode bursts, preemption or fairness timeslices. A higher-ranked request
that needs separate execution or exceeds the available token budget waits
for normal dispatch and blocks lower-ranked replacements.

To limit interruptions, set `runtime.scheduler.decode_refill` to `true` and
`runtime.scheduler.max_decode_refill_requests` to `1`. The corresponding
environment override is `INFERFLUX_SCHED_MAX_DECODE_REFILL_REQUESTS`.
The limit counts prompts across all vacant slots and decode steps. With
three slots free and a limit of one, only one replacement can enter while
the original request is still decoding. Each replacement starts with a
fresh allowance. Queued requests remain eligible for normal dispatch.
The limit bounds the number of admissions. Prompt lengths still affect
the time spent waiting.

To space interruptions across a longer generation, try
`INFERFLUX_SCHED_MIN_DECODE_STEPS_PER_REFILL=2` with refill enabled.
The group completes two decode steps before the first replacement and
two more before each later replacement. Only one prompt enters at a time,
even with multiple vacant rows. A missed opportunity stays available
until the scheduler selects a prompt. Idle steps cannot accumulate a
burst of replacements. The per-request limit above still applies.
Larger intervals can increase queue time for short replies. Set the
interval to zero to disable pacing.

To batch standalone replacement prompts, enable `decode_refill` and
`batch_refill_prefill` or use `INFERFLUX_SCHED_BATCH_REFILL_PREFILL=true`
with refill enabled. Leave `interleave_refill_prefill` off. Interleaving
takes precedence if both are set. The scheduler never waits to form a
group. It packs consecutive suffixes up to the smaller of the backend
token capacity and `chunked_prefill_tokens`. A single oversized prompt
keeps its normal chunked path. A positive `min_decode_steps_per_refill`
or an admission limit of one prevents multi-prompt groups.

Use these counters to check whether the workload actually benefits from
grouping. Compare their deltas over the same interval.

| Counter | Meaning |
| --- | --- |
| `inferflux_scheduler_refill_prefill_batches_total` | Backend calls with two or more standalone replacement prompts |
| `inferflux_scheduler_refill_prefill_rows_total` | Prompt rows in these calls |
| `inferflux_scheduler_refill_prefill_retries_total` | Rows replayed individually following a failed or incomplete call |

Set `batch_refill_prefill=false` to revert to one prompt at a time.
Measure output quality, throughput and tail latency on your model before
enabling it. Grouping changes batch shapes and can affect token selection.

For experimental synchronous interleaving, enable both `decode_refill`
and `interleave_refill_prefill`. The latter has an environment override
`INFERFLUX_SCHED_INTERLEAVE_REFILL_PREFILL`. Initial prompt evaluation
keeps its existing path. For replacements the executor reserves one token
per live decode, then divides the mixed step budget across waiting prompt
chunks. For example, with a 512-token backend, `chunked_prefill_tokens=512`
and `mixed_prefill_budget_ratio=0.25`, three live decodes leave 125 tokens
for prompt work. Each prompt gets at least one token, subject to the hard
backend capacity.

Check `inferflux_scheduler_decode_step_loops_total{mode="mixed_refill"}`
for synchronous calls containing both phases. Compare output quality as
well as latency before deployment. Different batch shapes can change
generated answers. Set `interleave_refill_prefill=false` to restore
standalone prompt evaluation on synchronous backends.

Inspect `inferflux_scheduler_decode_assembly_selected_total` with
`mode="local_refill"` for the number of admission events by size bucket.
Compare client p95 and throughput with the same inputs before enabling
refill in production. Synchronous prompt evaluation can delay active
generations. Clients waiting for a whole wave cannot supply replacements.

Use `inferflux_scheduler_phased_time_us_total` to compare cumulative wall
time across completed unified phased groups. The `backend` phase covers
backend calls including mixed prompt work. The `admission` phase covers
refill checks and any standalone replacement prefill. The `other` phase
includes batch assembly, token callbacks and delivery. The three phases
exclude initial standalone prompt evaluation and queue waits. Standalone
refill prefill also contributes to `inferflux_prefill_duration_ms`, so
adding that histogram's sum to admission time would count work twice.

Session handle contract:
- API behavior remains stateless by default.
- `session_id` support is opt-in and only active when `session_handles.enabled=true`.
- Session leases use the authenticated cache subject and session ID together.
  When a gateway shares one credential across users, assign a separate
  session ID per conversation. A model switch or a new backend instance
  requires fresh prefill.
- KV dtype stays server/model-load scoped (`runtime.cuda.kv_cache_dtype`), not per request/session.
- `runtime.scheduler.policy` can be overridden with `INFERFLUX_SCHED_POLICY`.

Gateway-fronted deployments (recommended posture when a proxy such as Sandhi fronts
InferFlux and stamps `x-inferflux-session-id`):
- Set `runtime.scheduler.session_handles.enabled: true` when retained session leases
  are desired. Without it the affinity header does not retain a session lease;
  global radix prefix reuse can still produce `prompt_tokens_details.cached_tokens`.
  Verify effective configuration and sequence capacity before changing this setting.
- Size `max_sessions` (default 1024) for peak concurrent agent **conversations**, not
  requests: a lease is held per session id across its turns, while many requests may
  share one conversation. When the cap is hit, the least-recently-used **idle** lease is
  evicted (its KV state is released); leases with an in-flight request are never evicted,
  and if every lease is busy the new session is admitted stateless instead of blocking.
- Idle leases expire after `ttl_ms` (default 300000 = 5 min) — a conversation idle longer
  than the TTL loses its KV state and pays a full prefill on its next turn.
- Expect one TCP connection per streaming call: SSE responses close the connection after
  the stream terminates, so a gateway pays a handshake per streamed turn. Known behavior;
  keep-alive across streams is not implemented.

Scheduler mixed-step env overrides:
- `INFERFLUX_SCHED_DECODE_BURST_TOKENS`, `INFERFLUX_SCHED_CHUNKED_PREFILL_TOKENS`, `INFERFLUX_SCHED_MIXED_PREFILL_BUDGET_RATIO` retune the mixed-step knobs above without editing YAML.
- Native stepwise burst env override: `INFERFLUX_NATIVE_BURST_CHUNK_TOKENS`.
  Current sensible default for the March 27 WSL2/native CUDA burst solution is `4`.
  Use `2` for low-concurrency interactive traffic and keep `8` for explicit high-concurrency experiments only.
- Keep `runtime.scheduler.decode_burst_tokens=0` unless you are explicitly testing scheduler fairness slices; it is not the same knob as `INFERFLUX_NATIVE_BURST_CHUNK_TOKENS`. Since the stateless-Generate fix, a nonzero value can no longer slice logprobs/structured-output requests into full re-prefills, but phased decode still yields every N tokens — set it only when you want that fairness cadence.

### Prefix reuse across requests

These startup settings apply to eligible phased requests. Changing them
requires a server restart. Each environment variable overrides the YAML key
in the same row.

| Runtime key | Default | Environment variable | Effect |
|---|---|---|---|
| `runtime.prefix_cache_capacity` | `256` | `INFERFLUX_PREFIX_CACHE_CAPACITY` | Limit radix nodes and separately cap the number of host checkpoints. Zero disables both stores and adaptive retention. |
| `runtime.prefix_checkpoint_mib` | `0` | `INFERFLUX_PREFIX_CHECKPOINT_MIB` | Limit host storage for prompt checkpoints in MiB. Zero disables checkpoints. |
| `runtime.adaptive_prefix_retention` | `false` | `INFERFLUX_ADAPTIVE_PREFIX_RETENTION` | Under slot pressure or before saving a host checkpoint, wait for a repeat before retaining a new prompt. |

For example, to try checkpoints on a hybrid model with a 512 MiB host budget,
start with the following settings.

```yaml
runtime:
  prefix_cache_capacity: 256
  prefix_checkpoint_mib: 512
  adaptive_prefix_retention: true
```

The checkpoint budget is a nonnegative integer. Startup rejects malformed
values and sizes that overflow when converted to bytes. State is saved on
demand, with space charged for the serialized state, tokens, subject and
entry. Allow additional memory for the allocator and normal serving. An
oversized entry is skipped. The cap does not increase GPU sequence slots.

On eligible synchronous llama.cpp hybrid or recurrent models, enabling either
option bypasses retention of completed sequences that cannot be trimmed
safely. A positive budget allows snapshots immediately before the last
prompt token for prompts of at least 32 tokens. A restore requires the same
backend, request subject and matching saved tokens. The checkpoint cache
separates OIDC subjects from API key identities and the shared anonymous
identity. The server replays the final token. With adaptive retention enabled,
checkpoint admission waits for a second recent observation of the same prompt.
The third request can then reuse the saved state. For ordinary radix reuse the
repeat requirement applies under slot pressure. Check the actual reuse with
`usage.prompt_tokens_details.cached_tokens` and the [admin cache status](API_SURFACE.md).

For a comparison with cross-request reuse disabled, set
`INFERFLUX_PREFIX_CACHE_CAPACITY=0` and leave session handles off. This
preserves each active request's own generation KV. To restore the defaults,
remove all three overrides and restart with the default YAML values.

### KV cache

| Key | Default pattern | Tuning intent |
|---|---|---|
| `runtime.paged_kv.cpu_pages` | 32 if omitted, capped at the configured maximum | initial host pages, fixed if explicitly set without a maximum |
| `runtime.paged_kv.max_cpu_pages` | 1,024 when neither key is set | ceiling for on-demand growth |
| `runtime.paged_kv.eviction` | `lru` | eviction strategy (`lru` or `clock`) |

To start small and allow bursts of longer prompts, set both values.

```yaml
runtime:
  paged_kv:
    cpu_pages: 32
    max_cpu_pages: 1024
```

- With neither key set, the server uses the values above. If only the
  maximum is set, it starts at the smaller of 32 and that maximum.
- Existing explicit `cpu_pages` budgets stay fixed unless you set a
  higher maximum. This includes the 4,096 pages in `config/server.yaml`.
  Use equal values for a fixed pool. Set a positive maximum at least as
  large as the initial count. The server rejects inconsistent limits.
- `INFERFLUX_KV_CPU_PAGES` and `INFERFLUX_KV_MAX_CPU_PAGES` override
  the respective YAML settings. Restart the server to change the limits.
- Inspect `memory.paged_kv` with `inferctl admin cache --status`.
  `total_blocks` is the current logical capacity, `max_blocks` is its
  ceiling and `used_blocks` includes pages held for prefix reuse.

For a cold prompt the scheduler requests `ceil(prompt_tokens / 16) + 1`
logical pages, counting the rendered prompt. Eight 256-token inputs need
136 pages, and eight 1,024-token inputs need 520. Leave room for retained
prefixes and other active requests. The eight-client tests reached
585 pages with one incoming reservation before prefix retirement.
The scheduler first uses free pages,
then grows by the shortfall if the entire request fits under the ceiling.
If the reservation still fails, the scheduler tries individual generation.
Rows already selected keep their pages. When sequence zero is busy,
llama.cpp fallback can return [`sequence_overloaded`](API_SURFACE.md#sequence-overload).

Each primary page holds 16 KiB of host data when allocated. At 1,024
pages that is up to 16 MiB of primary data. Swap storage, bookkeeping
and the rest of the process are additional. The server releases extra
page buffers when their final reference goes away. Logical capacity
remains at its high-water mark. The allocator may retain freed memory.
This setting does not change GPU context, KV precision or sequence slots.
See the [measured page counts](LOCAL_SERVING.md#automatic-page-growth)
and [throughput with fixed and growing pools](LOCAL_SERVING.md#page-budget-controls-on-tinyllama).

### CUDA

| Key | Default pattern | Tuning intent |
|---|---|---|
| `runtime.cuda.enabled` | `true` on GPU nodes | enable accelerator path |
| `runtime.cuda.attention.kernel` | `auto` | kernel selection policy |
| `runtime.cuda.flash_attention.enabled` | `true` on SM>=8.0 | throughput uplift on supported GPUs |
| `runtime.cuda.kv_cache_dtype` | `auto` | KV precision policy (`auto`, `fp16`, `bf16`, `int8`, `fp8`) |
| `runtime.cuda.dequantized_cache_policy` | `none` | GGUF dequant cache lifecycle (`none` memory-first default, `batch` batch-boundary cleanup, `model` reuse-heavy) |
| `runtime.cuda.quantized_runtime.require_fused_matmul` | `false` | fail startup unless fused quantized matmul strategy is selected |
| `runtime.cuda.phase_overlap.enabled` | `true` for mixed workloads | prefill/decode overlap |
| `runtime.cuda.phase_overlap.min_prefill_tokens` | `256` | overlap trigger threshold |

Native CUDA starts with `max_batch=16` and `max_seq=1024` before tuning.
The executor enforces a minimum of four slots and caps sequence length
at the model's position limit when known. Check the startup KV allocation
plan and `inferctl models --id "$MODEL" --json` for effective capacity.
The [local serving measurements](LOCAL_SERVING.md) explicitly requested
eight slots of 2,048 tokens for all GPU paths.

### HTTP Server

#### TLS listeners

Two mutually exclusive TLS modes share one certificate pair:

| Mode | Config | Behavior |
|---|---|---|
| Dedicated listener | `tls.port: 8443`, `tls.bind_host`, `tls.cert_path`, `tls.key_path` | `server.http_port` stays **plain HTTP** (loopback gateway hop); HTTPS is served on `bind_host:port` with the same route table. Certificate/key problems or port conflicts **abort startup** (fail closed) — an explicit operator contract never silently downgrades to plaintext. |
| Legacy same-port wrap | `tls.enabled: true`, `tls.cert_path`, `tls.key_path` | TLS wraps the main listener itself; certificate problems **silently fall back to plain HTTP** (historical behavior, preserved). |

Setting `tls.enabled` together with `tls.port` warns and ignores `enabled` — the main
listener stays plain and the dedicated HTTPS listener serves.

Client verification (mTLS) is not supported in either mode; TLS is one-way server
authentication. Clients verify the server certificate against their private-CA trust
store (e.g. `SSL_CERT_FILE` / system CA bundle).

| Environment variable | Overrides |
|---|---|
| `INFERFLUX_TLS_PORT` | `tls.port` |
| `INFERFLUX_TLS_BIND_HOST` | `tls.bind_host` |
| `INFERFLUX_TLS_ENABLED` | `tls.enabled` (legacy mode) |
| `INFERFLUX_TLS_CERT_PATH` | `tls.cert_path` |
| `INFERFLUX_TLS_KEY_PATH` | `tls.key_path` |
| `INFERFLUX_TLS_PORT_OVERRIDE` | `tls.port` (tests/CI; a value > 0 also enables the dedicated listener) |

| Key | Default pattern | Tuning intent |
|---|---|---|
| `INFERFLUX_HTTP_WORKERS` | `16` | increase for high concurrency non-streaming workloads |
| `INFERFLUX_HTTP_SEND_TIMEOUT_SEC` | `30` | socket send deadline (SO_SNDTIMEO); a stalled SSE client is cut off instead of blocking a decode worker forever — raise for very slow clients on large non-streaming responses |
| `INFERFLUX_HTTP_RECV_TIMEOUT_SEC` | `120` | socket receive deadline (SO_RCVTIMEO); bounds idle keep-alive connections (slowloris protection) — raise for clients that upload very large request bodies slowly |
| `INFERFLUX_HTTP_MAX_PENDING_CONNECTIONS` | `256` | accept-queue bound; connections beyond it are closed at accept. Raise only with a matching worker count |

**Performance notes**:
- Non-streaming requests block worker threads via `future.get()` until completion
- More workers = more concurrent non-streaming capacity (4 workers → 2 tok/s, 16 workers → ~8 tok/s for 8 concurrent requests)
- Streaming requests are async and don't block workers (unlimited concurrent capacity)
- Formula: `workers >= expected_concurrent_non_streaming_requests`

**Trade-offs**:
- Each worker thread requires stack memory (~8 MB default)
- More workers = higher memory footprint
- Context switching overhead with very high worker counts (>64)

**Example usage**:
```bash
# High concurrency non-streaming workload
INFERFLUX_HTTP_WORKERS=32 ./build/inferfluxd --config config/server.yaml

# Memory-constrained environment
INFERFLUX_HTTP_WORKERS=8 ./build/inferfluxd --config config/server.yaml
```

## 8) Auth + Policy Contract

| Area | Key(s) | Minimal production stance |
|---|---|---|
| API keys | `auth.api_keys` | remove dev keys; least-privilege scopes |
| Rate limiting | `auth.rate_limit_per_minute` | set non-zero per-key limit |
| OIDC | `auth.oidc_issuer`, `auth.oidc_audience` | set for federated identity deployments |
| Guardrails | `guardrails.blocklist` | non-empty blocklist baseline |
| OPA | `guardrails.opa_endpoint` | set when external policy engine is required |

OIDC validation requires a nonempty string subject, exact issuer and audience, and
an integer expiration strictly later than the current time. Optional `nbf` must
also be an integer and must not be in the future. Missing, malformed, overflowing
or expired claims fail authentication; no shared fallback subject is created.
Tokens above 16 KiB and malformed header/payload structures are rejected without
propagating JSON type exceptions. Failed validation clears the output identity.

These claim checks do not establish Kanidm deployment acceptance. Discovery/JWKS
compatibility, ES256 support, TLS hostname verification, explicit OIDC-only policy
and safe API-key audit identity remain separate co-design work before cutover.

Scope contract:

| Scope | Allows |
|---|---|
| `generate` | completion/chat generation |
| `read` | model list/detail + embeddings |
| `admin` | `/v1/admin/*` operations |

## 9) Logging + Metrics Contract

| Area | Key(s) | Recommendation |
|---|---|---|
| Metrics | `server.enable_metrics` | keep `true` in all envs |
| Tracing | `server.enable_tracing` | enable where OTEL collector exists |
| Log level | `logging.level` | `info` prod, `debug` for incident windows |
| Log format | `logging.format` | `json` in production |
| Audit log | `logging.audit_log` | durable, writable path |

## 10) Environment Override Map

| Variable | Overrides |
|---|---|
| `INFERFLUX_TLS_PORT` | `tls.port` (dedicated HTTPS listener; `0` disables it) |
| `INFERFLUX_TLS_BIND_HOST` | `tls.bind_host` |
| `INFERFLUX_TLS_ENABLED` | `tls.enabled` (legacy same-port TLS mode) |
| `INFERFLUX_TLS_CERT_PATH` | `tls.cert_path` |
| `INFERFLUX_TLS_KEY_PATH` | `tls.key_path` |
| `INFERFLUX_MODEL_PATH` | default model path |
| `INFERFLUX_MODELS` | multi-model config string |
| `INFERFLUX_CUDA_STRICT` | fail model load if InferFlux CUDA runtime reports fallback |
| `INFERFLUX_DISABLE_INFERFLUX_CUDA` | force InferFlux CUDA runtime readiness to false |
| `INFERFLUX_CUDA_DEQUANT_CACHE_POLICY` | `runtime.cuda.dequantized_cache_policy` |
| `INFERFLUX_CUDA_MMQ_MMA` | mma.sync int8 tensor-core MMQ family, M >= min-batch (Q4_K gate/up+QKV+o+down-proj, Q6_K down-proj); `0` reverts to the dp4a tier (`1` default) |
| `INFERFLUX_CUDA_MMQ_MMA_MIN_BATCH` | minimum decode batch for the MMA down-proj/lm-head tier (`4` default) |
| `INFERFLUX_CUDA_MMQ_MMA_MAX_BATCH` | upper decode batch bound of the MMA tier (`16` default) |
| `INFERFLUX_CUDA_MMQ_MMA_MAX_PREFILL_BATCH` | prefill-chunk M cap for the Q4_K MMA family (`512` default) |
| `INFERFLUX_CUDA_WIDE_GATE_UP` | wide-load (uint4) fused gate/up MMVQ kernel for M<=8 (`1` default; `0` opts out) |
| `INFERFLUX_CUDA_WIDE_ACCUM` | wide-load o_proj residual accumulate kernel (`1` default; `0` opts out) |
| `INFERFLUX_CUDA_KV_MAX_BATCH` | InferFlux CUDA KV cache `max_batch` hard override |
| `INFERFLUX_CUDA_KV_MAX_SEQ` | InferFlux CUDA KV cache `max_seq` hard override (disables seq auto-tune). **Default per-slot context is 1,024 tokens** (16 slots × 1,024 = 604 MB); sequences exceeding the slot extent fail cleanly (prefill guard + decode assembly guard; no context shift) — raise this for long-context workloads |
| `INFERFLUX_CUDA_KV_AUTO_TUNE` | enable/disable InferFlux CUDA KV seq auto-tuning (`true` default) |
| `INFERFLUX_CUDA_KV_BUDGET_MB` | explicit KV budget in MiB for auto-tuning |
| `INFERFLUX_CUDA_KV_FREE_MEM_RATIO` | fraction of free VRAM used as KV budget when explicit budget is unset (`0.30` default) |
| `INFERFLUX_CUDA_REQUIRE_FUSED_MATMUL` | `runtime.cuda.quantized_runtime.require_fused_matmul` |
| `INFERFLUX_DISABLE_CUDA_GRAPH` | disable decode CUDA graph capture/replay (graphs otherwise capture per decode width and replay via the device token relay) |
| `INFERFLUX_DISABLE_DECODE_RELAY` | disable the device-side decode token relay (`DeviceTokenRelayKernel` + fingerprint-guarded graph replay); forces the full H2D metadata upload every decode step. Validation kill switch — engaged replays are visible as `inferflux_scheduler_decode_relay_replays_total` in `/metrics` |
| `INFERFLUX_LLAMA_MAX_PARALLEL_SEQS` | llama.cpp wrapper `n_seq_max` — partitions the context across sequences (`n_ctx_seq = n_ctx / n_seq_max`) and scales the per-sequence output/logit reserve. The default 128 over-reserves for small models: `16` measured −25% VRAM and +5-10% throughput at c=1/8/16 (Qwen2.5-3B q4_k_m); lowering it also raises per-sequence context. **The scheduler clamps its slot capacity (and decode batch width) to this value automatically — lower it freely to raise per-sequence context.** Valid range 1-256 (llama.cpp hard limit); invalid values warn and fall back to YAML/default. YAML: `runtime.llama.max_parallel_sequences` (advisor-aligned; `runtime.cuda.*` accepted as a legacy alias; env wins) |
| `INFERFLUX_LLAMA_KV_CACHE_TYPE` | llama.cpp wrapper KV element type for both K and V: `f16` (default) / `q8_0` / `q4_0` (aliases `q8`/`q4`). **Requires FlashAttention** — with FA disabled (CPU/Vulkan/OpenCL targets, Grok arch) the value is normalized back to `f16` with a warning at load. `q8_0` saves ~66 MB on a 3B model but measured 15-20% slower — memory-constrained deployments only. Unknown values silently mean `f16` |
| `INFERFLUX_LLAMA_FLASH_ATTENTION` | llama.cpp wrapper FlashAttention override (case-insensitive `true`/`1`/`yes`/`on` to force on, anything else off). Without it, FA follows the YAML: `runtime.cuda.flash_attention.enabled` (subject to the CUDA-presence guards) or `runtime.rocm.flash_attention.enabled` (stock A/B on gfx1201 measured FA off costing up to 2.2x decode at high KV utilization — ROCm configs should set it). Unsupported targets fall back to no-FA via the backend trait gate |
| `INFERFLUX_LLAMA_CTX_SIZE` | llama.cpp wrapper total context (`n_ctx`) before `n_seq_max` partitioning; per-sequence capacity is `n_ctx_seq = ceil(n_ctx / n_seq_max)` padded to 256, and the KV pool is `n_ctx_seq * n_seq_max`. Default 2048 with the default 128 sequences reserves a 32,768-token pool of 256-token slots: decode now slide-window-evicts past `n_ctx_seq`, but a single prompt longer than `n_ctx_seq` still fails prefill. Valid range 256-2097152; invalid values warn and keep the default |
| `INFERFLUX_DISABLE_GREEDY_ARGMAX` | set to anything but `0`/`false`/`off` (case-insensitive) to disable the unified-batch greedy fast path. When temperature ≤ 0 with no penalties and no logit_bias, the llama.cpp wrapper samples by first-max over the raw logits row instead of building llama's full-vocab token_data array per request per step (3.6 MB on a 152k vocab); the selected token is the same up to exact-tie order between bit-equal maximum logits. Kill switch for validation only |
- `INFERFLUX_DISABLE_PHASED_LOGPROBS` — restore pre-ADR-0007-Stage-1 routing that keeps logprobs requests on the legacy Generate() path (`0`/`false`/`off`, case-insensitive, = enabled phased routing)
| `INFERFLUX_CUDA_EMBED_ROW_GATHER` | gather embedding rows directly from the raw Q4_K/Q6_K token_embd table (saves the 622 MB full-precision copy on a 3B model). **Experimental, default off**: with tied weights the aliased lm_head cache goes stale after batch cleanup — enable only after #113 lands |
| `INFERFLUX_CUDA_MMQ_MMA_FORCE_SPLIT_FAT` | force K-split >= 2 for decode-MMA projections with M > 8 even when the launch grid already fills the SM array (default on; disabling drops the partial writes + reduce launch on large-N shapes) |
| `INFERFLUX_CUDA_ATTN_PACKED_DECODE` | GQA-packed decode attention for head_dim 128 / GQA 8 (warp-owned Q-head pairs, in-register reductions, K/V tiles staged in the cache dtype). Default on (measured +7-10% decode at c=16 vs the fp32-tile split kernel, clean determinism); `0` restores the split-KV kernel. On this shape it takes precedence over `INFERFLUX_CUDA_ATTN_SPLIT_KV`. Distinct from `INFERFLUX_CUDA_ATTN_WPH`, a recorded negative result that stays off |
| `INFERFLUX_CUDA_MMQ_GATE_UP_DUAL` | fuse the gate+up Q4_K MMA projections into one tensor-core launch (dual weight/output pointers selected per N-tile, splits=1 — optimal for the 2N-tile grid). Default on for head_dim-native models in the M >= 2 MMA tier; `0` restores the two-launch path. Falls back automatically on quant-type or shape mismatch |
| `INFERFLUX_CUDA_ATTN_MMA_DECODE` | tensor-core (`mma.m16n8k16`) decode attention for head_dim 128 / GQA 8 / fp16: all GQA heads packed into the mma N dimension, per-warp online softmax over 32-row KV slices, f16 PV accumulation. Default on — kernel-vs-kernel rig (`benchmark_fa_decode_rig`, B=16) measures warm-L2 1.24-1.65x over the packed kernel (win grows with kv length; cold-L2 parity at kv <= 256) and 4-12x over the fp32-tile split family; paired in-server A/B at c=16: +8.5% e2e. `0` restores the packed kernel. Falls back to the packed kernel for bf16 or other shapes |
| `INFERFLUX_CUDA_QKV_SHARED_QUANT` | quantize the normalized QKV input once and run three Prequantized MMAs instead of one DS quantizer per projection (default on; `0` restores per-call quantize) |
| `INFERFLUX_DISABLE_SHARED_MMQ_LAYOUT` | share transformed down-proj MMQ layouts across weight-map replicas via the loader's per-tensor cache instead of building one copy per replica (primary + overlap lanes). Set `1` to restore per-replica layouts |
| `INFERFLUX_ADMISSION_FAIL_CLOSED_ON_DISAGG_DEGRADED` | reject generation admission with `503` when distributed KV transport is degraded (`false` default) |
| `INFERFLUX_READYZ_DISAGG_TIMEOUT_DEBT_THRESHOLD` | distributed KV timeout debt threshold that forces `/readyz` to `503` (`6` default when streak threshold is enabled, `0` disables) |
| `INFERFLUX_READYZ_DISAGG_TIMEOUT_STREAK_THRESHOLD` | consecutive distributed KV ticket timeouts that force `/readyz` to `503` (`3`, `0` disables) |
| `INFERFLUX_BACKEND_PRIORITY` | runtime backend priority chain |
| `INFERFLUX_BACKEND_PREFER_INFERFLUX` | `runtime.backend_exposure.prefer_inferflux` |
| `INFERFLUX_BACKEND_ALLOW_LLAMA_FALLBACK` | `runtime.backend_exposure.allow_llama_cpp_fallback` |
| `INFERFLUX_BACKEND_STRICT_INFERFLUX_REQUEST` | `runtime.backend_exposure.strict_inferflux_request` |
| `INFERFLUX_DISABLE_STARTUP_ADVISOR` | suppress startup recommendations |
| `INFERFLUX_ROCR_TAME` | confine ROCr HSA runtime threads (WSL2/ROCm AsyncEventsLoop busy-spin workaround; `false` default — opt in with `1`). `inferfluxd` defines `pthread_create`, and every thread started by `libhsa-runtime64` is pinned at creation to one shared core and named `rocr-hsa-N` (priority is left unchanged; non-ROCr threads they start keep the mask they would have inherited). No signals, scans, or background thread; nothing is pinned when the server is allotted a single CPU; Linux ROCm-enabled `inferfluxd` builds only; enable on ROCm hosts only. See `ROCM_INSTALLATION_GUIDE_WSL.md` |
| `INFERFLUX_ROCR_TAME_CORE` | CPU index ROCr runtime threads are pinned to (default: highest CPU in the server's affinity mask, e.g. the `taskset` allotment; an unparseable, out-of-range, or out-of-mask value falls back to that default with a startup warning) |
| `HSA_ENABLE_DXG_DETECTION` | ROCr's own knob (not read by InferFlux): `1` makes an upstream ROCr runtime load `librocdxg` on WSL2. Required with the patched ROCr runtime from `scripts/rocm/build_patched_rocr.sh`; see `ROCM_INSTALLATION_GUIDE_WSL.md` |
| `INFERFLUX_HTTP_WORKERS` | HTTP server thread pool size (default: 16) |
| `INFERFLUX_HTTP_SEND_TIMEOUT_SEC` | socket send deadline in seconds (default 30); stalled SSE clients are cut off instead of blocking a decode worker |
| `INFERFLUX_HTTP_RECV_TIMEOUT_SEC` | socket receive deadline in seconds (default 120); bounds idle keep-alive connections |
| `INFERFLUX_HTTP_MAX_PENDING_CONNECTIONS` | accept-queue bound (default 256); excess connections are closed at accept |
| `INFERCTL_API_KEY` | CLI auth token |

## 11) Startup Advisor Alignment

The startup advisor evaluates config quality at boot and emits recommendations for:

1. backend/model format pairing
2. FlashAttention enablement on supported GPUs
3. batch sizing relative to VRAM/model size
4. phase overlap readiness
5. KV page sizing
6. tensor parallel hints for multi-GPU
7. explicit model format declaration
8. GPU availability usage

## 12) Validation + Fast Troubleshooting

### Validate startup config

```bash
./build/inferfluxd --config config/server.yaml
```

### Common failure matrix

| Symptom | First check |
|---|---|
| `tls.port requires tls.cert_path and tls.key_path` at startup | set both paths — the dedicated HTTPS listener refuses to start without a certificate |
| `private key does not match certificate` at startup | the key file does not belong to the cert file |
| `failed to bind http listener` at startup | the port is already taken (often a previous instance that never exited) |
| `TLS handshake failed` warnings | client probe mismatch — plaintext client on the TLS port, wrong CA/SNI, or a non-TLS health checker pointed at the HTTPS listener |
| model load failure | model `path`, `format`, `backend` compatibility |
| `422 backend_policy_violation` | strict inferflux request policy + backend readiness |
| `/readyz` says `distributed kv transport degraded` | inspect `inferflux_disagg_kv_timeout_streak`, `inferflux_disagg_kv_timeout_debt`, distributed KV ticket counters, and whether `INFERFLUX_ADMISSION_FAIL_CLOSED_ON_DISAGG_DEGRADED` is enabled |
| low throughput | batch settings, KV pages, CUDA/FA2 enablement |
| auth failures | API key scopes and bearer header |
| no metrics | `server.enable_metrics` and `/metrics` reachability |

## 13) Related Docs

- [Quickstart](Quickstart.md)
- [API Surface](API_SURFACE.md)
- [Admin Guide](AdminGuide.md)
- [Architecture](Architecture.md)
- [ARCHIVE_INDEX](ARCHIVE_INDEX.md)

### API-key audit identity

Authenticated API-key requests use `api-key:<SHA-256 storage hash>` as their stable
subject for audit and per-subject rate limiting. Key insertion/removal events use
the same nonsecret identifier for the affected key. Bearer credentials must never
be used as audit subjects or key-management event messages. This changes audit
consumer identifiers; it does not change scopes, key validity or token validation.

Existing logs are not rewritten. Protect historical audit data and assess any
previously exposed credentials separately; this fix does not claim retroactive
redaction or credential rotation. Use high-entropy production keys, since a stable
hash does not protect guessable development credentials against offline guessing.

### Outbound HTTPS peer identity

The built-in HTTP client checks certificate chain trust and the requested peer
identity on both buffered and streaming paths. DNS requests require a matching DNS
certificate identity and send SNI; IPv4 requests require a matching IP subject
alternative name. Identity configuration failures abort before sending HTTP data.
Private issuers require a trusted CA (for example via OpenSSL's `SSL_CERT_FILE`);
disabling certificate verification is not a supported deployment workaround.

This transport fix does not add issuer discovery, ES256, authorization roles or a
total DNS/connect/read deadline. The existing URL parser does not support bracketed
IPv6 authorities; those remain a separate compatibility task. These limitations
must remain visible during OIDC deployment acceptance.


## Per-model embedding batch geometry

Startup/watched `models` entries and admin model-load JSON accept optional
`embedding_batch_size`, an integer from 1 through 32. It is supported by explicit
llama.cpp backends (`llama_cpp_cpu`, `llama_cpp_cuda`, `llama_cpp_rocm`, and other
llama.cpp device wrappers). Native InferFlux and MLX loaders reject the explicit
option before device/model initialization. The legacy name-only `BackendManager`
rejects it; use immutable `ModelLoadSpec` routing instead. No environment-variable
alias or second parser is added.

Omitting the option retains the existing 32-sequence embedding batch geometry and
omits new diagnostic fields. An explicit value resolves one geometry used for
both input grouping and the lazy embedding context: maximum sequences = value,
context/batch/microbatch tokens = value × 512. Generation context, generation
sequence capacity, 512-token embedding truncation, pooling and output order are
unchanged. Larger input arrays are processed in ordered groups; a smaller group
is not an end-to-end deadline or native cancellation guarantee.

For example, the BGE entry in `config/server.dual-gpu.yaml` opts into one sequence
per group. This does not relocate the model or establish that it fits a particular
GPU. Measure allocation and mixed traffic after trusted-main deployment. Model
responses expose `placement.embedding_batch_limits` only when explicitly configured,
with `max_sequences`, `tokens_per_sequence` and `max_batch_tokens`. These describe
configured limits, not proof that the lazy context has allocated or completed work.

Resource changes require an unloaded/new backend. Direct llama.cpp/GPU reloads
involving existing or incoming explicit embedding geometry fail before changing
state or initializing a device; a rejected reload preserves the old usable model.
Legacy reload behavior with no explicit embedding geometry remains unchanged.

CPU validation with an existing BGE-small GGUF asset can run the optional real-model
regression (384-dimensional encoder required):

```bash
INFERFLUX_TEST_EMBEDDING_MODEL=/private/models/bge-small-en-v1.5.gguf \
  ./build-cpu/inferflux_tests "[embedding_native]"
```

The CPU-only build verifies three ordered outputs across one-sequence groups,
per-input parity and preserved outputs/readiness/metadata after rejected explicit
or absent-setting reloads. Standard CPU tests cover defaults, YAML/JSON bounds,
registry immutability, admin propagation, diagnostics and native/device rejection.
Without the external model asset, that one optional test reports skipped; this is
not GPU or full Victor/C5 acceptance.
