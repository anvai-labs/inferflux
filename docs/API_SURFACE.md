# InferFlux API Surface (Source-Aligned)

> This page reflects the HTTP endpoints implemented in `server/http/http_server.cpp` and the CLI contracts in `cli/main.cpp`.

```mermaid
graph TD
    A[InferFlux HTTP API] --> B[Public OpenAI-compatible]
    A --> C[Admin Control Plane]
    A --> D[Health & Metrics]

    B --> B1["v1/completions"]
    B --> B2["v1/chat/completions"]
    B --> B3["v1/models"]
    B --> B4["v1/models/{id"]
    B --> B5["v1/embeddings"]
    B --> B6["v1/tokenize"]

    C --> C1["v1/admin/guardrails"]
    C --> C2["v1/admin/rate_limit"]
    C --> C3["v1/admin/api_keys"]
    C --> C4["v1/admin/models"]
    C --> C5["v1/admin/models/default"]
    C --> C6["v1/admin/routing"]
    C --> C7["v1/admin/cache"]
    C --> C8["v1/admin/cache/warm"]

    D --> D1["livez /readyz /healthz"]
    D --> D2["/metrics"]
```

## 1) Public Endpoints

| Endpoint | Method | Scope | Notes |
|---|---|---|---|
| `/v1/completions` | `POST` | `generate` | Prompt-style completion |
| `/v1/chat/completions` | `POST` | `generate` | Chat-format completion + streaming |
| `/v1/models` | `GET` | `read` | OpenAI-compatible model list |
| `/v1/models/{id}` | `GET` | `read` | Single model descriptor |
| `/v1/embeddings` | `POST` | `read` | Embedding generation with capability routing |
| `/v1/tokenize` | `POST` | `read` | Exact token counts for input text using the resolved model's tokenizer — no generation, no KV state. `input` is a string or array of strings (same shape as embeddings; non-string array items are skipped, embeddings parity); the response carries one count per accepted input in order plus their sum. Diagnostics/calibration surface for gateways, not a hot-path dependency. |

## 2) Admin Endpoints

| Endpoint | Method(s) | Scope | Intent |
|---|---|---|---|
| `/v1/admin/guardrails` | `GET`, `PUT` | `admin` | Read/update blocklist settings |
| `/v1/admin/rate_limit` | `GET`, `PUT` | `admin` | Read/update API key rate limit |
| `/v1/admin/api_keys` | `GET`, `POST`, `DELETE` | `admin` | List/add/remove API keys |
| `/v1/admin/models` | `GET`, `POST`, `DELETE` | `admin` | List/load/unload models |
| `/v1/admin/models/default` | `PUT` | `admin` | Set default model |
| `/v1/admin/routing` | `GET`, `PUT` | `admin` | Capability fallback policy |
| `/v1/admin/cache` | `GET` | `admin` | Prefix/KV cache status. `memory.paged_kv` includes current `total_blocks`, ceiling `max_blocks` and `used_blocks`. See [page growth](CONFIG_REFERENCE.md#kv-cache). |
| `/v1/admin/cache/warm` | `POST` | `admin` | Seed radix metadata. Returns 409 if the cache declines the insert. |
| `/v1/admin/pools` | `GET` | `admin` | Pool readiness plus scheduler and distributed KV transport state |

## 3) Ops Endpoints

| Endpoint | Method | Auth | Purpose |
|---|---|---|---|
| `/livez` | `GET` | none | Process liveness |
| `/readyz` | `GET` | none | Readiness + role/state |
| `/healthz` | `GET` | none | General health snapshot |
| `/metrics` | `GET` | `read` | Prometheus metrics |
| `/ui` | `GET` | none | Optional [embedded web UI](WEBUI.md) (if built with `ENABLE_WEBUI=ON`) |

## 4) CLI ↔ API Map

| CLI command | Primary endpoint |
|---|---|
| `inferctl completion` | `POST /v1/completions` |
| `inferctl chat` | `POST /v1/chat/completions` |
| `inferctl models` | `GET /v1/models` or `GET /v1/models/{id}` |
| `inferctl admin models --list` | `GET /v1/admin/models` |
| `inferctl admin models --load` | `POST /v1/admin/models` |
| `inferctl admin models --unload` | `DELETE /v1/admin/models` |
| `inferctl admin models --set-default` | `PUT /v1/admin/models/default` |
| `inferctl admin cache --status` | `GET /v1/admin/cache` |
| `inferctl admin cache --warm` | `POST /v1/admin/cache/warm` |
| `inferctl admin routing --get/--set` | `GET`/`PUT /v1/admin/routing` |
| `inferctl admin pools --get` | `GET /v1/admin/pools` (CLI falls back to `/readyz` + `/metrics` for older servers) |

## 5) Compatibility Notes

- HTTP interface is OpenAI-style for client interoperability.
- Scope checks are enforced server-side (`generate`, `read`, `admin`).
- `/v1/models` and `/v1/models/{id}` are distinct from admin model lifecycle endpoints.
- `/v1/completions` retains the legacy text wire format even when the prompt is
  internally wrapped for an instruction model: buffered and SSE responses use
  `object=text_completion`, `cmpl-` IDs and `choices[].text`. Streaming usage
  remains opt-in. Chat-only tools are rejected on this route; use
  `/v1/chat/completions` for tool calls and separated reasoning. Legacy text
  preserves raw generated reasoning tags rather than emitting chat deltas.
- `/v1/embeddings` accepts `encoding_format` `float` (default) or `base64`.
  Base64 encodes each vector as IEEE754 float32 values in little-endian order;
  model, indices and token usage are unchanged. Other values and non-string
  encodings return400 before backend dispatch. This encoding change does not
  add dimension reduction or tokenizer-ID inputs.
- `session_id` is optional for `/v1/completions` and `/v1/chat/completions`.
  Enabling `runtime.scheduler.session_handles.enabled` scopes session reuse to
  the cache subject, session ID and original model backend. Clients sharing
  credentials should use distinct session IDs. The default remains stateless.
- Request/response headers are matched case-insensitively (RFC 9110 §5.1), including
  `Authorization` and its `Bearer` scheme (§11.1) — lowercase `authorization` from
  HTTP/2-era clients authenticates identically.
- Streaming responses close the connection after the stream terminates (`Connection: close`
  semantics once SSE completes), so clients and gateways pay one TCP handshake per streamed
  call. Keep-alive across streams is not implemented; connection pooling only helps
  non-streaming calls.
- For text generation, `usage.completion_tokens` counts generated tokens
  when the backend supplies that count. Encoding the returned text again
  may give a different value, especially after stop-string trimming.
  Ordinary text replies report `finish_reason: "length"` when the request
  exhausts its token budget and `"stop"` for an earlier stop. See
  [completion token accounting](Architecture.md#completion-token-accounting).
- The `usage` object on `/v1/completions` and `/v1/chat/completions` carries per-request
  telemetry extensions alongside the OpenAI token counts (streaming sends them on the
  terminal usage frame when `stream_options.include_usage=true`):

| Field | Meaning |
|---|---|
| `prompt_tokens_details.cached_tokens` | Prompt tokens reused from a radix prefix, restored checkpoint or session KV. Always present with `0` on a miss. Subtract cached tokens from `prompt_tokens` to get fresh input. |
| `duration_ms` | Request accept → last token, server-measured. |
| `time_to_first_token_ms` | Request accept → first token; streaming requests only. |
| `client_request_id` | Echoed when the caller supplies `client_request_id` (body) or `x-inferflux-client-request-id` (header); also echoed as a response header. |
| `message.reasoning_content` | Present on reasoning models when the output contains a `<think>` block (e.g. Qwen3-14B, LFM2.5-8B-A1B) or gpt-oss's harmony `analysis` channel (e.g. gpt-oss-20b). The user-facing `content` field has the thinking stripped; the raw reasoning rides in this separate field. Harmony's `commentary` channel (tool-call chatter) is discarded, never surfaced. |
| `usage.completion_tokens_details.reasoning_tokens` | Count of reasoning tokens (present when reasoning_content is non-empty). |
| `delta.reasoning_content` (streaming) | Reasoning chunks stream as their own deltas before content deltas; a `<think>` block never leaks into `delta.content`. The terminal usage frame carries `completion_tokens_details.reasoning_tokens` on the same basis. Disable with `INFERFLUX_DISABLE_REASONING_SPLIT` (tags stay in `content` verbatim). |
| `client_request_id` | Echoed when the caller supplies `client_request_id` (body) or `x-inferflux-client-request-id` (header); also echoed as a response header. |

Completion `id`s are unique per call (`<prefix><epoch-ms>-<counter>`); they are
correlation handles, not durable keys. The response `model` field reports the
**resolved** model id (the model that actually served, after capability
fallback), matching `GET /v1/models/{id}`; the requested string remains
visible in `system`-side metadata and metrics.

Errors use the OpenAI envelope:

```json
{"error": {"message": "model_not_found", "type": "inferflux_error", "code": "model_not_found"}}
```

`code` carries the legacy machine-readable tag (`rate_limited`,
`model_not_found`, `backend_policy_violation`, ...). Rate-limited responses
(429) add `Retry-After` and `X-RateLimit-Remaining: 0` headers. CORS
preflight permits `x-inferflux-session-id`, `x-inferflux-client-request-id`,
and `traceparent` alongside `Content-Type`/`Authorization`.

When `auth.endpoint_limits` is configured, a 429 additionally includes
`error.rate_limit = {scope, requests_per_minute, retry_after_seconds}` and
`X-RateLimit-Scope`. Scope is `aggregate`, `generation` or `embeddings`.
`Retry-After` is the ceiling in seconds of the longest applicable bucket deficit;
it is guidance at the time of rejection, not a reservation for a later retry.
Unconfigured responses retain their previous body and headers.

`GET /v1/admin/rate_limit` keeps its legacy `tokens_per_minute` field (historically
**requests**, not inference tokens). Only when endpoint policy is enabled, it also
returns `requests_per_minute`, `aggregate_source` (`yaml`, `environment`,
`policy_store`, or `admin_api` for the serving process), `endpoint_limits_source`
(`startup_yaml`), and the configured `endpoint_limits` map of
`{requests_per_minute, burst}` objects. Unconfigured responses remain unchanged.
`PUT` still controls the shared ceiling only. An `endpoint_limits` payload returns
400 `endpoint_limits_are_startup_only`; a shared limit outside the positive signed 32-bit range while endpoint
policy is enabled returns 400 `tokens_per_minute_must_be_positive_int32`. Admin scope
remains mandatory for reads and writes. See [CONFIG_REFERENCE](CONFIG_REFERENCE.md)
for validation and precedence.

`GET /v1/admin/cache` requires admin scope. `inferctl admin cache --status`
returns the JSON payload by default. Use `--table` for a summary. Existing
fields such as `capacity`, `hits`, `kv_reuse_tokens` and `memory` remain
available. The `prefix_policy` object describes the effective
[startup controls](CONFIG_REFERENCE.md#prefix-reuse-across-requests) and
process-local counters.

| Field | Meaning |
|---|---|
| `adaptive_prefix_retention` | Whether adaptive retention is enabled |
| `checkpoint_budget_bytes` | Effective checkpoint budget, zero when disabled |
| `checkpoint_bytes`, `checkpoint_entries` | Currently charged host bytes and retained entries |
| `checkpoint_saves`, `checkpoint_restores` | Successful saves and restores since startup |
| `skipped_donations` | Retention decisions skipped by adaptive admission |

`POST /v1/admin/cache/warm` accepts `{"tokens":[1,2,3]}`. The server
also accepts a legacy `block_table` array but never acquires caller pages.
Each supplied ID array must be nonempty. All IDs must be integers between
0 and 2,147,483,647 inclusive. Invalid arrays return HTTP 400. Legacy
`completion` and `completion_tokens` fields are ignored.

Success returns `status: "ok"`, `metadata_only: true` and the current
radix tree `size`. This operation creates no backend KV state or restorable
checkpoint. A disabled cache or live sequence donors cause HTTP 409 with
`error.code=prefix_warm_declined`.

`GET /v1/admin/pools` returns three top-level objects for automation symmetry:

| Field | Meaning |
|---|---|
| `pool_health` | readiness contract (`ready`, `reason`, role, decode-pool state, distributed timeout streak/debt) |
| `scheduler` | queue-depth and batch-cap metrics |
| `distributed_kv` | enqueue rejection counts and ticket lifecycle totals |

When `INFERFLUX_ADMISSION_FAIL_CLOSED_ON_DISAGG_DEGRADED=true`, generation endpoints fail closed with:

| Endpoint class | Status | Body |
|---|---|---|
| `/v1/completions`, `/v1/chat/completions` | `503` | `{"error":"distributed_kv_transport_degraded"}` |

### Sequence overload

Individual llama.cpp generation needs sequence zero. If a paused request
or retained session owns that slot, `/v1/completions` and
`/v1/chat/completions` report `error.code=sequence_overloaded`.
Buffered requests receive HTTP 503, including multi-choice requests if
any candidate encounters this error. An open SSE stream sends the JSON
error in a `data:` frame followed by `[DONE]`. Retry with backoff. If this
recurs, check slot capacity, retained sessions and the
[scheduler page limit](CONFIG_REFERENCE.md#kv-cache).

`inferctl chat` and `inferctl completion` exit with status 1 on HTTP errors,
SSE error frames or streams that end without `[DONE]`. Buffered commands
preserve the JSON error on stdout. Streaming commands report errors on
stderr. Interactive chat leaves failed turns out of the history and
returns status 1 on exit if any turn failed.

## 6) Model Identity Contract

`GET /v1/models` and `GET /v1/models/{id}` include backend identity metadata for
automation and policy validation.

| Field | Meaning |
|---|---|
| `backend_exposure.requested_backend` | backend hint requested by config/admin load path |
| `backend_exposure.exposed_backend` | backend actually exposed by the router |
| `backend_exposure.provider` | provider path (`inferflux` or `llama_cpp`) |
| `backend_exposure.fallback` | `true` when selected backend differs due fallback |
| `backend_exposure.fallback_reason` | optional fallback diagnostic string |

Default `inferctl models` table output now surfaces the same contract columns
(`EXPOSED-BE`, `REQ-BE`, `PROVIDER`, `FALLBACK`) so human and machine views
stay aligned.

## 7) Strict Native-Request Error Contract

When backend exposure inferflux-strict mode is enabled
(`runtime.backend_exposure.strict_inferflux_request: true`), explicit admin model
loads that request `inferflux_cuda` fail fast if native kernels are not ready.

- Endpoint: `POST /v1/admin/models`
- Status: `422 Unprocessable Entity`
- Body:
  - `error: "backend_policy_violation"`
  - `reason: "<policy diagnostic>"`
