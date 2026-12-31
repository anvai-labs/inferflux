# Competitive Positioning

## Eight concurrent requests with llama.cpp v1.3.0

In the [Qwen2.5 3B Q4_K_M comparison](QWEN25_GPU_COMPARISON.md#standalone-llama-server-at-eight-clients),
InferFlux served new 1,024-token prompts with reuse disabled at **19.8%
higher throughput on the R9700 and 22.8% higher on the RTX 4000 Ada**
than standalone llama-server. Both served 32 output tokens per request.
The p95 response time fell from 1.928 to 1.628 seconds on AMD and from
1.756 to 1.438 seconds on NVIDIA. On each GPU, the two servers' sampled
peaks were within 6 MiB of each other.

Standalone llama-server was faster on short prompts and exact repeats
with live reuse. These results cover two starts per configuration on
one WSL2 workstation. They do not establish a general speed advantage.

## Ollama and LM Studio with reuse enabled

In the [separate Qwen2.5 3B comparison](QWEN25_GPU_COMPARISON.md#ollama-and-lm-studio)
at eight clients, InferFlux delivered 28.6% higher throughput than
Ollama 0.40.26 on the R9700 and 28.1% higher on the RTX 4000 Ada.
This applies to changing 1,024-token prompts with 32 generated tokens.
On the RTX, LM Studio 0.4.6 delivered 40.03 output tokens/s with
a p95 of 18.227 seconds versus 176.75 tokens/s and
1.510 seconds for InferFlux.

The apps used different cache policies. LM Studio used Windows and a
shared context while the other servers ran in WSL2 with independent
slots. LM Studio logged multi-second prompt-cache updates. Use these
numbers to describe the tested workstation. The comparison cannot
attribute the differences to one component.

## Historical comparison with Ollama and llama-server

The [December 2026 comparison](LOCAL_SERVING.md) measured short Qwen4
Q4_K_M requests at eight clients on an R9700. InferFlux on ROCm averaged
164.39 output tokens/s versus 65.62 on Ollama 0.40.26 and 59.77 on
standalone llama-server. Disabling llama-server’s host prompt cache and
checkpoints raised it to 176.40. Those two settings still allow live
slots to reuse prompt tokens. The sampled GPU peaks were within
86 MiB of one another. When the input grew to 1,024 tokens and the
client issued one wave per pass, InferFlux led with 45.21 tokens/s
versus 37.06 on the faster llama-server configuration. Caching policy
and the workload both matter.

In a [subsequent InferFlux run](LOCAL_SERVING.md#timed-verification-after-the-token-fixes)
with corrected token accounting, automatic page growth and a different
order of client counts, eight-client Qwen4 throughput was 157.98 tokens/s
on short prompts and 43.40 at 1,024 input tokens. Corresponding p95
latencies were 1.633 and 5.930 seconds. Keep cross-server ratios tied
to the original comparison. The follow-up tested InferFlux alone.

In the same December comparison, InferFlux had the highest mean throughput
on short Qwen2.5 requests at eight clients on both GPUs. The RTX lead
was small and individual pass rates varied. On mixed
Qwen2.5 requests, both peers finished more requests per second on the
RTX. The results below describe earlier configurations.

**Historical snapshot date:** September 13, 2026 (adds the AMD R9700 / ROCm sweep;
CUDA tables below remain the Sep 7-8 2026 RTX 4000 Ada measurements —
2-run average per cell, Qwen2.5-3B; multi-backend harness with response
classification — see [benchmarks](benchmarks.md) for the methodology note
on run-to-run variance)

## R) AMD R9700 / ROCm — five-model sweep vs stock llama.cpp (Sep 13 2026)

InferFlux's `rocm` backend wraps llama.cpp's HIP backend; the comparison
baseline is a **stock llama.cpp server built from the same pinned source**
(`-c 32768 -np 16 -ngl 99 -fa on --jinja`), same GPU, same greedy 48×256-token
battery, 16 concurrent. Wrapper config: `server.rocm.yaml` (wave-gathering:
`min_batch_size=16`, `batch_accumulation_ms=100`) plus `INFERFLUX_LLAMA_CTX_SIZE=65536`.

| Model | Stock llama.cpp c=1 | Stock c=16 | InferFlux c=1 | InferFlux c=16 | Δ c=16 |
|---|---:|---:|---:|---:|---|
| Qwen2.5-3B (dense) | — | 992 | 140-147 | **1067** | +8% |
| LFM2.5-8B-A1B (hybrid conv MoE) | 241 | 861 | 218 | **1089** | +26% |
| gpt-oss-20b MXFP4 (MoE) | 135 | 598 | 128 | **710** | +19% |
| Qwen3-30B-A3B-Instruct-2507 (MoE) | — | 498 | 110 | **750** | +51% |
| Qwen3-14B (dense) | — | 391 | 47 | 388 | parity |

Reading:

- In this September 16-client test, InferFlux measured 388 versus 391
  tok/s on Qwen3-14B and led on four other files. The largest observed
  difference was +51% on Qwen3-30B-A3B. The results do not isolate the
  effect of the admission policy.
- LFM2.5 required the #162 fix for stale KV state when reusing slots.
  The serialized path measured 237.6 tok/s before the fix.
- Earlier "17-36 tok/s on ROCm" readings in older snapshots were a
  misrouted-CPU-backend measurement artifact (the config loaded the HIP
  candidate while requests were served by the CPU backend), not device
  throughput; treat any pre-Sep-13 ROCm number in older documents as
  invalid.
- Single-request streaming TTFT under the production config: ~170 ms (the
  100 ms wave-gathering window is the trade; set
  `runtime.scheduler.min_batch_size: 1` / `batch_accumulation_ms: 2` to
  trade back).

## R2) Platform notes (Sep 13)

- R9700 device bandwidth measured directly: 612 GB/s D2D copy, 635 GB/s
  streaming read under WSL2.
- llama.cpp `test-backend-ops` on gfx1201: 11,054/11,054 passed.
- The backend tests cover kernel correctness. They do not establish the
  cause of a throughput difference between servers.

```
InferFlux Positioning (Sep 7 2026, 2-run avg, tok/s):

  ┌───────────────────────────────────────────────────────────┐
  │ GGUF Q4_K_M                                               │
  │  InferFlux inferflux_cuda ★                               │
  │   ├─ 333 tok/s at c=16 (~1.44x vs llama_cpp_cuda)        │
  │   ├─ Ollama measured 123.1 tok/s at c=16                │
  │   ├─ 3.22x scaling (c=1→c=16)                             │
  │   └─ 0 classified failures; 5,478 MB loaded (ledger)      │
  │  llama_cpp_cuda: 120/143/199/284/231 (c=1/2/4/8/16)       │
  │                                                           │
  │ SAFETENSORS bf16                                          │
  │  vLLM     675 tok/s at c=16   (2.00x over inferflux)      │
  │  SGLang   515 tok/s at c=16   (1.52x over inferflux)      │
  │  InferFlux 338 tok/s at c=16  (~7.1x scaling)             │
  │  gap narrowed from 2.37-2.70x (Sep 5) to 1.52-2.00x       │
  │                                                           │
  │ Memory at the same workload (GPU peak, GB)                │
  │  GGUF: inferflux 5.5 (ledger) vs llama_cpp_cuda 4.1       │
  │  ST:   inferflux 8.3-8.7 vs vLLM ~20.1 vs SGLang 18.2-20.1│
  └───────────────────────────────────────────────────────────┘
```

## 0) Historical test environments

| Engine | GGUF / CUDA | Safetensors / CUDA | GGUF / ROCm | Safetensors / ROCm |
|---|---|---|---|---|
| `inferflux_cuda` / `inferflux_rocm` | ✓ | ✓ | See llama_cpp_rocm below for the measured HIP path | ✗ no HIP bf16 forward built |
| llama.cpp (`llama_cpp_cuda` / `llama_cpp_rocm`) | ✓ | ✓ via f16 GGUF sidecar (harness-enabled; the router resolves a `*.gguf` sidecar in the model dir) | ✓ (Sep 13 sweep above) | via sidecar |
| vLLM | ✗ (GGUF unsupported in this venv) | ✓ | ✗ not installed for ROCm | ✗ |
| SGLang | ✗ | ✓ (requires `TVM_FFI_GPU_BACKEND=cuda` when ROCm toolchain is on PATH — its JIT otherwise misdetects HIP) | ✗ not installed | ✗ |
| Ollama | ✓ | — | ✓ (December 0.40.26) | — |
| LM Studio | ✓ (September) | ✓ | — | — |

Note: the earlier "R9700 dropped out of WSL passthrough" caveat is resolved —
the device is served through WSL2 GPU paravirtualization and the Sep 13 sweep
was measured on it.

### 0b) Standalone llama-server (Sep 8)

The `llama_cpp_cuda` provider runs the llama.cpp library behind the
InferFlux scheduler. Standalone `llama-server` uses its own scheduler.
The September 8 test used Qwen2.5-3B, 256-token completions and three
distinct prompts shared across requests. The table reports two-run
averages in output tokens/s. We built llama-server from the pinned
submodule with CUDA and used `-ngl 99 -c 4096 -np 16 -fa on`.

| Backend | c=1 | c=8 | c=16 | GPU peak |
|---|---|---|---|---|
| `inferflux_cuda` | 95.8 | 310.1 | 506.6 | 5.4 GB |
| wrapper `llama_cpp_cuda` (seqs=16, post-#117) | 104.7 | 311.7 | 590.8 | 3.0 GB |
| stock `llama-server` (16 slots) | 104.4 | **390.1** | **664.4** | **3.0 GB** |

Standalone llama-server led both providers at eight and 16 clients. At
16 clients, it delivered 31.1% more throughput than native CUDA and
12.5% more than the tuned `llama_cpp_cuda` provider. Both llama.cpp paths
peaked at 3.0 GB, compared with 5.4 GB for native CUDA. Greedy outputs
varied across slots. The September 7 test below used shorter completions.

## 1) Historical RTX 4000 Ada comparison (Sep 7)

The table shows two-run mean output tok/s for Qwen2.5-3B at each client
count. The harness sent 32 requests with a 64-token cap. ST denotes
the safetensors test, with the provider exception described below.

| Backend | GGUF c=1 | GGUF c=4 | GGUF c=8 | GGUF c=16 | ST c=1 | ST c=4 | ST c=8 | ST c=16 | GPU peak (GB) |
|---|---|---|---|---|---|---|---|---|---|
| `inferflux_cuda` | 103.4 | 163.8 | 265.8 | **332.7** | 47.7 | 143.8 | 206.2 | **338.2** | 5.5 GGUF loaded / 8.3-8.7 ST |
| InferFlux `llama_cpp_cuda` | 119.8 | **198.7** | **284.0** | 231.4 | 44.7 | 82.5 | 143.8 | 93.0¹ | 4.1 GGUF / 8.0 ST¹ |
| vLLM | — | — | — | — | 36.9 | 160.2 | 336.0 | **675.3** | ~20.1 |
| SGLang | — | — | — | — | 38.1 | 156.9 | 307.0 | **515.3** | 18.2-20.1 |
| Ollama (local) | 121.3 | 124.1 | 124.2 | 123.1 | — | — | — | — | ~1.0 (run 2 sampled ~2.9 — attribution inconsistent) |
| LM Studio | 115.4 | 71.7 | 76.2 | 75.0 | 115.8 | 75.2 | 73.0 | 71.5 | 2.9-3.1 |

¹ The `llama_cpp_cuda` provider used an F16 GGUF sidecar for all ST
columns. Its 16-client results ranged from 87.9 to 98.0 tok/s. The
native provider used BF16 safetensors, so both the format and the
execution path differed.

| Category | Reading |
|---|---|
| Native CUDA serving (GGUF) | At c=16 `inferflux_cuda` averaged 1.44× the throughput of the InferFlux `llama_cpp_cuda` provider (332.7 vs 231.4 tok/s). The latter led the two providers at c=1, 4 and 8. |
| GGUF memory | The native CUDA ledger reported 5,478 MB versus 4,086 MB for `llama_cpp_cuda` on the GGUF comparison workload. The difference fell from 3,006 MB to 1,392 MB after the September memory changes. |
| vs Ollama (GGUF) | Sep 7, RTX 4000 Ada, c=16 measured 332.7 vs 123.1 tok/s. The measured Ollama configuration stayed near 120–125 tok/s across the tested client counts. |
| Safetensors throughput and memory | At c=16, vLLM and SGLang delivered 2.00× and 1.52× the native CUDA throughput. Peak GPU usage was about 20.1 GB for vLLM, 18.2–20.1 GB for SGLang and 8.3–8.7 GB for native CUDA. The figures include each server's KV reservations. |
| Response checks | The GGUF comparison recorded zero classified failures in 24 measurements. Mean Jaccard similarity was about 0.55 and overlap about 0.69. These scores cannot establish answer accuracy. |
| Measurement caution | At c=4, GGUF rates varied from 146 to 182 tok/s across runs. Compare averages within the same workload. |

## 2) What the concurrency tests establish

On the September GGUF battery, throughput at 16 clients relative to one
client was about 3.22× for `inferflux_cuda`, 1.01× for Ollama and 0.65× for LM
Studio. These ratios measure the tested installations. They cannot
establish scheduling behavior or language runtime overhead. In particular,
[Ollama supports parallel inference](https://docs.ollama.com/faq) when
context and memory permit it. Compare aggregate generated tokens per
wall-clock second and full-response latency at the same concurrency.

## 3) What Is Distinctive

| Trait | Why it matters |
|---|---|
| Two-CUDA-backend strategy | `inferflux_cuda` (native kernels) + `llama_cpp_cuda` (fallback) — separates innovation from compatibility |
| Machine-visible backend identity | Policy, benchmarks and automation can identify the provider that served a request |
| Native CUDA | FlashAttention-2, fused GEMV, CUDA graphs, repetition penalty kernel, chat template rendering |
| Chat template auto-detection | ChatML, Llama, Mistral and Gemma share logic across GGUF (`tokenizer.chat_template`) and safetensors (`tokenizer_config.json` or `chat_template.jinja`) |
| GGUF metadata in /v1/models | Ollama-style model introspection via OpenAI-compatible API |

## 4) Remaining Gaps

| Gap | Status |
|---|---|
| GGUF memory overhead | Changes in #108–#110 reduced steady live allocations from 6,391 to 4,762 MB. The September 7 comparison still recorded a 1,392 MB difference between the providers. |
| Native CUDA at 1–4 clients | `llama_cpp_cuda` led both September 7 runs at these client counts. |
| c=8 crossover point is noisy | Don't rely on a specific c=8 ratio in either direction until more runs are collected |
| Native CUDA safetensors throughput | At 16 clients on September 7, vLLM and SGLang led native CUDA. A new comparison would need matched model, memory and scheduler settings. |
| ~~`inferflux_cuda` safetensors output malformed / never stops~~ | **Fixed.** Byte-level BPE decode, chat-template rendering (now shared with GGUFTokenizer via `model/chat_template_renderer.{h,cpp}`), and config.json-based BOS/EOS fallback all landed together — see [benchmarks](benchmarks.md) for the full trace. |
| Native structured output | Still delegates to llama.cpp parity backend |
| GPU CI enforcement | Eight hosted checks protect `main`; trusted CUDA+ROCm release gate operational |
| Speculative decoding | Partially integrated |

## 5) Release-Facing Guidance

| Question | Answer |
|---|---|
| What can we claim? | Cite the [matched Qwen2.5 results](QWEN25_GPU_COMPARISON.md) with model, provider, GPU, client count, workload and cache settings. Include latency and memory alongside throughput. |
| What remains historical? | Keep the [earlier multi-model Ollama measurements](LOCAL_SERVING.md) and September results with their original configurations. The InferFlux llama.cpp provider and standalone llama-server are separate baselines. |

## 6) References

- [Benchmark details](benchmarks.md)
- [Multi-backend harness reference](benchmarks.md#multi-backend-harness-reference)
- [Tech Debt & Roadmap](TechDebt_and_Competitive_Roadmap.md)
- [Backend Development Guide](BACKEND_DEVELOPMENT.md)
