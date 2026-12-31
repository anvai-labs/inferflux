# Testing prompt reuse across local servers

For a comparison that holds the model constant across GPUs, see
[Qwen2.5 3B on AMD and NVIDIA](QWEN25_GPU_COMPARISON.md).

**Experimental.** Use this replay to check whether a server actually reused
prompt tokens and how that affected throughput. A trie lookup alone cannot
establish that the backend accepted the saved state.

```mermaid
flowchart LR
    A[Warm one card per client] --> B{Timed replay}
    B --> C[Distinct cards]
    B --> D[Exact repeats]
    B --> E[Edited suffixes]
    C --> F[Check token counts and cache usage]
    D --> F
    E --> F
    F --> G[Compare matched files]
```

| `--workload` | Prompt pattern | Requests per pass |
| --- | --- | --- |
| `herbs` | A new card ID near the start of every prompt | 16 by default |
| `repeated` | Reuse the same distinct prompts as warmup | One per client |
| `edited` | Keep the prefix and change one word near the end on each pass | One per client, up to eight passes |
| `mixed` | Rotate short tasks and open questions | Multiples of 16 |

## Compare servers with reuse disabled

Follow the [local serving setup](LOCAL_SERVING.md) for model placement and
request templates. Use the same GGUF, tokenizer, GPU, context, slot count,
KV precision and batch limits. Run one server at a time. Start each with a
fresh process and repeat in reverse order to expose startup variation.

| Server | Settings for the zero-reuse control |
| --- | --- |
| InferFlux | Set `runtime.prefix_cache_capacity` and `runtime.prefix_checkpoint_mib` to zero. Disable session handles and check environment overrides. |
| Standalone llama-server | Use `--cache-ram 0 --ctx-checkpoints 0 --no-cache-prompt` on a version that supports these flags. The first two options alone can leave live prompt reuse enabled. |

From the repository root, set `MODEL` to the shared alias and `FORMAT` to
`qwen25-text`, `qwen4-text` or `tinyllama-text` as appropriate. Supply
`INFERCTL_API_KEY` through the environment for InferFlux. Use a new output
directory for each comparison.

```bash
results=$(mktemp -d)
common=(--model "$MODEL" --format "$FORMAT" --workload repeated --clients 8
        --input-tokens 1024 --tokens 32 --repeats 2 --require-length)
python3 scripts/benchmark_local_serving.py --engine inferflux --port 18937 \
  "${common[@]}" --require-no-reuse --output "$results/inferflux.jsonl"

# After stopping InferFlux and starting the standalone server
python3 scripts/benchmark_local_serving.py --engine llama --port 18936 \
  "${common[@]}" --require-no-reuse --output "$results/llama.jsonl"
python3 tests/tools/cache_serving_gate.py --require-no-reuse \
  "$results/inferflux.jsonl" "$results/llama.jsonl"
```

The client checks every response, including warmup, for zero cached tokens.
The offline gate rechecks the **timed** records. It requires one client count,
a complete set of passes, matched prompt fingerprints and token counts, full
output budgets, and matching recomputed timing statistics. Use `--repeats N`
on the gate if each file contains more or fewer than two passes.

## Measure useful reuse

Enable reuse and omit `--require-no-reuse` from all three commands. Vary the
RAM cache and checkpoint count independently on llama-server. Keep the
InferFlux prefix capacity, checkpoint budget and retention policy in the
experiment notes. Compare four and eight clients in separate runs. Repeat
the procedure for `edited` and for `herbs` with `--requests 8` at eight clients.

For a regression check on a known warm workload, add
`--min-reuse-fraction 0.90` to the client. This example requires 90% of input
tokens to come from cache on **each timed pass**. Choose the threshold from
a measured baseline. A final token may need replay even on an exact match.

- The client records `usage.prompt_tokens_details.cached_tokens` where available.
  Reuse checks fail if a required counter is missing. The summary omits cache
  totals if any row lacks telemetry. `reuse_fraction` divides the sum of reused
  tokens by the sum of input tokens.
- `prompt_sha256` covers the user text before template rendering. Matching text
  and token counts cannot verify token IDs, weight identity or output quality.
- The gate reports the percentage difference in mean output tokens per second
  relative to the second file. Also inspect p95 latency and
  [memory usage](LOCAL_SERVING.md). Use the ordinary `mixed` report with natural
  stopping for requests per second and exact-answer checks.

## Check that replies stay with their requests

Start a fresh, local eight-slot InferFlux server with reuse enabled and
adaptive retention off. For a hybrid model, allow enough host space for
all eight prompt checkpoints. Export `INFERCTL_API_KEY` and run

```bash
python3 tests/tools/cache_answer_gate.py --port 18937 --model "$MODEL"
```

Each request asks for a different four-digit order number. The gate checks
three waves of eight concurrent requests, first in the original order,
then reversed and then shuffled. It requires the expected number for
every answer, stable per-order prompt lengths, zero cached tokens on
the cold wave and all but the last token on each warm request. This
checks response routing and reuse on models that follow the requested
format. A failure can also indicate an instruction-following problem.

## Eight occupied slots on CUDA and ROCm

We tested the inference paths in `8980201f8` on 2026-12-31. This is a
single-machine experiment with synthetic prompts. It measures end-to-end
serving on the llama.cpp providers. Native CUDA, Ollama and production
traffic are outside this comparison.

**With reuse enabled, InferFlux led by 23.7% on the R9700 and trailed
by 11.4% on the RTX 4000 Ada.** Both servers used the same model file
and runtime libraries per GPU. With reuse disabled, InferFlux led by
11.6% on the R9700 and 16.3% on the RTX. These results apply to eight
clients repeating 1,024-token prompts and generating 32 tokens each.

### Exact repeats with matched controls

Each row covers 32 timed responses. Parentheses show the mean from each
of two server starts. GPU Δ and RSS are peak MiB across the timed windows.
The percentages are the share of input tokens reported as reused.

| GPU | Server and policy | Output tokens/s (starts) | p95 s | GPU Δ | RSS | Reused |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| R9700 | InferFlux off | 47.93 (48.02 / 47.83) | 5.359 | 21,373 | 18,596 | 0.00% |
| R9700 | InferFlux eager | 192.65 (191.05 / 194.26) | 1.342 | 21,373 | 19,320 | 99.90% |
| R9700 | llama-server off | 42.93 (42.79 / 43.06) | 5.957 | 21,376 | 18,618 | 0.00% |
| R9700 | llama-server warm | 155.72 (156.96 / 154.47) | 1.712 | 21,376 | 19,624 | 99.61% |
| RTX 4000 Ada | InferFlux off | 188.87 (192.10 / 185.65) | 1.393 | 2,666 | 677 | 0.00% |
| RTX 4000 Ada | InferFlux eager | 562.77 (565.90 / 559.65) | 0.462 | 2,666 | 680 | 99.90% |
| RTX 4000 Ada | llama-server off | 162.39 (161.63 / 163.14) | 1.575 | 2,670 | 688 | 0.00% |
| RTX 4000 Ada | llama-server warm | 635.14 (620.21 / 650.06) | 0.437 | 2,670 | 687 | 99.90% |

Off uses the zero-reuse settings above. InferFlux eager uses 256 radix
nodes, the stated checkpoint budget on the R9700 and zero checkpoint
budget on the RTX. Adaptive retention is disabled in both rows.
Standalone warm uses `--cache-prompt --cache-ram 0` with
`--ctx-checkpoints 32` on the R9700 and `--ctx-checkpoints 0` on the RTX.
These policies use different mechanisms. The warm rows measure the chosen
configurations and do not establish a fastest possible configuration.

On the R9700, enabling InferFlux checkpoints increased host RSS by
724 MiB and left sampled peak GPU memory unchanged. Compared with
warm llama-server, InferFlux used 304 MiB less RSS. On the RTX,
enabling InferFlux radix reuse added 3 MiB of RSS at the same measured
GPU peak. Differences of a few MiB are too small to claim a memory
advantage from these samples.

### What changed

- **RTX 4000 Ada, Qwen2.5 3B.** Reusing a completed slot avoids evicting
  another client's prompt when all eight slots are occupied. It also
  means requests can arrive in any slot order. With separate KV streams,
  llama.cpp's [batch splitter](https://github.com/ggml-org/llama.cpp/blob/f1abd29bce8675f9c57a8d970e8a520b37f87b2a/src/llama-batch.cpp#L766-L803)
  groups consecutive stream IDs. Before ordering rows, the warm runs
  reached 173.32 and 182.38 tokens/s despite 99.90% reuse. Ordering the
  one-token decode rows by slot brought those rates to 565.90 and 559.65.
  Logits and sampling remain indexed by the original request.
- **Radeon AI PRO R9700, Qwen4 35B-A3B.** In this hybrid model the
  scheduler saves state before the last prompt token. It can restore that
  state in a new slot and replay the last token. Eight snapshots consumed
  705 MiB of the 1,536 MiB host budget. Checkpointing is off by default.

### Workload sensitivity

For each InferFlux setting, the first server also ran the following
sequence of probes. Each column is the mean of two passes from that one
process, with a new warmup per workload. The four-client test still had
eight available slots. Distinct and edited prompts reported zero accepted
reuse in every setting. Mixed requests used natural stopping with a
48-token cap and 16 requests per pass. Their rate is **requests/s**.
All other rate columns are **output tokens/s**.

| GPU | Policy | Repeat 8 | Distinct 8 | Repeat 4 | Edited 8 | Mixed 8 req/s | Mixed exact |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R9700 | Off | 48.02 | 47.89 | 42.91 | 47.39 | 5.01 | 16/16 |
| R9700 | Eager | 191.05 | 43.96 | 131.81 | 43.71 | 3.90 | 16/16 |
| R9700 | Adaptive | 117.93 | 47.83 | 85.16 | 47.46 | 4.90 | 16/16 |
| RTX 4000 Ada | Off | 192.10 | 191.72 | 149.95 | 189.74 | 10.79 | 9/16 |
| RTX 4000 Ada | Eager | 565.90 | 192.37 | 296.02 | 187.66 | 9.60 | 9/16 |
| RTX 4000 Ada | Adaptive | 371.60 | 187.93 | 291.58 | 188.77 | 9.70 | 9/16 |

**Choosing a policy.** Keep checkpoints off for one-off Qwen4 questions.
Saving state for every eligible miss took time and host memory. By the
mixed workload, peak RSS had reached 20,259 MiB with eager retention,
19,824 MiB with adaptive retention and 18,748 MiB with retention off.
A separate 1 MiB control fit no snapshots and reached 47.07 tokens/s
on repeated Qwen4 prompts. Increasing the budget only makes sense when
prompts recur and the machine has host memory to spare.

For recurring prompts with occasional bursts of one-off requests,
try `runtime.adaptive_prefix_retention: true`. At eight clients on both
cards it skipped the initial donation, saved on the first timed wave and
reused on the second. That gave 49.95% reuse across those waves.
When the same long prompts repeat immediately, eager retention performed
best. A suffix edit can miss even when most of the input is unchanged.
These measurements do not support a general speedup for chat histories.

### Answer checks

We matched prompts across runs using user-text fingerprints, input counts,
client counts and output budgets. The fixed-length tests measure serving
speed. Their instructions deliberately ask for more text than can fit
in 32 output tokens.

With temperature zero, identical repeated prompts produced identical
text across starts within each InferFlux setting. Comparing eager to off
gave 32/32 identical responses on the RTX and 20/32 on the R9700.
The checkpoint path changes the prefill boundary. This experiment cannot
pin the wording difference to one operation. All 24 order-number
checks per card passed, including reversed and shuffled submissions.
The separate mixed workload grades only the questions with a known
answer. Neither check establishes accuracy on arbitrary prompts.

### Reproduction details

We used the [same host and Q4_K_M files](LOCAL_SERVING.md) for both
servers, with a separate build of llama.cpp v1.3.0
(`f1abd29bce8675f9c57a8d970e8a520b37f87b2a`). The repository still used v0.7.0
at the time. It now pins the tested v1.3.0 revision. For each card,
both executables loaded the same `libllama` and GGML shared libraries. We used CUDA 13.2 or ROCm 7.2 with
HIP graphs enabled. One generated HIP Flash Attention file,
`fattn-mma-f16-instance-f16-f16-ncols1_64-ncols2_1.cu`, used `-O2`
to avoid a compiler register allocation failure at `-O3`. We kept the
other Release settings. The local InferFlux Qwen4 template override
disabled thinking and matched the single-turn `qwen4-text` construction in
`request_body`. InferFlux received chat messages and llama-server received
rendered prompts at its completions endpoint. The template override
was specific to this experiment. The repository now applies the [compiler workaround](ROCM_INSTALLATION_GUIDE_WSL.md#flash-attention-build-on-gfx1201)
only on the affected toolchain.

The comparison covered 736 timed requests and 48 order-number checks
across 21 processes. The servers ran one at a time, with full layer offload, Flash Attention,
FP16 KV, eight independent 2,048-token slots and 512-token batches and
microbatches. InferFlux used `llama_cpp_cuda` or `llama_cpp_rocm` without
fallback, batch minimum and maximum 8, 50 ms accumulation, 32 initial
host pages with a 1,024-page ceiling, and session handles disabled.
We enabled decode refill and disabled batched refill prefill. The ROCm
runs used `INFERFLUX_ROCR_TAME=1` for InferFlux.

For the repeated workload each fresh server received eight different
1,024-token prompts in a warmup wave capped at eight output tokens.
Each of two timed waves repeated those prompts, with eight clients and
32 output tokens per request. We used temperature zero and seed 29.
We reversed the order of the two settings on the second startup pair.
Throughput is the arithmetic mean of four whole-wave output rates.
The p95 is the nearest-rank latency of 32 completed responses. Memory is
the maximum sampled during timed waves using `scripts/serving_memory.py`.
GPU memory is the Windows dedicated adapter counter above idle. Host RSS
includes mapped files. Sampling can miss brief peaks. Two starts per
setting show the spread between starts. Background CPU work varied,
including a low-priority CPU build during part of the run. InferFlux
on ROCm printed the [known shutdown warning](ROCM_INSTALLATION_GUIDE_WSL.md#hip-stream-shutdown-warning)
about two signals in SharedSignalPool with reuse both enabled and disabled.
