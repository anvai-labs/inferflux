# Qwen2.5 3B on the Radeon AI PRO R9700 and RTX 4000 Ada

**For new 1,024-token prompts, choose the RTX 4000 Ada on this host.
For eight clients repeatedly sending the same long prompts, choose the
R9700.** At 256 tokens, the eight-client rates were within 1%.

On 31 December 2026 we served the same Q4_K_M file on both GPUs with
InferFlux. At eight clients, the RTX processed new 1,024-token requests
at 180.84 output tokens/s versus 164.46 on the R9700, a 10% lead.
The RTX also had lower p95 response time at 1.438 versus 1.628 seconds.
With exact repeats and live slot reuse, the R9700 led by 20% at 643.35
versus 536.27 tokens/s. This is a best case for reuse. A conversation
with changing messages may get much less benefit.

**Where did InferFlux beat standalone llama-server?** At eight clients
on new 1,024-token prompts, InferFlux delivered 19.8% higher throughput
on AMD and 22.8% higher on NVIDIA with sampled GPU peaks within 6 MiB
of the other server on each card. Standalone llama-server led on 40-token
prompts and exact live repeats on both cards. These tests compare HTTP
serving paths using the same inference libraries. They do not isolate the
effect of the scheduler. Native CUDA and other models are outside this test.

The [Ollama and LM Studio follow-up](#ollama-and-lm-studio) runs the
same prompts with reuse available on all servers. It has its own measurements
for InferFlux and llama-server. Use that table for comparisons across apps.

## New prompts

Eight requests per pass used a new card identifier near the start of
each prompt. Reuse was disabled and every response reported zero cached
tokens. The client replaced completed requests until all eight finished.
For eight clients that means one wave. Each request produced 32 tokens.

Throughput is aggregate output tokens per second. Paired values show
**R9700 / RTX 4000 Ada**. GPU memory is the sampled peak above idle
in MiB. Host memory is peak process-tree RSS in MiB.

| Input tokens | Clients | R9700 tok/s | RTX tok/s | p95 s | GPU MiB | Host MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 40 | 1 | 104.10 | 100.98 | 0.326 / 0.336 | 2,698 / 2,666 | 616 / 678 |
| 40 | 4 | 300.60 | 294.42 | 0.450 / 0.459 | 2,698 / 2,666 | 615 / 678 |
| 40 | 8 | 541.93 | 516.63 | 0.493 / 0.506 | 2,698 / 2,666 | 615 / 678 |
| 256 | 1 | 95.82 | 93.47 | 0.374 / 0.361 | 2,698 / 2,666 | 615 / 678 |
| 256 | 4 | 239.52 | 243.35 | 0.560 / 0.541 | 2,698 / 2,666 | 615 / 678 |
| 256 | 8 | 374.44 | 377.70 | 0.703 / 0.705 | 2,698 / 2,666 | 615 / 678 |
| 1,024 | 1 | 66.13 | 73.23 | 0.908 / 0.458 | 2,698 / 2,676 | 619 / 688 |
| 1,024 | 4 | 129.43 | 142.65 | 1.158 / 0.931 | 2,698 / 2,676 | 619 / 688 |
| 1,024 | 8 | 164.46 | 180.84 | 1.628 / 1.438 | 2,698 / 2,676 | 618 / 688 |

## Repeated prompts

Each client repeated a different 1,024-token prompt from warmup.
The off and live rows use matching prompts. The live runs reused
1,023 tokens per request and replayed one token for fresh logits.
The four-client test ran after the eight-client test, with eight slots
available throughout. Start means show how the results varied.

| GPU | Clients | Reuse | Mean tok/s | Starts A / B | p95 s | GPU MiB | Host MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R9700 | 4 | Off | 135.35 | 133.03 / 137.67 | 0.966 | 2,698 | 615 |
| R9700 | 4 | Live | 263.81 | 331.11 / 196.51 | 0.652 | 2,698 | 616 |
| R9700 | 8 | Off | 168.33 | 167.64 / 169.02 | 1.529 | 2,698 | 614 |
| R9700 | 8 | Live | 643.35 | 637.12 / 649.59 | 0.401 | 2,698 | 614 |
| RTX 4000 Ada | 4 | Off | 142.91 | 140.93 / 144.89 | 0.918 | 2,666 | 678 |
| RTX 4000 Ada | 4 | Live | 118.38 | 118.03 / 118.72 | 1.110 | 2,666 | 681 |
| RTX 4000 Ada | 8 | Off | 181.61 | 181.85 / 181.37 | 1.434 | 2,666 | 678 |
| RTX 4000 Ada | 8 | Live | 536.27 | 548.01 / 524.52 | 0.494 | 2,666 | 680 |

### Why the four-client result needs a separate check

The RTX averaged only 118.38 tokens/s with live reuse after eight clients,
below its 142.91 with reuse off. The R9700 also varied substantially
between starts. We repeated just the four-client live test in two new
processes per GPU, keeping eight slots and the same prompts. All 32
additional responses reused 1,023 tokens each.

| GPU | Mean tok/s | Starts A / B | p95 s | GPU MiB | Host MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| R9700 | 298.93 | 297.93 / 299.92 | 0.434 | 2,698 | 629 |
| RTX 4000 Ada | 284.88 | 284.38 / 285.38 | 0.450 | 2,666 | 675 |

The RTX slowdown did not reproduce from a fresh start. Prior load or
slot state may matter. The cause remains open. To repeat this control,
run only the four-client iteration on a fresh server with live reuse.

## Standalone llama-server at eight clients

The table compares serving paths on the same GPU. Each throughput cell
gives the mean in output tokens/s followed by both process means.
The p95 and memory columns show **InferFlux / llama-server**.
The first three rows per GPU use different prompts with reuse disabled.
The last two rows repeat the same eight prompts with reuse off and on.

| GPU | Input tokens | InferFlux | llama-server | p95 s | GPU MiB | Host MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R9700 | 40 | 541.93 (519.77 / 564.09) | 656.17 (647.31 / 665.03) | 0.493 / 0.405 | 2,698 / 2,700 | 615 / 616 |
| R9700 | 256 | 374.44 (364.69 / 384.19) | 361.45 (349.44 / 373.45) | 0.703 / 0.730 | 2,698 / 2,700 | 615 / 616 |
| R9700 | 1,024 | 164.46 (161.36 / 167.56) | 137.24 (131.93 / 142.55) | 1.628 / 1.928 | 2,698 / 2,700 | 618 / 619 |
| R9700 | 1,024 repeat off | 168.33 (167.64 / 169.02) | 140.32 (138.46 / 142.18) | 1.529 / 1.860 | 2,698 / 2,700 | 614 / 618 |
| R9700 | 1,024 repeat live | 643.35 (637.12 / 649.59) | 698.70 (711.18 / 686.23) | 0.401 / 0.383 | 2,698 / 2,700 | 614 / 615 |
| RTX 4000 Ada | 40 | 516.63 (526.42 / 506.83) | 573.14 (577.98 / 568.30) | 0.506 / 0.465 | 2,666 / 2,672 | 678 / 689 |
| RTX 4000 Ada | 256 | 377.70 (384.59 / 370.81) | 315.86 (294.41 / 337.30) | 0.705 / 0.884 | 2,666 / 2,670 | 678 / 689 |
| RTX 4000 Ada | 1,024 | 180.84 (181.29 / 180.39) | 147.32 (145.41 / 149.24) | 1.438 / 1.756 | 2,676 / 2,670 | 688 / 690 |
| RTX 4000 Ada | 1,024 repeat off | 181.61 (181.85 / 181.37) | 150.40 (149.52 / 151.28) | 1.434 / 1.723 | 2,666 / 2,670 | 678 / 689 |
| RTX 4000 Ada | 1,024 repeat live | 536.27 (548.01 / 524.52) | 564.24 (549.89 / 578.60) | 0.494 / 0.494 | 2,666 / 2,670 | 680 / 688 |

## Mixed questions and response checks

The 16-task mix combines short questions with open-ended requests.
Generation stops naturally or at 48 tokens. We used live slots, eight
clients and 64 responses per server and GPU. Only half of the responses
have exact-answer labels. Compare requests per second here because
response lengths can differ.

| GPU | Server | Requests/s | p95 s | Exact | GPU MiB | Host MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R9700 | InferFlux | 11.353 | 0.781 | 18/32 | 2,698 | 618 |
| R9700 | llama-server | 10.974 | 0.799 | 18/32 | 2,701 | 618 |
| RTX 4000 Ada | InferFlux | 10.022 | 0.875 | 18/32 | 2,666 | 681 |
| RTX 4000 Ada | llama-server | 10.071 | 0.922 | 18/32 | 2,670 | 689 |

All four configurations scored 18/32 on the labeled responses. Reuse
differed even with live slots enabled. InferFlux reported 0% of mixed
input tokens reused and llama-server reported 23.85% on each GPU.

In a separate InferFlux check, each card returned all 24 shuffled order
numbers correctly across three eight-client waves. The first wave reused
zero tokens and the next two each reused 2,488 of 2,496 input tokens.
This checks request routing. It cannot establish general answer quality.
Even with greedy decoding, only 252 of 384 corresponding fixed-length
InferFlux replies matched byte for byte between GPUs.

## How we measured

We ran one server on one GPU at a time on the same WSL2 workstation
(Ryzen 9 7950X). The AMD Radeon AI PRO R9700 has 32 GB and used ROCm 7.2.0
with HIP graphs. The NVIDIA RTX 4000 Ada has 20 GB and used CUDA 13.2.
These results compare **two complete serving configurations**. Changing
the card also changes its driver and software stack.

- Both used the same [Qwen2.5 3B Instruct Q4_K_M GGUF](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/tree/7dabda4d13d513e3e842b20f0d435c732f172cbe),
  SHA-256 `626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d`.
- We built InferFlux at `ed7021657` with the repository's
  [llama.cpp v1.3.0 pin](https://github.com/ggml-org/llama.cpp/tree/f1abd29bce8675f9c57a8d970e8a520b37f87b2a).
  On each GPU the standalone server from that revision loaded the
  same `libllama` and GGML libraries as InferFlux. We checked the loaded
  paths, full layer offload, GPU identity and effective backend.
  The [gfx1201 compiler workaround](ROCM_INSTALLATION_GUIDE_WSL.md#flash-attention-build-on-gfx1201)
  applied to one HIP source file shared by both AMD servers.
- All configurations had eight independent 2,048-token slots, FP16 KV,
  Flash Attention, a 512-token batch and a 512-token microbatch.
  InferFlux used `llama_cpp_rocm` or `llama_cpp_cuda` with fallback
  disabled. The scheduler waited up to 50 ms for a batch of eight,
  even at lower concurrency. This can add latency for a single user.
  We enabled decode refill, disabled batched refill prefill and session
  handles, and allowed the scheduler to grow from 32 to 1,024 host pages.
  On AMD we set `INFERFLUX_ROCR_TAME=1`.
- We used non-streaming HTTP on loopback with temperature zero and seed
  29. InferFlux received chat messages. The standalone server received
  the corresponding rendered single-turn prompt. We compared the
  user-text hashes and reported token counts. The check does not compare
  internal token IDs. Each workload began with an untimed wave of up to
  eight requests capped at eight generated tokens.
- Each configuration ran in two fresh processes. We reversed the order of
  the configurations for the second round. Each process ran two timed
  passes per setting. We report the arithmetic mean of the four pass
  rates. Each rate divides total output tokens by elapsed time from the
  first request start to the last response. The p95 is the nearest-rank
  latency of the pooled responses. It includes queuing, prefill and
  generation. A single-client rate reflects sequential requests.
- We collected dedicated adapter memory above the idle baseline and
  server process-tree RSS, including mapped files, with
  `scripts/serving_memory.py`. Peaks cover the timed windows. Sampling
  can miss short spikes. A few MiB of difference is weak evidence for a
  memory advantage. Two starts on one host cannot predict performance on
  other machines or show a statistically reliable lead for close results.

The 16 timed processes served 1,536 fixed-length and 256 mixed
requests. The routing and fresh four-client checks are separate.
Median memory sample spacing was 62 ms. A low-priority CPU build
ran on two cores during part of the experiment. The workstation
was not isolated from other host activity. We observed the known
[HIP shutdown warning](ROCM_INSTALLATION_GUIDE_WSL.md#hip-stream-shutdown-warning)
about two signals. All measured servers exited successfully.

## Repeat the comparison

Follow the [server setup](LOCAL_SERVING.md#repeat-the-workload) with
the pinned revision above. Use one fresh process per server, GPU and
cache setting. Set `ENGINE` to `inferflux` or `llama`, `PORT` to that
server's loopback port and `MODEL` to the same alias on both.
Export `INFERCTL_API_KEY` when running InferFlux.

| Setting | InferFlux runtime | Standalone llama-server |
| --- | --- | --- |
| Reuse disabled | `prefix_cache_capacity: 0` | `--cache-ram 0 --ctx-checkpoints 0 --no-cache-prompt` |
| Live slots | `prefix_cache_capacity: 256` | `--cache-ram 0 --ctx-checkpoints 0 --cache-prompt` |

Keep `prefix_checkpoint_mib: 0` and `adaptive_prefix_retention: false`
in both InferFlux configurations. In Bash, set `MODE` to `off` or
`live` for the running server.

```bash
out=$(mktemp -d)
bench=(python3 scripts/benchmark_local_serving.py --engine "$ENGINE"
       --model "$MODEL" --port "$PORT" --format qwen25-text --repeats 2)
fixed=(--tokens 32 --require-length)
reuse=(--require-no-reuse)
if [[ $MODE == live ]]; then reuse=(--min-reuse-fraction 0.95); fi
for clients in 8 4; do
  "${bench[@]}" "${fixed[@]}" "${reuse[@]}" --workload repeated \
    --input-tokens 1024 --clients "$clients" --output "$out/repeat$clients.jsonl"
done
if [[ $MODE == off ]]; then
  for length in short 256 1024; do
    pad=()
    if [[ $length != short ]]; then pad=(--input-tokens "$length"); fi
    "${bench[@]}" "${fixed[@]}" --workload herbs --clients 1 4 8 \
      --requests 8 --require-no-reuse "${pad[@]}" --output "$out/$length.jsonl"
  done
else
  "${bench[@]}" --workload mixed --clients 8 --requests 16 --tokens 48 \
    --output "$out/mixed.jsonl"
fi
```

For an independent answer check, use a new InferFlux process and follow
the [shuffled order-number test](CACHE_BENCHMARK.md#check-that-replies-stay-with-their-requests).

## Ollama and LM Studio

This follow-up uses the same Qwen2.5 3B Instruct Q4_K_M file and
request texts as the first comparison. We verified the model hash
and repeated the InferFlux and standalone runs with live reuse enabled.
These are separate measurements at InferFlux commit `2f76555e1`.

At eight clients with changing 1,024-token prompts, **InferFlux averaged
28.6% higher throughput than Ollama on AMD and 28.1% higher on NVIDIA**.
Sampled GPU memory above idle was 26 MiB lower for InferFlux than
for Ollama on both cards. This small difference may reflect sampling.
Standalone llama-server beat InferFlux on 40-token prompts and exact
repeats on both GPUs. The order changed with the workload.

The apps handled shared text differently. For those 1,024-token requests,
InferFlux reported zero reused tokens and standalone llama-server reported
0.59% reuse. Ollama's runner logged 842 prompt tokens evaluated per request
after the 256-token test. For exact repeats it logged one token evaluated.
We did not infer reuse from missing API fields.

We measured 2,800 responses across 14 loads, including 2,352 fixed-length
replies. Each configuration ran twice on the same workstation. We tested
Ollama first, then reversed the order of the InferFlux and llama-server
configurations between rounds, and ran LM Studio last. We did not
randomize the entire sequence. The installed LM Studio runtime selected
CUDA on Windows. We left this setting unchanged, so there is no AMD result
for LM Studio. Driver, operating system, cache layout and server differences
all affect the comparison.

### Eight clients with reuse available

The first three columns of rates use different prompts at each length.
The last column repeats each client's 1,024-token warmup prompt verbatim.
All rates are aggregate output tokens/s with 32 generated tokens per reply.
We report the arithmetic mean of four pass rates, giving each pass equal
weight regardless of duration.

| GPU | Server | 40 tokens | 256 tokens | 1,024 tokens | 1,024 repeated |
| --- | --- | ---: | ---: | ---: | ---: |
| R9700 | InferFlux | 561.20 | 320.44 | 164.48 | 622.93 |
| R9700 | llama-server | 652.67 | 331.37 | 125.94 | 660.59 |
| R9700 | Ollama | 473.99 | 278.43 | 127.91 | 359.28 |
| RTX 4000 Ada | InferFlux | 500.49 | 346.52 | 176.75 | 532.04 |
| RTX 4000 Ada | llama-server | 586.37 | 342.73 | 148.86 | 570.43 |
| RTX 4000 Ada | Ollama | 471.60 | 291.67 | 137.99 | 378.08 |
| RTX 4000 Ada | LM Studio | 174.42 | 147.21 | 40.03 | 23.80 |

**LM Studio logged delays during exact repeats.** The two timed
eight-client waves took 5.74 and 52.27 seconds on the first load and
6.22 and 56.81 seconds on the second. LM Studio logged one prompt token
evaluated per reply and individual prompt-cache updates above eight
seconds on both loads. We include this time because the client waited
for it. The measurements cannot isolate the cause or establish typical
performance for other LM Studio configurations. Two extra waves on a
fresh load without memory sampling took 39.54 and 59.23 seconds. These
16 responses are separate from the main results.

LM Studio also varied on changing 1,024-token prompts. Its four waves
took 3.88, 17.66, 3.91 and 18.26 seconds. Dividing all output tokens by
the sum of the four durations gives 23.43 tokens/s for changing prompts
and 8.46 tokens/s for exact repeats. These rates give longer passes
more weight and better describe elapsed time for the full sequence.

Results also varied between starts on the other servers. For example,
at eight clients and 256 input tokens on the R9700, InferFlux averaged
385.78 and 255.10 tokens/s across its two starts. Close rankings and
single runs are weak evidence for choosing a server.

### Latency and memory at 1,024 input tokens

These are the eight-client results for changing prompts. Each start
column gives the mean of two timed passes in output tokens/s. The p95 is
pooled across 32 requests. Memory columns give sampled peaks in MiB.
The GPU column measures dedicated adapter memory above idle. Host memory
uses RSS in WSL2 and Windows working set for LM Studio.

| GPU | Server | Starts A / B | p95 s | GPU MiB | Host MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| R9700 | InferFlux | 167.41 / 161.55 | 1.586 | 2,698 | 616 |
| R9700 | llama-server | 138.27 / 113.61 | 2.316 | 2,705 | 619 |
| R9700 | Ollama | 129.62 / 126.20 | 2.100 | 2,724 | 2,636 |
| RTX 4000 Ada | InferFlux | 178.99 / 174.51 | 1.510 | 2,666 | 681 |
| RTX 4000 Ada | llama-server | 148.77 / 148.95 | 1.723 | 2,670 | 688 |
| RTX 4000 Ada | Ollama | 137.38 / 138.61 | 1.919 | 2,692 | 2,780 |
| RTX 4000 Ada | LM Studio | 40.28 / 39.78 | 18.227 | 2,934 | 5,236 |

### One and four clients

Changing prompts use eight requests per pass. Each pair gives aggregate
output tokens/s at **one / four clients**. The four-client repeat test
followed the eight-client repeat test immediately. The last column
shows both four-client repeat start means. This order matters
for [the four-client slowdown](#why-the-four-client-result-needs-a-separate-check).

| GPU | Server | 40 tokens | 256 tokens | 1,024 tokens | Repeat at 4 | Repeat starts A / B |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| R9700 | InferFlux | 107.33 / 310.26 | 99.16 / 234.89 | 73.57 / 131.43 | 270.68 | 212.15 / 329.21 |
| R9700 | llama-server | 126.51 / 376.83 | 108.44 / 177.60 | 77.46 / 113.97 | 177.35 | 222.27 / 132.43 |
| R9700 | Ollama | 115.32 / 309.85 | 104.21 / 220.50 | 72.25 / 111.43 | 268.72 | 262.34 / 275.11 |
| RTX 4000 Ada | InferFlux | 98.86 / 286.33 | 91.82 / 230.69 | 71.74 / 140.56 | 115.75 | 116.85 / 114.64 |
| RTX 4000 Ada | llama-server | 115.97 / 349.90 | 107.38 / 208.32 | 80.59 / 137.02 | 234.54 | 343.15 / 125.93 |
| RTX 4000 Ada | Ollama | 105.96 / 303.43 | 98.66 / 228.19 | 72.80 / 126.30 | 276.61 | 272.83 / 280.40 |
| RTX 4000 Ada | LM Studio | 83.01 / 139.24 | 79.34 / 122.05 | 27.98 / 45.88 | 7.28 | 6.89 / 7.68 |

### Mixed questions at eight clients

Each configuration answered 64 questions. We scored only the 32 with
exact labels. This is a small format-sensitive check. Compare requests/s
here because generation can stop before the 48-token limit.

| GPU | Server | Requests/s | p95 s | Exact | GPU MiB | Host MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| R9700 | InferFlux | 10.688 | 0.803 | 18/32 | 2,698 | 616 |
| R9700 | llama-server | 9.532 | 0.944 | 18/32 | 2,705 | 617 |
| R9700 | Ollama | 9.467 | 1.040 | 19/32 | 2,724 | 3,362 |
| RTX 4000 Ada | InferFlux | 9.515 | 0.936 | 18/32 | 2,666 | 681 |
| RTX 4000 Ada | llama-server | 9.198 | 0.962 | 18/32 | 2,670 | 688 |
| RTX 4000 Ada | Ollama | 8.100 | 1.165 | 19/32 | 2,692 | 3,471 |
| RTX 4000 Ada | LM Studio | 4.656 | 2.351 | 20/32 | 2,936 | 5,978 |

### How to reproduce the installed-server runs

Use the same GGUF, scheduler settings, prompt format, warmups and
[benchmark commands](#repeat-the-comparison) as above. For this follow-up
use **one model load per GPU and server for the entire sequence**, then
unload and repeat. Set parallelism to eight. Run the following
in order, with two timed passes for every client count.

1. Run the 1,024-token exact repeats at eight clients and then four.
2. Run the herbs loop for 40, 256 and 1,024 tokens with 1, 4 and 8 clients.
   Omit `--require-no-reuse`. The input identifier changes between passes,
   but parts of the text recur between lengths.
3. Run the 16 mixed requests per pass at eight clients.

Use `MODE=live` for InferFlux and standalone llama-server. Execute **both**
the herbs loop and the mixed command in this sequence. The original script
block above runs only one of those branches. For the two additional servers,
omit the cache assertions and keep their existing cache behavior.

- **Ollama 0.40.26** used its bundled llama.cpp runner in WSL2. Use the
  [Ollama setup](LOCAL_SERVING.md#ollama) and `--engine ollama` for raw
  `/api/generate` requests. The model blob matched the GGUF hash. All
  four logs confirmed full offload, eight 2,048-token slots, FP16 KV, Flash
  Attention and 512-token batches and microbatches.
- **LM Studio 0.4.6** used the installed Windows CUDA 12 llama.cpp runtime
  2.14.0. Load the verified local file using
  `lms load <model-key> --gpu max --context-length 16384 --parallel 8`.
  Set `MODEL` to the loaded identifier. Run the same Python client on
  Windows with `--engine llama --format qwen25-text` for the raw
  `/v1/completions` route. This flag selects the request format.
  The application stayed open between model loads. LM Studio used a
  single 16,384-token pool shared across eight slots. Our initial
  2,048-token shared pool ran out of space during warmup. We excluded
  that attempt. The other servers allocated 2,048 tokens per slot.
  We verified all 37 layers on the RTX, a 576 MiB FP16 KV buffer, Flash
  Attention and 512-token batches and microbatches in both measured loads.

We sampled dedicated adapter memory above the pre-load baseline on the
same workstation. Median sample spacing was about 62 ms in WSL2 and
146–157 ms on Windows. The slower sampling can miss brief peaks.
For WSL2, host memory is the Linux process tree's RSS.
For LM Studio we identified the Windows application tree after loading,
including the UI, then sampled the sum of those processes’ working sets
during each pass. Both measures can count shared pages more than once.
Direct comparisons across operating systems are unreliable.
