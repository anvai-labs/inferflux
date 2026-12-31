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
effect of the scheduler or compare native CUDA, Ollama or other models.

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
