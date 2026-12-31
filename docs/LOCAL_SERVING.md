# Local model serving on AMD and NVIDIA

For a direct comparison with the repository's llama.cpp v1.3.0 pin,
see [Qwen2.5 3B on the R9700 and RTX 4000 Ada](QWEN25_GPU_COMPARISON.md).
For current [Ollama and LM Studio measurements](QWEN25_GPU_COMPARISON.md#ollama-and-lm-studio),
use the comparison with shared prompts and two loads per configuration.
The earlier measurements below include other models and server versions.

On December 31, 2026, we ran short, non-streaming requests against
InferFlux, [Ollama 0.40.26](https://github.com/ollama/ollama/releases/tag/v0.40.26)
and the [standalone llama-server](https://github.com/ggml-org/llama.cpp/tree/60322a5ccada6cb80c3897ea6d7b9172fafb6e7c/tools/server)
distributed with llama.cpp. We used one WSL2 workstation with a Ryzen 9
7950X, a Radeon AI PRO R9700 (32 GB) and an RTX 4000 Ada (20 GB).
We ran one benchmark server at a time.

In the historical tables, **0/0** means zero RAM prompt-cache budget and
zero context checkpoints. A live slot may still reuse prompt tokens.
The measurements below predate in-place slot transfer and host
checkpoints in InferFlux.

For [repeated 1,024-token prompts at eight clients](CACHE_BENCHMARK.md#eight-occupied-slots-on-cuda-and-rocm),
we separately compared both servers with reuse enabled and disabled on
llama.cpp v1.3.0. With reuse enabled, InferFlux led on Qwen4 on the
R9700 (192.65 vs 155.72 tokens/s). Standalone llama-server led on
Qwen2.5 on the RTX (635.14 vs 562.77 tokens/s).

## What the measurements support

**At eight clients on the R9700, InferFlux served Qwen4 short requests
at 164.39 output tokens/s, 2.51× Ollama and 2.75× standalone llama-server
with its standard cache settings.** Disabling the standalone server's
RAM prompt cache and context checkpoints raised it to **176.40 tokens/s**.
That configuration led by 7.3% over InferFlux. All four averaged 32
generated tokens per response.

| Qwen4, eight clients | Output tokens/s | p95 seconds | Peak GPU Δ MiB | Host RSS MiB |
| --- | ---: | ---: | ---: | ---: |
| InferFlux on ROCm | 164.39 | 1.572 | 21,274 | 18,843 |
| llama-server | 59.77 | 4.996 | 21,360 | 27,121 |
| llama-server 0/0 | 176.40 | 1.529 | 21,337 | 19,205 |
| Ollama | 65.62 | 4.663 | 21,288 | 26,945 |

The default llama-server log shows an 8,192 MiB host prompt cache limit
and 63.094 MiB checkpoints. With `--cache-ram 0 --ctx-checkpoints 0`
the short test used 7,916 MiB less peak host RSS. Both controls changed
together. These prompts have distinct IDs near the start, giving the
cache little opportunity for reuse. Test repeated long prefixes before
choosing a cache policy for a real application.

**The ordering changed at 1,024 input tokens.** The fixed-pool
InferFlux run reached 45.21 tokens/s on Qwen4 versus 37.06 on the faster
llama-server configuration, 26.10 on Ollama and 24.75 on standard
llama-server. That is 22% more throughput than the faster standalone
configuration in this test. The difference in dedicated memory was
51 MiB in InferFlux's favor. See the [length sweep](#prompt-length-at-eight-clients)
and the [automatic growth check](#automatic-page-growth).

The strongest memory finding is within InferFlux. Reducing the number
of reserved logits rows saved 339 MiB on Qwen4 at the same context and
precision. The 14 MiB difference between InferFlux and Ollama is small
relative to a 21 GiB working set and desktop activity.

The ranking also depends on the work. On mixed Qwen4 requests InferFlux
completed 3.10 requests/s, Ollama 2.40 and llama-server 1.58 with its
standard cache settings or 4.49 with those settings disabled. All passed
48/48 short-answer checks. On the RTX 4000 Ada with mixed Qwen2.5 tasks,
llama-server and Ollama both finished more requests per second than
InferFlux. These results describe the entire serving path on this host.


The [later InferFlux verification](#timed-verification-after-the-token-fixes)
measured **157.98** and **43.40** tokens/s at eight clients on short
and 1,024-token Qwen4 prompts respectively. We did not rerun peers
in that verification. Use the original matched runs for cross-server
comparisons.

## Short prompts by GPU and backend

All rates are aggregate output tokens/s. Parentheses give both passes.
The three p95 values are whole-response latencies in seconds for 1, 4
and 8 clients. The model names denote the same Q4_K_M file across servers.

### Radeon AI PRO R9700 · ROCm 7.2

| Model | Server | 1 client | 4 clients | 8 clients | p95 seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen4 35B-A3B | InferFlux | 49.51 (50.3 / 48.7) | 119.42 (122.1 / 116.7) | 164.39 (164.3 / 164.5) | 0.679 / 1.164 / 1.572 |
| Qwen4 35B-A3B | llama-server | 29.01 (34.3 / 23.7) | 45.79 (53.2 / 38.4) | 59.77 (62.2 / 57.3) | 1.662 / 3.775 / 4.996 |
| Qwen4 35B-A3B | Ollama | 31.68 (27.1 / 36.3) | 46.98 (35.1 / 58.9) | 65.62 (58.2 / 73.0) | 1.420 / 4.190 / 4.663 |
| Qwen4 35B-A3B | llama-server 0/0 | 52.00 (50.3 / 53.7) | 117.19 (118.3 / 116.1) | 176.40 (176.4 / 176.4) | 0.681 / 1.205 / 1.529 |
| Qwen2.5 3B | InferFlux | 105.51 (107.2 / 103.8) | 292.89 (291.0 / 294.8) | 529.31 (525.6 / 533.0) | 0.325 / 0.447 / 0.495 |
| Qwen2.5 3B | llama-server | 117.91 (116.6 / 119.2) | 288.49 (263.1 / 313.9) | 506.15 (508.4 / 503.9) | 0.319 / 0.749 / 0.518 |
| Qwen2.5 3B | Ollama | 115.69 (114.6 / 116.8) | 294.62 (299.3 / 290.0) | 443.84 (458.8 / 428.9) | 0.306 / 0.490 / 0.601 |
| TinyLlama 1.1B | InferFlux | 180.71 (178.5 / 182.9) | 502.24 (495.5 / 509.0) | 1021.92 (1044.8 / 999.0) | 0.201 / 0.295 / 0.262 |
| TinyLlama 1.1B | llama-server | 249.25 (250.6 / 247.9) | 676.72 (706.2 / 647.2) | 1064.26 (1089.2 / 1039.3) | 0.156 / 0.219 / 0.248 |
| TinyLlama 1.1B | Ollama | 204.56 (212.7 / 196.4) | 446.47 (472.9 / 420.0) | 711.85 (726.7 / 697.0) | 0.188 / 0.318 / 0.390 |

Memory in MiB. Idle is the adapter baseline. Loaded and peak are
dedicated GPU deltas above idle. Peak columns follow client order 1 / 4 / 8.
The remaining columns are for eight clients. Efficiency is output tokens/s
per GiB of additional dedicated GPU memory.

| Model | Server | Idle | Loaded | Peak Δ | Shared Δ | Host RSS | Anonymous | Efficiency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4 35B-A3B | InferFlux | 5 | 21075 | 21274 / 21275 / 21274 | 209 | 18843 | 553 | 7.91 |
| Qwen4 35B-A3B | llama-server | 5 | 21119 | 21360 / 21360 / 21360 | 218 | 27121 | 8765 | 2.87 |
| Qwen4 35B-A3B | Ollama | 5 | 21132 | 21288 / 21288 / 21288 | 168 | 26945 | 8604 | 3.16 |
| Qwen4 35B-A3B | llama-server 0/0 | 5 | 21119 | 21337 / 21337 / 21337 | 211 | 19205 | 877 | 8.47 |
| Qwen2.5 3B | InferFlux | 5 | 2592 | 2679 / 2680 / 2679 | 124 | 543 | 255 | 202.32 |
| Qwen2.5 3B | llama-server | 5 | 2650 | 2688 / 2688 / 2688 | 125 | 711 | 421 | 192.82 |
| Qwen2.5 3B | Ollama | 5 | 2679 | 2718 / 2718 / 2718 | 118 | 805 | 457 | 167.22 |
| TinyLlama 1.1B | InferFlux | 5 | 1100 | 1154 / 1154 / 1154 | 126 | 371 | 216 | 906.8 |
| TinyLlama 1.1B | llama-server | 5 | 1138 | 1159 / 1158 / 1158 | 119 | 464 | 307 | 941.11 |
| TinyLlama 1.1B | Ollama | 5 | 1136 | 1158 / 1158 / 1158 | 91 | 524 | 308 | 629.48 |

InferFlux uses `llama_cpp_rocm`. The Qwen4 logs reported 41/41 layers
offloaded and substantial CPU-mapped weights. The offload count alone
does not establish that all tensors reside in VRAM.

### NVIDIA RTX 4000 Ada · CUDA 13.2

| Model | Server | 1 client | 4 clients | 8 clients | p95 seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5 3B | InferFlux | 96.05 (96.1 / 96.0) | 284.42 (287.1 / 281.7) | 473.37 (485.3 / 461.5) | 0.344 / 0.466 / 0.560 |
| Qwen2.5 3B | llama-server | 96.50 (104.6 / 88.4) | 273.76 (307.2 / 240.3) | 466.40 (470.1 / 462.7) | 0.423 / 0.584 / 0.573 |
| Qwen2.5 3B | Ollama | 104.65 (105.7 / 103.6) | 296.98 (306.0 / 288.0) | 462.95 (466.1 / 459.8) | 0.334 / 0.476 / 0.569 |
| Qwen2.5 3B | Native CUDA | 82.28 (82.8 / 81.7) | 167.58 (168.9 / 166.2) | 231.97 (232.1 / 231.9) | 0.410 / 0.821 / 1.467 |
| Qwen2.5 3B | Native MMA off | 68.51 (68.7 / 68.3) | 125.45 (126.9 / 124.0) | 137.40 (135.6 / 139.2) | 0.482 / 1.073 / 2.450 |
| TinyLlama 1.1B | InferFlux | 147.04 (157.7 / 136.4) | 558.15 (562.6 / 553.7) | 1017.31 (1048.9 / 985.7) | 0.372 / 0.238 / 0.275 |
| TinyLlama 1.1B | llama-server | 257.84 (257.9 / 257.8) | 727.54 (733.7 / 721.4) | 1146.87 (1226.5 / 1067.3) | 0.149 / 0.191 / 0.248 |
| TinyLlama 1.1B | Ollama | 231.25 (232.2 / 230.3) | 583.32 (601.6 / 565.0) | 885.32 (888.6 / 882.1) | 0.154 / 0.243 / 0.305 |
| TinyLlama 1.1B | Native CUDA † | 150.66 (149.9 / 151.4) | 278.02 (273.4 / 282.6) | 357.73 (367.8 / 347.7) | 0.224 / 0.495 / 0.781 |

Memory in MiB. Idle is the adapter baseline. Loaded and peak are
dedicated GPU deltas above idle. Peak columns follow client order 1 / 4 / 8.
The remaining columns are for eight clients. Efficiency is output tokens/s
per GiB of additional dedicated GPU memory.

| Model | Server | Idle | Loaded | Peak Δ | Shared Δ | Host RSS | Anonymous | Efficiency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5 3B | InferFlux | 1406 | 2658 | 2684 / 2684 / 2684 | 92 | 662 | 289 | 180.6 |
| Qwen2.5 3B | llama-server | 1406 | 2684 | 2690 / 2690 / 2690 | 92 | 838 | 465 | 177.54 |
| Qwen2.5 3B | Ollama | 1406 | 2680 | 2688 / 2688 / 2688 | 96 | 911 | 510 | 176.36 |
| Qwen2.5 3B | Native CUDA | 1406 | 4602 | 4078 / 4078 / 4078 | 66 | 2462 | 288 | 58.25 |
| Qwen2.5 3B | Native MMA off | 1406 | 4588 | 4050 / 4050 / 4050 | 66 | 2442 | 268 | 34.74 |
| TinyLlama 1.1B | InferFlux | 1406 | 1168 | 1190 / 1190 / 1190 | 88 | 476 | 239 | 875.4 |
| TinyLlama 1.1B | llama-server | 1406 | 1190 | 1192 / 1192 / 1194 | 87 | 595 | 358 | 983.58 |
| TinyLlama 1.1B | Ollama | 1406 | 1184 | 1190 / 1190 / 1190 | 92 | 683 | 416 | 761.82 |
| TinyLlama 1.1B | Native CUDA † | 1406 | 1660 | 1616 / 1616 / 1616 | 66 | 1224 | 406 | 226.68 |

InferFlux uses `llama_cpp_cuda` unless marked native. Both CUDA
providers loaded the same Q4_K_M GGUF file per model. Native CUDA
runs with fallback disabled. † Native TinyLlama rendered 63 input tokens per
short request versus 48 on the other paths. Treat its short results
separately. Both native and wrapper Qwen2.5 reported 40 input tokens.

## Prompt length at eight clients

We ran two passes of eight requests for each longer input size. The same
balcony question follows repeated gardening sentences. The card identifier comes before
the padding so servers see different requests. It does not measure document
comprehension. The short workload above has two waves of eight per pass.
The longer inputs use a single wave. Each entry below gives mean output
tokens/s (both passes), p95 seconds and additional peak GPU MiB. Host RSS is in MiB.

### R9700

| Model | Server | 256 tokens | 1,024 tokens | RSS 256 / 1,024 | Generated 256 / 1,024 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen4 35B-A3B | InferFlux | 103.61 (103.5 / 103.8) / 2.474 / 21321 | 45.21 (45.5 / 45.0) / 5.693 / 21356 | 18685 / 18738 | 512 / 512 |
| Qwen4 35B-A3B | llama-server | 47.04 (40.2 / 53.8) / 6.361 / 21354 | 24.75 (24.6 / 24.9) / 10.383 / 21355 | 22515 / 24788 | 512 / 512 |
| Qwen4 35B-A3B | Ollama | 45.72 (48.1 / 43.4) / 5.904 / 21298 | 26.10 (27.5 / 24.7) / 10.345 / 21299 | 22233 / 24459 | 512 / 512 |
| Qwen4 35B-A3B | llama-server 0/0 | 97.75 (96.5 / 99.0) / 2.650 / 21372 | 37.06 (36.3 / 37.8) / 7.049 / 21407 | 20380 / 20389 | 512 / 512 |
| Qwen2.5 3B | InferFlux | 382.62 (382.1 / 383.2) / 0.670 / 2684 | 168.85 (168.9 / 168.8) / 1.517 / 2692 | 545 / 576 | 512 / 512 |
| Qwen2.5 3B | llama-server | 252.32 (255.6 / 249.1) / 1.026 / 2694 | 110.85 (103.3 / 118.3) / 2.475 / 2694 | 719 / 1222 | 512 / 512 |
| Qwen2.5 3B | Ollama | 266.23 (262.5 / 270.0) / 0.975 / 2723 | 120.91 (121.0 / 120.8) / 2.119 / 2723 | 805 / 1296 | 512 / 512 |
| TinyLlama 1.1B | InferFlux | 823.98 (830.4 / 817.6) / 0.313 / 1163 | 367.55 (369.8 / 365.4) / 0.700 / 1163 | 373 / 387 | 512 / 512 |
| TinyLlama 1.1B | llama-server | 589.45 (567.3 / 611.6) / 0.450 / 1169 | 249.36 (248.0 / 250.7) / 1.031 / 1169 | 459 / 781 | 512 / 512 |
| TinyLlama 1.1B | Ollama | 536.19 (534.3 / 538.1) / 0.479 / 1160 | 257.21 (269.7 / 244.8) / 1.044 / 1160 | 517 / 843 | 512 / 512 |

### RTX 4000 Ada

| Model | Server | 256 tokens | 1,024 tokens | RSS 256 / 1,024 | Generated 256 / 1,024 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5 3B | InferFlux | 372.78 (371.5 / 374.1) / 0.689 / 2690 | 180.56 (178.6 / 182.5) / 1.434 / 2692 | 663 / 676 | 512 / 512 |
| Qwen2.5 3B | llama-server | 298.72 (311.4 / 286.1) / 0.895 / 2694 | 133.08 (134.5 / 131.7) / 1.942 / 2694 | 848 / 1353 | 512 / 512 |
| Qwen2.5 3B | Ollama | 282.78 (290.4 / 275.2) / 0.929 / 2692 | 135.30 (138.1 / 132.6) / 1.931 / 2692 | 916 / 1441 | 512 / 512 |
| Qwen2.5 3B | Native CUDA | 94.95 (94.8 / 95.1) / 2.699 / 4128 | 22.54 (22.6 / 22.5) / 11.385 / 4128 | 2684 / 2689 | 512 / 512 |
| TinyLlama 1.1B | InferFlux | 927.56 (931.4 / 923.7) / 0.277 / 1194 | 426.87 (427.9 / 425.8) / 0.601 / 1196 | 476 / 488 | 512 / 512 |
| TinyLlama 1.1B | llama-server | 629.81 (625.1 / 634.5) / 0.409 / 1198 | 267.52 (274.7 / 260.3) / 0.983 / 1198 | 593 / 915 | 512 / 512 |
| TinyLlama 1.1B | Ollama | 505.69 (530.5 / 480.9) / 0.531 / 1194 | 243.96 (251.5 / 236.4) / 1.080 / 1194 | 686 / 1011 | 512 / 512 |
| TinyLlama 1.1B | Native CUDA | 190.15 (187.8 / 192.5) / 1.362 / 1616 | 50.24 (50.3 / 50.2) / 5.103 / 1616 | 1233 / 1236 | 512 / 512 |

The llama.cpp providers on the two smaller models were faster than
both peers at 1,024 tokens on both GPUs in the fixed-pool runs. On
RTX Qwen2.5, for example, we measured **180.56 tokens/s** with the
CUDA provider, 135.30 on Ollama and 133.08 on standalone llama-server.
The native CUDA backend measured 22.54 tokens/s and used 4,128 MiB above
idle versus 2,692 MiB for the provider. Use the provider for this workload
on this machine. Native results are shown separately to make this choice
visible.

## Automatic page growth

A GPU with room for eight sequences may still have too few host pages
for batched prompt admission. The initial 256-page setup needs 136
pages at 256 input tokens but **520 pages at 1,024**. The longer runs
entered individual generation. In both TinyLlama runs the client rejected
a token count above the requested cap, even though the server logged 32
generated tokens per request. That build re-tokenized the returned text
to compute usage on the individual path. We excluded the entire
initial padded series, kept the
validation check, and repeated both lengths with a fixed 1,024-page pool.
The [subsequent token-count fix](#direct-generation-token-counts) was
tested separately from the original performance runs.

The following runs use a subsequent rebuild with [bounded page
growth](CONFIG_REFERENCE.md#kv-cache). TinyLlama omitted both page
settings. The two Qwen files used explicit values of 32 and 1,024.
We recorded `memory.paged_kv.total_blocks` before the first warmup and
after each pair of passes using `GET /v1/admin/cache`. The GPU settings,
output cap and client stayed the same. Each rate pair below compares
the fixed 1,024-page pool with automatic growth. The two memory columns
are sampled peaks for automatic growth. Text agreement covers 16
responses at each size.

| GPU and model | Pages at start → 256 → 1,024 | 256 fixed / auto | 1,024 fixed / auto | GPU Δ MiB 256 / 1,024 | RSS MiB 256 / 1,024 | Same text 256 / 1,024 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R9700 · Qwen4 35B-A3B | 32 → 153 → 585 | 103.61 / 104.27 | 45.21 / 44.86 | 21320 / 21354 | 18695 / 18731 | 16 / 16 |
| R9700 · Qwen2.5 3B | 32 → 153 → 585 | 382.62 / 376.73 | 168.85 / 167.34 | 2684 / 2691 | 541 / 553 | 16 / 16 |
| R9700 · TinyLlama 1.1B | 32 → 153 → 585 | 823.98 / 841.62 | 367.55 / 379.93 | 1157 / 1157 | 353 / 363 | 16 / 16 |
| RTX 4000 Ada · Qwen2.5 3B | 32 → 153 → 585 | 372.78 / 377.28 | 180.56 / 178.47 | 2690 / 2692 | 658 / 669 | 16 / 16 |
| RTX 4000 Ada · TinyLlama 1.1B | 32 → 153 → 585 | 927.56 / 945.56 | 426.87 / 433.44 | 1194 / 1196 | 472 / 482 | 16 / 16 |

All 160 response texts matched. Every length and provider recorded
69 phased decode steps including warmup, consistent with seven steps
for the warmup and 31 per timed wave after the initial token. We saw
no individual generation in these logs.

**Why 585 pages for 520 pages of work?** Each 1,024-token prompt needs
65 pages. The scheduler can reserve the next prompt before releasing
the previous prefix donor. Eight active or retained sequences plus one
incoming prompt need 585 pages. The same calculation gives 153 pages
for 256-token inputs. After the shorter runs, 136 pages were retained.
After the longer runs, zero pages were in use, while logical capacity
remained at 585.

At 16 KiB per page, 585 pages represent 9.14 MiB of logical primary
capacity versus 16 MiB for 1,024 pages. Both designs allocate page data
on use. The reduction in capacity is not a measured RSS saving. The new
pool releases buffers above its initial size on their final reference.
Across these ten comparisons, automatic growth was within 4% of the
fixed pool's throughput. There is no evidence here for a speed advantage
over an adequately sized fixed pool. The benefit is maintaining batched
admission as prompt lengths change within a host memory budget.

### Direct generation token counts

When the scheduler cannot admit a prompt into a phased batch, the
backend can generate the reply individually. The old path encoded the
finished text again to estimate usage. Adjacent pieces can merge or
split in that second pass. The text backend now reports the tokens it
consumed, including a decode seed when used. The scheduler uses the
same cumulative request count to determine whether direct and phased
replies exhausted `max_tokens`.

We replayed TinyLlama 1.1B Q4_K_M on the llama.cpp CUDA and ROCm
providers with eight concurrent clients. Each fresh server received
eight warmups capped at 8 tokens and two groups of eight requests
capped at 32. Each prompt had 1,024 tokens. This workload filled every
budget, so the expected total per row was 576 tokens.

| GPU | Host pages | Individual / phased replies | Reported tokens before | Reported tokens after | Correct `length` after |
|---|---|---:|---:|---:|---:|
| RTX 4000 Ada | Fixed 256 | 16 / 8 | 593 | 576 | 24/24 |
| RTX 4000 Ada | Fixed 1 | 24 / 0 | — | 576 | 24/24 |
| RTX 4000 Ada | 32 growing to at most 1,024 | 0 / 24 | — | 576 | 24/24 |
| Radeon AI PRO R9700 | Fixed 256 | 16 / 8 | — | 576 | 24/24 |
| Radeon AI PRO R9700 | Fixed 1 | 24 / 0 | 602 | 576 | 24/24 |
| Radeon AI PRO R9700 | 32 growing to at most 1,024 | 0 / 24 | — | 576 | 24/24 |

Only the two rows with a before count had a pre-fix replay. All 48
paired replies had identical text. After the count fix alone, all 64
phased replies still reported `stop` at the limit. With both fixes,
**144/144** replies reported the expected usage and finish reason
(3,456 output tokens total). The finish-reason change preserved all
144 response texts. This was a correctness check and contributes no
samples to the throughput or memory comparisons.

To repeat the check, use the eight-slot configuration below and verify
the provider and placement with `inferctl models`. For fixed budgets
set `runtime.paged_kv.cpu_pages` only. For growth set `cpu_pages: 32`
and `max_cpu_pages: 1024`. Restart for each setting and use a new output
file. Include the printed warmup summary when checking the total.
Use `--require-length` only for this full-budget check. A normal
workload can legitimately stop early.

```sh
python3 scripts/benchmark_local_serving.py --engine inferflux --port 18937 \
  --format tinyllama-text --model "$MODEL" --clients 8 --requests 8 \
  --input-tokens 1024 --tokens 32 --repeats 2 --require-length --output "$OUTPUT"
```

## Timed verification after the token fixes

We retested InferFlux with [corrected completion counts](#direct-generation-token-counts)
and finish reasons. The comparison with Ollama and standalone llama-server
above uses the original builds. We kept this verification separate because
it changed the batch order, the page policy and the server code.

**All rows use Q4_K_M GGUF weights.** For both RTX models, the
two providers resolved to the same file and the hashes matched the
[model list](#builds-and-files). We checked the native loader's
quantization log as well as the format and path in `inferctl models`.
Both providers used FP16 KV caches. Native CUDA also logged FP16
as its inference dtype. See the [separate BF16 comparison](#native-bf16-safetensors-on-the-rtx-4000-ada)
for the original safetensors checkpoints.

Each metric lists **four / eight clients**. ROCm means llama.cpp on the
R9700. CUDA means llama.cpp on the RTX 4000 Ada. Native CUDA uses
InferFlux kernels on the same RTX. We checked the selected provider
with `inferctl` and the GPU in the server log. Backend fallback was
disabled. The memory columns show the sampled peak of dedicated GPU
memory above idle and the peak Linux process-tree RSS. Both exclude
warmup. The p95 covers the full non-streaming request.

| Provider | Model (Q4_K_M GGUF) | Input tokens | Output tokens/s | p95 s | GPU Δ MiB | RSS MiB |
|---|---|---:|---:|---:|---:|---:|
| ROCm | Qwen4 35B-A3B | 55 | 114.94 / 157.98 | 1.167 / 1.633 | 21,273 / 21,274 | 18,855 / 18,787 |
| ROCm | Qwen4 35B-A3B | 256 | 76.58 / 95.00 | 1.733 / 2.720 | 21,324 / 21,324 | 18,949 / 18,942 |
| ROCm | Qwen4 35B-A3B | 1,024 | 39.74 / 43.40 | 3.263 / 5.930 | 21,358 / 21,358 | 18,978 / 18,976 |
| ROCm | Qwen2.5 3B | 40 | 311.52 / 560.20 | 0.417 / 0.465 | 2,679 / 2,679 | 541 / 540 |
| ROCm | Qwen2.5 3B | 256 | 248.02 / 379.13 | 0.519 / 0.679 | 2,684 / 2,683 | 542 / 541 |
| ROCm | Qwen2.5 3B | 1,024 | 136.64 / 169.09 | 0.941 / 1.518 | 2,691 / 2,691 | 553 / 552 |
| ROCm | TinyLlama 1.1B | 48 | 580.65 / 1224.20 | 0.223 / 0.211 | 1,153 / 1,153 | 352 / 351 |
| ROCm | TinyLlama 1.1B | 256 | 487.81 / 840.54 | 0.264 / 0.305 | 1,157 / 1,158 | 353 / 353 |
| ROCm | TinyLlama 1.1B | 1,024 | 286.53 / 384.43 | 0.457 / 0.666 | 1,157 / 1,157 | 379 / 379 |
| CUDA | Qwen2.5 3B | 40 | 288.68 / 504.31 | 0.455 / 0.520 | 2,684 / 2,684 | 655 / 655 |
| CUDA | Qwen2.5 3B | 256 | 238.62 / 370.61 | 0.546 / 0.702 | 2,690 / 2,690 | 659 / 659 |
| CUDA | Qwen2.5 3B | 1,024 | 141.69 / 180.62 | 0.912 / 1.429 | 2,692 / 2,692 | 669 / 669 |
| CUDA | TinyLlama 1.1B | 48 | 621.82 / 1299.22 | 0.210 / 0.200 | 1,190 / 1,190 | 469 / 469 |
| CUDA | TinyLlama 1.1B | 256 | 523.20 / 912.81 | 0.247 / 0.283 | 1,194 / 1,194 | 472 / 472 |
| CUDA | TinyLlama 1.1B | 1,024 | 322.47 / 445.10 | 0.404 / 0.580 | 1,196 / 1,196 | 482 / 482 |
| Native CUDA | Qwen2.5 3B | 40 | 172.84 / 220.64 | 0.825 / 1.257 | 4,078 / 4,078 | 2,458 / 2,458 |
| Native CUDA | Qwen2.5 3B | 256 | 80.92 / 95.65 | 1.839 / 2.686 | 4,128 / 4,128 | 2,674 / 2,674 |
| Native CUDA | Qwen2.5 3B | 1,024 | 21.34 / 22.41 | 7.348 / 11.449 | 4,128 / 4,128 | 2,681 / 2,681 |
| Native CUDA | TinyLlama 1.1B | 63 | 264.42 / 358.84 | 0.687 / 0.769 | 1,616 / 1,616 | 1,218 / 1,218 |
| Native CUDA | TinyLlama 1.1B | 256 | 161.26 / 188.09 | 0.982 / 1.380 | 1,616 / 1,616 | 1,221 / 1,221 |
| Native CUDA | TinyLlama 1.1B | 1,024 | 48.82 / 52.00 | 3.797 / 4.946 | 1,616 / 1,616 | 1,228 / 1,228 |

**Provider choice matters.** On the RTX with 1,024-token Qwen2.5
prompts, increasing concurrency from four to eight raised throughput
by 27% on the llama.cpp provider and 5% on native CUDA. At eight clients
llama.cpp used 1,436 MiB less dedicated GPU memory and 2,012 MiB less
host RSS. For this GGUF and machine, choose `llama_cpp_cuda`. A native
kernel speedup in isolation would need an end-to-end retest.

**Protocol.** Each of seven model and provider pairs ran in a new
server with a 32-page initial pool and a 1,024-page ceiling. We ran
the short, 256-token and 1,024-token prompts in that order. Each
length started with eight warmups capped at eight output tokens. Timed
passes used 4 → 8 → 8 → 4 clients with 16 requests per short pass and
eight per padded pass. Each throughput value is the mean of two pass
rates. The p95 pools those two passes, so at padded lengths it is
the slowest of 16 observations. Separate client batches ran on the same
host. Changes versus the original measurements cannot be attributed
to the accounting fix alone. See the [reproduction commands](#repeat-verification-at-four-and-eight-clients).

All **896 timed replies** and 168 warmups reached their limits and
reported `length`. At 32 tokens per timed reply that gives 28,672
output tokens. We compared identical request tags with the earlier
short and padded runs where available. All 480 paired llama.cpp texts
and all 96 native CUDA Qwen2.5 texts matched. Native CUDA TinyLlama
matched 69/96. Its other 27 replies changed text despite the same
input and output lengths. These checks measure repeatability. The open
responses were not graded for quality.

### Page budget controls on TinyLlama

Four concurrent 1,024-token prompts require 260 scheduler pages before
reuse. Even the four-client pass can exceed a fixed 256-page budget.
To separate the effect of page limits from earlier prompt traffic, we
restarted the server for every row and order, ran only 1,024-token
inputs and held the llama.cpp provider and GPU settings constant.

For each GPU, order A ran fixed 256, automatic growth and fixed 1,024.
Order B ran the reverse. For fixed pools, set only `cpu_pages`. For
growth omit both page settings. Use the [verification commands](#repeat-verification-at-four-and-eight-clients)
with only `1024` in the loop. Each order contains two passes per
client count. The first two rate columns average four passes each
in output tokens/s. The last four columns cover eight clients, with
rates split by order, pooled p95 and peak memory across both orders.

| GPU | Host pages | 4 clients | 8 clients | 8 clients A / B | p95 s | GPU Δ MiB | RSS MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| R9700 | Fixed 256 | 168.63 | 177.46 | 165.87 / 189.05 | 1.473 | 1,158 | 383 |
| R9700 | 32 to 1,024 | 281.90 | 350.85 | 367.75 / 333.96 | 0.809 | 1,158 | 378 |
| R9700 | Fixed 1,024 | 283.81 | 376.04 | 374.52 / 377.56 | 0.685 | 1,158 | 369 |
| RTX 4000 Ada | Fixed 256 | 189.76 | 200.80 | 202.22 / 199.38 | 1.290 | 1,200 | 486 |
| RTX 4000 Ada | 32 to 1,024 | 319.05 | 429.96 | 421.61 / 438.32 | 0.613 | 1,196 | 482 |
| RTX 4000 Ada | Fixed 1,024 | 317.91 | 431.84 | 425.96 / 437.73 | 0.609 | 1,196 | 489 |

At eight clients, automatic growth delivered **1.98×** the output rate
of fixed 256 on the Radeon and **2.14×** on the RTX. Compared with
fixed 1,024, growth was 6.7% slower on the Radeon and 0.4% slower on
the RTX. The Radeon growth runs varied by 34 tokens/s across orders.
Two server starts per setting cannot isolate a small performance cost
of the allocator. The three GPU memory peaks differed by at most
4 MiB within each GPU. Host RSS showed no consistent saving.

**Why the small pool lost throughput.** Every fixed-256 process
reported seven phased decode steps during the eight-token warmup and
32 individual generations of 32 tokens. Every larger or growing pool
recorded 193 phased steps including warmup, with no individual calls.
Growth reached 585 pages. Both adequately sized configurations still
held 520 pages for prefix reuse at the final snapshot. The earlier
eight-client-only experiment ended with zero in use. The last pass in
this series used four clients. Check `prefix_retained_blocks` when
assessing how much capacity is still occupied.

The 384 timed replies in these controls all reported 32 tokens and
`length`. For each GPU we compared the same tags against its first
growth run. All 128 fixed-1,024 replies and all 64 replies in the
second growth runs matched the reference text. Fixed 256 matched
96/128. Changing the execution path can affect wording even with
temperature zero and a fixed seed.

The full follow-up covers 1,344 timed replies across 140 passes
and 21 server starts, plus 280 warmups. This includes 896 timed
replies in the provider table, 384 in the fresh-server controls and
64 in two preliminary fixed-256 runs. Those preliminary runs reached
189.66 tokens/s on the Radeon and 199.36 on the RTX at eight clients.
They are excluded from both tables. Every timed reply passed the
full-budget check, for 43,008 output tokens. The median sampling
interval was 62 ms. All servers exited with status zero. The
[HIP shutdown warning](ROCM_INSTALLATION_GUIDE_WSL.md#hip-stream-shutdown-warning)
persisted on ROCm.

## Native BF16 safetensors on the RTX 4000 Ada

This separate run tested three configurations in InferFlux. Both GGUF
providers read the same Q4_K_M file per model and used FP16 KV. Native
CUDA also loaded the original BF16 safetensors with BF16 compute and KV.
The llama.cpp rows use InferFlux's `llama_cpp_cuda` provider. All six
servers used the same fresh CUDA build and ran one at a time.

Each cell reports **four / eight clients**. Throughput is the mean of
two pass rates. Latency is pooled end-to-end p95. GPU is sampled peak
dedicated adapter memory above idle and RSS is peak host process memory,
both in MiB. The two memory columns measure different resources.

| Model | Provider and weights | Input tokens | Output tokens/s | p95 seconds | GPU Δ MiB | RSS MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| TinyLlama | llama.cpp Q4_K_M | 48 | 574.36 / 1156.07 | 0.232 / 0.245 | 1,190 / 1,190 | 469 / 469 |
| TinyLlama | llama.cpp Q4_K_M | 256 | 441.40 / 750.41 | 0.335 / 0.341 | 1,194 / 1,194 | 472 / 472 |
| TinyLlama | llama.cpp Q4_K_M | 1,024 | 309.74 / 405.85 | 0.424 / 0.644 | 1,196 / 1,196 | 482 / 482 |
| TinyLlama | Native Q4_K_M | 63 | 284.59 / 378.16 | 0.485 / 0.694 | 1,616 / 1,616 | 1,218 / 1,218 |
| TinyLlama | Native Q4_K_M | 256 | 166.60 / 196.52 | 0.791 / 1.313 | 1,616 / 1,616 | 1,220 / 1,220 |
| TinyLlama | Native Q4_K_M | 1,024 | 49.53 / 51.95 | 2.621 / 4.981 | 1,616 / 1,616 | 1,227 / 1,227 |
| TinyLlama | Native BF16 | 63 | 301.60 / 475.96 | 0.452 / 0.565 | 2,768 / 2,768 | 557 / 557 |
| TinyLlama | Native BF16 | 256 | 185.00 / 249.16 | 0.729 / 1.027 | 2,768 / 2,768 | 559 / 559 |
| TinyLlama | Native BF16 | 1,024 | 56.16 / 61.72 | 2.319 / 4.153 | 2,768 / 2,768 | 566 / 566 |
| Qwen2.5 | llama.cpp Q4_K_M | 40 | 292.89 / 504.49 | 0.445 / 0.516 | 2,684 / 2,684 | 655 / 655 |
| Qwen2.5 | llama.cpp Q4_K_M | 256 | 241.50 / 275.20 | 0.543 / 1.432 | 2,690 / 2,690 | 659 / 659 |
| Qwen2.5 | llama.cpp Q4_K_M | 1,024 | 137.26 / 141.83 | 0.965 / 2.050 | 2,692 / 2,692 | 669 / 669 |
| Qwen2.5 | Native Q4_K_M | 40 | 174.73 / 233.48 | 0.778 / 1.282 | 4,078 / 4,079 | 2,459 / 2,459 |
| Qwen2.5 | Native Q4_K_M | 256 | 84.74 / 97.52 | 1.549 / 2.667 | 4,128 / 4,128 | 2,674 / 2,674 |
| Qwen2.5 | Native Q4_K_M | 1,024 | 22.42 / 22.97 | 5.741 / 11.194 | 4,129 / 4,128 | 2,681 / 2,681 |
| Qwen2.5 | Native BF16 | 40 | 133.63 / 161.31 | 1.107 / 3.501 | 6,818 / 6,818 | 609 / 609 |
| Qwen2.5 | Native BF16 | 256 | 87.04 / 125.67 | 1.691 / 2.076 | 6,818 / 6,818 | 613 / 613 |
| Qwen2.5 | Native BF16 | 1,024 | 26.17 / 27.94 | 5.947 / 9.308 | 6,818 / 6,818 | 620 / 620 |

**For Qwen2.5 on this RTX, choose `llama_cpp_cuda` when serving GGUF
for throughput.** It led all three fixed lengths and had the lowest
dedicated GPU peak. Native BF16 had the lowest host RSS. Within native
CUDA, Q4_K_M led on the short input and BF16 led at 256 and 1,024
tokens. At eight clients
and 1,024 input tokens, switching from native Q4_K_M to BF16 gained
4.97 tokens/s, added 2,690 MiB on the GPU and reduced host RSS by
2,061 MiB.

Some short passes varied considerably. At eight clients, the two
Qwen2.5 BF16 short passes reached 111.71 and 210.92 tokens/s. The
llama.cpp provider's 256-token passes reached 371.69 and 178.70
tokens/s. For 1,024 tokens the ranges were 27.50–28.38 for BF16,
22.87–23.06 for native GGUF and 124.87–158.79 for llama.cpp GGUF.

The short TinyLlama prompt used 48 tokens through llama.cpp and 63
through native CUDA because the chat templates differed. Padding matched
token counts at 256 and 1,024, but the rendered prompts still differed.
Changing from native GGUF to native BF16 also changes the tokenizer,
weight layout, math precision and KV type. The table measures these
configurations as a whole. Two passes on one host cannot establish a
general ranking.

### Mixed answers at eight clients

After the three fixed lengths, each server ran two passes of 16 mixed
requests with a 48-token cap and natural stops. Eight questions per pass
had a short expected answer. The check ignores surrounding whitespace
and case. A correct explanation with extra words can fail this check.
The remaining tasks were open-ended and ungraded.

| Model | Provider and weights | Output tokens/s | p95 seconds | Exact answers |
| --- | --- | ---: | ---: | ---: |
| TinyLlama | llama.cpp Q4_K_M | 923.47 | 0.501 | 0/16 |
| TinyLlama | Native Q4_K_M | 456.57 | 0.858 | 0/16 |
| TinyLlama | Native BF16 | 467.99 | 0.898 | 0/16 |
| Qwen2.5 | llama.cpp Q4_K_M | 168.02 | 2.305 | 9/16 |
| Qwen2.5 | Native Q4_K_M | 203.35 | 1.642 | 10/16 |
| Qwen2.5 | Native BF16 | 159.02 | 1.885 | 10/16 |

TinyLlama failed every exact-answer check. For example, when asked for
the number of mugs on six trays of seven, all three TinyLlama paths
started an explanation in the first pass despite a digits-only request.
All three Qwen paths returned `42`. Treat the TinyLlama rates as load
measurements only.

**Verification.** The six runs cover 960 timed requests and 192 warmups.
All 768 fixed-length replies reached 32 tokens with a length stop.
We checked input counts, concurrency, memory samples, nonempty responses,
server exit status and provider identity. `inferctl models` showed no
fallback. The native runs disabled the parity delegate and verified
the device, weight upload and KV precision in the startup logs.

The BF16 checkpoints were [TinyLlama 1.1B Chat v1.0](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0/tree/fe8a4ea1ffedaf415f4da2f062534de366a451e6)
and [Qwen2.5 3B Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/tree/aa8e72537993ba99e69dfaafa59ed015b17504d1).
We verified the weight file hashes and tensor dtypes. We excluded two
earlier TinyLlama trials with incorrect text. The corrected build handles
the tokenizer's SentencePiece normalizer and byte fallback, and pairs
the two halves of each attention head for Llama safetensors. Converted
Llama GGUF stores the rotary pairs next to one another. We also excluded
an early Qwen BF16 run that added an extra beginning-of-sequence token.
The corrected loader respects `add_bos_token: false`. With special-token
handling enabled, all 128 rendered prompts per model produced the same
token IDs as Hugging Face Tokenizers on the same strings. This checks
tokenization separately from template selection and generation.

To repeat, use the [verification loop](#repeat-verification-at-four-and-eight-clients)
and the [native precision checks](CONFIG_REFERENCE.md#verify-native-cuda-precision).
For BF16, point `path` to the checkpoint directory, choose
`format: safetensors`, set `runtime.cuda.kv_cache_dtype: bf16` and
leave `INFERFLUX_CUDA_DTYPE` unset. Keep the eight 2,048-token slots
and the same harness format for each model. Follow the fixed lengths
with the mixed pass on the same server.

```bash
python3 scripts/benchmark_local_serving.py --engine inferflux --port 18937 \
  --model "$MODEL" --format "$FORMAT" --clients 8 --tokens 48 \
  --workload mixed --requests 16 --repeats 2 --output "$TRIAL/mixed.jsonl"
```

## What changed in memory

The prior llama.cpp provider accepted the library default of reserving
one output row per prompt batch token. We set the generation limit to
one vocabulary row per sequence. Eight slots now request eight rows even
when prefill processes up to 512 tokens. Embedding contexts retain
their own output policy. The GPU weight buffers, KV precision and total
context remain the same. Compute buffer sizes come from llama.cpp logs.
Adapter peaks, throughput and matching output counts cover the short
eight-client runs. Each before/after pair is a separate server launch.

| GPU and model | Compute MiB | GPU Δ MiB | Host RSS MiB | Output tokens/s | Same text |
| --- | ---: | ---: | ---: | ---: | ---: |
| R9700 · Qwen4 35B-A3B | 511.95 → 173.19 | 21613 → 21274 | 18841 → 18843 | 167.45 → 164.39 | 32/32 |
| R9700 · Qwen2.5 3B | 314.77 → 82.51 | 2912 → 2679 | 559 → 543 | 549.23 → 529.31 | 32/32 |
| R9700 · TinyLlama 1.1B | 80.52 → 51.01 | 1184 → 1154 | 354 → 371 | 1114.39 → 1021.92 | 32/32 |
| RTX 4000 Ada · Qwen2.5 3B | 314.77 → 82.51 | 2916 → 2684 | 662 → 662 | 503.12 → 473.37 | 32/32 |
| RTX 4000 Ada · TinyLlama 1.1B | 80.52 → 51.01 | 1220 → 1190 | 476 → 476 | 1235.08 → 1017.31 | 32/32 |

The measured savings track the change in compute space. For Qwen4 the
GPU model buffer was 19,861.46 MiB, the two KV buffers totaled 400 MiB
and recurrent state occupied 504.75 MiB. Other driver and runtime
allocations also contribute to the adapter peak. File size alone cannot
predict it. All five eight-client short comparisons had lower mean
throughput after the change, by 1.8% to 17.6%, despite identical text.
The builds ran at different times. The TinyLlama order checks below
show how much these measurements can vary. The change reduces reservation and does not guarantee a
throughput gain.

The [startup advisor](Architecture.md#generation-memory-in-the-llamacpp-providers)
uses verified device weight sizes and loaded geometry when available.
At 2,048 tokens, F16 KV storage per slot is 72 MiB on this Qwen2.5 file
and 44 MiB on TinyLlama. Other architectures can require a heuristic.
The advisor reports estimates. It does not change the live allocation.

Native CUDA uses different buffers. For Qwen2.5 its ledger included
576 MiB of KV and 535.15 MiB of transformed weights for quantized
matrix multiplication. Turning off the MMA dispatch with
`INFERFLUX_CUDA_MMQ_MMA=0` left those transformed weights in the ledger.
The row marked **Native MMA off** tests this setting. It is not a
memory-saving preset.


## Mixed tasks

Each server received 96 requests with a 48-token output cap. The exact
checks cover 48 short responses. For this variable-output workload,
compare requests/s and the number of tokens actually produced alongside
latency. Each parenthesis contains the three pass rates.

| GPU and model | Server | Requests/s | p95 s | Generated | Exact | GPU Δ MiB | RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R9700 · Qwen4 35B-A3B | InferFlux | 3.10 (2.88 / 3.26 / 3.15) | 4.828 | 2448 | 48/48 | 21281 | 19947 |
| R9700 · Qwen4 35B-A3B | llama-server | 1.58 (1.35 / 1.61 / 1.78) | 10.356 | 2496 | 48/48 | 21364 | 28873 |
| R9700 · Qwen4 35B-A3B | Ollama | 2.40 (2.27 / 2.44 / 2.48) | 6.4 | 2496 | 48/48 | 21291 | 28710 |
| R9700 · Qwen4 35B-A3B | llama-server 0/0 | 4.49 (4.50 / 4.40 / 4.57) | 3.12 | 2496 | 48/48 | 21341 | 20303 |
| RTX 4000 Ada · Qwen2.5 3B | InferFlux | 4.40 (5.04 / 4.21 / 3.94) | 3.54 | 2906 | 27/48 | 2684 | 663 |
| RTX 4000 Ada · Qwen2.5 3B | llama-server | 8.32 (7.33 / 8.31 / 9.31) | 1.597 | 2944 | 28/48 | 2692 | 1138 |
| RTX 4000 Ada · Qwen2.5 3B | Ollama | 7.71 (8.27 / 7.89 / 6.98) | 1.475 | 2947 | 27/48 | 2688 | 1242 |

At temperature zero, the before/after InferFlux runs matched exactly
on 70 of 96 mixed Qwen4 responses and 80 of 96 mixed Qwen2.5 responses.
The short-answer scores were unchanged. These totals do not establish
equivalent quality on the remaining answers.

## What the scheduler contributes

The [architecture diagram](Architecture.md#local-phased-completion)
shows when a waiting prompt can replace a finished sequence. We ran two
fresh starts of the earlier build for each GPU, changing only decode
refill. Each used the mixed client directly after loading. Counters
include eight warmups in addition to timed requests. An event can
admit several requests. Fewer decode steps can reduce overhead while
replacement prefill can delay longer responses.

| GPU and model | Setting | Refill events | Decode steps | Requests/s | p95 s | Exact | GPU Δ MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R9700 · Qwen4 35B-A3B | Refill off | 0 | 571 | 2.625 | 6.029 | 48/48 | 21620 |
| R9700 · Qwen4 35B-A3B | Refill on | 50 | 367 | 3.076 | 5.71 | 48/48 | 21619 |
| RTX 4000 Ada · Qwen2.5 3B | Refill off | 0 | 806 | 4.262 | 3.039 | 27/48 | 2916 |
| RTX 4000 Ada · Qwen2.5 3B | Refill on | 52 | 442 | 4.954 | 2.926 | 27/48 | 2916 |

The earlier fixed-length workload recorded zero refill events on these
providers. Refill cannot explain a throughput difference on those runs.
Both servers can batch requests. Their admission, cache handling and API
paths differ. The measurements below test specific choices.

### Changing the server order and admission threshold

On the RTX 4000 Ada, we repeated TinyLlama at eight clients with twice
as many requests per pass. Use `--clients 8 --requests 32 --tokens 32
--repeats 3` on the short task. Start each server fresh. Run A followed
the table from top to bottom. Run B reversed it. For InferFlux change
only `min_batch_size` between 8 and 1, keeping `max_batch_size: 8`,
`batch_accumulation_ms: 50` and decode refill enabled.

| Server | A tokens/s | B tokens/s | p95 seconds A / B | Peak GPU Δ MiB A / B |
| --- | ---: | ---: | ---: | ---: |
| Ollama | 919.07 | 963.43 | 0.295 / 0.301 | 1,188 / 1,188 |
| InferFlux min 8 | 1,222.20 | 1,258.39 | 0.226 / 0.218 | 1,190 / 1,190 |
| llama-server | 1,116.30 | 1,110.64 | 0.254 / 0.257 | 1,192 / 1,192 |
| InferFlux min 1 | 814.39 | 805.79 | 0.449 / 0.455 | 1,190 / 1,190 |

With a minimum of eight, both runs recorded 379 decode steps, all
eight rows wide, and zero refills. With a minimum of one, the runs
recorded 380 and 379 steps, also nearly all full, but with 14 and 13
refill events. Time in the refill admission callback totaled 729 and
710 ms respectively, including warmup. Same-width decoding can have
different costs when replacement prompts arrive during a group.

The higher threshold led both comparisons on this sustained workload.
Standalone llama-server led the shorter 16-request TinyLlama test above.
The two tests differ in run size and timing on the host. The reversal
makes a universal TinyLlama ranking unreliable. At low arrival rates
waiting to gather a group can also add latency.


## Measurement protocol

The original 5,056 timed requests across 299 passes and 139 settings include
the fixed-pool, automatic growth, before/after,
refill and server-order runs. We checked saved client timings and token
counts against each pass summary, joined them to the memory trace, and
verified server placement and exit status. The separate 288-item study
below uses a different harness. The subsequent verification runs
and page-budget controls are excluded from the 5,056 requests.

- **Short prompts.** The client warmed each server with eight concurrent
  requests. Then it submitted 16 requests per setting in the order
  1 → 4 → 8 → 8 → 4 → 1 clients. Each worker issued another request on
  completion until all 16 finished. A distinct card number preceded a
  question about growing herbs on a balcony. Each timed pass produced
  512 output tokens. The same model file was used on each server.
- **Mixed tasks.** At eight clients, run three passes of 32 requests with
  a 48-token cap. Rotate the 16 prompts by five places between passes.
  Half require short answers such as routing, order ID extraction,
  arithmetic, sentiment or a date. Compare them exactly after trimming
  whitespace and ignoring case. The other half ask for open-ended writing,
  code, planning or analysis. Check nonempty responses and termination
  without assigning a quality score. The same eight scored questions are
  repeated six times. This is a consistency check on a small fixture.
- **Timing.** Use temperature zero and seed 29. Exclude startup and
  warmup. Check HTTP success, peak simultaneous client requests,
  reported tokens and completion status. Divide the sum of output tokens
  by the interval from first request start to last response body in each
  pass. Average the pass rates with equal weight. Compute nearest-rank
  p95 across 32 short, 16 padded or 96 mixed requests at each setting. The interval
  includes HTTP, queueing, prompt processing and generation. It does not
  measure streaming time to first token.
- **Templates.** InferFlux received chat messages. For llama-server and
  Ollama we used pre-rendered completions and raw generation respectively.
  The fixed prompts had 55 tokens on Qwen4, 40 on Qwen2.5 and 48 on
  TinyLlama on the llama.cpp providers and their peers. Equal counts are a check on
  prompt length. They do not prove identical token IDs. The timed InferFlux
  build sometimes reported `stop` at the cap where peers reported `length`.
  See the [subsequent replay](#direct-generation-token-counts).
- **Memory.** The monitor requested samples every 50 ms. The typical measured
  interval was 62 ms. It read the
  Windows GPU Adapter Memory counters and summed Linux RSS and anonymous
  RSS over each server and its descendants, including Ollama's runner.
  The baseline is the median dedicated usage before each launch. Loaded
  usage is the median of a one-second interval after model load, before
  the harness warmup. Timed peaks exclude warmup and gaps between runs.
  Dedicated and shared GPU deltas use their respective idle baselines.
  RSS includes mapped files and can double-count shared pages. Anonymous
  RSS is a subset. Do not add RSS, shared GPU memory and VRAM together.
- **Limits.** Adapter counters include other desktop activity. Sampling
  can miss brief spikes. The server runs were sequential on one shared
  WSL2 workstation. Other CPU workloads varied, and server order, caches
  and API differences can change results. The passes share a server
  process and repeated prompts. They are not independent deployments.
  The nearest-rank p95 of 16 responses is the slowest observation.
  Some runs overlapped CPU compilation. ROCm shutdown logs contained
  warnings about two leaked signals even when the server exited with
  code zero. A [standalone HIP probe](ROCM_INSTALLATION_GUIDE_WSL.md#hip-stream-shutdown-warning)
  reproduced this behavior. Long-running resource stability was not established.
  No statistical significance or general model-quality claim follows.
  The [September results](benchmarks.md) used different workloads.
  This earlier comparison excluded LM Studio, vLLM and SGLang. The
  [follow-up](QWEN25_GPU_COMPARISON.md#ollama-and-lm-studio) includes LM Studio on Windows.

## Separate scheduler experiment

We also tested the opt-in [grouping of replacement prompts](CONFIG_REFERENCE.md)
on the R9700 with Qwen4. This local 288-item suite used a 128-token limit
and variable response lengths. It is independent of the publisher's
evaluation and the fixed-length comparison above.

| Clients | Prompt handling | Requests/s | p95 response (s) | Backend calls saved |
| ---: | --- | ---: | ---: | ---: |
| 4 | Individual | 4.798 | 3.078 | 0 |
| 4 | Grouped | 3.997 | 3.573 | 48 |
| 8 | Individual | 4.157 | 7.516 | 0 |
| 8 | Grouped | 4.104 | 7.232 | 105 |

All four runs scored 247/288 with the same items passing. Two answers
changed wording. Grouping required no retries, but fewer prompt calls
did not improve throughput. Leave `batch_refill_prefill` off by default.
There was one run per setting on a shared host. The eight-client runs
overlapped a low-priority CPU build. Each server exited successfully with
a ROCm warning about two leaked signals.

## Builds and files

The isolated test builds used `develop` at `ce37da689`, the local serving
changes and a separate WSL2 patch (`26de76f65`) enabling the ROCr thread
tamer by default. To opt in on a ROCm build, set `INFERFLUX_ROCR_TAME=1`.
The CUDA-only binaries did not include the ROCr interposer. The benchmark
dependency was llama.cpp `60322a5ccada6cb80c3897ea6d7b9172fafb6e7c`.
Standalone llama-server used the same llama.cpp revision. The repository
dependency pin was left unchanged. The isolated builds also used a local
text-only chat adaptation that disables thinking. The exact single-turn
format is in `scripts/benchmark_local_serving.py`. A stock checkout may
lack support for this Qwen4 file. Ollama used its own bundled runner.

| Model file (all Q4_K_M) | Harness format | File SHA-256 |
| --- | --- | --- |
| Merged InfronAI Qwen4-35B-A3B-Cyber | `qwen4-text` | `11da02f3d34a0c2df797e5d153263d9951c24af1fb02a886b33a0ee6f06b4ff2` |
| [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/tree/7dabda4d13d513e3e842b20f0d435c732f172cbe) | `qwen25-text` | `626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d` |
| TinyLlama-1.1B-Chat-v1.0 | `tinyllama-text` | `9fecc3b3cd76bba89d504f29b616eedf7da85b96540e490ca5824d3f7d2776a0` |

## Repeat the workload

Use a fresh output path per run. Set `GGUF` to the absolute file path,
`FORMAT` to the matching format above and `MODEL` to the same local model
alias on all servers. Start one server, warm and measure it, then stop it
before starting the next one. Check the device, layer offload and context
in the logs. The three examples below use different loopback ports.

### InferFlux

Use a single explicit GPU backend and device, such as `llama_cpp_rocm`
and `rocm:0`, or `llama_cpp_cuda` and `cuda:0`. Set the model path, id,
`gpu_layers: -1`, `context_size: 16384`, `max_parallel_sequences: 8`
and `kv_cache_type: f16`. Enable flash attention and disable backend
fallback. Set `server.max_concurrent: 8`, bind to `127.0.0.1:18937`,
set both scheduler batch sizes to 8 and use a 50 ms accumulation
window. Disable session handles. See the [configuration reference](CONFIG_REFERENCE.md).
Supply a local read and generate key through `INFERCTL_API_KEY`.

```sh
INFERFLUX_SCHED_DECODE_REFILL=true INFERFLUX_SCHED_BATCH_REFILL_PREFILL=false \
  inferfluxd --config "$CONFIG"
# From a second terminal
inferctl models --id "$MODEL" --json --port 18937
python3 scripts/benchmark_local_serving.py --engine inferflux --port 18937 \
  --format "$FORMAT" --model "$MODEL" --output inferflux.jsonl
```

### Standalone llama-server

To repeat the 0/0 control on Qwen4, add `--cache-ram 0 --ctx-checkpoints 0` and restart the server.

Set `DEVICE` to `ROCm0` or `CUDA0` as listed by the server.

```sh
llama-server -m "$GGUF" --alias "$MODEL" --device "$DEVICE" \
  -c 16384 -np 8 -ngl 99 -fa on -b 512 -ub 512 --no-ui -lv 4 \
  --host 127.0.0.1 --port 18936
# From a second terminal
python3 scripts/benchmark_local_serving.py --engine llama --port 18936 \
  --format "$FORMAT" --model "$MODEL" --output llama.jsonl
```

### Ollama

Ollama can [import a GGUF](https://docs.ollama.com/import) directly.
A Modelfile with only `FROM` registers the existing quantization in its
model store. No requantization was requested. Use an isolated model
directory and verify the imported model layer digest against the original.
Configure [parallel requests](https://docs.ollama.com/faq) on the server.

```sh
export OLLAMA_HOST=127.0.0.1:18935
OLLAMA_MODELS="$STORE" OLLAMA_NUM_PARALLEL=8 OLLAMA_MAX_LOADED_MODELS=1 \
  OLLAMA_CONTEXT_LENGTH=2048 OLLAMA_FLASH_ATTENTION=true \
  OLLAMA_KV_CACHE_TYPE=f16 OLLAMA_NO_CLOUD=1 ollama serve
# From a second terminal
export OLLAMA_HOST=127.0.0.1:18935
printf 'FROM %s\n' "$GGUF" > Modelfile.local
ollama create "$MODEL" -f Modelfile.local
ollama show "$MODEL"
python3 scripts/benchmark_local_serving.py --engine ollama --port 18935 \
  --format "$FORMAT" --model "$MODEL" --output ollama.jsonl
ollama ps
```

On the tested WSL2 ROCm system the Linux Ollama process used the host
HSA runtime via `LD_PRELOAD=/opt/rocm/lib/libhsa-runtime64.so.1`.
The CUDA run used a separate Linux installation with CUDA 13 libraries.
Check actual placement on each host before comparing results.

### Record the memory time series on WSL

Use the GPU Adapter Memory instance corresponding to the tested device.
Counter IDs can change across reboots. In Windows PowerShell, list
instances with the following command and verify the selected adapter
against the driver and its change in usage on load.

```powershell
[Diagnostics.PerformanceCounterCategory]::new('GPU Adapter Memory').GetInstanceNames()
```

Prefix the foreground server command above with the recorder. This example
uses llama-server. Allow the server to finish loading before using the
client. Use an unused directory per server.

```sh
python3 scripts/serving_memory.py --directory trial record --adapter "$INSTANCE" \
  llama-server -m "$GGUF" --alias "$MODEL" --device "$DEVICE" \
  -c 16384 -np 8 -ngl 99 -fa on -b 512 -ub 512 --no-ui -lv 4 \
  --host 127.0.0.1 --port 18936
```

From a second terminal in the same WSL instance, run the clients in order.
The report checks request timings and token budgets, then prints rates, pooled p95 and memory peaks by concurrency. Memory values are in bytes.
Divide by 1,048,576 for MiB. Stop the foreground process after the last test.

```sh
python3 scripts/benchmark_local_serving.py --engine llama --port 18936 \
  --format "$FORMAT" --model "$MODEL" --output trial/data.jsonl
python3 scripts/benchmark_local_serving.py --engine llama --port 18936 \
  --format "$FORMAT" --model "$MODEL" --workload mixed --clients 8 \
  --requests 32 --tokens 48 --repeats 3 --output trial/mixed.jsonl
python3 scripts/serving_memory.py --directory trial report trial/data.jsonl
python3 scripts/serving_memory.py --directory trial report trial/mixed.jsonl
```

For the separate refill experiment, restart InferFlux for each arm with
`INFERFLUX_SCHED_DECODE_REFILL=false` or `true` and run only the mixed
client after loading. Keep grouping and interleaving off. Compare the
deltas in `inferflux_scheduler_decode_step_loops_total` for
`unified_phased` and `inferflux_scheduler_decode_assembly_selected_total`
for `local_refill` across the client run, including its warmup.

For the padded inputs, repeat the command below for each server with
its engine, port and model. The client checks the response token counts.
Use a fresh server for the pair of lengths on the llama.cpp providers
in InferFlux and set `runtime.paged_kv.cpu_pages: 1024`. The short and
mixed runs used 256 pages. Native CUDA used 1,024 pages for the full
sweep. Its separate MMA-off short test used 256.

```sh
for input in 256 1024; do
  python3 scripts/benchmark_local_serving.py --engine llama --port 18936 \
    --format "$FORMAT" --model "$MODEL" --clients 8 --requests 8 \
    --input-tokens "$input" --tokens 32 --repeats 2 --output "trial/p$input.jsonl"
  python3 scripts/serving_memory.py --directory trial report "trial/p$input.jsonl"
done
```

For the native tests, select `inferflux_cuda`, set
`runtime.backend_exposure.prefer_inferflux: true` and
`runtime.cuda.kv_cache_dtype: fp16`. Omit the llama.cpp-specific model
overrides for device, layer offload and KV type. Keep fallback disabled.
Add `--short-tokens 63` to the padded client commands for native
TinyLlama only. Verify the logged GPU, effective KV geometry and backend.

```sh
INFERFLUX_CUDA_KV_MAX_BATCH=8 INFERFLUX_CUDA_KV_MAX_SEQ=2048 \
INFERFLUX_CUDA_STRICT=1 INFERFLUX_CUDA_DISABLE_PARITY_DELEGATE=1 \
INFERFLUX_SCHED_DECODE_REFILL=true INFERFLUX_SCHED_BATCH_REFILL_PREFILL=false \
  inferfluxd --config "$CONFIG"
```

To repeat the automatic growth test, restart InferFlux with the
[bounded settings](CONFIG_REFERENCE.md#kv-cache). From a separate
terminal with an admin-scoped `INFERCTL_API_KEY`, run
`inferctl admin cache --status --port 18937` before the first request
and after each length. Keep the benchmark client on a generate-scoped
key. Compare `total_blocks`, `used_blocks` and `max_blocks`. Do not add
the logical page capacity to process RSS.

### Repeat verification at four and eight clients

Use a fresh server with the memory recorder for each model and provider.
Keep the same eight slots, 50 ms accumulation window, decode refill
enabled and replacement-prompt grouping disabled. Start with 32 host
pages and a ceiling of 1,024. Run the short prompt first, then the two
padded lengths on the same server. Use a fresh directory in `TRIAL` for
each server. Set `BACKEND` to the selected provider name.

```bash
for size in 0 256 1024; do
  requests=16
  extra=()
  if [[ "$size" != 0 ]]; then
    requests=8
    extra=(--input-tokens "$size")
    if [[ "$BACKEND" == inferflux_cuda && "$FORMAT" == tinyllama-text ]]; then
      extra+=(--short-tokens 63)
    fi
  fi
  python3 scripts/benchmark_local_serving.py --engine inferflux --port 18937 \
    --model "$MODEL" --format "$FORMAT" --clients 4 8 --tokens 32 \
    --requests "$requests" --repeats 2 --require-length "${extra[@]}" \
    --output "$TRIAL/p$size.jsonl" || exit 1
  python3 scripts/serving_memory.py --directory "$TRIAL" report \
    "$TRIAL/p$size.jsonl" --expected-passes 4 --require-length || exit 1
done
```

The client checks the warmup and every timed response. The report
rechecks the saved timed responses, rejects duplicate rounds or mixed
settings, and verifies the requested pass count. Omit `--require-length`
for workloads that can end early. Inspect the printed warmup separately.
