# Testing prompt reuse across local servers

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
