#!/usr/bin/env python3
"""Compare two fixed-output serving replays at one concurrency level."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import benchmark_local_serving as bench


def checked_report(runs, repeats, require_no_reuse):
    if repeats < 1 or len(runs) != repeats:
        raise ValueError(f"expected {repeats} timed passes")
    clients = runs[0]["stats"]["clients"]
    requests = len(runs[0]["rows"])
    if clients < 1 or requests < clients or runs[0]["tokens"] < 1:
        raise ValueError("invalid client, request or token counts")
    if runs[0]["workload"] in ("repeated", "edited") and clients != requests:
        raise ValueError("cache probes require one request per client")
    settings = ("model", "engine", "format", "workload", "input_tokens", "tokens")
    inputs = []
    for repeat, run in enumerate(runs, 1):
        rows, stats = run["rows"], run["stats"]
        if any(run[k] != runs[0][k] for k in settings) or run["workload"] == "mixed":
            raise ValueError("use one fixed-output configuration per file")
        if stats["clients"] != clients or stats["repeat"] != repeat or len(rows) != requests:
            raise ValueError("expected one client count and consecutive repeats")
        for i, row in enumerate(rows):
            bench.check_generation(row, run["tokens"], require_length=True)
            if row["tag"] != f"{clients}-{repeat}-{i:03d}":
                raise ValueError("missing or reordered request")
            if run["input_tokens"] and row["input_tokens"] != run["input_tokens"]:
                raise ValueError("prompt token count changed")
            if row["end"] <= row["start"] or not row["prompt_sha256"]:
                raise ValueError("missing prompt fingerprint or invalid request timings")
            bench.check_cached_tokens(row.get("cached_tokens"), row["input_tokens"])
            inputs.append((row["tag"], row["prompt_sha256"], row["input_tokens"]))
        actual = bench.summarize(rows)
        if actual["peak"] != clients or any(stats.get(k) != v for k, v in actual.items()):
            raise ValueError("saved statistics disagree with measured requests")
        bench.check_reuse(actual, require_no_reuse, None)
    return inputs, bench.compare_repeats(runs)[clients]


def compare(first, second, repeats, require_no_reuse=False):
    prompts, a = checked_report(first, repeats, require_no_reuse)
    other, b = checked_report(second, repeats, require_no_reuse)
    if prompts != other or any(first[0][k] != second[0][k] for k in ("workload", "format", "tokens")):
        raise ValueError("unmatched prompts, client count, template or generation budget")
    return dict(clients=first[0]["stats"]["clients"], workload=first[0]["workload"],
                first=a, second=b,
                first_vs_second_pct=100 * (a["mean_output_tok_s"] / b["mean_output_tok_s"] - 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--require-no-reuse", action="store_true")
    args = parser.parse_args()
    try:
        runs = [[json.loads(line) for line in path.read_text().splitlines()]
                for path in (args.first, args.second)]
        print(json.dumps(compare(*runs, args.repeats, args.require_no_reuse), indent=2))
    except (KeyError, TypeError, ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
