#!/usr/bin/env python3
"""Measure warmed, continuous localhost serving using server-reported token counts."""

import argparse
import concurrent.futures
import http.client
import json
import math
import os
import statistics
import threading
import time
from pathlib import Path


MIXED_CASES = [
    ("route", "Route 'my invoice is wrong' to billing or delivery. Reply with the label only.", "billing"),
    ("support", "Write a detailed customer support email explaining how to reschedule a delivery.", None),
    ("extract", "Extract only the order ID from 'Order ABC-421 shipped on Monday'.", "ABC-421"),
    ("planning", "Give a project plan for moving a library to a new building. Explain five milestones.", None),
    ("multiply", "A tray holds 7 mugs. How many mugs in 6 full trays? Reply with digits only.", "42"),
    ("code", "Write a Python function to compute a moving average and explain two edge cases.", None),
    ("sentiment", "Classify 'The service was wonderful' as positive or negative. One word only.", "positive"),
    ("teaching", "Explain the water cycle to a ten-year-old using a story about a single raindrop.", None),
    ("date", "Return just the ISO calendar date for April 9, 2025, in YYYY-MM-DD format.", "2025-04-09"),
    ("writing", "Draft a newsletter about a new night train. Include a headline and three paragraphs.", None),
    ("lookup", "Read the table red=12, blue=18, green=15. Output just the color with the largest value.", "blue"),
    ("comparison", "Explain five tradeoffs between hiring a van and using a moving company.", None),
    ("status", "The parcel arrived yesterday. Is it pending or delivered? Reply with one label only.", "delivered"),
    ("recipe", "Write detailed instructions for preparing a vegetable soup with six ingredients.", None),
    ("subtotal", "An invoice totals 95 and 32 is paid. Return the remaining balance in digits only.", "63"),
    ("analysis", "Sales were 12, 16, 10 and 20 in four quarters. Discuss changes and give three hypotheses.", None),
]


def make_case(workload, clients, repeat, i):
    tag = f"Card {clients}-{repeat}-{i:03d}. "
    if workload == "mixed":
        # Rotate the same set by an odd offset to vary the initial batch.
        name, prompt, expected = MIXED_CASES[(i + 5 * (repeat - 1)) % len(MIXED_CASES)]
        return name, tag + prompt, expected
    return ("herbs", tag + "Write a detailed guide to growing herbs on a balcony. "
            "Give ten numbered tips with an example for each tip.", None)


def grade(text, expected):
    return None if expected is None else text.strip().casefold() == expected.casefold()


def extend_prompt(prompt, target, base):
    """Add whole sentences tokenized as seven and eight tokens on the test GGUFs."""
    extra = target - base
    eights = extra % 7
    sevens = (extra - 8 * eights) // 7
    if sevens < 0:
        raise ValueError("target cannot be reached with the calibrated padding")
    padding = (" The garden has water and light." * sevens +
               " The plants grow well in the sun." * eights)
    return prompt.replace(". Write", "." + padding + " Write", 1)


def request_body(engine, model, prompt, limit, formatting):
    """Match the single-turn template rendered by the tested InferFlux build."""
    body = dict(model=model, stream=False)
    if formatting != "chat" and engine != "inferflux":
        turn = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        if formatting == "qwen4-text":
            text = ("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
                    f"{turn}<think></think>")
        elif formatting == "qwen25-text":
            text = turn
        elif formatting == "tinyllama-text":
            text = f"<|user|>\n{prompt}<|assistant|>"
        else:
            raise ValueError(f"unknown prompt format: {formatting}")
        if engine == "ollama":
            body.update(prompt=text, raw=True, options=dict(
                num_predict=limit, temperature=0, seed=29, num_ctx=2048, num_batch=512))
            return "/api/generate", body
        route = "/v1/completions"
        body.update(prompt=text)
    else:
        route = "/v1/chat/completions"
        body.update(messages=[dict(role="user", content=prompt)])
    body.update(max_tokens=limit, temperature=0, seed=29)
    return route, body


def unpack(route, result):
    if route == "/api/generate":
        if not result.get("done"):
            raise ValueError("incomplete Ollama response")
        text = result["response"]
        reason = result["done_reason"]
        prompt, generated = result["prompt_eval_count"], result["eval_count"]
    else:
        choice = result["choices"][0]
        text = choice["text"] if route == "/v1/completions" else choice["message"]["content"]
        reason = choice["finish_reason"]
        prompt = result["usage"]["prompt_tokens"]
        generated = result["usage"]["completion_tokens"]
    if not text or not text.strip() or generated <= 0 or reason not in ("stop", "length"):
        raise ValueError(f"invalid or empty completion ({reason}, {generated} tokens)")
    return dict(text=text, finish=reason, input_tokens=prompt, output_tokens=generated)


def check_generation(result, limit, require_length=False):
    tokens = result["output_tokens"]
    if tokens > limit:
        raise ValueError(f"server reported {tokens} tokens for a limit of {limit}")
    if require_length and (tokens != limit or result["finish"] != "length"):
        raise ValueError(f"expected {limit} tokens and finish=length, "
                         f"got {tokens} and finish={result['finish']}")


def summarize(rows):
    start = min(row["start"] for row in rows)
    end = max(row["end"] for row in rows)
    duration = end - start
    events = sorted((r[k], change) for r in rows for k, change in (("start", 1), ("end", -1)))
    current = peak = 0
    for _, change in events:
        current += change
        peak = max(peak, current)
    latency = sorted(r["end"] - r["start"] for r in rows)
    tokens = sum(r["output_tokens"] for r in rows)
    return dict(requests=len(rows), peak=peak, elapsed_s=duration,
                input_tokens=sum(r["input_tokens"] for r in rows), output_tokens=tokens,
                output_tok_s=tokens / duration, requests_s=len(rows) / duration,
                p50_s=statistics.median(latency), p95_s=latency[math.ceil(.95 * len(rows)) - 1],
                length_stops=sum(r["finish"] == "length" for r in rows))


def compare_repeats(runs):
    """Average per-run rates, excluding gaps between runs from timing."""
    groups = {}
    for run in runs:
        groups.setdefault(run["stats"]["clients"], []).append(run)
    report = {}
    for clients, group in groups.items():
        rates = [run["stats"]["output_tok_s"] for run in group]
        rows = [row for run in group for row in run["rows"]]
        latency = sorted(row["end"] - row["start"] for row in rows)
        graded = [row["correct"] for row in rows if row.get("correct") is not None]
        report[clients] = dict(rates=rates, mean_output_tok_s=statistics.mean(rates),
                               mean_requests_s=statistics.mean(run["stats"]["requests_s"]
                                                               for run in group),
                               correct=sum(graded), graded=len(graded),
                               pooled_p95_s=latency[math.ceil(.95 * len(latency)) - 1])
    return report


def measure(args, clients, repeat, count, warmup=False):
    barrier = threading.Barrier(clients, timeout=30)
    headers = {"Content-Type": "application/json"}
    if args.engine == "inferflux":
        headers["Authorization"] = "Bearer " + os.environ["INFERCTL_API_KEY"]

    def ask(i):
        # Keep prompts distinct across concurrency levels and repetitions.
        tag = f"{clients}-{repeat}-{i:03d}"
        task, prompt, expected = make_case(args.workload, clients, repeat, i)
        if args.input_tokens:
            prompt = extend_prompt(prompt, args.input_tokens, args.short_tokens)
        limit = 8 if warmup else args.tokens
        route, body = request_body(args.engine, args.model, prompt, limit, args.format)
        conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=180)
        try:
            if i < clients:
                barrier.wait()
            start = time.perf_counter()
            conn.request("POST", route, json.dumps(body), headers)
            response = conn.getresponse()
            payload = response.read()
            end = time.perf_counter()
            if response.status != 200:
                raise RuntimeError(f"HTTP {response.status}: {payload[:300]!r}")
            result = unpack(route, json.loads(payload))
            if args.input_tokens and result["input_tokens"] != args.input_tokens:
                raise ValueError(f"wanted {args.input_tokens} input tokens, "
                                 f"server reported {result['input_tokens']}")
            check_generation(result, limit, args.require_length)
            return dict(tag=tag, task=task, correct=grade(result["text"], expected),
                        start=start, end=end, **result)
        finally:
            conn.close()

    with concurrent.futures.ThreadPoolExecutor(max_workers=clients) as pool:
        rows = list(pool.map(ask, range(count)))
    stats = summarize(rows)
    if stats["peak"] != clients:
        raise RuntimeError("client concurrency target not reached")
    return dict(clients=clients, repeat=repeat, **stats), rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=["inferflux", "ollama", "llama"], required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--workload", choices=["herbs", "mixed"], default="herbs")
    parser.add_argument("--format", choices=["qwen4-text", "qwen25-text", "tinyllama-text", "chat"],
                        default="chat")
    parser.add_argument("--clients", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument("--requests", type=int, default=16)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--require-length", action="store_true",
                        help="require every reply, including warmup, to reach its token "
                             "limit and report finish=length (fixed-budget replays only)")
    parser.add_argument("--input-tokens", type=int, choices=[256, 1024],
                        help="pad the herbs prompt and verify the server's input count")
    parser.add_argument("--short-tokens", type=int,
                        help="override the calibrated short prompt count including template")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(*args.clients, args.tokens, args.repeats) < 1 or args.requests < max(args.clients):
        parser.error("positive counts and at least one request per client required")
    if args.workload == "mixed" and args.requests % len(MIXED_CASES):
        parser.error("use a multiple of 16 requests to keep the mixed tasks balanced")
    if args.input_tokens:
        if args.short_tokens is None:
            args.short_tokens = {"qwen25-text": 40, "tinyllama-text": 48,
                                 "qwen4-text": 55}.get(args.format)
        if args.workload != "herbs" or not args.short_tokens or args.short_tokens < 1:
            parser.error("length runs require herbs and a known short prompt count")
    runs = []
    with args.output.open("x") as out:
        warm, _ = measure(args, max(args.clients), 0, max(args.clients), warmup=True)
        print("warmup", warm, flush=True)
        for repeat in range(1, args.repeats + 1):
            order = args.clients if repeat % 2 else reversed(args.clients)
            for clients in order:
                stats, rows = measure(args, clients, repeat, args.requests)
                print(json.dumps(stats), flush=True)
                runs.append(dict(stats=stats, rows=rows))
                out.write(json.dumps(dict(engine=args.engine, model=args.model, format=args.format,
                                          workload=args.workload, tokens=args.tokens,
                                          input_tokens=args.input_tokens,
                                          stats=stats, rows=rows)) + "\n")
                out.flush()
    print(json.dumps(compare_repeats(runs)))


if __name__ == "__main__":
    main()
