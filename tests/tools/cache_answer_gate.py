#!/usr/bin/env python3
"""Check answer ownership and exact prompt reuse on a fresh eight-slot local server."""

import argparse
import http.client
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple


class Reply(NamedTuple):
    order: str
    total: int
    cached: int
    start: float
    end: float


def post(port, key, body):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=150)
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(body),
                     {"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError(f"HTTP {response.status}")
        return json.loads(response.read())
    finally:
        conn.close()


def check(data, expected, previous):
    try:
        answer = data["choices"][0]["message"]["content"]
        total = data["usage"]["prompt_tokens"]
        cached = data["usage"]["prompt_tokens_details"]["cached_tokens"]
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError(f"order {expected} missing answer or token counters") from error
    if not isinstance(answer, str) or answer.strip() != expected:
        raise ValueError(f"answer mismatch for order {expected}")
    if type(total) is not int or total < 2 or (previous is not None and total != previous):
        raise ValueError(f"invalid or changed prompt_tokens for order {expected}")
    required = 0 if previous is None else total - 1
    if type(cached) is not int or cached != required:
        raise ValueError(f"order {expected} requires {required} cached_tokens")
    return total, cached


def run(port, model, key):
    totals = {}
    waves = []
    orders = (range(8), reversed(range(8)), (3, 4, 1, 5, 2, 6, 0, 7))

    def ask(i):
        expected = str(1371 + i * 731)
        prompt = (f"Order number: {expected}. "
                  + "These notes are about growing herbs on a balcony. " * 28
                  + "What is the order number at the beginning? Output only its four digits.")
        body = dict(model=model, messages=[dict(role="user", content=prompt)],
                    max_tokens=10, temperature=0, seed=29)
        barrier.wait()
        start = time.monotonic()
        response = post(port, key, body)
        end = time.monotonic()
        total, cached = check(response, expected, totals.get(expected))
        return Reply(expected, total, cached, start, end)

    with ThreadPoolExecutor(max_workers=8) as pool:
        for order in orders:
            barrier = threading.Barrier(8, timeout=10)
            rows = list(pool.map(ask, order))
            if max(row.start for row in rows) >= min(row.end for row in rows):
                raise ValueError("eight concurrent requests did not overlap")
            totals = {row.order: row.total for row in rows}
            waves.append(dict(exact=len(rows), prompt_tokens=sum(totals.values()),
                              cached_tokens=sum(row.cached for row in rows)))
    return waves


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    key = os.environ.get("INFERCTL_API_KEY")
    if not key or not key.isascii() or not key.isprintable():
        parser.error("set INFERCTL_API_KEY to a valid key")
    if not 1 <= args.port <= 65535:
        parser.error("invalid port")
    try:
        waves = run(args.port, args.model, key)
    except (ValueError, OSError, http.client.HTTPException, threading.BrokenBarrierError) as error:
        parser.error(str(error))
    print(json.dumps(dict(model=args.model, waves=waves), indent=2))


if __name__ == "__main__":
    main()
