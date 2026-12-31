"""WSL benchmark helper for Windows adapter counters and Linux process-tree RSS."""

import csv
import os
import statistics
import subprocess
import threading
import time
from pathlib import Path

POWERSHELL = "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"
# Read the exact instance from the environment, never as PowerShell code.
COUNTERS = r"""
$ErrorActionPreference = 'Stop'
$d = [Diagnostics.PerformanceCounter]::new('GPU Adapter Memory','Dedicated Usage',$env:BENCH_ADAPTER)
$s = [Diagnostics.PerformanceCounter]::new('GPU Adapter Memory','Shared Usage',$env:BENCH_ADAPTER)
while ($true) {
    [Console]::WriteLine("$($d.RawValue),$($s.RawValue)")
    [Console]::Out.Flush()
    Start-Sleep -Milliseconds 50
}
"""


def process_memory(pid):
    """Sum Linux process RSS in bytes. Includes mapped files and shared pages."""
    pending = [pid] if pid else []
    seen = set()
    rss = anon = count = 0
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        proc = Path("/proc") / str(current)
        try:
            status = (proc / "status").read_text()
            count += 1
            for line in status.splitlines():
                if line.startswith("VmRSS:"):
                    rss += int(line.split()[1]) * 1024
                elif line.startswith("RssAnon:"):
                    anon += int(line.split()[1]) * 1024
            for children in (proc / "task").glob("*/children"):
                try:
                    pending.extend(int(n) for n in children.read_text().split())
                except ProcessLookupError:
                    continue
                except FileNotFoundError:
                    continue
        except (FileNotFoundError, ProcessLookupError):
            continue
    return rss, anon, count


def summarize(samples, launched, start, end):
    """Use the same perf_counter clock as benchmark_local_serving."""
    idle = [r for r in samples if r[0] < launched]
    active = [r for r in samples if start <= r[0] <= end]
    if not idle or not active or any(r[5] == 0 for r in active):
        raise ValueError("missing idle, adapter or server samples")
    baseline = statistics.median(r[1] for r in idle)
    shared = statistics.median(r[2] for r in idle)
    peak = max(r[1] for r in active)
    return dict(baseline=baseline, peak=peak, peak_delta=peak - baseline,
                shared_delta=max(r[2] for r in active) - shared,
                rss=max(r[3] for r in active), anon=max(r[4] for r in active),
                samples=len(active))


class MemorySampler:
    """Enter before starting a server, then assign its PID to sampler.pid."""

    def __init__(self, adapter, path):
        self.adapter = adapter
        self.path = Path(path)
        self.pid = None
        self.ready = threading.Event()
        self.error = None

    def _record(self):
        try:
            with self.path.open("x") as out:
                writer = csv.writer(out)
                writer.writerow(["time", "dedicated", "shared", "rss", "anon", "processes"])
                for i, line in enumerate(self.source.stdout):
                    timestamp = time.perf_counter()
                    dedicated, shared = map(int, line.split(","))
                    writer.writerow([timestamp, dedicated, shared, *process_memory(self.pid)])
                    out.flush()
                    if i >= 15:
                        self.ready.set()
        except Exception as error:
            self.error = error
        finally:
            self.ready.set()

    def __enter__(self):
        self.source = subprocess.Popen(
            [POWERSHELL, "-NoProfile", "-NonInteractive", "-Command", COUNTERS],
            env={**os.environ, "BENCH_ADAPTER": self.adapter, "WSLENV": "BENCH_ADAPTER"},
            stdout=subprocess.PIPE, text=True)
        self.worker = threading.Thread(target=self._record, daemon=True)
        self.worker.start()
        if not self.ready.wait(30) or not self.worker.is_alive() or self.error:
            self.__exit__(None, None, None)
            raise RuntimeError("GPU counter failed to start")
        return self

    def __exit__(self, *args):
        self.source.terminate()
        self.source.wait(timeout=10)
        self.worker.join(timeout=10)
        self.source.stdout.close()
        if self.error:
            raise self.error
        if self.worker.is_alive():
            raise RuntimeError("GPU counter failed to stop")


def run_memory(samples, launched, runs):
    """Peak across measured intervals only, excluding warmup and idle gaps."""
    windows = [(min(row["start"] for row in run["rows"]),
                max(row["end"] for row in run["rows"])) for run in runs]
    reports = [summarize(samples, launched, start, end) for start, end in windows]
    result = {key: max(r[key] for r in reports) for key in reports[0]}
    result["samples"] = sum(r["samples"] for r in reports)
    return result


def serving_reports(samples, launched, runs, *, require_length=False, expected_passes=None):
    """Validate each pass before pairing throughput with its memory windows."""
    from benchmark_local_serving import check_generation, compare_repeats, summarize as measure

    if not runs or (expected_passes is not None and len(runs) != expected_passes):
        raise ValueError(f"unexpected number of benchmark passes: {len(runs)}")
    fields = ("engine", "model", "format", "workload", "input_tokens", "tokens")
    rounds = {}
    for run in runs:
        rows, stats = run["rows"], run["stats"]
        if any(run.get(k) != runs[0].get(k) for k in fields):
            raise ValueError("cannot combine passes from different benchmark settings")
        repeats = rounds.setdefault(stats["clients"], set())
        if stats["repeat"] in repeats:
            raise ValueError("duplicate client count and repeat")
        repeats.add(stats["repeat"])
        target = run.get("input_tokens")
        if not rows or any(not 0 < r["output_tokens"] <= run["tokens"] or
                           (target and r["input_tokens"] != target) for r in rows):
            raise ValueError("missing results or invalid token counts")
        if require_length:
            for row in rows:
                check_generation(row, run["tokens"], require_length=True)
        actual = measure(rows)
        if actual["peak"] != stats["clients"] or any(
                stats[k] != v for k, v in actual.items()):
            raise ValueError("pass statistics disagree with request timings")
    if expected_passes is not None:
        expected = set(range(1, expected_passes // len(rounds) + 1))
        if any(repeats != expected for repeats in rounds.values()):
            raise ValueError("incomplete benchmark rounds across client counts")
    reports = []
    for clients, timing in sorted(compare_repeats(runs).items()):
        selected = [r for r in runs if r["stats"]["clients"] == clients]
        reports.append(dict(clients=clients, **timing,
                            requests=sum(len(r["rows"]) for r in selected),
                            length_stops=sum(r["stats"]["length_stops"] for r in selected),
                            output_tokens=sum(r["stats"]["output_tokens"] for r in selected),
                            **run_memory(samples, launched, selected)))
    return reports


def read_samples(path):
    with Path(path).open() as file:
        rows = csv.reader(file)
        next(rows)
        return [(float(t), *map(int, rest)) for t, *rest in rows]


def main():
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True, type=Path)
    modes = parser.add_subparsers(dest="mode", required=True)
    record = modes.add_parser("record", help="Monitor a new foreground server until it exits")
    record.add_argument("--adapter", required=True, help="GPU Adapter Memory counter instance")
    record.add_argument("command", nargs=argparse.REMAINDER)
    report = modes.add_parser("report", help="Summarize a matching benchmark JSONL in bytes")
    report.add_argument("results", type=Path)
    report.add_argument("--require-length", action="store_true",
                        help="recheck every timed reply against its token limit and finish reason")
    report.add_argument("--expected-passes", type=int,
                        help="require this many timed passes (client counts times repeats)")
    args = parser.parse_args()
    timings = args.directory / "times.json"
    trace = args.directory / "memory.csv"
    if args.mode == "report":
        launched = json.loads(timings.read_text())["launched"]
        samples = read_samples(trace)
        runs = [json.loads(line) for line in args.results.read_text().splitlines()]
        for report in serving_reports(samples, launched, runs, require_length=args.require_length,
                                      expected_passes=args.expected_passes):
            print(json.dumps(report))
        print(json.dumps(dict(overall=run_memory(samples, launched, runs))))
        return
    if not args.command:
        parser.error("provide a foreground server command after --adapter INSTANCE")
    args.directory.mkdir(parents=True, exist_ok=True)
    if timings.exists() or trace.exists():
        parser.error("provide an unused directory")
    with MemorySampler(args.adapter, trace) as sampler:
        launched = time.perf_counter()
        with subprocess.Popen(args.command) as server:
            sampler.pid = server.pid
            try:
                timings.write_text(json.dumps(dict(launched=launched, adapter=args.adapter)))
                status = server.wait()
            except KeyboardInterrupt:
                status = 0
            finally:
                if server.poll() is None:
                    server.terminate()
                    try:
                        server.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        server.kill()
    raise SystemExit(status)


if __name__ == "__main__":
    main()
