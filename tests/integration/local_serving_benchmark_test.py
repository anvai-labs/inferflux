"""Contracts for the localhost serving comparison. No model or device required."""

import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import benchmark_local_serving as bench
import serving_memory as memory


class ServingBenchmarkTests(unittest.TestCase):
    def test_cache_workloads_prime_each_client_and_only_edit_the_suffix(self):
        def prompt(work, repeat, i=0):
            _, text, _ = bench.make_case(work, 8, repeat, i)
            return bench.extend_prompt(text, 1024, 40)

        self.assertNotEqual(prompt("herbs", 0), prompt("herbs", 1))
        for work in ("repeated", "edited"):
            self.assertEqual(len({prompt(work, 0, i) for i in range(8)}), 8)
        for repeat, number in enumerate(("ten", "six", "five")):
            self.assertEqual(prompt("repeated", repeat), prompt("repeated", 0))
            self.assertEqual(prompt("edited", repeat),
                             prompt("edited", 0).replace("Give ten", f"Give {number}"))

    def test_reuse_summary_counts_input_tokens_across_passes(self):
        runs = []
        for count, cached in [(10, 0), (90, 80)]:
            rows = [dict(start=1, end=2, input_tokens=count, output_tokens=8,
                         finish="length", cached_tokens=cached)]
            runs.append(dict(rows=rows, stats=dict(clients=1, **bench.summarize(rows))))
        combined = bench.compare_repeats(runs)[1]
        self.assertEqual(combined["cached_tokens"], 80)
        self.assertEqual(combined["cached_requests"], 1)
        self.assertEqual(combined["reuse_fraction"], .8)
        del runs[0]["rows"][0]["cached_tokens"]
        self.assertNotIn("reuse_fraction", bench.compare_repeats(runs)[1])

    def test_reuse_requires_valid_server_counters(self):
        data = dict(choices=[dict(text="ok", finish_reason="stop")],
                    usage=dict(prompt_tokens=20, completion_tokens=1))
        row = bench.unpack("/v1/completions", data)
        self.assertNotIn("cached_tokens", row)
        for bad in (-1, 21, True, "5", .5):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "cached_tokens"):
                data["usage"]["prompt_tokens_details"] = dict(cached_tokens=bad)
                bench.unpack("/v1/completions", data)

    def run_cache_cli(self, counts, *options):
        def replies():
            for cached in counts:
                usage = dict(prompt_tokens=40, completion_tokens=1)
                if cached is not None:
                    usage["prompt_tokens_details"] = dict(cached_tokens=cached)
                yield json.dumps(dict(choices=[dict(text="ok", finish_reason="length")],
                                      usage=usage)).encode()

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.jsonl"
            argv = ["bench", "--engine", "llama", "--format", "qwen25-text", "--port", "1",
                    "--model", "local", "--clients", "1", "--workload", "repeated",
                    "--output", str(path), *options]
            with mock.patch.object(bench.http.client, "HTTPConnection") as conn, \
                    mock.patch.object(sys, "argv", argv), mock.patch.object(sys, "stdout", io.StringIO()):
                response = conn.return_value.getresponse.return_value
                response.status = 200
                response.read.side_effect = replies()
                bench.main()
            return [json.loads(line) for line in path.read_text().splitlines()]

    def test_no_reuse_cli_checks_warmup_and_every_timed_pass(self):
        runs = self.run_cache_cli([0, 0, 0], "--require-no-reuse")
        self.assertEqual(len(runs), 2)
        self.assertEqual(runs[0]["stats"]["reuse_fraction"], 0)
        self.assertEqual(runs[0]["rows"][0]["prompt_sha256"], runs[1]["rows"][0]["prompt_sha256"])
        for counts in ([1, 0, 0], [0, 0, 1], [0, None, 0]):
            with self.subTest(counts=counts), self.assertRaisesRegex(ValueError, "cached_tokens"):
                self.run_cache_cli(counts, "--require-no-reuse")

    def test_minimum_reuse_cli_checks_each_timed_pass_without_counting_warmup(self):
        runs = self.run_cache_cli([0, 32, 39], "--min-reuse-fraction", "0.8")
        self.assertEqual(runs[0]["stats"]["cached_tokens"], 32)
        with self.assertRaisesRegex(ValueError, "reuse"):
            self.run_cache_cli([0, 39, 31], "--min-reuse-fraction", "0.8")

    def test_cache_probe_rejects_unprimed_rows_and_duplicate_suffixes(self):
        for options in (["--clients", "1", "2"], ["--requests", "2"],
                        ["--workload", "edited", "--repeats", "9"],
                        ["--min-reuse-fraction", "nan"]):
            with self.subTest(options=options), mock.patch.object(sys, "stderr", io.StringIO()), \
                    self.assertRaises(SystemExit):
                self.run_cache_cli([], *options)

    def test_cache_gate_rechecks_saved_pairs(self):
        import cache_serving_gate

        def samples():
            return self.run_cache_cli([0, 0, 0], "--tokens", "1")

        left, right = samples(), samples()
        report = cache_serving_gate.compare(left, right, 2, require_no_reuse=True)
        self.assertEqual(report["clients"], 1)
        self.assertEqual(report["first"]["reuse_fraction"], 0)
        cached = self.run_cache_cli([0, 10, 20], "--tokens", "1")
        self.assertAlmostEqual(cache_serving_gate.compare(left, cached, 2)["second"]["reuse_fraction"], .375)
        with self.assertRaisesRegex(ValueError, "zero cached_tokens"):
            cache_serving_gate.compare(left, cached, 2, require_no_reuse=True)
        for broken in (right[:1], [right[0], right[0]]):
            with self.assertRaises(ValueError):
                cache_serving_gate.compare(left, broken, 2)
        for key, bad in [("cached_tokens", 1), ("prompt_sha256", "different"),
                         ("input_tokens", 41), ("finish", "stop")]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                right = samples()
                right[1]["rows"][0][key] = bad
                cache_serving_gate.compare(left, right, 2, require_no_reuse=True)

    def test_saved_full_budget_report_rechecks_finish_and_usage(self):
        samples = [(t, 12, 0, 8, 4, 1) for t in (0, 2)]
        for count, reason in [(8, "stop"), (7, "length"), (8, "length")]:
            rows = [dict(start=1, end=3, input_tokens=256, output_tokens=count,
                         finish=reason)]
            run = dict(tokens=8, rows=rows,
                       stats=dict(clients=1, repeat=1, **bench.summarize(rows)))
            report, = memory.serving_reports(samples, 0.5, [run])
            self.assertEqual(report["length_stops"], int(reason == "length"))
            if count == 8 and reason == "length":
                memory.serving_reports(samples, 0.5, [run], require_length=True)
            else:
                with self.assertRaisesRegex(ValueError, "length"):
                    memory.serving_reports(samples, 0.5, [run], require_length=True)

    def test_saved_report_rejects_duplicate_mismatched_and_incomplete_passes(self):
        samples = [(t, 12, 0, 8, 4, 1) for t in (0, 2, 5)]

        def trial(clients, repeat, model="a"):
            rows = [dict(start=1, end=3, input_tokens=256, output_tokens=8,
                         finish="length") for _ in range(clients)]
            return dict(model=model, tokens=8, rows=rows,
                        stats=dict(clients=clients, repeat=repeat, **bench.summarize(rows)))

        with self.assertRaisesRegex(ValueError, "number of benchmark passes"):
            memory.serving_reports(samples, 0.5, [trial(1, 1)], expected_passes=2)
        for bad in ([trial(1, 1), trial(1, 1)], [trial(1, 1), trial(1, 2, "b")],
                    [trial(1, 1), trial(2, 1), trial(2, 2)]):
            with self.assertRaises(ValueError):
                memory.serving_reports(samples, 0.5, bad, expected_passes=len(bad))

    def test_full_budget_replay_checks_usage_and_finish_without_rejecting_normal_stops(self):
        exact = dict(output_tokens=8, finish="length")
        early = dict(output_tokens=5, finish="stop")
        bench.check_generation(exact, 8, require_length=True)
        bench.check_generation(early, 8)
        with self.assertRaisesRegex(ValueError, "9.*8"):
            bench.check_generation(dict(exact, output_tokens=9), 8)
        for wrong in (early, dict(exact, finish="stop"), dict(exact, output_tokens=7)):
            with self.subTest(wrong=wrong), self.assertRaisesRegex(ValueError, "length"):
                bench.check_generation(wrong, 8, require_length=True)

    def test_report_pairs_recomputed_rates_with_memory_for_the_same_clients(self):
        samples = [(i, v, 0, 16, 8, 1)
                   for i, v in enumerate([4, 10, 11, 90, 8, 12, 14, 15])]
        runs = []
        for n, start, end, repeat in [(1, 1, 2, 1), (2, 3, 4, 1), (1, 5, 7, 2)]:
            rows = [dict(start=start, end=end, input_tokens=256, output_tokens=8,
                         finish="length") for _ in range(n)]
            runs.append(dict(tokens=8, input_tokens=256, rows=rows,
                             stats=dict(clients=n, repeat=repeat, **bench.summarize(rows))))
        single, pair = memory.serving_reports(samples, 0.5, runs)
        self.assertEqual(single["rates"], [8, 4])
        self.assertEqual(single["mean_output_tok_s"], 6)
        self.assertEqual(single["pooled_p95_s"], 2)
        self.assertEqual(single["peak_delta"], 11)
        self.assertEqual(pair["peak_delta"], 86)
        self.assertEqual(pair["output_tokens"], 16)
        runs[0]["rows"][0]["output_tokens"] = 9
        with self.assertRaisesRegex(ValueError, "token"):
            memory.serving_reports(samples, 0.5, runs)
        runs[0]["rows"][0]["output_tokens"] = 7
        with self.assertRaisesRegex(ValueError, "statistics"):
            memory.serving_reports(samples, 0.5, runs)

    def test_prompt_lengths_preserve_tag_and_question(self):
        _, original, _ = bench.make_case("herbs", 8, 1, 0)
        for base in (40, 48, 55, 63):
            for target in (256, 1024):
                prompt = bench.extend_prompt(original, target, base)
                self.assertTrue(prompt.startswith("Card 8-1-000. "))
                self.assertTrue(prompt.endswith(original.split(". ", 1)[1]))
                extra = (prompt.count("The garden has water and light.") * 7 +
                         prompt.count("The plants grow well in the sun.") * 8)
                self.assertEqual(base + extra, target)
        with self.assertRaises(ValueError):
            bench.extend_prompt(original, 32, 40)

    def test_server_process_memory_is_in_bytes(self):
        if not Path("/proc/self/status").exists():
            self.skipTest("Linux process counters required")
        rss, anon, count = memory.process_memory(os.getpid())
        self.assertGreaterEqual(count, 1)
        self.assertGreater(rss, 1024 * 1024)
        self.assertLessEqual(anon, rss)

    def test_memory_excludes_gaps_and_requires_samples_in_each_run(self):
        samples = [(t, value, 0, 0, 0, 1)
                   for t, value in enumerate([10, 13, 99, 19])]
        runs = [dict(rows=[dict(start=t, end=t + 0.5)]) for t in [1, 3]]
        self.assertEqual(memory.run_memory(samples, 0.5, runs)["peak_delta"], 9)
        with self.assertRaises(ValueError):
            memory.run_memory(samples[:-1], 0.5, runs)

    def test_memory_subtracts_idle_adapter_only_and_keeps_host_rss_separate(self):
        # time, dedicated, shared, process tree RSS, anonymous RSS, process count
        samples = [(0, 10, 2, 0, 0, 0), (1, 12, 2, 0, 0, 0),
                   (2, 52, 32, 64, 42, 1), (3, 45, 5, 32, 21, 2),
                   (4, 41, 6, 34, 18, 2), (5, 75, 22, 99, 54, 2)]
        report = memory.summarize(samples, 1.5, 3, 4)
        self.assertEqual(report["baseline"], 11)
        self.assertEqual(report["peak_delta"], 34)
        self.assertEqual(report["shared_delta"], 4)
        self.assertEqual(report["rss"], 34)
        self.assertEqual(report["anon"], 21)
        self.assertEqual(report["samples"], 2)
        with self.assertRaises(ValueError):
            memory.summarize(samples, 1.5, 3.1, 3.9)

    def test_mixed_prompts_cover_all_tasks_and_rotate_the_order(self):
        def cases(repeat):
            return [bench.make_case("mixed", 8, repeat, i) for i in range(16)]
        first, second = cases(1), cases(2)
        self.assertEqual(len({case[0] for case in first}), 16)
        self.assertEqual(sorted(x[0] for x in first), sorted(x[0] for x in second))
        self.assertNotEqual(first[0][0], second[0][0])
        self.assertEqual(sum(answer is not None for _, _, answer in first), 8)
        self.assertTrue(all(prompt.startswith(f"Card 8-1-{i:03d}. ")
                            for i, (_, prompt, _) in enumerate(first)))

    def test_short_task_grading_ignores_case_and_space_only(self):
        self.assertTrue(bench.grade("  PAID\n", "paid"))
        self.assertFalse(bench.grade("paid in full", "paid"))
        self.assertIsNone(bench.grade("an open response", None))

    def test_overlap_uses_wall_time_and_counts_client_peak(self):
        rows = [dict(start=a, end=b, output_tokens=8, input_tokens=10, finish="length")
                for a, b in [(2, 4), (2, 5), (4, 6)]]
        stats = bench.summarize(rows)
        self.assertEqual(stats["peak"], 2)
        self.assertEqual(stats["elapsed_s"], 4)
        self.assertEqual(stats["output_tok_s"], 6)
        self.assertEqual(stats["requests_s"], 0.75)
        self.assertEqual(stats["p95_s"], 3)
        self.assertEqual(stats["length_stops"], 3)

    def test_qwen4_prompt_is_wrapped_once(self):
        def request(engine):
            return bench.request_body(engine, "local", "Hello", 32, "qwen4-text")
        _, ollama = request("ollama")
        _, llama = request("llama")
        route, inferflux = request("inferflux")
        self.assertTrue(ollama["raw"])
        self.assertEqual(ollama["options"]["num_batch"], 512)
        self.assertEqual(ollama["prompt"], llama["prompt"])
        self.assertEqual(ollama["options"]["num_predict"], llama["max_tokens"])
        self.assertEqual(route, "/v1/chat/completions")
        self.assertEqual(inferflux["messages"], [{"role": "user", "content": "Hello"}])

    def test_report_averages_rates_and_pools_latencies_across_repeats(self):
        runs = []
        for start, elapsed in [(1, 1), (100, 4)]:
            rows = [dict(start=start, end=start + elapsed, output_tokens=8, correct=start == 1,
                         input_tokens=10, finish="length")]
            runs.append(dict(rows=rows, stats=dict(clients=1, **bench.summarize(rows))))
        report = bench.compare_repeats(runs)
        self.assertEqual(report[1]["mean_output_tok_s"], 5)
        self.assertEqual(report[1]["pooled_p95_s"], 4)
        self.assertEqual(report[1]["rates"], [8, 2])
        self.assertEqual(report[1]["mean_requests_s"], 0.625)
        self.assertEqual((report[1]["correct"], report[1]["graded"]), (1, 2))

    def test_tinyllama_raw_matches_single_turn_rendering(self):
        for engine in ("ollama", "llama"):
            _, body = bench.request_body(engine, "local", "Hello", 32, "tinyllama-text")
            self.assertEqual(body["prompt"], "<|user|>\nHello<|assistant|>")

    def test_qwen25_raw_matches_single_turn_rendering(self):
        for engine in ("ollama", "llama"):
            _, body = bench.request_body(engine, "local", "Hello", 32, "qwen25-text")
            self.assertEqual(body["prompt"],
                             "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n")

    def test_reported_token_counts_are_required(self):
        data = dict(choices=[dict(text="a b c", finish_reason="stop")])
        with self.assertRaises(KeyError):
            bench.unpack("/v1/completions", data)
        data["usage"] = dict(prompt_tokens=12, completion_tokens=5)
        self.assertEqual(bench.unpack("/v1/completions", data)["output_tokens"], 5)

    def test_rejects_incomplete_and_empty_ollama_generations(self):
        result = dict(done=False, response="text", prompt_eval_count=12,
                      eval_count=3, done_reason="length")
        with self.assertRaises(ValueError):
            bench.unpack("/api/generate", result)
        result.update(done=True)
        self.assertEqual(bench.unpack("/api/generate", result)["output_tokens"], 3)
        result.update(response=" ")
        with self.assertRaises(ValueError):
            bench.unpack("/api/generate", result)


if __name__ == "__main__":
    unittest.main()
