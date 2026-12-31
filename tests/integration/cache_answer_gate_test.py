"""Offline checks for concurrent answer ownership and cache accounting."""

import io
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import cache_answer_gate as gate


class CacheAnswerGateTests(unittest.TestCase):
    def test_three_waves_pair_each_answer_with_its_request(self):
        # No simulated response returns until all eight clients have arrived.
        arrived = threading.Barrier(8, timeout=5)
        seen = []
        prompts = {}

        def reply(port, key, body):
            self.assertEqual((port, key, body["model"]), (8080, "local", "example"))
            self.assertEqual((body["temperature"], body["seed"], body["max_tokens"]), (0, 29, 10))
            prompt = body["messages"][0]["content"]
            number = prompt.split(".")[0].split()[-1]
            self.assertEqual(prompt.count("growing herbs"), 28)
            self.assertEqual(prompts.setdefault(number, prompt), prompt)
            seen.append(number)
            arrived.wait()
            return self.response(number, 0 if len(seen) == 8 else 319)

        with mock.patch.object(gate, "post", reply):
            waves = gate.run(port=8080, key="local", model="example")
        self.assertEqual([wave["exact"] for wave in waves], [8, 8, 8])
        self.assertEqual([wave["cached_tokens"] for wave in waves], [0, 2552, 2552])
        expected = [str(1371 + i * 731) for i in range(8)]
        for start in (0, 8, 16):
            self.assertCountEqual(seen[start:start + 8], expected)

    @staticmethod
    def response(number="1371", cached=0, total=320):
        return {"choices": [{"message": {"content": number}}],
                "usage": {"prompt_tokens": total, "prompt_tokens_details": {"cached_tokens": cached}}}

    def test_swapped_answer_is_rejected_even_with_matching_counters(self):
        with self.assertRaisesRegex(ValueError, "1371"):
            gate.check(self.response("2102", 319), "1371", 320)

    def test_counters_must_be_present_and_match_each_request(self):
        missing = self.response()
        del missing["usage"]["prompt_tokens_details"]
        for data, previous in [(missing, None), (self.response(cached=False), None),
                               (self.response(cached=1), None), (self.response(cached=318), 320),
                               (self.response(cached=320), 320), (self.response(total=1), None),
                               (self.response(cached=318, total=319), 320)]:
            with self.subTest(data=data), self.assertRaises(ValueError):
                gate.check(data, "1371", previous)

    def test_missing_key_fails_before_dispatch(self):
        with mock.patch.dict(gate.os.environ, {"INFERCTL_API_KEY": ""}), \
                mock.patch.object(sys, "argv", ["gate", "--model", "example"]), \
                mock.patch.object(sys, "stderr", io.StringIO()), \
                mock.patch.object(gate, "post") as post:
            with self.assertRaises(SystemExit) as failure:
                gate.main()
            self.assertNotEqual(failure.exception.code, 0)
            post.assert_not_called()

    def test_http_errors_fail_without_disclosing_headers_or_response(self):
        with mock.patch.object(gate.http.client, "HTTPConnection") as conn:
            response = conn.return_value.getresponse.return_value
            response.status = 503
            response.read.return_value = b"private"
            with self.assertRaisesRegex(ValueError, "HTTP 503") as failure:
                gate.post(8080, "private", {})
            self.assertNotIn("private", str(failure.exception))
            conn.assert_called_once_with("127.0.0.1", 8080, timeout=150)
            conn.return_value.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
