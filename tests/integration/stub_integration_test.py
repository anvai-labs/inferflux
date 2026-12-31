#!/usr/bin/env python3
import json
import hashlib
import tempfile
from pathlib import Path
import os
import signal
import subprocess
import sys
import time
import unittest
import http.client
import socket
import threading
from collections import deque
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer

sys.path.insert(0, os.path.dirname(__file__))
from process_helper import start_server_process, stop_server_process

SERVER_HOST = "127.0.0.1"
SERVER_PORT = int(os.environ.get("INFERFLUX_TEST_PORT_BASE", "18081"))
SERVER_FAIL_PORT = SERVER_PORT + 1
SERVER_STRICT_PORT = SERVER_PORT + 2
SERVER_BIN = os.environ.get("INFERFLUX_SERVER_BIN", "./build/inferfluxd")
INFERCTL_BIN = os.environ.get("INFERCTL_BIN", "./build/inferctl")


class InferctlGenerationTests(unittest.TestCase):
    """Exercise both overload responses without requiring a real GPU slot."""

    def setUp(self):
        self.requests = []
        requests = self.requests

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                request = json.loads(
                    self.rfile.read(int(self.headers["Content-Length"]))
                )
                requests.append(request)
                prompt = request["messages"][-1]["content"]
                stream = request["stream"] and prompt != "reject"
                error = prompt in ("overload", "reject")
                if error:
                    payload = {
                        "error": {
                            "code": "sequence_overloaded",
                            "message": "sequence_overloaded",
                            "type": "inferflux_error",
                        }
                    }
                else:
                    key = "delta" if stream else "message"
                    payload = {"choices": [{key: {"content": "reply"}}]}
                body = json.dumps(payload)
                if stream:
                    body = f"data: {body}\n\n"
                    if prompt != "truncated":
                        body += "data: [DONE]\n\n"
                self.send_response(503 if error and not stream else 200)
                self.send_header(
                    "Content-Type",
                    "text/event-stream" if stream else "application/json",
                )
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body.encode())

        server = HTTPServer((SERVER_HOST, 0), Handler)
        self.addCleanup(server.server_close)
        self.port = server.server_port
        thread = threading.Thread(
            target=server.serve_forever, args=(0.01,), daemon=True
        )
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)

    def run_cli(self, command, prompt, stream, interactive=False):
        args = [INFERCTL_BIN, command, "--host", SERVER_HOST, "--port", str(self.port)]
        args.extend(["--api-key", "dev-key-123"])
        if stream:
            args.append("--stream")
        if interactive:
            args.append("--interactive")
        elif command == "chat":
            args.extend(["--message", f"user:{prompt}"])
        else:
            args.extend(["--prompt", prompt])
        return subprocess.run(
            args,
            input=prompt if interactive else None,
            capture_output=True,
            text=True,
            timeout=5,
        )

    def test_generation_exit_status_and_output(self):
        for command in ("chat", "completion"):
            for stream in (True, False):
                with self.subTest(command=command, stream=stream):
                    good = self.run_cli(command, "hello", stream)
                    self.assertEqual(good.returncode, 0, good.stderr)
                    if stream:
                        self.assertEqual(good.stdout.strip(), "reply")
                    else:
                        self.assertEqual(
                            json.loads(good.stdout)["choices"][0]["message"]["content"],
                            "reply",
                        )
                    bad = self.run_cli(command, "overload", stream)
                    self.assertEqual(bad.returncode, 1)
                    if stream:
                        self.assertIn("sequence_overloaded", bad.stderr)
                        self.assertFalse(bad.stdout.strip())
                    else:
                        self.assertEqual(
                            json.loads(bad.stdout)["error"]["code"],
                            "sequence_overloaded",
                        )

    def test_stream_rejection_and_early_disconnect(self):
        for prompt, detail in (
            ("reject", "sequence_overloaded"),
            ("truncated", "[DONE]"),
        ):
            with self.subTest(prompt=prompt):
                result = self.run_cli("chat", prompt, stream=True)
                self.assertEqual(result.returncode, 1)
                self.assertIn(detail, result.stderr)

    def test_interactive_success(self):
        for stream in (True, False):
            with self.subTest(stream=stream):
                result = self.run_cli(
                    "chat", "hello\n/exit\n", stream, interactive=True
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.count("reply"), 1)

    def test_interactive_history_skips_failed_turns(self):
        for stream in (True, False):
            with self.subTest(stream=stream):
                result = self.run_cli(
                    "chat", "first\noverload\nnext\n/exit\n", stream, interactive=True
                )
                self.assertEqual(
                    self.requests[-1]["messages"],
                    [
                        {"role": "user", "content": "first"},
                        {"role": "assistant", "content": "reply"},
                        {"role": "user", "content": "next"},
                    ],
                )
                self.assertEqual(result.stdout.count("reply"), 2)
                self.assertIn("sequence_overloaded", result.stderr)
                self.assertEqual(result.returncode, 1)


class StubIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        env = os.environ.copy()
        env["INFERFLUX_HOST_OVERRIDE"] = SERVER_HOST
        env["INFERFLUX_PORT_OVERRIDE"] = str(SERVER_PORT)
        env["INFERFLUX_MODEL_PATH"] = ""
        cls.state_dir = tempfile.TemporaryDirectory(prefix="inferflux-stub-audit-")
        cls.addClassCleanup(cls.state_dir.cleanup)
        cls.audit_path = Path(cls.state_dir.name) / "audit.jsonl"
        env["INFERFLUX_AUDIT_LOG"] = str(cls.audit_path)
        env["INFERFLUX_POLICY_STORE"] = str(Path(cls.state_dir.name) / "policy.enc")
        env["INFERFLUX_POLICY_PASSPHRASE"] = "disposable-test-passphrase"
        # We assume the binary is in the build directory and we are in the project root.
        cls.server_proc = start_server_process(
            [SERVER_BIN, "--config", "config/server.yaml"], env=env
        )
        deadline = time.time() + 20.0
        ready = False
        while time.time() < deadline:
            if cls.server_proc.poll() is not None:
                break
            try:
                conn = http.client.HTTPConnection(SERVER_HOST, SERVER_PORT, timeout=1)
                conn.request("GET", "/livez", headers={"Authorization": "Bearer dev-key-123"})
                resp = conn.getresponse()
                resp.read()
                conn.close()
                if resp.status in (200, 401):
                    ready = True
                    break
            except Exception:
                time.sleep(0.1)
        if not ready:
            try:
                out, err = cls.server_proc.communicate(timeout=1)
            except Exception:
                out, err = ("", "")
            raise RuntimeError(
                "inferfluxd did not become ready in time; "
                f"stdout={out[-400:] if out else ''} stderr={err[-400:] if err else ''}"
            )

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, 'server_proc') and cls.server_proc:
            try:
                stop_server_process(cls.server_proc)
            except:
                pass

    def _post(self, path, data):
        conn = http.client.HTTPConnection(SERVER_HOST, SERVER_PORT, timeout=10)
        headers = {"Content-Type": "application/json", "Authorization": "Bearer dev-key-123"}
        conn.request("POST", path, body=json.dumps(data), headers=headers)
        resp = conn.getresponse()
        body = resp.read().decode()
        conn.close()
        return resp, body

    def _put(self, path, data):
        conn = http.client.HTTPConnection(SERVER_HOST, SERVER_PORT, timeout=10)
        headers = {"Content-Type": "application/json", "Authorization": "Bearer dev-key-123"}
        conn.request("PUT", path, body=json.dumps(data), headers=headers)
        resp = conn.getresponse()
        body = resp.read().decode()
        conn.close()
        return resp, body

    def _delete(self, path, data):
        conn = http.client.HTTPConnection(SERVER_HOST, SERVER_PORT, timeout=10)
        headers = {"Content-Type": "application/json", "Authorization": "Bearer dev-key-123"}
        conn.request("DELETE", path, body=json.dumps(data), headers=headers)
        resp = conn.getresponse()
        body = resp.read().decode()
        conn.close()
        return resp, body

    def _get(self, path):
        conn = http.client.HTTPConnection(SERVER_HOST, SERVER_PORT, timeout=10)
        headers = {"Authorization": "Bearer dev-key-123"}
        conn.request("GET", path, headers=headers)
        resp = conn.getresponse()
        body = resp.read().decode()
        conn.close()
        return resp, body

    def _run_inferctl(self, args, api_key="dev-key-123"):
        cmd = [
            INFERCTL_BIN,
            *args,
            "--host",
            SERVER_HOST,
            "--port",
            str(SERVER_PORT),
            "--api-key",
            api_key,
        ]
        return subprocess.run(cmd, capture_output=True, text=True, check=False)

    def _get_routing_policy_via_inferctl(self):
        result = self._run_inferctl(["admin", "routing", "--get"])
        self.assertEqual(
            result.returncode,
            0,
            msg=f"rc={result.returncode} stdout={result.stdout} stderr={result.stderr}",
        )
        return json.loads(result.stdout)

    def test_api_key_audit_uses_nonsecret_identity(self):
        key = "disposable-audit-identity-key"
        resp, body = self._post("/v1/admin/api_keys", {"key": key, "scopes": ["read"]})
        self.assertEqual(resp.status, 200, body)
        conn = http.client.HTTPConnection(SERVER_HOST, SERVER_PORT, timeout=10)
        try:
            conn.request("GET", "/audit-identity-probe", headers={"Authorization": "Bearer " + key})
            resp = conn.getresponse()
            resp.read()
            self.assertEqual(resp.status, 404)
        finally:
            conn.close()
            resp, body = self._delete("/v1/admin/api_keys", {"key": key})
            self.assertEqual(resp.status, 200, body)
        deadline = time.monotonic() + 2
        while True:
            text = self.audit_path.read_text()
            if '"api_key_remove"' in text or time.monotonic() >= deadline:
                break
            time.sleep(0.01)
        self.assertNotIn(key, text)
        self.assertNotIn("dev-key-123", text)
        events = [json.loads(line) for line in text.splitlines()]
        identity = "api-key:" + hashlib.sha256(key.encode()).hexdigest()
        admin = "api-key:" + hashlib.sha256(b"dev-key-123").hexdigest()
        for status in ("api_key_upsert", "api_key_remove"):
            event = next(e for e in events if e["status"] == status and e["message"] == identity)
            self.assertEqual(event["subject"], admin)
        event = next(e for e in events if e["status"] == "not_found" and e["message"] == "/audit-identity-probe")
        self.assertEqual(event["subject"], identity)

    def test_health(self):
        # /healthz might require auth depending on config
        conn = http.client.HTTPConnection(SERVER_HOST, SERVER_PORT, timeout=5)
        headers = {"Authorization": "Bearer dev-key-123"}
        conn.request("GET", "/healthz", headers=headers)
        resp = conn.getresponse()
        body = resp.read().decode()
        self.assertEqual(resp.status, 200, msg=f"Status: {resp.status}, Body: {body}")
        conn.close()

    def test_stub_completion(self):
        resp, body = self._post("/v1/completions", {"model": "default", "prompt": "hi"})
        self.assertEqual(resp.status, 200, msg=f"Status: {resp.status}, Body: {body}")
        payload = json.loads(body)
        self.assertEqual(payload["object"], "text_completion")
        self.assertTrue(payload["id"].startswith("cmpl-"))
        self.assertIsInstance(payload["choices"][0]["text"], str)
        self.assertNotIn("message", payload["choices"][0])

    def test_legacy_completion_stream_preserves_wire_shape(self):
        resp, body = self._post("/v1/completions", {
            "model": "default", "prompt": "hi", "stream": True,
            "stream_options": {"include_usage": True},
        })
        self.assertEqual(resp.status, 200)
        self.assertIn("data: [DONE]", body)
        events = [json.loads(line[6:]) for line in body.splitlines()
                  if line.startswith("data: ") and line[6:] != "[DONE]"]
        self.assertGreaterEqual(len(events), 3)
        for event in events:
            self.assertEqual(event["object"], "text_completion")
            self.assertTrue(event["id"].startswith("cmpl-"))
            for choice in event["choices"]:
                self.assertIsInstance(choice["text"], str)
                self.assertNotIn("delta", choice)
                self.assertNotIn("message", choice)
        self.assertTrue(any(e.get("usage") for e in events))
        self.assertTrue(any(c.get("finish_reason") for e in events for c in e["choices"]))

    def test_legacy_completion_rejects_chat_only_tools(self):
        resp, body = self._post("/v1/completions", {
            "model": "default", "prompt": "hi", "stream": True,
            "tools": [{"type": "function", "function": {
                "name": "demo", "parameters": {"type": "object", "properties": {}}
            }}],
        })
        self.assertEqual(resp.status, 400, body)
        self.assertIn("tools require", body)

    def test_chat_endpoint_keeps_chat_wire_shape(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                resp, body = self._post("/v1/chat/completions", {
                    "model": "default", "messages": [{"role": "user", "content": "hi"}],
                    "stream": stream, "stream_options": {"include_usage": True},
                })
                self.assertEqual(resp.status, 200)
                if stream:
                    self.assertIn("data: [DONE]", body)
                    events = [json.loads(line[6:]) for line in body.splitlines()
                              if line.startswith("data: ") and line[6:] != "[DONE]"]
                    self.assertTrue(events)
                    for event in events:
                        self.assertEqual(event["object"], "chat.completion.chunk")
                        for choice in event["choices"]:
                            self.assertIn("delta", choice)
                else:
                    payload = json.loads(body)
                    self.assertEqual(payload["object"], "chat.completion")
                    self.assertIn("message", payload["choices"][0])

    def test_embeddings_reject_invalid_encoding_before_dispatch(self):
        for encoding in (None, 123, [], "unsupported"):
            with self.subTest(encoding=encoding):
                resp, body = self._post("/v1/embeddings", {
                    "input": "hello", "encoding_format": encoding,
                })
                self.assertEqual(resp.status, 400, body)
                self.assertIn("encoding_format", body)

    def test_cache_warm(self):
        for payload in ({"tokens": [1, 2, 3]},
                        {"tokens": [1, 2, 3], "block_table": [100]},
                        {"tokens": [1, 2, 3], "completion": "legacy", "completion_tokens": 1}):
            with self.subTest(payload=payload):
                resp, body = self._post("/v1/admin/cache/warm", payload)
                self.assertEqual(resp.status, 200, body)
                self.assertTrue(json.loads(body)["metadata_only"])

    def test_cache_warm_rejects_malformed_ids(self):
        for payload in ({}, {"tokens": []}, {"tokens": [True]}, {"tokens": [1.5]},
                        {"tokens": ["1"]}, {"tokens": [1 << 32]}, {"tokens": [-1]},
                        {"tokens": [1], "block_table": []}, {"tokens": [1], "block_table": "1"}):
            with self.subTest(payload=payload):
                resp, body = self._post("/v1/admin/cache/warm", payload)
                self.assertEqual(resp.status, 400, body)

    def test_tokenize_requires_input(self):
        resp, body = self._post("/v1/tokenize", {"model": "default"})
        self.assertEqual(resp.status, 400, msg=f"Status: {resp.status}, Body: {body}")

    def test_tokenize_backend_unavailable_default_model(self):
        resp, body = self._post("/v1/tokenize", {"input": "hello"})
        self.assertEqual(resp.status, 503, msg=f"Status: {resp.status}, Body: {body}")
        payload = json.loads(body)
        self.assertEqual((payload.get("error") or {}).get("code"), "no_backend")

    def test_tokenize_explicit_model_not_found(self):
        resp, body = self._post("/v1/tokenize", {"model": "explicit-model", "input": "hello"})
        self.assertEqual(resp.status, 404, msg=f"Status: {resp.status}, Body: {body}")
        payload = json.loads(body)
        self.assertEqual((payload.get("error") or {}).get("code"), "model_not_found")

    def test_embeddings_requires_input(self):
        resp, body = self._post("/v1/embeddings", {})
        self.assertEqual(resp.status, 400, msg=f"Status: {resp.status}, Body: {body}")

    def test_embeddings_backend_unavailable_default_model(self):
        resp, body = self._post("/v1/embeddings", {"input": "hello"})
        self.assertEqual(resp.status, 503, msg=f"Status: {resp.status}, Body: {body}")
        payload = json.loads(body)
        self.assertEqual((payload.get("error") or {}).get("code"), "no_backend")

    def test_embeddings_explicit_model_not_found(self):
        resp, body = self._post("/v1/embeddings", {"model": "explicit-model", "input": "hello"})
        self.assertEqual(resp.status, 404, msg=f"Status: {resp.status}, Body: {body}")
        payload = json.loads(body)
        self.assertEqual((payload.get("error") or {}).get("code"), "model_not_found")

    def test_completion_explicit_model_not_found(self):
        resp, body = self._post("/v1/completions", {"model": "explicit-model", "prompt": "hi"})
        self.assertEqual(resp.status, 404, msg=f"Status: {resp.status}, Body: {body}")
        payload = json.loads(body)
        self.assertEqual((payload.get("error") or {}).get("code"), "model_not_found")

    def test_models_get_by_id_not_found(self):
        resp, body = self._get("/v1/models/explicit-model")
        self.assertEqual(resp.status, 404, msg=f"Status: {resp.status}, Body: {body}")
        payload = json.loads(body)
        self.assertEqual((payload.get("error") or {}).get("code"), "model_not_found")

    def test_admin_models_load_requires_path(self):
        resp, body = self._post("/v1/admin/models", {"id": "explicit-model"})
        self.assertEqual(resp.status, 400, msg=f"Status: {resp.status}, Body: {body}")
        payload = json.loads(body)
        self.assertEqual((payload.get("error") or {}).get("code"), "path is required")

    def test_admin_models_unload_requires_id(self):
        resp, body = self._delete("/v1/admin/models", {})
        self.assertEqual(resp.status, 400, msg=f"Status: {resp.status}, Body: {body}")
        payload = json.loads(body)
        self.assertEqual((payload.get("error") or {}).get("code"), "id is required")

    def test_admin_models_unload_not_found(self):
        resp, body = self._delete("/v1/admin/models", {"id": "explicit-model"})
        self.assertEqual(resp.status, 404, msg=f"Status: {resp.status}, Body: {body}")
        payload = json.loads(body)
        self.assertEqual((payload.get("error") or {}).get("code"), "model_not_found")

    def test_admin_models_set_default_requires_id(self):
        resp, body = self._put("/v1/admin/models/default", {})
        self.assertEqual(resp.status, 400, msg=f"Status: {resp.status}, Body: {body}")
        payload = json.loads(body)
        self.assertEqual((payload.get("error") or {}).get("code"), "id is required")

    def test_admin_models_set_default_not_found(self):
        resp, body = self._put("/v1/admin/models/default", {"id": "explicit-model"})
        self.assertEqual(resp.status, 404, msg=f"Status: {resp.status}, Body: {body}")
        payload = json.loads(body)
        self.assertEqual((payload.get("error") or {}).get("code"), "model_not_found")

    def test_inferctl_admin_models_unload_not_found(self):
        result = self._run_inferctl(["admin", "models", "--unload", "explicit-model"])
        self.assertNotEqual(
            result.returncode,
            0,
            msg=f"rc={result.returncode} stdout={result.stdout} stderr={result.stderr}",
        )
        payload = json.loads(result.stdout)
        self.assertEqual((payload.get("error") or {}).get("code"), "model_not_found")

    def test_inferctl_admin_models_set_default_not_found(self):
        result = self._run_inferctl(
            ["admin", "models", "--set-default", "explicit-model"]
        )
        self.assertNotEqual(
            result.returncode,
            0,
            msg=f"rc={result.returncode} stdout={result.stdout} stderr={result.stderr}",
        )
        payload = json.loads(result.stdout)
        self.assertEqual((payload.get("error") or {}).get("code"), "model_not_found")

    def test_inferctl_models_json(self):
        result = self._run_inferctl(["models", "--json"])
        self.assertEqual(
            result.returncode,
            0,
            msg=f"rc={result.returncode} stdout={result.stdout} stderr={result.stderr}",
        )
        payload = json.loads(result.stdout)
        self.assertIn("data", payload)
        self.assertIsInstance(payload["data"], list)
        for model in payload["data"]:
            self.assertIn("backend_exposure", model)
            self.assertIsInstance(model["backend_exposure"], dict)
            self.assertIn("requested_backend", model["backend_exposure"])
            self.assertIn("exposed_backend", model["backend_exposure"])
            self.assertIn("provider", model["backend_exposure"])
            self.assertIn("fallback", model["backend_exposure"])

    def test_inferctl_models_id_not_found_json(self):
        result = self._run_inferctl(["models", "--id", "explicit-model", "--json"])
        self.assertNotEqual(
            result.returncode,
            0,
            msg=f"rc={result.returncode} stdout={result.stdout} stderr={result.stderr}",
        )
        payload = json.loads(result.stdout)
        self.assertEqual((payload.get("error") or {}).get("code"), "model_not_found")

    def test_inferctl_models_id_not_found_default_output(self):
        result = self._run_inferctl(["models", "--id", "explicit-model"])
        self.assertNotEqual(
            result.returncode,
            0,
            msg=f"rc={result.returncode} stdout={result.stdout} stderr={result.stderr}",
        )
        payload = json.loads(result.stdout)
        self.assertEqual((payload.get("error") or {}).get("code"), "model_not_found")

    def test_inferctl_models_id_requires_value(self):
        result = self._run_inferctl(["models", "--id"])
        self.assertNotEqual(
            result.returncode,
            0,
            msg=f"rc={result.returncode} stdout={result.stdout} stderr={result.stderr}",
        )
        self.assertIn("--id requires MODEL_ID", result.stderr)

    def test_inferctl_admin_models_load_requires_value(self):
        result = self._run_inferctl(["admin", "models", "--load"])
        self.assertNotEqual(
            result.returncode,
            0,
            msg=f"rc={result.returncode} stdout={result.stdout} stderr={result.stderr}",
        )
        self.assertIn("--load requires PATH", result.stderr)

    def test_inferctl_admin_models_unload_requires_value(self):
        result = self._run_inferctl(["admin", "models", "--unload"])
        self.assertNotEqual(
            result.returncode,
            0,
            msg=f"rc={result.returncode} stdout={result.stdout} stderr={result.stderr}",
        )
        self.assertIn("--unload requires ID", result.stderr)

    def test_inferctl_admin_models_set_default_requires_value(self):
        result = self._run_inferctl(["admin", "models", "--set-default"])
        self.assertNotEqual(
            result.returncode,
            0,
            msg=f"rc={result.returncode} stdout={result.stdout} stderr={result.stderr}",
        )
        self.assertIn("--set-default requires ID", result.stderr)

    def test_inferctl_admin_models_rejects_multiple_operations(self):
        result = self._run_inferctl(
            ["admin", "models", "--list", "--unload", "explicit-model"]
        )
        self.assertNotEqual(
            result.returncode,
            0,
            msg=f"rc={result.returncode} stdout={result.stdout} stderr={result.stderr}",
        )
        self.assertIn("choose exactly one", result.stderr)

    def test_inferctl_admin_models_default_requires_load(self):
        result = self._run_inferctl(["admin", "models", "--default"])
        self.assertNotEqual(
            result.returncode,
            0,
            msg=f"rc={result.returncode} stdout={result.stdout} stderr={result.stderr}",
        )
        self.assertIn("--default requires --load PATH", result.stderr)

    def test_inferctl_admin_cache_rejects_multiple_operations(self):
        result = self._run_inferctl(["admin", "cache", "--status", "--warm"])
        self.assertNotEqual(
            result.returncode,
            0,
            msg=f"rc={result.returncode} stdout={result.stdout} stderr={result.stderr}",
        )
        self.assertIn("choose exactly one of --status or --warm", result.stderr)

    def test_inferctl_admin_cache_formats(self):
        for flags in ([], ["--json"]):
            result = self._run_inferctl(["admin", "cache", "--status", *flags])
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("checkpoint_budget_bytes", json.loads(result.stdout)["prefix_policy"])
        table = self._run_inferctl(["admin", "cache", "--table"])
        self.assertEqual(table.returncode, 0, table.stderr)
        for name in ("PREFIX CACHE", "Adaptive retention", "Checkpoint bytes",
                     "Checkpoint restores", "Skipped donations", "Reused tokens"):
            self.assertIn(name, table.stdout)
        conflict = self._run_inferctl(["admin", "cache", "--table", "--json"])
        self.assertNotEqual(conflict.returncode, 0)
        self.assertIn("choose at most one", conflict.stderr)
        for flags in (["--warm", "--table"], ["--prefix-cache-capacity", "0"]):
            result = self._run_inferctl(["admin", "cache", *flags])
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("only applies to status" if "--warm" in flags else "startup option",
                          result.stderr)

    def test_inferctl_admin_cache_tokens_requires_warm(self):
        result = self._run_inferctl(["admin", "cache", "--tokens", "1,2,3"])
        self.assertNotEqual(
            result.returncode,
            0,
            msg=f"rc={result.returncode} stdout={result.stdout} stderr={result.stderr}",
        )
        self.assertIn("--tokens requires --warm", result.stderr)

    def test_inferctl_admin_cache_warm_requires_tokens(self):
        result = self._run_inferctl(["admin", "cache", "--warm", "--completion", "ok"])
        self.assertNotEqual(
            result.returncode,
            0,
            msg=f"rc={result.returncode} stdout={result.stdout} stderr={result.stderr}",
        )
        self.assertIn("--tokens is required with --warm", result.stderr)

    def test_inferctl_admin_cache_warm_tokens_only(self):
        args = ["admin", "cache", "--warm", "--tokens", "42, 17, 0"]
        for extra in ([], ["--completion", "legacy", "--completion-tokens", "1"]):
            with self.subTest(extra=extra):
                result = self._run_inferctl(args + extra)
                self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
                payload = json.loads(result.stdout)
                self.assertEqual(payload["status"], "ok")
                self.assertTrue(payload["metadata_only"])
                self.assertGreater(payload["size"], 0)
                if extra:
                    self.assertIn("ignored", result.stderr)
        result = self._run_inferctl(args + ["--completion-tokens", "1"])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--completion-tokens requires --completion", result.stderr)
        for ids in ("1,", "1,,3", "42bad", "1,-2", "4294967296"):
            with self.subTest(ids=ids):
                result = self._run_inferctl(args[:-1] + [ids])
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Invalid token id", result.stderr)

    def test_inferctl_admin_cache_completion_tokens_requires_integer(self):
        result = self._run_inferctl(
            [
                "admin",
                "cache",
                "--warm",
                "--tokens",
                "1,2,3",
                "--completion",
                "ok",
                "--completion-tokens",
                "abc",
            ]
        )
        self.assertNotEqual(
            result.returncode,
            0,
            msg=f"rc={result.returncode} stdout={result.stdout} stderr={result.stderr}",
        )
        self.assertIn("--completion-tokens must be an integer", result.stderr)

    def test_inferctl_admin_cache_status_auth_failure(self):
        result = self._run_inferctl(["admin", "cache", "--status"], api_key="invalid-key")
        self.assertNotEqual(
            result.returncode,
            0,
            msg=f"rc={result.returncode} stdout={result.stdout} stderr={result.stderr}",
        )
        self.assertIn("authentication required", result.stderr)

    def test_inferctl_admin_api_keys_rejects_multiple_operations(self):
        result = self._run_inferctl(
            ["admin", "api-keys", "--list", "--remove", "explicit-key"]
        )
        self.assertNotEqual(
            result.returncode,
            0,
            msg=f"rc={result.returncode} stdout={result.stdout} stderr={result.stderr}",
        )
        self.assertIn("choose exactly one of --list, --add, --remove", result.stderr)

    def test_inferctl_admin_api_keys_scopes_requires_add(self):
        result = self._run_inferctl(["admin", "api-keys", "--scopes", "read,admin"])
        self.assertNotEqual(
            result.returncode,
            0,
            msg=f"rc={result.returncode} stdout={result.stdout} stderr={result.stderr}",
        )
        self.assertIn("--scopes requires --add KEY", result.stderr)

    def test_inferctl_admin_api_keys_add_requires_scopes(self):
        result = self._run_inferctl(["admin", "api-keys", "--add", "explicit-key"])
        self.assertNotEqual(
            result.returncode,
            0,
            msg=f"rc={result.returncode} stdout={result.stdout} stderr={result.stderr}",
        )
        self.assertIn("--add requires --scopes read,admin", result.stderr)

    def test_inferctl_admin_api_keys_add_requires_value(self):
        result = self._run_inferctl(["admin", "api-keys", "--add"])
        self.assertNotEqual(
            result.returncode,
            0,
            msg=f"rc={result.returncode} stdout={result.stdout} stderr={result.stderr}",
        )
        self.assertIn("--add requires KEY", result.stderr)

    def test_inferctl_admin_api_keys_remove_requires_value(self):
        result = self._run_inferctl(["admin", "api-keys", "--remove"])
        self.assertNotEqual(
            result.returncode,
            0,
            msg=f"rc={result.returncode} stdout={result.stdout} stderr={result.stderr}",
        )
        self.assertIn("--remove requires KEY", result.stderr)

    def test_inferctl_admin_api_keys_list_auth_failure(self):
        result = self._run_inferctl(["admin", "api-keys", "--list"], api_key="invalid-key")
        self.assertNotEqual(
            result.returncode,
            0,
            msg=f"rc={result.returncode} stdout={result.stdout} stderr={result.stderr}",
        )
        self.assertIn("authentication required", result.stderr)

    def test_inferctl_admin_guardrails_rejects_multiple_operations(self):
        result = self._run_inferctl(
            ["admin", "guardrails", "--list", "--set", "secret,pii"]
        )
        self.assertNotEqual(
            result.returncode,
            0,
            msg=f"rc={result.returncode} stdout={result.stdout} stderr={result.stderr}",
        )
        self.assertIn("choose exactly one of --list, --set", result.stderr)

    def test_inferctl_admin_guardrails_set_requires_value(self):
        result = self._run_inferctl(["admin", "guardrails", "--set"])
        self.assertNotEqual(
            result.returncode,
            0,
            msg=f"rc={result.returncode} stdout={result.stdout} stderr={result.stderr}",
        )
        self.assertIn("--set requires word1,word2", result.stderr)

    def test_inferctl_admin_guardrails_list_auth_failure(self):
        result = self._run_inferctl(
            ["admin", "guardrails", "--list"], api_key="invalid-key"
        )
        self.assertNotEqual(
            result.returncode,
            0,
            msg=f"rc={result.returncode} stdout={result.stdout} stderr={result.stderr}",
        )
        self.assertIn("authentication required", result.stderr)

    def test_inferctl_admin_rate_limit_rejects_multiple_operations(self):
        result = self._run_inferctl(["admin", "rate-limit", "--get", "--set", "120"])
        self.assertNotEqual(
            result.returncode,
            0,
            msg=f"rc={result.returncode} stdout={result.stdout} stderr={result.stderr}",
        )
        self.assertIn("choose exactly one of --get, --set", result.stderr)

    def test_inferctl_admin_rate_limit_set_requires_value(self):
        result = self._run_inferctl(["admin", "rate-limit", "--set"])
        self.assertNotEqual(
            result.returncode,
            0,
            msg=f"rc={result.returncode} stdout={result.stdout} stderr={result.stderr}",
        )
        self.assertIn("--set requires N", result.stderr)

    def test_inferctl_admin_rate_limit_set_requires_integer(self):
        result = self._run_inferctl(["admin", "rate-limit", "--set", "abc"])
        self.assertNotEqual(
            result.returncode,
            0,
            msg=f"rc={result.returncode} stdout={result.stdout} stderr={result.stderr}",
        )
        self.assertIn("--set must be an integer", result.stderr)

    def test_inferctl_admin_rate_limit_get_auth_failure(self):
        result = self._run_inferctl(
            ["admin", "rate-limit", "--get"], api_key="invalid-key"
        )
        self.assertNotEqual(
            result.returncode,
            0,
            msg=f"rc={result.returncode} stdout={result.stdout} stderr={result.stderr}",
        )
        self.assertIn("authentication required", result.stderr)

    def test_inferctl_admin_pools_requires_get(self):
        result = self._run_inferctl(["admin", "pools"])
        self.assertNotEqual(
            result.returncode,
            0,
            msg=f"rc={result.returncode} stdout={result.stdout} stderr={result.stderr}",
        )
        self.assertIn("--get is required", result.stderr)

    def test_inferctl_admin_pools_get_auth_failure(self):
        result = self._run_inferctl(
            ["admin", "pools", "--get"], api_key="invalid-key"
        )
        self.assertNotEqual(
            result.returncode,
            0,
            msg=f"rc={result.returncode} stdout={result.stdout} stderr={result.stderr}",
        )
        self.assertIn("authentication required", result.stderr)

    def test_inferctl_admin_pools_get(self):
        result = self._run_inferctl(["admin", "pools", "--get"])
        self.assertEqual(
            result.returncode,
            0,
            msg=f"rc={result.returncode} stdout={result.stdout} stderr={result.stderr}",
        )
        payload = json.loads(result.stdout)
        self.assertEqual(payload.get("status"), "ok")
        self.assertIn("pool_health", payload)
        self.assertIn("scheduler", payload)
        self.assertIn("distributed_kv", payload)
        self.assertIn("ready", payload["pool_health"])
        self.assertIn("role", payload["pool_health"])
        self.assertIn("reason", payload["pool_health"])
        self.assertIn("model_loaded", payload["pool_health"])
        self.assertIn("decode_pool_warm", payload["pool_health"])
        self.assertIn("disagg_transport_degraded", payload["pool_health"])
        self.assertIn("disagg_timeout_debt", payload["pool_health"])
        self.assertIn("disagg_timeout_debt_threshold", payload["pool_health"])
        self.assertIn("disagg_timeout_streak", payload["pool_health"])
        self.assertIn("disagg_timeout_streak_threshold", payload["pool_health"])
        self.assertIn("queue_depth", payload["scheduler"])
        self.assertIn("prefill_queue_depth", payload["scheduler"])
        self.assertIn("decode_queue_depth", payload["scheduler"])
        self.assertIn("enqueue_rejections_total", payload["distributed_kv"])
        self.assertIn("enqueue_exhausted_total", payload["distributed_kv"])
        self.assertIn("tickets_enqueued_total", payload["distributed_kv"])
        self.assertIn("tickets_acknowledged_total", payload["distributed_kv"])
        self.assertIn("tickets_committed_total", payload["distributed_kv"])
        self.assertIn("tickets_timed_out_total", payload["distributed_kv"])

    def test_inferctl_admin_routing_rejects_multiple_operations(self):
        result = self._run_inferctl(["admin", "routing", "--get", "--set"])
        self.assertNotEqual(
            result.returncode,
            0,
            msg=f"rc={result.returncode} stdout={result.stdout} stderr={result.stderr}",
        )
        self.assertIn("choose exactly one of --get, --set", result.stderr)

    def test_inferctl_admin_routing_set_requires_fields(self):
        result = self._run_inferctl(["admin", "routing", "--set"])
        self.assertNotEqual(
            result.returncode,
            0,
            msg=f"rc={result.returncode} stdout={result.stdout} stderr={result.stderr}",
        )
        self.assertIn("--set requires at least one of", result.stderr)

    def test_inferctl_admin_routing_allow_default_requires_set(self):
        result = self._run_inferctl(
            ["admin", "routing", "--allow-default-fallback", "true"]
        )
        self.assertNotEqual(
            result.returncode,
            0,
            msg=f"rc={result.returncode} stdout={result.stdout} stderr={result.stderr}",
        )
        self.assertIn("--allow-default-fallback requires --set", result.stderr)

    def test_inferctl_admin_routing_allow_default_requires_value(self):
        result = self._run_inferctl(
            ["admin", "routing", "--set", "--allow-default-fallback"]
        )
        self.assertNotEqual(
            result.returncode,
            0,
            msg=f"rc={result.returncode} stdout={result.stdout} stderr={result.stderr}",
        )
        self.assertIn("--allow-default-fallback requires true|false", result.stderr)

    def test_inferctl_admin_routing_allow_default_requires_boolean(self):
        result = self._run_inferctl(
            ["admin", "routing", "--set", "--allow-default-fallback", "maybe"]
        )
        self.assertNotEqual(
            result.returncode,
            0,
            msg=f"rc={result.returncode} stdout={result.stdout} stderr={result.stderr}",
        )
        self.assertIn("--allow-default-fallback must be true or false", result.stderr)

    def test_inferctl_admin_routing_require_ready_requires_boolean(self):
        result = self._run_inferctl(
            ["admin", "routing", "--set", "--require-ready-backend", "maybe"]
        )
        self.assertNotEqual(
            result.returncode,
            0,
            msg=f"rc={result.returncode} stdout={result.stdout} stderr={result.stderr}",
        )
        self.assertIn("--require-ready-backend must be true or false", result.stderr)

    def test_inferctl_admin_routing_fallback_scope_requires_value(self):
        result = self._run_inferctl(
            ["admin", "routing", "--set", "--fallback-scope"]
        )
        self.assertNotEqual(
            result.returncode,
            0,
            msg=f"rc={result.returncode} stdout={result.stdout} stderr={result.stderr}",
        )
        self.assertIn(
            "--fallback-scope requires any_compatible|same_path_only", result.stderr
        )

    def test_inferctl_admin_routing_fallback_scope_validates_value(self):
        result = self._run_inferctl(
            ["admin", "routing", "--set", "--fallback-scope", "invalid-scope"]
        )
        self.assertNotEqual(
            result.returncode,
            0,
            msg=f"rc={result.returncode} stdout={result.stdout} stderr={result.stderr}",
        )
        self.assertIn(
            "--fallback-scope must be any_compatible or same_path_only", result.stderr
        )

    def test_inferctl_admin_routing_get_auth_failure(self):
        result = self._run_inferctl(
            ["admin", "routing", "--get"], api_key="invalid-key"
        )
        self.assertNotEqual(
            result.returncode,
            0,
            msg=f"rc={result.returncode} stdout={result.stdout} stderr={result.stderr}",
        )
        self.assertIn("authentication required", result.stderr)

    def test_inferctl_admin_routing_get(self):
        result = self._run_inferctl(["admin", "routing", "--get"])
        self.assertEqual(
            result.returncode,
            0,
            msg=f"rc={result.returncode} stdout={result.stdout} stderr={result.stderr}",
        )
        payload = json.loads(result.stdout)
        self.assertIn("allow_default_fallback", payload)
        self.assertIn("require_ready_backend", payload)
        self.assertIn("fallback_scope", payload)

    def test_inferctl_admin_routing_set_scope_success(self):
        before = self._get_routing_policy_via_inferctl()
        original_scope = before.get("fallback_scope", "any_compatible")
        target_scope = (
            "same_path_only" if original_scope != "same_path_only" else "any_compatible"
        )
        try:
            result = self._run_inferctl(
                ["admin", "routing", "--set", "--fallback-scope", target_scope]
            )
            self.assertEqual(
                result.returncode,
                0,
                msg=f"rc={result.returncode} stdout={result.stdout} stderr={result.stderr}",
            )
            payload = json.loads(result.stdout)
            self.assertEqual(payload.get("status"), "ok")
            self.assertEqual(payload.get("fallback_scope"), target_scope)

            after = self._get_routing_policy_via_inferctl()
            self.assertEqual(after.get("fallback_scope"), target_scope)
        finally:
            self._run_inferctl(
                ["admin", "routing", "--set", "--fallback-scope", original_scope]
            )

    def test_inferctl_admin_routing_set_booleans_success(self):
        before = self._get_routing_policy_via_inferctl()
        original_allow = bool(before.get("allow_default_fallback", True))
        original_ready = bool(before.get("require_ready_backend", True))
        target_allow = not original_allow
        target_ready = not original_ready
        try:
            result = self._run_inferctl(
                [
                    "admin",
                    "routing",
                    "--set",
                    "--allow-default-fallback",
                    "true" if target_allow else "false",
                    "--require-ready-backend",
                    "true" if target_ready else "false",
                ]
            )
            self.assertEqual(
                result.returncode,
                0,
                msg=f"rc={result.returncode} stdout={result.stdout} stderr={result.stderr}",
            )
            payload = json.loads(result.stdout)
            self.assertEqual(payload.get("status"), "ok")
            self.assertEqual(payload.get("allow_default_fallback"), target_allow)
            self.assertEqual(payload.get("require_ready_backend"), target_ready)

            after = self._get_routing_policy_via_inferctl()
            self.assertEqual(after.get("allow_default_fallback"), target_allow)
            self.assertEqual(after.get("require_ready_backend"), target_ready)
        finally:
            self._run_inferctl(
                [
                    "admin",
                    "routing",
                    "--set",
                    "--allow-default-fallback",
                    "true" if original_allow else "false",
                    "--require-ready-backend",
                    "true" if original_ready else "false",
                ]
            )

    def test_inferctl_models_default_output(self):
        result = self._run_inferctl(["models"])
        self.assertEqual(
            result.returncode,
            0,
            msg=f"rc={result.returncode} stdout={result.stdout} stderr={result.stderr}",
        )
        lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
        self.assertTrue(lines, msg=f"stdout was empty: {result.stdout!r}")
        self.assertTrue(
            lines[0] == "(no models loaded)" or lines[0].startswith("ID"),
            msg=f"unexpected inferctl models output: {result.stdout!r}",
        )
        if lines[0] != "(no models loaded)":
            self.assertIn("EXPOSED-BE", lines[0])
            self.assertIn("REQ-BE", lines[0])
            self.assertIn("PROVIDER", lines[0])
            self.assertIn("FALLBACK", lines[0])

    def test_inferctl_admin_models_list_json(self):
        result = self._run_inferctl(["admin", "models", "--list", "--json"])
        self.assertEqual(
            result.returncode,
            0,
            msg=f"rc={result.returncode} stdout={result.stdout} stderr={result.stderr}",
        )
        payload = json.loads(result.stdout)
        self.assertIn("models", payload)
        self.assertIsInstance(payload["models"], list)
        for model in payload["models"]:
            self.assertIn("backend_exposure", model)
            self.assertIsInstance(model["backend_exposure"], dict)
            self.assertIn("requested_backend", model["backend_exposure"])
            self.assertIn("exposed_backend", model["backend_exposure"])
            self.assertIn("provider", model["backend_exposure"])
            self.assertIn("fallback", model["backend_exposure"])

    def test_inferctl_admin_models_list_default_output(self):
        result = self._run_inferctl(["admin", "models", "--list"])
        self.assertEqual(
            result.returncode,
            0,
            msg=f"rc={result.returncode} stdout={result.stdout} stderr={result.stderr}",
        )
        lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
        self.assertTrue(lines, msg=f"stdout was empty: {result.stdout!r}")
        self.assertTrue(
            lines[0] == "(no models loaded)" or lines[0].startswith("DEF"),
            msg=f"unexpected inferctl admin models output: {result.stdout!r}",
        )
        if lines[0] != "(no models loaded)":
            self.assertIn("EXPOSED-BE", lines[0])
            self.assertIn("REQ-BE", lines[0])
            self.assertIn("PROVIDER", lines[0])
            self.assertIn("FALLBACK", lines[0])

    def test_inferctl_models_json_auth_failure(self):
        result = self._run_inferctl(["models", "--json"], api_key="invalid-key")
        self.assertNotEqual(
            result.returncode,
            0,
            msg=f"rc={result.returncode} stdout={result.stdout} stderr={result.stderr}",
        )
        self.assertIn("authentication required", result.stderr)

    def test_inferctl_admin_models_list_json_auth_failure(self):
        result = self._run_inferctl(
            ["admin", "models", "--list", "--json"], api_key="invalid-key"
        )
        self.assertNotEqual(
            result.returncode,
            0,
            msg=f"rc={result.returncode} stdout={result.stdout} stderr={result.stderr}",
        )
        self.assertIn("authentication required", result.stderr)

    def test_admin_routing_policy(self):
        resp, body = self._get("/v1/admin/routing")
        self.assertEqual(resp.status, 200, msg=f"Status: {resp.status}, Body: {body}")
        payload = json.loads(body)
        self.assertIn("allow_default_fallback", payload)
        self.assertIn("require_ready_backend", payload)
        self.assertIn("fallback_scope", payload)

        resp, body = self._put("/v1/admin/routing", {"fallback_scope": "same_path_only"})
        self.assertEqual(resp.status, 200, msg=f"Status: {resp.status}, Body: {body}")

        resp, body = self._get("/v1/admin/routing")
        self.assertEqual(resp.status, 200, msg=f"Status: {resp.status}, Body: {body}")
        payload = json.loads(body)
        self.assertEqual(payload.get("fallback_scope"), "same_path_only")

        # Restore default scope so this test does not affect other flows.
        resp, body = self._put("/v1/admin/routing", {"fallback_scope": "any_compatible"})
        self.assertEqual(resp.status, 200, msg=f"Status: {resp.status}, Body: {body}")

class StubIntegrationPolicyPersistenceFailureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        env = os.environ.copy()
        env["INFERFLUX_HOST_OVERRIDE"] = SERVER_HOST
        env["INFERFLUX_PORT_OVERRIDE"] = str(SERVER_FAIL_PORT)
        env["INFERFLUX_MODEL_PATH"] = ""
        if sys.platform == "win32":
            env["INFERFLUX_POLICY_STORE"] = "Z:\\nonexistent_volume\\inferflux_policy_unwritable.conf"
        else:
            env["INFERFLUX_POLICY_STORE"] = "/proc/inferflux_policy_unwritable.conf"
        cls.rate_config_dir = tempfile.TemporaryDirectory(prefix="inferflux-rate-rollback-")
        cls.addClassCleanup(cls.rate_config_dir.cleanup)
        rate_config = Path(cls.rate_config_dir.name) / "server.yaml"
        rate_config.write_text(Path("config/server.yaml").read_text().replace(
            "auth:\n", "auth:\n  endpoint_limits:\n    generation: {requests_per_minute: 1, burst: 1}\n", 1))
        cls.server_proc = start_server_process(
            [SERVER_BIN, "--config", str(rate_config)], env=env
        )
        deadline = time.time() + 20.0
        ready = False
        while time.time() < deadline:
            if cls.server_proc.poll() is not None:
                break
            try:
                conn = http.client.HTTPConnection(SERVER_HOST, SERVER_FAIL_PORT, timeout=1)
                conn.request("GET", "/livez", headers={"Authorization": "Bearer dev-key-123"})
                resp = conn.getresponse()
                resp.read()
                conn.close()
                if resp.status in (200, 401):
                    ready = True
                    break
            except Exception:
                time.sleep(0.1)
        if not ready:
            try:
                out, err = cls.server_proc.communicate(timeout=1)
            except Exception:
                out, err = ("", "")
            raise RuntimeError(
                "inferfluxd did not become ready in time; "
                f"stdout={out[-400:] if out else ''} stderr={err[-400:] if err else ''}"
            )

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, 'server_proc') and cls.server_proc:
            try:
                stop_server_process(cls.server_proc)
            except:
                pass

    def _put(self, path, data):
        conn = http.client.HTTPConnection(SERVER_HOST, SERVER_FAIL_PORT, timeout=10)
        headers = {"Content-Type": "application/json", "Authorization": "Bearer dev-key-123"}
        conn.request("PUT", path, body=json.dumps(data), headers=headers)
        resp = conn.getresponse()
        body = resp.read().decode()
        conn.close()
        return resp, body

    def _post(self, path, data):
        conn = http.client.HTTPConnection(SERVER_HOST, SERVER_FAIL_PORT, timeout=10)
        headers = {"Content-Type": "application/json", "Authorization": "Bearer dev-key-123"}
        conn.request("POST", path, body=json.dumps(data), headers=headers)
        resp = conn.getresponse()
        body = resp.read().decode()
        conn.close()
        return resp, body

    def _delete(self, path, data):
        conn = http.client.HTTPConnection(SERVER_HOST, SERVER_FAIL_PORT, timeout=10)
        headers = {"Content-Type": "application/json", "Authorization": "Bearer dev-key-123"}
        conn.request("DELETE", path, body=json.dumps(data), headers=headers)
        resp = conn.getresponse()
        body = resp.read().decode()
        conn.close()
        return resp, body

    def _get(self, path):
        return self._get_with_key(path, "dev-key-123")

    def _get_with_key(self, path, key):
        conn = http.client.HTTPConnection(SERVER_HOST, SERVER_FAIL_PORT, timeout=10)
        headers = {"Authorization": f"Bearer {key}"}
        conn.request("GET", path, headers=headers)
        resp = conn.getresponse()
        body = resp.read().decode()
        conn.close()
        return resp, body

    def test_admin_routing_returns_500_when_policy_store_unwritable(self):
        resp, body = self._get("/v1/admin/routing")
        self.assertEqual(resp.status, 200, msg=f"Status: {resp.status}, Body: {body}")
        before = json.loads(body)

        resp, body = self._put("/v1/admin/routing", {"fallback_scope": "same_path_only"})
        self.assertEqual(resp.status, 500, msg=f"Status: {resp.status}, Body: {body}")
        payload = json.loads(body)
        self.assertEqual((payload.get("error") or {}).get("code"), "policy_persist_failed")

        resp, body = self._get("/v1/admin/routing")
        self.assertEqual(resp.status, 200, msg=f"Status: {resp.status}, Body: {body}")
        after = json.loads(body)
        self.assertEqual(after.get("fallback_scope"), before.get("fallback_scope"))

    def test_admin_guardrails_returns_500_and_rolls_back(self):
        resp, body = self._get("/v1/admin/guardrails")
        self.assertEqual(resp.status, 200, msg=f"Status: {resp.status}, Body: {body}")
        before = json.loads(body)

        resp, body = self._put("/v1/admin/guardrails", {"blocklist": ["only-new-value"]})
        self.assertEqual(resp.status, 500, msg=f"Status: {resp.status}, Body: {body}")
        payload = json.loads(body)
        self.assertEqual((payload.get("error") or {}).get("code"), "policy_persist_failed")

        resp, body = self._get("/v1/admin/guardrails")
        self.assertEqual(resp.status, 200, msg=f"Status: {resp.status}, Body: {body}")
        after = json.loads(body)
        self.assertEqual(after.get("blocklist"), before.get("blocklist"))

    def test_admin_rate_limit_returns_500_and_rolls_back(self):
        resp, body = self._get("/v1/admin/rate_limit")
        self.assertEqual(resp.status, 200, msg=f"Status: {resp.status}, Body: {body}")
        before = json.loads(body)

        resp, body = self._post("/v1/completions", {})
        self.assertEqual(resp.status, 400, body)

        resp, body = self._put("/v1/admin/rate_limit", {"tokens_per_minute": 999})
        self.assertEqual(resp.status, 500, msg=f"Status: {resp.status}, Body: {body}")
        payload = json.loads(body)
        self.assertEqual((payload.get("error") or {}).get("code"), "policy_persist_failed")

        resp, body = self._get("/v1/admin/rate_limit")
        self.assertEqual(resp.status, 200, msg=f"Status: {resp.status}, Body: {body}")
        after = json.loads(body)
        self.assertEqual(after, before)
        resp, body = self._post("/v1/chat/completions", {})
        self.assertEqual(resp.status, 429, body)
        self.assertEqual(json.loads(body)["error"]["rate_limit"]["scope"], "generation")


    def test_admin_api_key_upsert_returns_500_and_rolls_back(self):
        key = "persist-fail-temp-key"

        resp, body = self._post("/v1/admin/api_keys", {"key": key, "scopes": ["admin"]})
        self.assertEqual(resp.status, 500, msg=f"Status: {resp.status}, Body: {body}")
        payload = json.loads(body)
        self.assertEqual((payload.get("error") or {}).get("code"), "policy_persist_failed")

        # Ensure key was not left active in memory.
        resp, body = self._get_with_key("/v1/admin/rate_limit", key)
        self.assertEqual(resp.status, 401, msg=f"Status: {resp.status}, Body: {body}")

    def test_z_admin_api_key_delete_returns_500_and_rolls_back(self):
        # Deleting the active admin key should fail and keep it usable.
        resp, body = self._delete("/v1/admin/api_keys", {"key": "dev-key-123"})
        self.assertEqual(resp.status, 500, msg=f"Status: {resp.status}, Body: {body}")
        payload = json.loads(body)
        self.assertEqual((payload.get("error") or {}).get("code"), "policy_persist_failed")

        resp, body = self._get("/v1/admin/rate_limit")
        self.assertEqual(resp.status, 200, msg=f"Status: {resp.status}, Body: {body}")


class StubIntegrationStrictNativePolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        env = os.environ.copy()
        env["INFERFLUX_HOST_OVERRIDE"] = SERVER_HOST
        env["INFERFLUX_PORT_OVERRIDE"] = str(SERVER_STRICT_PORT)
        env["INFERFLUX_MODEL_PATH"] = ""
        env["INFERFLUX_BACKEND_STRICT_INFERFLUX_REQUEST"] = "true"
        cls.server_proc = start_server_process(
            [SERVER_BIN, "--config", "config/server.yaml"], env=env
        )
        deadline = time.time() + 20.0
        ready = False
        while time.time() < deadline:
            if cls.server_proc.poll() is not None:
                break
            try:
                conn = http.client.HTTPConnection(SERVER_HOST, SERVER_STRICT_PORT, timeout=1)
                conn.request("GET", "/livez", headers={"Authorization": "Bearer dev-key-123"})
                resp = conn.getresponse()
                resp.read()
                conn.close()
                if resp.status in (200, 401):
                    ready = True
                    break
            except Exception:
                time.sleep(0.1)
        if not ready:
            try:
                out, err = cls.server_proc.communicate(timeout=1)
            except Exception:
                out, err = ("", "")
            raise RuntimeError(
                "inferfluxd did not become ready in time; "
                f"stdout={out[-400:] if out else ''} stderr={err[-400:] if err else ''}"
            )

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, 'server_proc') and cls.server_proc:
            try:
                stop_server_process(cls.server_proc)
            except:
                pass

    def _post(self, path, data):
        conn = http.client.HTTPConnection(SERVER_HOST, SERVER_STRICT_PORT, timeout=10)
        headers = {"Content-Type": "application/json", "Authorization": "Bearer dev-key-123"}
        conn.request("POST", path, body=json.dumps(data), headers=headers)
        resp = conn.getresponse()
        body = resp.read().decode()
        conn.close()
        return resp, body

    def test_admin_models_load_explicit_native_rejected_in_strict_mode(self):
        resp, body = self._post(
            "/v1/admin/models",
            {
                "id": "strict-native-test",
                "path": "/tmp/strict-native-test.gguf",
                "backend": "inferflux_cuda",
                "format": "gguf",
            },
        )
        self.assertEqual(resp.status, 422, msg=f"Status: {resp.status}, Body: {body}")
        payload = json.loads(body)
        self.assertEqual(payload["error"]["code"], "backend_policy_violation")
        reason = payload.get("reason", "")
        self.assertIn("strict_inferflux_request", reason)

class StubIntegrationReasoningTests(unittest.TestCase):
    """Reasoning separation (streaming + buffered) against the stub origin.

    Requires INFERFLUX_STUB_COMPLETION so the canned stub completion contains
    a <think> block; the ctest registration IntegrationStubReasoning sets it.
    Skips under plain StubIntegration (no override) to keep the default
    stub-text contract untouched.
    """

    @classmethod
    def setUpClass(cls):
        if not os.environ.get("INFERFLUX_STUB_COMPLETION"):
            raise unittest.SkipTest("INFERFLUX_STUB_COMPLETION not set")
        cls.host = "127.0.0.1"
        cls.port = SERVER_PORT + 3
        env = os.environ.copy()
        env["INFERFLUX_HOST_OVERRIDE"] = cls.host
        env["INFERFLUX_PORT_OVERRIDE"] = str(cls.port)
        env["INFERFLUX_MODEL_PATH"] = ""
        cls.server_proc = start_server_process(
            [SERVER_BIN, "--config", "config/server.yaml"], env=env
        )
        deadline = time.time() + 20.0
        ready = False
        while time.time() < deadline:
            if cls.server_proc.poll() is not None:
                break
            try:
                conn = http.client.HTTPConnection(cls.host, cls.port, timeout=1)
                conn.request("GET", "/livez", headers={"Authorization": "Bearer dev-key-123"})
                resp = conn.getresponse()
                resp.read()
                conn.close()
                if resp.status in (200, 401):
                    ready = True
                    break
            except Exception:
                time.sleep(0.1)
        if not ready:
            raise RuntimeError("reasoning stub server did not become ready")

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, 'server_proc') and cls.server_proc:
            try:
                stop_server_process(cls.server_proc)
            except:
                pass

    def _post(self, path, data):
        conn = http.client.HTTPConnection(self.host, self.port, timeout=10)
        body = json.dumps(data)
        conn.request("POST", path, body=body, headers={
            "Authorization": "Bearer dev-key-123",
            "Content-Type": "application/json",
        })
        resp = conn.getresponse()
        raw = resp.read().decode()
        conn.close()
        return resp, raw

    def test_streaming_reasoning_separation(self):
        resp, raw = self._post("/v1/chat/completions", {
            "model": "default",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 10,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
        })
        self.assertEqual(resp.status, 200, msg=f"Status: {resp.status}, Body: {raw}")
        frames = [json.loads(line[len("data: "):])
                  for line in raw.splitlines()
                  if line.startswith("data: ") and line != "data: [DONE]"]
        reasoning_deltas = [f["choices"][0]["delta"].get("reasoning_content", "")
                            for f in frames
                            if f.get("choices") and f["choices"][0].get("delta")
                            and f["choices"][0]["delta"].get("reasoning_content")]
        content_deltas = [f["choices"][0]["delta"].get("content", "")
                          for f in frames
                          if f.get("choices") and f["choices"][0].get("delta")
                          and f["choices"][0]["delta"].get("content")]
        self.assertIn("chain of thought", "".join(reasoning_deltas))
        self.assertIn("visible answer", "".join(content_deltas))
        # No reasoning bytes may leak into content deltas.
        self.assertNotIn("chain of thought", "".join(content_deltas))
        self.assertTrue(raw.rstrip().endswith("data: [DONE]"))
        usage_frames = [f for f in frames if f.get("usage")]
        self.assertEqual(len(usage_frames), 1, msg="expected one terminal usage frame")
        usage = usage_frames[0]["usage"]
        self.assertIn("cached_tokens", usage["prompt_tokens_details"])
        self.assertGreaterEqual(usage["prompt_tokens_details"]["cached_tokens"], 0)
        details = usage.get("completion_tokens_details") or {}
        self.assertGreaterEqual(details.get("reasoning_tokens", 0), 1)

    def test_legacy_completions_preserve_raw_reasoning(self):
        expected = os.environ["INFERFLUX_STUB_COMPLETION"]
        cases = (
            {"stream": False},
            {"stream": True, "stream_options": {"include_usage": True}},
            {"n": 2},
            {"best_of": 2},
        )
        for options in cases:
            with self.subTest(options=options):
                resp, raw = self._post("/v1/completions", {
                    "model": "default", "prompt": "hi", **options,
                })
                self.assertEqual(resp.status, 200, raw)
                if options.get("stream"):
                    self.assertTrue(raw.rstrip().endswith("data: [DONE]"))
                    events = [json.loads(line[6:]) for line in raw.splitlines()
                              if line.startswith("data: ") and line != "data: [DONE]"]
                    content = "".join(choice["text"] for event in events
                                      for choice in event["choices"])
                    self.assertEqual(content, expected)
                    self.assertEqual(sum(bool(e.get("usage")) for e in events), 1)
                else:
                    payload = json.loads(raw)
                    self.assertEqual(len(payload["choices"]), options.get("n", 1))
                    for choice in payload["choices"]:
                        self.assertEqual(choice["text"], expected)
                        self.assertNotIn("message", choice)

    def test_non_streaming_reasoning_separation(self):
        resp, raw = self._post("/v1/chat/completions", {
            "model": "default",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 10,
            "temperature": 0,
        })
        self.assertEqual(resp.status, 200, msg=f"Status: {resp.status}, Body: {raw}")
        payload = json.loads(raw)
        message = payload["choices"][0]["message"]
        self.assertEqual(message["content"], "visible answer")
        self.assertEqual(message.get("reasoning_content"), "chain of thought")
        details = (payload["usage"].get("completion_tokens_details") or {})
        self.assertGreaterEqual(details.get("reasoning_tokens", 0), 1)

    def test_client_request_header_round_trips_in_header_and_body(self):
        conn = http.client.HTTPConnection(self.host, self.port, timeout=10)
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=json.dumps({
                "model": "default",
                "messages": [{"role": "user", "content": "hi"}],
            }),
            headers={
                "Authorization": "Bearer dev-key-123",
                "Content-Type": "application/json",
                "x-inferflux-client-request-id": "client-correlation-7",
            },
        )
        resp = conn.getresponse()
        payload = json.loads(resp.read().decode())
        conn.close()
        self.assertEqual(resp.status, 200)
        self.assertEqual(
            resp.getheader("x-inferflux-client-request-id"),
            "client-correlation-7",
        )
        self.assertEqual(payload["client_request_id"], "client-correlation-7")



class DisposableServerTests(unittest.TestCase):
    # Existing process helper protects shared listeners; every case owns a
    # disposable config/store and uses an ephemeral loopback port.
    ENDPOINTS = ("    generation: {requests_per_minute: 1, burst: 1}\n"
                 "    embeddings: {requests_per_minute: 1, burst: 1}\n")

    @contextmanager
    def _server(self, directory, endpoints=ENDPOINTS, aggregate="600", expect_ready=True,
                full_config=None, overrides=None):
        directory = Path(directory)
        config = directory / "server.yaml"
        text = Path("config/server.yaml").read_text() if full_config is None else full_config
        if endpoints is not None and full_config is None:
            text = text.replace("auth:\n", "auth:\n  endpoint_limits:\n" + endpoints, 1)
        config.write_text(text)
        with socket.socket() as sock:
            sock.bind((SERVER_HOST, 0))
            port = sock.getsockname()[1]
        env = os.environ.copy()
        for key in ("INFERFLUX_PREFIX_CACHE_CAPACITY", "INFERFLUX_PREFIX_CHECKPOINT_MIB",
                    "INFERFLUX_ADAPTIVE_PREFIX_RETENTION"):
            env.pop(key, None)
        env.update(overrides or {})
        env.update(INFERFLUX_HOST_OVERRIDE=SERVER_HOST, INFERFLUX_PORT_OVERRIDE=str(port),
                   INFERFLUX_MODEL_PATH="", INFERFLUX_RATE_LIMIT_PER_MINUTE=aggregate,
                   INFERFLUX_POLICY_STORE=str(directory / "policy.enc"),
                   INFERFLUX_POLICY_PASSPHRASE="disposable-rate-test-passphrase",
                   INFERFLUX_AUDIT_LOG=str(directory / "audit.jsonl"))
        proc = start_server_process([SERVER_BIN, "--config", str(config)], env=env,
                                    text=True, merge_stderr=True)
        output = deque(maxlen=20)
        def drain():
            for line in proc.stdout:
                output.append(line.rstrip())
        reader = threading.Thread(target=drain, daemon=True)
        reader.start()
        try:
            if expect_ready:
                deadline = time.monotonic() + 10
                while time.monotonic() < deadline and proc.poll() is None:
                    try:
                        if self._request(port, "GET", "/livez")[0].status == 200:
                            break
                    except OSError:
                        pass
                    time.sleep(0.02)
                else:
                    self.fail("disposable endpoint test server did not start: " + " | ".join(output))
            yield port, proc
        finally:
            stop_server_process(proc)
            reader.join(timeout=2)
            proc.stdout.close()

    def _request(self, port, method, path, data=None, key="dev-key-123"):
        conn = http.client.HTTPConnection(SERVER_HOST, port, timeout=3)
        try:
            conn.request(method, path, body=None if data is None else json.dumps(data),
                         headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
            response = conn.getresponse()
            return response, json.loads(response.read())
        finally:
            conn.close()

class StubIntegrationPrefixCacheTests(DisposableServerTests):
    def test_warm_reports_conflict_when_prefix_cache_is_disabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self._server(tmp, overrides={"INFERFLUX_PREFIX_CACHE_CAPACITY": "0"}) as (port, _):
                response, error = self._request(port, "POST", "/v1/admin/cache/warm",
                                                {"tokens": [1, 2, 3], "block_table": [100]})
                self.assertEqual(response.status, 409)
                self.assertEqual(error["error"]["code"], "prefix_warm_declined")
                result = subprocess.run(
                    [INFERCTL_BIN, "admin", "cache", "--warm", "--tokens", "1,2,3",
                     "--host", SERVER_HOST, "--port", str(port), "--api-key", "dev-key-123"],
                    capture_output=True, text=True, timeout=5)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(json.loads(result.stdout)["error"]["code"], "prefix_warm_declined")
                _, status = self._request(port, "GET", "/v1/admin/cache")
                self.assertEqual(status["size"], 0)

    def test_prefix_policy_yaml_and_zero_environment_overrides(self):
        config = Path("config/server.yaml").read_text().replace(
            "runtime:\n", "runtime:\n  prefix_cache_capacity: 17\n"
            "  prefix_checkpoint_mib: 3\n  adaptive_prefix_retention: true\n", 1)
        for env, capacity, mib, adaptive in (
            ({}, 17, 3, True),
            ({"INFERFLUX_PREFIX_CACHE_CAPACITY": "0"}, 0, 0, False),
            ({"INFERFLUX_PREFIX_CHECKPOINT_MIB": "0",
              "INFERFLUX_ADAPTIVE_PREFIX_RETENTION": "false"}, 17, 0, False),
            ({"INFERFLUX_PREFIX_CACHE_CAPACITY": "24",
              "INFERFLUX_PREFIX_CHECKPOINT_MIB": "8"}, 24, 8, True),
        ):
            with self.subTest(env=env), tempfile.TemporaryDirectory() as tmp:
                with self._server(tmp, full_config=config, overrides=env) as (port, _):
                    response, status = self._request(port, "GET", "/v1/admin/cache")
                    self.assertEqual(response.status, 200)
                    self.assertEqual(status["capacity"], capacity)
                    policy = status["prefix_policy"]
                    self.assertIs(policy["adaptive_prefix_retention"], adaptive)
                    self.assertEqual(policy["checkpoint_budget_bytes"], mib * 1024 * 1024)
                    for metric in ("checkpoint_bytes", "checkpoint_entries", "checkpoint_saves",
                                   "checkpoint_restores", "skipped_donations"):
                        self.assertEqual(policy[metric], 0)

    def test_invalid_prefix_checkpoint_limits_rejected_before_serving(self):
        for value in ("-1", "2MiB", str(1 << 44)):
            for from_env in (False, True):
                with self.subTest(value=value, from_env=from_env), tempfile.TemporaryDirectory() as tmp:
                    config = "runtime: {prefix_checkpoint_mib: " + ("0" if from_env else value) + "}"
                    env = {"INFERFLUX_PREFIX_CHECKPOINT_MIB": value} if from_env else {}
                    with self._server(tmp, full_config=config, overrides=env,
                                      expect_ready=False) as (_, proc):
                        self.assertEqual(proc.wait(timeout=3), 1)

    @unittest.skipIf(os.name == "nt", "executable test fixture uses a POSIX shebang")
    def test_inferctl_serve_passes_prefix_options_without_editing_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "server.yaml"
            config.write_text("runtime: {}\n")
            fake = Path(tmp) / "inferfluxd"
            fake.write_text("#!/bin/sh\n"
                            'echo "$INFERFLUX_PREFIX_CACHE_CAPACITY $INFERFLUX_PREFIX_CHECKPOINT_MIB '
                            '$INFERFLUX_ADAPTIVE_PREFIX_RETENTION"\n')
            fake.chmod(0o700)
            env = {key: val for key, val in os.environ.items() if not key.startswith("INFERFLUX_")}
            # The foreground launcher must find only this disposable fixture.
            env["PATH"] = tmp
            env["INFERFLUX_PREFIX_CACHE_CAPACITY"] = "77"
            cmd = [INFERCTL_BIN, "serve", "--config", str(config), "--prefix-cache-capacity", "18",
                   "--prefix-checkpoint-mib", "4", "--adaptive-prefix-retention", "true"]
            result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=5)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("18 4 true", result.stdout)
            self.assertEqual(config.read_text(), "runtime: {}\n")
            for flag, value in (("--prefix-cache-capacity", "-1"),
                                ("--prefix-checkpoint-mib", str(1 << 44)),
                                ("--adaptive-prefix-retention", "maybe")):
                result = subprocess.run(cmd[:4] + [flag, value], env=env, capture_output=True,
                                        text=True, timeout=5)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(flag, result.stderr)


class StubIntegrationEndpointRateTests(DisposableServerTests):
    def test_exact_routes_share_generation_and_isolate_embeddings(self):
        with tempfile.TemporaryDirectory() as directory, self._server(directory) as (port, _):
            response, _ = self._request(port, "POST", "/v1/completions", {}, key="invalid")
            self.assertEqual(response.status, 401)
            # Similar-looking unsupported routes must not consume generation capacity.
            for method, path in [("GET", "/v1/completions"), ("POST", "/v1/completions/"),
                                 ("POST", "/v1/chat/completions?extra=1")]:
                response, _ = self._request(port, method, path, {})
                self.assertEqual(response.status, 404)
            response, _ = self._request(port, "POST", "/v1/completions", {})
            self.assertEqual(response.status, 400)  # admitted; invalid payload
            response, payload = self._request(port, "POST", "/v1/chat/completions", {})
            self.assertEqual(response.status, 429)
            self.assertEqual(payload["error"]["code"], "rate_limited")
            self.assertEqual(payload["error"]["rate_limit"]["scope"], "generation")
            retry = payload["error"]["rate_limit"]["retry_after_seconds"]
            self.assertTrue(1 <= retry <= 60)
            self.assertEqual(response.getheader("Retry-After"), str(retry))
            self.assertEqual(response.getheader("X-RateLimit-Scope"), "generation")
            response, _ = self._request(port, "POST", "/v1/embeddings", {})
            self.assertEqual(response.status, 400)
            response, payload = self._request(port, "POST", "/v1/embeddings", {})
            self.assertEqual(response.status, 429)
            self.assertEqual(payload["error"]["rate_limit"]["scope"], "embeddings")
            response, _ = self._request(port, "GET", "/v1/models")
            self.assertEqual(response.status, 200)

    def test_effective_policy_and_shared_updates_preserve_endpoint_balances(self):
        with tempfile.TemporaryDirectory() as directory:
            with self._server(directory) as (port, _):
                response, policy = self._request(port, "GET", "/v1/admin/rate_limit")
                self.assertEqual(response.status, 200)
                self.assertEqual(policy["tokens_per_minute"], 600)
                self.assertEqual(policy["aggregate_source"], "environment")
                self.assertEqual(policy["endpoint_limits_source"], "startup_yaml")
                self.assertEqual(policy["endpoint_limits"]["generation"]["burst"], 1)
                response, _ = self._request(port, "POST", "/v1/completions", {})
                self.assertEqual(response.status, 400)
                for invalid in (0, -1, 4294967297, -4294967295, 18446744073709551615):
                    response, _ = self._request(port, "PUT", "/v1/admin/rate_limit", {"tokens_per_minute": invalid})
                    self.assertEqual(response.status, 400, invalid)
                response, _ = self._request(port, "PUT", "/v1/admin/rate_limit",
                                            {"tokens_per_minute": 120, "endpoint_limits": {}})
                self.assertEqual(response.status, 400)
                response, _ = self._request(port, "PUT", "/v1/admin/rate_limit", {"tokens_per_minute": 120})
                self.assertEqual(response.status, 200)
                response, policy = self._request(port, "GET", "/v1/admin/rate_limit")
                self.assertEqual(policy["aggregate_source"], "admin_api")
                self.assertEqual(policy["requests_per_minute"], 120)
                response, _ = self._request(port, "POST", "/v1/completions", {})
                self.assertEqual(response.status, 429)
            with self._server(directory) as (port, _):
                response, policy = self._request(port, "GET", "/v1/admin/rate_limit")
                self.assertEqual(response.status, 200)
                self.assertEqual(policy["requests_per_minute"], 120)
                self.assertEqual(policy["aggregate_source"], "policy_store")
                self.assertEqual(policy["endpoint_limits"]["embeddings"]["burst"], 1)

    def test_absent_policy_preserves_legacy_response(self):
        with tempfile.TemporaryDirectory() as directory, self._server(directory, endpoints=None, aggregate="1") as (port, _):
            response, policy = self._request(port, "GET", "/v1/admin/rate_limit")
            self.assertEqual(response.status, 200)
            self.assertEqual(policy, {"tokens_per_minute": 1})
            response, error = self._request(port, "POST", "/v1/embeddings", {})
            self.assertEqual(response.status, 429)
            self.assertNotIn("rate_limit", error["error"])
            self.assertEqual(response.getheader("Retry-After"), "1")
            self.assertEqual(response.getheader("X-RateLimit-Limit"), "per-minute bucket")

    def test_invalid_endpoint_startup_exits_without_serving(self):
        policy = "  endpoint_limits:\n" + self.ENDPOINTS
        invalid_documents = [
            "auth: {rate_limit_per_minute: 600}\nauth:\n" + policy,
            "auth:\n" + policy + policy,
            "auth:\n  rate_limit_per_minute: 600\n  rate_limit_per_minute: 1\n" + policy,
        ]
        cases = [("    typo: 8\n", "600", None),
                 ("    generation: {requests_per_minute: 1}\n", "600", None),
                 (self.ENDPOINTS, "0", None)]
        cases.extend((self.ENDPOINTS, "600", document) for document in invalid_documents)
        for endpoints, aggregate, full_config in cases:
            with self.subTest(config=full_config or endpoints, aggregate=aggregate), tempfile.TemporaryDirectory() as directory:
                with self._server(directory, endpoints=endpoints, aggregate=aggregate,
                                  expect_ready=False, full_config=full_config) as (_, proc):
                    try:
                        code = proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        self.fail("invalid endpoint configuration was accepted")
                    self.assertNotEqual(code, 0)


if __name__ == "__main__":
    unittest.main()
