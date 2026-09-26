"""Contract tests for the shared endpoint client against a local stub server; no model calls."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
import threading
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from loopocel import llm  # noqa: E402


class StubHandler(BaseHTTPRequestHandler):
    """An OpenAI-style server without the llama.cpp routes; records every request."""
    seen: list = []

    def _reply(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.seen.append(("GET", self.path, dict(self.headers), None))
        if self.path == "/v1/models":
            return self._reply(200, {"data": [{"id": "stub-model"}, {"id": "other-model"}]})
        return self._reply(404, {"error": "no such route"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length) or b"{}")
        self.seen.append(("POST", self.path, dict(self.headers), body))
        if self.path == "/v1/chat/completions":
            return self._reply(200, {"choices": [{"message": {"role": "assistant", "content": "{}"},
                                                  "finish_reason": "stop"}], "model": body.get("model")})
        return self._reply(404, {"error": "no such route"})

    def log_message(self, *args):  # keep the test output quiet
        pass


class EndpointClientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), StubHandler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.url = f"http://127.0.0.1:{cls.server.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def setUp(self):
        StubHandler.seen.clear()

    def test_resolution_order_is_argument_then_environment_then_default(self):
        with mock.patch.dict(os.environ, {"LOOPOCEL_ENDPOINT_GEMMA": "http://env:1", "LOOPOCEL_MODEL_GEMMA": "env-model",
                                          "LOOPOCEL_API_KEY": "k"}, clear=False):
            explicit = llm.resolve("gemma", url="http://arg:2", model="arg-model", default_url="http://d:3", default_model="d")
            from_env = llm.resolve("gemma", default_url="http://d:3", default_model="d")
        with mock.patch.dict(os.environ, {}, clear=True):
            default = llm.resolve("gemma", default_url="http://d:3", default_model="d")
            with self.assertRaises(ValueError):
                llm.resolve("qwen")
        self.assertEqual((explicit.url, explicit.model, explicit.api_key), ("http://arg:2", "arg-model", "k"))
        self.assertEqual((from_env.url, from_env.model, from_env.api_key), ("http://env:1", "env-model", "k"))
        self.assertEqual((default.url, default.model, default.api_key), ("http://d:3", "d", None))
        self.assertEqual(explicit.public(), {"url": "http://arg:2", "model": "arg-model", "authenticated": True})

    def test_bearer_token_is_sent_only_when_configured(self):
        llm.chat_completion(llm.Endpoint(self.url, "stub-model", api_key="secret-token"), {"model": "stub-model", "messages": []})
        llm.chat_completion(llm.Endpoint(self.url, "stub-model"), {"model": "stub-model", "messages": []})
        first, second = StubHandler.seen
        self.assertEqual(first[2].get("Authorization"), "Bearer secret-token")
        self.assertNotIn("Authorization", second[2])
        self.assertEqual(first[3]["model"], "stub-model")

    def test_identity_requires_membership_not_uniqueness(self):
        self.assertTrue(llm.identity(llm.Endpoint(self.url, "stub-model"))["passed"])
        self.assertFalse(llm.identity(llm.Endpoint(self.url, "absent-model"))["passed"])

    def test_absent_llama_routes_yield_none_and_disable_the_guard(self):
        endpoint = llm.Endpoint(self.url, "stub-model")
        self.assertIsNone(llm.props(endpoint))
        self.assertIsNone(llm.health(endpoint))
        self.assertIsNone(llm.input_tokens(endpoint, {"messages": []}))
        self.assertIsNone(llm.render_prompt(endpoint, [], {}))
        self.assertIsNone(llm.tokenize(endpoint, "x"))
        self.assertIsNone(llm.context_size(None))
        llm.context_guard(None, 1024, None)
        llm.context_guard(100, 1024, 8192)
        with self.assertRaises(RuntimeError):
            llm.context_guard(8000, 1024, 8192)
        self.assertEqual(llm.context_size({"default_generation_settings": {"n_ctx": 8192}}), 8192)


if __name__ == "__main__":
    unittest.main()
