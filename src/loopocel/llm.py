"""One HTTP client for every model call in the experiments.

The runtimes talk to an OpenAI-style chat-completions server over plain HTTP.
The authors' runs used llama.cpp's ``llama-server``; any server that offers the
same routes and accepts the recorded request parameters can be substituted by
pointing an endpoint at it.

An :class:`Endpoint` is resolved per provider name (``gemma``, ``qwen``) in this
order: explicit arguments (the runtimes' command-line flags), then the
environment variables ``LOOPOCEL_ENDPOINT_<PROVIDER>``,
``LOOPOCEL_MODEL_<PROVIDER>`` and ``LOOPOCEL_API_KEY`` (provider name in upper
case), then the loopback defaults recorded in each study. When an API key is
set it is sent as a bearer token and never written to any output file.

Required routes: ``GET /v1/models`` (the expected model identifier must be
listed) and ``POST /v1/chat/completions``. Optional llama.cpp routes measure
the uncompressed prompt before a call (``/props`` for the context size,
``/apply-template`` and ``/tokenize``, ``/v1/chat/completions/input_tokens``);
when the server does not offer them the runtimes record ``null`` instead and
skip the context-size guard. Every generation request and response is captured
unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

DEFAULT_TIMEOUT = 75
ABSENT_ROUTE = (404, 405, 501)


@dataclass(frozen=True)
class Endpoint:
    url: str
    model: str
    api_key: str | None = None
    timeout: float = DEFAULT_TIMEOUT

    def public(self) -> dict:
        """What may be written to protocols and receipts: never the key."""
        return {"url": self.url, "model": self.model, "authenticated": bool(self.api_key)}


def http(url: str, path: str, body=None, api_key: str | None = None, timeout: float = DEFAULT_TIMEOUT):
    """POST ``body`` (or GET when ``body`` is None) and return ``(parsed_json, raw_bytes)``."""
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = None if body is None else json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode()
    request = Request(url.rstrip("/") + path, data=data, headers=headers)
    with build_opener(ProxyHandler({})).open(request, timeout=timeout) as response:
        raw = response.read()
    return json.loads(raw), raw


def optional(endpoint: Endpoint, path: str, body=None):
    """Call a route the server may not offer; ``None`` when it answers 404, 405 or 501."""
    try:
        return http(endpoint.url, path, body, endpoint.api_key, endpoint.timeout)[0]
    except HTTPError as exc:
        if exc.code in ABSENT_ROUTE:
            return None
        raise


def resolve(provider: str, url: str | None = None, model: str | None = None, api_key: str | None = None,
            default_url: str | None = None, default_model: str | None = None,
            timeout: float | None = None) -> Endpoint:
    """Explicit arguments, then ``LOOPOCEL_*`` environment variables, then the study defaults.

    ``timeout`` falls back to the module-level ``DEFAULT_TIMEOUT`` at call time, so a
    runtime may raise it for a whole process before resolving its endpoints.
    """
    key = provider.upper().replace("-", "_")
    url = url or os.environ.get(f"LOOPOCEL_ENDPOINT_{key}") or default_url
    model = model or os.environ.get(f"LOOPOCEL_MODEL_{key}") or default_model
    api_key = api_key or os.environ.get("LOOPOCEL_API_KEY") or None
    if not url or not model:
        raise ValueError(f"No endpoint URL or model identifier for provider {provider!r}")
    return Endpoint(url, model, api_key, DEFAULT_TIMEOUT if timeout is None else timeout)


def models(endpoint: Endpoint) -> dict:
    return http(endpoint.url, "/v1/models", api_key=endpoint.api_key, timeout=endpoint.timeout)[0]


def identity(endpoint: Endpoint) -> dict:
    """The expected model identifier must be among the served models; nothing is substituted."""
    listing = models(endpoint)
    ids = [row["id"] for row in listing.get("data", [])]
    return {"endpoint": endpoint.url, "expected": endpoint.model, "model_ids": ids,
            "passed": endpoint.model in ids, "listing": listing}


def health(endpoint: Endpoint):
    return optional(endpoint, "/health")


def props(endpoint: Endpoint):
    return optional(endpoint, "/props")


def context_size(server_props) -> int | None:
    try:
        return int(server_props["default_generation_settings"]["n_ctx"])
    except (KeyError, TypeError, ValueError):
        return None


def render_prompt(endpoint: Endpoint, messages, chat_template_kwargs) -> str | None:
    rendered = optional(endpoint, "/apply-template", {"messages": messages, "add_generation_prompt": True,
                                                       "chat_template_kwargs": chat_template_kwargs})
    return None if rendered is None else rendered["prompt"]


def tokenize(endpoint: Endpoint, text: str) -> list | None:
    tokens = optional(endpoint, "/tokenize", {"content": text, "add_special": False})
    return None if tokens is None else tokens["tokens"]


def input_tokens(endpoint: Endpoint, body) -> int | None:
    counted = optional(endpoint, "/v1/chat/completions/input_tokens", body)
    return None if counted is None else int(counted["input_tokens"])


def chat_completion(endpoint: Endpoint, body):
    """The generation call; returns ``(parsed_json, raw_bytes)`` exactly as received."""
    return http(endpoint.url, "/v1/chat/completions", body, endpoint.api_key, endpoint.timeout)


def context_guard(prompt_tokens: int | None, reserved_output: int, n_ctx: int | None) -> None:
    """Refuse a call whose uncompressed prompt cannot fit; a no-op when either count is unknown."""
    if prompt_tokens is not None and n_ctx is not None and prompt_tokens + reserved_output > n_ctx:
        raise RuntimeError(f"Uncompressed input exceeds context: {prompt_tokens}+{reserved_output}>{n_ctx}")
