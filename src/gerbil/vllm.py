"""Host-side plumbing for the vLLM provider (`--model vllm:<NAME>`).

vLLM serves an OpenAI-compatible Chat Completions API, so the provider itself
(`providers._stream_vllm`) is just the shared OpenAI streaming core pointed at
the server. Unlike ollama, gerbil does NOT start the server: a `vllm serve`
command line is model-specific (parallelism, context length, tool-call and
reasoning parsers, memory fraction) and takes minutes to load, so the user runs
it and gerbil only checks, before the first turn, that it is up and serving the
requested model.

<NAME> is the server's model id -- the `--served-model-name` if one was given,
otherwise the path or HF repo passed to `vllm serve`.

Environment:
  VLLM_BASE_URL  base URL including /v1 (default http://localhost:8000/v1)
  VLLM_API_KEY   bearer token, if the server was started with --api-key

This module is host-only and stdlib-only, like ollama.py.
"""

import json
import os
import sys
import urllib.error
import urllib.request

VLLM_DEFAULT_BASE_URL = "http://localhost:8000/v1"

_HTTP_TIMEOUT = 5.0


def is_vllm_model(model: str) -> bool:
    """True for the `vllm:<NAME>` model syntax that selects this provider."""
    return model.startswith("vllm:")


def vllm_model_name(model: str) -> str:
    """The served model id, with the `vllm:` prefix stripped (only the first,
    so an id that itself contains a colon survives)."""
    return model[len("vllm:") :] if is_vllm_model(model) else model


def vllm_base_url() -> str:
    """Base URL of the vLLM server's OpenAI API, honoring VLLM_BASE_URL.

    A bare `host:port` is normalized to an http URL, and `/v1` is appended when
    the URL has no path, so `VLLM_BASE_URL=box:8000` does the obvious thing."""
    url = os.environ.get("VLLM_BASE_URL", "").strip()
    if not url:
        return VLLM_DEFAULT_BASE_URL
    if "://" not in url:
        url = "http://" + url
    url = url.rstrip("/")
    if url.count("/") == 2:  # scheme://host[:port] with no path
        url += "/v1"
    return url


def vllm_api_key() -> str:
    """The key to send. vLLM ignores it unless started with --api-key, but the
    openai SDK insists on a non-empty one."""
    return os.environ.get("VLLM_API_KEY", "").strip() or "EMPTY"


def served_models() -> dict[str, dict]:
    """GET /models: {model id: entry}. Raises on any failure."""
    req = urllib.request.Request(
        vllm_base_url() + "/models",
        headers={"Authorization": f"Bearer {vllm_api_key()}"},
    )
    with urllib.request.urlopen(req, timeout=_HTTP_TIMEOUT) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return {m.get("id", ""): m for m in data.get("data", [])}


def max_model_len(model: str) -> int | None:
    """The server's context length for the model (vLLM reports `max_model_len`
    in /models, unlike OpenAI), or None if it can't be had."""
    try:
        entry = served_models().get(vllm_model_name(model))
    except (urllib.error.URLError, OSError, ValueError):
        return None
    limit = (entry or {}).get("max_model_len")
    return int(limit) if limit else None


def ensure_model_served(model: str) -> None:
    """Exit with a clear message unless a vLLM server is up at vllm_base_url()
    and serves the requested model."""
    name = vllm_model_name(model)
    try:
        models = served_models()
    except urllib.error.HTTPError as exc:
        sys.exit(
            f"error: vLLM server at {vllm_base_url()} answered /models with "
            f"HTTP {exc.code}." + (" Set VLLM_API_KEY?" if exc.code == 401 else "")
        )
    except (urllib.error.URLError, OSError, ValueError):
        sys.exit(
            f"error: --model {model} needs a running vLLM server, but nothing "
            f"answered at {vllm_base_url()}.\n"
            f"  start one with `vllm serve ...` (it can take a few minutes to "
            f"load), or set VLLM_BASE_URL."
        )
    if name not in models:
        available = ", ".join(sorted(models)) or "(none)"
        sys.exit(
            f"error: the vLLM server at {vllm_base_url()} is not serving "
            f"'{name}'.\n  served models: {available}"
        )
