"""Unit tests for the vLLM provider plumbing.

Mostly pure, no server needed: provider detection, model-name and base-URL
handling, pricing, and the reasoning round trip through the shared OpenAI
streaming core (streamed `reasoning` deltas become a `reasoning` part, which is
sent back as the assistant message's `reasoning` field -- for vLLM only). If a
vLLM server is reachable at VLLM_BASE_URL, a live smoke section also runs one
short completion against the first model it serves; otherwise it is skipped.

Run: uv run python tests/test_vllm.py
"""

import os
import types

from gerbil.agent import _run_turn
from gerbil.pricing import model_pricing
from gerbil.providers import detect_provider
from gerbil.view import PrintView
from gerbil.vllm import is_vllm_model, vllm_base_url, vllm_model_name


def check(label: str, ok: bool, detail: str = "") -> None:
    mark = "PASS" if ok else "FAIL"
    print(f"[{mark}] {label}" + (f" -- {detail}" if detail and not ok else ""))
    if not ok:
        raise SystemExit(f"test failed: {label}\n{detail}")


def test_detect_provider() -> None:
    check("vllm: prefix -> vllm", detect_provider("vllm:Goedel-Prover-V3") == "vllm")
    check("repo-id name still vllm", detect_provider("vllm:org/model") == "vllm")
    check("ollama still ollama", detect_provider("ollama:qwen2.5-coder") == "ollama")
    check("claude still anthropic", detect_provider("claude-opus-4-7") == "anthropic")


def test_model_name() -> None:
    check("is_vllm_model true", is_vllm_model("vllm:foo"))
    check("is_vllm_model false", not is_vllm_model("ollama:foo"))
    check("strip prefix", vllm_model_name("vllm:org/model") == "org/model")
    check("only first prefix", vllm_model_name("vllm:a:b") == "a:b")


def test_base_url() -> None:
    saved = os.environ.get("VLLM_BASE_URL")
    try:
        os.environ.pop("VLLM_BASE_URL", None)
        check("default", vllm_base_url() == "http://localhost:8000/v1")
        os.environ["VLLM_BASE_URL"] = "http://box:9000/v1/"
        check("full url, slash trimmed", vllm_base_url() == "http://box:9000/v1")
        os.environ["VLLM_BASE_URL"] = "box:9000"
        check("bare host:port -> /v1", vllm_base_url() == "http://box:9000/v1")
        os.environ["VLLM_BASE_URL"] = "https://gw.example/vllm/v1"
        check("path kept", vllm_base_url() == "https://gw.example/vllm/v1")
    finally:
        if saved is None:
            os.environ.pop("VLLM_BASE_URL", None)
        else:
            os.environ["VLLM_BASE_URL"] = saved


def test_pricing() -> None:
    check("vllm is free", model_pricing("vllm:anything") == (0.0, 0.0))


def _fake_client(chunks, seen):
    def create(**kwargs):
        seen.update(kwargs)
        yield from chunks
    return types.SimpleNamespace(chat=types.SimpleNamespace(
        completions=types.SimpleNamespace(create=create)))


def _chunk(finish=None, **delta):
    d = dict(content=None, tool_calls=None)
    d.update(delta)
    return types.SimpleNamespace(
        choices=[types.SimpleNamespace(delta=types.SimpleNamespace(**d),
                                       finish_reason=finish)],
        usage=None,
    )


def test_reasoning_round_trip() -> None:
    """Reasoning streams out as ReasoningDelta, lands in a `reasoning` part
    ahead of the text and tool call, stays out of the turn's text, and is sent
    back on the next request's assistant message."""
    from gerbil import providers

    call = types.SimpleNamespace(index=0, id="call_1", function=types.SimpleNamespace(
        name="bash", arguments='{"command": "lake build"}'))
    chunks = [
        _chunk(reasoning="Let me "),
        _chunk(reasoning="build first."),
        _chunk(content="Building."),
        _chunk(tool_calls=[call], finish="tool_calls"),
    ]
    seen: dict = {}
    real = providers._stream_openai_chat

    def run(messages, reasoning=True):
        seen.clear()
        return list(real(_fake_client(chunks, seen), "m", "sys", messages, [],
                         reasoning=reasoning))

    kinds = [type(e).__name__ for e in run([{"role": "user", "content": "go"}])]
    check("reasoning events first",
          kinds == ["ReasoningDelta", "ReasoningDelta", "TextDelta", "ToolCall",
                    "_ToolMeta", "Done"], str(kinds))

    # Through the agent's turn assembly, with the stream stubbed to the vLLM path.
    orig = providers._stream_vllm
    providers._stream_vllm = lambda model, system, messages, tools: real(
        _fake_client(chunks, seen), "m", system, messages, tools, reasoning=True)
    try:
        import io
        import contextlib
        with contextlib.redirect_stdout(io.StringIO()):
            parts, tool_calls, text, _ = _run_turn(
                "vllm:m", "sys", [{"role": "user", "content": "go"}], [], None,
                view=PrintView())
    finally:
        providers._stream_vllm = orig
    check("parts order", [p["type"] for p in parts] == ["reasoning", "text", "tool_call"],
          str(parts))
    check("reasoning text joined", parts[0]["text"] == "Let me build first.")
    check("text excludes reasoning", text == "Building.", repr(text))
    check("tool call parsed", tool_calls[0]["args"] == {"command": "lake build"})

    history = [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": [dict(p, id="call_1") if p["type"] == "tool_call"
                                          else p for p in parts]},
        {"role": "user", "content": [{"type": "tool_result", "tool_call_id": "call_1",
                                      "tool_name": "bash", "content": "ok"}]},
    ]
    run(history)
    sent = [m for m in seen["messages"] if m["role"] == "assistant"][0]
    check("reasoning sent back", sent.get("reasoning") == "Let me build first.", str(sent))
    check("content unchanged", sent.get("content") == "Building.", str(sent))

    run(history, reasoning=False)
    sent = [m for m in seen["messages"] if m["role"] == "assistant"][0]
    check("not sent for other providers", "reasoning" not in sent, str(sent))
    kinds = [type(e).__name__ for e in run([{"role": "user", "content": "go"}],
                                           reasoning=False)]
    check("not streamed for other providers", "ReasoningDelta" not in kinds, str(kinds))


def test_live_smoke() -> None:
    """One short completion against a live server, if there is one."""
    from gerbil.vllm import served_models

    try:
        models = served_models()
    except Exception:
        print(f"[SKIP] live smoke: no vLLM server at {vllm_base_url()}")
        return
    if not models:
        print("[SKIP] live smoke: server up but serving no models")
        return
    from gerbil.providers import Done, ReasoningDelta, TextDelta, get_context_window, stream

    model = "vllm:" + sorted(models)[0]
    window = get_context_window(model)
    check(f"context window from server ({window})", bool(window))
    text, thought, done = "", "", None
    for ev in stream(model, "You are terse.",
                     [{"role": "user", "content": "Reply with just the word: ok"}], []):
        if isinstance(ev, TextDelta):
            text += ev.text
        elif isinstance(ev, ReasoningDelta):
            thought += ev.text
        elif isinstance(ev, Done):
            done = ev
    check(f"live stream completed ({model})", done is not None)
    print(f"       reply={text.strip()[:60]!r}  reasoning={len(thought)} chars  "
          f"usage=in {done.usage.input_tokens} / out {done.usage.output_tokens}")


def main() -> None:
    test_detect_provider()
    test_model_name()
    test_base_url()
    test_pricing()
    test_reasoning_round_trip()
    test_live_smoke()
    print("\nAll vllm tests passed.")


if __name__ == "__main__":
    main()
