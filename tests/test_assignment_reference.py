"""Only synthetic source material and mocked local model calls."""
import json
import threading

import httpx
import pytest

from grader import assignment_reference as reference
from grader import explanations

HTTP_CLIENT = httpx.Client
MODEL = "synthetic-local:latest"


def mock_local(monkeypatch, *, chat=None, metadata=None, model=MODEL, version="0.40.19", status=None):
    seen, options = [], []
    def handle(request):
        body = json.loads(request.content) if request.content else None
        seen.append((request.url.path, body))
        assert str(request.url).startswith("http://127.0.0.1:11435/api/")
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": version})
        if request.url.path == "/api/status":
            return httpx.Response(200, json=status if status is not None else {"cloud": {"disabled": True}})
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": model}]})
        if request.url.path == "/api/show":
            return httpx.Response(200, json=metadata or {
                "details": {"format": "gguf"}, "capabilities": ["completion"],
                "model_info": {"qwen.context_length": 32768},
            })
        assert request.url.path == "/api/chat", "No download, cloud, or other endpoints"
        output = {"model": model, "done": True, "done_reason": "stop", "prompt_eval_count": 500,
                  "message": {"role": "assistant", "content": json.dumps({"reference": "A factual reference."}),
                              "thinking": "PRIVATE_REASONING"}}
        if chat is not None:
            output.update(chat(body))
        return httpx.Response(200, json=output)
    def factory(**kwargs):
        options.append(kwargs)
        return HTTP_CLIENT(transport=httpx.MockTransport(handle), **kwargs)
    monkeypatch.setattr(reference.httpx, "Client", factory)
    return seen, options


def test_unreviewed_ollama_never_receives_the_assignment(monkeypatch):
    seen, _ = mock_local(monkeypatch, version="0.40.22+custom")
    with pytest.raises(explanations.Unavailable, match="reviewed local Ollama"):
        reference.prepare_reference("A synthetic assignment", MODEL)
    assert seen == [("/api/version", None)]


@pytest.mark.parametrize("status", [{}, {"cloud": {"disabled": False}}])
def test_reference_requires_explicit_cloud_off_before_content(monkeypatch, status):
    seen, _ = mock_local(monkeypatch, status=status)
    with pytest.raises(explanations.Unavailable, match="cloud access disabled"):
        reference.prepare_reference("A synthetic assignment", MODEL)
    assert seen == [("/api/version", None), ("/api/status", None)]
    assert not explanations._LOCK.locked()


def chats(seen):
    return [body for path, body in seen if path == "/api/chat"]


@pytest.mark.parametrize("source", [
    " x\n\t" * 10000 + "END",
    "😀树木é\\\"\r\n" * 10000 + "END",
    "a" * 200000,
])
def test_chunking_is_lossless_and_respects_json_byte_budget(source):
    pieces = reference._split_source(source, 12000)
    assert "".join(pieces) == source
    assert all(0 < reference._json_bytes(piece) <= 12000 for piece in pieces)


def test_single_source_preserved_and_only_local_no_truncation_calls(monkeypatch, capsys, caplog):
    seen, options = mock_local(monkeypatch)
    source = "  Required: compare two approaches.\nExample: this claim is disputed.\n "
    guards = []
    def guard():
        assert explanations._LOCK.locked()
        guards.append(True)
    result = reference.prepare_reference(source, MODEL, runtime_guard=guard)
    assert result == {"reference": "A factual reference.", "model": MODEL,
                      "source_characters": len(source), "chunks": 1}
    assert guards == [True] and not explanations._LOCK.locked()
    calls = chats(seen)
    assert len(calls) == 1
    call = calls[0]
    assert json.loads(call["messages"][1]["content"])["source_parts"] == [source]
    assert call["stream"] is call["think"] is call["truncate"] is call["shift"] is False
    assert call["keep_alive"] == 0
    assert call["options"] == {"num_ctx": 32768, "num_predict": 2048, "temperature": 0}
    assert options[0]["trust_env"] is options[0]["follow_redirects"] is False
    assert "PRIVATE_REASONING" not in json.dumps(result)
    captured = capsys.readouterr()
    assert source not in captured.out + captured.err + caplog.text


def test_hierarchical_merge_covers_every_source_character_in_order(monkeypatch):
    def chat(body):
        material = json.loads(body["messages"][1]["content"])
        text = "r" * (1700 if material["max_characters"] == 1800 else 3900)
        return {"message": {"role": "assistant", "content": json.dumps({"reference": text})}}
    seen, _ = mock_local(monkeypatch, chat=chat)
    source = "😀" * 199_999 + "Z"
    result = reference.prepare_reference(source, MODEL)
    calls = chats(seen)
    inputs = [json.loads(call["messages"][1]["content"]) for call in calls]
    extracts = [item for item in inputs if item["task"].startswith("Extract")]
    assert "".join(item["source_parts"][0] for item in extracts) == source
    assert len(extracts) == result["chunks"] > 1
    assert len(calls) > len(extracts) + 1, "More than one merge level was exercised"
    assert all(reference._json_bytes(item["source_parts"]) <= 12000 for item in inputs)
    assert len(result["reference"]) == 3900
    assert result["source_characters"] == 200000


@pytest.mark.parametrize("overrides", [
    {"model": "other"}, {"done": False}, {"done_reason": "length"}, {"truncated": True},
    {"prompt_eval_count": 0}, {"prompt_eval_count": True}, {"prompt_eval_count": 32768},
    {"message": {"role": "assistant", "content": '{"reference":"ok"}', "tool_calls": [{"name": "tool"}]}},
    {"message": {"role": "user", "content": '{"reference":"ok"}'}},
    {"message": {"role": "assistant", "content": '{"reference":" "}'}},
    {"message": {"role": "assistant", "content": json.dumps({"reference": "x" * 4001})}},
    {"message": {"role": "assistant", "content": json.dumps({"reference": "😀" * 2000})}},
    {"message": {"role": "assistant", "content": json.dumps({"reference": "x\0y"})}},
    {"message": {"role": "assistant", "content": '{"reference":"ok","points":10}'}},
])
def test_incomplete_invalid_and_oversized_output_never_returns_partial_draft(monkeypatch, overrides):
    mock_local(monkeypatch, chat=lambda _: overrides)
    with pytest.raises(explanations.Unavailable):
        reference.prepare_reference("Synthetic source.", MODEL)
    assert not explanations._LOCK.locked()


def test_late_chunk_failure_discards_partial_work(monkeypatch):
    calls = 0
    def chat(_):
        nonlocal calls
        calls += 1
        return {"done_reason": "length"} if calls == 2 else {}
    seen, _ = mock_local(monkeypatch, chat=chat)
    with pytest.raises(explanations.Unavailable, match="No partial draft"):
        reference.prepare_reference("Synthetic source.\n" * 3000, MODEL)
    assert len(chats(seen)) == 2
    assert not explanations._LOCK.locked()


def test_small_verified_context_uses_smaller_chunks(monkeypatch):
    seen, _ = mock_local(monkeypatch, metadata={"details": {"format": "gguf"},
        "capabilities": ["completion"], "model_info": {"local.context_length": 8192}})
    result = reference.prepare_reference("reference sentence.\n" * 1000, MODEL)
    assert result["chunks"] > 1
    for body in chats(seen):
        assert body["options"]["num_ctx"] == 8192
        assert reference._json_bytes(json.loads(body["messages"][1]["content"])["source_parts"]) <= 4096


@pytest.mark.parametrize("metadata", [
    {"remote_host": "https://external.example", "details": {"format": "gguf"}},
    {"details": {"format": "gguf"}, "capabilities": ["completion"], "model_info": {"local.context_length": 4096}},
])
def test_cloud_and_insufficient_context_are_rejected_before_source_is_sent(monkeypatch, metadata):
    seen, _ = mock_local(monkeypatch, metadata=metadata)
    with pytest.raises(explanations.Unavailable):
        reference.prepare_reference("PRIVATE_SOURCE", MODEL)
    assert not chats(seen)
    assert "PRIVATE_SOURCE" not in json.dumps(seen)


@pytest.mark.parametrize("source", [None, "", " \n", "x" * 200001, "x\0y", "x\ud800"])
def test_invalid_source_is_rejected_without_any_model_request(monkeypatch, source):
    monkeypatch.setattr(reference.httpx, "Client", lambda **_: pytest.fail("No model calls"))
    with pytest.raises(reference.ReferenceInputError):
        reference.prepare_reference(source, MODEL)


def test_busy_guard_and_cancellation_release_shared_lock(monkeypatch):
    monkeypatch.setattr(reference.httpx, "Client", lambda **_: pytest.fail("No model calls"))
    with explanations._LOCK:
        with pytest.raises(explanations.Unavailable, match="busy"):
            reference.prepare_reference("source", MODEL)
    def unavailable():
        assert explanations._LOCK.locked()
        raise explanations.Unavailable("Server transitioning")
    with pytest.raises(explanations.Unavailable, match="transitioning"):
        reference.prepare_reference("source", MODEL, runtime_guard=unavailable)
    assert not explanations._LOCK.locked()
    with pytest.raises(explanations.Unavailable, match="cancelled"):
        reference.prepare_reference("source", MODEL, cancelled=lambda: True)
    assert not explanations._LOCK.locked()


def test_cancel_between_chunks_stops_further_inference(monkeypatch):
    cancelled = threading.Event()
    def chat(_):
        cancelled.set()
        return {}
    seen, _ = mock_local(monkeypatch, chat=chat)
    with pytest.raises(explanations.Unavailable, match="cancelled"):
        reference.prepare_reference("Synthetic source.\n" * 3000, MODEL, cancelled=cancelled.is_set)
    assert len(chats(seen)) == 1
    assert not explanations._LOCK.locked()


def test_unexpected_failures_do_not_echo_source(monkeypatch):
    def broken(**_):
        raise ValueError("PRIVATE_SOURCE_EXCEPTION")
    monkeypatch.setattr(reference.httpx, "Client", broken)
    with pytest.raises(explanations.Unavailable) as caught:
        reference.prepare_reference("PRIVATE_SOURCE", MODEL)
    assert "PRIVATE" not in str(caught.value)
    assert not explanations._LOCK.locked()
