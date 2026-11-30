"""Synthetic checks; never use a developer's license, server, or submissions."""
from copy import deepcopy
import json
import subprocess

import httpx
import pytest
from pydantic import ValidationError

from grader import apple_fm, explanations
from grader.schemas import ExplanationRequest, ExplanationSettings
from tests.test_explanations import client, issue_request

HTTP_CLIENT = httpx.Client
MESSAGES = [{"role": "system", "content": "Explain only."},
            {"role": "user", "content": "SYNTHETIC_PRIVATE_TEXT"}]
SCHEMA = {"type": "object", "properties": {"verdict": {"type": "string"}}}


@pytest.fixture
def local_cli(monkeypatch):
    seen = []
    monkeypatch.setattr(apple_fm.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(apple_fm.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(apple_fm.Path, "is_file", lambda self: True)
    def run(args, *, text=""):
        seen.append((args, text))
        if args == ["license", "--status"]:
            return 0, "Agreed to license FM1 version 1.1 on Oct 26, 2026.\n"
        assert args[0] == "count-tokens", "Never accept licenses, start servers, or generate with the CLI"
        return 0, "1234\n"
    monkeypatch.setattr(apple_fm, "_cli", run)
    return seen


def server(monkeypatch, *, content=None, override=None, health=None, models=None, raw=None, http_status=200):
    seen, options = [], []
    content = content or {"verdict": "disagree", "explanation": "The text contains relevant evidence.",
                          "evidence": ["A flood disrupts availability."]}
    def handle(request):
        assert str(request.url).startswith(apple_fm.DEFAULT_ENDPOINT + "/")
        seen.append((request.url.path, json.loads(request.content) if request.content else None))
        if request.url.path == "/health":
            return httpx.Response(200, json=health if health is not None else {
                "status": "fm serve is running", "models": [{"name": "system", "available": True}, {"name": "pcc", "available": True}]})
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": models if models is not None else [{"id": "system", "owned_by": "Apple"}]})
        assert request.url.path == "/v1/chat/completions"
        output = {"model": "system", "choices": [{"finish_reason": "stop", "message": {
            "role": "assistant", "content": json.dumps(content), "refusal": None}}], "usage": {"prompt_tokens": 1400}}
        output.update(override or {})
        return httpx.Response(http_status, content=raw) if raw is not None else httpx.Response(http_status, json=output)
    def factory(**kwargs):
        options.append(kwargs)
        return HTTP_CLIENT(transport=httpx.MockTransport(handle), **kwargs)
    monkeypatch.setattr(apple_fm.httpx, "Client", factory)
    return seen, options


@pytest.mark.parametrize("endpoint", ["http://0.0.0.0:1976", "http://192.168.1.4:1976", "https://example.com", "http://127.0.0.1:0", "http://user@localhost:1976", "http://localhost:1976/v1", "http://localhost:1976/?key=x", "http://localhost:1976/#x", "file:///tmp/socket", "http://127.0.0.1:99999"])
def test_remote_or_ambiguous_endpoint_rejected(endpoint):
    with pytest.raises(ValidationError):
        ExplanationSettings(apple_fm_endpoint=endpoint)


def test_legacy_workspace_defaults_to_auto_and_localhost_is_numeric():
    settings = ExplanationSettings.model_validate({"enabled": True, "model": "local:tag"})
    assert settings.provider == "auto" and settings.apple_fm_endpoint == apple_fm.DEFAULT_ENDPOINT
    assert ExplanationSettings(apple_fm_endpoint="http://localhost:1977/").apple_fm_endpoint == "http://127.0.0.1:1977"


@pytest.mark.parametrize("os_name", ["Windows", "Linux"])
def test_unsupported_platform_does_not_execute_or_connect(monkeypatch, os_name):
    monkeypatch.setattr(apple_fm.platform, "system", lambda: os_name)
    monkeypatch.setattr(apple_fm, "_cli", lambda *a, **k: pytest.fail("No CLI on this platform"))
    monkeypatch.setattr(apple_fm, "_client", lambda: pytest.fail("No server request on this platform"))
    assert apple_fm.status()["ready"] is False
    assert client.get("/api/defaults").json()["apple_fm_supported"] is False


def test_compatible_mac_exposes_capability_without_accepting_license(local_cli):
    assert client.get("/api/defaults").json()["apple_fm_supported"] is True
    assert local_cli == []


@pytest.mark.parametrize("code,output", [(0, "Not agreed"), (1, "Agreed to license FM1 version 1.1 on today."), (0, ""), (0, "FM1 version 1.1")])
def test_missing_license_never_connects_or_accepts(local_cli, monkeypatch, code, output):
    commands = []
    def cli(args, **kwargs):
        commands.append(args)
        return code, output
    monkeypatch.setattr(apple_fm, "_cli", cli)
    monkeypatch.setattr(apple_fm, "_client", lambda: pytest.fail("Unaccepted license must prevent server use"))
    assert apple_fm.status()["ready"] is False
    with pytest.raises(apple_fm.Unavailable, match="terms"):
        apple_fm.generate(MESSAGES, SCHEMA)
    assert commands == [["license", "--status"]] * 2


def test_cli_carries_text_only_in_stdin_and_suppresses_diagnostics(monkeypatch):
    def run(args, **kwargs):
        assert "SYNTHETIC_PRIVATE_TEXT" not in repr(args)
        assert kwargs["input"] == b"SYNTHETIC_PRIVATE_TEXT"
        assert kwargs["stdout"] == kwargs["stderr"] == subprocess.PIPE
        assert "shell" not in kwargs and "HOME" not in kwargs["env"]
        raise subprocess.TimeoutExpired(args, 15, output=b"SYNTHETIC_PRIVATE_TEXT")
    monkeypatch.setattr(apple_fm.subprocess, "run", run)
    with pytest.raises(apple_fm.Unavailable) as error:
        apple_fm._cli(["count-tokens", "--quiet"], text="SYNTHETIC_PRIVATE_TEXT")
    assert "PRIVATE" not in str(error.value)


def test_existing_system_server_is_reused_even_if_pcc_is_available(local_cli, monkeypatch):
    seen, options = server(monkeypatch)
    assert apple_fm.status()["ready"] is True
    model, content = apple_fm.generate(MESSAGES, SCHEMA)
    assert model == apple_fm.MODEL_NAME and json.loads(content)["verdict"] == "disagree"
    chat = seen[-1][1]
    assert chat["model"] == "system" and chat["messages"] == MESSAGES
    assert chat["stream"] is False and chat["response_format"]["json_schema"]["schema"] == apple_fm._response_schema(SCHEMA, None)
    assert all(option["trust_env"] is False and option["follow_redirects"] is False for option in options)
    assert all(payload is None for path, payload in seen if path != "/v1/chat/completions")
    assert local_cli[-1][1].startswith(MESSAGES[1]["content"])
    assert json.dumps(apple_fm._response_schema(SCHEMA, None)) in local_cli[-1][1]


def test_apple_schema_preserves_constraints_and_uses_exact_evidence():
    original = explanations.DisagreementContent.model_json_schema()
    before = deepcopy(original)
    text = "First exact sentence.\nA second sentence! " + "x" * 801
    wire = apple_fm._response_schema(original, text)
    assert original == before
    assert "title" not in wire["properties"]["explanation"]
    assert wire["properties"]["explanation"]["maxLength"] == 3000
    assert wire["properties"]["evidence"]["items"]["enum"] == ["First exact sentence.", "A second sentence!"]
    assert wire["properties"]["evidence"]["maxItems"] == 4


@pytest.mark.parametrize("health,models", [
    ({"status": "other", "models": [{"name": "system", "available": True}]}, None),
    ({"status": "fm serve is running", "models": [{"name": "pcc", "available": True}]}, None),
    ({"status": "fm serve is running", "models": [{"name": "system", "available": False}]}, None),
    (None, [{"id": "system", "owned_by": "custom"}]),
])
def test_server_or_model_mismatch_prevents_generation(local_cli, monkeypatch, health, models):
    seen, _ = server(monkeypatch, health=health, models=models)
    assert apple_fm.status()["ready"] is False
    with pytest.raises(apple_fm.Unavailable):
        apple_fm.generate(MESSAGES, SCHEMA)
    assert all(path != "/v1/chat/completions" for path, _ in seen)


@pytest.mark.parametrize("count", ["6001", "", "-1", "0", "not a count"])
def test_oversized_or_unknown_count_never_sends_text_to_server(local_cli, monkeypatch, count):
    original = apple_fm._cli
    monkeypatch.setattr(apple_fm, "_cli", lambda args, **kw: (0, count) if args[0] == "count-tokens" else original(args, **kw))
    monkeypatch.setattr(apple_fm, "_client", lambda: pytest.fail("No inference after invalid token budget"))
    with pytest.raises(apple_fm.Unavailable):
        apple_fm.generate(MESSAGES, SCHEMA)


@pytest.mark.parametrize("override", [{"model": "pcc"}, {"truncated": True}, {"choices": []}, {"usage": {}}, {"usage": {"prompt_tokens": True}}, {"usage": {"prompt_tokens": 8192}}, {"choices": [{"finish_reason": "length"}]}, {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "{}", "tool_calls": [{}]}}]}])
def test_incomplete_or_nonlocal_generation_is_rejected(local_cli, monkeypatch, override):
    server(monkeypatch, override=override)
    with pytest.raises(apple_fm.Unavailable):
        apple_fm.generate(MESSAGES, SCHEMA)


@pytest.mark.parametrize("raw,http_status", [(b"SYNTHETIC_PRIVATE_TEXT", 500), (b"SYNTHETIC_PRIVATE_TEXT", 200), (b"x" * 256001, 200)])
def test_http_errors_are_bounded_and_do_not_echo(local_cli, monkeypatch, raw, http_status):
    server(monkeypatch, raw=raw, http_status=http_status)
    with pytest.raises(apple_fm.Unavailable) as error:
        apple_fm.generate(MESSAGES, SCHEMA)
    assert "PRIVATE" not in str(error.value)


@pytest.mark.parametrize("provider", ["auto", "apple_fm"])
def test_explanation_uses_fm_and_keeps_every_original_score(local_cli, monkeypatch, provider):
    body, comparison = issue_request(monkeypatch, selections=["full", "some", "full", "some"])
    body["settings"] = {"provider": provider}
    before = deepcopy(comparison)
    seen, _ = server(monkeypatch, content={"best_fit_level_id": "some", "explanation": "The excerpt supports partial credit.", "evidence": ["A flood disrupts availability."]})
    monkeypatch.setattr(explanations, "_ollama_content", lambda *a: pytest.fail("No Ollama when Apple is selected"))
    result = explanations.explain(ExplanationRequest.model_validate(body), runtime_guard=lambda: pytest.fail("Ollama transitions must not block Apple"))
    assert result["status"] == "ok" and result["provider"] == "apple_fm"
    assert result["best_fit_level"]["level_id"] == "some" and result["advisory_only"] is True
    assert comparison == before
    assert seen[-1][1]["model"] == "system"
    context = json.loads(seen[-1][1]["messages"][1]["content"])
    assert "original_model_decisions" not in context and "agreed_decision" not in context
    assert context["submission_text"] == body["text"]


def test_auto_uses_ollama_before_inference_if_fm_unavailable(monkeypatch):
    body, _ = issue_request(monkeypatch)
    monkeypatch.setattr(apple_fm, "status", lambda *a: {"ready": False})
    monkeypatch.setattr(apple_fm, "generate", lambda *a, **k: pytest.fail("No Apple generation without readiness"))
    monkeypatch.setattr(explanations, "_ollama_content", lambda *a: ("local:tag", json.dumps({"verdict": "uncertain", "explanation": "Needs review.", "evidence": []})))
    assert explanations.explain(ExplanationRequest.model_validate(body))["provider"] == "ollama"


def test_generation_failure_does_not_switch_to_ollama(local_cli, monkeypatch):
    body, _ = issue_request(monkeypatch)
    server(monkeypatch, override={"model": "pcc"})
    monkeypatch.setattr(explanations, "_ollama_content", lambda *a: pytest.fail("No silent provider switch after inference"))
    result = client.post("/api/explain", json=body).json()
    assert result["status"] == "unavailable" and not explanations._LOCK.locked()


def test_fm_explanation_quotes_still_require_exact_evidence(local_cli, monkeypatch):
    body, _ = issue_request(monkeypatch)
    server(monkeypatch, content={"best_fit_level_id": "some", "explanation": "A generated claim.", "evidence": ["Fabricated evidence"]})
    result = client.post("/api/explain", json=body).json()
    assert result["status"] == "unavailable" and "quote" in result["message"]


def test_status_endpoint_accepts_settings_only(local_cli, monkeypatch):
    seen, _ = server(monkeypatch)
    assert client.post("/api/explanation/check", json={}).json()["ready"] is True
    response = client.post("/api/explanation/check", json={"text": "SYNTHETIC_PRIVATE_TEXT"})
    assert response.status_code == 422 and "PRIVATE" not in response.text
    assert [path for path, _ in seen] == ["/health", "/v1/models"]


@pytest.mark.parametrize("level,verdict", [("some", "agree"), ("full", "disagree"), (None, "uncertain")])
def test_agreement_verdict_compares_independent_level_ids(local_cli, monkeypatch, level, verdict):
    body, comparison = issue_request(monkeypatch)
    before = deepcopy(comparison)
    seen, _ = server(monkeypatch, content={"best_fit_level_id": level,
        "explanation": "An independent review of the criterion.", "evidence": []})
    result = client.post("/api/explain", json=body).json()
    assert result["status"] == "ok" and result["verdict"] == verdict
    assert comparison == before and "best_fit_level" not in result
    context = json.loads(seen[-1][1]["messages"][1]["content"])
    assert "agreed_decision" not in context and "original_model_decisions" not in context


def test_native_guardrail_refusal_is_visible_without_changing_scores(local_cli, monkeypatch):
    body, comparison = issue_request(monkeypatch)
    before = deepcopy(comparison)
    server(monkeypatch, raw=json.dumps({"error": {"message": "The model's safety guardrails were triggered."}}).encode(), http_status=500)
    result = client.post("/api/explain", json=body).json()
    assert result["status"] == "unavailable" and "safety guardrails" in result["message"]
    assert comparison == before
