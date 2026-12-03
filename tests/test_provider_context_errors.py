"""Context overflow is actionable without exposing raw model error text."""
import httpx
import pytest

from grader import providers


HTTP_CLIENT = httpx.Client


def call_provider(monkeypatch, response):
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: HTTP_CLIENT(
        transport=httpx.MockTransport(lambda _request: response), **kwargs))
    return providers.predict(
        {"provider": "systemone", "model": "synthetic-local", "endpoint": "http://127.0.0.1:1235/v1/systemone"},
        "Synthetic reference only.",
        {"summary": {"type": "choice", "criteria": {"a": "Present", "b": "Absent"}}})


@pytest.mark.parametrize("response", [
    httpx.Response(500, json={"error": {"code": 500, "type": "server_error", "message":
        "input (27124 tokens) is too large to process. increase the physical batch size (current batch size: 8192)"}}),
    httpx.Response(422, json={"error": "Input exceeds the complete-input token limit; nothing was graded."}),
])
def test_known_context_errors_explain_the_next_step(monkeypatch, response):
    with pytest.raises(providers.LocalInputError, match="Prepare a shorter assignment reference locally") as error:
        call_provider(monkeypatch, response)
    assert "No text was truncated or graded" in str(error.value)
    assert "server is running" not in str(error.value)


@pytest.mark.parametrize("response", [
    httpx.Response(500, json={"error": {"message": "PRIVATE_INPUT_ERROR"}}),
    httpx.Response(422, json={"error": "PRIVATE_INPUT_ERROR"}),
    httpx.Response(422, content=b"PRIVATE_INPUT_ERROR"),
    httpx.Response(500, json={"error": {"message": []}}),
    httpx.Response(500, json={"error": {"message":
        "input (27124 tokens) is too large to process. increase the physical batch size (current batch size: 8192) PRIVATE_INPUT_ERROR"}}),
])
def test_unrecognized_error_text_is_not_echoed_or_misclassified(monkeypatch, response):
    with pytest.raises(providers.LocalRuntimeError) as error:
        call_provider(monkeypatch, response)
    assert "PRIVATE_INPUT_ERROR" not in str(error.value)
    assert f"HTTP {response.status_code}" in str(error.value)


def test_busy_response_and_oversized_errors_are_bounded(monkeypatch):
    with pytest.raises(providers.LocalRuntimeError, match="busy"):
        call_provider(monkeypatch, httpx.Response(409, text="PRIVATE_INPUT_ERROR"))
    with pytest.raises(providers.LocalRuntimeError, match="size limit"):
        call_provider(monkeypatch, httpx.Response(500, content=b"x" * 32001))


def test_vega_limits_and_abstention_are_actionable(monkeypatch):
    cases = [
        ("Vega allows 256 instruction tokens and 32 tokens per rubric level; shorten the decision question or level wording. Nothing was graded.", "Shorten the criterion"),
        ("The local Vega model abstained; no grade was assigned.", "Review this criterion manually"),
    ]
    for message, expected in cases:
        with pytest.raises(providers.LocalInputError, match=expected):
            call_provider(monkeypatch, httpx.Response(422, json={"error": message}))


@pytest.mark.parametrize("message", [
    "The serialized grading context exceeds the local state size limit; nothing was graded.",
    "The serialized grading request exceeds the local byte size limit; nothing was graded.",
])
def test_known_vega_transport_size_error_is_actionable(monkeypatch, message):
    with pytest.raises(providers.LocalInputError, match="serialized grading input") as error:
        call_provider(monkeypatch, httpx.Response(413, json={"error": message}))
    assert "Shorten the assignment, rubric, guidance, or submission" in str(error.value)
    assert "No text was truncated or graded" in str(error.value)


def test_unknown_size_error_does_not_expose_server_text(monkeypatch):
    with pytest.raises(providers.LocalRuntimeError, match="HTTP 413") as error:
        call_provider(monkeypatch, httpx.Response(413, json={"error": "PRIVATE_INPUT_ERROR"}))
    assert "PRIVATE_INPUT_ERROR" not in str(error.value)
