"""Local reference preparation never receives or alters grading evidence."""
import asyncio
import importlib
import time

from fastapi import HTTPException
from fastapi.testclient import TestClient
import pytest

from grader import assignment_reference, explanations
from grader.schemas import AssignmentReferenceRequest

application = importlib.import_module("grader.app")
client = TestClient(application.app)


def test_preparation_preserves_source_and_returns_only_a_draft(monkeypatch):
    source = " \nA synthetic assignment transcript.\n "
    callbacks = []
    def prepare(text, model, *, runtime_guard, cancelled):
        assert text == source and model == "synthetic-local:latest"
        assert runtime_guard is application.require_stable_explanation_runtime
        assert not cancelled()
        callbacks.append(cancelled)
        return {"reference": "A reviewed draft.", "model": model, "source_characters": len(text), "chunks": 1}
    monkeypatch.setattr(assignment_reference, "prepare_reference", prepare)
    response = client.post("/api/assignment/prepare", json={"assignment_details": source, "model": "synthetic-local:latest"})
    assert response.status_code == 200
    assert response.json() == {"reference": "A reviewed draft.", "model": "synthetic-local:latest",
                               "source_characters": len(source), "chunks": 1}
    assert callbacks[0]()  # Completed requests stop their disconnect watcher.
    assert response.headers["cache-control"] == "no-store"


@pytest.mark.parametrize("changes", [
    {"assignment_details": " \n "}, {"assignment_details": "x" * 200001},
    {"model": "https://external.example/model"}, {"text": "PRIVATE_STUDENT_TEXT"},
    {"rubric": {}}, {"scores": [1, 2]},
])
def test_invalid_or_grading_input_never_reaches_preparation(monkeypatch, changes):
    monkeypatch.setattr(assignment_reference, "prepare_reference", lambda *_args, **_kwargs: pytest.fail("Unexpected inference"))
    response = client.post("/api/assignment/prepare", json={"assignment_details": "Synthetic source", **changes})
    assert response.status_code == 422
    assert "PRIVATE_STUDENT_TEXT" not in response.text


@pytest.mark.parametrize("failure,status,message", [
    (assignment_reference.ReferenceInputError("Invalid assignment reference."), 422, "Invalid assignment reference."),
    (explanations.Unavailable("The local model is busy."), 503, "The local model is busy."),
    (RuntimeError("PRIVATE_ERROR_TEXT"), 503, "Your assignment and grades are unchanged."),
    (ValueError("PRIVATE_ERROR_TEXT"), 503, "Your assignment and grades are unchanged."),
])
def test_only_safe_preparation_errors_reach_the_page(monkeypatch, failure, status, message):
    def fail(*_args, **_kwargs):
        raise failure
    monkeypatch.setattr(assignment_reference, "prepare_reference", fail)
    response = client.post("/api/assignment/prepare", json={"assignment_details": "Synthetic source"})
    assert response.status_code == status and message in response.json()["detail"]
    assert "PRIVATE_ERROR_TEXT" not in response.text


def test_disconnect_signals_the_worker_to_stop_later_chunks(monkeypatch):
    class Disconnected:
        async def is_disconnected(self):
            return True

    def prepare(*_args, cancelled, **_kwargs):
        deadline = time.monotonic() + 2
        while not cancelled() and time.monotonic() < deadline:
            time.sleep(.01)
        assert cancelled()
        raise explanations.Unavailable("Preparation cancelled.")

    monkeypatch.setattr(assignment_reference, "prepare_reference", prepare)
    request = AssignmentReferenceRequest(assignment_details="Synthetic source")
    with pytest.raises(HTTPException) as error:
        asyncio.run(application.prepare_assignment(request, Disconnected()))
    assert error.value.status_code == 503
