"""Synthetic checks for assignment-only RAM reuse and clearing across workers."""
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from threading import Event

from fastapi.testclient import TestClient
import pytest

from grader import assignment_cache, startlux_cache
from grader.app import app
from grader.schemas import Rubric


@pytest.fixture(autouse=True)
def clean_cache(monkeypatch):
    monkeypatch.setattr(startlux_cache, "status", lambda **kwargs: None)
    assignment_cache.clear()
    yield
    assignment_cache.clear()


def rubric():
    return Rubric.model_validate({
        "title": "Lab", "instructions": "Explain the result.",
        "criteria": [{"id": "result", "name": "Result", "description": "Report an observation.",
                      "levels": [{"id": "yes", "label": "Present", "points": 1},
                                 {"id": "no", "label": "Absent", "points": 0}]}],
    })


def test_equivalent_assignment_reuses_reference_index_and_rubric_edits_evict():
    original = rubric()
    def material(details="Long reference\n", guide="Policy", mode="text", scale=original):
        return assignment_cache.for_assignment(details, scale, guide, mode)

    first = material()
    assert material(scale=rubric()) is first
    assert first.source_index() is first.source_index()
    for key in ({"details": "Long reference\r\n"}, {"guide": "New policy"}, {"mode": "code"}):
        assert material(**key) is not first
        first = material()
    original.criteria[0].levels[0].description = "Give one measured value."
    assert material() is not first


def test_clear_from_ui_during_compare_does_not_reinsert_old_assignment():
    client = TestClient(app)
    original = rubric()
    cached = assignment_cache.for_assignment("Instructor reference", original, "", "text")
    started, resume = Event(), Event()

    def worker():
        started.set()
        assert resume.wait(timeout=5)
        detached = assignment_cache.for_assignment("Instructor reference", original, "", "text")
        assert detached is not cached
        return detached.source_index()

    with assignment_cache.request_scope(), ThreadPoolExecutor() as pool:
        future = pool.submit(copy_context().run, worker)
        assert started.wait(timeout=5)
        assert client.get("/api/assignment-cache").json() == {"populated": True}
        clear = client.post("/api/assignment-cache/clear", json={})
        assert clear.json() == {"populated": False} and clear.headers["cache-control"] == "no-store"
        resume.set()
        assert future.result()[0] == ("Instructor reference",)
    assert client.get("/api/assignment-cache").json() == {"populated": False}


def test_cross_origin_cannot_clear_assignment():
    client = TestClient(app)
    assignment_cache.for_assignment("Private instructor reference", rubric(), "policy", "text")
    response = client.post("/api/assignment-cache/clear", headers={"Origin": "http://other.invalid"}, json={})
    assert response.status_code == 403
    assert client.get("/api/assignment-cache").json() == {"populated": True}
