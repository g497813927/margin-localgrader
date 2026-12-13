"""Only synthetic instructor material and mock StartLux traffic are used here."""
import json

from fastapi.testclient import TestClient
import httpx
import pytest

from grader import assignment_cache, harness, providers, startlux_cache as cache
from grader.app import app
from grader.schemas import GradeRequest


def metadata(generation=3, populated=True):
    return {"protocol": cache.PROTOCOL, "model": cache.MODEL, "revision": cache.REVISION,
            "generation": generation, "populated": populated}


def mocked_runtime(monkeypatch, replies):
    sent = []

    def handle(request):
        sent.append(request)
        return replies[len(sent) - 1]

    monkeypatch.setattr(cache, "_client", lambda: httpx.Client(transport=httpx.MockTransport(handle)))
    return sent


def request_for(text):
    return GradeRequest.model_validate({
        "settings": {"provider": "systemone", "model": "StartLux-Decision-v1-4B-Q8_0",
                     "endpoint": cache.DECISION_ENDPOINT},
        "assignment_details": "Synthetic lab assignment.", "grading_guidance": "Apply this policy.",
        "rubric": {"title": "Lab", "criteria": [{"id": "c1", "name": "Reason",
                "description": "Give one reason.", "levels": [
                {"id": "yes", "label": "Given", "points": 2}, {"id": "no", "label": "Absent", "points": 0}]}]},
        "text": text})


@pytest.fixture(autouse=True)
def isolate():
    assignment_cache.clear()
    yield
    assignment_cache.clear()


def test_public_status_and_clear_verify_only_reserved_local_runtime(monkeypatch):
    sent = mocked_runtime(monkeypatch, [httpx.Response(200, json=metadata()),
                                        httpx.Response(200, json=metadata()),
                                        httpx.Response(200, json=metadata(4, False))])
    client = TestClient(app)
    assert client.get("/api/assignment-cache").json() == {
        "populated": True, "prepared_populated": False, "startlux_populated": True}
    assert client.post("/api/assignment-cache/clear", json={}).json() == {
        "populated": False, "prepared_populated": False, "startlux_populated": False}
    assert [str(r.url) for r in sent] == [cache.BASE_URL + "/prefix-cache"] * 2 + [
        cache.BASE_URL + "/prefix-cache/clear"]
    assert [r.method for r in sent] == ["GET", "GET", "POST"]
    assert json.loads(sent[-1].content) == {}


@pytest.mark.parametrize("response", [
    httpx.Response(302, headers={"Location": "https://outside.invalid"}),
    httpx.Response(200, json=metadata() | {"revision": "unverified"}),
    httpx.Response(200, json=metadata() | {"generation": True}),
    httpx.Response(200, content=b"x" * 4097),
    httpx.Response(503, json={"error": "busy"}),
])
def test_unverified_status_does_not_authorize_admin_post(monkeypatch, response):
    sent = mocked_runtime(monkeypatch, [response])
    result = TestClient(app).post("/api/assignment-cache/clear", json={})
    assert result.status_code == 503 and "did not confirm" in result.json()["detail"]
    assert [r.method for r in sent] == ["GET"]


def test_legacy_startlux_and_unknown_status(monkeypatch):
    client = TestClient(app)
    sent = mocked_runtime(monkeypatch, [httpx.Response(404), httpx.Response(503)])
    assert client.post("/api/assignment-cache/clear", json={}).json() == {"populated": False}
    assert client.get("/api/assignment-cache").json()["startlux_populated"] is None
    assert all(r.method == "GET" for r in sent)


def test_uncleared_native_state_is_reported(monkeypatch):
    request = request_for("Synthetic student")
    harness.build_plan(request)
    mocked_runtime(monkeypatch, [httpx.Response(200, json=metadata()),
                                 httpx.Response(200, json=metadata(3, False))])
    result = TestClient(app).post("/api/assignment-cache/clear", json={})
    assert result.status_code == 503 and not assignment_cache.populated()


def test_lease_depends_only_on_instructor_material_and_runtime_generation(monkeypatch):
    monkeypatch.setattr(cache, "status", lambda: cache.CacheState(7, False))
    first, second = request_for("Synthetic A"), request_for("Synthetic B")
    expected = cache.inference_headers(first)
    assert len(expected["X-Margin-Assignment-Key"]) == 64
    assert expected["X-Margin-Prefix-Generation"] == "7"
    assert cache.inference_headers(second) == expected
    second.rubric.criteria[0].levels[1].description = "New rubric wording."
    assert cache.inference_headers(second)["X-Margin-Assignment-Key"] != expected["X-Margin-Assignment-Key"]

    with assignment_cache.request_scope():
        assignment_cache.clear()
        assert cache.inference_headers(first) is None
    first.settings.endpoint = "http://127.0.0.1:9999/v1/systemone"
    monkeypatch.setattr(cache, "status", lambda: pytest.fail("must not probe arbitrary runtimes"))
    assert cache.inference_headers(first) is None


def test_headers_only_reach_trusted_endpoint_and_stop_after_clear(monkeypatch):
    request = request_for("Synthetic student")
    settings = request.settings.model_dump()
    headers = {"X-Margin-Assignment-Key": "a" * 64, "X-Margin-Prefix-Generation": "3"}
    settings["_startlux_prefix_headers"] = headers
    actual = []

    def respond(req):
        actual.append(req.headers)
        return httpx.Response(200, json={"answers": {}})

    http_client = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: http_client(transport=httpx.MockTransport(respond)))
    with assignment_cache.request_scope():
        providers._systemone_predict(settings, "{}", {})
        assignment_cache.clear()
        providers._systemone_predict(settings, "{}", {})
    providers._systemone_predict(settings | {"endpoint": "http://127.0.0.1:2345/v1/systemone"}, "{}", {})
    providers._systemone_predict(settings | {"model": "other"}, "{}", {})
    assert actual[0]["X-Margin-Assignment-Key"] == "a" * 64
    assert actual[0]["X-Margin-Prefix-Generation"] == "3"
    assert all("X-Margin-Assignment-Key" not in h for h in actual[1:])
