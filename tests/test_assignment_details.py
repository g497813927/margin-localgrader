"""Long instructor references stay complete, separate, and bounded."""
from copy import deepcopy
import json

from fastapi.testclient import TestClient
import pytest

from grader import providers
from grader.app import app
from grader.schemas import CompareRequest, ExplanationRequest, GradeRequest
from tests.rubric_fixtures import GENERIC_RUBRIC


client = TestClient(app)


def payload(route, assignment):
    data = {"rubric": deepcopy(GENERIC_RUBRIC), "text": "Trees provide shade.",
            "assignment_details": assignment}
    if route == "/api/grade":
        data["settings"] = {}
    elif route == "/api/compare":
        data["models"] = [{}, {"provider": "systemone", "model": "synthetic-local"}]
    else:
        data.update(criterion_id="understanding", comparison_receipt="synthetic-receipt",
                    decisions=[{"provider": "laya", "model": "synthetic-a", "ok": False},
                               {"provider": "systemone", "model": "synthetic-b", "ok": False}])
    return data


@pytest.mark.parametrize("route,schema", [
    ("/api/grade", GradeRequest), ("/api/compare", CompareRequest),
    ("/api/explain", ExplanationRequest),
])
def test_assignment_boundary_counts_unicode_characters(route, schema, monkeypatch, capsys, caplog):
    # Non-BMP characters count as one, matching Python and the UI counter.
    assignment = "🎥" * 199_997 + "END"
    request = schema.model_validate(payload(route, assignment))
    assert request.assignment_details == assignment
    monkeypatch.setattr(providers, "predict", lambda *_: pytest.fail("Oversized input reached inference"))
    response = client.post(route, json=payload(route, assignment + "!"))
    assert response.status_code == 422
    assert "assignment_details" in response.json()["detail"]
    assert "200000" in response.json()["detail"]
    assert "🎥" not in response.text
    captured = capsys.readouterr()
    assert "🎥" not in captured.out + captured.err + caplog.text


@pytest.mark.parametrize("route", ["/api/grade", "/api/compare"])
def test_long_transcript_reaches_each_criterion_without_changing_scoring(monkeypatch, route):
    seen = []
    def predict(settings, state, questions):
        seen.append(json.loads(state))
        answers = {}
        for key, question in questions.items():
            keys = ([str(i) for i in range(len(question["criteria"]))]
                    if question["type"] == "score" else list(question["criteria"]))
            answers[key] = {"probabilities": {token: float(token == keys[1]) for token in keys}}
        return {"answers": answers}
    monkeypatch.setattr(providers, "predict", predict)
    baseline = client.post(route, json=payload(route, "Short assignment reference.")).json()
    seen.clear()
    transcript = "WEBVTT\n\n" + ("00:00:01.000 --> 00:00:04.000\nTrees provide shade.\n\n" * 1000) + "TRANSCRIPT_END"
    assert len(transcript) > 20_000
    data = payload(route, transcript)
    response = client.post(route, json=data)
    assert response.status_code == 200
    result = response.json()
    rows = result["results"] if route == "/api/compare" else [{"ok": True, "result": result}]
    before = baseline["results"] if route == "/api/compare" else [{"result": baseline}]
    assert len(seen) == len(rows) * len(GENERIC_RUBRIC["criteria"])
    assert all(item["instructor_context"]["assignment_details"] == transcript
               and item["submission_text"] == data["text"] for item in seen)
    for row, old in zip(rows, before):
        assert row["ok"]
        assert row["result"]["assignment_details"] == transcript
        assert row["result"]["total"] == old["result"]["total"]
        assert row["result"]["criteria"] == old["result"]["criteria"]
        assert row["result"]["rubric"] == data["rubric"]


@pytest.mark.parametrize("schema,route", [
    (GradeRequest, "/api/grade"), (CompareRequest, "/api/compare"),
    (ExplanationRequest, "/api/explain"),
])
def test_optional_assignment_and_existing_whitespace_behavior(schema, route):
    data = payload(route, " \nExisting reference.\n ")
    assert schema.model_validate(data).assignment_details == "Existing reference."
    del data["assignment_details"]
    assert schema.model_validate(data).assignment_details == ""
