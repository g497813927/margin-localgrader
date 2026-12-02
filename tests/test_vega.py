"""Local Vega contract tests without model weights or optional dependencies."""
import copy
import sys
from types import SimpleNamespace
from unittest.mock import Mock

from fastapi.testclient import TestClient
import pytest

from grader import vega_runtime as runtime
from scripts import run_vega


QUESTIONS = {"criterion": {"type": "choice", "instructions": "Choose the level.",
                            "criteria": {"full": "Meets the requirement", "missing": "Absent"}}}


def response():
    return {"answers": {"criterion": {"type": "choice", "choice": "full",
            "probabilities": {"full": 0.7, "missing": 0.3}, "abstain": False,
            "route": "review", "confidence": 0.12, "answer_confidence": 0.7}},
            "usage": {"input_tokens": 42, "output_tokens": 0}}


def test_native_probabilities_and_review_route_are_preserved():
    raw = response()
    clean = runtime.safe_result(raw, QUESTIONS, 42)
    assert clean["answers"]["criterion"] == raw["answers"]["criterion"]
    assert clean["usage"]["truncated"] is False


def test_explicit_abstention_is_never_converted_to_a_score():
    raw = response()
    raw["answers"]["criterion"]["abstain"] = True
    raw["answers"]["criterion"]["choice"] = None
    clean = runtime.safe_result(raw, QUESTIONS, 42)
    assert clean["answers"]["criterion"]["abstain"] is True
    assert clean["answers"]["criterion"]["probabilities"] == raw["answers"]["criterion"]["probabilities"]
    assert "choice" not in clean["answers"]["criterion"]
    assert "score" not in clean["answers"]["criterion"]


def test_abstained_score_can_omit_native_rating_without_inventing_one():
    questions = {"criterion": {"type": "score", "instructions": "Rate.", "criteria": ["Missing", "Complete"]}}
    raw = response()
    raw["answers"]["criterion"].update(type="score", abstain=True, score=None, probabilities={"0": 0.4, "1": 0.6})
    clean = runtime.safe_result(raw, questions, 42)["answers"]["criterion"]
    assert clean["abstain"] is True and "score" not in clean
    assert clean["probabilities"] == {"0": 0.4, "1": 0.6}


def test_abstention_keeps_valid_sibling_answers():
    raw = response()
    raw["answers"]["other"] = copy.deepcopy(raw["answers"]["criterion"])
    raw["answers"]["criterion"].update(abstain=True, unbound=True)
    raw["usage"]["input_tokens"] = 84
    questions = {**QUESTIONS, "other": copy.deepcopy(QUESTIONS["criterion"])}
    clean = runtime.safe_result(raw, questions, 84)
    assert clean["answers"]["other"] == raw["answers"]["other"]
    assert clean["answers"]["criterion"]["abstain"] is True
    assert clean["answers"]["criterion"]["unbound"] is True


@pytest.mark.parametrize("abstained", [False, True])
@pytest.mark.parametrize("mutation", [
    lambda raw: raw["answers"]["criterion"].pop("abstain"),
    lambda raw: raw["answers"]["criterion"]["probabilities"].update(full=float("nan")),
    lambda raw: raw["answers"]["criterion"]["probabilities"].update(extra=0),
    lambda raw: raw["answers"]["criterion"].update(choice="unknown"),
    lambda raw: raw["answers"]["criterion"].update(choice=[]),
    lambda raw: raw["usage"].update(input_tokens=41),
    lambda raw: raw["usage"].update(truncated=True),
])
def test_invalid_or_incomplete_model_result_is_rejected(mutation, abstained):
    raw = response()
    raw["answers"]["criterion"]["abstain"] = abstained
    mutation(raw)
    with pytest.raises(runtime.InvalidOutput):
        runtime.safe_result(raw, QUESTIONS, 42)


def test_score_is_a_native_level_index_and_not_rubric_points():
    questions = {"criterion": {"type": "score", "instructions": "Rate.", "criteria": ["Missing", "Complete"]}}
    raw = response()
    raw["answers"]["criterion"].update(type="score", score=1, probabilities={"0": 0.3, "1": 0.7})
    out = runtime.safe_result(raw, questions, 42)["answers"]["criterion"]
    assert out["score"] == 1
    assert out["legend"] == {"0": "Missing", "1": "Complete"}


@pytest.fixture
def fake_engine(monkeypatch):
    def encode(text, **_):
        return {"input_ids": list(text.encode())}
    def build(tok, state, q, max_context, **_):
        parts = [encode(state)["input_ids"], encode(q["ins"])["input_ids"]]
        parts += [encode(v)["input_ids"] for v in q["crit"].values()]
        ids, spans = [], []
        for part in parts:
            spans.append((len(ids), len(ids) + len(part)))
            ids.extend(part)
        return ids, {"state": spans[0], "question": spans[1], "options": spans[2:]}
    common = SimpleNamespace(TEMPLATES=[{"q": "{ins}", "opt": "{o}"}],
                             build_prompt=Mock(side_effect=build), option_texts=lambda q: list(q["crit"].values()))
    monkeypatch.setitem(sys.modules, "laya.vega", SimpleNamespace(_to_vega_questions=lambda q: q))
    monkeypatch.setitem(sys.modules, "vegaml._common", common)
    engine = SimpleNamespace(cfg={"max_len": 256, "opt_max_tokens": 32}, perc=SimpleNamespace(tok=encode),
                             _internal=lambda q: {"t": q["type"], "ins": q["instructions"], "crit": q["criteria"]})
    agent = SimpleNamespace(vega=SimpleNamespace(engine=engine), predict=Mock())
    return agent, common


def test_complete_input_preflight_uses_actual_prompt_spans(fake_engine):
    agent, common = fake_engine
    assert runtime.complete_input_tokens(agent, "short", QUESTIONS, 256) == 49
    common.build_prompt.assert_called_once()
    agent.predict.assert_not_called()


@pytest.mark.parametrize("kind", ["state", "instructions", "option", "span"])
def test_truncation_is_rejected_before_inference(fake_engine, kind):
    agent, common = fake_engine
    questions = copy.deepcopy(QUESTIONS)
    state = "small"
    error = runtime.QuestionTooLong
    if kind == "state":
        state = "x" * 257
        error = runtime.ContextExceeded
    elif kind == "instructions":
        questions["criterion"]["instructions"] = "x" * 257
    elif kind == "option":
        questions["criterion"]["criteria"]["full"] = "x" * 33
    else:
        common.build_prompt.side_effect = None
        common.build_prompt.return_value = ([1], {"state": (0, 1), "question": (0, 0), "options": []})
        error = runtime.ContextExceeded
    with pytest.raises(error):
        runtime.infer_complete(agent, state, questions, 256)
    agent.predict.assert_not_called()


@pytest.mark.parametrize("failure,status,message", [
    (runtime.ContextExceeded("private text"), 422, "Input exceeds the complete-input token limit; nothing was graded."),
    (RuntimeError("private text"), 500, "Local decision inference failed; no grade was assigned."),
])
def test_server_returns_safe_errors_and_never_echoes_input(monkeypatch, failure, status, message):
    monkeypatch.setattr(run_vega, "infer_complete", Mock(side_effect=failure))
    client = TestClient(run_vega.create_app(object()), base_url="http://127.0.0.1")
    result = client.post("/v1/systemone", json={"model": "laya-vega", "state": "private text", "questions": QUESTIONS})
    assert result.status_code == status
    assert result.json() == {"error": message}
    assert result.headers["cache-control"] == "no-store"


def test_valid_abstention_is_a_successful_http_result(monkeypatch):
    raw = response()
    raw["answers"]["criterion"]["abstain"] = True
    monkeypatch.setattr(runtime, "complete_input_tokens", lambda *_: 42)
    agent = SimpleNamespace(predict=Mock(return_value=raw))
    client = TestClient(run_vega.create_app(agent), base_url="http://127.0.0.1")
    result = client.post("/v1/systemone", json={"model": "laya-vega", "state": "synthetic text", "questions": QUESTIONS})
    assert result.status_code == 200
    assert "error" not in result.json()
    assert result.json()["answers"]["criterion"]["abstain"] is True
    assert result.json()["answers"]["criterion"]["probabilities"] == raw["answers"]["criterion"]["probabilities"]


def test_health_exposes_pinned_identity_only():
    client = TestClient(run_vega.create_app(object()), base_url="http://127.0.0.1")
    assert client.get("/health").json() == {"ok": True, "model": "laya-vega", "revision": runtime.REVISION,
            "reader_revision": runtime.READER_REVISION, "max_context": 32768, "device": "cpu", "text_only": True}
    assert client.get("/docs").status_code == 404
    assert client.get("/health", headers={"host": "remote.example"}).status_code == 400


@pytest.mark.parametrize("body", [
    {"model": "other", "state": "text", "questions": QUESTIONS},
    {"model": "laya-vega", "state": {"text": "text"}, "questions": QUESTIONS},
    {"model": "laya-vega", "state": "text", "questions": {}},
])
def test_invalid_requests_do_not_reach_inference(monkeypatch, body):
    infer = Mock()
    monkeypatch.setattr(run_vega, "infer_complete", infer)
    client = TestClient(run_vega.create_app(object()), base_url="http://127.0.0.1")
    assert client.post("/v1/systemone", json=body).status_code == 422
    infer.assert_not_called()


@pytest.mark.parametrize("size", [255, 73729, True, "32768"])
def test_context_rejects_invalid_sizes(size):
    with pytest.raises(ValueError):
        runtime.validate_context(size)


def test_runtime_accepts_pinned_torch_platform_build_suffix(monkeypatch):
    from grader.dependency_pins import pinned_version
    versions = {"laya": "0.5.6", "vegaml": "0.20.5",
                "torch": pinned_version(runtime.ROOT / "requirements-candidates.txt", "torch") + "+cpu",
                "transformers": pinned_version(runtime.ROOT / "requirements-candidates.txt", "transformers")}
    monkeypatch.setattr(runtime, "version", versions.__getitem__)
    runtime.verify_runtime_versions()
    versions["vegaml"] = "0.20.4"
    with pytest.raises(RuntimeError, match="requirements-vega"):
        runtime.verify_runtime_versions()
