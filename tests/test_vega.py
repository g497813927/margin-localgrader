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


@pytest.mark.parametrize("route", [None, [], {}, True, False, 0, "invalid"])
def test_invalid_supplied_route_is_rejected(route):
    raw = response()
    raw["answers"]["criterion"]["route"] = route
    with pytest.raises(runtime.InvalidOutput):
        runtime.safe_result(raw, QUESTIONS, 42)


def test_optional_route_can_be_absent():
    raw = response()
    raw["answers"]["criterion"].pop("route")
    assert "route" not in runtime.safe_result(raw, QUESTIONS, 42)["answers"]["criterion"]


@pytest.mark.parametrize("fill", ["x", "界", "😀", '"', "\\", "\x01"])
@pytest.mark.parametrize("level_count", [2, 12])
def test_maximum_grade_fields_reach_token_validation_without_transport_truncation(monkeypatch, fill, level_count):
    import json
    from grader.harness import build_plan
    from grader.schemas import GradeRequest
    request = GradeRequest.model_validate({
        "text": fill * 200000,
        "assignment_details": fill * 20000,
        "grading_guidance": fill * 12000,
        "submission_type": "code",
        "settings": {"provider": "systemone", "model": "laya-vega", "max_input_chars": 200000},
        "rubric": {"title": fill * 200, "instructions": fill * 20000, "criteria": [{
            "id": "criterion", "name": fill * 200, "description": fill * 4000,
            "levels": [{"id": f"level_{i}", "label": fill * 120, "description": fill * 4000, "points": i}
                       for i in range(level_count)],
        }]},
    })
    state, questions, _ = build_plan(request)[0]
    assert len(state) > 200000
    infer = Mock(side_effect=runtime.ContextExceeded())
    monkeypatch.setattr(run_vega, "infer_complete", infer)
    client = TestClient(run_vega.create_app(object()), base_url="http://127.0.0.1")
    for ensure_ascii in (False, True):
        encoded = json.dumps({"model": "laya-vega", "state": state, "questions": questions},
                             ensure_ascii=ensure_ascii).encode("utf-8")
        assert len(encoded) <= run_vega.MAX_BODY_BYTES
        result = client.post("/v1/systemone", content=encoded, headers={"content-type": "application/json"})
        assert result.status_code == 422
        assert result.json()["error"] == "Input exceeds the complete-input token limit; nothing was graded."
        assert infer.call_args.args[1:3] == (state, questions)
    assert infer.call_count == 2


@pytest.mark.parametrize("oversize", [False, True])
def test_serialized_state_boundary_is_explicit_and_never_truncated(monkeypatch, oversize):
    infer = Mock(return_value={"accepted": True})
    monkeypatch.setattr(run_vega, "infer_complete", infer)
    client = TestClient(run_vega.create_app(object()), base_url="http://127.0.0.1")
    state = "x" * (run_vega.MAX_STATE_CHARS + int(oversize))
    result = client.post("/v1/systemone", json={"model": "laya-vega", "state": state, "questions": QUESTIONS})
    if oversize:
        assert result.status_code == 413
        assert result.json() == {"error": run_vega.STATE_SIZE_ERROR}
        infer.assert_not_called()
    else:
        assert result.status_code == 200
        assert infer.call_args.args[1] == state


@pytest.mark.parametrize("oversize", [False, True])
def test_serialized_byte_boundary_counts_bytes_and_reports_size_error(monkeypatch, oversize):
    import json
    infer = Mock(return_value={"accepted": True})
    monkeypatch.setattr(run_vega, "infer_complete", infer)
    client = TestClient(run_vega.create_app(object()), base_url="http://127.0.0.1")
    encoded = json.dumps({"model": "laya-vega", "state": "😀", "questions": QUESTIONS}, ensure_ascii=False).encode()
    encoded += b" " * (run_vega.MAX_BODY_BYTES - len(encoded) + int(oversize))
    result = client.post("/v1/systemone", content=encoded, headers={"content-type": "application/json"})
    assert result.headers["cache-control"] == "no-store"
    if oversize:
        assert result.status_code == 413
        assert result.json() == {"error": run_vega.BODY_SIZE_ERROR}
        infer.assert_not_called()
    else:
        assert result.status_code == 200
        assert infer.call_args.args[1] == "😀"


@pytest.mark.parametrize("mps_available,expected", [(False, "cpu"), (True, "mps")])
def test_auto_device_falls_back_to_cpu_and_health_reports_selected_device(monkeypatch, mps_available, expected):
    from contextlib import nullcontext
    torch = SimpleNamespace(backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps_available)),
                            cuda=SimpleNamespace(is_available=lambda: False))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(run_vega, "configure_offline", Mock())
    monkeypatch.setattr(run_vega, "silence_process", nullcontext)
    load = Mock(return_value=object())
    monkeypatch.setattr(run_vega, "load_runtime", load)
    serve = Mock()
    monkeypatch.setitem(sys.modules, "uvicorn", SimpleNamespace(run=serve))
    assert run_vega.main([]) == 0
    assert load.call_args.args[2] == expected
    app = serve.call_args.args[0]
    assert TestClient(app, base_url="http://127.0.0.1").get("/health").json()["device"] == expected
    assert serve.call_args.kwargs["host"] == "127.0.0.1"
    assert serve.call_args.kwargs["access_log"] is False


@pytest.mark.parametrize("device", ["mps", "cuda"])
def test_explicit_unavailable_device_does_not_silently_fall_back(monkeypatch, device):
    torch = SimpleNamespace(backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
                            cuda=SimpleNamespace(is_available=lambda: False))
    monkeypatch.setitem(sys.modules, "torch", torch)
    with pytest.raises(RuntimeError, match="unavailable"):
        runtime.resolve_device(device)


def test_explicit_cpu_resolution_needs_no_optional_dependency(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    assert runtime.resolve_device("cpu") == "cpu"
