"""Local Vega contract tests without model weights or optional dependencies."""
import copy
import hashlib
import os
from pathlib import Path
import stat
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


@pytest.mark.parametrize("mismatched", ["laya", "vegaml", "torch", "transformers"])
def test_runtime_accepts_only_manifest_versions_with_torch_build_suffix(monkeypatch, mismatched):
    from grader.dependency_pins import pinned_version
    versions = {"laya": pinned_version(runtime.ROOT / "requirements-laya.txt", "laya"),
                "vegaml": pinned_version(runtime.ROOT / "requirements-vega.txt", "vegaml"),
                "torch": pinned_version(runtime.ROOT / "requirements-candidates.txt", "torch") + "+cpu",
                "transformers": pinned_version(runtime.ROOT / "requirements-candidates.txt", "transformers")}
    monkeypatch.setattr(runtime, "version", versions.__getitem__)
    runtime.verify_runtime_versions()
    versions[mismatched] = "0.0.0"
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


@pytest.fixture
def pinned_bundle(tmp_path, monkeypatch):
    """Tiny local-only release; no real weights are opened or downloaded."""
    payload = b"synthetic pinned weights"
    expected = (len(payload), hashlib.sha256(payload).hexdigest())
    model = tmp_path / "model"
    reader = tmp_path / "Qwen3.5-0.8B"
    model.mkdir()
    reader.mkdir()
    (model / "engine.safetensors").write_bytes(payload)
    (reader / "config.json").write_bytes(payload)
    monkeypatch.setattr(runtime, "MODEL_FILES", {"engine.safetensors": expected})
    monkeypatch.setattr(runtime, "READER_FILES", {"config.json": expected})
    return model, reader, payload, expected


def symlink_or_skip(link, target, *, directory=False):
    try:
        link.symlink_to(target, target_is_directory=directory)
    except (OSError, NotImplementedError):
        pytest.skip("Creating symbolic links is unavailable on this platform.")


def test_runtime_verifies_regular_files_through_read_only_handles(pinned_bundle, monkeypatch):
    model, reader, payload, _ = pinned_bundle
    opened_flags = []
    original_open = os.open

    def checked_open(path, flags, *args, **kwargs):
        opened_flags.append(flags)
        return original_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(runtime.os, "open", checked_open)
    assert runtime.verify_local_files(model, reader) == (model, reader)
    assert len(opened_flags) == 2
    assert all(not flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC)
               for flags in opened_flags)
    assert (model / "engine.safetensors").read_bytes() == payload


@pytest.mark.parametrize("kind", ["symlink", "dangling_symlink", "hardlink", "directory", "fifo"])
def test_runtime_rejects_linked_and_nonregular_entries_before_open(pinned_bundle, monkeypatch, kind):
    model, _, payload, expected = pinned_bundle
    path = model / "engine.safetensors"
    outside = model.parent / "outside"
    outside.write_bytes(payload)
    path.unlink()
    if kind == "symlink":
        symlink_or_skip(path, outside)
    elif kind == "dangling_symlink":
        symlink_or_skip(path, model.parent / "missing")
    elif kind == "hardlink":
        try:
            os.link(outside, path)
        except (OSError, NotImplementedError):
            pytest.skip("Creating hard links is unavailable on this platform.")
    elif kind == "directory":
        path.mkdir()
    else:
        if not hasattr(os, "mkfifo"):
            pytest.skip("FIFOs are unavailable on this platform.")
        os.mkfifo(path)
    open_spy = Mock(side_effect=AssertionError("Unsafe file entry must not be opened."))
    monkeypatch.setattr(runtime.os, "open", open_spy)
    with pytest.raises(ValueError, match="regular file without"):
        runtime.verify_file(path, expected)
    open_spy.assert_not_called()
    assert outside.read_bytes() == payload


@pytest.mark.parametrize("boundary", ["path", "handle"])
def test_runtime_rejects_windows_reparse_attributes(pinned_bundle, monkeypatch, boundary):
    model, _, _, expected = pinned_bundle
    path = model / "engine.safetensors"
    original_lstat, original_fstat = Path.lstat, os.fstat

    def reparse_stat(info):
        values = {name: getattr(info, name) for name in
                  ("st_mode", "st_nlink", "st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")}
        return SimpleNamespace(**values, st_file_attributes=getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))

    if boundary == "path":
        def reparse_lstat(candidate, *args, **kwargs):
            info = original_lstat(candidate, *args, **kwargs)
            return reparse_stat(info) if candidate == path else info
        monkeypatch.setattr(Path, "lstat", reparse_lstat)
    else:
        monkeypatch.setattr(runtime.os, "fstat", lambda fd: reparse_stat(original_fstat(fd)))
    with pytest.raises(ValueError, match="regular file without|changed while opening"):
        runtime.verify_file(path, expected)


@pytest.mark.parametrize("use_nofollow", [True, False])
def test_runtime_rejects_symlink_swapped_in_during_open(pinned_bundle, monkeypatch, use_nofollow):
    model, _, payload, expected = pinned_bundle
    path = model / "engine.safetensors"
    outside = model.parent / "outside"
    outside.write_bytes(payload)
    original_open = os.open
    if not use_nofollow:
        monkeypatch.delattr(runtime.os, "O_NOFOLLOW", raising=False)

    def swap_then_open(candidate, flags, *args, **kwargs):
        if Path(candidate) == path:
            path.rename(model / "original")
            symlink_or_skip(path, outside)
        return original_open(candidate, flags, *args, **kwargs)

    monkeypatch.setattr(runtime.os, "open", swap_then_open)
    monkeypatch.setattr(runtime.hashlib, "sha256", Mock(side_effect=AssertionError("Swapped file must not be hashed.")))
    with pytest.raises(ValueError, match="changed while opening|changed during verification|could not be read"):
        runtime.verify_file(path, expected)
    assert outside.read_bytes() == payload


def test_runtime_rejects_regular_file_replacement_during_open(pinned_bundle, monkeypatch):
    model, _, payload, expected = pinned_bundle
    path = model / "engine.safetensors"
    original_open = os.open

    def swap_then_open(candidate, flags, *args, **kwargs):
        if Path(candidate) == path:
            path.rename(model / "original")
            path.write_bytes(payload)
        return original_open(candidate, flags, *args, **kwargs)

    monkeypatch.setattr(runtime.os, "open", swap_then_open)
    with pytest.raises(ValueError, match="changed while opening"):
        runtime.verify_file(path, expected)


def test_runtime_hashes_held_file_and_rejects_path_swap_during_read(pinned_bundle, monkeypatch):
    model, _, payload, expected = pinned_bundle
    path = model / "engine.safetensors"
    outside = model.parent / "outside"
    outside.write_bytes(b"outside file remains untouched")
    original_hasher = hashlib.sha256
    hashed_chunks = []

    class SwappingHasher:
        def __init__(self):
            self.hasher = original_hasher()

        def update(self, chunk):
            hashed_chunks.append(chunk)
            self.hasher.update(chunk)
            try:
                path.rename(model / "original")
            except PermissionError:
                pytest.skip("This platform prevents renaming an open file.")
            symlink_or_skip(path, outside)

        def hexdigest(self):
            return self.hasher.hexdigest()

    monkeypatch.setattr(runtime.hashlib, "sha256", SwappingHasher)
    with pytest.raises(ValueError, match="changed during verification"):
        runtime.verify_file(path, expected)
    assert b"".join(hashed_chunks) == payload
    assert outside.read_bytes() == b"outside file remains untouched"


def test_runtime_rejects_file_changed_during_hash(pinned_bundle, monkeypatch):
    model, _, _, expected = pinned_bundle
    path = model / "engine.safetensors"
    original_hasher = hashlib.sha256

    class ModifyingHasher:
        def __init__(self):
            self.hasher = original_hasher()
            self.modified = False

        def update(self, chunk):
            self.hasher.update(chunk)
            if not self.modified:
                self.modified = True
                with path.open("ab") as output:
                    output.write(b"changed")

        def hexdigest(self):
            return self.hasher.hexdigest()

    monkeypatch.setattr(runtime.hashlib, "sha256", ModifyingHasher)
    with pytest.raises(ValueError, match="changed during verification"):
        runtime.verify_file(path, expected)


def test_runtime_allows_explicitly_selected_symlinked_roots(pinned_bundle):
    model, reader, _, _ = pinned_bundle
    model_alias, reader_alias = model.parent / "model-alias", model.parent / "reader-alias"
    symlink_or_skip(model_alias, model, directory=True)
    symlink_or_skip(reader_alias, reader, directory=True)
    assert runtime.verify_local_files(model_alias, reader_alias) == (model, reader)


def test_runtime_rejects_linked_weights_before_importing_models(pinned_bundle, monkeypatch):
    model, reader, payload, _ = pinned_bundle
    path = model / "engine.safetensors"
    outside = model.parent / "outside"
    outside.write_bytes(payload)
    path.unlink()
    symlink_or_skip(path, outside)
    versions = Mock(side_effect=AssertionError("Do not import model packages for unsafe files."))
    monkeypatch.setattr(runtime, "verify_runtime_versions", versions)
    with pytest.raises(ValueError, match="regular file without"):
        runtime.load_runtime(model, reader, "cpu", runtime.DEFAULT_CONTEXT)
    versions.assert_not_called()


@pytest.mark.parametrize("mutation", [None, "model_in_place", "reader_in_place", "model_replaced", "reader_replaced"])
def test_runtime_rechecks_pinned_files_after_model_construction(pinned_bundle, monkeypatch, mutation):
    model, reader, payload, _ = pinned_bundle
    agent = SimpleNamespace(vega=SimpleNamespace(engine=SimpleNamespace(cfg={"max_len": runtime.DEFAULT_CONTEXT})),
                            predict=Mock())

    def construct(**_):
        if mutation is not None:
            path = model / "engine.safetensors" if mutation.startswith("model") else reader / "config.json"
            if mutation.endswith("replaced"):
                path.rename(path.with_suffix(".original"))
            path.write_bytes(b"x" * len(payload))
        return agent

    constructor = Mock(side_effect=construct)
    monkeypatch.setitem(sys.modules, "laya", SimpleNamespace(VegaAgent=constructor))
    monkeypatch.setattr(runtime, "verify_runtime_versions", Mock())
    if mutation is None:
        assert runtime.load_runtime(model, reader, "cpu", runtime.DEFAULT_CONTEXT) is agent
    else:
        with pytest.raises(runtime.ChecksumMismatch):
            runtime.load_runtime(model, reader, "cpu", runtime.DEFAULT_CONTEXT)
    constructor.assert_called_once()
    agent.predict.assert_not_called()
