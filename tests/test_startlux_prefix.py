"""Synthetic prefix boundaries and local launcher capability checks."""
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import run_startlux as runtime
from scripts import startlux_native as native


INSTRUCTOR = {
    "assignment_details": 'First define "evidence". \nInclude one observation.',
    "rubric_title": "Activity", "rubric_instructions": "Use the rubric.",
}


def state_for(writer, **extra):
    return json.dumps({"instructor_context": INSTRUCTOR, "submission_text": writer, **extra}, ensure_ascii=False)


@pytest.mark.parametrize("state", [
    "Plain student writing.",
    {"instructor_context": INSTRUCTOR, "submission_text": "Dict state"},
    state_for("Student text", extra_info="also student data"),
    json.dumps({"instructor_context": {**INSTRUCTOR, "unrecognized": "extra"}, "submission_text": "student"}),
    json.dumps({"instructor_context": {**INSTRUCTOR, "grading_guidance": {"writer": "nested"}}, "submission_text": "student"}),
    json.dumps({"submission_text": "writer first", "instructor_context": INSTRUCTOR}),
    state_for("writer").replace('"submission_text":', '"submission_text": "injected", "submission_text":'),
])
def test_unrecognized_states_have_no_shareable_boundary(state):
    assert native.instructor_state_prefix(state) is None


def test_cache_boundary_comes_from_instructor_rendering_only():
    # Byte tokens make the teacher-owned boundary directly inspectable.
    render = SimpleNamespace(messages=lambda row: ([f"System\nEvidence:\n{row['state']}\nQuestion: details"], []))
    tok = SimpleNamespace(apply_chat_template=lambda msgs, **kw: msgs[0],
                          encode=lambda text, **kw: list(text.encode("utf-8")))
    for writer in ('Matching boilerplate. "instructor_context": {}', 'Matching boilerplate. New reasoning.'):
        state = state_for(writer, criterion={"name": "Evidence"}, rating_scale=[])
        row = {"state": state}
        rendered = render.messages(row)[0][0]
        ids = tok.encode(rendered)
        length = native.prefix_tokens(render, tok, row, ids)
        expected = "System\nEvidence:\n" + native.instructor_state_prefix(state)
        assert bytes(ids[:length]).decode() == expected
        assert b'Matching boilerplate' not in bytes(ids[:length])
        # If a tokenizer merges over the boundary, its changed ID is not shared.
        ids[length - 1] = 9999
        assert native.prefix_tokens(render, tok, row, ids) == length - 1


def test_native_transport_rejects_unmarked_or_stale_calls_and_counts_reuse():
    c = object.__new__(native.NativeCompletion)
    c._command = Mock(return_value={"cleared": True})
    c.generation, c.key, c.populated = 999, None, False
    engine = SimpleNamespace(native=True, completion=c, cache_allowed=False)
    observed = []

    def decide(state, questions):
        observed.append(engine.cache_allowed)
        c.reused = 80 if engine.cache_allowed else 0
        return {}, {"input_tokens": 100, "output_tokens": 0}

    engine.decide = decide
    payload = {"state": state_for("Synthetic response"), "questions": {}}
    key = "a" * 64
    for assigned, generation in [(None, None), ("bad", 999), (key, 998), (key, 999), (key, 999)]:
        code, result = runtime.decision_response(engine, payload, assigned, generation)
        assert code == 200
        assert result["usage"]["input_tokens_evaluated"] + result["usage"]["prefix_tokens_reused"] == 100
        assert engine.cache_allowed is False
    assert observed == [False, False, False, True, True]
    c._command.assert_called_once_with({"clear": True})
    c.clear()
    assert c.generation == 1000 and c.key is None and not c.populated
    assert runtime.decision_response(engine, payload, key, 999)[0] == 200
    assert observed[-1] is False
    assert runtime.decision_response(engine, {**payload, "state": json.loads(payload["state"])}, key, 1000)[0] == 200
    assert observed[-1] is False


def test_required_prefix_cache_fails_without_build_dependencies(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(runtime.sys, "argv", ["run_startlux.py", "--prefix-cache", "--model-dir", str(tmp_path)])
    monkeypatch.setattr(runtime, "check_port", lambda port: None)
    monkeypatch.setattr(runtime, "verify_assets", lambda root: None)
    monkeypatch.setattr(native, "build_library", Mock(side_effect=RuntimeError("internal build path")))
    monkeypatch.setattr(runtime, "start_wrapper", Mock(side_effect=AssertionError("No service should start")))
    with pytest.raises(SystemExit):
        runtime.main()
    result = capsys.readouterr()
    assert "llama.cpp development" in result.err
    assert "internal build path" not in result.out + result.err


@pytest.mark.parametrize("native_failure", ["build", "readiness", None])
def test_prefix_auto_mode_verifies_native_before_serving_or_falling_back(monkeypatch, tmp_path, native_failure):
    monkeypatch.setattr(runtime.sys, "argv", ["run_startlux.py", "--auto-prefix-cache", "--model-dir", str(tmp_path)])
    monkeypatch.setattr(runtime, "check_port", lambda port: None)
    monkeypatch.setattr(runtime, "verify_assets", lambda root: None)
    build = Mock(return_value=tmp_path / "lib")
    if native_failure == "build":
        build.side_effect = RuntimeError("Missing development files")
    monkeypatch.setattr(native, "build_library", build)
    monkeypatch.setattr(runtime.subprocess, "run", Mock(return_value=SimpleNamespace(stdout="version: 1.1.0", stderr="")))
    children = []

    def popen(command, **kwargs):
        child = Mock()
        child.poll.return_value = 0
        children.append(command)
        return child

    checks = []

    def ready(process, port, *, require_native=False):
        checks.append((port, require_native))
        if require_native and native_failure == "readiness":
            raise runtime.SafeRuntimeError("Native initialization failed")

    monkeypatch.setattr(runtime.subprocess, "Popen", popen)
    monkeypatch.setattr(runtime, "wait_ready", ready)
    with pytest.raises(SystemExit):
        runtime.main()
    expected = []
    if native_failure != "build":
        expected.append((1236, True))
        assert "--_native-library" in children[0]
    if native_failure is not None:
        expected.extend([(1237, False), (1236, False)])
        assert "--no-cache-idle-slots" in children[-2]
        assert "--_serve-wrapper" in children[-1] and "--_native-library" not in children[-1]
    assert checks == expected
    assert len(children) == len(checks)


def test_auto_fallback_checks_both_ports_before_starting_children(monkeypatch, tmp_path):
    monkeypatch.setattr(runtime.sys, "argv", ["run_startlux.py", "--auto-prefix-cache", "--model-dir", str(tmp_path)])
    ports = []

    def check_port(port):
        ports.append(port)
        if port == 1237:
            raise OSError("occupied")

    monkeypatch.setattr(runtime, "check_port", check_port)
    monkeypatch.setattr(runtime, "verify_assets", lambda root: None)
    monkeypatch.setattr(native, "build_library", Mock(side_effect=RuntimeError("No development files")))
    monkeypatch.setattr(runtime.subprocess, "run", Mock(return_value=SimpleNamespace(stdout="version: 1.1.0", stderr="")))
    monkeypatch.setattr(runtime.subprocess, "Popen", Mock(side_effect=AssertionError("No service should start")))
    with pytest.raises(SystemExit):
        runtime.main()
    assert ports == [1236, 1236, 1237]
    runtime.subprocess.Popen.assert_not_called()


def test_worker_must_decode_before_advertising_readiness(monkeypatch):
    process = Mock()
    monkeypatch.setattr(native.subprocess, "Popen", Mock(return_value=process))
    monkeypatch.setattr(native, "Thread", Mock())
    monkeypatch.setattr(native.NativeCompletion, "_receive", Mock(return_value={"ready": True}))
    decode = Mock(side_effect=RuntimeError("Synthetic backend cannot decode"))
    monkeypatch.setattr(native.NativeCompletion, "letter_logprobs", decode)
    close = Mock()
    monkeypatch.setattr(native.NativeCompletion, "close", close)
    with pytest.raises(RuntimeError, match="cannot decode"):
        native.NativeCompletion("library", "weights", [12, 13, 14], 256)
    decode.assert_called_once_with([12, 13], 2, 0)
    close.assert_called_once()


def test_native_worker_uses_bounded_private_stdio_without_torch(monkeypatch, tmp_path, capsys):
    worker = tmp_path / "synthetic_worker.py"
    worker.write_text("""
import json, sys
assert 'torch' not in sys.modules and sys.flags.no_site and sys.flags.isolated
print('{"ready":true}', flush=True)
cached = []
for raw in sys.stdin.buffer:
    cmd = json.loads(raw)
    if cmd == {'clear': True}:
        cached = []
        print('{"cleared":true}', flush=True)
    else:
        prefix = cmd['score'][:cmd['prefix']]
        reused = len(cached) if cached and prefix == cached else 0
        if prefix: cached = prefix
        print(json.dumps({'values':[-1.0]*cmd['count'], 'reused':reused,
                          'populated':bool(cached)}), flush=True)
""")
    original = native.subprocess.Popen
    started = []
    def start(args, **options):
        assert args[1:4] == ["-I", "-S", "-B"]
        assert args[4] == native.__file__
        assert options == {"stdin": native.subprocess.PIPE, "stdout": native.subprocess.PIPE,
                           "stderr": native.subprocess.DEVNULL}
        started.append(args[:4])
        return original([*args[:4], str(worker)], **options)
    monkeypatch.setattr(native.subprocess, "Popen", start)
    c = native.NativeCompletion(tmp_path / "fake_library", tmp_path / "fake_weights", [12, 13], 256)
    try:
        assert not c.populated and c.reused == 0 and c.key is None
        assert c.begin("a" * 64, c.generation)
        assert c.letter_logprobs([10, 20, 30], 2, 2) == [-1.0, -1.0]
        assert c.reused == 0 and c.populated
        assert c.begin("a" * 64, c.generation)
        assert c.letter_logprobs([10, 20, 40], 2, 2) == [-1.0, -1.0]
        assert c.reused == 2
        c.clear()
        assert not c.populated
    finally:
        c.close()
    assert c.process.poll() == 0 and len(started) == 1
    captured = capsys.readouterr()
    assert captured.out == captured.err == ""
