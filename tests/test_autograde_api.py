"""HTTP boundary tests with synthetic source; never launch student programs."""
from fastapi.testclient import TestClient
import importlib
import pytest

module = importlib.import_module("grader.app")
client = TestClient(module.app)


def payload():
    return {"runtime_id": "python", "source_filename": "submission.py",
            "source_code": "\n    return 1  \n", "test_code": "\nassert True\n",
            "timeout_seconds": 15}


def test_explicit_run_preserves_source_and_never_requests_model_grading(monkeypatch):
    seen = []
    def run(**kwargs):
        seen.append(kwargs)
        return {"status": "passed", "exit_code": 0, "stdout": "ok", "stderr": "",
                "timed_out": False, "truncated": False, "advisory_only": True}
    monkeypatch.setattr(module.autograde, "run_autograde", run)
    monkeypatch.setattr(module.providers, "predict", lambda *a: pytest.fail("Unexpected model grading"))
    result = client.post("/api/autograde/run", json=payload())
    assert result.status_code == 200
    assert seen == [{**payload(), "project_files": None}]
    assert result.json()["advisory_only"] is True
    assert "score" not in result.json() and "total" not in result.json()
    assert result.headers["cache-control"] == "no-store"


def test_run_checks_origin_and_lock_before_executing(monkeypatch):
    monkeypatch.setattr(module.autograde, "run_autograde", lambda **k: pytest.fail("Must not run"))
    assert client.post("/api/autograde/run", json=payload(),
                       headers={"Origin": "https://example.com"}).status_code == 403
    with module.AUTOGRADE_LOCK:
        assert client.post("/api/autograde/run", json=payload()).status_code == 409


@pytest.mark.parametrize("field,value", [("source_code", "  "), ("test_code", "\n"),
                                        ("timeout_seconds", 31), ("timeout_seconds", True)])
def test_invalid_run_is_rejected_before_execution(monkeypatch, field, value):
    monkeypatch.setattr(module.autograde, "run_autograde", lambda **k: pytest.fail("Must not run"))
    data = payload()
    data[field] = value
    assert client.post("/api/autograde/run", json=data).status_code == 422


def test_native_errors_do_not_disclose_inputs_and_lock_is_released(monkeypatch, capsys, caplog):
    def fail(**kwargs):
        raise RuntimeError("SYNTHETIC_PRIVATE_SOURCE_AND_ENV")
    monkeypatch.setattr(module.autograde, "run_autograde", fail)
    result = client.post("/api/autograde/run", json=payload())
    assert result.status_code == 503
    assert not module.AUTOGRADE_LOCK.locked()
    captured = capsys.readouterr()
    assert "SYNTHETIC_PRIVATE" not in result.text + captured.out + captured.err + caplog.text


def test_catalog_does_not_start_containers(monkeypatch):
    monkeypatch.setattr(module.autograde, "run_autograde", lambda **k: pytest.fail("Must not run"))
    catalog = {"available": True, "runtimes": [], "message": "Local Docker ready"}
    monkeypatch.setattr(module.autograde, "get_runtimes", lambda: catalog)
    assert client.get("/api/autograde/runtimes").json() == catalog
