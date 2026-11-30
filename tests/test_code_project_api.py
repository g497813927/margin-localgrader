"""Synthetic archives across extraction, model review and separate local tests."""
import importlib
import io
import json
import tempfile
import zipfile

from fastapi.testclient import TestClient
import pytest

from grader.code_projects import render_project
from grader.schemas import Settings

module = importlib.import_module("grader.app")
client = TestClient(module.app)


def archive(extra=None):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_STORED) as z:
        z.writestr("src/main.py", "from helper import add\n")
        z.writestr("src/helper.py", "def add(a, b):\n    return a + b\n")
        if extra:
            for item in extra:
                z.writestr(*item)
    return out.getvalue()


def imported(extra=None):
    response = client.post("/api/code-project/extract", files={"file": ("synthetic.zip", archive(extra), "application/zip")})
    assert response.status_code == 200, response.text
    return response.json()


def payload(project):
    return {"rubric": {"title": "Synthetic code review", "criteria": [{
        "id": "correct", "name": "Correctness", "description": "Adds two integers.",
        "levels": [{"id": "yes", "label": "Complete", "points": 2, "description": "Adds correctly."},
                   {"id": "no", "label": "Missing", "points": 0, "description": "No addition."}]}]},
        "models": [Settings(model="synthetic-one").model_dump(), Settings(model="synthetic-two").model_dump()],
        "text": project["source_text"], "submission_type": "code", "project_files": project["files"]}


def test_archive_extract_compare_and_test_share_exact_source(monkeypatch):
    project = imported()
    assert len(project["files"]) == 2
    assert project["source_text"] == render_project(project["files"])
    states = []
    def predict(settings, state, questions):
        states.append(state)
        probability = .9 if settings["model"] == "synthetic-one" else .1
        return {"answers": {key: {"probabilities": {"r0": probability, "r1": 1 - probability}} for key in questions}}
    monkeypatch.setattr(module.providers, "predict", predict)
    monkeypatch.setattr(module, "require_stable_decision_runtimes", lambda settings: None)
    response = client.post("/api/compare", json=payload(project))
    assert response.status_code == 200
    result = response.json()
    assert all(row["ok"] for row in result["results"]), result
    assert len(states) == 2
    assert all("return a + b" in state and "src/helper.py" in state for state in states)
    assert result["comparison"][0]["comparison_receipt"]
    before = response.content
    seen = []
    def run(**kwargs):
        seen.append(kwargs)
        return {"status": "passed", "advisory_only": True, "exit_code": 0}
    monkeypatch.setattr(module.autograde, "run_autograde", run)
    main = next(file for file in project["files"] if file["path"] == "src/main.py")
    tested = client.post("/api/autograde/run", json={"runtime_id": "python", "source_filename": main["path"],
        "source_code": main["text"], "test_code": "assert True\n", "project_files": project["files"]})
    assert tested.status_code == 200
    assert seen[0]["project_files"] == project["files"]
    assert response.content == before


@pytest.mark.parametrize("change", ["text", "mode", "file"])
def test_model_review_rejects_mismatched_project_preview(monkeypatch, change):
    project = imported()
    data = payload(project)
    if change == "text": data["text"] += "\nextra source"
    if change == "mode": data["submission_type"] = "text"
    if change == "file": data["project_files"][0]["text"] += "\nextra source"
    monkeypatch.setattr(module.providers, "predict", lambda *args: pytest.fail("Must reject before inference"))
    response = client.post("/api/compare", json=data)
    assert response.status_code == 422


def test_accepted_archive_upload_never_spools_to_disk(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Archive upload attempted disk rollover")
    monkeypatch.setattr(tempfile.SpooledTemporaryFile, "rollover", forbidden)
    project = imported([("diagram.png", b"x" * 600000), ("chart.png", b"x" * 600000)])
    assert len(project["files"]) == 2
    assert project["warnings"]


def test_project_upload_blocks_cross_origin():
    response = client.post("/api/code-project/extract", files={"file": ("synthetic.zip", archive())},
                           headers={"Origin": "https://example.com"})
    assert response.status_code == 403


def test_windows_project_source_survives_textarea_and_compare(monkeypatch):
    source = '# Windows source 世界\r\nvalue = "quoted"\r\n'
    project = imported([("windows.py", source)])
    assert json.loads(project["source_text"]) == project["files"]
    assert next(file["text"] for file in project["files"] if file["path"] == "windows.py") == source
    # Browsers normalize literal CR/CRLF in textarea values. JSON contains escapes instead.
    data = payload(project)
    data["text"] = data["text"].replace("\r\n", "\n").replace("\r", "\n")
    seen = []
    def predict(settings, state, questions):
        seen.append(state)
        return {"answers": {key: {"probabilities": {"r0": .9, "r1": .1}} for key in questions}}
    monkeypatch.setattr(module.providers, "predict", predict)
    monkeypatch.setattr(module, "require_stable_decision_runtimes", lambda settings: None)
    response = client.post("/api/compare", json=data)
    assert response.status_code == 200, response.text
    assert all(row["ok"] for row in response.json()["results"])
    assert len(seen) == 2
