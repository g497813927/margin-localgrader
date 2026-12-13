"""Synthetic checks for reusing rubric templates across independent submissions."""
import json
from copy import deepcopy

import pytest

from grader import assignment_cache, harness
from grader.code_review import CODE_REVIEW_GUIDANCE
from grader.schemas import GradeRequest


@pytest.fixture(autouse=True)
def empty_cache():
    assignment_cache.clear()
    yield
    assignment_cache.clear()


def request_for(text, submission_type="text", guidance=""):
    levels = [{"id": "no", "label": "Not shown", "points": 0},
              {"id": "yes", "label": 'Shown "clearly"', "description": "One example.", "points": 2}]
    return GradeRequest.model_validate({
        "assignment_details": 'Reference 📚\nA literal brace } and a backslash \\.',
        "rubric": {
            "title": 'Lesson «α»', "instructions": "Apply each scale.",
            "criteria": [
                {"id": "binary", "name": "Identify the pattern", "description": "Credit a named pattern.", "levels": levels},
                {"id": "ordinal", "name": "Give a reason", "description": "Explain the pattern.",
                 "levels": [*levels, {"id": "part", "label": "Partial", "points": 1}]},
            ],
        },
        "grading_guidance": guidance, "settings": {}, "text": text, "submission_type": submission_type,
    })


@pytest.mark.parametrize(("kind", "guidance"), [("text", ""), ("code", "Credit clear reasoning.")])
def test_cached_prompt_bytes_match_full_json_serialization(kind, guidance):
    for text in ['First "writer"\tused braces {}.', 'Second 🗺️\n{"submission_text": "different"}']:
        request = request_for(text, kind, guidance)
        instructor = {"assignment_details": request.assignment_details, "rubric_title": request.rubric.title,
                      "rubric_instructions": request.rubric.instructions}
        if guidance:
            instructor["grading_guidance"] = guidance
        if kind == "code":
            instructor["code_review_guidance"] = CODE_REVIEW_GUIDANCE
        expected = {"instructor_context": instructor, "submission_text": text}
        plans = harness.build_plan(request)
        assert plans[1][0] == json.dumps(expected, ensure_ascii=False)
        expected["criterion"] = {"name": "Identify the pattern", "description": "Credit a named pattern."}
        expected["rating_scale"] = [
            {"rating": "r0", "label": 'Shown "clearly"', "description": "One example.", "points": 2.0},
            {"rating": "r1", "label": "Not shown", "description": "", "points": 0.0},
        ]
        assert plans[0][0] == json.dumps(expected, ensure_ascii=False)


def test_new_students_reuse_only_rubric_templates(monkeypatch):
    first = request_for("Independent student example A.")
    second = request_for("Independent student example B.")
    second.submission_name = "Second example"
    second.settings.model = "another-local-model"
    original_compile = harness._compile_plan
    compiled = []

    def record_compile(rubric):
        compiled.append(rubric.title)
        return original_compile(rubric)

    monkeypatch.setattr(harness, "_compile_plan", record_compile)
    plans = harness.build_plan(first)
    original = deepcopy(plans)
    plans[0][1]["binary"]["criteria"].clear()
    plans[1][1]["ordinal"]["criteria"].append("tampered")
    plans[0][2]["binary"].clear()
    fresh = harness.build_plan(second)
    assert len(compiled) == 1
    assert [plan[1:] for plan in fresh] == [plan[1:] for plan in original]
    assert all(json.loads(state)["submission_text"] == second.text and first.text not in state
               for state, _, _ in fresh)

    second.rubric.criteria[0].levels[1].description = "New instructor wording."
    assert "New instructor wording." in harness.build_plan(second)[0][0]
    assert len(compiled) == 2
    assignment_cache.clear()
    harness.build_plan(second)
    assert len(compiled) == 3
