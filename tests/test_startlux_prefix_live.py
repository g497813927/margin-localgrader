"""Optional GGUF regression. Set MARGIN_TEST_STARTLUX_PREFIX_PORT to an idle,
dedicated loopback native wrapper started with --prefix-cache. No services are
started and no models or packages are downloaded by this test.
"""
import os

import httpx
import pytest

from grader.assignment_cache import for_assignment
from grader.harness import build_plan, normalize_answers
from grader.schemas import GradeRequest
from grader.startlux_cache import MODEL, PROTOCOL, REVISION


def test_native_gguf_keeps_only_the_instructor_state():
    value = os.environ.get("MARGIN_TEST_STARTLUX_PREFIX_PORT")
    if not value:
        pytest.skip("No dedicated local StartLux prefix-test port provided")
    port = int(value)
    assert 1024 <= port <= 65535 and port != 1236, "Use a dedicated test wrapper, not the bundled grading server"
    reference = "".join(
        f"Trial {i}. The measured distance increases while the elapsed time stays fixed.\n"
        for i in range(256)
    )
    rubric = {"title": "Synthetic lab", "criteria": [{
        "id": "variables", "name": "Variables", "description": "Identify the changed and fixed variables.",
        "levels": [{"id": "both", "label": "Both identified", "points": 2},
                   {"id": "one", "label": "One identified", "points": 1},
                   {"id": "none", "label": "Neither identified", "points": 0}],
    }]}
    specific = "Distance increases between trials while the elapsed time stays constant."
    unrelated = "Tuesdays are our team's preferred days for practice."

    with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False,
                      follow_redirects=False, timeout=180.0) as client:
        def cache_status(clear=False):
            response = client.post("/prefix-cache/clear", json={}) if clear else client.get("/prefix-cache")
            response.raise_for_status()
            info = response.json()
            assert (info["protocol"], info["model"], info["revision"]) == (PROTOCOL, MODEL, REVISION)
            return info

        def evaluate(writer, generation):
            request = GradeRequest.model_validate({
                "rubric": rubric, "text": writer, "assignment_details": reference, "settings": {},
            })
            material = for_assignment(request.assignment_details, request.rubric,
                                      request.grading_guidance, request.submission_type)
            (state, questions, mappings), = build_plan(request)
            response = client.post("/v1/systemone",
                json={"model": MODEL, "state": state, "questions": questions},
                headers={"X-Margin-Assignment-Key": material.identity,
                         "X-Margin-Prefix-Generation": str(generation)})
            response.raise_for_status()
            output = response.json()
            usage = output["usage"]
            reused = usage["prefix_tokens_reused"]
            assert 0 <= reused < usage["input_tokens"]
            assert usage["input_tokens_evaluated"] + reused == usage["input_tokens"]
            probs = normalize_answers(output, mappings)["answers"]["variables"]["probabilities"]
            return reused, probs

        info = cache_status()
        assert info["populated"] is False, "The dedicated test wrapper must have an empty cache"
        generation = info["generation"]
        try:
            first_reused, first_probs = evaluate(specific, generation)
            assert first_reused == 0 and cache_status()["populated"]
            second_reused, second_probs = evaluate(unrelated, generation)
            assert second_reused >= 2048 and second_reused % 2048 == 0
            assert second_probs != first_probs
            repeated_reused, repeated_probs = evaluate(specific, generation)
            assert repeated_reused == second_reused
            assert repeated_probs == pytest.approx(first_probs, abs=1e-6, rel=1e-6)

            cleared = cache_status(clear=True)
            assert not cleared["populated"] and cleared["generation"] > generation
            stale_reused, uncached_probs = evaluate(unrelated, generation)
            assert stale_reused == 0 and not cache_status()["populated"]
            fresh_reused, rebuilt_probs = evaluate(unrelated, cleared["generation"])
            assert fresh_reused == 0 and cache_status()["populated"]
            for probs in (uncached_probs, rebuilt_probs):
                assert max(probs, key=probs.get) == max(second_probs, key=second_probs.get)
                assert probs == pytest.approx(second_probs, abs=1e-6, rel=1e-6)
        finally:
            assert cache_status(clear=True)["populated"] is False
