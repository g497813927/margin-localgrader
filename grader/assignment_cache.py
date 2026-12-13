"""One in-memory entry for instructor material shared by local grading requests."""
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
from threading import Lock

from .code_review import CODE_REVIEW_GUIDANCE
from .reference_passages import reference_blocks


class AssignmentMaterial:
    def __init__(self, details, rubric, guidance, submission_type, key):
        instructor = {"assignment_details": details, "rubric_title": rubric.title,
                      "rubric_instructions": rubric.instructions}
        if guidance:
            instructor["grading_guidance"] = guidance
        if submission_type == "code":
            instructor["code_review_guidance"] = CODE_REVIEW_GUIDANCE
        self.instructor_json = json.dumps(instructor, ensure_ascii=False)
        # Includes rubric levels even when they occur after the submission in
        # the model prompt. The digest never includes student text or scores.
        self.identity = hashlib.sha256(json.dumps(key, ensure_ascii=False).encode()).hexdigest()
        self._details = details
        self._source_index = None
        self._plan = None
        self._lock = Lock()

    def get_plan(self, factory):
        with self._lock:
            if self._plan is None:
                self._plan = factory()
            return self._plan

    def source_index(self):
        with self._lock:
            if self._source_index is None:
                blocks = tuple(reference_blocks(self._details))
                numbered = [f"{i} {block}" for i, block in enumerate(blocks, 1)]
                self._source_index = blocks, json.dumps(numbered, ensure_ascii=False)
            return self._source_index


_lock = Lock()
_entry = None
_generation = 0
_request_generation = ContextVar("assignment_cache_generation", default=None)


@contextmanager
def request_scope():
    # A clear takes effect even when a grading request has workers that have
    # not started yet. Those workers can finish with request-local material.
    with _lock:
        token = _request_generation.set(_generation)
    try:
        yield
    finally:
        _request_generation.reset(token)


def for_assignment(assignment_details, rubric, grading_guidance, submission_type):
    global _entry
    key = (assignment_details, rubric.model_dump_json(), grading_guidance, submission_type)
    with _lock:
        generation = _request_generation.get()
        if generation is not None and generation != _generation:
            return AssignmentMaterial(assignment_details, rubric, grading_guidance, submission_type, key)
        if _entry is None or key != _entry[0]:
            _entry = key, AssignmentMaterial(assignment_details, rubric, grading_guidance, submission_type, key)
        return _entry[1]


def request_is_current():
    with _lock:
        generation = _request_generation.get()
        return generation is None or generation == _generation


def populated():
    with _lock:
        return _entry is not None


def clear():
    global _entry, _generation
    with _lock:
        _entry = None
        _generation += 1
