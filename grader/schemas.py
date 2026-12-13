from typing import Annotated, Literal
import re

from pydantic import AfterValidator, StringConstraints, BaseModel, ConfigDict, Field, field_validator, model_validator

from .defaults import DEFAULT_EXPLANATION_MODEL


def _nonblank_submission(value: str) -> str:
    if not value.strip():
        raise ValueError("Add nonblank submission text before grading.")
    return value


SubmissionText = Annotated[
    str, StringConstraints(strip_whitespace=False, min_length=1, max_length=200000),
    AfterValidator(_nonblank_submission),
]

# Request capacity for assignment prompts and pasted transcripts. Each local
# model still enforces its complete-input context budget before grading.
AssignmentDetails = Annotated[str, StringConstraints(max_length=200_000)]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)


class Level(StrictModel):
    id: str = Field(min_length=1, max_length=64)
    label: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=4000)
    points: float = Field(ge=0, le=10000)

    @field_validator("id")
    @classmethod
    def valid_id(cls, value):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", value):
            raise ValueError("IDs must contain only letters, numbers, hyphens or underscores.")
        return value


class Criterion(StrictModel):
    id: str = Field(min_length=1, max_length=64)
    name: str = Field(min_length=1, max_length=200)
    description: str = Field(min_length=1, max_length=4000)
    levels: list[Level] = Field(min_length=2, max_length=12)

    _valid_id = field_validator("id")(Level.valid_id.__func__)

    @model_validator(mode="after")
    def valid_levels(self):
        if len({level.id for level in self.levels}) != len(self.levels):
            raise ValueError("Each level needs a unique ID within its criterion.")
        if max(level.points for level in self.levels) <= 0:
            raise ValueError("Each criterion needs at least one positive-point level.")
        return self


class Rubric(StrictModel):
    title: str = Field(min_length=1, max_length=200)
    instructions: str = Field(default="", max_length=20000)
    criteria: list[Criterion] = Field(min_length=1, max_length=32)

    @model_validator(mode="after")
    def unique_criteria(self):
        if len({item.id for item in self.criteria}) != len(self.criteria):
            raise ValueError("Each criterion needs a unique ID.")
        return self


class Settings(StrictModel):
    provider: Literal["laya", "systemone"] = "laya"
    display_name: str = Field(default="", max_length=80)
    endpoint: str = Field(default="http://127.0.0.1:1234/v1/systemone", max_length=500)
    model: str = Field(default="models/laya-multilingual", min_length=1, max_length=1000)
    confidence_threshold: float = Field(default=0.65, ge=0, le=1)
    scoring_mode: Literal["suggest", "strict_review"] = "suggest"
    max_input_chars: int = Field(default=24000, ge=100, le=200000)

    @model_validator(mode="after")
    def local_endpoint(self):
        if self.provider == "systemone":
            from .providers import validate_local_endpoint
            self.endpoint = validate_local_endpoint(self.endpoint)
        return self


def model_identity(settings):
    """UI labels and scoring preferences do not create a different model."""
    return (settings.provider, settings.model,
            settings.endpoint if settings.provider == "systemone" else None)


class ProbeRequest(StrictModel):
    settings: Settings


class ProjectFile(StrictModel):
    path: str = Field(min_length=1, max_length=240)
    text: Annotated[str, StringConstraints(strip_whitespace=False, max_length=200000)]


def _matching_project_source(request):
    if request.project_files is not None:
        from .code_projects import render_project, validate_project_files
        files = validate_project_files([file.model_dump() for file in request.project_files])
        if request.submission_type != "code" or request.text != render_project(files):
            raise ValueError("Project review must use the complete imported source preview in code mode. Import the project again if its source changed.")
    return request


class LintRequest(StrictModel):
    runtime_id: str = Field(min_length=1, max_length=40)
    source_filename: str = Field(min_length=1, max_length=240)
    source_code: SubmissionText
    timeout_seconds: int = Field(default=15, ge=1, le=30, strict=True)
    project_files: list[ProjectFile] | None = Field(default=None, min_length=1, max_length=200)


class AutogradeRequest(StrictModel):
    runtime_id: str = Field(min_length=1, max_length=40)
    source_filename: str = Field(min_length=1, max_length=240)
    source_code: SubmissionText
    test_code: SubmissionText
    timeout_seconds: int = Field(default=15, ge=1, le=30, strict=True)
    project_files: list[ProjectFile] | None = Field(default=None, min_length=1, max_length=200)


class StudentTestsRequest(StrictModel):
    runtime_id: Literal["python", "node", "java", "c", "cpp"]
    project_files: list[ProjectFile] = Field(min_length=1, max_length=200)
    test_paths: list[str] = Field(max_length=100)
    timeout_seconds: int = Field(default=15, ge=1, le=120, strict=True)
    collect_coverage: bool = Field(default=False, strict=True)
    java_runner: Literal["junit", "maven", "gradle"] = "junit"
    build_root: str = Field(default=".", min_length=1, max_length=240)

    @model_validator(mode="after")
    def matching_test_runner(self):
        if self.java_runner == "junit":
            if not self.test_paths or self.timeout_seconds > 30 or self.build_root != ".":
                raise ValueError("Direct student tests require selected files, at most 30 seconds, and no build root.")
        elif self.runtime_id != "java" or self.test_paths:
            raise ValueError("Maven and Gradle require Java and run the standard test task.")
        return self


class CoverageReportRequest(StrictModel):
    project_files: list[ProjectFile] = Field(min_length=1, max_length=200)


class GradeRequest(StrictModel):
    rubric: Rubric
    settings: Settings
    text: SubmissionText
    submission_type: Literal["text", "code"] = "text"
    project_files: list[ProjectFile] | None = Field(default=None, min_length=1, max_length=200)
    submission_name: str = Field(default="Untitled submission", max_length=250)
    assignment_details: AssignmentDetails = ""
    grading_guidance: str = Field(default="", max_length=12000)

    @model_validator(mode="after")
    def matching_project_source(self):
        return _matching_project_source(self)


class CompareRequest(StrictModel):
    rubric: Rubric
    models: list[Settings] = Field(min_length=1, max_length=8)
    text: SubmissionText
    submission_type: Literal["text", "code"] = "text"
    project_files: list[ProjectFile] | None = Field(default=None, min_length=1, max_length=200)
    submission_name: str = Field(default="Untitled submission", max_length=250)
    assignment_details: AssignmentDetails = ""
    grading_guidance: str = Field(default="", max_length=12000)

    @model_validator(mode="after")
    def distinct_models(self):
        seen = set()
        for model in self.models:
            identity = model_identity(model)
            if identity in seen:
                raise ValueError("Choose different local models for the comparison.")
            seen.add(identity)
        return _matching_project_source(self)


class ExplanationSettings(StrictModel):
    enabled: bool = True
    provider: Literal["auto", "ollama", "apple_fm"] = "auto"
    model: str = Field(default=DEFAULT_EXPLANATION_MODEL, min_length=1, max_length=200)
    apple_fm_endpoint: str = Field(default="http://127.0.0.1:1976", max_length=500)

    @field_validator("apple_fm_endpoint")
    @classmethod
    def local_fm_endpoint(cls, value):
        from .apple_fm import validate_endpoint
        return validate_endpoint(value)

    @field_validator("model")
    @classmethod
    def local_model_name(cls, value):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/-]*", value) or "://" in value:
            raise ValueError("Use the name of an installed local Ollama model.")
        return value


class AssignmentReferenceRequest(StrictModel):
    assignment_details: Annotated[str, StringConstraints(strip_whitespace=False, min_length=1, max_length=200_000)]
    model: str = Field(default=DEFAULT_EXPLANATION_MODEL, min_length=1, max_length=200)

    _local_model = field_validator("model")(ExplanationSettings.local_model_name.__func__)

    @field_validator("assignment_details")
    @classmethod
    def nonblank_reference(cls, value):
        if not value.strip():
            raise ValueError("Add assignment details or a transcript before preparing a reference.")
        return value


class VisionSettings(StrictModel):
    model: str = Field(default="openbmb/minicpm-v4.7:1b", min_length=1, max_length=200)
    auto_detect: bool = Field(default=True, strict=True)
    detailed_crops: bool = Field(default=True, strict=True)

    @field_validator("model")
    @classmethod
    def local_vision_model(cls, value):
        if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*(?:/[A-Za-z0-9][A-Za-z0-9._-]*){0,2}(?::[A-Za-z0-9][A-Za-z0-9._-]*)?", value)
                or value.lower().endswith((":cloud", "-cloud"))):
            raise ValueError("Use the name of an installed local vision model, without a URL or cloud tag.")
        return value


class VisionRequest(StrictModel):
    model: str = Field(min_length=1, max_length=200)
    image_data_url: str = Field(min_length=1, max_length=11_000_000)
    detailed_crops: bool = Field(default=True, strict=True)
    transcribe: bool = Field(default=True, strict=True)

    _valid_model = field_validator("model")(VisionSettings.local_vision_model.__func__)


class ExplanationDecision(StrictModel):
    provider: Literal["laya", "systemone"]
    model: str = Field(min_length=1, max_length=1000)
    endpoint: str | None = Field(default=None, max_length=500)
    ok: bool = Field(strict=True)
    abstained: bool = Field(default=False, strict=True)
    level_id: str | None = Field(default=None, max_length=64)
    points: float | None = Field(default=None, ge=0, le=10000, strict=True)

    @model_validator(mode="after")
    def local_endpoint(self):
        if self.provider == "systemone" and self.endpoint is not None:
            from .providers import validate_local_endpoint
            self.endpoint = validate_local_endpoint(self.endpoint)
        return self


class ExplanationRequest(StrictModel):
    rubric: Rubric
    text: SubmissionText
    submission_type: Literal["text", "code"] = "text"
    assignment_details: AssignmentDetails = ""
    grading_guidance: str = Field(default="", max_length=12000)
    criterion_id: str = Field(min_length=1, max_length=64)
    decisions: list[ExplanationDecision] = Field(min_length=2, max_length=8)
    comparison_receipt: str = Field(min_length=1, max_length=128)
    settings: ExplanationSettings = Field(default_factory=ExplanationSettings)

    _valid_id = field_validator("criterion_id")(Level.valid_id.__func__)

    @model_validator(mode="after")
    def distinct_decisions(self):
        if len({model_identity(item) for item in self.decisions}) != len(self.decisions):
            raise ValueError("Choose different local model configurations for the explanation.")
        return self
