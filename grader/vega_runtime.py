"""Pinned, local-only Laya/Vega engine and complete-input safeguards."""
from importlib.metadata import version
import hashlib
import math
import os
import stat
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "laya-vega"
REPOSITORY = "nandakishorm/vega-U"
REVISION = "0086015d15fcb924d8d734deaecefa85dec5457e"
READER_REPOSITORY = "Qwen/Qwen3.5-0.8B"
READER_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
DEFAULT_MODEL_DIR = ROOT / "models/laya-vega"
DEFAULT_READER_DIR = ROOT / "models/vega-reader-0.8b/Qwen3.5-0.8B"
DEFAULT_CONTEXT = 32768
MAX_CONTEXT = 73728
# Exact public release files: no repository Python code is fetched or trusted.
MODEL_FILES = {
    "engine.safetensors": (57433776, "78f96be7c6a06abb873e573fcf9e43ef467010a30c72cd6cac32538cd7078db8"),
    "port.safetensors": (8397120, "398ae79d5e3956a3ed809d500fbdf57982d303c719e464bb81ba12a5ee7d23bd"),
    "stats.npz": (58314, "f891292bb7cb2a7616bb925a3c2fe182c72b2899f36c16494445229bed1d3a12"),
    "vega_config.json": (2552, "000461315c798b6eca62323476360c14cf31b4e1adcba21ab8266fca41d3fcf8"),
}
READER_FILES = {
    "model.safetensors-00001-of-00001.safetensors": (1746942600, "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696"),
    "model.safetensors.index.json": (50900, "d8a08838a613b025eb7952ed9db11696213e57e76a375661ef5c12f9dd5dcf4e"),
    "config.json": (2907, "b90b86f35c8e6925ef74ee04d0e758f0a845c83a42089ad82bbaa948de9b4204"),
    "tokenizer.json": (12807982, "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"),
    "tokenizer_config.json": (16709, "49e2b6e395f959f077f1e992b338919c0d4a9732fc6e613995e06557f843500c"),
    "merges.txt": (3353259, "a9d356d7bdf1ef4949e3e748e95b8e10ad9d4e2e838eddc38a0a7b6b94d1db8d"),
    "vocab.json": (6722759, "ce99b4cb2983d118806ce0a8b777a35b093e2000a503ebde25853284c9dfa003"),
}


class ContextExceeded(ValueError):
    pass


class QuestionTooLong(ValueError):
    pass


class InvalidOutput(RuntimeError):
    pass


class ChecksumMismatch(ValueError):
    """A complete pinned file was read and failed its expected digest."""



def setup_file_label(path):
    """Expose only pinned public release filenames, never user-selected paths."""
    name = Path(path).name
    release_name = name.removesuffix(".part")
    return name if release_name in MODEL_FILES or release_name in READER_FILES else "The pinned setup file"


def _single_regular_file(info):
    return (stat.S_ISREG(info.st_mode) and info.st_nlink == 1
            and not (getattr(info, "st_file_attributes", 0)
                     & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)))


def _verify_entry_identity(path, reference, label):
    current = path.lstat()
    if not _single_regular_file(current) or not os.path.samestat(current, reference):
        raise ValueError(f"{label} changed during verification; check the local file and rerun setup.")


def verify_file(path, expected):
    """Hash one held regular-file handle; reject linked or replaced file entries."""
    path = Path(path)
    size, digest = expected
    label = setup_file_label(path)
    recovery = "Move the corrupt target or .part file aside, then rerun python scripts/setup_vega.py."
    descriptor = None
    try:
        initial = path.lstat()
        if not _single_regular_file(initial):
            raise ValueError(f"{label} must be a regular file without symbolic links, hard links, or reparse points. {recovery}")
        flags = (os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
                 | getattr(os, "O_NONBLOCK", 0))
        descriptor = os.open(path, flags)
        with os.fdopen(descriptor, "rb") as stream:
            descriptor = None  # The stream owns and closes the verified handle.
            opened = os.fstat(stream.fileno())
            if not _single_regular_file(opened) or not os.path.samestat(initial, opened):
                raise ValueError(f"{label} changed while opening; check the local file and rerun setup.")
            _verify_entry_identity(path, opened, label)
            if opened.st_size != size:
                raise ValueError(f"{label} is missing or incomplete. {recovery}")
            hasher = hashlib.sha256()
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                hasher.update(chunk)
            finished = os.fstat(stream.fileno())
            _verify_entry_identity(path, opened, label)
            if (not _single_regular_file(finished) or finished.st_size != size
                    or finished.st_mtime_ns != opened.st_mtime_ns
                    or finished.st_ctime_ns != opened.st_ctime_ns):
                raise ValueError(f"{label} changed during verification; check the local file and rerun setup.")
    except FileNotFoundError:
        raise ValueError(f"{label} is missing or incomplete. {recovery}") from None
    except OSError:
        raise ValueError(f"{label} could not be read. Check local file access, then rerun python scripts/setup_vega.py.") from None
    finally:
        if descriptor is not None:
            try:
                os.close(descriptor)
            except OSError:
                pass
    if hasher.hexdigest() != digest:
        raise ChecksumMismatch(f"{label} checksum mismatch. {recovery}")


def verify_local_files(model_dir=DEFAULT_MODEL_DIR, reader_dir=DEFAULT_READER_DIR):
    model_dir, reader_dir = Path(model_dir).expanduser().resolve(), Path(reader_dir).expanduser().resolve()
    if reader_dir.name != "Qwen3.5-0.8B":
        raise ValueError("The calibrated reader directory must be named Qwen3.5-0.8B.")
    for directory, manifest in ((model_dir, MODEL_FILES), (reader_dir, READER_FILES)):
        for name, expected in manifest.items():
            verify_file(directory / name, expected)
    # Upstream auto-loads adapters from this directory. They are not part of
    # this pinned engine and could change both probabilities and calibration.
    if (model_dir / "adapters").exists():
        raise ValueError("Use an unmodified Vega release directory without local adapters.")
    return model_dir, reader_dir


def validate_context(max_context):
    if type(max_context) is not int or not 256 <= max_context <= MAX_CONTEXT:
        raise ValueError("Vega context must be between 256 and 73728 tokens.")


def verify_runtime_versions():
    from grader.dependency_pins import pinned_version
    pins = {
        "laya": pinned_version(ROOT / "requirements-laya.txt", "laya"),
        "vegaml": pinned_version(ROOT / "requirements-vega.txt", "vegaml"),
    }
    for name in ("torch", "transformers"):
        pins[name] = pinned_version(ROOT / "requirements-candidates.txt", name)
    for name, expected in pins.items():
        installed = version(name)
        # PyTorch publishes CPU/CUDA wheels with PEP 440 local build suffixes;
        # they still satisfy the same exact public release pin.
        if name == "torch":
            installed = installed.split("+", 1)[0]
        if installed != expected:
            raise RuntimeError("Install the pinned requirements-vega.txt before starting Vega.")


def resolve_device(device):
    if device not in {"auto", "cpu", "mps", "cuda"}:
        raise ValueError("Choose auto, cpu, mps, or cuda.")
    if device == "cpu":
        return device
    import torch
    if device == "auto":
        return "mps" if torch.backends.mps.is_available() else "cpu"
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable; choose CPU explicitly.")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; choose CPU explicitly.")
    return device


def load_runtime(model_dir, reader_dir, device, max_context):
    validate_context(max_context)
    model_dir, reader_dir = verify_local_files(model_dir, reader_dir)
    verify_runtime_versions()
    device = resolve_device(device)
    from laya import VegaAgent
    agent = VegaAgent(vegaml=str(model_dir), backbone=str(reader_dir), device=device,
                      max_len=max_context, mode="engine", token=False)
    if agent.vega.engine.cfg["max_len"] != max_context:
        raise RuntimeError("The local Vega context configuration was not applied.")
    # The upstream loader reopens paths. Detect changes during construction
    # before exposing the runtime; this is not a filesystem immutability claim.
    verify_local_files(model_dir, reader_dir)
    return agent


def complete_input_tokens(agent, state, questions, max_context):
    """Use the pinned engine's actual prompt builder, before any model forward."""
    from laya.vega import _to_vega_questions
    from vegaml._common import TEMPLATES, build_prompt, option_texts
    validate_context(max_context)
    engine = agent.vega.engine
    if engine.cfg["max_len"] != max_context:
        raise InvalidOutput("Context configuration mismatch.")
    tok = engine.perc.tok
    encode = lambda text: tok(text, add_special_tokens=False)["input_ids"]
    state_ids = encode(state)
    if len(state_ids) > max_context:
        raise ContextExceeded()
    total = 0
    for definition in _to_vega_questions(questions).values():
        q = engine._internal(definition)
        expected_question = encode(TEMPLATES[0]["q"].format(t=q["t"], ins=str(q["ins"])))
        expected_options = [encode(TEMPLATES[0]["opt"].format(o=o)) for o in option_texts(q)]
        if len(expected_question) > 256 or any(len(o) > engine.cfg["opt_max_tokens"] for o in expected_options):
            raise QuestionTooLong()
        ids, spans = build_prompt(tok, state, q, max_context, template=0,
                                  opt_max_tokens=engine.cfg["opt_max_tokens"],
                                  query_first_max_state=engine.cfg.get("query_first_max_state", 0),
                                  state_ids=state_ids)
        if ids[slice(*spans["state"])] != state_ids or len(ids) > max_context:
            raise ContextExceeded()
        if (ids[slice(*spans["question"])] != expected_question
                or len(spans["options"]) != len(expected_options)
                or any(ids[slice(*span)] != option for span, option in zip(spans["options"], expected_options))):
            raise QuestionTooLong()
        # The repeated query prefix is a reading hint. The full, unsliced query
        # is verified above, so its capped duplicate does not drop source text.
        total += len(ids)
    return total


def _probability(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and 0 <= value <= 1)


def safe_result(response, questions, expected_tokens):
    if not isinstance(response, dict) or not isinstance(response.get("answers"), dict):
        raise InvalidOutput()
    answers = response["answers"]
    if set(answers) != set(questions):
        raise InvalidOutput()
    clean = {}
    for key, definition in questions.items():
        answer, kind = answers[key], definition["type"]
        if not isinstance(answer, dict) or answer.get("type") != kind or "error" in answer:
            raise InvalidOutput()
        if type(answer.get("abstain")) is not bool:
            raise InvalidOutput()
        abstained = answer["abstain"]
        expected = (set(definition["criteria"]) if kind == "choice"
                    else {str(i) for i in range(len(definition["criteria"]))})
        probs = answer.get("probabilities")
        if (not isinstance(probs, dict) or set(probs) != expected
                or any(not _probability(p) for p in probs.values())
                or not 0.98 <= sum(probs.values()) <= 1.02):
            raise InvalidOutput()
        clean[key] = {"type": kind, "probabilities": dict(probs), "abstain": abstained}
        if kind == "choice":
            choice = answer.get("choice")
            if choice is None and abstained:
                pass  # A valid refusal need not select a rating.
            elif not isinstance(choice, str) or choice not in expected:
                raise InvalidOutput()
            else:
                clean[key]["choice"] = choice
        else:
            score = answer.get("score")
            if score is None and abstained:
                pass
            elif (isinstance(score, bool) or not isinstance(score, (int, float))
                    or not math.isfinite(score) or not 0 <= score <= len(expected) - 1):
                raise InvalidOutput()
            else:
                clean[key]["score"] = score
            clean[key]["legend"] = {str(i): text for i, text in enumerate(definition["criteria"])}
        for field in ("confidence", "answer_confidence"):
            if field in answer:
                if not _probability(answer[field]):
                    raise InvalidOutput()
                clean[key][field] = answer[field]
        if "route" in answer:
            if not isinstance(answer["route"], str) or answer["route"] not in ("auto", "review"):
                raise InvalidOutput()
            clean[key]["route"] = answer["route"]
        if type(answer.get("unbound")) is bool:
            clean[key]["unbound"] = answer["unbound"]
    usage = response.get("usage")
    if (not isinstance(usage, dict) or type(usage.get("input_tokens")) is not int
            or usage["input_tokens"] != expected_tokens or usage.get("output_tokens") != 0
            or usage.get("truncated")):
        raise InvalidOutput()
    return {"model": MODEL_NAME, "answers": clean,
            "usage": {"input_tokens": expected_tokens, "output_tokens": 0, "truncated": False}}


def infer_complete(agent, state, questions, max_context):
    expected = complete_input_tokens(agent, state, questions, max_context)
    response = agent.predict(state=state, questions=questions, mode="engine", views=1)
    return safe_result(response, questions, expected)
