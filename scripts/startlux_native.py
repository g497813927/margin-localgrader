"""ctypes adapter for StartLux's locally built instructor prefix runtime."""
import ctypes as C
import json
import math
import os
from pathlib import Path
from queue import Empty, Queue
import secrets
import shutil
import subprocess
import sys
from threading import Thread


def build_library(build_dir):
    cmake = shutil.which("cmake")
    if cmake is None:
        raise RuntimeError("Install CMake, a C++17 compiler and compatible llama.cpp development files to enable prefix caching.")
    source_dir = Path(__file__).resolve().parent / "native"
    options = ["-DCMAKE_BUILD_TYPE=Release"]
    for command in ([cmake, "-S", str(source_dir), "-B", str(build_dir), *options],
                    [cmake, "--build", str(build_dir), "--config", "Release"]):
        try:
            subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, check=True, timeout=120)
        except (OSError, subprocess.SubprocessError):
            raise RuntimeError("Could not build the local prefix adapter. Check the compiler and llama.cpp development installation (CMAKE_PREFIX_PATH).") from None
    names = {"startlux_prefix.dll", "libstartlux_prefix.dylib", "libstartlux_prefix.so"}
    for path in build_dir.rglob("*"):
        if path.name in names and path.is_file():
            return path
    raise RuntimeError("The local prefix adapter build did not produce its shared library.")


def instructor_state_prefix(state):
    """Recognize only Margin's canonical grade payload, up to the writer field."""
    if not isinstance(state, str) or not state.startswith('{"instructor_context": '):
        return None
    try:
        parsed = json.loads(state)
        keys = list(parsed)
        if keys not in (["instructor_context", "submission_text"],
                        ["instructor_context", "submission_text", "criterion", "rating_scale"]):
            return None
        instructor = parsed["instructor_context"]
        required = {"assignment_details", "rubric_title", "rubric_instructions"}
        optional = {"grading_guidance", "code_review_guidance"}
        if (not isinstance(instructor, dict) or not required <= instructor.keys() <= (required | optional)
                or any(not isinstance(value, str) for value in instructor.values())
                or not isinstance(parsed["submission_text"], str)):
            return None
        # Canonical round trip rejects duplicates and ambiguous field layouts.
        if json.dumps(parsed, ensure_ascii=False) != state:
            return None
        return '{"instructor_context": ' + json.dumps(instructor, ensure_ascii=False) + ', "submission_text": '
    except (ValueError, TypeError, RecursionError):
        return None


def prefix_tokens(renderer, tokenizer, row, full_ids):
    instructor_prefix = instructor_state_prefix(row["state"])
    if instructor_prefix is None:
        return 0
    # Render the publisher's fixed prompt framing independently of the writer.
    # A literal marker in an instructor/question field can only disable reuse.
    marker = "__MARGIN_INSTRUCTOR_PREFIX_BOUNDARY__"
    probe = dict(row, state=marker)
    messages, _ = renderer.messages(probe)
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    if text.count(marker) != 1:
        return 0
    framing, _, _ = text.partition(marker)
    if not framing.endswith("Evidence:\n"):
        return 0
    instructor_ids = tokenizer.encode(framing + instructor_prefix, add_special_tokens=False)
    # BPE may merge across the boundary. Reuse only independently computed,
    # identical instructor IDs. Do not examine previous students' token arrays.
    for index, (a, b) in enumerate(zip(instructor_ids, full_ids)):
        if a != b:
            return index
    return len(instructor_ids) if len(instructor_ids) < len(full_ids) else 0


MAX_COMMAND = 1024 * 1024
MAX_REPLY = 4096


class _NativeModel:
    """Lives exclusively in the worker with llama.cpp's OpenMP runtime."""
    def __init__(self, library, model_path, letters, context_size):
        self._dll_dir = None
        if os.name == "nt" and (server := shutil.which("llama-server")):
            self._dll_dir = os.add_dll_directory(str(Path(server).resolve().parent))
        self.lib = C.CDLL(str(library))
        int_ptr = C.POINTER(C.c_int32)
        float_ptr = C.POINTER(C.c_float)
        self.lib.startlux_open.argtypes = [C.c_char_p, C.c_int32]
        self.lib.startlux_open.restype = C.c_void_p
        self.lib.startlux_score.argtypes = [C.c_void_p, int_ptr, C.c_int32, C.c_int32,
                                          int_ptr, C.c_int32, float_ptr, int_ptr]
        self.lib.startlux_score.restype = C.c_int32
        self.lib.startlux_cached_tokens.argtypes = [C.c_void_p]
        self.lib.startlux_cached_tokens.restype = C.c_int32
        self.lib.startlux_clear.argtypes = self.lib.startlux_close.argtypes = [C.c_void_p]
        self.lib.startlux_clear.restype = self.lib.startlux_close.restype = None
        self.handle = self.lib.startlux_open(os.fsencode(model_path), context_size)
        if not self.handle:
            raise RuntimeError("Could not initialize the verified StartLux model with the installed llama.cpp library.")
        self.letters = letters
        self.context_size = context_size

    def letter_logprobs(self, ids, count, prefix_length=0):
        if (not isinstance(ids, list) or not 0 < len(ids) < self.context_size
                or any(type(i) is not int or not 0 <= i < 2**31 for i in ids)
                or type(count) is not int or not 2 <= count <= len(self.letters)
                or type(prefix_length) is not int or not 0 <= prefix_length < len(ids)):
            raise ValueError("Invalid local scoring command.")
        tokens = (C.c_int32 * len(ids))(*ids)
        letters = (C.c_int32 * count)(*self.letters[:count])
        probs = (C.c_float * count)()
        reused = C.c_int32()
        code = self.lib.startlux_score(self.handle, tokens, len(ids), prefix_length,
                                      letters, count, probs, C.byref(reused))
        if code or not 0 <= reused.value <= prefix_length:
            self.clear()
            raise RuntimeError("Native StartLux inference failed.")
        return {"values": list(probs), "reused": reused.value,
                "populated": self.lib.startlux_cached_tokens(self.handle) > 0}

    def clear(self):
        self.lib.startlux_clear(self.handle)

    def close(self):
        if self.handle:
            self.lib.startlux_close(self.handle)
            self.handle = None
        if self._dll_dir:
            self._dll_dir.close()


def _serve_pipe():
    # Preserve the reply pipe separately. Native libraries occasionally write
    # directly to stdout; they must not corrupt the protocol or record input.
    out = os.fdopen(os.dup(sys.stdout.fileno()), "wb", buffering=0)
    with open(os.devnull, "wb") as quiet:
        os.dup2(quiet.fileno(), sys.stdout.fileno())
        os.dup2(quiet.fileno(), sys.stderr.fileno())
    model = None
    try:
        _, library, path, count, letters_json = sys.argv
        model = _NativeModel(library, path, json.loads(letters_json), int(count))
        out.write(b'{"ready":true}\n')
        while True:
            line = sys.stdin.buffer.readline(MAX_COMMAND + 1)
            if not line:
                break
            if len(line) > MAX_COMMAND or not line.endswith(b"\n"):
                raise ValueError
            cmd = json.loads(line)
            if isinstance(cmd, dict) and set(cmd) == {"score", "count", "prefix"}:
                reply = model.letter_logprobs(cmd["score"], cmd["count"], cmd["prefix"])
            elif cmd == {"clear": True}:
                model.clear()
                reply = {"cleared": True}
            else:
                raise ValueError
            out.write(json.dumps(reply, allow_nan=False).encode() + b"\n")
            # Release the writer's token array and serialized command before
            # blocking for another request on this long-lived worker.
            del cmd, line, reply
    except Exception:
        try:
            out.write(b'{"failed":true}\n')
        except OSError:
            pass
    finally:
        if model is not None:
            model.close()
        out.close()


class NativeCompletion:
    """The wrapper uses PyTorch; llama.cpp runs in a separate stdlib process."""
    def __init__(self, library, model_path, letters, context_size):
        self.process = subprocess.Popen(
            [sys.executable, "-I", "-S", "-B", str(Path(__file__).resolve()),
             str(library), str(model_path), str(context_size), json.dumps(letters)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self._replies = Queue(maxsize=1)
        self.reader = Thread(target=self._read_replies, daemon=True)
        self.reader.start()
        self.generation = 1 + secrets.randbits(62)
        self.key = None
        self.populated = False
        self.reused = 0
        try:
            if self._receive(170) != {"ready": True}:
                raise RuntimeError("The isolated local llama.cpp process could not start.")
            # Loading the weights can succeed even if the backend cannot
            # create a context or decode. Fail before the wrapper advertises
            # readiness so automatic mode can still use the ordinary server.
            self.letter_logprobs(letters[:2], 2, 0)
            if self.populated or self.reused:
                raise RuntimeError("The synthetic startup check must leave the cache empty.")
        except BaseException:
            self.close()
            raise

    def _read_replies(self):
        try:
            while line := self.process.stdout.readline(MAX_REPLY + 1):
                if len(line) > MAX_REPLY or not line.endswith(b"\n"):
                    break
                self._replies.put(json.loads(line))
                del line
        except (OSError, ValueError):
            pass
        self._replies.put(None)

    def _receive(self, timeout):
        try:
            reply = self._replies.get(timeout=timeout)
        except Empty:
            self.close()
            raise RuntimeError("The isolated local StartLux worker timed out.") from None
        if not isinstance(reply, dict) or "failed" in reply:
            raise RuntimeError("The isolated local StartLux worker stopped.")
        return reply

    def _command(self, payload):
        data = json.dumps(payload, separators=(",", ":")).encode() + b"\n"
        if len(data) > MAX_COMMAND:
            raise ValueError("The local scoring request exceeds the IPC limit.")
        if self.process.poll() is not None:
            raise RuntimeError("The isolated local StartLux worker stopped.")
        self.process.stdin.write(data)
        self.process.stdin.flush()
        return self._receive(900)

    def _forget(self):
        if self._command({"clear": True}) != {"cleared": True}:
            raise RuntimeError("The isolated worker did not confirm cache clearing.")
        self.populated = False
        self.key = None

    def begin(self, assignment_key, generation):
        self.reused = 0
        if not assignment_key or generation != self.generation:
            return False
        if assignment_key != self.key:
            self._forget()
            self.key = assignment_key
        return True

    def letter_logprobs(self, ids, count, prefix_length=0):
        result = self._command({"score": ids, "count": count, "prefix": prefix_length})
        reused, values, populated = result.get("reused"), result.get("values"), result.get("populated")
        if (type(reused) is not int or not 0 <= reused <= prefix_length or type(populated) is not bool
                or not isinstance(values, list) or len(values) != count
                or not all(type(v) in (float, int) and math.isfinite(v) for v in values)):
            self.close()
            raise RuntimeError("The isolated worker returned an invalid scoring reply.")
        self.reused += reused
        self.populated = populated
        return values

    def clear(self):
        self._forget()
        self.generation += 1

    def close(self):
        self.key = None
        self.populated = False
        if not self.process.stdin.closed:
            self.process.stdin.close()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=5)
        if not self.process.stdout.closed:
            self.process.stdout.close()


if __name__ == "__main__":
    _serve_pipe()
