#!/usr/bin/env python3
"""Serve the verified Laya/Vega engine locally, without downloads or request logs."""
import argparse
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import ctypes
import json
import logging
import os
from pathlib import Path
import re
import sys
import threading

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from grader.vega_runtime import (DEFAULT_CONTEXT, DEFAULT_MODEL_DIR, DEFAULT_READER_DIR,
                                 MAX_CONTEXT, MODEL_NAME, READER_REVISION, REVISION,
                                 ContextExceeded, QuestionTooLong,
                                 infer_complete, load_runtime, validate_context)

MAX_BODY_BYTES = 1_000_000
MAX_STATE_CHARS = 200_000


def configure_offline():
    os.environ.update({
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
        "DO_NOT_TRACK": "1", "OTEL_SDK_DISABLED": "true", "TOKENIZERS_PARALLELISM": "false",
        "PYTORCH_ENABLE_MPS_FALLBACK": "0", "PYTHONDONTWRITEBYTECODE": "1",
    })
    sys.dont_write_bytecode = True
    logging.disable(logging.CRITICAL)
    from grader.privacy import install_network_guard
    install_network_guard()


@contextmanager
def silence_process():
    """Silence Python and native output for the whole single-worker lifetime."""
    for stream in (sys.stdout, sys.stderr):
        stream.flush()
    saved = []
    try:
        with open(os.devnull, "w", encoding="utf-8") as sink:
            for fd in (1, 2):
                saved.append((fd, os.dup(fd)))
                os.dup2(sink.fileno(), fd)
            with redirect_stdout(sink), redirect_stderr(sink):
                try:
                    yield
                finally:
                    sink.flush()
                    runtime = ctypes.CDLL("ucrtbase.dll" if sys.platform == "win32" else None)
                    runtime.fflush.argtypes = [ctypes.c_void_p]
                    runtime.fflush.restype = ctypes.c_int
                    runtime.fflush(None)
    finally:
        for fd, original in reversed(saved):
            try:
                os.dup2(original, fd)
            finally:
                os.close(original)


def validate_request(body):
    if not isinstance(body, dict) or set(body) != {"model", "state", "questions"}:
        raise ValueError()
    if body["model"] != MODEL_NAME:
        raise ValueError()
    state, questions = body["state"], body["questions"]
    if not isinstance(state, str) or not state.strip() or len(state) > MAX_STATE_CHARS:
        raise ValueError()
    if not isinstance(questions, dict) or not 1 <= len(questions) <= 32:
        raise ValueError()
    for key, question in questions.items():
        if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", key):
            raise ValueError()
        if not isinstance(question, dict) or set(question) != {"type", "instructions", "criteria"}:
            raise ValueError()
        if not isinstance(question["instructions"], str) or not question["instructions"].strip():
            raise ValueError()
        kind, criteria = question["type"], question["criteria"]
        if kind == "choice":
            if (not isinstance(criteria, dict) or not 2 <= len(criteria) <= 255
                    or any(not isinstance(k, str) or not k or not isinstance(v, (str, type(None)))
                           for k, v in criteria.items())):
                raise ValueError()
        elif kind == "score":
            if (not isinstance(criteria, list) or not 2 <= len(criteria) <= 10
                    or any(not isinstance(level, str) or not level for level in criteria)):
                raise ValueError()
        else:
            raise ValueError()
    return state, questions


def create_app(agent, max_context=DEFAULT_CONTEXT, device="cpu"):
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse
    from starlette.concurrency import run_in_threadpool
    from starlette.middleware.trustedhost import TrustedHostMiddleware
    validate_context(max_context)
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "[::1]"])
    lock = threading.Lock()

    def result(body, status=200):
        return JSONResponse(body, status_code=status,
                            headers={"Cache-Control": "no-store", "Pragma": "no-cache"})

    @app.get("/health")
    def health():
        return result({"ok": True, "model": MODEL_NAME, "revision": REVISION,
                       "reader_revision": READER_REVISION, "device": device,
                       "max_context": max_context, "text_only": True})

    @app.get("/v1/models")
    def models():
        return result({"object": "list", "data": [{"id": MODEL_NAME, "object": "model"}]})

    @app.post("/v1/systemone")
    async def system_one(request: Request):
        if request.headers.get("content-type", "").split(";", 1)[0].strip() != "application/json":
            return result({"error": "JSON requests are required."}, 415)
        try:
            raw = bytearray()
            async for chunk in request.stream():
                raw.extend(chunk)
                if len(raw) > MAX_BODY_BYTES:
                    return result({"error": "Request exceeds the local size limit."}, 413)
            state, questions = validate_request(json.loads(raw))
        except Exception:
            return result({"error": "Invalid text-only SystemOne request."}, 422)
        if not lock.acquire(blocking=False):
            return result({"error": "The local model is busy."}, 409)
        try:
            return result(await run_in_threadpool(infer_complete, agent, state, questions, max_context))
        except ContextExceeded:
            return result({"error": "Input exceeds the complete-input token limit; nothing was graded."}, 422)
        except QuestionTooLong:
            return result({"error": "Vega allows 256 instruction tokens and 32 tokens per rubric level; shorten the decision question or level wording. Nothing was graded."}, 422)
        except Exception:
            return result({"error": "Local decision inference failed; no grade was assigned."}, 500)
        finally:
            lock.release()
    return app


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--reader-dir", type=Path, default=DEFAULT_READER_DIR)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"),
                        default="mps" if sys.platform == "darwin" else "cpu")
    parser.add_argument("--max-context", type=int, default=DEFAULT_CONTEXT)
    parser.add_argument("--port", type=int, default=1239)
    args = parser.parse_args(argv)
    if not 1024 <= args.port <= 65535 or not 256 <= args.max_context <= MAX_CONTEXT:
        parser.error("Use a port from 1024 to 65535 and a context budget from 256 to 73728.")
    configure_offline()
    print("Verifying and loading local Laya/Vega. Runtime and request output are disabled.", flush=True)
    try:
        with silence_process():
            agent = load_runtime(args.model_dir, args.reader_dir, args.device, args.max_context)
            import uvicorn
            uvicorn.run(create_app(agent, args.max_context, args.device), host="127.0.0.1",
                        port=args.port, workers=1, access_log=False, log_config=None)
    except KeyboardInterrupt:
        return 0
    except Exception as exc:
        print(f"Local Laya/Vega stopped ({type(exc).__name__}). Check local files, dependencies, device, or memory.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
