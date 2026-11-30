"""Advisory inference through an existing, licensed, local Apple fm server.

Margin never starts/stops the user's server or accepts a license. Generation
uses only the reserved on-device `system` model. No transcripts or input files
are written; the CLI is used only for license status and exact token counting.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import re
import subprocess
from urllib.parse import urlsplit

import httpx

FM = "/usr/bin/fm"
DEFAULT_ENDPOINT = "http://127.0.0.1:1976"
MODEL_NAME = "Apple Foundation Models · system (local)"
MAX_INPUT_TOKENS = 6000  # Room for schema, framing and output within 8,192.
MAX_OUTPUT_BYTES = 256000


class Unavailable(RuntimeError):
    pass


def validate_endpoint(value):
    try:
        url = urlsplit(value)
        if (url.scheme != "http" or url.hostname not in {"127.0.0.1", "localhost", "::1"}
                or url.username is not None or url.password is not None or url.query or url.fragment
                or url.path not in {"", "/"} or (url.port is not None and not 1 <= url.port <= 65535)):
            raise ValueError
        host = "[::1]" if url.hostname == "::1" else "127.0.0.1"
        return f"http://{host}:{url.port or 80}"
    except (ValueError, TypeError):
        raise ValueError("Use an HTTP loopback address for the existing fm server, without a path or credentials.") from None


def _cli(arguments, *, text=""):
    env = {key: os.environ[key] for key in ("TMPDIR", "USER", "LOGNAME") if key in os.environ}
    env.update(PATH="/usr/bin:/bin:/usr/sbin:/sbin", LANG="en_US.UTF-8", LC_ALL="en_US.UTF-8")
    try:
        result = subprocess.run([FM, *arguments], input=text.encode("utf-8"),
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                timeout=15, env=env, check=False)
        if len(result.stdout) > 16000:
            raise ValueError
        return result.returncode, result.stdout.decode("utf-8")
    except (OSError, subprocess.TimeoutExpired, ValueError):
        # Diagnostics can echo input. Never return or log them.
        raise Unavailable("Could not check the local Apple fm service. Scores are unchanged.") from None


def is_supported():
    """Host capability only: no license reads, model requests, or downloads."""
    return platform.system() == "Darwin" and platform.machine() == "arm64" and Path(FM).is_file()


def _license():
    if not is_supported():
        raise Unavailable("Apple fm requires macOS 27 or later on Apple Silicon. Use local Ollama on other platforms.")
    code, output = _cli(["license", "--status"])
    match = re.fullmatch(r"Agreed to license (FM\d+ version \d+(?:\.\d+)+) on .+\.?", output.strip())
    if code or not match:
        raise Unavailable("Review and accept Apple's terms yourself in Terminal with sudo /usr/bin/fm license, then check again. Margin never accepts a license for you.")
    return match.group(1)


def _client():
    return httpx.Client(trust_env=False, follow_redirects=False,
                        timeout=httpx.Timeout(120.0, connect=3.0))


def _json(client, endpoint, method, path, *, body=None, limit=16000):
    try:
        with client.stream(method, endpoint + path, json=body) as response:
            status_code = response.status_code
            data = bytearray()
            for chunk in response.iter_bytes(chunk_size=8192):
                if len(data) + len(chunk) > limit:
                    raise Unavailable("The local fm response exceeded the size limit.")
                data.extend(chunk)
    except httpx.HTTPError:
        raise Unavailable("Cannot reach the local fm server. Start it yourself with fm serve --host 127.0.0.1, then check again.") from None
    try:
        value = json.loads(data)
    except (ValueError, RecursionError):
        raise Unavailable("The local fm server returned invalid JSON.") from None
    if status_code != 200:
        error = value.get("error") if isinstance(value, dict) else None
        if isinstance(error, dict) and error.get("message") == "The model's safety guardrails were triggered.":
            raise Unavailable("Apple's on-device model declined this explanation under its safety guardrails. Scores are unchanged. You can select local Ollama instead.")
        raise Unavailable("The local fm server rejected the request. Check the on-device model and input length. Scores are unchanged.")
    if not isinstance(value, dict) or value.get("error"):
        raise Unavailable("The local fm server returned an invalid response.")
    return value


def _verify_server(client, endpoint):
    health = _json(client, endpoint, "GET", "/health")
    models = health.get("models")
    if (health.get("status") != "fm serve is running" or not isinstance(models, list)
            or not any(isinstance(item, dict) and item.get("name") == "system"
                       and item.get("available") is True for item in models)):
        raise Unavailable("The local server does not report an available Apple on-device system model.")
    models = _json(client, endpoint, "GET", "/v1/models").get("data")
    if not isinstance(models, list) or not any(isinstance(item, dict) and item.get("id") == "system"
                                             and item.get("owned_by") == "Apple" for item in models):
        raise Unavailable("Could not verify the Apple system model on the local fm server.")


def status(endpoint=DEFAULT_ENDPOINT):
    endpoint = validate_endpoint(endpoint)
    result = {"provider": "apple_fm", "model": MODEL_NAME, "endpoint": endpoint, "ready": False}
    try:
        result["license_version"] = _license()
        with _client() as client:
            _verify_server(client, endpoint)
        return {**result, "ready": True, "message": "License accepted; existing fm server is ready. Explanations use the on-device system model."}
    except Unavailable as exc:
        return {**result, "message": str(exc)}


def _schema_for_fm(schema):
    # fm interprets Pydantic's per-field titles as named Swift types and rejects
    # ordinary strings with titles. Keep the constraints; remove annotations.
    if isinstance(schema, dict):
        return {key: _schema_for_fm(value) for key, value in schema.items() if key != "title"}
    if isinstance(schema, list):
        return [_schema_for_fm(value) for value in schema]
    return schema


def _response_schema(schema, submission_text):
    result = _schema_for_fm(schema)
    if "properties" in result:
        result["x-order"] = list(result["properties"])
    evidence = result.get("properties", {}).get("evidence")
    if evidence is not None:
        if submission_text is None:
            raise Unavailable("The original evidence is required for an Apple explanation.")
        # Guided generation may paraphrase free-form quotes. Restrict this
        # field to exact source sentences; the full submission remains in the
        # prompt. Long sentences are not cut into potentially misleading quotes.
        quotes = list(dict.fromkeys(part.strip() for part in
            re.findall(r"\S.*?(?:[.!?](?=\s|$)|\n|$)", submission_text, re.DOTALL)
            if 0 < len(part.strip()) <= 800))
        if quotes:
            evidence["items"] = {"type": "string", "enum": quotes}
        else:
            evidence["maxItems"] = 0
    return result


def generate(messages, schema, *, endpoint=DEFAULT_ENDPOINT, submission_text=None):
    endpoint = validate_endpoint(endpoint)
    _license()  # Recheck at use, including after loading someone else's settings.
    instructions, prompt = messages[0]["content"], messages[1]["content"]
    wire_schema = _response_schema(schema, submission_text)
    # Include the complete schema/quote vocabulary in the conservative budget.
    counted_text = prompt + "\n" + json.dumps(wire_schema, ensure_ascii=False)
    code, count = _cli(["count-tokens", "--quiet", "--instructions", instructions], text=counted_text)
    if code or not count.strip().isdigit() or int(count.strip()) <= 0:
        raise Unavailable("Could not verify the complete Apple fm input length. Nothing was truncated.")
    if int(count.strip()) > MAX_INPUT_TOKENS:
        raise Unavailable("This explanation exceeds Apple's local input budget. Select local Ollama for this submission; no text was truncated and scores are unchanged.")
    with _client() as client:
        _verify_server(client, endpoint)
        output = _json(client, endpoint, "POST", "/v1/chat/completions", limit=MAX_OUTPUT_BYTES, body={
            "model": "system", "messages": messages, "stream": False,
            "temperature": 0, "max_tokens": 768,
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "MarginRubricReview", "strict": True, "schema": wire_schema}},
        })
    choices, usage = output.get("choices"), output.get("usage")
    if (output.get("model") != "system" or output.get("truncated")
            or not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict)
            or choices[0].get("finish_reason") != "stop" or not isinstance(usage, dict)
            or type(usage.get("prompt_tokens")) is not int or not 0 < usage["prompt_tokens"] < 8192):
        raise Unavailable("The local fm server did not return a complete on-device explanation. Scores are unchanged.")
    message = choices[0].get("message")
    if (not isinstance(message, dict) or message.get("role") != "assistant" or message.get("tool_calls")
            or message.get("refusal") or not isinstance(message.get("content"), str)):
        raise Unavailable("Apple's local model did not return a usable explanation.")
    return MODEL_NAME, message["content"]
