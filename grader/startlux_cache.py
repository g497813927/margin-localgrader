"""Optional instructor-only cache protocol on the bundled StartLux loopback port."""
from dataclasses import dataclass
import json

import httpx

from . import assignment_cache

BASE_URL = "http://127.0.0.1:1236"
DECISION_ENDPOINT = BASE_URL + "/v1/systemone"
MODEL = "startlux-decision-4b-q8"
REVISION = "c08b2c12095f8e743a2d90e02963485d65b379a5"
ALIASES = {MODEL, "StartLux-Decision-v1-4B-Q8_0", "startlux-models/StartLux-Decision-v1-4B-Q8_0-GGUF"}
PROTOCOL = "startlux-prefix-v1"


class CacheUnavailable(Exception):
    """The runtime did not confirm the requested cache operation."""


@dataclass(frozen=True)
class CacheState:
    generation: int
    populated: bool


def _state(client, *, clear=False):
    path = "/prefix-cache/clear" if clear else "/prefix-cache"
    try:
        with client.stream("POST" if clear else "GET", BASE_URL + path,
                           **({"json": {}} if clear else {})) as response:
            if response.status_code == 404 and not clear:
                return None  # Original standalone StartLux has no native cache.
            if response.status_code != 200:
                raise CacheUnavailable()
            data = bytearray()
            for chunk in response.iter_bytes(chunk_size=2048):
                if len(data) + len(chunk) > 4096:
                    raise CacheUnavailable()
                data.extend(chunk)
        value = json.loads(data)
    except httpx.ConnectError as exc:
        cause = exc.__cause__
        if not clear and (isinstance(cause, ConnectionRefusedError) or
                          any(isinstance(reason, ConnectionRefusedError) for reason in getattr(cause, "args", ()))):
            return None  # No process is listening at the reserved local address.
        raise CacheUnavailable() from exc
    except (httpx.HTTPError, ValueError, UnicodeError, RecursionError) as exc:
        raise CacheUnavailable() from exc
    if (not isinstance(value, dict) or value.get("protocol") != PROTOCOL
            or value.get("model") != MODEL or value.get("revision") != REVISION
            or type(value.get("populated")) is not bool or type(value.get("generation")) is not int
            or not 0 <= value["generation"] < 2**63):
        raise CacheUnavailable()
    return CacheState(value["generation"], value["populated"])


def _client():
    return httpx.Client(trust_env=False, follow_redirects=False, timeout=httpx.Timeout(3.0, connect=0.5))


def status(*, clear=False):
    # The destination is fixed. Never follow redirects or send student data,
    # keys or cookies to this administrative interface.
    with _client() as client:
        before = _state(client)
        if not clear or before is None:
            return before
        after = _state(client, clear=True)
        if after.populated or after.generation <= before.generation:
            raise CacheUnavailable()
        return after


def inference_headers(request):
    settings = request.settings
    if (settings.provider != "systemone" or settings.endpoint != DECISION_ENDPOINT
            or settings.model not in ALIASES or not assignment_cache.request_is_current()):
        return None
    try:
        runtime = status()
    except CacheUnavailable:
        return None  # Acquisition is optional. Use the ordinary cold inference path.
    if runtime is None or not assignment_cache.request_is_current():
        return None
    material = assignment_cache.for_assignment(request.assignment_details, request.rubric,
                                               request.grading_guidance, request.submission_type)
    return {"X-Margin-Assignment-Key": material.identity,
            "X-Margin-Prefix-Generation": str(runtime.generation)}
