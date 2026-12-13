"""Constrain generated evidence to excerpts of the complete source in memory."""
from copy import deepcopy
import re


# Full-width sentence terminators need no following space. Retain closing
# quotation marks and brackets in the source slice, including mixed scripts.
_CLOSERS = r"""["'”’»」』】）》〉〕)\]]*"""
_BOUNDARY = re.compile(rf"[。｡！？]+{_CLOSERS}|[.!?]{_CLOSERS}(?=\s|$)|[\r\n]+|\Z")


def _excerpts(text):
    start = 0
    for boundary in _BOUNDARY.finditer(text):
        end = boundary.end()
        excerpt = text[start:end].strip()
        if 0 < len(excerpt) <= 800:
            yield excerpt
        start = end


def constrain_evidence(schema: dict, submission_text: str) -> dict:
    """Return a schema whose evidence choices are exact source excerpts.

    Never rewrite, normalize, or sample the source. Long sentences without a
    short excerpt remain in the assessment prompt, even when not quoteable.
    Independent validation must still check any returned quote against source.
    """
    result = deepcopy(schema)
    evidence = result.get("properties", {}).get("evidence")
    if evidence is not None:
        quotes = list(dict.fromkeys(_excerpts(submission_text)))
        if quotes:
            evidence["items"] = {"type": "string", "enum": quotes}
        else:
            evidence["maxItems"] = 0
    return result
