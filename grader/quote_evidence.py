"""Constrain generated evidence to excerpts of the complete source in memory."""
from copy import deepcopy
import re


def constrain_evidence(schema: dict, submission_text: str) -> dict:
    """Return a schema whose evidence choices are exact source excerpts.

    Never rewrite, normalize, or sample the source. Long sentences without a
    short excerpt remain in the assessment prompt, even when not quoteable.
    Independent validation must still check any returned quote against source.
    """
    result = deepcopy(schema)
    evidence = result.get("properties", {}).get("evidence")
    if evidence is not None:
        quotes = list(dict.fromkeys(part.strip() for part in
            re.findall(r"\S.*?(?:[.!?](?=\s|$)|\n|$)", submission_text, re.DOTALL)
            if 0 < len(part.strip()) <= 800))
        if quotes:
            evidence["items"] = {"type": "string", "enum": quotes}
        else:
            evidence["maxItems"] = 0
    return result
