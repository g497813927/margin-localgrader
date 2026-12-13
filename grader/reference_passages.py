"""Preserve source text when selecting passages by their model-visible IDs."""
import re


_MAX_BLOCK_CHARS = 500
_SENTENCE_END = re.compile(r"""(?:[.!?…]+[’”»'")}\]]*(?=\s|$)|[。！？]+[」』”’]*)""")
_WORD_BREAK = re.compile(r"\s+")


def reference_blocks(reference: str) -> list[str]:
    """Split each source line into verbatim blocks, preserving its line ending."""
    blocks = []
    for line in reference.splitlines(keepends=True):
        start = 0
        while len(line) - start > _MAX_BLOCK_CHARS:
            limit = start + _MAX_BLOCK_CHARS
            # Prefer a complete sentence, then a word boundary. An unbroken
            # token can require a hard split to respect the maximum size.
            end = limit
            for pattern in (_SENTENCE_END, _WORD_BREAK):
                boundary = None
                for match in pattern.finditer(line, start, limit):
                    boundary = match.end()
                if boundary is not None:
                    end = boundary
                    break
            if line[end - 1:end + 1] == '\r\n':
                end -= 1
            blocks.append(line[start:end])
            start = end
        blocks.append(line[start:])
    return blocks


def selected_passages(blocks: list[str], payload: object) -> list[str]:
    """Resolve at most three distinct, one-based IDs from a parsed model reply."""
    if not isinstance(payload, dict) or set(payload) != {'passage_ids'}:
        return []
    ids = payload['passage_ids']
    if not isinstance(ids, list) or len(ids) > 3:
        return []
    if any(type(index) is not int or not 1 <= index <= len(blocks) for index in ids):
        return []
    if len(set(ids)) != len(ids):
        return []
    return [blocks[index - 1] for index in ids if blocks[index - 1].strip()]
