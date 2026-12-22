from __future__ import annotations

from .index import SearchHit

_PREFACE = (
    "# Retrieved context\n\n"
    "Cite passages with their bracketed line references. Only the evidence below is in scope.\n\n"
)


def build_context(hits: list[SearchHit], *, max_chars: int = 4000) -> str:
    """Assemble top hits into a bounded, citation-preserving Markdown context block."""
    if not isinstance(max_chars, int) or isinstance(max_chars, bool) or max_chars < 200:
        raise ValueError("max_chars must be an integer >= 200")
    if not hits:
        return _PREFACE + "_No matching passages._\n"
    parts = [_PREFACE]
    used = len(_PREFACE)
    included = 0
    truncated = False
    for hit in hits:
        heading = " › ".join(hit.chunk.heading_path) or "untitled"
        header = f"## [{hit.rank}] {hit.chunk.citation}\n\n**Section:** {heading}\n\n"
        body = hit.chunk.text.strip() + "\n\n"
        remaining = max_chars - used - len(header)
        if remaining <= 0:
            truncated = True
            break
        if len(body) > remaining:
            body = body[: max(0, remaining - 2)].rstrip() + "…\n\n"
            truncated = True
        parts.append(header + body)
        used += len(header) + len(body)
        included += 1
        if truncated:
            break
    if truncated and included < len(hits):
        footer = f"_Context budget reached: included {included} of {len(hits)} retrieved passages._\n"
        if used + len(footer) <= max_chars:
            parts.append(footer)
    return "".join(parts).rstrip() + "\n"
