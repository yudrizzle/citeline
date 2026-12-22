from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")


@dataclass(frozen=True)
class Chunk:
    source: str
    start_line: int
    end_line: int
    heading_path: tuple[str, ...]
    text: str
    index: int = field(default=0, compare=False)

    @property
    def citation(self) -> str:
        span = f"L{self.start_line}" if self.start_line == self.end_line else f"L{self.start_line}-L{self.end_line}"
        return f"{self.source}#{span}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "source": self.source,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "heading_path": list(self.heading_path),
            "text": self.text,
            "citation": self.citation,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Chunk":
        return cls(
            source=data["source"],
            start_line=int(data["start_line"]),
            end_line=int(data["end_line"]),
            heading_path=tuple(data.get("heading_path", [])),
            text=data["text"],
            index=int(data.get("index", 0)),
        )


def _sections(text: str) -> list[tuple[int, tuple[str, ...], list[str]]]:
    """Split Markdown into heading-aware sections while ignoring headings inside code fences."""
    lines = text.splitlines()
    sections: list[tuple[int, tuple[str, ...], list[str]]] = []
    heading_stack: list[tuple[int, str]] = []
    current_path: tuple[str, ...] = ()
    current_lines: list[str] = []
    current_start = 1
    active_fence: str | None = None

    def flush() -> None:
        nonlocal current_lines
        if any(line.strip() for line in current_lines):
            sections.append((current_start, current_path, current_lines))
        current_lines = []

    for line_number, line in enumerate(lines, start=1):
        fence_match = _FENCE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)[0]
            if active_fence is None:
                active_fence = marker
            elif active_fence == marker:
                active_fence = None
        heading_match = None if active_fence is not None else _HEADING_RE.match(line)
        if heading_match:
            flush()
            level = len(heading_match.group(1))
            title = heading_match.group(2).strip()
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
            current_path = tuple(item[1] for item in heading_stack)
            current_start = line_number
            current_lines = [line]
        else:
            if not current_lines:
                current_start = line_number
            current_lines.append(line)
    flush()
    return sections


def _window_bounds(lines: list[str], max_lines: int, start: int) -> int:
    """Pick an end index <= start + max_lines, preferring a paragraph boundary in the back half."""
    hard_end = min(len(lines), start + max_lines)
    if hard_end == len(lines):
        return hard_end
    last_blank = None
    for index in range(start, hard_end):
        if not lines[index].strip():
            last_blank = index
    if last_blank is not None and last_blank + 1 - start >= max(1, max_lines // 2):
        return last_blank + 1
    return hard_end


def chunk_markdown(text: str, source: str, *, max_lines: int = 40) -> list[Chunk]:
    """Create deterministic, heading-aware chunks with exact inclusive 1-based line ranges."""
    if not isinstance(max_lines, int) or isinstance(max_lines, bool) or max_lines < 1:
        raise ValueError("max_lines must be a positive integer")
    chunks: list[Chunk] = []
    for section_start, heading_path, section_lines in _sections(text):
        cursor = 0
        while cursor < len(section_lines):
            end = _window_bounds(section_lines, max_lines, cursor)
            # Move leading/trailing blank lines outside the reported span.
            first = cursor
            while first < end and not section_lines[first].strip():
                first += 1
            last = end - 1
            while last >= first and not section_lines[last].strip():
                last -= 1
            if first <= last:
                selected = section_lines[first : last + 1]
                chunks.append(
                    Chunk(
                        source=source,
                        start_line=section_start + first,
                        end_line=section_start + last,
                        heading_path=heading_path,
                        text="\n".join(selected),
                    )
                )
            cursor = end
    return chunks
