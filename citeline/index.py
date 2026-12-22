from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
from typing import Any

from .chunking import Chunk, chunk_markdown
from .tokenize import tokenize

SCHEMA_VERSION = "1.0"
MARKDOWN_SUFFIXES = {".md", ".markdown", ".mdx", ".txt"}
SKIP_DIRECTORIES = {".git", "node_modules", ".venv", "venv", "__pycache__", ".next", "dist", "build", "coverage"}
MAX_FILE_BYTES = 2 * 1024 * 1024


class IndexFormatError(ValueError):
    """Raised when a serialized index is missing, malformed, or from an unsupported schema."""


@dataclass(frozen=True)
class SearchHit:
    rank: int
    score: float
    chunk: Chunk
    snippet: str

    @property
    def citation(self) -> str:
        return self.chunk.citation

    @property
    def heading_path(self) -> tuple[str, ...]:
        return self.chunk.heading_path

    @property
    def source(self) -> str:
        return self.chunk.source

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "score": round(self.score, 6),
            "citation": self.chunk.citation,
            "source": self.chunk.source,
            "start_line": self.chunk.start_line,
            "end_line": self.chunk.end_line,
            "heading_path": list(self.chunk.heading_path),
            "snippet": self.snippet,
            "text": self.chunk.text,
        }


def _make_snippet(text: str, query_tokens: list[str], width: int = 220) -> str:
    tokens = set(query_tokens)
    best_line = ""
    best_overlap = -1
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        line_tokens = set(tokenize(stripped))
        overlap = len(tokens & line_tokens)
        if overlap > best_overlap:
            best_line, best_overlap = stripped, overlap
    collapsed = " ".join(best_line.split())
    if not collapsed:
        collapsed = " ".join(text.split())
    return collapsed if len(collapsed) <= width else collapsed[: width - 1].rstrip() + "…"


def _collect_files(docs_dir: Path) -> list[tuple[str, Path]]:
    if not docs_dir.is_dir():
        raise IndexFormatError(f"documents path is not a directory: {docs_dir}")
    found: list[tuple[str, Path]] = []
    for current, dirnames, filenames in os.walk(docs_dir, followlinks=False):
        dirnames[:] = sorted(name for name in dirnames if name not in SKIP_DIRECTORIES and not name.startswith("."))
        for name in sorted(filenames):
            if name.startswith("."):
                continue
            full = Path(current) / name
            if full.is_symlink() or full.suffix.lower() not in MARKDOWN_SUFFIXES:
                continue
            relative = full.relative_to(docs_dir).as_posix()
            found.append((relative, full))
    return found


class BM25Index:
    """Okapi BM25 over heading-aware chunks. Pure Python, deterministic ordering."""

    def __init__(
        self,
        chunks: list[Chunk],
        *,
        postings: dict[str, list[list[int]]] | None = None,
        doc_lengths: list[int] | None = None,
        documents: int | None = None,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.chunks = [Chunk(**{**chunk.__dict__, "index": idx}) for idx, chunk in enumerate(chunks)]
        self.k1 = k1
        self.b = b
        self.documents = documents if documents is not None else len({chunk.source for chunk in self.chunks})
        if postings is None or doc_lengths is None:
            self.postings, self.doc_lengths = self._build_postings(self.chunks)
        else:
            self.postings, self.doc_lengths = postings, doc_lengths
        if len(self.doc_lengths) != len(self.chunks):
            raise IndexFormatError("doc_lengths length does not match chunks length")
        self.avgdl = sum(self.doc_lengths) / len(self.doc_lengths) if self.doc_lengths else 0.0

    @staticmethod
    def _build_postings(chunks: list[Chunk]) -> tuple[dict[str, list[list[int]]], list[int]]:
        postings: dict[str, list[list[int]]] = defaultdict(list)
        lengths: list[int] = []
        for idx, chunk in enumerate(chunks):
            counts = Counter(tokenize("\n".join([*chunk.heading_path, chunk.text])))
            lengths.append(sum(counts.values()))
            for term, frequency in counts.items():
                postings[term].append([idx, frequency])
        return dict(postings), lengths

    def search(self, query: str, *, top_k: int = 5) -> list[SearchHit]:
        if not isinstance(top_k, int) or isinstance(top_k, bool) or not 1 <= top_k <= 50:
            raise ValueError("top_k must be an integer between 1 and 50")
        query_tokens = tokenize(query)
        if not query_tokens or not self.chunks or self.avgdl == 0:
            return []
        n_docs = len(self.chunks)
        scores: dict[int, float] = defaultdict(float)
        for term in query_tokens:
            posting = self.postings.get(term)
            if not posting:
                continue
            df = len(posting)
            idf = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
            for chunk_index, term_frequency in posting:
                dl = self.doc_lengths[chunk_index]
                denominator = term_frequency + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                scores[chunk_index] += idf * (term_frequency * (self.k1 + 1) / denominator)
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:top_k]
        hits: list[SearchHit] = []
        for rank, (chunk_index, score) in enumerate(ranked, start=1):
            chunk = self.chunks[chunk_index]
            hits.append(
                SearchHit(
                    rank=rank,
                    score=score,
                    chunk=chunk,
                    snippet=_make_snippet(chunk.text, query_tokens),
                )
            )
        return hits

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "stats": {
                "documents": self.documents,
                "chunks": len(self.chunks),
                "vocabulary": len(self.postings),
                "avg_chunk_tokens": round(self.avgdl, 4),
            },
            "params": {"k1": self.k1, "b": self.b},
            "chunks": [chunk.to_dict() for chunk in self.chunks],
            "doc_lengths": self.doc_lengths,
            "postings": {term: self.postings[term] for term in sorted(self.postings)},
        }

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def from_dict(cls, data: Any) -> "BM25Index":
        if not isinstance(data, dict):
            raise IndexFormatError("index root must be a JSON object")
        if data.get("schema_version") != SCHEMA_VERSION:
            raise IndexFormatError(f"unsupported index schema_version: {data.get('schema_version')!r}")
        try:
            chunks = [Chunk.from_dict(item) for item in data["chunks"]]
            doc_lengths = data["doc_lengths"]
            postings = data["postings"]
            stats = data.get("stats", {})
            params = data.get("params", {})
        except (KeyError, TypeError, ValueError) as error:
            raise IndexFormatError(f"malformed index: {error}") from error
        if not isinstance(doc_lengths, list) or not all(isinstance(value, int) and value >= 0 for value in doc_lengths):
            raise IndexFormatError("doc_lengths must be a list of non-negative integers")
        if not isinstance(postings, dict):
            raise IndexFormatError("postings must be an object")
        for term, posting in postings.items():
            if not isinstance(posting, list):
                raise IndexFormatError(f"posting list for {term!r} must be a list")
            for pair in posting:
                if (
                    not isinstance(pair, list)
                    or len(pair) != 2
                    or not all(isinstance(value, int) and not isinstance(value, bool) for value in pair)
                    or not 0 <= pair[0] < len(chunks)
                    or pair[1] < 1
                ):
                    raise IndexFormatError(f"invalid posting entry for {term!r}")
        documents = stats.get("documents", len({chunk.source for chunk in chunks})) if isinstance(stats, dict) else None
        try:
            k1 = float(params.get("k1", 1.5)) if isinstance(params, dict) else 1.5
            b = float(params.get("b", 0.75)) if isinstance(params, dict) else 0.75
        except (TypeError, ValueError) as error:
            raise IndexFormatError("invalid BM25 parameters") from error
        return cls(chunks, postings=postings, doc_lengths=doc_lengths, documents=documents, k1=k1, b=b)


def build_index(docs_dir: str | Path, *, max_lines: int = 40) -> BM25Index:
    docs_dir = Path(docs_dir)
    files = _collect_files(docs_dir)
    chunks: list[Chunk] = []
    seen_sources: set[str] = set()
    for relative, full in files:
        if full.stat().st_size > MAX_FILE_BYTES:
            raise IndexFormatError(f"file exceeds {MAX_FILE_BYTES} bytes: {relative}")
        try:
            text = full.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError as error:
            raise IndexFormatError(f"file is not valid UTF-8: {relative} ({error})") from error
        new_chunks = chunk_markdown(text, relative, max_lines=max_lines)
        if new_chunks:
            chunks.extend(new_chunks)
            seen_sources.add(relative)
    return BM25Index(chunks, documents=len({chunk.source for chunk in chunks}))


def load_index(path: str | Path) -> BM25Index:
    try:
        raw = Path(path).read_text(encoding="utf-8")
    except OSError as error:
        raise IndexFormatError(f"cannot read index {path}: {error}") from error
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as error:
        raise IndexFormatError(f"index {path} is not valid JSON: {error.msg}") from error
    return BM25Index.from_dict(data)
