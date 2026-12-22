from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

from .context import build_context
from .index import BM25Index, IndexFormatError, build_index, load_index


def _positive_int(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be an integer") from error
    if value < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="citeline",
        description="Inspectable Markdown retrieval with heading-aware chunks and line-level citations.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    index_cmd = sub.add_parser("index", help="build a BM25 index from a folder of Markdown/text notes")
    index_cmd.add_argument("--docs", required=True, type=Path, help="folder containing .md/.markdown/.mdx/.txt files")
    index_cmd.add_argument("--out", required=True, type=Path, help="path for the serialized JSON index")
    index_cmd.add_argument("--max-lines", type=_positive_int, default=40, help="maximum lines per chunk (default 40)")

    search_cmd = sub.add_parser("search", help="query an index and print cited passages")
    search_cmd.add_argument("--index", dest="index_path", required=True, type=Path)
    search_cmd.add_argument("--query", required=True)
    search_cmd.add_argument("--top-k", type=_positive_int, default=5)
    search_cmd.add_argument("--json", action="store_true", help="emit machine-readable JSON")

    context_cmd = sub.add_parser("context", help="assemble cited top passages into an LLM-ready context block")
    context_cmd.add_argument("--index", dest="index_path", required=True, type=Path)
    context_cmd.add_argument("--query", required=True)
    context_cmd.add_argument("--top-k", type=_positive_int, default=5)
    context_cmd.add_argument("--max-chars", type=_positive_int, default=4000)
    context_cmd.add_argument("--out", type=Path, help="write context to this file instead of stdout")
    return parser


def _print_hits(hits: list, as_json: bool) -> None:
    if as_json:
        print(json.dumps([hit.to_dict() for hit in hits], ensure_ascii=False, indent=2))
        return
    if not hits:
        print("No matching passages.")
        return
    for hit in hits:
        heading = " › ".join(hit.chunk.heading_path) or "untitled"
        print(f"{hit.rank}. [{hit.chunk.citation}]  score={hit.score:.4f}")
        print(f"   {heading}")
        print(f"   {hit.snippet}")
        if hit is not hits[-1]:
            print()


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)
    try:
        if args.command == "index":
            index = build_index(args.docs, max_lines=args.max_lines)
            if not index.chunks:
                print(f"No indexable Markdown/text files found under {args.docs}", file=sys.stderr)
                return 1
            args.out.parent.mkdir(parents=True, exist_ok=True)
            index.save(args.out)
            stats = index.to_dict()["stats"]
            print(
                f"Indexed {stats['documents']} files → {stats['chunks']} chunks, "
                f"{stats['vocabulary']} terms → {args.out}"
            )
            return 0
        if args.command == "search":
            if args.top_k > 50:
                raise ValueError("top_k must be <= 50")
            index: BM25Index = load_index(args.index_path)
            hits = index.search(args.query, top_k=args.top_k)
            _print_hits(hits, args.json)
            return 0
        if args.command == "context":
            if args.top_k > 50:
                raise ValueError("top_k must be <= 50")
            hits = load_index(args.index_path).search(args.query, top_k=args.top_k)
            text = build_context(hits, max_chars=args.max_chars)
            if args.out:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(text, encoding="utf-8", newline="\n")
                print(f"Wrote {len(hits)} cited passage(s) → {args.out}")
            else:
                sys.stdout.write(text)
            return 0
        return 1
    except (IndexFormatError, ValueError, OSError) as error:
        print(f"citeline: error: {error}", file=sys.stderr)
        return 1
