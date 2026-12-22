from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from citeline import BM25Index, Chunk, build_index, chunk_markdown, load_index
from citeline.context import build_context
from citeline.index import IndexFormatError
from citeline.tokenize import tokenize

ROOT = Path(__file__).resolve().parents[1]


class TokenizeTests(unittest.TestCase):
    def test_english_stopwords_and_normalization(self):
        self.assertEqual(tokenize("How do I evaluate RAG retrieval?"), ["evaluate", "rag", "retrieval"])
        self.assertEqual(tokenize("A/B testing, v2 APIs and 10ms latency"), ["testing", "v2", "apis", "10ms", "latency"])

    def test_cjk_characters_are_individual_tokens(self):
        self.assertEqual(tokenize("检索增强生成 RAG"), ["检", "索", "增", "强", "生", "成", "rag"])
        self.assertEqual(tokenize("，。！？"), [])


class ChunkingTests(unittest.TestCase):
    SAMPLE = (
        "# Guide\n"
        "Intro line\n"
        "\n"
        "## Setup\n"
        "Install it.\n"
        "```bash\n"
        "# not a heading\n"
        "echo hi\n"
        "```\n"
        "After code.\n"
        "\n"
        "## Deep Dive\n"
        "More detail.\n"
    )

    def test_heading_aware_chunks_preserve_exact_line_numbers(self):
        lines = self.SAMPLE.splitlines()
        chunks = chunk_markdown(self.SAMPLE, "guide.md", max_lines=40)
        self.assertEqual([(c.start_line, c.end_line) for c in chunks], [(1, 2), (4, 10), (12, 13)])
        self.assertEqual([c.heading_path for c in chunks], [("Guide",), ("Guide", "Setup"), ("Guide", "Deep Dive")])
        for chunk in chunks:
            self.assertEqual(chunk.text, "\n".join(lines[chunk.start_line - 1 : chunk.end_line]))
            self.assertEqual(chunk.source, "guide.md")

    def test_hash_inside_code_fence_is_not_a_heading(self):
        chunks = chunk_markdown(self.SAMPLE, "guide.md")
        setup = next(c for c in chunks if c.heading_path == ("Guide", "Setup"))
        self.assertIn("# not a heading", setup.text)
        self.assertTrue(all("not a heading" not in c.heading_path for c in chunks))

    def test_citation_format_single_line_and_range(self):
        self.assertEqual(Chunk("a.md", 3, 3, (), "x").citation, "a.md#L3")
        self.assertEqual(Chunk("a.md", 3, 8, (), "x").citation, "a.md#L3-L8")

    def test_long_sections_split_without_overlap_or_lost_lines(self):
        text = "a\nb\nc\n\nd\ne\nf\ng\nh\n"
        chunks = chunk_markdown(text, "plain.txt", max_lines=4)
        covered = []
        for chunk in chunks:
            covered.extend(range(chunk.start_line, chunk.end_line + 1))
        expected_lines = [number for number, line in enumerate(text.splitlines(), start=1) if line.strip()]
        self.assertEqual(covered, expected_lines)
        self.assertTrue(all(chunk.end_line - chunk.start_line + 1 <= 4 for chunk in chunks))
        self.assertEqual(chunks[0].text, "a\nb\nc")
        self.assertEqual(chunks[1].start_line, 5)
        self.assertEqual(chunks[2].text, "h")

    def test_invalid_max_lines(self):
        with self.assertRaises(ValueError):
            chunk_markdown("hello", "a.md", max_lines=0)


class IndexTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.docs = Path(self.tmp.name) / "docs"
        self.docs.mkdir()
        (self.docs / "a.md").write_text(
            "# Fruit\n\n## Apples\nApples are red and sweet.\n\n## Orchard\nFarmers grow apples in orchards.\n",
            encoding="utf-8",
        )
        (self.docs / "b.md").write_text("# Bridges\n\nBridges connect roads over rivers.\n", encoding="utf-8")
        (self.docs / "c.md").write_text("# 检索\n\n检索增强生成通过引用提高可信度。\n", encoding="utf-8")
        (self.docs / "ignored.json").write_text('{"text":"apples"}', encoding="utf-8")
        ignored_dir = self.docs / "node_modules"
        ignored_dir.mkdir()
        (ignored_dir / "x.md").write_text("# apples apples apples", encoding="utf-8")

    def test_build_index_skips_non_markdown_and_ignored_directories(self):
        index = build_index(self.docs)
        self.assertEqual(index.documents, 3)
        self.assertEqual({c.source for c in index.chunks}, {"a.md", "b.md", "c.md"})
        self.assertNotIn("apples", " ".join(c.text for c in index.chunks if c.source == "x.md"))

    def test_bm25_ranking_and_exact_citations(self):
        index = build_index(self.docs)
        hits = index.search("Where do farmers grow apples?", top_k=3)
        self.assertTrue(hits)
        top = hits[0]
        self.assertEqual(top.chunk.source, "a.md")
        self.assertEqual(top.heading_path, ("Fruit", "Orchard"))
        self.assertEqual(top.citation, "a.md#L6-L7")
        self.assertIn("Farmers grow apples", top.snippet)
        self.assertGreater(top.score, hits[1].score if len(hits) > 1 else 0)

    def test_cjk_query(self):
        index = build_index(self.docs)
        hits = index.search("引用", top_k=2)
        self.assertEqual(hits[0].chunk.source, "c.md")
        self.assertEqual(hits[0].citation, "c.md#L1-L3")

    def test_empty_or_out_of_vocabulary_query(self):
        index = build_index(self.docs)
        self.assertEqual(index.search("how do the and"), [])
        self.assertEqual(index.search("quantum entanglement"), [])

    def test_round_trip_serialization_keeps_ranking(self):
        original = build_index(self.docs)
        path = Path(self.tmp.name) / "index.json"
        original.save(path)
        restored = load_index(path)
        before = original.search("bridges rivers", top_k=3)
        after = restored.search("bridges rivers", top_k=3)
        self.assertEqual([h.citation for h in before], [h.citation for h in after])
        self.assertEqual([round(h.score, 8) for h in before], [round(h.score, 8) for h in after])
        self.assertEqual(restored.documents, original.documents)
        self.assertEqual(restored.to_dict()["stats"]["chunks"], original.to_dict()["stats"]["chunks"])

    def test_bad_index_data_is_rejected(self):
        with self.assertRaises(IndexFormatError):
            BM25Index.from_dict({"schema_version": "999"})
        original = build_index(self.docs).to_dict()
        original["doc_lengths"] = original["doc_lengths"][:-1]
        with self.assertRaisesRegex(IndexFormatError, "doc_lengths"):
            BM25Index.from_dict(original)
        with self.assertRaises(IndexFormatError):
            load_index(Path(self.tmp.name) / "missing.json")

    def test_context_pack_has_citations_and_budget(self):
        index = build_index(self.docs)
        hits = index.search("apples orchards bridges", top_k=3)
        context = build_context(hits, max_chars=1200)
        self.assertIn("# Retrieved context", context)
        orchard_hit = next(hit for hit in hits if hit.chunk.source == "a.md" and hit.heading_path == ("Fruit", "Orchard"))
        self.assertIn(f"## [{orchard_hit.rank}] a.md#L6-L7", context)
        self.assertIn("Farmers grow apples in orchards.", context)
        self.assertLessEqual(len(context), 1200)
        tiny = build_context(hits, max_chars=200)
        self.assertLessEqual(len(tiny), 200)
        self.assertIn("_No matching passages._", build_context([]))
        with self.assertRaises(ValueError):
            build_context(hits, max_chars=50)


class CliTests(unittest.TestCase):
    def run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "citeline", *args],
            cwd=ROOT,
            text=True,
            capture_output=True,
            encoding="utf-8",
            timeout=20,
        )

    def test_index_search_json_and_context_flow(self):
        with tempfile.TemporaryDirectory() as tmp:
            index_path = Path(tmp) / "out" / "index.json"
            built = self.run_cli("index", "--docs", str(ROOT / "docs"), "--out", str(index_path))
            self.assertEqual(built.returncode, 0, built.stderr)
            self.assertIn("Indexed 3 files", built.stdout)
            self.assertTrue(index_path.exists())

            searched = self.run_cli("search", "--index", str(index_path), "--query", "How should I gate releases on regressions?", "--top-k", "2", "--json")
            self.assertEqual(searched.returncode, 0, searched.stderr)
            hits = json.loads(searched.stdout)
            self.assertTrue(1 <= len(hits) <= 2)
            self.assertEqual(hits[0]["source"], "shipping-llm-features.md")
            self.assertIn("#L", hits[0]["citation"])
            self.assertIn("text", hits[0])

            human = self.run_cli("search", "--index", str(index_path), "--query", "BM25 lexical retrieval", "--top-k", "1")
            self.assertEqual(human.returncode, 0)
            self.assertIn("[retrieval-notes.md#L", human.stdout)
            self.assertIn("score=", human.stdout)

            context_path = Path(tmp) / "context.md"
            context = self.run_cli("context", "--index", str(index_path), "--query", "line level citations", "--top-k", "3", "--max-chars", "1500", "--out", str(context_path))
            self.assertEqual(context.returncode, 0, context.stderr)
            text = context_path.read_text(encoding="utf-8")
            self.assertIn("# Retrieved context", text)
            self.assertIn("retrieval-notes.md#L", text)
            self.assertLessEqual(len(text), 1500)

    def test_no_match_and_error_exit_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            index_path = Path(tmp) / "index.json"
            self.assertEqual(self.run_cli("index", "--docs", str(ROOT / "docs"), "--out", str(index_path)).returncode, 0)
            none = self.run_cli("search", "--index", str(index_path), "--query", "zzzzzz")
            self.assertEqual(none.returncode, 0)
            self.assertIn("No matching passages.", none.stdout)
            empty = self.run_cli("index", "--docs", tmp, "--out", str(Path(tmp) / "empty.json"))
            self.assertEqual(empty.returncode, 1)
            missing = self.run_cli("search", "--index", str(Path(tmp) / "missing.json"), "--query", "x")
            self.assertEqual(missing.returncode, 1)
            self.assertIn("citeline: error:", missing.stderr)


if __name__ == "__main__":
    unittest.main()
