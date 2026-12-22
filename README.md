<div align="center">

# citeline

**Inspectable Markdown retrieval for RAG — heading-aware chunks, BM25 ranking, and line-level citations.**

Zero runtime dependencies · Python 3.10+ · local-first · deterministic

[![CI](https://github.com/yudrizzle/citeline/actions/workflows/ci.yml/badge.svg)](https://github.com/yudrizzle/citeline/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776ab?logo=python&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-38bdf8.svg)](LICENSE)

</div>

---

## What it is

RAG quality often fails before the LLM is called: the right passage was never retrieved, the citation points at the wrong lines, or the assembled context silently overflows the budget. `citeline` is a small, readable retrieval layer for Markdown knowledge bases that makes each of those steps inspectable.

It is **not** another hosted RAG platform and it does not call an LLM. It is a dependency-free building block you can read in one sitting, test locally, and put in front of whichever generator you already use.

```text
docs/**/*.md
     │  heading-aware chunking (code-fence safe)
     ▼
chunks with exact source + inclusive line ranges
     │  Okapi BM25 (k1=1.5, b=0.75)
     ▼
ranked passages with citations like retrieval-notes.md#L11-L15
     │  bounded assembly
     ▼
Markdown or JSON context ready for a grounded prompt
```

## Try the demo in 30 seconds

```bash
python -m citeline index --docs docs --out .citeline-index.json
```

```text
Indexed 3 files → 19 chunks, 514 terms → .citeline-index.json
```

Search the docs that ship in this repository:

```bash
python -m citeline search --index .citeline-index.json \
  --query "How should I gate releases on regressions?" --top-k 2
```

```text
1. [shipping-llm-features.md#L27-L31]  score=10.1783
   Shipping an LLM feature: a working checklist › 5. Gate releases on regressions
   ## 5. Gate releases on regressions
```

Build a context pack instead of plain search results:

```bash
python -m citeline context --index .citeline-index.json \
  --query "Why cite exact lines in RAG?" --top-k 2 --max-chars 1000
```

```markdown
# Retrieved context

Cite passages with their bracketed line references. Only the evidence below is in scope.

## [1] retrieval-notes.md#L1-L3

**Section:** Notes on retrieval-augmented generation

# Notes on retrieval-augmented generation

These notes focus on the retrieval side of RAG for small, inspectable knowledge bases. ...
```

The output continues with `## [2]` and the next cited passage until the character budget is reached. Get structured hits with `search --json`; each hit includes `citation`, `source`, `start_line`, `end_line`, `heading_path`, `score`, `snippet`, and full `text`.

## Install

From a clone, no install is needed:

```bash
python -m citeline --help
```

Or install the CLI into an isolated environment:

```bash
python -m pip install -e .
citeline search --index .citeline-index.json --query "chunking trade-offs"
```

Only the Python standard library is required.

## CLI

### `index`

```text
citeline index --docs <dir> --out <index.json> [--max-lines 40]
```

Recursively reads `.md`, `.markdown`, `.mdx`, and `.txt` as UTF-8. Hidden files/directories, symlinks, `node_modules`, virtualenvs, `.git`, build directories, and files above 2 MiB are skipped. Invalid UTF-8 fails with a clear error instead of guessing.

### `search`

```text
citeline search --index <index.json> --query <text> [--top-k 5] [--json]
```

Prints ranked hits with their exact line citation and a best-line snippet. `--top-k` accepts 1–50. No matches prints `No matching passages.` and exits `0`.

### `context`

```text
citeline context --index <index.json> --query <text> [--top-k 5] [--max-chars 4000] [--out context.md]
```

Assembles the top hits into a bounded Markdown context block with stable `[1]`, `[2]`, … reference numbers and `path#Lx-Ly` citations. When the budget is reached, the remaining body is visibly truncated and, when space allows, a footer reports how many of the retrieved passages were included.

## Library API

```python
from citeline import build_index, chunk_markdown, load_index
from citeline.context import build_context

index = build_index("docs")                     # or load_index("index.json")
hits = index.search("How should I chunk long sections?", top_k=3)

for hit in hits:
    print(hit.rank, hit.citation, hit.heading_path, hit.snippet)
    print(hit.chunk.text)                       # pass to your generator or reranker

context = build_context(hits, max_chars=3000)  # citation-preserving prompt material

# You can also use the chunker on text you already loaded:
chunks = chunk_markdown(markdown_text, source="notes/guide.md", max_lines=30)
```

`SearchHit.citation` is `path#Lstart` for one-line spans and `path#Lstart-Lend` otherwise. Line numbers are 1-based and inclusive.

## Design details

### Heading-aware chunking

- Sections split on ATX headings (`#` through `######`). The heading stack becomes `heading_path`, so a nested chunk knows it belongs to `Guide › Setup`.
- Lines inside backtick or tilde code fences are never treated as headings, even if they begin with `#`.
- Sections longer than `max_lines` split into non-overlapping windows, preferring a blank-line boundary in the back half of the window.
- Leading/trailing blank lines are excluded from reported spans. Every chunk keeps the exact inclusive line range in the original source; `chunk.text` equals the corresponding source lines.
- Chunk ids are array positions in a deterministic, path-sorted index.

### Tokenization

- Lowercased ASCII words/numbers are indexed as whole tokens; one-character ASCII tokens and common English stopwords are dropped.
- Each CJK ideograph is indexed as its own token, and queries use the same tokenizer. This makes short Chinese queries work without a segmentation dependency, though it is not a substitute for a language-specific analyzer.

### BM25

Okapi BM25 with `k1=1.5`, `b=0.75`. Document lengths and postings are precomputed at index time; IDF is computed from the current chunk collection. Ties break by chunk index, so results are reproducible. Heading text contributes to a chunk's indexed terms so continuation windows retain their section context.

### Serialized index

`index.json` stores `schema_version`, `stats`, BM25 `params`, chunks with citations, document lengths, and postings. The loader validates schema version, lengths, posting shapes, and bounds. The schema version is `1.0`; incompatible data is rejected rather than misinterpreted.

## Tests

```bash
python -m unittest discover -s tests -v
```

16 tests cover tokenization, code-fence-safe heading parsing, exact line ranges, window splitting, citation formatting, BM25 ranking, CJK queries, out-of-vocabulary queries, index validation, save/load round trips, context budgets, CLI JSON output, and error/no-match exit behavior. The suite passes locally on Windows and runs on Linux in CI across Python 3.10, 3.12, and 3.13.

## When to use something else

`citeline` is a good fit for small-to-medium Markdown knowledge bases, runbooks, design notes, local docs, evaluation experiments, and as a lexical baseline for a larger RAG system. For large corpora, PDFs/slides/Office formats, multi-tenant access control, incremental indexing, or synonym-heavy search, pair a document loader and dense/hybrid retrieval with a proper database. Those are intentional boundaries, not hidden features.

The retrieval is lexical: it matches vocabulary, not paraphrases. Use it to get a strong inspectable baseline, measure where lexical recall fails, and then decide whether embeddings are worth the added complexity.

## Repository layout

```text
citeline/
  chunking.py   Markdown section parser + exact-line windowing
  tokenize.py   dependency-free English/CJK tokenizer
  index.py      BM25, serialization, validation, corpus builder
  context.py    bounded Markdown context assembly
  cli.py        index / search / context commands
docs/           example knowledge base + applied AI field notes
tests/          16 unittest cases including real CLI subprocess runs
```

## License

[MIT](LICENSE) © 2026 Yu
