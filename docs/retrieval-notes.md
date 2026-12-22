# Notes on retrieval-augmented generation

These notes focus on the retrieval side of RAG for small, inspectable knowledge bases. The aim is to hand an LLM a short set of passages that a reviewer can trace back to exact source lines.

## Start with the evidence path

A RAG answer has a chain of evidence: question, retrieved passages, cited spans, generated answer. When the answer is wrong, inspect the chain in that order. If the needed passage never appeared in the context, the generation prompt could not have fixed it.

For internal runbooks and design notes, line-level citations are especially useful because a reviewer can jump directly to the sentence that supports a claim. File-level citations are too coarse when a long document covers several different procedures.

## Chunk by meaning, cite by line

Headings are strong hints about topic boundaries. Splitting at headings keeps procedures and definitions together, while a maximum chunk size prevents one large section from crowding out other relevant passages. Keep the original line numbers attached through every transformation so the final citation points to the true source.

Code fences deserve special care. A line that starts with a hash inside a shell or Python code block is not a Markdown heading. A small parser that tracks fence state avoids creating fake sections from code comments.

## Lexical search is a strong baseline

BM25 ranks chunks by query-term overlap while correcting for term rarity and chunk length. It needs no embedding model, no GPU, and no network call, which makes it a good first baseline for error analysis. It is particularly effective when users search with the same vocabulary as the documentation.

Lexical retrieval struggles with synonyms and paraphrases. If evaluations show misses caused by vocabulary mismatch, hybrid retrieval with dense embeddings is a reasonable next step. Keep BM25 as a comparison baseline so the added infrastructure must prove its value.

## Make context assembly bounded

Retrieved chunks still need to fit into a prompt budget. Deduplicate overlapping passages, keep stable reference numbers, and truncate deliberately rather than silently dropping the end of the list. A context pack should show its own citations so the downstream model can quote them consistently.

## Measure retrieval directly

Useful retrieval metrics include whether at least one relevant chunk appears in the top results, the rank of the first relevant chunk, and the fraction of returned evidence that is relevant. Reviewing failures with the original line ranges is more actionable than looking only at a single aggregate score.
