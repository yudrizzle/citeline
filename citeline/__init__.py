"""citeline — inspectable retrieval with line-level citations for RAG."""
from .chunking import Chunk, chunk_markdown
from .index import BM25Index, SearchHit, build_index, load_index

__all__ = ["Chunk", "chunk_markdown", "BM25Index", "SearchHit", "build_index", "load_index"]
__version__ = "0.1.0"
