"""Unit tests for chunking, embedding, and RAG pipeline."""
from __future__ import annotations

import pytest

from src.chunker import chunk_text
from src.config import AppConfig, ChunkingConfig, RetrievalConfig


# ── Chunker ──────────────────────────────────────────────────

def test_chunk_text_basic():
    text = "Hello world. " * 50
    chunks = chunk_text(text, source="test", chunk_size=100, overlap=0)
    assert len(chunks) > 1
    for c in chunks:
        assert len(c.text) <= 120  # allow small overage from overlap
        assert c.source == "test"


def test_chunk_text_preserves_source():
    chunks = chunk_text("Short text.", source="my_doc.txt", chunk_size=512, overlap=0)
    assert all(c.source == "my_doc.txt" for c in chunks)


def test_chunk_text_empty():
    chunks = chunk_text("", source="empty", chunk_size=512, overlap=0)
    assert chunks == []


def test_chunk_text_whitespace_only():
    chunks = chunk_text("   \n\n   ", source="ws", chunk_size=512, overlap=0)
    assert chunks == []


def test_chunk_overlap_prepends_tail():
    long_text = ("Word " * 30 + "\n\n") * 5
    chunks_no_overlap = chunk_text(long_text, source="t", chunk_size=100, overlap=0)
    chunks_overlap    = chunk_text(long_text, source="t", chunk_size=100, overlap=20)
    # With overlap, later chunks start with content from the previous chunk
    if len(chunks_overlap) > 1:
        tail_of_first = chunks_no_overlap[0].text[-20:]
        assert tail_of_first in chunks_overlap[1].text


# ── Config ───────────────────────────────────────────────────

def test_default_config():
    cfg = AppConfig()
    assert cfg.llm.model == "claude-sonnet-4-6"
    assert cfg.llm.temperature == 0.0
    assert cfg.chunking.chunk_size == 512
    assert cfg.retrieval.top_k == 5


def test_config_override():
    cfg = AppConfig(chunking=ChunkingConfig(chunk_size=256, chunk_overlap=32))
    assert cfg.chunking.chunk_size == 256
    assert cfg.chunking.chunk_overlap == 32


# ── Pipeline (integration — requires API key) ─────────────────

@pytest.mark.integration
def test_pipeline_ingest_and_query(tmp_path):
    """Requires ANTHROPIC_API_KEY (or matching provider key) to run."""
    from src.pipeline import RAGPipeline

    cfg = AppConfig(
        vector_store={"persist_directory": str(tmp_path / "chroma"), "collection_name": "test"},
    )
    pipeline = RAGPipeline(cfg)

    doc = (
        "The Eiffel Tower is located in Paris, France. "
        "It was built in 1889 as the entrance arch for the 1889 World's Fair."
    )
    n = pipeline.ingest(doc, source="test_doc")
    assert n >= 1

    result = pipeline.query("Where is the Eiffel Tower?")
    assert "Paris" in result.answer
    assert result.model == cfg.llm.model
    assert len(result.sources) > 0
