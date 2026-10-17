"""Layer 1 — unit tests for the text chunker.

Tests chunk_text() which splits text using LangChain's
RecursiveCharacterTextSplitter with chunk_size=2000 and chunk_overlap=200.
Pure function, no mocking needed.
"""

import pytest

from app.services.chunker import chunk_text

pytestmark = pytest.mark.unit


class TestChunkText:
    def test_short_text_returns_single_chunk(self):
        chunks = chunk_text("A short sentence.")
        assert len(chunks) == 1

    def test_chunk_structure(self):
        chunks = chunk_text("Some content here.")
        chunk = chunks[0]
        assert set(chunk.keys()) == {"chunk_index", "content", "token_count"}
        assert chunk["chunk_index"] == 0
        assert chunk["content"] == "Some content here."

    def test_token_count_heuristic(self):
        text = "word " * 100
        chunks = chunk_text(text.strip())
        for chunk in chunks:
            assert chunk["token_count"] == len(chunk["content"]) // 4

    def test_long_text_produces_multiple_chunks(self):
        text = "word " * 2000
        chunks = chunk_text(text)
        assert len(chunks) >= 2

    def test_chunk_indices_are_sequential(self):
        text = "word " * 2000
        chunks = chunk_text(text)
        indices = [c["chunk_index"] for c in chunks]
        assert indices == list(range(len(chunks)))

    def test_empty_text_returns_empty_list(self):
        assert chunk_text("") == []
