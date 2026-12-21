"""Layer 1 — unit tests for the text chunker.

Tests chunk_text() which splits parsed pages using LangChain's
RecursiveCharacterTextSplitter with chunk_size=2000 and chunk_overlap=200,
and records the page number and nearest section header for each chunk.
Pure function, no mocking needed.
"""

import pytest

from app.services.chunker import chunk_text
from app.services.parser import ParsedPage

pytestmark = pytest.mark.unit


def _pages(*texts: str) -> list[ParsedPage]:
    return [ParsedPage(page_number=i + 1, text=t) for i, t in enumerate(texts)]


class TestChunkText:
    def test_short_text_returns_single_chunk(self):
        chunks = chunk_text(_pages("A short sentence."))
        assert len(chunks) == 1

    def test_chunk_structure(self):
        chunks = chunk_text(_pages("Some content here."))
        chunk = chunks[0]
        assert set(chunk.keys()) == {"chunk_index", "content", "token_count", "metadata"}
        assert chunk["chunk_index"] == 0
        assert chunk["content"] == "Some content here."
        assert chunk["metadata"] == {"page_number": 1, "section_header": None}

    def test_token_count_heuristic(self):
        text = "word " * 100
        chunks = chunk_text(_pages(text.strip()))
        for chunk in chunks:
            assert chunk["token_count"] == len(chunk["content"]) // 4

    def test_long_text_produces_multiple_chunks(self):
        text = "word " * 2000
        chunks = chunk_text(_pages(text))
        assert len(chunks) >= 2

    def test_chunk_indices_are_sequential(self):
        text = "word " * 2000
        chunks = chunk_text(_pages(text))
        indices = [c["chunk_index"] for c in chunks]
        assert indices == list(range(len(chunks)))

    def test_empty_text_returns_empty_list(self):
        assert chunk_text(_pages("")) == []

    def test_blank_pages_are_skipped(self):
        assert chunk_text(_pages("   ", "")) == []

    def test_page_numbers_and_indices_span_pages(self):
        chunks = chunk_text(_pages("First page.", "Second page."))
        assert [c["metadata"]["page_number"] for c in chunks] == [1, 2]
        assert [c["chunk_index"] for c in chunks] == [0, 1]

    def test_markdown_header_becomes_section_header(self):
        chunks = chunk_text(_pages("# Plot summary\nThe hero wins."))
        assert chunks[0]["metadata"]["section_header"] == "Plot summary"
