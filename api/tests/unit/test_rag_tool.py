"""Layer 1 — unit tests for the document search tool.

The tool runs inside LangGraph's ToolNode, which needs every tool call answered
by a ToolMessage carrying the same tool_call_id. These tests stub the embedding
model and the vector search, then check what the tool hands back to the agent.
"""

import pytest
from langchain_core.messages import ToolMessage

from app.agent.tools import rag
from app.agent.tools.rag import search_user_documents

pytestmark = pytest.mark.unit


class _FakeEmbeddings:
    async def aembed_query(self, query: str) -> list[float]:
        return [0.0, 1.0]


def _call(query: str = "what does my report say?") -> dict:
    return {
        "name": "search_user_documents",
        "args": {"query": query},
        "id": "call_42",
        "type": "tool_call",
    }


@pytest.fixture(autouse=True)
def _fake_embeddings(monkeypatch):
    monkeypatch.setattr(rag, "get_embedding_model", lambda: _FakeEmbeddings())


async def test_returns_chunks_to_the_agent(monkeypatch):
    async def fake_search(query_vector, user_id, top_k):
        return [
            {
                "id": "c1",
                "document_id": "d1",
                "content": "Revenue grew 12% in Q3.",
                "chunk_index": 0,
                "filename": "report.pdf",
                "page_number": "3",
                "section_header": "Results",
                "similarity": 0.91,
            }
        ]

    monkeypatch.setattr(rag, "_vector_search", fake_search)

    command = await search_user_documents.ainvoke(_call())

    [message] = command.update["messages"]
    assert isinstance(message, ToolMessage)
    assert message.tool_call_id == "call_42"
    assert "[Source: report.pdf, p.3, chunk 0]" in message.content
    assert "Revenue grew 12% in Q3." in message.content
    [chunk] = command.update["retrieved_chunks"]
    assert chunk["chunk_id"] == "c1"
    assert chunk["page_number"] == 3


async def test_no_results_still_answers_the_tool_call(monkeypatch):
    async def fake_search(query_vector, user_id, top_k):
        return []

    monkeypatch.setattr(rag, "_vector_search", fake_search)

    command = await search_user_documents.ainvoke(_call())

    [message] = command.update["messages"]
    assert isinstance(message, ToolMessage)
    assert message.tool_call_id == "call_42"
    assert "No relevant documents found" in message.content
    assert command.update["retrieved_chunks"] == []
