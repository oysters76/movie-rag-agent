from typing import TypedDict

from langgraph.graph import MessagesState


class RetrievedChunk(TypedDict, total=False):
    chunk_id: str
    document_id: str
    filename: str
    chunk_index: int
    content: str
    similarity: float
    rerank_score: float | None
    page_number: int | None
    section_header: str | None


class Citation(TypedDict, total=False):
    claim: str
    chunk_id: str
    filename: str
    chunk_index: int
    page_number: int | None
    excerpt: str
    confidence: float


class AgentState(MessagesState):
    expanded_queries: list[str]
    retrieved_chunks: list[RetrievedChunk]
    citations: list[Citation]
    fact_check_passed: bool
