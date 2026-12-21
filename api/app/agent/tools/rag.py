"""RAG retrieval tool — vector similarity search over user-uploaded documents."""

from typing import Annotated

from langchain_core.messages import ToolMessage
from langchain_core.tools import InjectedToolArg, InjectedToolCallId, tool
from langgraph.prebuilt import InjectedState
from langgraph.types import Command
from sqlalchemy import text

from app.db.session import session_factory
from app.services.embeddings import get_embedding_model


async def _vector_search(
    query_vector: list[float], user_id: str | None, top_k: int
) -> list[dict]:
    if user_id:
        sql = text("""
            SELECT
                dc.id,
                dc.document_id,
                dc.content,
                dc.chunk_index,
                d.filename,
                dc.metadata->>'page_number' AS page_number,
                dc.metadata->>'section_header' AS section_header,
                1 - (dc.embedding <=> :query_vec::vector) AS similarity
            FROM document_chunks dc
            JOIN documents d ON d.id = dc.document_id
            WHERE d.status = 'ready' AND dc.user_id = :user_id
            ORDER BY dc.embedding <=> :query_vec::vector
            LIMIT :top_k
        """)
        params = {"query_vec": str(query_vector), "top_k": top_k, "user_id": user_id}
    else:
        sql = text("""
            SELECT
                dc.id,
                dc.document_id,
                dc.content,
                dc.chunk_index,
                d.filename,
                dc.metadata->>'page_number' AS page_number,
                dc.metadata->>'section_header' AS section_header,
                1 - (dc.embedding <=> :query_vec::vector) AS similarity
            FROM document_chunks dc
            JOIN documents d ON d.id = dc.document_id
            WHERE d.status = 'ready'
            ORDER BY dc.embedding <=> :query_vec::vector
            LIMIT :top_k
        """)
        params = {"query_vec": str(query_vector), "top_k": top_k}

    async with session_factory() as session:
        result = await session.execute(sql, params)
        return [dict(r) for r in result.mappings().all()]


@tool
async def search_user_documents(
    query: str,
    user_id: Annotated[str | None, InjectedToolArg] = None,
    tool_call_id: Annotated[str, InjectedToolCallId] = "",
    state: Annotated[dict, InjectedState] = None,
    top_k: int = 10,
) -> Command:
    """Search the user's uploaded documents by semantic similarity.

    Use this when the user asks about their own uploaded files, documents,
    or notes. Returns the most relevant text chunks with source references.
    """
    embedding_model = get_embedding_model()

    queries = [query]
    if state and state.get("expanded_queries"):
        queries = state["expanded_queries"]

    all_chunks: dict[str, dict] = {}
    for q in queries:
        query_vector = await embedding_model.aembed_query(q)
        rows = await _vector_search(query_vector, user_id, top_k)

        for r in rows:
            cid = str(r["id"])
            if cid not in all_chunks or r["similarity"] > all_chunks[cid]["similarity"]:
                all_chunks[cid] = r

    sorted_chunks = sorted(
        all_chunks.values(), key=lambda c: c["similarity"], reverse=True
    )[:top_k]

    if not sorted_chunks:
        return Command(
            update={
                "retrieved_chunks": [],
                "messages": [
                    ToolMessage(
                        content=(
                            "No relevant documents found. "
                            "The user may not have uploaded any documents yet."
                        ),
                        tool_call_id=tool_call_id,
                    )
                ],
            }
        )

    structured_chunks = []
    display_lines = []

    for r in sorted_chunks:
        page_num = int(r["page_number"]) if r.get("page_number") else None
        structured_chunks.append({
            "chunk_id": str(r["id"]),
            "document_id": str(r["document_id"]),
            "filename": r["filename"],
            "chunk_index": r["chunk_index"],
            "content": r["content"],
            "similarity": float(r["similarity"]),
            "rerank_score": None,
            "page_number": page_num,
            "section_header": r.get("section_header"),
        })

        loc = f"chunk {r['chunk_index']}"
        if page_num:
            loc = f"p.{page_num}, {loc}"
        sim_pct = f"{r['similarity']:.0%}"

        display_lines.append(
            f"[Source: {r['filename']}, {loc}] (relevance: {sim_pct})\n{r['content']}"
        )

    display_text = "\n\n---\n\n".join(display_lines)

    return Command(
        update={
            "retrieved_chunks": structured_chunks,
            "messages": [ToolMessage(content=display_text, tool_call_id=tool_call_id)],
        }
    )
