"""Reranker node — cross-encoder reranking of retrieved RAG chunks."""

import asyncio
import logging

from app.agent.state import AgentState
from app.core.config import settings

logger = logging.getLogger(__name__)

_ranker = None


def _get_ranker():
    global _ranker
    if _ranker is None:
        from flashrank import Ranker
        _ranker = Ranker(model_name="ms-marco-MultiBERT-L-12")
    return _ranker


def _get_last_human_query(messages: list) -> str:
    for msg in reversed(messages):
        if hasattr(msg, "type") and msg.type == "human":
            return msg.content
    return ""


async def reranker(state: AgentState) -> dict:
    chunks = state.get("retrieved_chunks", [])
    if not chunks:
        return {}

    query = _get_last_human_query(state["messages"])
    if not query:
        return {}

    from flashrank import RerankRequest

    passages = [
        {"id": c["chunk_id"], "text": c["content"]}
        for c in chunks
    ]
    rerank_request = RerankRequest(query=query, passages=passages)
    results = await asyncio.to_thread(_get_ranker().rerank, rerank_request)

    score_map = {r["id"]: r["score"] for r in results}
    for chunk in chunks:
        chunk["rerank_score"] = score_map.get(chunk["chunk_id"], 0.0)

    ranked = sorted(chunks, key=lambda c: c["rerank_score"], reverse=True)

    threshold = getattr(settings, "rerank_threshold", 0.3)
    rerank_top_k = getattr(settings, "rerank_top_k", 5)

    kept = [c for c in ranked if c["rerank_score"] >= threshold]
    if not kept and ranked:
        kept = [ranked[0]]
    kept = kept[:rerank_top_k]

    return {"retrieved_chunks": kept}
