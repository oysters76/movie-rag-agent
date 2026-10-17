"""Fact-checker node — extends output guard with RAG claim verification."""

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.agent.models import get_guard_model
from app.agent.prompts import OUTPUT_GUARD_PROMPT, RAG_FACT_CHECK_PROMPT
from app.agent.schemas import FactCheckResult
from app.agent.state import AgentState


async def _check_movie_titles(messages: list, last_msg) -> dict | None:
    """Original output guard logic — verify movie title hallucinations."""
    tool_results = [msg.content for msg in messages if msg.type == "tool"]

    if not tool_results and len(messages) > 2:
        return {
            "messages": [
                AIMessage(
                    content="Let me search the database for you. "
                    "Could you tell me what kind of movie you're looking for?"
                )
            ]
        }

    if tool_results:
        known_titles = set()
        for result in tool_results:
            for line in result.split("\n"):
                if line.startswith("[ID:"):
                    title_part = line.split("]", 1)[-1].strip()
                    title = title_part.split("(")[0].strip()
                    if title:
                        known_titles.add(title.lower())
                if line.startswith("Title:"):
                    title = line.split(":", 1)[-1].split("(")[0].strip()
                    if title:
                        known_titles.add(title.lower())

        if known_titles:
            guard_llm = get_guard_model()
            check = await guard_llm.ainvoke([
                SystemMessage(content=OUTPUT_GUARD_PROMPT(known_titles=sorted(known_titles))),
                HumanMessage(content=last_msg.content),
            ])

            if "NO" in check.content.upper():
                return {
                    "messages": [
                        AIMessage(
                            content="I can only recommend movies from our database. "
                            "Let me search again with different terms. "
                            "What kind of movie are you looking for?"
                        )
                    ]
                }

    return None


async def _check_rag_claims(state: AgentState, last_msg) -> dict:
    """Verify RAG-sourced claims and produce structured citations."""
    retrieved_chunks = state.get("retrieved_chunks", [])

    if not retrieved_chunks:
        return {"fact_check_passed": True, "citations": []}

    source_context = "\n\n".join([
        f"[CHUNK {c['chunk_id']}] "
        f"From {c['filename']}, chunk {c['chunk_index']}"
        f"{' (page ' + str(c['page_number']) + ')' if c.get('page_number') else ''}"
        f":\n{c['content']}"
        for c in retrieved_chunks
    ])

    guard_llm = get_guard_model()
    result = await guard_llm.with_structured_output(FactCheckResult).ainvoke([
        SystemMessage(content=RAG_FACT_CHECK_PROMPT()),
        HumanMessage(
            content=f"SOURCE DOCUMENTS:\n{source_context}\n\n"
                    f"AGENT'S RESPONSE:\n{last_msg.content}"
        ),
    ])

    citations = []
    for v in result.verifications:
        if v.supported and v.supporting_chunk_id:
            chunk = next(
                (c for c in retrieved_chunks if c["chunk_id"] == v.supporting_chunk_id),
                None,
            )
            if chunk:
                citations.append({
                    "claim": v.claim,
                    "chunk_id": v.supporting_chunk_id,
                    "filename": chunk["filename"],
                    "chunk_index": chunk["chunk_index"],
                    "page_number": chunk.get("page_number"),
                    "excerpt": v.excerpt or "",
                    "confidence": v.confidence,
                })

    if not result.all_claims_supported:
        unsupported = [v.claim for v in result.verifications if not v.supported]
        warning = (
            "\n\n---\n*Note: The following claims could not be verified "
            f"against your documents: {'; '.join(unsupported)}*"
        )
        return {
            "messages": [AIMessage(content=last_msg.content + warning)],
            "citations": citations,
            "fact_check_passed": False,
        }

    return {
        "citations": citations,
        "fact_check_passed": True,
    }


async def fact_checker(state: AgentState) -> dict:
    """Combined fact-checker: movie titles + RAG claims."""
    messages = state["messages"]
    last_msg = messages[-1]

    movie_result = await _check_movie_titles(messages, last_msg)
    if movie_result is not None:
        return {**movie_result, "fact_check_passed": False, "citations": []}

    return await _check_rag_claims(state, last_msg)
