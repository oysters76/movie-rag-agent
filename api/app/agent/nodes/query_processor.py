"""Query processor node — rewrites user queries for better RAG retrieval."""

import re

from langchain_core.messages import SystemMessage

from app.agent.models import get_chat_model
from app.agent.prompts import QUERY_PROCESSOR_PROMPT
from app.agent.schemas import ExpandedQuery
from app.agent.state import AgentState

_RAG_KEYWORDS = re.compile(
    r"\b(document|file|upload|report|paper|pdf|notes|my\s+(?:doc|file|notes))\b",
    re.IGNORECASE,
)
_SOURCE_PATTERN = re.compile(r"\[Source:\s")


def _might_need_rag(message: str, messages: list) -> bool:
    if _RAG_KEYWORDS.search(message):
        return True
    for msg in messages[-10:]:
        if hasattr(msg, "content") and isinstance(msg.content, str):
            if _SOURCE_PATTERN.search(msg.content):
                return True
    return False


async def query_processor(state: AgentState) -> dict:
    messages = state["messages"]
    last_msg = messages[-1]

    if not _might_need_rag(last_msg.content, messages):
        return {"expanded_queries": [last_msg.content]}

    llm = get_chat_model()
    context_window = messages[-8:]

    result = await llm.with_structured_output(ExpandedQuery).ainvoke(
        [SystemMessage(content=QUERY_PROCESSOR_PROMPT())] + context_window
    )

    all_queries = result.rewritten_queries + result.sub_questions
    if not all_queries:
        all_queries = [last_msg.content]

    return {"expanded_queries": all_queries}
