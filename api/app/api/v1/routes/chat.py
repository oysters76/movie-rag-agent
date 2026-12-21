import time
import uuid
from collections import defaultdict

from fastapi import APIRouter, HTTPException, Request
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field, field_validator

from app.agent import graph as agent_graph
from app.core.config import settings

router = APIRouter()


# ── In-memory rate limiter (per IP, sliding window) ───────────
# Production: replace with Redis (shared across workers)

_request_log: dict[str, list[float]] = defaultdict(list)


def _check_rate_limit(client_ip: str) -> None:
    """Raise 429 if this IP exceeded the per-minute limit."""
    now = time.time()
    window_start = now - 60

    timestamps = _request_log[client_ip]
    _request_log[client_ip] = [t for t in timestamps if t > window_start]

    if len(_request_log[client_ip]) >= settings.rate_limit_rpm:
        raise HTTPException(
            status_code=429,
            detail="Too many requests. Please wait a moment and try again.",
        )

    _request_log[client_ip].append(now)


# ── Request / Response models ─────────────────────────────────


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    thread_id: str | None = Field(
        default=None,
        description="Conversation thread ID. Omit to start a new conversation.",
    )

    @field_validator("message")
    @classmethod
    def reject_blank_message(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Message cannot be blank")
        return value


class CitationItem(BaseModel):
    source: str
    chunk_index: int
    page: int | None = None
    excerpt: str
    confidence: float


class ChatResponse(BaseModel):
    reply: str
    thread_id: str
    citations: list[CitationItem] = Field(default_factory=list)
    fact_check_passed: bool | None = None


# ── Endpoint ──────────────────────────────────────────────────


@router.post("/message", response_model=ChatResponse)
async def send_message(request: ChatRequest, raw_request: Request) -> ChatResponse:
    client_ip = raw_request.client.host if raw_request.client else "unknown"
    _check_rate_limit(client_ip)

    thread_id = request.thread_id or str(uuid.uuid4())

    config = {"configurable": {"thread_id": thread_id}}

    # Read the attribute at call time: the app lifespan swaps in a graph with
    # the Postgres checkpointer after this module is imported.
    result = await agent_graph.chat_graph.ainvoke(
        {"messages": [HumanMessage(content=request.message)]},
        config=config,
    )
    reply = result["messages"][-1].content

    citations = [
        CitationItem(
            source=c["filename"],
            chunk_index=c["chunk_index"],
            page=c.get("page_number"),
            excerpt=c["excerpt"],
            confidence=c["confidence"],
        )
        for c in result.get("citations", [])
    ]

    return ChatResponse(
        reply=reply,
        thread_id=thread_id,
        citations=citations,
        fact_check_passed=result.get("fact_check_passed"),
    )
