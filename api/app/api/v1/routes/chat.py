import time
from collections import defaultdict

from fastapi import APIRouter, HTTPException, Request
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field, field_validator

from app.agent.graph import chat_graph
from app.core.config import settings

router = APIRouter()


# ── In-memory rate limiter (per IP, sliding window) ───────────
# Production: replace with Redis (shared across workers)

_request_log: dict[str, list[float]] = defaultdict(list)


def _check_rate_limit(client_ip: str) -> None:
    """Raise 429 if this IP exceeded the per-minute limit."""
    now = time.time()
    window_start = now - 60

    # Drop timestamps older than 1 minute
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

    @field_validator("message")
    @classmethod
    def reject_blank_message(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Message cannot be blank")
        return value


class ChatResponse(BaseModel):
    reply: str


# ── Endpoint ──────────────────────────────────────────────────


@router.post("/message", response_model=ChatResponse)
async def send_message(request: ChatRequest, raw_request: Request) -> ChatResponse:
    # Rate limit by client IP
    client_ip = raw_request.client.host if raw_request.client else "unknown"
    _check_rate_limit(client_ip)

    result = await chat_graph.ainvoke({
        "messages": [HumanMessage(content=request.message)]
    })
    reply = result["messages"][-1].content
    return ChatResponse(reply=reply)
