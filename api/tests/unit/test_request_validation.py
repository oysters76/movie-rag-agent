"""Layer 1 — unit tests for request/response Pydantic models.

WHY: The ChatRequest model has validation rules (min_length, max_length,
blank rejection). If these break, the API accepts garbage or rejects valid
input. Testing Pydantic models is instant — no server needed.
"""

import pytest
from pydantic import ValidationError

from app.api.v1.routes.chat import ChatRequest, ChatResponse

pytestmark = pytest.mark.unit


class TestChatRequest:
    def test_valid_message(self):
        req = ChatRequest(message="recommend a movie")
        assert req.message == "recommend a movie"

    def test_strips_whitespace(self):
        req = ChatRequest(message="  hello  ")
        assert req.message == "hello"

    def test_rejects_empty_string(self):
        with pytest.raises(ValidationError):
            ChatRequest(message="")

    def test_rejects_blank_whitespace(self):
        with pytest.raises(ValidationError):
            ChatRequest(message="   ")

    def test_rejects_too_long_message(self):
        with pytest.raises(ValidationError):
            ChatRequest(message="x" * 2001)

    def test_accepts_max_length(self):
        req = ChatRequest(message="x" * 2000)
        assert len(req.message) == 2000


class TestChatResponse:
    def test_valid_response(self):
        resp = ChatResponse(reply="Here are some movies", thread_id="thread-1")
        assert resp.reply == "Here are some movies"
        assert resp.thread_id == "thread-1"
        assert resp.citations == []
        assert resp.fact_check_passed is None
