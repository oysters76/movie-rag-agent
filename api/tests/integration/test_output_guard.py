"""Layer 3 — integration tests for the output guard node.

WHY: The output guard prevents the agent from hallucinating movies that
weren't returned by tools. It's the last line of defense before the user
sees a response.

WHAT WE TEST:
- Agent used tools, reply matches tool results → passthrough
- Agent used tools, reply mentions unknown movie → rejection
- Agent didn't use tools but tried to recommend → fallback
- Agent with no tool results and short conversation → passthrough
"""

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.agent.nodes import output_guard

pytestmark = pytest.mark.integration


class TestOutputGuard:
    async def test_passes_when_reply_matches_tools(self, make_guard_model, monkeypatch):
        guard = make_guard_model(["YES - all titles are from the database"])
        monkeypatch.setattr("app.agent.nodes_legacy.get_guard_model", lambda: guard)

        state = {
            "messages": [
                HumanMessage(content="sci-fi movies"),
                AIMessage(content="", tool_calls=[{"name": "search", "args": {}, "id": "1"}]),
                ToolMessage(
                    content="[ID:1] The Matrix (1999) — 8.7/10 | Sci-Fi",
                    tool_call_id="1",
                ),
                AIMessage(content="I found The Matrix for you!"),
            ]
        }
        result = await output_guard(state)
        assert result["messages"][-1].content == "I found The Matrix for you!"

    async def test_rejects_when_reply_mentions_unknown_movie(
        self, make_guard_model, monkeypatch
    ):
        guard = make_guard_model(["NO - mentions Avatar which is not in results"])
        monkeypatch.setattr("app.agent.nodes_legacy.get_guard_model", lambda: guard)

        state = {
            "messages": [
                HumanMessage(content="sci-fi movies"),
                AIMessage(content="", tool_calls=[{"name": "search", "args": {}, "id": "1"}]),
                ToolMessage(
                    content="[ID:1] The Matrix (1999) — 8.7/10 | Sci-Fi",
                    tool_call_id="1",
                ),
                AIMessage(content="Check out Avatar and The Matrix!"),
            ]
        }
        result = await output_guard(state)
        reply = result["messages"][-1].content
        assert "only recommend" in reply.lower() or "search again" in reply.lower()

    async def test_fallback_when_no_tools_used(self, monkeypatch):
        state = {
            "messages": [
                HumanMessage(content="recommend a movie"),
                AIMessage(content="What genre?"),
                AIMessage(content="Try watching Inception!"),
            ]
        }
        result = await output_guard(state)
        reply = result["messages"][-1].content
        assert "search the database" in reply.lower() or "looking for" in reply.lower()

    async def test_passthrough_short_conversation_no_tools(self):
        state = {
            "messages": [
                HumanMessage(content="hi"),
                AIMessage(content="Hello! How can I help you find a movie?"),
            ]
        }
        result = await output_guard(state)
        assert result["messages"][-1].content == "Hello! How can I help you find a movie?"
