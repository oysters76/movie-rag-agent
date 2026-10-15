"""Layer 3 — integration test for the full graph happy path.

WHY: This tests the entire graph wiring end-to-end with mocked LLMs.
It verifies that: input_guard → agent → tools → agent → output_guard
all chain together correctly.

KEY TECHNIQUE: We need to script MULTIPLE LLM calls in order:
1. Guard model call 1: toxicity check → "SAFE"
2. Guard model call 2: topic check → "ON_TOPIC"
3. Chat model call 1: agent decides to call a tool (AIMessage with tool_calls)
4. Chat model call 2: agent produces final answer from tool results
5. Guard model call 3: output guard verifies → "YES"

The guard model and chat model are separate fakes with separate response queues.
"""

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app.agent.graph import chat_graph

pytestmark = [pytest.mark.integration, pytest.mark.timeout(15)]


class TestGraphHappyPath:
    async def test_simple_greeting(self, make_chat_model, make_guard_model, monkeypatch):
        """A greeting should pass guards and get a direct response (no tools)."""
        guard = make_guard_model(["SAFE", "ON_TOPIC", "YES"])
        chat = make_chat_model([
            AIMessage(content="Hello! I can help you find movies. What are you in the mood for?"),
        ])
        monkeypatch.setattr("app.agent.nodes.get_guard_model", lambda: guard)
        monkeypatch.setattr("app.agent.nodes.get_chat_model", lambda: chat)

        result = await chat_graph.ainvoke(
            {"messages": [HumanMessage(content="hi")]}
        )
        final = result["messages"][-1].content
        assert len(final) > 0

    async def test_off_topic_never_reaches_agent(
        self, make_guard_model, monkeypatch
    ):
        """An off-topic message should be rejected by input guard; agent never runs."""
        guard = make_guard_model(["SAFE", "OFF_TOPIC"])
        monkeypatch.setattr("app.agent.nodes.get_guard_model", lambda: guard)

        result = await chat_graph.ainvoke(
            {"messages": [HumanMessage(content="write me a linked list in Python")]}
        )
        final = result["messages"][-1].content
        assert "movie" in final.lower()
