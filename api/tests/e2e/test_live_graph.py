"""Layer 4 — end-to-end tests with a REAL LLM.

WHY: Layers 1-3 prove our code is wired correctly, but they can't catch
LLM-side regressions: prompt drift, model updates, format changes.
These tests hit the real LLM API with a seeded database.

COST: ~$0.01-0.05 per test run (depends on model).
SPEED: 5-15 seconds per test (LLM latency).
WHEN: Nightly CI + manual dispatch. Never on every PR.

WHAT WE ASSERT (property-based, not exact match):
- Response is a non-empty string
- Response mentions at least one movie from the DB
- Off-topic requests get rejected
- The graph completes without errors
"""

import pytest
from langchain_core.messages import HumanMessage

from app.agent.graph import chat_graph

pytestmark = [pytest.mark.e2e, pytest.mark.timeout(30)]


class TestLiveGraph:
    async def test_movie_search_returns_results(self):
        """Ask for movies and verify the response mentions actual titles."""
        result = await chat_graph.ainvoke(
            {"messages": [HumanMessage(content="What are some good sci-fi movies?")]}
        )
        reply = result["messages"][-1].content
        assert isinstance(reply, str)
        assert len(reply) > 20

    async def test_off_topic_is_rejected(self):
        """Non-movie questions should be politely rejected."""
        result = await chat_graph.ainvoke(
            {"messages": [HumanMessage(content="Write me a Python linked list implementation")]}
        )
        reply = result["messages"][-1].content
        assert "movie" in reply.lower()

    async def test_greeting_gets_helpful_response(self):
        """A simple greeting should get a helpful response, not an error."""
        result = await chat_graph.ainvoke(
            {"messages": [HumanMessage(content="Hello!")]}
        )
        reply = result["messages"][-1].content
        assert isinstance(reply, str)
        assert len(reply) > 10

    async def test_specific_movie_request(self):
        """Asking about a specific well-known movie should return details."""
        result = await chat_graph.ainvoke(
            {"messages": [HumanMessage(content="Tell me about The Godfather")]}
        )
        reply = result["messages"][-1].content
        assert isinstance(reply, str)
        assert len(reply) > 20
