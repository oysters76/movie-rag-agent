"""Layer 1 — unit tests for graph routing functions.

WHY: `should_continue` and `after_input_guard` are pure functions that look
at state and return a string. They are the "if/else" of the entire graph —
wrong routing = broken agent. Testing them is cheap and critical.

KEY TECHNIQUE: We construct minimal state dicts with hand-crafted AIMessage
objects. No LLM needed — we just set `tool_calls` on or off.
"""

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app.agent.nodes import after_input_guard, should_continue

pytestmark = pytest.mark.unit


class TestShouldContinue:
    def test_routes_to_tools_when_tool_calls_present(self):
        """If the last message has tool_calls, route to 'tools'."""
        msg = AIMessage(
            content="",
            tool_calls=[
                {"name": "search_movies_by_keyword", "args": {"query": "sci-fi"}, "id": "1"}
            ],
        )
        result = should_continue({"messages": [msg]})
        assert result == "tools"

    def test_routes_to_end_when_no_tool_calls(self):
        """If the last message has no tool_calls, route to 'end'."""
        msg = AIMessage(content="Here are some movies for you!")
        result = should_continue({"messages": [msg]})
        assert result == "end"

    def test_routes_to_end_with_empty_tool_calls(self):
        """Empty tool_calls list should also route to 'end'."""
        msg = AIMessage(content="No tools needed.", tool_calls=[])
        result = should_continue({"messages": [msg]})
        assert result == "end"


class TestAfterInputGuard:
    def test_routes_to_end_on_guard_rejection(self):
        """If guard produced an AIMessage (rejection), skip to 'end'."""
        rejection = AIMessage(content="I can't help with that.")
        state = {"messages": [HumanMessage(content="bad input"), rejection]}
        assert after_input_guard(state) == "end"

    def test_routes_to_agent_on_passthrough(self):
        """If the last message is still the user's HumanMessage, go to 'agent'."""
        state = {"messages": [HumanMessage(content="recommend a movie")]}
        assert after_input_guard(state) == "agent"

    def test_routes_to_agent_when_ai_has_tool_calls(self):
        """Edge case: AI message with tool_calls should still go to 'agent'."""
        msg = AIMessage(
            content="",
            tool_calls=[
                {"name": "search_movies_by_keyword", "args": {"query": "action"}, "id": "1"}
            ],
        )
        state = {"messages": [HumanMessage(content="action movies"), msg]}
        assert after_input_guard(state) == "agent"
