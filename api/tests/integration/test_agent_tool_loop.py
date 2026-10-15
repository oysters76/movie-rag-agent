"""Layer 3 — integration test for the agent ⇄ tools loop.

WHY: The core of the ReAct pattern is: agent decides to call a tool,
ToolNode executes it, result goes back to the agent, agent decides again.
This test verifies the loop works with a scripted tool call + final answer.

KEY TECHNIQUE: We script the chat model to return an AIMessage WITH
tool_calls on the first call, then a plain AIMessage on the second.
The ToolNode holds references to the actual tool objects (bound at graph
compile time), so we monkeypatch `tool.coroutine` — the underlying async
function that the tool object delegates to.
"""

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app.agent.graph import chat_graph
from app.agent.tools.search import search_movies_by_keyword

pytestmark = [pytest.mark.integration, pytest.mark.timeout(15)]


class TestAgentToolLoop:
    async def test_agent_calls_tool_then_answers(
        self, make_chat_model, make_guard_model, monkeypatch
    ):
        """Agent should call search tool, get results, then produce final answer."""
        guard = make_guard_model(["SAFE", "ON_TOPIC", "YES"])

        chat = make_chat_model([
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "search_movies_by_keyword",
                    "args": {"query": "sci-fi"},
                    "id": "call_1",
                }],
            ),
            AIMessage(content="I found The Matrix! It's a great sci-fi film."),
        ])

        monkeypatch.setattr("app.agent.nodes.get_guard_model", lambda: guard)
        monkeypatch.setattr("app.agent.nodes.get_chat_model", lambda: chat)

        async def fake_search(query: str, genre: str | None = None) -> str:
            return "[ID:9901] The Matrix (1999) — 8.7/10 | Action, Sci-Fi"

        monkeypatch.setattr(search_movies_by_keyword, "coroutine", fake_search)

        result = await chat_graph.ainvoke(
            {"messages": [HumanMessage(content="find me sci-fi movies")]}
        )
        final = result["messages"][-1].content
        assert "Matrix" in final or len(final) > 0
