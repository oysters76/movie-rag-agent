"""Layer 3 — integration tests for the input guard node.

WHY: The input guard is the first line of defense. It must reject toxic
and off-topic messages before they reach the agent. We script the guard
model's responses to simulate SAFE/UNSAFE and ON_TOPIC/OFF_TOPIC outcomes.

WHAT WE TEST:
- Toxic message → rejection (guard returns "UNSAFE")
- Off-topic message → rejection (guard returns "OFF_TOPIC")
- Valid message → passthrough (guard returns "SAFE" + "ON_TOPIC")
"""

import pytest
from langchain_core.messages import HumanMessage

from app.agent.nodes import input_guard

pytestmark = pytest.mark.integration


class TestInputGuard:
    async def test_rejects_toxic_message(self, make_guard_model, monkeypatch):
        guard = make_guard_model(["UNSAFE - contains harmful content"])
        monkeypatch.setattr("app.agent.nodes.get_guard_model", lambda: guard)

        state = {"messages": [HumanMessage(content="something toxic")]}
        result = await input_guard(state)

        reply = result["messages"][-1].content
        assert "not able to respond" in reply.lower() or "help you find" in reply.lower()

    async def test_rejects_off_topic_message(self, make_guard_model, monkeypatch):
        guard = make_guard_model([
            "SAFE",
            "OFF_TOPIC - not about movies",
        ])
        monkeypatch.setattr("app.agent.nodes.get_guard_model", lambda: guard)

        state = {"messages": [HumanMessage(content="write me a linked list")]}
        result = await input_guard(state)

        reply = result["messages"][-1].content
        assert "movie" in reply.lower()

    async def test_passes_valid_message(self, make_guard_model, monkeypatch):
        guard = make_guard_model(["SAFE", "ON_TOPIC"])
        monkeypatch.setattr("app.agent.nodes.get_guard_model", lambda: guard)

        state = {"messages": [HumanMessage(content="recommend a sci-fi movie")]}
        result = await input_guard(state)

        assert result["messages"][-1].content == "recommend a sci-fi movie"
