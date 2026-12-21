"""Layer 1 — the chat route must use the graph the app lifespan installs.

main.py replaces app.agent.graph.chat_graph with a checkpointed graph at
startup. If the route held its own import-time reference, conversation memory
(thread_id) would silently never work.
"""

import pytest
from httpx import ASGITransport, AsyncClient
from langchain_core.messages import AIMessage

from app.agent import graph as agent_graph
from app.main import app

pytestmark = pytest.mark.unit


class _RecordingGraph:
    def __init__(self):
        self.configs: list[dict] = []

    async def ainvoke(self, state, config=None):
        self.configs.append(config)
        return {"messages": [AIMessage(content="Try Inception.")], "citations": []}


async def test_route_uses_the_installed_graph(monkeypatch):
    recording = _RecordingGraph()
    monkeypatch.setattr(agent_graph, "chat_graph", recording)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/api/v1/chat/message", json={"message": "a sci-fi film", "thread_id": "t-1"}
        )

    assert response.status_code == 200
    assert response.json()["reply"] == "Try Inception."
    assert recording.configs == [{"configurable": {"thread_id": "t-1"}}]
