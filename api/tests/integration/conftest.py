"""Layer 3 conftest — FakeToolCallingModel and graph patching fixtures.

WHY WE NEED A CUSTOM FAKE:
LangChain provides `FakeMessagesListChatModel` for scripted responses, but
it doesn't support `.bind_tools()` — it raises an error. Since our agent
calls `get_chat_model().bind_tools(all_tools)`, we need a subclass that
accepts `bind_tools` and returns `self`.

WHY WE PATCH AT nodes.py:
The `agent_node` function calls `get_chat_model()` lazily (not at import
time), so monkeypatching `app.agent.nodes.get_chat_model` with a factory
that returns our fake model works perfectly. Same for `get_guard_model`.

SCRIPTING RESPONSES:
For each test, you create a list of `AIMessage` objects in the order the
LLM would produce them. The fake model pops from this list on each call.
For tool-calling tests, include `tool_calls` on the AIMessage — LangGraph's
ToolNode will execute the real tool and feed the result back.
"""

import importlib
import uuid
from datetime import UTC, datetime

import pytest
from httpx import ASGITransport, AsyncClient
from langchain_core.language_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import (
    FakeListChatModel,
    FakeMessagesListChatModel,
)
from langchain_core.messages import AIMessage

from app.core.dependencies import get_current_user
from app.core.security import hash_password
from app.db.models import User
from app.db.session import get_db_session
from app.main import app

# ── Fake async DB session ────────────────────────────────────


class FakeResult:
    """Mimics SQLAlchemy's async Result for scalar and scalars access."""

    def __init__(self, items: list):
        self._items = items

    def scalar_one_or_none(self):
        return self._items[0] if self._items else None

    def scalar_one(self):
        return self._items[0]

    def scalars(self):
        return self

    def all(self):
        return list(self._items)


class FakeAsyncSession:
    """In-memory session stub for route-level integration tests.

    Call queue_result() before each expected execute() to script what
    the query returns — same idea as scripting LLM responses above.
    """

    def __init__(self):
        self._added: list = []
        self._deleted: list = []
        self._execute_queue: list[FakeResult] = []

    def queue_result(self, *items):
        self._execute_queue.append(FakeResult(list(items)))

    def add(self, obj):
        self._added.append(obj)

    async def commit(self):
        pass

    async def refresh(self, obj):
        if hasattr(obj, "id") and obj.id is None:
            object.__setattr__(obj, "id", uuid.uuid4())
        if hasattr(obj, "created_at") and obj.created_at is None:
            object.__setattr__(obj, "created_at", datetime.now(UTC))
        if hasattr(obj, "status"):
            try:
                val = obj.status
            except Exception:
                val = None
            if not val:
                object.__setattr__(obj, "status", "pending")
        if hasattr(obj, "chunk_count"):
            try:
                val = obj.chunk_count
            except Exception:
                val = None
            if not val:
                object.__setattr__(obj, "chunk_count", 0)

    async def execute(self, stmt, params=None):
        if self._execute_queue:
            return self._execute_queue.pop(0)
        return FakeResult([])

    async def delete(self, obj):
        self._deleted.append(obj)

    async def get(self, model, pk):
        for obj in self._added:
            if isinstance(obj, model) and obj.id == pk:
                return obj
        return None


# ── Auth and client fixtures ─────────────────────────────────

FAKE_USER_ID = uuid.UUID("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee")


@pytest.fixture()
def fake_user():
    return User(
        id=FAKE_USER_ID,
        email="testuser@example.com",
        hashed_password=hash_password("testpassword"),
    )


@pytest.fixture()
def override_auth(fake_user):
    app.dependency_overrides[get_current_user] = lambda: fake_user
    yield fake_user
    app.dependency_overrides.pop(get_current_user, None)


@pytest.fixture()
def fake_session():
    session = FakeAsyncSession()

    async def _override():
        yield session

    app.dependency_overrides[get_db_session] = _override
    yield session
    app.dependency_overrides.pop(get_db_session, None)


@pytest.fixture()
async def async_client():
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        yield client


class FakeToolCallingModel(FakeMessagesListChatModel):
    """A fake chat model that accepts bind_tools() without error.

    FakeMessagesListChatModel doesn't implement bind_tools(), so calling
    agent_node would crash. This subclass just returns self, because we
    control the scripted responses — we decide whether they have tool_calls.
    """

    def bind_tools(self, tools, **kwargs):
        return self


@pytest.fixture()
def make_chat_model():
    """Factory fixture: pass a list of AIMessages the 'LLM' should return."""

    def _factory(responses: list[AIMessage]) -> FakeToolCallingModel:
        return FakeToolCallingModel(responses=responses)

    return _factory


@pytest.fixture()
def make_guard_model():
    """Factory fixture: pass a list of string responses for the guard model.

    Guard nodes only read `.content` from the response, so FakeListChatModel
    (which returns plain strings) is sufficient — no tool calling needed.
    """

    def _factory(responses: list[str]) -> BaseChatModel:
        return FakeListChatModel(responses=responses)

    return _factory


# Modules that import the model getters by name. Patching only
# `app.agent.nodes` misses them, because each module holds its own reference.
_MODEL_MODULES = {
    "get_chat_model": ["app.agent.nodes_legacy", "app.agent.nodes.query_processor"],
    "get_guard_model": ["app.agent.nodes_legacy", "app.agent.nodes.fact_checker"],
}


@pytest.fixture()
def use_models(monkeypatch):
    """Point every graph node at the given fake chat and/or guard model."""

    def _apply(chat: BaseChatModel | None = None, guard: BaseChatModel | None = None) -> None:
        for name, model in (("get_chat_model", chat), ("get_guard_model", guard)):
            if model is None:
                continue
            for module in _MODEL_MODULES[name]:
                # import_module, not a dotted string: app.agent.nodes re-exports
                # functions named like its submodules, which shadow them.
                monkeypatch.setattr(importlib.import_module(module), name, lambda m=model: m)

    return _apply
