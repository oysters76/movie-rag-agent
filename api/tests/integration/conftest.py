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

import pytest
from langchain_community.chat_models.fake import FakeListChatModel, FakeMessagesListChatModel
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage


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
