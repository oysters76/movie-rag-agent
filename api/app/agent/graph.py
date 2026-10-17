
"""Graph assembly — wires nodes and edges into the agent pipeline.

Flow:
  START → input_guard → [if OK] → query_processor → agent
                        [if rejected] → END
  agent → [if tool_calls] → tools → reranker → agent  (loop)
        → [if done]        → fact_checker → END
"""

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from app.agent.nodes import (
    after_input_guard,
    agent_node,
    fact_checker,
    input_guard,
    query_processor,
    reranker,
    should_continue,
)
from app.agent.state import AgentState
from app.agent.tools import all_tools

_builder = StateGraph(AgentState)

_builder.add_node("input_guard", input_guard)
_builder.add_node("query_processor", query_processor)
_builder.add_node("agent", agent_node)
_builder.add_node("tools", ToolNode(all_tools))
_builder.add_node("reranker", reranker)
_builder.add_node("fact_checker", fact_checker)

_builder.add_edge(START, "input_guard")
_builder.add_conditional_edges(
    "input_guard",
    after_input_guard,
    {"agent": "query_processor", "end": END},
)
_builder.add_edge("query_processor", "agent")
_builder.add_conditional_edges(
    "agent",
    should_continue,
    {"tools": "tools", "end": "fact_checker"},
)
_builder.add_edge("tools", "reranker")
_builder.add_edge("reranker", "agent")
_builder.add_edge("fact_checker", END)

chat_graph = _builder.compile()


def build_graph(checkpointer: BaseCheckpointSaver | None = None):
    return _builder.compile(checkpointer=checkpointer)
