
"""Graph assembly. Wires nodes and edges - no logic lives here""" 

from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from app.agent.nodes import (
    after_input_guard,
    agent_node,
    input_guard,
    output_guard,
    should_continue,
)
from app.agent.state import AgentState
from app.agent.tools import all_tools

builder = StateGraph(AgentState) 

builder.add_node("input_guard", input_guard) 
builder.add_node("agent", agent_node) 
builder.add_node("tools", ToolNode(all_tools)) 
builder.add_node("output_guard", output_guard)

builder.add_edge(START, "input_guard") 
builder.add_conditional_edges(
    "input_guard", 
    after_input_guard, 
    {"agent": "agent", "end": END} 
)
builder.add_conditional_edges(
    "agent",
    should_continue, 
    {"tools": "tools", "end": "output_guard"}, 
)
builder.add_edge("tools", "agent") 
builder.add_edge("output_guard", END) 

chat_graph = builder.compile() 