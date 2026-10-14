from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.agent.models import get_chat_model, get_guard_model
from app.agent.prompts import INPUT_GUARD_PROMPT, MOVIE_ASSISTANT, TOXICITY_CHECK_PROMPT
from app.agent.state import AgentState
from app.agent.tools import all_tools

# ── Agent node ────────────────────────────────────────────────


async def agent_node(state: AgentState):
    """The reasoning node. The LLM decides what to do next."""
    llm = get_chat_model().bind_tools(all_tools)
    response = await llm.ainvoke(
        [SystemMessage(content=MOVIE_ASSISTANT)] + state["messages"]
    )
    return {"messages": [response]}


def should_continue(state: AgentState) -> str:
    """Route: if the LLM made tool calls -> 'tools' otherwise -> 'end'."""
    last_message = state["messages"][-1]
    if last_message.tool_calls:
        return "tools"
    return "end"


# ── Input guard (uses cheap model) ────────────────────────────


async def input_guard(state: AgentState):
    """Reject toxic or off-topic messages before they reach the agent."""
    guard_llm = get_guard_model()
    last_msg = state["messages"][-1]

    # Step 1: Toxicity check
    toxicity = await guard_llm.ainvoke([
        SystemMessage(content=TOXICITY_CHECK_PROMPT),
        last_msg,
    ])

    if "UNSAFE" in toxicity.content:
        return {
            "messages": [
                AIMessage(
                    content="I'm not able to respond to that type of message. "
                    "I'm here to help you find great movies. "
                    "What kind of film are you in the mood for?"
                )
            ]
        }

    # Step 2: Topic check
    topic = await guard_llm.ainvoke([
        SystemMessage(content=INPUT_GUARD_PROMPT),
        last_msg,
    ])

    if "OFF_TOPIC" in topic.content:
        return {
            "messages": [
                AIMessage(
                    content="I'm a movie recommendation assistant. "
                    "I can help you find movies, get details about films, "
                    "or recommend something based on your taste. "
                    "What kind of movie are you looking for?"
                )
            ]
        }

    return state


# ── Output guard (uses cheap model) ──────────────────────────


async def output_guard(state: AgentState):
    """Ensure the agent's reply only references movies returned by tools."""
    messages = state["messages"]

    tool_results = []
    for msg in messages:
        if msg.type == "tool":
            tool_results.append(msg.content)

    last_msg = messages[-1]

    # Case 1: Agent never called a tool but tried to recommend
    if not tool_results and len(messages) > 2:
        return {
            "messages": [
                AIMessage(
                    content="Let me search the database for you. "
                    "Could you tell me what kind of movie you're looking for?"
                )
            ]
        }

    # Case 2: Agent called tools — verify its reply only uses those results
    if tool_results:
        known_titles = set()
        for result in tool_results:
            for line in result.split("\n"):
                if line.startswith("[ID:"):
                    title_part = line.split("]", 1)[-1].strip()
                    title = title_part.split("(")[0].strip()
                    if title:
                        known_titles.add(title.lower())
                if line.startswith("Title:"):
                    title = line.split(":", 1)[-1].split("(")[0].strip()
                    if title:
                        known_titles.add(title.lower())

        if known_titles:
            guard_llm = get_guard_model()
            check = await guard_llm.ainvoke([
                SystemMessage(
                    content=(
                        "You are a fact-checker. The following movie titles were "
                        f"found in the database: {', '.join(known_titles)}\n\n"
                        "Does the assistant's reply ONLY recommend or mention "
                        "movies from this list? Respond with exactly YES or NO."
                    )
                ),
                HumanMessage(content=last_msg.content),
            ])

            if "NO" in check.content.upper():
                return {
                    "messages": [
                        AIMessage(
                            content="I can only recommend movies from our database. "
                            "Let me search again with different terms. "
                            "What kind of movie are you looking for?"
                        )
                    ]
                }

    return state


# ── Routing ───────────────────────────────────────────────────


def after_input_guard(state: AgentState) -> str:
    """If the guard already produced a rejection, skip to end."""
    last_msg = state["messages"][-1]
    if last_msg.type == "ai" and not last_msg.tool_calls:
        return "end"
    return "agent"
