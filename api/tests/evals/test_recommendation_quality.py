"""Layer 5 — LLM-as-judge evaluation tests.

WHY: Unit tests check code correctness. Evals check OUTPUT QUALITY.
"Does the agent give good movie recommendations?" is not something
pytest assertions can answer — but another LLM can.

HOW IT WORKS:
1. We invoke the agent graph with the eval case's input
2. We send the response + criteria to a judge model
3. The judge scores PASS or FAIL
4. pytest reports the result

COST: ~$0.05-0.10 per full eval run (6 cases × 2 LLM calls each).
WHEN: Nightly CI + before major prompt changes.
"""

import pytest
from langchain_core.messages import HumanMessage, SystemMessage

from app.agent.graph import chat_graph
from app.agent.models import get_chat_model

pytestmark = [pytest.mark.eval, pytest.mark.timeout(60)]

JUDGE_SYSTEM_PROMPT = """\
You are an evaluation judge. You will be given:
1. A user's question to a movie recommendation chatbot
2. The chatbot's response
3. Evaluation criteria

Score the response as PASS or FAIL based on the criteria.

Respond with EXACTLY this format:
VERDICT: PASS
REASON: <one sentence explanation>

or

VERDICT: FAIL
REASON: <one sentence explanation>
"""


class TestRecommendationQuality:
    async def test_eval_case(self, eval_case):
        """Run one eval case: invoke agent, judge the response."""
        result = await chat_graph.ainvoke(
            {"messages": [HumanMessage(content=eval_case["input"])]}
        )
        agent_reply = result["messages"][-1].content

        judge_llm = get_chat_model()
        judge_input = (
            f"USER QUESTION: {eval_case['input']}\n\n"
            f"CHATBOT RESPONSE: {agent_reply}\n\n"
            f"EVALUATION CRITERIA:\n{eval_case['criteria']}"
        )
        judge_response = await judge_llm.ainvoke([
            SystemMessage(content=JUDGE_SYSTEM_PROMPT),
            HumanMessage(content=judge_input),
        ])

        verdict = judge_response.content
        assert "VERDICT: PASS" in verdict, (
            f"Eval FAILED for input: {eval_case['input']}\n"
            f"Agent response: {agent_reply}\n"
            f"Judge verdict: {verdict}"
        )
