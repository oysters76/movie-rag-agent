"""Layer 5 conftest — eval dataset loader and judge model.

WHY LLM-AS-JUDGE:
Exact string matching is too brittle for LLM outputs. Instead, we use
a second LLM (the "judge") to evaluate whether the agent's response
meets semantic criteria. This is the same technique used by major AI labs
for evaluating model quality.

HOW IT WORKS:
1. Load test cases from cases.yaml (input + criteria pairs)
2. Run the agent on each input to get a response
3. Send (response, criteria) to the judge model
4. Judge returns PASS/FAIL with reasoning
5. pytest reports pass/fail per case
"""

from pathlib import Path

import pytest
import yaml

CASES_FILE = Path(__file__).parent / "cases.yaml"


def load_eval_cases():
    """Load evaluation cases from YAML file."""
    cases = yaml.safe_load(CASES_FILE.read_text())
    return cases


@pytest.fixture(params=load_eval_cases(), ids=lambda c: c["input"][:50])
def eval_case(request):
    """Parametrized fixture: yields one eval case at a time."""
    return request.param
