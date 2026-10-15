"""Layer 1 — unit tests for the prompt wrapper functions.

WHY: prompts.py is a thin layer over prompt_loader. We verify each function
returns a non-empty string and that OUTPUT_GUARD_PROMPT correctly injects
the known_titles list. These tests catch broken wiring between the wrapper
and the YAML files.
"""

import pytest

from app.agent.prompts import (
    INPUT_GUARD_PROMPT,
    MOVIE_ASSISTANT,
    OUTPUT_GUARD_PROMPT,
    TOXICITY_CHECK_PROMPT,
)

pytestmark = pytest.mark.unit


class TestPromptFunctions:
    def test_movie_assistant_returns_string(self):
        result = MOVIE_ASSISTANT()
        assert isinstance(result, str)
        assert len(result) > 50

    def test_input_guard_returns_string(self):
        result = INPUT_GUARD_PROMPT()
        assert isinstance(result, str)
        assert len(result) > 10

    def test_toxicity_check_returns_string(self):
        result = TOXICITY_CHECK_PROMPT()
        assert isinstance(result, str)
        assert len(result) > 10

    def test_output_guard_injects_titles(self):
        titles = ["the matrix", "inception", "interstellar"]
        result = OUTPUT_GUARD_PROMPT(known_titles=titles)
        assert "the matrix" in result.lower()
        assert "inception" in result.lower()
        assert "interstellar" in result.lower()

    def test_movie_assistant_override(self):
        result = MOVIE_ASSISTANT(role="film critic")
        assert "film critic" in result
