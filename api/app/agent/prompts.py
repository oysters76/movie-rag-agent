"""Agent system prompts — loaded from YAML templates.

Prompt content lives in the prompts/ directory as YAML + Jinja2 templates.
This module exposes them as simple callables for the rest of the app.

To change a prompt: edit the YAML file, not this module.
To override variables at runtime: pass kwargs to the function.

Examples:
    # Default prompt:
    MOVIE_ASSISTANT()

    # Override a variable:
    MOVIE_ASSISTANT(role="film critic")
"""

from app.agent.prompt_loader import load_prompt


def MOVIE_ASSISTANT(**overrides: object) -> str:
    """Main agent system prompt."""
    return load_prompt("movie_assistant", **overrides)


def INPUT_GUARD_PROMPT(**overrides: object) -> str:
    """Topic classifier prompt."""
    return load_prompt("input_guard", **overrides)


def TOXICITY_CHECK_PROMPT(**overrides: object) -> str:
    """Content safety classifier prompt."""
    return load_prompt("toxicity_check", **overrides)


def OUTPUT_GUARD_PROMPT(*, known_titles: list[str]) -> str:
    """Fact-checker prompt — requires the list of known movie titles."""
    return load_prompt("output_guard", known_titles=known_titles)


def QUERY_PROCESSOR_PROMPT(**overrides: object) -> str:
    """Query rewriting/expansion prompt for RAG retrieval."""
    return load_prompt("query_processor", **overrides)


def RAG_FACT_CHECK_PROMPT(**overrides: object) -> str:
    """RAG fact-checker prompt — verifies claims against source chunks."""
    return load_prompt("rag_fact_check", **overrides)
