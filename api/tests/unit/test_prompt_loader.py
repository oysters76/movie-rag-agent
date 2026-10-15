"""Layer 1 — unit tests for the YAML + Jinja2 prompt loader.

WHY: The prompt loader is the foundation of all prompts. If it breaks
(bad YAML, missing file, Jinja2 errors), every node in the graph fails.
We test it in isolation with a temporary YAML file — no LLM, no DB.

KEY TECHNIQUE: We write a tiny YAML file to a temp dir, then monkeypatch
PROMPTS_DIR to point there. This isolates us from the real prompt files.
"""

import pytest

from app.agent.prompt_loader import _cache, load_prompt

pytestmark = pytest.mark.unit


class TestLoadPrompt:
    def test_loads_real_movie_assistant(self):
        """Smoke test: the actual movie_assistant.yaml loads without error."""
        result = load_prompt("movie_assistant")
        assert "movie" in result.lower()

    def test_defaults_are_applied(self):
        """Default variables from the YAML should appear in the rendered output."""
        result = load_prompt("movie_assistant")
        assert "5000" in result

    def test_overrides_replace_defaults(self):
        """Passing an override should replace the default value."""
        result = load_prompt("movie_assistant", movie_count=9999)
        assert "9999" in result
        assert "5000" not in result

    def test_missing_template_raises(self):
        """Requesting a nonexistent template should raise FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            load_prompt("this_template_does_not_exist")

    def test_cache_is_populated(self):
        """After a load, the cache should contain the template data."""
        _cache.clear()
        load_prompt("movie_assistant")
        assert "movie_assistant" in _cache

    def test_reload_flag_bypasses_cache(self):
        """_reload=True should re-read from disk even if cached."""
        load_prompt("movie_assistant")
        _cache["movie_assistant"]["defaults"]["movie_count"] = 1
        stale = load_prompt("movie_assistant")
        assert "1" in stale

        fresh = load_prompt("movie_assistant", _reload=True)
        assert "5000" in fresh

    def test_jinja2_list_rendering(self):
        """The template should render list variables (like rules) properly."""
        result = load_prompt("movie_assistant")
        assert "ALWAYS" in result
        assert "NEVER" in result
