"""Load and render YAML + Jinja2 prompt templates.

Usage:
    from app.agent.prompt_loader import load_prompt

    # Use defaults:
    prompt = load_prompt("movie_assistant")

    # Override variables:
    prompt = load_prompt("movie_assistant", role="film critic", movie_count=10000)

    # Reload from disk (after editing a YAML file):
    prompt = load_prompt("movie_assistant", _reload=True)
"""

from pathlib import Path

import yaml
from jinja2 import Template

PROMPTS_DIR = Path(__file__).parent / "prompts"

_cache: dict[str, dict] = {}


def load_prompt(name: str, *, _reload: bool = False, **overrides) -> str:
    """Load a prompt template by name and render it with variables.

    Args:
        name: The prompt filename (without .yaml extension).
        _reload: Force re-read from disk, bypassing cache.
        **overrides: Variables that override the YAML defaults.

    Returns:
        The rendered prompt string.
    """
    if _reload or name not in _cache:
        path = PROMPTS_DIR / f"{name}.yaml"
        if not path.exists():
            raise FileNotFoundError(f"Prompt template not found: {path}")
        _cache[name] = yaml.safe_load(path.read_text())

    config = _cache[name]
    variables = {**config.get("defaults", {}), **overrides}
    template = Template(config["template"], keep_trailing_newline=False)
    return template.render(**variables).strip()
