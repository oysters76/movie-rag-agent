"""Root conftest — autouse fixtures that clear global mutable state between tests.

WHY each fixture exists:

1. rate_limit_log: The rate limiter uses a module-level dict (_request_log).
   Without clearing, a test that sends 20 requests would cause unrelated tests
   to get 429 errors.

2. prompt_cache: The prompt loader caches YAML files in a module-level dict.
   Without clearing, a test that modifies the cache would leak into others.

3. model_cache: get_chat_model() and get_guard_model() use @lru_cache.
   Once called, they cache the real model forever. Clearing ensures monkeypatches
   in later tests take effect.
"""

import pytest


@pytest.fixture(autouse=True)
def _clear_rate_limit_log():
    """Reset the in-memory rate limit between tests."""
    from app.api.v1.routes.chat import _request_log

    _request_log.clear()
    yield
    _request_log.clear()


@pytest.fixture(autouse=True)
def _clear_prompt_cache():
    """Ensure prompt loader re-reads YAML so tests don't leak cached state."""
    from app.agent.prompt_loader import _cache

    _cache.clear()
    yield
    _cache.clear()


@pytest.fixture(autouse=True)
def _clear_model_cache():
    """Clear LRU caches on model factories so monkeypatches take effect."""
    from app.agent.models import get_chat_model, get_guard_model

    get_chat_model.cache_clear()
    get_guard_model.cache_clear()
    yield
    get_chat_model.cache_clear()
    get_guard_model.cache_clear()
