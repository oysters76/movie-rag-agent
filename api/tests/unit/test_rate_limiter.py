"""Layer 1 — unit tests for the in-memory sliding-window rate limiter.

WHY: The rate limiter is pure Python with a time dependency. We freeze time
to get deterministic, fast tests. No DB, no LLM, no network.

KEY TECHNIQUE: We import `_check_rate_limit` and `_request_log` directly,
then manipulate `_request_log` to simulate prior requests. For the sliding
window, we insert timestamps in the past and verify they get pruned.
"""

import time

import pytest

from app.api.v1.routes.chat import _check_rate_limit, _request_log
from app.core.config import settings

pytestmark = pytest.mark.unit


class TestRateLimiter:
    def test_allows_requests_under_limit(self):
        """First N requests (where N < limit) should pass without error."""
        for _ in range(settings.rate_limit_rpm - 1):
            _check_rate_limit("10.0.0.1")

    def test_blocks_at_limit(self):
        """The Nth request (at the limit) should raise 429."""
        for _ in range(settings.rate_limit_rpm):
            _check_rate_limit("10.0.0.1")

        from fastapi import HTTPException

        with pytest.raises(HTTPException) as exc_info:
            _check_rate_limit("10.0.0.1")
        assert exc_info.value.status_code == 429

    def test_different_ips_tracked_separately(self):
        """Each IP gets its own bucket."""
        for _ in range(settings.rate_limit_rpm):
            _check_rate_limit("10.0.0.1")

        _check_rate_limit("10.0.0.2")

    def test_old_timestamps_expire(self):
        """Requests older than 60 seconds should be pruned from the window."""
        old_time = time.time() - 61
        _request_log["10.0.0.3"] = [old_time] * settings.rate_limit_rpm

        _check_rate_limit("10.0.0.3")
        assert len(_request_log["10.0.0.3"]) == 1

    def test_window_is_sliding(self):
        """A mix of old and recent timestamps: old ones pruned, recent kept."""
        now = time.time()
        _request_log["10.0.0.4"] = [
            now - 120,
            now - 90,
            now - 30,
            now - 10,
        ]

        _check_rate_limit("10.0.0.4")
        assert len(_request_log["10.0.0.4"]) == 3
