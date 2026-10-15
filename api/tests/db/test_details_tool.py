"""Layer 2 — DB tests for the get_movie_details tool.

WHY: This tool formats a single movie's full details. Bugs here mean
wrong formatting, missing fields, or crashes on NULL values. We test
with known seed data and a movie that has a NULL tagline.
"""

import pytest

from app.agent.tools.details import get_movie_details

pytestmark = pytest.mark.db


class TestGetMovieDetails:
    async def test_returns_full_details(self):
        result = await get_movie_details.ainvoke({"movie_id": 9901})
        assert "Title: The Matrix (1999)" in result
        assert "Action, Sci-Fi" in result
        assert "8.7/10" in result
        assert "Keanu Reeves" in result
        assert "Lana Wachowski" in result
        assert "Welcome to the Real World" in result

    async def test_handles_null_tagline(self):
        result = await get_movie_details.ainvoke({"movie_id": 9905})
        assert "Title: A Bad Movie" in result
        assert "Tagline: N/A" in result

    async def test_not_found(self):
        result = await get_movie_details.ainvoke({"movie_id": 999999})
        assert "No movie found" in result
