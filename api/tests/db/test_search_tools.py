"""Layer 2 — DB tests for search tools.

WHY: These tools build raw SQL with dynamic conditions. Bugs here mean
wrong results, SQL injection, or crashes on edge cases. We run against
real PostgreSQL with a controlled seed dataset so assertions are deterministic.

WHAT WE TEST:
- Keyword search finds the right movies
- Genre filter narrows results
- Rating search with min_rating threshold
- Edge cases: no results, special characters
"""

import pytest

from app.agent.tools.search import search_movies_by_keyword, search_movies_by_rating

pytestmark = pytest.mark.db


class TestSearchMoviesByKeyword:
    async def test_finds_by_title(self):
        result = await search_movies_by_keyword.ainvoke({"query": "Matrix"})
        assert "The Matrix" in result
        assert "ID:9901" in result

    async def test_finds_by_overview(self):
        result = await search_movies_by_keyword.ainvoke({"query": "hacker"})
        assert "The Matrix" in result

    async def test_finds_by_keyword(self):
        result = await search_movies_by_keyword.ainvoke({"query": "dystopia"})
        assert "The Matrix" in result

    async def test_genre_filter(self):
        result = await search_movies_by_keyword.ainvoke(
            {"query": "Matrix", "genre": "Action"}
        )
        assert "The Matrix" in result

    async def test_genre_filter_excludes(self):
        result = await search_movies_by_keyword.ainvoke(
            {"query": "Matrix", "genre": "Comedy"}
        )
        assert "No movies found" in result

    async def test_no_results(self):
        result = await search_movies_by_keyword.ainvoke(
            {"query": "xyznonexistent123"}
        )
        assert "No movies found" in result

    async def test_results_ordered_by_rating(self):
        result = await search_movies_by_keyword.ainvoke({"query": "the"})
        lines = [line for line in result.split("\n") if line.startswith("[ID:")]
        assert len(lines) >= 2
        ratings = []
        for line in lines:
            if "/10" in line:
                rating_str = line.split("—")[1].split("/10")[0].strip()
                ratings.append(float(rating_str))
        assert ratings == sorted(ratings, reverse=True)

    async def test_case_insensitive(self):
        result = await search_movies_by_keyword.ainvoke({"query": "matrix"})
        assert "The Matrix" in result


class TestSearchMoviesByRating:
    async def test_finds_high_rated(self):
        result = await search_movies_by_rating.ainvoke({"min_rating": 8.5})
        assert "The Matrix" in result
        assert "The Godfather" in result
        assert "A Bad Movie" not in result

    async def test_genre_filter(self):
        result = await search_movies_by_rating.ainvoke(
            {"min_rating": 8.0, "genre": "Crime"}
        )
        assert "The Godfather" in result
        assert "The Matrix" not in result

    async def test_year_filter(self):
        result = await search_movies_by_rating.ainvoke(
            {"min_rating": 7.0, "year_from": 2000}
        )
        assert "Inception" in result
        assert "The Matrix" not in result

    async def test_no_results_high_threshold(self):
        result = await search_movies_by_rating.ainvoke({"min_rating": 9.9})
        assert "No movies found" in result
