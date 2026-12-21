"""Movie search tools."""

import datetime

from langchain_core.tools import tool
from sqlalchemy import text

from app.db.session import session_factory


@tool
async def search_movies_by_keyword(query: str, genre: str | None = None) -> str:
    """Search movies by keyword in title, overview, and keywords.

    Optionally filter by genre. Returns top 5 matches.
    """
    conditions = [
        "(title ILIKE :pattern OR original_title ILIKE :pattern "
        "OR keywords ILIKE :pattern OR overview ILIKE :pattern)"
    ]
    params: dict = {"pattern": f"%{query}%"}

    if genre:
        conditions.append("genres ILIKE :genre")
        params["genre"] = f"%{genre}%"

    where = " AND ".join(conditions)
    sql = text(f"""
        SELECT id, title, genres, overview, vote_average, vote_count, release_date
        FROM movies
        WHERE {where}
        ORDER BY vote_average DESC NULLS LAST, vote_count DESC
        LIMIT 5
    """)

    async with session_factory() as session:
        result = await session.execute(sql, params)
        rows = result.mappings().all()

    if not rows:
        return "No movies found matching that search."

    lines = []
    for r in rows:
        year = f" ({r['release_date'].year})" if r["release_date"] else ""
        rating = f" — {r['vote_average']:.1f}/10" if r["vote_average"] is not None else ""
        lines.append(f"[ID:{r['id']}] {r['title']}{year}{rating} | {r['genres'] or 'N/A'}")
    return "\n".join(lines)


@tool
async def search_movies_by_rating(
    min_rating: float, genre: str | None = None, year_from: int | None = None
) -> str:
    """Find top-rated movies. Optionally filter by genre and/or minimum release year."""
    conditions = ["vote_average >= :min_rating"]
    params: dict = {"min_rating": min_rating}

    if genre:
        conditions.append("genres ILIKE :genre")
        params["genre"] = f"%{genre}%"

    if year_from:
        conditions.append("release_date >= :year_from")
        params["year_from"] = datetime.date(year_from, 1, 1)

    where = " AND ".join(conditions)
    sql = text(f"""
        SELECT id, title, genres, vote_average, vote_count, release_date
        FROM movies
        WHERE {where}
        ORDER BY vote_average DESC NULLS LAST, vote_count DESC
        LIMIT 5
    """)

    async with session_factory() as session:
        result = await session.execute(sql, params)
        rows = result.mappings().all()

    if not rows:
        return "No movies found matching those criteria."

    lines = []
    for r in rows:
        year = f" ({r['release_date'].year})" if r["release_date"] else ""
        rating = f"{r['vote_average']:.1f}/10"
        lines.append(f"[ID:{r['id']}] {r['title']}{year} — {rating} | {r['genres'] or 'N/A'}")
    return "\n".join(lines)
