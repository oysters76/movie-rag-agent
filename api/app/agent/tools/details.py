"""Movie details tool."""

from langchain_core.tools import tool
from sqlalchemy import text

from app.db.session import session_factory


@tool
async def get_movie_details(movie_id: int) -> str:
    """Get full details for a specific movie by its ID."""
    sql = text("""
        SELECT id, title, genres, overview, vote_average, vote_count,
               release_date, runtime, director, "cast", tagline
        FROM movies
        WHERE id = :movie_id
    """)

    async with session_factory() as session:
        result = await session.execute(sql, {"movie_id": movie_id})
        row = result.mappings().first()

    if not row:
        return f"No movie found with ID {movie_id}."

    year = f" ({row['release_date'].year})" if row["release_date"] else ""
    return (
        f"Title: {row['title']}{year}\n"
        f"Genres: {row['genres'] or 'N/A'}\n"
        f"Rating: {row['vote_average']}/10 ({row['vote_count']} votes)\n"
        f"Runtime: {row['runtime']} min\n"
        f"Director: {row['director'] or 'N/A'}\n"
        f"Cast: {row['cast'] or 'N/A'}\n"
        f"Tagline: {row['tagline'] or 'N/A'}\n"
        f"Overview: {row['overview'] or 'N/A'}"
    )
