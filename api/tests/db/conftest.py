"""Layer 2 conftest — real PostgreSQL fixtures for tool tests.

WHY A REAL DB:
The search tools use raw SQL with ILIKE and PostgreSQL-specific ordering.
SQLite doesn't support ILIKE. Mocking the session hides real SQL bugs.
So we spin up a test schema in the same Postgres instance.

KEY TECHNIQUE:
We monkeypatch `session_factory` at the CONSUMER site:
  - app.agent.tools.search.session_factory
  - app.agent.tools.details.session_factory

NOT at `app.db.session.session_factory`. Why? Because Python imports bind
names at import time. By the time tests run, search.py already has its own
reference to session_factory. Patching the source module doesn't update
the copy that search.py holds. Patching at the consumer site does.
"""

import datetime

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.core.config import settings

# NullPool: pytest-asyncio gives each test its own event loop, and a pooled
# asyncpg connection is bound to the loop that opened it.
# The tests run in their own schema, so the 4,803 movies seeded by the
# migrations don't change the results and the real table is never touched.
TEST_SCHEMA = "layer2_tests"
TEST_ENGINE = create_async_engine(
    settings.database_url,
    echo=False,
    poolclass=NullPool,
    connect_args={"server_settings": {"search_path": TEST_SCHEMA}},
)
TEST_SESSION_FACTORY = async_sessionmaker(TEST_ENGINE, expire_on_commit=False)

SEED_MOVIES = [
    {
        "id": 9901,
        "title": "The Matrix",
        "original_title": "The Matrix",
        "genres": "Action, Sci-Fi",
        "overview": "A computer hacker learns about the true nature of reality.",
        "keywords": "virtual reality, dystopia, artificial intelligence",
        "vote_average": 8.7,
        "vote_count": 25000,
        "release_date": datetime.date(1999, 3, 31),
        "runtime": 136,
        "director": "Lana Wachowski",
        "cast": "Keanu Reeves, Laurence Fishburne",
        "tagline": "Welcome to the Real World",
    },
    {
        "id": 9902,
        "title": "Inception",
        "original_title": "Inception",
        "genres": "Action, Sci-Fi, Thriller",
        "overview": "A thief who steals corporate secrets through dream-sharing technology.",
        "keywords": "dream, heist, subconscious",
        "vote_average": 8.4,
        "vote_count": 30000,
        "release_date": datetime.date(2010, 7, 16),
        "runtime": 148,
        "director": "Christopher Nolan",
        "cast": "Leonardo DiCaprio, Tom Hardy",
        "tagline": "Your mind is the scene of the crime",
    },
    {
        "id": 9903,
        "title": "The Godfather",
        "original_title": "The Godfather",
        "genres": "Crime, Drama",
        "overview": "The aging patriarch of an organized crime dynasty transfers control.",
        "keywords": "mafia, family, crime",
        "vote_average": 9.2,
        "vote_count": 18000,
        "release_date": datetime.date(1972, 3, 24),
        "runtime": 175,
        "director": "Francis Ford Coppola",
        "cast": "Marlon Brando, Al Pacino",
        "tagline": "An offer you can't refuse",
    },
    {
        "id": 9904,
        "title": "Toy Story",
        "original_title": "Toy Story",
        "genres": "Animation, Comedy, Family",
        "overview": "A cowboy doll is threatened by a new spaceman action figure.",
        "keywords": "toy, friendship, animation",
        "vote_average": 7.9,
        "vote_count": 12000,
        "release_date": datetime.date(1995, 11, 22),
        "runtime": 81,
        "director": "John Lasseter",
        "cast": "Tom Hanks, Tim Allen",
        "tagline": "The adventure takes off!",
    },
    {
        "id": 9905,
        "title": "A Bad Movie",
        "original_title": "A Bad Movie",
        "genres": "Drama",
        "overview": "Nothing happens.",
        "keywords": "boring",
        "vote_average": 2.1,
        "vote_count": 50,
        "release_date": datetime.date(2020, 1, 1),
        "runtime": 90,
        "director": "Nobody",
        "cast": "Unknown",
        "tagline": None,
    },
]


@pytest.fixture(scope="session")
def event_loop_policy():
    """Use the default event loop policy for the test session."""
    import asyncio

    return asyncio.DefaultEventLoopPolicy()


@pytest.fixture(scope="session", autouse=True)
async def _seed_test_db():
    """Create a fresh test schema with a movies table and seed it once per session."""
    async with TEST_ENGINE.begin() as conn:
        await conn.execute(text(f"DROP SCHEMA IF EXISTS {TEST_SCHEMA} CASCADE"))
        await conn.execute(text(f"CREATE SCHEMA {TEST_SCHEMA}"))
        await conn.execute(text("""
            CREATE TABLE movies (
                id INTEGER PRIMARY KEY,
                csv_index INTEGER NOT NULL,
                title TEXT,
                original_title TEXT,
                genres TEXT,
                overview TEXT,
                keywords TEXT,
                vote_average DOUBLE PRECISION,
                vote_count INTEGER,
                release_date DATE,
                runtime DOUBLE PRECISION,
                director TEXT,
                "cast" TEXT,
                tagline TEXT
            )
        """))
        for movie in SEED_MOVIES:
            await conn.execute(text("""
                INSERT INTO movies (id, csv_index, title, original_title, genres, overview,
                    keywords, vote_average, vote_count, release_date, runtime,
                    director, "cast", tagline)
                VALUES (:id, :id, :title, :original_title, :genres, :overview,
                    :keywords, :vote_average, :vote_count, :release_date,
                    :runtime, :director, :cast, :tagline)
            """), movie)

    yield

    async with TEST_ENGINE.begin() as conn:
        await conn.execute(text(f"DROP SCHEMA IF EXISTS {TEST_SCHEMA} CASCADE"))


@pytest.fixture(autouse=True)
def _patch_session_factory(monkeypatch):
    """Replace session_factory in every tool module with our test version."""
    monkeypatch.setattr("app.agent.tools.search.session_factory", TEST_SESSION_FACTORY)
    monkeypatch.setattr("app.agent.tools.details.session_factory", TEST_SESSION_FACTORY)
