import csv
from datetime import date
from pathlib import Path
from typing import Any

import sqlalchemy as sa
from alembic import op

revision = "0002_seed_movies"
down_revision = "0001_enable_pgvector"
branch_labels = None
depends_on = None

SEED_FILE = Path(__file__).parents[2] / "seeds" / "movies.csv"
EXPECTED_HEADERS = (
    "index",
    "budget",
    "genres",
    "homepage",
    "id",
    "keywords",
    "original_language",
    "original_title",
    "overview",
    "popularity",
    "production_companies",
    "production_countries",
    "release_date",
    "revenue",
    "runtime",
    "spoken_languages",
    "status",
    "tagline",
    "title",
    "vote_average",
    "vote_count",
    "cast",
    "crew",
    "director",
)

movies = sa.Table(
    "movies",
    sa.MetaData(),
    sa.Column("id", sa.Integer(), primary_key=True),
    sa.Column("csv_index", sa.Integer(), nullable=False),
    sa.Column("budget", sa.BigInteger()),
    sa.Column("genres", sa.Text()),
    sa.Column("homepage", sa.Text()),
    sa.Column("keywords", sa.Text()),
    sa.Column("original_language", sa.String(8)),
    sa.Column("original_title", sa.Text(), nullable=False),
    sa.Column("overview", sa.Text()),
    sa.Column("popularity", sa.Float()),
    sa.Column("production_companies", sa.Text()),
    sa.Column("production_countries", sa.Text()),
    sa.Column("release_date", sa.Date()),
    sa.Column("revenue", sa.BigInteger()),
    sa.Column("runtime", sa.Float()),
    sa.Column("spoken_languages", sa.Text()),
    sa.Column("status", sa.String(32)),
    sa.Column("tagline", sa.Text()),
    sa.Column("title", sa.Text(), nullable=False),
    sa.Column("vote_average", sa.Float()),
    sa.Column("vote_count", sa.Integer()),
    sa.Column("cast", sa.Text()),
    sa.Column("crew", sa.Text()),
    sa.Column("director", sa.Text()),
)


def _optional(value: str, convert: Any) -> Any:
    return convert(value) if value else None


def _movie_from_csv(row: dict[str, str]) -> dict[str, Any]:
    return {
        "id": int(row["id"]),
        "csv_index": int(row["index"]),
        "budget": _optional(row["budget"], int),
        "genres": row["genres"] or None,
        "homepage": row["homepage"] or None,
        "keywords": row["keywords"] or None,
        "original_language": row["original_language"] or None,
        "original_title": row["original_title"],
        "overview": row["overview"] or None,
        "popularity": _optional(row["popularity"], float),
        "production_companies": row["production_companies"] or None,
        "production_countries": row["production_countries"] or None,
        "release_date": _optional(row["release_date"], date.fromisoformat),
        "revenue": _optional(row["revenue"], int),
        "runtime": _optional(row["runtime"], float),
        "spoken_languages": row["spoken_languages"] or None,
        "status": row["status"] or None,
        "tagline": row["tagline"] or None,
        "title": row["title"],
        "vote_average": _optional(row["vote_average"], float),
        "vote_count": int(row["vote_count"]),
        "cast": row["cast"] or None,
        "crew": row["crew"] or None,
        "director": row["director"] or None,
    }


def upgrade() -> None:
    movies.create(op.get_bind())
    batch: list[dict[str, Any]] = []
    expected_count = 0

    with SEED_FILE.open(encoding="utf-8-sig", newline="") as seed_file:
        reader = csv.DictReader(seed_file)
        if tuple(reader.fieldnames or ()) != EXPECTED_HEADERS:
            raise ValueError(f"Unexpected columns in movie seed file: {SEED_FILE}")

        for row in reader:
            batch.append(_movie_from_csv(row))
            expected_count += 1
            if len(batch) == 100:
                op.bulk_insert(movies, batch)
                batch.clear()

    if batch:
        op.bulk_insert(movies, batch)

    if expected_count == 0:
        raise ValueError(f"Movie seed file is empty: {SEED_FILE}")


def downgrade() -> None:
    movies.drop(op.get_bind())
