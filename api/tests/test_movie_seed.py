import csv
from pathlib import Path

SEED_FILE = Path(__file__).parents[1] / "seeds" / "movies.csv"


def test_movie_seed_has_expected_rows_and_unique_ids() -> None:
    with SEED_FILE.open(encoding="utf-8-sig", newline="") as seed_file:
        reader = csv.DictReader(seed_file)
        movie_ids = [row["id"] for row in reader]

    assert len(movie_ids) == 4803
    assert len(set(movie_ids)) == len(movie_ids)


def test_movie_seed_keeps_crew_data_as_original_text() -> None:
    with SEED_FILE.open(encoding="utf-8-sig", newline="") as seed_file:
        reader = csv.DictReader(seed_file)
        first_movie = next(reader)

    assert first_movie["crew"].startswith("[{'name':")
