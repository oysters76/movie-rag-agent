from pydantic import BaseModel, Field


class MoviePreferences(BaseModel):
    search_terms: list[str] = Field(
        default_factory=list,
        max_length=5,
        description="Short phrases to search in movie titles, keywords, genres, and descriptions.",
    )
    genres: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="Genres the user asked for, such as comedy or science fiction.",
    )
    minimum_rating: float | None = Field(
        default=None,
        ge=0,
        le=10,
        description="Minimum movie rating, if the user specified one.",
    )
    release_year_from: int | None = Field(
        default=None,
        ge=1888,
        le=2100,
        description="Earliest release year requested, if any.",
    )
    exclude_terms: list[str] = Field(
        default_factory=list,
        max_length=5,
        description="Topics or qualities the user asked to avoid.",
    )