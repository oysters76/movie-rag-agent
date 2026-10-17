from pydantic import BaseModel, Field


# ── Query processing ─────────────────────────────────────────


class ExpandedQuery(BaseModel):
    """Structured output from the query processor LLM call."""

    rewritten_queries: list[str] = Field(
        max_length=3,
        description="Semantically diverse reformulations of the user's question.",
    )
    sub_questions: list[str] = Field(
        default_factory=list,
        max_length=4,
        description="Decomposed sub-questions for complex queries.",
    )
    resolved_references: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Pronoun/reference resolutions from conversation history, "
            "e.g. {'it': 'Q3 earnings report.pdf'}."
        ),
    )


# ── Fact-checking ────────────────────────────────────────────


class ClaimVerification(BaseModel):
    """One claim extracted from the agent's response and its verification."""

    claim: str = Field(description="A specific factual claim from the response.")
    supported: bool = Field(description="Whether the source documents support this claim.")
    supporting_chunk_id: str | None = Field(
        default=None,
        description="The chunk_id that supports this claim, if supported.",
    )
    excerpt: str | None = Field(
        default=None,
        description="The relevant excerpt from the supporting chunk.",
    )
    confidence: float = Field(
        ge=0.0, le=1.0,
        description="How strongly the chunk supports the claim (0-1).",
    )


class FactCheckResult(BaseModel):
    """Output of the fact-checking LLM call."""

    all_claims_supported: bool = Field(
        description="True if every factual claim is supported by the sources.",
    )
    verifications: list[ClaimVerification] = Field(
        description="Verification result for each extracted claim.",
    )


# ── Movie preferences (existing) ────────────────────────────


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