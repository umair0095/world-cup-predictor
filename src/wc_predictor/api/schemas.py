"""Pydantic schemas for API request and response bodies."""

from typing import Optional

from pydantic import BaseModel, Field


class ScorelineResponse(BaseModel):
    """One scoreline and its probability."""

    score: str
    probability: float


class MatchFixture(BaseModel):
    """A scheduled match from ``wc2026_matches.json``."""

    match_id: str
    group: Optional[str] = None
    date: Optional[str] = None
    home: str
    away: str
    neutral: bool = True
    stage: Optional[str] = None


class PredictionResponse(BaseModel):
    """Model output for a single match."""

    match_id: Optional[str] = None
    home: str
    away: str
    lambda_home: float
    lambda_away: float
    prob_home_win: float
    prob_draw: float
    prob_away_win: float
    most_likely_score: str
    top_scorelines: list[ScorelineResponse]


class PredictRequest(BaseModel):
    """Body for ad-hoc POST /predict."""

    home: str = Field(..., description="Home team name")
    away: str = Field(..., description="Away team name")
    neutral: bool = Field(True, description="Neutral venue (typical for World Cup)")


class HealthResponse(BaseModel):
    """GET /health response."""

    status: str
    version: str
