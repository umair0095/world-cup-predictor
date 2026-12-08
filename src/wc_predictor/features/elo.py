"""Chronological Elo rating system for international teams.

Ratings are updated after each match in date order. ``snapshot()`` captures
pre-match ratings for features; ``update()`` applies the result. This prevents
using future information when training or predicting past/future fixtures.
"""

from dataclasses import dataclass, field

import pandas as pd

from wc_predictor.config import settings


@dataclass
class EloState:
    """Mutable Elo ratings for all teams seen so far."""

    ratings: dict[str, float] = field(default_factory=dict)
    k: float = settings.elo_k
    home_advantage: float = settings.elo_home_advantage
    initial: float = settings.elo_initial

    def get(self, team: str) -> float:
        """Current rating, or ``initial`` for teams not yet seen."""
        return self.ratings.get(team, self.initial)

    def expected_score(self, rating_a: float, rating_b: float) -> float:
        """Expected score (0–1) for team A vs team B using the logistic Elo formula."""
        return 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 400))

    def update(
        self,
        home: str,
        away: str,
        home_goals: int,
        away_goals: int,
        neutral: bool = False,
    ) -> None:
        """Adjust both teams' ratings after a finished match."""
        home_rating = self.get(home)
        away_rating = self.get(away)

        home_effective = home_rating if neutral else home_rating + self.home_advantage
        expected_home = self.expected_score(home_effective, away_rating)

        if home_goals > away_goals:
            actual_home = 1.0
        elif home_goals < away_goals:
            actual_home = 0.0
        else:
            actual_home = 0.5

        delta = self.k * (actual_home - expected_home)
        self.ratings[home] = home_rating + delta
        self.ratings[away] = away_rating - delta

    def snapshot(self, home: str, away: str, neutral: bool = False) -> tuple[float, float, float]:
        """Pre-match ratings: (home_elo, away_elo, effective_home_minus_away)."""
        home_rating = self.get(home)
        away_rating = self.get(away)
        home_effective = home_rating if neutral else home_rating + self.home_advantage
        return home_rating, away_rating, home_effective - away_rating


def compute_elo_history(matches: pd.DataFrame) -> pd.DataFrame:
    """Return one row per match with pre-match Elo features (no leakage).

    Matches must be sorted by date. Ratings update only after each row is recorded.
    """
    state = EloState()
    records: list[dict] = []

    for row in matches.itertuples(index=False):
        neutral = bool(row.is_neutral)
        home_elo, away_elo, elo_diff = state.snapshot(row.home_team, row.away_team, neutral)
        records.append(
            {
                "date": row.date,
                "home_team": row.home_team,
                "away_team": row.away_team,
                "elo_home": home_elo,
                "elo_away": away_elo,
                "elo_diff": elo_diff,
            }
        )
        state.update(row.home_team, row.away_team, row.home_goals, row.away_goals, neutral)

    return pd.DataFrame(records)
