"""Convert expected goals into score and outcome probabilities.

Uses independent Poisson distributions for home and away goals to build a
joint score matrix, then aggregates cells for win/draw/loss and top scorelines.
"""

from dataclasses import dataclass

import numpy as np
from scipy.stats import poisson


@dataclass
class Scoreline:
    """A single scoreline with its probability mass from the score matrix."""

    home: int
    away: int
    probability: float


@dataclass
class MatchPrediction:
    """Full prediction output for one fixture."""

    home_team: str
    away_team: str
    lambda_home: float  # expected home goals
    lambda_away: float  # expected away goals
    prob_home_win: float
    prob_draw: float
    prob_away_win: float
    top_scorelines: list[Scoreline]
    most_likely_score: str


def score_probability_matrix(
    lambda_home: float,
    lambda_away: float,
    max_goals: int = 6,
) -> np.ndarray:
    """Build (max_goals+1) x (max_goals+1) matrix of P(home=i, away=j)."""
    home_probs = poisson.pmf(np.arange(max_goals + 1), lambda_home)
    away_probs = poisson.pmf(np.arange(max_goals + 1), lambda_away)
    return np.outer(home_probs, away_probs)


def outcome_probabilities(matrix: np.ndarray) -> tuple[float, float, float]:
    """Sum matrix cells into normalized (P_home, P_draw, P_away)."""
    prob_draw = float(np.trace(matrix))
    prob_home = float(np.tril(matrix, k=-1).sum())
    prob_away = float(np.triu(matrix, k=1).sum())
    total = prob_home + prob_draw + prob_away
    if total > 0:
        return prob_home / total, prob_draw / total, prob_away / total
    return 1 / 3, 1 / 3, 1 / 3


def top_scorelines_from_matrix(
    matrix: np.ndarray,
    top_n: int = 5,
) -> list[Scoreline]:
    """Return the ``top_n`` highest-probability scorelines from the matrix."""
    flat_indices = np.argsort(matrix.ravel())[::-1][:top_n]
    results: list[Scoreline] = []
    cols = matrix.shape[1]
    for idx in flat_indices:
        home = idx // cols
        away = idx % cols
        results.append(Scoreline(home=home, away=away, probability=float(matrix[home, away])))
    return results


def predict_match(
    home_team: str,
    away_team: str,
    lambda_home: float,
    lambda_away: float,
    top_n: int = 5,
) -> MatchPrediction:
    """Combine λ values into a full ``MatchPrediction``."""
    matrix = score_probability_matrix(lambda_home, lambda_away)
    p_home, p_draw, p_away = outcome_probabilities(matrix)
    top = top_scorelines_from_matrix(matrix, top_n)
    best = top[0]
    return MatchPrediction(
        home_team=home_team,
        away_team=away_team,
        lambda_home=lambda_home,
        lambda_away=lambda_away,
        prob_home_win=p_home,
        prob_draw=p_draw,
        prob_away_win=p_away,
        top_scorelines=top,
        most_likely_score=f"{best.home}-{best.away}",
    )
