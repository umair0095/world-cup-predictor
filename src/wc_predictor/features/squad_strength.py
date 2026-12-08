"""Squad strength from announced World Cup 2026 rosters and player ratings."""

from __future__ import annotations

import json
import math

from wc_predictor.config import settings
from wc_predictor.data.fifa_rankings import get_fifa_points, load_current_fifa_rankings


def load_squads() -> dict:
    with settings.squads_path.open() as f:
        return json.load(f)


def _top11_average(ratings: list[float]) -> float:
    """Mean of the best 11 player ratings (typical starting XI quality)."""
    if not ratings:
        return 70.0
    top = sorted(ratings, reverse=True)[:11]
    return sum(top) / len(top)


def squad_strength_from_fifa(team: str, current: dict | None = None) -> float:
    """Estimate squad quality from FIFA points when no roster is published."""
    points = get_fifa_points(team, current)
    # Map ~1300–1880 FIFA points → ~55–88 squad rating
    return max(55.0, min(88.0, 55.0 + (points - 1300.0) / 18.0))


def get_squad_strength(team: str, squads: dict | None = None, current: dict | None = None) -> float:
    """Return top-11 squad rating for ``team`` (announced roster or FIFA estimate)."""
    squads = squads or load_squads()
    current = current or load_current_fifa_rankings()
    teams = squads.get("teams", {})
    if team in teams and teams[team].get("players"):
        ratings = [p["rating"] for p in teams[team]["players"]]
        return _top11_average(ratings)
    return squad_strength_from_fifa(team, current)


def get_squad_strength_diff(home: str, away: str) -> tuple[float, float, float]:
    """Return (home_strength, away_strength, home_minus_away)."""
    squads = load_squads()
    current = load_current_fifa_rankings()
    home_s = get_squad_strength(home, squads, current)
    away_s = get_squad_strength(away, squads, current)
    return home_s, away_s, home_s - away_s
