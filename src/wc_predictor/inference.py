"""Shared inference logic for CLI and API.

This module is the single source of truth for loading models and producing
predictions. Both ``wc_predictor.cli`` and ``wc_predictor.api`` call into here
so behavior stays consistent across interfaces.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

from wc_predictor.config import settings
from wc_predictor.features.build import FEATURE_COLUMNS, build_match_features
from wc_predictor.models.predict import MatchPrediction, predict_match


def load_models():
    """Load serialized home and away goal pipelines from disk."""
    return joblib.load(settings.home_model_path), joblib.load(settings.away_model_path)


def load_matches_history() -> pd.DataFrame:
    """Load the preprocessed international match history."""
    return pd.read_parquet(settings.matches_path)


def load_wc2026_fixtures() -> list[dict]:
    """Load the list of World Cup 2026 fixtures from JSON."""
    with settings.wc2026_fixtures_path.open() as f:
        data = json.load(f)
    return data["matches"]


def get_fixture_by_id(match_id: str) -> dict | None:
    """Look up a single fixture by ``match_id``, or return None."""
    for match in load_wc2026_fixtures():
        if match["match_id"] == match_id:
            return match
    return None


def predict_from_features(
    home: str,
    away: str,
    features: dict[str, float],
    home_model=None,
    away_model=None,
) -> MatchPrediction:
    """Run models on a pre-built feature dict and return a ``MatchPrediction``."""
    if home_model is None or away_model is None:
        home_model, away_model = load_models()

    x = pd.DataFrame([features])[FEATURE_COLUMNS]
    lambda_home = max(0.05, float(home_model.predict(x)[0]))
    lambda_away = max(0.05, float(away_model.predict(x)[0]))
    return predict_match(home, away, lambda_home, lambda_away)


def predict_fixture(
    home: str,
    away: str,
    neutral: bool = True,
    is_world_cup: bool = True,
    matches: pd.DataFrame | None = None,
    home_model=None,
    away_model=None,
) -> MatchPrediction:
    """Predict one matchup by replaying history to build current features."""
    if matches is None:
        matches = load_matches_history()
    features = build_match_features(home, away, matches, neutral, is_world_cup)
    return predict_from_features(home, away, features, home_model, away_model)


def predict_all_fixtures(output_path: Path | None = None) -> list[dict]:
    """Predict every fixture in ``wc2026_matches.json``.

    Optionally write JSON to ``output_path`` (used by CLI ``predict-all``).
    """
    matches = load_matches_history()
    home_model, away_model = load_models()
    fixtures = load_wc2026_fixtures()
    results: list[dict] = []

    for fixture in fixtures:
        pred = predict_fixture(
            fixture["home"],
            fixture["away"],
            neutral=fixture.get("neutral", True),
            is_world_cup=True,
            matches=matches,
            home_model=home_model,
            away_model=away_model,
        )
        results.append(
            {
                "match_id": fixture["match_id"],
                "group": fixture.get("group"),
                "date": fixture.get("date"),
                "home": pred.home_team,
                "away": pred.away_team,
                "lambda_home": round(pred.lambda_home, 3),
                "lambda_away": round(pred.lambda_away, 3),
                "prob_home_win": round(pred.prob_home_win, 4),
                "prob_draw": round(pred.prob_draw, 4),
                "prob_away_win": round(pred.prob_away_win, 4),
                "most_likely_score": pred.most_likely_score,
                "top_scorelines": [
                    {"score": f"{s.home}-{s.away}", "probability": round(s.probability, 4)}
                    for s in pred.top_scorelines
                ],
            }
        )

    if output_path:
        output_path.write_text(json.dumps(results, indent=2))
    return results


def prediction_to_dict(pred: MatchPrediction, match_id: str | None = None) -> dict:
    """Serialize ``MatchPrediction`` for JSON API responses."""
    result = {
        "home": pred.home_team,
        "away": pred.away_team,
        "lambda_home": round(pred.lambda_home, 3),
        "lambda_away": round(pred.lambda_away, 3),
        "prob_home_win": round(pred.prob_home_win, 4),
        "prob_draw": round(pred.prob_draw, 4),
        "prob_away_win": round(pred.prob_away_win, 4),
        "most_likely_score": pred.most_likely_score,
        "top_scorelines": [
            {"score": f"{s.home}-{s.away}", "probability": round(s.probability, 4)}
            for s in pred.top_scorelines
        ],
    }
    if match_id:
        result["match_id"] = match_id
    return result
