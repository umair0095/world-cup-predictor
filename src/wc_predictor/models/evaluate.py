"""Holdout evaluation metrics for trained goal models."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, mean_absolute_error

from wc_predictor.config import settings
from wc_predictor.features.build import FEATURE_COLUMNS
from wc_predictor.models.predict import outcome_probabilities, score_probability_matrix, top_scorelines_from_matrix


def _outcome_label(home_goals: int, away_goals: int) -> int:
    """Encode result as 0=home win, 1=draw, 2=away win for log_loss."""
    if home_goals > away_goals:
        return 0
    if home_goals == away_goals:
        return 1
    return 2


def evaluate(
    features_path: Path | None = None,
    cutoff_year: int | None = None,
) -> dict:
    """Evaluate on matches strictly after ``cutoff_year``.

    Writes metrics to ``models/metrics.json`` and returns the same dict.
    """
    features_path = features_path or settings.features_path
    cutoff_year = cutoff_year or settings.train_cutoff_year

    df = pd.read_parquet(features_path)
    holdout = df[df["date"].dt.year > cutoff_year].copy()

    home_model = joblib.load(settings.home_model_path)
    away_model = joblib.load(settings.away_model_path)

    x = holdout[FEATURE_COLUMNS]
    lambda_home = home_model.predict(x)
    lambda_away = away_model.predict(x)

    y_true_outcome = holdout.apply(
        lambda r: _outcome_label(r["home_goals"], r["away_goals"]), axis=1
    ).values
    y_prob = []
    top1_hits = 0
    top3_hits = 0

    for i in range(len(holdout)):
        matrix = score_probability_matrix(
            max(0.05, float(lambda_home[i])),
            max(0.05, float(lambda_away[i])),
        )
        p_home, p_draw, p_away = outcome_probabilities(matrix)
        y_prob.append([p_home, p_draw, p_away])

        actual_home = int(holdout.iloc[i]["home_goals"])
        actual_away = int(holdout.iloc[i]["away_goals"])
        top = top_scorelines_from_matrix(matrix, 3)
        if top[0].home == actual_home and top[0].away == actual_away:
            top1_hits += 1
        if any(s.home == actual_home and s.away == actual_away for s in top):
            top3_hits += 1

    y_prob_arr = np.array(y_prob)
    metrics = {
        "holdout_samples": len(holdout),
        "cutoff_year": cutoff_year,
        "outcome_log_loss": float(log_loss(y_true_outcome, y_prob_arr)),
        "home_goals_mae": float(mean_absolute_error(holdout["home_goals"], lambda_home)),
        "away_goals_mae": float(mean_absolute_error(holdout["away_goals"], lambda_away)),
        "top1_scoreline_hit_rate": top1_hits / len(holdout) if len(holdout) else 0.0,
        "top3_scoreline_hit_rate": top3_hits / len(holdout) if len(holdout) else 0.0,
    }

    settings.models_dir.mkdir(parents=True, exist_ok=True)
    settings.metrics_path.write_text(json.dumps(metrics, indent=2))
    return metrics
