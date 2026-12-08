"""Train goal prediction models (gradient boosting with Poisson-style targets)."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from wc_predictor.config import settings
from wc_predictor.features.build import FEATURE_COLUMNS


def _make_pipeline() -> Pipeline:
    """Scale features then fit gradient boosting on goal counts."""
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "model",
                HistGradientBoostingRegressor(
                    max_depth=6,
                    learning_rate=0.08,
                    max_iter=200,
                    min_samples_leaf=20,
                    random_state=42,
                ),
            ),
        ]
    )


def train_models(
    features_path: Path | None = None,
    cutoff_year: int | None = None,
) -> tuple[Pipeline, Pipeline]:
    """Fit home and away goal models on matches up to ``cutoff_year``."""
    features_path = features_path or settings.features_path
    cutoff_year = cutoff_year or settings.train_cutoff_year

    df = pd.read_parquet(features_path)
    train = df[df["date"].dt.year <= cutoff_year].copy()

    x = train[FEATURE_COLUMNS]
    home_model = _make_pipeline()
    away_model = _make_pipeline()
    home_model.fit(x, train["home_goals"])
    away_model.fit(x, train["away_goals"])

    settings.models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(home_model, settings.home_model_path)
    joblib.dump(away_model, settings.away_model_path)

    metadata = {
        "cutoff_year": cutoff_year,
        "train_samples": len(train),
        "feature_columns": FEATURE_COLUMNS,
        "model_type": "HistGradientBoostingRegressor",
    }
    meta_path = settings.models_dir / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2))

    return home_model, away_model
