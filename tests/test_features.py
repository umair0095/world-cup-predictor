"""Tests for data preprocessing and feature building."""

from pathlib import Path

import pandas as pd

from wc_predictor.data.preprocess import preprocess
from wc_predictor.features.build import build_features


def test_preprocess_sample_csv(tmp_path: Path):
    raw = Path("tests/fixtures/sample_results.csv")
    out = tmp_path / "matches.parquet"
    result = preprocess(raw_path=raw, output_path=out)
    df = pd.read_parquet(result)
    assert len(df) == 6
    assert "home_goals" in df.columns
    assert df["is_world_cup"].sum() == 1


def test_build_features_from_sample(tmp_path: Path):
    raw = Path("tests/fixtures/sample_results.csv")
    matches_path = tmp_path / "matches.parquet"
    preprocess(raw_path=raw, output_path=matches_path)
    matches = pd.read_parquet(matches_path)
    features = build_features(matches)
    assert len(features) == len(matches)
    assert "elo_diff" in features.columns
    assert "form_home_5" in features.columns
