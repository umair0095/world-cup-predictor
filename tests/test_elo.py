"""Tests for Elo rating system."""

import pandas as pd

from wc_predictor.features.elo import EloState, compute_elo_history


def test_elo_favorite_wins_increases_rating():
    state = EloState(initial=1500, k=20, home_advantage=0)
    state.update("Strong", "Weak", 3, 0, neutral=True)
    assert state.get("Strong") > 1500
    assert state.get("Weak") < 1500


def test_elo_draw_moves_ratings_toward_each_other():
    state = EloState(initial=1500, k=20, home_advantage=0)
    state.update("A", "B", 1, 1, neutral=True)
    assert state.get("A") == state.get("B")


def test_compute_elo_history_no_leakage():
    matches = pd.DataFrame(
        [
            {"date": pd.Timestamp("2020-01-01"), "home_team": "A", "away_team": "B",
             "home_goals": 2, "away_goals": 0, "is_neutral": 1},
            {"date": pd.Timestamp("2020-02-01"), "home_team": "B", "away_team": "C",
             "home_goals": 1, "away_goals": 1, "is_neutral": 1},
        ]
    )
    history = compute_elo_history(matches)
    assert len(history) == 2
    assert history.iloc[0]["elo_home"] == 1500
    assert history.iloc[0]["elo_away"] == 1500
    assert history.iloc[1]["elo_home"] != 1500
