"""Build point-in-time training features from match history.

Each row uses only information available before kickoff. Includes Elo, form,
head-to-head, FIFA ranking points, goal averages, and (for inference) squad strength.
"""

from __future__ import annotations

from collections import defaultdict, deque
from pathlib import Path

import pandas as pd

from wc_predictor.config import settings
from wc_predictor.data.fifa_rankings import (
    attach_fifa_points_to_matches,
    get_fifa_points,
    load_current_fifa_rankings,
    load_fifa_history,
)
from wc_predictor.data.preprocess import is_host_team
from wc_predictor.features.elo import EloState, compute_elo_history
from wc_predictor.features.squad_strength import get_squad_strength, squad_strength_from_fifa

FORM_WINDOW = 5
H2H_WINDOW = 5

FEATURE_COLUMNS = [
    "elo_home",
    "elo_away",
    "elo_diff",
    "form_home_5",
    "form_away_5",
    "h2h_goal_diff",
    "is_neutral",
    "is_world_cup",
    "days_since_last_match_home",
    "days_since_last_match_away",
    "is_host_home",
    "is_host_away",
    "fifa_points_home",
    "fifa_points_away",
    "fifa_points_diff",
    "squad_strength_home",
    "squad_strength_away",
    "squad_strength_diff",
    "gf_avg_home_5",
    "ga_avg_home_5",
    "gf_avg_away_5",
    "ga_avg_away_5",
]


def _match_points(home_goals: int, away_goals: int, for_home: bool) -> float:
    if home_goals == away_goals:
        return 1.0
    home_win = home_goals > away_goals
    return 3.0 if home_win == for_home else 0.0


def build_features(matches: pd.DataFrame) -> pd.DataFrame:
    """Build feature matrix with no future leakage."""
    matches = matches.sort_values("date").reset_index(drop=True)
    elo_df = compute_elo_history(matches)

    try:
        fifa_history = load_fifa_history()
        fifa_by_match = attach_fifa_points_to_matches(matches, fifa_history)
    except Exception:
        fifa_by_match = matches.copy()
        fifa_by_match["fifa_points_home"] = 1500.0
        fifa_by_match["fifa_points_away"] = 1500.0
        fifa_by_match["fifa_points_diff"] = 0.0

    form_history: dict[str, deque] = defaultdict(lambda: deque(maxlen=FORM_WINDOW))
    gf_history: dict[str, deque] = defaultdict(lambda: deque(maxlen=FORM_WINDOW))
    ga_history: dict[str, deque] = defaultdict(lambda: deque(maxlen=FORM_WINDOW))
    last_match_date: dict[str, pd.Timestamp] = {}
    h2h_history: dict[tuple[str, str], deque] = defaultdict(lambda: deque(maxlen=H2H_WINDOW))

    rows: list[dict] = []

    for i, row in enumerate(matches.itertuples(index=False)):
        home, away = row.home_team, row.away_team
        neutral = bool(row.is_neutral)

        form_home = (
            sum(form_history[home]) / len(form_history[home]) if form_history[home] else 1.0
        )
        form_away = (
            sum(form_history[away]) / len(form_history[away]) if form_history[away] else 1.0
        )

        gf_home = sum(gf_history[home]) / len(gf_history[home]) if gf_history[home] else 1.2
        ga_home = sum(ga_history[home]) / len(ga_history[home]) if ga_history[home] else 1.2
        gf_away = sum(gf_history[away]) / len(gf_history[away]) if gf_history[away] else 1.2
        ga_away = sum(ga_history[away]) / len(ga_history[away]) if ga_history[away] else 1.2

        h2h_key = (home, away)
        h2h_goal_diff = sum(h2h_history[h2h_key]) if h2h_history[h2h_key] else 0.0

        days_home = (
            (row.date - last_match_date[home]).days if home in last_match_date else 30
        )
        days_away = (
            (row.date - last_match_date[away]).days if away in last_match_date else 30
        )

        elo_row = elo_df.iloc[i]
        fifa_row = fifa_by_match.iloc[i]
        fp_home = float(fifa_row["fifa_points_home"])
        fp_away = float(fifa_row["fifa_points_away"])

        rows.append(
            {
                "date": row.date,
                "home_team": home,
                "away_team": away,
                "home_goals": row.home_goals,
                "away_goals": row.away_goals,
                "elo_home": elo_row["elo_home"],
                "elo_away": elo_row["elo_away"],
                "elo_diff": elo_row["elo_diff"],
                "form_home_5": form_home,
                "form_away_5": form_away,
                "h2h_goal_diff": h2h_goal_diff,
                "is_neutral": int(neutral),
                "is_world_cup": int(row.is_world_cup),
                "days_since_last_match_home": days_home,
                "days_since_last_match_away": days_away,
                "is_host_home": is_host_team(home),
                "is_host_away": is_host_team(away),
                "fifa_points_home": fp_home,
                "fifa_points_away": fp_away,
                "fifa_points_diff": fp_home - fp_away,
                "squad_strength_home": squad_strength_from_fifa(home, {home: {"points": fp_home}}),
                "squad_strength_away": squad_strength_from_fifa(away, {away: {"points": fp_away}}),
                "squad_strength_diff": squad_strength_from_fifa(home, {home: {"points": fp_home}})
                - squad_strength_from_fifa(away, {away: {"points": fp_away}}),
                "gf_avg_home_5": gf_home,
                "ga_avg_home_5": ga_home,
                "gf_avg_away_5": gf_away,
                "ga_avg_away_5": ga_away,
            }
        )

        form_history[home].append(_match_points(row.home_goals, row.away_goals, True))
        form_history[away].append(_match_points(row.home_goals, row.away_goals, False))
        gf_history[home].append(row.home_goals)
        ga_history[home].append(row.away_goals)
        gf_history[away].append(row.away_goals)
        ga_history[away].append(row.away_goals)
        last_match_date[home] = row.date
        last_match_date[away] = row.date
        h2h_history[h2h_key].append(row.home_goals - row.away_goals)

    return pd.DataFrame(rows)


def build_and_save(
    matches_path: Path | None = None,
    output_path: Path | None = None,
) -> Path:
    """Build features from ``matches.parquet`` and write ``features.parquet``."""
    matches_path = matches_path or settings.matches_path
    output_path = output_path or settings.features_path
    matches = pd.read_parquet(matches_path)
    features = build_features(matches)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(output_path, index=False)
    return output_path


def build_match_features(
    home: str,
    away: str,
    matches: pd.DataFrame,
    neutral: bool = True,
    is_world_cup: bool = True,
) -> dict[str, float]:
    """Build features for a future match using full history + current squads/FIFA."""
    state = EloState()
    form_history: dict[str, deque] = defaultdict(lambda: deque(maxlen=FORM_WINDOW))
    gf_history: dict[str, deque] = defaultdict(lambda: deque(maxlen=FORM_WINDOW))
    ga_history: dict[str, deque] = defaultdict(lambda: deque(maxlen=FORM_WINDOW))
    last_match_date: dict[str, pd.Timestamp] = {}
    h2h_history: dict[tuple[str, str], deque] = defaultdict(lambda: deque(maxlen=H2H_WINDOW))

    for row in matches.sort_values("date").itertuples(index=False):
        h, a = row.home_team, row.away_team
        is_neutral = bool(row.is_neutral)
        state.update(h, a, row.home_goals, row.away_goals, is_neutral)
        form_history[h].append(_match_points(row.home_goals, row.away_goals, True))
        form_history[a].append(_match_points(row.home_goals, row.away_goals, False))
        gf_history[h].append(row.home_goals)
        ga_history[h].append(row.away_goals)
        gf_history[a].append(row.away_goals)
        ga_history[a].append(row.away_goals)
        last_match_date[h] = row.date
        last_match_date[a] = row.date
        h2h_history[(h, a)].append(row.home_goals - row.away_goals)

    form_home = (
        sum(form_history[home]) / len(form_history[home]) if form_history[home] else 1.0
    )
    form_away = (
        sum(form_history[away]) / len(form_history[away]) if form_history[away] else 1.0
    )
    gf_home = sum(gf_history[home]) / len(gf_history[home]) if gf_history[home] else 1.2
    ga_home = sum(ga_history[home]) / len(ga_history[home]) if ga_history[home] else 1.2
    gf_away = sum(gf_history[away]) / len(gf_history[away]) if gf_history[away] else 1.2
    ga_away = sum(ga_history[away]) / len(ga_history[away]) if ga_history[away] else 1.2

    h2h_key = (home, away)
    h2h_goal_diff = sum(h2h_history[h2h_key]) if h2h_history[h2h_key] else 0.0
    home_elo, away_elo, elo_diff = state.snapshot(home, away, neutral)

    last_date = matches["date"].max() if len(matches) else pd.Timestamp.now()
    days_home = (last_date - last_match_date[home]).days if home in last_match_date else 30
    days_away = (last_date - last_match_date[away]).days if away in last_match_date else 30

    current_fifa = load_current_fifa_rankings()
    fp_home = get_fifa_points(home, current_fifa)
    fp_away = get_fifa_points(away, current_fifa)
    sq_home = get_squad_strength(home)
    sq_away = get_squad_strength(away)

    return {
        "elo_home": home_elo,
        "elo_away": away_elo,
        "elo_diff": elo_diff,
        "form_home_5": form_home,
        "form_away_5": form_away,
        "h2h_goal_diff": h2h_goal_diff,
        "is_neutral": int(neutral),
        "is_world_cup": int(is_world_cup),
        "days_since_last_match_home": days_home,
        "days_since_last_match_away": days_away,
        "is_host_home": is_host_team(home),
        "is_host_away": is_host_team(away),
        "fifa_points_home": fp_home,
        "fifa_points_away": fp_away,
        "fifa_points_diff": fp_home - fp_away,
        "squad_strength_home": sq_home,
        "squad_strength_away": sq_away,
        "squad_strength_diff": sq_home - sq_away,
        "gf_avg_home_5": gf_home,
        "ga_avg_home_5": ga_home,
        "gf_avg_away_5": gf_away,
        "ga_avg_away_5": ga_away,
    }
