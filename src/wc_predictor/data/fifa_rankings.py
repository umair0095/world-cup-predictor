"""FIFA world ranking data: historical download and point-in-time lookups."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pandas as pd

from wc_predictor.config import settings

FIFA_HISTORY_URL = (
    "https://raw.githubusercontent.com/cnc8/fifa-world-ranking/master/fifa_ranking-2020-12-10.csv"
)

# Map FIFA country names to our canonical team names
FIFA_NAME_MAP = {
    "Korea Republic": "South Korea",
    "USA": "United States",
    "United States": "United States",
    "Czechia": "Czech Republic",
    "Côte d'Ivoire": "Ivory Coast",
    "Cote d'Ivoire": "Ivory Coast",
    "IR Iran": "Iran",
    "Türkiye": "Turkey",
    "Turkiye": "Turkey",
    "Republic of Ireland": "Ireland",
    "Congo DR": "DR Congo",
    "Curaçao": "Curacao",
    "Bosnia-Herzegovina": "Bosnia and Herzegovina",
    "Swaziland": "Eswatini",
}


def normalize_fifa_country(name: str) -> str:
    name = name.strip()
    return FIFA_NAME_MAP.get(name, name)


def download_fifa_history(force: bool = False) -> Path:
    """Download historical FIFA rankings CSV to ``data/raw/``."""
    dest = settings.raw_data_dir / "fifa_rankings.csv"
    if dest.exists() and not force:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=120.0, follow_redirects=True) as client:
        response = client.get(FIFA_HISTORY_URL)
        response.raise_for_status()
        dest.write_bytes(response.content)
    return dest


def load_fifa_history() -> pd.DataFrame:
    """Load historical rankings with columns: team, rank_date, fifa_points."""
    path = settings.raw_data_dir / "fifa_rankings.csv"
    if not path.exists():
        download_fifa_history()
    df = pd.read_csv(path)
    df["rank_date"] = pd.to_datetime(df["rank_date"])
    df["team"] = df["country_full"].map(normalize_fifa_country)
    df = df.rename(columns={"total_points": "fifa_points", "rank": "fifa_rank"})
    return df[["team", "rank_date", "fifa_points", "fifa_rank"]].sort_values("rank_date")


def load_current_fifa_rankings() -> dict[str, dict]:
    """Load April 2026 snapshot from ``fixtures/fifa_rankings_current.json``."""
    with settings.fifa_current_path.open() as f:
        data = json.load(f)
    return data["teams"]


def get_fifa_points(team: str, current: dict[str, dict] | None = None) -> float:
    """FIFA points for a team; falls back to global median if unknown."""
    current = current or load_current_fifa_rankings()
    if team in current:
        return float(current[team]["points"])
    return 1450.0


def attach_fifa_points_to_matches(matches: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """Add ``fifa_points_home`` and ``fifa_points_away`` using as-of merge (no leakage)."""
    matches = matches.sort_values("date").reset_index(drop=True)
    history = history.sort_values("rank_date")

    home_pts: list[float] = []
    away_pts: list[float] = []

    for row in matches.itertuples(index=False):
        date = row.date
        h_hist = history[(history["team"] == row.home_team) & (history["rank_date"] <= date)]
        a_hist = history[(history["team"] == row.away_team) & (history["rank_date"] <= date)]
        home_pts.append(float(h_hist.iloc[-1]["fifa_points"]) if len(h_hist) else 1500.0)
        away_pts.append(float(a_hist.iloc[-1]["fifa_points"]) if len(a_hist) else 1500.0)

    out = matches.copy()
    out["fifa_points_home"] = home_pts
    out["fifa_points_away"] = away_pts
    out["fifa_points_diff"] = out["fifa_points_home"] - out["fifa_points_away"]
    return out
