"""Clean and normalize raw match data into a parquet file.

Transforms the martj42/international_results CSV schema into columns used
by feature engineering: normalized team names, goal counts, and venue flags.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from wc_predictor.config import settings

# Co-host nations for 2026 — used as a host-advantage feature at inference time
HOST_NATIONS_2026 = {"United States", "Mexico", "Canada"}


def load_team_name_map() -> dict[str, str]:
    """Load alias → canonical name mapping from ``fixtures/team_names.json``."""
    if not settings.team_map_path.exists():
        return {}
    with settings.team_map_path.open() as f:
        return json.load(f)


def normalize_team_name(name: str, mapping: dict[str, str]) -> str:
    """Return canonical team name, or the stripped input if no alias exists."""
    name = name.strip()
    return mapping.get(name, name)


def _is_neutral_venue(row: pd.Series) -> bool:
    """World Cup matches are played at neutral venues in this dataset."""
    tournament = str(row.get("tournament", "")).lower()
    return "world cup" in tournament


def preprocess(raw_path: Path | None = None, output_path: Path | None = None) -> Path:
    """Read raw CSV, clean, and write ``matches.parquet``.

    Steps: normalize names, filter by year, drop incomplete scores, add flags.
    """
    raw = raw_path or (settings.raw_data_dir / "results.csv")
    mapping = load_team_name_map()

    df = pd.read_csv(raw)
    df["home_team"] = df["home_team"].map(lambda x: normalize_team_name(x, mapping))
    df["away_team"] = df["away_team"].map(lambda x: normalize_team_name(x, mapping))
    df["date"] = pd.to_datetime(df["date"])
    df = df[df["date"].dt.year >= settings.min_match_year].copy()
    df = df.rename(columns={"home_score": "home_goals", "away_score": "away_goals"})
    df = df.dropna(subset=["home_goals", "away_goals"]).copy()
    df["home_goals"] = df["home_goals"].astype(int)
    df["away_goals"] = df["away_goals"].astype(int)
    df["is_neutral"] = df.apply(_is_neutral_venue, axis=1).astype(int)
    df["is_world_cup"] = (
        df["tournament"].str.contains("World Cup", case=False, na=False).astype(int)
    )
    df = df.sort_values("date").reset_index(drop=True)

    out = output_path or settings.matches_path
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    return out


def is_host_team(team: str) -> int:
    """Return 1 if ``team`` is a 2026 World Cup co-host nation."""
    return int(team in HOST_NATIONS_2026)
