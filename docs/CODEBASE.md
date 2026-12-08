# Codebase guide

This document explains how the World Cup 2026 Match Predictor is structured and how data flows through the system.

## Overview

The project predicts international football match outcomes using **historical match data**, **FIFA rankings**, **squad strength estimates**, and **gradient boosting** models. All logic runs locally in Python.

```
Raw CSV + FIFA history  →  Cleaned matches  →  Features  →  Models  →  API / CLI / Web UI
                                      ↑
                         Squads + current FIFA snapshot (inference)
```

## Directory layout

| Path | Purpose |
|------|---------|
| `src/wc_predictor/data/` | Download and clean match results |
| `src/wc_predictor/features/` | Elo ratings, form, head-to-head features |
| `src/wc_predictor/models/` | Training, evaluation, score-matrix math |
| `src/wc_predictor/inference.py` | Shared prediction logic for CLI and API |
| `src/wc_predictor/api/` | FastAPI routes and static web UI |
| `src/wc_predictor/cli/` | Typer command-line interface |
| `fixtures/` | World Cup 2026 schedule and team name aliases |
| `data/` | Downloaded and processed data (gitignored) |
| `models/` | Saved `.joblib` model files (gitignored) |

## Pipeline stages

### 1. Data download (`data/download.py`)

Fetches `results.csv` from the [international_results](https://github.com/martj42/international_results) repository. Each row contains date, home team, away team, scores, tournament, and venue metadata.

### 2. Preprocessing (`data/preprocess.py`)

- Normalizes team names using `fixtures/team_names.json` (e.g. `USA` → `United States`)
- Filters matches from `min_match_year` onward (default 1990)
- Drops rows with missing scores
- Adds flags: `is_neutral`, `is_world_cup`
- Writes `data/processed/matches.parquet`

**Why parquet:** Fast columnar reads for pandas during feature building and inference.

### 3. Feature engineering (`features/`)

#### Elo (`features/elo.py`)

Teams start at 1500 Elo. After each match (processed in date order):

1. **Snapshot** pre-match ratings (used as features — no future leakage)
2. **Update** ratings based on result vs expected outcome

Home advantage (+100 Elo) applies unless `is_neutral` is set.

#### Build (`features/build.py`)

For every historical match, computes features available **before kickoff**:

| Feature | Meaning |
|---------|---------|
| `elo_home`, `elo_away`, `elo_diff` | Pre-match strength |
| `form_home_5`, `form_away_5` | Average points (0/1/3) over last 5 matches |
| `h2h_goal_diff` | Sum of (home goals − away goals) in last 5 meetings |
| `is_neutral`, `is_world_cup` | Venue and tournament context |
| `days_since_last_match_*` | Rest days since previous match |
| `is_host_home`, `is_host_away` | 2026 co-host nations (USA, Mexico, Canada) |
| `fifa_points_*`, `fifa_points_diff` | FIFA ranking points as-of match date (historical CSV) |
| `squad_strength_*` | Top-11 player rating average (FIFA estimate in training; squads at inference) |
| `gf_avg_*_5`, `ga_avg_*_5` | Rolling goals scored/conceded per team |

#### FIFA rankings (`data/fifa_rankings.py`)

Historical rankings downloaded from [cnc8/fifa-world-ranking](https://github.com/cnc8/fifa-world-ranking). For each match, the latest ranking **before** kickoff is joined. Current snapshot: `fixtures/fifa_rankings_current.json` (1 April 2026).

#### Squad strength (`features/squad_strength.py`)

Announced World Cup squads in `fixtures/squads/wc2026_squads.json` with per-player ratings (0–100). Squad strength = average of the best 11 ratings. Teams without published squads use a FIFA-points estimate.

Output: `data/processed/features.parquet`

### 4. Model training (`models/train.py`)

- **Split:** Train on matches with `year <= train_cutoff_year` (default 2018)
- **Models:** StandardScaler + HistGradientBoostingRegressor (home and away goals)
- **Saved to:** `models/home_goals_model.joblib`, `models/away_goals_model.joblib`

Predicted goal rates are clipped to ≥ 0.05 before the Poisson score matrix is built.

### 5. From expected goals to probabilities (`models/predict.py`)

Given λ_home and λ_away:

1. Build a **score matrix** (0–6 goals each side) using independent Poisson distributions
2. **Win / draw / loss** = sum probabilities over matrix cells where home wins / ties / away wins
3. **Top scorelines** = highest-probability cells in the matrix

This keeps outcome and score predictions consistent (derived from the same λ values).

### 6. Evaluation (`models/evaluate.py`)

Holdout set: matches **after** `train_cutoff_year`. Reports:

- Multiclass log-loss (outcome calibration)
- MAE on home and away goals
- Top-1 and top-3 exact scoreline hit rate

Metrics saved to `models/metrics.json`.

### 7. Inference (`inference.py`)

Single entry point used by both CLI and API:

1. Load match history and trained models
2. For a fixture, call `build_match_features()` — replays full history to get current Elo, form, H2H
3. Predict λ_home, λ_away from models
4. Return `MatchPrediction` via `predict_match()`

`predict_all_fixtures()` loops over `fixtures/wc2026_matches.json`.

### 8. API (`api/main.py`)

| Endpoint | Description |
|----------|-------------|
| `GET /` | Web UI (match list + modal) |
| `GET /matches` | All fixtures from JSON |
| `GET /predict/{match_id}` | Prediction for one fixture |
| `POST /predict` | Ad-hoc home vs away |
| `GET /predictions/batch` | All 72 group predictions (optional bulk) |

Static files live in `api/static/`. The UI loads matches first, then fetches `/predict/{id}` on click.

### 9. CLI (`cli/main.py`)

Typer wraps the same pipeline commands. `wc-predictor train` auto-runs download → preprocess → features if needed.

## Configuration (`config.py`)

All settings use the `WC_` environment prefix (see `.env.example`):

- `WC_TRAIN_CUTOFF_YEAR` — temporal train/holdout split
- `WC_ELO_K`, `WC_ELO_HOME_ADVANTAGE` — Elo parameters
- `WC_DATA_DIR`, `WC_MODELS_DIR` — paths

## Temporal validation (important)

Features for match *M* only use matches that occurred **before** *M*. Elo snapshots are taken before each rating update. This avoids lookahead bias when evaluating on recent or World Cup matches.

## Extending the project

- **Update fixtures:** Edit `fixtures/wc2026_matches.json` when the official draw is published
- **New features:** Add columns in `features/build.py` and include them in `FEATURE_COLUMNS`
- **Knockout rounds:** Add matches with `stage: "round_of_32"` etc. to the fixtures file
- **Dixon–Coles:** Adjust low-score correlation in `models/predict.py` (see literature on dependency between 0–0, 1–0, 0–1)

## Running tests

```bash
pytest tests/ -v
```

Tests cover Elo updates, preprocessing, score-matrix math, and API routes (with mocked inference).
