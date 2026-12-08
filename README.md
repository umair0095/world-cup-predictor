# World Cup 2026 Match Predictor

Statistical match predictions for FIFA World Cup 2026: expected goals, win/draw/loss probabilities, and likely scorelines. Built with Python, scikit-learn, and FastAPI.

> **Disclaimer:** Predictions are probabilistic estimates based on historical international match data. They are not betting advice and do not guarantee outcomes.

## What it does

1. Downloads decades of international match results
2. Engineers team-strength features (Elo, form, head-to-head)
3. Trains Poisson regression models for home and away goals
4. Derives outcome probabilities and scorelines from predicted goal rates
5. Serves results via CLI, REST API, and a simple web UI

For a full walkthrough of the code, see **[docs/CODEBASE.md](docs/CODEBASE.md)**.

## Tech stack

| Component | Technology |
|-----------|------------|
| Language | Python 3.9+ |
| Data | pandas, pyarrow |
| Models | scikit-learn (Poisson regression) |
| API | FastAPI, Pydantic |
| CLI | Typer |
| Tests | pytest, ruff |
| CI | GitHub Actions |

## Architecture

```mermaid
flowchart LR
  subgraph ingest [Data]
    Raw[Raw CSV downloads]
    Clean[Cleaned matches table]
  end
  subgraph features [Features]
    Elo[Elo ratings]
    Form[Rolling form]
    Feat[Match feature matrix]
  end
  subgraph train [Training]
    Goals[Poisson goal models]
    Eval[Holdout evaluation]
    Artifact[Saved model + metadata]
  end
  subgraph serve [Serving]
    API[FastAPI]
    CLI[Typer CLI]
  end
  Raw --> Clean --> Elo --> Feat
  Form --> Feat
  Feat --> Goals --> Eval --> Artifact
  Artifact --> API
  Artifact --> CLI
```

## Quick start

```bash
pip install -e ".[dev]"

wc-predictor data download
wc-predictor train
wc-predictor evaluate

wc-predictor serve
# Open http://localhost:8000
```

## Web UI

After `wc-predictor serve`, open **http://localhost:8000**:

- Scrollable list of all group-stage matches (centered)
- Click a match to load and view predicted stats
- API documentation at http://localhost:8000/docs

The browser may show “Not secure” because the dev server uses HTTP on localhost. That is normal for local development.

## CLI commands

| Command | Description |
|---------|-------------|
| `wc-predictor data download` | Fetch international match results |
| `wc-predictor data preprocess` | Clean raw data → parquet |
| `wc-predictor features build` | Build training feature matrix |
| `wc-predictor train` | Train Poisson goal models |
| `wc-predictor evaluate` | Run holdout evaluation |
| `wc-predictor predict --match-id wc2026-001` | Predict one fixture |
| `wc-predictor predict-all --output predictions.json` | Batch predict all fixtures |
| `wc-predictor serve` | Start FastAPI server |

## API examples

```bash
curl http://localhost:8000/health
curl http://localhost:8000/matches
curl http://localhost:8000/predict/wc2026-001

curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"home": "Brazil", "away": "Argentina", "neutral": true}'
```

## Model evaluation (holdout: matches after 2018)

| Metric | Value |
|--------|-------|
| Holdout samples | 7,032 |
| Outcome log-loss | 0.88 |
| Home goals MAE | 1.06 |
| Away goals MAE | 0.86 |
| Top-1 scoreline hit rate | 13.4% |
| Top-3 scoreline hit rate | 36.0% |

Re-run `wc-predictor evaluate` after retraining to refresh these numbers in `models/metrics.json`.

## Example prediction

**United States vs Ecuador** (`wc2026-001`):

- Expected goals: **1.28 – 1.12**
- Win / Draw / Loss: **39.9% / 27.6% / 32.5%**
- Most likely score: **1-1**

## Data sources

- [International football results](https://github.com/martj42/international_results) — historical match CSV
- `fixtures/wc2026_matches.json` — World Cup 2026 schedule (official 48-team draw)
- `fixtures/fifa_rankings_current.json` — FIFA points as of 1 April 2026
- `fixtures/squads/wc2026_squads.json` — Announced squads and player ratings

## Project structure

```
src/wc_predictor/
  config.py          # Paths and settings (WC_* env vars)
  data/              # Download and preprocess
  features/          # Elo and feature matrix
  models/            # Train, evaluate, Poisson score matrix
  inference.py       # Shared prediction logic
  api/               # FastAPI + static web UI
  cli/               # Typer commands
fixtures/            # Schedule and team name map
docs/CODEBASE.md     # Detailed code documentation
tests/               # Unit and API tests
```

## Model approach (summary)

1. Point-in-time features from match history (no future leakage)
2. **FIFA ranking points** (historical for training, April 2026 snapshot for WC predictions)
3. **Squad strength** from announced 2026 rosters (England, Germany, South Korea, Scotland, etc.) or FIFA-based estimates
4. **Gradient boosting** models for home and away expected goals
5. Score probability matrix from λ_home and λ_away → win/draw/loss and top scorelines

See [docs/CODEBASE.md](docs/CODEBASE.md) for implementation details.

## Improving predictions

```bash
# Refresh match data + FIFA history, rebuild features, retrain
wc-predictor data download
wc-predictor features build
wc-predictor train
wc-predictor evaluate
```

Update squad rosters in `fixtures/squads/wc2026_squads.json` as teams announce final squads (deadline 2 June 2026). Update `fixtures/fifa_rankings_current.json` after the next FIFA ranking release (9 June 2026).

## Limitations

- No player-level data (injuries, lineups)
- Some 2026 teams may have sparse history (default Elo used)
- Fixture file must be updated when FIFA finalizes the draw
- Independent Poisson assumption (low-score correlation not modeled yet)

## Development

```bash
make dev      # install with dev dependencies
make test     # run pytest
make lint     # ruff check
```

## License

MIT
