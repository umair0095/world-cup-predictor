"""FastAPI application: REST endpoints and static match-list UI.

Routes delegate prediction work to ``wc_predictor.inference`` so the API stays
thin. Static assets in ``api/static/`` implement the browser UI.
"""

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from wc_predictor import __version__
from wc_predictor.api.schemas import (
    HealthResponse,
    MatchFixture,
    PredictionResponse,
    PredictRequest,
)
from wc_predictor.inference import (
    get_fixture_by_id,
    load_wc2026_fixtures,
    predict_all_fixtures,
    predict_fixture,
    prediction_to_dict,
)

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(
    title="World Cup 2026 Predictor",
    description=(
        "Statistical predictions for FIFA World Cup 2026 matches: "
        "expected goals, win/draw/loss probabilities, and scorelines."
    ),
    version=__version__,
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def match_list_ui():
    """Serve the browser UI: scrollable match list with prediction modal."""
    index = STATIC_DIR / "index.html"
    if not index.exists():
        raise HTTPException(status_code=404, detail="UI not found")
    return FileResponse(index)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Liveness check for deployments and monitoring."""
    return HealthResponse(status="ok", version=__version__)


@app.get("/matches", response_model=list[MatchFixture])
def list_matches() -> list[MatchFixture]:
    """Return all fixtures from ``fixtures/wc2026_matches.json``."""
    return [MatchFixture(**m) for m in load_wc2026_fixtures()]


@app.get("/predictions/batch")
def predictions_batch():
    """Return predictions for every World Cup 2026 fixture in one JSON array."""
    try:
        return predict_all_fixtures()
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail="Models not trained. Run: wc-predictor train",
        ) from exc


@app.get("/predict/{match_id}", response_model=PredictionResponse)
def predict_by_match_id(match_id: str) -> PredictionResponse:
    """Predict a scheduled World Cup 2026 match by fixture ID."""
    fixture = get_fixture_by_id(match_id)
    if fixture is None:
        raise HTTPException(status_code=404, detail=f"Match {match_id} not found")

    pred = predict_fixture(
        fixture["home"],
        fixture["away"],
        neutral=fixture.get("neutral", True),
    )
    data = prediction_to_dict(pred, match_id=match_id)
    return PredictionResponse(**data)


@app.post("/predict", response_model=PredictionResponse)
def predict_adhoc(body: PredictRequest) -> PredictionResponse:
    """Predict an arbitrary home vs away pairing (not limited to the fixture file)."""
    pred = predict_fixture(body.home, body.away, neutral=body.neutral)
    data = prediction_to_dict(pred)
    return PredictionResponse(**data)
