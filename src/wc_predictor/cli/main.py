"""Typer CLI entrypoint.

Commands mirror the pipeline stages: download → preprocess → features → train.
Prediction commands call ``wc_predictor.inference`` (same logic as the API).
"""

from pathlib import Path

import typer
import uvicorn

from wc_predictor.config import settings
from wc_predictor.data.download import download_results
from wc_predictor.data.fifa_rankings import download_fifa_history
from wc_predictor.data.preprocess import preprocess
from wc_predictor.features.build import build_and_save
from wc_predictor.inference import (
    get_fixture_by_id,
    predict_all_fixtures,
    predict_fixture,
    prediction_to_dict,
)
from wc_predictor.models.evaluate import evaluate
from wc_predictor.models.train import train_models

app = typer.Typer(
    name="wc-predictor",
    help="World Cup 2026 match outcome predictor",
    no_args_is_help=True,
)

data_app = typer.Typer(help="Data download and preprocessing")
features_app = typer.Typer(help="Feature engineering")
app.add_typer(data_app, name="data")
app.add_typer(features_app, name="features")


@data_app.command("download")
def data_download(force: bool = typer.Option(False, help="Re-download even if file exists")):
    """Download international match results and FIFA ranking history."""
    path = download_results(force=force)
    typer.echo(f"Downloaded results to {path}")
    fifa_path = download_fifa_history(force=force)
    typer.echo(f"Downloaded FIFA rankings to {fifa_path}")


@data_app.command("preprocess")
def data_preprocess():
    """Clean raw data and save to parquet."""
    path = preprocess()
    typer.echo(f"Processed matches saved to {path}")


@features_app.command("build")
def features_build():
    """Build training feature matrix."""
    path = build_and_save()
    typer.echo(f"Features saved to {path}")


@app.command()
def train():
    """Train Poisson goal models."""
    if not settings.features_path.exists():
        typer.echo("Features not found. Running full pipeline...")
        download_results()
        preprocess()
        build_and_save()
    home_model, away_model = train_models()
    typer.echo(f"Models saved to {settings.models_dir}")
    typer.echo(f"  Home model: {settings.home_model_path}")
    typer.echo(f"  Away model: {settings.away_model_path}")


@app.command(name="evaluate")
def evaluate_cmd():
    """Evaluate models on holdout data."""
    metrics = evaluate()
    typer.echo("Holdout metrics:")
    for key, value in metrics.items():
        if isinstance(value, float):
            typer.echo(f"  {key}: {value:.4f}")
        else:
            typer.echo(f"  {key}: {value}")


@app.command()
def predict(
    match_id: str = typer.Option(..., help="World Cup 2026 match ID, e.g. wc2026-001"),
):
    """Predict a single World Cup 2026 fixture."""
    fixture = get_fixture_by_id(match_id)
    if fixture is None:
        typer.echo(f"Match {match_id} not found", err=True)
        raise typer.Exit(1)

    pred = predict_fixture(fixture["home"], fixture["away"], neutral=fixture.get("neutral", True))
    data = prediction_to_dict(pred, match_id=match_id)
    typer.echo(f"{data['home']} vs {data['away']}")
    typer.echo(f"  Expected goals: {data['lambda_home']:.2f} - {data['lambda_away']:.2f}")
    typer.echo(
        f"  W/D/L: {data['prob_home_win']:.1%} / "
        f"{data['prob_draw']:.1%} / {data['prob_away_win']:.1%}"
    )
    typer.echo(f"  Most likely score: {data['most_likely_score']}")


@app.command("predict-all")
def predict_all(
    output: Path = typer.Option(Path("predictions.json"), help="Output JSON path"),
):
    """Predict all World Cup 2026 group-stage matches."""
    results = predict_all_fixtures(output)
    typer.echo(f"Predicted {len(results)} matches → {output}")


@app.command()
def serve(
    host: str = typer.Option(None, help="API host"),
    port: int = typer.Option(None, help="API port"),
):
    """Start the FastAPI server."""
    uvicorn.run(
        "wc_predictor.api.main:app",
        host=host or settings.api_host,
        port=port or settings.api_port,
        reload=False,
    )


def main():
    app()


if __name__ == "__main__":
    main()
