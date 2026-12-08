"""Tests for FastAPI endpoints."""

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from wc_predictor.api.main import app
from wc_predictor.models.predict import MatchPrediction, Scoreline


@pytest.fixture
def client():
    return TestClient(app)


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "version" in data


def test_list_matches(client):
    response = client.get("/matches")
    assert response.status_code == 200
    matches = response.json()
    assert len(matches) == 72
    assert matches[0]["match_id"] == "wc2026-001"


@patch("wc_predictor.api.main.predict_fixture")
def test_predict_by_match_id(mock_predict, client):
    mock_predict.return_value = MatchPrediction(
        home_team="Brazil",
        away_team="Argentina",
        lambda_home=1.8,
        lambda_away=1.4,
        prob_home_win=0.45,
        prob_draw=0.25,
        prob_away_win=0.30,
        top_scorelines=[Scoreline(1, 1, 0.12)],
        most_likely_score="1-1",
    )
    response = client.get("/predict/wc2026-001")
    assert response.status_code == 200
    data = response.json()
    assert data["home"] == "Brazil"
    assert data["most_likely_score"] == "1-1"


def test_predict_not_found(client):
    response = client.get("/predict/wc2026-999")
    assert response.status_code == 404


@patch("wc_predictor.api.main.predict_fixture")
def test_predict_adhoc(mock_predict, client):
    mock_predict.return_value = MatchPrediction(
        home_team="United States",
        away_team="Mexico",
        lambda_home=1.5,
        lambda_away=1.3,
        prob_home_win=0.40,
        prob_draw=0.28,
        prob_away_win=0.32,
        top_scorelines=[Scoreline(1, 1, 0.11)],
        most_likely_score="1-1",
    )
    response = client.post(
        "/predict",
        json={"home": "United States", "away": "Mexico", "neutral": True},
    )
    assert response.status_code == 200
    assert response.json()["home"] == "United States"


def test_bracket_ui(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "World Cup 2026" in response.text


@patch("wc_predictor.api.main.predict_all_fixtures")
def test_predictions_batch(mock_batch, client):
    mock_batch.return_value = [
        {
            "match_id": "wc2026-001",
            "prob_home_win": 0.4,
            "most_likely_score": "1-1",
        }
    ]
    response = client.get("/predictions/batch")
    assert response.status_code == 200
    assert len(response.json()) == 1
