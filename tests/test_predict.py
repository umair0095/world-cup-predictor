"""Tests for score matrix and outcome prediction."""

from wc_predictor.models.predict import (
    outcome_probabilities,
    predict_match,
    score_probability_matrix,
    top_scorelines_from_matrix,
)


def test_score_matrix_sums_to_one():
    matrix = score_probability_matrix(1.5, 1.2)
    assert abs(matrix.sum() - 1.0) < 0.01


def test_outcome_probabilities_sum_to_one():
    matrix = score_probability_matrix(1.5, 1.2)
    p_home, p_draw, p_away = outcome_probabilities(matrix)
    assert abs(p_home + p_draw + p_away - 1.0) < 1e-6


def test_stronger_home_team_favored():
    pred = predict_match("Brazil", "WeakTeam", lambda_home=2.5, lambda_away=0.8)
    assert pred.prob_home_win > pred.prob_away_win


def test_top_scorelines_ordered():
    matrix = score_probability_matrix(1.3, 1.1)
    top = top_scorelines_from_matrix(matrix, 3)
    assert top[0].probability >= top[1].probability >= top[2].probability
