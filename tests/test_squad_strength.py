"""Tests for squad strength calculations."""

from wc_predictor.features.squad_strength import get_squad_strength, squad_strength_from_fifa


def test_england_squad_from_announced_roster():
    strength = get_squad_strength("England")
    assert strength > 80


def test_fifa_fallback_for_unknown_team():
    strength = squad_strength_from_fifa("Unknown Nation XYZ")
    assert 55 <= strength <= 88


def test_germany_squad_strength():
    strength = get_squad_strength("Germany")
    assert strength > 78
