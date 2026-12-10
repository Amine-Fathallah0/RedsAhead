# backend/tests/test_analysis_conventions.py
from datetime import date

import pandas as pd
import pytest

from backend.analysis.conventions import (
    NOT_COVERED_REASON,
    covered_match,
    find_match,
    includes_liverpool,
    liverpool_side,
    match_summary,
    season_start_year,
    team_names,
)
from backend.analysis.errors import InvalidChoice, NotFound


def _matches():
    return pd.DataFrame([
        {"date": pd.Timestamp("2025-02-23"), "opponent": "Opponent A", "competition": "Premier League",
         "venue": "Away", "result": "W", "goals_for": 2, "goals_against": 0, "formation": "4-2-3-1",
         "opp_formation": "4-1-4-1", "manager": "Slot", "understat_match_id": "9001"},
        {"date": pd.Timestamp("2025-02-26"), "opponent": "Cup Opponent", "competition": "FA Cup",
         "venue": "Home", "result": "L", "goals_for": 0, "goals_against": 1, "formation": None,
         "opp_formation": "3-4-3", "manager": "Slot", "understat_match_id": None},
    ])


def test_season_start_year_reads_the_first_year():
    assert season_start_year("2025-2026") == 2025


def test_liverpool_side_maps_home_and_away_and_leaves_neutral_empty():
    sides = liverpool_side(pd.Series(["Home", "Away", "Neutral"]))

    assert sides.iloc[0] == "h"
    assert sides.iloc[1] == "a"
    assert pd.isna(sides.iloc[2])


def test_includes_liverpool_reads_a_mid_season_movers_team_list():
    assert includes_liverpool("Liverpool")
    assert includes_liverpool("Southampton,Liverpool")
    assert not includes_liverpool("Chelsea")


def test_find_match_accepts_a_date_or_a_string():
    matches = _matches()

    assert find_match(matches, date(2025, 2, 23))["opponent"] == "Opponent A"
    assert find_match(matches, "2025-02-26")["opponent"] == "Cup Opponent"


def test_find_match_raises_not_found_for_a_date_without_a_match():
    with pytest.raises(NotFound):
        find_match(_matches(), date(2025, 3, 1))


def test_the_error_types_are_the_standard_ones_underneath():
    assert issubclass(NotFound, LookupError)
    assert issubclass(InvalidChoice, ValueError)


def test_covered_match_says_why_a_cup_match_has_no_data():
    league, league_unavailable = covered_match(_matches(), "2025-02-23")
    cup, cup_unavailable = covered_match(_matches(), "2025-02-26")

    assert league_unavailable is None
    assert cup_unavailable == {"available": False, "reason": NOT_COVERED_REASON}


def test_team_names_put_liverpool_on_their_own_side():
    away_match = find_match(_matches(), "2025-02-23")

    assert team_names(away_match) == {"a": "Liverpool", "h": "Opponent A"}


def test_match_summary_uses_plain_python_values():
    summary = match_summary(find_match(_matches(), "2025-02-26"))

    assert summary["date"] == date(2025, 2, 26)
    assert summary["goals_against"] == 1
    assert type(summary["goals_against"]) is int
    assert summary["formation"] is None
    assert summary["opp_formation"] == "3-4-3"
