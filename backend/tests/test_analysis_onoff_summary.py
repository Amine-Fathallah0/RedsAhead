# backend/tests/test_analysis_onoff_summary.py
from datetime import date

import pandas as pd
import pytest

from backend.analysis.errors import NotFound
from backend.analysis.onoff import ONOFF_METRICS, onoff_summary

PLAYER = "7"
PLAYED = [3, 4, 5, 6, 7, 8, 11]  # arrives for match 3; misses 9 and 10


def _matches():
    """Six league matches under Klopp (2023-24), six under Slot (2024-25),
    and a cup match with no Understat data inside the player's career."""
    rows = []
    for i in range(12):
        start = pd.Timestamp("2023-08-12") if i < 6 else pd.Timestamp("2024-08-17")
        rows.append({
            "date": start + pd.Timedelta(days=7 * (i % 6)),
            "season": "2023-2024" if i < 6 else "2024-2025",
            "manager": "Klopp" if i < 6 else "Slot",
            "understat_match_id": str(100 + i), "venue": "Home",
            "goals_for": 2, "goals_against": 1, "xg": 1.0 + 0.1 * i, "xga": 1.0, "ppda": 10.0,
        })
    rows.append({
        "date": pd.Timestamp("2023-11-08"), "season": "2023-2024", "manager": "Klopp",
        "understat_match_id": None, "venue": "Home",
        "goals_for": 3, "goals_against": 0, "xg": float("nan"), "xga": float("nan"), "ppda": float("nan"),
    })
    return pd.DataFrame(rows)


def _rosters():
    return pd.DataFrame([(str(100 + i), "h", PLAYER, 90) for i in PLAYED],
                        columns=["understat_match_id", "side", "player_id", "minutes"])


def test_the_window_runs_from_his_first_to_his_last_appearance():
    result = onoff_summary(PLAYER, _matches(), _rosters(), min_matches=2)

    assert result["first_appearance"] == date(2023, 9, 2)   # match 3, not the season's first
    assert result["last_appearance"] == date(2024, 9, 21)   # match 11
    assert result["with_matches"] == 7
    assert result["without_matches"] == 2                   # 9 and 10; 0-2 were before he arrived


def test_without_him_matches_are_counted_per_season():
    result = onoff_summary(PLAYER, _matches(), _rosters(), min_matches=2)

    assert result["without_by_season"] == {2024: 2}


def test_every_metric_compares_with_and_without_him():
    result = onoff_summary(PLAYER, _matches(), _rosters(), min_matches=2)

    metrics = result["metrics"].set_index("metric")
    assert list(result["metrics"]["metric"]) == list(ONOFF_METRICS)
    assert metrics.loc["xg", "with_player_mean"] == pytest.approx(11.4 / 7)
    assert metrics.loc["xg", "without_player_mean"] == pytest.approx(1.95)
    assert result["below_threshold"] is False


def test_a_manager_filter_narrows_the_window():
    result = onoff_summary(PLAYER, _matches(), _rosters(), min_matches=2, manager="Slot")

    assert result["with_matches"] == 4
    assert result["without_matches"] == 2
    assert result["manager"] == "Slot"


def test_a_season_filter_narrows_the_window():
    result = onoff_summary(PLAYER, _matches(), _rosters(), min_matches=2, season=2023)

    assert result["with_matches"] == 3
    assert result["without_matches"] == 0
    assert result["without_by_season"] == {}
    assert result["below_threshold"] is True


def test_a_small_group_on_either_side_is_flagged():
    result = onoff_summary(PLAYER, _matches(), _rosters(), min_matches=3)

    assert result["below_threshold"] is True  # only 2 matches without him


def test_a_player_who_never_played_raises_not_found():
    with pytest.raises(NotFound):
        onoff_summary("999", _matches(), _rosters(), min_matches=2)
