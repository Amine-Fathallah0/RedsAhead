# backend/tests/test_analysis_match_detail.py
import pandas as pd
import pytest

from backend.analysis.conventions import NOT_COVERED_REASON
from backend.analysis.errors import NotFound
from backend.analysis.match_detail import SHOT_MAP_COLUMNS, shot_map, xg_timeline

LEAGUE_DATE, CUP_DATE = "2025-03-01", "2025-03-05"
SHOT_COLUMNS = ["understat_match_id", "minute", "side", "player", "assister", "situation",
                "shot_type", "result", "xg", "x", "y"]


def _matches():
    return pd.DataFrame([
        {"date": pd.Timestamp(LEAGUE_DATE), "opponent": "Opponent FC", "competition": "Premier League",
         "venue": "Away", "understat_match_id": "9001", "xg": 1.1, "xga": 0.6},
        {"date": pd.Timestamp(CUP_DATE), "opponent": "Cup Opponent", "competition": "FA Cup",
         "venue": "Home", "understat_match_id": None, "xg": float("nan"), "xga": float("nan")},
    ])


def _shots():
    # Liverpool are away, so their shots are side "a". The own goal at 60'
    # is filed under "h" (the home player who scored it) but counts for
    # Liverpool. Match 7777 is another match and must be ignored.
    return pd.DataFrame([
        ("9001", 14, "a", "Away Forward", "Away Winger", "OpenPlay", "RightFoot", "Goal", 0.4, 0.88, 0.50),
        ("9001", 20, "h", "Home Striker", None, "OpenPlay", "Head", "SavedShot", 0.3, 0.90, 0.45),
        ("9001", 37, "a", "Away Midfielder", None, "FromCorner", "LeftFoot", "MissedShots", 0.5, 0.80, 0.60),
        ("9001", 60, "h", "Home Defender", None, "OpenPlay", "RightFoot", "OwnGoal", 0.0, 0.97, 0.50),
        ("7777", 10, "h", "Somebody Else", None, "OpenPlay", "RightFoot", "Goal", 0.9, 0.90, 0.50),
    ], columns=SHOT_COLUMNS)


def _series(points, team):
    rows = points[points["team"] == team]
    return list(rows["minute"]), list(rows["cumulative_xg"])


def test_each_team_starts_at_zero_and_accumulates_its_own_shots():
    result = xg_timeline(_matches(), _shots(), LEAGUE_DATE)

    liverpool_minutes, liverpool_xg = _series(result["points"], "Liverpool")
    opponent_minutes, opponent_xg = _series(result["points"], "Opponent FC")
    assert liverpool_minutes == [0, 14, 37]
    assert liverpool_xg == pytest.approx([0.0, 0.4, 0.9])
    assert opponent_minutes == [0, 20, 60]
    assert opponent_xg == pytest.approx([0.0, 0.3, 0.3])


def test_goals_are_credited_to_the_team_they_count_for():
    goals = xg_timeline(_matches(), _shots(), LEAGUE_DATE)["goals"]

    assert list(goals["team"]) == ["Liverpool", "Liverpool"]
    assert list(goals["minute"]) == [14, 60]
    assert list(goals["own_goal"]) == [False, True]
    assert goals.iloc[1]["player"] == "Home Defender"


def test_both_shot_xg_and_understats_match_xg_are_returned():
    result = xg_timeline(_matches(), _shots(), LEAGUE_DATE)

    assert result["shot_xg"] == pytest.approx({"Liverpool": 0.9, "Opponent FC": 0.3})
    assert result["match_xg"] == pytest.approx({"Liverpool": 1.1, "Opponent FC": 0.6})


def test_a_cup_match_has_no_timeline():
    assert xg_timeline(_matches(), _shots(), CUP_DATE) == {"available": False, "reason": NOT_COVERED_REASON}


def test_an_unknown_date_raises_not_found():
    with pytest.raises(NotFound):
        xg_timeline(_matches(), _shots(), "2025-04-01")


def test_the_shot_map_has_one_row_per_shot_of_that_match_in_minute_order():
    result = shot_map(_matches(), _shots(), LEAGUE_DATE)

    shots = result["shots"]
    assert result["available"] is True
    assert list(shots.columns) == SHOT_MAP_COLUMNS
    assert list(shots["minute"]) == [14, 20, 37, 60]  # match 7777's shot is not here
    assert list(shots["team"]) == ["Liverpool", "Opponent FC", "Liverpool", "Opponent FC"]


def test_the_shot_map_keeps_coordinates_and_a_missing_assister():
    first, second = shot_map(_matches(), _shots(), LEAGUE_DATE)["shots"].iloc[:2].to_dict("records")

    assert first["x"] == pytest.approx(0.88)   # fractions of the pitch, attacking towards x = 1
    assert first["assister"] == "Away Winger"
    assert pd.isna(second["assister"])


def test_a_cup_match_has_no_shot_map():
    assert shot_map(_matches(), _shots(), CUP_DATE) == {"available": False, "reason": NOT_COVERED_REASON}
