# backend/tests/test_analysis_meta.py
import pandas as pd
import pytest

from backend.analysis.errors import NotFound
from backend.analysis.meta import MATCH_LIST_COLUMNS, match_list, season_list, squad


def _matches():
    def row(date, season, manager, competition, understat_id):
        return {"date": pd.Timestamp(date), "season": season, "manager": manager, "competition": competition,
                "opponent": "Opponent", "venue": "Home", "result": "W", "goals_for": 2, "goals_against": 0,
                "understat_match_id": understat_id}
    return pd.DataFrame([
        row("2024-09-25", "2024-2025", "Slot", "EFL Cup", None),
        row("2024-08-17", "2024-2025", "Slot", "Premier League", "2"),
        row("2023-08-12", "2023-2024", "Klopp", "Premier League", "1"),
        row("2026-05-24", "2025-2026", "Slot", "Premier League", "4"),
        row("2026-06-20", "2025-2026", "Iraola", "Club Friendly Cup", None),
    ])


def test_season_list_labels_each_season_and_names_its_managers_in_order():
    seasons = season_list(_matches())

    assert list(seasons["season"]) == [2023, 2024, 2025]
    assert list(seasons["label"]) == ["2023-24", "2024-25", "2025-26"]
    assert seasons.iloc[2]["managers"] == ["Slot", "Iraola"]


def test_match_list_gives_a_seasons_matches_by_date():
    listed = match_list(_matches(), 2024)

    assert list(listed.columns) == MATCH_LIST_COLUMNS
    assert list(listed["competition"]) == ["Premier League", "EFL Cup"]
    assert list(listed["has_understat_data"]) == [True, False]


def test_match_list_for_an_unknown_season_raises_not_found():
    with pytest.raises(NotFound):
        match_list(_matches(), 1999)


def _player_seasons():
    return pd.DataFrame([
        (2024, "1", "Regular", "Liverpool", "F S", 2500),
        (2024, "2", "Arrived In January", "Southampton,Liverpool", "D", 1200),
        (2024, "3", "Rotation", "Liverpool", "M", 1800),
        (2024, "4", "Not Ours", "Arsenal", "M", 3000),
    ], columns=["season", "player_id", "player", "team", "position", "minutes"])


def test_squad_lists_liverpools_players_most_minutes_first():
    players = squad(_player_seasons(), 2024)

    assert list(players["player_id"]) == ["1", "3", "2"]
    assert list(players["position"]) == ["F", "M", "D"]


def test_squad_for_an_unknown_season_raises_not_found():
    with pytest.raises(NotFound):
        squad(_player_seasons(), 1999)
