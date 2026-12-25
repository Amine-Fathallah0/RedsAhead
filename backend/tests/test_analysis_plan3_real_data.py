# backend/tests/test_analysis_plan3_real_data.py
"""Plan 3's analysis checked against the real database. Deselected by
default and in CI (no database there); run with `pytest -m integration`."""

import pytest

from backend.analysis.conventions import LIVERPOOL
from backend.analysis.data import (
    load_league_matches,
    load_matches,
    load_player_seasons,
    load_rosters,
    load_shots,
)
from backend.analysis.diagnosis import match_diagnosis
from backend.analysis.lineup import reconstruct_score
from backend.analysis.onoff import onoff_summary
from backend.analysis.scouting import _liverpool_player_totals
from backend.config import load_settings

pytestmark = pytest.mark.integration

STATS = ("minutes", "goals", "shots", "key_passes", "xg", "xa", "npxg", "xg_chain", "xg_buildup")


@pytest.fixture(scope="module")
def db_path():
    return load_settings().db_path


def test_the_own_goal_rule_reproduces_every_league_score(db_path):
    shots = load_shots(db_path)
    scores = load_league_matches(db_path).set_index("understat_match_id")

    wrong = []
    for match_id, match_shots in shots.groupby("understat_match_id"):
        final_score = (int(scores.loc[match_id, "home_goals"]), int(scores.loc[match_id, "away_goals"]))
        if reconstruct_score(match_shots, minute=200) != final_score:
            wrong.append(match_id)

    assert wrong == []


def test_match_by_match_totals_equal_season_totals_for_players_who_stayed(db_path):
    matches, rosters, shots = load_matches(db_path), load_rosters(db_path), load_shots(db_path)
    stayed = load_player_seasons(db_path)
    stayed = stayed[stayed["team"] == LIVERPOOL]

    checked = 0
    for season, players in stayed.groupby("season"):
        totals = _liverpool_player_totals(matches, rosters, shots, season).set_index("player_id")
        for _, player in players.iterrows():
            for stat in STATS:
                # npxG is rebuilt by adding up individual shots, so it can differ
                # from Understat's season figure in the fifth decimal place
                # (at most 0.000012); every other stat matches exactly.
                tolerance = 1e-4 if stat == "npxg" else 1e-9
                assert totals.loc[player["player_id"], stat] == pytest.approx(player[stat], abs=tolerance), (
                    season, player["player"], stat)
            checked += 1

    assert checked == 247


def test_salahs_career_window_has_27_league_matches_without_him(db_path):
    result = onoff_summary("1250", load_matches(db_path), load_rosters(db_path), min_matches=10)

    assert result["without_matches"] == 27
    assert result["below_threshold"] is False


def test_man_city_away_2025_flags_the_press_but_not_the_structure(db_path):
    result = match_diagnosis(load_matches(db_path), "2025-02-23", flag_z=2.0)

    assert result["available"] is True
    assert result["metrics"][0]["metric"] == "ppda"
    assert result["press_dropped_off"] is True
    assert result["structure_likely_broke"] is False


def test_a_cut_off_of_two_flags_about_one_league_match_in_six(db_path):
    matches = load_matches(db_path)
    flagged = 0
    total = 0
    for date in matches.loc[matches["understat_match_id"].notna(), "date"]:
        result = match_diagnosis(matches, date, flag_z=2.0)
        if not result["available"]:
            continue
        total += 1
        if result["press_dropped_off"] or result["structure_likely_broke"]:
            flagged += 1

    assert 0.12 <= flagged / total <= 0.20
