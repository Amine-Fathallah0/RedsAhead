# backend/tests/test_analysis_scouting_units.py
import pandas as pd
import pytest

from backend.analysis.errors import InvalidChoice, NotFound
from backend.analysis.scouting import unit_weaknesses, weakness_targets

ROSTER_STATS = ["goals", "shots", "key_passes", "xg", "xa", "xg_chain", "xg_buildup"]


def _season_row(player_id, team, position, minutes, **stats):
    row = {"season": 2024, "player_id": player_id, "player": f"Player {player_id}",
           "team": team, "position": position, "minutes": minutes}
    for stat in ROSTER_STATS:
        row[stat] = stats.get(stat, 0)
    row["npxg"] = stats.get("npxg", row["xg"])
    return row


def _player_seasons():
    return pd.DataFrame([
        # Liverpool's season totals are never used for Liverpool's units -
        # big numbers here prove it.
        _season_row("L1", "Liverpool", "F S", 900, goals=50, xg=40.0),
        _season_row("L2", "Southampton,Liverpool", "D", 1800, xg_buildup=20.0),
        _season_row("L3", "Liverpool", "M", 900, key_passes=99),
        _season_row("LG", "Liverpool", "GK", 900),
        _season_row("A1", "Arsenal", "F", 900, goals=5, xg=4.5),
        _season_row("A2", "Arsenal", "M", 900, key_passes=20),
        _season_row("A3", "Arsenal", "D", 900, xg_buildup=3.0),
        _season_row("C1", "Chelsea", "F", 900, goals=10, xg=9.0),
        _season_row("C2", "Chelsea", "M", 900, key_passes=15),
        _season_row("C3", "Chelsea", "D", 900, xg_buildup=6.0),
        _season_row("M1", "Arsenal,Chelsea", "F", 900, goals=30, xg=30.0),  # can't be split by club
    ])


def _roster(match_id, side, player_id, minutes=90, **stats):
    row = {"understat_match_id": match_id, "side": side, "player_id": player_id, "minutes": minutes}
    for stat in ROSTER_STATS:
        row[stat] = stats.get(stat, 0)
    return row


def _rosters():
    return pd.DataFrame([
        _roster("501", "h", "L1", goals=1, xg=1.1),
        _roster("502", "h", "L1", goals=1, xg=0.2),
        _roster("501", "h", "L2", xg_buildup=0.5),
        _roster("502", "h", "L2", xg_buildup=0.5),
        _roster("501", "h", "L3", key_passes=1),
        _roster("502", "h", "L3", key_passes=1),
        _roster("501", "h", "LG"),
        _roster("501", "a", "X9", goals=5, xg=5.0),   # the opponent's player
        _roster("401", "h", "L1", goals=9, xg=9.0),   # last season
    ])


def _matches():
    return pd.DataFrame([
        {"season": "2024-2025", "understat_match_id": "501", "venue": "Home"},
        {"season": "2024-2025", "understat_match_id": "502", "venue": "Home"},
        {"season": "2023-2024", "understat_match_id": "401", "venue": "Home"},
        {"season": "2024-2025", "understat_match_id": None, "venue": "Neutral"},  # a cup final
    ])


def _shots():
    return pd.DataFrame([
        ("501", "L1", 0.8, "Penalty"),
        ("501", "L1", 0.3, "OpenPlay"),
        ("502", "L1", 0.2, "OpenPlay"),
        ("501", "X9", 0.7, "OpenPlay"),
    ], columns=["understat_match_id", "player_id", "xg", "situation"])


def _weakness(result, unit, metric):
    rows = result["weaknesses"]
    return rows[(rows["unit"] == unit) & (rows["metric"] == metric)].iloc[0]


def _result():
    return unit_weaknesses(_player_seasons(), _rosters(), _shots(), _matches(), 2024)


def test_liverpools_units_are_added_up_match_by_match():
    forwards_npxg = _weakness(_result(), "forwards", "npxg")

    assert forwards_npxg["liverpool_per_90"] == pytest.approx(0.25)  # (0.3 + 0.2) / 180 * 90: no penalty
    assert forwards_npxg["rank"] == 3
    assert forwards_npxg["clubs"] == 3


def test_a_player_who_moved_counts_only_his_liverpool_matches():
    defence_buildup = _weakness(_result(), "defence", "xg_buildup")

    assert defence_buildup["liverpool_per_90"] == pytest.approx(0.5)  # not his 20.0 season total
    assert defence_buildup["rank"] == 2


def test_other_clubs_leave_out_players_who_moved_and_say_how_many():
    result = _result()

    assert result["movers_excluded"] == 2
    assert _weakness(result, "forwards", "goals")["league_median_per_90"] == pytest.approx(1.0)


def test_weaknesses_come_weakest_first_and_cover_three_units_only():
    weaknesses = _result()["weaknesses"]

    assert list(weaknesses["rank"]) == sorted(weaknesses["rank"], reverse=True)
    assert set(weaknesses["unit"]) == {"forwards", "midfield", "defence"}  # no goalkeepers
    assert set(weaknesses.loc[weaknesses["unit"] == "defence", "metric"]) == {"xg_buildup", "xg_chain"}


def test_an_unknown_season_raises_not_found():
    with pytest.raises(NotFound):
        unit_weaknesses(_player_seasons(), _rosters(), _shots(), _matches(), 1999)


def _forwards():
    return pd.DataFrame([
        _season_row("L1", "Liverpool", "F", 900, npxg=9.0),
        _season_row("L2", "Southampton,Liverpool", "F", 900, npxg=1.0),
        _season_row("A1", "Arsenal", "F", 900, npxg=8.0),
        _season_row("C1", "Chelsea", "F", 900, npxg=4.0),
        _season_row("M1", "Chelsea,Arsenal", "F", 900, npxg=6.0),   # moved: still a target
        _season_row("C2", "Chelsea", "F", 450, npxg=9.0),           # below the minutes threshold
    ])


def test_targets_are_other_clubs_players_ranked_on_the_weak_stat():
    targets = weakness_targets(_forwards(), 2024, "forwards", "npxg", min_minutes=900)

    assert list(targets["player_id"]) == ["A1", "M1", "C1"]
    assert list(targets["percentile"]) == pytest.approx([80.0, 60.0, 40.0])  # pool includes Liverpool's


def test_each_target_shows_his_percentiles_on_the_units_other_stats():
    targets = weakness_targets(_forwards(), 2024, "forwards", "npxg", min_minutes=900)

    assert set(targets.iloc[0]["other_percentiles"]) == {"goals", "xg", "shots", "xa", "key_passes"}


def test_top_n_limits_the_list():
    targets = weakness_targets(_forwards(), 2024, "forwards", "npxg", min_minutes=900, top_n=1)

    assert list(targets["player_id"]) == ["A1"]


def test_an_unknown_unit_or_a_stat_the_unit_is_not_judged_on_is_rejected():
    with pytest.raises(InvalidChoice):
        weakness_targets(_forwards(), 2024, "goalkeepers", "npxg", min_minutes=900)
    with pytest.raises(InvalidChoice):
        weakness_targets(_forwards(), 2024, "defence", "goals", min_minutes=900)


def test_an_unknown_season_raises_not_found_for_targets():
    with pytest.raises(NotFound):
        weakness_targets(_forwards(), 1999, "forwards", "npxg", min_minutes=900)
