# backend/tests/test_analysis_profiles.py
import pandas as pd
import pytest

from backend.analysis.errors import NotFound
from backend.analysis.profiles import (
    RADAR_METRICS,
    WITHHELD_REASON,
    lineup_effect_status,
    player_radar,
    players_like,
)

COLUMNS = ["season", "player_id", "player", "team", "position", "minutes", "goals", "assists",
           "shots", "key_passes", "xg", "xa", "npg", "npxg", "xg_chain", "xg_buildup"]


def _player_seasons():
    return pd.DataFrame([
        (2024, "1", "Liverpool Mid", "Liverpool", "M S", 1800, 4, 6, 30, 40, 4.0, 6.0, 4, 4.0, 12.0, 8.0),
        (2024, "2", "Arsenal Mid", "Arsenal", "M", 1800, 2, 2, 20, 20, 2.0, 2.0, 2, 2.0, 6.0, 4.0),
        (2024, "3", "Chelsea Mid", "Chelsea", "M", 1800, 6, 4, 40, 30, 6.0, 4.0, 6, 6.0, 9.0, 6.0),
        (2024, "4", "Rare Mid", "Chelsea", "M", 450, 2, 2, 10, 10, 2.0, 2.0, 2, 2.0, 3.0, 2.0),
        (2024, "5", "Arsenal Forward", "Arsenal", "F", 1800, 15, 3, 60, 25, 15.0, 3.0, 13, 13.0, 18.0, 3.0),
        (2023, "1", "Liverpool Mid", "Liverpool", "M", 1800, 1, 1, 10, 10, 1.0, 1.0, 1, 1.0, 3.0, 2.0),
    ], columns=COLUMNS)


def test_the_radar_ranks_five_stats_within_the_position_group_and_season():
    radar = player_radar(_player_seasons(), "1", 2024, min_minutes=900)

    stats = radar["stats"].set_index("metric")
    assert list(radar["stats"]["metric"]) == list(RADAR_METRICS)
    assert radar["position_group"] == "M"
    assert radar["pool_size"] == 3                       # players 1, 2, 3; not the forward, not Rare Mid
    assert stats.loc["xg", "per_90"] == pytest.approx(0.2)
    assert stats.loc["xg", "percentile"] == pytest.approx(200 / 3)  # 2nd of 3
    assert stats.loc["xa", "percentile"] == pytest.approx(100.0)
    assert radar["below_threshold"] is False


def test_a_player_below_the_threshold_is_ranked_against_the_pool_but_flagged():
    radar = player_radar(_player_seasons(), "4", 2024, min_minutes=900)

    stats = radar["stats"].set_index("metric")
    assert radar["below_threshold"] is True
    assert radar["pool_size"] == 3                       # he doesn't join the pool
    assert stats.loc["xg", "per_90"] == pytest.approx(0.4)
    assert stats.loc["xg", "percentile"] == pytest.approx(100.0)


def test_an_unknown_player_or_season_raises_not_found():
    with pytest.raises(NotFound):
        player_radar(_player_seasons(), "999", 2024, min_minutes=900)
    with pytest.raises(NotFound):
        player_radar(_player_seasons(), "5", 2023, min_minutes=900)


def test_players_like_him_come_from_his_position_group_and_never_include_him():
    result = players_like(_player_seasons(), "1", 2024, min_minutes=900)

    assert result["eligible"] is True
    assert set(result["players"]["player_id"]) == {"2", "3"}


def test_a_player_below_the_threshold_has_no_lookalikes():
    result = players_like(_player_seasons(), "4", 2024, min_minutes=900)

    assert result["eligible"] is False
    assert result["players"].empty


def test_lineup_effects_are_withheld_with_the_reason():
    status = lineup_effect_status(_player_seasons(), "1")

    assert status == {"player_id": "1", "status": "withheld", "reason": WITHHELD_REASON}
    with pytest.raises(NotFound):
        lineup_effect_status(_player_seasons(), "999")
