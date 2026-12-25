# backend/analysis/profiles.py
"""The Player Profiles view: a radar of per-90 percentiles within the
player's own league and position group, the players most like him, and
the status of the adjusted lineup effects (withheld: they failed their
validation gate in Plan 2)."""

import math

import pandas as pd

from backend.analysis.errors import NotFound
from backend.analysis.scouting import percentile_ranks, primary_position, similar_players

RADAR_METRICS = ("xg", "xa", "key_passes", "xg_chain", "xg_buildup")

WITHHELD_REASON = (
    "Adjusted lineup effects did not beat a model with no player information on "
    "held-out matches, so per-player numbers are not shown (Plan 2, Task 11)."
)


def _player_row(player_seasons, player_id, season):
    rows = player_seasons[(player_seasons["player_id"] == player_id) & (player_seasons["season"] == season)]
    if rows.empty:
        raise NotFound(f"no player {player_id!r} in season {season}")
    return rows.iloc[0]


def _percentile_against(pool_values, value):
    """Where `value` would rank among `pool_values` (0-100, ties averaged),
    the same rule percentile_ranks uses, without adding him to the pool."""
    with_him = pd.concat([pool_values, pd.Series([value])], ignore_index=True)
    return float(with_him.rank(pct=True).iloc[-1] * 100)


def player_radar(player_seasons, player_id, season, min_minutes):
    """Per-90 output on five Understat stats, each with a percentile among
    Premier League players in the same position group that season who clear
    `min_minutes`. A player below the threshold is still ranked against that
    pool, without joining it, and flagged."""
    player = _player_row(player_seasons, player_id, season)
    group = primary_position(player["position"])
    minutes = int(player["minutes"])

    stats = []
    for metric in RADAR_METRICS:
        pool = percentile_ranks(player_seasons, season, group, metric, min_minutes)

        if minutes > 0:
            per_90 = player[metric] / minutes * 90
        else:
            per_90 = math.nan

        in_pool = pool[pool["player_id"] == player_id]
        if not in_pool.empty:
            percentile = float(in_pool.iloc[0]["percentile"])
        elif minutes > 0:
            percentile = _percentile_against(pool["per_90"], per_90)
        else:
            percentile = math.nan

        stats.append({"metric": metric, "per_90": per_90, "percentile": percentile})

    return {
        "player_id": player_id,
        "player": player["player"],
        "team": player["team"],
        "season": season,
        "position_group": group,
        "minutes": minutes,
        "below_threshold": minutes < min_minutes,
        "pool_size": len(pool),  # the same pool for every metric
        "stats": pd.DataFrame(stats),
    }


def players_like(player_seasons, player_id, season, min_minutes, top_n=10):
    """The players with the most similar per-90 profile (scouting.similar_players).
    A player below the threshold has no lookalikes rather than noisy ones."""
    player = _player_row(player_seasons, player_id, season)
    return {
        "player_id": player_id,
        "season": season,
        "eligible": int(player["minutes"]) >= min_minutes,
        "players": similar_players(player_seasons, player_id, season, min_minutes, top_n),
    }


def lineup_effect_status(player_seasons, player_id):
    """Adjusted lineup effects stay withheld until a model passes the gate."""
    if not (player_seasons["player_id"] == player_id).any():
        raise NotFound(f"no player {player_id!r}")
    return {"player_id": player_id, "status": "withheld", "reason": WITHHELD_REASON}
