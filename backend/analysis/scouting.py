"""Scouting: where a player sits relative to his positional peers across
all 20 clubs, and which other players' per-90 profiles look most like
his. Both only ever compare players who clear config/settings.yaml's
min_minutes - Understat's unclassified "S"-only entries (emergency subs
with no settled position, a few games and under 30 minutes on average)
never reach that bar anyway, so no special-casing is needed for them."""

import numpy as np
import pandas as pd

from backend.analysis.conventions import LIVERPOOL, includes_liverpool, liverpool_side, season_start_year
from backend.analysis.errors import InvalidChoice, NotFound

SIMILARITY_METRICS = ["goals", "assists", "shots", "key_passes", "xg", "xa", "npg", "npxg", "xg_chain", "xg_buildup"]
DEFAULT_MIN_MINUTES = 900


def primary_position(position: str) -> str:
    """Understat lists a player's positions most-played first ("F M S"
    for a forward occasionally used in midfield or off the bench) - the
    first token is the position that actually describes him."""
    return position.split()[0]


def _eligible_pool(player_seasons: pd.DataFrame, season: int, position_group: str, min_minutes: int) -> pd.DataFrame:
    """Rows for one season and position group, with at least `min_minutes`."""
    eligible = player_seasons[player_seasons["minutes"] >= min_minutes]
    same_position = eligible["position"].map(primary_position) == position_group
    return eligible[same_position & (eligible["season"] == season)]


def percentile_ranks(
    player_seasons: pd.DataFrame,
    season: int,
    position_group: str,
    metric: str,
    min_minutes: int = DEFAULT_MIN_MINUTES,
) -> pd.DataFrame:
    """One row per eligible player sharing `position_group` in `season`:
    his `metric` per 90 minutes, and his percentile rank (0-100) on it
    among that same pool. Tied values share the average rank rather than
    an arbitrary tie-break order."""
    pool = _eligible_pool(player_seasons, season, position_group, min_minutes).copy()
    pool["per_90"] = pool[metric] / pool["minutes"] * 90
    pool["percentile"] = pool["per_90"].rank(pct=True) * 100
    return pool[["player_id", "player", "team", "per_90", "percentile"]].reset_index(drop=True)


def similar_players(
    player_seasons: pd.DataFrame,
    player_id,
    season: int,
    min_minutes: int = DEFAULT_MIN_MINUTES,
    top_n: int = 10,
) -> pd.DataFrame:
    """The up to `top_n` eligible players (any club) whose standardised
    per-90 profile across SIMILARITY_METRICS is closest to `player_id`'s,
    by cosine similarity - he is never returned as similar to himself.
    Comparison only happens within his own position group and season,
    since a defender's and a striker's profiles aren't comparable to
    begin with. Empty if `player_id` isn't eligible himself in that
    season, or has no eligible peers in his position group."""
    eligible = player_seasons[player_seasons["minutes"] >= min_minutes]
    season_rows = eligible[eligible["season"] == season]
    target_rows = season_rows[season_rows["player_id"] == player_id]
    if target_rows.empty:
        return pd.DataFrame(columns=["player_id", "player", "team", "similarity"])

    position_group = primary_position(target_rows.iloc[0]["position"])
    pool = season_rows[season_rows["position"].map(primary_position) == position_group]

    per_90 = pool[SIMILARITY_METRICS].div(pool["minutes"], axis=0) * 90
    standardized = (per_90 - per_90.mean()) / per_90.std(ddof=0).replace(0.0, 1.0)

    target_vector = standardized.loc[target_rows.index[0]].to_numpy()
    vectors = standardized.to_numpy()
    norms = np.linalg.norm(vectors, axis=1)
    target_norm = np.linalg.norm(target_vector)
    # A pool of just the target himself (no eligible peers in his position
    # group) makes every standardized value - and so every norm - exactly
    # 0: a legitimate 0/0, not an error, and it's filtered out below anyway.
    with np.errstate(invalid="ignore", divide="ignore"):
        similarity = (vectors @ target_vector) / (norms * target_norm)

    result = pool[["player_id", "player", "team"]].copy()
    result["similarity"] = similarity
    result = result[result["player_id"] != player_id]
    return result.sort_values("similarity", ascending=False).reset_index(drop=True).head(top_n)


UNIT_POSITIONS = {"forwards": "F", "midfield": "M", "defence": "D"}
POSITION_UNITS = {"F": "forwards", "M": "midfield", "D": "defence"}  # goalkeepers belong to no unit

# Each unit is judged only on stats that fit its job - otherwise "defenders
# don't score enough" would come out as a weakness.
UNIT_METRICS = {
    "forwards": ("goals", "npxg", "xg", "shots", "xa", "key_passes"),
    "midfield": ("xa", "key_passes", "xg_chain", "xg_buildup", "npxg"),
    "defence": ("xg_buildup", "xg_chain"),
}
UNIT_STATS = ["goals", "npxg", "xg", "shots", "xa", "key_passes", "xg_chain", "xg_buildup"]

SCOUTING_LABEL = (
    "Understat measures attack and build-up only, so defensive and pressing "
    "weaknesses cannot show up here."
)


def _liverpool_player_totals(matches, rosters, shots, season):
    """Each Liverpool player's minutes and unit stats, added up over
    Liverpool's league matches that season from the match rosters - so a
    player who moved mid-season counts for exactly his Liverpool matches.
    npxG per match is the xG of his non-penalty shots. For players who
    didn't move, these sums equal Understat's season totals (checked on
    all 247 such player-seasons; npxG to within 0.0001, since it is
    rebuilt shot by shot)."""
    # Liverpool's league matches that season.
    covered = matches[matches["understat_match_id"].notna()]
    covered = covered[covered["season"].map(season_start_year) == season]

    # Only Liverpool's side of each roster.
    sides = covered[["understat_match_id"]].assign(side=liverpool_side(covered["venue"]).values)
    played = rosters.merge(sides, on=["understat_match_id", "side"])

    # Rosters have no npxG, so it is rebuilt from each player's non-penalty shots.
    non_penalty_shots = shots[shots["situation"] != "Penalty"]
    npxg = non_penalty_shots.groupby(["understat_match_id", "player_id"])["xg"].sum().rename("npxg").reset_index()
    played = played.merge(npxg, on=["understat_match_id", "player_id"], how="left")
    played["npxg"] = played["npxg"].fillna(0.0)  # no shots, no npxG

    return played.groupby("player_id")[["minutes", *UNIT_STATS]].sum().reset_index()


def unit_weaknesses(player_seasons, rosters, shots, matches, season):
    """Liverpool's forwards, midfield and defence ranked (1-20) against the
    same unit at every other club, per 90 minutes, on the stats that fit
    each unit's job - weakest first. A unit's per-90 is its total output
    over its total minutes, counting everyone who played in it. Other clubs
    use season totals and leave out players who moved mid-season (their
    totals can't be split by club); the count left out is returned."""
    season_rows = player_seasons[player_seasons["season"] == season].copy()
    if season_rows.empty:
        raise NotFound(f"no player data for season {season}")
    season_rows["unit"] = season_rows["position"].map(primary_position).map(POSITION_UNITS)
    is_mover = season_rows["team"].str.contains(",", regex=False)  # e.g. "Southampton,Liverpool"

    # Other clubs: season totals per club and unit, without the movers.
    others = season_rows[~is_mover & (season_rows["team"] != LIVERPOOL) & season_rows["unit"].notna()]
    other_totals = others.groupby(["team", "unit"])[["minutes", *UNIT_STATS]].sum().reset_index()

    # Liverpool: added up match by match, then grouped into units.
    liverpool_rows = season_rows[season_rows["team"].map(includes_liverpool)]
    unit_of = dict(zip(liverpool_rows["player_id"], liverpool_rows["unit"]))
    liverpool_players = _liverpool_player_totals(matches, rosters, shots, season)
    liverpool_players["unit"] = liverpool_players["player_id"].map(unit_of)
    liverpool_players = liverpool_players[liverpool_players["unit"].notna()]
    liverpool_totals = liverpool_players.groupby("unit")[["minutes", *UNIT_STATS]].sum().reset_index()
    liverpool_totals["team"] = LIVERPOOL

    table = pd.concat([other_totals, liverpool_totals], ignore_index=True)

    rows = []
    for unit, metrics in UNIT_METRICS.items():
        unit_table = table[table["unit"] == unit]
        is_liverpool = unit_table["team"] == LIVERPOOL
        if not is_liverpool.any():
            continue
        for metric in metrics:
            per_90 = unit_table[metric] / unit_table["minutes"] * 90
            ranks = per_90.rank(ascending=False, method="min")  # 1 = best; tied clubs share the better rank
            rows.append({
                "unit": unit,
                "metric": metric,
                "liverpool_per_90": float(per_90[is_liverpool].iloc[0]),
                "league_median_per_90": float(per_90.median()),
                "rank": int(ranks[is_liverpool].iloc[0]),
                "clubs": len(unit_table),
            })

    weaknesses = pd.DataFrame(rows).sort_values("rank", ascending=False, kind="stable").reset_index(drop=True)
    return {"season": season, "movers_excluded": int(is_mover.sum()), "weaknesses": weaknesses}


def weakness_targets(player_seasons, season, unit, metric, min_minutes, top_n=10):
    """For one weakness (a unit and a stat), the best players at other clubs:
    ranked by percentile on that stat among everyone in the position group
    who clears `min_minutes`, Liverpool's players included in the pool but
    never returned. Players who moved mid-season are included - a player's
    per-90 belongs to him. Each target also carries his percentiles on the
    unit's other stats, so a one-dimensional profile is visible."""
    if unit not in UNIT_METRICS:
        raise InvalidChoice(f"unknown unit {unit!r}; choose one of {', '.join(UNIT_METRICS)}")
    if metric not in UNIT_METRICS[unit]:
        raise InvalidChoice(f"{unit} are not judged on {metric!r}; choose one of {', '.join(UNIT_METRICS[unit])}")
    if not (player_seasons["season"] == season).any():
        raise NotFound(f"no player data for season {season}")

    position = UNIT_POSITIONS[unit]
    ranked = percentile_ranks(player_seasons, season, position, metric, min_minutes)

    # Liverpool's players stay in the pool, so the percentiles are league-wide,
    # but they are never targets.
    not_ours = ranked[~ranked["team"].map(includes_liverpool)]
    targets = not_ours.sort_values("percentile", ascending=False, kind="stable").head(top_n).reset_index(drop=True)

    # Each target's percentile on the unit's other stats.
    other_metrics = [other for other in UNIT_METRICS[unit] if other != metric]
    percentiles_by_metric = {}
    for other in other_metrics:
        other_ranked = percentile_ranks(player_seasons, season, position, other, min_minutes)
        percentiles_by_metric[other] = dict(zip(other_ranked["player_id"], other_ranked["percentile"]))

    profiles = []
    for player_id in targets["player_id"]:
        profile = {}
        for other in other_metrics:
            profile[other] = float(percentiles_by_metric[other][player_id])
        profiles.append(profile)
    targets["other_percentiles"] = profiles
    return targets
