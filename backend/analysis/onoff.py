"""Raw on/off: how a team metric looks with a player available, versus
without them - the simplest possible player-impact signal, and the most
confounded. It says nothing about why; Task 11's adjusted lineup effects
are what tries to control for the opponent and the teammates around them."""

import math

import pandas as pd

from backend.analysis.conventions import liverpool_side, season_start_year
from backend.analysis.errors import NotFound
from backend.analysis.thresholds import display_threshold

ONOFF_METRICS = ("goals_for", "goals_against", "xg", "xga", "ppda")
ONOFF_LABEL = (
    "Correlation, not causation: matches with and without a player also differ "
    "in opponents and teammates."
)


def raw_onoff(player_id, matches: pd.DataFrame, rosters: pd.DataFrame, metric: str) -> dict:
    """Split `matches` into those the player appeared in and those they
    didn't, and compare the mean of `metric` between the two groups.

    Only matches with real Understat coverage count - a cup match has no
    `understat_match_id` and so no roster data either, and is excluded
    from both groups rather than guessed into "without the player" just
    because there's no roster row proving otherwise.

    `rosters` holds both teams' players for a match, not just Liverpool's;
    which `side` ('h'/'a') is Liverpool's own is read off `matches`'
    `venue` column (Home -> 'h', Away -> 'a')."""
    covered = matches[matches["understat_match_id"].notna()].copy()

    liverpool_side = covered["venue"].map({"Home": "h", "Away": "a"})
    match_side = covered[["understat_match_id"]].assign(side=liverpool_side.values)
    liverpool_rosters = rosters.merge(match_side, on=["understat_match_id", "side"])

    played_match_ids = set(
        liverpool_rosters.loc[
            (liverpool_rosters["player_id"] == player_id) & (liverpool_rosters["minutes"] > 0),
            "understat_match_id",
        ]
    )
    player_minutes = liverpool_rosters.loc[
        liverpool_rosters["player_id"] == player_id, "minutes"
    ].sum()

    with_player = covered[covered["understat_match_id"].isin(played_match_ids)]
    without_player = covered[~covered["understat_match_id"].isin(played_match_ids)]

    with_mean = with_player[metric].mean() if not with_player.empty else math.nan
    without_mean = without_player[metric].mean() if not without_player.empty else math.nan

    threshold = display_threshold(len(covered))

    return {
        "metric": metric,
        "with_n": len(with_player),
        "without_n": len(without_player),
        "with_player_mean": with_mean,
        "without_player_mean": without_mean,
        "difference": with_mean - without_mean,
        "player_minutes": float(player_minutes),
        "display_threshold": threshold,
        "below_threshold": bool(player_minutes < threshold),
    }


def _played_for_liverpool(player_id, matches, rosters):
    """The understat_match_ids of the league matches he played for Liverpool."""
    covered = matches[matches["understat_match_id"].notna()]
    sides = covered[["understat_match_id"]].assign(side=liverpool_side(covered["venue"]).values)
    liverpool_rosters = rosters.merge(sides, on=["understat_match_id", "side"])
    appeared = (liverpool_rosters["player_id"] == player_id) & (liverpool_rosters["minutes"] > 0)
    return set(liverpool_rosters.loc[appeared, "understat_match_id"])


def onoff_summary(player_id, matches, rosters, min_matches, manager=None, season=None):
    """Raw on/off for every panel metric over the player's Liverpool career:
    from his first appearance to his last, across managers. Matches before
    he arrived or after he left never count as 'without him'. `manager` and
    `season` narrow the window. Returns how many 'without him' matches came
    from each season, so a group concentrated in one odd season is visible
    (33 of van Dijk's 47 come from 2020-21)."""
    played = _played_for_liverpool(player_id, matches, rosters)
    if not played:
        raise NotFound(f"no Liverpool league appearances for player {player_id!r}")

    # His Liverpool career: from his first appearance to his last.
    dates = pd.to_datetime(matches["date"])
    played_dates = dates[matches["understat_match_id"].isin(played)]
    first, last = played_dates.min(), played_dates.max()
    window = matches[(dates >= first) & (dates <= last)]
    if manager is not None:
        window = window[window["manager"] == manager]
    if season is not None:
        window = window[window["season"].map(season_start_year) == season]

    results = [raw_onoff(player_id, window, rosters, metric) for metric in ONOFF_METRICS]
    with_n = results[0]["with_n"]        # the same two groups for every metric
    without_n = results[0]["without_n"]

    # Which seasons the "without him" matches come from.
    covered = window[window["understat_match_id"].notna()]
    without = covered[~covered["understat_match_id"].isin(played)]
    without_by_season = {}
    for season_text in without["season"]:
        year = season_start_year(season_text)
        without_by_season[year] = without_by_season.get(year, 0) + 1

    too_few_matches = with_n < min_matches or without_n < min_matches
    too_few_minutes = results[0]["below_threshold"]

    return {
        "player_id": player_id,
        "first_appearance": first.date(),
        "last_appearance": last.date(),
        "manager": manager,
        "season": season,
        "with_matches": with_n,
        "without_matches": without_n,
        "without_by_season": dict(sorted(without_by_season.items())),
        "below_threshold": too_few_matches or too_few_minutes,
        "metrics": pd.DataFrame(results)[["metric", "with_player_mean", "without_player_mean", "difference"]],
    }
