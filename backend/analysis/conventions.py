# backend/analysis/conventions.py
"""Shared vocabulary for the analysis layer: club and competition names as
they appear in the data, how seasons are written, and how one Liverpool
match is looked up by its date."""

import pandas as pd

from backend.analysis.errors import NotFound

LIVERPOOL = "Liverpool"
PREMIER_LEAGUE = "Premier League"
CHAMPIONS_LEAGUE = "Champions Lg"  # FBref's own abbreviation
COMPETITIONS = (PREMIER_LEAGUE, CHAMPIONS_LEAGUE)

NOT_COVERED_REASON = (
    "Understat covers Premier League matches only, so there is no match-level data for this one."
)


def season_start_year(season: str) -> int:
    """'2025-2026' -> 2025. The matches table writes seasons as text and the
    player tables use the start year; everything outside the model layer
    uses the start year."""
    return int(season[:4])


def liverpool_side(venue: pd.Series) -> pd.Series:
    """Understat's 'h'/'a' for Liverpool, from FBref's venue column. A
    neutral venue (a cup final) has no Understat data, so it maps to NaN."""
    return venue.map({"Home": "h", "Away": "a"})


def includes_liverpool(team: str) -> bool:
    """Understat writes a player who moved mid-season as 'Southampton,Liverpool'."""
    return LIVERPOOL in team.split(",")


def find_match(matches: pd.DataFrame, date) -> pd.Series:
    """Liverpool's match on `date` (never more than one: checked across all
    510 matches). Raises NotFound when there is none."""
    on_date = matches[pd.to_datetime(matches["date"]) == pd.Timestamp(date)]
    if on_date.empty:
        raise NotFound(f"no Liverpool match on {date}")
    return on_date.iloc[0]


def covered_match(matches: pd.DataFrame, date) -> tuple[pd.Series, dict | None]:
    """The match on `date`, plus a ready "not available" result when
    Understat has no data for it (anything but a league match)."""
    match = find_match(matches, date)
    if pd.isna(match["understat_match_id"]):
        return match, {"available": False, "reason": NOT_COVERED_REASON}
    return match, None


def team_names(match: pd.Series) -> dict[str, str]:
    """Understat side ('h'/'a') -> team name, so no caller has to remember
    which side Liverpool were on."""
    liverpool = "h" if match["venue"] == "Home" else "a"
    other = "a" if liverpool == "h" else "h"
    return {liverpool: LIVERPOOL, other: match["opponent"]}


def _text_or_none(value):
    return None if pd.isna(value) else str(value)


def match_summary(match: pd.Series) -> dict:
    """The facts about one match a panel shows next to its numbers."""
    return {
        "date": pd.Timestamp(match["date"]).date(),
        "opponent": match["opponent"],
        "competition": match["competition"],
        "venue": match["venue"],
        "result": match["result"],
        "goals_for": int(match["goals_for"]),
        "goals_against": int(match["goals_against"]),
        "formation": _text_or_none(match["formation"]),
        "opp_formation": _text_or_none(match["opp_formation"]),
        "manager": match["manager"],
    }
