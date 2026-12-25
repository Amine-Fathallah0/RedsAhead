# backend/analysis/meta.py
"""The lists behind the dashboard's pickers: seasons, a season's matches,
and a season's Liverpool squad."""

import pandas as pd

from backend.analysis.conventions import includes_liverpool, season_start_year
from backend.analysis.errors import NotFound
from backend.analysis.scouting import primary_position

MATCH_LIST_COLUMNS = ["date", "opponent", "competition", "venue", "result",
                      "goals_for", "goals_against", "manager", "has_understat_data"]


def _season_label(year):
    """2025 -> '2025-26'."""
    return f"{year}-{(year + 1) % 100:02d}"


def season_list(matches):
    """Every season with its label ('2025-26') and its managers, in the
    order they managed it."""
    by_date = matches.assign(date=pd.to_datetime(matches["date"])).sort_values("date")
    by_date["season_year"] = by_date["season"].map(season_start_year)

    rows = []
    for year, season_matches in by_date.groupby("season_year"):
        managers = list(dict.fromkeys(season_matches["manager"]))  # each manager once, first one first
        rows.append({"season": int(year), "label": _season_label(int(year)), "managers": managers})
    return pd.DataFrame(rows)


def match_list(matches, season):
    """One season's matches by date, all competitions, marking which ones
    have Understat data (and so a diagnosis)."""
    in_season = matches[matches["season"].map(season_start_year) == season].copy()
    if in_season.empty:
        raise NotFound(f"no matches in season {season}")
    in_season["date"] = pd.to_datetime(in_season["date"])
    in_season["has_understat_data"] = in_season["understat_match_id"].notna()
    return in_season.sort_values("date")[MATCH_LIST_COLUMNS].reset_index(drop=True)


def squad(player_seasons, season):
    """Liverpool's players that season (mid-season arrivals included), most
    minutes first."""
    is_ours = player_seasons["team"].map(includes_liverpool)
    in_season = player_seasons[(player_seasons["season"] == season) & is_ours].copy()
    if in_season.empty:
        raise NotFound(f"no Liverpool players in season {season}")
    in_season["position"] = in_season["position"].map(primary_position)
    in_season = in_season.sort_values("minutes", ascending=False, kind="stable")
    return in_season[["player_id", "player", "position", "minutes"]].reset_index(drop=True)
