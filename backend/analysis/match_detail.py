# backend/analysis/match_detail.py
"""One match in detail, for the Match Diagnosis view: the xG timeline, the
shot map and the lineup. Every function finds the match by date and returns
'not available' for a match Understat doesn't cover."""

import pandas as pd

from backend.analysis.conventions import LIVERPOOL, covered_match, team_names
from backend.analysis.lineup import entry_minute

GOAL_COLUMNS = ["team", "minute", "player", "own_goal"]
SHOT_MAP_COLUMNS = ["team", "minute", "player", "assister", "situation", "shot_type", "result", "xg", "x", "y"]
LINEUP_COLUMNS = ["team", "player_id", "player", "position", "role", "minutes",
                  "entry_minute", "exit_minute", "yellow_card", "red_card"]
ROLE_ORDER = {"started": 0, "substitute": 1, "unused": 2}


def _match_shots(shots, match):
    """This match's shots only, in minute order."""
    match_shots = shots[shots["understat_match_id"] == match["understat_match_id"]]
    return match_shots.sort_values("minute", kind="stable")


def _other_side(side):
    if side == "h":
        return "a"
    return "h"


def xg_timeline(matches, shots, date):
    """Cumulative xG for both teams, shot by shot, each starting at 0, with
    goals marked. An own goal is filed under the side of the player who
    scored it and counts for the other team (the Task 5 rule). Returns
    Understat's match xG too: summed shot xG can differ from it slightly."""
    match, unavailable = covered_match(matches, date)
    if unavailable:
        return unavailable
    names = team_names(match)
    match_shots = _match_shots(shots, match)

    # One line per team: start at 0, then add each shot's xG as it happens.
    points = []
    for side, team in names.items():
        points.append({"team": team, "minute": 0, "cumulative_xg": 0.0})
        running_xg = 0.0
        team_shots = match_shots[match_shots["side"] == side]
        for minute, xg in zip(team_shots["minute"], team_shots["xg"]):
            running_xg += xg
            points.append({"team": team, "minute": int(minute), "cumulative_xg": running_xg})

    goals = []
    for _, shot in match_shots.iterrows():
        if shot["result"] == "Goal":
            counts_for = shot["side"]
        elif shot["result"] == "OwnGoal":
            counts_for = _other_side(shot["side"])
        else:
            continue
        goals.append({
            "team": names[counts_for],
            "minute": int(shot["minute"]),
            "player": shot["player"],
            "own_goal": shot["result"] == "OwnGoal",
        })

    shot_xg = {}
    for side, team in names.items():
        shot_xg[team] = float(match_shots.loc[match_shots["side"] == side, "xg"].sum())

    return {
        "available": True,
        "points": pd.DataFrame(points),
        "goals": pd.DataFrame(goals, columns=GOAL_COLUMNS),
        "shot_xg": shot_xg,
        "match_xg": {LIVERPOOL: float(match["xg"]), match["opponent"]: float(match["xga"])},
    }


def shot_map(matches, shots, date):
    """One row per shot of the match. Understat's x and y are fractions of
    the pitch's length and width from the shooting team's point of view,
    attacking towards x = 1, so the frontend only has to draw the dots."""
    match, unavailable = covered_match(matches, date)
    if unavailable:
        return unavailable
    match_shots = _match_shots(shots, match).copy()
    match_shots["team"] = match_shots["side"].map(team_names(match))
    return {"available": True, "shots": match_shots[SHOT_MAP_COLUMNS].reset_index(drop=True)}


def _role(player):
    if pd.notna(player["roster_out"]):  # he replaced someone
        return "substitute"
    if player["minutes"] > 0:
        return "started"
    return "unused"


def match_lineup(matches, rosters, date):
    """Both teams' players: role, minutes, and the minutes they came on and
    went off. The entry minute walks substitution chains back to a starter
    (lineup.entry_minute); the exit minute is only set for a player who was
    substituted or sent off."""
    match, unavailable = covered_match(matches, date)
    if unavailable:
        return unavailable
    names = team_names(match)
    match_rosters = rosters[rosters["understat_match_id"] == match["understat_match_id"]]

    rows = []
    for _, player in match_rosters.iterrows():
        role = _role(player)
        minutes = int(player["minutes"])

        if role == "unused":
            entered = None
        else:
            entered = int(entry_minute(match_rosters, player["roster_id"]))

        was_replaced = pd.notna(player["roster_in"])
        sent_off = player["red_card"] > 0
        if entered is not None and (was_replaced or sent_off):
            left = entered + minutes
        else:
            left = None  # played to the end, or never came on

        team = names[player["side"]]
        rows.append({
            "team": team,
            "player_id": player["player_id"],
            "player": player["player"],
            "position": player["position"],
            "role": role,
            "minutes": minutes,
            "entry_minute": entered,
            "exit_minute": left,
            "yellow_card": int(player["yellow_card"]),
            "red_card": int(player["red_card"]),
            # Only used for sorting: Liverpool first, then starters, subs, unused.
            "is_opponent": team != LIVERPOOL,
            "role_order": ROLE_ORDER[role],
            "position_order": player["position_order"],
        })

    lineup = pd.DataFrame(rows).sort_values(["is_opponent", "role_order", "position_order"], kind="stable")
    return {"available": True, "players": lineup[LINEUP_COLUMNS].reset_index(drop=True)}
