# backend/analysis/match_detail.py
"""One match in detail, for the Match Diagnosis view: the xG timeline, the
shot map and the lineup. Every function finds the match by date and returns
'not available' for a match Understat doesn't cover."""

import pandas as pd

from backend.analysis.conventions import LIVERPOOL, covered_match, team_names

GOAL_COLUMNS = ["team", "minute", "player", "own_goal"]
SHOT_MAP_COLUMNS = ["team", "minute", "player", "assister", "situation", "shot_type", "result", "xg", "x", "y"]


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
