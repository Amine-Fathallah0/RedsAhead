import pandas as pd

from backend.analysis.conventions import COMPETITIONS
from backend.analysis.errors import InvalidChoice

BACK_FOUR = "back four"
BACK_THREE_OR_FIVE = "back three/five"
OTHER="other"
UNKNOWN="unknown"

OPPONENT_LABEL = "Opponent strength is not controlled for: these are raw averages, not effects."

POINTS = {"W": 3, "D": 1, "L": 0}
OUTCOME_COLUMNS = [
    "manager", "competition", "opponent_group",
    "matches", "points_per_match", "points_below_threshold",
    "xg_matches", "xg_diff_per_match", "xg_below_threshold",
]

def formation_family(formation):
    if pd.isna(formation) or formation =="" :
        return UNKNOWN
    
    first=formation.split("-")
    if first[0]=='4':
        return BACK_FOUR
    if first[0]=='3' or first[0]=='5' :
        return BACK_THREE_OR_FIVE
    else:
        return OTHER

def formation_usage(matches):
    matchescpy=matches.copy()
    matchescpy["formation"]=matchescpy["formation"].fillna(UNKNOWN)
    managersformations=matchescpy.groupby(["manager","formation"]).size().rename("matches").reset_index()
    managersformations["share"] = managersformations["matches"] / managersformations.groupby("manager")["matches"].transform("sum")
    return managersformations.sort_values(["manager", "matches"], ascending=[True, False]).reset_index(drop=True)

def opponent_formation_outcomes(matches, grouping, min_matches):
    """Per manager, competition and opponent shape: points per match and xG
    difference per match, each with its own sample size. The Premier League
    and the Champions League are separate rows and never blended; domestic
    cups and the Europa League are left out, since weaker opponents would
    inflate points. FBref's `result` is the result before any shootout."""
    if grouping == "family":
        group = matches["opp_formation"].map(formation_family)
    elif grouping == "exact":
        group = matches["opp_formation"].fillna(UNKNOWN)
    else:
        raise InvalidChoice(f"unknown grouping {grouping!r}; choose 'family' or 'exact'")

    data = matches.assign(
        opponent_group=group,
        points=matches["result"].map(POINTS),
        xg_diff=matches["xg"] - matches["xga"],
    )
    data = data[data["competition"].isin(COMPETITIONS)]

    rows = []
    for (manager, competition, opponent_group), rows_in_group in data.groupby(
        ["manager", "competition", "opponent_group"]
    ):
        xg_diff = rows_in_group["xg_diff"].dropna()
        rows.append({
            "manager": manager,
            "competition": competition,
            "opponent_group": opponent_group,
            "matches": len(rows_in_group),
            "points_per_match": float(rows_in_group["points"].mean()),
            "points_below_threshold": len(rows_in_group) < min_matches,
            "xg_matches": len(xg_diff),
            "xg_diff_per_match": float(xg_diff.mean()) if len(xg_diff) else None,
            "xg_below_threshold": len(xg_diff) < min_matches,
        })
    return pd.DataFrame(rows, columns=OUTCOME_COLUMNS)
