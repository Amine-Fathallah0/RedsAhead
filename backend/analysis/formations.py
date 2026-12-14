import pandas as pd
BACK_FOUR = "back four"
BACK_THREE_OR_FIVE = "back three/five"
OTHER="other"
UNKNOWN="unknown"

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
