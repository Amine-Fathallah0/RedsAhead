"""Match diagnosis: how unusual was one match, compared to Liverpool's own
recent form under the same manager - not compared across eras, since a
different manager's tactics make a different baseline normal."""

import math

import pandas as pd

from backend.analysis.conventions import covered_match, match_summary

BASELINE_MATCHES = 10
MIN_BASELINE_MATCHES = 5
DIAGNOSIS_COLUMNS = ["xg", "ppda", "deep", "xga", "deep_allowed"]

DIAGNOSIS_LABEL = (
    "A proxy, not a proven cause: these numbers show what changed against this "
    "manager's recent matches, not whether it was a mistake."
)
NO_BASELINE_REASON = (
    f"Fewer than {MIN_BASELINE_MATCHES} earlier league matches under this manager to compare against."
)


def _match_on(matches: pd.DataFrame, date) -> pd.Series:
    cutoff = pd.Timestamp(date)
    todays = matches[pd.to_datetime(matches["date"]) == cutoff]
    if todays.empty:
        raise ValueError(f"no match on {date}")
    return todays.iloc[0]


def era_baseline(matches: pd.DataFrame, date) -> pd.DataFrame | None:
    """The last 10 matches strictly before `date`, under the same manager
    as the match on `date` itself - never a different era, no matter how
    recent. None if fewer than 5 such matches exist yet.

    Cup and European rows have no Understat stats at all (xg/ppda/deep
    are all NaN - Understat covers the Premier League only), so they're
    excluded before windowing. Including them wouldn't just add noise:
    pandas' mean/std silently skip NaN, so a window that looks like 10
    matches could rest on far fewer real data points than the minimum-5
    check believes it counted."""
    match = _match_on(matches, date)
    cutoff = pd.Timestamp(date)
    dates = pd.to_datetime(matches["date"])
    has_stats = matches[DIAGNOSIS_COLUMNS].notna().all(axis=1)
    same_era = matches[has_stats & (matches["manager"] == match["manager"]) & (dates < cutoff)].copy()
    same_era["_sort_date"] = dates[same_era.index]
    same_era = same_era.sort_values("_sort_date").tail(BASELINE_MATCHES).drop(columns="_sort_date")

    if len(same_era) < MIN_BASELINE_MATCHES:
        return None
    return same_era


def z_scores(matches: pd.DataFrame, date) -> pd.Series | None:
    """How many standard deviations the match on `date` sits from its era
    baseline, for every column in DIAGNOSIS_COLUMNS - ranked by the size of
    the deviation, largest first, regardless of direction. None if there
    isn't yet a baseline to compare against."""
    baseline = era_baseline(matches, date)
    if baseline is None:
        return None
    match = _match_on(matches, date)

    scores = {}
    for column in DIAGNOSIS_COLUMNS:
        mean = baseline[column].mean()
        std = baseline[column].std()  # sample std (ddof=1): the baseline is a sample of the era, not the whole of it
        scores[column] = (match[column] - mean) / std if std > 0 else math.nan

    result = pd.Series(scores)
    return result.reindex(result.abs().sort_values(ascending=False).index)


def match_diagnosis(matches: pd.DataFrame, date, flag_z: float) -> dict:
    """Everything the diagnosis panel shows for one match: how far each
    metric sits from the era baseline, and two flags raised only in the bad
    direction - 'press dropped off' (PPDA up: more opponent passes per
    defensive action) and 'structure likely broke' (deep completions
    allowed or xG against up). A proxy, not a proven cause: Liverpool
    sitting deep on purpose while 2-0 up also raises the press flag."""
    match, unavailable = covered_match(matches, date)
    summary = {"match": match_summary(match)}
    if unavailable:
        return {**summary, **unavailable}

    baseline = era_baseline(matches, date)
    if baseline is None:
        return {**summary, "available": False, "reason": NO_BASELINE_REASON}

    scores = z_scores(matches, date)
    metrics = [
        {
            "metric": column,
            "value": float(match[column]),
            "baseline_mean": float(baseline[column].mean()),
            "z": None if math.isnan(z) else float(z),
        }
        for column, z in scores.items()
    ]

    def worse_by_at_least_cut_off(column: str) -> bool:
        z = scores[column]
        return bool(not math.isnan(z) and z >= flag_z)

    return {
        **summary,
        "available": True,
        "baseline_matches": len(baseline),
        "metrics": metrics,
        "press_dropped_off": worse_by_at_least_cut_off("ppda"),
        "structure_likely_broke": worse_by_at_least_cut_off("deep_allowed") or worse_by_at_least_cut_off("xga"),
    }
