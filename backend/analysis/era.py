"""Comparing managers' eras: not just raw averages, but how confident we
can be they're actually different and not sampling noise."""

from itertools import combinations

import numpy as np
import pandas as pd

from backend.analysis.conventions import COMPETITIONS, PREMIER_LEAGUE
from backend.analysis.errors import InvalidChoice

ERA_METRICS = (
    "xg", "xga", "npxg", "npxga", "ppda", "ppda_allowed", "deep", "deep_allowed",  # Understat, league only
    "possession",                                                                   # FBref
)

DEFAULT_RESAMPLES = 2000
DEFAULT_CONFIDENCE = 0.95


def _era_values(matches: pd.DataFrame, metric: str, manager: str) -> np.ndarray:
    """Every non-missing value of `metric` for that manager's era. Cup and
    European matches have no Understat stats (NaN), the same issue Task 7
    found - dropped here before anything is computed, not after."""
    values = matches.loc[matches["manager"] == manager, metric].dropna().to_numpy(dtype=float)
    if len(values) == 0:
        raise ValueError(f"no {metric!r} data for {manager!r}")
    return values


def era_means(matches: pd.DataFrame, metric: str, manager: str) -> float:
    return float(_era_values(matches, metric, manager).mean())


def bootstrap_ci(
    matches: pd.DataFrame,
    metric: str,
    manager: str,
    n_resamples: int = DEFAULT_RESAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
    rng: np.random.Generator | None = None,
) -> tuple[float, float]:
    """A confidence interval for the era's mean, built by resampling the
    era's own matches with replacement rather than assuming a shape for
    the underlying distribution."""
    rng = rng if rng is not None else np.random.default_rng()
    values = _era_values(matches, metric, manager)

    resampled_means = np.array([
        rng.choice(values, size=len(values), replace=True).mean() for _ in range(n_resamples)
    ])
    alpha = (1 - confidence) / 2
    low, high = np.quantile(resampled_means, [alpha, 1 - alpha])
    return float(low), float(high)


def permutation_test(
    matches: pd.DataFrame,
    metric: str,
    manager_a: str,
    manager_b: str,
    n_permutations: int = DEFAULT_RESAMPLES,
    rng: np.random.Generator | None = None,
) -> float:
    """A two-sided p-value for whether the two eras' means genuinely
    differ. Pools both eras' values, repeatedly reshuffles who "belongs"
    to which era, and asks how often a reshuffle produces a difference at
    least as large as the one actually observed - if real labels aren't
    special, most reshuffles should look similar to the real split."""
    values_a = _era_values(matches, metric, manager_a)
    values_b = _era_values(matches, metric, manager_b)
    rng = rng if rng is not None else np.random.default_rng()

    observed = abs(values_a.mean() - values_b.mean())
    pooled = np.concatenate([values_a, values_b])
    split_point = len(values_a)

    at_least_as_extreme = 0
    for _ in range(n_permutations):
        shuffled = rng.permutation(pooled)
        permuted_diff = abs(shuffled[:split_point].mean() - shuffled[split_point:].mean())
        if permuted_diff >= observed:
            at_least_as_extreme += 1

    # +1 on both sides: the observed split is itself one possible permutation,
    # and this avoids ever reporting an impossible p-value of exactly 0.
    return (at_least_as_extreme + 1) / (n_permutations + 1)


def era_comparison(
    matches: pd.DataFrame,
    metric: str,
    min_matches: int,
    competition: str = PREMIER_LEAGUE,
    rng: np.random.Generator | None = None,
) -> dict:
    """Every manager's mean, interval and sample size for one metric in one
    competition, plus a p-value for each pair of managers. Competitions are
    never blended: Champions League possession runs about 7 points below
    the league, so a blended mean would partly measure how many European
    nights an era had. A pair is only compared when both eras clear
    `min_matches`; a manager with no data at all is 'not available'."""
    if metric not in ERA_METRICS:
        raise InvalidChoice(f"unknown metric {metric!r}; choose one of {', '.join(ERA_METRICS)}")
    if competition not in COMPETITIONS:
        raise InvalidChoice(f"unknown competition {competition!r}; choose one of {', '.join(COMPETITIONS)}")
    rng = rng if rng is not None else np.random.default_rng()

    managers = list(dict.fromkeys(matches.sort_values("date")["manager"]))  # era order
    in_competition = matches[matches["competition"] == competition]

    summaries = {}
    for manager in managers:
        n = int(in_competition.loc[in_competition["manager"] == manager, metric].notna().sum())
        if n == 0:
            summaries[manager] = {
                "manager": manager, "n": 0, "available": False,
                "mean": None, "ci_low": None, "ci_high": None, "below_threshold": True,
            }
            continue
        low, high = bootstrap_ci(in_competition, metric, manager, rng=rng)
        summaries[manager] = {
            "manager": manager, "n": n, "available": True,
            "mean": era_means(in_competition, metric, manager),
            "ci_low": low, "ci_high": high, "below_threshold": n < min_matches,
        }

    pairs = []
    for a, b in combinations(managers, 2):
        first, second = summaries[a], summaries[b]
        comparable = (
            first["available"] and second["available"]
            and not first["below_threshold"] and not second["below_threshold"]
        )
        pairs.append({
            "manager_a": a,
            "manager_b": b,
            "difference": first["mean"] - second["mean"] if comparable else None,
            "p_value": permutation_test(in_competition, metric, a, b, rng=rng) if comparable else None,
        })

    return {
        "metric": metric,
        "competition": competition,
        "managers": [summaries[manager] for manager in managers],
        "pairs": pairs,
    }
