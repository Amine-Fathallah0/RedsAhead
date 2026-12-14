# backend/tests/test_analysis_era_comparison.py
import numpy as np
import pandas as pd
import pytest

from backend.analysis.era import era_comparison
from backend.analysis.errors import InvalidChoice

PL, UCL = "Premier League", "Champions Lg"


def _era_matches(klopp, slot, iraola=(), competition=PL, start="2020-01-04"):
    rows = []
    day = pd.Timestamp(start)
    for manager, values in (("Klopp", klopp), ("Slot", slot), ("Iraola", iraola)):
        for value in values:
            rows.append({"date": day, "manager": manager, "competition": competition,
                         "xg": value, "possession": 60.0})
            day += pd.Timedelta(days=7)
    return pd.DataFrame(rows)


def _standard():
    return _era_matches(klopp=[1.0, 3.0] * 6, slot=[1.0, 1.2] * 6, iraola=[2.0] * 3)


def test_an_unknown_metric_or_competition_is_rejected():
    with pytest.raises(InvalidChoice):
        era_comparison(_standard(), "goals_scored_by_keeper", min_matches=10)
    with pytest.raises(InvalidChoice):
        era_comparison(_standard(), "xg", min_matches=10, competition="La Liga")


def test_each_manager_gets_a_mean_a_sample_size_and_a_threshold_flag_in_era_order():
    result = era_comparison(_standard(), "xg", min_matches=10, rng=np.random.default_rng(0))

    managers = result["managers"]
    assert [m["manager"] for m in managers] == ["Klopp", "Slot", "Iraola"]
    klopp, slot, iraola = managers
    assert klopp["mean"] == pytest.approx(2.0)
    assert klopp["n"] == 12
    assert klopp["ci_low"] <= 2.0 <= klopp["ci_high"]
    assert not klopp["below_threshold"]
    assert iraola["n"] == 3
    assert iraola["below_threshold"]


def test_pairs_are_only_compared_when_both_eras_clear_the_threshold():
    result = era_comparison(_standard(), "xg", min_matches=10, rng=np.random.default_rng(0))

    pairs = {(p["manager_a"], p["manager_b"]): p for p in result["pairs"]}
    assert pairs[("Klopp", "Slot")]["difference"] == pytest.approx(0.9)
    assert 0.0 < pairs[("Klopp", "Slot")]["p_value"] <= 1.0
    assert pairs[("Klopp", "Iraola")]["p_value"] is None
    assert pairs[("Slot", "Iraola")]["difference"] is None


def test_only_the_chosen_competition_counts():
    league = _standard()
    european = _era_matches(klopp=[10.0] * 4, slot=[], competition=UCL, start="2030-01-01")
    matches = pd.concat([league, european], ignore_index=True)

    result = era_comparison(matches, "xg", min_matches=10, rng=np.random.default_rng(0))

    assert result["managers"][0]["mean"] == pytest.approx(2.0)  # the European 10.0s never blend in


def test_a_manager_with_no_data_in_that_competition_is_not_available():
    league = _standard()
    european = _era_matches(klopp=[], slot=[55.0] * 2, competition=UCL, start="2030-01-01")
    european["possession"] = 55.0
    matches = pd.concat([league, european], ignore_index=True)

    result = era_comparison(matches, "possession", min_matches=1, competition=UCL,
                            rng=np.random.default_rng(0))

    klopp = result["managers"][0]
    assert klopp["available"] is False
    assert klopp["n"] == 0
    assert klopp["mean"] is None
    assert all(p["p_value"] is None for p in result["pairs"] if "Klopp" in (p["manager_a"], p["manager_b"]))


def test_a_seeded_generator_gives_the_same_answer_twice():
    first = era_comparison(_standard(), "xg", min_matches=10, rng=np.random.default_rng(7))
    second = era_comparison(_standard(), "xg", min_matches=10, rng=np.random.default_rng(7))

    assert first == second
