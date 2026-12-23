# backend/tests/test_analysis_match_diagnosis.py
import pandas as pd
import pytest

from backend.analysis.conventions import NOT_COVERED_REASON
from backend.analysis.diagnosis import NO_BASELINE_REASON, match_diagnosis
from backend.analysis.errors import NotFound

DIAGNOSED = pd.Timestamp("2025-02-08")   # the sixth league match below
CUP_DATE = pd.Timestamp("2025-02-12")

# Five baseline matches with a little spread in every column:
# ppda and deep_allowed have mean 10 / 5 and sample std 0.7071;
# xga has mean 1.0 and sample std 0.07071.
BASELINE = [
    # xg,  ppda, deep, xga, deep_allowed
    (1.4, 9.0, 7, 0.9, 4),
    (1.5, 10.0, 8, 1.0, 5),
    (1.6, 11.0, 9, 1.1, 6),
    (1.5, 10.0, 8, 1.0, 5),
    (1.5, 10.0, 8, 1.0, 5),
]


def _matches(diagnosed):
    rows = []
    for i, (xg, ppda, deep, xga, deep_allowed) in enumerate(BASELINE + [diagnosed]):
        rows.append({
            "date": pd.Timestamp("2025-01-04") + pd.Timedelta(days=7 * i), "manager": "Slot",
            "understat_match_id": str(100 + i), "opponent": f"Opponent {i}",
            "competition": "Premier League", "venue": "Home", "result": "W",
            "goals_for": 2, "goals_against": 0, "formation": "4-2-3-1", "opp_formation": "4-4-2",
            "xg": xg, "ppda": ppda, "deep": deep, "xga": xga, "deep_allowed": deep_allowed,
        })
    rows.append({
        "date": CUP_DATE, "manager": "Slot", "understat_match_id": None, "opponent": "Cup Opponent",
        "competition": "FA Cup", "venue": "Home", "result": "W", "goals_for": 3, "goals_against": 0,
        "formation": "4-3-3", "opp_formation": "5-4-1",
        "xg": float("nan"), "ppda": float("nan"), "deep": float("nan"),
        "xga": float("nan"), "deep_allowed": float("nan"),
    })
    return pd.DataFrame(rows)


def test_a_press_that_dropped_off_is_flagged():
    result = match_diagnosis(_matches((1.5, 12.0, 8, 1.0, 5)), DIAGNOSED, flag_z=2.0)

    assert result["available"] is True
    assert result["press_dropped_off"] is True       # ppda z = 2 / 0.7071 = 2.83
    assert result["structure_likely_broke"] is False


def test_a_structure_that_broke_is_flagged_by_deep_completions_allowed():
    result = match_diagnosis(_matches((1.5, 10.0, 8, 1.0, 7)), DIAGNOSED, flag_z=2.0)

    assert result["structure_likely_broke"] is True
    assert result["press_dropped_off"] is False


def test_a_structure_that_broke_is_flagged_by_xg_against():
    result = match_diagnosis(_matches((1.5, 10.0, 8, 1.2, 5)), DIAGNOSED, flag_z=2.0)

    assert result["structure_likely_broke"] is True


def test_flags_only_fire_in_the_bad_direction():
    # Pressing much harder, conceding less: unusual, but not a warning.
    result = match_diagnosis(_matches((1.5, 8.0, 8, 0.8, 3)), DIAGNOSED, flag_z=2.0)

    assert result["press_dropped_off"] is False
    assert result["structure_likely_broke"] is False


def test_the_cut_off_is_the_callers_choice():
    result = match_diagnosis(_matches((1.5, 12.0, 8, 1.0, 5)), DIAGNOSED, flag_z=3.0)

    assert result["press_dropped_off"] is False  # 2.83 < 3.0


def test_metrics_carry_value_baseline_and_z_largest_deviation_first():
    result = match_diagnosis(_matches((1.5, 12.0, 8, 1.0, 5)), DIAGNOSED, flag_z=2.0)

    first = result["metrics"][0]
    assert first["metric"] == "ppda"
    assert first["value"] == pytest.approx(12.0)
    assert first["baseline_mean"] == pytest.approx(10.0)
    assert first["z"] == pytest.approx(2.828, rel=1e-3)
    assert {m["metric"] for m in result["metrics"]} == {"xg", "ppda", "deep", "xga", "deep_allowed"}
    assert result["baseline_matches"] == 5
    assert result["match"]["opponent"] == "Opponent 5"


def test_a_cup_match_is_not_available_and_says_why():
    result = match_diagnosis(_matches((1.5, 10.0, 8, 1.0, 5)), CUP_DATE, flag_z=2.0)

    assert result["available"] is False
    assert result["reason"] == NOT_COVERED_REASON
    assert result["match"]["competition"] == "FA Cup"


def test_an_early_match_without_a_baseline_is_not_available():
    result = match_diagnosis(_matches((1.5, 10.0, 8, 1.0, 5)), "2025-01-18", flag_z=2.0)

    assert result["available"] is False
    assert result["reason"] == NO_BASELINE_REASON


def test_an_unknown_date_raises_not_found():
    with pytest.raises(NotFound):
        match_diagnosis(_matches((1.5, 10.0, 8, 1.0, 5)), "2025-06-01", flag_z=2.0)
