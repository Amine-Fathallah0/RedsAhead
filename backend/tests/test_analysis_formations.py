# backend/tests/test_analysis_formations.py
import pandas as pd
import pytest

from backend.analysis.formations import (
    BACK_FOUR,
    BACK_THREE_OR_FIVE,
    OTHER,
    UNKNOWN,
    formation_family,
    formation_usage,
)


def test_formation_family_groups_by_the_back_line():
    assert formation_family("4-3-3") == BACK_FOUR
    assert formation_family("4-4-2◆") == BACK_FOUR  # the diamond is still a back four
    assert formation_family("3-5-2") == BACK_THREE_OR_FIVE
    assert formation_family("5-4-1") == BACK_THREE_OR_FIVE


def test_formation_family_marks_a_missing_formation_as_unknown():
    assert formation_family(None) == UNKNOWN
    assert formation_family(float("nan")) == UNKNOWN
    assert formation_family("") == UNKNOWN


def test_formation_family_does_not_guess_at_anything_else():
    assert formation_family("2-3-5") == OTHER


def _usage_matches(rows):
    return pd.DataFrame(rows, columns=["manager", "formation"])


def test_formation_usage_counts_each_managers_formations_and_their_share():
    matches = _usage_matches([
        ("Klopp", "4-3-3"), ("Klopp", "4-3-3"), ("Klopp", "4-2-3-1"),
        ("Slot", "4-2-3-1"),
    ])

    usage = formation_usage(matches)

    klopp = usage[usage["manager"] == "Klopp"].set_index("formation")
    assert klopp.loc["4-3-3", "matches"] == 2
    assert klopp.loc["4-3-3", "share"] == pytest.approx(2 / 3)
    assert klopp.loc["4-2-3-1", "share"] == pytest.approx(1 / 3)
    assert usage[usage["manager"] == "Slot"].iloc[0]["share"] == pytest.approx(1.0)


def test_formation_usage_keeps_a_missing_formation_as_unknown():
    matches = _usage_matches([("Klopp", "4-3-3"), ("Klopp", None)])

    usage = formation_usage(matches)

    assert set(usage["formation"]) == {"4-3-3", UNKNOWN}
    assert usage["matches"].sum() == 2  # nothing dropped


def test_formation_usage_lists_each_managers_most_used_formation_first():
    matches = _usage_matches([("Klopp", "4-2-3-1"), ("Klopp", "4-3-3"), ("Klopp", "4-3-3")])

    usage = formation_usage(matches)

    assert usage.iloc[0]["formation"] == "4-3-3"
