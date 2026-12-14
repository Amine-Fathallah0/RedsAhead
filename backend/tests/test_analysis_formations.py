# backend/tests/test_analysis_formations.py
import pandas as pd
import pytest

from backend.analysis.errors import InvalidChoice
from backend.analysis.formations import (
    BACK_FOUR,
    BACK_THREE_OR_FIVE,
    OTHER,
    UNKNOWN,
    formation_family,
    formation_usage,
    opponent_formation_outcomes,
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


PL, UCL = "Premier League", "Champions Lg"
NAN = float("nan")


def _outcome_matches(rows):
    return pd.DataFrame(rows, columns=["manager", "competition", "opp_formation", "result", "xg", "xga"])


def _row(outcomes, **where):
    selected = outcomes
    for column, value in where.items():
        selected = selected[selected[column] == value]
    assert len(selected) == 1, f"expected one row for {where}, got {len(selected)}"
    return selected.iloc[0]


def test_family_rows_carry_points_and_xg_difference_per_match():
    matches = _outcome_matches([
        ("Klopp", PL, "4-4-2", "W", 2.0, 1.0),
        ("Klopp", PL, "4-3-3", "D", 1.0, 1.0),
        ("Klopp", PL, "3-5-2", "L", 0.5, 1.5),
    ])

    outcomes = opponent_formation_outcomes(matches, "family", min_matches=1)

    four = _row(outcomes, manager="Klopp", competition=PL, opponent_group=BACK_FOUR)
    assert four["matches"] == 2
    assert four["points_per_match"] == pytest.approx(2.0)   # (3 + 1) / 2
    assert four["xg_diff_per_match"] == pytest.approx(0.5)  # (1.0 + 0.0) / 2
    three = _row(outcomes, manager="Klopp", competition=PL, opponent_group=BACK_THREE_OR_FIVE)
    assert three["points_per_match"] == pytest.approx(0.0)
    assert three["xg_diff_per_match"] == pytest.approx(-1.0)


def test_the_champions_league_is_its_own_row_with_points_only():
    matches = _outcome_matches([
        ("Slot", PL, "4-4-2", "W", 2.0, 1.0),
        ("Slot", UCL, "4-4-2", "L", NAN, NAN),  # Understat has no xG for European matches
    ])

    outcomes = opponent_formation_outcomes(matches, "family", min_matches=1)

    league = _row(outcomes, competition=PL)
    european = _row(outcomes, competition=UCL)
    assert league["points_per_match"] == pytest.approx(3.0)  # not blended with the European loss
    assert european["points_per_match"] == pytest.approx(0.0)
    assert european["xg_matches"] == 0
    assert pd.isna(european["xg_diff_per_match"])


def test_domestic_cups_and_the_europa_league_are_left_out():
    matches = _outcome_matches([
        ("Klopp", PL, "4-4-2", "W", 2.0, 1.0),
        ("Klopp", "FA Cup", "4-4-2", "W", NAN, NAN),
        ("Klopp", "Europa Lg", "4-4-2", "W", NAN, NAN),
    ])

    outcomes = opponent_formation_outcomes(matches, "family", min_matches=1)

    assert set(outcomes["competition"]) == {PL}
    assert outcomes["matches"].sum() == 1


def test_small_groups_are_flagged_below_threshold():
    matches = _outcome_matches([
        ("Klopp", PL, "4-4-2", "W", 2.0, 1.0),
        ("Klopp", PL, "4-4-2", "D", 1.0, 1.0),
    ])

    small = opponent_formation_outcomes(matches, "family", min_matches=3).iloc[0]
    enough = opponent_formation_outcomes(matches, "family", min_matches=2).iloc[0]

    assert small["points_below_threshold"] and small["xg_below_threshold"]
    assert not enough["points_below_threshold"] and not enough["xg_below_threshold"]


def test_exact_grouping_keeps_the_formation_as_recorded():
    matches = _outcome_matches([
        ("Klopp", PL, "4-4-2", "W", 2.0, 1.0),
        ("Klopp", PL, "4-3-3", "W", 2.0, 1.0),
        ("Klopp", PL, None, "W", 2.0, 1.0),
    ])

    outcomes = opponent_formation_outcomes(matches, "exact", min_matches=1)

    assert set(outcomes["opponent_group"]) == {"4-4-2", "4-3-3", UNKNOWN}


def test_an_unknown_grouping_is_rejected():
    matches = _outcome_matches([("Klopp", PL, "4-4-2", "W", 2.0, 1.0)])

    with pytest.raises(InvalidChoice):
        opponent_formation_outcomes(matches, "shape", min_matches=1)
