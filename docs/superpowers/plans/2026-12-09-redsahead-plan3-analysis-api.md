# RedsAhead Plan 3: Analysis Gaps and API — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fill every gap Plan 2 left in the four dashboard views (Part A), then expose all four views through a FastAPI layer (Part B).

**Architecture:** Part A adds pure analysis functions (DataFrames in, DataFrames or dicts out; no config, database or network access), one per dashboard panel, plus two fixes to existing code. Part B adds `backend/api/`: a store that loads the tables once at startup, thin routes that each call one analysis function, Pydantic response models, and error handlers that turn `NotFound` into 404 and `InvalidChoice` into 422.

**Tech Stack:** Python 3.13 (venv `.Reds`), pandas, numpy, DuckDB, pytest; Part B adds FastAPI, uvicorn, and httpx2 (which FastAPI's test client needs).

**Verified:** every task's code in this plan was run in a scratch copy of the repo on 2026-12-09, and each "Expected" line below is that run's actual result.

**Spec:** [docs/superpowers/specs/2026-12-09-redsahead-plan3-analysis-api-design.md](../specs/2026-12-09-redsahead-plan3-analysis-api-design.md)

## Global Constraints

- Analysis functions never read `config/`, DuckDB or the network. Thresholds arrive as arguments.
- Thresholds come from `config/settings.yaml`: `min_matches: 10`, `min_minutes: 900`, `diagnosis_flag_z: 2.0`.
- Unknown match or player → `backend.analysis.errors.NotFound` (a `LookupError`). Unknown metric, unit, grouping or competition → `backend.analysis.errors.InvalidChoice` (a `ValueError`). The API maps only these two classes, to 404 and 422. Pydantic's `ValidationError` is also a `ValueError`, which is why the API must not map plain `ValueError`.
- Data that exists but isn't covered (e.g. diagnosis of a cup match) returns `{"available": False, "reason": ...}`, never an error.
- Seasons are identified by start year everywhere outside the model layer (2025 = 2025-26).
- Competitions are never blended. Premier League = `"Premier League"`, Champions League = `"Champions Lg"` (FBref's spelling).
- Every endpoint is `GET` under `/api/v1`.
- Run tests with `.Reds/Scripts/python -m pytest`. Real-data tests use the `integration` marker and are deselected by default and in CI.
- **Commits:** the user runs every `git commit`; Claude proposes the message and never pushes. Commit after every failing-test step and every passing step; push only after a passing step, since CI runs on each push. No `Co-Authored-By` trailers.
- **Branches:** Part A on `feat/plan3-analysis` (from `main`, after PR #5 `fix/refresh-current-season`); Part B on `feat/plan3-api` (from `main`, after the Part A pull request is merged).
- **Who writes what:** tasks marked **Written by: you** are the user's. Their reference solution sits in a collapsed block; open it only after your own attempt passes or gets stuck.

## File map

| File | Responsibility | Task |
|---|---|---|
| `backend/analysis/errors.py` | `NotFound`, `InvalidChoice` | 1 |
| `backend/analysis/conventions.py` | club/competition names, seasons, match lookup by date | 1 |
| `backend/analysis/formations.py` | formation families, usage, opponent-formation outcomes | 2, 3 |
| `backend/analysis/era.py` | + `era_comparison` | 4 |
| `backend/analysis/lineup.py` | own-goal fix in `reconstruct_score` | 5 |
| `backend/analysis/diagnosis.py` | + two columns, `match_diagnosis` | 6 |
| `backend/config.py`, `config/settings.yaml` | + `diagnosis_flag_z` | 6 |
| `backend/analysis/match_detail.py` | xG timeline, shot map, lineup for one match | 7, 8, 9 |
| `backend/analysis/profiles.py` | radar, players like him, lineup-effect status | 10 |
| `backend/analysis/onoff.py` | + `onoff_summary` | 11 |
| `backend/analysis/scouting.py` | + `unit_weaknesses`, `weakness_targets` | 12, 13 |
| `backend/analysis/meta.py` | season, match and squad lists for the pickers | 14 |
| `backend/api/store.py`, `cache.py`, `convert.py`, `deps.py`, `main.py` | API foundation | 16 |
| `backend/api/schemas.py` | response models, grown task by task | 16–21 |
| `backend/api/routes/*.py` | one router per view | 16–21 |

---

# Part A — analysis gaps (branch `feat/plan3-analysis`)

### Task 0: Start the branch and commit the spec

**Written by:** you (git only)

- [x] **Step 1: Bring `main` up to date and branch** (done 2026-12-09: `feat/plan3-analysis` from `main` after PR #5)

```bash
git checkout main
git pull
git checkout -b feat/plan3-analysis
```

- [x] **Step 2: Commit the spec** (done: `6b7f70a docs: add the Plan 3 design spec (analysis gaps and API)`)

- [ ] **Step 3: Commit the spec's alignment with this plan, then the plan itself**

```bash
git add docs/superpowers/specs/2026-12-09-redsahead-plan3-analysis-api-design.md
git commit -m "docs: align the Plan 3 spec with its implementation plan"
git add docs/superpowers/plans/2026-12-09-redsahead-plan3-analysis-api.md
git commit -m "docs: add the Plan 3 implementation plan"
```

---

### Task 1: Shared conventions and error types

**Written by:** Claude

**Files:**
- Create: `backend/analysis/errors.py`
- Create: `backend/analysis/conventions.py`
- Test: `backend/tests/test_analysis_conventions.py`

**Interfaces:**
- Produces:
  - `errors.NotFound(LookupError)`, `errors.InvalidChoice(ValueError)`
  - `conventions.LIVERPOOL = "Liverpool"`, `PREMIER_LEAGUE = "Premier League"`, `CHAMPIONS_LEAGUE = "Champions Lg"`, `COMPETITIONS = (PREMIER_LEAGUE, CHAMPIONS_LEAGUE)`, `NOT_COVERED_REASON: str`
  - `season_start_year(season: str) -> int`
  - `liverpool_side(venue: pd.Series) -> pd.Series` (`"h"`/`"a"`/NaN)
  - `includes_liverpool(team: str) -> bool`
  - `find_match(matches, date) -> pd.Series` (raises `NotFound`)
  - `covered_match(matches, date) -> tuple[pd.Series, dict | None]`
  - `team_names(match: pd.Series) -> dict[str, str]` (side → team name)
  - `match_summary(match: pd.Series) -> dict`

- [ ] **Step 1: Write the failing tests**

```python
# backend/tests/test_analysis_conventions.py
from datetime import date

import pandas as pd
import pytest

from backend.analysis.conventions import (
    NOT_COVERED_REASON,
    covered_match,
    find_match,
    includes_liverpool,
    liverpool_side,
    match_summary,
    season_start_year,
    team_names,
)
from backend.analysis.errors import InvalidChoice, NotFound


def _matches():
    return pd.DataFrame([
        {"date": pd.Timestamp("2025-02-23"), "opponent": "Opponent A", "competition": "Premier League",
         "venue": "Away", "result": "W", "goals_for": 2, "goals_against": 0, "formation": "4-2-3-1",
         "opp_formation": "4-1-4-1", "manager": "Slot", "understat_match_id": "9001"},
        {"date": pd.Timestamp("2025-02-26"), "opponent": "Cup Opponent", "competition": "FA Cup",
         "venue": "Home", "result": "L", "goals_for": 0, "goals_against": 1, "formation": None,
         "opp_formation": "3-4-3", "manager": "Slot", "understat_match_id": None},
    ])


def test_season_start_year_reads_the_first_year():
    assert season_start_year("2025-2026") == 2025


def test_liverpool_side_maps_home_and_away_and_leaves_neutral_empty():
    sides = liverpool_side(pd.Series(["Home", "Away", "Neutral"]))

    assert sides.iloc[0] == "h"
    assert sides.iloc[1] == "a"
    assert pd.isna(sides.iloc[2])


def test_includes_liverpool_reads_a_mid_season_movers_team_list():
    assert includes_liverpool("Liverpool")
    assert includes_liverpool("Southampton,Liverpool")
    assert not includes_liverpool("Chelsea")


def test_find_match_accepts_a_date_or_a_string():
    matches = _matches()

    assert find_match(matches, date(2025, 2, 23))["opponent"] == "Opponent A"
    assert find_match(matches, "2025-02-26")["opponent"] == "Cup Opponent"


def test_find_match_raises_not_found_for_a_date_without_a_match():
    with pytest.raises(NotFound):
        find_match(_matches(), date(2025, 3, 1))


def test_the_error_types_are_the_standard_ones_underneath():
    assert issubclass(NotFound, LookupError)
    assert issubclass(InvalidChoice, ValueError)


def test_covered_match_says_why_a_cup_match_has_no_data():
    league, league_unavailable = covered_match(_matches(), "2025-02-23")
    cup, cup_unavailable = covered_match(_matches(), "2025-02-26")

    assert league_unavailable is None
    assert cup_unavailable == {"available": False, "reason": NOT_COVERED_REASON}


def test_team_names_put_liverpool_on_their_own_side():
    away_match = find_match(_matches(), "2025-02-23")

    assert team_names(away_match) == {"a": "Liverpool", "h": "Opponent A"}


def test_match_summary_uses_plain_python_values():
    summary = match_summary(find_match(_matches(), "2025-02-26"))

    assert summary["date"] == date(2025, 2, 26)
    assert summary["goals_against"] == 1
    assert type(summary["goals_against"]) is int
    assert summary["formation"] is None
    assert summary["opp_formation"] == "3-4-3"
```

- [ ] **Step 2: Run the tests to see them fail**

Run: `.Reds/Scripts/python -m pytest backend/tests/test_analysis_conventions.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'backend.analysis.conventions'`

- [ ] **Step 3: Commit the failing tests**

```bash
git add backend/tests/test_analysis_conventions.py
git commit -m "test: shared analysis conventions and error types"
```

- [ ] **Step 4: Write the implementation**

```python
# backend/analysis/errors.py
"""The two errors analysis raises on purpose. Each subclasses the standard
exception it means, and the API maps exactly these two - so a different
ValueError (pydantic's ValidationError is one) stays a 500, not a 422."""


class NotFound(LookupError):
    """An id or date that doesn't exist in the data. The API answers 404."""


class InvalidChoice(ValueError):
    """A parameter outside its allowed values: an unknown metric, unit,
    grouping or competition. The API answers 422."""
```

```python
# backend/analysis/conventions.py
"""Shared vocabulary for the analysis layer: club and competition names as
they appear in the data, how seasons are written, and how one Liverpool
match is looked up by its date."""

import pandas as pd

from backend.analysis.errors import NotFound

LIVERPOOL = "Liverpool"
PREMIER_LEAGUE = "Premier League"
CHAMPIONS_LEAGUE = "Champions Lg"  # FBref's own abbreviation
COMPETITIONS = (PREMIER_LEAGUE, CHAMPIONS_LEAGUE)

NOT_COVERED_REASON = (
    "Understat covers Premier League matches only, so there is no match-level data for this one."
)


def season_start_year(season: str) -> int:
    """'2025-2026' -> 2025. The matches table writes seasons as text and the
    player tables use the start year; everything outside the model layer
    uses the start year."""
    return int(season[:4])


def liverpool_side(venue: pd.Series) -> pd.Series:
    """Understat's 'h'/'a' for Liverpool, from FBref's venue column. A
    neutral venue (a cup final) has no Understat data, so it maps to NaN."""
    return venue.map({"Home": "h", "Away": "a"})


def includes_liverpool(team: str) -> bool:
    """Understat writes a player who moved mid-season as 'Southampton,Liverpool'."""
    return LIVERPOOL in team.split(",")


def find_match(matches: pd.DataFrame, date) -> pd.Series:
    """Liverpool's match on `date` (never more than one: checked across all
    510 matches). Raises NotFound when there is none."""
    on_date = matches[pd.to_datetime(matches["date"]) == pd.Timestamp(date)]
    if on_date.empty:
        raise NotFound(f"no Liverpool match on {date}")
    return on_date.iloc[0]


def covered_match(matches: pd.DataFrame, date) -> tuple[pd.Series, dict | None]:
    """The match on `date`, plus a ready "not available" result when
    Understat has no data for it (anything but a league match)."""
    match = find_match(matches, date)
    if pd.isna(match["understat_match_id"]):
        return match, {"available": False, "reason": NOT_COVERED_REASON}
    return match, None


def team_names(match: pd.Series) -> dict[str, str]:
    """Understat side ('h'/'a') -> team name, so no caller has to remember
    which side Liverpool were on."""
    liverpool = "h" if match["venue"] == "Home" else "a"
    other = "a" if liverpool == "h" else "h"
    return {liverpool: LIVERPOOL, other: match["opponent"]}


def _text_or_none(value):
    return None if pd.isna(value) else str(value)


def match_summary(match: pd.Series) -> dict:
    """The facts about one match a panel shows next to its numbers."""
    return {
        "date": pd.Timestamp(match["date"]).date(),
        "opponent": match["opponent"],
        "competition": match["competition"],
        "venue": match["venue"],
        "result": match["result"],
        "goals_for": int(match["goals_for"]),
        "goals_against": int(match["goals_against"]),
        "formation": _text_or_none(match["formation"]),
        "opp_formation": _text_or_none(match["opp_formation"]),
        "manager": match["manager"],
    }
```

- [ ] **Step 5: Run the tests to see them pass**

Run: `.Reds/Scripts/python -m pytest backend/tests/test_analysis_conventions.py -v`
Expected: 9 passed

- [ ] **Step 6: Commit**

```bash
git add backend/analysis/errors.py backend/analysis/conventions.py
git commit -m "feat: shared analysis conventions and NotFound/InvalidChoice errors"
```

---

### Task 2: Formation families and formation usage

**Written by:** you

**Files:**
- Create: `backend/analysis/formations.py`
- Test: `backend/tests/test_analysis_formations.py`

**Interfaces:**
- Produces:
  - constants `BACK_FOUR = "back four"`, `BACK_THREE_OR_FIVE = "back three/five"`, `OTHER = "other"`, `UNKNOWN = "unknown"`
  - `formation_family(formation) -> str`
  - `formation_usage(matches) -> pd.DataFrame` with columns `manager, formation, matches, share`, each manager's most-used formation first

- [ ] **Step 1: Write the failing tests**

```python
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
```

- [ ] **Step 2: Run the tests to see them fail**

Run: `.Reds/Scripts/python -m pytest backend/tests/test_analysis_formations.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'backend.analysis.formations'`

- [ ] **Step 3: Commit the failing tests**

```bash
git add backend/tests/test_analysis_formations.py
git commit -m "test: formation families and formation usage per manager"
```

- [ ] **Step 4: Write the implementation (you)**

Hints: `pd.isna` handles both `None` and NaN. `groupby([...]).size()` counts rows. `groupby("manager")["matches"].transform("sum")` gives each row its manager's total.

<details><summary>Reference solution (open after your attempt)</summary>

```python
# backend/analysis/formations.py
"""Formations: which shapes each manager used, and which opposing shapes
coincided with good or bad results. Formations come from FBref, which
records them for every match, cups included."""

import pandas as pd

BACK_FOUR = "back four"
BACK_THREE_OR_FIVE = "back three/five"
OTHER = "other"
UNKNOWN = "unknown"


def formation_family(formation) -> str:
    """Group a formation by its back line, read from its first number:
    4 is a back four (the 4-4-2 diamond included), 3 or 5 a back three or
    five. A missing formation is 'unknown'; anything else is 'other'
    rather than a guess."""
    if formation is None or pd.isna(formation) or formation == "":
        return UNKNOWN
    first = str(formation)[0]
    if first == "4":
        return BACK_FOUR
    if first in ("3", "5"):
        return BACK_THREE_OR_FIVE
    return OTHER


def formation_usage(matches: pd.DataFrame) -> pd.DataFrame:
    """Per manager and Liverpool formation: how many matches used it and
    its share of that manager's matches. A missing formation is counted as
    'unknown', never dropped."""
    counted = matches.assign(formation=matches["formation"].fillna(UNKNOWN))
    usage = counted.groupby(["manager", "formation"]).size().rename("matches").reset_index()
    usage["share"] = usage["matches"] / usage.groupby("manager")["matches"].transform("sum")
    return usage.sort_values(["manager", "matches"], ascending=[True, False]).reset_index(drop=True)
```

</details>

- [ ] **Step 5: Run the tests to see them pass**

Run: `.Reds/Scripts/python -m pytest backend/tests/test_analysis_formations.py -v`
Expected: 6 passed

- [ ] **Step 6: Commit**

```bash
git add backend/analysis/formations.py
git commit -m "feat: formation families and formation usage per manager"
```

---

### Task 3: Opponent formations vs outcome

**Written by:** you

**Files:**
- Modify: `backend/analysis/formations.py`
- Test: `backend/tests/test_analysis_formations.py`

**Interfaces:**
- Consumes: `formation_family`, `UNKNOWN` (Task 2); `PREMIER_LEAGUE`, `CHAMPIONS_LEAGUE`, `COMPETITIONS` (Task 1); `InvalidChoice` (Task 1)
- Produces:
  - `OPPONENT_LABEL: str`
  - `opponent_formation_outcomes(matches, grouping: str, min_matches: int) -> pd.DataFrame` with columns `manager, competition, opponent_group, matches, points_per_match, points_below_threshold, xg_matches, xg_diff_per_match, xg_below_threshold`. `grouping` is `"family"` or `"exact"`.

- [ ] **Step 1: Write the failing tests** (append to `backend/tests/test_analysis_formations.py`, and add `opponent_formation_outcomes` to its import list)

```python
from backend.analysis.errors import InvalidChoice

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
```

- [ ] **Step 2: Run the tests to see them fail**

Run: `.Reds/Scripts/python -m pytest backend/tests/test_analysis_formations.py -v`
Expected: FAIL with `ImportError: cannot import name 'opponent_formation_outcomes'`

- [ ] **Step 3: Commit the failing tests**

```bash
git add backend/tests/test_analysis_formations.py
git commit -m "test: opponent formation outcomes per manager and competition"
```

- [ ] **Step 4: Write the implementation (you)**

Hints: start by checking `grouping`, then build a `group` column, then keep only `COMPETITIONS`. `matches["result"].map({"W": 3, "D": 1, "L": 0})` gives points. Loop over `groupby(["manager", "competition", "opponent_group"])` and build one dict per group. The xG difference only counts rows where both xG values exist.

<details><summary>Reference solution (open after your attempt)</summary>

```python
# add to the imports in backend/analysis/formations.py
from backend.analysis.conventions import COMPETITIONS
from backend.analysis.errors import InvalidChoice

OPPONENT_LABEL = "Opponent strength is not controlled for: these are raw averages, not effects."

POINTS = {"W": 3, "D": 1, "L": 0}
OUTCOME_COLUMNS = [
    "manager", "competition", "opponent_group",
    "matches", "points_per_match", "points_below_threshold",
    "xg_matches", "xg_diff_per_match", "xg_below_threshold",
]


def opponent_formation_outcomes(matches: pd.DataFrame, grouping: str, min_matches: int) -> pd.DataFrame:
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
```

</details>

- [ ] **Step 5: Run the tests to see them pass**

Run: `.Reds/Scripts/python -m pytest backend/tests/test_analysis_formations.py -v`
Expected: 12 passed

- [ ] **Step 6: Commit**

```bash
git add backend/analysis/formations.py
git commit -m "feat: opponent formation outcomes, league and Champions League kept apart"
```

---

### Task 4: Era comparison in one call

**Written by:** Claude

**Files:**
- Modify: `backend/analysis/era.py`
- Test: `backend/tests/test_analysis_era_comparison.py`

**Interfaces:**
- Consumes: existing `era_means`, `bootstrap_ci`, `permutation_test`; `PREMIER_LEAGUE`, `COMPETITIONS`, `InvalidChoice` (Task 1)
- Produces:
  - `ERA_METRICS: tuple[str, ...]`
  - `era_comparison(matches, metric, min_matches, competition=PREMIER_LEAGUE, rng=None) -> dict` with keys `metric`, `competition`, `managers` (list of dicts: `manager, n, available, mean, ci_low, ci_high, below_threshold`) and `pairs` (list of dicts: `manager_a, manager_b, difference, p_value`). Managers are listed in era order.

- [ ] **Step 1: Write the failing tests**

```python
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
```

- [ ] **Step 2: Run the tests to see them fail**

Run: `.Reds/Scripts/python -m pytest backend/tests/test_analysis_era_comparison.py -v`
Expected: FAIL with `ImportError: cannot import name 'era_comparison'`

- [ ] **Step 3: Commit the failing tests**

```bash
git add backend/tests/test_analysis_era_comparison.py
git commit -m "test: era comparison for every manager and pair in one call"
```

- [ ] **Step 4: Write the implementation** (append to `backend/analysis/era.py`)

```python
# add to the imports at the top of backend/analysis/era.py
from itertools import combinations

from backend.analysis.conventions import COMPETITIONS, PREMIER_LEAGUE
from backend.analysis.errors import InvalidChoice

ERA_METRICS = (
    "xg", "xga", "npxg", "npxga", "ppda", "ppda_allowed", "deep", "deep_allowed",  # Understat, league only
    "possession",                                                                   # FBref
)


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
```

- [ ] **Step 5: Run the tests to see them pass**

Run: `.Reds/Scripts/python -m pytest backend/tests/test_analysis_era_comparison.py backend/tests/test_analysis_era.py -v`
Expected: all passed (6 new, the existing era tests unchanged)

- [ ] **Step 6: Commit**

```bash
git add backend/analysis/era.py
git commit -m "feat: era comparison for every manager and pair in one call"
```

---

### Task 5: Own goals in score reconstruction

**Written by:** Claude (change to existing code, approved by the user on 2026-12-09)

**Files:**
- Modify: `backend/analysis/lineup.py:16-22`
- Test: `backend/tests/test_analysis_lineup.py`

**Interfaces:**
- Produces: `reconstruct_score(shots, minute) -> tuple[int, int]`, same signature as before, now counting own goals for the other team. Task 7's goal markers follow the same rule.

- [ ] **Step 1: Write the failing test** (append to `backend/tests/test_analysis_lineup.py`)

```python
def test_reconstruct_score_counts_an_own_goal_for_the_other_team():
    # Understat files an own goal under the side of the player who scored
    # it (result "OwnGoal", xG 0) - but the goal counts for the other team.
    # This rule reproduces the final score of all 347 Liverpool league
    # matches in the database; counting only "Goal" got 30 of them wrong.
    shots = _shots([
        (10, "h", "Goal"),
        (30, "a", "OwnGoal"),  # an away player's own goal: a home goal
        (60, "h", "OwnGoal"),  # a home player's own goal: an away goal
    ])

    assert reconstruct_score(shots, minute=29) == (1, 0)
    assert reconstruct_score(shots, minute=30) == (2, 0)
    assert reconstruct_score(shots, minute=90) == (2, 1)
```

- [ ] **Step 2: Run the test to see it fail**

Run: `.Reds/Scripts/python -m pytest backend/tests/test_analysis_lineup.py::test_reconstruct_score_counts_an_own_goal_for_the_other_team -v`
Expected: FAIL with `assert (1, 0) == (2, 0)`

- [ ] **Step 3: Commit the failing test**

```bash
git add backend/tests/test_analysis_lineup.py
git commit -m "test: an own goal counts for the other team in score reconstruction"
```

- [ ] **Step 4: Fix the function** (replace `reconstruct_score` in `backend/analysis/lineup.py`)

```python
def reconstruct_score(shots: pd.DataFrame, minute: int) -> tuple[int, int]:
    """(home_goals, away_goals) scored at or before `minute`, from one
    match's shots. `shots` must already be filtered to a single match.

    Understat files an own goal (result "OwnGoal") under the side of the
    player who scored it, so it counts for the *other* side."""
    so_far = shots[shots["minute"] <= minute]
    goal = so_far["result"] == "Goal"
    own_goal = so_far["result"] == "OwnGoal"
    home = so_far["side"] == "h"
    away = so_far["side"] == "a"
    home_goals = int((goal & home).sum() + (own_goal & away).sum())
    away_goals = int((goal & away).sum() + (own_goal & home).sum())
    return home_goals, away_goals
```

- [ ] **Step 5: Run the lineup tests to see them pass**

Run: `.Reds/Scripts/python -m pytest backend/tests/test_analysis_lineup.py -v`
Expected: all passed, including the existing `test_reconstruct_score_at_known_minutes`

- [ ] **Step 6: Commit**

```bash
git add backend/analysis/lineup.py
git commit -m "fix: count own goals for the other team when reconstructing the score"
```

---

### Task 6: Match diagnosis with flags

**Written by:** Claude

**Files:**
- Modify: `config/settings.yaml`, `backend/config.py`, `backend/tests/test_config.py`
- Modify: `backend/analysis/diagnosis.py`
- Modify: `backend/tests/test_analysis_diagnosis.py` (helper and one test)
- Test: `backend/tests/test_analysis_match_diagnosis.py`

**Interfaces:**
- Consumes: `covered_match`, `match_summary`, `NotFound` (Task 1); existing `era_baseline`, `z_scores`
- Produces:
  - `Settings.diagnosis_flag_z: float`
  - `diagnosis.DIAGNOSIS_COLUMNS = ["xg", "ppda", "deep", "xga", "deep_allowed"]`
  - `diagnosis.DIAGNOSIS_LABEL: str`, `diagnosis.NO_BASELINE_REASON: str`
  - `match_diagnosis(matches, date, flag_z: float) -> dict` with keys `match` (from `match_summary`), `available`, and either `reason` or `baseline_matches`, `metrics` (list of dicts `metric, value, baseline_mean, z`, largest |z| first), `press_dropped_off`, `structure_likely_broke`

- [ ] **Step 1: Write the failing settings test** (edit `backend/tests/test_config.py`)

Add a last line to the YAML text. The comma that ends the text moves down with it, since the lines are one string split across several lines:

```python
        "min_matches: 10\n"
        "min_minutes: 900\n"
        "diagnosis_flag_z: 2.0\n",
        encoding="utf-8",
```

and add this assertion at the end of the test:

```python
    assert settings.diagnosis_flag_z == 2.0
```

- [ ] **Step 2: Write the failing diagnosis tests**

```python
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
```

- [ ] **Step 3: Run the tests to see them fail**

Run: `.Reds/Scripts/python -m pytest backend/tests/test_config.py backend/tests/test_analysis_match_diagnosis.py -v`
Expected: FAIL: `test_config` with `AttributeError: 'Settings' object has no attribute 'diagnosis_flag_z'`; the diagnosis tests with `ImportError: cannot import name 'NO_BASELINE_REASON'`

- [ ] **Step 4: Commit the failing tests**

```bash
git add backend/tests/test_config.py backend/tests/test_analysis_match_diagnosis.py
git commit -m "test: match diagnosis flags and the diagnosis_flag_z setting"
```

- [ ] **Step 5: Add the setting**

In `config/settings.yaml`, after `min_minutes: 900`:

```yaml
# Match diagnosis flags a metric this many standard deviations worse than the
# era baseline. On the 332 league matches with a baseline, 1.5 flagged 26% of
# matches, 2.0 flags 16%, 2.5 flags 12% (Plan 3 spec, section 4.2).
diagnosis_flag_z: 2.0
```

In `backend/config.py`, add the field to `Settings` (after `min_minutes: int`) and to `load_settings` (after `min_minutes=...`):

```python
    diagnosis_flag_z: float
```

```python
        diagnosis_flag_z=float(raw["diagnosis_flag_z"]),
```

- [ ] **Step 6: Extend the diagnosis columns and add `match_diagnosis`**

In `backend/analysis/diagnosis.py`, replace the `DIAGNOSIS_COLUMNS` line and add the imports and new function:

```python
from backend.analysis.conventions import covered_match, match_summary

DIAGNOSIS_COLUMNS = ["xg", "ppda", "deep", "xga", "deep_allowed"]

DIAGNOSIS_LABEL = (
    "A proxy, not a proven cause: these numbers show what changed against this "
    "manager's recent matches, not whether it was a mistake."
)
NO_BASELINE_REASON = (
    f"Fewer than {MIN_BASELINE_MATCHES} earlier league matches under this manager to compare against."
)
```

(Keep `BASELINE_MATCHES` and `MIN_BASELINE_MATCHES` above `NO_BASELINE_REASON`, since it uses the latter. `diagnosis.py` already imports `math`. In `z_scores`' docstring, change "for xG, PPDA and deep completions" to "for every column in DIAGNOSIS_COLUMNS".)

```python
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
```

- [ ] **Step 7: Run all diagnosis and config tests**

Run: `.Reds/Scripts/python -m pytest backend/tests/test_config.py backend/tests/test_analysis_match_diagnosis.py backend/tests/test_analysis_diagnosis.py -v`
Expected: the new tests pass. **Most old tests in `test_analysis_diagnosis.py` now fail with `KeyError: "['xga', 'deep_allowed'] not in index"`**, because their helper builds only five columns. Steps 8–9 fix that.

- [ ] **Step 8: Give the old diagnosis tests the two new columns**

In `backend/tests/test_analysis_diagnosis.py`, replace `_matches`:

```python
def _matches(rows):
    # xga and deep_allowed joined the diagnosis columns in Plan 3. These
    # tests don't exercise them, so they're held constant: zero spread gives
    # a NaN z-score, which sorts last and never affects what's checked.
    frame = pd.DataFrame(rows, columns=["date", "manager", "xg", "ppda", "deep"])
    return frame.assign(xga=1.0, deep_allowed=5.0)
```

- [ ] **Step 9: Make the ranking test check what it claims**

`test_z_scores_ranks_the_largest_absolute_deviation_first` used a baseline with zero spread in every column, so every z-score was NaN and xG came first only because it is listed first. Replace its rows so the baseline has spread:

```python
def test_z_scores_ranks_the_largest_absolute_deviation_first():
    rows = [
        (date(2025, 1, 1), "Klopp", 1.4, 9.9, 7),
        (date(2025, 1, 2), "Klopp", 1.5, 10.0, 8),
        (date(2025, 1, 3), "Klopp", 1.6, 10.1, 9),
        (date(2025, 1, 4), "Klopp", 1.5, 10.0, 8),
        (date(2025, 1, 5), "Klopp", 1.5, 10.0, 8),
        # PPDA barely moves (z = 1.4); xG collapses (z = -19.8).
        (date(2025, 1, 6), "Klopp", 0.1, 10.1, 8),
    ]
    matches = _matches(rows)

    scores = z_scores(matches, date(2025, 1, 6))

    assert list(scores.index)[0] == "xg"
    assert scores["xg"] < -10
```

- [ ] **Step 10: Run the diagnosis tests again**

Run: `.Reds/Scripts/python -m pytest backend/tests/test_config.py backend/tests/test_analysis_match_diagnosis.py backend/tests/test_analysis_diagnosis.py -v`
Expected: all passed

- [ ] **Step 11: Commit**

```bash
git add config/settings.yaml backend/config.py backend/analysis/diagnosis.py backend/tests/test_analysis_diagnosis.py
git commit -m "feat: match diagnosis flags for a dropped press and a broken structure"
```

---

### Task 7: xG timeline

**Written by:** you

**Files:**
- Create: `backend/analysis/match_detail.py`
- Test: `backend/tests/test_analysis_match_detail.py`

**Interfaces:**
- Consumes: `covered_match`, `team_names`, `LIVERPOOL`, `NotFound` (Task 1); the own-goal rule from Task 5
- Produces: `xg_timeline(matches, shots, date) -> dict`. When available: `available=True`, `points` (DataFrame `team, minute, cumulative_xg`, each team starting at minute 0 with 0.0), `goals` (DataFrame `team, minute, player, own_goal`, `team` = the team the goal counts for), `shot_xg` (team → summed shot xG), `match_xg` (team → Understat's match xG). Otherwise the `covered_match` "not available" dict.

- [ ] **Step 1: Write the failing tests**

```python
# backend/tests/test_analysis_match_detail.py
import pandas as pd
import pytest

from backend.analysis.conventions import NOT_COVERED_REASON
from backend.analysis.errors import NotFound
from backend.analysis.match_detail import xg_timeline

LEAGUE_DATE, CUP_DATE = "2025-03-01", "2025-03-05"
SHOT_COLUMNS = ["understat_match_id", "minute", "side", "player", "assister", "situation",
                "shot_type", "result", "xg", "x", "y"]


def _matches():
    return pd.DataFrame([
        {"date": pd.Timestamp(LEAGUE_DATE), "opponent": "Opponent FC", "competition": "Premier League",
         "venue": "Away", "understat_match_id": "9001", "xg": 1.1, "xga": 0.6},
        {"date": pd.Timestamp(CUP_DATE), "opponent": "Cup Opponent", "competition": "FA Cup",
         "venue": "Home", "understat_match_id": None, "xg": float("nan"), "xga": float("nan")},
    ])


def _shots():
    # Liverpool are away, so their shots are side "a". The own goal at 60'
    # is filed under "h" (the home player who scored it) but counts for
    # Liverpool. Match 7777 is another match and must be ignored.
    return pd.DataFrame([
        ("9001", 14, "a", "Away Forward", "Away Winger", "OpenPlay", "RightFoot", "Goal", 0.4, 0.88, 0.50),
        ("9001", 20, "h", "Home Striker", None, "OpenPlay", "Head", "SavedShot", 0.3, 0.90, 0.45),
        ("9001", 37, "a", "Away Midfielder", None, "FromCorner", "LeftFoot", "MissedShots", 0.5, 0.80, 0.60),
        ("9001", 60, "h", "Home Defender", None, "OpenPlay", "RightFoot", "OwnGoal", 0.0, 0.97, 0.50),
        ("7777", 10, "h", "Somebody Else", None, "OpenPlay", "RightFoot", "Goal", 0.9, 0.90, 0.50),
    ], columns=SHOT_COLUMNS)


def _series(points, team):
    rows = points[points["team"] == team]
    return list(rows["minute"]), list(rows["cumulative_xg"])


def test_each_team_starts_at_zero_and_accumulates_its_own_shots():
    result = xg_timeline(_matches(), _shots(), LEAGUE_DATE)

    liverpool_minutes, liverpool_xg = _series(result["points"], "Liverpool")
    opponent_minutes, opponent_xg = _series(result["points"], "Opponent FC")
    assert liverpool_minutes == [0, 14, 37]
    assert liverpool_xg == pytest.approx([0.0, 0.4, 0.9])
    assert opponent_minutes == [0, 20, 60]
    assert opponent_xg == pytest.approx([0.0, 0.3, 0.3])


def test_goals_are_credited_to_the_team_they_count_for():
    goals = xg_timeline(_matches(), _shots(), LEAGUE_DATE)["goals"]

    assert list(goals["team"]) == ["Liverpool", "Liverpool"]
    assert list(goals["minute"]) == [14, 60]
    assert list(goals["own_goal"]) == [False, True]
    assert goals.iloc[1]["player"] == "Home Defender"


def test_both_shot_xg_and_understats_match_xg_are_returned():
    result = xg_timeline(_matches(), _shots(), LEAGUE_DATE)

    assert result["shot_xg"] == pytest.approx({"Liverpool": 0.9, "Opponent FC": 0.3})
    assert result["match_xg"] == pytest.approx({"Liverpool": 1.1, "Opponent FC": 0.6})


def test_a_cup_match_has_no_timeline():
    assert xg_timeline(_matches(), _shots(), CUP_DATE) == {"available": False, "reason": NOT_COVERED_REASON}


def test_an_unknown_date_raises_not_found():
    with pytest.raises(NotFound):
        xg_timeline(_matches(), _shots(), "2025-04-01")
```

- [ ] **Step 2: Run the tests to see them fail**

Run: `.Reds/Scripts/python -m pytest backend/tests/test_analysis_match_detail.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'backend.analysis.match_detail'`

- [ ] **Step 3: Commit the failing tests**

```bash
git add backend/tests/test_analysis_match_detail.py
git commit -m "test: xG timeline with own goals credited to the right team"
```

- [ ] **Step 4: Write the implementation (you)**

Hints: `match, unavailable = covered_match(matches, date)` and return `unavailable` if it isn't `None`. `team_names(match)` maps `"h"`/`"a"` to names. Sort the match's shots by minute with `kind="stable"`, then keep a running total per side. For an own goal, the team it counts for is the *other* side's name.

<details><summary>Reference solution (open after your attempt)</summary>

```python
# backend/analysis/match_detail.py
"""One match in detail, for the Match Diagnosis view: the xG timeline, the
shot map and the lineup. Every function finds the match by date and returns
'not available' for a match Understat doesn't cover."""

import pandas as pd

from backend.analysis.conventions import LIVERPOOL, covered_match, team_names

GOAL_COLUMNS = ["team", "minute", "player", "own_goal"]


def _match_shots(shots: pd.DataFrame, match: pd.Series) -> pd.DataFrame:
    match_shots = shots[shots["understat_match_id"] == match["understat_match_id"]]
    return match_shots.sort_values("minute", kind="stable")


def xg_timeline(matches: pd.DataFrame, shots: pd.DataFrame, date) -> dict:
    """Cumulative xG for both teams, shot by shot, each starting at 0, with
    goals marked. An own goal is filed under the side of the player who
    scored it and counts for the other team (the Task 5 rule). Returns
    Understat's match xG too: summed shot xG can differ from it slightly."""
    match, unavailable = covered_match(matches, date)
    if unavailable:
        return unavailable
    names = team_names(match)
    match_shots = _match_shots(shots, match)

    points = []
    for side, team in names.items():
        points.append({"team": team, "minute": 0, "cumulative_xg": 0.0})
        running = 0.0
        team_shots = match_shots[match_shots["side"] == side]
        for minute, xg in zip(team_shots["minute"], team_shots["xg"]):
            running += xg
            points.append({"team": team, "minute": int(minute), "cumulative_xg": running})

    goals = []
    for _, shot in match_shots[match_shots["result"].isin(["Goal", "OwnGoal"])].iterrows():
        own_goal = shot["result"] == "OwnGoal"
        counts_for = ("a" if shot["side"] == "h" else "h") if own_goal else shot["side"]
        goals.append({"team": names[counts_for], "minute": int(shot["minute"]),
                      "player": shot["player"], "own_goal": bool(own_goal)})

    opponent = match["opponent"]
    return {
        "available": True,
        "points": pd.DataFrame(points),
        "goals": pd.DataFrame(goals, columns=GOAL_COLUMNS),
        "shot_xg": {team: float(match_shots.loc[match_shots["side"] == side, "xg"].sum())
                    for side, team in names.items()},
        "match_xg": {LIVERPOOL: float(match["xg"]), opponent: float(match["xga"])},
    }
```

</details>

- [ ] **Step 5: Run the tests to see them pass**

Run: `.Reds/Scripts/python -m pytest backend/tests/test_analysis_match_detail.py -v`
Expected: 5 passed

- [ ] **Step 6: Commit**

```bash
git add backend/analysis/match_detail.py
git commit -m "feat: xG timeline for one match"
```

---

### Task 8: Shot map

**Written by:** you

**Files:**
- Modify: `backend/analysis/match_detail.py`
- Test: `backend/tests/test_analysis_match_detail.py`

**Interfaces:**
- Consumes: `covered_match`, `team_names` (Task 1); `_match_shots` (Task 7)
- Produces: `SHOT_MAP_COLUMNS = ["team", "minute", "player", "assister", "situation", "shot_type", "result", "xg", "x", "y"]`; `shot_map(matches, shots, date) -> dict` with `available=True` and `shots` (DataFrame with exactly `SHOT_MAP_COLUMNS`, sorted by minute), or the "not available" dict

- [ ] **Step 1: Write the failing tests** (append to `backend/tests/test_analysis_match_detail.py`; add `SHOT_MAP_COLUMNS, shot_map` to the `match_detail` import)

```python
def test_the_shot_map_has_one_row_per_shot_of_that_match_in_minute_order():
    result = shot_map(_matches(), _shots(), LEAGUE_DATE)

    shots = result["shots"]
    assert result["available"] is True
    assert list(shots.columns) == SHOT_MAP_COLUMNS
    assert list(shots["minute"]) == [14, 20, 37, 60]  # match 7777's shot is not here
    assert list(shots["team"]) == ["Liverpool", "Opponent FC", "Liverpool", "Opponent FC"]


def test_the_shot_map_keeps_coordinates_and_a_missing_assister():
    first, second = shot_map(_matches(), _shots(), LEAGUE_DATE)["shots"].iloc[:2].to_dict("records")

    assert first["x"] == pytest.approx(0.88)   # fractions of the pitch, attacking towards x = 1
    assert first["assister"] == "Away Winger"
    assert pd.isna(second["assister"])


def test_a_cup_match_has_no_shot_map():
    assert shot_map(_matches(), _shots(), CUP_DATE) == {"available": False, "reason": NOT_COVERED_REASON}
```

- [ ] **Step 2: Run the tests to see them fail**

Run: `.Reds/Scripts/python -m pytest backend/tests/test_analysis_match_detail.py -v`
Expected: FAIL with `ImportError: cannot import name 'SHOT_MAP_COLUMNS'`

- [ ] **Step 3: Commit the failing tests**

```bash
git add backend/tests/test_analysis_match_detail.py
git commit -m "test: shot map for one match"
```

- [ ] **Step 4: Write the implementation (you)**

Hints: reuse `_match_shots` from Task 7. `side.map(names)` turns `"h"`/`"a"` into team names.

<details><summary>Reference solution (open after your attempt)</summary>

```python
SHOT_MAP_COLUMNS = ["team", "minute", "player", "assister", "situation", "shot_type", "result", "xg", "x", "y"]


def shot_map(matches: pd.DataFrame, shots: pd.DataFrame, date) -> dict:
    """One row per shot of the match. Understat's x and y are fractions of
    the pitch's length and width from the shooting team's point of view,
    attacking towards x = 1 - the frontend only has to draw the dots."""
    match, unavailable = covered_match(matches, date)
    if unavailable:
        return unavailable
    match_shots = _match_shots(shots, match)
    match_shots = match_shots.assign(team=match_shots["side"].map(team_names(match)))
    return {"available": True, "shots": match_shots[SHOT_MAP_COLUMNS].reset_index(drop=True)}
```

</details>

- [ ] **Step 5: Run the tests to see them pass**

Run: `.Reds/Scripts/python -m pytest backend/tests/test_analysis_match_detail.py -v`
Expected: 8 passed

- [ ] **Step 6: Commit**

```bash
git add backend/analysis/match_detail.py
git commit -m "feat: shot map for one match"
```

---

### Task 9: Match lineup

**Written by:** Claude

**Files:**
- Modify: `backend/analysis/match_detail.py`
- Test: `backend/tests/test_analysis_match_detail.py`

**Interfaces:**
- Consumes: `covered_match`, `team_names`, `LIVERPOOL` (Task 1); existing `lineup.entry_minute`
- Produces: `LINEUP_COLUMNS = ["team", "player_id", "player", "position", "role", "minutes", "entry_minute", "exit_minute", "yellow_card", "red_card"]`; `match_lineup(matches, rosters, date) -> dict` with `available=True` and `players` (DataFrame with `LINEUP_COLUMNS`, Liverpool first, then by role and position), or the "not available" dict. `role` is `"started"`, `"substitute"` or `"unused"`. `entry_minute` is missing for unused players; `exit_minute` is missing unless the player was substituted or sent off.

- [ ] **Step 1: Write the failing tests** (append to `backend/tests/test_analysis_match_detail.py`; add `LINEUP_COLUMNS, match_lineup` to the import)

```python
ROSTER_COLUMNS = ["understat_match_id", "roster_id", "player_id", "player", "side", "position",
                  "position_order", "minutes", "roster_in", "roster_out", "yellow_card", "red_card"]


def _rosters():
    # roster_in = the roster id of the player who replaced him;
    # roster_out = the roster id of the player he replaced.
    return pd.DataFrame([
        ("9001", "1", "11", "Away Keeper", "a", "GK", 1, 90, None, None, 0, 0),
        ("9001", "2", "12", "Away Midfielder", "a", "MC", 8, 60, "4", None, 1, 0),  # off at 60'
        ("9001", "3", "13", "Away Forward", "a", "FW", 15, 90, None, None, 0, 0),
        ("9001", "4", "14", "First Sub", "a", "MC", 17, 20, "5", "2", 0, 0),         # on 60', off 80'
        ("9001", "5", "15", "Second Sub", "a", "FW", 17, 10, None, "4", 0, 0),       # on 80'
        ("9001", "6", "16", "Unused Sub", "a", "Sub", 17, 0, None, None, 0, 0),
        ("9001", "7", "21", "Home Striker", "h", "FW", 15, 90, None, None, 0, 0),
        ("9001", "8", "22", "Home Defender", "h", "DC", 3, 55, None, None, 0, 1),    # sent off at 55'
        ("7777", "9", "31", "Other Match Player", "h", "FW", 15, 90, None, None, 0, 0),
    ], columns=ROSTER_COLUMNS)


def _player(lineup, name):
    return lineup[lineup["player"] == name].iloc[0]


def test_the_lineup_lists_both_teams_with_liverpool_first():
    lineup = match_lineup(_matches(), _rosters(), LEAGUE_DATE)["players"]

    assert list(lineup.columns) == LINEUP_COLUMNS
    assert len(lineup) == 8  # the other match's player is not here
    assert set(lineup.iloc[:6]["team"]) == {"Liverpool"}
    assert set(lineup.iloc[6:]["team"]) == {"Opponent FC"}


def test_roles_tell_starters_substitutes_and_unused_players_apart():
    lineup = match_lineup(_matches(), _rosters(), LEAGUE_DATE)["players"]

    assert _player(lineup, "Away Keeper")["role"] == "started"
    assert _player(lineup, "First Sub")["role"] == "substitute"
    assert _player(lineup, "Unused Sub")["role"] == "unused"


def test_entry_and_exit_minutes_follow_substitution_chains_and_red_cards():
    lineup = match_lineup(_matches(), _rosters(), LEAGUE_DATE)["players"]

    assert _player(lineup, "Away Midfielder")["exit_minute"] == 60
    assert _player(lineup, "First Sub")["entry_minute"] == 60
    assert _player(lineup, "First Sub")["exit_minute"] == 80
    assert _player(lineup, "Second Sub")["entry_minute"] == 80
    assert pd.isna(_player(lineup, "Second Sub")["exit_minute"])      # played to the end
    assert _player(lineup, "Home Defender")["exit_minute"] == 55      # sent off
    assert pd.isna(_player(lineup, "Unused Sub")["entry_minute"])
    assert _player(lineup, "Away Keeper")["entry_minute"] == 0


def test_a_cup_match_has_no_lineup():
    assert match_lineup(_matches(), _rosters(), CUP_DATE) == {"available": False, "reason": NOT_COVERED_REASON}
```

- [ ] **Step 2: Run the tests to see them fail**

Run: `.Reds/Scripts/python -m pytest backend/tests/test_analysis_match_detail.py -v`
Expected: FAIL with `ImportError: cannot import name 'LINEUP_COLUMNS'`

- [ ] **Step 3: Commit the failing tests**

```bash
git add backend/tests/test_analysis_match_detail.py
git commit -m "test: match lineup with roles and substitution minutes"
```

- [ ] **Step 4: Write the implementation** (append to `backend/analysis/match_detail.py`, and add `from backend.analysis.lineup import entry_minute` to its imports)

```python
LINEUP_COLUMNS = ["team", "player_id", "player", "position", "role", "minutes",
                  "entry_minute", "exit_minute", "yellow_card", "red_card"]
ROLE_ORDER = {"started": 0, "substitute": 1, "unused": 2}


def _role(player: pd.Series) -> str:
    if pd.notna(player["roster_out"]):
        return "substitute"
    return "started" if player["minutes"] > 0 else "unused"


def match_lineup(matches: pd.DataFrame, rosters: pd.DataFrame, date) -> dict:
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
        entered = None if role == "unused" else int(entry_minute(match_rosters, player["roster_id"]))
        left_early = pd.notna(player["roster_in"]) or player["red_card"] > 0
        rows.append({
            "team": names[player["side"]],
            "player_id": player["player_id"],
            "player": player["player"],
            "position": player["position"],
            "role": role,
            "minutes": int(player["minutes"]),
            "entry_minute": entered,
            "exit_minute": entered + int(player["minutes"]) if entered is not None and left_early else None,
            "yellow_card": int(player["yellow_card"]),
            "red_card": int(player["red_card"]),
            "_order": (player["side"] != _liverpool_side(names), ROLE_ORDER[role], player["position_order"]),
        })
    lineup = pd.DataFrame(rows).sort_values("_order", kind="stable")
    return {"available": True, "players": lineup[LINEUP_COLUMNS].reset_index(drop=True)}


def _liverpool_side(names: dict[str, str]) -> str:
    return next(side for side, team in names.items() if team == LIVERPOOL)
```

- [ ] **Step 5: Run the tests to see them pass**

Run: `.Reds/Scripts/python -m pytest backend/tests/test_analysis_match_detail.py -v`
Expected: 12 passed

- [ ] **Step 6: Commit**

```bash
git add backend/analysis/match_detail.py
git commit -m "feat: match lineup with roles and substitution minutes"
```

---

### Task 10: Player radar, players like him, lineup-effect status

**Written by:** Claude

**Files:**
- Create: `backend/analysis/profiles.py`
- Test: `backend/tests/test_analysis_profiles.py`

**Interfaces:**
- Consumes: existing `scouting.percentile_ranks`, `scouting.primary_position`, `scouting.similar_players`; `NotFound` (Task 1)
- Produces:
  - `RADAR_METRICS = ("xg", "xa", "key_passes", "xg_chain", "xg_buildup")`, `WITHHELD_REASON: str`
  - `player_radar(player_seasons, player_id, season, min_minutes) -> dict`: `player_id, player, team, season, position_group, minutes, below_threshold, pool_size, stats` (DataFrame `metric, per_90, percentile`)
  - `players_like(player_seasons, player_id, season, min_minutes, top_n=10) -> dict`: `player_id, season, eligible, players` (DataFrame `player_id, player, team, similarity`)
  - `lineup_effect_status(player_seasons, player_id) -> dict`: `player_id, status ("withheld"), reason`

- [ ] **Step 1: Write the failing tests**

```python
# backend/tests/test_analysis_profiles.py
import pandas as pd
import pytest

from backend.analysis.errors import NotFound
from backend.analysis.profiles import (
    RADAR_METRICS,
    WITHHELD_REASON,
    lineup_effect_status,
    player_radar,
    players_like,
)

COLUMNS = ["season", "player_id", "player", "team", "position", "minutes", "goals", "assists",
           "shots", "key_passes", "xg", "xa", "npg", "npxg", "xg_chain", "xg_buildup"]


def _player_seasons():
    return pd.DataFrame([
        (2024, "1", "Liverpool Mid", "Liverpool", "M S", 1800, 4, 6, 30, 40, 4.0, 6.0, 4, 4.0, 12.0, 8.0),
        (2024, "2", "Arsenal Mid", "Arsenal", "M", 1800, 2, 2, 20, 20, 2.0, 2.0, 2, 2.0, 6.0, 4.0),
        (2024, "3", "Chelsea Mid", "Chelsea", "M", 1800, 6, 4, 40, 30, 6.0, 4.0, 6, 6.0, 9.0, 6.0),
        (2024, "4", "Rare Mid", "Chelsea", "M", 450, 2, 2, 10, 10, 2.0, 2.0, 2, 2.0, 3.0, 2.0),
        (2024, "5", "Arsenal Forward", "Arsenal", "F", 1800, 15, 3, 60, 25, 15.0, 3.0, 13, 13.0, 18.0, 3.0),
        (2023, "1", "Liverpool Mid", "Liverpool", "M", 1800, 1, 1, 10, 10, 1.0, 1.0, 1, 1.0, 3.0, 2.0),
    ], columns=COLUMNS)


def test_the_radar_ranks_five_stats_within_the_position_group_and_season():
    radar = player_radar(_player_seasons(), "1", 2024, min_minutes=900)

    stats = radar["stats"].set_index("metric")
    assert list(radar["stats"]["metric"]) == list(RADAR_METRICS)
    assert radar["position_group"] == "M"
    assert radar["pool_size"] == 3                       # players 1, 2, 3; not the forward, not Rare Mid
    assert stats.loc["xg", "per_90"] == pytest.approx(0.2)
    assert stats.loc["xg", "percentile"] == pytest.approx(200 / 3)  # 2nd of 3
    assert stats.loc["xa", "percentile"] == pytest.approx(100.0)
    assert radar["below_threshold"] is False


def test_a_player_below_the_threshold_is_ranked_against_the_pool_but_flagged():
    radar = player_radar(_player_seasons(), "4", 2024, min_minutes=900)

    stats = radar["stats"].set_index("metric")
    assert radar["below_threshold"] is True
    assert radar["pool_size"] == 3                       # he doesn't join the pool
    assert stats.loc["xg", "per_90"] == pytest.approx(0.4)
    assert stats.loc["xg", "percentile"] == pytest.approx(100.0)


def test_an_unknown_player_or_season_raises_not_found():
    with pytest.raises(NotFound):
        player_radar(_player_seasons(), "999", 2024, min_minutes=900)
    with pytest.raises(NotFound):
        player_radar(_player_seasons(), "5", 2023, min_minutes=900)


def test_players_like_him_come_from_his_position_group_and_never_include_him():
    result = players_like(_player_seasons(), "1", 2024, min_minutes=900)

    assert result["eligible"] is True
    assert set(result["players"]["player_id"]) == {"2", "3"}


def test_a_player_below_the_threshold_has_no_lookalikes():
    result = players_like(_player_seasons(), "4", 2024, min_minutes=900)

    assert result["eligible"] is False
    assert result["players"].empty


def test_lineup_effects_are_withheld_with_the_reason():
    status = lineup_effect_status(_player_seasons(), "1")

    assert status == {"player_id": "1", "status": "withheld", "reason": WITHHELD_REASON}
    with pytest.raises(NotFound):
        lineup_effect_status(_player_seasons(), "999")
```

- [ ] **Step 2: Run the tests to see them fail**

Run: `.Reds/Scripts/python -m pytest backend/tests/test_analysis_profiles.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'backend.analysis.profiles'`

- [ ] **Step 3: Commit the failing tests**

```bash
git add backend/tests/test_analysis_profiles.py
git commit -m "test: player radar, players like him, withheld lineup effects"
```

- [ ] **Step 4: Write the implementation**

```python
# backend/analysis/profiles.py
"""The Player Profiles view: a radar of per-90 percentiles within the
player's own league and position group, the players most like him, and
the status of the adjusted lineup effects (withheld: they failed their
validation gate in Plan 2)."""

import math

import pandas as pd

from backend.analysis.errors import NotFound
from backend.analysis.scouting import percentile_ranks, primary_position, similar_players

RADAR_METRICS = ("xg", "xa", "key_passes", "xg_chain", "xg_buildup")

WITHHELD_REASON = (
    "Adjusted lineup effects did not beat a model with no player information on "
    "held-out matches, so per-player numbers are not shown (Plan 2, Task 11)."
)


def _player_row(player_seasons: pd.DataFrame, player_id, season: int) -> pd.Series:
    rows = player_seasons[(player_seasons["player_id"] == player_id) & (player_seasons["season"] == season)]
    if rows.empty:
        raise NotFound(f"no player {player_id!r} in season {season}")
    return rows.iloc[0]


def player_radar(player_seasons: pd.DataFrame, player_id, season: int, min_minutes: int) -> dict:
    """Per-90 output on five Understat stats, each with a percentile among
    Premier League players in the same position group that season who clear
    `min_minutes`. A player below the threshold is still ranked against that
    pool, without joining it, and flagged."""
    player = _player_row(player_seasons, player_id, season)
    group = primary_position(player["position"])

    stats = []
    pool_size = 0
    for metric in RADAR_METRICS:
        pool = percentile_ranks(player_seasons, season, group, metric, min_minutes)
        pool_size = len(pool)
        per_90 = player[metric] / player["minutes"] * 90 if player["minutes"] else math.nan
        in_pool = pool[pool["player_id"] == player_id]
        if not in_pool.empty:
            percentile = float(in_pool.iloc[0]["percentile"])
        elif math.isnan(per_90):
            percentile = math.nan
        else:
            with_him = pd.concat([pool["per_90"], pd.Series([per_90])], ignore_index=True)
            percentile = float(with_him.rank(pct=True).iloc[-1] * 100)
        stats.append({"metric": metric, "per_90": per_90, "percentile": percentile})

    return {
        "player_id": player_id,
        "player": player["player"],
        "team": player["team"],
        "season": season,
        "position_group": group,
        "minutes": int(player["minutes"]),
        "below_threshold": bool(player["minutes"] < min_minutes),
        "pool_size": pool_size,
        "stats": pd.DataFrame(stats),
    }


def players_like(player_seasons: pd.DataFrame, player_id, season: int, min_minutes: int, top_n: int = 10) -> dict:
    """The players with the most similar per-90 profile (scouting.similar_players).
    A player below the threshold has no lookalikes rather than noisy ones."""
    player = _player_row(player_seasons, player_id, season)
    return {
        "player_id": player_id,
        "season": season,
        "eligible": bool(player["minutes"] >= min_minutes),
        "players": similar_players(player_seasons, player_id, season, min_minutes, top_n),
    }


def lineup_effect_status(player_seasons: pd.DataFrame, player_id) -> dict:
    """Adjusted lineup effects stay withheld until a model passes the gate."""
    if not (player_seasons["player_id"] == player_id).any():
        raise NotFound(f"no player {player_id!r}")
    return {"player_id": player_id, "status": "withheld", "reason": WITHHELD_REASON}
```

- [ ] **Step 5: Run the tests to see them pass**

Run: `.Reds/Scripts/python -m pytest backend/tests/test_analysis_profiles.py -v`
Expected: 6 passed

- [ ] **Step 6: Commit**

```bash
git add backend/analysis/profiles.py
git commit -m "feat: player radar, players like him, withheld lineup-effect status"
```

---

### Task 11: On/off over the player's Liverpool career

**Written by:** Claude

**Files:**
- Modify: `backend/analysis/onoff.py`
- Test: `backend/tests/test_analysis_onoff_summary.py`

**Interfaces:**
- Consumes: existing `raw_onoff`; `liverpool_side`, `season_start_year`, `NotFound` (Task 1)
- Produces: `ONOFF_METRICS = ("goals_for", "goals_against", "xg", "xga", "ppda")`, `ONOFF_LABEL: str`; `onoff_summary(player_id, matches, rosters, min_matches, manager=None, season=None) -> dict` with `player_id, first_appearance, last_appearance, manager, season, with_matches, without_matches, without_by_season (season → count), below_threshold, metrics` (DataFrame `metric, with_player_mean, without_player_mean, difference`)

- [ ] **Step 1: Write the failing tests**

```python
# backend/tests/test_analysis_onoff_summary.py
from datetime import date

import pandas as pd
import pytest

from backend.analysis.errors import NotFound
from backend.analysis.onoff import ONOFF_METRICS, onoff_summary

PLAYER = "7"
PLAYED = [3, 4, 5, 6, 7, 8, 11]  # arrives for match 3; misses 9 and 10


def _matches():
    """Six league matches under Klopp (2023-24), six under Slot (2024-25),
    and a cup match with no Understat data inside the player's career."""
    rows = []
    for i in range(12):
        start = pd.Timestamp("2023-08-12") if i < 6 else pd.Timestamp("2024-08-17")
        rows.append({
            "date": start + pd.Timedelta(days=7 * (i % 6)),
            "season": "2023-2024" if i < 6 else "2024-2025",
            "manager": "Klopp" if i < 6 else "Slot",
            "understat_match_id": str(100 + i), "venue": "Home",
            "goals_for": 2, "goals_against": 1, "xg": 1.0 + 0.1 * i, "xga": 1.0, "ppda": 10.0,
        })
    rows.append({
        "date": pd.Timestamp("2023-11-08"), "season": "2023-2024", "manager": "Klopp",
        "understat_match_id": None, "venue": "Home",
        "goals_for": 3, "goals_against": 0, "xg": float("nan"), "xga": float("nan"), "ppda": float("nan"),
    })
    return pd.DataFrame(rows)


def _rosters():
    return pd.DataFrame([(str(100 + i), "h", PLAYER, 90) for i in PLAYED],
                        columns=["understat_match_id", "side", "player_id", "minutes"])


def test_the_window_runs_from_his_first_to_his_last_appearance():
    result = onoff_summary(PLAYER, _matches(), _rosters(), min_matches=2)

    assert result["first_appearance"] == date(2023, 9, 2)   # match 3, not the season's first
    assert result["last_appearance"] == date(2024, 9, 21)   # match 11
    assert result["with_matches"] == 7
    assert result["without_matches"] == 2                   # 9 and 10; 0-2 were before he arrived


def test_without_him_matches_are_counted_per_season():
    result = onoff_summary(PLAYER, _matches(), _rosters(), min_matches=2)

    assert result["without_by_season"] == {2024: 2}


def test_every_metric_compares_with_and_without_him():
    result = onoff_summary(PLAYER, _matches(), _rosters(), min_matches=2)

    metrics = result["metrics"].set_index("metric")
    assert list(result["metrics"]["metric"]) == list(ONOFF_METRICS)
    assert metrics.loc["xg", "with_player_mean"] == pytest.approx(11.4 / 7)
    assert metrics.loc["xg", "without_player_mean"] == pytest.approx(1.95)
    assert result["below_threshold"] is False


def test_a_manager_filter_narrows_the_window():
    result = onoff_summary(PLAYER, _matches(), _rosters(), min_matches=2, manager="Slot")

    assert result["with_matches"] == 4
    assert result["without_matches"] == 2
    assert result["manager"] == "Slot"


def test_a_season_filter_narrows_the_window():
    result = onoff_summary(PLAYER, _matches(), _rosters(), min_matches=2, season=2023)

    assert result["with_matches"] == 3
    assert result["without_matches"] == 0
    assert result["without_by_season"] == {}
    assert result["below_threshold"] is True


def test_a_small_group_on_either_side_is_flagged():
    result = onoff_summary(PLAYER, _matches(), _rosters(), min_matches=3)

    assert result["below_threshold"] is True  # only 2 matches without him


def test_a_player_who_never_played_raises_not_found():
    with pytest.raises(NotFound):
        onoff_summary("999", _matches(), _rosters(), min_matches=2)
```

- [ ] **Step 2: Run the tests to see them fail**

Run: `.Reds/Scripts/python -m pytest backend/tests/test_analysis_onoff_summary.py -v`
Expected: FAIL with `ImportError: cannot import name 'ONOFF_METRICS'`

- [ ] **Step 3: Commit the failing tests**

```bash
git add backend/tests/test_analysis_onoff_summary.py
git commit -m "test: on/off over the player's Liverpool career"
```

- [ ] **Step 4: Write the implementation** (append to `backend/analysis/onoff.py`, and add `from backend.analysis.conventions import liverpool_side, season_start_year` and `from backend.analysis.errors import NotFound` to its imports)

```python
ONOFF_METRICS = ("goals_for", "goals_against", "xg", "xga", "ppda")
ONOFF_LABEL = (
    "Correlation, not causation: matches with and without a player also differ "
    "in opponents and teammates."
)


def onoff_summary(
    player_id,
    matches: pd.DataFrame,
    rosters: pd.DataFrame,
    min_matches: int,
    manager: str | None = None,
    season: int | None = None,
) -> dict:
    """Raw on/off for every panel metric over the player's Liverpool career:
    from his first appearance to his last, across managers. Matches before
    he arrived or after he left never count as 'without him'. `manager` and
    `season` narrow the window. Returns how many 'without him' matches came
    from each season, so a group concentrated in one odd season is visible
    (33 of van Dijk's 47 come from 2020-21)."""
    covered = matches[matches["understat_match_id"].notna()]
    sides = covered[["understat_match_id"]].assign(side=liverpool_side(covered["venue"]).values)
    liverpool_rosters = rosters.merge(sides, on=["understat_match_id", "side"])
    played = set(liverpool_rosters.loc[
        (liverpool_rosters["player_id"] == player_id) & (liverpool_rosters["minutes"] > 0),
        "understat_match_id",
    ])
    if not played:
        raise NotFound(f"no Liverpool league appearances for player {player_id!r}")

    played_dates = pd.to_datetime(covered.loc[covered["understat_match_id"].isin(played), "date"])
    first, last = played_dates.min(), played_dates.max()
    dates = pd.to_datetime(matches["date"])
    window = matches[(dates >= first) & (dates <= last)]
    if manager is not None:
        window = window[window["manager"] == manager]
    if season is not None:
        window = window[window["season"].map(season_start_year) == season]

    results = [raw_onoff(player_id, window, rosters, metric) for metric in ONOFF_METRICS]

    window_covered = window[window["understat_match_id"].notna()]
    without = window_covered[~window_covered["understat_match_id"].isin(played)]
    without_by_season = {
        int(year): int(count)
        for year, count in without["season"].map(season_start_year).value_counts().sort_index().items()
    }

    with_n, without_n = results[0]["with_n"], results[0]["without_n"]
    return {
        "player_id": player_id,
        "first_appearance": first.date(),
        "last_appearance": last.date(),
        "manager": manager,
        "season": season,
        "with_matches": with_n,
        "without_matches": without_n,
        "without_by_season": without_by_season,
        "below_threshold": bool(
            with_n < min_matches or without_n < min_matches or results[0]["below_threshold"]
        ),
        "metrics": pd.DataFrame([
            {key: result[key] for key in ("metric", "with_player_mean", "without_player_mean", "difference")}
            for result in results
        ]),
    }
```

- [ ] **Step 5: Run the tests to see them pass**

Run: `.Reds/Scripts/python -m pytest backend/tests/test_analysis_onoff_summary.py backend/tests/test_analysis_onoff.py -v`
Expected: all passed (7 new, the existing on/off tests unchanged)

- [ ] **Step 6: Commit**

```bash
git add backend/analysis/onoff.py
git commit -m "feat: on/off over the player's Liverpool career, with per-season counts"
```

---

### Task 12: Liverpool's unit weaknesses

**Written by:** Claude

**Files:**
- Modify: `backend/analysis/scouting.py`
- Test: `backend/tests/test_analysis_scouting_units.py`

**Interfaces:**
- Consumes: existing `primary_position`; `LIVERPOOL`, `includes_liverpool`, `liverpool_side`, `season_start_year`, `NotFound` (Task 1)
- Produces:
  - `UNIT_POSITIONS = {"forwards": "F", "midfield": "M", "defence": "D"}`
  - `UNIT_METRICS: dict[str, tuple[str, ...]]` (forwards: goals, npxg, xg, shots, xa, key_passes; midfield: xa, key_passes, xg_chain, xg_buildup, npxg; defence: xg_buildup, xg_chain)
  - `SCOUTING_LABEL: str`
  - `_liverpool_player_totals(matches, rosters, shots, season) -> pd.DataFrame` (`player_id, minutes` and every unit stat, summed over Liverpool's league matches that season; also used by Task 15)
  - `unit_weaknesses(player_seasons, rosters, shots, matches, season) -> dict` with `season, movers_excluded, weaknesses` (DataFrame `unit, metric, liverpool_per_90, league_median_per_90, rank, clubs`, weakest first)

- [ ] **Step 1: Write the failing tests**

```python
# backend/tests/test_analysis_scouting_units.py
import pandas as pd
import pytest

from backend.analysis.errors import NotFound
from backend.analysis.scouting import unit_weaknesses

ROSTER_STATS = ["goals", "shots", "key_passes", "xg", "xa", "xg_chain", "xg_buildup"]


def _season_row(player_id, team, position, minutes, **stats):
    row = {"season": 2024, "player_id": player_id, "player": f"Player {player_id}",
           "team": team, "position": position, "minutes": minutes}
    for stat in ROSTER_STATS:
        row[stat] = stats.get(stat, 0)
    row["npxg"] = stats.get("npxg", row["xg"])
    return row


def _player_seasons():
    return pd.DataFrame([
        # Liverpool's season totals are never used for Liverpool's units -
        # big numbers here prove it.
        _season_row("L1", "Liverpool", "F S", 900, goals=50, xg=40.0),
        _season_row("L2", "Southampton,Liverpool", "D", 1800, xg_buildup=20.0),
        _season_row("L3", "Liverpool", "M", 900, key_passes=99),
        _season_row("LG", "Liverpool", "GK", 900),
        _season_row("A1", "Arsenal", "F", 900, goals=5, xg=4.5),
        _season_row("A2", "Arsenal", "M", 900, key_passes=20),
        _season_row("A3", "Arsenal", "D", 900, xg_buildup=3.0),
        _season_row("C1", "Chelsea", "F", 900, goals=10, xg=9.0),
        _season_row("C2", "Chelsea", "M", 900, key_passes=15),
        _season_row("C3", "Chelsea", "D", 900, xg_buildup=6.0),
        _season_row("M1", "Arsenal,Chelsea", "F", 900, goals=30, xg=30.0),  # can't be split by club
    ])


def _roster(match_id, side, player_id, minutes=90, **stats):
    row = {"understat_match_id": match_id, "side": side, "player_id": player_id, "minutes": minutes}
    for stat in ROSTER_STATS:
        row[stat] = stats.get(stat, 0)
    return row


def _rosters():
    return pd.DataFrame([
        _roster("501", "h", "L1", goals=1, xg=1.1),
        _roster("502", "h", "L1", goals=1, xg=0.2),
        _roster("501", "h", "L2", xg_buildup=0.5),
        _roster("502", "h", "L2", xg_buildup=0.5),
        _roster("501", "h", "L3", key_passes=1),
        _roster("502", "h", "L3", key_passes=1),
        _roster("501", "h", "LG"),
        _roster("501", "a", "X9", goals=5, xg=5.0),   # the opponent's player
        _roster("401", "h", "L1", goals=9, xg=9.0),   # last season
    ])


def _matches():
    return pd.DataFrame([
        {"season": "2024-2025", "understat_match_id": "501", "venue": "Home"},
        {"season": "2024-2025", "understat_match_id": "502", "venue": "Home"},
        {"season": "2023-2024", "understat_match_id": "401", "venue": "Home"},
        {"season": "2024-2025", "understat_match_id": None, "venue": "Neutral"},  # a cup final
    ])


def _shots():
    return pd.DataFrame([
        ("501", "L1", 0.8, "Penalty"),
        ("501", "L1", 0.3, "OpenPlay"),
        ("502", "L1", 0.2, "OpenPlay"),
        ("501", "X9", 0.7, "OpenPlay"),
    ], columns=["understat_match_id", "player_id", "xg", "situation"])


def _weakness(result, unit, metric):
    rows = result["weaknesses"]
    return rows[(rows["unit"] == unit) & (rows["metric"] == metric)].iloc[0]


def _result():
    return unit_weaknesses(_player_seasons(), _rosters(), _shots(), _matches(), 2024)


def test_liverpools_units_are_added_up_match_by_match():
    forwards_npxg = _weakness(_result(), "forwards", "npxg")

    assert forwards_npxg["liverpool_per_90"] == pytest.approx(0.25)  # (0.3 + 0.2) / 180 * 90: no penalty
    assert forwards_npxg["rank"] == 3
    assert forwards_npxg["clubs"] == 3


def test_a_player_who_moved_counts_only_his_liverpool_matches():
    defence_buildup = _weakness(_result(), "defence", "xg_buildup")

    assert defence_buildup["liverpool_per_90"] == pytest.approx(0.5)  # not his 20.0 season total
    assert defence_buildup["rank"] == 2


def test_other_clubs_leave_out_players_who_moved_and_say_how_many():
    result = _result()

    assert result["movers_excluded"] == 2
    assert _weakness(result, "forwards", "goals")["league_median_per_90"] == pytest.approx(1.0)


def test_weaknesses_come_weakest_first_and_cover_three_units_only():
    weaknesses = _result()["weaknesses"]

    assert list(weaknesses["rank"]) == sorted(weaknesses["rank"], reverse=True)
    assert set(weaknesses["unit"]) == {"forwards", "midfield", "defence"}  # no goalkeepers
    assert set(weaknesses.loc[weaknesses["unit"] == "defence", "metric"]) == {"xg_buildup", "xg_chain"}


def test_an_unknown_season_raises_not_found():
    with pytest.raises(NotFound):
        unit_weaknesses(_player_seasons(), _rosters(), _shots(), _matches(), 1999)
```

- [ ] **Step 2: Run the tests to see them fail**

Run: `.Reds/Scripts/python -m pytest backend/tests/test_analysis_scouting_units.py -v`
Expected: FAIL with `ImportError: cannot import name 'unit_weaknesses'`

- [ ] **Step 3: Commit the failing tests**

```bash
git add backend/tests/test_analysis_scouting_units.py
git commit -m "test: Liverpool's unit weaknesses against the other clubs"
```

- [ ] **Step 4: Write the implementation** (append to `backend/analysis/scouting.py`, and add `from backend.analysis.conventions import LIVERPOOL, includes_liverpool, liverpool_side, season_start_year` and `from backend.analysis.errors import InvalidChoice, NotFound` to its imports)

```python
UNIT_POSITIONS = {"forwards": "F", "midfield": "M", "defence": "D"}
POSITION_UNITS = {position: unit for unit, position in UNIT_POSITIONS.items()}

# Each unit is judged only on stats that fit its job - otherwise "defenders
# don't score enough" would come out as a weakness.
UNIT_METRICS = {
    "forwards": ("goals", "npxg", "xg", "shots", "xa", "key_passes"),
    "midfield": ("xa", "key_passes", "xg_chain", "xg_buildup", "npxg"),
    "defence": ("xg_buildup", "xg_chain"),
}
UNIT_STATS = sorted({stat for stats in UNIT_METRICS.values() for stat in stats})

SCOUTING_LABEL = (
    "Understat measures attack and build-up only, so defensive and pressing "
    "weaknesses cannot show up here."
)


def _liverpool_player_totals(matches: pd.DataFrame, rosters: pd.DataFrame, shots: pd.DataFrame,
                             season: int) -> pd.DataFrame:
    """Each Liverpool player's minutes and unit stats, added up over
    Liverpool's league matches that season from the match rosters - so a
    player who moved mid-season counts for exactly his Liverpool matches.
    npxG per match is the xG of his non-penalty shots. For players who
    didn't move, these sums equal Understat's season totals (checked on
    all 247 such player-seasons; npxG to within 0.0001, since it is
    rebuilt shot by shot)."""
    covered = matches[matches["understat_match_id"].notna()]
    covered = covered[covered["season"].map(season_start_year) == season]
    sides = covered[["understat_match_id"]].assign(side=liverpool_side(covered["venue"]).values)
    played = rosters.merge(sides, on=["understat_match_id", "side"])
    non_penalty = (
        shots[shots["situation"] != "Penalty"]
        .groupby(["understat_match_id", "player_id"])["xg"].sum()
        .rename("npxg").reset_index()
    )
    played = played.merge(non_penalty, on=["understat_match_id", "player_id"], how="left")
    played["npxg"] = played["npxg"].fillna(0.0)
    return played.groupby("player_id")[["minutes", *UNIT_STATS]].sum().reset_index()


def unit_weaknesses(player_seasons: pd.DataFrame, rosters: pd.DataFrame, shots: pd.DataFrame,
                    matches: pd.DataFrame, season: int) -> dict:
    """Liverpool's forwards, midfield and defence ranked (1-20) against the
    same unit at every other club, per 90 minutes, on the stats that fit
    each unit's job - weakest first. A unit's per-90 is its total output
    over its total minutes, counting everyone who played in it. Other clubs
    use season totals and leave out players who moved mid-season (their
    totals can't be split by club); the count left out is returned."""
    season_rows = player_seasons[player_seasons["season"] == season]
    if season_rows.empty:
        raise NotFound(f"no player data for season {season}")
    is_mover = season_rows["team"].str.contains(",", regex=False)
    units = season_rows["position"].map(primary_position).map(POSITION_UNITS)

    others = season_rows[~is_mover & (season_rows["team"] != LIVERPOOL)].assign(unit=units)
    other_totals = others.dropna(subset=["unit"]).groupby(["team", "unit"])[["minutes", *UNIT_STATS]].sum().reset_index()

    liverpool_rows = season_rows[season_rows["team"].map(includes_liverpool)]
    unit_of = dict(zip(liverpool_rows["player_id"], units[liverpool_rows.index]))
    liverpool_players = _liverpool_player_totals(matches, rosters, shots, season)
    liverpool_players["unit"] = liverpool_players["player_id"].map(unit_of)
    liverpool_totals = (
        liverpool_players.dropna(subset=["unit"])
        .groupby("unit")[["minutes", *UNIT_STATS]].sum().reset_index()
        .assign(team=LIVERPOOL)
    )

    table = pd.concat([other_totals, liverpool_totals], ignore_index=True)
    rows = []
    for unit, metrics in UNIT_METRICS.items():
        unit_table = table[table["unit"] == unit]
        is_liverpool = unit_table["team"] == LIVERPOOL
        if not is_liverpool.any():
            continue
        for metric in metrics:
            per_90 = unit_table[metric] / unit_table["minutes"] * 90
            ranks = per_90.rank(ascending=False, method="min")  # tied clubs share the better rank
            rows.append({
                "unit": unit,
                "metric": metric,
                "liverpool_per_90": float(per_90[is_liverpool].iloc[0]),
                "league_median_per_90": float(per_90.median()),
                "rank": int(ranks[is_liverpool].iloc[0]),
                "clubs": int(len(unit_table)),
            })

    weaknesses = pd.DataFrame(rows).sort_values("rank", ascending=False, kind="stable").reset_index(drop=True)
    return {"season": season, "movers_excluded": int(is_mover.sum()), "weaknesses": weaknesses}
```

- [ ] **Step 5: Run the tests to see them pass**

Run: `.Reds/Scripts/python -m pytest backend/tests/test_analysis_scouting_units.py backend/tests/test_analysis_scouting.py -v`
Expected: all passed (5 new, the existing scouting tests unchanged)

- [ ] **Step 6: Commit**

```bash
git add backend/analysis/scouting.py
git commit -m "feat: Liverpool's unit weaknesses, Liverpool's totals added up match by match"
```

---

### Task 13: Scouting targets for a weakness

**Written by:** Claude

**Files:**
- Modify: `backend/analysis/scouting.py`
- Test: `backend/tests/test_analysis_scouting_units.py`

**Interfaces:**
- Consumes: `UNIT_METRICS`, `UNIT_POSITIONS` (Task 12); existing `percentile_ranks`; `includes_liverpool`, `InvalidChoice`, `NotFound` (Task 1)
- Produces: `weakness_targets(player_seasons, season, unit, metric, min_minutes, top_n=10) -> pd.DataFrame` with `player_id, player, team, per_90, percentile, other_percentiles` (dict: each of the unit's other stats → percentile), best first

- [ ] **Step 1: Write the failing tests** (append to `backend/tests/test_analysis_scouting_units.py`; add `weakness_targets` to the `scouting` import and `InvalidChoice` to the `errors` import)

```python
def _forwards():
    return pd.DataFrame([
        _season_row("L1", "Liverpool", "F", 900, npxg=9.0),
        _season_row("L2", "Southampton,Liverpool", "F", 900, npxg=1.0),
        _season_row("A1", "Arsenal", "F", 900, npxg=8.0),
        _season_row("C1", "Chelsea", "F", 900, npxg=4.0),
        _season_row("M1", "Chelsea,Arsenal", "F", 900, npxg=6.0),   # moved: still a target
        _season_row("C2", "Chelsea", "F", 450, npxg=9.0),           # below the minutes threshold
    ])


def test_targets_are_other_clubs_players_ranked_on_the_weak_stat():
    targets = weakness_targets(_forwards(), 2024, "forwards", "npxg", min_minutes=900)

    assert list(targets["player_id"]) == ["A1", "M1", "C1"]
    assert list(targets["percentile"]) == pytest.approx([80.0, 60.0, 40.0])  # pool includes Liverpool's


def test_each_target_shows_his_percentiles_on_the_units_other_stats():
    targets = weakness_targets(_forwards(), 2024, "forwards", "npxg", min_minutes=900)

    assert set(targets.iloc[0]["other_percentiles"]) == {"goals", "xg", "shots", "xa", "key_passes"}


def test_top_n_limits_the_list():
    targets = weakness_targets(_forwards(), 2024, "forwards", "npxg", min_minutes=900, top_n=1)

    assert list(targets["player_id"]) == ["A1"]


def test_an_unknown_unit_or_a_stat_the_unit_is_not_judged_on_is_rejected():
    with pytest.raises(InvalidChoice):
        weakness_targets(_forwards(), 2024, "goalkeepers", "npxg", min_minutes=900)
    with pytest.raises(InvalidChoice):
        weakness_targets(_forwards(), 2024, "defence", "goals", min_minutes=900)


def test_an_unknown_season_raises_not_found_for_targets():
    with pytest.raises(NotFound):
        weakness_targets(_forwards(), 1999, "forwards", "npxg", min_minutes=900)
```

- [ ] **Step 2: Run the tests to see them fail**

Run: `.Reds/Scripts/python -m pytest backend/tests/test_analysis_scouting_units.py -v`
Expected: FAIL with `ImportError: cannot import name 'weakness_targets'`

- [ ] **Step 3: Commit the failing tests**

```bash
git add backend/tests/test_analysis_scouting_units.py
git commit -m "test: scouting targets for one of Liverpool's weaknesses"
```

- [ ] **Step 4: Write the implementation** (append to `backend/analysis/scouting.py`)

```python
def weakness_targets(player_seasons: pd.DataFrame, season: int, unit: str, metric: str,
                     min_minutes: int, top_n: int = 10) -> pd.DataFrame:
    """For one weakness (a unit and a stat), the best players at other clubs:
    ranked by percentile on that stat among everyone in the position group
    who clears `min_minutes`, Liverpool's players included in the pool but
    never returned. Players who moved mid-season are included - a player's
    per-90 belongs to him. Each target also carries his percentiles on the
    unit's other stats, so a one-dimensional profile is visible."""
    if unit not in UNIT_METRICS:
        raise InvalidChoice(f"unknown unit {unit!r}; choose one of {', '.join(UNIT_METRICS)}")
    if metric not in UNIT_METRICS[unit]:
        raise InvalidChoice(
            f"{unit} are not judged on {metric!r}; choose one of {', '.join(UNIT_METRICS[unit])}"
        )
    if not (player_seasons["season"] == season).any():
        raise NotFound(f"no player data for season {season}")

    position = UNIT_POSITIONS[unit]
    ranked = percentile_ranks(player_seasons, season, position, metric, min_minutes)
    targets = (
        ranked[~ranked["team"].map(includes_liverpool)]
        .sort_values("percentile", ascending=False, kind="stable")
        .head(top_n)
        .reset_index(drop=True)
    )
    others = {
        other: percentile_ranks(player_seasons, season, position, other, min_minutes)
        .set_index("player_id")["percentile"]
        for other in UNIT_METRICS[unit] if other != metric
    }
    targets["other_percentiles"] = [
        {other: float(percentiles[player_id]) for other, percentiles in others.items()}
        for player_id in targets["player_id"]
    ]
    return targets
```

- [ ] **Step 5: Run the tests to see them pass**

Run: `.Reds/Scripts/python -m pytest backend/tests/test_analysis_scouting_units.py -v`
Expected: 10 passed

- [ ] **Step 6: Commit**

```bash
git add backend/analysis/scouting.py
git commit -m "feat: scouting targets for one of Liverpool's weaknesses"
```

---

### Task 14: Lists for the dashboard's pickers

**Written by:** Claude

**Files:**
- Create: `backend/analysis/meta.py`
- Test: `backend/tests/test_analysis_meta.py`

**Interfaces:**
- Consumes: `includes_liverpool`, `season_start_year`, `NotFound` (Task 1); existing `primary_position`
- Produces:
  - `season_list(matches) -> pd.DataFrame` with `season, label, managers` (managers in the order they managed that season)
  - `match_list(matches, season) -> pd.DataFrame` with `MATCH_LIST_COLUMNS = ["date", "opponent", "competition", "venue", "result", "goals_for", "goals_against", "manager", "has_understat_data"]`, by date
  - `squad(player_seasons, season) -> pd.DataFrame` with `player_id, player, position, minutes`, most minutes first

- [ ] **Step 1: Write the failing tests**

```python
# backend/tests/test_analysis_meta.py
import pandas as pd
import pytest

from backend.analysis.errors import NotFound
from backend.analysis.meta import MATCH_LIST_COLUMNS, match_list, season_list, squad


def _matches():
    def row(date, season, manager, competition, understat_id):
        return {"date": pd.Timestamp(date), "season": season, "manager": manager, "competition": competition,
                "opponent": "Opponent", "venue": "Home", "result": "W", "goals_for": 2, "goals_against": 0,
                "understat_match_id": understat_id}
    return pd.DataFrame([
        row("2024-09-25", "2024-2025", "Slot", "EFL Cup", None),
        row("2024-08-17", "2024-2025", "Slot", "Premier League", "2"),
        row("2023-08-12", "2023-2024", "Klopp", "Premier League", "1"),
        row("2026-05-24", "2025-2026", "Slot", "Premier League", "4"),
        row("2026-06-20", "2025-2026", "Iraola", "Club Friendly Cup", None),
    ])


def test_season_list_labels_each_season_and_names_its_managers_in_order():
    seasons = season_list(_matches())

    assert list(seasons["season"]) == [2023, 2024, 2025]
    assert list(seasons["label"]) == ["2023-24", "2024-25", "2025-26"]
    assert seasons.iloc[2]["managers"] == ["Slot", "Iraola"]


def test_match_list_gives_a_seasons_matches_by_date():
    listed = match_list(_matches(), 2024)

    assert list(listed.columns) == MATCH_LIST_COLUMNS
    assert list(listed["competition"]) == ["Premier League", "EFL Cup"]
    assert list(listed["has_understat_data"]) == [True, False]


def test_match_list_for_an_unknown_season_raises_not_found():
    with pytest.raises(NotFound):
        match_list(_matches(), 1999)


def _player_seasons():
    return pd.DataFrame([
        (2024, "1", "Regular", "Liverpool", "F S", 2500),
        (2024, "2", "Arrived In January", "Southampton,Liverpool", "D", 1200),
        (2024, "3", "Rotation", "Liverpool", "M", 1800),
        (2024, "4", "Not Ours", "Arsenal", "M", 3000),
    ], columns=["season", "player_id", "player", "team", "position", "minutes"])


def test_squad_lists_liverpools_players_most_minutes_first():
    players = squad(_player_seasons(), 2024)

    assert list(players["player_id"]) == ["1", "3", "2"]
    assert list(players["position"]) == ["F", "M", "D"]


def test_squad_for_an_unknown_season_raises_not_found():
    with pytest.raises(NotFound):
        squad(_player_seasons(), 1999)
```

- [ ] **Step 2: Run the tests to see them fail**

Run: `.Reds/Scripts/python -m pytest backend/tests/test_analysis_meta.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'backend.analysis.meta'`

- [ ] **Step 3: Commit the failing tests**

```bash
git add backend/tests/test_analysis_meta.py
git commit -m "test: season, match and squad lists for the dashboard's pickers"
```

- [ ] **Step 4: Write the implementation**

```python
# backend/analysis/meta.py
"""The lists behind the dashboard's pickers: seasons, a season's matches,
and a season's Liverpool squad."""

import pandas as pd

from backend.analysis.conventions import includes_liverpool, season_start_year
from backend.analysis.errors import NotFound
from backend.analysis.scouting import primary_position

MATCH_LIST_COLUMNS = ["date", "opponent", "competition", "venue", "result",
                      "goals_for", "goals_against", "manager", "has_understat_data"]


def season_list(matches: pd.DataFrame) -> pd.DataFrame:
    """Every season with its label ('2025-26') and its managers, in the
    order they managed it."""
    dated = matches.assign(
        season_year=matches["season"].map(season_start_year),
        _date=pd.to_datetime(matches["date"]),
    ).sort_values("_date")
    rows = [
        {"season": int(year), "label": f"{year}-{(year + 1) % 100:02d}",
         "managers": list(dict.fromkeys(group["manager"]))}
        for year, group in dated.groupby("season_year", sort=True)
    ]
    return pd.DataFrame(rows)


def match_list(matches: pd.DataFrame, season: int) -> pd.DataFrame:
    """One season's matches by date, all competitions, marking which ones
    have Understat data (and so a diagnosis)."""
    in_season = matches[matches["season"].map(season_start_year) == season]
    if in_season.empty:
        raise NotFound(f"no matches in season {season}")
    listed = in_season.assign(
        date=pd.to_datetime(in_season["date"]),
        has_understat_data=in_season["understat_match_id"].notna(),
    ).sort_values("date")
    return listed[MATCH_LIST_COLUMNS].reset_index(drop=True)


def squad(player_seasons: pd.DataFrame, season: int) -> pd.DataFrame:
    """Liverpool's players that season (mid-season arrivals included), most
    minutes first."""
    in_season = player_seasons[
        (player_seasons["season"] == season) & player_seasons["team"].map(includes_liverpool)
    ]
    if in_season.empty:
        raise NotFound(f"no Liverpool players in season {season}")
    listed = in_season.assign(position=in_season["position"].map(primary_position))
    listed = listed.sort_values("minutes", ascending=False, kind="stable")
    return listed[["player_id", "player", "position", "minutes"]].reset_index(drop=True)
```

- [ ] **Step 5: Run the tests to see them pass**

Run: `.Reds/Scripts/python -m pytest backend/tests/test_analysis_meta.py -v`
Expected: 5 passed

- [ ] **Step 6: Commit**

```bash
git add backend/analysis/meta.py
git commit -m "feat: season, match and squad lists for the dashboard's pickers"
```

---

### Task 15: Real-data checks, the lineup gate re-run, and the Part A pull request

**Written by:** Claude (the comprehension checkpoint is yours)

**Files:**
- Create: `backend/tests/test_analysis_plan3_real_data.py`
- Modify: `pyproject.toml` (the `integration` marker's description)
- Modify: this plan (record the gate re-run result)

**Interfaces:**
- Consumes: `reconstruct_score` (Task 5), `match_diagnosis` (Task 6), `onoff_summary` (Task 11), `_liverpool_player_totals` (Task 12)

- [ ] **Step 1: Write the real-data tests**

```python
# backend/tests/test_analysis_plan3_real_data.py
"""Plan 3's analysis checked against the real database. Deselected by
default and in CI (no database there); run with `pytest -m integration`."""

import pytest

from backend.analysis.conventions import LIVERPOOL
from backend.analysis.data import (
    load_league_matches,
    load_matches,
    load_player_seasons,
    load_rosters,
    load_shots,
)
from backend.analysis.diagnosis import match_diagnosis
from backend.analysis.lineup import reconstruct_score
from backend.analysis.onoff import onoff_summary
from backend.analysis.scouting import _liverpool_player_totals
from backend.config import load_settings

pytestmark = pytest.mark.integration

STATS = ("minutes", "goals", "shots", "key_passes", "xg", "xa", "npxg", "xg_chain", "xg_buildup")


@pytest.fixture(scope="module")
def db_path():
    return load_settings().db_path


def test_the_own_goal_rule_reproduces_every_league_score(db_path):
    shots = load_shots(db_path)
    scores = load_league_matches(db_path).set_index("understat_match_id")

    wrong = [
        match_id for match_id, match_shots in shots.groupby("understat_match_id")
        if reconstruct_score(match_shots, minute=200)
        != (int(scores.loc[match_id, "home_goals"]), int(scores.loc[match_id, "away_goals"]))
    ]

    assert wrong == []


def test_match_by_match_totals_equal_season_totals_for_players_who_stayed(db_path):
    matches, rosters, shots = load_matches(db_path), load_rosters(db_path), load_shots(db_path)
    stayed = load_player_seasons(db_path)
    stayed = stayed[stayed["team"] == LIVERPOOL]

    checked = 0
    for season, players in stayed.groupby("season"):
        totals = _liverpool_player_totals(matches, rosters, shots, season).set_index("player_id")
        for _, player in players.iterrows():
            for stat in STATS:
                # npxG is rebuilt by adding up individual shots, so it can differ
                # from Understat's season figure in the fifth decimal place
                # (at most 0.000012); every other stat matches exactly.
                tolerance = 1e-4 if stat == "npxg" else 1e-9
                assert totals.loc[player["player_id"], stat] == pytest.approx(player[stat], abs=tolerance), (
                    season, player["player"], stat)
            checked += 1

    assert checked == 247


def test_salahs_career_window_has_27_league_matches_without_him(db_path):
    result = onoff_summary("1250", load_matches(db_path), load_rosters(db_path), min_matches=10)

    assert result["without_matches"] == 27
    assert result["below_threshold"] is False


def test_man_city_away_2025_flags_the_press_but_not_the_structure(db_path):
    result = match_diagnosis(load_matches(db_path), "2025-02-23", flag_z=2.0)

    assert result["available"] is True
    assert result["metrics"][0]["metric"] == "ppda"
    assert result["press_dropped_off"] is True
    assert result["structure_likely_broke"] is False


def test_a_cut_off_of_two_flags_about_one_league_match_in_six(db_path):
    matches = load_matches(db_path)
    flagged = total = 0
    for date in matches.loc[matches["understat_match_id"].notna(), "date"]:
        result = match_diagnosis(matches, date, flag_z=2.0)
        if not result["available"]:
            continue
        total += 1
        flagged += result["press_dropped_off"] or result["structure_likely_broke"]

    assert 0.12 <= flagged / total <= 0.20
```

- [ ] **Step 2: Fix the `integration` marker description** in `pyproject.toml` (it predates the database checks):

```toml
markers = [
  "integration: needs the real Understat site or the local database; run with `pytest -m integration`",
]
```

- [ ] **Step 3: Run the real-data tests**

Run: `.Reds/Scripts/python -m pytest -m integration backend/tests/test_analysis_plan3_real_data.py -v`
Expected: 5 passed

- [ ] **Step 4: Commit**

```bash
git add backend/tests/test_analysis_plan3_real_data.py pyproject.toml
git commit -m "test: Plan 3 analysis checked against the real database"
```

- [ ] **Step 5: Re-run the lineup-effects gate** (Task 5 changed the score-state controls for 30 matches)

Run: `.Reds/Scripts/python -m pytest -m integration -s backend/tests/test_analysis_lineup.py::test_player_lineup_effects_on_real_data`
Expected: PASS, printing `full_model_rmse=… no_player_model_rmse=… beats_no_player_model=…` (takes a few minutes).

Record the printed numbers under this step. If `beats_no_player_model` is now `True`, **stop and discuss with the user** before going on: un-withholding the effects is a new decision, not part of this plan.

Preview from the plan's scratch verification (2026-12-09): `full_model_rmse=1.4907 no_player_model_rmse=1.4057 beats_no_player_model=False alpha=100000.0` (Plan 2 had 1.4774 vs 1.4057). Still withheld; your run should print the same.

**Result (2026-12-25, on `feat/plan3-analysis` after the own-goal fix):** `full_model_rmse=1.4907 no_player_model_rmse=1.4057 beats_no_player_model=False alpha=100000.0`, identical to the preview. The own-goal fix made the full model slightly worse (1.4774 → 1.4907), and it still loses to the model with no player information, so the lineup effects stay withheld.

- [ ] **Step 6: Run the whole suite, offline and real-data**

Run: `.Reds/Scripts/python -m pytest -v` then `.Reds/Scripts/python -m pytest -m integration -v`
Expected: both all passed (the real-data run excludes the Understat site checks only if Understat is still down; note which ones in the pull request if so)

- [ ] **Step 7: Commit the recorded gate result**

```bash
git add docs/superpowers/plans/2026-12-09-redsahead-plan3-analysis-api.md
git commit -m "docs: record the lineup-effects gate re-run after the own-goal fix"
```

- [ ] **Step 8: Comprehension checkpoint (you answer, Claude checks)**

1. Why does `era_comparison` refuse to blend Premier League and Champions League possession, and what number from the data made the case?
2. `match_diagnosis` flagged the 2-0 win at Manchester City. Was that flag a mistake? What does it tell you, and what doesn't it?
3. Why does `unit_weaknesses` add up Liverpool's units match by match but use season totals for other clubs?
4. Why do the API's error handlers map `InvalidChoice` and not every `ValueError`?

- [ ] **Step 9: Push and open the Part A pull request (you)**

```bash
git push -u origin feat/plan3-analysis
```

Suggested pull request title: `Plan 3 Part A: fill the analysis gaps in all four views`. Suggested body:

```markdown
Fills every gap Plan 2 left in the four dashboard views, as designed in
docs/superpowers/specs/2026-12-09-redsahead-plan3-analysis-api-design.md.

- Era Comparison: one-call era comparison (league and Champions League kept apart), formation usage, opponent formations vs outcome.
- Match Diagnosis: two new diagnosis columns and "press dropped off" / "structure likely broke" flags (cut-off 2.0 in settings), xG timeline, shot map, lineup.
- Player Profiles: radar within position group, players like him, on/off over the player's Liverpool career with per-season counts, lineup effects still withheld.
- Scouting: Liverpool's unit weaknesses (Liverpool's totals added up match by match) and targets for a chosen weakness.
- Fix: `reconstruct_score` now counts own goals for the other team (it got 30 of 347 league scores wrong). Lineup-effects gate re-run: see the plan, Task 15.
- Real-data checks under the `integration` marker.
```

---

# Part B — the API (branch `feat/plan3-api`)

### Task 16: API foundation

**Written by:** Claude

**Files:**
- Modify: `pyproject.toml`
- Create: `backend/api/__init__.py`, `backend/api/routes/__init__.py` (both empty)
- Create: `backend/api/store.py`, `backend/api/cache.py`, `backend/api/convert.py`, `backend/api/deps.py`, `backend/api/schemas.py`, `backend/api/main.py`, `backend/api/routes/health.py`
- Create: `backend/tests/conftest.py`, `backend/tests/api_fixtures.py`
- Test: `backend/tests/test_api_foundation.py`

**Interfaces:**
- Produces:
  - `store.Store(matches, shots, rosters, player_seasons, loaded_at)`; `Store.load(db_path) -> Store`; `Store.table_sizes() -> dict[str, int]`
  - `cache.Cache().get_or_compute(key: tuple, compute: Callable) -> Any`
  - `convert.to_plain(value) -> Any` (DataFrames → lists of dicts; numpy → Python; NaN → `None`; `Timestamp` → `date`)
  - `deps.SEED = 2026`, `deps.get_store(request) -> Store`, `deps.get_cache(request) -> Cache`, `deps.get_settings() -> Settings`
  - `main.create_app() -> FastAPI`, `main.app`, `main.DEV_ORIGINS`
  - `schemas.HealthResponse`
  - `api_fixtures.fixture_store() -> Store`, constants `DETAILED_MATCH_DATE = "2024-11-02"`, `CUP_MATCH_DATE = "2024-09-25"`, `PLAYER_ID = "p1"`
  - `conftest.client` fixture: a `TestClient` with `get_store` overridden by `fixture_store()`

- [ ] **Step 0: Start the branch (you)**

```bash
git checkout main
git pull
git checkout -b feat/plan3-api
```

- [ ] **Step 1: Add the dependencies** in `pyproject.toml`:

```toml
dependencies = [
  "pandas>=2.1",
  "duckdb>=1.0",
  "pyyaml>=6.0",
  "requests>=2.31",
  "numpy>=1.26",
  "scipy>=1.11",
  "fastapi>=0.115",
  "uvicorn>=0.30",
]

[project.optional-dependencies]
dev = ["pytest>=8.0", "httpx2>=2.0"]
```

Run: `.Reds/Scripts/python -m pip install -e ".[dev]"`
Expected: installs fastapi, pydantic, starlette, uvicorn and httpx2. (Starlette's test client looks for `httpx2` first; with only the older `httpx` installed it still works but warns that `httpx` is deprecated.)

```bash
git add pyproject.toml
git commit -m "build: add FastAPI, uvicorn and httpx2"
```

- [ ] **Step 2: Write the fixture tables**

```python
# backend/tests/api_fixtures.py
"""Small hand-made tables for the API tests: twelve league matches under
each of two managers, one Champions League and one cup match, one match in
full detail (shots and rosters) and a few players at three clubs. Every
endpoint test runs against these instead of the real database."""

from datetime import datetime, timezone

import pandas as pd

from backend.api.store import Store

DETAILED_MATCH_DATE = "2024-11-02"   # Slot's 12th league match, away; has shots and a full roster
CUP_MATCH_DATE = "2024-09-25"
PLAYER_ID = "p1"                     # Liverpool forward; misses three league matches

_RESULTS = [("W", 2, 0), ("D", 1, 1), ("L", 0, 1)]
_NAN = float("nan")


def _league_match(manager, season, date, match_id, i, formation):
    result, goals_for, goals_against = _RESULTS[i % 3]
    return {
        "season": season, "date": pd.Timestamp(date), "competition": "Premier League",
        "venue": "Home" if i % 2 == 0 else "Away", "opponent": f"Opponent {i}",
        "result": result, "goals_for": goals_for, "goals_against": goals_against,
        "penalties_for": _NAN, "penalties_against": _NAN, "possession": 55.0 + i % 4,
        "formation": formation, "opp_formation": "4-4-2" if i % 2 else "3-5-2",
        "understat_match_id": match_id,
        "xg": 1.2 + 0.1 * (i % 4), "xga": 0.8 + 0.1 * (i % 3),
        "npxg": 1.1 + 0.1 * (i % 4), "npxga": 0.8 + 0.1 * (i % 3),
        "ppda": 9.0 + i % 5, "ppda_allowed": 12.0, "deep": 8 + i % 3, "deep_allowed": 5 + i % 4,
        "manager": manager, "days_since_previous_match": 7,
    }


def _other_match(manager, season, date, competition, result, goals_for, goals_against, possession):
    return {
        "season": season, "date": pd.Timestamp(date), "competition": competition,
        "venue": "Home", "opponent": f"{competition} Opponent",
        "result": result, "goals_for": goals_for, "goals_against": goals_against,
        "penalties_for": _NAN, "penalties_against": _NAN, "possession": possession,
        "formation": "4-3-3", "opp_formation": "4-2-3-1", "understat_match_id": None,
        "xg": _NAN, "xga": _NAN, "npxg": _NAN, "npxga": _NAN,
        "ppda": _NAN, "ppda_allowed": _NAN, "deep": _NAN, "deep_allowed": _NAN,
        "manager": manager, "days_since_previous_match": 4,
    }


def _matches():
    rows = []
    for i in range(12):
        rows.append(_league_match("Klopp", "2023-2024", pd.Timestamp("2023-08-12") + pd.Timedelta(days=7 * i),
                                  str(1000 + i), i, "4-3-3"))
    rows.append(_other_match("Klopp", "2023-2024", "2023-09-20", "Champions Lg", "W", 3, 1, 52.0))
    for i in range(12):
        rows.append(_league_match("Slot", "2024-2025", pd.Timestamp("2024-08-17") + pd.Timedelta(days=7 * i),
                                  str(2000 + i), i, "4-2-3-1"))
    rows.append(_other_match("Slot", "2024-2025", CUP_MATCH_DATE, "EFL Cup", "W", 4, 0, 68.0))
    return pd.DataFrame(rows)


def _shots():
    columns = ["shot_id", "understat_match_id", "minute", "team", "side", "player_id", "player", "assister",
               "x", "y", "xg", "situation", "shot_type", "result", "last_action"]
    # Match 2011 ended 0-1: the only goal is a Liverpool own goal, filed
    # under Liverpool's side ("a") and counting for the opponent.
    return pd.DataFrame([
        ("s1", "2011", 14, "Liverpool", "a", PLAYER_ID, "Fixture Forward", "Fixture Midfielder",
         0.88, 0.50, 0.4, "OpenPlay", "RightFoot", "SavedShot", "Pass"),
        ("s2", "2011", 20, "Opponent 11", "h", "o1", "Opponent Striker", None,
         0.80, 0.40, 0.3, "OpenPlay", "Head", "SavedShot", "Cross"),
        ("s3", "2011", 33, "Liverpool", "a", PLAYER_ID, "Fixture Forward", None,
         0.89, 0.50, 0.8, "Penalty", "LeftFoot", "MissedShots", "Standard"),
        ("s4", "2011", 60, "Liverpool", "a", "p3", "Fixture Defender", None,
         0.97, 0.50, 0.0, "OpenPlay", "RightFoot", "OwnGoal", "None"),
    ], columns=columns)


def _roster(match_id, n, player_id, player, side, position, order, minutes,
            roster_in=None, roster_out=None, **stats):
    row = {
        "understat_match_id": match_id, "roster_id": f"{match_id}-{n}", "player_id": player_id,
        "player": player, "team_id": "0", "side": side, "position": position, "position_order": order,
        "minutes": minutes, "roster_in": roster_in, "roster_out": roster_out,
        "own_goals": 0, "assists": 0, "yellow_card": 0, "red_card": 0,
    }
    for stat in ("goals", "shots", "key_passes", "xg", "xa", "xg_chain", "xg_buildup"):
        row[stat] = stats.get(stat, 0)
    return row


def _rosters():
    rows = []
    for base, absent in ((1000, {5}), (2000, {3, 7})):
        for i in range(12):
            match_id = str(base + i)
            if match_id == "2011":
                continue
            side = "h" if i % 2 == 0 else "a"
            if i not in absent:
                rows.append(_roster(match_id, 1, PLAYER_ID, "Fixture Forward", side, "FW", 15, 90,
                                    goals=1, shots=3, xg=0.5, xa=0.1, key_passes=1, xg_chain=0.6, xg_buildup=0.1))
            rows.append(_roster(match_id, 3, "p3", "Fixture Defender", side, "DC", 3, 90,
                                xg_chain=0.3, xg_buildup=0.4))
    rows += [
        _roster("2011", 1, PLAYER_ID, "Fixture Forward", "a", "FW", 15, 90, shots=2, xg=1.2),
        _roster("2011", 2, "p2", "Fixture Midfielder", "a", "MC", 8, 70, roster_in="2011-4", key_passes=2, xa=0.3),
        _roster("2011", 3, "p3", "Fixture Defender", "a", "DC", 3, 90, xg_buildup=0.5),
        _roster("2011", 4, "p4", "Fixture Substitute", "a", "MC", 17, 20, roster_out="2011-2"),
        _roster("2011", 5, "p5", "Fixture Unused", "a", "Sub", 17, 0),
        _roster("2011", 6, "o1", "Opponent Striker", "h", "FW", 15, 90, shots=1, xg=0.3),
        _roster("2011", 7, "o2", "Opponent Defender", "h", "DC", 3, 90),
    ]
    return pd.DataFrame(rows)


_SEASON_PLAYERS = [
    # player_id, player, team, position, minutes, goals, shots, key_passes, xg, xa, npxg, xg_chain, xg_buildup
    ("p1", "Fixture Forward", "Liverpool", "F S", 1800, 12, 60, 20, 11.0, 3.0, 10.0, 14.0, 2.0),
    ("p2", "Fixture Midfielder", "Liverpool", "M", 1500, 3, 20, 40, 2.5, 5.0, 2.5, 9.0, 6.0),
    ("p3", "Fixture Defender", "Liverpool", "D", 1900, 1, 8, 5, 0.8, 0.5, 0.8, 6.0, 7.0),
    ("a1", "Arsenal Forward", "Arsenal", "F", 2000, 15, 70, 25, 13.0, 4.0, 12.0, 16.0, 3.0),
    ("a2", "Arsenal Midfielder", "Arsenal", "M", 1700, 4, 25, 50, 3.0, 6.0, 3.0, 11.0, 8.0),
    ("a3", "Arsenal Defender", "Arsenal", "D", 2100, 2, 10, 6, 1.0, 0.8, 1.0, 7.0, 9.0),
    ("c1", "Chelsea Forward", "Chelsea", "F", 1600, 8, 45, 15, 7.5, 2.0, 7.0, 10.0, 2.0),
    ("c2", "Chelsea Midfielder", "Chelsea", "M", 1200, 2, 15, 30, 1.5, 3.0, 1.5, 6.0, 4.0),
    ("c3", "Chelsea Defender", "Chelsea", "D", 1000, 0, 4, 2, 0.3, 0.2, 0.3, 3.0, 4.0),
    ("m1", "Moved Forward", "Chelsea,Arsenal", "F", 1300, 6, 30, 10, 5.0, 1.5, 5.0, 7.0, 1.0),
    ("g1", "Arsenal Keeper", "Arsenal", "GK", 3000, 0, 0, 0, 0.0, 0.0, 0.0, 0.5, 1.0),
]


def _player_seasons():
    rows = []
    for season in (2023, 2024):
        for pid, name, team, position, minutes, goals, shots, kp, xg, xa, npxg, chain, buildup in _SEASON_PLAYERS:
            rows.append({
                "season": season, "player_id": pid, "player": name, "team": team, "position": position,
                "games": 20, "minutes": minutes, "goals": goals, "assists": 2, "shots": shots,
                "key_passes": kp, "xg": xg, "xa": xa, "npg": goals, "npxg": npxg,
                "xg_chain": chain, "xg_buildup": buildup,
            })
    return pd.DataFrame(rows)


def fixture_store() -> Store:
    return Store(
        matches=_matches(),
        shots=_shots(),
        rosters=_rosters(),
        player_seasons=_player_seasons(),
        loaded_at=datetime(2026, 12, 9, 12, 0, tzinfo=timezone.utc),
    )
```

```python
# backend/tests/conftest.py
import pytest


@pytest.fixture
def client():
    """The API wired to the small fixture tables instead of the real database.
    Imports happen inside, so tests that don't use the API never load FastAPI."""
    from fastapi.testclient import TestClient

    from backend.api.deps import get_store
    from backend.api.main import create_app
    from backend.tests.api_fixtures import fixture_store

    app = create_app()
    store = fixture_store()
    app.dependency_overrides[get_store] = lambda: store
    with TestClient(app) as test_client:
        yield test_client
```

- [ ] **Step 3: Write the failing foundation tests**

```python
# backend/tests/test_api_foundation.py
from datetime import date

import duckdb
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from backend.analysis.errors import InvalidChoice, NotFound
from backend.api.cache import Cache
from backend.api.convert import to_plain
from backend.api.deps import get_store
from backend.api.main import create_app
from backend.api.schemas import HealthResponse
from backend.api.store import Store
from backend.tests.api_fixtures import fixture_store


def test_to_plain_turns_pandas_and_numpy_values_into_plain_python():
    frame = pd.DataFrame({"n": [np.int64(3)], "x": [np.nan], "when": [pd.Timestamp("2025-02-23")],
                          "ok": [np.bool_(True)]})

    plain = to_plain({"rows": frame, "count": np.int64(1), "by_season": {np.int64(2024): np.int64(2)}})

    assert plain == {"rows": [{"n": 3, "x": None, "when": date(2025, 2, 23), "ok": True}],
                     "count": 1, "by_season": {2024: 2}}
    assert type(plain["count"]) is int


def test_the_cache_computes_each_key_once():
    cache, calls = Cache(), []

    def compute():
        calls.append(1)
        return 42

    assert cache.get_or_compute(("k",), compute) == 42
    assert cache.get_or_compute(("k",), compute) == 42
    assert len(calls) == 1


def test_the_cache_does_not_keep_a_failed_computation():
    cache = Cache()

    def fail():
        raise InvalidChoice("bad metric")

    try:
        cache.get_or_compute(("k",), fail)
    except InvalidChoice:
        pass
    assert cache.get_or_compute(("k",), lambda: "fine") == "fine"


def test_the_store_loads_every_table_from_the_database(tmp_path):
    db_path = tmp_path / "test.duckdb"
    con = duckdb.connect(str(db_path))
    for table in ("matches", "shots", "rosters", "player_season_stats"):
        con.execute(f"CREATE TABLE {table} AS SELECT 1 AS id")
    con.close()

    store = Store.load(db_path)

    assert store.table_sizes() == {"matches": 1, "shots": 1, "rosters": 1, "player_seasons": 1}
    assert store.loaded_at.tzinfo is not None


def test_health_reports_the_loaded_tables(client):
    response = client.get("/api/v1/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["tables"]["matches"] == len(fixture_store().matches)


def _app_with_test_route(route):
    app = create_app()
    app.dependency_overrides[get_store] = fixture_store
    app.get("/api/v1/test-route")(route)
    return app


def test_not_found_becomes_a_404():
    def route():
        raise NotFound("no Liverpool match on 2099-01-01")

    response = TestClient(_app_with_test_route(route)).get("/api/v1/test-route")

    assert response.status_code == 404
    assert response.json() == {"detail": "no Liverpool match on 2099-01-01"}


def test_invalid_choice_becomes_a_422():
    def route():
        raise InvalidChoice("unknown metric 'shoe_size'")

    response = TestClient(_app_with_test_route(route)).get("/api/v1/test-route")

    assert response.status_code == 422
    assert response.json() == {"detail": "unknown metric 'shoe_size'"}


def test_a_bug_building_a_response_stays_a_500():
    # pydantic's ValidationError is a ValueError too: only InvalidChoice may become a 422.
    def route():
        return HealthResponse(status="ok", loaded_at="not a time", tables={})

    response = TestClient(_app_with_test_route(route), raise_server_exceptions=False).get("/api/v1/test-route")

    assert response.status_code == 500


def test_the_react_dev_server_may_call_the_api(client):
    response = client.get("/api/v1/health", headers={"Origin": "http://localhost:5173"})

    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"
```

- [ ] **Step 4: Run the tests to see them fail**

Run: `.Reds/Scripts/python -m pytest backend/tests/test_api_foundation.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'backend.api'`

- [ ] **Step 5: Commit the failing tests and fixtures**

```bash
git add backend/tests/api_fixtures.py backend/tests/conftest.py backend/tests/test_api_foundation.py
git commit -m "test: API foundation - store, cache, conversion, errors, health, CORS"
```

- [ ] **Step 6: Write the foundation**

Create empty `backend/api/__init__.py` and `backend/api/routes/__init__.py`.

```python
# backend/api/store.py
"""The only API code that reads the database. Option A from the Plan 3
spec: every table is loaded into memory once, at startup; after a rebuild
the API is restarted. Moving to per-request queries, or to a different
database, means rewriting this one file."""

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from backend.analysis.data import load_matches, load_player_seasons, load_rosters, load_shots


@dataclass(frozen=True, eq=False)
class Store:
    matches: pd.DataFrame
    shots: pd.DataFrame
    rosters: pd.DataFrame
    player_seasons: pd.DataFrame
    loaded_at: datetime

    @classmethod
    def load(cls, db_path: Path | str) -> "Store":
        return cls(
            matches=load_matches(db_path),
            shots=load_shots(db_path),
            rosters=load_rosters(db_path),
            player_seasons=load_player_seasons(db_path),
            loaded_at=datetime.now(timezone.utc),
        )

    def table_sizes(self) -> dict[str, int]:
        return {
            "matches": len(self.matches),
            "shots": len(self.shots),
            "rosters": len(self.rosters),
            "player_seasons": len(self.player_seasons),
        }
```

```python
# backend/api/cache.py
"""Results of slow calculations (bootstrap intervals, permutation tests),
kept for the life of the process. The data never changes while the API
runs, so nothing ever needs evicting; a restart starts fresh."""

from collections.abc import Callable
from typing import Any


class Cache:
    def __init__(self) -> None:
        self._values: dict[tuple, Any] = {}

    def get_or_compute(self, key: tuple, compute: Callable[[], Any]) -> Any:
        if key not in self._values:
            self._values[key] = compute()  # an exception propagates and nothing is stored
        return self._values[key]
```

```python
# backend/api/convert.py
"""Analysis returns pandas and numpy values; responses need plain Python.
NaN becomes None (JSON has no NaN), numpy scalars become Python numbers,
Timestamps become dates, DataFrames become lists of row dicts."""

import math

import numpy as np
import pandas as pd


def to_plain(value):
    if isinstance(value, pd.DataFrame):
        return [to_plain(row) for row in value.to_dict(orient="records")]
    if isinstance(value, dict):
        return {to_plain(key): to_plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_plain(item) for item in value]
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, pd.Timestamp):
        return value.date()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and math.isnan(value):
        return None
    return value
```

```python
# backend/api/deps.py
"""What routes receive through FastAPI's Depends. Tests replace get_store
with a fixture store through app.dependency_overrides."""

from functools import lru_cache

from fastapi import Request

from backend.api.cache import Cache
from backend.api.store import Store
from backend.config import Settings, load_settings

SEED = 2026  # fixed, so cached intervals and p-values don't shift between restarts


def get_store(request: Request) -> Store:
    return request.app.state.store


def get_cache(request: Request) -> Cache:
    return request.app.state.cache


@lru_cache
def get_settings() -> Settings:
    return load_settings()
```

```python
# backend/api/schemas.py
"""Response models: the API's contract with the frontend. Internal column
names can change freely as long as these shapes don't."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: Literal["ok"]
    loaded_at: datetime
    tables: dict[str, int]
```

```python
# backend/api/routes/health.py
from fastapi import APIRouter, Depends

from backend.api.deps import get_store
from backend.api.schemas import HealthResponse
from backend.api.store import Store

router = APIRouter(tags=["health"])


@router.get("/health")
def health(store: Store = Depends(get_store)) -> HealthResponse:
    """When the data was loaded and how big each table is - to confirm a
    restart after a rebuild picked up the new database."""
    return HealthResponse(status="ok", loaded_at=store.loaded_at, tables=store.table_sizes())
```

```python
# backend/api/main.py
"""The RedsAhead API. Run it with:

    .Reds/Scripts/python -m uvicorn backend.api.main:app --reload

then open http://127.0.0.1:8000/docs to try every endpoint."""

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.analysis.errors import InvalidChoice, NotFound
from backend.api.cache import Cache
from backend.api.deps import get_settings, get_store
from backend.api.routes import health
from backend.api.store import Store

API_PREFIX = "/api/v1"
DEV_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]  # the React dev server (Vite's default port)
ROUTERS = [health.router]


@asynccontextmanager
async def lifespan(app: FastAPI):
    if get_store not in app.dependency_overrides:  # tests bring their own store
        app.state.store = Store.load(get_settings().db_path)
    yield


async def _not_found(request: Request, exc: NotFound) -> JSONResponse:
    return JSONResponse(status_code=404, content={"detail": str(exc)})


async def _invalid_choice(request: Request, exc: InvalidChoice) -> JSONResponse:
    return JSONResponse(status_code=422, content={"detail": str(exc)})


def create_app() -> FastAPI:
    app = FastAPI(title="RedsAhead API", version="1", lifespan=lifespan)
    app.state.cache = Cache()
    app.add_middleware(CORSMiddleware, allow_origins=DEV_ORIGINS, allow_methods=["GET"], allow_headers=["*"])
    # Only these two: pydantic's ValidationError is also a ValueError, and a
    # bug building a response must stay a 500, not pose as the caller's mistake.
    app.add_exception_handler(NotFound, _not_found)
    app.add_exception_handler(InvalidChoice, _invalid_choice)
    for router in ROUTERS:
        app.include_router(router, prefix=API_PREFIX)
    return app


app = create_app()
```

- [ ] **Step 7: Run the tests to see them pass**

Run: `.Reds/Scripts/python -m pytest backend/tests/test_api_foundation.py -v`
Expected: 9 passed

- [ ] **Step 8: Run the whole offline suite** (the new `conftest.py` must not disturb other tests)

Run: `.Reds/Scripts/python -m pytest -v`
Expected: all passed

- [ ] **Step 9: Commit**

```bash
git add backend/api
git commit -m "feat: API foundation - in-memory store, cache, error handling, health"
```

---

### Task 17: Meta routes

**Written by:** Claude

**Files:**
- Modify: `backend/api/schemas.py`, `backend/api/main.py`
- Create: `backend/api/routes/meta.py`
- Test: `backend/tests/test_api_meta.py`

**Interfaces:**
- Consumes: `season_list`, `match_list`, `squad` (Task 14); `to_plain`, `get_store` (Task 16)
- Produces: `GET /api/v1/meta/seasons`, `/meta/matches?season=`, `/meta/players?season=`; schemas `SeasonEntry`, `MatchListEntry`, `PlayerListEntry`

- [ ] **Step 1: Write the failing tests**

```python
# backend/tests/test_api_meta.py
def test_seasons_list_each_season_with_its_managers(client):
    response = client.get("/api/v1/meta/seasons")

    assert response.status_code == 200
    assert response.json() == [
        {"season": 2023, "label": "2023-24", "managers": ["Klopp"]},
        {"season": 2024, "label": "2024-25", "managers": ["Slot"]},
    ]


def test_matches_list_a_seasons_matches_by_date(client):
    response = client.get("/api/v1/meta/matches", params={"season": 2024})

    assert response.status_code == 200
    matches = response.json()
    assert len(matches) == 13
    assert matches[0]["date"] == "2024-08-17"
    cup = next(m for m in matches if m["competition"] == "EFL Cup")
    assert cup["has_understat_data"] is False


def test_players_list_liverpools_squad_most_minutes_first(client):
    response = client.get("/api/v1/meta/players", params={"season": 2024})

    assert [p["player_id"] for p in response.json()] == ["p3", "p1", "p2"]


def test_an_unknown_season_is_a_404_and_a_missing_one_a_422(client):
    assert client.get("/api/v1/meta/matches", params={"season": 1999}).status_code == 404
    assert client.get("/api/v1/meta/matches").status_code == 422
```

- [ ] **Step 2: Run the tests to see them fail**

Run: `.Reds/Scripts/python -m pytest backend/tests/test_api_meta.py -v`
Expected: FAIL with `assert 404 == 200` (the route doesn't exist yet)

- [ ] **Step 3: Commit the failing tests**

```bash
git add backend/tests/test_api_meta.py
git commit -m "test: meta routes for the dashboard's pickers"
```

- [ ] **Step 4: Add the schemas** (append to `backend/api/schemas.py`; add `date` to the `datetime` import)

```python
class SeasonEntry(BaseModel):
    season: int
    label: str
    managers: list[str]


class MatchListEntry(BaseModel):
    date: date
    opponent: str
    competition: str
    venue: str
    result: str
    goals_for: int
    goals_against: int
    manager: str
    has_understat_data: bool


class PlayerListEntry(BaseModel):
    player_id: str
    player: str
    position: str
    minutes: int
```

- [ ] **Step 5: Write the routes and register them**

```python
# backend/api/routes/meta.py
from fastapi import APIRouter, Depends

from backend.analysis.meta import match_list, season_list, squad
from backend.api.convert import to_plain
from backend.api.deps import get_store
from backend.api.schemas import MatchListEntry, PlayerListEntry, SeasonEntry
from backend.api.store import Store

router = APIRouter(prefix="/meta", tags=["meta"])


@router.get("/seasons")
def seasons(store: Store = Depends(get_store)) -> list[SeasonEntry]:
    return [SeasonEntry(**row) for row in to_plain(season_list(store.matches))]


@router.get("/matches")
def matches(season: int, store: Store = Depends(get_store)) -> list[MatchListEntry]:
    return [MatchListEntry(**row) for row in to_plain(match_list(store.matches, season))]


@router.get("/players")
def players(season: int, store: Store = Depends(get_store)) -> list[PlayerListEntry]:
    return [PlayerListEntry(**row) for row in to_plain(squad(store.player_seasons, season))]
```

In `backend/api/main.py`: `from backend.api.routes import health, meta` and `ROUTERS = [health.router, meta.router]`.

- [ ] **Step 6: Run the tests to see them pass**

Run: `.Reds/Scripts/python -m pytest backend/tests/test_api_meta.py -v`
Expected: 4 passed

- [ ] **Step 7: Commit**

```bash
git add backend/api/schemas.py backend/api/routes/meta.py backend/api/main.py
git commit -m "feat: meta routes for seasons, matches and squads"
```

---

### Task 18: Era routes

**Written by:** you (the schemas are given; you write the routes)

**Files:**
- Modify: `backend/api/schemas.py`, `backend/api/main.py`
- Create: `backend/api/routes/era.py`
- Test: `backend/tests/test_api_era.py`

**Interfaces:**
- Consumes: `era_comparison` (Task 4), `formation_usage`, `opponent_formation_outcomes`, `OPPONENT_LABEL` (Tasks 2–3); `get_store`, `get_settings`, `get_cache`, `SEED`, `to_plain` (Task 16)
- Produces: `GET /api/v1/era/compare?metric=&competition=`, `/era/formations`, `/era/opponent-formations?grouping=`; schemas `Competition`, `COMPETITION_NAMES`, `Grouping`, `ManagerSummary`, `PairComparison`, `EraComparisonResponse`, `FormationShare`, `FormationUsageResponse`, `OpponentGroupOutcome`, `OpponentFormationsResponse`

- [ ] **Step 1: Write the failing tests**

```python
# backend/tests/test_api_era.py
def test_compare_returns_every_manager_and_pair(client):
    response = client.get("/api/v1/era/compare", params={"metric": "xg"})

    assert response.status_code == 200
    body = response.json()
    assert body["competition"] == "Premier League"
    assert [m["manager"] for m in body["managers"]] == ["Klopp", "Slot"]
    assert body["managers"][0]["n"] == 12
    assert body["pairs"][0]["p_value"] is not None


def test_compare_gives_the_same_answer_twice(client):
    first = client.get("/api/v1/era/compare", params={"metric": "xg"}).json()
    second = client.get("/api/v1/era/compare", params={"metric": "xg"}).json()

    assert first == second


def test_champions_league_possession_is_its_own_comparison(client):
    body = client.get("/api/v1/era/compare",
                      params={"metric": "possession", "competition": "champions-league"}).json()

    klopp, slot = body["managers"]
    assert body["competition"] == "Champions Lg"
    assert klopp["n"] == 1 and klopp["below_threshold"] is True
    assert slot["available"] is False


def test_an_unknown_metric_or_competition_is_a_422(client):
    assert client.get("/api/v1/era/compare", params={"metric": "shoe_size"}).status_code == 422
    assert client.get("/api/v1/era/compare",
                      params={"metric": "xg", "competition": "la-liga"}).status_code == 422


def test_formations_list_each_managers_shapes(client):
    rows = client.get("/api/v1/era/formations").json()["rows"]

    klopp = [r for r in rows if r["manager"] == "Klopp"]
    assert klopp[0]["formation"] == "4-3-3"
    assert klopp[0]["share"] == 1.0


def test_opponent_formations_carry_their_label_and_both_competitions(client):
    body = client.get("/api/v1/era/opponent-formations", params={"grouping": "family"}).json()

    assert body["grouping"] == "family"
    assert "not controlled" in body["label"]
    assert {r["competition"] for r in body["rows"]} == {"Premier League", "Champions Lg"}
    assert client.get("/api/v1/era/opponent-formations", params={"grouping": "shape"}).status_code == 422
```

- [ ] **Step 2: Run the tests to see them fail**

Run: `.Reds/Scripts/python -m pytest backend/tests/test_api_era.py -v`
Expected: FAIL with `assert 404 == 200`

- [ ] **Step 3: Commit the failing tests**

```bash
git add backend/tests/test_api_era.py
git commit -m "test: era routes"
```

- [ ] **Step 4: Add the schemas** (given; append to `backend/api/schemas.py`, and add `from enum import Enum` and `from backend.analysis.conventions import CHAMPIONS_LEAGUE, PREMIER_LEAGUE` to its imports)

```python
class Competition(str, Enum):
    premier_league = "premier-league"
    champions_league = "champions-league"


COMPETITION_NAMES = {
    Competition.premier_league: PREMIER_LEAGUE,
    Competition.champions_league: CHAMPIONS_LEAGUE,
}


class Grouping(str, Enum):
    family = "family"
    exact = "exact"


class ManagerSummary(BaseModel):
    manager: str
    n: int
    available: bool
    mean: float | None
    ci_low: float | None
    ci_high: float | None
    below_threshold: bool


class PairComparison(BaseModel):
    manager_a: str
    manager_b: str
    difference: float | None
    p_value: float | None


class EraComparisonResponse(BaseModel):
    metric: str
    competition: str
    managers: list[ManagerSummary]
    pairs: list[PairComparison]


class FormationShare(BaseModel):
    manager: str
    formation: str
    matches: int
    share: float


class FormationUsageResponse(BaseModel):
    rows: list[FormationShare]


class OpponentGroupOutcome(BaseModel):
    manager: str
    competition: str
    opponent_group: str
    matches: int
    points_per_match: float | None
    points_below_threshold: bool
    xg_matches: int
    xg_diff_per_match: float | None
    xg_below_threshold: bool


class OpponentFormationsResponse(BaseModel):
    grouping: str
    rows: list[OpponentGroupOutcome]
    label: str
```

- [ ] **Step 5: Write the routes (you) and register them** (`from backend.api.routes import era, health, meta`, add `era.router` to `ROUTERS`)

Hints: each route is a few lines, like `/health`. Take `store`, `settings` and `cache` through `Depends`. Wrap `era_comparison` in `cache.get_or_compute((...), lambda: ...)` and pass `rng=np.random.default_rng(SEED)` inside the lambda. Use `COMPETITION_NAMES[competition]` to turn the enum into the data's name. A Pydantic model can be built with `Model(**to_plain(result))`.

<details><summary>Reference solution (open after your attempt)</summary>

```python
# backend/api/routes/era.py
import numpy as np
from fastapi import APIRouter, Depends

from backend.analysis.era import era_comparison
from backend.analysis.formations import OPPONENT_LABEL, formation_usage, opponent_formation_outcomes
from backend.api.cache import Cache
from backend.api.convert import to_plain
from backend.api.deps import SEED, get_cache, get_settings, get_store
from backend.api.schemas import (
    COMPETITION_NAMES,
    Competition,
    EraComparisonResponse,
    FormationUsageResponse,
    Grouping,
    OpponentFormationsResponse,
)
from backend.api.store import Store
from backend.config import Settings

router = APIRouter(prefix="/era", tags=["era"])


@router.get("/compare")
def compare(
    metric: str,
    competition: Competition = Competition.premier_league,
    store: Store = Depends(get_store),
    settings: Settings = Depends(get_settings),
    cache: Cache = Depends(get_cache),
) -> EraComparisonResponse:
    name = COMPETITION_NAMES[competition]
    result = cache.get_or_compute(
        ("era_comparison", metric, name),
        lambda: era_comparison(store.matches, metric, settings.min_matches, name,
                               rng=np.random.default_rng(SEED)),
    )
    return EraComparisonResponse(**to_plain(result))


@router.get("/formations")
def formations(store: Store = Depends(get_store)) -> FormationUsageResponse:
    return FormationUsageResponse(rows=to_plain(formation_usage(store.matches)))


@router.get("/opponent-formations")
def opponent_formations(
    grouping: Grouping = Grouping.family,
    store: Store = Depends(get_store),
    settings: Settings = Depends(get_settings),
) -> OpponentFormationsResponse:
    rows = opponent_formation_outcomes(store.matches, grouping.value, settings.min_matches)
    return OpponentFormationsResponse(grouping=grouping.value, rows=to_plain(rows), label=OPPONENT_LABEL)
```

</details>

- [ ] **Step 6: Run the tests to see them pass**

Run: `.Reds/Scripts/python -m pytest backend/tests/test_api_era.py -v`
Expected: 6 passed

- [ ] **Step 7: Commit**

```bash
git add backend/api/schemas.py backend/api/routes/era.py backend/api/main.py
git commit -m "feat: era routes - comparison, formations, opponent formations"
```

---

### Task 19: Match routes

**Written by:** you (the schemas are given; you write the routes)

**Files:**
- Modify: `backend/api/schemas.py`, `backend/api/main.py`
- Create: `backend/api/routes/matches.py`
- Test: `backend/tests/test_api_matches.py`

**Interfaces:**
- Consumes: `match_diagnosis`, `DIAGNOSIS_LABEL` (Task 6); `xg_timeline`, `shot_map`, `match_lineup` (Tasks 7–9); `get_store`, `get_settings`, `to_plain` (Task 16)
- Produces: `GET /api/v1/matches/{date}/diagnosis`, `/xg-timeline`, `/shots`, `/lineup`; schemas `MatchSummary`, `DiagnosisMetric`, `DiagnosisResponse`, `TimelinePoint`, `TimelineGoal`, `XgTimelineResponse`, `Shot`, `ShotMapResponse`, `LineupEntry`, `LineupResponse`

- [ ] **Step 1: Write the failing tests**

```python
# backend/tests/test_api_matches.py
from backend.tests.api_fixtures import CUP_MATCH_DATE, DETAILED_MATCH_DATE


def test_diagnosis_of_a_league_match(client):
    body = client.get(f"/api/v1/matches/{DETAILED_MATCH_DATE}/diagnosis").json()

    assert body["available"] is True
    assert body["match"]["opponent"] == "Opponent 11"
    assert body["baseline_matches"] == 10
    assert len(body["metrics"]) == 5
    assert isinstance(body["press_dropped_off"], bool)
    assert "not a proven cause" in body["label"]


def test_diagnosis_of_a_cup_match_says_why_it_is_not_available(client):
    body = client.get(f"/api/v1/matches/{CUP_MATCH_DATE}/diagnosis").json()

    assert body["available"] is False
    assert "Premier League" in body["reason"]
    assert body["metrics"] == []


def test_an_unknown_date_is_a_404_and_a_malformed_one_a_422(client):
    assert client.get("/api/v1/matches/2099-01-01/diagnosis").status_code == 404
    assert client.get("/api/v1/matches/yesterday/diagnosis").status_code == 422


def test_the_xg_timeline_credits_the_own_goal_to_the_opponent(client):
    body = client.get(f"/api/v1/matches/{DETAILED_MATCH_DATE}/xg-timeline").json()

    assert body["available"] is True
    assert body["goals"] == [{"team": "Opponent 11", "minute": 60, "player": "Fixture Defender", "own_goal": True}]
    assert body["match_xg"]["Liverpool"] is not None


def test_the_shot_map_lists_every_shot(client):
    shots = client.get(f"/api/v1/matches/{DETAILED_MATCH_DATE}/shots").json()["shots"]

    assert [s["minute"] for s in shots] == [14, 20, 33, 60]
    assert shots[1]["assister"] is None


def test_the_lineup_shows_the_substitution(client):
    players = client.get(f"/api/v1/matches/{DETAILED_MATCH_DATE}/lineup").json()["players"]

    substitute = next(p for p in players if p["player"] == "Fixture Substitute")
    unused = next(p for p in players if p["player"] == "Fixture Unused")
    assert substitute["entry_minute"] == 70
    assert unused["entry_minute"] is None
```

- [ ] **Step 2: Run the tests to see them fail**

Run: `.Reds/Scripts/python -m pytest backend/tests/test_api_matches.py -v`
Expected: FAIL with `assert 404 == 200` (or a `KeyError` on the 404 body)

- [ ] **Step 3: Commit the failing tests**

```bash
git add backend/tests/test_api_matches.py
git commit -m "test: match routes"
```

- [ ] **Step 4: Add the schemas** (given; append to `backend/api/schemas.py`, and add `from pydantic import Field`)

```python
class MatchSummary(BaseModel):
    date: date
    opponent: str
    competition: str
    venue: str
    result: str
    goals_for: int
    goals_against: int
    formation: str | None
    opp_formation: str | None
    manager: str


class DiagnosisMetric(BaseModel):
    metric: str
    value: float | None
    baseline_mean: float | None
    z: float | None


class DiagnosisResponse(BaseModel):
    match: MatchSummary
    available: bool
    reason: str | None = None
    baseline_matches: int | None = None
    metrics: list[DiagnosisMetric] = Field(default_factory=list)
    press_dropped_off: bool | None = None
    structure_likely_broke: bool | None = None
    label: str


class TimelinePoint(BaseModel):
    team: str
    minute: int
    cumulative_xg: float


class TimelineGoal(BaseModel):
    team: str
    minute: int
    player: str
    own_goal: bool


class XgTimelineResponse(BaseModel):
    available: bool
    reason: str | None = None
    points: list[TimelinePoint] = Field(default_factory=list)
    goals: list[TimelineGoal] = Field(default_factory=list)
    shot_xg: dict[str, float] = Field(default_factory=dict)
    match_xg: dict[str, float | None] = Field(default_factory=dict)


class Shot(BaseModel):
    team: str
    minute: int
    player: str
    assister: str | None
    situation: str
    shot_type: str
    result: str
    xg: float
    x: float
    y: float


class ShotMapResponse(BaseModel):
    available: bool
    reason: str | None = None
    shots: list[Shot] = Field(default_factory=list)


class LineupEntry(BaseModel):
    team: str
    player_id: str
    player: str
    position: str
    role: str
    minutes: int
    entry_minute: int | None
    exit_minute: int | None
    yellow_card: int
    red_card: int


class LineupResponse(BaseModel):
    available: bool
    reason: str | None = None
    players: list[LineupEntry] = Field(default_factory=list)
```

- [ ] **Step 5: Write the routes (you) and register them** (in `backend/api/main.py`: `from backend.api.routes import era, health, matches, meta` and `ROUTERS = [health.router, meta.router, era.router, matches.router]`)

Hints: the path is `/{date}/diagnosis` with a parameter `date: dt.date` (use `import datetime as dt` so the name `date` stays free). FastAPI turns `"2024-11-02"` into a date and answers 422 for anything else. The diagnosis needs `settings.diagnosis_flag_z` and the label `DIAGNOSIS_LABEL`.

<details><summary>Reference solution (open after your attempt)</summary>

```python
# backend/api/routes/matches.py
import datetime as dt

from fastapi import APIRouter, Depends

from backend.analysis.diagnosis import DIAGNOSIS_LABEL, match_diagnosis
from backend.analysis.match_detail import match_lineup, shot_map, xg_timeline
from backend.api.convert import to_plain
from backend.api.deps import get_settings, get_store
from backend.api.schemas import DiagnosisResponse, LineupResponse, ShotMapResponse, XgTimelineResponse
from backend.api.store import Store
from backend.config import Settings

router = APIRouter(prefix="/matches", tags=["matches"])


@router.get("/{date}/diagnosis")
def diagnosis(date: dt.date, store: Store = Depends(get_store),
              settings: Settings = Depends(get_settings)) -> DiagnosisResponse:
    result = match_diagnosis(store.matches, date, settings.diagnosis_flag_z)
    return DiagnosisResponse(**to_plain(result), label=DIAGNOSIS_LABEL)


@router.get("/{date}/xg-timeline")
def timeline(date: dt.date, store: Store = Depends(get_store)) -> XgTimelineResponse:
    return XgTimelineResponse(**to_plain(xg_timeline(store.matches, store.shots, date)))


@router.get("/{date}/shots")
def shots(date: dt.date, store: Store = Depends(get_store)) -> ShotMapResponse:
    return ShotMapResponse(**to_plain(shot_map(store.matches, store.shots, date)))


@router.get("/{date}/lineup")
def lineup(date: dt.date, store: Store = Depends(get_store)) -> LineupResponse:
    return LineupResponse(**to_plain(match_lineup(store.matches, store.rosters, date)))
```

</details>

- [ ] **Step 6: Run the tests to see them pass**

Run: `.Reds/Scripts/python -m pytest backend/tests/test_api_matches.py -v`
Expected: 6 passed

- [ ] **Step 7: Commit**

```bash
git add backend/api/schemas.py backend/api/routes/matches.py backend/api/main.py
git commit -m "feat: match routes - diagnosis, xG timeline, shot map, lineup"
```

---

### Task 20: Player routes

**Written by:** Claude

**Files:**
- Modify: `backend/api/schemas.py`, `backend/api/main.py`
- Create: `backend/api/routes/players.py`
- Test: `backend/tests/test_api_players.py`

**Interfaces:**
- Consumes: `player_radar`, `players_like`, `lineup_effect_status` (Task 10); `onoff_summary`, `ONOFF_LABEL` (Task 11); `get_store`, `get_settings`, `to_plain` (Task 16)
- Produces: `GET /api/v1/players/{player_id}/radar?season=`, `/similar?season=`, `/onoff?manager=&season=`, `/lineup-effect`; schemas `RadarStat`, `RadarResponse`, `SimilarPlayer`, `SimilarResponse`, `OnOffMetric`, `OnOffResponse`, `LineupEffectResponse`

- [ ] **Step 1: Write the failing tests**

```python
# backend/tests/test_api_players.py
from backend.tests.api_fixtures import PLAYER_ID


def test_the_radar_ranks_the_player_within_his_position_group(client):
    body = client.get(f"/api/v1/players/{PLAYER_ID}/radar", params={"season": 2024}).json()

    assert body["position_group"] == "F"
    assert body["pool_size"] == 4   # p1, a1, c1 and m1 clear 900 minutes
    assert [s["metric"] for s in body["stats"]] == ["xg", "xa", "key_passes", "xg_chain", "xg_buildup"]


def test_players_like_him_never_include_him(client):
    body = client.get(f"/api/v1/players/{PLAYER_ID}/similar", params={"season": 2024}).json()

    assert body["eligible"] is True
    assert PLAYER_ID not in [p["player_id"] for p in body["players"]]


def test_onoff_covers_his_career_and_carries_its_label(client):
    body = client.get(f"/api/v1/players/{PLAYER_ID}/onoff").json()

    assert body["first_appearance"] == "2023-08-12"
    assert body["without_matches"] == 3
    assert body["without_by_season"] == {"2023": 1, "2024": 2}
    assert body["below_threshold"] is True
    assert "not causation" in body["label"]


def test_onoff_can_be_narrowed_to_one_manager(client):
    body = client.get(f"/api/v1/players/{PLAYER_ID}/onoff", params={"manager": "Slot"}).json()

    assert body["without_matches"] == 2


def test_lineup_effects_are_withheld(client):
    body = client.get(f"/api/v1/players/{PLAYER_ID}/lineup-effect").json()

    assert body["status"] == "withheld"
    assert "held-out" in body["reason"]


def test_an_unknown_player_is_a_404_everywhere(client):
    assert client.get("/api/v1/players/nobody/radar", params={"season": 2024}).status_code == 404
    assert client.get("/api/v1/players/nobody/similar", params={"season": 2024}).status_code == 404
    assert client.get("/api/v1/players/nobody/onoff").status_code == 404
    assert client.get("/api/v1/players/nobody/lineup-effect").status_code == 404
```

- [ ] **Step 2: Run the tests to see them fail**

Run: `.Reds/Scripts/python -m pytest backend/tests/test_api_players.py -v`
Expected: FAIL with `KeyError` / `assert 404 == 200`

- [ ] **Step 3: Commit the failing tests**

```bash
git add backend/tests/test_api_players.py
git commit -m "test: player routes"
```

- [ ] **Step 4: Add the schemas** (append to `backend/api/schemas.py`)

```python
class RadarStat(BaseModel):
    metric: str
    per_90: float | None
    percentile: float | None


class RadarResponse(BaseModel):
    player_id: str
    player: str
    team: str
    season: int
    position_group: str
    minutes: int
    below_threshold: bool
    pool_size: int
    stats: list[RadarStat]


class SimilarPlayer(BaseModel):
    player_id: str
    player: str
    team: str
    similarity: float | None


class SimilarResponse(BaseModel):
    player_id: str
    season: int
    eligible: bool
    players: list[SimilarPlayer]


class OnOffMetric(BaseModel):
    metric: str
    with_player_mean: float | None
    without_player_mean: float | None
    difference: float | None


class OnOffResponse(BaseModel):
    player_id: str
    first_appearance: date
    last_appearance: date
    manager: str | None
    season: int | None
    with_matches: int
    without_matches: int
    without_by_season: dict[int, int]
    below_threshold: bool
    metrics: list[OnOffMetric]
    label: str


class LineupEffectResponse(BaseModel):
    player_id: str
    status: Literal["withheld"]
    reason: str
```

- [ ] **Step 5: Write the routes and register them** (in `backend/api/main.py`: `from backend.api.routes import era, health, matches, meta, players` and add `players.router` to the end of `ROUTERS`)

```python
# backend/api/routes/players.py
from fastapi import APIRouter, Depends

from backend.analysis.onoff import ONOFF_LABEL, onoff_summary
from backend.analysis.profiles import lineup_effect_status, player_radar, players_like
from backend.api.convert import to_plain
from backend.api.deps import get_settings, get_store
from backend.api.schemas import LineupEffectResponse, OnOffResponse, RadarResponse, SimilarResponse
from backend.api.store import Store
from backend.config import Settings

router = APIRouter(prefix="/players", tags=["players"])


@router.get("/{player_id}/radar")
def radar(player_id: str, season: int, store: Store = Depends(get_store),
          settings: Settings = Depends(get_settings)) -> RadarResponse:
    return RadarResponse(**to_plain(player_radar(store.player_seasons, player_id, season, settings.min_minutes)))


@router.get("/{player_id}/similar")
def similar(player_id: str, season: int, store: Store = Depends(get_store),
            settings: Settings = Depends(get_settings)) -> SimilarResponse:
    return SimilarResponse(**to_plain(players_like(store.player_seasons, player_id, season, settings.min_minutes)))


@router.get("/{player_id}/onoff")
def onoff(player_id: str, manager: str | None = None, season: int | None = None,
          store: Store = Depends(get_store), settings: Settings = Depends(get_settings)) -> OnOffResponse:
    result = onoff_summary(player_id, store.matches, store.rosters, settings.min_matches, manager, season)
    return OnOffResponse(**to_plain(result), label=ONOFF_LABEL)


@router.get("/{player_id}/lineup-effect")
def lineup_effect(player_id: str, store: Store = Depends(get_store)) -> LineupEffectResponse:
    return LineupEffectResponse(**lineup_effect_status(store.player_seasons, player_id))
```

- [ ] **Step 6: Run the tests to see them pass**

Run: `.Reds/Scripts/python -m pytest backend/tests/test_api_players.py -v`
Expected: 6 passed

- [ ] **Step 7: Commit**

```bash
git add backend/api/schemas.py backend/api/routes/players.py backend/api/main.py
git commit -m "feat: player routes - radar, similar players, on/off, lineup-effect status"
```

---

### Task 21: Scouting routes

**Written by:** Claude

**Files:**
- Modify: `backend/api/schemas.py`, `backend/api/main.py`
- Create: `backend/api/routes/scouting.py`
- Test: `backend/tests/test_api_scouting.py`

**Interfaces:**
- Consumes: `unit_weaknesses`, `weakness_targets`, `SCOUTING_LABEL` (Tasks 12–13); `get_store`, `get_settings`, `to_plain` (Task 16)
- Produces: `GET /api/v1/scouting/weaknesses?season=`, `/scouting/targets?season=&unit=&metric=&top_n=`; schemas `Unit`, `UnitWeakness`, `WeaknessesResponse`, `Target`, `TargetsResponse`

- [ ] **Step 1: Write the failing tests**

```python
# backend/tests/test_api_scouting.py
def test_weaknesses_rank_liverpools_units_weakest_first(client):
    body = client.get("/api/v1/scouting/weaknesses", params={"season": 2024}).json()

    ranks = [w["rank"] for w in body["weaknesses"]]
    assert ranks == sorted(ranks, reverse=True)
    assert body["movers_excluded"] == 1
    assert {w["clubs"] for w in body["weaknesses"]} == {3}
    assert "build-up only" in body["label"]


def test_targets_for_a_weakness_exclude_liverpools_players(client):
    body = client.get("/api/v1/scouting/targets",
                      params={"season": 2024, "unit": "forwards", "metric": "npxg"}).json()

    ids = [p["player_id"] for p in body["players"]]
    assert ids == ["a1", "c1", "m1"]
    assert set(body["players"][0]["other_percentiles"]) == {"goals", "xg", "shots", "xa", "key_passes"}


def test_bad_scouting_parameters_are_422s_and_an_unknown_season_a_404(client):
    assert client.get("/api/v1/scouting/targets",
                      params={"season": 2024, "unit": "goalkeepers", "metric": "npxg"}).status_code == 422
    assert client.get("/api/v1/scouting/targets",
                      params={"season": 2024, "unit": "defence", "metric": "goals"}).status_code == 422
    assert client.get("/api/v1/scouting/targets",
                      params={"season": 2024, "unit": "forwards", "metric": "npxg", "top_n": 0}).status_code == 422
    assert client.get("/api/v1/scouting/weaknesses", params={"season": 1999}).status_code == 404
```

(In the fixture players, forwards' npxG per 90 is a1 0.54, p1 0.50, c1 0.39, m1 0.35, which is why `c1` comes before `m1`.)

- [ ] **Step 2: Run the tests to see them fail**

Run: `.Reds/Scripts/python -m pytest backend/tests/test_api_scouting.py -v`
Expected: FAIL with `KeyError` / `assert 404 == 200`

- [ ] **Step 3: Commit the failing tests**

```bash
git add backend/tests/test_api_scouting.py
git commit -m "test: scouting routes"
```

- [ ] **Step 4: Add the schemas** (append to `backend/api/schemas.py`)

```python
class Unit(str, Enum):
    forwards = "forwards"
    midfield = "midfield"
    defence = "defence"


class UnitWeakness(BaseModel):
    unit: str
    metric: str
    liverpool_per_90: float
    league_median_per_90: float
    rank: int
    clubs: int


class WeaknessesResponse(BaseModel):
    season: int
    movers_excluded: int
    weaknesses: list[UnitWeakness]
    label: str


class Target(BaseModel):
    player_id: str
    player: str
    team: str
    per_90: float
    percentile: float
    other_percentiles: dict[str, float | None]


class TargetsResponse(BaseModel):
    season: int
    unit: str
    metric: str
    players: list[Target]
    label: str
```

- [ ] **Step 5: Write the routes and register them** (in `backend/api/main.py`: `from backend.api.routes import era, health, matches, meta, players, scouting` and add `scouting.router` to the end of `ROUTERS`)

```python
# backend/api/routes/scouting.py
from fastapi import APIRouter, Depends, Query

from backend.analysis.scouting import SCOUTING_LABEL, unit_weaknesses, weakness_targets
from backend.api.convert import to_plain
from backend.api.deps import get_settings, get_store
from backend.api.schemas import TargetsResponse, Unit, WeaknessesResponse
from backend.api.store import Store
from backend.config import Settings

router = APIRouter(prefix="/scouting", tags=["scouting"])


@router.get("/weaknesses")
def weaknesses(season: int, store: Store = Depends(get_store)) -> WeaknessesResponse:
    result = unit_weaknesses(store.player_seasons, store.rosters, store.shots, store.matches, season)
    return WeaknessesResponse(**to_plain(result), label=SCOUTING_LABEL)


@router.get("/targets")
def targets(
    season: int,
    unit: Unit,
    metric: str,
    top_n: int = Query(10, ge=1, le=50),
    store: Store = Depends(get_store),
    settings: Settings = Depends(get_settings),
) -> TargetsResponse:
    players = weakness_targets(store.player_seasons, season, unit.value, metric, settings.min_minutes, top_n)
    return TargetsResponse(season=season, unit=unit.value, metric=metric,
                           players=to_plain(players), label=SCOUTING_LABEL)
```

- [ ] **Step 6: Run the tests to see them pass**

Run: `.Reds/Scripts/python -m pytest backend/tests/test_api_scouting.py -v`
Expected: 3 passed

- [ ] **Step 7: Commit**

```bash
git add backend/api/schemas.py backend/api/routes/scouting.py backend/api/main.py
git commit -m "feat: scouting routes - unit weaknesses and targets"
```

---

### Task 22: Real-database smoke test, README, and the Part B pull request

**Written by:** Claude (the comprehension checkpoint is yours)

**Files:**
- Create: `backend/tests/test_api_real_data.py`
- Modify: `README.md`

- [ ] **Step 1: Write the smoke test**

```python
# backend/tests/test_api_real_data.py
"""The API started the way it really runs: loading the real database at
startup. Deselected by default and in CI; run with `pytest -m integration`."""

import pytest
from fastapi.testclient import TestClient

from backend.api.main import create_app

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def real_client():
    with TestClient(create_app()) as client:  # runs the startup load
        yield client


@pytest.mark.parametrize("path", [
    "/api/v1/health",
    "/api/v1/meta/seasons",
    "/api/v1/meta/matches?season=2025",
    "/api/v1/era/compare?metric=ppda",
    "/api/v1/era/opponent-formations?grouping=family",
    "/api/v1/matches/2025-02-23/diagnosis",
    "/api/v1/matches/2025-02-23/xg-timeline",
    "/api/v1/matches/2025-02-23/shots",
    "/api/v1/matches/2025-02-23/lineup",
    "/api/v1/players/1250/radar?season=2024",
    "/api/v1/players/1250/onoff",
    "/api/v1/scouting/weaknesses?season=2024",
    "/api/v1/scouting/targets?season=2024&unit=forwards&metric=npxg",
])
def test_every_view_answers_on_the_real_database(real_client, path):
    assert real_client.get(path).status_code == 200


def test_salahs_career_on_off_through_the_api(real_client):
    assert real_client.get("/api/v1/players/1250/onoff").json()["without_matches"] == 27
```

- [ ] **Step 2: Run it**

Run: `.Reds/Scripts/python -m pytest -m integration backend/tests/test_api_real_data.py -v`
Expected: 14 passed

- [ ] **Step 3: Commit**

```bash
git add backend/tests/test_api_real_data.py
git commit -m "test: every API view answers on the real database"
```

- [ ] **Step 4: Try it by hand**

Run: `.Reds/Scripts/python -m uvicorn backend.api.main:app --reload`, open http://127.0.0.1:8000/docs, and call a few endpoints from the page. Stop it with Ctrl+C.

- [ ] **Step 5: Update the README**

Replace the sentence "The API and frontend dashboard described in the [design spec](docs/superpowers/specs/2026-09-19-redsahead-design.md) are not built yet." with:

```markdown
It also holds the **API** ([plan 3](docs/superpowers/plans/2026-12-09-redsahead-plan3-analysis-api.md)): every dashboard view served as JSON by FastAPI, with sample sizes and "correlation, not causation" labels in the responses themselves. The frontend dashboard is not built yet.
```

and add a section:

````markdown
## Running the API

```bash
.Reds/Scripts/python -m uvicorn backend.api.main:app --reload
```

Then open http://127.0.0.1:8000/docs for an interactive page listing every endpoint. The API loads the database once at startup, so restart it after rebuilding the data.
````

```bash
git add README.md
git commit -m "docs: document the API in the README"
```

- [ ] **Step 6: Run the whole suite, offline and real-data**

Run: `.Reds/Scripts/python -m pytest -v` then `.Reds/Scripts/python -m pytest -m integration -v`
Expected: both all passed (note any Understat site checks that fail because the site is down)

- [ ] **Step 7: Comprehension checkpoint (you answer, Claude checks)**

1. A request arrives for `/api/v1/players/1250/onoff?manager=Slot`. Name, in order, every file it passes through and what each one does.
2. Why does `lifespan` check `dependency_overrides` before loading the store?
3. What would you change to switch from "load everything at startup" to "query DuckDB on each request", and what would stay the same?
4. Why does `/era/compare` give the same p-value on every restart?

- [ ] **Step 8: Push and open the Part B pull request (you)**

```bash
git push -u origin feat/plan3-api
```

Suggested pull request title: `Plan 3 Part B: the FastAPI layer for all four views`. Suggested body:

```markdown
Serves every dashboard view as JSON, as designed in
docs/superpowers/specs/2026-12-09-redsahead-plan3-analysis-api-design.md (section 5).

- `backend/api/`: an in-memory store (the only code that reads DuckDB), thin routes under `/api/v1`, Pydantic response models, `NotFound` → 404 and `InvalidChoice` → 422.
- Endpoints for meta lists, Era Comparison, Match Diagnosis, Player Profiles and Scouting, plus `/health`.
- Slow era calculations cached with a fixed seed; CORS open to the React dev server only.
- Contract tests against fixture tables; a smoke test of every view against the real database under the `integration` marker.
```
