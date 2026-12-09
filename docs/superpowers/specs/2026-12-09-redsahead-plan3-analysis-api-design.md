# RedsAhead — Plan 3 Design: Analysis Gaps and API

*Date: 2026-12-09. Builds on the main spec, [2026-09-19-redsahead-design.md](2026-09-19-redsahead-design.md) (§3 architecture, §4 views, §9 step 4).*

## 1. Goal

Plan 2 built the core of the analysis layer but left gaps in every one of the four dashboard views (main spec §4). Plan 3 fills those gaps first (**Part A**), then exposes every view through a FastAPI layer (**Part B**), so that Plan 4 builds the React dashboard on a complete backend rather than on whatever happened to exist.

One plan, delivered as two pull requests: Part A (analysis), then Part B (API).

## 2. Scope

**In:**
- Part A: new analysis functions for each view (§4), two changes to existing code (diagnosis columns, own goals in score reconstruction).
- Part B: the FastAPI app, its data store, response models and endpoints (§5).

**Out, recorded so nothing here blocks them later:**
- **Data refresh.** Blocked since 2026-11-30 by an Understat outage. Independent of this plan: Parts A and B run on the current database (510 matches through 2026-09-20), and after a rebuild the API only needs a restart.
- **Multi-league player database** (§8). Its own spec and plan after Plan 3.
- **Adjusted lineup effects** stay withheld: they failed their validation gate in Plan 2. A stint-level model is a possible future experiment.
- Newly-promoted-team handling in `strength.predict_xg` (Plan 2 placeholder).
- The frontend (Plan 4).

## 3. API architecture

```
backend/api/
  main.py      creates the app, loads the store at startup, mounts routers under /api/v1, CORS
  store.py     the only code that touches DuckDB (reuses backend/analysis/data.py loaders)
  schemas.py   Pydantic response models: the contract with the frontend
  routes/      health.py, meta.py, era.py, matches.py, players.py, scouting.py
```

A request travels dashboard → route → analysis function(s) → store, and the reply goes back through a response model as JSON.

**Four rules keep it easy to refactor or rebuild later:**

1. **One place touches the database.** Only `store.py` reads DuckDB. Changing the runtime strategy (below) or the database means rewriting that one file.
2. **Routes hold no logic.** A route reads its parameters, calls one analysis function and returns a response model. If a route would need more than that, the missing piece becomes an analysis function.
3. **Responses have their own shapes.** Every endpoint returns a Pydantic model, never a raw DataFrame, so renaming an internal column never reaches the dashboard.
4. **Versioned addresses.** Everything lives under `/api/v1`. A breaking change to a reply goes to `/api/v2` while v1 keeps working.

**Runtime: load once, serve from memory.** The tables (about 28k rows) are loaded into memory at startup. Slow calculations (bootstrap intervals, permutation tests) are cached per parameter set and use a fixed random seed, so results do not shift between restarts. After a rebuild, the API is restarted. The store reaches routes through FastAPI's `Depends(get_store)`, which is also how tests swap in small fixture tables (`app.dependency_overrides`).

**CORS:** only the local React development origin is allowed.

**New dependencies:** `fastapi`, `uvicorn` (runtime); `httpx2` (development, needed by FastAPI's test client; current Starlette deprecates the older `httpx` for this).

## 4. Part A — analysis gaps

### 4.0 Conventions for every new function

1. **One function per dashboard panel**, so each route is a single call.
2. **Inputs are DataFrames and plain arguments.** Thresholds (`min_matches`, `min_minutes`, `diagnosis_flag_z`) are passed in by the caller; the API reads them from `config/settings.yaml`. Analysis never reads config, DuckDB or the network.
3. **Every result carries its sample size(s)** and a `below_threshold` flag wherever a threshold applies.
4. **Errors:** an unknown match or player raises `NotFound` (a `LookupError`); an unknown metric, unit, grouping or competition raises `InvalidChoice` (a `ValueError`). Both live in `backend/analysis/errors.py`. The API maps exactly these two classes, never plain `ValueError`: pydantic's `ValidationError` is also a `ValueError`, and a bug building a response must stay a 500. Data that exists but isn't covered (for example diagnosis of a cup match) is not an error: the result says it is not available, and why.
5. **Randomised functions take an `rng` argument**, so tests and the API pass a seeded generator.
6. **Seasons are identified by start year** (2025 = 2025-26), as in `player_season_stats`. The `matches` table's `"2025-2026"` strings are converted in one place.

### 4.1 Era Comparison

**`era_comparison(matches, metric, min_matches, competition="Premier League", rng=None)`**
- Per manager: mean, 95% bootstrap interval, sample size, `below_threshold` (fewer than `min_matches`). A manager with no data for that metric in that competition is reported as not available.
- Per pair (Klopp–Slot, Klopp–Iraola, Slot–Iraola): difference of means and permutation p-value; left empty when either side is below threshold.
- Metrics: `xg`, `xga`, `npxg`, `npxga`, `ppda`, `ppda_allowed`, `deep`, `deep_allowed` (Understat, Premier League only) and `possession` (FBref).
- Competition: Premier League by default; Champions League allowed, which in practice only `possession` has data for. **Competitions are never blended.** Champions League possession runs about 7 points below the league (Klopp 55.5% vs 62.2%, Slot 52.0% vs 58.7%), twice the Klopp–Slot gap in the league, so a blended average would partly measure how many European nights an era had. Domestic cups and the Europa League are excluded, since weaker opponents inflate possession there (Europa League under Klopp: 69.0%).
- Built on the existing `era_means`, `bootstrap_ci` and `permutation_test`.

**`formation_usage(matches)`**
- Per manager and Liverpool formation: matches and share of that manager's matches. All competitions: formation choice is descriptive and FBref records it for every match. A missing formation is counted as `"unknown"`, never dropped.
- Real data: Klopp used 4-3-3 in 348 of 390 matches, Slot 4-2-3-1 in 90 of 113, Iraola 4-2-3-1 in 7 of 7.

**`opponent_formation_outcomes(matches, grouping, min_matches)`**
- `grouping="family"`: back four (formation starts with 4, including the `4-4-2◆` diamond) vs back three/five (starts with 3 or 5). `grouping="exact"`: the formation as recorded, for the drill-down. Missing → `"unknown"`.
- One row per manager, opponent group and competition: matches, points per match and xG difference per match, each measure with its own `below_threshold`.
- Two competitions, never blended (the same reasoning as possession in `era_comparison`): Premier League rows carry points and xG difference; Champions League rows carry points only, since Understat has no xG for European matches. Domestic cups and the Europa League are excluded: weaker opponents would inflate points.
- Points: W = 3, D = 1, L = 0 from FBref's `result`, which is recorded before any penalty shootout. The 2025 Champions League exit to PSG is the L of the 0-1 on the night.
- Label: "opponent strength not controlled".

### 4.2 Match Diagnosis

A match is identified by its date: no two Liverpool matches share a date (checked across all 510). Diagnosis covers league matches; for any other match it returns not available.

**Change to existing code:** `diagnosis.DIAGNOSIS_COLUMNS` gains `xga` and `deep_allowed`. Today it covers only `xg`, `ppda` and Liverpool's own `deep`, so it cannot see a defensive structure breaking.

**`match_diagnosis(matches, date, flag_z)`**
- z-scores (existing `z_scores`) for `xg`, `ppda`, `deep`, `xga`, `deep_allowed` against the era baseline (existing `era_baseline`: the last 10 league matches under the same manager, at least 5), with the baseline size.
- Flags, raised only in the bad direction:
  - **press dropped off:** `ppda` z ≥ `flag_z`;
  - **structure likely broke:** `deep_allowed` z ≥ `flag_z` or `xga` z ≥ `flag_z`.
- `flag_z` is `diagnosis_flag_z: 2.0` in `settings.yaml`. On the 332 league matches that have a baseline, a cut-off of 1.5 flags 26% of matches (any of the three), 2.0 flags 16% and 2.5 flags 12%. 2.0 keeps a flag meaning "unusual".
- Also returns opponent, result, Liverpool's formation and the opponent's formation.
- Label: a proxy, not a proven cause. Example: Manchester City away, 2025-02-23, PPDA z = 4.7 in a 2-0 win; Liverpool sat deep while leading.

**Fix to existing code: own goals** (approved by the user, 2026-12-09). `lineup.reconstruct_score` counts only shots with result `"Goal"`. Understat records an own goal as result `"OwnGoal"` (xG 0) under the side of the player who scored it, and it counts for the other team. That rule reproduces the final score in all 347 Liverpool league matches in the database; the current function gets 30 of them wrong. The fix comes with a test. Its existing callers feed only the withheld lineup-effects model, so no shipped number changes; re-running that model's gate is an open item (§10).

The three match-detail functions below find the match by date, like `match_diagnosis`, and return not available for a match Understat doesn't cover.

**`xg_timeline(matches, shots, date)`**
- Per team: cumulative xG as a step series by minute, starting at 0, with goals marked using the corrected score rule.
- Also returns Understat's match-level xG. Summed shot xG differs from it by 0.03 on average (95th percentile 0.17, maximum 0.55), so the panel can show both instead of two numbers quietly disagreeing.

**`shot_map(matches, shots, date)`**
- One row per shot: team, minute, shooter, assister, situation, shot type, result, xG, x, y. The coordinate convention is documented and tested in this one place: fractions of the pitch's length and width from the shooting team's point of view, attacking towards x = 1.

**`match_lineup(matches, rosters, date)`**
- Both teams: player, position, role (started, substitute or unused), minutes, entry and exit minute (existing `entry_minute`, which handles chained substitutions), cards.

### 4.3 Player Profiles and Player Impact

**`player_radar(player_seasons, player_id, season, min_minutes)`**
- Five stats per 90 (`xg`, `xa`, `key_passes`, `xg_chain`, `xg_buildup`), each with a percentile among Premier League players in the same primary position group that season (own league first, §8).
- The comparison pool holds only players with at least `min_minutes`. A player below the threshold still gets his numbers, ranked against that pool and flagged `below_threshold`. The pool size is returned.
- Built on the existing `percentile_ranks`.

**`players_like(player_seasons, player_id, season, min_minutes, top_n=10)`**
- "Players like him": the existing `similar_players`, unchanged, plus whether the player is eligible himself. Below `min_minutes` he gets no lookalikes rather than noisy ones. An unknown player raises `NotFound`.

**`lineup_effect_status(player_seasons, player_id)`**
- Returns `withheld` with the reason (the effects failed their held-out gate in Plan 2), so the panel explains why it is empty.
- **FBref basic actions are dropped from the radar.** FBref lost its Opta data in 2026; what remains (goals, assists, cards, minutes, starts) duplicates Understat.

**`onoff_summary(player_id, matches, rosters, min_matches, manager=None, season=None)`**
- Runs the existing `raw_onoff` for `goals_for`, `goals_against`, `xg`, `xga` and `ppda`.
- **Window: the player's Liverpool career**, first appearance to last, across managers. Matches before he arrived or after he left never count as "without him". Optional `manager` and `season` filters narrow the window. Why the career: Salah has 27 league matches without him across his career, and at most 11 in any single season.
- Returns how many "without him" matches came from each season, so concentration is visible. Example: 33 of van Dijk's 47 come from 2020-21, his injury season, when other defenders were out too.
- Greyed out when either group has fewer than `min_matches`, in addition to the existing minutes threshold.
- Label: confounded by opponents and teammates.

**Adjusted lineup effects:** withheld; no Part A work.

### 4.4 Scouting

**`unit_weaknesses(player_seasons, rosters, shots, matches, season)`**
- Units by Understat primary position: forwards (F), midfield (M), defence (D). Goalkeepers are excluded, since Understat has no goalkeeping stats.
- A unit's per-90 is its total output divided by its total minutes, times 90. Every player who played in the unit counts: thresholds judge individual players, not units.
- Each unit is judged only on stats that fit its job:

  | Unit | Stats |
  |---|---|
  | Forwards | goals, npxG, xG, shots, xA, key passes |
  | Midfield | xA, key passes, xGChain, xGBuildup, npxG |
  | Defence | xGBuildup, xGChain |

- Output: Liverpool's rank (1–20) per unit and stat against the same unit at the other 19 clubs, weakest first.
- **Liverpool's unit totals are added up match by match** from the rosters of Liverpool's league matches, so players who moved mid-season count for exactly their Liverpool matches (van Dijk 2017-18 has 2,252 minutes split between Southampton and Liverpool). npxG per match is the xG of non-penalty shots, from the shots table. Unit membership uses the player's season primary position, the same rule as for other clubs.
- **Other clubs' totals come from season totals**, leaving out players who moved mid-season (their totals can't be split by club; they hold 0.4–2.8% of a season's minutes). The count left out is returned.
- Label: Understat measures attack and build-up only, so defensive and pressing weaknesses cannot show up here.

**`weakness_targets(player_seasons, season, unit, metric, min_minutes, top_n)`**
- Players in that position group at the other clubs (anyone with Liverpool in his team string that season is excluded), with at least `min_minutes`, ranked by percentile on the weak stat (existing `percentile_ranks`). Each also shows his percentiles on the unit's other stats.
- Players who moved mid-season are included: a player's per-90 belongs to him.
- "Find more like him" is the existing `similar_players`. Premier League only until §8.

### 4.5 Lists for the dashboard's pickers

- **`season_list(matches)`:** every season with its label (`"2025-26"`) and its managers in the order they managed it.
- **`match_list(matches, season)`:** one season's matches by date, all competitions, marking which have Understat data (and so a diagnosis).
- **`squad(player_seasons, season)`:** Liverpool's players that season, mid-season arrivals included, most minutes first.

## 5. Part B — endpoints

All endpoints are `GET` under `/api/v1`.

| Endpoint | Calls |
|---|---|
| `/meta/seasons`, `/meta/matches?season=`, `/meta/players?season=` | `season_list`, `match_list`, `squad` |
| `/era/compare?metric=&competition=` | `era_comparison` |
| `/era/formations` | `formation_usage` |
| `/era/opponent-formations?grouping=` | `opponent_formation_outcomes` |
| `/matches/{date}/diagnosis` | `match_diagnosis` |
| `/matches/{date}/xg-timeline` | `xg_timeline` |
| `/matches/{date}/shots` | `shot_map` |
| `/matches/{date}/lineup` | `match_lineup` |
| `/players/{player_id}/radar?season=` | `player_radar` |
| `/players/{player_id}/similar?season=` | `players_like` |
| `/players/{player_id}/onoff?manager=&season=` | `onoff_summary` |
| `/players/{player_id}/lineup-effect` | `lineup_effect_status` |
| `/scouting/weaknesses?season=` | `unit_weaknesses` |
| `/scouting/targets?season=&unit=&metric=&top_n=` | `weakness_targets` (`top_n` 1–50, default 10) |
| `/health` | when the data was loaded and table sizes, to confirm a restart after a rebuild |

Fixed-choice parameters are enums: `competition` = `premier-league` or `champions-league`; `grouping` = `family` or `exact`; `unit` = `forwards`, `midfield` or `defence`. They are mapped to the data's own values (for example FBref's `"Champions Lg"`) in one place.

**Responses.** Every response that carries a statistical claim includes its sample sizes, its `below_threshold` flags and the label text the panel must show. Keeping the labels in the backend means no panel can forget one (main spec §3).

**Errors.**

| Situation | Reply |
|---|---|
| Unknown match or player (`NotFound`) | 404 |
| Unknown metric, unit, grouping or competition (`InvalidChoice`), or a malformed parameter | 422 |
| The thing exists but has no data (e.g. diagnosis of a cup match) | 200, with `available: false` and the reason |
| A bug | 500 |

## 6. Configuration changes

- `config/settings.yaml`: add `diagnosis_flag_z: 2.0`.
- `pyproject.toml`: add `fastapi`, `uvicorn`; development: `httpx2`.

## 7. Testing

- **Part A:** unit tests for every function on small hand-made tables, written before the function. Real-data checks run under the existing `integration` marker (deselected by default and in CI, which has no database): the own-goal rule reproduces every league score; match-by-match sums equal Understat's season totals for players who did not move (npxG to within 0.0001, since it is rebuilt shot by shot); Salah's career window has 27 "without him" matches; Manchester City away 2025-02-23 raises the press flag and not the structure flag; the 2.0 cut-off flags about 16% of matches.
- **Part B:** contract tests through FastAPI's test client with the store replaced by fixture tables (`dependency_overrides`). Each endpoint is tested for its reply shape, and for 404, 422 and not-available where they apply. One smoke test against the real database runs under the `integration` marker.

## 8. Multi-league rules (recorded, not built)

- A player is compared first within his own league, then across leagues.
- Cross-league rankings carry the label "not adjusted for league strength" until a league-adjustment model (for example one learned from players who moved between leagues) passes its own held-out check.
- The Eredivisie and the Primeira Liga are not on Understat. Another source's xG comes from a different model, so mixing the two breaks like-for-like comparison. Open decision: compare those leagues on shared basic stats only, or find one source that covers all seven leagues.
- This is its own spec and plan after Plan 3. Plan 3's player functions take the player table as an argument, so a larger multi-league table can slot in.

## 9. Delivery

- **Branches:** from `main`, after PR #5 (`fix/refresh-current-season`). `feat/plan3-analysis` for Part A (this spec is its first commit), then `feat/plan3-api` for Part B. One pull request each.
- **Commits at every small step:** a failing test, then the code that passes it. The history documents how the work was built. CI runs on every push, so push after a passing step.
- **Who writes what:**

  | Written by the user | Written by Claude, explained step by step |
  |---|---|
  | `formation_usage` and the formation-family grouping | shared conventions and error types |
  | `opponent_formation_outcomes` | `era_comparison` |
  | `xg_timeline`, `shot_map` | diagnosis flags and the own-goal fix |
  | era and match routes (Part B) | `match_lineup` |
  | | `player_radar`, `players_like`, `lineup_effect_status` |
  | | `onoff_summary` |
  | | `unit_weaknesses`, `weakness_targets` |
  | | the picker lists |
  | | the store, `main.py`, the test setup; meta, player and scouting routes |
- **Order:** Part A by view (era, diagnosis with the own-goal fix, players, scouting). Part B: dependencies, store, `main.py` and `/health`, then routes in the same view order.

## 10. Open items and known limitations

- **Re-run the lineup-effects gate** after the own-goal fix, since the score-state controls change for 30 matches. The effects stay withheld unless the gate passes. A preview run on 2026-12-09 with the fix still fails it (full model RMSE 1.4907 vs 1.4057 without player information; Plan 2 had 1.4774).
- **Iraola era:** 5 league matches, so greyed out until the data refresh.
- **2026-27 season:** most players are below `min_minutes` until more matches are played.
- **Data refresh** is blocked by the Understat outage (§2).
- **Shot xG vs match xG** can differ by up to 0.55 in a match (§4.2).
