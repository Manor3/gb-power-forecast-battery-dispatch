# Handover: the probabilistic day-ahead demand module

From the claude.ai project chat to Claude Code, 1 December 2026. `Spec.md` is the formulation;
this file is the state of play. The standing rules are in `CLAUDE.md`.

## 1. Where things stand

- **Spec pre-registered and committed:** `e33f7ee` (spec), `a7577b3` (section 8, plus
  `calibration.py`, `loaders.py`, `run_contest.py`), `1380897` (the ladder plus section 9's
  six clarifications). Each was pushed before the runs it governs; the `created_utc` stamps in
  the `contests` and `contest_runs` tables can confirm it for the writeup.
- **Contest `demand_q1` registered** in `data/session2.db`: 19 levels (0.05 to 0.95), validation
  2025, test 2026-01-01 to 2026-12-31, scored once, from 8 January 2027.
- **Six validation runs stored, one attempt each, budgets used:**

| Rung | Member | CRPS 2025 (MW) | 50% / 80% / 90% coverage | 90% width (MW) |
|---|---|---|---|---|
| Bar | `dressed_neso` | 518.6 | 49.5 / 78.6 / 88.5% | 2,742 |
| Reference | `neso_point` | 701.0 | — | — |
| Null | `dressed_v1` | 778.4 | 48.3 / 77.1 / 87.1% | 4,040 |
| Reference | `v1_point` | 1,049.3 | — | — |
| Floor | `dressed_naive` | 1,663.9 | 48.9 / 77.2 / 86.6% | 8,586 |
| Sanity | `clim` | 1,819.5 | 35.4 / 62.2 / 73.4% | 6,581 |
| Contestant | `qra_v1` (2 Dec) | 788.6 | 48.2 / 78.7 / 89.2% | 4,279 |
| Contestant | `qgbm_v1` (2 Dec) | 818.8 | 31.0 / 56.1 / 67.7% | 2,755 |

- **`v1_point` reproduced Session 2's v1 exactly:** MAE 1,049.0 MW both ways, largest
  single-period difference 0.00 MW over 17,520 periods.
- **Tests:** 291 pass on Windows (2 December 2026, after `qra_v1`).
- **Steps 1 to 3 done (1 to 2 December 2026):** the fingerprint fix and pins (`7018eb5`),
  clarifications 7 to 9 (`5f8ab33`) and 10 (`32e777b`), `qra_v1` (`cffa416`, run once).

## 2. Remaining work, in order

| # | Step | Norman | Notes |
|---|---|---|---|
| 1 | Make the fingerprint handle `sklearn`; pin scikit-learn | Approves the dependency | Section 4. Prove the six stored configs still match exactly |
| 2 | Draft clarifications 7 to 9 | Approves, then commit | Section 3 lists them. Commit before the runs they affect |
| 3 | `qra_v1` in a new `qra.py` | Approves the run | Section 5 |
| 4 | `qgbm_v1` in a new `qgbm.py` | Approves the run | About 19 times v1's backtest time |
| 5 | `cqr_v1` in a new `cqr.py` | Approves the run | Built on `qgbm_v1`'s quantiles |
| 6 | Freeze: `contest.freeze(con, "demand_q1", nine members)` | Gives the go-ahead | No validation attempts after this, ever |
| 7 | The test stage in `run_contest.py`, and the support check | Reviews | Write and test on synthetic data before January |
| 8 | From 8 January 2027: audit, then the one test run, then scoring | Runs or approves each | Section 6 |
| 9 | Writeup: a short report, README results and code map, interview lines | Edits | Publish the null if nothing wins |

Later, only if wanted: the Session 4 daily live runner, and price as its own spec.

## 3. Clarifications (done: superseded by `Spec.md` section 9)

The table below was the handover's first draft. The approved rules differ: read `Spec.md`
section 9, not this. In particular, ACI starts at nominal on 1 January 2025 and the test
carries 2025's final α into 2026 (clarification 7).

| # | Open point | Suggested rule |
|---|---|---|
| 7 | `cqr_v1` needs 56 graded days of `qgbm_v1` forecasts before 1 January 2025, but `qgbm_v1` is stored for 2025 only | The cqr run backtests `qgbm_v1` (same code) from 2024-11-05 as warm-up, not stored. ACI starts each run at nominal α on the warm-up's first day |
| 8 | Pools and training data in the test, which `HISTORY_RULE` only describes for validation | Before 2026: the contest's own 2025 validation rows (`v1_point`, `neso_point`, `qgbm_v1`; the naive is computed). Within 2026: each member's own test forecasts, graded by τ |
| 9 | Which attempt per contestant family enters the freeze | Fix the rule before running attempts. For example: the lowest 2025 CRPS among attempts that pass the gate, or the lowest CRPS if none passes |

## 4. The fingerprint and the new dependency

- **The bug:** `store.fingerprint` calls `importlib.metadata.version(import_name)`, which fails
  for `sklearn`, whose distribution is `scikit-learn`.
- **The fix:** resolve versions through `importlib.metadata.packages_distributions()`, keeping
  the *keys* as import names. Existing keys (numpy, pandas, lightgbm, holidays) then stay
  identical. Make `run_contest.code_drift` use the same lookup.
- **The proof:** read each stored validation config from `contest_runs` and check
  `store.config_diff(stored, run_contest.member_config(name)) == []` for all six. Add a test.
- **Installing:** `pip install --dry-run scikit-learn==<version>` first. If it would move numpy,
  pandas or lightgbm, stop. `requirements.txt` has no trailing newline, so add one before
  appending the pin.
- **`common-support` needs scikit-learn too** (for the support check).

## 5. The three contestants, with the practical details

All three: 19 levels, one row per settlement period, each row sorted with
`calibration.rearrange` before storing, and the crossing rate logged. Up to three named
attempts per family (`qgbm_v1`, `qgbm_v1b`, `qgbm_v1c`). Each gets its own `ROOTS`, so its
config locks its new module too; `member_config` needs a branch per family.

- **`qra_v1`:** q_u = β₀(u, b) + β₁(u, b) × v1, one fit per level and per 4-hour block b
  (6 blocks): 114 small LPs per monthly refit. Solve with scikit-learn's `QuantileRegressor`,
  `alpha=0` (its default is an L1 penalty of 1.0, which is wrong here), `solver="highs"`.
  Train on the last 365 days of v1's out-of-sample forecasts graded by τ. In 2025 those are
  Session 2's stored `gbm_v1` 2024 rows plus this contest's `v1_point` 2025 rows.
- **`qgbm_v1`:** one LightGBM model per level, `objective="quantile"`, `alpha=u`, with every
  other entry of `gbm.PARAMS` unchanged, v1's 18 features and v1's target (y minus the
  naive). Monthly refit on the expanding window from 2022-01-01. `backtest.run_backtest`
  always fits with `gbm.PARAMS` and both files are locked, so write the loop in `qgbm.py`,
  reusing their functions without editing them. `gbm.fit(X, y, params=...)` takes the quantile
  settings. **Add a reproduction test:** with `objective="regression"`, the qgbm loop must
  reproduce v1's forecasts exactly. That proves the loop is v1's.
- **`cqr_v1`:** per `Spec.md` section 5, for each pair (u, 1 − u) with u ≤ 0.45. Its pool is
  every period of the last 56 graded days of `qgbm_v1` forecasts. ACI uses γ = 0.005, with
  err_t used once the day is graded. Needs clarification 7 first.

## 6. The test run (from 8 January 2027)

1. Rerun `audit_test_period.py` from the repo root and save its output. It's committed at the
   root, not in `archive/`. Data fetched *after* the freeze may show as CHECK: that's
   acceptable only if the freeze timestamp precedes it.
2. One run: `contest.check_test` with every member's config *before* any work, then compute
   all nine members for 2026. This is the first time 2026 data is fetched. Finish with one
   `contest.save_test`.
3. Score with `calibration.primary_tests(frames, "dressed_v1", ["qra_v1", "qgbm_v1", "cqr_v1"],
   levels)`, on frames from `contest.read_quantiles` with ungraded rows dropped and logged.
   Then `summary`, `gate`, `breakdown` (month, day type, half-hour) and `reliability` per
   member, plus the secondary comparisons.
4. **Support check (`Spec.md` section 7):** use k = 10 at the 99th percentile, on standardised
   forecast temperature, irradiance and wind. **Watch out:** `common-support`'s
   `support_radius` queries the training points against themselves, so each point is its own
   first neighbour. That isn't the leave-one-out distance the spec asks for: use k + 1 on the
   training rows, or compute it directly.

## 7. Things that bit us, and the fixes

| What happened | Fix, or rule |
|---|---|
| The reproduction gate failed on synthetic data: 199 MW in one period | pandas' default CSV parser can be one bit off for 17-digit floats on Linux, and LightGBM's bins amplify that. `loaders.read_cached` now uses `float_precision="round_trip"`. Real feeds round-trip either way |
| A test passed on Linux and failed on Windows | It asserted that lossy behaviour. Test what must hold everywhere |
| `KeyError: 0.5` after a merge | pandas merge suffixes turn float level labels into strings. Rename the columns before merging |
| A mutant "caught" by an unrelated test | A stale `.pyc` from a same-length edit. Clear `__pycache__` and set `PYTHONDONTWRITEBYTECODE=1` |
| `run_session2.main()` failed for 2023 | Its MASE scale needs a year after `TRAIN_START`'s. Tests monkeypatch `score_year` |
| No v1 forecasts in synthetic late 2023 | The synthetic forecast archive starts 2024-01-03. Tests needing history monkeypatch `test_run_session2.FORECAST_ARCHIVE_START` |
| Push blocked | Private email on the commit. Use the noreply address |

- **Insight for the writeup:** in the kill-rule test, an overconfident contestant beat the null
  by 95 MW of CRPS with 57% coverage on its 90% interval. Only the gate stopped it winning.
- **Insight for the writeup:** both dressed members landed within 1 MW of what a calibrated
  Gaussian predicts on the 19-level grid: 0.741 × MAE, which is 778 and 520 MW.
- **For the writeup, `qra_v1`: 1 of 3 attempts used, and why.** It lost to the null by 10.2 MW
  (DM p 0.28 on validation) and failed the gate in 6 months at 50%. Fitted slopes were 0.93 to
  1.03, so freeing the slope bought nothing. The 365-day window refitted monthly gives one
  season-average spread: 96-97% coverage at 90% in May and September, 75-80% in December
  and January. The obvious fix (a shorter window, or a daily refit) would change what
  `Spec.md` section 5 fixes, so no further attempt was run: approved 2 December 2026.
- **For the writeup, `qgbm_v1`: 1 of 3 attempts used, no bug found.** CRPS +40.4 MW against the
  null (DM p < 0.001 on validation). Its median matched v1's MAE (1,049.0 MW) and its training
  rows matched v1's at all 12 refits, but its 90% interval covered 67.7%. A spread has to be
  learned from out-of-sample errors: qgbm learned it from in-sample residuals under the true
  weather, which never contain the weather-forecast error. 99.94% of rows crossed before sorting:
  19 separate models, with adjacent levels about 65 MW apart in the centre.
- **Further attempts (clarification 12):** for all three contestants, an attempt b or c only
  fixes a named bug in a stored attempt, shown by a test that fails on the old code, with no
  change to any decision. The writeup lists every attempt and its reason.
- **Insight for the writeup:** dressing is right in the centre but leaks at the tails (87–88.5%
  at 90%). The null itself would fail the gate, so a contestant's realistic route to a win is
  the tails.

## 8. Map of the module

| File | Role |
|---|---|
| `Spec.md` | The pre-registration: decisions, definitions, protocol, clarifications |
| `contest.py` | The lock and the quantile store: register, validate, freeze, test once; triggers refuse rewrites |
| `calibration.py` | Scores, calibration checks, block bootstrap, Holm, the gate, the kill rule |
| `ladder.py` | The five benchmarks' rules |
| `loaders.py` | Fetching and caching (moved out of `run_session2.py`; locked) |
| `run_contest.py` | The runner: registration check, drift check, budget, members, reproduction gate. `MEMBER` takes one name or a list |
| `audit_test_period.py` | Read-only audit: has anything on this machine touched 2026? |

- **Numbers to keep:** v1's 2025 MAE is 1,049 MW and NESO's 701. The 19-level grid's CRPS runs
  4.8% above the continuous figure for a spread forecast (1.0% at 99 levels), and is exact for a
  point forecast.
- **Norman's draft spec and study card** ("Say it out loud", a Claude Doc on claude.ai) live at
  https://claude.ai/artifact/B8Cc2VYCDUPqCavLsyy5Ff. Claude Code can't open it; Norman can.
