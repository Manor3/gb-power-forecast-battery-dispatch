# Handover: the probabilistic day-ahead demand module

Written 4 December 2026 for a fresh session. With `CLAUDE.md` (the standing rules) and `Spec.md`
(the pre-registration), this file is all you need. Read all three before doing anything.

## 1. Where things stand

- **The contest `demand_q1`** is registered in `data/session2.db` (gitignored). It has 19
  levels (0.05 to 0.95), validates on 2025, and tests on 2026-01-01 to 2026-12-31, scored once,
  from 8 January 2027.
- **Validation is done:** nine members, one attempt each. Nothing is frozen yet.
- **All code for the freeze, the test and the score is built** and tested on synthetic data
  (step 7, 3 and 4 December 2026). Nothing has run on real data since `cqr_v1`.
- **Last commits:** in this order, `Spec.md` (clarifications 14 to 16), this file, then the
  step 7 code. Earlier: the fingerprint fix and pins `7018eb5`; clarifications 7 to 9
  `5f8ab33`, 10 `32e777b`, 11 and 12 `7c9c798`, 13 `a9ee8cb`; `qra_v1` `cffa416`, `qgbm_v1`
  `b3527eb`, `cqr_v1` `08224e3`.
- **Tests:** 375 pass on Windows (17 minutes locally with a Spyder console busy alongside; CI took
  4 to 7 minutes a job before step 7's tests, limit 15). Mutation tests on the step 7 code: 67 of
  67 planted bugs caught.
- **Next:** the rehearsal (section 3, step 1). Norman has said: don't run the freeze yet.

### The validation results (2025)

| Rung | Member | CRPS (MW) | 50 / 80 / 90% coverage | 90% width (MW) |
|---|---|---|---|---|
| Bar | `dressed_neso` | 518.6 | 49.5 / 78.6 / 88.5% | 2,742 |
| Reference | `neso_point` | 701.0 | — | — |
| Null | `dressed_v1` | 778.4 | 48.3 / 77.1 / 87.1% | 4,040 |
| Reference | `v1_point` | 1,049.3 | — | — |
| Floor | `dressed_naive` | 1,663.9 | 48.9 / 77.2 / 86.6% | 8,586 |
| Sanity | `clim` | 1,819.5 | 35.4 / 62.2 / 73.4% | 6,581 |
| Contestant | `qra_v1` | 788.6 | 48.2 / 78.7 / 89.2% | 4,279 |
| Contestant | `qgbm_v1` | 818.8 | 31.0 / 56.1 / 67.7% | 2,755 |
| Contestant | `cqr_v1` | 786.4 | 49.1 / 79.1 / 89.2% | 4,355 |

- `v1_point` reproduced Session 2's v1 exactly: MAE 1,049.0 MW both ways, largest single-period
  difference 0.00 MW over 17,520 periods.
- **Attempts used:** 1 of 3 for each contestant, each with a reason (section 7). Norman approved
  no further attempts: none of the three had a bug.

## 2. The decisions: where each lives in `Spec.md`

Never restate a decision from memory: read the section. The spec is pre-registered (`CLAUDE.md`, rule 1).

| Topic | Where |
|---|---|
| The eleven headline decisions (test period, grid, pool, contestants, kill rule, gate, budget, support) | "Decisions to approve", table rows 1 to 11 |
| Target, τ, what a forecast may know | Section 1 |
| Periods and the protocol: register, reproduce v1, validate, freeze, test | Section 2 (steps 1 to 6) |
| CRPS on the grid, daily loss | Section 3 |
| Calibration, the intervals, the block bootstrap | Section 4 |
| The nine members and their rules | Section 5 |
| The kill rule, the gate, secondary reports, where it breaks, trial budget | Section 6 |
| The support check | Section 7, with clarification 15 |
| What was known about 2026 beforehand | Section 8 |
| Same period, day types, quantile type, smallest pool, midnight, history before 2025 | Section 9, clarifications 1 to 6 |
| `cqr_v1`'s base, warm-up and α start; the test carries 2025's final α into 2026 | Clarification 7 |
| Pools and training windows on validation and test | Clarification 8 |
| Which attempt enters the freeze (lowest CRPS among those passing the gate, else smallest worst miss) | Clarification 9 |
| `qra_v1`'s window before March 2024 | Clarification 10 |
| `cqr_v1`'s edge cases | Clarification 11 |
| What a further attempt may be (only a fix to a named bug, shown by a failing test) | Clarification 12 |
| What ACI's err\_t grades, and α across the year end | Clarification 13 |
| Month checks against chance (secondary; point references show n/a) | Clarification 14 |
| The support check's rows, scale and threshold (k = 11 in `support_radius`) | Clarification 15 |
| Test windows before 2025; a test run that stops; nothing about 2026 shown before the save | Clarification 16 |

**How 16b is meant (Norman, 4 December 2026):** nothing about 2026 is scored or shown before
the save. The members still use 2026's graded errors to forecast, as on validation.

## 3. The remaining steps, in order

Every step that touches real data needs Norman's go-ahead first (`CLAUDE.md`, rule 7). Run
everything from the repo root.

**Running a stage.** Each step below is a `STAGE` in `run_contest.py`, line 79.
- **In Spyder:** open `run_contest.py`, set the line to `STAGE = "freeze"` (for example), save,
  and press F5. Afterwards, set it back to `STAGE = "validation"`.
- **In PowerShell, from the repo root:**

```powershell
$env:PYTHONIOENCODING = "utf-8"
& "C:\Users\norma\AppData\Local\Programs\Python\Python313\python.exe" run_contest.py
```

### Step 1. The rehearsal (to build next; Norman asked for it on 4 December 2026)

**What Norman asked for:** a stage that runs the test's checks up to and including the exact
`cqr_v1` replay of 2025, on real data. It has no date gate, reads no 2026 data and stores nothing.
If it fails, there's still time to fix things under clarification 12, before the freeze.

**Suggested build (propose it to Norman before writing code):**
- **The switch:** a new `STAGE = "rehearsal"` in `run_contest.py`. That file isn't locked, but
  don't change anything `member_config()` reads.
- **The test's checks, in its order:** `ensure_registered(con, register=False)`, then
  `refuse_drift(con)`.
- **Checks that need a freeze, replaced:**
  - `frozen_members` and `contest.check_test` refuse an unfrozen contest. Instead, check each
    validated member's stored config against `member_config(name)` with
    `store.config_diff(...) == []`.
  - Take the nine members clarification 9 would pick (`attempt_table` and `choose`: 2025 data
    only), and check that `cqr_v1`'s base is the chosen `qgbm` member.
- **The replay:** call `replay_cqr(con, "cqr_v1", log)` exactly as `_test_run` does. Print its
  result, and log to its own file, such as `data/log_contest_rehearsal.csv`.
- **Skip only** `check_scoring_date` (the date gate), and everything after the replay.
- **Tests on synthetic data, before any real run:**
  - It stores nothing: compare the store's tables and the contest record before and after.
  - It reads no 2026 data: spy on `loaders.load_indo`, `load_ndf` and `load_weather` and on the
    fetchers. Nothing may end after 2025-12-31, except weather interpolating into 1 January 2026
    from the cached `data/weather/reanalysis_2026-01.csv` and `forecast_2026-01.csv`. That is
    what validation did, and the audit expects those two files.
  - A replay that differs stops with the same message as the test.
  - Mutation-test it (`CLAUDE.md`).
- **Real run:** check that those two weather files exist first, so nothing is fetched. Expect it
  to take a while: the replay backtests `qgbm_v1` from 2024-11-05 as its warm-up.
- **If it fails:**
  - A bug in unlocked code (`run_contest.py`): fix it with a test, then rehearse again.
  - A bug in locked code (`cqr.py`, `qgbm.py` and the other locked modules): it can't be edited.
    Clarification 12 allows `cqr_v1b` (budget 2 of 3 left) only for a named bug shown by a failing
    test. Draft that with Norman.

### Step 2. The freeze (after the rehearsal passes, with Norman's go-ahead)

- **Run:** `STAGE = "freeze"`.
- **What it does (`run_freeze`):**
  1. Refuses if already frozen, or if a family has no attempt.
  2. Prints clarification 9's table: 2025 CRPS, gate, worst miss.
  3. Checks clarification 7 (`cqr_v1` is built on the chosen `qgbm` attempt) before freezing anything.
  4. Freezes the nine, and writes `data/results/demand_q1_freeze.csv`.
- **Expect:** each family has one attempt, so it freezes exactly the nine in section 1's table.
- **After it:** no validation attempt can run, ever.
- Keep the console output for the writeup.

### Step 3. The audit (from 8 January 2027, just before the test)

```powershell
$env:PYTHONIOENCODING = "utf-8"
& "C:\Users\norma\AppData\Local\Programs\Python\Python313\python.exe" audit_test_period.py > data\audit_2027-01-08.txt
```

- **Where:** `audit_test_period.py` is at the repo root, not in `archive/`.
- **What it does:** read-only. It also reads Norman's local histories, so Norman runs it or
  approves it.
- **Verdicts:**
  - CHECK is acceptable only for data fetched after the freeze timestamp.
  - The two weather files above are expected.

### Step 4. The test (once, from 8 January 2027, after the audit)

**Run:** `STAGE = "test"` (`run_test`). In order:
1. **Checks before any work:**
   - It refuses before 8 January 2027.
   - It checks drift, every frozen config (`contest.check_test`), and `cqr_v1`'s base.
2. **The replay:** `cqr_v1`'s 2025 run is replayed. The test stops unless the replay gives back the stored rows exactly.
3. **The first 2026 data:** only now does it fetch 2026, the first time anything does.
4. **The members:** the nine run in `TEST_ORDER`, each after what it reads.
5. **The save:** one `contest.save_test` holds every member and the scored mark. Then the outturn.

**What it shows:**
- Nothing about 2026 is scored or shown before the save.
- Log lines that follow from graded errors (`HELD_BACK`: ACI's α, `qra_v1`'s slopes) join the log after the save.
- Each run keeps its log and everything it showed in `data/log_contest_test_N.csv` and `.txt`, numbered, never overwritten.

**If a run stops,** in the Spyder console at the repo root:

```python
import run_contest as rc
rc.check_stopped_run(1)   # (why it stopped, the lines it can't vouch for): read those by hand
```

- Run again unchanged after an outside failure, such as a download.
- After a bug, run again only after a fix in the style of clarification 12.
- The writeup lists every stopped run with its reason.

### Step 5. The score (after the test; read-only, can run again)

`STAGE = "score"` (`run_score`). It prints, in order:
- the primary test and its verdict
- the headline per member and the gate
- secondary comparisons and the point references
- clarification 14's month checks, with the overall checks beside them
- where it breaks, the support check, and the attempts used

Every table goes to `data/results/demand_q1_test_*.csv`, and the log to `data/log_contest_score.csv`.

### Step 6. The writeup

- **What:** a short report, README results and code map, and interview lines.
- **What it must include:**
  - publish the null if nothing wins (section 6)
  - list every attempt and every stopped run, with reasons
  - mark 2025's month checks as computed after 2025 was seen

Later, only if wanted: a Session 4 daily live runner, and price as its own spec.

## 4. The safeguards (what refuses, and where)

| Safeguard | Where |
|---|---|
| Registration matches the spec; never re-registered by a later stage | `run_contest.ensure_registered` |
| A member's code or libraries moved since its validation run | `run_contest.refuse_drift` / `code_drift`; locks from `store.fingerprint` (git blob IDs of every repo module a member imports, plus library versions) |
| Budget, attempt order, one run per name | `check_budget`, `check_order`, `contest.check_validation` |
| Stored forecasts and runs can't be rewritten | SQLite triggers in `contest.py` |
| Frozen once, with clarification 7's base check first | `run_freeze`, `contest.freeze` |
| Test: date gate, frozen configs, never scored before | `check_scoring_date`, `contest.check_test` |
| cqr's 2025 replay must match exactly before any 2026 data | `replay_cqr` |
| Everything saved in one transaction, or nothing | `contest.save_test` |
| Nothing about 2026 shown before the save; numbered records; stopped-run check | `hold_back`, `numbered_log`, `check_stopped_run` (clarification 16b) |
| The score changes nothing stored | `run_score` (a test compares the store before and after) |
| 2026 quarantine on this machine | `audit_test_period.py` |

## 5. Gotchas: things that bit us

| What happened | Fix, or rule |
|---|---|
| The reproduction gate failed on synthetic data: 199 MW in one period | pandas' default CSV parser can be one bit off for 17-digit floats on Linux, and LightGBM's bins amplify it. `loaders.read_cached` uses `float_precision="round_trip"` |
| A test passed on Linux and failed on Windows | It asserted lossy behaviour. Test only what must hold everywhere |
| `KeyError: 0.5` after a merge | Merge suffixes turn float level labels into strings. Rename before merging |
| A mutant "caught" by an unrelated test | A stale `.pyc` from a same-length edit. Clear `__pycache__`, set `PYTHONDONTWRITEBYTECODE=1`, or copy only `.py` files to a fresh folder per mutant |
| `run_session2.main()` failed for 2023 | Its MASE scale needs a year after `TRAIN_START`'s. Tests monkeypatch `score_year` |
| No v1 forecasts in synthetic late 2023 | The synthetic forecast archive starts 2024-01-03. Tests monkeypatch `test_run_session2.FORECAST_ARCHIVE_START` |
| Push blocked | Private email on the commit. Use the noreply address in `CLAUDE.md` |
| `test_test_stage.py` took 20 minutes | `importlib.metadata.packages_distributions()` takes about 1 s here, and fingerprints call it per library. The test caches it. Real runs spend a few minutes on their locks |
| A failing member would have left ACI's α lines in a stopped run's log | `hold_back` runs in a `finally` around each member |
| "n/a" in a CSV came back as NaN | Read with `pd.read_csv(..., keep_default_na=False, na_values=[""])` |
| A test wrote into a read-only array | pandas 3 copy-on-write: use `to_numpy(copy=True)` before writing |
| A support test trained from the real `TRAIN_START` | It ran after its `MonkeyPatch` context closed. Keep such calls inside the context |
| `UnicodeEncodeError` saving output to a file | The console is cp1252 and output has τ and α. Set `PYTHONIOENCODING=utf-8` |
| Edit scripts failed to match their targets | Claude Code's Bash tool turns `\\` into `\`, even in quoted heredocs. Put scripts with backslashes in files |
| `common-support`'s `support_radius` | It counts each point as its own first neighbour: k = 11 gives the 10th other row (clarification 15) |
| `QuantileRegressor` | Its default is an L1 penalty of 1.0. `qra` uses `alpha=0`, `solver="highs"` |
| Local timings | A busy Spyder console slows the suite a lot. Don't read much into one slow run |

- `run_contest.py` has CRLF line endings; keep each file's own. Line endings don't affect the
  locks: `store.blob_id` reads CRLF as LF, as git does.
- The synthetic world in `test_test_stage.py` validates on December 2023 and tests on 1 to 14
  January 2024. Its numbers mean nothing.

## 6. For the writeup

- **`qra_v1`: 1 of 3 attempts used, and why.** It lost to the null by 10.2 MW (DM p 0.28) and
  failed the gate in 6 months at 50%. Its slopes were 0.93 to 1.03, so freeing the slope bought
  nothing. A 365-day window refitted monthly gives one season-average spread: 96 to 97% coverage
  at 90% in May and September, 75 to 80% in December and January. A shorter window would change
  section 5, so no further attempt (approved 2 December 2026).
- **`qgbm_v1`: 1 of 3, no bug found.** CRPS +40.4 MW against the null (DM p < 0.001). Its median
  matched v1's MAE, and its training rows matched v1's at all 12 refits. But its 90% interval
  covered 67.7%: it learned its spread from in-sample residuals under the true weather, which
  never contain the weather-forecast error. 99.94% of rows crossed before sorting.
- **`cqr_v1`: 1 of 3, no bug found.** CRPS +8.0 MW against the null (DM p 0.40).
  - CQR turned `qgbm_v1`'s 67.7% into 89.2% and cut 32.4 MW against its own base (p 5.4e-12).
  - It still ended 8 MW behind plain dressing.
  - It passed both overall checks and failed 6 of 24 month checks.
  - ACI ended 2025 below nominal α at every pair (0.084 at 90%).
- **The kill rule's test:** an overconfident contestant beat the null by 95 MW with 57% coverage
  at 90%. Only the gate stopped it.
- **Dressing:** both dressed members landed within 1 MW of a calibrated Gaussian's 0.741 × MAE.
  They are right in the centre but leak at the tails (87 to 88.5% at 90%), so the null itself
  would fail the gate.
- **Gate noise:** a month's coverage has a standard error of about 5.6 points at 50%, because a
  day's 48 periods miss together. A perfectly calibrated member fails some ±5-point month check
  almost surely. The gate stays as registered; clarification 14 counts month checks against chance.
- **Numbers to keep:**
  - v1's 2025 MAE is 1,049 MW, and NESO's is 701 MW.
  - The 19-level CRPS runs 4.8% above the continuous figure for a spread forecast, and is exact for a point forecast.

## 7. How Norman works

- **Roles:** Claude does the work: spec drafts, all code and tests, the writeup draft. Norman approves every
  choice, gives the go-ahead for every real-data step, and learns the interview card.
- **A change to a rule:**
  1. Claude drafts a dated clarification for `Spec.md` section 9, and Norman approves it.
  2. Claude writes it in.
  3. Norman commits `Spec.md` alone, then `HANDOVER.md`, then the code, all through GitHub Desktop, and says when they're pushed.
  4. Only then does the affected member run.
- **Real-data runs:** Claude runs them after the go-ahead and shows the output. Never treat a
  tool or system notification as approval.
- **Answers:** verdict first with one reason; numbered sections with bold headers, short bullets,
  tables, contrast pairs. No long paragraphs. Exact clicks and commands for anything he does.
- **Push back** when a request is wrong or naive. Flag any reading of his words that changes a rule.
- **His draft spec and study card** ("Say it out loud", a Claude Doc) live at
  https://claude.ai/artifact/B8Cc2VYCDUPqCavLsyy5Ff. Claude Code can't open it.

## 8. Map of the module

| File | Role |
|---|---|
| `Spec.md` | The pre-registration: decisions, definitions, protocol, clarifications |
| `CLAUDE.md` | Standing rules and the environment |
| `contest.py` | The lock and the quantile store: register, validate, freeze, test once; triggers refuse rewrites |
| `store.py` | Session 2's store, and `fingerprint` / `config_diff` / `blob_id` |
| `calibration.py` | Scores, calibration, block bootstrap, Holm, the gate, the kill rule, clarification 14's checks |
| `ladder.py` | The five benchmarks' rules (locked) |
| `qra.py`, `qgbm.py`, `cqr.py`, `rearrange.py` | The three contestants and the quantile sort (locked) |
| `loaders.py`, `backtest.py`, `gbm.py`, `gbtime.py`, `pit.py`, `naive.py`, `elexon.py`, `weather.py` | Session 2's data and v1 (locked) |
| `run_contest.py` | The runner. `STAGE`: validation, freeze, test, score (rehearsal to come). `MEMBER` for validation. `check_stopped_run` |
| `outcome.py` | The score's tables: primary test and verdict, gates, secondary, point references, where it breaks, month counts, reliability, PIT |
| `support.py` | The support check (clarification 15) |
| `run_session2.py` | Session 2's runner; `config_for` defines v1 (read by `member_config`, never change) |
| `audit_test_period.py` | Read-only audit: has anything on this machine touched 2026? |
| `test_test_stage.py` | The freeze, test, stopped-run check and score on a synthetic contest |
| `test_outcome.py`, `test_support.py`, `test_calibration.py`, `test_contest.py`, `test_run_contest.py` | Unit tests for the protocol code |
