# Handover: the probabilistic day-ahead demand module

Written 4 December 2026 for a fresh session; updated 9 December 2026 after rehearsal 1. With
`CLAUDE.md` (the standing rules) and `Spec.md` (the pre-registration), this file is all you need.
Read all three before doing anything.

## 1. Where things stand

- **The contest `demand_q1`** is registered in `data/session2.db` (gitignored). It has 19
  levels (0.05 to 0.95), validates on 2025, and tests on 2026-01-01 to 2026-12-31, scored once,
  from 8 January 2027.
- **Validation is done:** nine members, one attempt each. **Frozen** on 9 December 2026 at
  18:40:10 UTC: all nine (section 3, step 2).
- **All code for the freeze, the test and the score is built** and tested on synthetic data
  (step 7, 3 and 4 December 2026). Since `cqr_v1`, the only stages run on real data are rehearsal 1
  and the freeze. Read-only queries on 2025 data, each disclosed: the v1 precision check, the
  crossing check on `cqr_v1`'s and `qgbm_v1`'s logs, and clarification 9's table. After the freeze,
  read-only: its timestamp, members and configs from the store, and its CSV, hashed and checked
  against its printed table.
- **Last commits:** the rehearsal, `1ac9ec3` and `273c41e` (built), then `553b66d` and `9dc791a`
  (step 7's assertion restored; before or after the freeze), and `933ce64` (rehearsal 1 passed).
  Step 7: `0e2c9b6` (clarifications 14 to 16), `d7d8673`, `14eb5c7`. Earlier: the fingerprint fix
  and pins `7018eb5`; clarifications 7 to 9 `5f8ab33`, 10 `32e777b`, 11 and 12 `7c9c798`, 13
  `a9ee8cb`; `qra_v1` `cffa416`, `qgbm_v1` `b3527eb`, `cqr_v1` `08224e3`.
- **Tests:** 407 pass. The full suite takes 16 minutes locally with nothing else running (15:58,
  9 December 2026). CI on `9dc791a`: Ubuntu 6 min 4 s, Windows 11 min 8 s, limit 15 a job; keep the
  slower under about 13. `test_rehearsal.py`'s 32 take about 80 s locally, on one synthetic world.
  Mutation tests: step 7's code 67 of 67 planted bugs caught; the rehearsal's 38 of 38. This is the
  count `CLAUDE.md` points to: update it here.
- **Rehearsal 1 passed** (9 December 2026, on pushed `9dc791a`, CI green on both jobs; section 3,
  step 1). Every check the test makes before its replay passes, and `cqr_v1`'s replay gives back all
  17,520 stored rows exactly. `compare 1` straight after: nothing has changed.
  - An earlier go-ahead (9 December) didn't run: commit `273c41e` had changed an existing assertion.
    `9dc791a` restored it word for word.
- **The freeze is done** (9 December 2026, with Norman's go-ahead; section 3, step 2). Frozen at
  `2026-12-09T18:40:10+00:00`: all nine members, each with its validation config. Its table,
  `data/results/demand_q1_freeze.csv`, has SHA-256
  `8fffc8f4baf411f137f96558cb6a083d2a86573cf1ccd4a2968dfac9400fb231`. `compare 1` before and
  after: nothing has changed. This file's commit gives the freeze a public timestamp, as `Spec.md`'s
  did for the pre-registration; the CSV itself sits in gitignored `data/`. Next: the audit and the
  test, from 8 January 2027 (steps 3 and 4), each only with Norman's go-ahead.
- **Changing or removing an existing test, assertion or skip mark, or changing a helper or fixture
  they use, needs Norman's approval before the commit.** The report quotes the old and new text and
  says why. Adding tests is always fine. An optional argument whose default keeps the old behaviour
  counts as no change, if the report says so.
- **v1_point and Session 2's v1 match bit for bit:** all 17,520 periods of 2025, same issue times,
  largest difference exactly 0.0 MW (read-only query, 4 December 2026). Both are stored at full
  precision: the contest as JSON (`json.dumps` writes each float's shortest exact form), Session 2
  as SQLite REAL (8-byte doubles). So v1's LightGBM refits reproduce exactly on this machine.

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

Every step that touches real data needs Norman's go-ahead first (`CLAUDE.md`, rule 8). Run
everything from the repo root.

**Running a stage.** Each step below is a stage of `run_contest.py`, or its compare. Name it on the
command line: the argument overrides the `STAGE` line, so the file (and its blob in the
rehearsal's record) stays as it is.
- **In PowerShell, from the repo root** (the compare, for example):

```powershell
$env:PYTHONIOENCODING = "utf-8"
& "C:\Users\norma\AppData\Local\Programs\Python\Python313\python.exe" run_contest.py compare 1
```

- **In Spyder:** in the console, at the repo root, `runfile('run_contest.py', args='compare 1')`.
- **Leave the `STAGE` line at `"validation"`.** Editing it and pressing F5 still runs the stage, but
  it changes `run_contest.py`'s blob: `compare 1` would then report a change, and the rehearsal
  would have to run again.
- **From now until the test, run nothing that could fetch or refresh the cache,** such as
  `run_session2.py` or other scripts from earlier sessions: run today, they could pull 2026 data.
  Until the test, the only real-data commands left are compare, the audit, and a rehearsal if code
  changes, each with Norman's go-ahead (the freeze is done).

### Step 1. The rehearsal (rehearsal 1 passed, 9 December 2026)

**What it is:** `run_rehearsal`, stage `rehearsal`. The test's checks in its order, then the very
`replay_cqr` call `_test_run` makes, on real data. No date gate, nothing after the replay. Before
or after the freeze; before it, every fix is still open: a `run_contest.py` fix, `cqr_v1b`, or a
clarification. Norman decided against a separate switch after the freeze: then the test's own
first steps are the rehearsal, and a stop there shows nothing (16b). A test shows it still runs
unchanged after a freeze, so it can be repeated if code changes.

**Rehearsal 1's result (9 December 2026, on pushed `9dc791a`):**

| What | Result |
|---|---|
| Outcome | **pass**: registration, code, libraries and all 9 validated configs match; clarification 9 picks all nine, and `cqr_v1` is built on `qgbm_v1` |
| The replay | all 17,520 stored rows given back exactly; the warm-up pool was 2,928 rows (1 November to 31 December 2024) |
| Its log | byte for byte `cqr_v1`'s validation log (21 lines; the warm-up's 100.00% crossed rows included) |
| Loads (record) | INDO 2021-12-01 to 2025-12-31; reanalysis weather 2021-12-01 to 2024-12-31; forecast weather 2024-11-01 to 2024-12-31; no NDF load |
| 2026 | nothing read: the weather loads end in 2024, so they open months up to January 2025 only; the two 2026-01 weather files are listed by size and time |
| `data/` | unchanged but for its own `log_contest_rehearsal_1.csv`, `.txt` and `.json` |
| Stopped-run preview | 0 lines it couldn't vouch for |
| Time | 2 min 28 s on the clock (the record's own start to finish: 2 min 25 s) |
| `compare 1`, straight after | "nothing has changed" (3 s) |

Clarification 9's table (2025), from the same `attempt_table` and `choose` on a read-only
connection after the run (the rehearsal prints only the pick): row for row the table the freeze
then printed (step 2).

**Rehearse again** (with Norman's go-ahead) if any repo `.py` file, library, Python or cache file
changes before the test: `compare 1` shows it. Committing `HANDOVER.md` or `CLAUDE.md` changes
nothing the record holds.

**What it runs, in order:**
1. `ensure_registered(con, register=False)`, then `refuse_drift(con)`.
2. Every validated member's stored config against `member_config(name)`: `store.config_diff == []`
   (what `check_test` does with frozen configs).
3. Clarification 9's pick (`attempt_table`, `choose`; 2025 only), and `cqr_v1`'s base is the pick.
4. `replay_cqr(con, name, log)`. `_test_run` and `replay_cqr` are unchanged.

**Its guards, all inside try/finally and put back however it ends:**
- The store opened read-only (`connect_read_only`, SQLite `mode=ro`).
- Cache only: `elexon.fetch_indo`, `fetch_ndf_vintages` and `weather.fetch_sites` refuse where
  `loaders` looks them up, and `requests.Session.request` refuses under any other binding. The
  refusal is `CacheOnly`, a `RuntimeError`: `load_ndf` would swallow a `ValueError` or requests error.

**Its record, numbered and never overwritten:** `data/log_contest_rehearsal_N.csv` (log), `.txt`
(console) and `.json`, apart from the test runs' numbering. The `.json` holds:
- the git blob ID of every repo `.py` file, installed versions of every pinned library, and Python
- a SHA-256 of every cached input file (`indo/`, `ndf/`, `weather/`); a month of the test period
  (the two 2026-01 weather files) is listed by size and time only, never opened
- every load's date range
- `data/` listed before and after: anything but its own `.csv` and `.txt` fails it
- clarification 9's pick, the outcome, and on a mismatch the diagnostics below
- `check_stopped_run`'s preview on the replay's lines: report only

**How to run it (after Norman's go-ahead):** no other heavy work on the machine. Check that
`data/weather/reanalysis_2026-01.csv` and `forecast_2026-01.csv` exist (listing only). Then:

```powershell
$env:PYTHONIOENCODING = "utf-8"
& "C:\Users\norma\AppData\Local\Programs\Python\Python313\python.exe" run_contest.py rehearsal
```

It takes about 2.5 minutes (rehearsal 1); most of it is the replay backtesting `qgbm_v1` on
November and December 2024. Each run takes the next number; a stopped one keeps its record too.

**If it fails, three routes:**
- A bug in unlocked code (`run_contest.py`): fix it with a test, then rehearse again.
- A bug in locked code (`cqr.py`, `qgbm.py`, the other locked modules): `cqr_v1b` under
  clarification 12 (budget 2 of 3 left), only for a named bug shown by a failing test. Draft it with Norman.
- **A mismatch with no bug to fix:** for example, the warm-up's LightGBM refits not reproducing bit
  for bit, a cache file changed since validation, or an environment difference. Neither route above
  applies: there's nothing in `run_contest.py` to fix, `cqr_v1b` needs a named bug, and clarification
  7 bars a new `qgbm` attempt or a changed warm-up. **Stop, don't freeze**, and bring Norman the
  diagnostics and a drafted clarification.
- **Since the freeze (9 December 2026),** the second route is closed: `contest.check_validation`
  refuses every validation attempt once a contest is frozen. A rehearsal that fails from now on:
  stop, and bring Norman the diagnostics.

**The diagnostics on any mismatch** (printed, and in the `.json`):
- the first differing date
- how many values, rows and days differ
- the largest absolute difference
- which (u, 1−u) pairs differ
- whether every difference falls in 1 January to 26 February 2025, the days whose pool still holds warm-up rows
- every cached input file modified since `cqr_v1` ran

**Locks, honestly:** `refuse_drift` covers each member's locked modules and pinned libraries.
It does not cover `run_contest.py`, `contest.py`, `store.py` or the data cache, which aren't locked.
That is what `compare_rehearsal` is for (step 3).

**The stopped-run preview:** if it prompts a change to `check_stopped_run`, vouch for lines by date or
phase (the 2025 replay), never by line type: the same α line in a stopped test run could be about 2026.

### Step 2. The freeze (done: 9 December 2026, 18:40:10 UTC)

- **What it did (`run_freeze`):**
  1. Checks the registration and drift (`ensure_registered`, `refuse_drift`).
  2. Refuses if already frozen, or if a family has no attempt.
  3. Builds clarification 9's table and picks (`attempt_table`, `choose`): 2025 CRPS, gate, worst miss.
  4. Checks clarification 7 (`cqr_v1` is built on the chosen `qgbm` attempt). A failure refuses
     here, before anything is printed or frozen.
  5. Prints the table.
  6. Freezes the nine (`contest.freeze`).
  7. Writes `data/results/demand_q1_freeze.csv`, then prints the members it froze.
- **After it:** no validation attempt can run, ever. Running `freeze` again refuses.

**The freeze's result** (Norman's go-ahead, 9 December 2026; `run_contest.py freeze` from the
command line, its console output saved to `data/log_contest_freeze_1.txt`):

| What | Result |
|---|---|
| `compare 1` before | "nothing has changed" |
| Clarification 7 | passed: `cqr_v1` is built on `qgbm_v1`, the pick. The freeze prints nothing for a pass; a fail refuses before the table |
| Frozen at | `2026-12-09T18:40:10+00:00` (the store's `frozen_utc`) |
| Members | all nine: `v1_point`, `neso_point`, `clim`, `dressed_naive`, `dressed_v1`, `dressed_neso`, `qra_v1`, `qgbm_v1`, `cqr_v1`, each frozen with its validation config |
| The table | `data/results/demand_q1_freeze.csv`, 644 bytes, SHA-256 `8fffc8f4baf411f137f96558cb6a083d2a86573cf1ccd4a2968dfac9400fb231` |
| Console record | `data/log_contest_freeze_1.txt`, 1,006 bytes, SHA-256 `d921dbde104362cb0964657c193e81c233a3914f582e73de5a5b9728a5b891c9` |
| Time | 61 s |
| `compare 1` after | "nothing has changed" |

Clarification 9's table, as the freeze printed it (2025; the CSV holds full precision). It matches
the table read after rehearsal 1 row for row, in order; each family had one attempt, so each
attempt was frozen:

| Member | CRPS (MW) | Gate | Frozen |
|---|---|---|---|
| `v1_point` | 1,049.3 | n/a (a point forecast) | yes |
| `neso_point` | 701.0 | n/a (a point forecast) | yes |
| `clim` | 1,819.5 | fails, worst miss 28.4 points | yes |
| `dressed_naive` | 1,663.9 | fails, worst miss 16.7 points | yes |
| `dressed_v1` | 778.4 | fails, worst miss 14.7 points | yes |
| `dressed_neso` | 518.6 | fails, worst miss 4.2 points | yes |
| `qra_v1` | 788.6 | fails, worst miss 15.2 points | yes |
| `qgbm_v1` | 818.8 | fails, worst miss 25.2 points | yes |
| `cqr_v1` | 786.4 | fails, worst miss 5.1 points | yes |

Both files sit in gitignored `data/`. The commit of this file, holding their SHA-256s, gives the
freeze its public timestamp, as `Spec.md`'s commit did for the pre-registration.

### Step 3. The audit (from 8 January 2027, just before the test)

**First, the compare (read-only; Norman runs it):** every difference in code, libraries, Python and
the cache since rehearsal 1 (or a later passing rehearsal: use its number). Any change to code the
replay runs means rehearsing again.

```powershell
$env:PYTHONIOENCODING = "utf-8"
& "C:\Users\norma\AppData\Local\Programs\Python\Python313\python.exe" run_contest.py compare 1
```

**Then the audit:**

```powershell
New-Item -ItemType Directory -Force "$HOME\gb-audits" | Out-Null
$env:PYTHONIOENCODING = "utf-8"
& "C:\Users\norma\AppData\Local\Programs\Python\Python313\python.exe" audit_test_period.py > "$HOME\gb-audits\audit_2027-01-08.log"
Get-FileHash "$HOME\gb-audits\audit_2027-01-08.log" -Algorithm SHA256
```

- **Where:** `audit_test_period.py` is at the repo root. Its docstring still says it lives in
  `archive/`: leave that. Don't edit the script before January. It's the instrument, and `compare`
  would report the change (its record holds the blob of every `.py` file in the repo).
- **What it does:** read-only. It also reads Norman's local histories.
- **The run-switch pattern:** the word `YEAR` with no prefix (not `TEST_YEAR` or `DEV_YEAR`), an
  equals sign, then the test year. Where it must be written, write it as "YEAR = <test year>". The
  name of the variable holding it is harmless, and so is the script's source, which never spells
  the pattern out with the year. In Spyder, nobody types it with the year.
- **Its output lives outside the repo, in `$HOME\gb-audits`.** Inside the repo the audit checks every
  file's name for 2026, reads the text of `.py`, `.ipynb`, `.md`, `.txt` and `.sql` files for the
  run-switch pattern, and opens the store read-only. Outside it, it reads only Spyder's console
  history (`.spyder-py3`), IPython's history (`.ipython`) and Claude Code's session logs
  (`.claude\projects`). `gb-audits` is not among them, so the audit never reads its own output.
  This is Claude Code's reading of 9 December 2026, confirmed on 11 December 2026 from the script
  itself in Norman's review chat.
- **Earlier outputs:** none inside the repo on 11 December 2026 (a listing of names only), and git
  tracks none. The audit of 1 December 2026 (CLEAN, in `Spec.md`'s dated declaration) ran before
  these rules: Norman doesn't remember where it ran or where its output went. If it ran inside
  Claude Code, that day's session log holds its printed output (see the session-log rule below).
- **Its SHA-256 is committed before the test runs,** as the freeze's was: the hash from
  `Get-FileHash` goes into this file, in a commit pushed before step 4.
- **Who runs it:** Norman runs the audit himself, outside Claude Code, and gives Claude Code its date,
  its verdict, and each false positive's date and context in his own words, never the output's text.
- **Never run the audit inside Claude Code.** Its "[ok]" lines print the pattern's exact text, which
  would then sit in that session's log.
- **Until the audit (Norman, 10 December 2026; corrected 11 December 2026):** Claude refers to the
  pattern only as "the audit's run-switch pattern", or "YEAR = <test year>" if it must, and never
  writes its literal text in notes, files or reports. Every copy in a session log is one more line
  for the audit. Claude doesn't search for its text in any form either: a search puts the text into
  the session log, and January's audit is the check. Reading `audit_test_period.py` is fine.
- **Verdicts:**
  - CHECK is acceptable only for data fetched after the freeze timestamp.
  - The two weather files above are expected.
  - **Expect a possible quote (9 December 2026):** the audit also searches Claude Code session logs
    for its run-switch pattern. While reading the audit before the freeze, Claude's working notes in
    that day's session quoted the pattern a few times, so that log may show CHECK lines.
  - **Session-log matches (decided 10 December 2026 and clarified 11 December 2026, each before any
    audit since the freeze):** a CHECK line counts as a false positive only if the matched text is a
    quotation of the audit's run-switch pattern (in working notes, a file read, a pasted message or
    the audit's own printed output, recognisable by its wording) and no command or code ran with it. Each such line is listed in the writeup with its date and context. Any other CHECK
    line is investigated before the test. No session log is deleted or edited to change the audit's
    output.

### Step 4. The test (once, from 8 January 2027, after the audit)

**Run:** `run_contest.py test` (`run_test`). In order:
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

`run_contest.py score` (`run_score`). It prints, in order:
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
| The rehearsal: read-only store, cache only, writes only its record, guards put back | `run_rehearsal`, `connect_read_only`, `_guards`, `_patched` |
| What has changed since a rehearsal (code, libraries, cache; not locked otherwise) | `compare_rehearsal` |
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
| Local timings | A busy machine slows the suite a lot: 407 tests took 22 minutes under load and 16 with nothing else running (9 December 2026). Don't read much into one slow run |
| The audit's own output | Its "[ok]" lines print the run-switch pattern's text, so the audit must never be able to read its own output. Save it outside the repo, in `$HOME\gb-audits` (section 3, step 3), never inside it, and never run the audit inside Claude Code, whose session logs it reads |
| A file under `data/` with 2026 in its name | The audit reads a `data/log_*` or `data/results/*` name holding 2026 as GRADED (a run on 2026), and an `indo/` or `ndf/` one as CHECK. Never put the year 2026 in a record's name: the freeze's is `log_contest_freeze_1.txt` |

- **Clock changes (answered by reading code, 9 December 2026):** nothing that selects history or a
  window counts periods. 2026 has two clock changes (29 March, 25 October) and the synthetic world
  crosses neither, so this was checked by reading:
  - Windows by date: `ladder.window`, `qra.window`, `cqr.window` (D−57 or D−366 to D−2).
  - Grading by publish time: `publish_time <= τ`, and ACI's graded day is `day − 2 days`.
  - History in `points` and `_test_points` by date ranges; the year-end carry in `cqr_test` is
    checked as consecutive dates.
  - Monthly refits by calendar month (`to_period("M")`); v1's training rows by `pit.trainable`.
  - Each day's rows: `groupby("settlement_date")`, whatever their number (46, 48 or 50).
  - Matching by local clock time, `tod` from `gbtime.sp_grid`:
    - the dressing pools (`tod` ±2, wrapping mod 48)
    - `clim`'s pool
    - `qra`'s 4-hour blocks (`tod // 8`)
    - the naive and v1's lags (`naive.shift_local`, D−7 with D−14 where the clock time didn't exist)
  - Counts of periods appear only as tallies the spec defines: the pools' minimums (100 errors,
    100 scores, 10 values), ACI's err\_t (a share of the day's graded periods), and coverage shares.
  - **For later, the score's breakdowns:**
    - Daily CRPS averages over the day's 46, 48 or 50 periods, as section 3 defines.
    - Month coverage (clarification 14) sums hits and periods over the month's days, so a 50-period
      day weighs 50/48.
    - The half-hour breakdown is by `tod` (`calibration.calendar_keys`). On 25 October, `tod` 2 and 3
      hold two periods each; on 29 March they hold none.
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
- **List every rehearsal record**, pass or fail, with its outcome (`data/log_contest_rehearsal_N.*`).
  - Rehearsal 1, 9 December 2026, on `9dc791a`: pass. All 17,520 rows replayed exactly; nothing
    read from 2026; `data/` unchanged but for its record; `compare 1` after it: nothing changed.
  - Read-only queries on 2025 data, each disclosed:
    - the v1 precision check (4 December 2026): `v1_point` against Session 2's v1, largest
      difference 0.0 MW
    - the crossing check on `cqr_v1`'s and `qgbm_v1`'s logs (9 December 2026)
    - clarification 9's table (9 December 2026, after rehearsal 1)
  - Read-only, after the freeze (9 December 2026), each disclosed: its timestamp, members and
    configs from the store's contest record, and its CSV, hashed and checked against its printed table.
- **The freeze:** `2026-12-09T18:40:10+00:00`, all nine members, with `compare 1` clean before and
  after. Its table (`data/results/demand_q1_freeze.csv`, SHA-256 `8fffc8f4…b231`) and console record
  (`data/log_contest_freeze_1.txt`, SHA-256 `d921dbde…91c9`) are in gitignored `data/`; the
  `HANDOVER.md` commit holding both hashes in full (section 3, step 2) is the freeze's public timestamp.
- **The audit:** its date (Norman runs it outside Claude Code), its verdict, and each session-log
  false positive with its date and context, in Norman's words (section 3, step 3). Its output's
  SHA-256, committed before the test. Audit outputs live outside the repo, in `$HOME\gb-audits`;
  none was inside the repo on 11 December 2026.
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
| `run_contest.py` | The runner. Stages: validation, rehearsal, freeze, test, score (command-line argument or `STAGE`). `MEMBER` for validation. `check_stopped_run`, `compare_rehearsal` |
| `outcome.py` | The score's tables: primary test and verdict, gates, secondary, point references, where it breaks, month counts, reliability, PIT |
| `support.py` | The support check (clarification 15) |
| `run_session2.py` | Session 2's runner; `config_for` defines v1 (read by `member_config`, never change) |
| `audit_test_period.py` | Read-only audit: has anything on this machine touched 2026? |
| `test_test_stage.py` | The freeze, test, stopped-run check and score on a synthetic contest |
| `test_rehearsal.py` | The rehearsal and the compare, on the same synthetic contest, validated and rehearsed before or after the freeze |
| `test_outcome.py`, `test_support.py`, `test_calibration.py`, `test_contest.py`, `test_run_contest.py` | Unit tests for the protocol code |
