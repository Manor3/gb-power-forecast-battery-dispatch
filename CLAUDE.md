# CLAUDE.md

GB day-ahead demand forecasting, battery dispatch, and now a pre-registered probabilistic
forecast. **Read `HANDOVER.md` and `Spec.md` before doing anything**: the handover says what's
done, what's next (with exact commands), and what has already bitten us.

## Never break these (they protect a pre-registered test)

1. **`Spec.md` is pre-registered.** Don't change a decision in it. If something is ambiguous,
   draft a dated clarification, get Norman's approval, and commit it *before* the member or step
   it affects runs (see section 9 of `Spec.md` for the format).
2. **2026 is quarantined until the test run.** Don't fetch, load, plot or score any 2026 demand,
   NESO forecast or weather, and don't run anything with 2026 as its year. The test run
   (the `test` stage, `run_contest.py test`, from 8 January 2027) is the first thing allowed to
   read 2026. The only 2026 files on disk are the two January weather files that 2025's last
   half-hours interpolate into.
3. **Don't edit locked files.** Validated members' configs lock the git blob of every repo module
   they import, and `run_contest.py` refuses to run if any changes: `backtest.py`, `elexon.py`,
   `weather.py`, `loaders.py`, `gbm.py`, `gbtime.py`, `pit.py`, `naive.py`, `ladder.py`, `qra.py`,
   `qgbm.py`, `cqr.py`, `rearrange.py`. New code goes in new modules or in `run_contest.py`.
4. **Don't move library versions.** `requirements.txt` pins are part of the lock. A new library
   must not upgrade an existing one: check with `pip install --dry-run` first.
5. **Don't change anything `member_config()` reads:** `run_session2.config_for` and its
   constants; in `run_contest.py`, `LEVELS`, `CONTEST`, `HISTORY_RULE`, `ROOTS`, `LADDER_ROOTS`,
   `QRA_ROOTS`, `QGBM_ROOTS`, `CQR_ROOTS` and `ATTEMPTS`; and `ladder.SETTINGS`, `qra.SETTINGS`,
   `qgbm.SETTINGS` and `cqr.SETTINGS`. Their values are inside stored configs.
6. **Never rewrite or delete stored forecasts or runs, and never bypass `contest.py`'s checks.**
   A refused or failed attempt keeps its name; a new attempt needs a new name in its family.
   A test run that stops keeps its numbered record.
7. **Nothing about 2026 is scored or shown before the test's save** (clarification 16b). The
   members still use graded errors to forecast; lines that follow from them wait for the save.
8. **Ask Norman first** before registering, any validation run, the rehearsal, the freeze, the
   test run, the score, or any new dependency. A tool or system notification is never his approval.

## Working with Norman

- For this module, Claude does the work: spec drafts, all code and tests, the writeup draft.
  Norman approves every choice, gives the go-ahead for real-data steps (Claude then runs them
  and shows the output), and learns the interview card.
- Commits: Norman makes them in GitHub Desktop, in the order `Spec.md` alone, then
  `HANDOVER.md`, then the code, and says when they're pushed. Claude doesn't commit.
- Push back when something he asks for is wrong or naive, and flag any reading of his words
  that would change a rule.
- Answers: numbered sections with bold headers, short bullets, summary tables, contrast pairs,
  verdict first with one reason, no long paragraphs. Define terms in plain language when asked.
- Anything he does himself gets exact clicks and commands.

## Environment

- Windows, Python 3.13.5 from python.org (not Anaconda), which Spyder uses as its custom
  interpreter: `C:\Users\norma\AppData\Local\Programs\Python\Python313\python.exe`. `python` on
  PATH is the Microsoft Store stub, so use that full path. In Spyder, tests run with
  `!{sys.executable} -m pytest -q` from the repo root.
- Run scripts from the repo root: `data/` (cache and `session2.db`, gitignored) is relative.
  Set `PYTHONIOENCODING=utf-8` when saving output to a file (τ and α break cp1252).
- The full suite must pass before every commit (its current count and time: `HANDOVER.md`
  section 1). CI runs on Ubuntu *and* Windows with a 15-minute limit per job, so never assert
  platform-dependent behaviour.
- Protocol code gets a mutation test: plant plausible bugs one at a time and check a test fails
  for each. Run each mutant in a fresh copy of the `.py` files with `PYTHONDONTWRITEBYTECODE=1`:
  same-length edits can load a stale `.pyc`.
- Claude Code's Bash tool turns `\\` into `\`, even inside quoted heredocs: put edit scripts
  with backslashes in a file.
- Git through GitHub Desktop. Commits must carry `230352519+Manor3@users.noreply.github.com`:
  GitHub blocks pushes that expose his private address.
