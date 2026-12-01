# CLAUDE.md

GB day-ahead demand forecasting, battery dispatch, and now a pre-registered probabilistic
forecast. **Read `HANDOVER.md` before doing anything**: it says what's done, what's left, and
what has already bitten us.

## Never break these (they protect a pre-registered test)

1. **`Spec.md` is pre-registered.** Don't change a decision in it. If something is ambiguous,
   draft a dated clarification, get Norman's approval, and commit it *before* the member it
   affects runs (see section 9 of `Spec.md` for the format).
2. **2026 is quarantined until the freeze.** Don't fetch, load, plot or score any 2026 demand,
   NESO forecast or weather, and don't run anything with 2026 as its year.
3. **Don't edit locked files.** Validated members' configs lock the git blob of these, and
   `run_contest.py` refuses to run if any changes: `backtest.py`, `elexon.py`, `weather.py`,
   `loaders.py`, `gbm.py`, `gbtime.py`, `pit.py`, `naive.py`, `ladder.py`. New code goes in new
   modules.
4. **Don't move library versions.** `requirements.txt` pins are part of the lock. A new library
   must not upgrade an existing one: check with `pip install --dry-run` first.
5. **Don't change anything `member_config()` reads:** `run_session2.config_for` and its
   constants, and `LEVELS`, `CONTEST`, `HISTORY_RULE`, `ROOTS` and `LADDER_ROOTS` in
   `run_contest.py`, and `ladder.SETTINGS`. Their values are inside frozen configs.
6. **Never rewrite or delete stored forecasts or runs, and never bypass `contest.py`'s checks.**
   A refused or failed attempt keeps its name; a new attempt needs a new name in its family.
7. **Ask Norman first** before registering, any validation run, the freeze, the test run, or any
   new dependency.

## Working with Norman

- For this module, Claude does the work: spec drafts, all code and tests, the writeup draft.
  Norman approves every choice, runs or approves the real-data steps, and learns the
  interview card.
- Push back when something he asks for is wrong or naive.
- Answers: numbered sections with bold headers, short bullets, summary tables, contrast pairs,
  verdict first with one reason, no long paragraphs. Define terms in plain language when asked.
- Anything he does himself gets exact clicks and commands.

## Environment

- Windows, Python 3.13.5 from python.org (not Anaconda), which Spyder uses as its custom
  interpreter: `C:\Users\norma\AppData\Local\Programs\Python\Python313\python.exe`. `python` on
  PATH is the Microsoft Store stub, so use that full path. In Spyder, tests run with
  `!{sys.executable} -m pytest -q` from the repo root.
- Run scripts from the repo root: `data/` (cache and `session2.db`, gitignored) is relative.
- The full suite must pass before every commit (270 tests at handover). CI runs on Ubuntu *and*
  Windows, so never assert platform-dependent behaviour.
- Protocol code gets a mutation test: plant plausible bugs one at a time and check a test
  fails for each. Clear `__pycache__` between mutants: same-length edits can load a stale `.pyc`.
- Git through GitHub Desktop. Commits must carry `230352519+Manor3@users.noreply.github.com`:
  GitHub blocks pushes that expose his private address.
