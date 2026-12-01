"""Has anything been graded on 2026? A read-only audit of this repo and your local histories.

Put this file in the repo's archive folder (git ignores that folder) and run it.
In Spyder: open it and press F5. It changes nothing: the store is opened read-only,
and every other file is only read.

Verdict:
  GRADED  2026 was forecast and scored on this machine, so 2026 can't be the test period
  CHECK   2026 demand or NESO data was fetched, or a run on 2026 was set up: find out what used it
  CLEAN   nothing on this machine forecast or scored 2026
History lines that merely mention 2026 are printed for you to read. They don't set the verdict,
because only you can tell a clock-change test from a look at errors.
"""
import os
import re
import sqlite3
from contextlib import closing
from pathlib import Path

AUDIT_YEAR = 2026
SELF_NAME = "audit_test_period.py"
# The 2025 run's last half-hours interpolate weather into 1 January, so these two are expected.
EXPECTED = {f"data/weather/reanalysis_{AUDIT_YEAR}-01.csv", f"data/weather/forecast_{AUDIT_YEAR}-01.csv"}
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".venv", "venv", "node_modules"}
TEXT_SUFFIXES = {".py", ".ipynb", ".md", ".txt", ".sql"}
# run_session2.py's switch. \b keeps TEST_YEAR and DEV_YEAR from matching: planning a test year isn't a run.
RUN_ON_YEAR = re.compile(rf"\bYEAR\s*=\s*{AUDIT_YEAR}\b")
MAX_SHOWN = 25


def find_repo(start):
    """The nearest folder at or above start holding store.py and run_session2.py."""
    for folder in (start, *start.parents):
        if (folder / "store.py").exists() and (folder / "run_session2.py").exists():
            return folder
    raise FileNotFoundError(f"no repo (store.py and run_session2.py) at or above {start}")


def files_under(root):
    for folder, dirs, names in os.walk(root):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for name in names:
            if name != SELF_NAME:
                yield Path(folder) / name


def read_only(db):
    return sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True)


def text_lines(path):
    try:
        return path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []


def audit_store(repo, graded, check):
    db = repo / "data" / "session2.db"
    print(f"\n1. The store: {db}")
    if not db.exists():
        print("   [??] not found")
        check.append(f"no store at {db}: if your forecasts live in another database, audit that one")
        return
    start = f"{AUDIT_YEAR}-01-01"
    try:
        runs, fc, ot, latest = _query_store(db, start)
    except sqlite3.Error as err:
        print(f"   [??] couldn't read it ({err})")
        check.append(f"the store couldn't be read ({err}): close anything using it and run this again")
        return
    n_ot, first_ot, last_ot = ot
    last_fc, last_out = latest
    _print_store(runs, fc, n_ot, first_ot, last_ot, last_fc, last_out, graded, check)


def _query_store(db, start):
    with closing(read_only(db)) as con:
        runs = con.execute("SELECT model, year, created_utc FROM runs ORDER BY year, model").fetchall()
        fc = con.execute("SELECT model, COUNT(*), MIN(settlement_date), MAX(settlement_date) FROM forecasts "
                         "WHERE settlement_date >= ? GROUP BY model ORDER BY model", (start,)).fetchall()
        ot = con.execute("SELECT COUNT(*), MIN(settlement_date), MAX(settlement_date) "
                         "FROM outturn WHERE settlement_date >= ?", (start,)).fetchone()
        latest = con.execute("SELECT (SELECT MAX(settlement_date) FROM forecasts), "
                             "(SELECT MAX(settlement_date) FROM outturn)").fetchone()
    return runs, fc, ot, latest


def _print_store(runs, fc, n_ot, first_ot, last_ot, last_fc, last_out, graded, check):
    if not runs:
        print("   [ok] no runs registered")
    for model, year, created in runs:
        late = year >= AUDIT_YEAR
        print(f"   {'[!!]' if late else '[ok]'} run: {model} on {year}, registered {created}")
        if late:
            graded.append(f"the store holds a run of {model} on {year}, and run_session2 prints its scores straight after")
    for model, n, first, last in fc:
        print(f"   [!!] {n:,} forecasts from {model} for {first} to {last}")
        if n_ot:
            graded.append(f"{model} has {AUDIT_YEAR} forecasts stored next to {AUDIT_YEAR} outturns")
        else:
            check.append(f"{model} has {AUDIT_YEAR} forecasts but no outturn to score them: what wrote them?")
    if n_ot:
        print(f"   [!!] {n_ot:,} outturn rows for {first_ot} to {last_ot}")
        check.append(f"the store holds {AUDIT_YEAR} outturns: something loaded them")
    print(f"   latest date stored: forecasts {last_fc}, outturn {last_out}")


def audit_files(repo, graded, check):
    print(f"\n2. Files with {AUDIT_YEAR} in the name, under {repo}")
    hits = sorted(p.relative_to(repo).as_posix() for p in files_under(repo) if str(AUDIT_YEAR) in p.name)
    if not hits:
        print("   [ok] none")
    for h in hits:
        if h in EXPECTED:
            print(f"   [ok] {h} (expected: the 2025 run's last half-hours reach 1 January)")
        elif h.startswith(("data/results/", "results/", "data/log_")):
            print(f"   [!!] {h}")
            graded.append(f"{h} was written by a run on {AUDIT_YEAR}")
        elif h.startswith(("data/indo/", "data/ndf/")):
            print(f"   [!!] {h}")
            check.append(f"{h}: {AUDIT_YEAR} demand or NESO forecasts were downloaded; find what used them")
        else:
            print(f"   [??] {h}")
            check.append(f"{h}: open it and see what it is")


def audit_settings(repo, check):
    print(f"\n3. Where a run on {AUDIT_YEAR} would be switched on")
    for line in text_lines(repo / "run_session2.py"):
        if re.match(r"\s*(YEAR|DEV_YEAR, TEST_YEAR)\s*=", line):
            print(f"   run_session2.py now says: {line.strip()}")
    found = False
    for f in files_under(repo):
        if f.suffix not in TEXT_SUFFIXES:
            continue
        for i, line in enumerate(text_lines(f), 1):
            if RUN_ON_YEAR.search(line):
                where = f"{f.relative_to(repo).as_posix()}:{i}"
                print(f"   [!!] {where}: {line.strip()[:120]}")
                check.append(f"{where} sets YEAR = {AUDIT_YEAR}")
                found = True
    if not found:
        print(f"   [ok] no file in the repo sets YEAR = {AUDIT_YEAR}")


def _report(label, path, hits, check, searched=f"mentions {AUDIT_YEAR}"):
    """Print up to MAX_SHOWN (where, text) hits; flag any that switch a run on. Returns the hit count."""
    print(f"   {label}: {path}")
    if not hits:
        print(f"      [ok] nothing {searched}")
    for where, text in hits[:MAX_SHOWN]:
        print(f"      {where}: {text.strip()[:140]}")
        if RUN_ON_YEAR.search(text):
            check.append(f"{label} {where} sets YEAR = {AUDIT_YEAR}")
    if len(hits) > MAX_SHOWN:
        print(f"      ... and {len(hits) - MAX_SHOWN} more")
    return len(hits)


def audit_histories(home, check):
    print("\n4. Your local histories, outside the repo")
    n = 0
    spyder = home / ".spyder-py3" / "history.py"
    if spyder.exists():
        hits = [(f"line {i}", t) for i, t in enumerate(text_lines(spyder), 1) if str(AUDIT_YEAR) in t]
        n += _report("Spyder console", spyder, hits, check)
    else:
        print(f"   Spyder console: no history at {spyder}")
    ipython = home / ".ipython" / "profile_default" / "history.sqlite"
    if ipython.exists():
        try:
            with closing(read_only(ipython)) as con:
                rows = con.execute("SELECT session, line, source_raw FROM history WHERE source_raw LIKE ?",
                                   (f"%{AUDIT_YEAR}%",)).fetchall()
            n += _report("IPython and Jupyter", ipython, [(f"session {s} line {i}", t) for s, i, t in rows], check)
        except sqlite3.Error as err:
            print(f"   [??] IPython and Jupyter: couldn't read {ipython} ({err})")
    else:
        print(f"   IPython and Jupyter: no history at {ipython}")
    claude = home / ".claude" / "projects"
    if claude.exists():
        # Session logs are full of timestamps, so only the switch itself is searched here.
        hits = []
        for f in sorted(claude.rglob("*.jsonl")):
            for i, line in enumerate(text_lines(f), 1):
                m = RUN_ON_YEAR.search(line)
                if m:
                    hits.append((f"{f.parent.name}/{f.name} line {i}", line[max(0, m.start() - 70):m.end() + 70]))
        _report("Claude Code sessions", claude, hits, check, searched=f"sets YEAR = {AUDIT_YEAR}")
    else:
        print(f"   Claude Code sessions: none at {claude}")
    return n


def _here():
    try:
        return Path(__file__).resolve().parent
    except NameError:  # pasted into a console
        return Path.cwd()


def main(start=None, home=None):
    repo = find_repo(Path(start) if start else _here())
    home = Path(home) if home else Path.home()
    graded, check = [], []
    audit_store(repo, graded, check)
    audit_files(repo, graded, check)
    audit_settings(repo, check)
    n_history = audit_histories(home, check)

    verdict = "GRADED" if graded else "CHECK" if check else "CLEAN"
    print(f"\nVERDICT: {verdict}")
    for reason in graded + check:
        print(f"  - {reason}")
    if verdict == "CLEAN":
        print(f"  Nothing on this machine forecast or scored {AUDIT_YEAR}.")
    if n_history:
        lines, verb = ("line", "mentions") if n_history == 1 else ("lines", "mention")
        print(f"  Read the {n_history} history {lines} above that {verb} {AUDIT_YEAR}: the verdict can't.")
    print("  Not covered: anything you saw off this machine (BMRS charts, Modo, LSEG, news).")
    return verdict, graded, check


if __name__ == "__main__":
    main()
