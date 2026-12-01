"""The contest lock: the protocol for probabilistic forecasts, kept in the Session 2 store.

A contest, not a single model, is what gets frozen and scored:
1. Register first: the quantile grid, the validation year and the test period, before any run.
2. Validate: each attempt runs once on the validation year under its own name, so the
   record of trials is complete.
3. Freeze: choose members from the validated models. Their validation configs, code
   fingerprint included, become the contract. No validation attempts after the freeze.
4. Test: every member, each with an identical config, in one all-or-nothing transaction,
   once. A test period overlapping one already scored for the same target is refused.
   So is any year the Session 2 lock ran on, checked at registration and at the freeze:
   after the freeze, looking can't change anything.
5. Append-only: triggers refuse any UPDATE or DELETE of a forecast, run or membership,
   so the record doesn't rest on good intentions.

Quantiles are stored one row per settlement period, as a JSON list in the grid's order.
The view quantile_long unnests them to one row per level, for SQL.
"""
import json
import math
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import store

LEVEL_DP = 4  # levels live on a 4-decimal grid, so float noise from linspace can't split a level
KEYS = ["model", "issue_time", "settlement_date", "settlement_period"]

SCHEMA = """
CREATE TABLE IF NOT EXISTS contests (
    contest         TEXT    PRIMARY KEY,
    target          TEXT    NOT NULL,   -- what is forecast, e.g. 'indo_mw'
    levels          TEXT    NOT NULL,   -- JSON list: the quantile grid every member forecasts
    validation_year INTEGER NOT NULL,
    test_start      TEXT    NOT NULL,   -- first settlement date of the test period
    test_end        TEXT    NOT NULL,   -- last settlement date, inclusive
    created_utc     TEXT    NOT NULL,
    frozen_utc      TEXT,               -- filled once, by freeze()
    scored_utc      TEXT                -- filled once, by save_test()
);
CREATE TABLE IF NOT EXISTS contest_runs (
    contest     TEXT NOT NULL,
    model       TEXT NOT NULL,
    stage       TEXT NOT NULL CHECK (stage IN ('validation', 'test')),
    config      TEXT NOT NULL,
    created_utc TEXT NOT NULL,
    PRIMARY KEY (contest, model, stage)
);
CREATE TABLE IF NOT EXISTS contest_members (
    contest TEXT NOT NULL,
    model   TEXT NOT NULL,
    config  TEXT NOT NULL,              -- frozen: the model's validation config
    PRIMARY KEY (contest, model)
);
CREATE TABLE IF NOT EXISTS quantile_forecasts (
    contest           TEXT    NOT NULL,
    model             TEXT    NOT NULL,
    issue_time        TEXT    NOT NULL,  -- τ, UTC
    settlement_date   TEXT    NOT NULL,
    settlement_period INTEGER NOT NULL,
    quantiles_mw      TEXT    NOT NULL,  -- JSON list, one value per level, in the grid's order
    PRIMARY KEY (contest, model, settlement_date, settlement_period)
);

CREATE TRIGGER IF NOT EXISTS quantile_forecasts_no_update BEFORE UPDATE ON quantile_forecasts
BEGIN SELECT RAISE(ABORT, 'quantile forecasts are append-only'); END;
CREATE TRIGGER IF NOT EXISTS quantile_forecasts_no_delete BEFORE DELETE ON quantile_forecasts
BEGIN SELECT RAISE(ABORT, 'quantile forecasts are append-only'); END;
CREATE TRIGGER IF NOT EXISTS contest_runs_no_update BEFORE UPDATE ON contest_runs
BEGIN SELECT RAISE(ABORT, 'contest runs are append-only'); END;
CREATE TRIGGER IF NOT EXISTS contest_runs_no_delete BEFORE DELETE ON contest_runs
BEGIN SELECT RAISE(ABORT, 'contest runs are append-only'); END;
CREATE TRIGGER IF NOT EXISTS contest_members_no_update BEFORE UPDATE ON contest_members
BEGIN SELECT RAISE(ABORT, 'a frozen membership never changes'); END;
CREATE TRIGGER IF NOT EXISTS contest_members_no_delete BEFORE DELETE ON contest_members
BEGIN SELECT RAISE(ABORT, 'a frozen membership never changes'); END;
CREATE TRIGGER IF NOT EXISTS contests_set_once BEFORE UPDATE ON contests
WHEN NEW.contest IS NOT OLD.contest OR NEW.target IS NOT OLD.target OR NEW.levels IS NOT OLD.levels
  OR NEW.validation_year IS NOT OLD.validation_year OR NEW.test_start IS NOT OLD.test_start
  OR NEW.test_end IS NOT OLD.test_end OR NEW.created_utc IS NOT OLD.created_utc
  OR (OLD.frozen_utc IS NOT NULL AND NEW.frozen_utc IS NOT OLD.frozen_utc)
  OR (OLD.scored_utc IS NOT NULL AND NEW.scored_utc IS NOT OLD.scored_utc)
  OR (NEW.scored_utc IS NOT NULL AND NEW.frozen_utc IS NULL)
BEGIN SELECT RAISE(ABORT, 'a contest is set once: frozen_utc, then scored_utc, each filled once'); END;
CREATE TRIGGER IF NOT EXISTS contests_keep_used BEFORE DELETE ON contests
WHEN OLD.frozen_utc IS NOT NULL OR EXISTS (SELECT 1 FROM contest_runs WHERE contest = OLD.contest)
BEGIN SELECT RAISE(ABORT, 'a contest with runs stays on the record'); END;

CREATE VIEW IF NOT EXISTS quantile_long AS
SELECT q.contest, q.model, q.issue_time, q.settlement_date, q.settlement_period,
       l.value AS level, v.value AS forecast_mw
FROM quantile_forecasts AS q
JOIN contests AS c ON c.contest = q.contest
JOIN json_each(c.levels) AS l
JOIN json_each(q.quantiles_mw) AS v ON v.key = l.key;
"""


def connect(path):
    """The Session 2 store with the contest tables added. Safe on an existing store: it only adds."""
    con = store.connect(path)
    con.executescript(SCHEMA)
    return con


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _iso_date(d):
    return pd.Timestamp(d).date().isoformat()


def canonical_levels(levels):
    """The grid as floats on LEVEL_DP decimals: strictly increasing, each inside (0, 1)."""
    out = []
    for x in levels:
        x = float(x)
        r = round(x, LEVEL_DP)
        if not math.isfinite(x) or abs(x - r) > 1e-9:
            raise ValueError(f"level {x!r} isn't on a {LEVEL_DP}-decimal grid")
        if not 0 < r < 1:
            raise ValueError(f"level {r} is outside (0, 1)")
        out.append(r)
    if not out:
        raise ValueError("a grid needs at least one level")
    if any(b <= a for a, b in zip(out, out[1:])):
        raise ValueError("levels must be strictly increasing, with no repeats")
    return out


def _contest(con, name):
    cols = ["contest", "target", "levels", "validation_year", "test_start", "test_end",
            "created_utc", "frozen_utc", "scored_utc"]
    row = con.execute(f"SELECT {', '.join(cols)} FROM contests WHERE contest = ?", (name,)).fetchone()
    if row is None:
        raise ValueError(f"no contest called {name!r}: register it first")
    c = dict(zip(cols, row))
    c["levels"] = json.loads(c["levels"])
    return c


def _check_period_open(con, target, start, end, name=None, session2=True):
    """Refuse a test period that overlaps anything already looked at."""
    if session2:
        for (year,) in con.execute("SELECT DISTINCT year FROM runs ORDER BY year"):
            if f"{year}-01-01" <= end and start <= f"{year}-12-31":
                raise ValueError(f"{start} to {end} overlaps {year}, which the Session 2 lock already ran on: "
                                 f"it has been looked at.")
    row = con.execute(
        "SELECT contest, test_start, test_end FROM contests WHERE target = ? AND scored_utc IS NOT NULL "
        "AND test_start <= ? AND ? <= test_end AND contest IS NOT ?", (target, end, start, name)).fetchone()
    if row:
        raise ValueError(f"{start} to {end} overlaps {row[1]} to {row[2]}, already scored by contest {row[0]!r}: "
                         f"a test period is looked at once.")


def register(con, name, target, levels, validation_year, test_start, test_end):
    """Declare a contest before any run. Its grid, validation year and test period never change."""
    if not name or not target:
        raise ValueError("a contest needs a name and a target")
    grid = canonical_levels(levels)
    start, end = _iso_date(test_start), _iso_date(test_end)
    if end < start:
        raise ValueError(f"the test period ends ({end}) before it starts ({start})")
    if not f"{int(validation_year)}-12-31" < start:
        raise ValueError(f"the test period must start after the validation year {validation_year} ends; it starts {start}")
    if con.execute("SELECT 1 FROM contests WHERE contest = ?", (name,)).fetchone():
        raise ValueError(f"contest {name!r} already exists: a registration never changes, so pick a new name")
    _check_period_open(con, target, start, end)
    with con:
        con.execute("INSERT INTO contests VALUES (?, ?, ?, ?, ?, ?, ?, NULL, NULL)",
                    (name, target, json.dumps(grid), int(validation_year), start, end, _now()))


def _quantile_rows(name, df, grid, first, last, models):
    """Check a wide frame (KEYS plus one column per level) and return the rows to insert.

    Refuses rather than repairs: crossed or missing quantiles are the forecaster's to fix.
    """
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("no quantile forecasts to store")
    absent_keys = [k for k in KEYS if k not in df.columns]
    if absent_keys:
        raise ValueError(f"missing columns {absent_keys}")
    level_cols, unexpected = {}, []
    for col in df.columns:
        if col in KEYS:
            continue
        try:
            (level,) = canonical_levels([col])
        except (TypeError, ValueError):
            unexpected.append(col)
            continue
        if level in level_cols:
            raise ValueError(f"columns {level_cols[level]!r} and {col!r} are the same level")
        level_cols[level] = col
    if unexpected:
        raise ValueError(f"unexpected columns {unexpected}: a row holds its keys and one column per level, nothing else")
    if sorted(level_cols) != grid:
        missing, extra = sorted(set(grid) - set(level_cols)), sorted(set(level_cols) - set(grid))
        raise ValueError(f"the levels don't match the contest's grid: missing {missing}, extra {extra}")

    names = df["model"].astype(str).to_numpy()
    stray, silent = sorted(set(names) - set(models)), sorted(set(models) - set(names))
    if stray:
        raise ValueError(f"rows for {stray}, which this run doesn't cover")
    if silent:
        raise ValueError(f"no rows for {silent}: every model in the run must forecast")

    dates = pd.to_datetime(df["settlement_date"]).dt.strftime("%Y-%m-%d").to_numpy()
    outside = (dates < first) | (dates > last)
    if outside.any():
        raise ValueError(f"{int(outside.sum())} rows fall outside {first} to {last}, e.g. {dates[outside][0]}")

    sp = pd.to_numeric(df["settlement_period"], errors="coerce").to_numpy(dtype=float)
    bad_sp = np.isnan(sp) | (sp % 1 != 0) | (sp < 1) | (sp > 50)
    if bad_sp.any():
        raise ValueError(f"{int(bad_sp.sum())} rows have a settlement period that isn't a whole number from 1 to 50")

    issue = pd.to_datetime(df["issue_time"])
    if issue.dt.tz is None:
        raise ValueError("issue_time must be timezone-aware (UTC)")
    issue = issue.dt.tz_convert("UTC")
    # A GB day starts at 23:00 UTC the evening before at the earliest (in summer time). This is a blunt
    # floor that no forecast may cross; the real point-in-time rules stay in pit.py.
    floor = pd.to_datetime(pd.Series(dates)).dt.tz_localize("UTC") - pd.Timedelta(hours=1)
    late = ~(issue.to_numpy() < floor.to_numpy())
    if late.any():
        i = int(np.argmax(late))
        raise ValueError(f"{int(late.sum())} rows were issued at or after their delivery day could start, "
                         f"e.g. {names[i]} for {dates[i]} issued {issue.iloc[i]}")

    key = pd.DataFrame({"model": names, "date": dates, "sp": sp})
    dup = key.duplicated().to_numpy()
    if dup.any():
        raise ValueError(f"{int(dup.sum())} duplicate rows for the same model and settlement period")

    q = df[[level_cols[level] for level in grid]].to_numpy(dtype=float)
    if not np.isfinite(q).all():
        raise ValueError("quantiles must be finite numbers: align and filter upstream, don't store gaps")
    crossed = (np.diff(q, axis=1) < 0).any(axis=1)
    if crossed.any():
        i = int(np.argmax(crossed))
        raise ValueError(f"{int(crossed.sum())} rows have quantiles that fall as the level rises "
                         f"(first: {names[i]}, {dates[i]} SP {int(sp[i])}). Sort each row before storing "
                         f"and log the crossing rate yourself: it's a diagnostic, not something to store.")

    stamps = issue.dt.strftime("%Y-%m-%dT%H:%M:%SZ").to_numpy()
    return [(name, m, t, d, int(p), json.dumps(row))
            for m, t, d, p, row in zip(names, stamps, dates, sp, q.tolist())]


def check_validation(con, name, model, config):
    """Raise BEFORE any work if a validation run of model in this contest would break the protocol."""
    c = _contest(con, name)
    if c["frozen_utc"]:
        raise ValueError(f"contest {name!r} froze at {c['frozen_utc']}: validation attempts end at the freeze")
    if con.execute("SELECT 1 FROM contest_runs WHERE contest = ? AND model = ? AND stage = 'validation'",
                   (name, model)).fetchone():
        raise ValueError(f"{model} already ran on validation in {name!r}. Give each attempt its own name, "
                         f"so the record of trials stays complete.")
    store.config_json(config)  # fails here, not after the work, if the config can't be stored
    return c


def save_validation(con, name, model, config, quantiles):
    """Register a validation run and append its quantile forecasts in ONE transaction."""
    c = check_validation(con, name, model, config)
    year = c["validation_year"]
    rows = _quantile_rows(name, quantiles, c["levels"], f"{year}-01-01", f"{year}-12-31", {model})
    with con:
        con.execute("INSERT INTO contest_runs VALUES (?, ?, 'validation', ?, ?)",
                    (name, model, store.config_json(config), _now()))
        con.executemany("INSERT INTO quantile_forecasts VALUES (?, ?, ?, ?, ?, ?)", rows)


def freeze(con, name, members):
    """Fix the members. Each takes its validation config, which the test must then match exactly."""
    c = _contest(con, name)
    if c["frozen_utc"]:
        raise ValueError(f"contest {name!r} already froze at {c['frozen_utc']}: its members never change")
    members = list(members)
    if not members:
        raise ValueError("a contest needs at least one member")
    if len(set(members)) != len(members):
        raise ValueError(f"members listed twice: {sorted({m for m in members if members.count(m) > 1})}")
    configs = dict(con.execute("SELECT model, config FROM contest_runs WHERE contest = ? AND stage = 'validation'",
                               (name,)).fetchall())
    unvalidated = sorted(set(members) - set(configs))
    if unvalidated:
        raise ValueError(f"{unvalidated} never ran on validation in {name!r}: only validated models can be frozen in")
    _check_period_open(con, c["target"], c["test_start"], c["test_end"], name)
    with con:
        con.executemany("INSERT INTO contest_members VALUES (?, ?, ?)", [(name, m, configs[m]) for m in members])
        con.execute("UPDATE contests SET frozen_utc = ? WHERE contest = ?", (_now(), name))


def check_test(con, name, configs):
    """Raise BEFORE any work if scoring this contest's test period now would break the protocol.

    configs: {model: config} for every member, built exactly as on validation.
    """
    c = _contest(con, name)
    if not c["frozen_utc"]:
        raise ValueError(f"contest {name!r} isn't frozen: freeze its members before the test")
    if c["scored_utc"]:
        raise ValueError(f"contest {name!r} was scored at {c['scored_utc']}: the test period is looked at once")
    frozen = dict(con.execute("SELECT model, config FROM contest_members WHERE contest = ?", (name,)).fetchall())
    missing, extra = sorted(set(frozen) - set(configs)), sorted(set(configs) - set(frozen))
    if missing:
        raise ValueError(f"the test scores every member at once: no config for {missing}")
    if extra:
        raise ValueError(f"{extra} aren't members of {name!r}")
    for model in sorted(frozen):
        changed = store.config_diff(frozen[model], configs[model])
        if changed:
            raise ValueError(f"{model} differs from its frozen validation run in {', '.join(changed)}. "
                             f"The test only scores settings frozen on validation.")
    _check_period_open(con, c["target"], c["test_start"], c["test_end"], name, session2=False)
    return c, sorted(frozen)


def save_test(con, name, configs, quantiles):
    """Score the test period: every member's run and forecasts, and the scored mark, in ONE transaction."""
    c, members = check_test(con, name, configs)
    rows = _quantile_rows(name, quantiles, c["levels"], c["test_start"], c["test_end"], set(members))
    now = _now()
    with con:
        con.executemany("INSERT INTO contest_runs VALUES (?, ?, 'test', ?, ?)",
                        [(name, m, store.config_json(configs[m]), now) for m in members])
        con.executemany("INSERT INTO quantile_forecasts VALUES (?, ?, ?, ?, ?, ?)", rows)
        con.execute("UPDATE contests SET scored_utc = ? WHERE contest = ?", (now, name))


def read_quantiles(con, name, models=None, start=None, end=None):
    """One row per model and SP: the keys, the outturn ('actual', NaN where none) and one column per level."""
    c = _contest(con, name)
    sql = ("SELECT q.model, q.issue_time, q.settlement_date, q.settlement_period, o.demand_mw AS actual, "
           "q.quantiles_mw FROM quantile_forecasts AS q LEFT JOIN outturn AS o "
           "ON o.settlement_date = q.settlement_date AND o.settlement_period = q.settlement_period "
           "WHERE q.contest = ?")
    params = [name]
    if models is not None:
        models = list(models)
        if not models:
            raise ValueError("models is empty: pass None for every model")
        sql += f" AND q.model IN ({','.join('?' * len(models))})"
        params += models
    if start is not None:
        sql += " AND q.settlement_date >= ?"
        params.append(_iso_date(start))
    if end is not None:
        sql += " AND q.settlement_date <= ?"
        params.append(_iso_date(end))
    raw = pd.read_sql_query(sql + " ORDER BY q.model, q.settlement_date, q.settlement_period", con, params=params)
    grid = c["levels"]
    q = np.array([json.loads(s) for s in raw.pop("quantiles_mw")], dtype=float).reshape(len(raw), len(grid))
    out = pd.concat([raw, pd.DataFrame(q, columns=grid, index=raw.index)], axis=1)
    out["issue_time"] = pd.to_datetime(out["issue_time"], utc=True)
    out["settlement_date"] = pd.to_datetime(out["settlement_date"])
    out["actual"] = out["actual"].astype(float)
    return out


def record(con, name):
    """The contest as registered, its frozen members and every run, for the writeup."""
    c = _contest(con, name)
    c["members"] = dict(con.execute("SELECT model, config FROM contest_members WHERE contest = ? ORDER BY model",
                                    (name,)).fetchall())
    c["runs"] = pd.read_sql_query("SELECT model, stage, created_utc FROM contest_runs WHERE contest = ? "
                                  "ORDER BY created_utc, model", con, params=(name,))
    return c
