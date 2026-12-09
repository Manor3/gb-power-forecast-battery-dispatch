"""The probabilistic contest of Spec.md: register it, then run its members one attempt at a time.

The protocol, as this script runs it (Spec.md, section 2):
1. Register the contest once, exactly as the spec says. Later runs check nothing has drifted.
2. Reproduce v1 first: v1_point re-runs v1 on the validation year under the fingerprint. It is
   stored only if its MAE matches Session 2's stored v1 to within 1 MW.
3. Then the other members, one named attempt per run, within the trial budget.

Every run first checks that no stored member's code or libraries have changed since its
validation run: a member whose code moved would be refused at the test, months later.

How to run: set MEMBER (one name, or a list run in order), run the file. Nothing is overwritten:
a member that already ran is refused before any work, so a new attempt needs a new name in its
family (qgbm_v1b, ...).

After validation, STAGE moves on, set by hand each time:
- "freeze" (section 2, step 5): one attempt per family by clarification 9, frozen in once (run_freeze).
- "test" (step 6), once, from 8 January 2027: every frozen member on the test period, stored in one transaction
  (run_test). A run that stops has shown nothing about the test period; check_stopped_run reads its record.
- "score": section 6 on the stored test, with clarifications 14 and 15. Read-only, so it can run again (run_score).
And as often as needed, before or after the freeze: "rehearsal", the test's checks and cqr's exact replay of the
validation days on real data, read-only and from the cache only (run_rehearsal). compare_rehearsal lists what has
changed since a rehearsal's record.

A command-line argument overrides the STAGE line, so running a stage needn't edit this file:
    python run_contest.py rehearsal        python run_contest.py compare 1
"""
import contextlib
from datetime import date, datetime, timedelta, timezone
from functools import cached_property
import hashlib
import importlib.metadata
import inspect
import io
import json
from pathlib import Path
import re
import sqlite3
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import pandas as pd
import requests

import backtest
import calibration
import contest
import cqr
import elexon
import evaluate
import gbtime
import ladder
import loaders
import outcome
import pit
import qgbm
import qra
import run_session2 as s2
import score
import store
import support
import weather

CONTEST = "demand_q1"
TARGET = "indo_mw"
LEVELS = [round(0.05 * k, 4) for k in range(1, 20)]   # Spec.md decision 2: 0.05 to 0.95
VALIDATION_YEAR = 2025
TEST_START, TEST_END = date(2026, 1, 1), date(2026, 12, 31)
MEMBER = ["neso_point", "clim", "dressed_naive", "dressed_v1", "dressed_neso"]   # run now, in order

# Attempts allowed per family on validation (Spec.md decision 10): benchmarks once, contestants 3 times.
BUDGET = {"v1_point": 1, "neso_point": 1, "clim": 1, "dressed_naive": 1, "dressed_v1": 1, "dressed_neso": 1,
          "qra_v1": 3, "qgbm_v1": 3, "cqr_v1": 3}

# The modules whose code every member's config locks, with everything they import.
ROOTS = ("backtest", "elexon", "weather", "loaders")
LADDER_ROOTS = ROOTS + ("ladder",)
QRA_ROOTS = ROOTS + ("qra",)
QGBM_ROOTS = ROOTS + ("qgbm",)
CQR_ROOTS = ROOTS + ("qgbm", "cqr")   # the warm-up runs the base's code, so it is locked too
# Each contestant attempt's settings, by name: a new attempt adds an entry here, so the code its
# earlier attempts locked never changes. A key's value never changes once that attempt has run.
ATTEMPTS = {"qra_v1": qra.SETTINGS, "qgbm_v1": qgbm.SETTINGS,
            "cqr_v1": {**cqr.SETTINGS, "base": "qgbm_v1"}}   # clarification 7: the base is named in the config
REFERENCE = "gbm_v1"         # Session 2's v1, stored on the validation year
REPRODUCE_TOL_MW = 1.0
HISTORY_RULE = ("pools before the validation year: Session 2's stored gbm_v1 and neso forecasts; "
                "within it: this contest's v1_point, and NESO's last vintage at τ")   # clarification 6

# The test: never part of a member's config, which must stay exactly as it was frozen.
STAGE = "validation"     # then "freeze", "test" (once, from 8 January 2027, after the audit) and "score": see above.
                         # "rehearsal": before or after the freeze. A command-line argument overrides this line
SCORE_AFTER_DAYS = 8     # decision 1: the test period is scored from 8 January 2027, a week after it ends
TEST_ORDER = ("v1_point", "neso_point", "clim", "dressed_naive", "dressed_v1", "dressed_neso",
              "qra_v1", "qgbm_v1", "cqr_v1")   # families, each after the members it reads
TEST_HISTORY_RULE = ("windows reaching back before the test period: Session 2's stored forecasts before the "
                     "validation days, this contest's validation rows of v1_point, neso_point and cqr's base within "
                     "them; within the test period: the test run's own forecasts, graded by τ")   # clarifications 8, 16
POINT_MEMBERS = {"v1": ("v1_point", REFERENCE), "neso": ("neso_point", "neso")}   # kind: (member, Session 2's model)
# Clarification 16b: log lines that follow from the test period's graded errors wait for the save.
HELD_BACK = ("ACI α by pair", "median slope by block")   # cqr's α path, qra's fitted slopes
SAVED = "Saved the test run in one transaction"         # shown right after the save, so a record can tell


# --- the protocol around every run ---

def ensure_registered(con, register=True):
    """Register on the first run; afterwards, refuse if this script no longer matches the registration."""
    want = dict(target=TARGET, levels=contest.canonical_levels(LEVELS), validation_year=VALIDATION_YEAR,
                test_start=TEST_START.isoformat(), test_end=TEST_END.isoformat())
    if not con.execute("SELECT 1 FROM contests WHERE contest = ?", (CONTEST,)).fetchone():
        if not register:
            raise ValueError(f"{CONTEST} isn't registered: there is nothing to test")
        contest.register(con, CONTEST, TARGET, LEVELS, VALIDATION_YEAR, TEST_START, TEST_END)
        print(f"registered {CONTEST}: {len(LEVELS)} levels, validation {VALIDATION_YEAR}, "
              f"test {TEST_START} to {TEST_END}")
        return
    have = contest.record(con, CONTEST)
    changed = [k for k, v in want.items() if have[k] != v]
    if changed:
        raise ValueError(f"{CONTEST} was registered with different {', '.join(changed)}. A registration never "
                         f"changes: put this script's constants back to what Spec.md says.")


def code_drift(con):
    """(member, module or library) pairs that changed since that member's validation run."""
    drift = []
    rows = con.execute("SELECT model, config FROM contest_runs WHERE contest = ? AND stage = 'validation' "
                       "ORDER BY created_utc", (CONTEST,)).fetchall()
    for model, config in rows:
        config = json.loads(config)
        for path, blob in config.get("code", {}).items():
            file = store.REPO / path
            if not file.exists() or store.blob_id(file) != blob:
                drift.append((model, path))
        for package, version in config.get("packages", {}).items():   # keyed by import name
            try:
                now = store.package_version(package)   # the fingerprint's own lookup
            except importlib.metadata.PackageNotFoundError:
                now = None
            if now != version:
                drift.append((model, f"{package} {version} -> {now}"))
    return drift


def refuse_drift(con):
    drift = code_drift(con)
    if drift:
        shown = "; ".join(f"{m}: {what}" for m, what in drift)
        raise ValueError(f"changed since these members' validation runs: {shown}. Each would be refused at "
                         f"the test. Revert the change before going on.")


def family(member):
    matches = [f for f in BUDGET if member.startswith(f)]
    if not matches:
        raise ValueError(f"{member!r} belongs to no family in BUDGET: {', '.join(BUDGET)}")
    return max(matches, key=len)


def check_budget(con, member):
    """Refuse an attempt once its family has used its validation budget."""
    fam = family(member)
    used = [m for (m,) in con.execute("SELECT model FROM contest_runs WHERE contest = ? AND stage = 'validation'",
                                      (CONTEST,)) if family(m) == fam]
    if len(used) >= BUDGET[fam]:
        raise ValueError(f"the {fam} family has used its {BUDGET[fam]} validation attempt(s): {', '.join(used)}")


def check_order(con, member):
    """Clarification 7: cqr needs its base stored, and once cqr has run the qgbm family is closed."""
    stored = [m for (m,) in con.execute("SELECT model FROM contest_runs WHERE contest = ? AND stage = 'validation'",
                                        (CONTEST,))]
    fam = family(member)
    if fam == "qgbm_v1":
        done = [m for m in stored if family(m) == "cqr_v1"]
        if done:
            raise ValueError(f"the qgbm family closed when {done[0]} ran (clarification 7): no more qgbm attempts")
    if fam == "cqr_v1":
        base = ATTEMPTS[member]["base"] if member in ATTEMPTS else None
        qgbms = [m for m in stored if family(m) == "qgbm_v1"]
        if base not in stored:
            raise ValueError(f"{member}'s base {base} hasn't run on validation: run it first")
        if qgbms != [base]:
            raise ValueError(f"stored qgbm attempts {qgbms}: clarification 9 picks the base among several, "
                             f"which this script doesn't do yet")


def member_config(member):
    """What defines a member: its rules, its name, and the lock on its code and libraries.

    v1_point's shape was fixed by its validation run on 1 December 2026: never change it.
    """
    v1 = {k: v for k, v in s2.config_for("v1").items() if k not in ("code", "packages")}
    fam = family(member)
    if fam == "v1_point":
        return {**v1, "member": member, "contest": CONTEST, **store.fingerprint(*ROOTS)}
    if fam in ("qra_v1", "qgbm_v1"):
        if member not in ATTEMPTS:
            raise ValueError(f"{member} has no settings in ATTEMPTS: add them there before its run")
        kind, roots = {"qra_v1": ("qra", QRA_ROOTS), "qgbm_v1": ("qgbm", QGBM_ROOTS)}[fam]
        return {"member": member, "contest": CONTEST, "family": fam, kind: ATTEMPTS[member], "v1": v1,
                "issue_time": gbtime.ISSUE_TIME.isoformat(), "history": HISTORY_RULE, **store.fingerprint(*roots)}
    if fam == "cqr_v1":
        if member not in ATTEMPTS:
            raise ValueError(f"{member} has no settings in ATTEMPTS: add them there before its run")
        base = ATTEMPTS[member]["base"]
        return {"member": member, "contest": CONTEST, "family": fam, "cqr": ATTEMPTS[member],
                "qgbm": ATTEMPTS[base], "v1": v1, "issue_time": gbtime.ISSUE_TIME.isoformat(),
                "history": HISTORY_RULE, **store.fingerprint(*CQR_ROOTS)}
    config = {"member": member, "contest": CONTEST, "family": fam, "ladder": ladder.SETTINGS,
              "issue_time": gbtime.ISSUE_TIME.isoformat(), "history": HISTORY_RULE}
    if fam == "dressed_v1":
        config["v1"] = v1
    return {**config, **store.fingerprint(*LADDER_ROOTS)}


def as_quantiles(point, name):
    """A point forecast as a quantile forecast: the same value at every level, so its CRPS is its MAE."""
    keys = point[["issue_time", "settlement_date", "settlement_period"]].reset_index(drop=True)
    values = pd.DataFrame({level: point["forecast_mw"].to_numpy() for level in contest.canonical_levels(LEVELS)})
    return pd.concat([keys.assign(model=name), values], axis=1)


# --- the members ---

class Inputs:
    """One run's data, read from the cache on first use and shared by every member it runs."""

    def __init__(self, days, log):
        self.days, self.log = days, log

    @cached_property
    def outturn(self):
        print("loading data from the cache...")
        return loaders.load_indo(s2.HISTORY_START, self.days[-1], self.log, s2.DATA)

    @cached_property
    def panel(self):
        return backtest.build_panel(self.outturn, s2.HISTORY_START, self.days[-1])

    @cached_property
    def ndf(self):
        return loaders.load_ndf(self.days[0], self.days[-1], self.log, s2.DATA)


class TestPeriodInputs(Inputs):
    """The test period's data, each member's test rows as it finishes, and cqr's replay (clarifications 7 and 8)."""
    __test__ = False   # not a pytest class

    def __init__(self, days, log, replay):
        super().__init__(days, log)
        self.replay, self.own = replay, {}


def _span(days):
    return f"{pd.Timestamp(days[0]):%Y-%m-%d} to {pd.Timestamp(days[-1]):%Y-%m-%d}"


def _validation_days():
    return s2.year_days(VALIDATION_YEAR)


def _test_days():
    return list(pd.date_range(TEST_START, TEST_END).date)


def _v1_backtest(inp, name):
    """v1 re-run on inp's days under the fingerprint, as a point forecast at every level."""
    days, log = inp.days, inp.log
    wx_act = loaders.load_weather("reanalysis", s2.HISTORY_START, days[-1], log, s2.DATA)
    wx_fc = loaders.load_weather("forecast", days[0], days[-1], log, s2.DATA)
    print(f"backtesting v1 on {_span(days)}: daily issue at τ, monthly refit...")
    forecasts, _, bt_log = backtest.run_backtest(inp.outturn, wx_act, wx_fc, inp.ndf, days, s2.TRAIN_START, "v1",
                                                 diagnostic=False)
    log += bt_log
    return as_quantiles(forecasts[forecasts["model"] == "gbm_v1"], name)


def v1_point(con, inp, name):
    """v1, re-run on the validation year under the fingerprint, stored as a point forecast."""
    quantiles = _v1_backtest(inp, name)
    store.upsert_outturn(con, inp.outturn)
    return quantiles


def _stored(con, model, start, end):
    """Session 2's stored point forecasts for one model, start..end inclusive."""
    rows = pd.read_sql_query("SELECT settlement_date, settlement_period, forecast_mw FROM forecasts "
                             "WHERE model = ? AND settlement_date BETWEEN ? AND ?", con,
                             params=[model, start.date().isoformat(), end.date().isoformat()])
    return rows.assign(settlement_date=pd.to_datetime(rows["settlement_date"]))


def points(con, inp, kind, oldest=None):
    """Out-of-sample point forecasts from oldest (default: the first pool day) to the last target day
    (clarifications 6 and 8)."""
    first, last = pd.Timestamp(inp.days[0]), pd.Timestamp(inp.days[-1])
    oldest = ladder.window(first)[0] if oldest is None else pd.Timestamp(oldest)
    before = first - pd.Timedelta(days=1)
    cols = ["settlement_date", "settlement_period", "forecast_mw"]
    if kind == "naive":
        p = inp.panel.rename(columns={"naive": "forecast_mw"})[cols]
        return p[p["settlement_date"].between(oldest, last)].reset_index(drop=True)
    if isinstance(inp, TestPeriodInputs):
        return _test_points(con, inp, kind, oldest)
    if kind == "v1":
        q = contest.read_quantiles(con, CONTEST, models=["v1_point"], start=first, end=last)
        within = q[["settlement_date", "settlement_period"]].assign(forecast_mw=q[_levels()[0]].to_numpy())
        return pd.concat([_stored(con, REFERENCE, oldest, before), within], ignore_index=True)
    if kind == "neso":
        picked = pit.pick_vintage(inp.ndf, gbtime.issue_times(inp.days)).rename(columns={"demand_mw": "forecast_mw"})
        return pd.concat([_stored(con, "neso", oldest, before), picked[cols]], ignore_index=True)
    raise ValueError(f"no point forecast called {kind!r}")


def _as_points(quantiles):
    """A point member's rows as point forecasts: every level holds the same value."""
    return quantiles[["settlement_date", "settlement_period"]].assign(
        forecast_mw=quantiles[_levels()[0]].to_numpy()).reset_index(drop=True)


def _test_points(con, inp, kind, oldest):
    """Clarification 8 on the test: stored forecasts up to the day before the test period, then the run's own.
    Before the validation days they are Session 2's (clarification 16), within them this contest's."""
    if kind not in POINT_MEMBERS:
        raise ValueError(f"no point forecast called {kind!r}")
    member, session2_model = POINT_MEMBERS[kind]
    if member not in inp.own:
        raise ValueError(f"{member} must run before the members that read it")
    first, val_first = pd.Timestamp(inp.days[0]), pd.Timestamp(_validation_days()[0])
    day = pd.Timedelta(days=1)
    parts = []
    if oldest < val_first:
        parts.append(_stored(con, session2_model, oldest, val_first - day))
    validation = contest.read_quantiles(con, CONTEST, models=[member], start=max(oldest, val_first), end=first - day)
    parts += [_as_points(validation), _as_points(inp.own[member])]
    return pd.concat(parts, ignore_index=True)


def _levels():
    return contest.canonical_levels(LEVELS)


def _dressed(kind):
    def build(con, inp, name):
        return ladder.dress(name, points(con, inp, kind), inp.panel, inp.days, _levels(), inp.log)
    return build


def qra_v1(con, inp, name):
    """v1's out-of-sample forecasts back to the first month's 365-day window, then the regression."""
    settings = ATTEMPTS[name]
    oldest = qra.window(inp.days[0], settings)[0]
    return qra.forecast(name, points(con, inp, "v1", oldest), inp.panel, inp.days, _levels(), inp.log, settings)


def qgbm_v1(con, inp, name):
    """v1's loop with quantile loss: the same data v1_point uses, one model per level."""
    days, log = inp.days, inp.log
    wx_act = loaders.load_weather("reanalysis", s2.HISTORY_START, days[-1], log, s2.DATA)
    wx_fc = loaders.load_weather("forecast", days[0], days[-1], log, s2.DATA)
    print(f"backtesting {name} on {_span(days)}: daily issue at τ, monthly refit of {len(_levels())} models...")
    return qgbm.forecast(name, inp.outturn, wx_act, wx_fc, days, s2.TRAIN_START, _levels(), log)


def warm_up_days(first):
    """Clarification 7: the two whole months before the first target day (November and December 2024)."""
    first = pd.Timestamp(first)
    return pd.date_range(first - pd.DateOffset(months=2), first - pd.Timedelta(days=1))


def _cqr_base(con, inp, name):
    """cqr's base on inp's days: backtested over the warm-up (pool only, not stored), then its stored rows."""
    log, days, levels = inp.log, inp.days, _levels()
    base_name, warm = ATTEMPTS[name]["base"], warm_up_days(inp.days[0])
    wx_act = loaders.load_weather("reanalysis", s2.HISTORY_START, warm[-1].date(), log, s2.DATA)
    wx_fc = loaders.load_weather("forecast", warm[0].date(), warm[-1].date(), log, s2.DATA)
    print(f"warm-up: backtesting {base_name} on {warm[0]:%Y-%m-%d} to {warm[-1]:%Y-%m-%d} (pool only, not stored)...")
    warm_rows = qgbm.forecast(f"{base_name}_warmup", inp.outturn, wx_act, wx_fc, warm, s2.TRAIN_START, levels, log)
    stored = contest.read_quantiles(con, CONTEST, models=[base_name], start=days[0], end=days[-1])
    print(f"CQR with ACI on {len(stored):,} stored {base_name} rows, pool from {len(warm_rows):,} warm-up rows first...")
    return pd.concat([warm_rows[cqr.KEYS + levels], stored[cqr.KEYS + levels]], ignore_index=True)


def cqr_v1(con, inp, name):
    """The base backtested over the warm-up (not stored), then its stored rows, then CQR with ACI."""
    base = _cqr_base(con, inp, name)
    q, path = cqr.forecast(name, base, inp.panel, inp.days, _levels(), inp.log, ATTEMPTS[name])
    last = path.iloc[-1]
    print("  ACI α on the last day: " + ", ".join(f"{u:g} {last[u]:.4f}" for u, _ in cqr.pairs(_levels())))
    return q


def _differences(stored, rows):
    """'' when rows hold exactly the stored rows (keys, issue time and every level); otherwise how they differ."""
    keys, levels = ["settlement_date", "settlement_period"], _levels()
    names = {u: f"q{i}" for i, u in enumerate(levels)}   # merge suffixes turn float labels into strings: rename first
    frames = []
    for f in (stored, rows):
        f = f[keys + ["issue_time"] + levels].rename(columns=names)
        frames.append(f.assign(settlement_date=pd.to_datetime(f["settlement_date"]).dt.as_unit("ns"),
                               settlement_period=f["settlement_period"].astype("int64"),
                               issue_time=pd.to_datetime(f["issue_time"], utc=True).dt.as_unit("ns")))
    both = frames[0].merge(frames[1], on=keys, how="outer", suffixes=("_stored", "_new"), indicator=True)
    unmatched = int((both["_merge"] != "both").sum())
    if unmatched:
        return f"{unmatched} periods are in one and not the other"
    a = both[[f"{n}_stored" for n in names.values()]].to_numpy(dtype=float)
    b = both[[f"{n}_new" for n in names.values()]].to_numpy(dtype=float)
    bad = (a != b).any(axis=1) | (both["issue_time_stored"] != both["issue_time_new"]).to_numpy()
    if bad.any():
        i = int(np.argmax(bad))
        return (f"{int(bad.sum())} of {len(both):,} rows differ, the first on {both['settlement_date'].iloc[i]:%Y-%m-%d} "
                f"SP {int(both['settlement_period'].iloc[i])}, by up to {np.abs(a - b).max():.6g} MW")
    return ""


def replay_cqr(con, name, log):
    """Clarifications 7 and 13: before any test-period data is read, cqr's validation year runs again exactly as it
    ran, warm-up included, from nominal α on its first day. The test stops unless it gives back the stored rows."""
    val = Inputs(_validation_days(), log)
    print(f"replaying {name} on its validation days ({_span(val.days)}), before any test-period data is read...")
    base = _cqr_base(con, val, name)
    rows, _ = cqr.forecast(name, base, val.panel, val.days, _levels(), log, ATTEMPTS[name])
    differ = _differences(contest.read_quantiles(con, CONTEST, models=[name]), rows)
    if differ:
        raise ValueError(f"the replay of {name}'s validation run doesn't give back its stored rows: {differ}. "
                         f"The test stops here (clarification 7): find out why before anything else.")
    print(f"  the replay gives back all {len(rows):,} stored rows exactly")
    return SimpleNamespace(days=list(val.days), base=base, rows=rows)


def cqr_test(con, inp, name):
    """Clarification 13: ACI without a break from the validation days' first day to the test period's last, on the
    replay's base and this run's base rows. Only the test period's rows are kept."""
    replay, levels = inp.replay, _levels()
    days = replay.days + list(inp.days)
    if pd.Timestamp(inp.days[0]) - pd.Timestamp(replay.days[-1]) != pd.Timedelta(days=1):
        raise ValueError("the test period must start the day after the validation days end: ACI runs without a break")
    base = pd.concat([replay.base, inp.own[ATTEMPTS[name]["base"]][cqr.KEYS + levels]], ignore_index=True)
    print(f"CQR with ACI from {_span(days)} without a break, from nominal α on the first day...")
    q, _ = cqr.forecast(name, base, inp.panel, days, levels, inp.log, ATTEMPTS[name])
    first = pd.Timestamp(inp.days[0])
    differ = _differences(replay.rows, q[q["settlement_date"] < first])
    if differ:
        raise ValueError(f"the continuous run's validation days differ from the replay's: {differ}")
    return q[q["settlement_date"] >= first].reset_index(drop=True)


MEMBERS = {
    "v1_point": v1_point,
    "neso_point": lambda con, inp, name: ladder.neso_point(name, inp.ndf, inp.days, _levels(), inp.log),
    "clim": lambda con, inp, name: ladder.climatology(name, inp.panel, inp.days, _levels(), inp.log),
    "dressed_naive": _dressed("naive"),
    "dressed_v1": _dressed("v1"),
    "dressed_neso": _dressed("neso"),
    "qra_v1": qra_v1,
    "qgbm_v1": qgbm_v1,
    "cqr_v1": cqr_v1,
}   # builders by family, each called with the attempt's name

# On the test, v1 stores nothing until the one transaction, and cqr carries ACI on from its validation run.
TEST_BUILDERS = {**MEMBERS, "v1_point": lambda con, inp, name: _v1_backtest(inp, name), "cqr_v1": cqr_test}


def reproduction_check(con, quantiles, days):
    """v1_point against Session 2's stored v1, on Session 2's common sample. Raises unless within 1 MW."""
    start, end = days[0], days[-1]
    field = ["naive", "neso", REFERENCE]
    ref = evaluate.common_sample(store.read_scored(con, field, start, end), field, [])
    if ref.empty:
        raise ValueError(f"no stored Session 2 forecasts for {REFERENCE} on {VALIDATION_YEAR}: nothing to reproduce")
    level = contest.canonical_levels(LEVELS)[0]
    new = quantiles[["settlement_date", "settlement_period", level]].rename(columns={level: "v1_point"})
    both = ref.merge(new, on=["settlement_date", "settlement_period"], how="left")
    if both["v1_point"].isna().any():
        raise ValueError(f"v1_point has no forecast for {int(both['v1_point'].isna().sum())} periods that "
                         f"Session 2's v1 forecast: the re-run did not reproduce it")
    mae_ref, mae_new = score.mae(both["actual"], both[REFERENCE]), score.mae(both["actual"], both["v1_point"])
    gap, widest = mae_new - mae_ref, float((both["v1_point"] - both[REFERENCE]).abs().max())
    print(f"\nReproduction check on {len(both):,} periods (Session 2's common sample):")
    print(f"  stored v1 MAE {mae_ref:,.1f} MW | v1_point MAE {mae_new:,.1f} MW | gap {gap:+.2f} MW "
          f"(limit ±{REPRODUCE_TOL_MW:g}) | largest single-period difference {widest:,.2f} MW")
    if abs(gap) > REPRODUCE_TOL_MW:
        raise ValueError(f"v1_point did not reproduce Session 2's v1 (gap {gap:+.2f} MW). Nothing was stored. "
                         f"Find out why before anything else: a library version or the data cache has changed.")
    print("  PASS: v1 reproduces under the fingerprint.")


def report(con, member):
    frame = contest.read_quantiles(con, CONTEST, models=[member])
    graded = frame.dropna(subset=["actual"])
    s = calibration.summary(graded, _levels())
    line = (f"\n{member} on {VALIDATION_YEAR}: CRPS {s['crps_mw']:,.1f} MW over {s['days']} days "
            f"({s['periods']:,} periods; {len(frame) - len(graded)} without an outturn)")
    if s["width_90%_mw"] > 0:   # a spread forecast: how honest and how narrow
        line += (f"\n  coverage 50% {s['coverage_50%']:.1%}, 80% {s['coverage_80%']:.1%}, 90% {s['coverage_90%']:.1%}"
                 f" | 90% interval {s['width_90%_mw']:,.0f} MW wide")
    print(line)


def attempts_used(con):
    runs = contest.record(con, CONTEST)["runs"]
    used = runs[runs["stage"] == "validation"]["model"].map(family).value_counts()
    print("\nValidation attempts used: " + ", ".join(f"{f} {n}/{BUDGET[f]}" for f, n in used.items()))


# --- the freeze (Spec.md section 2, step 5; clarification 9) ---

def attempt_table(con, members):
    """Clarification 9's numbers for each validation attempt, in run order: mean daily CRPS on the validation days,
    the gate ('pass', 'fail', or 'n/a' for a point forecast) and its worst miss in points."""
    days, levels = _validation_days(), _levels()
    rows = []
    for order, m in enumerate(members):
        frame = contest.read_quantiles(con, CONTEST, models=[m], start=days[0], end=days[-1])
        graded = frame.dropna(subset=["actual"])
        row = {"family": family(m), "member": m, "order": order, "crps_mw": calibration.summary(graded, levels)["crps_mw"],
               "gate": "n/a", "worst_miss_points": np.nan, "ungraded": len(frame) - len(graded)}
        if not all(calibration.zero_width(graded[levels].to_numpy(), levels, c) for c in (0.5, 0.9)):
            g = calibration.gate(graded, levels)
            row.update(gate="pass" if g["passed"] else "fail", worst_miss_points=calibration.worst_miss(g))
        rows.append(row)
    return pd.DataFrame(rows)


def choose(attempts):
    """Clarification 9, for one family's rows of attempt_table: the lowest CRPS among the attempts that pass the
    gate; if none passes, the smallest worst miss. Ties go to the lower CRPS, then to the earlier attempt."""
    if attempts.empty:
        raise ValueError("no attempts to choose from")
    passing = attempts[attempts["gate"] == "pass"]
    if len(passing):
        return passing.sort_values(["crps_mw", "order"]).iloc[0]["member"]
    return attempts.sort_values(["worst_miss_points", "crps_mw", "order"], na_position="last").iloc[0]["member"]


def run_freeze():
    """Spec.md section 2, step 5: one attempt per family, by clarification 9, frozen in. Once: a frozen contest
    never changes."""
    con = contest.connect(s2.DB_PATH)
    try:
        ensure_registered(con, register=False)
        refuse_drift(con)
        rec = contest.record(con, CONTEST)
        if rec["frozen_utc"]:
            raise ValueError(f"{CONTEST} froze at {rec['frozen_utc']}: its members never change")
        runs = rec["runs"]
        tried = runs.loc[runs["stage"] == "validation", "model"].tolist()   # in run order
        missing = [f for f in TEST_ORDER if not any(family(m) == f for m in tried)]
        if missing:
            raise ValueError(f"no validation attempt for {missing}: every family needs one before the freeze")
        table = attempt_table(con, tried)
        chosen = [choose(table[table["family"] == f]) for f in TEST_ORDER]
        table["frozen"] = table["member"].isin(chosen)
        cqr_m, qgbm_m = chosen[TEST_ORDER.index("cqr_v1")], chosen[TEST_ORDER.index("qgbm_v1")]
        if ATTEMPTS[cqr_m]["base"] != qgbm_m:
            raise ValueError(f"clarification 9 picks {qgbm_m}, but {cqr_m} is built on {ATTEMPTS[cqr_m]['base']} "
                             f"(clarification 7): nothing was frozen")
        print(f"Clarification 9 on the validation days ({_span(_validation_days())}), per family:")
        for r in table.itertuples(index=False):
            gate = {"n/a": "n/a (a point forecast)", "pass": "passes",
                    "fail": f"fails, worst miss {r.worst_miss_points:.1f} points"}[r.gate]
            print(f"  {r.member:14s} CRPS {r.crps_mw:8,.1f} MW, gate {gate}{'  <- frozen' if r.frozen else ''}")
        contest.freeze(con, CONTEST, chosen)
        s2.RESULTS.mkdir(parents=True, exist_ok=True)
        path = s2.RESULTS / f"{CONTEST}_freeze.csv"
        table.drop(columns="order").to_csv(path, index=False)
        print(f"\nFroze {CONTEST}: {', '.join(chosen)}. No validation attempt runs from now on. The table is in {path}")
    finally:
        con.close()


def frozen_members(con):
    """The frozen members in TEST_ORDER, one per family: the test runs all nine of Spec.md section 5 at once."""
    frozen = sorted(contest.record(con, CONTEST)["members"])
    if not frozen:
        raise ValueError(f"{CONTEST} isn't frozen: freeze its nine members first (STAGE = 'freeze')")
    by_family = {}
    for m in frozen:
        by_family.setdefault(family(m), []).append(m)
    twice = {f: ms for f, ms in by_family.items() if len(ms) > 1}
    missing = [f for f in TEST_ORDER if f not in by_family]
    if twice or missing:
        raise ValueError(f"the test needs exactly one frozen member per family: missing {missing}, twice {twice}")
    return [by_family[f][0] for f in TEST_ORDER]


def _today():
    return date.today()


def check_scoring_date(today):
    """Decision 1: the test period is scored from a week after it ends (8 January 2027), never before."""
    scored_from = TEST_END + timedelta(days=SCORE_AFTER_DAYS)
    if today < scored_from:
        raise ValueError(f"the test period is scored from {scored_from} (Spec.md decision 1), not before: "
                         f"its last days need a week to settle")


class _Shown(io.TextIOBase):
    """The console, with a copy kept: the record of what a test run showed (clarification 16b)."""

    def __init__(self, console):
        self.console, self.copy = console, io.StringIO()

    def write(self, text):
        self.console.write(text)
        return self.copy.write(text)

    def flush(self):
        self.console.flush()


def numbered_log(number, data=None):
    """The stem of the number-th test run's log (.csv) and console record (.txt)."""
    return (s2.DATA if data is None else data) / f"log_contest_test_{number}"


def _next_test_log():
    """Every test run's record is kept under its own number, never overwritten (clarification 16b)."""
    number = 1
    while any(numbered_log(number).with_suffix(s).exists() for s in (".csv", ".txt")):
        number += 1
    return numbered_log(number)


def hold_back(log, start, held):
    """Clarification 16b: move the entries from log[start] on that follow from the test period's graded errors
    (ACI's α, qra_v1's slopes) to held. They join the log only after the save."""
    first = TEST_START.isoformat()
    kept = []
    for entry in log[start:]:
        late = str(entry["date"]) >= first and any(marker in str(entry["message"]) for marker in HELD_BACK)
        (held if late else kept).append(entry)
    log[start:] = kept


def run_test():
    """The test period, once (Spec.md section 2, step 6; clarifications 7, 8, 13 and 16).

    1. Every check before any work: registered as the spec says, a week past the test period, no code
       drift, the contest frozen and never scored, every member's config equal to its frozen one.
    2. cqr's validation run replayed and checked against its stored rows, before any test-period data is read.
    3. The nine members on the test period, in memory, each after the members it reads.
    4. ONE contest.save_test: every member's run and rows, and the scored mark, together. Then the outturn.
    Nothing about the test period is scored or shown before step 4: log lines that follow from its graded errors
    are held back until then. So a run that stops has shown nothing, and its record says so: every run keeps its
    log and what it showed, numbered (check_stopped_run reads them).
    """
    log, held = [], []
    s2.DATA.mkdir(parents=True, exist_ok=True)
    stem, shown = _next_test_log(), _Shown(sys.stdout)
    con = contest.connect(s2.DB_PATH)
    try:
        with contextlib.redirect_stdout(shown):
            try:
                _test_run(con, log, held)
            except BaseException as err:
                print(f"\nstopped: {type(err).__name__}: {err}")
                raise
    finally:
        con.close()
        pd.DataFrame(log, columns=s2.LOG_COLUMNS).to_csv(stem.with_suffix(".csv"), index=False)
        stem.with_suffix(".txt").write_text(shown.copy.getvalue(), encoding="utf-8")
        print(f"\n{len(log)} log entries in {stem.with_suffix('.csv')}, and what the run showed in "
              f"{stem.with_suffix('.txt')}")


# Clarification 16b: the shapes of what a test run shows and logs before its save. check_stopped_run vouches for a
# stopped run's record line by line against these; any other line is for reading by hand.
SAFE_SHOWN = [re.compile(p) for p in (
    r"",
    r"  (INDO|NDF|weather (reanalysis|forecast)) \d{4}-\d{2}",
    r"loading data from the cache\.\.\.",
    r"\w+: every check passed\. Testing [\w, ]+ on \d{4}-\d{2}-\d{2} to \d{4}-\d{2}-\d{2}, once\.",
    r"History \(clarifications 8 and 16\): " + re.escape(TEST_HISTORY_RULE),
    r"replaying \w+ on its validation days \(\d{4}-\d{2}-\d{2} to \d{4}-\d{2}-\d{2}\), before any test-period data "
    r"is read\.\.\.",
    r"warm-up: backtesting \w+ on \d{4}-\d{2}-\d{2} to \d{4}-\d{2}-\d{2} \(pool only, not stored\)\.\.\.",
    r"  \w+: \d+\.\d\d% of rows had crossed quantiles and were sorted",
    r"CQR with ACI on [\d,]+ stored \w+ rows, pool from [\d,]+ warm-up rows first\.\.\.",
    r"  the replay gives back all [\d,]+ stored rows exactly",
    r"\w+ on the test period:",
    r"backtesting \w+ on \d{4}-\d{2}-\d{2} to \d{4}-\d{2}-\d{2}: daily issue at τ, monthly refit( of \d+ models)?\.\.\.",
    r"CQR with ACI from \d{4}-\d{2}-\d{2} to \d{4}-\d{2}-\d{2} without a break, from nominal α on the first day\.\.\.",
)]
SAFE_LOGGED = [(re.compile(s), re.compile(m)) for s, m in (
    (r"refit", r"\w+: (\d+ models )?fitted at \S+ \S+ on [\d,]+ rows, newest \S+ \S+"),
    (r"\w+", r"rows sorted before storing: \d+\.\d\d% had crossed"),
    (r"\w+", r"no forecast for SPs \[[\d, ]*\]: (no point forecast|no v1 forecast|fewer than \d+ errors in the pool"
             r"|fewer than \d+ past values)"),
    (r"\w+", r"no NDF vintage published by τ|no point forecast to dress|no (v1|base) forecast for the day"),
    (r"\w+", r"no (D-7 outturn|point-in-time weather) for SPs \[[\d, ]*\]"),
    (r"\w+", r"\d{4}-\d{2}-\d{2} has no graded period: α unchanged"),
    (r"\w+", r"\d+ scores in the pool, fewer than \d+: no forecast"),
    (r"indo", r"missing SPs \[[\d, ]*\](; unexpected SPs \[[\d, ]*\])?"),
    (r"weather (reanalysis|forecast)", r"\d+ SPs on \d+ days without data, from \S+ to \S+"),
    (r"ndf fetch", r".*"),   # a download's error message
)]


def check_stopped_run(number, data=None):
    """Clarification 16b: did a stopped test run show anything about the test period? Reads its numbered record.

    Returns (why it stopped, the lines this check can't vouch for); read those by hand. A line that follows from
    graded errors (HELD_BACK) dated in the test period is never vouched for: it should have waited for the save.
    """
    stem = numbered_log(number, data)
    shown = stem.with_suffix(".txt").read_text(encoding="utf-8").splitlines()
    if any(line.startswith(SAVED) for line in shown):
        raise ValueError(f"test run {number} got past its save, so it didn't stop: there's nothing to check")
    reasons = [line.removeprefix("stopped: ") for line in shown if line.startswith("stopped: ")]
    unvouched = [f"shown: {line}" for line in shown
                 if not line.startswith("stopped: ") and not any(p.fullmatch(line) for p in SAFE_SHOWN)]
    log = pd.read_csv(stem.with_suffix(".csv"), dtype=str, keep_default_na=False)
    first = TEST_START.isoformat()
    for day, stage, message in log[["date", "stage", "message"]].itertuples(index=False):
        held = any(marker in message for marker in HELD_BACK)
        if held and day >= first:
            unvouched.append(f"logged before the save, should have waited: {day} {stage}: {message}")
        elif not held and not any(s.fullmatch(stage) and m.fullmatch(message) for s, m in SAFE_LOGGED):
            unvouched.append(f"logged: {day} {stage}: {message}")
    return (reasons[-1] if reasons else None), unvouched


def _test_run(con, log, held):
    ensure_registered(con, register=False)
    check_scoring_date(_today())
    refuse_drift(con)
    members = frozen_members(con)
    configs = {m: member_config(m) for m in members}
    contest.check_test(con, CONTEST, configs)
    name, base = members[TEST_ORDER.index("cqr_v1")], members[TEST_ORDER.index("qgbm_v1")]
    if ATTEMPTS[name]["base"] != base:
        raise ValueError(f"{name}'s base is {ATTEMPTS[name]['base']}, but the frozen qgbm member is {base}")
    print(f"{CONTEST}: every check passed. Testing {', '.join(members)} on {TEST_START} to {TEST_END}, once.")
    print(f"History (clarifications 8 and 16): {TEST_HISTORY_RULE}\n")
    replay = replay_cqr(con, name, log)
    inp = TestPeriodInputs(_test_days(), log, replay)
    for fam, m in zip(TEST_ORDER, members):
        print(f"\n{m} on the test period:")
        start = len(log)
        try:
            inp.own[m] = TEST_BUILDERS[fam](con, inp, m)
        finally:   # a member that fails part-way has logged too
            hold_back(log, start, held)
    quantiles = pd.concat(inp.own.values(), ignore_index=True)
    contest.save_test(con, CONTEST, configs, quantiles)
    print(f"\n{SAVED}: {len(quantiles):,} rows for {len(members)} members. "
          f"{CONTEST} is scored, so its test period never runs again.")
    log += held   # the save is done, so nothing held back can matter now
    store.upsert_outturn(con, inp.outturn)
    print(f"Stored the test period's outturn. The {len(held)} log lines held back until the save are in the log now.")


# --- the rehearsal: the test's first steps on real data, before or after the freeze (Norman, 4 December 2026) ---
#
# The test's checks in its order, then the very replay_cqr call _test_run makes, and nothing after it. It reads the
# validation days only, opens the store read-only, refuses every download, and writes nothing but its own numbered
# record. The date gate is skipped, and the freeze's two checks are replaced by their equivalents on validation:
# every validated member's stored config against member_config, and clarification 9's pick with cqr's base.
#
# A later change to check_stopped_run that the preview below prompts must vouch for lines by date or phase (the
# replay of the validation days), never by line type: the same α line in a stopped test run could be about 2026.

REHEARSAL = "log_contest_rehearsal"
LOADS = {name: inspect.signature(getattr(loaders, name)) for name in ("load_indo", "load_weather", "load_ndf")}
CACHE_DIRS = ("indo", "ndf", "weather")   # the cached inputs: Elexon's INDO, NESO's NDF, the weather


class CacheOnly(RuntimeError):
    """A download during the rehearsal. Not a requests or value error, so no loader retries or swallows it."""


def rehearsal_stem(number, data=None):
    """The stem of the number-th rehearsal's log (.csv), console record (.txt) and record (.json)."""
    return (s2.DATA if data is None else data) / f"{REHEARSAL}_{number}"


def _next_rehearsal():
    """Every rehearsal keeps its record under its own number, apart from the test runs' numbering."""
    number = 1
    while any(rehearsal_stem(number).with_suffix(s).exists() for s in (".csv", ".txt", ".json")):
        number += 1
    return number


def connect_read_only(path):
    """The store, opened so that nothing can be written to it."""
    path = Path(path).resolve()
    if not path.exists():
        raise ValueError(f"no store at {path}: there is nothing to rehearse")
    return sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)


def code_blobs(repo=None):
    """The git blob ID (store.blob_id) of every .py file in the repo, by path."""
    repo = store.REPO if repo is None else Path(repo)
    out = {}
    for f in sorted(repo.rglob("*.py")):
        rel = f.relative_to(repo)
        if not any(p.startswith(".") or p in ("__pycache__", "data") for p in rel.parts[:-1]):
            out[rel.as_posix()] = store.blob_id(f)
    return out


def package_versions(repo=None):
    """The installed version of every library requirements.txt pins, by distribution name."""
    repo = store.REPO if repo is None else Path(repo)
    out = {}
    for line in (repo / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if line:
            name = re.split(r"\s*(?:==|@)\s*", line)[0]
            try:
                out[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                out[name] = None
    return out


def _test_period_file(path):
    """A cached month of the test period, such as weather/reanalysis_2026-01.csv: listed, never opened."""
    m = re.search(r"(\d{4})-(\d{2})\.csv$", path.name)
    return bool(m) and (int(m.group(1)), int(m.group(2))) >= (TEST_START.year, TEST_START.month)


def cache_files(data=None):
    """Every cached input file, by path under data/: a SHA-256 of its bytes; for a month of the test period only its
    size and modification time, since nothing reads the test period before the test."""
    data = s2.DATA if data is None else Path(data)
    out = {}
    for folder in CACHE_DIRS:
        for f in sorted((data / folder).rglob("*")):
            if not f.is_file():
                continue
            if _test_period_file(f):
                st = f.stat()
                out[f.relative_to(data).as_posix()] = f"not read: {st.st_size} bytes, modified {st.st_mtime_ns}"
            else:
                out[f.relative_to(data).as_posix()] = "sha256 " + hashlib.sha256(f.read_bytes()).hexdigest()
    return out


def what_it_ran_on(data=None, repo=None):
    """Code, libraries, Python and the cached inputs: what compare_rehearsal checks again later."""
    return {"python": sys.version, "code": code_blobs(repo), "packages": package_versions(repo),
            "cache": cache_files(data)}


def data_listing(data):
    """Every file under data/ with its size and modification time: a file a run wrote shows up as a change."""
    out = {}
    for f in sorted(Path(data).rglob("*")):
        if f.is_file():
            st = f.stat()
            out[f.relative_to(data).as_posix()] = [st.st_size, st.st_mtime_ns]
    return out


def _listing_changes(before, after):
    return ([f"added {k}" for k in sorted(after.keys() - before.keys())]
            + [f"removed {k}" for k in sorted(before.keys() - after.keys())]
            + [f"changed {k}" for k in sorted(before.keys() & after.keys()) if before[k] != after[k]])


@contextlib.contextmanager
def _patched(changes):
    """Set each (object, attribute, value) and put every one back however the block ends: pytest and the Spyder
    console run later stages in the same process."""
    saved = [(obj, attr, getattr(obj, attr)) for obj, attr, _ in changes]
    try:
        for obj, attr, value in changes:
            setattr(obj, attr, value)
        yield
    finally:
        for obj, attr, value in reversed(saved):
            setattr(obj, attr, value)


def _refuse(what):
    def refuse(*args, **kwargs):
        raise CacheOnly(f"{what} was called, but the rehearsal reads the cache only: a cached file is missing, so "
                        f"the test's replay would download it too. Find out why before going on")
    return refuse


def _guards(record, replayed):
    """Cache only: each fetcher where loaders looks it up, and requests itself under any other binding. Every load's
    date range goes into the record, and cqr's output into replayed, for the diagnostics."""
    def spy(name, fn):
        def load(*args, **kwargs):
            a = LOADS[f"load_{name}"].bind(*args, **kwargs).arguments   # the loaders' own signatures
            record["loads"].append({"load": name, "kind": a.get("kind"), "start": str(pd.Timestamp(a["start"]).date()),
                                    "end": str(pd.Timestamp(a["end"]).date())})
            return fn(*args, **kwargs)
        return load

    real_cqr = cqr.forecast

    def capture(*args, **kwargs):
        out = real_cqr(*args, **kwargs)
        replayed.append(out[0])
        return out

    return [(elexon, "fetch_indo", _refuse("elexon.fetch_indo")),
            (elexon, "fetch_ndf_vintages", _refuse("elexon.fetch_ndf_vintages")),
            (weather, "fetch_sites", _refuse("weather.fetch_sites")),
            (requests.Session, "request", _refuse("requests")),
            (loaders, "load_indo", spy("indo", loaders.load_indo)),
            (loaders, "load_weather", spy("weather", loaders.load_weather)),
            (loaders, "load_ndf", spy("ndf", loaders.load_ndf)),
            (cqr, "forecast", capture)]


def _normalised(frame):
    keys, levels = ["settlement_date", "settlement_period"], _levels()
    f = frame[keys + ["issue_time"] + levels].rename(columns={u: f"q{i}" for i, u in enumerate(levels)})
    return f.assign(settlement_date=pd.to_datetime(f["settlement_date"]).dt.as_unit("ns"),
                    settlement_period=f["settlement_period"].astype("int64"),
                    issue_time=pd.to_datetime(f["issue_time"], utc=True).dt.as_unit("ns"))


def warm_up_pool_days(name, days):
    """The days whose cqr pool still holds warm-up rows (clarification 7): for 2025, 1 January to 26 February."""
    warm_end = warm_up_days(days[0])[-1]
    return [d for d in days if cqr.window(d, ATTEMPTS[name])[0] <= warm_end]


def replay_diagnostics(con, name, rows, data=None):
    """Where a replay that doesn't give back its stored rows differs from them (the validation days only)."""
    levels, keys = _levels(), ["settlement_date", "settlement_period"]
    both = _normalised(contest.read_quantiles(con, CONTEST, models=[name])).merge(
        _normalised(rows), on=keys, how="outer", suffixes=("_stored", "_new"), indicator=True)
    matched = (both["_merge"] == "both").to_numpy()
    a = both[[f"q{i}_stored" for i in range(len(levels))]].to_numpy(dtype=float)
    b = both[[f"q{i}_new" for i in range(len(levels))]].to_numpy(dtype=float)
    differs = (a != b) & matched[:, None]
    issue = matched & (both["issue_time_stored"] != both["issue_time_new"]).to_numpy()
    bad = differs.any(axis=1) | issue | ~matched
    days = sorted({d.date() for d in both.loc[bad, "settlement_date"]})
    col = {u: i for i, u in enumerate(levels)}
    pairs = [f"{u:g}/{v:g}" for u, v in cqr.pairs(levels, ATTEMPTS[name])
             if differs[:, col[u]].any() or differs[:, col[v]].any()]
    unpaired = [f"{u:g}" for u in levels if differs[:, col[u]].any() and not any(
        u in p for p in cqr.pairs(levels, ATTEMPTS[name]))]
    pooled = warm_up_pool_days(name, _validation_days())
    ran = con.execute("SELECT created_utc FROM contest_runs WHERE contest = ? AND model = ? AND stage = 'validation'",
                      (CONTEST, name)).fetchone()[0]
    ran_ns = pd.Timestamp(ran).tz_convert("UTC").value
    data = s2.DATA if data is None else Path(data)
    modified = sorted(f.relative_to(data).as_posix() for folder in CACHE_DIRS for f in (data / folder).rglob("*")
                      if f.is_file() and f.stat().st_mtime_ns > ran_ns)
    gap = np.abs(a - b)[differs]
    return {"first_date": str(days[0]) if days else None,
            "values_differ": int(differs.sum()), "rows_differ": int(bad.sum()), "days_differ": len(days),
            "rows_in_one_only": int((~matched).sum()), "issue_times_differ": int(issue.sum()),
            "largest_abs_mw": float(gap.max()) if gap.size else 0.0,
            "pairs_differ": pairs, "other_levels_differ": unpaired,
            "warm_up_pool_days": f"{pooled[0]} to {pooled[-1]}" if pooled else None,
            "all_within_warm_up_pool_days": bool(days) and bool(pooled) and days[-1] <= pooled[-1],
            "cqr_ran_utc": ran, "cache_modified_since": modified}


def _print_diagnostics(d):
    print(f"\nWhere the replay differs from the stored rows:")
    print(f"  first differing date {d['first_date']}; {d['values_differ']:,} values in {d['rows_differ']:,} rows on "
          f"{d['days_differ']} days; {d['rows_in_one_only']} rows in only one; {d['issue_times_differ']} issue times")
    print(f"  largest absolute difference {d['largest_abs_mw']!r} MW")
    print(f"  pairs that differ: {', '.join(d['pairs_differ']) or 'none'}"
          + (f"; other levels: {', '.join(d['other_levels_differ'])}" if d["other_levels_differ"] else ""))
    print(f"  every difference within the days whose pool holds warm-up rows ({d['warm_up_pool_days']}): "
          f"{'yes' if d['all_within_warm_up_pool_days'] else 'no'}")
    print(f"  cached input files modified since {d['cqr_ran_utc']}: {', '.join(d['cache_modified_since']) or 'none'}")


def _preview(shown, log):
    """check_stopped_run, unchanged, on what the test would show and log up to the replay's end: report only."""
    with tempfile.TemporaryDirectory() as tmp:
        stem = numbered_log(1, Path(tmp))
        stem.with_suffix(".txt").write_text(shown, encoding="utf-8")
        pd.DataFrame(log, columns=s2.LOG_COLUMNS).to_csv(stem.with_suffix(".csv"), index=False)
        return check_stopped_run(1, Path(tmp))[1]


def _rehearse(con, log, record, replayed, shown, state):
    ensure_registered(con, register=False)
    refuse_drift(con)
    rec = contest.record(con, CONTEST)
    stored = dict(con.execute("SELECT model, config FROM contest_runs WHERE contest = ? AND stage = 'validation' "
                              "ORDER BY created_utc", (CONTEST,)).fetchall())
    for m, config in stored.items():   # what check_test does with the frozen configs
        changed = store.config_diff(config, member_config(m))
        if changed:
            raise ValueError(f"{m} differs from its validation run in {', '.join(changed)}: the test would refuse it")
    tried = list(stored)
    missing = [f for f in TEST_ORDER if not any(family(m) == f for m in tried)]
    if missing:
        raise ValueError(f"no validation attempt for {missing}: every family needs one before the freeze")
    table = attempt_table(con, tried)
    chosen = [choose(table[table["family"] == f]) for f in TEST_ORDER]
    name, base = chosen[TEST_ORDER.index("cqr_v1")], chosen[TEST_ORDER.index("qgbm_v1")]
    if ATTEMPTS[name]["base"] != base:
        raise ValueError(f"{name}'s base is {ATTEMPTS[name]['base']}, but clarification 9 picks {base}")
    record["chosen"] = chosen
    print(f"Rehearsal {record['rehearsal']} of {CONTEST} ({'frozen at ' + rec['frozen_utc'] if rec['frozen_utc'] else 'not frozen'}): "
          f"registration, code, libraries and all {len(stored)} validated configs match. "
          f"Clarification 9 picks {', '.join(chosen)}; {name} is built on {base}.\n")
    state["replay_from"] = len(shown.copy.getvalue())
    try:
        replay = replay_cqr(con, name, log)   # the very call _test_run makes
    except ValueError as err:
        state["replay_to"] = len(shown.copy.getvalue())   # the test shows no diagnostics: the preview stops here
        if replayed and str(err).startswith(f"the replay of {name}'s"):
            record["diagnostics"] = replay_diagnostics(con, name, replayed[-1])
            _print_diagnostics(record["diagnostics"])
        raise
    state["replay_to"] = len(shown.copy.getvalue())
    record["replayed_rows"] = len(replay.rows)


def run_rehearsal():
    """The test's checks and cqr's exact replay on the validation days, on real data, before or after the freeze
    (HANDOVER.md section 3, step 1). Read-only and cache-only, as often as needed; each run keeps a numbered record of
    what it ran on (code, libraries, cache), every load's dates, data/ before and after, and the stopped-run check's
    preview."""
    data = s2.DATA
    number = _next_rehearsal()
    stem = rehearsal_stem(number)
    own = {stem.with_suffix(".csv").name, stem.with_suffix(".txt").name}
    record = {"rehearsal": number, "contest": CONTEST, "started_utc": datetime.now(timezone.utc).isoformat(),
              **what_it_ran_on(data), "loads": []}
    before = data_listing(data)
    log, replayed, state, shown = [], [], {}, _Shown(sys.stdout)
    try:
        with contextlib.redirect_stdout(shown):
            try:
                with _patched(_guards(record, replayed)):
                    con = connect_read_only(s2.DB_PATH)
                    try:
                        _rehearse(con, log, record, replayed, shown, state)
                    finally:
                        con.close()
                record["outcome"] = "pass"
                print(f"\nPASS: the test's checks, and {record['chosen'][-1]}'s replay gives back every stored row.")
            except BaseException as err:
                record["outcome"] = f"stopped: {type(err).__name__}: {err}"
                print(f"\n{record['outcome']}")
                raise
    finally:
        pd.DataFrame(log, columns=s2.LOG_COLUMNS).to_csv(stem.with_suffix(".csv"), index=False)
        stem.with_suffix(".txt").write_text(shown.copy.getvalue(), encoding="utf-8")
        after = data_listing(data)
        changes = [c for c in _listing_changes(before, after) if c not in {f"added {REHEARSAL}_{number}{s}"
                                                                           for s in (".csv", ".txt")}]
        record.update(data_before=before, data_after=after, data_changes=changes, own_record=sorted(own),
                      finished_utc=datetime.now(timezone.utc).isoformat())
        if changes and record.get("outcome") == "pass":
            record["outcome"] = "failed: it changed data/ beyond its own record"
        if "replay_from" in state:
            text = shown.copy.getvalue()
            replay_lines = text[state["replay_from"]:state.get("replay_to", len(text))]
            if record["outcome"] != "pass":   # the test would show why it stopped
                replay_lines += "\n" + record["outcome"] + "\n"
            record["preview_unvouched"] = _preview(replay_lines, log)
        stem.with_suffix(".json").write_text(json.dumps(record, indent=1, default=str), encoding="utf-8")
        print(f"\nRecord of rehearsal {number}: {stem}.json, .csv and .txt. data/ otherwise "
              + ("unchanged." if not changes else f"CHANGED: {'; '.join(changes)}"))
        if "preview_unvouched" in record:
            print(f"Stopped-run check, preview on the replay's lines: {len(record['preview_unvouched'])} the check "
                  f"couldn't vouch for" + "".join(f"\n  {line}" for line in record["preview_unvouched"]))
    if changes:
        raise ValueError(f"the rehearsal changed data/ beyond its own record: {'; '.join(changes)}")
    return record


def compare_rehearsal(number, data=None, repo=None):
    """Read-only: every difference in Python, code, libraries and the cached inputs since rehearsal number's record.
    A change to code the replay runs means rehearsing again."""
    record = json.loads(rehearsal_stem(number, data).with_suffix(".json").read_text(encoding="utf-8"))
    now, diffs = what_it_ran_on(data, repo), []
    if now["python"] != record["python"]:
        diffs.append(f"python: {record['python']} -> {now['python']}")
    for part in ("code", "packages", "cache"):
        old, new = record[part], now[part]
        diffs += [f"{part}: {k} added" for k in sorted(new.keys() - old.keys())]
        diffs += [f"{part}: {k} removed" for k in sorted(old.keys() - new.keys())]
        diffs += [f"{part}: {k} changed" for k in sorted(old.keys() & new.keys()) if old[k] != new[k]]
    return diffs


# --- the score (Spec.md section 6): after the test, as often as needed ---

def run_score():
    """Section 6 on the stored test: the primary test and its verdict, then everything reported beside it, with
    clarifications 14 and 15. It reads the store and the cache and writes tables to RESULTS, and changes nothing
    stored, so it can run as often as needed."""
    log = []
    con = contest.connect(s2.DB_PATH)
    try:
        ensure_registered(con, register=False)
        rec = contest.record(con, CONTEST)
        if not rec["scored_utc"]:
            raise ValueError(f"{CONTEST}'s test hasn't run: there is nothing to score")
        members = frozen_members(con)
        val_days = _validation_days()
        test = {m: outcome.graded(contest.read_quantiles(con, CONTEST, models=[m], start=TEST_START, end=TEST_END),
                                  log, m) for m in members}
        validation = {m: outcome.graded(contest.read_quantiles(con, CONTEST, models=[m], start=val_days[0],
                                                               end=val_days[-1]), log, m) for m in members}
        runs = rec["runs"]
        used = runs.loc[runs["stage"] == "validation", "model"].map(family).value_counts()
    finally:
        con.close()
    roles, levels = dict(zip(TEST_ORDER, members)), _levels()
    inp = Inputs(_test_days(), log)
    wx_act = loaders.load_weather("reanalysis", s2.HISTORY_START, TEST_END, log, s2.DATA)
    wx_fc = loaders.load_weather("forecast", TEST_START, TEST_END, log, s2.DATA)
    flagged = support.flags(inp.outturn, wx_act, wx_fc, _test_days(), s2.TRAIN_START, log)
    primary, verdict = outcome.primary(test, roles, levels)
    bands, month_counts = outcome.month_checks(test, levels)
    bands_validation, month_counts_validation = outcome.month_checks(validation, levels)
    tables = {"primary": primary, "headline": outcome.headline(test, levels), "gates": outcome.gates(test, levels),
              "secondary": outcome.secondary(test, roles, levels),
              "point_references": outcome.point_references(test, validation, roles, levels),
              "where_it_breaks": outcome.where_it_breaks(test, levels),
              "month_bands": bands, "month_counts": month_counts, "month_bands_validation": bands_validation,
              "month_counts_validation": month_counts_validation,
              "support": support.report(test, flagged, levels), "support_flags": flagged,
              "reliability": outcome.reliability(test, levels), "pit": outcome.pit(test, levels)}
    s2.RESULTS.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(s2.RESULTS / f"{CONTEST}_test_{name}.csv", index=False)
    print_score(tables, verdict, support.counts(flagged), used)
    print(f"\nEvery table is in {s2.RESULTS}, as {CONTEST}_test_*.csv")
    path = s2.DATA / "log_contest_score.csv"
    pd.DataFrame(log, columns=s2.LOG_COLUMNS).to_csv(path, index=False)
    print(f"{len(log)} log entries in {path}")
    return tables, verdict


def _p(p):
    return f"{p:.2g}" if p >= 0.001 else f"{p:.1e}"


def _pct(x):
    return "n/a" if pd.isna(x) else f"{x:.1%}"


def _mw(x):
    return "n/a" if pd.isna(x) else f"{x:,.1f}"


def _coverages(r, nominals=(0.5, 0.8, 0.9)):
    """'a / b / c' for the 50/80/90% intervals, or one n/a when none has a coverage (a point forecast)."""
    values = [r[f"coverage_{c:.0%}"] for c in nominals]
    return "n/a" if all(pd.isna(v) for v in values) else " / ".join(_pct(v) for v in values)


def _overall(bands, member):
    """Clarification 14: a member's two overall checks, shown beside its count but not counted."""
    rows = bands[(bands["member"] == member) & (bands["scope"] == "overall")]
    return ", ".join(f"{c:.0%} n/a" if pd.isna(out) else
                     f"{c:.0%} {cov:.1%} ±{100 * half:.1f} {'outside' if out else 'inside'}"
                     for c, cov, half, out in rows[["nominal", "coverage", "half_width", "outside"]].itertuples(index=False))


def print_score(tables, verdict, flagged_counts, used):
    """The score as the writeup reads it: the decision first, then everything beside it."""
    print(f"{CONTEST} on the test period, {TEST_START} to {TEST_END}\n")
    print(f"1. The primary test, which decides: each contestant against {outcome.NULL}")
    for r in tables["primary"].itertuples(index=False):
        print(f"  {r.contestant:10s} CRPS {r.crps_diff_mw:+7.1f} MW, p {_p(r.p)}, Holm {_p(r.p_holm)}, "
              f"gate {'passed' if r.gate_passed else 'failed'}: {'WIN' if r.win else 'no win'}")
    print(f"  Verdict: {verdict}")
    print("\n2. Every member: mean daily CRPS, coverage of the 50/80/90% intervals, and the widths of the 50/90%")
    for r in tables["headline"].to_dict("records"):
        print(f"  {r['member']:14s} {r['crps_mw']:8,.1f} MW | {_coverages(r)} | "
              f"{r['width_50%_mw']:6,.0f} / {r['width_90%_mw']:6,.0f} MW")
    print("\n3. The gate: 50% and 90% coverage within ±2 points overall and ±5 in every month")
    for r in tables["gates"].itertuples(index=False):
        n = r.failed_checks
        print(f"  {r.member:14s} " + ("passes" if r.passed else f"fails {n} check{'s' if n != 1 else ''}, "
                                                               f"worst miss {r.worst_miss_points:.1f} points"))
    print("\n4. Secondary, without correction: against the bar, the floor and clim (negative: lower CRPS)")
    for r in tables["secondary"].itertuples(index=False):
        print(f"  {r.member:14s} vs {r.against:14s} {r.crps_diff_mw:+8.1f} MW, p {_p(r.p)}")
    print("\n5. The point references: CRPS, which is their MAE")
    for r in tables["point_references"].itertuples(index=False):
        print(f"  {r.member:14s} {r.mae_test_mw:8,.1f} MW on the test period, {r.mae_validation_mw:8,.1f} MW on "
              f"{VALIDATION_YEAR}")
    for label, counts, bands in (("6. Month checks outside their bands, against chance (clarification 14)",
                                  tables["month_counts"], tables["month_bands"]),
                                 (f"   The same on {VALIDATION_YEAR}, computed after {VALIDATION_YEAR} was seen",
                                  tables["month_counts_validation"], tables["month_bands_validation"])):
        print(f"\n{label}")
        for r in counts.to_dict("records"):
            n = int(r["checks"])
            print(f"  {r['member']:14s} " + ("n/a: no interval to check" if n == 0 else
                  f"{int(r['outside'])} of {n} outside, {r['expected']:.1f} expected, "
                  f"P(at least {int(r['outside'])}) {_p(r['p_at_least'])} | overall, not counted: "
                  f"{_overall(bands, r['member'])}"))
    breaks = tables["where_it_breaks"]
    print("\n7. Where it breaks: groups outside ±5 points (all in the where_it_breaks table)")
    for (member, by), n in breaks.groupby(["member", "by"]).size().items():
        print(f"  {member:14s} {by:9s} {n} group{'s' if n != 1 else ''}")
    if breaks.empty:
        print("  none")
    print(f"\n8. Support (clarification 15): {flagged_counts['periods_out']:,} of {flagged_counts['periods']:,} periods "
          f"out of support ({flagged_counts['share_out']:.1%} against {flagged_counts['expected_share']:.0%}), "
          f"on {flagged_counts['days_out']} days")
    for member, g in tables["support"].groupby("member", sort=False):
        parts = {r["where"]: r for r in g.to_dict("records")}
        i, o = parts["in support"], parts["out of support"]
        print(f"  {member:14s} CRPS {_mw(i['crps_mw']):>8s} in, {_mw(o['crps_mw']):>8s} out | 50/80/90% coverage "
              f"{_coverages(i)} in, {_coverages(o)} out")
    print("\n9. Validation attempts used: " + ", ".join(f"{f} {used.get(f, 0)}/{BUDGET[f]}" for f in TEST_ORDER))


def main(stage=None):
    """Run a stage: the STAGE line, unless stage names another."""
    stage = STAGE if stage is None else stage
    stages = {"rehearsal": run_rehearsal, "freeze": run_freeze, "test": run_test, "score": run_score}
    if stage in stages:
        return stages[stage]()
    if stage != "validation":
        raise ValueError(f"STAGE is 'validation', 'freeze', 'test' or 'score', or 'rehearsal'; "
                         f"not {stage!r}")
    log = []
    members = [MEMBER] if isinstance(MEMBER, str) else list(MEMBER)
    s2.DATA.mkdir(parents=True, exist_ok=True)
    con = contest.connect(s2.DB_PATH)
    try:
        ensure_registered(con)
        refuse_drift(con)
        if len(set(members)) != len(members):
            raise ValueError(f"MEMBER lists a name twice: {members}")
        configs = {}
        for m in members:   # every check before any work
            if family(m) not in MEMBERS:
                raise ValueError(f"{m} isn't built yet: this script can run {', '.join(MEMBERS)}")
            check_budget(con, m)
            check_order(con, m)
            configs[m] = member_config(m)
            contest.check_validation(con, CONTEST, m, configs[m])
        inp = Inputs(_validation_days(), log)
        for m in members:
            quantiles = MEMBERS[family(m)](con, inp, m)
            if family(m) == "v1_point":
                reproduction_check(con, quantiles, inp.days)
            contest.save_validation(con, CONTEST, m, configs[m], quantiles)
            report(con, m)
        attempts_used(con)
    finally:
        con.close()
        path = s2.DATA / f"log_contest_{'+'.join(members)}.csv"
        pd.DataFrame(log, columns=s2.LOG_COLUMNS).to_csv(path, index=False)
        print(f"\n{len(log)} log entries in {path}")


def cli(args):
    """python run_contest.py [stage], or python run_contest.py compare N: the argument overrides the STAGE line, so
    running a stage leaves this file's blob as it is."""
    if args[:1] == ["compare"]:
        if len(args) != 2 or not args[1].isdigit():
            raise SystemExit("usage: python run_contest.py compare N, with N a rehearsal's number")
        diffs = compare_rehearsal(int(args[1]))
        print(f"Since rehearsal {args[1]}: " + ("nothing has changed." if not diffs else
                                                f"{len(diffs)} differences" + "".join(f"\n  {d}" for d in diffs)))
        return diffs
    if len(args) > 1:
        raise SystemExit("usage: python run_contest.py [stage] | compare N")
    return main(args[0] if args else None)


if __name__ == "__main__":
    cli(sys.argv[1:])
