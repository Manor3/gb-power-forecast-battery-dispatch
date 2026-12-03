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
"""
from datetime import date
from functools import cached_property
import importlib.metadata
import json

import pandas as pd

import backtest
import calibration
import contest
import cqr
import evaluate
import gbtime
import ladder
import loaders
import pit
import qgbm
import qra
import run_session2 as s2
import score
import store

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


# --- the protocol around every run ---

def ensure_registered(con):
    """Register on the first run; afterwards, refuse if this script no longer matches the registration."""
    want = dict(target=TARGET, levels=contest.canonical_levels(LEVELS), validation_year=VALIDATION_YEAR,
                test_start=TEST_START.isoformat(), test_end=TEST_END.isoformat())
    if not con.execute("SELECT 1 FROM contests WHERE contest = ?", (CONTEST,)).fetchone():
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


def v1_point(con, inp, name):
    """v1, re-run on the validation year under the fingerprint, stored as a point forecast."""
    days, log = inp.days, inp.log
    wx_act = loaders.load_weather("reanalysis", s2.HISTORY_START, days[-1], log, s2.DATA)
    wx_fc = loaders.load_weather("forecast", days[0], days[-1], log, s2.DATA)
    print(f"backtesting v1 on {VALIDATION_YEAR}: daily issue at τ, monthly refit...")
    forecasts, _, bt_log = backtest.run_backtest(inp.outturn, wx_act, wx_fc, inp.ndf, days, s2.TRAIN_START, "v1",
                                                 diagnostic=False)
    log += bt_log
    store.upsert_outturn(con, inp.outturn)
    return as_quantiles(forecasts[forecasts["model"] == "gbm_v1"], name)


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
    if kind == "v1":
        q = contest.read_quantiles(con, CONTEST, models=["v1_point"], start=first, end=last)
        within = q[["settlement_date", "settlement_period"]].assign(forecast_mw=q[_levels()[0]].to_numpy())
        return pd.concat([_stored(con, REFERENCE, oldest, before), within], ignore_index=True)
    if kind == "neso":
        picked = pit.pick_vintage(inp.ndf, gbtime.issue_times(inp.days)).rename(columns={"demand_mw": "forecast_mw"})
        return pd.concat([_stored(con, "neso", oldest, before), picked[cols]], ignore_index=True)
    raise ValueError(f"no point forecast called {kind!r}")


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
    print(f"backtesting {name} on {VALIDATION_YEAR}: daily issue at τ, monthly refit of {len(_levels())} models...")
    return qgbm.forecast(name, inp.outturn, wx_act, wx_fc, days, s2.TRAIN_START, _levels(), log)


def warm_up_days(first):
    """Clarification 7: the two whole months before the first target day (November and December 2024)."""
    first = pd.Timestamp(first)
    return pd.date_range(first - pd.DateOffset(months=2), first - pd.Timedelta(days=1))


def cqr_v1(con, inp, name):
    """The base backtested over the warm-up (not stored), then its stored rows, then CQR with ACI."""
    settings, log, days, levels = ATTEMPTS[name], inp.log, inp.days, _levels()
    base_name, warm = ATTEMPTS[name]["base"], warm_up_days(inp.days[0])
    wx_act = loaders.load_weather("reanalysis", s2.HISTORY_START, warm[-1].date(), log, s2.DATA)
    wx_fc = loaders.load_weather("forecast", warm[0].date(), warm[-1].date(), log, s2.DATA)
    print(f"warm-up: backtesting {base_name} on {warm[0]:%Y-%m-%d} to {warm[-1]:%Y-%m-%d} (pool only, not stored)...")
    warm_rows = qgbm.forecast(f"{base_name}_warmup", inp.outturn, wx_act, wx_fc, warm, s2.TRAIN_START, levels, log)
    stored = contest.read_quantiles(con, CONTEST, models=[base_name], start=days[0], end=days[-1])
    base = pd.concat([warm_rows[cqr.KEYS + levels], stored[cqr.KEYS + levels]], ignore_index=True)
    print(f"CQR with ACI on {len(stored):,} stored {base_name} rows, pool from {len(warm_rows):,} warm-up rows first...")
    q, path = cqr.forecast(name, base, inp.panel, days, levels, log, settings)
    last = path.iloc[-1]
    print("  ACI α on the last day: " + ", ".join(f"{u:g} {last[u]:.4f}" for u, _ in cqr.pairs(levels)))
    return q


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


def main():
    log = []
    members = [MEMBER] if isinstance(MEMBER, str) else list(MEMBER)
    s2.DATA.mkdir(parents=True, exist_ok=True)
    con = contest.connect(s2.DB_PATH)
    try:
        ensure_registered(con)
        drift = code_drift(con)
        if drift:
            shown = "; ".join(f"{m}: {what}" for m, what in drift)
            raise ValueError(f"changed since these members' validation runs: {shown}. Each would be refused at "
                             f"the test. Revert the change before going on.")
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
        inp = Inputs(s2.year_days(VALIDATION_YEAR), log)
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


if __name__ == "__main__":
    main()
