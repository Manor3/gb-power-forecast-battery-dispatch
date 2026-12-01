"""The probabilistic contest of Spec.md: register it, then run its members one attempt at a time.

The protocol, as this script runs it (Spec.md, section 2):
1. Register the contest once, exactly as the spec says. Later runs check nothing has drifted.
2. Reproduce v1 first: v1_point re-runs v1 on the validation year under the fingerprint. It is
   stored only if its MAE matches Session 2's stored v1 to within 1 MW.
3. Then the other members, one named attempt per run, within the trial budget.

Every run first checks that no stored member's code or libraries have changed since its
validation run: a member whose code moved would be refused at the test, months later.

How to run: set MEMBER, run the file. Nothing is overwritten: a member that already ran is
refused before any work, so a new attempt needs a new name in its family (qgbm_v1b, ...).
"""
from datetime import date
import importlib.metadata
import json

import pandas as pd

import backtest
import calibration
import contest
import evaluate
import loaders
import run_session2 as s2
import score
import store

CONTEST = "demand_q1"
TARGET = "indo_mw"
LEVELS = [round(0.05 * k, 4) for k in range(1, 20)]   # Spec.md decision 2: 0.05 to 0.95
VALIDATION_YEAR = 2025
TEST_START, TEST_END = date(2026, 1, 1), date(2026, 12, 31)
MEMBER = "v1_point"                                    # the member to run now

# Attempts allowed per family on validation (Spec.md decision 10): benchmarks once, contestants 3 times.
BUDGET = {"v1_point": 1, "neso_point": 1, "clim": 1, "dressed_naive": 1, "dressed_v1": 1, "dressed_neso": 1,
          "qra_v1": 3, "qgbm_v1": 3, "cqr_v1": 3}

# The modules whose code every member's config locks, with everything they import.
ROOTS = ("backtest", "elexon", "weather", "loaders")
REFERENCE = "gbm_v1"         # Session 2's v1, stored on the validation year
REPRODUCE_TOL_MW = 1.0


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
        for package, version in config.get("packages", {}).items():
            try:
                now = importlib.metadata.version(package)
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


def member_config(member):
    """v1's settings (Session 2's config, minus its fingerprint) plus this member's name and the contest's lock."""
    base = {k: v for k, v in s2.config_for("v1").items() if k not in ("code", "packages")}
    return {**base, "member": member, "contest": CONTEST, **store.fingerprint(*ROOTS)}


def as_quantiles(point, name):
    """A point forecast as a quantile forecast: the same value at every level, so its CRPS is its MAE."""
    keys = point[["issue_time", "settlement_date", "settlement_period"]].reset_index(drop=True)
    values = pd.DataFrame({level: point["forecast_mw"].to_numpy() for level in contest.canonical_levels(LEVELS)})
    return pd.concat([keys.assign(model=name), values], axis=1)


# --- the members ---

def v1_point(con, days, log):
    """v1, re-run on the validation year under the fingerprint, stored as a point forecast."""
    print("loading data from the cache...")
    outturn = loaders.load_indo(s2.HISTORY_START, days[-1], log, s2.DATA)
    wx_act = loaders.load_weather("reanalysis", s2.HISTORY_START, days[-1], log, s2.DATA)
    wx_fc = loaders.load_weather("forecast", days[0], days[-1], log, s2.DATA)
    ndf = loaders.load_ndf(days[0], days[-1], log, s2.DATA)
    print(f"backtesting v1 on {VALIDATION_YEAR}: daily issue at τ, monthly refit...")
    forecasts, _, bt_log = backtest.run_backtest(outturn, wx_act, wx_fc, ndf, days, s2.TRAIN_START, "v1",
                                                 diagnostic=False)
    log += bt_log
    store.upsert_outturn(con, outturn)
    return as_quantiles(forecasts[forecasts["model"] == "gbm_v1"], "v1_point")


MEMBERS = {"v1_point": v1_point}   # the next builds add the benchmarks and contestants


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
    s = calibration.summary(graded, contest.canonical_levels(LEVELS))
    print(f"\n{member} on {VALIDATION_YEAR}: CRPS {s['crps_mw']:,.1f} MW over {s['days']} days "
          f"({s['periods']:,} periods; {len(frame) - len(graded)} without an outturn)")
    runs = contest.record(con, CONTEST)["runs"]
    used = runs[runs["stage"] == "validation"]["model"].map(family).value_counts()
    print("Validation attempts used: " + ", ".join(f"{f} {n}/{BUDGET[f]}" for f, n in used.items()))


def main():
    log = []
    s2.DATA.mkdir(parents=True, exist_ok=True)
    con = contest.connect(s2.DB_PATH)
    try:
        ensure_registered(con)
        drift = code_drift(con)
        if drift:
            shown = "; ".join(f"{m}: {what}" for m, what in drift)
            raise ValueError(f"changed since these members' validation runs: {shown}. Each would be refused at "
                             f"the test. Revert the change before going on.")
        if family(MEMBER) not in MEMBERS:
            raise ValueError(f"{MEMBER} isn't built yet: this script can run {', '.join(MEMBERS)}")
        check_budget(con, MEMBER)
        config = member_config(MEMBER)
        contest.check_validation(con, CONTEST, MEMBER, config)   # before any work
        days = s2.year_days(VALIDATION_YEAR)
        quantiles = MEMBERS[family(MEMBER)](con, days, log)
        if family(MEMBER) == "v1_point":
            reproduction_check(con, quantiles, days)
        contest.save_validation(con, CONTEST, MEMBER, config, quantiles)
        report(con, MEMBER)
    finally:
        con.close()
        path = s2.DATA / f"log_contest_{MEMBER}.csv"
        pd.DataFrame(log, columns=s2.LOG_COLUMNS).to_csv(path, index=False)
        print(f"\n{len(log)} log entries in {path}")


if __name__ == "__main__":
    main()
