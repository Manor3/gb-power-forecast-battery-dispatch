"""The test stage, offline: a synthetic contest validated on December 2023, frozen, then tested on 1-14 January 2024.

Session 2 runs on November and December 2023, so the windows have stored history before the validation days.
The contest's validation days are December 2023 and its test period the first two weeks of January 2024,
back to back as 2025 and 2026 are. The frozen world is built once and copied for each test, so every test
starts from the same frozen, never-scored contest.

Session 2's December rows are then marked (+1,000 MW) before the test run: within the validation days the
test must read this contest's validation rows, never Session 2's, and the marker makes the two differ.

To keep the file quick, LightGBM grows 30 trees on two threads here, and the fingerprints' library lookup runs
once. Nothing in the stage depends on either.
"""
import functools
import importlib.metadata
import json
import shutil
from datetime import date, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import calibration
import contest
import cqr
import elexon
import gbm
import ladder
import loaders
import outcome
import qra
import run_contest as rc
import run_session2 as rs
import score
import support
import test_run_session2
import weather
from test_run_session2 import fake_indo, fake_ndf, fake_sites

SESSION2_DAYS = list(pd.date_range("2023-11-01", "2023-12-31").date)   # Session 2's stored v1 and NESO
VALIDATION_DAYS = list(pd.date_range("2023-12-01", "2023-12-31").date)  # the contest's validation days
TEST_START, TEST_END = date(2024, 1, 1), date(2024, 1, 14)
TEST_DAYS = list(pd.date_range(TEST_START, TEST_END).date)
NINE = list(rc.TEST_ORDER)
LADDER = ["neso_point", "clim", "dressed_naive", "dressed_v1", "dressed_neso"]
KEYS = ["settlement_date", "settlement_period"]
MARK_MW = 1_000.0
FAST = dict(n_estimators=30, learning_rate=0.1, min_child_samples=50, num_threads=2)
REAL_DISTRIBUTIONS = importlib.metadata.packages_distributions


def explode(*args, **kwargs):
    raise AssertionError("did work it should have refused before")


def world(mp, root):
    """The synthetic world's settings, with its cache and store under root."""
    mp.setattr(rs, "DATA", root / "data")
    mp.setattr(rs, "DB_PATH", root / "data" / "session2.db")
    mp.setattr(rs, "RESULTS", root / "data" / "results")
    mp.setattr(rs, "TRAIN_START", date(2023, 9, 1))      # the warm-up's first refit (1 October) needs 1,000 rows
    mp.setattr(rs, "HISTORY_START", date(2023, 8, 1))
    mp.setattr(rs, "YEAR", 2023)
    mp.setattr(rs, "year_days", lambda year: VALIDATION_DAYS)
    mp.setattr(elexon, "fetch_indo", fake_indo)
    mp.setattr(weather, "fetch_sites", fake_sites)
    mp.setattr(elexon, "fetch_ndf_vintages", fake_ndf)
    mp.setattr(test_run_session2, "FORECAST_ARCHIVE_START", pd.Timestamp("2023-07-01", tz="UTC"))
    for key, value in FAST.items():
        mp.setitem(gbm.PARAMS, key, value)
    mp.setattr(rc, "VALIDATION_YEAR", 2023)
    mp.setattr(rc, "TEST_START", TEST_START)
    mp.setattr(rc, "TEST_END", TEST_END)
    mp.setattr(importlib.metadata, "packages_distributions", installed)   # the same answer, looked up once


@functools.cache
def installed():
    """Which distribution installs each import name. Nothing is installed during the tests, so one lookup serves
    every fingerprint: uncached it takes about a second, and the stage fingerprints hundreds of times."""
    return REAL_DISTRIBUTIONS()


def build(root, freeze=True):
    """Session 2 on November-December 2023, the nine members validated once on December, then the freeze, by
    clarification 9 (STAGE = "freeze"). freeze=False stops before it, as a rehearsal before the freeze finds the
    contest."""
    with pytest.MonkeyPatch.context() as mp:
        world(mp, root)
        with mp.context() as m:   # Session 2 on its own days; its scores need a year before 2023, so skip them
            m.setattr(rs, "year_days", lambda year: SESSION2_DAYS)
            m.setattr(rs, "score_year", lambda *args: None)
            rs.main()
        for members in ("v1_point", LADDER, ["qra_v1", "qgbm_v1"], "cqr_v1"):
            mp.setattr(rc, "MEMBER", members)
            rc.main()
        if freeze:
            mp.setattr(rc, "STAGE", "freeze")
            rc.main()
        con = contest.connect(rs.DB_PATH)
        try:
            # the marker: Session 2's rows within the validation days now differ from the contest's
            con.execute("UPDATE forecasts SET forecast_mw = forecast_mw + ? WHERE model IN ('gbm_v1', 'neso') "
                        "AND settlement_date >= ?", (MARK_MW, VALIDATION_DAYS[0].isoformat()))
            con.commit()
        finally:
            con.close()


@pytest.fixture(scope="module")
def frozen_world(tmp_path_factory):
    root = tmp_path_factory.mktemp("frozen")
    build(root)
    return root / "data"


@pytest.fixture
def frozen(frozen_world, tmp_path, monkeypatch):
    """A fresh copy of the frozen, never-scored contest, with the world's settings."""
    shutil.copytree(frozen_world, tmp_path / "data")
    world(monkeypatch, tmp_path)
    return monkeypatch


@pytest.fixture(scope="module")
def tested(frozen_world, tmp_path_factory):
    """The test stage, run once on a copy of the frozen world, with spies on what the members were given."""
    root = tmp_path_factory.mktemp("tested")
    shutil.copytree(frozen_world, root / "data")
    seen = {"points": {}, "cqr": []}
    real = SimpleNamespace(dress=ladder.dress, qra=qra.forecast, cqr=cqr.forecast)

    def dress(name, points, *args, **kwargs):
        seen["points"][name] = points.copy()
        return real.dress(name, points, *args, **kwargs)

    def qra_forecast(name, points, *args, **kwargs):
        seen["points"][name] = points.copy()
        return real.qra(name, points, *args, **kwargs)

    def cqr_forecast(name, base, panel, days, *args, **kwargs):
        rows, path = real.cqr(name, base, panel, days, *args, **kwargs)
        seen["cqr"].append(dict(base=base, panel=panel, days=[pd.Timestamp(d) for d in days], rows=rows, path=path))
        return rows, path

    with pytest.MonkeyPatch.context() as mp:
        world(mp, root)
        mp.setattr(ladder, "dress", dress)
        mp.setattr(qra, "forecast", qra_forecast)
        mp.setattr(cqr, "forecast", cqr_forecast)
        seen["scoring"] = spy_on_scoring(mp)
        mp.setattr(rc, "STAGE", "test")   # the switch Norman sets in January
        rc.main()
    return root, seen


def spy_on_scoring(mp):
    """Record every call to a public function of calibration.py and score.py: scores, errors, coverage."""
    calls = []
    for module in (calibration, score):
        for name, fn in vars(module).items():
            if callable(fn) and not name.startswith("_") and getattr(fn, "__module__", None) == module.__name__:
                def spy(*args, _fn=fn, _name=f"{module.__name__}.{name}", **kwargs):
                    calls.append(_name)
                    return _fn(*args, **kwargs)
                mp.setattr(module, name, spy)
    return calls


def read(db, **kwargs):
    con = contest.connect(db)
    try:
        return contest.record(con, rc.CONTEST), contest.read_quantiles(con, rc.CONTEST, **kwargs)
    finally:
        con.close()


def counts(db):
    """(scored mark, test-period forecast rows, test-period outturn rows) in the store."""
    con = contest.connect(db)
    try:
        scored = con.execute("SELECT scored_utc FROM contests WHERE contest = ?", (rc.CONTEST,)).fetchone()[0]
        rows = con.execute("SELECT COUNT(*) FROM quantile_forecasts WHERE contest = ? AND settlement_date >= ?",
                           (rc.CONTEST, TEST_START.isoformat())).fetchone()[0]
        outturn = con.execute("SELECT COUNT(*) FROM outturn WHERE settlement_date >= ?",
                              (TEST_START.isoformat(),)).fetchone()[0]
        return scored, rows, outturn
    finally:
        con.close()


# --- the run itself ---

def test_the_test_stores_all_nine_members_in_one_run(tested):
    root, _ = tested
    rec, q = read(root / "data" / "session2.db", start=TEST_START, end=TEST_END)
    runs = rec["runs"]
    assert rec["scored_utc"] is not None
    assert sorted(runs.loc[runs["stage"] == "test", "model"]) == sorted(NINE)
    assert q.groupby("model").size().to_dict() == {m: len(TEST_DAYS) * 48 for m in NINE}   # every period, every member
    assert q["actual"].notna().all()                       # the outturn was stored, after the forecasts
    levels = rec["levels"]
    assert (np.diff(q[levels].to_numpy(), axis=1) >= 0).all()
    con = contest.connect(root / "data" / "session2.db")
    configs = dict(con.execute("SELECT model, config FROM contest_runs WHERE contest = ? AND stage = 'test'",
                               (rc.CONTEST,)).fetchall())
    con.close()
    assert all(json.loads(configs[m]) == json.loads(rec["members"][m]) for m in NINE)   # the frozen configs, exactly


def test_windows_read_session2_then_the_validation_rows_then_the_runs_own(tested):
    """Clarifications 8 and 16: before the validation days, Session 2's stored forecasts; within them, this
    contest's validation rows (not Session 2's marked ones); within the test period, the test run's own."""
    root, seen = tested
    con = contest.connect(root / "data" / "session2.db")
    try:
        session2 = {kind: rc._stored(con, model, pd.Timestamp("2022-01-01"), pd.Timestamp(VALIDATION_DAYS[0]) - pd.Timedelta(days=1))
                    for kind, (_, model) in rc.POINT_MEMBERS.items()}
        mine = {kind: rc._as_points(contest.read_quantiles(con, rc.CONTEST, models=[member]))
                for kind, (member, _) in rc.POINT_MEMBERS.items()}   # validation and test rows, as stored
    finally:
        con.close()

    def expected(kind, oldest):
        rows = pd.concat([session2[kind], mine[kind]], ignore_index=True)
        rows = rows[rows["settlement_date"].between(pd.Timestamp(oldest), pd.Timestamp(TEST_END))]
        return rows.sort_values(KEYS).reset_index(drop=True)

    def given(name):
        return seen["points"][name].sort_values(KEYS).reset_index(drop=True)

    pool_start, window_start = ladder.window(TEST_START)[0], qra.window(TEST_START)[0]
    for name, kind, oldest in [("dressed_v1", "v1", pool_start), ("dressed_neso", "neso", pool_start),
                               ("qra_v1", "v1", window_start)]:
        pd.testing.assert_frame_equal(given(name), expected(kind, oldest), check_dtype=False, check_exact=True)
    assert given("qra_v1")["settlement_date"].min() == pd.Timestamp(SESSION2_DAYS[0])   # Session 2's oldest day


def test_cqr_replays_its_validation_run_then_carries_aci_into_the_test(tested):
    root, seen = tested
    replay, run = seen["cqr"]                                   # two cqr runs: the replay, then the continuous one
    assert replay["days"] == [pd.Timestamp(d) for d in VALIDATION_DAYS]
    assert run["days"] == [pd.Timestamp(d) for d in VALIDATION_DAYS + TEST_DAYS]
    rec, q = read(root / "data" / "session2.db")
    levels, first = rec["levels"], pd.Timestamp(TEST_START)
    mine = q[q["model"] == "cqr_v1"]
    validation, test = mine[mine["settlement_date"] < first], mine[mine["settlement_date"] >= first]
    rows = run["rows"]
    assert rc._differences(validation, replay["rows"]) == ""                         # the replay matched...
    assert rc._differences(validation, rows[rows["settlement_date"] < first]) == ""  # ...and so does the long run
    assert rc._differences(test, rows[rows["settlement_date"] >= first]) == ""       # which gave the stored test rows

    qgbm_test = q[(q["model"] == "qgbm_v1") & (q["settlement_date"] >= first)].sort_values(KEYS)
    base_test = run["base"][run["base"]["settlement_date"] >= first].sort_values(KEYS)
    assert np.array_equal(base_test[levels].to_numpy(), qgbm_test[levels].to_numpy())   # the run's own base rows

    alpha = run["path"].set_index("settlement_date").loc[first]
    assert any(alpha[u] != 2 * u for u, _ in cqr.pairs(levels))   # 1 January starts from December's α...
    restart, _ = cqr.forecast("cqr_v1", run["base"], run["panel"], TEST_DAYS, levels, [], rc.ATTEMPTS["cqr_v1"])
    assert rc._differences(test, restart) != ""                    # ...so a restart at nominal gives other rows


def test_the_run_computes_no_score_error_or_coverage(tested):
    """Clarification 16b: nothing in calibration.py or score.py runs during the test, before or after its save."""
    _, seen = tested
    assert seen["scoring"] == []


def test_what_the_run_shows_and_logs_has_known_shapes(tested):
    """Every line shown before the save is one check_stopped_run vouches for, and so is every line logged, except
    those that follow from graded errors: they come last, because they joined the log after the save."""
    root, _ = tested
    stem = rc.numbered_log(1, root / "data")
    shown = stem.with_suffix(".txt").read_text(encoding="utf-8").splitlines()
    saved = next(i for i, line in enumerate(shown) if line.startswith(rc.SAVED))
    assert [line for line in shown[:saved] if not any(p.fullmatch(line) for p in rc.SAFE_SHOWN)] == []
    log = pd.read_csv(stem.with_suffix(".csv"), dtype=str, keep_default_na=False)
    marked = log["message"].str.contains("|".join(rc.HELD_BACK))
    held = marked & (log["date"] >= TEST_START.isoformat())
    assert held.any() and held.iloc[-int(held.sum()):].all()        # α and the slopes, after everything else
    vouched = [any(s.fullmatch(st) and m.fullmatch(msg) for s, m in rc.SAFE_LOGGED)
               for st, msg in zip(log["stage"], log["message"])]
    assert (pd.Series(vouched) | marked).all()


def test_a_save_that_fails_leaves_nothing_seen(frozen):
    """Clarification 16b at its hardest: every member ran on the test period, then the save failed. The record
    holds no line that follows from graded errors, and the check vouches for all of it."""
    def disk_full(*args, **kwargs):
        raise OSError("disk full")
    frozen.setattr(contest, "save_test", disk_full)
    with pytest.raises(OSError, match="disk full"):
        rc.run_test()
    assert counts(rs.DB_PATH) == (None, 0, 0)
    log = pd.read_csv(rc.numbered_log(1).with_suffix(".csv"), dtype=str, keep_default_na=False)
    late = log["date"] >= TEST_START.isoformat()
    assert late.any()                                                # the members logged on the test period...
    assert not log.loc[late, "message"].str.contains("|".join(rc.HELD_BACK)).any()   # ...but nothing held back
    assert rc.check_stopped_run(1) == ("OSError: disk full", [])


def test_every_test_run_keeps_its_own_record(frozen):
    """Clarification 16b: a second run never overwrites the first's record."""
    def drifted(con):
        raise ValueError("changed since these members' validation runs: planted")
    frozen.setattr(rc, "_today", lambda: TEST_END)                  # run 1: too early
    with pytest.raises(ValueError, match="scored from"):
        rc.run_test()
    frozen.setattr(rc, "_today", lambda: TEST_END + timedelta(days=30))
    frozen.setattr(rc, "refuse_drift", drifted)                      # run 2: drift
    with pytest.raises(ValueError, match="planted"):
        rc.run_test()
    reason, unvouched = rc.check_stopped_run(1)
    assert reason.startswith("ValueError: the test period is scored from 2024-01-22") and unvouched == []
    assert rc.check_stopped_run(2) == ("ValueError: changed since these members' validation runs: planted", [])


def test_the_stopped_run_check_flags_what_a_run_should_not_have_shown(tmp_path, monkeypatch):
    monkeypatch.setattr(rc, "TEST_START", TEST_START)
    stem = rc.numbered_log(1, tmp_path)
    shown = ["loading data from the cache...", "  INDO 2024-01", "qra_v1 on the test period:",
             "  qra_v1: 0.50% of rows had crossed quantiles and were sorted",
             "  qra_v1 CRPS 812.3 MW so far",                                   # a score: no known shape
             "", "stopped: RuntimeError: boom"]
    stem.with_suffix(".txt").write_text("\n".join(shown), encoding="utf-8")
    pd.DataFrame([
        {"date": "2023-12-01", "stage": "cqr_v1", "message": "ACI α by pair: 0.05 0.1000"},   # validation: fine
        {"date": "2024-01-01", "stage": "cqr_v1", "message": "ACI α by pair: 0.05 0.0900"},   # test period: never
        {"date": "2024-01-02", "stage": "refit",
         "message": "gbm_v1: fitted at 2024-01-01 09:30Z on 5000 rows, newest 2023-12-30 23:30Z"},
        {"date": "2024-01-03", "stage": "dressed_v1", "message": "coverage so far 87%"},        # no known shape
    ]).to_csv(stem.with_suffix(".csv"), index=False)
    assert rc.check_stopped_run(1, tmp_path) == ("RuntimeError: boom", [
        "shown:   qra_v1 CRPS 812.3 MW so far",
        "logged before the save, should have waited: 2024-01-01 cqr_v1: ACI α by pair: 0.05 0.0900",
        "logged: 2024-01-03 dressed_v1: coverage so far 87%"])
    stem.with_suffix(".txt").write_text(f"{rc.SAVED}: 10 rows for 9 members.", encoding="utf-8")
    with pytest.raises(ValueError, match="got past its save"):
        rc.check_stopped_run(1, tmp_path)


def test_a_second_test_run_is_refused_before_any_work(tested, tmp_path, monkeypatch):
    root, _ = tested
    shutil.copytree(root / "data", tmp_path / "data")
    world(monkeypatch, tmp_path)
    monkeypatch.setattr(loaders, "load_indo", explode)
    monkeypatch.setattr(cqr, "forecast", explode)
    with pytest.raises(ValueError, match="was scored at"):
        rc.run_test()
    assert rc.SAVED in rc.numbered_log(1).with_suffix(".txt").read_text(encoding="utf-8")   # the test's own record
    assert rc.check_stopped_run(2)[0].startswith("ValueError: contest 'demand_q1' was scored at")


# --- refusals, from the frozen world ---

def test_a_replay_that_differs_stops_the_test_before_any_test_period_data(frozen):
    ends = []
    real = SimpleNamespace(indo=loaders.load_indo, weather=loaders.load_weather, ndf=loaders.load_ndf)

    def indo(start, end, *args, **kwargs):
        ends.append(pd.Timestamp(end))
        return real.indo(start, end, *args, **kwargs)

    def wx(kind, start, end, *args, **kwargs):
        ends.append(pd.Timestamp(end))
        return real.weather(kind, start, end, *args, **kwargs)

    def ndf(start, end, *args, **kwargs):
        ends.append(pd.Timestamp(end))
        return real.ndf(start, end, *args, **kwargs)

    real_cqr = cqr.forecast

    def a_hair_off(*args, **kwargs):
        rows, path = real_cqr(*args, **kwargs)
        rows.loc[rows.index[-1], 0.95] += 1e-6                 # one quantile, a millionth of a MW
        return rows, path

    for name, fn in [("load_indo", indo), ("load_weather", wx), ("load_ndf", ndf)]:
        frozen.setattr(loaders, name, fn)
    frozen.setattr(cqr, "forecast", a_hair_off)
    with pytest.raises(ValueError, match=r"doesn't give back its stored rows: 1 of [\d,]+ rows differ"):
        rc.run_test()
    assert ends and max(ends) < pd.Timestamp(TEST_START)       # nothing from the test period was read
    assert counts(rs.DB_PATH) == (None, 0, 0)
    reason, unvouched = rc.check_stopped_run(1)
    assert reason.startswith("ValueError: the replay of cqr_v1's validation run") and unvouched == []


def test_a_continuous_run_that_drifts_from_the_replay_stops_the_test(frozen):
    """Clarification 13: the long run's validation days must give back the replay's rows, which matched the store."""
    real_cqr, calls = cqr.forecast, []

    def drifts(*args, **kwargs):
        rows, path = real_cqr(*args, **kwargs)
        calls.append(len(rows))
        if len(calls) == 2:                                     # the continuous run, not the replay
            december = rows.index[rows["settlement_date"] < pd.Timestamp(TEST_START)]
            rows.loc[december[-1], 0.95] += 1e-6
        return rows, path

    frozen.setattr(cqr, "forecast", drifts)
    with pytest.raises(ValueError, match=r"continuous run's validation days differ from the replay's: 1 of [\d,]+ rows"):
        rc.run_test()
    assert len(calls) == 2
    assert counts(rs.DB_PATH) == (None, 0, 0)
    reason, unvouched = rc.check_stopped_run(1)                   # ACI's test-period α never reached the log
    assert reason.startswith("ValueError: the continuous run's validation days differ") and unvouched == []


def test_a_member_that_fails_leaves_nothing_stored(frozen):
    def boom(*args, **kwargs):
        raise RuntimeError("neso_point failed")
    frozen.setattr(ladder, "neso_point", boom)                   # the second member, after v1 has run
    with pytest.raises(RuntimeError, match="neso_point failed"):
        rc.run_test()
    assert counts(rs.DB_PATH) == (None, 0, 0)                   # no rows, no scored mark, no test-period outturn
    assert rc.check_stopped_run(1) == ("RuntimeError: neso_point failed", [])


def test_the_test_waits_a_week_after_its_period(frozen):
    frozen.setattr(rc, "_today", lambda: TEST_END + timedelta(days=7))
    frozen.setattr(loaders, "load_indo", explode)
    frozen.setattr(cqr, "forecast", explode)
    with pytest.raises(ValueError, match="scored from 2024-01-22"):
        rc.run_test()


def test_the_scoring_date_is_8_january_2027():
    with pytest.raises(ValueError, match="scored from 2027-01-08"):
        rc.check_scoring_date(date(2027, 1, 7))
    rc.check_scoring_date(date(2027, 1, 8))


def test_an_unregistered_store_has_nothing_to_test(tmp_path, monkeypatch):
    world(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="isn't registered"):
        rc.run_test()
    con = contest.connect(rs.DB_PATH)
    assert con.execute("SELECT COUNT(*) FROM contests").fetchone()[0] == 0   # and the test didn't register it
    con.close()


# --- the order and the members ---

def dummy(name, levels):
    frame = pd.DataFrame({"model": name, "issue_time": pd.Timestamp("2025-02-28 09:30", tz="UTC"),
                          "settlement_date": pd.Timestamp("2025-03-01"), "settlement_period": [1, 2]})
    return pd.concat([frame, pd.DataFrame(np.full((2, len(levels)), 30_000.0), columns=levels)], axis=1)


def validated(names):
    con = contest.connect(":memory:")
    contest.register(con, rc.CONTEST, rc.TARGET, rc.LEVELS, 2025, "2026-01-01", "2026-12-31")
    levels = contest.canonical_levels(rc.LEVELS)
    for name in names:
        contest.save_validation(con, rc.CONTEST, name, {"version": name}, dummy(name, levels))
    return con


def test_the_test_needs_exactly_one_frozen_member_per_family():
    con = validated(NINE + ["qgbm_v1b"])
    with pytest.raises(ValueError, match="isn't frozen"):
        rc.frozen_members(con)
    contest.freeze(con, rc.CONTEST, [m for m in NINE if m != "clim"] + ["qgbm_v1b"])
    with pytest.raises(ValueError, match=r"missing \['clim'\], twice \{'qgbm_v1': \['qgbm_v1', 'qgbm_v1b'\]\}"):
        rc.frozen_members(con)
    con.close()


def test_frozen_members_come_in_the_test_order():
    con = validated(NINE[::-1])
    contest.freeze(con, rc.CONTEST, NINE[::-1])
    assert rc.frozen_members(con) == NINE
    con.close()


def test_each_member_runs_after_what_it_reads():
    order = list(rc.TEST_ORDER)
    assert sorted(order) == sorted(rc.BUDGET)                    # the nine families, once each
    assert order.index("v1_point") < min(order.index("dressed_v1"), order.index("qra_v1"))
    assert order.index("neso_point") < order.index("dressed_neso")
    assert order.index("qgbm_v1") < order.index("cqr_v1")
    assert set(rc.TEST_BUILDERS) == set(order)
    assert rc.STAGE == "validation"                              # the test is switched on by hand, once


def test_an_unknown_stage_is_refused(monkeypatch):
    monkeypatch.setattr(rc, "STAGE", "tset")
    with pytest.raises(ValueError, match="STAGE is 'validation', 'freeze', 'test' or 'score'"):
        rc.main()


# --- the freeze (STAGE = "freeze": Spec.md section 2, step 5; clarification 9) ---

def test_the_freeze_takes_each_familys_attempt_and_records_why(frozen_world):
    con = contest.connect(frozen_world / "session2.db")
    try:
        rec = contest.record(con, rc.CONTEST)
        validation = contest.read_quantiles(con, rc.CONTEST, end=VALIDATION_DAYS[-1])
    finally:
        con.close()
    assert sorted(rec["members"]) == sorted(NINE)
    table = pd.read_csv(frozen_world / "results" / f"{rc.CONTEST}_freeze.csv", keep_default_na=False,
                        na_values=[""]).set_index("member")                   # "n/a" stays a word
    assert table["frozen"].all() and sorted(table.index) == sorted(NINE)
    assert set(table.loc[["v1_point", "neso_point"], "gate"]) == {"n/a"}           # a point forecast has no gate
    assert set(table.drop(["v1_point", "neso_point"])["gate"]) <= {"pass", "fail"}
    levels = rec["levels"]
    for m in NINE:                                                                 # clarification 9's numbers
        frame = validation[validation["model"] == m]
        assert table.loc[m, "crps_mw"] == pytest.approx(calibration.summary(frame, levels)["crps_mw"], rel=1e-12)
        if table.loc[m, "gate"] != "n/a":
            g = calibration.gate(frame, levels)
            assert table.loc[m, "gate"] == ("pass" if g["passed"] else "fail")
            assert table.loc[m, "worst_miss_points"] == pytest.approx(calibration.worst_miss(g))


def test_clarification_9_picks_the_lowest_crps_that_passes_then_the_smallest_miss():
    t = pd.DataFrame([{"member": "qra_v1", "order": 0, "crps_mw": 780.0, "gate": "fail", "worst_miss_points": 3.0},
                      {"member": "qra_v1b", "order": 1, "crps_mw": 790.0, "gate": "pass", "worst_miss_points": 0.0},
                      {"member": "qra_v1c", "order": 2, "crps_mw": 785.0, "gate": "pass", "worst_miss_points": 0.0}])
    assert rc.choose(t) == "qra_v1c"                                     # the lowest CRPS among those that pass
    none_pass = t.assign(gate="fail", worst_miss_points=[3.0, 1.5, 1.5])
    assert rc.choose(none_pass) == "qra_v1c"                             # the smallest worst miss, then the CRPS
    assert rc.choose(none_pass.assign(crps_mw=785.0)) == "qra_v1b"       # then the earlier attempt
    assert rc.choose(t.assign(crps_mw=785.0)) == "qra_v1b"               # passing ties go to the earlier too
    assert rc.choose(t.iloc[[0]]) == "qra_v1"                            # a family's only attempt, pass or fail
    point = pd.DataFrame([{"member": "v1_point", "order": 0, "crps_mw": 1049.0, "gate": "n/a",
                           "worst_miss_points": np.nan}])
    assert rc.choose(point) == "v1_point"


def test_a_contest_freezes_once(frozen):
    frozen.setattr(rc, "STAGE", "freeze")
    frozen.setattr(rc, "attempt_table", explode)                         # refused before any scoring
    with pytest.raises(ValueError, match="froze at"):
        rc.main()


def registered(names):
    """A store registered as the synthetic world's, with a dummy validation attempt for each name."""
    rs.DATA.mkdir(parents=True, exist_ok=True)
    con = contest.connect(rs.DB_PATH)
    contest.register(con, rc.CONTEST, rc.TARGET, rc.LEVELS, 2023, TEST_START.isoformat(), TEST_END.isoformat())
    levels = contest.canonical_levels(rc.LEVELS)
    for name in names:
        rows = dummy(name, levels).assign(settlement_date=pd.Timestamp(VALIDATION_DAYS[0]),
                                          issue_time=pd.Timestamp("2023-11-30 09:30", tz="UTC"))
        contest.save_validation(con, rc.CONTEST, name, {"version": name}, rows)
    return con


def test_the_freeze_needs_an_attempt_in_every_family(tmp_path, monkeypatch):
    world(monkeypatch, tmp_path)
    registered([m for m in NINE if m != "clim"]).close()
    monkeypatch.setattr(rc, "STAGE", "freeze")
    monkeypatch.setattr(rc, "attempt_table", explode)                    # refused before any scoring
    with pytest.raises(ValueError, match=r"no validation attempt for \['clim'\]"):
        rc.main()


def test_the_freeze_keeps_cqrs_base(tmp_path, monkeypatch):
    """Clarification 7: if clarification 9 picked a qgbm attempt other than cqr's base, nothing is frozen."""
    world(monkeypatch, tmp_path)
    registered(NINE + ["qgbm_v1b"]).close()
    table = pd.DataFrame([{"family": rc.family(m), "member": m, "order": i, "crps_mw": 500.0 if m == "qgbm_v1b" else 800.0,
                           "gate": "pass", "worst_miss_points": 0.0, "ungraded": 0}
                          for i, m in enumerate(NINE + ["qgbm_v1b"])])
    monkeypatch.setattr(rc, "attempt_table", lambda con, members: table)
    monkeypatch.setattr(rc, "STAGE", "freeze")
    with pytest.raises(ValueError, match="clarification 9 picks qgbm_v1b, but cqr_v1 is built on qgbm_v1"):
        rc.main()
    con = contest.connect(rs.DB_PATH)
    assert contest.record(con, rc.CONTEST)["frozen_utc"] is None
    con.close()


# --- the score (STAGE = "score": Spec.md section 6; clarifications 14 and 15) ---

@pytest.fixture(scope="module")
def scored(tested, tmp_path_factory):
    """The score, run once on a copy of the tested world, and the store's contents before and after."""
    root = tmp_path_factory.mktemp("scored")
    shutil.copytree(tested[0] / "data", root / "data")
    with pytest.MonkeyPatch.context() as mp:
        world(mp, root)
        before = stored(rs.DB_PATH)
        mp.setattr(rc, "STAGE", "score")
        tables, verdict = rc.main()
        after = stored(rs.DB_PATH)
    return root, tables, verdict, before, after


def stored(db):
    con = contest.connect(db)
    try:
        return {table: con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                for table in ("contests", "contest_members", "contest_runs", "quantile_forecasts", "outturn")}, \
            contest.record(con, rc.CONTEST)["scored_utc"]
    finally:
        con.close()


def test_the_score_follows_section_6_and_changes_nothing_stored(scored):
    root, tables, verdict, before, after = scored
    assert before == after                                              # read-only: it can run again
    primary = tables["primary"]
    assert list(primary["contestant"]) == ["qra_v1", "qgbm_v1", "cqr_v1"]
    expected = calibration.holm(primary["p"].to_numpy())
    assert np.allclose(primary["p_holm"], expected)
    winners = primary.loc[primary["win"], "contestant"].tolist()
    assert verdict == (outcome.NULL_RESULT if not winners else f"{', '.join(winners)} beat"
                       f"{'s' if len(winners) == 1 else ''} dressed_v1")
    assert sorted(tables["headline"]["member"]) == sorted(NINE)
    assert set(tables["gates"]["member"]) == set(NINE) - {"v1_point", "neso_point"}
    for name, table in tables.items():
        assert (root / "data" / "results" / f"{rc.CONTEST}_test_{name}.csv").exists(), name


def test_the_score_reads_the_test_period_and_shows_n_a_for_the_point_references(scored):
    root, tables, *_ = scored
    con = contest.connect(root / "data" / "session2.db")
    try:
        test = contest.read_quantiles(con, rc.CONTEST, start=TEST_START, end=TEST_END)
        validation = contest.read_quantiles(con, rc.CONTEST, start=VALIDATION_DAYS[0], end=VALIDATION_DAYS[-1])
    finally:
        con.close()
    levels = contest.canonical_levels(rc.LEVELS)
    head = tables["headline"].set_index("member")
    for m in NINE:
        assert head.loc[m, "crps_mw"] == pytest.approx(
            calibration.summary(test[test["model"] == m], levels)["crps_mw"], rel=1e-12)
    counts = tables["month_counts"].set_index("member")
    assert (counts.loc[["v1_point", "neso_point"], "checks"] == 0).all()   # clarification 14: n/a
    assert (counts.drop(["v1_point", "neso_point"])["checks"] == 2).all()  # one month, two intervals
    assert head.loc[["v1_point", "neso_point"], "coverage_90%"].isna().all()
    points = tables["point_references"].set_index("member")                # each period from its own rows
    later = tables["month_counts_validation"].set_index("member")
    for m in NINE:
        rows = {"test": test[test["model"] == m], "validation": validation[validation["model"] == m]}
        if m in ("v1_point", "neso_point"):
            for period, frame in rows.items():
                assert points.loc[m, f"mae_{period}_mw"] == pytest.approx(
                    calibration.summary(frame, levels)["crps_mw"], rel=1e-12)
        else:
            for period, table in (("test", counts), ("validation", later)):
                expected = calibration.chance_count(calibration.month_bands(rows[period], levels))
                assert table.loc[m, "outside"] == expected["outside"], (m, period)
                assert table.loc[m, "p_at_least"] == pytest.approx(expected["p_at_least"]), (m, period)


def test_the_support_check_trains_on_the_rows_v1_fitted_on(scored):
    """Clarification 15: at the test period's refit, the training rows are exactly the rows v1 was fitted on."""
    root, tables, *_ = scored
    log = pd.read_csv(rc.numbered_log(1, root / "data").with_suffix(".csv"), dtype=str, keep_default_na=False)
    fitted = log[(log["stage"] == "refit") & log["message"].str.startswith("gbm_v1: fitted")
                 & (log["date"] == TEST_START.isoformat())]["message"].str.extract(r"on (\d+) rows")[0].astype(int)
    flags = tables["support_flags"]
    assert len(fitted) == 1 and set(flags["training_rows"] + flags["training_left_out"]) == {fitted.iloc[0]}
    assert len(flags) == len(TEST_DAYS) * 48                             # every test period has its drivers here
    split = tables["support"].groupby("member")["periods"].sum()
    assert (split == len(flags)).all()                                   # in plus out: every checked period


def test_the_support_check_reads_the_forecast_weather_and_refits_each_month(scored):
    """Clarification 15: a test period's drivers are the forecasts v1 used at τ, never the reanalysis, and each
    month is checked against the rows of its own refit."""
    root, tables, *_ = scored
    with pytest.MonkeyPatch.context() as mp:
        world(mp, root)
        first = date(2023, 12, 25)                                       # two months, so two refits
        days = list(pd.date_range(first, TEST_END).date)
        outturn = rc.Inputs(days, []).outturn
        wx_act = loaders.load_weather("reanalysis", rs.HISTORY_START, TEST_END, [], rs.DATA)
        wx_fc = loaders.load_weather("forecast", first, TEST_END, [], rs.DATA)
        in_test = wx_act.index >= pd.Timestamp(TEST_START.isoformat(), tz="UTC")
        hot = wx_act.assign(temp=np.where(in_test, wx_act["temp"] + 30, wx_act["temp"]))   # 30 °C on the test days
        flags = support.flags(outturn, hot, wx_fc, days, rs.TRAIN_START, [])
        hot_forecast = support.flags(outturn, wx_act, wx_fc.assign(temp=wx_fc["temp"] + 30), days, rs.TRAIN_START, [])
    january = flags[flags["settlement_date"] >= pd.Timestamp(TEST_START)].reset_index(drop=True)
    pd.testing.assert_frame_equal(january, tables["support_flags"])     # the reanalysis there changes nothing
    december = flags[flags["settlement_date"] < pd.Timestamp(TEST_START)]
    assert december["training_rows"].nunique() == january["training_rows"].nunique() == 1
    assert december["training_rows"].iloc[0] < january["training_rows"].iloc[0]   # December's refit saw less
    assert hot_forecast["out_of_support"].all()                          # the forecasts are what's checked


def test_the_printed_score_shows_the_overall_checks_beside_each_count(scored, capsys):
    """Clarification 14: a member's two overall checks are shown beside its count of month checks, not counted;
    a point forecast shows n/a."""
    root, tables, verdict, *_ = scored
    with pytest.MonkeyPatch.context() as mp:
        world(mp, root)
        rc.print_score(tables, verdict, support.counts(tables["support_flags"]), pd.Series(1, index=NINE))
    lines = capsys.readouterr().out.splitlines()
    first = lines.index("6. Month checks outside their bands, against chance (clarification 14)") + 1
    bands = tables["month_bands"]
    for line in lines[first:first + len(NINE)]:
        member = line.split()[0]
        if member in ("v1_point", "neso_point"):
            assert line.endswith("n/a: no interval to check")
            continue
        overall = bands[(bands["member"] == member) & (bands["scope"] == "overall")].set_index("nominal")
        shown = line.split(" | overall, not counted: ")[1].split(", ")
        assert [s.split()[:2] for s in shown] == [[f"{c:.0%}", f"{overall.loc[c, 'coverage']:.1%}"] for c in (0.5, 0.9)]
        assert [s.split()[-1] for s in shown] == ["outside" if overall.loc[c, "outside"] else "inside" for c in (0.5, 0.9)]
    assert sorted(line.split()[0] for line in lines[first:first + len(NINE)]) == sorted(NINE)


def test_the_score_waits_for_the_test(frozen):
    frozen.setattr(rc, "STAGE", "score")
    with pytest.raises(ValueError, match="test hasn't run: there is nothing to score"):
        rc.main()
