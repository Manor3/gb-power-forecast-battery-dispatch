"""The contest script, offline: Session 2's synthetic fetchers, a real Session 2 run as the reference.

Checks the protocol around every run: registration, the reproduction gate, code drift, the
trial budget, and that refusals happen before any work.

The fixture warms the cache before the reference run, as in real use. The last test runs the
reference on freshly fetched data instead: the cache must give back the same floats, bit for
bit, or LightGBM grows different trees and the gate fails.
"""
from datetime import date
import json

import numpy as np
import pandas as pd
import pytest

import backtest
import contest
import cqr
import elexon
import gbm
import loaders
import qgbm
import qra
import run_contest as rc
import run_session2 as rs
import store
import weather
from test_run_session2 import fake_indo, fake_ndf, fake_sites


DAYS = {2023: list(pd.date_range("2023-11-01", "2023-12-31").date),   # Session 2's history run
        2024: list(pd.date_range("2024-01-01", "2024-01-14").date)}   # the contest's validation days


def explode(*args, **kwargs):
    raise AssertionError("did work it should have refused before")


def session2_world(tmp_path, monkeypatch):
    """Session 2's offline world: synthetic fetchers and two weeks of January 2024."""
    monkeypatch.setattr(rs, "DATA", tmp_path / "data")
    monkeypatch.setattr(rs, "DB_PATH", tmp_path / "data" / "session2.db")
    monkeypatch.setattr(rs, "RESULTS", tmp_path / "data" / "results")
    monkeypatch.setattr(rs, "TRAIN_START", date(2023, 9, 15))
    monkeypatch.setattr(rs, "HISTORY_START", date(2023, 8, 15))
    monkeypatch.setattr(rs, "YEAR", 2024)
    monkeypatch.setattr(rs, "year_days", lambda year: DAYS[year])
    monkeypatch.setattr(elexon, "fetch_indo", fake_indo)
    monkeypatch.setattr(weather, "fetch_sites", fake_sites)
    monkeypatch.setattr(elexon, "fetch_ndf_vintages", fake_ndf)
    for key, value in dict(n_estimators=100, learning_rate=0.1, min_child_samples=50).items():
        monkeypatch.setitem(gbm.PARAMS, key, value)
    monkeypatch.setattr(rc, "VALIDATION_YEAR", 2024)
    monkeypatch.setattr(rc, "TEST_START", date(2025, 1, 1))
    monkeypatch.setattr(rc, "TEST_END", date(2025, 12, 31))
    monkeypatch.setattr(rc, "MEMBER", "v1_point")


def warm_cache():
    days = rs.year_days(2024)
    for load, args in [(loaders.load_indo, (rs.HISTORY_START, days[-1])),
                       (loaders.load_weather, ("reanalysis", rs.HISTORY_START, days[-1])),
                       (loaders.load_weather, ("forecast", days[0], days[-1])),
                       (loaders.load_ndf, (days[0], days[-1]))]:
        load(*args, [], rs.DATA)


@pytest.fixture
def offline(tmp_path, monkeypatch):
    """The cache warmed first, then Session 2's gbm_v1 stored as the reference, read from that cache."""
    session2_world(tmp_path, monkeypatch)
    warm_cache()
    rs.main()
    return monkeypatch


def record():
    con = contest.connect(rs.DB_PATH)
    try:
        return contest.record(con, rc.CONTEST), contest.read_quantiles(con, rc.CONTEST)
    finally:
        con.close()


def test_first_run_registers_reproduces_and_stores_v1_point(offline, capsys):
    rc.main()
    out = capsys.readouterr().out
    assert "registered demand_q1: 19 levels, validation 2024, test 2025-01-01 to 2025-12-31" in out
    assert "gap +0.00 MW" in out and "PASS" in out
    rec, quantiles = record()
    assert rec["runs"][["model", "stage"]].values.tolist() == [["v1_point", "validation"]]
    levels = rec["levels"]
    assert (quantiles[levels].nunique(axis=1) == 1).all()   # a point forecast: one value at every level
    con = store.connect(rs.DB_PATH)
    stored = con.execute("SELECT COUNT(*) FROM forecasts WHERE model = 'gbm_v1'").fetchone()[0]
    con.close()
    assert len(quantiles) == stored


def test_a_second_attempt_is_refused_before_any_work(offline):
    rc.main()
    offline.setattr(backtest, "run_backtest", explode)
    with pytest.raises(ValueError, match="used its 1 validation attempt"):
        rc.main()


def test_the_registration_never_drifts(offline):
    rc.main()
    offline.setattr(rc, "LEVELS", [0.1 * k for k in range(1, 10)])
    with pytest.raises(ValueError, match="registered with different levels"):
        rc.main()


def test_a_failed_reproduction_stores_nothing(offline):
    con = store.connect(rs.DB_PATH)
    con.execute("UPDATE forecasts SET forecast_mw = forecast_mw + 500 WHERE model = 'gbm_v1'")
    con.commit()
    con.close()
    with pytest.raises(ValueError, match="did not reproduce"):
        rc.main()
    rec, _ = record()
    assert rec["runs"].empty   # registered, but no attempt used


def test_code_drift_stops_the_next_run(offline):
    rc.main()
    real = store.blob_id
    offline.setattr(store, "blob_id", lambda path: "edited" if path.name == "backtest.py" else real(path))
    con = contest.connect(rs.DB_PATH)
    assert rc.code_drift(con) == [("v1_point", "backtest.py")]
    con.close()
    with pytest.raises(ValueError, match="v1_point: backtest.py"):
        rc.main()


def test_a_library_upgrade_counts_as_drift(offline):
    rc.main()
    real = rc.importlib.metadata.version
    offline.setattr(rc.importlib.metadata, "version", lambda p: "99.0" if p == "lightgbm" else real(p))
    con = contest.connect(rs.DB_PATH)
    assert any(what.startswith("lightgbm") for _, what in rc.code_drift(con))
    con.close()


def renamed_numpy(monkeypatch, installed):
    """numpy as if it were sklearn: imported as numpy, installed as the distribution num-py."""
    meta = rc.importlib.metadata
    real_version, real_map = meta.version, meta.packages_distributions
    def version(dist):
        if dist == "numpy":
            raise meta.PackageNotFoundError(dist)
        return installed if dist == "num-py" else real_version(dist)
    monkeypatch.setattr(meta, "version", version)
    monkeypatch.setattr(meta, "packages_distributions", lambda: {**real_map(), "numpy": ["num-py"]})


def test_drift_looks_libraries_up_by_import_name_as_the_fingerprint_does(offline):
    rc.main()
    stored_numpy = rc.importlib.metadata.version("numpy")
    con = contest.connect(rs.DB_PATH)
    with offline.context() as m:   # same version under another distribution name: no drift
        renamed_numpy(m, stored_numpy)
        assert rc.code_drift(con) == []
    with offline.context() as m:   # that distribution upgraded: drift, named by import name
        renamed_numpy(m, "99.0")
        assert rc.code_drift(con) == [("v1_point", f"numpy {stored_numpy} -> 99.0")]
    con.close()


def test_members_not_built_yet_are_refused_before_any_work(offline):
    offline.setattr(rc, "MEMBERS", {k: v for k, v in rc.MEMBERS.items() if k != "cqr_v1"})
    offline.setattr(rc, "MEMBER", "cqr_v1")
    offline.setattr(backtest, "run_backtest", explode)
    with pytest.raises(ValueError, match="isn't built yet"):
        rc.main()


def test_the_trial_budget_counts_attempts_by_family():
    con = contest.connect(":memory:")
    contest.register(con, rc.CONTEST, rc.TARGET, rc.LEVELS, 2025, "2026-01-01", "2026-12-31")
    levels = contest.canonical_levels(rc.LEVELS)
    for name in ("qgbm_v1", "qgbm_v1b", "qgbm_v1c"):
        frame = pd.DataFrame({"model": name, "issue_time": pd.Timestamp("2025-02-28 09:30", tz="UTC"),
                              "settlement_date": pd.Timestamp("2025-03-01"), "settlement_period": [1, 2]})
        frame = pd.concat([frame, pd.DataFrame(np.full((2, len(levels)), 30_000.0), columns=levels)], axis=1)
        contest.save_validation(con, rc.CONTEST, name, {"version": name}, frame)
    with pytest.raises(ValueError, match="used its 3 validation attempt"):
        rc.check_budget(con, "qgbm_v1d")
    rc.check_budget(con, "qra_v1")   # another family still has its budget
    assert rc.family("qgbm_v1b") == "qgbm_v1" and rc.family("dressed_v1") == "dressed_v1"
    with pytest.raises(ValueError, match="no family"):
        rc.family("mystery")
    con.close()


def test_the_lock_covers_the_loaders_but_not_the_run_scripts():
    code = rc.member_config("v1_point")["code"]
    assert {"backtest.py", "loaders.py", "gbm.py", "pit.py"} <= set(code)
    assert "run_contest.py" not in code and "run_session2.py" not in code


def test_a_reference_built_from_fetched_data_reproduces_from_the_cache(tmp_path, monkeypatch, capsys):
    # Synthetic floats carry 17 significant digits. If the cache dropped one, LightGBM would grow
    # different trees from the re-read data and this gate would fail.
    session2_world(tmp_path, monkeypatch)
    rs.main()
    rc.main()
    assert "gap +0.00 MW" in capsys.readouterr().out.replace("gap -0.00", "gap +0.00")


@pytest.fixture
def with_history(tmp_path, monkeypatch):
    """Session 2 run on November-December 2023 as well, so the pools have history before 2024.

    The synthetic weather-forecast archive normally starts on 3 January 2024; here it starts
    early, so v1 has forecasts in the pool's days too.
    """
    import test_run_session2
    session2_world(tmp_path, monkeypatch)
    monkeypatch.setattr(test_run_session2, "FORECAST_ARCHIVE_START", pd.Timestamp("2023-08-01", tz="UTC"))
    monkeypatch.setattr(rs, "YEAR", 2023)
    with monkeypatch.context() as m:   # only the stored forecasts are needed: 2023 precedes Session 2's MASE scale
        m.setattr(rs, "score_year", lambda *args: None)
        rs.main()
    monkeypatch.setattr(rs, "YEAR", 2024)
    rs.main()
    rc.main()                               # v1_point first, as in real use
    return monkeypatch


LADDER = ["neso_point", "clim", "dressed_naive", "dressed_v1", "dressed_neso"]


def test_the_ladder_runs_after_v1_point_and_every_member_is_stored(with_history, capsys):
    with_history.setattr(rc, "MEMBER", LADDER)
    rc.main()
    out = capsys.readouterr().out
    assert "Validation attempts used:" in out and all(f"{m} 1/1" in out for m in LADDER)
    assert "coverage 50%" in out                       # the spread members report calibration
    rec, quantiles = record()
    assert sorted(rec["runs"]["model"]) == sorted(["v1_point", *LADDER])
    levels = rec["levels"]
    by_member = {m: quantiles[quantiles["model"] == m] for m in LADDER}
    assert all(len(f) == 14 * 48 for f in by_member.values())   # every period of the two weeks
    assert all((f[levels].diff(axis=1).iloc[:, 1:] >= 0).all().all() for f in by_member.values())
    assert (by_member["neso_point"][levels].nunique(axis=1) == 1).all()
    assert (by_member["dressed_v1"][levels].nunique(axis=1) == len(levels)).all()   # a real spread


def test_neso_point_is_session2s_neso_and_dressed_v1_centres_on_v1(with_history):
    with_history.setattr(rc, "MEMBER", LADDER)
    rc.main()
    con = contest.connect(rs.DB_PATH)
    q = contest.read_quantiles(con, rc.CONTEST)
    neso = store.read_scored(con, ["neso", "gbm_v1"], date(2024, 1, 1), date(2024, 1, 14))
    con.close()
    keys = ["settlement_date", "settlement_period"]

    def median_of(member):
        return q[q["model"] == member][keys + [0.5]].rename(columns={0.5: member})

    assert np.allclose(median_of("neso_point").merge(neso, on=keys).eval("neso_point - neso"), 0)
    both = median_of("dressed_v1").merge(median_of("v1_point"), on=keys)
    gaps = both["dressed_v1"] - both["v1_point"]
    assert np.isfinite(gaps).all() and gaps.abs().max() < 5_000   # a shift by the errors' median, not a new forecast


def test_every_members_config_is_still_the_one_it_ran_with(with_history):
    with_history.setattr(rc, "MEMBER", LADDER)
    rc.main()
    con = contest.connect(rs.DB_PATH)
    stored = dict(con.execute("SELECT model, config FROM contest_runs WHERE contest = ? AND stage = 'validation'",
                              (rc.CONTEST,)).fetchall())
    con.close()
    assert sorted(stored) == sorted(["v1_point", *LADDER])
    assert {m: store.config_diff(c, rc.member_config(m)) for m, c in stored.items()} == {m: [] for m in stored}
    assert all(set(json.loads(c)["packages"]) == {"holidays", "lightgbm", "numpy", "pandas"}   # import names
               for c in stored.values())


def test_ladder_members_lock_ladder_py_and_their_rules():
    config = rc.member_config("dressed_v1")
    assert "ladder.py" in config["code"] and config["ladder"]["window_days"] == 56
    assert "v1" in config and "v1" not in rc.member_config("dressed_naive")


def test_qra_v1_runs_on_v1s_stored_history_and_locks_its_code(with_history, capsys):
    with_history.setattr(rc, "MEMBER", ["qra_v1"])
    seen, real = {}, qra.forecast
    def spy(name, points, *args, **kwargs):
        seen["oldest"] = points["settlement_date"].min()
        return real(name, points, *args, **kwargs)
    with_history.setattr(qra, "forecast", spy)
    rc.main()
    assert "had crossed quantiles" in capsys.readouterr().out
    assert seen["oldest"] == pd.Timestamp("2023-11-01")   # all of the stored v1 history, not just the ladder's 56 days
    rec, quantiles = record()
    q = quantiles[quantiles["model"] == "qra_v1"]
    assert len(q) == 14 * 48                                    # every period of the two weeks
    keys = ["settlement_date", "settlement_period"]
    median = {m: quantiles[quantiles["model"] == m][keys + [0.5]].rename(columns={0.5: m}) for m in ("qra_v1", "v1_point")}
    both = median["qra_v1"].merge(median["v1_point"], on=keys)   # renamed first: merge suffixes turn 0.5 into "0.5_x"
    assert (both["qra_v1"] - both["v1_point"]).abs().median() < 2_000   # a line through v1, not a new forecast
    con = contest.connect(rs.DB_PATH)
    stored = dict(con.execute("SELECT model, config FROM contest_runs WHERE contest = ?", (rc.CONTEST,)).fetchall())
    assert rc.code_drift(con) == []
    con.close()
    config = json.loads(stored["qra_v1"])
    assert {"qra.py", "rearrange.py", "backtest.py"} <= set(config["code"]) and "ladder.py" not in config["code"]
    assert {"sklearn", "scipy"} <= set(config["packages"])      # the solver's library too
    assert config["qra"] == qra.SETTINGS and config["v1"]["version"] == "v1"
    assert store.config_diff(stored["v1_point"], rc.member_config("v1_point")) == []


def test_a_new_qra_attempt_brings_its_own_settings(monkeypatch):
    with pytest.raises(ValueError, match="no settings in ATTEMPTS"):
        rc.member_config("qra_v1b")
    first = rc.member_config("qra_v1")
    monkeypatch.setitem(rc.ATTEMPTS, "qra_v1b", {**qra.SETTINGS, "window_days": 730})
    second = rc.member_config("qra_v1b")
    assert second["qra"]["window_days"] == 730 and second["code"] == first["code"]
    assert rc.member_config("qra_v1") == first                   # an attempt never moves an earlier one's config


def test_qgbm_v1_runs_v1s_loop_with_quantile_loss_and_locks_its_code(with_history, capsys):
    with_history.setattr(rc, "MEMBER", "qgbm_v1")
    seen, real = {}, qgbm.forecast
    def spy(name, outturn, wx_act, wx_fc, days, train_start, *args, **kwargs):
        seen["train_start"] = train_start
        return real(name, outturn, wx_act, wx_fc, days, train_start, *args, **kwargs)
    with_history.setattr(qgbm, "forecast", spy)
    rc.main()
    assert seen["train_start"] == rs.TRAIN_START                  # v1's expanding window, from v1's start
    assert "had crossed quantiles" in capsys.readouterr().out
    rec, quantiles = record()
    q = quantiles[quantiles["model"] == "qgbm_v1"]
    assert len(q) == 14 * 48
    levels = rec["levels"]
    assert (q[levels[-1]] - q[levels[0]]).median() > 0           # a spread, sorted
    con = contest.connect(rs.DB_PATH)
    stored = dict(con.execute("SELECT model, config FROM contest_runs WHERE contest = ?", (rc.CONTEST,)).fetchall())
    assert rc.code_drift(con) == []
    con.close()
    config = json.loads(stored["qgbm_v1"])
    assert {"qgbm.py", "rearrange.py", "backtest.py", "gbm.py"} <= set(config["code"]) and "qra.py" not in config["code"]
    assert "lightgbm" in config["packages"] and "sklearn" not in config["packages"]
    assert config["qgbm"] == qgbm.SETTINGS and config["v1"]["params"]["objective"] == "regression"
    assert store.config_diff(stored["v1_point"], rc.member_config("v1_point")) == []


def test_cqr_v1_runs_on_its_stored_base_after_a_warm_up_and_closes_qgbm(with_history, capsys):
    with_history.setattr(rc, "MEMBER", "qgbm_v1")
    rc.main()
    seen, real = {}, cqr.forecast
    def spy(name, base, *args, **kwargs):
        seen["base"] = base
        return real(name, base, *args, **kwargs)
    with_history.setattr(cqr, "forecast", spy)
    with_history.setattr(rc, "MEMBER", "cqr_v1")
    rc.main()
    out = capsys.readouterr().out
    assert "warm-up: backtesting qgbm_v1 on 2023-11-01 to 2023-12-31" in out and "ACI α on the last day" in out
    rec, quantiles = record()
    levels, keys = rec["levels"], ["settlement_date", "settlement_period"]
    q, g = (quantiles[quantiles["model"] == m] for m in ("cqr_v1", "qgbm_v1"))
    assert len(q) == 14 * 48
    base = seen["base"]                                          # the warm-up first, then exactly the stored base
    assert base["settlement_date"].min() == pd.Timestamp("2023-11-01")
    within = base[base["settlement_date"] >= pd.Timestamp("2024-01-01")].sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(within[keys + levels], g[keys + levels].sort_values(keys).reset_index(drop=True),
                                  check_dtype=False, check_exact=True)   # the same floats; key dtypes may widen
    con = contest.connect(rs.DB_PATH)
    config = json.loads(con.execute("SELECT config FROM contest_runs WHERE contest = ? AND model = 'cqr_v1'",
                                    (rc.CONTEST,)).fetchone()[0])
    assert rc.code_drift(con) == []
    con.close()
    assert {"cqr.py", "qgbm.py", "rearrange.py"} <= set(config["code"])
    assert config["cqr"]["base"] == "qgbm_v1" and config["qgbm"] == qgbm.SETTINGS and config["cqr"]["gamma"] == 0.005
    with_history.setitem(rc.ATTEMPTS, "qgbm_v1b", qgbm.SETTINGS)   # clarification 7: the qgbm family is closed now
    with_history.setattr(rc, "MEMBER", "qgbm_v1b")
    with_history.setattr(qgbm, "forecast", explode)
    with pytest.raises(ValueError, match="qgbm family closed when cqr_v1 ran"):
        rc.main()


def test_cqr_without_its_base_is_refused_before_any_work(offline):
    offline.setattr(rc, "MEMBER", "cqr_v1")
    offline.setattr(qgbm, "forecast", explode)
    offline.setattr(cqr, "forecast", explode)
    with pytest.raises(ValueError, match="base qgbm_v1 hasn't run on validation"):
        rc.main()


def test_the_warm_up_is_the_two_whole_months_before():
    days = rc.warm_up_days(date(2025, 1, 1))
    assert (days[0], days[-1], len(days)) == (pd.Timestamp("2024-11-01"), pd.Timestamp("2024-12-31"), 61)
    assert days[0] <= cqr.window("2025-01-01")[0]                # it covers the first day's whole pool
