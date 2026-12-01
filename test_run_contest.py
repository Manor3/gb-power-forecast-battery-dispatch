"""The contest script, offline: Session 2's synthetic fetchers, a real Session 2 run as the reference.

Checks the protocol around every run: registration, the reproduction gate, code drift, the
trial budget, and that refusals happen before any work.

The fixture warms the cache before the reference run, as in real use. The last test runs the
reference on freshly fetched data instead: the cache must give back the same floats, bit for
bit, or LightGBM grows different trees and the gate fails.
"""
from datetime import date

import numpy as np
import pandas as pd
import pytest

import backtest
import contest
import elexon
import gbm
import loaders
import run_contest as rc
import run_session2 as rs
import store
import weather
from test_run_session2 import fake_indo, fake_ndf, fake_sites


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
    monkeypatch.setattr(rs, "year_days", lambda year: list(pd.date_range("2024-01-01", "2024-01-14").date))
    monkeypatch.setattr(elexon, "fetch_indo", fake_indo)
    monkeypatch.setattr(weather, "fetch_sites", fake_sites)
    monkeypatch.setattr(elexon, "fetch_ndf_vintages", fake_ndf)
    for key, value in dict(n_estimators=100, learning_rate=0.1, min_child_samples=50).items():
        monkeypatch.setitem(gbm.PARAMS, key, value)
    monkeypatch.setattr(rc, "VALIDATION_YEAR", 2024)
    monkeypatch.setattr(rc, "TEST_START", date(2025, 1, 1))
    monkeypatch.setattr(rc, "TEST_END", date(2025, 12, 31))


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


def test_members_not_built_yet_are_refused_before_any_work(offline):
    offline.setattr(rc, "MEMBER", "qgbm_v1")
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
