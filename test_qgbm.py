"""qgbm_v1: it is v1's loop (the reproduction test), with quantile loss as the one change."""
from datetime import date

import numpy as np
import pandas as pd
import pytest

import backtest
import gbm
import gbtime
import qgbm
import synthetic

FAST = dict(gbm.PARAMS, n_estimators=150, learning_rate=0.1, min_child_samples=50)   # as test_backtest.py
TEST_DAYS = pd.date_range("2024-01-01", "2024-02-29").date                         # two refits
TRAIN_START = date(2023, 9, 15)
LEVELS = [0.1, 0.5, 0.9]


@pytest.fixture(scope="module")
def world():
    return synthetic.make(date(2023, 9, 1), date(2024, 2, 29))


def run(d, params_at, levels=LEVELS, days=TEST_DAYS, wx_fc=None):
    log = []
    q = qgbm.forecast("qgbm_v1", d.outturn, d.wx_act, d.wx_fc if wx_fc is None else wx_fc, days, TRAIN_START,
                      levels, log, params_at=params_at)
    return q, log


def fast_quantile(u):
    return {**FAST, "objective": "quantile", "alpha": float(u)}


@pytest.fixture(scope="module")
def quantiles(world):
    return run(world, fast_quantile)


def test_with_v1s_params_the_loop_reproduces_v1_exactly(world):
    """The proof that qgbm's loop is v1's: same rows, same issue times, the same floats."""
    forecasts, _, _ = backtest.run_backtest(world.outturn, world.wx_act, world.wx_fc, world.ndf, TEST_DAYS,
                                            TRAIN_START, "v1", params=FAST, diagnostic=False)
    v1 = forecasts[forecasts["model"] == "gbm_v1"].sort_values(qgbm.KEYS).reset_index(drop=True)
    q, _ = run(world, lambda u: FAST)
    q = q.sort_values(qgbm.KEYS).reset_index(drop=True)
    assert q[qgbm.KEYS].equals(v1[qgbm.KEYS])
    assert (q["issue_time"] == v1["issue_time"]).all()
    for u in LEVELS:
        assert np.array_equal(q[u].to_numpy(), v1["forecast_mw"].to_numpy())   # exact, not close


def test_the_one_change_is_quantile_loss_at_u():
    p = qgbm.quantile_params(0.25)
    assert (p["objective"], p["alpha"]) == ("quantile", 0.25)
    assert {k: v for k, v in p.items() if k not in ("objective", "alpha")} == \
        {k: v for k, v in gbm.PARAMS.items() if k != "objective"}
    assert gbm.PARAMS["objective"] == "regression"   # v1's own params are left alone


def test_each_level_gets_its_own_quantile(quantiles, world):
    """Out of sample the levels spread and rank in order. Their coverage isn't asserted: quantile
    boosting fits its training residuals too tightly and comes out overconfident, which is what
    cqr_v1 is for (on this synthetic world the 80% interval covers about half)."""
    q, _ = quantiles
    v = q[LEVELS].to_numpy()
    assert (np.diff(v, axis=1) >= 0).all()
    assert np.median(v[:, 2] - v[:, 0]) > 500                 # a real spread, not one model copied 3 times
    y = q.merge(world.outturn[qgbm.KEYS + ["demand_mw"]], on=qgbm.KEYS)
    below = [(y["demand_mw"] < y[u]).mean() for u in LEVELS]
    assert below[0] < below[1] < below[2]


def test_quantile_params_fit_the_u_quantile_in_sample(world):
    """On its own training rows a model fitted with quantile_params(u) is exceeded a share 1 - u."""
    panel = backtest.build_panel(world.outturn, world.outturn["settlement_date"].min(), pd.Timestamp("2023-12-31"))
    X, _, _, _ = backtest.features(panel, world.wx_act, world.wx_fc)
    y = panel["demand_mw"] - panel["naive"]
    rows = (panel["settlement_date"] >= pd.Timestamp(TRAIN_START)) & y.notna()
    for u in LEVELS:
        model = gbm.fit(X.loc[rows, gbm.FEATURE_SETS["v1"]], y[rows],
                        {**qgbm.quantile_params(u), **{k: FAST[k] for k in ("n_estimators", "learning_rate", "min_child_samples")}})
        hit = (y[rows].to_numpy() <= model.predict(X.loc[rows, gbm.FEATURE_SETS["v1"]])).mean()
        assert hit == pytest.approx(u, abs=0.03)


def test_rows_are_issued_at_tau_one_per_period(quantiles):
    q, _ = quantiles
    taus = gbtime.issue_times(TEST_DAYS)
    assert (q["issue_time"] == q["settlement_date"].map(taus)).all()
    assert not q.duplicated(qgbm.KEYS).any() and set(q["model"]) == {"qgbm_v1"}
    assert list(q.columns) == ["issue_time", "settlement_date", "settlement_period", "model", *LEVELS]


def test_one_refit_a_month_with_a_model_per_level(quantiles):
    _, log = quantiles
    refits = [e for e in log if e["stage"] == "refit"]
    assert [e["date"] for e in refits] == ["2024-01-01", "2024-02-01"]
    assert all(e["message"].startswith("qgbm_v1: 3 models fitted at") for e in refits)


def test_crossed_rows_are_sorted_and_the_share_logged(world):
    q, log = run(world, lambda u: fast_quantile(1 - u), days=TEST_DAYS[:3])   # levels fitted upside down
    assert (np.diff(q[LEVELS].to_numpy(), axis=1) >= 0).all()
    share = next(e["message"] for e in log if e["message"].startswith("rows sorted"))
    assert float(share.split(": ")[1].split("%")[0]) > 90


def test_a_period_without_point_in_time_weather_gets_no_row(world):
    day = pd.Timestamp("2024-01-10")
    grid = gbtime.sp_grid(day, day)
    gone = pd.DatetimeIndex(grid.loc[grid["settlement_period"].isin([20, 21]), "start_utc"]).as_unit("ns")
    wx_fc = world.wx_fc.copy()
    wx_fc.loc[wx_fc.index.isin(gone), "temp"] = np.nan
    q, log = run(world, fast_quantile, days=[day.date()], wx_fc=wx_fc)
    assert len(q) == 46 and not q["settlement_period"].isin([20, 21]).any()
    assert any("no point-in-time weather for SPs [20, 21]" in e["message"] for e in log)


def test_the_runner_gets_quantile_loss_without_asking():
    """run_contest calls forecast() without params_at, so the default must be the quantile one."""
    import inspect
    assert inspect.signature(qgbm.forecast).parameters["params_at"].default is qgbm.quantile_params
