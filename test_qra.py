"""qra_v1: the regression it fits, the data it may see, and what it hands the store."""
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm
from sklearn.exceptions import ConvergenceWarning

import gbtime
import qra

LEVELS = [0.1, 0.5, 0.9]
SLOPES = [0.9, 1.0, 1.1, 1.2, 0.95, 1.05]   # one per 4-hour block
NOISE_MW = 300.0
FAST = {**qra.SETTINGS, "window_days": 30, "min_block_rows": 50}   # the window's logic, on fewer days


def world(start, end, seed=0):
    """A panel and v1-like points where INDO = 500 + slope(block) × v1 + N(0, 300²), published an hour after."""
    rng = np.random.default_rng(seed)
    grid = gbtime.sp_grid(start, end)
    x = 30_000 + 5_000 * np.sin(grid["tod"].to_numpy() / 48 * 2 * np.pi) + rng.normal(0, 2_000, len(grid))
    slope = np.array(SLOPES)[qra.block(grid["tod"])]
    panel = grid.assign(demand_mw=500 + slope * x + rng.normal(0, NOISE_MW, len(grid)),
                        publish_time=grid["start_utc"] + pd.Timedelta(hours=1))
    points = grid[qra.KEYS].assign(forecast_mw=x)
    return panel, points


def run(panel, points, days, settings=FAST, levels=LEVELS):
    log = []
    return qra.forecast("qra_v1", points, panel, pd.DatetimeIndex(days), levels, log, settings), log


def test_the_registered_settings():
    s = qra.SETTINGS
    assert (s["window_days"], s["newest_lag_days"], s["block_hours"], s["refit"]) == (365, 2, 4, "monthly")
    assert (s["alpha"], s["solver"], s["fit_intercept"]) == (0.0, "highs", True)   # scikit-learn's default alpha is 1.0
    assert qra.n_blocks() == 6


def test_blocks_are_four_hours_of_the_local_day():
    assert qra.block([0, 7, 8, 15, 40, 47]).tolist() == [0, 0, 1, 1, 5, 5]


def test_the_window_is_the_365_days_graded_by_tau():
    oldest, newest = qra.window("2025-01-01")
    assert (oldest, newest) == (pd.Timestamp("2024-01-01"), pd.Timestamp("2024-12-30"))   # 2024 is a leap year
    assert (newest - oldest).days + 1 == 365


def test_fit_recovers_a_known_line_at_every_level():
    rng = np.random.default_rng(1)
    x = rng.uniform(20_000, 40_000, 3_000)
    y = 500 + 1.1 * x + rng.normal(0, NOISE_MW, x.size)
    coef = qra.fit(x, y, LEVELS)
    assert np.allclose(coef[:, 1], 1.1, atol=0.02)
    at_mid = coef[:, 0] + coef[:, 1] * 30_000
    assert np.allclose(at_mid, 500 + 33_000 + norm.ppf(LEVELS) * NOISE_MW, atol=40)


def test_fit_has_no_penalty():
    """On unit-scale data scikit-learn's default L1 penalty would shrink the slope towards 0."""
    rng = np.random.default_rng(2)
    x = rng.uniform(0, 1, 500)
    coef = qra.fit(x, 2 * x + rng.normal(0, 0.01, x.size), [0.5])
    assert coef[0, 1] == pytest.approx(2, abs=0.02)


def test_a_failed_solve_raises_instead_of_warning(monkeypatch):
    class Failing:
        def __init__(self, **kwargs):
            pass

        def fit(self, x, y):
            warnings.warn("did not succeed", ConvergenceWarning)

    monkeypatch.setattr(qra, "QuantileRegressor", Failing)
    with pytest.raises(ConvergenceWarning):
        qra.fit([1.0, 2.0], [1.0, 2.0], [0.5])


def test_each_block_gets_its_own_slope():
    panel, points = world("2024-11-01", "2025-01-03")
    q, log = run(panel, points, ["2025-01-02"])
    target = q.merge(points, on=qra.KEYS).merge(panel[qra.KEYS + ["tod"]], on=qra.KEYS)
    truth = 500 + np.array(SLOPES)[qra.block(target["tod"])] * target["forecast_mw"]
    assert (target[0.5] - truth).abs().max() < 250          # every block's median line, not one shared line
    slopes = [float(s) for s in log[0]["message"].rsplit("block ", 1)[1].split(", ")]
    assert np.allclose(slopes, SLOPES, atol=0.03)


def test_rows_are_issued_at_tau_and_every_period_with_a_v1_forecast_is_forecast():
    panel, points = world("2024-11-01", "2025-01-03")
    q, _ = run(panel, points, ["2025-01-02", "2025-01-03"])
    assert len(q) == 96 and set(q["model"]) == {"qra_v1"}
    assert (q["issue_time"] == q["settlement_date"].map(gbtime.issue_times(["2025-01-02", "2025-01-03"]))).all()
    assert list(q.columns) == ["issue_time", "settlement_date", "settlement_period", "model", *LEVELS]


def corrupt(panel, day, publish_late=False):
    """Day's outturns made wild: if the fit sees them, its coefficients move."""
    on = panel["settlement_date"] == pd.Timestamp(day)
    panel = panel.copy()
    panel.loc[on, "demand_mw"] = panel.loc[on, "demand_mw"] * 3
    if publish_late:
        panel.loc[on, "publish_time"] = pd.Timestamp("2030-01-01", tz="UTC")
    return panel


def test_the_fit_sees_exactly_the_window_published_by_the_refit_tau():
    """For a fit made for 1 January with a 30-day window: D-31 to D-2, 1 to 30 December 2024."""
    panel, points = world("2024-11-01", "2025-01-03")
    days = ["2025-01-01", "2025-01-02"]
    base, _ = run(panel, points, days)

    def same(p, as_=base):
        return run(p, points, days)[0][LEVELS].equals(as_[LEVELS])

    late = panel.copy()
    late.loc[late["settlement_date"] == pd.Timestamp("2024-12-30"), "publish_time"] = pd.Timestamp("2030-01-01", tz="UTC")
    without_late_day, _ = run(late, points, days)

    assert same(corrupt(panel, "2024-11-30"))                     # D-32: one day too old
    assert same(corrupt(panel, "2024-12-31"))                     # D-1: not graded by τ
    assert same(corrupt(panel, "2025-01-01"))                     # the month's own days never train its fit
    assert not same(late)                                         # a day published after τ drops out...
    assert same(corrupt(panel, "2024-12-30", publish_late=True), without_late_day)   # ...whatever it says
    assert not same(corrupt(panel, "2024-12-01"))                 # D-31: the oldest day in
    assert not same(corrupt(panel, "2024-12-30"))                 # D-2: the newest day in


def test_one_fit_per_month_made_at_the_first_days_tau():
    panel, points = world("2024-11-01", "2025-02-03")
    days = ["2025-01-30", "2025-01-31", "2025-02-01", "2025-02-02"]
    q, log = run(panel, points, days)
    refits = [e for e in log if e["stage"] == "refit"]
    assert [e["date"] for e in refits] == ["2025-01-30", "2025-02-01"]
    taus = gbtime.issue_times(days)
    assert f"fitted at {taus.iloc[0]:%Y-%m-%d %H:%M}Z" in refits[0]["message"]
    assert f"fitted at {taus.iloc[2]:%Y-%m-%d %H:%M}Z" in refits[1]["message"]
    # the same fit all month: a corrupted day after the month's first fit can't reach its second day
    late = run(corrupt(panel, "2025-01-29"), points, days)[0]   # graded by τ of 31 January, not of 30 January
    january = q["settlement_date"] < pd.Timestamp("2025-02-01")
    assert late.loc[january, LEVELS].equals(q.loc[january, LEVELS])


def test_crossed_rows_are_sorted_and_the_share_logged(monkeypatch):
    monkeypatch.setattr(qra, "fit", lambda x, y, levels, settings: np.array([[300.0, 1.0], [0.0, 1.0], [-300.0, 1.0]]))
    panel, points = world("2024-11-01", "2025-01-03")
    q, log = run(panel, points, ["2025-01-02"])
    assert (np.diff(q[LEVELS].to_numpy(), axis=1) >= 0).all()
    assert any(e["message"] == "rows sorted before storing: 100.00% had crossed" for e in log)


def test_a_period_without_a_v1_forecast_is_skipped_and_logged():
    panel, points = world("2024-11-01", "2025-01-03")
    gone = (points["settlement_date"] == pd.Timestamp("2025-01-02")) & points["settlement_period"].isin([5, 6])
    points.loc[gone, "forecast_mw"] = np.nan
    q, log = run(panel, points, ["2025-01-02"])
    assert len(q) == 46 and not q["settlement_period"].isin([5, 6]).any()
    assert any("SPs [5, 6]" in e["message"] for e in log)


def test_too_little_history_stops_the_run():
    panel, points = world("2024-12-27", "2025-01-03")
    with pytest.raises(ValueError, match="fewer than 50 training rows"):
        run(panel, points, ["2025-01-02"])


def test_a_clock_change_day_is_blocked_by_local_clock_time():
    """30 March 2025 has 46 periods: from 01:00 GMT the SP number runs two ahead of clock time."""
    panel, points = world("2025-02-01", "2025-03-31")
    q, _ = run(panel, points, ["2025-03-30"])
    target = q.merge(points, on=qra.KEYS).merge(panel[qra.KEYS + ["tod"]], on=qra.KEYS)
    assert len(target) == 46
    truth = 500 + np.array(SLOPES)[qra.block(target["tod"])] * target["forecast_mw"]
    assert (target[0.5] - truth).abs().max() < 250
