"""The ladder's rules, each pinned exactly: the window, the clock, the publish filter, day types."""
import numpy as np
import pandas as pd
import pytest

import contest
import gbtime
import ladder

LEVELS = contest.canonical_levels(np.arange(1, 20) / 20)
TARGET = pd.Timestamp("2025-03-15")   # no clock change anywhere in its window


def panel(start, end, demand):
    """A build_panel-shaped frame: every real period, demand from a function of the grid."""
    g = gbtime.sp_grid(start, end)
    return g.assign(demand_mw=demand(g), publish_time=g["start_utc"] + pd.Timedelta(minutes=45))


def points(p, error):
    """Point forecasts whose error (actual minus forecast) is the given function of the panel."""
    return p[["settlement_date", "settlement_period"]].assign(forecast_mw=p["demand_mw"] - error(p))


def ordinal(p):
    return (p["settlement_date"] - pd.Timestamp("2025-01-01")).dt.days.astype(float)


def row(frame, day, sp):
    r = frame[(frame["settlement_date"] == day) & (frame["settlement_period"] == sp)]
    assert len(r) == 1
    return r.iloc[0]


# --- the pool ---

def test_the_pool_is_exactly_days_d57_to_d2():
    p = panel("2025-01-01", TARGET, lambda g: np.full(len(g), 30_000.0))
    f = ladder.dress("d", points(p, ordinal), p, [TARGET], LEVELS, [])
    i = ordinal(pd.DataFrame({"settlement_date": [TARGET]}))[0]
    expected = np.quantile(np.repeat(np.arange(i - 57, i - 1), 5), LEVELS)   # D-57 .. D-2, five clock times each
    r = row(f, TARGET, 20)
    point = 30_000.0 - i
    np.testing.assert_allclose(r[LEVELS].to_numpy(dtype=float), point + expected)


def test_one_hour_either_side_wraps_round_midnight():
    p = panel("2025-01-01", TARGET, lambda g: np.full(len(g), 30_000.0))
    f = ladder.dress("d", points(p, lambda g: g["tod"].astype(float)), p, [TARGET], LEVELS, [])
    for sp, tods in [(1, [46, 47, 0, 1, 2]), (24, [21, 22, 23, 24, 25]), (48, [45, 46, 47, 0, 1])]:
        r = row(f, TARGET, sp)
        tod = sp - 1
        expected = (30_000.0 - tod) + np.quantile(np.repeat(tods, 56), LEVELS)
        np.testing.assert_allclose(r[LEVELS].to_numpy(dtype=float), expected)


def test_an_outturn_published_after_tau_stays_out_of_the_pool():
    p = panel("2025-01-01", TARGET, lambda g: np.full(len(g), 30_000.0))
    late = p["settlement_date"].between(TARGET - pd.Timedelta(days=20), TARGET - pd.Timedelta(days=3))
    p.loc[late, "publish_time"] = gbtime.issue_time(TARGET) + pd.Timedelta(minutes=1)   # revised after τ
    err = np.where(late, 1e6, 0.0)   # 18 of the 56 days: if they got in, the top quantiles would show it
    f = ladder.dress("d", points(p, lambda g: err), p, [TARGET], LEVELS, [])
    assert row(f, TARGET, 20)[LEVELS].max() == 30_000.0


def test_a_thin_pool_gives_no_forecast_and_says_so():
    p = panel(TARGET - pd.Timedelta(days=12), TARGET, lambda g: np.full(len(g), 30_000.0))
    log = []
    f = ladder.dress("d", points(p, lambda g: 0.0), p, [TARGET], LEVELS, log)
    assert f.empty and "fewer than 100 errors" in log[0]["message"]


def test_a_missing_point_forecast_is_logged_not_filled():
    p = panel("2025-01-01", TARGET, lambda g: np.full(len(g), 30_000.0))
    pts = points(p, lambda g: 0.0)
    pts.loc[(pts["settlement_date"] == TARGET) & (pts["settlement_period"] == 7), "forecast_mw"] = np.nan
    log = []
    f = ladder.dress("d", pts, p, [TARGET], LEVELS, log)
    assert 7 not in set(f["settlement_period"]) and len(f) == 47
    assert any("SPs [7]: no point forecast" in e["message"] for e in log)


def test_dressed_rows_are_issued_at_tau_and_rise_with_the_level():
    p = panel("2025-01-01", TARGET, lambda g: np.full(len(g), 30_000.0))
    rng = np.random.default_rng(0)
    f = ladder.dress("d", points(p, lambda g: rng.normal(0, 500, len(g))), p, [TARGET], LEVELS, [])
    assert (f["issue_time"] == gbtime.issue_time(TARGET)).all() and len(f) == 48
    assert (np.diff(f[LEVELS].to_numpy(dtype=float), axis=1) >= 0).all()


def test_a_clock_change_day_is_dressed_by_clock_time():
    spring = pd.Timestamp("2025-03-30")   # 46 periods: 01:00 to 02:00 doesn't happen
    p = panel("2025-01-01", spring, lambda g: np.full(len(g), 30_000.0))
    f = ladder.dress("d", points(p, lambda g: g["tod"].astype(float)), p, [spring], LEVELS, [])
    assert len(f) == 46
    sp3 = row(f, spring, 3)   # starts at 02:00 BST (tod 4), so its pool is 01:00 to 03:00 by the clock
    np.testing.assert_allclose(sp3[0.5] - (30_000.0 - 4), np.quantile(np.repeat([2, 3, 4, 5, 6], 56), 0.5), atol=1e-9)


def test_quantiles_are_numpys_linear_interpolation():
    assert ladder.quantiles(np.arange(100), [0.05])[0] == pytest.approx(4.95)   # type 7; type 1 would give 4


# --- climatology ---

def kind_coded(g):
    """1,000 + tod on weekdays; 2,000 + tod on weekends, bank holidays and the Christmas period."""
    weekend_like = np.isin(gbtime.day_type(g["settlement_date"]), ["weekend", "bank_holiday", "christmas"])
    return np.where(weekend_like, 2_000.0, 1_000.0) + g["tod"]


@pytest.mark.parametrize("day, base", [
    ("2025-03-12", 1_000.0),   # a Wednesday
    ("2025-03-15", 2_000.0),   # a Saturday
    ("2025-05-05", 2_000.0),   # Early May bank holiday, a Monday
    ("2025-12-25", 2_000.0),   # Christmas Day, a Thursday
])
def test_climatology_matches_the_kind_of_day_and_the_exact_half_hour(day, base):
    day = pd.Timestamp(day)
    p = panel(day - pd.Timedelta(days=70), day, kind_coded)
    f = ladder.climatology("clim", p, [day], LEVELS, [])
    for sp in (1, 20, 40):
        values = row(f, day, sp)[LEVELS].to_numpy(dtype=float)
        np.testing.assert_allclose(values, base + (sp - 1))   # one value: same kind, same half-hour only


def test_climatology_needs_ten_past_values():
    day = pd.Timestamp("2025-03-15")   # a Saturday: only a few weekend days in a short history
    p = panel(day - pd.Timedelta(days=20), day, kind_coded)
    log = []
    assert ladder.climatology("clim", p, [day], LEVELS, log).empty
    assert "fewer than 10 past values" in log[0]["message"]


def test_climatology_leaves_out_outturns_published_after_tau():
    day = pd.Timestamp("2025-03-12")   # a Wednesday
    p = panel(day - pd.Timedelta(days=70), day, kind_coded)
    late = p["settlement_date"].between(day - pd.Timedelta(days=30), day - pd.Timedelta(days=3))
    p.loc[late, "publish_time"] = gbtime.issue_time(day) + pd.Timedelta(minutes=1)
    p.loc[late, "demand_mw"] = 1e6   # half the window: if it got in, every upper quantile would show it
    f = ladder.climatology("clim", p, [day], LEVELS, [])
    assert row(f, day, 20)[LEVELS].max() == 1_000.0 + 19


# --- NESO ---

def test_neso_point_takes_the_last_vintage_published_by_tau():
    day = pd.Timestamp("2025-03-15")
    tau = gbtime.issue_time(day)
    hours = pd.to_timedelta([-10, -1, 3, -2, 0], unit="h")
    ndf = pd.DataFrame({"settlement_date": day, "settlement_period": [1, 1, 1, 2, 2], "publish_time": tau + hours,
                        "demand_mw": [30_000.0, 31_000.0, 39_000.0, 32_000.0, 33_000.0]})
    f = ladder.neso_point("neso_point", ndf, [day], LEVELS, []).set_index("settlement_period")
    assert f.loc[1, LEVELS].tolist() == [31_000.0] * len(LEVELS)   # the last one before τ, not the later one
    assert f.loc[2, LEVELS].tolist() == [33_000.0] * len(LEVELS)   # published exactly at τ counts
    assert (f["issue_time"] == tau).all()                          # issued at τ, whenever NESO published
