"""The support check (clarification 15), on synthetic drivers: each piece against a brute-force computation."""
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest

import calibration
import contest
import support

GRID = contest.canonical_levels(np.arange(1, 20) / 20)
Z = np.array([NormalDist().inv_cdf(u) for u in GRID])


def kth_nearest(train, test, k, leave_one_out=False):
    """The k-th smallest Euclidean distance from each test row to the training rows, by brute force."""
    d = np.sqrt(((test[:, None, :] - train[None, :, :]) ** 2).sum(axis=2))
    if leave_one_out:
        np.fill_diagonal(d, np.inf)   # a training row is never its own neighbour
    return np.sort(d, axis=1)[:, k - 1]


def drivers(rng, n, scale=1.0):
    return pd.DataFrame(scale * rng.standard_normal((n, 3)), columns=support.DRIVERS)


def test_the_threshold_is_the_99th_percentile_of_leave_one_out_10th_neighbour_distances():
    train = np.random.default_rng(1).standard_normal((400, 3))
    leave_one_out = kth_nearest(train, train, 10, leave_one_out=True)
    assert support.threshold(train) == pytest.approx(np.percentile(leave_one_out, 99), rel=1e-12)
    counting_itself = kth_nearest(train, train, 10)   # each row its own first neighbour: the 9th other row
    assert np.percentile(counting_itself, 99) < support.threshold(train)


def test_a_test_periods_distance_is_to_its_10th_nearest_training_row():
    rng = np.random.default_rng(2)
    train, test = rng.standard_normal((300, 3)), rng.standard_normal((50, 3))
    np.testing.assert_allclose(support.distances(train, test), kth_nearest(train, test, 10), rtol=1e-12)


def test_weather_like_the_training_weather_is_out_of_support_about_1_percent_of_the_time():
    rng = np.random.default_rng(3)
    units, centre = [3.0, 200.0, 2.0], [10.0, 150.0, 5.0]   # °C, W/m², m/s
    train, test = drivers(rng, 5_000) * units + centre, drivers(rng, 20_000) * units + centre
    d, limit = support.check(train, test)
    assert 0.005 < (d > limit).mean() < 0.02


def test_each_driver_is_standardised_on_the_training_rows():
    """Without the scale, irradiance in W/m² would swamp temperature: the flags don't depend on the units."""
    rng = np.random.default_rng(4)
    train, test = drivers(rng, 2_000), drivers(rng, 500, scale=1.5)
    d, limit = support.check(train, test)
    units = [1.0, 1_000.0, 0.01]
    d_units, limit_units = support.check(train * units, test * units)
    assert np.array_equal(d > limit, d_units > limit_units)
    assert 0 < (d > limit).sum() < len(d)


def test_the_scale_is_the_training_rows_mean_and_standard_deviation():
    """StandardScaler on the training rows: their mean and their standard deviation (ddof 0), never the test rows'."""
    rng = np.random.default_rng(8)
    train = drivers(rng, 1_000) * [3.0, 200.0, 2.0] + [10.0, 150.0, 5.0]
    test = drivers(rng, 200) * [6.0, 50.0, 4.0] + [0.0, 300.0, 9.0]        # unlike the training weather
    mean, sd = train.to_numpy().mean(axis=0), train.to_numpy().std(axis=0)
    r, c = (train.to_numpy() - mean) / sd, (test.to_numpy() - mean) / sd
    d, limit = support.check(train, test)
    np.testing.assert_allclose(d, kth_nearest(r, c, 10), rtol=1e-9)
    assert limit == pytest.approx(np.percentile(kth_nearest(r, r, 10, leave_one_out=True), 99), rel=1e-9)


def test_a_period_exactly_on_the_threshold_is_in_support(monkeypatch):
    """Out of support means a distance above the threshold."""
    monkeypatch.setattr(support, "check", lambda train, test: (np.array([1.0, 2.0, 3.0]), 2.0))
    test = pd.DataFrame({"settlement_date": pd.Timestamp("2024-02-01"), "settlement_period": [1, 2, 3],
                         "temp": 0.0, "ghi": 0.0, "wind": 0.0})
    flagged = support.check_month(drivers(np.random.default_rng(9), 50), test, [], "2024-02-01")
    assert list(flagged["out_of_support"]) == [False, False, True]


def test_a_cold_snap_beyond_the_training_data_is_out_of_support():
    train = drivers(np.random.default_rng(5), 2_000)
    d, limit = support.check(train, pd.DataFrame([[0.0, 0.0, 0.0], [-8.0, 0.0, 0.0]], columns=support.DRIVERS))
    assert list(d > limit) == [False, True]


def test_rows_missing_a_driver_are_left_out_and_logged():
    rng = np.random.default_rng(6)
    train = drivers(rng, 1_000)
    train.iloc[:7, 1] = np.nan                                     # seven training rows without irradiance
    test = pd.concat([pd.DataFrame({"settlement_date": pd.Timestamp("2024-02-01"),
                                    "settlement_period": np.arange(1, 49)}), drivers(rng, 48)], axis=1)
    test.loc[[3, 4], "wind"] = np.nan                              # two test periods without wind
    log = []
    flagged = support.check_month(train, test, log, "2024-02-01")
    assert len(flagged) == 46 and not {4, 5} & set(flagged["settlement_period"])
    assert flagged["training_rows"].iloc[0] == 993 and flagged["training_left_out"].iloc[0] == 7
    assert log == [dict(date="2024-02-01", stage="support",
                        message="left out for want of temp, ghi or wind: 7 training rows, 2 test periods")]
    d, limit = support.check(train.dropna(), test.dropna())
    assert np.array_equal(flagged["distance"], d) and flagged["threshold"].iloc[0] == limit
    assert support.check_month(train, test.assign(temp=np.nan), [], "2024-02-01") is None


def member(name, keys, actual, sigma):
    q = actual.mean() + sigma * Z[None, :] + np.zeros((len(keys), 1))
    return pd.concat([keys.assign(model=name, actual=actual), pd.DataFrame(q, columns=GRID)], axis=1)


def test_the_report_splits_every_member_in_and_out_of_support():
    rng = np.random.default_rng(7)
    keys = pd.DataFrame({"settlement_date": pd.to_datetime(np.repeat(["2024-03-01", "2024-03-02"], 48)),
                         "settlement_period": np.tile(np.arange(1, 49), 2)})
    actual = 30_000 + 1_000 * rng.standard_normal(len(keys))
    frames = {"spread": member("spread", keys, actual, 1_000.0), "point": member("point", keys, actual, 0.0)}
    flagged = keys.iloc[1:].assign(out_of_support=np.arange(1, len(keys)) % 10 == 0)   # period 1 isn't checked
    table = support.report(frames, flagged, GRID).set_index(["member", "where"])
    out = flagged.loc[flagged["out_of_support"], ["settlement_date", "settlement_period"]]
    inside = flagged.loc[~flagged["out_of_support"], ["settlement_date", "settlement_period"]]
    for name, frame in frames.items():
        for where, part in (("in support", inside), ("out of support", out)):
            rows = frame.merge(part, on=["settlement_date", "settlement_period"])
            s = calibration.summary(rows, GRID)
            assert table.loc[(name, where), "periods"] == len(rows)
            assert table.loc[(name, where), "crps_mw"] == pytest.approx(s["crps_mw"], rel=1e-12)
    assert table.loc[("spread", "out of support"), "coverage_90%"] == pytest.approx(
        calibration.summary(frames["spread"].merge(out), GRID)["coverage_90%"])
    assert table.xs("point", level="member")[["coverage_50%", "coverage_80%", "coverage_90%"]].isna().all().all()
    assert table.loc[("spread", "in support"), "periods"] + table.loc[("spread", "out of support"), "periods"] == 95


def test_the_counts_against_1_percent():
    flagged = pd.DataFrame({"settlement_date": pd.to_datetime(["2024-01-01"] * 3 + ["2024-01-02"] * 2),
                            "out_of_support": [True, True, False, False, True]})
    assert support.counts(flagged) == {"periods": 5, "periods_out": 3, "share_out": 0.6, "expected_share": 0.01,
                                       "days_out": 2}
