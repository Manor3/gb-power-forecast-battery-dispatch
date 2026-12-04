"""Scores and calibration: closed forms, hand-worked cases, and the spec's kill rule."""
import math
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest

import calibration as cal
import contest
import gbtime
import store

GRID = contest.canonical_levels(np.arange(1, 20) / 20)   # the spec's 19 levels, as the store holds them
FINE = contest.canonical_levels(np.arange(1, 100) / 100)
Z = {len(g): np.array([NormalDist().inv_cdf(u) for u in g]) for g in (GRID, FINE)}


def gaussian(levels, n, mu=0.0, sigma=1.0):
    """Quantiles of N(mu, sigma²) at the levels, one identical row per outturn."""
    z = np.array([NormalDist().inv_cdf(u) for u in levels])
    return np.tile(mu + sigma * z, (n, 1))


def crps_gaussian(y, mu=0.0, sigma=1.0):
    """The closed form for a N(mu, sigma²) forecast."""
    z = (np.asarray(y) - mu) / sigma
    cdf = 0.5 * (1 + np.vectorize(math.erf)(z / math.sqrt(2)))
    pdf = np.exp(-z ** 2 / 2) / math.sqrt(2 * math.pi)
    return sigma * (z * (2 * cdf - 1) + 2 * pdf - 1 / math.sqrt(math.pi))


def world(start="2025-01-01", end="2025-12-31", seed=0):
    """Every real settlement period of start..end, with a known mean and outturns 1,000 MW around it."""
    w = gbtime.sp_grid(start, end)[["settlement_date", "settlement_period"]].copy()
    rng = np.random.default_rng(seed)
    w["mean"] = 30_000 + 4_000 * np.sin(2 * np.pi * w["settlement_period"] / 48)
    w["actual"] = w["mean"] + 1_000 * rng.standard_normal(len(w))
    return w


def member(w, model, centre, sigma, levels=GRID):
    """A read_quantiles-shaped frame: Gaussian quantiles around centre, with spread sigma (MW)."""
    n = len(w)
    centre = np.broadcast_to(np.asarray(centre, dtype=float), (n,))
    sigma = np.broadcast_to(np.asarray(sigma, dtype=float), (n,))
    q = centre[:, None] + sigma[:, None] * Z[len(levels)]
    keys = pd.DataFrame({"model": model, "settlement_date": w["settlement_date"].to_numpy(),
                         "settlement_period": w["settlement_period"].to_numpy(), "actual": w["actual"].to_numpy()})
    return pd.concat([keys, pd.DataFrame(q, columns=list(levels))], axis=1)


# --- scores ---

def test_pinball_by_hand():
    q = np.array([[10.0, 10.0], [10.0, 10.0]])
    np.testing.assert_allclose(cal.pinball(q, np.array([12.0, 8.0]), [0.1, 0.9]), [[0.2, 1.8], [1.8, 0.2]])


def test_pinball_at_the_median_is_half_the_absolute_error():
    rng = np.random.default_rng(1)
    q, y = rng.normal(size=(500, 1)), rng.normal(size=500)
    np.testing.assert_allclose(cal.pinball(q, y, [0.5])[:, 0], 0.5 * np.abs(y - q[:, 0]))


def test_pinball_is_minimised_at_the_quantile():
    y = np.random.default_rng(2).exponential(size=20_000)   # skewed, so mean and median would both miss
    candidates = np.linspace(0, 4, 401)
    losses = [cal.pinball(np.full((y.size, 1), c), y, [0.8]).mean() for c in candidates]
    assert candidates[int(np.argmin(losses))] == pytest.approx(np.quantile(y, 0.8), abs=0.02)


@pytest.mark.parametrize("levels", [GRID, FINE, [0.5]])
def test_a_point_forecast_scores_exactly_its_absolute_error(levels):
    rng = np.random.default_rng(3)
    x, y = 30_000 + 1_000 * rng.normal(size=200), 30_000 + 1_000 * rng.normal(size=200)
    q = np.repeat(x[:, None], len(levels), axis=1)
    np.testing.assert_allclose(cal.crps_grid(q, y, levels), np.abs(y - x), rtol=1e-12)


@pytest.mark.parametrize("levels, low, high", [(FINE, 1.00, 1.02), (GRID, 1.03, 1.07)])
def test_grid_crps_against_the_gaussian_closed_form(levels, low, high):
    # Pins Spec.md's claim: on 19 levels the grid runs 4-5% above the continuous CRPS.
    y = np.random.default_rng(4).standard_normal(20_000)
    ratio = cal.crps_grid(gaussian(levels, y.size), y, levels).mean() / crps_gaussian(y).mean()
    assert low <= ratio <= high


@pytest.mark.parametrize("levels, message", [
    ([0.05, 0.1, 0.5, 0.9, 0.95], "evenly spaced"),
    ([0.1, 0.2, 0.3], "symmetric"),
])
def test_grid_crps_refuses_grids_it_cannot_weight_equally(levels, message):
    with pytest.raises(ValueError, match=message):
        cal.crps_grid(np.zeros((2, len(levels))), np.zeros(2), levels)


def test_sorting_crossed_quantiles_never_raises_the_score():
    rng = np.random.default_rng(5)
    q = 30_000 + 500 * rng.normal(size=(5_000, len(GRID)))   # random rows: nearly all crossed
    y = 30_000 + 500 * rng.normal(size=5_000)
    fixed, share = cal.rearrange(q)
    assert share > 0.99 and (np.diff(fixed, axis=1) >= 0).all()
    assert (cal.crps_grid(fixed, y, GRID) <= cal.crps_grid(q, y, GRID) + 1e-9).all()
    assert cal.rearrange(fixed)[1] == 0.0
    assert cal.rearrange(np.zeros((3, len(GRID))))[1] == 0.0   # a point forecast's ties aren't crossings


# --- calibration and sharpness ---

def test_a_calibrated_forecast_hits_each_level_and_a_low_one_does_not():
    y = np.random.default_rng(6).standard_normal(40_000)
    np.testing.assert_allclose(cal.hit_rates(gaussian(GRID, y.size), y, GRID), GRID, atol=0.01)
    assert (cal.hit_rates(gaussian(GRID, y.size, mu=-0.5), y, GRID) < np.array(GRID)).all()


def test_pit_histogram_is_flat_when_calibrated_and_u_shaped_for_a_point_forecast():
    y = np.random.default_rng(7).standard_normal(40_000)
    observed, expected = cal.pit_histogram(gaussian(GRID, y.size), y, GRID)
    np.testing.assert_allclose(expected, 0.05)
    np.testing.assert_allclose(observed, expected, atol=0.01)
    observed, _ = cal.pit_histogram(np.zeros((y.size, len(GRID))), y, GRID)
    assert observed[1:-1].sum() == 0 and observed[0] + observed[-1] == pytest.approx(1)


def test_coverage_and_width_by_hand():
    q = np.tile([9.0, 10.0, 11.0], (4, 1))
    y = np.array([9.0, 10.5, 11.0, 12.0])   # both ends count as inside
    assert cal.coverage(q, y, [0.25, 0.5, 0.75], 0.5) == 0.75
    assert cal.width(q, [0.25, 0.5, 0.75], 0.5) == 2.0


def test_ties_count_as_at_or_below_and_pit_counts_strictly_below():
    q = np.array([[1.0, 2.0, 3.0]])
    assert cal.hit_rates(q, np.array([2.0]), [0.25, 0.5, 0.75]).tolist() == [0.0, 1.0, 1.0]
    assert cal.pit_bins(q, np.array([2.0]), [0.25, 0.5, 0.75]).tolist() == [1]


def test_coverage_is_the_gap_between_two_hit_rates():
    rng = np.random.default_rng(8)
    y = rng.standard_normal(10_000)
    q = gaussian(GRID, y.size, mu=0.2, sigma=0.8)
    hits = cal.hit_rates(q, y, GRID)
    assert cal.coverage(q, y, GRID, 0.9) == pytest.approx(hits[-1] - hits[0])


@pytest.mark.parametrize("nominal", [0.95, 1.0, 0.0])
def test_an_interval_must_exist_on_the_grid(nominal):
    with pytest.raises(ValueError, match="interval on this grid"):
        cal.coverage(np.zeros((1, len(GRID))), np.zeros(1), GRID, nominal)


@pytest.mark.parametrize("q, y, levels, message", [
    (np.zeros((2, 3)), np.array([0.0, np.nan]), [0.25, 0.5, 0.75], "missing"),
    (np.array([[0.0, np.inf, 1.0]]), np.zeros(1), [0.25, 0.5, 0.75], "infinite"),
    (np.zeros((2, 2)), np.zeros(2), [0.25, 0.5, 0.75], "shape"),
    (np.zeros((1, 3)), np.zeros(1), [0.75, 0.5, 0.25], "increasing"),
    (np.zeros((1, 2)), np.zeros(1), [0.5, 1.0], "inside"),
    (np.zeros((0, 3)), np.zeros(0), [0.25, 0.5, 0.75], "nothing to score"),
])
def test_bad_input_is_refused_not_repaired(q, y, levels, message):
    with pytest.raises(ValueError, match=message):
        cal.pinball(q, y, levels)


# --- days ---

def test_each_day_counts_once_whatever_its_length():
    dates = ["2025-10-26"] * 50 + ["2025-03-30"] * 46   # the long day first, out of order
    values = [3.0] * 50 + [1.0] * 46
    d = cal.daily(values, dates)
    assert d.tolist() == [1.0, 3.0]
    assert list(d.index.strftime("%Y-%m-%d")) == ["2025-03-30", "2025-10-26"]


def test_holm_by_hand():
    np.testing.assert_allclose(cal.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    np.testing.assert_allclose(cal.holm([0.6, 0.7]), [1.0, 1.0])   # capped at 1
    for bad in ([1.2], [-0.1], []):
        with pytest.raises(ValueError):
            cal.holm(bad)


def test_block_bootstrap_collapses_on_constant_days_and_repeats_with_a_seed():
    assert cal.block_bootstrap_ratio(np.full(100, 45.0), np.full(100, 50.0)) == (0.9, 0.9)
    hits = np.random.default_rng(9).integers(30, 48, 100).astype(float)
    assert cal.block_bootstrap_ratio(hits, np.full(100, 48.0), seed=3) == \
        cal.block_bootstrap_ratio(hits, np.full(100, 48.0), seed=3)


def test_blocks_widen_the_band_when_days_run_in_streaks():
    good_week = np.random.default_rng(10).random(52) < 0.5
    hits = np.repeat(np.where(good_week, 46.0, 38.0), 7)   # a week's days move together
    days = np.full(hits.size, 48.0)
    lo1, hi1 = cal.block_bootstrap_ratio(hits, days, block=1)
    lo7, hi7 = cal.block_bootstrap_ratio(hits, days, block=7)
    assert hi7 - lo7 > 1.5 * (hi1 - lo1)


def test_blocks_keep_neighbouring_days_together():
    hits = np.tile([46.0, 38.0], 182)   # good and bad days alternate, so a week averages out
    days = np.full(hits.size, 48.0)
    lo1, hi1 = cal.block_bootstrap_ratio(hits, days, block=1)
    lo7, hi7 = cal.block_bootstrap_ratio(hits, days, block=7)
    assert hi7 - lo7 < 0.5 * (hi1 - lo1)


def test_the_band_is_a_95_percent_interval():
    hits = np.random.default_rng(12).binomial(48, 0.9, size=365).astype(float)
    lo, hi = cal.block_bootstrap_ratio(hits, np.full(365, 48.0), block=1, n_boot=4000)
    se = math.sqrt(0.9 * 0.1 / (48 * 365))
    assert 0.88 < (hi - lo) / (2 * 1.96 * se) < 1.12


@pytest.mark.parametrize("num, den, block", [
    (np.ones(5), np.ones(5), 6),
    (np.ones(5), np.zeros(5), 1),
    (np.ones(5), np.ones(4), 1),
])
def test_block_bootstrap_refuses_what_it_cannot_resample(num, den, block):
    with pytest.raises(ValueError):
        cal.block_bootstrap_ratio(num, den, block=block)


# --- frames ---

def test_calendar_keys_match_v1s_calendar():
    days = ["2025-03-01", "2025-03-03", "2025-03-30", "2025-08-25", "2025-12-25"]
    w = pd.concat([gbtime.sp_grid(d, d) for d in days], ignore_index=True)
    keys = cal.calendar_keys(w)
    kinds = dict(zip(w["settlement_date"].dt.strftime("%Y-%m-%d"), keys["day_type"]))
    assert kinds == {"2025-03-01": "weekend", "2025-03-03": "weekday", "2025-03-30": "weekend",
                     "2025-08-25": "bank_holiday", "2025-12-25": "christmas"}
    spring = (w["settlement_date"] == "2025-03-30").to_numpy()
    assert spring.sum() == 46
    assert keys.loc[spring, "tod"].iloc[2] == 4   # the clocks went forward: SP 3 starts at 02:00
    assert keys["month"].iloc[0] == "2025-03"


def test_breakdown_reports_each_group():
    w = world("2025-01-01", "2025-02-28")
    f = member(w, "m", w["mean"], 1_000)
    by_month = cal.breakdown(f, GRID, "month")
    assert list(by_month.index) == ["2025-01", "2025-02"]
    assert by_month["periods"].tolist() == [31 * 48, 28 * 48]
    assert ((by_month["coverage_90%"] - 0.9).abs() < 0.03).all()
    assert len(cal.breakdown(f, GRID, "tod")) == 48
    with pytest.raises(ValueError, match="by must be"):
        cal.breakdown(f, GRID, "week")


def test_summary_headline_numbers():
    w = world("2025-01-01", "2025-03-31")
    s = cal.summary(member(w, "m", w["mean"], 1_000), GRID)
    assert s["crps_mw"] == pytest.approx(1_000 / math.sqrt(math.pi) * 1.049, rel=0.03)
    assert s["width_90%_mw"] == pytest.approx(1_000 * (Z[19][-1] - Z[19][0]))
    assert abs(s["coverage_50%"] - 0.5) < 0.02 and abs(s["coverage_90%"] - 0.9) < 0.02
    assert (s["days"], s["periods"]) == (90, len(w))


def test_the_headline_crps_weights_days_equally():
    w = pd.concat([gbtime.sp_grid(d, d) for d in ("2025-03-30", "2025-10-26")], ignore_index=True)
    w["actual"] = np.where(w["settlement_date"] == "2025-03-30", 30_100.0, 30_300.0)
    s = cal.summary(member(w, "point", 30_000.0, 0.0), GRID)   # a point forecast: CRPS is the error
    assert s["crps_mw"] == pytest.approx(200.0)                 # not (46 x 100 + 50 x 300) / 96


def test_frames_must_hold_one_model_and_graded_periods_only():
    w = world("2025-01-01", "2025-01-07")
    two = pd.concat([member(w, "a", w["mean"], 1_000), member(w, "b", w["mean"], 1_000)], ignore_index=True)
    with pytest.raises(ValueError, match="one model at a time"):
        cal.summary(two, GRID)
    ungraded = member(w, "a", w["mean"], 1_000)
    ungraded.loc[3, "actual"] = np.nan
    with pytest.raises(ValueError, match="no outturn"):
        cal.summary(ungraded, GRID)
    extra = member(w, "a", w["mean"], 1_000)
    extra[0.99] = extra[0.95] + 1
    with pytest.raises(ValueError, match="don't match"):
        cal.summary(extra, GRID)


def test_reliability_bands_hold_the_hit_rate():
    w = world()
    table = cal.reliability(member(w, "m", w["mean"], 1_000), GRID, n_boot=500)
    assert ((table["lo"] <= table["hit_rate"]) & (table["hit_rate"] <= table["hi"])).all()
    assert ((table["lo"] <= table["level"]) & (table["level"] <= table["hi"])).sum() >= 17


def test_the_gate_passes_calibration_and_names_the_month_that_breaks():
    w = world()
    assert cal.gate(member(w, "good", w["mean"], 1_000), GRID)["passed"]
    june = (w["settlement_date"].dt.month == 6).to_numpy()
    result = cal.gate(member(w, "bad", w["mean"], np.where(june, 400.0, 1_000.0)), GRID)
    assert not result["passed"]
    assert {where for where, _, _ in result["failures"]} == {"overall", "2025-06"}


# --- the gate's checks against chance (clarification 14) ---

def per_day(frame, nominal):
    q, y, dates = cal._frame(frame, GRID)
    hit = pd.Series(cal.covered(q, y, GRID, nominal), index=pd.DatetimeIndex(dates))
    return hit.groupby(level=0).sum().to_numpy(dtype=float), hit.groupby(level=0).size().to_numpy(dtype=float)


def test_a_months_band_is_the_years_noise_scaled_to_its_days():
    w = world()
    frame = member(w, "m", w["mean"], 1_000)
    table = cal.month_bands(frame, GRID)
    assert list(table["scope"]) == ["overall", *[f"2025-{m:02d}" for m in range(1, 13)]] * 2
    for c in (0.5, 0.9):
        hits, periods = per_day(frame, c)
        se = cal.block_bootstrap_se(hits, periods, block=7, n_boot=2000, seed=0)   # section 4's resamples
        t = table[table["nominal"] == c].set_index("scope")
        assert t.loc["overall", "half_width"] == pytest.approx(1.96 * se, rel=1e-12)
        assert t.loc["2025-02", "half_width"] == pytest.approx(1.96 * se * math.sqrt(365 / 28), rel=1e-12)
        assert t.loc["2025-03", "half_width"] == pytest.approx(1.96 * se * math.sqrt(365 / 31), rel=1e-12)
        assert t.loc["overall", "coverage"] == pytest.approx(hits.sum() / periods.sum(), rel=1e-12)
        assert (t["outside"] == ((t["coverage"] - c).abs() > t["half_width"])).all()   # a band around nominal


def test_an_overconfident_month_falls_outside_and_calibrated_months_mostly_do_not():
    w = world()
    june = (w["settlement_date"].dt.month == 6).to_numpy()
    table = cal.month_bands(member(w, "m", w["mean"], np.where(june, 400.0, 1_000.0)), GRID)
    outside = table[table["outside"]]
    assert {("2025-06", 0.5), ("2025-06", 0.9)} <= set(zip(outside["scope"], outside["nominal"]))
    others = table[(table["scope"] != "overall") & (table["scope"] != "2025-06")]
    assert others["outside"].sum() <= 3


def test_on_the_band_counts_as_inside():
    t = cal.month_checks([24.0, 24.0, 24.0], [48.0, 48.0, 48.0], ["2025-01"] * 3, 0.5, block=1, n_boot=50)
    assert t["half_width"].iloc[0] == 0 and not t["outside"].any()   # exactly nominal, a zero-width band


def test_bands_from_the_year_hold_a_calibrated_member_near_5_percent():
    """Days of 48 periods that miss together, calibrated on average: about 5% of month checks fall outside."""
    rng = np.random.default_rng(14)
    months = np.repeat(np.arange(12), [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
    nominal = np.clip(0.9 + 0.12 * rng.standard_normal(1_000_000), 0, 1).mean()   # the coverage these days have
    outside = checks = 0
    for _ in range(40):
        p = np.clip(0.9 + 0.12 * rng.standard_normal(months.size), 0, 1)   # each day's chance of a hit
        hits = rng.binomial(48, p).astype(float)
        t = cal.month_checks(hits, np.full(months.size, 48.0), months, nominal, n_boot=500)
        months_only = t[t["scope"] != "overall"]
        outside, checks = outside + months_only["outside"].sum(), checks + len(months_only)
    assert 0.02 < outside / checks < 0.09


def test_the_count_against_chance():
    table = pd.DataFrame({"scope": ["overall"] + [f"m{i}" for i in range(24)],
                          "outside": [True] + [True] * 3 + [False] * 21})
    count = cal.chance_count(table)
    assert (count["checks"], count["outside"], count["expected"]) == (24, 3, pytest.approx(1.2))
    assert count["p_at_least"] == pytest.approx(1 - sum(math.comb(24, i) * 0.05 ** i * 0.95 ** (24 - i)
                                                        for i in range(3)))   # about 0.116
    assert cal.chance_count(table.assign(outside=False))["p_at_least"] == pytest.approx(1.0)


def test_the_worst_miss_is_the_largest_distance_outside_a_band_in_points():
    """Clarification 9's fallback: overall checks have a ±2-point band, month checks ±5."""
    failures = [("overall", 0.5, 0.53), ("2025-01", 0.9, 0.80), ("2025-02", 0.5, 0.56)]   # 1, 5 and 1 point out
    assert cal.worst_miss({"failures": failures}) == pytest.approx(5.0)
    assert cal.worst_miss({"failures": [("overall", 0.9, 0.85)]}) == pytest.approx(3.0)
    assert cal.worst_miss({"failures": [("2025-03", 0.9, 0.83)]}) == pytest.approx(2.0)
    assert cal.worst_miss({"failures": []}) == 0.0                                        # the gate passed


def test_a_point_forecast_shows_n_a_not_24_of_24():
    """Clarification 14: a zero-width interval has no coverage to check, so nothing is counted."""
    w = world()
    point = member(w, "v1_point", w["mean"], 0.0)              # the same value at every level
    table = cal.month_bands(point, GRID)
    months = table[table["scope"] != "overall"]
    assert len(months) == 24 and months["outside"].isna().all() and months["coverage"].isna().all()
    assert table["half_width"].isna().all()
    assert cal.chance_count(table) == {"checks": 0, "outside": None, "expected": None, "p_at_least": None}


def test_only_an_interval_with_zero_width_everywhere_shows_n_a():
    w = world()
    spread = member(w, "m", w["mean"], 1_000)
    q = spread[GRID].to_numpy(copy=True)
    q[:, GRID.index(0.25)] = q[:, GRID.index(0.75)] = q[:, GRID.index(0.5)]   # the 50% interval collapses
    collapsed = spread.copy()
    collapsed[GRID] = q
    table = cal.month_bands(collapsed, GRID)
    assert table.loc[table["nominal"] == 0.5, "outside"].isna().all()
    assert table.loc[table["nominal"] == 0.9, "outside"].notna().all()
    assert cal.chance_count(table)["checks"] == 12                         # the 90% interval's months only
    q[0, GRID.index(0.75)] += 1.0                                          # one period with width: checked
    collapsed[GRID] = q
    assert cal.month_bands(collapsed, GRID)["outside"].notna().all()


def test_the_standard_error_and_the_percentile_band_share_their_resamples():
    hits = np.random.default_rng(12).binomial(48, 0.9, size=365).astype(float)
    days = np.full(365, 48.0)
    lo, hi = cal.block_bootstrap_ratio(hits, days, n_boot=4000, seed=5)
    se = cal.block_bootstrap_se(hits, days, n_boot=4000, seed=5)
    assert (hi - lo) / (2 * 1.96 * se) == pytest.approx(1.0, abs=0.08)


# --- the kill rule ---

def test_compare_runs_dm_on_daily_crps_over_shared_periods():
    w = world("2025-01-01", "2025-03-31")
    sharp, vague = member(w, "sharp", w["mean"], 1_000), member(w, "vague", 30_000.0, 3_000)
    diff, _, p = cal.compare(sharp, vague, GRID)
    assert diff < 0 and p < 0.01
    assert cal.compare(sharp, vague.iloc[::2], GRID)[0] < 0   # only the periods both forecast
    assert cal.compare(sharp, sharp.iloc[::2].assign(model="half"), GRID)[0] == 0
    other = vague.copy()
    other["actual"] += 1.0
    with pytest.raises(ValueError, match="disagree"):
        cal.compare(sharp, other, GRID)


def test_the_kill_rule_needs_all_three():
    w = world()
    rng = np.random.default_rng(11)
    noisy, better_centre = w["mean"] + 800 * rng.standard_normal(len(w)), w["mean"] + 300 * rng.standard_normal(len(w))
    frames = {
        "null": member(w, "null", noisy, math.hypot(1_000, 800)),              # calibrated, vague
        "better": member(w, "better", better_centre, math.hypot(1_000, 300)),  # calibrated, sharper
        "narrow": member(w, "narrow", better_centre, 500.0),                   # sharper still, but overconfident
    }
    frames["twin"] = frames["null"].assign(model="twin")                       # the null under another name
    table = cal.primary_tests(frames, "null", ["better", "narrow", "twin"], GRID).set_index("contestant")
    assert table.loc["better", "win"]
    assert table.loc["narrow", "crps_diff_mw"] < 0 and table.loc["narrow", "p_holm"] < 0.05
    assert not table.loc["narrow", "gate_passed"] and not table.loc["narrow", "win"]
    assert table.loc["twin", "crps_diff_mw"] == 0 and not table.loc["twin", "win"]
    assert (table["p_holm"] >= table["p"]).all()


def test_holm_can_turn_raw_wins_into_no_win(monkeypatch):
    # Raw p = 0.03, 0.04, 0.5. Holm: 3 x 0.03 = 0.09; 2 x 0.04 = 0.08, lifted to 0.09 to stay monotone; 0.5.
    fixed = {"a": (-10.0, -2.2, 0.03), "b": (-10.0, -2.1, 0.04), "c": (-10.0, -0.7, 0.5)}
    monkeypatch.setattr(cal, "compare", lambda f, null, levels: fixed[f["model"].iloc[0]])
    monkeypatch.setattr(cal, "gate", lambda f, levels: {"passed": True})
    frames = {m: pd.DataFrame({"model": [m]}) for m in ("null", "a", "b", "c")}
    table = cal.primary_tests(frames, "null", ["a", "b", "c"], GRID)
    np.testing.assert_allclose(table["p_holm"], [0.09, 0.09, 0.5])
    assert not table["win"].any()


def test_a_significantly_worse_contestant_never_wins(monkeypatch):
    fixed = {"worse": (50.0, 6.0, 1e-9), "better": (-50.0, -6.0, 1e-9)}   # same p, opposite directions
    monkeypatch.setattr(cal, "compare", lambda f, null, levels: fixed[f["model"].iloc[0]])
    monkeypatch.setattr(cal, "gate", lambda f, levels: {"passed": True})
    frames = {m: pd.DataFrame({"model": [m]}) for m in ("null", "worse", "better")}
    table = cal.primary_tests(frames, "null", ["worse", "better"], GRID).set_index("contestant")
    assert not table.loc["worse", "win"] and table.loc["better", "win"]


def test_scores_read_straight_from_the_contest_store():
    con = contest.connect(":memory:")
    contest.register(con, "c", "indo_mw", GRID, 2025, "2026-01-01", "2026-12-31")
    w = world("2025-01-01", "2025-01-31")
    f = member(w, "m", w["mean"], 1_000)
    stored = f.drop(columns="actual").assign(
        issue_time=(f["settlement_date"] - pd.Timedelta(days=1)).dt.tz_localize("UTC") + pd.Timedelta(hours=9, minutes=30))
    contest.save_validation(con, "c", "m", {"version": "m"}, stored)
    store.upsert_outturn(con, w.assign(demand_mw=w["actual"], publish_time=pd.Timestamp("2025-02-01", tz="UTC")))
    back = contest.read_quantiles(con, "c")
    assert cal.summary(back, GRID) == pytest.approx(cal.summary(f, GRID))
    con.close()
