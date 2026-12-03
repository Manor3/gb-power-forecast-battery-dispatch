"""cqr_v1: the conformal shift, its pool, ACI's recursion and clarification 11's edge cases."""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

import cqr
import gbtime

LEVELS = [round(0.05 * k, 4) for k in range(1, 20)]
PAIRS = cqr.pairs(LEVELS)


def world(start, end, sd=1_000.0, base_sd=500.0, seed=0):
    """Outturns N(centre, sd²) published an hour after each period, and a base that thinks sd is base_sd."""
    rng = np.random.default_rng(seed)
    grid = gbtime.sp_grid(start, end)
    centre = 30_000 + 3_000 * np.sin(grid["tod"].to_numpy() / 48 * 2 * np.pi)
    panel = grid.assign(demand_mw=centre + rng.normal(0, sd, len(grid)),
                        publish_time=grid["start_utc"] + pd.Timedelta(hours=1))
    base = grid[cqr.KEYS].copy()
    for u in LEVELS:
        base[u] = centre + norm.ppf(u) * base_sd
    return panel, base


def run(panel, base, days, settings=cqr.SETTINGS):
    log = []
    q, path = cqr.forecast("cqr_v1", base, panel, pd.DatetimeIndex(days), LEVELS, log, settings)
    return q, path, log


def with_y(q, panel):
    return q.merge(panel[cqr.KEYS + ["demand_mw"]], on=cqr.KEYS)


def coverage(frame, u, v):
    return float(((frame[u] <= frame["demand_mw"]) & (frame["demand_mw"] <= frame[v])).mean())


def test_the_registered_settings():
    s = cqr.SETTINGS
    assert (s["window_days"], s["newest_lag_days"], s["gamma"], s["min_scores"], s["max_pair_level"]) == (56, 2, 0.005, 100, 0.45)


def test_nine_pairs_and_the_median_unpaired():
    assert PAIRS == [(0.05, 0.95), (0.1, 0.9), (0.15, 0.85), (0.2, 0.8), (0.25, 0.75),
                     (0.3, 0.7), (0.35, 0.65), (0.4, 0.6), (0.45, 0.55)]


def test_the_rank_rule_and_its_edges():
    scores = np.arange(9.0, 0.0, -1.0)            # 1..9, unsorted on purpose
    assert cqr.shift(scores, 0.2) == 8             # ceil(10 × 0.8) = 8
    assert cqr.shift(scores, 0.1) == 9             # ceil(10 × 0.9) = 9 = n
    assert cqr.shift(scores, 0.05) == 9            # k = 10 > n: the largest
    assert cqr.shift(scores, 0.0) == 9 and cqr.shift(scores, -0.3) == 9   # the spec's α ≤ 0 rule
    assert cqr.shift(scores, 0.95) == 1            # ceil(0.5) = 1
    assert cqr.shift(scores, 1.0) == 1 and cqr.shift(scores, 1.4) == 1    # k < 1: the smallest (11a)
    assert cqr.rank(2_689, 0.1) == 2_421           # 2,690 × 0.9 = 2,421
    assert 110 * (1 - 0.7) > 33                    # in floats 33.00000000000001 ...
    assert cqr.rank(109, 0.7) == 33                # ... but the rank is 33, not 34 (pair 0.35 at nominal)


def test_cqr_calibrates_an_overconfident_base():
    panel, base = world("2025-01-01", "2025-09-30")
    days = pd.date_range("2025-03-01", "2025-09-30")
    q, _, _ = run(panel, base, days)
    raw = with_y(base[base["settlement_date"].isin(days)], panel)
    out = with_y(q, panel)
    assert coverage(raw, 0.05, 0.95) < 0.7                     # the base is badly overconfident...
    assert coverage(out, 0.05, 0.95) == pytest.approx(0.90, abs=0.02)   # ...and CQR fixes it
    assert coverage(out, 0.25, 0.75) == pytest.approx(0.50, abs=0.02)
    assert np.array_equal(out[0.5].to_numpy(), raw[0.5].to_numpy())     # the median stays put


def test_both_ends_of_a_pair_move_by_the_same_amount():
    panel, base = world("2025-01-01", "2025-03-31")
    q, _, _ = run(panel, base, pd.date_range("2025-03-01", "2025-03-05"))
    b = base.merge(q[cqr.KEYS], on=cqr.KEYS)
    for u, v in PAIRS:
        assert np.allclose(b[u] - q[u].to_numpy(), q[v].to_numpy() - b[v])


def corrupt(panel, day, publish_late=False):
    on = panel["settlement_date"] == pd.Timestamp(day)
    panel = panel.copy()
    panel.loc[on, "demand_mw"] += 20_000
    if publish_late:
        panel.loc[on, "publish_time"] = pd.Timestamp("2030-01-01", tz="UTC")
    return panel


def test_the_pool_is_d57_to_d2_published_by_tau():
    """One target day, so ACI never moves: only the pool can change the rows."""
    panel, base = world("2025-01-01", "2025-03-31")
    day = ["2025-03-10"]                                        # D-57 = 12 January, D-2 = 8 March
    ref, _, _ = run(panel, base, day)

    def same(p, as_=ref):
        return run(p, base, day)[0][LEVELS].equals(as_[LEVELS])

    late = panel.copy()
    late.loc[late["settlement_date"] == pd.Timestamp("2025-03-08"), "publish_time"] = pd.Timestamp("2030-01-01", tz="UTC")
    without_late, _, _ = run(late, base, day)
    assert same(corrupt(panel, "2025-01-11"))                   # D-58: too old
    assert same(corrupt(panel, "2025-03-09"))                   # D-1: not graded by τ
    assert same(corrupt(panel, "2025-03-10"))                   # the day itself
    assert not same(late)                                       # a day published after τ drops out...
    assert same(corrupt(panel, "2025-03-08", publish_late=True), without_late)   # ...whatever it says
    assert not same(corrupt(panel, "2025-01-12"))               # D-57: the oldest day in
    assert not same(corrupt(panel, "2025-03-08"))               # D-2: the newest day in


def err(q, panel, day, tau, u, v):
    g = q[q["settlement_date"] == pd.Timestamp(day)].merge(panel, on=cqr.KEYS)
    g = g[g["publish_time"] <= tau]
    return 1 - float(((g[u] <= g["demand_mw"]) & (g["demand_mw"] <= g[v])).mean())


def test_aci_starts_at_nominal_and_follows_its_recursion():
    panel, base = world("2025-01-01", "2025-03-31")
    days = pd.date_range("2025-03-01", "2025-03-06")
    q, path, _ = run(panel, base, days)
    taus = gbtime.issue_times(days)
    gamma = cqr.SETTINGS["gamma"]
    for u, v in PAIRS:
        a = path[u].to_numpy()
        assert a[0] == a[1] == 2 * u                            # nothing graded yet on the first two days
        for t in range(2, len(days)):                           # day t uses the err of day t - 2, graded at its τ
            expected = a[t - 1] + gamma * (2 * u - err(q, panel, days[t - 2], taus.iloc[t], u, v))
            assert a[t] == pytest.approx(expected, rel=0, abs=1e-15)


def test_err_counts_only_outturns_published_by_tau():
    panel, base = world("2025-01-01", "2025-03-31")
    days = pd.date_range("2025-03-01", "2025-03-03")
    late = panel.copy()
    first = late["settlement_date"] == days[0]
    late.loc[first & late["settlement_period"].le(10), "publish_time"] = pd.Timestamp("2030-01-01", tz="UTC")
    q, path, _ = run(late, base, days)
    tau = gbtime.issue_times(days).iloc[2]
    for u, v in PAIRS:
        assert path[u].iloc[2] == pytest.approx(2 * u + cqr.SETTINGS["gamma"] * (2 * u - err(q, late, days[0], tau, u, v)),
                                               rel=0, abs=1e-15)
    late.loc[first, "publish_time"] = pd.Timestamp("2030-01-01", tz="UTC")   # nothing of day 1 published by τ
    _, path, log = run(late, base, days)
    assert all(path[u].iloc[2] == 2 * u for u, _ in PAIRS)
    assert any("has no graded period: α unchanged" in e["message"] for e in log)


def test_alpha_is_never_clipped_and_the_smallest_score_takes_over():
    panel, base = world("2025-01-01", "2025-03-31", sd=300.0, base_sd=3_000.0)   # a base far too wide
    days = pd.date_range("2025-03-01", "2025-03-20")
    q, path, _ = run(panel, base, days, {**cqr.SETTINGS, "gamma": 2.0})
    assert path[0.45].max() > 1                                 # ACI pushed it past 1, and it stayed there
    assert len(q) == 20 * 48 and np.isfinite(q[LEVELS].to_numpy()).all()


def test_too_few_scores_means_no_forecast_that_day():
    panel, base = world("2025-03-05", "2025-03-12")             # history starts on 5 March
    q, _, log = run(panel, base, ["2025-03-07", "2025-03-08", "2025-03-09"])   # 48, 96, then 144 scores
    assert set(q["settlement_date"]) == {pd.Timestamp("2025-03-09")}
    assert any("fewer than 100: no forecast" in e["message"] for e in log)


def test_a_run_on_a_prefix_of_the_days_gives_exactly_the_same_rows():
    """What the test stage's replay relies on: 2025 alone must equal 2025 inside a longer run."""
    panel, base = world("2025-01-01", "2025-05-31")
    long_q, long_path, _ = run(panel, base, pd.date_range("2025-03-01", "2025-05-31"))
    short_q, short_path, _ = run(panel, base, pd.date_range("2025-03-01", "2025-04-15"))
    head = long_q[long_q["settlement_date"] <= pd.Timestamp("2025-04-15")].reset_index(drop=True)
    assert head.equals(short_q)
    assert long_path.head(len(short_path)).equals(short_path)


def test_rows_are_sorted_and_the_crossing_share_logged(monkeypatch):
    monkeypatch.setattr(cqr, "shift", lambda scores, alpha: -5_000.0)   # every interval turned inside out
    panel, base = world("2025-01-01", "2025-03-31")
    q, _, log = run(panel, base, ["2025-03-01"])
    assert (np.diff(q[LEVELS].to_numpy(), axis=1) >= 0).all()
    assert any(e["message"] == "rows sorted before storing: 100.00% had crossed" for e in log)
    assert list(q.columns) == ["issue_time", "settlement_date", "settlement_period", "model", *LEVELS]


def test_an_outturn_on_an_end_counts_as_inside():
    """As calibration.covered, ends included: here every outturn of day 1 sits on the 0.05 end."""
    panel, base = world("2025-01-01", "2025-03-31")
    days = pd.date_range("2025-03-01", "2025-03-03")
    q, _, _ = run(panel, base, days)
    on_end = panel.copy()
    first = q[q["settlement_date"] == days[0]][cqr.KEYS + [0.05]]
    on_end = on_end.merge(first, on=cqr.KEYS, how="left")
    on_end["demand_mw"] = on_end[0.05].fillna(on_end["demand_mw"])
    on_end = on_end.drop(columns=0.05)
    q2, path, _ = run(on_end, base, days)
    assert q2[q2["settlement_date"] == days[0]][0.05].equals(q[q["settlement_date"] == days[0]][0.05])   # day 1 unchanged
    assert path[0.05].iloc[2] == 0.1 + cqr.SETTINGS["gamma"] * (0.1 - 0.0)   # err 0: all inside
