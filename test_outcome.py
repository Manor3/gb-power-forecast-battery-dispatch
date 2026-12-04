"""The contest's outcome (Spec.md section 6; clarifications 14 and 15), on synthetic members whose quality is known.

Two months of half-hours, an outturn that is a known signal plus noise, and Gaussian quantile forecasts around
the signal: calibrated, too wide, too narrow, or narrow in February only. Members carry their own names, not
their families', as a frozen qgbm_v1b would: roles map one to the other.
"""
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest

import calibration
import contest
import outcome

GRID = contest.canonical_levels(np.arange(1, 20) / 20)
Z = np.array([NormalDist().inv_cdf(u) for u in GRID])
DAYS = pd.date_range("2024-01-01", "2024-02-29")   # two months, no clock change
KEYS = pd.DataFrame({"settlement_date": np.repeat(DAYS, 48), "settlement_period": np.tile(np.arange(1, 49), len(DAYS))})
SIGNAL = 30_000 + 5_000 * np.sin(2 * np.pi * KEYS["settlement_period"].to_numpy() / 48)
NOISE = 1_000.0
ACTUAL = SIGNAL + NOISE * np.random.default_rng(0).standard_normal(len(KEYS))
FEBRUARY = (KEYS["settlement_date"] >= "2024-02-01").to_numpy()


def member(name, sigma, shift=0.0, actual=ACTUAL):
    """A Gaussian quantile forecast around the signal: sigma per period (0 for a point forecast)."""
    sigma = np.broadcast_to(np.asarray(sigma, dtype=float), (len(KEYS),))
    q = (SIGNAL + shift)[:, None] + sigma[:, None] * Z[None, :]
    return pd.concat([KEYS.assign(model=name, actual=actual), pd.DataFrame(q, columns=GRID)], axis=1)


FRAMES = {
    "sharp": member("sharp", NOISE),                                  # calibrated: the best there is
    "sharp_too": member("sharp_too", NOISE, shift=50.0),              # calibrated, a little off centre
    "null": member("null", 3 * NOISE),                                 # honest but wide
    "narrow": member("narrow", 0.3 * NOISE),                           # lower CRPS than wide, but overconfident
    "wider": member("wider", 5 * NOISE),
    "february_off": member("february_off", np.where(FEBRUARY, 0.5 * NOISE, NOISE)),
    "point": member("point", 0.0),
}


def roles(**contestants):
    return {"dressed_v1": "null", **contestants}


def test_graded_drops_periods_without_an_outturn_and_logs_them():
    frame = FRAMES["sharp"].copy()
    frame.loc[[5, 6, 70], "actual"] = np.nan
    log = []
    kept = outcome.graded(frame, log, "sharp")
    assert len(kept) == len(frame) - 3 and kept["actual"].notna().all()
    assert log == [dict(date="", stage="sharp", message="3 periods without an outturn: not scored")]
    assert outcome.graded(FRAMES["sharp"], log, "sharp").equals(FRAMES["sharp"]) and len(log) == 1


def test_a_contestant_wins_only_with_lower_crps_a_holm_p_below_5_percent_and_the_gate():
    assert calibration.gate(FRAMES["sharp"], GRID)["passed"] and not calibration.gate(FRAMES["narrow"], GRID)["passed"]
    table, verdict = outcome.primary(FRAMES, roles(qra_v1="sharp", qgbm_v1="narrow", cqr_v1="wider"), GRID)
    assert list(table["contestant"]) == ["sharp", "narrow", "wider"]
    for r in table.itertuples(index=False):                              # each against the null, dressed_v1's member
        diff, _, p = calibration.compare(FRAMES[r.contestant], FRAMES["null"], GRID)
        assert r.crps_diff_mw == pytest.approx(diff) and r.p == pytest.approx(p)
    narrow = table.set_index("contestant").loc["narrow"]
    assert narrow["crps_diff_mw"] < 0 and narrow["p_holm"] < 0.05 and not narrow["win"]   # the gate stops it
    assert list(table["win"]) == [True, False, False]
    assert verdict == "sharp beats null"


def test_the_verdict_names_every_winner_or_the_null_result():
    _, verdict = outcome.primary(FRAMES, roles(qra_v1="sharp", qgbm_v1="narrow", cqr_v1="sharp_too"), GRID)
    assert verdict == "sharp, sharp_too beat null"
    _, verdict = outcome.primary(FRAMES, roles(qra_v1="narrow", qgbm_v1="wider", cqr_v1="february_off"), GRID)
    assert verdict == outcome.NULL_RESULT


def test_the_gate_table_has_every_member_with_intervals_and_its_worst_miss():
    frames = {m: FRAMES[m] for m in ("point", "sharp", "narrow", "february_off")}
    table = outcome.gates(frames, GRID).set_index("member")
    assert list(table.index) == ["sharp", "narrow", "february_off"]   # a point forecast has no gate
    for m in table.index:
        g = calibration.gate(frames[m], GRID)
        assert table.loc[m, "passed"] == g["passed"] and table.loc[m, "failed_checks"] == len(g["failures"])
        assert table.loc[m, "coverage_90%"] == g["overall"][0.9]
    hit = {c: calibration.covered(*calibration._frame(frames["february_off"], GRID)[:2], GRID, c) for c in (0.5, 0.9)}
    misses = [100 * (abs(hit[c][FEBRUARY].mean() - c) - 0.05) for c in (0.5, 0.9)]   # February is the worst
    assert table.loc["february_off", "worst_miss_points"] == pytest.approx(max(misses))
    assert table.loc["sharp", "worst_miss_points"] == 0.0


def test_secondary_compares_every_member_with_the_bar_the_floor_and_clim_never_itself():
    frames = {m: FRAMES[m] for m in ("sharp", "null", "wider", "narrow")}
    r = {"dressed_neso": "null", "dressed_naive": "wider", "clim": "narrow"}
    table = outcome.secondary(frames, r, GRID)
    pairs = list(zip(table["member"], table["against"]))
    assert pairs == [("sharp", "null"), ("sharp", "wider"), ("sharp", "narrow"), ("null", "wider"),
                     ("null", "narrow"), ("wider", "null"), ("wider", "narrow"), ("narrow", "null"), ("narrow", "wider")]
    for row in table.itertuples(index=False):
        diff, stat, p = calibration.compare(frames[row.member], frames[row.against], GRID)
        assert (row.crps_diff_mw, row.dm_stat, row.p) == pytest.approx((diff, stat, p))


def test_the_point_references_show_their_mae_on_the_test_and_validation_periods():
    def mae(frame):
        return (frame["actual"] - frame[GRID[0]]).abs().groupby(frame["settlement_date"]).mean().mean()
    test = {"v1": member("v1", 0.0, shift=300.0), "neso": member("neso", 0.0, shift=-100.0)}
    validation = {"v1": member("v1", 0.0, shift=200.0), "neso": member("neso", 0.0, shift=400.0)}
    table = outcome.point_references(test, validation, {"v1_point": "v1", "neso_point": "neso"}, GRID).set_index("member")
    for m in ("v1", "neso"):
        assert table.loc[m, "mae_test_mw"] == pytest.approx(mae(test[m]), rel=1e-12)
        assert table.loc[m, "mae_validation_mw"] == pytest.approx(mae(validation[m]), rel=1e-12)


def test_where_it_breaks_lists_every_group_more_than_5_points_off_and_no_other():
    frames = {m: FRAMES[m] for m in ("point", "sharp", "february_off")}
    table = outcome.where_it_breaks(frames, GRID)
    assert set(table["member"]) <= {"sharp", "february_off"}             # nothing to check on a point forecast
    months = table[(table["member"] == "february_off") & (table["by"] == "month")]
    assert sorted(zip(months["group"], months["nominal"])) == [("2024-02", 0.5), ("2024-02", 0.9)]
    for m in ("sharp", "february_off"):                                  # every group, by brute force
        q, y, _ = calibration._frame(frames[m], GRID)
        groups = calibration.calendar_keys(frames[m])
        for by in ("month", "day_type", "tod"):
            for c in (0.5, 0.9):
                lo, hi = q[:, np.isclose(GRID, (1 - c) / 2)][:, 0], q[:, np.isclose(GRID, (1 + c) / 2)][:, 0]
                share = pd.Series((lo <= y) & (y <= hi)).groupby(groups[by].to_numpy()).mean()   # ends inside
                off = set(share[(share - c).abs() > 0.05].index)
                listed = table[(table["member"] == m) & (table["by"] == by) & (table["nominal"] == c)]
                assert set(listed["group"]) == off, (m, by, c)


def test_headline_and_month_checks_show_n_a_for_a_point_forecast():
    frames = {m: FRAMES[m] for m in ("point", "sharp", "february_off")}
    head = outcome.headline(frames, GRID).set_index("member")
    assert head.loc["point", ["coverage_50%", "coverage_80%", "coverage_90%"]].isna().all()
    assert head.loc["point", "crps_mw"] == pytest.approx(calibration.summary(frames["point"], GRID)["crps_mw"])
    s = calibration.summary(frames["sharp"], GRID)
    assert head.loc["sharp", "coverage_80%"] == s["coverage_80%"] and head.loc["sharp", "width_90%_mw"] == s["width_90%_mw"]
    bands, counts = outcome.month_checks(frames, GRID)
    counts = counts.set_index("member")
    assert counts.loc["point", "checks"] == 0 and pd.isna(counts.loc["point", "outside"])
    assert counts.loc["sharp", "checks"] == 4                            # two months, two intervals
    february = calibration.chance_count(calibration.month_bands(frames["february_off"], GRID))
    assert counts.loc["february_off", "outside"] == february["outside"] >= 2   # February, both intervals
    assert set(bands["member"]) == set(frames)


def test_reliability_and_pit_cover_every_member_with_intervals():
    frames = {m: FRAMES[m] for m in ("point", "sharp", "narrow")}
    assert set(outcome.reliability(frames, GRID)["member"]) == {"sharp", "narrow"}
    pit = outcome.pit(frames, GRID)
    assert set(pit["member"]) == {"sharp", "narrow"}
    sharp = pit[pit["member"] == "sharp"]
    assert sharp["observed"].sum() == pytest.approx(1.0) and len(sharp) == len(GRID) + 1
