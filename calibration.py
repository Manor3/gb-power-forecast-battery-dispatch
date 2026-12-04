"""Scores and calibration checks for quantile forecasts: sections 3, 4 and 6 of Spec.md.

Conventions, as in score.py: error = actual - forecast, and every function refuses bad input
with a ValueError instead of returning a plausible wrong number. A day, not a settlement
period, is the unit of inference: a day's periods share their weather, so misses cluster.

Arrays: q is (n, K), one row per settlement period and one column per level; y is (n,);
levels is (K,), strictly increasing inside (0, 1). Frames are contest.read_quantiles()
output for ONE model: keys, 'actual', and one column per level.

PIT here is the probability integral transform; pit.py is point-in-time.
"""
import math

import numpy as np
import pandas as pd

import gbtime
from rearrange import rearrange   # noqa: F401  kept here too: calibration.rearrange is its old name
import score

TOL = 1e-9


# --- inputs ---

def _levels(levels, grid=False):
    u = np.asarray(levels, dtype=float)
    if u.ndim != 1 or u.size == 0:
        raise ValueError("levels must be a non-empty 1-D list")
    if not np.isfinite(u).all() or (u <= 0).any() or (u >= 1).any():
        raise ValueError("levels must lie inside (0, 1)")
    if (np.diff(u) <= 0).any():
        raise ValueError("levels must be strictly increasing")
    if grid:
        if u.size > 1 and np.ptp(np.diff(u)) > TOL:
            raise ValueError("CRPS on a grid needs evenly spaced levels: equal weights are wrong otherwise")
        if np.abs(u + u[::-1] - 1).max() > TOL:
            raise ValueError("CRPS on a grid needs levels symmetric about 0.5, so a point forecast scores its absolute error")
    return u


def _inputs(q, y, levels, grid=False):
    u = _levels(levels, grid)
    q, y = np.asarray(q, dtype=float), np.asarray(y, dtype=float)
    if y.ndim != 1 or y.size == 0:
        raise ValueError("y must be a non-empty 1-D array: nothing to score")
    if q.shape != (y.size, u.size):
        raise ValueError(f"q has shape {q.shape}; expected {(y.size, u.size)}, one row per outturn and one column per level")
    if not (np.isfinite(q).all() and np.isfinite(y).all()):
        raise ValueError("missing or infinite values: drop and log them before scoring, never inside it")
    return q, y, u


def _pair(u, nominal):
    """Column indices of the central interval with this nominal coverage, e.g. 0.9 -> levels 0.05 and 0.95."""
    lo, hi = (1 - nominal) / 2, (1 + nominal) / 2
    i, j = np.flatnonzero(np.abs(u - lo) < TOL), np.flatnonzero(np.abs(u - hi) < TOL)
    if not (0 < nominal < 1) or i.size == 0 or j.size == 0:
        raise ValueError(f"no {nominal:.0%} interval on this grid: it needs levels {lo:g} and {hi:g}")
    return int(i[0]), int(j[0])


# --- scores (section 3) ---

def pinball(q, y, levels):
    """Pinball loss per period and level, shape (n, K). Under-forecasts cost u per MW, over-forecasts 1 - u."""
    q, y, u = _inputs(q, y, levels)
    e = y[:, None] - q
    return np.maximum(u * e, (u - 1) * e)


def crps_grid(q, y, levels):
    """CRPS on the grid, per period: (2/K) times the sum of the K pinball losses.

    Needs an even, symmetric grid. Exact for a point forecast (every level the same value);
    for a spread forecast it runs a few per cent above the continuous CRPS (Spec.md, section 3).
    """
    _levels(levels, grid=True)
    return 2 * pinball(q, y, levels).mean(axis=1)


# --- calibration and sharpness (section 4) ---

def hit_rates(q, y, levels):
    """Reliability: for each level, the share of outturns at or below its quantile. Calibrated: close to u."""
    q, y, _ = _inputs(q, y, levels)
    return (y[:, None] <= q).mean(axis=0)


def pit_bins(q, y, levels):
    """Each outturn's bin: how many of its quantiles lie strictly below it, from 0 to K."""
    q, y, _ = _inputs(q, y, levels)
    return (q < y[:, None]).sum(axis=1)


def pit_histogram(q, y, levels):
    """(observed share per bin, expected share per bin), K + 1 bins. Calibrated: the two match."""
    u = _levels(levels)
    counts = np.bincount(pit_bins(q, y, levels), minlength=u.size + 1)
    return counts / counts.sum(), np.diff(np.concatenate([[0.0], u, [1.0]]))


def covered(q, y, levels, nominal):
    """Per period: whether the outturn lies inside the central interval of this nominal coverage, ends included."""
    q, y, u = _inputs(q, y, levels)
    i, j = _pair(u, nominal)
    return (q[:, i] <= y) & (y <= q[:, j])


def coverage(q, y, levels, nominal):
    """Share of outturns inside the central interval. Calibrated: close to nominal."""
    return float(covered(q, y, levels, nominal).mean())


def width(q, levels, nominal):
    """Sharpness: mean width of the central interval, in the forecast's units (MW)."""
    q = np.asarray(q, dtype=float)
    u = _levels(levels)
    if q.ndim != 2 or q.shape[1] != u.size or q.shape[0] == 0 or not np.isfinite(q).all():
        raise ValueError(f"q must be (n, {u.size}) and finite")
    i, j = _pair(u, nominal)
    return float((q[:, j] - q[:, i]).mean())


# --- days, the unit of inference ---

def daily(values, dates):
    """Mean of per-period values within each settlement date, in date order. Every test runs on these."""
    v = np.asarray(values, dtype=float)
    d = pd.to_datetime(pd.Series(dates)).to_numpy()
    if v.ndim != 1 or v.size == 0 or v.size != d.size:
        raise ValueError("values and dates must be non-empty and the same length")
    if not np.isfinite(v).all():
        raise ValueError("missing values: drop and log them before averaging")
    return pd.Series(v, index=pd.DatetimeIndex(d)).groupby(level=0).mean()


def _block_ratios(num, den, block, n_boot, seed):
    """sum(num) / sum(den) in each of n_boot resamples of the days, drawn in moving blocks."""
    num, den = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    n = num.size
    if num.ndim != 1 or den.shape != num.shape or n == 0:
        raise ValueError("num and den must be non-empty 1-D arrays of the same length")
    if not (np.isfinite(num).all() and np.isfinite(den).all()) or (den <= 0).any():
        raise ValueError("every day needs a finite total and a positive count")
    if not 1 <= block <= n:
        raise ValueError(f"block must be between 1 and the number of days ({n})")
    rng = np.random.default_rng(seed)
    n_blocks = -(-n // block)
    starts = rng.integers(0, n - block + 1, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :n]
    return num[idx].sum(axis=1) / den[idx].sum(axis=1)


def block_bootstrap_ratio(num, den, block=7, n_boot=2000, alpha=0.05, seed=0):
    """Percentile interval for sum(num) / sum(den), resampling days in moving blocks.

    num, den: per-day totals in date order, e.g. hits and periods. Blocks of consecutive days keep
    each resample's serial correlation (weather regimes last), so the interval isn't too narrow.
    """
    lo, hi = np.quantile(_block_ratios(num, den, block, n_boot, seed), [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def block_bootstrap_se(num, den, block=7, n_boot=2000, seed=0):
    """Standard error of sum(num) / sum(den): the standard deviation of the same block resamples."""
    return float(_block_ratios(num, den, block, n_boot, seed).std())


def holm(pvalues):
    """Holm's step-down adjustment: family-wise error control across several tests, in the input's order."""
    p = np.asarray(pvalues, dtype=float)
    if p.ndim != 1 or p.size == 0 or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("p-values must be a non-empty list of numbers in [0, 1]")
    order = np.argsort(p, kind="stable")
    m = p.size
    adjusted = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * p[order]))
    out = np.empty(m)
    out[order] = adjusted
    return out


# --- frames: one model's forecasts with outturns ---

def _frame(frame, levels):
    """(q, y, dates) from a read_quantiles frame for ONE model. Refuses ungraded or mixed rows."""
    u = _levels(levels)
    if frame.empty:
        raise ValueError("no forecasts to score")
    if frame["model"].nunique() != 1:
        raise ValueError(f"one model at a time; this frame holds {sorted(frame['model'].unique())}")
    cols = [c for c in frame.columns if isinstance(c, float)]
    picked = [next((c for c in cols if abs(c - level) < TOL), None) for level in u]
    if any(c is None for c in picked) or len(cols) != u.size:
        raise ValueError("the frame's level columns don't match these levels")
    if frame["actual"].isna().any():
        raise ValueError(f"{int(frame['actual'].isna().sum())} periods have no outturn: filter and log them first")
    return frame[picked].to_numpy(dtype=float), frame["actual"].to_numpy(dtype=float), frame["settlement_date"]


def calendar_keys(frame):
    """Month ('YYYY-MM'), day type and local half-hour (tod, 0-47) for each row, matching v1's calendar."""
    dates = pd.to_datetime(frame["settlement_date"])
    grid = gbtime.sp_grid(dates.min(), dates.max())[["settlement_date", "settlement_period", "tod"]]
    keys = pd.DataFrame({"settlement_date": dates.to_numpy(), "settlement_period": frame["settlement_period"].to_numpy()})
    merged = keys.merge(grid, on=["settlement_date", "settlement_period"], how="left", validate="many_to_one")
    if merged["tod"].isna().any():
        raise ValueError("some rows have a settlement period their day doesn't have")
    return pd.DataFrame({"month": dates.dt.strftime("%Y-%m").to_numpy(),
                         "day_type": gbtime.day_type(dates),
                         "tod": merged["tod"].astype(int).to_numpy()}, index=frame.index)


def summary(frame, levels, nominals=(0.5, 0.8, 0.9)):
    """One model's headline numbers: mean daily CRPS, coverage and width per interval, days and periods."""
    q, y, dates = _frame(frame, levels)
    out = {"crps_mw": float(daily(crps_grid(q, y, levels), dates).mean()),
           "days": int(pd.Series(dates).nunique()), "periods": int(y.size)}
    for c in nominals:
        out[f"coverage_{c:.0%}"] = coverage(q, y, levels, c)
        out[f"width_{c:.0%}_mw"] = width(q, levels, c)
    return out


def breakdown(frame, levels, by, nominals=(0.5, 0.9)):
    """The checks per group: by 'month', 'day_type' or 'tod' (local half-hour). For 'where it breaks'."""
    if by not in ("month", "day_type", "tod"):
        raise ValueError("by must be 'month', 'day_type' or 'tod'")
    q, y, _ = _frame(frame, levels)
    groups = calendar_keys(frame)[by].to_numpy()
    table = pd.DataFrame({by: groups, "crps_mw": crps_grid(q, y, levels)})
    for c in nominals:
        table[f"coverage_{c:.0%}"] = covered(q, y, levels, c)
    return table.groupby(by).agg(periods=("crps_mw", "size"), **{k: (k, "mean") for k in table.columns if k != by})


def reliability(frame, levels, block=7, n_boot=2000, seed=0):
    """Hit rate per level with block-bootstrap bands over days, for the reliability diagram."""
    q, y, dates = _frame(frame, levels)
    hits = pd.DataFrame(y[:, None] <= q, index=pd.DatetimeIndex(pd.to_datetime(dates)))
    per_day, counts = hits.groupby(level=0).sum(), hits.groupby(level=0).size().to_numpy()
    rows = []
    for k, u in enumerate(_levels(levels)):
        lo, hi = block_bootstrap_ratio(per_day[k].to_numpy(), counts, block, n_boot, seed=seed)
        rows.append({"level": float(u), "hit_rate": float(hits[k].mean()), "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def gate(frame, levels, nominals=(0.5, 0.9), overall_tol=0.02, monthly_tol=0.05):
    """The calibration gate: each interval within ±2 points of nominal overall, and ±5 in every month."""
    q, y, _ = _frame(frame, levels)
    months = calendar_keys(frame)["month"].to_numpy()
    overall, failures = {}, []
    for c in nominals:
        hit = covered(q, y, levels, c)
        overall[c] = float(hit.mean())
        if abs(overall[c] - c) > overall_tol:
            failures.append(("overall", c, overall[c]))
        for month, share in pd.Series(hit).groupby(months).mean().items():
            if abs(share - c) > monthly_tol:
                failures.append((month, c, float(share)))
    return {"passed": not failures, "overall": overall, "failures": failures}


def worst_miss(result, overall_tol=0.02, monthly_tol=0.05):
    """Clarification 9's fallback: the largest distance outside its band across the gate's checks, in points.
    result: what gate returned, with the same tolerances. 0 when the gate passed."""
    return max((100 * (abs(share - c) - (overall_tol if scope == "overall" else monthly_tol))
                for scope, c, share in result["failures"]), default=0.0)


# --- the gate's checks against chance (clarification 14: secondary, never deciding a win) ---

BAND_Z = 1.96   # a 95% band, as section 4's


def month_checks(hits, periods, months, nominal, block=7, n_boot=2000, seed=0, z=BAND_Z):
    """The overall check, then one row per month: coverage against nominal ± z standard errors.

    hits, periods, months: per day, in date order. The year's standard error comes from section 4's
    block bootstrap over all the days; a month's is that times sqrt(days in the year / days in the month).
    A month is too short to measure its own noise when misses come in spells, so the year measures it.
    """
    per_day = pd.DataFrame({"hits": np.asarray(hits, dtype=float), "periods": np.asarray(periods, dtype=float),
                            "month": np.asarray(months)})
    se_year = block_bootstrap_se(per_day["hits"], per_day["periods"], block, n_boot, seed)
    rows = []
    for scope, g in [("overall", per_day), *per_day.groupby("month", sort=True)]:
        share = g["hits"].sum() / g["periods"].sum()
        half = z * se_year * np.sqrt(len(per_day) / len(g))
        rows.append({"scope": scope, "nominal": nominal, "coverage": float(share), "days": len(g),
                     "half_width": float(half), "outside": bool(abs(share - nominal) > half)})
    return pd.DataFrame(rows)


def zero_width(q, levels, nominal):
    """Whether the central interval has zero width in every period, as a point forecast's does."""
    q = np.asarray(q, dtype=float)
    i, j = _pair(_levels(levels), nominal)
    return bool((q[:, j] == q[:, i]).all())


def month_bands(frame, levels, nominals=(0.5, 0.9), block=7, n_boot=2000, seed=0):
    """Clarification 14 for one member: month_checks for each interval, from a read_quantiles frame.

    An interval with zero width in every period has no coverage to check: its rows show n/a (coverage,
    band and 'outside' missing), so the point references aren't counted as outside every band.
    """
    q, y, dates = _frame(frame, levels)
    days = pd.DataFrame({"day": pd.to_datetime(dates).to_numpy(), "month": calendar_keys(frame)["month"].to_numpy()})
    tables = []
    for c in nominals:
        per_day = days.assign(hit=covered(q, y, levels, c)).groupby("day", sort=True).agg(
            month=("month", "first"), hits=("hit", "sum"), periods=("hit", "size"))
        table = month_checks(per_day["hits"], per_day["periods"], per_day["month"], c, block, n_boot, seed)
        table["outside"] = table["outside"].astype("boolean")
        if zero_width(q, levels, c):
            table[["coverage", "half_width"]] = np.nan
            table["outside"] = pd.array([pd.NA] * len(table), dtype="boolean")
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def chance_count(table, alpha=0.05):
    """Month-checks outside their bands against the number expected by chance, with the binomial tail
    P(at least that many). Approximate: a month's two checks share their days.

    Checks showing n/a (a zero-width interval) aren't counted. With none left, every number is None: n/a.
    """
    months = table[(table["scope"] != "overall") & table["outside"].notna()]
    if months.empty:
        return {"checks": 0, "outside": None, "expected": None, "p_at_least": None}
    n, k = len(months), int(months["outside"].astype(bool).sum())
    tail = sum(math.comb(n, i) * alpha ** i * (1 - alpha) ** (n - i) for i in range(k, n + 1))
    return {"checks": n, "outside": k, "expected": n * alpha, "p_at_least": float(tail)}


# --- the kill rule (section 6) ---

def _common(frame_a, frame_b):
    keys = ["settlement_date", "settlement_period"]
    both = frame_a.merge(frame_b[keys + ["actual"]], on=keys, suffixes=("", "_b"))
    if both.empty:
        raise ValueError("the two frames share no settlement periods")
    if both[["actual", "actual_b"]].isna().any().any():
        raise ValueError("some shared periods have no outturn: filter and log them first")
    if not np.allclose(both["actual"], both["actual_b"]):
        raise ValueError("the two frames disagree on outturns: they must come from the same store")
    return both[keys]


def compare(frame_a, frame_b, levels):
    """Diebold-Mariano on daily CRPS over the periods both forecast: (mean A - B in MW, statistic, p).

    Negative means A scored lower (better). Uses score.dm_test: Newey-West, days as the unit.
    """
    keys = _common(frame_a, frame_b)
    losses = []
    for f in (frame_a, frame_b):
        sub = keys.merge(f, on=["settlement_date", "settlement_period"], how="left")
        q, y, dates = _frame(sub, levels)
        losses.append(daily(crps_grid(q, y, levels), dates).to_numpy())
    return score.dm_test(losses[0], losses[1])


def primary_tests(frames, null, contestants, levels, alpha=0.05):
    """The pre-registered kill rule. frames: {model: read_quantiles frame}.

    A contestant wins only with all three: a lower mean daily CRPS than the null, a Holm-adjusted
    p below alpha across the contestants, and the calibration gate passed.
    """
    if null not in frames or any(c not in frames for c in contestants) or not contestants:
        raise ValueError("frames must hold the null and every contestant")
    rows = []
    for c in contestants:
        diff, stat, p = compare(frames[c], frames[null], levels)
        rows.append({"contestant": c, "crps_diff_mw": diff, "dm_stat": stat, "p": p,
                     "gate_passed": gate(frames[c], levels)["passed"]})
    table = pd.DataFrame(rows)
    table["p_holm"] = holm(table["p"].to_numpy())
    table["win"] = (table["crps_diff_mw"] < 0) & (table["p_holm"] < alpha) & table["gate_passed"]
    return table
