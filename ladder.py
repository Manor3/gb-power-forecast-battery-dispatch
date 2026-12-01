"""The benchmark ladder of Spec.md, section 5: NESO as a point, climatology, dressed point forecasts.

Point-in-time by construction: day D's forecast, issued at τ on D-1, sees only days D-57 to
D-2, and only outturns published by τ. Implements the clarifications approved on 1 December
2026: local clock time, not SP number (1); bank holidays and the Christmas period count as
weekends for climatology (2); numpy's linear quantiles (3); minimum set sizes, gaps logged (4);
the ±1 hour window wraps round midnight (5). Where history comes from (6) is the run script's.

Inputs:
  panel:  backtest.build_panel output, history included: settlement_date, settlement_period,
          tod, demand_mw, publish_time. One row per settlement period.
  points: settlement_date, settlement_period, forecast_mw: out-of-sample point forecasts for
          the pool's days and the target days together.
Output: a contest frame (model, issue_time, settlement_date, settlement_period, one column per
level), ready for contest.save_validation.
"""
import numpy as np
import pandas as pd

import gbtime
import pit

SETTINGS = dict(window_days=56, newest_lag_days=2, half_width=2, min_pool=100, min_clim=10,
                quantile_method="linear", weekend_like=["weekend", "bank_holiday", "christmas"])
KEYS = ["settlement_date", "settlement_period"]
EMPTY = np.empty(0)


def window(day):
    """(oldest, newest) day graded by τ on D-1: D-57 and D-2."""
    newest = pd.Timestamp(day) - pd.Timedelta(days=SETTINGS["newest_lag_days"])
    return newest - pd.Timedelta(days=SETTINGS["window_days"] - 1), newest


def quantiles(values, levels):
    return np.quantile(values, levels, method=SETTINGS["quantile_method"])


def _frame(name, rows, levels):
    keys = pd.DataFrame([r[:3] for r in rows], columns=["issue_time", *KEYS])
    q = pd.DataFrame(np.array([r[3] for r in rows]).reshape(len(rows), len(levels)), columns=list(levels))
    return pd.concat([keys.assign(model=name), q], axis=1)


def _skipped(log, day, stage, sps, why):
    if sps:
        log.append(dict(date=pd.Timestamp(day).date().isoformat(), stage=stage, message=f"no forecast for SPs {sps}: {why}"))


def as_point(name, frame, levels):
    """A point forecast as a quantile forecast: the same value at every level."""
    rows = [(r.issue_time, r.settlement_date, r.settlement_period, np.full(len(levels), r.forecast_mw))
            for r in frame.itertuples()]
    return _frame(name, rows, levels)


def neso_point(name, ndf, days, levels, log):
    """NESO's last forecast published by τ, at every level."""
    taus = gbtime.issue_times(days)
    picked = pit.pick_vintage(ndf, taus)
    for day in taus.index.difference(pd.DatetimeIndex(picked["settlement_date"].unique())):
        log.append(dict(date=day.date().isoformat(), stage=name, message="no NDF vintage published by τ"))
    picked = picked.assign(issue_time=taus.reindex(picked["settlement_date"]).to_numpy(), forecast_mw=picked["demand_mw"])
    return as_point(name, picked, levels)


def dress(name, points, panel, days, levels, log):
    """The point forecast plus the u-quantiles of its own errors in the pool: same local clock
    time ±1 hour (wrapping round midnight), days D-57 to D-2, outturns published by τ."""
    k = np.arange(-SETTINGS["half_width"], SETTINGS["half_width"] + 1)
    err = points.merge(panel[KEYS + ["tod", "demand_mw", "publish_time"]], on=KEYS, how="inner")
    err = err[err["demand_mw"].notna() & err["forecast_mw"].notna()]
    err = err.assign(error=err["demand_mw"] - err["forecast_mw"])
    target = points.merge(panel[KEYS + ["tod"]], on=KEYS, how="inner")
    rows = []
    for day, tau in gbtime.issue_times(days).items():
        oldest, newest = window(day)
        pool = err[(err["settlement_date"] >= oldest) & (err["settlement_date"] <= newest) & (err["publish_time"] <= tau)]
        by_tod = {t: g["error"].to_numpy() for t, g in pool.groupby("tod")}
        today = target[target["settlement_date"] == day]
        if today.empty:
            log.append(dict(date=day.date().isoformat(), stage=name, message="no point forecast to dress"))
            continue
        thin, missing = [], []
        for r in today.itertuples():
            if not np.isfinite(r.forecast_mw):
                missing.append(int(r.settlement_period))
                continue
            values = np.concatenate([by_tod.get((r.tod + j) % 48, EMPTY) for j in k])
            if values.size < SETTINGS["min_pool"]:
                thin.append(int(r.settlement_period))
                continue
            rows.append((tau, day, r.settlement_period, r.forecast_mw + quantiles(values, levels)))
        _skipped(log, day, name, missing, "no point forecast")
        _skipped(log, day, name, thin, f"fewer than {SETTINGS['min_pool']} errors in the pool")
    return _frame(name, rows, levels)


def climatology(name, panel, days, levels, log):
    """The u-quantiles of INDO itself: same local half-hour, same kind of day (weekday, or
    weekend-like), days D-57 to D-2, outturns published by τ."""
    hist = panel[panel["demand_mw"].notna()]
    dates = pd.DatetimeIndex(hist["settlement_date"].unique())
    kind = dict(zip(dates, np.isin(gbtime.day_type(dates), SETTINGS["weekend_like"])))
    hist = hist.assign(weekend_like=hist["settlement_date"].map(kind).to_numpy(dtype=bool))
    grid = gbtime.sp_grid(days[0], days[-1])
    rows = []
    for day, tau in gbtime.issue_times(days).items():
        oldest, newest = window(day)
        like = bool(np.isin(gbtime.day_type([day])[0], SETTINGS["weekend_like"]))
        pool = hist[(hist["settlement_date"] >= oldest) & (hist["settlement_date"] <= newest)
                    & (hist["publish_time"] <= tau) & (hist["weekend_like"] == like)]
        by_tod = {t: g["demand_mw"].to_numpy() for t, g in pool.groupby("tod")}
        thin = []
        for r in grid[grid["settlement_date"] == day].itertuples():
            values = by_tod.get(r.tod, EMPTY)
            if values.size < SETTINGS["min_clim"]:
                thin.append(int(r.settlement_period))
                continue
            rows.append((tau, day, r.settlement_period, quantiles(values, levels)))
        _skipped(log, day, name, thin, f"fewer than {SETTINGS['min_clim']} past values")
    return _frame(name, rows, levels)
