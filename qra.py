"""qra_v1 (Spec.md section 5, decision 5): linear quantile regression of INDO on v1's forecast.

    q_u = β0(u, b) + β1(u, b) × v1,   one fit per level u and per 4-hour block b of the local day

Dressing v1 is the special case β1 = 1; QRA frees the slope. Each fit is a linear programme,
solved with HiGHS through scikit-learn's QuantileRegressor with no penalty (its default
alpha=1.0 is an L1 penalty, which is wrong here).

Point-in-time, as v1: the coefficients are refitted once a month, at τ on the month's first
day, on the days graded by then: D-366 to D-2 of that first day (365 days), using only
outturns published by τ. Every day of the month then uses that month's fit. Rows are sorted
before they're returned, and the share that crossed is logged.

Inputs, as ladder.dress:
  points: settlement_date, settlement_period, forecast_mw: v1's out-of-sample forecasts for the
          training window and the target days together (where they come from: clarification 8).
  panel:  backtest.build_panel output: settlement_date, settlement_period, tod, demand_mw, publish_time.
Output: a contest frame (model, issue_time, settlement_date, settlement_period, one column per level).
"""
import warnings

import numpy as np
import pandas as pd
import scipy   # noqa: F401  locked on purpose: the highs solver is scipy's linprog, so its version moves the numbers
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import QuantileRegressor

import gbtime
from rearrange import rearrange

SETTINGS = dict(window_days=365, newest_lag_days=2, block_hours=4, refit="monthly",
                alpha=0.0, solver="highs", fit_intercept=True, min_block_rows=100)
KEYS = ["settlement_date", "settlement_period"]


def window(day, settings=SETTINGS):
    """(oldest, newest) day graded by τ on D-1, for a fit made for day D: D-366 and D-2."""
    newest = pd.Timestamp(day) - pd.Timedelta(days=settings["newest_lag_days"])
    return newest - pd.Timedelta(days=settings["window_days"] - 1), newest


def block(tod, settings=SETTINGS):
    """The 4-hour block of the local day (0 = 00:00-03:59, ..., 5 = 20:00-23:59), from tod."""
    return np.asarray(tod) // (2 * settings["block_hours"])


def n_blocks(settings=SETTINGS):
    return 24 // settings["block_hours"]


def fit(x, y, levels, settings=SETTINGS):
    """(K, 2) array: the intercept and slope at each level. A solve that fails raises, never warns."""
    x = np.asarray(x, dtype=float).reshape(-1, 1)
    y = np.asarray(y, dtype=float)
    coef = np.empty((len(levels), 2))
    for k, u in enumerate(levels):
        model = QuantileRegressor(quantile=float(u), alpha=settings["alpha"], solver=settings["solver"],
                                  fit_intercept=settings["fit_intercept"])
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model.fit(x, y)
        coef[k] = model.intercept_, model.coef_[0]
    return coef


def _training(data, day, tau, settings):
    oldest, newest = window(day, settings)
    rows = data[data["settlement_date"].between(oldest, newest) & (data["publish_time"] <= tau)
                & data["demand_mw"].notna() & data["forecast_mw"].notna()]
    return rows, oldest, newest


def forecast(name, points, panel, days, levels, log, settings=SETTINGS):
    """Quantiles for every period of days that has a v1 forecast; gaps are logged, not filled."""
    levels = list(levels)
    data = points.merge(panel[KEYS + ["tod", "demand_mw", "publish_time"]], on=KEYS, how="inner")
    data = data.assign(block=block(data["tod"], settings))
    taus = gbtime.issue_times(days)
    keys, values = [], []
    for _, month in taus.groupby(taus.index.to_period("M")):
        first, refit_tau = month.index[0], month.iloc[0]
        train, oldest, newest = _training(data, first, refit_tau, settings)
        counts = train["block"].value_counts().reindex(range(n_blocks(settings)), fill_value=0)
        if counts.min() < settings["min_block_rows"]:
            raise ValueError(f"{name}: block(s) {counts[counts < settings['min_block_rows']].index.tolist()} have "
                             f"fewer than {settings['min_block_rows']} training rows at {refit_tau}: "
                             f"is v1's history long enough?")
        coef = np.stack([fit(g["forecast_mw"], g["demand_mw"], levels, settings)
                         for _, g in train.groupby("block", sort=True)])   # (blocks, K, 2)
        median = coef[:, levels.index(0.5), 1] if 0.5 in levels else coef[:, len(levels) // 2, 1]
        log.append(dict(date=first.date().isoformat(), stage="refit",
                        message=f"{name}: fitted at {refit_tau:%Y-%m-%d %H:%M}Z on {len(train):,} rows from "
                                f"{train['settlement_date'].nunique()} days ({oldest:%Y-%m-%d} to {newest:%Y-%m-%d}), "
                                f"fewest in a block {counts.min():,}; median slope by block "
                                + ", ".join(f"{s:.3f}" for s in median)))
        for day, tau in month.items():
            today = data[data["settlement_date"] == day]
            if today.empty:
                log.append(dict(date=day.date().isoformat(), stage=name, message="no v1 forecast for the day"))
                continue
            gap = today["forecast_mw"].isna().to_numpy()
            if gap.any():
                log.append(dict(date=day.date().isoformat(), stage=name,
                                message=f"no forecast for SPs {today['settlement_period'][gap].astype(int).tolist()}: "
                                        f"no v1 forecast"))
            today = today[~gap]
            b = today["block"].to_numpy()
            x = today["forecast_mw"].to_numpy()
            values.append(coef[b, :, 0] + coef[b, :, 1] * x[:, None])
            keys.append(today[KEYS].assign(issue_time=tau))
    if not values:
        raise ValueError(f"{name}: no v1 forecasts on any target day")
    q, crossed = rearrange(np.vstack(values))
    log.append(dict(date=pd.Timestamp(days[0]).date().isoformat(), stage=name,
                    message=f"rows sorted before storing: {crossed:.2%} had crossed"))
    print(f"  {name}: {crossed:.2%} of rows had crossed quantiles and were sorted")
    frame = pd.concat(keys, ignore_index=True)[["issue_time", *KEYS]]
    return pd.concat([frame.assign(model=name), pd.DataFrame(q, columns=levels)], axis=1)
