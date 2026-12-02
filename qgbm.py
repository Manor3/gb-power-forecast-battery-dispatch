"""qgbm_v1 (Spec.md section 5, decision 6): LightGBM with quantile loss, one model per level.

One change from v1 at a time: v1's 18 features, v1's target (y minus the naive), and every
entry of gbm.PARAMS, except objective="quantile" with alpha=u. Refitted monthly at τ on the
month's first day, on the expanding window from 2022-01-01, exactly as v1.

backtest.run_backtest always fits with one set of params and both it and gbm.py are locked,
so this is v1's loop, rewritten here around their functions without editing them. The proof
that it is v1's loop: with v1's own params at every level (params_at=lambda u: gbm.PARAMS),
forecast() reproduces backtest.run_backtest's gbm_v1 forecasts exactly (test_qgbm.py).

The quantile of y is the naive plus the quantile of y minus the naive: the naive is known at τ.
A period with no naive or no point-in-time weather gets no row, as in v1; each gap is logged.
Rows are sorted before they're returned, and the share that crossed is logged.
"""
import numpy as np
import pandas as pd

import backtest
import gbm
import gbtime
import pit
from rearrange import rearrange

SETTINGS = dict(version="v1", objective="quantile", alpha="the level u",
                other_params="gbm.PARAMS, unchanged", refit="monthly")
KEYS = ["settlement_date", "settlement_period"]


def quantile_params(u):
    """v1's params with quantile loss at level u: the one change from v1."""
    return {**gbm.PARAMS, "objective": "quantile", "alpha": float(u)}


def forecast(name, outturn, wx_act, wx_fc, test_days, train_start, levels, log,
             params_at=quantile_params, version="v1", issue_at=gbtime.ISSUE_TIME):
    """A contest frame for every period of test_days that v1 would forecast.

    Inputs as backtest.run_backtest: outturn from at least 14 days before train_start,
    reanalysis over the whole history, weather forecasts for test_days.
    """
    levels = list(levels)
    test_days = pd.DatetimeIndex(sorted({pd.Timestamp(d) for d in test_days})).as_unit("ns")
    panel = backtest.build_panel(outturn, outturn["settlement_date"].min(), test_days.max())
    X_train, info_train, X_test, info_test = backtest.features(panel, wx_act, wx_fc, issue_at)

    feats = gbm.FEATURE_SETS[version]
    wx_feats = [f for f in feats if f in gbm.WEATHER]
    info_fit, info_fc = gbm.row_info(info_train, feats), gbm.row_info(info_test, feats)
    target = panel["demand_mw"] - panel["naive"]
    eligible = (panel["settlement_date"] >= pd.Timestamp(train_start)) & target.notna()
    taus = gbtime.issue_times(test_days, issue_at)
    rows_of = {pd.Timestamp(k): v for k, v in panel.groupby("settlement_date").indices.items()}
    keys, values = [], []

    for _, month in test_days.to_series().groupby(test_days.to_period("M")):
        refit_tau = taus[month.iloc[0]]
        fit_rows = eligible & pit.trainable(panel["publish_time"], info_fit, refit_tau)
        if fit_rows.sum() < backtest.MIN_TRAIN_ROWS:
            raise ValueError(f"only {int(fit_rows.sum())} trainable rows at {refit_tau}: is the history long enough?")
        X_fit, y_fit = X_train.loc[fit_rows, feats], target[fit_rows]
        models = [gbm.fit(X_fit, y_fit, params_at(u)) for u in levels]
        newest = panel.loc[fit_rows, "start_utc"].max()
        log.append(dict(date=month.iloc[0].date().isoformat(), stage="refit",
                        message=f"{name}: {len(models)} models fitted at {refit_tau:%Y-%m-%d %H:%M}Z on "
                                f"{int(fit_rows.sum())} rows, newest {newest:%Y-%m-%d %H:%M}Z"))

        for day in month:
            tau, pos, d = taus[day], rows_of[day], day.date().isoformat()
            sps = panel["settlement_period"].to_numpy()[pos]
            naive_today = panel["naive"].to_numpy()[pos]
            pit.assert_no_leak(panel["naive_info"].iloc[pos], tau, f"naive {d}")
            pit.assert_no_leak(info_fc.iloc[pos], tau, f"{name} {d}")

            X_day = X_test.iloc[pos][feats]
            pred = naive_today[:, None] + np.column_stack([m.predict(X_day) for m in models])
            missing = np.isnan(naive_today)
            if missing.any():
                log.append(dict(date=d, stage=name, message=f"no D-7 outturn for SPs {sps[missing].tolist()}"))
            if wx_feats:
                no_wx = X_day[wx_feats].isna().any(axis=1).to_numpy()
                if no_wx.any():
                    log.append(dict(date=d, stage=name, message=f"no point-in-time weather for SPs {sps[no_wx].tolist()}"))
                pred[no_wx] = np.nan
            ok = np.isfinite(pred).all(axis=1)
            values.append(pred[ok])
            keys.append(pd.DataFrame({"issue_time": tau, "settlement_date": day, "settlement_period": sps[ok]}))

    q = np.vstack(values)
    if not len(q):
        raise ValueError(f"{name}: no forecasts on any target day")
    q, crossed = rearrange(q)
    log.append(dict(date=test_days[0].date().isoformat(), stage=name,
                    message=f"rows sorted before storing: {crossed:.2%} had crossed"))
    print(f"  {name}: {crossed:.2%} of rows had crossed quantiles and were sorted")
    frame = pd.concat(keys, ignore_index=True)
    return pd.concat([frame.assign(model=name), pd.DataFrame(q, columns=levels)], axis=1)
