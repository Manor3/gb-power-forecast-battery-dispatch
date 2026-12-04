"""The support check (Spec.md section 7, clarification 15): test periods whose weather sits outside v1's training data.

At each of v1's monthly refits, the training rows are the rows v1 is fitted on, with the reanalysis temp, ghi and wind
it is fitted with, and the test rows are that month's periods, with the forecast values v1 used at τ. Each driver is
standardised on the training rows. A period is out of support when its distance to the 10th-nearest training row is
above the 99th percentile of the training rows' own leave-one-out 10th-neighbour distances. Descriptive: the report
never decides a win.

Pure: no network and no files. run_contest reads the cache and the store, and prints.
"""
import numpy as np
import pandas as pd
from common_support import support_radius
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

import backtest
import calibration
import gbm
import gbtime
import pit

DRIVERS = ["temp", "ghi", "wind"]   # v1's weather features, weighted across sites as v1's are
K = 10                              # the 10th-nearest training row
PCTL = 99                           # the threshold: training rows beyond it are 1% of them
KEYS = ["settlement_date", "settlement_period"]


def threshold(train):
    """The 99th percentile (numpy's linear) of the training rows' leave-one-out 10th-neighbour distances.

    support_radius measures each row against all of them, itself included, so its k-th neighbour is the
    (k - 1)-th other row: k = K + 1 gives the 10th other row.
    """
    return float(support_radius(np.asarray(train, dtype=float), k=K + 1, pctl=PCTL))


def distances(train, test):
    """Each test row's Euclidean distance to its 10th-nearest training row."""
    return NearestNeighbors(n_neighbors=K).fit(np.asarray(train, dtype=float)).kneighbors(
        np.asarray(test, dtype=float))[0][:, -1]


def check(train, test):
    """One refit: (each test row's distance, the threshold), on drivers standardised by the training rows.
    train, test: frames holding DRIVERS, without gaps."""
    scaler = StandardScaler().fit(train[DRIVERS].to_numpy(dtype=float))
    r, c = scaler.transform(train[DRIVERS].to_numpy(dtype=float)), scaler.transform(test[DRIVERS].to_numpy(dtype=float))
    return distances(r, c), threshold(r)


def flags(outturn, wx_act, wx_fc, test_days, train_start, log, issue_at=gbtime.ISSUE_TIME):
    """Every test period with all three forecast drivers: its distance, its refit's threshold, and whether it's
    out of support. A row missing a driver, training or test, is left out and logged.

    The inputs are run_backtest's, and the training rows are picked exactly as it picks them at each refit.
    """
    test_days = pd.DatetimeIndex(sorted({pd.Timestamp(d) for d in test_days})).as_unit("ns")
    panel = backtest.build_panel(outturn, outturn["settlement_date"].min(), test_days.max())
    X_train, info_train, X_test, _ = backtest.features(panel, wx_act, wx_fc, issue_at)
    info_fit = gbm.row_info(info_train, gbm.FEATURE_SETS["v1"])
    target = panel["demand_mw"] - panel["naive"]
    eligible = (panel["settlement_date"] >= pd.Timestamp(train_start)) & target.notna()
    taus = gbtime.issue_times(test_days, issue_at)
    out = []
    for _, month in test_days.to_series().groupby(test_days.to_period("M")):
        refit_tau = taus[month.iloc[0]]
        fit_rows = eligible & pit.trainable(panel["publish_time"], info_fit, refit_tau)
        in_month = panel["settlement_date"].isin(month)
        test = pd.concat([panel.loc[in_month, KEYS], X_test.loc[in_month, DRIVERS]], axis=1)
        out.append(check_month(X_train.loc[fit_rows, DRIVERS], test, log, month.iloc[0]))
    out = [f for f in out if f is not None]
    if not out:
        raise ValueError("no test period has all three drivers: nothing to check")
    return pd.concat(out, ignore_index=True)


def check_month(train, test, log, day):
    """One refit: rows missing a driver left out and logged, then each test period's distance and the threshold.
    None when no test period is left."""
    train_ok, test_ok = train.dropna(subset=DRIVERS), test.dropna(subset=DRIVERS)
    left_out = (len(train) - len(train_ok), len(test) - len(test_ok))
    if any(left_out):
        log.append(dict(date=pd.Timestamp(day).date().isoformat(), stage="support",
                        message=f"left out for want of temp, ghi or wind: {left_out[0]:,} training rows, "
                                f"{left_out[1]:,} test periods"))
    if test_ok.empty:
        return None
    d, limit = check(train_ok, test_ok)
    return test_ok[KEYS].assign(distance=d, threshold=limit, out_of_support=d > limit,
                                training_rows=len(train_ok), training_left_out=left_out[0])


def counts(flagged):
    """Periods and days out of support, and their share against the 1% expected if the test weather were like the
    training weather."""
    out = flagged[flagged["out_of_support"]]
    return {"periods": len(flagged), "periods_out": len(out), "share_out": len(out) / len(flagged),
            "expected_share": (100 - PCTL) / 100, "days_out": int(out["settlement_date"].nunique())}


def report(frames, flagged, levels, nominals=(0.5, 0.8, 0.9)):
    """Clarification 15's table: for every member, CRPS and coverage in support and out of it.

    frames: {member: graded read_quantiles frame}. Periods the check left out are in neither group. A zero-width
    interval has no coverage to check: n/a (NaN), as in clarification 14.
    """
    tags = flagged[KEYS + ["out_of_support"]]
    rows = []
    for member, frame in frames.items():
        tagged = frame.merge(tags, on=KEYS, how="left", validate="one_to_one")
        for where, out in (("in support", False), ("out of support", True)):
            part = tagged[tagged["out_of_support"].eq(out)].drop(columns="out_of_support")
            row = {"member": member, "where": where, "periods": len(part), "days": int(part["settlement_date"].nunique()),
                   "crps_mw": np.nan, **{f"coverage_{c:.0%}": np.nan for c in nominals}}
            if len(part):
                s = calibration.summary(part, levels, nominals)
                row["crps_mw"] = s["crps_mw"]
                q = part[list(levels)].to_numpy(dtype=float)
                for c in nominals:
                    if not calibration.zero_width(q, levels, c):
                        row[f"coverage_{c:.0%}"] = s[f"coverage_{c:.0%}"]
            rows.append(row)
    return pd.DataFrame(rows)
