"""cqr_v1 (Spec.md section 5, decision 7, clarifications 7, 8 and 11): conformalised quantile
regression on the base's quantiles, with adaptive conformal inference (ACI).

For each pair (u, 1 - u) with u <= 0.45, on day D:
  scores  s = max(q_u - y, y - q_{1-u}) on every period of the base's forecasts for days D-57 to
          D-2, with the outturn published by τ: n scores.
  shift   c = the k-th smallest score, k = ceil((n + 1)(1 - α_t)); k > n uses the largest, k < 1
          the smallest (clarification 11a). α_t itself is never clipped.
  output  q_u - c and q_{1-u} + c. The median stays put. Rows are sorted again before they're
          returned, and the share that crossed is logged.
  ACI     α_{t+1} = α_t + γ (α - err_t), γ = 0.005, target α = 2u, starting at α on the run's
          first day. Day d is graded at τ of day d + 2: err_d is the share of d's periods
          outside [q_u, q_{1-u}] of the row returned for d, ends counting as inside, among
          periods with an outturn published by that τ. A day with none leaves α unchanged
          (clarification 11c).
  thin    fewer than 100 scores means no forecast for the day, logged (clarification 11b).

Pure: forecast() is a function of the base's rows, the outturns and the days, so a run on
any prefix of the days returns exactly the same rows for them. The test stage relies on
this: it replays 2025 and checks the replay against the stored rows (clarification 7), and
runs ACI on from 1 January 2025 without a restart.

Inputs:
  base:  KEYS and one column per level: the base's sorted quantiles, for the pool's days and the
         target days (warm-up rows included).
  panel: backtest.build_panel output: settlement_date, settlement_period, demand_mw, publish_time.
Output: (contest frame, ACI path: one row per target day with α_t per pair as used that day).
"""
import math

import numpy as np
import pandas as pd

import gbtime
from rearrange import rearrange

SETTINGS = dict(window_days=56, newest_lag_days=2, gamma=0.005, min_scores=100, max_pair_level=0.45,
                rank="ceil((n + 1)(1 - alpha_t)); above n the largest, below 1 the smallest",
                start="alpha = 2u on the run's first day", err="returned row, ends inside, outturns published by tau")
KEYS = ["settlement_date", "settlement_period"]
RANK_TOL = 1e-9   # (n + 1)(1 - α) that is a whole number in exact arithmetic must not round up a rank


def window(day, settings=SETTINGS):
    """(oldest, newest) day graded by τ on D-1: D-57 and D-2."""
    newest = pd.Timestamp(day) - pd.Timedelta(days=settings["newest_lag_days"])
    return newest - pd.Timedelta(days=settings["window_days"] - 1), newest


def pairs(levels, settings=SETTINGS):
    """[(u, 1 - u)] for u <= 0.45 on the grid, each matched to its partner level."""
    levels = list(levels)
    out = []
    for u in levels:
        if u <= settings["max_pair_level"] + 1e-9:
            partner = [v for v in levels if abs(v - (1 - u)) < 1e-9]
            if not partner:
                raise ValueError(f"level {u} has no partner {1 - u:g} on the grid")
            out.append((u, partner[0]))
    return out


def rank(n, alpha):
    """k = ceil((n + 1)(1 - α)), 1-based, before clarification 11a's clamping."""
    return math.ceil((n + 1) * (1 - alpha) - RANK_TOL)


def shift(scores, alpha):
    """The k-th smallest score; k above n gives the largest, below 1 the smallest (clarification 11a)."""
    s = np.sort(np.asarray(scores, dtype=float))
    if s.size == 0:
        raise ValueError("no scores")
    k = min(max(rank(s.size, alpha), 1), s.size)
    return float(s[k - 1])


def _graded(frame, panel, tau):
    """frame's rows with an outturn published by τ, and that outturn as 'y'."""
    rows = frame.merge(panel[KEYS + ["demand_mw", "publish_time"]], on=KEYS, how="inner")
    rows = rows[rows["demand_mw"].notna() & (rows["publish_time"] <= tau)]
    return rows.rename(columns={"demand_mw": "y"})


def forecast(name, base, panel, days, levels, log, settings=SETTINGS):
    levels = list(levels)
    ps = pairs(levels, settings)
    base = base[KEYS + levels]
    taus = gbtime.issue_times(days)
    alpha = {u: 2 * u for u, _ in ps}
    returned, path, crossed = {}, [], 0
    for day, tau in taus.items():
        d = day.date().isoformat()
        graded_day = day - pd.Timedelta(days=settings["newest_lag_days"])   # graded for the first time at this τ
        if graded_day in returned:
            g = _graded(returned[graded_day], panel, tau)
            if g.empty:
                log.append(dict(date=d, stage=name, message=f"{graded_day.date()} has no graded period: α unchanged"))
            else:
                for u, v in ps:
                    err = 1.0 - float(((g[u] <= g["y"]) & (g["y"] <= g[v])).mean())
                    alpha[u] += settings["gamma"] * (2 * u - err)
        path.append({"settlement_date": day, **{u: alpha[u] for u, _ in ps}})

        today = base[base["settlement_date"] == day]
        if today.empty:
            log.append(dict(date=d, stage=name, message="no base forecast for the day"))
            continue
        oldest, newest = window(day, settings)
        pool = _graded(base[base["settlement_date"].between(oldest, newest)], panel, tau)
        if len(pool) < settings["min_scores"]:
            log.append(dict(date=d, stage=name, message=f"{len(pool)} scores in the pool, fewer than "
                                                         f"{settings['min_scores']}: no forecast"))
            continue
        q = today[levels].to_numpy(dtype=float).copy()
        for u, v in ps:
            scores = np.maximum(pool[u].to_numpy() - pool["y"].to_numpy(), pool["y"].to_numpy() - pool[v].to_numpy())
            c = shift(scores, alpha[u])
            q[:, levels.index(u)] -= c
            q[:, levels.index(v)] += c
        q, share = rearrange(q)   # sorted now: ACI grades the row that was returned
        crossed += round(share * len(q))
        returned[day] = pd.concat([today[KEYS].reset_index(drop=True),
                                   pd.DataFrame(q, columns=levels)], axis=1).assign(issue_time=tau)

    if not returned:
        raise ValueError(f"{name}: no forecast on any target day")
    frame = pd.concat(returned.values(), ignore_index=True)
    share = crossed / len(frame)
    log.append(dict(date=taus.index[0].date().isoformat(), stage=name,
                    message=f"rows sorted before storing: {share:.2%} had crossed"))
    print(f"  {name}: {share:.2%} of rows had crossed quantiles and were sorted")
    path = pd.DataFrame(path)
    for month_first in path.groupby(path["settlement_date"].dt.to_period("M")).head(1).itertuples(index=False):
        log.append(dict(date=month_first.settlement_date.date().isoformat(), stage=name,
                        message="ACI α by pair: " + ", ".join(f"{u:g} {a:.4f}" for (u, _), a in zip(ps, month_first[1:]))))
    return frame[["issue_time", *KEYS]].assign(model=name).join(frame[levels]), path
