"""Fetching and caching: INDO, weather and NESO's NDF, a whole calendar month per cache file.

Moved here from run_session2.py so the contest's lock covers this code too: it decides which
data every forecaster sees. Session 2 calls the same functions with its own cache folder.
"""
from datetime import date, timedelta
from pathlib import Path
import time

import pandas as pd
import requests

import elexon
import gbm
import gbtime
import weather

DATA = Path("data")


def with_retry(fn, *args, attempts=3, wait=2.0):
    """Retry network errors only: a missing settlement period won't fix itself."""
    for attempt in range(1, attempts + 1):
        try:
            return fn(*args)
        except requests.RequestException:
            if attempt == attempts:
                raise
            time.sleep(wait * attempt)


def months(start, end):
    """(first, last) day of each whole calendar month touching start..end. Caches hold whole months."""
    m, last = pd.Period(start, "M"), pd.Period(end, "M")
    while m <= last:
        yield m.start_time.date(), m.end_time.date()
        m += 1


def settled(month_end, delay_days=7):
    """Only cache a month once nothing in it can still change (ERA5 arrives about 5 days late)."""
    return month_end < date.today() - timedelta(days=delay_days)


def read_cached(path, kind):
    # round_trip parses each float exactly as written. pandas' default parser can land one bit off
    # for 17-digit values on some platforms, enough to change LightGBM's trees. Real feeds (whole
    # MW, one-decimal weather) read the same either way.
    df = pd.read_csv(path, float_precision="round_trip")
    if kind == "weather":
        df["time_utc"] = pd.to_datetime(df["time_utc"], utc=True).astype("datetime64[ns, UTC]")
        return df
    df["settlement_date"] = pd.to_datetime(df["settlement_date"]).astype("datetime64[ns]")
    df["publish_time"] = pd.to_datetime(df["publish_time"], utc=True).astype("datetime64[ns, UTC]")
    return df


def save(df, path, ok):
    if ok:
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)


def load_indo(start, end, log, data=DATA):
    frames = []
    for m0, m1 in months(start, end):
        path = data / "indo" / f"{m0:%Y-%m}.csv"
        if path.exists():
            frames.append(read_cached(path, "indo"))
            continue
        print(f"  INDO {m0:%Y-%m}")
        df = with_retry(elexon.fetch_indo, m0, m1)
        save(df, path, settled(m1))
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df = df[df["settlement_date"].between(pd.Timestamp(start), pd.Timestamp(end))].reset_index(drop=True)
    for day, (missing, extra) in elexon.missing_periods(df, start, end).items():
        note = f"missing SPs {missing}" + (f"; unexpected SPs {extra}" if extra else "")
        log.append(dict(date=day.isoformat(), stage="indo", message=note))
    return df


def load_weather(kind, start, end, log, data=DATA):
    """Half-hourly national weather for every SP of start..end, with each value's info_time."""
    grid = gbtime.sp_grid(start, end)
    first = grid["start_utc"].min().date()  # in summer, SP 1 starts at 23:00 UTC the day before
    last = (grid["start_utc"].max() + pd.Timedelta(hours=2)).date()  # the last SP interpolates into the next hour
    frames = []
    for m0, m1 in months(first, last):
        path = data / "weather" / f"{kind}_{m0:%Y-%m}.csv"
        if path.exists():
            frames.append(read_cached(path, "weather"))
            continue
        print(f"  weather {kind} {m0:%Y-%m}")
        df = with_retry(weather.fetch_sites, kind, m0, m1)
        save(df, path, settled(m1))
        frames.append(df)
    hourly = weather.national(pd.concat(frames, ignore_index=True))
    hh = weather.to_half_hourly(hourly, grid["start_utc"])
    hh["info_time"] = weather.info_time(kind, hh.index)
    gaps = hh[gbm.WEATHER_VARS].isna().any(axis=1)
    if gaps.any():
        days = sorted(set(grid.loc[gaps.to_numpy(), "settlement_date"].dt.date))
        log.append(dict(date="", stage=f"weather {kind}",
                        message=f"{int(gaps.sum())} SPs on {len(days)} days without data, from {days[0]} to {days[-1]}"))
    return hh


def load_ndf(start, end, log, data=DATA):
    frames = []
    for m0, m1 in months(start, end):
        path = data / "ndf" / f"{m0:%Y-%m}.csv"
        if path.exists():
            frames.append(read_cached(path, "ndf"))
            continue
        print(f"  NDF {m0:%Y-%m}")
        month, failed = [], False
        for day in pd.date_range(m0, m1, freq="D").date:
            try:
                month.append(with_retry(elexon.fetch_ndf_vintages, day))
            except (requests.RequestException, ValueError, KeyError) as err:
                failed = True
                log.append(dict(date=day.isoformat(), stage="ndf fetch", message=str(err)))
        month = [f for f in month if len(f)]
        df = pd.concat(month, ignore_index=True) if month else elexon.parse_ndf([])
        save(df, path, settled(m1) and not failed)  # a month with a failed day is fetched again next run
        frames.append(df)
    frames = [f for f in frames if len(f)]
    if not frames:
        return elexon.parse_ndf([])
    df = pd.concat(frames, ignore_index=True)
    return df[df["settlement_date"].between(pd.Timestamp(start), pd.Timestamp(end))].reset_index(drop=True)
