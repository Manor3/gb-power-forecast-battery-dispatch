"""The cache gives back exactly what was fetched: every float, bit for bit."""
import numpy as np
import pandas as pd

import loaders


def test_the_cache_round_trips_floats_exactly(tmp_path):
    rng = np.random.default_rng(0)
    n = 20_000
    indo = pd.DataFrame({
        "settlement_date": pd.Timestamp("2024-01-01"), "settlement_period": np.arange(1, n + 1) % 48 + 1,
        "demand_mw": rng.normal(30_000, 5_000, n),          # 17 significant digits, the hard case
        "publish_time": pd.Timestamp("2024-01-01 00:45", tz="UTC")})
    weather = pd.DataFrame({"time_utc": pd.Timestamp("2024-01-01", tz="UTC"), "variable": "temp",
                            "value": np.concatenate([rng.normal(10, 6, n // 2), np.round(rng.normal(10, 6, n // 2), 1)]),
                            "site": "london"})
    for df, kind in ((indo, "indo"), (weather, "weather")):
        path = tmp_path / f"{kind}.csv"
        loaders.save(df, path, ok=True)
        back = loaders.read_cached(path, kind)
        column = "demand_mw" if kind == "indo" else "value"
        assert np.array_equal(back[column].to_numpy(), df[column].to_numpy())


def test_an_unsettled_month_is_not_cached(tmp_path):
    loaders.save(pd.DataFrame({"x": [1.0]}), tmp_path / "recent.csv", ok=False)
    assert not (tmp_path / "recent.csv").exists()
