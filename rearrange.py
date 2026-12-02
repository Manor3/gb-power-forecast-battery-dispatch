"""Sorting quantile rows (Spec.md section 1): every row is sorted before it's stored.

Its own module so that a contestant's config locks only this, not the scoring code in
calibration.py: a forecaster's lock should cover what makes its numbers, nothing else.
"""
import numpy as np


def rearrange(q):
    """Sort each row into a valid quantile function. Returns (sorted q, share of rows that had crossed).

    Sorting a crossed pair lowers the summed pinball loss for every outturn, so it never hurts a score.
    """
    q = np.asarray(q, dtype=float)
    if q.ndim != 2 or q.size == 0 or not np.isfinite(q).all():
        raise ValueError("q must be a non-empty 2-D array of finite values")
    crossed = (np.diff(q, axis=1) < 0).any(axis=1)
    return np.sort(q, axis=1), float(crossed.mean())
