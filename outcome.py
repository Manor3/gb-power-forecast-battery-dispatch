"""The contest's outcome (Spec.md section 6; clarifications 14 and 15): every number the test is judged by.

Pure: it computes from graded read_quantiles frames, {member: frame}. run_contest reads the store and the cache,
prints and saves. Only the primary test decides; everything else is reported beside it and decides nothing.
Roles map each family to its frozen member's name (qgbm_v1b plays qgbm_v1 if it was frozen).
"""
import numpy as np
import pandas as pd

import calibration

NULL = "dressed_v1"
CONTESTANTS = ("qra_v1", "qgbm_v1", "cqr_v1")
SECONDARY = ("dressed_neso", "dressed_naive", "clim")   # the bar, the floor and the sanity check
NULL_RESULT = "modelling the quantiles added nothing beyond dressing v1 with its own past errors"
BREAK_TOL = 0.05                                        # section 6: where it breaks, ±5 points as the gate's months
NOMINALS = (0.5, 0.8, 0.9)


def graded(frame, log, label):
    """The rows with an outturn. The rest are dropped and logged (HANDOVER section 6, step 3)."""
    keep = frame["actual"].notna()
    if not keep.all():
        log.append(dict(date="", stage=label, message=f"{int((~keep).sum()):,} periods without an outturn: not scored"))
    return frame[keep].reset_index(drop=True)


def spread(frame, levels, nominal):
    """Whether the interval has any width: a zero-width interval has no coverage to check (n/a)."""
    return not calibration.zero_width(frame[list(levels)].to_numpy(dtype=float), levels, nominal)


def headline(frames, levels):
    """Per member: mean daily CRPS, coverage and mean width of each interval (sharpness), days and periods."""
    rows = []
    for member, frame in frames.items():
        s = calibration.summary(frame, levels, NOMINALS)
        for c in NOMINALS:
            if not spread(frame, levels, c):
                s[f"coverage_{c:.0%}"] = np.nan
        rows.append({"member": member, **s})
    return pd.DataFrame(rows)


def primary(frames, roles, levels, alpha=0.05):
    """The kill rule: each contestant against the null on daily CRPS (DM, Holm across the three) and the gate.
    Returns (table, verdict)."""
    table = calibration.primary_tests(frames, roles[NULL], [roles[c] for c in CONTESTANTS], levels, alpha)
    winners = table.loc[table["win"], "contestant"].tolist()
    if not winners:
        return table, NULL_RESULT
    return table, f"{', '.join(winners)} beat{'s' if len(winners) == 1 else ''} {roles[NULL]}"


def gates(frames, levels):
    """The gate for every member with intervals: overall coverage, the checks it fails and its worst miss."""
    rows = []
    for member, frame in frames.items():
        if not (spread(frame, levels, 0.5) and spread(frame, levels, 0.9)):
            continue
        g = calibration.gate(frame, levels)
        rows.append({"member": member, "passed": g["passed"], "coverage_50%": g["overall"][0.5],
                     "coverage_90%": g["overall"][0.9], "failed_checks": len(g["failures"]),
                     "worst_miss_points": calibration.worst_miss(g),
                     "failures": "; ".join(f"{where} {c:.0%}: {share:.1%}" for where, c, share in g["failures"])})
    return pd.DataFrame(rows)


def secondary(frames, roles, levels):
    """Reported without correction: every member against the bar, the floor and clim. Negative: it scored lower."""
    rows = []
    for member, frame in frames.items():
        for fam in SECONDARY:
            other = roles[fam]
            if other != member:
                diff, stat, p = calibration.compare(frame, frames[other], levels)
                rows.append({"member": member, "against": other, "crps_diff_mw": diff, "dm_stat": stat, "p": p})
    return pd.DataFrame(rows)


def point_references(test, validation, roles, levels):
    """The point references' CRPS, which is their MAE, on the test period beside the validation year's."""
    rows = []
    for fam in ("v1_point", "neso_point"):
        m = roles[fam]
        rows.append({"member": m, "mae_test_mw": calibration.summary(test[m], levels)["crps_mw"],
                     "mae_validation_mw": calibration.summary(validation[m], levels)["crps_mw"]})
    return pd.DataFrame(rows)


def where_it_breaks(frames, levels, nominals=(0.5, 0.9)):
    """Months, day types and half-hours where a member's coverage sits outside ±5 points (section 6)."""
    rows = []
    for member, frame in frames.items():
        checked = [c for c in nominals if spread(frame, levels, c)]
        if not checked:
            continue
        for by in ("month", "day_type", "tod"):
            table = calibration.breakdown(frame, levels, by, tuple(checked))
            for group, r in table.iterrows():
                for c in checked:
                    if abs(r[f"coverage_{c:.0%}"] - c) > BREAK_TOL:
                        rows.append({"member": member, "by": by, "group": group, "nominal": c,
                                     "coverage": r[f"coverage_{c:.0%}"], "periods": int(r["periods"])})
    return pd.DataFrame(rows, columns=["member", "by", "group", "nominal", "coverage", "periods"])


def month_checks(frames, levels):
    """Clarification 14 for every member: (the month bands, the counts against chance). n/a for a point forecast."""
    bands, counts = [], []
    for member, frame in frames.items():
        table = calibration.month_bands(frame, levels)
        bands.append(table.assign(member=member))
        counts.append({"member": member, **calibration.chance_count(table)})
    return pd.concat(bands, ignore_index=True), pd.DataFrame(counts)


def reliability(frames, levels):
    """Section 4: each level's hit rate with its block-bootstrap band, for every member with intervals."""
    tables = [calibration.reliability(frame, levels).assign(member=member)
              for member, frame in frames.items() if spread(frame, levels, 0.9)]
    return pd.concat(tables, ignore_index=True)


def pit(frames, levels):
    """Section 4: the PIT histogram's observed and expected share in each of its 20 bins, for every member with
    intervals."""
    tables = []
    for member, frame in frames.items():
        if spread(frame, levels, 0.9):
            observed, expected = calibration.pit_histogram(frame[list(levels)].to_numpy(dtype=float),
                                                           frame["actual"].to_numpy(dtype=float), levels)
            tables.append(pd.DataFrame({"member": member, "bin": np.arange(len(observed)),
                                        "observed": observed, "expected": expected}))
    return pd.concat(tables, ignore_index=True)
