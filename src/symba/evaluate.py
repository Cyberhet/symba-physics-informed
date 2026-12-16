"""Metrics with honest uncertainty.

Test sets here have 20 to 40 rows, so one row moves accuracy by 2.5 to 5
points. Every accuracy is reported with a 95% Wilson interval, and results are
averaged over several seeds (each seed re-draws the split and the model init).
"""

from __future__ import annotations

import math

import numpy as np


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for k successes out of n."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    out: dict = {"n": n}
    for key in ("exact", "numeq", "valid", "physics_ok", "truth_in_beam"):
        if rows and key in rows[0]:
            k = sum(bool(r[key]) for r in rows)
            out[key] = k / n if n else 0.0
            out[key + "_ci"] = wilson(k, n)
    if rows:
        out["token_acc"] = float(np.mean([r["token_acc"] for r in rows]))
    return out


def mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return (float("nan"), float("nan"))
    a = np.asarray(values, dtype=float)
    return float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else 0.0
