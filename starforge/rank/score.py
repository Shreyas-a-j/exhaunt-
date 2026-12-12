"""Empirical false-alarm calibration and candidate ranking. OWNER: A.

The confidence shown anywhere in StarForge is 1 - empirical FAP: the fraction of a
planet-free null search that reached the same detector statistic (BLS depth SNR, TLS SDE). It is NOT the probability that a
planet exists. If no null run is supplied, FAP fields stay NaN and the notes say so.
"""
from __future__ import annotations

from statistics import NormalDist

import numpy as np

from ..contracts import Candidate
from ..detect.search import detection_statistic

TIER_ORDER = {"candidate": 0, "warning": 1, "likely_fp": 2}


def _null_array(null_sde) -> np.ndarray:
    if null_sde is None:
        return np.empty(0, dtype=float)
    arr = np.asarray(list(null_sde), dtype=float).ravel()
    return arr[np.isfinite(arr)]


def empirical_fap(sde, null_sde) -> float:
    """(1 + #{null >= sde}) / (1 + len(null)); NaN without a finite null sample."""
    arr = _null_array(null_sde)
    if arr.size == 0 or not np.isfinite(sde):
        return float("nan")
    return float((1 + int(np.count_nonzero(arr >= sde))) / (1 + arr.size))


def _wilson(k: int, n: int, alpha: float) -> tuple[float, float]:
    """Fallback interval when scipy is unavailable. Not used in CI (scipy is pinned)."""
    if n == 0:
        return float("nan"), float("nan")
    z = NormalDist().inv_cdf(1.0 - alpha / 2.0)
    p = k / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / den
    half = z * np.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / den
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))


def fap_interval(sde, null_sde, alpha=0.05) -> tuple[float, float]:
    """Clopper-Pearson interval for the empirical tail probability P(null >= sde).

    With k = #{null >= sde} and n = len(null), the interval is on k/n. The point
    estimate returned by empirical_fap uses the +1 smoothing, so the two can differ.
    When k = 0 the upper bound is reported, never zero: "fap < upper bound".
    """
    arr = _null_array(null_sde)
    if arr.size == 0 or not np.isfinite(sde):
        return float("nan"), float("nan")
    k = int(np.count_nonzero(arr >= sde))
    n = int(arr.size)
    try:
        from scipy.stats import beta

        lo = float(beta.ppf(alpha / 2.0, k, n - k + 1)) if k > 0 else 0.0
        hi = float(beta.ppf(1.0 - alpha / 2.0, k + 1, n - k)) if k < n else 1.0
    except ImportError:  # pragma: no cover - CI installs scipy
        lo, hi = _wilson(k, n, alpha)
    return float(lo), float(hi)


def _harmonic_flag(c: Candidate, cands: list[Candidate]) -> dict:
    """Soft flag when this period is within 1% of 0.5x, 2x or 3x another candidate's."""
    if not np.isfinite(c.period):
        return {"flag": False, "severity": "soft", "value": None,
                "threshold": 0.01, "note": "not evaluated"}
    for other in cands:
        if other is c or other.star_id != c.star_id:
            continue
        if not np.isfinite(other.period) or other.period <= 0:
            continue
        for factor in (0.5, 2.0, 3.0):
            if abs(c.period - factor * other.period) / (factor * other.period) <= 0.01:
                return {"flag": True, "severity": "soft",
                        "value": float(c.period / other.period), "threshold": 0.01,
                        "note": f"period within 1% of {factor:g}x another candidate"}
    return {"flag": False, "severity": "soft", "value": None,
            "threshold": 0.01, "note": "no harmonic relation"}


def _tier(c: Candidate) -> str:
    hard = any(isinstance(f, dict) and f.get("flag") is True and f.get("severity") == "hard"
               for f in c.flags.values())
    if hard:
        return "likely_fp"
    soft = any(isinstance(f, dict) and f.get("flag") is True and f.get("severity") == "soft"
               for f in c.flags.values())
    return "warning" if soft else "candidate"


def _sort_key(c: Candidate):
    fap = c.fap if np.isfinite(c.fap) else float("inf")
    sde = -c.sde if np.isfinite(c.sde) else float("inf")
    return (TIER_ORDER.get(c.tier, 99), fap, sde)


def score_and_rank(cands, null_sde) -> list[Candidate]:
    """Set FAP, confidence, interval, harmonic flag, tier and rank; return the sorted list."""
    cands = list(cands)
    has_null = _null_array(null_sde).size > 0
    for c in cands:
        if has_null:
            c.notes = (c.notes or "").replace("no null sample: FAP not calibrated", "").strip()
        statistic = detection_statistic(c)
        c.fap = empirical_fap(statistic, null_sde)
        c.confidence = 1.0 - c.fap if np.isfinite(c.fap) else float("nan")
        c.fap_lo, c.fap_hi = fap_interval(statistic, null_sde)
        c.flags["harmonic"] = _harmonic_flag(c, cands)
        c.tier = _tier(c)
        if not has_null and "no null sample" not in (c.notes or ""):
            c.notes = ((c.notes + " ") if c.notes else "") + "no null sample: FAP not calibrated"
    for c in cands:
        if c.n_transits < 3:
            c.rank = 0
            if "outside primary ranking" not in (c.notes or ""):
                c.notes = ((c.notes + "; ") if c.notes else "") + "fewer than 3 observed events: outside primary ranking"
    ordered = sorted((c for c in cands if c.n_transits >= 3), key=_sort_key)
    for i, c in enumerate(ordered, start=1):
        c.rank = i
    return ordered
