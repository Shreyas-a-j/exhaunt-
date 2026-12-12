"""Cleaning without erasing transits. OWNER: B.

A wotan biweight trend, positive-only outlier clipping, and optional transit
protection for the second search pass. Dips are never clipped: they may be the
signal we are looking for.
"""
from __future__ import annotations

import numpy as np

from ..contracts import Candidate, CleanLC, LightCurve


def _trend(time, flux, window_days):
    """wotan biweight trend; unity when there are too few points to fit."""
    if time.size < 3 or not np.isfinite(window_days) or window_days <= 0:
        return np.ones(time.size, dtype=float)
    import wotan

    _flattened, trend = wotan.flatten(
        time, flux, window_length=float(window_days), method="biweight",
        return_trend=True, break_tolerance=0.5,
    )
    trend = np.asarray(trend, dtype=float)
    return np.where(np.isfinite(trend) & (trend > 0), trend, 1.0)


def _clip_positive(time, flux, window_days, clip_sigma):
    """Drop points more than clip_sigma robust sigma above the trend, refitting."""
    keep = np.ones(time.size, dtype=bool)
    while True:
        free = np.flatnonzero(keep)
        if free.size < 3:
            return keep
        trend = _trend(time[free], flux[free], window_days)
        residual = flux[free] / trend - 1.0
        sigma = 1.4826 * float(np.median(np.abs(residual - np.median(residual))))
        if not np.isfinite(sigma) or sigma <= 0:
            return keep
        above = residual > clip_sigma * sigma
        if not above.any():
            return keep
        keep[free[above]] = False


def _in_transit(time, protect, margin=0.25):
    """Boolean mask over time and the longest protected duration (days)."""
    mask = np.zeros(time.size, dtype=bool)
    longest = 0.0
    for cand in protect or []:
        period = float(getattr(cand, "period", np.nan))
        t0 = float(getattr(cand, "t0", np.nan))
        duration = float(getattr(cand, "duration", np.nan))
        if not (np.isfinite(period) and np.isfinite(t0) and np.isfinite(duration)):
            continue
        if period <= 0 or duration <= 0:
            continue
        phase = ((time - t0 + 0.5 * period) % period) - 0.5 * period
        mask |= np.abs(phase) < (0.5 + margin) * duration
        longest = max(longest, duration)
    return mask, longest


def clean_lightcurve(lc, window_days=1.0, protect=None, clip_sigma=4.0) -> CleanLC:
    """Flatten a normalised light curve, clipping only positive outliers.

    ``protect`` is a list of Candidate; their transit windows are excluded from the
    trend fit and the trend is interpolated across them, so a dip cannot bend the
    baseline it sits on.
    """
    time = np.asarray(lc.time, dtype=float)
    flux = np.asarray(lc.flux, dtype=float)
    flux_err = np.asarray(lc.flux_err, dtype=float)
    window = float(window_days) if np.isfinite(window_days) and window_days > 0 else 1.0

    keep = _clip_positive(time, flux, window, float(clip_sigma))
    used_time = time[keep]
    used_flux = flux[keep]

    margin = float(lc.meta.get("protect_margin", 0.25))
    if not np.isfinite(margin) or margin < 0:
        raise ValueError("protect_margin must be a finite nonnegative fraction of duration")
    protected, longest = _in_transit(used_time, protect, margin)
    fit_window = max(window, 3.0 * longest) if longest > 0 else window
    if protected.any() and (~protected).sum() >= 3:
        free = ~protected
        free_trend = _trend(used_time[free], used_flux[free], fit_window)
        trend = np.interp(used_time, used_time[free], free_trend)
    else:
        trend = _trend(used_time, used_flux, fit_window)
    trend = np.where(np.isfinite(trend) & (trend > 0), trend, 1.0)

    removed = lc.meta.get("n_removed") or {}
    n_removed = {
        "quality": int(removed.get("quality", 0) or 0),
        "nan": int(removed.get("nan", 0) or 0),
        "positive_outliers": int((~keep).sum()),
    }
    meta = dict(lc.meta)
    meta["keep_positive_outliers"] = keep
    meta["cleaning"] = dict(window_days=window, fit_window_days=fit_window,
                            clip_sigma=float(clip_sigma), protect_margin=margin,
                            protection_halfwidth="(0.5 + protect_margin) * duration",
                            protection_applied=bool(protected.any()),
                            protection_refits=1 if protected.any() else 0)
    return CleanLC(
        star_id=lc.star_id,
        time=used_time,
        flux_raw=used_flux,
        flux_flat=used_flux / trend,
        flux_err=flux_err[keep],
        trend=trend,
        n_removed=n_removed,
        meta=meta,
    )


def depth_preservation_ratio(lc: LightCurve, period, t0, depth, duration) -> dict:
    """Inject a box transit, clean with and without protection, return both ratios."""
    time = np.asarray(lc.time, dtype=float)
    phase = ((time - t0 + 0.5 * period) % period) - 0.5 * period
    in_transit = np.abs(phase) < 0.5 * duration
    injected = np.asarray(lc.flux, dtype=float) * (1.0 - depth * in_transit)
    injected_lc = LightCurve(
        star_id=lc.star_id, mission=lc.mission, time=time, flux=injected,
        flux_err=np.asarray(lc.flux_err, dtype=float), meta=dict(lc.meta),
    )
    candidate = Candidate(star_id=lc.star_id, period=period, t0=t0,
                          duration=duration, depth=depth)

    def recovered(protect):
        clean = clean_lightcurve(injected_lc, protect=protect)
        folded = ((clean.time - t0 + 0.5 * period) % period) - 0.5 * period
        inside = np.abs(folded) < 0.5 * duration
        outside = ~inside
        if not inside.any() or not outside.any():
            return float("nan")
        observed = float(np.median(clean.flux_flat[outside])
                         - np.median(clean.flux_flat[inside]))
        return observed / depth

    return {"protected": recovered([candidate]), "unprotected": recovered(None)}
