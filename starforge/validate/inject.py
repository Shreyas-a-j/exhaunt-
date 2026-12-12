"""Transit injection. OWNER: D.

Uses a batman quadratic limb-darkened transit (u = 0.4, 0.25) when the pinned
``batman-package`` is importable, and a smooth trapezoid with the same duration
otherwise so tests still run offline. The ``depth`` argument is the fractional
depth at mid-transit; the model is scaled by its value at ``t0`` so the injected
peak depth is exactly the requested one.
"""
from __future__ import annotations

import math

import numpy as np

from ..contracts import LightCurve

DEFAULT_EXPOSURE_DAYS = 0.0204  # 29.4 min Kepler long cadence
LIMB_DARKENING = (0.4, 0.25)

try:  # batman is pinned in requirements.txt; keep an offline fallback for local runs
    import batman as _batman
except Exception:  # noqa: BLE001 - any import failure means use the smooth fallback
    _batman = None


def _cadence(lc) -> float:
    time = np.asarray(lc.time, dtype=float)
    if time.size > 1:
        step = float(np.median(np.diff(time)))
        if np.isfinite(step) and step > 0.0:
            return step
    return DEFAULT_EXPOSURE_DAYS


def _exposure(lc, exposure_days):
    if exposure_days is None:
        exposure_days = lc.meta.get("cadence_days") if isinstance(lc.meta, dict) else None
    try:
        exposure = float(exposure_days)
    except (TypeError, ValueError):
        exposure = DEFAULT_EXPOSURE_DAYS
    return exposure if np.isfinite(exposure) and exposure > 0.0 else _cadence(lc)


def _smooth_shape(time, period, t0, duration, exposure_days):
    half = 0.5 * float(duration)
    ingress = max(0.15 * float(duration), 1e-5, float(exposure_days) / 2.0)
    flat = max(half - ingress, 1e-6)
    phase = ((time - float(t0) + 0.5 * period) % period) - 0.5 * period
    dist = np.abs(phase)
    shape = np.zeros_like(time)
    shape[dist <= flat] = 1.0
    edge = (dist > flat) & (dist < half)
    shape[edge] = 0.5 * (1.0 + np.cos(np.pi * (dist[edge] - flat) / ingress))
    return shape


def _batman_shape(time, period, t0, duration, depth, exposure_days, cadence):
    """Unit-peak limb-darkened shape, or None when batman is unavailable."""
    if _batman is None:
        return None
    params = _batman.TransitParams()
    params.t0 = float(t0)
    params.per = float(period)
    params.rp = math.sqrt(max(float(depth), 0.0))
    # Central transit: a/Rs sets the requested total duration.
    params.a = max(1.1, float(period) * (1.0 + params.rp)
                   / (math.pi * max(float(duration), 1e-6)))
    params.inc = 90.0
    params.ecc = 0.0
    params.w = 90.0
    params.u = list(LIMB_DARKENING)
    params.limb_dark = "quadratic"

    # Integral over one exposure, at least one sub-sample per exposure.
    n_sub = max(1, int(round(float(exposure_days) / max(cadence, 1e-6))))
    model = _batman.TransitModel(params, np.asarray(time, dtype=float),
                                 supersample_factor=n_sub,
                                 exp_time=float(exposure_days))
    dip = 1.0 - np.asarray(model.light_curve(params), dtype=float)

    # Scale so the mid-transit depth equals the requested depth exactly.
    centre_model = _batman.TransitModel(params, np.array([float(t0)]))
    centre_dip = float(1.0 - centre_model.light_curve(params)[0])
    if not np.isfinite(centre_dip) or centre_dip <= 0.0:
        return None
    shape = np.clip(dip / centre_dip, 0.0, None)
    return shape


def inject_transit(lc, period, t0, depth, duration, exposure_days=None) -> LightCurve:
    """Return a NEW LightCurve with one limb-darkened transit multiplied into the flux."""
    time = np.asarray(lc.time, dtype=float)
    flux = np.asarray(lc.flux, dtype=float)
    err = np.asarray(lc.flux_err, dtype=float)
    exposure = _exposure(lc, exposure_days)

    shape = None
    if (np.isfinite(float(period)) and period > 0.0 and np.isfinite(float(t0))
            and np.isfinite(float(duration)) and duration > 0.0
            and np.isfinite(float(depth)) and depth > 0.0):
        shape = _batman_shape(time, float(period), float(t0), float(duration),
                              float(depth), exposure, _cadence(lc))
        if shape is None:
            shape = _smooth_shape(time, float(period), float(t0), float(duration),
                                  exposure)
    if shape is None:
        shape = np.zeros_like(time)

    return LightCurve(
        star_id=lc.star_id,
        mission=lc.mission,
        time=time.copy(),
        flux=flux * (1.0 - float(depth) * shape),
        flux_err=err.copy(),
        meta={**dict(lc.meta or {}), "injected": True,
              "injection": {"period": float(period), "t0": float(t0),
                            "depth": float(depth), "duration": float(duration),
                            "exposure_days": float(exposure)},
              "injection_model": "batman_quadratic" if _batman is not None
              else "smooth_trapezoid"},
    )


def inject_pair(lc, period1, t01, depth1, duration1, period2, t02, depth2, duration2,
                exposure_days=None) -> LightCurve:
    """Return a NEW LightCurve with both transits injected."""
    first = inject_transit(lc, period1, t01, depth1, duration1, exposure_days)
    return inject_transit(first, period2, t02, depth2, duration2, exposure_days)
