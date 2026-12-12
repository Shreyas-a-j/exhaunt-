"""Transit search: TLS (transitleastsquares) with an astropy BLS fallback. OWNER: C.

The public functions are frozen by ``starforge/contracts.py``. This module never
imports a detector at module import time, so the package works when the optional
scientific stack is only partially installed.

Detector selection
------------------
``available_detectors`` reports, in order, the subset of ``tls_gp``, ``tls`` and
``bls`` whose imports succeed. ``tls_gp`` requires the GP module that only exists
in the transitleastsquares development tree (``from transitleastsquares import gp``);
the project pins an upstream TLS 2.x commit that supplies it. ``auto`` therefore resolves to
``tls_gp`` when the GP module imports, otherwise ``tls``, otherwise ``bls``.

SDE scale
---------
TLS uses its own SDE. BLS optimises Astropy's transit-depth SNR and calibrates
that statistic, without dividing by the signal-contaminated spectrum spread.
Its SDE-like ``(peak - median(power)) / std(power)`` remains a display diagnostic.
The legacy ``sde_min`` argument means minimum depth SNR for BLS, minimum SDE
for TLS. Neither extraction cut replaces empirical false-alarm calibration.
"""
from __future__ import annotations

import time as _time
import importlib.metadata
import json

import numpy as np

from ..contracts import Candidate, SearchResult

# Fixed transit-duration grid (days). Kepler long cadence; covers 1 h to 10 h.
_DURATIONS = np.geomspace(0.04, 0.40, 7)
BLS_IMPLEMENTATION = "astropy_bls_phase_resolved_v2_residual_snr"


def statistic_name(detector):
    """Name of the scalar calibrated against a detector-matched null search."""
    return "bls_residual_scaled_depth_snr" if detector == "bls" else "tls_sde"


def detection_statistic(candidate):
    """Preserve SDE as a diagnostic; calibrate BLS on its standard depth SNR."""
    return float(candidate.snr if candidate.detector == "bls" else candidate.sde)


# --------------------------------------------------------------------- detector discovery
def _tls_imports():
    """Return (transitleastsquares_callable, transit_mask_callable, gp_module_or_None)."""
    try:
        from transitleastsquares import transit_mask, transitleastsquares
    except Exception:  # noqa: BLE001 - an unavailable optional dependency
        return None
    try:
        from transitleastsquares import gp
    except Exception:  # noqa: BLE001 - GP lives only in the development tree
        gp = None
    return transitleastsquares, transit_mask, gp


def _bls_class():
    try:
        from astropy.timeseries import BoxLeastSquares

        return BoxLeastSquares
    except Exception:  # noqa: BLE001 - optional dependency
        return None


def available_detectors() -> list[str]:
    """Subset of ``["tls_gp", "tls", "bls"]`` whose imports succeed, in that order."""
    found: list[str] = []
    tls = _tls_imports()
    if tls is not None:
        if tls[2] is not None:
            found.append("tls_gp")
        found.append("tls")
    if _bls_class() is not None:
        found.append("bls")
    return found


# --------------------------------------------------------------------- helpers
def _fractional_depth(value) -> float:
    """Convert a detector depth to a positive fraction.

    TLS may report the flux level at the bottom (0.998) instead of the depth
    (0.002); BLS reports a positive depth. Both conventions map to the same
    positive fraction here.
    """
    try:
        value = float(value)
    except (TypeError, ValueError):
        return float("nan")
    if not np.isfinite(value):
        return float("nan")
    if value > 0.5:
        return abs(1.0 - value)
    return abs(value)


def count_transits(time, period, t0, duration) -> int:
    """Number of distinct transit epochs with at least one point in the window.

    A gap that removes an epoch reduces the count; several points in one transit
    count once. Returns 0 for an invalid period/duration or an empty curve.
    """
    time = np.asarray(time, dtype=float)
    try:
        period, t0, duration = float(period), float(t0), float(duration)
    except (TypeError, ValueError):
        return 0
    if (time.size == 0 or not np.isfinite(period) or period <= 0
            or not np.isfinite(t0) or not np.isfinite(duration) or duration <= 0):
        return 0
    phase = ((time - t0 + 0.5 * period) % period) - 0.5 * period
    inside = np.abs(phase) <= 0.5 * duration
    if not np.any(inside):
        return 0
    epochs = np.rint((time[inside] - t0) / period).astype(np.int64)
    return int(np.unique(epochs).size)


def _mask_in_transit(time, period, t0, duration) -> np.ndarray:
    """True for points within ``duration`` of mid-transit (a 2*duration window)."""
    phase = ((time - t0 + 0.5 * period) % period) - 0.5 * period
    return np.abs(phase) <= float(duration)


def _sde_like(power: np.ndarray) -> float:
    """(peak - median) / std for a periodogram; finite and non-negative."""
    power = np.asarray(power, dtype=float)
    if power.size == 0:
        return float("nan")
    spread = float(np.std(power))
    if not np.isfinite(spread) or spread <= 0:
        return 0.0
    return float((np.max(power) - np.median(power)) / spread)


def _finite_or_nan(value) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return value if np.isfinite(value) else float("nan")


# --------------------------------------------------------------------- TLS
def _tls_pass(time, flux, flux_err, period_min, period_max, n_jobs):
    """Run one TLS pass and return (candidate_fields, periods, power, sde)."""
    imports = _tls_imports()
    if imports is None:
        raise RuntimeError("transitleastsquares is not importable")
    tls, _transit_mask, _gp = imports

    model = tls(time, flux, flux_err)
    results = model.power(
        period_min=float(period_min),
        period_max=float(period_max),
        n_transits_min=2,
        show_progress_bar=False,
        use_threads=max(1, int(n_jobs)),
    )
    periods = np.asarray(results.periods, dtype=float)
    power = np.asarray(results.power, dtype=float)
    fields = {
        "period": _finite_or_nan(results.period),
        "period_err": _finite_or_nan(getattr(results, "period_uncertainty", np.nan)),
        "t0": _finite_or_nan(results.T0),
        "duration": _finite_or_nan(results.duration),
        "depth": _fractional_depth(getattr(results, "depth", np.nan)),
        "snr": _finite_or_nan(getattr(results, "snr", np.nan)),
        "sde": _finite_or_nan(getattr(results, "SDE", np.nan)),
        "detector": "tls",
    }
    return fields, periods, power


def _gp_pass(time, flux, flux_err, period_min, period_max, n_jobs, baseline=None):
    """TLS 2.x GP on retained raw flux; fit hyperparameters once per star."""
    imports = _tls_imports()
    if imports is None or imports[2] is None:
        raise RuntimeError("TLS GP is not importable")
    timings = {}
    result = imports[2].search(
        time, flux, flux_err, baseline=baseline if baseline is not None else "rotation",
        period_min=float(period_min), period_max=float(period_max), n_transits_min=2,
        use_threads=max(1, int(n_jobs)), clip_flares=False, fit_method="gradient",
        n_starts=1, trend=False, device="cpu", fold="blocked", fold_precision="float32",
        timings=timings,
    )
    fields = dict(period=_finite_or_nan(result.period),
                  period_err=_finite_or_nan(getattr(result, "period_uncertainty", np.nan)),
                  t0=_finite_or_nan(result.T0), duration=_finite_or_nan(result.duration),
                  depth=abs(_finite_or_nan(result.depth)), snr=_finite_or_nan(result.snr),
                  sde=_finite_or_nan(result.SDE), detector="tls_gp")
    return (fields, np.asarray(result.periods, float), np.asarray(result.power, float),
            result.baseline, timings)


def _bls_period_grid(time, period_min, period_max):
    """Resolve the shortest tested duration across the observed baseline.

    A geometric relative step <= Tmin/(2*span) limits the nearest grid period's
    accumulated timing drift to about Tmin/4, below the recovery half-duration.
    This avoids benchmarking BLS against an under-resolved fixed 2,000-point grid.
    """
    span = float(np.ptp(time))
    step = float(np.min(_DURATIONS)) / (2 * span)
    count = max(3, int(np.ceil(np.log(float(period_max) / float(period_min)) / np.log1p(step))) + 1)
    return np.geomspace(float(period_min), float(period_max), count)


# --------------------------------------------------------------------- BLS
def _bls_pass(time, flux, flux_err, period_min, period_max):
    """Run one astropy BLS pass and return (candidate_fields, periods, power, sde)."""
    bls_cls = _bls_class()
    if bls_cls is None:
        raise RuntimeError("astropy.timeseries.BoxLeastSquares is not importable")

    periods = _bls_period_grid(time, period_min, period_max)
    # Quoted photon errors omit residual stellar variability. A robust common
    # scale preserves their relative weights, never shrinks quoted errors, and
    # is insensitive to sparse transit dips. Correlation is still handled by
    # empirical null calibration, not a Gaussian interpretation of this SNR.
    residual = (np.asarray(flux) - np.median(flux)) / np.asarray(flux_err)
    scatter = 1.4826 * np.median(np.abs(residual - np.median(residual)))
    noise_scale = max(1., float(scatter))
    bls = bls_cls(time, flux, dy=np.asarray(flux_err)*noise_scale)
    # astropy 8 optimises the duration per period and returns per-period arrays
    # (period, duration, depth, depth_err, transit_time).
    result = bls.power(periods, _DURATIONS, objective="snr")
    power = np.asarray(result.power, dtype=float)
    if power.ndim == 2:  # future-proof for a nested (period, duration) grid
        best_index = int(np.argmax(np.max(power, axis=1)))
        best_duration = float(np.asarray(result.duration)[
            best_index, int(np.argmax(power[best_index]))])
        power = np.max(power, axis=1)
    else:
        best_index = int(np.argmax(power))
        durations = np.asarray(result.duration, dtype=float)
        best_duration = float(durations[best_index])
    best_period = float(np.asarray(result.period, dtype=float)[best_index])

    depth = abs(_finite_or_nan(np.asarray(result.depth, dtype=float)[best_index]))
    depth_err = _finite_or_nan(np.asarray(result.depth_err, dtype=float)[best_index])
    t0 = _finite_or_nan(np.asarray(result.transit_time, dtype=float)[best_index])
    snr = depth / depth_err if np.isfinite(depth_err) and depth_err > 0 else float("nan")
    fields = {
        "period": best_period,
        "period_err": float("nan"),  # astropy BLS gives no period uncertainty
        "t0": t0,
        "duration": best_duration,
        "depth": depth,
        "snr": snr,
        "noise_scale": noise_scale,
        "sde": _sde_like(power),
        "detector": "bls",
    }
    return fields, periods, power


# --------------------------------------------------------------------- search
def _resolve_detector(detector: str) -> str:
    detector = (detector or "auto").lower()
    available = available_detectors()
    if detector == "auto":
        for name in ("tls_gp", "tls", "bls"):
            if name in available:
                return name
        raise RuntimeError("no transit detector is installed")
    if detector not in {"tls_gp", "tls", "bls"}:
        raise ValueError(f"unknown detector {detector!r}")
    if detector not in available:
        raise RuntimeError(f"requested detector {detector!r} is not available "
                           f"(installed: {available})")
    return detector


def search_candidates(clean, detector="auto", n_max=3, period_min=0.5,
                      period_max=None, sde_min=7.0, n_jobs=1) -> SearchResult:
    """Iterative transit search with masking of each accepted candidate.

    ``auto`` uses ``tls_gp`` when the TLS GP module imports, else ``tls``, else
    ``bls``. The first-pass period spectrum is returned even when no candidate
    passes ``sde_min``. Measured per-pass wall times are printed.
    """
    started = _time.perf_counter()
    time_all = np.asarray(clean.time, dtype=float)
    requested = _resolve_detector(detector)
    active = requested
    flux_all = np.asarray(clean.flux_raw if active == "tls_gp" else clean.flux_flat,
                          dtype=float)
    baseline = None
    pass_records = []
    err_all = np.asarray(clean.flux_err, dtype=float)

    periods_out = np.array([], dtype=float)
    power_out = np.array([], dtype=float)
    candidates: list = []

    if time_all.size < 10:
        return SearchResult(candidates=[], periods=periods_out, power=power_out,
                            detector_used=active,
                            runtime_s=_time.perf_counter() - started)

    span = float(time_all.max() - time_all.min())
    if period_max is None:
        period_max = min(40.0, span / 3.0)
    period_max = float(period_max)
    if not np.isfinite(period_max) or period_max <= float(period_min) or span <= 0:
        return SearchResult(candidates=[], periods=periods_out, power=power_out,
                            detector_used=active,
                            runtime_s=_time.perf_counter() - started)

    keep = np.ones(time_all.size, dtype=bool)
    tls_imports = _tls_imports()

    for pass_index in range(max(0, int(n_max))):
        time = time_all[keep]
        flux = flux_all[keep]
        flux_err = err_all[keep]
        if time.size < 10:
            break
        pass_started = _time.perf_counter()

        try:
            if active == "tls_gp":
                fields, periods, power, baseline, timings = _gp_pass(
                    time, flux, flux_err, period_min, period_max, n_jobs, baseline)
            elif active == "bls":
                fields, periods, power = _bls_pass(time, flux, flux_err,
                                                   period_min, period_max)
            else:
                fields, periods, power = _tls_pass(time, flux, flux_err,
                                                   period_min, period_max, n_jobs)
        except Exception as exc:  # noqa: BLE001 - keep the pipeline alive
            # Restart the entire search after an auto fallback: never mix scales
            # or raw/flattened input branches in one returned candidate collection.
            if detector == "auto":
                options = ("tls", "bls") if active == "tls_gp" else ("bls",)
                for fallback in options:
                    if fallback == active or fallback not in available_detectors():
                        continue
                    try:
                        result = search_candidates(clean, fallback, n_max, period_min,
                                                   period_max, sde_min, n_jobs)
                        result.meta["fallback"] = dict(requested="auto", failed=active,
                                                       reason=repr(exc))
                        return result
                    except Exception:
                        continue
            raise

        elapsed = _time.perf_counter() - pass_started
        statistic = float(fields["snr"] if active == "bls" else fields["sde"])
        pass_records.append(dict(pass_index=pass_index, sde=float(fields["sde"]),
                                 statistic=statistic, statistic_name=statistic_name(active),
                                 period=float(fields["period"]), n_points=int(time.size),
                                 seconds=elapsed, detector=active))
        if active == 'bls':
            pass_records[-1]['noise_scale'] = float(fields.get('noise_scale', 1.))
        if pass_index == 0:
            periods_out, power_out = periods, power
        print(f"[detect] {fields['detector']} pass {pass_index}: "
              f"sde={fields['sde']:.2f} period={fields['period']:.6f} d "
              f"in {elapsed:.2f}s", flush=True)

        if not np.isfinite(statistic) or statistic < float(sde_min):
            break
        if not (np.isfinite(fields["period"]) and fields["period"] > 0
                and np.isfinite(fields["t0"]) and np.isfinite(fields["duration"])
                and fields["duration"] > 0):
            break

        n_transits = count_transits(time, fields["period"], fields["t0"],
                                     fields["duration"])
        candidates.append(Candidate(
            star_id=getattr(clean, "star_id", ""),
            period=fields["period"],
            period_err=fields["period_err"],
            t0=fields["t0"],
            duration=fields["duration"],
            depth=fields["depth"],
            snr=fields["snr"],
            sde=fields["sde"],
            n_transits=n_transits,
            detector=fields["detector"],
        ))

        # Mask a window twice the fitted duration around each transit and search
        # again. Deleting points is exact for both detectors (BLS/TLS 1.32 accept
        # irregular sampling). For TLS use its own transit_mask, as specified.
        if active.startswith("tls") and tls_imports is not None:
            mask = tls_imports[1](time_all, fields["period"],
                                  2.0 * fields["duration"], fields["t0"])
            keep &= ~np.asarray(mask, dtype=bool)
        else:
            keep &= ~_mask_in_transit(time_all, fields["period"], fields["t0"],
                                      fields["duration"])

    runtime = _time.perf_counter() - started
    print(f"[detect] search_candidates: {len(candidates)} candidate(s), "
          f"{runtime:.2f}s total", flush=True)
    result = SearchResult(candidates=candidates, periods=periods_out,
                          power=power_out, detector_used=active, runtime_s=runtime)
    try:
        version = importlib.metadata.version("transitleastsquares" if active.startswith("tls") else "astropy")
    except importlib.metadata.PackageNotFoundError:
        version = "unknown"
    distribution = importlib.metadata.distribution("transitleastsquares" if active.startswith("tls") else "astropy")
    source = distribution.read_text("direct_url.json")
    result.meta = dict(detector_distribution=json.loads(source) if source else {}, detector_version=version, input_flux="flux_raw" if active == "tls_gp" else "flux_flat",
                       period_min=float(period_min), period_max=float(period_max), n_max=int(n_max),
                       sde_min=float(sde_min), n_transits_min=2, use_threads=max(1, int(n_jobs)),
                       mask_duration_multiplier=2., passes=pass_records)
    if active == "bls":
        result.meta["bls"] = dict(implementation=BLS_IMPLEMENTATION, grid="duration-resolved geometric v1", period_count=len(periods_out),
                                   duration_days=_DURATIONS.tolist(), objective="snr",
                                   calibration_statistic=statistic_name(active),
                                   noise_scale="max(1, 1.4826*MAD((flux_flat-median(flux_flat))/quoted_error)); refit each masked pass",
                                   nearest_period_drift_bound_days=float(np.min(_DURATIONS)) / 4.)
    if active == "tls_gp" and baseline is not None:
        result.meta["gp"] = dict(baseline="rotation", fit_method="gradient", n_starts=1,
                                 clip_flares=False, trend=False,
                                 hyperparameters={k: float(v) for k, v in baseline.as_dict().items()},
                                 device="cpu", fold="blocked", fold_precision="float32",
                                 hyperparameters_fit_once=True)
    return result
