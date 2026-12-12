"""False-positive vetting from the flattened light curve. OWNER: D.

Every flag is a measured statistic with a named threshold module constant below.
A flag whose statistic cannot be computed is reported as ``flag=False`` with the
note ``"not evaluated"``; it is never silently counted as a pass.

Centroid vetting needs pixel-level photometry and is out of scope.

The transit-window definitions follow the role prompt: for transit ``i`` the
window is ``|t - (t0 + i*P)| < duration/2``, the depth is the in-window mean of
``1 - flux`` minus the mean of the same quantity in the baseline annulus
``1.5 * duration`` to ``3.0 * duration`` on either side, and the per-transit
uncertainty is the baseline scatter divided by ``sqrt(n_in)``.
"""
from __future__ import annotations

import copy
import math

import numpy as np

from ..contracts import FLAG_NAMES, Candidate

HARD_FLAGS = {"odd_even", "secondary"}

# ------------------------------------------------------------------ thresholds
# Named here so they are visible and identical for every star (not tuned per star).
ODD_EVEN_SIGMA = 3.0          # |odd - even| significance limit
SECONDARY_SIGMA = 3.0         # phase-0.5 eclipse significance limit
V_SHAPE_RATIO = 1.6           # central-third depth / full-window depth limit
SNR_MIN = 7.0                 # candidate signal-to-noise lower limit
SINGLE_EVENT_FRACTION = 0.5   # largest transit share of total (depth/sigma)**2
FEW_TRANSITS_MIN = 3          # minimum number of observed transits
DURATION_FACTOR = 2.0         # duration limit is 2 x central-transit duration
SOLAR_CENTRAL_HOURS = 13.0    # solar-density central transit duration at 1 yr
PERIOD_REFERENCE_DAYS = 365.0
BASELINE_MIN_DURATIONS = 1.5  # baseline annulus starts here
BASELINE_MAX_DURATIONS = 3.0  # and ends here
CENTRAL_THIRD = 3.0           # central window is duration / 3 either side
MIN_BASELINE_POINTS = 2
MIN_TRANSITS_PER_PARITY = 2   # odd/even is not evaluated below this


def _not_evaluated(name: str, threshold, severity: str | None = None) -> dict:
    return {
        "flag": False,
        "severity": severity or ("hard" if name in HARD_FLAGS else "soft"),
        "value": None,
        "threshold": float(threshold) if threshold is not None else None,
        "note": "not evaluated",
    }


def _entry(name: str, value: float, threshold: float, flagged: bool, note: str,
           severity: str | None = None) -> dict:
    return {
        "flag": bool(flagged),
        "severity": severity or ("hard" if name in HARD_FLAGS else "soft"),
        "value": float(value),
        "threshold": float(threshold),
        "note": note,
    }


def _finite(*values) -> bool:
    return all(np.isfinite(float(v)) for v in values)


def _window_stats(time, flux, center, duration):
    """Depth and uncertainty in one transit window versus the baseline annulus."""
    dt = time - float(center)
    half = 0.5 * float(duration)
    inside = np.abs(dt) < half
    baseline = ((np.abs(dt) >= BASELINE_MIN_DURATIONS * float(duration))
                & (np.abs(dt) <= BASELINE_MAX_DURATIONS * float(duration)))
    n_in = int(np.count_nonzero(inside))
    n_base = int(np.count_nonzero(baseline))
    if n_in == 0 or n_base < MIN_BASELINE_POINTS:
        return None
    baseline_flux = flux[baseline]
    scatter = float(np.std(baseline_flux, ddof=1))
    if not np.isfinite(scatter) or scatter <= 0.0:
        return None
    depth = float(np.mean(baseline_flux) - np.mean(flux[inside]))
    return depth, scatter / math.sqrt(n_in), n_in


def _transit_epochs(time, period, t0, duration):
    """(epoch index, centre) for every transit that overlaps the light curve."""
    first = int(math.floor((float(time.min()) - float(t0)) / float(period)))
    last = int(math.ceil((float(time.max()) - float(t0)) / float(period)))
    half = 0.5 * float(duration)
    epochs = []
    for index in range(first, last + 1):
        centre = float(t0) + index * float(period)
        if time.min() - half <= centre <= time.max() + half:
            epochs.append((index, centre))
    return epochs


def _weighted_mean(depths, sigmas):
    weights = np.asarray([1.0 / (s * s) for s in sigmas], dtype=float)
    total = float(weights.sum())
    if total <= 0.0 or not np.isfinite(total):
        return None
    value = float(np.sum(weights * np.asarray(depths, dtype=float)) / total)
    sigma = math.sqrt(1.0 / total)
    return value, sigma


def _primary_stats(time, flux, cand):
    stats = []
    for index, centre in _transit_epochs(time, cand.period, cand.t0, cand.duration):
        window = _window_stats(time, flux, centre, cand.duration)
        if window is not None:
            stats.append((index, *window))
    return stats


def _odd_even_flag(time, flux, cand):
    stats = _primary_stats(time, flux, cand)
    odd = [(depth, sigma) for index, depth, sigma, _n in stats if index % 2 != 0]
    even = [(depth, sigma) for index, depth, sigma, _n in stats if index % 2 == 0]
    if len(odd) < MIN_TRANSITS_PER_PARITY or len(even) < MIN_TRANSITS_PER_PARITY:
        return _not_evaluated("odd_even", ODD_EVEN_SIGMA)
    odd_fit = _weighted_mean([d for d, _ in odd], [s for _, s in odd])
    even_fit = _weighted_mean([d for d, _ in even], [s for _, s in even])
    if odd_fit is None or even_fit is None:
        return _not_evaluated("odd_even", ODD_EVEN_SIGMA)
    difference = odd_fit[0] - even_fit[0]
    combined = math.sqrt(odd_fit[1] ** 2 + even_fit[1] ** 2)
    if combined <= 0.0 or not np.isfinite(combined):
        return _not_evaluated("odd_even", ODD_EVEN_SIGMA)
    significance = abs(difference) / combined
    return _entry(
        "odd_even", significance, ODD_EVEN_SIGMA,
        significance > ODD_EVEN_SIGMA,
        (f"weighted odd-even depth difference {difference:.3e} +/- {combined:.3e} "
         f"from {len(odd)} odd and {len(even)} even transits"),
    )


def _secondary_flag(time, flux, cand):
    stats = []
    for index, centre in _transit_epochs(time, cand.period, cand.t0, cand.duration):
        secondary_centre = centre + 0.5 * float(cand.period)
        window = _window_stats(time, flux, secondary_centre, cand.duration)
        if window is not None:
            stats.append((index, *window))
    if not stats:
        return _not_evaluated("secondary", SECONDARY_SIGMA)
    fit = _weighted_mean([depth for _i, depth, _s, _n in stats],
                         [sigma for _i, _d, sigma, _n in stats])
    if fit is None:
        return _not_evaluated("secondary", SECONDARY_SIGMA)
    depth, sigma = fit
    if sigma <= 0.0 or not np.isfinite(sigma):
        return _not_evaluated("secondary", SECONDARY_SIGMA)
    significance = depth / sigma
    return _entry(
        "secondary", significance, SECONDARY_SIGMA,
        significance > SECONDARY_SIGMA,
        (f"phase-0.5 depth {depth:.3e} +/- {sigma:.3e} over {len(stats)} "
         f"secondary windows"),
    )


def _v_shape_flag(time, flux, cand):
    period, duration = float(cand.period), float(cand.duration)
    phase = ((time - float(cand.t0) + 0.5 * period) % period) - 0.5 * period
    half = 0.5 * duration
    whole = np.abs(phase) < half
    central = np.abs(phase) < half / CENTRAL_THIRD
    baseline = ((np.abs(phase) >= BASELINE_MIN_DURATIONS * duration)
                & (np.abs(phase) <= BASELINE_MAX_DURATIONS * duration))
    n_whole = int(np.count_nonzero(whole))
    n_central = int(np.count_nonzero(central))
    n_base = int(np.count_nonzero(baseline))
    if min(n_whole, n_central, n_base) == 0:
        return _not_evaluated("v_shape", V_SHAPE_RATIO)
    level = float(np.mean(flux[baseline]))
    depth_whole = level - float(np.mean(flux[whole]))
    depth_central = level - float(np.mean(flux[central]))
    if depth_whole <= 0.0 or not np.isfinite(depth_whole):
        return _not_evaluated("v_shape", V_SHAPE_RATIO)
    ratio = depth_central / depth_whole
    return _entry(
        "v_shape", ratio, V_SHAPE_RATIO, ratio > V_SHAPE_RATIO,
        (f"central-third depth {depth_central:.3e} / full-window depth "
         f"{depth_whole:.3e}; near 1 for a flat bottom"),
    )


def _duration_flag(cand):
    if not _finite(cand.period, cand.duration) or cand.period <= 0.0:
        return _not_evaluated("duration", None)
    limit = (DURATION_FACTOR * (SOLAR_CENTRAL_HOURS / 24.0)
             * (float(cand.period) / PERIOD_REFERENCE_DAYS) ** (1.0 / 3.0))
    return _entry(
        "duration", float(cand.duration), limit, float(cand.duration) > limit,
        "transit duration vs the 2 x 13 h solar-density central-transit limit",
    )


def _snr_low_flag(cand):
    if not np.isfinite(float(cand.snr)):
        return _not_evaluated("snr_low", SNR_MIN)
    return _entry(
        "snr_low", float(cand.snr), SNR_MIN, float(cand.snr) < SNR_MIN,
        "candidate signal-to-noise ratio",
    )


def _single_event_flag(time, flux, cand):
    stats = _primary_stats(time, flux, cand)
    if not stats:
        return _not_evaluated("single_event", SINGLE_EVENT_FRACTION)
    power = np.asarray([(depth / sigma) ** 2 for _i, depth, sigma, _n in stats],
                       dtype=float)
    total = float(power.sum())
    if not np.isfinite(total) or total <= 0.0:
        return _not_evaluated("single_event", SINGLE_EVENT_FRACTION)
    fraction = float(power.max() / total)
    severity = "hard" if int(cand.n_transits) <= FEW_TRANSITS_MIN else "soft"
    return _entry(
        "single_event", fraction, SINGLE_EVENT_FRACTION,
        fraction > SINGLE_EVENT_FRACTION,
        (f"largest of {len(stats)} transits carries {fraction:.2f} of the total "
         f"(depth/sigma)^2"),
        severity=severity,
    )


def _few_transits_flag(cand):
    n_transits = int(cand.n_transits)
    return _entry(
        "few_transits", float(n_transits), float(FEW_TRANSITS_MIN),
        n_transits < FEW_TRANSITS_MIN,
        f"{n_transits} observed transits",
    )


def vet_candidate(clean, cand) -> Candidate:
    """Return a copy of ``cand`` with every D-owned flag filled from ``clean.flux_flat``."""
    out = copy.deepcopy(cand)
    flags = dict(getattr(out, "flags", {}) or {})

    time = np.asarray(clean.time, dtype=float)
    flux = np.asarray(clean.flux_flat, dtype=float)
    valid_curve = time.size > 1 and flux.size == time.size and np.all(np.isfinite(flux))
    valid_geometry = valid_curve and _finite(out.period, out.t0, out.duration) \
        and out.period > 0.0 and out.duration > 0.0

    if valid_geometry:
        flags["odd_even"] = _odd_even_flag(time, flux, out)
        flags["secondary"] = _secondary_flag(time, flux, out)
        flags["v_shape"] = _v_shape_flag(time, flux, out)
        flags["single_event"] = _single_event_flag(time, flux, out)
    else:
        flags["odd_even"] = _not_evaluated("odd_even", ODD_EVEN_SIGMA)
        flags["secondary"] = _not_evaluated("secondary", SECONDARY_SIGMA)
        flags["v_shape"] = _not_evaluated("v_shape", V_SHAPE_RATIO)
        flags["single_event"] = _not_evaluated("single_event", SINGLE_EVENT_FRACTION)

    flags["duration"] = _duration_flag(out)
    flags["snr_low"] = _snr_low_flag(out)
    flags["few_transits"] = _few_transits_flag(out)

    # Keep the contract's flag order and never drop a name A may already have set.
    out.flags = {name: flags[name] for name in FLAG_NAMES if name in flags}
    return out
