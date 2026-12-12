"""Matplotlib figures for the dashboard. OWNER: B.

The headline figure is deliberately one row: raw + trend, cleaned, folded transit.
No astronomy is done here; folding and binning are display operations only.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from . import data_access

RAW = "#226085"
CLEAN = "#26786a"
FOLD = "#a9552f"
TREND = "#d08a2e"
QUALITY = "#8a94a3"
OUTLIER = "#c9721f"
GRID = "#d9dde3"


def _style():
    plt.rcParams.update({
        "figure.dpi": 120,
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "axes.edgecolor": "#8a94a3",
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "legend.frameon": False,
    })


def _limits(values, margin=0.12):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return None
    low, high = np.percentile(values, [0.3, 99.7])
    span = max(high - low, 1e-4)
    return low - margin * span, high + margin * span


def _folded_panel(ax, time, flat, candidate):
    """Draw the binned phase-folded transit into ax."""
    period = float(candidate.get("period") or np.nan)
    t0 = float(candidate.get("t0") if candidate.get("t0") is not None else np.nan)
    duration = float(candidate.get("duration") or np.nan)
    phase, folded = data_access.fold(time, flat, period, t0)
    if phase.size:
        centres, mean, err, count = data_access.bin_folded(phase, folded, n_bins=70)
        ax.plot(phase, folded, ".", ms=1.6, alpha=0.28, color=FOLD,
                rasterized=True, label="cleaned")
        good = np.isfinite(mean)
        ax.errorbar(centres[good], mean[good], yerr=err[good], fmt="o-",
                    ms=2.4, lw=1.1, capsize=0, color="#6d2f1a", label="binned")
        if np.isfinite(period) and period > 0 and np.isfinite(duration):
            half_phase = 0.5 * duration / period
            ax.axvspan(-half_phase, half_phase, color=TREND, alpha=0.22,
                       label="in-transit window")
        ax.axvline(0.0, color="#5c6675", lw=0.8, ls="--")
        ax.set_xlim(-0.5, 0.5)
        ax.set_xlabel("Phase (period units)")
        ax.set_ylabel("Relative flux")
        ax.legend(loc="best", fontsize=8)
    else:
        ax.text(0.5, 0.5, "no valid period/t0", ha="center", va="center",
                transform=ax.transAxes)
    ax.set_title("Folded transit (binned)")


def three_panel_figure(curve, candidate, max_points=6000):
    """Raw + trend, cleaned, and phase-folded transit in one figure."""
    _style()
    time = np.asarray(curve["time"], dtype=float)
    raw = np.asarray(curve["flux_raw"], dtype=float)
    flat = np.asarray(curve["flux_flat"], dtype=float)
    trend = np.asarray(curve.get("trend", np.ones_like(raw)), dtype=float)
    period = float(candidate.get("period") or np.nan)

    stride = max(1, int(np.ceil(time.size / max_points)))
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.1), constrained_layout=True)

    axes[0].plot(time[::stride], raw[::stride], ".", ms=1.6, alpha=0.45, color=RAW,
                 rasterized=True, label="raw flux")
    axes[0].plot(time[::stride], trend[::stride], "-", lw=1.3, color=TREND,
                 label="trend")
    axes[0].set_title("Raw flux + fitted trend")
    axes[0].set_xlabel("Time (days)")
    axes[0].set_ylabel("Relative flux")
    axes[0].legend(loc="best")
    lim = _limits(raw)
    if lim:
        axes[0].set_ylim(*lim)

    axes[1].plot(time[::stride], flat[::stride], ".", ms=1.6, alpha=0.45, color=CLEAN,
                 rasterized=True)
    axes[1].axhline(1.0, color="#5c6675", lw=0.8, ls="--")
    axes[1].set_title("Cleaned flux (flattened)")
    axes[1].set_xlabel("Time (days)")
    axes[1].set_ylabel("Relative flux")
    lim = _limits(flat)
    if lim:
        axes[1].set_ylim(*lim)

    _folded_panel(axes[2], time, flat, candidate)

    star = candidate.get("star_id", "unknown")
    if np.isfinite(period):
        fig.suptitle(f"{star}  ·  P = {period:.5f} d  ·  quick check", fontsize=11)
    else:
        fig.suptitle(f"{star}  ·  quick check", fontsize=11)
    return fig


def level_strip_figure(curve, candidate, max_points=6000, layout="strip"):
    """Priority-1 strip: input raw (drops marked) -> screened + trend -> cleaned -> folded.

    Each panel is captioned with what changed. Call only when
    data_access.has_level_strip(curve) is true; the app falls back to
    three_panel_figure for older star files that lack the level arrays.
    """
    _style()
    time_in = np.asarray(curve["time_in"], dtype=float)
    flux_in = np.asarray(curve["flux_in"], dtype=float)
    stage = np.asarray(curve["stage"]).astype(int)
    time = np.asarray(curve["time"], dtype=float)
    raw = np.asarray(curve["flux_raw"], dtype=float)
    flat = np.asarray(curve["flux_flat"], dtype=float)
    trend = np.asarray(curve.get("trend", np.ones_like(raw)), dtype=float)
    counts = data_access.level_counts(curve)

    shape, size = ((2, 2), (12.0, 6.6)) if layout == "grid" else ((1, 4), (15.0, 3.8))
    fig, axes = plt.subplots(*shape, figsize=size, constrained_layout=True)
    axes = axes.ravel()
    stride = max(1, int(np.ceil(time_in.size / max_points)))

    used = stage == 0
    axes[0].plot(time_in[used][::stride], flux_in[used][::stride], ".", ms=1.6,
                 alpha=0.45, color=RAW, rasterized=True, label="input")
    for code, colour, marker, label in ((1, QUALITY, "x", "quality/NaN dropped"),
                                        (2, OUTLIER, "^", "clipped positive outlier")):
        marked = stage == code
        if marked.any():
            axes[0].plot(time_in[marked], flux_in[marked], marker, ms=5.5,
                         color=colour, label=label)
    missing_flux = (stage == 1) & np.isfinite(time_in) & ~np.isfinite(flux_in)
    if missing_flux.any():
        axes[0].plot(time_in[missing_flux], np.full(missing_flux.sum(), .03), "|",
                     transform=axes[0].get_xaxis_transform(), color=QUALITY,
                     label="NaN flux (axis baseline)")
    axes[0].set_title(
        f"Input raw\ninput {counts['n_in']} · quality −{counts['n_quality']}"
        f" · NaN −{counts['n_nan']} · clipped −{counts['n_clipped']}", fontsize=9)
    axes[0].set_xlabel("Time (days)")
    axes[0].set_ylabel("Relative flux")
    if used.any():
        axes[0].legend(loc="best", fontsize=7)
    finite = flux_in[np.isfinite(flux_in)]
    if finite.size:
        low, high = float(finite.min()), float(finite.max())
        span = max(high - low, 1e-4)
        axes[0].set_ylim(low - 0.08 * span, high + 0.08 * span)

    axes[1].plot(time[::stride], raw[::stride], ".", ms=1.6, alpha=0.45, color=RAW,
                 rasterized=True, label="screened")
    axes[1].plot(time[::stride], trend[::stride], "-", lw=1.3, color=TREND,
                 label="trend")
    axes[1].set_title(
        f"Screened raw + trend\nkept {counts['n_kept']} of {counts['n_in']}"
        " · trend fitted here", fontsize=9)
    axes[1].set_xlabel("Time (days)")
    axes[1].set_ylabel("Relative flux")
    axes[1].legend(loc="best", fontsize=7)
    lim = _limits(raw)
    if lim:
        axes[1].set_ylim(*lim)

    axes[2].plot(time[::stride], flat[::stride], ".", ms=1.6, alpha=0.45,
                 color=CLEAN, rasterized=True)
    axes[2].axhline(1.0, color="#5c6675", lw=0.8, ls="--")
    axes[2].set_title("Cleaned (flattened)\ntrend divided out · transit preserved",
                      fontsize=9)
    axes[2].set_xlabel("Time (days)")
    axes[2].set_ylabel("Relative flux")
    lim = _limits(flat)
    if lim:
        axes[2].set_ylim(*lim)

    _folded_panel(axes[3], time, flat, candidate)
    axes[3].set_title("Folded transit (binned)\nin-transit window shaded", fontsize=9)

    star = candidate.get("star_id", "unknown")
    period = float(candidate.get("period") or np.nan)
    if np.isfinite(period):
        fig.suptitle(f"{star}  ·  P = {period:.5f} d  ·  level strip", fontsize=11)
    else:
        fig.suptitle(f"{star}  ·  level strip", fontsize=11)
    return fig


def periodogram_figure(curve, candidate):
    _style()
    periods = np.asarray(curve.get("periods", []), dtype=float)
    power = np.asarray(curve.get("power", []), dtype=float)
    fig, ax = plt.subplots(figsize=(7.2, 3.1), constrained_layout=True)
    if periods.size and periods.size == power.size:
        ax.plot(periods, power, "-", lw=1.1, color=RAW)
        ax.set_xscale("log")
        period = float(candidate.get("period") or np.nan)
        if np.isfinite(period) and period > 0:
            peak = np.interp(np.log(period), np.log(periods), power)
            ax.axvline(period, color=FOLD, lw=1.1, ls="--",
                       label=f"candidate P = {period:.5f} d")
            ax.plot([period], [peak], "o", ms=4, color=FOLD)
            ax.legend(loc="best", fontsize=8)
        ax.set_xlabel("Period (days, log scale)")
        ax.set_ylabel("Normalized power")
        ax.set_title("First-pass periodogram")
    else:
        ax.text(0.5, 0.5, "periodogram not stored", ha="center", va="center",
                transform=ax.transAxes)
    return fig


def profile_figure(frame, dP_hat=None):
    _style()
    fig, ax = plt.subplots(figsize=(7.2, 3.0), constrained_layout=True)
    if frame is None or len(frame) == 0:
        ax.text(0.5, 0.5, "pair profile not available", ha="center", va="center",
                transform=ax.transAxes)
        return fig
    dP = np.asarray(frame["dP"], dtype=float)
    loglike = np.asarray(frame["loglike"], dtype=float)
    ax.plot(dP, loglike, "-o", ms=2.5, lw=1.1, color=FOLD)
    ax.axvline(0.0, color="#5c6675", lw=0.9, ls="--", label="dP = 0")
    if dP_hat is not None and np.isfinite(float(dP_hat)):
        ax.axvline(float(dP_hat), color=RAW, lw=0.9, ls=":",
                   label=f"best dP = {float(dP_hat):.5f} d")
    ax.set_xlabel("Period difference dP (days)")
    ax.set_ylabel("Log-likelihood")
    ax.set_title("Paired-period profile")
    ax.legend(loc="best", fontsize=8)
    return fig


def controls_figure(frame, observed_lam=None):
    _style()
    fig, ax = plt.subplots(figsize=(7.2, 3.0), constrained_layout=True)
    if frame is None or len(frame) == 0:
        ax.text(0.5, 0.5, "pair controls not available", ha="center", va="center",
                transform=ax.transAxes)
        return fig
    kinds = np.asarray(frame["kind"]).astype(str)
    lam = np.asarray(frame["lam"], dtype=float)
    for kind, colour in (("null", RAW), ("alt", FOLD)):
        values = lam[(kinds == kind) & np.isfinite(lam)]
        if values.size:
            ax.hist(values, bins=18, alpha=0.55, color=colour, density=True,
                    label=f"{kind} (n={values.size})")
    if observed_lam is not None and np.isfinite(float(observed_lam)):
        ax.axvline(float(observed_lam), color="#1f1f1f", lw=1.2, ls="--",
                   label=f"observed Lambda = {float(observed_lam):.2f}")
    ax.set_xlabel("Lambda")
    ax.set_ylabel("Density")
    ax.set_title("Null vs alternative controls")
    ax.legend(loc="best", fontsize=8)
    return fig
