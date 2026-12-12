"""Committed offline fixtures for integration tests. OWNER: A.

The real loader is cache/network-backed. These helpers build a ``LightCurve``
directly from ``fixtures/synthetic_lc.npz`` so pipeline and validation tests stay
offline and do not depend on which loader implementation is installed.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from starforge.contracts import LightCurve

FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "synthetic_lc.npz"


def make_fixture_lc(star_id="KIC 11904151", mission="kepler", max_points=None) -> LightCurve:
    """Median-normalised LightCurve from the committed synthetic light curve."""
    with np.load(FIXTURE) as data:
        time = np.asarray(data["time"], dtype=float)
        flux = np.asarray(data["flux"], dtype=float)
        flux_err = np.asarray(data["flux_err"], dtype=float)
    median = float(np.median(flux))
    flux = flux / median
    flux_err = flux_err / median
    if max_points is not None:
        time, flux, flux_err = (array[:max_points] for array in (time, flux, flux_err))
    cadence = float(np.median(np.diff(time))) if time.size > 1 else float("nan")
    return LightCurve(
        star_id=star_id,
        mission=mission,
        time=time,
        flux=flux,
        flux_err=flux_err,
        meta={
            "product": "synthetic fixture",
            "author": "fixture",
            "cadence_days": cadence,
            "download_date": "fixture",
            "n_removed": {"quality": 0, "nan": 0},
        },
    )
