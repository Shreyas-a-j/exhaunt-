"""Offline shared fixtures for owner D's validation tests."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from starforge.contracts import LightCurve

FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "synthetic_lc.npz"


@pytest.fixture
def fixture_loader(monkeypatch):
    """Serve the committed synthetic light curve instead of touching a cache/network."""
    from starforge.data import loader

    def fake_load_star(star_id, mission, cache_dir="data/cache", author=None,
                       offline=False, max_points=None):
        data = np.load(FIXTURE)
        time = np.asarray(data["time"], dtype=float)
        flux = np.asarray(data["flux"], dtype=float)
        err = np.asarray(data["flux_err"], dtype=float)
        order = np.argsort(time)
        time, flux, err = time[order], flux[order], err[order]
        median = float(np.median(flux))
        flux, err = flux / median, err / median
        if max_points is not None:
            time, flux, err = time[:max_points], flux[:max_points], err[:max_points]
        cadence = float(np.median(np.diff(time))) if time.size > 1 else float("nan")
        return LightCurve(
            star_id=star_id, mission=mission, time=time, flux=flux, flux_err=err,
            meta={"is_stub": True, "cadence_days": cadence, "author": author or "fixture",
                  "product": "synthetic fixture", "download_date": "fixture"},
        )

    monkeypatch.setattr(loader, "load_star", fake_load_star)
    return fake_load_star
