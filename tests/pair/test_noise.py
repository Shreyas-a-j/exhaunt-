"""Offline tests for the celerite2 noise model (owner C)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from starforge.contracts import CleanLC
from starforge.pair.noise import fit_noise, transit_free_mask

FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "synthetic_lc.npz"


def _clean():
    data = np.load(FIXTURE)
    return CleanLC(
        star_id="fixture",
        time=data["time"].astype(float),
        flux_raw=data["flux"].astype(float),
        flux_flat=data["flux"].astype(float),
        flux_err=data["flux_err"].astype(float),
        trend=np.ones(data["time"].size),
        n_removed={},
        meta={},
    )


def test_transit_free_mask_removes_in_transit_points():
    time = np.linspace(0.0, 20.0, 2001)
    keep = transit_free_mask(time, [(time, 5.0, 0.0, 0.12)])
    phase = ((time - 0.0 + 2.5) % 5.0) - 2.5
    assert np.all(keep[np.abs(phase) <= 0.06] == False)  # noqa: E712
    assert np.all(keep[np.abs(phase) > 0.06] == True)  # noqa: E712
    assert 0 < int(np.sum(~keep)) < time.size


def test_transit_free_mask_accepts_boolean_mask():
    time = np.linspace(0.0, 10.0, 101)
    supplied = np.zeros(time.size, dtype=bool)
    supplied[10:20] = True
    keep = transit_free_mask(time, [supplied])
    assert np.array_equal(keep, ~supplied)


def test_fit_noise_returns_a_solvable_model():
    clean = _clean()
    noise = fit_noise(clean, masks=[], kernel="matern32")
    assert noise.kernel == "matern32"
    assert noise.n_points == clean.time.size
    assert np.isfinite(noise.logdet)
    for key in ("sigma", "rho", "jitter"):
        assert key in noise.hyperparams

    v = np.ones(clean.time.size)
    solved = noise.solve(v)
    assert solved.shape == v.shape
    assert np.all(np.isfinite(solved))
    # C^-1 is linear.
    assert np.allclose(noise.solve(2.0 * v), 2.0 * solved)
    assert np.allclose(noise.solve(np.zeros_like(v)), 0.0)


@pytest.mark.parametrize("kernel", ["matern32", "sho"])
def test_fit_noise_both_kernels_with_masked_transits(kernel):
    clean = _clean()
    candidate = {"period": 5.0, "t0": 1.2, "duration": 0.12}
    noise = fit_noise(clean, masks=[candidate], kernel=kernel)
    assert noise.kernel == kernel
    assert np.isfinite(noise.logdet)
    assert np.isfinite(noise.solve(np.ones(clean.time.size))).all()


def test_fit_noise_rejects_tiny_curves():
    clean = _clean()
    tiny = CleanLC(
        star_id="tiny", time=clean.time[:5], flux_raw=clean.flux_raw[:5],
        flux_flat=clean.flux_flat[:5], flux_err=clean.flux_err[:5],
        trend=np.ones(5), n_removed={}, meta={},
    )
    with pytest.raises(ValueError):
        fit_noise(tiny, masks=[], kernel="matern32")
