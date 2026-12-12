"""Offline tests for transit injection. OWNER: D."""
from __future__ import annotations

import numpy as np
import pytest

from starforge.contracts import LightCurve
from starforge.validate.inject import DEFAULT_EXPOSURE_DAYS, inject_pair, inject_transit


def _flat_curve(n=10001, step=0.002):
    time = np.arange(n) * step
    flux = np.ones_like(time)
    err = np.full_like(time, 1e-4)
    lc = LightCurve("flat", "kepler", time, flux, err,
                    meta={"cadence_days": step})
    return lc


def test_injected_depth_is_recovered_in_a_noise_free_curve():
    lc = _flat_curve()
    period, t0, depth, duration = 5.0, 1.2, 0.003, 0.12
    injected = inject_transit(lc, period, t0, depth, duration)
    inside = np.abs(injected.time - t0) < 0.5 * duration
    measured = 1.0 - float(np.min(injected.flux[inside]))
    assert measured == pytest.approx(depth, rel=0.03)
    assert injected is not lc
    assert np.allclose(lc.flux, 1.0)
    assert np.allclose(injected.flux_err, lc.flux_err)
    assert injected.meta["injected"] is True


def test_inject_pair_puts_both_dips_in_a_new_curve():
    lc = _flat_curve()
    injected = inject_pair(lc, 5.0, 1.2, 0.003, 0.12, 7.0, 3.0, 0.002, 0.10)
    near_first = np.abs(injected.time - 1.2) < 0.05
    near_second = np.abs(injected.time - 3.0) < 0.04
    assert np.min(injected.flux[near_first]) < 0.998
    assert np.min(injected.flux[near_second]) < 0.999
    assert injected is not lc
    assert np.allclose(lc.flux, 1.0)


def test_invalid_injection_returns_an_unchanged_copy():
    lc = _flat_curve(n=101)
    for args in ((float("nan"), 1.0, 0.003, 0.1),
                 (5.0, 1.0, 0.0, 0.1),
                 (5.0, 1.0, 0.003, 0.0)):
        injected = inject_transit(lc, *args)
        assert injected is not lc
        assert np.allclose(injected.flux, lc.flux)


def test_meta_cadence_is_the_default_exposure():
    lc = _flat_curve(n=101)
    injected = inject_transit(lc, 5.0, 1.2, 0.003, 0.12)
    assert injected.meta["injection"]["exposure_days"] == pytest.approx(
        lc.meta["cadence_days"])
    injected = inject_transit(lc, 5.0, 1.2, 0.003, 0.12, exposure_days=0.01)
    assert injected.meta["injection"]["exposure_days"] == pytest.approx(0.01)
    assert DEFAULT_EXPOSURE_DAYS > 0
