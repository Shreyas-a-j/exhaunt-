"""Offline tests for the detector in starforge.detect.search (owner C)."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from starforge.contracts import CleanLC
from starforge.detect.search import (
    _fractional_depth,
    _sde_like,
    available_detectors,
    count_transits,
    search_candidates,
)

FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "synthetic_lc.npz"
TRUTH_PERIOD = 5.0
TRUTH_DEPTH = 0.003
ALLOWED = {"tls_gp", "tls", "bls"}


def _clean(time, flux, flux_err=None):
    flux = np.asarray(flux, dtype=float)
    if flux_err is None:
        flux_err = np.full(flux.size, 2.8e-4)
    return CleanLC(
        star_id="fixture",
        time=np.asarray(time, dtype=float),
        flux_raw=flux.copy(),
        flux_flat=flux.copy(),
        flux_err=np.asarray(flux_err, dtype=float),
        trend=np.ones(flux.size),
        n_removed={"quality": 0, "nan": 0, "positive_outliers": 0},
        meta={},
    )


def _fixture_clean():
    data = np.load(FIXTURE)
    return _clean(data["time"], data["flux"], data["flux_err"])


def _box_dips(time, planets):
    flux = np.ones_like(time)
    for period, t0, depth, duration in planets:
        phase = ((time - t0 + 0.5 * period) % period) - 0.5 * period
        flux *= 1.0 - depth * (np.abs(phase) <= 0.5 * duration)
    return flux


# --------------------------------------------------------------------- detector selection
def test_available_detectors_is_a_known_subset_in_order():
    found = available_detectors()
    assert isinstance(found, list)
    assert set(found) <= ALLOWED
    assert found == [name for name in ("tls_gp", "tls", "bls") if name in found]


def test_auto_uses_an_available_detector():
    clean = _fixture_clean()
    result = search_candidates(clean, detector="auto", n_max=1, sde_min=100.0)
    assert result.detector_used in available_detectors()
    assert result.detector_used in ALLOWED


# --------------------------------------------------------------------- helpers
def test_count_transits_counts_distinct_epochs_with_a_gap():
    # Epochs 0, 1 and 3 are sampled; epoch 2 is missing from the time series.
    time = np.array([0.0, 0.02, 5.0, 15.0, 15.02])
    assert count_transits(time, period=5.0, t0=0.0, duration=0.12) == 3


def test_count_transits_sparse_sampling_counts_once_per_epoch():
    # Two samples inside each of epochs 0, 1 and 2: three epochs, not five points.
    time = np.array([0.00, 0.05, 5.00, 5.05, 10.05])
    assert count_transits(time, period=5.0, t0=0.0, duration=0.12) == 3


@pytest.mark.parametrize("period,duration", [(0.0, 0.1), (-1.0, 0.1), (5.0, 0.0), (5.0, -0.1)])
def test_count_transits_invalid_inputs_are_zero(period, duration):
    assert count_transits(np.linspace(0.0, 10.0, 25), period, 0.0, duration) == 0
    assert count_transits(np.array([]), period, 0.0, duration) == 0


def test_fractional_depth_accepts_both_conventions():
    assert _fractional_depth(0.998) == pytest.approx(0.002)
    assert _fractional_depth(0.002) == pytest.approx(0.002)
    assert _fractional_depth(-0.002) == pytest.approx(0.002)
    assert math.isnan(_fractional_depth(float("nan")))
    assert math.isnan(_fractional_depth(None))


def test_sde_like_hand_calculation():
    power = np.array([1.0, 2.0, 3.0, 4.0])
    want = (4.0 - 2.5) / math.sqrt(1.25)
    assert _sde_like(power) == pytest.approx(want)


def test_calibration_statistic_preserves_detector_scales():
    from starforge.contracts import Candidate
    from starforge.detect.search import detection_statistic, statistic_name
    for detector, expected in [('bls', 40.), ('tls_gp', 12.), ('tls', 12.)]:
        c = Candidate('test', detector=detector, snr=40., sde=12.)
        assert detection_statistic(c) == expected
        assert statistic_name(detector) == ('bls_residual_scaled_depth_snr' if detector=='bls' else 'tls_sde')


def test_bls_stronger_transit_increases_calibrated_strength():
    from starforge.detect.search import _bls_pass
    t = np.arange(0, 30, .0204)
    errors = np.full(t.size, .0002)
    noise = np.random.default_rng(2026).normal(0, errors)
    inside = np.abs((t-.73+2.5)%5-2.5) < .06
    strengths = []
    for depth in [.001, .003, .01]:
        fields, _, power = _bls_pass(t, 1+noise-depth*inside, errors, 4.8, 5.2)
        assert fields['period'] == pytest.approx(5., rel=.001)
        assert fields['snr'] == pytest.approx(np.max(power))
        strengths.append(fields['snr'])
    assert strengths[1] > 2.5*strengths[0]
    assert strengths[2] > 2.5*strengths[1]


def test_bls_extraction_cut_uses_depth_snr(monkeypatch):
    import starforge.detect.search as search
    fields = dict(period=5., period_err=np.nan, t0=.73, duration=.12,
                  depth=.003, snr=40., sde=2., detector='bls')
    monkeypatch.setattr(search, '_bls_pass', lambda *a: (fields, np.array([5.]), np.array([40.])))
    result = search_candidates(_fixture_clean(), detector='bls', n_max=1, sde_min=7.)
    assert len(result.candidates) == 1
    assert result.meta['passes'][0]['statistic'] == 40.
    assert result.meta['bls']['objective'] == 'snr'
    assert result.meta['bls']['calibration_statistic'] == 'bls_residual_scaled_depth_snr'


def test_empty_period_range_returns_no_candidates():
    clean = _fixture_clean()
    result = search_candidates(clean, detector="bls", period_min=5.0, period_max=1.0)
    assert result.candidates == []
    assert result.periods.size == 0


# --------------------------------------------------------------------- fixture recovery
def test_fixture_planet_recovered_within_one_percent():
    clean = _fixture_clean()
    result = search_candidates(clean, detector="bls", n_max=1, sde_min=7.0)
    assert len(result.candidates) == 1
    cand = result.candidates[0]
    assert cand.detector == "bls"
    assert cand.period == pytest.approx(TRUTH_PERIOD, rel=0.01)
    # BLS depth is a box depth: within 50% of the injected 0.003.
    assert abs(cand.depth - TRUTH_DEPTH) < 0.5 * TRUTH_DEPTH
    assert cand.n_transits >= 15
    assert result.periods.size == result.power.size > 0
    assert result.runtime_s > 0


def test_pure_noise_returns_few_or_no_candidates():
    data = np.load(FIXTURE)
    time = data["time"]
    rng = np.random.default_rng(1234)
    noise = 1.0 + rng.normal(0.0, 2.0e-4, time.size)
    result = search_candidates(_clean(time, noise), detector="bls", n_max=1,
                               sde_min=7.0)
    assert len(result.candidates) <= 1


def test_two_injected_planets_both_found():
    data = np.load(FIXTURE)
    time = data["time"]
    rng = np.random.default_rng(99)
    flux = 1.0 + rng.normal(0.0, 1.5e-4, time.size)
    flux = flux * _box_dips(time, [
        (3.0, 0.6, 0.0020, 0.10),
        (7.3, 2.4, 0.0015, 0.12),
    ])
    result = search_candidates(_clean(time, flux), detector="bls", n_max=2,
                               sde_min=7.0)
    found = sorted(c.period for c in result.candidates)
    assert len(found) == 2
    assert found[0] == pytest.approx(3.0, rel=0.01)
    assert found[1] == pytest.approx(7.3, rel=0.01)


def test_bls_period_grid_resolves_accumulated_transit_timing_drift():
    from starforge.detect.search import _bls_period_grid,_DURATIONS
    time=np.array([0.,123.])
    grid=_bls_period_grid(time,.5,40.)
    assert len(grid)>2000
    mid=np.sqrt(grid[:-1]*grid[1:])
    drift=(grid[1:]-mid)*np.ptp(time)/mid
    assert np.max(drift)<.5*np.min(_DURATIONS)
    assert grid[0]==.5 and grid[-1]==40.


def test_bls_noise_floor_handles_underreported_errors():
    from starforge.detect.search import _bls_pass
    t=np.arange(0,30,.0204)
    errors=np.full(len(t),.0002)
    inside=np.abs((t-.73+2.5)%5-2.5)<.06
    flux=1+np.random.default_rng(2026).normal(0,errors)-.003*inside
    honest,_,_=_bls_pass(t,flux,errors,4.8,5.2)
    underestimated,_,_=_bls_pass(t,flux,errors/100,4.8,5.2)
    assert honest['snr']==pytest.approx(underestimated['snr'],rel=.05)
    assert underestimated['noise_scale']>90
    conservative,_,_=_bls_pass(t,flux,errors*10,4.8,5.2)
    assert conservative['noise_scale']==1.
