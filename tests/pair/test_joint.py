"""Offline tests for the joint pair fit and delta-P profile (owner C)."""
from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from starforge.contracts import CleanLC, LightCurve, PairConfig
from starforge.pair.joint import (
    _protect_signals,
    fit_joint,
    make_template,
    pair_lambda,
    profile_dP,
)

FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "synthetic_lc.npz"


class DiagonalNoise:
    """A duck-typed NoiseModel with C = diag(var) for fast, exact unit tests."""

    def __init__(self, var):
        self.kernel = "diagonal"
        self.var = np.asarray(var, dtype=float)
        self.hyperparams = {"var": float(np.median(self.var))}
        self.logdet = float(np.sum(np.log(self.var)))

    def solve(self, v):
        return np.asarray(v, dtype=float) / self.var


def _time():
    return np.load(FIXTURE)["time"].astype(float)


def _clean(time, flux, err):
    return CleanLC(
        star_id="fixture", time=np.asarray(time, dtype=float),
        flux_raw=np.asarray(flux, dtype=float),
        flux_flat=np.asarray(flux, dtype=float),
        flux_err=np.asarray(err, dtype=float),
        trend=np.ones(np.size(time)), n_removed={}, meta={},
    )


def _signal(period, t0, duration):
    return SimpleNamespace(period=period, t0=t0, duration=duration)


# --------------------------------------------------------------------- template
def test_template_is_unit_peak_positive_dip():
    time = _time()
    shape = make_template(time, 5.0, 1.2, 0.12)
    assert shape.shape == time.shape
    assert np.all(shape >= 0.0) and np.all(shape <= 1.0)
    assert shape.max() == pytest.approx(1.0, abs=1e-6)
    assert int(np.argmax(shape)) > 0


def test_template_is_exposure_integrated_smoothed_edge():
    time = _time()
    sharp = make_template(time, 5.0, 1.2, 0.12, exposure_days=0.0)
    smeared = make_template(time, 5.0, 1.2, 0.12, exposure_days=0.0204)
    partial_sharp = np.sum((sharp > 0.05) & (sharp < 0.95))
    partial_smeared = np.sum((smeared > 0.05) & (smeared < 0.95))
    assert partial_smeared >= partial_sharp


def test_template_invalid_period_is_zero():
    time = _time()
    assert np.allclose(make_template(time, 0.0, 0.0, 0.1), 0.0)


# --------------------------------------------------------------------- fixed templates
def test_gls_matches_dense_nonuniform_correlated_covariance():
    time = np.arange(8.0)
    s1 = np.array([0., 1., 0., 0., 1., 0., 0., 0.])
    s2 = np.array([0., 0., 1., 0., 0., 1., 0., 0.])
    covariance = np.diag(np.linspace(0.4, 2., time.size))
    covariance += 0.1 * np.exp(-np.abs(time[:, None] - time[None, :]))
    design = np.column_stack([np.ones(time.size), -s1, -s2])
    y = design @ np.array([0.02, 0.2, 0.1]) + np.array([.01, -.02, .03, 0, -.01, .02, 0, -.01])

    class DenseNoise:
        logdet = np.linalg.slogdet(covariance)[1]

        def solve(self, value):
            return np.linalg.solve(covariance, value)

    normal = design.T @ np.linalg.solve(covariance, design)
    expected = np.linalg.solve(normal, design.T @ np.linalg.solve(covariance, y))
    result = fit_joint(_clean(time, 1 + y, np.sqrt(np.diag(covariance))),
                       DenseNoise(), s1, s2, "diff")
    np.testing.assert_allclose(result.depths, expected[1:], rtol=1e-10)
    np.testing.assert_allclose(result.depth_cov, np.linalg.inv(normal)[1:, 1:])


def test_fit_joint_recovers_injected_depths_with_fixed_templates():
    time = _time()
    rng = np.random.default_rng(5)
    err = np.full(time.size, 2.0e-4)
    s1 = make_template(time, 5.0, 1.2, 0.12)
    s2 = make_template(time, 7.3, 2.4, 0.18)
    flux = 1.0 + rng.normal(0.0, 2.0e-4, time.size) - 0.0020 * s1 - 0.0011 * s2
    clean = _clean(time, flux, err)

    result = fit_joint(clean, DiagonalNoise(err ** 2), s1, s2, hypothesis="common")
    assert result.depths.shape == (2,)
    assert np.all(result.depths >= 0.0)
    assert result.depths[0] == pytest.approx(0.0020, abs=4e-4)
    assert result.depths[1] == pytest.approx(0.0011, abs=4e-4)
    assert result.depth_cov.shape == (2, 2)
    assert np.isfinite(result.loglike)
    assert result.signal_lost is False


def test_fit_joint_zero_signal_is_lost_and_non_negative():
    time = _time()
    rng = np.random.default_rng(6)
    err = np.full(time.size, 2.0e-4)
    flux = 1.0 + rng.normal(0.0, 2.0e-4, time.size)
    clean = _clean(time, flux, err)

    empty = np.zeros(time.size)
    result = fit_joint(clean, DiagonalNoise(err ** 2), empty, empty, hypothesis="diff")
    assert np.all(result.depths >= 0.0)
    assert result.depths.max() == pytest.approx(0.0)
    assert result.signal_lost is True


def test_fit_joint_optimises_signal_descriptors_diff():
    time = _time()[:700]
    rng = np.random.default_rng(21)
    err = np.full(time.size, 2.0e-4)
    period1, t01, duration1 = 5.0, 1.2, 0.12
    period2, t02, duration2 = 7.3, 2.4, 0.18
    s1 = make_template(time, period1, t01, duration1)
    s2 = make_template(time, period2, t02, duration2)
    flux = 1.0 + rng.normal(0.0, 2.0e-4, time.size) - 0.0020 * s1 - 0.0011 * s2
    clean = _clean(time, flux, err)

    result = fit_joint(clean, DiagonalNoise(err ** 2),
                       _signal(period1, t01, duration1),
                       _signal(period2, t02, duration2), hypothesis="diff")
    assert np.all(result.depths >= 0.0)
    assert result.depths[0] == pytest.approx(0.0020, abs=5e-4)
    assert result.depths[1] == pytest.approx(0.0011, abs=5e-4)
    assert np.isfinite(result.loglike)
    assert result.signal_lost is False
    assert result.params["period1"] == pytest.approx(period1, rel=0.01)
    assert result.params["period2"] == pytest.approx(period2, rel=0.01)


def test_fit_joint_common_hypothesis_is_feasible():
    time = _time()[:700]
    rng = np.random.default_rng(22)
    err = np.full(time.size, 2.0e-4)
    flux = 1.0 + rng.normal(0.0, 2.0e-4, time.size)
    clean = _clean(time, flux, err)
    result = fit_joint(clean, DiagonalNoise(err ** 2),
                       _signal(5.0, 1.2, 0.12), _signal(5.0, 3.7, 0.12),
                       hypothesis="common")
    assert result.hypothesis == "common"
    assert np.all(result.depths >= 0.0)
    assert np.isfinite(result.loglike)
    assert result.params["period1"] == result.params["period2"]


def test_fit_joint_rejects_unknown_hypothesis():
    time = _time()[:100]
    clean = _clean(time, np.ones(time.size), np.full(time.size, 1e-4))
    with pytest.raises(ValueError):
        fit_joint(clean, DiagonalNoise(np.full(time.size, 1e-8)),
                  _signal(5.0, 1.2, 0.12), _signal(5.0, 3.7, 0.12),
                  hypothesis="nonsense")


def test_protect_signals_wraps_dict_and_tuple_descriptors():
    # clean_lightcurve reads attributes, so dict/tuple descriptors must be wrapped
    # or their transits silently lose protection.
    items = _protect_signals({"period": 5.0, "t0": 1.2, "duration": 0.12},
                             (7.0, 2.0, 0.2))
    assert [item.period for item in items] == [5.0, 7.0]
    assert [item.t0 for item in items] == [1.2, 2.0]
    assert [item.duration for item in items] == [0.12, 0.2]


# --------------------------------------------------------------------- profile
def _pair_data(period1, period2):
    time = _time()
    rng = np.random.default_rng(17)
    err = np.full(time.size, 2.0e-4)
    t01, dur1 = 0.70, 0.15
    t02, dur2 = 5.3099, 0.14
    s1 = make_template(time, period1, t01, dur1)
    s2 = make_template(time, period2, t02, dur2)
    flux = 1.0 + rng.normal(0.0, 2.0e-4, time.size) - 0.0020 * s1 - 0.0015 * s2
    clean = _clean(time, flux, err)
    noise = DiagonalNoise(err ** 2)
    sig1 = _signal(period1, t01, dur1)
    sig2 = _signal(period2, t02, dur2)
    return clean, noise, sig1, sig2


def _lam(profile):
    loglike = profile["loglike"].to_numpy()
    zero = int(np.argmin(np.abs(profile["dP"].to_numpy())))
    return 2.0 * (float(np.nanmax(loglike)) - float(loglike[zero]))


def test_profile_dP_peaks_at_the_true_offset():
    # P1 - P2 = +0.0048 d, the pair fixture geometry.
    clean, noise, s1, s2 = _pair_data(9.4883, 9.4835)
    grid = np.array([-0.0096, -0.0048, 0.0, 0.0048, 0.0096])
    profile = profile_dP(clean, noise, s1, s2, grid)
    assert list(profile.columns) == ["dP", "loglike", "signal_lost", "params_json"]
    assert np.all(np.isfinite(profile["loglike"].to_numpy()))
    best = profile.loc[profile["loglike"].idxmax()]
    assert best["dP"] == pytest.approx(0.0048)


def test_shared_period_lambda_is_smaller_than_offset_lambda():
    grid = np.array([-0.0096, -0.0048, 0.0, 0.0048, 0.0096])
    shared = _lam(profile_dP(*_pair_data(9.4883, 9.4883), grid))
    offset = _lam(profile_dP(*_pair_data(9.4883, 9.4835), grid))
    assert shared < offset
    assert shared < 1.0


def test_common_profile_refines_a_coarse_detector_period_seed():
    clean, noise, s1, s2 = _pair_data(9.4883, 9.4883)
    truth = fit_joint(clean, noise,
                      make_template(clean.time, s1.period, s1.t0, s1.duration),
                      make_template(clean.time, s2.period, s2.t0, s2.duration), 'common')
    s1.period -= .006
    s2.period -= .006
    profile = profile_dP(clean, noise, s1, s2, [0.])
    print('common profile improvement:', profile.iloc[0].loglike, 'true-template:', truth.loglike)
    assert profile.iloc[0].loglike >= truth.loglike - 1.


# --------------------------------------------------------------------- entry point
def test_pair_lambda_returns_a_result_and_never_raises():
    data = np.load(FIXTURE)
    lc = LightCurve(star_id="fixture", mission="kepler",
                    time=data["time"].astype(float), flux=data["flux"].astype(float),
                    flux_err=data["flux_err"].astype(float), meta={})
    s1 = _signal(5.0, 1.2, 0.12)
    s2 = _signal(12.3, 3.0, 0.10)
    cfg = PairConfig(dP_grid_n=5, dP_grid_halfwidth=0.01)
    result = pair_lambda(lc, s1, s2, cfg)
    assert result.lam >= 0.0
    assert math.isfinite(result.lam)
    assert result.runtime_s > 0.0


def test_pair_lambda_never_raises_on_bad_input():
    empty = LightCurve(star_id="bad", mission="kepler", time=np.array([]),
                       flux=np.array([]), flux_err=np.array([]), meta={})
    result = pair_lambda(empty, _signal(5.0, 1.0, 0.1), _signal(6.0, 2.0, 0.1),
                         PairConfig())
    assert result.lam == 0.0
    assert result.signal_lost is True


def test_pair_lambda_includes_null_on_even_grid_and_forwards_cleaning_window(monkeypatch):
    import pandas as pd
    from starforge.data import clean as cleaning
    from starforge.pair import joint, noise
    data = np.load(FIXTURE)
    lc = LightCurve('fixture', 'kepler', data['time'], data['flux'], data['flux_err'])
    seen = []
    original = cleaning.clean_lightcurve

    def cleaner(*args, **kwargs):
        seen.append(kwargs['window_days'])
        return original(*args, **kwargs)

    def profile(clean, noise, one, two, grid, exposure):
        assert np.count_nonzero(grid == 0.) == 1
        return pd.DataFrame({'dP': grid, 'loglike': np.zeros(len(grid)),
                             'signal_lost': np.zeros(len(grid), bool)})

    monkeypatch.setattr(cleaning, 'clean_lightcurve', cleaner)
    monkeypatch.setattr(noise, 'fit_noise', lambda *a: None)
    monkeypatch.setattr(joint, 'profile_dP', profile)
    cfg = SimpleNamespace(dP_grid_n=4, window_days=.7)
    result = pair_lambda(lc, _signal(5., 1., .12), _signal(5., 3.5, .12), cfg)
    assert result.signal_lost is False and seen == [.7]
