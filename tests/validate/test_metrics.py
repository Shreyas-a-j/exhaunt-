"""Tests for the accuracy primitives. OWNER: D. Offline; scipy only."""
from __future__ import annotations

import numpy as np
import pytest

from starforge.validate.metrics import clopper_pearson, is_recovered


def test_clopper_pearson_matches_the_beta_quantiles():
    from scipy.stats import beta

    lo, hi = clopper_pearson(5, 10)
    assert lo == pytest.approx(float(beta.ppf(0.025, 5, 6)))
    assert hi == pytest.approx(float(beta.ppf(0.975, 6, 5)))
    assert 0.0 < lo < hi < 1.0


def test_clopper_pearson_edges_are_bounded_and_never_zero_width():
    lo, hi = clopper_pearson(0, 100)
    assert lo == 0.0
    assert 0.0 < hi < 0.1

    lo, hi = clopper_pearson(100, 100)
    assert 0.9 < lo < 1.0
    assert hi == 1.0

    lo, hi = clopper_pearson(0, 0)
    assert np.isnan(lo) and np.isnan(hi)


def test_clopper_pearson_clips_impossible_counts():
    assert clopper_pearson(-3, 10) == clopper_pearson(0, 10)
    assert clopper_pearson(30, 10) == clopper_pearson(10, 10)


def test_clopper_pearson_is_wider_than_the_point_estimate():
    lo, hi = clopper_pearson(3, 10)
    assert lo < 0.3 < hi


def test_is_recovered_accepts_the_true_period_and_allowed_harmonics():
    assert is_recovered(5.0, 5.0, 0.12, 70.0)
    assert is_recovered(2.5, 5.0, 0.12, 70.0)
    assert is_recovered(10.0, 5.0, 0.12, 70.0)
    assert is_recovered(15.0, 5.0, 0.12, 70.0)


def test_is_recovered_rejects_unrelated_periods_and_bad_inputs():
    assert not is_recovered(7.0, 5.0, 0.12, 70.0)
    assert not is_recovered(5.0, 5.0, 0.12, 0.0)
    assert not is_recovered(float("nan"), 5.0, 0.12, 70.0)
    assert not is_recovered(5.0, float("nan"), 0.12, 70.0)
    assert not is_recovered(5.0, 0.0, 0.12, 70.0)


def test_is_recovered_uses_the_accumulated_timing_tolerance():
    # tolerance = duration / 2 = 0.06 d; drift = |dP| * t_span / P.
    assert is_recovered(5.004, 5.0, 0.12, 70.0)     # drift 0.056
    assert not is_recovered(5.005, 5.0, 0.12, 70.0)  # drift 0.070
    # The same absolute offset is more forgiving at the 2x alias.
    assert is_recovered(10.004, 5.0, 0.12, 70.0)    # drift 0.028


def test_injection_recovery_checks_all_signals_and_keeps_phase_and_fap_separate():
    from starforge.validate.metrics import _injection_outcomes
    from starforge.contracts import Candidate
    wrong=Candidate('A',period=7.,t0=1.,sde=100.,fap=.001)
    correct=Candidate('A',period=5.,t0=1.,sde=20.,fap=.005)
    result=_injection_outcomes([wrong,correct],5.,1.,.1,70.)
    assert result['recovered'] and result['exact_recovered_at_1pct_fap']
    assert result['aligned_recovered_at_1pct_fap']
    correct.t0=2.
    assert not _injection_outcomes([correct],5.,1.,.1,70.)['aligned_recovered_at_1pct_fap']
    correct.fap=.2
    result=_injection_outcomes([correct],5.,1.,.1,70.)
    assert result['recovered'] and not result['recovered_at_1pct_fap']


def test_accuracy_distinguishes_period_match_from_accepted_bls_detection():
    from starforge.contracts import Candidate
    from starforge.validate.metrics import evaluate_accuracy
    truth=[dict(star_id='A',label='planet',period=5.,duration=.1)]
    c=Candidate('A',period=5.,duration=.1,n_transits=6,detector='bls',sde=1e4,snr=1.)
    c.time_span_days=30.
    result=evaluate_accuracy(truth,{'A':[c]},np.arange(1000.))
    assert result['period_search_recovery']['k']==1
    assert result['recall']['k']==0
    assert result['statistic_name']=='bls_residual_scaled_depth_snr'
    c.snr=1e4; c.sde=1.
    assert evaluate_accuracy(truth,{'A':[c]},np.arange(1000.))['recall']['k']==1
