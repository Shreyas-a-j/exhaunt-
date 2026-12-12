import numpy as np
import pytest

from starforge.contracts import Candidate
from starforge.rank.score import empirical_fap, fap_interval, score_and_rank


def make(period=5.0, sde=10.0, star="KIC 1"):
    return Candidate(star_id=star, period=period, t0=1.0, duration=0.1, depth=0.003,
                     snr=12.0, sde=sde, n_transits=5)


def test_empirical_fap_is_monotonic_and_bounded():
    null = np.arange(1.0, 10.0)
    low, high = empirical_fap(0.0, null), empirical_fap(20.0, null)
    assert 0.0 < high < low <= 1.0
    assert high == pytest.approx(1.0 / 10.0)


def test_empty_null_leaves_fap_nan():
    cand = make()
    ranked = score_and_rank([cand], None)
    assert np.isnan(ranked[0].fap)
    assert np.isnan(ranked[0].confidence)
    assert "no null sample" in ranked[0].notes


def test_fap_interval_never_zero_when_no_null_reaches_sde():
    lo, hi = fap_interval(200.0, np.arange(1.0, 101.0))
    assert lo == 0.0
    assert 0.0 < hi < 0.1


def test_tiers_rank_order_and_confidence():
    planet = make(period=5.0, sde=12.0)
    warning = make(period=7.0, sde=10.0)
    warning.flags = {"v_shape": {"flag": True, "severity": "soft", "value": 1.9,
                                 "threshold": 1.6, "note": "v"}}
    false_positive = make(period=3.2, sde=20.0)
    false_positive.flags = {"secondary": {"flag": True, "severity": "hard",
                                          "value": 8.0, "threshold": 3.0, "note": "eclipse"}}
    ranked = score_and_rank([false_positive, planet, warning], np.arange(1.0, 11.0))
    assert [c.tier for c in ranked] == ["candidate", "warning", "likely_fp"]
    assert [c.rank for c in ranked] == [1, 2, 3]
    assert all(0.0 <= c.confidence <= 1.0 for c in ranked)


def test_ties_are_ranked_deterministically_by_tier_fap_sde():
    first = make(period=5.0, sde=10.0, star="A")
    second = make(period=6.0, sde=10.0, star="B")
    ranked = score_and_rank([second, first], np.arange(1.0, 11.0))
    assert [c.rank for c in ranked] == [1, 2]
    # same tier, same FAP, same SDE: order is stable, ranks are unique
    assert len({c.rank for c in ranked}) == 2


def test_all_flagged_land_in_the_worst_tier():
    one = make(period=5.0, sde=12.0)
    one.flags = {"odd_even": {"flag": True, "severity": "hard", "value": 3.0,
                               "threshold": 3.0, "note": "odd/even"}}
    two = make(period=7.0, sde=11.0)
    two.flags = {"secondary": {"flag": True, "severity": "hard", "value": 5.0,
                                "threshold": 3.0, "note": "secondary"}}
    ranked = score_and_rank([one, two], np.arange(1.0, 11.0))
    assert all(c.tier == "likely_fp" for c in ranked)
    assert [c.rank for c in ranked] == [1, 2]


def test_unanchored_null_sets_confidence_nan_and_says_so():
    ranked = score_and_rank([make()], [])
    assert np.isnan(ranked[0].fap_lo) and np.isnan(ranked[0].fap_hi)
    assert "no null sample" in ranked[0].notes


def test_harmonic_flag_uses_same_star_only():
    first = make(period=5.0, sde=11.0, star="A")
    alias = make(period=10.0, sde=9.0, star="A")
    other_star = make(period=5.0, sde=8.0, star="B")
    ranked = score_and_rank([first, alias, other_star], np.arange(1.0, 11.0))
    by_star = {(c.star_id, c.period): c for c in ranked}
    assert by_star[("A", 5.0)].flags["harmonic"]["flag"] is True
    assert by_star[("B", 5.0)].flags["harmonic"]["flag"] is False
def test_recalibration_removes_the_uncalibrated_note():
    from starforge.contracts import Candidate
    from starforge.rank.score import score_and_rank
    candidate = Candidate('A', period=5., sde=10.)
    score_and_rank([candidate], None)
    assert 'no null sample' in candidate.notes
    score_and_rank([candidate], [1., 2.])
    assert 'no null sample' not in candidate.notes


def test_fewer_than_three_events_cannot_enter_primary_ranking():
    few=make(period=15.,sde=100.)
    few.n_transits=2
    primary=make(period=5.,sde=20.)
    ranked=score_and_rank([few,primary],np.zeros(1000))
    assert ranked==[primary] and primary.rank==1
    assert few.rank==0 and 'outside primary ranking' in few.notes
    assert np.isfinite(few.fap)


def test_bls_fap_and_interval_use_depth_snr_not_diagnostic_sde():
    c = make(sde=100.)
    c.detector, c.snr = 'bls', 5.
    null = np.arange(10.)
    score_and_rank([c], null)
    assert c.fap == pytest.approx(6/11)
    assert (c.fap_lo, c.fap_hi) == pytest.approx(fap_interval(5., null))
    c.snr = 100.
    score_and_rank([c], null)
    assert c.fap == pytest.approx(1/11)
