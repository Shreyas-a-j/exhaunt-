import numpy as np

from starforge.validate.inject import inject_transit
from starforge.validate.metrics import clopper_pearson, is_recovered
from starforge.validate.null import invert_flux

from ._fixtures import make_fixture_lc


def test_is_recovered_accepts_harmonics_and_rejects_unrelated_periods():
    assert is_recovered(5.0, 5.0, 0.12, 70.0)
    assert is_recovered(10.0, 5.0, 0.12, 70.0)
    assert not is_recovered(7.0, 5.0, 0.12, 70.0)


def test_clopper_pearson_has_a_positive_upper_bound_at_zero_successes():
    lo, hi = clopper_pearson(0, 100)
    assert lo == 0.0 and 0.0 < hi < 0.1
    lo, hi = clopper_pearson(0, 0)
    assert np.isnan(lo) and np.isnan(hi)


def test_inject_and_invert_return_new_curves():
    lc = make_fixture_lc("KIC 11904151", "kepler", max_points=600)
    injected = inject_transit(lc, 5.0, 1.2, 0.003, 0.12)
    assert injected is not lc
    assert np.allclose(lc.flux, make_fixture_lc("KIC 11904151", "kepler",
                                                max_points=600).flux)
    assert injected.flux.min() < lc.flux.min()

    inverted = invert_flux(lc)
    assert inverted is not lc
    assert np.allclose(inverted.flux, 2.0 - lc.flux)
