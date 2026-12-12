"""Cleaning tests on the committed synthetic light curve."""
from pathlib import Path

import numpy as np
import pytest

from starforge.contracts import Candidate, LightCurve
from starforge.data.clean import clean_lightcurve, depth_preservation_ratio

FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "synthetic_lc.npz"
PERIOD, T0, DURATION = 5.0, 1.2, 0.12


def fixture_lc():
    data = np.load(FIXTURE)
    time = data["time"].astype(float)
    flux = data["flux"].astype(float)
    flux_err = data["flux_err"].astype(float)
    median = float(np.median(flux))
    return LightCurve(
        star_id="KIC 11904151", mission="kepler", time=time, flux=flux / median,
        flux_err=flux_err / median,
        meta={"n_removed": {"quality": 2, "nan": 3}},
    )


def phase(time, period=PERIOD, t0=T0):
    return ((time - t0 + 0.5 * period) % period) - 0.5 * period


def test_positive_outliers_are_the_only_points_removed():
    lc = fixture_lc()
    clean = clean_lightcurve(lc)
    keep = clean.meta["keep_positive_outliers"]
    removed = ~keep
    assert keep.size == lc.time.size
    assert clean.n_removed["positive_outliers"] == int(removed.sum()) >= 1
    assert np.all(lc.flux[removed] > 1.0)          # flares, never dips
    assert clean.n_removed["quality"] == 2 and clean.n_removed["nan"] == 3


def test_negative_dips_are_kept_and_still_dip():
    lc = fixture_lc()
    clean = clean_lightcurve(lc)
    in_transit = np.abs(phase(lc.time)) < 0.5 * DURATION
    assert in_transit.sum() > 3
    assert np.all(clean.meta["keep_positive_outliers"][in_transit])
    inside = np.abs(phase(clean.time)) < 0.5 * DURATION
    assert np.median(clean.flux_flat[inside]) < np.median(clean.flux_flat[~inside])


def test_output_arrays_align_and_are_finite():
    clean = clean_lightcurve(fixture_lc())
    arrays = (clean.time, clean.flux_raw, clean.flux_flat, clean.flux_err, clean.trend)
    assert len({array.size for array in arrays}) == 1
    assert all(np.all(np.isfinite(array)) for array in arrays)
    assert np.all(clean.trend > 0)
    np.testing.assert_allclose(clean.flux_flat, clean.flux_raw / clean.trend)


def test_protection_keeps_the_trend_flat_across_the_transit():
    lc = fixture_lc()
    candidate = Candidate(star_id=lc.star_id, period=PERIOD, t0=T0, duration=DURATION,
                          depth=0.003)
    # a short window is where an unprotected trend would follow the dip
    unprotected = clean_lightcurve(lc, window_days=0.2)
    protected = clean_lightcurve(lc, window_days=0.2, protect=[candidate])

    def recovered_depth(clean):
        folded = phase(clean.time)
        inside = np.abs(folded) < 0.5 * DURATION
        return float(np.median(clean.flux_flat[~inside])
                     - np.median(clean.flux_flat[inside]))

    def trend_bend(clean):
        folded = phase(clean.time)
        inside = np.abs(folded) < 0.5 * DURATION
        return abs(float(np.median(clean.trend[inside]))
                   - float(np.median(clean.trend[~inside])))

    assert recovered_depth(protected) > recovered_depth(unprotected)
    assert trend_bend(protected) < trend_bend(unprotected)


def test_depth_preservation_ratio_is_measured():
    lc = fixture_lc()
    measured = depth_preservation_ratio(lc, 7.3, 3.0, 0.002, 0.12)
    print(f"depth preservation (7.3 d injection): {measured}")
    for name in ("protected", "unprotected"):
        assert np.isfinite(measured[name])
        assert measured[name] > 0


def test_protection_margin_is_explicit_and_configurable():
    from starforge.contracts import Candidate
    from starforge.data.clean import _in_transit
    time=np.array([0., .06, .09, .2])
    signal=Candidate('A',period=5.,t0=0.,duration=.1)
    narrow,_=_in_transit(time,[signal],margin=0.)
    wide,_=_in_transit(time,[signal],margin=.5)
    assert list(narrow)==[True,False,False,False]
    assert list(wide)==[True,True,True,False]
