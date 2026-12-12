"""Offline tests for the lightkurve loader and its cache."""
import numpy as np
import pytest

from starforge.data import loader


def _payload(time, flux, flux_err, quality=None, author="default"):
    time = np.asarray(time, dtype=float)
    return {
        "time": time,
        "flux": np.asarray(flux, dtype=float),
        "flux_err": np.asarray(flux_err, dtype=float),
        "quality": np.asarray(quality, dtype=float)
        if quality is not None else np.zeros(time.size),
        "star_id": "KIC 1",
        "mission": "kepler",
        "author": author,
        "product": "PDCSAP_FLUX",
        "cadence_days": 0.0204,
        "download_date": "2026-01-01",
    }


# time 6 is NaN-flux, time 2 is quality-flagged
FAKE = _payload(
    time=[5, 1, 3, 2, 4, 6],
    flux=[50, 10, 30, 20, 40, np.nan],
    flux_err=[1, 1, 1, 1, 1, 1],
    quality=[0, 0, 0, 1, 0, 0],
)


@pytest.fixture
def fake_download(monkeypatch):
    monkeypatch.setattr(loader, "_download", lambda *args, **kwargs: FAKE)


def test_download_writes_cache_then_offline_reads_it(tmp_path, monkeypatch, fake_download,
                                                     capsys):
    lc = loader.load_star("KIC 1", "kepler", cache_dir=tmp_path)
    cache = tmp_path / "kic_1_kepler_default.npz"
    assert cache.exists()
    assert lc.meta["cached"] is False
    printed = capsys.readouterr().out
    assert "[download] KIC 1 (kepler)" in printed and "row" in printed

    def no_network(*args, **kwargs):
        raise AssertionError("offline load must not call _download")

    monkeypatch.setattr(loader, "_download", no_network)
    again = loader.load_star("KIC 1", "kepler", cache_dir=tmp_path, offline=True)
    assert again.meta["cached"] is True
    np.testing.assert_allclose(again.time, lc.time)
    np.testing.assert_allclose(again.flux, lc.flux)
    np.testing.assert_allclose(again.flux_err, lc.flux_err)


def test_drops_flagged_and_nan_rows_and_counts_them(tmp_path, fake_download):
    lc = loader.load_star("KIC 1", "kepler", cache_dir=tmp_path)
    assert lc.meta["n_removed"] == {"quality": 1, "nan": 1}
    assert lc.time.size == 4
    # sorted ascending, NaN time rows last and dropped
    assert np.all(np.diff(lc.time) > 0)
    assert np.all(np.isfinite(lc.flux)) and np.all(np.isfinite(lc.flux_err))


def test_median_normalisation_and_equal_error_scaling(tmp_path, fake_download):
    lc = loader.load_star("KIC 1", "kepler", cache_dir=tmp_path)
    assert float(np.median(lc.flux)) == pytest.approx(1.0)
    # flux_err was scaled by the same median as flux
    np.testing.assert_allclose(lc.flux_err, np.full(lc.flux.size, 1.0 / 35.0))


def test_input_arrays_and_keep_mask_come_from_meta(tmp_path, fake_download):
    lc = loader.load_star("KIC 1", "kepler", cache_dir=tmp_path)
    input_time = lc.meta["input_time"]
    input_flux = lc.meta["input_flux"]
    keep = lc.meta["keep_quality_nan"]
    assert input_time.size == input_flux.size == keep.size == 6
    assert np.all(np.diff(input_time) >= 0)
    assert list(keep) == [True, False, True, True, True, False]
    np.testing.assert_allclose(input_flux[keep], lc.flux)
    assert np.isnan(input_flux[-1])
    assert input_flux[1] == pytest.approx(20.0 / 35.0)


def test_max_points_keeps_the_first_rows_and_matching_input_window(tmp_path, fake_download):
    lc = loader.load_star("KIC 1", "kepler", cache_dir=tmp_path, max_points=2)
    np.testing.assert_allclose(lc.time, [1.0, 3.0])
    np.testing.assert_allclose(lc.meta["input_time"], [1.0, 2.0, 3.0])
    assert list(lc.meta["keep_quality_nan"]) == [True, False, True]


def test_offline_without_cache_explains_what_to_do(tmp_path):
    with pytest.raises(FileNotFoundError, match="offline=True"):
        loader.load_star("KIC 1", "kepler", cache_dir=tmp_path, offline=True)


def test_cache_name_contains_slug_mission_and_author(tmp_path, fake_download):
    loader.load_star("KIC 1", "k2", cache_dir=tmp_path, author="EVEREST")
    assert (tmp_path / "kic_1_k2_everest.npz").exists()


def test_unknown_mission_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="unknown mission"):
        loader.load_star("KIC 1", "jwst", cache_dir=tmp_path)


def test_everest_download_preserves_quality_and_uses_published_raw_errors(monkeypatch):
    import lightkurve as lk

    part = lk.LightCurve(time=[1., 2., 3.], flux=[100., 110., 90.],
                        flux_err=[np.nan] * 3)
    part['fraw_err'] = [1., 2., 3.]
    part['quality'] = [0, 1, 0]

    class Search:
        def __len__(self):
            return 1

        def download_all(self, **kwargs):
            assert kwargs['quality_bitmask'] == 'none'
            return lk.LightCurveCollection([part])

    monkeypatch.setattr(lk, 'search_lightcurve', lambda *a, **kw: Search())
    payload = loader._download('EPIC 1', 'k2', 'EVEREST')
    np.testing.assert_allclose(payload['flux_err'], [.01, .02, .03])
    assert list(payload['quality']) == [0, 1, 0]
    assert payload['flux_err_source'] == 'FRAW_ERR'


@pytest.mark.network
def test_real_download_is_sorted_and_normalised(tmp_path):
    lc = loader.load_star("KIC 11904151", "kepler", cache_dir=tmp_path)
    assert lc.time.size > 1000
    assert np.all(np.diff(lc.time) > 0)
    assert np.isfinite(np.median(lc.flux))


def test_time_coordinates_round_trip_from_product_and_legacy_is_unknown(tmp_path, monkeypatch):
    from astropy.time import Time
    time = Time([2454834.,2454835.],format='jd',scale='tdb')
    coordinates=loader._time_coordinates(time)
    assert coordinates['time_scale']=='tdb' and coordinates['time_reference_jd']==0
    payload={**FAKE,**coordinates}
    monkeypatch.setattr(loader,'_download',lambda *a,**k:payload)
    loader.load_star('KIC 1','kepler',cache_dir=tmp_path)
    cached=loader.load_star('KIC 1','kepler',cache_dir=tmp_path,offline=True)
    assert all(cached.meta[k]==v for k,v in coordinates.items())
    np.savez(tmp_path/'kic_2_kepler_default.npz',**FAKE)
    legacy=loader.load_star('KIC 2','kepler',cache_dir=tmp_path,offline=True)
    assert legacy.meta['time_format']=='unknown'
    assert np.isnan(legacy.meta['time_reference_jd'])


def test_bkjd_reference_is_measured_from_time_object():
    import lightkurve  # registers mission time formats
    from astropy.time import Time
    coordinates=loader._time_coordinates(Time([1.,2.],format='bkjd',scale='tdb'))
    assert coordinates['time_reference_jd']==pytest.approx(2454833.)
    assert coordinates['time_format']=='bkjd'
