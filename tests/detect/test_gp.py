"""The GP adapter must use raw flux, reuse the fit and expose the real branch."""
from types import SimpleNamespace
import numpy as np
import pytest

from starforge.contracts import CleanLC
from starforge.detect import search


def test_gp_search_uses_raw_flux_and_fits_baseline_only_once(monkeypatch):
    t = np.linspace(0, 35, 1500)
    raw = 1 + .001 * np.sin(t)
    clean = CleanLC('fixture', t, raw, np.ones_like(t), np.ones_like(t)*.001,
                    np.ones_like(t))
    baseline = SimpleNamespace(as_dict=lambda: {'sigma': .001})
    calls = []

    def gp(time, flux, err, **kwargs):
        np.testing.assert_allclose(flux, 1 + .001 * np.sin(time))
        calls.append(kwargs)
        assert kwargs['clip_flares'] is False
        return SimpleNamespace(period=5., T0=.2 if len(calls)==1 else 2.2,
                               duration=.1, depth=.003, snr=20., SDE=15.,
                               periods=np.array([4.,5.,6.]), power=np.array([1.,15.,2.]),
                               baseline=baseline)
    monkeypatch.setattr(search,'_tls_imports',lambda: (None,search._mask_in_transit,SimpleNamespace(search=gp)))
    result = search.search_candidates(clean,'tls_gp',n_max=2)
    assert result.detector_used=='tls_gp'
    assert all(c.detector=='tls_gp' for c in result.candidates)
    assert calls[0]['baseline']=='rotation' and calls[1]['baseline'] is baseline
    assert result.meta['input_flux']=='flux_raw'
    assert result.meta['gp']['hyperparameters']=={'sigma':.001}
    assert len(result.meta['passes'])==2


def test_explicit_gp_failure_is_not_silently_relabelled(monkeypatch):
    def fail(*a,**kw): raise RuntimeError('GP failed')
    monkeypatch.setattr(search,'_tls_imports',lambda: (None,None,SimpleNamespace(search=fail)))
    t=np.linspace(0,20,100)
    clean=CleanLC('A',t,np.ones(100),np.ones(100),np.ones(100),np.ones(100))
    with pytest.raises(RuntimeError,match='GP failed'):
        search.search_candidates(clean,'tls_gp')


def test_installed_gp_recovers_the_committed_fixture():
    assert 'tls_gp' in search.available_detectors(), 'the pinned TLS 2.x GP dependency is required'
    from pathlib import Path
    with np.load(Path(__file__).resolve().parents[2]/'fixtures/synthetic_lc.npz') as a:
        from starforge.contracts import LightCurve
        from starforge.data.clean import clean_lightcurve
        clean=clean_lightcurve(LightCurve('fixture','kepler',a['time'],a['flux'],a['flux_err']))
    result=search.search_candidates(clean,'tls_gp',n_max=1)
    assert result.candidates[0].period==pytest.approx(5.,rel=.01)
    assert result.meta['gp']['hyperparameters_fit_once'] is True
    assert result.meta['detector_version'].startswith('2.')


def test_gp_depth_is_a_fraction_even_for_a_deep_eclipse(monkeypatch):
    baseline=SimpleNamespace(as_dict=lambda:{})
    def gp(*args,**kwargs):
        return SimpleNamespace(period=5.,T0=1.,duration=.2,depth=.8,snr=20.,SDE=10.,
            periods=np.array([5.]),power=np.array([10.]),baseline=baseline)
    monkeypatch.setattr(search,'_tls_imports',lambda:(None,None,SimpleNamespace(search=gp)))
    fields,*_=search._gp_pass(np.arange(20.),np.ones(20),np.ones(20)*.01,.5,6.,1)
    assert fields['depth']==.8
