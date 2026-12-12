from types import SimpleNamespace
import numpy as np
import pytest

from starforge.contracts import Config,LightCurve
from starforge.validate import gp_null


def test_gp_null_trials_are_reproducible_distinct_and_held_out(monkeypatch):
    lc=LightCurve('quiet','kepler',np.arange(20.),np.ones(20),np.ones(20)*.01,
                  {'time_format':'bkjd','time_scale':'tdb'})
    model=SimpleNamespace(dot_tril=lambda z:.01*z)
    monkeypatch.setattr(gp_null,'_source_model',lambda *a:(lc,{'sigma':.01},model))
    seen=[]
    def pipeline(data):
        seen.append(data.flux.copy())
        return SimpleNamespace(candidates=[],search=SimpleNamespace(detector_used='tls_gp',
            meta={'detector_version':'2.test','passes':[dict(sde=4.,period=5.)]}))
    args=('quiet','kepler')
    one=gp_null._gp_null_row(*args,0,42,'cache',True,'{}',pipeline)
    again=gp_null._gp_null_row(*args,0,42,'cache',True,'{}',pipeline)
    two=gp_null._gp_null_row(*args,1,42,'cache',True,'{}',pipeline)
    np.testing.assert_equal(seen[0],seen[1])
    assert not np.array_equal(seen[0],seen[2])
    assert one['split']=='calibration' and two['split']=='test'
    assert one['seed']!=two['seed']
    assert gp_null.data_fingerprint(lc)==one['source_data_sha256']


def test_gp_calibration_rejects_wrong_detector_before_loading():
    with pytest.raises(ValueError,match='tls_gp'):
        gp_null.build_gp_null_table(['A'],'kepler',None,Config(detector='tls'),n_trials=2)


def test_checkpoint_resume_validates_configuration_and_seeds(tmp_path,monkeypatch):
    import pandas as pd
    from starforge.data import loader
    lc=LightCurve('quiet','kepler',np.arange(20.),np.ones(20),np.ones(20)*.01)
    monkeypatch.setattr(loader,'load_star',lambda *a,**kw:lc)
    calls=[]
    def row(star,mission,trial_id,seed,*args):
        calls.append(trial_id)
        return dict(trial_id=trial_id,seed=f'{seed}:{trial_id}',sde_top=4.,
                    split='calibration' if trial_id%2==0 else 'test')
    monkeypatch.setattr(gp_null,'_gp_null_row',row)
    cfg=Config(detector='tls_gp')
    path=tmp_path/'null.parquet'
    table=gp_null.build_gp_null_table(['quiet'],'kepler',None,cfg,n_trials=4,checkpoint=path)
    assert calls==[0,1,2,3] and table.seed.nunique()==4
    assert list(table.split)==['calibration','test','calibration','test']
    assert len(gp_null.build_gp_null_table(['quiet'],'kepler',None,cfg,n_trials=4,checkpoint=path))==4
    assert calls==[0,1,2,3]
    with pytest.raises(ValueError,match='checkpoint'):
        gp_null.build_gp_null_table(['quiet'],'kepler',None,cfg,n_trials=4,seed=1,checkpoint=path)


def test_simulated_covariance_matches_upstream_tls_state_space():
    """Independent dense state propagation catches damped/undamped period swaps."""
    from scipy.linalg import expm
    from transitleastsquares import gp
    time=np.array([0.,.13,.7,1.8,4.7,5.1])
    errors=np.linspace(.001,.003,len(time))
    parameters=dict(sigma=.01,period=3.1,Q0=.2,dQ=.4,f=.7,
                    sigma_slow=.002,rho_slow=2.7,jitter=.0004)
    upstream=gp.RotationBaseline(**parameters)._model(time,errors)
    dense=np.diag(errors**2+parameters['jitter']**2)
    for component in upstream.components:
        if not hasattr(component,'w0'):  # diffuse free offset is a nuisance mean
            continue
        dynamics=np.array([[0.,1.],[-component.w0**2,-component.w0/component.Q]])
        for i in range(len(time)):
            for j in range(len(time)):
                dense[i,j]+=(expm(dynamics*abs(time[i]-time[j]))@component.p0())[0,0]/1e6
    model=gp_null._noise_process(time,errors,parameters)
    lower=model.dot_tril(np.eye(len(time)))
    np.testing.assert_allclose(lower@lower.T,dense,rtol=1e-10,atol=1e-14)


def test_bls_null_calibrates_uncensored_snr_not_diagnostic_sde(monkeypatch):
    lc=LightCurve('quiet','kepler',np.arange(20.),np.ones(20),np.ones(20)*.01)
    model=SimpleNamespace(dot_tril=lambda z:.01*z)
    monkeypatch.setattr(gp_null,'_source_model',lambda *a:(lc,{},model))
    def pipeline(data):
        return SimpleNamespace(candidates=[],search=SimpleNamespace(detector_used='bls',
            meta={'detector_version':'test','passes':[
                dict(sde=100.,statistic=4.,period=5.),
                dict(sde=2.,statistic=8.,period=3.)]}))
    row=gp_null._gp_null_row('quiet','kepler',0,42,'cache',True,'{"detector":"bls"}',pipeline)
    assert row['statistic_top']==8. and row['sde_top']==2.
    assert row['period_top']==3. and row['statistic_name']=='bls_residual_scaled_depth_snr'


def test_pilot_exclusion_retains_identical_trials_and_generates_replacements(tmp_path,monkeypatch):
    from starforge.data import loader
    lc=LightCurve('quiet','kepler',np.arange(20.),np.ones(20),np.ones(20)*.01)
    monkeypatch.setattr(loader,'load_star',lambda *a,**kw:lc)
    calls=[]
    def row(star,mission,trial_id,seed,*args):
        calls.append(trial_id)
        return dict(trial_id=trial_id,seed=f'{seed}:{trial_id}',sde_top=float(trial_id),
                    statistic_top=float(trial_id),statistic_name='tls_sde',
                    split='calibration' if trial_id%2==0 else 'test')
    monkeypatch.setattr(gp_null,'_gp_null_row',row)
    path=tmp_path/'null.parquet';cfg=Config(detector='tls_gp')
    old=gp_null.build_gp_null_table(['quiet'],'kepler',None,cfg,n_trials=4,checkpoint=path)
    final=gp_null.build_gp_null_table(['quiet'],'kepler',None,cfg,n_trials=4,
                                    checkpoint=path,trial_offset=2)
    assert calls==[0,1,2,3,4,5]
    assert final.trial_id.tolist()==[2,3,4,5]
    assert final.statistic_top.tolist()==[2.,3.,4.,5.]
    assert final.attrs['experiment']['trial_offset']==2
    note=final.attrs['resume_migration']
    assert note['excluded_trial_ids']==[0,1] and note['retained_trials']==2
    assert len(note['previous_checkpoint_sha256'])==64
    with pytest.raises(ValueError,match='checkpoint'):
        gp_null.build_gp_null_table(['quiet'],'kepler',None,cfg,n_trials=4,checkpoint=path)
    with pytest.raises(ValueError,match='nonnegative offset'):
        gp_null.build_gp_null_table(['quiet'],'kepler',None,cfg,n_trials=4,trial_offset=-1)
