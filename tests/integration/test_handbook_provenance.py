from dataclasses import asdict
import json
from types import SimpleNamespace
import numpy as np
import pandas as pd

from starforge.contracts import Candidate,Config,SearchResult
from tests.integration._fixtures import make_fixture_lc


def test_few_event_signal_is_preserved_outside_primary(monkeypatch):
    from starforge import pipeline
    lc=make_fixture_lc()
    signals=[Candidate(lc.star_id,period=5.,t0=1.,duration=.1,depth=.003,sde=20.,n_transits=5),
             Candidate(lc.star_id,period=30.,t0=2.,duration=.1,depth=.003,sde=25.,n_transits=2)]
    monkeypatch.setattr(pipeline,'search_candidates',lambda *a,**kw:SearchResult(signals,np.array([5.]),np.array([20.]),'tls_gp'))
    result=pipeline.process_star(lc,Config(detector='tls_gp'),np.zeros(1000))
    assert len(result.candidates)==len(result.few_event_candidates)==1
    assert result.few_event_candidates[0].rank==0
    assert result.clean.meta['cleaning']['protect_margin']==.25


def test_gp_nulls_require_matching_configuration_and_exclude_test_rows(tmp_path):
    from run_pipeline import load_null_sde
    import importlib.metadata
    cfg=Config(detector='tls_gp',max_points=5000)
    frame=pd.DataFrame(dict(sde_top=[1.,999.],detector=['tls_gp']*2,split=['calibration','test']))
    frame.attrs['experiment']=dict(mission='kepler',config=asdict(cfg),detector_version=importlib.metadata.version('transitleastsquares'),detector_source=json.loads(importlib.metadata.distribution('transitleastsquares').read_text('direct_url.json') or '{}'))
    path=tmp_path/'null.parquet';frame.to_parquet(path)
    assert load_null_sde(path,'tls_gp',cfg)==[1.]
    assert load_null_sde(path,'tls_gp',Config(detector='tls_gp',max_points=3000))==[]

    assert load_null_sde(path,'tls_gp',cfg,mission='k2')==[]
