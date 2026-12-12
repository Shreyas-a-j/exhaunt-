import numpy as np
import pandas as pd
import pytest
import altair as alt

from dashboard import charts, data_access as da


def test_interactive_stage_specs_keep_markers_zero_epoch_and_valid_schema(monkeypatch,tmp_path):
    monkeypatch.setattr(da,'RESULTS_DIR',tmp_path/'absent')
    da.select_run('')
    candidate=da.load_candidates()[0]
    candidate=dict(candidate,t0=0.)
    curve=da.load_star_curve(candidate)
    specs=[charts.signal(curve,stage) for stage in ['input','screened','flat']]
    specs += [charts.folded(curve,candidate),charts.retention(curve),charts.spectrum(curve,candidate)]
    for spec in specs:
        alt.Chart.from_dict(spec,validate=True)
    assert specs[0]['layer'][0]['encoding']['shape']['scale']['range']==['circle','cross','triangle-up']
    assert len(specs[0]['layer'][0]['data']['values'])==len(curve['time_in'])
    assert 'params' in specs[0]['layer'][0]
    assert sum('params' in layer for layer in specs[0]['layer'])==1
    assert len(specs[3]['layer'][2]['data']['values'])>0


def test_unknown_metrics_are_not_drawn_as_zero_and_false_alarms_have_intervals():
    metric={'k':0,'n':1000,'value':0.,'ci':[0.,.0037]}
    spec=charts.metric_bars({'methods':{'bls':{'held_out_false_alarm':metric}}})
    alt.Chart.from_dict(spec,validate=True)
    assert spec['data']['values']==[dict(method='Standard BLS',measure='Held-out noise alarms',value=0.,lo=0.,hi=.37,count='0/1000')]
    assert charts.values(pd.DataFrame({'x':[np.nan,np.inf]}))==[{'x':None},{'x':None}]
    assert charts.null_histogram(None,1.) is None
    null=charts.null_histogram(pd.DataFrame({'sde_top':[1.,2.],'split':['calibration','test']}),1.5)
    alt.Chart.from_dict(null,validate=True)


def test_pipeline_explorer_renders_both_flows_without_launching_science(monkeypatch,tmp_path):
    from streamlit.testing.v1 import AppTest
    from dashboard import app
    monkeypatch.setattr(da,'RESULTS_DIR',tmp_path/'absent')
    at=AppTest.from_file(app.__file__,default_timeout=60).run()
    at.sidebar.radio[0].set_value('Pipelines').run()
    assert not at.exception
    assert {'Run TLS + GP pipeline','Run BLS pipeline'} <= {b.label for b in at.button}
    assert any('No saved run' in i.value for i in at.info)


def test_vetting_unknown_does_not_become_a_pass():
    chart=charts.vetting({'flags':{'secondary':{'flag':False,'note':'not evaluated'},
                                    'odd_even':{'flag':True,'value':4.,'threshold':3.,'severity':'hard'}}})
    alt.Chart.from_dict(chart,validate=True)
    assert [r['result'] for r in chart['data']['values']]==['Not evaluated','Flag raised']
    assert charts.vetting({}) is None


def test_legacy_curve_does_not_claim_to_show_original_dropped_points(monkeypatch,tmp_path):
    from streamlit.testing.v1 import AppTest
    from dashboard import app
    monkeypatch.setattr(da,'RESULTS_DIR',tmp_path/'absent')
    original=da.load_star_curve
    def legacy(candidate):
        return {key:value for key,value in original(candidate).items() if key not in ('time_in','flux_in','stage')}
    monkeypatch.setattr(da,'load_star_curve',legacy)
    at=AppTest.from_file(app.__file__,default_timeout=60).run()
    at.sidebar.radio[0].set_value('Candidate quick check').run()
    assert not at.exception
    assert any('older result did not save original' in i.value for i in at.info)
    assert not any(h.value=='1 · Input — all measurements' for h in at.subheader)


def test_null_histogram_uses_named_statistic_instead_of_legacy_sde():
    table = pd.DataFrame({'sde_top':[100.,200.], 'statistic_top':[4.,8.],
                          'split':['calibration','test']})
    spec=charts.null_histogram(table,7.)
    assert [row['statistic'] for row in spec['layer'][0]['data']['values']]==[4.,8.]
    assert spec['layer'][0]['encoding']['x']['field']=='statistic'
    assert spec['layer'][1]['data']['values']==[{'threshold':7.}]


def test_accuracy_names_the_bls_statistic_and_separates_period_search(monkeypatch,tmp_path):
    from streamlit.testing.v1 import AppTest
    from dashboard import app
    monkeypatch.setattr(da,'RESULTS_DIR',tmp_path/'absent')
    metric=dict(k=5,n=5,value=1.,ci=[.48,1.])
    monkeypatch.setattr(da,'load_accuracy',lambda:dict(detector='bls',
        statistic_name='bls_residual_scaled_depth_snr',statistic_threshold=50.,far=.01,
        period_search_recovery=metric,recall=dict(k=4,n=5,value=.8,ci=[.28,.99])))
    at=AppTest.from_file(app.__file__,default_timeout=60).run()
    at.sidebar.radio[0].set_value('Accuracy').run()
    assert not at.exception
    assert any('Residual-scaled transit-depth SNR' in c.value for c in at.caption)
    tables=[x.value for x in at.dataframe]
    assert any('Known-planet periods found' in table.get('Measure',[]).tolist()
               for table in tables if 'Measure' in table)
