import json

import pandas as pd
import pytest

from starforge.rank.benchmark import (PAIR_KEYS, calibrated_injections,
                                      decode_candidates, paired_evidence)


def cases(outcomes):
    rows = []
    for i, value in enumerate(outcomes):
        row = {key: str(i) for key in PAIR_KEYS}
        row['trial_id'] = i
        row['aligned_recovered_at_1pct_fap'] = value
        rows.append(row)
    return pd.DataFrame(rows)


def test_paired_evidence_reports_bls_win_without_manufacturing_gp_superiority():
    result = paired_evidence(cases([True, False, False]), cases([True, True, True]))
    assert (result['both'], result['tls_gp_only'], result['bls_only'], result['neither']) == (1, 0, 2, 0)
    assert result['exact_mcnemar_p'] == .5
    assert paired_evidence(cases([False]), cases([False]))['exact_mcnemar_p'] == 1.


def test_mismatched_or_duplicate_inputs_refuse_comparison():
    a, b = cases([True, False]), cases([True, False])
    b.loc[1, 'injected_data_sha256'] = 'different'
    with pytest.raises(ValueError, match='inputs differ'):
        paired_evidence(a, b)
    a.loc[1, 'trial_id'] = 0
    with pytest.raises(ValueError, match='duplicate'):
        paired_evidence(a, a)


def test_post_calibration_uses_all_blinded_signals_and_requires_phase():
    candidates = [dict(star_id='A', period=3., t0=0., duration=.1, sde=100., depth=.001),
                  dict(star_id='A', period=5., t0=1., duration=.1, sde=20., depth=.002)]
    raw = pd.DataFrame([dict(candidates_json=json.dumps(candidates), period=5., epoch=1.,
                            duration=.1, span_days=30.)])
    result = calibrated_injections(raw, list(range(1000)))
    assert not bool(result.iloc[0].recovered_at_1pct_fap)
    result = calibrated_injections(raw, [0.] * 1000)
    assert bool(result.iloc[0].aligned_recovered_at_1pct_fap)
    assert result.iloc[0].matched_period == 5.
    raw.loc[0, 'epoch'] = 2.
    assert not bool(calibrated_injections(raw, [0.] * 1000).iloc[0].aligned_recovered_at_1pct_fap)
    assert decode_candidates('[]', 30., [0.]) == []


def test_report_keeps_all_cases_and_checks_observed_hashes(tmp_path, monkeypatch):
    import numpy as np
    from starforge.rank import benchmark as b
    protocol = dict(max_points=5000, period_min=.5, period_max=None, window_days=1.,
                    clip_sigma=4., protect_margin=.25, n_max=3, far=.01,
                    injection_grid={'period':[5.], 'depth':[.001], 'duration_factor':[.5]},
                    injections_per_cell=3, null_trials_per_detector=200, timing_repeats=3,
                    limits='Conditional fixture experiment')
    truth = pd.DataFrame([dict(star_id='A', mission='kepler', label='planet', period=5.,
                               duration=.1, depth=.001)])
    monkeypatch.setattr(b, 'truth_set', lambda _: truth)
    null_frame = pd.DataFrame(dict(trial_id=range(200),star_id=['A']*200,
        seed=[str(i) for i in range(200)],split=['calibration','test']*100,
        source_data_sha256=['source']*200,noise_model=['{}']*200,sde_top=np.arange(200)))
    null_frame.attrs['experiment'] = dict(detector_version='v', detector_source={})
    monkeypatch.setattr(b, 'null_streams', lambda *_: (
        {m:null_frame.copy() for m in b.METHODS}, {m:np.arange(100) for m in b.METHODS}))
    for method in b.METHODS:
        folder = tmp_path/'comparison_runs'/method
        folder.mkdir(parents=True)
        raw = cases([False]*3).drop(columns='aligned_recovered_at_1pct_fap')
        raw['star_id'] = 'A'
        for key, value in dict(period=5.,depth=.001,duration=.1,epoch=1.,span_days=30.).items():
            raw[key] = value
        raw['candidates_json'] = json.dumps([dict(star_id='A',period=5.,t0=1.,duration=.1,
            depth=.001,sde=1e4,n_transits=6,tier='candidate')])
        raw.attrs['fingerprint'] = b.fingerprint(protocol)
        from dataclasses import asdict
        raw.attrs['config'] = asdict(b.configuration(protocol, method))
        raw.to_parquet(folder/'raw_injections.parquet', index=False)
        (folder/'candidates.json').write_text(raw.iloc[0].candidates_json)
        (folder/'run_manifest.json').write_text(json.dumps(dict(stars=[dict(star_id='A',
            span_days=30.,data_sha256='same',search=dict(detector_version='v',detector_distribution={}))])))
    timing = pd.DataFrame([dict(star_id='A',detector=m,seconds=1.) for m in b.METHODS])
    timing.to_parquet(tmp_path/'detector_timings.parquet',index=False)
    result = b.report(protocol,tmp_path,measure_timing=False)
    assert result['paired_injections']['both'] == 3
    assert result['paired_injections']['exact_mcnemar_p'] == 1.
    assert result['methods']['bls']['recall']['k'] == 1
    assert 'same number' in result['conclusion']
    assert len(pd.read_parquet(tmp_path/'detector_paired_injections.parquet')) == 3
    path = tmp_path/'comparison_runs/bls/run_manifest.json'
    data = json.loads(path.read_text()); data['stars'][0]['data_sha256'] = 'changed'
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='input arrays differ'):
        b.report(protocol,tmp_path,measure_timing=False)
