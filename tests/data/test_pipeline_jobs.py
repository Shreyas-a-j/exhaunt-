import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import pytest

from dashboard import jobs
from starforge.contracts import Config


def test_command_preserves_calibration_point_limit_and_all_settings(tmp_path):
    cfg=Config(detector='bls',max_points=5000,window_days=1.2,clip_sigma=4.5)
    args=jobs.command(tmp_path,'bls',cfg,tmp_path/'null',tmp_path/'out')
    for flag,value in [('--max-points','5000'),('--window-days','1.2'),('--clip-sigma','4.5'),('--detector','bls')]:
        assert args[args.index(flag)+1]==value
    assert '--offline' in args and '--period-max' not in args


def test_failed_or_uncalibrated_output_cannot_publish(tmp_path):
    cfg=Config(detector='bls',max_points=5000)
    manifest=dict(config=asdict(cfg),stars=[dict(star_id='A',detector_used='bls',null_rows=0,npz='stars/a.npz')],failures=[])
    (tmp_path/'run_manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match='incomplete or uncalibrated'):
        jobs.validate_output(tmp_path,'bls',['A'],cfg)
    manifest['stars'][0]['null_rows']=1000
    (tmp_path/'run_manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match='missing'):
        jobs.validate_output(tmp_path,'bls',['A'],cfg)


def test_publication_keeps_previous_files_and_does_not_reuse_stale_accuracy(tmp_path):
    results=tmp_path/'results';out=results/'runs/bls_test';out.mkdir(parents=True)
    prior=results/'bls';prior.mkdir()
    cfg=asdict(Config(detector='bls',max_points=5000))
    old=dict(config=cfg,null_file_sha256='same-calibration',stars=[dict(star_id='A',data_sha256='old')])
    (prior/'run_manifest.json').write_text(json.dumps(old));(prior/'accuracy.json').write_text('{"old":true}')
    null=prior/'null_table.parquet';null.write_text('fixture')
    new=dict(config=cfg,null_file_sha256='same-calibration',stars=[dict(star_id='A',data_sha256='new')])
    jobs.publish(tmp_path,'bls',out,new,null)
    assert not (out/'accuracy.json').exists()
    assert json.loads((results/'run_index.json').read_text())=={'bls':'runs/bls_test'}
    assert (prior/'accuracy.json').exists()
    jobs.publish(tmp_path,'bls',out,old,null)
    assert json.loads((out/'accuracy.json').read_text())=={'old':True}


def test_job_failure_is_visible_and_keeps_index_unchanged(tmp_path,monkeypatch):
    cfg=Config(detector='bls',max_points=5000)
    null=tmp_path/'null';null.write_text('fixture')
    monkeypatch.setattr(jobs,'prepare',lambda *_:(cfg,null,['A']))
    monkeypatch.setattr(jobs.subprocess,'run',lambda *a,**kw:type('Result',(),{'returncode':3})())
    manager=jobs.PipelineJobs(tmp_path)
    manager.start('bls');manager.future.result(timeout=10)
    state=manager.snapshot()
    assert state['status']=='failed' and 'code 3' in state['error']
    assert not (tmp_path/'results/run_index.json').exists()
    manager.pool.shutdown()


def test_index_rejects_escaped_paths_and_selects_only_complete_runs(tmp_path,monkeypatch):
    from dashboard import data_access as da
    monkeypatch.setattr(da,'RESULTS_DIR',tmp_path)
    (tmp_path/'run_index.json').write_text(json.dumps({'tls_gp':'runs/../../outside','bls':'runs/incomplete'}))
    assert da._run_index()=={}
    complete=tmp_path/'runs/complete';complete.mkdir(parents=True)
    (complete/'run_manifest.json').write_text('{}')
    (tmp_path/'run_index.json').write_text(json.dumps({'tls_gp':'runs/complete'}))
    assert da.available_runs()['TLS + GP']=='runs/complete'
    da.select_run('runs/complete')
    assert da.results_dir()==complete
    da.select_run('')


def test_pair_audit_remains_shared_after_publishing_a_detector_run(tmp_path,monkeypatch):
    from dashboard import data_access as da
    monkeypatch.setattr(da,'RESULTS_DIR',tmp_path)
    run=tmp_path/'runs/published';run.mkdir(parents=True)
    (run/'run_manifest.json').write_text('{}')
    (tmp_path/'run_index.json').write_text('{"tls_gp":"runs/published"}')
    (tmp_path/'pair_summary.json').write_text('{"star_id":"EPIC shared"}')
    pd.DataFrame({'dP':[0.],'loglike':[1.]}).to_parquet(tmp_path/'pair_profile.parquet')
    da.select_run('runs/published')
    try:
        assert da.load_pair_summary()['star_id']=='EPIC shared'
        assert len(da.load_table('pair_profile.parquet'))==1
        assert da.load_table('pair_controls.parquet') is None
        (tmp_path/'pair_summary.json').unlink()
        assert da.load_pair_summary() is None
    finally:
        da.select_run('')


def test_running_checkpoint_cannot_change_a_jobs_calibration(tmp_path,monkeypatch):
    import hashlib
    cfg=Config(detector='bls',max_points=5000)
    null=tmp_path/'growing.parquet';null.write_bytes(b'original-checkpoint')
    expected=hashlib.sha256(null.read_bytes()).hexdigest()
    monkeypatch.setattr(jobs,'prepare',lambda *_:(cfg,null,['A']))
    def run(args,**kwargs):
        used=Path(args[args.index('--null')+1])
        assert used != null and used.read_bytes()==b'original-checkpoint'
        null.write_bytes(b'newer-checkpoint')
        return type('Result',(),{'returncode':0})()
    monkeypatch.setattr(jobs.subprocess,'run',run)
    monkeypatch.setattr(jobs,'validate_output',lambda *_:dict(config=asdict(cfg),
        stars=[dict(star_id='A',data_sha256='source')],n_candidates=1,null_file_sha256=expected))
    manager=jobs.PipelineJobs(tmp_path)
    manager.start('bls');manager.future.result(timeout=10)
    state=manager.snapshot()
    assert state['status']=='completed'
    out=Path(state['output'])
    assert (out/'null_table.parquet').read_bytes()==b'original-checkpoint'
    assert null.read_bytes()==b'newer-checkpoint'
    assert state['calibration_sha256']==expected
    manager.pool.shutdown()


def test_accuracy_is_not_reused_after_calibration_changes(tmp_path):
    results=tmp_path/'results';prior=results/'bls';prior.mkdir(parents=True)
    out=results/'runs/new';out.mkdir(parents=True)
    cfg=asdict(Config(detector='bls',max_points=5000))
    old=dict(config=cfg,null_file_sha256='old',stars=[dict(star_id='A',data_sha256='same')])
    (prior/'run_manifest.json').write_text(json.dumps(old))
    (prior/'accuracy.json').write_text('{"obsolete":true}')
    null=out/'null_table.parquet';null.write_bytes(b'new')
    jobs.publish(tmp_path,'bls',out,{**old,'null_file_sha256':'new'},null)
    assert not (out/'accuracy.json').exists()
    assert null.read_bytes()==b'new'
