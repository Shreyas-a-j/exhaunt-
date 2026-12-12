"""Case-study orchestration: synthetic inputs, real artifact and verdict contracts."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import run_case_study as case
from starforge.contracts import Candidate
from tests.integration._fixtures import make_fixture_lc


@pytest.fixture
def case_inputs(monkeypatch):
    from starforge.data import loader
    calls = []

    def load(star, mission, **kwargs):
        calls.append(kwargs)
        return make_fixture_lc(star, mission)

    signals = [Candidate('target', period=9.4883, t0=1., duration=.15,
                         depth=.002, snr=20., n_transits=7),
               Candidate('target', period=9.4835, t0=5.6, duration=.14,
                         depth=.0015, snr=15., n_transits=7)]
    monkeypatch.setattr(loader, 'load_star', load)
    monkeypatch.setattr(case, 'process_star', lambda *a, **kw: SimpleNamespace(candidates=signals))
    monkeypatch.setattr(case, 'fit_noise', lambda *a, **kw: SimpleNamespace(hyperparams={}))
    monkeypatch.setattr(case, 'profile_dP', lambda *a, **kw: pd.DataFrame({
        'dP': [0., .0048], 'loglike': [0., 5.], 'signal_lost': [False, False],
        'params_json': ['{}', '{}']}))
    return signals, calls


def test_real_profile_and_controls_are_written_and_decided(tmp_path, monkeypatch, case_inputs):
    from starforge.data import loader
    signals, calls = case_inputs
    bases = tmp_path / 'bases.txt'
    bases.write_text('quiet\n')

    def controls(ids, mission, specs, pair_fn, **kwargs):
        loader.load_star(ids[0], mission)
        rows = [dict(kind=kind, split=split, lam=lam, snr=15., signal_lost=False)
                for kind, split, lam, count in [('null', 'calibration', 1., 100),
                                               ('null', 'test', 1., 100),
                                               ('alt', 'test', 20., 100)] for _ in range(count)]
        return pd.DataFrame(rows)

    monkeypatch.setattr(case, 'run_pair_controls', controls)
    assert case.main(['--star', 'target', '--offline', '--author', 'EVEREST',
                      '--control-stars', str(bases), '--batch-size', '1000', '--out', str(tmp_path)]) == 0
    summary = json.loads((tmp_path / 'pair_summary.json').read_text())
    assert summary['stub'] is False
    assert summary['verdict']['label'] == 'differential_supported'
    assert summary['lam'] == 10.
    assert summary['power_check']['n_events1'] > 0
    assert len(pd.read_parquet(tmp_path / 'pair_profile.parquet')) == 2
    assert len(pd.read_parquet(tmp_path / 'pair_controls.parquet')) == 300
    assert all(c['offline'] is True for c in calls)
    assert all(c['author'] == 'EVEREST' for c in calls)


def test_missing_controls_give_explicit_abstain(tmp_path, case_inputs):
    assert case.main(['--star', 'target', '--offline', '--out', str(tmp_path)]) == 0
    summary = json.loads((tmp_path / 'pair_summary.json').read_text())
    assert summary['pair_found'] is True
    assert summary['verdict']['label'] == 'abstain'
    assert pd.read_parquet(tmp_path / 'pair_controls.parquet').empty


def test_no_pair_still_writes_all_artifacts(tmp_path, case_inputs):
    case_inputs[0].pop()
    assert case.main(['--star', 'target', '--offline', '--out', str(tmp_path)]) == 0
    summary = json.loads((tmp_path / 'pair_summary.json').read_text())
    assert summary['verdict']['label'] == 'abstain'
    assert summary['pair_found'] is False
    assert pd.read_parquet(tmp_path / 'pair_profile.parquet').empty


def test_same_transit_cannot_count_as_two_signals():
    one = Candidate('A', period=5., t0=0., duration=.1)
    duplicate = Candidate('A', period=5., t0=5., duration=.1)
    assert case._select_pair([one, duplicate]) is None
    duplicate.t0 = 2.5
    assert case._select_pair([one, duplicate]) is not None


def test_targeted_search_is_recorded(tmp_path, monkeypatch, case_inputs):
    signals, _ = case_inputs
    modes = []

    def search(lc, cfg, **kwargs):
        modes.append((cfg.period_min, cfg.period_max))
        return SimpleNamespace(candidates=[] if len(modes) == 1 else signals)

    monkeypatch.setattr(case, 'process_star', search)
    assert case.main(['--star', 'target', '--offline', '--out', str(tmp_path)]) == 0
    assert modes[-1] == (9.3, 9.7)
    assert json.loads((tmp_path / 'pair_summary.json').read_text())['search_mode'] == 'targeted'


def test_missing_cache_produces_failure_summary(tmp_path, monkeypatch):
    from starforge.data import loader

    def missing(*a, **kw):
        raise FileNotFoundError('cache missing; offline=True')

    monkeypatch.setattr(loader, 'load_star', missing)
    assert case.main(['--star', 'missing', '--offline', '--out', str(tmp_path)]) == 1
    summary = json.loads((tmp_path / 'pair_summary.json').read_text())
    assert summary['verdict']['label'] == 'abstain'
    assert 'cache missing' in summary['note']


def test_control_checkpoint_resumes_without_repeating_completed_trials(tmp_path, monkeypatch, case_inputs):
    bases = tmp_path / 'bases.txt'
    bases.write_text('quiet\n')
    completed = []
    fail = [True]

    def controls(ids, mission, specs, pair_fn, **kwargs):
        if completed and fail[0]:
            raise RuntimeError('interrupted control batch')
        completed.extend(s['kind'] for s in specs)
        return pd.DataFrame([dict(kind=s['kind'], split=s['split'], lam=1., snr=10.,
                                   signal_lost=False) for s in specs])

    monkeypatch.setattr(case, 'run_pair_controls', controls)
    args = ['--star', 'target', '--offline', '--control-stars', str(bases),
            '--n-null', '1', '--n-alt', '1', '--batch-size', '1', '--out', str(tmp_path)]
    assert case.main(args) == 1
    checkpoint = pd.read_parquet(tmp_path / 'pair_controls.parquet')
    assert checkpoint.attrs['completed_specs'] == 1
    fail[0] = False
    assert case.main(args + ['--resume']) == 0
    assert completed == ['null', 'alt']
    assert len(pd.read_parquet(tmp_path / 'pair_controls.parquet')) == 2


def test_fisher_timing_proxy_improves_with_signal_depth():
    from starforge.contracts import CleanLC
    lc = make_fixture_lc()
    clean = CleanLC(lc.star_id, lc.time, lc.flux, lc.flux, lc.flux_err,
                    np.ones_like(lc.time))
    signals = [Candidate('A', period=5., t0=1., duration=.12, depth=.001, n_transits=14),
               Candidate('A', period=5., t0=3.5, duration=.12, depth=.001, n_transits=14)]
    noise = SimpleNamespace(solve=lambda vector: vector / 1e-8)
    first = case._power_check(clean, noise, signals, .0048, .0204)
    for signal in signals:
        signal.depth *= 2
    second = case._power_check(clean, noise, signals, .0048, .0204)
    assert np.isfinite(first['expected_sigma_dP_days'])
    assert second['sigma_t1_days'] == pytest.approx(first['sigma_t1_days'] / 2)
