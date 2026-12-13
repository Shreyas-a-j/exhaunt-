"""Seeded GP parametric nulls on recorded quiet-star time/error grids. OWNER: D.

These are conditional simulations of fitted quiet-star noise, not independent
observed stars. Search hyperparameters are re-fitted by the full pipeline for each
trial. Calibration and held-out evaluation use distinct random streams.
"""
from __future__ import annotations

from dataclasses import asdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..contracts import LightCurve
from ..detect.search import statistic_name


def data_fingerprint(lc):
    return hashlib.sha256(b''.join(np.asarray(a, dtype=float).tobytes()
                          for a in (lc.time, lc.flux, lc.flux_err))).hexdigest()


def _noise_process(time, errors, parameters):
    """Match TLS's three SHOs, whose rho values are *undamped* periods.

    celerite2.RotationTerm uses damped periods and is not interchangeable here.
    The diffuse free mean in TLS is a nuisance coefficient, not a random draw.
    """
    from celerite2 import GaussianProcess, terms
    p = parameters
    sigma1 = p['sigma'] / np.sqrt(1 + p['f'])
    sigma2 = p['sigma'] * np.sqrt(p['f'] / (1 + p['f']))
    kernel = terms.SHOTerm(sigma=sigma1, rho=p['period'], Q=.5+p['Q0']+p['dQ'])
    kernel += terms.SHOTerm(sigma=sigma2, rho=.5*p['period'], Q=.5+p['Q0'])
    kernel += terms.SHOTerm(sigma=p['sigma_slow'], rho=p['rho_slow'], Q=1/np.sqrt(2))
    model = GaussianProcess(kernel, mean=0.)
    model.compute(time, diag=np.asarray(errors)**2 + p['jitter']**2)
    return model


@lru_cache(maxsize=32)
def _source_model(star, mission, cache_dir, offline, config_json):
    from celerite2 import GaussianProcess, terms
    from transitleastsquares import gp
    from ..data.loader import load_star
    from ..data.clean import clean_lightcurve

    config = json.loads(config_json)
    lc = load_star(star, mission, cache_dir=cache_dir, offline=offline,
                   max_points=config.get('max_points'))
    clean = clean_lightcurve(lc, window_days=config['window_days'],
                             clip_sigma=config['clip_sigma'])
    baseline, _ = gp.RotationBaseline.fit(clean.time, clean.flux_raw, clean.flux_err,
                                         use_threads=1, method='gradient', n_starts=1)
    parameters = {key: float(value) for key, value in baseline.as_dict().items()}
    model = _noise_process(lc.time, lc.flux_err, parameters)
    return lc, parameters, model


def _gp_null_row(star, mission, trial_id, seed, cache_dir, offline, config_json, pipeline_fn):
    lc, parameters, model = _source_model(star, mission, cache_dir, offline, config_json)
    rng = np.random.default_rng(np.random.SeedSequence([seed, trial_id]))
    flux = 1. + model.dot_tril(rng.standard_normal(lc.time.size))
    meta = {key: value for key, value in lc.meta.items()
            if key not in ('input_time','input_flux','keep_quality_nan')}
    meta.update(null_mode='gp_parametric', null_trial=trial_id)
    simulated = LightCurve(lc.star_id, lc.mission, lc.time.copy(), flux,
                           lc.flux_err.copy(), meta)
    result = pipeline_fn(simulated)
    expected_detector=json.loads(config_json).get('detector','tls_gp')
    if result.search.detector_used != expected_detector:
        raise RuntimeError('null trials must keep their explicit detector branch')
    passes = result.search.meta.get('passes', [])
    key = 'statistic' if expected_detector == 'bls' else 'sde'
    peaks = [row for row in passes if np.isfinite(row.get(key,np.nan))]
    if not peaks:
        raise RuntimeError('null search did not record an uncensored search statistic')
    peak = max(peaks,key=lambda row: row[key])
    return dict(star_id=star, mode='gp_parametric', sde_top=float(peak['sde']),
                statistic_top=float(peak[key]), statistic_name=statistic_name(expected_detector),
                period_top=float(peak['period']), n_candidates=len(result.candidates),
                detector=expected_detector, detector_version=result.search.meta['detector_version'],
                trial_id=trial_id, seed=f'{seed}:{trial_id}',
                split='calibration' if trial_id % 2 == 0 else 'test',
                source_data_sha256=data_fingerprint(lc),
                noise_model=json.dumps(parameters,sort_keys=True),
                time_format=lc.meta.get('time_format','unknown'),
                time_scale=lc.meta.get('time_scale','unknown'),
                time_reference_jd=lc.meta.get('time_reference_jd',np.nan))


def build_gp_null_table(star_ids, mission, pipeline_fn, cfg, n_trials=2000, seed=0,
                        cache_dir='data/cache', n_jobs=1, offline=False,
                        checkpoint=None, batch_size=16, trial_offset=0):
    """Bounded, resumable independent streams; half calibration, half held out."""
    from ..data.loader import load_star
    from joblib import Parallel, delayed, parallel_config
    import importlib.metadata

    bases = list(dict.fromkeys(star_ids))
    if not bases or n_trials < 2 or n_jobs < 1 or batch_size < 1 or trial_offset < 0:
        raise ValueError('quiet bases, >=2 trials, positive jobs/batch size and nonnegative offset are required')
    if cfg.detector not in ('tls_gp','bls'):
        raise ValueError('GP-noise calibration requires an explicit tls_gp or bls detector')
    config = asdict(cfg)
    config_json = json.dumps(config,sort_keys=True)
    fingerprints = {star:data_fingerprint(load_star(star,mission,cache_dir=cache_dir,
                    offline=offline,max_points=config.get('max_points'))) for star in bases}
    experiment = dict(bases=bases,mission=mission,config=config,n_trials=n_trials,
                      seed=seed,source_data_sha256=fingerprints,
                      detector_version=importlib.metadata.version('transitleastsquares' if cfg.detector=='tls_gp' else 'astropy'),
                      detector_source=json.loads(importlib.metadata.distribution('transitleastsquares' if cfg.detector=='tls_gp' else 'astropy').read_text('direct_url.json') or '{}'),
                      statistic='maximum uncensored SDE across every extraction pass',
                      generator='TLS-matched three undamped-period SHOTerms + measurement errors + jitter (mapping v2)',
                      interpretation='Conditional fitted-noise simulations; repeated bases are not independent observed stars. Calibration/test streams are distinct.')
    if cfg.detector=='bls':
        from ..detect.search import BLS_IMPLEMENTATION
        experiment.update(calibration_statistic=statistic_name('bls'),
                          statistic='maximum uncensored BLS depth SNR across every extraction pass',
                          generator_tls_version=importlib.metadata.version('transitleastsquares'),
                          generator_source=json.loads(importlib.metadata.distribution('transitleastsquares').read_text('direct_url.json') or '{}'),
                          detector_implementation=BLS_IMPLEMENTATION)
    if trial_offset:
        experiment['trial_offset'] = int(trial_offset)
    checkpoint = Path(checkpoint) if checkpoint else None
    table = pd.DataFrame()
    if checkpoint and checkpoint.exists():
        table = pd.read_parquet(checkpoint)
        previous = table.attrs.get('experiment', {})
        old_offset = int(previous.get('trial_offset', 0))
        if table['trial_id'].duplicated().any():
            raise ValueError('duplicate null trial IDs in checkpoint')
        if not table.trial_id.between(old_offset, old_offset+int(previous.get('n_trials',0))-1).all():
            raise ValueError('null checkpoint has trial IDs outside its declared experiment')
        if previous != experiment:
            unchanged = {k:v for k,v in previous.items() if k != 'trial_offset'} == {
                k:v for k,v in experiment.items() if k != 'trial_offset'}
            if not unchanged or trial_offset <= old_offset:
                raise ValueError('null checkpoint differs in data, configuration, seed, detector or trial count')
            # Identical seeded trials retain their meaning. Exclude development
            # streams and generate replacements, never relabel their outcomes.
            excluded = table.loc[table.trial_id < trial_offset, 'trial_id'].tolist()
            table = table[table.trial_id.between(trial_offset, trial_offset+n_trials-1)].copy()
            table.attrs['resume_migration'] = dict(previous_experiment=previous,
                previous_checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                excluded_trial_ids=excluded, retained_trials=len(table),
                reason='Exclude development-pilot streams; unchanged seeded generator and statistic')
        if cfg.detector == 'tls_gp':
            # Legacy GP rows already store exactly this statistic as sde_top.
            table['statistic_top'] = (table['statistic_top'].fillna(table.sde_top)
                                     if 'statistic_top' in table else table.sde_top)
            table['statistic_name'] = statistic_name('tls_gp')
    resume_migration = table.attrs.get('resume_migration')
    completed = set(table['trial_id']) if len(table) else set()
    pending = [i for i in range(trial_offset, trial_offset+n_trials) if i not in completed]
    with parallel_config(backend='loky',inner_max_num_threads=1):
        workers = Parallel(n_jobs=n_jobs)
        for offset in range(0,len(pending),batch_size):
            ids = pending[offset:offset+batch_size]
            rows = workers(delayed(_gp_null_row)(bases[(i//2)%len(bases)],mission,i,seed,
                           str(cache_dir),bool(offline),config_json,pipeline_fn) for i in ids)
            table = pd.concat([table,pd.DataFrame(rows)],ignore_index=True)
            table = table.sort_values('trial_id').reset_index(drop=True)
            table.attrs['experiment'] = experiment
            if resume_migration:
                table.attrs['resume_migration'] = resume_migration
            if checkpoint:
                checkpoint.parent.mkdir(parents=True,exist_ok=True)
                temporary = checkpoint.with_suffix('.partial.parquet')
                table.to_parquet(temporary,index=False)
                temporary.replace(checkpoint)
            print(f'GP null trials complete: {len(table)}/{n_trials}',flush=True)
    return table
