"""Explicit, isolated CLI launches; rendering never performs a science search."""
from __future__ import annotations

import json
import hashlib
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from starforge.contracts import Config

METHODS = {'tls_gp': '', 'bls': 'bls'}


def prepare(root, detector):
    """Use the calibration's exact configuration, including its point limit."""
    if detector not in METHODS:
        raise ValueError('Choose TLS + GP or standard BLS')
    import pandas as pd
    from run_pipeline import load_null_sde, read_star_list
    null = root / 'results' / METHODS[detector] / 'null_table.parquet'
    if not null.exists():
        raise ValueError('Generate the matching calibration first; its null table is missing.')
    experiment = pd.read_parquet(null).attrs.get('experiment', {})
    cfg = Config(**experiment.get('config', {}))
    if cfg.n_max != 3 or cfg.min_primary_transits != 3 or cfg.n_jobs != 1:
        raise ValueError('This dashboard requires a three-signal, three-event, single-worker calibration.')
    if cfg.detector != detector or experiment.get('mission') != 'kepler':
        raise ValueError('The saved calibration belongs to a different detector or mission.')
    if len(load_null_sde(null, detector, cfg, 'kepler')) < 99:
        raise ValueError('Calibration settings/source do not match, or cannot resolve the 1% operating point.')
    stars = read_star_list(root / 'configs/validation_smoke.txt')
    from starforge.data.loader import load_star
    for star in stars:
        load_star(star, 'kepler', cache_dir=root/'data/cache', offline=True, max_points=cfg.max_points)
    return cfg, null, stars


def command(root, detector, cfg, null, out):
    args = [sys.executable, '-u', str(root/'run_pipeline.py'), '--stars',
            str(root/'configs/validation_smoke.txt'), '--mission', 'kepler',
            '--detector', detector, '--offline', '--null', str(null), '--out', str(out)]
    for key in ['max_points', 'window_days', 'clip_sigma', 'protect_margin',
                'period_min', 'period_max', 'sde_min', 'far']:
        value = getattr(cfg, key)
        if value is not None:
            args += ['--'+key.replace('_','-'), str(value)]
    return args


def validate_output(out, detector, stars, cfg):
    manifest = json.loads((out/'run_manifest.json').read_text())
    actual = manifest.get('stars', [])
    if (manifest.get('failures') or {s['star_id'] for s in actual} != set(stars)
            or manifest.get('config') != asdict(cfg)
            or any(s.get('detector_used') != detector or s.get('null_rows',0) < 99 for s in actual)):
        raise ValueError('Run is incomplete or uncalibrated; previous saved results were preserved.')
    for star in actual:
        if not (out/star['npz']).is_file():
            raise ValueError('A saved light curve is missing; previous results were preserved.')
    return manifest


def publish(root, detector, out, manifest, null):
    """Publish an immutable completed folder through one atomic index replacement."""
    prior = root/'results'/METHODS[detector]
    previous = prior/'run_manifest.json'
    if previous.exists():
        old = json.loads(previous.read_text())
        old_hashes = {s['star_id']:s.get('data_sha256') for s in old.get('stars',[])}
        new_hashes = {s['star_id']:s.get('data_sha256') for s in manifest['stars']}
        same_calibration = (manifest.get('null_file_sha256')
                            and old.get('null_file_sha256') == manifest['null_file_sha256'])
        if old.get('config') == manifest['config'] and old_hashes == new_hashes and same_calibration:
            for name in ['accuracy.json','injection_recovery.parquet','null_stress.parquet']:
                if (prior/name).exists():
                    shutil.copy2(prior/name, out/name)
    if null.resolve() != (out/'null_table.parquet').resolve():
        shutil.copy2(null, out/'null_table.parquet')
    index = root/'results/run_index.json'
    data = json.loads(index.read_text()) if index.exists() else {}
    data[detector] = str(out.relative_to(root/'results'))
    temporary = index.with_suffix('.tmp')
    temporary.write_text(json.dumps(data,indent=2)+'\n')
    temporary.replace(index)


class PipelineJobs:
    def __init__(self, root):
        self.root = Path(root)
        self.lock = threading.Lock()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='starforge-run')
        self.state = None
        self.future = None

    def start(self, detector):
        with self.lock:
            if self.future and not self.future.done():
                raise ValueError('A pipeline is already running. Wait for it to finish.')
            cfg, null, stars = prepare(self.root, detector)
            identity = uuid.uuid4().hex[:12]
            out = self.root/'results/runs'/f'{detector}_{identity}'
            out.mkdir(parents=True)
            # A calibration checkpoint may grow during this run. Every star and
            # the published histogram must use exactly one immutable snapshot.
            frozen_null = out/'null_table.parquet'
            frozen_null.write_bytes(null.read_bytes())
            state = dict(id=identity, detector=detector, status='running', started=time.time(),
                         points=cfg.max_points, stars=len(stars), output=str(out),
                         calibration_sha256=hashlib.sha256(frozen_null.read_bytes()).hexdigest())
            self.state = state
            self.future = self.pool.submit(self._run, state, cfg, frozen_null, stars)
            return dict(state)

    def _run(self, state, cfg, null, stars):
        import fcntl
        out = Path(state['output'])
        args = command(self.root,state['detector'],cfg,null,out)
        try:
            with (self.root/'results/pipeline.lock').open('w') as gate:
                try:
                    fcntl.flock(gate,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    raise ValueError('Another dashboard process is already running a pipeline.')
                environment = {**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}
                environment.pop('ADAPTION_API_KEY',None)
                with (out/'run.log').open('w') as log:
                    log.write('command: '+' '.join(args)+'\n');log.flush()
                    result = subprocess.run(args,cwd=self.root,stdout=log,stderr=subprocess.STDOUT,
                        timeout=600,env=environment)
                if result.returncode:
                    raise ValueError(f'Pipeline exited with code {result.returncode}. See the run log.')
                manifest = validate_output(out,state['detector'],stars,cfg)
                if manifest.get('null_file_sha256') != state['calibration_sha256']:
                    raise ValueError('The run did not use its frozen calibration. Previous results were preserved.')
                publish(self.root,state['detector'],out,manifest,null)
            update = dict(status='completed', candidates=manifest['n_candidates'])
        except subprocess.TimeoutExpired:
            update = dict(status='failed', error='Run exceeded 600 seconds. Previous results were preserved.')
        except Exception as exc:
            update = dict(status='failed',error=str(exc))
        with self.lock:
            self.state.update(**update, seconds=round(time.time()-state['started'],2))
            (out/'job.json').write_text(json.dumps(self.state,indent=2)+'\n')

    def snapshot(self):
        with self.lock:
            result = dict(self.state) if self.state else None
        if result:
            path = Path(result['output'])/'run.log'
            result['log'] = path.read_text(errors='replace')[-6000:] if path.exists() else ''
        return result
