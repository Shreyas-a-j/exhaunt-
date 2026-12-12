#!/usr/bin/env python3
"""Measured paired-period audit with held-out injection controls. OWNER: A.

Write the profile, controls and decision even when the evidence requires abstention.
The targeted retry is recorded, never substituted silently for the broad search.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timezone
import json
import hashlib
from pathlib import Path
import time

import numpy as np
import pandas as pd

from starforge.contracts import Config, PairConfig, to_jsonable
from starforge.data.clean import clean_lightcurve
from starforge.decide.verdict import decide
from starforge.pair.joint import make_template, pair_lambda, profile_dP
from starforge.pair.noise import fit_noise
from starforge.pair.power import expected_sigma_dP, required_timing_precision
from starforge.pipeline import process_star
from starforge.validate.pair_controls import CONTROL_COLUMNS, make_pair_specs, run_pair_controls
from run_pipeline import load_null_sde, read_star_list

DEFAULT_OUT = Path(__file__).resolve().parent / 'results'
PROFILE_COLUMNS = ['dP', 'loglike', 'signal_lost', 'params_json']


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--star', required=True)
    parser.add_argument('--mission', default='k2', choices=['kepler', 'k2', 'tess'])
    parser.add_argument('--author', default=None)
    parser.add_argument('--out', default=str(DEFAULT_OUT))
    parser.add_argument('--cache-dir', default='data/cache')
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--detector', default='tls_gp', choices=['tls_gp', 'bls', 'tls', 'auto'])
    parser.add_argument('--max-points', type=int, default=None)
    parser.add_argument('--null', default=None, help='Layer 1 SDE null table')
    parser.add_argument('--control-stars', help='quiet base-star list in the same mission')
    parser.add_argument('--control-author', default=None)
    parser.add_argument('--controls', help='reuse this run\'s pair-controls parquet')
    parser.add_argument('--n-null', type=int, default=200)
    parser.add_argument('--n-alt', type=int, default=100)
    parser.add_argument('--n-jobs', type=int, default=1)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--dp-alt', type=float, default=.0048,
                        help='prespecified injected alternative offset, days')
    parser.add_argument('--grid-n', type=int, default=41)
    parser.add_argument('--grid-halfwidth', type=float, default=.02)
    parser.add_argument('--kernel', choices=['matern32', 'sho'], default='matern32')
    parser.add_argument('--window-days', type=float, default=1.)
    args = parser.parse_args(argv)
    if args.n_null < 0 or args.n_alt < 0 or args.n_jobs < 1 or args.grid_n < 3 or args.batch_size < 1:
        parser.error('counts must be nonnegative; jobs >= 1 and grid-n >= 3')
    if args.dp_alt <= 0 or args.grid_halfwidth <= 0 or args.window_days <= 0:
        parser.error('offset, grid width and cleaning window must be positive')
    return args


def _select_pair(candidates):
    for i, first in enumerate(candidates):
        for second in candidates[i + 1:]:
            if not all(np.isfinite(v) and v > 0 for v in
                       [first.period, second.period, first.duration, second.duration]):
                continue
            separation = abs((second.t0 - first.t0 + .5 * first.period) % first.period
                             - .5 * first.period)
            if (abs(first.period - second.period) / first.period < .01
                    and separation > .75 * (first.duration + second.duration)):
                return first, second
    return None


@contextmanager
def _control_loader(offline, author, max_points=None):
    """Apply download policy to D's frozen loader call, including thread workers."""
    from starforge.data import loader
    original = loader.load_star

    def load(*args, **kwargs):
        kwargs['offline'] = bool(offline)
        kwargs.setdefault('author', author)
        if max_points is not None:
            kwargs['max_points'] = max_points
        return original(*args, **kwargs)

    loader.load_star = load
    try:
        yield
    finally:
        loader.load_star = original


def _write_outputs(out, summary, profile, controls, started):
    summary['seconds'] = time.perf_counter() - started
    profile.to_parquet(out / 'pair_profile.parquet', index=False)
    controls.to_parquet(out / 'pair_controls.parquet', index=False)
    (out / 'pair_summary.json').write_text(json.dumps(to_jsonable(summary), indent=2) + '\n')
    print(f"pair rows: profile={len(profile)}, controls={len(controls)}")
    print(f"verdict: {summary['verdict']['label']}; seconds: {summary['seconds']:.2f}")
    print(f"wrote {out / 'pair_summary.json'}, {out / 'pair_profile.parquet'}, "
          f"{out / 'pair_controls.parquet'}")


def _power_check(clean, noise, pair, dp_alt, exposure):
    """Conditional Fisher timing proxy with the fitted noise and fixed dip shapes."""
    sigmas = []
    for signal in pair:
        errors = []
        if callable(getattr(noise, 'solve', None)):
            epsilon = float(np.median(np.diff(clean.time))) / 10.
            plus = make_template(clean.time, signal.period, signal.t0 + epsilon,
                                 signal.duration, exposure)
            minus = make_template(clean.time, signal.period, signal.t0 - epsilon,
                                  signal.duration, exposure)
            derivative = signal.depth * (plus - minus) / (2 * epsilon)
            epochs = np.rint((clean.time - signal.t0) / signal.period).astype(int)
            for epoch in np.unique(epochs):
                local = np.where(epochs == epoch, derivative, 0.)
                information = float(local @ noise.solve(local))
                if np.isfinite(information) and information > 0:
                    errors.append(1 / np.sqrt(information))
        sigmas.append(float(np.median(errors)) if errors else np.nan)
    one, two = pair
    return dict(n_events1=one.n_transits, n_events2=two.n_transits,
                injected_dP_days=dp_alt, z_target=5.,
                sigma_t1_days=sigmas[0], sigma_t2_days=sigmas[1],
                expected_sigma_dP_days=expected_sigma_dP(
                    one.n_transits, two.n_transits, *sigmas),
                required_sigma_t_days=required_timing_precision(
                    one.n_transits, two.n_transits, dp_alt, 5.),
                note='Conditional Fisher timing proxy with fixed dip shapes and fitted noise; the ephemeris formula assumes independent consecutive events. Empirical injection controls determine the verdict.')


def main(argv=None):
    args = parse_args(argv)
    from starforge.data.loader import load_star
    from joblib import parallel_config

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    profile = pd.DataFrame(columns=PROFILE_COLUMNS)
    controls = pd.DataFrame(columns=CONTROL_COLUMNS)
    summary = dict(star_id=args.star, mission=args.mission, author=args.author,
                   generated=datetime.now(timezone.utc).isoformat(timespec='seconds'),
                   stub=False, pair_found=False, search_mode='broad',
                   verdict=to_jsonable(decide(None, None, np.nan)),
                   detector=args.detector, kernel=args.kernel, seed=args.seed)
    try:
        lc = load_star(args.star, args.mission, cache_dir=args.cache_dir,
                       author=args.author, offline=args.offline, max_points=args.max_points)
        cfg = Config(detector=args.detector, window_days=args.window_days, max_points=args.max_points)
        result = process_star(lc, cfg, null_sde=None)
        if args.null:
            from starforge.rank.score import score_and_rank
            actual = result.search.detector_used
            matched = load_null_sde(args.null, actual, cfg, args.mission)
            result.candidates = score_and_rank(result.candidates, matched)
        pair = _select_pair(result.candidates)
        if pair is None:
            summary['search_mode'] = 'targeted'
            targeted = replace(cfg, period_min=9.3, period_max=9.7, n_max=2)
            result = process_star(lc, targeted, null_sde=None)
            if args.null:
                actual = result.search.detector_used
                result.candidates = score_and_rank(result.candidates, load_null_sde(args.null, actual, targeted, args.mission))
            pair = _select_pair(result.candidates)
        summary['n_candidates'] = len(result.candidates)
        summary['input_points'] = int(lc.time.size)
        summary['flux_err_source'] = lc.meta.get('flux_err_source', 'flux_err')
        summary['time_coordinates'] = {key:lc.meta.get(key) for key in ('time_format','time_scale','time_reference_jd')}
        summary['search_provenance'] = result.search.meta if hasattr(result, 'search') else {}
        summary['max_points'] = args.max_points
        if pair is None:
            summary['note'] = 'No two independent near-equal-period signals were recovered, including the recorded targeted retry.'
            _write_outputs(out, summary, profile, controls, started)
            return 0

        first, second = pair
        clean = clean_lightcurve(lc, protect=list(pair), window_days=args.window_days)
        noise = fit_noise(clean, list(pair), kernel=args.kernel)
        pair_cfg = PairConfig(kernel=args.kernel,
                              exposure_days=float(lc.meta.get('cadence_days', .0204)),
                              dP_grid_n=args.grid_n,
                              dP_grid_halfwidth=args.grid_halfwidth)
        pair_cfg.window_days = args.window_days
        grid = np.unique(np.r_[np.linspace(-args.grid_halfwidth, args.grid_halfwidth,
                                          args.grid_n), 0.])
        profile = profile_dP(clean, noise, first, second, grid, pair_cfg.exposure_days)
        summary.update(pair_found=True, periods=[first.period, second.period],
                       candidates=to_jsonable(list(pair)), noise=noise.hyperparams,
                       control_requested=dict(null=args.n_null, alt=args.n_alt,
                                              dp_alt=args.dp_alt))
        summary['power_check'] = _power_check(clean, noise, pair, args.dp_alt,
                                              pair_cfg.exposure_days)
        target_snr = min(first.snr, second.snr)
        fingerprint = hashlib.sha256(b''.join(np.asarray(a, dtype=float).tobytes()
                                    for a in (lc.time, lc.flux, lc.flux_err))).hexdigest()
        calibration_meta = dict(star_id=args.star, periods=summary['periods'],
                                depths=[first.depth, second.depth],
                                durations=[first.duration, second.duration],
                                exposure_days=pair_cfg.exposure_days, data_sha256=fingerprint,
                                kernel=args.kernel, grid_n=args.grid_n,
                                grid_halfwidth=args.grid_halfwidth, window_days=args.window_days,
                                time_coordinates=summary['time_coordinates'], max_points=args.max_points)
        if args.controls:
            summary['controls_source'] = 'validated saved table'
            controls = pd.read_parquet(args.controls)
            metadata = controls.attrs.get('case_study', {})
            if metadata != calibration_meta:
                raise ValueError('controls metadata does not match target, signals and fitting settings')
        elif args.control_stars:
            bases = read_star_list(args.control_stars)
            specs = make_pair_specs(args.n_null, args.n_alt, args.dp_alt,
                                    first.period, first.duration, second.duration,
                                    first.depth, second.depth, args.seed)

            def calibrated_pair(base, s1, s2, ignored_cfg):
                return pair_lambda(base, s1, s2, pair_cfg)

            control_author = args.control_author or args.author
            for spec in specs:
                spec.update(offline=args.offline, author=control_author, max_points=args.max_points)
                coordinates=summary['time_coordinates']
                if coordinates.get('time_scale') not in (None,'unknown'):
                    spec['time_coordinates']=coordinates
            run_meta = dict(seed=args.seed, n_null=args.n_null, n_alt=args.n_alt,
                            dp_alt=args.dp_alt, bases=bases, author=control_author,
                            batch_size=args.batch_size)
            checkpoint = out / 'pair_controls.parquet'
            completed = 0
            if args.resume and checkpoint.exists():
                controls = pd.read_parquet(checkpoint)
                if (controls.attrs.get('case_study') != calibration_meta
                        or controls.attrs.get('control_run') != run_meta):
                    raise ValueError('checkpoint does not match the requested control run')
                completed = int(controls.attrs.get('completed_specs', 0))
                if not 0 <= completed <= len(specs):
                    raise ValueError('invalid checkpoint progress')
            summary['resumed_specs'] = completed
            summary['controls_source'] = 'checkpoint' if completed else 'generated'
            profile.to_parquet(out / 'pair_profile.parquet', index=False)
            with _control_loader(args.offline, control_author, args.max_points), \
                    parallel_config(backend='loky', inner_max_num_threads=1):
                for offset in range(completed, len(specs), args.batch_size):
                    batch = specs[offset:offset + args.batch_size]
                    rows = run_pair_controls(bases, args.mission, batch, calibrated_pair,
                                             n_jobs=args.n_jobs, cache_dir=args.cache_dir)
                    controls = rows if controls.empty else pd.concat([controls, rows], ignore_index=True)
                    controls.attrs = dict(case_study=calibration_meta, control_run=run_meta,
                                          completed_specs=offset + len(batch))
                    temporary = out / 'pair_controls.partial.parquet'
                    controls.to_parquet(temporary, index=False)
                    temporary.replace(checkpoint)
                    print(f"controls completed: {offset + len(batch)}/{len(specs)}; rows: {len(controls)}", flush=True)
            summary['control_stars'] = bases
        verdict = decide(profile, controls, target_snr)
        summary['verdict'] = to_jsonable(verdict)
        summary['lam'] = verdict.lam
        if len(profile):
            best = profile.loc[profile['loglike'].idxmax()]
            summary['dP_hat'] = float(best['dP'])
            summary['signal_lost'] = bool(best['signal_lost'])
            fit = json.loads(best.get('params_json', '{}'))
            if 'period1' in fit and 'period2' in fit:
                summary['fitted_periods'] = [fit['period1'], fit['period2']]
                summary['fit_params'] = fit
        summary['note'] = ('Empirical controls use the recorded quiet-star sample; '
                           'quiet stars may contain undetected planets.' if len(controls)
                           else 'No pair calibration controls supplied; the result is an abstention.')
        if len(controls) and verdict.notes.get('snr_filtered') is False:
            summary['note'] += (' No SNR-matched alternative trials were available; the fixed rule uses all held-out alternatives. Reported power applies to that recorded control sample.')
    except Exception as exc:
        summary['note'] = f'Case study unavailable: {exc}'
        summary['verdict'] = to_jsonable(decide(None, None, np.nan))
        _write_outputs(out, summary, profile, controls, started)
        print(summary['note'])
        return 1
    _write_outputs(out, summary, profile, controls, started)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
