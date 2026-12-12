"""Injection controls for the paired-period audit. OWNER: D.

``make_pair_specs`` creates alternating null (dP = 0) and alternative (dP > 0)
specifications split into calibration and test halves. ``run_pair_controls``
injects each pair into a quiet base star and records C's pair statistic. A failed
spec is logged and skipped; it never kills the control run.
"""
from __future__ import annotations

import logging

import numpy as np

from ..contracts import Candidate, PairConfig

LOG = logging.getLogger(__name__)
CONTROL_COLUMNS = ["kind", "split", "dP_true", "snr", "lam", "dP_hat",
                   "signal_lost", "seed"]


def make_pair_specs(n_null, n_alt, dP_alt, period1, duration1, duration2, depth1,
                    depth2, seed) -> list[dict]:
    """Alternate null (dP=0) and alternative (dP=dP_alt) specs, calibration/test splits."""
    rng = np.random.default_rng(int(seed))
    specs = []
    total = int(n_null) + int(n_alt)
    for i in range(total):
        kind = "null" if i < int(n_null) else "alt"
        dP = 0.0 if kind == "null" else float(dP_alt)
        t01 = float(period1) * (0.15 + 0.7 * rng.random())
        # second signal about 175 degrees away in phase
        t02 = t01 + (175.0 / 360.0) * (float(period1) - dP)
        specs.append({
            "kind": kind,
            "split": "calibration" if i % 2 == 0 else "test",
            "dP": dP,
            "dP_true": dP,
            "period1": float(period1),
            "period2": float(period1) - dP,
            "t01": t01,
            "t02": float(t02),
            "depth1": float(depth1),
            "depth2": float(depth2),
            "duration1": float(duration1),
            "duration2": float(duration2),
            "seed": int(seed),
        })
    return specs


def _signal_snr(lc, period, t0, duration, depth) -> float:
    time = np.asarray(lc.time, dtype=float)
    flux = np.asarray(lc.flux, dtype=float)
    phase = ((time - float(t0) + 0.5 * float(period)) % float(period)) - 0.5 * float(period)
    inside = np.abs(phase) < 0.5 * float(duration)
    outside = np.abs(phase) > float(duration)
    n_in = int(np.count_nonzero(inside))
    if n_in == 0 or np.count_nonzero(outside) < 2:
        return float("nan")
    scatter = float(np.std(flux[outside], ddof=1))
    if not np.isfinite(scatter) or scatter <= 0.0:
        return float("nan")
    return float(depth) / (scatter / np.sqrt(n_in))


def _control_row(task: dict) -> dict | None:
    try:
        from ..data.loader import load_star
        from .inject import inject_pair

        spec = dict(task["spec"])
        lc = load_star(task["star_id"], task["mission"], cache_dir=task["cache_dir"],
                       offline=bool(spec.get('offline', False)), author=spec.get('author'),
                       max_points=spec.get('max_points'))
        expected_time = spec.get('time_coordinates')
        if expected_time and any(lc.meta.get(key) != value for key, value in expected_time.items()):
            raise ValueError('pair control time coordinates differ from the target')
        anchor = float(np.min(lc.time))
        spec["t01"] += anchor
        spec["t02"] += anchor
        injected = inject_pair(
            lc, spec["period1"], spec["t01"], spec["depth1"], spec["duration1"],
            spec["period2"], spec["t02"], spec["depth2"], spec["duration2"],
        )
        cadence = injected.meta.get("cadence_days") if isinstance(injected.meta, dict) else None
        cfg = PairConfig()
        try:
            if cadence is not None and np.isfinite(float(cadence)) and float(cadence) > 0:
                cfg = PairConfig(exposure_days=float(cadence))
        except (TypeError, ValueError):
            pass
        s1 = Candidate(star_id=injected.star_id, period=spec["period1"],
                       t0=spec["t01"], duration=spec["duration1"],
                       depth=spec["depth1"])
        s2 = Candidate(star_id=injected.star_id, period=spec["period2"],
                       t0=spec["t02"], duration=spec["duration2"],
                       depth=spec["depth2"])
        result = task["pair_fn"](injected, s1, s2, cfg)
        return {
            "kind": spec["kind"],
            "split": spec["split"],
            "dP_true": float(spec["dP_true"]),
            "snr": _signal_snr(injected, spec["period1"], spec["t01"],
                               spec["duration1"], spec["depth1"]),
            "lam": float(result.lam),
            "dP_hat": float(result.dP_hat),
            "signal_lost": bool(result.signal_lost),
            "seed": int(spec["seed"]),
        }
    except Exception as exc:  # noqa: BLE001 - one spec must not stop the controls
        LOG.warning("pair control failed for %s: %s", task.get("star_id"), exc)
        return None


def run_pair_controls(base_star_ids, mission, specs, pair_fn, n_jobs=1,
                      cache_dir="data/cache"):
    """Inject every spec into a quiet base star and record C's pair statistic."""
    import pandas as pd

    bases = [str(star) for star in (base_star_ids or [])]
    specs = list(specs or [])
    if not bases or not specs:
        return pd.DataFrame(columns=CONTROL_COLUMNS)
    rng = np.random.default_rng(int(specs[0].get("seed", 0)))
    tasks = []
    for spec in specs:
        star_id = bases[int(rng.integers(0, len(bases)))]
        tasks.append({"star_id": star_id, "mission": mission, "spec": spec,
                      "pair_fn": pair_fn, "cache_dir": cache_dir})
    if int(n_jobs) == 1 or len(tasks) <= 1:
        rows = [_control_row(task) for task in tasks]
    else:
        from joblib import Parallel, delayed

        rows = Parallel(n_jobs=int(n_jobs))(
            delayed(_control_row)(task) for task in tasks)
    rows = [row for row in rows if row is not None]
    return pd.DataFrame(rows, columns=CONTROL_COLUMNS)
