"""Accuracy metrics and injection recovery. OWNER: D.

Every share is reported with an exact Clopper-Pearson interval. ``ratio`` is
``k / n``; when ``n == 0`` the value and interval are NaN because nothing was
measured. No number here is estimated from a model or hard-coded.
"""
from __future__ import annotations

import logging
import hashlib
import json
import math
from datetime import date
from statistics import NormalDist

import numpy as np

from ..contracts import Candidate, to_jsonable
from ..detect.search import detection_statistic, statistic_name
from .inject import inject_transit

LOG = logging.getLogger(__name__)

SOLAR_CENTRAL_HOURS = 13.0
PERIOD_REFERENCE_DAYS = 365.0
DEFAULT_DURATION_FACTOR = 1.0


def _wilson(k: int, n: int, alpha: float) -> tuple[float, float]:
    z = NormalDist().inv_cdf(1.0 - alpha / 2.0)
    p = k / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / den
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def clopper_pearson(k, n, alpha=0.05) -> tuple[float, float]:
    """Exact binomial interval; (nan, nan) for n = 0."""
    k, n = int(k), int(n)
    if n <= 0:
        return float("nan"), float("nan")
    k = min(max(k, 0), n)
    try:
        from scipy.stats import beta

        lo = float(beta.ppf(alpha / 2.0, k, n - k + 1)) if k > 0 else 0.0
        hi = float(beta.ppf(1.0 - alpha / 2.0, k + 1, n - k)) if k < n else 1.0
        return lo, hi
    except ImportError:  # pragma: no cover - CI installs scipy
        return _wilson(k, n, alpha)


def is_recovered(cand_period, true_period, duration, t_span) -> bool:
    """Match a candidate to a true period (or 0.5x, 2x, 3x) within timing tolerance."""
    values = (cand_period, true_period, duration, t_span)
    if not all(np.isfinite(v) for v in values) or true_period <= 0 or t_span <= 0:
        return False
    for factor in (1.0, 0.5, 2.0, 3.0):
        predicted = factor * float(true_period)
        drift = abs(float(cand_period) - predicted) * (float(t_span) / predicted)
        if drift <= float(duration) / 2.0:
            return True
    return False


def _records(truth) -> list[dict]:
    if hasattr(truth, "to_dict"):
        return list(truth.to_dict("records"))
    return [dict(row) for row in truth]


def _metric(k: int, n: int) -> dict:
    lo, hi = clopper_pearson(k, n)
    return {
        "k": int(k),
        "n": int(n),
        "value": (float(k) / float(n)) if n else float("nan"),
        "ci": [lo, hi],
    }


def _null_threshold(null_sde, far: float) -> tuple[np.ndarray, float]:
    values = np.asarray([] if null_sde is None else list(null_sde), dtype=float).ravel()
    values = values[np.isfinite(values)]
    if values.size == 0:
        return values, float("nan")
    # Threshold is an observed order statistic, with strict exceedance for ties.
    # The +1-smoothed empirical FAP cannot resolve FAR below 1/(N+1).
    allowed = int(np.floor(float(far) * (values.size + 1))) - 1
    if allowed < 0:
        return values, float("nan")
    return values, float(np.sort(values)[::-1][min(allowed, values.size - 1)])


def _candidates(results_by_star, star_id) -> list:
    return list(results_by_star.get(star_id, []) or [])


def _above(candidate, threshold: float) -> bool:
    statistic = detection_statistic(candidate)
    return np.isfinite(threshold) and np.isfinite(statistic) \
        and statistic > float(threshold)


def _confidence(candidate) -> float:
    value = float(candidate.confidence)
    return value if np.isfinite(value) else -np.inf


def _rank(candidate) -> tuple:
    """Confidence first, finite SDE second; stable identifiers resolve exact ties."""
    sde = float(candidate.sde)
    period, t0 = float(candidate.period), float(candidate.t0)
    return (_confidence(candidate), sde if np.isfinite(sde) else -np.inf,
            str(candidate.star_id), period if np.isfinite(period) else -np.inf,
            t0 if np.isfinite(t0) else -np.inf, str(candidate.tier))


def _span(candidate) -> float:
    actual = float(getattr(candidate, "time_span_days", float("nan")))
    if np.isfinite(actual) and actual > 0:
        return actual
    period = float(candidate.period)
    n_transits = int(candidate.n_transits)
    if np.isfinite(period) and period > 0.0 and n_transits > 0:
        return period * n_transits
    return float("nan")


def _matches_planet(row: dict, candidate) -> bool:
    true_period = float(row.get("period", float("nan")))
    duration = float(row.get("duration", float("nan")))
    return is_recovered(candidate.period, true_period, duration, _span(candidate))


def _detector(results_by_star) -> str:
    counts: dict[str, int] = {}
    for candidates in results_by_star.values():
        for candidate in candidates or []:
            name = str(getattr(candidate, "detector", "") or "")
            if name:
                counts[name] = counts.get(name, 0) + 1
    if not counts:
        return "unknown"
    return max(counts, key=counts.get)


def evaluate_accuracy(truth, results_by_star, null_sde, far=0.01) -> dict:
    """Measure recall, precision, period accuracy, EB rejection and quiet alarms.

    ``results_by_star`` maps a truth ``star_id`` to a list of candidates. Recovery
    compares each candidate period with the true period, allowing the 0.5x, 2x and
    3x aliases; the timing tolerance follows :func:`is_recovered` and uses the
    candidate's own ``n_transits * period`` as the observed span.
    """
    rows = _records(truth)
    nulls, threshold = _null_threshold(null_sde, far)
    labels = [row.get("label") for row in rows]
    row_by_star = {row.get("star_id"): row for row in rows}

    recovered_best = []
    exact_recovered = harmonic_only = 0
    for row in rows:
        if row.get("label") != "planet":
            continue
        candidates = _candidates(results_by_star, row.get("star_id"))
        recovered = [candidate for candidate in candidates
                     if _above(candidate, threshold) and _matches_planet(row, candidate)]
        if recovered:
            recovered_best.append(max(recovered, key=_rank))
            exact = any(abs(float(c.period) - float(row["period"]))
                        * max(_span(c) / float(row["period"]), 1.) <= .5 * float(row["duration"])
                        for c in recovered)
            exact_recovered += int(exact)
            harmonic_only += int(not exact)

    n_planets = labels.count("planet")
    recall = _metric(len(recovered_best), n_planets)
    period_search_recovery = _metric(sum(any(_matches_planet(row, c)
        for c in _candidates(results_by_star, row.get('star_id')))
        for row in rows if row.get('label') == 'planet'), n_planets)

    period_hits = 0
    for candidate in recovered_best:
        row = row_by_star.get(candidate.star_id)
        true_period = float(row.get("period", float("nan"))) if row else float("nan")
        if np.isfinite(true_period) and true_period > 0.0:
            if abs(float(candidate.period) - true_period) / true_period <= 0.01:
                period_hits += 1
    period_accuracy = _metric(period_hits, len(recovered_best))

    ranked = []
    for row in rows:
        for candidate in _candidates(results_by_star, row.get("star_id")):
            ranked.append((row, candidate))
    ranked.sort(key=lambda item: _rank(item[1]), reverse=True)
    precision_at = {}
    for n_top in (10, 20):
        top = ranked[:n_top]
        hits = sum(1 for row, candidate in top
                   if row.get("label") == "planet" and _matches_planet(row, candidate))
        precision_at[str(n_top)] = _metric(hits, len(top))

    eb_rejected = 0
    for row in rows:
        if row.get("label") != "eclipsing_binary_fp":
            continue
        candidates = _candidates(results_by_star, row.get("star_id"))
        above = [candidate for candidate in candidates if _above(candidate, threshold)]
        if not above:
            eb_rejected += 1
        else:
            top = max(above, key=_rank)
            if str(top.tier) == "likely_fp":
                eb_rejected += 1

    quiet_false_alarm = 0
    for row in rows:
        if row.get("label") != "quiet":
            continue
        candidates = _candidates(results_by_star, row.get("star_id"))
        if any(_above(candidate, threshold) for candidate in candidates):
            quiet_false_alarm += 1

    if not np.isfinite(threshold):
        recall = period_accuracy = _metric(0, 0)
    return {
        "n_planets": n_planets,
        "n_eb": labels.count("eclipsing_binary_fp"),
        "n_quiet": labels.count("quiet"),
        "n_null": int(nulls.size),
        "far": float(far),
        "sde_threshold": threshold,
        "statistic_threshold": threshold,
        "threshold_field_note": "sde_threshold is retained as a legacy alias; statistic_name identifies its units.",
        "statistic_name": statistic_name(_detector(results_by_star)),
        "period_search_recovery": period_search_recovery,
        "period_search_recovery_note": "Period matches before the false-alarm gate; these are search recoveries, not accepted detections.",
        "detector": _detector(results_by_star),
        "generated": date.today().isoformat(),
        "recall": recall,
        "precision_at": precision_at,
        "period_accuracy": period_accuracy,
        "exact_recovery": _metric(exact_recovered, n_planets) if np.isfinite(threshold) else _metric(0,0),
        "harmonic_recovery": _metric(harmonic_only, n_planets) if np.isfinite(threshold) else _metric(0,0),
        "recovery_categories": "Exact-period recovery and harmonic-only recovery are disjoint; harmonic-only means no exact-period recovery passed the accumulated-drift rule.",
        "calibration": dict(n_calibration=int(nulls.size),
                            minimum_resolvable_fap=1. / (nulls.size + 1) if nulls.size else None,
                            operating_point_resolved=bool(np.isfinite(threshold)),
                            threshold_rule="strict detector-statistic exceedance of the +1-FAP order-statistic threshold; ties are conservative",
                            threshold_reuse="Calibration nulls also rank candidates; this is development calibration, not independent validation. Held-out null evaluation is recorded by the CLI when available."),
        "eb_rejected": _metric(eb_rejected, labels.count("eclipsing_binary_fp")) if np.isfinite(threshold) else _metric(0,0),
        "quiet_false_alarm": _metric(quiet_false_alarm, labels.count("quiet")) if np.isfinite(threshold) else _metric(0,0),
    }


def _solar_duration(period: float, factor: float) -> float:
    return (2.0 * (SOLAR_CENTRAL_HOURS / 24.0)
            * (float(period) / PERIOD_REFERENCE_DAYS) ** (1.0 / 3.0) * float(factor))


def _injection_outcomes(candidates, period, epoch, duration, span):
    """Evaluate every returned signal; calibrated recovery uses a fixed 1% FAP."""
    matches = [c for c in candidates if is_recovered(c.period, period, duration, span)]
    accepted = [c for c in matches if np.isfinite(c.fap) and c.fap <= .01]
    exact = [c for c in accepted if abs(c.period-period) * max(span/period,1.) <= .5*duration]
    aligned = []
    for c in accepted:
        if not np.isfinite(c.t0):
            continue
        clock = min(c.period,period)
        offset = abs((c.t0-epoch+.5*clock)%clock-.5*clock)
        # Timing drift is tested separately by is_recovered; this also requires
        # one shared event phase within half the injected duration.
        if offset <= .5*duration:
            aligned.append(c)
    best = min(accepted or matches,key=lambda c:abs(c.period-period)) if matches else None
    return dict(recovered=bool(matches), recovered_at_1pct_fap=bool(accepted),
                exact_recovered_at_1pct_fap=bool(exact),
                aligned_recovered_at_1pct_fap=bool(aligned),
                matched_period=float(best.period) if best else np.nan,
                matched_fap=float(best.fap) if best else np.nan,
                matched_depth=float(best.depth) if best else np.nan)


def _array_fingerprint(lc):
    return hashlib.sha256(b''.join(np.asarray(a,float).tobytes()
        for a in (lc.time,lc.flux,lc.flux_err))).hexdigest()


def _one_injection(task: dict) -> dict | None:
    try:
        from ..data.loader import load_star

        cache_dir = task["cache_dir"]
        lc = load_star(task["star_id"], task["mission"], cache_dir=cache_dir)
        span = float(lc.time.max() - lc.time.min())
        t0 = float(lc.time.min() + task["rng_epoch"] * task["period"])
        injected = inject_transit(lc, task["period"], t0, task["depth"],
                                  task["duration"], task["exposure_days"])
        injected_hash = _array_fingerprint(injected)
        result = task["pipeline_fn"](injected)
        candidates = list(getattr(result, "candidates", []) or [])
        best = max(candidates, key=lambda c: detection_statistic(c)
                   if np.isfinite(detection_statistic(c)) else -np.inf) if candidates else None
        return {
            "star_id": task["star_id"],
            "period": float(task["period"]),
            "depth": float(task["depth"]),
            "duration": float(task["duration"]),
            "snr": float(best.snr) if best is not None else float("nan"),
            **_injection_outcomes(candidates,task["period"],t0,task["duration"],span),
            "trial_id": int(task["trial_id"]), "epoch": t0,
            "source_data_sha256": _array_fingerprint(lc),
            "injected_data_sha256": injected_hash,
            "input_points": len(lc.time), "span_days": span,
            "candidates_json": json.dumps(to_jsonable(candidates), sort_keys=True),
            "sde": float(best.sde) if best is not None else float("nan"),
            "cand_period": float(best.period) if best is not None else float("nan"),
            "cand_depth": float(best.depth) if best is not None else float("nan"),
            "injection_model": injected.meta.get("injection_model", "unknown"),
            "seed": int(task["seed"]),
        }
    except Exception as exc:  # noqa: BLE001 - one failed injection must not stop the run
        LOG.warning("injection failed for %s: %s", task.get("star_id"), exc)
        return None


def injection_recovery(star_ids, mission, grid, pipeline_fn, n_per_cell=3, seed=0,
                       n_jobs=1, cache_dir="data/cache"):
    """Inject seeded transits on a period/depth grid and record what the pipeline found.

    ``period`` and ``depth`` in the returned rows are the *injected* values, so the
    dashboard's recovery map is honest; ``cand_period``/``cand_depth`` keep the best
    candidate. ``duration_factor`` defaults to 1.0 times the 2 x 13 h solar-density
    central-transit duration. One failed star is logged and skipped.
    """
    import pandas as pd

    star_ids = [str(star) for star in (star_ids or [])]
    if not star_ids:
        return pd.DataFrame(columns=["star_id", "period", "depth", "duration", "snr",
                                     "recovered", "sde", "cand_period", "cand_depth",
                                     "seed"])
    periods = [float(value) for value in grid.get("period", [])]
    depths = [float(value) for value in grid.get("depth", [])]
    factors = [float(value) for value in
               grid.get("duration_factor", [DEFAULT_DURATION_FACTOR])]
    rng = np.random.default_rng(int(seed))

    tasks = []
    index = 0
    for period in periods:
        if not np.isfinite(period) or period <= 0.0:
            continue
        for depth in depths:
            if not np.isfinite(depth) or depth <= 0.0:
                continue
            for factor in factors:
                duration = _solar_duration(period, factor)
                if not np.isfinite(duration) or duration <= 0.0:
                    continue
                for _ in range(int(n_per_cell)):
                    tasks.append({
                        "trial_id": index,
                        "star_id": star_ids[index % len(star_ids)],
                        "mission": mission,
                        "period": period,
                        "depth": depth,
                        "duration": duration,
                        "exposure_days": None,
                        "rng_epoch": float(rng.random()),
                        "pipeline_fn": pipeline_fn,
                        "cache_dir": cache_dir,
                        "seed": int(seed),
                    })
                    index += 1

    if int(n_jobs) == 1 or len(tasks) <= 1:
        rows = [_one_injection(task) for task in tasks]
    else:
        from joblib import Parallel, delayed

        rows = Parallel(n_jobs=int(n_jobs))(
            delayed(_one_injection)(task) for task in tasks)
    rows = [row for row in rows if row is not None]
    columns = ["star_id", "period", "depth", "duration", "snr", "recovered", "sde",
               "cand_period", "cand_depth", "seed", "trial_id", "epoch", "injection_model",
               "source_data_sha256", "injected_data_sha256", "input_points",
               "recovered_at_1pct_fap", "exact_recovered_at_1pct_fap",
               "aligned_recovered_at_1pct_fap", "matched_period", "matched_fap", "matched_depth", "span_days", "candidates_json"]
    return pd.DataFrame(rows, columns=columns)
