"""Planet-free null construction. OWNER: D.

``invert_flux`` flips real dips into bumps; a detector that finds transits in the
inverted curve is measuring noise, not planets. ``build_null_table`` runs the
pipeline on those curves and keeps the highest-SDE candidate (SDE = 0 when the
pipeline returns none).
"""
from __future__ import annotations

import logging

import numpy as np

from ..contracts import LightCurve

LOG = logging.getLogger(__name__)
NULL_COLUMNS = ["star_id", "mode", "sde_top", "period_top", "n_candidates", "detector"]


def invert_flux(lc) -> LightCurve:
    """Flip flux about 1 so real dips become bumps; time and errors are unchanged."""
    return LightCurve(
        star_id=lc.star_id, mission=lc.mission,
        time=np.asarray(lc.time, dtype=float).copy(),
        flux=2.0 - np.asarray(lc.flux, dtype=float),
        flux_err=np.asarray(lc.flux_err, dtype=float).copy(),
        meta={**dict(lc.meta or {}), "null_mode": "inverted"},
    )


def _best_candidate(result):
    candidates = list(getattr(result, "candidates", []) or [])
    if not candidates:
        return None
    finite = [candidate for candidate in candidates if np.isfinite(candidate.sde)]
    return max(finite, key=lambda candidate: float(candidate.sde)) if finite else None


def _null_row(task: dict) -> dict | None:
    try:
        from ..data.loader import load_star

        mode = task["mode"]
        lc = load_star(task["star_id"], task["mission"], cache_dir=task["cache_dir"])
        if mode == "inverted":
            lc = invert_flux(lc)
        elif mode != "plain":
            raise ValueError(f"unknown null mode {mode!r}")
        result = task["pipeline_fn"](lc)
        best = _best_candidate(result)
        passes = getattr(getattr(result, "search", None), "meta", {}).get("passes", [])
        finite_passes = [p for p in passes if np.isfinite(p.get("sde", np.nan))]
        peak = max(finite_passes, key=lambda p: p["sde"]) if finite_passes else None
        detector = str(getattr(getattr(result, "search", None), "detector_used", "")
                       or (best.detector if best is not None else ""))
        return {
            "star_id": task["star_id"],
            "mode": mode,
            "sde_top": float(peak["sde"]) if peak else (float(best.sde) if best is not None else 0.0),
            "period_top": float(peak["period"]) if peak else (float(best.period) if best is not None else float("nan")),
            "n_candidates": len(list(getattr(result, "candidates", []) or [])),
            "detector": detector,
        }
    except Exception as exc:  # noqa: BLE001 - one failed star must not stop the table
        LOG.warning("null run failed for %s (%s): %s",
                    task.get("star_id"), task.get("mode"), exc)
        return None


def build_null_table(star_ids, mission, pipeline_fn, mode="inverted",
                     cache_dir="data/cache", n_jobs=1):
    """Return a DataFrame with one null-search row per usable star."""
    import pandas as pd

    tasks = [{"star_id": str(star_id), "mission": mission, "mode": mode,
              "pipeline_fn": pipeline_fn, "cache_dir": cache_dir}
             for star_id in (star_ids or [])]
    if int(n_jobs) == 1 or len(tasks) <= 1:
        rows = [_null_row(task) for task in tasks]
    else:
        from joblib import Parallel, delayed

        rows = Parallel(n_jobs=int(n_jobs))(
            delayed(_null_row)(task) for task in tasks)
    rows = [row for row in rows if row is not None]
    return pd.DataFrame(rows, columns=NULL_COLUMNS)
