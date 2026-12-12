"""Layer 1 pipeline. OWNER: A.

clean -> search -> (protect and search again when the detector is not GP-based)
-> vet every candidate -> score and rank against an empirical null.
"""
from __future__ import annotations

import time
from dataclasses import replace
import numpy as np

from .contracts import Config, LightCurve, StarResult
from .data.clean import clean_lightcurve
from .detect.search import search_candidates
from .rank.score import score_and_rank
from .vet.flags import vet_candidate


def process_star(lc: LightCurve, cfg: Config, null_sde=None) -> StarResult:
    started = time.perf_counter()
    if cfg.min_primary_transits != 3:
        raise ValueError("the frozen primary-list rule requires 3 observed transits")
    lc = replace(lc, meta={**lc.meta, "protect_margin": cfg.protect_margin})

    clean = clean_lightcurve(lc, window_days=cfg.window_days, protect=None,
                             clip_sigma=cfg.clip_sigma)
    search = search_candidates(
        clean, detector=cfg.detector, n_max=cfg.n_max, period_min=cfg.period_min,
        period_max=cfg.period_max, sde_min=cfg.sde_min, n_jobs=cfg.n_jobs,
    )

    # Second pass: with a flattened-input detector, protect the first-pass windows
    # from the trend fit so cleaning cannot erase the very dips we found.
    if search.detector_used != "tls_gp" and search.candidates:
        clean2 = clean_lightcurve(
            lc, window_days=cfg.window_days, protect=search.candidates,
            clip_sigma=cfg.clip_sigma,
        )
        search2 = search_candidates(
            clean2, detector=cfg.detector, n_max=cfg.n_max, period_min=cfg.period_min,
            period_max=cfg.period_max, sde_min=cfg.sde_min, n_jobs=cfg.n_jobs,
        )
        if search2.candidates:
            clean, search = clean2, search2

    vetted = [vet_candidate(clean, c) for c in search.candidates]
    for candidate in vetted:
        candidate.time_span_days = float(np.ptp(clean.time))
    ranked = score_and_rank(vetted, null_sde)
    few = [candidate for candidate in vetted if candidate.n_transits < 3]
    return StarResult(
        star_id=lc.star_id, clean=clean, search=search, candidates=ranked,
        runtime_s=time.perf_counter() - started, few_event_candidates=few,
    )
