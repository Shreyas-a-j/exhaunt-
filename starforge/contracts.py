"""StarForge contracts. OWNER: A. Frozen after the bootstrap push.

Change only through a one-file PR by A, merged within 10 minutes; everyone rebases at once.
Every module in the project implements the signatures recorded in EXPECTED_PARAMS.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

# --------------------------------------------------------------------------- data
@dataclass
class LightCurve:
    star_id: str                  # "KIC 11904151", "EPIC 212700926", "TIC 261136679"
    mission: str                  # "kepler" | "k2" | "tess"
    time: np.ndarray              # days, float64, ascending, finite
    flux: np.ndarray              # median-normalised (median == 1)
    flux_err: np.ndarray          # same normalisation, > 0
    meta: dict = field(default_factory=dict)  # product, author, cadence_days, download_date


@dataclass
class CleanLC:
    star_id: str
    time: np.ndarray
    flux_raw: np.ndarray          # normalised, flares clipped, NOT flattened (input for the GP detector)
    flux_flat: np.ndarray         # flux_raw / trend (input for BLS / TLS 1.32)
    flux_err: np.ndarray
    trend: np.ndarray             # multiplicative baseline
    n_removed: dict = field(default_factory=dict)  # {"quality": int, "nan": int, "positive_outliers": int}
    meta: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- candidates
FLAG_NAMES = ("odd_even", "secondary", "v_shape", "duration", "snr_low",
              "single_event", "few_transits", "harmonic")
TIERS = ("candidate", "warning", "likely_fp")

# Every entry of Candidate.flags has this shape (written by D, read by A and B).
# D writes every flag except "harmonic", which needs the whole candidate list and is added by A in score_and_rank.
#   {"flag": bool, "severity": "hard" | "soft", "value": float | None,
#    "threshold": float | None, "note": str}
# A flag that could not be evaluated has "flag": False and note "not evaluated".


@dataclass
class Candidate:
    star_id: str
    period: float = float("nan")          # days
    period_err: float = float("nan")
    t0: float = float("nan")              # mid-transit, same time system as the light curve
    duration: float = float("nan")        # days
    depth: float = float("nan")           # fractional, 0.001 = 1000 ppm
    snr: float = float("nan")
    sde: float = float("nan")
    n_transits: int = 0
    detector: str = ""                    # "tls_gp" | "tls" | "bls"
    flags: dict = field(default_factory=dict)
    fap: float = float("nan")             # empirical false-alarm probability, set by A
    confidence: float = float("nan")      # 1 - fap, set by A
    fap_lo: float = float("nan")          # lower end of the FAP interval, set by A
    fap_hi: float = float("nan")          # upper end of the FAP interval, set by A
    tier: str = ""                        # one of TIERS, set by A
    rank: int = 0                         # 1 = best, set by A
    notes: str = ""


@dataclass
class SearchResult:
    candidates: list                      # list[Candidate], flags empty
    periods: np.ndarray                   # periodogram of the first pass
    power: np.ndarray                     # SDE spectrum of the first pass
    detector_used: str
    runtime_s: float = 0.0
    meta: dict = field(default_factory=dict)  # detector version, settings, pass statistics


@dataclass
class Config:
    detector: str = "auto"                # "auto" | "tls_gp" | "tls" | "bls"
    window_days: float = 1.0
    clip_sigma: float = 4.0
    period_min: float = 0.5
    period_max: Optional[float] = None    # None -> min(40, span / 3)
    n_max: int = 3
    sde_min: float = 7.0
    far: float = 0.01
    n_jobs: int = 1
    max_points: Optional[int] = None      # loader limit, shared by targets and controls
    protect_margin: float = 0.25          # additional fraction of duration beyond half-duration
    min_primary_transits: int = 3         # fewer observed events are reported separately


@dataclass
class StarResult:
    star_id: str
    clean: CleanLC
    search: SearchResult
    candidates: list                      # primary vetted, scored, ranked list[Candidate]
    runtime_s: float = 0.0
    few_event_candidates: list = field(default_factory=list)  # unranked, <3 observed events


PipelineFn = Callable[[LightCurve], StarResult]


# --------------------------------------------------------------------------- layer 2 (pair audit)
@dataclass
class PairConfig:
    kernel: str = "matern32"              # "matern32" | "sho"
    exposure_days: float = 0.0204         # 29.4 min long cadence
    dP_grid_halfwidth: float = 0.02       # days
    dP_grid_n: int = 41


@dataclass
class FitResult:
    hypothesis: str                       # "common" | "diff"
    params: dict
    depths: np.ndarray                    # shape (2,), constrained >= 0
    depth_cov: np.ndarray                 # shape (2, 2)
    loglike: float
    signal_lost: bool = False             # a depth went to zero


@dataclass
class PairResult:
    lam: float                            # Lambda = 2 * (max loglike over dP - loglike at dP = 0)
    dP_hat: float
    signal_lost: bool
    runtime_s: float = 0.0


@dataclass
class Verdict:
    label: str                            # "differential_supported" | "not_supported" | "fragile" | "abstain"
    lam: float
    p_value: float
    power: float
    notes: dict = field(default_factory=dict)


class NoiseModel:
    """Implemented by C in starforge/pair/noise.py. Duck-typed interface.
    solve() is required and is all the fit needs (s^T C^-1 y = s . solve(y)); whiten() is optional."""
    kernel: str
    hyperparams: dict
    logdet: float

    def whiten(self, v: np.ndarray) -> np.ndarray:  # optional: L^-1 v with C = L L^T
        raise NotImplementedError

    def solve(self, v: np.ndarray) -> np.ndarray:   # C^-1 v
        raise NotImplementedError


# --------------------------------------------------------------------------- helpers
def slugify(star_id: str) -> str:
    """"KIC 11904151" -> "kic_11904151". Used for cache and results file names by everyone."""
    return "".join(ch.lower() if ch.isalnum() else "_" for ch in star_id).strip("_")


def to_jsonable(obj: Any) -> Any:
    """Make dataclasses / numpy values JSON-serialisable (used by A when writing results)."""
    if hasattr(obj, "__dataclass_fields__"):
        return {k: to_jsonable(getattr(obj, k)) for k in obj.__dataclass_fields__}
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, float) and obj != obj:
        return None
    return obj


# --------------------------------------------------------------------------- frozen signatures
# "module:function" -> leading parameter names, in order. A's tests/integration/test_signatures.py checks these.
EXPECTED_PARAMS = {
    "starforge.data.loader:load_star": ["star_id", "mission", "cache_dir", "author", "offline", "max_points"],
    "starforge.data.clean:clean_lightcurve": ["lc", "window_days", "protect", "clip_sigma"],
    "starforge.detect.search:available_detectors": [],
    "starforge.detect.search:search_candidates": ["clean", "detector", "n_max", "period_min", "period_max", "sde_min", "n_jobs"],
    "starforge.vet.flags:vet_candidate": ["clean", "cand"],
    "starforge.rank.score:empirical_fap": ["sde", "null_sde"],
    "starforge.rank.score:fap_interval": ["sde", "null_sde", "alpha"],
    "starforge.rank.score:score_and_rank": ["cands", "null_sde"],
    "starforge.pipeline:process_star": ["lc", "cfg", "null_sde"],
    "starforge.validate.truth:build_truth_set": ["n_planets", "n_eb", "n_quiet", "seed", "cache_dir", "offline"],
    "starforge.validate.inject:inject_transit": ["lc", "period", "t0", "depth", "duration", "exposure_days"],
    "starforge.validate.inject:inject_pair": ["lc", "period1", "t01", "depth1", "duration1", "period2", "t02", "depth2", "duration2", "exposure_days"],
    "starforge.validate.null:invert_flux": ["lc"],
    "starforge.validate.null:build_null_table": ["star_ids", "mission", "pipeline_fn", "mode", "cache_dir", "n_jobs"],
    "starforge.validate.metrics:clopper_pearson": ["k", "n", "alpha"],
    "starforge.validate.metrics:is_recovered": ["cand_period", "true_period", "duration", "t_span"],
    "starforge.validate.metrics:evaluate_accuracy": ["truth", "results_by_star", "null_sde", "far"],
    "starforge.validate.metrics:injection_recovery": ["star_ids", "mission", "grid", "pipeline_fn", "n_per_cell", "seed", "n_jobs", "cache_dir"],
    "starforge.validate.pair_controls:run_pair_controls": ["base_star_ids", "mission", "specs", "pair_fn", "n_jobs", "cache_dir"],
    "starforge.validate.pair_controls:make_pair_specs": ["n_null", "n_alt", "dP_alt", "period1", "duration1", "duration2", "depth1", "depth2", "seed"],
    "starforge.pair.noise:fit_noise": ["clean", "masks", "kernel"],
    "starforge.pair.joint:make_template": ["time", "period", "t0", "duration", "exposure_days"],
    "starforge.pair.joint:fit_joint": ["clean", "noise", "s1", "s2", "hypothesis", "exposure_days"],
    "starforge.pair.joint:profile_dP": ["clean", "noise", "s1", "s2", "dP_grid", "exposure_days"],
    "starforge.pair.joint:pair_lambda": ["lc", "s1", "s2", "cfg"],
    "starforge.pair.power:expected_sigma_dP": ["n_events1", "n_events2", "sigma_t1", "sigma_t2"],
    "starforge.pair.power:required_timing_precision": ["n_events1", "n_events2", "delta_P", "z_target"],
    "starforge.decide.verdict:decide": ["profile", "controls", "target_snr"],
}
