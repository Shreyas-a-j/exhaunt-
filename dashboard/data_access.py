"""Read-only access to StarForge result files. OWNER: B.

Pure numpy/stdlib on purpose: this module is unit-testable without Streamlit and
without pandas. The dashboard folds and bins only for display; it never recomputes
science.
"""
from __future__ import annotations

import json
from contextvars import ContextVar
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
STUB_DIR = ROOT / "fixtures" / "stub_results"
_RUN_SUBDIR = ContextVar("starforge_saved_run", default="")


def results_dir() -> Path:
    """Real results when they exist, otherwise the committed dashboard fixture."""
    root = RESULTS_DIR / _RUN_SUBDIR.get()
    if _RUN_SUBDIR.get():
        return root
    if any((root / name).exists() for name in
           ("candidates.json", "accuracy.json", "pair_summary.json", "detector_comparison.json")):
        return root
    return STUB_DIR



def available_runs():
    """Offer only saved result directories, without starting either detector."""
    runs = {"Primary run": ""}
    manifest = RESULTS_DIR / "run_manifest.json"
    try:
        detector = json.loads(manifest.read_text()).get("detector_requested")
        if detector == "tls_gp":
            runs = {"TLS + GP": ""}
        elif detector == "bls":
            runs = {"Standard BLS · primary": ""}
    except (OSError, ValueError, TypeError):
        pass
    if (RESULTS_DIR / "bls/candidates.json").exists():
        runs["Standard BLS"] = "bls"
    index = _run_index()
    if 'tls_gp' in index:
        runs.pop('Primary run', None)
        runs['TLS + GP'] = index['tls_gp']
    if 'bls' in index:
        runs['Standard BLS'] = index['bls']
    return runs


def _run_index():
    try:
        index = json.loads((RESULTS_DIR/'run_index.json').read_text())
        return {key:value for key,value in index.items() if key in ('tls_gp','bls')
                and isinstance(value,str) and value.startswith('runs/')
                and (RESULTS_DIR/value).resolve().is_relative_to(RESULTS_DIR.resolve())
                and (RESULTS_DIR/value/'run_manifest.json').is_file()}
    except (OSError,ValueError,TypeError,AttributeError):
        return {}


def select_run(subdir):
    if subdir not in ('', 'bls', *_run_index().values()):
        raise ValueError("unknown saved run")
    _RUN_SUBDIR.set(subdir)

def is_stub() -> bool:
    return results_dir() == STUB_DIR


def load_json(name, default=None):
    path = results_dir() / name
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return default


def load_candidates() -> list[dict]:
    return list(load_json("candidates.json", []) or [])


def load_few_event_candidates() -> list[dict]:
    """Stored insufficient-coverage signals, kept outside the primary ranking."""
    return list(load_json("few_event_candidates.json", []) or [])


def load_accuracy() -> dict | None:
    return load_json("accuracy.json")


def load_detector_comparison() -> dict | None:
    try:
        return json.loads((RESULTS_DIR / "detector_comparison.json").read_text())
    except (OSError, ValueError):
        return None


def load_pair_summary() -> dict | None:
    path = (STUB_DIR if is_stub() else RESULTS_DIR) / 'pair_summary.json'
    try:
        return json.loads(path.read_text())
    except (OSError,ValueError):
        return None


def load_table(name):
    """Optional parquet table; None when absent or pandas/pyarrow is unavailable."""
    folder = (STUB_DIR if is_stub() else RESULTS_DIR) if name in ('pair_profile.parquet','pair_controls.parquet') else results_dir()
    path = folder / name
    if not path.exists():
        return None
    try:
        import pandas as pd

        return pd.read_parquet(path)
    except Exception:  # noqa: BLE001 - optional panel, never a crash
        return None


def star_slug(candidate: dict) -> str:
    from starforge.contracts import slugify

    return slugify(str(candidate.get("star_id", "")))


def load_star_curve(candidate: dict):
    """Return the arrays stored for a candidate's star, or None."""
    path = results_dir() / "stars" / f"{star_slug(candidate)}.npz"
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as data:
            curve = {key: np.asarray(data[key], dtype=int if key == "stage" else float)
                     for key in data.files}
        required = ("time", "flux_raw", "flux_flat")
        if any(key not in curve for key in required):
            return None
        if any(curve[key].shape != curve["time"].shape for key in required):
            return None
        return curve
    except (OSError, ValueError, EOFError):
        return None


LEVEL_KEYS = ("time_in", "flux_in", "stage")


def has_level_strip(curve: dict) -> bool:
    """True when the npz carries the input arrays and per-point stage codes."""
    if curve is None or any(key not in curve for key in LEVEL_KEYS):
        return False
    n_in = np.asarray(curve["time_in"]).size
    return (n_in > 0 and np.asarray(curve["flux_in"]).size == n_in
            and np.asarray(curve["stage"]).size == n_in)


def level_counts(curve: dict) -> dict:
    """Removal counts for the level-strip captions. Missing counts fall back to stage."""
    stage = np.asarray(curve["stage"]).astype(int)
    return {
        "n_in": int(stage.size),
        "n_kept": int(np.asarray(curve.get("flux_raw", [])).size),
        "n_quality": int(curve["n_quality"]) if "n_quality" in curve
        else int(np.sum(stage == 1)),
        "n_nan": int(curve["n_nan"]) if "n_nan" in curve else 0,
        "n_clipped": int(curve["n_clipped"]) if "n_clipped" in curve
        else int(np.sum(stage == 2)),
    }


def fold(time, flux, period, t0):
    """Phase-fold onto [-0.5, 0.5) phase units and sort by phase."""
    time = np.asarray(time, dtype=float)
    flux = np.asarray(flux, dtype=float)
    try:
        period = float(period)
        t0 = float(t0)
    except (TypeError, ValueError):
        return np.array([]), np.array([])
    if not np.isfinite(period) or period <= 0 or not np.isfinite(t0):
        return np.array([]), np.array([])
    phase = ((time - float(t0) + 0.5 * period) % period) / period - 0.5
    order = np.argsort(phase)
    return phase[order], flux[order]


def bin_folded(phase, flux, n_bins=70):
    """Equal-width bins over [-0.5, 0.5). Empty bins are NaN."""
    phase = np.asarray(phase, dtype=float)
    flux = np.asarray(flux, dtype=float)
    edges = np.linspace(-0.5, 0.5, int(n_bins) + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])
    mean = np.full(len(centres), np.nan)
    err = np.full(len(centres), np.nan)
    count = np.zeros(len(centres), dtype=int)
    if phase.size == 0:
        return centres, mean, err, count
    index = np.clip(np.digitize(phase, edges) - 1, 0, len(centres) - 1)
    for i in range(len(centres)):
        values = flux[index == i]
        count[i] = values.size
        if values.size:
            mean[i] = float(np.mean(values))
            if values.size > 1:
                err[i] = float(np.std(values, ddof=1) / np.sqrt(values.size))
    return centres, mean, err, count


def confidence_interval(candidate: dict):
    """Dashboard interval from the stored FAP bounds, when present."""
    hi = candidate.get("fap_hi")
    lo = candidate.get("fap_lo")
    if hi is None or lo is None:
        return float("nan"), float("nan")
    return 1.0 - float(hi), 1.0 - float(lo)


def tier_counts(candidates) -> dict:
    counts = {"candidate": 0, "warning": 0, "likely_fp": 0}
    for cand in candidates:
        tier = cand.get("tier", "")
        counts[tier] = counts.get(tier, 0) + 1
    return counts
