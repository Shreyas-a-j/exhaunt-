#!/usr/bin/env python3
"""Layer 1 CLI. OWNER: A.

    python run_pipeline.py --stars configs/smoke.txt --mission kepler --offline

Writes:
    results/candidates.json          list of ranked Candidate dicts
    results/stars/<slug>.npz         time, flux_raw, flux_flat, trend, flux_err, periods, power,
                                     time_in, flux_in, stage, n_quality, n_nan, n_clipped
    results/run_manifest.json        what actually ran, timings and failures

`time_in`/`flux_in` are the input as the cleaner received it; `stage` marks the fate
of every input point (0 used, 1 quality/NaN dropped, 2 clipped positive outlier) so
the dashboard can show what each cleaning level changed. See docs/DASHBOARD.md.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
import hashlib
import importlib.metadata
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from starforge.contracts import Config, slugify, to_jsonable
from starforge.pipeline import process_star
from starforge.rank.score import TIER_ORDER

ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT / "results"

# Per-input-point fate, stored as `stage` in the dashboard npz.
STAGE_USED = 0
STAGE_QUALITY = 1
STAGE_OUTLIER = 2


def read_star_list(path) -> list[str]:
    lines = Path(path).read_text().splitlines()
    return [line.strip() for line in lines if line.strip() and not line.lstrip().startswith("#")]


def load_null_sde(path, detector=None, config=None, mission=None):
    if not path:
        return []
    path = Path(path)
    if not path.exists():
        print(f"[warn] null table not found: {path} (FAP will be NaN)")
        return []
    try:
        import pandas as pd

        frame = pd.read_parquet(path)
        if "split" in frame:
            frame = frame[frame["split"] == "calibration"]
        if mission is not None and frame.attrs.get("experiment", {}).get("mission") != mission:
            print("[warn] null mission does not match this run; FAP remains uncalibrated")
            return []
        if config is not None and detector in ("tls_gp", "bls"):
            experiment = frame.attrs.get("experiment", {})
            expected = experiment.get("config")
            current = asdict(config)
            current["detector"] = detector
            if expected is None or any(current.get(key) != value for key, value in expected.items() if key != "n_jobs"):
                print("[warn] null settings do not match this run; FAP remains uncalibrated")
                return []
            package = "transitleastsquares" if detector == "tls_gp" else "astropy"
            actual_source = json.loads(importlib.metadata.distribution(package).read_text("direct_url.json") or "{}")
            if experiment.get("detector_source") != actual_source:
                print("[warn] null code revision differs from the installed detector; FAP remains uncalibrated")
                return []
            version = importlib.metadata.version(package)
            if detector == "bls":
                from starforge.detect.search import BLS_IMPLEMENTATION, statistic_name
                if (experiment.get("detector_implementation") != BLS_IMPLEMENTATION
                        or experiment.get("calibration_statistic") != statistic_name(detector)
                        or "statistic_top" not in frame):
                    print("[warn] BLS null grid/objective/statistic differs; FAP remains uncalibrated")
                    return []
            if experiment.get("detector_version") != version:
                print("[warn] null version differs from the installed detector; FAP remains uncalibrated")
                return []
        if detector is not None:
            if "detector" not in frame:
                print("[warn] null table has no detector provenance; FAP remains uncalibrated")
                return []
            frame = frame[frame["detector"] == detector]
        column = "statistic_top" if "statistic_top" in frame else "sde_top"
        return [float(x) for x in frame[column].dropna().tolist() if np.isfinite(float(x))]
    except Exception as exc:  # noqa: BLE001 - a bad null table must not kill the run
        print(f"[warn] could not read null table {path}: {exc}")
        return []


def _global_rank(candidates):
    def key(c):
        fap = c.fap if np.isfinite(c.fap) else float("inf")
        sde = -c.sde if np.isfinite(c.sde) else float("inf")
        return (TIER_ORDER.get(c.tier, 99), fap, sde)

    ordered = sorted(candidates, key=key)
    for i, cand in enumerate(ordered, start=1):
        cand.rank = i
    return ordered


def _input_arrays(lc):
    """Input as the cleaner saw it. load_star may stash the pre-cut arrays in meta."""
    time_in = np.asarray(lc.meta.get("input_time", lc.time), dtype=float)
    flux_in = np.asarray(lc.meta.get("input_flux", lc.flux), dtype=float)
    if time_in.size != flux_in.size:
        time_in, flux_in = np.asarray(lc.time, float), np.asarray(lc.flux, float)
    return time_in, flux_in


def _stage_codes(lc, clean) -> np.ndarray:
    """Per input-point fate: 0 used, 1 quality/NaN dropped, 2 clipped outlier.

    Both masks are optional: load_star may put keep_quality_nan (over the input) and
    clean_lightcurve may put keep_positive_outliers (over lc.time) in their meta. When
    a mask is absent that stage simply contributes no marked points.
    """
    time_in, _ = _input_arrays(lc)
    n_in = time_in.size
    keep_quality = np.asarray(
        lc.meta.get("keep_quality_nan", np.ones(n_in, dtype=bool)), dtype=bool
    )
    if keep_quality.size != n_in:
        keep_quality = np.ones(n_in, dtype=bool)

    stage = np.full(n_in, STAGE_USED, dtype=np.int8)
    stage[~keep_quality] = STAGE_QUALITY

    keep_outlier = clean.meta.get("keep_positive_outliers")
    if keep_outlier is not None:
        keep_outlier = np.asarray(keep_outlier, dtype=bool)
        kept_index = np.flatnonzero(keep_quality)
        if keep_outlier.size == kept_index.size:
            stage[kept_index[~keep_outlier]] = STAGE_OUTLIER
    return stage


def _write_star(path: Path, result, lc) -> None:
    clean = result.clean
    time_in, flux_in = _input_arrays(lc)
    removed = clean.n_removed or {}
    np.savez_compressed(
        path,
        time=np.asarray(clean.time, dtype=float),
        flux_raw=np.asarray(clean.flux_raw, dtype=float),
        flux_flat=np.asarray(clean.flux_flat, dtype=float),
        trend=np.asarray(clean.trend, dtype=float),
        flux_err=np.asarray(clean.flux_err, dtype=float),
        periods=np.asarray(result.search.periods, dtype=float),
        power=np.asarray(result.search.power, dtype=float),
        time_in=time_in,
        flux_in=flux_in,
        stage=_stage_codes(lc, clean),
        n_quality=int(removed.get("quality", 0) or 0),
        n_nan=int(removed.get("nan", 0) or 0),
        n_clipped=int(removed.get("positive_outliers", 0) or 0),
        time_reference_jd=float(lc.meta.get("time_reference_jd", np.nan)),
    )


def run(stars, mission="kepler", out=DEFAULT_OUT, detector="auto", n_jobs=1,
        author=None, offline=False, null_path=None, verbose=True, max_points=None,
        window_days=1., clip_sigma=4., period_min=.5, period_max=None, sde_min=7., far=.01,
        protect_margin=.25):
    out = Path(out)
    (out / "stars").mkdir(parents=True, exist_ok=True)
    null_sde = load_null_sde(null_path)
    cfg = Config(detector=detector, n_jobs=n_jobs, max_points=max_points,
                 window_days=window_days, clip_sigma=clip_sigma, period_min=period_min,
                 period_max=period_max, sde_min=sde_min, far=far, protect_margin=protect_margin)

    all_candidates = []
    few_event_candidates = []
    manifest = {
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mission": mission,
        "detector_requested": detector,
        "offline": bool(offline),
        "config": asdict(cfg),
        "calibration_note": "Only detector/version/configuration-matched calibration rows set FAP. Held-out test rows are excluded. Pooled quiet-star parametric controls condition on the recorded source population; they are not independent observed stars or a survey-wide false-discovery guarantee.",
        "null_source_rows": len(null_sde),
        "null_rows": 0,
        "n_stars_requested": len(stars),
        "stars": [],
        "failures": [],
    }
    if null_path and Path(null_path).exists():
        import pandas as pd
        calibration_frame = pd.read_parquet(null_path)
        manifest["null_experiment"] = calibration_frame.attrs.get("experiment", {})
        manifest["null_file_sha256"] = hashlib.sha256(Path(null_path).read_bytes()).hexdigest()
        manifest["null_file_rows"] = len(calibration_frame)
    started = time.perf_counter()

    for star_id in stars:
        star_started = time.perf_counter()
        try:
            from starforge.data.loader import load_star

            lc = load_star(star_id, mission, author=author, offline=offline, max_points=max_points)
            result = process_star(lc, cfg, null_sde=None)
            from starforge.rank.score import score_and_rank
            matching_null = load_null_sde(null_path, result.search.detector_used, cfg, mission)
            short = list(getattr(result, "few_event_candidates", []) or [])
            result.candidates = score_and_rank(result.candidates + short, matching_null)
            few_event_candidates.extend(short)
            manifest["null_rows"] = max(manifest["null_rows"], len(matching_null))
            npz_path = out / "stars" / f"{slugify(star_id)}.npz"
            _write_star(npz_path, result, lc)
            all_candidates.extend(result.candidates)
            elapsed = time.perf_counter() - star_started
            manifest["stars"].append({
                "star_id": star_id,
                "candidates": len(result.candidates),
                "few_event_candidates": len(short),
                "search": getattr(result.search, "meta", {}),
                "cleaning": result.clean.meta.get("cleaning", {}),
                "time": {key: lc.meta.get(key) for key in ("time_format", "time_scale", "time_reference_jd", "time_unit", "time_metadata_source")},
                "input_points": int(lc.time.size),
                "span_days": float(np.ptp(lc.time)),
                "data_sha256": hashlib.sha256(b''.join(np.asarray(a, float).tobytes() for a in (lc.time, lc.flux, lc.flux_err))).hexdigest(),
                "detector_used": result.search.detector_used,
                "null_rows": len(matching_null),
                "source": {key: lc.meta.get(key) for key in
                           ("author", "product", "download_date", "flux_err_source")},
                "seconds": round(elapsed, 3),
                "npz": str(npz_path.relative_to(out)),
            })
            if verbose:
                print(f"[ok] {star_id}: {len(result.candidates)} candidate(s) "
                      f"in {elapsed:.1f}s -> {npz_path.name}")
        except Exception as exc:  # noqa: BLE001 - one bad star is never fatal
            manifest["failures"].append({"star_id": star_id, "error": repr(exc)})
            if verbose:
                print(f"[skip] {star_id}: {exc}")

    ranked = _global_rank(all_candidates)
    candidates_path = out / "candidates.json"
    candidates_path.write_text(json.dumps(to_jsonable(ranked), indent=2))
    (out / "few_event_candidates.json").write_text(json.dumps(to_jsonable(few_event_candidates), indent=2))
    manifest["n_candidates"] = len(ranked)
    manifest["n_few_event_candidates"] = len(few_event_candidates)
    manifest["seconds_total"] = round(time.perf_counter() - started, 3)
    (out / "run_manifest.json").write_text(json.dumps(to_jsonable(manifest), indent=2))

    if verbose:
        print(f"wrote {candidates_path} ({len(ranked)} candidates) "
              f"and {len(manifest['stars'])} star file(s)")
    return {"candidates": ranked, "few_event_candidates": few_event_candidates, "manifest": manifest}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="StarForge Layer 1 pipeline")
    parser.add_argument("--stars", required=True, help="text file, one star id per line")
    parser.add_argument("--mission", default="kepler", choices=["kepler", "k2", "tess"])
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--detector", default="auto",
                        choices=["auto", "tls_gp", "tls", "bls"])
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--max-points", type=int, default=None)
    parser.add_argument("--window-days", type=float, default=1.)
    parser.add_argument("--clip-sigma", type=float, default=4.)
    parser.add_argument("--protect-margin", type=float, default=.25)
    parser.add_argument("--period-min", type=float, default=.5)
    parser.add_argument("--period-max", type=float, default=None)
    parser.add_argument("--sde-min", type=float, default=7.,
                        help="extraction cut: residual-scaled depth SNR for BLS, SDE for TLS; empirical FAP remains separate")
    parser.add_argument("--far", type=float, default=.01)
    parser.add_argument("--author", default=None, help="K2 author, e.g. EVEREST")
    parser.add_argument("--null", default=None,
                        help="null_table.parquet from the validation harness")
    parser.add_argument("--offline", action="store_true",
                        help="read only cached light curves")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        stars = read_star_list(args.stars)
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if not stars:
        print(f"error: no star ids in {args.stars}", file=sys.stderr)
        return 2
    result = run(stars, mission=args.mission, out=args.out, detector=args.detector,
        n_jobs=args.n_jobs, author=args.author, offline=args.offline,
        null_path=args.null, max_points=args.max_points, window_days=args.window_days,
        clip_sigma=args.clip_sigma, protect_margin=args.protect_margin,
        period_min=args.period_min, period_max=args.period_max, sde_min=args.sde_min, far=args.far)
    return 0 if result["manifest"]["stars"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
