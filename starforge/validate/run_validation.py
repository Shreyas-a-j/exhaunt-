"""Validation CLI. OWNER: D.

    python -m starforge.validate.run_validation --offline --n-jobs 1

Builds the truth set and inverted null table, calibrates the Layer 1 pipeline on
each star, measures accuracy with Clopper-Pearson intervals and runs a small
injection-recovery grid. Writes ``results/null_table.parquet``,
``results/accuracy.json`` and ``results/injection_recovery.parquet``. Accuracy
numbers are written only to ``accuracy.json``.
"""
from __future__ import annotations

import argparse
import json
import logging
import time
import numpy as np
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

from ..contracts import Config, to_jsonable

LOG = logging.getLogger(__name__)


@contextmanager
def force_offline(enabled, max_points=None):
    """Make every loader call in the block pass ``offline=True``.

    ``injection_recovery`` owns its own loader call and its frozen signature has no
    ``offline`` argument, so ``--offline`` would otherwise allow a download on a
    cache miss. The patch is restored when the block exits.
    """
    if not enabled and max_points is None:
        yield
        return
    from ..data import loader

    original = loader.load_star

    def offline_load_star(*args, **kwargs):
        if enabled:
            kwargs["offline"] = True
        if max_points is not None:
            kwargs["max_points"] = max_points
        return original(*args, **kwargs)

    loader.load_star = offline_load_star
    try:
        yield
    finally:
        loader.load_star = original

INJECTION_GRID = {
    "period": [1.0, 5.0, 10.0],
    "depth": [0.001, 0.003, 0.01],
    "duration_factor": [0.5],
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="StarForge validation harness")
    parser.add_argument("--out", default="results")
    parser.add_argument("--n-planets", type=int, default=30)
    parser.add_argument("--n-eb", type=int, default=15)
    parser.add_argument("--n-quiet", type=int, default=30)
    parser.add_argument("--n-null", type=int, default=100)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--detector", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--null-trial-offset", type=int, default=0,
                        help="first seeded null trial ID; exclude development pilot streams")
    parser.add_argument("--null-mode", choices=["inverted", "gp_parametric"], default="inverted")
    parser.add_argument("--max-points", type=int, default=None)
    parser.add_argument("--protect-margin", type=float, default=.25)
    parser.add_argument("--n-injection-per-cell", type=int, default=1)
    return parser.parse_args(argv)


def _null_order(truth_rows):
    """Quiet stars first, then planets, then EBs, each at most once."""
    order = {"quiet": 0, "planet": 1, "eclipsing_binary_fp": 2}
    return [row for row in sorted(
        truth_rows, key=lambda row: order.get(row.get("label"), 9))]


def main(argv=None) -> int:
    args = parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache_dir = "data/cache"
    cfg = Config(detector=args.detector, n_jobs=1)
    cfg.max_points = args.max_points
    cfg.protect_margin = args.protect_margin

    from ..data.loader import load_star
    from ..pipeline import process_star
    from .metrics import evaluate_accuracy, injection_recovery
    from .null import build_null_table
    from .truth import build_truth_set

    truth = build_truth_set(
        n_planets=args.n_planets, n_eb=args.n_eb, n_quiet=args.n_quiet,
        seed=args.seed, cache_dir=cache_dir, offline=args.offline)
    truth_rows = truth.to_dict("records") if hasattr(truth, "to_dict") else list(truth)
    if not truth_rows:
        print("no truth rows: check seed_truth.csv or the archive query")
        return 1
    print(f"truth rows: {len(truth_rows)}")

    null_sde = None
    stub_seen = False

    def pipeline_fn(lc):
        return process_star(lc, cfg, null_sde=null_sde)

    mission = str(truth_rows[0]["mission"])
    null_groups: dict[str, list[str]] = {}
    for row in _null_order(truth_rows)[:max(0, args.n_null)]:
        null_groups.setdefault(str(row["mission"]), []).append(str(row["star_id"]))
    held_out = None
    stress = None
    if args.null_mode == "gp_parametric":
        from .gp_null import build_gp_null_table
        quiet = [row for row in truth_rows if row.get("label") == "quiet"]
        if not quiet or len({row["mission"] for row in quiet}) != 1:
            raise ValueError("GP calibration needs quiet bases in one mission")
        null_table = build_gp_null_table([str(row["star_id"]) for row in quiet],
            str(quiet[0]["mission"]), pipeline_fn, cfg, n_trials=args.n_null,
            seed=args.seed, n_jobs=args.n_jobs, offline=args.offline,
            checkpoint=out / "null_table.parquet", trial_offset=args.null_trial_offset)
        held_out = null_table[null_table["split"] == "test"]
        calibration = null_table[null_table["split"] == "calibration"]
        import pandas as pd
        with force_offline(bool(args.offline), args.max_points):
            inverted = [build_null_table(ids, null_mission, pipeline_fn, mode="inverted",
                                         cache_dir=cache_dir, n_jobs=1)
                        for null_mission, ids in null_groups.items()]
            plain = build_null_table([str(row["star_id"]) for row in quiet],
                                     str(quiet[0]["mission"]), pipeline_fn, mode="plain",
                                     cache_dir=cache_dir, n_jobs=1)
        stress = pd.concat([*inverted, plain], ignore_index=True)
        stress.attrs = dict(config=asdict(cfg), role="Observed quiet and inverted-curve stress checks; excluded from calibration threshold")
        stress.to_parquet(out / "null_stress.parquet", index=False)
    else:
        with force_offline(bool(args.offline), args.max_points):
            if null_groups:
                import pandas as pd

                null_table = pd.concat(
                    [build_null_table(ids, null_mission, pipeline_fn, mode="inverted",
                                      cache_dir=cache_dir, n_jobs=args.n_jobs)
                     for null_mission, ids in null_groups.items()],
                    ignore_index=True)
            else:
                null_table = build_null_table([], mission, pipeline_fn, mode="inverted",
                                              cache_dir=cache_dir, n_jobs=args.n_jobs)
        calibration = null_table
    column = 'statistic_top' if 'statistic_top' in calibration else 'sde_top'
    null_sde = (calibration[column].to_numpy()
                if len(calibration) and column in calibration else [])

    results_by_star = {}
    for row in truth_rows:
        star_id, star_mission = str(row["star_id"]), str(row["mission"])
        started = time.perf_counter()
        try:
            lc = load_star(star_id, star_mission, cache_dir=cache_dir,
                           offline=bool(args.offline), max_points=args.max_points)
            if lc.meta.get("is_stub") and not stub_seen:
                stub_seen = True
                print("WARNING: loader stub detected; this run is a harness smoke test, "
                      "not a measured accuracy result.")
            result = pipeline_fn(lc)
            results_by_star[star_id] = result.candidates
            elapsed = time.perf_counter() - started
            print(f"{star_id}: {elapsed:.2f} s, {len(result.candidates)} candidates")
        except Exception as exc:  # noqa: BLE001 - one star must not stop the run
            LOG.warning("pipeline failed for %s: %s", star_id, exc)
    accuracy = evaluate_accuracy(truth, results_by_star, null_sde, far=cfg.far)
    accuracy["config"] = asdict(cfg)
    accuracy["null_mode"] = args.null_mode
    accuracy["n_null_total"] = len(null_table)
    if held_out is not None:
        from .metrics import _metric
        threshold = accuracy["sde_threshold"]
        accuracy["held_out_false_alarm"] = (_metric(
            int((held_out[column] > threshold).sum()), len(held_out))
            if np.isfinite(threshold) else _metric(0,0))
        accuracy["calibration"]["n_test"] = len(held_out)
        accuracy["calibration"]["threshold_reuse"] = "Calibration rows rank candidates and set the threshold. The disjoint test rows are used only for held-out false-alarm evaluation."
        accuracy["calibration"]["control_interpretation"] = null_table.attrs["experiment"]["interpretation"]
        if stress is not None:
            stress_column = 'statistic_top' if 'statistic_top' in stress else 'sde_top'
            accuracy["null_stress_by_mode"] = {mode: _metric(int((rows[stress_column] > threshold).sum()), len(rows))
                if np.isfinite(threshold) else _metric(0,0)
                for mode, rows in stress.groupby("mode")}
        accuracy["calibration"]["quiet_base_reuse"] = "The observed quiet benchmark stars also provide the generative noise fits. This is development reuse, not validation on independent observed stars."

    import pandas as pd

    injection_rows = [row for row in truth_rows if row.get("label") == "quiet"] or truth_rows
    injection_groups: dict[str, list[str]] = {}
    for row in injection_rows:
        injection_groups.setdefault(str(row["mission"]), []).append(str(row["star_id"]))
    with force_offline(bool(args.offline), args.max_points):
        recovery = pd.concat([
            injection_recovery(ids, injection_mission, INJECTION_GRID, pipeline_fn,
                               n_per_cell=int(args.n_injection_per_cell), seed=int(args.seed),
                               n_jobs=1, cache_dir=cache_dir)
            for injection_mission, ids in injection_groups.items()], ignore_index=True)

    null_table.to_parquet(out / "null_table.parquet", index=False)
    (out / "accuracy.json").write_text(
        json.dumps(to_jsonable(accuracy), indent=2) + "\n")
    recovery.to_parquet(out / "injection_recovery.parquet", index=False)

    recall = accuracy["recall"]
    print(f"null rows: {accuracy['n_null']}; {accuracy['statistic_name']} threshold: {accuracy['statistic_threshold']}")
    print(f"recall: {recall['k']}/{recall['n']} = {recall['value']} "
          f"CI [{recall['ci'][0]}, {recall['ci'][1]}]")
    print(f"wrote {out / 'null_table.parquet'}, {out / 'accuracy.json'}, "
          f"{out / 'injection_recovery.parquet'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
