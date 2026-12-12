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
from contextlib import contextmanager
from pathlib import Path

from ..contracts import Config, to_jsonable

LOG = logging.getLogger(__name__)


@contextmanager
def force_offline(enabled):
    """Make every loader call in the block pass ``offline=True``.

    ``injection_recovery`` owns its own loader call and its frozen signature has no
    ``offline`` argument, so ``--offline`` would otherwise allow a download on a
    cache miss. The patch is restored when the block exits.
    """
    if not enabled:
        yield
        return
    from ..data import loader

    original = loader.load_star

    def offline_load_star(*args, **kwargs):
        kwargs["offline"] = True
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
    cfg = Config(detector=args.detector, n_jobs=int(args.n_jobs))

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
    with force_offline(bool(args.offline)):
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
    null_sde = (null_table["sde_top"].to_numpy()
                if len(null_table) and "sde_top" in null_table else [])

    results_by_star = {}
    for row in truth_rows:
        star_id, star_mission = str(row["star_id"]), str(row["mission"])
        started = time.perf_counter()
        try:
            lc = load_star(star_id, star_mission, cache_dir=cache_dir,
                           offline=bool(args.offline))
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

    import pandas as pd

    injection_rows = [row for row in truth_rows if row.get("label") == "quiet"] or truth_rows
    injection_groups: dict[str, list[str]] = {}
    for row in injection_rows:
        injection_groups.setdefault(str(row["mission"]), []).append(str(row["star_id"]))
    with force_offline(bool(args.offline)):
        recovery = pd.concat([
            injection_recovery(ids, injection_mission, INJECTION_GRID, pipeline_fn,
                               n_per_cell=int(args.n_injection_per_cell), seed=int(args.seed),
                               n_jobs=int(args.n_jobs), cache_dir=cache_dir)
            for injection_mission, ids in injection_groups.items()], ignore_index=True)

    null_table.to_parquet(out / "null_table.parquet", index=False)
    (out / "accuracy.json").write_text(
        json.dumps(to_jsonable(accuracy), indent=2) + "\n")
    recovery.to_parquet(out / "injection_recovery.parquet", index=False)

    recall = accuracy["recall"]
    print(f"null rows: {accuracy['n_null']}; SDE threshold: {accuracy['sde_threshold']}")
    print(f"recall: {recall['k']}/{recall['n']} = {recall['value']} "
          f"CI [{recall['ci'][0]}, {recall['ci'][1]}]")
    print(f"wrote {out / 'null_table.parquet'}, {out / 'accuracy.json'}, "
          f"{out / 'injection_recovery.parquet'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
