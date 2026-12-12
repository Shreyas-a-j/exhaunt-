"""Reproducible paired TLS+GP / standard BLS comparison. OWNER: A.

Extract blinded detections before calibration; report every prespecified trial.
python -m starforge.rank.benchmark --phase extract --detector tls_gp
python -m starforge.rank.benchmark --phase report
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import asdict, fields
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from ..contracts import Candidate, Config, to_jsonable
from ..data.loader import load_star
from ..detect.search import detection_statistic
from ..pipeline import process_star
from ..validate.metrics import (_injection_outcomes, _metric, evaluate_accuracy,
                                injection_recovery)
from ..validate.run_validation import force_offline
from ..validate.truth import build_truth_set
from .score import empirical_fap

METHODS = ("tls_gp", "bls")
PAIR_KEYS = ("trial_id", "star_id", "period", "depth", "duration", "epoch", "seed",
             "source_data_sha256", "injected_data_sha256", "input_points", "injection_model")


def configuration(protocol, detector):
    keys = ("max_points", "period_min", "period_max", "window_days", "clip_sigma",
            "protect_margin", "n_max", "far")
    return Config(detector=detector, n_jobs=1, **{k: protocol[k] for k in keys})


def fingerprint(protocol):
    root = Path(__file__).resolve().parents[1]
    names = ("pipeline.py", "detect/search.py", "data/clean.py", "data/loader.py",
             "validate/metrics.py", "validate/inject.py")
    payload = json.dumps(protocol, sort_keys=True).encode()
    for name in names:
        payload += (root / name).read_bytes()
    return hashlib.sha256(payload).hexdigest()


def truth_set(protocol):
    return build_truth_set(**protocol["truth_sample"], cache_dir="data/cache", offline=True)


def decode_candidates(value, span, nulls=None):
    allowed = {f.name for f in fields(Candidate)}
    candidates = []
    for row in json.loads(value):
        candidate = Candidate(**{k: v for k, v in row.items() if k in allowed})
        candidate.time_span_days = span
        if nulls is not None:
            candidate.fap = empirical_fap(detection_statistic(candidate), nulls)
            candidate.confidence = 1 - candidate.fap
        candidates.append(candidate)
    return candidates


def paired_evidence(gp, bls, column="aligned_recovered_at_1pct_fap"):
    """Reject mismatched/omitted cases before computing the paired exact test."""
    gp, bls = [frame.sort_values("trial_id").reset_index(drop=True) for frame in (gp, bls)]
    if gp.trial_id.duplicated().any() or bls.trial_id.duplicated().any():
        raise ValueError("duplicate paired trial IDs")
    if not gp[list(PAIR_KEYS)].equals(bls[list(PAIR_KEYS)]):
        raise ValueError("comparison inputs differ; pairing is invalid")
    a, b = gp[column].to_numpy(bool), bls[column].to_numpy(bool)
    only_a, only_b = int((a & ~b).sum()), int((b & ~a).sum())
    discordant = only_a + only_b
    p = float(binomtest(only_a, discordant, .5).pvalue) if discordant else 1.
    return dict(n=len(gp), both=int((a & b).sum()), tls_gp_only=only_a,
                bls_only=only_b, neither=int((~a & ~b).sum()),
                exact_mcnemar_p=p, metric=column,
                interpretation="Two-sided exact paired test on this fixed injection grid; repeated stars are not independent observed targets.")


def extract(protocol, out, detector):
    cfg = configuration(protocol, detector)
    truth = truth_set(protocol)
    quiet = truth[truth.label == "quiet"].star_id.tolist()
    folder = out / "comparison_runs" / detector
    folder.mkdir(parents=True, exist_ok=True)
    expected = int(np.prod([len(v) for v in protocol["injection_grid"].values()])) * protocol["injections_per_cell"]
    path = folder / "raw_injections.parquet"
    marker = fingerprint(protocol)
    if path.exists():
        table = pd.read_parquet(path)
        if table.attrs.get("fingerprint") != marker or len(table) != expected:
            raise ValueError("existing injection output differs; archive it before a new experiment")
    else:
        with force_offline(True, cfg.max_points):
            table = injection_recovery(quiet, protocol["mission"], protocol["injection_grid"],
                partial(process_star, cfg=cfg, null_sde=None),
                n_per_cell=protocol["injections_per_cell"], seed=protocol["injection_seed"],
                n_jobs=1, cache_dir="data/cache")
        if len(table) != expected:
            raise ValueError(f"incomplete experiment: {len(table)}/{expected} injections")
        table.attrs = dict(fingerprint=marker, config=asdict(cfg), phase="blinded extraction")
        table.to_parquet(path, index=False)
    from run_pipeline import run
    run(truth.star_id.tolist(), mission=protocol["mission"], out=folder,
        detector=detector, offline=True, **{k: getattr(cfg, k) for k in
            ("max_points", "period_min", "period_max", "window_days", "clip_sigma", "protect_margin", "sde_min", "far")})
    manifest = json.loads((folder / "run_manifest.json").read_text())
    if manifest["failures"] or len(manifest["stars"]) != len(truth):
        raise ValueError("observed comparison run is incomplete")
    print(f"{detector}: saved all {len(table)} blinded injection cases and {len(truth)} observed stars", flush=True)


def calibrated_injections(raw, nulls):
    table = raw.copy()
    for i, row in table.iterrows():
        candidates = decode_candidates(row.candidates_json, row.span_days, nulls)
        for key, value in _injection_outcomes(candidates, row.period, row.epoch, row.duration, row.span_days).items():
            table.at[i, key] = value
    return table


def null_streams(protocol, out):
    from run_pipeline import load_null_sde
    tables, arrays = {}, {}
    for method in METHODS:
        path = out / ("null_table.parquet" if method == "tls_gp" else "bls/null_table.parquet")
        frame = pd.read_parquet(path)
        expected = protocol["null_trials_per_detector"]
        if len(frame) != expected or frame.trial_id.duplicated().any():
            raise ValueError(f"{method}: incomplete/duplicate null experiment")
        counts = frame.split.value_counts().to_dict()
        if counts != {"calibration": expected // 2, "test": expected // 2}:
            raise ValueError("calibration/test split differs from protocol")
        arrays[method] = load_null_sde(path, method, configuration(protocol, method))
        if len(arrays[method]) != expected // 2:
            raise ValueError(f"{method}: calibration provenance does not match")
        tables[method] = frame.sort_values("trial_id").reset_index(drop=True)
    keys = ["trial_id", "star_id", "seed", "split", "source_data_sha256", "noise_model"]
    if not tables["tls_gp"][keys].equals(tables["bls"][keys]):
        raise ValueError("noise simulations differ between detectors")
    return tables, arrays


def warm_timings(protocol, truth):
    """Alternate detector order, one worker, only after other long jobs finish."""
    rows = []
    first = truth.iloc[0]
    lc = load_star(first.star_id, first.mission, offline=True, max_points=protocol["max_points"])
    startup = {}
    for method in METHODS:
        start = time.perf_counter()
        process_star(lc, configuration(protocol, method))
        startup[method] = time.perf_counter() - start
    for index, row in truth.iterrows():
        lc = load_star(row.star_id, row.mission, offline=True, max_points=protocol["max_points"])
        for repeat in range(protocol["timing_repeats"]):
            order = METHODS if (index + repeat) % 2 == 0 else METHODS[::-1]
            for method in order:
                start = time.perf_counter()
                process_star(lc, configuration(protocol, method))
                rows.append(dict(star_id=row.star_id, detector=method, repeat=repeat,
                                 seconds=time.perf_counter()-start, input_points=len(lc.time)))
    return pd.DataFrame(rows), startup


def report(protocol, out, measure_timing=True):
    null_tables, nulls = null_streams(protocol, out)
    truth = truth_set(protocol)
    calibrated, measured, manifests = {}, {}, {}
    for method in METHODS:
        folder = out / "comparison_runs" / method
        raw = pd.read_parquet(folder / "raw_injections.parquet")
        expected_cases = int(np.prod([len(v) for v in protocol["injection_grid"].values()])) * protocol["injections_per_cell"]
        if len(raw) != expected_cases or raw.attrs.get("fingerprint") != fingerprint(protocol) or raw.attrs.get("config") != asdict(configuration(protocol, method)):
            raise ValueError("extraction code or protocol changed")
        calibrated[method] = calibrated_injections(raw, nulls[method])
        calibrated[method].attrs["phase"] = "post-calibrated blinded detections"
        calibrated[method].to_parquet(folder / "calibrated_injections.parquet", index=False)
        manifest = json.loads((folder / "run_manifest.json").read_text())
        manifests[method] = manifest
        experiment = null_tables[method].attrs.get("experiment", {})
        for star in manifest["stars"]:
            search = star.get("search", {})
            if search.get("detector_version") != experiment.get("detector_version") or search.get("detector_distribution") != experiment.get("detector_source"):
                raise ValueError("extraction and calibration detector versions differ")
        spans = {s["star_id"]: s["span_days"] for s in manifest["stars"]}
        candidates = decode_candidates((folder / "candidates.json").read_text(), 0., nulls[method])
        by_star = {star: [] for star in truth.star_id}
        for c in candidates:
            c.time_span_days = spans[c.star_id]
            by_star[c.star_id].append(c)
        accuracy = evaluate_accuracy(truth, by_star, nulls[method], protocol["far"])
        held = null_tables[method].query("split == 'test'")
        column = "statistic_top" if "statistic_top" in held else "sde_top"
        accuracy["held_out_false_alarm"] = _metric(int((held[column] > accuracy["sde_threshold"]).sum()), len(held))
        table = calibrated[method]
        for name in ("recovered_at_1pct_fap", "exact_recovered_at_1pct_fap", "aligned_recovered_at_1pct_fap"):
            accuracy[name] = _metric(int(table[name].sum()), len(table))
        measured[method] = accuracy
    hashes = [{s["star_id"]: s["data_sha256"] for s in manifests[m]["stars"]} for m in METHODS]
    if hashes[0] != hashes[1]:
        raise ValueError("observed-star input arrays differ")
    paired = paired_evidence(calibrated["tls_gp"], calibrated["bls"])
    common = (calibrated["tls_gp"].aligned_recovered_at_1pct_fap.astype(bool)
              & calibrated["bls"].aligned_recovered_at_1pct_fap.astype(bool))
    paired_rows = calibrated["tls_gp"][list(PAIR_KEYS)].copy()
    for method in METHODS:
        table = calibrated[method]
        for key in ("recovered_at_1pct_fap", "exact_recovered_at_1pct_fap", "aligned_recovered_at_1pct_fap", "matched_period", "matched_depth", "matched_fap"):
            paired_rows[method + "_" + key] = table[key]
        errors = (table.loc[common, "matched_depth"] - table.loc[common, "depth"]) / table.loc[common, "depth"]
        measured[method]["injected_peak_depth_error_common"] = dict(n=int(common.sum()),
            median_signed_fraction=float(errors.median()) if len(errors) else None,
            median_absolute_fraction=float(errors.abs().median()) if len(errors) else None,
            interpretation="Common phase-aligned recoveries only. Injected depth is the peak depth; the BLS box depth estimates an average dip, so these are different shape estimands.")
    paired_rows.to_parquet(out / "detector_paired_injections.parquet", index=False)
    timings_path = out / "detector_timings.parquet"
    if measure_timing:
        timings, startup = warm_timings(protocol, truth)
        timings.attrs["startup_seconds"] = startup
        timings.to_parquet(timings_path, index=False)
    timings = pd.read_parquet(timings_path)
    for method in METHODS:
        values = timings[timings.detector == method].groupby("star_id").seconds.median()
        measured[method]["warm_runtime_seconds"] = dict(median=float(values.median()),
            per_star=values.to_dict(), repeats=protocol["timing_repeats"], workers=1)
    a, b = paired["tls_gp_only"], paired["bls_only"]
    winner = "TLS + GP" if a > b else "BLS" if b > a else "Neither detector"
    conclusion = f"{winner} recovered more phase-aligned injected signals at 1% empirical FAP on this fixed grid." if a != b else "Both detectors recovered the same number of phase-aligned injected signals at 1% empirical FAP on this fixed grid."
    conclusion += f" The paired exact-test p-value is {paired['exact_mcnemar_p']:.6g}; this does not establish universal superiority."
    result = dict(protocol=protocol, source_fingerprint=fingerprint(protocol), methods=measured,
                  paired_injections=paired, paired_injections_by_metric={name: paired_evidence(calibrated["tls_gp"], calibrated["bls"], name) for name in ("recovered_at_1pct_fap", "exact_recovered_at_1pct_fap", "aligned_recovered_at_1pct_fap")}, observed_input_hashes=hashes[0], conclusion=conclusion,
                  detectors={m: manifests[m]["stars"][0]["search"] for m in METHODS},
                  calibration_experiments={m: null_tables[m].attrs.get("experiment", {}) for m in METHODS},
                  startup_seconds=timings.attrs.get("startup_seconds", {}),
                  limits=[protocol["limits"], "The same two quiet stars supply noise fits and injection backgrounds; intervals describe this conditional experiment.",
                          "Raw SDE scales differ between methods and are not compared as evidence of superiority.",
                          "Runtime includes cleaning, detection, vetting and ranking; startup/JIT warm-up is separate."])
    (out / "detector_comparison.json").write_text(json.dumps(to_jsonable(result), indent=2) + "\n")
    lines = ["# TLS + GP versus standard BLS", "", conclusion, "", "| Measure | TLS + GP | BLS |", "|---|---:|---:|"]
    for label, key in (("Known-planet recovery", "recall"), ("Exact-period planet recovery", "exact_recovery"),
                       ("Eclipsing binaries rejected", "eb_rejected"),
                       ("Observed quiet-star alarms", "quiet_false_alarm"),
                       ("Phase-aligned injection recovery", "aligned_recovered_at_1pct_fap"),
                       ("Held-out null false alarms", "held_out_false_alarm")):
        values = [measured[m][key] for m in METHODS]
        lines.append(f"| {label} | " + " | ".join(f"{v['k']}/{v['n']} (95% CI {v['ci'][0]:.3f}–{v['ci'][1]:.3f})" for v in values) + " |")
    lines += [f"| Median warm runtime per star | {measured['tls_gp']['warm_runtime_seconds']['median']:.3f} s | {measured['bls']['warm_runtime_seconds']['median']:.3f} s |", "", f"All {len(calibrated['tls_gp'])} injected cases and all {len(truth)} observed targets are retained. Input hashes and paired outcomes are in detector_comparison.json; raw and calibrated detections are in comparison_runs/.", "", *result["limits"], "", "Reproduce with the two validation commands in docs/DETECTOR_COMPARISON.md, then:", "", "```bash", "python -m starforge.rank.benchmark --phase all", "```"]
    _write_figure(result, timings, out)
    lines += ["", "![Measured detector comparison](detector_comparison.png)"]
    (out / "detector_comparison.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(to_jsonable(result), indent=2), flush=True)
    return result



def _write_figure(result, timings, out):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    colours = ["#1767a6", "#d17a18"]
    for ax, key, title in zip(axes.flat[:3],
            ["recall", "aligned_recovered_at_1pct_fap", "held_out_false_alarm"],
            ["Known planets recovered", "Injected signals: period + phase", "Held-out noise false alarms"]):
        upper_bounds = []
        for index, method in enumerate(METHODS):
            metric = result["methods"][method][key]
            value = 100 * metric["value"]
            lo, hi = [100 * v for v in metric["ci"]]
            upper_bounds.append(hi)
            ax.bar(index, value, color=colours[index], width=.55)
            ax.errorbar(index, value, yerr=[[max(0, value-lo)], [max(0, hi-value)]],
                        color="#222222", capsize=5, fmt="none")
            ax.annotate(f"{metric['k']}/{metric['n']}", (index, value),
                        xytext=(0, 8), textcoords="offset points", ha="center", weight="bold")
        ax.set_title(title)
        ax.set_xticks([0, 1], ["TLS + GP", "Standard BLS"])
        ax.set_ylabel("Percent · 95% binomial interval")
        ax.set_ylim(0, 110 if key != "held_out_false_alarm" else max(2., max(upper_bounds)*1.4))
        if key == "held_out_false_alarm":
            ax.axhline(1., color="#666666", linestyle="--", label="1% operating point")
            ax.legend(fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    ax = axes.flat[3]
    for index, method in enumerate(METHODS):
        values = timings[timings.detector == method].groupby("star_id").seconds.median()
        ax.scatter(np.full(len(values), index), values, color=colours[index], alpha=.65)
        ax.hlines(values.median(), index-.25, index+.25, color=colours[index], linewidth=3)
    ax.set_xticks([0, 1], ["TLS + GP", "Standard BLS"])
    ax.set_title("Warm end-to-end runtime · lower is better")
    ax.set_ylabel("Seconds per star · median of 3 repeats")
    ax.set_ylim(bottom=0)
    ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("TLS + GP compared with standard BLS", fontsize=17, weight="bold")
    fig.supxlabel("Same inputs and injection cases; separate calibration. Conditional on two quiet backgrounds; no universal superiority claim.", fontsize=9)
    fig.savefig(out / "detector_comparison.png", dpi=160)
    plt.close(fig)

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", default="configs/detector_comparison.json")
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--phase", choices=("extract", "report", "all"), default="all")
    parser.add_argument("--detector", choices=METHODS)
    parser.add_argument("--reuse-timings", action="store_true")
    args = parser.parse_args(argv)
    protocol = json.loads(Path(args.protocol).read_text())
    if args.phase in ("extract", "all"):
        for method in (args.detector,) if args.detector else METHODS:
            extract(protocol, args.out, method)
    if args.phase in ("report", "all"):
        report(protocol, args.out, measure_timing=not args.reuse_timings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
