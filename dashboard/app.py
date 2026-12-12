"""Readable, artifact-only StarForge dashboard. OWNER: B."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard import data_access as da  # noqa: E402
from dashboard import plots  # noqa: E402

st.set_page_config(page_title="StarForge · Signal explorer", layout="wide")

TIER_LABEL = {"candidate": "Candidate", "warning": "Needs review",
              "likely_fp": "Likely false positive"}
FLAG_LABEL = {"odd_even": "Alternating dip depths", "secondary": "Secondary eclipse",
              "v_shape": "V-shaped dip", "duration": "Transit duration",
              "snr_low": "Weak signal", "single_event": "Single dominant event",
              "few_transits": "Too few transits", "harmonic": "Related periods"}
VERDICT_COPY = {
    "not_supported": ("Different periods are not supported",
                      "This audit found no evidence that the two signals need different periods. This does not establish planet absence or prove the periods are identical."),
    "differential_supported": ("Evidence supports different periods",
                               "The fixed statistical rule supports a period difference in this audit. It does not identify the companions or establish that they are planets."),
    "fragile": ("The conclusion changes with analysis settings",
                "The sensitivity variants disagree. Treat this result as fragile."),
    "abstain": ("Not enough evidence to decide",
                "The available profile and calibration do not support a reliable decision. Abstaining is a valid result."),
}


def _number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _f(value, digits=3, fallback="—"):
    value = _number(value)
    return f"{value:.{digits}f}" if np.isfinite(value) else fallback


def _pct(value, fallback="—"):
    value = _number(value)
    return f"{100 * value:.1f}%" if np.isfinite(value) else fallback


def _interval(bounds):
    bounds = bounds if bounds is not None and len(bounds) == 2 else [None, None]
    return f"{_pct(bounds[0])} – {_pct(bounds[1])}"


def _candidate_labels(candidates):
    return {f"{('#' + str(c['rank'])) if c.get('rank') else 'Unranked'} · {c.get('star_id', '?')} · "
            f"{_f(c.get('period'), 4)} days": c for c in candidates}


def _filter_candidates(candidates, tiers, query):
    return [c for c in candidates if c.get("tier") in tiers
            and query.strip().casefold() in str(c.get("star_id", "")).casefold()]


def _leaderboard_table(candidates):
    rows = []
    for c in sorted(candidates, key=lambda c: c.get("rank") or 999):
        rows.append({
            "Rank": c.get("rank"), "Star": c.get("star_id"),
            "Tier": TIER_LABEL.get(c.get("tier"), "Unknown"),
            "Period (d)": _f(c.get("period"), 5),
            "Depth (ppm)": _f(1e6 * _number(c.get("depth")), 0),
            "Confidence": _pct(c.get("confidence")),
            "95% interval": _interval(da.confidence_interval(c)),
            "Duration (h)": _f(24 * _number(c.get("duration")), 2),
            "SNR": _f(c.get("snr"), 1), "SDE": _f(c.get("sde"), 1),
            "Transits": c.get("n_transits"), "Detector": c.get("detector"),
            "Flags": ", ".join(FLAG_LABEL.get(k, k) for k, v in (c.get("flags") or {}).items()
                               if isinstance(v, dict) and v.get("flag")) or "—",
        })
    return pd.DataFrame(rows)


def _flags_table(candidate):
    rows = []
    for name, entry in (candidate.get("flags") or {}).items():
        entry = entry or {}
        note = entry.get("note", "")
        rows.append({"Check": FLAG_LABEL.get(name, name),
                     "Result": "not evaluated" if note.strip().lower() == "not evaluated"
                     else ("Flag raised" if entry.get("flag") else "No flag raised"),
                     "Severity": entry.get("severity", ""),
                     "Value": _f(entry.get("value")),
                     "Threshold": _f(entry.get("threshold")), "Note": note})
    return pd.DataFrame(rows)


def _open_candidate(rank):
    st.session_state["selected_rank"] = rank
    st.session_state["view"] = "Candidate quick check"


def _figure(figure):
    st.pyplot(figure, width="stretch")
    plt.close(figure)


def _few_event_section():
    few = da.load_few_event_candidates()
    known = bool(few) or da.load_json("few_event_candidates.json") is not None
    label = f"Few-event signals — outside primary ranking ({len(few)})" if known else "Few-event signals — outside primary ranking"
    with st.expander(label):
        st.caption("Fewer than three observed events cannot enter the primary ranked list.")
        if few:
            st.dataframe(_leaderboard_table(few).drop(columns="Rank"), hide_index=True,
                         width="stretch")
        elif known:
            st.caption("No few-event signals were saved in this run.")
        else:
            st.info("This older result set does not include a separate few-event artifact.")


def page_leaderboard(candidates):
    st.title("Candidate overview")
    st.write("Explore repeating dips in starlight. Select a signal to inspect its evidence.")
    if not candidates:
        st.info("No primary candidate results have been saved yet.")
        _few_event_section()
        return
    counts = da.tier_counts(candidates)
    columns = st.columns(4)
    for column, label, value, help_text in zip(columns,
            ["Signals found", "Candidate tier", "Need review", "Likely false positives"],
            [len(candidates), counts["candidate"], counts["warning"], counts["likely_fp"]],
            ["Stored search results; several signals may belong to one star.",
             "Unconfirmed signals in the stored candidate tier.",
             "Signals with soft vetting warnings.", "Signals with hard vetting flags."]):
        column.metric(label, value, help=help_text, border=True)
    st.subheader("Explore signals")
    left, right = st.columns([1, 1.5])
    query = left.text_input("Search by star", placeholder="e.g. KIC 8191672")
    tiers = right.multiselect("Vetting status", list(TIER_LABEL), default=list(TIER_LABEL),
                             format_func=TIER_LABEL.get)
    visible = _filter_candidates(candidates, tiers, query)
    if not visible:
        st.info("No signals match these filters. Try another star or include more statuses.")
        _few_event_section()
        return
    table = _leaderboard_table(visible)
    st.caption(f"{len(visible)} of {len(candidates)} signals · stored rank order · select a row below")
    selection = st.dataframe(table[["Rank", "Star", "Tier", "Period (d)", "Depth (ppm)", "Confidence"]],
                            hide_index=True, width="stretch", on_select="rerun",
                            selection_mode="single-row", key="signal_table",
                            column_config={"Confidence": st.column_config.TextColumn(
                                help="1 − empirical false-alarm probability; not a planet probability.")})
    selected = [i for i in selection.selection.rows if 0 <= i < len(table)]
    rank = table.iloc[selected[0]]["Rank"] if selected else None
    st.button("Inspect selected signal", type="primary", disabled=rank is None,
              on_click=_open_candidate, args=(rank,))
    st.caption("Confidence measures empirical false-alarm calibration. It is not the probability that a planet exists.")
    with st.expander("Full measurements & export"):
        st.dataframe(table, hide_index=True, width="stretch")
        st.download_button("Download filtered table", table.to_csv(index=False),
                           file_name="starforge_signals.csv", mime="text/csv")
    _few_event_section()


def page_quick_check(candidates):
    st.title("Candidate evidence")
    st.write("Follow the light curve from the original measurements to the repeating dip.")
    if not candidates:
        st.info("No candidates to inspect yet.")
        return
    labels = _candidate_labels(candidates)
    keys = list(labels)
    selected = next((i for i, c in enumerate(labels.values())
                     if c.get("rank") == st.session_state.get("selected_rank")), 0)
    choice = st.selectbox("Candidate", keys, index=selected)
    c = labels[choice]
    st.subheader(f"{c.get('star_id', 'Unknown star')} · {TIER_LABEL.get(c.get('tier'), 'Unknown tier')}")
    if c.get("n_transits", 0) < 3:
        st.warning(f"Only {c.get('n_transits', '—')} observed events. This signal is reported separately and is excluded from the primary ranking.")
    if c.get("tier") == "likely_fp":
        st.info("Vetting marked this signal as a likely false positive. Inspect the raised checks below before drawing a conclusion.")
    else:
        st.caption("This is an unconfirmed signal. A candidate tier is not a planet confirmation.")
    columns = st.columns(4)
    for col, label, value in zip(columns, ["Repeats every", "Dip depth", "Dip duration", "Confidence"],
            [f"{_f(c.get('period'), 4)} days", f"{_f(1e6 * _number(c.get('depth')), 0)} ppm",
             f"{_f(24 * _number(c.get('duration')), 2)} hours", _pct(c.get("confidence"))]):
        col.metric(label, value, border=True)
    st.caption(f"Confidence 95% interval: {_interval(da.confidence_interval(c))}. Confidence = 1 − empirical FAP, not a planet probability.")
    curve = da.load_star_curve(c)
    if curve is None:
        st.info("The saved light curve for this star is missing or unreadable. Other candidates may still be available.")
        return
    st.markdown("### How the signal was prepared")
    st.caption("Read left to right, then down. Brightness is normalised around 1; dips appear below the baseline.")
    if c.get("detector") == "tls_gp":
        st.caption("TLS + GP searched the screened raw flux jointly with stellar variability. The flattened panel is a separate Wotan display product, not the GP search input.")
    if da.has_level_strip(curve):
        counts = da.level_counts(curve)
        st.caption(f"{counts['n_in']:,} input measurements · {counts['n_quality']:,} quality drops · {counts['n_nan']:,} invalid rows · {counts['n_clipped']:,} bright outliers removed · {counts['n_kept']:,} samples retained.")
        _figure(plots.level_strip_figure(curve, c, layout="grid"))
    else:
        _figure(plots.three_panel_figure(curve, c))
        st.info("This older result includes screened, cleaned and folded views. Original dropped-point markers were not saved.")
    with st.expander("Vetting checks — what needs attention"):
        flags = _flags_table(c)
        if flags.empty:
            st.info("No vetting checks were saved for this signal.")
        else:
            st.caption("A raised flag needs attention. ‘Not evaluated’ means the measurement was unavailable, not that the check passed.")
            st.dataframe(flags, hide_index=True, width="stretch")
    with st.expander("Search diagnostics"):
        st.caption(f"Detector: {c.get('detector', '—')} · SNR: {_f(c.get('snr'), 1)} · SDE: {_f(c.get('sde'), 1)} · Recorded transits: {c.get('n_transits', '—')}")
        manifest = da.load_json("run_manifest.json", {}) or {}
        star = next((row for row in manifest.get("stars", []) if row.get("star_id") == c.get("star_id")), {})
        coordinate = star.get("time") or {}
        if coordinate:
            st.caption(f"Time coordinate: {coordinate.get('time_format', 'unknown')} ({coordinate.get('time_scale', 'unknown')}) · JD reference: {_f(coordinate.get('time_reference_jd'), 1)} · Recorded input points: {star.get('input_points', '—')}")
        if star.get("search"):
            st.caption(f"Detector version: {star['search'].get('detector_version', 'unknown')} · Search input: {star['search'].get('input_flux', 'unknown')}")
        if manifest.get("config"):
            st.download_button("Download recorded run configuration", json.dumps(manifest, indent=2),
                               file_name="run_manifest.json", mime="application/json")
        _figure(plots.periodogram_figure(curve, c))
        st.caption("The first-pass periodogram shows search strength across trial periods. The marker is this candidate’s stored period; later search passes can find other signals.")
        if c.get("notes"):
            st.write(c["notes"])


def page_accuracy():
    st.title("Validation results")
    st.write("How well did the search perform on the recorded benchmark?")
    accuracy = da.load_accuracy()
    if not accuracy:
        st.info("No validation results have been saved yet.")
        return
    if accuracy.get("stub"):
        st.warning("STUB display fixture. These numbers demonstrate the layout; they are not measured performance.")
    st.info(f"Small benchmark: {accuracy.get('n_planets', '—')} planets, {accuracy.get('n_eb', '—')} eclipsing binaries and {accuracy.get('n_quiet', '—')} quiet stars. Read the counts and intervals with each percentage.")
    calibration = accuracy.get("calibration") or {}
    if calibration.get("operating_point_resolved") is False:
        st.warning("The null sample cannot resolve the requested false-alarm rate. Threshold-dependent metrics are unavailable; more calibration trials are needed.")
    columns = st.columns(3)
    for col, key, title in zip(columns, ["recall", "eb_rejected", "quiet_false_alarm"],
                               ["Planet recovery", "Binary rejection", "Quiet-star false alarms"]):
        metric = accuracy.get(key) or {}
        col.metric(title, _pct(metric.get("value")), border=True)
        col.caption(f"{metric.get('k', '—')} / {metric.get('n', '—')} · 95% interval {_interval(metric.get('ci'))}")
    descriptions = [
        ("recall", "Planet recovery", "Known planets recovered by the validation rule, including allowed aliases."),
        ("period_accuracy", "Period agreement", "Recovered detections that match the reference period without an alias."),
        ("eb_rejected", "Binary rejection", "Eclipsing binaries flagged as likely false positives."),
        ("quiet_false_alarm", "Quiet-star false alarms", "Quiet stars with a detection above the null threshold; lower is better."),
    ]
    for key, title, meaning in [
        ("exact_recovery", "Exact-period recovery", "Planets with an exact-period recovery under the accumulated-drift rule."),
        ("harmonic_recovery", "Harmonic-only recovery", "Planets recovered only at an allowed alias; no exact-period recovery passed."),
        ("held_out_false_alarm", "Held-out null false alarms", "Independent test trials exceeding the calibration threshold.")]:
        if key in accuracy:
            descriptions.append((key,title,meaning))
    rows = []
    for key, title, meaning in descriptions:
        metric = accuracy.get(key) or {}
        rows.append({"Measure": title, "Result": _pct(metric.get("value")),
                     "Count": f"{metric.get('k', '—')} / {metric.get('n', '—')}",
                     "95% interval": _interval(metric.get("ci")), "Meaning": meaning})
    for key, metric in (accuracy.get("precision_at") or {}).items():
        rows.append({"Measure": f"Precision at {key}", "Result": _pct(metric.get("value")),
                     "Count": f"{metric.get('k', '—')} / {metric.get('n', '—')}",
                     "95% interval": _interval(metric.get("ci")),
                     "Meaning": "Known planets among the top-ranked validation detections."})
    st.subheader("Read the benchmark")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Intervals express sampling uncertainty. This small benchmark does not establish performance across all stars; quiet stars can contain undetected planets.")
    with st.expander("Validation setup & injection recovery"):
        st.write(f"Detector: {accuracy.get('detector', '—')} · Null trials: {accuracy.get('n_null', '—')} · Recorded: {accuracy.get('generated', '—')}")
        st.caption(f"SDE threshold: {_f(accuracy.get('sde_threshold'), 2)} · Requested false-alarm rate: {_pct(accuracy.get('far'))}")
        if calibration:
            st.write(f"Calibration trials: {calibration.get('n_calibration', '—')} · Held-out trials: {calibration.get('n_test', '—')} · Minimum resolvable FAP: {_pct(calibration.get('minimum_resolvable_fap'))}")
            st.caption(calibration.get('threshold_reuse', ''))
            st.caption(calibration.get('control_interpretation', ''))
        if accuracy.get('config'):
            st.caption(f"Point limit shared by targets and controls: {accuracy['config'].get('max_points', 'all')} · Protection margin: {accuracy['config'].get('protect_margin', '—')} × duration beyond the half-duration.")
        recovery = da.load_table("injection_recovery.parquet")
        if recovery is not None and {"period", "depth"}.issubset(recovery.columns):
            st.markdown("**Injected signals: period vs fractional depth**")
            chart = recovery.copy()
            if "recovered" in chart:
                chart["recovered"] = chart["recovered"].astype(str)
                st.scatter_chart(chart, x="period", y="depth", color="recovered")
            else:
                st.scatter_chart(chart, x="period", y="depth")
        else:
            st.info("No injection-recovery table is available for this run.")



def _comparison_table(comparison):
    rows = []
    for label, key in [("Known planets recovered", "recall"),
                       ("Exact-period planets recovered", "exact_recovery"),
                       ("Harmonic-only planets recovered", "harmonic_recovery"),
                       ("Eclipsing binaries rejected · higher is better", "eb_rejected"),
                       ("Observed quiet-star alarms · lower is better", "quiet_false_alarm"),
                       ("Injected signals recovered · period", "recovered_at_1pct_fap"),
                       ("Injected signals recovered · period + phase", "aligned_recovered_at_1pct_fap"),
                       ("Held-out noise false alarms · lower is better", "held_out_false_alarm")]:
        row = {"Measure": label}
        for method, name in [("tls_gp", "TLS + GP"), ("bls", "Standard BLS")]:
            metric = (comparison.get("methods", {}).get(method, {}).get(key) or {})
            row[name] = (f"{metric.get('k', '—')} / {metric.get('n', '—')} · {_pct(metric.get('value'))}"
                         f" · 95% interval {_interval(metric.get('ci'))}")
        rows.append(row)
    row = {"Measure": "Median warm runtime per star · lower is better"}
    for method, name in [("tls_gp", "TLS + GP"), ("bls", "Standard BLS")]:
        timing = comparison.get("methods", {}).get(method, {}).get("warm_runtime_seconds", {})
        row[name] = f"{_f(timing.get('median'), 2)} seconds"
    return pd.DataFrame(rows + [row])


def page_comparison():
    st.title("Compare the detectors")
    st.write("Does a transit-shaped search with a noise model recover more signals than a standard box-shaped search?")
    comparison = da.load_detector_comparison()
    if not comparison:
        st.info("No completed detector comparison has been saved yet. This page displays measured experiments when detector_comparison.json is available.")
        return
    st.subheader("What the experiment found")
    st.write(comparison.get("conclusion", "The saved comparison has no conclusion."))
    st.caption("TLS + GP fits a correlated-noise baseline to raw flux. Standard BLS searches cleaned flux with box-shaped transits. Both use the same source observations, period bounds and injected signals, with their own false-alarm calibration.")
    st.dataframe(_comparison_table(comparison), hide_index=True, width="stretch")
    st.caption("Recovery rows use a 1% empirical false-alarm operating point. Period recovery allows the recorded harmonic aliases; period + phase also checks the event timing. The intervals describe this fixed experiment.")
    paired = comparison.get("paired_injections") or {}
    st.subheader("The same injected cases, side by side")
    columns = st.columns(4)
    for col, key, label in zip(columns, ["both", "tls_gp_only", "bls_only", "neither"],
                              ["Both recovered", "TLS + GP only", "BLS only", "Neither recovered"]):
        col.metric(label, str(paired.get(key, "—")), border=True)
    st.caption(f"All {paired.get('n', '—')} paired trials retained · Two-sided exact paired-test p-value: {_f(paired.get('exact_mcnemar_p'), 4)}. A small value supports a difference on this grid; it does not establish performance across all stars.")
    st.warning("The noise controls and injected signals reuse the recorded quiet-star backgrounds. This is a conditional comparison on a small observed sample.")
    with st.expander("Experiment setup, limitations & saved evidence"):
        protocol = comparison.get("protocol") or {}
        st.write(f"Points per source: up to {protocol.get('max_points', '—')} · Simulated noise trials per detector: {protocol.get('null_trials_per_detector', '—')} · Half calibrate the threshold; half test it.")
        st.caption("Raw SDE values use different detector scales. Compare calibrated recovery and false alarms, rather than the numerical size of SDE.")
        for limit in comparison.get("limits") or []:
            st.write(limit)
        st.caption("Saved evidence: detector_comparison.json, detector_timings.parquet and comparison_runs/ contain the full protocol, input hashes, per-case outputs and timings.")
        st.download_button("Download the measured comparison", json.dumps(comparison, indent=2),
                           file_name="detector_comparison.json", mime="application/json")

def page_case_study():
    st.title("Paired-period case study")
    st.write("Do the two repeating signals require different orbital periods?")
    summary = da.load_pair_summary()
    if not summary:
        st.info("No paired-period case study has been saved yet.")
        return
    verdict = summary.get("verdict") or {}
    label = verdict.get("label", "abstain")
    title, explanation = VERDICT_COPY.get(label, VERDICT_COPY["abstain"])
    if summary.get("stub"):
        st.warning("STUB case study. This is a display fixture, not a calibrated scientific result.")
    st.caption(summary.get("star_id", "Target not recorded"))
    with st.container(border=True):
        st.subheader(title)
        st.write(explanation)
    notes = verdict.get("notes") or {}
    if notes.get("snr_filtered") is False:
        st.warning("No alternative trials matched the target’s signal strength. Power uses all held-out alternatives and does not establish sensitivity at the target’s SNR.")
    if notes.get("reason"):
        st.info(str(notes["reason"]))
    columns = st.columns(3)
    columns[0].metric("False-alarm p-value", _f(verdict.get("p_value"), 3), border=True,
                      help="Held-out null trials producing a score at least as large as the observed score.")
    columns[1].metric("Injection-test power", _pct(verdict.get("power")), border=True,
                      help="Fraction of the selected held-out alternative injections detected.")
    columns[2].metric("Best period difference", f"{_f(summary.get('dP_hat'), 5)} days", border=True)
    st.caption("A p-value measures compatibility with the null controls. Power measures injected-signal recovery; neither is a planet probability.")
    left, right = st.columns(2)
    with left:
        st.markdown("**How the fit changes with period difference**")
        _figure(plots.profile_figure(da.load_table("pair_profile.parquet"), summary.get("dP_hat")))
        st.caption("Zero marks equal periods. Higher log-likelihood means a better fit within this recorded model.")
    with right:
        st.markdown("**Observed score compared with control trials**")
        _figure(plots.controls_figure(da.load_table("pair_controls.parquet"), summary.get("lam")))
        st.caption("Null trials inject equal periods; alternatives inject a difference. The observed line shows this target’s score.")
    with st.expander("Calibration & timing details"):
        st.write(f"Observed likelihood-ratio score (Lambda): {_f(verdict.get('lam'), 3)} · Calibration threshold: {_f(notes.get('threshold'), 3)}")
        st.caption(f"Threshold trials: {notes.get('n_threshold_rows', '—')} · Held-out null trials: {notes.get('n_pvalue_rows', '—')} · Power trials: {notes.get('n_power_rows', '—')} · Power 95% interval: {_interval(notes.get('power_ci'))}")
        power = summary.get("power_check") or {}
        if power:
            st.write(f"Conditional timing proxy σ(ΔP): {_f(power.get('expected_sigma_dP_days'), 6)} days · Required per-event precision: {_f(power.get('required_sigma_t_days'), 6)} days")
            st.caption(power.get("note", "The timing proxy is conditional on the recorded model."))
        if summary.get("note"):
            st.write(summary["note"])
        st.download_button("Download recorded case summary", json.dumps(summary, indent=2),
                           file_name="pair_summary.json", mime="application/json")
    st.markdown("### What photometry cannot tell you")
    st.write("These light curves alone cannot locate each dip on the sky, identify a companion as a planet rather than a star or brown dwarf, determine masses or orbital stability, or give the probability that a planet exists.")


def main():
    st.markdown(f"<style>{(Path(__file__).with_name('style.css')).read_text()}</style>", unsafe_allow_html=True)
    st.sidebar.markdown("## StarForge")
    st.sidebar.caption("EXOPLANET SIGNAL EXPLORER")
    runs = da.available_runs()
    selected_run = st.sidebar.selectbox("Saved run", list(runs)) if len(runs) > 1 else next(iter(runs))
    subdir = runs[selected_run]
    if st.session_state.get("_selected_run", subdir) != subdir:
        st.session_state["view"] = "Leaderboard"
        st.session_state.pop("selected_rank", None)
    st.session_state["_selected_run"] = subdir
    da.select_run(subdir)
    page = st.sidebar.radio("Workspace", ["Leaderboard", "Candidate quick check", "Accuracy", "Compare detectors", "Case study"], key="view")
    st.sidebar.caption({"Leaderboard": "Start here: browse the saved signals.",
                        "Candidate quick check": "Follow one signal through every preparation step.",
                        "Accuracy": "Understand the measured benchmark and its limits.",
                        "Compare detectors": "Compare measured TLS + GP and standard BLS performance.",
                        "Case study": "Read the paired-period result and its calibration."}[page])
    st.sidebar.divider()
    st.sidebar.markdown("**Display fixtures · STUB**" if da.is_stub() else "**Saved scientific results**")
    st.sidebar.caption("Team NINFINIX · SW-3")
    with st.sidebar.expander("A guide to the terms"):
        st.markdown("**Period:** how often a dip repeats.\n\n**Depth (ppm):** brightness lost, in parts per million.\n\n**Folded view:** repeating events aligned around the centre of a dip.\n\n**SNR:** signal strength relative to noise.\n\n**SDE:** search-peak strength relative to the search background; detector scales differ.\n\n**Confidence:** 1 − empirical false-alarm probability, not a planet probability.\n\n**95% interval:** uncertainty from the finite calibration or validation sample.")
    st.caption("STARFORGE / SIGNAL EXPLORER")
    if da.is_stub():
        st.warning("Showing STUB display fixtures. Their numbers demonstrate the interface and are not measured scientific results.")
    candidates = da.load_candidates()
    previous_page = st.session_state.get("_last_rendered_view")
    st.session_state["_last_rendered_view"] = page
    {"Leaderboard": page_leaderboard, "Candidate quick check": lambda rows: page_quick_check(rows + da.load_few_event_candidates()),
     "Accuracy": lambda _: page_accuracy(), "Compare detectors": lambda _: page_comparison(), "Case study": lambda _: page_case_study()}[page](candidates)
    if previous_page != page:
        st.html("""<script>
          requestAnimationFrame(() => {
            const main = document.querySelector('[data-testid="stMain"]');
            if (main) main.scrollTo({top: 0, behavior: 'auto'});
          });
        </script>""", unsafe_allow_javascript=True)


if __name__ == "__main__":
    main()
