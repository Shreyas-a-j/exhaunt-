"""Readable, artifact-only StarForge dashboard. OWNER: B."""
from __future__ import annotations

import json
import io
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
from dashboard import plots, charts  # noqa: E402
from dashboard.jobs import PipelineJobs  # noqa: E402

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



@st.cache_resource
def _jobs():
    return PipelineJobs(ROOT)


@st.fragment(run_every=2)
def _job_status():
    state = _jobs().snapshot()
    if not state:
        return
    if state['status'] == 'running':
        st.info(f"Running {state['detector']} · {state['stars']} stars · up to {state['points']} points per star. Previous results remain available.")
    elif state['status'] == 'completed':
        st.success(f"{state['detector']} finished: {state['candidates']} signals in {state['seconds']} seconds.")
        if st.session_state.get('_published_job') != state['id']:
            st.session_state['_published_job'] = state['id']
            st.rerun()
    else:
        st.error(state.get('error','Pipeline failed. Previous results were preserved.'))
    with st.expander('Run log'):
        st.code(state.get('log','Starting…'),language='text')


def _launch(detector):
    try:
        _jobs().start(detector)
        st.rerun()
    except (ValueError,OSError,TypeError) as exc:
        st.error(str(exc))


def _interactive_evidence(curve, candidate, key):
    st.caption('Drag to pan; scroll to zoom; double-click to reset. Use the chart toolbar for a full-screen view. No science is recomputed.')
    retained = charts.retention(curve)
    if retained:
        st.vega_lite_chart(spec=retained,width='stretch',key=key+'-retention')
    full = st.radio('Graph layout',['Full width','Overview'],horizontal=True,key=key+'-layout') == 'Full width'
    if candidate.get('detector') == 'tls_gp':
        st.info('TLS + GP searches screened raw flux with a correlated-noise model. The orange trend and flattened view below are Wotan display products, not a saved GP prediction.')
    labels = [('input','1 · Input — all measurements','Crosses mark quality/invalid drops; triangles mark clipped bright outliers. Invalid flux with a known time appears as an axis marker at 1, not an invented flux measurement.'),
              ('screened','2 · Screened raw + fitted Wotan trend','Surviving measurements with the saved trend overlaid in orange. TLS + GP searches these raw measurements.'),
              ('flat','3 · Flattened brightness','The saved screened flux divided by the trend. BLS searches this flattened input and repeats after protecting detected transit windows.')]
    if not da.has_level_strip(curve):
        labels = labels[1:]
        st.info('This older result did not save original input/drop arrays. Showing the screened raw, flattened and folded views instead.')
    if 'trend' not in curve:
        st.info('The fitted trend was not saved for this result. Its overlay is unavailable.')
    columns = st.columns(2) if not full else None
    for i,(stage,title,caption) in enumerate(labels):
        context = st.container() if full else columns[i%2]
        with context:
            st.subheader(title)
            st.caption(caption)
            st.vega_lite_chart(spec=charts.signal(curve,stage),width='stretch',key=key+'-'+stage)
    context = st.container() if full else columns[1]
    with context:
        st.subheader('4 · Folded transit — binned')
        if all(np.isfinite(_number(candidate.get(k))) for k in ('period','t0','duration')) and _number(candidate.get('period'))>0:
            close = st.checkbox('Zoom around the transit',value=True,key=key+'-zoom')
            st.vega_lite_chart(spec=charts.folded(curve,candidate,close),width='stretch',key=key+'-fold')
            st.caption('Repeating dips align at phase zero. The shaded band is the recorded transit duration; the line joins display-bin means of saved flattened flux.')
        else:
            st.info('No saved candidate period is available for this star. The preparation graphs remain available.')
    spectrum = charts.spectrum(curve,{**candidate,'period':candidate.get('period') or None})
    if spectrum:
        st.subheader('5 · First-pass period search')
        st.vega_lite_chart(spec=spectrum,width='stretch',key=key+'-spectrum')
        st.caption('The dashed marker is the selected candidate period. Later masked searches can find other peaks. Search-strength scales differ between detectors.')
    checks = charts.vetting(candidate)
    if checks:
        st.subheader('6 · Recorded vetting checks')
        st.vega_lite_chart(spec=checks,width='stretch',key=key+'-checks')
        st.caption('No flag raised does not confirm a planet. Not evaluated means the measurement is unavailable. Hover for the stored value, threshold and note.')
    with st.expander('Saved data & chart export'):
        raw = pd.DataFrame({'time':curve.get('time_in',curve['time']),'flux':curve.get('flux_in',curve['flux_raw']),
                            'stage':curve.get('stage',np.zeros(len(curve.get('time_in',curve['time']))))})
        st.download_button('Download input points and stage codes' if da.has_level_strip(curve) else 'Download screened points (original input unavailable)',raw.to_csv(index=False),file_name=key+'-input.csv',mime='text/csv',key=key+'-rawcsv')
        clean = pd.DataFrame({name:curve[name] for name in ['time','flux_raw','flux_flat','trend','flux_err'] if name in curve})
        st.download_button('Download screened, trend and flattened data',clean.to_csv(index=False),file_name=key+'-clean.csv',mime='text/csv',key=key+'-cleancsv')
        if len(curve.get('periods',[])) == len(curve.get('power',[])):
            search_data = pd.DataFrame({'period_days':curve.get('periods',[]),'search_strength':curve.get('power',[])})
            st.download_button('Download first-pass periodogram',search_data.to_csv(index=False),file_name=key+'-spectrum.csv',mime='text/csv',key=key+'-spectrumcsv')
        if 'trend' in curve and st.checkbox('Prepare a print-quality overview',key=key+'-print'):
            figure = plots.level_strip_figure(curve,candidate,layout='grid') if da.has_level_strip(curve) else plots.three_panel_figure(curve,candidate)
            buffer = io.BytesIO();figure.savefig(buffer,format='png',dpi=180,bbox_inches='tight');plt.close(figure)
            st.download_button('Download four-panel PNG',buffer.getvalue(),file_name=key+'.png',mime='image/png',key=key+'-png')


def page_pipelines():
    st.title('Two pipelines. Every step visible.')
    st.write('Run a calibrated search, then follow the same star from the original measurements to its repeating dips.')
    st.caption('Runs use the nine cached benchmark stars and the exact saved calibration settings. They do not download data or regenerate the benchmark.')
    _job_status()
    state = _jobs().snapshot()
    busy = bool(state and state['status']=='running')
    selected = da._RUN_SUBDIR.get()
    tabs = st.tabs(['TLS 2.x + GP pipeline','Standard BLS pipeline'])
    for panel,detector,name,legacy in zip(tabs,['tls_gp','bls'],['TLS + GP','BLS'],['','bls']):
        with panel:
            if detector=='tls_gp':
                st.markdown('**Input → quality screening → bright-outlier clipping → raw-flux GP transit search → vetting → calibrated ranking**')
            else:
                st.markdown('**Input → quality screening → bright-outlier clipping → flatten → BLS → protect & refit → vetting → calibrated ranking**')
            if st.button(f'Run {name} pipeline',key='run-'+detector,type='primary',disabled=busy):
                _launch(detector)
            path = da._run_index().get(detector,legacy)
            da.select_run(path)
            manifest = da.load_json('run_manifest.json',{}) or {}
            rows = manifest.get('stars',[])
            candidates = da.load_candidates()+da.load_few_event_candidates()
            stars = list(dict.fromkeys([row['star_id'] for row in rows]+[c['star_id'] for c in candidates]))
            if not stars:
                st.info('No saved run is available. Populate the public cache and matching calibration using the README commands.')
                da.select_run(selected)
                continue
            star = st.selectbox('Star',stars,key='pipeline-star-'+detector)
            choices = [c for c in candidates if c['star_id']==star]
            labels = _candidate_labels(choices)
            candidate = labels[st.selectbox('Signal',list(labels),key='pipeline-signal-'+detector)] if labels else {'star_id':star,'detector':detector}
            curve = da.load_star_curve(candidate)
            cfg = manifest.get('config',{})
            st.caption(f"Saved {name} run · {len(rows)} stars · {len(da.load_candidates())} primary signals · point limit {cfg.get('max_points','unknown')} · {manifest.get('generated','date not recorded')}")
            if curve is not None:
                summary_columns = st.columns(3)
                for column,label,value in zip(summary_columns,['Period (days)','Depth (ppm)','Empirical FAP'],[_f(candidate.get('period'),5),_f(1e6*_number(candidate.get('depth')),0),_pct(candidate.get('fap'))]):
                    column.metric(label,value,border=True)
                st.caption('These are unconfirmed signals. FAP is an empirical false-alarm measure, not the probability of a planet.')
                _interactive_evidence(curve,candidate,'pipeline-'+detector)
            else:
                st.info('The saved light curve is missing or unreadable.')
            da.select_run(selected)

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
    _interactive_evidence(curve,c,'candidate-evidence')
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
        st.caption("The interactive first-pass periodogram is above. Later masked search passes can find other signals.")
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
    statistic_label = {'bls_residual_scaled_depth_snr':'Residual-scaled transit-depth SNR',
                       'tls_sde':'TLS SDE'}.get(accuracy.get('statistic_name'),'Legacy SDE')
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
        ("period_search_recovery", "Known-planet periods found", "Matching periods before false-alarm acceptance. A found period can still fail the acceptance gate."),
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
    st.subheader('Noise calibration — calibration vs held-out simulations')
    st.caption(f'The horizontal axis uses {statistic_label}.')
    histogram = charts.null_histogram(da.load_table('null_table.parquet'),accuracy.get('sde_threshold'))
    if histogram:
        st.vega_lite_chart(spec=histogram,width='stretch',key='accuracy-nulls')
        st.caption('The line is the saved operating threshold. Held-out simulations never choose it. These are conditional noise simulations, not independent observed stars.')
    metric_chart = charts.metric_bars({'methods':{accuracy.get('detector','tls_gp'):accuracy}})
    if metric_chart['data']['values']:
        st.vega_lite_chart(spec=metric_chart,width='stretch',key='accuracy-metrics')
    st.subheader("Read the benchmark")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Intervals express sampling uncertainty. This small benchmark does not establish performance across all stars; quiet stars can contain undetected planets.")
    with st.expander("Validation setup & injection recovery"):
        st.write(f"Detector: {accuracy.get('detector', '—')} · Null trials: {accuracy.get('n_null', '—')} · Recorded: {accuracy.get('generated', '—')}")
        st.caption(f"Calibration statistic: {statistic_label} · Threshold: {_f(accuracy.get('statistic_threshold',accuracy.get('sde_threshold')), 2)} · Requested false-alarm rate: {_pct(accuracy.get('far'))}")
        if accuracy.get('statistic_name') == 'bls_residual_scaled_depth_snr':
            st.caption('BLS is calibrated on transit-depth SNR with a robust residual-noise floor. Its SDE-like value is a spectrum-shape diagnostic and does not set acceptance.')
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
    st.vega_lite_chart(spec=charts.metric_bars(comparison),width='stretch',key='comparison-metrics')
    st.caption('Whiskers show saved 95% intervals. Recovery and binary rejection: higher is better. False alarms: lower is better.')
    times = [{'Detector':name,'Seconds':comparison.get('methods',{}).get(method,{}).get('warm_runtime_seconds',{}).get('median')}
             for method,name in [('tls_gp','TLS + GP'),('bls','Standard BLS')]]
    st.subheader('Warm runtime per star')
    st.bar_chart(pd.DataFrame(times).dropna().set_index('Detector'),y='Seconds',horizontal=True)
    with st.expander('Exact counts, intervals & runtime'):
        st.dataframe(_comparison_table(comparison),hide_index=True,width='stretch')
    st.caption("Recovery rows use a 1% empirical false-alarm operating point. Period recovery allows the recorded harmonic aliases; period + phase also checks the event timing. The intervals describe this fixed experiment.")
    paired = comparison.get("paired_injections") or {}
    st.subheader("The same injected cases, side by side")
    columns = st.columns(4)
    for col, key, label in zip(columns, ["both", "tls_gp_only", "bls_only", "neither"],
                              ["Both recovered", "TLS + GP only", "BLS only", "Neither recovered"]):
        col.metric(label, str(paired.get(key, "—")), border=True)
    paired_chart = pd.DataFrame([{'Outcome':label,'Cases':paired.get(key)} for key,label in [('both','Both recovered'),('tls_gp_only','TLS + GP only'),('bls_only','BLS only'),('neither','Neither recovered')]])
    if paired_chart['Cases'].notna().any():
        st.bar_chart(paired_chart.dropna().set_index('Outcome'),y='Cases',horizontal=True)
    st.caption(f"All {paired.get('n', '—')} paired trials retained · Two-sided exact paired-test p-value: {_number(paired.get('exact_mcnemar_p')):.3g}. A small value supports a difference on this grid; it does not establish performance across all stars.")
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
    if st.session_state.get("_selected_run_label", selected_run) != selected_run:
        st.session_state["view"] = "Leaderboard"
    if st.session_state.get("_selected_run", subdir) != subdir:
        st.session_state.pop("selected_rank", None)
    st.session_state["_selected_run_label"] = selected_run
    st.session_state["_selected_run"] = subdir
    da.select_run(subdir)
    page = st.sidebar.radio("Workspace", ["Leaderboard", "Pipelines", "Candidate quick check", "Accuracy", "Compare detectors", "Case study"], key="view")
    st.sidebar.caption({"Leaderboard": "Start here: browse the saved signals.",
                        "Pipelines": "Run and explore the BLS and TLS + GP branches.",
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
    {"Pipelines": lambda _: page_pipelines(), "Leaderboard": page_leaderboard, "Candidate quick check": lambda rows: page_quick_check(rows + da.load_few_event_candidates()),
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
