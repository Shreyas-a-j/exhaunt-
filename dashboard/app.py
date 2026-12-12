"""StarForge dashboard. OWNER: B.

    streamlit run dashboard/app.py

Reads only files under results/ and falls back to fixtures/stub_results/. It never
recomputes science; folding and binning are display operations.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard import data_access as da  # noqa: E402
from dashboard import plots  # noqa: E402

st.set_page_config(page_title="StarForge · Exoplanet Signal Hunter", layout="wide")

TIER_LABEL = {"candidate": "Candidate", "warning": "Warning", "likely_fp": "Likely FP"}


def _f(value, digits=3, fallback="—"):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return fallback
    return f"{value:.{digits}f}" if np.isfinite(value) else fallback


def _pct(value, fallback="—"):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return fallback
    return f"{100.0 * value:.2f}%" if np.isfinite(value) else fallback


def _candidate_labels(candidates):
    labels = {}
    for cand in candidates:
        key = f"#{cand.get('rank', '?')} · {cand.get('star_id', '?')} · " \
              f"P={_f(cand.get('period'), 4)} d · {TIER_LABEL.get(cand.get('tier'), cand.get('tier', ''))}"
        labels[key] = cand
    return labels


def _leaderboard_table(candidates):
    rows = []
    for cand in sorted(candidates, key=lambda c: (c.get("rank") or 999)):
        conf_lo, conf_hi = da.confidence_interval(cand)
        raised = [name for name, entry in (cand.get("flags") or {}).items()
                  if isinstance(entry, dict) and entry.get("flag")]
        rows.append({
            "Rank": cand.get("rank"),
            "Star": cand.get("star_id"),
            "Tier": TIER_LABEL.get(cand.get("tier"), cand.get("tier")),
            "Period (d)": _f(cand.get("period"), 5),
            "Depth (ppm)": _f(1.0e6 * float(cand.get("depth") or np.nan), 0),
            "Duration (h)": _f(24.0 * float(cand.get("duration") or np.nan), 2),
            "SNR": _f(cand.get("snr"), 1),
            "SDE": _f(cand.get("sde"), 1),
            "Confidence": _pct(cand.get("confidence")),
            "95% interval": (f"[{_pct(conf_lo)}, {_pct(conf_hi)}]"
                             if np.isfinite(conf_lo) and np.isfinite(conf_hi) else "—"),
            "Flags": ", ".join(raised) if raised else "—",
            "Transits": cand.get("n_transits"),
            "Detector": cand.get("detector"),
        })
    return pd.DataFrame(rows)


def _flags_table(candidate):
    rows = []
    for name, entry in (candidate.get("flags") or {}).items():
        entry = entry or {}
        note = entry.get("note", "")
        rows.append({
            "Flag": name,
            "Set": "not evaluated" if note.strip().lower() == "not evaluated"
                   else ("yes" if entry.get("flag") else "no"),
            "Severity": entry.get("severity", ""),
            "Value": _f(entry.get("value")),
            "Threshold": _f(entry.get("threshold")),
            "Note": note,
        })
    return pd.DataFrame(rows)


def _verdict_metric(value):
    return value if value not in (None, "") else "—"


def page_leaderboard(candidates):
    st.subheader("Candidate leaderboard")
    if not candidates:
        st.info("No candidates.json yet. Run `python run_pipeline.py --stars configs/smoke.txt --offline`.")
        return

    counts = da.tier_counts(candidates)
    columns = st.columns(4)
    columns[0].metric("Candidates", len(candidates))
    columns[1].metric("Candidate tier", counts.get("candidate", 0))
    columns[2].metric("Warning tier", counts.get("warning", 0))
    columns[3].metric("Likely false positive", counts.get("likely_fp", 0))

    tiers = st.multiselect("Filter by tier", ["candidate", "warning", "likely_fp"],
                           default=["candidate", "warning", "likely_fp"])
    visible = [c for c in candidates if c.get("tier") in tiers]
    st.dataframe(_leaderboard_table(visible), hide_index=True, width="stretch")
    st.caption(
        "Confidence is 1 minus the empirical false-alarm probability: the fraction of a "
        "planet-free null search that reached the same SDE. It is **not** the probability "
        "that a planet exists. The interval is a 95% Clopper-Pearson interval on the "
        "empirical tail probability."
    )


def page_quick_check(candidates):
    st.subheader("Candidate quick check")
    st.caption("One screen per candidate: input raw with every dropped point marked, "
               "screened raw with the trend, cleaned/flattened flux, folded transit.")
    if not candidates:
        st.info("No candidates to inspect yet.")
        return
    labels = _candidate_labels(candidates)
    choice = st.selectbox("Candidate", list(labels))
    candidate = labels[choice]

    curve = da.load_star_curve(candidate)
    if curve is None:
        st.error(f"Missing star arrays for {candidate.get('star_id')}. "
                 "Re-run the pipeline or fixtures/make_fixtures.py.")
        return

    cols = st.columns(8)
    cols[0].metric("Tier", TIER_LABEL.get(candidate.get("tier"), candidate.get("tier", "—")))
    cols[1].metric("Period", f"{_f(candidate.get('period'), 5)} d")
    cols[2].metric("Depth", f"{_f(1000.0 * float(candidate.get('depth') or np.nan), 0)} ppm")
    cols[3].metric("Duration", f"{_f(24.0 * float(candidate.get('duration') or np.nan), 2)} h")
    cols[4].metric("SNR", _f(candidate.get("snr"), 1))
    cols[5].metric("SDE", _f(candidate.get("sde"), 1))
    cols[6].metric("Transits", candidate.get("n_transits", "—"))
    cols[7].metric("Detector", candidate.get("detector", "—"))

    if da.has_level_strip(curve):
        st.pyplot(plots.level_strip_figure(curve, candidate))
    else:
        st.pyplot(plots.three_panel_figure(curve, candidate))
        st.info("This star file has no level-strip arrays (time_in, flux_in, stage), "
                "so it shows raw + trend / cleaned / folded instead. Re-run "
                "run_pipeline.py to regenerate results/stars/<slug>.npz.")

    left, right = st.columns([1.05, 1.0])
    with left:
        st.pyplot(plots.periodogram_figure(curve, candidate))
    with right:
        st.markdown("**Flag table**")
        flags = _flags_table(candidate)
        if flags.empty:
            st.info("No flags stored for this candidate.")
        else:
            st.dataframe(flags, hide_index=True, width="stretch",
                         height=300)
    if candidate.get("notes"):
        st.caption(f"Notes: {candidate['notes']}")


def page_accuracy():
    st.subheader("Search accuracy")
    accuracy = da.load_accuracy()
    if not accuracy:
        st.info("No accuracy.json yet. Run `python -m starforge.validate.run_validation`.")
        return
    if accuracy.get("stub"):
        st.warning("STUB fixture numbers. They are placeholders for the layout, "
                   "not measured performance. Replace with a real validation run.")

    rows = []
    for key in ("recall", "period_accuracy", "eb_rejected", "quiet_false_alarm"):
        metric = accuracy.get(key) or {}
        rows.append({
            "Metric": key.replace("_", " ").title(),
            "k": metric.get("k"),
            "n": metric.get("n"),
            "Value": _pct(metric.get("value")),
            "95% interval": (f"[{_pct((metric.get('ci') or [np.nan, np.nan])[0])}, "
                             f"{_pct((metric.get('ci') or [np.nan, np.nan])[1])}]"),
        })
    for key, metric in (accuracy.get("precision_at") or {}).items():
        rows.append({
            "Metric": f"Precision at {key}",
            "k": metric.get("k"), "n": metric.get("n"),
            "Value": _pct(metric.get("value")),
            "95% interval": (f"[{_pct((metric.get('ci') or [np.nan, np.nan])[0])}, "
                             f"{_pct((metric.get('ci') or [np.nan, np.nan])[1])}]"),
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    cols = st.columns(4)
    cols[0].metric("Planets", accuracy.get("n_planets", "—"))
    cols[1].metric("Eclipsing binaries", accuracy.get("n_eb", "—"))
    cols[2].metric("Quiet stars", accuracy.get("n_quiet", "—"))
    cols[3].metric("Null rows", accuracy.get("n_null", "—"))
    st.caption(
        f"SDE threshold {_f(accuracy.get('sde_threshold'), 2)} at FAR "
        f"{_f(accuracy.get('far'), 3)}; detector {accuracy.get('detector', '—')}; "
        f"generated {accuracy.get('generated', '—')}."
    )

    recovery = da.load_table("injection_recovery.parquet")
    if recovery is not None and {"period", "depth"}.issubset(recovery.columns):
        st.markdown("**Injection recovery map**")
        chart = recovery.copy()
        if "recovered" in chart:
            chart["recovered"] = chart["recovered"].astype(str)
            st.scatter_chart(chart, x="period", y="depth", color="recovered")
        else:
            st.scatter_chart(chart, x="period", y="depth")


def page_case_study():
    st.subheader("Case study · paired near-equal periods")
    summary = da.load_pair_summary()
    if not summary:
        st.info("No pair_summary.json yet. Run `python run_case_study.py --star "
                "\"EPIC 212700926\" --mission k2 --offline`.")
        return
    verdict = summary.get("verdict") or {}
    if summary.get("stub"):
        st.warning("STUB case study. The verdict is an abstain until calibrated "
                   "null/alternative controls exist.")

    cols = st.columns(4)
    cols[0].metric("Verdict", _verdict_metric(verdict.get("label", "abstain")).upper())
    cols[1].metric("Lambda", _f(verdict.get("lam"), 2))
    cols[2].metric("p-value", _f(verdict.get("p_value"), 4))
    cols[3].metric("Power", _f(verdict.get("power"), 3))
    if verdict.get("label") == "abstain":
        st.info("Abstain is a result, not a failure: the controls do not support a claim.")
    if verdict.get("notes"):
        st.caption(f"Verdict notes: {verdict['notes']}")

    profile = da.load_table("pair_profile.parquet")
    controls = da.load_table("pair_controls.parquet")
    left, right = st.columns(2)
    with left:
        st.pyplot(plots.profile_figure(profile, summary.get("dP_hat")))
    with right:
        st.pyplot(plots.controls_figure(controls, summary.get("lam")))

    st.markdown("#### What photometry cannot tell you")
    st.markdown(
        "- The sky position of each dip, so two stars in the same aperture can mimic one signal.\n"
        "- Whether the companion is a planet or a star/brown dwarf; that needs radial velocity or a centroid test.\n"
        "- Masses, radii, and orbital stability of a claimed second signal.\n"
        "- The probability that a planet exists. Confidence here is a false-alarm calibration, not a posterior."
    )
    if summary.get("note"):
        st.caption(summary["note"])


def main():
    candidates = da.load_candidates()
    st.sidebar.title("StarForge")
    st.sidebar.caption("Team NINFINIX · SW-3 Exoplanet Signal Hunter")
    page = st.sidebar.radio(
        "View",
        ["Leaderboard", "Candidate quick check", "Accuracy", "Case study"],
    )
    source = "STUB fixture results" if da.is_stub() else "results/"
    st.sidebar.markdown(f"**Data source:** `{source}`")
    st.sidebar.markdown("---")
    st.sidebar.caption(
        "Confidence = 1 − empirical FAP. It is not the probability that a planet exists."
    )

    st.title("StarForge · Exoplanet Signal Hunter")
    if da.is_stub():
        st.warning("Showing committed STUB fixture results. These are display fixtures, "
                   "not measured scientific results. Real results take precedence automatically.")

    if page == "Leaderboard":
        page_leaderboard(candidates)
    elif page == "Candidate quick check":
        page_quick_check(candidates)
    elif page == "Accuracy":
        page_accuracy()
    else:
        page_case_study()


if __name__ == "__main__":
    main()
