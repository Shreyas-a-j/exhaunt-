# Dashboard specification and acceptance checklist

Owner: **B**. Run: `streamlit run dashboard/app.py`.

## The one-screen quick check

### Priority 1 — the level strip (acceptance)

For any selected candidate, show a left-to-right strip in which every panel is one
processing level and is captioned with **what changed** at that level:

1. **Input raw** (`time_in`, `flux_in`). Draw every input point. Points removed before
   detection stay visible but marked: quality/NaN drops as grey `x`, clipped positive
   outliers (flares) as hollow orange `x`. Caption: `input N · quality −a · NaN −b ·
   clipped −c`.
2. **Screened raw** (`flux_raw`) with the fitted `trend` overlaid. These are the
   survivors the trend was fitted on. Caption: `kept k of N · trend fitted here`.
3. **Cleaned / flattened** (`flux_flat = flux_raw / trend`). Caption: `trend divided
   out · transit preserved`.
4. **Phase-folded transit**, binned, with the in-transit window shaded and the transit
   centre marked. Uses the candidate's stored `period` and `t0`.

The strip must fit one screen on a 15-inch laptop; a 2×2 grid is acceptable when 1×4
is too wide. If the npz lacks the level arrays, fall back to the three-panel view
(raw + trend, cleaned, folded) and show an information caption, never an error.

### Priority 2 — richer three-panel view (if time permits)

Keep the original compact three panels as an alternative view, with the same counts and
the trend model spelled out in each caption.

### Always present

5. **Flag table** with every evaluated flag: value, threshold, severity and note.
   A flag that could not be evaluated says **not evaluated**; it is never a green tick.
6. **First-pass periodogram** with the reported period marked.
7. **Confidence** as 1 − empirical FAP plus the stored 95% interval.

No science is recomputed. Folding and binning are plotting operations. The dashboard
reads only `results/`, falling back to `fixtures/stub_results/` when `results/` is empty.

## Pages

| Page | Required content |
|---|---|
| **Leaderboard** | Rank, star, tier badge, period, depth (ppm), duration (h), SNR, SDE, confidence + interval, transits, detector, flag chips; tier filter. Caption defining confidence. |
| **Candidate quick check** | The level strip (priority 1), plus flags, periodogram and confidence. |
| **Accuracy** | Every metric with `k/n`, value and 95% interval; counts; FAR; threshold; detector; date; optional injection-recovery map. |
| **Compare detectors** | Saved paired injection outcomes, exact/harmonic recovery, binary rejection, quiet-star and held-out noise alarms, warm runtime, intervals and conditional-sample limits. |
| **Case study** | Verdict box including `abstain`; ΔP profile with ΔP=0; null vs alternative Λ histograms with the observed value; fixed “What photometry cannot tell you” panel. |

## Data contract (written by A)

`results/candidates.json` — list of:

```json
{
  "star_id": "KIC 11904151",
  "period": 5.0, "period_err": 0.00002, "t0": 1.2,
  "duration": 0.12, "depth": 0.003, "snr": 12.4, "sde": 9.8,
  "n_transits": 14, "detector": "tls",
  "flags": {"secondary": {"flag": false, "severity": "hard",
                          "value": 0.00002, "threshold": 3.0, "note": "depth at phase 0.5"}},
  "fap": 0.002, "confidence": 0.998, "fap_lo": 0.0002, "fap_hi": 0.006,
  "tier": "candidate", "rank": 1, "notes": ""
}
```

`results/stars/<slug>.npz` — `time`, `flux_raw`, `flux_flat`, `trend`, `flux_err`,
`periods`, `power` (survivors and detection products), plus the level-strip arrays
`time_in`, `flux_in`, `stage` (int8: 0 used, 1 quality/NaN dropped, 2 clipped positive
outlier) and the scalar counts `n_quality`, `n_nan`, `n_clipped`. All are 1-D float
arrays except `stage`; `slug = slugify(star_id)`.

Source of the level arrays (no contract change): `load_star` may stash
`lc.meta["input_time"]`, `lc.meta["input_flux"]` and a boolean
`lc.meta["keep_quality_nan"]` over the input; `clean_lightcurve` may stash
`clean.meta["keep_positive_outliers"]` over `lc.time`. `run_pipeline.py` turns those
into `time_in`, `flux_in`, `stage`; absent masks simply produce fewer marked points.

`results/accuracy.json` — schema in the README; each metric is
`{k, n, value, ci: [lo, hi]}`.

Optional: `results/injection_recovery.parquet`, `results/pair_profile.parquet`,
`results/pair_controls.parquet`, `results/pair_summary.json`.

NaN is stored as JSON `null`. The dashboard must treat missing keys as unknown, not zero.

## Visual and robustness requirements

- Light theme readable; text has sufficient contrast; no red/green-only encoding.
- The level strip fits a 15-inch laptop without horizontal scrolling (2×2 grid is fine).
- Empty results: information message, not a stack trace.
- Missing star `.npz`: explain which file is missing and how to regenerate.
- Stub data: persistent top-level warning; never quoted as measured.
- One candidate selection changes all panels together; no stale figure.

## Acceptance test (manual, 2 minutes)

1. Delete/rename `results/`; start the app. It loads the stub results and shows the
   STUB banner.
2. Quick check shows the level strip: marked dropped points in the input panel, a trend
   line on the screened panel, a visible dip in the cleaned and folded panels, and the
   removal counts in the captions.
3. Switch to the eclipsing-binary candidate; the hard flags appear, tier is
   `likely_fp`, and the confidence interval is displayed.
4. Accuracy page shows intervals, not bare percentages.
5. Case study page shows `ABSTAIN`, not a fabricated claim.
6. Run the pipeline into `results/`; reload. The STUB banner disappears and the new
   candidates are shown.

`tests/integration/test_dashboard_contract.py` protects the pure data helpers; a
Streamlit smoke test is optional (B may add one).

## Reading the finished workspace

The leaderboard starts with a short six-column table. Select a row and use **Inspect selected candidate** to open its evidence. The quick check groups the four levels in a 2×2 grid; detailed flags and the periodogram sit in expanders. A glossary defines unfamiliar terms in the sidebar. Depths use ppm (fraction × 1,000,000). Fewer-than-three-event signals appear below the primary list in their own section.

For TLS + GP, the page explicitly states that the detector searched screened raw flux; the Wotan flattened curve is a separate display/vetting product. Recorded source time coordinates and detector version are available in Search diagnostics. The comparison page reads `detector_comparison.json` only; missing results produce an information message, and a partial real directory cannot borrow fixture values.

## Interactive product

The Pipelines workspace has separate TLS 2.x + GP and standard BLS tabs, full-width zoomable stage graphs, an overview option, point-retention bars, a folded-transit close-up and a periodogram. CSV and PNG exports use stored data. The GP view labels the Wotan trend as a separate display product. Comparison and accuracy pages graph saved recovery intervals, runtimes and null distributions.

Run buttons launch the CLI using the detector-matched calibration configuration. They serialize jobs, show status/logs, validate complete calibrated artifacts and atomically update a run index only after success. Outputs are immutable directories under results/runs; failed runs cannot replace the previous successful result. Accuracy is carried forward only for identical configuration and source-data hashes. Adaption is not called by this dashboard.
