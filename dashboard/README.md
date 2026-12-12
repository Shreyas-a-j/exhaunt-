# StarForge dashboard

```bash
streamlit run dashboard/app.py
```

The dashboard reads saved results only. It never reruns detection, cleaning,
calibration or ranking. Empty results use visibly labelled **STUB** display fixtures.

- **Leaderboard:** compact primary signal table, star/status filters, row selection
  and an “Inspect selected signal” action. Full measurements and CSV export are
  under an expander. Signals with fewer than three observed events have their own
  unranked section, loaded from `few_event_candidates.json`.
- **Candidate quick check:** four key measurements with confidence interval, then
  a larger 2×2 evidence grid: original input, screened raw plus trend, flattened,
  and folded/binned transit. Quality/NaN drops use grey `x`, flares orange triangles,
  and missing flux with known times uses labelled axis-baseline markers. Each level
  reports what changed. Older results retain the three-panel fallback.
- **Accuracy:** readable metric names, counts, intervals, exact versus harmonic-only
  recovery and held-out null false alarms when saved. Small samples, unresolved
  operating points, pooled/conditional controls and threshold reuse are disclosed.
- **Case study:** an explained verdict, p-value, power and period difference, with
  charts and a prominent warning when power lacks target-SNR-matched alternatives.
  Calibration and timing details remain expandable; raw dictionaries are not shown.

The sidebar glossary explains period, ppm, folding, SNR, SDE and confidence.
Native controls retain keyboard focus behavior. Layout uses the current Streamlit
light/dark theme, a bounded content width and responsive type; plots have white
scientific backgrounds for legibility in either theme. No web fonts or packages
are downloaded for presentation.

Confidence means 1 − empirical false-alarm probability, not planet probability.
Zero, unavailable, unevaluated, fixture and measured values remain distinct.

`app.py` arranges the view, `data_access.py` reads artifacts, `plots.py` handles
allowed display folding/binning, and `style.css` contains presentation-only rules.

The **Compare detectors** page reads `results/detector_comparison.json`. It shows
paired injection outcomes, recovery intervals, held-out false alarms and measured
warm runtime for TLS + GP and standard BLS. Until the comparison finishes, the
page explains that no completed artifact is available. It never runs either
search. Downloading the saved JSON includes the protocol and input hashes.

When `results/bls/candidates.json` is saved alongside the primary run, a **Saved
run** selector lets you inspect either detector's candidates and validation.
Changing the run resets candidate selection. The comparison page remains shared,
and includes binary rejection and observed quiet-star alarms alongside recovery,
held-out noise alarms and runtime.
