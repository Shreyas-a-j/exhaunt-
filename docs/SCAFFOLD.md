# Implementation status

The bootstrap stubs have been replaced. Committed `fixtures/stub_results/` remain
explicitly labelled display fixtures; they are not measurements of the real stars.

| Component | Current implementation |
|---|---|
| Contracts | Frozen dataclasses and leading signatures, checked offline |
| Data | Lightkurve download/cache; Kepler, K2, TESS; sorting, normalisation and quality/NaN provenance |
| EVEREST | Published FRAW_ERR when corrected errors are absent; raw quality rows retained |
| Cleaning | Wotan biweight trend; iterative positive-only clipping; transit protection |
| Search | TLS 2.x GP on raw flux; flattened TLS and standard Astropy BLS retained; actual branch and revision recorded |
| Vetting | Measured named flags; unavailable statistics explicitly not evaluated |
| Ranking | Empirical FAP, confidence intervals, harmonics, tiers and ranking |
| Validation | Labelled truth, detector-matched conditional GP nulls with held-out streams, real inversion/quiet stress checks, paired injections, exact/harmonic recovery and binomial intervals |
| Pair fit | Celerite2 noise, corrected nonnegative GLS, exposure-integrated templates, refined period-difference profile |
| Pair controls | Seeded null/alternative injections, held-out split, observed-time epochs and worker download policy |
| Decision | Actual common-period reference; calibration/test separation; lost alternatives counted as failures; abstention when unsupported |
| Case-study CLI | Broad and recorded targeted searches, timing proxy, checkpoint/resume, profile/control/summary artifacts |
| Dashboard | Four evidence panels, legacy fallback, accuracy, detector comparison and pair pages; stored artifacts only |

## Scientific limits

- TLS upstream GP search is experimental. The exact installed revision and fitted baseline settings are recorded; an explicit GP request fails instead of silently using plain TLS.
- BLS and TLS use different SDE scales. Each has its own calibration; raw peak heights are not a superiority test.
- The seed benchmark is a small sample; quiet catalogue entries may hide planets. Conditional simulations reuse two noise fits and do not establish a survey-wide false-discovery rate.
- Empirical confidence measures false-alarm calibration, not planet existence.
- Pair controls condition on the recorded source/noise, injected properties and
  fitting settings. The Fisher timing proxy holds shapes/noise fixed.
- A pair likelihood ratio, even if significant, cannot identify a planet, a
  co-orbital architecture, masses, stability, or the sky location of either dip.
- An insufficient sample or weak empirical power gives an abstention.

Generated data and measurements are in ignored `data/cache/` and `results/`.
Reproduction commands are in README.md and docs/RUNTIME.md. Old owner notes label
historical checks; superseded pair statistics were removed after the GLS fix.
