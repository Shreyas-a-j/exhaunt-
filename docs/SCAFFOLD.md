# Implementation status

The bootstrap stubs have been replaced. Committed `fixtures/stub_results/` remain
explicitly labelled display fixtures; they are not measurements of the real stars.

| Component | Current implementation |
|---|---|
| Contracts | Frozen dataclasses and leading signatures, checked offline |
| Data | Lightkurve download/cache; Kepler, K2, TESS; sorting, normalisation and quality/NaN provenance |
| EVEREST | Published FRAW_ERR when corrected errors are absent; raw quality rows retained |
| Cleaning | Wotan biweight trend; iterative positive-only clipping; transit protection |
| Search | Flattened TLS 1.32 and astropy BLS; explicit GP fallback disclosure |
| Vetting | Measured named flags; unavailable statistics explicitly not evaluated |
| Ranking | Empirical FAP, confidence intervals, harmonics, tiers and ranking |
| Validation | Labelled truth, inversion nulls, injection recovery, exact binomial intervals |
| Pair fit | Celerite2 noise, corrected nonnegative GLS, exposure-integrated templates, refined period-difference profile |
| Pair controls | Seeded null/alternative injections, held-out split, observed-time epochs and worker download policy |
| Decision | Actual common-period reference; calibration/test separation; lost alternatives counted as failures; abstention when unsupported |
| Case-study CLI | Broad and recorded targeted searches, timing proxy, checkpoint/resume, profile/control/summary artifacts |
| Dashboard | Four evidence panels, legacy fallback, accuracy and pair pages, stored artifacts only |

## Scientific limits

- TLS 1.32 does not ship the optional GP detector; no GP search is claimed.
- BLS uses a finite grid and an SDE-like statistic, not TLS's SDE. Long-baseline
  aliases and shallow events limit recovery; inspect the measured validation.
- The seed benchmark is a small sample; quiet catalogue entries may hide planets.
- Empirical confidence measures false-alarm calibration, not planet existence.
- Pair controls condition on the recorded source/noise, injected properties and
  fitting settings. The Fisher timing proxy holds shapes/noise fixed.
- A pair likelihood ratio, even if significant, cannot identify a planet, a
  co-orbital architecture, masses, stability, or the sky location of either dip.
- An insufficient sample or weak empirical power gives an abstention.

Generated data and measurements are in ignored `data/cache/` and `results/`.
Reproduction commands are in README.md and docs/RUNTIME.md. Old owner notes label
historical checks; superseded pair statistics were removed after the GLS fix.
