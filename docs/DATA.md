# Exhaunt data and provenance

The current benchmark uses nine observed Kepler stellar light curves. A separate
K2 paired-signal audit uses one target and one control background. These are
**11 distinct observed sources**, not thousands of observed stars.

## Observed sources

| Role | Count | Identifiers |
|---|---:|---|
| Known-planet hosts | 5 | KIC 11904151 (Kepler-10 b), KIC 6922244 (Kepler-8 b), KIC 8191672 (Kepler-5 b), KIC 5780885 (Kepler-7 b), KIC 10874614 (Kepler-6 b) |
| Binary false-positive examples | 2 | KIC 10480982, KIC 11656840 |
| Quiet Kepler backgrounds | 2 | KIC 10002462, KIC 10002456 |
| K2 pair target | 1 | EPIC 212700926 |
| K2 control background | 1 | EPIC 212700823 |

The nine-star comparison list is `configs/validation_smoke.txt`. The committed
`starforge/validate/seed_truth.csv` contains 20 catalogue entries: five planet
hosts, five binary false positives and ten quiet targets. The benchmark selects
5/2/2 entries with the recorded seed; not all 20 have been downloaded. A quiet
catalogue entry is not proof that a star has no planets.

Photometry comes from [MAST](https://archive.stsci.edu/kepler/download_options.html)
through [Lightkurve](https://lightkurve.github.io/lightkurve/reference/api/lightkurve.search_lightcurve.html).
Kepler inputs use PDCSAP flux; K2 inputs use EVEREST products. These are published
processed light curves, not raw detector images. "Raw flux" in this pipeline
means before our stellar-trend removal. Reference labels and transit parameters
come from the [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/docs/API_kepcandidate_columns.html).
Reference periods evaluate recovery; the ordinary search is not given the answer.

An audit of the canonical active cache on 2026-12-13 counted 566,379 input rows
across its 11 active NPZ files, totalling 6,260,546 compressed bytes. The count
excludes the pre-loader-fix backup, history folders and worktree copies. FITS
library caches and generated outputs are additional storage.

For the paired detector comparison, each Kepler source is limited to its first
5,000 quality-screened measurements: 45,000 input measurements across nine stars
before positive-outlier clipping. Both detectors use the same observations.
This is not a full-mission benchmark. The K2 caches contain 3,283 input rows each;
quality/finite/error screening retains 2,933 points for the target and 2,945 for
the control, before any subsequent bright-outlier clipping.

## Derived experiments

- Each detector is calibrated with 2,000 conditional noise trials: 1,000
  calibration and 1,000 test streams. Their time/error grids and noise parameters
  come from the two observed quiet Kepler backgrounds. The detector comparison
  shares underlying seeded noise inputs between methods; 4,000 detector
  evaluations do not mean 4,000 different observed light curves.
- The delivery excludes development-pilot IDs 0–47. Final null IDs are 48–2047,
  master seed 0, with even IDs used for calibration and odd IDs for testing.
  Checkpoint ancestry and retained/excluded trial IDs are recorded.
- The paired injection protocol has 72 cases: three periods (1/5/10 days), four
  depths (200/500/1000/3000 ppm), two duration factors and three seeded epoch
  placements. Cases alternate between the two quiet backgrounds. Both detectors
  receive the same injected arrays. These are 72 shared cases, not 144 new stars.
- The small validation smoke grid has nine injections per detector and is
  separate from the 72-case paired comparison.
- The separate K2 pair audit has 300 controls: 200 null and 100 alternative
  injections. Its 41 profile points are parameter-grid evaluations, not stars.
- Committed synthetic fixtures support offline software tests. They are labelled
  fixtures and do not count as measured observational performance.

Repeated backgrounds and fitted conditional noise models limit generalisation.
Held-out simulation trials are not an independent population of observed stars.
No ML training dataset or LLM-based scientific decision is involved.

## Storage and reproducibility

| Path | Contents |
|---|---|
| `data/cache/<star>_<mission>_<author>.npz` | Cached time, flux, flux errors, quality flags, source and time-coordinate metadata |
| `results/stars/<star>.npz` | Input arrays and drop-stage markers; screened/raw/flattened flux, trend, errors and saved periodogram |
| `results/candidates.json` | Candidate parameters, diagnostic SDE, SNR, flags, FAP, intervals, tier and rank |
| `results/few_event_candidates.json` | Signals with fewer than three observed transit events, outside primary ranking |
| `results/null_table.parquet` | Seeded null outcomes, named statistic, calibration/test split, source hashes and generator provenance |
| `results/injection_recovery.parquet` | Small validation injection outcomes |
| `results/comparison_runs/<method>/` | Blinded 72-case extraction, post-calibration and observed comparison run |
| `results/accuracy.json` | Measured metrics, counts, confidence intervals and calibration settings |
| `results/run_manifest.json` | Configuration, input hashes, detector source/version, actual branch, timings and failures |
| `results/pair_*.parquet`, `results/pair_summary.json` | Pair profile, controls and decision |

NPZ stores compressed numeric arrays, Parquet stores experiment tables, and JSON
stores readable results/provenance. No database server is required. Worktrees
reuse or link the same canonical source cache; they do not increase the number
of independent sources. Offline runs read the cache and fail clearly if a source
is absent. Downloads retain quality/invalid rows so the dashboard can mark them.

Cached time coordinates record BKJD, TDB and JD reference 2454833. Metadata also
records product, author, cadence, download date and error source. K2 EVEREST uses
its published FRAW_ERR when corrected errors are unavailable. Numeric source
hashes and fixed configuration support matching paired experiments.

The dashboard renders saved artifacts. Folding/binning for display are allowed;
page rendering does not re-clean, re-detect or change scientific rankings.
Explicit Run buttons launch the offline CLI into isolated result directories.
