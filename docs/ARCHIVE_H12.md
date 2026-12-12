# Historical H12 run — superseded

This record belongs to the original `known-good-h12` release. It used TLS 1.32 dependencies and a coarse BLS grid. Its nine null rows cannot resolve a 1% operating point; the old percentile threshold must not be interpreted as a calibrated 1% threshold. These are historical development outputs, superseded by the detector-matched, held-out calibration and paired comparison in `docs/DETECTOR_COMPARISON.md`.

# Measured completion run

All values here were printed by the commands below or read from their generated
artifacts. Local environment: prepared `/tmp/sf-venv/bin/python`, Python 3.14;
CI uses Python 3.11. Full package versions are saved in `results/environment.json`.
No dependency was added to requirements.txt.

## Data provenance

- The five Kepler planet curves were already cached. Four additional public curves
  were downloaded for the two EB and two quiet entries selected from the committed
  seed with seed 0. The loader verified usable data for every selected target.
- The public EVEREST C17 target EPIC 212700926 downloaded with 3,283 input samples;
  2,933 survived the 310 quality and 40 NaN drops. Its corrected-flux errors were
  absent, so the loader used the product's published FRAW_ERR before normalisation.
- Nearby same-campaign EVEREST EPIC 212700823 has 2,945 usable samples. The query
  `NasaExoplanetArchive.query_criteria(table="k2pandc", select="epic_hostname",
  where="epic_hostname='EPIC 212700823'")` returned zero rows. This is a catalogue
  condition, not proof of the absence of planets. The MAST search returned both
  source names in C17; no literature ephemeris was inserted as a detection.

## Layer 1 validation

```bash
/tmp/sf-venv/bin/python -m starforge.validate.run_validation --offline \
  --n-planets 5 --n-eb 2 --n-quiet 2 --n-null 9 --seed 0 \
  --detector bls --out results
```

Measured wall: **112.45 s**. Actual table sizes: 9 truth rows, 9 null rows,
9 injection rows. The sample contains 5 planets, 2 eclipsing-binary false positives
and 2 quiet stars. Exact output: `results/validation_full_run.log`.

The script printed SDE threshold **24.742836239196404**, recall **1/5 = 0.2**,
95% Clopper–Pearson interval **[0.0050507633794680575, 0.7164179361180895]**.
The other metrics are reproducible with:

```bash
/tmp/sf-venv/bin/python -c 'from pathlib import Path; print(Path("results/accuracy.json").read_text())'
```

That file reports EB rejection 2/2 and quiet false alarms 1/2, with intervals.
Every metric has k/n/value/ci. Period accuracy excludes aliases and is 0/1 here.
These are small development-sample measurements, not a high-accuracy claim or an
estimate of planet existence. The finite broad BLS grid produces long-baseline
aliases; the accumulated-drift recovery test is stricter than a 1% period match.
The null sample is too small to resolve a rare false-alarm tail precisely.

## Calibrated leaderboard and evidence files

```bash
/tmp/sf-venv/bin/python run_pipeline.py --stars configs/validation_smoke.txt \
  --mission kepler --detector bls --offline \
  --null results/null_table.parquet --out results
```

Measured wall: **31.84 s**. The run wrote **18 candidates and 9 star files**.
`results/layer1_full_run.log` and `results/run_manifest.json` record the output,
per-star runtimes, failures, actual detector and null counts. Confidence is based
on matching-detector nulls. The dashboard converts fractional depths to ppm and
shows all four stored evidence levels; it never re-cleans or re-ranks a result.

## Real paired-period case

```bash
/tmp/sf-venv/bin/python run_case_study.py --star "EPIC 212700926" --mission k2 \
  --author EVEREST --offline --detector bls \
  --control-stars configs/case_quiet.txt --n-null 200 --n-alt 100 \
  --n-jobs 4 --resume --out results
```

Measured wall: **784.10 s**; initial-generation CLI elapsed **783.0952765630027 s** (archived in
`results/pair_generation_summary.json`). A later saved-controls verification
records its own shorter elapsed time and names that controls source.
The run wrote **41 profile points and 300 controls**. Counts by held-out split:
100 null calibration, 100 null test, 50 alternative calibration, 50 alternative
test. Alternative offset was prespecified as 0.0048 days. Worker calls were offline
and used the requested EVEREST product. Atomic batches are resumable; the initial
threaded attempt was stopped after 165.55 s to switch to process workers, and is
retained as a separate attempt log rather than reported as a completed run.

Actual printed/written outputs (`results/pair_real_run.log`,
`results/pair_summary.json`, `results/pair_profile.parquet`,
`results/pair_controls.parquet`):

- Best dP = **0.0 d**, Lambda = **0.0**.
- Null-calibration threshold = **5.329682023320643**.
- Held-out null p-value = **1.0**.
- Alternative test power = **0.88**, CI **[0.7568986832944374, 0.9546646792263361]**.
- Fixed-rule verdict: **not_supported** for a differential period in this audit.

No alternative trials met the target-SNR window, so the prespecified fallback used
all held-out alternatives (`snr_filtered=false`). That power describes this
recorded control sample, not a general exclusion capability at the target's SNR.
The conditional Fisher sigma(dP) proxy is **0.0024747398326708634 d**, while the
required equal per-event timing precision for the specified five-sigma offset
check is **0.003934829094128485 d**. Fixed-shape/noise and independent-consecutive-
event assumptions are stated in the artifact. The empirical controls determine
the rule's label; the proxy is not a separate detection claim.

This result neither establishes common periods in nature nor rules out planets or
co-orbital architectures. Aperture contamination, companion identity, masses and
stability require other evidence. Sensitivity variants were not run, so robustness
across alternate kernels or cleaning settings is not claimed.

## Verification and release

The completion regressions cover nonuniform correlated GLS, nuisance refinement,
exact zero-offset references, held-out calibration separation, lost-trial power,
nonzero mission epochs, worker policy, checkpoint resume, detector-matched FAP,
EVEREST errors, ppm units, zero epochs, corrupt artifacts and display markers.

The complete local offline suite passed **210 tests**, measured wall **350.56 s**
(`python -m pytest -q`, `results/completion_tests.log`). Streamlit AppTest
rendered Leaderboard, Candidate quick check, Accuracy and Case study against the
real generated outputs without exceptions.

The final full-suite, real-dashboard and clean-source-check outputs are saved
under `results/` as completion logs. CI path guards and tests must pass on each
owner PR before merging. The final release is tagged `known-good-h12` only after
those checks and the complete-tree verification pass. Fixtures remain clearly
labelled display data; they are not substituted for any measurement above.
