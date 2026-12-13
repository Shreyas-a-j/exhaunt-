# Measured Exhaunt delivery

The current comparison uses residual-scaled BLS depth SNR and native TLS + GP SDE,
each with its own matched calibration. Historical likelihood/SDE BLS results are
in `docs/ARCHIVE_BLS_V1.md`; the older nine-null H12 record is in
`docs/ARCHIVE_H12.md`. Neither is the current BLS acceptance result.

## Environment and inputs


The local run uses `/tmp/starforge-tls2-venv/bin/python`, Python 3.14.4, and the
existing dependency list with TLS replaced by the explicitly pinned upstream
revision `c064cfbfa72aba070276942394155687e5546188` (version 2.3.0). CI uses Python
3.11. No additional dependency was introduced. The original TLS 1.32 environment
was preserved separately.

The public cached products were refreshed without pre-discarding quality rows.
Their Astropy time coordinates were recorded as BKJD, TDB, reference JD 2454833.
The refresh verified that the old finite cached times were a subset of the fresh
product. The refresh log and per-source row counts are saved in
`results/time_metadata_refresh.json`. Old cache files remain backed up under
`data/cache/history_before_tls_gp_20261212/`.

Kepler validation uses the first 5,000 screened points per source, with the same
limit for observed targets, conditional simulations and injections. This is a
bounded dataset, not a full-mission Kepler benchmark. K2 EPIC 212700926 has 2,933
screened points, so its 5,000-point limit keeps the full available curve.

## Current measured comparison

| Measure | TLS + GP | BLS v2 |
|---|---:|---:|
| Known-planet periods found before acceptance | 5/5 (95% CI 0.478–1.000) | 5/5 (95% CI 0.478–1.000) |
| Known-planet periods passing the 1% FAP gate | 5/5 (95% CI 0.478–1.000) | 5/5 (95% CI 0.478–1.000) |
| Exact-period known-planet recovery | 5/5 (95% CI 0.478–1.000) | 5/5 (95% CI 0.478–1.000) |
| Harmonic-only known-planet recovery | 0/5 (95% CI 0.000–0.522) | 0/5 (95% CI 0.000–0.522) |
| Phase-aligned injections passing 1% FAP | 64/72 (95% CI 0.793–0.951) | 15/72 (95% CI 0.122–0.320) |
| Held-out simulated noise alarms | 8/1000 (95% CI 0.003–0.016) | 6/1000 (95% CI 0.002–0.013) |
| Eclipsing binaries rejected | 1/2 (95% CI 0.013–0.987) | 1/2 (95% CI 0.013–0.987) |
| Observed quiet-star alarms | 1/2 (95% CI 0.013–0.987) | 0/2 (95% CI 0.000–0.842) |

The thresholds are **10.579891237591522** on TLS SDE and
**52.45162770330171** on BLS residual-scaled depth SNR. Their
numeric sizes are not comparable. The requested FAP remains 1%; it was not
relaxed to accept the reference planets. BLS found their periods in the old run
as well; its corrected calibration now lets all five pass the acceptance gate.

The nominal two-sided exact paired McNemar p-value is **3.55271e-15**:
both methods recover 15 phase-aligned cases, GP only 49,
BLS only 0, and neither 8.
This is conditional evidence on a fixed grid and two repeated backgrounds,
not a population-level detector-superiority claim. Both observed quiet-star
fractions and binary rejection use only two examples; read their wide intervals.
Recovery checks the period and false-alarm gate; it does not certify that every
fixed vetting flag agrees with the catalogue.

Each method uses **1,000 calibration and 1,000 test trials**. Final trial IDs
are **48–2047**, master seed 0. Development-pilot IDs 0–47 are excluded. The BLS
resume retained 1,952 identical computed trials and generated 48 replacements.
Checkpoint ancestry, excluded IDs and the previous checkpoint SHA256 are saved.
The same underlying simulated arrays, source hashes and noise parameters are
checked across methods before reporting.

## Matched warm runtime

The median warm end-to-end runtime is **5.343 s per star for TLS + GP** and
**15.704 s for BLS v2**, on this machine and bounded dataset. Each method has
three repeats per star, with one worker and one BLAS thread; detector order
alternates after warm-ups. These are 5,000-point measurements, not measured
65,000-point runtimes. Source-level scientific configurations remain matched.

## Commands and generation records

```bash
python -m starforge.validate.run_validation --offline \
  --n-planets 5 --n-eb 2 --n-quiet 2 --n-null 2000 \
  --null-mode gp_parametric --max-points 5000 --detector tls_gp \
  --seed 0 --null-trial-offset 48 --n-jobs 4 --out results
python -m starforge.validate.run_validation --offline \
  --n-planets 5 --n-eb 2 --n-quiet 2 --n-null 2000 \
  --null-mode gp_parametric --max-points 5000 --detector bls \
  --seed 0 --null-trial-offset 48 --n-jobs 8 --out results/bls
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -m starforge.rank.benchmark --phase all
```

The completed final BLS resume/validation exited 0 in **985.090 s**; its command
and output are in `results/bls/final_validation.log` and status JSON. GP
validation replay against its complete pilot-excluded table exited 0 in
**172.929 s** (`results/gp_final_validation.log`). BLS blinded extraction saved
all 72 cases and nine observed targets, exiting 0 in **2443.536 s**
(`results/bls_extraction.log`). The GP extraction was reused only after exact
scientific-source fingerprint/configuration checks; all 72 cases are retained.
These generation records include concurrent load and are not a speed comparison.

The matched warm runtime table and distribution are in
`results/detector_comparison.json`, `results/detector_timings.parquet` and the
comparison figure. It measures three repeats per observed star, one worker and
one BLAS thread, alternating detector order after warm-ups. Calibration and
extraction jobs must finish before timing begins. Consult those measured
artifacts; the superseded v1 timings are not timings for BLS v2.

The report retains all paired outcomes, confidence intervals, input hashes,
configurations and actual detector/source versions. CSV/PNG exports and full
preparation plots are available in the dashboard. Pipeline buttons freeze their
calibration per run and verify its hash. Accuracy is reused only when input
hashes, configuration and calibration hash all match.

## GP-seeded paired-period audit


```bash
python run_case_study.py --star "EPIC 212700926" --mission k2 --author EVEREST \
  --offline --detector tls_gp --max-points 5000 \
  --control-stars configs/case_quiet.txt --n-null 200 --n-alt 100 \
  --n-jobs 4 --resume --out results
```

The broad search found two independent signals without a targeted retry. The
completed audit took **966.7482209110021 s**, producing **41 profile points** and
**300 controls**: 100 null calibration, 100 null test, 50 alternative calibration
and 50 alternative test. The generation summary is retained separately.

- Best period difference: **−0.001 days**.
- Observed Lambda: **0.07986696631996892**.
- Null-calibration threshold: **8.725734756634859**.
- Held-out p-value: **0.5346534653465347**.
- Alternative-test power: **48/50 = 0.96**, interval
  **[0.8628623743960326, 0.9951185665738356]**.
- Fixed-rule verdict: **not_supported**.

No alternative controls met the target-SNR window; the recorded fallback used all
held-out alternatives. This power is conditional on those injected controls and
is not target-SNR-matched exclusion power. The result does not establish equal
periods, planet identity, a co-orbital architecture, masses or dynamical stability.
It is not evidence that GP improved pair power relative to the historical run,
whose detected seeds and inputs differed.


This K2 audit is preserved from the earlier completed run; the BLS calibration
correction did not rerun or change its model, controls or decision.

## Limits

The noise generator uses the TLS-matched three undamped-period SHO terms,
measurement errors and fitted jitter. The independent dense-state covariance
regression protects against the earlier invalid RotationTerm mapping. Invalid
attempts remain archived and never enter the current calibration.

The same two quiet sources supply fitted noise models and injection backgrounds.
They can contain unknown signals. Distinct simulated streams are conditional
controls, not thousands of independent observed stars. Candidate confidence is
one minus empirical FAP, not planet probability. Precision at 10/20 is defined
by confidence ordering in the validation protocol; the displayed leaderboard
prioritises vetting tier before FAP and diagnostic SDE.
