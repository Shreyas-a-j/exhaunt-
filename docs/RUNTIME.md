# Measured TLS + GP delivery

This run replaces the historical H12 calibration. The old record is retained in
`docs/ARCHIVE_H12.md`; its nine null searches did not resolve a 1% operating point.
Current reproduction and comparison definitions are in
`docs/DETECTOR_COMPARISON.md` and `configs/detector_comparison.json`.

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

## Completed GP validation

```bash
python -m starforge.validate.run_validation --offline \
  --n-planets 5 --n-eb 2 --n-quiet 2 --n-null 2000 \
  --null-mode gp_parametric --max-points 5000 --detector tls_gp \
  --seed 0 --n-jobs 4 --out results
```

The completed generation took **2827.755375998 s** while other jobs also ran.
The final-source replay resumed all 2,000 completed streams and added the observed
stress checks, updated provenance and injection fields in **269.69451518400456 s**.
These wall times are generation records, not a fair speed comparison with BLS.
Exact commands, exit codes and output are in `results/handbook_validation.log`,
`handbook_validation_status.json` and `handbook_validation_final_replay.log`.

There are **1,000 calibration and 1,000 held-out** streams. The threshold is
**10.601835656269895** on this GP statistic. At the requested 1% operating point:

- Known-planet recovery and exact-period recovery: **5/5**, 95% binomial interval
  **[0.4781762498950185, 1]**. Harmonic-only recovery: **0/5**.
- Held-out simulated noise alarms: **7/1,000**, interval
  **[0.002818858759620524, 0.014369194978918632]**.
- Observed quiet-star alarms: **1/2**; eclipsing binaries rejected: **1/2**.
  Each of these small-sample fractions has interval
  **[0.01257911709342505, 0.9874208829065749]**.

The conditional noise generator uses the upstream three undamped-period SHO
components, measurement errors and fitted jitter. An independent dense-state
covariance check caught an earlier incorrect RotationTerm period mapping. Those
incomplete attempts were invalidated and archived before generating the final
streams from zero; their rows are not included in this calibration.

Distinct seeds provide distinct streams conditional on two fitted quiet-star
noise models. They are not 2,000 independent observed stars. The quiet stars also
serve as development evaluation/injection backgrounds. Real inverted and quiet
curves are reported separately as stress checks; they do not select the threshold.

## Calibrated primary results

```bash
python run_pipeline.py --stars configs/validation_smoke.txt --mission kepler \
  --detector tls_gp --max-points 5000 --offline \
  --null results/null_table.parquet --out results
```

This run completed in **95.59576527099853 s**, with **20 primary candidates**,
**9 star files**, no failures and **1,000 matching calibration rows per star**.
All primary signals have at least three observed events; the separate few-event
file is present and empty in this run. The manifest records configuration, raw
input hashes, detector/source version, time coordinates and actual cleaning
settings. Candidate confidence is one minus empirical FAP; it is not planet
probability. The fixed vetting flags can mark a recovered known planet as a
likely false positive, so recovery is not a validation of every tier assignment.

## Completed BLS validation

```bash
python -m starforge.validate.run_validation --offline \
  --n-planets 5 --n-eb 2 --n-quiet 2 --n-null 2000 \
  --null-mode gp_parametric --max-points 5000 --detector bls \
  --seed 0 --n-jobs 12 --out results/bls
```

The completed generation took **2086.8828007300035 s**. There are **1,000 calibration
and 1,000 held-out** streams. The threshold is **50.36389512042082** on this BLS
statistic. At the requested 1% operating point:

- Known-planet recovery and exact-period recovery: **0/5**, 95% binomial interval
  **[0.0, 0.5218237501049814]**. Harmonic-only recovery: **0/5**.
- Held-out simulated noise alarms: **18/1,000**, interval
  **[0.010701947929414703, 0.028299041249019177]**.
- Observed quiet-star alarms: **0/2**; eclipsing binaries rejected: **2/2**.

BLS dashboard artifacts were generated with:

```bash
python run_pipeline.py --stars configs/validation_smoke.txt --mission kepler \
  --detector bls --max-points 5000 --offline \
  --null results/bls/null_table.parquet --out results/bls
```

That run completed in **67.05332142599946 s**, with **14 candidates** and **9 star
files**. The paired report completed in **335.18357601499883 s** and saved all 72
injected cases. Its measured summary is:

- Phase-aligned injection recovery: TLS + GP **64/72** (95% CI 0.793–0.951);
  standard BLS **0/72** (95% CI 0.000–0.050).
- Held-out false alarms: TLS + GP **7/1,000**; standard BLS **18/1,000**.
- Median warm end-to-end runtime per star: TLS + GP **4.312 s**; standard BLS
  **7.732 s**.
- Paired exact McNemar p-value: **1.0842e-19** for the observed injection grid.

These are conditional results on the recorded quiet-star backgrounds and the fixed
injection grid. They do not establish universal superiority.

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

## Paired detector comparison and final checks

The completed comparison is written to `results/detector_comparison.md` and JSON,
with every paired injection in `detector_paired_injections.parquet`. The
reproduction commands and limitations are in `docs/DETECTOR_COMPARISON.md`.
The evidence reports BLS outcomes alongside GP outcomes and never infers method
superiority from raw SDE heights or the historical coarse BLS grid.

Final verification outputs and release commit are recorded in
`results/handbook_completion.log`. No completion claim should be based on an
unfinished job status or partial calibration file.
