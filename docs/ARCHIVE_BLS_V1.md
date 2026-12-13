# Historical BLS v1 comparison

These measurements used `astropy_bls_phase_resolved_v1_likelihood`, the
duration-resolved Astropy likelihood search followed by whole-spectrum SDE-like
normalisation. They are historical acceptance results, not measurements of the
current residual-scaled depth-SNR branch. In particular, 0/5 accepted recovery
does not mean that the search failed to find the known periods.

The normalised peak can saturate when a stronger transit also increases the
periodogram spread. BLS v2 keeps SDE-like as a diagnostic and calibrates a named
residual-scaled depth SNR. Its implementation/statistic identifiers reject the
old null calibration. See `docs/DETECTOR_COMPARISON.md` for the current method.

## Historical generation record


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

