# TLS + GP and standard BLS

Both detectors remain supported. The requested TLS 2.x implementation comes from
[hippke/tls](https://github.com/hippke/tls), pinned to
`c064cfbfa72aba070276942394155687e5546188`. The installed package reports **2.3.0**;
its [GP search documentation](https://github.com/hippke/tls/blob/c064cfbfa72aba070276942394155687e5546188/docs/GP-search.md)
labels this API experimental. Calling it “TLS 2.0 + GP” identifies the upstream
2.x method family, not an installed version number of 2.0.

TLS + GP uses screened, unflattened raw flux and fits the rotation baseline once
per star. The detector jointly handles correlated variability and transit-shaped
signals; masking subsequent signals reuses the fitted baseline. The separately
saved Wotan flattened curve is for display and vetting. An explicit `tls_gp`
request raises on failure; it cannot silently run plain TLS or BLS.

The transit-shaped template has prior injection-recovery support in [Hippke & Heller’s TLS paper](https://arxiv.org/abs/1901.02015). That study concerns its own classic-TLS experiment, so it is background evidence rather than proof about this GP pipeline.

Standard BLS uses Astropy's BoxLeastSquares with `objective="snr"` and
seven durations from 0.04 to 0.4 days. Its geometric period spacing is chosen so
the nearest trial's accumulated timing drift is bounded by one quarter of the
shortest searched duration. This resolves short events over the actual data
span. It corrects the previous fixed 2,000-period grid rather than treating a
coarse historical BLS run as a competitive baseline. Both methods search the
same period interval and up to three masked signals. The BLS branch includes the
planned Wotan protection/refit pass; its nulls execute that same pipeline.

BLS v2 inflates quoted errors by a robust residual-noise scale, preserving their
relative weights and never shrinking them: `max(1, 1.4826 * MAD((flux_flat -
median(flux_flat)) / quoted_error))`. This is re-estimated in each masked pass.
Both saved depth SNR and the first-pass SNR spectrum use those scaled errors.
Correlated noise is still assessed with empirical controls; SNR is not assigned
a Gaussian false-alarm probability. BLS's spectrum-normalised SDE-like value
remains a separate diagnostic. TLS continues to calibrate its own SDE. The legacy
`--sde-min` option sets the BLS depth-SNR extraction cut or the TLS SDE cut;
neither extraction cut replaces the fixed 1% empirical-FAP acceptance rule.

## Prespecified comparison

`configs/detector_comparison.json` specifies the experiment before detection:

- Five known planet targets, two eclipsing binary false positives and two quiet
  catalogue targets from the committed seed list, with seed 0.
- At most the first 5,000 screened measurements per source; each method receives
  identical archived input time/flux/error arrays before branch-specific processing. This is a bounded run, not the full Kepler
  mission for each source.
- Identical lower period bound 0.5 days and upper bound min(40, span/3), cleaning
  settings and three-signal limit.
- 2,000 conditional GP-noise streams per detector: 1,000 calibration and 1,000
  disjoint held-out streams. The two methods search the same simulated arrays,
  reconstructed from recorded noise parameters, source hashes and unique seeds.
  Final trial IDs are 48–2047, master seed 0; development-pilot IDs 0–47 are
  excluded from both methods. Forward-only checkpoint migration preserves
  identical retained outcomes and generates replacement streams. Its ancestry,
  excluded IDs and previous checkpoint hash are recorded.
- 72 injected cases: periods 1/5/10 days, peak depths 200/500/1,000/3,000 ppm,
  two duration factors and three seeded epochs per cell, alternating the two
  recorded quiet-star backgrounds. Every case is retained. The transit injector
  uses exposure-integrated batman signals, and records its actual backend.
- Detections are extracted without the injected truth being supplied to either
  detector. The immutable saved candidates are calibrated afterward with that
  detector's own calibration streams. Pairing checks verify source and injected
  array hashes, epochs and injection parameters before any comparison.

The false-alarm estimate is `(1 + null exceedances)/(1 + calibration trials)`.
The minimum resolvable FAP with 1,000 calibration trials is 1/1,001. The 1%
threshold uses an order statistic consistent with this estimator and conservative
handling of ties. The held-out streams never choose the threshold or candidate
rank. Observed inverted curves and unmodified quiet curves are saved separately
in `null_stress.parquet`; they are excluded from threshold calibration.

Period recovery follows the frozen accumulated-timing-drift rule, allowing the
recorded 0.5×/2×/3× aliases. Exact-period and harmonic-only planet recoveries are
reported separately. Injection reporting adds an event-phase check within half
the injected duration and requires FAP ≤ 0.01. The paired outcomes include cases
recovered by both methods, either method alone, and neither method. A nominal
two-sided exact McNemar test accompanies the paired counts. Read it as evidence
conditional on this fixed injection design and these backgrounds.

Depth errors are saved on common phase-aligned recoveries only. The injected
quantity is peak depth; the BLS box depth estimates an average dip. That shape
difference prevents treating depth error alone as a method-superiority test.

Warm end-to-end timings include cleaning, detection, vetting and ranking, using
one worker and one BLAS thread. Three repetitions per observed star alternate
detector order after separate warm-ups. Timing starts only after calibration and
extraction jobs finish. Concurrent calibration runtimes are not used as a speed
comparison.

## Reproduce

Install requirements, download the seed curves as in README.md, then run:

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

The two extraction phases can be run separately while calibration is pending:
`--phase extract --detector tls_gp` and `--phase extract --detector bls`.
Reporting waits for complete calibration files. `--phase report` uses saved
blinded detections and measures timings. `--reuse-timings` uses an existing timing
artifact instead of measuring again. An existing extraction with a different
protocol or scientific source fingerprint is rejected, not silently reused.

Read `results/detector_comparison.md` for the measured table and conclusion,
`detector_comparison.json` for the full evidence, and
`detector_paired_injections.parquet` for all paired cases. The dashboard's
**Compare detectors** page reads the JSON without rerunning science.

## What this evidence can establish

The experiment measures which method recovers more of these injected signals at
the recorded false-alarm operating point, its actual held-out false alarms, and
its runtime. The conclusion follows the saved outcomes even if BLS wins or the
methods tie. A stronger raw SDE is not evidence of a better detector because the
scales differ.

The noise fits and injection backgrounds reuse two quiet stars. Distinct random
streams are independent conditional on those fits; they are not thousands of
independent observed stars. The observed sample is small and selected from a
seed list. Quiet catalogue targets can contain unknown signals. Neither this
benchmark nor a confidence value proves that a candidate is a planet or that one
algorithm is better across all stellar populations. Historical H12 results are
kept separately in `docs/ARCHIVE_H12.md` and must not be compared as if the inputs
and search grids were the same.


## Superseded BLS v1 result

The earlier 0/5 and 0/72 BLS acceptance results used the previous
likelihood/SDE-like statistic. They are archived in `docs/ARCHIVE_BLS_V1.md` and
do not describe the current method. Current measured counts and timings belong
in `results/detector_comparison.json` and `docs/RUNTIME.md` after the full paired
experiment completes. Raw SDE values are never evidence of detector superiority.
