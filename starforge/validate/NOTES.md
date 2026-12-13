# Notes — owner D

Write here when you are blocked on another owner's file or on a contract question.
Do not edit the other owner's file. Keep each entry short:

- **Hour / gate:**
- **Need:**
- **File or interface:**
- **Why it blocks:**
- **Temporary workaround (stub / local patch):**

## Entries

| Hour | Need | Owner asked | Status |
|---|---|---|---|
|  |  |  |  |

## Earlier checks (historical)

- `python -m pytest tests/validate -q` -> 35 passed, 1 deselected (the `network` test).
- `python -m pytest -q` -> 126 passed, 1 skipped (`streamlit` is not installed for B's
  dashboard import test), 2 deselected (network tests).
- `tests/validate/conftest.py` monkeypatches `starforge.data.loader.load_star` to the
  committed fixture, so owner D's tests never need a cache or the network.
- `run_validation --offline` wraps the null table and injection recovery in
  `force_offline`, because `injection_recovery`'s frozen signature has no `offline`
  argument. A test spies on every loader call and asserts `offline=True`.
- `python -m starforge.validate.run_validation --offline --out <tmp> --n-planets 1
  --n-eb 1 --n-quiet 1 --n-null 2 --n-injection-per-cell 1` wrote `accuracy.json`,
  `null_table.parquet` and `injection_recovery.parquet`; pipeline time was 0.00 s per
  star because the loader/detector are still the scaffold stubs.
- NASA Exoplanet Archive field units measured from the TAP result: `koi_depth` is ppm,
  `koi_duration` is hours, `koi_time0bk` is BKJD, and `koi_fpflag_ss` is the stellar-
  eclipse false-positive flag. Astropy returns these as Quantity objects, so
  `truth._float_or_nan` reads `.value` before converting.
- An earlier `pip install batman-package` failed to build on local Python 3.14.
  The current prepared venv imports it successfully; see the Gate G2 check below.
  `inject.py` retains the smooth-trapezoid fallback when the import fails and records
  the selected model in `meta["injection_model"]`.
- `starforge/validate/seed_truth.csv` rows were selected from the Exoplanet Archive
  `cumulative` and `keplerstellar` tables. The KIC ids were not independently
  cross-checked against MAST in this local session.

## Hour 8 / Gate G2 — real artifacts produced

- Environment/cache blocker cleared. Branch `d/validate-fixes` was created from
  `origin/main` (`14acda9`). Before rebasing onto updated main (`3d55085`), the
  following command read the five existing cached
  Kepler light curves offline and wrote readable `results/accuracy.json`,
  `results/null_table.parquet` and `results/injection_recovery.parquet`:

  ```sh
  /tmp/sf-venv/bin/python -m starforge.validate.run_validation \
      --offline --n-planets 5 --n-eb 0 --n-quiet 0 --n-null 5 \
      --detector bls --out results
  ```

- Detector: **BLS**. Measured with `/usr/bin/time -f 'wall_seconds: %e'` around that
  command: **59.29 s** wall. Printed truth-star times: KIC 11904151 **3.35 s**,
  KIC 6922244 **3.60 s**, KIC 8191672 **2.58 s**, KIC 5780885 **3.78 s**,
  KIC 10874614 **3.19 s**. TLS was not benchmarked in this session.
- On the rebased branch, `/tmp/sf-venv/bin/python -m compileall -q starforge dashboard
  run_pipeline.py run_case_study.py` passed. `/tmp/sf-venv/bin/python -m pytest
  tests/vet tests/validate tests/integration/test_signatures.py -q` passed all **83**
  cases in **24.64 s** wall; `/tmp/sf-venv/bin/python -m pytest -q` passed all **187**
  cases in **335.62 s** wall. Exact output: `results/gate_g2_verification.log`.
- The null table has five rows; the injection table has nine. Every accuracy metric,
  including both `precision_at` entries, has `k`, `n`, `value`, `ci`; empty EB/quiet
  groups carry null values/intervals. Exact scientific outputs remain in the ignored
  artifacts and `results/gate_g2_validation.log`.
- With no quiet stars requested, the existing injection fallback uses the cached
  planet hosts. These injections are not a quiet-star sensitivity measurement.
- Environment differs from the handoff: the prepared `/tmp/sf-venv` now contains
  compiled **batman-package 2.5.2**. A direct `inject_transit` check on cached
  KIC 11904151 printed `injection_model: batman_quadratic`; this BLS run uses that
  installed injection backend. It is not reported as a smooth-trapezoid run.
  The check and metric-schema output are in `results/gate_g2_artifact_check.log`.
- NASA `ps.pl_trandep` is percent: convert to fractional depth with `/100.0`.
  `cumulative.koi_depth` remains ppm (`/1.0e6`); both duration fields are hours
  (`/24.0` to days). Source: [NASA PS column definitions](https://exoplanetarchive.ipac.caltech.edu/docs/API_PS_columns.html).
  Offline query doubles exercise these units and reject non-finite EB durations.
- Layer 2 was stubbed on the starting main (`14acda9`). During this work, PR #12
  merged as `8d3bedd` and PR #13 merged as `3d55085`; the final fetch/rebase includes
  both. Layer 2 now has its real implementation on main. This D task did not merge
  either PR or run pair controls; no calibrated pair verdict is claimed.
- Integration blocker resolved by A-owned PR #15 (`4fd1da1`), merged with the
  repository owner's explicit authorization. The integrator's exact `d/` branch
  prefix now selects only D's paths; A, B and C paths remain forbidden on that
  branch. The base-commit ownership table is unchanged. This D branch is rebased
  onto the CI fix, and PR #14 remains unmerged.


## Handbook corrections (TLS-GP calibration)

- Adds seeded GP parametric null trials on the actual quiet-star time/error grids, with the fitted rotation plus slow-noise covariance. These simulations are conditional on the recorded quiet bases; they are not independent observed stars. The full detection pipeline refits its search noise model for every trial.
- Independent random streams alternate calibration/test labels. Checkpoints validate source data fingerprints, detector version, configuration, seed and trial count before resume; all streams and fitted generative parameters are saved.
- The null statistic is the maximum uncensored SDE across extraction passes, including peaks below candidate thresholds. Few-event exclusion does not censor that statistic.
- Thresholds use a conservative order statistic consistent with +1-smoothed FAP and strict exceedance. An unresolved operating point withholds threshold-dependent metrics instead of asserting a 1% result from nine scores.
- Exact-period and harmonic-only recovery are separate, disjoint metrics with intervals. Configuration, null interpretation, threshold reuse and held-out false-alarm evaluation are explicit.
- `/tmp/starforge-tls2-venv/bin/python -m pytest tests/validate -o addopts='-m "not network" -q'`: 48 passed, 1 network test deselected, 20.00 s. Full real calibration output will be recorded after the integrated run.

## BLS depth-SNR calibration, 2026-12-13

Use the C-owned named detector statistic throughout accuracy and null calibration.
BLS v2 nulls add statistic_top/statistic_name; sde_top retains the diagnostic
value at the selected peak. TLS still calibrates SDE and existing matching GP
nulls retain their meaning. BLS checkpoints require the new implementation and
statistic identifiers; old likelihood/SDE checkpoints cannot resume as SNR.
The accuracy output distinguishes period_search_recovery before the FAP gate
from accepted recall, and adds statistic_threshold/statistic_name. sde_threshold
is a documented compatibility alias. The 1% operating point is unchanged.

The final comparison excludes all development-pilot trial IDs 0–47. Both methods
use trial IDs 48–2047 with master seed 0: 1000 calibration and 1000 test streams.
`--null-trial-offset 48` retains only identical already-computed seeded trials
and generates their replacements. The checkpoint records excluded IDs, retained
count, previous experiment and previous checkpoint SHA256. Configuration, source,
seed or statistic changes still reject resume; offset cannot move backwards.
Legacy GP sde_top is exactly its calibrated statistic, so retained GP rows are
lifted into the explicit statistic columns without altering values. The selected
BLS statistic and all injection cases are unchanged by pilot exclusion.
