# Exhaunt

**See how a dip in starlight becomes a candidate signal.** Exhaunt runs two
exoplanet-search pipelines—standard BLS and TLS 2.x + GP—and shows the original
measurements, dropped points, cleaning, transit search and validation in graphs.
Built by team NINFINIX for SW-3.

The Python package and CLI retain the internal name `starforge`.

## Start the dashboard

Use Python 3.11 (the CI version), with Git available for the pinned TLS source:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run dashboard/app.py --server.address 127.0.0.1 --server.port 8511
```

Open **http://127.0.0.1:8511**. When real results are available, the app reads them
from `results/`. A fresh clone shows clearly labelled **STUB display fixtures**
until you download data and generate results. Fixtures are never presented as
measured scientific performance.

## Use the product

- **Pipelines:** choose the **TLS 2.x + GP** or **Standard BLS** tab. Run the
  detector, select a star and signal, and inspect every saved preparation stage.
  Full-width charts support pan, zoom, reset and full-screen viewing. An overview
  layout, CSV exports and a print-quality PNG are also available.
- **Leaderboard:** browse and filter stored signals, then inspect a selected
  candidate. A tier is a review aid, not planet confirmation.
- **Candidate quick check:** follow input → screened raw + trend → flattened
  flux → folded transit, with the search spectrum and point-removal counts.
- **Accuracy:** inspect observed benchmark results, intervals and the
  calibration/held-out noise distributions.
- **Compare detectors:** compare recovery, false alarms and warm runtime using
  identical source arrays and injected signals, with separate calibrations.
- **Case study:** inspect the saved paired-period audit and its control trials.

The **Saved run** selector keeps each detector's candidates and validation
separate. Pipeline buttons use the nine cached benchmark stars and the exact
settings recorded in the corresponding null table, including the 5,000-point
limit. Runs execute in the background with a live log. A failed, timed-out or
uncalibrated run leaves the previous saved results available. Successful runs
publish a complete, separate result directory; historical outputs remain intact.
The buttons do not download data, generate new calibration, or rerun the paired
comparison.

## What the two pipelines do

```mermaid
flowchart LR
  A[Public light curve] --> B[Quality and invalid-point screening]
  B --> C[Positive-outlier clipping]
  C --> D[Screened raw flux]
  D --> E[TLS 2.x + GP search]
  D --> F[Wotan flattening]
  F --> G[BLS search]
  G --> H[Protect transits and refit]
  E --> I[Vetting and detector-matched FAP]
  H --> I
  I --> J[Primary candidates and separate few-event signals]
```

**TLS + GP** searches retained raw flux using a fitted correlated-noise baseline
and transit-shaped templates. The exact upstream revision is
`c064cfbfa72aba070276942394155687e5546188`; its installed package version is
**2.3.0**. “TLS 2.0” refers to the upstream 2.x method family. Its GP API is
experimental and an explicit GP request never silently substitutes BLS.

**Standard BLS** searches flattened flux with Astropy BoxLeastSquares, transit-depth SNR
power and a period grid that resolves short transits over the recorded span.
It repeats cleaning/search after protecting detected transit windows. Errors are
inflated by a robust residual-noise floor, preserving relative measurement
weights. Acceptance calibrates this depth SNR; SDE-like remains a diagnostic.
The legacy `--sde-min` option sets the BLS SNR extraction cut (TLS uses SDE).

The orange trend and flattened curve in the GP view are **Wotan display/vetting
products**, not a saved GP prediction. Plots read saved measurements; folding,
binning and chart interaction do not rerun detection or change the ranking.
Dropped quality/invalid samples and clipped bright outliers use distinct markers.
Signals with fewer than three observed events stay outside the primary ranking.

## Measured detector comparison

| Measure | TLS + GP | BLS v2 |
|---|---:|---:|
| Known-planet periods found before acceptance | 5/5 | 5/5 |
| Known-planet periods passing the 1% FAP gate | 5/5 | 5/5 |
| Phase-aligned injected signals passing 1% FAP | 64/72 | 15/72 |
| Held-out simulated noise alarms | 8/1,000 | 6/1,000 |
| Eclipsing binaries rejected | 1/2 | 1/2 |
| Observed quiet-star alarms | 1/2 | 0/2 |
| Median warm runtime per star | 5.343 s | 15.704 s |

Each method uses **1,000 calibration and 1,000 separate test streams**, excluding
all development-pilot IDs. The same 72 injected cases and observed inputs are
used for both methods. BLS v2 calibrates residual-scaled depth SNR; its former
0/5 and 0/72 acceptance results belong to the [historical score](docs/ARCHIVE_BLS_V1.md).

These measurements concern two quiet backgrounds, a fixed injection grid and a
small reference sample capped at 5,000 screened measurements per star. They do
not establish universal detector superiority. Read the counts and uncertainty
intervals in the dashboard and [comparison protocol](docs/DETECTOR_COMPARISON.md).
Matched warm timings are recorded in `results/detector_comparison.json` and
`results/detector_timings.parquet`; older v1 timings do not describe BLS v2.

Confidence means **1 − empirical false-alarm probability**, not the probability
that a planet exists. Wide small-sample intervals and unassessed vetting checks
remain visible. Commands and generation records are in [RUNTIME.md](docs/RUNTIME.md).
Observed-source counts and storage are explained in [DATA.md](docs/DATA.md).

## Generate real results

Download the committed public benchmark once. Subsequent commands stay offline:

```bash
python -c 'from starforge.data.loader import load_star; from starforge.validate.truth import build_truth_set; [load_star(r.star_id,r.mission) for r in build_truth_set(5,2,2,offline=True).itertuples()]'
```

Generate each detector's own calibration. These are substantial science jobs,
separate from the dashboard's run buttons:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m starforge.validate.run_validation \
  --offline --n-planets 5 --n-eb 2 --n-quiet 2 --n-null 2000 \
  --null-mode gp_parametric --max-points 5000 --detector tls_gp \
  --seed 0 --null-trial-offset 48 --n-jobs 4 --out results

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m starforge.validate.run_validation \
  --offline --n-planets 5 --n-eb 2 --n-quiet 2 --n-null 2000 \
  --null-mode gp_parametric --max-points 5000 --detector bls \
  --seed 0 --null-trial-offset 48 --n-jobs 4 --out results/bls
```

Then use the dashboard buttons, or run the same pipelines directly:

```bash
python run_pipeline.py --stars configs/validation_smoke.txt --mission kepler \
  --detector tls_gp --max-points 5000 --offline \
  --null results/null_table.parquet --out results

python run_pipeline.py --stars configs/validation_smoke.txt --mission kepler \
  --detector bls --max-points 5000 --offline \
  --null results/bls/null_table.parquet --out results/bls
```

To reproduce the paired detector experiment after calibration:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m starforge.rank.benchmark --phase all
```

Run timings after other heavy jobs finish. Null streams use distinct seeded draws
conditional on the recorded fitted noise models, not thousands of independent
observed stars. Detector revision/configuration mismatches leave FAP uncalibrated.
Legacy cache entries with missing time metadata stay explicitly unknown; a new
public download preserves the source time format, scale and reference.

## Where results live

| Location | Contents |
|---|---|
| `results/`, `results/bls/` | Initial GP and BLS runs, calibration and accuracy |
| `results/runs/<detector>_<id>/` | Complete runs launched by the dashboard, with logs |
| `results/run_index.json` | Pointer to the latest successfully published run per detector |
| `stars/<slug>.npz` within a run | Input, stage codes, screened/flattened flux, trend and spectrum |
| `run_manifest.json` within a run | Full configuration, time coordinates, hashes, detector and failures |
| `detector_comparison.json` and `.md` | Paired measurements, protocol and limitations |
| `detector_paired_injections.parquet` | Every paired injected case |
| `pair_summary.json` and pair tables | The separate near-equal-period audit |

Generated science data and credentials are ignored by Git. Missing optional
artifacts produce information messages, never fixture measurements mixed into a
real run.

## Optional Adaption stress testing

Adaption proposes synthetic scenario parameters for a separate robustness test.
The local pipeline builds the light curves and measures outcomes with fixed rules;
Adaption never classifies candidates or determines their rankings. See
[the stress-test method and results](docs/ADAPTION_STRESS.md).

Prepare the environment without putting a key in source code or chat:

```bash
if [ ! -f .env ]; then cp configs/adaption.env.example .env; fi
chmod 600 .env
# Edit .env locally to set ADAPTION_API_KEY, then load it:
set -a
source .env
set +a
```

`.env` is ignored by Git. Starting the dashboard does not read this key or call
Adaption. Only an explicitly launched external scenario-generation job uses API
credits. Estimate each job first and cap the total before submitting it. The
ordinary dashboard and both scientific pipelines work without this service.

## Verify the checkout

```bash
python -m compileall -q starforge dashboard run_pipeline.py run_case_study.py
python -m pytest -o addopts='-m "not network" -q'
python -m unittest discover -s .github/tests -p 'test_*.py'
```

Tests use committed offline fixtures. A synthetic smoke test checks the harness;
it is not a substitute for the recorded real-data comparison. No ML or LLM
participates in detection, vetting, ranking or the pair-audit decision.
