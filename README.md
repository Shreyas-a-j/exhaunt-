# StarForge — Exoplanet Signal Hunter

Team NINFINIX · SW-3

StarForge loads public Kepler/K2/TESS photometry, preserves transit dips while
removing trends and positive outliers, searches with TLS or BLS, vets candidates,
and ranks them against an empirical false-alarm sample. The dashboard shows the
input points, dropped samples, trend, cleaned light curve and folded transit.

The paired-period audit fits a correlated-noise model, profiles the period
difference, generates separate calibration/test injection controls, and applies
the fixed decision rule. **Abstain is a valid scientific result.** A likelihood
ratio alone is not a significance or a planet detection.

## Install

Python 3.11 is the CI environment. Install the existing dependency list:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m compileall -q starforge dashboard run_pipeline.py run_case_study.py
python -m pytest -q
python -m unittest discover -s .github/tests -p 'test_*.py'
```

`transitleastsquares==1.32` supplies flattened TLS, not the optional GP detector.
The BLS path is complete and is used in the reproducible real-data commands below.
TLS and BLS SDE scales differ; use nulls generated with the detector that ran.
No ML or LLM calls participate in scientific decisions.

## Layer 1: download, validate, calibrate, display

The first invocation downloads public data into ignored `data/cache/`. Repeating
with `--offline` uses that cache and never substitutes synthetic data on a miss.

```bash
python -c 'from starforge.data.loader import load_star; from starforge.validate.truth import build_truth_set; [load_star(r.star_id,r.mission) for r in build_truth_set(5,2,2,offline=True).itertuples()]'

python -m starforge.validate.run_validation --offline \
  --n-planets 5 --n-eb 2 --n-quiet 2 --n-null 9 \
  --detector bls --seed 0 --out results

python run_pipeline.py --stars configs/validation_smoke.txt \
  --mission kepler --detector bls --offline \
  --null results/null_table.parquet --out results

streamlit run dashboard/app.py
```

The download command uses the committed seed set; validation then reads exactly that cached sample. The sample
contains all three truth labels. Its metrics are a small-sample check, not a
population-wide accuracy estimate. Counts, confidence intervals and detector
provenance are in `results/accuracy.json`. Quiet stars can hide undetected planets.
The committed seed list identifies its archive sources; an online query can
select a different population, so record the run command and seed.

`configs/smoke.txt` remains the five-planet quick run. Its cached measurements and
all extended-run outputs can be reproduced from the commands in `docs/RUNTIME.md`.

Candidate confidence is **1 − empirical false-alarm probability**, with a stored
interval. It is not the probability that a planet exists. When no matching null
sample is available, FAP/confidence remain uncalibrated instead of borrowing a
null distribution from a different detector.

## Layer 2: real paired-period case study

Download the target and the documented same-campaign control once:

```bash
python -c 'from starforge.data.loader import load_star; [load_star(s,"k2",author="EVEREST") for s in ("EPIC 212700926","EPIC 212700823")]'

python run_case_study.py --star "EPIC 212700926" --mission k2 \
  --author EVEREST --detector bls --offline \
  --control-stars configs/case_quiet.txt --n-null 200 --n-alt 100 \
  --n-jobs 4 --resume --out results
```

The broad search runs first. If it does not recover two distinct near-equal-period
signals, the CLI records a retry restricted to the original case-study window,
9.3–9.7 days. Two detections of the same transit phase do not form a pair.
Reported periods, depths, likelihoods and controls come from the code, not from
literature values supplied as detections.

The control list names a K2 Campaign 17 EVEREST star with no entry in the archive's
K2 planet/candidate table when checked. That catalogue condition does not prove
absence of a planet. EVEREST's published `FRAW_ERR` is used when corrected-flux
errors are wholly missing, and its provenance is recorded.

Calibration is bounded by the requested trial counts and writes atomic checkpoints
at each batch. `--resume` validates the target, data fingerprint, fitting settings,
control list and trial configuration before continuing. Workers receive the
explicit offline/author policy. `--controls results/pair_controls.parquet` reuses a
matching completed calibration instead of recomputing it. A missing target,
missing controls, lost signal, insufficient null sample or weak empirical power
produces an explicit abstention; missing inputs do not become a positive verdict.

The summary includes a conditional Fisher timing proxy and the required timing
precision under independent-event assumptions. Empirical held-out injections,
rather than that proxy, determine the final verdict. No claim of planet identity,
co-orbital dynamics, masses or stability follows from this audit.

## Dashboard acceptance

The dashboard reads only stored result files; folding/binning are display operations.

- **Leaderboard:** rank, tier, period, depth in ppm, duration, SNR, SDE, detector,
  confidence interval, transit count and raised flags.
- **Candidate quick check:** input raw with quality/NaN drops and positive outliers
  marked distinctly; screened raw with trend; cleaned flux; binned folded transit
  with its window shaded. Captions give the actual removal counts.
- **Accuracy:** every metric has `k`, `n`, `value`, and a Clopper–Pearson interval.
- **Case study:** verdict including abstention, power check, period-difference
  profile, null/alternative controls and photometry's limits.

NaN-flux drops with known times are marked on the input panel's axis baseline,
not assigned invented flux values. Older star files without level-strip arrays
use the three-panel view. Missing/corrupt optional files yield information messages.
When no real run exists, committed display fixtures are visibly labelled **STUB**.
Partial real results never silently borrow fixture accuracy or case-study values.

## Outputs

| File under `results/` | Contents |
|---|---|
| `candidates.json` | Vetted/ranked candidates with FAP and confidence intervals |
| `stars/<slug>.npz` | Raw, trend, cleaned flux, periodogram, input arrays and stage/drop counts |
| `run_manifest.json` | Actual detector, per-star null count, failures and measured runtime |
| `accuracy.json` | Truth counts, null threshold and metrics with intervals |
| `null_table.parquet` | Empirical Layer 1 null searches and detector provenance |
| `injection_recovery.parquet` | Layer 1 injected parameters and measured recovery |
| `pair_summary.json` | Pair inputs, noise fit, timing proxy, calibration counts and verdict |
| `pair_profile.parquet` | Actual zero-offset null and nuisance-refined likelihood profile |
| `pair_controls.parquet` | Calibration/test null and alternative trials with checkpoint metadata |

Real data and generated results are ignored by Git. No private manuscripts, emails,
credentials or unpublished data belong in this repository.

## Development and delivery

Contracts in `starforge/contracts.py` remain frozen and signature-tested. A owns
integration/ranking/decisions/docs; B data/dashboard; C search/noise/joint fitting;
D vetting/validation. Keep owner changes in separate branches/PRs. The integrator
can submit an owner-prefixed branch, whose path guard still permits only that
owner's files; the ownership table is read from the base commit.

All changes go through PRs with green ownership and offline-test checks. Demo from
a tested commit or the `known-good-h12` tag; see `docs/DEMO.md` and
`docs/RUNTIME.md` for the measured run record and limitations.
