# Notes — owner C (detection + pair)

Write here when you are blocked on another owner's file or on a contract question.
Do not edit the other owner's file.

## Entries

| Hour | Need | Owner asked | Status |
|---|---|---|---|
| H5 | `clean_lightcurve` was B's stub (`protect` ignored, trend = 1) | B | Resolved: B's wotan cleaner is merged (#4); the numbers below were re-measured on it. `pair_lambda` wraps dict/tuple descriptors so their transits stay protected. |
| H5 | Pair calibration table (null + alt rows) for `lam` | D | Waiting. `lam` is a likelihood ratio, **not** a p-value; the threshold must come from D's injections. |

## Measured facts

All numbers below were printed by the commands shown, on Windows, Python 3.13.15,
in a clean venv, on `fixtures/synthetic_lc.npz` (one planet, P = 5.0 d, 3500 points)
and `fixtures/synthetic_pair.npz` (P1 = 9.4883, P2 = 9.4835, dP = 0.0048 d).

### `fit_noise` — celerite2 0.3.3, Matern-3/2

`celerite2` 0.3.3 has no `JitterTerm` (that is celerite v1); the jitter is added to
the diagonal through `yerr`, and the log-determinant is `gp._log_det` (no public
`log_determinant`). Both are handled in `noise.py` with a measured fallback.

On the pair fixture, `fit_noise(pair_clean, masks, "matern32")`:

- masked fit (2 transit windows): `fit_n=3395`, `logdet=-59291.227`,
  `sigma=1.838e-04`, `rho=1.004 d`, `jitter=4.463e-07`, `loglike_fit=24567.85`
- same curve with `masks=[]`: `fit_n=3500`, `logdet=-57650.551`,
  `sigma=3.367e-04`, `rho=0.110 d`, `jitter=2.243e-06`, `loglike_fit=24204.36`

The in-transit points pull the correlation length from **1.0 d to 0.11 d** and the
amplitude up by ~80 %: masking changes the noise model, so it is not cosmetic.

`solve(v)` on all 3500 points: **0.16–0.35 ms** across runs (printed per fit; a
solve per template per grid point is what sets the pair runtime).

### `make_template` — exposure integration

Fixture cadence, P = 5.0, t0 = 1.2, duration = 0.12 d:

- `exposure_days=0.0204` (29.4 min): 102 nonzero samples, **59 partial** (0.05 < s < 0.95)
- `exposure_days=0.0`: 88 nonzero samples, 51 partial

`supersample_factor=7` is rejected by batman when `exp_time=0`, so the code uses 1
in that case (unit-tested both ways).

### Joint-fit completion audit

The earlier pair-likelihood table has been removed: it was produced before a
covariance-weighting bug was corrected and must not support a scientific claim.
The corrected normal equations use X.T @ C^-1 @ X and X.T @ C^-1 @ y, rather than
applying C^-1 twice to template/depth terms. An independent dense, nonuniform,
correlated-covariance regression verifies depths and their covariance.

`profile_dP` now searches a data-derived nuisance-period range covering transit
drift from coarse detector seeds, and refines the period and both epochs with
bounded Powell optimisation at every offset, including zero. Template/inverse
solves are reused within the grid. Even-sized requested grids explicitly include
the actual zero-offset reference. The cleaning-window setting is forwarded to
control fits. Public contracts and dependencies are unchanged.

Measured synthetic regression command:

```sh
/tmp/sf-venv/bin/python -m pytest tests/pair/test_joint.py -k 'coarse or gls_matches' -q -s
```

Printed common-profile loglike 24818.08645506319 versus 24817.955685903988 for the
true fixed templates; both tests passed. This is a numerical regression on the
committed synthetic fixture, not a target-system result. The real target profile
and its independent injection controls are written by `run_case_study.py`.
