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

### `pair_lambda` — `PairConfig()` (41 points, ±0.02 d, spacing 0.001 d)

Measured on the rebased branch, so `clean_lightcurve` is B's real wotan cleaner
(1–3 positive outliers clipped on these synthetic curves; `n` in the table is the
point count after cleaning). Earlier stub-cleaner runs agreed to within a few
percent of `lam`; the null and offset rows below are the current numbers.

| Curve | Inputs | n | lam | dP_hat (d) | signal_lost | runtime_s |
|---|---|---|---|---|---|---|
| pair fixture | P1 = 9.4883, P2 = 9.4835 (true offset) | 3499 | **78.212** | 0.00500 | False | 9.41 |
| pair fixture | P1 = P2 = 9.4883, same phase | 3499 | **0.492** | −0.00400 | True | 6.67 |
| single-planet fixture | P1 = P2 = 5.0, epochs half a period apart | 3497 | **0.000** | 0.00000 | True | 6.73 |
| single-planet fixture | P1 = 5.0, P2 = 5.02 | 3497 | **5263.584** | −0.02000 | False | 6.77 |

Reading of the last row: with P2 = 5.02 the profile midpoint is Pm = 5.01, so the
`dP = 0` reference is a single period at 5.01, which misses the real 5.0-d transits;
the large `lam` is the cost of that miss, not evidence for two planets. The null
control must pair **two signals that share the true period** (as in row 3 and in
`tests/pair/test_joint.py::test_shared_period_lambda_is_smaller_than_offset_lambda`),
not perturb one candidate's period.

`profile_dP` searches Pm on a local grid of ±one period step around the input mean
and T1, T2 on ±one epoch step; it does not refine with scipy. `dP_hat` therefore has
the 0.001 d grid granularity, and `lam` is anchored at the input mean period. This is
the specified local profile, not a global period search.

`lam` is **not calibrated**: it is `2 * (max loglike − loglike at dP = 0)`. The
significance threshold and the power come from D's injection controls, never from a
chi-squared table.
