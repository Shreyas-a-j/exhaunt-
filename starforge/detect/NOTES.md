# Notes — owner C (detection + pair)

Write here when you are blocked on another owner's file or on a contract question.
Do not edit the other owner's file.

## Entries

| Hour | Need | Owner asked | Status |
|---|---|---|---|
| H1 | `transitleastsquares` GP module for the `tls_gp` path | A | Not available in the pinned release. No dependency added; `tls_gp` is never advertised or mislabelled. |
| H1 | Python 3.13 local test env needs `distutils` for `batman` | A (FYI) | Resolved locally with `setuptools` in the test venv only; CI pins Python 3.11, where `distutils` is built in. `requirements.txt` unchanged. |

No blocking issue: the TLS fallback decision is **use TLS 1.32**; BLS is implemented
and used only when TLS is unimportable or the caller asks for it.

## Measured facts

All numbers below were printed by the commands shown, on Windows, Python 3.13.15,
in a clean venv created for this work.

### Install gate — `python -m pip install -r requirements.txt`

Installed successfully. Relevant resolved versions:

- `transitleastsquares==1.32` (pure Python wheel)
- `numpy 2.5.5`, `scipy 1.18.1`, `astropy 8.0.3`, `pandas 2.3.3`
- `celerite2 0.3.3`, `batman-package 2.5.3`, `numba 0.68.1`

`transitleastsquares` imports and runs. Two environment notes, both measured:

1. `import transitleastsquares` first failed on Python 3.13 with
   `ModuleNotFoundError: No module named 'distutils'` raised from
   `batman/openmp.py`. `batman 2.5.3` imports the stdlib `distutils`, removed in
   Python 3.12. Installing `setuptools` in the **test venv** restored the shim
   (`import distutils, batman` -> OK). `requirements.txt` was not changed.
   CI uses Python 3.11 (`ci.yml`), which still ships `distutils`, so this is a
   local-Python-3.13 issue, not a pinned-package failure.
2. `from transitleastsquares import gp` -> `ImportError`. TLS 1.32 has **no GP
   module**, so `available_detectors()` is `["tls", "bls"]` and `auto` selects
   `tls`. The code never labels a non-GP run as `tls_gp`; if a development build
   exposes `gp`, a requested `tls_gp` prints that the GP path is not implemented
   and runs `tls` instead.

### `search_candidates` on `fixtures/synthetic_lc.npz` (3500 points)

TLS 1.32, `period_min=0.5`, `period_max=span/3`, `n_transits_min=2`,
`use_threads=1`, `show_progress_bar=False`:

- first call: **41.59 s** (includes numba compilation and the 42-duration cache)
- second call: **40.82 s**
- best period **4.99907 d** (truth 5.0), `T0=1.20802`, `duration=0.12005 d`,
  `SDE=31.99`, `SDE_raw=29.17`, `snr=42.12`, `FAP=8.0e-05`
- result type `transitleastsquaresresults` (dict subclass); measured keys include
  `SDE`, `SDE_raw`, `period`, `period_uncertainty`, `T0`, `duration`, `depth`
  (flux level; measured 0.99673), `snr`, `periods`, `power`.
  There is **no `transit_depth` key**; `_fractional_depth(0.99673) = 0.00327`.

BLS fallback, `astropy.timeseries.BoxLeastSquares.power(period, duration,
objective="snr")` with 2000 periods x 7 durations on the same fixture:

- **0.39 s**; best period 5.00436 d; astropy optimises the duration per period
  and returns per-period `power`, `duration`, `depth`, `depth_err`,
  `transit_time` arrays.

`pytest tests/detect -q` -> 14 passed.
