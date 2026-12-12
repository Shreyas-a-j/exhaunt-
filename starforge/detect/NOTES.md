# Notes — owner C (detection + pair)

Write here when you are blocked on another owner's file or on a contract question.
Do not edit the other owner's file.

## Current handbook correction

- The upstream TLS commit `c064cfbfa72aba070276942394155687e5546188` reports 2.3.0 and supplies the real experimental GP module. A pins that revision. The GP branch now calls `gp.search` on retained raw flux, fits the rotation baseline once per star and reuses it across extraction passes. Explicit GP failures raise; auto fallback restarts the search without mixing scales.
- Search metadata records the installed version/source, raw versus flattened input, effective period range, masks, settings, GP parameters and every uncensored per-pass SDE. Null calibration can therefore retain weak peaks below the candidate cutoff.
- `/tmp/starforge-tls2-venv/bin/python -m pytest tests/detect tests/integration/test_signatures.py -o addopts='-q'`: 45 passed in 2.52 s.
- Direct `gp.search` on the committed fixture: first call 37.3697 s, warm call 0.6522 s; period 4.998853563137634 d, depth 0.0032492863336225633, SDE 46.59570790627177.
- The real pilot with `load_star(..., max_points=5000)` and `search_candidates(..., detector="tls_gp", n_max=3, n_jobs=1)` measured 6.0479 s (KIC 8191672), 1.7286 s (KIC 10002456) and 3.4945 s (KIC 10002462). The known planet had period 3.54854518902809 d. A full-baseline pilot measured 127.96 s and 128.87 s for its first two search passes and was stopped before completing all three stars; it is not a completed validation run.
- These are runtime/recovery pilots, not calibration or accuracy claims. Final nulls must use the same point limit and settings as the reported targets.

## Historical entries (TLS 1.32 gate, superseded by the correction above)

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


### Retained standard BLS comparison path

The BLS adapter remains available. Its grid is now resolved using the observed baseline and shortest tested duration instead of a fixed 2,000 periods. The nearest grid period's accumulated drift is bounded below half the shortest tested transit duration, checked by a regression. The Astropy standard likelihood objective is used and recorded. This avoids attributing an under-resolved baseline's period errors to BLS itself. Detector-specific nulls must be regenerated for this implementation. `python -m pytest tests/detect -o addopts='-q'` passed 19 tests in 7.93 s before the metadata-only implementation identifier addition.

## BLS calibration correction (2026-12-13)

A fixed-noise box-injection amplitude sweep showed the old whole-spectrum
normalisation saturating: depths 0.001, 0.003, 0.01 gave SDE-like 23.2085,
23.0601, 22.9111 while depth SNR increased 44.9014, 136.7081, 458.0317.
Command: Python `_bls_pass` on `t=np.arange(0,80,.0204)`, errors 0.0002,
`default_rng(2026)`, P=5, epoch=.73, duration=.12, range .5–20 days.
The score's scale invariance prevents interpreting it as transit significance.

BLS v2 uses Astropy `objective='snr'`, keeps the period/duration grid unchanged,
and calibrates depth SNR (max across all extraction passes). SDE-like remains a
separate diagnostic, calculated on the SNR spectrum. The legacy `sde_min`
parameter is an extraction depth-SNR cut for BLS, SDE cut for TLS; empirical FAP
is still necessary. Astropy documents depth SNR as a supported objective:
https://docs.astropy.org/en/stable/api/astropy.timeseries.BoxLeastSquaresResults.html

A must rank/calibrate using `detection_statistic`, D must record uncensored
`statistic_top` with its name, and B must label BLS plots as depth SNR. The new
implementation identifier deliberately rejects the former likelihood/SDE nulls.
No new recovery or superiority claim is made before recalibration and held-out
validation. TLS/GP fitting and pair science are unchanged.

The initial unscaled-SNR development pilot was stopped and archived, not used as
a calibration. The quoted photon errors omit residual stellar variability. BLS
v2 therefore inflates errors by max(1, 1.4826*MAD of median-centred flattened flux
divided by quoted error), independently in every extraction pass. This preserves
relative weights and never shrinks photon errors. Sparse transit dips do not
dominate a MAD estimate. The saved periodogram and Candidate.snr both use these
scaled errors; the scale is recorded per pass. Empirical conditional nulls still
account for correlated noise; SNR is not assigned a Gaussian false-alarm rate.
