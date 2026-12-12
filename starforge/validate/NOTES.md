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

## Measured facts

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
- `pip install batman-package` fails to build a wheel on this local Python 3.14. CI pins
  Python 3.11 and installs the pinned package; `inject.py` falls back to a smooth
  trapezoid only when the batman import fails, and records which model it used in
  `meta["injection_model"]`.
- `starforge/validate/seed_truth.csv` rows were selected from the Exoplanet Archive
  `cumulative` and `keplerstellar` tables. The KIC ids were not independently
  cross-checked against MAST in this local session.
