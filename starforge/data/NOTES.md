# Notes — owner B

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
| H1 | `tests/integration/test_level_strip_schema.py::test_pipeline_writes_the_level_strip` assumes the scaffold loader: it calls `run(..., offline=True)` with no cache, so the real loader writes no npz and the test dies in `np.load`; its last line also requires `stage == 0`, but the real cleaner marks clipped flares as `2`. Update the A-owned test to monkeypatch `starforge.data.loader.load_star` onto `fixtures/synthetic_lc.npz` (or run without `offline=True`) and assert `set(stage) <= {0, 1, 2}` with counts matching. | A | resolved by the merged integration fixture tests |

## Measured facts

Record install results, timings and API field names here when the prompt asks for them
(measured only, with the command).

- `python -c "import lightkurve, wotan; print(lightkurve.__version__, wotan.__version__)"`
  -> lightkurve 2.6.0, wotan 2.1.1 (Python 3.13 venv, Windows).
- `lightkurve.search_lightcurve(target, radius=None, exptime=None, cadence=None,
  mission=('Kepler','K2','TESS'), author=None, ...)`; `SearchResult.download_all()`
  returns a `LightCurveCollection` with `.stitch()`.
- Offline `stitch()` check (`LightCurveCollection([lc1, lc2]).stitch()`) returns a
  `LightCurve` with `time`, `flux`, `quality` and `PRODUCT` preserved (lightkurve 2.6.0).
- Live MAST download not verified here: the network test was started and hung on the
  MAST request for over 15 minutes with no output, then stopped. `pytest.ini` skips
  `@pytest.mark.network`, so no download timing is quoted until it is measured.
- `pytest tests/data/test_loader.py -q` -> 8 passed, 1 network test deselected.
- `pytest tests/data/test_clean.py -q -s` -> 5 passed.
- Depth preservation measured on `fixtures/synthetic_lc.npz`, 7.3 d period,
  2000 ppm injected box, default 1 d window: protected 0.9995, unprotected 1.0018.
  With a 0.2 d window the unprotected trend follows the dip (recovered 0.00039)
  while the protected trend does not (0.00296).

## Completion audit

EVEREST corrected `flux_err` is entirely missing in the observed public C17
product. The loader now uses the product's published `FRAW_ERR` before Lightkurve
normalisation/stitching, records `flux_err_source`, and requests
`quality_bitmask="none"` so input drops can be shown. No uncertainty values are
invented. The real target load printed 2,933 survivors, with 310 quality drops and
40 NaN drops; the control star printed 2,945 survivors. Command:
`load_star("EPIC 212700926", "k2", author="EVEREST")` and the same call for
`EPIC 212700823`, run with the prepared Python environment.

Dashboard completion fixes cover ppm conversion, a valid zero epoch, distinct
quality/outlier markers, NaN-flux positions explicitly on the axis baseline,
partial real-result selection and corrupt/incomplete star files. Offline display
tests isolate committed fixtures from any local generated results.
