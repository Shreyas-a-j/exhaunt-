"""Light-curve loader. OWNER: B.

Downloads Kepler/K2/TESS light curves with lightkurve, cleans the sample axis
(flagged/NaN rows), normalises by the median, and caches the raw arrays so an
offline run is a file read.

The level-strip arrays are stashed in ``meta`` for ``run_pipeline._stage_codes``:
``input_time``/``input_flux`` (rows before any drop, sorted) and the boolean
``keep_quality_nan`` over those rows.
"""
from __future__ import annotations

import time as _time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..contracts import LightCurve, slugify

# mission key -> lightkurve mission name
_MISSIONS = {"kepler": "Kepler", "k2": "K2", "tess": "TESS"}

_TIME_DEFAULTS = dict(time_format="unknown", time_scale="unknown", time_reference_jd=np.nan,
                      time_unit="day", time_metadata_source="legacy_cache_unknown")


def _time_coordinates(time):
    """Preserve the actual Astropy time format/scale and its additive JD reference."""
    values = np.asarray(time.value, float)
    jd = np.asarray(time.to_value("jd"), float)
    finite = np.isfinite(values) & np.isfinite(jd)
    if not finite.any():
        return dict(_TIME_DEFAULTS)
    offsets = jd[finite] - values[finite]
    if not np.allclose(offsets, offsets[0], rtol=0, atol=1e-8):
        raise ValueError("light curve time values are not an additive day-based coordinate")
    return dict(time_format=str(time.format), time_scale=str(time.scale),
                time_reference_jd=float(np.median(offsets)), time_unit="day",
                time_metadata_source="astropy.Time from downloaded product")


_CACHE_KEYS = ("time", "flux", "flux_err", "quality", "star_id", "mission",
               "author", "product", "cadence_days", "download_date")


def _cache_path(cache_dir, star_id, mission, author):
    return Path(cache_dir) / f"{slugify(star_id)}_{mission}_{(author or 'default').lower()}.npz"


def _download(star_id, mission, author):
    """The only lightkurve-specific code. Returns the raw arrays and product meta.

    Kepler/K2/TESS search results are stitched across quarters/sectors; lightkurve's
    default flux column is PDCSAP. Keeping the API here means a version change is a
    one-place fix.
    """
    import lightkurve as lk

    search = lk.search_lightcurve(star_id, mission=_MISSIONS[mission],
                                  cadence="long", author=author)
    if len(search) == 0:
        raise FileNotFoundError(
            f"lightkurve found no {mission} long-cadence light curve for {star_id!r} "
            f"(author={author!r})."
        )
    collection = search.download_all(quality_bitmask="none")
    error_source = "flux_err"
    for part in collection:
        # EVEREST publishes FRAW_ERR but Lightkurve's corrected flux_err is NaN.
        if not np.any(np.isfinite(part.flux_err)) and "fraw_err" in part.colnames:
            part.flux_err = part["fraw_err"]
            error_source = "FRAW_ERR"
    lc = collection.stitch()

    time = np.asarray(lc.time.value, dtype=float)
    flux = np.asarray(lc.flux.value, dtype=float)
    flux_err = np.asarray(lc.flux_err.value, dtype=float)
    quality = np.asarray(getattr(lc, "quality", np.zeros(time.size)), dtype=float)
    product = str(lc.meta.get("FLUX_ORIGIN", lc.meta.get("PRODUCT", "FLUX")))
    finite = np.isfinite(time)
    cadence = float(np.median(np.diff(time[finite]))) if finite.sum() > 1 else float("nan")
    return {
        "time": time,
        "flux": flux,
        "flux_err": flux_err,
        "quality": quality,
        "star_id": star_id,
        "mission": mission,
        "author": author or "default",
        "product": product,
        "cadence_days": cadence,
        "download_date": datetime.now(timezone.utc).date().isoformat(),
        "flux_err_source": error_source,
        **_time_coordinates(lc.time),
    }


def _scalar(value, default=""):
    if value is None:
        return default
    array = np.asarray(value)
    return array.item() if array.ndim == 0 else default


def load_star(star_id, mission, cache_dir="data/cache", author=None, offline=False,
              max_points=None) -> LightCurve:
    """Load one star from the cache, downloading once when it is absent.

    offline=True never touches the network; a missing cache raises FileNotFoundError.
    max_points keeps the first N cleaned rows (and the input rows up to their last time).
    """
    mission = str(mission).strip().lower()
    if mission not in _MISSIONS:
        raise ValueError(f"unknown mission {mission!r}; expected one of {sorted(_MISSIONS)}")
    path = _cache_path(cache_dir, star_id, mission, author)

    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            payload = {key: data[key] for key in data.files}
        cached = True
    else:
        if offline:
            raise FileNotFoundError(
                f"no cached light curve at {path} and offline=True. "
                f"Call load_star({star_id!r}, {mission!r}, author={author!r}) once "
                f"without offline=True (or run without --offline) to download it."
            )
        started = _time.perf_counter()
        payload = _download(star_id, mission, author)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **{key: payload[key] for key in _CACHE_KEYS},
                            flux_err_source=payload.get("flux_err_source", "flux_err"),
                            **{key: payload.get(key, value) for key, value in _TIME_DEFAULTS.items()})
        seconds = _time.perf_counter() - started
        print(f"[download] {star_id} ({mission}): "
              f"{np.asarray(payload['time']).size} rows in {seconds:.1f}s -> {path}")
        cached = False

    time_raw = np.asarray(payload["time"], dtype=float)
    flux_raw = np.asarray(payload["flux"], dtype=float)
    err_raw = np.asarray(payload["flux_err"], dtype=float)
    quality = np.asarray(payload.get("quality", np.zeros(time_raw.size)), dtype=float)

    order = np.argsort(time_raw)
    time_raw, flux_raw, err_raw, quality = (
        a[order] for a in (time_raw, flux_raw, err_raw, quality)
    )

    finite = (np.isfinite(time_raw) & np.isfinite(flux_raw)
              & np.isfinite(err_raw) & (err_raw > 0))
    nan_bad = ~finite
    quality_bad = (quality != 0) & finite
    keep = finite & ~quality_bad
    n_quality, n_nan = int(quality_bad.sum()), int(nan_bad.sum())
    if not keep.any():
        raise ValueError(f"no usable points for {star_id!r} ({mission}) after dropping "
                         f"flagged/NaN rows")

    median = float(np.median(flux_raw[keep]))
    if not np.isfinite(median) or median <= 0:
        raise ValueError(f"cannot normalise {star_id!r}: median flux {median!r}")

    time = time_raw[keep]
    flux = flux_raw[keep] / median
    flux_err = err_raw[keep] / median
    input_time = time_raw.copy()
    input_flux = flux_raw / median
    keep_quality_nan = keep

    if max_points is not None:
        n_keep = max(int(max_points), 0)
        time, flux, flux_err = time[:n_keep], flux[:n_keep], flux_err[:n_keep]
        if time.size:
            in_window = input_time <= time[-1]
        else:
            in_window = np.zeros(input_time.size, dtype=bool)
        input_time = input_time[in_window]
        input_flux = input_flux[in_window]
        keep_quality_nan = keep_quality_nan[in_window]
        n_quality = int(quality_bad[in_window].sum())
        n_nan = int(nan_bad[in_window].sum())

    cadence = float(np.median(np.diff(time))) if time.size > 1 else float("nan")
    meta = {
        "product": _scalar(payload.get("product"), "PDCSAP_FLUX"),
        "author": _scalar(payload.get("author"), author or "default"),
        "cadence_days": float(_scalar(payload.get("cadence_days"), cadence)),
        "download_date": _scalar(payload.get("download_date"), "unknown"),
        "n_removed": {"quality": n_quality, "nan": n_nan},
        "input_time": input_time,
        "input_flux": input_flux,
        "keep_quality_nan": keep_quality_nan,
        "cached": cached,
        "flux_err_source": _scalar(payload.get("flux_err_source"), "flux_err"),
        **{key: _scalar(payload.get(key), value) for key, value in _TIME_DEFAULTS.items()},
    }
    return LightCurve(star_id=star_id, mission=mission, time=time, flux=flux,
                      flux_err=flux_err, meta=meta)
