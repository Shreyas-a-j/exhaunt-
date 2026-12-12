"""Ground-truth star sets. OWNER: D.

Online the set comes from the NASA Exoplanet Archive: confirmed Kepler/K2 planets
with 0.5-30 d periods, FALSE POSITIVE KOIs whose stellar-eclipse flag
(``koi_fpflag_ss``) is set, and Kepler targets with no KOI entry. Offline, or on
any query failure, it falls back to the committed ``seed_truth.csv`` in this
folder.

Honesty note: a "quiet" star is a star with no KOI entry, not proof that it has no
planet. Undetected or unvetted planets can hide there, so the quiet false-alarm
rate is an upper bound in that direction.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

LOG = logging.getLogger(__name__)

TRUTH_COLUMNS = ["star_id", "mission", "label", "period", "t0", "depth",
                 "duration", "source"]
LABELS = {"planet", "eclipsing_binary_fp", "quiet"}
SEED_PATH = Path(__file__).with_name("seed_truth.csv")


def _float_or_nan(value) -> float:
    if hasattr(value, "value"):  # astropy Quantity / masked column
        value = value.value
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return number if np.isfinite(number) else float("nan")


def _frame(rows):
    import pandas as pd

    frame = pd.DataFrame(rows, columns=TRUTH_COLUMNS)
    for column in ("period", "t0", "depth", "duration"):
        frame[column] = frame[column].map(_float_or_nan)
    return frame


def _seed_frame():
    import pandas as pd

    frame = pd.read_csv(SEED_PATH)
    missing = [column for column in TRUTH_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"seed_truth.csv is missing {missing}")
    frame = frame[TRUTH_COLUMNS]
    for column in ("period", "t0", "depth", "duration"):
        frame[column] = frame[column].map(_float_or_nan)
    return frame


def _sample(rows, n, rng, stratify=False):
    rows = list(rows)
    n = max(0, int(n))
    if n == 0 or not rows:
        return []
    if n >= len(rows):
        return rows
    if stratify:
        order = np.argsort([_float_or_nan(row["depth"]) for row in rows])
        groups = [group for group in np.array_split(order, n) if group.size]
        picked = [int(rng.choice(group)) for group in groups]
        if len(picked) < n:
            remaining = [index for index in order if index not in set(picked)]
            extra = rng.choice(remaining, size=n - len(picked), replace=False)
            picked.extend(int(index) for index in np.atleast_1d(extra))
        return [rows[index] for index in picked[:n]]
    picked = rng.choice(len(rows), size=n, replace=False)
    return [rows[int(index)] for index in picked]


def _unique_by_star(rows):
    seen = set()
    unique = []
    for row in rows:
        star_id = row["star_id"]
        if star_id in seen:
            continue
        seen.add(star_id)
        unique.append(row)
    return unique


def _online_planets(n_planets, rng):
    from astroquery.ipac.nexsci.nasa_exoplanet_archive import NasaExoplanetArchive

    rows = []
    if n_planets <= 0:
        return rows
    table = NasaExoplanetArchive.query_criteria(
        table="cumulative",
        select="kepid,kepler_name,koi_period,koi_depth,koi_duration,koi_time0bk",
        where=("koi_disposition='CONFIRMED' and koi_period between 0.5 and 30 "
               "and koi_depth is not null and koi_duration is not null "
               "and koi_time0bk is not null"),
    )
    for record in table:
        rows.append({
            "star_id": f"KIC {int(record['kepid'])}",
            "mission": "kepler",
            "label": "planet",
            "period": _float_or_nan(record["koi_period"]),
            "t0": _float_or_nan(record["koi_time0bk"]),
            "depth": _float_or_nan(record["koi_depth"]) / 1.0e6,
            "duration": _float_or_nan(record["koi_duration"]) / 24.0,
            "source": ("NASA Exoplanet Archive cumulative: CONFIRMED "
                       f"{record['kepler_name']}"),
        })
    try:
        k2 = NasaExoplanetArchive.query_criteria(
            table="ps",
            select="hostname,pl_orbper,pl_trandep,pl_trandur,pl_tranmid",
            where=("default_flag=1 and pl_orbper between 0.5 and 30 and "
                   "pl_trandep is not null and pl_trandur is not null and "
                   "pl_tranmid is not null and hostname like 'EPIC%'"),
        )
        for record in k2:
            rows.append({
                "star_id": str(record["hostname"]),
                "mission": "k2",
                "label": "planet",
                "period": _float_or_nan(record["pl_orbper"]),
                "t0": _float_or_nan(record["pl_tranmid"]),
                "depth": _float_or_nan(record["pl_trandep"]) / 100.0,  # ps: percent
                "duration": _float_or_nan(record["pl_trandur"]) / 24.0,
                "source": "NASA Exoplanet Archive ps: CONFIRMED K2 planet",
            })
    except Exception as exc:  # noqa: BLE001 - K2 is an extension, not a blocker
        LOG.warning("K2 planet query failed: %s", exc)
    rows = [row for row in _unique_by_star(rows)
            if np.isfinite(row["period"]) and np.isfinite(row["depth"])
            and np.isfinite(row["duration"])]
    return _sample(rows, n_planets, rng, stratify=True)


def _online_eb(n_eb, rng):
    from astroquery.ipac.nexsci.nasa_exoplanet_archive import NasaExoplanetArchive

    if n_eb <= 0:
        return []
    table = NasaExoplanetArchive.query_criteria(
        table="cumulative",
        select="kepid,koi_period,koi_depth,koi_duration,koi_time0bk",
        where=("koi_disposition='FALSE POSITIVE' and koi_fpflag_ss=1 "
               "and koi_period between 0.5 and 30 and koi_depth is not null "
               "and koi_duration is not null and koi_time0bk is not null"),
    )
    rows = []
    for record in table:
        rows.append({
            "star_id": f"KIC {int(record['kepid'])}",
            "mission": "kepler",
            "label": "eclipsing_binary_fp",
            "period": _float_or_nan(record["koi_period"]),
            "t0": _float_or_nan(record["koi_time0bk"]),
            "depth": _float_or_nan(record["koi_depth"]) / 1.0e6,
            "duration": _float_or_nan(record["koi_duration"]) / 24.0,
            "source": ("NASA Exoplanet Archive cumulative: FALSE POSITIVE, "
                       "koi_fpflag_ss=1"),
        })
    rows = [row for row in _unique_by_star(rows)
            if np.isfinite(row["period"]) and np.isfinite(row["depth"])
            and np.isfinite(row["duration"])]
    return _sample(rows, n_eb, rng)


def _online_quiet(n_quiet, rng):
    from astroquery.ipac.nexsci.nasa_exoplanet_archive import NasaExoplanetArchive

    if n_quiet <= 0:
        return []
    limit = max(50, int(n_quiet) * 20)
    table = NasaExoplanetArchive.query_criteria(
        table="keplerstellar",
        select=f"top {limit} kepid,kepmag",
        where=("kepmag is not null and kepid not in "
               "(select kepid from cumulative)"),
    )
    rows = [{
        "star_id": f"KIC {int(record['kepid'])}",
        "mission": "kepler",
        "label": "quiet",
        "period": float("nan"),
        "t0": float("nan"),
        "depth": float("nan"),
        "duration": float("nan"),
        "source": "NASA Exoplanet Archive keplerstellar: no KOI entry",
    } for record in table]
    return _sample(rows, n_quiet, rng)


def build_truth_set(n_planets=30, n_eb=15, n_quiet=30, seed=0,
                    cache_dir="data/cache", offline=False):
    """Return the labelled truth DataFrame with the frozen columns.

    The online query is cached as CSV under ``cache_dir``. On any failure (or when
    ``offline=True``) the committed seed list is sampled instead; the seed has fewer
    rows than the default request, so the returned frame can be shorter. Quiet
    stars are stars without a KOI entry and may still host undetected planets.
    """
    rng = np.random.default_rng(int(seed))
    n_planets, n_eb, n_quiet = int(n_planets), int(n_eb), int(n_quiet)
    cache_path = (Path(cache_dir) /
                  f"truth_set_p{n_planets}_e{n_eb}_q{n_quiet}_s{int(seed)}.csv")

    if not offline:
        if cache_path.exists():
            try:
                import pandas as pd

                frame = pd.read_csv(cache_path)
                if list(frame.columns) == TRUTH_COLUMNS:
                    return frame
            except Exception as exc:  # noqa: BLE001 - a bad cache is not fatal
                LOG.warning("ignoring truth cache %s: %s", cache_path, exc)
        try:
            planets = _online_planets(n_planets, rng)
            ebs = _online_eb(n_eb, rng)
            quiet = _online_quiet(n_quiet, rng)
            if ((n_planets > 0 and not planets) or (n_eb > 0 and not ebs)
                    or (n_quiet > 0 and not quiet)):
                raise RuntimeError("archive returned no rows for a requested group")
            rows = planets + ebs + quiet
            if rows:
                frame = _frame(rows)
                try:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    frame.to_csv(cache_path, index=False)
                except OSError as exc:  # noqa: PERF203 - cache is optional
                    LOG.warning("could not write truth cache %s: %s", cache_path, exc)
                return frame
        except Exception as exc:  # noqa: BLE001 - offline fallback is the contract
            LOG.warning("truth query failed, using seed_truth.csv: %s", exc)

    seed_frame = _seed_frame()
    rows = []
    for label, count in (("planet", n_planets), ("eclipsing_binary_fp", n_eb),
                         ("quiet", n_quiet)):
        pool = seed_frame[seed_frame["label"] == label].to_dict("records")
        rows.extend(_sample(pool, count, rng, stratify=(label == "planet")))
    return _frame(rows)
