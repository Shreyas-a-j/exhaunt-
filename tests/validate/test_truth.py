"""Offline tests for the labelled truth set. OWNER: D."""
from __future__ import annotations

import numpy as np
import pytest

from starforge.validate.truth import TRUTH_COLUMNS, build_truth_set


def test_offline_truth_has_the_frozen_columns_and_requested_counts():
    truth = build_truth_set(n_planets=3, n_eb=2, n_quiet=4, seed=1, offline=True,
                            cache_dir="unused")
    assert list(truth.columns) == TRUTH_COLUMNS
    assert len(truth) == 9
    assert int((truth["label"] == "planet").sum()) == 3
    assert int((truth["label"] == "eclipsing_binary_fp").sum()) == 2
    assert int((truth["label"] == "quiet").sum()) == 4
    assert set(truth["label"]) <= {"planet", "eclipsing_binary_fp", "quiet"}
    assert not truth["star_id"].duplicated().any()


def test_offline_planets_and_ebs_have_finite_parameters_and_quiet_stars_do_not():
    truth = build_truth_set(n_planets=5, n_eb=5, n_quiet=5, seed=2, offline=True,
                            cache_dir="unused")
    planets = truth[truth["label"] != "quiet"]
    quiet = truth[truth["label"] == "quiet"]
    for column in ("period", "t0", "depth", "duration"):
        assert np.all(np.isfinite(planets[column]))
        assert np.all(np.isnan(quiet[column]))
    assert np.all(planets["period"] > 0)
    assert np.all(planets["depth"] > 0)


def test_offline_sampling_is_seeded_and_never_duplicates_rows():
    first = build_truth_set(n_planets=3, n_eb=2, n_quiet=2, seed=7, offline=True,
                            cache_dir="unused")
    second = build_truth_set(n_planets=3, n_eb=2, n_quiet=2, seed=7, offline=True,
                             cache_dir="unused")
    assert list(first["star_id"]) == list(second["star_id"])
    big = build_truth_set(n_planets=100, n_eb=100, n_quiet=100, seed=0, offline=True,
                          cache_dir="unused")
    assert len(big) == len(set(big["star_id"]))  # seed has fewer rows than requested


def test_zero_request_returns_an_empty_frame_with_the_schema():
    truth = build_truth_set(n_planets=0, n_eb=0, n_quiet=0, offline=True,
                            cache_dir="unused")
    assert truth.empty
    assert list(truth.columns) == TRUTH_COLUMNS


def test_online_depth_units_and_nonfinite_eb_duration(monkeypatch):
    from astroquery.ipac.nexsci.nasa_exoplanet_archive import NasaExoplanetArchive
    from starforge.validate.truth import _online_eb, _online_planets

    koi = dict(kepid=1, kepler_name="test", koi_period=5.0, koi_time0bk=1.0,
               koi_depth=3000.0, koi_duration=3.0)
    ps = dict(hostname="EPIC 2", pl_orbper=5.0, pl_tranmid=1.0,
              pl_trandep=0.3, pl_trandur=3.0)

    def query(**kwargs):
        if kwargs["table"] == "ps":
            return [ps]
        if "FALSE POSITIVE" in kwargs["where"]:
            return [koi, dict(koi, kepid=3, koi_duration=np.nan)]
        return [koi]

    monkeypatch.setattr(NasaExoplanetArchive, "query_criteria", query)
    planets = _online_planets(2, np.random.default_rng(0))
    assert len(planets) == 2
    assert [row["depth"] for row in planets] == pytest.approx([0.003, 0.003])
    assert [row["duration"] for row in planets] == pytest.approx([0.125, 0.125])
    ebs = _online_eb(2, np.random.default_rng(0))
    assert [row["star_id"] for row in ebs] == ["KIC 1"]


@pytest.mark.network
def test_online_truth_query_returns_labelled_rows():
    truth = build_truth_set(n_planets=2, n_eb=1, n_quiet=1, seed=0, offline=False)
    assert list(truth.columns) == TRUTH_COLUMNS
    assert len(truth) >= 1
    assert set(truth["label"]) <= {"planet", "eclipsing_binary_fp", "quiet"}
