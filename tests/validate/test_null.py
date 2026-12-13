"""Offline tests for the inverted null table. OWNER: D."""
from __future__ import annotations

import numpy as np
import pytest

from starforge.contracts import (Candidate, CleanLC, SearchResult, StarResult)
from starforge.validate.null import build_null_table, invert_flux


def _result(lc, candidates):
    clean = CleanLC(lc.star_id, lc.time, lc.flux, lc.flux, lc.flux_err,
                    np.ones_like(lc.flux))
    return StarResult(lc.star_id, clean,
                      SearchResult(candidates, np.array([1.0]), np.array([1.0]), "fake"),
                      candidates)


def _pipeline(lc):
    candidate = Candidate(lc.star_id, period=5.0, t0=1.0, duration=0.1, depth=0.003,
                          snr=10.0, sde=8.5, n_transits=4, detector="fake")
    return _result(lc, [candidate])


def _empty_pipeline(lc):
    return _result(lc, [])


def _broken_pipeline(lc):
    if lc.star_id == "BROKEN":
        raise RuntimeError("simulated load failure")
    return _pipeline(lc)


def test_invert_flux_flips_about_one_without_touching_time_or_errors(
        fixture_loader):
    lc = fixture_loader("KIC 11904151", "kepler", max_points=50)
    inverted = invert_flux(lc)
    assert inverted is not lc
    assert np.allclose(inverted.flux, 2.0 - lc.flux)
    assert np.array_equal(inverted.time, lc.time)
    assert np.array_equal(inverted.flux_err, lc.flux_err)
    assert inverted.meta["null_mode"] == "inverted"
    assert "null_mode" not in lc.meta


def test_null_table_has_the_frozen_columns_and_keeps_the_top_sde(fixture_loader):
    table = build_null_table(["A", "B"], "kepler", _pipeline, n_jobs=1)
    assert list(table.columns) == ["star_id", "mode", "sde_top", "period_top",
                                   "n_candidates", "detector", "statistic_top", "statistic_name"]
    assert len(table) == 2
    assert set(table["mode"]) == {"inverted"}
    assert set(table["sde_top"]) == {8.5}
    assert set(table["period_top"]) == {5.0}
    assert set(table["n_candidates"]) == {1}
    assert set(table["detector"]) == {"fake"}


def test_null_table_uses_zero_when_no_candidate_is_returned(fixture_loader):
    table = build_null_table(["A"], "kepler", _empty_pipeline, n_jobs=1)
    assert table.loc[0, "sde_top"] == 0.0
    assert np.isnan(table.loc[0, "period_top"])
    assert table.loc[0, "n_candidates"] == 0


def test_null_table_supports_plain_mode_for_quiet_stars(fixture_loader):
    table = build_null_table(["A"], "kepler", _pipeline, mode="plain", n_jobs=1)
    assert list(table["mode"]) == ["plain"]
    assert table.loc[0, "sde_top"] == 8.5


def test_null_table_skips_failed_stars_and_unknown_modes(fixture_loader):
    table = build_null_table(["A", "BROKEN"], "kepler", _broken_pipeline, n_jobs=1)
    assert list(table["star_id"]) == ["A"]
    table = build_null_table(["A"], "kepler", _pipeline, mode="bogus", n_jobs=1)
    assert table.empty
    assert list(table.columns) == ["star_id", "mode", "sde_top", "period_top",
                                   "n_candidates", "detector", "statistic_top", "statistic_name"]



def test_null_statistic_is_not_censored_by_candidate_threshold(fixture_loader):
    def below(lc):
        result=_empty_pipeline(lc)
        result.search.meta={'passes':[{'sde':4.2,'period':3.1}]}
        return result
    table=build_null_table(['A'],'kepler',below)
    assert table.iloc[0]['sde_top']==4.2
    assert table.iloc[0]['period_top']==3.1
