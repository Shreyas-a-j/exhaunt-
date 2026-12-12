import numpy as np
import pytest

from starforge.contracts import Config
from starforge.pipeline import process_star

from ._fixtures import make_fixture_lc


@pytest.fixture(scope="module")
def result():
    lc = make_fixture_lc("KIC 11904151", "kepler")
    return process_star(lc, Config())


def test_pipeline_runs_offline_on_fixture(result):
    assert result.star_id == "KIC 11904151"
    assert len(result.candidates) >= 1
    assert result.runtime_s >= 0.0
    assert result.search.detector_used in {"tls", "tls_gp", "bls"}


def test_cleaned_arrays_are_aligned(result):
    clean = result.clean
    assert clean.time.shape == clean.flux_raw.shape == clean.flux_flat.shape
    assert clean.time.shape == clean.flux_err.shape == clean.trend.shape
    assert np.all(np.isfinite(clean.flux_flat))
    assert np.all(clean.flux_err > 0)


def test_candidates_are_vetted_and_ranked(result):
    first = result.candidates[0]
    assert first.rank == 1
    assert first.tier in {"candidate", "warning", "likely_fp"}
    assert first.flags.get("harmonic") is not None
    assert all("flag" in entry for entry in first.flags.values())
    assert np.isfinite(first.period) and first.period > 0
    assert np.isfinite(first.depth) and first.depth >= 0
