import numpy as np
import pytest

from dashboard import data_access as da


@pytest.fixture(autouse=True)
def _force_stub_results(monkeypatch, tmp_path):
    """These tests describe the committed fixtures, not a local results/ run."""
    monkeypatch.setattr(da, "RESULTS_DIR", tmp_path / "no-results")


def test_stub_results_load_and_cover_every_tier():
    candidates = da.load_candidates()
    assert len(candidates) >= 3
    tiers = {c["tier"] for c in candidates}
    assert {"candidate", "warning", "likely_fp"} <= tiers


def test_every_candidate_has_a_star_curve():
    for candidate in da.load_candidates():
        curve = da.load_star_curve(candidate)
        assert curve is not None, candidate["star_id"]
        for key in ("time", "flux_raw", "flux_flat", "trend", "flux_err",
                    "periods", "power"):
            assert key in curve, f"{candidate['star_id']}: missing {key}"
            assert curve[key].ndim == 1
        assert curve["time"].size == curve["flux_raw"].size == curve["flux_flat"].size


def test_fold_and_bins_are_display_ready():
    candidate = da.load_candidates()[0]
    curve = da.load_star_curve(candidate)
    phase, folded = da.fold(curve["time"], curve["flux_flat"],
                            candidate["period"], candidate["t0"])
    assert phase.size == curve["time"].size
    assert np.min(phase) >= -0.5 and np.max(phase) < 0.5
    assert np.all(np.diff(phase) >= 0)

    centres, mean, err, count = da.bin_folded(phase, folded, n_bins=70)
    assert centres.size == mean.size == err.size == count.size == 70
    assert int(count.sum()) == phase.size
    assert np.isfinite(mean).any()
    # the injected transit is near phase zero
    near_zero = np.abs(centres) < 0.02
    assert np.nanmin(mean[near_zero]) < np.nanmedian(mean)

    empty_phase, empty_flux = da.fold(curve["time"], curve["flux_flat"], 0.0, None)
    assert empty_phase.size == 0 and empty_flux.size == 0


def test_confidence_interval_uses_stored_fap_bounds():
    candidate = {"fap_lo": 0.01, "fap_hi": 0.05}
    lo, hi = da.confidence_interval(candidate)
    assert lo == 0.95 and hi == 0.99
    lo, hi = da.confidence_interval({})
    assert np.isnan(lo) and np.isnan(hi)
