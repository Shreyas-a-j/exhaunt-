"""The level-strip arrays the dashboard needs to show what cleaning changed."""
import numpy as np
from types import SimpleNamespace

from run_pipeline import (
    STAGE_OUTLIER,
    STAGE_QUALITY,
    STAGE_USED,
    _stage_codes,
    run,
)

LEVEL_KEYS = ("time_in", "flux_in", "stage", "n_quality", "n_nan", "n_clipped")


def test_stub_npz_has_level_strip_arrays():
    from pathlib import Path

    for path in sorted((Path(__file__).resolve().parents[2] / "fixtures"
                        / "stub_results" / "stars").glob("*.npz")):
        data = np.load(path)
        for key in LEVEL_KEYS:
            assert key in data.files, f"{path.name}: missing {key}"
        assert data["time_in"].size == data["flux_in"].size == data["stage"].size
        stage = data["stage"].astype(int)
        assert int(np.sum(stage == STAGE_QUALITY)) == int(data["n_quality"])
        assert int(np.sum(stage == STAGE_OUTLIER)) == int(data["n_clipped"])
        assert int(data["n_nan"]) == 0


def test_stage_codes_map_both_masks_onto_the_input():
    lc = SimpleNamespace(
        time=np.array([1.0, 2.0, 3.0, 4.0]),
        flux=np.ones(4),
        meta={
            "input_time": np.arange(5.0),
            "input_flux": np.ones(5),
            # input index 1 was dropped as a bad sample
            "keep_quality_nan": np.array([True, False, True, True, True]),
        },
    )
    clean = SimpleNamespace(
        # over lc.time (the four survivors); position 1 is clipped
        meta={"keep_positive_outliers": np.array([True, False, True, True])}
    )
    stage = _stage_codes(lc, clean)
    assert list(stage) == [STAGE_USED, STAGE_QUALITY, STAGE_OUTLIER,
                           STAGE_USED, STAGE_USED]


def test_stage_codes_degrade_to_all_used_without_masks():
    lc = SimpleNamespace(time=np.arange(3.0), flux=np.ones(3), meta={})
    clean = SimpleNamespace(meta={})
    assert list(_stage_codes(lc, clean)) == [STAGE_USED] * 3


def test_pipeline_writes_the_level_strip(tmp_path, stub_loader):
    run(["KIC 11904151"], mission="kepler", out=tmp_path, offline=True,
        verbose=False)
    data = np.load(tmp_path / "stars" / "kic_11904151.npz")
    for key in ("time", "flux_raw", "flux_flat", "trend", "flux_err",
                "periods", "power") + LEVEL_KEYS:
        assert key in data.files, f"missing {key}"
    stage = data["stage"].astype(int)
    assert data["time_in"].size == stage.size
    # The invariant holds with or without the real loader/cleaner: every input
    # point is used, dropped as quality/NaN, or clipped as a positive outlier.
    assert int(np.sum(stage == STAGE_USED)) == data["time"].size
    assert int(np.sum(stage == STAGE_QUALITY)) == int(data["n_quality"]) + int(data["n_nan"])
    assert int(np.sum(stage == STAGE_OUTLIER)) == int(data["n_clipped"])
