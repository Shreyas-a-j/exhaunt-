"""Level-strip helpers and figure (display only, no science)."""
import numpy as np
import pytest

from dashboard import data_access as da

pytest.importorskip("matplotlib")

from dashboard import plots  # noqa: E402


@pytest.fixture(autouse=True)
def fixed_display_fixture(monkeypatch, tmp_path):
    monkeypatch.setattr(da, 'RESULTS_DIR', tmp_path / 'absent')


def stub_curve():
    candidate = da.load_candidates()[0]
    return candidate, da.load_star_curve(candidate)


def test_stub_curve_has_level_strip_and_counts():
    _, curve = stub_curve()
    assert da.has_level_strip(curve)
    counts = da.level_counts(curve)
    stage = curve["stage"]
    assert counts["n_in"] == stage.size == curve["time_in"].size
    assert counts["n_quality"] == int(np.sum(stage == 1)) == int(curve["n_quality"])
    assert counts["n_clipped"] == int(np.sum(stage == 2)) == int(curve["n_clipped"])
    assert counts["n_kept"] == curve["flux_raw"].size
    assert curve["stage"].dtype.kind == "i"


def test_older_npz_without_level_arrays_is_detected():
    _, curve = stub_curve()
    old = {key: value for key, value in curve.items() if key not in da.LEVEL_KEYS}
    assert not da.has_level_strip(old)
    assert not da.has_level_strip({"time_in": curve["time_in"]})
    assert not da.has_level_strip(None)


def test_level_strip_has_four_captioned_panels():
    candidate, curve = stub_curve()
    figure = plots.level_strip_figure(curve, candidate)
    assert len(figure.axes) == 4
    titles = [axis.get_title() for axis in figure.axes]
    assert "Input raw" in titles[0] and "quality" in titles[0]
    assert "Screened raw" in titles[1] and "trend" in titles[1]
    assert "Cleaned" in titles[2]
    assert "Folded" in titles[3]
    assert "x" in [line.get_marker() for line in figure.axes[0].lines]
    assert any(patch.get_label() == "in-transit window"
               for patch in figure.axes[3].patches)


def test_level_counts_fall_back_to_stage_when_scalars_missing():
    _, curve = stub_curve()
    stripped = {key: value for key, value in curve.items()
                if key not in ("n_quality", "n_nan", "n_clipped")}
    counts = da.level_counts(stripped)
    assert counts["n_quality"] == int(np.sum(stripped["stage"] == 1))
    assert counts["n_nan"] == 0
    assert counts["n_clipped"] == int(np.sum(stripped["stage"] == 2))


def test_zero_epoch_folds_and_removed_points_have_distinct_markers():
    candidate, curve = stub_curve()
    candidate = dict(candidate, t0=0.)
    curve = dict(curve, flux_in=curve['flux_in'].copy())
    curve['flux_in'][np.flatnonzero(curve['stage'] == 1)[0]] = np.nan
    figure = plots.level_strip_figure(curve, candidate)
    lines = {line.get_label(): line for line in figure.axes[0].lines}
    assert lines['quality/NaN dropped'].get_marker() != lines['clipped positive outlier'].get_marker()
    assert 'NaN flux (axis baseline)' in lines
    assert any(line.get_label() == 'cleaned' for line in figure.axes[3].lines)
