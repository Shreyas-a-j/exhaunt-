import pytest

pytest.importorskip("matplotlib")

from dashboard import data_access as da  # noqa: E402
from dashboard import plots  # noqa: E402


@pytest.fixture(autouse=True)
def committed_display_fixture(monkeypatch, tmp_path):
    monkeypatch.setattr(da, "RESULTS_DIR", tmp_path / "absent")


def test_three_panel_figure_has_the_quick_check_panels():
    candidate = da.load_candidates()[0]
    curve = da.load_star_curve(candidate)
    figure = plots.three_panel_figure(curve, candidate)
    assert len(figure.axes) == 3
    assert [axis.get_title() for axis in figure.axes] == [
        "Raw flux + fitted trend",
        "Cleaned flux (flattened)",
        "Folded transit (binned)",
    ]
    assert figure.axes[0].lines
    assert figure.axes[2].lines
    assert any(patch.get_label() == "in-transit window" for patch in figure.axes[2].patches)


def test_periodogram_and_missing_tables_do_not_raise():
    candidate = da.load_candidates()[0]
    curve = da.load_star_curve(candidate)
    assert plots.periodogram_figure(curve, candidate).axes
    assert plots.profile_figure(None, None).axes
    assert plots.controls_figure(None, None).axes
