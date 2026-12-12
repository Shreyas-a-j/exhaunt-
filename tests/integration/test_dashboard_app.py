from pathlib import Path

import pytest

pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[2] / "dashboard" / "app.py"


@pytest.fixture(autouse=True)
def committed_display_fixture(monkeypatch, tmp_path):
    from dashboard import data_access
    monkeypatch.setattr(data_access, 'RESULTS_DIR', tmp_path / 'absent')


def test_every_dashboard_page_renders_without_exception():
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception

    for page in ("Candidate quick check", "Accuracy", "Compare detectors", "Case study", "Leaderboard"):
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, f"{page} raised {[str(e) for e in at.exception]}"


def test_quick_check_selects_each_candidate():
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    at.sidebar.radio[0].set_value("Candidate quick check").run()
    assert not at.exception
    selector = at.selectbox[0]
    assert len(selector.options) >= 3
    for option in selector.options:
        selector.set_value(option).run()
        assert not at.exception, f"{option} raised {[str(e) for e in at.exception]}"
