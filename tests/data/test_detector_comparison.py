import json
from pathlib import Path

from dashboard import app, data_access as da


def test_comparison_artifact_alone_prevents_fixture_mixing(tmp_path, monkeypatch):
    monkeypatch.setattr(da, 'RESULTS_DIR', tmp_path)
    (tmp_path / 'detector_comparison.json').write_text('{"conclusion":"measured"}')
    assert da.results_dir() == tmp_path
    assert da.load_candidates() == []
    assert da.load_detector_comparison()['conclusion'] == 'measured'
    (tmp_path / 'detector_comparison.json').write_text('broken')
    assert da.load_detector_comparison() is None


def test_comparison_table_preserves_counts_and_unknown_values():
    data = {'methods': {'bls': {'recall': {'k': 0, 'n': 5, 'value': 0, 'ci': [0, .52]}}}}
    table = app._comparison_table(data)
    assert '0 / 5 · 0.0%' in table.iloc[0]['Standard BLS']
    assert '— / —' in table.iloc[0]['TLS + GP']
    assert len(table) == 7


def test_comparison_page_handles_missing_and_saved_results(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setattr(da, 'RESULTS_DIR', tmp_path)
    at = AppTest.from_file(str(Path(app.__file__)), default_timeout=60).run()
    at.sidebar.radio[0].set_value('Compare detectors').run()
    assert not at.exception
    assert any('No completed detector comparison' in item.value for item in at.info)
    comparison = dict(conclusion='BLS recovered more signals in this test.', methods={},
                      paired_injections=dict(n=4,both=1,tls_gp_only=0,bls_only=2,neither=1,exact_mcnemar_p=.5))
    (tmp_path / 'detector_comparison.json').write_text(json.dumps(comparison))
    at.run()
    assert not at.exception
    assert next(m.value for m in at.metric if m.label == 'BLS only') == '2'
    assert any('BLS recovered more signals' in item.value for item in at.markdown)
    assert at.download_button[0].label == 'Download the measured comparison'
