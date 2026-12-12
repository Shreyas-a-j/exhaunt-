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
    assert len(table) == 9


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


def test_saved_run_selection_keeps_candidates_and_accuracy_together(tmp_path, monkeypatch):
    import pytest
    monkeypatch.setattr(da, 'RESULTS_DIR', tmp_path)
    (tmp_path/'run_manifest.json').write_text('{"detector_requested":"tls_gp"}')
    (tmp_path/'candidates.json').write_text('[{"star_id":"gp"}]')
    (tmp_path/'accuracy.json').write_text('{"detector":"tls_gp"}')
    (tmp_path/'bls').mkdir()
    (tmp_path/'bls/candidates.json').write_text('[{"star_id":"box"}]')
    (tmp_path/'bls/accuracy.json').write_text('{"detector":"bls"}')
    (tmp_path/'detector_comparison.json').write_text('{"conclusion":"shared"}')
    assert da.available_runs() == {'TLS + GP':'', 'Standard BLS':'bls'}
    try:
        da.select_run('bls')
        assert da.load_candidates()[0]['star_id'] == 'box'
        assert da.load_accuracy()['detector'] == 'bls'
        assert da.load_detector_comparison()['conclusion'] == 'shared'
        with pytest.raises(ValueError, match='unknown saved run'):
            da.select_run('../outside')
    finally:
        da.select_run('')
    assert da.load_candidates()[0]['star_id'] == 'gp'


def test_switching_saved_run_changes_candidate_source(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setattr(da, 'RESULTS_DIR', tmp_path)
    (tmp_path/'run_manifest.json').write_text('{"detector_requested":"tls_gp"}')
    (tmp_path/'candidates.json').write_text('[{"star_id":"GP source","rank":1,"tier":"candidate"}]')
    (tmp_path/'bls').mkdir()
    (tmp_path/'bls/candidates.json').write_text('[{"star_id":"BLS source","rank":1,"tier":"candidate"}]')
    at = AppTest.from_file(str(Path(app.__file__)), default_timeout=60).run()
    assert not at.exception
    at.sidebar.selectbox[0].set_value('Standard BLS').run()
    assert not at.exception
    assert at.dataframe[0].value.iloc[0]['Star'] == 'BLS source'
    at.sidebar.selectbox[0].set_value('TLS + GP').run()
    assert not at.exception
    assert at.dataframe[0].value.iloc[0]['Star'] == 'GP source'
