"""Missing-file behaviour of the dashboard data helpers (no Streamlit needed)."""
import json
import numpy as np

import pytest

from dashboard import data_access as da


@pytest.fixture
def results_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(da, "RESULTS_DIR", tmp_path)
    return tmp_path


def test_empty_results_fall_back_to_the_stub(results_dir):
    assert da.results_dir() == da.STUB_DIR
    assert da.is_stub()
    assert len(da.load_candidates()) >= 3


def test_missing_and_broken_json_never_raise(results_dir):
    # make results/ the source so a missing file is really missing
    (results_dir / "candidates.json").write_text(json.dumps([]))
    assert da.load_json("accuracy.json") is None
    assert da.load_json("accuracy.json", default={}) == {}
    (results_dir / "pair_summary.json").write_text("{not json")
    assert da.load_pair_summary() is None
    assert da.load_accuracy() is None


def test_missing_star_curve_returns_none(results_dir):
    # candidates.json makes results/ the source, but results/stars/ is absent
    (results_dir / "candidates.json").write_text(json.dumps(
        [{"star_id": "KIC 11904151", "period": 5.0, "t0": 1.2}]
    ))
    assert not da.is_stub()
    assert da.load_star_curve(da.load_candidates()[0]) is None


def test_missing_optional_table_returns_none(results_dir):
    (results_dir / "candidates.json").write_text(json.dumps([]))
    assert da.load_table("pair_profile.parquet") is None


def test_partial_real_results_do_not_show_stub_accuracy(results_dir):
    (results_dir / 'accuracy.json').write_text('{"n_planets": 5}')
    assert not da.is_stub()
    assert da.load_candidates() == []
    assert da.load_accuracy()['n_planets'] == 5


def test_corrupt_and_incomplete_star_files_return_none(results_dir):
    (results_dir / 'candidates.json').write_text('[]')
    stars = results_dir / 'stars'
    stars.mkdir()
    path = stars / 'a.npz'
    path.write_bytes(b'not an npz')
    assert da.load_star_curve({'star_id': 'A'}) is None
    np.savez(path, time=[1., 2.], flux_raw=[1.])
    assert da.load_star_curve({'star_id': 'A'}) is None


def test_depth_column_uses_fraction_to_ppm_conversion():
    from dashboard.app import _leaderboard_table
    assert _leaderboard_table([{'depth': .003}]).iloc[0]['Depth (ppm)'] == '3000'


def test_few_event_artifact_is_separate_from_primary(results_dir):
    (results_dir/'candidates.json').write_text('[{"star_id":"primary","n_transits":5}]')
    (results_dir/'few_event_candidates.json').write_text('[{"star_id":"few","n_transits":2,"rank":0}]')
    assert [row['star_id'] for row in da.load_candidates()]==['primary']
    assert [row['star_id'] for row in da.load_few_event_candidates()]==['few']
