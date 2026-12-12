import json

import numpy as np
import pandas as pd
import pytest

from run_pipeline import run


def test_calibration_uses_the_detector_that_actually_ran(tmp_path, stub_loader, monkeypatch):
    from types import SimpleNamespace
    from starforge.contracts import Candidate, CleanLC, SearchResult
    import run_pipeline as cli

    def process(lc, cfg, null_sde=None):
        clean = CleanLC(lc.star_id, lc.time, lc.flux, lc.flux, lc.flux_err,
                        np.ones_like(lc.time))
        cand = Candidate(lc.star_id, period=5., t0=1., duration=.1, sde=20., snr=20., detector="bls", n_transits=4)
        return SimpleNamespace(clean=clean, search=SearchResult([cand], np.array([5.]),
                               np.array([20.]), 'bls'), candidates=[cand])

    monkeypatch.setattr(cli, 'process_star', process)
    null = tmp_path / 'null.parquet'
    from dataclasses import asdict
    import importlib.metadata
    from starforge.contracts import Config
    from starforge.detect.search import BLS_IMPLEMENTATION
    frame = pd.DataFrame({'sde_top': [1000., 2000., 900., 900.],
                          'statistic_top': [1000., 2000., 1., 2.],
                          'detector': ['tls', 'tls', 'bls', 'bls']})
    frame.attrs['experiment'] = dict(config=asdict(Config(detector='bls')),
        detector_version=importlib.metadata.version('astropy'), detector_source={},
        detector_implementation=BLS_IMPLEMENTATION, calibration_statistic='bls_residual_scaled_depth_snr', mission='kepler')
    frame.to_parquet(null)
    result = run(['A'], out=tmp_path / 'out', detector='auto', offline=True,
                 null_path=null, verbose=False)
    assert result['candidates'][0].confidence == pytest.approx(2/3)
    assert result['manifest']['stars'][0]['null_rows'] == 2


def test_cli_returns_failure_when_no_star_can_be_loaded(tmp_path, monkeypatch):
    from starforge.data import loader
    from run_pipeline import main
    stars = tmp_path / 'stars.txt'
    stars.write_text('missing\n')

    def missing(*a, **kw):
        raise FileNotFoundError('missing cache')

    monkeypatch.setattr(loader, 'load_star', missing)
    assert main(['--stars', str(stars), '--offline', '--out', str(tmp_path / 'out')]) == 1


def test_cli_run_writes_the_dashboard_contract(tmp_path, stub_loader):
    out = tmp_path / "results"

    run(["KIC 11904151", "KIC 6922244"], mission="kepler", out=out,
        detector="auto", offline=True, verbose=False)

    candidates = json.loads((out / "candidates.json").read_text())
    assert len(candidates) >= 1
    assert all("rank" in candidate and "flags" in candidate for candidate in candidates)
    assert [c["rank"] for c in candidates] == list(range(1, len(candidates) + 1))

    manifest = json.loads((out / "run_manifest.json").read_text())
    assert manifest["n_stars_requested"] == 2
    assert len(manifest["stars"]) == 2

    for star in manifest["stars"]:
        path = out / star["npz"]
        assert path.exists()
        data = np.load(path)
        assert data["time"].size == data["flux_raw"].size == data["flux_flat"].size
        assert data["periods"].size == data["power"].size > 0


def test_bls_legacy_sde_null_is_rejected(tmp_path):
    from dataclasses import asdict
    import importlib.metadata
    from run_pipeline import load_null_sde
    from starforge.contracts import Config
    from starforge.detect.search import BLS_IMPLEMENTATION
    cfg = Config(detector='bls')
    table = pd.DataFrame(dict(sde_top=[10.], detector=['bls']))
    table.attrs['experiment'] = dict(config=asdict(cfg),
        detector_source={}, detector_version=importlib.metadata.version('astropy'),
        detector_implementation=BLS_IMPLEMENTATION)
    path = tmp_path/'legacy.parquet'
    table.to_parquet(path)
    assert load_null_sde(path, 'bls', cfg) == []
    table['statistic_top'] = [30.]
    table.attrs['experiment']['calibration_statistic'] = 'bls_residual_scaled_depth_snr'
    table.to_parquet(path)
    assert load_null_sde(path, 'bls', cfg) == [30.]
    table.attrs['experiment']['calibration_statistic'] = 'wrong'
    table.to_parquet(path)
    assert load_null_sde(path, 'bls', cfg) == []
