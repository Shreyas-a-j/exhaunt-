"""Offline smoke test for the validation CLI. OWNER: D."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd

from starforge.validate.run_validation import force_offline, main, parse_args


def test_parse_args_defaults_match_the_documented_options():
    args = parse_args([])
    assert args.out == "results"
    assert args.n_planets == 30
    assert args.n_eb == 15
    assert args.n_quiet == 30
    assert args.n_null == 100
    assert args.n_jobs == 1
    assert args.offline is False
    assert args.detector == "auto"


def test_force_offline_sets_the_flag_on_every_call_and_restores_the_loader(monkeypatch):
    from starforge.data import loader

    calls = []

    def original(*args, **kwargs):
        calls.append(kwargs)
        return "lc"

    monkeypatch.setattr(loader, "load_star", original)
    with force_offline(True):
        assert loader.load_star("A", "kepler") == "lc"
        assert loader.load_star is not original
    assert loader.load_star is original
    assert [call["offline"] for call in calls] == [True]


def test_force_offline_disabled_does_not_patch_the_loader(monkeypatch):
    from starforge.data import loader

    def original(*args, **kwargs):
        return "lc"

    monkeypatch.setattr(loader, "load_star", original)
    with force_offline(False):
        assert loader.load_star is original


def test_cli_offline_passes_offline_true_to_every_loader_call(
        tmp_path, fixture_loader, monkeypatch):
    from starforge.data import loader

    seen = []

    def spy(star_id, mission, **kwargs):
        seen.append(kwargs.get("offline"))
        return fixture_loader(star_id, mission, **kwargs)

    monkeypatch.setattr(loader, "load_star", spy)
    code = main(["--offline", "--detector", "bls", "--out", str(tmp_path / "results"),
                 "--n-planets", "1", "--n-eb", "0", "--n-quiet", "1", "--n-null", "1",
                 "--n-injection-per-cell", "1", "--n-jobs", "1"])
    assert code == 0
    assert seen
    assert all(flag is True for flag in seen)


def test_cli_writes_accuracy_and_null_outputs_offline(tmp_path, fixture_loader):
    out = tmp_path / "results"
    code = main(["--offline", "--detector", "bls", "--out", str(out),
                 "--n-planets", "1", "--n-eb", "1", "--n-quiet", "1", "--n-null", "2",
                 "--n-injection-per-cell", "1", "--n-jobs", "1"])
    assert code == 0
    assert (out / "accuracy.json").exists()
    assert (out / "null_table.parquet").exists()
    assert (out / "injection_recovery.parquet").exists()

    accuracy = json.loads((out / "accuracy.json").read_text())
    assert accuracy["n_planets"] == 1
    assert accuracy["n_eb"] == 1
    assert accuracy["n_quiet"] == 1
    assert set(accuracy["precision_at"]) == {"10", "20"}
    for name in ("recall", "period_accuracy", "eb_rejected", "quiet_false_alarm"):
        metric = accuracy[name]
        assert set(metric) == {"k", "n", "value", "ci"}
        assert len(metric["ci"]) == 2

    null_table = pd.read_parquet(out / "null_table.parquet")
    assert list(null_table.columns) == ["star_id", "mode", "sde_top", "period_top",
                                        "n_candidates", "detector", "statistic_top", "statistic_name"]
    assert len(null_table) <= 2

    recovery = pd.read_parquet(out / "injection_recovery.parquet")
    assert {"period", "depth", "recovered"}.issubset(recovery.columns)


def test_cli_calibrates_after_nulls_groups_injection_missions_and_warns_once(
        tmp_path, fixture_loader, monkeypatch, capsys):
    from starforge import pipeline
    from starforge.contracts import Candidate
    from starforge.validate import metrics, null, truth

    rows = pd.DataFrame([
        dict(star_id="planet", mission="kepler", label="planet", period=5.0,
             duration=0.12),
        dict(star_id="quiet-k2", mission="k2", label="quiet"),
        dict(star_id="quiet-tess", mission="tess", label="quiet"),
    ])
    monkeypatch.setattr(truth, "build_truth_set", lambda **kw: rows)
    events = []

    def process(lc, cfg, null_sde=None):
        if lc.meta.get("null_mode"):
            events.append("null")
            assert null_sde is None
        else:
            events.append("candidate")
            np.testing.assert_array_equal(null_sde, [11.0, 12.0])
        return SimpleNamespace(candidates=[Candidate(lc.star_id, sde=11.0,
                                                    detector="bls")])

    def build_null(ids, mission, pipeline_fn, **kwargs):
        for star in ids:
            lc = fixture_loader(star, mission)
            lc.meta["null_mode"] = "inverted"
            pipeline_fn(lc)
        return pd.DataFrame({"sde_top": [11.0 if mission == "k2" else 12.0]})

    injection_calls = []

    def inject(ids, mission, grid, pipeline_fn, **kwargs):
        injection_calls.append((ids, mission))
        pipeline_fn(fixture_loader(ids[0], mission))
        return pd.DataFrame({"recovered": [False]})

    monkeypatch.setattr(pipeline, "process_star", process)
    monkeypatch.setattr(null, "build_null_table", build_null)
    monkeypatch.setattr(metrics, "injection_recovery", inject)
    assert main(["--offline", "--out", str(tmp_path), "--n-null", "2"]) == 0
    assert events == ["null"] * 2 + ["candidate"] * 5
    assert injection_calls == [(["quiet-k2"], "k2"), (["quiet-tess"], "tess")]
    output = capsys.readouterr().out
    assert output.count(", 1 candidates") == 3
    assert output.count("WARNING: loader stub detected") == 1


def test_gp_mode_keeps_calibration_test_and_real_stress_distinct(tmp_path,monkeypatch,fixture_loader):
    from starforge import pipeline
    from starforge.validate import gp_null,truth,null,metrics
    from starforge.contracts import Candidate
    rows=pd.DataFrame([dict(star_id='planet',mission='kepler',label='planet',period=5.,duration=.1),
                       dict(star_id='quiet',mission='kepler',label='quiet')])
    monkeypatch.setattr(truth,'build_truth_set',lambda **kwargs:rows)
    frame=pd.DataFrame(dict(sde_top=[1.,100.,2.,200.],split=['calibration','test']*2))
    frame.attrs={'experiment':{'interpretation':'conditional simulations'}}
    monkeypatch.setattr(gp_null,'build_gp_null_table',lambda *a,**kw:frame)
    modes=[]
    def stress(ids,mission,fn,mode,**kwargs):
        modes.append(mode)
        return pd.DataFrame(dict(star_id=ids,mode=[mode]*len(ids),sde_top=[4.]*len(ids)))
    monkeypatch.setattr(null,'build_null_table',stress)
    monkeypatch.setattr(pipeline,'process_star',lambda *a,**kw:SimpleNamespace(candidates=[]))
    monkeypatch.setattr(metrics,'injection_recovery',lambda *a,**kw:pd.DataFrame({'recovered':[False]}))
    assert main(['--offline','--detector','tls_gp','--null-mode','gp_parametric',
                 '--n-null','2000','--max-points','5000','--out',str(tmp_path)])==0
    saved=json.loads((tmp_path/'accuracy.json').read_text())
    assert saved['n_null']==2 and saved['n_null_total']==4
    assert saved['calibration']['n_test']==2
    assert modes==['inverted','plain']
    assert (tmp_path/'null_stress.parquet').exists()
