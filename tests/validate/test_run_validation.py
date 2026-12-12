"""Offline smoke test for the validation CLI. OWNER: D."""
from __future__ import annotations

import json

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
                                        "n_candidates", "detector"]
    assert len(null_table) <= 2

    recovery = pd.read_parquet(out / "injection_recovery.parquet")
    assert {"period", "depth", "recovered"}.issubset(recovery.columns)
