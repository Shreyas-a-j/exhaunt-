"""Offline tests for the paired-period injection controls. OWNER: D."""
from __future__ import annotations

import numpy as np
import pytest

from starforge.contracts import PairResult
from starforge.validate.pair_controls import (CONTROL_COLUMNS, make_pair_specs,
                                              run_pair_controls)


def test_make_pair_specs_alternates_nulls_alternatives_and_splits():
    specs = make_pair_specs(2, 2, 0.0048, 9.4883, 0.15, 0.14, 0.002, 0.0015, seed=5)
    assert len(specs) == 4
    assert [spec["kind"] for spec in specs] == ["null", "null", "alt", "alt"]
    assert [spec["split"] for spec in specs] == ["calibration", "test",
                                                  "calibration", "test"]
    for spec in specs:
        assert spec["period1"] == pytest.approx(9.4883)
        assert spec["period2"] == pytest.approx(9.4883 - spec["dP"])
        assert spec["dP_true"] == spec["dP"]
        offset = (spec["t02"] - spec["t01"]) / spec["period2"]
        assert offset == pytest.approx(175.0 / 360.0)
        assert spec["depth1"] == pytest.approx(0.002)
        assert spec["depth2"] == pytest.approx(0.0015)
        assert spec["duration1"] == pytest.approx(0.15)
        assert spec["duration2"] == pytest.approx(0.14)
    assert all(spec["dP"] == 0.0 for spec in specs[:2])
    assert all(spec["dP"] == pytest.approx(0.0048) for spec in specs[2:])


def _pair_fn(lc, s1, s2, cfg):
    return PairResult(lam=2.5, dP_hat=0.003, signal_lost=False, runtime_s=0.1)


def test_run_pair_controls_records_the_frozen_columns(fixture_loader):
    specs = make_pair_specs(2, 1, 0.0048, 9.4883, 0.15, 0.14, 0.002, 0.0015, seed=5)
    table = run_pair_controls(["A", "B"], "kepler", specs, _pair_fn, n_jobs=1)
    assert list(table.columns) == CONTROL_COLUMNS
    assert len(table) == 3
    assert set(table["kind"]) == {"null", "alt"}
    assert set(table["split"]) == {"calibration", "test"}
    assert set(table["lam"]) == {2.5}
    assert set(table["dP_hat"]) == {0.003}
    assert not table["signal_lost"].any()
    assert np.all(np.isfinite(table["snr"]))
    assert np.all(table["snr"] > 0.0)


def test_run_pair_controls_skips_a_failed_spec_without_stopping(fixture_loader):
    specs = make_pair_specs(1, 1, 0.0048, 9.4883, 0.15, 0.14, 0.002, 0.0015, seed=1)

    def pair_fn(lc, s1, s2, cfg):
        if s2.period < s1.period:
            raise RuntimeError("simulated alternative failure")
        return PairResult(lam=1.0, dP_hat=0.0, signal_lost=False)

    table = run_pair_controls(["A"], "kepler", specs, pair_fn, n_jobs=1)
    assert list(table["kind"]) == ["null"]


def test_empty_inputs_return_the_schema():
    table = run_pair_controls([], "kepler", [], _pair_fn)
    assert table.empty
    assert list(table.columns) == CONTROL_COLUMNS


def test_control_epochs_are_anchored_to_observed_time(fixture_loader, monkeypatch):
    from starforge.data import loader

    def shifted(*args, **kwargs):
        lc = fixture_loader(*args, **kwargs)
        lc.time = lc.time + 3300.
        return lc

    monkeypatch.setattr(loader, 'load_star', shifted)
    seen = []

    def pair_fn(lc, s1, s2, cfg):
        assert lc.time.min() <= s1.t0 < lc.time.min() + s1.period
        assert (s2.t0 - s1.t0) / s2.period == pytest.approx(175 / 360)
        seen.append(s1.t0)
        return PairResult(0., 0., False)

    specs = make_pair_specs(1, 1, .0048, 9.4883, .15, .14, .002, .0015, seed=3)
    table = run_pair_controls(['A'], 'k2', specs, pair_fn)
    assert len(table) == len(seen) == 2


def test_worker_task_carries_offline_and_author_policy(fixture_loader, monkeypatch):
    from starforge.data import loader
    seen = []

    def load(*args, **kwargs):
        seen.append(kwargs)
        return fixture_loader(*args, **kwargs)

    monkeypatch.setattr(loader, 'load_star', load)
    specs = make_pair_specs(1, 0, .0048, 9.48, .15, .14, .002, .0015, seed=0)
    specs[0].update(offline=True, author='EVEREST')
    assert len(run_pair_controls(['A'], 'k2', specs, _pair_fn)) == 1
    assert seen[0]['offline'] is True and seen[0]['author'] == 'EVEREST'


def test_worker_rejects_mismatched_time_coordinates(fixture_loader,monkeypatch):
    from starforge.data import loader
    seen=[]
    def load(*args,**kwargs):
        seen.append(kwargs)
        lc=fixture_loader(*args,**kwargs)
        lc.meta.update(time_format='bkjd',time_scale='tdb',time_reference_jd=2454833.)
        return lc
    monkeypatch.setattr(loader,'load_star',load)
    specs=make_pair_specs(1,0,.0048,9.48,.15,.14,.002,.0015,seed=0)
    specs[0].update(max_points=100,time_coordinates=dict(time_scale='utc'))
    assert run_pair_controls(['A'],'k2',specs,_pair_fn).empty
    assert seen[0]['max_points']==100
    specs[0]['time_coordinates']=dict(time_format='bkjd',time_scale='tdb',time_reference_jd=2454833.)
    assert len(run_pair_controls(['A'],'k2',specs,_pair_fn))==1
