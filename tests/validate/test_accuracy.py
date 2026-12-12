"""Tests for accuracy aggregation and injection recovery. OWNER: D."""
from __future__ import annotations

import math

import numpy as np
import pytest

from starforge.contracts import (Candidate, CleanLC, SearchResult, StarResult)
from starforge.validate.metrics import evaluate_accuracy, injection_recovery


def _candidate(star, period, sde, confidence, tier="candidate", n_transits=10):
    return Candidate(star_id=star, period=period, t0=1.0, duration=0.12,
                     depth=0.003, snr=10.0, sde=sde, n_transits=n_transits,
                     detector="tls", confidence=confidence, tier=tier)


def _truth():
    return [
        {"star_id": "A", "mission": "kepler", "label": "planet", "period": 5.0,
         "t0": 1.0, "depth": 0.003, "duration": 0.12, "source": "test"},
        {"star_id": "B", "mission": "kepler", "label": "planet", "period": 3.0,
         "t0": 1.0, "depth": 0.003, "duration": 0.12, "source": "test"},
        {"star_id": "EB", "mission": "kepler", "label": "eclipsing_binary_fp",
         "period": 4.0, "t0": 1.0, "depth": 0.004, "duration": 0.10, "source": "test"},
        {"star_id": "C", "mission": "kepler", "label": "quiet", "period": float("nan"),
         "t0": float("nan"), "depth": float("nan"), "duration": float("nan"),
         "source": "test"},
        {"star_id": "D", "mission": "kepler", "label": "quiet", "period": float("nan"),
         "t0": float("nan"), "depth": float("nan"), "duration": float("nan"),
         "source": "test"},
    ]


def _results():
    return {
        "A": [_candidate("A", 5.0, 9.0, 0.95)],
        # 2x alias is recovered but is not a 1% period match
        "B": [_candidate("B", 6.0, 9.0, 0.90)],
        "EB": [_candidate("EB", 4.0, 9.0, 0.85, tier="likely_fp")],
        "C": [_candidate("C", 7.0, 9.0, 0.80)],
        "D": [],
    }


def test_evaluate_accuracy_measures_every_frozen_field():
    result = evaluate_accuracy(_truth(), _results(), list(range(1, 11)), far=0.5)
    assert set(result) >= {"n_planets", "n_eb", "n_quiet", "n_null", "far",
                           "sde_threshold", "detector", "generated", "recall",
                           "precision_at", "period_accuracy", "eb_rejected",
                           "quiet_false_alarm"}
    assert result["n_planets"] == 2
    assert result["n_eb"] == 1
    assert result["n_quiet"] == 2
    assert result["n_null"] == 10
    assert result["far"] == 0.5
    assert result["sde_threshold"] == pytest.approx(6.0)
    assert result["detector"] == "tls"
    assert set(result["precision_at"]) == {"10", "20"}

    assert result["recall"]["k"] == 2 and result["recall"]["n"] == 2
    assert result["recall"]["value"] == pytest.approx(1.0)
    assert result["period_accuracy"]["k"] == 1
    assert result["period_accuracy"]["n"] == 2
    assert result["period_accuracy"]["value"] == pytest.approx(0.5)
    assert result["precision_at"]["10"]["k"] == 2
    assert result["precision_at"]["10"]["n"] == 4
    assert result["precision_at"]["10"]["value"] == pytest.approx(0.5)
    assert result["eb_rejected"]["k"] == 1 and result["eb_rejected"]["n"] == 1
    assert result["quiet_false_alarm"]["k"] == 1
    assert result["quiet_false_alarm"]["n"] == 2
    for metric in (result["recall"], result["period_accuracy"],
                   result["eb_rejected"], result["quiet_false_alarm"],
                   result["precision_at"]["10"]):
        assert len(metric["ci"]) == 2
        assert 0.0 <= metric["ci"][0] <= metric["ci"][1] <= 1.0


def test_without_a_null_sample_nothing_can_cross_the_threshold():
    result = evaluate_accuracy(_truth(), _results(), [], far=0.01)
    assert math.isnan(result["sde_threshold"])
    assert result["n_null"] == 0
    assert result["recall"]["k"] == 0 and result["recall"]["n"] == 0
    assert result["eb_rejected"]["n"] == 0  # no operating point was measurable
    assert math.isnan(result["eb_rejected"]["value"])
    assert result["quiet_false_alarm"]["k"] == 0


def test_empty_groups_report_nan_intervals_not_a_fake_zero():
    truth = [row for row in _truth() if row["label"] == "planet"]
    result = evaluate_accuracy(truth, _results(), [1.0, 2.0], far=0.5)
    assert result["n_eb"] == 0 and result["n_quiet"] == 0
    assert math.isnan(result["eb_rejected"]["value"])
    assert math.isnan(result["quiet_false_alarm"]["value"])
    assert all(math.isnan(value) for value in result["eb_rejected"]["ci"])


@pytest.mark.parametrize("confidence", [0.9, np.nan])
def test_precision_ties_use_sde_independent_of_truth_order(confidence):
    planet = _truth()[0]
    quiet = [dict(_truth()[-1], star_id=f"quiet-{i}") for i in range(20)]
    results = {row["star_id"]: [_candidate(row["star_id"], 7.0, 8.0, confidence)]
               for row in quiet}
    results["A"] = [_candidate("A", 5.0, 20.0, confidence)]
    for rows in (quiet + [planet], [planet] + quiet):
        result = evaluate_accuracy(rows, results, [1.0, 2.0] * 50)
        assert result["precision_at"]["10"]["k"] == 1
        assert result["precision_at"]["20"]["k"] == 1


def test_recovered_and_eb_candidate_ties_also_use_sde():
    results = {"A": [_candidate("A", 10.0, 8.0, 0.9),
                     _candidate("A", 5.0, 20.0, 0.9)],
               "EB": [_candidate("EB", 4.0, 8.0, np.nan),
                      _candidate("EB", 4.0, 20.0, np.nan, tier="likely_fp")]}
    result = evaluate_accuracy(_truth(), results, [1.0, 2.0] * 50)
    assert result["period_accuracy"]["k"] == 1
    assert result["eb_rejected"]["k"] == 1


def _fake_result(lc):
    candidate = Candidate(lc.star_id, period=5.0, t0=1.0, duration=0.1, depth=0.003,
                          snr=12.0, sde=9.0, n_transits=4, detector="fake",
                          confidence=0.9, tier="candidate")
    clean = CleanLC(lc.star_id, lc.time, lc.flux, lc.flux, lc.flux_err,
                    np.ones_like(lc.flux))
    return StarResult(lc.star_id, clean,
                      SearchResult([candidate], np.array([1.0]), np.array([1.0]),
                                   "fake"), [candidate])


def test_injection_recovery_records_injected_and_candidate_values(fixture_loader):
    table = injection_recovery(["A"], "kepler",
                               {"period": [5.0], "depth": [0.003]},
                               _fake_result, n_per_cell=1, seed=3, n_jobs=1)
    assert list(table.columns)[:10] == ["star_id", "period", "depth", "duration", "snr",
                                   "recovered", "sde", "cand_period", "cand_depth",
                                   "seed"]
    assert len(table) == 1
    row = table.iloc[0]
    assert row["star_id"] == "A"
    assert row["period"] == pytest.approx(5.0)
    assert row["depth"] == pytest.approx(0.003)
    assert row["duration"] > 0.0
    assert bool(row["recovered"]) is True
    assert row["cand_period"] == pytest.approx(5.0)
    assert row["sde"] == pytest.approx(9.0)


def _broken_result(lc):
    raise RuntimeError("simulated pipeline failure")


def test_injection_recovery_survives_a_failed_run(fixture_loader):
    table = injection_recovery(["A"], "kepler",
                               {"period": [5.0], "depth": [0.003]},
                               _broken_result, n_per_cell=1, seed=3, n_jobs=1)
    assert table.empty
    assert list(table.columns)[:10] == ["star_id", "period", "depth", "duration", "snr",
                                   "recovered", "sde", "cand_period", "cand_depth",
                                   "seed"]


def test_injection_recovery_with_no_grid_returns_the_schema():
    table = injection_recovery(["A"], "kepler", {}, _fake_result)
    assert table.empty
    assert "recovered" in table.columns


def test_threshold_matches_plus_one_fap_with_conservative_ties():
    from starforge.validate.metrics import _null_threshold,_above
    from starforge.rank.score import empirical_fap
    nulls,threshold=_null_threshold(np.arange(1000.),.01)
    assert threshold==990.
    for score in [989.,990.,990.1,1001.]:
        c=_candidate('A',5.,score,.9)
        assert _above(c,threshold)==(empirical_fap(score,nulls)<=.01)
    result=evaluate_accuracy(_truth(),_results(),[1.,2.],far=.01)
    assert result['calibration']['operating_point_resolved'] is False
    assert math.isnan(result['recall']['value'])


def test_exact_and_harmonic_only_recovery_are_disjoint():
    truth=[dict(star_id='A',mission='kepler',label='planet',period=5.,duration=.1)]
    exact=_candidate('A',5.,20.,.9)
    harmonic=_candidate('A',10.,30.,.9)
    result=evaluate_accuracy(truth,{'A':[exact,harmonic]},np.zeros(1000))
    assert result['exact_recovery']['k']==1
    assert result['harmonic_recovery']['k']==0
    result=evaluate_accuracy(truth,{'A':[harmonic]},np.zeros(1000))
    assert result['exact_recovery']['k']==0
    assert result['harmonic_recovery']['k']==1
