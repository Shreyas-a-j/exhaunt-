"""Fixed Layer 2 decision rule (starforge.decide.verdict.decide).

Every test builds the calibration/test frames explicitly, so the rule is checked
against known counts rather than against a scientific claim.
"""
import numpy as np
import pandas as pd
import pytest

from starforge.decide.verdict import decide

LAM_OBS = 8.0


def profile(peak=4.0):
    """dP profile with loglike at dP=0 equal to 0 and a peak at LAM_OBS/2."""
    return pd.DataFrame({
        "dP": [-0.02, -0.01, 0.0, 0.01, 0.02],
        "loglike": [1.0, 3.0, 0.0, 3.0, peak],
        "signal_lost": [False] * 5,
    })


def controls(n_null_cal=100, n_null_test=100, n_alt=100, null_lam=1.0,
             alt_lam=10.0, null_test_lam=None, signal_lost=False):
    rows = []
    for i in range(n_null_cal):
        rows.append({"kind": "null", "split": "calibration", "dP_true": 0.0,
                     "snr": 10.0, "lam": null_lam, "dP_hat": 0.0, "seed": i,
                     "signal_lost": signal_lost})
    lam_test = null_test_lam if null_test_lam is not None else null_lam
    for i in range(n_null_test):
        rows.append({"kind": "null", "split": "test", "dP_true": 0.0,
                     "snr": 10.0, "lam": lam_test, "dP_hat": 0.0, "seed": i,
                     "signal_lost": signal_lost})
    for i in range(n_alt):
        rows.append({"kind": "alt", "split": "test", "dP_true": 0.02,
                     "snr": 10.0, "lam": alt_lam, "dP_hat": 0.02, "seed": i,
                     "signal_lost": signal_lost})
    return pd.DataFrame(rows)


def test_supported_case_uses_stored_lambda_and_power():
    verdict = decide(profile(), controls(), 10.0)
    assert verdict.label == "differential_supported"
    assert verdict.lam == pytest.approx(LAM_OBS)
    assert verdict.p_value == pytest.approx(1.0 / 101.0)
    assert verdict.power == pytest.approx(1.0)
    assert verdict.notes["n_threshold_rows"] == 100
    assert verdict.notes["n_pvalue_rows"] == 100
    assert verdict.notes["n_power_rows"] == 100
    lo, hi = verdict.notes["power_ci"]
    assert lo <= verdict.power <= hi


def test_low_power_abstains():
    verdict = decide(profile(), controls(alt_lam=0.5), 10.0)
    assert verdict.label == "abstain"
    assert verdict.power == pytest.approx(0.0)
    assert "power" in verdict.notes["reason"]


def test_lost_alternative_signals_count_as_power_failures():
    frame = controls()
    alts = frame.index[frame['kind'] == 'alt']
    frame.loc[alts[:90], 'signal_lost'] = True
    verdict = decide(profile(), frame, 10.)
    assert verdict.power == pytest.approx(.1)
    assert verdict.notes['n_power_rows'] == 100
    assert verdict.label == 'abstain'


def test_fewer_than_100_null_rows_abstains():
    verdict = decide(profile(), controls(n_null_cal=20, n_null_test=20), 10.0)
    assert verdict.label == "abstain"
    assert verdict.notes["n_null_rows"] == 40
    assert "100" in verdict.notes["reason"]


def test_p_value_above_005_rejects_with_enough_power():
    # 10 of 100 test nulls reach lam_obs -> p = 11/101 = 0.109
    verdict = decide(profile(), controls(null_test_lam=10.0), 10.0)
    assert verdict.p_value > 0.05
    assert verdict.label == "not_supported"


def test_signal_lost_rows_are_ignored():
    # a lost signal must not inflate the null threshold or the power
    verdict = decide(profile(), controls(signal_lost=True), 10.0)
    assert verdict.label == "abstain"
    assert verdict.notes["n_null_rows"] == 0


def test_snr_window_restricts_power_when_matching_rows_exist():
    frame = controls(alt_lam=10.0)
    # three alternative rows far from the target: 3/100 = 0.03 power if counted
    frame.loc[frame["kind"] == "alt", "snr"] = 10.0
    frame.loc[frame.index[frame["kind"] == "alt"][:3], "snr"] = 40.0
    verdict = decide(profile(), frame, 10.0)
    assert verdict.notes["snr_filtered"] is True
    assert verdict.notes["n_power_rows"] == 97
    assert verdict.power == pytest.approx(1.0)


def test_sensitivity_disagreement_marks_fragile():
    frame = controls()
    frame.attrs["sensitivity"] = {"kernel_matern": "differential_supported",
                                  "kernel_sho": "not_supported"}
    verdict = decide(profile(), frame, 10.0)
    assert verdict.label == "fragile"
    assert verdict.notes["sensitivity"] == frame.attrs["sensitivity"]
    assert verdict.notes["sensitivity_disagrees"] is True


def test_agreeing_sensitivity_keeps_the_rule_label():
    frame = controls()
    frame.attrs["sensitivity"] = {"a": "differential_supported",
                                  "b": "differential_supported"}
    verdict = decide(profile(), frame, 10.0)
    assert verdict.label == "differential_supported"
    assert "sensitivity" in verdict.notes


def test_missing_inputs_abstain_without_raising():
    for a, b in ((None, None), (profile(), None), (None, controls())):
        verdict = decide(a, b, 10.0)
        assert verdict.label == "abstain"
        assert np.isnan(verdict.lam) and np.isnan(verdict.p_value)
    assert "calibrated" in decide(None, None, 10.0).notes["reason"]


def test_profile_without_dp_zero_abstains():
    frame = pd.DataFrame({"dP": [0.01, 0.02], "loglike": [1.0, 2.0],
                          "signal_lost": [False, False]})
    verdict = decide(frame, controls(), 10.0)
    assert verdict.label == "abstain"
    assert 'dP = 0' in verdict.notes['reason']


def test_held_out_nulls_cannot_replace_missing_calibration_sample():
    frame = controls(n_null_cal=0)
    verdict = decide(profile(), frame, 10.)
    assert verdict.label == 'abstain'
    assert verdict.notes['n_threshold_rows'] == 0


def test_accepts_list_of_row_dicts():
    prof = profile().to_dict("records")
    ctrl = controls().to_dict("records")
    verdict = decide(prof, ctrl, 10.0)
    assert verdict.label == "differential_supported"
    assert verdict.lam == pytest.approx(LAM_OBS)
