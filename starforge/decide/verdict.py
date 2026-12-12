"""Layer 2 decision rule. OWNER: A.

Fixed before looking at the target (prompts/A-integrator.md):

    lam_obs   = 2 * (max loglike - loglike at dP = 0)
    threshold = 99th percentile of lam over the null calibration rows
                (rows with signal_lost are ignored)
    p_value   = (1 + #{null test rows with lam >= lam_obs}) / (1 + #null test rows)
    power     = fraction of alternative test rows with lam >= threshold, restricted to
                rows with snr within +/-25% of target_snr when such rows exist
    label     = "abstain" when power < 0.8 or fewer than 100 null rows;
                "differential_supported" when p_value <= 0.01 and power >= 0.8;
                "not_supported" when p_value > 0.05 and power >= 0.8;
                "abstain" otherwise.

`profile` supplies the observed likelihood curve (columns dP, loglike, signal_lost).
`controls` supplies the injected rows (kind null|alt, split calibration|test,
dP_true, snr, lam, dP_hat, signal_lost, seed). Both may be a DataFrame or a list of
dicts. Missing inputs produce an honest abstain, never an exception.

If the caller puts a "sensitivity" entry in `controls.attrs` (a mapping of variant
name to label), it is copied to the notes, and disagreeing variants mark the verdict
"fragile" when the fixed rule would otherwise make a claim.
"""
from __future__ import annotations

import numpy as np

from ..contracts import Verdict

MIN_NULL_ROWS = 100
POWER_MIN = 0.8
P_CLAIM = 0.01
P_REJECT = 0.05
THRESHOLD_QUANTILE = 0.99


def _rows(obj) -> list[dict]:
    """Accept a DataFrame or an iterable of dict-like rows."""
    if obj is None:
        return []
    if hasattr(obj, "to_dict"):
        records = obj.to_dict("records")
        return [dict(row) for row in records]
    return [dict(row) for row in obj]


def _attrs(obj) -> dict:
    attrs = getattr(obj, "attrs", None)
    return dict(attrs) if isinstance(attrs, dict) else {}


def _number(row, key) -> float:
    value = row.get(key)
    if value is None:
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _column(rows: list[dict], key) -> np.ndarray:
    return np.asarray([_number(row, key) for row in rows], dtype=float)


def _kept(rows: list[dict]) -> list[dict]:
    """Drop rows whose fit reported signal_lost and rows whose lam is not finite."""
    out = []
    for row in rows:
        if bool(row.get("signal_lost", False)):
            continue
        if np.isfinite(_number(row, "lam")):
            out.append(row)
    return out


def _select(rows: list[dict], kind, split) -> list[dict]:
    return [r for r in rows if r.get("kind") == kind and r.get("split") == split]


def _lam_at_zero(profile: list[dict]) -> float:
    """Loglike at the actual common-period null, never a nearby alternative."""
    candidates = [(abs(_number(r, "dP")), r) for r in profile]
    candidates = [(d, r) for d, r in candidates if np.isfinite(d) and d == 0.0]
    if not candidates:
        return float("nan")
    _, row = min(candidates, key=lambda item: item[0])
    return _number(row, "loglike")


def _interval(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Clopper-Pearson interval for k successes out of n (nan when n = 0)."""
    if n <= 0:
        return float("nan"), float("nan")
    k = min(max(int(k), 0), int(n))
    try:
        from scipy.stats import beta

        lo = float(beta.ppf(alpha / 2.0, k, n - k + 1)) if k > 0 else 0.0
        hi = float(beta.ppf(1.0 - alpha / 2.0, k + 1, n - k)) if k < n else 1.0
        return lo, hi
    except ImportError:  # pragma: no cover - CI installs scipy
        return float("nan"), float("nan")


def _sensitivity_variants(sensitivity) -> list[str]:
    if isinstance(sensitivity, dict):
        return [str(v) for v in sensitivity.values()]
    if isinstance(sensitivity, (list, tuple)):
        return [str(v) for v in sensitivity]
    return []


def _abstain(expected: str, notes: dict) -> Verdict:
    notes = {**notes, "reason": expected}
    return Verdict(label="abstain", lam=notes.get("lam_obs", float("nan")),
                   p_value=notes.get("p_value", float("nan")),
                   power=notes.get("power", float("nan")), notes=notes)


def decide(profile, controls, target_snr) -> Verdict:
    """Apply the fixed Layer 2 decision rule. Returns an abstain, never a guess."""
    profile_rows = [row for row in _rows(profile)
                    if not bool(row.get("signal_lost", False))]
    control_rows = _rows(controls)
    sensitivity = _attrs(controls).get("sensitivity")
    if sensitivity is None:
        sensitivity = _attrs(profile).get("sensitivity")

    if not profile_rows or not control_rows:
        return _abstain("no calibrated profile/controls supplied",
                        {"n_profile": len(profile_rows),
                         "n_controls": len(control_rows),
                         "sensitivity": sensitivity} if sensitivity is not None
                        else {"n_profile": len(profile_rows),
                              "n_controls": len(control_rows)})

    # ---- observed likelihood ratio from the dP profile
    loglikes = _column(profile_rows, "loglike")
    loglikes = loglikes[np.isfinite(loglikes)]
    loglike_zero = _lam_at_zero(profile_rows)
    if loglikes.size == 0 or not np.isfinite(loglike_zero):
        return _abstain("dP profile has no finite loglike at dP = 0",
                        {"n_profile": len(profile_rows)})
    lam_obs = float(2.0 * (float(loglikes.max()) - loglike_zero))

    # ---- threshold from the null calibration rows
    kept = _kept(control_rows)
    null_all = [r for r in kept if r.get("kind") == "null"]
    calib_nulls = _select(kept, "null", "calibration")
    threshold_source = "null_calibration"
    threshold = float("nan")
    if calib_nulls:
        threshold = float(np.quantile(_column(calib_nulls, "lam"), THRESHOLD_QUANTILE))

    # ---- p-value from the null test rows
    test_nulls = _select(kept, "null", "test")
    p_value = float("nan")
    if test_nulls and np.isfinite(lam_obs):
        lams = _column(test_nulls, "lam")
        exceeds = int(np.count_nonzero(lams >= lam_obs))
        p_value = float((1 + exceeds) / (1 + lams.size))

    # ---- power from the alternative test rows, restricted to a matching SNR when asked
    # A lost injected alternative is a failed recovery, not a removable trial.
    test_alts = _select(control_rows, "alt", "test")
    snr_filtered = False
    target = _number({"target_snr": target_snr}, "target_snr")
    if np.isfinite(target) and target > 0 and test_alts:
        within = [r for r in test_alts
                  if np.isfinite(_number(r, "snr"))
                  and abs(_number(r, "snr") - target) <= 0.25 * target]
        if within:
            test_alts = within
            snr_filtered = True
    power = float("nan")
    power_k = n_power = 0
    if test_alts and np.isfinite(threshold):
        lams = _column(test_alts, "lam")
        detected = np.asarray([not bool(r.get('signal_lost', False)) for r in test_alts])
        power_k = int(np.count_nonzero(np.isfinite(lams) & (lams >= threshold) & detected))
        power = float(power_k / lams.size)
        n_power = int(lams.size)

    p_lo, p_hi = _interval(power_k, n_power)
    notes = {
        "lam_obs": lam_obs,
        "p_value": p_value,
        "power": power,
        "threshold": threshold,
        "threshold_source": threshold_source,
        "n_profile": len(profile_rows),
        "n_null_rows": len(null_all),
        "n_threshold_rows": len(calib_nulls),
        "n_pvalue_rows": len(test_nulls),
        "n_power_rows": len(test_alts),
        "snr_filtered": snr_filtered,
        "target_snr": target,
        "power_ci": [p_lo, p_hi],
        "rules": {"power_min": POWER_MIN, "min_null_rows": MIN_NULL_ROWS,
                  "p_claim": P_CLAIM, "p_reject": P_REJECT},
    }
    if sensitivity is not None:
        notes["sensitivity"] = sensitivity

    if not np.isfinite(threshold) or not np.isfinite(lam_obs) or not test_alts:
        return _abstain("threshold, lam_obs or alternative controls unavailable", notes)
    if len(null_all) < MIN_NULL_ROWS:
        return _abstain(f"fewer than {MIN_NULL_ROWS} null rows", notes)
    if not np.isfinite(power) or power < POWER_MIN:
        return _abstain(f"power below {POWER_MIN}", notes)
    if not np.isfinite(p_value):
        return _abstain("p-value unavailable", notes)

    if p_value <= P_CLAIM:
        label = "differential_supported"
    elif p_value > P_REJECT:
        label = "not_supported"
    else:
        return _abstain("p-value inconclusive between the fixed bounds", notes)

    variants = _sensitivity_variants(sensitivity)
    if variants and len(set(variants)) > 1:
        notes["sensitivity_disagrees"] = True
        label = "fragile"

    return Verdict(label=label, lam=lam_obs, p_value=p_value, power=power, notes=notes)
