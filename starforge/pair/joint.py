"""Joint two-signal fitting and the delta-P profile. OWNER: C.

Model (GP integrated out):  y = mu + d1*(-s1) + d2*(-s2) + noise, C = noise model,
y = clean.flux_raw - 1. Depths are constrained non-negative by enumerating the
four active sets and keeping the feasible solution with the largest GLS
log-likelihood.

``s1`` / ``s2`` may be template arrays (the fixed-shape model above) or signal
descriptors (Candidate, dict, or (period, t0, duration) tuple). Descriptors are
optimised over a local period/epoch grid, then refined with scipy; this is what
``profile_dP`` and ``pair_lambda`` use.
"""
from __future__ import annotations

import json
import time

import numpy as np

from ..contracts import FitResult, PairResult

_LOG_2PI = float(np.log(2.0 * np.pi))


# --------------------------------------------------------------------- signals
def _signal_params(signal):
    if isinstance(signal, dict):
        try:
            return float(signal["period"]), float(signal["t0"]), float(signal["duration"])
        except (KeyError, TypeError, ValueError):
            return None
    if all(hasattr(signal, attr) for attr in ("period", "t0", "duration")):
        return float(signal.period), float(signal.t0), float(signal.duration)
    if isinstance(signal, (tuple, list)) and len(signal) == 3:
        return float(signal[0]), float(signal[1]), float(signal[2])
    return None


def _as_template(signal, time, exposure_days):
    params = _signal_params(signal)
    if params is None:
        template = np.asarray(signal, dtype=float)
        if template.shape != np.shape(time):
            raise ValueError("a template array must have the light-curve length")
        return template
    return make_template(time, params[0], params[1], params[2], exposure_days)


def _protect_signals(*signals):
    """Attribute-bearing descriptors for ``clean_lightcurve``'s ``protect``.

    The cleaner reads ``period``/``t0``/``duration`` attributes only, so dict and
    tuple descriptors are wrapped; otherwise their transits would silently lose
    protection and the trend would bend across the dip.
    """
    protect = []
    for signal in signals:
        if all(hasattr(signal, attr) for attr in ("period", "t0", "duration")):
            protect.append(signal)
            continue
        params = _signal_params(signal)
        if params is not None:
            protect.append(_AttrSignal(*params))
    return protect


class _AttrSignal:
    __slots__ = ("period", "t0", "duration")

    def __init__(self, period, t0, duration):
        self.period = float(period)
        self.t0 = float(t0)
        self.duration = float(duration)


# --------------------------------------------------------------------- template
def make_template(time, period, t0, duration, exposure_days=0.0204) -> np.ndarray:
    """Exposure-integrated unit-peak transit dip shape for a central circular orbit.

    ``s = (1 - f) / (1 - min f)`` so the deepest sample is 1 and out-of-transit is
    0. ``a/R*`` follows from the requested total duration; batman supersamples
    each 29.4-minute exposure with ``supersample_factor=7``.
    """
    time = np.asarray(time, dtype=float)
    try:
        period, t0, duration = float(period), float(t0), float(duration)
    except (TypeError, ValueError):
        return np.zeros_like(time)
    if (not np.isfinite(period) or period <= 0 or not np.isfinite(t0)
            or not np.isfinite(duration) or duration <= 0):
        return np.zeros_like(time)
    rp = 0.05
    ratio = np.pi * min(duration, 0.49 * period) / period
    a_rs = (1.0 + rp) / np.sin(ratio)

    try:
        import batman
    except Exception as exc:  # noqa: BLE001 - optional dependency
        raise RuntimeError(f"batman is not importable: {exc}") from exc

    params = batman.TransitParams()
    params.t0 = 0.0
    params.per = period
    params.rp = rp
    params.a = a_rs
    params.inc = 90.0
    params.ecc = 0.0
    params.w = 90.0
    params.u = [0.4, 0.25]
    params.limb_dark = "quadratic"
    exposure = max(float(exposure_days), 0.0)
    supersample = 7 if exposure > 0 else 1
    model = batman.TransitModel(params, time - t0,
                                supersample_factor=supersample,
                                exp_time=exposure)
    flux = np.asarray(model.light_curve(params), dtype=float)
    denominator = 1.0 - float(np.min(flux))
    if not np.isfinite(denominator) or denominator <= 0:
        return np.zeros_like(time)
    shape = np.clip((1.0 - flux) / denominator, 0.0, 1.0)
    return shape


# --------------------------------------------------------------------- GLS core
def _precompute(y, noise):
    ones = np.ones(y.size, dtype=float)
    return {
        "y": y,
        "n": y.size,
        "cy": noise.solve(y),
        "c1": noise.solve(ones),
        "logdet": float(noise.logdet),
    }


def _solve_depths(cache, noise, t1, t2, u1=None, u2=None):
    """Solve the non-negative GLS for fixed templates; return the best solution."""
    ones = np.ones(cache["n"], dtype=float)
    y = cache["y"]
    n = cache["n"]
    cy, c1 = cache["cy"], cache["c1"]
    u1 = noise.solve(t1) if u1 is None else u1
    u2 = noise.solve(t2) if u2 is None else u2

    # Columns are [1, -s1, -s2].
    A = np.empty((3, 3), dtype=float)
    A[0, 0] = float(c1.sum())
    A[0, 1] = A[1, 0] = -float(u1.sum())
    A[0, 2] = A[2, 0] = -float(u2.sum())
    A[1, 1] = float(t1 @ u1)
    A[2, 2] = float(t2 @ u2)
    A[1, 2] = A[2, 1] = float(t1 @ u2)
    b = np.array([float(cy.sum()), -float(t1 @ cy), -float(t2 @ cy)], dtype=float)

    best = None
    for active in ((1, 2), (1,), (2,), ()):
        idx = (0,) + active
        sub_A = A[np.ix_(idx, idx)]
        sub_b = b[list(idx)]
        try:
            if np.linalg.cond(sub_A) > 1e12:
                sub_beta = np.linalg.lstsq(sub_A, sub_b, rcond=None)[0]
            else:
                sub_beta = np.linalg.solve(sub_A, sub_b)
        except np.linalg.LinAlgError:
            sub_beta = np.linalg.lstsq(sub_A, sub_b, rcond=None)[0]
        beta = np.zeros(3, dtype=float)
        beta[list(idx)] = sub_beta
        if beta[1] < 0.0 or beta[2] < 0.0:
            continue

        residual = y - (beta[0] * ones - beta[1] * t1 - beta[2] * t2)
        cinv_residual = cy - (beta[0] * c1 - beta[1] * u1 - beta[2] * u2)
        chi2 = float(residual @ cinv_residual)
        loglike = -0.5 * chi2 - 0.5 * cache["logdet"] - 0.5 * n * _LOG_2PI

        cov = np.zeros((2, 2), dtype=float)
        try:
            inv_sub = np.linalg.inv(sub_A)
        except np.linalg.LinAlgError:
            inv_sub = np.linalg.pinv(sub_A)
        for row, depth_index in enumerate((1, 2)):
            for col, other_index in enumerate((1, 2)):
                if depth_index in idx and other_index in idx:
                    cov[row, col] = inv_sub[idx.index(depth_index), idx.index(other_index)]

        candidate = {
            "mu": float(beta[0]),
            "d1": float(beta[1]),
            "d2": float(beta[2]),
            "loglike": float(loglike),
            "cov": cov,
            "signal_lost": bool(beta[1] == 0.0 or beta[2] == 0.0),
        }
        if best is None or candidate["loglike"] > best["loglike"]:
            best = candidate
    return best


# --------------------------------------------------------------------- fit_joint
def _cadence(time):
    if time.size < 2:
        return 0.0204
    return float(np.median(np.diff(np.sort(time))))


def _optimise_local(time, y, noise, s1, s2, hypothesis, exposure_days, cache):
    p1 = _signal_params(s1)
    p2 = _signal_params(s2)
    if p1 is None or p2 is None:
        raise ValueError("local optimisation needs period/t0/duration descriptors")
    period1, t01, duration1 = p1
    period2, t02, duration2 = p2
    step = max(_cadence(time) / 4.0, 0.5 * (duration1 + duration2) / 10.0)
    span = max(float(np.ptp(time)), period1, period2)
    period_step = max(step * min(period1, period2) / span, 1e-6)

    if hypothesis == "common":
        period0 = 0.5 * (period1 + period2)
        period_grid = [period0 + k * period_step for k in (-2, -1, 0, 1, 2)]
        best = None
        for period in period_grid:
            for t1 in (t01 - step, t01, t01 + step):
                for t2 in (t02 - step, t02, t02 + step):
                    if min(period, t1, t2) <= 0:
                        continue
                    templ1 = make_template(time, period, t1, duration1, exposure_days)
                    templ2 = make_template(time, period, t2, duration2, exposure_days)
                    result = _solve_depths(cache, noise, templ1, templ2)
                    if result is not None and (best is None or result["loglike"] > best[0]["loglike"]):
                        best = (result, period, period, t1, t2)
        if best is None:
            raise RuntimeError("no feasible common-period solution")
        best = _refine_local(time, noise, cache, best, "common", duration1, duration2,
                             exposure_days, step)
        return best[1], best[2], best[3], best[4], best[0]

    best = None
    for period_a in (period1 - 2 * period_step, period1, period1 + 2 * period_step):
        for period_b in (period2 - 2 * period_step, period2, period2 + 2 * period_step):
            if min(period_a, period_b) <= 0:
                continue
            for t1 in (t01 - step, t01, t01 + step):
                for t2 in (t02 - step, t02, t02 + step):
                    templ1 = make_template(time, period_a, t1, duration1, exposure_days)
                    templ2 = make_template(time, period_b, t2, duration2, exposure_days)
                    result = _solve_depths(cache, noise, templ1, templ2)
                    if result is not None and (best is None or result["loglike"] > best[0]["loglike"]):
                        best = (result, period_a, period_b, t1, t2)
    if best is None:
        raise RuntimeError("no feasible different-period solution")
    best = _refine_local(time, noise, cache, best, "diff", duration1, duration2,
                         exposure_days, step)
    return best[1], best[2], best[3], best[4], best[0]


def _refine_local(time, noise, cache, best, hypothesis, duration1, duration2,
                  exposure_days, step):
    """Refine the best grid point with a deterministic Nelder-Mead search."""
    try:
        from scipy.optimize import minimize
    except Exception:  # noqa: BLE001 - scipy is a project dependency, but stay alive
        return best

    def evaluate(x):
        if hypothesis == "common":
            period_a = period_b = float(x[0])
            t1, t2 = float(x[1]), float(x[2])
        else:
            period_a, period_b = float(x[0]), float(x[1])
            t1, t2 = float(x[2]), float(x[3])
        if min(period_a, period_b, t1, t2) <= 0:
            return None
        templ1 = make_template(time, period_a, t1, duration1, exposure_days)
        templ2 = make_template(time, period_b, t2, duration2, exposure_days)
        return _solve_depths(cache, noise, templ1, templ2)

    def objective(x):
        result = evaluate(x)
        return 1e12 if result is None else -result["loglike"]

    seed = [best[1], best[3], best[4]] if hypothesis == "common" else \
        [best[1], best[2], best[3], best[4]]
    try:
        result = minimize(objective, seed, method="Nelder-Mead",
                          options={"maxiter": 40, "xatol": step / 10.0,
                                   "fatol": 1e-6})
        refined = evaluate(result.x)
        if refined is not None and refined["loglike"] > best[0]["loglike"]:
            if hypothesis == "common":
                return refined, float(result.x[0]), float(result.x[0]), \
                    float(result.x[1]), float(result.x[2])
            return refined, float(result.x[0]), float(result.x[1]), \
                float(result.x[2]), float(result.x[3])
    except Exception:  # noqa: BLE001 - refinement is optional; the grid point stands
        pass
    return best


def fit_joint(clean, noise, s1, s2, hypothesis, exposure_days=0.0204) -> FitResult:
    """GLS fit of two dip templates with non-negative depths and a full covariance.

    ``hypothesis`` is "common" (one period, free epochs) or "diff" (free periods
    and epochs). Arrays are used as fixed templates; descriptors are optimised on
    a local grid (deterministic). The GP is integrated out through ``noise.solve``.
    """
    time = np.asarray(clean.time, dtype=float)
    y = np.asarray(clean.flux_raw, dtype=float) - 1.0
    cache = _precompute(y, noise)

    p1 = _signal_params(s1)
    p2 = _signal_params(s2)
    if p1 is None or p2 is None:
        templ1 = _as_template(s1, time, exposure_days)
        templ2 = _as_template(s2, time, exposure_days)
        result = _solve_depths(cache, noise, templ1, templ2)
        if result is None:
            return FitResult(hypothesis=hypothesis, params={}, depths=np.zeros(2),
                             depth_cov=np.zeros((2, 2)), loglike=float("-inf"),
                             signal_lost=True)
        params = {"mu": result["mu"], "d1": result["d1"], "d2": result["d2"]}
        return FitResult(hypothesis=hypothesis, params=params,
                         depths=np.array([result["d1"], result["d2"]]),
                         depth_cov=result["cov"], loglike=result["loglike"],
                         signal_lost=result["signal_lost"])

    if hypothesis not in ("common", "diff"):
        raise ValueError(f"unknown hypothesis {hypothesis!r}")
    try:
        period_a, period_b, t1, t2, result = _optimise_local(
            time, y, noise, s1, s2, hypothesis, exposure_days, cache)
    except Exception as exc:  # noqa: BLE001 - a bad local fit is reported, not raised
        print(f"[joint] fit failed ({exc!r})", flush=True)
        return FitResult(hypothesis=hypothesis, params={}, depths=np.zeros(2),
                         depth_cov=np.zeros((2, 2)), loglike=float("-inf"),
                         signal_lost=True)
    params = {
        "mu": result["mu"], "d1": result["d1"], "d2": result["d2"],
        "period1": float(period_a), "period2": float(period_b),
        "t01": float(t1), "t02": float(t2),
        "duration1": float(_signal_params(s1)[2]), "duration2": float(_signal_params(s2)[2]),
    }
    return FitResult(hypothesis=hypothesis, params=params,
                     depths=np.array([result["d1"], result["d2"]]),
                     depth_cov=result["cov"], loglike=result["loglike"],
                     signal_lost=result["signal_lost"])


# --------------------------------------------------------------------- profile
def profile_dP(clean, noise, s1, s2, dP_grid, exposure_days=0.0204):
    """Delta-P profile: for each dP maximise over Pm, T1, T2 (depths closed form).

    Parametrisation: P1 = Pm + dP/2, P2 = Pm - dP/2. A local grid covers
    data-derived transit drift around the seeds; bounded Powell refinement
    optimises the nuisance period and epochs at every offset, including zero.
    """
    import pandas as pd
    from scipy.optimize import minimize

    time = np.asarray(clean.time, dtype=float)
    y = np.asarray(clean.flux_raw, dtype=float) - 1.0
    cache = _precompute(y, noise)
    p1 = _signal_params(s1)
    p2 = _signal_params(s2)
    if p1 is None or p2 is None:
        raise ValueError("profile_dP needs period/t0/duration signal descriptors")
    period1, t01, duration1 = p1
    period2, t02, duration2 = p2
    step = max(_cadence(time) / 4.0, 0.5 * (duration1 + duration2) / 10.0)
    span = max(float(np.ptp(time)), period1, period2)
    period0 = 0.5 * (period1 + period2)
    period_step = max(step * min(period1, period2) / span, 1e-6)

    rows = []
    for dP in np.asarray(dP_grid, dtype=float):
        best = None
        # A coarse detector seed can miss a transit by a duration across the span.
        # Permit that data-derived drift in the common nuisance period as well.
        radius = max(2 * max(duration1, duration2) * min(period1, period2) / span,
                     period_step)
        period_bounds = (min(period1, period2) - radius,
                         max(period1, period2) + radius)
        for period_m in np.unique(np.r_[np.linspace(*period_bounds, 5), period0]):
            p_a, p_b = period_m + 0.5 * dP, period_m - 0.5 * dP
            if min(p_a, p_b) <= 0:
                continue
            templates = []
            for period, epoch, duration in ((p_a, t01, duration1), (p_b, t02, duration2)):
                group = []
                for offset in (-step, 0., step):
                    template = make_template(time, period, epoch + offset, duration, exposure_days)
                    group.append((epoch + offset, template, noise.solve(template)))
                templates.append(group)
            for t1, templ1, u1 in templates[0]:
                for t2, templ2, u2 in templates[1]:
                    result = _solve_depths(cache, noise, templ1, templ2, u1, u2)
                    if result is not None and (best is None or result["loglike"] > best[0]["loglike"]):
                        best = (result, p_a, p_b, t1, t2)
        if best is None:
            rows.append({"dP": float(dP), "loglike": float("-inf"),
                         "signal_lost": True, "params_json": "{}"})
            continue
        # Refine nuisance parameters for every fixed offset, including the null.
        # Optimising only the alternatives would inflate the likelihood ratio.
        origin = np.array([.5 * (best[1] + best[2]), best[3], best[4]])
        scale = np.array([period_step, step, step])
        bounds = [(period_bounds[0], period_bounds[1]),
                  (t01 - duration1, t01 + duration1),
                  (t02 - duration2, t02 + duration2)]
        scaled_bounds = [((lo - x) / z, (hi - x) / z)
                         for (lo, hi), x, z in zip(bounds, origin, scale)]

        def evaluate(offsets):
            pm, epoch1, epoch2 = origin + np.asarray(offsets) * scale
            a, b = pm + .5 * dP, pm - .5 * dP
            if min(a, b) <= 0:
                return None, a, b, epoch1, epoch2
            one = make_template(time, a, epoch1, duration1, exposure_days)
            two = make_template(time, b, epoch2, duration2, exposure_days)
            return _solve_depths(cache, noise, one, two), a, b, epoch1, epoch2

        def objective(offsets):
            fitted = evaluate(offsets)[0]
            return -fitted['loglike'] if fitted is not None else np.inf

        refined = minimize(objective, np.zeros(3), method='Powell', bounds=scaled_bounds,
                           options={'maxiter': 12, 'maxfev': 100, 'xtol': 1e-3})
        candidate = evaluate(refined.x)
        if candidate[0] is not None and candidate[0]['loglike'] > best[0]['loglike']:
            best = candidate
        result, p_a, p_b, t1, t2 = best
        rows.append({
            "dP": float(dP),
            "loglike": float(result["loglike"]),
            "signal_lost": bool(result["signal_lost"]),
            "params_json": json.dumps({
                "period1": p_a, "period2": p_b, "t01": t1, "t02": t2,
                "mu": result["mu"], "d1": result["d1"], "d2": result["d2"],
            }),
        })
    return pd.DataFrame(rows, columns=["dP", "loglike", "signal_lost", "params_json"])


# --------------------------------------------------------------------- entry point
def pair_lambda(lc, s1, s2, cfg) -> PairResult:
    """Run the paired-period audit; never raises (a bad fit returns lam=0, lost)."""
    started = time.perf_counter()
    try:
        from ..data.clean import clean_lightcurve
        from .noise import fit_noise

        protect = _protect_signals(s1, s2)
        clean = clean_lightcurve(lc, protect=protect,
                                 window_days=getattr(cfg, 'window_days', 1.0))
        noise = fit_noise(clean, protect, getattr(cfg, "kernel", "matern32"))
        halfwidth = float(getattr(cfg, "dP_grid_halfwidth", 0.02))
        n_grid = int(getattr(cfg, "dP_grid_n", 41))
        exposure = float(getattr(cfg, "exposure_days", 0.0204))
        grid = np.unique(np.r_[np.linspace(-halfwidth, halfwidth, max(n_grid, 3)), 0.])
        profile = profile_dP(clean, noise, s1, s2, grid, exposure)
        loglikes = np.asarray(profile["loglike"], dtype=float)
        if not np.any(np.isfinite(loglikes)):
            raise RuntimeError("the dP profile is entirely non-finite")
        best_index = int(np.nanargmax(loglikes))
        near_zero = int(np.argmin(np.abs(np.asarray(profile["dP"], dtype=float))))
        loglike0 = float(loglikes[near_zero])
        lam = 2.0 * (float(loglikes[best_index]) - loglike0)
        return PairResult(
            lam=max(float(lam), 0.0),
            dP_hat=float(profile["dP"].iloc[best_index]),
            signal_lost=bool(profile["signal_lost"].iloc[best_index]),
            runtime_s=time.perf_counter() - started,
        )
    except Exception as exc:  # noqa: BLE001 - the entry point must never raise
        print(f"[pair] pair_lambda failed ({exc!r}); returning lam=0, lost", flush=True)
        return PairResult(lam=0.0, dP_hat=0.0, signal_lost=True,
                          runtime_s=time.perf_counter() - started)
