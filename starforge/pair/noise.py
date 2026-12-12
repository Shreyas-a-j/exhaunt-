"""Correlated-noise model via celerite2. OWNER: C.

The GP covariance is built on ``clean.flux_raw - 1`` with a Matern-3/2 or SHO
kernel plus a jitter term. Hyperparameters are fitted by maximum marginal
likelihood (L-BFGS-B on log parameters, bounded, deterministic seed) using only
points outside the in-transit windows in ``masks``; the returned model is then
computed on every point so ``solve`` matches the light-curve arrays used by the
joint fit.

``masks`` accepts Candidates (objects or dicts with ``period``, ``t0``,
``duration``), ``(time, period, t0, duration)`` tuples, or boolean arrays of the
full light-curve length. An empty/None mask fits on all points.
"""
from __future__ import annotations

import time as _time

import numpy as np

from ..contracts import NoiseModel


# --------------------------------------------------------------------- mask helpers
def _candidate_params(item):
    """Return (period, t0, duration) from a Candidate, dict or 3/4-tuple."""
    if item is None:
        return None
    if isinstance(item, dict):
        try:
            return float(item["period"]), float(item["t0"]), float(item["duration"])
        except (KeyError, TypeError, ValueError):
            return None
    if all(hasattr(item, attr) for attr in ("period", "t0", "duration")):
        return float(item.period), float(item.t0), float(item.duration)
    if isinstance(item, (tuple, list)):
        if len(item) == 3:
            return float(item[0]), float(item[1]), float(item[2])
        if len(item) == 4:  # (time, period, t0, duration)
            return float(item[1]), float(item[2]), float(item[3])
    return None


def transit_free_mask(time, masks) -> np.ndarray:
    """Boolean mask that is True for points to FIT (outside every transit window)."""
    time = np.asarray(time, dtype=float)
    keep = np.ones(time.size, dtype=bool)
    for item in masks or []:
        try:
            array = np.asarray(item)
        except Exception:  # noqa: BLE001 - a non-array item is treated as a signal
            array = None
        if array is not None and array.dtype == bool and array.shape == time.shape:
            keep &= ~array
            continue
        params = _candidate_params(item)
        if params is None:
            continue
        period, t0, duration = params
        if not (np.isfinite(period) and period > 0 and np.isfinite(t0)
                and np.isfinite(duration) and duration > 0):
            continue
        phase = ((time - t0 + 0.5 * period) % period) - 0.5 * period
        keep &= np.abs(phase) > 0.5 * duration
    return keep


# --------------------------------------------------------------------- celerite2 model
class CeleriteNoise(NoiseModel):
    """A celerite2 Gaussian process with ``solve(v) = C^-1 v``."""

    def __init__(self, gp, kernel: str, hyperparams: dict, logdet: float, n_points: int):
        self.kernel = kernel
        self.hyperparams = dict(hyperparams)
        self.logdet = float(logdet)
        self.n_points = int(n_points)
        self._gp = gp

    def whiten(self, v: np.ndarray) -> np.ndarray:
        raise NotImplementedError("celerite2 whitening is not exposed by this model")

    def solve(self, v: np.ndarray) -> np.ndarray:
        v = np.asarray(v, dtype=float)
        if v.shape != (self.n_points,):
            raise ValueError(f"solve expected shape ({self.n_points},), got {v.shape}")
        return np.asarray(self._gp.apply_inverse(v), dtype=float)


def _import_terms():
    try:
        import celerite2
        from celerite2 import terms

        return celerite2, terms
    except Exception as exc:  # noqa: BLE001 - optional dependency
        raise RuntimeError(f"celerite2 is not importable: {exc}") from exc


def _build_term(terms, kernel: str, params: dict):
    # celerite2 has no JitterTerm (that is celerite v1): the jitter is added to
    # the diagonal through the yerr argument when the GP is computed.
    if kernel == "sho":
        return terms.SHOTerm(sigma=params["sigma"], rho=params["rho"],
                             tau=params["tau"])
    return terms.Matern32Term(sigma=params["sigma"], rho=params["rho"])


def _unpack(kernel: str, logp: np.ndarray) -> dict:
    if kernel == "sho":
        return {
            "sigma": float(np.exp(logp[0])),
            "rho": float(np.exp(logp[1])),
            "tau": float(np.exp(logp[2])),
            "jitter": float(np.exp(logp[3])),
        }
    return {
        "sigma": float(np.exp(logp[0])),
        "rho": float(np.exp(logp[1])),
        "jitter": float(np.exp(logp[2])),
    }


def _logdet(gp) -> float:
    # celerite2 0.3.3 exposes the Cholesky log-determinant as `_log_det`; newer
    # releases also provide a public `log_determinant`. Check both, never guess.
    value = getattr(gp, "log_determinant", None)
    if value is None:
        value = getattr(gp, "_log_det", None)
    if value is None:
        raise AttributeError("celerite2 GP exposes no log-determinant")
    return float(value() if callable(value) else value)


def fit_noise(clean, masks, kernel="matern32") -> NoiseModel:
    """Fit a Matern-3/2 or SHO GP to the transit-free points; return C on all points.

    Data are ``clean.flux_raw - 1``. The likelihood fit excludes the in-transit
    windows in ``masks`` (a documented choice: transits must not inflate the
    noise amplitude). A constant offset is subtracted for the likelihood only;
    the returned model exposes ``solve`` and ``logdet``.
    """
    celerite2, terms = _import_terms()
    kernel = "sho" if str(kernel).lower() == "sho" else "matern32"

    time = np.asarray(clean.time, dtype=float)
    y = np.asarray(clean.flux_raw, dtype=float) - 1.0
    err = np.asarray(clean.flux_err, dtype=float)
    if time.size != y.size or time.size != err.size:
        raise ValueError("clean.time, flux_raw and flux_err must have equal length")
    if time.size < 20:
        raise ValueError("need at least 20 points to fit a noise model")

    finite = np.isfinite(time) & np.isfinite(y) & np.isfinite(err) & (err > 0)
    fit_mask = finite & transit_free_mask(time, masks)
    if int(fit_mask.sum()) < max(20, time.size // 20):
        fit_mask = finite  # too few clean points: fall back, and say so

    t_fit, y_fit, e_fit = time[fit_mask], y[fit_mask], err[fit_mask]
    e_fit = np.maximum(e_fit, 1e-8)
    offset = float(np.median(y_fit))
    y_fit = y_fit - offset

    cadence = float(np.median(np.diff(np.sort(time)))) if time.size > 1 else 0.02
    span = float(np.ptp(time))
    data_sigma = float(np.std(y_fit))
    if not np.isfinite(data_sigma) or data_sigma <= 0:
        data_sigma = max(float(np.median(e_fit)), 1e-6)

    lower = [np.log(1e-7), np.log(max(cadence * 0.5, 1e-4)), np.log(1e-8)]
    upper = [np.log(max(10.0 * data_sigma, 1e-5)), np.log(max(span, 10.0 * cadence)),
             np.log(max(10.0 * float(np.median(e_fit)), 1e-5))]
    seed = [np.log(data_sigma), np.log(min(max(1.0, np.exp(lower[1])), np.exp(upper[1]))),
            np.log(max(float(np.median(e_fit)), np.exp(lower[2])))]
    if kernel == "sho":
        lower.insert(2, np.log(max(cadence * 0.5, 1e-4)))
        upper.insert(2, np.log(max(span, 10.0 * cadence)))
        seed.insert(2, np.log(min(max(5.0, cadence * 0.5), max(span, 10.0 * cadence))))
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    seed = np.clip(np.asarray(seed, dtype=float), lower + 1e-6, upper - 1e-6)

    def negative_log_likelihood(logp):
        params = _unpack(kernel, logp)
        term = _build_term(terms, kernel, params)
        gp = celerite2.GaussianProcess(term, mean=0.0)
        yerr_fit = np.sqrt(e_fit ** 2 + params["jitter"] ** 2)
        try:
            gp.compute(t_fit, yerr=yerr_fit, check_sorted=True)
            return -float(gp.log_likelihood(y_fit))
        except Exception:  # noqa: BLE001 - an invalid proposal is just a bad point
            return 1e300

    from scipy.optimize import minimize

    best_logp = seed
    try:
        result = minimize(negative_log_likelihood, seed, method="L-BFGS-B",
                          bounds=list(zip(lower, upper)),
                          options={"maxiter": 120, "maxfun": 400})
        if np.all(np.isfinite(result.x)):
            best_logp = np.clip(result.x, lower, upper)
    except Exception as exc:  # noqa: BLE001 - keep the deterministic seed
        print(f"[noise] hyperparameter fit failed ({exc!r}); using seeded values",
              flush=True)

    hyperparams = _unpack(kernel, best_logp)
    hyperparams["offset"] = offset
    hyperparams["loglike_fit"] = float(-negative_log_likelihood(best_logp))

    # Final covariance on ALL points, with the fitted hyperparameters.
    term = _build_term(terms, kernel, hyperparams)
    gp = celerite2.GaussianProcess(term, mean=0.0)
    yerr_all = np.sqrt(np.maximum(err, 1e-8) ** 2 + hyperparams["jitter"] ** 2)
    gp.compute(time, yerr=yerr_all, check_sorted=True)
    logdet = _logdet(gp)
    model = CeleriteNoise(gp, kernel, hyperparams, logdet, time.size)

    # Time one solve on the full curve (3500 points for the fixtures).
    probe = np.ones(time.size, dtype=float)
    started = _time.perf_counter()
    solution = model.solve(probe)
    elapsed = _time.perf_counter() - started
    if solution.shape != probe.shape or not np.all(np.isfinite(solution)):
        raise RuntimeError("celerite2 solve returned an invalid result")
    print(f"[noise] {kernel}: n={time.size} fit_n={int(fit_mask.sum())} "
          f"solve={elapsed * 1e3:.2f} ms logdet={logdet:.3f} "
          f"sigma={hyperparams['sigma']:.3e} rho={hyperparams['rho']:.3f} d "
          f"jitter={hyperparams['jitter']:.3e}", flush=True)
    return model
