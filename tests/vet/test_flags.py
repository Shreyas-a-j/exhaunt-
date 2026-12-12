"""Offline tests for false-positive vetting flags. OWNER: D."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from starforge.contracts import Candidate, CleanLC, FLAG_NAMES, LightCurve
from starforge.vet.flags import (
    DURATION_FACTOR,
    FEW_TRANSITS_MIN,
    ODD_EVEN_SIGMA,
    SECONDARY_SIGMA,
    SINGLE_EVENT_FRACTION,
    SNR_MIN,
    V_SHAPE_RATIO,
    vet_candidate,
)

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"
D_OWNED = set(FLAG_NAMES) - {"harmonic"}


def _light_curve(name: str) -> LightCurve:
    data = np.load(FIXTURES / f"{name}.npz")
    flux = np.asarray(data["flux"], dtype=float)
    return LightCurve(
        star_id=name,
        mission="kepler",
        time=np.asarray(data["time"], dtype=float),
        flux=flux,
        flux_err=np.asarray(data["flux_err"], dtype=float),
    )


def _clean(lc: LightCurve) -> CleanLC:
    return CleanLC(
        star_id=lc.star_id,
        time=lc.time,
        flux_raw=lc.flux,
        flux_flat=lc.flux,
        flux_err=lc.flux_err,
        trend=np.ones_like(lc.flux),
    )


def _candidate(**overrides) -> Candidate:
    values = dict(star_id="KIC 11904151", period=5.0, t0=1.2, duration=0.12,
                  depth=0.003, snr=12.4, sde=9.6, n_transits=14)
    values.update(overrides)
    return Candidate(**values)


def test_every_d_owned_flag_has_the_frozen_dictionary_shape():
    result = vet_candidate(_clean(_light_curve("synthetic_lc")), _candidate())
    assert set(result.flags) == D_OWNED
    for name, entry in result.flags.items():
        assert set(entry) == {"flag", "severity", "value", "threshold", "note"}
        assert isinstance(entry["flag"], bool)
        assert entry["severity"] in {"hard", "soft"}
        assert entry["value"] is None or np.isfinite(entry["value"])
        assert entry["threshold"] is None or np.isfinite(entry["threshold"])
        assert isinstance(entry["note"], str) and entry["note"]


def test_clean_fixture_planet_does_not_trigger_the_hard_flags():
    result = vet_candidate(_clean(_light_curve("synthetic_lc")), _candidate())
    assert result.flags["odd_even"]["flag"] is False
    assert result.flags["secondary"]["flag"] is False
    assert result.flags["odd_even"]["severity"] == "hard"
    assert result.flags["secondary"]["severity"] == "hard"
    assert result.flags["odd_even"]["threshold"] == ODD_EVEN_SIGMA
    assert result.flags["secondary"]["threshold"] == SECONDARY_SIGMA


def test_fixture_eclipsing_binary_triggers_odd_even_and_secondary():
    result = vet_candidate(
        _clean(_light_curve("synthetic_eb")),
        _candidate(period=3.2, t0=0.40, duration=0.11, depth=0.004, snr=14.1,
                   n_transits=22),
    )
    assert result.flags["odd_even"]["flag"] is True
    assert result.flags["secondary"]["flag"] is True
    assert result.flags["odd_even"]["value"] > result.flags["odd_even"]["threshold"]
    assert result.flags["secondary"]["value"] > result.flags["secondary"]["threshold"]
    assert result.flags["odd_even"]["severity"] == "hard"
    assert result.flags["secondary"]["severity"] == "hard"


@pytest.mark.parametrize("n_transits,severity", [(2, "hard"), (3, "hard"), (4, "soft")])
def test_single_big_event_severity_follows_transit_count(n_transits, severity):
    rng = np.random.default_rng(4)
    time = np.arange(0.0, 40.0, 0.02)
    flux = 1.0 + rng.normal(0.0, 1e-5, time.size)
    t0 = 10.0
    duration = 0.12
    inside = np.abs(time - t0) < 0.5 * duration
    flux[inside] -= 0.02
    lc = LightCurve("single", "kepler", time, flux, np.full(time.size, 1e-5))
    result = vet_candidate(
        _clean(lc),
        _candidate(star_id="single", period=5.0, t0=t0, duration=duration,
                   depth=0.02, snr=50.0, n_transits=n_transits),
    )
    assert result.flags["single_event"]["flag"] is True
    assert result.flags["single_event"]["severity"] == severity
    assert result.flags["single_event"]["value"] > SINGLE_EVENT_FRACTION
    assert result.flags["few_transits"]["flag"] is (n_transits < FEW_TRANSITS_MIN)


def test_secondary_before_first_primary_is_not_missed():
    time = np.arange(0.0, 3.0, 0.01)
    flux = 1.0 + 1e-5 * np.sin(13.0 * time)
    flux[np.abs(time - 1.0) < 0.06] -= 0.01
    lc = LightCurve("early", "kepler", time, flux, np.full(time.size, 1e-5))
    result = vet_candidate(_clean(lc), _candidate(period=4.0, t0=3.0))
    assert result.flags["secondary"]["flag"] is True
    assert result.flags["secondary"]["value"] > SECONDARY_SIGMA


@pytest.mark.parametrize("invalid", ["flux", "time", "geometry"])
def test_invalid_curve_or_geometry_leaves_all_flags_not_evaluated(invalid):
    clean = _clean(_light_curve("synthetic_lc"))
    candidate = _candidate()
    if invalid == "geometry":
        candidate.duration = float("nan")
    else:
        getattr(clean, "flux_flat" if invalid == "flux" else "time")[0] = np.nan
    result = vet_candidate(clean, candidate)
    for entry in result.flags.values():
        assert entry["flag"] is False
        assert entry["value"] is None and entry["threshold"] is None
        assert entry["note"] == "not evaluated"


def test_zero_baseline_scatter_leaves_photometric_flags_not_evaluated():
    clean = _clean(_light_curve("synthetic_lc"))
    clean.flux_flat = np.ones_like(clean.time)
    phase = (clean.time - 1.2 + 2.5) % 5.0 - 2.5
    clean.flux_flat[np.abs(phase) < 0.06] -= 0.003
    result = vet_candidate(clean, _candidate())
    for name in ("odd_even", "secondary", "single_event", "v_shape"):
        entry = result.flags[name]
        assert entry["flag"] is False and entry["note"] == "not evaluated"
        assert entry["value"] is None and entry["threshold"] is None


def test_v_shaped_dip_triggers_the_shape_flag():
    time = np.arange(0.0, 50.0, 0.005)
    period, t0, duration, depth = 5.0, 0.0, 1.0, 0.01
    phase = ((time - t0 + 0.5 * period) % period) - 0.5 * period
    shape = np.clip(1.0 - np.abs(phase) / (0.5 * duration), 0.0, None)
    flux = 1.0 - depth * shape + 1e-7 * np.sin(13.0 * time)
    lc = LightCurve("v", "kepler", time, flux, np.full(time.size, 1e-6))
    result = vet_candidate(
        _clean(lc),
        _candidate(star_id="v", period=period, t0=t0, duration=duration,
                   depth=depth, snr=20.0, n_transits=10),
    )
    assert result.flags["v_shape"]["flag"] is True
    assert result.flags["v_shape"]["value"] > V_SHAPE_RATIO


def test_duration_snr_and_few_transit_flags_follow_their_constants():
    clean = _clean(_light_curve("synthetic_lc"))
    long_low = vet_candidate(
        clean,
        _candidate(period=365.0, t0=1.0, duration=1.5, snr=5.0, n_transits=2),
    )
    assert long_low.flags["duration"]["flag"] is True
    assert long_low.flags["duration"]["value"] == pytest.approx(1.5)
    assert long_low.flags["duration"]["threshold"] == pytest.approx(
        DURATION_FACTOR * 13.0 / 24.0)
    assert long_low.flags["snr_low"]["flag"] is True
    assert long_low.flags["snr_low"]["threshold"] == SNR_MIN
    assert long_low.flags["few_transits"]["flag"] is True
    assert long_low.flags["few_transits"]["threshold"] == FEW_TRANSITS_MIN


def test_missing_geometry_is_reported_as_not_evaluated_never_as_a_pass():
    result = vet_candidate(_clean(_light_curve("synthetic_lc")), Candidate("bad"))
    for name in ("odd_even", "secondary", "v_shape", "duration", "snr_low",
                 "single_event"):
        assert result.flags[name]["flag"] is False
        assert result.flags[name]["note"] == "not evaluated"
        assert result.flags[name]["value"] is None


def test_vetting_returns_a_copy_and_preserves_flags_it_did_not_write():
    harmonic = {"flag": False, "severity": "soft", "value": None,
                "threshold": 0.01, "note": "from A"}
    candidate = _candidate(flags={"harmonic": harmonic})
    result = vet_candidate(_clean(_light_curve("synthetic_lc")), candidate)
    assert result is not candidate
    assert candidate.flags == {"harmonic": harmonic}
    assert result.flags["harmonic"] == harmonic
    assert result.star_id == candidate.star_id
