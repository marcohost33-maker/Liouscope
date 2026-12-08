"""PR #193 review (relaxation.py:1195): the continuation in
``_attainable_residual_norm`` does not depend on the time unit.

The continuation handed SciPy the rates in the caller's time unit.
``x_scale="jac"`` does not make SciPy's ``xtol`` test and finite-difference
steps unit-free -- both read the parameter vector itself -- so a rate of
1e-12 stopped the continuation early. Codex's case, measured at 0ec0ffb:
``0.04 exp(-t)`` plus white noise of 20 u on ``linspace(0, 10, 80)``, fitted
scores and residual correlations held fixed, times x 1e12 and rates / 1e12:
the attainable M0 residual rose from 2.39e-14 to 1.32e-12 and ``_select_model``
turned from M0 into INDETERMINATE with the same data error.

Oracle: the same problem in another time unit. Under ``t -> 2**k t`` (rates
``2**-k``) the scaled problem is the same floating-point problem, so the
attainable norm must be the same float; under powers of ten the selection must
be the same.

Not covered here, on purpose: the MAIN fit (``fitting/gls.py``) still runs M0,
M1, M3a and M3b with ``x_scale="jac"`` in the caller's time unit. Refitting
the same curve at times x 1e12 moves M1 (logL 2591 -> 2238, measured), so
``_dominant_rate`` end to end is not yet time-unit invariant for those models.
These tests hold the fits fixed, as the review case does.
"""

from __future__ import annotations

import dataclasses
import math
import warnings

import numpy as np
import pytest

from liouscope.diagnostics import relaxation as rx

U = 0.5 * float(np.finfo(float).eps)
_T = np.linspace(0.0, 10.0, 80)


def _floor_curve() -> np.ndarray:
    rng = np.random.default_rng(0)
    return 0.04 * np.exp(-_T) + 20.0 * U * rng.normal(size=_T.size)


def _fits(y: np.ndarray) -> dict:
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name in ("M0", "M1", "M2", "M3a", "M3b"):
            try:
                out[name], _ = rx._fit_with_model(name, _T, y)
            except (ValueError, RuntimeError):
                continue
    return out


def _rates_over(name: str, params: np.ndarray, c: float) -> np.ndarray:
    mask = np.asarray(rx._RATE_PARAMS[rx._MODEL_FUNCTIONS[name]], dtype=bool)
    q = np.asarray(params, dtype=float).copy()
    q[mask] = q[mask] / c
    return q


def _time_rescaled(fits: dict, c: float) -> dict:
    """The same fits in time unit ``c``: rate-valued parameters and the
    CAR(1) rate divided by ``c``; the AR(1) ``rho`` and the AICc are
    dimensionless and unchanged."""
    return {
        name: dataclasses.replace(
            fr,
            params=_rates_over(name, fr.params, c),
            residual_theta_car1=float(fr.residual_theta_car1) / c,
        )
        for name, fr in fits.items()
    }


@pytest.fixture(scope="module")
def floor_fits() -> tuple[np.ndarray, dict]:
    y = _floor_curve()
    return y, _fits(y)


def _attainable(name: str, fr, t: np.ndarray, y: np.ndarray) -> float:
    rho = float(fr.residual_ar1_rho)

    def whiten(v: np.ndarray) -> np.ndarray:
        return rx._whiten_ar1(v, rho)

    return rx._attainable_residual_norm(rx._MODEL_FUNCTIONS[name], t, y, fr.params, whiten)


# --------------------------------------------------------------------------
# The reported case
# --------------------------------------------------------------------------


@pytest.mark.parametrize("c", [1.0e-6, 1.0e6, 1.0e12])
def test_selection_does_not_depend_on_the_time_unit(floor_fits, c: float) -> None:
    y, fits = floor_fits
    base = rx._select_model(fits, _T, y, 20.0 * U)
    # Positive control on the fixture: M0 wins among several finite
    # candidates in natural units (measured tied set: M0, M1, M2, M3a on
    # Windows / numpy 2.4.6; M0, M1, M3a on Linux / numpy 2.5.5).
    assert base[0] == "M0" and len(base[1]) >= 2, base
    assert rx._select_model(_time_rescaled(fits, c), c * _T, y, 20.0 * U) == base


@pytest.mark.parametrize("c", [1.0e-6, 1.0e6, 1.0e12])
def test_attainable_m0_residual_does_not_depend_on_the_time_unit(floor_fits, c: float) -> None:
    """The continuation is an optimiser endpoint, not a rounded function of the
    data, so it is compared bit for bit only under powers of two (below).
    Here: within 1e-3 relative of the natural-unit value. Measured spread at
    1e12: 3.5e-5 (Windows, numpy 2.4.6 / scipy 1.17.1) and 3.8e-5 (Linux
    amd64, numpy 2.5.5 / scipy 1.18.1); the defect was a factor 55."""
    y, fits = floor_fits
    fr = fits["M0"]
    a1 = _attainable("M0", fr, _T, y)
    ac = _attainable("M0", _time_rescaled({"M0": fr}, c)["M0"], c * _T, y)
    assert a1 > 0.0
    assert math.isclose(ac, a1, rel_tol=1.0e-3), (c, ac, a1)


@pytest.mark.parametrize("k", [-500, -40, 40, 500])
def test_continuation_is_bit_identical_under_a_power_of_two_time_unit(
    floor_fits, k: int
) -> None:
    y, fits = floor_fits
    c = math.ldexp(1.0, k)
    checked = 0
    for name, fr in fits.items():
        if not (fr.success and math.isfinite(float(fr.residual_ar1_rho))):
            continue
        a1 = _attainable(name, fr, _T, y)
        ac = _attainable(name, _time_rescaled({name: fr}, c)[name], c * _T, y)
        assert ac == a1, (name, k, ac, a1)
        checked += 1
    assert checked >= 3, checked


@pytest.mark.parametrize("c", [1.0e-6, 1.0e6])
def test_two_rate_curve_end_to_end_in_another_time_unit(c: float) -> None:
    """End to end where the main fit is already unit-free (M2 runs in its
    characteristic scale, ``models.characteristic_x_scale``): same model, the
    rate in units of ``1/c``. Measured: agreement to 1e-10 relative;
    1e-6 leaves room for the fitter, as in the amplitude test."""
    rng = np.random.default_rng(11)
    y = np.exp(-0.5 * _T) + 0.5 * np.exp(-3.0 * _T) + 1.0e-3 * rng.standard_normal(_T.size)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rate_1, model_1 = rx._dominant_rate(_T, y)
        rate_c, model_c = rx._dominant_rate(c * _T, y)
    assert model_1 == "M2", model_1
    assert model_c == model_1, (c, model_c)
    assert math.isfinite(rate_c) and math.isclose(rate_c * c, rate_1, rel_tol=1.0e-6), (
        rate_c * c, rate_1,
    )


# --------------------------------------------------------------------------
# The parameter table
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["M0", "M1", "M2", "M3a", "M3b"])
def test_rate_table_is_the_time_homogeneity_of_each_model(name: str) -> None:
    model = rx._MODEL_FUNCTIONS[name]
    assert set(rx._RATE_PARAMS) == set(rx._MODEL_FUNCTIONS.values())
    mask = np.asarray(rx._RATE_PARAMS[model], dtype=bool)
    p = np.asarray(
        {
            "M0": [0.7, 0.9], "M1": [0.7, 0.9, 0.2], "M2": [0.7, 0.9, 0.3, 2.5],
            "M3a": [0.7, 0.4, 0.9], "M3b": [0.7, 0.9, 1.7, 0.3],
        }[name],
        dtype=float,
    )
    assert mask.size == p.size and mask.any()
    c = math.ldexp(1.0, 37)
    scaled = p.copy()
    scaled[mask] /= c
    assert np.array_equal(model(_T * c, scaled), model(_T, p))
    # Negative control: a parameter NOT flagged does not carry the time unit.
    for i in np.flatnonzero(~mask):
        q = scaled.copy()
        q[i] *= 3.0
        assert not np.allclose(model(_T * c, q), model(_T, p), rtol=1.0e-6, atol=0.0), (name, i)


# --------------------------------------------------------------------------
# Degenerate input: unknown, never a confident exclusion
# --------------------------------------------------------------------------


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_non_finite_time_sample_takes_the_window_from_the_finite_ones(
    floor_fits, bad: float
) -> None:
    """A non-finite time does not poison the scale: the window is read from
    the finite samples, so a power-of-two time unit still gives the same
    float. (What the model makes of the bad sample is the model's business:
    ``exp(-inf) = 0`` and the clamp keep the residual finite.) Fitted M0 with
    its AR(1) whitening, so that the continuation actually moves. Only the
    ``inf`` case discriminates a window read from all samples
    (DK-20261208T193514-0b444789874f): at ``nan`` the clamped model value
    (1e100) dominates the norm whichever way the continuation runs, so that
    case pins finiteness and equality, not the scaling."""
    y, fits = floor_fits
    fr = fits["M0"]
    t_bad = _T.copy()
    t_bad[5] = bad
    c = math.ldexp(1.0, 40)
    a1 = _attainable("M0", fr, t_bad, y)
    ac = _attainable("M0", _time_rescaled({"M0": fr}, c)["M0"], c * t_bad, y)
    assert math.isfinite(a1) and ac == a1, (a1, ac)


def test_single_time_point_keeps_the_caller_unit() -> None:
    """No positive window: no time scaling, the continuation still runs."""
    t = np.zeros(4)
    y = np.full(4, 0.5)
    out = rx._attainable_residual_norm(rx.M0, t, y, np.array([0.4, 1.0]), lambda v: v)
    assert math.isfinite(out) and 0.0 <= out <= 0.2 + 1.0e-12, out
