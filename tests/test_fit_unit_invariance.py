"""Issues #206 and #204: a change of the caller's time or amplitude unit changes
neither the model selection nor the fit, only the units of the results.

Oracle: the same data in other units.

* Units that differ by a POWER OF TWO: the rescaling is exact in binary floating
  point, so everything the fit returns must be the same floats up to an exact
  ``ldexp``. No tolerance, on any platform.
* DECIMAL factors: ``c * t`` and ``c * y`` are rounded, so the data themselves
  differ by up to half an ulp per sample. The selection must be the same and the
  rate must agree to ``_RATE_RTOL``.

Every case enters at a public function: ``fit_gls_ar1``, the seeds,
``parametric_bootstrap``, ``bca_ci``, ``holdout_validate`` and
``compute_relaxation_layer``; ``_dominant_rate`` is the selection behind D17.
"""

from __future__ import annotations

import dataclasses
import decimal
import functools
import math
import warnings

import numpy as np
import pytest

from liouscope.core.lindblad import steady_state
from liouscope.diagnostics import relaxation as rx
from liouscope.examples import v5_jaynes_cummings
from liouscope.fitting import (
    M0,
    M1,
    M2,
    M3a,
    M3b,
    bca_ci,
    fit_gls_ar1,
    holdout_validate,
    initial_guess_m0,
    initial_guess_m1,
    initial_guess_m2,
    initial_guess_m3a,
    initial_guess_m3b,
    parametric_bootstrap,
    prony_seed,
)
from liouscope.fitting.bootstrap import _jackknife
from liouscope.fitting.models import (
    AMPLITUDE_PARAMS,
    RATE_PARAMS,
    fit_units,
    probe_limits,
    solver_scale,
)
from liouscope.fitting.units import exp_parts, unit_exponents

# Largest deviation measured over the decimal factors below: 7.6e-8 (M3b on the
# Jordan-block curve; Windows, numpy 2.4.6 / scipy 1.17.1), which is the solver's
# ``ftol = 1e-8`` seen through that fit's conditioning. The defects were 3e-6
# (offset, t x 1e6), 4e-3 (osc, t x 1e12) and other models altogether.
_RATE_RTOL = 1.0e-6

_T = np.linspace(0.0, 10.0, 80)
_TWO_SCALE = np.concatenate([np.linspace(0.0, 2.0, 41), np.linspace(2.0, 40.0, 40)[1:]])


def _noise(seed: int) -> np.ndarray:
    return 1.0e-3 * np.random.default_rng(seed).standard_normal(80)


# name -> (grid, curve, selected model)
_CURVES = {
    "single": (_T, np.exp(-0.6 * _T) + _noise(1), "M0"),
    "offset": (_T, np.exp(-1.1 * _T) + 0.2 + _noise(2), "M1"),
    "two_rate": (_T, np.exp(-0.5 * _T) + 0.5 * np.exp(-3.0 * _T) + _noise(11), "M2"),
    "osc": (_T, np.exp(-0.4 * _T) * np.cos(2.0 * _T + 0.3) + _noise(4), "M3b"),
    "two_scale_grid": (
        _TWO_SCALE,
        np.exp(-0.1 * _TWO_SCALE) + 0.5 * np.exp(-2.0 * _TWO_SCALE) + _noise(5),
        "M2",
    ),
}
_MODELS = {"M0": M0, "M1": M1, "M2": M2, "M3a": M3a, "M3b": M3b}
_SEEDS = {
    "M0": initial_guess_m0,
    "M1": initial_guess_m1,
    "M2": initial_guess_m2,
    "M3a": initial_guess_m3a,
    "M3b": initial_guess_m3b,
    "prony": lambda t, y: np.asarray(prony_seed(t, y)),
}


def _noise_floor() -> np.ndarray:
    """The curve of issue #206: ``0.04 exp(-t)`` plus noise of 20 roundings."""
    eps = 0.5 * float(np.finfo(float).eps)
    noise = np.random.default_rng(0).standard_normal(80)
    return 0.04 * np.exp(-_T) + 20.0 * eps * noise


@functools.cache
def _selected(curve: str) -> tuple[float, str]:
    """``(rate, model)`` in natural units, once per curve."""
    if curve == "noise_floor":
        return rx._dominant_rate(_T, _noise_floor())
    return rx._dominant_rate(*_CURVES[curve][:2])


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def _in_units(model, params: np.ndarray, kt: int, ky: int) -> np.ndarray:
    """``params`` for times ``x 2**kt`` and amplitudes ``x 2**ky`` (exact)."""
    amplitude = np.asarray(AMPLITUDE_PARAMS[model], dtype=int)
    rate = np.asarray(RATE_PARAMS[model], dtype=int)
    return np.ldexp(np.asarray(params, dtype=float), ky * amplitude - kt * rate)


# (time exponent, amplitude exponent); 2**40 ~ 1e12, 2**500 ~ 3e150, 2**960 ~ 1e289
_BINARY_UNITS = [(40, 0), (-40, 0), (500, 0), (-500, 0), (0, 40), (0, -565), (0, 500),
                 (0, 960), (-333, 498), (41, -901)]


# --------------------------------------------------------------------------
# Exact units
# --------------------------------------------------------------------------


@pytest.mark.parametrize("kt,ky", _BINARY_UNITS)
@pytest.mark.parametrize("grid", ["uniform", "two_scale"])
def test_every_model_fit_is_the_same_floats_in_binary_units(grid: str, kt: int, ky: int) -> None:
    """The start vector is the caller's, so this holds for ``fit_gls_ar1``
    itself and does not lean on the seeds. ``max_nfev`` only bounds the time of
    the models that do not describe the curve; a stop is reproduced as well."""
    t, y, _ = _CURVES["single" if grid == "uniform" else "two_scale_grid"]
    starts = {
        "M0": [0.8, 0.4], "M1": [0.8, 0.4, 0.1], "M2": [0.5, 0.3, 0.5, 1.5],
        "M3a": [0.8, 0.1, 0.4], "M3b": [0.8, 0.4, 0.3, 0.1],
    }
    converged = 0
    for name, model in _MODELS.items():
        p0 = np.asarray(starts[name])
        a = fit_gls_ar1(model, t, y, p0, max_nfev=100)
        b = fit_gls_ar1(
            model, np.ldexp(t, kt), np.ldexp(y, ky), _in_units(model, p0, kt, ky),
            max_nfev=100,
        )
        assert b.success == a.success and b.saturated == a.saturated, name
        assert np.array_equal(b.params, _in_units(model, a.params, kt, ky)), name
        assert np.array_equal(b.residuals, np.ldexp(a.residuals, ky)), name
        assert b.rho_ar1 == a.rho_ar1 and b.sigma == math.ldexp(a.sigma, ky), name
        if math.isfinite(a.theta_car1):
            assert b.theta_car1 == math.ldexp(a.theta_car1, -kt), name
        else:
            assert math.isnan(b.theta_car1), name
        # A density: ``-n ln(2**ky)`` and nothing else. Two roundings of the sum.
        shift = t.size * ky * math.log(2.0)
        assert b.log_likelihood == pytest.approx(
            a.log_likelihood - shift, abs=1.0e-15 * (abs(shift) + abs(a.log_likelihood)) * 4
        ), name
        # Positive control: optimised, not handed back.
        assert not np.any(a.params == p0), name
        converged += a.success
    assert converged >= 3  # M0, M1, M2 on either curve


@pytest.mark.parametrize("kt,ky", _BINARY_UNITS)
@pytest.mark.parametrize("name", list(_SEEDS))
@pytest.mark.parametrize("curve", ["osc", "two_scale_grid"])
def test_every_seed_is_the_same_floats_in_binary_units(
    curve: str, name: str, kt: int, ky: int
) -> None:
    t, y, _ = _CURVES[curve]
    model = M3b if name == "prony" else _MODELS[name]
    base = _SEEDS[name](t, y)
    assert np.all(np.isfinite(base))
    assert np.array_equal(
        _SEEDS[name](np.ldexp(t, kt), np.ldexp(y, ky)), _in_units(model, base, kt, ky)
    )


@pytest.mark.parametrize("c", [1.0e-20, 1.0e20])
def test_log_linear_seed_keeps_both_regression_directions(c: float) -> None:
    """``lstsq`` on the raw columns ``(1, t)`` drops the smaller one as
    numerically zero: the seed rate was the floor (0.0005) at 1e-20 and 0.497,
    with the amplitude stuck at 1, at 1e+20."""
    y = 2.0 * np.exp(-0.6 * _T)
    amplitude, rate = initial_guess_m0(c * _T, y)
    assert rate * c == pytest.approx(0.6, rel=1.0e-10)
    assert amplitude == pytest.approx(2.0, rel=1.0e-10)


@pytest.mark.parametrize("ky", [-60, -400, 400])
def test_oscillator_seed_offsets_follow_the_curve(ky: int) -> None:
    """The offset ``1e-12`` (M3b seed) and floor ``1e-12`` (Prony) were
    absolute. At 1e-18 they replaced the curve instead of guarding it."""
    t, y, _ = _CURVES["osc"]
    base = np.asarray(initial_guess_m3b(t, y))
    prony = prony_seed(t, y)
    small = np.ldexp(y, ky)
    assert np.array_equal(initial_guess_m3b(t, small), base * [2.0**ky, 1.0, 1.0, 1.0])
    assert prony_seed(t, small)[0] == math.ldexp(prony[0], ky)
    assert abs(prony[0] - np.max(np.abs(y))) > 1.0e-3  # not the fallback amplitude


@pytest.mark.parametrize("curve", ["offset", "two_scale_grid", "noise_floor"])
@pytest.mark.parametrize("kt,ky", [(-333, 960), (40, -900)])
def test_selection_and_rate_are_the_same_floats_in_binary_units(
    curve: str, kt: int, ky: int
) -> None:
    t, y = (_T, _noise_floor()) if curve == "noise_floor" else _CURVES[curve][:2]
    rate, model = _selected(curve)
    rate_c, model_c = rx._dominant_rate(np.ldexp(t, kt), np.ldexp(y, ky))
    assert model_c == model
    assert math.isfinite(rate) and rate_c == math.ldexp(rate, -kt)


# --------------------------------------------------------------------------
# Decimal units
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(_MODELS))
def test_solver_variables_are_dimensionless(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """What SciPy's absolute tolerances act on: the start vector and the residual
    it is handed do not move when both units change by a factor that is NOT a
    power of two (1.7 would survive the binary rescaling alone)."""
    from liouscope.fitting import gls

    handed: list[np.ndarray] = []
    real = gls.least_squares

    def spy(fun, x0, **kw):
        handed.append(np.concatenate([np.asarray(x0), fun(np.asarray(x0))]))
        return real(fun, x0, **kw)

    monkeypatch.setattr(gls, "least_squares", spy)
    t, y, _ = _CURVES["single"]
    model = _MODELS[name]
    p0 = np.array({"M0": [0.8, 0.4], "M1": [0.8, 0.4, 0.1], "M2": [0.5, 0.3, 0.5, 1.5],
                   "M3a": [0.8, 0.1, 0.4], "M3b": [0.8, 0.4, 0.3, 0.1]}[name])
    c = 1.7
    amplitude = np.asarray(AMPLITUDE_PARAMS[model], dtype=int)
    rate = np.asarray(RATE_PARAMS[model], dtype=int)
    fit_gls_ar1(model, t, y, p0, n_iters=1, max_nfev=3)
    fit_gls_ar1(model, c * t, c * y, p0 * c ** (amplitude - rate), n_iters=1, max_nfev=3)
    natural, other = handed
    assert np.any(natural[: p0.size] != p0)  # positive control: not the caller's vector
    # A dozen roundings, each relative to a value of order one.
    assert other == pytest.approx(natural, rel=0.0, abs=64 * float(np.finfo(float).eps))


def test_bands_use_the_car1_rate_in_the_time_unit_of_the_grid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On a two-scale grid the band whitens with ``exp(-theta dt)``."""
    t, y, _ = _CURVES["two_scale_grid"]
    c = math.ldexp(1.0, 40)
    bands: list[tuple[float, ...]] = []
    real = rx._loglik_rounding_band

    def spy(*args):
        out = real(*args)
        bands.append((*args, *out))
        return out

    monkeypatch.setattr(rx, "_loglik_rounding_band", spy)

    def select(scale: float):
        bands.clear()
        fits = {name: rx._fit_with_model(name, scale * t, y)[0] for name in ("M0", "M1", "M2")}
        assert all(math.isfinite(f.residual_theta_car1) for f in fits.values())
        return rx._select_model(fits, scale * t, y, 1.0e-9), list(bands)

    natural, other = select(1.0), select(c)
    assert natural[1] and other == natural


@pytest.mark.parametrize("curve", list(_CURVES))
@pytest.mark.parametrize(
    "ct,cy",
    [(1.0e12, 1.0), (1.0, 1.0e-170), (1.0e-6, 1.0e150)],
)
def test_selection_and_rate_do_not_depend_on_decimal_units(
    curve: str, ct: float, cy: float
) -> None:
    """Before: ``single`` selected M2 at t x 1e12 and y x 1e-170, ``offset``
    was INDETERMINATE there, and every curve was ``"none"`` from 1e100 on."""
    t, y, expected = _CURVES[curve]
    rate, model = _selected(curve)
    assert model == expected  # positive control on the fixture
    rate_c, model_c = rx._dominant_rate(ct * t, cy * y)
    assert model_c == model
    assert rate_c * ct == pytest.approx(rate, rel=_RATE_RTOL)


@functools.cache
def _v5_layer(scale: float):
    system = v5_jaynes_cummings()
    generator = np.asarray(system.L) * scale
    return rx.compute_relaxation_layer(
        generator, rho_initial=system.rho_initial,
        rho_steady_state=steady_state(generator), bootstrap_B=20, seed=0,
    )


@pytest.mark.parametrize("c", [1.0e-12, 1.0e-6])
def test_relaxation_layer_does_not_depend_on_the_rate_unit(c: float) -> None:
    """The public path on validation system V5, generator in rate unit ``c``.
    Before: INDETERMINATE without a rate at 1e-12, ``beta_D`` 1.2 % off at 1e-6."""
    ref, other = _v5_layer(1.0), _v5_layer(c)
    assert ref.aicc_model == "M3b" and other.aicc_model == ref.aicc_model
    assert other.linear_fit_model == ref.linear_fit_model
    assert other.interval_method == ref.interval_method
    # The generator, its steady state and the trajectory are recomputed in the
    # new unit, so the curves differ by their own rounding. Measured: 6e-8.
    assert other.beta_D / c == pytest.approx(ref.beta_D, rel=1.0e-5)
    assert other.beta_D_linear / c == pytest.approx(ref.beta_D_linear, rel=1.0e-5)
    assert np.asarray(other.bca_ci_beta) / c == pytest.approx(ref.bca_ci_beta, rel=1.0e-5)


# --------------------------------------------------------------------------
# Interval, jackknife, holdout
# --------------------------------------------------------------------------


@pytest.mark.parametrize("kt,ky", [(40, 0), (0, 500), (0, -900), (400, -300), (-400, 0)])
def test_bootstrap_interval_is_the_same_floats_in_binary_units(kt: int, ky: int) -> None:
    """``x 2**500`` had no fit at all (magnitude cap). ``t x 2**400`` puts the
    cubes of the jackknife deviations at 2**-1200, below float64."""
    t, y, _ = _CURVES["single"]
    t, y = t[:40], y[:40]
    p0 = np.array([0.9, 0.5])

    def interval(tt: np.ndarray, yy: np.ndarray, start: np.ndarray):
        samples, theta = parametric_bootstrap(
            M0, tt, yy, start, B=25, rng=np.random.default_rng(3)
        )
        jackknife = _jackknife(M0, tt, yy, theta, None)
        return samples, theta, bca_ci(samples, theta, jackknife_estimates=jackknife)

    samples, theta, ci = interval(t, y, p0)
    s2, th2, ci2 = interval(np.ldexp(t, kt), np.ldexp(y, ky), _in_units(M0, p0, kt, ky))
    assert np.array_equal(th2, _in_units(M0, theta, kt, ky))
    assert np.array_equal(s2, _in_units(M0, samples, kt, ky))
    assert np.array_equal(ci2.T, _in_units(M0, ci.T, kt, ky))
    # Positive controls: a spread, and an acceleration that moves the interval.
    assert np.all(ci[:, 1] > ci[:, 0])
    assert not np.array_equal(ci, bca_ci(samples, theta))


def test_bootstrap_refuses_a_residual_scale_the_callers_unit_cannot_hold() -> None:
    """The refusal of issue #135 stays a statement about the caller's unit."""
    t, y, _ = _CURVES["single"]
    y = np.ldexp(np.exp(-0.6 * t) + 1.0e-9 * _noise(1), -1040)
    with pytest.raises(RuntimeError, match="no representable residual scale"):
        parametric_bootstrap(M0, t, y, np.array([2.0**-1040, 0.6]), B=4)


@pytest.mark.parametrize("kt,ky", [(40, 0), (0, 500), (0, -600), (-300, 700)])
@pytest.mark.parametrize("curve,accepted", [("single", True), ("two_rate", False)])
def test_holdout_verdict_is_the_same_in_binary_units(
    curve: str, accepted: bool, kt: int, ky: int
) -> None:
    """``x 2**-600`` squared to an RMSE of 0, ``x 2**500`` had no fit."""
    t, y, _ = _CURVES[curve]
    # A single exponential forced through zero at the tail fails on "two_rate"
    # only when it is held to a tighter gate; the ratio is what must not move.
    delta = 0.5 if accepted else -0.999
    p0 = np.array([0.9, 0.5])
    a = holdout_validate(M0, t, y, p0, delta=delta)
    b = holdout_validate(
        M0, np.ldexp(t, kt), np.ldexp(y, ky), _in_units(M0, p0, kt, ky), delta=delta
    )
    assert a.fit_success and a.accept is accepted and a.train_rmse > 0.0
    assert (b.accept, b.ratio, b.fit_success) == (a.accept, a.ratio, a.fit_success)
    assert b.train_rmse == math.ldexp(a.train_rmse, ky)
    assert b.holdout_rmse == math.ldexp(a.holdout_rmse, ky)


# --------------------------------------------------------------------------
# Bounds, limits, and what is deliberately not covered
# --------------------------------------------------------------------------


@pytest.mark.parametrize("model_name", ["M0", "M2"])
@pytest.mark.parametrize("kt,ky", [(0, 0), (40, 0), (0, 500), (-300, -300)])
def test_bounds_are_in_the_callers_units(model_name: str, kt: int, ky: int) -> None:
    """An active bound is met in the caller's units, an infinite one is none."""
    t, y, _ = _CURVES["two_rate"]
    model = _MODELS[model_name]
    p0 = np.array([0.9, 0.3] if model_name == "M0" else [0.9, 0.3, 0.4, 2.0])
    lo = np.array([0.0, 0.1] if model_name == "M0" else [0.0, 0.1, 0.0, 0.1])
    hi = np.array([np.inf, 0.4] if model_name == "M0" else [np.inf, 0.4, np.inf, np.inf])

    def fit(kt: int, ky: int):
        return fit_gls_ar1(
            model, np.ldexp(t, kt), np.ldexp(y, ky), _in_units(model, p0, kt, ky),
            bounds=(_in_units(model, lo, kt, ky), _in_units(model, hi, kt, ky)),
        )

    out = fit(kt, ky)
    assert out.success
    assert out.params[1] <= math.ldexp(0.4, -kt)
    assert out.params[1] * 2.0**kt == pytest.approx(0.4, rel=1.0e-6)  # active
    assert np.array_equal(out.params, _in_units(model, fit(0, 0).params, kt, ky))


def test_a_parameter_float64_cannot_hold_is_not_a_success() -> None:
    """Data up to 1e300 away from ``t = 0``: the amplitude AT zero is e**20 times
    larger, 4.9e308. The fit exists in reference units, its result does not."""
    t = np.linspace(20.0, 25.0, 64)
    y = 1.0e300 * np.exp(-(t - 20.0))
    ref = fit_gls_ar1(M0, t, y / 1.0e300, np.array([1.7e8, 1.0]))
    assert ref.success and ref.params[1] == pytest.approx(1.0, rel=1.0e-6)
    with pytest.warns(RuntimeWarning, match="not representable as float64 in the caller's units"):
        out = fit_gls_ar1(M0, t, y, np.array([1.7e308, 1.0]))
    assert not out.success


def _two_term_curve(noise: float) -> tuple[np.ndarray, np.ndarray]:
    u = np.linspace(0.0, 5.0, 64)
    rng = np.random.default_rng(3)
    return u, (1.0 + 0.4 * u) * np.exp(-u) + noise * rng.standard_normal(u.size)


def test_a_slope_lost_to_underflow_is_not_a_success() -> None:
    u, y = _two_term_curve(1.0e-3)
    p0 = np.array([1.0, 0.4, 1.0])
    assert fit_gls_ar1(M3a, u, y, p0).success
    t, small = u * 1.0e200, y * 1.0e-200
    with pytest.warns(RuntimeWarning, match="not representable as float64"):
        out = fit_gls_ar1(M3a, t, small, np.array([1.0e-200, 0.0, 1.0e-200]))
    assert not out.success
    assert out.params[1] == 0.0


def test_underflow_at_the_resolution_of_the_data_keeps_the_fit() -> None:
    # The curve itself sits on the subnormal grid (issue #135).
    u, y = _two_term_curve(1.0e-3)
    units = fit_units(M3a, 3, u, y * 1.0e-318)
    assert units is not None
    p = np.array([1.1, 0.4321, 0.987654321])
    exported, held = units.params_out(p)
    assert held
    assert not np.array_equal(units.params_in(exported), p)
    assert units.describes(M3a, units.t_in(u), p)


def test_bootstrap_refuses_a_slope_lost_to_underflow() -> None:
    u, y = _two_term_curve(1.0e-3)
    with pytest.raises(RuntimeError, match="not representable"):
        parametric_bootstrap(
            M3a, u * 1.0e200, y * 1.0e-200, np.array([1.0e-200, 0.0, 1.0e-200]), B=5
        )


def test_a_residual_rate_float64_cannot_hold_is_not_a_success() -> None:
    rng = np.random.default_rng(5)
    noise = np.zeros(_TWO_SCALE.size)
    for i in range(1, noise.size):
        keep = math.exp(-2.0 * (_TWO_SCALE[i] - _TWO_SCALE[i - 1]))
        noise[i] = keep * noise[i - 1] + math.sqrt(1.0 - keep**2) * rng.standard_normal()
    y = np.exp(-0.05 * _TWO_SCALE) + 0.02 * noise
    plain = fit_gls_ar1(M0, _TWO_SCALE, y, np.array([1.0, 0.05]))
    assert plain.success
    assert np.isfinite(plain.theta_car1)
    t = _TWO_SCALE * 1.0e-309
    with pytest.warns(RuntimeWarning, match=r"CAR\(1\) rate"):
        out = fit_gls_ar1(M0, t, y, np.array([1.0, 5.0e307]))
    assert np.all(np.isfinite(out.params))
    assert not out.success


# --------------------------------------------------------------------------
# A result can be evaluated by the caller
# --------------------------------------------------------------------------


@pytest.mark.parametrize("scale", [1.0e150, -1.0e150, 1.0e300, 1.0e-300])
@pytest.mark.parametrize("name", list(_MODELS))
def test_a_successful_fit_is_reproduced_by_the_public_model(name: str, scale: float) -> None:
    """PR #218 review, gls.py:524. ``y - M0(t, fit.params)`` gave a relative
    residual of 1 above 1e100: the optimiser's cap acted on the evaluation."""
    curves = {"M0": "single", "M1": "offset", "M2": "two_rate", "M3b": "osc"}
    if name == "M3a":
        t = np.linspace(0.0, 5.0, 80)
        y = (1.0 + 0.4 * t) * np.exp(-t) + _noise(3)
    else:
        t, y, _ = _CURVES[curves[name]]
    p0 = _SEEDS["prony" if name == "M3b" else name](t, scale * y)
    fit = fit_gls_ar1(_MODELS[name], t, scale * y, p0)
    assert fit.success
    predicted = _MODELS[name](t, fit.params)
    assert np.max(np.abs(y - predicted / scale - fit.residuals / scale)) < 1.0e-12
    assert np.linalg.norm(fit.residuals / scale) < 0.02 * np.linalg.norm(y)


def test_a_curve_the_public_model_cannot_form_is_not_a_success() -> None:
    """Every parameter is finite, but ``A + B t`` leaves float64 at the end of
    the window, before the exponential brings the product back."""
    t = np.linspace(0.0, 5.0, 80)
    y = (1.0 + t) * np.exp(-t) + _noise(3)
    p0 = np.array([1.0, 1.0, 1.0])
    assert fit_gls_ar1(M3a, t, y, p0).success
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = fit_gls_ar1(M3a, t, 1.0e308 * y, p0 * [1.0e308, 1.0e308, 1.0])
    assert np.all(np.isfinite(out.params))
    assert not out.success
    assert any("not representable as float64" in str(w.message) for w in caught)


def test_the_magnitude_cap_belongs_to_the_optimiser() -> None:
    t = np.array([0.0, 1.0])
    p = np.array([1.0e150, 0.5])
    assert M0(t, p) == pytest.approx([1.0e150, 1.0e150 * math.exp(-0.5)], rel=1.0e-15)
    with probe_limits():
        assert np.array_equal(M0(t, p), [1.0e100, 1.0e100])
    assert M0(t, p)[0] == 1.0e150


# --------------------------------------------------------------------------
# Late windows: amplitudes at ``t = 0`` far above the curve
# --------------------------------------------------------------------------

_U = np.linspace(0.0, 5.0, 64)
_LATE = {
    "M0": lambda u: np.exp(-u),
    "M1": lambda u: np.exp(-u) + 0.2,
    "M2": lambda u: np.exp(-0.95 * u) - 0.9 * np.exp(-3.02 * u),
    "M3a": lambda u: (1.0 + 0.4 * u) * np.exp(-u),
    "M3b": lambda u: np.exp(-u) * np.cos(2.0 * u + 0.3),
}


def _late(name: str, start: float, scale: float) -> tuple[np.ndarray, np.ndarray]:
    noise = np.random.default_rng(3).standard_normal(_U.size)
    # On the grid as rounded: the curve belongs to ``t - start``, not to ``_U``.
    t = start + _U
    return t, scale * (_LATE[name](t - start) + 1.0e-3 * noise)


@pytest.mark.parametrize(
    "start,scale",
    [(400.0, 1.0e-170), (715.0, 1.0e-300), (715.0, 1.0e-10), (900.0, 1.0e-300)],
)
@pytest.mark.parametrize("name", ["M0", "M3b"])
def test_late_window_fit_equals_the_fit_at_the_origin(
    name: str, start: float, scale: float
) -> None:
    """PR #218 review, gls.py:274. ``A`` is the value at ``t = 0``, ``exp(715)``
    times the curve. Oracle: the same samples on the window moved to 0, where
    the amplitude is of order one."""
    t, y = _late(name, start, scale)
    seed = _SEEDS["prony" if name == "M3b" else name]
    near = fit_gls_ar1(_MODELS[name], t - start, y, seed(t - start, y))
    p0 = seed(t, y)
    assert np.all(np.isfinite(p0))
    late = fit_gls_ar1(_MODELS[name], t, y, p0)
    assert near.success and late.success
    assert late.params[1] == pytest.approx(near.params[1], rel=1.0e-5)
    assert np.linalg.norm(late.residuals / scale) == pytest.approx(
        np.linalg.norm(near.residuals / scale), rel=1.0e-6
    )
    again = (y - _MODELS[name](t, late.params)) / scale
    assert np.max(np.abs(again - late.residuals / scale)) < 1.0e-9


@pytest.mark.parametrize("start", [715.0, 900.0])
def test_prony_seed_describes_a_late_window(start: float) -> None:
    """The fit can recover from a bad seed, so the seed is judged by itself: the
    curve it gives is the one the seed of the same window at 0 gives."""
    t, y = _late("M3b", start, 1.0e-300)
    near = np.asarray(prony_seed(t - start, y))
    late = np.asarray(prony_seed(t, y))
    expected = M3b(t - start, near) * 1.0e300
    assert np.max(np.abs(expected)) > 0.5
    assert np.max(np.abs(M3b(t, late) * 1.0e300 - expected)) < 1.0e-8


def _moved(name: str, p: np.ndarray, start: float) -> np.ndarray:
    """Parameters of the same curve when its window is moved from 0 to ``start``."""
    q = np.array(p, dtype=float)
    if name == "M2":
        q[[0, 2]] *= np.exp(q[[1, 3]] * start)
    elif name == "M3a":
        q[:2] = np.array([q[0] - q[1] * start, q[1]]) * np.exp(q[2] * start)
    else:
        q[0] *= np.exp(q[1] * start)
        if name == "M3b":
            q[3] -= q[2] * start
    return q


@pytest.mark.parametrize("name", list(_LATE))
def test_every_model_holds_its_optimum_on_a_late_window(name: str) -> None:
    """A start far from the optimum is a matter of convergence (M1, M2 and M3a
    are ill-conditioned there: ``A`` follows the rate as ``exp(rate * start)``).
    That the optimum itself is a successful fit is a matter of representation."""
    start, scale = 230.0 if name == "M2" else 600.0, 1.0e-270
    t, y = _late(name, start, scale)
    first = _SEEDS["prony" if name == "M3b" else name](t - start, y)
    near = fit_gls_ar1(_MODELS[name], t - start, y, first)
    assert near.success
    late = fit_gls_ar1(_MODELS[name], t, y, _moved(name, near.params, start))
    assert late.success
    assert np.linalg.norm(late.residuals / scale) == pytest.approx(
        np.linalg.norm(near.residuals / scale), rel=1.0e-3
    )
    again = (y - _MODELS[name](t, late.params)) / scale
    assert np.max(np.abs(again - late.residuals / scale)) < 1.0e-9


@pytest.mark.parametrize("kt,ky", [(0, 300), (0, 900), (40, 0), (-333, 450)])
def test_late_window_fit_is_the_same_floats_in_binary_units(kt: int, ky: int) -> None:
    t, y = _late("M0", 715.0, 1.0e-300)
    p0 = initial_guess_m0(t, y)
    a = fit_gls_ar1(M0, t, y, p0)
    c0 = initial_guess_m0(np.ldexp(t, kt), np.ldexp(y, ky))
    assert np.array_equal(c0, _in_units(M0, p0, kt, ky))
    b = fit_gls_ar1(M0, np.ldexp(t, kt), np.ldexp(y, ky), c0)
    assert a.success and b.success and not np.any(a.params == p0)
    assert np.array_equal(b.params, _in_units(M0, a.params, kt, ky))
    assert np.array_equal(b.residuals, np.ldexp(a.residuals, ky))


def test_late_window_bounds_are_in_the_callers_units() -> None:
    t, y = _late("M0", 715.0, 1.0e-300)
    free = fit_gls_ar1(M0, t, y, initial_guess_m0(t, y))
    low = 1.01 * free.params[0]
    held = fit_gls_ar1(
        M0, t, y, np.array([1.1 * low, free.params[1]]),
        bounds=(np.array([low, 0.0]), np.array([np.inf, 5.0])),
    )
    assert held.success and held.params[0] >= low
    assert held.params[0] == pytest.approx(low, rel=1.0e-6)  # active


def test_late_window_reaches_bootstrap_holdout_and_selection() -> None:
    t, y = _late("M0", 715.0, 1.0e-300)
    p0 = initial_guess_m0(t, y)
    fit = fit_gls_ar1(M0, t, y, p0)
    refusal = ""
    samples = theta = np.full((1, 2), np.nan)
    try:
        samples, theta = parametric_bootstrap(
            M0, t, y, p0, B=15, rng=np.random.default_rng(3)
        )
    except RuntimeError as exc:
        refusal = str(exc)
    assert refusal == ""
    assert np.all(np.isfinite(samples))
    assert theta[1] == pytest.approx(fit.params[1], rel=1.0e-5)
    assert 0.0 < samples[:, 1].std() < 0.01
    result = holdout_validate(M0, t, y, p0)
    assert result.fit_success and result.accept
    near = holdout_validate(M0, t - 715.0, y * 1.0e300, np.array([1.0, 1.0]))
    assert result.ratio == pytest.approx(near.ratio, rel=1.0e-3)
    rate, model = rx._dominant_rate(t, y)
    assert model == "M0" and rate == pytest.approx(1.0, rel=2.0e-3)
    assert rx._dominant_rate(t, np.ldexp(y, 300)) == (rate, model)


def test_ranking_compares_far_amplitudes_with_the_curve() -> None:
    """The rounding band is the data error relative to the RESIDUAL of a fit. With
    an amplitude clipped at the float64 limit that residual is the whole curve,
    and an error ten times the noise still looked resolved."""
    t, y = _late("M3b", 715.0, 1.0e-300)
    fits = {name: rx._fit_with_model(name, t, y)[0] for name in ("M0", "M3b")}
    assert fits["M3b"].success and fits["M0"].aicc > fits["M3b"].aicc
    assert rx._select_model(fits, t, y, 1.0e-316)[0] == "M3b"
    assert rx._select_model(fits, t, y, 1.0e-302) == ("M0", ("M0", "M3b"))


def test_a_far_amplitude_is_its_own_solver_unit() -> None:
    """SciPy squares its variables: ``2**500`` does not survive its ``xtol`` test.
    An offset that starts at zero has no size and keeps the unit of the curve."""
    peak = 2.0**-400
    for model, p in (
        (M1, [2.0**500, 1.0, 0.0]), (M2, [2.0**500, 1.0, 0.0, 3.0]),
        (M3a, [0.0, -(2.0**500), 1.0]), (M1, [2.0**-70, 1.0, peak]),
    ):
        params = np.array(p)
        scaling = solver_scale(model, _U, peak, params)
        assert scaling is not None
        z = params / np.asarray(scaling[0])
        assert np.all(np.isfinite(z)), model.__name__
        plain = solver_scale(model, _U, peak)
        assert plain is not None
        amplitude = np.asarray(AMPLITUDE_PARAMS[model])
        far = amplitude & (np.abs(params) > 2.0**300)
        assert np.all(np.abs(z[far]) == 1.0), model.__name__
        assert np.array_equal(np.asarray(scaling[0])[~far], np.asarray(plain[0])[~far])


@pytest.mark.parametrize("start,scale", [(0.0, 1.0), (300.0, 1.0e-120), (715.0, 1.0e-300)])
def test_continued_optimisation_reaches_the_optimum_on_a_late_window(
    start: float, scale: float
) -> None:
    """The solver error of the AICc comparison. ``0`` (unknown) or the start value
    (no step taken) would each move the selection."""
    t, y = _late("M0", start, scale)
    best = fit_gls_ar1(M0, t, y, initial_guess_m0(t, y)).params
    off = best * [1.002, 1.0]

    def norm(p: np.ndarray) -> float:
        return float(np.linalg.norm((y - M0(t, p)) / scale))

    reached = rx._attainable_residual_norm(M0, t, y, off, lambda v: v) / scale
    assert norm(off) > 1.1 * norm(best)
    assert reached == pytest.approx(norm(best), rel=1.0e-2)


def test_data_error_of_a_subnormal_curve_is_one_step_of_its_grid() -> None:
    """``u max|y|`` rounds to zero below 4.5e-308; then nothing was a tie."""
    curve = np.exp(-_U)
    tiny = float(np.finfo(float).smallest_subnormal)
    u = 0.5 * float(np.finfo(float).eps)

    def level(c: np.ndarray) -> float:
        return rx._curve_data_error(c, d=1, formation_scale=0.0)

    assert level(curve) == u
    assert level(1.0e-300 * curve) == u * 1.0e-300
    assert level(1.0e-310 * curve) == level(1.0e-322 * curve) == tiny
    assert level(0.0 * curve) == 0.0


def test_models_keep_their_digits_where_the_exponential_is_subnormal() -> None:
    """Oracle: 50-digit decimal arithmetic. The plain product is 1 % off at
    ``x = -740`` and zero at ``x = -800``."""
    with decimal.localcontext() as ctx:
        ctx.prec = 50
        amplitude = 1.0e300
        for x in (700.0, 709.0, 740.0, 800.0, 1300.0):
            exact = decimal.Decimal(amplitude) * (-decimal.Decimal(x)).exp()
            got = M0(np.array([x]), np.array([amplitude, 1.0]))[0]
            assert abs(decimal.Decimal(float(got)) / exact - 1) < decimal.Decimal("1e-13")


@pytest.mark.parametrize("x", [-1500.0, -701.0, -3.0, 0.0, 700.0, 715.0, 1900.0])
def test_exp_parts(x: float) -> None:
    m, k = exp_parts(x)
    with decimal.localcontext() as ctx:
        ctx.prec = 50
        exact = decimal.Decimal(x).exp()
        got = decimal.Decimal(m) * decimal.Decimal(2) ** k
        assert abs(got / exact - 1) < decimal.Decimal("1e-12")
    assert (k == 0) == (abs(x) <= 700.0)


def test_a_foreign_callable_need_not_be_hashable() -> None:
    @dataclasses.dataclass
    class Decay:
        offset: float = 0.0

        def __call__(self, t: np.ndarray, p: np.ndarray) -> np.ndarray:
            return self.offset + p[0] * np.exp(-p[1] * t)

    model = Decay()
    with pytest.raises(TypeError):
        hash(model)
    y = np.exp(-0.7 * _T) + 1.0e-3 * _noise(1)
    out = fit_gls_ar1(model, _T, y, np.array([0.8, 0.5]))
    assert out.success
    assert out.params[1] == pytest.approx(0.7, rel=0.02)
    assert solver_scale(model, _T, 1.0) is None


def test_a_foreign_callable_stays_in_the_callers_units() -> None:
    """Boundary: nothing is known about the dimension of its parameters."""
    seen: list[float] = []

    def model(t: np.ndarray, p: np.ndarray) -> np.ndarray:
        seen.append(float(t[-1]))
        return p[0] * np.exp(-p[1] * t)

    assert fit_units(model, 2, _T, _CURVES["single"][1]) is None
    assert solver_scale(model, _T, 1.0) is None
    fit = fit_gls_ar1(model, 8.0 * _T, _CURVES["single"][1], np.array([0.9, 0.05]))
    assert fit.success and set(seen) == {80.0}
    # A library model with a parameter vector of the wrong length is no library fit.
    assert fit_units(M0, 3, _T, _CURVES["single"][1]) is None


def test_reference_units_on_the_edges() -> None:
    assert unit_exponents(np.linspace(0.0, 5.0, 9), np.array([1.0, -0.5])) == (0, 0)
    # The window is ``[4, 8)`` and the peak ``[1, 2)``; both ends.
    below = np.nextafter
    assert unit_exponents(np.array([0.0, 4.0]), np.array([1.0]))[0] == 0
    assert unit_exponents(np.array([0.0, below(4.0, 0.0)]), np.array([1.0]))[0] == -1
    assert unit_exponents(np.array([0.0, 8.0]), np.array([1.0]))[0] == 1
    assert unit_exponents(np.array([0.0, 4.0]), np.array([-2.0]))[1] == 1
    assert unit_exponents(np.array([0.0, 4.0]), np.array([below(1.0, 0.0)]))[1] == -1
    # A span beyond the float64 range, a subnormal curve.
    assert unit_exponents(np.array([-1.5e308, 1.5e308]), np.array([5.0e-324])) == (1022, -1074)
    # No unit where the data define none.
    for t, y in (
        (np.array([]), np.array([])),
        (np.array([1.0]), np.array([0.0])),
        (np.array([2.0, 2.0]), np.array([0.0, 0.0])),
        (np.array([0.0, np.nan]), np.array([1.0, np.inf])),
        (np.array([0.0, np.inf]), np.array([np.nan, 1.0])),
    ):
        assert unit_exponents(t, y) == (0, 0)


@pytest.mark.parametrize("name", ["M0", "M1", "M3a", "M3b"])
def test_canonical_window_keeps_the_historical_variables(name: str) -> None:
    """On ``span = 5``, ``max|y| = 1`` units and solver variables are the
    identity: those fits are the ones published before."""
    t = np.linspace(0.0, 5.0, 64)
    y = np.exp(-t)
    model = _MODELS[name]
    n = len(AMPLITUDE_PARAMS[model])
    units = fit_units(model, n, t, y)
    assert units is not None and (units.time, units.amplitude) == (0, 0)
    assert not np.any(units.params)
    scaling = solver_scale(model, t, 1.0)
    assert scaling is not None and scaling[1] == "jac"
    assert np.array_equal(np.asarray(scaling[0]), np.ones(n))
