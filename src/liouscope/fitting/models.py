"""Fit hierarchy M0 ... M3b (Spec Teil 10).

* M0  : ``A * exp(-alpha t)`` -- baseline primitive
* M1  : ``A * exp(-alpha t) + C`` -- offset (often numerical artifact)
* M2  : ``A1 * exp(-beta1 t) + A2 * exp(-beta2 t)`` -- biexponential
* M3a : ``(A + B t) * exp(-alpha t)`` -- Jordan block / LEP signature
* M3b : ``A * exp(-beta t) * cos(omega t + phi)`` -- oscillatory exponential

These are **not nested** in general (anchor F). Use AICc (with N_eff
correction) to compare them, never likelihood-ratio tests.
"""

from __future__ import annotations

import contextlib
import contextvars
from collections.abc import Callable, Iterator

import numpy as np

from .units import (
    FAR_EXPONENT,
    MAX_PARAM_EXPONENT,
    FitUnits,
    exp_parts,
    far_exponent,
    shift,
    unit_exponents,
)

ModelFunc = Callable[[np.ndarray, np.ndarray], np.ndarray]

# ``np.exp`` overflows for float64 arguments above ~709.78. During least-squares
# optimisation the solver freely probes parameter values that are physically
# meaningless (a NEGATIVE decay rate, say), and on a long time grid -- which is
# exactly what a slow generator in small rate units produces, e.g. t up to 5e10
# for the issue-#108 rescaling tests -- that probe overflows.
#
# Overflow is not a harmless log line here: the project runs pytest with
# ``filterwarnings = ["error"]``, and more importantly ``inf``/``nan`` residuals
# give the optimiser no gradient information to step back from, so the failure
# mode is silent non-convergence on legitimate physical input rather than a
# clean rejection of the bad probe.
#
# Capping the exponent from ABOVE keeps every model finite over the whole real
# line while changing nothing in the regime where models are actually fitted:
# a decaying model has exponent <= 0, so this bound is unreachable and the value
# is bit-identical to the unclipped one.
#
# The bound is 345, not the ~709 where ``np.exp`` itself overflows, because
# saturating exp is not sufficient on its own: M3a multiplies it by the
# polynomial prefactor ``(A + B t)``, so a clip at 709 turns an exp overflow
# into a *multiply* overflow one line later. ``exp(345) ~ 4.6e149`` leaves ~158
# decades of headroom for the prefactor, which covers any t and B a fit can
# plausibly see (``B t ~ 5e8`` on the longest grid used here).
#
# The cap is deliberately ONE-SIDED. Clipping the negative side too would
# corrupt genuine, perfectly representable decay: ``exp(-400) = 1.9e-174``
# would be reported as ``exp(-345) = 1.5e-150``, a factor of 1e24 too large,
# growing past 1e150 by exponent -700. Every model would acquire an artificial
# constant tail that distorts residuals, fitted offsets and AICc on
# high-dynamic-range trajectories -- trading an overflow for a silent bias.
# Underflow needs no guard: it is exact in the limit (``exp(-800) -> 0.0``) and
# NumPy's default error state ignores it, so no warning is promoted.
_EXP_CLIP: float = 345.0

# Capping the exponent bounds ``exp``, but not the MODEL: M3a multiplies it by
# ``(A + B t)``, whose magnitude is unbounded in the parameters, so on a long
# grid the product still reaches ~1e160 -- and least-squares then squares it
# inside its own normal equations, overflowing in SciPy's ``trf`` rather than
# in this module. Bounding the returned value closes that off independently of
# the prefactor structure: any model value a real fit produces is of order the
# data (O(1) here), so 1e100 is unreachable in the well-conditioned regime and
# still leaves ~1e108 of headroom for the solver's squared quantities.
#
# It is an ABSOLUTE number, so it belongs to the optimiser, which works in
# reference units (``fitting.units``), and not to the public models: a curve of
# 1e150 is fitted there, and ``M0(t, fit.params)`` in the caller's units has to
# return that curve, not the cap. Outside ``probe_limits`` the models are bounded
# only by what float64 holds.
_MODEL_CLIP: float = 1.0e100
_FLOAT_MAX: float = float(np.finfo(float).max)
_PROBING: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "liouscope_model_probing", default=False
)


@contextlib.contextmanager
def probe_limits() -> Iterator[None]:
    """Evaluate the models for an optimiser: values capped at ``_MODEL_CLIP``,
    so that the squares of any probe stay finite."""
    token = _PROBING.set(True)
    try:
        yield
    finally:
        _PROBING.reset(token)


# Both guards above keep an out-of-range probe FINITE, which is what the
# optimiser needs -- but a finite constant is also FLAT, and a flat region
# satisfies a gradient-based convergence test for entirely the wrong reason.
# Measured (issue #118 finding 9): ``fit_gls_ar1(M0, t in [0, 1e10],
# y = exp(-5t/1e10), p0 = [1, -1])`` returns ``success=True`` with the START
# vector unchanged and a residual norm of 7.9e100 -- ``exp(+1e10)`` saturates,
# every partial derivative is exactly zero, and ``least_squares`` reports
# "gradient is small" at a point 100 decades from the data.
#
# The saturation itself is right and stays. What was missing is that the caller
# could not tell it had happened. The watcher below is installed only around
# the FINAL evaluation of a fit: probes the optimiser generates on its way are
# exactly what the caps exist for, whereas LANDING on the plateau means the
# reported optimum is an artefact of the cap. Zero cost when no watcher is
# installed -- the guards do not even look at their arguments.
_SATURATION: contextvars.ContextVar[set[str] | None] = contextvars.ContextVar(
    "liouscope_model_saturation", default=None
)


@contextlib.contextmanager
def saturation_watch() -> Iterator[set[str]]:
    """Record which magnitude guards fired while models are evaluated.

    The set is empty unless a model evaluated inside the block hit the exponent
    cap or the model-magnitude cap (both in force inside the block, see
    :func:`probe_limits`). Re-entrant and thread/async safe: the
    binding is a :mod:`contextvars` variable, so concurrent bootstrap folds do
    not see each other's entries.
    """
    fired: set[str] = set()
    token = _SATURATION.set(fired)
    try:
        with probe_limits():
            yield fired
    finally:
        _SATURATION.reset(token)


def _note(kind: str, hit: np.ndarray | bool) -> None:
    fired = _SATURATION.get()
    if fired is not None and bool(np.any(hit)):
        fired.add(kind)


def _safe_exp(x: np.ndarray) -> np.ndarray:
    """``exp(x)`` with the exponent capped from above only.

    Bit-identical to ``np.exp`` for every ``x <= 345``, including the whole
    decaying range; saturating instead of overflowing to ``inf`` above it.
    """
    if _SATURATION.get() is not None:
        _note("exponent", x > _EXP_CLIP)
    result: np.ndarray = np.exp(np.minimum(x, _EXP_CLIP))
    return result


# Below this ``np.exp`` returns subnormals, and 0 from -745.2 on.
_EXP_SUBNORMAL: float = -708.0


def _decay(amplitude: np.ndarray | float, x: np.ndarray) -> np.ndarray:
    """``amplitude * exp(x)``, with full precision while the PRODUCT is normal.

    On a window hundreds of decay times after ``t = 0`` the exponential is
    subnormal and the amplitude compensates for it; the plain product then has
    the few digits of the subnormal (1 % at ``x = -740``). There the exponential
    is applied in two halves. Bit-identical for ``x >= -708``.
    """
    x = np.asarray(x, dtype=float)
    plain: np.ndarray = amplitude * _safe_exp(x)
    deep = x < _EXP_SUBNORMAL
    if not bool(np.any(deep)):
        return plain
    half = np.exp(0.5 * np.where(deep, x, 0.0))
    return np.where(deep, amplitude * half * half, plain)


def _bounded(result: np.ndarray) -> np.ndarray:
    """Clamp a model evaluation to a magnitude the optimiser can square safely
    (inside :func:`probe_limits`), or to the float64 range (outside).

    Symmetric, unlike :func:`_safe_exp`: model values are legitimately negative
    (M3b oscillates), and the bound is about the magnitude the solver must
    handle, not about the direction of decay.

    Non-finite intermediates are mapped to the bound rather than clipped: the
    factor MULTIPLICATION can itself overflow before this function sees the
    product (an unconstrained fit can probe an amplitude like ``1e200``, and
    ``1e200 * exp(345)`` is ``inf`` on arrival), and ``0 * inf`` yields NaN.
    Both mean "this probe is absurdly far from the data", so the honest finite
    encoding is the saturation value the optimiser steps away from — models
    are evaluated under a suppressed overflow errstate for the same reason.
    """
    cap = _MODEL_CLIP if _PROBING.get() else _FLOAT_MAX
    if _SATURATION.get() is not None:
        _note("magnitude", ~np.isfinite(result) | (np.abs(result) > cap))
    out: np.ndarray = np.nan_to_num(result, nan=cap, posinf=cap, neginf=-cap)
    clipped: np.ndarray = np.clip(out, -cap, cap)
    return clipped


def M0(t: np.ndarray, params: np.ndarray) -> np.ndarray:
    """``A * exp(-alpha t)``; params = (A, alpha)."""
    A, alpha = params
    with np.errstate(over="ignore", invalid="ignore"):
        return _bounded(_decay(A, -alpha * t))


def M1(t: np.ndarray, params: np.ndarray) -> np.ndarray:
    """``A * exp(-alpha t) + C``; params = (A, alpha, C)."""
    A, alpha, C = params
    with np.errstate(over="ignore", invalid="ignore"):
        return _bounded(_decay(A, -alpha * t) + C)


def M2(t: np.ndarray, params: np.ndarray) -> np.ndarray:
    """``A1 exp(-beta1 t) + A2 exp(-beta2 t)``; params = (A1, beta1, A2, beta2)."""
    A1, beta1, A2, beta2 = params
    with np.errstate(over="ignore", invalid="ignore"):
        return _bounded(_decay(A1, -beta1 * t) + _decay(A2, -beta2 * t))


def M3a(t: np.ndarray, params: np.ndarray) -> np.ndarray:
    """``(A + B t) exp(-alpha t)``; params = (A, B, alpha)."""
    A, B, alpha = params
    with np.errstate(over="ignore", invalid="ignore"):
        return _bounded(_decay(A + B * t, -alpha * t))


def M3b(t: np.ndarray, params: np.ndarray) -> np.ndarray:
    """``A exp(-beta t) cos(omega t + phi)``; params = (A, beta, omega, phi)."""
    A, beta, omega, phi = params
    with np.errstate(over="ignore", invalid="ignore"):
        return _bounded(_decay(A, -beta * t) * np.cos(omega * t + phi))


# Which parameters of each model carry the units of the curve. Every model is
# homogeneous of degree one in exactly these, ``model(t, D_c p) = c model(t, p)``
# with ``D_c`` multiplying the flagged entries by ``c`` (M3a's ``B`` is an
# amplitude per time). ``tests/test_pr193_model_selection_scale.py`` checks the
# homogeneity.
AMPLITUDE_PARAMS: dict[ModelFunc, tuple[bool, ...]] = {
    M0: (True, False),
    M1: (True, False, True),
    M2: (True, False, True, False),
    M3a: (True, True, False),
    M3b: (True, False, False, False),
}
# Which parameters carry the INVERSE time unit. Every model is invariant under
# ``t -> t / c`` together with ``D'_c p``, ``model(t / c, D'_c p) = model(t, p)``,
# where ``D'_c`` multiplies the flagged entries by ``c``: the decay rates and
# M3b's ``omega`` are rates, M3a's ``B`` is an amplitude per time (it is flagged
# in both tables), M3b's phase ``phi`` is dimensionless.
# ``tests/test_pr193_continuation_time_unit.py`` checks the invariance.
RATE_PARAMS: dict[ModelFunc, tuple[bool, ...]] = {
    M0: (False, True),
    M1: (False, True, False),
    M2: (False, True, False, True),
    M3a: (False, True, True),
    M3b: (False, True, True, False),
}


def _unit_flags(model: ModelFunc) -> tuple[tuple[bool, ...], tuple[bool, ...]] | None:
    """``(AMPLITUDE_PARAMS, RATE_PARAMS)`` of ``model``, ``None`` for a foreign
    callable. Compared by identity: a foreign callable need not be hashable."""
    for known, amplitude in AMPLITUDE_PARAMS.items():
        if known is model:
            return amplitude, RATE_PARAMS[known]
    return None


def fit_units(
    model: ModelFunc,
    n_params: int,
    t: np.ndarray,
    y: np.ndarray,
    params: np.ndarray | None = None,
) -> FitUnits | None:
    """The change of units that makes a fit of ``model`` to ``(t, y)``
    independent of the caller's units (see :mod:`liouscope.fitting.units`).

    ``params`` are the parameters (caller's units) that have to be representable
    in the reference units as well. They matter on a late window only: there the
    curve is put below ``[1, 2)`` by as much as the largest amplitude needs.

    ``None`` for a callable that is not one of M0 ... M3b: nothing is known
    about the dimension of its parameters, so it is fitted in the caller's
    units, as before.
    """
    flags = _unit_flags(model)
    if flags is None or len(flags[0]) != n_params:
        return None
    amplitude, rate = (np.asarray(f, dtype=int) for f in flags)
    e_t, e_y = unit_exponents(t, y)
    if params is not None:
        far = far_exponent(params, e_y * amplitude - e_t * rate, amplitude)
        e_y += max(0, far - MAX_PARAM_EXPONENT)
    return FitUnits(time=e_t, amplitude=e_y, params=e_y * amplitude - e_t * rate)


# Seed-rate floor as a DIMENSIONLESS decay depth over the fitted window, not an
# absolute rate (issue #108 class, fitting path). A decay rate is 1/time, so an
# absolute floor is tied to a choice of time unit: on a grid spanning t = 5e10 --
# which is exactly what a slow generator in small rate units produces -- the old
# absolute ``1e-3`` seed sat 1e7 above the true rate, placing the optimiser in a
# region where ``exp(-alpha t)`` has underflowed flat and offers no gradient. The
# fit then returned the floor itself as the "measured" rate, corrupting D5/D17
# while every other diagnostic looked healthy.
#
# ``alpha_floor = ALPHA_SEED_FLOOR_FRAC / t_span`` is the rate that decays by
# ~0.5 % across the whole window: slower than that is not distinguishable from a
# constant on this grid, which is the honest lower end for a SEED. It reproduces
# the historical ``1e-3`` exactly on the ``t_span = 5`` grids used throughout the
# suite, so seeds there are unchanged.
ALPHA_SEED_FLOOR_FRAC: float = 5.0e-3


def _time_span(t: np.ndarray) -> float:
    """Positive extent of a time grid, or ``0.0`` when it has none."""
    t = np.asarray(t, dtype=float)
    if t.size < 2:
        return 0.0
    span = float(np.max(t) - np.min(t))
    return span if np.isfinite(span) and span > 0.0 else 0.0


def _alpha_seed_floor(t: np.ndarray) -> float:
    """Smallest seed rate worth proposing on this grid (see the note above)."""
    span = _time_span(t)
    return ALPHA_SEED_FLOOR_FRAC / span if span > 0.0 else 1.0e-3


def initial_guess_m0(t: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Log-linear regression on positive samples (FIX-5).

    The positivity floor on the seeded rate scales with the time grid, so the
    seed tracks a pure change of rate units instead of pinning the optimiser to
    an absolute rate that may lie orders of magnitude above the true one.

    The regression runs in reference units (#206): ``lstsq`` drops a direction
    whose singular value is below ``eps * max(M, N)`` of the largest one, and
    the design columns are ``1`` and ``t``. Measured on ``2 exp(-0.6 t)``: with
    times x 1e-20 the slope was dropped (seed rate 0.0005, the floor), with times
    x 1e+20 the intercept (seed rate 0.497 at ``A = 1``).
    """
    e_t, e_y = unit_exponents(t, y)
    A_unit, e_A, alpha_unit = _log_linear_seed(
        shift(np.asarray(t, dtype=float), -e_t), shift(y, -e_y)
    )
    return np.array([float(shift(A_unit, e_A + e_y)), float(shift(alpha_unit, -e_t))])


def _log_linear_seed(t: np.ndarray, y: np.ndarray) -> tuple[float, int, float]:
    """``(m, k, alpha)`` of :func:`initial_guess_m0`, in the units it is given,
    with the amplitude ``A = m 2**k``: on a late window only the caller's units
    hold it."""
    floor = _alpha_seed_floor(t)
    mask = y > 0
    if mask.sum() < 2:
        # Fallback rate is likewise grid-relative: ~one e-folding across the
        # window, the natural "no information" scale for this data.
        span = _time_span(t)
        fallback_alpha = 1.0 / span if span > 0.0 else 1.0
        return float(y[0]) if y.size else 1.0, 0, max(fallback_alpha, floor)
    log_y = np.log(y[mask])
    A_design = np.vstack([np.ones_like(log_y), t[mask]]).T
    coefs, *_ = np.linalg.lstsq(A_design, log_y, rcond=None)
    A_est, e_A = exp_parts(float(coefs[0]))
    alpha_est = float(-coefs[1])
    return A_est, e_A, max(alpha_est, floor)


def initial_guess_m1(t: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Seed M1 from M0 plus residual offset."""
    A, alpha = initial_guess_m0(t, y)
    return np.array([A, alpha, 0.0])


# Window the seed constants below and the solver tolerances are calibrated on.
_REFERENCE_SPAN: float = 5.0


def characteristic_x_scale(
    model: ModelFunc, t: np.ndarray, y_scale: float
) -> np.ndarray | None:
    """Fixed optimiser scale for models whose Jacobian scaling is unsafe, or
    ``None`` for the default (``x_scale="jac"``).

    Only M2 is listed. Its second component can decouple from the data: a
    rate that decays inside the first grid step has a Jacobian column of
    (almost) zero, and ``x_scale="jac"`` divides by that column norm, so the
    trust region becomes huge in exactly the direction the data do not
    constrain. Measured on ``_chain1`` (PR #127, option B; prereg
    ``docs/prereg/2026-11-08_m2_identifiability.md``): from beta2 = 48.8 the
    solver jumped to beta2 ~ 1e6 and stopped on ``xtol`` (status 3) at a
    platform-dependent point, logL 472.29; with this scale it converges
    (status 1) to beta2 = 7.67, logL 484.79.

    The scale is each variable's characteristic size (More 1978, the
    ``x_scale`` semantics of SciPy): amplitudes in units of the curve
    (``y_scale = max|y|``), rates in units of the inverse window ``1/T``. Both
    are carried along exactly by ``y -> c y`` and ``t -> c t``, so the scaled
    problem is the same dimensionless problem under either change -- the
    amplitude invariance ``x_scale="jac"`` was introduced for (PR #134) is
    kept, which ``x_scale=1.0`` is not (measured: wrong optimum at 1e+-40).

    Returns ``None`` (fall back to ``"jac"``) whenever a scale is not a
    finite positive number: a zero-length window or a zero curve.
    """
    if model is not M2:
        return None
    span = _time_span(t)
    amp = float(y_scale)
    if not (span > 0.0 and np.isfinite(amp) and amp > 0.0):
        return None
    rate = 1.0 / span
    if not np.isfinite(rate):
        return None
    return np.array([amp, rate, amp, rate])


def solver_scale(
    model: ModelFunc, t: np.ndarray, y_scale: float, params: np.ndarray | None = None
) -> tuple[np.ndarray, float | str] | None:
    """``(scale, x_scale)``: the solver works in ``z = x / scale`` with SciPy's
    ``x_scale``. ``None`` for a callable outside M0 ... M3b.

    A power-of-two change of units (:mod:`liouscope.fitting.units`) leaves a
    mantissa in ``[1, 2)`` in both units, and SciPy's ``gtol``, ``xtol`` and
    finite-difference steps are absolute in the variables it is handed, so two
    callers whose units differ by a factor of 10 would still stop at different
    points (#206). In ``z`` the problem is dimensionless.

    M2 keeps the characteristic scale of :func:`characteristic_x_scale` with
    ``x_scale=1`` (PR #127). The other models keep ``x_scale="jac"`` and take
    their rates in units of ``5 / span``: on the canonical window
    ``span = 5``, ``max|y| = 1`` the scale is exactly one and ``z`` is ``x``.
    Without a usable window or amplitude that unit stays 1.

    An amplitude of the start vector ``params`` more than ``2**FAR_EXPONENT``
    above its scale (a late window) is its own scale: SciPy squares ``z``.
    """
    if model is M2:
        char = characteristic_x_scale(model, t, y_scale)
        return None if char is None else (_far_scale(model, char, params), 1.0)
    flags = _unit_flags(model)
    if flags is None:
        return None
    amplitude, inverse_time = flags
    span = _time_span(t)
    amp = float(y_scale) if np.isfinite(y_scale) and y_scale > 0.0 else 1.0
    rate = _REFERENCE_SPAN / span if span > 0.0 else 1.0
    if not (np.isfinite(rate) and rate > 0.0):
        rate = 1.0
    scale = np.where(amplitude, amp, 1.0) * np.where(inverse_time, rate, 1.0)
    return _far_scale(model, scale, params), "jac"


def _far_scale(
    model: ModelFunc, scale: np.ndarray, params: np.ndarray | None
) -> np.ndarray:
    flags = _unit_flags(model)
    if params is None or flags is None:
        return scale
    params = np.asarray(params, dtype=float)
    far = np.asarray(flags[0]) & (params != 0.0) & (
        np.frexp(params)[1] - np.frexp(scale)[1] > FAR_EXPONENT
    )
    return np.where(far, np.abs(params), scale)


def initial_guess_m2(t: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Seed M2 with two well-separated rates."""
    A, alpha = initial_guess_m0(t, y)
    return np.array([0.5 * A, alpha, 0.5 * A, alpha * 3.0])


# M3a slope-seed fraction (issue #108 class, eighth review round). ``B`` in
# ``(A + B t) exp(-alpha t)`` carries dimension amplitude/time, so an absolute
# seed ``0.01 * A`` is tied to a unit choice: on a grid spanning ``t = 1e7``
# the seeded linear term reaches ``1e5 * A`` at the window end -- so far from
# any plausible curve that the M3a fit diverges (infinite AICc) purely because
# of the rate unit, silently removing the A10/F5 Jordan hypothesis from the
# model comparison. Seeding ``B = frac * A / t_span`` makes the seeded slope a
# fixed FRACTION of the amplitude across the window; ``frac = 0.05``
# reproduces the historical ``0.01 * A`` exactly on the canonical
# ``t_span = 5`` grids, so existing seeds and the anchors are unchanged.
M3A_SLOPE_SEED_FRAC: float = 5.0e-2


def initial_guess_m3a(t: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Seed (A + B t) exp(-alpha t) from M0 plus a small grid-relative slope."""
    A, alpha = initial_guess_m0(t, y)
    span = _time_span(t)
    slope = M3A_SLOPE_SEED_FRAC * A / span if span > 0.0 else 0.01 * A
    return np.array([A, slope, alpha])


def initial_guess_m3b(
    t: np.ndarray,
    y: np.ndarray,
    *,
    omega_guess: float | None = None,
) -> np.ndarray:
    """Seed M3b. Falls back to a damped-oscillator guess if no Prony seed
    is supplied (use :func:`liouscope.fitting.prony.prony_seed` for higher
    quality)."""
    # The offset keeps zero crossings out of the logarithm. Relative to the
    # curve: an absolute 1e-12 is larger than a curve of amplitude 1e-15 (#204).
    peak = float(np.max(np.abs(y))) if np.size(y) else 0.0
    offset = 1.0e-12 * peak if peak > 0.0 else 1.0e-12
    A, alpha = initial_guess_m0(t, np.abs(y) + offset)
    if omega_guess is None and t.size > 4:
        # Quick FFT pick of dominant non-DC frequency.
        dt = float(t[1] - t[0]) if t.size > 1 else 1.0
        spectrum = np.abs(np.fft.rfft(y - y.mean()))
        freqs = np.fft.rfftfreq(y.size, d=dt)
        if spectrum.size > 2:
            idx = 1 + int(np.argmax(spectrum[1:]))
            omega_guess = 2.0 * np.pi * float(freqs[idx])
        else:
            omega_guess = 1.0
    elif omega_guess is None:
        omega_guess = 1.0
    return np.array([A, alpha, omega_guess, 0.0])
