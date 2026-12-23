r"""Exact exclusion certificates for sampled relaxation curves.

A fit answers "which model describes the data best". The functions here answer
the complementary question "which model families can the data *not* come from",
and they answer it with a certificate that is checked in exact arithmetic,
independently of the optimiser that proposed it.

``claim_status: pending`` (KANON anchor ``RESEARCH-LIOUSCOPE``). Opt-in:
:func:`liouscope.diagnose`, the classifier and the run manifest do not use this
module.

Two statements are certified, both for samples ``y_i`` at times ``t_i`` with
error bounds ``|y_i - f(t_i)| <= err_i``:

**1. Not a non-negative exponential mixture**
(:func:`assess_nonnegative_mixture`). ``f`` is a non-negative mixture when

.. math::

    f(t) = c + \int_0^\infty e^{-\lambda t}\,\mathrm d\mu(\lambda),
    \qquad \mu \ge 0,

with ``c >= 0`` (``offset="nonnegative"``; these are exactly the completely
monotone functions, Bernstein's theorem) or any real ``c`` (``offset="free"``).
The number of terms is not limited, so the statement does not depend on a model
order. The certificate is a separating integer vector ``w`` with

* ``sum_i w_i exp(-lambda t_i) >= 0`` for **all** ``lambda >= 0`` (and
  ``sum_i w_i = 0`` for a free offset), hence ``sum_i w_i f(t_i) >= 0`` for every
  mixture ``f``;
* ``-sum_i w_i y_i > sum_i |w_i| err_i``.

Together they give, for every mixture ``f``,

.. math::

    \max_i \frac{|y_i - f(t_i)|}{\mathrm{err}_i}
    \;\ge\; \frac{-\sum_i w_i y_i}{\sum_i |w_i|\,\mathrm{err}_i} \;>\; 1 .

The middle term is reported as ``error_inflation``: the error bars would have to
be at least that many times larger before any mixture could fit.

**2. Sign of the shifted 2x2 Hankel determinant**
(:func:`assess_hankel_sign`). For four equidistant samples and
``d_k = y_k - y_{k+1}`` let ``D = d_0 d_2 - d_1^2``. A constant offset cancels,
and with ``q = exp(-lambda h)``

======================================  =======================================
curve (plus any constant offset)        ``D``
======================================  =======================================
``A e^{-a t}`` (M0, M1)                 ``0``
``(A + B t) e^{-a t}`` (M3a)            ``-(B h (1 - q) q)^2 <= 0``
``A e^{-b t} cos(w t + p)`` (M3b)       ``-|Z|^2 e^{-2 b h} sin^2(w h) <= 0``
``A_1 e^{-b_1 t} + A_2 e^{-b_2 t}``     ``A_1 A_2 (1-q_1)(1-q_2)(q_1-q_2)^2``
any non-negative mixture                ``>= 0`` (Cauchy-Schwarz)
======================================  =======================================

(rows evaluated at ``t_0 = 0``; a later start multiplies ``D`` by a positive
factor). ``D > 0`` therefore excludes M0, M1, M3a and M3b. ``D < 0`` excludes M0,
M1 and every non-negative mixture. In M2 the sign of ``D`` is the same at every
position and step, so seeing *both* signs on one curve excludes M2 as well, that
is the whole M0-M3b hierarchy.

*Times that are only nearly equidistant.* The table needs equal steps, but most
floating-point grids have them only up to rounding. Let ``s_k`` be the
equidistant times with the same end points, ``h`` their step and ``delta`` the
largest ``|t_k - s_k|``. A curve with ``|f'| <= S`` obeys
``|y_k - f(s_k)| <= err_k + delta S``, so the sign is certified for the widened
error bounds with ``S = 1024 max_k(|d_k| + err_k + err_{k+1}) / h``. This ``S`` is
the witness's ``slope_limit`` (infinite when the steps are exactly equal).

* M0, M1 and non-negative mixtures need no condition: for them
  ``x exp(-x) <= 1 - exp(-x)`` gives
  ``delta |f'| <= delta / (h - delta) * |f(t_k) - f(t_{k+1})|``, taken at the end
  where the curve is steeper, which the widening covers.
* M2, M3a and M3b are excluded for all parameter values whose curve is nowhere
  steeper than ``slope_limit`` between the samples. No finite statement covers
  the rest: an oscillation of arbitrarily large amplitude with nodes at the
  ``s_k`` takes any value at times that miss the nodes. With exactly equal steps
  that loophole does not exist and the exclusion holds for all real parameters,
  aliased frequencies included.

**What the certificates do not say.** They are one-sided. ``COMPATIBLE`` and
``UNRESOLVED`` are not evidence *for* a model. ``D > 0`` means "at least two
exponentials in this *curve*", not "two Liouvillian modes": relative entropy (D6)
is a non-linear function of the state, and a single physical mode already
produces a whole series of harmonics in it. The physical reading of statement 1
needs an observable for which reversibility implies a mixture; see
:func:`liouscope.numerics.detailed_balance.kms_chi_squared`. Relative entropy and
trace distance are *not* such observables. Finally, every statement is
conditional on ``err``: it must bound the error of all samples jointly.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import MAX_EMAX, MIN_EMIN, ROUND_CEILING, ROUND_FLOOR, Context, Decimal
from fractions import Fraction
from itertools import product
from typing import Literal

import numpy as np
from scipy.optimize import least_squares, linprog

OffsetMode = Literal["nonnegative", "free"]
MixtureStatus = Literal["EXCLUDED", "COMPATIBLE", "UNRESOLVED"]

__all__ = [
    "HankelSignReport",
    "HankelWitness",
    "MixtureAssessment",
    "MixtureExclusion",
    "MixtureWitness",
    "assess_hankel_sign",
    "assess_nonnegative_mixture",
    "verify_hankel_witness",
    "verify_mixture_exclusion",
    "verify_mixture_witness",
]

# --------------------------------------------------------------------------
# Outward-rounded arithmetic for the checkers
# --------------------------------------------------------------------------

# ``Decimal.exp`` is documented as correctly rounded; the enclosures below widen
# it by one further unit in the last place, so they stay valid even for an
# implementation that is only faithful. 40 digits leave ~24 digits of headroom
# over the double-precision producer.
_PRECISION = 40
_DOWN = Context(prec=_PRECISION, rounding=ROUND_FLOOR, Emin=MIN_EMIN, Emax=MAX_EMAX)
_UP = Context(prec=_PRECISION, rounding=ROUND_CEILING, Emin=MIN_EMIN, Emax=MAX_EMAX)
_ZERO = Decimal(0)
_ONE = Decimal(1)

# Work limits of the checker. Hitting one is a refusal (the certificate is not
# accepted), never an acceptance. Certificates of the producer need some tens of
# boxes; the limit bounds the time spent on a hopeless one to a few seconds.
_MAX_BOXES = 5_000
_MAX_TAIL_DOUBLINGS = 80
# The box touching lambda = 0 is provable when g'(0) > 0. For a separator with
# g(0) = g'(0) = 0 bisection would never end there; it is refused instead.
_SMALLEST_FIRST_BOX = Decimal(2) ** -60

# Integer resolution of the separating vector; below 2**53 so that a JSON reader
# using doubles keeps the weights exact.
_WEIGHT_BITS = 50


def _enclose(value: Fraction) -> tuple[Decimal, Decimal]:
    num, den = Decimal(value.numerator), Decimal(value.denominator)
    return _DOWN.divide(num, den), _UP.divide(num, den)


def _exp_neg_lower(x_upper: Decimal) -> Decimal:
    """Lower bound of ``exp(-x)`` for every ``0 <= x <= x_upper``.

    ``copy_negate`` and not ``-x``: the unary operator rounds to the *caller's*
    thread context (28 digits, half-even, by default), which would silently
    replace the outward rounding by whatever that context happens to be.
    """
    return max(_ZERO, _DOWN.next_minus(_DOWN.exp(x_upper.copy_negate())))


def _exp_neg_upper(x_lower: Decimal) -> Decimal:
    """Upper bound of ``exp(-x)`` for every ``x >= x_lower >= 0``."""
    return min(_ONE, _UP.next_plus(_UP.exp(x_lower.copy_negate())))


@dataclass(frozen=True, slots=True)
class _Term:
    """One support point: ``|weight| * exp(-lambda * tau)`` with ``tau`` enclosed."""

    weight: Decimal
    tau_lo: Decimal
    tau_hi: Decimal


def _line_end_values(
    a: Decimal, b: Decimal, m: Decimal, plus: Sequence[_Term], minus: Sequence[_Term]
) -> tuple[Decimal, Decimal]:
    """Lower bounds, at ``a`` and ``b``, of a line lying below ``g`` on ``[a, b]``.

    Each positive term is convex in ``lambda`` and is bounded below by its
    tangent at ``m``; each negative term is concave and is bounded below by its
    chord. The sum of those lines is a line, so its two end values decide the
    sign on the whole box.
    """
    left = right = _ZERO
    ma, bm = _DOWN.subtract(m, a), _UP.subtract(b, m)
    for term in plus:
        e_lo = _exp_neg_lower(_UP.multiply(m, term.tau_hi)) if m else _ONE
        slope_a = _DOWN.add(_ONE, _DOWN.multiply(term.tau_lo, ma))
        slope_b = _DOWN.subtract(_ONE, _UP.multiply(term.tau_hi, bm))
        if slope_b >= 0 or not m:
            e_b = e_lo
        else:
            e_b = _exp_neg_upper(_DOWN.multiply(m, term.tau_lo))
        left = _DOWN.add(
            left, _DOWN.multiply(term.weight, _DOWN.multiply(e_lo, slope_a))
        )
        right = _DOWN.add(
            right, _DOWN.multiply(term.weight, _DOWN.multiply(e_b, slope_b))
        )
    for term in minus:
        at_a = _exp_neg_upper(_DOWN.multiply(a, term.tau_lo)) if a else _ONE
        at_b = _exp_neg_upper(_DOWN.multiply(b, term.tau_lo))
        left = _DOWN.subtract(left, _UP.multiply(term.weight, at_a))
        right = _DOWN.subtract(right, _UP.multiply(term.weight, at_b))
    return left, right


def _nonnegative_on_all_mixtures(
    weights: Sequence[int], times: Sequence[Fraction], offset: OffsetMode
) -> bool:
    """Prove ``g(lambda) = sum w_i exp(-lambda t_i) >= 0`` for all ``lambda >= 0``.

    Returns ``True`` only when the proof is complete. ``False`` means "not
    proven": the inequality may fail, or the work limit was reached.
    """
    total = sum(weights)
    if total < 0 or (offset == "free" and total != 0):
        return False
    support = [(w, t) for w, t in zip(weights, times, strict=True) if w]
    if len(support) < 2:
        # A single remaining weight is positive because the total is >= 0.
        return bool(support)
    # Multiplying g by exp(lambda * t_first) > 0 and rescaling lambda by the
    # support span changes neither the sign nor the range [0, inf).
    origin = support[0][1]
    span = support[-1][1] - origin
    plus: list[_Term] = []
    minus: list[_Term] = []
    for w, t in support:
        lo, hi = _enclose((t - origin) / span)
        (plus if w > 0 else minus).append(_Term(Decimal(abs(w)), lo, hi))
    if support[0][0] < 0:
        return False  # g -> w_first < 0 as lambda -> inf
    if not minus:
        return True

    # Tail: for lambda >= edge only the (constant) first term is kept from the
    # positive part, and every negative term is at most its value at the edge.
    first = Decimal(support[0][0])
    edge = _ONE
    for _ in range(_MAX_TAIL_DOUBLINGS):
        loss = _ZERO
        for term in minus:
            loss = _UP.add(
                loss,
                _UP.multiply(term.weight, _exp_neg_upper(_DOWN.multiply(edge, term.tau_lo))),
            )
        if loss <= first:
            break
        edge = _UP.multiply(edge, Decimal(2))
    else:
        return False

    # [0, edge]: dyadic start partition, then bisection.
    stack: list[tuple[Decimal, Decimal]] = []
    hi_edge = edge
    while hi_edge > 1:
        lo_edge = _DOWN.divide(hi_edge, Decimal(2))
        stack.append((lo_edge, hi_edge))
        hi_edge = lo_edge
    stack.append((_ZERO, hi_edge))
    half = Decimal("0.5")
    boxes = 0
    while stack:
        a, b = stack.pop()
        boxes += 1
        if boxes > _MAX_BOXES:
            return False
        mid = _DOWN.multiply(_DOWN.add(a, b), half)
        if not a < mid < b or b < _SMALLEST_FIRST_BOX:
            return False
        if a == 0:
            # Tangent and chord both start at lambda = 0, where the line equals
            # sum(w) exactly -- an integer already known to be >= 0. This is
            # what makes the double condition g(0) = 0 of the free offset
            # decidable without a margin at the origin.
            _, right = _line_end_values(a, b, _ZERO, plus, minus)
            proven = right >= 0
        else:
            left, right = _line_end_values(a, b, mid, plus, minus)
            proven = left >= 0 and right >= 0
        if not proven:
            stack.append((mid, b))
            stack.append((a, mid))
    return True


# --------------------------------------------------------------------------
# Input handling
# --------------------------------------------------------------------------


def _exact_doubles(name: str, values: np.ndarray | float) -> np.ndarray:
    """``values`` as doubles, refusing every conversion that changes a number.

    A certificate is a statement about the samples it was given. Dropping an
    imaginary part or rounding an extended-precision value would silently turn it
    into a statement about other samples.
    """
    # ``asanyarray`` first: an object whose ``__array__`` returns a masked array
    # would lose its mask in ``asarray`` without a trace.
    raw = np.asanyarray(values)
    if np.ma.isMaskedArray(raw):
        raise ValueError(f"{name} is a masked array; pass the valid samples only")
    raw = np.asarray(raw)
    if raw.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be real numbers, got dtype {raw.dtype}")
    out: np.ndarray = raw.astype(float)
    if raw.dtype.kind in "iu":
        lossless = bool(np.all((raw >= -(2**53)) & (raw <= 2**53)))
    else:
        lossless = bool(np.all((out == raw) | ~np.isfinite(raw)))
    if not lossless:
        raise ValueError(
            f"{name} of dtype {raw.dtype} is not exactly representable in double "
            "precision; convert it yourself and account for the change"
        )
    return out


def _validated(
    t: np.ndarray, y: np.ndarray, err: np.ndarray | float, minimum: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t_arr = _exact_doubles("t", t)
    y_arr = _exact_doubles("y", y)
    if t_arr.ndim != 1 or y_arr.shape != t_arr.shape:
        raise ValueError(
            f"t and y must be 1-D and of equal length, got {t_arr.shape} and {y_arr.shape}"
        )
    if t_arr.size < minimum:
        raise ValueError(f"at least {minimum} samples are required, got {t_arr.size}")
    e_arr = _exact_doubles("err", err)
    if e_arr.ndim == 0:
        e_arr = np.full(t_arr.shape, float(e_arr))
    if e_arr.shape != t_arr.shape:
        raise ValueError(f"err must be a scalar or have shape {t_arr.shape}, got {e_arr.shape}")
    if not (np.isfinite(t_arr).all() and np.isfinite(y_arr).all() and np.isfinite(e_arr).all()):
        raise ValueError("t, y and err must be finite")
    if not (e_arr > 0.0).all():
        raise ValueError(
            "err must be strictly positive: a certificate about samples without a "
            "stated error bound would only certify their rounding"
        )
    if not (np.diff(t_arr) > 0.0).all():
        raise ValueError("t must be strictly increasing")
    return t_arr, y_arr, e_arr


def _check_offset(offset: str) -> None:
    if offset not in ("nonnegative", "free"):
        raise ValueError(f"offset must be 'nonnegative' or 'free', got {offset!r}")


def _fractions(values: np.ndarray) -> list[Fraction]:
    return [Fraction(float(v)) for v in values]


def _is_double(value: object) -> bool:
    """A finite Python/NumPy double, or an integer that converts to one exactly.

    Other number types are refused in certificates. Comparing a double with a
    ``float32`` rounds the double first, so an overstated bound could pass.
    """
    if isinstance(value, float):
        return math.isfinite(value)
    return isinstance(value, int) and not isinstance(value, bool) and abs(value) <= 2**53


def _is_index(value: object) -> bool:
    return isinstance(value, int | np.integer) and not isinstance(value, bool)


def _float_below(value: Fraction) -> float:
    """Largest-effort double that is ``<= value``."""
    try:
        out = float(value)
    except OverflowError:
        return math.nextafter(math.inf, 0.0) if value > 0 else -math.inf
    return out if Fraction(out) <= value else math.nextafter(out, -math.inf)


# --------------------------------------------------------------------------
# Statement 1: non-negative mixtures
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class MixtureExclusion:
    """Separating vector proving that no non-negative mixture fits the samples.

    Attributes
    ----------
    offset
        Mixture class that is excluded, see :func:`assess_nonnegative_mixture`.
    weights
        One integer per sample. Self-contained evidence: together with the
        samples it can be re-checked by :func:`verify_mixture_exclusion` or by
        any other implementation.
    error_inflation
        Proven lower bound (rounded down) on ``max_i |y_i - f(t_i)| / err_i``
        over all mixtures ``f``; greater than 1.
    """

    offset: OffsetMode
    weights: tuple[int, ...]
    error_inflation: float


@dataclass(frozen=True, slots=True)
class MixtureWitness:
    """An explicit non-negative mixture inside all error bounds.

    ``f(t) = constant + sum_j amplitudes[j] * exp(-rates[j] * (t - t_0))`` with
    ``t_0`` the first sample time. It shows that the samples do not contradict
    the mixture class. It is one of many, not an estimate of the spectrum.
    """

    offset: OffsetMode
    rates: tuple[float, ...]
    amplitudes: tuple[float, ...]
    constant: float


@dataclass(frozen=True, slots=True)
class MixtureAssessment:
    """Outcome of :func:`assess_nonnegative_mixture`.

    ``EXCLUDED`` carries a verified :class:`MixtureExclusion`, ``COMPATIBLE`` a
    verified :class:`MixtureWitness`, ``UNRESOLVED`` neither.

    ``reason_code`` is one of ``SEPARATOR_VERIFIED``, ``WITNESS_VERIFIED``,
    ``CERTIFICATE_NOT_PROVEN`` (the solver suggested an answer the exact checker
    did not confirm, typically because the data sit on the boundary) and
    ``SOLVER_FAILED``.
    """

    status: MixtureStatus
    reason_code: str
    exclusion: MixtureExclusion | None = None
    witness: MixtureWitness | None = None


def _separation(
    weights: Sequence[int], y: Sequence[Fraction], err: Sequence[Fraction]
) -> Fraction | None:
    """``-sum w y / sum |w| err`` in exact arithmetic (``None`` for ``w = 0``)."""
    scale = sum((abs(w) * e for w, e in zip(weights, err, strict=True)), Fraction(0))
    if scale == 0:
        return None
    return -sum((w * v for w, v in zip(weights, y, strict=True)), Fraction(0)) / scale


def verify_mixture_exclusion(
    exclusion: MixtureExclusion,
    t: np.ndarray,
    y: np.ndarray,
    err: np.ndarray | float,
) -> bool:
    """Re-check a :class:`MixtureExclusion` against the samples, exactly.

    Uses rational arithmetic for the data and outward-rounded decimal arithmetic
    for the exponentials; no result of the proposing optimiser is trusted, and a
    claimed ``error_inflation`` larger than the proven one is rejected.
    """
    t_arr, y_arr, e_arr = _validated(t, y, err, 2)
    _check_offset(exclusion.offset)
    if len(exclusion.weights) != t_arr.size:
        return False
    if any(isinstance(w, bool) or not isinstance(w, int) for w in exclusion.weights):
        return False
    ratio = _separation(exclusion.weights, _fractions(y_arr), _fractions(e_arr))
    if ratio is None or ratio <= 1:
        return False
    claimed = exclusion.error_inflation
    if not (_is_double(claimed) and claimed >= 1.0 and Fraction(claimed) <= ratio):
        return False
    return _nonnegative_on_all_mixtures(
        exclusion.weights, _fractions(t_arr), exclusion.offset
    )


def verify_mixture_witness(
    witness: MixtureWitness,
    t: np.ndarray,
    y: np.ndarray,
    err: np.ndarray | float,
) -> bool:
    """Check exactly that a :class:`MixtureWitness` meets every error bound."""
    t_arr, y_arr, e_arr = _validated(t, y, err, 2)
    _check_offset(witness.offset)
    if len(witness.rates) != len(witness.amplitudes):
        return False
    values = (*witness.rates, *witness.amplitudes, witness.constant)
    if not all(_is_double(v) for v in values):
        return False
    if any(v < 0.0 for v in (*witness.rates, *witness.amplitudes)):
        return False
    if witness.offset == "nonnegative" and witness.constant < 0.0:
        return False
    times = _fractions(t_arr)
    modes = [
        (Fraction(r), Decimal(a))
        for r, a in zip(witness.rates, witness.amplitudes, strict=True)
    ]
    for t_i, y_i, e_i in zip(times, _fractions(y_arr), _fractions(e_arr), strict=True):
        lo = hi = Decimal(witness.constant)
        for rate, amplitude in modes:
            x_lo, x_hi = _enclose(rate * (t_i - times[0]))
            lo = _DOWN.add(lo, _DOWN.multiply(amplitude, _exp_neg_lower(x_hi)))
            hi = _UP.add(hi, _UP.multiply(amplitude, _exp_neg_upper(x_lo)))
        # Compared as decimals: converting a fully decayed sum such as 1E-43000000
        # to a fraction would write out all its digits.
        if lo < _enclose(y_i - e_i)[1] or hi > _enclose(y_i + e_i)[0]:
            return False
    return True


def _dual_values(weights: np.ndarray, tau: np.ndarray, lam: np.ndarray) -> np.ndarray:
    """``sum_i w_i exp(-lam tau_i)`` without cancellation at small ``lam``."""
    out: np.ndarray = weights.sum() + np.expm1(-np.outer(lam, tau)) @ weights
    return out


def _negative_minima(
    weights: np.ndarray, tau: np.ndarray, probe: np.ndarray, floor: float
) -> np.ndarray:
    """Local minimisers of the dual function whose value lies below ``floor``.

    Each bracket found on ``probe`` is refined by repeated subdivision. A rate
    that is only grid-accurate limits the achievable fit to the square of the
    grid spacing, which is far coarser than the tolerances of interest here.
    """
    values = _dual_values(weights, tau, probe)
    inner = np.r_[True, values[1:] <= values[:-1]] & np.r_[values[:-1] <= values[1:], True]
    found: list[float] = []
    for index in np.flatnonzero(inner & (values < floor)):
        i = int(index)
        lo, hi = probe[max(i - 1, 0)], probe[min(i + 1, probe.size - 1)]
        for _ in range(4):
            local = np.linspace(lo, hi, 41)
            j = int(np.argmin(_dual_values(weights, tau, local)))
            lo, hi = local[max(j - 1, 0)], local[min(j + 1, 40)]
        found.append(float(local[j]))
    return np.asarray(found, dtype=float)


@dataclass(frozen=True, slots=True)
class _Proposal:
    inflation: float
    rates: np.ndarray  # in units of 1 / span
    amplitudes: np.ndarray
    constant: float
    separator: np.ndarray


def _propose(
    tau: np.ndarray, y: np.ndarray, err: np.ndarray, offset: OffsetMode
) -> _Proposal | None:
    """Weighted Chebyshev fit of a mixture; its LP dual is the separator.

    Semi-infinite program solved by exchange: start from a logarithmic rate
    grid, add the rates at which the current separator is most negative, repeat.
    ``tau`` runs over ``[0, 1]``; ``y`` and ``err`` are scaled to order one.
    """
    n = tau.size
    fastest = 40.0 / float(np.min(np.diff(tau)))
    rates = np.geomspace(1.0e-3, fastest, 80)
    probe = np.geomspace(1.0e-4, 4.0 * fastest, 1500)
    e_top = float(err.max())
    best: _Proposal | None = None
    for _ in range(12):
        basis = np.exp(-np.outer(tau, rates))
        ones = np.ones((n, 1))
        constant = ones if offset == "nonnegative" else np.hstack([ones, -ones])
        design = np.hstack([basis, constant])
        slack = (err / e_top)[:, None]
        solution = linprog(
            np.r_[np.zeros(design.shape[1]), 1.0],
            A_ub=np.vstack([np.hstack([design, -slack]), np.hstack([-design, -slack])]),
            b_ub=np.r_[y, -y],
            bounds=(0.0, None),
            method="highs",
            options={
                "primal_feasibility_tolerance": 1.0e-10,
                "dual_feasibility_tolerance": 1.0e-10,
            },
        )
        if solution.status != 0 or solution.x is None:
            break
        dual = np.asarray(solution.ineqlin.marginals, dtype=float)
        separator = dual[:n] - dual[n:]
        # HiGHS reports d(objective)/d(b) <= 0 for "<=" rows. With that sign
        # sum(separator * y) = objective > 0 for infeasible data; the separator
        # used here has the opposite sign.
        separator = -separator
        # The solver keeps its bounds only to a tolerance. A constant of -1e-11 is
        # outside the class and the exact checker refuses it, so whether a witness
        # was found used to depend on the rounding of the CPU at hand.
        weight = np.maximum(solution.x[: design.shape[1]], 0.0)
        const = weight[rates.size :]
        best = _Proposal(
            inflation=float(solution.x[-1]) / e_top,
            rates=rates,
            amplitudes=weight[: rates.size],
            constant=float(const[0] - (const[1] if const.size > 1 else 0.0)),
            separator=separator,
        )
        floor = -1.0e-13 * float(np.abs(separator).sum())
        worst = np.setdiff1d(_negative_minima(separator, tau, probe, floor), rates)
        if worst.size == 0:
            break
        rates = np.sort(np.concatenate([rates, worst]))
    return best


def _nonnegative_least_squares(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Lawson-Hanson active-set method for almost equal columns.

    Not ``scipy.optimize.nnls``: in SciPy 1.13, a supported version, it works on the
    normal equations and may never return for such columns.

    The residual is computed by projection off the span of the columns in use. In
    ``b - a @ x`` rounding leaves a remainder inside that span, and it hides the
    small gain of a column that differs from them only in the sixth digit. The
    number of steps is limited; the limit may cost optimality, which the caller
    does not rely on.
    """
    n = a.shape[1]
    size = np.linalg.norm(a, axis=0)
    a = a / size
    x = np.zeros(n)
    free = np.zeros(n, dtype=bool)
    refused = np.zeros(n, dtype=bool)
    best = math.inf
    for _ in range(3 * n):
        q = np.linalg.qr(a[:, free])[0]
        rest = b
        for _ in range(2):  # once more against the rounding of the first pass
            rest = rest - q @ (q.T @ rest)
        gain = np.where(free | refused, 0.0, a.T @ rest)
        entering = int(np.argmax(gain))
        if not gain[entering] > 0.0:
            break
        trial_free = free.copy()
        trial_free[entering] = True
        weights = x.copy()
        while trial_free.any():
            used = np.flatnonzero(trial_free)
            q, r = np.linalg.qr(a[:, used])
            target = np.linalg.solve(r, q.T @ b)
            if not np.isfinite(target).all():  # numerically dependent: refuse
                weights[:] = 0.0
                trial_free[:] = False
                break
            if target.min() > 0.0:
                weights[:] = 0.0
                weights[used] = target
                break
            # Walk towards the target until the first weight reaches zero.
            now = weights[used]
            down = target <= 0.0
            shrinking = down & (now > 0.0)
            step = np.where(down, 0.0, math.inf)
            step[shrinking] = now[shrinking] / (now[shrinking] - target[shrinking])
            leaving = int(np.argmin(step))
            weights[used] = np.maximum(now + step[leaving] * (target - now), 0.0)
            weights[used[leaving]] = 0.0
            trial_free[used[leaving]] = False
        residual = float(np.linalg.norm(b - a @ weights))
        if residual < best:
            x, free, best = weights, trial_free, residual
            refused[:] = False
        else:
            refused[entering] = True
    return np.asarray(x / size)


def _refitted_mixture(
    proposal: _Proposal, tau: np.ndarray, y: np.ndarray, err: np.ndarray, offset: OffsetMode
) -> _Proposal | None:
    """Refit the weights by non-negative least squares while zooming in on the rates.

    The linear program is limited twice: by its solver tolerance, about ``1e-10``
    of the curve, and by the spacing of its rates, because a true rate between two
    grid rates is matched only to the square of their distance. Each pass keeps
    the rates in use and surrounds them with a grid eight times finer. It is the
    second choice because it minimises the squared and not the largest deviation.
    """
    ones = np.ones((tau.size, 1))
    constant = ones if offset == "nonnegative" else np.hstack([ones, -ones])
    active = proposal.rates
    offsets: np.ndarray = np.zeros(1)
    best: _Proposal | None = None
    for zoom in range(6):
        rates = np.unique(np.outer(active, np.exp(offsets)))
        offsets = 0.22 * 8.0**-zoom * np.arange(-8, 9) / 8.0
        m = rates.size
        design = np.hstack([np.exp(-np.outer(tau, rates)), constant])
        try:
            x = _nonnegative_least_squares(design / err[:, None], y / err)
        except np.linalg.LinAlgError:
            continue
        inflation = float(np.abs((design @ x - y) / err).max())
        if best is None or inflation < best.inflation:
            best = _Proposal(
                inflation=inflation,
                rates=rates,
                amplitudes=x[:m],
                constant=float(x[m] - (x[m + 1] if offset == "free" else 0.0)),
                separator=proposal.separator,
            )
        used = rates[x[:m] > 0.0]
        if inflation <= 0.5 or used.size == 0:
            break
        active = used
    return best


def _polished_mixture(
    proposal: _Proposal, tau: np.ndarray, y: np.ndarray, err: np.ndarray, offset: OffsetMode
) -> _Proposal | None:
    """Merge the linear program's rate clusters and refine them continuously.

    The linear program represents one true rate by a pair of neighbouring grid
    rates, which limits the fit to the solver tolerance. Fitting the merged rates
    directly recovers witnesses for much tighter error bounds.
    """
    active = np.flatnonzero(proposal.amplitudes > 1.0e-9 * float(np.abs(y).max()))
    if active.size == 0:
        return None
    clusters: list[list[int]] = [[int(active[0])]]
    for index in active[1:]:
        if proposal.rates[index] < 1.3 * proposal.rates[clusters[-1][-1]]:
            clusters[-1].append(int(index))
        else:
            clusters.append([int(index)])
    amplitude = np.array([proposal.amplitudes[c].sum() for c in clusters])
    rate = np.array(
        [proposal.amplitudes[c] @ proposal.rates[c] / proposal.amplitudes[c].sum() for c in clusters]
    )
    m = rate.size
    if 2 * m + 1 > tau.size:
        return None
    lower = np.zeros(2 * m + 1)
    if offset == "free":
        lower[-1] = -np.inf

    def residual(x: np.ndarray) -> np.ndarray:
        out: np.ndarray = (np.exp(-np.outer(tau, x[m:-1])) @ x[:m] + x[-1] - y) / err
        return out

    try:
        fit = least_squares(
            residual,
            np.maximum(np.r_[amplitude, rate, proposal.constant], lower),
            bounds=(lower, np.inf),
            x_scale="jac",
            xtol=1.0e-15,
            ftol=1.0e-15,
            gtol=1.0e-15,
            max_nfev=200,
        )
    except (ValueError, np.linalg.LinAlgError):
        return None
    return _Proposal(
        inflation=float(np.abs(fit.fun).max()),
        rates=fit.x[m:-1],
        amplitudes=fit.x[:m],
        constant=float(fit.x[-1]),
        separator=proposal.separator,
    )


def _integer_separator(
    separator: np.ndarray,
    tau: np.ndarray,
    y: np.ndarray,
    err: np.ndarray,
    offset: OffsetMode,
    keep: float,
) -> tuple[int, ...] | None:
    """Repair a floating-point separator into an integer candidate.

    Adding ``eps * (first - last)`` moves ``g`` up by ``eps (1 - exp(-lam))``,
    which is positive for every ``lam > 0`` and vanishes at ``lam = 0`` exactly
    like the constraint for a free offset. ``eps`` is chosen as large as the
    available separation permits (``keep`` = fraction of the excess retained),
    because a larger distance from the constraint boundary is what makes the
    exact check cheap.
    """
    w = separator / float(np.abs(separator).max())
    w = np.where(np.abs(w) < 1.0e-12, 0.0, w)
    # Constraint at lambda = 0, restored on the first weight.
    total = float(w.sum())
    if offset == "free" or total < 0.0:
        w[0] -= total
    lam = np.geomspace(1.0e-6, 200.0 / float(np.min(np.diff(tau))), 4000)
    ratio = _dual_values(w, tau, lam) / -np.expm1(-lam)
    needed = max(0.0, -float(ratio.min()), float(w @ tau) if offset == "free" else 0.0)
    gain = -float(w @ y)
    cost = float(np.abs(w) @ err)
    target = 1.0 + keep * (gain / cost - 1.0)
    denominator = float(y[0] - y[-1]) + target * float(err[0] + err[-1])
    allowed = (gain - target * cost) / denominator if denominator > 0.0 else 1.0
    eps = max(allowed, 2.0 * needed)
    w[0] += eps
    w[-1] -= eps
    top = float(np.abs(w).max())
    scaled = [int(round(v)) for v in (w / top * 2.0**_WEIGHT_BITS)]
    residue = sum(scaled)
    if offset == "free" or residue < 0:
        scaled[0] -= residue
    return tuple(scaled) if any(scaled) else None


def assess_nonnegative_mixture(
    t: np.ndarray,
    y: np.ndarray,
    err: np.ndarray | float,
    *,
    offset: OffsetMode = "nonnegative",
) -> MixtureAssessment:
    """Decide whether the samples can come from a non-negative exponential mixture.

    Parameters
    ----------
    t
        Strictly increasing sample times; the grid may be non-uniform. The
        statement concerns mixtures on ``[t[0], inf)``.
    y
        Samples of a real curve.
    err
        Bound on ``|y_i - f(t_i)|``, scalar or one value per sample, strictly
        positive. For data with noise use a bound that holds for all samples
        *jointly* at the desired confidence; the certificate inherits that
        confidence.
    offset
        ``"nonnegative"``: the class includes a constant ``c >= 0``.
        ``"free"``: any real constant. A smaller class is easier to exclude, so
        use ``"nonnegative"`` when the asymptotic value cannot be negative.

    Returns
    -------
    MixtureAssessment
        ``EXCLUDED`` or ``COMPATIBLE`` only after the exact checker accepted the
        evidence, otherwise ``UNRESOLVED``.

    Notes
    -----
    The proposer works in double precision. For error bounds below roughly
    ``1e-9`` of the curve's magnitude it may fail to find a witness for a curve
    that *is* a mixture of many terms; the outcome is then ``UNRESOLVED``, never
    a wrong verdict.
    """
    _check_offset(offset)
    t_arr, y_arr, e_arr = _validated(t, y, err, 3)
    # Scaling only conditions the proposal. Both checkers see the raw samples.
    span = float(t_arr[-1] - t_arr[0])
    if not math.isfinite(span):
        return MixtureAssessment("UNRESOLVED", "SOLVER_FAILED")
    tau = (t_arr - t_arr[0]) / span
    size = max(float(np.abs(y_arr).max()), float(e_arr.max()))
    if not (np.diff(tau) > 0.0).all():
        return MixtureAssessment("UNRESOLVED", "SOLVER_FAILED")
    y_unit, e_unit = y_arr / size, e_arr / size
    if not (e_unit > 0.0).all():
        return MixtureAssessment("UNRESOLVED", "SOLVER_FAILED")
    proposal = _propose(tau, y_unit, e_unit, offset)
    if proposal is None:
        return MixtureAssessment("UNRESOLVED", "SOLVER_FAILED")

    if proposal.inflation > 1.0 and np.any(proposal.separator):
        times = _fractions(t_arr)
        y_exact, e_exact = _fractions(y_arr), _fractions(e_arr)
        for keep in (0.98, 0.9, 0.5):
            weights = _integer_separator(
                proposal.separator, tau, y_unit, e_unit, offset, keep
            )
            if weights is None:
                continue
            ratio = _separation(weights, y_exact, e_exact)
            if ratio is None or ratio <= 1:
                continue
            if _nonnegative_on_all_mixtures(weights, times, offset):
                return MixtureAssessment(
                    "EXCLUDED",
                    "SEPARATOR_VERIFIED",
                    exclusion=MixtureExclusion(offset, weights, max(1.0, _float_below(ratio))),
                )
    # From cheap to expensive; each one succeeds on data where the others do not.
    for improve in (None, _refitted_mixture, _polished_mixture):
        candidate = (
            proposal if improve is None else improve(proposal, tau, y_unit, e_unit, offset)
        )
        if candidate is None or not candidate.inflation <= 1.0:
            continue
        used = candidate.amplitudes > 0.0
        witness = MixtureWitness(
            offset=offset,
            rates=tuple(float(r) for r in candidate.rates[used] / span),
            amplitudes=tuple(float(a) for a in candidate.amplitudes[used] * size),
            constant=candidate.constant * size,
        )
        if verify_mixture_witness(witness, t_arr, y_arr, e_arr):
            return MixtureAssessment("COMPATIBLE", "WITNESS_VERIFIED", witness=witness)
    return MixtureAssessment("UNRESOLVED", "CERTIFICATE_NOT_PROVEN")


# --------------------------------------------------------------------------
# Statement 2: sign of the shifted Hankel determinant
# --------------------------------------------------------------------------

# Steepness allowed for between the samples, relative to the steepest secant of
# the quadruple. Any value above 1 / (1 - delta / h) makes the statement for
# mixtures unconditional; the rest is room for M2, M3a and M3b curves.
_SLOPE_MARGIN = 1024


@dataclass(frozen=True, slots=True)
class HankelWitness:
    """Four equidistant samples whose determinant sign is certified.

    ``indices`` are positions in the sample arrays. ``bound`` is a proven bound
    on ``D = (y0-y1)(y2-y3) - (y1-y2)^2`` over the whole error box, widened for
    unequal steps: a lower bound ``> 0`` for ``sign = +1``, an upper bound ``< 0``
    for ``sign = -1``.

    ``slope_limit`` is infinite when the four times are exactly equidistant.
    Otherwise the exclusion of M2, M3a and M3b is proven for curves with
    ``|f'(t)| <= slope_limit`` between the samples, at least 1024 times the
    steepest secant; that of M0, M1 and mixtures is unconditional either way.
    """

    indices: tuple[int, int, int, int]
    sign: Literal[-1, 1]
    bound: float
    slope_limit: float


@dataclass(frozen=True, slots=True)
class HankelSignReport:
    """Outcome of :func:`assess_hankel_sign`.

    ``excluded_models`` names members of the fit hierarchy that cannot have
    produced the samples, each including an arbitrary constant offset. For M2,
    M3a and M3b this covers all parameter values whose curve is not steeper than
    ``slope_limit`` between the samples (infinite: all real parameter values).
    ``nonnegative_mixture_excluded`` is ``True`` only on a certified negative
    sign; ``False`` does not mean "is a mixture".
    """

    positive: HankelWitness | None
    negative: HankelWitness | None
    excluded_models: tuple[str, ...]
    nonnegative_mixture_excluded: bool

    @property
    def slope_limit(self) -> float:
        """Smallest ``slope_limit`` of the witnesses the exclusions rest on."""
        found = (self.positive, self.negative)
        return min((w.slope_limit for w in found if w is not None), default=math.inf)


def _determinant_lower(y: Sequence[Fraction], e: Sequence[Fraction]) -> Fraction:
    """Exact minimum of ``D`` over the error box.

    ``D`` is affine in ``y0`` and in ``y3`` separately and concave in
    ``(y1, y2)`` (Hessian ``[[-2, 1], [1, -2]]``), so the minimum is attained at
    one of the 16 vertices.
    """
    corners = product(*((v - d, v + d) for v, d in zip(y, e, strict=True)))
    return min((a - b) * (c - d) - (b - c) ** 2 for a, b, c, d in corners)


def _determinant_upper(y: Sequence[Fraction], e: Sequence[Fraction]) -> Fraction:
    """Upper bound of ``D`` over the error box (interval evaluation)."""
    d = [y[k] - y[k + 1] for k in range(3)]
    r = [e[k] + e[k + 1] for k in range(3)]
    largest = max((d[0] + a * r[0]) * (d[2] + b * r[2]) for a in (-1, 1) for b in (-1, 1))
    return largest - max(Fraction(0), abs(d[1]) - r[1]) ** 2


def _widened_errors(
    t: Sequence[Fraction], y: Sequence[Fraction], e: Sequence[Fraction]
) -> tuple[list[Fraction], Fraction | None]:
    """Error bounds at the equidistant times, and the slope they allow for.

    The equidistant times share the end points with ``t``, so only the two inner
    samples are widened. ``None`` means exactly equal steps: no widening needed,
    no condition on the slope.
    """
    h = (t[3] - t[0]) / 3
    shift = [Fraction(0), abs(t[1] - t[0] - h), abs(t[3] - t[2] - h), Fraction(0)]
    if not any(shift):
        return list(e), None
    secant = max(abs(y[k] - y[k + 1]) + e[k] + e[k + 1] for k in range(3)) / h
    slope = _SLOPE_MARGIN * secant
    return [v + max(shift) * slope * (s > 0) for v, s in zip(e, shift, strict=True)], slope


def _witness_from(
    idx: Sequence[int], sign: Literal[-1, 1], t: np.ndarray, y: np.ndarray, err: np.ndarray
) -> HankelWitness | None:
    ts, ys, es = (_fractions(v[list(idx)]) for v in (t, y, err))
    es, slope = _widened_errors(ts, ys, es)
    if sign > 0:
        value = _float_below(_determinant_lower(ys, es))
        proven = value > 0.0
    else:
        value = -_float_below(-_determinant_upper(ys, es))
        proven = value < 0.0
    if not proven:
        return None
    a, b, c, d = (int(i) for i in idx)
    limit = math.inf if slope is None else _float_below(slope)
    return HankelWitness((a, b, c, d), sign, value, limit)


def verify_hankel_witness(
    witness: HankelWitness,
    t: np.ndarray,
    y: np.ndarray,
    err: np.ndarray | float,
) -> bool:
    """Re-check a :class:`HankelWitness` against the samples in exact arithmetic."""
    t_arr, y_arr, e_arr = _validated(t, y, err, 4)
    indices: Sequence[int] = witness.indices
    sign: object = witness.sign
    limit: object = witness.slope_limit
    if len(indices) != 4 or not all(_is_index(i) for i in indices):
        return False
    if list(indices) != sorted(set(indices)):
        return False
    if indices[0] < 0 or indices[-1] >= t_arr.size:
        return False
    if not _is_index(sign) or sign not in (-1, 1) or not _is_double(witness.bound):
        return False
    if not (_is_double(limit) or (isinstance(limit, float) and limit == math.inf)):
        return False
    proven = _witness_from(witness.indices, witness.sign, t_arr, y_arr, e_arr)
    if proven is None or not 0.0 <= witness.slope_limit <= proven.slope_limit:
        return False
    if witness.sign > 0:
        return 0.0 < witness.bound <= proven.bound
    return proven.bound <= witness.bound < 0.0


def assess_hankel_sign(
    t: np.ndarray, y: np.ndarray, err: np.ndarray | float
) -> HankelSignReport:
    """Search equidistant quadruples for a certified sign of ``D``.

    Every quadruple ``(k, k+m, k+2m, k+3m)`` is screened in double precision and
    the most significant one per sign is decided in exact arithmetic. Quadruples
    with exactly equal steps are preferred, because their conclusion holds
    without a condition on the slope; the others follow with their error bounds
    widened. One verified quadruple is enough, and because ``err`` bounds all
    samples jointly, looking at many quadruples needs no multiplicity correction.

    Returns empty findings (nothing excluded) when no quadruple is significant or
    the grid contains no nearly equidistant quadruple.
    """
    t_arr, y_arr, e_arr = _validated(t, y, err, 4)
    n = t_arr.size
    # Conditioning only; the exact decision uses the raw samples.
    size = max(float(np.abs(y_arr).max()), float(e_arr.max()))
    v, u = y_arr / size, e_arr / size
    # Best candidate per (sign, steps equal to the last bit).
    found: dict[tuple[int, bool], tuple[float, tuple[int, int, int, int]]] = {}
    for m in range(1, (n - 1) // 3 + 1):
        k = np.arange(n - 3 * m)
        steps = np.stack([t_arr[k + (j + 1) * m] - t_arr[k + j * m] for j in range(3)])
        h = steps.mean(axis=0)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            # Bounds both |t_1 - s_1| / h and |t_2 - s_2| / h up to rounding.
            jitter = np.maximum(np.abs(steps[0] - h), np.abs(steps[2] - h)) / h
            d = [v[k + j * m] - v[k + (j + 1) * m] for j in range(3)]
            r = [u[k + j * m] + u[k + (j + 1) * m] for j in range(3)]
            wide = _SLOPE_MARGIN * jitter * np.max(np.abs(d) + np.stack(r), axis=0)
            r = [r[0] + wide, r[1] + 2.0 * wide, r[2] + wide]
            det = d[0] * d[2] - d[1] ** 2
            noise = np.abs(d[0]) * r[2] + np.abs(d[2]) * r[0] + 2.0 * np.abs(d[1]) * r[1]
            noise += r[0] * r[2] + r[1] ** 2
            score = np.where(noise > 0.0, det / noise, 0.0)
        score = np.where(np.isfinite(score), score, 0.0)
        equal = np.ptp(steps, axis=0) == 0.0
        for exact in (True, False):
            masked = np.where(equal == exact, score, 0.0)
            for sign, pick in ((1, int(np.argmax(masked))), (-1, int(np.argmin(masked)))):
                value = sign * float(masked[pick])
                if value > found.get((sign, exact), (0.0,))[0]:
                    start = int(k[pick])
                    found[sign, exact] = (
                        value,
                        (start, start + m, start + 2 * m, start + 3 * m),
                    )

    def decide(sign: Literal[-1, 1]) -> HankelWitness | None:
        for exact in (True, False):
            if (sign, exact) in found:
                witness = _witness_from(found[sign, exact][1], sign, t_arr, y_arr, e_arr)
                if witness is not None:
                    return witness
        return None

    positive, negative = decide(1), decide(-1)
    excluded: set[str] = set()
    if positive is not None:
        excluded |= {"M0", "M1", "M3a", "M3b"}
    if negative is not None:
        excluded |= {"M0", "M1"}
    if positive is not None and negative is not None:
        excluded.add("M2")
    return HankelSignReport(
        positive=positive,
        negative=negative,
        excluded_models=tuple(sorted(excluded)),
        nonnegative_mixture_excluded=negative is not None,
    )
