"""Exclusion certificates for sampled relaxation curves.

The tests separate three concerns:

* the algebra behind the certificates (exact rational arithmetic),
* soundness of the checker: it must reject everything that is not a proof,
* power of the producer: it must find certificates that exist.

Soundness is the property that matters. A producer that misses a certificate
costs power; a checker that accepts a wrong one costs correctness.
"""

from __future__ import annotations

import dataclasses
import decimal
import itertools
import json
import math
import time
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.optimize import nnls

from liouscope.fitting import mixture_certificate as mc
from liouscope.fitting.mixture_certificate import (
    MixtureExclusion,
    MixtureWitness,
    assess_hankel_sign,
    assess_nonnegative_mixture,
    verify_hankel_witness,
    verify_mixture_exclusion,
    verify_mixture_witness,
)

UNIFORM = np.linspace(0.0, 10.0, 41)
IRREGULAR = np.sort(np.random.default_rng(7).uniform(0.0, 10.0, 30))
GRIDS = {"uniform": UNIFORM, "irregular": IRREGULAR}

MIXTURES = {
    "single": lambda t: np.exp(-t),
    "offset": lambda t: 0.7 * np.exp(-t) + 0.3,
    "two": lambda t: 0.5 * np.exp(-t) + 0.5 * np.exp(-0.2 * t),
    "power_law": lambda t: 1.0 / (1.0 + t),
}
NOT_MIXTURES = {
    "opposite_sign": lambda t: 1.3 * np.exp(-t) - 0.3 * np.exp(-3.0 * t),
    "jordan": lambda t: (1.0 + 0.5 * t) * np.exp(-t),
    "damped_oscillation": lambda t: np.exp(-0.3 * t) * np.cos(2.0 * t),
    "gaussian": lambda t: np.exp(-0.1 * t**2),
    "rising": lambda t: 1.0 - np.exp(-t),
}


def _det(y: list[Fraction]) -> Fraction:
    d = [y[k] - y[k + 1] for k in range(3)]
    return d[0] * d[2] - d[1] ** 2


# --------------------------------------------------------------------------
# Algebra
# --------------------------------------------------------------------------


@pytest.mark.parametrize("offset", [Fraction(0), Fraction(-5, 3)])
def test_determinant_identities_hold_exactly(offset: Fraction) -> None:
    A, B, q, p = Fraction(7, 5), Fraction(-3, 4), Fraction(2, 3), Fraction(1, 4)
    single = [A * q**k + offset for k in range(4)]
    assert _det(single) == 0
    jordan = [(A + B * k) * q**k + offset for k in range(4)]
    assert _det(jordan) == -((B * (1 - q) * q) ** 2)
    two = [A * q**k + B * p**k + offset for k in range(4)]
    assert _det(two) == A * B * (1 - q) * (1 - p) * (q - p) ** 2


def test_determinant_of_a_damped_oscillation_is_never_positive() -> None:
    # y_k = Re(z s^k) with Gaussian rationals: exact, any frequency incl. aliased.
    values = [Fraction(n, 4) for n in (-3, -1, 0, 2, 5)]
    for zr, zi, sr, si in itertools.product(values, repeat=4):
        re, im, y = zr, zi, []
        for _ in range(4):
            y.append(re)
            re, im = re * sr - im * si, re * si + im * sr
        # Z = z (1 - s); |s|^2 sin^2(arg s) = (Im s)^2
        norm = (zr**2 + zi**2) * ((1 - sr) ** 2 + si**2)
        assert _det(y) == -norm * si**2


def test_vertex_minimum_is_the_minimum_over_the_error_box() -> None:
    rng = np.random.default_rng(3)
    for _ in range(40):
        y = [Fraction(float(v)) for v in rng.normal(size=4)]
        e = [Fraction(float(v)) for v in rng.uniform(0.01, 1.0, size=4)]
        low, high = mc._determinant_lower(y, e), mc._determinant_upper(y, e)
        for _ in range(50):
            u = [Fraction(float(v)) for v in rng.uniform(-1.0, 1.0, size=4)]
            value = _det([a + b * c for a, b, c in zip(y, e, u, strict=True)])
            assert low <= value <= high


# --------------------------------------------------------------------------
# Verdicts
# --------------------------------------------------------------------------


@pytest.mark.parametrize("grid", GRIDS)
@pytest.mark.parametrize("name", MIXTURES)
@pytest.mark.parametrize("err", [1e-2, 1e-5, 1e-8])
def test_mixtures_get_a_verified_witness(grid: str, name: str, err: float) -> None:
    t, y = GRIDS[grid], MIXTURES[name](GRIDS[grid])
    for offset in ("nonnegative", "free"):
        result = assess_nonnegative_mixture(t, y, err, offset=offset)
        assert result.status == "COMPATIBLE", (offset, result.reason_code)
        assert result.witness is not None and result.exclusion is None
        assert verify_mixture_witness(result.witness, t, y, err)


@pytest.mark.parametrize("grid", GRIDS)
@pytest.mark.parametrize("name", NOT_MIXTURES)
@pytest.mark.parametrize("err", [1e-2, 1e-5, 1e-9])
def test_non_mixtures_are_excluded(grid: str, name: str, err: float) -> None:
    t, y = GRIDS[grid], NOT_MIXTURES[name](GRIDS[grid])
    for offset in ("nonnegative", "free"):
        result = assess_nonnegative_mixture(t, y, err, offset=offset)
        assert result.status == "EXCLUDED", (offset, result.reason_code)
        assert result.exclusion is not None and result.witness is None
        assert result.exclusion.error_inflation > 1.0
        assert verify_mixture_exclusion(result.exclusion, t, y, err)


def test_negative_asymptote_separates_the_two_offset_classes() -> None:
    y = np.exp(-UNIFORM) - 0.3
    assert assess_nonnegative_mixture(UNIFORM, y, 1e-4).status == "EXCLUDED"
    assert (
        assess_nonnegative_mixture(UNIFORM, y, 1e-4, offset="free").status == "COMPATIBLE"
    )


@pytest.mark.parametrize("name", ["jordan", "opposite_sign", "gaussian"])
def test_error_inflation_is_nearly_tight(name: str) -> None:
    """The bound is a statement about distance, not merely a yes/no flag."""
    y = NOT_MIXTURES[name](IRREGULAR)
    first = assess_nonnegative_mixture(IRREGULAR, y, 1e-4)
    assert first.exclusion is not None
    distance = 1e-4 * first.exclusion.error_inflation
    assert assess_nonnegative_mixture(IRREGULAR, y, 0.99 * distance).status == "EXCLUDED"
    assert assess_nonnegative_mixture(IRREGULAR, y, 1.05 * distance).status == "COMPATIBLE"


def test_per_sample_error_bounds_are_respected() -> None:
    """One bad sample with an honest large error bar must not exclude anything."""
    y = MIXTURES["two"](UNIFORM)
    y[17] += 0.2
    assert assess_nonnegative_mixture(UNIFORM, y, 1e-5).status == "EXCLUDED"
    err = np.full(UNIFORM.size, 1e-5)
    err[17] = 0.21
    assert assess_nonnegative_mixture(UNIFORM, y, err).status == "COMPATIBLE"


@settings(max_examples=60, deadline=None, derandomize=True)
@given(
    rates=st.lists(st.floats(0.0, 50.0), min_size=1, max_size=5),
    seed=st.integers(0, 2**32 - 1),
    log_err=st.floats(-6.0, -1.0),
    uniform=st.booleans(),
)
def test_no_mixture_within_its_error_bound_is_ever_excluded(
    rates: list[float], seed: int, log_err: float, uniform: bool
) -> None:
    """Soundness: the error is placed on the boundary of the allowed box."""
    rng = np.random.default_rng(seed)
    t = UNIFORM if uniform else np.sort(rng.uniform(0.0, 5.0, 16))
    if np.min(np.diff(t)) <= 0.0:
        return
    clean = np.exp(-np.outer(t, rates)) @ rng.exponential(size=len(rates))
    err = 10.0**log_err * float(clean.max())
    y = clean + err * (1.0 - 1e-9) * rng.choice([-1.0, 1.0], size=t.size)
    for offset in ("nonnegative", "free"):
        assert assess_nonnegative_mixture(t, y, err, offset=offset).status != "EXCLUDED"
    assert not assess_hankel_sign(t, y, err).nonnegative_mixture_excluded


@settings(max_examples=60, deadline=None, derandomize=True)
@given(
    kind=st.sampled_from(["M0", "M3a", "M3b"]),
    a=st.floats(-3.0, 3.0),
    b=st.floats(-3.0, 3.0),
    rate=st.floats(-0.2, 3.0),
    omega=st.floats(0.0, 40.0),
    offset=st.floats(-2.0, 2.0),
    seed=st.integers(0, 2**32 - 1),
)
def test_single_mode_curves_never_show_a_positive_sign(
    kind: str, a: float, b: float, rate: float, omega: float, offset: float, seed: int
) -> None:
    t = UNIFORM
    shape = {"M0": a, "M3a": a + b * t, "M3b": a * np.cos(omega * t + b)}[kind]
    clean = shape * np.exp(-rate * t) + offset
    err = 1e-3 * (1.0 + float(np.abs(clean).max()))
    signs = np.random.default_rng(seed).choice([-1.0, 1.0], size=t.size)
    report = assess_hankel_sign(t, clean + err * (1.0 - 1e-9) * signs, err)
    assert report.positive is None


# --------------------------------------------------------------------------
# Hankel sign
# --------------------------------------------------------------------------


def test_sign_excludes_the_documented_models() -> None:
    all_but_m2 = ("M0", "M1", "M3a", "M3b")
    two = assess_hankel_sign(UNIFORM, MIXTURES["two"](UNIFORM), 1e-5)
    assert two.excluded_models == all_but_m2
    assert not two.nonnegative_mixture_excluded
    opposite = assess_hankel_sign(UNIFORM, NOT_MIXTURES["opposite_sign"](UNIFORM), 1e-5)
    assert opposite.excluded_models == ("M0", "M1")
    assert opposite.nonnegative_mixture_excluded
    # A weak ripple on a decay shows both signs: no member of M0-M3b is left.
    ripple = np.exp(-UNIFORM) * (1.0 + 0.05 * np.cos(3.0 * UNIFORM))
    both = assess_hankel_sign(UNIFORM, ripple, 1e-5)
    assert both.excluded_models == ("M0", "M1", "M2", "M3a", "M3b")
    for witness in (both.positive, both.negative):
        assert witness is not None
        assert verify_hankel_witness(witness, UNIFORM, ripple, 1e-5)


def test_irregular_grid_yields_no_sign_statement() -> None:
    report = assess_hankel_sign(IRREGULAR, NOT_MIXTURES["jordan"](IRREGULAR), 1e-9)
    assert report.positive is None and report.negative is None
    assert report.excluded_models == ()


def test_hankel_checker_rejects_tampering() -> None:
    y = MIXTURES["two"](UNIFORM)
    witness = assess_hankel_sign(UNIFORM, y, 1e-5).positive
    assert witness is not None
    i = witness.indices
    for bad in (
        {"sign": -1},
        {"bound": witness.bound * 1.001},
        {"bound": -witness.bound},
        {"bound": math.nan},
        {"indices": (i[0], i[1], i[2], i[3] + 1)},
        {"indices": (i[3], i[2], i[1], i[0])},
        {"indices": (-4, -3, -2, -1)},
        {"indices": i[:3]},
        {"sign": 0},
        {"slope_limit": math.nan},
        {"slope_limit": -1.0},
    ):
        assert not verify_hankel_witness(
            dataclasses.replace(witness, **bad), UNIFORM, y, 1e-5
        ), bad
    assert not verify_hankel_witness(witness, UNIFORM, y, 0.1)


@pytest.mark.parametrize("start", [1.0, 1.0e3, 1.0e6])
def test_rounded_time_steps_do_not_fake_an_exclusion(start: float) -> None:
    """One exponential, sampled to the last bit at times that are equal steps only
    up to a few ulp. ``D = 0`` no longer holds exactly, and with an error bound of
    one ulp the unwidened test called M0 impossible in about five of six cases.
    """
    for seed in range(60):
        rng = np.random.default_rng(seed)
        step = float(2.0 ** rng.integers(8, 30)) * float(np.spacing(start))
        t = start + step * np.arange(6) + rng.integers(-3, 4, 6) * np.spacing(start)
        s = [(Decimal(float(v)) - Decimal(float(t[0]))) / Decimal(step) for v in t]
        y = np.array([float((-v).exp()) for v in s])
        err = np.spacing(y)
        assert assess_hankel_sign(t, y, err).excluded_models == ()


def test_equal_steps_need_no_condition_on_the_slope() -> None:
    t = np.arange(16) / 4.0
    y = MIXTURES["two"](t)
    report = assess_hankel_sign(t, y, 1e-9)
    assert report.positive is not None
    assert report.slope_limit == report.positive.slope_limit == math.inf
    # Nothing excluded, nothing assumed.
    assert assess_hankel_sign(t, np.exp(-t), 1e-9).slope_limit == math.inf
    # Move one inner time of each quadruple by one ulp: still certified, but the
    # witness now names its condition, and the unconditional claim is refused.
    moved = t[:4].copy()
    moved[1] = np.nextafter(moved[1], 1.0)
    limited = assess_hankel_sign(moved, y[:4], 1e-9).positive
    assert limited is not None
    steepest = float(np.max(-np.diff(y[:4]))) / 0.25
    assert 1024.0 * steepest <= limited.slope_limit < 1025.0 * steepest
    assert verify_hankel_witness(limited, moved, y[:4], 1e-9)
    boast = dataclasses.replace(limited, slope_limit=math.inf)
    assert not verify_hankel_witness(boast, moved, y[:4], 1e-9)


def test_the_slope_condition_is_necessary_for_oscillations() -> None:
    """An M3b curve can pass through samples that "exclude" M3b, if it is steep.

    ``0.5 + 0.5 cos(pi t) - K sin(pi t)`` has nodes at the integers; a shift of the
    inner times by ``2**-45`` lets a huge ``K`` produce any inner value. Therefore
    no exclusion of M3b at unequal steps can be free of a slope condition.
    """
    unit = 2.0**-45
    t = np.array([0.0, 1.0 + 5.0 * unit, 2.0 + 8.0 * unit, 3.0])
    y = np.array([1.0, 0.5, 0.2, 0.0])
    amplitude = 0.1 / (math.pi * unit)
    # sin(pi (n + x)) = (-1)^n sin(pi x), evaluated at the exact offsets x.
    shift = np.array([0.0, 5.0 * unit, 8.0 * unit, 0.0])
    sign = np.array([1.0, -1.0, 1.0, -1.0])
    curve = 0.5 + 0.5 * sign * np.cos(math.pi * shift) - amplitude * sign * np.sin(math.pi * shift)
    np.testing.assert_allclose(curve, y, atol=1e-12)
    report = assess_hankel_sign(t, y, 1e-9)
    assert "M3b" in report.excluded_models
    assert report.slope_limit < 1e-6 * amplitude * math.pi


# --------------------------------------------------------------------------
# Checker
# --------------------------------------------------------------------------


def _exclusion(err: float = 1e-4, offset: str = "nonnegative") -> tuple[np.ndarray, MixtureExclusion]:
    y = NOT_MIXTURES["jordan"](IRREGULAR)
    result = assess_nonnegative_mixture(IRREGULAR, y, err, offset=offset)
    assert result.exclusion is not None
    return y, result.exclusion


def test_checker_rejects_tampered_exclusions() -> None:
    y, good = _exclusion(offset="free")
    w = good.weights
    k = max(range(len(w)), key=lambda i: abs(w[i]))
    swapped = (*w[:k], -w[k], *w[k + 1 :])
    for bad in (
        {"weights": swapped},
        {"weights": tuple(-v for v in w)},
        {"weights": tuple(reversed(w))},
        {"weights": (w[0] + 1, *w[1:])},  # sum = 1: free offset not cancelled
        {"weights": w[:-1]},
        {"weights": (0,) * len(w)},
        {"weights": tuple(float(v) for v in w)},
        {"error_inflation": good.error_inflation * 1.001},
        {"error_inflation": math.inf},
        {"error_inflation": 0.5},
    ):
        assert not verify_mixture_exclusion(
            dataclasses.replace(good, **bad), IRREGULAR, y, 1e-4
        ), bad
    # Bound to the data: another curve, larger errors, another grid.
    assert not verify_mixture_exclusion(good, IRREGULAR, MIXTURES["two"](IRREGULAR), 1e-4)
    assert not verify_mixture_exclusion(good, IRREGULAR, y, 1.0)
    assert not verify_mixture_exclusion(good, IRREGULAR**2, y, 1e-4)


def test_checker_needs_positivity_for_every_rate_not_only_on_a_grid() -> None:
    """``(1-10q)(1-11q)`` times ``(1-q)`` is negative only for 1/11 < q < 1/10."""
    weights = (1, -22, 131, -110)
    times = [Fraction(k) for k in range(4)]
    assert sum(weights) == 0
    assert not mc._nonnegative_on_all_mixtures(weights, times, "free")
    # (1 - 21q + 111q^2)(1 - q) has the same shape but no root in (0, 1).
    assert mc._nonnegative_on_all_mixtures((1, -22, 132, -111), times, "free")


@pytest.mark.parametrize(
    ("weights", "offset", "expected"),
    [
        ((1, 0, 0, -1), "free", True),
        ((1, 0, 0, -1), "nonnegative", True),
        ((0, 1, -1, 0), "free", True),
        ((0, 0, 3, 0), "nonnegative", True),
        ((0, 0, 3, 0), "free", False),  # sum must vanish
        ((-1, 0, 0, 1), "free", False),
        ((-1, 0, 0, 2), "nonnegative", False),  # negative for fast rates
        ((1, 0, 0, -2), "nonnegative", False),  # negative for slow rates
        ((1, -3, 2, 0), "free", False),  # (1-q)(1-2q)
    ],
)
def test_checker_on_hand_verifiable_vectors(
    weights: tuple[int, ...], offset: str, expected: bool
) -> None:
    times = [Fraction(k, 3) for k in range(4)]
    assert mc._nonnegative_on_all_mixtures(weights, times, offset) is expected


def _nonnegative_by_sturm(w: list[int]) -> bool:
    """Exact decision of ``sum w_k x^k >= 0`` on ``[0, 1]``, sharing no code or idea
    with the checker: real roots are isolated by Sturm sequences, then the sign is
    read between them.
    """
    Poly = list[Fraction]

    def trim(p: Poly) -> Poly:
        while p and p[-1] == 0:
            p = p[:-1]
        return p

    def divmod_(a: Poly, b: Poly) -> tuple[Poly, Poly]:
        quotient, a = [Fraction(0)] * max(len(a) - len(b) + 1, 1), list(a)
        while len(a) >= len(b):
            factor, shift = a[-1] / b[-1], len(a) - len(b)
            quotient[shift] = factor
            a = trim([c - factor * (b[i - shift] if i >= shift else 0) for i, c in enumerate(a)][:-1])
        return trim(quotient), a

    def value(p: Poly, x: Fraction) -> Fraction:
        total = Fraction(0)
        for c in reversed(p):
            total = total * x + c
        return total

    p = trim([Fraction(c) for c in w])
    if not p or value(p, Fraction(0)) < 0 or value(p, Fraction(1)) < 0:
        return not p
    a, b = p, trim([k * c for k, c in enumerate(p)][1:])
    while b:
        a, b = b, divmod_(a, b)[1]
    free = divmod_(p, a)[0]  # square-free part: every root once
    chain = [free, trim([k * c for k, c in enumerate(free)][1:])]
    while chain[-1]:
        chain.append([-c for c in divmod_(chain[-2], chain[-1])[1]])

    def changes(x: Fraction) -> int:
        signs = [v > 0 for v in (value(q, x) for q in chain if q) if v != 0]
        return sum(u != v for u, v in itertools.pairwise(signs))

    # Split (0, 1] until every piece holds at most one root, then the sign on each
    # side of a root is the sign at the ends of its piece.
    stack = [(Fraction(0), Fraction(1))]
    while stack:
        lo, hi = stack.pop()
        if value(p, lo) < 0 or value(p, hi) < 0:
            return False
        roots = changes(lo) - changes(hi)
        if roots > 1 or (roots == 1 and 0 in (value(p, lo), value(p, hi)) and hi - lo > Fraction(1, 2**40)):
            mid = (lo + hi) / 2
            stack += [(lo, mid), (mid, hi)]
    return True


def test_checker_agrees_with_an_independent_exact_decision() -> None:
    rng = np.random.default_rng(20261223)
    seen = {(True, True): 0, (False, False): 0, (False, True): 0}
    for _ in range(400):
        w = [int(v) for v in rng.integers(-9, 10, size=int(rng.integers(3, 8)))]
        if rng.random() < 0.5:  # close to the boundary: a square plus a small shift
            root = [int(v) for v in rng.integers(-5, 6, size=3)]
            w = [int(v) for v in np.convolve(root, root) * 10**6]
            w[0] += int(rng.integers(-3, 4))
        truth = _nonnegative_by_sturm(w)
        # x = exp(-lambda): the weight of x^k belongs to time k.
        verdict = mc._nonnegative_on_all_mixtures(w, [Fraction(k) for k in range(len(w))], "nonnegative")
        assert truth or not verdict, w
        seen[verdict, truth] += 1
    assert seen[True, True] > 80 and seen[False, False] > 80
    assert seen[False, True] < 40  # exact double roots: true, but not provable by boxes


def test_a_double_root_at_rate_zero_is_refused_early(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``(1-q)^2 (q+2)`` is valid but has ``g(0) = g'(0) = 0``.

    That is outside what the checker can prove. It has to refuse, and to do so
    without bisecting towards the origin until the work limit.
    """
    calls = 0
    original = mc._line_end_values

    def counted(*args: object) -> tuple[Decimal, Decimal]:
        nonlocal calls
        calls += 1
        return original(*args)

    monkeypatch.setattr(mc, "_line_end_values", counted)
    times = [Fraction(k) for k in range(4)]
    assert not mc._nonnegative_on_all_mixtures((2, -3, 0, 1), times, "free")
    assert 0 < calls < 200


def test_a_separation_of_exactly_one_is_not_an_exclusion() -> None:
    """At ratio 1 a mixture may still touch the error bars."""
    t, y = np.array([0.0, 1.0]), np.array([0.0, 1.0])
    touching = MixtureExclusion("free", (1, -1), 1.0)
    assert not verify_mixture_exclusion(touching, t, y, 0.5)  # f = 1/2 fits
    assert verify_mixture_exclusion(touching, t, y, 0.25)
    # Same numbers, but not integers: refused, since exactness rests on the type.
    for weights in ((1.0, -1.0), (True, -1)):
        assert not verify_mixture_exclusion(
            dataclasses.replace(touching, weights=weights), t, y, 0.25
        )


def test_box_bounds_lie_below_the_exact_tangents_and_chords() -> None:
    """Checked at 80 digits, including tangents that are negative at the edge."""
    ctx = decimal.Context(prec=80)
    slack = Decimal("1e-36")

    def value(expr_tau: Fraction, at: Decimal) -> Decimal:
        x = ctx.divide(ctx.multiply(at, Decimal(expr_tau.numerator)), expr_tau.denominator)
        return ctx.exp(x.copy_negate())

    taus = [Fraction(0), Fraction(1, 7), Fraction(2, 3), Fraction(1)]
    saw_negative_edge = False
    for a, b in ((0, 1), (1, 2), (2, 8), (3, 40)):
        m = Decimal(0) if a == 0 else Decimal(a + b) / 2
        for tau in taus:
            term = mc._Term(Decimal(3), *mc._enclose(tau))
            low = mc._line_end_values(Decimal(a), Decimal(b), m, [term], [])
            t_dec = ctx.divide(Decimal(tau.numerator), Decimal(tau.denominator))
            for got, edge in zip(low, (a, b), strict=True):
                slope = ctx.subtract(1, ctx.multiply(t_dec, ctx.subtract(edge, m)))
                exact = ctx.multiply(3, ctx.multiply(value(tau, m), slope))
                saw_negative_edge |= exact < 0
                assert ctx.subtract(exact, slack) <= got <= exact
            low = mc._line_end_values(Decimal(a), Decimal(b), m, [], [term])
            for got, edge in zip(low, (a, b), strict=True):
                exact = ctx.multiply(-3, value(tau, Decimal(edge)))
                assert ctx.subtract(exact, slack) <= got <= exact
    assert saw_negative_edge


def test_produced_separators_are_nonnegative_in_high_precision() -> None:
    """Independent re-evaluation of the dual function, no enclosures involved."""
    ctx = decimal.Context(prec=60)
    for offset in ("nonnegative", "free"):
        _, exclusion = _exclusion(offset=offset)
        tau = [ctx.create_decimal(float(v)) for v in IRREGULAR - IRREGULAR[0]]
        for exponent in np.linspace(-12.0, 6.0, 400):
            lam = ctx.create_decimal(float(10.0**exponent))
            total = Decimal(0)
            for w, x in zip(exclusion.weights, tau, strict=True):
                term = ctx.multiply(Decimal(w), ctx.exp(ctx.multiply(lam, x).copy_negate()))
                total = ctx.add(total, term)
            assert total >= 0, (offset, exponent)


def test_enclosures_do_not_depend_on_the_callers_decimal_context() -> None:
    """``-x`` rounds in the thread context; the checker must not inherit that."""
    exact = decimal.Context(prec=80, Emin=decimal.MIN_EMIN, Emax=decimal.MAX_EMAX)
    points = [Fraction(n, d) for n in (1, 2, 5, 17, 1000) for d in (3, 7, 11)]
    with decimal.localcontext() as ctx:
        for prec, rounding in itertools.product(
            (3, 28), (decimal.ROUND_UP, decimal.ROUND_DOWN, decimal.ROUND_HALF_EVEN)
        ):
            ctx.prec, ctx.rounding = prec, rounding
            for x in points:
                lo, hi = mc._enclose(x)
                assert Fraction(lo) <= x <= Fraction(hi)
                assert mc._exp_neg_lower(hi) <= exact.exp(hi.copy_negate())
                assert mc._exp_neg_upper(lo) >= exact.exp(lo.copy_negate())
        ctx.prec = 3
        y, exclusion = _exclusion()
        assert verify_mixture_exclusion(exclusion, IRREGULAR, y, 1e-4)


def test_a_witness_must_stay_inside_the_error_bar_on_both_sides() -> None:
    t, y = np.array([0.0, 1.0, 2.0]), np.ones(3)
    for constant, inside in ((0.75, True), (1.25, True), (0.75 - 2**-53, False),
                             (1.25 + 2**-52, False)):
        witness = MixtureWitness("nonnegative", (), (), constant)
        assert verify_mixture_witness(witness, t, y, 0.25) is inside, constant


def test_a_fully_decayed_witness_is_checked_quickly() -> None:
    """The sum is about 10**-4e7 at the last sample. Writing that number out as a
    fraction took from seconds to minutes."""
    t, y = np.array([0.0, 1e-7, 1.0]), np.array([1.0, 0.0, 0.0])
    start = time.perf_counter()
    for rate in (1e8, 1e100, 1e300):
        assert verify_mixture_witness(
            MixtureWitness("nonnegative", (rate,), (1.0,), 0.0), t, y, 1e-3
        )
    assert assess_nonnegative_mixture(t, y, 1e-3).status == "COMPATIBLE"
    assert time.perf_counter() - start < 5.0


def test_bounds_of_other_number_types_are_refused() -> None:
    """``proven <= float32(claim)`` rounds the proven bound first and let an
    overstated claim pass."""
    t, y = np.arange(4.0), np.array([1.0, 0.5, 0.35, 0.3])
    witness = assess_hankel_sign(t, y, 1e-6).positive
    assert witness is not None
    overstated = np.float32(0.0024983)
    assert float(overstated) > witness.bound
    for bad in (
        {"bound": overstated},
        {"bound": np.float16(witness.bound)},
        {"bound": Decimal(repr(witness.bound))},
        {"indices": (0.0, 1.0, 2.0, 3.0)},
        {"sign": 1.0},
        {"slope_limit": np.float32(1.0)},
    ):
        assert not verify_hankel_witness(dataclasses.replace(witness, **bad), t, y, 1e-6), bad
    curve, exclusion = _exclusion()
    inflated = dataclasses.replace(exclusion, error_inflation=np.float32(1.0))
    assert not verify_mixture_exclusion(inflated, IRREGULAR, curve, 1e-4)
    flat = np.array([1.0, 1.0, 1.0, 1.0])
    good = MixtureWitness("nonnegative", (0.0,), (1.0,), 0.0)
    assert verify_mixture_witness(good, t, flat, 1e-6)
    for bad in ({"rates": (np.float32(0.0),)}, {"amplitudes": (True,)}, {"constant": 10**400}):
        assert not verify_mixture_witness(dataclasses.replace(good, **bad), t, flat, 1e-6), bad


def test_witness_checker_rejects_what_is_not_a_witness() -> None:
    y = MIXTURES["two"](UNIFORM)
    good = MixtureWitness("nonnegative", (1.0, 0.2), (0.5, 0.5), 0.0)
    assert verify_mixture_witness(good, UNIFORM, y, 1e-12)
    for bad in (
        {"amplitudes": (0.5, 0.5 + 1e-9)},
        {"amplitudes": (0.5,)},
        {"rates": (1.0, math.nan)},
        {"constant": 1e-9},
    ):
        assert not verify_mixture_witness(
            dataclasses.replace(good, **bad), UNIFORM, y, 1e-12
        ), bad
    # The data match, but the parameters leave the class.
    signed = MixtureWitness("nonnegative", (1.0, 3.0), (1.3, -0.3), 0.0)
    assert not verify_mixture_witness(
        signed, UNIFORM, NOT_MIXTURES["opposite_sign"](UNIFORM), 1e-9
    )
    negative = MixtureWitness("nonnegative", (1.0,), (1.0,), -0.3)
    samples = np.exp(-UNIFORM) - 0.3
    assert not verify_mixture_witness(negative, UNIFORM, samples, 1e-9)
    free = dataclasses.replace(negative, offset="free")
    assert verify_mixture_witness(free, UNIFORM, samples, 1e-9)


# --------------------------------------------------------------------------
# Units, serialisation, input contract
# --------------------------------------------------------------------------


@pytest.mark.parametrize("scale_t", [2.0**-40, 2.0**40, 1e-9, 1e9])
@pytest.mark.parametrize("scale_y", [2.0**-30, 1e12])
def test_verdict_is_independent_of_the_units(scale_t: float, scale_y: float) -> None:
    for curve in (MIXTURES["two"], NOT_MIXTURES["jordan"]):
        y = curve(IRREGULAR)
        base = assess_nonnegative_mixture(IRREGULAR, y, 1e-5)
        other = assess_nonnegative_mixture(IRREGULAR * scale_t, y * scale_y, 1e-5 * scale_y)
        assert other.status == base.status
        if base.exclusion is not None and other.exclusion is not None:
            assert other.exclusion.error_inflation == pytest.approx(
                base.exclusion.error_inflation, rel=0.05
            )
        signs = assess_hankel_sign(UNIFORM, curve(UNIFORM), 1e-5)
        scaled = assess_hankel_sign(UNIFORM * scale_t, curve(UNIFORM) * scale_y, 1e-5 * scale_y)
        assert scaled.excluded_models == signs.excluded_models


def test_exclusion_survives_a_json_round_trip() -> None:
    y, exclusion = _exclusion()
    assert max(abs(w) for w in exclusion.weights) < 2**53
    raw = json.loads(json.dumps(dataclasses.asdict(exclusion)))
    raw["weights"] = tuple(raw["weights"])
    assert verify_mixture_exclusion(MixtureExclusion(**raw), IRREGULAR, y, 1e-4)


@pytest.mark.parametrize(
    "y",
    [
        np.exp(-UNIFORM) + 0.5j,
        np.exp(-UNIFORM.astype(np.longdouble)) * (1 + np.finfo(np.longdouble).eps),
        (np.exp(-UNIFORM) > 0.5),
        np.array([str(v) for v in np.exp(-UNIFORM)]),
        np.array([Fraction(1, 3)] * UNIFORM.size, dtype=object),
        2**53 + 1 - np.arange(UNIFORM.size),
    ],
    ids=["complex", "longdouble", "bool", "text", "object", "large-int"],
)
def test_a_conversion_that_changes_the_samples_is_refused(y: np.ndarray) -> None:
    if y.dtype == np.longdouble and np.finfo(np.longdouble).eps == np.finfo(float).eps:
        pytest.skip("long double is double on this platform: nothing to lose")
    for function in (assess_nonnegative_mixture, assess_hankel_sign):
        with pytest.raises(ValueError, match=r"real numbers|exactly representable"):
            function(UNIFORM, y, 1e-3)


def test_masked_samples_are_refused() -> None:
    y = np.ma.masked_array(np.exp(-UNIFORM), mask=UNIFORM > 9.0)

    class Wrapper:
        def __array__(self, dtype: object = None, copy: object = None) -> np.ndarray:
            return y

    for samples in (y, Wrapper()):
        with pytest.raises(ValueError, match="masked"):
            assess_nonnegative_mixture(UNIFORM, samples, 1e-3)


def test_integer_times_beyond_2_53_cannot_fake_an_exclusion() -> None:
    """Epoch nanoseconds: rounding them to doubles bent one exponential enough to
    be certified as "not a mixture"."""
    n = np.arange(6)
    with pytest.raises(ValueError, match="exactly representable"):
        assess_nonnegative_mixture(2**60 + 300 * n, np.exp(-0.2 * n), 1e-6)
    assert assess_nonnegative_mixture(300 * n, np.exp(-0.2 * n), 1e-6).status == "COMPATIBLE"


def test_lossless_conversions_are_accepted() -> None:
    y32 = np.exp(-UNIFORM).astype(np.float32)
    assert assess_nonnegative_mixture(np.arange(41), y32, 1).status == "COMPATIBLE"


def test_least_squares_agrees_with_scipy_on_well_conditioned_problems() -> None:
    rng = np.random.default_rng(11)
    for _ in range(30):
        a, b = rng.normal(size=(20, 8)), rng.normal(size=20)
        x = mc._nonnegative_least_squares(a, b)
        assert x.min() >= 0.0
        np.testing.assert_allclose(x, nnls(a, b)[0], atol=1e-10)
    assert not mc._nonnegative_least_squares(np.eye(3), -np.ones(3)).any()


def test_least_squares_is_optimal_on_small_integer_problems() -> None:
    """Small integers hit the exact ties and zeros that random reals avoid; the first
    version divided 0 by 0 when ``b`` was itself a column of ``a``.
    """
    x = mc._nonnegative_least_squares(np.array([[-2.0, 1.0], [1.0, -2.0]]), np.array([-2.0, 1.0]))
    np.testing.assert_allclose(x, [1.0, 0.0], atol=1e-15)
    rng = np.random.default_rng(12)
    checked = 0
    while checked < 1500:
        m = int(rng.integers(2, 7))
        a = rng.integers(-2, 3, size=(m, int(rng.integers(1, m + 1)))).astype(float)
        b = rng.integers(-3, 4, size=m).astype(float)
        if np.linalg.matrix_rank(a) < a.shape[1]:
            continue
        x = mc._nonnegative_least_squares(a, b)
        slope = a.T @ (b - a @ x)
        assert x.min() >= 0.0
        assert slope.max() < 1e-12
        assert np.abs(slope[x > 0.0]).max(initial=0.0) < 1e-12
        checked += 1


def test_least_squares_resolves_almost_equal_columns() -> None:
    """Neighbouring rates differ by 3e-4. ``scipy.optimize.nnls`` of SciPy 1.13 may
    run forever on such columns. With the plain residual ``b - a @ x`` the search
    stops early, at a different place on every CPU and 5 to 1000 times worse.
    """
    tau = np.linspace(0.0, 1.0, 40)
    for seed in range(7):
        rng = np.random.default_rng(seed)
        centres = np.sort(10.0 ** rng.uniform(-1.0, 1.5, 4))
        weights = rng.exponential(size=4)
        rates = np.sort(np.outer(centres, np.exp(3e-4 * np.arange(-8, 9))).ravel())
        a = 1e9 * np.exp(-np.outer(tau, rates))
        b = 1e9 * np.exp(-np.outer(tau, centres * np.exp(1.11e-4))) @ weights
        x = mc._nonnegative_least_squares(a, b)
        assert x.min() >= 0.0
        assert np.abs(a @ x - b).max() < 0.05, seed


@pytest.mark.parametrize(
    ("disabled", "err"),
    [
        (("_refitted_mixture", "_polished_mixture"), 1e-5),
        (("_polished_mixture",), 1e-8),
        (("_refitted_mixture",), 1e-8),
    ],
    ids=["linear-program", "refit", "polish"],
)
def test_solver_rounding_of_a_bound_does_not_cost_the_witness(
    monkeypatch: pytest.MonkeyPatch, disabled: tuple[str, ...], err: float
) -> None:
    """The linear program may return a constant of -1e-11 instead of 0.

    It did on some CPUs and not on others, so the same data were COMPATIBLE here
    and UNRESOLVED there. The class needs ``constant >= 0`` exactly.
    """
    original = mc.linprog

    def rounding(*args: object, **kwargs: object) -> object:
        solution = original(*args, **kwargs)
        solution.x[-2] = -1.0e-11
        return solution

    monkeypatch.setattr(mc, "linprog", rounding)
    for name in disabled:
        monkeypatch.setattr(mc, name, lambda *_: None)
    curve = MIXTURES["two"](UNIFORM)
    result = assess_nonnegative_mixture(UNIFORM, curve, err)
    assert result.status == "COMPATIBLE"
    assert result.witness is not None and result.witness.constant >= 0.0


@pytest.mark.parametrize(
    ("t", "y", "err", "match"),
    [
        ([0, 1, 2, 3], [1, 1, 1], 0.1, "equal length"),
        ([0, 1], [1, 1], 0.1, "at least"),
        ([0, 1, 1, 2], [1, 1, 1, 1], 0.1, "strictly increasing"),
        ([0, 1, 2, 3], [1, 1, math.nan, 1], 0.1, "finite"),
        ([0, 1, 2, 3], [1, 1, 1, 1], 0.0, "strictly positive"),
        ([0, 1, 2, 3], [1, 1, 1, 1], [0.1, 0.1], "shape"),
    ],
)
def test_invalid_input_is_refused(t: list, y: list, err: object, match: str) -> None:
    for function in (assess_nonnegative_mixture, assess_hankel_sign):
        with pytest.raises(ValueError, match=match):
            function(np.array(t), np.array(y), err)


def test_unknown_offset_mode_is_refused() -> None:
    with pytest.raises(ValueError, match="offset"):
        assess_nonnegative_mixture(UNIFORM, np.exp(-UNIFORM), 0.1, offset="any")


def test_unconfirmed_proposals_end_unresolved(monkeypatch: pytest.MonkeyPatch) -> None:
    """The optimiser alone can never produce a verdict."""
    monkeypatch.setattr(mc, "_nonnegative_on_all_mixtures", lambda *_: False)
    monkeypatch.setattr(mc, "verify_mixture_witness", lambda *_: False)
    for curve in (NOT_MIXTURES["jordan"], MIXTURES["two"]):
        result = assess_nonnegative_mixture(UNIFORM, curve(UNIFORM), 1e-4)
        assert result.status == "UNRESOLVED"
        assert result.reason_code == "CERTIFICATE_NOT_PROVEN"
        assert result.exclusion is None and result.witness is None
    monkeypatch.setattr(mc, "_propose", lambda *_: None)
    assert assess_nonnegative_mixture(UNIFORM, UNIFORM, 1e-4).reason_code == "SOLVER_FAILED"


def test_all_zero_curve_is_compatible() -> None:
    assert assess_nonnegative_mixture(UNIFORM, 0.0 * UNIFORM, 1e-6).status == "COMPATIBLE"
    assert assess_hankel_sign(UNIFORM, 0.0 * UNIFORM, 1e-6).excluded_models == ()
