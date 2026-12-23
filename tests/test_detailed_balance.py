"""KMS symmetry and normality, and the curves from which their violation can be proven."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from liouscope import build_liouvillian, steady_state
from liouscope.diagnostics.relaxation import _evolve as _propagate
from liouscope.diagnostics.relaxation import relative_entropy, trace_distance
from liouscope.diagnostics.spectral import kms_gap
from liouscope.fitting.mixture_certificate import (
    assess_hankel_sign,
    assess_nonnegative_mixture,
)
from liouscope.numerics.adjoint import gram_adjoint
from liouscope.numerics.detailed_balance import (
    kms_chi_squared,
    kms_detailed_balance_defect,
    kms_normality_defect,
    kms_overlap,
)
from liouscope.numerics.linalg import is_density_matrix

T = np.linspace(0.0, 6.0, 49)
LOWER = np.array([[0, 1], [0, 0]], dtype=complex)


def _evolve(L: np.ndarray, rho0: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Propagate, and refuse a start that is not a quantum state. The statements hold
    for any Hermitian deviation, so an unphysical example would pass unnoticed."""
    assert is_density_matrix(rho0)
    return _propagate(L, rho0, t)


def _unitary(d: int, rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)))
    return q * (np.diag(r) / np.abs(np.diag(r)))


def _reversible(seed: int, d: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generator with detailed balance in a rotated basis: ``(L, sigma, U, rho0)``.

    The steady state carries coherences in the computational basis, so a missing
    transposition or conjugation in the KMS weighting shows up.
    """
    rng = np.random.default_rng(seed)
    p = rng.dirichlet(np.full(d, 3.0))
    U = _unitary(d, rng)
    ops, rates = [], []
    for i in range(d):
        for j in range(i):
            k = rng.uniform(0.3, 1.2)
            for a, b in ((i, j), (j, i)):
                op = np.zeros((d, d), dtype=complex)
                op[a, b] = 1.0
                ops.append(U @ op @ U.conj().T)
                rates.append(k * np.sqrt(p[a] / p[b]))
    V = _unitary(d, rng)
    rho0 = V @ np.diag([0.9, 0.08, 0.02]) @ V.conj().T
    L = build_liouvillian(np.zeros((d, d)), ops, rates)
    return L, U @ np.diag(p) @ U.conj().T, U, rho0


def _cycle(forward: float, backward: float) -> np.ndarray:
    ops, rates = [], []
    for i in range(3):
        for a, b, g in (((i + 1) % 3, i, forward), (i, (i + 1) % 3, backward)):
            op = np.zeros((3, 3), dtype=complex)
            op[a, b] = 1.0
            ops.append(op)
            rates.append(g)
    return build_liouvillian(np.zeros((3, 3)), ops, rates)


def _status(curve: np.ndarray, t: np.ndarray = T, rel: float = 1e-8) -> str:
    return assess_nonnegative_mixture(t, curve, rel * float(np.abs(curve).max())).status


@pytest.mark.parametrize("seed", range(5))
def test_reversible_generators_have_no_defect_and_mixture_shaped_curves(seed: int) -> None:
    L, sigma, _, rho0 = _reversible(seed)
    assert np.abs(sigma - np.diag(np.diag(sigma))).max() > 1e-2
    np.testing.assert_allclose(steady_state(L), sigma, atol=1e-10)
    assert kms_detailed_balance_defect(L, sigma) < 1e-13
    states = _evolve(L, rho0, T)
    assert _status(kms_overlap(states, sigma)) == "COMPATIBLE"
    assert _status(kms_chi_squared(states, sigma)) == "COMPATIBLE"
    # Self-adjointness also ties the two curves together: chi^2(t) = C(2 t).
    np.testing.assert_allclose(
        kms_overlap(states, sigma)[::2],
        kms_chi_squared(states, sigma)[: T.size // 2 + 1],
        rtol=1e-9,
    )


@pytest.mark.parametrize("seed", range(5))
def test_a_commuting_hamiltonian_shows_in_the_overlap_but_not_in_chi_squared(seed: int) -> None:
    """Thermal generator with its own Hamiltonian: KMS normal, not KMS symmetric.

    Only the chi-squared curve may be read as "not a thermal generator".
    """
    L, sigma, U, rho0 = _reversible(seed)
    H = U @ np.diag([0.0, 0.8, 1.9]) @ U.conj().T  # commutes with sigma and with [D, .]
    L = L + build_liouvillian(H, [], [])
    np.testing.assert_allclose(steady_state(L), sigma, atol=1e-10)
    assert kms_detailed_balance_defect(L, sigma) > 1e-2
    assert kms_normality_defect(L, sigma) < 1e-13
    states = _evolve(L, rho0, T)
    assert _status(kms_overlap(states, sigma)) == "EXCLUDED"
    assert _status(kms_chi_squared(states, sigma)) == "COMPATIBLE"


def test_a_thermal_qubit_in_equilibrium_has_an_oscillating_overlap() -> None:
    """``C(t)`` of a coherence is ``exp(-Gamma t) cos(omega t)`` times a constant."""
    omega, down, up = 1.5, 1.3, 0.3
    L = build_liouvillian(0.5 * omega * np.diag([1.0, -1.0]), [LOWER, LOWER.conj().T], [down, up])
    sigma = np.diag([down, up]).astype(complex) / (down + up)
    rho0 = sigma + 0.3 * (LOWER + LOWER.conj().T)
    states = _evolve(L, rho0, T)
    decay = np.exp(-0.5 * (down + up) * T)
    overlap, chi2 = kms_overlap(states, sigma), kms_chi_squared(states, sigma)
    np.testing.assert_allclose(overlap / overlap[0], decay * np.cos(omega * T), atol=1e-10)
    np.testing.assert_allclose(chi2 / chi2[0], decay**2, atol=1e-10)
    assert _status(overlap) == "EXCLUDED"
    assert _status(chi2) == "COMPATIBLE"


def test_a_hamiltonian_commuting_with_a_degenerate_state_can_still_break_normality() -> None:
    """Resonantly driven dephasing: ``[H, sigma] = 0`` for ``sigma = I/2``, a symmetric
    dissipator, hence detailed balance in the sense of Alicki. Not KMS normal.
    """
    H = 0.6 * (LOWER + LOWER.conj().T)
    L = build_liouvillian(H, [np.diag([1.0, -1.0]).astype(complex)], [0.4])
    sigma = np.eye(2) / 2.0
    np.testing.assert_allclose(steady_state(L), sigma, atol=1e-10)
    assert kms_normality_defect(L, sigma) > 0.1
    states = _evolve(L, np.diag([0.98, 0.02]).astype(complex), T)
    assert _status(kms_chi_squared(states, sigma)) == "EXCLUDED"


def _hopping_chain(n: int, right: float, left: float) -> tuple[np.ndarray, np.ndarray]:
    """Incoherent biased hopping on an open chain: ``(L, sigma)``, both exact."""
    ops, rates = [], []
    for i in range(n - 1):
        op = np.zeros((n, n), dtype=complex)
        op[i + 1, i] = 1.0
        ops += [op, op.T.copy()]
        rates += [right, left]
    weight = (right / left) ** np.arange(n)
    return build_liouvillian(np.zeros((n, n)), ops, rates), np.diag(weight / weight.sum()) + 0j


def test_kms_symmetry_does_not_exclude_a_delay_that_grows_with_the_system() -> None:
    """Skin-effect chain: ``D2b = D1`` exactly, and the trace distance lags ever longer.

    This refutes "no F5 label when D2b = D1" as a decision rule. The KMS weight
    ``sigma^{-1/2}`` is exponentially large at the far end of the chain and hides
    the delay that the trace distance shows.
    """
    delays = []
    for n in (3, 5, 7):
        L, sigma = _hopping_chain(n, 1.0, 0.1)
        assert kms_detailed_balance_defect(L, sigma) < 1e-10
        assert kms_normality_defect(L, sigma) < 1e-10
        gap = float(np.sort(-np.linalg.eigvals(L).real)[1])
        assert kms_gap(L, sigma) == pytest.approx(gap, rel=1e-6)
        start = np.zeros((n, n), dtype=complex)
        start[0, 0] = 1.0  # opposite end of the edge at which sigma sits
        t = np.linspace(0.0, 12.0 / gap, 60)
        distance = np.array([trace_distance(r, sigma) for r in _evolve(L, start, t)])
        delays.append(float(np.max(np.log(distance / distance[0]) + gap * t)))
        # The bound that KMS symmetry does give, and that grows with n as well.
        assert delays[-1] <= 0.5 * np.log(1.0 / sigma[0, 0].real)
    assert delays[0] < 0.5
    assert np.all(np.diff(delays) > 1.0)


def test_the_normality_defect_is_a_bounded_unit_free_number() -> None:
    shift = np.zeros((4, 4))
    shift[0, 1] = 1.0  # ||[S, S^T]|| = sqrt(2) ||S||^2: the largest possible value
    mixed = np.eye(2) / 2.0
    assert kms_normality_defect(shift, mixed) == pytest.approx(1.0)
    assert kms_normality_defect(0.0 * shift, mixed) == 0.0
    H = 0.6 * (LOWER + LOWER.conj().T)
    L = build_liouvillian(H, [LOWER], [1.0])
    sigma = steady_state(L)
    base = kms_normality_defect(L, sigma)
    assert 0.05 < base < 1.0
    for c in (1e-200, 1e200):
        assert kms_normality_defect(c * L, sigma) == pytest.approx(base)
        assert kms_detailed_balance_defect(c * L, sigma) == pytest.approx(
            kms_detailed_balance_defect(L, sigma)
        )


def test_the_defect_agrees_with_the_gram_adjoint() -> None:
    """Independent route: self-adjointness of L^H for the KMS Gram matrix."""
    for seed, coupling in ((0, 0.0), (1, 0.7)):
        L, sigma, U, _ = _reversible(seed)
        if coupling:
            L = L + build_liouvillian(coupling * U @ np.diag([0, 1, 3]) @ U.conj().T, [], [])
        evals, evecs = np.linalg.eigh(sigma)
        root = (evecs * np.sqrt(evals)) @ evecs.conj().T
        heisenberg = L.conj().T
        gap = np.linalg.norm(gram_adjoint(L, np.kron(root.conj(), root)) - heisenberg)
        symmetric = gap < 1e-11 * np.linalg.norm(L)
        assert symmetric == (kms_detailed_balance_defect(L, sigma) < 1e-12)
        assert symmetric == (coupling == 0.0)


def test_a_biased_cycle_is_invisible_to_the_norm_but_not_to_the_overlap() -> None:
    """COMPATIBLE is not evidence for detailed balance."""
    sigma = np.eye(3) / 3.0
    states = _evolve(_cycle(3.0, 1.0), np.diag([0.9, 0.05, 0.05]).astype(complex), T)
    assert kms_detailed_balance_defect(_cycle(3.0, 1.0), sigma) > 0.1
    assert _status(kms_chi_squared(states, sigma)) == "COMPATIBLE"
    assert _status(kms_overlap(states, sigma)) == "EXCLUDED"
    balanced = _evolve(_cycle(2.0, 2.0), np.diag([0.9, 0.05, 0.05]).astype(complex), T)
    assert _status(kms_overlap(balanced, sigma)) == "COMPATIBLE"


def test_relative_entropy_of_one_reversible_mode_defeats_the_whole_hierarchy() -> None:
    """D6 is non-linear in the state: one mode, yet no M0-M3b curve and no mixture.

    For a two-level system with stationary weights ``p`` and one real decay rate
    the relative entropy is a power series in ``x = exp(-G t)`` whose cubic
    coefficient ``-(1/p_0^2 - 1/p_1^2) delta^3 / 6`` changes sign with the initial
    deviation ``delta``.
    """
    L = build_liouvillian(np.zeros((2, 2)), [LOWER, LOWER.conj().T], [1.0, 0.3])
    sigma = steady_state(L)
    assert kms_detailed_balance_defect(L, sigma) < 1e-14
    states = _evolve(L, np.diag([0.05, 0.95]).astype(complex), T)
    entropy = np.array([relative_entropy(rho, sigma) for rho in states])
    err = 1e-8 * float(entropy.max())
    report = assess_hankel_sign(T, entropy, err)
    assert report.excluded_models == ("M0", "M1", "M2", "M3a", "M3b")
    assert assess_nonnegative_mixture(T, entropy, err).status == "EXCLUDED"
    # The KMS curves of the same trajectory are one clean exponential.
    for curve in (kms_overlap(states, sigma), kms_chi_squared(states, sigma)):
        assert _status(curve) == "COMPATIBLE"
        assert assess_hankel_sign(T, curve, 1e-8 * curve.max()).excluded_models == ()


def test_trace_distance_can_fail_the_mixture_test_under_detailed_balance() -> None:
    L, sigma, U, _ = _reversible(1)
    rho0 = U @ np.diag([0.75, 0.2, 0.05]) @ U.conj().T
    states = _evolve(L, rho0, T)
    distance = np.array([trace_distance(rho, sigma) for rho in states])
    assert kms_detailed_balance_defect(L, sigma) < 1e-13
    assert _status(distance) == "EXCLUDED"
    assert _status(kms_overlap(states, sigma)) == "COMPATIBLE"


def test_gap_envelope_holds_in_the_kms_norm_but_not_in_trace_distance() -> None:
    """Detailed balance forbids slower-than-gap decay in the KMS norm only.

    In trace distance two modes can cancel in the initial deviation and stop doing
    so once the faster one is gone. "Provably no phantom relaxation" is therefore a
    statement about a norm.
    """
    p = np.array([0.19, 0.36, 0.45])
    k = np.array([[0.0, 1.7, 0.14], [1.7, 0.0, 1.14], [0.14, 1.14, 0.0]])
    ops, rates = [], []
    for a, b in itertools.permutations(range(3), 2):
        op = np.zeros((3, 3), dtype=complex)
        op[a, b] = 1.0
        ops.append(op)
        rates.append(k[a, b] * np.sqrt(p[a] / p[b]))
    L, sigma = build_liouvillian(np.zeros((3, 3)), ops, rates), np.diag(p).astype(complex)
    assert kms_detailed_balance_defect(L, sigma) < 1e-14
    gap = np.sort(-np.linalg.eigvals(L).real)[1]
    t = np.linspace(0.0, 6.0 / gap, 40)
    states = _evolve(L, np.diag([0.4, 0.37, 0.23]).astype(complex), t)
    kms = np.sqrt(kms_chi_squared(states, sigma)) * np.exp(gap * t)
    trace = np.array([trace_distance(r, sigma) for r in states]) * np.exp(gap * t)
    assert np.all(kms <= kms[0] * (1.0 + 1e-9))
    assert trace.max() > 1.1 * trace[0]
    assert trace.max() <= 0.5 * kms[0]


@pytest.mark.parametrize("seed", range(4))
def test_the_kms_gap_bounds_the_kms_norm_of_any_generator(seed: int) -> None:
    """``||rho_t - sigma||_KMS <= exp(-D2b t) ||rho_0 - sigma||_KMS`` needs no detailed
    balance. Hence D2b = D1 rules out slower-than-gap decay in this norm, and
    without detailed balance D2b < D1 leaves room for it.
    """
    rng = np.random.default_rng([208, seed])
    ops = [rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)) for _ in range(2)]
    H = rng.normal(size=(3, 3))
    L = build_liouvillian(H + H.T, ops, [1.0, 1.0])
    sigma = steady_state(L)
    gap = np.sort(-np.linalg.eigvals(L).real)[1]
    symmetrised = kms_gap(L, sigma)
    assert 0.0 < symmetrised < 0.99 * gap
    t = np.linspace(0.0, 4.0 / gap, 40)
    norm = np.sqrt(kms_chi_squared(_evolve(L, np.diag([1.0, 0.0, 0.0]) + 0j, t), sigma))
    assert np.all(norm <= norm[0] * np.exp(-symmetrised * t) * (1.0 + 1e-7))


def test_defect_is_independent_of_the_time_unit() -> None:
    L = _cycle(3.0, 1.0)
    base = kms_detailed_balance_defect(L, np.eye(3) / 3.0)
    for c in (1e-9, 1e9):
        assert kms_detailed_balance_defect(c * L, np.eye(3) / 3.0) == pytest.approx(base)
    assert kms_detailed_balance_defect(0.0 * L, np.eye(3) / 3.0) == 0.0


def test_chi_squared_matches_the_trace_formula() -> None:
    _, sigma, _, rho0 = _reversible(2)
    evals, evecs = np.linalg.eigh(sigma)
    s = (evecs / np.sqrt(evals)) @ evecs.conj().T
    delta = rho0 - sigma
    expected = np.trace(delta @ s @ delta @ s).real
    assert float(kms_chi_squared(rho0, sigma)) == pytest.approx(expected, rel=1e-12)
    assert float(kms_overlap(rho0[None], sigma)[0]) == pytest.approx(expected, rel=1e-12)


def test_invalid_reference_states_are_refused() -> None:
    pure = np.diag([1.0, 0.0]).astype(complex)
    mixed = np.eye(2) / 2.0
    with pytest.raises(ValueError, match="full-rank"):
        kms_chi_squared(mixed, pure)
    with pytest.raises(ValueError, match="full-rank"):
        kms_detailed_balance_defect(np.zeros((4, 4)), pure)
    with pytest.raises(ValueError, match="square"):
        kms_chi_squared(mixed, np.ones((2, 3)))
    with pytest.raises(ValueError, match="finite"):
        kms_chi_squared(mixed, np.full((2, 2), np.nan))
    # A trajectory reshaped along the wrong axes is not a sequence of states.
    skew = np.array([[0.5, 0.2], [0.1, 0.5]])
    for states, sigma in ((skew, mixed), (mixed, skew), (np.stack([mixed, skew]), mixed)):
        with pytest.raises(ValueError, match="Hermitian"):
            kms_chi_squared(states, sigma)
    with pytest.raises(ValueError, match="states must be finite"):
        kms_overlap(np.full((3, 2, 2), np.inf), mixed)
    with pytest.raises(ValueError, match="do not match"):
        kms_chi_squared(np.eye(3) / 3.0, mixed)
    with pytest.raises(ValueError, match="n_times"):
        kms_overlap(mixed, mixed)
    with pytest.raises(ValueError, match="expected"):
        kms_detailed_balance_defect(np.zeros((9, 9)), mixed)
    for check in (kms_detailed_balance_defect, kms_normality_defect):
        with pytest.raises(ValueError, match="L_super must be finite"):
            check(np.full((4, 4), np.nan), mixed)
