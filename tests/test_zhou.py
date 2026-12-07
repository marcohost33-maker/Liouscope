"""Tests for v0.2.1 Zhou D24 predictor."""

from __future__ import annotations

import dataclasses
import warnings
from pathlib import Path

import numpy as np
import pytest
import scipy.linalg as sla

from liouscope import _zhou, build_liouvillian
from liouscope._types import ZhouPredictorResult


def test_zhou_claim_status_is_reference_verified_predictor_not_a_bound():
    """Finding 2026-12-04: the predictor is no bound; the reference is verified.

    The D24 Zhou predictor cites arXiv:2601.06256, which was independently
    verified to exist (Yi-Neng Zhou, "Universal Predictors for Mixing Time
    more than Liouvillian Gap", v3 2026-05-20). ``mixing_time_predictor`` is
    in the same family as Zhou's Eq.(16) but omits its ``N_mode`` factor, so
    it is a predictor and bounds nothing
    (``test_mixing_time_predictor_is_not_an_upper_bound``). The superseded status
    ``reference-verified-bound-coarser`` called it a coarser upper bound; the
    module must advertise the corrected status so downstream tooling never
    presents the predictor as a bound.
    """
    assert _zhou.CLAIM_STATUS == "reference-verified-predictor-not-a-bound"
    assert "UNVERIFIED" not in _zhou.CLAIM_REFERENCE
    assert "2601.06256" in _zhou.CLAIM_REFERENCE
    assert "Yi-Neng Zhou" in _zhou.CLAIM_REFERENCE


def test_zhou_returns_bounds(pauli):
    L = build_liouvillian(0.5 * pauli["X"], [pauli["Z"]], [0.3])
    res = _zhou.compute_zhou_predictor(L, epsilon=1e-3)
    assert res.converged
    assert res.mixing_time_predictor >= res.mixing_time_lower > 0


def test_zhou_handles_zero_gap():
    L = np.zeros((4, 4), dtype=complex)
    res = _zhou.compute_zhou_predictor(L, epsilon=1e-3)
    assert not res.converged
    assert np.isinf(res.mixing_time_lower) or np.isinf(res.mixing_time_predictor)


def test_zhou_handles_supplied_gap(pauli):
    L = build_liouvillian(0.5 * pauli["X"], [pauli["Z"]], [0.3])
    res = _zhou.compute_zhou_predictor(L, epsilon=1e-3, gap=0.3, petermann_factor=1.1)
    assert res.converged
    assert res.mixing_time_lower > 0


def test_zhou_result_carries_gap_and_petermann():
    """Result records the gap and Petermann factor so it can be rescaled."""
    sx = np.array([[0, 1], [1, 0]], dtype=complex)
    sz = np.array([[1, 0], [0, -1]], dtype=complex)
    L = build_liouvillian(0.5 * sx, [sz], [0.3])
    res = _zhou.compute_zhou_predictor(L, epsilon=1e-3)
    assert np.isfinite(res.gap) and res.gap > 0
    assert np.isfinite(res.petermann_factor) and res.petermann_factor >= 1.0


def test_zhou_rescale_matches_recompute():
    """Rescaling via :func:`rescale_mixing_time_predictor` matches a fresh computation."""
    sx = np.array([[0, 1], [1, 0]], dtype=complex)
    sz = np.array([[1, 0], [0, -1]], dtype=complex)
    L = build_liouvillian(0.5 * sx, [sz], [0.3])
    res = _zhou.compute_zhou_predictor(L, epsilon=1e-3)
    new_eps = 1e-6
    rescaled = _zhou.rescale_mixing_time_predictor(res, eps=new_eps)
    fresh = _zhou.compute_zhou_predictor(L, epsilon=new_eps)
    assert abs(rescaled - fresh.mixing_time_predictor) < 1e-9
    # Tighter epsilon means longer mixing time.
    assert rescaled > res.mixing_time_predictor


def test_zhou_rescale_identity():
    sx = np.array([[0, 1], [1, 0]], dtype=complex)
    sz = np.array([[1, 0], [0, -1]], dtype=complex)
    L = build_liouvillian(0.5 * sx, [sz], [0.3])
    res = _zhou.compute_zhou_predictor(L, epsilon=1e-3)
    assert _zhou.rescale_mixing_time_predictor(res) == res.mixing_time_predictor
    assert _zhou.rescale_mixing_time_predictor(res, eps=res.epsilon) == res.mixing_time_predictor


def test_zhou_rescale_rejects_unconverged():
    res = _zhou.compute_zhou_predictor(np.zeros((4, 4), dtype=complex), epsilon=1e-3)
    with pytest.raises(ValueError, match="converge"):
        _zhou.rescale_mixing_time_predictor(res, eps=1e-6)


# --- Anchor (Zhou predictor) -------------------------------------------------
# Hand-derived oracle for the v0.2.1 D24 predictor. Pure dephasing of a single
# qubit (H = 0, single jump operator Z, rate gamma = 0.5):
#   * The GKSL dissipator gamma*(Z rho Z - rho) acts on the two coherences with
#     eigenvalue -2*gamma = -1.0 and on the two populations with eigenvalue 0.
#     Hence the Liouvillian spectrum is {0, 0, -1, -1} and the spectral gap is
#     Delta = -max Re(lambda != 0) = 1.0  (verified numerically below).
#   * The Liouvillian is diagonal in the operator basis -> normal -> every
#     Petermann factor is exactly 1, so K_max = 1.
#   * Zhou's simplified universal form then collapses both bounds onto
#       t_lower = t_upper = log(1/eps)/Delta = log(1000) = 6.907755278982137
#     for eps = 1e-3. This is a closed-form orcale independent of the impl.
def test_anchor_zhou_pure_dephasing_closed_form():
    z = np.array([[1, 0], [0, -1]], dtype=complex)
    h0 = np.zeros((2, 2), dtype=complex)
    L = build_liouvillian(h0, [z], [0.5])
    eps = 1e-3
    res = _zhou.compute_zhou_predictor(L, epsilon=eps)

    assert res.converged
    # Gap and Petermann are exact for this normal, diagonal Liouvillian.
    np.testing.assert_allclose(res.gap, 1.0, atol=1e-9)
    np.testing.assert_allclose(res.petermann_factor, 1.0, atol=1e-9)
    # K = 1 -> sqrt(K) = 1 -> both bounds equal log(1/eps)/gap.
    expected = float(np.log(1.0 / eps) / 1.0)
    np.testing.assert_allclose(res.mixing_time_lower, expected, atol=1e-9)
    np.testing.assert_allclose(res.mixing_time_predictor, expected, atol=1e-9)


def test_zhou_defective_mode_does_not_poison_kmax():
    """A near-defective mode (denom -> 0) must be skipped, not yield inf K_max.

    The Petermann-style guard in _zhou uses the canonical EPS_DIV floor and
    ``continue`` so that t_upper stays finite when a mode is (numerically)
    defective. A 2x2 Jordan-like generator has a vanishing left/right overlap;
    the predictor must still return a finite, converged value. Skipping the
    defective pair is admissible for the predictor only (finding 2026-12-04):
    the numerical upper bound makes no claim on the same operator.
    """
    # Jordan block embedded so it has a real spectral gap and a defective pair.
    L = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 1.0, 0.0],
            [0.0, 0.0, -1.0, 0.0],
            [0.0, 0.0, 0.0, -2.0],
        ],
        dtype=complex,
    )
    res = _zhou.compute_zhou_predictor(L, epsilon=1e-3)
    assert res.converged
    assert np.isfinite(res.mixing_time_predictor)
    assert np.isfinite(res.petermann_factor)
    assert res.mixing_time_upper_numerical == np.inf


# --------------------------------------------------------------------------
# Round-13 review: the D24 recomputation must use the certified eigensolve.
# --------------------------------------------------------------------------

# Local copy of the #112 stiff fixture (the ``tests`` directory is not an
# importable package on the CI runner, so no cross-test import).
_STIFF_PAIRS = [(0, 3), (0, 2), (1, 0), (3, 2), (2, 1)]
_STIFF_RATES = [7.28e-6, 3.67e-5, 1.53e-5, 2.70e5, 1.42e-5]
_STIFF_TRUE_GAP = 1.074e-5


def _classical_network(pairs, rates, d=4):
    jumps = []
    for (to, frm) in pairs:
        j = np.zeros((d, d), dtype=complex)
        j[to, frm] = 1.0
        jumps.append(j)
    return build_liouvillian(np.zeros((d, d), dtype=complex), jumps, rates)


def test_zhou_recompute_uses_the_certified_spectrum():
    """D24 must not retain the solver failure the other layers repair.

    On the stiff #112 network the raw ``zgeev`` spectrum loses the exact zero
    mode and leaves a spurious ``7.28e-6`` in its place, shifting the whole
    predicted mixing-time window by ~30%. The certified solve recovers the
    physical gap ``1.074e-5``.
    """
    lsup = _classical_network(_STIFF_PAIRS, _STIFF_RATES)
    result = _zhou.compute_zhou_predictor(lsup, epsilon=0.05)
    assert result.converged is True
    assert result.gap == pytest.approx(_STIFF_TRUE_GAP, rel=1e-3)
    assert result.gap != pytest.approx(7.28e-6, rel=1e-3)  # the pre-fix value


def test_zhou_unresolved_spectrum_returns_unconverged():
    """An unresolved eigendecomposition must not drive a mixing-time claim.

    With the fast rate pushed to ``1e8`` the spectral spread defeats every
    repair route (issues #112/#113): the honest answer is an unconverged
    record, not bounds built on a demonstrably wrong spectrum.
    """
    from liouscope.numerics.linalg import certified_eig

    lsup = _classical_network(
        _STIFF_PAIRS, [7.28e-6, 3.67e-5, 1.53e-5, 1.0e8, 1.42e-5]
    )
    _decomp, cert = certified_eig(lsup)
    if cert.resolved:  # pragma: no cover - guard against future solver changes
        pytest.skip("fixture no longer produces an unresolved spectrum")

    result = _zhou.compute_zhou_predictor(lsup, epsilon=0.05)
    assert result.converged is False
    assert np.isinf(result.mixing_time_lower)
    assert np.isinf(result.mixing_time_predictor)
    assert np.isnan(result.gap)
    assert np.isnan(result.petermann_factor)

    # Caller-supplied values are honoured in the unconverged record, exactly
    # like the existing no-nonzero-modes branch.
    supplied = _zhou.compute_zhou_predictor(lsup, epsilon=0.05, gap=0.5)
    assert supplied.converged is False
    assert supplied.gap == 0.5


def test_zhou_inapplicable_certificate_falls_back_to_the_radius_filter():
    """Round-14: the operator bound is not a cutoff without trace preservation.

    A non-trace-preserving, strongly non-normal input has no guaranteed zero
    mode; its certificate bound (~2.2e3 here) exceeds the whole spectrum, and
    filtering with it discarded every eigenvalue -- D24 reported gap 0.0 /
    unconverged for a well-separated spectrum with true gap 1.
    """
    A = np.diag([-1.0, -2.0, -3.0, -4.0]).astype(complex)
    A[0, 3] = 1.0e16
    result = _zhou.compute_zhou_predictor(A, epsilon=0.05)
    assert result.converged is True
    assert result.gap == pytest.approx(1.0, rel=1e-9)


def test_zhou_gap_only_recompute_uses_the_eigenvalue_certificate():
    """Round-16: the certificate must match what the partial path consumes.

    With ``petermann_factor`` supplied no eigenvectors are read, so the
    (wider-ladder) eigenvalue certificate decides. On this stiff network it
    resolves a usable gap while only the round-15 eigenvector gate fails --
    requiring ``certified_eig`` here returned an unnecessary unconverged
    record with a NaN gap.
    """
    from liouscope.numerics.linalg import certified_eig, certified_eigvals

    pairs = [(2, 0), (0, 3), (3, 1), (1, 3), (0, 2), (1, 0)]
    rates = [4.452e-05, 1.005e+06, 2.452e-06, 6.823e-06, 4.239e-06, 4.307e-05]
    lsup = _classical_network(pairs, rates)

    ev, cert_vals = certified_eigvals(lsup)
    _decomp, cert_eig = certified_eig(lsup)
    if not cert_vals.resolved or cert_eig.resolved:  # pragma: no cover
        pytest.skip("fixture no longer separates the two certificates")

    gap_expected = float(-np.max(ev[np.abs(ev) > cert_vals.bound].real))
    result = _zhou.compute_zhou_predictor(lsup, epsilon=0.05, petermann_factor=2.0)
    assert result.converged is True
    assert result.gap == pytest.approx(gap_expected, rel=1e-9)
    assert result.petermann_factor == 2.0

    # The full recompute still needs eigenvectors and must stay fail-closed.
    full = _zhou.compute_zhou_predictor(lsup, epsilon=0.05)
    assert full.converged is False
    assert np.isnan(full.gap)


# --------------------------------------------------------------------------
# Finding 2026-12-04: what each D24 time guarantees (trace norm ||.||_1).
# --------------------------------------------------------------------------
#
# Error model for the tolerances below (issue #180): every checked quantity is
# a ratio of O(1) numbers formed by ``expm`` (Pade, relative error ~1e-15 for
# these ||tL|| <= 1e2 operators), Hermitian eigenvalues (backward stable) and
# eigenvectors whose condition is at most ~1e2 here. A relative tolerance of
# 1e-9 sits orders of magnitude above that rounding and orders of magnitude
# below every effect asserted (the smallest, the two-qubit excess, is 5e-4).

_TOL = 1.0e-9
_EPS = 1.0e-3


def _vec(rho):
    return rho.reshape(-1, order="F")


def _unvec(v, d):
    return v.reshape(d, d, order="F")


def _kron_all(ops):
    out = np.array([[1.0 + 0.0j]])
    for op in ops:
        out = np.kron(out, op)
    return out


def _on_qubit(op, k, n):
    return _kron_all([op if i == k else np.eye(2, dtype=complex) for i in range(n)])


def _dephasing_qubits(n):
    """``n`` independent dephasing qubits: normal, gap 1, every factor 1."""
    z = np.diag([1.0, -1.0]).astype(complex)
    jumps = [_on_qubit(z, k, n) for k in range(n)]
    return build_liouvillian(np.zeros((2**n, 2**n), dtype=complex), jumps, [0.5] * n)


def _depolarizing_qubits(n):
    paulis = [
        np.array([[0, 1], [1, 0]], dtype=complex),
        np.array([[0, -1j], [1j, 0]], dtype=complex),
        np.diag([1.0, -1.0]).astype(complex),
    ]
    jumps = [_on_qubit(p, k, n) for k in range(n) for p in paulis]
    return build_liouvillian(
        np.zeros((2**n, 2**n), dtype=complex), jumps, [0.25] * len(jumps)
    )


_SIGMA_MINUS = np.array([[0, 1], [0, 0]], dtype=complex)


def _driven_damped_qubit():
    """Resonant drive, non-normal; the slowest eigenvalue is real, ``-1/2``."""
    sx = np.array([[0, 1], [1, 0]], dtype=complex)
    return build_liouvillian(2.0 * sx, [_SIGMA_MINUS], [1.0])


def _precessing_damped_qubit():
    """Precession plus decay: the slowest eigenvalues are ``-1/2 +- 2i``."""
    return build_liouvillian(np.diag([1.0, -1.0]).astype(complex), [_SIGMA_MINUS], [1.0])


def _random_gksl(d, seed):
    gen = np.random.default_rng(seed)
    h = gen.normal(size=(d, d)) + 1j * gen.normal(size=(d, d))
    jumps = [gen.normal(size=(d, d)) + 1j * gen.normal(size=(d, d)) for _ in range(2)]
    return build_liouvillian((h + h.conj().T) / 2, jumps, list(gen.uniform(0.2, 1.0, 2)))


# Seeds 3 give a complex slowest eigenvalue (-2.10 - 1.48i, -3.25 + 2.26i).
_WINDOW_CASES = {
    "dephasing-1": lambda: _dephasing_qubits(1),
    "dephasing-3": lambda: _dephasing_qubits(3),
    "depolarizing-2": lambda: _depolarizing_qubits(2),
    "driven-damped": _driven_damped_qubit,
    "precessing-damped": _precessing_damped_qubit,
    "random-d3": lambda: _random_gksl(3, 3),
    "random-d4": lambda: _random_gksl(4, 3),
}
_COMPLEX_SLOWEST = ("precessing-damped", "random-d3", "random-d4")


def _stationary_projector(L):
    """Spectral projector onto ``ker L``, from null spaces (independent path)."""
    right = sla.null_space(L, rcond=1e-10)
    left = sla.null_space(L.conj().T, rcond=1e-10)
    return right @ np.linalg.solve(left.conj().T @ right, left.conj().T)


def _trace_norm(x):
    return float(np.sum(np.abs(np.linalg.eigvalsh((x + x.conj().T) / 2))))


def _numerical_radius_witness(obs):
    """Unit vector maximising ``|<psi|obs|psi>|`` (grid, then ternary search)."""

    def top(theta):
        h = (np.exp(1j * theta) * obs + np.exp(-1j * theta) * obs.conj().T) / 2
        vals, vecs = np.linalg.eigh(h)
        return vals[-1], vecs[:, -1]

    grid = np.linspace(0.0, 2.0 * np.pi, 2048, endpoint=False)
    best = grid[int(np.argmax([top(t)[0] for t in grid]))]
    lo, hi = best - np.pi / 1024, best + np.pi / 1024
    for _ in range(100):
        m1, m2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        if top(m1)[0] < top(m2)[0]:
            lo = m1
        else:
            hi = m2
    return top((lo + hi) / 2)[1]


@pytest.mark.parametrize("case", sorted(_WINDOW_CASES))
def test_mixing_time_lower_bounds_the_trace_norm_mixing_time(case):
    """``||X(t)||_1 >= e^{-gap t}``: no state mixes before ``ln(1/eps)/gap``.

    The witness is the module docstring's proof: a pure state maximising
    ``|<psi|A|psi>|`` for a Heisenberg eigen-observable ``A`` of the slowest
    decaying eigenvalue. Covers a complex slowest eigenvalue (precessing damped
    qubit, random generators), a degenerate one (depolarizing pair), a
    non-normal real one (driven damped qubit) and the equality case (one
    dephasing qubit).
    """
    from liouscope.numerics.linalg import certified_eig

    L = _WINDOW_CASES[case]()
    d = int(round(np.sqrt(L.shape[0])))
    res = _zhou.compute_zhou_predictor(L, epsilon=_EPS)
    decomp, cert = certified_eig(L)
    ev = decomp.eigenvalues
    decaying = np.flatnonzero(np.abs(ev) > cert.zero_set_tolerance(ev, name="ev"))
    j = decaying[np.argmax(ev[decaying].real)]
    assert -ev[j].real == pytest.approx(res.gap, rel=_TOL)
    # tr(obs L[X]) = lambda tr(obs X) for the left eigenvector l: obs = mat(l)^H.
    obs = _unvec(decomp.left_vectors[:, j], d).conj().T
    probe = np.arange(d * d, dtype=float).reshape(d, d) + 0j
    lhs = np.trace(obs @ _unvec(L @ _vec(probe), d))
    assert lhs == pytest.approx(ev[j] * np.trace(obs @ probe), rel=1e-9, abs=1e-9)

    psi = _numerical_radius_witness(obs)
    rho0 = np.outer(psi, psi.conj())
    rho_inf = _unvec(_stationary_projector(L) @ _vec(rho0), d)
    times = np.linspace(0.0, 1.5 * res.mixing_time_lower, 16)
    ratios = [
        _trace_norm(_unvec(sla.expm(t * L) @ _vec(rho0), d) - rho_inf) * np.exp(res.gap * t)
        for t in times
    ]
    assert min(ratios) >= 1.0 - _TOL
    at_lower = _trace_norm(_unvec(sla.expm(res.mixing_time_lower * L) @ _vec(rho0), d) - rho_inf)
    assert at_lower >= _EPS * (1.0 - _TOL)
    if case == "dephasing-1":  # the bound is attained: ||X(t)||_1 = e^{-t}
        assert max(ratios) == pytest.approx(1.0, rel=_TOL)
    if case in _COMPLEX_SLOWEST:
        assert abs(ev[j].imag) > 0.1  # the complex case is really exercised


@pytest.mark.parametrize("n", [2, 3])
def test_mixing_time_predictor_is_not_an_upper_bound(n):
    """Finding 2026-12-04: the predictor lies below the true mixing time.

    ``n`` independent dephasing qubits form a normal generator: gap 1 and
    every Petermann factor 1, so the predictor is ``ln(1/eps)``, the lower
    bound itself. The product state ``|+>^n`` is still too far from the steady
    state then: ``||X||_1 = x + x^2/2`` for ``n = 2`` and ``1.5 x + O(x^2)``
    for ``n = 3`` at ``x = e^{-t} = eps``. The missing factor is Zhou's
    ``N_mode``. The numerical upper bound holds for the same state.
    """
    L = _dephasing_qubits(n)
    d = 2**n
    res = _zhou.compute_zhou_predictor(L, epsilon=_EPS)
    assert res.petermann_factor == pytest.approx(1.0, rel=_TOL)
    assert res.gap == pytest.approx(1.0, rel=_TOL)
    assert res.mixing_time_predictor == pytest.approx(res.mixing_time_lower, rel=_TOL)

    plus = np.full(2, 1.0 / np.sqrt(2.0), dtype=complex)
    psi = _kron_all([plus[:, None]] * n).ravel()
    rho0 = np.outer(psi, psi.conj())
    rho_inf = np.eye(d, dtype=complex) / d

    def distance(t):
        return _trace_norm(_unvec(sla.expm(t * L) @ _vec(rho0), d) - rho_inf)

    expected = {2: _EPS + _EPS**2 / 2, 3: 1.5 * _EPS - 0.5 * _EPS**3}[n]
    assert distance(res.mixing_time_predictor) == pytest.approx(expected, rel=1e-9)
    assert distance(res.mixing_time_predictor) > _EPS * (1.0 + 1e-4)
    assert distance(res.mixing_time_upper_numerical) <= _EPS


def _worst_trace_norm(L, t, d, starts=24, sweeps=200, seed=0):
    """Largest ``||e^{tL}[rho_0] - rho_inf||_1`` an alternating search finds.

    A lower estimate of the supremum over states, by a see-saw on pure states
    (the supremum of a convex function is attained there). For ``X = E[psi
    psi^H]`` the sign matrix ``S`` of ``X`` gives ``||X||_1 = <psi| E^H[S]
    |psi>``, and the top eigenvector of ``E^H[S]`` cannot decrease it. Path:
    ``expm`` and null spaces, none of D24's eigenvectors.
    """
    n = d * d
    E = sla.expm(t * L) @ (np.eye(n) - _stationary_projector(L))
    gen = np.random.default_rng(seed)
    best = 0.0
    for _ in range(starts):
        psi = gen.normal(size=d) + 1j * gen.normal(size=d)
        for _ in range(sweeps):
            psi = psi / np.linalg.norm(psi)
            x = _unvec(E @ _vec(np.outer(psi, psi.conj())), d)
            vals, vecs = np.linalg.eigh((x + x.conj().T) / 2)
            sign = (vecs * np.where(vals >= 0.0, 1.0, -1.0)) @ vecs.conj().T
            dual = _unvec(E.conj().T @ _vec(sign), d)
            psi = np.linalg.eigh((dual + dual.conj().T) / 2)[1][:, -1]
        best = max(best, _trace_norm(_unvec(E @ _vec(np.outer(psi, psi.conj())), d)))
    return best


@pytest.mark.parametrize("case", sorted(_WINDOW_CASES))
def test_numerical_upper_bounds_every_state_found(case):
    """No state is farther than ``eps`` from its limit at the bound (#203).

    The bound weighs a simple eigenvalue with Zhou's ``C_j`` (induced trace
    norm of its rank-one projector), so ``sqrt(d) ||e^{tL}||_2`` no longer
    bounds it from above and cannot serve as the check. The adversarial search
    is a lower estimate of the supremum: it can refute the bound, and the
    proof is the module docstring's. The window is consistent, and at the
    lower bound the same search does find a state beyond ``eps``, so it has
    the power to refute.
    """
    L = _WINDOW_CASES[case]()
    d = int(round(np.sqrt(L.shape[0])))
    res = _zhou.compute_zhou_predictor(L, epsilon=_EPS)
    t = res.mixing_time_upper_numerical
    assert np.isfinite(t)
    assert res.mixing_time_lower <= t
    assert _worst_trace_norm(L, t, d) <= _EPS * (1.0 + _TOL)
    assert _worst_trace_norm(L, res.mixing_time_lower, d) >= _EPS * (1.0 - 1e-6)


def _simple_modes(L):
    """``(j, eigenvalues, left, right, K)`` for the unclustered decaying modes."""
    from liouscope.diagnostics.nonnormality import resolve_mode_clusters
    from liouscope.numerics.linalg import certified_eig

    decomp, cert = certified_eig(L)
    ev, vl, vr = decomp.eigenvalues, decomp.left_vectors, decomp.right_vectors
    keep = np.abs(ev) > cert.zero_set_tolerance(ev, name="ev")
    factors, clusters = resolve_mode_clusters(L, ev, vl, vr, keep)
    clustered = np.zeros(ev.size, dtype=bool)
    for members, _norm in clusters:
        clustered[members] = True
    return np.flatnonzero(keep & ~clustered), ev, vl, vr, factors


@pytest.mark.parametrize("case", ["random-d3", "random-d4", "driven-damped"])
def test_trace_norm_factor_is_the_induced_norm_of_the_projector(case):
    """``C_j = ||P_j||_{1->1}``, attained, and never above ``sqrt(d K_j)`` (#203).

    ``P_j = r_j l_j^H / (l_j^H r_j)`` is built here as a matrix on vectorised
    operators. The top singular pair ``(u, v)`` of ``sigma_j`` gives the
    rank-one input ``u v^H`` with ``||X||_1 = 1`` that attains ``C_j``, and
    random inputs stay below it. The value does not depend on the
    vectorisation convention.
    """
    L = _WINDOW_CASES[case]()
    d = int(round(np.sqrt(L.shape[0])))
    simple, _ev, vl, vr, factors = _simple_modes(L)
    assert simple.size >= 2
    gen = np.random.default_rng(1)
    for j in simple:
        left, right = vl[:, j], vr[:, j]
        c_j = _zhou._trace_norm_factor(left, right, d)
        assert c_j <= np.sqrt(d * factors[j]) * (1.0 + _TOL)
        assert c_j >= 1.0 - _TOL  # a projector: ||P||_{1->1} >= 1
        projector = np.outer(right, left.conj()) / np.vdot(left, right)
        np.testing.assert_allclose(projector @ projector, projector, atol=1e-9 * c_j)
        u, _sv, vh = np.linalg.svd(_unvec(left, d))
        attained = _schatten_1(_unvec(projector @ _vec(np.outer(u[:, 0], vh[0])), d))
        assert attained == pytest.approx(c_j, rel=1e-9)
        for _ in range(20):
            x = gen.normal(size=(d, d)) + 1j * gen.normal(size=(d, d))
            image = _unvec(projector @ _vec(x), d)
            assert _schatten_1(image) <= c_j * _schatten_1(x) * (1.0 + 1e-9)
        # Row-stacked eigenvectors are the transposed matrices: same norms.
        transposed = _zhou._trace_norm_factor(
            _unvec(left, d).T.reshape(-1), _unvec(right, d).T.reshape(-1), d
        )
        assert transposed == pytest.approx(c_j, rel=1e-12)


def _schatten_1(x):
    return float(np.sum(np.linalg.svd(x, compute_uv=False)))


def test_numerical_upper_closed_form_with_simple_eigenvalues():
    """Precessing, damped qubit: ``2 x + 2 x^2 = eps`` at ``x = e^{-t/2}`` (#203).

    The coherences ``|0><1|`` and ``|1><0|`` decay at ``-1/2 -+ 2i``: two
    simple eigenvalues with rank-one, orthogonal projectors, ``C_j = 1`` each
    (the Schatten-2 weight would be ``sqrt(2)``). The population mode at
    ``-1`` has ``rho = diag(1, -1)`` and ``sigma = |1><1|``: ``C = 2``.
    """
    res = _zhou.compute_zhou_predictor(_precessing_damped_qubit(), epsilon=_EPS)
    x = (np.sqrt(1.0 + 2.0 * _EPS) - 1.0) / 2.0
    assert res.mixing_time_upper_numerical == pytest.approx(-2.0 * np.log(x), rel=_TOL)
    # Strictly shorter than the Schatten-2 form 2 sqrt(2) x + 2 x^2 = eps.
    x2 = (np.sqrt(2.0 + 2.0 * _EPS) - np.sqrt(2.0)) / 2.0
    assert res.mixing_time_upper_numerical < -2.0 * np.log(x2) - 0.5


@pytest.mark.parametrize("case", ["dephasing-1", "depolarizing-1"])
def test_numerical_upper_closed_form_anchor(case):
    """One qubit, normal generator, one decaying cluster: ``ln(sqrt(2)/eps)``.

    The cluster's projector is orthogonal (norm 1), so the bound is
    ``sqrt(2) e^{-t} = eps``. Dephasing (two coherences at -1) and
    depolarization (three Bloch components at -1) both reach a single cluster,
    the second only through the projector norm: the per-mode factors of its
    three-fold eigenvalue depend on LAPACK's basis.
    """
    L = _dephasing_qubits(1) if case == "dephasing-1" else _depolarizing_qubits(1)
    res = _zhou.compute_zhou_predictor(L, epsilon=_EPS)
    assert res.mixing_time_upper_numerical == pytest.approx(
        np.log(np.sqrt(2.0) / _EPS), rel=_TOL
    )


def test_numerical_upper_makes_no_claim_without_its_premise(pauli):
    """``inf`` wherever the arithmetic cannot back an upper bound."""
    # Defective decaying cluster: the predictor stays finite (see
    # ``test_zhou_defective_mode_does_not_poison_kmax``), the bound does not.
    jordan = np.array(
        [[0, 0, 0, 0], [0, -1, 1, 0], [0, 0, -1, 0], [0, 0, 0, -2]], dtype=complex
    )
    res = _zhou.compute_zhou_predictor(jordan, epsilon=_EPS)
    assert res.converged and np.isfinite(res.mixing_time_predictor)
    assert res.mixing_time_upper_numerical == np.inf

    # A caller-supplied factor means no eigenvectors were read.
    L = build_liouvillian(0.5 * pauli["X"], [pauli["Z"]], [0.3])
    supplied = _zhou.compute_zhou_predictor(L, epsilon=_EPS, petermann_factor=1.0)
    assert supplied.converged and supplied.mixing_time_upper_numerical == np.inf
    # A caller-supplied gap does not enter the bound: it reads the operator.
    own = _zhou.compute_zhou_predictor(L, epsilon=_EPS)
    with_gap = _zhou.compute_zhou_predictor(L, epsilon=_EPS, gap=123.0)
    assert with_gap.mixing_time_upper_numerical == own.mixing_time_upper_numerical
    assert np.isfinite(own.mixing_time_upper_numerical)

    # Unconverged records carry no claim either.
    zero = _zhou.compute_zhou_predictor(np.zeros((4, 4), dtype=complex), epsilon=_EPS)
    assert not zero.converged and zero.mixing_time_upper_numerical == np.inf

    # Not d^2 x d^2: there is no d for ||X||_1 <= sqrt(d) ||X||_2.
    odd = _zhou.compute_zhou_predictor(np.diag([0.0, -1.0, -2.0]).astype(complex))
    assert odd.converged and odd.mixing_time_upper_numerical == np.inf

    # Eigenvalue uncertainty past the gap: ||L||_F = 1e16 and sqrt(K) ~ 3e15
    # leave rates that a backward error of 1e3 eps ||L||_F can move by ~1e19.
    stiff = np.diag([-1.0, -2.0, -3.0, -4.0]).astype(complex)
    stiff[0, 3] = 1.0e16
    res = _zhou.compute_zhou_predictor(stiff, epsilon=0.05)
    assert res.converged and res.gap == pytest.approx(1.0, rel=1e-9)
    assert res.mixing_time_upper_numerical == np.inf


def test_resolve_mode_clusters_reports_projector_norms():
    """The cluster view behind D24's bound agrees with D9's factors."""
    from liouscope.diagnostics.nonnormality import (
        cluster_resolved_petermann,
        resolve_mode_clusters,
    )
    from liouscope.numerics.linalg import certified_eig

    for L, expected in (
        (_depolarizing_qubits(1), [1.0]),
        (
            np.array(
                [[0, 0, 0, 0], [0, -1, 1, 0], [0, 0, -1, 0], [0, 0, 0, -2]],
                dtype=complex,
            ),
            [np.inf],
        ),
    ):
        decomp, cert = certified_eig(L)
        ev, vl, vr = decomp.eigenvalues, decomp.left_vectors, decomp.right_vectors
        keep = np.abs(ev) > cert.zero_set_tolerance(ev, name="ev")
        factors, clusters = resolve_mode_clusters(L, ev, vl, vr, keep)
        np.testing.assert_array_equal(
            factors, cluster_resolved_petermann(L, ev, vl, vr, keep)
        )
        norms = [norm for _members, norm in clusters]
        np.testing.assert_allclose(norms, expected, rtol=1e-12)


def test_mixing_time_predictor_can_exceed_the_numerical_bound():
    """The predictor is no lower bound either: every state has mixed before it.

    Measured on this random qutrit generator: ``K_max = 12.77`` belongs to the
    fastest mode (``Re lambda = -7.10``) while the slowest (``-1.77``) has
    ``K = 2.03``. The predictor charges the large factor at the slowest rate
    (4.626); the numerical upper bound charges each factor at its own rate
    (4.314 with Zhou's ``C_j`` weights; 4.422 with the Schatten-2 weights it
    used before issue #203).
    """
    L = _random_gksl(3, 4)
    res = _zhou.compute_zhou_predictor(L, epsilon=_EPS)
    assert res.mixing_time_predictor > res.mixing_time_upper_numerical + 0.1
    assert _worst_trace_norm(L, res.mixing_time_upper_numerical, 3) <= _EPS * (1.0 + _TOL)


# --------------------------------------------------------------------------
# Owner decision 2026-12-04 (#200): field names.
#   mixing_time_upper           -> mixing_time_predictor (deprecated alias kept)
#   mixing_time_upper_certified -> mixing_time_upper_numerical ("certified" in
#                                  D24 bound field names is kept for interval
#                                  enclosures)
# --------------------------------------------------------------------------


@pytest.mark.parametrize("case", ["predictor-above-lower", "unconverged"])
def test_deprecated_alias_returns_the_predictor_and_warns(case):
    """The old name returns the predictor bit for bit and warns at the caller.

    The converged case is the random qutrit, where the predictor (4.626)
    differs from both the lower bound and the numerical upper bound, so an
    alias wired to the wrong field cannot pass; the unconverged case pins the
    ``inf`` sentinel.
    """
    L = _random_gksl(3, 4) if case == "predictor-above-lower" else np.zeros((4, 4), complex)
    res = _zhou.compute_zhou_predictor(L, epsilon=_EPS)
    if case == "predictor-above-lower":
        assert res.mixing_time_predictor > res.mixing_time_lower + 0.1
        assert res.mixing_time_predictor > res.mixing_time_upper_numerical + 0.1
    # Record instead of ``pytest.warns`` so that a missing alias, a missing
    # warning and a wrong category each fail an assertion here, not a crash.
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        old = getattr(res, "mixing_time_upper", None)
    assert old is not None, "deprecated alias mixing_time_upper is missing"
    assert [w.category for w in record] == [DeprecationWarning]
    assert "mixing_time_predictor" in str(record[0].message)
    assert type(old) is float
    assert old.hex() == res.mixing_time_predictor.hex()
    # stacklevel=2: the warning names the caller's line, not the property.
    assert Path(record[0].filename).resolve() == Path(__file__).resolve()


def test_field_names_follow_the_owner_decision():
    """New names are the fields; the old names are no fields and no keywords."""
    names = [f.name for f in dataclasses.fields(ZhouPredictorResult)]
    assert "mixing_time_predictor" in names
    assert "mixing_time_upper_numerical" in names
    assert "mixing_time_upper" not in names
    assert "mixing_time_upper_certified" not in names

    res = _zhou.compute_zhou_predictor(_dephasing_qubits(1), epsilon=_EPS)
    assert not hasattr(res, "mixing_time_upper_certified")
    assert "mixing_time_predictor" in dataclasses.asdict(res)
    # The alias is read-only: no constructor keyword, no assignment.
    with pytest.raises(TypeError):
        dataclasses.replace(res, mixing_time_upper=1.0)
    # Assignment fails either way; which exception depends on the Python
    # version (a frozen slots dataclass's generated ``__setattr__`` raises
    # TypeError for a non-field name on 3.14, measured 2026-12-04).
    with pytest.raises((AttributeError, TypeError)):
        res.mixing_time_upper = 1.0  # type: ignore[misc]
    assert res.mixing_time_predictor == _zhou.compute_zhou_predictor(
        _dephasing_qubits(1), epsilon=_EPS
    ).mixing_time_predictor


@pytest.mark.parametrize("eps", [None, 1.0e-6])
def test_rescale_helper_reads_the_new_field_without_warning(eps):
    """``rescale_mixing_time_predictor`` must not route through the deprecated alias."""
    L = _random_gksl(3, 4)
    res = _zhou.compute_zhou_predictor(L, epsilon=_EPS)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        value = _zhou.rescale_mixing_time_predictor(res, eps=eps)
    assert [w.category for w in record] == []
    if eps is None:
        assert value.hex() == res.mixing_time_predictor.hex()
    else:  # independent path: a fresh computation at the new accuracy
        fresh = _zhou.compute_zhou_predictor(L, epsilon=eps)
        assert value == pytest.approx(fresh.mixing_time_predictor, rel=1e-9)


# --------------------------------------------------------------------------
# Issue #203: D24 follow-ups.
#   1. mixing_time_upper_bound() -> rescale_mixing_time_predictor() (alias kept)
#   2. ZhouPredictorResult.stationary_unique
#   3. Zhou's C_j as the weight of a simple eigenvalue (tests above)
#   4. clusters with internal dynamics, and the approach to an exceptional point
# --------------------------------------------------------------------------


@pytest.mark.parametrize("eps", [None, 1.0e-6])
def test_deprecated_rescale_name_returns_the_same_bits_and_warns(eps):
    """The old function name returns the new one's value bit for bit and warns."""
    res = _zhou.compute_zhou_predictor(_random_gksl(3, 4), epsilon=_EPS)
    new = _zhou.rescale_mixing_time_predictor(res, eps=eps)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        old = _zhou.mixing_time_upper_bound(res, eps=eps)
    assert [w.category for w in record] == [DeprecationWarning]
    assert "rescale_mixing_time_predictor" in str(record[0].message)
    assert type(old) is float
    assert old.hex() == new.hex()
    # stacklevel=2: the warning names the caller's line, not the alias.
    assert Path(record[0].filename).resolve() == Path(__file__).resolve()
    assert {"mixing_time_upper_bound", "rescale_mixing_time_predictor"} <= set(_zhou.__all__)

    # The alias keeps the error contract of the function it forwards to.
    unconverged = _zhou.compute_zhou_predictor(np.zeros((4, 4), dtype=complex))
    with pytest.warns(DeprecationWarning), pytest.raises(ValueError, match="did not converge"):
        _zhou.mixing_time_upper_bound(unconverged, eps=1e-6)


def test_stationary_unique_names_the_reading(pauli):
    """``True`` one steady state, ``False`` a manifold, ``None`` not determined."""
    unique = _zhou.compute_zhou_predictor(_driven_damped_qubit(), epsilon=_EPS)
    assert unique.converged and unique.stationary_unique is True
    # Pure dephasing keeps every diagonal state: 2^n zero modes.
    for n in (1, 2):
        manifold = _zhou.compute_zhou_predictor(_dephasing_qubits(n), epsilon=_EPS)
        assert manifold.converged and manifold.stationary_unique is False
    # Depolarization is degenerate in its DECAYING spectrum only.
    depol = _zhou.compute_zhou_predictor(_depolarizing_qubits(2), epsilon=_EPS)
    assert depol.stationary_unique is True

    # The eigenvalue-only path (supplied Petermann factor) still reads the spectrum.
    L = build_liouvillian(0.5 * pauli["X"], [pauli["Z"]], [0.3])
    gap_only = _zhou.compute_zhou_predictor(L, epsilon=_EPS, petermann_factor=1.0)
    assert gap_only.converged and gap_only.stationary_unique is True
    # Both supplied: no spectrum was read, nothing is known.
    supplied = _zhou.compute_zhou_predictor(L, epsilon=_EPS, gap=0.3, petermann_factor=1.0)
    assert supplied.converged and supplied.stationary_unique is None
    # Unconverged records make no statement.
    zero = _zhou.compute_zhou_predictor(np.zeros((4, 4), dtype=complex), epsilon=_EPS)
    assert not zero.converged and zero.stationary_unique is None
    # No zero mode at all: not a stationary state the flag could describe.
    decaying = _zhou.compute_zhou_predictor(np.diag([-1.0, -2.0, -3.0, -4.0]).astype(complex))
    assert decaying.converged and decaying.stationary_unique is None

    # The default keeps records built before the field existed statement-free.
    names = [f.name for f in dataclasses.fields(ZhouPredictorResult)]
    assert names[-1] == "stationary_unique"
    legacy = ZhouPredictorResult(
        mixing_time_lower=1.0, mixing_time_predictor=1.0, epsilon=_EPS, converged=True
    )
    assert legacy.stationary_unique is None


def _near_exceptional_point(delta):
    """Driven, damped qubit; ``delta = 0`` is its exceptional point.

    ``H = (Omega / 2) sigma_x`` with unit decay rate couples the Bloch
    components ``y, z`` with eigenvalues ``-3/4 +- sqrt(1/16 - Omega^2)``: a
    defective pair at ``Omega = 1/4``.
    """
    sx = np.array([[0, 1], [1, 0]], dtype=complex)
    return build_liouvillian(0.125 * (1.0 + delta) * sx, [_SIGMA_MINUS], [1.0])


_EP_DELTAS = (0.0, 1e-15, 1e-13, 1e-11, 1e-9, 1e-7, 1e-5, 1e-3, 1e-2, -1e-12, -1e-8, -1e-2)


@pytest.mark.parametrize("delta", _EP_DELTAS)
def test_numerical_upper_holds_through_an_exceptional_point(delta):
    """Near-defective pairs: the bound is ``inf`` or holds for every state found.

    Cross-family review 2026-12-04 (B8) asked for the bound against the exact
    mixing time next to a defective block. The slowest rate is ``-1/2`` (the
    ``x`` component) for every ``delta``, so the lower bound stays at
    ``ln(1/eps) / 0.5``; the pair at ``-3/4`` drives the weights. LAPACK
    splits the pair by about ``sqrt(eps_mach)`` even at ``delta = 0``, so D24
    sees two simple eigenvalues there and reports a finite, long time.
    """
    L = _near_exceptional_point(delta)
    res = _zhou.compute_zhou_predictor(L, epsilon=_EPS)
    assert res.converged and res.stationary_unique is True
    assert res.mixing_time_lower == pytest.approx(2.0 * np.log(1.0 / _EPS), rel=1e-6)
    t = res.mixing_time_upper_numerical
    assert t >= res.mixing_time_lower
    if np.isfinite(t):
        assert _worst_trace_norm(L, t, 2) <= _EPS * (1.0 + _TOL)
    # Measured 2026-12-05 on OpenBLAS: finite for every delta of this family,
    # 14.8 at |delta| = 1e-2 and 34.6 at the exceptional point. The weights
    # grow like 1/sqrt(|delta|) and enter through a logarithm.
    if abs(delta) >= 1e-3:
        assert np.isfinite(t) and t < 1.5 * res.mixing_time_lower


def _stiff_coupled_cluster(coupling, stiffness=1.0e12):
    """Two eigenvalues at ``-1`` coupled by ``coupling``, beside a rate ``-stiffness``.

    Not a GKSL generator: the smallest operator whose cluster is "semisimple
    at the arithmetic's resolution" while carrying a nilpotent part. The
    resolution is ``eta = 1e3 eps_mach ||L||_F = 0.222`` here.
    """
    m = np.diag([0.0, -1.0, -1.0, -stiffness]).astype(complex)
    m[1, 2] = coupling
    return m


@pytest.mark.parametrize("coupling", [0.0, 0.05, 0.2])
def test_numerical_upper_pays_for_a_clusters_internal_dynamics(coupling):
    """A coupling below the resolution grows like ``(1 + c t) e^{-t}`` (#203, B8).

    The cluster ``{-1, -1}`` passes the semisimplicity check for a coupling
    ``c <= eta``, and its projector is orthogonal (norm 1). ``sqrt(d) ||P_C||_2
    e^{-t}`` alone would reach ``eps`` at ``t0 = ln(sqrt(2)/eps)`` while the
    propagator of the block, ``e^{-t} [[1, c t], [0, 1]]`` in closed form, is
    still larger. The relaxed rate covers it.
    """

    def block_norm(t):  # sqrt(d) * || e^{tL} P_C ||_2, exact for this operator
        return np.sqrt(2.0) * np.exp(-t) * np.linalg.norm([[1.0, coupling * t], [0.0, 1.0]], 2)

    res = _zhou.compute_zhou_predictor(_stiff_coupled_cluster(coupling), epsilon=_EPS)
    assert res.converged and res.petermann_factor == pytest.approx(1.0, rel=_TOL)
    t = res.mixing_time_upper_numerical
    assert np.isfinite(t)
    assert block_norm(t) <= _EPS
    t0 = np.log(np.sqrt(2.0) / _EPS)
    assert t > t0
    if coupling >= 0.05:  # the unrelaxed time is too early by the factor 1 + c t0
        assert block_norm(t0) > _EPS * (1.0 + 0.3 * coupling * t0)
    # The allowance is eta (||P_C||_2 + 2) on the cluster's rate.
    eta = 1.0e3 * np.finfo(float).eps * np.linalg.norm(_stiff_coupled_cluster(coupling))
    assert t == pytest.approx(t0 / (1.0 - 3.0 * eta), rel=1e-6)


def test_numerical_upper_abstains_when_the_coupling_is_resolved():
    """A coupling above the resolution is a defective cluster: no claim."""
    res = _zhou.compute_zhou_predictor(_stiff_coupled_cluster(1.0), epsilon=_EPS)
    assert res.converged
    assert res.mixing_time_upper_numerical == np.inf
