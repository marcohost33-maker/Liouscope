"""D9 / D24 on repeated eigenvalues: cluster-resolved Petermann factors.

Finding 2026-12-03. On a repeated eigenvalue ``?geev`` returns arbitrary,
non-biorthogonal bases of the right and the left eigenspace, so the per-mode
``K_j = ||r||^2 ||l||^2 / |<l, r>|^2`` measured the angle between two unrelated
vectors of one subspace. On main @ f30eeaf three independent depolarizing qubits
-- an exactly normal generator, every true factor is 1 -- gave
``petermann_max = 1249``, and D24 inherited it. A cluster that is semisimple at
the arithmetic's resolution now reports the invariant ``||P_C||_2^2`` of its
spectral projector; simple eigenvalues and defective clusters (exceptional
points) are unchanged.

Every expected value below comes from an oracle that does not use the code under
test: normality (K = 1), the tensor-product structure of identical subsystems,
the U(1) symmetry sectors of the Jaynes-Cummings model, or the eigenvector
subspace projector.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.linalg as sla

from liouscope import _zhou, build_liouvillian
from liouscope._consts import ZERO_MODE_EPS_FACTOR
from liouscope.diagnostics.nonnormality import (
    cluster_resolved_petermann,
    compute_nonnormality_layer,
    petermann_factors,
)
from liouscope.examples import v5_jaynes_cummings
from liouscope.numerics.linalg import certified_eig
from liouscope.numerics.projectors import (
    ClusterProjector,
    cluster_projectors,
    round_off_clusters,
)
from liouscope.numerics.scale import rate_scale

_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
_Z = np.array([[1, 0], [0, -1]], dtype=complex)
_SM = np.array([[0, 1], [0, 0]], dtype=complex)
_I2 = np.eye(2, dtype=complex)


def _site(op: np.ndarray, k: int, n: int) -> np.ndarray:
    out = np.eye(1, dtype=complex)
    for j in range(n):
        out = np.kron(out, op if j == k else _I2)
    return out


def _depolarizing(n: int, gamma: float = 1.0) -> np.ndarray:
    """``n`` independent depolarizing qubits: a normal (Hermitian) generator."""
    jumps = [_site(p, k, n) for k in range(n) for p in (_X, _Y, _Z)]
    return build_liouvillian(
        np.zeros((2**n, 2**n), dtype=complex), jumps, [gamma / 4.0] * len(jumps)
    )


def _qubit() -> np.ndarray:
    """One driven, damped, dephased qubit: non-normal, simple spectrum."""
    return build_liouvillian(0.35 * _Z + 0.3 * _X, [_SM, _Z], [0.9, 0.2])


def _two_identical_qubits() -> np.ndarray:
    """Two uncoupled copies of :func:`_qubit` on the joint Hilbert space."""
    H = sum(0.35 * _site(_Z, k, 2) + 0.3 * _site(_X, k, 2) for k in range(2))
    jumps = [_site(_SM, k, 2) for k in range(2)] + [_site(_Z, k, 2) for k in range(2)]
    return build_liouvillian(H, jumps, [0.9, 0.9, 0.2, 0.2])


def _random_unitary(d: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d)))
    return q * (np.diag(r) / np.abs(np.diag(r)))


def _rotated(L: np.ndarray, V: np.ndarray) -> np.ndarray:
    """The same generator in the Hilbert-space basis ``rho -> V rho V^H``.

    ``build_liouvillian`` stacks columns, and ``vec(V rho V^H) =
    (conj(V) kron V) vec(rho)``; the similarity is unitary, so every Petermann
    factor and every spectral-projector norm is unchanged.
    """
    S = np.kron(V.conj(), V)
    return S @ L @ S.conj().T


def _per_mode(eigvals: np.ndarray, left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """The per-mode formula D9 applied to every mode before the fix."""
    return np.asarray(
        [
            np.linalg.norm(right[:, j]) ** 2
            * np.linalg.norm(left[:, j]) ** 2
            / abs(np.vdot(left[:, j], right[:, j])) ** 2
            for j in range(eigvals.size)
        ]
    )


# --- the defect and its repair on a normal generator --------------------------


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_depolarizing_qubits_report_unit_petermann_factors(n: int) -> None:
    """Normal generator => every Petermann factor and every projector norm is 1."""
    L = _depolarizing(n)
    commutator = L @ L.conj().T - L.conj().T @ L
    assert np.linalg.norm(commutator) <= 1e-12 * np.linalg.norm(L) ** 2  # premise

    eigvals, K = petermann_factors(L)
    assert eigvals.size == 4**n - 1
    np.testing.assert_allclose(K, 1.0, rtol=0.0, atol=1e-12)

    res = _zhou.compute_zhou_predictor(L, epsilon=1e-3)
    assert res.converged
    assert res.petermann_factor == pytest.approx(1.0, abs=1e-12)
    # K = 1 collapses the predicted window onto ln(1/eps)/gap.
    assert res.mixing_time_predictor == pytest.approx(res.mixing_time_lower, rel=1e-12)


def test_nonbiorthogonal_eigenspace_bases_no_longer_inflate_the_factor() -> None:
    """The mechanism, without LAPACK: a normal operator, skewed eigenspace bases.

    ``diag(-1, -1, -2)`` is normal, so its cluster at -1 has an orthogonal
    projector. Right basis ``(e1, e2)`` and left basis ``((e1+e2)/sqrt2,
    (e1-e2)/sqrt2)`` span the same eigenspace but are not biorthogonal, and the
    per-mode formula reads ``K = 2`` from them.
    """
    L = np.diag([-1.0, -1.0, -2.0]).astype(complex)
    eigvals = np.diag(L).copy()
    right = np.eye(3, dtype=complex)
    left = np.eye(3, dtype=complex)
    left[:2, :2] = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2.0)
    np.testing.assert_allclose(_per_mode(eigvals, left, right)[:2], [2.0, 2.0])

    K = cluster_resolved_petermann(L, eigvals, left, right, np.ones(3, dtype=bool))
    np.testing.assert_allclose(K, [1.0, 1.0, 1.0], rtol=0.0, atol=1e-15)


# --- invariance and independent oracles ---------------------------------------


def test_cluster_factor_is_hilbert_basis_invariant_and_matches_product_oracle() -> None:
    """Two identical non-normal qubits: K_C = ||sum_{i+j} P_i (x) P_j||_2^2.

    The joint spectrum is ``{a_i + a_j}``. Every ``i != j`` appears twice, which
    makes a semisimple cluster whose projector is ``P_i (x) P_j + P_j (x) P_i``
    in the product ordering. That ordering is a fixed permutation of
    ``vec(rho_AB)``, so the norm can be computed from the SIMPLE spectrum of one
    qubit. The oracle uses one qubit's eigendecomposition and never the
    two-qubit generator.
    """
    a, left, right = sla.eig(_qubit(), left=True, right=True)
    P = [
        np.outer(right[:, i], left[:, i].conj()) / np.vdot(left[:, i], right[:, i])
        for i in range(a.size)
    ]

    L = _two_identical_qubits()
    tol = 1e-9 * rate_scale(L)  # eigenvalue matching in the operator's units (#180)
    eigvals, K = petermann_factors(L)
    for lam, value in zip(eigvals, K, strict=True):
        pairs = [
            (i, j) for i in range(a.size) for j in range(a.size)
            if abs(a[i] + a[j] - lam) < tol
        ]
        oracle = np.linalg.norm(sum(np.kron(P[i], P[j]) for i, j in pairs), 2) ** 2
        assert value == pytest.approx(oracle, rel=1e-9)

    for seed in (1, 2, 3):
        _ev, K_rot = petermann_factors(_rotated(L, _random_unitary(4, seed)))
        np.testing.assert_allclose(np.sort(K_rot), np.sort(K), rtol=1e-9)


def _v5_sectors(L: np.ndarray, n_max: int) -> np.ndarray:
    """U(1) sector label ``N(ket) - N(bra)`` of every vectorised basis operator.

    ``N = a^dag a + |e><e|`` is conserved by ``g (a^dag s^- + a s^+)`` and the
    jump ``a`` lowers it on both sides of ``rho``, so the generator is block
    diagonal in this label (asserted below).
    """
    N = np.array([n + q for n in range(n_max + 1) for q in (0, 1)])
    d = N.size
    labels = np.array([N[i] - N[j] for j in range(d) for i in range(d)])  # column stacking
    assert np.all(L[np.not_equal.outer(labels, labels)] == 0.0)
    return labels


@pytest.mark.parametrize("g", [0.05, 0.24])
def test_v5_cluster_factor_equals_symmetry_resolved_petermann(g: float) -> None:
    """A degeneracy between U(1) sectors: K_C is the per-sector Petermann factor.

    Sectors ``k`` and ``-k`` carry the same real eigenvalues, so the full
    generator has a semisimple pair. Within each sector the eigenvalue is simple,
    so the per-sector ``K`` is well defined. The sectors are orthogonal, which
    makes the cluster projector block diagonal and ``K_C`` the larger sector
    value.
    """
    n_max = 2
    L = v5_jaynes_cummings(g=g, kappa=1.0, n_max=n_max).L
    labels = _v5_sectors(L, n_max)
    sector_modes: list[tuple[complex, float, int]] = []
    for k in np.unique(labels):
        block = np.flatnonzero(labels == k)
        w, left, right = sla.eig(L[np.ix_(block, block)], left=True, right=True)
        sector_modes += [
            (complex(w[j]), float(Kj), int(k))
            for j, Kj in enumerate(_per_mode(w, left, right))
        ]

    tol = 1e-9 * rate_scale(L)  # eigenvalue matching in the operator's units (#180)
    eigvals, K = petermann_factors(L)
    checked = 0
    for lam, value in zip(eigvals, K, strict=True):
        same = [(Kj, k) for (w, Kj, k) in sector_modes if abs(w - lam) < tol]
        sectors = [k for _Kj, k in same]
        if len(same) < 2 or len(set(sectors)) != len(sectors):
            continue  # not a cross-sector degeneracy: no independent oracle
        assert value == pytest.approx(max(Kj for Kj, _k in same), rel=1e-8)
        checked += 1
    assert checked >= 20  # 12 cross-sector pairs, each member checked


@pytest.mark.parametrize("g", [0.05, 0.24, 0.26])
def test_v5_cluster_factor_equals_eigenvector_subspace_projector(g: float) -> None:
    """Where a genuine eigenspace exists, ``||V (W^H V)^-1 W^H||_2^2`` agrees.

    Same cross-check as the issue-#168 zero-mode test, applied to every
    decaying cluster. The projector built from the computed eigenvector spans
    does not depend on the bases chosen within them.
    """
    L = v5_jaynes_cummings(g=g, kappa=1.0, n_max=2).L
    decomp, _cert = certified_eig(np.asarray(L, dtype=complex))
    ev, left, right = decomp.eigenvalues, decomp.left_vectors, decomp.right_vectors
    assert left is not None
    keep = np.abs(ev) > 1e-9 * rate_scale(L)
    groups = round_off_clusters(ev, np.flatnonzero(keep))
    assert len(groups) >= 10
    K = cluster_resolved_petermann(L, ev, left, right, keep)
    for idx in groups:
        V, W = right[:, idx], left[:, idx]
        oracle = np.linalg.norm(V @ np.linalg.solve(W.conj().T @ V, W.conj().T), 2) ** 2
        np.testing.assert_allclose(K[idx], oracle, rtol=1e-9)


def test_layer_petermann_max_is_basis_invariant_across_the_f1_threshold() -> None:
    """The F1 leg ``petermann_max > 5`` read the basis before the fix.

    Measured before the fix (main @ f30eeaf, Linux x86-64, scipy-openblas):
    5.27 in the plain basis and 5.57 / 11.85 / 4.70 in these three rotated
    bases -- the leg flipped with the coordinates. The pre-fix values depend on
    the LAPACK build, so only the repaired value is asserted: ``K_C = 5.2505``
    in every basis.
    """
    L = _two_identical_qubits()
    values = [compute_nonnormality_layer(L).petermann_max]
    for seed in (1, 2, 3):
        values.append(compute_nonnormality_layer(_rotated(L, _random_unitary(4, seed))).petermann_max)
    np.testing.assert_allclose(values, values[0], rtol=1e-9)
    assert values[0] == pytest.approx(5.250487533, rel=1e-8)


def test_rate_unit_rescaling_leaves_cluster_factors_unchanged() -> None:
    """``L -> c L`` (#108): projector norms and the semisimple decision are unit free."""
    L = _two_identical_qubits()
    _ev, K = petermann_factors(L)
    for c in (1e-6, 3.7, 1e6):
        _ev_c, K_c = petermann_factors(c * L)
        np.testing.assert_allclose(np.sort(K_c), np.sort(K), rtol=1e-9)


def test_d24_reads_the_same_factor_as_d9() -> None:
    """The predictor's recomputed K_max is D9's maximum, cluster values included."""
    for L in (_two_identical_qubits(), _depolarizing(3)):
        _ev, K = petermann_factors(L)
        res = _zhou.compute_zhou_predictor(L, epsilon=1e-3)
        assert res.converged
        assert res.petermann_factor == pytest.approx(float(np.max(K)), rel=1e-12)


# --- what must NOT change ------------------------------------------------------


def test_simple_spectrum_is_bit_identical_to_the_per_mode_formula() -> None:
    """No repeated eigenvalue -> no cluster -> exactly the pre-fix values."""
    rng = np.random.default_rng(7)
    d = 3
    H = rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d))
    jumps = [rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d)) for _ in range(2)]
    L = np.asarray(build_liouvillian(H + H.conj().T, jumps, [0.3, 0.7]), dtype=complex)

    decomp, cert = certified_eig(L)
    ev, left, right = decomp.eigenvalues, decomp.left_vectors, decomp.right_vectors
    assert left is not None
    keep = np.abs(ev) > cert.zero_set_tolerance(ev, name="eigenvalues")
    assert round_off_clusters(ev, np.flatnonzero(keep)) == []
    K = cluster_resolved_petermann(L, ev, left, right, keep)
    assert np.array_equal(K, _per_mode(ev, left, right))


def test_exceptional_point_divergence_is_kept() -> None:
    """V5: K grows towards the EP at g = kappa/4 and is enormous ON it.

    The EP pair is defective; ``?geev`` splits it by ~sqrt(eps), far outside
    the round-off band, so it is never grouped and keeps its per-mode values.
    The symmetry-induced semisimple pairs elsewhere in the same spectrum are
    resolved without disturbing that.
    """
    K_max = {
        g: float(np.max(petermann_factors(v5_jaynes_cummings(g=g, kappa=1.0, n_max=2).L)[1]))
        for g in (0.05, 0.24, 0.249, 0.25)
    }
    assert K_max[0.05] < K_max[0.24] < K_max[0.249] < K_max[0.25]
    assert K_max[0.25] > 1e8


def test_defective_cluster_keeps_its_per_mode_values() -> None:
    """An exact Jordan pair is grouped but certified DEFECTIVE, so it is not replaced.

    The generalised-eigenspace projector of this pair is orthogonal
    (``||P_C|| = 1``). Reporting it would turn an exceptional point into
    ``K = 1``. The departure from ``mu I`` is the Jordan coupling, about 15
    orders of magnitude above the round-off the block can carry.
    """
    L = np.array(
        [[0.0, 0.0, 0.0, 0.0], [0.0, -1.0, 1.0, 0.0], [0.0, 0.0, -1.0, 0.0], [0.0, 0.0, 0.0, -2.0]],
        dtype=complex,
    )
    ev, left, right = sla.eig(L, left=True, right=True)
    tol = 1e-12 * rate_scale(L)  # in the operator's units (#180)
    pair = np.flatnonzero(np.abs(ev + 1.0) < tol)
    assert [g.tolist() for g in round_off_clusters(ev)] == [pair.tolist()]

    (projector,) = cluster_projectors(L, reference_eigenvalues=ev, clusters=[pair])
    assert projector is not None
    assert projector.norm == pytest.approx(1.0, abs=1e-12)
    assert projector.departure > 1e10
    assert not projector.semisimple

    K = cluster_resolved_petermann(L, ev, left, right, np.abs(ev) > tol)
    assert np.all(K[pair] > 1e12)  # the per-mode divergence, as before


@pytest.mark.parametrize("delta", [1e-7, 1e-9])
def test_ill_separated_defective_cluster_is_not_certified(delta: float) -> None:
    """A Jordan pair beside a close eigenvalue stays DEFECTIVE (review of PR #199).

    ``B = [[-1, 1, 0], [0, -1, 1], [0, 0, -1 - delta]]``. The pair at ``-1`` is a
    Jordan block, and ``-1 - delta`` lies outside the round-off band, so only the
    pair is grouped. Its projector norm grows like ``delta**-2`` (``1e14`` and
    ``1e18``). The first version of the fix scaled the round-off allowance by
    that norm. The ratio then came out at 20 and 0.002, the pair was certified
    semisimple, and D9 reported ``||P_C||^2 = 1e28`` / ``1e36`` instead of the
    per-mode ``2.0e45`` / ``2.0e49``. Against the unamplified round-off
    ``eps ||L||_F`` the departure is the Jordan coupling itself, ``2.0e15``.
    """
    L = np.zeros((4, 4), dtype=complex)
    L[1:, 1:] = [[-1.0, 1.0, 0.0], [0.0, -1.0, 1.0], [0.0, 0.0, -1.0 - delta]]
    ev, left, right = sla.eig(L, left=True, right=True)
    tol = 1e-12 * rate_scale(L)  # in the operator's units (#180)
    pair = np.flatnonzero(np.abs(ev + 1.0) < tol)
    keep = np.abs(ev) > tol
    assert [g.tolist() for g in round_off_clusters(ev, np.flatnonzero(keep))] == [pair.tolist()]

    (projector,) = cluster_projectors(L, reference_eigenvalues=ev, clusters=[pair])
    assert projector is not None
    # The fixture is the hazard: a norm-scaled allowance admits this coupling.
    assert projector.departure <= ZERO_MODE_EPS_FACTOR * projector.norm
    assert projector.departure > 1e10
    assert not projector.semisimple

    # Every mode keeps exactly the value it has when no cluster is examined.
    K = cluster_resolved_petermann(L, ev, left, right, keep)
    untouched = cluster_resolved_petermann(L, ev, left, right, np.zeros(ev.size, dtype=bool))
    np.testing.assert_array_equal(K, untouched)


def test_perturbed_sylvester_solve_is_no_measurement() -> None:
    """``xTRSYL`` info = 1 yields no projector norm (review of PR #199).

    ``L = diag(0, -1, -1, -2, -2)`` with ``L[1, 3] = L[3, 4] = 1e18``. The pair
    at ``-1`` is exactly semisimple. Its Sylvester solution has entries ``1e18``
    and ``1e36``, so ``||P_C||_2^2 = 1e72``. The eigenvalue gap 1 lies below
    LAPACK's ``eps max|T_ij|``, so ``xTRSYL`` perturbs it, returns
    ``||R||_2 = 2.0e31`` and ``info = 1``. D9 reported that as ``4.1e62`` for
    both members. The per-mode values are kept now, and in this basis they are
    the exact sector values ``1 + 1e36 + 1e72`` and 1.
    """
    L = np.diag([0.0, -1.0, -1.0, -2.0, -2.0]).astype(complex)
    L[1, 3] = L[3, 4] = 1e18
    ev, left, right = sla.eig(L, left=True, right=True)
    pair = np.flatnonzero(ev == -1.0)  # triangular input: ``?geev`` returns the diagonal exactly
    assert pair.size == 2

    (projector,) = cluster_projectors(L, reference_eigenvalues=ev, clusters=[pair])
    assert projector is not None
    assert projector.norm == np.inf
    assert not projector.semisimple

    K = cluster_resolved_petermann(L, ev, left, right, ev != 0.0)
    untouched = cluster_resolved_petermann(L, ev, left, right, np.zeros(ev.size, dtype=bool))
    np.testing.assert_array_equal(K, untouched)
    assert np.max(K[pair]) == pytest.approx(1e72, rel=1e-9)


def test_projector_norm_whose_square_overflows_keeps_per_mode_values() -> None:
    """``||P_C||_2 = 1e162`` is finite, its square is not (review of PR #199).

    A semisimple pair at ``-1`` (departure 0) is coupled to an 18 x 18 Jordan
    block at ``-1 - 1e-9``, so the Sylvester solution reaches ``1e-9 ** -18``.
    Squaring that norm raised ``OverflowError`` inside D9 and D24, where the
    per-mode formula had returned values. The pair keeps them now.
    """
    n = 21
    L = np.zeros((n, n), dtype=complex)
    L[1, 1] = L[2, 2] = -1.0
    for k in range(3, n):
        L[k, k] = -1.0 - 1e-9
        if k + 1 < n:
            L[k, k + 1] = 1.0
    L[1, 3] = 1.0
    ev, left, right = sla.eig(L, left=True, right=True)
    tol = 1e-12 * rate_scale(L)  # in the operator's units (#180)
    pair = np.flatnonzero(np.abs(ev + 1.0) < tol)
    assert pair.size == 2

    (projector,) = cluster_projectors(L, reference_eigenvalues=ev, clusters=[pair])
    assert projector is not None and projector.semisimple
    assert 1e155 < projector.norm < np.inf

    K = cluster_resolved_petermann(L, ev, left, right, np.abs(ev) > tol)
    untouched = cluster_resolved_petermann(L, ev, left, right, np.zeros(ev.size, dtype=bool))
    np.testing.assert_array_equal(K, untouched)
    petermann_factors(L)  # D9 end to end: no OverflowError
    _zhou.compute_zhou_predictor(L, epsilon=1e-3)  # D24 end to end: no OverflowError


# --- the two primitives ---------------------------------------------------------


def test_round_off_clusters_groups_only_what_the_band_cannot_separate() -> None:
    eps = float(np.finfo(float).eps)
    band = 1e3 * eps * 3.0  # ZERO_MODE_EPS_FACTOR * eps * max|values|
    values = np.array(
        [-1.0, -1.0 + 0.4 * band, -1.0 + 0.8 * band,  # a transitive chain
         -2.0, -2.0 + 1e-3j * band,                    # an off-axis tie
         -3.0, -3.0 + 2.0 * band,                      # resolved
         -0.5],
        dtype=complex,
    )
    assert [g.tolist() for g in round_off_clusters(values)] == [[0, 1, 2], [3, 4]]
    # Candidates restrict membership without changing the band.
    assert [g.tolist() for g in round_off_clusters(values, np.array([0, 2, 5, 6]))] == [[0, 2]]
    assert round_off_clusters(values, np.array([5])) == []
    assert round_off_clusters(np.array([1.0, np.nan, 1.0])) == []


def test_cluster_projectors_refuse_a_cluster_the_schur_form_does_not_reproduce() -> None:
    T = np.diag([0.0, -1.0, -1.0, -2.0]).astype(complex)
    good = np.diag(T).copy()
    moved = np.array([0.0, -1.0, -1.0 + 1e-6, -2.0], dtype=complex)  # not this operator
    pair = np.array([1, 2])

    (ok,) = cluster_projectors(T, reference_eigenvalues=good, clusters=[pair])
    assert isinstance(ok, ClusterProjector)
    assert ok.norm == 1.0 and ok.departure == 0.0 and ok.semisimple
    assert cluster_projectors(T, reference_eigenvalues=moved, clusters=[pair]) == [None]
    assert cluster_projectors(T, reference_eigenvalues=good[:3], clusters=[pair]) == [None]
    assert cluster_projectors(T, reference_eigenvalues=good, clusters=[np.array([7, 8])]) == [None]
    assert cluster_projectors(T, reference_eigenvalues=good, clusters=[]) == []
