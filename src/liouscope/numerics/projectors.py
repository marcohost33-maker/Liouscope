"""Spectral projectors of eigenvalue clusters the arithmetic does not separate.

Consumed by D9 (Petermann factors) and the D24 predictor (finding 2026-12-03).

Why per-mode Petermann factors need this
----------------------------------------
D9 reports the Petermann factor ``K_j = ||r_j||^2 ||l_j||^2 / |<l_j, r_j>|^2``
of every eigenmode, and D24 reads their maximum. For a SIMPLE eigenvalue
``K_j`` is the squared 2-norm of the rank-one spectral projector
``P_j = r_j l_j^H / (l_j^H r_j)``, a property of the operator. For a REPEATED
eigenvalue it is not: ``?geev`` returns an arbitrary basis of the right
eigenspace and, independently, an arbitrary basis of the left one. The two
bases are not biorthogonal, and ``K_j`` then measures the angle between two
unrelated vectors of one subspace. Measured on main @ f30eeaf for ``n``
independent depolarizing qubits -- an exactly normal generator, so every
Petermann factor is 1 -- ``petermann_max`` was 2.48, 1249 and 204.5 for
``n = 2, 3, 4``. Two identical driven, damped qubits (true value 5.25) reported
anything from 4.70 to 16.4, depending only on the Hilbert-space basis the same
generator was written in, which moved the F1 rung's ``petermann_max > 5`` leg
across its threshold. The pre-fix values depend on the LAPACK build.

What is invariant
-----------------
The spectral projector ``P_C`` of the whole cluster. ``||P_C||_2`` equals
``sqrt(K_j)`` for a simple eigenvalue and is exactly 1 for every cluster of a
normal operator, degenerate or not. For a degeneracy produced by a unitary
symmetry the cluster projector is block diagonal over the (orthogonal) symmetry
sectors, so ``||P_C||_2^2`` is the largest per-sector Petermann factor -- the
value a symmetry-resolved calculation reports. The norm is computed as for the
zero mode in issue #168: reorder a complex Schur form so that the cluster leads
(LAPACK ``xTRSEN``), solve ``T11 R - R T22 = T12`` and take
``||P_C||_2 = sqrt(1 + ||R||_2^2)``. Both diagonal blocks are already
triangular, so the Sylvester equation goes straight to LAPACK ``xTRSYL``.

Semisimple versus defective
---------------------------
A projector norm is the right replacement only where the per-mode factor is
undefined because the eigenvalue is SEMISIMPLE: repeated, with a full set of
eigenvectors. At a DEFECTIVE eigenvalue -- an exceptional point -- the left and
right eigenvectors are orthogonal, and the per-mode Petermann factor diverges.
That divergence is physics D9 exists to report (V5, Jaynes-Cummings), and the
finite norm of the generalised-eigenspace projector would hide it. The cluster
block decides between the two. A semisimple cluster IS ``mu I``, so
``||T11 - mu I||_F``, with ``mu`` the mean of its diagonal, is the Frobenius
distance from the computed operator to one whose cluster is exactly semisimple.
A nilpotent part keeps that distance at the size of the coupling. See
:attr:`ClusterProjector.departure` for the scale it is measured in.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.linalg as sla
from scipy.optimize import linear_sum_assignment

from .._consts import ZERO_MODE_EPS_FACTOR
from .conditioning import _agreement_band, _ldexp_complex, _quiet_arithmetic, _unit_scaled

__all__ = ["ClusterProjector", "cluster_projectors", "round_off_clusters"]


@dataclass(frozen=True, slots=True)
class ClusterProjector:
    """Spectral-projector evidence for one eigenvalue cluster.

    ``norm`` is ``||P_C||_2 >= 1``. It is ``inf`` when the cluster is not
    separated from the rest of the spectrum at the arithmetic's resolution. In
    that case the Sylvester solution is not representable, or ``xTRSYL`` had to
    perturb an eigenvalue pair closer than ``eps max|T_ij|`` to solve at all
    (``info = 1``). A perturbed solution belongs to another problem and can
    understate the norm by orders of magnitude: ``2e31`` for a true ``1e36``
    (review of PR #199).

    ``departure`` is ``||T11 - mu I||_F / (eps ||L||_F)``. It measures how far
    the computed cluster block is from a scalar multiple of the identity, in
    units of the backward error of the Schur form. That form is the exact Schur
    form of ``L + E`` with ``||E||_F = O(eps ||L||_F)``. Replacing ``T11`` by
    ``mu I`` gives an operator whose cluster is exactly semisimple. A small
    departure therefore puts ``L`` within round-off of such an operator, and
    double precision cannot tell the two apart. Both norms are invariant under
    a unitary change of basis, and the ratio is invariant under a change of
    rate unit.

    The scale is deliberately NOT multiplied by ``||P_C||_2``. Rounding does
    move the block of an exactly semisimple cluster by up to about
    ``||R||_2 ||E||``, because the perturbation rotates the invariant subspace
    and couples ``T12`` in. An allowance of ``eps ||L||_F ||P_C||_2`` would admit
    a nilpotent coupling of the same size, though. Next to a close eigenvalue,
    ``||P_C||_2`` exceeds ``1e13`` and the allowance reaches the size of the
    operator: a Jordan pair beside an eigenvalue ``1e-7`` away was certified
    semisimple that way (review of PR #199). Such a test is inconclusive, and an
    inconclusive test is no evidence of semisimplicity. An ill-separated
    semisimple cluster whose block rounding moves past the factor therefore
    keeps its per-mode values, like a cluster that ``?geev`` splits past the band.

    Measured: at most 53 on the semisimple clusters of the test fixtures. That
    covers depolarizing qubits up to dimension 1024 (4.8), identical driven
    qubits in rotated and rescaled bases (2.6), and Jaynes-Cummings with
    ``n_max = 2, 3`` up to ``g = 0.249`` (53). The exact Jordan pair of
    ``tests/test_zhou.py`` measures ``1.7e15``, and the Jordan pair beside a
    close eigenvalue ``2.0e15``. The first semisimple cluster these fixtures
    decline is Jaynes-Cummings at ``g = 0.2499``, ``1e-4`` from its exceptional
    point: ``||P_C||_2 = 5644`` and a departure of ``1.2e3``.
    """

    norm: float
    departure: float

    @property
    def semisimple(self) -> bool:
        """The cluster is semisimple at the arithmetic's resolution.

        ``departure`` must sit inside the #108 factor ``ZERO_MODE_EPS_FACTOR``,
        the library's "indistinguishable at double precision" margin. That is
        the factor of the band that formed the cluster, and like the band it is
        not amplified by a condition number. A non-finite norm or departure
        never qualifies. Every other outcome, defective or only inconclusive,
        is fail-closed: the caller keeps its per-mode values.
        """
        return bool(
            np.isfinite(self.norm)
            and np.isfinite(self.departure)
            and self.departure <= ZERO_MODE_EPS_FACTOR
        )


def round_off_clusters(
    values: np.ndarray, candidates: np.ndarray | None = None
) -> list[np.ndarray]:
    """Groups of two or more ``values`` that the arithmetic does not separate.

    Connected components, among ``candidates`` (default: every index), of the
    relation ``|values[i] - values[j]| <= band``. ``band`` is the #108 round-off
    band ``ZERO_MODE_EPS_FACTOR * eps * max|values|`` of the WHOLE spectrum --
    the band the zero-mode audit uses to group modes it cannot tell apart. It is
    covariant under a change of rate unit, so the grouping is unit invariant.
    The closure is transitive. Each group is a sorted index array, and the groups
    are ordered by their smallest index. Singletons are omitted, so an empty
    list means every candidate is resolved. A non-finite spectrum makes no
    grouping claim and returns an empty list.
    """
    vals = np.asarray(values, dtype=complex).ravel()
    idx = (
        np.arange(vals.size, dtype=np.intp)
        if candidates is None
        else np.asarray(candidates, dtype=np.intp).ravel()
    )
    if idx.size < 2 or not np.all(np.isfinite(vals)):
        return []
    band = _agreement_band(vals, vals)
    order = idx[np.argsort(vals[idx].real, kind="stable")]
    real = vals[order].real
    parent = np.arange(order.size)

    def _root(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = int(parent[a])
        return a

    # Sweep in order of the real part: only values within ``band`` of each
    # other in their real parts can be within ``band`` of each other at all.
    for a in range(order.size - 1):
        hi = int(np.searchsorted(real, real[a] + band, side="right"))
        if hi <= a + 1:
            continue
        gaps = np.abs(vals[order[a + 1 : hi]] - vals[order[a]])
        for offset in np.flatnonzero(gaps <= band):
            ra, rb = _root(a), _root(a + 1 + int(offset))
            if ra != rb:
                parent[ra] = rb
    members: dict[int, list[int]] = {}
    for pos in range(order.size):
        members.setdefault(_root(pos), []).append(int(order[pos]))
    groups = [np.asarray(sorted(g), dtype=np.intp) for g in members.values() if len(g) > 1]
    groups.sort(key=lambda g: int(g[0]))
    return groups


def cluster_projectors(
    L: np.ndarray,
    *,
    reference_eigenvalues: np.ndarray,
    clusters: Sequence[np.ndarray],
) -> list[ClusterProjector | None]:
    """Spectral-projector evidence for each cluster of ``reference_eigenvalues``.

    ``reference_eigenvalues`` is the spectrum the caller reports, and each entry
    of ``clusters`` indexes into it. One complex Schur form of the power-of-two
    rescaled ``L`` serves every cluster. A cluster is located in it as the Schur
    eigenvalues within the round-off band (#108) of its members. That set must
    have exactly the cluster's size and pair one-to-one with the members inside
    the band, otherwise the entry is ``None``: no projector is claimed for a
    cluster the Schur form does not reproduce. Only the cluster has to agree,
    not the whole spectrum. A defective mode elsewhere,
    which ``?gees`` and ``?geev`` split differently, does not stop an
    unrelated, well-conditioned cluster from being measured (measured on V5 at
    its exceptional point, where a whole-spectrum pairing refused every cluster).

    Total on the operator: a failed or non-finite Schur solve yields ``None``
    for every cluster, never an exception. Floating-point warnings inside the
    measurement become non-finite values that the fail-closed checks read.
    """
    groups = [np.asarray(c, dtype=np.intp).ravel() for c in clusters]
    if not groups:
        return []
    with _quiet_arithmetic():
        return _measure_clusters(L, reference_eigenvalues, groups)


def _measure_clusters(
    L: np.ndarray, reference_eigenvalues: np.ndarray, groups: list[np.ndarray]
) -> list[ClusterProjector | None]:
    """The measurement itself, always called inside :func:`_quiet_arithmetic`."""
    unavailable: list[ClusterProjector | None] = [None] * len(groups)
    arr = np.asarray(L, dtype=complex)
    reference = np.asarray(reference_eigenvalues, dtype=complex).ravel()
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or reference.size != arr.shape[0]:
        return unavailable
    if not (np.all(np.isfinite(arr)) and np.all(np.isfinite(reference))):
        return unavailable
    try:
        L_unit, exponent = _unit_scaled(arr)
        T, Q = sla.schur(L_unit, output="complex", check_finite=False)
    except (ValueError, np.linalg.LinAlgError, sla.LinAlgError):
        return unavailable
    schur_values = _ldexp_complex(np.diag(T), exponent)
    if not np.all(np.isfinite(schur_values)):
        return unavailable
    band = _agreement_band(schur_values, reference)
    # ``L_unit`` has its largest component in [0.5, 1), so this cannot overflow;
    # the departure is a ratio of quantities in the same (rescaled) units.
    frobenius = float(np.linalg.norm(L_unit))
    trsen, trsyl = sla.get_lapack_funcs(("trsen", "trsyl"), (T,))
    out: list[ClusterProjector | None] = []
    for idx in groups:
        if idx.size == 0 or np.any(idx < 0) or np.any(idx >= reference.size):
            out.append(None)
            continue
        inside = np.abs(schur_values[:, None] - reference[idx][None, :]) <= band
        selected = np.any(inside, axis=1)
        m = int(np.count_nonzero(selected))
        if m != int(idx.size) or not _pairs_inside_band(inside[selected]):
            out.append(None)
            continue
        out.append(_one_cluster(T, Q, selected, m, frobenius, trsen, trsyl))
    return out


def _pairs_inside_band(inside: np.ndarray) -> bool:
    """A perfect matching of the square 0/1 matrix ``inside`` exists.

    A matching count alone is not enough. A Schur form with two eigenvalues at
    ``-1`` also has two values within the band of the reference pair
    ``{-1, -1 + 1e-6}``, but the second reference member has no partner. Every
    member needs a Schur eigenvalue of its own, as in round 8 of
    :func:`liouscope.numerics.conditioning._match_spectra`.
    """
    rows, cols = linear_sum_assignment((~inside).astype(float))
    return bool(np.all(inside[rows, cols]))


def _one_cluster(
    T: np.ndarray,
    Q: np.ndarray,
    selected: np.ndarray,
    m: int,
    frobenius: float,
    trsen: Callable[..., Any],
    trsyl: Callable[..., Any],
) -> ClusterProjector | None:
    """Projector norm and departure of the ``selected`` Schur eigenvalues."""
    n = int(T.shape[0])
    if m == n:
        # No complement: the projector is the identity.
        T11 = T
        norm = 1.0
    else:
        try:
            T_ord, _q, _w, m_out, _s, _sep, info = trsen(
                np.asarray(selected, dtype=np.int32),
                T,
                Q,
                job="N",
                wantq=0,
                lwork=1,
                overwrite_t=0,
                overwrite_q=0,
            )
        except (ValueError, TypeError, np.linalg.LinAlgError, sla.LinAlgError):
            return None
        if int(info) != 0 or int(m_out) != m:
            return None
        T11 = np.asarray(T_ord[:m, :m], dtype=complex)
        T12 = np.asarray(T_ord[:m, m:], dtype=complex)
        T22 = np.asarray(T_ord[m:, m:], dtype=complex)
        try:
            # ``T11 X - X T22 = scale * T12``.
            X, scale, info_syl = trsyl(T11, T22, T12, trana="N", tranb="N", isgn=-1)
        except (ValueError, TypeError, np.linalg.LinAlgError, sla.LinAlgError):
            return None
        if int(info_syl) != 0:
            # ``info = 1``: LAPACK perturbed an eigenvalue pair of the two blocks
            # to solve at all. The solution belongs to another problem and can
            # understate ``||R||_2`` badly, so it is no measurement of this one.
            return ClusterProjector(norm=float("inf"), departure=float("nan"))
        scale = float(scale)
        R = np.asarray(X, dtype=complex) / scale if scale > 0.0 else np.full_like(X, np.inf)
        if R.size == 0:
            r_norm = 0.0
        elif not np.all(np.isfinite(R)):
            r_norm = float("inf")
        else:
            try:
                r_norm = float(sla.svdvals(R, check_finite=False)[0])
            except (ValueError, np.linalg.LinAlgError, sla.LinAlgError):
                return None
        norm = float(np.hypot(1.0, r_norm))
    if not np.isfinite(norm):
        return ClusterProjector(norm=float("inf"), departure=float("nan"))
    mu = complex(np.trace(T11)) / m
    distance = float(np.linalg.norm(T11 - mu * np.eye(m, dtype=complex)))
    # Not amplified by ``norm``: see ``ClusterProjector`` (review of PR #199).
    scale_of_round_off = float(np.finfo(float).eps) * frobenius
    if scale_of_round_off > 0.0:
        departure = distance / scale_of_round_off
    else:  # pragma: no cover - only the zero operator, which has no clusters to report
        departure = 0.0 if distance == 0.0 else float("inf")
    return ClusterProjector(norm=norm, departure=float(departure))
