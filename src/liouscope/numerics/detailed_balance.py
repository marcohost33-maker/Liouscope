r"""KMS symmetry of a generator and the relaxation curves that test it.

``claim_status: pending`` (KANON anchor ``RESEARCH-LIOUSCOPE``). Opt-in; not
used by :func:`liouscope.diagnose`.

Take a full-rank steady state ``sigma``, ``delta_t = rho_t - sigma`` and the KMS
inner product ``<X, Y> = Tr[X^dag sigma^{-1/2} Y sigma^{-1/2}]``. Two curves of one
trajectory are used here:

.. math::

    C(t) = \langle \delta_0, \delta_t \rangle
    \quad\text{(overlap)}, \qquad
    \chi^2(t) = \langle \delta_t, \delta_t \rangle
    \quad\text{(chi-squared)}.

What they must look like depends on the generator:

* **KMS symmetric** (self-adjoint for this inner product): ``C`` is
  ``sum_j c_j exp(-lambda_j t)`` and ``chi^2`` is ``sum_j c_j exp(-2 lambda_j t)``
  with ``c_j >= 0`` and the generator's own rates ``lambda_j``. Both are
  non-negative mixtures.
* **KMS normal** (it commutes with its adjoint for this inner product): only
  ``chi^2`` must be a non-negative mixture. This includes every thermal generator
  *with its own Hamiltonian*, ``-i[H, .] + D`` with ``D`` KMS symmetric and
  commuting with ``[H, .]``, as in the Davies weak-coupling limit. There the
  overlap oscillates with the Bohr frequencies although the system is in perfect
  contact with one bath.
* **Otherwise** neither curve is restricted.

A verified ``EXCLUDED`` from
:func:`liouscope.fitting.mixture_certificate.assess_nonnegative_mixture` therefore
proves "not KMS symmetric" on the overlap and "not KMS normal" on chi-squared. Only
the second one also rules out a thermal generator whose Hamiltonian acts. The
converse does not hold: a mixture-shaped curve is compatible with anything.

"Detailed balance" is not used as a synonym for either property. In the sense of
Alicki and of Frigerio, Gorini, Kossakowski and Verri it allows a Hamiltonian that
commutes with ``sigma``, so it does not imply KMS symmetry; and for a degenerate
``sigma`` that Hamiltonian need not commute with the dissipator, so it does not
imply KMS normality either (resonantly driven dephasing, ``sigma = I/2``).

Relative entropy (D6) and trace distance are not restricted even for a KMS
symmetric generator. Both are non-linear in the state, and examples exist for which
either curve is *not* a non-negative mixture.
"""

from __future__ import annotations

import math

import numpy as np

from .._consts import EPS_HERMITICITY

__all__ = [
    "kms_chi_squared",
    "kms_detailed_balance_defect",
    "kms_normality_defect",
    "kms_overlap",
]


def _require_hermitian(name: str, matrices: np.ndarray) -> None:
    """Refuse finite-but-wrong input instead of symmetrising it away.

    The formulas use the Hermitian part. A deviation at rounding level is harmless,
    a larger one means that the array is not a state (a trajectory reshaped along
    the wrong axes, for instance), and its Hermitian part would describe
    something nobody computed.
    """
    if not np.isfinite(matrices).all():
        raise ValueError(f"{name} must be finite")
    skew = np.abs(matrices - np.conj(np.swapaxes(matrices, -1, -2))).max(axis=(-2, -1))
    size = np.abs(matrices).max(axis=(-2, -1))
    if not np.all(skew <= EPS_HERMITICITY * size):
        raise ValueError(f"{name} must be Hermitian")


def _full_rank_spectrum(sigma: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Eigendecomposition of ``sigma``; raises unless it is resolvably full rank."""
    if sigma.ndim != 2 or sigma.shape[0] != sigma.shape[1]:
        raise ValueError(f"sigma must be a square matrix, got shape {sigma.shape}")
    _require_hermitian("sigma", sigma)
    evals, evecs = np.linalg.eigh(0.5 * (sigma + sigma.conj().T))
    # Below the backward error of the eigensolver an eigenvalue cannot be told
    # from zero, and sigma^{-1/2} would be an artefact.
    floor = 8.0 * sigma.shape[0] * np.finfo(float).eps * float(np.abs(evals).max())
    if not evals[0] > floor:
        raise ValueError(
            "KMS weighting needs a full-rank steady state; smallest eigenvalue "
            f"{evals[0]:.3e} is not resolved above {floor:.3e}"
        )
    return evals, evecs


def _weighted_deviation(states: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """``sigma^{-1/4} (rho - sigma) sigma^{-1/4}`` in the eigenbasis of ``sigma``.

    In these coordinates the KMS form is the plain Hilbert-Schmidt product, so
    the chi-squared divergence is a sum of squares and cannot turn negative by
    rounding.
    """
    ref = np.asarray(sigma)
    rho = np.asarray(states)
    evals, evecs = _full_rank_spectrum(ref)
    if rho.ndim not in (2, 3) or rho.shape[-2:] != ref.shape:
        raise ValueError(f"states of shape {rho.shape} do not match sigma {ref.shape}")
    _require_hermitian("states", rho)
    delta = rho - ref
    delta = 0.5 * (delta + np.conj(np.swapaxes(delta, -1, -2)))
    quarter = evals**-0.25
    out: np.ndarray = quarter[:, None] * (evecs.conj().T @ delta @ evecs) * quarter[None, :]
    return out


def kms_chi_squared(states: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """KMS chi-squared divergence of one state or a trajectory from ``sigma``.

    Parameters
    ----------
    states
        Array of shape ``(d, d)`` or ``(n_times, d, d)``.
    sigma
        Full-rank reference state, normally the steady state.

    Returns
    -------
    np.ndarray
        ``Tr[(rho-sigma) sigma^{-1/2} (rho-sigma) sigma^{-1/2}]`` per state, as a
        0-d or 1-D real array. Rounding is amplified by up to
        ``1 / lambda_min(sigma)``; account for that in the error bound passed to
        a certificate.

    Raises
    ------
    ValueError
        If ``sigma`` is not numerically full rank, an input is not finite or not
        Hermitian, or the shapes disagree.
    """
    weighted = _weighted_deviation(states, sigma)
    out: np.ndarray = np.sum(np.abs(weighted) ** 2, axis=(-2, -1))
    return out


def kms_overlap(states: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """KMS overlap of a trajectory's deviation with its own initial deviation.

    ``C(t) = Tr[(rho_0-sigma) sigma^{-1/2} (rho_t-sigma) sigma^{-1/2}]`` for a
    trajectory ``states`` of shape ``(n_times, d, d)`` whose first entry is the
    initial state. For a KMS symmetric generator ``C(t) = sum_j c_j exp(-lambda_j t)``
    with ``c_j >= 0`` and ``C(2 t) = chi^2(t)``. A Hamiltonian makes it oscillate, also
    in thermal equilibrium; use :func:`kms_chi_squared` when one may be present.

    It sees more than :func:`kms_chi_squared`: a generator that is normal for the
    KMS form (a biased cycle with uniform steady state, say) rotates the deviation
    while shrinking it. The norm hides the rotation, the overlap does not.
    """
    rho = np.asarray(states)
    if rho.ndim != 3 or rho.shape[0] == 0:
        raise ValueError(f"states must have shape (n_times, d, d), got {rho.shape}")
    weighted = _weighted_deviation(rho, sigma)
    out: np.ndarray = np.real(np.sum(np.conj(weighted[0]) * weighted, axis=(-2, -1)))
    return out


def _kms_coordinates(L_super: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """``W^{-1} L W`` with ``W = conj(sigma)^{1/4} (x) sigma^{1/4}``.

    In these coordinates the KMS inner product is the Euclidean one: the generator
    is KMS symmetric iff the result is Hermitian and KMS normal iff it is normal.
    """
    op = np.asarray(L_super)
    ref = np.asarray(sigma)
    evals, evecs = _full_rank_spectrum(ref)
    d = ref.shape[0]
    if op.shape != (d * d, d * d):
        raise ValueError(f"L_super has shape {op.shape}, expected {(d * d, d * d)}")
    if not np.isfinite(op).all():
        raise ValueError("L_super must be finite")
    # Neither defect depends on the time unit, so a unit scale costs nothing and
    # keeps the squares below from overflowing or vanishing.
    scale = float(np.abs(op).max())
    if scale > 0.0:
        op = op / scale
    root = (evecs * evals**0.25) @ evecs.conj().T
    inverse = (evecs * evals**-0.25) @ evecs.conj().T
    out: np.ndarray = np.kron(inverse.conj(), inverse) @ op @ np.kron(root.conj(), root)
    return out


def kms_detailed_balance_defect(L_super: np.ndarray, sigma: np.ndarray) -> float:
    r"""Relative deviation of a column-stacked generator from KMS symmetry.

    With ``W = conj(sigma)^{1/4} (x) sigma^{1/4}`` the generator is KMS symmetric
    if and only if ``S = W^{-1} L W`` is Hermitian. Returned is
    ``||S - S^dag||_F / (2 ||S||_F)``: 0 for KMS symmetry, 1 for a purely
    anti-symmetric ``S``; independent of the time unit. A value at rounding level
    has to be read against ``eps * cond(W)``.

    A Hamiltonian contributes to this number even in thermal equilibrium. Whether it
    is only that is answered by :func:`kms_normality_defect`.
    """
    sym = _kms_coordinates(L_super, sigma)
    norm = float(np.linalg.norm(sym))
    if norm == 0.0:
        return 0.0
    return float(np.linalg.norm(sym - sym.conj().T)) / (2.0 * norm)


def kms_normality_defect(L_super: np.ndarray, sigma: np.ndarray) -> float:
    r"""Relative deviation of a column-stacked generator from KMS normality.

    Returned is ``||[S, S^dag]||_F / (sqrt(2) ||S||_F^2)`` with ``S`` as in
    :func:`kms_detailed_balance_defect`: between 0 and 1, independent of the time
    unit, 0 if and only if the KMS-symmetric and the anti-symmetric part of the
    generator commute. Then :func:`kms_chi_squared` is a non-negative mixture for
    every initial state, and the KMS-symmetrised gap D2b equals the gap D1 whenever
    the steady state is unique.

    Zero does *not* mean that nothing relaxes more slowly than the gap says. That
    holds in the KMS norm; the trace distance can lag behind it by up to
    ``ln(1 / lambda_min(sigma)) / (2 D1)``, which grows with the system for a steady
    state that is localised at an edge.
    """
    sym = _kms_coordinates(L_super, sigma)
    norm = float(np.linalg.norm(sym))
    if norm == 0.0:
        return 0.0
    commutator = sym @ sym.conj().T - sym.conj().T @ sym
    return float(np.linalg.norm(commutator)) / (math.sqrt(2.0) * norm * norm)
