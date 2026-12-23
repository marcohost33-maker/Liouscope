r"""KMS detailed balance: operator defect and the matching relaxation observable.

``claim_status: pending`` (KANON anchor ``RESEARCH-LIOUSCOPE``). Opt-in; not
used by :func:`liouscope.diagnose`.

A generator with full-rank steady state ``sigma`` satisfies KMS detailed balance
when its Heisenberg form is self-adjoint for
``<A, B> = Tr(sigma^{1/2} A^dag sigma^{1/2} B)``. GNS detailed balance is
stronger and implies it. In that case, with ``delta_t = rho_t - sigma``, both

.. math::

    C(t) = \mathrm{Tr}\!\left[\delta_0\,\sigma^{-1/2}\delta_t\,\sigma^{-1/2}\right]
         = \sum_j c_j\, e^{-\lambda_j t},
    \qquad
    \chi^2(t) = \mathrm{Tr}\!\left[\delta_t\,\sigma^{-1/2}\delta_t\,\sigma^{-1/2}\right]
              = \sum_j c_j\, e^{-2\lambda_j t}

with ``c_j >= 0`` and ``lambda_j >= 0`` are non-negative mixtures of real
exponentials at the generator's own decay rates (once and twice): no harmonics,
no sign changes, no oscillation. A verified ``EXCLUDED`` from
:func:`liouscope.fitting.mixture_certificate.assess_nonnegative_mixture` on
either curve therefore proves that the dynamics violates KMS (hence also GNS)
detailed balance with respect to ``sigma``. The converse does not hold: a
mixture-shaped curve is compatible with broken detailed balance.

Relative entropy (D6) and trace distance do not have this property. Both are
non-linear in the state, and reversible generators exist for which either curve
is *not* a non-negative mixture.
"""

from __future__ import annotations

import numpy as np

from .._consts import EPS_HERMITICITY

__all__ = ["kms_chi_squared", "kms_detailed_balance_defect", "kms_overlap"]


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
    initial state. Under KMS detailed balance ``C(t) = sum_j c_j exp(-lambda_j t)``
    with ``c_j >= 0`` and ``C(2 t) = chi^2(t)``.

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


def kms_detailed_balance_defect(L_super: np.ndarray, sigma: np.ndarray) -> float:
    r"""Relative KMS detailed-balance defect of a column-stacked generator.

    With ``W = conj(sigma)^{1/4} (x) sigma^{1/4}`` the generator is KMS symmetric
    if and only if ``S = W^{-1} L W`` is Hermitian. Returned is
    ``||S - S^dag||_F / (2 ||S||_F)``: 0 for detailed balance, 1 for a purely
    anti-symmetric ``S``; independent of the time unit. A value at rounding level
    has to be read against ``eps * cond(W)``.
    """
    op = np.asarray(L_super)
    ref = np.asarray(sigma)
    evals, evecs = _full_rank_spectrum(ref)
    d = ref.shape[0]
    if op.shape != (d * d, d * d):
        raise ValueError(f"L_super has shape {op.shape}, expected {(d * d, d * d)}")
    root = (evecs * evals**0.25) @ evecs.conj().T
    inverse = (evecs * evals**-0.25) @ evecs.conj().T
    sym = np.kron(inverse.conj(), inverse) @ op @ np.kron(root.conj(), root)
    norm = float(np.linalg.norm(sym))
    if norm == 0.0:
        return 0.0
    return float(np.linalg.norm(sym - sym.conj().T)) / (2.0 * norm)
