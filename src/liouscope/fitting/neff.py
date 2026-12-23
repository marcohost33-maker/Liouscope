"""Effective sample size via Geyer 1992 initial-positive-sequence (IPS) estimator.

Anchor H: ODE trajectories are heavily autocorrelated. Standard AICc uses ``n``,
which on n=200, k<=5 yields a correction of only 0.1-0.4 -- a dramatic
under-correction. The IPS estimator gives

    N_eff = n / (1 + 2 * sum_{k>=1} rho_k)

where the autocorrelations ``rho_k`` are summed until the *initial positive
sequence* of consecutive lag-pair sums turns negative (Geyer 1992).

Reference: Geyer, "Practical Markov Chain Monte Carlo", Statistical Science
7(4), 473 (1992).
"""

from __future__ import annotations

import math
import warnings

import numpy as np

# Below this sample size the lag-1 autocorrelation estimator is materially
# downward-biased even after first-order correction; callers are warned so
# AR(1)-whitened CIs are not silently over-confident (S2 audit 2026-06-04).
_AR1_SMALL_N: int = 40


def _autocorr(x: np.ndarray, max_lag: int) -> np.ndarray:
    """Biased sample autocorrelation up to ``max_lag``."""
    x = np.asarray(x, dtype=float) - float(np.mean(x))
    n = x.size
    var = float(np.dot(x, x) / n)
    if var == 0.0:
        return np.zeros(max_lag + 1)
    result = np.empty(max_lag + 1)
    for lag in range(max_lag + 1):
        if lag == 0:
            result[lag] = 1.0
        else:
            result[lag] = float(np.dot(x[:-lag], x[lag:]) / (n * var))
    return result


def estimate_neff_geyer(residuals: np.ndarray, *, max_lag: int | None = None) -> float:
    """Return ``N_eff`` for an autocorrelated residual series.

    Implements Geyer's initial-positive-sequence estimator: sums adjacent
    autocorrelation pairs ``Gamma_m = rho_{2m} + rho_{2m+1}`` until the pair
    turns non-positive, then uses ``N_eff = n / (1 + 2 * sum_m Gamma_m)``.
    """
    residuals = np.asarray(residuals, dtype=float)
    n = residuals.size
    # Round-20 review (PR #121). The final clamp below is
    # ``max(1.0, min(float(n), n_eff))``, and Python's ``min`` returns its
    # FIRST argument when the comparison is false -- which every comparison
    # against NaN is. A non-finite residual series therefore left this
    # function as ``n_eff = n``: the largest, most over-confident value
    # available, laundered out of a NaN by a clamp that was written to bound
    # a number, not to decide whether there was one. Same shape as the other
    # findings this round: a guard certifying what it never measured.
    #
    # Reachable since the degenerate-curve refusal in ``fit_gls_ar1`` returns
    # NaN residuals, which is the honest answer when no fit happened.
    if n and not np.all(np.isfinite(residuals)):
        return float("nan")
    if n < 4:
        return float(n)
    if max_lag is None:
        max_lag = min(n // 2, 200)

    # PR #193 review (relaxation.py:1291, the same class as the PR #134
    # finding on :func:`ar1_correlation`): the autocorrelations are ratios of
    # quadratic forms, but the dot products that form them are not scale
    # safe. Residuals below ~1e-162 square to 0, ``_autocorr`` then reads a
    # zero variance and returns no correlation, and ``N_eff`` becomes ``n``:
    # measured on a resolved two-rate M2 fit, 62.70 at amplitude 1 and 80.0
    # at amplitude 1e-170 -- and ``N_eff`` is the AICc sample size on a uniform
    # grid. Same normalisation as :func:`ar1_correlation`: divide by the exact
    # power of two nearest the peak, which is bit-identical wherever the
    # unnormalised arithmetic stayed in range (the underflow it can cause is
    # this function's own scaling and below one rounding of the ratio; see
    # there). The input is finite here and an all-zero series keeps the
    # unnormalised path.
    peak = float(np.max(np.abs(residuals))) if n else 0.0
    if peak > 0.0:
        with np.errstate(under="ignore"):
            rho = _autocorr(np.ldexp(residuals, -math.frexp(peak)[1]), max_lag)
    else:
        rho = _autocorr(residuals, max_lag)
    tau = 0.0
    m = 0
    while 2 * m + 1 <= max_lag:
        gamma_m = rho[2 * m] + rho[2 * m + 1] if 2 * m > 0 else rho[1]
        # Geyer initial positive sequence rule:
        if 2 * m > 0 and gamma_m <= 0:
            break
        if 2 * m == 0:
            tau += rho[1]
        else:
            tau += gamma_m
        m += 1
    # Add the lag-0 term (1) plus tau twice for symmetric lags.
    denom = max(1.0e-9, 1.0 + 2.0 * tau)
    n_eff = float(n / denom)
    return max(1.0, min(float(n), n_eff))


def ar1_correlation(residuals: np.ndarray) -> float:
    """Return the (raw, uncorrected) lag-1 autocorrelation ``rho_1``.

    This is the biased plug-in estimator. For AR(1) whitening / CI work use
    :func:`ar1_correlation_corrected`, which applies a small-sample
    bias-correction; the raw estimator is downward-biased at ``O(1/n)``
    (Marriott & Pope 1954; Kendall 1954), so the raw value yields
    over-confident confidence intervals at small ``n``. For this mean-subtracted
    plug-in estimator the leading bias is empirically close to ``-(1+4 rho)/n``
    in Monte-Carlo (e.g. ``-0.077`` at ``n=40, rho=0.5``); the exact leading
    coefficient is estimator-convention dependent, so treat it as indicative
    rather than a pinned analytic identity.
    """
    x = np.asarray(residuals, dtype=float)
    if x.size < 2:
        return 0.0
    # rho is a RATIO of two quadratic forms, so it is invariant under a common
    # rescaling of the residuals -- but the dot products that form it are not:
    # residuals below ~1e-162 square to 0 (rho_hat = 0, and the corrected
    # estimate collapses to its floor 1/(n-3)), and above ~1e154 they overflow
    # to NaN (PR #134 review, measured through fit_gls_ar1 at 1e-170 / 1e160).
    # Normalise by the exact power of two nearest the peak magnitude. Scaling
    # by 2**k is exact in binary floating point whenever nothing under- or
    # overflows, so every mean, product and sum below is the old one times an
    # exact power of two and rho_hat is BIT-IDENTICAL wherever the unnormalised
    # computation stayed in range -- the audit-pinned formula does not move.
    #
    # The normalisation can UNDERFLOW (PR #134 review): an entry more than
    # ~2**-1021 below the peak lands in the subnormal range or at zero, and
    # under a caller's ``np.errstate(under="raise")`` the ``ldexp`` -- and the
    # mean or dot products that follow on the subnormals it made -- raised
    # ``FloatingPointError`` where the unnormalised code returned a number
    # (measured: ``[1e150, 1e-200]`` raised; main gives -0.5). Those underflows
    # are this function's own scaling, not the caller's arithmetic, and they
    # are harmless: after normalisation every entry is below 1 in magnitude,
    # so each underflowed quantity is below 2**-1022 in absolute terms, while
    # ``den`` is either exactly 0 or at least ~2**-110 (two distinct floats in
    # [-1, 1) that include the peak differ by at least ulp(0.5) = 2**-53). The
    # perturbation of rho is therefore below ``n * 2**-912`` -- far under one
    # rounding of the ratio. Only UNDERFLOW is silenced, and only on the
    # normalised path: overflow/invalid keep the caller's policy, and the
    # non-finite and all-zero inputs take the unnormalised path verbatim.
    peak = float(np.max(np.abs(x)))
    if math.isfinite(peak) and peak > 0.0:
        with np.errstate(under="ignore"):
            return _lag1_ratio(np.ldexp(x, -math.frexp(peak)[1]))
    return _lag1_ratio(x)


def _lag1_ratio(x: np.ndarray) -> float:
    """Mean-subtracted lag-1 plug-in ratio: the arithmetic of ``ar1_correlation``."""
    x = x - float(np.mean(x))
    num = float(np.dot(x[:-1], x[1:]))
    den = float(np.dot(x, x))
    if den == 0.0:
        return 0.0
    return float(num / den)


def ar1_correlation_corrected(
    residuals: np.ndarray, *, warn_small_n: bool = True
) -> float:
    """Return a small-sample bias-corrected lag-1 autocorrelation.

    The raw plug-in estimator ``rho_hat`` (see :func:`ar1_correlation`) is
    downward-biased at small ``n`` (``E[rho_hat] - rho = O(1/n)``), which makes
    any AR(1)-whitened variance / confidence interval too narrow. We apply the
    closed-form first-order correction

        rho_corr = (rho_hat * (n - 1) + 1) / (n - 3)

    which cancels the constant ``-1/n`` term and the bulk of the ``rho``-linear
    ``O(1/n)`` bias while staying inside a sensible range. The corrected value is
    clipped to ``[-0.999, 0.999]`` so downstream whitening (``sqrt(1 - rho^2)``)
    stays well defined.

    Validity / range of trust
    -------------------------
    This is a *first-order* correction (Kendall / Marriott-Pope family): it
    removes the constant and most of the ``rho``-linear part of the leading
    ``O(1/n)`` bias, but it does **not** cancel that term in full. A residual
    downward bias of the same ``O(1/n)`` order remains -- empirically of order
    ``-2 rho / n`` in Monte-Carlo (e.g. ``rho_corr - rho ~ -0.013`` at
    ``n=80, rho=0.5``, versus ``-0.037`` raw) -- and it grows as ``rho`` approaches
    1. That residual is exactly why :func:`ar1_correlation_corrected` still emits
    the small-``n`` warning: the correction narrows, but does not close, the
    optimism of AR(1)-whitened CIs. The correction is reliable up to roughly
    ``rho ~ 0.85``; beyond that the residual grows and the Geyer-IPS-based
    ``N_eff`` (:func:`estimate_neff_geyer`) is the preferred variance route.

    An exact-to-``O(1/n)`` closed form ``(n * rho_hat + 1)/(n - 3)`` and a
    higher-order Kendall variant were both tested and are marginally more
    accurate (the exact form roughly halves the residual bias, to ``~ -rho/n``),
    but neither was adopted: the audit pins this first-order closed form
    (item 3 / S2 audit) so the AR(1)-whitening path stays bit-stable and
    auditable across versions. The marginal accuracy gain does not justify
    breaking the frozen audit formula; the residual bias is disclosed here and
    guarded by the small-``n`` warning rather than silently corrected.

    References
    ----------
    Marriott & Pope, "Bias in the estimation of autocorrelations",
    *Biometrika* 41, 390 (1954); Kendall, "Note on bias in the estimation of
    autocorrelation", *Biometrika* 41, 403 (1954); bias-correction survey
    arXiv:2010.05870; Dou et al., "A review of bias-correction methods for the
    first-order autoregressive coefficient", *British Journal of Mathematical
    and Statistical Psychology* (2026).

    Parameters
    ----------
    residuals
        Residual series.
    warn_small_n
        If True (default), emit a :class:`RuntimeWarning` when
        ``n <= 40`` because the residual bias after correction is still
        non-negligible there and the CI may remain mildly optimistic.
    """
    x = np.asarray(residuals, dtype=float)
    n = x.size
    rho_hat = ar1_correlation(x)
    if n < 4:
        # (n - 3) <= 0: correction undefined; fall back to the raw estimate.
        return float(np.clip(rho_hat, -0.999, 0.999))
    rho_corr = (rho_hat * (n - 1) + 1.0) / (n - 3.0)
    if warn_small_n and n <= _AR1_SMALL_N:
        warnings.warn(
            f"AR(1) bias-corrected rho estimated from only n={n} residuals "
            f"(<= {_AR1_SMALL_N}): residual downward bias remains, so "
            "AR(1)-whitened confidence intervals may be mildly over-confident.",
            RuntimeWarning,
            stacklevel=2,
        )
    return float(np.clip(rho_corr, -0.999, 0.999))
