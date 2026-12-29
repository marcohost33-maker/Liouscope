"""Parametric bootstrap with BCa confidence intervals.

Anchor G: standard iid bootstrap on ODE trajectories violates independence
(neighbouring time samples are heavily correlated). We instead:

1. Fit the model once (GLS+AR(1)), then polish that fit to the optimum the
   data define, with SciPy's absolute ``gtol`` stopping rule disabled
   (finding 2026-11-15).
2. Resimulate ``nu_t ~ N(0, sigma^2)`` and propagate through
   ``eps_t = rho eps_{t-1} + nu_t``.
3. Re-fit the model on the resimulated trajectory, again without ``gtol``.
4. Aggregate fitted parameters and report bias-corrected bootstrap
   confidence intervals (Efron 1987): BCa when jackknife estimates supply the
   acceleration term, plain BC otherwise (see :func:`bca_ci`, issue #116).
"""

from __future__ import annotations

import warnings
from collections.abc import Callable

import numpy as np
from scipy.special import ndtr, ndtri

from .car1 import car1_resample, is_uniform_grid
from .gls import fit_gls_ar1
from .models import fit_units
from .units import shift

# Largest admissible distance, in resampling standard deviations, between the
# caller's estimate and the fully converged optimum the interval is built
# around. See step 3 in ``parametric_bootstrap``.
_MAX_OFFSET_IN_SD = 0.1


def _ar1_resample(
    rng: np.random.Generator,
    n: int,
    rho: float,
    sigma: float,
) -> np.ndarray:
    eps = np.empty(n)
    nu = rng.normal(0.0, sigma, size=n)
    eps[0] = nu[0] / np.sqrt(max(1.0 - rho * rho, 1.0e-12))
    for i in range(1, n):
        eps[i] = rho * eps[i - 1] + nu[i]
    return eps


def parametric_bootstrap(
    model: Callable[[np.ndarray, np.ndarray], np.ndarray],
    t: np.ndarray,
    y: np.ndarray,
    p0: np.ndarray,
    *,
    B: int = 1000,
    bounds: tuple[np.ndarray, np.ndarray] | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(theta_boot, theta_hat)``.

    ``theta_boot`` has shape ``(B, len(p0))``.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    # Resampled in reference units (#204, #206), so that the model values of the
    # replicates meet the magnitude cap, and the variance below the float64
    # range, at the same data in every unit. The samples go back to the
    # caller's units at the end.
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    p0 = np.asarray(p0, dtype=float)
    units = fit_units(model, p0.size, t, y, p0) if t.shape == y.shape else None
    if units is not None:
        t, y, p0 = units.t_in(t), units.y_in(y), units.params_in(p0)
        if bounds is not None:
            lo, hi = bounds
            bounds = (
                units.params_in(np.broadcast_to(np.asarray(lo, dtype=float), p0.shape)),
                units.params_in(np.broadcast_to(np.asarray(hi, dtype=float), p0.shape)),
            )
    base = fit_gls_ar1(model, t, y, p0, bounds=bounds)
    # A residual scale the CALLER's units cannot hold is refused as well: the
    # amplitude samples would be quantised to a few subnormals (issue #135).
    sigma_out = base.sigma if units is None else float(units.y_out(base.sigma))
    if base.scale_unavailable or (base.sigma > 0.0 and not 0.0 < sigma_out < float("inf")):
        # Round-1 review (PR #147). The base fit is a legitimate AICc
        # candidate -- its log-space likelihood is finite -- but its innovation
        # scale is not representable, so there is nothing to draw replicates
        # from. ``sigma`` is NaN there by construction, and ``rng.normal(0, nan)``
        # returns NaN rather than raising, so every replicate would be fitted to
        # NaN data and the resulting interval would be an artefact. Refusing
        # here routes the case into the caller's existing handler, which reports
        # the CI as NaN -- "fit uncertainty UNKNOWN", which is the true state.
        raise RuntimeError(
            "parametric_bootstrap: the base fit has no representable residual "
            "scale (issue #135), so replicates cannot be simulated; the fit "
            "itself remains a valid model-selection candidate, only its "
            "interval is unavailable"
        )
    if not base.success:
        # Round-17 review (PR #121). Every replicate is simulated AROUND
        # ``theta_hat``; if the base fit ended on the model's magnitude
        # plateau, that centre is not an estimate and the whole resample is
        # a distribution around a non-result. Raising routes this into the
        # caller's existing handler, which reports the CI as NaN -- "fit
        # uncertainty UNKNOWN" -- rather than as a narrow interval around a
        # failure.
        raise RuntimeError(
            "parametric_bootstrap: the base fit did not converge"
            + (f" (saturated: {', '.join(base.saturated)})" if base.saturated else "")
            + (" (the curve carries no resolvable variation, issue #123)"
               if base.degenerate else "")
            + (" (the residual likelihood scale is degenerate, issue #135)"
               if base.likelihood_degenerate else "")
            + "; a bootstrap around a non-estimate has no meaning"
        )
    # Finding 2026-11-15: SciPy's ``gtol`` is an ABSOLUTE test on ``J^T f``.
    # A replicate that starts at ``theta_hat`` has a gradient proportional to
    # its own noise. At about 1e-8 relative noise the test therefore holds
    # before the first step: the replicate came back as ``theta_hat``,
    # unchanged and "converged". At 1e-8 about a quarter of the replicates
    # stalled (the interval narrowed, the fail-open direction). At 1e-9 all of
    # them stalled, and ``bca_ci`` refused a measurable uncertainty as
    # "degenerate". The same rule leaves the base estimate about 5e-10 away
    # from the optimum at every noise level. Below about 1e-10 noise that
    # offset is many standard errors.
    #
    # Hence three steps, all with ``gtol`` disabled, so that only the relative
    # ``ftol``/``xtol`` tests stop the solver:
    #   1. Polish the base estimate to the optimum the data define. If the
    #      converged residuals carry no representable scale (an exactly
    #      described, noise-free curve: issue #135's path), there is nothing
    #      to resample. The refusal of issue #125 then rests on that fact, not
    #      on the stall it used to come from.
    #   2. Simulate and refit the replicates around the polished optimum.
    #   3. Refuse when the caller's estimate is not converged at the
    #      resolution of its own uncertainty (``_MAX_OFFSET_IN_SD`` below).
    polished = fit_gls_ar1(model, t, y, base.params, bounds=bounds, gtol=None)
    if polished.scale_unavailable or not polished.success:
        raise RuntimeError(
            "parametric_bootstrap: the fully converged fit leaves no "
            "representable residual scale (the model describes the curve to "
            "the arithmetic's resolution), so there is no noise to resample "
            "and the uncertainty is unavailable, not zero (issues #125, #135)"
        )
    theta_hat = polished.params
    samples = np.empty((B, theta_hat.size))
    # The resampler must match the residual model the fit actually used. On a
    # non-uniform grid ``sigma`` is the STATIONARY sd of a CAR(1) process
    # (see :class:`liouscope.fitting.gls.GLSFitOutput`), not an innovation sd,
    # and feeding it to the constant-rho AR(1) resampler would generate
    # surrogate noise with the wrong correlation AND the wrong amplitude --
    # i.e. confidence intervals for a different experiment than the one fitted.
    # Both noise parameters come from the SAME (polished, #195) fit, so the
    # correlation and the amplitude describe one residual process.
    car1_theta = float(polished.theta_car1)
    use_car1 = bool(np.isfinite(car1_theta))
    failed = 0
    for b in range(B):
        if use_car1:
            eps_b = car1_resample(rng, t, car1_theta, polished.sigma)
        else:
            eps_b = _ar1_resample(rng, t.size, polished.rho_ar1, polished.sigma)
        y_b = model(t, theta_hat) + eps_b
        fit_b = fit_gls_ar1(model, t, y_b, theta_hat, bounds=bounds, gtol=None)
        failed += not fit_b.success
        samples[b] = fit_b.params
    if failed:
        # Round-20 review (PR #121). The previous round RETAINED failed
        # replicates on the argument that keeping them can only widen the
        # interval, hence err conservatively. That argument is wrong, and
        # measurably so: a failed ``least_squares`` returns its unchanged
        # STARTING value, which here is ``theta_hat`` itself, so every failure
        # deposits mass exactly at the centre of the distribution. Measured on
        # 400 replicates with 40 % failures, the BCa width fell to 0.93x and
        # 0.87x of the interval computed without them -- NARROWER, in the
        # dangerous direction, and narrower by more the more often the fit
        # failed.
        #
        # Dropping them is not the alternative: that biases the endpoints in a
        # direction nobody has characterised (a fit fails on the replicates
        # that are hardest, which is not a random subset). Both routes need a
        # failure-handling rule validated against something; there is none.
        # Until there is, the honest output is no interval at all. The caller
        # in ``compute_relaxation_layer`` already routes RuntimeError to
        # ``bca_ci_beta = (nan, nan)`` -- "fit uncertainty UNKNOWN" -- which is
        # the statement that survives review.
        raise RuntimeError(
            f"parametric_bootstrap: {failed} of {B} replicates did not "
            "converge. A failed fit returns its unchanged starting value, so "
            "retaining them narrows the BCa interval instead of widening it, "
            "and dropping them biases the endpoints; neither has a validated "
            "rule. No confidence interval is reported from this resample"
        )
    # Step 3. The interval describes the polished optimum. The caller reports
    # its own, default-tolerance estimate ``base.params``. The interval
    # describes that estimate only if the two differ by a small fraction of
    # the resampling spread. An offset of ``k`` SD moves a normal-theory 95 %
    # endpoint by ``k`` SD, which is ``k/1.96`` of the half-width.
    # ``_MAX_OFFSET_IN_SD = 0.1`` bounds that at about 5 % of the half-width.
    # Measured (M0, 48 points): the offset is about 0.04 SD at 1e-8 relative
    # noise, 0.5 SD at 1e-9 and 59 SD at 1e-11. The guard therefore withholds
    # the interval exactly where it could not contain the reported value.
    spread = samples.std(axis=0)
    offset = np.abs(base.params - theta_hat)
    if np.any(offset > _MAX_OFFSET_IN_SD * spread):
        raise RuntimeError(
            "parametric_bootstrap: the reported estimate is not converged at "
            "the resolution of its own uncertainty (offset from the optimum "
            f"{offset.tolist()} vs resampling SD {spread.tolist()}); an interval "
            "around the optimum would not describe it (finding 2026-11-15)"
        )
    if units is None:
        return samples, theta_hat
    samples_out, held = units.params_out(samples)
    theta_out, theta_held = units.params_out(theta_hat)
    if not (
        held
        and theta_held
        and units.describes(model, t, theta_hat)
        and units.describes(model, t, samples)
    ):
        raise RuntimeError(
            "parametric_bootstrap: a resampled parameter is not representable as "
            "float64 in the caller's units; no confidence interval is reported "
            "(issues #204, #206)"
        )
    return samples_out, theta_out


def _jackknife(
    model: Callable[[np.ndarray, np.ndarray], np.ndarray],
    t: np.ndarray,
    y: np.ndarray,
    theta_hat: np.ndarray,
    bounds: tuple[np.ndarray, np.ndarray] | None,
    *,
    residual_family: str | None = None,
) -> np.ndarray:
    """Leave-one-out jackknife on the time grid.

    ``residual_family`` is the family of the BASE fit and is held fixed across
    every refit (PR #127 review): deleting an interior point of a uniform grid
    leaves one doubled step, and re-detecting the family there would fit those
    replicates with CAR(1) and the endpoint deletions with AR(1), so the
    acceleration would be a moment of two different estimators. ``None`` reads
    it off the full grid: ``"ar1"`` when uniform, ``"car1"`` otherwise.

    Raises
    ------
    RuntimeError
        If any leave-one-out fit fails to converge. Round-22 review (PR #121):
        the round-20 guard on the BOOTSTRAP branch does not protect the
        interval when every replicate converges but a jackknife fit does not.
        The acceleration ``a`` in :func:`bca_ci` is a third moment of exactly
        these estimates, and a failed ``least_squares`` returns its unchanged
        STARTING value -- here ``theta_hat`` itself. One such value pulls the
        jackknife distribution towards its own centre, which shifts ``a``, and
        the BCa quantiles with it: the endpoints move without any data having
        said so, and the interval that comes back is finite, narrow and
        unwarranted.

        The same two routes as in ``parametric_bootstrap`` are available and
        the same objection applies to both: retaining a non-fit deposits mass
        at the centre, dropping it biases the endpoints in a direction nobody
        has characterised (a leave-one-out fit fails on the points that matter
        most). Neither has a validated rule, so no interval is reported. The
        caller in ``compute_relaxation_layer`` already routes RuntimeError to
        ``bca_ci_beta = (nan, nan)`` -- "fit uncertainty UNKNOWN".
    """
    n = t.size
    family = residual_family
    if family is None:
        family = "ar1" if is_uniform_grid(t) else "car1"
    out = np.empty((n, theta_hat.size))
    failed = 0
    for i in range(n):
        t_i = np.delete(t, i)
        y_i = np.delete(y, i)
        fit_i = fit_gls_ar1(
            model, t_i, y_i, theta_hat, bounds=bounds, residual_family=family
        )
        failed += not fit_i.success
        out[i] = fit_i.params
    if failed:
        raise RuntimeError(
            f"_jackknife: {failed} of {n} leave-one-out fits did not "
            "converge. A failed fit returns its unchanged starting value, so "
            "the BCa acceleration would be computed from estimates that are "
            "not estimates; no confidence interval is reported from this "
            "jackknife"
        )
    return out


def bca_ci(
    samples: np.ndarray,
    theta_hat: np.ndarray,
    *,
    alpha: float = 0.05,
    jackknife_estimates: np.ndarray | None = None,
) -> np.ndarray:
    """Bias-corrected-and-accelerated bootstrap CI.

    Returns ``(p, 2)`` array of ``(lo, hi)`` per parameter at level
    ``1 - alpha``.

    Without ``jackknife_estimates`` the acceleration is ``a = 0`` and the
    adjusted quantiles reduce to ``Phi(2 z0 + z_alpha)``: the bias-corrected
    (BC) percentile interval, **not** BCa (Efron 1987). The "a" of BCa is
    exactly the acceleration. Callers that publish the interval must say which
    estimator they got (``RelaxationResult.interval_method``, issue #116). The
    difference is not conservative by construction: ``a`` corrects for a
    variance that changes with the parameter and can move both endpoints in
    either direction.

    A parameter whose bootstrap distribution is degenerate, or whose adjusted
    quantiles collapse to an exactly zero-width interval, is reported as
    ``(NaN, NaN)`` with a warning. This follows the fail-closed semantics used
    by SciPy's BCa implementation for degenerate bootstrap distributions:
    arithmetic concentration is not promoted to a claim of perfect certainty
    when the resampling model contains no measurable spread (issue #125).
    Other non-degenerate parameters in the same fit remain reportable.
    """
    samples = np.asarray(samples, dtype=float)
    theta_hat = np.asarray(theta_hat, dtype=float)
    B, p = samples.shape
    cis = np.empty((p, 2))
    z_alpha_lo = ndtri(alpha / 2.0)
    z_alpha_hi = ndtri(1.0 - alpha / 2.0)
    for j in range(p):
        boot_j = np.sort(samples[:, j])
        if boot_j.size == 0 or np.all(boot_j == boot_j[0]):
            warnings.warn(
                f"bca_ci: bootstrap distribution for parameter {j} is "
                "degenerate; uncertainty is unavailable rather than a "
                "zero-width confidence claim (issue #125)",
                RuntimeWarning,
                stacklevel=2,
            )
            cis[j] = (float("nan"), float("nan"))
            continue
        # Bias-correction z0 with half-correction for ties (Efron 1987, S3
        # audit 2026-06-04). Using a strict ``<`` only would send the
        # proportion to 0 (hence z0 -> -inf, clamped) whenever many bootstrap
        # replicates land exactly on theta_hat (common for clipped / bounded
        # parameters or discrete-valued statistics). Counting ties at half
        # weight is the standard continuity correction.
        prop_below = float(
            np.mean(boot_j < theta_hat[j]) + 0.5 * np.mean(boot_j == theta_hat[j])
        )
        prop_below = float(np.clip(prop_below, 1.0e-9, 1.0 - 1.0e-9))
        z0 = ndtri(prop_below)
        # Acceleration: from jackknife if provided, else default to 0.
        if jackknife_estimates is None:
            a = 0.0
        else:
            jk = jackknife_estimates[:, j]
            # The acceleration is a ratio of third moments, hence free of the
            # parameter's unit -- but the cubes of deviations near 1e-108 are
            # not representable. Exact power-of-two rescaling (#206).
            peak = float(np.max(np.abs(jk))) if jk.size else 0.0
            if np.isfinite(peak) and peak > 0.0:
                jk = shift(jk, -int(np.frexp(peak)[1]))
            jk_mean = float(jk.mean())
            num = float(np.sum((jk_mean - jk) ** 3))
            den = 6.0 * float(np.sum((jk_mean - jk) ** 2)) ** 1.5
            a = float(num / den) if den != 0.0 else 0.0
        # Adjusted percentiles
        def adjusted(z_alpha: float, z0_: float = z0, a_: float = a) -> float:
            shifted = z0_ + (z0_ + z_alpha) / (1.0 - a_ * (z0_ + z_alpha))
            return float(ndtr(shifted))

        q_lo = adjusted(z_alpha_lo)
        q_hi = adjusted(z_alpha_hi)
        q_lo = float(np.clip(q_lo, 0.0, 1.0))
        q_hi = float(np.clip(q_hi, 0.0, 1.0))
        # Linear quantile interpolation instead of nearest-rank (S4 audit
        # 2026-06-04). Nearest-rank ``boot_j[round(q*(B-1))]`` is granular for
        # small B (the CI endpoints can only take the B sampled values, so
        # they jump in discrete steps). ``np.quantile`` with the default
        # linear method interpolates between order statistics -- the standard
        # continuous-percentile estimator.
        lo = float(np.quantile(boot_j, q_lo, method="linear"))
        hi = float(np.quantile(boot_j, q_hi, method="linear"))
        if lo == hi:
            warnings.warn(
                f"bca_ci: confidence interval for parameter {j} collapsed to "
                "exactly zero width; uncertainty is unavailable rather than "
                "perfectly known (issue #125)",
                RuntimeWarning,
                stacklevel=2,
            )
            cis[j] = (float("nan"), float("nan"))
            continue
        cis[j] = (lo, hi)
    return cis


__all__ = ["_jackknife", "bca_ci", "parametric_bootstrap"]
