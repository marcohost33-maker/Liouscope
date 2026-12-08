"""v0.2.1 post-submission tooling: Zhou universal mixing-time predictor (D24).

Reference (VERIFIED 2026-06-04, v3): Yi-Neng Zhou, "Universal Predictors for
Mixing Time more than Liouvillian Gap", arXiv:2601.06256 (submitted 2026-01-09;
v3 2026-05-20; quant-ph; Dept. of Theoretical Physics, University of Geneva).

.. note::

   **claim_status: reference-verified-predictor-not-a-bound (finding
   2026-12-04).** The cited reference *exists and was independently verified*
   against the arXiv PDF (v3, S6 re-audit 2026-06-04). Of the three times this
   module returns, two are proven bounds and one is a predictor:

   * ``mixing_time_lower = ln(1/eps)/gap`` is a lower bound on the mixing time
     of every GKSL generator with this gap (proof below).
   * ``mixing_time_predictor = ln(sqrt(K_max)/eps)/gap`` is the Zhou-type
     predictor. It is **not a bound in either direction**: a normal generator
     (``K_max = 1``) with two independent decaying subsystems mixes later, and
     when the worst-conditioned mode decays fast the predictor can exceed
     ``mixing_time_upper_numerical``. Its former name ``mixing_time_upper``
     remains as a deprecated alias (same value, ``DeprecationWarning``).
   * ``mixing_time_upper_numerical`` is an upper bound wherever every decaying
     eigenvalue cluster is semisimple at the arithmetic's resolution (proof
     below), and ``inf`` -- no claim -- otherwise.

   The status it replaces, ``reference-verified-bound-coarser``, read the
   predictor as a coarser upper bound. It is none: it omits Zhou's ``N_mode``
   prefactor and can therefore lie below the true mixing time.

Mixing time and norm
--------------------

    t_mix(eps) = min { t : sup_{rho_0} || e^{tL}[rho_0] - rho_inf ||_1 <= eps }

with ``rho_inf = lim_{t -> inf} e^{tL}[rho_0]`` (the steady state, or the
initial state's limit on a degenerate stationary manifold) and ``||.||_1`` the
TRACE NORM, twice the trace distance. For an accuracy ``eps_D`` in the trace
distance ``||.||_1 / 2``, pass ``epsilon = 2 * eps_D``; the lower bound then
reads ``ln(1/(2 eps_D))/gap``. This docstring used to name the trace distance
while every number here follows the trace norm. Read in the trace distance,
``ln(1/eps)/gap`` overstates the mixing time of a depolarizing qubit (6.908
against 6.215 at ``eps = 1e-3``).

``rho_inf`` depends on ``rho_0`` whenever the stationary state is not unique
(pure dephasing keeps every diagonal state). No single state then attracts
every ``rho_0``: the time to mix towards one fixed ``sigma`` is infinite, and
``t_mix`` above is a different quantity, the time every initial state needs to
reach its own stationary limit. With a unique steady state the two coincide.
The lower bound holds for both readings. The numerical upper bound and the
pure-dephasing anchor refer to the per-state limit only.

Lower bound (every generator)
-----------------------------

Let ``lambda`` be the slowest decaying eigenvalue, ``Re lambda = -gap``, and
``A != 0`` a Heisenberg eigen-observable, ``tr(A L[X]) = lambda tr(A X)`` for
every ``X``. As ``lambda != 0``, ``tr(A rho_inf) = 0``, so ``X(t) =
e^{tL}[rho_0] - rho_inf`` obeys ``tr(A X(t)) = e^{lambda t} tr(A rho_0)``.
``X(t)`` is Hermitian, and a Hermitian ``X = sum_k x_k |k><k|`` satisfies
``|tr(A X)| = |sum_k x_k <k|A|k>| <= w(A) ||X||_1`` with the numerical radius
``w``. A pure ``rho_0 = |psi><psi|`` with ``|<psi|A|psi>| = w(A)`` gives

    || X(t) ||_1 >= e^{-gap t}    for every t >= 0,

so ``t_mix(eps) >= ln(1/eps)/gap``. The argument uses only that ``L``
preserves Hermiticity and that ``rho_inf`` exists, so complex, degenerate and
defective slowest modes are covered. One dephasing qubit attains the bound with
equality
(``tests/test_zhou.py::test_anchor_zhou_pure_dephasing_closed_form``).

Numerical upper bound
---------------------

If every decaying cluster ``C`` (eigenvalues the arithmetic does not separate;
a simple eigenvalue is a cluster of one) is semisimple, then ``X(t) = sum_C
e^{lambda_C t} P_C[rho_0]`` with the spectral projectors ``P_C``, and

    || X(t) ||_1 <= sum_C W_C * e^{Re(lambda_C) t},
    W_C >= || P_C ||_{1->1}                                    (*)

for any weights ``W_C`` that dominate the projectors' induced trace norms
(``||rho_0||_1 = 1``). Two such weights are used (issue #203, point 3):

* **Simple eigenvalue ``j``.** ``P_j[X] = rho_j tr(sigma_j^H X)`` has rank one,
  with ``rho_j`` the right eigen-operator and ``sigma_j`` the dual left one,
  ``tr(sigma_j^H rho_j) = 1``. Hence ``||P_j[X]||_1 = ||rho_j||_1
  |tr(sigma_j^H X)| <= ||rho_j||_1 ||sigma_j||_op ||X||_1``: the weight is
  Zhou's per-mode factor ``C_j = ||rho_j||_1 ||sigma_j||_op`` (paper Eq. 12).
  ``||rho||_1 <= sqrt(d) ||rho||_2`` and ``||sigma||_op <= ||sigma||_2`` give
  ``C_j <= sqrt(d) sqrt(K_j)``, so this weight is never worse than the
  Schatten-2 one below and shortens the bound by up to ``ln(d)/gap``.
* **Repeated eigenvalue (cluster of two or more).** ``W_C = sqrt(d)
  ||P_C||_2``, from ``||X||_1 <= sqrt(d) ||X||_2`` for ``d x d`` matrices and
  ``||rho_0||_2 <= 1``. ``||P_C||_2`` is D9's cluster-resolved ``sqrt(K)``
  (:func:`liouscope.diagnostics.nonnormality.resolve_mode_clusters`), so the
  weight is basis invariant. A per-mode sum over the eigenvectors ``?geev``
  returns would not be: inside a repeated eigenvalue those bases are not
  biorthogonal, the per-mode projectors do not add up to ``P_C``, and the sum
  guarantees nothing.

``mixing_time_upper_numerical`` is the time at which the right-hand side of
(*) reaches ``eps``, with each rate relaxed by ``eta * ||P_C||_2``, its
first-order eigenvalue uncertainty: ``eta = ZERO_MODE_EPS_FACTOR * eps_mach *
||L||_F`` is the #108 backward-error allowance and ``||P_C||_2`` the
eigenvalue's condition number.

A cluster's rate is relaxed by a further ``2 eta`` for its internal dynamics
(issue #203, point 4). "Semisimple at the arithmetic's resolution" does not
say that the members of ``C`` are one eigenvalue: they may be distinct ones
closer than the round-off band, coupled inside the cluster. What the check
measures is the cluster block ``T11`` of a Schur form, ``||T11 - mu I||_F <=
eta`` with ``mu`` the mean of its diagonal
(:class:`liouscope.numerics.projectors.ClusterProjector`). In that Schur
basis ``e^{tL} P_C = diag(e^{t T11}, 0) P_C``, so

    || e^{tL} P_C ||_2 <= e^{(Re(mu) + ||T11 - mu I||_2) t} * || P_C ||_2
                       <= e^{(Re(mu) + eta) t} * || P_C ||_2

for every ``t >= 0``, without assuming that ``T11`` is diagonalisable. A
coupling ``c <= eta`` inside the cluster makes the propagator grow like ``(1 +
c t) e^{Re(mu) t}``, and ``e^{eta t} >= 1 + c t`` pays for it. ``Re(mu)``
lies within the band, ``<= eta``, of the largest real part among the reported
members, which is the rate the bound starts from: ``2 eta`` in total. A simple
eigenvalue has no internal dynamics and keeps the first-order allowance alone.

The bound is ``inf`` -- no claim -- when a decaying cluster is defective or
not resolved as semisimple, a factor is not finite, a relaxed rate is not negative,
``L_super`` is not ``d^2 x d^2``, or the caller supplied ``petermann_factor``
(no eigenvectors are read then). The rates and norms are the operator's own,
measured here, never a caller-supplied ``gap``.

"Defective" means: reported by the arithmetic as an unresolved cluster. A
defective pair of the exact operator usually is not. ``?geev`` splits it by
about ``sqrt(eps_mach ||L||)``, far outside the round-off band, into two
simple eigenvalues with factors of order ``1/splitting``. The bound then stays
finite and grows only logarithmically in those factors. Measured on a driven,
damped qubit tuned through its exceptional point (``H = sigma_x (1 + delta) /
8``, unit decay rate, ``eps = 1e-3``, lower bound 13.8): 14.8 at ``delta =
1e-2``, 22.9 at ``1e-8``, 29.0 at ``1e-12`` and 34.6 at the exceptional point
itself, where the worst state found is ``3e-5 eps`` away from the steady
state (``tests/test_zhou.py::
test_numerical_upper_holds_through_an_exceptional_point``). The huge weights
pay for the ``t e^{lambda t}`` growth of the Jordan block as long as ``t`` is
below the inverse splitting, and the allowance ``eta ||P_j||_2`` -- about a
thousand splittings there -- withdraws the claim long before a rate is that
slow. This is an argument about LAPACK's typical splitting, measured and not
proven: at an exceptional point the value is an upper bound for an operator
within round-off of ``L``, not an enclosure for ``L``.

The inequality is proven; its evaluation is not an enclosure. Eigenvalues,
eigenvectors and projector norms come from LAPACK, and only the first-order
eigenvalue error is allowed for: the weights ``C_j`` and ``||P_C||_2`` carry
the rounding of the eigenvectors they are computed from, unbounded here. The field is therefore called *numerical*: a
proven bound, computed in floating point without an enclosure, its premise
checked at the arithmetic's resolution, ``inf`` when that check fails. Among
D24's bound field names, "certified" is kept for interval-arithmetic
enclosures, which this is not.

No closed form of ``||P_C||_{1->1}`` is known for a cluster of rank two or
more, so repeated eigenvalues keep the Schatten-2 weight.

Unique or degenerate stationary state
-------------------------------------

``ZhouPredictorResult.stationary_unique`` says which reading of ``t_mix``
above the record's times have (issue #203, point 2). It is ``True`` when
exactly one eigenvalue lies in the audited zero set, ``False`` when several
do, and ``None`` when the spectrum was not read (both ``gap`` and
``petermann_factor`` supplied), the record is unconverged, or no eigenvalue is
in the zero set (not a trace-preserving generator). A GKSL generator has no
Jordan block at zero, so the count is the dimension of the stationary
manifold, at the arithmetic's resolution: a decaying mode too slow to be
separated from zero counts as stationary, exactly as it does for the gap.

Relation to Zhou's Eq. (16)
---------------------------

Zhou's central estimate (paper Eq. 16) reads

    t_mix(eta) <~ max_{j: lambda_j > 0} (1 / lambda_j)
                  * log( N_mode * C_j / eta ),

which the paper calls "a conservative sufficient upper bound on the mixing
time ... up to constants of order unity": an estimate (``<~``, LaTeX
``lesssim`` in the paper), not a sharp inequality ``<=``. Its accuracy
``eta`` is in the trace distance ``||.||_1 / 2`` (paper Eq. 2), i.e.
``eta = eps / 2`` in this module's trace-norm convention, and it assumes a
diagonalisable generator; with Jordan blocks the right-hand side acquires
polynomial factors in ``t`` (paper footnote 2).

Here ``lambda_j`` is the decay rate of the j-th decaying Liouvillian
eigenmode, ``N_mode`` the number of nonzero eigenmodes (<= N^2 - 1), and
``C_j`` the per-mode *trace-norm factor* (paper Eqs. 10-12)

    C_j = || P_j ||_{1->1} = || rho_j ||_1 * || sigma_j ||_op,         (Eq. 12)

with ``rho_j`` the right eigen-operator and ``sigma_j`` the dual left
eigen-operator of the mode, normalised by ``Tr(sigma_i rho_j) = delta_ij``.

How the predictor ``mixing_time_predictor`` differs from Eq.(16):

* **Norm.** We use the Petermann factor ``K_j = ||r_j||_2^2 ||l_j||_2^2 /
  |<l_j, r_j>|^2`` (Schatten-2 / Euclidean on the vectorised eigenvectors),
  so ``sqrt(K_j) = ||rho_j||_2 * ||sigma_j||_2`` under the duality
  normalisation. Zhou's ``C_j = ||rho_j||_1 * ||sigma_j||_op`` mixes the
  Schatten-1 and Schatten-inf norms. These coincide only for rank-one /
  normal modes; in general ``sqrt(K_j) != C_j`` (neither dominates the
  other), so our prefactor is a *different* non-normality measure, not Zhou's.
  On a repeated eigenvalue ``K_j`` is not defined per mode; the factors are
  D9's, where a semisimple cluster reports the squared 2-norm of its spectral
  projector ``||P_C||_2^2`` (finding 2026-12-03, see
  :func:`liouscope.diagnostics.nonnormality.cluster_resolved_petermann`).
  Modes without a finite factor are left out of ``K_max``.
* **Global vs. per-mode.** Zhou maximises ``(1/lambda_j) * log(N_mode C_j)``
  over *every* decaying mode (each with its own decay rate ``lambda_j``). We
  collapse this to a single global ``gap = lambda_min`` and a single global
  ``K_max = max_j K_j``. A fast-decaying mode with large ``C_j`` is damped by
  ``1/lambda_j`` in Eq.16 but inflated by ``1/gap >= 1/lambda_j`` here, which
  is how the predictor can exceed a proven upper bound.
* **N_mode prefactor.** We omit Zhou's ``N_mode`` multiplier inside the log,
  and this is why the predictor is no upper bound. ``n`` independent dephasing
  qubits have ``K_max = 1`` and gap 1, so the predictor is ``ln(1/eps)``, yet
  the product state ``|+>^n`` keeps ``||X(t)||_1 = x + x^2/2`` (``n = 2``) and
  ``1.5 x + O(x^2)`` (``n = 3``) at ``x = e^{-t}``: above ``eps`` at the
  predicted time. Under the trace distance the same happens from ``n = 7`` on.

For a normal generator the predictor equals ``ln(1/eps)/gap``, the lower bound
itself. One dephasing qubit mixes exactly then, as the closed-form
pure-dephasing anchor (``tests/test_zhou.py::
test_anchor_zhou_pure_dephasing_closed_form``) pins; that anchor therefore
cannot detect any of the three differences.

This module ships as part of v0.2.0 source but is **not** exported from the
top-level ``liouscope`` namespace; it is reachable explicitly via
``import liouscope._zhou`` so the paper's v0.2.0-grade results remain
bit-stable.
"""

from __future__ import annotations

import math
import warnings
from typing import Final

import numpy as np

from ._consts import ZERO_MODE_EPS_FACTOR
from ._types import ZhouPredictorResult
from .diagnostics.nonnormality import resolve_mode_clusters
from .numerics.linalg import certified_eig, certified_eigvals
from .numerics.scale import rate_scale

# S6 re-audit 2026-06-04: the cited reference is independently verified to
# exist (arXiv PDF v3). Finding 2026-12-04: the predictor
# ``mixing_time_predictor`` -- Zhou's family, but a different Schatten norm, a
# global gap/K_max instead of per-mode rates, and no N_mode factor -- is no
# bound in either direction, while ``mixing_time_lower`` and
# ``mixing_time_upper_numerical`` are proven ones (module docstring). The
# status below records exactly that; consumers / tooling can read these
# constants.
CLAIM_STATUS: Final[str] = "reference-verified-predictor-not-a-bound"
CLAIM_REFERENCE: Final[str] = (
    "Yi-Neng Zhou, 'Universal Predictors for Mixing Time more than Liouvillian "
    "Gap', arXiv:2601.06256 (verified 2026-06-04, v3 2026-05-20)"
)


def compute_zhou_predictor(
    L_super: np.ndarray,
    *,
    epsilon: float = 1.0e-3,
    petermann_factor: float | None = None,
    gap: float | None = None,
) -> ZhouPredictorResult:
    """Compute the D24 mixing-time window and Zhou-type predictor.

    .. note::
       claim_status = ``"reference-verified-predictor-not-a-bound"`` (see
       :data:`CLAIM_STATUS`): the cited reference arXiv:2601.06256 is
       independently verified (S6 re-audit 2026-06-04, v3). In the trace norm
       ``||rho(t) - rho_inf||_1`` (twice the trace distance),
       ``mixing_time_lower`` and ``mixing_time_upper_numerical`` bound the
       mixing time from below and above; ``mixing_time_predictor`` (formerly
       ``mixing_time_upper``, now a deprecated alias) is the Zhou-type
       predictor and bounds nothing. See the module docstring for
       the proofs and the exact differences from Zhou's Eq.(16).

    Parameters
    ----------
    L_super
        ``d^2 x d^2`` Liouvillian.
    epsilon
        Mixing-time target accuracy in the trace norm. For an accuracy
        ``eps_D`` in the trace distance pass ``2 * eps_D``.
    petermann_factor
        Optional precomputed Petermann ``K_max`` (D9). Recomputed if omitted.
        When supplied, no eigenvectors are read and
        ``mixing_time_upper_numerical`` is ``inf``.
    gap
        Optional precomputed spectral gap (D1). Recomputed if omitted. The
        numerical upper bound never uses it: it reads the operator's own
        rates.

    Returns
    -------
    ZhouPredictorResult
    """
    L_super = np.asarray(L_super, dtype=complex)  # complex128: scipy dispatches by dtype; the double-solve contract (#108) must hold

    # ROUND-27 REVIEW (PR #121). NaN and inf are this library's unavailable
    # sentinels (see ``_strip_unavailable`` in ``diagnostics.classification``),
    # not reusable measurements. A non-None sentinel skipped the recomputation
    # branch AND its certificate guard, and then slipped through ``gap <= 0``
    # because NaN comparisons are false -- so the function fell through to the
    # arithmetic and returned ``converged=True`` with NaN bounds: a
    # manifest-grade record asserting a mixing-time window that was never
    # measured. The natural caller reaches it without doing anything unusual,
    # by reusing an UNRESOLVED report via ``gap=report.spectral.gap`` and
    # ``petermann_factor=report.nonnorm.petermann_max``.
    #
    # Validate caller-supplied values before they may bypass certification, and
    # preserve them verbatim in the abstention so a manifest reader can see
    # WHICH value caused it. The test is finiteness, not a threshold, so it is
    # unit-agnostic; ``+inf`` is refused on the same ground -- it is not a
    # measurement either, and an infinite K would poison ``t_pred`` exactly as
    # the certified recomputation path already documents for defective modes.
    #
    # MERGE NOTE (2026-09-08): this finding was repaired twice, independently
    # and on the same day -- once here on ``pr107-fix`` and once on a local
    # branch. The two gates were behaviourally identical; the pushed one is
    # kept and the other's comment folded in, so nothing that was known about
    # the defect is lost with the duplicate code.
    supplied_gap_unavailable = gap is not None and not np.isfinite(gap)
    supplied_petermann_unavailable = (
        petermann_factor is not None and not np.isfinite(petermann_factor)
    )
    if supplied_gap_unavailable or supplied_petermann_unavailable:
        return ZhouPredictorResult(
            mixing_time_lower=float("inf"),
            mixing_time_predictor=float("inf"),
            epsilon=epsilon,
            converged=False,
            gap=float(gap) if gap is not None else float("nan"),
            petermann_factor=(
                float(petermann_factor)
                if petermann_factor is not None
                else float("nan")
            ),
        )

    # No eigenvectors, no projector norms: without the recomputation below the
    # numerical upper bound makes no claim, and without a spectrum nothing is
    # known about the stationary manifold.
    numerical_upper = float("inf")
    stationary_unique: bool | None = None
    if gap is None or petermann_factor is None:
        # Round-13 review: D24's recomputation must not retain a solver
        # failure that the spectral and Mpemba paths repair. On the stiff
        # #112 fixture the raw ``zgeev`` spectrum made D24 report
        # ``gap = 7.28e-6`` where the certified solve recovers the physical
        # ``1.074e-5`` -- a ~30% shift of the whole mixing-time window.
        #
        # The certificate matches what is CONSUMED (round-16 review): the
        # Petermann recomputation reads eigenvectors and needs the stricter
        # ``certified_eig``, but when the caller supplied ``petermann_factor``
        # and only the gap is missing, no eigenvectors are consumed and the
        # (wider-ladder) eigenvalue certificate decides -- measured: a stiff
        # network whose eigenvalue certificate resolves a usable gap of
        # ``3.32e-6`` while only the eigenvector gate fails returned an
        # unnecessary unconverged record here.
        need_vectors = petermann_factor is None
        if need_vectors:
            decomp, certificate = certified_eig(L_super)
            eigvals = decomp.eigenvalues
        else:
            eigvals, certificate = certified_eigvals(L_super)
        if certificate.applicable and not certificate.resolved:
            # The eigendecomposition is demonstrably unreliable (failed
            # certification, or ambiguous in-band modes, issues #112/#113).
            # A predictor built on it would be a claim the arithmetic cannot
            # support: return an unconverged record, honouring any
            # caller-supplied values exactly like the no-nonzero-modes branch.
            return ZhouPredictorResult(
                mixing_time_lower=float("inf"),
                mixing_time_predictor=float("inf"),
                epsilon=epsilon,
                converged=False,
                gap=float(gap) if gap is not None else float("nan"),
                petermann_factor=(
                    float(petermann_factor)
                    if petermann_factor is not None
                    else float("nan")
                ),
            )
        # Zero-mode separation from the certificate's single filter entry
        # point (round-17 review, PR #121). It resolves the applicable /
        # inapplicable branch and the a posteriori refinement in ONE place;
        # see ``ZeroModeCertificate.zero_set_tolerance``. This site used the
        # raw ``bound``, which after a refinement is LARGER than the tolerance
        # actually applied: a genuine slow mode the certificate had just
        # rescued from the zero band was filtered out again here, and D24 then
        # read the next, faster eigenvalue -- understating the mixing-time
        # window by orders of magnitude. Scale-relative in either branch
        # (issue #108): D24 consumes the gap, so an absolute floor made the
        # predicted window depend on the choice of rate unit.
        nonzero = np.abs(eigvals) > certificate.zero_set_tolerance(
            eigvals, name="eigenvalues of L_super"
        )
        if not nonzero.any():
            # Honour caller-supplied values in the unconverged record:
            # hard-coding gap=0.0 here silently overwrote an explicitly
            # passed ``gap``/``petermann_factor``, so the returned
            # (manifest-grade) result contradicted its own call arguments.
            return ZhouPredictorResult(
                mixing_time_lower=float("inf"),
                mixing_time_predictor=float("inf"),
                epsilon=epsilon,
                converged=False,
                gap=float(gap) if gap is not None else 0.0,
                petermann_factor=(
                    float(petermann_factor)
                    if petermann_factor is not None
                    else float("nan")
                ),
            )
        eigvals_nz = eigvals[nonzero]
        # Issue #203, point 2: the size of the audited zero set is the
        # dimension of the stationary manifold (no Jordan block at zero for a
        # GKSL generator). An empty zero set is no stationary state at all,
        # which the flag does not describe.
        zero_modes = int(nonzero.size - np.count_nonzero(nonzero))
        stationary_unique = (zero_modes == 1) if zero_modes >= 1 else None
        if gap is None:
            gap = float(-np.max(np.real(eigvals_nz)))
        if petermann_factor is None:
            # ``decomp`` is bound: this branch is exactly ``need_vectors``.
            vl, vr = decomp.left_vectors, decomp.right_vectors
            if vl is None:  # pragma: no cover - certified_eig sets left vectors
                raise RuntimeError("certified_eig did not return left eigenvectors")
            # The SAME per-mode values D9 reports (finding 2026-12-03). This
            # loop used to recompute them per eigenvector, and on a repeated
            # eigenvalue that read the angle between two arbitrary vectors of
            # one eigenspace: three independent depolarizing qubits -- a normal
            # generator, K = 1 -- gave K_max = 1249 and widened the predicted
            # window by ln(sqrt(1249)) / gap. Semisimple clusters now report
            # their basis-invariant projector norm.
            K_all, clusters = resolve_mode_clusters(L_super, eigvals, vl, vr, nonzero)
            # A mode whose overlap underflows the canonical EPS_DIV floor is
            # ``inf`` there and is skipped here, as before: an inf K_max would
            # poison the finite t_pred. Anchor I (conj-pair retention) is moot
            # for the predictor, which only needs K_max over finite modes. The
            # numerical upper bound below skips nothing: such a mode makes it
            # ``inf``.
            K_vals = K_all[nonzero & np.isfinite(K_all)]
            petermann_factor = float(np.max(K_vals)) if K_vals.size else 1.0
            numerical_upper = _numerical_upper_bound(
                L_super, eigvals, nonzero, K_all, clusters, epsilon, vl, vr
            )

    if gap <= 0:
        return ZhouPredictorResult(
            mixing_time_lower=float("inf"),
            mixing_time_predictor=float("inf"),
            epsilon=epsilon,
            converged=False,
            gap=float(gap),
            petermann_factor=float(petermann_factor),
        )

    # Lower bound (proven, trace norm) and the Zhou-type predictor:
    #   t_lower = (1 / Delta) * log(1 / eps)
    #   t_pred  = (1 / Delta) * log( sqrt(K) / eps )      -- not a bound
    t_lower = float(np.log(1.0 / epsilon) / gap)
    t_pred = float(np.log(np.sqrt(petermann_factor) / epsilon) / gap)
    return ZhouPredictorResult(
        mixing_time_lower=t_lower,
        mixing_time_predictor=t_pred,
        epsilon=epsilon,
        converged=True,
        gap=float(gap),
        petermann_factor=float(petermann_factor),
        mixing_time_upper_numerical=numerical_upper,
        stationary_unique=stationary_unique,
    )


def _numerical_upper_bound(
    L_super: np.ndarray,
    eigvals: np.ndarray,
    nonzero: np.ndarray,
    factors: np.ndarray,
    clusters: list[tuple[np.ndarray, float]],
    epsilon: float,
    left_vectors: np.ndarray,
    right_vectors: np.ndarray,
) -> float:
    """Smallest ``t`` with ``sum_C W_C e^{r_C t} <= epsilon``.

    One term per decaying cluster ``C`` of D9's resolution (module docstring,
    "Numerical upper bound"):

    * a cluster of two or more: weight ``sqrt(d) ||P_C||_2``, the largest real
      part among its members, relaxed by ``eta (||P_C||_2 + 2)``;
    * a simple eigenvalue: weight ``min(C_j, sqrt(d) sqrt(K_j))`` with Zhou's
      trace-norm factor ``C_j``, its real part, relaxed by ``eta sqrt(K_j)``.

    ``eta = ZERO_MODE_EPS_FACTOR * eps_mach * ||L||_F``. The ``||P||_2`` term
    is the first-order uncertainty of the eigenvalue under a backward error of
    the #108 allowance; the ``2 eta`` of a cluster covers its internal
    dynamics. ``inf`` -- no claim -- unless every term is finite with a
    negative relaxed rate and ``L_super`` is ``d^2 x d^2``.
    """
    n = int(L_super.shape[0])
    d = math.isqrt(n)
    if d * d != n or not (np.isfinite(epsilon) and epsilon > 0.0):
        return float("inf")
    sqrt_d = math.sqrt(d)
    in_cluster = np.zeros(n, dtype=bool)
    weights: list[float] = []  # W_C >= ||P_C||_{1->1}
    conditions: list[float] = []  # ||P_C||_2, the eigenvalue's condition number
    internal: list[float] = []  # multiples of eta for the cluster's own dynamics
    rates: list[float] = []
    for members, norm in clusters:
        in_cluster[members] = True
        weights.append(sqrt_d * float(norm))
        conditions.append(float(norm))
        internal.append(2.0)
        rates.append(float(np.max(eigvals[members].real)))
    for j in np.flatnonzero(np.asarray(nonzero, dtype=bool) & ~in_cluster):
        condition = math.sqrt(float(factors[j]))
        schatten_2 = sqrt_d * condition
        trace_norm = _trace_norm_factor(left_vectors[:, j], right_vectors[:, j], d)
        # ``C_j <= sqrt(d) sqrt(K_j)`` in exact arithmetic. ``min`` keeps the
        # proven Schatten-2 weight where rounding or a non-finite value says
        # otherwise (a NaN comparison is false).
        weights.append(trace_norm if trace_norm < schatten_2 else schatten_2)
        conditions.append(condition)
        internal.append(0.0)
        rates.append(float(eigvals[j].real))
    weight = np.asarray(weights, dtype=float)
    condition_number = np.asarray(conditions, dtype=float)
    if (
        weight.size == 0
        or not np.all(np.isfinite(weight))
        or not np.all(np.isfinite(condition_number))
        or not np.all(weight > 0.0)
    ):
        return float("inf")
    eps_mach = float(np.finfo(float).eps)
    eta = ZERO_MODE_EPS_FACTOR * eps_mach * rate_scale(L_super)
    rate = np.asarray(rates, dtype=float) + eta * (
        condition_number + np.asarray(internal, dtype=float)
    )
    if not np.all(rate < 0.0):
        return float("inf")
    return _first_time_below(np.log(weight), rate, -math.log(epsilon))


def _trace_norm_factor(left: np.ndarray, right: np.ndarray, d: int) -> float:
    """Zhou's ``C_j = ||rho_j||_1 ||sigma_j||_op`` for one simple eigenvalue.

    ``rho_j`` and ``sigma_j`` are the ``d x d`` matrices of the right and left
    eigenvectors, and the product is divided by ``|<l_j, r_j>|`` for the
    duality normalisation ``tr(sigma_j^H rho_j) = 1`` (paper Eq. 12). Both
    norms are invariant under transposition, so the value does not depend on
    the vectorisation convention (row- or column-stacking). ``inf`` when the
    overlap vanishes or a singular value is not finite: the caller then keeps
    the Schatten-2 weight, or makes no claim.
    """
    overlap = abs(complex(np.vdot(left, right)))
    if not (math.isfinite(overlap) and overlap > 0.0):
        return float("inf")
    try:
        rho = np.linalg.svd(np.reshape(right, (d, d)), compute_uv=False)
        sigma = np.linalg.svd(np.reshape(left, (d, d)), compute_uv=False)
    except np.linalg.LinAlgError:
        return float("inf")
    value = float(np.sum(rho)) * float(sigma[0]) / overlap
    return value if math.isfinite(value) else float("inf")


def _first_time_below(log_weight: np.ndarray, rate: np.ndarray, offset: float) -> float:
    """Smallest ``t >= 0`` with ``offset + log(sum_k e^{log_weight_k + rate_k t}) <= 0``.

    The left side decreases strictly (every ``rate_k < 0``). Bisection keeps the
    upper end on the satisfied side, so the returned time satisfies the
    inequality as evaluated, never just short of it.
    """

    def excess(t: float) -> float:
        z = log_weight + rate * t
        top = float(np.max(z))
        return offset + top + math.log(float(np.sum(np.exp(z - top))))

    if excess(0.0) <= 0.0:
        return 0.0
    # Every term decays at least as fast as the slowest, so this end satisfies
    # the inequality up to rounding; widen it a few ulps if rounding disagrees.
    slowest = float(np.min(-rate))
    hi = (excess(0.0) / slowest) if slowest > 0.0 else math.inf
    for _ in range(8):
        if not math.isfinite(hi) or excess(hi) <= 0.0:
            break
        hi *= 1.0 + 4.0 * float(np.finfo(float).eps)
    if not math.isfinite(hi) or excess(hi) > 0.0:
        return float("inf")
    lo = 0.0
    # Halving reaches adjacent doubles long before the cap (exponent range).
    for _ in range(4096):
        mid = 0.5 * (lo + hi)
        if not lo < mid < hi:
            break
        if excess(mid) <= 0.0:
            hi = mid
        else:
            lo = mid
    return hi


def rescale_mixing_time_predictor(
    result: ZhouPredictorResult, eps: float | None = None
) -> float:
    """Return the predictor ``mixing_time_predictor``, optionally rescaled to ``eps``.

    The value is the Zhou-type predictor, which is **not** an upper bound on
    the mixing time (see the module docstring). The proven bound
    ``mixing_time_upper_numerical`` has no closed-form rescaling -- recompute
    it with :func:`compute_zhou_predictor`.

    Allows reusing one predictor across multiple accuracy targets without
    re-diagonalising. Uses the stored gap to apply the analytic correction

        t_pred(eps_new) = t_pred(eps_old) + log(eps_old / eps_new) / Delta

    Requires the result to carry a positive ``gap`` (which the regular
    :func:`compute_zhou_predictor` always sets); raises :class:`ValueError`
    if the predictor did not converge.
    """
    if eps is None or eps == result.epsilon:
        return result.mixing_time_predictor
    if not result.converged or not np.isfinite(result.gap) or result.gap <= 0.0:
        raise ValueError("Cannot rescale: predictor did not converge with a finite, positive gap")
    return float(result.mixing_time_predictor + np.log(result.epsilon / eps) / result.gap)


def mixing_time_upper_bound(result: ZhouPredictorResult, eps: float | None = None) -> float:
    """Deprecated alias of :func:`rescale_mixing_time_predictor` (same value).

    The name promised an upper bound; the value is the Zhou-type predictor,
    which is none (finding 2026-12-04, issue #203). Calling it warns. For a
    proven upper bound read ``ZhouPredictorResult.mixing_time_upper_numerical``.
    """
    warnings.warn(
        "mixing_time_upper_bound() is deprecated: it returns a predictor, not "
        "an upper bound. Use rescale_mixing_time_predictor() (same value), or "
        "ZhouPredictorResult.mixing_time_upper_numerical for a proven upper bound.",
        DeprecationWarning,
        stacklevel=2,
    )
    return rescale_mixing_time_predictor(result, eps)


__all__ = [
    "CLAIM_REFERENCE",
    "CLAIM_STATUS",
    "compute_zhou_predictor",
    "mixing_time_upper_bound",
    "rescale_mixing_time_predictor",
]
