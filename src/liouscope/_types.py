"""Frozen result dataclasses for the LiouScope public API.

All result containers are frozen dataclasses with keyword-only construction.
The top-level :class:`DiagnosticReport` is what `diagnose()` returns.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from ._consts import DIAGNOSTIC_SCHEMA_VERSION, TAXONOMY_VERSION

# issue #70 A5: "EXCLUDED" was removed. A single-pass maximum-evidence
# classifier reports the best-fit A-class with its support and never emits a
# genuine active-rejection verdict, so the value was permanently unreachable
# through ``diagnose()`` (advertised a capability the pipeline lacks). Active
# exclusion requires a per-hypothesis scoring mode (deferred). See CHANGELOG.
Verdict = Literal["CONFIRMED", "CANDIDATE", "NOT_EXCLUDED", "UNDEFINED"]
Tier = Literal["PUBLICATION_GRADE", "CONFIRMATION", "EXPLORATION"]
QualityLabel = Literal["stable", "moderate", "exploratory"]
SolverPath = Literal["dense", "sparse_arpack"]


@dataclass(frozen=True, slots=True, kw_only=True)
class SpectralResult:
    """Spectral layer S: D1, D2, D2b, D3, D4."""

    gap: float                  # D1 Delta
    gns_gap: float              # D2 Delta_s (Mori-Shirai 2023)
    kms_gap: float              # D2b (Fagnola 2025)
    oscillating_gap: float      # D3 min |Im(lambda)| over complex pairs
    spectral_spread: float      # D4 max|Re| minus min|Re| (non-zero modes)
    eigenvalues: np.ndarray     # full sigma(L) sorted by real part
    steady_state: np.ndarray    # rho_ss matrix, d x d
    has_complex_pairs: bool | None
    """D3 oscillating-pair signal -- ``None`` when it is UNAVAILABLE.

    A bool has no NaN, so the library's unavailable sentinel is ``None`` here.
    It is set when the zero-mode certificate is applicable but uncertified:
    the flag is derived from the same candidate spectrum that D1/D3/D4 are
    withheld from, and ``False`` would be a claim ("no oscillating modes")
    rather than an absence of one.

    ``classification`` maps ``None`` to NaN in the evidence dict, where
    ``_strip_unavailable`` removes it and the A8 rung consequently does not
    hold -- the established route for an unavailable measurement.
    """
    # Issue #112. Structural check that the computed spectrum contains the zero
    # mode that vec(I)^H L = 0 guarantees for a trace-preserving generator, plus
    # which LAPACK route produced the accepted spectrum.
    #
    # LOAD-BEARING, not report-only (round-17 review, PR #121; the wording here
    # said the opposite and contradicted both the code and the changelog).
    # Three effects:
    #   * ``classify_mechanism`` reads it and derives the
    #     ``spectral_resolved`` evidence key from it;
    #   * ``_apply_spectral_certificate_floor`` then caps BOTH the reported
    #     verdict (-> UNDEFINED) and the tier (-> EXPLORATION) whenever an
    #     applicable certificate is unresolved -- a fail-closed contract, not a
    #     note in the margin;
    #   * D1 is withheld as NaN for an applicable-but-unresolved certificate,
    #     and D1/D3/D4 filter on the tolerance it carries
    #     (``zero_tolerance``, issue #113 second axis).
    # Optional with a default so the run-manifest contract is unchanged
    # (additive field).
    zero_mode_certificate: dict[str, object] | None = None
    # Issue #117, AUDIT ONLY -- the deliberate opposite of the field above.
    # Eigenvalue-conditioning evidence for the stationary mode: the reciprocal
    # condition number of the zero set, the residuals, and the first-order
    # forward-error estimates those imply. NOTHING reads it: no filter, no gap,
    # no verdict, no tier. It exists because a backward error does not bound a
    # forward eigenvalue displacement for a NON-NORMAL generator (measured on
    # the PR #127 fixture: 1.4e-14 defect, 1.0e-7 displacement), so a reader of
    # a report otherwise cannot tell a failed eigensolve from a correctly
    # located eigenvalue of an approximately trace-preserving operator.
    #
    # Deliberately NOT promoted to a gate in this change: on the canonical
    # stiff #112 network the conditioning of the WRONG spectrum is benign
    # (measured s = 0.29 for the spurious stationary mode it selects, 0.040 at
    # worst over that spectrum -- condition numbers between 1 and 25), so
    # conditioning cannot replace the structural certificate, and no case is yet
    # known in which the certificate certifies while conditioning would have
    # withheld. The separate ``0.707`` figure quoted in the changelog is the
    # worst case over the sixteen PHYSICAL GKSL generators, a different
    # measurement. See ``numerics.conditioning`` and issue #117 step 4.
    # Optional with a default so the run-manifest contract is unchanged
    # (additive field).
    zero_mode_conditioning: dict[str, object] | None = None
    # Issue #101 addendum, follow-up to PR #196. The zero-mode cutoff that the
    # D1/D3/D4 filters of THIS result actually applied, as returned by
    # ``ZeroModeCertificate.zero_set_tolerance``: the certificate's applied
    # tolerance when the certificate is applicable, the radius-based proxy
    # ``ZERO_MODE_EPS_FACTOR * eps * max|lambda|`` when it is not. It is the
    # spectral layer's arithmetic resolution for an eigenvalue in either
    # state, and it scales with the rate unit.
    #
    # It differs from ``zero_mode_certificate["zero_tolerance"]`` exactly when
    # the certificate is inapplicable: that entry is the operator-norm band,
    # which the layer refuses to filter by. Consumers that need "what could
    # this spectrum resolve" read this field, so they cannot re-derive the
    # applicability branch differently from the layer (round-17 rule: one
    # decision, one site). NaN means no cutoff was recorded (a hand-built or
    # pre-existing result). Optional with a default (additive field).
    zero_cutoff: float = float("nan")


@dataclass(frozen=True, slots=True, kw_only=True)
class SteadyProjectorResult:
    """Asymptotic spectral (Riesz) projector of a Liouvillian — issue #103.

    Built from an ORDERED Schur decomposition plus a Sylvester solve, not from
    a single arbitrary null vector: for a degenerate stationary manifold the
    latter picks one basis vector of the kernel and silently misrepresents the
    asymptotic conditional expectation.

    ``semisimple`` is fail-closed. A defective zero/peripheral mode has no
    spectral projector onto a complementary invariant subspace in the sense
    used here, so downstream centred quantities must report NaN rather than a
    plausible-looking number. ``claim_status: pending``.
    """

    projector: np.ndarray       # P_inf on the vectorised space (order='F')
    rank: int                   # dim of the peripheral/asymptotic subspace
    semisimple: bool            # every peripheral mode diagonalisable
    peripheral_eigenvalues: np.ndarray
    tolerance: float            # |Re lambda| <= tolerance counts as peripheral
    separation: float           # gap to the fastest peripheral-excluded mode


@dataclass(frozen=True, slots=True, kw_only=True)
class CenteredTransientEstimate:
    """D14b: ``sup_t ||e^{tL} - P_inf||_2`` with grid audit metadata (#103).

    A finite time grid yields a LOWER BOUND. ``edge_maximizer`` records that
    the sampled maximum sat on the last grid point, i.e. the true peak may lie
    beyond the window. ``claim_status: pending``.
    """

    value: float
    projector_norm: float
    rank: int
    semisimple: bool
    t_min: float
    t_max: float
    n_points: int
    edge_maximizer: bool


@dataclass(frozen=True, slots=True, kw_only=True)
class OperationalTransientEstimate:
    """D14c: trace-norm amplification on the traceless-Hermitian subspace (#103).

    Evaluated over a finite, recorded family of PHYSICAL state differences
    (differences of density matrices), so the value is an explicit LOWER BOUND
    on the induced 1->1 norm, never a certified supremum. For a CPTP semigroup
    it must not exceed 1 within tolerance — that contractivity control is the
    diagnostic's own sanity check. ``claim_status: pending``.
    """

    value: float
    n_states: int
    seed: int
    t_min: float
    t_max: float
    n_points: int
    edge_maximizer: bool


@dataclass(frozen=True, slots=True, kw_only=True)
class KreissGridEstimate:
    """D10b: scale-relative Kreiss grid lower bound with audit metadata.

    Issue #101 slice A / 2026-08-05 re-audit: coarse-grid results must be
    labelled as estimates (lower bounds), not certified constants, and must
    record grid ranges/resolution, whether the maximiser sat on a grid edge,
    and refinement-convergence information. ``claim_status: pending``.
    """

    value: float                # refined grid lower bound (dimensionless)
    coarse_value: float         # pre-refinement grid lower bound
    edge_maximizer: bool        # coarse maximiser on a grid edge -> sup may lie outside
    refinement_delta: float     # (value - coarse_value) / value; convergence metadata
    sigma_rel_lo: float         # dimensionless sigma grid range (units of rate_scale)
    sigma_rel_hi: float
    omega_rel_max: float        # dimensionless omega grid half-span
    n_sigma: int
    n_omega: int
    rate_scale: float           # ||L||_F used to (de)dimensionalise the grid


@dataclass(frozen=True, slots=True, kw_only=True)
class NonNormalityResult:
    """Non-normality layer N: D8 (+D8b), D9, D10 (+D10b), D11.

    The scale-relative D8b/D10b fields (issue #101 slice A) are additive and
    defaulted to NaN/False so older callers and serialised results stay valid;
    they are ``claim_status: pending`` and advisory-only (no classifier branch
    consumes them).
    """

    henrici_eta: float          # D8 (rate-dimensioned, legacy)
    petermann_max: float        # D9 max K_j
    petermann_factors: np.ndarray
    kreiss: float               # D10 (legacy absolute-grid lower bound)
    bohr_ap_length: float       # D11 Bohr AP depth (int-valued; NaN = withheld, round-16)
    bohr_ap_pauli_bound: float
    henrici_relative: float = float("nan")   # D8b eta_N / ||L||_F in [0, 1]
    kreiss_scaled: float = float("nan")      # D10b scale-relative grid lower bound
    kreiss_scaled_edge_maximizer: bool = False
    kreiss_scaled_refinement_delta: float = float("nan")


@dataclass(frozen=True, slots=True, kw_only=True)
class FitResult:
    """Single-model fit summary for an entry of the M-hierarchy."""

    model: str                  # "M0", "M1", "M2", "M3a", "M3b"
    params: np.ndarray
    log_likelihood: float
    aicc: float
    n_eff: float
    residual_ar1_rho: float
    success: bool
    # Which residual model the GLS layer actually used, and hence what
    # ``residual_ar1_rho`` and ``n_eff`` mean:
    #   NaN    -- discrete AR(1) on a uniform grid; ``residual_ar1_rho`` is the
    #             fitted lag-1 correlation, ``n_eff`` the Geyer IPS estimate.
    #   finite -- continuous-time CAR(1) on a NON-uniform grid; the whitening
    #             used ``exp(-theta dt_k)`` per step, ``residual_ar1_rho`` is
    #             that correlation at the mean step (reported for continuity
    #             only), and ``n_eff`` is the exact CAR(1) value
    #             ``n^2 / sum_jk exp(-theta |t_j - t_k|)``.
    # Additive + defaulted, so older callers and serialised fits stay valid.
    residual_theta_car1: float = float("nan")
    likelihood_degenerate: bool = False
    #: True when the fit is a valid model-selection candidate -- its log-space
    #: likelihood and AICc are finite -- but the positive MLE residual scale is
    #: not representable as float64, so the parametric bootstrap and therefore
    #: the confidence interval were withheld (issue #135, PR #147 round-2
    #: review). Without this field the persisted report showed only
    #: ``bca_ci_beta = (nan, nan)``, which is the same value ANY bootstrap or
    #: jackknife failure produces: once the warning stream is gone, the reason
    #: the interval is missing was unrecoverable from the artefact.
    scale_unavailable: bool = False
    #: False when the fit converged but its parameters are not identified by
    #: the data (PR #127, option B; today only M2 is checked: a rate outside
    #: the window the grid resolves, or a singular column-equilibrated
    #: Jacobian). Such a fit has ``aicc = inf`` and is excluded from every
    #: branch of model selection; it stays in the report so the reader sees
    #: that it was tried and why it was refused (``identification_reason``).
    identifiable: bool = True
    identification_reason: str = ""
    #: AICc the fit WOULD have had if it had not been refused (``nan`` for a
    #: fit that is identifiable or did not converge). ``_select_model`` reads
    #: it to tell whether the refusal changed the selection; if it did, the
    #: result is INDETERMINATE instead of the next-best model (review finding
    #: P1-1 of PR #127, option B5 of the 2026-11-07 decision dossier).
    refused_aicc: float = float("nan")


@dataclass(frozen=True, slots=True, kw_only=True)
class RelaxationResult:
    """Relaxation layer R: D5-D7b plus M0..M3b winner."""

    von_neumann_entropy: float            # D5 final
    relative_entropy_curve: np.ndarray    # D6 trajectory
    fidelity_curve: np.ndarray            # D7 trajectory
    entanglement_asymmetry: float | None  # D7b
    fits: dict[str, FitResult]
    aicc_model: str                       # winning model
    beta_D: float                         # fitted exponential rate of best model
    # 95% bootstrap CI on beta_D. Despite the historical field name it is BCa
    # only when ``interval_method`` says so; on the default grid it is BC.
    bca_ci_beta: tuple[float, float]
    # F-018 (LIOU-F-018): half trace-norm distance to rho_ss along the
    # trajectory, the observable relaxation metric alongside D5/D6/D7. Optional
    # and defaulted so the field is purely additive (older callers/serialised
    # reports remain valid).
    trace_distance_curve: np.ndarray | None = None
    # LIOU-#69: dominant rate of the LINEAR trace-distance curve. Unlike beta_D
    # (fit on relative entropy, which carries a metric multiplier m in {1, 2}),
    # this rate decays at the bare mode rate and is dimension-coherent with the
    # spectral gap Delta -- it is the rate the D17 gap-rate consistency check
    # uses. Additive + defaulted so older callers / serialised reports stay valid.
    beta_D_linear: float = float("nan")
    linear_fit_model: str = "none"
    # Provenance of the time grid the whole layer was fitted on. Every fitted
    # quantity above is conditional on that window, so recording HOW it was
    # chosen is part of the audit trail rather than a convenience:
    #   "caller"       -- the caller supplied t_grid explicitly
    #   "gap_scaled"   -- default window [0, HORIZON / Delta], rate-unit invariant
    #   "legacy_fixed" -- no usable decay scale (Delta <= 0); absolute fallback
    # Additive + defaulted, so older callers and serialised reports stay valid.
    t_grid_source: str = "caller"
    t_grid_span: float = float("nan")
    # The grid ITSELF, not merely its span. The three curves above are y-values
    # sampled on it, and a span alone does not identify the sampling: [0, 1, 10]
    # and [0, 9, 10] share a span of 10 while describing materially different
    # trajectories. Without this the exported report carries ordinates with no
    # abscissa, so a downstream consumer cannot re-fit, re-plot or audit the
    # rates it reports. Additive + defaulted like the fields above.
    t_grid: np.ndarray | None = None
    # How finely this grid samples the WORST-RESOLVED decaying mode, as samples
    # per e-folding: the minimum over all modes of ``1 / (r * blind_r)`` (see
    # ``relaxation._resolution_detail``). Despite the historical name this is
    # NOT always the fastest mode -- on a grid with three or more separated
    # timescales the least-resolved mode is typically an intermediate one that
    # falls between the coarse late samples. Below
    # ``relaxation.MIN_SAMPLES_PER_FAST_EFOLD`` that mode was stepped over
    # rather than measured, so the reported rates describe only the dynamics
    # the window resolves and an ``UnderResolvedTransientWarning`` is emitted.
    # ``inf`` when nothing decays; NaN when the spectral layer's zero-mode
    # certificate was applicable but unresolved, in which case no rate was
    # measured and nothing here is derived from the rejected candidate
    # spectrum (PR #154 review). The name is kept for compatibility; the
    # three fields below say WHICH mode and WHICH interval the number is about.
    samples_per_fast_efolding: float = float("nan")
    # Identity of the mode behind ``samples_per_fast_efolding`` (PR #127
    # round-21 review): its decay rate ``r``, the largest interval the grid
    # leaves unsampled while that mode still has amplitude, and the time at
    # which that interval starts (``0.0`` with ``t_grid[0] > 0`` means an
    # unsampled lead-in). These are exactly the values the warning quotes, so
    # the persisted report can name the missed component after the warning
    # stream is gone. NaN when nothing was measured, including the unresolved
    # spectrum case above. Additive + defaulted.
    worst_resolved_rate: float = float("nan")
    worst_resolved_blind_interval: float = float("nan")
    worst_resolved_blind_start: float = float("nan")
    # Residual model the reported M0..M3b hierarchy was ACTUALLY whitened
    # with -- read off the SUCCESSFUL fits, not off the grid (PR #127 review,
    # rounds 17 and 21):
    #   "ar1"                uniform grid, historical discrete AR(1);
    #   "ar1_unavailable"    uniform grid and no fit succeeded at all;
    #   "car1"               non-uniform grid, every successful fit whitened
    #                        with the continuous-time exp(-theta dt_k) per step;
    #   "car1_fallback_ar1"  non-uniform grid, but CAR(1) theta estimation
    #                        failed on every successful fit (degenerate
    #                        residuals), so ``fit_gls_ar1`` fell back to
    #                        discrete AR(1);
    #   "car1_mixed"         non-uniform grid, some successful fits CAR(1),
    #                        some fallen back -- one label cannot cover the
    #                        hierarchy;
    #   "car1_unavailable"   non-uniform grid and no fit succeeded at all.
    # A fit that returned ``success=False`` selected no residual model and
    # contributes to no label. The per-fit value is
    # ``FitResult.residual_theta_car1``. Additive + defaulted.
    residual_model: str = "ar1"
    # Issue #162: which propagation backend produced the trajectory the curves
    # above were computed from -- "dense_expm" (reference, materialised
    # expm(L t)) or "expm_action" (Al-Mohy & Higham exponential action).
    # Recorded so a backend switch is auditable, never silent. Defaulted to the
    # historical dense path so older callers / serialised results stay valid.
    trajectory_backend: str = "dense_expm"
    # Issue #162 acceptance: "positivity drift measured, not assumed". Physical
    # invariants of the propagated states, measured on every run (not only in
    # tests): max |tr(rho(t)) - 1|, max ||rho - rho^dag||_max and the smallest
    # eigenvalue of the Hermitian part along the trajectory. Audit measurements
    # only -- nothing is repaired. NaN for results that carry no trajectory.
    trajectory_max_trace_error: float = float("nan")
    # Issue #116: which estimator actually produced ``bca_ci_beta`` -- one of
    # ``liouscope._consts.INTERVAL_METHODS``:
    #   "BC"          acceleration a = 0, the bias-corrected percentile interval
    #                 (the default 80-point grid lands here);
    #   "BCa-delete1" acceleration from the leave-one-out jackknife (grids of
    #                 <= JACKKNIFE_MAX_GRID_POINTS points); Efron's iid
    #                 construction, not calibrated for the serially correlated
    #                 residuals this fit models;
    #   "unavailable" no finite interval: bootstrap failure, non-finite point
    #                 estimate, or a degenerate bootstrap distribution (#125).
    # Defaulted to "unreported" so pre-#116 constructor calls and deserialised
    # reports stay valid -- for them the estimator genuinely was not recorded,
    # and guessing one would be the very defect this field removes.
    interval_method: str = "unreported"
    trajectory_max_hermiticity_defect: float = float("nan")
    trajectory_min_eigenvalue: float = float("nan")


@dataclass(frozen=True, slots=True, kw_only=True)
class ResolventResult:
    """Resolvent layer: D11b, D12, D13 (+ scale-relative variants).

    The scale-relative fields (issue #101 slice A) are additive and defaulted
    to NaN so older callers/serialised results stay valid; they are
    ``claim_status: pending`` and advisory-only. ``rate_scale == 0`` (zero
    operator) leaves all of them NaN by documented semantics.
    """

    resolvent_peak: float                 # D11b (legacy absolute sigma)
    ridge_fwhm: float                     # D12 (legacy)
    pseudospectral_radius: float          # D13 eps-pseudospectrum radius (legacy)
    pseudospec_eps: float
    rate_scale: float = float("nan")               # ||L||_F shared scale
    sigma_rel: float = float("nan")                # dimensionless D11b offset
    resolvent_peak_scaled: float = float("nan")    # rate_scale * peak (dimensionless)
    ridge_fwhm_rel: float = float("nan")           # fwhm / rate_scale
    pseudospec_eps_rel: float = float("nan")       # eps_abs = eps_rel * rate_scale
    pseudospectral_radius_rel: float = float("nan")  # radius / rate_scale
    pseudospectral_abscissa: float = float("nan")    # max Re z in sigma_eps (rate-valued)
    pseudospectral_abscissa_rel: float = float("nan")  # abscissa / rate_scale


@dataclass(frozen=True, slots=True, kw_only=True)
class TransientResult:
    """Transient layer: D14, D15."""

    trans_amplitude_ratio: float          # D14 sup_t ||e^{tL}||_2 (UNSTRUCTURED HS)
    kappa_trans: float                    # D15 omega(L) / Delta
    numerical_abscissa: float             # omega(L)
    # Issue #103: D14 above is an unstructured Hilbert-Schmidt semigroup norm
    # over the full complex Liouville space. It carries the asymptotic
    # projector baseline (||P_inf||_2 = sqrt(d * Tr rho_ss^2) in [1, sqrt(d)])
    # and its extremiser need not be Hermitian, traceless or a difference of
    # physical states. The fields below separate those two confounds. Additive
    # and defaulted so synthetic callers stay valid; ``claim_status: pending``,
    # no classifier consumption until calibration (#102).
    trans_amplitude_centered: float = float("nan")      # D14b sup_t ||e^{tL} - P_inf||_2
    trans_amplitude_decaying: float = float("nan")      # D14d sup_t ||e^{tL}|_decay||_2
    steady_projector_norm: float = float("nan")         # ||P_inf||_2 (the removed baseline)
    steady_projector_rank: int = -1                     # dim of the asymptotic subspace
    steady_projector_semisimple: bool = False           # False => D14b is NaN (fail-closed)
    trans_amplitude_operational: float = float("nan")   # D14c trace-norm LOWER BOUND
    transient_seed: int = -1                            # D14c sampling seed (manifest-relevant)


@dataclass(frozen=True, slots=True, kw_only=True)
class LepResult:
    """LEP layer: D16, D17, D18.

    Note: conjugate-pair LEP candidates are INCLUDED (FIX-3, anchor I).
    """

    lep_proximity: float                  # D16 min pair separation (NaN = withheld)
    gap_rate_consistency: float           # D17 |beta_D_linear - Delta| / Delta
    initial_state_sensitivity: float      # D18 std over Haar ensemble
    # ROUND-23 REVIEW (PR #121). ``None`` where D16 is withheld, in parity with
    # ``SpectralResult.has_complex_pairs``. An integer count cannot express
    # "not counted": 0 is a measured absence of close pairs, and the count is
    # persisted as audit metadata.
    lep_candidate_count: int | None
    # LIOU-#69: the LINEAR-metric rate actually fed to D17 (dimension-coherent
    # with the gap). Additive + defaulted so synthetic callers stay valid.
    beta_D_linear: float = float("nan")
    # Issue #178: D18 may use the block exponential action for larger systems.
    # Defaulted to the historical dense path for backward-compatible synthetic
    # callers and older serialised results.
    initial_state_backend: str = "dense_expm"


@dataclass(frozen=True, slots=True, kw_only=True)
class MpembaResult:
    """Mpemba layer: D19, D20."""

    overlap_c1: float                     # D19 slowest-mode overlap
    is_mpemba_candidate: bool
    expansion_alpha: float                # D20 Phi_n scaling exponent
    trivial_overlap: bool = False         # symmetry-protected zero overlap (not Mpemba)


@dataclass(frozen=True, slots=True, kw_only=True)
class UncertaintyResult:
    """Uncertainty layer U: U0, U1, U2."""

    fit_uncertainty: float                # U0
    solver_uncertainty: float             # U1
    size_uncertainty: float | None        # U2 (None for single-N)
    bootstrap_B: int


@dataclass(frozen=True, slots=True, kw_only=True)
class ClassificationResult:
    """Classification layer C: A-class plus F-family plus verdict.

    Anchor L: ``taxonomy_version`` and ``schema_version`` are stamped here.
    """

    a_class: str                          # "A1" .. "A12"
    f_family: str                         # "F1" .. "F5" or "none"
    verdict: Verdict
    tier: Tier
    confidence: float                     # 0..1 — HEURISTIC support score, not
    #                                       a posterior probability (issue #102)
    evidence: dict[str, float]
    # Issue #102 option 1 ("rename"): ``support_score`` is the honestly-named
    # field for the SAME deterministic, rule-based ordinal value as
    # ``confidence``. Semantics are explicitly NON-probabilistic: the value
    # ranks rule strength (0.20 < 0.50 < 0.70 < 0.85 < 0.95) and carries no
    # calibration evidence — do not read it as P(label is right). ``confidence``
    # is retained as a legacy alias for serialised-report and API compatibility;
    # a calibrated replacement (option 2) stays gated on the preregistered
    # validation design in issue #102. Additive + defaulted (NaN) so results
    # serialised by older versions stay valid; ``classify_mechanism`` always
    # populates it, and the two fields are pinned equal in tests.
    support_score: float = float("nan")  # defaults to ``confidence``; see __post_init__
    # Issue #102: every hypothesis that fired, in priority order, each flagged
    # ``shadowed`` when a higher rung already won. The dominant class above is a
    # convenience projection; without this the branch chain silently erases
    # concurrently supported mechanisms. Report only — no verdict consumes it.
    triggered_hypotheses: tuple[dict[str, object], ...] = ()
    # Issue #102: hypothesis-wise evidence matrix over the FULL A1-A12 taxonomy
    # (decision rungs + A12 fallback + schema-reserved A6/A7/A9). Each entry
    # records supporting measurements, counterevidence, missing required
    # evidence, an explicit claim floor and the ordinal support score — see
    # ``hypothesis_evidence_matrix``. Report only — no decision consumes it.
    hypothesis_matrix: tuple[dict[str, object], ...] = ()
    taxonomy_version: str = TAXONOMY_VERSION
    schema_version: str = DIAGNOSTIC_SCHEMA_VERSION

    def __post_init__(self) -> None:
        """Keep the ``support_score`` / ``confidence`` alias contract exact.

        An older caller — or a result reconstructed from a serialised report
        predating the field — supplies only ``confidence``. Leaving
        ``support_score`` at its ``NaN`` sentinel would break the documented
        promise that the two names carry the same value, precisely on the
        backward-compatible path: code migrated to the new field would lose the
        score for legacy results, and an export would emit a non-finite tag
        where an ordinal value was promised.

        An explicitly supplied ``support_score`` that DISAGREES with
        ``confidence`` is rejected rather than kept or silently overwritten:
        the two names are documented aliases of one value, so a report
        carrying ``confidence=0.7`` next to ``support_score=0.2`` would hand
        different scores to consumers depending on which name they read — a
        contradiction, not a datum. If the fields ever legitimately diverge
        (a CALIBRATED score, issue #102 option 2), that is a semantic change
        that must ship with its own contract, not leak in through mismatched
        constructor arguments.
        """
        if math.isnan(self.support_score):
            object.__setattr__(self, "support_score", self.confidence)
        elif self.support_score != self.confidence:
            raise ValueError(
                "support_score and confidence are documented aliases of one "
                f"value; got support_score={self.support_score!r} vs "
                f"confidence={self.confidence!r}. Supply only confidence (the "
                "alias inherits it), or supply equal values."
            )


@dataclass(frozen=True, slots=True, kw_only=True)
class GovernanceMetadata:
    """Governance layer G: SHA-256 run-id and reproducibility info."""

    run_id: str
    framework_version: str
    python_version: str
    platform: str
    numpy_version: str
    scipy_version: str
    seed: int
    solver_path: SolverPath
    quality_label: QualityLabel
    timestamp: str
    input_hash: str


@dataclass(frozen=True, slots=True, kw_only=True)
class DiagnosticReport:
    """Top-level report produced by :func:`liouscope.diagnose`."""

    spectral: SpectralResult
    nonnorm: NonNormalityResult
    relaxation: RelaxationResult
    resolvent: ResolventResult
    transient: TransientResult
    lep: LepResult
    uncertainty: UncertaintyResult
    classification: ClassificationResult
    governance: GovernanceMetadata
    mpemba: MpembaResult | None = None
    extras: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True, kw_only=True)
class ZhouPredictorResult:
    """v0.2.1 post-submission Zhou universal mixing-time predictor (D24).

    Times refer to the trace norm ``||rho(t) - rho_inf||_1 <= epsilon`` (twice
    the trace distance), with ``rho_inf`` the initial state's own stationary
    limit. On a degenerate stationary manifold (pure dephasing) that is not
    mixing towards one fixed state, which never happens there. What each time
    guarantees (finding 2026-12-04; proofs in the :mod:`liouscope._zhou`
    module docstring):

    * ``mixing_time_lower`` -- ``ln(1/epsilon)/gap``, a proven lower bound on
      the mixing time of every GKSL generator with this gap.
    * ``mixing_time_predictor`` -- ``ln(sqrt(K)/epsilon)/gap``, the Zhou-type
      predictor. **Not a bound**: two independent dephasing qubits (a normal
      generator, ``K = 1``) already mix later. Formerly ``mixing_time_upper``;
      that name remains as a deprecated read-only alias that returns the same
      value and emits a :class:`DeprecationWarning`.
    * ``mixing_time_upper_numerical`` -- a proven upper bound from D9's
      spectral-projector norms, ``inf`` where its premise fails (a decaying
      cluster that is not semisimple at the arithmetic's resolution, a
      caller-supplied ``petermann_factor``, an unconverged record). The default
      keeps records built before the field existed claim-free. The inequality
      is proven; the value is evaluated in floating point with a first-order
      allowance for eigenvalue error and is not enclosed by interval
      arithmetic. Hence "numerical": among D24's bound field names,
      "certified" is kept for interval enclosures.

    ``stationary_unique`` names the reading (issue #203): ``True`` -- one
    stationary state, the times are the usual mixing time towards it;
    ``False`` -- a degenerate stationary manifold, the times refer to each
    initial state's own limit; ``None`` -- not determined (no spectrum was
    read, the record is unconverged, or the operator has no zero mode). The
    count is the audited zero set's, at the arithmetic's resolution.
    """

    mixing_time_lower: float
    mixing_time_predictor: float
    epsilon: float
    converged: bool
    gap: float = float("nan")
    petermann_factor: float = float("nan")
    mixing_time_upper_numerical: float = float("inf")
    stationary_unique: bool | None = None

    @property
    def mixing_time_upper(self) -> float:
        """Deprecated alias of :attr:`mixing_time_predictor` (same value).

        The old name read as an upper bound, which the predictor is not
        (finding 2026-12-04). Reading it warns; it is not a constructor
        keyword. For a proven upper bound use
        :attr:`mixing_time_upper_numerical`.
        """
        warnings.warn(
            "ZhouPredictorResult.mixing_time_upper is deprecated: it is a "
            "predictor, not an upper bound. Use mixing_time_predictor (same "
            "value), or mixing_time_upper_numerical for a proven upper bound.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.mixing_time_predictor
