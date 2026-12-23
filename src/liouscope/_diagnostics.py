"""Top-level :func:`diagnose` orchestrator."""

from __future__ import annotations

import numpy as np

from ._classify import classify_mechanism
from ._types import DiagnosticReport, MpembaResult
from .core.lindblad import steady_state
from .diagnostics.lep import compute_lep_layer
from .diagnostics.mpemba import compute_mpemba_layer
from .diagnostics.nonnormality import compute_nonnormality_layer
from .diagnostics.relaxation import compute_relaxation_layer
from .diagnostics.resolvent import compute_resolvent_layer
from .diagnostics.spectral import compute_spectral_layer
from .diagnostics.transient import compute_transient_layer
from .diagnostics.uncertainty import compute_uncertainty_layer
from .ensemble import EnsembleEvidence, reject_legacy_ensemble_confirmation
from .io.manifest import build_manifest, compute_input_hash
from .io.seed import RNGLike, SeedLike, derive_seed
from .numerics.linalg import require_finite_square_2d
from .numerics.scale import resolved_gap_or_gapless

_VALID_SOLVER_PATHS = {"dense", "sparse_arpack"}


def _validate_solver_path(solver_path: str) -> None:
    """Fail closed until non-dense orchestrator paths are genuinely wired.

    ``solver_path`` is part of the public governance/manifest surface, so a
    caller must never be allowed to request one execution path while receiving a
    different one silently. Today the top-level pipeline is dense-only; the
    low-level ``liouscope.sparse`` helpers exist but are not integrated into
    :func:`diagnose` yet.
    """
    if solver_path not in _VALID_SOLVER_PATHS:
        allowed = ", ".join(sorted(_VALID_SOLVER_PATHS))
        raise ValueError(f"solver_path must be one of {{{allowed}}}, got {solver_path!r}")
    if solver_path == "sparse_arpack":
        raise NotImplementedError(
            "solver_path='sparse_arpack' is reserved: diagnose() currently runs the "
            "dense pipeline only. Use liouscope.sparse low-level helpers directly "
            "or keep solver_path='dense' until the sparse orchestrator path is wired."
        )


def diagnose(
    L_super: np.ndarray,
    *,
    rho_initial: np.ndarray | None = None,
    rho_steady_state: np.ndarray | None = None,
    t_grid: np.ndarray | None = None,
    include_mpemba: bool = True,
    bootstrap_B: int = 200,
    seed: int | None = None,
    rng: RNGLike | SeedLike | None = None,
    solver_path: str = "dense",
    ensemble_evidence: EnsembleEvidence | None = None,
    ensemble_confirmation: bool | None = None,
) -> DiagnosticReport:
    """Run the full six-layer multi-diagnostic pipeline on a Liouvillian.

    Parameters
    ----------
    L_super
        ``d^2 x d^2`` column-stacking superoperator.
    rho_initial
        Optional initial state. Defaults to maximally-mixed.
    rho_steady_state
        Optional pre-computed steady state.
    t_grid
        Time grid for the relaxation layer. When omitted the window is derived
        from the system's own slowest relaxation time — ``[0, 10 / Delta]``
        with ``Delta`` the D1 gap, sampled uniformly at 80 points (see
        :func:`liouscope.diagnostics.relaxation.default_relaxation_grid`). The
        default is therefore invariant under a pure change of rate units
        ``L -> cL``; an absolute default would make every fitted rate, the AICc
        model choice and the reported A-class depend on the caller's unit of
        time. When the spectrum is spread too widely for one uniform grid to
        resolve both ends (beyond roughly eightfold), the window becomes
        two-scale and the residual model switches from AR(1) to CAR(1) with it.
        Which window was used is recorded on
        ``report.relaxation.t_grid_source`` (``"caller"`` / ``"gap_scaled"`` /
        ``"gap_scaled_multiscale"`` / ``"legacy_fixed"``), ``.t_grid_span``,
        ``.t_grid`` and ``.residual_model``.
    include_mpemba
        Compute D19/D20.
    bootstrap_B
        Number of parametric bootstrap resamples.
    seed
        Legacy PRNG seed for any stochastic step (jackknife, bootstrap, Haar).
        Defaults to 42 when neither ``seed`` nor ``rng`` is given. Mutually
        exclusive with ``rng``.
    rng
        SPEC 7 random-state keyword (int, ``SeedSequence``, ``Generator`` or
        ``BitGenerator``). Normalised to a derived integer seed via
        :func:`liouscope.io.seed.derive_seed`; the derived value is what the
        run manifest records, so manifest-based reproduction is preserved.
        Mutually exclusive with ``seed``.
    solver_path
        ``"dense"`` (default). ``"sparse_arpack"`` is a reserved manifest value
        and currently raises ``NotImplementedError`` rather than silently running
        the dense path.
    ensemble_evidence
        Immutable, schema-validated evidence for a reference-family Mpemba
        comparison. The A11 insufficient-evidence floor is suppressed only when
        its gate status is ``PASS`` with reason
        ``ENSEMBLE_MPEMBA_CONFIRMED``. The canonical evidence digest is included
        in the reproducibility hash and the full payload is stored in
        ``DiagnosticReport.extras``.
    ensemble_confirmation
        Deprecated compatibility trap. ``False``/``None`` are accepted as no-op;
        ``True`` raises because a bare caller assertion is not ensemble evidence.

    Returns
    -------
    DiagnosticReport
        A fully-populated frozen report with governance metadata.
    """
    reject_legacy_ensemble_confirmation(ensemble_confirmation)
    # SPEC 7 phase (a): normalise rng/seed to the single integer the manifest
    # records; seed-only and no-arg calls are byte-identical to before.
    resolved_seed = derive_seed(rng, seed, default=42)
    _validate_solver_path(solver_path)
    # Fail-closed boundary guard: reject non-finite / non-square operators here
    # with a structured, argument-named error instead of letting NaN/inf flow
    # into scipy.linalg.expm / svd and surface as an opaque LAPACK message.
    L_super = require_finite_square_2d(L_super, name="L_super")
    n2 = L_super.shape[0]
    d = int(round(np.sqrt(n2)))
    if d * d != n2:
        raise ValueError(f"L_super must have square-d dimension, got {n2}")

    if rho_initial is not None:
        rho_initial = require_finite_square_2d(rho_initial, name="rho_initial")
        if rho_initial.shape != (d, d):
            raise ValueError(
                f"rho_initial shape {rho_initial.shape} != ({d}, {d})"
            )
    if rho_steady_state is not None:
        rho_steady_state = require_finite_square_2d(
            rho_steady_state, name="rho_steady_state"
        )
        if rho_steady_state.shape != (d, d):
            raise ValueError(
                f"rho_steady_state shape {rho_steady_state.shape} != ({d}, {d})"
            )

    if t_grid is not None:
        # Same fail-closed boundary as L_super/rho_*: a NaN (or negative /
        # unordered) time grid propagates through expm(L t) into the fit
        # curves and still yields a finite, confident-looking beta_D --
        # corrupted input must be rejected here, not laundered into a rate.
        t_grid = np.asarray(t_grid, dtype=float)
        if t_grid.ndim != 1 or t_grid.size < 2:
            raise ValueError(
                f"t_grid must be a 1-D array with >= 2 points, got shape {t_grid.shape}"
            )
        if not np.all(np.isfinite(t_grid)):
            raise ValueError("t_grid contains non-finite entries")
        if t_grid[0] < 0.0:
            raise ValueError("t_grid must be non-negative (forward propagation only)")
        if not np.all(np.diff(t_grid) > 0.0):
            raise ValueError("t_grid must be strictly increasing")

    if rho_steady_state is None:
        rho_steady_state = steady_state(L_super)
    if rho_initial is None:
        rho_initial = np.eye(d, dtype=complex) / d

    spectral = compute_spectral_layer(L_super, rho_steady_state)
    # ROUND-23 REVIEW (PR #121). The certificate's verdict has to travel with
    # the spectrum it describes. ``spectral.eigenvalues`` were passed on
    # unconditionally, so on an applicable-but-unresolved certificate D16 was
    # published from exactly the candidate spectrum for which D1/D3/D4 had just
    # been withheld as NaN. Same predicate as the spectral layer uses for
    # D1/D3/D4 and ``has_complex_pairs``, so the whole run withholds on one
    # condition rather than on two.
    #
    # ``zero_mode_certificate`` is optional on ``SpectralResult`` (synthetic
    # callers construct one without it). No certificate is not an unresolved
    # certificate: it is the pre-#112 state, in which D16 was always reported.
    # Withholding there would be a refusal derived from nothing measured --
    # the same mistake in the opposite direction.
    _cert = spectral.zero_mode_certificate
    _spectrum_resolved = _cert is None or not (
        bool(_cert["applicable"]) and not bool(_cert["resolved"])
    )
    nonnorm = compute_nonnormality_layer(L_super)
    resolvent = compute_resolvent_layer(L_super)
    relaxation = compute_relaxation_layer(
        L_super,
        rho_initial=rho_initial,
        rho_steady_state=rho_steady_state,
        t_grid=t_grid,
        # D1 is already computed above; forwarding it keeps the DEFAULT
        # relaxation window tied to the system's own relaxation time instead of
        # an absolute one (see relaxation.default_relaxation_grid). Without
        # this, a pure change of rate units L -> cL moved beta_D by >20% and
        # changed the reported A-class, on identical physics.
        #
        # PR #193 x PR #197 (issue #101 addendum): an unresolved gap is the
        # gapless case, whatever its sign. A positive round-off gap (1e-18 ..
        # 1e-14) would otherwise set a window of horizon / gap ~ 1e15..1e19
        # time units and fit a "rate" of the same size; a negative one of the
        # same magnitude takes the legacy window. Same rule and same cutoff as
        # the transient layer and D17 below.
        gap=resolved_gap_or_gapless(spectral.gap, spectral.zero_cutoff),
        # ROUND-21 REVIEW (PR #127). The certified spectrum travels with the
        # gap: the fast decay scale and the resolution guard read
        # ``spectral.eigenvalues`` instead of re-solving ``L_super`` with a
        # bare ``np.linalg.eigvals``, which could repeat a primary-driver
        # failure the spectral layer had just repaired and, where it did not
        # fail, would read rates off a spectrum D1 was not certified on.
        # PR #154 review: the same certificate verdict gates the forwarding.
        # An unresolved candidate spectrum is not handed over, and the layer
        # is told so, so it neither re-solves nor names a missed mode from it.
        eigenvalues=spectral.eigenvalues if _spectrum_resolved else None,
        spectrum_resolved=_spectrum_resolved,
        bootstrap_B=bootstrap_B,
        seed=resolved_seed,
    )
    # The spectral layer's own resolution travels with the gap: a round-off
    # gap must not set the D14 time window or D15 (issue #101 addendum).
    transient = compute_transient_layer(
        L_super, spectral.gap, gap_resolution=spectral.zero_cutoff
    )
    lep = compute_lep_layer(
        L_super,
        spectral.eigenvalues,
        beta_D_linear=relaxation.beta_D_linear,
        gap=spectral.gap,
        rho_steady_state=rho_steady_state,
        seed=resolved_seed,
        spectral_resolved=_spectrum_resolved,
        # Same resolution as the transient layer above: D17 must not read a
        # round-off gap as a rate (PR #197, finding L197-NR-01).
        gap_resolution=spectral.zero_cutoff,
    )
    mpemba: MpembaResult | None = None
    if include_mpemba:
        mpemba = compute_mpemba_layer(
            L_super, rho_initial, rho_steady_state=rho_steady_state
        )

    classification = classify_mechanism(
        spectral=spectral,
        nonnorm=nonnorm,
        relaxation=relaxation,
        resolvent=resolvent,
        transient=transient,
        lep=lep,
        mpemba=mpemba,
        ensemble_evidence=ensemble_evidence,
    )
    uncertainty = compute_uncertainty_layer(
        relaxation,
        solver_residual=None,
        size_residual=None,
        bootstrap_B=bootstrap_B,
    )
    # The input hash must cover every output-affecting argument. Structured
    # ensemble evidence is bound by its canonical SHA-256, not by a trust boolean.
    hash_objects: list[object] = [
        L_super,
        rho_initial,
        rho_steady_state,
        t_grid,
        bootstrap_B,
        include_mpemba,
        solver_path,
    ]
    extras: dict[str, object] = {}
    if ensemble_evidence is not None:
        hash_objects.append(("ensemble_evidence_sha256", ensemble_evidence.sha256))
        extras["ensemble_evidence"] = ensemble_evidence.to_payload()
        extras["ensemble_evidence_sha256"] = ensemble_evidence.sha256
    input_hash = compute_input_hash(*hash_objects)
    governance = build_manifest(
        input_hash=input_hash,
        seed=resolved_seed,
        solver_path=solver_path,  # type: ignore[arg-type]
        tier=classification.tier,
    )
    return DiagnosticReport(
        spectral=spectral,
        nonnorm=nonnorm,
        relaxation=relaxation,
        resolvent=resolvent,
        transient=transient,
        lep=lep,
        uncertainty=uncertainty,
        classification=classification,
        governance=governance,
        mpemba=mpemba,
        extras=extras,
    )


__all__ = ["diagnose"]
