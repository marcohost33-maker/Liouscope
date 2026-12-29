# Changelog

All notable changes to LiouScope are documented in this file. The format is based
on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **Exclusion certificates for relaxation curves** (opt-in, `claim_status:
  pending`). `diagnose()`, the classifier, the manifest and all existing numbers
  are unchanged.
  - `fitting.assess_nonnegative_mixture`: proves that no non-negative exponential
    mixture (any number of terms, plus a constant) lies within the stated error
    bounds, or returns an explicit mixture that does, or says `UNRESOLVED`. The
    evidence is a separating integer vector, proposed by a linear program and
    accepted only by a checker in rational and outward-rounded decimal
    arithmetic. `error_inflation` is a proven lower bound on how much larger the
    error bars would have to be. Irregular grids are supported.
  - `fitting.assess_hankel_sign`: the sign of
    `(y0-y1)(y2-y3) - (y1-y2)^2` on equidistant samples. Positive excludes M0,
    M1, M3a and M3b, negative excludes M0, M1 and every non-negative mixture,
    both on one curve exclude the whole hierarchy; each statement includes an
    arbitrary constant offset. With exactly equal time steps it holds for every
    parameter value. With steps that are equal only up to rounding the error
    bounds are widened, and `slope_limit` states up to which steepness M2, M3a and
    M3b are excluded.
  - Input that a double cannot hold exactly (integers beyond `2**53`, complex,
    `longdouble` with extra digits, masked arrays) is refused instead of rounded.
  - `numerics.detailed_balance`: `kms_chi_squared` must be a non-negative mixture for
    a KMS normal generator (thermal, own Hamiltonian allowed), `kms_overlap` for a KMS
    symmetric one (no Hamiltonian). `kms_normality_defect` and
    `kms_detailed_balance_defect` test a known generator for the two properties.
  - **What it shows about D6.** Relative entropy is non-linear in the state. A
    thermal two-level system with one relevant rate and no Hamiltonian has D6
    curves on which M0, M1, M2, M3a and M3b are all excluded at a relative
    error of `1e-8`. An `aicc_model` of M2 on that curve does not indicate two
    Liouvillian modes.
  - **Control family N6 for the F5 calibration (issue #101).**
    `benchmarks/issue101_reversible_negative_control.py` draws KMS symmetric
    generators with populations of order one. On 24 systems of the calibration split
    A10/F5 is assigned to 0 at rate factors up to 0.1, to 17 at 1 and to 22 from 10
    upwards, although no initial state was found that lags behind the gap. This is a
    measurement; no threshold is changed and no holdout system was evaluated. `D2b =
    D1` holds on the whole family but is no veto against F5: it also holds for biased
    hopping chains, whose lag grows with their length, and for the anchor suite's
    directional ladder. See
    `docs/explanation/f5-reversible-control-family.md`.
  - How-to: `docs/how-to/relaxation-shape-certificates.md`.
  - Two statements of the first version (#208, never released) are corrected: an
    excluded overlap was read as broken detailed balance, which is wrong for a thermal
    system with a Hamiltonian; and `D2b = D1` was suggested as a veto against F5.

### Changed
- **D24: the numerical upper bound uses Zhou's `C_j` for simple eigenvalues and
  pays for a cluster's internal dynamics (issue #203, points 3 and 4).**
  `mixing_time_upper_numerical` is unreleased (added in #201), so this changes
  no published value. `mixing_time_lower` and `mixing_time_predictor` are
  bit-identical.
  - **Sharper weight.** The bound is `sum_C W_C e^{Re(lambda_C) t} <= eps` for
    any `W_C >= ||P_C||_{1->1}`. For a simple eigenvalue the projector has rank
    one, `P_j[X] = rho_j tr(sigma_j^H X)`, and its induced trace norm is Zhou's
    per-mode factor `C_j = ||rho_j||_1 ||sigma_j||_op` (paper Eq. 12). It
    replaces `sqrt(d) sqrt(K_j)`, which it never exceeds. Repeated eigenvalues
    keep `sqrt(d) ||P_C||_2`: no closed form of the induced norm is known for
    rank two or more. Measured at `eps = 1e-3` (before -> after; lower bound in
    brackets): driven damped qubit 14.611 -> 13.940 [13.816], precessing damped
    qubit 15.895 -> 15.203 [13.816], random qutrit 4.074 -> 3.935 [3.286],
    random `d = 4` 2.849 -> 2.660 [2.127]. Dephasing and depolarizing qubits,
    whose decaying spectrum is clustered, are unchanged.
  - **Clusters with internal dynamics (cross-family review 2026-12-04, B8).**
    A cluster that is "semisimple at the arithmetic's resolution" may consist of
    distinct eigenvalues closer than the round-off band, coupled by up to
    `eta = 1e3 eps_mach ||L||_F`. Its propagator then grows like
    `(1 + c t) e^{Re(mu) t}`, which one projector norm does not bound. The
    cluster block `T11` of the Schur form gives
    `||e^{tL} P_C||_2 <= e^{(Re(mu) + ||T11 - mu I||_2) t} ||P_C||_2` without
    assuming diagonalisability, so a cluster's rate is now relaxed by
    `eta (||P_C||_2 + 2)` instead of `eta ||P_C||_2`: `eta` for the block and
    `eta` for the distance between the block's mean and the reported members.
    The previous allowance covered the coupling whenever `||P_C||_2 >= 1`
    (always) but not the second term. On well-scaled operators the change is of
    relative order `1e-13`; the closed-form anchors hold at `rel = 1e-9`.
  - **Evidence.** `tests/test_zhou.py`: `C_j` equals the induced norm of the
    explicitly built projector, is attained by a rank-one input and is
    invariant under the vectorisation convention; a closed-form anchor with
    simple eigenvalues (`2 x + 2 x^2 = eps`, `x = e^{-t/2}`); an adversarial
    see-saw search over pure states finds no state beyond `eps` at the bound
    on seven generators and does find one at the lower bound; a stiff operator
    whose cluster carries a coupling below the resolution, where the unrelaxed
    time is too early by the factor `1 + c t` and the reported one is not; a
    driven, damped qubit tuned through its exceptional point (12 detunings:
    the point itself and `1e-15` to `1e-2`, both signs). Shrinking `C_j` by the
    factor 0.3 fails 11 of these tests.
  - **What the exceptional-point test found.** The documentation said the bound
    is `inf` for a defective cluster. That holds for a pair the arithmetic
    reports as an unresolved cluster (the exact Jordan fixture). A defective
    pair of a physical generator is split by `?geev` by about
    `sqrt(eps_mach ||L||)` and reaches D24 as two simple eigenvalues with
    factors near `1e15`: the bound is then finite (34.6 against a lower bound
    of 13.8) and held for every state found (`3e-5 eps` at the bound). The
    module docstring and the how-to now say so, and that this rests on
    LAPACK's typical splitting, measured and not proven.

### Added
- **`ZhouPredictorResult.stationary_unique` (issue #203, point 2).** `True`
  when exactly one eigenvalue lies in the audited zero set, `False` when
  several do (pure dephasing: the times then refer to each initial state's own
  limit, not to mixing towards one state), `None` when no spectrum was read
  (both `gap` and `petermann_factor` supplied), the record is unconverged, or
  the operator has no zero mode. The count is taken at the arithmetic's
  resolution. Last field, default `None`: records built without it stay
  statement-free. `ZhouPredictorResult` is not part of the run manifest;
  `MANIFEST_SCHEMA` is unchanged.

### Deprecated
- **`liouscope._zhou.mixing_time_upper_bound()` is renamed
  `rescale_mixing_time_predictor()` (issue #203, point 1).** The function
  rescales the Zhou-type predictor, which is no upper bound; the name said
  otherwise, as `mixing_time_upper` did before #201. The old name stays in
  `__all__` as an alias that returns the same bits (`float.hex` compared in
  `tests/test_zhou.py`) and emits a `DeprecationWarning` at the caller's line.

### Documentation
- **D24: Zhou's Eq. (16) is cited as the paper states it (follow-up to #201).**
  The `liouscope._zhou` module docstring quoted it as `t_mix(eps) <= ...`.
  arXiv:2601.06256v3 writes `\lesssim` and calls it "a conservative sufficient
  upper bound on the mixing time ... up to constants of order unity", with the
  accuracy in the trace distance `||.||_1 / 2` (paper Eq. 2) and for a
  diagonalisable generator; Jordan blocks add polynomial factors in `t`
  (paper footnote 2). The docstring now says so and states `eta = eps / 2` in
  the module's trace-norm convention. No value or code path changes.
- **"Certified" is reserved only among D24's bound field names.** `_types.py`,
  the `_zhou` docstring, the how-to and the #201 entry below said the package
  reserves "certified" for interval enclosures, yet `certified_eig`,
  `certified_nonzero_modes` and the zero-mode certificate use the word for
  floating-point certificates. The sentence now covers only D24's bound field
  names, which is where the rename `mixing_time_upper_certified ->
  mixing_time_upper_numerical` applied it.

### Fixed
- **The fit no longer depends on the caller's time or amplitude unit (issues
  #206, #204; `claim_status: pending`).**
  - **The defect.** SciPy's `gtol`, `xtol` and finite-difference steps, the rank
    cutoff of the log-linear seed, two absolute `1e-12` guards in the M3b seeds
    and the model clamp `1e100` were applied in the caller's units. Over 7 curves
    and 20 changes of unit (Windows, Python 3.14, numpy 2.4.6, scipy 1.17.1) the
    selected model was kept in 101 of 140 cases. On validation system V5 the
    public `compute_relaxation_layer` returned `INDETERMINATE` without a rate
    when the generator was given in rate unit 1e-12, and M3b at 1.
  - **The change.** For M0, M1, M2, M3a and M3b `fit_gls_ar1`, the seeds,
    `prony_seed`, `parametric_bootstrap`, `holdout_validate` and the AICc
    rounding bands work in reference units (`fitting/units.py`): an exact power
    of two in time and amplitude, plus dimensionless solver variables. Results
    are returned in the caller's units; a fit whose parameters or CAR(1) residual
    rate float64 cannot express there (overflow, or an underflow that changes the
    curve) is reported as unsuccessful. Same 140 cases: 140 kept, every rate
    within 1e-6.
  - **Late windows.** The amplitudes are values at `t = 0`; on a window that
    starts `x` decay times later they are `exp(x)` times the curve. Where that
    factor leaves float64, the reference amplitude is chosen from the curve and
    the start vector, and the solver takes such a parameter in units of its start
    value. `1e-300 * exp(-(t - 715))` on `[715, 720]` is fitted with
    `A = 3.3e10`; the seeds return finite amplitudes there. The models apply the
    exponential in two halves below `exp(-708)`, where it has lost digits.
  - **The result describes the curve.** `success=True` implies that the public
    model at the caller's times with the returned parameters is the fitted curve;
    this is checked in the caller's units. The cap `1e100` of the model values now
    acts inside the optimiser only (`models.probe_limits`), so
    `M0(t, fit.params)` returns a curve of 1e150 instead of the cap.
  - **Existing numbers.** Curves with `max|y| = 1` on a window of length 5 keep
    their values bit for bit. Elsewhere the solver stops at a slightly different
    point: on V1-V5 the models are unchanged and the rates move by less than
    1e-7 relative.
  - **`ljung_box_q` / `whiteness_gate`** used an absolute variance floor, so
    residuals with an RMS below `1e-10 / sqrt(n)` passed as white however
    correlated they were (measured: a random walk at 1e-13, Q = 0 instead of 1636).
    The verdict no longer depends on their unit.
  - **Limits.** A callable other than the five models is still fitted in the
    caller's units, with the fallback of PR #134: the dimension of its
    parameters is unknown. A fitted parameter that overflows in the caller's
    units is reported with `success=False`. A curve near 5e-324 has lost its
    digits before the fit sees it, and no change of unit restores them: such a
    curve and the same curve in larger units are different data. The model
    comparison counts one step of the subnormal grid as the error of its samples.
- **Model selection no longer depends on the amplitude unit (PR #193 review,
  `relaxation.py:1291`; `claim_status: pending`).**
  - **The defect.** The rounding band of `_rank_candidates` reads only ratios
    of whitened residual norms, but formed them with `np.linalg.norm`, which
    squares first. Measured on the resolved two-rate curve of
    `tests/test_pr127_m2_identifiable.py` (seed 11): at amplitude 1, 1e-100,
    1e50 and 1e90 M2 is selected alone; at 1e-170 and 1e-200 every residual
    norm was 0, every band `(inf, inf)`, all five candidates tied and M0 was
    selected.
  - **Two siblings on the same path.** `_attainable_residual_norm` continued
    the optimisation in the caller's units, where SciPy's cost underflows and
    its `xtol` and finite-difference steps are absolute; it now runs in the
    curve's own units (curve and amplitude parameters divided by the power of
    two nearest `max|y|`; `_AMPLITUDE_PARAMS` records which parameters those
    are). The Geyer `N_eff` (`fitting.neff.estimate_neff_geyer`), the AICc
    sample size on a uniform grid, read a zero variance from the same
    underflow: 80.0 instead of 62.70 for that M2 fit at 1e-170. It now
    normalises like `ar1_correlation` already did (PR #134), bit-identical
    wherever the old arithmetic stayed in range.
  - **Result.** M2 is selected at every amplitude from 1e-200 to 1e90. With
    the fits held fixed, a rescaling by a power of two gives bit-identical
    bands; a power of ten moves them only by the rounding of the rescaled
    curve (`tests/test_pr193_model_selection_scale.py`).
  - **Not changed, measured.** Model values are clamped at `1e100`
    (`fitting/models.py`), so a curve near 1e150 fits no candidate and the
    selection is `"none"` (rate NaN, fail-closed). The fitter itself is not
    unit-free for every candidate: at 1e-170 M0 and M3b take the #134
    fallback to raw residuals and end at other parameters than at amplitude
    1, and the AICc gaps of M0, M1, M3a and M3b change. In the two curves
    measured this moved the tied set of the rounding-level curve, not the
    selected model.
- **The solver-error continuation no longer depends on the time unit (PR #193
  review, `relaxation.py:1195`; `claim_status: pending`).**
  `_attainable_residual_norm` handed SciPy the rates in the caller's time
  unit; its `xtol` test and finite-difference steps read the parameter vector
  itself, which `x_scale="jac"` does not change. Measured on `0.04 exp(-t)`
  plus white noise of 20 u, fits held fixed, times x 1e12: the attainable M0
  residual rose from 2.39e-14 to 1.32e-12 and the selection turned from M0
  into INDETERMINATE. The continuation now also divides the times by the
  power of two nearest the window and multiplies the rate-valued parameters
  by it (`_RATE_PARAMS`): bit-identical under powers of two, the same
  selection at x 1e-6, 1e6 and 1e12
  (`tests/test_pr193_continuation_time_unit.py`). **Not changed, measured:**
  the main fit (`fitting/gls.py`) still runs M0, M1, M3a and M3b with
  `x_scale="jac"` in the caller's time unit; refitting that curve at
  x 1e12 moves M1 (logL 2591 -> 2238) and the end-to-end selection from M1 to
  M0. M2 already runs in its characteristic scale and is unit-free end to end.
- **M2 is identified only on four distinct sample times (PR #193 review,
  `relaxation.py:829`; `claim_status: pending`).** On two or three samples
  the SVD returns two or three singular values, all of them positive, and the
  gate read `sv[-1] > 0` as rank four: `linspace(0, 1, 3)` with
  `[1, .5, .5, 3]` was "identified" and the fitted curve exported
  `identifiable=True`. `_m2_identification` now refuses a grid with fewer
  distinct times than parameters, repeated times counted once
  (`tests/test_pr193_m2_sample_count.py`).
- **The default relaxation window reads the resolved gap (PR #193 x PR #197,
  007acc2 integration review 2026-11-23; `claim_status: pending`).** #193
  scales the default window to `horizon / gap` for every `gap > 0`, so a
  positive round-off gap set a window of `horizon / gap` while a negative one
  of the same size took the legacy window of 10. Measured on the merge of both
  heads before this fix (Windows, NumPy 2.4.6, SciPy 1.17.1, 32 spectator
  draws of `tests/test_issue101_round_off_gap_sign.py`): the four positive
  round-off gaps checked (1.7e-14 to 4.4e-17) got windows of 6.0e14 to 2.3e17
  time units, and two of them changed class (A8 instead of A12). `diagnose`
  and a direct `compute_relaxation_layer` call without `gap` now pass
  `resolved_gap_or_gapless(spectral.gap, spectral.zero_cutoff)`, the rule
  every other gap consumer already uses: all four take the legacy window and
  class A12, the negative-gap draws are unchanged, and a resolved gap keeps
  its gap-scaled window bit for bit
  (`tests/test_pr193_relaxation_round_off_gap.py`). Which draws carry a
  positive round-off gap depends on the BLAS, so the test selects them on the
  running platform and fails if it finds none.
- **The sign of a round-off gap no longer decides a diagnostic, a certificate
  or a class (follow-up to PR #196, cross-family post-merge review
  2026-11-16/17; `claim_status: pending`).** One rule, four consumers: a gap
  at or below the cutoff the spectral layer applied is gapless, whatever its
  sign. The spectral layer publishes that cutoff as `SpectralResult.zero_cutoff`.
  The consumers are the F5 reach leg, the transient layer (D14, D15), D17 and
  the `gns_certified` / `sym_gap_corroborated` certificates.
  - **Transient layer (D14, D15): the most severe defect.**
    - **The defect.** `compute_transient_layer` scaled the D14 time window to
      `horizon / gap` for any positive gap, and took the gapless window for
      `gap <= 0`. A round-off gap of 1e-15 gives a window of about 1e16 time
      units, where `expm` returns its own error.
    - **Controlled measurement.** One trace-preserving generator (the
      coherent-spectator system at unit rates), varying only the gap handed
      in: `trans_amplitude_ratio` is 1.038 for a gap of -1e-15 or 0, and
      2.26e3, 1.90e5 and 2.40e216 for +1e-15, +3e-16 and +1e-17. A CPTP
      semigroup is a trace-norm contraction, so these are not growth.
    - **Consequence.** Both F2 legs held (`trans_amplitude_ratio > 5`,
      `kappa_trans > 2`). Census on 187 randomly drawn trace-preserving
      spectator systems with a round-off gap (x86-64, NumPy 2.5.3, SciPy
      1.18.1): of the 59 with a positive gap, 45 were A4/F2 `CONFIRMED` at
      `PUBLICATION_GRADE`, and 32 had a ratio above 100. Of the 128 with a
      negative gap, none was A4 and none had a ratio above 100.
    - **The fix.** `compute_transient_layer` takes `gap_resolution`
      (`diagnose` passes `SpectralResult.zero_cutoff`). A finite gap at or
      below it is treated as `gap = 0`: the documented gapless window, and
      `kappa_trans = inf`. After the fix no positive-gap system is A4 or has a
      ratio above 100, and the 128 negative-gap systems are unchanged one by
      one. A NaN gap (D1 withheld) is passed through as before.
  - **D17 (`gap_rate_consistency`), cross-family finding L197-NR-01.** D17 is
    `|rate - gap| / gap`, and two A1 rungs (`< 0.05`, `< 0.20`) and the
    confidence consume it. It did not receive the resolution. With a fitted
    rate of 1e-15, a gap of `+1e-15` gave D17 = 0 and a gap of `-1e-15` gave
    `inf`. `compute_lep_layer` and `gap_rate_consistency` now take
    `gap_resolution` (`diagnose` passes `SpectralResult.zero_cutoff`); an
    unresolved gap gives `inf`, as `gap <= 0` always did. No end-to-end
    misclassification through this path was found; the claim in an earlier
    version of this entry that no decision depends on D17 was wrong.
  - **One rule, one place (finding L197-NR-04).**
    `numerics.scale.gap_resolution_floor` and `resolved_gap_or_gapless` are
    shared by the transient layer, D17 and the classifier. A negative or
    infinite resolution resolves no gap in all three; before, a negative one
    meant threshold 0 in the transient layer and "nothing resolved" in the
    classifier. NaN (not recorded) keeps the threshold 0.
  - **Positive gap certificates.** `gns_certified` and `sym_gap_corroborated`
    required `gap > 0`. Measured: `gap = 3.5e-15` next to `kms_gap = 1.1e-14`
    granted `sym_gap_corroborated = 1.0` (4 of 400 draws, all four trace
    preserving). Both now require a gap above the resolution. No class
    changed through this in the measured cases; the published evidence value
    did.
  - **F5 reach leg with an inapplicable certificate.** PR #196 derived
    `gap_resolution` in the classifier from the zero-mode certificate and had
    no value when the certificate was inapplicable (a non-trace-preserving
    input). The threshold fell back to 0. Measured on a spectrum-preserving,
    non-trace-preserving similarity of the coherent-spectator system, nine
    cases: the two with a positive gap (`+1.3e-17`, `+3.2e-16`) reported F5
    `NOT_SUPPORTED` with a reach of about 1e17 to 1e18, the seven with a
    negative gap `UNEVALUABLE`. The classifier now reads the cutoff the layer
    applied (`_gap_resolution`), which is the radius-based proxy in that
    state. All nine report `UNEVALUABLE`.
  - **Unusable resolution abstains.** An applicable certificate that records
    a tolerance which is not a finite non-negative number, or a recorded
    cutoff that is not, gives an infinite resolution: no gap counts as
    resolved. Before, this degraded to the threshold 0.
  - **What changes for results.** Only systems whose gap is at or below the
    spectral cutoff (about `1e3 * eps` times the spectral radius or operator
    norm). There, positive-gap results now equal what the same system gets
    with a negative round-off gap. In the nine non-trace-preserving cases the
    two positive-gap ones change from A4/F2 `CONFIRMED` to A10/F5 `CANDIDATE`
    (Jordan rung) and A4/F2 `NOT_EXCLUDED`, matching their negative-gap
    siblings at the other rate units.
  - **Unchanged.** All 21 anchors. `gap_resolution` for an applicable
    certificate. Every resolved gap, including the Codex case from PR #196
    (gap 1.0 under an inapplicable certificate). Direct callers of
    `compute_transient_layer` that pass no resolution.
  - **Additive.** `SpectralResult.zero_cutoff` (default NaN) appears in
    exported reports; `compute_transient_layer(..., gap_resolution=0.0)`. The
    run-manifest contract is unchanged.
  - **Not changed, measured and left open.**
    - A gapless operator still has `kappa_trans = inf`, which satisfies the
      F2 leg `kappa_trans > 2`. That is the pattern the #101 addendum removed
      from F5 (gaplessness as positive evidence). F2 has a second, measured
      leg, so it does not fire on gaplessness alone. Whether the leg should
      abstain is an owner decision.
    - The coherent-spectator class still depends on the rate unit (`g = 1`:
      A8, `g = 10`: A12/UNDEFINED). `henrici_eta` measures 0.224, 2.236 and
      22.36 at `g = 0.1, 1, 10`, so the `henrici_eta > 1` gate is
      rate-dimensioned. That is the #101 slice C calibration.
    - Just above the resolution the D14 window is still `horizon / gap`
      (finding L197-NR-02). Measured on the spectator system for gaps
      from 1.01 to 1e8 times the cutoff: no growth, `trans_amplitude_ratio`
      at most 1.038. No cap was added, because a cap can hide a genuine slow
      mode.
    - A hand-built `SpectralResult` that records neither a cutoff nor a
      certificate tolerance keeps the threshold 0. No spectral layer ran, so
      there is no resolution to state.
- **D24: each mixing time now states what it guarantees, and a proven upper
  bound joins the proven lower one (finding 2026-12-04).**
  - **The defect.** `liouscope._zhou` defined the mixing time with the trace
    distance and called both of its times bounds (`claim_status`
    `reference-verified-bound-coarser`). Neither statement held:
    - `mixing_time_lower = ln(1/eps)/gap` overstates the trace-distance mixing
      time. A depolarizing qubit mixes at `ln(500) = 6.2146` in the trace
      distance, against the reported 6.9078 (`eps = 1e-3`).
    - `mixing_time_upper = ln(sqrt(K_max)/eps)/gap` is not an upper bound in
      any norm. `n` independent dephasing qubits (a normal generator,
      `K_max = 1`, gap 1) leave the product state `|+>^n` at trace norm
      `eps + eps^2/2` (`n = 2`) and `1.5 eps` (`n = 3`) at the predicted time,
      and above `eps` in the trace distance from `n = 7` on. The time omits
      Zhou's `N_mode` factor. Because it weights every mode with the slowest
      rate, it can also lie above a proven upper bound.
  - **The fix.**
    - The norm is the trace norm `||.||_1`, twice the trace distance. Every
      reported number was already computed in it. The module docstring,
      `ZhouPredictorResult`, the how-to and the README now say so, and
      `epsilon = 2 * eps_D` converts a trace-distance accuracy.
    - In that norm `mixing_time_lower` is a proven lower bound for every GKSL
      generator. The proof is in the module docstring: a pure state that
      maximises `|<psi|A|psi>|` for an eigen-observable `A` of the slowest mode
      stays at least `e^{-gap t}` away from its stationary limit. It covers
      complex, degenerate and defective slowest modes, and one dephasing qubit
      attains it. Values unchanged.
    - The Zhou-type predictor is renamed `mixing_time_upper` ->
      `ZhouPredictorResult.mixing_time_predictor` (owner decision 2026-12-04).
      Values unchanged; `CLAIM_STATUS` is now
      `reference-verified-predictor-not-a-bound`, and
      `mixing_time_upper_bound()` documents that it rescales the predictor.
      The old name stays readable as a deprecated alias; see **Deprecated**.
    - New field `ZhouPredictorResult.mixing_time_upper_numerical`. It is the
      first time at which `sqrt(d) sum_C ||P_C||_2 e^{Re(lambda_C) t}` reaches
      `eps`, summed over the decaying eigenvalue clusters with D9's
      cluster-projector norms. Each rate is relaxed by its first-order
      eigenvalue uncertainty `1e3 eps_mach ||L||_F ||P_C||_2`. The value is a
      proven upper bound when every decaying cluster is semisimple at the
      arithmetic's resolution, and basis invariant on repeated eigenvalues,
      where a per-mode sum over LAPACK's eigenvectors would not even be a
      decomposition. It is `inf` (no claim) for a defective or uncertified
      cluster, a non-finite factor, a relaxed rate that is not negative, a
      non-square dimension, a caller-supplied `petermann_factor`, and every
      unconverged record. The field defaults to `inf`. It is called
      *numerical*, not *certified* (owner decision 2026-12-04): the bound is
      proven, but evaluated in floating point without an interval enclosure,
      and among D24's bound field names "certified" is kept for enclosures.
    - New helper `liouscope.diagnostics.nonnormality.resolve_mode_clusters`
      returns D9's factors together with each cluster's projector norm (`inf`
      where uncertified). `cluster_resolved_petermann` returns the same
      factors as before.
  - **Evidence.** `tests/test_zhou.py` runs the lower bound's witness on seven
    generators: complex, degenerate and non-normal slowest modes, and the
    equality case. It reproduces the predictor's two- and three-qubit
    counterexamples, and a random qutrit generator on which the predictor
    (4.626) exceeds the numerical upper bound (4.422). It checks that
    bound against `sqrt(d) ||e^{tL}(I - P_0)||_2 <= eps` through `expm`, SVD
    and null spaces, a path independent of D24's. One dephasing or
    depolarizing qubit gives the closed form `ln(sqrt(2)/eps)`.
  - **Limits.**
    - The bound spends `sqrt(d) ||P_C||_2` on every cluster. Zhou's per-mode
      `C_j` could tighten a simple eigenvalue's term by up to `ln(d)/gap`.
    - A stiff, strongly non-normal operator gets `inf` once the eigenvalue
      allowance reaches its rates.
    - The inequality is proven, but the value is computed in floating point
      with a first-order eigenvalue allowance. It is not an interval-arithmetic
      enclosure and must not be called certified.
    - `rho_inf` is each initial state's own stationary limit. With several
      stationary states (pure dephasing), the times measure convergence to
      that limit, not mixing towards one fixed state, which never happens
      there. The lower bound holds in both readings; the numerical upper bound
      holds only in the first.
    - The numerical upper bound must NOT be described as making the predictor
      a bound, or as a bound at exceptional points.
    - MANIFEST_SCHEMA is unchanged: D24 is opt-in and not part of the run
      manifest.

### Deprecated
- **D24: `ZhouPredictorResult.mixing_time_upper`** (owner decision
  2026-12-04). Use `mixing_time_predictor`, which holds the same value; the
  old name read as an upper bound, which the predictor is not. Reading the old
  attribute still works and returns that value bit for bit, but emits a
  `DeprecationWarning`. Migration notes:
  - The alias is read-only. Constructing `ZhouPredictorResult` or calling
    `dataclasses.replace` with the keyword `mixing_time_upper` raises
    `TypeError`; pass `mixing_time_predictor`.
  - Field-based serialisation (`dataclasses.fields`, `dataclasses.asdict`)
    and `repr` show the key `mixing_time_predictor` instead of
    `mixing_time_upper`. No package writer serialises this record (D24 is not
    part of `DiagnosticReport` or the run manifest).
  - `mixing_time_upper_bound()` keeps its name and still returns the
    predictor, rescaled; it does not warn.
- **D9 / D24: repeated eigenvalues no longer inflate the Petermann factor
  (finding 2026-12-03).**
  - **The defect.** D9 computed `K_j = ||r_j||^2 ||l_j||^2 / |<l_j, r_j>|^2`
    per eigenvector, and the D24 predictor recomputed it the same way. On a
    repeated eigenvalue `?geev` returns arbitrary, non-biorthogonal bases of the
    right and the left eigenspace, so `K_j` measured the angle between two
    unrelated vectors of one subspace. Measured on `n` independent depolarizing
    qubits, an exactly normal generator where every true factor is 1:
    `petermann_max` = 2.48 / 1249 / 204.5 for `n` = 2 / 3 / 4, and D24's
    `mixing_time_upper` grew by `ln(sqrt(K)) / gap`. Two identical driven,
    damped qubits (true value 5.25) gave 5.27 in the plain basis and anything
    from 4.70 to 16.4 in six random Hilbert-space bases of the same generator,
    so the F1 leg `petermann_max > 5` flipped with the coordinates. The
    pre-fix values depend on the LAPACK build (these: Linux x86-64,
    scipy-openblas).
  - **The fix.** Eigenvalues the arithmetic does not separate (the #108
    round-off band, closed transitively) form a cluster. One complex Schur form
    reordered with `xTRSEN` and the Sylvester equation `T11 R - R T22 = T12`
    (`xTRSYL`) give `||P_C||_2 = sqrt(1 + ||R||_2^2)`, the issue-#168 method.
    Every member of a cluster that is semisimple at the arithmetic's resolution
    (`||T11 - mu I||_F <= 1e3 eps ||L||_F`: `L` is within round-off of an
    operator whose cluster is exactly semisimple) reports `||P_C||_2^2`.
    That value is basis invariant, reduces to `K_j` for a simple eigenvalue, is
    exactly 1 for every cluster of a normal operator, and equals the largest
    per-sector factor when a symmetry with orthogonal sectors causes the
    degeneracy. D24 reads the same
    values through `cluster_resolved_petermann`. New module
    `liouscope.numerics.projectors`.
  - **No claim without a measurement.** In each of these three cases the
    cluster keeps its per-mode values:
    - The semisimplicity allowance is not scaled by `||P_C||_2`. Scaled, it
      admitted a Jordan pair beside an eigenvalue `1e-7` away
      (`||P_C||_2 = 1e14`) as semisimple.
    - A Sylvester solve that LAPACK had to perturb (`xTRSYL` info = 1) yields
      no norm. Its solution understated a true `||P_C||_2^2 = 1e72` as
      `4.1e62`.
    - A squared norm past the double range (`||P_C||_2 = 1e162`) is no value
      either, and it no longer raises `OverflowError`.
  - **What changes for results.** D9 `petermann_factors` / `petermann_max`, the
    stability report's `D9_petermann_max`, and D24's `petermann_factor` /
    `mixing_time_upper` change for generators with repeated eigenvalues:
    identical subsystems, symmetric lattices, U(1)-symmetric models. They
    move in either direction, because a member's basis-dependent value could
    understate the cluster's factor as well as overstate it: V5 Jaynes-Cummings
    (`kappa = 1`, `n_max = 2`) moves from 56.4 to 35.4 at `g = 0.05` and from
    2637 to 2982 at `g = 0.24`. The F1 Petermann leg can flip where the old
    value was a basis artefact. A spectrum without repeated eigenvalues gives
    bit-identical values.
  - **Unchanged.** Defective clusters (exceptional points) keep their
    diverging per-mode values. The finite norm of the generalised-eigenspace
    projector would hide the EP, and V5 still grows by orders of magnitude
    towards `g = kappa/4`. All anchors. D24's formulas and claim status.
  - **Limits.** Clusters are found with the forward round-off band. A
    semisimple cluster of a strongly non-normal operator that `?geev` splits by
    more than the band keeps its per-mode values, and so does a cluster the
    Schur form does not reproduce. So does an ill-separated semisimple cluster
    whose block rounding moves past the unamplified allowance. The first such
    cluster on the test fixtures is V5 at `g = 0.2499`, `1e-4` from the EP
    (`||P_C||_2 = 5644`). Its `K_max` there is 3.181e7 instead of 3.185e7. Cost: one extra Schur form and one
    reordering per cluster, only when a cluster exists. For depolarizing
    qubits, the worst case of large clusters, `petermann_factors` took
    0.21 -> 0.51 s at dimension 256 and 1.6 -> 6.7 s at dimension 1024 (four
    cores). MANIFEST_SCHEMA is unchanged.
- **The resolvent norm abstains below the rounding floor (NR-R12-01).**
  A valid GKSL generator (n = 144) at its stationary shift `z = 0` returned
  `~1e15` from all three `||(zI - L)^{-1}||_2` paths (dense inverse + SVD,
  SuperLU power iteration, shared Schur form) -- rounding noise read as a
  measurement. Every path now returns a value only if
  `sigma_min(zI - L) > n eps ||zI - L||_F` (a comparison that must be TRUE, so
  NaN/inf/0 refuse) and raises `LinAlgError` otherwise. An exactly diagonal
  `zI - L` has the floor 0 (its singular values are exact to `O(eps)`;
  PR-R12-04). The D11b/D12 scans report a refused cell as NaN, so the legacy
  `resolvent_peak` / `ridge_fwhm` become NaN instead of crashing; D10/D10b
  already skipped refused cells. The SuperLU power iteration's stopping test
  is now relative to the iterate (an absolute floor of 1.0 stopped after two
  steps at a 3.7x too small value for `(cL, cz)`, `c = 1e30`). Limits: the
  floor is normwise (a non-diagonal operator with dynamic range beyond
  `1/(n eps)` is refused), and the SuperLU path refuses norms beyond ~1e77.
- **Gapless operators no longer win A10/F5 on gaplessness alone (issue #101
  re-audit addendum, "required interim rule"; `claim_status: pending`).**
  - **The defect.** The F5 reach leg returned infinite reach for `gap <= 0`.
    Together with the rate-dimensioned `henrici_eta > 1` gate, any strongly
    non-normal operator with a vanishing gap became A10/F5 "phantom
    relaxation". Measured end to end: a driven-damped qubit next to an
    undamped coherent spectator qubit has `gap ≈ -9e-16` (round-off). It was
    A10/F5 `CANDIDATE` at rate scales 1 and 10, but not at 0.1, so the label
    also depended on the rate unit.
  - **The fix.** A derived, dimensionless `pseudospectral_reach =
    pseudospectral_radius / gap` is undefined (NaN) for `gap <= 0`, so the leg
    abstains. The ladder cannot fire, and the matrix reports F5 `UNEVALUABLE`
    with `missing = ("pseudospectral_reach",)`. The "missing" column names a
    derived key only when its inputs were measured. A missing radius or gap is
    still reported as itself (round-22 semantics are kept).
  - **Round-off gaps count as gapless, whatever their sign.** A gap at or
    below the zero-mode certificate's admissible backward error
    (`gap_resolution`, which scales with the rate unit) is also undefined
    reach. The arm64 CI probe found the same system's round-off gap POSITIVE
    (it is -9e-16 on x86-64), which would give a reach of about 1e15 and fire
    F5 whenever `gap_to_gns_ratio` is finite. Without a certificate the
    threshold stays 0.
  - **A second defect, found while fixing.** `_apply_unevaluable_winner_floor`
    keyed on the class. With A10 owning two rungs, an abstaining F5 would have
    floored a legitimately fired Jordan (`A10_JORDAN_M3A`) winner to
    `UNDEFINED`. It now floors only when no rung of the winning class is
    `SUPPORTED`, which is its documented intent.
  - **Unchanged.** All 21 anchors. Every gapped F5 case, including the V-system
    phantom control `test_phantom_with_gap_matched_rho0_is_not_mislabelled_a1`.
    The slice-C threshold calibration stays open.
- **Bootstrap replicates no longer stall on SciPy's absolute `gtol`
  (finding 2026-11-15, `claim_status: pending`).**
  - **The defect.** `parametric_bootstrap` starts each replicate fit at
    `theta_hat`. SciPy's `trf` stops when `norm(J^T f, inf) < gtol = 1e-8`.
    That test is absolute, not relative to the noise. From about 1e-8
    relative noise, replicates returned `theta_hat` unchanged after one
    evaluation and counted as converged:
    - At 1e-8, about 25 % of replicates sat on the centre, and the interval
      was too narrow (fail-open).
    - At 1e-9, all of them did, and `bca_ci` refused measurable noise as
      "degenerate".
    - The same rule leaves the default-tolerance estimate about 5e-10 from
      the optimum at every noise level.
  - **The fix** is scoped to the bootstrap:
    - `fit_gls_ar1` gains `gtol=` (default `1e-8`, SciPy's own, so every
      other caller is unchanged).
    - The bootstrap polishes the base fit with `gtol=None`, refits the
      replicates the same way, and withholds the interval (fit uncertainty
      UNKNOWN) in two cases: when the converged fit has no residual scale (a
      noise-free curve, #125/#135), or when the caller's estimate sits more
      than 0.1 resampling SD from the optimum.
    - A noise-free curve is still refused, now for a reason that belongs to
      the data.
  - **What changes for results.** Intervals at ordinary noise move only at
    replicate-convergence level. Curves with relative noise of about 1e-9 or
    less now report `interval_method = "unavailable"` with a stated reason,
    instead of a narrowed interval or a mislabelled degeneracy. Anchors are
    unchanged.
  - **Not changed, owner decision.** Disabling `gtol` globally fails nine
    tests through one mechanism. The converged residuals of a noise-free curve
    are exactly zero, so the likelihood scale has no MLE (#135) and the fit
    leaves AICc selection. Whether a noise-free curve takes part in model
    selection therefore depends today on where the solver stops, which bears
    on #127/#193.

### Added
- **Rate-unit census and preregistration for the F5 calibration study (issue
  #101 slice C, phases 0 and 1; `claim_status: pending`). No threshold and no verdict
  changes.**
  - **What it is.** `benchmarks/issue101_rate_unit_census.py` runs the full
    pipeline on `c * L` for seven rate factors from 1e-3 to 1e3, with the
    relaxation time grid rescaled to `t_ref / c`, on ten declared control
    families (seven F5-negative, two F5-positive, one with a pending label). A change of rate unit is the
    same physics, so the class must not depend on `c`.
    `docs/explanation/f5-calibration-preregistration.md` declares the
    families, the calibration/holdout split, the metrics and the acceptance
    criteria before any threshold is fitted.
  - **Baseline, calibration split** (2026-12-23, ten families with 12 systems each,
    x86-64, NumPy 2.5.5, SciPy 1.18.1):
    - The class is the same at all seven rate factors for 66 of 120 systems, the
      verdict for 61.
    - The positive control P1 fires in 12 of 12 cases at `c >= 1` and in 0 of 12 at
      `c < 1`. The positive hopping chain P3 fires in 6 of 12 at `c >= 1`.
    - No negative system is F5 at `c < 1`. At `c = 10` it is 6 of 12 thermal qubits
      (N1), 4 of 12 reset processes (N5) and 10 of 12 reversible generators (N6),
      although none of them lags behind the gap.
    - The four scale-relative slice A diagnostics are invariant on all ten families:
      largest relative range 4.5e-13.
    - With the library default time grid the class is stable for 56 of 120 systems. The
      F5 counts are the same. Two causes: the families without a gap keep an absolute
      window, and on N4 the oscillating model M3b can run into a limit of growing
      amplitude and vanishing frequency, which decides A8 by rounding (issue #206; not
      introduced by PR #193).
    - The first baseline (2026-11-22, 35 of 60 and 1 of 60 systems) was taken at the
      head of PR #197. The relaxation-fit work of PR #193 changed the class stability
      since then, not the F5 counts.
  - **Corrected after the cross-family review, before any fitting**
    (2026-11-22; deviations log in the preregistration).
    - The N3 steady-state reference was the state after 300 time units, which
      is not a fixed point: the spectator's coherences rotate (residual 0.75).
      It is now the time-averaged state, and the harness refuses a supplied
      reference whose stationarity residual exceeds 1e-11. The baseline was
      measured again; N3 changed from 6 to 4 verdict-stable systems.
    - The required positive family "Jordan block at zero" is not a GKSL
      generator. It is replaced by a defective decaying mode, label pending.
  - **All registered control families are in the harness (phase 1, 2026-12-23).** New:
    N0 zero operator, N5 reset process (d = 3, 5, 7), N6 reversible generators, P2
    cascade with a defective mode at the gap (label pending), P3 biased hopping chain
    (d = 4, 6, 8).
    - The census measures what the labels claim: the largest lag of the trace distance
      behind the gap, over many initial states, in units of `1 / gap`. It is 0 for every
      negative family with a gap and above 0.5 for every positive system. No rule reads
      it.
    - `D1 = D2b` as a veto against F5 was considered and rejected: the ratio is 1 on the
      positive control P1.
    - Two confounders were found and are now varied independently in N5: the purity of
      the steady state, which `kreiss_scaled` follows with a correlation of 0.9997, and
      the speed of the coherent rotation, which `radius / gap` follows.
    - `--jobs` runs the census in parallel processes with an identical result digest,
      `--families` restricts it.
  - **What it is not.** Not a gate and not a calibration. The holdout split
    is not evaluated.
  - `tests/test_issue101_rate_unit_census.py` pins the harness: family
    premises, disjoint splits, exact application of the rescaling, and a
    reproducible result digest.
- **The relaxation-rate interval now says which estimator produced it:
  `RelaxationResult.interval_method` (issue #116, stage 1, `claim_status: pending`).**
  - **The defect.** The default pipeline computed a bias-corrected (BC)
    interval and published it as "BCa". The leave-one-out jackknife that
    supplies the BCa acceleration term `a` runs only on grids of at most 60
    points, a latency guard, while the default grid has 80. `bca_ci` then uses
    `a = 0`, and its quantiles reduce to `Phi(2 z0 + z_alpha)`: Efron's BC
    interval. The v0.5.0 README promised BCa four times. The error is not
    conservative by construction, because `a` can move both endpoints either
    way.
  - **The field.** Additive and closed, see `liouscope._consts.INTERVAL_METHODS`:
    - `"BC"`: the default grid.
    - `"BCa-delete1"`: grids of at most `JACKKNIFE_MAX_GRID_POINTS = 60`
      points. The name is deliberately precise: the acceleration is Efron's
      iid delete-one construction applied to a serially correlated series
      whose bootstrap is parametric AR(1)/CAR(1), so it is not calibrated for
      dependent data (2026-09-19 triage).
    - `"unavailable"`: no finite interval, whether from bootstrap failure, a
      non-finite point estimate, or a degenerate bootstrap distribution (#125).
    - `"unreported"`: the default, for pre-#116 constructor calls and
      deserialised reports, which genuinely carry no record.
  - **What changed against PR #119.** This builds on the disclosure design of
    PR #119 and closes two gaps that opened after it was written. Under #125,
    #119 would have labelled a withheld (NaN) interval `"BC"`. And the
    jackknife path is no longer called plain BCa.
  - **What did not change.** No number changes. The 60-point gate is lifted
    into a named constant with its rationale, and its value is unchanged.
    README, tutorial and `no-single-number.md` no longer promise BCa
    unconditionally. U0 inherits the label. The run-manifest and
    StabilityReport contracts are unchanged, since neither enumerates the
    relaxation fields.
  - **Not included, still open in #116 stages 2-4.** Raising or dropping the
    gate, or a dependence-aware acceleration (block jackknife,
    empirical-influence regression). Each changes reported intervals and needs
    the preregistered coverage study the issue describes.
  - **Tests.** `tests/test_interval_method.py`, 13 tests: every reachable label,
    the gate boundary, the #125 degenerate case, an independent closed-form
    oracle for BC, a liveness check of the acceleration, and U0 consistency.
- **D18 initial-state sensitivity can use one deterministic block exponential
  action instead of materialising a full propagator (issue #178).** The Haar
  ensemble is collected as right-hand-side columns and evolved by
  `propagate_block_at_time`. The sub-step threshold scales as `1 / n_rhs` like
  SciPy's condition (3.13), so multi-column `expm_multiply` stays on the exact
  1-norm branch and does not consume global `np.random` state. The backend is
  persisted as `LepResult.initial_state_backend`; dense/action parity,
  RHS-scaled sub-stepping and global-RNG invariance have dedicated regression
  tests.
  The automatic choice is a deterministic cost comparison, not a dimension
  threshold. Both estimates count one-vector matrix-vector products, but the
  dense path spends them as level-3 BLAS while the action's block products are
  only as wide as the block. The action is therefore charged
  `block_action_efficiency(n_rhs) = 1 + 8 / n_rhs` times its counted products.
  Measured single-threaded on damped TFIM chains and dissipative ladders
  (n = 64..1024, rate scale 0.3..10, n_rhs = 1/10/30), the observed ratio was
  2.6-11.5 / 1.2-2.7 / 0.8-1.5 (n >= 144). The rule matched the faster backend
  in 65 of 72 cases, at 1.2 % total excess time over an oracle (0.0 % at D18's
  n_rhs = 10) and a worst single case of 1.58x. On an independent hold-out set
  (random GKSL generators, t = 0.5/2, n_rhs = 5/20) it matched 29 of 32, at
  3.6 % excess and worst 1.38x.
  A fixed threshold cannot do this: the same n = 256 block is 4.5x faster by
  action at rate scale 0.3 and 4.4x slower at scale 10. The `n >= 512` gate
  first proposed for this change would have left the d = 22 hold-out cases
  7x slower; an uncharged comparison above n = 64 picked a 5x slower backend
  in the worst case. Below n = 64 the dense formula is kept regardless, so
  every anchor and every system with `n < 64` is bit-for-bit the pre-#178 D18.
  `benchmarks/issue178_d18_crossover.py` reproduces both sets.

- **Eigenvalue-conditioning evidence for the stationary mode, AUDIT ONLY
  (issue #117).** `numerics.conditioning` measures the reciprocal condition
  number of the zero set -- `sigma_min(Y^H X)` over orthonormal bases of the
  left and right invariant subspaces, which reduces to `|y^H x|` for a simple
  eigenvalue -- together with the left/right residuals, the separation, the
  trace-preservation defect and the two first-order forward-error estimates
  those imply. `SpectralResult.zero_mode_conditioning` carries it into the
  report; `compute_spectral_layer(..., conditioning_audit=False)` switches it
  off. CHANGES NO REPORTED NUMBER: no filter, gap, certificate, verdict or tier
  reads any of it, and the run-manifest contract is unchanged (additive field
  with a default).

  Why a second instrument. For a NON-NORMAL generator a backward error does not
  bound the forward eigenvalue displacement by the same number, so the
  certificate band cannot say whether a stationary eigenvalue away from zero is
  a failed eigensolve or the correctly located zero of an operator that is only
  approximately trace preserving. Measured on the 4x4 fixture from the
  2026-09-11 external review of PR #127: perturbation norm `||q^H L|| =
  1.0000e-14` (the raw `||vec(I)^H L||` over `sqrt(d)`, which is the
  minimum-norm correction that makes the operator trace preserving), certificate
  band `4.4409e-13`, observed displacement `1.0000e-07` -- the band
  under-predicts by `2.25e5x`, while `||q^H L|| / s` with `s = 2.0e-07` gives
  `5.00e-08`, off by a factor of two.

  Why `|y^H x|` and not LAPACK `RCONDE`, as issue #117 proposed. First, it is
  unreachable: SciPy wraps no `?geevx` (measured on 1.17.1 --
  `scipy.linalg.lapack.zgeevx` raises `AttributeError`). Second, it would answer
  the wrong question: `xGEEVX` documents that its condition numbers refer to the
  BALANCED matrix and that diagonal scaling changes them, whereas `?geev`
  back-transforms its eigenvectors, so `|y^H x|` describes the operator as the
  caller wrote it. Measured on a 9x9 operator under `D A D^-1` with
  `D = diag(1e-6 .. 1e9)`, which leaves the spectrum invariant to round-off
  (below `1e-14`; the exact difference is BLAS-dependent, so it is a bound): the
  per-mode `s` range moves from `0.189..0.761` to `1.55e-15..1.18e-14`.

  Why the subspace figure and not a per-mode one. Per-mode `s` collapses with
  the splitting of a nearly degenerate pair while its invariant subspace stays
  perfectly conditioned (measured on `[[0,1,0],[0,delta,0],[0,0,-1]]`: `s` falls
  `1e-2 -> 1e-14` as `delta` does, `sigma_min(Y^H X) = 1.000` throughout). A
  degenerate stationary manifold -- a conserved quantity or symmetry sector --
  has exactly that shape and is physical, so a per-mode gate would withhold on a
  healthy generator.

  What it does NOT catch, pinned by a negative-control test whose premise is
  established first: the stiff #112 deflation failure is invisible to
  conditioning. On the canonical four-level network raw `zgeev` loses the zero
  mode -- `7.28e-06` against a certificate band of `8.48e-08`, repaired by
  `dgeev-real` to `4.08e-17` -- and conditioning that wrong spectrum gives
  `s = 0.29` for the stationary mode and `0.040` at worst, i.e. condition
  numbers between 1 and 25. That range independently reproduces the 2026-08-25
  measurement already recorded in `linalg.py`. Conditioning is therefore
  ADDITIVE to the structural certificate, which is also why this change promotes
  it to no gate; issue #117 step 4 stays open until a
  certified-yet-misconditioned generator is exhibited. Across sixteen physical
  GKSL generators (`gamma` and `omega` each over four decades) the worst
  reciprocal condition is `0.707` and no run is reported as
  conditioning-limited, so the evidence costs no false alarm.

  For the same reason the audit refuses to describe a spectrum it did not
  reproduce. `zero_mode_conditioning(..., eigenvalues=...)` compares its own
  solve against the spectrum the caller will report and returns
  `available=False, reason="accepted_spectrum_mismatch"` when they disagree,
  because `certified_eigvals` may have repaired through a different LAPACK
  route: on that same network the audit would otherwise have published the
  conditioning of `7.28e-06` beside a reported stationary eigenvalue of
  `4.08e-17`. A side length that cannot be a superoperator, and a negative
  `zero_tolerance`, are likewise refused rather than answered.
  The forward estimates divide by the conditioning of the group of modes the
  arithmetic does not SEPARATE from the selected stationary eigenvalue --
  which is that eigenvalue's own `|y^H x|` when it is cleanly simple, and the
  basis-invariant `sigma_min(Y^H X)` when it is repeated or unresolved. Both halves are measured: a per-mode
  value is basis dependent for a repeated eigenvalue (rotating only the right
  basis inside a degenerate stationary eigenspace moves it from `0.7206` to
  `0.5408` while the subspace figure stays `0.7071`), and conversely the
  subspace figure over the whole cluster, or the minimum over it, couples the
  estimate to modes the stationary one has nothing to do with (measured: widening a cutoff from
  `1e-9` to `2e-5` moved the structural estimate from `1e-10` to `1.0` under the
  cluster minimum, with the selected eigenvalue unchanged). Membership of the
  zero set is read from the ACCEPTED spectrum, matched to the audit's own solve
  by a minimum-cost assignment rather than a lexicographic sort, so the evidence
  conditions the set the report filtered and two numerically identical spectra
  are not mispaired by a round-off-sized reordering. With no cutoff supplied,
  every mode the arithmetic cannot separate from the smallest is kept, so a
  degenerate stationary manifold is conditioned as the subspace it is.

  Grouping is by the round-off band #108 already defines,
  `ZERO_MODE_EPS_FACTOR * eps * max|lambda|`, not by exact eigenvalue
  equality and not by the backward error. Exact equality holds only when
  LAPACK happens to return bit-identical values, which it does not for the
  same generator written in a rotated basis: measured on the two-sector
  fixture under a unitary similarity -- which cannot change any conditioning
  figure -- the zero set comes back spread by `2.9e-16`, the exact-tie group
  collapses to one mode, and both the reported `reciprocal_condition` and the
  divisor read `0.102562` against the operator's `0.707107`. The backward
  error was the first candidate for the band and is wrong for a reason this
  module has to respect: at `c = 1e200` the eigendecomposition degrades, the
  relative residual rises to `1.0`, and a residual-scaled grouping merged the
  whole spectrum -- breaking the `s(cL) = s(L)` invariance #108 and #130
  require. The round-off band is scale covariant by construction.

  `right_residual`, `left_residual` and `separation` are scoped to that same
  group rather than to the whole cutoff cluster, so the numerator and the
  divisor of `solver_forward_estimate` describe the same modes; previously an
  unrelated in-cutoff mode's backward error entered an estimate that names the
  selected eigenvalue, and a mode the cutoff admitted while the arithmetic
  resolved it was neither conditioned nor counted as a neighbour -- measured on
  a 4x4 with eigenvalues `[1e-6, 2e-6, -1, -2]` at `zero_tolerance=3e-6`, which
  reported a separation of `1.000001` while the selected mode's neighbour sits
  `1e-6` away, exactly its own structural budget.

  KNOWN LIMITATION, recorded in the module docstring and tracked as #168: for a
  DEFECTIVE repeated stationary eigenvalue no figure derived from an eigenvector
  decomposition is basis invariant, because the decomposition does not exist.
  Measured on a 2x2 Jordan block at zero, exactly trace preserving, re-expressed
  by a unitary fixing `q`: `reciprocal_condition` moves `0.000000 -> 1.000000`
  and the verdict `CONDITIONING_LIMITED -> BENIGN` for the same operator. The
  evidence is audit-only, so nothing reads it, but it is not to be trusted on a
  defective stationary manifold until #168 is closed.

  Spectrum agreement accepts a pairing the minimum-TOTAL-cost assignment misses.
  The caller rejects on the largest paired distance while the assignment
  minimises the sum, and those are different optima: a sum-minimising pairing
  can put one pair outside the band where another perfect matching keeps every
  pair inside it. The min-sum pairing is still preferred when it fits; only when
  it does not is feasibility decided by minimising the NUMBER of over-band
  pairs, which is zero exactly when a within-band perfect matching exists.

  The audit is total against wider numeric dtypes on both inputs. A finite
  `np.clongdouble` accepted spectrum built a `float128` cost matrix and raised
  `TypeError` out of `linear_sum_assignment`; it is now narrowed and rechecked
  inside the protected block. A `zero_tolerance` finite only in a wider dtype
  (`np.longdouble("1e400")`) passed the public gate, became `inf` in float64 and
  was silently demoted to "no cutoff supplied"; the cutoff is now validated as
  narrowed, so it is refused instead.

  `displacement_explained` abstains outside the first-order perturbative
  regime, rather than denying an attribution first-order theory cannot judge.
  It abstains on the PERTURBATION as well as on the outcome: a combined
  estimate that reaches the separation invalidates the local expansion
  however small the displacement it happens to produce (measured on
  `diag(1e-6, -1, -2, -3)` at a cutoff of `1e-5`: displacement `1e-06`
  against a separation of `1.000001`, and a trace correction of `2.1213`
  that has to be attributed).
  `CONDITIONING_AGREEMENT_FACTOR` is headroom on a LOCAL expansion, and no fixed
  factor can rescue a Jordan chain: on a 16x16 companion matrix whose
  eigenvalues satisfy exactly `lambda**16 = 1e-8`, the displacement `0.3162` is
  entirely caused by the `1e-8` perturbation yet misses the first-order estimate
  `0.02196` by 14.4x, and the ratio grows without bound with the chain length.
  The regime test is measured rather than tuned: a perturbation small enough for
  a local expansion cannot move an eigenvalue as far as its nearest neighbour,
  so `observed >= separation` abstains. Both quantities are report fields, so a
  reader can see why.

  The two forward-error contributions are SUCCESSIVE perturbations -- from the
  exact zero of the nearest trace-preserving operator, to that operator's
  eigenvalue, to the one the solver returned -- so the budget is their sum, not
  the larger of the two.

  `benchmarks/issue117_zero_mode_conditioning.py` reproduces every figure above
  and carries the timing campaign. On cost: the audit's price at small `d` is
  NOT the extra eigensolve (measured 0.02 ms of a 0.65 ms audit at `d = 2`) but
  its Python-level per-mode work; in absolute terms that is well under a
  millisecond there. The relative figure is not stable enough on a shared
  machine to quote -- the same script measured the `d = 8` audit at 20 ms and
  40 ms in consecutive runs -- so it is measured rather than documented.
  `compute_spectral_layer(..., conditioning_audit=False)` switches it off.
- **Relaxation trajectories can be propagated by the exponential ACTION instead
  of a materialised `expm(L t)` (issue #162).** The relaxation layer needs
  `exp(t L) vec(rho_0)`, not the `d^2 x d^2` propagator. The new
  `numerics.propagation` module offers two backends: `"dense_expm"` (the
  historical per-point `scipy.linalg.expm(L*t) @ vec(rho_0)`, kept bit-for-bit
  as the reference) and `"expm_action"` (Al-Mohy & Higham 2011 via
  `scipy.sparse.linalg.expm_multiply`, stepping `tau_k = t_k - t_{k-1}` along
  the grid, dense or sparse `L`). `compute_relaxation_layer(...,
  trajectory_backend="auto")` chooses by a deterministic rule of `(L, t_grid)`
  alone and records the backend actually used in the new, defaulted
  `RelaxationResult.trajectory_backend` -- a switch is auditable, never silent.
  The rule: `n = d^2 < 64` stays dense (per-call overhead dominates there);
  otherwise the action is used only if its matrix-vector-product bound
  `sum_k min_m m*ceil(tau_k*||L - mu I||_1/theta_m)` -- an upper bound on
  SciPy's own `(m, s)` choice, verified by a counting probe -- is within
  `DEFAULT_ACTION_MATVEC_BUDGET` and below the dense estimate. Stiff
  generators therefore stay on the dense path instead of looping for hours;
  forcing `"expm_action"` on them raises `UnrepresentableTrajectoryError`
  before running. Measured (single-threaded BLAS, 80-point grid, damped
  transverse-field Ising chain): `n = 64` 0.08 s -> 0.02 s, `n = 256`
  2.9 s -> 0.09 s, `n = 1024` 120 s -> 2.6 s; dense-vs-action deviation
  <= 2e-14 (declared tolerance 1e-11). Both backends fail closed with
  `UnrepresentableTrajectoryError` on a non-finite `L*t`, a SciPy runtime
  warning or a non-finite propagator/state (the #156 semantics); the extreme
  #156 fixture fails closed on every backend in well under a second.
  `propagate_trajectory` refuses a non-finite `L` or initial state with
  `ValueError` before any shortcut (a zero-only grid used to hand a NaN
  state back), and the cost model saturates instead of raising on subnormal
  or near-overflow norms. Sparse generators are cost-compared like dense ones
  up to `DENSE_MAX_DIM = 2048`; above it an over-budget action is refused
  rather than densified (PR #176 review). The action backend never touches
  global random state: above ||A||_1 = 63.36 per call (condition (3.13) of
  Al-Mohy & Higham) SciPy's `expm_multiply` estimates matrix-power norms with
  the randomised `onenormest`, which draws from the caller's GLOBAL legacy
  `np.random` stream (measured: consumed on every such call). Each grid step
  is therefore split into sub-steps below that threshold, so SciPy always
  selects `(m, s)` from the exact 1-norm, results are bitwise independent of
  the global seed, and the matrix-vector-product bound is exact; benign grids
  (every step below the threshold) are not split and are unchanged.
  `RelaxationResult` additionally records the measured physical invariants of
  every propagated trajectory -- `trajectory_max_trace_error`,
  `trajectory_max_hermiticity_defect` and `trajectory_min_eigenvalue` (the
  positivity drift) -- as audit values without any repair; NaN for results
  without a trajectory. A non-finite `t_grid` is refused as an input error
  (`ValueError`). The shifted 1-norm that drives sub-stepping and the cost
  bound is formed as `(base, power-of-two scale)` and multiplied by `tau`
  only then, so a finite generator whose unscaled column sums overflow (two
  `1e308` entries in one column) is still propagated for a representable
  `tau` instead of being refused; the trace passed to SciPy is taken from the
  already-scaled matrix (PR #176 review). This
  CHANGES REPORTED NUMBERS for systems with `d >= 8` in the default path: the
  D5-D7 curves at round-off level (~1e-14), fitted quantities such as
  `beta_D` within the least-squares termination tolerance (`xtol = 1e-8`;
  measured <= 3e-8 relative, ~1e-6 of the BCa interval width) -- the same
  scale on which two BLAS builds of the dense path already differ. Every
  system with `d < 8`, including every anchor fixture, is unchanged
  bit-for-bit. No manifest field, schema, anchor
  or diagnostic definition changes; the backend is a deterministic function
  of the run inputs, so `input_hash` and `run_id` keep their meaning.
- **Trace-preserving generators can be restricted to the traceless operator
  space by an exact structural identity, with no eigenvalue-magnitude
  threshold (issue #113).** For column-stacked operators trace preservation IS
  `vec(I)^H L = 0`, so the traceless space `ker(vec(I)^H)` is invariant under
  `L` and contains every eigenvector with non-zero eigenvalue.
  `numerics.traceless.restrict_to_traceless` builds an explicit orthonormal
  basis `B` of that kernel -- off-diagonal matrix units plus the standard
  diagonal traceless generators, so no numerical rank routine is asked to infer
  a subspace whose defining left-null vector is known analytically -- and
  returns `L0 = B^H L B` together with the evidence that makes the reduction
  auditable: `invariance_defect = ||q^H L B||`, `reconstruction_defect =
  ||L B - B L0||`, and the two trace-preservation readings that admitted the
  input. A degenerate stationary manifold keeps its additional traceless zero
  modes, which a primitive that simply deletes small eigenvalues would erase.
  This CHANGES NO REPORTED NUMBER: no diagnostic is routed through the
  restriction yet, and the run manifest contract is unchanged.
- **Admission to that restriction is gated on both readings of
  `vec(I)^H L = 0` (PR #139 review).** The normwise ratio `||q^H L|| / ||L||`
  divides one number by the norm of the whole operator, so an entry taking part
  in no violated trace equation dilutes a violation elsewhere until the
  quotient is round-off -- measured on the 4x4 input `L[1, 0] = 1e300`,
  `L[0, 2] = 1`: ratio 1e-300, accepted at the default `tp_rtol`, while column
  2's trace equation has relative error 1, and the restriction returned for it
  carried `invariance_defect = 0.707`. The componentwise backward error of
  issue #130 is now applied here with exactly the comparison the certified
  eigensolver paths use, so one quantity is not measured two different ways.

### Changed
- **Migration: without `t_grid`, the relaxation layer now fits a different
  window, and the selected model and `beta_D` can change (PR #127,
  cross-family review LIO-04).** The default window is `[0,
  RELAXATION_HORIZON / gap]` (and the two-scale grid when a fast mode is not
  resolved), no longer the absolute `linspace(0, 10, 80)`. The two coincide
  only at `gap = 1`. Reproduction (`tests/test_pr127_default_window_migration.py`,
  one damped transverse-field site, `gap = 0.35`): the legacy window selects
  **M0, `beta_D = 0.75552`**; the default selects **M0, `beta_D = 0.753447`**,
  interval `[0.74726, 0.75827]` (`interval_method = "BC"`), the same on
  Windows x86-64 and Linux x86-64 to ~2e-10 relative (numpy 2.5.4 /
  scipy 1.18.1). Before the M2 identifiability fix below, this default
  selected an artefactual M2 at a platform-dependent `beta_D` (0.72143 /
  0.71738).
  **To keep the old numbers, pass `t_grid=np.linspace(0.0, 10.0, 80)`.**
  Which window produced a result is recorded in `RelaxationResult.t_grid_source`
  / `t_grid` and the interval estimator in `interval_method` (the "CI method"
  the review asked for; it already exists, issue #116). No manifest-schema change.
- **Model selection reports `INDETERMINATE` or falls back to the nested M0 when
  the AICc ranking is not resolved above the arithmetic (PR #127, cross-family
  review LIO-02/LIO-03).** The numerics platform probe (arm64) failed
  `test_d17_gap_coherence.py:271` because the D17 trace-distance curve of the
  phantom ladder is an exact single exponential to float64 precision, and the
  M0..M3b winner was decided by rounding: a 1-ulp perturbation of the operator
  flipped it from M0 to M3a in 7 of 25 seeds. `relaxation._select_model` now
  widens every candidate's AICc by how far its log-likelihood can move under
  (a) the rounding level of the data (`gamma_{d^2}` times the state scale,
  raised to the measured trajectory trace and Hermiticity defects, for the
  trace-distance curve; `gamma_{d^2} max|S|`, a lower estimate, for relative
  entropy) and (b) the solver: what the same candidate reaches when its
  optimisation is continued to float64 tolerances. The default `least_squares`
  tolerances stopped M0 on V3's trace-distance curve a factor 1.7e6 above what
  it reaches. Candidates that cannot be separated from the minimum are tied. A
  tie containing M0 selects M0, because every other candidate nests it. If M0
  was never a usable candidate (failed fit), the tied candidate with the fewest
  parameters is selected. If M0 was evaluated and excluded, the tie reports
  `MODEL_SELECTION_INDETERMINATE` (`"INDETERMINATE"`) in `aicc_model` /
  `linear_fit_model` with a NaN rate and interval method `"unavailable"`. The reported fits, parameters and AICc values are unchanged.
  After the change the 1-ulp probe gives M0 in 25 of 25 seeds. Changed winners
  on the validation systems: V2 trace distance M1 -> M0 and V3 trace distance
  M3a -> M0. Both are single exponentials, and V3's M3a had won only because
  M0 stopped early. No relative-entropy winner and no anchor changes.
- **Pre-registered study of the AICc sample size on non-uniform grids (PR
  #127, cross-family review LIO-02).** `benchmarks/pr127_car1_aicc_identifiability.py`
  (design and decision rule committed before the run) with result
  `benchmarks/results/pr127_car1_aicc_identifiability.json`: 40 seeds, CAR(1)
  noise `sigma = 1e-3`, `theta` in {0.05, 0.5, 2}, truths M0 and two-rate M2,
  uniform vs two-scale grid. On the two-scale grid the observed count `n_obs`
  selects the truth at least as often as `N_eff` in 6 of 6 cells, so the
  method is kept (rule: SUPPORTED). `N_eff` left 29-39 of 40 runs without a
  finite score. Truth M2 is selected in 40/40 at every `theta`. **Limitation,
  open:** truth M0 is selected only 8, 20 and 21 times in 40 at `theta` = 0.05,
  0.5 and 2, losing mostly to M1 and M2. At `theta = 0.05` the CAR(1) rate is
  not identifiable on this window: it is fitted within a factor 2 in only
  18/40 and 17/40 runs. The INDETERMINATE outcome above covers rounding- and
  solver-level ties and fired in 0 of the 480 study runs. A statistical
  indeterminacy rule is a separate decision and is not made here. On the
  uniform grid, which this PR leaves on `N_eff` (PR #157), truth M2 at `theta =
  0.05` is selected in 11/40 with `N_eff` and 40/40 with `n_obs`.
- **Resolvent and non-normality grid sweeps share one Schur decomposition above
  `n = 128` (issue #178, item 2).** D10, D10b, D11b and D13 evaluate
  `sigma_min(zI - L)`, or its reciprocal, on grids of one operator: 600, 1200,
  2 x 201 and 2 x 625 points. Measured at `d = 16` (`n = 256`, single-threaded
  BLAS, damped transverse-field Ising chain), those sweeps were about 90 % of a
  `diagnose()` call, which took 81.5 s. D10b and D11b refactorised the dense
  matrix with SuperLU for every point and ran a power iteration: on average 106
  steps, and 272 of the 1602 calls stopped at the 200-step cap with a
  `ResolventConvergenceWarning`, returning a lower bound. D10 and D13 took a
  dense SVD per point at every size.

  `numerics.resolvent.ShiftedSchurResolvent` follows the pseudospectrum
  algorithm of Trefethen (Acta Numerica 1999) and EigTool (Wright & Trefethen,
  SISC 2001):
  - the complex Schur form `L = U T U^H` is computed once, on the operator
    rescaled by an exact power of two (the #183 LAPACK guard);
  - `sigma(zI - L) = sigma(zI - T)` because singular values are unitarily
    invariant, and the smallest one comes from inverse Lanczos with full
    reorthogonalisation on `(zI - T)^{-1} (zI - T)^{-H}`, i.e. two triangular
    solves per step;
  - a converged Ritz value is accepted only if an independent fixed probe
    finds no larger Rayleigh quotient in three power steps (a Ritz residual
    alone can certify a subdominant mode when the start vector misses the
    dominant one; PR #189 review);
  - a point that fails that check, does not converge in 128 steps, or meets a
    non-finite intermediate (e.g. an overflowing Krylov norm for a Jordan-like
    operator) is recomputed by a dense SVD of the shifted triangle, so no value
    is a capped bound. A dominant mode orthogonal to both fixed vectors would
    still go unnoticed, as with any deterministic Krylov start.

  Result: `diagnose()` at `d = 16` takes **19.2 s instead of 81.5 s**, and the
  five sweeps the benchmark times (D10, D10b, both D11b curves, the D13
  radius) take 7.2 s instead of 55.8 s with the dense formulas. The values
  agree with the dense formulas to <= 1.8e-13 relative. Against the previous
  code path, every D10, D10b, D11b, D12 and D13 field of four operators
  (`n = 144` and `256`) agrees to <= 5e-12, with identical D13 membership
  decisions and D10b edge flags. The sweeps emit no
  `ResolventConvergenceWarning` any more. **Nothing changes for `n <= 128`:**
  every sweep there is its historical dense formula, bit-for-bit, so every
  anchor fixture is untouched. The single-point `resolvent_norm` is unchanged
  at every size. The largest remaining cost at `d = 16` is the transient layer
  (item 3, 6 s). `benchmarks/issue178_resolvent_profile.py` reproduces the
  comparison.
- **Dependency floors raised to the lowest TESTED combination: `numpy>=2.0`,
  `scipy>=1.13` (was `numpy>=1.24`, `scipy>=1.10`; issue #177).** The old
  floors were never tested and did not hold. On the declared minimum the
  spectral layer crashed (see Fixed), and after that fix the full suite still
  failed on older combinations. Measured 2026-09-29, full suite, Python
  3.10/3.11:
  - scipy 1.10.1, 1.11.4 and 1.12.0: two failures;
  - scipy 1.13.1 + numpy 1.26.4 and scipy 1.14.1 + numpy 1.24.4: one failure;
  - scipy 1.13.1 + numpy 2.0.2 and scipy 1.14.1 + numpy 2.0.2: all pass.

  The remaining failures are ulp-sensitive tests at the edge of float64
  resolution, not API breaks (tracked separately). A new `min-deps` CI job
  installs exactly the `pyproject.toml` floors on Python 3.10, derived by
  `.github/scripts/min_deps_constraints.py` and never hand-copied, and runs
  the anchors and the full suite. A floor can therefore no longer drift away
  from what is tested. The floors stay looser than Scientific Python SPEC 0,
  which would already allow `numpy>=2.2` and `scipy>=1.15`.
  **Migration:** environments pinned to NumPy 1.x or SciPy < 1.13 must
  upgrade before installing this version.
- **The Gaussian likelihood behind AICc is evaluated in log-RSS space, and an
  exact-zero RSS is now an explicit abstention (issue #135).** This is a
  METHODOLOGY change with user-visible consequences: it can reorder AICc,
  change which of M0..M3b is selected, and therefore change the reported decay
  rate for a given run. Three parts:
  - `gaussian_log_likelihood` evaluates the profile likelihood at the Gaussian
    MLE directly from `log(RSS)` via the new
    `numerics.norms.scaled_log_sum_squares`, instead of forming RSS in ordinary
    units. Residual series whose true sum of squares lies outside the float64
    range — a rescaled curve is enough — previously produced `0` or `inf` RSS
    and an unusable likelihood. The value is now scale-covariant, and
    likelihood *differences* between models are invariant under a common
    rescaling of the residuals, which is the quantity AICc actually consumes.
  - An exact-zero RSS has no finite interior MLE for the positive scale
    parameter, so the profile likelihood is `NaN` rather than an invented
    absolute epsilon variance. `fit_gls_ar1` reports this as
    `likelihood_degenerate=True` with `success=False`, `aicc()` then scores the
    model `inf`, and `parametric_bootstrap` refuses: a perfect fit yields no
    interval rather than a zero-width one. Passing an explicit positive `sigma`
    still gives a finite likelihood for zero residuals, which is the
    well-posed case.
  - Runs whose reported model or rate changes are those where the previous
    absolute-RSS path had over- or underflowed, or where the winner was chosen
    against a floored likelihood. Re-run any archived analysis whose selected
    model matters; the run manifest does not record per-model likelihoods, so
    the change is not visible in `input_hash`.

### Security
- **The release toolchain is installed from a hash lock, and a gate keeps it
  that way (code-scanning alerts #14/#15, OpenSSF Scorecard
  Pinned-Dependencies).** `pypi.yml` built and inspected the distribution PyPI
  receives with `pip install build twine check-wheel-contents` after
  `pip install --upgrade pip`: no version, no digest, so the toolchain was
  whatever the index served that minute. It now installs
  `.github/requirements/release.txt` (pip-compile `--generate-hashes`, Python
  3.12: 39 exact pins, 533 SHA-256 digests) with `--require-hashes
  --only-binary :all:`, and builds with `--no-isolation` so the locked
  setuptools is the backend -- an isolated build would have fetched an
  unpinned one. Measured locally: the
  wheel is file-for-file identical to an isolated build (setuptools 84.0.0 in
  both). Dependabot now tracks the lock directory, so the pins do not only age.
  `check_release_pins.py` (stdlib only, run by the Quality Contract on merge
  and head, and by `pytest` via `tests/test_release_pin_gate.py`) rejects any
  release-workflow `pip install` that is neither hash-locked nor a local
  `--no-deps` wheel, a lock entry without an exact pin or a well-formed digest,
  a lock that misses a top-level requirement or was compiled for another Python
  than the workflow runs, a locked backend below `[build-system] requires`, an
  unlisted workflow that publishes to PyPI, and an inline YAML value the parser
  would reject. That last check exists because this change's own first draft
  wrote `--only-binary :all: -r ...` inline, which is not valid YAML -- and the
  zizmor gate skipped the unparsable file with a warning and exit 0 (zizmor
  1.30.1), so the release workflow would have failed first on release day. A
  mutation probe kills 22 of 22 mutants of the gate. No runtime code, anchor,
  reported number or run-manifest field changes.
- **The release build is exercised on every pull request and proven
  reproducible on every run.** `pypi.yml` ran only on a published release or
  by hand, so its toolchain, build and QA gate were first tested on release day
  (both `release` runs for v0.5.0 failed, there on the not-yet-registered
  Trusted Publisher). Its `build` job now also runs as a dry-run on every pull
  request and every push to `main`, as PyPA's publishing guide recommends; only
  `publish` can upload, and only for a published release. Each run builds twice
  from the same commit with `SOURCE_DATE_EPOCH` set to the commit time and
  refuses to continue unless the wheels are byte-identical and the sdists
  content-identical (`.github/scripts/compare_dists.py`). Measured before the
  change: without the variable neither artifact repeated; with it the wheel was
  byte-identical, while the sdist still differed in gzip header, member mtimes
  and owner fields, because setuptools' sdist does not read `SOURCE_DATE_EPOCH`
  (pypa/setuptools#2133, open) -- so only those fields are disregarded. The
  artifacts' SHA-256 go to the job summary. `check_release_pins.py` now also
  checks every `release.in` specifier against the locked version (name coverage
  alone accepted `build<1.6` against a lock pinning 1.6.1), refuses markers,
  option lines and direct references in `release.in`, and recognises `uv`,
  `poetry`, `flit`, `hatch` and `pdm` publish commands. Mutation probe over both
  scripts: 38 of 38 mutants killed, controls green. Independent check of the
  published release: the PyPI files of 0.5.0 match their recorded digests, and
  a rebuild from tag `v0.5.0` reproduces every packaged file and all 103 sdist
  members; only the wheel's `Generator: setuptools (83.0.0)` line (and hence
  `RECORD`) differs from today's 84.0.0 -- the drift the lock now removes.
- **The release gate reads workflows structurally and fails closed on what it
  cannot read (PR #170 review).** Four review findings, each reproduced as a
  silent pass: a `pip install` split across a folded `>-` block, a
  `--no-deps "$BASE/pkg.whl"` install (pip also installs remote archives), a
  lock entry whose marker (`python_version < "3"`) keeps pip from installing it
  on 3.12, and a publisher spelled `twine  upload`. `check_release_pins.py` now
  decodes workflows with a strict, stdlib-only YAML subset reader -- block
  mappings and sequences, one-line scalars and flow collections, `|`/`|-`/`>`/
  `>-` blocks with YAML's folding rules -- and refuses anchors, aliases, tags,
  multi-line plain or quoted scalars, duplicate keys and tabs; a refused
  workflow fails the gate. Measured against PyYAML 6.0.3 `BaseLoader`: all ten
  workflows decode identically, and in 45,000 randomly mutated workflows plus
  40,000 generated block scalars no accepted input decoded differently or was
  rejected by PyYAML. Shell text is tokenised with `shlex`: a line naming
  `pip` and `install` without a recognised invocation (`bash -c "pip install
  x"`) fails, the local-wheel exception accepts only literal `dist/*.whl`
  paths, lock markers are evaluated for the lock's Python (`python_version`
  only; anything else fails), and publishers are found on tokens. Two further
  findings: `compare_dists.py` compares every sdist PAX record except the
  time and owner ones, and `pypi.yml` runs the second build in a fresh
  `git worktree` of the same commit instead of the first build's tree.

### Fixed
- **An M2 fit that the data do not identify no longer wins model selection
  (PR #127 option B; prereg `docs/prereg/2026-11-08_m2_identifiability.md`).**
  On the default window of one damped transverse-field site the second M2
  rate ran off to ~1e6 under `x_scale="jac"` (its Jacobian column is ~0
  there), explained only the point `t = 0`, stopped on `xtol` (status 3) at a
  platform-dependent point, and beat M0 by ~290 AICc units. Two changes:
  - M2 is optimised in its characteristic variables, amplitudes in units of
    `max|y|` and rates in units of `1/T` (`models.characteristic_x_scale`).
    Same amplitude invariance as `"jac"` (rates agree to <= 1.3e-9 for
    amplitudes 1e-150..1e40), and now also time-unit invariant: at a time
    unit of 1e9 the `"jac"` fit returned rates 30 % off as `success=True`.
    Every other model keeps `"jac"`.
  - A converged M2 is a candidate only if both rates lie in the window
    `ALPHA_SEED_FLOOR_FRAC / T <= beta <= 10 / dt_0` and its
    column-equilibrated Jacobian has condition `<= eps**-0.5`. (The upper
    bound is a grid-resolution limit, not a statement that the component is
    gone: on a noise-free curve a component at `beta * dt_0 = 12.7` is fitted
    to 2e-4.) Otherwise `FitResult.identifiable`
    is False, `identification_reason` says why, `aicc = inf`, and
    `_select_model` excludes it from every branch including the all-infinite
    and fewest-parameters fallbacks. New `FitResult` fields are additive and
    defaulted. The pre-registered bound `beta * dt_0 <= 1` was measured to
    refuse real interior optima (V1/V3/V4) and was amended; see the result
    note next to the prereg. Known limit: a component fitted at the edge of
    its flat profile (e.g. true rate 500, fitted 48-58 at `dt_0 = 0.127`) is
    not detected.
    **Amendment A1 (the bound `10 / dt_0`) was released by owner decision on
    2026-11-16 (E1116-11)**; it was a post-hoc methodology change of the
    prereg and had been held until then. Boundary check for that decision
    (two-rate curve `exp(-0.5 t) + 0.5 exp(-b t)`, `dt_0 = 0.127`,
    `b * dt_0` from 4 to 15, noise 0..1e-3, 190 cases): no correct M2 fit was
    refused inside the bound; above it 31 correct fits are withheld as
    `INDETERMINATE`; no case fell back to M0/M1/M3a/M3b; every selected M2
    reported the slow rate within 0.2 %; the gate verdict was identical in a
    time unit 1e6 larger in 190/190 cases. These counts are from a rerun with
    the shipped rounding level (`_curve_data_error`, as in `_dominant_rate`);
    the first scan passed the noise `sigma` as `data_error` (PR #193 review).
    Same counts; the winner is identical in 190/190 cases, the set of tied
    candidates differs in 32 (all at noise 1e-3, all `INDETERMINATE`).
  - The gate's column equilibration no longer squares raw Jacobian entries
    and leaves out the amplitude factors, which equilibration removes
    exactly (PR #193 review). Before, a resolved fit was refused as "zero or
    non-finite column" at time or amplitude units of 1e-170 or 1e170; the
    verdict is now the same for time units 1e-170..1e170, amplitude units
    1e-170..1e300 and both at 1e170.
  - On the example the scaled M2 converges to beta2 = 7.67 and loses on its
    own AICc (`N_eff` 4.7 <= k + 1); the former one-point endpoint (~1e6) is
    refused by the bound.
  - A refusal never silently moves the selection (review finding P1-1,
    option B5 of the 2026-11-07 dossier). The bound also refuses M2 fits
    whose SLOW rate is right; ranking without them fell back to M0/M1 and
    reported `beta_D` / `beta_D_linear` 20 % to 2.5x off (e.g. a driven,
    dephased qubit: `beta_D_linear` 1.93 against its Liouvillian gap 1.207).
    `_select_model` now reranks with each refused fit admitted at its
    would-be score (new defaulted field `FitResult.refused_aicc`); if the
    winner changes, the selection is `INDETERMINATE` (rate NaN), as for an
    unresolved tie. Dropping the bound instead was measured to let 4/50
    multistarts on the example reach an identified M2 that beats M0; that
    choice, and a profile-likelihood test, are left as methodology
    decisions.
  - The pre-registered multistart claim S7 ("no start yields an identified
    M2 that beats M0") is withdrawn: it was red on the macOS/Accelerate
    probe and on scipy 1.17.1, and a 2-ulp perturbation of the curve flips
    it on scipy 1.18.0. One start stops 2.345 log-likelihood units short of
    the common endpoint, where the residual `N_eff` is 5.399 instead of 4.707,
    i.e. above k + 1, so its AICc is finite and beats M0 by 217.6. The test
    now asserts what holds on every stack measured: all identified endpoints
    continue (residual model fixed) to one minimum whose `N_eff` is 4.461,
    below k + 1 with margin (amendment A2 of the prereg result). That a single
    fit's verdict depends on where the GLS iteration stopped is recorded as an
    open methodology point. The rounding-tie test no longer takes the AICc of
    rounding-level fits at their Geyer `N_eff` (5.11 vs 68.85 for the same
    candidate on two SciPy versions), which had made its tied set
    platform-dependent.
- **CAR(1) theta estimation returned NaN when the time UNIT made the smallest
  step tiny (PR #127 review, `car1.py:254`).** The upper search bound
  `log(1e3 / dt_min)` overflowed to inf for `dt_min` below ~5.6e-306 and the
  finiteness guard turned the estimate into NaN, so `fit_gls_ar1` switched to
  discrete AR(1) for the choice of unit alone, although the optimum (e.g.
  ~1e305 for a 40-point grid in units of 1e-306) is representable. The bound
  is now clipped to the largest `u` with finite `exp(u)`; on a clipped range an
  optimum within `chi2_1(0.95) = 3.84` (`-2 log L`) of that artificial edge is
  withheld (NaN) instead of reporting the clip as a rate. Wherever the ratio
  is finite the computation is bit-for-bit unchanged. Tests pin equivariance
  under a change of unit from 1e-306 to 1e300.
- **PR #127 against current `main`: one residual family, one likelihood, one count
  on non-uniform grids (four review findings; uniform grids bit-identical).** The
  jackknife holds the base fit's family (`fit_gls_ar1(residual_family=...)`): a
  deleted interior point used to switch that replicate to CAR(1), so the BCa
  acceleration mixed two estimators. `estimate_car1_theta` maximises the stationary
  likelihood the layer reports, first residual included and without recentering
  (objective from PR #157). On a non-uniform grid AICc counts correlation and
  variance for every candidate, the AR(1) fallback included, and uses the observed
  point count: with `N_eff` the correction was infinite on correlated residuals.
  Measured with known ground truth (40 seeds, default two-scale grid, CAR(1) noise
  at theta 2): truth M0, `p+2, N_eff` left 36-40 of 40 runs without any finite
  score, `p+2, n_obs` 0 of 40 and selected M0 in 29; truth two-rate, `N_eff` selected
  M0 in 40 of 40, `n_obs` M2 in 40 of 40. This CHANGES selected models and rates on
  non-uniform grids; `tests/test_anchors.py` is byte-identical to `main` and passes.
  The same change on uniform grids stays in PR #157.
- **Extreme relaxation-scale failures are now separated and fail closed (PR #127 review).** When a finite decay rate times a blind interval overflows, `_resolution_detail` legitimately represents the sampling ratio as `0.0` samples per e-folding; the disclosure formatter now maps that representation to its mathematical 100% decay limit instead of dividing by zero. The same review fixture also exposed a separate boundary: `L*t` may remain elementwise finite while `scipy.linalg.expm(L*t)` returns non-finite values at extreme float64 dynamic range. `_evolve` now refuses a non-finite scaled generator, propagator, or propagated state with `UnrepresentableTrajectoryError` instead of passing NaNs into entropy, fitting and uncertainty calculations. Tests isolate the resolution arithmetic from the matrix-exponential failure so neither can mask the other.
- **`residual_model` claimed a whitening for runs in which no fit succeeded
  (PR #127, round-21 external review).** `fit_gls_ar1` returns `success=False`
  from its flat-curve guard before it selects or applies any residual model,
  and the entry it returns carries `residual_theta_car1 = NaN` like a genuine
  CAR(1) fallback would. Measured on `rho_initial == rho_steady_state` over the
  two-scale grid: five unsuccessful fits, label `"car1_fallback_ar1"` —
  persisted audit metadata asserting an AR(1) whitening that never ran.
  Availability is now read off `success` first and the family classified only
  among successful fits; that run reports `"car1_unavailable"`, and a uniform
  grid on which no fit succeeded reports the new label `"ar1_unavailable"`
  instead of `"ar1"`. A run whose successful fits all fell back keeps
  `"car1_fallback_ar1"`.
- **CAR(1) theta estimation returned NaN for residuals whose raw sum of
  squares underflows float64, so the residual AMPLITUDE alone switched the
  whitening (PR #127, round-21 external review).** `estimate_car1_theta`
  tested degeneracy with `centred . centred <= 0` and `_profile_nll` squared
  the innovations directly. Measured on one 40-point series: `theta = 0.0885`
  at unit amplitude, a 4e-7 relative drift at `1e-150`, NaN at `1e-170` — at
  which point `fit_gls_ar1` fell back to discrete AR(1) and changed the
  whitening, `N_eff`, AICc and the bootstrap interval. Theta is
  amplitude-free (the profiled likelihood shifts by `n log c^2` under
  `r -> c r`), so the series is normalised to unit maximum before anything
  squares it and degeneracy is read off that maximum. Existing estimates move
  only at the estimator's own round-off floor: the profiled likelihood is
  flat near its minimum, so the 1-ulp perturbation the normalisation adds
  shifts the bounded argmin by ~1e-8 relative (measured 7e-8 on a 40-point
  series), three decades below the pre-fix amplitude drift. No anchor moves.
- **The relaxation layer re-solved the spectrum with a bare
  `np.linalg.eigvals` after the spectral layer had certified one (PR #127,
  round-21 external review).** `fastest_decay_rate` and the resolution guard
  each launched their own eigensolve of `L_super` — two per run — so where the
  primary complex driver had failed and `certified_eigvals` had succeeded only
  through its real-driver or Schur repair route, that call could repeat the
  original failure inside the relaxation layer, and where it did not fail it
  read rates off the rejected primary spectrum rather than the one D1 was
  certified on. `compute_relaxation_layer` takes `eigenvalues=`;
  `diagnose()` forwards `SpectralResult.eigenvalues` next to the gap, and a
  direct caller who omits both gets both from one spectral-layer call. Zero
  eigensolves now run in the relaxation layer of `diagnose()`. Passing `gap`
  alone keeps the historical fresh solve. The forwarding is gated on the
  certificate (PR #154 review): when the zero-mode certificate is applicable
  but unresolved -- the predicate under which D1/D3/D4 are withheld -- the
  candidate spectrum is not handed over and `spectrum_resolved=False` tells
  the layer to derive nothing from it: legacy window, no resolution guard, no
  eigensolve of its own, and `samples_per_fast_efolding` plus the three
  `worst_resolved_*` fields NaN. Measured on the stiff four-level network at
  fast rate `1e8`: before the gate the report named a specific missed mode
  and interval read off exactly the spectrum D1 had just been withheld for.
  The gate also covers a caller-supplied `t_grid` (PR #154 review, round 2):
  that path used to skip the spectral layer entirely, so the resolution guard
  launched a bare eigensolve and persisted the same `1e8` mode with its
  warning. Whenever the caller supplies neither `eigenvalues` nor a
  `spectrum_resolved` verdict, the layer now runs the spectral layer once and
  reads both from it; passing `eigenvalues` alone counts as the caller's
  assertion that they are trustworthy, and `spectrum_resolved=True` without
  `eigenvalues` is refused with `ValueError` (round 3) rather than re-solved.
- **The persisted report could not say WHICH mode `samples_per_fast_efolding`
  described (PR #127, round-21 external review).** The value is the minimum
  over all modes, so on three separated timescales it belongs to the
  intermediate mode, not the fastest one — the mode the warning names, but
  the warning is not persisted. `RelaxationResult` now carries
  `worst_resolved_rate`, `worst_resolved_blind_interval` and
  `worst_resolved_blind_start`, the three values the warning is built from;
  the field name `samples_per_fast_efolding` is kept for compatibility and its
  documentation corrected. Additive, defaulted to NaN.
- **Four tests no longer assert accuracy below the float64 rounding level (issue #180).**
  Test and CI change only. No library code, reported number, anchor or manifest field changes.
  - `test_stiff_network_keeps_the_known_slow_mode_without_zero_filter[1e12]` used to assert
    `gap == 1.074e-5`, a value the data do not determine.
    - The competitor is the slow population pair at `Re = -1.839e-5`, only `7.65e-6` away from
      that mode. Its LAPACK first-order error estimate (`eps * ||A||_1 / s`, LAPACK Users'
      Guide section 4.8) is `3.6e-4`.
    - The reduced operators of NumPy 1.26.4 and 2.5.3 differ in 5 of 225 entries. Four differ
      by one ulp; the fifth is rounding noise around an exact 0. That put an eigenvalue at
      exactly `0.0` (gap `-0.0`) on 1.26.
    - Neither build resolves the pair. Where the old assertion passed, 2.5.3 returned the real
      values `-2.24e-5, -3.52e-5` instead of `-1.839e-5 +- 9.69e-6 i`.
    - 19 % of random one-ulp perturbations flipped the old assertion.
  - The test now asserts:
    1. The coherence block is decoupled by exact zeros (checked bit for bit). Its 12
       eigenvalues match the closed form `-(Gamma_i + Gamma_j) / 2` to `1e-12`, and the slow
       mode is retained. The gap therefore cannot exceed the true slow mode, which was the #113
       failure.
    2. Anything that outranks the slow mode lies within `n` times that estimate of the
       closed-form population pair. The factor `n` covers the formation error of `B^H L B`.
    3. `gap == 1.074e-5` holds exactly wherever that same band is narrower than the separation.
       A parameter pins which regime each rate falls in.
  - Under that band only 1e8 is arithmetically determined. 1e10 still computes the exact gap on
    every build measured, but the bare estimate cleared the separation by only 1.7x, and 16-ulp
    perturbations then flipped it in up to 59 of 400 runs. 1e10 therefore moves to the
    undetermined branch, where claims 1 and 2 still apply in full.
  - No failure in 4 perturbation regimes x 3 rates x 400 runs (up to 16 ulp in every entry).
  - Mutation check: five of six injected regression classes are caught at every rate. The
    sixth is a stationary zero reappearing inside the population block. At 1e10 and 1e12 it is
    caught only by the module's invariance and reconstruction defect tests, because float64 does
    not separate it from the unresolved pair there.
  - `test_resolvent_layer_scaled_fields_invariant_under_rate_rescale` compared the RATE-VALUED
    `pseudospectral_abscissa` with a dimensionless `atol=1e-12`. The root cause is not a tie
    effect, as #180 suspected.
    - On both fixtures the abscissa is the grid node on the stationary eigenvalue. Its exact
      value is 0 and its computed value is round-off of `~eps * ||cL||`. At `c = 1e10` that
      was `1.157e-16 * rate_scale = 1.907e-6` on SciPy 1.12.
    - The tolerance is now `ATOL_INV * rate_scale`, the same 1e-12 in the operator's own units.
      That is below `1.2e-8` of one grid spacing, so it still pins which node was selected.
    - A third fixture (strongly driven, weakly dephased qubit) has abscissa
      `5e-4 * rate_scale`. Without it the "scales by c" check carried no signal: a build that
      dropped the rate unit failed only through a `1e-16` rounding residue.
  - Both #180 tests pass on NumPy 1.26.4 / SciPy 1.12.0 (where both failed before) and on
    NumPy 2.5.3 / SciPy 1.18.1.
  - New non-required CI job `test-numerics-platform` (#180 item 3). It runs the anchors and the
    full suite on two more BLAS stacks:
    - `macos-14`: NumPy and SciPy both link Apple Accelerate, verified in the job's own
      `show_config` output.
    - `ubuntu-24.04-arm`: OpenBLAS with its arm64 kernels.
    QuTiP is installed so that no anchor is skipped.
  - Its first run found two more tests of the same class, both now fixed:
    - `test_exactly_cancelling_large_column_is_no_longer_refused` checked its overflow premise
      through the platform `@`. Accelerate keeps several partial sums and returns `0j`, so the
      premise is now checked with a sequential `np.add.accumulate`.
    - `test_the_issue_150_fixture_is_admitted_because_its_defects_are_round_off` required the
      invariance defect to sit on its projection bound to `rel=1e-12`. With FMA the residue of
      `1e300/sqrt(3)` survives the cancellation (`1.3964842080734432e+283`, reproduced bit for
      bit with `math.fma`). That is `0.044` arithmetic units, and the identity is now asserted
      to one unit.
  - The probe's first full-suite run found a third class: spectra compared after
    `np.sort_complex`.
    - `sort_complex` orders by real part first, so a conjugate pair whose exact real parts are
      equal is ordered by its rounding.
    - On Accelerate, `-0.3000000000000003 +- 0.954i` came back against QuTiP's
      `-0.2999999999999998 -+ 0.954i`, and the QuTiP oracle failed by `1.9`.
    - The fix is a shared `conftest.assert_spectra_match`, which compares eigenvalue multisets
      order-free. It decides whether any pairing satisfies the `assert_allclose` criterion,
      using a perfect matching on the feasibility graph (`linear_sum_assignment`, the same
      primitive `numerics.conditioning` uses).
    - It replaces all seven order-dependent spectrum comparisons in the suite, including the
      rounded-sort-key workaround in `test_metamorphic_spectral.py`, which only moved the tie to
      the rounding boundary.
    - `tests/test_spectra_matching.py` pins the helper on the exact macOS values, on
      multiplicity, and on a tie in total distance.
    - `benchmarks/issue117_zero_mode_conditioning.py` pairs its "spectrum drift" the same way.
  - The Linux arm64 probe found a fourth case.
    - `test_issue183_a_genuine_split_is_not_merged[split=1e-14]` asserted the per-mode
      reciprocal condition `2 sqrt(split)` to a fixed `rel=2e-2`.
    - A backward error `e` acts on that block like `split -> split + e`, so `ds/s ~ e/(2 split)`.
      One unit (`eps * ||L||_2`) is already 2.2 % at `1e-14`, which put the old tolerance at
      0.90 units. OpenBLAS arm64 returned `2.0400567e-07`, which is 0.90 units off.
    - Measured over seeds, bases and 1- and 4-ulp perturbations, the deviation stays below 1.5
      units. The tolerance is now 4 units: 8.9 % at `1e-14`, and tighter than before at `1e-13`
      (0.89 %) and `1e-12` (0.089 %, previously a lax 90 units).
  - `pyyaml` joins the `dev` extra, for the same reason `jsonschema` is there.
    `test_reader_matches_pyyaml_live`, the cross-check of the release gate's own workflow-YAML
    reader against PyYAML, was skipped on every CI run (`could not import 'yaml'`). The gate
    itself stays dependency-free.
- **Zero-cluster conditioning is now basis invariant on defective repeated modes (issue #168).**
  The audit-only #117 instrument previously formed `sigma_min(Y^H X)` from eigenvectors returned
  by `?geev`. For a defective repeated eigenvalue no eigenspace of that dimension exists, so a
  unitary re-expression of the same Jordan-block fixture moved the reported condition from
  `0.000000` to `1.000000` and flipped its audit verdict. A multi-mode zero cluster is now
  reordered in a complex Schur form with LAPACK `xTRSEN`; after reordering the code solves
  `T11 R - R T22 = T12` and reports the reciprocal projector 2-norm
  `1/sqrt(1 + ||R||_2^2)`. `xTRSEN.S` itself is deliberately not reported as that value: LAPACK
  defines it with `||R||_F` as a lower bound. Multi-mode zero clusters now return
  `CLUSTER_ONLY`: cluster condition, residuals, separation and trace defect remain evidence, while
  scalar first-order eigenvalue-displacement estimates are withheld because semisimple versus
  defective multiplicity cannot be decided safely from numerical proximity. The Schur spectrum
  must also agree mode-for-mode with the spectrum the report carries before a multi-mode projector
  is published; a same-size but numerically different Schur cluster now fails closed as
  `schur_cluster_mismatch`. Simple zero modes retain the scalar path. Audit only: no D1-D24
  number, filter, certificate, mechanism verdict or
  run-manifest field consumes this evidence; MANIFEST_SCHEMA therefore remains unchanged.
- **A conditioning audit called without `zero_tolerance` now abstains instead of answering
  `BENIGN` (PR #173 review).** `zero_mode_conditioning(L)` used to turn the missing cutoff into
  an internal NaN; every ordered comparison with NaN is False, so the scalar path could only say
  `BENIGN` -- measured for `diag(0, -1, -1, -2)`, which is not trace preserving (defect `1.414`).
  The zero set was then chosen by proximity, which a defective double root split by
  `~sqrt(eps) * ||L||` makes basis dependent: the exact issue-#168 Jordan pair gave
  `CLUSTER_ONLY` (two modes) in its plain basis and `BENIGN` (one mode, `s = 3.6e-8`) under a
  unitary re-expression. A call without a cutoff now returns the new verdict `ABSTAIN`
  (`reason="zero_tolerance_not_supplied"`, `cluster_size=0`): smallest eigenvalue, its magnitude
  and the trace defect as observations, every zero-set figure NaN / JSON null,
  `conditioning_limited=False`, `displacement_explained=None`. This withdraws the round-8
  contract under which `displacement_explained` still answered from a default call.
  **Breaking (public API):** a caller that relied on a verdict from a default call must now pass
  `zero_tolerance` or handle the new `ABSTAIN` verdict. Known limit: with a finite cutoff below
  the defective split the issue-#168 pair still differs by basis (`CLUSTER_ONLY` vs
  `CONDITIONING_LIMITED`, never `BENIGN`); fixed by the #183 entry below. With a
  cutoff, `BENIGN` is now issued only when `budget <= zero_tolerance` is TRUE, so a NaN budget
  can no longer fall through to it. The spectral layer always supplies its certified cutoff, so
  no `SpectralResult`, D1-D24 value or manifest field changes. Two round-3/8 regression tests
  that need `np.longdouble` wider than float64 now skip where it is not (Windows/MSVC).
- **A finite cutoff below a defective split no longer decides the audited zero set by basis
  (issue #183).** With a cutoff below the `~sqrt(eps * ||L||)` split of the issue-#168 Jordan
  pair, the plain basis returned the double root exactly and the cutoff admitted both modes
  (`CLUSTER_ONLY`, two modes), while a unitary re-expression split it to `+-1.5e-08` and the
  empty-cutoff fallback conditioned ONE root (`CONDITIONING_LIMITED`,
  `reciprocal_condition = 3.07e-08`) -- measured for every cutoff from `0` to `1e-8`. The audit
  already kept "every mode the solve cannot separate" together, but decided that with the #108
  round-off band, a FORWARD-error band that describes well-conditioned modes only. Two computed
  eigenvalues now also count as unresolved when their midpoint lies in the pseudospectrum at one
  unit of round-off, `sigma_min(L - m I) <= eps * ||L||_F`, and the selected group (cutoff or
  fallback) is closed transitively under that relation. `sigma_min` is unitarily invariant and
  scale covariant, so the grouping is too. The resolution is not tuned: 1000 random unitary
  re-expressions of Jordan blocks (order 2-3, `d = 2..4`) measured the representation round-off
  at `<= 0.54 * eps * ||L||_F`, and the PR #127 fixture -- a genuine `1e-14` split the audit
  exists to explain -- sits at `18.4` and stays `CONDITIONING_LIMITED` in every basis. Only
  neighbouring pairs are tested directly (a third eigenvalue at the midpoint would otherwise
  join them), and the SVD is skipped only where a RIGOROUS bound decides: for a diagonalisable
  operator the resolvent is `sum_j P_j / (lambda_j - z)` with `||P_j|| = 1/s_j`, so
  `sigma_min(L - z I) >= 1 / sum_j 1/(s_j |lambda_j - z|)` -- the inequality behind the
  pseudospectral Bauer-Fike inclusion (Embree & Trefethen 2001; Trefethen & Embree 2005). A point
  is certified resolved when that bound exceeds the resolution by `CONDITIONING_AGREEMENT_FACTOR`
  (headroom for the error in the COMPUTED `s_j`, `lambda_j`); a property test over 30 random
  dense, strongly non-normal and GKSL operators pins `bound <= sigma_min`. The one-term estimate
  `min(s) * |gap| / 2` used in the first revision of this fix is not a bound -- it overstates
  `sigma_min` by `50x` beside an order-8 Jordan block -- so it is gone. On physical generators no
  SVD is taken and nothing changes (pinned by a counting test; single-thread timing of the audit
  at `d = 4/8/12` matches `main` within noise, the cost being `?geev` and the eigenvector
  normalisation as before).
  The Schur agreement gate is aligned with the same notion. It required the independent Schur
  spectrum to agree with the report's MODE FOR MODE inside the #108 round-off band, which a
  defective pair cannot meet (`?gees` and `?geev` place its `+-sqrt(eps)` roots differently) and
  which a strongly non-normal operator's separated modes need not meet either (the `-1` mode of
  the 1e6-scaled block below came back `4.3e-11` apart against a band of `2.2e-13`). The strict
  pairing is still tried first and is unchanged; only when it fails, the pairing is retried with
  "agrees" meaning "the arithmetic cannot separate them" -- for a cluster column against any
  member of that column's unresolved COMPONENT of the cluster (members the arithmetic does
  separate are not interchangeable), for a complement column against that mode -- and it must
  still be a bijection. A Schur spectrum the arithmetic DOES separate from the report's, inside
  the cluster or out of it, is still refused (pinned). The issue-#168 pair is now `CLUSTER_ONLY`
  with two modes in every basis at every cutoff below `1`: 1400 of 1400 rotation/cutoff pairs,
  where the strict gate had answered `UNAVAILABLE (schur_cluster_mismatch)` in 21 -- also
  reached by cutoffs above the split on `main`. An order-3 Jordan block (`d = 3`) is kept whole as
  a three-mode cluster in every basis.
  Two pinned fixtures change. A 1e15 diagonal similarity of a random 9x9 moves from a scalar
  claim to none: its `solver_forward_estimate = 1.22` exceeded the selected eigenvalue `0.608`,
  i.e. as written no zero set is resolvable there. A 1e6-scaled near-defective block moves to
  `CLUSTER_ONLY` with three modes and the exact projector condition `1.0` (the operator is block
  diagonal) at both of its cutoffs and in every basis: before, the narrow cutoff published scalar
  evidence whose `s` five unitary re-expressions moved from `1.0` to `0.077`, and the wide cutoff
  was `UNAVAILABLE` in 69 of 100 re-expressions and `CLUSTER_ONLY` in 31. Audit only: no D1-D24
  value, filter, certificate, tier or manifest field reads this evidence; MANIFEST_SCHEMA remains
  unchanged.
  Every LAPACK call of the audit (`eig`, `schur`, `svdvals`) is now made on the operator rescaled
  by an exact power of two to unit size, with rate-valued results scaled back by the same factor.
  The CI's Python 3.11 job (NumPy 2.4.6, SciPy 1.17.1, scipy-openblas 0.3.31) returned the
  eigenvalues of the packaged two-level generator times `1e200` near `1e138` -- `xGEEV` scaled the
  operator down and failed to scale the eigenvalues back (`DLASCL ... illegal value`) -- which the
  old audit did not notice (it compared eigenvectors only) and the resolution closure correctly
  read as an unresolved spectrum. The rescaling is exact in binary floating point; pinned at
  `1e-200`, `1e200` and `1e300`, and verified on Python 3.11 at the declared floors
  (NumPy 2.0.2, SciPy 1.13.1) and on current NumPy/SciPy.
  The resolution test is bounded. Healthy generators -- including non-reciprocal (skin-effect)
  hopping chains up to `d = 12` -- spend no SVD, but an adversarial `D A D^-1` with a `1e8` spread
  leaves the resolvent bound unable to certify anything and spent 251 SVDs at `n = 64`, a count
  that grows with `n`; since the spectral layer runs this audit by default, an audit may now spend
  at most `_SVD_BUDGET = 64` evaluations (a compute budget, deterministic, about a fixed multiple
  of the audit's own eigendecomposition) and otherwise ends as `UNAVAILABLE`
  (`resolution_budget_exhausted`), fail-closed. The whole test suite peaks at 20, the 1400-pair
  rotation sweep at 3. Measured SVDs are also reused: `sigma_min(L - z I)` is 1-Lipschitz in `z`,
  so a probe settles every nearby point it decides either way (pinned against fresh SVDs).
- **`scipy.linalg.sqrtm`'s extended-precision result no longer reaches NumPy
  linalg (issue #177).** Up to SciPy 1.14, `sqrtm` returns a complex input's
  root as `complex256` (scipy/scipy#18250). `np.linalg.eigvalsh` rejects that
  dtype, so D2 (GNS gap) failed with `TypeError: array type complex256 is
  unsupported in linalg`. All three `sqrtm` calls in `diagnostics/spectral.py`
  now go through `_sqrtm_double`, which casts to double precision. The new
  floor `scipy>=1.13` still upcasts, so the cast is required, not legacy. No
  reported number changes: the extra precision was discarded by the next
  float64 operation anyway.
- **Dense and sparse Liouvillian builders now fail closed when finite inputs overflow during generator assembly (issue #152).** Input finiteness alone did not prevent derived expressions such as `H_jj - H_kk`, `L^dag L`, Kronecker products, or finite-rate scaling from producing `NaN`/`inf`; e.g. `H = diag(1e308, -1e308)` passed the input gates and could return a non-finite generator. Both builders now assemble inside a bounded floating-point warning context and apply one shared exact output-finiteness guard. The sparse path canonicalises duplicates on a copy and checks only stored data, so the check remains O(nnz) and never densifies. Large but representable generators remain accepted. No manifest/schema field changes and no reported value for a representable generator changes.
- **Relaxation trajectories now fail closed when dense propagation leaves the representable
  float64 domain (issue #156 trajectory slice).** A finite Liouvillian and finite time do not
  guarantee that `L*t`, `scipy.linalg.expm(L*t)`, or the action of that propagator on the
  initial state remains finite. `_evolve` now raises `UnrepresentableTrajectoryError` at each
  of those boundaries instead of allowing NaN/inf to enter entropy, model fitting or
  uncertainty calculations. This is deliberately independent of PR #115's gap-scaled-grid
  and resolution-warning methodology; no time-grid policy, fit, diagnostic definition,
  manifest field or schema changes here. The existing dense propagation formula is unchanged
  for representable inputs; issue #162 separately replaces full-matrix `expm` with an
  exponential-action backend.
- **The overflow fallback of `scaled_column_sums` now answers exactly instead
  of abstaining (issue #151).** When `math.fsum` overflows on an intermediate,
  the column used to be split into two exponent bands at `2**512`, each rounded
  on its own, and the interim fix made that fallback return `nan` whenever a
  band had lost a residual it could not carry across the boundary.
  `_fixed_point_sum` replaces the bands with a long (Kulisch-style) fixed-point
  accumulator: every finite float64 is an integer multiple of `2**-1074`, so
  the sum is one exact Python integer and is rounded to float64 exactly once,
  ties to even. That rounding is done in integer arithmetic rather than by
  `int / int`, whose small-int fast path double-rounds on x87 hardware
  (python/cpython#142449). `fsum` remains the fast path and every input it can
  sum is answered bit for bit as before; the accumulator agrees with it on all
  3000 differential cases, 30% of them exact ties -- stated precisely: CPython
  documents `fsum` as accurate to under 1 ulp and "typically" correctly
  rounded (double rounding on x87 builds), and on the IEEE-754 double hardware
  this package is tested on the two agree. The construction is the standard
  library's own precedent, `statistics._sum`, which buckets `as_integer_ratio`
  numerators by power-of-two denominator. The fallback answer is independent
  of input order (measured over 50 permutations), and a non-finite addend
  reaching it decides the answer as `fsum` would (`inf`, `-inf`, `nan`)
  instead of raising from inside the accumulator. Measured on 20000 columns
  forced into the fallback (adversarial tails spanning the whole exponent
  range): the band fallback abstained on 13172 and was never wrong; the
  accumulator abstains on none and is exact on all. The motivating column
  `[7e307]*3 + [-7e307]*3 + [2**513] + [-2**511]*4 + [1e-300]` now sums to
  `1e-300`, so the 144x144 operator built from it is refused at `tp_rtol=0` by
  the trace-preservation gate for its true defect and ADMITTED at the default
  tolerance, where the interim fix refused it at every tolerance as "not
  representable". The two tests that pinned the abstention contract are
  replaced by the stronger one: no abstention, correctly rounded, over the
  whole range. Physical generators never reach this path (unchanged
  `test_a_legitimate_stiff_generator_never_reaches_the_band_fallback`), so no
  reported number moves and the run manifest contract is untouched.
- **`restrict_to_traceless` now enforces the audit numbers it used to only
  report (issue #150).** `invariance_defect` and `reconstruction_defect` were
  documented as "should be at round-off" and read by no gate. They are not free
  quantities: with `B` an orthonormal basis of `ker(q^H)`, `||q^H L B|| <=
  ||q^H L||` (a projection cannot outgrow its vector) and `L B - B (B^H L B) =
  q (q^H L B)` (because `I - B B^H = q q^H`), so the reconstruction defect
  EQUALS the invariance defect in exact arithmetic and both are fixed by the
  trace defect the admission gates already bound. The new postcondition checks
  exactly these two identities, up to the rounding of forming them --
  `reduction_rtol * (eps * ||L||_F + d**3 * 2**-1074)`, the standard model
  with its gradual-underflow term -- and fails closed otherwise; no second,
  slightly different trace threshold is introduced. `reduction_rtol` is a new
  keyword defaulting to the existing `ZERO_MODE_EPS_FACTOR` (1e3), not a newly
  calibrated number. Measured: across random GKSL generators with `d <= 16`
  over rate scales 1e-300..1e300, and with `d` up to 32 at scales 1e-300, 1
  and 1e300, both identities hold to at most `0.9 * eps * ||L||_F`, with no
  loss of margin as `d` grows; the issue's own fixture (`1e300 - 1e300 + 1` in one trace
  equation) is ADMITTED, its reconstruction defect being `1.34 * eps *
  ||L||_F` -- rounding, not a non-invariant subspace -- and the same gate
  refuses it once `reduction_rtol` is set below that measured excess. The
  underflow term is needed: a legal `d = 2` generator at scale 1e-318 carries a
  reconstruction defect of whole subnormals while `eps * ||L||_F` underflows to
  zero. Fault injection shows both gates bite: a basis spanning the trace
  direction instead of a traceless one is refused as "not invariant", a basis
  scaled by 1.2 as a projection-bound violation, and NaN/inf readings refuse
  rather than compare false -- finiteness of every reading and of both
  limits is checked explicitly before any comparison, because a
  ``not (x <= bound)`` form admits an infinite reading against a limit that
  has itself overflowed to ``inf`` (PR #169 review, Codex P2). The applied bound is recorded on the result as
  `TracelessRestriction.reduction_tolerance` (a new trailing field with
  default `0.0`, the value for `d = 1`), so an admission is auditable against
  the numbers it admitted. No diagnostic consumes the restriction yet, so no
  reported number moves and the run manifest contract is untouched.
- **Stacked pull requests now carry two independent evidence planes:
  proposed-merge evidence in the existing required contexts and submitted-head
  evidence in additional jobs (issue #159 follow-up).** CI, QuTiP and Quality
  Contract accept PRs against arbitrary base branches. On `pull_request`, the
  historical required jobs deliberately retain GitHub's default synthetic merge
  ref so branch protection still validates the proposed integration state; new
  `*-head` jobs explicitly checkout
  `github.event.pull_request.head.sha` to prove the submitted subject state
  independently. The Python matrix therefore runs 3.10-3.14 on both states and
  QuTiP runs 3.11/3.12 on both states. The workflow contract binds these
  semantics to concrete PR-reachable, dependency-free jobs and adversarially
  rejects path/type suppression, comments, fake ref/use strings, block-scalar
  payloads (including indentation/chomping indicators), trigger-name
  impersonation outside top-level `on:`, and conditional/dependency skip
  paths. Main branch-protection context names, read-only permissions and
  full-SHA action pinning remain unchanged.
- **Documented agent branches now receive exact-head verification (issue #159).**
  `AGENTS.md` defines `claude/**`, `codex/**` and `bot/**`, but the main CI and
  QuTiP workflows previously triggered branch pushes only for `claude/**`,
  while Quality Contract triggered no agent branch pushes at all. Stacked Codex
  PRs whose base was not `main` could therefore have zero required workflow
  evidence indefinitely. CI, QuTiP and Quality Contract now cover every
  documented agent prefix, and `.github/scripts/check_agent_branch_triggers.py`
  reads those prefixes from `AGENTS.md` and fails the quality gate if workflow
  trigger coverage drifts again. Main branch-protection semantics are unchanged.
- **GLS optimiser residuals are divided by the curve's own scale, and fall
  back to the raw residuals where that rescaling is not representable (issue
  #124, PR #134).** Rescaling makes SciPy's termination amplitude-invariant
  for a model whose amplitude is not a fitted parameter: `1e-40*exp(-1.3 t)`
  no longer returns its seed rate as a converged fit. For a FREE amplitude
  parameter that alone was not enough -- its Jacobian column outweighs the
  rate column by the curve's scale, and `_fit_with_model("M0")` returned its
  seed rate with `success=True` at 1e-40 and 1e+40 -- so `least_squares` now
  scales each variable by its Jacobian column norm (`x_scale="jac"`, PR #134
  round 4). Measured on M0 with 1e-3 noise: the same rate to 1e-8 relative at
  every scale from 1e-150 to 1e100. Outside that range the limits below still
  apply: at or below ~1e-155 the fit falls back to the raw residuals (announced),
  and above 1e100 the model magnitude guard (`_MODEL_CLIP = 1e100`) binds
  (measured: `success=False` at 1e150). Because the
  variable scaling applies at every scale, fitted values can move within the
  optimiser's tolerance for curves at unit scale too.
  SciPy's finite-difference probes, however, step in absolute parameter
  units, so for a tiny scale the rescaled residual, Jacobian or cost can leave
  float64 -- measured at `max|y| = 5e-324` (the #147 fixture) and, through
  `_fit_with_model("M0")`, at 1e-150 and 1e-310, where the fit was reported
  unsuccessful and dropped from AICc selection. A floating-point exception
  raised by the rescaled arithmetic itself (the division, the whitening, or
  SciPy's own computation on the rescaled values -- NOT the evaluation of the
  model, which keeps the caller's floating-point policy) or a non-finite
  cost/residual/Jacobian of the rescaled solve now sends that iteration to the
  raw residuals, evaluated exactly as before #124, with a `RuntimeWarning`
  stating that the #124 invariance does not hold for the curve. A finite
  rescaled solve that did not converge, and an exception with no
  floating-point event, are still reported unsuccessful. For a FREE amplitude
  parameter at `max|y| >= ~1e150` the fallback fires as well (measured at
  1e150, 1e200 and 1e300; a fixed-amplitude model does not fall back there and
  fits rate 1.3) and the fit fails closed exactly as on main (`success=False`),
  without leaking the private exception that an earlier revision of this fix
  raised there (PR #134 review). Unlike main, such a fit now emits the fallback
  warning. It has the dedicated category
  `liouscope.fitting.gls.AmplitudeRescalingFallbackWarning`, a `RuntimeWarning`
  subclass, so a caller running with `-W error` can filter it by class. Raw residuals, rho, sigma and
  the likelihood remain in the caller's data units.
- **The AR(1) lag-1 autocorrelation is formed from residuals normalised by an
  exact power of two (PR #134, round-3 review).** `ar1_correlation` took its dot
  products on unscaled residuals, which underflow to 0 below ~1e-162 -- the
  corrected rho then collapses to its floor `1/(n-3)` -- and overflow to NaN
  above ~1e154. Measured through `fit_gls_ar1` with `n_iters=3` on one AR(1)
  correlated curve: rho 0.012987 at 1e-170, 0.44637 at 1e0 and NaN with
  `success=False` at 1e160. Scaling by `2**k` is exact, so rho is bit-identical
  wherever the old computation stayed in range (200/200 random series between
  1e-100 and 1e100). An entry that the normalisation pushes below the normal
  range underflows harmlessly; that underflow no longer raises under a
  caller's `np.errstate(under="raise")` (round-4 review: `[1e150, 1e-200]`
  raised `FloatingPointError`, main returns -0.5). Overflow and invalid
  operations keep the caller's policy.
- **The trace-preservation defect overflowed on the way to a column sum that is
  exactly zero (issue #139, P2 review).** `trace_preservation_defect` assembled
  `vec(I)^H L` with an ordinary matrix product, which accumulates in ordinary
  units. Measured for `d=16` with `+2.5e307` in eight trace rows of one column
  and `-2.5e307` in the other eight: the product returned `inf+nanj`, the
  defect came back `nan` beside a representable Frobenius norm of `1e308`, and
  `restrict_to_traceless` refused a generator whose trace equation is exactly
  zero. The new `numerics.norms.scaled_column_sums` sums each column, and each
  component of it, with `math.fsum`, which is exact over the whole float64
  range; its only failure is an intermediate that leaves the range, and that is
  order-dependent. Only then does it fall back to two exponent bands split at
  `2**512`, where neither band can overflow or underflow, so no addend is
  sacrificed.
  Three earlier review rounds took the same class one level at a time --
  overflow between columns, a shared scale for real and imaginary parts, then
  underflow of a small addend under a common scale -- and the third made the
  pattern the finding: a power-of-two scale SHIFTS the representable window, it
  does not widen it, so any addend below `max * 2**-1074` dies before the
  accumulation starts, while a smaller scale brings the overflow back. Measured:
  `[1e300, -1e300, 1e-300]` returned 0 instead of `1e-300`, and
  `restrict_to_traceless(..., tp_rtol=0)` accepted a generator that is not trace
  preserving. Vectorised summation was rejected on the same grounds, despite
  benchmarking 2.4x to 11.9x faster: it returned 0 for a column whose exact sum
  is 1, and ordinary summation does not round such a defect away, it deletes it.
  Two independently rounded bands still cannot carry a residual that survives
  only across their boundary -- `[7e307]*3 + [-7e307]*3 + [2**513] +
  [-2**511]*4 + [1e-300]` has the exact sum `1e-300`, yet the bands are
  `+2**513` and `-2**513 + 1e-300` and annihilate to zero. The fallback
  therefore establishes whether either band sum was rounded and returns `nan`
  when it was, so the trace-preservation gates REFUSE the operator instead of
  admitting it on a number nobody can vouch for. Every value the fallback does
  return is the exact sum. Measured: it is entered 10 times in 10280 calls
  across the trace-related suite and abstains once; physical stiff generators
  never reach it at all, for fast rates up to 1e12. Making it answer those
  cases needs an accumulator that keeps Shewchuk partials across the band
  boundary until one final rounding, which is a separate construction.
  **CHANGES A REPORTED NUMBER.** `trace_defect` is now the correctly rounded
  exact sum of the represented coefficients rather than an artefact of the
  summation route, and it reaches persisted reports through the zero-mode
  certificate. For the stiff four-level fixture it reads `1.158640e-11` instead
  of `0.0` (2.29e-17 relative, adjudicated with `fractions.Fraction`), so
  `test_stiff_generator_is_exactly_trace_preserving` is renamed to
  `..._is_trace_preserving_to_rounding`: the old equality described the
  summation route, not the generator. Certificate verdicts do not move at any
  sane tolerance. The run manifest contract is untouched, so `input_hash` does
  not move.
- **The reason a confidence interval was withheld did not reach the report (PR
  #147, round-2 external review).** When the residual MLE scale is not
  representable as float64 the fit stays a valid AICc candidate and only its
  interval is withheld — but `_fit_with_model` copied `likelihood_degenerate`
  and dropped `scale_unavailable`, so the persisted report showed only
  `bca_ci_beta = (nan, nan)`. That is the value ANY bootstrap or jackknife
  failure produces, and the distinguishing information lived in a
  `RuntimeWarning` an artefact does not keep. `FitResult` carries
  `scale_unavailable` now and `_fit_with_model` copies it; `io.export`
  serialises `FitResult` field-wise, so the reason travels into dumped
  reports.
- **The one-half factor was applied after the overflow guard (PR #147, round-2
  external review).** For the explicit-`sigma` path the standardised RSS never
  appears on its own: it enters the log-likelihood as `-0.5 * RSS`, so the
  representable range reaches `2 * float64.max`. The guard compared against
  `log(float64.max)` and returned `-inf` for the octave above it — measured:
  `sigma = 1` with a single residual near `1.4e154` has RSS ~`1.96e308` and a
  finite log-likelihood of ~`-9.8e307`, and the model was dropped from
  selection on that arithmetic boundary rather than on the data. The bound now
  carries `+ log(2)` and the exponential is taken after subtracting `log(2)`
  in the octave that needs it; below that octave the arithmetic is unchanged,
  so no previously computable likelihood moves by even one ulp.
- **A fit was withheld entirely because a number its likelihood never uses
  could not be materialised (PR #147, round-1 review).** When the whitened
  residuals have a finite, non-zero RMS below the smallest positive float64,
  `log_rss` and `log_sigma` are both finite and the profile likelihood is
  computable — but `exp(log_sigma)` underflows to `0.0`, and `fit_gls_ar1`
  then returned `success=False`, `log_likelihood=NaN` and
  `likelihood_degenerate=True`. `_fit_with_model` scored that model `inf` and
  dropped it from selection, which reintroduces exactly the ABSOLUTE SCALE
  BOUNDARY into model selection that the change above removed: the same curve
  in different rate units either is or is not a candidate. Measured on one
  minimum-subnormal residual (`5e-324`) among 64 otherwise-zero points:
  `log_rss = -1488.88`, `log_sigma = -746.52`, profile log-likelihood
  `+47686.44`, `exp(log_sigma) = 0.0`.

  The fit now stays selectable with its finite log-space likelihood, and only
  the scale-dependent evidence is withheld. `GLSFitOutput` gains
  `scale_unavailable` (additive, default `False`); `sigma` is `NaN` there,
  deliberately not `0.0`, because `_ar1_resample` consumes it as the
  innovation standard deviation and `0.0` would generate identical replicates
  — a zero-width confidence interval, which is the failure mode of an
  uncertainty pipeline, not a conservative one. `parametric_bootstrap` refuses
  on the new flag rather than on `success`, so "no interval" and "no estimate"
  stay distinguishable, and `compute_relaxation_layer` reports the CI as `NaN`
  through its existing handler. Three mutations, one per guard line, are
  proven to discriminate.
- **A degenerate spectrum let one eigenvector certify two modes (PR #121,
  round-26 external review, P1).** `certified_nonzero_modes` picked the
  eigenpair for an in-band candidate with `argmin(|ref - lambda|)`, a lookup by
  VALUE. `np.argmin` returns the FIRST index attaining the minimum, so equal
  eigenvalues all borrowed the first pair's vectors and the a-posteriori bound
  for the second mode was computed from a residual never measured for it.
  `certified_eig`'s eigenvector gate does not catch this: it tests only modes
  above the raw `bound`, and a rescued mode is by construction below it.
  Measured on a trace-preserving 4x4 with spectrum `{0, -1e-14, -1e-14, -1}`
  whose second slow right vector was replaced by the fast mode's vector
  (residual 1.0 instead of 6e-18): `certified=True, resolved=True`, and the
  invalid pair reached D9/D19. Both directions were defective — a corrupt mode
  certified on a healthy neighbour's residual, and a healthy mode refused on a
  corrupt one's. When the vectors are SUPPLIED the pair index is now the
  candidate's own index (no search); when they are borrowed from the operator's
  own decomposition, EQUAL eigenvalues are ranked so the r-th of them takes the
  r-th nearest reference entry, while distinct eigenvalues keep their
  independent lookup. A blanket bijection was tried first and is wrong: across
  two genuinely different decompositions a merely-close mode consumes the
  partner an equal one needs, which on the stiff four-level network of
  `test_pr121_review_round17.py` lost a correctly rescued mode and abandoned
  the whole refinement. Non-degenerate spectra are unchanged: of nine measured
  multiplicity/corruption combinations, the five that disagreed with ground
  truth before the fix are all degenerate and all four non-degenerate ones
  already agreed.
- **The a-posteriori zero-mode certificate stopped being a test below ~1e-162
  (PR #121, round-24 external review, B4).** `certified_nonzero_modes`
  computes the eigenpair residual with `np.linalg.norm`, which squares before
  summing: when the generator and its residuals are uniformly scaled so every
  component falls below ~`1.5e-162`, a demonstrably nonzero residual comes back
  as `0.0`. `mag > margin * (0 / sep)` then holds for EVERY nonzero in-band
  candidate, so a numerically perturbed member of a degenerate stationary
  manifold is promoted into the physical spectrum and D1 reports a spurious gap
  — purely because the rate units changed, on a certificate whose every term is
  degree-one homogeneous. Measured on a deliberately inexact eigenpair whose
  residual is 100x above the candidate's own magnitude (correct verdict: not
  certified): NOT certified at `c = 1`, `1e-80`, `1e-160`; certified at
  `1e-170` and `1e-200`. Round 22 made the refined MIDPOINT underflow-safe; the
  residual that establishes the refinement was not. A new
  `numerics.linalg.underflow_safe_norm` follows the same one-directional
  discipline as `trace_preservation_defect` (power-of-two `frexp`/`ldexp`
  scaling, reachable only from an exact `0.0` on a nonzero vector, overflow
  deliberately left alone) and is used for both residual norms and both
  eigenvector normalisations.
- **`is_hermitian` accepted an infinite relative tolerance (PR #121, round-24
  external review, B5).** `is_hermitian([[0, 1], [0, 0]], rtol=float("inf"))`
  returned `True`, because any finite defect is `<= inf`. `rtol` is a newly
  exposed validation threshold (issue #109), so an invalid one could turn the
  gate into a fail-open pass-through — the exact failure the scale-relative
  reading exists to close. `rtol` and `atol` must now be finite and
  non-negative, and the DERIVED tolerance `rtol * max|A|` must be finite too,
  the same two-stage rule `numerics.scale.spectral_zero_tolerance` applies. An
  unusable tolerance raises `ValueError` rather than returning `False`: `False`
  is a statement about the matrix, an invalid threshold is a statement about
  the call, and reporting them identically is the conflation this round is
  about.
- **Malformed observations were reported as a flat curve instead of refused
  (PR #121, round-24 review, finding B3).** The issue-#123 degeneracy test in
  `fit_gls_ar1` reads `y` alone and never touches `t`, and it ran before any
  shape validation. A 64-point grid against a one-point constant curve
  therefore returned `degenerate=True` -- "no resolvable variation" asserted
  about a curve that was never supplied on that grid, and a verdict that does
  not mention the grid is one nothing downstream can undo. An 8x8 pair slipped
  through the same way with a 2-D NaN residual array. `t` and `y` are now
  checked to be one-dimensional and equal in length before anything else
  inspects them, raising `ValueError` like the finiteness gate beside it. A
  well-formed flat curve still returns `degenerate=True`.
- **The trace-preservation defect underflowed while the operator around it did
  not (PR #121, round-24 review, finding B2).** The round-23 underflow repair
  in `trace_preservation_defect` was triggered by `fro == 0.0` alone, but the
  two norms do not share a scale. Adding a representable `1e-200`
  trace-preservation violation to an O(1) generator leaves `vec(I)^H L =
  [1e-200, 0, 0, 0]`, whose SQUARES fall below `5e-324`, so the numerator came
  back `0.0` while `||L||_F` stayed at 1.62 and the whole-operator rescue never
  fired. With `tp_rtol = 0` the applicability gate then read `0.0 > 0.0` --
  False -- and `certified_eigvals` and `certified_eig` both reported
  `applicable=True, trace_defect=0.0` for an operator that is demonstrably not
  trace preserving. Scaled recomputation is now triggered when EITHER nonzero
  source expression collapses, the numerator by its OWN exponent rather than
  the operator's. The repair remains reachable only from an exact zero, so the
  one-directional policy of round 23 -- underflow repaired, overflow left to
  the round-21 refusal -- is unchanged.
- **The operator-derived zero-mode cutoff came back infinite for a finite
  operator (PR #121, round-24 review, finding B1).** `operator_zero_tolerance`
  formed `rtol * eps * ||L||_2` directly, and `||L||_2` overflows for an
  operator every entry of which is representable -- a 2x2 filled with `1e308`
  has a spectral norm of `2e308`. The returned cutoff was `inf` although the
  quantity itself, `~4.4e295`, fits comfortably in a double. No mode satisfies
  `|lambda| > inf`, so a consumer holding the operator discarded its entire
  spectrum and read huge non-zero modes as stationary -- the same silent
  acceptance the spectrum-side helper closed in round 22, one helper across.
  The norm is now taken on a copy scaled by an exact power of two selected
  from the largest COMPONENT (`max(|Re|, |Im|)`, because the modulus of a
  finite complex entry can itself overflow), and a derived value that is still
  not finite -- reachable only for an `rtol` near the top of the double range
  -- is refused rather than returned, matching `spectral_zero_tolerance`.
- **D16 was published from the spectrum for which D1/D3/D4 had just been
  withheld (PR #121, round-23 review, finding 13).** Where the zero-mode
  certificate is applicable but unresolved, the spectral layer reports D1, D3,
  D4 as NaN and `has_complex_pairs` as `None`, because the candidate spectrum
  is explicitly untrustworthy. `diagnose()` nevertheless passed those same
  eigenvalues into `lep_proximity`, and the LEP layer returned a finite D16.
  Measured on the issue-#113 stiff fixture: `lep_proximity = 0.0` with 51
  candidate pairs -- and `0.0` is not a neutral number but the *coalescence*
  limit, i.e. the strongest exceptional-point signal the diagnostic can emit,
  manufactured out of slow modes sitting below the eigensolver's backward
  error. A missing or ambiguous slow mode changes the closest eigenvalue pair
  directly, so the number was never a measurement.

  `compute_lep_layer` gains `spectral_resolved` (default `True`, so callers
  who say nothing keep measuring) and withholds D16 as NaN with
  `lep_candidate_count=None` when it is `False`; `LepResult.lep_candidate_count`
  is therefore `int | None`, in parity with `SpectralResult.has_complex_pairs`.
  `diagnose()` derives the flag from the same `applicable and not resolved`
  predicate the spectral layer uses, so the whole run withholds on one
  condition rather than on two. The withheld value is deliberately
  distinguishable from both measured extremes: `0.0` (coalesced) and `inf`
  (no pair) are answers, NaN is the absence of one, and `_strip_unavailable`
  in the classifier keys on exactly that. D17 and D18 stay measured -- D17
  already inherits the withheld gap, D18 is computed from the operator.

  The certificate floor downstream caps the classifier's *verdict*, which is a
  different guarantee from not publishing the number: `LepResult` is returned
  to callers and persisted as audit metadata.
- **A non-trace-preserving operator became certificate-applicable when it was
  written in small enough rate units (PR #121, round-23 review, finding 12).**
  `trace_preservation_defect` squares its entries before summing, so for
  `diag([0, -1e-200, -2e-200, -3e-200])` every square falls below the smallest
  subnormal and the pair comes back `(0.0, 0.0)`. The applicability gate then
  evaluates `0.0 > tp_rtol * max(0.0, tiny)`, which is False for *every*
  operator, and both certificate APIs reported `applicable=True,
  certified=True` for an operator whose relative trace defect is
  `3 / sqrt(14) ~ 0.80`. The same operator at `1e-150` was correctly refused,
  so a pure change of rate unit decided whether the object counted as a legal
  generator. Both norms are now recomputed on a copy scaled by the largest
  finite component whenever the reference scale has been lost.

  The rescue is deliberately **one-directional**: it repairs underflow and
  leaves overflow alone. `||L||_F = inf` for the round-20 counterexample is
  not an accident to be worked around but the input to the round-21 refusal of
  a non-finite reference scale. That norm is mathematically about `1.4e308`
  and therefore representable, so a scaled computation would hand back a
  finite number, readmit the operator and silently reopen a hole that took
  five interpreter versions of CI to close. The two directions look symmetric
  and are not: only one of them has a decision behind it. A dedicated test
  pins the overflow refusal so that a later "symmetric" tidy-up goes red.
- **The workflow hardening gate was blind to the commonest way to write a step
  (PR #129).** `.github/scripts/check_workflow_hardening.py` enforces the
  SHA-pinning rule of AGENTS.md section 4 on every workflow, and nothing
  enforced it in turn. It reported green while four classes of unsafe workflow
  passed:
  - `USES_RE` was `^\s*uses:`, which does not match the list form `- uses:`.
    **Seven of 27 action references in this repository were invisible to the
    gate**, every `actions/checkout` among them. They are correctly pinned
    today by discipline, not by this check; a PR moving one to `@main` passed.
  - `docker://` was exempt outright, so a mutable third-party tag
    (`docker://org/img:latest`) was waved through. The exemption now requires
    an immutable `@sha256:` digest.
  - `permissions` was checked for *presence* only, so `permissions: write-all`
    -- a declaration of total access -- counted as evidence of least privilege.
  - The `pull_request_target` waiver was a substring test over the raw file, so
    writing the waiver's *name* inside a `#` comment satisfied it.

  The `github.com/` exemption is removed as dead code: `uses:` does not accept
  that prefix and a GitHub owner name cannot contain a dot, so no such
  organisation can exist. It was the subject of a CodeQL
  incomplete-substring alert -- which is the only reason the file came under
  scrutiny. CodeQL flagged the harmless line and missed the regex two lines
  above it that actually broke the gate.

  Closing the `docker://` hole initially rejected *digest-pinned* containers:
  `_check_uses_pin` splits the reference at `@` before consulting
  `_is_third_party_uses`, so a digest test there ran on the truncated string
  and the digest then failed the 40-character git-SHA rule. Container digests
  and git SHAs are now checked as the different pin shapes they are. That
  regression was caught by an over-correction control, not by review.

- **Two zizmor audits re-enabled whose suppression reasons no longer hold
  (PR #129).** `impostor-commit` was disabled because the audit crashed on the
  private cross-repo pin `coworkerz-ci`; that pin is gone, and the only two
  occurrences of the name left in the tree are the comments explaining the
  suppression. It is the one audit that verifies a 40-character SHA actually
  exists upstream, so the entire pinning strategy was unverified without it.
  `advanced-security: false` was justified with "private repo without GHAS" --
  this repository is public, measured rather than assumed, so zizmor findings
  were never uploaded to Code Scanning: absent there for want of an upload,
  not for want of findings. (`annotations` is set to `false` alongside it; the
  action refuses to start with both enabled.)

### Added
- **Tests for the hardening gate itself (PR #129).** It had none. Each unsafe
  workflow is asserted next to a positive control that must still pass --
  rejection alone would be satisfied by a gate that fails everything, which is
  exactly as useless as one that passes everything. Includes a digest-pinned
  container that must remain allowed, and a check that the real tree passes its
  own gate.

### Known gaps
- `quality contract` is **not** a required status check on `main`; only
  `test (3.10-3.14)` and `qutip-cross-check (3.11/3.12)` are. Five security
  workflows run and none of them blocks a merge, so the comment in
  `.github/workflows/zizmor.yml` claiming the step "GATET die CI (rot = blockt
  merge)" is factually wrong. Making it required is the right follow-up, but
  only after this fix lands -- otherwise a blind gate becomes mandatory.
- **Eight gates that decided from what they never had (PR #121 round-22
  review). CHANGES `StabilityReport` PAYLOAD TYPES and the A10/F5 CLASSIFIER
  BRANCH.** All eight share one shape: a value that is not a measurement is
  used as if it were one.
  - *Non-finite tolerances were honoured instead of refused.* `defect >
    tp_rtol * fro` is False for every operator when `tp_rtol` is NaN, and has
    an infinite right-hand side when it is `inf`, so
    `certified_eigvals(diag([0,-1,-2,-3]), tp_rtol=nan)` came back
    `applicable=True, certified=True` for a trace defect of 3.0. Round 21
    closed this shape one variable further along (the reference scale `fro`)
    and left the parameter beside it unchecked; `rtol` and `tp_rtol` are now
    validated in `certified_eigvals` **and** `certified_eig`.
  - *An inapplicable certificate reported one zero mode.* `zero_mode_count`
    kept its dataclass default of `1` in both inapplicable branches, so
    `diag([1,2,3,4])` -- a spectrum with no zero eigenvalue -- claimed a
    stationary mode into persisted audit metadata. It is now `0`.
  - *The refined tolerance underflowed to zero.* `sqrt(lo * hi)` forms the
    product first, and that product scales as `c^2` under a uniform rate
    rescale while the refinement itself is scale free; below `c ~ 1e-139` the
    tolerance became `0.0` and the numerical stationary residual survived the
    gap filter as physics. `sqrt(lo) * sqrt(hi)` is the same number and cannot
    underflow (measured: `lo=1e-177, hi=1e-165` gave `0.0`, now `1e-171`).
  - *An overflowing spectral radius produced a gapless verdict.*
    `|1.3e308 + 1.3e308j|` exceeds the double range, so `np.abs` returned
    `inf` although every component is finite and passed the finiteness gate.
    `spectral_zero_tolerance` returned `inf`, no mode satisfied
    `|lambda| > tol`, and D1/D3/D4 all reported `0.0` for a spectrum with
    modes of order `1e308`. Now computed by scaling on the largest component
    (measured after: tolerance `4.08e295`, D1 `5.0e307`, D3 `1.3e308`,
    D4 `8.0e307`); a tolerance that is still not finite is refused.
  - *The sparse builder inherited none of the dense overflow repair.* The
    round-18 fix divided each diagonal entry before summing in
    `build_liouvillian` only; `build_sparse_liouvillian` still called
    `diagonal().sum()`, overflowed to `inf`, and accepted the very matrix its
    dense twin rejected on the same input (Hermiticity defect `1e290`). Both
    paths now share the overflow-safe gauge shift and the refusal of a
    non-finite derived scale.
  - *The jackknife never asked whether its fits converged.* The round-20 guard
    protects the bootstrap replicates only; `_jackknife` copied `fit.params`
    unconditionally, and a failed `least_squares` returns its unchanged
    starting value -- `theta_hat` itself. The BCa acceleration is a third
    moment of exactly these estimates, so the endpoints moved with no data
    behind them (measured: one non-fit in forty shifted one interval width to
    `0.923x`). `_jackknife` now raises `RuntimeError`, which
    `compute_relaxation_layer` already routes to `bca_ci_beta = (nan, nan)`.
  - *The unresolved run was the one whose report would not serialise.*
    `build_stability_report` copied D1/D3/D9 through as raw floats while the
    layers above deliberately publish NaN when a certificate is unresolved,
    and `dump_stability_report` writes with `allow_nan=False` -- so
    `json.dumps` raised on precisely the run whose audit record matters most.
    Non-finite diagnostic values are now encoded as `null`, the placeholder
    already used for D8b/D10b and by `ZeroModeCertificate.as_dict`.
    **Consumers reading `diagnostics["D1_gap"]` must accept `None`.**
  - *A missing gap was read as the gapless limit.* `_f5_reach` defaulted
    `gap` to `0.0`, which is positive evidence for the phantom-relaxation
    reach leg. With an unresolved certificate the spectral layer withholds D1
    as NaN, `_strip_unavailable` removes the key, and with `henrici_eta > 1`
    the classifier returned A10/F5 and marked the hypothesis `SUPPORTED` for a
    reach it could not compute. The downstream certificate floor caps the
    verdict at `UNDEFINED` but does not withdraw the class, the family or the
    matrix status. `gap` is now a REQUIRED key of that condition, so the rung
    is `UNEVALUABLE` without it; a gap MEASURED as `0.0` still fires the
    documented gapless branch. This reverses the deliberate choice recorded in
    `test_missing_optional_key_is_reported_without_forcing_unevaluable`, whose
    invariant now travels on `gap_to_gns_ratio` -- a key that genuinely has
    documented semantics without a value.
- **The second repair step ended the eigenvalue ladder instead of continuing it
  (PR #121 round-18 review).** `certified_eigvals` guarded its primary solve
  but not the `dgeev-real` step that runs next -- and unlike the primary, that
  step sits BEFORE `zgees-schur` and `balanced-zgeev`. A `LinAlgError` there
  left the generator and discarded two repair routes that could still have
  certified the spectrum. The sibling ladder in `certified_eig` already
  suppressed exactly this step, so the defect was two ladders drifting apart,
  not an overlooked case. A structural test now fails if either `dgeev-real`
  route is left outside a suppression block.
- **The anti-overfit gate scored fits that never converged (PR #121 round-19
  review). CHANGES `HoldoutResult.accept`** for saturated fits.
  `holdout_validate` ignored `fit.success` and scored `fit.params` regardless.
  On the saturation plateau the model is CONSTANT, so train and holdout RMSE
  are equally enormous and their ratio is about 1 -- measured `1.0106` on
  `holdout_validate(M0, linspace(0, 1e10, 64), exp(-5t/1e10), [1, -1])`, which
  passed the `1 + delta` criterion and returned `accept=True`. The gate that
  exists to catch non-generalising models was satisfied by a non-model.
  `accept` now requires `fit.success`, and the new `HoldoutResult.fit_success`
  field keeps "did not generalise" separable from "was never fitted" -- they
  demand different responses.
- **D3, D4 and the oscillating-pair flag are withheld with D1 (PR #121
  round-19 review). CHANGES `SpectralResult` OUTPUTS** when an applicable
  certificate stays uncertified. The round-17 repair withheld D1 and stopped
  there; `oscillating_gap`, `spectral_spread` and `has_complex_pairs` were
  still published from the same candidate spectrum the layer's own warning
  calls untrustworthy. Withholding D1 alone was not a partial fix but an
  inconsistent one: it taught consumers that this layer withholds what it
  cannot stand behind, which made the surviving finite values *more* credible,
  not less. `has_complex_pairs` is now `bool | None`, because a bool has no
  NaN and `False` would assert "no oscillating modes" rather than report an
  unanswered question; `classification` maps `None` to the evidence dict's NaN
  sentinel, where `_strip_unavailable` removes it and the A8 rung does not
  hold.
- **A comparison against NaN read as "no Hermiticity violation" (PR #121
  round-19 review).** `np.trace(H)` sums the diagonal before dividing, so it
  overflows to `inf` for a FINITE `H` with large entries -- the explicit
  finiteness gate immediately above has already passed at that point. The
  gauge-fixed `scale` then became NaN and `defect > EPS_HERMITICITY * scale`
  evaluated False, so `build_liouvillian` accepted a two-dimensional
  `1e308 * I` carrying a one-sided `1e290` entry, an order-one gauge-fixed
  Hermiticity defect. The gauge shift is now computed as
  `sum(diag(H) / d)`, which is bounded by `max|diag(H)|` and cannot overflow
  while `H` is finite; independently, a non-finite derived scale is refused
  outright so that any future route to one cannot silently reopen the hole.
  A genuinely Hermitian `1e308 * I` is still accepted -- the repair is not a
  size limit.
- **One zero-mode cutoff, obtained one way (PR #121 round-17 review, four
  findings). CHANGES NUMERICAL RESULTS** on any generator where the a
  posteriori refinement rescues a genuine slow mode. Four consumer layers kept
  filtering with the certificate's *raw* band after the refinement had lowered
  the applied tolerance, discarding the rescued mode one layer after the
  certificate saved it. Measured on the two-level `omega = 1`, rates
  `1e-15 / 1e-14` generator (`bound = 2.22e-13`, `applied = 5e-16`, ratio 444):
  D24 gap `2.05e-14 -> 1e-15` and the mixing-time window `3.37e14 -> 6.91e15`;
  D9 kept 2 modes with `petermann_max = 1.0` and now keeps 3 with `2.0`; the
  D19 overlap moved from `0.0` — the *false* A11/F4 trigger on the highest
  rung — to `0.141`, and `expansion_alpha` from `-1e-15` to `-33.6`; the D11
  fallback scanned 12 of 15 certified modes and now scans all 15.
  These were not four independent mistakes: the same two-branch expression was
  copy-written at five sites, only the spectral layer was migrated when the
  refinement landed, and the docstring of `operator_zero_tolerance` still told
  readers to filter "equivalently, with the `bound` of the
  `ZeroModeCertificate`" — true when written, false since. The decision now
  lives once, in `ZeroModeCertificate.zero_set_tolerance()`; `bound` is
  documented as report-only; `_certified_decomposition` hands its consumers the
  certificate instead of a bare number; and a guard test pins the remaining
  `.bound` readers so a sixth site fails the suite instead of a review.
- **D1 is withheld when no repair route certifies the spectrum (PR #121).**
  With an applicable certificate and `certified=False`, `compute_spectral_layer`
  still published a finite gap read off the explicitly untrustworthy candidate
  spectrum. The warning does not reach a caller that consumes
  `SpectralResult.gap`, and `_gather_evidence` derives ratios from that value,
  so the number travelled further than its caveat. `gap` is now the NaN
  unavailable sentinel for *both* unresolved kinds, as the ambiguous case
  already was. D3/D4 are unchanged (see the note in `spectral.py`).
- **A saturated GLS fit is no longer selectable (PR #121).** Flipping
  `GLSFitOutput.success` changed nothing: no consumer read the flag, the fit
  still carried a finite AICc, and the exact plateau case the guard detects
  could win `choose_model` and supply the reported decay rate. The failure is
  made non-selectable at the single choke point (`_fit_with_model` assigns
  `aicc = inf`) rather than as four separate obligations on the consumers; with
  no selectable model left, `aicc_model` is the existing `"none"` sentinel and
  `beta_D` is NaN instead of being read off a failed fit.
  `parametric_bootstrap` refuses a saturated *base* fit outright — a resample
  around a non-estimate is not an uncertainty — and reports the count of
  non-converged replicates it retained (retaining widens the interval;
  dropping them would narrow it).
- **The eigensolver repair ladder survives a primary nonconvergence (PR #121).**
  A `LinAlgError` from the incumbent `zgeev` call ended `certified_eigvals` /
  `certified_eig` before the real-driver, Schur and balanced routes were tried
  — defeating the ladder in precisely the case it exists for. The error is now
  carried and re-raised only if *no* route produced a spectrum.
- **The `zero_mode_certificate` field documentation matched neither the code nor
  this changelog (PR #121).** It described a report-only field while
  `classify_mechanism` reads it and `_apply_spectral_certificate_floor` caps
  both the reported verdict and the tier from it. Documentation only; no
  behaviour change.
- **The zero-mode band gets a second, independent axis: an a posteriori
  backward-error certificate (issue #118 finding 15). CHANGES NUMERICAL
  RESULTS** on generators whose slowest decay sits far below the scale their
  Hamiltonian sets. The band is `1e3 * eps * ||L||_2`, and `||L||_2` is fixed
  by the *oscillation* frequency while the decision is about *decay*: a
  two-level system with `omega = 1` and jump rates `1e-15 / 1e-14` had its
  genuine slowest mode (D1 = 1e-15) swallowed by the band, was certified
  `resolved` with `zero_mode_count = 2`, and D1 reported the next, twentyfold
  faster eigenvalue (2.05e-14) with full confidence.
  The magnitude axis cannot fix this, and the `ZERO_MODE_AMBIGUITY_FACTOR`
  comment already said why: healthy round-off reaches `2.38 * eps*||L||` while
  unresolved slow modes were measured at `4.87` — populations a factor of two
  apart, which no threshold separates. `certified_nonzero_modes` therefore adds
  the per-mode bound
  `|lambda - lambda_hat| <~ max(||L x - lambda_hat x||, ||L^H y - conj(lambda_hat) y||) / |y^H x|`,
  which is a *certificate*: were the mode stationary, the bound would force
  `|lambda_hat| <= bound`, so exceeding it proves it is not. Measured over the
  same corpus that calibrated the existing factor (96 healthy generators / 132
  in-band modes; 6 stiff generators with analytic gaps): **0 healthy modes
  reached `q = 1`** (max 0.472) and **all 3 stiff members carrying a genuine
  in-band mode were rescued**. The refinement is one-directional — it can only
  take a mode OUT of the zero set — so it cannot produce the false "unresolved"
  verdict the ambiguity split guards against. The certificate now carries
  `zero_tolerance`, which D1/D3/D4 filter by; without a rescue it equals
  `bound` and the healthy path is unchanged bit for bit.
- **A GLS fit that ends inside the model magnitude guards fails closed
  (issue #118 finding 9).** The guards keep an out-of-range optimiser probe
  finite, which is what they are for — but the value they return is *constant*,
  so its derivatives vanish and `least_squares` terminates on "gradient is
  small". Measured: `fit_gls_ar1(M0, t in [0, 1e10], y = exp(-5t/1e10),
  p0 = [1, -1])` returned `success=True` with `p0` unchanged and a residual
  norm of `7.9e100`. Only the FINAL evaluation is judged (probes passing
  through the plateau are exactly what the caps exist for); `GLSFitOutput`
  gains `saturated`, naming which guard fired.

### Documentation
- `SpectralResult.zero_mode_certificate` is no longer described as
  "report-only" (issue #118 finding 16). It was load-bearing from the commit
  that introduced `_apply_spectral_certificate_floor`, and is now load-bearing
  on a second path through `zero_tolerance`. See the corrected entry below.

### Fixed
- **The Hermiticity tolerance is relative to the coherent component of the
  generator, read in the canonical Lindblad gauge, and physical dissipation
  cannot enlarge it (PR #127, E3 settled by cross-family review 2026-09-12).**
  The round-18 allowance `d * eps * |gauge_shift|` and the gauge-fixed relative
  gate on `main` gave the same verdict to two fixtures that review had pinned
  to opposite ones: `I + 2**-53 e01` with sigma- and `1e308 * I + 1e290 e01`
  with no jump operators. For `H = c*I + N` with `N` strictly upper triangular,
  EXACT arithmetic gives `defect / gauge_scale = 1`, and a gauge shift plus a
  change of units maps both fixtures onto `e01` — so no test that reads `H`
  alone and respects both symmetries can separate them. An intermediate state
  of this PR resolved that by comparing the defect against
  `max(max|H_gauge|, max|sum_k gamma_k L_k^dag L_k| / 2)`, the scale of
  `H_eff = H - iK/2`, which accepted the first fixture on the strength of its
  dissipator. The cross-family design review rejected that reference for an
  API whose parameter is documented as a Hamiltonian: Hermiticity is a
  property of `H` itself, a dissipator of any strength in any block leaves the
  distance of `H` from the Hermitian matrices unchanged, and the impossibility
  result means the two fixtures specify DIFFERENT properties, not that the `H`
  gate must consult `L_k`. The defect is now compared against the coherent
  scale alone, `max|H0_gauge|` with `H0` the Hamiltonian after the canonical
  Lindblad-gauge compensation — still load-bearing, because `(H, L)` and
  `(H + (c/2i)(L - L^dag), L + c*I)` are one generator and review round 2
  measured exactly that gauge inflating the coherent scale — while the
  dissipation scale is computed and reported in the refusal message for
  diagnostics only. Both fixtures are refused; so are `[[1e308, 1], [0,
  1e308]]`, a null dissipator `2**20 * I`, the Lindblad gauge with unit and
  with unequal rates, an overflowing dissipation sum and a malformed jump list.
  The verdict is invariant under `H -> H + c*I`, under `L -> L + c*I` and
  under a dissipator-strength sweep from `0` to `1e12`, and covariant under a
  change of units. Without jump operators it is the gauge-fixed scale of `H`,
  as on `main` (the gauge shift is formed by `overflow_safe_mean_real`, so it
  can differ from `main`'s divide-first sum in the last bit); a non-finite
  gauge-fixed scale is refused as on `main`. A numerically pure-gauge `H` such
  as `Q @ I @ Q^dag` therefore IS refused: it has no coherent scale to be
  measured against, and the refusal message now says to pass its Hermitian
  part. The generator-relative reference never shipped in a release.
- **`neff_car1` allocated two `n x n` arrays for a scalar (PR #127, round-20
  external review).** The exact CAR(1) effective sample size formed a full
  separation matrix and a full exponential of it on every evaluation, and
  `compute_relaxation_layer` evaluates it once per candidate fit. Measured with
  `tracemalloc`: n = 2000 peaked at 96.0 MB, n = 4000 at 384 MB, so a
  20,000-point trajectory needs gigabytes and can be killed by the OS for one
  float. Because the times can be ordered, the double sum telescopes into a
  one-pass recurrence `A_k = exp(-theta dt_k) * (A_{k-1} + 1)` with O(1)
  working storage. Same quantity, not an approximation: n = 4000 now peaks at
  0.096 MB (36.0 ms against 425.1 ms) and n = 20000 at 0.480 MB / 85.5 ms, and
  the result matches the closed-form uniform-grid ESS to nine digits at every
  rho of the docstring's calibration table. The grid is sorted rather than
  assumed ordered, because `|t_j - t_k|` is symmetric and the old form
  therefore accepted any order.
- **An underflowed resolution ratio crashed the relaxation layer (PR #127,
  round-20 external review).** `_resolution_detail` formed
  `1 / (r * blind_r)` from a finite positive decay rate and a finite positive
  grid interval whose PRODUCT underflows to zero below ~5e-324, raising
  `ZeroDivisionError`. Measured: an amplitude-damping generator scaled by
  `1e-200` on the valid increasing grid `[0, 1e-200, 2e-200]` killed both
  `samples_per_fast_efolding()` and `compute_relaxation_layer()` before any fit
  ran — a crash decided by the choice of rate UNITS, on a quantity that is
  dimensionless. The limit of the ratio is now returned instead: `inf`, i.e.
  unbounded sampling resolution, which this function already uses to mean
  "nothing decays over this grid" and which the warning gate in
  `compute_relaxation_layer` correctly passes over. NaN would have been wrong —
  it means "no usable interval", the opposite statement — so the final
  `not np.isfinite(worst)` test was replaced by an explicit "was anything
  measured" flag that cannot conflate the two. Unit-scale grids are unchanged
  (coarse 1.0, fine 100.0, both re-measured).
- **The Hermiticity gate failed open when the gauge shift overflowed (PR #127,
  round-20 external review).** `build_liouvillian` removed the identity
  component with `np.trace(H).real / d`, forming the total before dividing.
  Finite entries can have a non-representable sum, and an infinite shift makes
  both the gauge-fixed operator and the round-off allowance derived from it
  non-finite, after which `defect > EPS * scale + allowance` is False for every
  defect there is. `build_sparse_liouvillian` carried the identical
  calculation. The shift now divides before summing
  (`numerics.linalg.overflow_safe_mean_real`), which cannot overflow for finite
  input and is bit-for-bit the old value wherever the direct sum was finite —
  measured over 2000 random complex matrices with zero differing bits.
  A second route to the same fail-open, which no comment reported, was found by
  reading the neighbourhood: the shift lies between the smallest and the
  largest diagonal entry, so `H_ii - shift` can overflow even for a finite
  shift. Measured on `diag(1.7e308, -1.7e308, 1.7e308)` with an off-diagonal
  defect: gauge-fixed scale `inf`, accepted. The comparison is now restated at
  half scale when the direct scale is not finite — exact in binary floating
  point, hence the same predicate rather than a looser one, and specifically
  NOT a refusal, so an exactly Hermitian operator of that shape is still
  accepted. The round-18 concession (`1e9 * I` plus a traceless defect of
  `1e-6`, still rejected) is unmoved. Residual at the time of this entry:
  `[[1e308, 1], [0, 1e308]]` remained accepted, because its defect of 1 fell
  below the round-18 allowance `d * eps * |shift| = 4.4e292` — a different
  mechanism, since closed by the generator-relative tolerance above.
- **An unavailable D1 was converted into the strongest gapless evidence (PR
  #127, round-18 external review).** When the zero-mode certificate withholds
  D1 as NaN, `_strip_unavailable` removes both `gap` and `gap_to_gns_ratio`
  from the evidence dict. `gap` was declared OPTIONAL on the F5 reach leg, so
  `_f5_reach` substituted its documented gapless default `0.0` and returned
  true unconditionally: any such run with `henrici_eta > 1` was labelled
  A10/F5 and the hypothesis matrix reported F5 as `SUPPORTED`, on a
  radius-to-gap ratio that was never measurable — only the closing verdict was
  floored. `gap` is now a REQUIRED key of that condition and `_f5_reach`
  indexes it, so the ladder cannot fire the rung and the matrix reports
  UNEVALUABLE with `gap` in `missing`. A gap that really was MEASURED as `0.0`
  is present in the evidence and still takes the gapless branch, so the
  documented #101 blind spot is unchanged rather than quietly closed.
- **The fail-closed stability reports were the only ones that could not be
  written (PR #127, round-18 external review).** `build_stability_report`
  emitted `D1_gap`, `D3_oscillating_gap` and `D9_petermann_max` as bare floats,
  and `dump_stability_report` calls `json.dumps(..., allow_nan=False)` — so
  exactly the runs where the certificate withholds D1/D3 or the eigenvector
  gate withholds D9 raised `ValueError` instead of producing the audit
  artefact that records the withholding. Non-finite diagnostics are now
  encoded as `{"value": null, "claim_status": "unavailable", "__nonfinite__":
  "nan"|"inf"|"-inf"}` — the module's own tagged shape plus the token
  `liouscope.io.export` already uses, so an infinity (a measurement) stays
  distinguishable from a NaN (the absence of one). Finite values remain bare
  floats, so existing consumers are unaffected.
- **A finite positive gap can still have no representable relaxation window
  (PR #127, round-18 external review).** `default_relaxation_grid` computed
  `t_max = horizon / gap` after its finiteness gate; for any positive `gap <
  horizon / float64.max` (measured: `5.56e-309` at the default horizon) that
  division overflows and `np.linspace(0.0, inf, n)` yields `[nan, inf, inf,
  ...]`. The grid was returned verbatim when `fast_rate` was absent or
  unusable, and the two-scale post-condition degrades to the same invalid
  `uniform`, so `compute_relaxation_layer` fed `inf`/`nan` times into `expm`
  and the fits. The derived window is now guarded and the case joins the
  documented absolute-window fallback with a `RuntimeWarning`; a representable
  window is untouched.
- **The fitted CAR(1) rate was missing from the AICc parameter count (PR #127,
  round-18 external review).** On a non-uniform grid `theta` is estimated
  separately for every candidate model and enters that model's maximised
  likelihood through the whitening, but `_fit_with_model` passed only
  `p0.size` to `aicc`. The small-sample correction `2k(k+1)/(N_eff-k-1)` is
  nonlinear in `k`, so the omission is not a constant offset: it
  under-penalises M2/M3b relative to M0/M1 when `N_eff` is small and can move
  the selected relaxation model and the reported A-class. `k` now includes the
  nuisance parameter whenever a finite `theta` was actually fitted. The
  discrete `rho` of the uniform path is deliberately left uncounted — that is
  the historical convention, it is self-consistent within one comparison
  (uniformity is a property of the grid), and changing it would re-rank every
  existing result.
- **D3, D4 and `has_complex_pairs` were published from the spectrum for which
  D1 had just been withheld (PR #127, round-17 review, fifth finding).** Where
  the zero-mode certificate is applicable but not resolved, the spectral layer
  warns that "D1/D3/D4 are NOT reliable for this system" and replaces D1 with
  NaN — and then returned `oscillating_gap` (D3), `spectral_spread` (D4) and
  `has_complex_pairs` as finite values read off that same candidate spectrum.
  Measured on the issue-#113 stiff fixture (`fast = 1e8`, eight ambiguous
  in-band modes): `D3 = 0.0`, `D4 = 5.0e7`, `has_complex_pairs = False`.
  None of the three is a neutral answer. `0.0` is the strongest "no
  oscillatory separation" verdict D3 can emit, and `False` asserts the
  *absence* of the oscillation that may be the very reason the spectrum is
  unresolved — `zero_tol` excludes exactly the ambiguous in-band mode from
  that test. Withholding D1 alone was not a partial fix but an inconsistent
  one: it taught consumers that the layer withholds what it cannot stand
  behind, which made the surviving finite values *more* credible, not less.

  D3 and D4 are now NaN and `has_complex_pairs` is `None` under the same
  `applicable and not resolved` predicate D1 uses, so the layer withholds on
  one condition rather than on two. `SpectralResult.has_complex_pairs` is
  therefore `bool | None`; `_gather_evidence` maps `None` onto the evidence
  dict's NaN sentinel, which `_strip_unavailable` removes, so the A8
  oscillatory-transient rung reports UNEVALUABLE rather than NOT_SUPPORTED.
  D2/D2b are untouched: they are computed from the operator and the steady
  state, not from the candidate spectrum. Four mutations (one per guard line)
  are proven to discriminate.
- **The workflow hardening gate was blind to the commonest way to write a step
  (PR #129).** `.github/scripts/check_workflow_hardening.py` enforces the
  SHA-pinning rule of AGENTS.md section 4 on every workflow, and nothing
  enforced it in turn. It reported green while four classes of unsafe workflow
  passed:
  - `USES_RE` was `^\s*uses:`, which does not match the list form `- uses:`.
    **Seven of 27 action references in this repository were invisible to the
    gate**, every `actions/checkout` among them. They are correctly pinned
    today by discipline, not by this check; a PR moving one to `@main` passed.
  - `docker://` was exempt outright, so a mutable third-party tag
    (`docker://org/img:latest`) was waved through. The exemption now requires
    an immutable `@sha256:` digest.
  - `permissions` was checked for *presence* only, so `permissions: write-all`
    -- a declaration of total access -- counted as evidence of least privilege.
  - The `pull_request_target` waiver was a substring test over the raw file, so
    writing the waiver's *name* inside a `#` comment satisfied it.

  The `github.com/` exemption is removed as dead code: `uses:` does not accept
  that prefix and a GitHub owner name cannot contain a dot, so no such
  organisation can exist. It was the subject of a CodeQL
  incomplete-substring alert -- which is the only reason the file came under
  scrutiny. CodeQL flagged the harmless line and missed the regex two lines
  above it that actually broke the gate.

  Closing the `docker://` hole initially rejected *digest-pinned* containers:
  `_check_uses_pin` splits the reference at `@` before consulting
  `_is_third_party_uses`, so a digest test there ran on the truncated string
  and the digest then failed the 40-character git-SHA rule. Container digests
  and git SHAs are now checked as the different pin shapes they are. That
  regression was caught by an over-correction control, not by review.

- **Two zizmor audits re-enabled whose suppression reasons no longer hold
  (PR #129).** `impostor-commit` was disabled because the audit crashed on the
  private cross-repo pin `coworkerz-ci`; that pin is gone, and the only two
  occurrences of the name left in the tree are the comments explaining the
  suppression. It is the one audit that verifies a 40-character SHA actually
  exists upstream, so the entire pinning strategy was unverified without it.
  `advanced-security: false` was justified with "private repo without GHAS" --
  this repository is public, measured rather than assumed, so zizmor findings
  were never uploaded to Code Scanning: absent there for want of an upload,
  not for want of findings. (`annotations` is set to `false` alongside it; the
  action refuses to start with both enabled.)

- **The zero-mode certificate accepted its premise on a coarser scale than its
  conclusion (PR #127 review).** `certified_eigvals` / `certified_eig` assert
  that `0` is an *exact* eigenvalue, which follows from exact trace
  preservation -- but applicability was granted whenever the trace defect
  stayed below `1e-10 * ||L||_F`, six orders of magnitude above the backward
  error the conclusion is stated on. A generator whose defect fell in that
  band (measured: an amplitude-damped qubit plus `1e-11 * I`, defect `1.4e-11`
  against the old cutoff `7.9e-11`) has its smallest eigenvalue at exactly
  `1e-11` against a certificate bound of `1.6e-13`: every repair route
  "failed", the spectral layer warned about an eigensolve that was in fact
  correct, and the classifier was floored to `UNDEFINED`. The cutoff is now
  derived rather than tuned -- with `u = vec(I)/sqrt(d)` and `r^H = u^H L` the
  matrix `L - u r^H` has an exact zero mode and lies at spectral distance
  `tp_defect / sqrt(d)` from `L`, so `tp_defect <= sqrt(d) * bound` is what the
  claim can carry. Headroom measured, not assumed: across 205 healthy GKSL
  generators (the five canonical systems, 160 random ones spanning 16 orders of
  rate magnitude at `d = 2..5`, 40 stiff four-level jump networks) the largest
  defect is `0.44 * eps * ||L||_F`. The rule now lives in one helper used by
  both entry points; it was duplicated, and one-sided repairs of that pair are
  a defect this repository has shipped twice.

- **D1 was reported from a spectrum the certificate had just declared unusable
  (PR #127 review).** When `applicable and not certified`, `compute_spectral_layer`
  warned that D1/D3/D4 are unreliable and then computed D1 anyway. That number
  did not stay in the report: `diagnose` forwards D1 to
  `default_relaxation_grid`, so an eigenvalue of a failed solve set the
  relaxation window and therefore every fitted rate, while only the closing
  verdict was floored. D1 is now NaN there, for the same reasons as in the
  ambiguous case -- not `0.0`, which means "gapless" and fires the F5 reach
  leg, and not the surviving mode, which is a fast one. The other five
  certificate consumers (`mpemba`, the Petermann factors, D11, and both
  `_zhou` paths) already withheld on `applicable and not resolved`; the
  spectral layer was the only site that warned and measured anyway.

- **`residual_model` reported the whitening that should have happened
  (PR #127 review).** The field was derived from the grid geometry alone, so a
  non-uniform grid always exported `"car1"`. `fit_gls_ar1` falls back to the
  discrete AR(1) treatment whenever `estimate_car1_theta` returns NaN --
  degenerate residuals, e.g. an exactly stationary trajectory with
  `rho_initial == rho_steady_state` -- and individual fits of one hierarchy can
  differ from one another, which a single geometry-derived label cannot express
  at all. It is now read off the fits, with `car1_fallback_ar1`, `car1_mixed`
  and `car1_unavailable` for the states that were previously reported as plain
  `"car1"`.

- **The grid-relative Prony fallback seed was a regression on the two-scale
  grid (PR #127 review).** `prony_seed` derived both `beta` and `omega` from
  the total time span on any non-uniform grid, i.e. from the slow gap scale --
  although `default_relaxation_grid` carries a uniform fine head for exactly
  the purpose of resolving the fast dynamics. Measured on
  `default_relaxation_grid(1e-4, fast_rate=1)` (80 points, uniform head of 41
  at `dt = 0.25`, span `1e5`): over 60 random exact curves with `beta` in
  `[0.05, 2]` and `omega` in `[0.1, 10]` the span seed drove the M3b fit onto a
  spurious solution twice (true `omega = 1.68` reported as `0.037`) where the
  historical absolute `(1, 1)` seed recovered all 60; on a slower family
  (`beta`, `omega` in `[1e-4, 1e-1]`) the span seed failed 41 of 60. The seed
  is now estimated by Prony on the longest uniform *prefix*, where the method
  is valid by construction: 0 of 60 in both families. The grid-relative
  fallback stands where no prefix is long enough for the Hankel system, so the
  short non-uniform grids keep their documented behaviour. This corrects an
  earlier report of mine on PR #127 which stated that both seeds were unusable
  on this grid and that the change was therefore not a regression; the external
  reviewer's counter-example holds as a class, and the claim was too broad.

### Added
- **Tests for the hardening gate itself (PR #129).** It had none. Each unsafe
  workflow is asserted next to a positive control that must still pass --
  rejection alone would be satisfied by a gate that fails everything, which is
  exactly as useless as one that passes everything. Includes a digest-pinned
  container that must remain allowed, and a check that the real tree passes its
  own gate.

### Known gaps
- `quality contract` is **not** a required status check on `main`; only
  `test (3.10-3.14)` and `qutip-cross-check (3.11/3.12)` are. Five security
  workflows run and none of them blocks a merge, so the comment in
  `.github/workflows/zizmor.yml` claiming the step "GATET die CI (rot = blockt
  merge)" is factually wrong. Making it required is the right follow-up, but
  only after this fix lands -- otherwise a blind gate becomes mandatory.
- **The multiscale disclosure is now a repair (PR #115, follow-up).** The
  disclosure below rested on a stated impossibility: that a non-uniform grid
  cannot be used because the GLS layer "whitens with a single AR(1)
  coefficient, which presumes a constant sample interval". That premise is
  false. It describes the *discrete* parametrisation, not the noise process:
  the stationary continuous-time analogue (Ornstein–Uhlenbeck, equivalently
  CAR(1)) has `Corr(t, t+d) = exp(−θ·d)`, so on an arbitrary grid one whitens
  with the per-step `a_k = exp(−θ·dt_k)` and rescales by `sqrt(1 − a_k²)` to
  keep the result homoskedastic. Measured on a two-scale grid with exact OU
  noise, the median `|lag-1 autocorrelation|` of the whitened residuals is
  `0.374` under one constant `ρ` against `0.073` under the per-step coefficient;
  on a uniform grid both give `0.073`.

  Consequences, carried through the whole chain rather than only the grid call:

  - **New module `liouscope.fitting.car1`** — grid classification, the CAR(1)
    θ estimator (profiled conditional MLE), the whitening and its log-Jacobian,
    the exact effective sample size `n² / Σ_jk exp(−θ|t_j − t_k|)`, and an
    exact-transition resampler.
  - **`default_relaxation_grid(gap, *, fast_rate=...)`** builds a two-scale
    window — half the points across `[0, horizon/fast_rate]`, the rest out to
    `horizon/gap` — but **only** when the uniform grid cannot resolve the fast
    mode. Below that threshold the uniform grid is returned bit-for-bit, so no
    system that was already well sampled changes at all. `fast_rate` comes from
    the spectrum (`fastest_decay_rate`, `max(−Re λ)`) and is fail-closed: no
    usable rate means the uniform window plus its warning, never a guess.
  - **`fit_gls_ar1` switches on the grid**, not on the data. `GLSFitOutput`
    gains `theta_car1`, which also disambiguates `sigma` (innovation sd on the
    AR(1) path, stationary sd on the CAR(1) one). The parametric bootstrap
    resamples under whichever model the fit used; feeding CAR(1) parameters to
    the AR(1) resampler was measured to shrink the interval to `0.46` of an
    independent Monte-Carlo spread, against `0.80` for the correct one.
  - **`N_eff` on a non-uniform grid** comes from the CAR(1) form rather than
    Geyer's lag-indexed IPS estimator, which has no fixed time separation to
    sum over there. Against the closed-form ESS on a uniform grid, where both
    are valid, the CAR(1) route sits within `0.97–1.19` across `ρ ∈ [0, 0.99]`
    while Geyer runs to `3.93×` optimistic at `ρ = 0.99`. The uniform path
    nevertheless keeps Geyer: switching it would move every existing anchor and
    is a separate decision.
  - **`samples_per_fast_efolding` is now the minimum over ALL decay modes**,
    and counts only intervals that begin while the mode still has amplitude.
    The old form read `t[1] − t[0]`, which on a fine-then-coarse grid reports
    the fine step and would wave through a mode lost in the coarse tail — a case
    the new default grid creates rather than merely permits. On uniform and
    late-starting grids the value is unchanged.
  - `RelaxationResult` gains `residual_model` (`"ar1"` / `"car1"`) and
    `FitResult` gains `residual_theta_car1`; `t_grid_source` gains
    `"gap_scaled_multiscale"`. All additive and defaulted.

  Measured end to end on two independent damped qubits with rates `1e-6` and
  `1`: the AICc winner M2 now recovers the fast rate as `1.10` (true `1.0`)
  where the uniform window reported `2.17e-05` for it — a confident-looking fit
  of a component that was never sampled — and `beta_D_linear` lands `0.021`
  relative from the certified gap against `0.58` before (and `3.5e4` for the
  legacy absolute window).

  **What is NOT fixed.** The two segments resolve the fastest and the slowest
  mode; an intermediate timescale can still fall between the coarse late
  samples, so `UnderResolvedTransientWarning` remains — measured `0.0019`
  samples per e-folding for the middle mode of a `1e-6 / 1e-3 / 1` system,
  where it correctly fires and names that mode. The AR(1) small-sample bias
  correction is also not carried over to the CAR(1) path: anchoring it at any
  single step of a multi-decade grid was measured to pin the estimate at a
  constant (`1.7158e-05` for every input tested, including true θ of `1e-4`,
  `1e-2`, `1` and `10`), so it is disclosed rather than applied.

- **Multiscale disclosure + stored time grid (PR #115 review round).** Two
  findings on the relaxation-window change below.

  *Unsampled fast modes are now disclosed, not silently fitted.* A uniform
  window scaled to `1/Δ` cannot also resolve a much faster mode: the window must
  reach `~1/Δ` to see the slowest mode relax, while the step must stay under
  `~1/r_max` to see the fastest at all, and 80 uniform samples span only about
  an eightfold separation between them. Verified on two independent damped
  qubits with rates `1e-6` and `1`: the fast mode decays to exactly `0.0` within
  one step. This is **not** a regression introduced by the new window — on that
  same system the previous absolute window put `beta_D_linear` `3.5e4` relative
  away from the true gap, against `0.58` for the gap-scaled one — but fitting a
  component that was never sampled is exactly what the project's fail-loud
  convention exists to prevent. `compute_relaxation_layer` now measures
  `samples_per_fast_efolding = 1 / (r_max · blind)` and emits an
  `UnderResolvedTransientWarning` below `MIN_SAMPLES_PER_FAST_EFOLD = 1`,
  recording the value on the result. `blind = max(dt, t[0])` is the largest
  interval the grid leaves unsampled, not merely the step: `diagnose` permits
  any non-negative start, and a late-starting grid leaves a lead-in that no
  step size compensates for. On `linspace(100, 101, 101)` a rate-1 mode was
  reported at "100 samples per fast e-folding" with no warning, while its
  amplitude at the first sample is `e^-100`, the entire relative-entropy curve
  measures identically zero, and the fit still returned `beta_D = 1.0`. The
  term is exactly `dt` for any grid starting at zero, so the default path is
  unchanged. It is a disclosure, not a repair: widening
  the window is strictly worse for the reported quantity, and a log-spaced grid
  would invalidate the AR(1) whitening. The measure is itself rate-unit
  invariant (pinned by test), so it cannot fire on one choice of time unit and
  not another. V5 (Jaynes-Cummings near the EP, measured `r_max/Δ = 396`)
  legitimately trips it; those tests acknowledge the disclosure by message
  filter with the reason stated inline.

  *The report stores the time grid itself, not only its span.* `t_grid_span`
  alone does not identify the sampling — `[0, 1, 10]` and `[0, 9, 10]` share a
  span of 10 while describing materially different trajectories — and the
  report already serialised three 80-point curves whose abscissa was missing, so
  a consumer could not re-fit, re-plot or audit the rates it reports.
  `RelaxationResult.t_grid` now carries a snapshot (a copy, so later mutation of
  the caller's array cannot rewrite the record). Additive and defaulted; no
  manifest-schema change.
- **The DEFAULT relaxation time grid is scaled to the system's own relaxation
  time. CHANGES NUMERICAL RESULTS** for every `diagnose()` call that does not
  pass an explicit `t_grid` and whose spectral gap is not `Δ = 1`. The
  relaxation layer fits every rate it reports on a time grid, and a decay rate
  carries dimension `1/time`, so the absolute default `linspace(0.0, 10.0, 80)`
  was implicitly a claim about the caller's unit of time. Under the pure
  rescale `L → cL` (identical physics, different unit of time) on an
  amplitude-damped qubit this was measured as:

  | `c` | `beta_D / c` | `beta_D_linear / c` | AICc winner | A-class |
  |---|---|---|---|---|
  | 1e+02 | 1.025 | 0.254 | M0 | A10 |
  | 1e+00 | 1.029 | 0.482 | M2 | A5 |
  | 1e-02 | 1.085 | 0.403 | M0 | A1 |
  | 1e-04 | 1.167 | 0.965 | M0 | A12 |
  | 1e-06 | 1.251 | **109.99** | M0 | A12 |

  — a 22 % drift in `beta_D`, a factor ~430 error in the D17 linear rate at
  `c = 1e-6`, a model-selection flip between M0 and M2, and four different
  mechanism classes for one system. Since physical rates are MHz or GHz rather
  than `O(1)`, this was the common regime, not a corner case.

  The default window is now `[0, RELAXATION_HORIZON / Δ]` at
  `RELAXATION_N_POINTS = 80` uniform samples (`liouscope.diagnostics.relaxation
  .default_relaxation_grid`), i.e. a fixed number of e-foldings of the slowest
  mode — the only choice carried along by the rescaling. Measured after the
  fix: `beta_D / c` and `beta_D_linear / c` invariant to ≤1.2e-3 relative over
  `c ∈ [1e-6, 1e6]` (twelve decades) on both an amplitude-damped and a driven
  dephasing qubit, with a stable AICc winner; the A-class is stable over
  `c ∈ [1e-6, 1]`. The grid is deliberately uniform: the GLS layer whitens with
  a single AR(1) coefficient, which presumes a constant sample interval, so the
  transient layer's two-scale grid must not be reused here.

  *Backward compatibility:* `RELAXATION_HORIZON = 10.0` is chosen so the grid is
  **bit-identical** to the legacy `linspace(0.0, 10.0, 80)` at `Δ = 1`, and
  `Δ ≤ 0` (no resolved decay scale) still returns the historical absolute
  window. `compute_relaxation_layer` gains an optional `gap=` argument;
  `diagnose()` forwards the D1 gap it has already computed, and a direct caller
  who omits it gets the same value recomputed through the same `liouvillian_gap`
  routine, so the two entry points cannot drift apart. An explicit `t_grid`
  remains authoritative.

  *Audit trail:* `RelaxationResult` gains two additive, defaulted fields —
  `t_grid_source` (`"caller"` / `"gap_scaled"` / `"legacy_fixed"`) and
  `t_grid_span` — so which window produced a given set of rates is recorded on
  the report rather than inferred. No manifest-schema change (the run-manifest
  contract is untouched); older serialised reports remain valid.

  *Scope:* this closes the time-grid unit dependence only. Two independent ones
  remain open and are neither fixed nor asserted away here — the least-squares
  solver's own convergence controls (#111) and the rate-dimensioned
  `henrici_eta` / `resolvent_peak` that the classifier still consumes (#101).
  The latter is now pinned as a measured boundary: `henrici_eta` equals `c`
  exactly on the test system and flips A5 → A10 between `c = 1` and `c = 3`
  independently of the grid.
- **Prony fallback seeds are grid-relative (round-16 review; the #108 class
  of defect). CHANGES NUMERICAL RESULTS** on grids far from unit span where
  the Prony estimate falls back (non-uniform sampling, short signals,
  degenerate data). The fallback seeded `(beta, omega) = (1, 1)` in absolute
  rate units, so on a valid non-uniform grid spanning `t = 1e7` the M3b fit
  started seven orders of magnitude off and least-squares "converged"
  (`success=True`) onto the seed itself — measured `[A, beta, omega] ≈
  [0.006, 1, 1]` for true values `5e-8` / `2e-6` — corrupting the fitted
  rate and suppressing the M3b/A8 hypothesis purely because of the rate
  unit. Fallback rates are now `5.0 / t_span` and the success-path
  positivity floors `5e-6 / t_span`, both reproducing the historical values
  exactly at the canonical `t_span = 5` (the same convention as
  `ALPHA_SEED_FLOOR_FRAC` / `M3A_SLOPE_SEED_FRAC`); the M3b fit on the
  measured non-uniform scenario is now unit-invariant across
  `c ∈ [1e-6, 1e6]`.
- **D24 uses the eigenvalue certificate when only the gap is missing
  (round-16 review).** The recomputation branch required `certified_eig`
  even when the caller supplied `petermann_factor` — but that partial path
  consumes no eigenvectors, so a stiff network whose eigenvalue certificate
  resolves a usable gap (measured `3.32e-6`) while only the round-15
  eigenvector gate fails returned an unnecessary unconverged record. The
  certificate now matches what is consumed: `certified_eigvals` when only
  the gap is recomputed, the stricter `certified_eig` when the Petermann
  factor is.
- **D11 is decoupled from the D9 vector gate (round-16 review).** When D9
  is withheld (round-15), the NaN sentinel array flowed into
  `bohr_arithmetic_progression`, which silently filtered it and reported
  the default length `1` as a measured D11 value. D11 consumes only
  eigenvalues, and the eigenvalue certificate frequently still resolves in
  exactly that situation, so its input is now recomputed from the certified
  spectrum; only when the eigenvalues themselves are unresolved does
  `bohr_ap_length` become NaN (the field is now float-typed with NaN as the
  documented unavailable sentinel).
- **Release-note correction (round-16 review, documentation only):** the
  `atol=` opt-in for the legacy absolute Hermiticity gate exists on the
  standalone `is_hermitian` predicate only; the builders never accepted it
  and their relative gate cannot be bypassed. The #109 entry below now says
  so explicitly instead of advertising an unavailable builder argument.
- **certified_eig validates eigenVECTOR residuals before certifying
  (round-15 review). CHANGES NUMERICAL RESULTS** on stiff generators.
  The certificate accepted a decomposition solely because one eigenvalue was
  close to zero — but D19 and the Petermann factors consume the
  eigen*vectors*, and a small `|lambda|` does not vouch for them. Measured
  on a valid stiff classical network: `certified=True, resolved=True` while
  the slow mode's LEFT eigenvector had residual three orders of magnitude
  beyond the certificate bound, i.e. not an eigenvector in any usable sense
  (the right vectors were fine). Acceptance is now per mode and relative —
  `r_j <= max(VECTOR_RESIDUAL_REL_MAX * |lambda_j|, bound)` with the larger
  of the unit-normalised left/right residuals — because `r/|lambda|` is the
  first-order relative error scale of anything computed from the pair, and
  a single operator-scale cutoff does not separate the measured populations
  (healthy `<= 2.1e-10`, legitimate `dgeev-real` repairs a few percent,
  corrupt decompositions 22%–2900%; the calibration is documented at the
  constant). A candidate failing the gate does not end the ladder; when no
  route passes, the certificate reports `certified=False` with the
  offending vector residual, and every vector consumer (D19, D9, D24)
  withholds. `certified_eigvals` is deliberately untouched by this gate:
  the eigenvalues of such a decomposition remain usable for D1/D3/D4.
- **The repair ladder continues past ambiguous candidates (round-15
  review). CHANGES NUMERICAL RESULTS** on stiff generators, in the
  fail-open-to-correct direction. A candidate whose in-band spectrum
  contained an ambiguous mode (#113) previously ended the ladder
  immediately with `resolved=False` — withholding D1 and flooring the
  verdict — even when the very next route resolves the generator cleanly
  (measured: zgeev certified with one ambiguous mode at `6.3e-7` while
  dgeev-real returns a `2.1e-15` stationary mode with none). Both ladders
  now accept only ambiguity-free candidates and fall back to the best
  ambiguous candidate (fewest ambiguous modes) only when every route stays
  ambiguous. The healthy path is unchanged and still lazy.
- **Petermann factors (D9) consume the certified eigendecomposition
  (round-14 review). CHANGES NUMERICAL RESULTS** on stiff generators.
  `petermann_factors` recomputed its own raw `zgeev` decomposition, so on a
  stiff trace-preserving generator it consumed exactly the solver failure
  the spectral and Mpemba layers repair (#112) — and no zero-mode cutoff can
  restore an eigenvalue that is *absent* from the raw spectrum. Measured on
  the stiff four-level fixture: 16 "non-zero" modes with
  `petermann_max ≈ 622.7` against the certified 15 modes with `≈ 2.0`,
  corrupting D9 and the D11 input while the spectral certificate looked
  resolved — a possible false F1 signal no verdict floor would catch. The
  function now uses `certified_eig`; when the certificate is applicable but
  unresolved (#112/#113) both returned arrays are the NaN unavailable
  sentinel, so `petermann_max` becomes NaN and the F1 rung reads UNEVALUABLE
  instead of the empty-array default `K_max = 1.0`, which would assert
  perfect normality.
- **Radius fallback when the zero-mode certificate is inapplicable
  (round-14 review).** Without established trace preservation no zero
  eigenvalue is guaranteed, so the operator-norm certificate bound is not a
  valid zero-mode cutoff: on a non-trace-preserving, strongly non-normal
  input the bound (measured `2.2e3`) exceeded the whole spectrum
  `{-1,-2,-3,-4}` and the round-13 filters discarded every eigenvalue —
  D1 = `0.0` (gapless, firing the F5 reach leg) and an unconverged D24 for a
  well-separated spectrum with true gap `1`. All round-13 call sites
  (spectral layer, Mpemba layer, D9, D24) now use the certificate bound only
  when `certificate.applicable`, and fall back to the radius-based #108
  tolerance otherwise.
- **One zero-mode scale for certification and filtering (round-13 review of
  the #112 machinery). CHANGES NUMERICAL RESULTS** on strongly non-normal
  generators. The `ZeroModeCertificate` accepts a stationary residual up to
  the true eigensolver backward error `rtol * eps * ||L||_2`, but the
  downstream zero-mode filters (`spectral_zero_tolerance`, #108) only see the
  spectrum and used the spectral radius `max|lambda|` as a proxy. For a
  strongly non-normal trace-preserving operator `||L||_2` exceeds the radius
  by orders of magnitude (measured: `3.9e3` on a 4x4 example), so a
  certified-*resolved* zero mode with residual between the two thresholds
  survived the radius filter as a spurious "genuine" mode: D1 reported
  `~1e-12` — occasionally **negative**, impossible for a GKSL generator —
  instead of the true gap `1`, and D9 reported four eigenmodes where three
  exist. Every consumer that holds the operator now filters with the
  certificate's own bound (new shared helper
  `liouscope.numerics.linalg.operator_zero_tolerance`): the spectral layer
  (D1/D3/D4, `has_complex_pairs`), the Mpemba layer (slowest mode, mode
  expansion), `petermann_factors` (D9) and the D24 predictor. Genuine slow
  modes inside the coarser band are not silently swallowed — the #113
  ambiguity split reports them as `resolved=False` and floors the verdict.
  The radius-based default of `spectral_zero_tolerance` is unchanged for
  spectrum-only call sites, and a caller-supplied `atol` still wins.
- **D24 recomputation is routed through the certified eigensolve (round-13
  review). CHANGES NUMERICAL RESULTS** on stiff generators. When
  `compute_zhou_predictor` recomputes an omitted `gap`/`petermann_factor` it
  filtered the raw `zgeev` spectrum, retaining exactly the solver failure the
  spectral and Mpemba layers repair (#112): on the stiff four-level fixture
  D24 reported `gap = 7.28e-6` where the certified solve recovers the
  physical `1.074e-5`, shifting the whole predicted mixing-time window by
  ~30%. The recomputation now uses `certified_eig` and the certificate's
  zero-mode bound; when the certificate is applicable but unresolved
  (#112/#113) the predictor returns an honest unconverged record (infinite
  bounds, NaN gap/K) instead of bounds built on a demonstrably wrong
  spectrum. Caller-supplied values keep bypassing the eigensolve entirely.
- **Hypothesis matrix: a conclusively refuted partial rung is NOT_SUPPORTED,
  not UNEVALUABLE (round-13 review; #102 machinery).** The rungs are
  conjunctions, so one evaluated-false condition refutes a rung no matter
  what a missing sibling measurement would have said (`kreiss = 1` refutes F1
  with or without `petermann_max`). Previously any missing required key
  forced UNEVALUABLE, which also propagated into an UNEVALUABLE A12 fallback
  while the decision ladder deterministically returned A12 — the matrix
  contradicting the decision it documents. `UNEVALUABLE` is now reserved for
  the genuinely open case: no evaluated condition is false and the missing
  evidence could still flip the rung to supported. Absent keys stay listed in
  `missing` for the audit trail either way; claim floors follow the status as
  before (refuted → `NOT_EXCLUDED`, open → `UNDEFINED`).
- **D1 refuses to report a gap it cannot resolve, instead of reporting a fast
  mode (issue #113, PARTIAL). CHANGES NUMERICAL RESULTS** on very stiff
  generators, where the previous value was wrong by orders of magnitude.
  The #108 tolerance carries a safety factor of `ZERO_MODE_EPS_FACTOR = 1e3`
  above the bare backward error `eps * ||L||`. Once the spectral spread grows
  large enough, genuine slow modes fall *inside* that safety factor; the filter
  discards them as "zero" and D1 reads off the next surviving mode — a **fast**
  one. Measured on a four-level classical jump network: `5.0e7` reported for a
  true gap of `1.07e-5`, i.e. wrong by twelve orders of magnitude and in the
  fail-open direction.
  `ZeroModeCertificate` now separates the two readings of an in-band mode: a
  degenerate stationary manifold (conserved quantity / symmetry sector) puts
  its extra zero modes at *machine zero* and is perfectly legal, whereas a
  swallowed slow mode sits above `eps * ||L||`, inside the safety factor.
  Only the latter (`ambiguous_count > 0`) marks the layer unresolved, and D1 is
  then reported as **NaN** — deliberately not `0.0`, which asserts gaplessness
  and fires the F5 reach leg, and deliberately not the fast mode.
  `ZERO_MODE_AMBIGUITY_FACTOR = 30` is calibrated against a **measured**
  distribution rather than chosen: across 83 healthy generators the largest
  genuine in-band `|lambda| / (eps*||L||)` reaches `2.38` (median `0.39`),
  while unresolved slow modes were measured at `4.87` and `4.87e2`. The two
  populations overlap within about `2x`, so the split sits an order of
  magnitude above the healthy maximum rather than between them: a false NaN
  destroys a correct analysis, a missed marginal case only leaves the previous
  behaviour. **Bounded reach, stated explicitly:** roughly one further decade
  of spread is now fail-closed; beyond that the slow modes sink below the
  backward error and the defect is undetectable by any magnitude test. Issue
  #113 stays open for the extended-precision / Krylov route.
- **Spectral layer: the computed spectrum is now checked against an exact
  structural fact before D1/D3/D4 are read off it (issue #112). CHANGES
  NUMERICAL RESULTS** on stiff generators.
  Every trace-preserving generator satisfies `vec(I)^H L = 0` *exactly*, so `0`
  is an exact eigenvalue and a correct eigensolve must return some
  `|lambda| <= ZERO_MODE_EPS_FACTOR * eps * ||L||`. A spectrum without one is
  proof that the solve failed — a theorem, not a tuned threshold.
  This is a **different defect from #108**: #108 fixed the zero-mode *filter*,
  while here the *spectrum being filtered* is wrong, so no separation tolerance
  can repair it (asserted in `tests/test_spectral_certificate.py`: the relative
  and the legacy absolute filter return byte-identical wrong gaps).
  Mechanism: LAPACK `zgeev` deflates a subdiagonal when the Ahues-Tisseur test
  `|h[i,i-1] h[i-1,i]| <= eps |h[i,i]| |h[i-1,i-1] - h[i,i]|` passes. On a stiff
  generator the *large* diagonal entries inflate that bound, so the entire slow
  block deflates to its own diagonal. Measured on a four-level classical jump
  network (rate spread ~1e10, exactly trace preserving): the exact zero mode
  vanished from the returned spectrum, a spurious mode appeared in its place,
  and D1 reported `7.28e-6` for a generator whose true gap is `1.074e-5`
  (independently confirmed against the analytically decoupled population and
  coherence blocks, and against a matrix-exponential decay oracle).
  Note this failure is **invisible to conditioning**: the per-eigenvalue
  condition numbers of the wrong spectrum are 1–25, i.e. the solver reports the
  wrong answer as well conditioned, and explicit balancing does not fix it
  (both measured). It is also **not** repairable by deflating `vec(I)` with a
  dense similarity: that destroys the block structure which made the slow modes
  computable in the first place, and was measured to make 12% of stiff systems
  *worse*. What works is re-solving the same matrix by a route whose deflation
  is not driven by the stiff diagonal.
  `numerics.linalg.certified_eigvals()` therefore tries `zgeev`, then (when `L`
  is real-valued) `dgeev`, then the complex Schur form, then a balanced
  `zgeev`, and returns the **first spectrum satisfying the certificate**. The
  incumbent result is kept byte-identically whenever it is already correct —
  measured across 400 random four-level networks, stiff and well-conditioned
  alike, `zgeev` was retained in 400/400 and no system's gap got worse.
  If no route is certified, `compute_spectral_layer` emits a `RuntimeWarning`
  and marks the layer unresolved rather than reporting a gap it cannot stand
  behind. `SpectralResult.zero_mode_certificate` records the outcome. The
  **field is additive** (it has a default, so the run-manifest contract is
  unchanged), but it is **not report-only**: `classify` reads
  `certificate["resolved"]` and applies `_apply_spectral_certificate_floor`,
  which caps verdict and tier. An unresolved certificate therefore changes the
  reported classification, by design — a certificate that could not withhold a
  verdict would be decoration. This entry previously called the field
  "report-only"; that description was wrong from the commit that introduced the
  floor, and the correction is recorded here rather than silently dropped.
  Since the a posteriori refinement below, the certificate also carries
  `zero_tolerance`, which D1/D3/D4 filter by — a second load-bearing path.
- **Hermiticity validation is scale-relative: `H` is no longer accepted or
  rejected on the basis of its units (issue #109).**
  `is_hermitian` and both Liouvillian builders applied an **absolute**
  `1e-9` tolerance to the Hamiltonian, which carries energy/rate dimension —
  the same defect class as #108, in input validation rather than in a
  diagnostic. Measured in both directions:
  - **fail-open (the serious direction)** — a genuinely non-Hermitian `H` with
    a *relative* defect of `1e-6` passed validation once `||H|| <~ 1e-3`,
    producing a generator that is not GKSL at all, after which every downstream
    diagnostic describes dynamics that are not a quantum channel. The sparse
    builder shared the defect, so both paths accepted it.
  - **false rejection** — an exactly Hermitian `H` reconstructed by a unitary
    similarity carries round-off `~eps*||H||`, which exceeds `1e-9` once
    `||H|| >~ 1e8`, so valid input was refused.
  `EPS_HERMITICITY` is now read as a **relative** tolerance on `max|H|`, so at
  unit scale — the regime of every existing fixture — the gate is unchanged;
  only operators far from unit scale move. The legacy absolute gate remains
  available as an explicit `atol=` opt-in **on the standalone `is_hermitian`
  predicate only** (mirroring how #99 and #108 preserved their predecessors);
  the builders `build_liouvillian` / `build_sparse_liouvillian` deliberately
  expose no such override — their gate is always relative, and pre-validating
  with the predicate does not bypass it. `is_density_matrix` keeps its
  absolute reading: a density matrix is trace-normalised, so that reading is
  already relative to a fixed scale and the rate-dimension argument does not
  apply.
- **Zero-mode separation is scale-relative: D1/D3/D4/D9/D16/D19/D20/D24 no
  longer depend on the choice of rate unit, removing the ZERO-MODE-INDUCED
  verdict flips (issue #108). CHANGES NUMERICAL RESULTS** for generators whose
  spectral radius is far from unity.
  This does **not** make the mechanism verdict unit-invariant in general: the
  A10/F5 branch still gates on the rate-dimensioned `henrici_eta > 1.0`, so
  rescaling can still cross that threshold. That remaining limitation is
  tracked in #101 (slice C) and stated in the README; #108 removes a different,
  independent source of unit dependence.
  The filter deciding which modes are the steady state used an **absolute**
  floor `|lambda| > 1e-10`, duplicated across five modules. A Liouvillian
  carries rate dimension, so this broke in *both* directions under `L -> cL`:
  - **small `c`** — every genuine mode fell below the floor, so D1 collapsed to
    `0.0` (unconditionally firing the gapless F5 reach leg) and the D19
    slowest-mode overlap collapsed to `0.0`, raising a **false A11/F4 Mpemba
    candidate** on the highest-priority rung of the classifier. Measured
    end-to-end on an amplitude-damped qubit with `rho_0 = |+><+|`: the verdict
    moved from `A12/none NOT_EXCLUDED EXPLORATION` at `c = 1` to
    `A11/F4 CANDIDATE CONFIRMATION` at `c = 1e-10` — a textbook system promoted
    to a quantum-Mpemba candidate by a change of units alone. The issue-#68
    non-triviality guard could not correct it, since it depends on the same
    `_slowest_mode` helper.
  - **large `c`** — the round-off zero mode (`~eps * ||L||`) rose *above* the
    floor and was counted as genuine, yielding a **negative spectral gap**
    (`-1.4e-6` at `c = 1e10` for a Rabi-driven damped qubit), which is
    impossible for a GKSL generator by definition.
  The correction is canonical and carries no free parameter: the new
  `numerics.scale.spectral_zero_tolerance()` derives the threshold from the
  spectrum itself as `ZERO_MODE_EPS_FACTOR * eps * max|lambda|` (spectral
  radius — homogeneous of degree one and unitary-similarity invariant, like
  `rate_scale`), with `eps` fixed at DOUBLE-precision machine epsilon: the
  library's own dense solves are guaranteed double (below), so the storage
  dtype of a spectrum says nothing about the precision it was computed in. A
  spectrum from a genuinely single-precision external/GPU solver is the one
  case needing a coarser threshold, is indistinguishable from a downcast
  double result by inspection, and therefore belongs to the caller: the
  eigenvalue-based diagnostics (D1/D3/D4/D16) expose the `rtol` multiplier
  for exactly that, so such callers can widen the filter without reverting to
  an absolute floor.
  **All 21 anchor regressions and the full suite stay green**, but the change
  is *not* confined to rescaled generators: at unit scale the threshold is
  ~2.2e-13 rather than the historical 1e-10, so a mode between those two values
  is now classified as genuine where it was previously discarded. That
  direction is the intended improvement — it is what rescues metastable slow
  modes — and no anchor system carries a mode in that band, which is why the
  reference behaviour is unchanged.
  Non-finite spectra now fail closed rather
  than silently reporting "no non-zero modes" — including on the legacy path,
  since a compatibility switch may restore the old *threshold* but must not
  restore silent acceptance of corrupted solver output. The legacy absolute
  floor remains available as an explicit `atol=` opt-in on every affected
  function, mirroring how #99 preserved the pre-#97 steady-state tolerance.
  **The double-precision solver contract is now enforced, not assumed:**
  `eig_nonhermitian` documents "always LAPACK `zgeev`", but `scipy.linalg.eig`
  dispatches by dtype and genuinely ran single-precision `cgeev` on a
  `complex64` input (measured: ~30x the eigenvalue error of the double solve
  on the same stored matrix; `numpy.linalg` by contrast always computes in
  double and only casts the result back). Since every backward-error tolerance
  above is calibrated against the double solve, all dense eigen/Schur
  boundaries (`eig_nonhermitian`, the Mpemba layer, Petermann/Henrici, D24)
  now promote to `complex128` before solving. Representation error already
  present in caller-supplied single-precision data is the caller's data
  quality and is neither masked nor "corrected". This supersedes the
  storage-dtype-derived epsilon briefly present during review (it discarded
  resolved metastable modes: a `complex64` two-channel generator with rates
  `1.0`/`1e-4`, true gap `5e-5`, reported `5e-1`).
  D1 deliberately does **not** clamp the gap at zero: after the scale-relative
  filter a positive `Re(lambda)` is no longer round-off but a genuinely
  unstable (non-GKSL) mode, and masking it would trade one silent failure for
  another.
  The threshold is a multiple of the eigensolver BACKWARD ERROR
  (`ZERO_MODE_EPS_FACTOR * eps * max|lambda|`), not a fixed fraction of the
  spectral radius. A fixed fraction would impose a dynamic-range ceiling and
  discard the genuine slow modes of a METASTABLE generator (A5): with
  `1e-10 * max|lambda|`, two damping channels at rates `1.0` and `1e-12` (true
  gap `5e-13`) reported a gap of `5e-1`. Calibration measured across amplitude
  damping, Rabi-driven damping, dephasing, a strongly non-normal near-defective
  generator and a 64-dim 3-qubit chain, each at `c in {1, 1e6, 1e12}`: the
  numerical zero mode never exceeded `1.94 * eps * max|lambda|`, so the default
  factor keeps ~500x headroom while resolving genuine modes further down than
  the pre-#108 absolute floor did at unit scale.
  Pinned by `tests/test_zero_mode_scale.py` (tests over
  `c in {1e-10 ... 1e12}`: dimensionless quantities invariant, rate-valued ones
  scaling by `c`, genuine metastable slow modes preserved, no false Mpemba
  candidate, no negative gap, and a discrimination test proving the `atol`
  opt-in really restores the old defect). The suite also pins the **known
  non-invariance** of the mechanism class (A10/F5 still gates on
  rate-dimensioned `henrici_eta`, issue #101), so the limitation stays visible
  instead of being mistaken for a passing invariance claim.
- **Fit seed rate is grid-relative, not an absolute floor (issue #108 class,
  fitting path). CHANGES NUMERICAL RESULTS** for fits on time grids far from
  unit span.
  `initial_guess_m0` floored the seeded decay rate at an absolute `1e-3`. A rate
  is `1/time`, so on a grid spanning `t = 5e10` — exactly what a slow generator
  in small rate units produces — the seed sat `1e7` above the true rate, in a
  region where `exp(-alpha t)` has underflowed flat and the optimiser has no
  gradient. The fit then returned **the floor itself** as the measured rate:
  `beta_D == beta_D_linear == 1e-3` on a system whose true rate was `5e-11`,
  silently corrupting D5/D17 while every spectral quantity looked healthy.
  The floor is now a dimensionless decay depth over the fitted window
  (`ALPHA_SEED_FLOOR_FRAC / t_span`, the rate that decays ~0.5 % across the
  grid), which reproduces `1e-3` exactly at the `t_span = 5` used throughout
  the suite — so seeds there, and the anchors, are unchanged. The
  too-few-positive-samples fallback rate is likewise grid-relative
  (~one e-folding across the window) instead of an absolute `1.0`.
  Model evaluations are additionally bounded in magnitude: capping the exponent
  bounds `exp`, but M3a multiplies it by `(A + B t)`, whose magnitude is
  unbounded in the parameters, and least-squares then squares the product
  inside its own normal equations — overflowing in SciPy's `trf` rather than in
  this module.
  Residual limitation, deliberately **not** claimed as fixed: at `c = 1e-10`
  the least-squares convergence criteria stop tracking the rescaling, so fitted
  rates are asserted invariant only over `c in [1e-6, 1e10]`. Tracked in its own
  issue; non-dimensionalising the fit is the proper resolution.

### Changed
- **Import convention in `AGENTS.md` corrected to the codebase (issue #110,
  documentation only, no code change).** The rule demanded absolute
  intra-package imports; the package has never followed it — measured at 135
  relative import statements across 39 of 53 modules and **0** absolute ones.
  Relative intra-package imports are standard for a `src/` layout, so the
  convention was corrected rather than ~30 modules rewritten. The divergence's
  only effect was that automated reviewers kept flagging conforming code as a
  violation (which is how it surfaced, during the PR #107 review).

### Added
- **Hypothesis-wise evidence matrix + `support_score` + reachability gate
  (issue #102, additive, `claim_status: pending`, no verdict change).**
  - `ClassificationResult.hypothesis_matrix` reports one entry for **every**
    hypothesis of the A1-A12 taxonomy: each decision rung, the A12 fallback,
    and the schema-reserved A6/A7/A9. Each entry records `status`
    (`SUPPORTED`/`NOT_SUPPORTED`/`UNEVALUABLE`/`RESERVED`), the `supporting`
    conditions with the evidence values they read, the failing conditions as
    `counterevidence`, `missing` required evidence keys, an explicit
    fail-closed `claim_floor` and the per-class ordinal `support_score`.
    Claim-floor rules: `RESERVED`/`UNEVALUABLE` → `UNDEFINED` (no rule / no
    evidence — no claim); `NOT_SUPPORTED` → `NOT_EXCLUDED` (a threshold that
    did not fire is absence of support, not proof of absence, issue #70 A5);
    `SUPPORTED` → the verdict the hypothesis would receive were it the winner
    (via the unchanged `_confidence` → `_pick_verdict_tier` → A11
    maximally-mixed-floor pipeline), so the winner's floor equals the
    reported verdict exactly (pinned by test).
  - To keep the matrix from drifting away from the decision, the priority
    chain is now defined **declaratively**: `_ladder_spec()` returns rungs of
    atomic `_Condition` predicates (each naming the evidence keys it reads),
    and `_hypothesis_ladder` (winner + shadow report) and
    `hypothesis_evidence_matrix` are both derived from that one spec.
    Behaviour-preserving: conditions, order, short-circuit evaluation and all
    (class, family, verdict, tier, confidence) outputs are unchanged
    (669-test baseline green, anchors untouched).
  - **`ClassificationResult.support_score` (issue #102 "rename" option 1):**
    the honestly-named twin of `confidence`, with documented, explicitly
    NON-probabilistic ordinal semantics (`0.20 < 0.50 < 0.70 < 0.85 < 0.95`
    ranks rule strength; no calibration evidence exists). `confidence` stays
    as the legacy alias carrying the identical value (pinned equal by test);
    a *calibrated* replacement remains gated on the preregistered validation
    design in issue #102. Additive + defaulted (`NaN`) so serialised older
    results stay valid.
  - **Reachability/ontology gate:** new `liouscope.REACHABLE_A_CLASSES`
    (taxonomy minus `RESERVED_A_CLASSES`, 9 classes) is the coverage
    denominator for any "n of N classes" statement; reserved classes appear
    in the matrix as `RESERVED` with a permanent `UNDEFINED` floor and are
    excluded from claims. `RESERVED_A_CLASSES` is now exported too.
  - The per-hypothesis numerical-uncertainty and perturbation-robustness
    columns from the issue-#102 wishlist are deliberately **not faked**; they
    remain open in the issue. No `MANIFEST_SCHEMA` bump: the run-manifest
    contract is untouched (report fields are additive with defaults).
  - Docs: `docs/explanation/layers-and-taxonomy.md` gains the matrix
    vocabulary and the reachable-denominator rule; README documents
    `hypothesis_matrix`; the tutorial prints `support_score`.
  - Tests: `tests/test_hypothesis_matrix.py` (57 tests: taxonomy coverage,
    SUPPORTED ⟺ ladder-fires metamorphic equivalence, claim-floor truth
    table incl. non-finite `beta_D` and the A11 ensemble override, RFC-8259
    serialisation with `inf` evidence, report-only non-influence, legacy
    default contract).
- **Branch-shadowing report: `ClassificationResult.triggered_hypotheses`
  (issue #102 slice "assess branch shadowing", `claim_status: pending`).** The
  classifier resolves by PRIORITY and returns exactly one dominant `a_class`,
  so a system that simultaneously shows, say, Mpemba overlap *and*
  pseudospectral phantom evidence reported only the first — the concurrently
  supported mechanism was silently erased. The new additive field reports
  **every** hypothesis that fires, in decision order, each as
  `{rule_id, a_class, f_family, shadowed}`.
  `shadowed` keys on the (class, family) pair, **not** on ladder position:
  several rungs can reach the same conclusion — `gap_rate_consistency < 0.05`
  (with D17) fires the strong A1 rung and necessarily the residual `< 0.20`
  rung too — and marking the second one shadowed would report a mechanism
  conflict where none exists. Every firing rung is still listed, so two rules
  supporting one conclusion stay visible as corroboration; only a genuinely
  different suppressed (class, family) counts as shadowing.
  The tuple is rule-level and deliberately **not** deduplicated — one
  suppressed mechanism can occupy several entries (`A1` via both its rungs,
  `A10/F5` via the pseudospectral and the M3a rung) — so the count of
  suppressed mechanisms is the number of distinct `(a_class, f_family)` pairs
  among the shadowed entries, not the number of entries. Documented with the
  counting recipe on the public README surface.
  To keep the report from drifting away from the decision it describes, the
  priority chain was extracted into a single `_hypothesis_ladder()` that
  evaluates all rungs and returns `(rule_id, a_class, f_family, fires)`;
  **both** `_pick_a_class()` (first firing rung, else `A12`) and
  `triggered_hypotheses()` are derived from that one list, so there is no
  second copy of the conditions to fall out of sync.
  **No verdict behaviour changed**: class, family, verdict, tier and
  confidence are computed exactly as before (the ladder preserves the decision
  order; only the early `return`s became eager evaluation, and every directly
  indexed evidence key is unconditionally populated by `_gather_evidence`).
  The report is deliberately **not** consumed by any decision — letting it
  drive verdicts would be a classifier change and belongs behind the
  preregistered calibration study of issue #102. The `confidence` field is
  re-documented in `_types.py` as a heuristic support score, not a posterior
  probability; the `confidence` → `support_score` rename remains open.
  Serialised older results stay valid (default `()`).
- **D14 transient amplitude: projector baseline and norm geometry separated
  (issue #103, `claim_status: pending`).** The legacy D14
  `trans_amplitude_ratio = sup_t ||e^{tL}||_2` conflated three questions. It is
  preserved byte-identically and re-documented precisely as an *unstructured
  Hilbert-Schmidt semigroup norm estimate over the full complex Liouville
  space* — not a state-amplitude ratio. Three additive, advisory fields split
  the confounds apart:
  - `steady_projector(L)` builds the asymptotic Riesz projector `P_inf` from an
    **ordered Schur decomposition plus a Sylvester solve**, not from a single
    arbitrary null vector, so a degenerate stationary manifold yields the
    correct rank-`k` conditional expectation. Semisimplicity of every
    peripheral mode is verified via rank deficiency of `L - λI`; a defective
    zero mode is **fail-closed** (`semisimple=False`, downstream value `NaN`).
    The peripheral tolerance is relative to `||L||_F`, so the split is
    rate-unit invariant (consistent with issue #101).
  - D14b `centered_transient_amplitude` = `sup_t ||e^{tL} − P_inf||_2`, and
    D14d `decaying_transient_amplitude` = `sup_t ||e^{tL}|_decay||_2` on the
    decaying invariant subspace in an orthonormal basis.
    **These are not equivalent**, contrary to the wording of issue #103: at
    `t = 0` the centred form is `||I − P_inf||`, and for a non-trivial oblique
    projector `||I − P|| = ||P||`, so centring alone still carries exactly the
    baseline it was meant to remove. Only the restricted semigroup starts at
    `1`. Both are reported so the difference stays visible; a regression test
    pins the identity.
  - D14c `operational_trace_amplitude` evaluates trace-norm amplification on
    traceless-Hermitian **differences of density matrices**, recorded as an
    explicit lower bound on the induced 1→1 norm (state family, seed and time
    grid are reported). For CPTP dynamics it must not exceed 1, which makes it
    its own contractivity control.
  No classifier change: the F2 branch keeps consuming the legacy D14 until the
  preregistered calibration study in issue #102.

  Hardened after cross-family review of PR #105: the peripheral cutoff is the
  Schur **backward error** `n·eps·||L||_F`, not `sqrt(eps)` (the latter absorbed
  genuinely resolved slow modes — a generator with rates 1 and 1e-8 reported
  rank 4 instead of 1); only genuinely zero modes count as stationary, and an
  **oscillatory** peripheral mode fails closed because `e^{tL}` has no
  time-independent limit then; the new diagnostics validate their time grids
  (finite, non-negative, strictly increasing — a backward-time grid evaluates
  the non-CPTP inverse and would fake a contractivity violation); their default
  grids include `t = 0`; the run seed is threaded into D14c and recorded in
  `TransientResult.transient_seed`; and `compute_transient_layer` computes the
  propagator sweep **once** and shares it across the variants.
- **Scale-relative non-normality/pseudospectrum diagnostics (issue #101
  slice A, `claim_status: pending`).** One shared operator rate scale
  `liouscope.numerics.scale.rate_scale(L) = ||L||_F` (documented zero-operator
  semantics, fail-closed on non-finite input) now underpins additive,
  dimensionless variants of the rate-dimensioned legacy diagnostics: D8b
  `henrici_relative = η_N/||L||_F` in `[0, 1]` (clip-tolerance fail-closed),
  D10b `kreiss_grid_lower_bound` (dimensionless grid, local refinement, edge-
  maximizer + convergence metadata in the new `KreissGridEstimate`), scale-
  relative D11b/D12 (`resolvent_peak_scaled`, `ridge_fwhm_rel`), D13 with
  `eps_abs = eps_rel · rate_scale` (`pseudospectral_radius_rel`) and the new
  gap-directed intrusion diagnostic `pseudospectral_abscissa(_rel)` via
  `numerics.pseudospec.pseudospectrum_extent` (single-sweep radius+abscissa,
  NaN "under-resolved" marker instead of a fake `0.0`). All are exactly
  invariant under a positive unit rescale `L → cL` for
  `c ∈ {1e-10 … 1e10}` — pinned by the new slice-B conformance suite
  `tests/test_scale_conformance.py` (invariance, rate-valued `~c` scaling,
  D14 `t → t/c` metamorphic agreement, zero/normal/gapless-normal/Jordan
  oracles, unitary-basis invariance, fail-closed guards). The new fields are
  additive with NaN/False defaults on `NonNormalityResult`/`ResolventResult`
  (older callers and serialised results stay valid), surfaced as **advisory**
  evidence keys (`ADVISORY_EVIDENCE_KEYS` extended; the pinned metamorphic
  non-influence test covers them) and as pending-stamped
  `D8b_henrici_relative`/`D10b_kreiss_scaled` entries in the stability
  report. **No classifier/verdict behaviour changed**: per #101, the F5 gate
  switch is deferred to the preregistered calibration study + independent
  physics review. No manifest-contract change (run manifest fields
  unchanged, schema stays 1.5.0).

### Changed
- **Estimator labelling for D10 (issue #101 re-audit).** The docstrings of
  `kreiss_constant` and the non-normality module no longer describe the
  legacy grid search as "Mitchell 2020": the value is a finite-grid **lower
  bound** without globality certificate. Values are byte-identical; docs
  only.
- **Docs honesty (issues #101/#102 release policy).** `confidence` is now
  documented as a deterministic heuristic support score (NOT calibrated; the
  tutorial's "calibrated 0..1" claim is fixed) and the docs state explicitly
  that the A10/F5 verdict path is not yet rate-unit invariant, with the new
  scale-relative diagnostics listed as pending advisory evidence
  (`docs/explanation/layers-and-taxonomy.md`).
- **`MANIFEST_SCHEMA_VERSION` 1.4.0 → 1.5.0 — injective input-hash encoding
  (issue #97 item 4).** `compute_input_hash` now absorbs each input object as a
  *length-framed, type-tagged* field (`tag || len(payload) || payload`) instead
  of a bare `repr`/byte concatenation. The old encoding was not injective:
  distinct input tuples could collide when their serialised forms concatenated
  to the same byte stream — e.g. `compute_input_hash(12, 3)` and
  `compute_input_hash(1, 23)` both hashed `"123"`. Within `diagnose()` (fixed
  arity/types) the collision was practically unreachable, but `compute_input_hash`
  is exported public API, so the derivation is hardened and the schema stepped.
  Migration: input hashes and run IDs are, as always, comparable only within one
  `schema_version`; 1.4.0 manifests remain valid historical records but do not
  re-derive under 1.5.0. Pinned in `tests/test_manifest.py`
  (`test_input_hash_framing_is_injective`). Docs (`README`, `docs/CANON_STATUS`,
  `docs/DEVELOPMENT_MIGRATION_0.6.0.dev0`, reproducibility tutorial/how-to/
  explanation) updated to `1.5.0`.

### Fixed
- **`steady_state` / `sparse_steady_state` tolerance is now scale-relative
  (issue #97 item 5).** The dense null-space tolerance was
  `max(atol, n2·eps·s[0])` with a default **absolute** floor `atol = 1e-9` in
  arbitrary rate units; a Liouvillian has rate dimension, so a pure change of
  units `L → c·L` flipped the uniqueness diagnosis. Symptom: `1e-10 · L` for
  amplitude damping (unique steady state `|0⟩⟨0|`) raised
  `DegenerateSteadyStateError` with a wrong "null space has dimension 4"
  diagnosis, and with `allow_degenerate=True` returned a wrong state plus a
  warning asserting non-uniqueness as fact. The tolerance is now
  `max(atol, max(rtol, n2·eps) · s[0])` with `rtol = 1e-9` (relative, new
  keyword) and `atol = 0.0` (absolute floor now **opt-in**); the near-zero-trace
  check inside the normaliser is decoupled from `atol` (the null-vector
  candidate has unit 2-norm, so that check is dimensionless). The sparse guard
  in `sparse_steady_state` gets the same semantics: guard threshold
  `max(tol·scale, |sigma_shift|)` with `scale = sqrt(‖L‖₁‖L‖∞)` (cheap upper
  bound on `s_max`) and a default `sigma_shift` chosen relative to that scale
  (`None` → `1e-8·scale`) instead of the fixed absolute `1e-8`. Fail-closed
  direction preserved: genuine degeneracy is detected at every scale. Pinned in
  `tests/test_lindblad.py` (`…_invariant_under_rate_rescaling`,
  `…_degeneracy_still_detected_at_small_scale`, `…_atol_is_an_opt_in_absolute_floor`)
  and `tests/test_sparse.py`
  (`test_sparse_steady_state_diagnosis_invariant_under_rate_rescaling`).
  API note: `steady_state(..., atol=…)` keeps its absolute-floor meaning but no
  longer doubles as the trace threshold; `sparse_steady_state(..., sigma_shift=…)`
  keeps its meaning when passed explicitly. Anchors unaffected (verified
  2026-07-13: `pytest tests/test_anchors.py` green, all canonical fixtures are
  O(1)-scaled where relative ≈ old absolute tolerance).
- **D7b `entanglement_asymmetry` now computes the Rylands charge-sector measure
  (issue #97 item 1).** The previous implementation applied a full single-qubit
  Pauli twirl, which maximally mixes the twirled qubit and yields an entropy
  *deficit* `S(rho_1) + ln2 − S(rho)` rather than the published
  Ares–Murciano–Calabrese / Rylands entanglement asymmetry
  `ΔS_A = S(Σ_q Π_q ρ Π_q) − S(ρ)` with U(1) charge-sector projectors. The
  symptom: a Bell state `(|01⟩+|10⟩)/√2`, which lives entirely in the single
  charge sector `q=1` and is therefore exactly symmetric (`ΔS_A = 0`), was
  reported as `2 ln2 ≈ 1.386`. D7b is now the charge-block-dephasing measure
  (total magnetisation `Q = n_1 + n_2` for the supported `d=4` block). D7b is
  advisory-only — it never feeds a classifier verdict — and is not an anchor
  fixture, so this changes no `tests/test_anchors.py` behaviour and no gate
  outcome; it corrects a mislabelled report value. Pinned in
  `tests/test_relaxation.py::test_d7b_entanglement_asymmetry_is_rylands_charge_measure`.
  `CITATION.cff` stays pinned to released v0.5.0 per its own policy (the citable
  diagnostic surface — that D7b exists — is unchanged); the corrected methodology
  is recorded here for the next release's citation.
- **AR(1) bias-correction docstrings corrected to match measured behaviour
  (issue #97 item 3, §6 Reality-Anchor).** `fitting/neff.py` claimed the raw
  lag-1 estimator is biased by `−(1+3ρ)/n` and that the frozen first-order
  correction `(ρ̂(n−1)+1)/(n−3)` "removes the leading O(1/n) bias term". Monte-Carlo
  (40k reps) shows the raw bias is empirically closer to `−(1+4ρ)/n` and the
  correction leaves a residual `O(1/n)` downward bias of order `−2ρ/n`
  (e.g. `−0.013` at `n=80, ρ=0.5`). The **formula is unchanged** — it stays the
  audit-frozen first-order closed form — but the docstrings now state the true
  cancelled/residual terms and tie the residual to the existing small-`n`
  warning, so the documented claim matches the code. No numerical/result change.
- **Fail-closed hardening batch (2026-07-12 full-repo deep review).** Three
  independent review passes (numerical core, classifier gates, IO/manifest/CI)
  found paths where malformed or non-finite input could silently *upgrade* a
  verdict, bypass a gate or fabricate a result. All fixes below are pinned in
  `tests/test_failclosed_hardening.py` (25 tests) plus additions to
  `tests/test_sparse.py` / `tests/test_lindblad.py` / `tests/test_export.py`;
  methodology-gated findings that need physics decisions are tracked in
  issue #97, not blind-fixed here.
  - **A11 floor override now type-gated** (`diagnostics/api.py`). Any
    duck-typed object exposing `permits_claim_floor_override=True` could lift
    the single-state maximally-mixed A11 floor, bypassing all provenance
    validation in `ensemble.py`; non-`EnsembleEvidence` input now raises
    `TypeError` fail-closed.
  - **Non-finite symmetrised gaps no longer grant the issue-#80 A1
    certificate** (`diagnostics/classification.py`). `kms_gap=inf` (ratio
    collapses to 0.0 <= 1.2) or `gns_gap=inf` (passes the `>=` floor test)
    silently granted `sym_gap_corroborated` and upgraded A1 to
    CONFIRMED/PUBLICATION_GRADE 0.95; both certificate legs now require
    finite gaps.
  - **F5 gapless phantom limit fires when the GNS gap is also floored**
    (`diagnostics/classification.py`). With `gap=0` AND `gns_gap=0` (the
    realistic gapless case) the old `inf > inf` comparison was False and the
    documented gapless-phantom contract never fired, falling through to A12.
  - **Malformed steady-state shapes fail closed in the maximally-mixed floor**
    (`diagnostics/classification.py`). A still-vectorised `(d^2,)` steady
    state read as "not maximally mixed" and silently disabled the A11 floor;
    uninterpretable shapes now raise. The documented `d < 2` placeholder
    behaviour is unchanged.
  - **`EnsembleEvidence` rejects duplicate `input_hashes`** (`ensemble.py`).
    Two paired runs with identical input hashes are the same system + initial
    state (no ordering-parameter variation) and are structurally not a
    reference-family comparison.
  - **`build_liouvillian` / `build_sparse_liouvillian` input gates**
    (`core/lindblad.py`, `sparse/build.py`). NaN/inf rates passed the sign
    test (`NaN < 0` is False), an all-real ±inf diagonal H passed the
    Hermiticity gate, and the sparse builder skipped Hermiticity/rate/shape
    validation entirely (accepting non-GKSL generators the dense twin
    rejects). Both builders now share the same fail-closed gates;
    `examples.v4_thermal_two_level` additionally rejects non-finite
    `beta`/`omega`.
  - **`sparse_steady_state` degeneracy guard (sparse/dense parity, S1 audit
    anchor)** (`sparse/arnoldi.py`). Pure-dephasing-like degenerate NESS
    manifolds returned an arbitrary (not even PSD) ARPACK vector silently
    while the dense path raised `DegenerateSteadyStateError`; the sparse path
    now checks the two smallest-magnitude eigenvalues and fails closed, with
    the same `allow_degenerate=True` escape hatch.
  - **`steady_state` no-null-vector fallback is no longer silent**
    (`core/lindblad.py`). An invertible superoperator (no steady state at
    all) returned the smallest-singular-value direction with residual
    `||L rho|| = O(1)` and no signal; the fallback now emits a
    `RuntimeWarning` carrying the residual, the docstring describes the
    actual mechanism (SVD direction, not "smallest-real-part eigenvector"),
    and degenerate `(0, 0)` / non-2-D inputs get structured `ValueError`s
    instead of a bare `IndexError`.
  - **`diagnose()` validates `t_grid` like every other boundary input**
    (`_diagnostics.py`). A NaN-contaminated grid propagated through
    `expm(L t)` and still produced a finite, confident-looking `beta_D`;
    non-finite, negative, unordered or non-1-D grids now raise.
  - **Zhou predictor early return honours caller-supplied arguments**
    (`_zhou.py`). The all-zero-modes return hard-coded `gap=0.0` /
    `petermann_factor=nan`, overwriting explicitly passed values so the
    manifest-grade record contradicted its own call.
  - **`dump_report` writes RFC 8259-valid JSON** (`io/export.py`). The
    default `allow_nan=True` emitted bare `Infinity`/`NaN` tokens (evidence
    ratios are legitimately inf), which strict consumers (JavaScript
    `JSON.parse`, Postgres `jsonb`, serde) reject; Python's lenient parser
    hid it from the round-trip tests. Non-finite floats are now tagged
    `{"__nonfinite__": "inf" | "-inf" | "nan"}` (mirroring the `__complex__`
    tagging) and all three JSON writers (`dump_report`, `dump_manifest`,
    `dump_stability_report`) enforce `allow_nan=False`.
  - **CI/tooling drift.** The pre-commit ruff hook (v0.12.1) linted with a
    materially different rule engine than the CI gate (ruff==0.15.20) — now
    pinned together with a co-bump note. `docs/requirements.txt` was
    lower-bound-only while RTD builds with `fail_on_warning: true`; the RTD
    toolchain is now pinned exactly (sphinx 9.0.4 / furo 2025.12.19 /
    myst-parser 5.1.0, verified clean under `sphinx-build -W`).
- **Contributor-docs drift.** `CONTRIBUTING.md` still pointed the clone URL at
  the defunct `coworker-research` org (the same drift the packaging metadata
  fix already removed from `pyproject.toml`); it now points at
  `marcohost33-maker/Liouscope`. The lint command was aligned with AGENTS.md
  (`ruff check src tests benchmarks` — `benchmarks/` is part of the CI lint
  gate and was missing from the contributor instructions).
- **Support / governance statement in the README** (issue #72 item 3, JOSS
  community gate). The Contributing section now states explicitly where to get
  help (GitHub issues, no separate channel) and who makes maintainer decisions
  (repository owner; methodology changes via `CHANGELOG.md` / ADRs).

### Added
- **Docs slice 2: Diátaxis sections written out** (issue #72 item 2,
  follow-up slice). The Tutorials, How-to and Explanation stubs are replaced
  with hand-written content: two tutorials (first diagnostic run;
  reproducible runs with SPEC 7 `rng` and manifests), four how-to guides
  (manifest export/validation, QuTiP cross-checks, A11 `EnsembleEvidence`,
  D24 Zhou predictor) and three explanation pages (why "no single number",
  D1–D24 layers + A1–A12 taxonomy + verdict vocabulary, auditable
  reproducibility). All code snippets were executed against the current API
  as part of the change; `sphinx-build -W` stays clean (MyST `dollarmath`
  enabled for the math blocks).
- **QuTiP dynamics differential oracle** (`tests/test_qutip_dynamics_oracle.py`,
  007acc portfolio-audit 2026-07-07 ask). The spectral oracle suite never
  exercised the time-domain propagation that the relaxation layer (D5–D7)
  fits against. New coverage: closed-form trajectory oracles for amplitude
  damping and pure dephasing, CPTP invariants (trace/Hermiticity/positivity)
  at every propagated time point, and QuTiP differentials — `_evolve`
  trajectories against `qutip.mesolve` (independent adaptive-ODE integrator)
  and `expm(L t)` against the exponential of QuTiP's independently built
  Liouvillian. 8 tests; the QuTiP half runs under the existing
  `qutip` marker / `ci-qutip.yml` job.
- **FAIR / registry badges in the README** (issue #72 item 5, "Kleinvieh").
  PyPI version badge (the package is live on PyPI), Zenodo version-DOI badge
  (10.5281/zenodo.21246109, verified 2026-07-08) and the fair-software.eu
  badge at its honestly measured 4/5 (●●●●○: public repository, license,
  registry, citation; the checklist dot requires an OpenSSF Best Practices
  badge, which is future work). Badge state follows the `howfairis` checker
  semantics (Zenodo does not count as *registry* there — PyPI does).
  PEP 735 `[dependency-groups]` was evaluated and **deliberately not added**:
  per the issue's own criterion it only pays off once CI moves to uv, and
  mirroring the extras into groups today would create a second place for the
  dependency list to drift.
- **Sphinx + Read the Docs documentation skeleton** (issue #72 item 2).
  A `docs/` Sphinx site (furo theme, MyST Markdown, `autodoc` + `napoleon`
  API reference) organised along the Diátaxis structure
  (tutorials / how-to / reference / explanation), plus a `.readthedocs.yaml`
  (v2) and `docs/requirements.txt` / a `docs` optional-dependency group.
  Builds clean under `sphinx-build -W` (warnings-as-errors); RTD mirrors that
  gate via `fail_on_warning: true`. The Reference section is auto-generated
  from the public `liouscope.__all__` surface; tutorials / how-to /
  explanation are intentional stubs for a follow-up slice.
- **JOSS paper skeleton** (issue #72 item 3). `paper/paper.md` +
  `paper/paper.bib` following the JOSS 2026 section requirements (Summary,
  Statement of need, State of the field, Software design, Research impact, AI
  usage disclosure). All six bibliography DOIs are resolver-verified; author
  identities/ORCIDs and research-impact evidence are flagged TODO (not
  fabricated) and must be completed before submission.
- **SPEC 7 `rng` keyword, additive phase (a)** (issue #72 item 1).
  `diagnose()`, `seed_everything()` and the D18 surface
  (`compute_lep_layer` / `initial_state_sensitivity`) now accept a SPEC 7
  `rng` argument (int, `numpy.random.SeedSequence`, `Generator` or
  `BitGenerator`) alongside the legacy `seed`; supplying both raises
  `ValueError`. `rng` inputs are normalised to a *derived integer seed* by the
  new public bridge `liouscope.derive_seed` (re-exported from
  `liouscope.io.seed` with the `SeedLike`/`RNGLike` aliases), and that derived
  value is what the run manifest records -- the manifest `seed` field,
  `make_run_id` derivation and schema version are unchanged, so a manifest
  alone still reproduces the run. Passing a `Generator` consumes one draw from
  the caller's generator (SPEC 7 consumption semantics). Legacy `seed`-only
  and no-argument calls remain byte-identical (defaults 42 / 7 preserved).
  `seed` stays fully supported in this phase; deprecation is a later,
  separate SPEC 7 phase. Contract pinned in `tests/test_spec7_rng.py`.

### Changed
- **Coverage ratchet 80 → 90** (issue #72 item 4). Measured branch coverage on
  the baseline (Python 3.14) was 94.61%. The `--cov-fail-under` gate in CI and
  the new `[tool.coverage.report] fail_under` in `pyproject.toml` are both set
  conservatively to 90 (up from the previous fixed 80), leaving headroom for
  cross-version variation on the 3.10–3.14 matrix. `CONTRIBUTING.md` updated to
  match.
- **Release identity and provenance hardening.** Released `v0.5.0` remains
  immutable; default-branch VCS installs now report `0.6.0.dev0`. Manifest
  schema `1.4.0` adds the canonical structured-ensemble-evidence digest to
  the input-hash domain when evidence participates; hashes are comparable
  only within one schema version.
- **A11 typed evidence gate.** A single state on `rho_ss = I/d` remains
  `UNDEFINED / EXPLORATION`. Public `ensemble_confirmation=True` is rejected
  fail-closed. Only validated immutable `EnsembleEvidence` with `PASS` and
  reason `ENSEMBLE_MPEMBA_CONFIRMED` may suppress the floor. The evidence
  binds manifest/run/input digests, family ordering, comparison and
  uncertainty methods, software version, and distinct producer/reviewer
  attestations; its digest enters the run hash and its payload remains in
  `DiagnosticReport.extras`.
- **PyPI publication privilege-separated.** Manual dispatch is build/QA only
  without OIDC. The upload job is restricted to a published release, explicit
  tag checkout, the protected `pypi` environment, the enable flag, and repeated
  source/artifact/tag/commit identity checks. External PyPI/Zenodo/SWHID gates
  in issue #50 remain open.

### Added
- **Classifier semantics debt B3/B4 made explicit contracts** (issue #70,
  completes the sub-findings PR #81 left open; A5/A6/A8/A9 already on main).
  Both changes are **behaviour-preserving** -- no real-input classification
  result changes; the sacred anchor suite (`tests/test_anchors.py`) and the
  V1-V5 golden classification assertions stay byte-identical green.
  - **B3 -- reserved A-classes A6/A7/A9.** The taxonomy `A1-A12-v3.1` defines
    twelve classes but `_pick_a_class` emits only nine; A6 (accelerated-decay),
    A7 (weak-dissipation singular, Mori 2024) and A9 (prethermalization/ETH) have
    no decision branch yet. They are now recorded in `_consts.RESERVED_A_CLASSES`
    as a discoverable code-level contract analogous to `RESERVED_DIAGNOSTIC_SLOTS`
    (D21-D23), so the "12 classes" name stays honest instead of silently
    unreachable. A static-AST reachability test forces the contract to stay in
    lock-step with the code (wiring A6/A7/A9 later must update the reserved set).
  - **B4 -- advisory (unused) evidence named.** `lep_proximity` (D16),
    `bohr_ap_length` (D11) and `mpemba_expansion_alpha` (D20) are surfaced in the
    `evidence` dict for audit but deliberately do NOT influence
    class/verdict/confidence. `classification.ADVISORY_EVIDENCE_KEYS` names that
    contract; a metamorphic test proves the non-influence (perturbing each key
    across `{0, ±1e9, ±inf, nan}` leaves the decision invariant). Wiring any of
    them (e.g. D18 `initial_state_sensitivity` as an A1 confidence *dampener*) is
    a class-influencing design decision with false-positive risk and is left to a
    dedicated PR with anchor + FP coverage -- not blind-hooked here. Pinned by
    `tests/test_classifier_semantics_debt.py` (8 tests, executed).
- **Anti-overfit gates wired into the claim vocabulary** (issue #71 B2). The
  residual-whiteness (Ljung-Box, `fitting/whiteness.py`) and temporal-holdout
  (`fitting/holdout.py`) gates were implemented and unit-tested but exported by
  nothing and connected to no claim-level concept. They are now exported from
  `liouscope.fitting`, and a new `fitting/claim_gate.py::assess_relaxation_claim`
  maps their verdicts onto the StabilityReport `SAFE/REVIEW/BLOCK` vocabulary
  *fail-closed* (worst-wins): a rejected holdout -> `BLOCK`, non-white residuals
  or an un-run gate -> `REVIEW`, both gates run and passing -> `SAFE`. The result
  feeds straight into `build_stability_report(claim_level=...)`. This is purely
  additive -- `diagnose()` behaviour is unchanged; callers opt in. New
  `tests/test_claim_gate.py` pins the full truth table (10 tests, executed).
- **D21-D23 reserved-slot contract** (issue #71 C2). The `D1-D24` schema name
  spans slots that are defined in the Drive-side canon but not implemented in
  this repository. `_consts.RESERVED_DIAGNOSTIC_SLOTS` now records D21-D23 as an
  explicit, discoverable code-level contract next to `DIAGNOSTIC_SCHEMA_VERSION`,
  each marked "reserved ... not implemented", so the "24 diagnostics" name stays
  honest. Pinned by `tests/test_reserved_slots.py`.

### Changed
- **`MANIFEST_SCHEMA_VERSION` bumped `1.2.0` -> `1.3.0` (provenance-derivation
  contract change; MIGRATION NOTE).** The `run_id`/`input_hash` fix below widens
  the set of hashed inputs, so **for the same physical input the derived
  `input_hash` and `run_id` VALUES now differ from v0.5.0/main** (empirically:
  input_hash `1ac0e089…` -> `20a2f552…`, run_id `face535e…` -> `43016c65…` on the
  reference small system). This is intentional (it fixes the collision described
  under *Fixed*), but it is **backward-incompatible for provenance**: a `run_id`
  archived under schema `1.2.0` (v0.5.0 or earlier) does **NOT** re-derive under
  `1.3.0` — the old key is stable and valid *within* `1.2.0`, it is simply not
  comparable across the bump. The JSON manifest STRUCTURE (field list, types,
  `additionalProperties:false`) is unchanged, so a `1.2.0` manifest still parses;
  only the hash-derivation domain changed, which is exactly what the
  `schema_version` bump signals. **Migration:** consumers that key archives or
  reproducibility checks on `run_id`/`input_hash` must (a) treat hashes as
  comparable only *within* a single `schema_version`, and (b) re-emit manifests
  under `1.3.0` if a stable cross-version key is required — there is no value-level
  back-migration (the pre-bump inputs were never hashed). The
  `MANIFEST_SCHEMA.json` `run_id`/`input_hash` descriptions now state the
  schema_version-scoping explicitly so the constraint is machine-discoverable.
  (AGENTS.md Definition-of-Done #6: run-manifest contract touched -> schema bump +
  migration note.)
- **D17 gap-rate consistency is now dimension-coherent** (issue #69). D17 was
  `|beta_D - Delta| / Delta`, comparing the relative-entropy fit rate `beta_D`
  directly with the spectral gap `Delta`. Relative entropy near the steady state
  `pi` is *quadratic* in `(rho - pi)` when `pi` is faithful (full-rank), so it
  decays at `2*Delta`; when `pi` is rank-deficient the null-space-leakage term is
  *linear*, so it decays at `1*Delta`. That metric multiplier `m in {1, 2}`
  (verified empirically across V1-V5: `m ~ 2.0` for faithful `pi` V1/V2/V4,
  `m ~ 1.05` for rank-deficient `pi` V3/V5) inflated D17 (dephasing `~3.3`,
  amp-damp `~1.1`) and made the A1 "gap-controlled" label *unreachable for every
  system*. D17 now uses `beta_D_linear`, the dominant decay rate of the **linear
  trace-distance curve** (LIOU-F-018), which decays at the bare mode rate and is
  therefore dimension-coherent with `Delta`. The relative-entropy rate `beta_D`
  is unchanged (still the headline relaxation rate; the fit/bootstrap/anchor
  pipeline is untouched). The classifier now exposes `beta_D`, `beta_D_linear`,
  `gap` and the implied multiplier `d17_metric_multiplier` in the evidence dict
  (the factor is explicit and auditable, not hidden), and a genuine single-mode
  gap-controlled system can now earn A1 "gap-controlled" (family "none" -- see
  issue #70 A6 below, which corrected the A1 family from F1). The A1 early-branch
  is ordered *after* the F1-F5 gap-failure families and only *before* the
  relative-entropy-shape branches (M2/M3a/M3b): `gap_rate_consistency` +
  `linear_fit_model` are initial-state-dependent, so a strongly non-normal
  phantom/skin operator with an `rho_0` that excites only the slow gap mode must
  NOT shadow its true (operator-intrinsic) F5/F2 mechanism -- it stays A10/F5
  (resp. A4/F2), not A1 (Equalita #79 review). No V1-V5 mechanism label changes
  (golden-pinned end-to-end against baseline `3fef6a1`); only the D17 *number* is
  corrected. New end-to-end regression
  `tests/test_validation_systems/test_d17_gap_coherence.py` (20 tests, incl. V1-V5
  a_class golden + an adversarial non-normal-phantom shadow test) plus synthetic
  ordering regressions in `tests/test_classification.py`. Additive
  fields `RelaxationResult.beta_D_linear/linear_fit_model` and
  `LepResult.beta_D_linear` are defaulted, so serialised reports stay valid;
  `compute_lep_layer(beta_D=...)` -> `compute_lep_layer(beta_D_linear=...)` and
  the `gap_rate_consistency(beta_D=...)` param -> `rate=...` (both internal).
- **U1 solver uncertainty now reads from a named nominal floor**
  (issue #71 B5). `compute_uncertainty_layer` reported a bare `1e-10` magic
  number for U1 when no `solver_residual` was supplied; it now reads
  `_consts.U1_NOMINAL_FLOOR` and the docstring states plainly that U1 is a
  conservative *placeholder* (not a measured residual) unless the caller runs
  an ODE-tolerance sweep -- which `diagnose()` does not. Same numeric value, no
  behaviour change; the semantics are now explicit in code.
- **Classifier semantics debt cleared: A1 family, F5 dimensional coherence,
  LEP degeneracy, dead EXCLUDED verdict** (issue #70, A5/A6/A8/A9). Four
  semantic corrections to the A1-A12 classifier, each with a physics rationale:
  - **A6 -- A1 now maps to family `"none"`, not `F1`.** `F1` is the Mori-Shirai
    *overlap gap-FAILURE* mechanism (PRL 125, 230604); A1 (asymptotic-gap-
    controlled, primitive QMS) is precisely the *no-gap-failure* case. Tagging
    the healthy gap-controlled label with a gap-FAILURE family was a category
    error. `"none"` = "No gap-failure mechanism flagged" is A1's correct family.
    (`tests/test_classification.py` + `test_d17_gap_coherence.py` updated to pin
    A1/`"none"`; the #69 dimension-coherence logic is untouched.)
  - **A8 -- the F5 phantom-relaxation rule is now dimension-coherent and
    scale-invariant.** The old rule `pseudospectral_radius > 2 * gap_to_gns_ratio`
    compared a RATE (the D13 radius `max{|z|: z in sigma_eps(L)}`) against a
    dimensionless ratio, so rescaling the Liouvillian `L -> cL` (a pure change of
    time unit) flipped the A10/F5 verdict. The rule now compares the
    dimensionless pseudospectral *reach* `radius / gap` (how far the
    eps-pseudospectrum extends relative to the asymptotic decay rate `Delta`,
    the physical phantom signature, Znidaric 2023) against `2 * gap_to_gns_ratio`
    -- both sides dimensionless, scale-invariant to leading order. A vanishing
    gap is treated as infinite reach (the gapless/critical phantom limit). New
    metamorphic rescale tests over `c in [1e-3, 1e3]` pin no verdict flip, plus a
    regression proving the old bare-radius rule *would* have flipped.
  - **A9 -- `lep_proximity` (D16) no longer blind to exact degeneracies.** The
    min-separation scan skipped every pair with `sep <= atol`, so an exactly
    degenerate eigenvalue pair -- the STRONGEST exceptional-point signal (two
    eigenvalues coalescing) -- was invisible, and a fully degenerate spectrum
    returned `inf` ("maximally far from an EP"), the exact inverse of the
    physics. Coalescence now yields proximity `0.0`; the candidate-count loop
    uses the same data and a `max(10*min_sep, atol)` window, so the two loops are
    mutually consistent. (D16 measures eigenvalue proximity only; genuine
    defective EP vs semisimple degeneracy is disambiguated by the Petermann
    factor D9, as before.) New edge tests cover exact/full/sub-atol degeneracy.
  - **A5 -- the unreachable `EXCLUDED` verdict was removed** from the `Verdict`
    Literal (and `_consts.VERDICT_EXCLUDED`). A single-pass, maximum-evidence
    classifier reports the best-fit A-class with its support and never reports a
    class it is simultaneously ruling out, so a per-class active-rejection
    verdict is not expressible in this architecture -- the value was permanently
    unreachable through `diagnose()`. The old `confidence < 0.30 -> EXCLUDED`
    branch was also semantically wrong (low confidence = epistemic "unresolved"
    = `NOT_EXCLUDED`, not counter-evidence); low confidence now correctly yields
    `NOT_EXCLUDED`. **API note:** `Verdict` narrows from 5 to 4 members; this is
    a type-surface narrowing only (runtime `diagnose()` output is unchanged --
    it never emitted `EXCLUDED`). Genuine active exclusion is deferred to a
    future per-hypothesis scoring mode. B3 (unreachable classes A6/A7/A9) and B4
    (unused D16/D18/D11/D12/D20 evidence) are analysed but NOT wired in this PR
    (see PR body) -- both are class/verdict-influencing design decisions that can
    introduce false positives and are deferred to dedicated PRs with anchor
    coverage.

### Fixed
- **A1 PUBLICATION_GRADE now requires a positive symmetrised-gap certificate,
  not threshold exhaustiveness** (issue #80; classification-semantics change in
  a dedicated PR per AGENTS.md §3; the twin of the #88 fix). The A1 early
  branch awarded CONFIRMED/PUBLICATION_GRADE (confidence 0.95) whenever
  `gap_rate_consistency < 0.05` + single-exp held and *none* of the F1-F5
  thresholds fired — so the publication-grade claim rested on the
  unprovable exhaustiveness of the F1-F5 threshold set (both #79 reviewers'
  residual): a hypothetical weakly-non-normal gap failure below all thresholds
  with a single-exp-at-gap trajectory would self-certify. The burden of proof
  is now reversed (issue #80 to-do 2): a new evidence key
  `sym_gap_corroborated` (1.0 iff a *measured* symmetrised gap shows no
  F3-grade reduction — certified GNS `gap_to_gns_ratio <= 1.2`, or KMS
  `gap_to_kms_ratio <= 1.2`) gates the 0.95 score; uncorroborated A1 caps at
  **0.70 → CANDIDATE/CONFIRMATION** (honest grade: the single-exp-at-gap
  observable is measured, operator-intrinsic gap control is not).
  `gap_to_kms_ratio` thereby graduates from advisory (#89) to
  class-influencing; using it as an F3 *veto* stays deferred.
  **Anchor-preserving:** the gap-controlled thermal reference has
  `Delta_GNS = Delta_KMS = Delta` exactly (corroborated → 0.95 unchanged);
  V1-V5 golden labels are A5/A11 and never take the A1 confidence path; the
  sacred anchor suite stays green. Synthetic adversary + KMS-certificate +
  double-floored fail-closed tests added. `claim_status: pending` until
  cross-family review confirms the semantics.
- **A2/F3 no longer fires off the `gns_gap` conservative-floor sentinel**
  (issue #88; classification-semantics change in a dedicated PR per AGENTS.md
  §3). `diagnostics.spectral.gns_gap` deliberately floors `Delta_GNS` to ~0
  when the GNS symmetrisation certifies no contraction (the documented 2026-07
  audit-A1 behaviour for non-detailed-balance steady states carrying
  coherences; that floor is unchanged). But `_gather_evidence` turned the
  sentinel into `gap_to_gns_ratio ~ 1e10..inf`, and the F3 branch plus
  `_confidence` promoted the exploded ratio straight to **A2/F3 CONFIRMED /
  PUBLICATION_GRADE** — a publication-grade Mori-Shirai-2023 mechanism claim
  keyed on the *absence* of a certificate, on inputs as tame as a textbook
  Rabi-driven amplitude-damped qubit with `Delta_KMS == Delta` (provably no
  real symmetrised-gap reduction). Fix (issue #88 option 1: positive-evidence
  burden): the evidence dict now carries `gns_certified` (1.0 iff
  `gns_gap >= GNS_CERTIFIED_RTOL * gap`, new named constant `1e-8` in
  `_consts`), and both the F3 branch and the A2 high-confidence rule require
  it — the uncertified sentinel falls through to the state-dependent shape
  branches (honest floor: absence of evidence). `gap_to_kms_ratio` is now
  surfaced as *advisory* audit context (issue #88 option 2 — wiring it as an
  F3 veto is deferred to its own FP study); the advisory metamorphic contract
  covers it. **Verdict flips (uncovered input class only):** the #88 repro
  family (Rabi qubit, drives 0.3/0.7/1.5) flips A2/F3 CONFIRMED/
  PUBLICATION_GRADE (0.85) → A8 or A10-via-M3a CANDIDATE/CONFIRMATION (≤0.70).
  **Anchor-preserving:** V1/V3/V4 have diagonal steady states (finite,
  certified `gns_gap`), V5 is caught by the Mpemba branch first; the sacred
  anchor suite and all V1-V5 golden assertions stay green. A *certified*
  reduction still fires A2/F3 at 0.85 (positive-control test). New e2e guard
  `tests/test_classifier_f3_sentinel.py`; `claim_status: pending` until
  cross-family review confirms the semantics.
- **Hermiticity / normalisation validation gates are now absolute, not
  ~10^4x looser than advertised.** `numerics.linalg.is_hermitian` (and
  therefore `is_density_matrix`), the Hamiltonian Hermiticity check in
  `core.lindblad.build_liouvillian` ("H must be Hermitian within 1e-9 atol"),
  and the unit-norm check in `core.jumps.engineered_target_jumps` all called
  `np.allclose`/`np.isclose` with only `atol=` set. NumPy's default
  `rtol=1e-5` silently widened each gate to `atol + 1e-5*|entry|` (~1e-5 for
  O(1) density matrices / Hamiltonians), so a matrix non-Hermitian at 1e-6 —
  a thousand times the documented 1e-9 tolerance — passed as valid. All three
  now pass `rtol=0.0` so the `atol` means exactly what the docstring/error
  says. Behaviour-preserving for every physical operator (Hermitian to machine
  precision); only genuinely malformed input near the old blind spot is now
  rejected. New regression `tests/test_numerics.py::
  test_is_hermitian_atol_is_absolute_not_relative`.
- **GLS AR(1) log-likelihood is now the exact Prais-Winsten likelihood.**
  `fitting.gls.fit_gls_ar1` whitens with the *exact* AR(1) transform (keeping
  observation 0 scaled by `sqrt(1-rho^2)`, all `n` points), but reported
  `gaussian_log_likelihood(whitened)` — the iid-Gaussian likelihood of the
  whitened residuals, which omits the transform's log-Jacobian
  `+0.5*log(1-rho^2)`. The reported value was therefore a hybrid of the exact
  and conditional likelihoods. Because each model M0..M3b fits its own `rho`
  and its per-model `log_likelihood` feeds `aicc()`/`choose_model` (which drives
  mechanism classification), the missing rho-dependent term biased cross-model
  AICc toward under-fitting high-`rho` fits. The Jacobian is now added.
  **Anchor-preserving:** the sacred `tests/test_anchors.py` suite and the V1-V5
  golden classification assertions stay green (the correction does not flip the
  selected model on any canonical fixture); it only affects near-tied AICc
  comparisons on other data. No manifest-contract or citable-claim change (the
  run manifest does not record per-model likelihoods; `input_hash` is derived
  from inputs, not outputs). New regression `tests/test_fitting.py::
  test_gls_ar1_log_likelihood_is_exact_prais_winsten`.
- **`run_id` / `input_hash` now cover every output-affecting input.** Both
  provenance keys were derived only from `(L_super, rho_initial)` (plus `seed`
  and `framework_version` for `run_id`), so two `diagnose()` calls that differed
  only in an analysis knob — `bootstrap_B`, `t_grid`, `include_mpemba`,
  `solver_path`, or an explicitly-supplied `rho_steady_state` — produced
  byte-different reports carrying an *identical* `run_id`. That is a collision:
  the `MANIFEST_SCHEMA` documents `run_id` as "deterministically derived from
  input parameters", but a larger `bootstrap_B` (wider BCa CI) reused the same
  key, breaking archival keyed on `run_id`. `compute_input_hash` now folds all
  output-affecting arguments; the `MANIFEST_SCHEMA` `run_id`/`input_hash`
  descriptions are made accurate. Determinism for identical inputs is unchanged
  (repeated runs still collide, as required). New regression
  `tests/test_manifest.py::test_run_id_distinguishes_analysis_config`.
- **`seed_everything` fails closed on out-of-range seeds** before mutating any
  global state. Legacy `np.random.seed` only accepts `0 <= seed < 2**32`; a seed
  of `2**32` passed the previous non-negative-int guard, then raised mid-function
  *after* `PYTHONHASHSEED` and `random.seed` had already been changed (partial,
  inconsistent state). The bound is now checked up front. New regression in
  `tests/test_input_guards.py`.
- **D14/D15 time grid stays strictly ascending under extreme non-normality.**
  `_physics_time_grid` built its log-spaced early segment as
  `geomspace(t_decay * 1e-6, t_early, …)`; when the numerical abscissa exceeds
  the gap by more than six decades the start overtakes `t_early` and the segment
  ran *backwards*, clustering the fine sampling after the transient peak instead
  of before it. The start is now clamped below `t_early` in that regime (a no-op
  for all normal spectra). New regression in `tests/test_transient.py`.
- **D13 `pseudospectral_radius` fails closed on non-finite operators.** The
  grid search fed `L` straight into `eigvals`/`svdvals` with no finite/square
  guard, unlike the rest of `numerics` (`linalg.py`, `cptp.py`); a NaN/inf
  operator surfaced as an opaque LAPACK error deep in the svd loop instead of a
  located, argument-named `ValueError`. Added `require_finite_square_2d` at the
  entry point. New regression in `tests/test_resolvent.py`.
- **Metadata / provenance consistency.** `codemeta.json` no longer overclaims
  "D21-D24 implemented" (it now matches `CITATION.cff`: D1-D20 + D2b/D7b/D11b +
  the opt-in D24, with D21-D23 as reserved schema slots); `MANIFEST_SCHEMA.json`
  `$id` points at the canonical `marcohost33-maker/Liouscope` repo instead of a
  stale org; and `build_stability_report` casts `cp_choi_min_eig` through
  `float()` like every other numeric it stores, so a `np.float32`/`np.longdouble`
  input cannot break JSON serialization.
- **Removed a dead classifier branch.** The A1 `gap_rate_consistency < 0.05 and
  aicc_model == "M0"` pre-check returned the identical `("A1", "none")` that the
  following `< 0.20` line already returns, and the A1 confidence keys on
  `gap_rate_consistency` alone — so it changed neither label nor score. Deleting
  it removes an implied distinction that does not exist (no behaviour change).
- **D16 `lep_proximity` now fails closed on non-finite eigenvalues** (issue #82,
  part 2). NaN / +-inf eigenvalues were silently swallowed by the pairwise
  comparisons and yielded a finite `(proximity, count)` result -- e.g. a NaN
  input returned `(1.0, 1)`, a spurious LEP classification instead of an error.
  `lep_proximity` (and therefore `compute_lep_layer`) now raises `ValueError`,
  listing the offending indices, before the scan. This closes a Silent-Failure-
  Gate violation; the exact/full/sub-atol degeneracy behaviour is unchanged.
  Pinned by new negative-path tests in `tests/test_lep.py`.
- **A8/F5 scale-invariance test no longer overclaims** (issue #82, part 1). The
  test `test_a8_f5_rule_is_scale_invariant_under_rescale` hand-scaled *both* the
  gap and the pseudospectral radius by the same factor, making `radius/gap`
  trivially constant, yet its name claimed full scale-invariance. It is renamed
  to `test_a8_f5_decision_rule_invariant_under_exactly_scaled_evidence` (it pins
  the *decision rule* on idealised evidence only) and a new end-to-end
  metamorphic test recomputes the D13 pseudospectral radius from a genuinely
  rescaled operator `c*M`. Because D13 uses a **fixed** `eps = 1e-3`, the reach
  `radius/gap` is scale-invariant **to leading order only** (measured drift
  ~1.34x over six decades, converging to the true spectral-radius/gap at large
  scale); the classifier docstring already said "to leading order" -- only the
  test/PR wording overclaimed. Relative-eps rescaling for exact invariance is a
  physics-design follow-up, out of scope here.
- **D19/A11 Mpemba detector no longer false-positives on trivially symmetric
  initial states** (issue #68). Three coupled defects were corrected:
  - `diagnostics/mpemba.py::overlap_c1` normalised the slowest-mode overlap by
    `||l_1||`, so only its *zero test* was meaningful. It now returns the true
    **biorthogonal** expansion coefficient `|<l_1, rho_0>| / |<l_1, r_1>|`
    (denominator floored at `EPS_DIV`), the physical weight of the slow mode.
  - A **non-triviality guard** (`is_trivial_overlap`, wired through `diagnose()`
    via the new `rho_steady_state` argument of `compute_mpemba_layer`) now
    distinguishes a *symmetry-protected* zero overlap from an anomalous skip. In
    the sector decomposition set by the **eigenprojectors of `rho_ss`** (robust
    to a degenerate / maximally mixed steady state, unlike an eigenvector basis),
    a `rho_0` whose active blocks are disjoint from the slowest mode's can never
    populate it — trivially fast relaxation, not Mpemba. Amplitude damping with
    the default `rho_0 = I/2` (and the excited state `|1><1|`) previously
    returned `A11 F4 CONFIRMED PUBLICATION_GRADE`; both now fall through the A11
    branch. `MpembaResult` gains a `trivial_overlap` field.
  - A single initial state skipping the slowest mode is now **CANDIDATE-grade,
    not PUBLICATION_GRADE**: `A11` confidence is capped at 0.70 because
    confirmation needs a reference family (e.g. thermal states across
    temperatures) the single-state pipeline does not provide. The README
    dephasing example (`rho_ss = I/2`, which collapses to a single eigenprojector
    so the triviality guard cannot fire) stays `A11` but as
    `CANDIDATE`/`CONFIRMATION`, no longer self-certifying.
  - New/updated coverage in `tests/test_mpemba.py` (biorthogonal coefficient,
    guard truth table, a fine-tuned qutrit true-positive oracle, canonical
    false-positive regressions) and `tests/test_classification.py`.
- **CI: pinned `ruff==0.15.20` and reformatted the `_diagnostics` import
  block.** Ruff's isort `I001` heuristic for `lines-after-imports` before a
  module-level constant changed between 0.15.14 and 0.15.20, flagging a
  byte-identical, previously-green import block and turning the whole test
  matrix red on a tool release rather than a code defect. Ruff is now pinned
  exactly in both `pyproject` (`dev` extra) and the reusable
  `ci-python-local.yml` install step; a bump is now a deliberate,
  reformat-in-one-PR event.
- **`diagnose()` fails closed on the solver path.** An unknown `solver_path`
  raises `ValueError`; the reserved `sparse_arpack` path raises
  `NotImplementedError` instead of silently falling back to the dense solver.
  Now covered by `tests/test_solver_path_contract.py` (2 tests, executed).
- **D2/D2b symmetrised gaps (`numerics.adjoint`, `diagnostics.spectral`) are
  now genuine Gram-adjoint constructions** (2026-07 audit A1). Three coupled
  defects were fixed:
  - `alicki_adjoint` built the pi-weighted adjoint as
    `(rho^-1 (x) I) L (rho (x) I)` while the GNS similarity transform used the
    anchor-B Gram `G = rho.T (x) I`. The two coincide only for real-diagonal
    steady states; off that manifold the "symmetrised" generator was not
    G-Hermitian, its silent Hermitisation masked the defect, and `gns_gap()`
    returned unphysical **negative** values (repro: generic d=3 GKSL with
    steady-state coherences gave `Delta_s = -4.4` at `Delta = 0.63`). The Kron
    factors are now transposed — i.e. exactly `G^{-1} L G`. No-op for the
    real-diagonal anchor fixtures (all 21 anchors unchanged).
  - `kms_gap` mixed pictures: it symmetrised with the *GNS* adjoint but
    conjugated with the *KMS* Gram. It now uses the KMS-Gram adjoint via the
    new `numerics.adjoint.gram_adjoint(L, G)` helper.
  - Gap extraction (`_real_gap_from_symmetric`) now deflates exactly ONE
    steady-state zero mode instead of filtering *all* near-zero eigenvalues.
    A degenerate Hermitian-part kernel means there is **no certified
    exponential GNS contraction** (`Delta_s = 0`); the old filtering
    over-certified the bound (`Delta_s > Delta`, contradicting the
    Kadison-Schwarz contraction property). Consequence: driven pure dephasing
    with `rho_ss = I/2` now honestly reports `gns_gap = 0` (the sigma_z mode
    has zero instantaneous GNS decay rate); detailed-balance systems keep
    `Delta_s = Delta`. New contraction-bound regression tests
    (`0 <= Delta_s <= Delta`, `0 <= Delta_KMS <= Delta`) pin the fix on
    non-diagonal steady states (40/40 random systems verified).
- **`sparse.chi1.chi1_lower_bound` returned `K^(1/4)` instead of the
  documented `K^(1/2)`** (2026-07 audit A4): the ratio
  `||r||*||l|| / |<l,r>|` is already the square root of the Petermann factor;
  the code took a second square root, quadratically weakening the
  ARPACK-reliability certificate. A regression test now pins the certificate
  against the dense `petermann_factors` oracle (the old test only asserted
  `chi > 0`).
- **Silent zero-width confidence interval on bootstrap failure**
  (`diagnostics.relaxation.compute_relaxation_layer`, 2026-07 audit A7): a
  swallowed `parametric_bootstrap`/`bca_ci` exception used to keep the
  degenerate initialisation `(beta_D, beta_D)`, which the uncertainty layer
  read as `fit_uncertainty = 0.0` — *perfect certainty* as the failure mode.
  The CI is now `(nan, nan)` plus a `RuntimeWarning`;
  `compute_uncertainty_layer` already maps that to `fit_uncertainty = nan`.
- Robustness guards (2026-07 audit A10/A11): `core.lindblad.steady_state`
  casts integer/bool input instead of crashing in `np.finfo`;
  `examples.v4_thermal_two_level` rejects `beta*omega <= 0` (divide-by-zero);
  `io.seed.seed_everything` rejects `bool` seeds (silent 0/1 seeding);
  `core.jumps.engineered_target_jumps` rejects a zero target vector and its
  docstring now matches the two-operator return.
- Docstring/comment drift fixed against implementations: D4 spread comment in
  `_types.py`, pseudospectrum grid location, D18 sensitivity ensemble, D7b
  fallback value, `diagnostics/__init__` layer count.
- `liouscope.numerics.cptp`: fail-closed input validation now rejects
  non-finite generator/channel entries (`L_super`, `channel_super`) and invalid
  (negative / non-finite) tolerances *before* the matrix exponential, Choi
  construction, or eigensolvers run. This replaces opaque LAPACK failures with a
  clear `ValueError` and prevents a bad caller tolerance from silently inverting
  the CP/TP verdict.

### Added
- **Property-based test suite** (`tests/test_property_based.py`, Hypothesis):
  ground-truth-free invariants on randomly drawn GKSL systems — gap scaling
  `gap(c*L) = c*gap(L)`, spectrum invariance under unitary similarity,
  trace-distance axioms + CPTP contractivity, the GKSL semigroup law
  `Phi_{t1+t2} = Phi_{t2} Phi_{t1}`, and no-false-alarm coverage for the Choi
  CPTP gate. `derandomize=True` keeps CI deterministic (the `hypothesis` dev
  dependency was previously declared but unused).
- **CodeQL SAST workflow** (`.github/workflows/codeql.yml`): weekly + PR/push
  `security-and-quality` Python analysis, SHA-pinned, minimal permissions
  (OpenSSF Scorecard SAST check; ruff is a linter, not SAST).
- **pre-commit configuration** (`.pre-commit-config.yaml`): ruff-check,
  zizmor (regular persona), CITATION.cff validation (`cffconvert`) and
  standard hygiene hooks. No formatter (history churn) — CI remains the
  authoritative gate.
- `numerics.adjoint.gram_adjoint(L_super, G)`: adjoint of the
  Heisenberg-picture generator w.r.t. an arbitrary Gram matrix (GNS and KMS
  are the two instantiations).
- `jsonschema>=4.18` added to the `dev` extra so CI actually exercises the full
  `Draft202012Validator` structural-conformance path for run manifests. It was
  previously absent from the dev/CI environment, so `_compiled_validator()`
  returned `None` and the manifest schema-contract test was silently skipped on
  every CI run (the built-in required-field fallback still ran). No runtime
  change — `jsonschema` remains an optional runtime extra with graceful fallback.
- `tests/test_cptp_choi.py`: regression coverage for the new non-finite / invalid
  tolerance seams, plus an independent partial-trace oracle that pins the
  `choi_matrix` tensor-leg convention (the identity channel's Choi matrix is the
  unnormalised maximally entangled operator, *not* `eye(d**2)`) and its
  CP-boundary PSD-ness across `d in {2, 4, 8, 16}`.

### CI
- `ci.yml`/`ci-qutip.yml`: `concurrency` groups auto-cancel superseded runs on
  non-main refs (sp-repo-review GH102).
- `pypi.yml`: fail-closed release QA gate (`twine check --strict` +
  `check-wheel-contents`) between build and Trusted-Publishing upload.
- `scorecard.yml`: `publish_results: true` now that the repo is public
  (badge-capable, externally auditable score); stale private-repo comment
  refreshed.
- `pyproject.toml` strictness batch (sp-repo-review): pytest gains
  `--strict-config`, `xfail_strict`, `log_level` and
  `filterwarnings = ["error", ...]` (unexpected warnings — including
  deprecations from dependency drift — now fail CI; the documented
  `ResolventConvergenceWarning` lower-bound path is allowlisted); mypy gains
  `warn_unreachable` + `enable_error_code = [ignore-without-code,
  redundant-expr, truthy-bool]`; `wheel` removed from `build-system.requires`
  (setuptools adds it itself when needed); redundant ruff `target-version`
  dropped (inferred from `requires-python`).
- `pypi.yml`: the Trusted-Publishing step now sets `print-hash: true` so each
  uploaded sdist/wheel's SHA-256 is logged for the release-evidence lock. No
  second attestation step is added — the PyPA action already uploads a PEP 740
  attestation by default under Trusted Publishing, and PyPI rejects duplicate
  predicates / more than two attestations per file. `docs/RELEASE_AUDIT_v0.5.0.md`
  §5 documents the evidence flow; the stale "private repo" comment was refreshed
  to "public".

### Documentation
- README: the diagnostic layer table now uses the **code-backed D-numbering**
  (module docstrings / StabilityReport keys as source of truth) — the previous
  table circulated a second, contradictory numbering scheme. The "24
  diagnostics" claim is qualified honestly: D1-D20 (+D2b/D7b/D11b) and D24 are
  code-backed; D21-D23 are schema-defined but not yet implemented.
- README/AGENTS.md reproducibility claims corrected to what the code does: the
  manifest does not (yet) record lattice geometry / dissipator family / full
  result graph; `seed_everything` does not control SciPy/BLAS threading.
- README quickstart no longer suggests the dephased-qubit example classifies
  as "A1" (see the tracked Mpemba false-positive issue).
- Synchronized `docs/CANON_STATUS.md` and `AGENTS.md` with the v0.5.0 runtime
  canon: public-repo status, Python 3.14 CI coverage, the dedicated QuTiP
  cross-check checks, and the `StabilityReport v2.1` additive projection.
- Added an Architecture Decision Record directory (`docs/adr/`) with **ADR 0001
  — Scientific-Python support policy (SPEC 0)**. ADR 0001 records the decision to
  follow SPEC 0 and the *post-v0.5* target (`requires-python >=3.12`, CI
  3.12/3.13/3.14, drop 3.10/3.11 in a dedicated support-policy release). It is a
  decision record only — `pyproject.toml`, the CI matrix, and classifiers are
  unchanged in this PR.
- Consolidated the duplicate support-policy ADR: the governance detail from
  `docs/ADR_SUPPORT_POLICY.md` (release classification, evidence gate, the
  required-steps checklist) is merged into `docs/adr/0001-python-support-policy.md`,
  and the old path is reduced to a pointer stub so existing links still resolve.
  Single numbered ADR going forward.

## [0.5.0] - 2026-06-25

Release cut: the Canon v0.5 diagnostics & contracts wave plus the cross-family
CPTP-Choi hardening (PR #55, B1/B2) and the repo-wide mypy gate fix that
shipped on `main` after `v0.4.1`. MINOR bump per SemVer: backward-compatible,
additive API surface (8 validated formelbuch entries LIOU-A-011/A-012/A-013,
F-018/F-019/F-020, RPT-001, NG-003; new `StabilityReport v2.1` projection and
`cptp` Choi gate). No `diagnose()` / `DiagnosticReport` break, no manifest
schema bump (the new StabilityReport is a separate, additive projection).

### Fixed
- **CPTP Choi gate (`liouscope.numerics.cptp`) hardened against non-GKSL /
  corrupted input** (cross-family math review of PR #55, B1/B2). The gate now
  fail-closes on two seams a naive Choi test waved through:
  - **B1 — trace preservation is checked at the propagator, not the generator.**
    The TP residual was `||<<I| M_L||` (the *generator*), which is dt-/scale-blind:
    a sub-tolerance generator violation amplified by a large `dt` is a gross
    propagator trace violation that an absolute-tolerance generator check passes.
    Repro: generator residual `7.07e-10` (< the old `1e-9`) but propagator trace
    scaled ~148x -> real TP residual `~208`; the old gate reported `is_tp=True`.
    Now TP is `||<<I| Phi - <<I||` on `Phi = exp(dt*L)` -> `is_tp=False`.
  - **B2 — Choi Hermiticity is checked before the PSD test.** A non-Hermiticity-
    preserving map has a non-Hermitian Choi matrix; Hermitising it (`(J+J^dag)/2`)
    before taking the minimum eigenvalue *masked* the defect. Repro: a depolarizing
    channel plus a small non-HP term has Hermitised `min_eig > 0` (old PSD check
    "CP") yet `||J - J^dag|| > 0`; the old gate reported `is_cp=True`. Now a
    non-Hermitian Choi forces `is_cp=False`.
  - Absolute `1e-9` tolerances replaced by **relative** ones (scaled by `||J||` /
    `sqrt(d)`) so the verdict is scale-invariant. `ChoiGateResult` gains
    `choi_herm_residual` and `is_hp`. The gate's CP claim therefore now also
    fail-closes on non-GKSL / corrupted input, not only on physical channels.
  Regression tests added for both repros in `tests/test_cptp_choi.py`.
- `liouscope.fitting.holdout.train_holdout_split` now rejects a non-strictly-
  increasing (or non-finite) time grid, preventing future-sample leakage into
  training from an unordered series (cross-family review c3).
- `liouscope.fitting.whiteness` docstring: precise Ljung-Box (1978) citation
  (Biometrika 65(2), 297-303) and an explicit statement of the `dof = m - n_params`
  choice (default `n_params=0`, the conservative fail-closed dof; cross-family
  review c2). No behaviour change.
- Repo-wide **mypy gate** failure on the Python 3.12-3.14 CI matrix. NumPy >=2.5
  ships type stubs that use the PEP 695 `type` statement, which mypy rejects
  while parsing `numpy/__init__.pyi` unless its target is >=3.12. Raised
  `[tool.mypy] python_version` from `3.10` to `3.12`. Runtime 3.10/3.11 support is
  still guarded by the test matrix and `ruff target-version = py310`; the change
  only affects type-checking semantics, not packaged code. (Preferred over
  capping `numpy<2.5` so v0.5 development stays on the current NumPy.)

### Added
- **Canon v0.5 diagnostics & contracts** (additive, backward-compatible;
  validated formelbuch entries LIOU-A-011/A-012/A-013, F-018/F-019/F-020,
  RPT-001, NG-003). Each new diagnostic is pinned to an *independent* oracle
  (closed form, QuTiP, or analytic soll-value), never to its own machinery:
  - **CPTP Choi-PSD gate** (`liouscope.numerics.cptp`, LIOU-A-011): verifies
    complete positivity of `exp(dt*L)` via the Choi-matrix minimum eigenvalue
    (`>= -tol`) plus the trace-preservation residual `|| <<I| M_L ||`. Oracles:
    the transpose map (positive but not CP) has Choi `min_eig = -1`; a dephasing
    channel sits on the CP boundary at `min_eig = 0` (entry beleg); and an Euler
    step `I + dt*L` is shown non-CP where `exp(dt*L)` stays CP (entry NR-002:
    Euler positivity is not a CP proof). Dense-only CP proof by design.
  - **Trace distance D_tr** (`liouscope.diagnostics.relaxation.trace_distance`,
    LIOU-F-018): `(1/2)||rho-sigma||_1`, the observable relaxation metric beside
    D5/D6/D7, plus an additive `RelaxationResult.trace_distance_curve`. Oracles:
    orthogonal pure states -> 1, diagonal states -> total variation, Fuchs-van de
    Graaf bounds vs the Uhlmann fidelity, CPTP contractivity, and `qutip.tracedist`.
  - **Temporal holdout split** (`liouscope.fitting.holdout`, LIOU-A-012): an
    out-of-sample anti-overfit gate for the M0-M3b hierarchy (time-ordered tail,
    no shuffling).
  - **Residual-whiteness gate** (`liouscope.fitting.whiteness`, LIOU-A-013):
    Ljung-Box Q with the chi-squared reference from `scipy.stats` (white noise
    passes, AR(1) is rejected).
  - **Metamorphic spectral oracles** (`tests/test_metamorphic_spectral.py`,
    LIOU-F-020): `gap(c*L)=c*gap(L)` and `spec(U L U^dag)=spec(L)` — ground-truth-
    free invariants.
  - **Gap-invariant reproduction** (`tests/test_gap_invariants_canon.py`,
    LIOU-F-019): reproduces the pack mini-oracle parametrisation (amplitude
    damping `gap=gamma/2`; thermal `g_down=0.9, g_up=0.2, omega=1.3 -> gap=0.55`).
    NOTE: the *general* `gamma/2` and `(g_up+g_down)/2` oracles already exist in
    `tests/test_qutip_spectral_oracle.py` (PR#51); this adds the exact pack
    parametrisation. Dephasing `2*gamma` is intentionally NOT re-added (canon).
  - **StabilityReport v2.1 contract** (`liouscope.io.stability_report` +
    packaged `STABILITY_REPORT_SCHEMA.json`, LIOU-RPT-001): a claim-safe,
    machine-auditable projection of a `DiagnosticReport` adding `claim_level`
    (SAFE/REVIEW/BLOCK), `direction`, `cp_evidence_level`, independently
    recomputed invariant residuals, an `evidence_bundle` and `provenance`. New
    diagnostics carry `claim_status="pending"`. Purely additive — it does NOT
    modify the existing run manifest, `MANIFEST_SCHEMA.json` or `DiagnosticReport`
    (no schema-version bump; older artefacts stay valid).
  - **Petermann interpretation caveat** (D9 docstring, LIOU-NG-003): a large
    Petermann factor is necessary-but-not-sufficient for transient amplification;
    `sup_t ||e^{tL}||` is bounded by the Kreiss constant (D10) / numerical
    abscissa (D15), not by the Petermann factor alone.

  Every new public boundary ships negative/edge-input gates (negative `dt`, NaN,
  non-square dim, bad `holdout_frac`, `m>=N`, non-positive dof, out-of-enum
  verdict fields, tampered schema fields). Verified locally on CPython 3.14 via
  the CI command chain: `ruff check src tests benchmarks` (exit 0), `mypy
  src/liouscope` clean at `--python-version 3.12` (the pyproject-default invocation
  aborts on an unrelated numpy-stub/toolchain skew in the local sandbox), full
  suite `pytest --cov-fail-under=80` (375 passed, coverage 93.9%), anchors
  `pytest tests/test_anchors.py` (21 passed), `pytest -m qutip` (8 passed).
- Independent-oracle cross-checks for the **non-normality layer D8-D11**
  (`tests/test_nonnormality_oracle.py`). The previous tests
  (`tests/test_nonnormality.py`) only asserted *signs* and self-consistency
  (`eta > 0`, `K > 0`, `length >= 1`), so a wrong normalisation or eigenvalue
  filter would pass. The new module pins each diagnostic to a closed-form or an
  independent numerical oracle, never to the library's own machinery: **D8
  Henrici** against the unitarily-invariant `sqrt(||A||_F^2 - sum|lambda|^2)`
  (Henrici 1962; closed form `|b|` for `[[0,b],[0,-1]]`); **D9 Petermann**
  against the 2x2 adjugate condition-number `tr(B0^H B0)/|li-lj|^2` (e.g. Phys.
  Rev. Research 5, 033042 (2023)) plus the normality floor (Petermann = 1 for a
  pure-dephasing Liouvillian); **D10 Kreiss** against the continuous-time
  reference facts (K = 1 for a normal Hurwitz matrix; K >= 1 always; closed form
  `sqrt(1+b^2)` for `[[0,b],[0,-1]]`) and an independent 2D Nelder-Mead
  resolvent-norm maximisation (Kreiss matrix theorem; Mitchell, SIAM J. Matrix
  Anal. Appl. 41(4), 2020); **D11 Bohr AP** against hand-constructed spectra with
  a known longest arithmetic progression and the `log_2(d)` Pauli bound (Basso,
  arXiv:2510.07267, 2025). Each oracle includes a non-vacuous negative control
  (wrong-zero Henrici, missing-denominator Petermann via eigenvalue gap != 1,
  grid-cannot-exceed-oracle Kreiss, no-three-term-AP Bohr). Test-only; no
  production code, anchor, or `DiagnosticReport` output changes. Verified locally
  via the CI command chain on CPython 3.14: `ruff check src tests` (exit 0),
  `mypy src/liouscope` (exit 0), `pytest -q` full suite (307 passed, 1 skipped —
  pre-existing local `jsonschema`-extra skip), `pytest -m qutip` (6 passed), new
  module `tests/test_nonnormality_oracle.py` (26 passed).
- Independent-oracle cross-checks for the **spectral diagnostic layer**
  (`tests/test_qutip_spectral_oracle.py`). The previous QuTiP cross-checks only
  validated the Liouvillian *builder* (matrix construction); the diagnostic
  *outputs* (D1 gap, D3 oscillating gap, steady state, GNS/KMS symmetrised gap)
  were only asserted for self-consistency and loose magnitudes
  (`abs(gap - 0.2) < 0.05 or abs(gap - 0.4) < 0.05`). The new module pins them on
  three canonical GKSL systems (amplitude damping, coherently driven dephasing,
  detailed-balance thermal qubit) against two independent oracles: closed-form
  analytic spectra (always runs) and `qutip.liouvillian(...).eigenenergies()` /
  `qutip.steadystate(...)` (`@qutip_required`). Includes the Mori-Shirai
  prediction that the symmetrised gap coincides with the standard gap at
  equilibrium (PRL 130, 230404 / arXiv:2212.06317). Test-only; no production
  code, anchor, or `DiagnosticReport` output changes. Verified locally via the
  CI command chain on CPython 3.14.4: `ruff check src tests` (exit 0),
  `mypy src/liouscope` (exit 0), anchors (21 passed), full suite with coverage
  (281 passed, 1 skipped — pre-existing local `jsonschema`-extra skip,
  coverage 93.54% ≥ 80% gate), `pytest -m qutip` (6 passed).
- CI test matrix extended to **Python 3.14** (`.github/workflows/ci.yml`) and
  `3.14` added to the `pyproject.toml` Trove classifiers. Verified locally via
  the exact CI command chain on CPython 3.14.4: `pip install -e .[dev,qutip]`
  (qutip 5.3.0 ships cp314 wheels), `ruff check src tests benchmarks` (exit 0),
  `mypy src/liouscope` (exit 0), anchor regressions (21 passed), full suite
  (274 passed, 1 skipped, coverage 93.54% ≥ 80% gate). Closes the freshness gap
  where the library ran clean on 3.14 but CI never exercised it.

### Documentation
- Added `docs/RELEASE_AUDIT_v0.4.1.md`, the post-`v0.4.1`-tag public/citable-release
  readiness audit (archive/provenance gates + post-v0.4.1 CI hardening). It is
  documentation-only and is **not** part of the tagged `v0.4.1` source snapshot
  (the `v0.4.1` tag at commit `1965f2b` predates this file); it lives in
  `[Unreleased]` as accompanying post-release documentation. Updated
  `docs/CANON_STATUS.md` §5 to point public/citable-release work at this v0.4.1
  audit instead of the superseded `docs/RELEASE_AUDIT_v0.4.0.md` §5.

### Fixed
- `codemeta.json` was stale: it reported `version: "0.2.0"`, described only
  "twenty diagnostics D1-D20", and set `codeRepository` to the non-existent
  `github.com/coworker-research/liouscope`. Synchronized to the repo canon:
  `version` → `0.4.1` (matching `src/liouscope/_version.py` and `CITATION.cff`),
  diagnostic description → 24 diagnostics D1-D24 (D1-D20 original submission set,
  D21-D24 post-submission; schema `D1-D24-Übersicht-v3`, per `_consts.py` /
  `MANIFEST_SCHEMA.json`), and `codeRepository` →
  `github.com/marcohost33-maker/Liouscope`. Metadata-only; no runtime/API change.
- `pyproject.toml` `[project.urls]` (Homepage/Repository/Issues) pointed to
  `github.com/coworker-research/liouscope`, which does not exist (HTTP 404 — the
  `coworker-research` org has no such repo). The published wheel/sdist metadata
  therefore carried dead project links. Corrected to the canonical repository
  `github.com/marcohost33-maker/Liouscope`, matching `CITATION.cff`,
  `AGENTS.md` ("Visibility: PRIVATE (marcohost33-maker/Liouscope)"), and the
  `CHANGELOG.md` version-compare links. Metadata-only; no runtime/API change.

## [0.4.1] — 2026-06-16

Release cut: numerics correctness + production-hardening that shipped on `main`
after `v0.4.0`, PRs #43–#45 (resolvent conjugate-transpose fix, resolvent
hardening + large-matrix scaling, classifier taxonomy doc fix, and coverage
lifts across the fit, Liouvillian, sparse, classification, and numerics
layers). PATCH bump per SemVer: the change set is a numerics correctness fix
plus tests and documentation corrections. The one new public symbol
(`numerics.resolvent.ResolventConvergenceWarning`) is a diagnostic warning on a
numerics utility, not a new feature on the `diagnose()` / `DiagnosticReport`
API surface, and no anchor or report output changes — see the per-entry
"anchors unaffected" notes below.

### Fixed
- `numerics.resolvent.resolvent_norm` large-matrix branch (n > 128): the
  SuperLU power-iteration computed the wrong conjugate-transpose for the
  resolvent. `lu.solve(y.conj()).conj()` evaluates `conj(A)^{-1} y`, which
  equals the required `(A^H)^{-1} y` only for symmetric `A`; on the non-normal
  Liouvillians this kernel targets the returned `||(zI - L)^{-1}||_2` was wrong
  by ~50% (e.g. 0.550 vs the dense reference 1.181 on a random non-symmetric
  matrix). Fixed to solve the LU's conjugate-transpose system directly via
  `lu.solve(y, trans="H")`; the power-iteration estimate now matches a dense
  SVD reference to < 1e-6 relative across seeds. The function is a public
  `numerics` utility and is not on the `diagnose()` report path, so no anchor
  or `DiagnosticReport` output changes (the small-matrix dense branch, used for
  Hilbert dimensions up to 128, was already correct). (The power-iteration
  convergence handling is hardened further under "Changed" below.)

### Added
- Regression tests for the fit-model layer (`tests/test_models.py`): the
  closed-form M0–M3b evaluations and all initial-guess seeds, including the
  log-linear M0 regression with its too-few-positive-samples fallback and the
  FFT-based M3b dominant-frequency pick (supplied-omega and short-signal
  branches). Raises `fitting/models.py` coverage from 69% to 97% (the only
  remaining line is a defensive `else` unreachable for equal-length inputs).
- Branch coverage for the foundational Liouvillian builder and steady-state
  solver (`tests/test_lindblad.py`): the `jump_ops=None` default, the
  `order != "F"` guard, zero-rate-jump skipping, the rate-length guard
  (distinct from the jump-shape guard), the non-square-superoperator rejection,
  the no-exact-null-space smallest-singular-vector fallback, and the
  traceless-null-space "cannot normalise" RuntimeError. Raises
  `core/lindblad.py` coverage from 81% to 99%.
- Fallback-path tests for the Prony M3b seed (`tests/test_fitting.py`):
  short-signal, non-uniform-sampling, and too-few-samples-for-model-order
  fallbacks — pinning the robustness guards that let `prony_seed` degrade
  gracefully instead of raising. Raises `fitting/prony.py` coverage to 88%.
- Edge-branch tests for `sparse.build.build_sparse_liouvillian`
  (`tests/test_sparse.py`): the order/shape/rate-length validation errors, the
  `jump_ops=None` and `rates=None` defaults, and zero-rate-jump skipping.
  Raises `sparse/build.py` coverage from 71% to 100%.
- Regression tests pinning the A1–A12 mechanism classifier decision tree
  (`tests/test_classification.py`): synthetic-input coverage of every
  `_pick_a_class` branch, the `_pick_verdict_tier` thresholds (including the
  `EXCLUDED` and `UNDEFINED` paths unreachable through natural confidence
  values), and the `_confidence` scoring rules. Raises `classification.py`
  coverage from 71% to 100%.
- Tests for the previously-untested large-matrix branches of
  `numerics.resolvent` (`tests/test_numerics.py`): the SuperLU sparse solve
  (n > 256) and the power-iteration resolvent norm (n > 128, the regression
  guard for the fix above), plus a clustered-singular-value case proving the
  norm stays accurate to < 1e-3 when the top two singular values nearly
  coincide.

### Changed
- `diagnostics.classification` documentation corrected to match the
  authoritative `_consts` taxonomy. The module docstring previously described an
  unrelated "evidence families" scheme (F1=spectral, F4=resolvent, …) that
  contradicted `_consts.F_FAMILY_DESCRIPTIONS`, where F1–F5 denote the
  literature-anchored gap-failure *mechanisms* (F1 Mori-Shirai overlap PRL 125
  230604; F2 skin effect PRL 127 070402; F3 symmetrised gap PRL 130 230404;
  F4 quantum Mpemba PRL 127 060401; F5 phantom relaxation arXiv:2306.07876 —
  all references web-validated). The misleading inline comment on the A3 branch
  ("F4 resolvent-amplified non-normality") was fixed: A3 = overlap/eigenvector-
  amplified (Mori-Shirai 2020) correctly maps to family F1, which is what the
  code already returned — a comment/doc defect, not a behaviour change. Added a
  guard test (`test_family_citations_consistent_between_docstring_and_consts`)
  pinning the docstring and `_consts` to the same citations so they cannot drift
  apart again. Also removed a dead `f_family` parameter from the private
  `_pick_verdict_tier` helper (it never influenced the verdict/tier). No
  classifier output changes; anchors unaffected.
- D11b/D12 resolvent diagnostics now scale to large Liouvillians. The inline
  per-frequency dense inverse + SVD in `diagnostics.resolvent.resolvent_peak_curve`
  (201 dense `O(n^3)` solves, intractable for larger lattices and a duplicate of
  the numerics utility) is replaced by a delegation to
  `numerics.resolvent.resolvent_norm`. For `n <= 128` — which includes every
  anchor/example system — this is bit-identical (same dense inverse + SVD); for
  `n > 128` it uses the SuperLU shift-and-invert power iteration, so the
  resolvent peak (D11b) and ridge FWHM (D12) become computable where the dense
  path previously could not finish. The peak matches the dense reference to
  machine precision; low-norm tail points of the profile inherit the power
  iteration's documented ~1e-3 lower-bound behaviour in the clustered regime.
- `numerics.resolvent.resolvent_norm` hardened for production: the power
  iteration now emits a `ResolventConvergenceWarning` (new, exported from
  `numerics.resolvent`) when it exhausts its budget on tightly-clustered top
  singular values (the returned value is then a documented lower bound), the
  iteration budget was raised 80 → 200 (moderately clustered spectra now
  converge; tight clusters improve from ~2e-4 to ~1e-6 relative error), and the
  size cutoffs / iteration constants are now named module constants instead of
  magic numbers. New tests cover the warning path and a convergent clustered
  case.
- `numerics.resolvent.resolvent_norm` docstring now documents the method as the
  standard pseudospectra shift-and-invert approach (Trefethen, *Pseudospectra
  of Linear Operators*, SIAM Rev. 1997) and records why plain power iteration
  is sufficient for the dominant value (value-convergence is robust to top
  singular-value clustering, unlike eigenvector-convergence — verified
  empirically), so Lanczos/`svds` is intentionally not used.
- Packaging metadata modernised to PEP 639: `pyproject.toml` now declares the
  license as the SPDX expression `license = "Apache-2.0"` with
  `license-files = ["LICENSE"]`, and the deprecated `License ::` trove
  classifier is removed (the SPDX expression is the single source). The
  `setuptools` build requirement is raised to `>=77.0` (first release with PEP
  639 support). This clears the deprecation that setuptools enforces after
  2026-02-18 for the old `license = {text = ...}` table, and is the same
  Metadata-2.4 machinery behind the `twine check` `license-file` note recorded
  for this release. No runtime, API, or dependency change.

## [0.4.0] — 2026-06-07

Release cut: everything below shipped on `main` between `v0.3.0` (2026-05-28)
and this tag (18 commits, PRs #34–#41 — audit waves 2026-06-04/06-06 + D14
physics-scaling). MINOR bump per SemVer: backward-compatible API additions
(`gap=` forwarding, `TransientGridWarning`, `SOURCE_DATE_EPOCH`).

### Fixed
- D14 transient time-grid physics-scaling (audit 2026-06-06, P2-1):
  `diagnostics.transient.trans_amplitude_ratio` (`sup_t ||e^{tL}||_2`)
  previously used a fixed coarse grid `linspace(0.01, 5.0, 30)`. For systems
  whose relaxation timescale `1/Delta` falls outside `[0.01, 5]` — i.e. the
  small-gap, strongly non-normal regime the diagnostic is meant to detect — the
  supremum was silently *underestimated* (measured 27.8% too low on an
  amplitude-damping channel with gap 0.01: fixed grid 1.0209 vs the true
  sqrt(2) = 1.4142, recovered by a dense oracle). The grid is now physics-scaled
  to the spectral gap (D1) and the numerical abscissa: a two-scale window
  `[0, ~8/Delta]` with a log-spaced early segment (to resolve sharp growth
  peaks) plus a linear late segment. Across damping rates spanning three orders
  of magnitude the auto-scaled D14 now matches a dense reference to < 1e-3
  relative. An explicit `t_grid=` still overrides the scaling (backward
  compatible); when no gap and no grid are given, the legacy coarse grid is
  kept as a fallback. A `TransientGridWarning` is emitted when the propagator
  norm is still rising non-negligibly at the right grid edge (the returned sup
  is then a lower bound). `compute_transient_layer` forwards the gap so
  `diagnose()` benefits automatically. New tests in `tests/test_transient.py`
  pin the behaviour against a dense brute-force oracle; the QuTiP physics-kernel
  parity cross-checks remain green (the change does not touch the Lindblad
  builder, steady state, or spectrum).
- Version single-source (audit 2026-06-06, P0): `pyproject.toml` no longer
  carries a second hard-coded version literal. `[project]` now declares
  `dynamic = ["version"]` and `[tool.setuptools.dynamic]` reads the version from
  `src/liouscope/_version.py` (the documented single source). Previously
  `pyproject.toml` said `0.3.0` while `_version.py` (= runtime
  `liouscope.__version__` and every manifest's `framework_version`) said
  `0.2.0`, so a built wheel reported the wrong version and every run manifest
  recorded a wrong `framework_version` — a provenance bug for a tool that claims
  paper-grade reproducibility. `_version.py` is bumped to `0.3.0`; a new test
  (`test_version_single_source`) asserts
  `importlib.metadata.version("liouscope") == liouscope.__version__`.
- Reproducibility claim precision (audit 2026-06-06, P1): the README claim that
  two runs produce "byte-identical manifests" was empirically false — the
  embedded wall-clock `timestamp` varies, so the manifest SHA differed each run.
  README now states the true property (byte-identical *except for* the recorded
  `timestamp`; `run_id`/`input_hash` are run-invariant) and both properties are
  gated by tests.
- Diagnostic-count consistency (audit 2026-06-06, P1): README headline said
  "twenty diagnostics D1-D20" while its own table and the code constant
  `DIAGNOSTIC_SCHEMA_VERSION = "D1-D24-Übersicht-v3"` run to D24. README and
  AGENTS.md now consistently say "24 diagnostics D1-D24 (D1-D20 submission set;
  D21-D24 post-submission)".

### Added
- `SOURCE_DATE_EPOCH` support in the manifest writer (audit 2026-06-06, P1):
  when this reproducible-builds standard env var is set to a fixed Unix
  timestamp, the manifest's `timestamp` field uses it instead of the wall
  clock, making the manifest *fully* byte-identical across runs. An
  unparseable/negative value is rejected fail-closed (no silent fallback to the
  wall clock). Gated by `test_manifests_byte_identical_with_source_date_epoch`.
- Boundary-guard hardening wave (audit 2026-06-06): fail-closed input
  validation and structured IO errors at the public surface. No API breaks, no
  new mandatory dependencies, anchor regressions unchanged.
  - `numerics.linalg.require_finite_square_2d`: a reusable boundary validator
    that rejects non-finite (NaN/inf), non-square, or empty operators with a
    structured, argument-named `ValueError` (e.g. `"L_super contains
    non-finite entries (1 NaN, 0 inf)"`). Previously such inputs flowed into
    `scipy.linalg.expm`/`svd` and surfaced as opaque, location-blind LAPACK
    messages (`"array must not contain infs or NaNs"` / `"SVD did not
    converge"`) that named neither the offending argument nor the real defect.
  - `diagnose()` now validates `L_super` and any caller-supplied `rho_initial`
    / `rho_steady_state` (finiteness + shape match against `d`) at the entry
    boundary, before any numerics run. The previously uncaught path was
    supplying `rho_steady_state` (which bypasses the steady-state SVD), where an
    inf/NaN in `L_super` was only caught deep inside `expm`.
  - `io.export.load_report` fails closed with structured, path-bearing errors:
    a missing path raises `FileNotFoundError("report file not found: ...")`;
    malformed JSON or a non-object top level raises `ValueError` naming the
    file. Replaces the raw `json.loads(Path(path).read_text(...))` that gave
    callers no context (the "exists()-then-read-raw" fail-open class).
  - `io.export.dump_report` and `io.manifest.dump_manifest` now create missing
    parent directories (`parents=True, exist_ok=True`) so nested artefact paths
    do not fail with a bare `FileNotFoundError` on first write.
  - `tests/test_input_guards.py` (12 tests) and `tests/test_export.py` (8
    tests): negative/edge inputs (NaN, inf, empty, wrong shape, missing file,
    malformed/non-object JSON) fail before the happy path; valid input is not
    rejected (no false positives). Closes the prior coverage gap for
    `io.export`.
- Statistics-hardening wave (audit 2026-06-04, findings S1-S6):
  - `core.lindblad.DegenerateSteadyStateError` + `steady_state(allow_degenerate=)`
    (S1): a multi-dimensional Liouvillian null space (non-unique NESS /
    decoherence-free subspace) now fails closed instead of silently returning
    an arbitrary representative; opt in via `allow_degenerate=True` for one
    representative with a `RuntimeWarning`.
  - `fitting.neff.ar1_correlation_corrected` (S2): small-sample bias-corrected
    lag-1 autocorrelation `(rho*(n-1)+1)/(n-3)` (Marriott-Pope/Kendall;
    arXiv:2010.05870) + `RuntimeWarning` at `n <= 40`. Wired into `fit_gls_ar1`
    so AR(1)-whitened CIs are no longer over-confident at small `n`.
  - Two exact analytic anchors in `tests/test_anchors.py` (anti-circularity):
    pure-dephasing Liouvillian gap = `2*gamma`, amplitude-damping coherence
    decay rate = `gamma/2`, both asserted to `atol=1e-12`.
  - `.github/workflows/ci-qutip.yml`: dedicated job that installs the QuTiP
    extra and runs the QuTiP cross-checks **without skipping** (`pytest -m
    qutip`), plus a guard against a vacuous 0-collected run. Closes the gap
    where cross-family validation only ever skipped in CI. (Required-check
    registration is done separately by a maintainer.)
  - `_zhou.CLAIM_STATUS` / `_zhou.CLAIM_REFERENCE` (S6): the D24 Zhou predictor
    is marked `pending`/unverified because its cited reference
    (arXiv:2601.06256) could not be independently verified at audit time.
    README + module docstring annotated accordingly.
- `_consts.EPS_DIV`: canonical division-by-zero floor (1.0e-300) shared by the
  Petermann inner-product guard in `diagnostics.nonnormality.petermann_factors`
  and `_zhou`. Replaces the previously hard-coded `1.0e-300` magic numbers.
  Deliberately distinct from the physics-scale `EPS_GAP`/`EPS_SUPP`.
- `tests/test_zhou.py`: a closed-form anchor for the D24 Zhou predictor
  (single-qubit pure dephasing, gap = 1, K = 1 -> both bounds = log(1/eps))
  plus a defective-mode guard test (a near-defective mode must not poison the
  finite upper bound).
- `fitting.prony._default_seed` and guarded `prony_seed`: the Prony seed now
  catches `LinAlgError`/`ValueError` from `lstsq`/`np.roots` on near-singular
  Hankel data (e.g. all-NaN/inf signals), emits a `RuntimeWarning`, and falls
  back to a safe default seed with a strictly positive amplitude. New
  regression tests in `tests/test_fitting.py` (fails-before on the pre-guard
  code, which raised `LinAlgError` on non-finite input).

### Changed
- `fitting.bootstrap.bca_ci` (S3, S4): the BCa bias-correction `z0` now uses
  the Efron-1987 half-correction for ties (`mean(<) + 0.5*mean(==)`) instead of
  a strict `<` (which drove `z0 -> -inf` when bootstrap replicates equalled
  `theta_hat`); CI endpoints now use linear quantile interpolation
  (`np.quantile`) instead of granular nearest-rank.
- CI `mypy src/liouscope` is now an enforcing gate (`continue-on-error` removed);
  the previously type-blind 18 `mypy` findings were fixed (annotated numpy
  return locals, `is_dataclass` instance narrowing). No behaviour change.
- `_zhou`: zero-eigenvalue and division-by-zero thresholds now use the canonical
  `EPS_GAP`/`EPS_DIV` constants instead of inline `1.0e-10`/`1.0e-300`.
- `_zhou.CLAIM_STATUS` (S6 re-audit 2026-06-04): `pending`/unverified ->
  `reference-verified-bound-coarser`. The cited reference was independently
  verified against the arXiv PDF: Yi-Neng Zhou, "Universal Predictors for
  Mixing Time more than Liouvillian Gap", arXiv:2601.06256 (v3 2026-05-20,
  University of Geneva). The placeholder title and `UNVERIFIED` marker are
  replaced with the real title/author/version. The implemented upper bound is
  in the same family as Zhou's central result Eq.(16) and exact in the
  normal-mode limit (pure-dephasing anchor), but is a *related, generally
  coarser* surrogate: it uses the Petermann (Schatten-2) factor `sqrt(K)`
  rather than Zhou's per-mode trace-norm factor `C_j = ||rho_j||_1 *
  ||sigma_j||_op`, a single global `gap`/`K_max` instead of a per-mode maximum
  of `(1/lambda_j) log(N_mode C_j)`, and omits the `N_mode` factor. Differences
  documented exactly in the `_zhou` module docstring; `CLAIM_REFERENCE`,
  README, and the status-lock test updated accordingly. (No formula change.)
- `fitting.neff.ar1_correlation_corrected` docstring hardened (no formula
  change): added a validity note (first-order Kendall / Marriott-Pope
  correction; reliable up to `rho ~ 0.85`, residual bias beyond that set by the
  truncation order) and full references (Marriott & Pope 1954; Kendall 1954;
  arXiv:2010.05870; Dou et al. 2026, Br. J. Math. Stat. Psychol.). Documents
  that a higher-order Kendall variant tested marginally better at high
  `rho`/`n` but was deliberately not adopted to keep the audit formula
  bit-stable.

## [0.3.0] - 2026-05-28

### Added
- `liouscope._zhou`: Zhou universal mixing-time predictor (D24) as an opt-in
  diagnostic. Frozen `ZhouPredictorResult` dataclass.

### Changed
- `MANIFEST_SCHEMA.json` moved from the repo root into
  `src/liouscope/MANIFEST_SCHEMA.json`. `pyproject.toml` already listed it
  under `[tool.setuptools.package-data]`, but the file was not actually at
  that path, so wheels built from PyPI shipped without it. The schema is
  now correctly bundled (verified by inspecting the wheel) and loaded via
  `importlib.resources` so the lookup works under editable, wheel and
  zipfile installs.
- `validate_manifest` now uses a cached
  `jsonschema.Draft202012Validator` (per the python-jsonschema performance
  guidance) instead of the autodetecting `jsonschema.validate` convenience
  wrapper. The bundled schema declares `draft/2020-12`, so this is the
  matching validator class.
- `_utc_now_iso()` uses the idiomatic `isoformat(timespec="microseconds").replace("+00:00", "Z")`
  pattern. Pinning `timespec` guarantees a fixed-width 27-character
  timestamp string on every call, eliminating the case where
  zero-microsecond timestamps would lose the fractional component.
- `liouscope.io.manifest_payload`: schema-compliant projection of a
  `DiagnosticReport` that includes `schema_version`, `taxonomy_version`,
  and `diagnostic_schema_version` as documented in `MANIFEST_SCHEMA.json`.
- `liouscope.io.dump_manifest`: writes the manifest payload to a JSON file.
- `liouscope.io.validate_manifest`: validates a manifest dict against
  `MANIFEST_SCHEMA.json`. Uses `jsonschema` when available, falls back to a
  built-in subset check otherwise.

### Fixed
- `liouscope.io.build_manifest` now uses timezone-aware
  `datetime.datetime.now(UTC)`. The previous `datetime.utcnow()` call was
  deprecated in Python 3.12 and slated for removal in 3.14.
- `liouscope._zhou.mixing_time_upper_bound` rescaling formula. The previous
  version contained a no-op (`epsilon / epsilon`) and dropped the `1/gap`
  factor, returning incorrect mixing-time estimates for any `eps` other
  than the original one. `ZhouPredictorResult` now carries the spectral
  gap and Petermann factor used to build it so rescaling is well-defined.
- README quickstart code now uses the actual public API
  (`one_d_chain`, `heisenberg_xxz_hamiltonian`, `boundary_dephasing_jumps`,
  `diagnose(L, rho_initial=...)`, `report.relaxation.beta_D`,
  `report.relaxation.bca_ci_beta`) — the previous snippet referenced
  symbols that did not exist (`Chain1D`, `XXZ`, `tau_eff`, `ci95`).


### Security & CI Hardening (Welle 4)
- `zizmor` workflow security audit added (SHA-pinned `zizmorcore/zizmor-action@v0.5.6` via `5f14fd08...`).
- All Actions SHA-pinned (`actions/checkout@v4.2.2`, `setup-python@v6.2.0`, etc) — Welle G Gold-Standard pattern.
- Dependabot configured (weekly grouped pip + github-actions, 7-day cooldown against Shai-Hulud-style supply-chain attacks, May 2026).
- OpenSSF Scorecard workflow (private-repo SARIF guard + workflow_dispatch).
- Tier-2.5 Branch Protection: `enforce_admins=true`, `required_conversation_resolution=true`, `dismiss_stale_reviews=true` (solo-dev pattern, `required_approving_review_count=0`).
- `delete_branch_on_merge=true`.
- `.gitattributes` (eol=lf) for cross-platform consistency.

## [0.2.0] -- 2026-04-17

### Added
- Twenty diagnostics D1-D20 organised in six layers S/N/R/U/C/G.
- Twelve-class mechanism taxonomy A1-A12 (`TAXONOMY_VERSION = "A1-A12-v3.1"`).
- Fit hierarchy M0/M1/M2/M3a/M3b with Prony-seed initialisation for M3b.
- Statistical pipeline: GLS with AR(1) residuals, N_eff via Geyer 1992 IPS
  estimator, AICc with N_eff correction, parametric bootstrap with BCa
  confidence intervals.
- Sparse path (`liouscope.sparse`) with ARPACK shift-invert for d up to 128.
- Run manifest with SHA-256 run-id and JSON export. Schema version 1.2.0.
- Four lattice geometries (1D chain, 2D square, honeycomb, triangular) and
  four benchmark Hamiltonians (Ising, XY, Heisenberg-XXZ, Bose-Hubbard).
- Three dissipator families (bulk, boundary, engineered).
- Five validation systems V1-V5 as library functions in `liouscope.examples`.
- Paper figure pipeline.

### Fixed
- FIX-1: GNS Gram matrix is `rho_ss^T (x) I` (not the KMS form).
- FIX-2: Column-stacking via `flatten(order='F')` is enforced everywhere.
- FIX-3: LEP detection includes complex-conjugate eigenvalue pairs.
- FIX-4: Pauli-sector rate is labelled distinctly from `Delta_s`.
- FIX-5: M0 fit uses log-linear regression on D(rho||pi) as baseline.
- FIX-6: Henrici eta_N via Schur decomposition.
- E1-E10: All ten normative patches from the v3 audit applied.

### Correctness anchors enforced (regression tests in `tests/test_anchors.py`)
- A. Column-stacking `order='F'`.
- B. GNS Gram `rho_ss^T (x) I`.
- C. Alicki adjoint direction `L_tilde* = (rho^{-1} (x) I) L (rho (x) I)`.
- D. zgeev (`scipy.linalg.eig`) for non-Hermitian Liouvillian.
- E. SuperLU for resolvent computations.
- F. AICc-only model comparison (M1/M2 are not nested).
- G. Parametric bootstrap on GLS-AR(1) residuals with BCa-CI.
- H. N_eff via Geyer 1992 IPS in AICc small-sample correction.
- I. Conjugate-pair inclusion in LEP proximity.
- J. supp(rho_0) subset supp(rho_ss) check with eps = 1e-12 regularisation.
- K. HS adjoint distinct from pi-weighted adjoint.
- L. `TAXONOMY_VERSION` stamped on every `ClassificationResult`.
- M. D11 = Bohr-AP (Basso 2025), D11b = resolvent peak.
- N. D24 = Zhou (universal mixing-time predictor), not Lee-Bound.

<!-- Version-compare references (Keep a Changelog 1.1.0). The v0.5.0 tag is
     created at release time; the [0.5.0] link resolves once it is pushed. -->
[Unreleased]: https://github.com/marcohost33-maker/Liouscope/compare/v0.5.0...HEAD
[0.5.0]: https://github.com/marcohost33-maker/Liouscope/compare/v0.4.1...v0.5.0
[0.4.1]: https://github.com/marcohost33-maker/Liouscope/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/marcohost33-maker/Liouscope/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/marcohost33-maker/Liouscope/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/marcohost33-maker/Liouscope/releases/tag/v0.2.0
