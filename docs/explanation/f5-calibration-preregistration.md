# Preregistration: rate-unit invariance and the F5 calibration study

*Issue #101 slice C. `claim_status: pending`. Registered 2026-11-20, before
any threshold was fitted.*

This page fixes the design of the study that has to pass before the A10/F5
decision path may change. It declares the question, the control families, the
split, the metrics and the acceptance criteria in advance. It also records the
baseline: what the classifier does today on the calibration split.

It changes no threshold and no verdict. Until the study passes and an
independent physics review has confirmed it, LiouScope does not claim that a
mechanism class is invariant under a change of rate units.

## The question

A Liouvillian carries a rate dimension. Measuring rates in another unit,
`L -> cL` with `c > 0` and every time `t -> t / c`, describes the same
physics. The mechanism class must therefore not depend on `c`. That is an
exact symmetry, not a statistical expectation, which makes it a metamorphic
relation: the correct class is unknown, but the two outputs must agree.

Three hypotheses are tested, in this order.

- **H-INV.** The class and the verdict of a system are the same for every
  rate factor.
- **H-NEG.** F5 does not fire on systems without the phantom mechanism.
- **H-POS.** F5 fires on systems with it.

H-INV comes first because H-NEG and H-POS are not well defined while the
answer depends on the unit.

## How it is measured

`benchmarks/issue101_rate_unit_census.py` runs the full pipeline on `c * L`
for `c` in `1e-3, 1e-2, 1e-1, 1, 1e1, 1e2, 1e3`, with the relaxation time
grid `linspace(0, 10, 80) / c`. With the grid rescaled, every trajectory is
the same curve in rescaled time. A difference between two rate factors then
comes from an estimator grid or a threshold that is absolute in the rate.

A caller who passes no grid gets the library default. Since PR #193 that is ten
relaxation times, `linspace(0, 10 / gap, 80)`, or a two-scale grid when the fastest
mode needs one. It follows a change of the rate unit. Only a system without a
resolved gap keeps the absolute `linspace(0, 10, 80)`; in this census these are N0
and N3. `--default-grid` measures this case.

`tests/test_issue101_rate_unit_census.py` pins the harness: the family
premises, the disjoint splits, the exact application of the relation and a
reproducible result digest.

## Control families

The labels are design labels. They follow the control list of the #101
re-audit addendum and are subject to the physics review like everything else
here.

| Family | System | F5 label | In the harness |
|---|---|---|---|
| N0 | zero operator | negative | yes |
| N1 | thermal two-level system, detailed balance | negative | yes |
| N2 | pure dephasing, conserved populations, normal | negative | yes |
| N3 | damped qubit next to an undamped qubit, gapless; reference is the time-averaged state | negative | yes |
| N4 | resonantly driven, amplitude-damped qubit | negative | yes |
| N5 | non-normal but not phantom: reset to a fixed state plus a Hamiltonian, d = 3, 5, 7; purity of the steady state and speed of the rotation varied independently | negative | yes |
| N6 | KMS symmetric generator with populations of order one, d = 3, 4; added 2026-12-23, see {doc}`f5-reversible-control-family` | negative | yes |
| P1 | d = 4 directional ladder (the anchor suite's phantom control) | positive | yes |
| P2 | defective DECAYING mode: exceptional point at the gap (three-level cascade with equal rates and dephasing) | pending adjudication | yes |
| P3 | Liouvillian skin effect: biased incoherent plus weak coherent hopping on an open chain, d = 4, 6, 8 | positive | yes |

P3 and N5 are the system-size families that expose the dimension bias of a
Frobenius-norm scale. The skin-effect family follows Haga, Nakagawa, Hamazaki
and Ueda, Phys. Rev. Lett. 127, 070402 (2021).

P2 is not a Jordan block at zero. The zero eigenvalue of a GKSL generator is
semisimple: a CPTP semigroup is bounded uniformly in time, and a Jordan block
at zero would contribute a term growing like `t`. A matrix with such a block
is not a physical generator and belongs in input-stress tests, outside every
calibration count. A defective mode at a decaying eigenvalue is physical, but
whether it is an F5 positive is not established; its label is decided at the
physics review.

The N3 trajectory does not converge, because the undamped qubit's coherences
rotate for ever. Its steady-state reference is the time-averaged state, the
projection of the initial state onto the kernel of the generator. The harness
refuses any supplied reference whose residual `||L vec(rho)|| / max(1, ||L||)`
exceeds `1e-11`.

A positive control that is the anchor suite's own example (P1) shows that a
rule keeps known behaviour. It does not show that the rule detects the
mechanism in general. P2 and P3 are required for that reason.

## What the labels claim, measured

Phantom relaxation means that a system relaxes more slowly than its gap says. For a
single matrix that is a lag: the largest value of `ln(D(t) / D(0)) + gap * t` over
time and over the initial states, a delay in units of `1 / gap`. It has no unit and
does not depend on the rate factor. In the limit that gave the effect its name the
lag grows with the system size.

The harness measures it twice. `relaxation_lag` follows the trace distance from many
pure initial states and is a lower bound. `operator_lag` computes the same delay from
the generator, as the growth of `||exp(t L) X||_2 / ||X||_2 * exp(gap * t)` over all
`X` that a difference of two states can be. No trace distance lags by more than that
plus `ln(d) / 2`. No decision rule reads either number; they are evidence about the
labels.

| Family | Label | Lag of the trace distance, range over 12 systems | Operator lag | D1 / D2b |
|---|---|---|---|---|
| N0 | negative | undefined (nothing decays) | undefined | undefined |
| N1 | negative | d = 2: 0.00 | 0.00 | 1.00 |
| N2 | negative | d = 2: 0.00; d = 3: 0.00; d = 4: 0.00 | 0.00 | undefined |
| N3 | negative | undefined (gapless) | undefined | undefined |
| N4 | negative | d = 2: 0.00 | 0.00 | 1.00 |
| N5 | negative | d = 3: 0.00; d = 5: 0.00; d = 7: 0.00 | 0.00 | 1.03 to 1.98 |
| N6 | negative | d = 3: 0.00; d = 4: 0.00 | 0.00 | 1.00 |
| P1 | positive | d = 4: 0.53 to 0.65 | 0.99 to 1.35 | 1.00 |
| P2 | pending | d = 3: 2.77 | 2.86 | 2.00 (*) |
| P3 | positive | d = 4: 0.99 to 1.30; d = 6: 1.50 to 2.23; d = 8: 1.63 to 2.92 | 0.94 to 3.05 | 1.00 to 1.66 |

(*) The steady state of P2 is pure, so its KMS norm exists only through the
regularisation of `kms_gap`; the ratio has no meaning there.

Every negative family with a gap has lag 0, and every positive system has a lag above
0.5. For N5 the lag is 0 by construction, for every initial state and every size:
`D(t) = exp(-gamma t) D(0)`. For a chain with fixed rates it grows with the length
(0.13, 1.56, 3.45 and 4.97 at 3, 5, 7 and 9 levels, rates 1 and 0.1).

Four points for the physics review:

1. **P1 and N6 have the same symmetry and opposite labels.** Both are KMS symmetric to
   rounding. The labels are consistent only if "positive" refers to the lag and its
   growth with the system size, not to non-normality or missing detailed balance.
2. **P1 is a small member of a growing sequence.** Its four levels lag by about 0.55
   only. The same ladder with the anchor suite's rates lags by 0.12, 0.55, 1.11, 1.73,
   2.41, 3.12 and 3.85 at 3 to 9 levels, while its gap settles at 0.725. That is the
   scaling the label "positive" claims. The family itself has one size, so P3 has to
   carry the size dependence in the study.
3. **P2 lags without bound, but only like a logarithm.** From the top level
   `D(t) = (1 + gap * t) exp(-gap * t)`, so the lag is `ln(1 + gap * t)`. The harness
   stops at `gap * t = 15`, hence `ln 16 = 2.77`. The rate at long times is the gap,
   and there is no system size to grow with. Whether that counts as phantom relaxation
   is the open question about its label.
4. **P3 is positive because it lags, not because it has a skin effect.** Lee, McDonald
   and Clerk report skin-effect models in which the gap predicts the relaxation
   correctly. The label therefore rests on the measured lag. It rises with the length,
   and the ranges overlap because the rates are drawn at random.

## Split

Every system has an index. Even indices are the calibration split, odd
indices the holdout split. A rule may be developed on the calibration split
without limit.

The holdout split is evaluated once, after the candidate rule and the
criteria below are frozen in a commit and the physics review has confirmed
the family labels. If the holdout run fails, the result is reported as it is.
A second attempt needs new holdout indices and an entry in the deviations
log.

## Candidate rules

A candidate rule may consume only quantities that are dimensionless under
`L -> cL`. An absolute threshold on a rate is not admissible. The
scale-relative diagnostics of slice A (`henrici_relative`, `kreiss_scaled`,
`pseudospectral_radius_rel`, `pseudospectral_abscissa_rel`) are candidates,
not conclusions. The baseline below shows that all four are invariant on the
ten families. Invariance says nothing about whether they detect the mechanism.

**Ruled out on the calibration split: the KMS gap D2b as a veto.** `D1 = D2b` forbids
slower-than-gap decay in the KMS norm for any generator, which made "no F5 label when
`D1 / D2b` is 1" look attractive. The table above refutes the rule and its converse: P1
has the ratio 1 and lags; N5 has ratios of 1.03 to 1.98 and cannot lag. The KMS norm
weights a small population by its inverse, and that hides the delay of a state that
starts there.

**A trap in the design, found and closed: `kreiss_scaled` as a separator.** With the
first version of N5, whose steady states were all mixed, `kreiss_scaled` separated
the 60 gapped negative systems (at most 1.42) from the 24 positive ones (at least
1.53) without an error, at every rate factor. A threshold between the two would have
passed C2, C3 and C4, and probably the holdout, which is drawn the same way. It detected
the wrong thing: `||exp(t L)||` tends to `sqrt(d tr(rho_ss^2))`, and over the 84 systems
with a unique steady state `kreiss_scaled` follows that number with a correlation of
0.9997. The positive families have a localised steady state on four or more levels; the
only nearly pure steady states on the negative side had two levels. N5 now covers steady
states from mixed to almost pure, and the separation is gone: N5 reaches 2.35, and 4 of
its 12 systems lie above the lowest positive one. Its lag is 0 by construction all the
same.

The first leg of today's F5 rule, `radius / gap`, has the same weakness in another
place. It follows the speed of the coherent rotation, which has nothing to do with a
delay either. N5 varies both properties independently.

The operator lag leaves out the stationary part and does not fall into this trap: 0 on
every gapped negative system, at least 0.94 on every positive one. It is a candidate for
phase 2, not a proposal of a rule. A threshold has to come from the physics review,
because the labels are now argued with a related quantity, and a rule that repeats the
definition of its labels would pass C2 and C3 without showing anything.

No threshold is tuned to preserve an existing anchor. If the frozen rule
changes an anchor, the change goes into a dedicated PR with the physics
rationale.

## Acceptance criteria

Declared before fitting. The numeric values of C2 and C3 are proposals and
are confirmed or changed at the physics review, before the holdout is opened.

| ID | Criterion | Threshold |
|---|---|---|
| C1 | Class and verdict identical over all seven rate factors | every system, both splits |
| C2 | F5 fired on a negative system, at any rate factor | none on calibration; none on holdout |
| C3 | F5 fired on a positive system, at every rate factor | every system of P1; at least 9 in 10 of P3; P2 once its label is adjudicated |
| C4 | Decision keys consumed by the rule | relative range `(max - min) / max` over the rate factors at most `1e-9` |
| C5 | Anchor suite | unchanged, or changed in a dedicated PR |

C1 and C4 have no tolerance for exceptions because they test an exact
symmetry. Any violation is a defect in an estimator or a threshold.

C2 is a count of zero, so its meaning depends on the sample size. With zero
events in `n` independent systems, the one-sided 95 % upper bound on the rate
is `1 - 0.05^(1/n)`, about `3 / n`: 4.87 % at 60 systems. The holdout therefore needs
at least 60 negative systems per family to support "below 5 %", and the report states
the bound, not "no false positives".

## Baseline, calibration split

Measured 2026-12-23 on x86-64, Python 3.13, NumPy 2.5.5, SciPy 1.18.1, at the
head of the pull request that adds the families above, 12 systems per family, time grid
`t_ref / c`.
Result digest `b8b6c9a5de4896f5b278719a6bc6d54f27ebdcee5d26c3125e643c0b4c55a11d`.

| Family | Label | n | Class stable | Verdict stable | F5 fired at `c` = 1e-3 … 1e3 |
|---|---|---|---|---|---|
| N0 | negative | 12 | 12 | 12 | 0, 0, 0, 0, 0, 0, 0 |
| N1 | negative | 12 | 5 | 5 | 0, 0, 0, 0, 6, 6, 7 |
| N2 | negative | 12 | 11 | 12 | 0, 0, 0, 0, 0, 0, 0 |
| N3 | negative | 12 | 12 | 4 | 0, 0, 0, 0, 0, 0, 0 |
| N4 | negative | 12 | 9 | 9 | 0, 0, 0, 0, 0, 0, 0 |
| N5 | negative | 12 | 8 | 7 | 0, 0, 0, 1, 4, 4, 4 |
| N6 | negative | 12 | 2 | 2 | 0, 0, 0, 7, 10, 10, 10 |
| P1 | positive | 12 | 0 | 2 | 0, 0, 0, 12, 12, 12, 12 |
| P2 | pending | 12 | 1 | 1 | 0, 0, 0, 5, 11, 11, 11 |
| P3 | positive | 12 | 6 | 7 | 0, 0, 0, 6, 6, 6, 6 |

Against the criteria:

- **C1 fails.** The class is stable for 66 of 120 systems, the verdict for 61.
- **C2 fails** on N1, N5, N6. No F5 label appears on any negative system at `c < 1`, many
  appear at `c >= 10`: the unit alone creates the label. N5 is the sharpest case,
  because its lag is 0 by theorem for every initial state.
- **C3 fails.** P1 fires in 12 of 12 cases at `c >= 1` and in 0 of 12 at `c < 1`. P3
  fires in 6 of 12 at `c = 1` and never in more than 6, although every one of its
  systems lags.
- **C4 fails for the keys the rule consumes today.** `henrici_eta` has a
  relative range of 1 over the rate factors: it is a rate, compared with the
  pure number 1. The legacy reach `pseudospectral_radius / gap` has a range
  between 0.26 and 0.49 on the gapped families, and of 1 on N2.

The slice A candidates, largest relative range per family. Values at or below
`1e-12` count as zero, because round-off zeros of about `1e-16` otherwise read
as variation:

| Key | N0 | N1 | N2 | N3 | N4 | N5 | N6 | P1 | P2 | P3 |
|---|---|---|---|---|---|---|---|---|---|---|
| `henrici_relative` | 0 | 1.1e-15 | 0 | 1.8e-15 | 2.9e-15 | 5.5e-15 | 1.3e-14 | 1.0e-15 | 3.9e-16 | 3.9e-15 |
| `kreiss_scaled` | 0 | 2.0e-13 | 0 | 2.8e-13 | 4.5e-13 | 2.3e-13 | 4.0e-13 | 2.8e-14 | 6.5e-16 | 3.7e-13 |
| `pseudospectral_radius_rel` | 0 | 5.9e-16 | 1.1e-15 | 3.5e-15 | 1.9e-15 | 4.0e-15 | 4.7e-15 | 3.9e-15 | 5.8e-16 | 1.4e-14 |
| `pseudospectral_abscissa_rel` | 0 | 0 | 5.4e-15 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

All four meet C4 on all ten families; the largest value is 4.5e-13.
`pseudospectral_abscissa_rel` is zero to round-off on every family except N2, so it is
invariant but carries no information.

Not every instability is in the F5 path. On N2 and N4 the winner moves between other
rungs with the rate factor although the time grid is rescaled. Those rungs read the
relaxation fit. Issues #111 and #124 document that its convergence is not rate-unit
invariant; the cause of these particular changes was not isolated here. C1 covers them
too.

### Earlier baseline

The baseline of 2026-11-22 (five families, digest `7e9ff1e0…67dd71`) was taken at the
head of PR #197. Its F5 counts are identical to the rows above. The class and verdict
counts of N2, N4 and P1 are not: N2 had 7 and 9 stable systems, N4 11 and 11, P1 0 and
0. The cause is the relaxation-fit work of PR #193 after that date, not the new
families: the unchanged harness gives 7, 9 and 11, 11 on N2 and N4 at the head of
PR #197, and 11, 12 and 9, 9 at the head of PR #193.

### With the library default time grid

The same census with the grid a caller gets who passes no `t_grid`: ten relaxation
times for the eight families with a gap (two-scale in 35 of the 84 N2 runs), the
absolute `linspace(0, 10, 80)` for N0 and N3. For the eight families the product of
`c` and the grid is the same at all rate factors to a relative 4.1e-14. Result digest
`1ef5742edf7e2649a7ddebb0bc047dc233bee051b8af2bbe23d67f8328ebffa0`.

| Family | Label | n | Class stable | Verdict stable | F5 fired at `c` = 1e-3 … 1e3 |
|---|---|---|---|---|---|
| N0 | negative | 12 | 12 | 12 | 0, 0, 0, 0, 0, 0, 0 |
| N1 | negative | 12 | 5 | 5 | 0, 0, 0, 0, 6, 6, 7 |
| N2 | negative | 12 | 12 | 12 | 0, 0, 0, 0, 0, 0, 0 |
| N3 | negative | 12 | 3 | 0 | 0, 0, 0, 0, 0, 0, 0 |
| N4 | negative | 12 | 7 | 8 | 0, 0, 0, 0, 0, 0, 0 |
| N5 | negative | 12 | 8 | 8 | 0, 0, 0, 1, 4, 4, 4 |
| N6 | negative | 12 | 2 | 2 | 0, 0, 0, 7, 10, 10, 10 |
| P1 | positive | 12 | 0 | 1 | 0, 0, 0, 12, 12, 12, 12 |
| P2 | pending | 12 | 1 | 1 | 0, 0, 0, 5, 11, 11, 11 |
| P3 | positive | 12 | 6 | 6 | 0, 0, 0, 6, 6, 6, 6 |

The class is stable for 56 of 120 systems, against 66 of 120 with the rescaled
grid. The F5 counts are identical in both runs, which is consistent with an F5
path that does not read the time grid. The difference sits in N3 and N4, and it has two
causes:

- **N3: the absolute window.** N3 has no gap. For rates of order one at `c = 1`, the
  window covers a hundredth of a relaxation time at `c = 1e-3` and ten thousand of them
  at `c = 1e3`.
- **N4: a degenerate limit of the oscillating model M3b.** The window is the same at
  every rate factor. Traced on indices 0 and 2, which are stable with the rescaled grid
  only, and on index 14, which is stable with neither. M3b can run into the limit of
  growing amplitude (137 to 339 times the curve) and vanishing frequency; the fitted
  "oscillation" then turns by 0.04 to 0.09 rad over the whole window. Rounding decides
  whether the optimiser gets there, and whether it stops before its limit of 2000
  evaluations. If it does both, M3b wins and the class is A8; otherwise it is A12 or A1.
  On identical curves the code of `main` at `6807946` returns the same fits, so PR #193
  did not introduce this.

The second cause is a defect of the library, not of this study. Issue #206 covers the
unit dependence of the M3b fit. Rescaling the time there would make the outcome uniform,
but an A8 would still rest on an oscillation that the window cannot show. M3b needs an
identification check of its own, as M2 has since PR #193.

In the baseline of 2026-11-22 the difference was much larger, 1 of 60 systems against 35
of 60 on the five families of that date. On the same five it is now 27 against 37. The
default window was absolute for every system at that time, and PR #193 ties it to the
gap: on the first four systems of N1 and of N2 the class is stable for 0 of 8 with the
code of PR #197 and for 6 of 8 with the code of PR #193. This study uses the rescaled
grid throughout.

## Procedure

1. **Phase 0, done.** Harness, families N1 to N4 and P1, baseline.
2. **Phase 1.** Families N0, N5, N6, P2 and P3: done 2026-12-23. Still open: isolate
   the rate-unit dependence of the relaxation-fit rungs seen on N2 and N4 (issue #206).
3. **Phase 2.** Develop a candidate rule on the calibration split only.
4. **Phase 3.** Freeze rule and criteria in a commit. Physics review of the
   labels, the rule and C2/C3.
5. **Phase 4.** One holdout run. Report as measured.
6. **Phase 5.** Classifier switch in a dedicated PR, with anchors.

## Deviations log

Every entry was made before any threshold was fitted and before the holdout
split was evaluated.

1. **2026-11-22, N3 reference.** The first harness passed the state after 300
   time units as the N3 steady-state reference. That snapshot is not a fixed
   point (residual 0.75 at index 0): the spectator's coherences rotate. Found
   by the cross-family review (LIOU-20261121-B1). The reference is now the
   time-averaged state, every supplied reference is checked for stationarity,
   and the baseline was measured again the same day. The first baseline (digests
   `49ae198c…29bd3` and `1c55a36f…f2e87`) is superseded and is not calibration
   evidence.
2. **2026-11-22, P2 definition.** P2 was registered as "defective zero mode
   (Jordan block at zero)", taken from the control list of the #101 re-audit
   addendum. That is not a GKSL generator (LIOU-20261121-B2). P2 is now a
   defective decaying mode with its label pending, and C3 no longer counts it
   until the label is adjudicated.
3. **2026-12-23, family N6 added.** It was not in the control list of the re-audit
   addendum. Its label and its split are registered here, after the classifier had been
   run on its calibration systems and before any rule was fitted.
4. **2026-12-23, N5 construction.** Changed twice before the baseline below was
   measured. The first draft had a strong Hamiltonian and mixed steady states only: F5
   fired on 11 of 12 systems at `c >= 10`, but purity was a confounder. The second had
   a weak Hamiltonian and steady states up to almost pure: no F5 label at all, because
   the rotation was gone with it. The registered version varies purity and rotation
   independently; see "Candidate rules". The label was never in question, because the
   lag is 0 by construction in every version.
5. **2026-12-23, P2 construction.** In the plain cascade a coherence decays at half the
   rate of the defective mode, so the defective mode never governs the relaxation (lag
   0.19). Dephasing was added to make it the slowest one. No baseline had been taken.
6. **2026-12-23, a rule considered and rejected.** `D1 = D2b` as a veto against F5, on
   calibration data only; see "Candidate rules".
7. **2026-12-23, description of the default grid corrected.** The text still called it
   absolute, which had been true at the head of PR #197, and explained N4 by it. The
   measurement is unchanged (same digests); the description and the cause were wrong.

## References

- T. Haga, M. Nakagawa, R. Hamazaki, M. Ueda, "Liouvillian skin effect:
  slowing down of relaxation processes without gap closing", Phys. Rev. Lett.
  127, 070402 (2021), doi:10.1103/PhysRevLett.127.070402.
- G. Lee, A. McDonald, A. Clerk, "Anomalously large relaxation times in
  dissipative lattice models beyond the non-Hermitian skin effect",
  arXiv:2210.14212.
- T. Mitchell, "Computing the Kreiss constant of a matrix", SIAM J. Matrix
  Anal. Appl. (2020), doi:10.1137/19M1275127. A fixed grid gives a lower
  bound, not a certified value.
- D. Amato, P. Facchi, "Number of steady states of quantum evolutions",
  Sci. Rep. 14, 14366 (2024), doi:10.1038/s41598-024-64040-5. Fixed-point and
  asymptotic (peripheral) spaces of Markovian evolutions.
- U. Kanewala, J. M. Bieman, "Testing scientific software: a systematic
  literature review", arXiv:1804.01954. Metamorphic relations as the test
  oracle where the correct output is unknown.
- J. A. Hanley, A. Lippman-Hand, "If nothing goes wrong, is everything all
  right?", JAMA 249, 1743 (1983). The `3 / n` bound for zero events.
