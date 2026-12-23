# Control family N6: reversible generators

`claim_status: pending`. This page registers one additional family of negative
controls for the F5 calibration of issue #101. It changes no threshold, no
decision rule and no verdict.

## Why another family

The calibration asks how often the A10/F5 label (phantom relaxation: decay slower
than the spectral gap predicts) is assigned to systems that do not deserve it.
That needs systems whose own label is beyond dispute. In most families the label
follows from how the system was designed. Here most of it follows from a theorem,
and the rest is measured.

A generator that is KMS symmetric with respect to its full-rank steady state
`sigma` is self-adjoint in the KMS inner product. Two consequences:

1. Its spectrum is real and it is diagonalisable. Jordan blocks and exceptional
   points cannot occur.
2. For every initial state and every `t >= 0`, with gap `Delta`,
   `||rho_t - sigma||_KMS <= exp(-Delta t) ||rho_0 - sigma||_KMS`.

Nothing in such a system relaxes more slowly than the gap says, *measured in the
KMS norm*.

## What the theorem does not say

LiouScope evaluates trace distance and relative entropy, not the KMS norm. For the
trace distance `D(t)` the theorem leaves a prefactor,

`D(t) <= C exp(-Delta t) D(0)`, with `ln C <= ln(1 / (2 lambda_min(sigma))) / 2`.

`ln C / Delta` is a lag: the time by which the trace distance may run behind the gap.
It is bounded for one system, but it depends on the smallest population of the
steady state, and that can shrink exponentially with the system size.

**KMS symmetry alone is therefore not enough for a negative label.** A chain with
biased incoherent hopping (rates 1 and 0.1, no Hamiltonian) is KMS symmetric to
rounding. Its steady state sits at one edge, and its lag grows with its length:

| Levels | 3 | 5 | 7 | 9 |
|---|---|---|---|---|
| Largest lag found, in units of `1 / Delta` | 0.13 | 1.56 | 3.45 | 4.97 |
| Largest lag the theorem allows | 2.01 | 4.31 | 6.61 | 8.92 |

That is the slowing down without gap closing of the Liouvillian skin effect (Haga et
al., Phys. Rev. Lett. 127, 070402 (2021)). It is compatible with KMS symmetry
because the weight `sigma^(-1/2)` is exponentially large exactly where the
population starts, so the KMS norm does not show it.

The label of N6 rests on three statements, and all three are needed: the theorem; a
steady state whose populations are of order one, which bounds the lag; and the
measurement that no initial state was found that lags at all.

## Definition

| Item | Value |
|---|---|
| Name | N6 (N0 to N5 are taken by the preregistration) |
| Generator | for each pair of levels two jumps with rates `k sqrt(p_a / p_b)` and `k sqrt(p_b / p_a)`, `k` uniform on `[0.2, 1.5]` |
| Steady state | `p` from a Dirichlet(2, ..., 2) distribution, in a random basis |
| Dimension | 3 and 4 in alternation |
| Initial state | random spectrum (Dirichlet(1, ..., 1)) in a second random basis |
| Random stream | `[101, first four bytes of sha256("N6"), index]` |
| Rate factors | `1e-3` to `1e3` in decades |
| Splits | even index: calibration; odd index: holdout |
| Hamiltonian | none. Thermal generators *with* their own Hamiltonian are not KMS symmetric but KMS normal; statement 2 holds for them too, and the thermal two-level family N1 covers that case |
| Premises checked per system | defect from KMS symmetry at rounding level; KMS norm never above its gap envelope; lag of the trace distance over many initial states |

## Measurement on the calibration split

`python benchmarks/issue101_reversible_negative_control.py 24` (2026-12-23):

| Rate factor | A10/F5 assigned |
|---|---|
| 0.001, 0.01, 0.1 | 0 of 24 |
| 1 | 17 of 24 |
| 10, 100, 1000 | 22 of 24 |

Both premises held on all 24 systems. No initial state was found whose trace distance
exceeds its gap envelope (lag 0; the theorem alone would allow 1.56 in units of
`1 / Delta` for the least favourable draw). All F5 results carry the verdict
`CANDIDATE`.

Multiplying a generator by a constant only changes the unit of time, so the label
should not depend on the rate factor. It does in 22 of 24 systems. The family adds
one thing that a pure unit test cannot show: false F5 labels already at rate
factor 1, not only at extreme units.

## Why `D2b = D1` is not a veto

D2b, the KMS-symmetrised gap, bounds the KMS norm of *every* generator with a
full-rank steady state: `||rho_t - sigma||_KMS <= exp(-D2b t) ||rho_0 - sigma||_KMS`.
It never exceeds D1, and on all 24 systems and all rate factors `D2b / D1` is 1 up to
rounding (largest deviation `5e-15`).

The first version of this page therefore suggested a veto for the study: no F5 label
when `D2b = D1`. **That suggestion is withdrawn.** It fails on systems that the label
is meant for:

- The biased chain above has `D2b = D1` up to rounding at every length, and its lag
  grows with the length.
- So has the four-level directional ladder that the anchor suite uses as its positive
  control. It is KMS symmetric to `4e-16`. The largest lag found is 0.55.

The veto would have removed the false F5 labels of N6 together with every correct one
on these systems. `tests/test_detailed_balance.py` pins the counterexample.

What separates N6 from the chain is not the symmetry but the lag. It has no unit, it
does not depend on the rate factor, and it is a direct statement about the question
that F5 asks. Whether a rule can be built on it is for the study to decide.

## Order of events

The text on this page was corrected on 2026-12-23, after its first publication the
same day: the veto was withdrawn and the lag added. The systems, their random streams
and the label counts are unchanged.

An earlier version of the script used 60 other systems (three levels, rate units
0.1, 1 and 10). They were evaluated before this page was written, so they are
exploratory and belong to no split. The numbers above come from new random
streams. No system with an odd index has been evaluated, and the script offers no
option to do so.

## Connecting it to the preregistration

The preregistration and its harness are not part of this change. When the family is
adopted there:

1. add N6 to the family table and record the addition in the deviations log, with
   this page as the reason and *before* the rule is frozen;
2. settle the label of the directional ladder first. A KMS symmetric system is
   labelled positive there and negative here. Both can be right, but only if the label
   refers to the lag and its growth with the system size, not to the symmetry;
3. let the harness call `reversible_generator(index)` and keep the random stream;
4. evaluate at least 60 holdout systems, once, after the freeze. Zero false labels
   on 60 systems bound the true rate by 4.9 % (exact one-sided 95 % limit,
   `1 - 0.05^(1/60)`).
