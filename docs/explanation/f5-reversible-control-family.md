# Control family N6: reversible generators

`claim_status: pending`. This page registers one additional family of negative
controls for the F5 calibration of issue #101. It changes no threshold, no
decision rule and no verdict.

## Why another family

The calibration asks how often the A10/F5 label (phantom relaxation: decay slower
than the spectral gap predicts) is assigned to systems that do not deserve it.
That needs systems whose own label is beyond dispute. In most families the label
follows from how the system was designed. Here it follows from a theorem.

A generator with KMS detailed balance with respect to its full-rank steady state
`sigma` is self-adjoint in the KMS inner product. Two consequences:

1. Its spectrum is real and it is diagonalisable. Jordan blocks and exceptional
   points cannot occur.
2. For every initial state and every `t >= 0`, with gap `Delta`,
   `||rho_t - sigma||_KMS <= exp(-Delta t) ||rho_0 - sigma||_KMS`.

Nothing in such a system relaxes more slowly than the gap says, *measured in the
KMS norm*.

## What the theorem does not say

In trace distance only `D(t) <= exp(-Delta t) ||rho_0 - sigma||_KMS / 2` follows.
The trace distance starts at or below that bound, so it may lag behind its own gap
envelope. The largest possible lag is `ln(1 / lambda_min(sigma)) / (2 Delta)`. This
happens: `tests/test_detailed_balance.py` contains a three-level system with
detailed balance whose trace distance exceeds `D(0) exp(-Delta t)` by 16 %.

LiouScope evaluates trace distance and relative entropy. The script therefore also
measures the trace distance of every draw against the gap envelope, and a system
that exceeds it has to be reported separately, not counted as a plain negative.

## Definition

| Item | Value |
|---|---|
| Name | N6 (N0 to N5 are taken by the preregistration) |
| Generator | `H = 0`; for each pair of levels two jumps with rates `k sqrt(p_a / p_b)` and `k sqrt(p_b / p_a)`, `k` uniform on `[0.2, 1.5]` |
| Steady state | `p` from a Dirichlet(2, ..., 2) distribution, in a random basis |
| Dimension | 3 and 4 in alternation |
| Initial state | random spectrum (Dirichlet(1, ..., 1)) in a second random basis |
| Random stream | `[101, first four bytes of sha256("N6"), index]` |
| Rate factors | `1e-3` to `1e3` in decades |
| Splits | even index: calibration; odd index: holdout |
| Premises checked per system | detailed-balance defect at rounding level; KMS norm never above its gap envelope |

## Measurement on the calibration split

`python benchmarks/issue101_reversible_negative_control.py 24` (2026-12-23):

| Rate factor | A10/F5 assigned |
|---|---|
| 0.001, 0.01, 0.1 | 0 of 24 |
| 1 | 17 of 24 |
| 10, 100, 1000 | 22 of 24 |

Both premises held on all 24 systems, and the trace distance never exceeded its
gap envelope either. All F5 results carry the verdict `CANDIDATE`.

Multiplying a generator by a constant only changes the unit of time, so the label
should not depend on the rate factor. It does in 22 of 24 systems. The family adds
one thing that a pure unit test cannot show: false F5 labels already at rate
factor 1, not only at extreme units.

## Order of events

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
2. let the harness call `reversible_generator(index)` and keep the random stream;
3. evaluate at least 60 holdout systems, once, after the freeze. Zero false labels
   on 60 systems bound the true rate by about 5 % at 95 % confidence.
