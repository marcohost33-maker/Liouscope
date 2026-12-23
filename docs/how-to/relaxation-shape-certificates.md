# How to rule out relaxation models with a certificate

**Goal:** show that a measured or computed relaxation curve *cannot* come from a
given model family, and know exactly what that does and does not imply.

`claim_status: pending`. Opt-in: `diagnose()`, the classifier and the manifest
do not use these functions.

## Why, next to a fit

`aicc_model` names the best member of the hierarchy M0-M3b. The best member can
still be wrong, and a fit does not say so. The certificates answer the
complementary question. They are proposed by an ordinary optimiser and then
checked in exact arithmetic, so an optimiser failure can cost a verdict but
cannot produce a wrong one.

You must supply an error bound `err` that holds for **all samples jointly**. For
independent Gaussian noise of standard deviation `s` on `n` samples, a joint 95 %
bound is `s * scipy.stats.norm.ppf(1 - 0.05 / (2 * n))` (Bonferroni). For
computed curves use the accuracy you are prepared to defend, not machine
epsilon.

## Which model families are impossible?

```python
import numpy as np
from liouscope.fitting import assess_hankel_sign

t = np.linspace(0.0, 10.0, 41)               # steps of exactly 0.25
y = 0.5 * np.exp(-t) + 0.5 * np.exp(-0.2 * t)

report = assess_hankel_sign(t, y, err=1e-4)
print(report.excluded_models)                # ('M0', 'M1', 'M3a', 'M3b')
print(report.nonnegative_mixture_excluded)   # False
print(report.slope_limit)                    # inf: no condition on the slope
```

This uses quadruples of equidistant samples. A constant offset does not matter.
Plan at least four equidistant times; on a fully irregular grid the function
makes no statement.

| Certified sign | Excluded, each with any constant offset |
|---|---|
| positive | M0, M1, M3a (Jordan block), M3b (damped oscillation) |
| negative | M0, M1, every non-negative exponential mixture |
| both on one curve | the whole hierarchy M0-M3b |

### Choose a step that a double can hold

`np.linspace(0, 10, 80)` has steps of 10/79, which no double represents. Its
times are equidistant only up to rounding. The function allows for that by
widening the error bounds a little, and `slope_limit` tells you what the
conclusion then rests on:

- **`slope_limit` is `inf`:** the steps are exactly equal. The exclusions hold for
  every parameter value, also for an oscillation much faster than the sampling.
- **`slope_limit` is finite:** M0, M1 and the mixtures are still excluded without
  a condition. M2, M3a and M3b are excluded only as far as their curve is nowhere
  steeper than `slope_limit`, about a thousand times the steepest slope seen in
  the samples. Steeper curves of these families can pass through the same
  samples, so no test could remove this condition.

A step such as 0.25 or 0.125 avoids the question.

## Is the curve a mixture of decays at all?

```python
from liouscope.fitting import assess_nonnegative_mixture

y = (1.0 + 0.5 * t) * np.exp(-t)             # Jordan block
result = assess_nonnegative_mixture(t, y, err=1e-3)
print(result.status)                          # EXCLUDED
print(result.exclusion.error_inflation)       # about 21
```

The class contains every `c + sum_j a_j exp(-b_j t)` with `a_j >= 0`, `b_j >= 0`,
for any number of terms, and the grid may be irregular. `error_inflation` is a
proven lower bound: the error bars would have to be that many times larger
before any mixture could fit.

| `status` | Meaning |
|---|---|
| `EXCLUDED` | proven: no mixture lies within the error bounds |
| `COMPATIBLE` | an explicit mixture within the error bounds is attached; *not* evidence that the curve is one |
| `UNRESOLVED` | neither was proven, typically because the data sit on the boundary |

Use `offset="free"` when the asymptotic value may be negative.

Pass times as they are, not rounded. Input that a double cannot hold exactly,
such as clock readings in nanoseconds since 1970, is refused, because the rounding
alone can bend a clean exponential into an "impossible" curve. Subtract the first
time while the values are still integers.

A third party can re-check a certificate from the samples alone with
`verify_mixture_exclusion`, `verify_mixture_witness` or `verify_hankel_witness`.

## From the curve to the generator

Two curves of a trajectory are restricted by the symmetry of the generator. The
chi-squared curve is the one to start with, because a Hamiltonian does not disturb
it:

```python
from liouscope import build_liouvillian, steady_state
from liouscope.numerics.detailed_balance import kms_chi_squared, kms_overlap
from liouscope.numerics.propagation import propagate_trajectory


def states_of(generator, start):
    columns = propagate_trajectory(generator, start.reshape(-1, order="F"), t).states
    return columns.reshape(t.size, 2, 2).swapaxes(1, 2)   # column stacking


lower = np.array([[0, 1], [0, 0]], dtype=complex)
drive = 0.2 * np.array([[0, 1], [1, 0]], dtype=complex)
driven = build_liouvillian(drive, [lower, lower.conj().T], [1.3, 0.3])
sigma = steady_state(driven)

curve = kms_chi_squared(states_of(driven, np.diag([0.02, 0.98]) + 0j), sigma)
print(assess_nonnegative_mixture(t, curve, err=1e-6).status)   # EXCLUDED
```

`EXCLUDED` here proves that this is not a two-level system in contact with one
bath: no thermal generator, with or without its own Hamiltonian, produces this
curve.

The overlap curve is more sensitive and says less. A thermal two-level system with a
level splitting is in perfect equilibrium, and its overlap is excluded all the same,
because its coherence rotates:

```python
splitting = 0.75 * np.diag([1.0, -1.0])
thermal = build_liouvillian(splitting, [lower, lower.conj().T], [1.3, 0.3])
sigma = steady_state(thermal)
start = sigma + 0.3 * (lower + lower.conj().T)   # a state: 0.3**2 < p0 * p1
states = states_of(thermal, start)

for curve in (kms_overlap(states, sigma), kms_chi_squared(states, sigma)):
    print(assess_nonnegative_mixture(t, curve, err=1e-6).status)
# EXCLUDED      the generator is not self-adjoint: here, its Hamiltonian
# COMPATIBLE    nothing speaks against a thermal generator
```

| Curve | Must be a mixture if the generator is | `EXCLUDED` proves |
|---|---|---|
| `kms_chi_squared` | KMS normal: thermal, own Hamiltonian allowed | not KMS normal |
| `kms_overlap` | KMS symmetric: thermal, no Hamiltonian | not KMS symmetric |
| relative entropy (D6) | no such condition | nothing about the generator |
| trace distance | no such condition | nothing about the generator |

The overlap decays at the rates of the generator, chi-squared at twice those rates.

"Detailed balance" is avoided in this table on purpose. In its usual definition
(Alicki; Frigerio, Gorini, Kossakowski and Verri) it allows a Hamiltonian that
commutes with the steady state. It then implies neither property in general:
resonantly driven dephasing satisfies it with `sigma = I/2`, and even its chi-squared
curve is excluded.

The last two rows matter for reading `aicc_model`, which is selected on the
relative-entropy curve. A thermal two-level system without a Hamiltonian is KMS
symmetric and has one relevant decay rate, yet its D6 curve can exclude the entire hierarchy
M0-M3b. An M2 winner on that curve is an approximation of a power series, not
evidence for two Liouvillian modes. `tests/test_detailed_balance.py` contains
the example.

If the generator itself is known, test it directly:

```python
from liouscope.numerics.detailed_balance import (
    kms_detailed_balance_defect,
    kms_normality_defect,
)

sigma_driven = steady_state(driven)
print(kms_detailed_balance_defect(thermal, sigma))      # 0 for KMS symmetric, here about 0.74
print(kms_normality_defect(thermal, sigma))             # 0 for KMS normal, here at rounding level
print(kms_normality_defect(driven, sigma_driven))       # about 0.13
```

## Limits

- Every statement is conditional on `err`. Correlated noise needs a joint bound
  that accounts for the correlation.
- The conclusions are one-sided. A generator without any symmetry can produce
  perfectly mixture-shaped curves.
- `kms_*` need a full-rank steady state and raise otherwise.
- The tests see the sampled window only.
- KMS symmetry and normality forbid slower-than-gap relaxation in the KMS norm, not
  in trace distance. There the lag can grow with the system size; see {doc}`../explanation/f5-reversible-control-family`.

Background: complete monotonicity is Bernstein's characterisation of Laplace
transforms of positive measures. The same constraint is used statistically for
autocovariances of reversible Markov chains by Berg and Song, Ann. Statist. 51,
2440 (2023). KMS-symmetric quantum Markov semigroups are characterised by
Fagnola and Umanità, Commun. Math. Phys. 298, 523 (2010); the quantum
chi-squared divergences are due to Temme et al., J. Math. Phys. 51, 122201
(2010).
