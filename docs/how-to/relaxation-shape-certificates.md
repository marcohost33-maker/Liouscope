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

## From the curve to detailed balance

For a generator with KMS detailed balance (GNS detailed balance is a special
case) two curves *must* be non-negative mixtures:

```python
from liouscope import build_liouvillian, steady_state
from liouscope.numerics.detailed_balance import kms_overlap
from liouscope.numerics.propagation import propagate_trajectory

lower = np.array([[0, 1], [0, 0]], dtype=complex)
drive = 0.2 * np.array([[0, 1], [1, 0]], dtype=complex)
L = build_liouvillian(drive, [lower, lower.conj().T], [1.3, 0.3])
sigma = steady_state(L)

rho0 = np.diag([0.02, 0.98]).astype(complex)
columns = propagate_trajectory(L, rho0.reshape(-1, order="F"), t).states
states = columns.reshape(t.size, 2, 2).swapaxes(1, 2)   # column stacking

curve = kms_overlap(states, sigma)
print(assess_nonnegative_mixture(t, curve, err=1e-6).status)   # EXCLUDED
```

`EXCLUDED` here proves that the drive breaks detailed balance. Which curve
supports which conclusion:

| Curve | Mixture under detailed balance? | Rates in the curve |
|---|---|---|
| `kms_overlap` | yes | the decay rates of the generator |
| `kms_chi_squared` | yes, but blind to pure rotation | twice the decay rates |
| relative entropy (D6) | **no** | a series of multiples and sums of the rates |
| trace distance | **no** | the decay rates, with kinks where an eigenvalue changes sign |

The last two rows matter for reading `aicc_model`, which is selected on the
relative-entropy curve. A thermal two-level system has one relevant decay rate
and exact detailed balance, yet its D6 curve can exclude the entire hierarchy
M0-M3b. An M2 winner on that curve is an approximation of a power series, not
evidence for two Liouvillian modes. `tests/test_detailed_balance.py` contains
the example.

If the generator itself is known, test it directly:

```python
from liouscope.numerics.detailed_balance import kms_detailed_balance_defect

print(kms_detailed_balance_defect(L, sigma))   # 0 for detailed balance, here about 0.26
```

## Limits

- Every statement is conditional on `err`. Correlated noise needs a joint bound
  that accounts for the correlation.
- The conclusions are one-sided. Broken detailed balance can produce perfectly
  mixture-shaped curves.
- `kms_*` need a full-rank steady state and raise otherwise.
- The tests see the sampled window only.
- Detailed balance forbids slower-than-gap relaxation in the KMS norm, not in
  trace distance; see {doc}`../explanation/f5-reversible-control-family`.

Background: complete monotonicity is Bernstein's characterisation of Laplace
transforms of positive measures. The same constraint is used statistically for
autocovariances of reversible Markov chains by Berg and Song, Ann. Statist. 51,
2440 (2023). KMS-symmetric quantum Markov semigroups are characterised by
Fagnola and Umanità, Commun. Math. Phys. 298, 523 (2010); the quantum
chi-squared divergences are due to Temme et al., J. Math. Phys. 51, 122201
(2010).
