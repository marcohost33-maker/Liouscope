# How to use the D24 Zhou mixing-time predictor

**Goal:** bracket the mixing time between two proven bounds, read the
Zhou-type predictor next to them, and report each number with the right claim.

## Opt-in by design

D24 is deliberately **not** part of `diagnose()`. It lives in the frozen
opt-in module `liouscope._zhou`:

```python
import numpy as np
from liouscope._zhou import compute_zhou_predictor, rescale_mixing_time_predictor

result = compute_zhou_predictor(L, epsilon=1e-3)
print(result.mixing_time_lower)            # proven lower bound
print(result.mixing_time_upper_numerical)  # proven upper bound, or inf
print(result.mixing_time_predictor)        # Zhou-type predictor, NOT a bound
print(result.converged, result.gap, result.petermann_factor)
print(result.stationary_unique)             # True / False / None, see below

# Rescale the predictor to a different accuracy without re-diagonalising
# (the numerical upper bound has no closed-form rescaling: recompute it):
print(rescale_mixing_time_predictor(result, eps=1e-6))
```

If you already ran `diagnose()`, reuse its spectral quantities instead of
recomputing the eigendecomposition:

```python
report = lp.diagnose(L, seed=42)
result = compute_zhou_predictor(
    L,
    epsilon=1e-3,
    gap=report.spectral.gap,                    # D1
    petermann_factor=report.nonnorm.petermann_max,  # D9
)
```

A supplied `petermann_factor` means no eigenvectors are read, so
`mixing_time_upper_numerical` is then `inf`. A supplied `gap` never enters the
numerical upper bound, which reads the operator's own rates.

**Renamed field.** The predictor used to be called `mixing_time_upper`. That
name still works as a deprecated, read-only alias: it returns the same value
and emits a `DeprecationWarning`, because the old name reads as an upper bound
and the predictor is none. It is not accepted as a constructor keyword.

**Renamed function.** `mixing_time_upper_bound()` is now
`rescale_mixing_time_predictor()`, for the same reason: it rescales the
predictor. The old name is a deprecated alias with the same value.

## Definition and norm

The mixing time is measured in the **trace norm**, twice the trace distance:

$$
t_{\text{mix}}(\epsilon) = \min\{t : \sup_{\rho_0}
\lVert e^{tL}\rho_0 - \rho_\infty \rVert_1 \le \epsilon\}.
$$

For an accuracy $\epsilon_D$ in the trace distance $\tfrac12\lVert\cdot\rVert_1$,
pass `epsilon = 2 * eps_D`.

$\rho_\infty = \lim_{t\to\infty} e^{tL}\rho_0$ is the initial state's own
stationary limit. With a unique steady state this is the usual mixing time.
With several stationary states, as in pure dephasing, no single state attracts
every $\rho_0$. The time to mix towards one fixed state is then infinite, and
$t_{\text{mix}}$ above measures something else: how long each initial state
takes to reach its own limit. The lower bound holds for both readings. The
numerical upper bound refers to the per-state limit only.

`result.stationary_unique` tells you which case you are in: `True` for one
stationary state, `False` for several, `None` when it was not determined (both
`gap` and `petermann_factor` supplied, an unconverged record, or an operator
without a zero mode). It counts the eigenvalues the zero-mode audit cannot
separate from zero, so a mode too slow to resolve counts as stationary.

## What each number guarantees

| Field | Formula | Guarantee |
|---|---|---|
| `mixing_time_lower` | $\ln(1/\epsilon)/\Delta$ | **Lower bound** for every GKSL generator with gap $\Delta$. |
| `mixing_time_upper_numerical` | first $t$ with $\sum_C W_C\, e^{\operatorname{Re}\lambda_C t} \le \epsilon$, $W_C \ge \lVert P_C\rVert_{1\to1}$ | **Upper bound** when every decaying eigenvalue cluster is semisimple; `inf` (no claim) otherwise. |
| `mixing_time_predictor` | $\ln(\sqrt{K_{\max}}/\epsilon)/\Delta$ | **Predictor**, no bound in either direction. Deprecated alias: `mixing_time_upper`. |

- **Lower bound.** A pure initial state that maximises
  $\lvert\langle\psi|A|\psi\rangle\rvert$ for an eigen-observable $A$ of the
  slowest mode stays at least $e^{-\Delta t}$ away from its stationary limit, in
  trace norm, for all $t$. This covers complex, degenerate and defective slowest
  modes. One dephasing qubit attains the bound exactly.
- **Numerical upper bound.** $P_C$ are the spectral projectors of the decaying
  eigenvalue clusters. A simple eigenvalue is weighted with Zhou's per-mode
  factor $W_j = C_j = \lVert\rho_j\rVert_1 \lVert\sigma_j\rVert_{\text{op}}$,
  the induced trace norm of its rank-one projector. A repeated eigenvalue is
  weighted with $W_C = \sqrt{d}\,\lVert P_C\rVert_2$, where
  $\lVert P_C\rVert_2 = \sqrt{K_C}$ is D9's cluster-resolved factor, so the
  bound is basis invariant there. With $\eta = 10^3\,\epsilon_{\text{mach}}
  \lVert L\rVert_F$, each rate is relaxed by its first-order eigenvalue
  uncertainty $\eta\lVert P_C\rVert_2$, and a cluster's rate by a further
  $2\eta$ for the dynamics inside the cluster: its members may be distinct
  eigenvalues below the resolution, coupled by up to $\eta$. The bound
  is `inf` for a cluster the arithmetic reports as defective or unresolved, a
  non-finite factor, a relaxed rate that is not negative, a non-square
  dimension, a caller-supplied `petermann_factor`, and every unconverged record.
  At an exceptional point of a physical generator LAPACK usually splits the
  defective pair into two simple eigenvalues with very large factors. The
  bound is then finite and long (34.6 against a lower bound of 13.8 on a
  driven, damped qubit at $\epsilon = 10^{-3}$) and held for every state an
  adversarial search found, but it rests on that splitting: measured, not
  proven.
  The inequality is proven. The number is computed in floating point from
  LAPACK's eigendecomposition, allowing only for first-order eigenvalue error,
  so it is not an interval-arithmetic enclosure. That is why the field is
  called *numerical*: a proven bound, evaluated in floating point without an
  enclosure, with its premise checked at the arithmetic's resolution and `inf`
  when the check fails. Among D24's bound field names, "certified" is kept
  for interval enclosures.
- **Predictor.** It is in the family of Zhou's Eq. (16), but without the
  $N_{\text{mode}}$ prefactor and with one global gap and $K_{\max}$. It can be
  too early: two independent dephasing qubits (a normal generator,
  $K_{\max} = 1$) still have the product state $|{+}{+}\rangle$ at trace norm
  $\epsilon + \epsilon^2/2$ when the predicted time is reached, and three
  qubits at $1.5\,\epsilon$. In the trace-distance convention this happens from
  seven qubits on. It can also be too late: a fast mode with a large $K$ is
  weighted by the slowest rate, so the prediction can lie above the numerical
  upper bound.

$K_{\max}$ is D9's maximum: on a repeated eigenvalue each member reports the
squared norm of the cluster's spectral projector, so a normal generator gives
$K_{\max} = 1$ however degenerate its spectrum is.

## Say what it is — and what it is not

The module's `claim_status` is **`reference-verified-predictor-not-a-bound`**:

- The cited reference (Yi-Neng Zhou, *Universal Predictors for Mixing Time
  more than Liouvillian Gap*, arXiv:2601.06256) is independently verified.
- `mixing_time_predictor` is in the same family as Zhou's Eq. (16) but omits its
  $N_{\text{mode}}$ factor, uses the Petermann (Schatten-2) factor instead of
  Zhou's per-mode trace-norm factor $C_j$, and uses a global gap/$K_{\max}$.
  It is a predictor, not a bound. The superseded status
  `reference-verified-bound-coarser` read it as a coarser upper bound.

If you publish numbers from this module, quote the window
`[mixing_time_lower, mixing_time_upper_numerical]` as the bound, and the
predictor with its qualification. The proofs are in the `liouscope._zhou`
module docstring; the numerical behaviour is pinned by `tests/test_zhou.py`.
