# LiouScope

**Multi-Diagnostic Relaxation Analysis for Open Quantum Lattice Systems**

[![CI](https://github.com/marcohost33-maker/Liouscope/actions/workflows/ci.yml/badge.svg)](https://github.com/marcohost33-maker/Liouscope/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](pyproject.toml)
[![PyPI](https://img.shields.io/pypi/v/liouscope)](https://pypi.org/project/liouscope/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21246109.svg)](https://doi.org/10.5281/zenodo.21246109)
[![Citation metadata](https://img.shields.io/badge/citation-CITATION.cff-green)](CITATION.cff)
[![fair-software.eu](https://img.shields.io/badge/fair--software.eu-%E2%97%8F%20%20%E2%97%8F%20%20%E2%97%8F%20%20%E2%97%8F%20%20%E2%97%8B-yellow)](https://fair-software.eu)

LiouScope is a research framework for **time-homogeneous Markovian open quantum systems** described by
Gorini-Kossakowski-Sudarshan-Lindblad (GKSL) generators. It quantifies *when and why the Liouvillian gap
fails as a relaxation-time predictor* and replaces single-number "decay rate" reporting with a layered
diagnostic that surfaces the underlying mechanism.

The library implements the diagnostic schema `D1-D24-Übersicht-v3` and a
**twelve-class mechanism taxonomy A1-A12** (`TAXONOMY_VERSION = "A1-A12-v3.1"`).
**Code-backed today: D1-D20** (the peer-review submission set, plus sub-diagnostics
D2b/D7b/D11b) **and D24** (the opt-in Zhou mixing-time predictor). D21-D23 are
schema-defined post-submission slots that are not yet implemented in this
repository — the layer table below reflects what the code actually computes.

> **Status:** Research / pre-clinical. Not for diagnostic or operational use on production
> hardware. Released `v0.5.0` remains immutable and citable; the default branch reports
> `0.6.0.dev0` from `src/liouscope/_version.py`. See [`CHANGELOG.md`](CHANGELOG.md),
> [`docs/DEVELOPMENT_MIGRATION_0.6.0.dev0.md`](docs/DEVELOPMENT_MIGRATION_0.6.0.dev0.md), and
> [`src/liouscope/MANIFEST_SCHEMA.json`](src/liouscope/MANIFEST_SCHEMA.json).

---

## Why LiouScope

For an open quantum lattice the Liouvillian gap (the smallest non-zero real part of the spectrum of the
GKSL generator) is the textbook proxy for relaxation. In practice the gap is often a poor predictor —
non-normality, anomalous Mpemba effects, transient blow-up, classical sub-radiance, and other mechanisms
distort the relationship between gap and observed relaxation by orders of magnitude.

LiouScope addresses this with three deliberate choices:

1. **No single number.** Every analysis returns a structured `DiagnosticReport` with the code-backed
   diagnostic set grouped by physical concept, not a scalar.
2. **Explicit uncertainty.** Parametric-bootstrap CIs, GLS with AR(1) residuals, AICc model selection, and a
   parametric-bootstrap pipeline are first-class — not optional add-ons. Each run reports which interval
   estimator it computed (`relaxation.interval_method`): bias-corrected `"BC"` on the default grid,
   `"BCa-delete1"` only on short grids (issue #116).
3. **Auditable manifests.** Each run produces a SHA-256-stable JSON manifest (`MANIFEST_SCHEMA v1.5.0`)
   that captures the seed, framework/schema/taxonomy versions, Python/NumPy/SciPy versions,
   platform, solver path, quality label and a run-invariant `input_hash`. Structured ensemble
   evidence, when supplied, is bound into that hash by its canonical digest.

---

## Quick start

```bash
pip install -e .                # editable install from this repository
pytest -q                       # full test suite, target: all green
python examples/quickstart.py   # dephased-qubit demo with QuTiP cross-check
```

```python
import numpy as np
import liouscope as lp

# Dephased qubit: H = (1/2) sigma_x, jump = sigma_z, gamma = 0.3
sx = np.array([[0, 1], [1, 0]], dtype=complex)
sz = np.array([[1, 0], [0, -1]], dtype=complex)
L  = lp.build_liouvillian(0.5 * sx, jump_ops=[sz], rates=[0.3])

plus  = np.array([1, 1], dtype=complex) / np.sqrt(2)
rho_0 = np.outer(plus, plus.conj())

report = lp.diagnose(L, rho_initial=rho_0, bootstrap_B=100, seed=42)

# A-class mechanism + 95% bootstrap CI on the fitted relaxation rate
print(report.classification.a_class)         # one of "A1".."A12"
print(report.relaxation.beta_D, "in",
      report.relaxation.bca_ci_beta)         # (lo, hi)
print(report.relaxation.interval_method)     # "BC" here: the estimator behind that CI

# Every mechanism hypothesis that fired -- not just the dominant one
for h in report.classification.triggered_hypotheses:
    print(h["rule_id"], h["a_class"], h["f_family"], h["shadowed"])
```

`a_class` is one dominant label chosen by a priority chain, so a system showing
several mechanisms at once would otherwise report only the highest-priority one.
`triggered_hypotheses` (issue #102) lists **every** rung that fired, in decision
order:

| key | meaning |
|---|---|
| `rule_id` | stable identifier of the decision rule, e.g. `F4_MPEMBA` |
| `a_class` / `f_family` | the class and family that rung would assign |
| `shadowed` | `True` when priority suppressed a **different** mechanism |

`shadowed` keys on the (class, family) pair, not on position: several rules can
reach the same conclusion (the strong and the residual A1 rung, for instance),
and that is corroboration rather than a suppressed mechanism.

The tuple is **rule-level**, so one suppressed mechanism can appear in more than
one entry — `A1` via both its rungs, `A10/F5` via the pseudospectral and the M3a
rung. Counting entries therefore overcounts conflicts. Count distinct pairs:

```python
tri = report.classification.triggered_hypotheses
suppressed = {(h["a_class"], h["f_family"]) for h in tri if h["shadowed"]}
len(suppressed)          # how many mechanisms priority actually suppressed
```

Read the whole tuple when you want every supporting rule rather than the
mechanism count.

It is **report-only**: no verdict, class, family or confidence consumes it.
Letting it drive decisions is deferred to the preregistered calibration study
in issue #102. The field is additive and defaults to `()`, so results
serialised by older versions stay valid.

`hypothesis_matrix` (issue #102) goes one step further and reports **every**
hypothesis of the taxonomy — including the ones that did *not* fire and the
schema-reserved A6/A7/A9 — each with its supporting measurements,
counterevidence, missing required evidence, an explicit fail-closed
`claim_floor` (`RESERVED`/`UNEVALUABLE` → `UNDEFINED`, `NOT_SUPPORTED` →
`NOT_EXCLUDED`, `SUPPORTED` → the verdict it would receive as winner) and its
ordinal `support_score` — which is a number **only for `SUPPORTED` entries**
and `None` otherwise: the score answers "what grade would this class get as
the winner", so attaching it to a failed or unevaluable rung would print a
confirmation-grade number beside that rung's own counterevidence. Decision
ladder and matrix are derived from the same
declarative rung spec, so the audit surface cannot drift from the decision;
the matrix is report-only. See
`docs/explanation/layers-and-taxonomy.md` for the full vocabulary.

The same example with a 1D lattice geometry:

```python
from liouscope.core import (
    boundary_dephasing_jumps,
    heisenberg_xxz_hamiltonian,
    one_d_chain,
)

lattice = one_d_chain(n=3)                                # 3 qubits, open boundary
H       = heisenberg_xxz_hamiltonian(lattice, J=1.0, Delta=0.5)
jumps   = boundary_dephasing_jumps(lattice.n_sites)
L       = lp.build_liouvillian(H, jumps, rates=[0.25] * len(jumps))
report  = lp.diagnose(L, bootstrap_B=50, seed=42)
```

---

## Diagnostic layers (D1-D24)

The table below is the **code-backed** numbering (module docstrings and
`StabilityReport` keys are the source of truth). D21-D23 are defined in the
Drive-side canon schema (`D1-D24-Übersicht-v3`) but are **not yet implemented
in this repository**; D24 ships as an opt-in module.

| Layer | IDs | What it measures | Key modules |
|---|---|---|---|
| **S — Spectral** | D1-D4 (+D2b) | gap, GNS-symmetrised gap, KMS gap, oscillating-mode gap, spectral spread | `diagnostics/spectral.py` |
| **R — Relaxation** | D5-D7 (+D7b) | von-Neumann entropy, relative entropy, Uhlmann fidelity, entanglement asymmetry | `diagnostics/relaxation.py` |
| **N — Non-normality** | D8-D13 (+D8b, D10b, D11b) | Henrici departure (+ dimensionless `henrici_relative`), Petermann factors, Kreiss grid lower bound (+ scale-relative `kreiss_scaled`), Bohr-AP, resolvent peak/FWHM, pseudospectral radius (+ scale-relative radius & abscissa) | `diagnostics/nonnormality.py`, `diagnostics/resolvent.py` |
| **T — Transient** | D14-D15 | sup-norm transient amplification, numerical-abscissa ratio | `diagnostics/transient.py` |
| **C — Classification** | D16-D20 | LEP proximity, gap-rate consistency, initial-state sensitivity, Mpemba overlap/scaling; A1-A12 mechanism classifier on top | `diagnostics/lep.py`, `diagnostics/mpemba.py`, `diagnostics/classification.py` |
| **U/G — Uncertainty & Governance** | U0-U2, D24 | bootstrap CIs (BC / BCa-delete1, estimator reported per run), AICc model selection M0..M3b, GLS+AR(1); manifest export; Zhou mixing-time predictor (opt-in, frozen) | `fitting/`, `diagnostics/uncertainty.py`, `io/manifest.py`, `_zhou.py` |

The Zhou predictor (D24) is opt-in and lives in `liouscope._zhou`; see CHANGELOG.
Its `claim_status` is **reference-verified-predictor-not-a-bound** — the cited
reference (Yi-Neng Zhou, "Universal Predictors for Mixing Time more than
Liouvillian Gap", arXiv:2601.06256, v3 2026-05-20) was independently verified
(re-audit 2026-06-04). Mixing times are measured in the trace norm
`||rho(t) - rho_inf||_1`, twice the trace distance, towards each initial
state's own stationary limit `rho_inf`. With several stationary states, as in
pure dephasing, this is not mixing towards one fixed state. `mixing_time_lower =
ln(1/eps)/gap` is a proven lower bound for every GKSL generator.
`mixing_time_upper_numerical` is a proven upper bound built from the
spectral projectors of the decaying modes (Zhou's trace-norm factor `C_j` for
a simple eigenvalue, D9's projector norm for a repeated one), evaluated in
floating point without an interval enclosure, and `inf` when a decaying
eigenvalue cluster is not semisimple at the arithmetic's resolution.
`stationary_unique` says whether the stationary state is unique. `mixing_time_predictor =
ln(sqrt(K_max)/eps)/gap` (formerly `mixing_time_upper`, now a deprecated
alias that warns) is in the
family of Zhou's Eq.(16) but omits its `N_mode` factor and uses the Petermann
(Schatten-2) factor with a global gap/K_max: it is a predictor and no bound —
two independent dephasing qubits already mix later. See the `liouscope._zhou`
module docstring for the proofs and `CLAIM_STATUS`.

---

## Geometries, models, dissipator families

| Concept | Implementations |
|---|---|
| Lattices | 1D chain, 2D square, honeycomb, triangular |
| Hamiltonians | Ising, XY, Heisenberg-XXZ, Bose-Hubbard |
| Dissipator families | bulk, boundary, engineered (5 validation systems V1-V5) |
| Sparse utilities | Low-level ARPACK shift-invert helpers via `liouscope.sparse`; not yet wired into `diagnose()` |

V1-V5 validation systems are exposed as library functions in `liouscope.examples`; see
[`examples/`](examples) for runnable demonstrations.

---

## Project structure

```
src/liouscope/
  core/             Hamiltonians, jump operators, lattices, Lindblad superoperators
  diagnostics/      Six layers (spectral, nonnormality, relaxation, transient,
                    uncertainty, classification, mpemba, lep, resolvent)
  fitting/          GLS+AR(1), BC/BCa bootstrap intervals, AICc model selection,
                    opt-in exclusion certificates for relaxation curves
  io/               Run-manifest export, seed control
  sparse/           Low-level ARPACK shift-invert helpers (not yet wired into diagnose())
  _zhou.py          Zhou universal mixing-time predictor (opt-in, D24)
benchmarks/         Heisenberg scaling, paper-reproduction harness
examples/           quickstart.py, jc_ep_sweep.py, qutrit_v1.py
figures/            Fig1..Fig3 paper plot pipeline
tests/              anchors, numerics, sparse, classification, fitting, V1-V5 reference
```

The repo follows the **src/-layout** convention; install editable with `pip install -e .` and
imports resolve from `src/liouscope/...`.

---

## Reproducibility and provenance

LiouScope is built for paper-grade reproducibility:

- **Seeded everywhere.** `liouscope.io.seed.seed_everything()` pins Python `random`, NumPy's
  global state, `PYTHONHASHSEED`, and returns a dedicated `np.random.Generator` for all
  subsequent draws (see [`tests/conftest.py`](tests/conftest.py)). SciPy draws through NumPy;
  BLAS threading is *not* controlled — bit-exactness across BLAS builds is out of scope.
- **Run manifests are SHA-256 stable.** Every diagnostic run can emit a JSON manifest
  (`io.dump_manifest(report, path)`) validated against
  [`MANIFEST_SCHEMA.json`](src/liouscope/MANIFEST_SCHEMA.json) (schema v1.5.0) via
  `io.validate_manifest(payload)`. The validator uses a cached
  `jsonschema.Draft202012Validator` when [`jsonschema`](https://python-jsonschema.readthedocs.io/)
  is installed, and falls back to a built-in subset check otherwise. **Two runs with the same
  seed and inputs produce manifests that are byte-identical except for the recorded wall-clock
  `timestamp`** — the `run_id` and `input_hash` fields are run-invariant (derived purely from
  inputs, seed and framework version, never from the clock). For *fully* byte-identical
  manifests (timestamp included), set the reproducible-builds standard env var
  `SOURCE_DATE_EPOCH` to a fixed Unix timestamp; the manifest writer then uses it instead of the
  wall clock. Both properties are gated by tests in `tests/test_manifest.py`
  (`test_manifests_byte_identical_modulo_timestamp`,
  `test_manifests_byte_identical_with_source_date_epoch`).
- **Anchor tests.** `tests/test_anchors.py` locks the numerical anchors that paper figures depend on;
  changes to physics code that move these values are caught in CI.
- **Zero-mode conditioning evidence (audit only).** Every spectral run attaches
  `SpectralResult.zero_mode_conditioning`. For a **multi-mode** zero cluster the headline quantity
  is the reciprocal **2-norm spectral-projector condition** `1 / ||P||_2`, computed from a
  reordered complex Schur form plus a Sylvester solve; LAPACK `xTRSEN.S` is not treated as the
  exact value because it is a Frobenius-norm lower bound. A simple zero mode keeps the direct
  `|y^H x|` scalar condition and the corresponding first-order
  forward-error estimates. For a multi-mode zero cluster it deliberately returns
  `verdict="CLUSTER_ONLY"` and withholds those scalar estimates: a defective multiple eigenvalue
  has no basis-independent scalar first-order condition number, and numerical proximity cannot
  safely distinguish a Jordan block from a genuinely split pair. The report still carries the
  cluster condition, residuals, separation and trace-preservation defect. Before a multi-mode
  projector is reported, the independent Schur spectrum must match the spectrum carried by the
  report mode-for-mode inside the existing round-off agreement band, or -- where that strict
  pairing fails -- to the arithmetic's own resolution (issue #183); otherwise the audit returns
  `UNAVAILABLE` rather than conditioning a numerically different cluster. Which modes form the
  conditioned group is closed under the arithmetic's own resolution (issue #183): two eigenvalues
  whose midpoint lies in the pseudospectrum at one unit of round-off,
  `sigma_min(L - m I) <= eps * ||L||_F`, are kept together, so a defective pair that round-off
  splits differently in different bases is conditioned whole in all of them; that test is bounded
  by a fixed SVD budget and ends as `UNAVAILABLE` rather than running long on a pathologically
  non-normal operator. **Nothing reads this
  audit** — no filter, gap, certificate, diagnostic or tier — and it is not a detector for stiff
  eigensolver failure (issues #117/#168). The public entry point is
  `liouscope.numerics.zero_mode_conditioning(L, zero_tolerance=..., eigenvalues=...)`. Called
  **without** `zero_tolerance` it returns `verdict="ABSTAIN"`: no cutoff means no zero set, so it
  reports only the smallest eigenvalue, its magnitude and the trace defect and never `BENIGN`
  (the spectral layer always passes its certified cutoff and is unaffected).
  `compute_spectral_layer(..., conditioning_audit=False)` switches the extra work off with no
  other effect on the result.
- **Paper-figure pipeline.** `figures/generate_all.py` regenerates Fig 1-3 deterministically.
- **Relaxation trajectories: dense `expm` or exponential action, recorded.** For `d >= 8`
  the relaxation layer propagates `exp(tL) rho0` with the Al-Mohy & Higham exponential action
  (`scipy.sparse.linalg.expm_multiply`) whenever its exact cost bound is within budget and below
  the dense estimate, instead of materialising `expm(L t)`; stiff generators stay on the dense
  path, and smaller systems (every anchor fixture) keep the historical dense formula
  bit-for-bit. The choice is a deterministic function of the generator and the time grid,
  never of timings, and
  `RelaxationResult.trajectory_backend` records it together with the measured trace error,
  Hermiticity defect and minimum eigenvalue along the trajectory (audit values, no silent
  repair). The action path never touches global random state. Unrepresentable propagation
  fails closed with `UnrepresentableTrajectoryError`.

---

## How to cite

Please cite via the [`CITATION.cff`](CITATION.cff) file. GitHub's "Cite this repository" widget reads
it automatically. The preferred citation is the methods paper:

> Coworker Research (2026). *Beyond the Liouvillian Gap: Multi-Diagnostic Relaxation Analysis for
> Open Quantum Lattice Systems.* Preprint.

If you cite the software directly, please include the version (`liouscope.__version__`) and the
TAXONOMY_VERSION (`A1-A12-v3.1`) so the mechanism labels are unambiguous.

---

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the contribution workflow. In short: open an issue
first for non-trivial changes, run `pytest -q` locally, keep diagnostic IDs and taxonomy version
constants stable. Security-relevant findings → [`SECURITY.md`](SECURITY.md).

This project follows the SemVer convention and uses the
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) format.

**Getting help.** Questions, bug reports and feature requests all go through
[GitHub issues](https://github.com/marcohost33-maker/Liouscope/issues) — use the
bug-report / feature-request templates where they fit, or a blank issue for
usage questions. There is no separate mailing list or chat channel. Maintainer
decisions (releases, taxonomy/schema versioning, anchor changes) are made by the
repository owner; substantial methodology changes are documented in
`CHANGELOG.md` and, where architectural, as ADRs under `docs/adr/`.

---

## License

Apache-2.0 — see [`LICENSE`](LICENSE). © Coworker Research / Coworkerz.

---

## Status disclaimer

LiouScope is a **research framework**. It does not constitute a medical device, a diagnostic tool,
a clinical decision aid, or an instrument fit for safety-of-life applications. Numerical results
require physics-domain interpretation; no claim of universality is made beyond the regimes
covered by the V1-V5 validation systems.

Two honesty notes on the classifier surface (tracked in issues #101/#102):
`classification.support_score` (and its legacy alias `confidence`) is a
deterministic **ordinal heuristic**,
not a calibrated probability; and the A10/F5 (phantom-relaxation) verdict
path is **not yet invariant under a change of rate units** — the
scale-relative successor diagnostics (`henrici_relative`, `kreiss_scaled`,
`pseudospectral_radius_rel`, `pseudospectral_abscissa_rel`) are computed on
every run with `claim_status: pending` but are advisory-only until the
preregistered calibration study and independent physics review complete.
See `docs/explanation/layers-and-taxonomy.md` for details.
