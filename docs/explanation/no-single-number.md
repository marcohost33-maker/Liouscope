# Why "no single number"

## The textbook picture

For a time-homogeneous GKSL generator $\mathcal{L}$, the **Liouvillian gap**

$$
\Delta = -\max\{\operatorname{Re}\lambda : \lambda \in \sigma(\mathcal{L}),\ \lambda \neq 0\}
$$

is the textbook relaxation-time proxy: asymptotically, deviations from the
steady state decay as $e^{-\Delta t}$, so $1/\Delta$ "is" the relaxation
time. This is exact in the long-time limit for the slowest mode — and it is
routinely wrong as a description of what an experiment or a simulation
actually observes.

## Why the gap misleads

Liouvillians are generically **non-normal**: their eigenvectors are not
orthogonal. Non-normality decouples the spectrum from finite-time behaviour
in several distinct ways, each of which LiouScope measures separately:

Transient amplification
: Even when every mode decays, $\|e^{\mathcal{L}t}\|$ can *grow* before it
  decays. The Kreiss constant (D10) gives a rigorous lower bound on that
  transient; the numerical-abscissa ratio (D15) and the sup-norm transient
  (D14) measure it directly.

Eigenvector condition / Petermann factors
: The excitation of a mode is weighted by how non-orthogonal its left and
  right eigenvectors are (D9). A large Petermann factor means a mode that is
  spectrally fast can still dominate the observed dynamics for a long time
  — the Mori–Shirai overlap amplification (family F1). A repeated eigenvalue
  has no per-mode factor: its eigenvectors are only defined up to a change of
  basis inside the eigenspace. Each member of such a cluster therefore reports
  the squared norm of the cluster's spectral projector, which is 1 for every
  normal operator. At an exceptional point (a defective eigenvalue) the factor
  diverges, and that divergence is reported unchanged.

Pseudospectra
: For non-normal operators, eigenvalues are unstable under perturbation: the
  $\epsilon$-pseudospectrum can reach far beyond the spectrum (D13, resolvent
  peak D11/D12). Physical response is governed by the resolvent, not by
  eigenvalue positions alone.

Mechanism-specific failures
: Symmetrised-gap corrections (F3), the Liouvillian skin effect (F2),
  anomalous Mpemba ordering of initial states (F4) and phantom relaxation
  (F5) each break the gap–relaxation link in a *qualitatively different*
  way. A single number cannot tell you which one you are looking at — and
  the appropriate correction differs per mechanism.

The discrepancies are not small: gap-based predictions can be off by orders
of magnitude in lattice systems of very modest size.

## The design consequence

Because there are *many* distinct failure modes, LiouScope's API refuses to
collapse them:

1. **A structured report, not a rate.** `diagnose()` returns a
   `DiagnosticReport` whose layers (spectral, non-normality, relaxation,
   transient, classification, uncertainty) can disagree with each other —
   and that disagreement *is* the finding. There is deliberately no
   `decay_rate` attribute, and the project treats adding one as an
   API-design regression ("Don't introduce a single-decay-rate surface").

2. **Explicit uncertainty.** Fitted quantities carry parametric-bootstrap
   intervals, AICc model selection over a model hierarchy, and GLS with AR(1)
   residuals. A rate without an interval and a model-selection trace is not
   reported. The interval is named for what was computed, not for what was
   intended (`relaxation.interval_method`, issue #116):
   - **BC** (bias-corrected, acceleration `a = 0`) on the default 80-point grid.
   - **BCa-delete1** on grids of at most 60 points. Its acceleration comes from
     a leave-one-out jackknife of a serially correlated series, an iid
     construction that is not calibrated for dependent data.
   - **unavailable** when no interval exists.

3. **Evidence-graded claims.** The classifier outputs a verdict vocabulary
   (`CONFIRMED` / `CANDIDATE` / `NOT_EXCLUDED` / `UNDEFINED`) instead of a
   boolean, and abstention is a first-class, *correct* outcome when the run
   cannot support a claim (see {doc}`layers-and-taxonomy`).

The one place a user might want a single number back — "how long until
mixed?" — is served by the opt-in D24 Zhou predictor, which answers with a
proven *bracket* $[t_{\text{lower}}, t_{\text{upper}}^{\text{cert}}]$ and a
Zhou-type predictor whose distance above $t_{\text{lower}}$,
$\ln\sqrt{K_{\max}}/\Delta$, is itself a non-normality diagnostic (see
{doc}`../how-to/zhou-mixing-time`).
