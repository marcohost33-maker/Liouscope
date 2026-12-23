#!/usr/bin/env python3
"""Issue #101: control family N6, a negative control for A10/F5 with a proven label.

``claim_status: pending`` (KANON ``RESEARCH-LIOUSCOPE``).

    python benchmarks/issue101_reversible_negative_control.py [n_systems]

The F5 calibration needs systems that certainly do *not* show phantom
relaxation. Design labels ("this system should be negative") are open to
argument; for KMS symmetric generators part of the label can be proven. Such
a generator is self-adjoint for the KMS inner product, hence

* diagonalisable with a real spectrum: no Jordan block, no exceptional point;
* contracting at the gap rate from the first instant, for every initial state:
  ``||rho_t - sigma||_KMS <= exp(-Delta t) ||rho_0 - sigma||_KMS``. There is no
  regime that relaxes more slowly than the gap says.

The theorem is a statement in the KMS norm. In trace distance it leaves a
prefactor: ``D(t) <= C exp(-Delta t) D(0)`` with ``ln C <= ln(1 / (2 lambda_min)) / 2``,
``lambda_min`` the smallest population of the steady state. KMS symmetry alone is
therefore NOT enough for a negative label: a biased hopping chain is KMS symmetric
too, its ``lambda_min`` shrinks exponentially with the length, and its trace distance
lags behind the gap by a time that grows with the length. N6 is negative because it
is small and its populations are of order one. The script reports both numbers, the
proven bound on the lag and the largest lag found over many initial states.

The draws are random generators with detailed balance (three and four levels in
alternation, no Hamiltonian, rotated basis, so the steady state carries coherences).
Both premises are verified on every draw, then the full pipeline runs in seven rate
units and the F5 labels are counted. The reported KMS gap D2b is compared with the
gap D1 as well: ``D2b = D1`` implies premise 2 for any generator with a unique steady
state. For the reason above it is no substitute for the lag, and no veto against F5.

Split: every system has an index and its own random stream. Even indices are the
calibration split. Odd indices are the holdout split, which the preregistration
allows to be evaluated once, after the rule is frozen. This script has no option
that evaluates them. See ``docs/explanation/f5-reversible-control-family.md``.

It is a measurement, not a gate: it changes no threshold and no verdict.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import hashlib
import json
import sys
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
import scipy.linalg as sla

from liouscope import build_liouvillian, diagnose
from liouscope.diagnostics.relaxation import _evolve, trace_distance
from liouscope.numerics.detailed_balance import (
    kms_chi_squared,
    kms_detailed_balance_defect,
)

FAMILY = "N6"
FAMILY_SEED = 101
RATE_FACTORS = (1.0e-3, 1.0e-2, 1.0e-1, 1.0, 1.0e1, 1.0e2, 1.0e3)
REFERENCE_GRID = (0.0, 10.0, 80)


def _unitary(rng: np.random.Generator, d: int) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)))
    return np.asarray(q * (np.diag(r) / np.abs(np.diag(r))))


def reversible_generator(index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """System ``index`` of family N6 at unit rate factor: ``(L, sigma, rho_0)``."""
    tag = int.from_bytes(hashlib.sha256(FAMILY.encode()).digest()[:4], "big")
    rng = np.random.default_rng([FAMILY_SEED, tag, index])
    d = 3 + (index // 2) % 2
    p = rng.dirichlet(np.full(d, 2.0))
    basis = _unitary(rng, d)
    jumps, rates = [], []
    for i in range(d):
        for j in range(i):
            k = rng.uniform(0.2, 1.5)
            for a, b in ((i, j), (j, i)):
                op = np.zeros((d, d), dtype=complex)
                op[a, b] = 1.0
                jumps.append(basis @ op @ basis.conj().T)
                rates.append(k * np.sqrt(p[a] / p[b]))
    start = _unitary(rng, d)
    rho0 = start @ np.diag(rng.dirichlet(np.ones(d))) @ start.conj().T
    generator = build_liouvillian(np.zeros((d, d)), jumps, rates)
    return generator, basis @ np.diag(p) @ basis.conj().T, rho0


def proven_lag_bound(sigma: np.ndarray) -> float:
    """Largest lag that KMS symmetry leaves open, in units of the inverse gap.

    ``D(t) <= ||rho_t - sigma||_KMS / 2``, the KMS norm contracts at the gap rate, and
    ``||X||_KMS <= lambda_min^{-1/2} ||X||_2 <= lambda_min^{-1/2} ||X||_1 / sqrt(2)`` for
    traceless Hermitian ``X``. Valid only if the generator is KMS normal.
    """
    return max(0.0, 0.5 * float(-np.log(2.0 * np.linalg.eigvalsh(sigma)[0])))


def initial_states(sigma: np.ndarray, n_random: int = 40) -> np.ndarray:
    """Pure states as rows: basis states, eigenstates of ``sigma``, random states."""
    d = sigma.shape[0]
    rng = np.random.default_rng([FAMILY_SEED, d])
    psi = rng.normal(size=(n_random, d)) + 1j * rng.normal(size=(n_random, d))
    psi /= np.linalg.norm(psi, axis=1, keepdims=True)
    return np.concatenate([np.eye(d), np.linalg.eigh(sigma)[1].T, psi])


def largest_lag(
    generator: np.ndarray, sigma: np.ndarray, gap: float, psi: np.ndarray | None = None
) -> float:
    """Largest lag of the trace distance behind its gap envelope that was FOUND.

    ``max over rho_0 and t of ln(D(t) / D(0)) + gap * t``, i.e. the delay in units of
    ``1 / gap``; 0 if the envelope is never exceeded. The search runs over the pure
    states ``psi`` (rows; default :func:`initial_states`), so this is a lower bound on
    the true maximum. ``gap * t`` ends at 15, where the envelope is still far above
    rounding. With several steady states, pass each start's own limit as ``sigma[k]``.
    """
    d = sigma.shape[-1]
    psi = initial_states(sigma) if psi is None else psi
    deviation = psi[:, :, None] * psi[:, None, :].conj() - sigma
    # Column stacking: vec(X)[i + d j] = X[i, j].
    columns = deviation.swapaxes(1, 2).reshape(-1, d * d).T
    step = sla.expm(generator * (0.1 / gap))

    def distances(vectors: np.ndarray) -> np.ndarray:
        x = vectors.T.reshape(-1, d, d)  # transposed, which leaves the eigenvalues alone
        out: np.ndarray = 0.5 * np.abs(np.linalg.eigvalsh(x)).sum(axis=1)
        return out

    start, lag = distances(columns), 0.0
    for k in range(1, 151):
        columns = step @ columns
        lag = max(lag, float(np.log((distances(columns) / start).max())) + 0.1 * k)
    return lag


def calibration_indices(n: int) -> list[int]:
    return [2 * k for k in range(n)]


@dataclass(frozen=True)
class Measurement:
    index: int
    defect: float  # premise 1: relative KMS detailed-balance defect
    kms_ratio: float  # premise 2: largest KMS norm / gap envelope for t > 0, at most 1
    trace_ratio: float  # the same for the trace distance; measured, not proven
    gap_mismatch: float  # largest |D2b / D1 - 1| over the rate factors
    lag: float  # largest lag found over many initial states, in units of 1 / D1
    lag_bound: float  # largest lag the theorem leaves open, same units
    labels: tuple[tuple[str, str, str], ...]  # (class, family, verdict) per rate factor


def measure(index: int) -> Measurement:
    warnings.simplefilter("ignore")
    generator, sigma, rho0 = reversible_generator(index)
    t_ref = np.linspace(*REFERENCE_GRID)
    labels = []
    gap = float("nan")
    mismatch = 0.0
    for c in RATE_FACTORS:
        report = diagnose(
            c * generator, rho_initial=rho0, t_grid=t_ref / c, bootstrap_B=20, seed=1
        )
        cls = report.classification
        labels.append((cls.a_class, cls.f_family, cls.verdict))
        mismatch = max(mismatch, abs(report.spectral.kms_gap / report.spectral.gap - 1.0))
        if c == 1.0:
            gap = report.spectral.gap
    # Compare only while the deviation is far above the propagation error.
    states = _evolve(generator, rho0, t_ref)
    envelope = np.exp(-gap * t_ref)
    seen = (envelope > 1.0e-6) & (t_ref > 0.0)
    kms = np.sqrt(kms_chi_squared(states, sigma))
    trace = np.array([trace_distance(rho, sigma) for rho in states])
    return Measurement(
        index=index,
        defect=kms_detailed_balance_defect(generator, sigma),
        kms_ratio=float(np.max((kms / (kms[0] * envelope))[seen])),
        trace_ratio=float(np.max((trace / (trace[0] * envelope))[seen])),
        gap_mismatch=mismatch,
        lag=largest_lag(generator, sigma, gap),
        lag_bound=proven_lag_bound(sigma),
        labels=tuple(labels),
    )


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(measure, calibration_indices(n)))
    print(f"family {FAMILY}, calibration split, {n} generators with KMS detailed balance")
    print(f"premise 1  largest detailed-balance defect         {max(r.defect for r in results):.1e}")
    print(f"premise 2  largest KMS norm / gap envelope, t > 0  {max(r.kms_ratio for r in results):.6f}")
    print(f"measured   largest trace distance / gap envelope   {max(r.trace_ratio for r in results):.6f}")
    print(f"measured   largest |D2b / D1 - 1|, all factors     {max(r.gap_mismatch for r in results):.1e}")
    print(f"measured   largest lag found, units of 1 / D1      {max(r.lag for r in results):.3f}")
    print(f"proven     largest lag possible, units of 1 / D1   {max(r.lag_bound for r in results):.3f}")
    for column, c in enumerate(RATE_FACTORS):
        count = Counter(r.labels[column] for r in results)
        fired = sum(v for (_, family, _), v in count.items() if family == "F5")
        print(f"rate factor {c:<7g} F5 on {fired:3d}/{n}   " + ", ".join(
            f"{a}/{f} {verdict}: {v}" for (a, f, verdict), v in count.most_common()
        ))
    any_f5 = sum(any(f == "F5" for _, f, _ in r.labels) for r in results)
    stable = sum(len({(a, f) for a, f, _ in r.labels}) == 1 for r in results)
    print(f"F5 at any rate factor (criterion C2 allows none)  {any_f5}/{n}")
    print(f"class stable over all rate factors (criterion C1) {stable}/{n}")
    payload = json.dumps([[r.index, r.labels] for r in results], separators=(",", ":"))
    print(f"label digest {hashlib.sha256(payload.encode()).hexdigest()}")


if __name__ == "__main__":
    main()
