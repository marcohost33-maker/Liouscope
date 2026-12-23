#!/usr/bin/env python3
"""Issue #101: control family N6, a negative control for A10/F5 with a proven label.

``claim_status: pending`` (KANON ``RESEARCH-LIOUSCOPE``).

    python benchmarks/issue101_reversible_negative_control.py [n_systems]

The F5 calibration needs systems that certainly do *not* show phantom
relaxation. Design labels ("this system should be negative") are open to
argument; for generators with KMS detailed balance the label can be proven. Such
a generator is self-adjoint for the KMS inner product, hence

* diagonalisable with a real spectrum: no Jordan block, no exceptional point;
* contracting at the gap rate from the first instant, for every initial state:
  ``||rho_t - sigma||_KMS <= exp(-Delta t) ||rho_0 - sigma||_KMS``. There is no
  regime that relaxes more slowly than the gap says.

The theorem is a statement in the KMS norm. In trace distance it leaves a
prefactor, ``D(t) <= exp(-Delta t) ||rho_0 - sigma||_KMS / 2``, so there a delay
of up to ``ln(1 / lambda_min(sigma)) / (2 Delta)`` is not excluded by it. The
script therefore also *measures* the trace distance against the gap envelope.

The draws are random generators with detailed balance (three and four levels in
alternation, rotated basis, so the steady state carries coherences). Both
premises are verified on every draw, then the full pipeline runs in seven rate
units and the F5 labels are counted. The reported KMS gap D2b is compared with the
gap D1 as well: ``D2b = D1`` implies premise 2 for any generator.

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


def calibration_indices(n: int) -> list[int]:
    return [2 * k for k in range(n)]


@dataclass(frozen=True)
class Measurement:
    index: int
    defect: float  # premise 1: relative KMS detailed-balance defect
    kms_ratio: float  # premise 2: largest KMS norm / gap envelope for t > 0, at most 1
    trace_ratio: float  # the same for the trace distance; measured, not proven
    gap_mismatch: float  # largest |D2b / D1 - 1| over the rate factors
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
