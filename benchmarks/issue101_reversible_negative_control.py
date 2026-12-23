#!/usr/bin/env python3
"""Issue #101: a negative control for A10/F5 whose label is a theorem.

    python benchmarks/issue101_reversible_negative_control.py [n_systems]

The F5 calibration needs systems that certainly do *not* show phantom
relaxation. Design labels ("this system should be negative") are open to
argument; for generators with KMS detailed balance the label can be proven. Such
a generator is self-adjoint for the KMS inner product, hence

* diagonalisable with a real spectrum: no Jordan block, no exceptional point;
* contracting at the gap rate from the first instant, for every initial state:
  ``||rho_t - sigma||_KMS <= exp(-Delta t) ||rho_0 - sigma||_KMS``. There is no
  regime that relaxes more slowly than the gap says.

The script draws random generators with detailed balance (three levels, rotated
basis, so the steady state carries coherences), verifies both premises on every
draw, runs the full pipeline in three rate units and counts the F5 labels.

It is a measurement, not a gate: it changes no threshold and no verdict. The
preregistered study of issue #101 decides what follows from the count.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liouscope import build_liouvillian, diagnose
from liouscope.diagnostics.relaxation import _evolve
from liouscope.numerics.detailed_balance import (
    kms_chi_squared,
    kms_detailed_balance_defect,
)

RATE_UNITS = (0.1, 1.0, 10.0)
DIM = 3


def _unitary(rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(DIM, DIM)) + 1j * rng.normal(size=(DIM, DIM)))
    return np.asarray(q * (np.diag(r) / np.abs(np.diag(r))))


def reversible_generator(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Random detailed-balance generator: ``(L, sigma, rho_0)``."""
    rng = np.random.default_rng([101, seed])
    p = rng.dirichlet(np.full(DIM, 2.0))
    basis = _unitary(rng)
    jumps, rates = [], []
    for i in range(DIM):
        for j in range(i):
            k = rng.uniform(0.2, 1.5)
            for a, b in ((i, j), (j, i)):
                op = np.zeros((DIM, DIM), dtype=complex)
                op[a, b] = 1.0
                jumps.append(basis @ op @ basis.conj().T)
                rates.append(k * np.sqrt(p[a] / p[b]))
    start = _unitary(rng)
    rho0 = start @ np.diag(rng.dirichlet(np.ones(DIM))) @ start.conj().T
    generator = build_liouvillian(np.zeros((DIM, DIM)), jumps, rates)
    return generator, basis @ np.diag(p) @ basis.conj().T, rho0


def measure(seed: int) -> tuple[float, float, float, list[tuple[str, str, str]]]:
    """Premises and labels of one system: defect, envelope excess, max Petermann."""
    warnings.simplefilter("ignore")
    generator, sigma, rho0 = reversible_generator(seed)
    labels = []
    petermann = envelope = 0.0
    for c in RATE_UNITS:
        t = np.linspace(0.0, 6.0, 60) / c
        report = diagnose(c * generator, rho_initial=rho0, t_grid=t, bootstrap_B=20, seed=1)
        cls = report.classification
        labels.append((cls.a_class, cls.f_family, cls.verdict))
        petermann = max(petermann, report.nonnorm.petermann_max)
        chi = np.sqrt(kms_chi_squared(_evolve(c * generator, rho0, t), sigma))
        envelope = max(envelope, float(np.max(chi * np.exp(report.spectral.gap * t)) / chi[0]))
    return kms_detailed_balance_defect(generator, sigma), envelope - 1.0, petermann, labels


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(measure, range(n)))
    print(f"{n} random three-level generators with KMS detailed balance")
    print(f"premise 1  largest detailed-balance defect      {max(r[0] for r in results):.1e}")
    print(f"premise 2  largest excess over the gap envelope {max(r[1] for r in results):.1e}")
    print(f"           largest Petermann factor             {max(r[2] for r in results):.2f}")
    for index, c in enumerate(RATE_UNITS):
        count = Counter(r[3][index] for r in results)
        fired = sum(v for (_, family, _), v in count.items() if family == "F5")
        print(f"rate unit c = {c:<5} F5 on {fired:3d}/{n}   " + ", ".join(
            f"{a}/{f} {verdict}: {v}" for (a, f, verdict), v in count.most_common()
        ))
    changed = sum(len({label[:2] for label in r[3]}) > 1 for r in results)
    print(f"class depends on the rate unit in {changed}/{n} systems")


if __name__ == "__main__":
    main()
