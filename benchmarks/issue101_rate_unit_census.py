#!/usr/bin/env python3
"""Issue #101 slice C, phase 0: rate-unit census of the classifier.

``claim_status: pending`` (KANON ``RESEARCH-LIOUSCOPE``).

A Liouvillian carries a rate dimension. A change of the rate unit, ``L -> cL``
with ``c > 0`` and every time ``t -> t / c``, is the same physics, so a
mechanism class must not depend on ``c``. This script measures how often it
does, on declared control families, with the thresholds as they are. It is the
baseline that the preregistered calibration study of issue #101 slice C has
to improve on (``docs/explanation/f5-calibration-preregistration.md``).

Nothing here is a gate, and nothing here selects a threshold. The script only
prints and stores measurements.

    python benchmarks/issue101_rate_unit_census.py
    python benchmarks/issue101_rate_unit_census.py --per-family 4 --json out.json

The metamorphic relation
------------------------
For each system the pipeline runs once per rate factor ``c`` on ``c * L`` with
the relaxation time grid ``t_ref / c``. With the grid rescaled, every
trajectory is the same curve in rescaled time, so a difference between two
rate factors comes from an estimator grid or a decision threshold that is
absolute in the rate, not from the relaxation fit seeing a different window.
``--default-grid`` runs the library default instead, which is what a caller gets
who passes no grid: ten relaxation times, or the absolute ``linspace(0, 10, 80)``
for a system without a resolved gap (N0 and N3).

Families
--------
Design labels follow the control list of the #101 re-audit addendum. They are
labels of the DESIGN, declared before any threshold is fitted, and they are
pending independent physics review like the rest of slice C.

N0  zero operator        nothing happens                        F5 negative
N1  detailed balance     thermal two-level system               F5 negative
N2  pure dephasing       conserved populations, normal          F5 negative
N3  coherent spectator   damped qubit + undamped qubit, gapless F5 negative
N4  driven damped        ordinary non-normal, gapped            F5 negative
N5  reset process        non-normal, d = 3, 5, 7                F5 negative
N6  reversible           KMS symmetric, d = 3, 4                F5 negative
P1  directional ladder   strongly non-normal d=4 ladder         F5 positive
P2  equal-rate cascade   defective mode at the gap, d = 3       pending
P3  skin-effect chain    biased hopping, d = 4, 6, 8            F5 positive

Lag
---
The labels claim something that can be measured: whether the trace distance runs
behind the spectral gap. For every gapped system the census reports the largest
``ln(D(t) / D(0)) + gap * t`` found over many pure initial states, a delay in
units of ``1 / gap`` that has no unit itself (:func:`relaxation_lag`), and the same
delay computed from the generator (:func:`operator_lag`). The first is a lower bound.
Both are evidence about the labels, and no decision rule reads them.

Split
-----
Every system has an index. Even indices are the calibration split and odd
indices are the holdout split. The holdout split is evaluated only with
``--split holdout``; the preregistration states when that is allowed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import warnings
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import numpy as np
import scipy
import scipy.linalg
from issue101_reversible_negative_control import (
    initial_states,
    largest_lag,
    reversible_generator,
)

import liouscope as ls

RATE_FACTORS: tuple[float, ...] = (1.0e-3, 1.0e-2, 1.0e-1, 1.0, 1.0e1, 1.0e2, 1.0e3)
REFERENCE_GRID: tuple[float, float, int] = (0.0, 10.0, 80)
BOOTSTRAP_B: int = 20
PIPELINE_SEED: int = 1
FAMILY_SEED: int = 101

# Decision keys of the F5 path as it is on main, then the scale-relative
# candidates of slice A. The census reports the relative range
# ``(max - min) / max`` of each key over the rate factors
# (:func:`relative_range`). A key that a threshold consumes as a pure number
# has to be invariant, i.e. show a range of 0. ``henrici_eta`` is a rate, so
# its range is that of the rate factors themselves, about 1: that is the
# defect issue #101 opened on, not a property of the census.
DECISION_KEYS: tuple[str, ...] = (
    "henrici_eta",
    "pseudospectral_reach_legacy",  # pseudospectral_radius / gap
    "henrici_relative",
    "kreiss_scaled",
    "pseudospectral_radius_rel",
    "pseudospectral_abscissa_rel",
)

_I2 = np.eye(2, dtype=complex)
_SM = np.array([[0, 1], [0, 0]], dtype=complex)
_SX = np.array([[0, 1], [1, 0]], dtype=complex)
_SZ = np.diag([1.0, -1.0]).astype(complex)


# A supplied steady-state reference has to be a fixed point of the generator:
# ``||L vec(rho)||_2 <= STATIONARITY_TOL * max(1, ||L||_2)``.
STATIONARITY_TOL: float = 1.0e-11


def stationarity_residual(L: np.ndarray, rho: np.ndarray) -> float:
    """``||L vec(rho)||_2 / max(1, ||L||_2)``: 0 for a stationary state."""
    return float(
        np.linalg.norm(L @ rho.reshape(-1, order="F"))
        / max(1.0, float(np.linalg.norm(L, 2)))
    )


@dataclass(frozen=True)
class CensusSystem:
    """One control system at unit rate factor.

    A supplied ``rho_steady`` is checked on construction: Hermitian, unit
    trace, positive semidefinite and stationary. A system whose reference is
    not a fixed point is refused. The first version of the N3 family passed
    the state after 300 time units as the reference, although the undamped
    qubit's coherences rotate for ever; the residual of that snapshot was
    0.75 (cross-family finding LIOU-20261121-B1).
    """

    family: str
    index: int
    L: np.ndarray
    rho_initial: np.ndarray
    rho_steady: np.ndarray | None
    f5_label: str  # the design label: "negative", "positive" or "pending"

    def __post_init__(self) -> None:
        rho = self.rho_steady
        if rho is None:
            return
        where = f"{self.family}[{self.index}]"
        if not np.allclose(rho, rho.conj().T, atol=1.0e-12):
            raise ValueError(f"{where}: steady-state reference is not Hermitian")
        if abs(np.trace(rho).real - 1.0) > 1.0e-12:
            raise ValueError(f"{where}: steady-state reference has trace != 1")
        if float(np.linalg.eigvalsh((rho + rho.conj().T) / 2).min()) < -1.0e-12:
            raise ValueError(f"{where}: steady-state reference is not positive")
        residual = stationarity_residual(self.L, rho)
        if not residual <= STATIONARITY_TOL:
            raise ValueError(
                f"{where}: steady-state reference is not stationary "
                f"(residual {residual:.3e} > {STATIONARITY_TOL:.1e})"
            )


def _rng(family: str, index: int) -> np.random.Generator:
    tag = int.from_bytes(hashlib.sha256(family.encode()).digest()[:4], "big")
    return np.random.default_rng([FAMILY_SEED, tag, index])


def _hermitian(rng: np.random.Generator, n: int) -> np.ndarray:
    a = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    return (a + a.conj().T) / 2


def _random_state(rng: np.random.Generator, n: int) -> np.ndarray:
    r = _hermitian(rng, n)
    rho = r @ r.conj().T
    return rho / np.trace(rho).real


def detailed_balance(index: int) -> CensusSystem:
    """N1: thermal two-level system at a drawn inverse temperature."""
    rng = _rng("N1", index)
    beta = float(rng.uniform(0.2, 3.0))
    omega = float(rng.uniform(0.5, 2.0))
    gamma = float(rng.uniform(0.2, 2.0))
    n_th = 1.0 / np.expm1(beta * omega)
    H = 0.5 * omega * _SZ
    L = ls.build_liouvillian(
        H, [_SM, _SM.conj().T], [gamma * (n_th + 1.0), gamma * n_th]
    )
    return CensusSystem("N1", index, L, _random_state(rng, 2), None, "negative")


def pure_dephasing(index: int) -> CensusSystem:
    """N2: dephasing with conserved populations (normal).

    The stationary manifold is degenerate, one zero mode per population. The
    gap above it, the slowest coherence decay, is resolved.
    """
    rng = _rng("N2", index)
    d = int(rng.integers(2, 5))
    energies = np.sort(rng.uniform(-1.0, 1.0, size=d))
    H = np.diag(energies).astype(complex)
    jump = np.diag(rng.normal(size=d)).astype(complex)
    L = ls.build_liouvillian(H, [jump], [float(rng.uniform(0.2, 2.0))])
    rho0 = _random_state(rng, d)
    # Populations are conserved, so the steady state depends on rho0: the
    # fully dephased rho0.
    return CensusSystem(
        "N2", index, L, rho0, np.diag(np.diag(rho0)).astype(complex), "negative"
    )


def time_averaged_spectator_state(
    h_b: np.ndarray, generator_a: np.ndarray, rho0: np.ndarray
) -> np.ndarray:
    """The stationary state ``rho0`` relaxes to ON TIME AVERAGE.

    Qubit A is damped and has one steady state ``rho_A``. Qubit B is closed:
    its populations in the eigenbasis of ``h_b`` are conserved and its
    coherences rotate without decaying. The trajectory therefore does not
    converge. Its time average does, to the projection of ``rho0`` onto the
    kernel of the generator:

        rho_A  (x)  sum_k P_k Tr_A(rho0) P_k,    P_k the eigenprojectors of h_b.

    This is a fixed point of the generator. It is the reference, not a claim
    that the trajectory reaches it.
    """
    # rho_A: the null vector of A's generator, as a density matrix.
    _, _, vh = np.linalg.svd(generator_a)
    rho_a = vh[-1].conj().reshape(2, 2, order="F")
    rho_a = rho_a / np.trace(rho_a)
    rho_a = (rho_a + rho_a.conj().T) / 2
    # Tr_A(rho0), dephased in the eigenbasis of h_b.
    rho_b = np.einsum("abac->bc", rho0.reshape(2, 2, 2, 2))
    _, vectors = np.linalg.eigh(h_b)
    rho_b_avg = np.zeros((2, 2), dtype=complex)
    for k in range(2):
        projector = np.outer(vectors[:, k], vectors[:, k].conj())
        rho_b_avg += projector @ rho_b @ projector
    rho = np.kron(rho_a, rho_b_avg)
    rho = (rho + rho.conj().T) / 2
    return rho / np.trace(rho).real


def coherent_spectator(index: int) -> CensusSystem:
    """N3: damped qubit A next to an undamped, coherently rotating qubit B.

    The operator is gapless: B's coherences are undamped. The steady-state
    reference is the time-averaged state of :func:`time_averaged_spectator_state`.
    """
    rng = _rng("N3", index)
    h_a, h_b = _hermitian(rng, 2), _hermitian(rng, 2)
    jump = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rate = abs(float(rng.normal())) + 0.1
    H = np.kron(h_a, _I2) + np.kron(_I2, h_b)
    L = ls.build_liouvillian(H, [np.kron(jump, _I2)], [rate])
    rho0 = _random_state(rng, 4)
    generator_a = ls.build_liouvillian(h_a, [jump], [rate])
    return CensusSystem(
        "N3", index, L, rho0,
        time_averaged_spectator_state(h_b, generator_a, rho0), "negative",
    )


def driven_damped(index: int) -> CensusSystem:
    """N4: resonantly driven, amplitude-damped qubit (gapped, non-normal)."""
    rng = _rng("N4", index)
    drive = float(rng.uniform(0.1, 3.0))
    gamma = float(rng.uniform(0.3, 2.0))
    L = ls.build_liouvillian(0.5 * drive * _SX, [_SM], [gamma])
    return CensusSystem("N4", index, L, _random_state(rng, 2), None, "negative")


def directional_ladder(index: int) -> CensusSystem:
    """P1: d=4 directional ladder, the F5 positive control of the anchor suite.

    ``index = 0`` is exactly the operator of
    ``tests/test_validation_systems/test_d17_gap_coherence.py::_phantom_ladder``
    (rates 1.5, 0.1, 0.15). Other indices draw the three rates around it.
    """
    rng = _rng("P1", index)
    d = 4
    low = np.zeros((d, d), dtype=complex)
    for i in range(d - 1):
        low[i, i + 1] = 1.0
    zdiag = np.diag(np.arange(d, dtype=complex))
    if index == 0:
        rates = [1.5, 0.1, 0.15]
    else:
        rates = [
            float(rng.uniform(1.2, 2.5)),
            float(rng.uniform(0.05, 0.15)),
            float(rng.uniform(0.1, 0.2)),
        ]
    L = ls.build_liouvillian(
        np.zeros((d, d), dtype=complex), [low, low.conj().T, zdiag], rates
    )
    return CensusSystem("P1", index, L, _random_state(rng, d), None, "positive")


def _hops(d: int) -> list[np.ndarray]:
    """``|i+1><i|`` for every bond of an open chain of ``d`` levels."""
    eye = np.eye(d, dtype=complex)
    return [np.outer(eye[i + 1], eye[i]) for i in range(d - 1)]


def zero_operator(index: int) -> CensusSystem:
    """N0: ``L = 0``. Every state is stationary, so the reference is ``rho0``."""
    d = 2 + (index // 2) % 3
    rho0 = _random_state(_rng("N0", index), d)
    return CensusSystem(
        "N0", index, np.zeros((d * d, d * d), dtype=complex), rho0, rho0, "negative"
    )


def reset_process(index: int) -> CensusSystem:
    """N5: reset to a fixed state at rate ``gamma``, with a random Hamiltonian.

    ``L[rho] = -i[H, rho] + gamma (tr(rho) tau - rho)``. On traceless operators
    this is a rotation times ``exp(-gamma t)``, hence for EVERY initial state and
    every dimension ``D(rho_t, rho_ss) = exp(-gamma t) D(rho_0, rho_ss)``: the lag
    is exactly 0, in the trace distance itself. The generator is not normal all
    the same, because ``rho -> tr(rho) tau`` has rank one.

    Two properties that have nothing to do with a delay are varied independently,
    because a rule can mistake either one for it:

    * the purity of the steady state, through ``tau``. ``||exp(t L)||`` tends to
      ``sqrt(d tr(rho_ss^2))``, so a Kreiss constant measures size and purity, and the
      positive families all have a localised steady state;
    * the speed of the coherent rotation, through a Hamiltonian that commutes with
      ``tau``. It sets the spectral radius, hence the reach ``radius / gap``.

    The weak random part of ``H`` keeps the steady state from being diagonal.
    """
    rng = _rng("N5", index)
    d = (3, 5, 7)[(index // 2) % 3]
    gamma = float(rng.uniform(0.3, 2.0))
    tau = rng.dirichlet(np.full(d, 10.0 ** rng.uniform(-2.0, 0.5)))
    rotation = 10.0 ** rng.uniform(-0.5, 1.0) * np.diag(rng.uniform(-1.0, 1.0, size=d))
    H = gamma * (rotation + float(rng.uniform(0.05, 0.3)) * _hermitian(rng, d))
    eye = np.eye(d, dtype=complex)
    jumps = [np.outer(eye[i], eye[j]) for i in range(d) for j in range(d)]
    rates = [gamma * float(tau[i]) for i in range(d) for _ in range(d)]
    L = ls.build_liouvillian(H, jumps, rates)
    return CensusSystem("N5", index, L, _random_state(rng, d), None, "negative")


def reversible(index: int) -> CensusSystem:
    """N6: see ``docs/explanation/f5-reversible-control-family.md``."""
    L, sigma, rho0 = reversible_generator(index)
    return CensusSystem("N6", index, L, rho0, sigma, "negative")


def equal_rate_cascade(index: int) -> CensusSystem:
    """P2: ``|2> -> |1> -> |0>`` with equal rates: an exceptional point at the gap.

    The populations of the two upper levels share the rate ``gamma`` and are
    coupled in one direction, so the eigenvalue ``-gamma`` is defective. Without
    dephasing a coherence at ``gamma / 2`` would be slower and hide it; the
    dephasing here makes every coherence faster than ``gamma``. From ``|2>`` the
    distance is ``(1 + gamma t) exp(-gamma t)``: the lag ``ln(1 + gamma t)`` grows
    without bound, but only like a logarithm. The label is pending.
    """
    rng = _rng("P2", index)
    gamma = float(rng.uniform(0.3, 2.0))
    dephasing = gamma * float(rng.uniform(1.5, 3.0))
    H = np.diag(np.sort(rng.uniform(-1.0, 1.0, size=3))).astype(complex)
    jumps = [hop.T for hop in _hops(3)] + [np.diag(np.arange(3, dtype=complex))]
    L = ls.build_liouvillian(H, jumps, [gamma, gamma, dephasing])
    return CensusSystem("P2", index, L, _random_state(rng, 3), None, "pending")


def skin_effect_chain(index: int) -> CensusSystem:
    """P3: biased incoherent hopping plus weak coherent hopping, open ends."""
    rng = _rng("P3", index)
    d = (4, 6, 8)[(index // 2) % 3]
    right = float(rng.uniform(0.8, 1.2))
    left = right * float(rng.uniform(0.05, 0.2))
    coherent = float(rng.uniform(0.0, 0.3))
    hops = _hops(d)
    H = coherent * sum(hop + hop.T for hop in hops)
    L = ls.build_liouvillian(
        H, hops + [hop.T for hop in hops], [right] * (d - 1) + [left] * (d - 1)
    )
    return CensusSystem("P3", index, L, _random_state(rng, d), None, "positive")


FAMILIES: dict[str, Callable[[int], CensusSystem]] = {
    "N0": zero_operator,
    "N1": detailed_balance,
    "N2": pure_dephasing,
    "N3": coherent_spectator,
    "N4": driven_damped,
    "N5": reset_process,
    "N6": reversible,
    "P1": directional_ladder,
    "P2": equal_rate_cascade,
    "P3": skin_effect_chain,
}


def _stationary_part(L: np.ndarray) -> tuple[float, np.ndarray, np.ndarray] | None:
    """Gap, right and left kernel of ``L``; None without decay or without a gap."""
    n = L.shape[0]
    u, s, vh = np.linalg.svd(L)
    if s[0] == 0.0:
        return None
    kernel = int(np.count_nonzero(s <= 1.0e-10 * s[0]))
    gap = float(np.sort(-np.linalg.eigvals(L).real)[kernel])
    if kernel == 0 or gap <= 1.0e-10 * s[0]:
        return None
    return gap, vh[n - kernel :].conj().T, u[:, n - kernel :]


def relaxation_lag(system: CensusSystem) -> float | None:
    """Largest lag of the trace distance behind the gap, in units of ``1 / gap``.

    Each initial state is compared with its own limit, the projection onto the
    kernel of ``L``, so conserved quantities do not count as slow relaxation. The
    search ends at ``gap * t = 15``; that matters only for a defective gap mode (P2).
    None if nothing decays or if a mode does not decay at all (gapless).
    """
    found = _stationary_part(system.L)
    if found is None:
        return None
    gap, right, left = found
    d = system.rho_initial.shape[0]
    projector = right @ np.linalg.solve(left.conj().T @ right, left.conj().T)
    psi = initial_states(np.asarray(system.rho_initial))
    states = psi[:, :, None] * psi[:, None, :].conj()
    # Column stacking: vec(X)[i + d j] = X[i, j].
    limits = (projector @ states.swapaxes(1, 2).reshape(-1, d * d).T).T
    limits = limits.reshape(-1, d, d).swapaxes(1, 2)
    moving = np.abs(states - limits).max(axis=(1, 2)) > 1.0e-6
    return largest_lag(system.L, limits[moving], gap, psi[moving])


def operator_lag(system: CensusSystem) -> float | None:
    """The same delay read off the generator, without a search over initial states.

    Largest ``ln ||exp(t L) X||_2 / ||X||_2 + gap t`` over all operators ``X`` that a
    difference of two states with the same conserved quantities can be: those
    orthogonal to the left kernel, which for a unique steady state are the traceless
    ones. Leaving out the stationary part matters: ``||exp(t L)||`` itself tends to
    ``sqrt(d tr(rho_ss^2))`` and mostly measures how pure the steady state is.

    Since ``||X||_2 <= ||X||_1 <= sqrt(d) ||X||_2``, no trace distance lags by more
    than this plus ``ln(d) / 2`` (at the sampled times).
    """
    found = _stationary_part(system.L)
    if found is None:
        return None
    gap, _, left = found
    basis = scipy.linalg.null_space(left.conj().T)
    shifted = basis.conj().T @ system.L @ basis / gap + np.eye(basis.shape[1])
    step = scipy.linalg.expm(0.1 * shifted)
    current, largest = np.eye(basis.shape[1], dtype=complex), 0.0
    for _ in range(150):
        current = step @ current
        largest = max(largest, float(np.log(np.linalg.norm(current, 2))))
    return largest


def split_indices(per_family: int, split: str) -> list[int]:
    """Indices of ``per_family`` systems in the named split.

    Calibration is the even indices, holdout the odd ones, so the two never
    share a system and enlarging one never moves a system into the other.
    """
    if split not in ("calibration", "holdout"):
        raise ValueError(f"unknown split {split!r}")
    offset = 0 if split == "calibration" else 1
    return [2 * k + offset for k in range(per_family)]


def _finite(x: float) -> float | None:
    return float(x) if np.isfinite(x) else None


def run_one(
    system: CensusSystem, c: float, *, default_grid: bool = False
) -> dict[str, Any]:
    """The classification and the F5 decision keys of ``system`` at factor ``c``."""
    t_grid = None if default_grid else np.linspace(*REFERENCE_GRID) / c
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rep = ls.diagnose(
            c * system.L,
            rho_initial=system.rho_initial,
            rho_steady_state=system.rho_steady,
            t_grid=t_grid,
            bootstrap_B=BOOTSTRAP_B,
            seed=PIPELINE_SEED,
        )
    cls = rep.classification
    ev = cls.evidence
    gap = ev.get("gap", float("nan"))
    radius = ev.get("pseudospectral_radius", float("nan"))
    resolution = ev.get("gap_resolution", float("nan"))
    floor = resolution if resolution > 0.0 else 0.0
    reach = radius / gap if np.isfinite(gap) and gap > floor else float("nan")
    fired = [h["rule_id"] for h in cls.triggered_hypotheses]
    f5 = next(
        e for e in cls.hypothesis_matrix if e["rule_id"] == "F5_PSEUDOSPECTRAL"
    )
    # Without a resolved gap this is a ratio of two rounding errors.
    resolved = rep.spectral.gap > rep.spectral.zero_cutoff
    symmetry = ev.get("gap_to_kms_ratio", float("nan")) if resolved else float("nan")
    keys = {
        "henrici_eta": ev.get("henrici_eta", float("nan")),
        "pseudospectral_reach_legacy": reach,
        "henrici_relative": ev.get("henrici_relative", float("nan")),
        "kreiss_scaled": ev.get("kreiss_scaled", float("nan")),
        "pseudospectral_radius_rel": ev.get("pseudospectral_radius_rel", float("nan")),
        "pseudospectral_abscissa_rel": ev.get(
            "pseudospectral_abscissa_rel", float("nan")
        ),
    }
    return {
        "c": c,
        "a_class": cls.a_class,
        "f_family": cls.f_family,
        "verdict": cls.verdict,
        "fired": fired,
        "winner_rule": fired[0] if fired else "A12_FALLBACK",
        "f5_status": f5["status"],
        "f5_fired": "F5_PSEUDOSPECTRAL" in fired,
        "gap_to_kms_ratio": _finite(symmetry),
        "keys": {k: _finite(v) for k, v in keys.items()},
    }


# A dimensionless key at or below this is zero for the invariance measure.
# Round-off zeros of about 1e-16 otherwise show a large max / min although
# nothing varies: measured, a key whose seven values lay between 2e-17 and
# 2e-16 reported a ratio of 13.
ZERO_FLOOR: float = 1.0e-12


def relative_range(values: list[float | None]) -> float | None:
    """``(max - min) / max`` of the available values, 0 for an invariant key.

    Values with ``|v| <= ZERO_FLOOR`` count as exactly 0. Returns None when
    fewer than two values are available (the key was withheld). A key that is
    exactly invariant gives 0; one that vanishes at some rate factors and not
    at others gives 1.
    """
    finite = [0.0 if abs(v) <= ZERO_FLOOR else abs(v) for v in values if v is not None]
    if len(finite) < 2:
        return None
    top = max(finite)
    if top == 0.0:
        return 0.0
    return float((top - min(finite)) / top)


def run_system(
    system: CensusSystem,
    rate_factors: tuple[float, ...] = RATE_FACTORS,
    *,
    default_grid: bool = False,
) -> dict[str, Any]:
    runs = [run_one(system, c, default_grid=default_grid) for c in rate_factors]
    classes = [(r["a_class"], r["f_family"]) for r in runs]
    verdicts = [r["verdict"] for r in runs]
    return {
        "family": system.family,
        "index": system.index,
        "dimension": system.rho_initial.shape[0],
        "f5_label": system.f5_label,
        "lag": relaxation_lag(system),
        "operator_lag": operator_lag(system),
        "runs": runs,
        "class_stable": len(set(classes)) == 1,
        "verdict_stable": len(set(verdicts)) == 1,
        "n_distinct_classes": len(set(classes)),
        "key_range": {
            k: relative_range([r["keys"][k] for r in runs]) for k in DECISION_KEYS
        },
        "key_available": {
            k: sum(1 for r in runs if r["keys"][k] is not None) for k in DECISION_KEYS
        },
    }


def _span(values: list[float | None]) -> list[float] | None:
    found = [v for v in values if v is not None]
    return [min(found), max(found)] if found else None


def summarise(systems: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-family counts. Nothing here is a pass or fail."""
    out: dict[str, Any] = {}
    for family in sorted({s["family"] for s in systems}):
        rows = [s for s in systems if s["family"] == family]
        n = len(rows)
        factors = [r["c"] for r in rows[0]["runs"]]
        f5_fired_by_c = {
            repr(c): sum(1 for s in rows if s["runs"][i]["f5_fired"])
            for i, c in enumerate(factors)
        }
        flips: Counter[str] = Counter()
        for s in rows:
            winners = [r["winner_rule"] for r in s["runs"]]
            for a, b in pairwise(winners):
                if a != b:
                    flips[f"{a} -> {b}"] += 1
        ranges: dict[str, float | None] = {}
        for k in DECISION_KEYS:
            vals = [s["key_range"][k] for s in rows if s["key_range"][k] is not None]
            ranges[k] = float(max(vals)) if vals else None
        out[family] = {
            "n": n,
            "f5_label": rows[0]["f5_label"],
            "class_stable": sum(1 for s in rows if s["class_stable"]),
            "verdict_stable": sum(1 for s in rows if s["verdict_stable"]),
            "f5_fired_by_rate_factor": f5_fired_by_c,
            "winner_flips": dict(sorted(flips.items())),
            "max_key_range": ranges,
            "lag_by_dimension": {
                str(d): _span([s["lag"] for s in rows if s["dimension"] == d])
                for d in sorted({s["dimension"] for s in rows})
            },
            "operator_lag": _span([s["operator_lag"] for s in rows]),
            "gap_to_kms_ratio": _span(
                [r["gap_to_kms_ratio"] for s in rows for r in s["runs"]]
            ),
        }
    return out


def _run_task(task: tuple[str, int, tuple[float, ...], bool]) -> dict[str, Any]:
    name, index, rate_factors, default_grid = task
    return run_system(FAMILIES[name](index), rate_factors, default_grid=default_grid)


def run_census(
    per_family: int = 12,
    *,
    split: str = "calibration",
    rate_factors: tuple[float, ...] = RATE_FACTORS,
    families: tuple[str, ...] | None = None,
    default_grid: bool = False,
    jobs: int = 1,
) -> dict[str, Any]:
    """Run the census. ``jobs`` changes the running time, not the result."""
    names = tuple(FAMILIES) if families is None else families
    indices = split_indices(per_family, split)
    tasks = [(name, index, rate_factors, default_grid) for name in names for index in indices]
    if jobs == 1:
        systems = [_run_task(task) for task in tasks]
    else:
        with ProcessPoolExecutor(jobs) as pool:
            systems = list(pool.map(_run_task, tasks))
    payload: dict[str, Any] = {
        "census": "issue101_rate_unit_census",
        "claim_status": "pending",
        "split": split,
        "per_family": per_family,
        "rate_factors": list(rate_factors),
        "time_grid": "library default" if default_grid else "t_ref / c",
        "reference_grid": list(REFERENCE_GRID),
        "bootstrap_B": BOOTSTRAP_B,
        "pipeline_seed": PIPELINE_SEED,
        "family_seed": FAMILY_SEED,
        "summary": summarise(systems),
        "systems": systems,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    payload["result_sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
    # Provenance is outside the digest: the digest identifies the RESULT, and
    # two platforms that agree should produce the same one.
    payload["provenance"] = {
        "liouscope": ls.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "python": platform.python_version(),
        "machine": platform.machine(),
        "system": platform.system(),
    }
    return payload


def _format(payload: dict[str, Any]) -> str:
    lines = [
        f"rate-unit census, split = {payload['split']}, "
        f"time grid = {payload['time_grid']}, "
        f"rate factors = {payload['rate_factors']}",
        "",
        f"{'family':<7}{'label':<10}{'n':>4}{'class stable':>14}"
        f"{'verdict stable':>16}  F5 fired per rate factor",
    ]
    for family, row in payload["summary"].items():
        fired = " ".join(str(v) for v in row["f5_fired_by_rate_factor"].values())
        lines.append(
            f"{family:<7}{row['f5_label']:<10}{row['n']:>4}"
            f"{row['class_stable']:>14}{row['verdict_stable']:>16}  {fired}"
        )
    lines += ["", "largest (max - min) / max of a decision key over the rate factors:"]
    for family, row in payload["summary"].items():
        parts = [
            f"{k}={v:.3g}" for k, v in row["max_key_range"].items() if v is not None
        ]
        lines.append(f"  {family}: " + ", ".join(parts))
    lines += ["", "lag behind the gap in units of 1 / gap (min..max per dimension), D1 / D2b:"]
    for family, row in payload["summary"].items():
        lags = ", ".join(
            f"d={d}: " + (f"{v[0]:.2f}..{v[1]:.2f}" if v else "undefined")
            for d, v in row["lag_by_dimension"].items()
        )
        ratio = row["gap_to_kms_ratio"]
        shown = f"{ratio[0]:.3f}..{ratio[1]:.3f}" if ratio else "undefined"
        of_l = row["operator_lag"]
        operator = f"{of_l[0]:.2f}..{of_l[1]:.2f}" if of_l else "undefined"
        lines.append(f"  {family}: {lags}   operator {operator}   D1/D2b {shown}")
    lines += ["", "winner changes between neighbouring rate factors:"]
    for family, row in payload["summary"].items():
        for flip, count in row["winner_flips"].items():
            lines.append(f"  {family}: {count} x {flip}")
    lines += ["", f"result sha256: {payload['result_sha256']}"]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--per-family", type=int, default=12)
    parser.add_argument("--split", choices=("calibration", "holdout"),
                        default="calibration")
    parser.add_argument("--default-grid", action="store_true")
    parser.add_argument("--families", nargs="+", choices=tuple(FAMILIES), default=None)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--json", type=str, default=None)
    args = parser.parse_args(argv)
    payload = run_census(
        args.per_family,
        split=args.split,
        families=tuple(args.families) if args.families else None,
        default_grid=args.default_grid,
        jobs=args.jobs,
    )
    print(_format(payload))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
            fh.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
