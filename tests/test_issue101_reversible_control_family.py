"""Control family N6 of issue #101: premises, splits and reproducibility.

The F5 counts themselves are a measurement and are not pinned here.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from liouscope import build_liouvillian, steady_state
from liouscope.diagnostics.relaxation import _evolve, trace_distance
from liouscope.diagnostics.spectral import kms_gap
from liouscope.numerics.detailed_balance import (
    kms_chi_squared,
    kms_detailed_balance_defect,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

import issue101_reversible_negative_control as n6


@pytest.mark.parametrize("index", n6.calibration_indices(6))
def test_the_label_premises_hold(index: int) -> None:
    L, sigma, rho0 = n6.reversible_generator(index)
    d = sigma.shape[0]
    assert d == 3 + (index // 2) % 2
    norm = float(np.linalg.norm(L, 2))
    assert np.linalg.norm(L @ sigma.reshape(-1, order="F")) <= 1e-13 * norm
    assert kms_detailed_balance_defect(L, sigma) < 1e-13
    rates = np.linalg.eigvals(L)
    assert np.abs(rates.imag).max() <= 1e-10 * norm
    gap = np.sort(-rates.real)[1]
    assert kms_gap(L, sigma) == pytest.approx(gap, rel=1e-10)
    t = np.linspace(0.0, 5.0 / gap, 30)
    ratio = np.sqrt(kms_chi_squared(_evolve(L, rho0, t), sigma)) * np.exp(gap * t)
    assert np.all(ratio <= ratio[0] * (1.0 + 1e-9))


def _chain(n: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Biased hopping, rates 1 and 0.1: KMS symmetric, steady state at one edge."""
    hop = [np.outer(np.eye(n)[i + 1], np.eye(n)[i]) for i in range(n - 1)]
    L = build_liouvillian(
        np.zeros((n, n)), hop + [h.T for h in hop], [1.0] * (n - 1) + [0.1] * (n - 1)
    )
    weight = 10.0 ** np.arange(n)
    return L, np.diag(weight / weight.sum()) + 0j, float(np.sort(-np.linalg.eigvals(L).real)[1])


def test_the_family_does_not_lag_and_the_biased_chain_does() -> None:
    """The lag, not the symmetry, separates a negative control from the skin effect."""
    for index in n6.calibration_indices(6):
        L, sigma, _ = n6.reversible_generator(index)
        gap = float(np.sort(-np.linalg.eigvals(L).real)[1])
        assert n6.largest_lag(L, sigma, gap) <= 1e-6
        assert n6.proven_lag_bound(sigma) < 2.0
    lags = []
    for n in (3, 5, 7):
        L, sigma, gap = _chain(n)
        assert kms_detailed_balance_defect(L, sigma) < 1e-10
        lags.append(n6.largest_lag(L, sigma, gap))
        assert lags[-1] <= n6.proven_lag_bound(sigma)
        # A change of the rate unit is not physics.
        assert n6.largest_lag(1e3 * L, sigma, 1e3 * gap) == pytest.approx(lags[-1], abs=1e-6)
    assert lags == pytest.approx([0.131, 1.560, 3.451], abs=5e-3)


def test_the_lag_agrees_with_an_independent_propagation() -> None:
    """One complex initial state and a complex generator: a transposition would show."""
    L, _, _ = _chain(4)
    H = np.diag([0.3j] * 3, 1) + np.diag([-0.3j] * 3, -1) + np.diag([0, 0.3, 0, 0])
    L = L + build_liouvillian(H, [], [])
    sigma = steady_state(L)
    gap = float(np.sort(-np.linalg.eigvals(L).real)[1])
    t = 0.1 / gap * np.arange(151)
    lags = []
    for psi in (np.array([1, 1j, 0, 0]), np.array([1, -1j, 0, 0]), np.array([1, 1, 0, 0])):
        psi = psi / np.linalg.norm(psi)
        states = _evolve(L, np.outer(psi, psi.conj()), t)
        distance = np.array([trace_distance(r, sigma) for r in states])
        lags.append(float(np.max(np.log(distance / distance[0]) + gap * t)))
        assert n6.largest_lag(L, sigma, gap, psi[None]) == pytest.approx(lags[-1], abs=1e-6)
    assert abs(lags[0] - lags[1]) > 1e-2  # a state and its complex conjugate differ


def test_the_script_only_evaluates_the_calibration_split() -> None:
    indices = n6.calibration_indices(50)
    assert len(set(indices)) == 50
    assert all(i % 2 == 0 for i in indices)
    assert "holdout" not in n6.main.__code__.co_names


def test_every_index_has_its_own_reproducible_stream() -> None:
    first, again, other = (n6.reversible_generator(i)[0] for i in (0, 0, 4))
    assert np.array_equal(first, again)
    assert first.shape == other.shape and not np.allclose(first, other)
