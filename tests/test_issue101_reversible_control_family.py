"""Control family N6 of issue #101: premises, splits and reproducibility.

The F5 counts themselves are a measurement and are not pinned here.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from liouscope.diagnostics.relaxation import _evolve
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


def test_the_script_only_evaluates_the_calibration_split() -> None:
    indices = n6.calibration_indices(50)
    assert len(set(indices)) == 50
    assert all(i % 2 == 0 for i in indices)
    assert "holdout" not in n6.main.__code__.co_names


def test_every_index_has_its_own_reproducible_stream() -> None:
    first, again, other = (n6.reversible_generator(i)[0] for i in (0, 0, 4))
    assert np.array_equal(first, again)
    assert first.shape == other.shape and not np.allclose(first, other)
