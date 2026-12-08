"""PR #193 review (relaxation.py:829): M2 is identified only at full rank.

Four parameters need four distinct sample times. The Jacobian has one row per
sample, so on two or three samples its rank is at most two or three and the
parameters have a nullspace. ``np.linalg.svd`` of a 2x4 or 3x4 matrix returns
only two or three singular values, all of them can be positive, and the gate
read ``sv[-1] > 0`` as "rank four": measured at 0ec0ffb,
``_m2_identification(linspace(0, 1, 3), [1, .5, .5, 3])`` returned
``(True, "")`` and the fitted curve exported ``identifiable=True``.

Oracle: linear algebra, not the gate itself -- rank <= number of distinct rows.
The verdict must not depend on the units either (the gate is unit-free).
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from liouscope.diagnostics import relaxation as rx
from liouscope.fitting.models import M2

_P = np.array([1.0, 0.5, 0.5, 3.0])


def _in_units(t: np.ndarray, c: float, s: float) -> tuple[np.ndarray, np.ndarray]:
    """``t -> c t`` with rates ``-> beta / c``, amplitudes ``-> s A``."""
    q = _P.copy()
    q[[0, 2]] *= s
    q[[1, 3]] /= c
    return t * c, q


_UNITS = [
    pytest.param(1.0, 1.0, id="natural"),
    pytest.param(1.0e-6, 1.0, id="time-1e-6"),
    pytest.param(1.0e6, 1.0, id="time-1e6"),
    pytest.param(1.0, 1.0e-150, id="amplitude-1e-150"),
    pytest.param(1.0, 1.0e150, id="amplitude-1e150"),
]


@pytest.mark.parametrize(("c", "s"), _UNITS)
@pytest.mark.parametrize("n", [2, 3])
def test_fewer_samples_than_parameters_are_not_identified(n: int, c: float, s: float) -> None:
    t, q = _in_units(np.linspace(0.0, 1.0, n), c, s)
    ok, reason = rx._m2_identification(t, q)
    assert ok is False
    assert "distinct time points" in reason, reason


@pytest.mark.parametrize(("c", "s"), _UNITS)
@pytest.mark.parametrize("n", [4, 5, 80])
def test_four_or_more_distinct_samples_are_unchanged(n: int, c: float, s: float) -> None:
    """Positive control: the resolved pair stays identified from four distinct
    samples on, in every unit -- the fix must not refuse identifiable grids."""
    t, q = _in_units(np.linspace(0.0, 1.0, n), c, s)
    assert rx._m2_identification(t, q) == (True, "")


@pytest.mark.parametrize(
    "grid",
    [
        pytest.param([0.0, 0.0, 0.5, 0.5, 1.0, 1.0], id="sorted-pairs"),
        pytest.param([1.0, 0.5, 0.0, 0.5, 1.0, 0.0], id="unsorted-pairs"),
    ],
)
def test_repeated_times_count_once(grid: list[float]) -> None:
    """Six samples at three distinct times: still rank <= 3."""
    ok, reason = rx._m2_identification(np.array(grid), _P)
    assert ok is False
    assert "3 distinct time points" in reason, reason


def test_one_repeat_among_four_distinct_times_is_unchanged() -> None:
    """Negative control for the counting: a repeat does not cost a point."""
    grid = np.array([0.0, 0.2, 0.2, 0.7, 1.0])
    assert rx._m2_identification(grid, _P) == (True, "")


def test_three_sample_fit_does_not_export_identifiable() -> None:
    """End to end: the report must not certify underdetermined parameters."""
    t = np.linspace(0.0, 1.0, 3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fr, _ = rx._fit_with_model("M2", t, M2(t, _P))
    assert fr.identifiable is False
    assert "distinct time points" in fr.identification_reason, fr.identification_reason
    assert fr.aicc == float("inf")
