"""One set of units for the fit, whatever units the caller uses (#204, #206).

A decay fit has two arbitrary units, the time unit of ``t`` and the amplitude
unit of ``y``. SciPy's stopping tests (``gtol`` on ``J^T f``, ``xtol`` on the
parameter vector), its finite-difference steps, ``numpy.linalg.lstsq``'s rank
cutoff and this package's own magnitude cap (``models._MODEL_CLIP``) are all
absolute numbers. In the caller's units each of them therefore means something
different for the same data. The remedy is to form them in ONE set of units.

The change of units here is a pure power of two. It is exact in binary
floating point (short of underflow), so two callers whose units differ by a
power of two present the optimiser with the same floats, and the results differ
by an exact ``ldexp``. Factors that are not powers of two leave a mantissa in
``[1, 2)``, which :func:`liouscope.fitting.models.solver_scale` removes from
the solver's variables.

Reference window: ``t`` spans ``[4, 8)`` and ``max|y|`` lies in ``[1, 2)``. A
curve on ``linspace(0, 5, n)`` with ``max|y| = 1`` -- the canonical grid the
seed constants of :mod:`~liouscope.fitting.models` are calibrated on -- keeps
its values bit for bit.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

# Largest departure, relative to the curve, that rounding a parameter to the
# caller's float64 grid may cause: sqrt(eps), the accuracy of a converged fit.
_EXPORT_RTOL: float = float(np.sqrt(np.finfo(float).eps))


def unit_exponents(t: np.ndarray, y: np.ndarray) -> tuple[int, int]:
    """``(e_t, e_y)`` with ``span(t) / 2**e_t`` in ``[4, 8)`` and
    ``max|y| / 2**e_y`` in ``[1, 2)``.

    ``0`` for a unit the data do not define: a window without positive finite
    extent, an all-zero or a non-finite curve. Such input is refused or handled
    by the callers; choosing a unit for it would invent one.
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    e_t = e_y = 0
    if t.size >= 2 and bool(np.all(np.isfinite(t))):
        # Halved before the subtraction: ``max - min`` of finite times can
        # exceed the float64 range, half of it cannot.
        half_span = 0.5 * float(np.max(t)) - 0.5 * float(np.min(t))
        if half_span > 0.0:
            e_t = int(np.frexp(half_span)[1]) - 2
    if y.size and bool(np.all(np.isfinite(y))):
        peak = float(np.max(np.abs(y)))
        if peak > 0.0:
            e_y = int(np.frexp(peak)[1]) - 1
    return e_t, e_y


def shift(values: np.ndarray | float, exponent: np.ndarray | int) -> np.ndarray:
    """``values * 2**exponent`` in one rounding, without floating-point events.

    Out-of-range results become ``0`` or ``inf``; every caller checks for that
    where it matters (:meth:`FitUnits.params_out`).
    """
    with np.errstate(over="ignore", under="ignore"):
        return np.asarray(np.ldexp(np.asarray(values, dtype=float), exponent), dtype=float)


@dataclass(frozen=True, slots=True)
class FitUnits:
    """The exact change of units of one fit.

    ``time`` / ``amplitude`` are the exponents of :func:`unit_exponents`;
    ``params`` is the exponent of each model parameter: ``amplitude`` for an
    amplitude, ``-time`` for a rate, both for an amplitude per time, ``0`` for
    a phase.
    """

    time: int
    amplitude: int
    params: np.ndarray

    def t_in(self, t: np.ndarray) -> np.ndarray:
        return shift(t, -self.time)

    def y_in(self, y: np.ndarray | float) -> np.ndarray:
        return shift(y, -self.amplitude)

    def y_out(self, y: np.ndarray | float) -> np.ndarray:
        return shift(y, self.amplitude)

    def params_in(self, params: np.ndarray) -> np.ndarray:
        """Parameters in reference units. A finite entry stays finite: one that
        would overflow is a start (or limit) absurdly far from the data and
        saturates at the largest float, which the magnitude guards judge."""
        params = np.asarray(params, dtype=float)
        out = shift(params, -self.params)
        big = float(np.finfo(float).max)
        return np.where(np.isfinite(params), np.clip(out, -big, big), out)

    def params_out(self, params: np.ndarray) -> tuple[np.ndarray, bool]:
        """Parameters in the caller's units, and whether float64 can hold them
        there. ``False`` when a finite entry overflows. Underflow is judged by
        :meth:`describes`."""
        params = np.asarray(params, dtype=float)
        out = shift(params, self.params)
        return out, bool(np.all(np.isfinite(out) | ~np.isfinite(params)))

    def describes(
        self,
        model: Callable[[np.ndarray, np.ndarray], np.ndarray],
        t: np.ndarray,
        params: np.ndarray,
    ) -> bool:
        """Whether the parameters :meth:`params_out` returns still give the
        curve of ``params`` on ``t`` (both in reference units).

        Underflow that stays at the resolution of the caller's own data does not
        withhold a fit (issue #135: an absolute scale must not decide which
        model is a candidate). M3a's ``B`` is an amplitude PER TIME, though: on
        a long window it underflows while its contribution ``B t`` is resolved,
        and rates do so on the longest windows float64 can hold.
        """
        params = np.asarray(params, dtype=float)
        back = shift(shift(params, self.params), -self.params)
        if np.array_equal(back, params):
            return True
        # One step of the subnormal grid the caller's ``y`` sits on.
        step = float(shift(1.0, -1074 - self.amplitude))
        for exact, exported in zip(np.atleast_2d(params), np.atleast_2d(back), strict=True):
            curve = model(t, exact)
            departure = float(np.max(np.abs(model(t, exported) - curve)))
            allowed = exact.size * step + _EXPORT_RTOL * float(np.max(np.abs(curve)))
            if not departure <= allowed:
                return False
        return True
