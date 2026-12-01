"""PR #193 x PR #197: the default relaxation window reads the RESOLVED gap.

PR #193 scales the default relaxation window to ``horizon / gap`` for every
``gap > 0``. PR #197 established that a gap at or below the spectral layer's
own cutoff (``SpectralResult.zero_cutoff``) is round-off whose sign means
nothing, and routed the transient layer, D17 and the certificates through
``numerics.scale.resolved_gap_or_gapless``. The relaxation window was the one
consumer left: on #193's head a positive round-off gap of 1e-18 .. 1e-14 set a
window of 1e15 .. 1e19 time units (measured 5.5e14, 1.0e18 and 6.0e16 on draws
0, 1 and 7 below), while a negative one of the same size took the legacy window
of 10. Same physics, different grid, different fitted rate.

The draws are the trace-preserving spectator systems of
``tests/test_issue101_round_off_gap_sign.py`` (qubit B never decays, so the gap
is round-off). Negative controls: draws with a negative round-off gap, which
were already on the legacy window and must stay there. Positive control: a
RESOLVED gap keeps the gap-scaled window, bit for bit.
"""

from __future__ import annotations

import dataclasses
import functools
import warnings

import numpy as np
import pytest
from scipy.linalg import expm

import liouscope as ls
import liouscope._diagnostics as _diag
from liouscope.core.lindblad import steady_state
from liouscope.diagnostics.relaxation import (
    _LEGACY_T_MAX,
    compute_relaxation_layer,
    default_relaxation_grid,
)
from liouscope.diagnostics.spectral import compute_spectral_layer
from liouscope.numerics.scale import resolved_gap_or_gapless

_I2 = np.eye(2, dtype=complex)


def _random_spectator_system(
    index: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Same draw as ``test_issue101_round_off_gap_sign._random_spectator_system``.

    Copied rather than imported so this file does not depend on another test
    module's private helper. Qubit A: random Hamiltonian and one random jump
    operator. Qubit B: random Hamiltonian, no dissipation, so its coherences
    never decay and the gap is round-off.
    """
    rng = np.random.default_rng([101, index])

    def hermitian(n: int) -> np.ndarray:
        a = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
        return (a + a.conj().T) / 2

    g = 10.0 ** rng.uniform(-2.0, 2.0)
    h_a, h_b = hermitian(2), hermitian(2)
    jump = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    H = g * (np.kron(h_a, _I2) + np.kron(_I2, h_b))
    L = ls.build_liouvillian(H, [np.kron(jump, _I2)], [g * (abs(rng.normal()) + 0.1)])
    r = hermitian(4)
    rho0 = r @ r.conj().T
    rho0 /= np.trace(rho0).real
    v = expm(L * (300.0 / g)) @ rho0.reshape(-1, order="F")
    rss = v.reshape(4, 4, order="F")
    rss = (rss + rss.conj().T) / 2
    rss /= np.trace(rss).real
    return L, rho0, rss, g


# The SIGN of a round-off gap is a property of the BLAS, not of the generator
# (draws 0, 1, 7 are positive on x86-64 OpenBLAS per the 007acc2 note; on
# Windows/NumPy 2.4.6 draws 4, 6, 13, ... are). So the draws are selected by
# the sign measured on the running platform, and the non-vacuity test below
# fails if no positive round-off gap is found at all. A platform-independent
# twin forces the positive gap through ``diagnose`` with a wrapped spectral
# layer.
_SCAN = range(32)


@functools.lru_cache(maxsize=1)
def _draws_by_sign() -> tuple[tuple[int, ...], tuple[int, ...]]:
    pos: list[int] = []
    neg: list[int] = []
    for index in _SCAN:
        L, _rho0, rss, _g = _random_spectator_system(index)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            spectral = compute_spectral_layer(L, rss)
        if not (np.isfinite(spectral.gap) and abs(spectral.gap) <= spectral.zero_cutoff):
            continue
        (pos if spectral.gap > 0.0 else neg).append(index)
    return tuple(pos), tuple(neg)


def _assert_legacy(relax) -> None:
    assert relax.t_grid_source == "legacy_fixed"
    assert relax.t_grid is not None
    assert float(relax.t_grid[-1]) == _LEGACY_T_MAX


def test_the_scan_contains_both_signs() -> None:
    """Non-vacuity: without a positive round-off gap the file tests nothing."""
    pos, neg = _draws_by_sign()
    assert pos, "no positive round-off gap among 32 draws on this platform"
    assert neg, "no negative round-off gap among 32 draws on this platform"


@pytest.mark.parametrize("slot", [0, 1, 2])
def test_diagnose_positive_round_off_gap_takes_the_legacy_window(slot: int) -> None:
    """The defect: a POSITIVE round-off gap set ``horizon / gap`` on #193."""
    pos, _neg = _draws_by_sign()
    if slot >= len(pos):
        pytest.skip("fewer positive round-off draws on this platform")
    _check_diagnose(pos[slot])


def test_diagnose_negative_round_off_gap_keeps_the_legacy_window() -> None:
    """Negative control: a negative round-off gap was legacy before and stays."""
    _pos, neg = _draws_by_sign()
    _check_diagnose(neg[0])


def _check_diagnose(index: int) -> None:
    L, rho0, rss, _g = _random_spectator_system(index)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rep = ls.diagnose(L, rho_initial=rho0, rho_steady_state=rss, bootstrap_B=20, seed=1)
    # Premise: the gap is inside the resolution (round-off), not a rate.
    assert np.isfinite(rep.spectral.gap)
    assert abs(rep.spectral.gap) <= rep.spectral.zero_cutoff
    _assert_legacy(rep.relaxation)


def test_direct_relaxation_call_without_gap_reads_the_resolved_gap() -> None:
    """A direct caller who omits ``gap`` gets the same rule as ``diagnose``."""
    pos, _neg = _draws_by_sign()
    L, rho0, rss, _g = _random_spectator_system(pos[0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        relax = compute_relaxation_layer(
            L, rho_initial=rho0, rho_steady_state=rss, bootstrap_B=5, seed=1
        )
    _assert_legacy(relax)


@pytest.mark.parametrize("fraction", [1e-6, 0.5, 1.0])
def test_forced_positive_round_off_gap_takes_the_legacy_window(
    monkeypatch: pytest.MonkeyPatch, fraction: float
) -> None:
    """Platform-independent twin: the spectral layer reports ``+fraction * cutoff``.

    ``fraction = 1.0`` is the boundary: a gap EQUAL to the cutoff is not above
    it, so it is unresolved (``resolved_gap_or_gapless`` uses ``not gap >
    floor``).
    """
    real = _diag.compute_spectral_layer

    def forced(L_super, rho_ss):  # type: ignore[no-untyped-def]
        s = real(L_super, rho_ss)
        return dataclasses.replace(s, gap=fraction * s.zero_cutoff)

    monkeypatch.setattr(_diag, "compute_spectral_layer", forced)
    _pos, neg = _draws_by_sign()
    L, rho0, rss, _g = _random_spectator_system(neg[0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rep = ls.diagnose(L, rho_initial=rho0, rho_steady_state=rss, bootstrap_B=5, seed=1)
    assert rep.spectral.gap > 0.0
    _assert_legacy(rep.relaxation)


@pytest.mark.parametrize("c", [1e-3, 1.0, 1e3])
def test_a_resolved_gap_keeps_the_gap_scaled_window(c: float) -> None:
    """Positive control: an amplitude-damped qubit has a resolved gap.

    The window must still be ``horizon / gap`` (the #193 behaviour), and the
    resolved-gap filter must return the gap unchanged, bit for bit.
    """
    sm = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex)
    H = 0.5 * c * np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    L = ls.build_liouvillian(H, [sm], [c])
    rss = steady_state(L)
    spectral = compute_spectral_layer(L, rss)
    assert spectral.gap > spectral.zero_cutoff
    assert resolved_gap_or_gapless(spectral.gap, spectral.zero_cutoff) == spectral.gap
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        relax = compute_relaxation_layer(L, rho_steady_state=rss, bootstrap_B=5, seed=1)
    assert relax.t_grid_source in {"gap_scaled", "gap_scaled_multiscale"}
    expected = default_relaxation_grid(spectral.gap, fast_rate=None)
    assert relax.t_grid is not None
    assert float(relax.t_grid[-1]) == pytest.approx(float(expected[-1]), rel=1e-12)
