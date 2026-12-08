"""PR #193 review (relaxation.py:1291): model selection is invariant under a
change of amplitude unit.

The rounding band of ``_rank_candidates`` reads only RATIOS of whitened
residual norms (data error / reported residual, attainable / reported), and
the GLS fitter reports scale-safe log-likelihoods. The norms that form those
ratios were plain ``np.linalg.norm`` calls, which square the residual first:
at an amplitude of 1e-170 they returned 0, every band became ``(inf, inf)``,
every candidate stayed tied and a resolved two-rate curve selected M0. The
continuation in ``_attainable_residual_norm`` ran in the caller's units too,
where SciPy's cost underflows, and the Geyer ``N_eff`` -- the AICc sample size
on a uniform grid -- read a zero variance from the same underflow.

Oracle: the same curve in another amplitude unit. Exact powers of two must
give bit-identical bands (every operation then scales exactly); powers of ten
the same selection, with the band moving only by the rounding of ``c * y``.

Limit, measured and stated, not hidden: model values are clamped at
``_MODEL_CLIP = 1e100`` (``fitting/models.py``), so a curve near 1e150 cannot
be fitted at all and the selection is ``"none"`` -- fail-closed, rate NaN.
"""

from __future__ import annotations

import dataclasses
import math
import warnings

import numpy as np
import pytest

from liouscope.diagnostics import relaxation as rx
from liouscope.fitting.neff import estimate_neff_geyer
from liouscope.numerics.norms import scaled_euclidean_norm

U = 0.5 * float(np.finfo(float).eps)
_T = np.linspace(0.0, 10.0, 80)


def _two_rate() -> np.ndarray:
    """The resolved two-rate curve of ``test_pr127_m2_identifiable`` (seed 11,
    ``beta2 dt = 0.38``): M2 is identified and wins at amplitude 1."""
    rng = np.random.default_rng(11)
    return (
        np.exp(-0.5 * _T) + 0.5 * np.exp(-3.0 * _T) + 1.0e-3 * rng.standard_normal(_T.size)
    )


def _floor_curve() -> np.ndarray:
    """``0.04 exp(-t)`` plus noise of 20 u: several finite candidates, and the
    continuation (polish) runs for the ones the data band would exclude."""
    rng = np.random.default_rng(0)
    return 0.04 * np.exp(-_T) + 20.0 * U * rng.standard_normal(_T.size)


def _fits(y: np.ndarray) -> dict:
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name in ("M0", "M1", "M2", "M3a", "M3b"):
            try:
                out[name], _ = rx._fit_with_model(name, _T, y)
            except (ValueError, RuntimeError):
                continue
    return out


def _rescaled(fits: dict, c: float) -> dict:
    """The same fits in amplitude unit ``c``: amplitude parameters times
    ``c``, everything else unchanged. The AICc of every candidate shifts by
    the same ``2 n ln c`` under ``y -> c y``; that common shift cannot move a
    comparison, so the scores are left as they are."""
    out = {}
    for name, fr in fits.items():
        mask = np.asarray(rx._AMPLITUDE_PARAMS[rx._MODEL_FUNCTIONS[name]], dtype=bool)
        params = np.asarray(fr.params, dtype=float).copy()
        params[mask] = params[mask] * c
        out[name] = dataclasses.replace(fr, params=params)
    return out


def _select_with_bands(
    fits: dict, y: np.ndarray, data_error: float, monkeypatch: pytest.MonkeyPatch
) -> tuple[str, tuple[str, ...], list[tuple[float, ...]]]:
    """``(winner, tied, calls)``; each call is ``(n, ||W r||, ||W|| ||delta||,
    attainable, up, down)`` as ``_loglik_rounding_band`` saw it."""
    bands: list[tuple[float, ...]] = []
    original = rx._loglik_rounding_band

    def spy(
        n_obs: int, residual_norm: float, data_error_norm: float,
        attainable_norm: float | None = None,
    ) -> tuple[float, float]:
        out = original(n_obs, residual_norm, data_error_norm, attainable_norm)
        attained = residual_norm if attainable_norm is None else attainable_norm
        bands.append((n_obs, residual_norm, data_error_norm, attained, *out))
        return out

    monkeypatch.setattr(rx, "_loglik_rounding_band", spy)
    winner, tied = rx._select_model(fits, _T, y, data_error)
    monkeypatch.setattr(rx, "_loglik_rounding_band", original)
    return winner, tied, bands


# --------------------------------------------------------------------------
# The reported case, end to end
# --------------------------------------------------------------------------


@pytest.mark.parametrize("c", [1.0e-170, 1.0e-150, 1.0, 1.0e90])
def test_two_rate_curve_selects_m2_in_every_amplitude_unit(c: float) -> None:
    """Codex P2: at 1e-170 the raw norm underflowed and M0 was selected."""
    y = _two_rate()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rate_1, model_1 = rx._dominant_rate(_T, y)
        rate_c, model_c = rx._dominant_rate(_T, c * y)
    assert model_1 == "M2", model_1
    assert model_c == model_1, (c, model_c)
    # The fitted M2 rates agree to 9 digits across 1e-170..1e90 (measured);
    # 1e-6 leaves room for the fitter's own unit dependence.
    assert math.isfinite(rate_c) and math.isclose(rate_c, rate_1, rel_tol=1.0e-6), (
        rate_c, rate_1,
    )


def test_curve_beyond_the_model_clamp_fails_closed() -> None:
    """``1e150``: every model value is clamped at 1e100, no candidate fits.
    The answer must be "no rate", never a confident model."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rate, model = rx._dominant_rate(_T, 1.0e150 * _two_rate())
    assert model == "none", model
    assert math.isnan(rate), rate


# --------------------------------------------------------------------------
# The band itself, with the fits held fixed (fitter-independent)
# --------------------------------------------------------------------------


@pytest.mark.parametrize("curve", ["two_rate", "floor"])
@pytest.mark.parametrize("k", [-565, -300, 298])
def test_band_is_bit_identical_under_a_power_of_two(
    curve: str, k: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``c = 2**k`` (about 1e-170, 1e-90, 1e90): residual, whitening, norms,
    data error and the continuation all scale exactly, so the selection and
    every band (up, down) must be the same floats."""
    y = _two_rate() if curve == "two_rate" else _floor_curve()
    err = U * float(np.max(np.abs(y))) if curve == "two_rate" else 20.0 * U
    fits = _fits(y)
    c = math.ldexp(1.0, k)
    w1, t1, b1 = _select_with_bands(fits, y, err, monkeypatch)
    wc, tc, bc = _select_with_bands(_rescaled(fits, c), c * y, c * err, monkeypatch)
    assert (wc, tc) == (w1, t1)
    assert len(b1) == len(bc) and b1, (b1, bc)
    # Positive control on the fixture: the floor curve exercises a finite,
    # non-trivial band (not only (0, 0) or (inf, inf)).
    if curve == "floor":
        assert any(0.0 < b[4] < math.inf for b in b1), b1
    # The norms themselves are exactly ``c`` times the old ones ...
    assert [(b[1] * c, b[2] * c, b[3] * c) for b in b1] == [b[1:4] for b in bc]
    # ... so every band end is the same float.
    assert [b[4:] for b in bc] == [b[4:] for b in b1], (bc, b1)


@pytest.mark.parametrize("c", [1.0e-170, 1.0e-100, 1.0e90])
def test_band_follows_the_rounding_of_the_rescaled_curve_under_a_power_of_ten(
    c: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``c = 10**k`` is not exact: ``c * y``, the scaled amplitudes and the
    model are rounded per sample, relative to the SAMPLE, while the band is a
    function of the RESIDUAL ``r``. Counted roundings: ``c y_i`` (1), the
    amplitude and the model product (3), the difference (1, relative to
    ``r_i``): ``|delta r_i| <= 4 u |y_i| + u |r_i|``, so after the whitening
    ``||W r||`` moves by at most ``eps_r = 4 u ||W||_2 ||y|| / ||W r|| + 2 n u``
    relative (``2 n u``: whitening and the norm's sum). The data-error norm is
    ``c`` times the old one up to ``2 u``. With ``q = ||W delta|| / ||W r||``,
    ``down = n log1p(q)`` changes by at most ``eps_q = eps_r + 2 u`` relative,
    and an unpolished ``up = -n log(1 - q)`` by ``eps_q`` times its condition
    ``q / ((1 - q) (-log(1 - q)))``. A polished ``up`` is an optimiser
    endpoint, not a rounded function of the data; it is checked bit for bit
    under powers of two instead (test above), here only its finiteness."""
    y = _floor_curve()
    err = 20.0 * U
    fits = _fits(y)
    w1, t1, b1 = _select_with_bands(fits, y, err, monkeypatch)
    wc, tc, bc = _select_with_bands(_rescaled(fits, c), c * y, c * err, monkeypatch)
    assert (wc, tc) == (w1, t1)
    assert len(b1) == len(bc) and b1
    n = _T.size
    y_norm = scaled_euclidean_norm(y)
    error_norm = err * math.sqrt(n)
    compared = 0
    for (n1, r1, d1, a1, up1, dn1), (_nc, _rc, _dc, ac, upc, dnc) in zip(b1, bc, strict=True):
        w_norm = d1 / error_norm  # the band was handed ||W||_2 * ||delta||
        eps_r = 4.0 * U * w_norm * y_norm / r1 + 2.0 * n1 * U
        eps_q = eps_r + 2.0 * U
        q = d1 / r1
        assert math.isinf(dn1) == math.isinf(dnc)
        if math.isfinite(dn1):
            assert abs(dnc - dn1) <= eps_q * abs(dn1), (dn1, dnc, eps_q)
            compared += 1
        polished = a1 != r1 or ac != _rc
        assert math.isinf(up1) == math.isinf(upc), (up1, upc)
        if math.isfinite(up1) and not polished and q < 1.0:
            cond = q / ((1.0 - q) * -math.log1p(-q)) if q > 0.0 else 1.0
            assert abs(upc - up1) <= eps_q * cond * abs(up1), (up1, upc, eps_q, cond)
            compared += 1
    assert compared >= 2, b1


@pytest.mark.parametrize("side", ["winner", "challenger", "polished"])
@pytest.mark.parametrize("offset", [-0.5, 0.5])
def test_each_side_of_the_band_counts_in_the_comparison(
    side: str, offset: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The exclusion rule is ``aicc_j - 2 up_j > aicc_w + 2 down_w``. With
    the bands held at known values, a challenger ``0.5`` inside the widened
    gap stays tied and ``0.5`` outside it is excluded -- whichever side
    carries the width. ``polished``: the challenger's plain band is zero and
    only its continued (polished) band is wide, so the polish branch decides.
    (Discrimination runs of this PR: dropping the winner's ``down``, or the
    challenger's ``up`` in the polish branch, survived every earlier test.)"""
    fits = _fits(_floor_curve())
    for name in ("M0", "M1"):
        fr = fits[name]
        assert fr.success and fr.identifiable and math.isfinite(float(fr.residual_ar1_rho))
    width = 10.0
    two = {
        "M0": dataclasses.replace(fits["M0"], aicc=2.0 * width + offset),
        "M1": dataclasses.replace(fits["M1"], aicc=0.0),
    }
    calls: list[int] = []
    winner_band = (0.0, width) if side == "winner" else (0.0, 0.0)
    challenger_band = (width, 0.0) if side == "challenger" else (0.0, 0.0)
    polished_band = (0.0, 0.0) if side == "winner" else (width, 0.0)

    def band(*_args: object) -> tuple[float, float]:
        # Call order of ``_rank_candidates``: the winner, the challenger's
        # plain band, then (only if that excludes it) its polished band.
        calls.append(1)
        return (winner_band, challenger_band, polished_band)[min(len(calls), 3) - 1]

    monkeypatch.setattr(rx, "_loglik_rounding_band", band)
    monkeypatch.setattr(rx, "_attainable_residual_norm", lambda *_a: 1.0)
    winner, tied = rx._rank_candidates(two, _T, _floor_curve(), 20.0 * U)
    if offset < 0.0:
        assert (winner, tied) == ("M0", ("M0", "M1")), (winner, tied)
    else:
        assert (winner, tied) == ("M1", ("M1",)), (winner, tied)


# --------------------------------------------------------------------------
# The continuation and its parameter table
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["M0", "M1", "M2", "M3a", "M3b"])
def test_amplitude_table_is_the_homogeneity_of_each_model(name: str) -> None:
    model = rx._MODEL_FUNCTIONS[name]
    assert set(rx._AMPLITUDE_PARAMS) == set(rx._MODEL_FUNCTIONS.values())
    mask = np.asarray(rx._AMPLITUDE_PARAMS[model], dtype=bool)
    p = {
        "M0": [0.7, 0.9], "M1": [0.7, 0.9, 0.2], "M2": [0.7, 0.9, 0.3, 2.5],
        "M3a": [0.7, 0.4, 0.9], "M3b": [0.7, 0.9, 1.7, 0.3],
    }[name]
    p = np.asarray(p, dtype=float)
    assert mask.size == p.size and mask.any()
    c = math.ldexp(1.0, -37)
    scaled = p.copy()
    scaled[mask] *= c
    assert np.array_equal(model(_T, scaled), c * model(_T, p))
    # Negative control: a parameter NOT flagged is not an amplitude.
    for i in np.flatnonzero(~mask):
        q = p.copy()
        q[mask] *= c
        q[i] *= 3.0
        # ``atol=0``: the values are ~1e-12, under allclose's default atol.
        assert not np.allclose(model(_T, q), c * model(_T, p), rtol=1.0e-6, atol=0.0), (name, i)


@pytest.mark.parametrize("k", [-565, 298])
def test_continuation_is_bit_identical_under_a_power_of_two(k: int) -> None:
    y = _floor_curve()
    fits = _fits(y)
    c = math.ldexp(1.0, k)
    checked = 0
    for name, fr in fits.items():
        if not (fr.success and math.isfinite(float(fr.residual_ar1_rho))):
            continue
        rho = float(fr.residual_ar1_rho)
        model = rx._MODEL_FUNCTIONS[name]
        mask = np.asarray(rx._AMPLITUDE_PARAMS[model], dtype=bool)
        pc = np.asarray(fr.params, dtype=float).copy()
        pc[mask] *= c
        def whiten(v: np.ndarray, rho: float = rho) -> np.ndarray:
            return rx._whiten_ar1(v, rho)

        a1 = rx._attainable_residual_norm(model, _T, y, fr.params, whiten)
        ac = rx._attainable_residual_norm(model, _T, c * y, pc, whiten)
        assert a1 > 0.0
        assert ac == c * a1, (name, ac, c * a1)
        checked += 1
    assert checked >= 3


# --------------------------------------------------------------------------
# Geyer N_eff (AICc sample size on a uniform grid)
# --------------------------------------------------------------------------


def test_neff_is_invariant_under_amplitude_rescaling() -> None:
    rng = np.random.default_rng(5)
    e = rng.standard_normal(200)
    r = np.empty_like(e)
    r[0] = e[0]
    for i in range(1, r.size):
        r[i] = 0.6 * r[i - 1] + e[i]
    r *= 1.0e-3
    base = estimate_neff_geyer(r)
    assert 10.0 < base < 150.0, base  # positive control: autocorrelation seen
    for k in (-700, -565, 300, 664):
        assert estimate_neff_geyer(math.ldexp(1.0, k) * r) == base, k
    for c in (1.0e-200, 1.0e-170, 1.0e150, 1.0e200):
        assert math.isclose(estimate_neff_geyer(c * r), base, rel_tol=1.0e-10), c


# --------------------------------------------------------------------------
# NaN / inf input: never a confident exclusion
# --------------------------------------------------------------------------


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_non_finite_sample_keeps_every_candidate_tied(bad: float) -> None:
    """A non-finite sample makes every residual norm non-finite. The band must
    then exclude nothing (``lower_j > upper_winner`` is never true for NaN)."""
    y = _floor_curve()
    fits = _fits(y)
    finite = [n for n, f in fits.items() if f.success and f.identifiable and math.isfinite(f.aicc)]
    assert len(finite) >= 2
    y_bad = y.copy()
    y_bad[17] = bad
    winner, tied = rx._select_model(fits, _T, y_bad, 20.0 * U)
    assert set(tied) == set(finite), tied
    assert winner in ("M0", rx.MODEL_SELECTION_INDETERMINATE) or winner == min(
        finite, key=lambda n: fits[n].params.size
    )


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_continuation_with_non_finite_input_returns_unknown(bad: float) -> None:
    y = _floor_curve()
    params = np.array([0.04, 1.0])
    y_bad = y.copy()
    y_bad[3] = bad
    assert rx._attainable_residual_norm(rx.M0, _T, y_bad, params, lambda v: v) == 0.0
    assert rx._attainable_residual_norm(rx.M0, _T, y, np.array([bad, 1.0]), lambda v: v) == 0.0
    assert math.isnan(estimate_neff_geyer(y_bad))
