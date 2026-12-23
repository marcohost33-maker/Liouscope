"""Issue #101 slice C, phase 0: the rate-unit census harness measures what it says.

``claim_status: pending`` (KANON ``RESEARCH-LIOUSCOPE``).

``benchmarks/issue101_rate_unit_census.py`` is a measurement, not a gate. These
tests pin the harness itself: the families are what their design labels say,
the two splits never share a system, the result digest is reproducible, and
the metamorphic relation ``L -> cL``, ``t -> t / c`` is applied exactly. They
assert nothing about how stable the classifier is. That number is the
census's output, and fixing it is the calibration study's job.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import warnings
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import liouscope as ls
from liouscope.core.lindblad import steady_state
from liouscope.diagnostics.relaxation import default_relaxation_grid, fastest_decay_rate
from liouscope.diagnostics.spectral import compute_spectral_layer
from liouscope.numerics.scale import resolved_gap_or_gapless

_BENCH_DIR = Path(__file__).resolve().parent.parent / "benchmarks"
_NAME = "issue101_rate_unit_census"
sys.path.insert(0, str(_BENCH_DIR))  # the harness imports the N6 script next to it

NEGATIVE = ("N0", "N1", "N2", "N3", "N4", "N5", "N6")
POSITIVE = ("P1", "P3")
LABELS = {**dict.fromkeys(NEGATIVE, "negative"), **dict.fromkeys(POSITIVE, "positive"),
          "P2": "pending"}


@cache
def _census() -> Any:
    spec = importlib.util.spec_from_file_location(_NAME, _BENCH_DIR / f"{_NAME}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[_NAME] = module
    spec.loader.exec_module(module)
    return module


@cache
def _report(family: str, index: int) -> ls.DiagnosticReport:
    system = _census().FAMILIES[family](index)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ls.diagnose(
            system.L,
            rho_initial=system.rho_initial,
            rho_steady_state=system.rho_steady,
            bootstrap_B=20,
            seed=1,
        )


@cache
def _tiny_census() -> dict[str, Any]:
    return _census().run_census(
        1, families=("N4", "P1"), rate_factors=(1.0, 10.0)
    )


def test_calibration_and_holdout_never_share_a_system() -> None:
    census = _census()
    calibration = census.split_indices(50, "calibration")
    holdout = census.split_indices(50, "holdout")
    assert not set(calibration) & set(holdout)
    # Enlarging a split only appends: no system moves between splits.
    assert census.split_indices(80, "calibration")[:50] == calibration
    assert census.split_indices(80, "holdout")[:50] == holdout
    with pytest.raises(ValueError, match="unknown split"):
        census.split_indices(3, "test")


@pytest.mark.parametrize("family", sorted(LABELS))
@pytest.mark.parametrize("index", [0, 1, 6])
def test_family_systems_are_deterministic_gksl_generators(
    family: str, index: int
) -> None:
    make = _census().FAMILIES[family]
    a, b = make(index), make(index)
    assert np.array_equal(a.L, b.L) and np.array_equal(a.rho_initial, b.rho_initial)
    d = a.rho_initial.shape[0]
    assert a.L.shape == (d * d, d * d)
    # Trace preservation: vec(I)^H L = 0, to the rounding of forming L.
    trace_row = np.eye(d).reshape(-1, order="F") @ a.L
    assert np.abs(trace_row).max() <= 1.0e-12 * np.abs(a.L).max()
    # A density matrix: Hermitian, unit trace, positive semidefinite.
    rho = a.rho_initial
    assert np.allclose(rho, rho.conj().T)
    assert np.trace(rho).real == pytest.approx(1.0)
    assert np.linalg.eigvalsh(rho).min() >= -1.0e-12
    assert a.f5_label == LABELS[family]
    # Different indices are different systems.
    b = make(index + 2)
    assert not (np.array_equal(a.L, b.L) and np.array_equal(a.rho_initial, b.rho_initial))


def test_every_registered_family_is_in_the_harness() -> None:
    assert set(_census().FAMILIES) == set(LABELS)


@pytest.mark.parametrize("family", sorted(LABELS))
@pytest.mark.parametrize("index", [0, 2, 4])
def test_the_measured_lag_supports_the_design_label(family: str, index: int) -> None:
    """Negative controls never run behind the gap, positive ones do.

    N0 has no decay and N3 no gap: there is nothing to lag behind.
    """
    census = _census()
    lag = census.relaxation_lag(census.FAMILIES[family](index))
    if family in ("N0", "N3"):
        assert lag is None
    elif family in NEGATIVE:
        assert lag <= 1.0e-6
    elif family in POSITIVE:
        assert lag > 0.5
    else:  # P2: ln(1 + gap t) at the end of the search, gap t = 15
        assert lag == pytest.approx(np.log(16.0), abs=1.0e-4)


def test_the_lag_of_the_anchor_ladder_grows_while_its_gap_does_not() -> None:
    """Why P1 is a positive control although it is KMS symmetric at every size."""
    from liouscope.numerics.detailed_balance import kms_detailed_balance_defect

    census = _census()
    lags, gaps = [], []
    for d in (3, 4, 5, 6):
        low = np.diag(np.ones(d - 1), 1).astype(complex)
        L = ls.build_liouvillian(
            np.zeros((d, d), dtype=complex),
            [low, low.conj().T, np.diag(np.arange(d, dtype=complex))],
            [1.5, 0.1, 0.15],
        )
        mixed = np.eye(d, dtype=complex) / d
        lags.append(census.relaxation_lag(census.CensusSystem("P1", 0, L, mixed, None, "positive")))
        gaps.append(float(np.sort(-np.linalg.eigvals(L).real)[1]))
        assert kms_detailed_balance_defect(L, ls.steady_state(L)) < 1.0e-9
    assert lags == pytest.approx([0.118, 0.550, 1.106, 1.734], abs=0.01)
    assert gaps == pytest.approx([0.753, 0.732, 0.727, 0.725], abs=0.001)


def test_the_symmetry_ratio_is_withheld_without_a_resolved_gap() -> None:
    """N3: gap and KMS gap are both rounding errors, and so would be their ratio."""
    census = _census()
    runs = census.run_system(census.coherent_spectator(0), (1.0e-3, 1.0e3))["runs"]
    assert [r["gap_to_kms_ratio"] for r in runs] == [None, None]
    run = census.run_system(census.detailed_balance(0), (1.0,))["runs"][0]
    assert run["gap_to_kms_ratio"] == pytest.approx(1.0, abs=1.0e-9)


@pytest.mark.parametrize("name", ["relaxation_lag", "operator_lag"])
def test_the_lag_has_no_unit(name: str) -> None:
    from dataclasses import replace

    census = _census()
    system = census.skin_effect_chain(0)
    lag = getattr(census, name)
    for c in (1.0e-3, 1.0e3):
        assert lag(replace(system, L=c * system.L)) == pytest.approx(lag(system), abs=1.0e-6)


@pytest.mark.parametrize("family", sorted(LABELS))
@pytest.mark.parametrize("index", [0, 2, 4])
def test_the_operator_lag_bounds_every_trajectory(family: str, index: int) -> None:
    """``||X||_2 <= ||X||_1 <= sqrt(d) ||X||_2``, and it follows the labels too."""
    census = _census()
    system = census.FAMILIES[family](index)
    lag, operator = census.relaxation_lag(system), census.operator_lag(system)
    if family in ("N0", "N3"):
        assert operator is None
        return
    d = system.rho_initial.shape[0]
    assert lag <= operator + 0.5 * np.log(d) + 1.0e-3  # both on a time grid
    if family in NEGATIVE:
        assert operator <= 1.0e-6
    else:
        assert operator > 0.9


def test_the_reset_family_varies_purity_and_rotation_independently() -> None:
    """N5 has to contain pure and mixed steady states, fast and slow rotation, and both
    extremes together. An earlier draft lost its false F5 labels with the rotation."""
    census = _census()
    size, rotation = [], []
    for index in census.split_indices(12, "calibration"):
        L = census.reset_process(index).L
        sigma = ls.steady_state(L)
        evals = np.linalg.eigvals(L)
        size.append(np.sqrt(sigma.shape[0] * np.trace(sigma @ sigma).real))
        rotation.append(np.abs(evals.imag).max() / np.sort(-evals.real)[1])
    size_, rotation_ = np.array(size), np.array(rotation)
    assert size_.min() < 1.2 and size_.max() > 2.0
    assert rotation_.min() < 1.0 and rotation_.max() > 4.0
    assert np.any((size_ > 2.0) & (rotation_ > 3.0))
    assert np.any((size_ < 1.2) & (rotation_ > 3.0))
    assert abs(np.corrcoef(size_, np.log(rotation_))[0, 1]) < 0.4


@pytest.mark.parametrize("index", [0, 2, 4])
def test_the_lag_uses_the_true_steady_state(index: int) -> None:
    """Same value as with ``steady_state``, on states with complex coherences. A wrong
    limit still decays, so only the number gives it away, not the sign."""
    census = _census()
    n6 = sys.modules["issue101_reversible_negative_control"]
    system = census.skin_effect_chain(index)
    sigma = ls.steady_state(system.L)
    assert np.abs(sigma.imag).max() > 0.05
    gap = float(np.sort(-np.linalg.eigvals(system.L).real)[1])
    expected = n6.largest_lag(system.L, sigma, gap, n6.initial_states(system.rho_initial))
    assert census.relaxation_lag(system) == pytest.approx(expected, abs=1.0e-6)


def test_the_operator_lag_of_a_known_matrix() -> None:
    """P2 from its population block: ``exp(t (B + gamma))`` on the traceless plane."""
    from scipy.linalg import expm

    system = _census().equal_rate_cascade(0)
    block = system.L[np.ix_([0, 4, 8], [0, 4, 8])].real
    gamma = -block[2, 2]
    plane = np.array([[1.0, -1.0, 0.0], [1.0, 1.0, -2.0]]).T / np.sqrt([2.0, 6.0])
    growth = expm(15.0 * (plane.T @ block @ plane / gamma + np.eye(2)))
    assert _census().operator_lag(system) == pytest.approx(
        np.log(np.linalg.norm(growth, 2)), abs=1.0e-4
    )


def test_a_kreiss_constant_measures_the_purity_of_the_steady_state() -> None:
    """Why N5 covers almost pure steady states.

    ``kreiss_scaled`` follows ``sqrt(d tr(rho_ss^2))``. On families whose negative
    members all have mixed steady states it separates the labels perfectly and
    detects nothing: N5 cannot lag, whatever this number is.
    """
    census = _census()
    size = []
    for index in census.split_indices(12, "calibration"):
        sigma = ls.steady_state(census.reset_process(index).L)
        size.append(np.sqrt(sigma.shape[0] * np.trace(sigma @ sigma).real))
    assert min(size) < 1.2 and max(size) > 2.0
    index = census.split_indices(12, "calibration")[int(np.argmax(size))]
    report = _report("N5", index)
    kreiss = report.classification.evidence["kreiss_scaled"]
    assert kreiss == pytest.approx(max(size), rel=0.05)
    # Larger than on the positive control, without any lag.
    assert kreiss > _report("P1", 0).classification.evidence["kreiss_scaled"]
    assert census.relaxation_lag(census.reset_process(index)) == pytest.approx(0.0, abs=1e-6)


def test_the_lag_compares_each_state_with_its_own_limit() -> None:
    """Pure dephasing conserves the populations: one common reference state would
    leave a constant distance and an unbounded lag."""
    census = _census()
    system = census.pure_dephasing(2)
    assert system.rho_initial.shape[0] == 3
    psi = np.array([[1.0, 1.0j, 0.5]]) / 1.5
    n6 = sys.modules["issue101_reversible_negative_control"]
    own = np.diag(np.abs(psi[0]) ** 2).astype(complex)
    gap = float(np.sort(-np.linalg.eigvals(system.L).real)[3])
    assert n6.largest_lag(system.L, own, gap, psi) == pytest.approx(0.0, abs=1.0e-6)
    assert n6.largest_lag(system.L, system.rho_steady, gap, psi) > 5.0
    assert census.relaxation_lag(system) == pytest.approx(0.0, abs=1.0e-6)


def test_the_lag_does_not_depend_on_the_basis() -> None:
    """Dephasing in a complex rotated basis: several steady states with complex
    coherences. A transposed limit would leave a distance that never decays."""
    from dataclasses import replace

    census = _census()
    system = census.pure_dephasing(2)
    rng = np.random.default_rng(7)
    U = np.linalg.qr(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))[0]
    turn = np.kron(U.conj(), U)  # vec(U X U^dag), column stacking
    rotated = replace(
        system,
        L=turn @ system.L @ turn.conj().T,
        rho_initial=U @ system.rho_initial @ U.conj().T,
        rho_steady=None,
    )
    assert census.relaxation_lag(rotated) == pytest.approx(0.0, abs=1.0e-6)
    assert census.operator_lag(rotated) == pytest.approx(0.0, abs=1.0e-6)


@pytest.mark.parametrize("index", [0, 2, 4])
def test_the_reset_family_decays_exactly_at_the_gap_and_is_not_normal(index: int) -> None:
    """N5: ``D(t) = exp(-gamma t) D(0)`` for every start, d = 3, 5, 7."""
    from scipy.linalg import expm

    system = _census().reset_process(index)
    d = system.rho_initial.shape[0]
    assert d == (3, 5, 7)[index // 2]
    L = system.L
    assert np.linalg.norm(L @ L.conj().T - L.conj().T @ L) > 1.0e-2 * np.linalg.norm(L) ** 2
    gamma = float(np.sort(-np.linalg.eigvals(L).real)[1])
    steady = ls.steady_state(L).reshape(-1, order="F")

    def distance(v: np.ndarray) -> float:
        x = (v - steady).reshape(d, d, order="F")
        return 0.5 * float(np.linalg.svd(x, compute_uv=False).sum())

    start = system.rho_initial.reshape(-1, order="F")
    for t in (0.3 / gamma, 3.0 / gamma):
        assert distance(expm(L * t) @ start) == pytest.approx(
            np.exp(-gamma * t) * distance(start), rel=1.0e-9
        )


@pytest.mark.parametrize("rate_unit", [1.0e-9, 1.0, 1.0e9])
@pytest.mark.parametrize("index", [0, 2, 4])
def test_the_cascade_has_a_defective_mode_at_the_gap(index: int, rate_unit: float) -> None:
    """P2: algebraic multiplicity two, geometric multiplicity one, at ``-gamma``,
    and no coherence is as slow."""
    L = rate_unit * _census().equal_rate_cascade(index).L
    # Populations are the diagonal entries of rho, at positions 0, 4 and 8.
    populations = [0, 4, 8]
    coherences = [i for i in range(9) if i not in populations]
    assert not L[np.ix_(populations, coherences)].any()
    assert not L[np.ix_(coherences, populations)].any()
    block = L[np.ix_(populations, populations)].real
    gamma = -block[2, 2]
    assert gamma > 0.0 and block[1, 1] == pytest.approx(-gamma, rel=1.0e-12, abs=0.0)
    # In units of gamma, so that the rank threshold is a pure number.
    shifted = block / gamma + np.eye(3)
    assert np.linalg.matrix_rank(shifted, tol=1.0e-12) == 2
    assert np.linalg.matrix_rank(shifted @ shifted, tol=1.0e-12) == 1
    slowest = np.linalg.eigvals(L[np.ix_(coherences, coherences)]).real.max()
    assert slowest < -1.2 * gamma


def test_the_size_families_cover_three_sizes_in_each_split() -> None:
    census = _census()
    for family, sizes in (("N5", {3, 5, 7}), ("P3", {4, 6, 8})):
        for split in ("calibration", "holdout"):
            found = {
                census.FAMILIES[family](i).rho_initial.shape[0]
                for i in census.split_indices(3, split)
            }
            assert found == sizes


def test_parallel_and_serial_runs_give_the_same_result() -> None:
    census = _census()
    kwargs = {"families": ("N0", "N2"), "rate_factors": (1.0, 10.0)}
    serial = census.run_census(1, **kwargs)
    parallel = census.run_census(1, jobs=2, **kwargs)
    assert serial["result_sha256"] == parallel["result_sha256"]


def test_the_positive_control_is_the_anchor_suites_phantom_ladder() -> None:
    """P1 index 0 is the operator the anchor suite classifies A10/F5."""
    d = 4
    low = np.zeros((d, d), dtype=complex)
    for i in range(d - 1):
        low[i, i + 1] = 1.0
    expected = ls.build_liouvillian(
        np.zeros((d, d), dtype=complex),
        [low, low.conj().T, np.diag(np.arange(d, dtype=complex))],
        [1.5, 0.1, 0.15],
    )
    assert np.array_equal(_census().directional_ladder(0).L, expected)
    rep = _report("P1", 0)
    fired = [h["rule_id"] for h in rep.classification.triggered_hypotheses]
    assert "F5_PSEUDOSPECTRAL" in fired


@pytest.mark.parametrize(("family", "gapless"), [
    ("N1", False), ("N2", False), ("N3", True), ("N4", False), ("N5", False),
    ("N6", False), ("P1", False), ("P2", False), ("P3", False),
])
def test_family_premises_hold_at_unit_rate(family: str, gapless: bool) -> None:
    """The gapless family has an unresolved gap, the others a resolved one."""
    spectral = _report(family, 0).spectral
    if gapless:
        assert abs(spectral.gap) <= spectral.zero_cutoff
    else:
        assert spectral.gap > 1.0e6 * spectral.zero_cutoff


@pytest.mark.parametrize("index", [0, 2, 4])
def test_pure_dephasing_has_a_degenerate_stationary_manifold(index: int) -> None:
    """N2: one zero mode per conserved population, and a resolved gap above."""
    system = _census().pure_dephasing(index)
    spectral = _report("N2", index).spectral
    cert = spectral.zero_mode_certificate
    assert cert is not None
    assert cert["zero_mode_count"] == system.rho_initial.shape[0] >= 2


def test_pure_dephasing_is_normal() -> None:
    """N2 is the NORMAL control: no departure from normality."""
    ev = _report("N2", 0).classification.evidence
    assert ev["henrici_relative"] <= 1.0e-12


def test_the_metamorphic_relation_is_applied_exactly() -> None:
    """``c L`` on the grid ``t_ref / c``: rates scale by ``c``, the rest holds.

    Checked on the gapped, non-normal control, where every quantity is
    resolved. Tolerances are relative and of the size of the rounding in
    forming ``c * L`` and solving: 1e-9 is about 1e6 ulps.
    """
    census = _census()
    system = census.driven_damped(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reports = {
            c: ls.diagnose(
                c * system.L,
                rho_initial=system.rho_initial,
                t_grid=np.linspace(*census.REFERENCE_GRID) / c,
                bootstrap_B=20,
                seed=1,
            )
            for c in (0.1, 1.0, 10.0)
        }
    base = reports[1.0]
    for c, rep in reports.items():
        # Rate-valued: homogeneous of degree one.
        assert rep.spectral.gap == pytest.approx(c * base.spectral.gap, rel=1e-9)
        assert rep.nonnorm.henrici_eta == pytest.approx(
            c * base.nonnorm.henrici_eta, rel=1e-9
        )
        # Dimensionless by construction (slice A).
        ev, ev0 = rep.classification.evidence, base.classification.evidence
        assert ev["henrici_relative"] == pytest.approx(ev0["henrici_relative"], rel=1e-9)
        assert ev["kreiss_scaled"] == pytest.approx(ev0["kreiss_scaled"], rel=1e-9)
        # Same curve in rescaled time: the trajectory end point agrees.
        curve, curve0 = (
            rep.relaxation.trace_distance_curve, base.relaxation.trace_distance_curve
        )
        assert curve is not None and curve0 is not None
        assert curve[-1] == pytest.approx(curve0[-1], rel=1e-6, abs=1e-12)


def test_census_payload_is_complete_and_reproducible() -> None:
    census = _census()
    payload = _tiny_census()
    # Determinism: a second run of one family reproduces its rows exactly.
    again = census.run_census(1, families=("N4",), rate_factors=(1.0, 10.0))
    assert again["systems"][0] == payload["systems"][0]
    assert payload["claim_status"] == "pending"
    assert payload["split"] == "calibration"
    assert payload["time_grid"] == "t_ref / c"
    assert [s["family"] for s in payload["systems"]] == ["N4", "P1"]
    for system in payload["systems"]:
        assert [r["c"] for r in system["runs"]] == [1.0, 10.0]
        assert set(system["key_range"]) == set(census.DECISION_KEYS)
        classes = {(r["a_class"], r["f_family"]) for r in system["runs"]}
        assert system["class_stable"] == (len(classes) == 1)
        assert system["n_distinct_classes"] == len(classes)
        assert system["lag"] == pytest.approx(0.0 if system["family"] == "N4" else 0.55, abs=0.01)
    # RFC 8259: the payload serialises without NaN or Infinity tokens.
    text = json.dumps(payload, allow_nan=False)
    assert json.loads(text)["result_sha256"] == payload["result_sha256"]


def test_summary_counts_match_the_per_system_rows() -> None:
    payload = _tiny_census()
    for family, row in payload["summary"].items():
        rows = [s for s in payload["systems"] if s["family"] == family]
        assert row["n"] == len(rows)
        assert row["class_stable"] == sum(s["class_stable"] for s in rows)
        assert row["verdict_stable"] == sum(s["verdict_stable"] for s in rows)
        for i, c in enumerate(payload["rate_factors"]):
            assert row["f5_fired_by_rate_factor"][repr(c)] == sum(
                s["runs"][i]["f5_fired"] for s in rows
            )


def test_the_digest_covers_the_result_not_the_platform() -> None:
    """Two platforms that agree on every number produce the same digest."""
    payload = dict(_tiny_census())
    digest = payload.pop("result_sha256")
    payload.pop("provenance")
    import hashlib

    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    assert hashlib.sha256(canonical.encode()).hexdigest() == digest


def test_relative_range_is_zero_for_an_invariant_key() -> None:
    census = _census()
    assert census.relative_range([2.0, 2.0, 2.0]) == 0.0
    assert census.relative_range([None, 2.0, 8.0]) == pytest.approx(0.75)
    # Withheld at all but one rate factor: nothing to compare.
    assert census.relative_range([None, 2.0]) is None
    assert census.relative_range([]) is None
    # Vanishes at one rate factor and not at another.
    assert census.relative_range([0.0, 3.0]) == 1.0


def test_relative_range_does_not_read_round_off_zeros_as_variation() -> None:
    """Measured in the first census run: seven values between 2e-17 and 2e-16
    gave max / min = 13 for a key that is zero throughout."""
    census = _census()
    values = [1.5e-16, 1.2e-16, 2.5e-17, 3.9e-17, 1.6e-16, 1.3e-16, 8.0e-17]
    assert max(values) / min(values) > 6.0
    assert census.relative_range(values) == 0.0
    assert census.relative_range([0.0, 1.0e-13, 0.0]) == 0.0


@pytest.mark.parametrize("family", ["N0", "N2", "N3", "N6"])
@pytest.mark.parametrize("index", [0, 1, 2, 7, 22])
def test_a_supplied_steady_state_reference_is_stationary(family: str, index: int) -> None:
    """Cross-family finding LIOU-20261121-B1, at unit rate and after rescaling.

    The first N3 fixture passed the state after 300 time units as the
    reference. B's coherences rotate for ever, so that snapshot is not a fixed
    point (residual 0.75 at index 0). The acceptance criterion of the review
    is a residual of at most 1e-11, for every reference and every rate factor.
    """
    census = _census()
    system = census.FAMILIES[family](index)
    assert system.rho_steady is not None
    for c in (1.0e-3, 1.0, 1.0e3):
        residual = census.stationarity_residual(c * system.L, system.rho_steady)
        assert residual <= census.STATIONARITY_TOL
    rho = system.rho_steady
    assert np.allclose(rho, rho.conj().T)
    assert np.trace(rho).real == pytest.approx(1.0)
    assert np.linalg.eigvalsh(rho).min() >= -1.0e-12


def test_the_spectator_reference_is_the_time_average_of_the_trajectory() -> None:
    """Independent oracle: average the propagated state over a long time.

    The trajectory does not converge, because B's coherences rotate. Its time
    average over ``[0, T]`` approaches the kernel projection of ``rho0`` at a
    rate ``1 / T``. With ``T = 2000`` the two agree to a few 1e-4; a snapshot
    does not (see the next test).
    """
    from scipy.linalg import expm

    system = _census().coherent_spectator(0)
    step = expm(system.L * 1.0)
    v = system.rho_initial.reshape(-1, order="F")
    total = np.zeros_like(v)
    n = 2000
    for _ in range(n):
        total += v
        v = step @ v
    average = (total / n).reshape(4, 4, order="F")
    assert np.abs(average - system.rho_steady).max() < 2.0e-3


def test_a_finite_time_snapshot_is_refused_as_a_reference() -> None:
    """The defect itself: the guard rejects the snapshot the fixture used."""
    from dataclasses import replace

    from scipy.linalg import expm

    census = _census()
    system = census.coherent_spectator(0)
    v = expm(system.L * 300.0) @ system.rho_initial.reshape(-1, order="F")
    snapshot = v.reshape(4, 4, order="F")
    snapshot = (snapshot + snapshot.conj().T) / 2
    snapshot /= np.trace(snapshot).real
    # Premise: the snapshot is far from stationary, the reference is not.
    assert census.stationarity_residual(system.L, snapshot) > 1.0e-2
    with pytest.raises(ValueError, match="not stationary"):
        replace(system, rho_steady=snapshot)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda rho: rho + 0.1j * np.triu(np.ones_like(rho), 1), "not Hermitian"),
        (lambda rho: 2.0 * rho, "trace != 1"),
        (lambda rho: np.diag([1.5, -0.5, 0.0, 0.0]).astype(complex), "not positive"),
    ],
)
def test_an_unphysical_reference_is_refused(mutate: Any, message: str) -> None:
    from dataclasses import replace

    system = _census().coherent_spectator(0)
    with pytest.raises(ValueError, match=message):
        replace(system, rho_steady=mutate(system.rho_steady))


def test_the_default_grid_follows_the_rate_unit_only_where_a_gap_exists() -> None:
    """The preregistration names N0 and N3 as the only families whose default
    window is absolute, and uses that to explain the ``--default-grid`` run."""
    absolute = np.linspace(0.0, 10.0, 80)
    without_gap = set()
    for name, build in _census().FAMILIES.items():
        system = build(0)
        scaled = {}
        for c in (1.0e-3, 1.0, 1.0e3):
            L = c * system.L
            rho = system.rho_steady
            spectral = compute_spectral_layer(L, steady_state(L) if rho is None else rho)
            gap = resolved_gap_or_gapless(spectral.gap, spectral.zero_cutoff)
            fast = fastest_decay_rate(L, eigenvalues=spectral.eigenvalues)
            scaled[c] = default_relaxation_grid(gap, fast_rate=fast)
        if all(np.array_equal(t, absolute) for t in scaled.values()):
            without_gap.add(name)
            continue
        for c, t in scaled.items():
            np.testing.assert_allclose(c * t, scaled[1.0], rtol=1.0e-9)
    assert without_gap == {"N0", "N3"}
