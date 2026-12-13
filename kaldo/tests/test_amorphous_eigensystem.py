"""Real dense Gamma eigensolver for amorphous dynamical matrices.

References are independent NumPy diagonalizations of the dynamical matrix
assembled by the historical Fourier plan, and the historical TensorFlow route
reached by a non-binding ``distance_threshold``. Eigenvalues are in (rad/ps)^2.
"""

from pathlib import Path
from types import SimpleNamespace

from ase import Atoms

import numpy as np
import pytest

from kaldo.conductivity import Conductivity
from kaldo.controllers import amorphous_eigensystem
from kaldo.forceconstants import ForceConstants
from kaldo.observables.harmonic_with_q import HarmonicWithQ
from kaldo.observables.secondorder import harmonic_source_key, shared_gamma_eigensystem
from kaldo.phonons import Phonons

_FIXTURE = Path(__file__).resolve().parent / "data" / "input" / "amorphous-si-tersoff-32"
# Eigenvalues reach 2e4 (rad/ps)^2; LAPACK drivers agree to ~1e-14 relative.
_EIGENVALUE_ATOL = 1e-8
_VECTOR_ATOL = 1e-9
# Far beyond every pair distance of the 10.9 Angstrom cell: no IFC is dropped,
# but the request is routed to the historical TensorFlow solver.
_NON_BINDING_THRESHOLD = 1e3


@pytest.fixture(scope="module")
def forceconstants() -> ForceConstants:
    """Load the 32-atom amorphous Si IFC2 fixture in eV/Angstrom^2."""
    return ForceConstants.from_folder(
        folder=str(_FIXTURE), format="numpy", supercell=(1, 1, 1), is_acoustic_sum=True, only_second=True,
    )


def _harmonic(forceconstants, **options):
    return HarmonicWithQ(
        q_point=np.zeros(3), second=forceconstants.second, storage="memory", is_amorphous=True, **options,
    )


@pytest.fixture(scope="module")
def reference(forceconstants):
    """C-lower symmetric legacy matrix and its NumPy eigenvalues."""
    matrix = np.asarray(_harmonic(forceconstants)._dynmat_fourier)
    symmetric = np.tril(matrix) + np.tril(matrix, -1).T
    return symmetric, np.linalg.eigvalsh(symmetric)


def _assert_eigensystem(eigensystem, symmetric, eigenvalues):
    n = symmetric.shape[0]
    assert eigensystem.shape == (n + 1, n) and eigensystem.dtype == np.float64
    assert eigensystem.flags.c_contiguous
    vectors = eigensystem[1:]
    np.testing.assert_allclose(eigensystem[0], eigenvalues, rtol=0, atol=_EIGENVALUE_ATOL)
    np.testing.assert_allclose(symmetric @ vectors, vectors * eigensystem[0], rtol=0, atol=_VECTOR_ATOL)
    np.testing.assert_allclose(vectors.T @ vectors, np.eye(n), rtol=0, atol=1e-12)


def test_assembly_matches_legacy_fourier_matrix(forceconstants, reference):
    legacy = np.asarray(_harmonic(forceconstants)._dynmat_fourier)
    n = legacy.shape[0]
    assembled = np.empty((n, n))
    amorphous_eigensystem._assemble(forceconstants.second, assembled)
    # Only Wigner--Seitz tie weights (summing to one) separate the two.
    np.testing.assert_allclose(assembled, legacy, rtol=1e-14, atol=1e-11)


def _synthetic_second(layout: str, translations: int, n_atoms: int = 7) -> SimpleNamespace:
    """IFC2 ``(1, N, 3, S, N, 3)`` in eV/Angstrom^2 with unequal masses, stored in ``layout``."""
    rng = np.random.default_rng(700 + translations)
    shape = (1, n_atoms, 3, translations, n_atoms, 3)
    if layout == "C":
        value = rng.normal(size=shape)
    elif layout == "F":
        value = np.asfortranarray(rng.normal(size=shape))
    else:
        # Padded Cartesian axes and every other translation: the atom and Cartesian
        # axes cannot be merged without a copy.
        value = rng.normal(size=(1, n_atoms, 4, 2 * translations, n_atoms, 4))[:, :, :3, ::2, :, :3]
    assert value.shape == shape and value.flags.c_contiguous == (layout == "C")
    atoms = Atoms(f"Si{n_atoms}", positions=np.zeros((n_atoms, 3)), masses=rng.uniform(1.0, 200.0, n_atoms))
    return SimpleNamespace(value=value, atoms=atoms)


def _reference_dynamical_matrix(second) -> np.ndarray:
    """Gamma dynamical matrix in (rad/ps)^2: translations summed, then mass-weighted."""
    value = second.value[0]
    n = 3 * value.shape[0]
    summed = value.sum(axis=2).reshape(n, n)
    sqrt_mass = np.sqrt(np.repeat(second.atoms.get_masses(), 3))
    return summed / np.outer(sqrt_mass, sqrt_mass) * amorphous_eigensystem._EV_TO_TENJOVERMOL


@pytest.mark.parametrize("translations", [1, 3])
@pytest.mark.parametrize("layout", ["C", "F", "strided"])
def test_assembly_reads_any_source_layout(layout, translations):
    second = _synthetic_second(layout, translations)
    n = 3 * second.value.shape[1]
    assembled = np.empty((n, n))
    amorphous_eigensystem._assemble(second, assembled)
    np.testing.assert_allclose(assembled, _reference_dynamical_matrix(second), rtol=1e-13, atol=1e-11)
    contiguous = SimpleNamespace(value=np.ascontiguousarray(second.value), atoms=second.atoms)
    expected = np.empty((n, n))
    amorphous_eigensystem._assemble(contiguous, expected)
    np.testing.assert_array_equal(assembled, expected)


@pytest.mark.parametrize("driver", ["evd", "evr"])
def test_drivers_return_column_eigenvectors(forceconstants, reference, monkeypatch, driver):
    monkeypatch.setattr(
        amorphous_eigensystem, "_select_driver",
        lambda n, vectors, resident_bytes=0: driver if vectors else "evd",
    )
    eigensystem = amorphous_eigensystem.gamma_eigensystem(forceconstants.second)
    _assert_eigensystem(eigensystem, *reference)


def test_eigenvalues_only(forceconstants, reference):
    eigenvalues = amorphous_eigensystem.gamma_eigenvalues(forceconstants.second)
    np.testing.assert_allclose(eigenvalues, reference[1], rtol=0, atol=_EIGENVALUE_ATOL)


def test_only_c_lower_triangle_is_read(forceconstants, reference):
    """Finite-difference IFCs are not exactly symmetric; keep TensorFlow's triangle."""
    second = forceconstants.second
    original = second.value.copy()
    try:
        n = 3 * original.shape[1]
        flat = second.value.reshape(n, n)
        upper = np.triu_indices(n, 1)
        flat[upper] += np.random.default_rng(0).normal(scale=1.0, size=upper[0].size)
        eigensystem = amorphous_eigensystem.gamma_eigensystem(second)
    finally:
        second.value[...] = original
    _assert_eigensystem(eigensystem, *reference)


def test_driver_selection_bounds_workspace_by_the_allocation(monkeypatch):
    """The driver follows the allocation (RAM or cgroup limit) and resident bytes, never free memory."""
    allocation = [0]
    monkeypatch.setattr(amorphous_eigensystem, "allocation_bytes", lambda: allocation[0])
    n = 1000
    allocation[0] = 3 * 8 * n * n
    assert amorphous_eigensystem._select_driver(n, True) == "evd"
    assert amorphous_eigensystem._select_driver(n, True, resident_bytes=8 * n * n) == "evr"
    allocation[0] = 10 * n * n
    assert amorphous_eigensystem._select_driver(n, True) == "evr"
    assert amorphous_eigensystem._select_driver(n, False) == "evd"
    # SciPy's LP64 dsyevd workspace 1+6n+2n^2 overflows int32 above n=32766.
    allocation[0] = 1 << 60
    assert amorphous_eigensystem._select_driver(32766, True) == "evd"
    assert amorphous_eigensystem._select_driver(32767, True) == "evr"


def test_driver_selection_warns_above_budget_and_refuses_above_allocation(monkeypatch, caplog):
    """dsyevr is the smallest driver: above the budget it warns, above the whole allocation it refuses up front."""
    n = 1000
    evr = amorphous_eigensystem._workspace_bytes(n, True, "evr")
    monkeypatch.setattr(amorphous_eigensystem, "allocation_bytes", lambda: evr)
    assert amorphous_eigensystem._select_driver(n, True) == "evr"
    assert "may run out of memory" in caplog.text
    with pytest.raises(MemoryError, match="dsyevr for n=1000"):
        amorphous_eigensystem._select_driver(n, True, resident_bytes=1)


@pytest.mark.parametrize("solve", ["gamma_eigensystem", "gamma_eigenvalues"])
def test_impossible_request_is_refused_before_output_allocation_or_assembly(monkeypatch, solve):
    second = _synthetic_second("C", translations=1)
    monkeypatch.setattr(amorphous_eigensystem, "allocation_bytes", lambda: second.value.nbytes)

    def forbidden(*args, **kwargs):
        pytest.fail("An impossible request must be refused before allocating or assembling its matrix")

    monkeypatch.setattr(amorphous_eigensystem.np, "empty", forbidden)
    monkeypatch.setattr(amorphous_eigensystem, "_assemble", forbidden)
    with pytest.raises(MemoryError, match="more than the .* allocation"):
        getattr(amorphous_eigensystem, solve)(second)


def _largest_components_are_positive(vectors: np.ndarray) -> bool:
    columns = np.arange(vectors.shape[1])
    return bool(np.all(vectors[np.argmax(np.abs(vectors), axis=0), columns] > 0))


def _gauge_bound(eigenvalues: np.ndarray, norm: float) -> np.ndarray:
    """Per-mode eigenvector perturbation bound ``C * eps * ||D|| / gap`` (C = 100)."""
    gaps = np.diff(eigenvalues)
    gap = np.minimum(np.r_[np.inf, gaps], np.r_[gaps, np.inf])
    return 100 * np.finfo(np.float64).eps * norm / gap


def _solve(forceconstants, monkeypatch, driver):
    with monkeypatch.context() as patch:
        patch.setattr(
            amorphous_eigensystem, "_select_driver",
            lambda n, vectors, resident_bytes=0: driver if vectors else "evd",
        )
        return amorphous_eigensystem.gamma_eigensystem(forceconstants.second)


@pytest.mark.parametrize("driver", ["evd", "evr"])
def test_drivers_share_a_gauge_and_repeat_bitwise(forceconstants, reference, monkeypatch, driver):
    first = _solve(forceconstants, monkeypatch, driver)
    np.testing.assert_array_equal(_solve(forceconstants, monkeypatch, driver), first)
    _assert_eigensystem(first, *reference)
    assert _largest_components_are_positive(first[1:])
    baseline = _solve(forceconstants, monkeypatch, "evd")
    bound = _gauge_bound(baseline[0], np.linalg.norm(reference[0], 2))
    resolved = np.isfinite(bound) & (bound < 1e-2)
    assert resolved.sum() > 0.9 * bound.size
    difference = np.max(np.abs(first[1:] - baseline[1:]), axis=0)
    assert np.all(difference[resolved] <= bound[resolved]), np.max(difference[resolved] / bound[resolved])


def test_column_sign_convention_takes_the_first_largest_component():
    vectors = np.array([[1.0, -3.0, 2.0], [-2.0, 3.0, -2.0], [0.5, 0.0, 1.0]])
    amorphous_eigensystem.fix_column_signs(vectors)
    np.testing.assert_array_equal(vectors, [[-1.0, 3.0, 2.0], [2.0, -3.0, -2.0], [-0.5, 0.0, 1.0]])


def test_is_eligible_validates_shape_translations_and_masses():
    """Mismatched atom/translation counts or invalid masses must never be routed to the dense solver."""
    valid = _synthetic_second("C", translations=2, n_atoms=3)
    valid.translation_support = SimpleNamespace(size=2)
    assert amorphous_eigensystem.is_eligible(valid, None, False)

    short_atoms = SimpleNamespace(value=valid.value, atoms=Atoms("Si2", positions=np.zeros((2, 3))))
    assert not amorphous_eigensystem.is_eligible(short_atoms, None, False)

    wrong_support = SimpleNamespace(
        value=valid.value, atoms=valid.atoms, translation_support=SimpleNamespace(size=3),
    )
    assert not amorphous_eigensystem.is_eligible(wrong_support, None, False)

    for bad_mass in (0.0, -1.0, np.nan, np.inf):
        bad_atoms = valid.atoms.copy()
        masses = bad_atoms.get_masses()
        masses[1] = bad_mass
        bad_atoms.set_masses(masses)
        bad_second = SimpleNamespace(value=valid.value, atoms=bad_atoms, translation_support=valid.translation_support)
        assert not amorphous_eigensystem.is_eligible(bad_second, None, False)


def test_assemble_rejects_nonfinite_lower_triangle_and_ignores_upper():
    """Nonfinite entries in the C-lower triangle raise; upper-triangle NaNs are ignored."""
    second = _synthetic_second("C", translations=1, n_atoms=3)
    second.value[0, 0, 0, 0, 2, 2] = np.nan  # strictly upper
    out = np.empty((9, 9), dtype=np.float64)
    amorphous_eigensystem._assemble(second, out)

    second.value[0, 2, 2, 0, 0, 0] = np.nan  # strictly lower
    with pytest.raises(ValueError, match="non-finite"):
        amorphous_eigensystem._assemble(second, out)


def test_degenerate_subspace_projectors_agree_across_drivers(monkeypatch):
    """For exact degenerate eigenvalues, evd and evr span the same orthogonal eigensubspaces."""
    n_atoms = 3
    n_modes = 3 * n_atoms
    rng = np.random.default_rng(77)
    q_orth, _ = np.linalg.qr(rng.normal(size=(n_modes, n_modes)))
    spectrum = np.array([1.0, 1.0, 1.0, 4.0, 4.0, 9.0, 9.0, 16.0, 25.0], dtype=np.float64)
    dyn = (q_orth * spectrum) @ q_orth.T
    mass = 28.085
    fc2 = (dyn * mass / amorphous_eigensystem._EV_TO_TENJOVERMOL).reshape(1, n_atoms, 3, 1, n_atoms, 3)
    atoms = Atoms(f"Si{n_atoms}", positions=np.zeros((n_atoms, 3)), masses=np.full(n_atoms, mass))
    second = SimpleNamespace(value=fc2, atoms=atoms, translation_support=SimpleNamespace(size=1))

    evd = _solve(SimpleNamespace(second=second), monkeypatch, "evd")
    evr = _solve(SimpleNamespace(second=second), monkeypatch, "evr")
    np.testing.assert_allclose(evd[0], spectrum, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(evr[0], spectrum, rtol=1e-12, atol=1e-12)
    for start, stop in ((0, 3), (3, 5), (5, 7)):
        p_evd = evd[1:, start:stop] @ evd[1:, start:stop].T
        p_evr = evr[1:, start:stop] @ evr[1:, start:stop].T
        np.testing.assert_allclose(p_evd, p_evr, rtol=1e-11, atol=1e-11)


def _unpickle_second_shape(payload):
    import pickle
    restored = pickle.loads(payload)
    return restored.value.shape, restored._gamma_eigensystem_cache


def test_warmed_second_order_pickles_and_runs_under_spawn():
    """Warming the shared Gamma weakref cache must not break pickling or spawn workers."""
    import multiprocessing as mp
    import pickle

    second = _fresh_second()
    live = HarmonicWithQ(q_point=np.zeros(3), second=second, storage="memory", is_amorphous=True)._eigensystem
    assert shared_gamma_eigensystem(second) is live
    payload = pickle.dumps(second)
    ctx = mp.get_context("spawn")
    with ctx.Pool(1) as pool:
        shape, cache = pool.apply(_unpickle_second_shape, (payload,))
    assert shape == second.value.shape
    assert cache is None
    del live


def test_matches_tensorflow_route(forceconstants, reference):
    legacy = _harmonic(forceconstants, distance_threshold=_NON_BINDING_THRESHOLD)
    assert not legacy._is_real_gamma()
    expected = np.asarray(legacy._eigensystem)
    harmonic = _harmonic(forceconstants)
    assert harmonic._is_real_gamma()
    actual = harmonic._eigensystem
    assert type(actual) is np.ndarray
    np.testing.assert_allclose(actual[0], expected[0], rtol=0, atol=_EIGENVALUE_ATOL)
    np.testing.assert_allclose(harmonic.frequency, legacy.frequency, rtol=0, atol=1e-10)
    # Both routes apply the same sign convention, so eigenvectors agree, not
    # only up to sign, wherever the gap resolves them.
    assert _largest_components_are_positive(expected[1:])
    bound = _gauge_bound(actual[0], np.linalg.norm(reference[0], 2))
    resolved = np.isfinite(bound) & (bound < 1e-2)
    assert resolved.sum() > 0.9 * bound.size
    difference = np.max(np.abs(actual[1:] - expected[1:]), axis=0)
    assert np.all(difference[resolved] <= bound[resolved]), np.max(difference[resolved] / bound[resolved])
    np.testing.assert_allclose(harmonic.participation_ratio, legacy.participation_ratio, rtol=0, atol=1e-10)


@pytest.mark.parametrize("options", [
    dict(distance_threshold=_NON_BINDING_THRESHOLD), dict(is_amorphous=False), dict(q_point=np.full(3, 0.5)),
])
def test_unsupported_requests_keep_legacy_route(forceconstants, options):
    parameters = dict(q_point=np.zeros(3), second=forceconstants.second, storage="memory", is_amorphous=True)
    parameters.update(options)
    assert not HarmonicWithQ(**parameters)._is_real_gamma()


def _fresh_second():
    return ForceConstants.from_folder(
        folder=str(_FIXTURE), format="numpy", supercell=(1, 1, 1), is_acoustic_sum=True, only_second=True,
    ).second


def _apply(change: str, second) -> None:
    if change == "replace_ifc2":
        second.value = second.value * 1.21
    else:
        second.atoms.set_masses(second.atoms.get_masses() * 4.0)


def _derived(second) -> dict:
    """Real-route eigenvalues, TensorFlow-route eigenvalues, and a flux kernel, all on ``second``."""
    def harmonic(**options):
        return HarmonicWithQ(q_point=np.zeros(3), second=second, storage="memory", is_amorphous=True, **options)

    return {
        "real": np.array(harmonic()._eigensystem[0]),
        "tensorflow": np.asarray(harmonic(distance_threshold=_NON_BINDING_THRESHOLD)._eigensystem)[0],
        "flux": np.asarray(harmonic()._sij_x),
    }


@pytest.mark.parametrize("change", ["replace_ifc2", "masses"])
def test_changed_ifc2_or_masses_refresh_every_harmonic_cache(change):
    """After the change, nothing derived from the old IFC2 or masses is served: eigensystem, dynmat, plan."""
    second = _fresh_second()
    before = _derived(second)  # Populates the shared eigensystem, dynmat and interpolation plan.
    live = HarmonicWithQ(q_point=np.zeros(3), second=second, storage="memory", is_amorphous=True)._eigensystem
    _apply(change, second)
    assert shared_gamma_eigensystem(second) is None
    expected_second = _fresh_second()
    _apply(change, expected_second)
    expected = _derived(expected_second)
    actual = _derived(second)
    # Interpolation plans for the old state are released, not kept beside the new one.
    assert {key[3:] for key in second._ifc_interpolation_plan_cache} == {harmonic_source_key(second)}
    for name in actual:
        scale = np.max(np.abs(expected[name]))
        np.testing.assert_allclose(actual[name], expected[name], rtol=0, atol=1e-12 * scale, err_msg=name)
        assert not np.allclose(actual[name], before[name], rtol=1e-6, atol=0), name
    del live


def _count_solves(monkeypatch) -> dict:
    """Count eigenvalue-only and full Gamma solves from here on."""
    counts = {"eigenvalues": 0, "eigensystem": 0}
    for name, key in (("gamma_eigenvalues", "eigenvalues"), ("gamma_eigensystem", "eigensystem")):
        def counted(*args, _original=getattr(amorphous_eigensystem, name), _key=key, **kwargs):
            counts[_key] += 1
            return _original(*args, **kwargs)

        monkeypatch.setattr(amorphous_eigensystem, name, counted)
    return counts


@pytest.mark.parametrize("storage", ["numpy"])
def test_disk_storage_solves_once_and_later_runs_do_not_solve(storage, tmp_path, monkeypatch):
    """A first run solves as memory storage does; a later run on the folder, at a new temperature, solves nothing.

    The 96-mode fixture is below the size at which per-q results were previously written to disk, so every
    property used to diagonalize again (nine solves for this sequence).
    """
    monkeypatch.chdir(tmp_path)  # hdf5 storage writes its file beside the folder's first component.
    forceconstants = ForceConstants.from_folder(
        folder=str(_FIXTURE), format="numpy", supercell=(1, 1, 1), is_acoustic_sum=True, only_second=True,
    )
    counts = _count_solves(monkeypatch)
    names = ("frequency", "eigenvectors", "participation_ratio", "velocity", "heat_capacity")

    def run(temperature: float) -> dict:
        phonons = Phonons(forceconstants=forceconstants, kpts=(1, 1, 1), temperature=temperature,
                          storage=storage, folder="ald")
        values = {name: np.array(getattr(phonons, name)) for name in names}
        values["conductivity"] = np.array(Conductivity(
            phonons=phonons, method="qhgk", diffusivity_bandwidth=0.1, storage=storage).conductivity)
        return values

    first = run(300.0)
    assert counts == {"eigenvalues": 1, "eigensystem": 1}
    assert shared_gamma_eigensystem(forceconstants.second) is None  # Nothing in memory serves the later run.
    counts.update(eigenvalues=0, eigensystem=0)
    later = run(400.0)
    assert counts == {"eigenvalues": 0, "eigensystem": 0}
    for name in ("frequency", "eigenvectors", "participation_ratio", "velocity"):
        np.testing.assert_array_equal(later[name], first[name], err_msg=name)
    assert not np.allclose(later["heat_capacity"], first["heat_capacity"], rtol=1e-6, atol=0)  # 400 K was used.


def test_memory_storage_shares_one_eigensystem_across_properties(monkeypatch):
    """Per-property harmonic objects reuse the live eigensystem: one eigenvalue-only and one full solve."""
    counts = _count_solves(monkeypatch)
    fresh = ForceConstants.from_folder(
        folder=str(_FIXTURE), format="numpy", supercell=(1, 1, 1), is_acoustic_sum=True, only_second=True,
    )
    phonons = Phonons(forceconstants=fresh, kpts=(1, 1, 1), temperature=300.0, storage="memory")
    for name in ("frequency", "eigenvectors", "participation_ratio", "velocity", "heat_capacity"):
        getattr(phonons, name)
    assert counts == {"eigenvalues": 1, "eigensystem": 1}


def test_workspace_bytes_respects_queried_lapack_lwork():
    """Preflight workspace for eigenvalues-only dsyevd must cover LAPACK's queried blocked lwork."""
    from scipy.linalg import lapack

    n = 648
    lwork, liwork, info = lapack.dsyevd_lwork(n, compute_v=0, lower=0)
    assert info == 0
    estimated = amorphous_eigensystem._workspace_bytes(n, False, "evd")
    assert estimated >= 8 * int(lwork) + 4 * int(liwork)
