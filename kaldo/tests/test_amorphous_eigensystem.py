"""Real dense Gamma eigensolver for amorphous dynamical matrices.

References are independent NumPy diagonalizations of the dynamical matrix
assembled by the historical Fourier plan, and the historical TensorFlow route
reached by a non-binding ``distance_threshold``. Eigenvalues are in (rad/ps)^2.
"""

import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import tracemalloc

from ase import Atoms
from unittest.mock import Mock

import numpy as np
import pytest

from kaldo.conductivity import Conductivity
from kaldo.controllers import _amorphous_eigensystem
from kaldo.forceconstants import ForceConstants
from kaldo.observables.harmonic_with_q import HarmonicWithQ
from kaldo.observables.secondorder import shared_gamma_eigensystem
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
    _amorphous_eigensystem._assemble(forceconstants.second, assembled, 2)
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
    return summed / np.outer(sqrt_mass, sqrt_mass) * _amorphous_eigensystem._EV_TO_TENJOVERMOL


@pytest.mark.parametrize("translations", [1, 3])
@pytest.mark.parametrize("layout", ["C", "F", "strided"])
def test_assembly_reads_any_source_layout(layout, translations):
    second = _synthetic_second(layout, translations)
    n = 3 * second.value.shape[1]
    assembled = np.empty((n, n))
    _amorphous_eigensystem._assemble(second, assembled, 2)
    np.testing.assert_allclose(assembled, _reference_dynamical_matrix(second), rtol=1e-13, atol=1e-11)
    contiguous = SimpleNamespace(value=np.ascontiguousarray(second.value), atoms=second.atoms)
    expected = np.empty((n, n))
    _amorphous_eigensystem._assemble(contiguous, expected, 1)
    np.testing.assert_array_equal(assembled, expected)


@pytest.mark.parametrize("layout", ["F", "strided"])
def test_assembly_does_not_copy_the_source(layout):
    """Only O(n) mass arrays may be allocated, never a copy of the O(n^2 S) IFC2."""
    second = _synthetic_second(layout, translations=3, n_atoms=40)
    n = 3 * second.value.shape[1]
    out = np.empty((n, n))
    _amorphous_eigensystem._assemble(second, out, 1)  # Compile this layout before measuring.
    tracemalloc.start()
    try:
        _amorphous_eigensystem._assemble(second, out, 1)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    source_bytes = second.value.size * second.value.itemsize
    assert peak < source_bytes / 10, (peak, source_bytes)


@pytest.mark.parametrize("driver", ["evd", "evr"])
@pytest.mark.parametrize("n_workers", [1, 3, None])
def test_drivers_return_column_eigenvectors(forceconstants, reference, monkeypatch, driver, n_workers):
    monkeypatch.setattr(
        _amorphous_eigensystem, "_select_driver",
        lambda n, vectors, lp64, resident_bytes=0: driver if vectors else "evd",
    )
    eigensystem = _amorphous_eigensystem.gamma_eigensystem(forceconstants.second, n_workers=n_workers)
    _assert_eigensystem(eigensystem, *reference)


def test_eigenvalues_only(forceconstants, reference):
    eigenvalues = _amorphous_eigensystem.gamma_eigenvalues(forceconstants.second, n_workers=2)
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
        eigensystem = _amorphous_eigensystem.gamma_eigensystem(second, n_workers=2)
    finally:
        second.value[...] = original
    _assert_eigensystem(eigensystem, *reference)


@pytest.mark.parametrize("n", [1, 63, 64, 65, 130])
def test_in_place_transpose_of_strided_square(n):
    buffer = np.arange((n + 1) * n, dtype=np.float64).reshape(n + 1, n)
    expected = buffer[1:].T.copy()
    head = buffer[0].copy()
    _amorphous_eigensystem._transpose_square(buffer[1:])
    np.testing.assert_array_equal(buffer[1:], expected)
    np.testing.assert_array_equal(buffer[0], head)


def test_driver_selection_bounds_workspace_by_the_allocation(monkeypatch):
    """The driver follows the allocation (RAM or cgroup limit) and resident bytes, never free memory."""
    allocation = [0]
    monkeypatch.setattr(_amorphous_eigensystem, "allocation_bytes", lambda: allocation[0])
    n = 1000
    allocation[0] = 3 * 8 * n * n
    assert _amorphous_eigensystem._select_driver(n, True, lp64=False) == "evd"
    assert _amorphous_eigensystem._select_driver(n, True, lp64=False, resident_bytes=8 * n * n) == "evr"
    allocation[0] = 8 * n * n
    assert _amorphous_eigensystem._select_driver(n, True, lp64=False) == "evr"
    assert _amorphous_eigensystem._select_driver(n, False, lp64=False) == "evd"
    # The LP64 dsyevd workspace 1+6n+2n^2 overflows int32 above n=32766.
    allocation[0] = 1 << 60
    assert _amorphous_eigensystem._select_driver(32766, True, lp64=True) == "evd"
    assert _amorphous_eigensystem._select_driver(32767, True, lp64=True) == "evr"
    assert _amorphous_eigensystem._select_driver(32767, True, lp64=False) == "evd"


_REAL_MKL = _amorphous_eigensystem._MKL.load()


def _largest_components_are_positive(vectors: np.ndarray) -> bool:
    columns = np.arange(vectors.shape[1])
    return bool(np.all(vectors[np.argmax(np.abs(vectors), axis=0), columns] > 0))


def _gauge_bound(eigenvalues: np.ndarray, norm: float) -> np.ndarray:
    """Per-mode eigenvector perturbation bound ``C * eps * ||D|| / gap`` (C = 100)."""
    gaps = np.diff(eigenvalues)
    gap = np.minimum(np.r_[np.inf, gaps], np.r_[gaps, np.inf])
    return 100 * np.finfo(np.float64).eps * norm / gap


def _solve(forceconstants, monkeypatch, backend, driver, n_workers=2):
    if backend == "MKL" and _REAL_MKL is None:
        pytest.skip("MKL is not installed")
    with monkeypatch.context() as patch:
        patch.setenv(_amorphous_eigensystem.BACKEND_VARIABLE, backend.lower())
        patch.setattr(
            _amorphous_eigensystem, "_select_driver",
            lambda n, vectors, lp64, resident_bytes=0: driver if vectors else "evd",
        )
        return _amorphous_eigensystem.gamma_eigensystem(forceconstants.second, n_workers=n_workers)


@pytest.mark.parametrize("driver", ["evd", "evr"])
@pytest.mark.parametrize("backend", ["SciPy", "MKL"])
def test_backends_and_drivers_share_a_gauge_and_repeat_bitwise(forceconstants, reference, monkeypatch, backend,
                                                               driver):
    first = _solve(forceconstants, monkeypatch, backend, driver)
    np.testing.assert_array_equal(_solve(forceconstants, monkeypatch, backend, driver), first)
    _assert_eigensystem(first, *reference)
    assert _largest_components_are_positive(first[1:])
    baseline = _solve(forceconstants, monkeypatch, "SciPy", "evd")
    bound = _gauge_bound(baseline[0], np.linalg.norm(reference[0], 2))
    resolved = np.isfinite(bound) & (bound < 1e-2)
    assert resolved.sum() > 0.9 * bound.size
    difference = np.max(np.abs(first[1:] - baseline[1:]), axis=0)
    assert np.all(difference[resolved] <= bound[resolved]), np.max(difference[resolved] / bound[resolved])


def test_column_sign_convention_takes_the_first_largest_component():
    vectors = np.array([[1.0, -3.0, 2.0], [-2.0, 3.0, -2.0], [0.5, 0.0, 1.0]])
    _amorphous_eigensystem.fix_column_signs(vectors)
    np.testing.assert_array_equal(vectors, [[-1.0, 3.0, 2.0], [2.0, -3.0, -2.0], [-0.5, 0.0, 1.0]])


_MAPPED_LIBRARIES = """
import sys
import numpy as np
from kaldo.forceconstants import ForceConstants
from kaldo.controllers import _amorphous_eigensystem


def mapped():
    return {line.split()[-1].rsplit("/", 1)[-1] for line in open("/proc/self/maps") if "mkl" in line or "iomp5" in line}


second = ForceConstants.from_folder(folder=sys.argv[1], format="numpy", supercell=(1, 1, 1),
                                    is_acoustic_sum=True, only_second=True).second
before = mapped()
_amorphous_eigensystem.gamma_eigensystem(second, n_workers=1)
print(sorted(mapped() - before))
"""


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc/self/maps")
@pytest.mark.parametrize("choice", ["scipy", "auto"])
def test_backend_variable_controls_which_runtime_is_loaded(choice):
    """With ``scipy`` the solve maps no MKL or Intel OpenMP library; ``auto`` maps MKL when it is installed.

    Only libraries loaded by the solve count: NumPy or SciPy may be linked to MKL themselves.
    """
    environment = dict(os.environ, **{_amorphous_eigensystem.BACKEND_VARIABLE: choice})
    completed = subprocess.run(
        [sys.executable, "-c", _MAPPED_LIBRARIES, str(_FIXTURE)], env=environment, capture_output=True,
        text=True, check=True, cwd=Path(__file__).resolve().parents[2],
    )
    mapped = completed.stdout.strip().splitlines()[-1]
    if choice == "scipy":
        assert mapped == "[]"
    elif _REAL_MKL is not None and "libmkl_rt" not in str(_numpy_mapped_libraries()):
        assert "libmkl_rt" in mapped


def _numpy_mapped_libraries() -> set:
    """MKL or Intel OpenMP libraries already mapped into this process (for example by NumPy)."""
    return {line.split()[-1] for line in open("/proc/self/maps") if "mkl" in line or "iomp5" in line}


@pytest.fixture
def without_mkl(monkeypatch):
    """Make oneMKL appear not installed."""
    monkeypatch.setattr(_amorphous_eigensystem._MKL, "_instance", None)
    monkeypatch.setattr(_amorphous_eigensystem._MKL, "_failed", True)


def test_required_mkl_that_cannot_be_loaded_raises(forceconstants, monkeypatch, without_mkl):
    monkeypatch.setenv(_amorphous_eigensystem.BACKEND_VARIABLE, "mkl")
    with pytest.raises(ImportError, match="KALDO_GAMMA_LAPACK=mkl"):
        _amorphous_eigensystem.gamma_eigensystem(forceconstants.second, n_workers=1)


@pytest.mark.parametrize("value", ["openblas", "MKL64", "1"])
def test_unknown_backend_value_raises(forceconstants, monkeypatch, value):
    monkeypatch.setenv(_amorphous_eigensystem.BACKEND_VARIABLE, value)
    with pytest.raises(ValueError, match="auto, scipy, mkl"):
        _amorphous_eigensystem.gamma_eigensystem(forceconstants.second, n_workers=1)


@pytest.mark.parametrize("value", [None, "", "auto", " Auto "])
def test_auto_falls_back_to_scipy_without_mkl(forceconstants, reference, monkeypatch, without_mkl, value):
    if value is None:
        monkeypatch.delenv(_amorphous_eigensystem.BACKEND_VARIABLE, raising=False)
    else:
        monkeypatch.setenv(_amorphous_eigensystem.BACKEND_VARIABLE, value)
    calls = []
    scipy_solve = _amorphous_eigensystem._scipy_solve
    monkeypatch.setattr(
        _amorphous_eigensystem, "_scipy_solve", lambda *args: calls.append(args[3]) or scipy_solve(*args),
    )
    _assert_eigensystem(_amorphous_eigensystem.gamma_eigensystem(forceconstants.second, n_workers=2), *reference)
    assert calls == ["evd"]


def _thread_settings():
    import numba
    from threadpoolctl import threadpool_info

    settings = [numba.get_num_threads()] + sorted(
        (pool["internal_api"], pool["num_threads"]) for pool in threadpool_info()
    )
    if _REAL_MKL is not None:
        settings.append(_REAL_MKL.library.MKL_Get_Max_Threads())
    return settings


@pytest.mark.parametrize("fails", [False, True])
@pytest.mark.parametrize("backend", ["SciPy", "MKL"])
def test_native_thread_settings_are_restored(forceconstants, monkeypatch, backend, fails):
    if backend == "MKL" and _REAL_MKL is None:
        pytest.skip("MKL is not installed")
    monkeypatch.setenv(_amorphous_eigensystem.BACKEND_VARIABLE, backend.lower())
    if fails:
        monkeypatch.setattr(_amorphous_eigensystem, "_transpose_square", Mock(side_effect=RuntimeError("late")))
    before = _thread_settings()
    if fails:
        with pytest.raises(RuntimeError, match="late"):
            _amorphous_eigensystem.gamma_eigensystem(forceconstants.second, n_workers=3)
    else:
        _amorphous_eigensystem.gamma_eigensystem(forceconstants.second, n_workers=3)
    assert _thread_settings() == before


def test_scipy_lapack_failure_propagates(forceconstants, monkeypatch):
    monkeypatch.setenv(_amorphous_eigensystem.BACKEND_VARIABLE, "scipy")
    dsyevd = _amorphous_eigensystem.lapack.dsyevd
    monkeypatch.setattr(
        _amorphous_eigensystem.lapack, "dsyevd", lambda *args, **kwargs: (*dsyevd(*args, **kwargs)[:2], 7),
    )
    with pytest.raises(np.linalg.LinAlgError, match="dsyevd failed with info=7"):
        _amorphous_eigensystem.gamma_eigensystem(forceconstants.second, n_workers=1)


@pytest.mark.parametrize("driver", ["evd", "evr"])
def test_mkl_lapack_failure_propagates(forceconstants, monkeypatch, driver):
    """A nonzero ``info`` from MKL raises instead of returning the unfinished buffer."""
    def failing(*args):
        args[-1]._obj.value = 3

    library = SimpleNamespace(
        dsyevd_64=failing, dsyevr_64=failing, MKL_Set_Num_Threads_Local=Mock(return_value=0),
    )
    monkeypatch.setenv(_amorphous_eigensystem.BACKEND_VARIABLE, "mkl")
    monkeypatch.setattr(_amorphous_eigensystem._MKL, "_instance", _amorphous_eigensystem._MKL(library))
    monkeypatch.setattr(
        _amorphous_eigensystem, "_select_driver", lambda n, vectors, lp64, resident_bytes=0: driver,
    )
    with pytest.raises(np.linalg.LinAlgError, match=f"MKL dsy{driver} failed with info=3"):
        _amorphous_eigensystem.gamma_eigensystem(forceconstants.second, n_workers=1)


def test_mkl_internal_allocation_failure_is_a_memory_error(forceconstants, monkeypatch):
    def out_of_memory(*args):
        args[-1]._obj.value = -1011

    library = SimpleNamespace(
        dsyevd_64=out_of_memory, dsyevr_64=out_of_memory, MKL_Set_Num_Threads_Local=Mock(return_value=0),
    )
    monkeypatch.setenv(_amorphous_eigensystem.BACKEND_VARIABLE, "mkl")
    monkeypatch.setattr(_amorphous_eigensystem._MKL, "_instance", _amorphous_eigensystem._MKL(library))
    with pytest.raises(MemoryError, match=r"MKL dsyevd for n=96 .* allocation budget"):
        _amorphous_eigensystem.gamma_eigensystem(forceconstants.second, n_workers=1)


def test_failed_workspace_allocation_raises_without_switching_driver(forceconstants, monkeypatch):
    calls = []

    def failing_solve(a, vectors, workers, driver):
        calls.append(driver)
        raise MemoryError

    monkeypatch.setenv(_amorphous_eigensystem.BACKEND_VARIABLE, "scipy")
    monkeypatch.setattr(_amorphous_eigensystem, "_scipy_solve", failing_solve)
    with pytest.raises(MemoryError, match=r"SciPy dsyevd for n=96 .* bytes .* allocation budget \d+ bytes"):
        _amorphous_eigensystem.gamma_eigensystem(forceconstants.second, n_workers=1)
    assert calls == ["evd"]


@pytest.mark.parametrize("shape,dtype", [(1, np.float64), ((7, 9), np.float64), (130, np.int64)])
def test_work_buffers_are_64_byte_aligned(shape, dtype):
    for _ in range(8):
        buffer = _amorphous_eigensystem._aligned_empty(shape, dtype)
        assert buffer.ctypes.data % 64 == 0 and buffer.shape == np.empty(shape).shape and buffer.dtype == dtype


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


def test_live_eigensystem_is_shared_and_released_with_its_last_user():
    import gc
    import weakref

    second = _fresh_second()
    harmonic = HarmonicWithQ(q_point=np.zeros(3), second=second, storage="memory", is_amorphous=True)
    first = harmonic._eigensystem
    harmonic_ref = weakref.ref(harmonic)
    del harmonic
    gc.collect()
    assert harmonic_ref() is None, "the cache must not retain HarmonicWithQ"
    other = HarmonicWithQ(q_point=np.zeros(3), second=second, storage="memory", is_amorphous=True)
    assert other._eigensystem is first
    eigenvalues = other.calculate_eigensystem(only_eigenvals=True)
    np.testing.assert_array_equal(eigenvalues, first[0])
    assert not np.shares_memory(eigenvalues, first)
    first_ref = weakref.ref(first)
    del first, other
    gc.collect()
    assert first_ref() is None and shared_gamma_eigensystem(second) is None
    key, reference = second._gamma_eigensystem_cache
    assert all(isinstance(part, str) for part in key) and isinstance(reference, weakref.ref)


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
    for name in actual:
        scale = np.max(np.abs(expected[name]))
        np.testing.assert_allclose(actual[name], expected[name], rtol=0, atol=1e-12 * scale, err_msg=name)
        assert not np.allclose(actual[name], before[name], rtol=1e-6, atol=0), name
    del live


def test_source_digest_streams_non_contiguous_ifc2_without_a_full_copy(monkeypatch):
    from hashlib import sha256

    from kaldo.observables import secondorder

    monkeypatch.setattr(secondorder, "_DIGEST_BLOCK_BYTES", 4096)
    value = _synthetic_second("F", translations=3, n_atoms=40).value
    expected = sha256(str(value.shape).encode() + np.ascontiguousarray(value).tobytes()).hexdigest()[:16]
    tracemalloc.start()
    try:
        actual = secondorder._ifc2_source_digest(value)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert actual == expected
    assert peak < value.nbytes / 10, (peak, value.nbytes)


def test_phonons_view_the_gamma_eigensystem(forceconstants):
    phonons = Phonons(forceconstants=forceconstants, kpts=(1, 1, 1), temperature=300.0, storage="memory", n_workers=2)
    eigensystem = phonons._eigensystem
    assert eigensystem.shape == (1, phonons.n_modes + 1, phonons.n_modes)
    harmonic = _harmonic(forceconstants)
    assert np.shares_memory(eigensystem, harmonic._eigensystem)
    np.testing.assert_array_equal(phonons.eigenvalues[0], eigensystem[0, 0])
    np.testing.assert_allclose(
        phonons.frequency[0], np.sign(eigensystem[0, 0]) * np.sqrt(np.abs(eigensystem[0, 0])) / (2 * np.pi),
        rtol=1e-14, atol=0,
    )


def _count_solves(monkeypatch) -> dict:
    """Count eigenvalue-only and full Gamma solves from here on."""
    counts = {"eigenvalues": 0, "eigensystem": 0}
    for name, key in (("gamma_eigenvalues", "eigenvalues"), ("gamma_eigensystem", "eigensystem")):
        def counted(*args, _original=getattr(_amorphous_eigensystem, name), _key=key, **kwargs):
            counts[_key] += 1
            return _original(*args, **kwargs)

        monkeypatch.setattr(_amorphous_eigensystem, name, counted)
    return counts


@pytest.mark.parametrize("storage", ["numpy", "hdf5", "formatted"])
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


@pytest.mark.parametrize("block", [1, 7, 96, 500])
def test_blocked_participation_ratio(forceconstants, block):
    vectors = _amorphous_eigensystem.gamma_eigensystem(forceconstants.second, n_workers=2)[1:]
    n_atoms = vectors.shape[0] // 3
    atomic = np.sum(vectors.T.reshape(-1, n_atoms, 3) ** 2, axis=2)
    expected = 1 / (np.sum(atomic ** 2, axis=1) * n_atoms)
    actual = _amorphous_eigensystem.participation_ratio(vectors, block=block)
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=0)
