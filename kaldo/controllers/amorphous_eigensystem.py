"""Private real float64 Gamma eigensolver for amorphous dynamical matrices.

The amorphous Gamma dynamical matrix is real, so it is assembled once from the
IFC2 source directly into the output buffer and diagonalized in place with a
multithreaded LAPACK divide-and-conquer driver, or with MRRR when the 2n^2
divide-and-conquer workspace does not fit in the allocation. The environment
variable ``KALDO_GAMMA_LAPACK`` selects the backend: ``auto`` (default) uses
ILP64 oneMKL when it can be loaded and SciPy's LAPACK otherwise, ``scipy``
never loads MKL, and ``mkl`` requires it. Only the lower triangle in C order
is read, matching the historical TensorFlow solver for finite-difference IFCs
that are not exactly symmetric.
"""

import ctypes
import ctypes.util
import os
import sys

import ase.units as units
import numba
import numpy as np
from scipy.linalg import lapack
from threadpoolctl import threadpool_limits

from kaldo.helpers.logger import get_logger
from kaldo.parallel import worker_count
from kaldo.parallel.memory import allocation_bytes

_logging = get_logger()
_EV_TO_TENJOVERMOL = units.mol / (10 * units.J)
_INT32_MAX = np.iinfo(np.int32).max
_TILE = 64
# Share of the allocation (RAM or cgroup limit) that the eigensolver may fill.
_ALLOCATION_FRACTION = 0.9
_ALIGNMENT = 64
_PR_BLOCK = 256
BACKEND_VARIABLE = "KALDO_GAMMA_LAPACK"
# MKL LAPACK reports an internal allocation failure as info = -1011.
_MKL_MEMORY_ERROR = -1011
_BACKENDS = ("auto", "scipy", "mkl")


def is_eligible(second, distance_threshold, is_nac) -> bool:
    """Whether the dense real route reproduces this harmonic request."""
    value = getattr(second, "value", None)
    return (
        not is_nac and distance_threshold is None and type(value) is np.ndarray
        and value.dtype == np.float64 and value.ndim == 6 and value.shape[0] == 1
        and value.shape[1:3] == value.shape[4:6] and value.shape[2] == 3
    )


@numba.njit(parallel=True, nogil=True)
def _fill_dynamical_matrix(value, inverse_sqrt_mass, sqrt_mass, scale, out):
    """Mass-weight ``value(N,3,S,N,3)`` eV/A^2 into ``out(3N,3N)`` (rad/ps)^2.

    ``value`` is indexed in place, whatever its strides, so no copy of the
    IFC2 is made. Element arithmetic matches ``SecondOrder.calculate_dynmat``
    followed by the Gamma sum over literal translations ``S`` in ascending
    order.
    """
    n_atoms = value.shape[0]
    n_translations = value.shape[2]
    for row in numba.prange(3 * n_atoms):
        atom, alpha = row // 3, row % 3
        left = inverse_sqrt_mass[row]
        for other in range(n_atoms):
            for beta in range(3):
                column = 3 * other + beta
                total = 0.0
                for translation in range(n_translations):
                    total += ((value[atom, alpha, translation, other, beta] * left) / sqrt_mass[column]) * scale
                out[row, column] = total


@numba.njit(parallel=True, nogil=True)
def _transpose_tiles(a, tiles, tile):
    """Swap the ``tiles(m,2)`` upper tile pairs of square ``a`` with their mirrors."""
    n = a.shape[0]
    for pair in numba.prange(tiles.shape[0]):
        i0 = tiles[pair, 0] * tile
        j0 = tiles[pair, 1] * tile
        i1 = min(i0 + tile, n)
        j1 = min(j0 + tile, n)
        for i in range(i0, i1):
            for j in range(max(j0, i + 1), j1):
                swap = a[i, j]
                a[i, j] = a[j, i]
                a[j, i] = swap


def _transpose_square(a, tile=_TILE):
    """Transpose a square, possibly row-strided ``a`` in place."""
    tiles = np.argwhere(np.triu(np.ones(((a.shape[0] + tile - 1) // tile,) * 2, dtype=bool)))
    _transpose_tiles(a, tiles, tile)


@numba.njit(parallel=True, nogil=True)
def _fix_row_signs(a):
    """Flip each row of ``a`` so its first component of largest magnitude is positive."""
    for row in numba.prange(a.shape[0]):
        largest = 0
        for column in range(1, a.shape[1]):
            if abs(a[row, column]) > abs(a[row, largest]):
                largest = column
        if a[row, largest] < 0:
            for column in range(a.shape[1]):
                a[row, column] = -a[row, column]


def fix_column_signs(vectors):
    """Apply the eigenvector sign convention to real column eigenvectors ``(n, n)`` in place.

    Each column is flipped so that its component of largest magnitude is
    positive, the lowest index winning exact ties. The convention is not
    stable when two components agree to roundoff.
    """
    _fix_row_signs(vectors.T)
    return vectors


def _aligned_empty(shape, dtype=np.float64):
    """Uninitialized C-order array starting on a 64-byte boundary, for LAPACK work buffers.

    MKL may take different code paths for differently aligned buffers. The
    matrix itself is not realigned: its alignment did not change MKL results
    in measurements (n = 648 and 2000, 8 threads, both drivers).
    """
    dtype = np.dtype(dtype)
    size = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
    raw = np.empty(size + _ALIGNMENT, dtype=np.uint8)
    start = (-raw.ctypes.data) % _ALIGNMENT
    return raw[start:start + size].view(dtype).reshape(shape)


class _MKL:
    """Process-local ILP64 MKL ``dsyevd``/``dsyevr`` loaded with private symbol scope."""

    _instance = None
    _failed = False

    def __init__(self, library):
        self.library = library
        self.dsyevd = library.dsyevd_64
        self.dsyevr = library.dsyevr_64
        self.dsyevd.restype = self.dsyevr.restype = None
        self.set_threads = library.MKL_Set_Num_Threads_Local
        self.set_threads.restype = ctypes.c_int
        self.set_threads.argtypes = [ctypes.c_int]

    @classmethod
    def load(cls):
        if cls._instance is None and not cls._failed:
            cls._instance = cls._open()
            cls._failed = cls._instance is None
        return cls._instance

    @classmethod
    def _open(cls):
        library_dir = os.path.join(sys.prefix, "lib")
        names = ["libmkl_rt.so.2", "libmkl_rt.so", "libmkl_rt.2.dylib", "libmkl_rt.dylib"]
        # Environment prefix first (pip or conda ``mkl``), then the loader path (LD_LIBRARY_PATH, modules).
        candidates = [os.path.join(library_dir, name) for name in names] + names
        found = ctypes.util.find_library("mkl_rt")
        if found:
            candidates.append(found)
        for omp in ("libiomp5.so", "libiomp5.dylib"):
            path = os.path.join(library_dir, omp)
            if os.path.exists(path):
                try:
                    ctypes.CDLL(path)
                except OSError:
                    pass
        for candidate in candidates:
            if os.path.sep in candidate and not os.path.exists(candidate):
                continue
            try:
                return cls(ctypes.CDLL(candidate))
            except (OSError, AttributeError):
                continue
        return None

    def solve(self, a, vectors, workers, driver):
        """Diagonalize C-lower ``a`` in place; return eigenvalues."""
        n = a.shape[0]
        i64 = ctypes.c_int64
        ref = ctypes.byref
        w = _aligned_empty(n)
        info = i64(0)
        lda = i64(a.strides[0] // a.itemsize)
        query = np.empty(1, dtype=np.float64)
        iquery = np.empty(1, dtype=np.int64)

        def address(array):
            return array.ctypes.data_as(ctypes.c_void_p)

        if driver == "evd":
            jobz = ctypes.c_char_p(b"V" if vectors else b"N")

            def call(work, iwork):
                self.dsyevd(
                    jobz, ctypes.c_char_p(b"U"), ref(i64(n)), address(a), ref(lda), address(w),
                    address(work), ref(i64(work.size if work is not query else -1)), address(iwork),
                    ref(i64(iwork.size if iwork is not iquery else -1)), ref(info),
                )
        else:
            z = _aligned_empty((n, n))
            isuppz = _aligned_empty(2 * n, np.int64)
            found = i64(0)
            zero = ctypes.c_double(0.0)

            def call(work, iwork):
                self.dsyevr(
                    ctypes.c_char_p(b"V"), ctypes.c_char_p(b"A"), ctypes.c_char_p(b"U"), ref(i64(n)), address(a),
                    ref(lda), ref(zero), ref(zero), ref(i64(0)), ref(i64(0)), ref(zero), ref(found), address(w),
                    address(z), ref(i64(n)), address(isuppz), address(work),
                    ref(i64(work.size if work is not query else -1)), address(iwork),
                    ref(i64(iwork.size if iwork is not iquery else -1)), ref(info),
                )
        previous = self.set_threads(workers)
        try:
            call(query, iquery)
            if info.value == 0:
                call(_aligned_empty(int(query[0])), _aligned_empty(int(iquery[0]), np.int64))
        finally:
            self.set_threads(previous)
        if info.value == _MKL_MEMORY_ERROR:
            raise MemoryError(f"MKL dsy{driver} could not allocate internal workspace (info={info.value})")
        if info.value != 0:
            raise np.linalg.LinAlgError(f"MKL dsy{driver} failed with info={info.value}")
        if driver == "evr":
            # Column-major z(n,n) holds eigenvector k in its C row k, as dsyevd leaves it in ``a``.
            a[...] = z
        return w


def _scipy_solve(a, vectors, workers, driver):
    """Diagonalize C-lower ``a`` with SciPy LAPACK; return eigenvalues."""
    n = a.shape[0]
    with threadpool_limits(workers, user_api="blas"):
        # The wrappers default to minimal workspace, which forces an unblocked
        # BLAS2 tridiagonal reduction; query the blocked optimum instead.
        if driver == "evd":
            lwork, liwork, info = lapack.dsyevd_lwork(n, compute_v=int(vectors), lower=0)
            if info == 0:
                w, v, info = lapack.dsyevd(
                    a.T, compute_v=int(vectors), lower=0, lwork=int(lwork), liwork=int(liwork), overwrite_a=1,
                )
        else:
            lwork, liwork, info = lapack.dsyevr_lwork(n, lower=0)
            if info == 0:
                w, v, _, _, info = lapack.dsyevr(
                    a.T, compute_v=1, lower=0, lwork=int(lwork), liwork=int(liwork), overwrite_a=1,
                )
    if info != 0:
        raise np.linalg.LinAlgError(f"LAPACK dsy{driver} failed with info={info}")
    if vectors and not np.shares_memory(v, a):
        a.T[...] = v
    return w


def _workspace_bytes(n, vectors, driver):
    """Bytes the driver allocates beyond the matrix: LAPACK work arrays and, for ``evr``, its eigenvectors."""
    if driver == "evd":
        return 8 * (1 + 6 * n + 2 * n * n) + 8 * (3 + 5 * n) if vectors else 8 * (2 * n + 1) + 8
    return 8 * (n * n + 26 * n) + 8 * (2 * n + 10 * n)


def _select_driver(n, vectors, lp64, resident_bytes=0):
    """Choose divide and conquer unless its 2n^2 workspace does not fit in the allocation.

    The allocation is the node's RAM or the job's cgroup memory limit, never
    free memory, so the choice repeats for the same inputs on the same
    allocation. ``resident_bytes`` counts the planned output matrix and IFC2.
    ``dsyevr`` needs a separate n^2 eigenvector array instead, about half the
    ``dsyevd`` workspace. SciPy's LP64 ``dsyevd`` workspace is addressable
    only below about 32767 modes.

    Raises
    ------
    MemoryError
        If the smallest applicable driver would exceed the whole allocation.
        Exceeding only the budget logs a warning instead.
    """
    allocation = allocation_bytes()
    budget = _ALLOCATION_FRACTION * allocation
    fits_lp64 = not lp64 or 1 + 6 * n + 2 * n * n <= _INT32_MAX
    driver = "evd"
    if vectors and (not fits_lp64 or resident_bytes + _workspace_bytes(n, vectors, driver) > budget):
        driver = "evr"
    needed = resident_bytes + _workspace_bytes(n, vectors, driver)
    if needed > allocation:
        raise MemoryError(
            f"Amorphous Gamma eigensolver: dsy{driver} for n={n} needs about {needed} bytes including {resident_bytes} "
            f"resident bytes, more than the {allocation}-byte allocation (RAM or cgroup limit)"
        )
    if needed > budget:
        _logging.warning(
            "Amorphous Gamma eigensolver: dsy%s for n=%d needs about %d bytes, above the %d-byte budget "
            "(%.0f%% of the allocation); the solve may run out of memory", driver, n, needed, int(budget),
            100 * _ALLOCATION_FRACTION,
        )
    return driver


def _load_backend():
    """Return the loaded MKL wrapper, or None for SciPy, as ``KALDO_GAMMA_LAPACK`` requests.

    The variable is read at every solve. Unset or empty means ``auto``.

    Raises
    ------
    ValueError
        If the variable has a value other than ``auto``, ``scipy`` or ``mkl``.
    ImportError
        If ``mkl`` is requested and oneMKL cannot be loaded.
    """
    choice = os.environ.get(BACKEND_VARIABLE, "").strip().lower() or "auto"
    if choice not in _BACKENDS:
        raise ValueError(
            f"{BACKEND_VARIABLE}={os.environ[BACKEND_VARIABLE]!r} is not one of {', '.join(_BACKENDS)}"
        )
    if choice == "scipy":
        return None
    mkl = _MKL.load()
    if mkl is None and choice == "mkl":
        raise ImportError(
            f"{BACKEND_VARIABLE}=mkl, but the oneMKL runtime (libmkl_rt) could not be loaded; "
            "install it with `pip install kaldo[mkl]` or a conda `mkl` package, or unset the variable"
        )
    return mkl


def _diagonalize(a, vectors, workers, resident_bytes, *, mkl, driver):
    """Return eigenvalues; with ``vectors`` leave column eigenvectors in ``a``, sign convention applied.

    Raises
    ------
    MemoryError
        If the chosen driver cannot allocate its workspace. The driver is not
        switched at run time; the message reports the driver, its workspace,
        and the allocation budget.
    """
    n = a.shape[0]
    backend = "MKL" if mkl is not None else "SciPy"
    _logging.info("Amorphous Gamma eigensolver: %s dsy%s, n=%d, workers=%d", backend, driver, n, workers)
    previous = numba.get_num_threads()
    numba.set_num_threads(min(workers, numba.config.NUMBA_NUM_THREADS))
    try:
        try:
            if mkl is not None:
                w = mkl.solve(a, vectors, workers, driver)
            else:
                w = _scipy_solve(a, vectors, workers, driver)
        except MemoryError as error:
            raise MemoryError(
                f"Amorphous Gamma eigensolver: {backend} dsy{driver} for n={n} could not allocate its "
                f"workspace of about {_workspace_bytes(n, vectors, driver)} bytes beside {resident_bytes} "
                f"resident bytes; allocation budget {int(_ALLOCATION_FRACTION * allocation_bytes())} bytes"
            ) from error
        if vectors:
            # LAPACK leaves eigenvector k in C row k: fix its sign, then transpose to columns.
            _fix_row_signs(a)
            _transpose_square(a)
    finally:
        numba.set_num_threads(previous)
    return w


def _assemble(second, out, workers):
    value = second.value[0]
    masses = np.repeat(np.asarray(second.atoms.get_masses(), dtype=np.float64), 3)
    sqrt_mass = np.sqrt(masses)
    inverse_sqrt_mass = 1 / sqrt_mass
    previous = numba.get_num_threads()
    numba.set_num_threads(min(workers, numba.config.NUMBA_NUM_THREADS))
    try:
        _fill_dynamical_matrix(value, inverse_sqrt_mass, sqrt_mass, _EV_TO_TENJOVERMOL, out)
    finally:
        numba.set_num_threads(previous)


def _gamma(second, n_workers, vectors):
    """Preflight memory, assemble and solve either real Gamma request."""
    workers = worker_count(n_workers)
    n = second.value.shape[1] * 3
    shape = (n + int(vectors), n)
    resident_bytes = 8 * shape[0] * n + second.value.nbytes
    mkl = _load_backend()
    driver = _select_driver(n, vectors, lp64=mkl is None, resident_bytes=resident_bytes)
    output = np.empty(shape, dtype=np.float64)
    matrix = output[1:] if vectors else output
    _assemble(second, matrix, workers)
    eigenvalues = _diagonalize(matrix, vectors, workers, resident_bytes, mkl=mkl, driver=driver)
    if vectors:
        output[0] = eigenvalues
        return output
    return eigenvalues


def gamma_eigensystem(second, n_workers=1) -> np.ndarray:
    """Return ``(n+1, n)``: eigenvalues (rad/ps)^2 above column eigenvectors."""
    return _gamma(second, n_workers, vectors=True)


def participation_ratio(eigenvectors, block=_PR_BLOCK) -> np.ndarray:
    """Return ``(n,)`` atomic participation of real column eigenvectors ``(n,n)``.

    Equals ``1 / (N sum_i (sum_a e_ia^2)^2)`` for N atoms, evaluated over column
    blocks so that only an ``(n, block)`` temporary is created.
    """
    n = eigenvectors.shape[1]
    n_atoms = eigenvectors.shape[0] // 3
    ratio = np.empty(n, dtype=np.float64)
    for start in range(0, n, block):
        columns = eigenvectors[:, start:start + block]
        atomic = np.square(columns).reshape(n_atoms, 3, -1).sum(axis=1)
        ratio[start:start + block] = 1 / (np.square(atomic).sum(axis=0) * n_atoms)
    return ratio


def gamma_eigenvalues(second, n_workers=1) -> np.ndarray:
    """Return ascending Gamma eigenvalues ``(n,)`` in (rad/ps)^2."""
    return _gamma(second, n_workers, vectors=False)
