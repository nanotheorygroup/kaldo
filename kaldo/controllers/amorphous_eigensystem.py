"""Private real float64 Gamma eigensolver for amorphous dynamical matrices.

The amorphous Gamma dynamical matrix is real, so it is assembled once from the
IFC2 source directly into the output buffer and diagonalized with SciPy's
LAPACK divide-and-conquer driver (``dsyevd``), or with MRRR (``dsyevr``) when
the ``2n^2`` divide-and-conquer workspace exceeds the memory budget or LP64
``int32`` indexing limit. Only the lower triangle in C order is read, matching
the historical TensorFlow solver for finite-difference IFCs that are not
exactly symmetric. BLAS/LAPACK thread count comes from the launch environment.
"""

import ase.units as units
import numpy as np
from scipy.linalg import lapack

from kaldo.helpers.logger import get_logger
from kaldo.parallel.memory import allocation_bytes

_logging = get_logger()
_EV_TO_TENJOVERMOL = units.mol / (10 * units.J)
_INT32_MAX = np.iinfo(np.int32).max
_TILE = 64
_ASSEMBLE_ATOM_BLOCK = 64
# Share of the allocation (RAM or cgroup limit) that the eigensolver may fill.
_ALLOCATION_FRACTION = 0.9
_PR_BLOCK = 256


def _validated_masses(second, n_atoms: int) -> np.ndarray | None:
    """Return float64 atomic masses of shape ``(n_atoms,)`` if finite and positive, else None."""
    atoms = getattr(second, "atoms", None)
    if atoms is None or len(atoms) != n_atoms:
        return None
    masses = np.asarray(atoms.get_masses(), dtype=np.float64)
    if masses.shape != (n_atoms,) or not np.all(np.isfinite(masses)) or not np.all(masses > 0):
        return None
    return masses


def is_eligible(second, distance_threshold, is_nac) -> bool:
    """Whether the dense real route reproduces this harmonic request."""
    if is_nac or distance_threshold is not None:
        return False
    value = getattr(second, "value", None)
    if (
        type(value) is not np.ndarray
        or value.dtype != np.float64
        or value.ndim != 6
        or value.shape[0] != 1
    ):
        return False
    atoms = getattr(second, "atoms", None)
    if atoms is None:
        return False
    n_atoms = len(atoms)
    if n_atoms <= 0:
        return False
    support = getattr(second, "translation_support", None)
    expected_translations = support.size if support is not None else value.shape[3]
    if expected_translations <= 0 or value.shape != (1, n_atoms, 3, expected_translations, n_atoms, 3):
        return False
    return _validated_masses(second, n_atoms) is not None


def _transpose_square(a: np.ndarray, tile: int = _TILE) -> None:
    """Transpose a square, possibly row-strided ``a`` in place."""
    n = a.shape[0]
    for i0 in range(0, n, tile):
        i1 = min(i0 + tile, n)
        diagonal = a[i0:i1, i0:i1]
        diagonal[...] = diagonal.T.copy()
        for j0 in range(i0 + tile, n, tile):
            j1 = min(j0 + tile, n)
            upper = a[i0:i1, j0:j1].copy()
            a[i0:i1, j0:j1] = a[j0:j1, i0:i1].T
            a[j0:j1, i0:i1] = upper.T


def fix_column_signs(vectors: np.ndarray) -> np.ndarray:
    """Apply the eigenvector sign convention to real column eigenvectors ``(n, n)`` in place.

    Each column is flipped so that its component of largest magnitude is
    positive, the lowest index winning exact ties. The convention is not
    stable when two components agree to roundoff.
    """
    n_cols = vectors.shape[1]
    for start in range(0, n_cols, _PR_BLOCK):
        block = vectors[:, start:start + _PR_BLOCK]
        largest = np.argmax(np.abs(block), axis=0)
        flips = block[largest, np.arange(block.shape[1])] < 0
        if np.any(flips):
            block[:, flips] *= -1.0
    return vectors


def _scipy_solve(a: np.ndarray, vectors: bool, driver: str) -> np.ndarray:
    """Diagonalize C-lower ``a`` with SciPy LAPACK; return eigenvalues.

    ``a.T`` presents the C-order lower triangle as a Fortran-order upper
    triangle (``lower=0``), matching TensorFlow's lower-triangle convention
    without copying the matrix.
    """
    n = a.shape[0]
    # Query the blocked optimal workspace instead of the unblocked minimal default.
    if driver == "evd":
        lwork, liwork, info = lapack.dsyevd_lwork(n, compute_v=int(vectors), lower=0)
        if info == 0:
            w, v, info = lapack.dsyevd(
                a.T,
                compute_v=int(vectors),
                lower=0,
                lwork=int(lwork),
                liwork=int(liwork),
                overwrite_a=1,
            )
    else:
        lwork, liwork, info = lapack.dsyevr_lwork(n, lower=0)
        if info == 0:
            w, v, _, _, info = lapack.dsyevr(
                a.T,
                compute_v=1,
                lower=0,
                lwork=int(lwork),
                liwork=int(liwork),
                overwrite_a=1,
            )
    if info != 0:
        raise np.linalg.LinAlgError(f"LAPACK dsy{driver} failed with info={info}")
    if vectors and not np.shares_memory(v, a):
        a.T[...] = v
    return w


def _workspace_bytes(n: int, vectors: bool, driver: str) -> int:
    """Bytes the driver allocates beyond the matrix: queried LAPACK work arrays and, for ``evr``, its eigenvectors."""
    if driver == "evd":
        work = (1 + 6 * n + 2 * n * n) if vectors else (2 * n + 1)
        iwork = (3 + 5 * n) if vectors else 1
        if work <= _INT32_MAX:
            lwork, liwork, info = lapack.dsyevd_lwork(n, compute_v=int(vectors), lower=0)
            if info == 0:
                work = max(work, int(lwork))
                iwork = max(iwork, int(liwork))
        return 8 * work + 4 * iwork
    work = 26 * n
    iwork = 10 * n
    if n <= _INT32_MAX // 26:
        lwork, liwork, info = lapack.dsyevr_lwork(n, lower=0)
        if info == 0:
            work = max(work, int(lwork))
            iwork = max(iwork, int(liwork))
    vec_bytes = 8 * n * n if vectors else 0
    return vec_bytes + 8 * work + 4 * (2 * n + iwork)


def _select_driver(n: int, vectors: bool, resident_bytes: int = 0) -> str:
    """Choose divide and conquer unless its ``2n^2`` workspace does not fit in the allocation or LP64 limit.

    The allocation is the node's RAM or the job's cgroup memory limit, never
    free memory, so the choice repeats for the same inputs on the same
    allocation. ``resident_bytes`` counts the planned output matrix and IFC2.
    ``dsyevr`` needs a separate ``n^2`` eigenvector array instead, about half
    the ``dsyevd`` workspace. SciPy's LP64 ``dsyevd`` workspace is addressable
    only up to 32766 modes.

    Raises
    ------
    MemoryError
        If the smallest applicable driver would exceed the whole allocation.
        Exceeding only the budget logs a warning instead.
    """
    allocation = allocation_bytes()
    budget = _ALLOCATION_FRACTION * allocation
    fits_lp64 = 1 + 6 * n + 2 * n * n <= _INT32_MAX
    driver = "evd"
    if vectors and (not fits_lp64 or resident_bytes + _workspace_bytes(n, vectors, driver) > budget):
        driver = "evr"
    needed = resident_bytes + _workspace_bytes(n, vectors, driver)
    if needed > allocation:
        raise MemoryError(
            f"Amorphous Gamma eigensolver: dsy{driver} for n={n} needs about {needed} bytes "
            f"including {resident_bytes} resident bytes, more than the {allocation}-byte allocation "
            "(RAM or cgroup limit)"
        )
    if needed > budget:
        _logging.warning(
            "Amorphous Gamma eigensolver: dsy%s for n=%d needs about %d bytes, above the %d-byte budget "
            "(%.0f%% of the allocation); the solve may run out of memory",
            driver,
            n,
            needed,
            int(budget),
            100 * _ALLOCATION_FRACTION,
        )
    return driver


def _diagonalize(a: np.ndarray, vectors: bool, resident_bytes: int, *, driver: str) -> np.ndarray:
    """Return eigenvalues; with ``vectors`` leave column eigenvectors in ``a``, sign convention applied.

    Raises
    ------
    MemoryError
        If the chosen driver cannot allocate its workspace.
    """
    n = a.shape[0]
    _logging.info("Amorphous Gamma eigensolver: SciPy dsy%s, n=%d", driver, n)
    try:
        w = _scipy_solve(a, vectors, driver)
    except MemoryError as error:
        raise MemoryError(
            f"Amorphous Gamma eigensolver: SciPy dsy{driver} for n={n} could not allocate its "
            f"workspace of about {_workspace_bytes(n, vectors, driver)} bytes beside {resident_bytes} "
            f"resident bytes; allocation budget {int(_ALLOCATION_FRACTION * allocation_bytes())} bytes"
        ) from error
    if vectors:
        # LAPACK leaves eigenvector k in C row k: transpose to columns, then fix column signs.
        _transpose_square(a)
        fix_column_signs(a)
    return w


def _assemble(second, out: np.ndarray) -> None:
    """Mass-weight ``second.value[0]`` (eV/A^2) into ``out(3N, 3N)`` (rad/ps)^2 without copying IFC2."""
    value = second.value[0]
    n_atoms = value.shape[0]
    n_modes = 3 * n_atoms
    masses = _validated_masses(second, n_atoms)
    if masses is None:
        raise ValueError("amorphous Gamma eigensolver requires finite positive atomic masses matching IFC2")
    sqrt_mass = np.sqrt(np.repeat(masses, 3))
    inverse_sqrt_mass = 1.0 / sqrt_mass
    for atom_start in range(0, n_atoms, _ASSEMBLE_ATOM_BLOCK):
        atom_stop = min(n_atoms, atom_start + _ASSEMBLE_ATOM_BLOCK)
        slab = value[atom_start:atom_stop].sum(axis=2, dtype=np.float64).reshape(-1, n_modes)
        row_start, row_stop = 3 * atom_start, 3 * atom_stop
        slab *= inverse_sqrt_mass[row_start:row_stop, None]
        slab /= sqrt_mass[None, :]
        slab *= _EV_TO_TENJOVERMOL
        out[row_start:row_stop] = slab
    for row in range(n_modes):
        if not np.all(np.isfinite(out[row, :row + 1])):
            raise ValueError("amorphous Gamma dynamical matrix contains non-finite values in its lower triangle")


def _gamma(second, vectors: bool) -> np.ndarray:
    """Preflight memory, assemble, and solve either real Gamma request."""
    n = second.value.shape[1] * 3
    shape = (n + int(vectors), n)
    resident_bytes = 8 * shape[0] * n + second.value.nbytes
    driver = _select_driver(n, vectors, resident_bytes=resident_bytes)
    output = np.empty(shape, dtype=np.float64)
    matrix = output[1:] if vectors else output
    _assemble(second, matrix)
    eigenvalues = _diagonalize(matrix, vectors, resident_bytes, driver=driver)
    if vectors:
        output[0] = eigenvalues
        return output
    return eigenvalues


def gamma_eigensystem(second) -> np.ndarray:
    """Return ``(n+1, n)``: eigenvalues (rad/ps)^2 above column eigenvectors."""
    return _gamma(second, vectors=True)


def participation_ratio(eigenvectors: np.ndarray, block: int = _PR_BLOCK) -> np.ndarray:
    """Return ``(n,)`` atomic participation of real column eigenvectors ``(n, n)``.

    Equals ``1 / (N sum_i (sum_a e_ia^2)^2)`` for N atoms, evaluated over column
    blocks so that only an ``(n, block)`` temporary is created.
    """
    n = eigenvectors.shape[1]
    n_atoms = eigenvectors.shape[0] // 3
    ratio = np.empty(n, dtype=np.float64)
    for start in range(0, n, block):
        columns = eigenvectors[:, start:start + block]
        atomic = np.square(columns).reshape(n_atoms, 3, -1).sum(axis=1)
        ratio[start:start + block] = 1.0 / (np.square(atomic).sum(axis=0) * n_atoms)
    return ratio


def gamma_eigenvalues(second) -> np.ndarray:
    """Return ascending Gamma eigenvalues ``(n,)`` in (rad/ps)^2."""
    return _gamma(second, vectors=False)
