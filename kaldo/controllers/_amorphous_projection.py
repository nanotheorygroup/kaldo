"""Private float64 pair-first Gamma projection for scalar Gaussian results.

No permutation symmetry is assumed. ``Phonons`` asks :func:`is_eligible`
before any work and calls :func:`project_scalar` only for eligible requests;
other requests stay on the established projector. After eligibility every
failure raises. This module does not change the sparse output contract.
"""

from concurrent.futures import ThreadPoolExecutor
from collections.abc import Callable
import functools

import numpy as np
from sparse import COO as _COO
from threadpoolctl import threadpool_limits

from kaldo.controllers.anharmonic import _three_phonon_prefactor
from kaldo.controllers.dirac_kernel import gaussian_delta, _resolve_broadening_cutoff
from kaldo.controllers.gamma_pairs import GammaPairCSR, pack_gamma_pairs
from kaldo.helpers.logger import get_logger
from kaldo.parallel import worker_count
from kaldo.parallel.memory import allocation_bytes
from kaldo.observables.thirdorder import ThirdOrder as _ThirdOrder

_logging = get_logger()
_COLUMN_BLOCK = 512
_MODE_BLOCK = 256
_ROW_BLOCK = 128
_SMALL_ROW_BLOCK = 32
_STAGE1_COLUMNS = 128
# Reduction jobs per mode block and column block are set by the tile table,
# never by the worker count: about one job per _REDUCTION_JOB_AREA tile
# potentials (amortizing per-job overhead), at most _REDUCTION_JOBS.
_REDUCTION_JOBS = 256
_REDUCTION_JOB_AREA = 1 << 16
_WORKSPACE_FRACTION = 0.25
_WORKSPACE_MULTIPLIER = 8
_MIN_WORKSPACE_BYTES = 128 * 1024 ** 2


def is_eligible(
    third: _ThirdOrder, eigenvectors: np.ndarray, frequency: np.ndarray, physical: np.ndarray,
    sigma: float | None, population: np.ndarray, broadening_shape: str, is_balanced: bool,
    broadening_cutoff: float,
) -> bool:
    """Decide, before any work, whether :func:`project_scalar` supports a request.

    Eligibility describes capability only: Gaussian broadening, unbalanced
    occupations, float64 IFC3 stored as ``numpy.ndarray`` or ``sparse.COO``
    with zero fill, real float64 eigenvectors ``(n,n)`` before mass
    rescaling, float64 frequency ``(1,n)`` in THz sorted ascending and
    positive on the boolean physical mask ``(n,)``, a scalar width in THz
    whose window ``broadening_cutoff * 2*pi*sigma`` (resolved cutoff, see
    ``dirac_kernel._resolve_broadening_cutoff``) is finite, and finite float64
    population ``(n,)`` on physical modes. Ineligible requests use the established projector.
    Non-finite IFC3 is defective input, not a reason to change route: the
    caller rejects it on every route with
    :meth:`~kaldo.observables.thirdorder.ThirdOrder._check_finite`.
    """
    if broadening_shape != "gauss" or is_balanced:
        return False
    value = third.value
    if type(value) not in (np.ndarray, _COO) or value.dtype != np.float64:
        return False
    if type(value) is _COO and value.fill_value != 0:
        return False
    if (
        any(type(array) is not np.ndarray for array in (eigenvectors, frequency, physical, population))
        or eigenvectors.dtype != np.float64 or frequency.dtype != np.float64
        or population.dtype != np.float64 or eigenvectors.ndim != 2
        or eigenvectors.shape[0] != eigenvectors.shape[1]
        or frequency.shape != (1, eigenvectors.shape[0])
        or physical.size != eigenvectors.shape[0] or population.shape != (eigenvectors.shape[0],)
    ):
        return False
    physical = physical.reshape(-1)
    return (
        _spectrum_supported(2 * np.pi * frequency.reshape(-1), physical, sigma, broadening_cutoff)
        and _all_finite(eigenvectors) and bool(np.all(np.isfinite(population[physical])))
    )


def project_scalar(
    third: _ThirdOrder, eigenvectors: np.ndarray, frequency: np.ndarray, physical: np.ndarray,
    sigma: float, population: np.ndarray, hbar_factor: float, n_workers: int | None,
    broadening_cutoff: float,
) -> np.ndarray:
    """Return scalar ``(n,2)`` phase space and linewidth in THz for an eligible request.

    Call only after :func:`is_eligible` accepted the request. Source IFC3 is
    in eV/Angstrom^3 and is never modified. ``eigenvectors`` are the float64
    ``(n,n)`` mass-rescaled eigenvectors (inverse square-root atomic-mass
    units); the other arguments are those given to :func:`is_eligible`, and
    ``hbar_factor`` is the package's classical hbar compensation. Every
    failure raises; nothing falls back to another route.
    """
    value = third.value
    if type(value) not in (np.ndarray, _COO) or value.dtype != np.float64:
        raise TypeError("pair-first projection requires float64 IFC3 as numpy.ndarray or sparse.COO")
    omega = 2 * np.pi * np.asarray(frequency).reshape(-1)
    _logging.info("Projection started (amorphous pair-first)")
    layout = pack_gamma_pairs(third)
    physical = np.asarray(physical).reshape(-1)
    return _project(
        layout, eigenvectors, omega, physical, sigma, population, hbar_factor, n_workers,
        broadening_cutoff=broadening_cutoff,
    )[0]


def _all_finite(array: np.ndarray, rows: int = 1024) -> bool:
    """Check a 2-D array for NaN and infinity with at most ``rows`` rows of boolean scratch."""
    return all(np.isfinite(array[start:start + rows]).all() for start in range(0, array.shape[0], rows))


def _spectrum_supported(omega: np.ndarray, physical: np.ndarray, sigma: float, broadening_cutoff: float) -> bool:
    """Check sorted angular frequencies ``(n,)`` in rad/ps, width in THz, and a finite window.

    ``physical`` is the dimensionless boolean ``(n,)`` physical-mode mask;
    the window is ``broadening_cutoff * 2*pi*sigma`` in rad/ps.
    """
    if not (
        omega.ndim == physical.ndim == 1 and omega.shape == physical.shape
        and physical.dtype == np.bool_ and np.ndim(sigma) == 0
        and omega.dtype.kind in "fiu" and np.asarray(sigma).dtype.kind in "fiu"
        and np.isfinite(sigma) and sigma >= 0 and np.all(np.isfinite(omega))
        and np.all(omega[1:] >= omega[:-1]) and np.all(omega[physical] > 0)
    ):
        return False
    with np.errstate(over="ignore", invalid="ignore"):
        threshold = broadening_cutoff * 2 * np.pi * np.float64(sigma)
    return bool(np.isfinite(threshold))


def _block_sizes(layout: GammaPairCSR, workers: int) -> tuple[int, int, int]:
    """Choose column and mode blocks from the problem and the allocation; cap concurrent workers.

    Returns ``(columns, modes, concurrent)``. Block sizes decide how each mode's
    sum is split, so they depend only on ``n``, the CSR size, and the allocation
    budget (``allocation_bytes() * _WORKSPACE_FRACTION``, capped at
    ``_WORKSPACE_MULTIPLIER`` times the input), never on ``workers`` or free
    memory. ``concurrent <= workers`` threads then run as many as the
    remaining budget holds, which changes timing but not the result.

    Raises
    ------
    MemoryError
        If one worker at one column and one mode exceeds the budget.
    """
    n_modes = layout.n_modes
    columns, modes = min(_COLUMN_BLOCK, n_modes), min(_MODE_BLOCK, n_modes)
    max_chunk = max((stop - start for start, stop, _ in layout.chunks), default=0)
    value_bytes = np.dtype(np.float64).itemsize

    def shared_bytes(column_count: int, mode_count: int) -> int:
        """Float64 eigenvectors, stage-one, and stage-two buffers shared by all workers."""
        return value_bytes * (
            2 * n_modes * n_modes + layout.pair_i.size * column_count + mode_count * n_modes * column_count
            + n_modes * (column_count + mode_count)
        )

    def worker_bytes(column_count: int, mode_count: int) -> int:
        """Float64 scratch held by one running worker."""
        return value_bytes * (
            max_chunk * min(column_count, _STAGE1_COLUMNS) + n_modes * (mode_count + 16 * column_count)
        )

    input_bytes = n_modes * n_modes * value_bytes + sum(
        matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes for _, _, matrix in layout.chunks
    )
    allocation = allocation_bytes()
    budget = min(
        int(allocation * _WORKSPACE_FRACTION),
        max(_MIN_WORKSPACE_BYTES, _WORKSPACE_MULTIPLIER * input_bytes, shared_bytes(1, 1) + worker_bytes(1, 1)),
    )
    while shared_bytes(columns, modes) + worker_bytes(columns, modes) > budget:
        if columns > 1:
            columns = max(1, columns // 2)
        elif modes > 1:
            modes = max(1, modes // 2)
        else:
            raise MemoryError(
                f"pair-first projection needs {shared_bytes(1, 1) + worker_bytes(1, 1)} bytes of workspace; "
                f"budget {budget} bytes ({_WORKSPACE_FRACTION} of the {allocation}-byte allocation)"
            )
    concurrent = min(workers, max(1, (budget - shared_bytes(columns, modes)) // worker_bytes(columns, modes)))
    return columns, modes, int(concurrent)


def _plan_tiles(modes: np.ndarray, omega: np.ndarray, physical: np.ndarray, threshold: float) -> np.ndarray:
    """Plan int64 ``(tiles,7)`` mode/channel/row/column spans in rad/ps.

    Columns conservatively enclose the cutoff. Exact strict selection is
    applied in the reducer, including degeneracies and holes in the mask.
    ``modes`` contains ``(block,)`` initial indices, ``omega`` is ``(n,)``
    in rad/ps, and ``physical`` is a dimensionless boolean ``(n,)`` mask.
    """
    plans = []
    # Small cells have narrow windows and mostly empty square output tiles.
    # Retain the large-system cap; avoid padding most of a small mode space.
    row_block = _ROW_BLOCK if omega.size <= _ROW_BLOCK else min(
        _ROW_BLOCK, max(_SMALL_ROW_BLOCK, (omega.size // 256) * 16),
    )
    padding = threshold * 1e-6 + 1e-12
    for slot, initial in enumerate(modes):
        for channel in (0, 1):
            targets = omega[initial] + (2 * channel - 1) * omega
            lower = np.searchsorted(omega, targets - threshold - padding, side="left")
            upper = np.searchsorted(omega, targets + threshold + padding, side="right")
            rows = np.flatnonzero((upper > lower) & physical)
            for offset in range(0, rows.size, row_block):
                row_start = rows[offset]
                row_stop = rows[min(offset + row_block, rows.size) - 1] + 1
                column_start = min(lower[row_start], lower[row_stop - 1])
                column_stop = max(upper[row_start], upper[row_stop - 1])
                plans.append((slot, initial, channel, row_start, row_stop, column_start, column_stop))
    return np.asarray(plans, dtype=np.int64).reshape(-1, 7)


def _run_tiles_numpy(
    tiles: np.ndarray, eigenvectors_t: np.ndarray, intermediate: np.ndarray, column_offset: int,
    omega: np.ndarray, physical: np.ndarray, population: np.ndarray, hbar_factor: float,
    threshold: float, sigma: float, scales: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Reduce int64 ``(tiles,7)`` plans into block-local scalar outputs.

    ``eigenvectors_t`` is ``(n,n)`` in inverse square-root mass units and
    ``intermediate`` is ``(block,n,columns)`` in eV/(Angstrom^3*amu) after
    two IFC3 contractions.
    ``omega`` is ``(n,)`` in rad/ps; ``sigma`` and ``threshold`` are rad/ps.
    Dimensionless occupations ``(n,)`` and the package hbar conversion yield
    phase space and linewidth in the existing package units and THz.
    ``scales`` is ``(n,)`` with ``anharmonic._three_phonon_prefactor(omega)``
    on physical modes and zero elsewhere.
    """
    reduced = np.zeros((intermediate.shape[0], 2), dtype=np.float64)
    counts = np.zeros((intermediate.shape[0], 2), dtype=np.int64)
    for slot, initial, channel, row_start, row_stop, column_start, column_stop in tiles:
        potential = eigenvectors_t[row_start:row_stop] @ intermediate[
            slot, :, column_start - column_offset:column_stop - column_offset
        ]
        difference = (
            omega[initial] + (2 * channel - 1) * omega[row_start:row_stop, None]
            - omega[None, column_start:column_stop]
        )
        selected = (
            (np.abs(difference) < threshold) & physical[row_start:row_stop, None]
            & physical[None, column_start:column_stop]
        )
        row, column = np.nonzero(selected)
        if not row.size:
            continue
        phase = gaussian_delta(np.abs(difference[row, column]), sigma)
        squared = potential[row, column] ** 2
        row_modes, column_modes = row + row_start, column + column_start
        squared /= omega[row_modes] * omega[column_modes]
        squared *= scales[initial]
        if channel:
            population_delta = population[row_modes] - population[column_modes]
        else:
            population_delta = 0.5 * (1 + population[row_modes] + population[column_modes])
        reduced[slot, 0] += np.sum(phase * population_delta)
        reduced[slot, 1] += np.sum(((squared * hbar_factor) * phase) * population_delta)
        counts[slot, channel] += row.size
    return reduced, counts


@functools.cache
def _load_tile_reducer() -> Callable[..., tuple[np.ndarray, np.ndarray]]:
    """Load the process-local native reducer, or its NumPy twin with one warning per process.

    The native reducer is unavailable when Numba or the SciPy LP64 BLAS
    bridge cannot be loaded; results agree within float64 rounding.
    """
    try:
        from kaldo.controllers._projection_kernels import _run_tiles
    except ImportError as error:
        _logging.warning("Compiled pair-first reducer unavailable (%s); using the NumPy reducer.", error)
        return _run_tiles_numpy
    return _run_tiles


def _project(
    layout: GammaPairCSR, eigenvectors: np.ndarray, omega: np.ndarray, physical: np.ndarray,
    sigma: float, population: np.ndarray, hbar_factor: float = 1.0, n_workers: int | None = 1,
    *, broadening_cutoff: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Project Gamma IFC3 to ``(n,2)`` phase-space/THz and channel counts.

    ``layout`` owns IFC3 in eV/Angstrom^3. Real mass-rescaled eigenvectors
    ``(n,n)`` are float64, angular frequencies ``(n,)`` are rad/ps, and
    ``physical`` is boolean ``(n,)``. ``sigma`` is a Gaussian width in THz.
    ``population`` is the package's dimensionless ``(n,)`` occupation, with
    its classical hbar compensation supplied separately. Triplets with
    ``|delta omega| >= broadening_cutoff * 2*pi*sigma`` are excluded; ``None``
    selects the Gaussian default of ``dirac_kernel._DEFAULT_BROADENING_CUTOFFS``.
    A worker count of None honors CPU affinity. BLAS thread limits are process-global contexts.
    Concurrent projections can therefore interfere with each other's limits.
    """
    n_modes = layout.n_modes
    broadening_cutoff = _resolve_broadening_cutoff("gauss", broadening_cutoff)
    if not _spectrum_supported(omega, physical, sigma, broadening_cutoff):
        raise ValueError("pair-first projection requires sorted finite positive physical frequencies")
    sigma = float(sigma)
    if (
        eigenvectors.shape != (n_modes, n_modes) or eigenvectors.dtype != np.float64
        or omega.shape != (n_modes,) or population.shape != (n_modes,)
        or not np.all(np.isfinite(eigenvectors)) or not np.all(np.isfinite(population[physical]))
    ):
        raise ValueError("pair-first projection requires finite float64 eigenvectors and physical occupations")
    reduced = np.zeros((n_modes, 2), dtype=np.float64)
    counts = np.zeros((n_modes, 2), dtype=np.int64)
    if sigma == 0 or not np.any(physical):
        return reduced, counts
    workers = worker_count(n_workers)
    column_block, mode_block, concurrent = _block_sizes(layout, workers)
    if concurrent < workers:
        _logging.info(
            "Amorphous pair-first projection: %d of %d requested workers fit the workspace budget", concurrent, workers,
        )
        workers = concurrent
    mode_indices = np.flatnonzero(physical)
    blocks = [mode_indices[start:start + mode_block] for start in range(0, mode_indices.size, mode_block)]
    # Same evaluation order as the established projector, so both select
    # identical triplets at the window boundary for any cutoff.
    threshold = broadening_cutoff * 2 * np.pi * sigma
    angular_sigma = 2 * np.pi * sigma
    tables = [_plan_tiles(block, omega, physical, threshold) for block in blocks]
    if not any(table.size for table in tables):
        return reduced, counts
    eigenvectors = np.ascontiguousarray(eigenvectors)
    eigenvectors_t = np.ascontiguousarray(eigenvectors.T)
    omega = np.ascontiguousarray(omega, dtype=np.float64)
    population = np.ascontiguousarray(population, dtype=np.float64)
    physical = np.ascontiguousarray(physical)
    tile_reducer = _load_tile_reducer()
    scales = np.zeros(n_modes, dtype=np.float64)
    scales[physical] = _three_phonon_prefactor(omega[physical])
    contracted_buffer = np.empty(layout.pair_i.size * column_block, dtype=np.float64)
    intermediate_buffer = np.empty(mode_block * n_modes * column_block, dtype=np.float64)
    edges = np.linspace(0, n_modes, min(n_modes, workers * 4) + 1, dtype=int)
    backend = "NumPy" if tile_reducer is _run_tiles_numpy else "Numba"
    _logging.info(
        "Amorphous pair-first %s projection: workers=%d, columns=%d, modes=%d",
        backend, workers, column_block, mode_block,
    )
    with ThreadPoolExecutor(workers) as pool, threadpool_limits(1):
        for column_start in range(0, n_modes, column_block):
            column_stop = min(n_modes, column_start + column_block)
            width = column_stop - column_start
            contracted = contracted_buffer[:layout.pair_i.size * width].reshape(-1, width)
            column_slices = [
                (offset, np.ascontiguousarray(eigenvectors[
                    :, column_start + offset:min(column_stop, column_start + offset + _STAGE1_COLUMNS)
                ]))
                for offset in range(0, width, _STAGE1_COLUMNS)
            ]

            def contract_chunk(chunk: tuple[int, int, object]) -> None:
                """Contract owned CSR pair rows with dimensioned mode columns."""
                start, stop, matrix = chunk
                for offset, columns in column_slices:
                    contracted[start:stop, offset:offset + columns.shape[1]] = matrix @ columns

            list(pool.map(contract_chunk, layout.chunks))
            for block, table in zip(blocks, tables):
                selected = (table[:, 5] < column_stop) & (table[:, 6] > column_start)
                tiles = table[selected].copy()
                if not tiles.size:
                    continue
                np.maximum(tiles[:, 5], column_start, out=tiles[:, 5])
                np.minimum(tiles[:, 6], column_stop, out=tiles[:, 6])
                trim_start, trim_stop = int(tiles[:, 5].min()), int(tiles[:, 6].max())
                trim_width = trim_stop - trim_start
                intermediate = intermediate_buffer[:block.size * n_modes * trim_width].reshape(
                    block.size, n_modes, trim_width
                )
                initial_vectors = np.ascontiguousarray(eigenvectors[:, block])

                def contract_partners(bounds: tuple[int, int]) -> None:
                    """Contract central indices into ``(block,j,columns)``."""
                    for partner_j in range(*bounds):
                        start, stop = layout.j_ptr[partner_j:partner_j + 2]
                        np.matmul(
                            initial_vectors[layout.pair_i[start:stop]].T,
                            contracted[start:stop, trim_start - column_start:trim_stop - column_start],
                            out=intermediate[:, partner_j, :],
                        )

                list(pool.map(contract_partners, zip(edges[:-1], edges[1:])))
                areas = np.cumsum((tiles[:, 4] - tiles[:, 3]) * (tiles[:, 6] - tiles[:, 5]))
                # A partition fixed by the tile table: each job's partial sums
                # are added in job order, so the result does not depend on the
                # worker count. Jobs hold about _REDUCTION_JOB_AREA potentials.
                jobs = int(np.clip(areas[-1] // _REDUCTION_JOB_AREA, 1, min(tiles.shape[0], _REDUCTION_JOBS)))
                cuts = np.unique(np.searchsorted(areas, np.linspace(0, areas[-1], jobs + 1)[1:-1]))

                def reduce_tiles(part: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                    """Reduce one ordered group of int64 ``(tiles,7)`` plans."""
                    return tile_reducer(
                        part, eigenvectors_t, intermediate, trim_start, omega, physical, population,
                        hbar_factor, threshold, angular_sigma, scales,
                    )

                for partial, partial_counts in pool.map(reduce_tiles, np.split(tiles, cuts)):
                    reduced[block] += partial
                    counts[block] += partial_counts
            _logging.info("Amorphous pair-first projection: columns %d/%d", column_stop, n_modes)
    return reduced, counts
