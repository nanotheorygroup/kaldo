"""Private float64 pair-first Gamma projection for scalar Gaussian results.

``Phonons`` routes scalar (phase space and linewidth) amorphous requests with
Gaussian broadening and unbalanced occupations here; other requests stay on
the established projector. No permutation symmetry of the IFC3 is assumed,
and the per-triplet sparse tensors are never built.

The contraction ``V[mu, row, col] = sum Phi[i,j,k] e[i,mu] e[j,row] e[k,col]``
is done in three stages: ``k`` against blocks of column modes, ``i`` against
blocks of initial modes (BLAS-3 per partner ``j``), and finally ``j`` against
only the row/column tiles that enclose each energy window.
"""

from concurrent.futures import ThreadPoolExecutor

import numba
import numpy as np
from threadpoolctl import threadpool_limits

from kaldo.controllers.anharmonic import _three_phonon_prefactor
from kaldo.controllers.dirac_kernel import _resolve_broadening_cutoff
from kaldo.controllers.gamma_pairs import GammaPairCSR, pack_gamma_pairs
from kaldo.helpers.logger import get_logger
from kaldo.parallel import worker_count
from kaldo.parallel.memory import allocation_bytes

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


def project_scalar(third, eigenvectors, frequency, physical, sigma, population, hbar_factor, n_workers,
                   broadening_cutoff):
    """Return scalar ``(n,2)`` phase space and linewidth in THz.

    ``third`` holds IFC3 in eV/Angstrom^3 (``numpy.ndarray`` or zero-filled
    ``sparse.COO``) and is never modified. ``eigenvectors`` are the real
    ``(n,n)`` mass-rescaled eigenvectors, ``frequency`` is ``(1,n)`` in THz,
    ``physical`` the boolean mode mask, ``sigma`` the scalar Gaussian width in
    THz, ``population`` the ``(n,)`` occupations, and ``hbar_factor`` the
    package's classical hbar compensation. Inputs are converted to float64.
    """
    _logging.info("Projection started (amorphous pair-first)")
    return _project(
        pack_gamma_pairs(third), eigenvectors, 2 * np.pi * np.asarray(frequency, dtype=np.float64), physical,
        sigma, population, hbar_factor, n_workers, broadening_cutoff=broadening_cutoff,
    )[0]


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
    """Plan int64 ``(tiles,7)`` rows ``(slot, initial, channel, row_start, row_stop, column_start, column_stop)``.

    ``modes`` holds the ``(block,)`` initial indices, ``omega`` the sorted
    ``(n,)`` angular frequencies in rad/ps, ``physical`` the boolean mask.
    Columns conservatively enclose the window; the reducer applies the exact
    strict selection, including degeneracies and holes in the mask.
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


# cache=True keeps the compiled kernel on disk, so only the first process pays the JIT cost.
@numba.njit(nogil=True, error_model="numpy", cache=True)
def _reduce_tiles(tiles, eigenvectors_t, intermediate, column_offset, omega, physical, population,
                  hbar_factor, threshold, sigma, scales):
    """Reduce int64 ``(tiles,7)`` plans into block-local ``(block,2)`` sums and channel counts.

    ``eigenvectors_t`` is the C-contiguous ``(n,n)`` transpose of the
    mass-rescaled eigenvectors and ``intermediate`` is ``(block,n,columns)``
    after the ``k`` and ``i`` contractions. ``omega``, ``threshold`` and the
    angular width ``sigma`` are in rad/ps; ``scales`` is
    ``anharmonic._three_phonon_prefactor(omega)`` on physical modes. The
    Gaussian and the occupation factors repeat ``dirac_kernel.gaussian_delta``
    and unbalanced ``anharmonic.population_delta`` (channel 1 = absorption).
    """
    n_modes = eigenvectors_t.shape[0]
    reduced = np.zeros((intermediate.shape[0], 2))
    counts = np.zeros((intermediate.shape[0], 2), dtype=np.int64)
    max_rows, max_columns = 1, 1
    for tile in range(tiles.shape[0]):
        max_rows = max(max_rows, tiles[tile, 4] - tiles[tile, 3])
        max_columns = max(max_columns, tiles[tile, 6] - tiles[tile, 5])
    right_buffer = np.empty(n_modes * max_columns)
    potential_buffer = np.empty(max_rows * max_columns)
    normalization = 1 / np.sqrt(np.pi * sigma ** 2)
    for tile in range(tiles.shape[0]):
        slot, initial, channel, row_start, row_stop, column_start, column_stop = tiles[tile]
        rows, columns = row_stop - row_start, column_stop - column_start
        # BLAS needs a contiguous right operand: copy the (n, columns) slab once per tile.
        right = right_buffer[:n_modes * columns].reshape((n_modes, columns))
        right[:] = intermediate[slot, :, column_start - column_offset:column_stop - column_offset]
        potential = potential_buffer[:rows * columns].reshape((rows, columns))
        np.dot(eigenvectors_t[row_start:row_stop], right, potential)
        phase_sum, gamma_sum, selected = 0., 0., 0
        for row in range(rows):
            row_mode = row_start + row
            if not physical[row_mode]:
                continue
            base = omega[initial] + (2 * channel - 1) * omega[row_mode]
            for column in range(columns):
                column_mode = column_start + column
                difference = base - omega[column_mode]
                if physical[column_mode] and abs(difference) < threshold:
                    phase = normalization * np.exp(-difference ** 2 / (sigma ** 2))
                    squared = potential[row, column] ** 2
                    squared /= omega[row_mode] * omega[column_mode]
                    squared *= scales[initial]
                    if channel:
                        population_delta = population[row_mode] - population[column_mode]
                    else:
                        population_delta = 0.5 * (1 + population[row_mode] + population[column_mode])
                    phase_sum += phase * population_delta
                    gamma_sum += ((squared * hbar_factor) * phase) * population_delta
                    selected += 1
        reduced[slot, 0] += phase_sum
        reduced[slot, 1] += gamma_sum
        counts[slot, channel] += selected
    return reduced, counts


def _project(
    layout: GammaPairCSR, eigenvectors: np.ndarray, omega: np.ndarray, physical: np.ndarray,
    sigma: float, population: np.ndarray, hbar_factor: float = 1.0, n_workers: int | None = 1,
    *, broadening_cutoff: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Project Gamma IFC3 to ``(n,2)`` phase-space/THz and int64 ``(n,2)`` channel counts.

    ``layout`` owns IFC3 in eV/Angstrom^3. ``eigenvectors`` are the real
    mass-rescaled ``(n,n)`` eigenvectors, ``omega`` the ``(n,)`` angular
    frequencies in rad/ps (any order), ``physical`` the boolean ``(n,)`` mask,
    ``sigma`` the Gaussian width in THz, and ``population`` the package's
    ``(n,)`` occupation, with its classical hbar compensation supplied
    separately. Triplets with ``|delta omega| >= broadening_cutoff * 2*pi*sigma``
    are excluded; ``None`` selects the Gaussian default of
    ``dirac_kernel._DEFAULT_BROADENING_CUTOFFS``. A worker count of None honors
    CPU affinity. BLAS thread limits are process-global contexts, so
    concurrent projections can interfere with each other's limits.
    """
    n_modes = layout.n_modes
    if sigma is None or np.ndim(sigma) != 0:
        raise ValueError("amorphous projection requires a scalar third_bandwidth")
    sigma = float(sigma)
    broadening_cutoff = _resolve_broadening_cutoff("gauss", broadening_cutoff)
    workers = worker_count(n_workers)
    omega = np.asarray(omega, dtype=np.float64).reshape(-1)
    physical = np.asarray(physical, dtype=bool).reshape(-1)
    population = np.asarray(population, dtype=np.float64).reshape(-1)
    eigenvectors = np.asarray(eigenvectors, dtype=np.float64)
    reduced = np.zeros((n_modes, 2), dtype=np.float64)
    counts = np.zeros((n_modes, 2), dtype=np.int64)
    if sigma <= 0 or not np.any(physical):
        return reduced, counts

    # The tile planner needs ascending frequencies; permute the modes if they are not.
    order = np.argsort(omega, kind="stable")
    is_sorted = bool(np.all(order == np.arange(n_modes)))
    if not is_sorted:
        omega, physical, population, eigenvectors = omega[order], physical[order], population[order], \
            eigenvectors[:, order]

    column_block, mode_block, concurrent = _block_sizes(layout, workers)
    if concurrent < workers:
        _logging.info(
            "Amorphous pair-first projection: %d of %d requested workers fit the workspace budget",
            concurrent, workers,
        )
        workers = concurrent
    mode_indices = np.flatnonzero(physical)
    blocks = [mode_indices[start:start + mode_block] for start in range(0, mode_indices.size, mode_block)]
    # Same evaluation order as the established projector, so both select
    # identical triplets at the window boundary for any cutoff.
    threshold = broadening_cutoff * 2 * np.pi * sigma
    angular_sigma = 2 * np.pi * sigma
    tables = [_plan_tiles(block, omega, physical, threshold) for block in blocks]
    if any(table.size for table in tables):
        eigenvectors = np.ascontiguousarray(eigenvectors)
        eigenvectors_t = np.ascontiguousarray(eigenvectors.T)
        omega = np.ascontiguousarray(omega)
        population = np.ascontiguousarray(population)
        physical = np.ascontiguousarray(physical)
        scales = np.zeros(n_modes, dtype=np.float64)
        scales[physical] = _three_phonon_prefactor(omega[physical])
        contracted_buffer = np.empty(layout.pair_i.size * column_block, dtype=np.float64)
        intermediate_buffer = np.empty(mode_block * n_modes * column_block, dtype=np.float64)
        edges = np.linspace(0, n_modes, min(n_modes, workers * 4) + 1, dtype=int)
        _logging.info(
            "Amorphous pair-first projection: workers=%d, columns=%d, modes=%d", workers, column_block, mode_block,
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

                def contract_chunk(chunk):
                    """Stage 1: contract owned CSR pair rows (index ``k``) with column modes."""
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

                    def contract_partners(bounds):
                        """Stage 2: contract central index ``i`` into ``(block, j, columns)``."""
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

                    def reduce_tiles(part):
                        """Stage 3: contract ``j`` on window tiles and reduce them."""
                        return _reduce_tiles(
                            np.ascontiguousarray(part), eigenvectors_t, intermediate, trim_start, omega, physical,
                            population, hbar_factor, threshold, angular_sigma, scales,
                        )

                    for partial, partial_counts in pool.map(reduce_tiles, np.split(tiles, cuts)):
                        reduced[block] += partial
                        counts[block] += partial_counts
                _logging.info("Amorphous pair-first projection: columns %d/%d", column_stop, n_modes)

    if not is_sorted:
        reduced[order], counts[order] = reduced.copy(), counts.copy()
    return reduced, counts
