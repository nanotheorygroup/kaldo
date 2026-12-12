"""Private float64 pair-first Gamma projection for scalar Gaussian results.

``Phonons`` routes scalar (phase space and linewidth) amorphous requests with
Gaussian broadening and unbalanced occupations here; other requests stay on
the established projector. No permutation symmetry of the IFC3 is assumed,
and the per-triplet sparse tensors are never built. IFC3 is packed into owned
float64 pair rows in bounded batches, without forming the folded dense cube
or modifying the source.

The contraction ``V[mu, row, col] = sum Phi[i,j,k] e[i,mu] e[j,row] e[k,col]``
is done in three stages: ``k`` against blocks of column modes, ``i`` against
blocks of initial modes (BLAS-3 per partner ``j``), and finally ``j`` against
only the row/column tiles that enclose each energy window.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numba
from numba.extending import register_jitable
import numpy as np
from scipy.sparse import csr_matrix
from sparse import COO
from threadpoolctl import threadpool_limits

from kaldo.controllers.anharmonic import _three_phonon_prefactor, population_delta
from kaldo.controllers.dirac_kernel import _resolve_broadening_cutoff, gaussian_delta
from kaldo.helpers.logger import get_logger
from kaldo.observables.thirdorder import ThirdOrder, gamma_mode_coords, rank8_ifc3
from kaldo.parallel import worker_count
from kaldo.parallel.memory import allocation_bytes

_logging = get_logger()
_PAIR_BATCH_ENTRIES = 1_000_000
_PAIR_CHUNK_ENTRIES = 8_000_000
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

# Reuse the ordinary arithmetic without coupling its owning modules to Numba.
register_jitable(inline="always")(gaussian_delta)
register_jitable(inline="always")(population_delta)


@dataclass(frozen=True)
class GammaPairCSR:
    """Owned Gamma IFC3 rows in eV/Angstrom^3, ordered by ``(j, i)``.

    ``pair_i`` has shape ``(n_pairs,)`` and dtype int32. ``j_ptr`` has shape
    ``(n_modes+1,)`` and dtype int64; the rows of partner ``j`` are
    ``j_ptr[j]:j_ptr[j+1]``. Each chunk ``(start, stop, matrix)`` stores the
    complete pair rows ``[start:stop]`` as a float64 CSR matrix with
    ``n_modes`` columns indexed by ``k``.
    """

    n_modes: int
    pair_i: np.ndarray
    j_ptr: np.ndarray
    chunks: tuple[tuple[int, int, csr_matrix], ...]


def pack_gamma_pairs(third: ThirdOrder) -> GammaPairCSR:
    """Pack the Gamma-folded IFC3 of ``third`` into pair rows.

    Dense storage is folded one block of partner atoms at a time (see
    ``_pack_dense``). Sparse entries are first sorted by pair, keeping one
    int64 key per entry, then gathered in chunks of at most
    ``_PAIR_CHUNK_ENTRIES`` entries; a chunk never splits a pair row, and
    duplicates from translation copies are summed within it.

    Raises
    ------
    TypeError
        If the IFC3 values are not real.
    ValueError
        If the storage does not match the atoms and translation support, the
        sparse fill value is nonzero, or the Gamma tensor is not finite.
    """
    value = third.value if isinstance(third.value, COO) else np.asarray(third.value)
    if value.dtype.kind not in "biuf":
        raise TypeError("pair projection requires real IFC3 values")
    n_atoms, n_translations = len(third.atoms), third.n_translations
    if not isinstance(value, COO):
        return _pack_dense(value, n_atoms, n_translations)
    n_entries, n_modes = value.nnz, 3 * n_atoms

    def entries(selection):
        return gamma_mode_coords(value, n_atoms, n_translations, selection)

    entries(slice(0, 0))  # validates the shape even when there are no entries
    pair_keys = np.empty(n_entries, dtype=np.int64)
    for start in range(0, n_entries, _PAIR_BATCH_ENTRIES):
        central, partner_j, _ = entries(slice(start, start + _PAIR_BATCH_ENTRIES))
        pair_keys[start:start + central.size] = partner_j * n_modes + central
    order = np.argsort(pair_keys, kind="stable")
    # Find pair-row starts in sorted batches, so no second full key array is held.
    pair_ids, row_starts, previous = [np.empty(0, np.int64)], [np.empty(0, np.int64)], -1
    for start in range(0, n_entries, _PAIR_BATCH_ENTRIES):
        keys = pair_keys[order[start:start + _PAIR_BATCH_ENTRIES]]
        offsets = np.flatnonzero(np.r_[keys[0] != previous, keys[1:] != keys[:-1]])
        pair_ids.append(keys[offsets])
        row_starts.append(start + offsets)
        previous = keys[-1]
    del pair_keys
    pair_ids = np.concatenate(pair_ids)
    raw_ptr = np.append(np.concatenate(row_starts), n_entries).astype(np.int64)
    pair_i = (pair_ids % n_modes).astype(np.int32)
    j_ptr = np.searchsorted(pair_ids, np.arange(n_modes + 1, dtype=np.int64) * n_modes).astype(np.int64)
    del pair_ids, row_starts

    chunks = []
    start = 0
    while start < pair_i.size:
        target = int(raw_ptr[start]) + _PAIR_CHUNK_ENTRIES
        stop = min(pair_i.size, max(start + 1, int(np.searchsorted(raw_ptr, target, side="right")) - 1))
        offset, end = int(raw_ptr[start]), int(raw_ptr[stop])
        pointer_dtype = np.int32 if end - offset <= np.iinfo(np.int32).max else np.int64
        indices = np.empty(end - offset, dtype=pointer_dtype)
        data = np.empty(end - offset, dtype=np.float64)
        for position in range(offset, end, _PAIR_BATCH_ENTRIES):
            selection = order[position:min(position + _PAIR_BATCH_ENTRIES, end)]
            destination = slice(position - offset, position - offset + selection.size)
            indices[destination] = entries(selection)[2]
            data[destination] = value.data[selection]
        indptr = (raw_ptr[start:stop + 1] - offset).astype(pointer_dtype)
        matrix = csr_matrix((data, indices, indptr), shape=(stop - start, n_modes), copy=False)
        matrix.sum_duplicates()
        if not np.all(np.isfinite(matrix.data)):
            raise ValueError("pair projection requires finite IFC3 after Gamma folding")
        chunks.append((start, stop, matrix))
        start = stop
    return GammaPairCSR(n_modes, pair_i, j_ptr, tuple(chunks))


def _pack_dense(value: np.ndarray, n_atoms: int, n_translations: int) -> GammaPairCSR:
    """Pack a dense IFC3 one block of partner-``j`` atoms at a time.

    Each block folds the translations of at most ``_PAIR_CHUNK_ENTRIES`` Gamma
    entries and keeps its nonzero ``(j, i)`` rows as one chunk, so packing
    holds one block beside the input instead of coordinate and sort arrays for
    every entry.
    """
    n_modes = 3 * n_atoms
    rank8 = rank8_ifc3(value, n_atoms, n_translations)
    atoms_per_block = max(1, _PAIR_CHUNK_ENTRIES // (3 * n_modes * n_modes))
    pair_i, pair_j, chunks, n_pairs = [np.empty(0, np.int32)], [np.empty(0, np.int64)], [], 0
    for first in range(0, n_atoms, atoms_per_block):
        # (i, j-block, k) summed over both translations, then rows ordered (j, i) with k as the column.
        block = rank8[:, :, :, first:first + atoms_per_block].sum(axis=(2, 5), dtype=np.float64)
        rows = block.reshape(n_modes, -1, n_modes).transpose(1, 0, 2).reshape(-1, n_modes)
        matrix = csr_matrix(rows)
        stored = np.flatnonzero(np.diff(matrix.indptr))
        if stored.size == 0:
            continue
        matrix = matrix[stored]
        if not np.all(np.isfinite(matrix.data)):
            raise ValueError("pair projection requires finite IFC3 after Gamma folding")
        pair_i.append((stored % n_modes).astype(np.int32))
        pair_j.append(3 * first + stored // n_modes)
        chunks.append((n_pairs, n_pairs + stored.size, matrix))
        n_pairs += stored.size
    j_ptr = np.searchsorted(np.concatenate(pair_j), np.arange(n_modes + 1)).astype(np.int64)
    return GammaPairCSR(n_modes, np.concatenate(pair_i), j_ptr, tuple(chunks))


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
    )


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
    """Reduce int64 ``(tiles,7)`` plans into block-local ``(block,2)`` sums.

    ``eigenvectors_t`` is the C-contiguous ``(n,n)`` transpose of the
    mass-rescaled eigenvectors and ``intermediate`` is ``(block,n,columns)``
    after the ``k`` and ``i`` contractions. ``omega``, ``threshold`` and the
    angular width ``sigma`` are in rad/ps; ``scales`` is
    ``anharmonic._three_phonon_prefactor(omega)`` on physical modes. The
    Gaussian and occupation factors use the same jitable arithmetic as the
    established projector (channel 1 = absorption).
    """
    n_modes = eigenvectors_t.shape[0]
    reduced = np.zeros((intermediate.shape[0], 2))
    max_rows, max_columns = 1, 1
    for tile in range(tiles.shape[0]):
        max_rows = max(max_rows, tiles[tile, 4] - tiles[tile, 3])
        max_columns = max(max_columns, tiles[tile, 6] - tiles[tile, 5])
    right_buffer = np.empty(n_modes * max_columns)
    potential_buffer = np.empty(max_rows * max_columns)
    for tile in range(tiles.shape[0]):
        slot, initial, channel, row_start, row_stop, column_start, column_stop = tiles[tile]
        rows, columns = row_stop - row_start, column_stop - column_start
        # BLAS needs a contiguous right operand: copy the (n, columns) slab once per tile.
        right = right_buffer[:n_modes * columns].reshape((n_modes, columns))
        right[:] = intermediate[slot, :, column_start - column_offset:column_stop - column_offset]
        potential = potential_buffer[:rows * columns].reshape((rows, columns))
        np.dot(eigenvectors_t[row_start:row_stop], right, potential)
        phase_sum, gamma_sum = 0., 0.
        for row in range(rows):
            row_mode = row_start + row
            if not physical[row_mode]:
                continue
            base = omega[initial] + (2 * channel - 1) * omega[row_mode]
            for column in range(columns):
                column_mode = column_start + column
                difference = base - omega[column_mode]
                if physical[column_mode] and abs(difference) < threshold:
                    phase = gaussian_delta(difference, sigma)
                    squared = potential[row, column] ** 2
                    squared /= omega[row_mode] * omega[column_mode]
                    squared *= scales[initial]
                    occupation = population_delta(
                        channel, population[row_mode], population[column_mode], population[initial], False,
                    )
                    phase_sum += phase * occupation
                    gamma_sum += ((squared * hbar_factor) * phase) * occupation
        reduced[slot, 0] += phase_sum
        reduced[slot, 1] += gamma_sum
    return reduced


def _project(
    layout: GammaPairCSR, eigenvectors: np.ndarray, omega: np.ndarray, physical: np.ndarray,
    sigma: float, population: np.ndarray, hbar_factor: float = 1.0, n_workers: int | None = 1,
    *, broadening_cutoff: float | None = None,
) -> np.ndarray:
    """Project Gamma IFC3 to ``(n,2)`` phase-space/THz.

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
    if sigma <= 0 or not np.any(physical):
        return reduced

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

                    for partial in pool.map(reduce_tiles, np.split(tiles, cuts)):
                        reduced[block] += partial
                _logging.info("Amorphous pair-first projection: columns %d/%d", column_stop, n_modes)

    if not is_sorted:
        reduced[order] = reduced.copy()
    return reduced
