"""Private float64 pair-first Gamma projection for scalar Gaussian results.

``Phonons`` routes scalar (phase space and linewidth) amorphous requests with
Gaussian broadening and unbalanced occupations here; other requests stay on
the established projector. No permutation symmetry of the IFC3 is assumed,
and the per-triplet sparse tensors are never built. IFC3 is packed into owned
float64 pair rows in bounded batches, without forming the folded dense cube
or modifying the source.

The contraction ``V[mu, row, col] = sum Phi[i,j,k] e[i,mu] e[j,row] e[k,col]``
is done in three pure NumPy/SciPy stages: ``k`` against blocks of column modes,
``i`` against blocks of initial modes (BLAS-3 per partner ``j``), and finally
``j`` against only the row/column tiles that enclose each energy window. BLAS
thread count comes from the launch environment.
"""

from dataclasses import dataclass
import numbers

import numpy as np
from scipy.sparse import csr_matrix
from sparse import COO

from kaldo.controllers.anharmonic import _three_phonon_prefactor, population_delta
from kaldo.controllers.dirac_kernel import _resolve_broadening_cutoff, gaussian_delta
from kaldo.helpers.logger import get_logger
from kaldo.observables.thirdorder import ThirdOrder, gamma_mode_coords, rank8_ifc3
from kaldo.parallel.memory import allocation_bytes

_logging = get_logger()
_PAIR_BATCH_ENTRIES = 1_000_000
_PAIR_CHUNK_ENTRIES = 8_000_000
_COLUMN_BLOCK = 512
_MODE_BLOCK = 256
_ROW_BLOCK = 128
_SMALL_ROW_BLOCK = 32
_STAGE1_COLUMNS = 128
_WORKSPACE_FRACTION = 0.25
_WORKSPACE_MULTIPLIER = 8
_MIN_WORKSPACE_BYTES = 128 * 1024 ** 2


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


def _validate_width(sigma) -> float:
    """Return the Gaussian width in THz as a finite positive real float."""
    if isinstance(sigma, np.ndarray) and sigma.ndim == 0:
        sigma = sigma.item()
    if isinstance(sigma, (bool, np.bool_)) or not isinstance(sigma, numbers.Real):
        raise ValueError(f"amorphous projection requires a finite positive real scalar third_bandwidth, got {sigma!r}")
    width = float(sigma)
    if not np.isfinite(width) or width <= 0:
        raise ValueError(f"amorphous projection requires a finite positive scalar third_bandwidth, got {sigma!r}")
    return width


def _check_pack_memory(needed_bytes: int, description: str) -> None:
    """Raise ``MemoryError`` before allocating packing arrays larger than the allocation."""
    allocation = allocation_bytes()
    if needed_bytes > allocation:
        raise MemoryError(
            f"amorphous pair packing ({description}) needs about {needed_bytes} bytes, "
            f"more than the {allocation}-byte allocation (RAM or cgroup limit)"
        )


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
    MemoryError
        If the packing sort or CSR storage exceeds the memory allocation.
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
    # Budget simultaneous peak during key extraction and stable argsort:
    # pair_keys (int64) + order (int64) + timsort/mergesort scratch (int64) + batch coords.
    batch_size = min(n_entries, _PAIR_BATCH_ENTRIES)
    sort_bytes = 3 * 8 * n_entries + 3 * 8 * batch_size
    _check_pack_memory(sort_bytes, "COO pair sort")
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
    n_pairs = sum(part.size for part in pair_ids)
    # Budget live order + pair_ids + row_starts + raw_ptr + pair_i + j_ptr.
    index_bytes = 8 * n_entries + 3 * 8 * n_pairs + 8 + 4 * n_pairs + 8 * (n_modes + 1)
    _check_pack_memory(index_bytes, "COO pair index buffers")
    pair_ids = np.concatenate(pair_ids)
    raw_ptr = np.append(np.concatenate(row_starts), n_entries).astype(np.int64)
    pair_i = (pair_ids % n_modes).astype(np.int32)
    j_ptr = np.searchsorted(pair_ids, np.arange(n_modes + 1, dtype=np.int64) * n_modes).astype(np.int64)
    del pair_ids, row_starts

    base_live_bytes = order.nbytes + raw_ptr.nbytes + pair_i.nbytes + j_ptr.nbytes
    retained_csr_bytes = 0
    chunks = []
    start = 0
    while start < pair_i.size:
        target = int(raw_ptr[start]) + _PAIR_CHUNK_ENTRIES
        stop = min(pair_i.size, max(start + 1, int(np.searchsorted(raw_ptr, target, side="right")) - 1))
        offset, end = int(raw_ptr[start]), int(raw_ptr[stop])
        chunk_nnz = end - offset
        chunk_rows = stop - start
        pointer_dtype = np.int32 if chunk_nnz <= np.iinfo(np.int32).max else np.int64
        ptr_size = np.dtype(pointer_dtype).itemsize
        gather_batch = min(chunk_nnz, _PAIR_BATCH_ENTRIES)
        chunk_peak_bytes = (
            (8 + ptr_size) * chunk_nnz
            + ptr_size * (chunk_rows + 1)
            + 4 * 8 * gather_batch
        )
        _check_pack_memory(base_live_bytes + retained_csr_bytes + chunk_peak_bytes, "CSR chunk storage")
        indices = np.empty(chunk_nnz, dtype=pointer_dtype)
        data = np.empty(chunk_nnz, dtype=np.float64)
        for position in range(offset, end, _PAIR_BATCH_ENTRIES):
            selection = order[position:min(position + _PAIR_BATCH_ENTRIES, end)]
            destination = slice(position - offset, position - offset + selection.size)
            indices[destination] = entries(selection)[2]
            data[destination] = value.data[selection]
        indptr = (raw_ptr[start:stop + 1] - offset).astype(pointer_dtype)
        matrix = csr_matrix((data, indices, indptr), shape=(chunk_rows, n_modes), copy=False)
        matrix.sum_duplicates()
        if not np.all(np.isfinite(matrix.data)):
            raise ValueError("pair projection requires finite IFC3 after Gamma folding")
        retained_csr_bytes += matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes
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
    atoms_per_block = max(1, _PAIR_CHUNK_ENTRIES // max(1, 3 * n_modes * n_modes))
    pair_i, pair_j, chunks, n_pairs = [np.empty(0, np.int32)], [np.empty(0, np.int64)], [], 0
    retained_bytes = 0
    for first in range(0, n_atoms, atoms_per_block):
        n_block_atoms = min(atoms_per_block, n_atoms - first)
        n_block_rows = 3 * n_block_atoms * n_modes
        n_block_entries = n_block_rows * n_modes
        # Folded block (float64) and contiguous transposed rows (float64) coexist during reshaping.
        block_bytes = 8 * n_block_entries
        _check_pack_memory(retained_bytes + 2 * block_bytes, "dense partner block")
        # (i, j-block, k) summed over both translations, then rows ordered (j, i) with k as the column.
        block = rank8[:, :, :, first:first + n_block_atoms].sum(axis=(2, 5), dtype=np.float64)
        rows = block.reshape(n_modes, -1, n_modes).transpose(1, 0, 2).reshape(-1, n_modes)
        del block
        nnz = int(np.count_nonzero(rows))
        csr_build_bytes = 12 * nnz + 4 * (n_block_rows + 1)
        _check_pack_memory(retained_bytes + rows.nbytes + csr_build_bytes, "dense partner CSR")
        matrix = csr_matrix(rows)
        del rows
        stored = np.flatnonzero(np.diff(matrix.indptr))
        if stored.size == 0:
            continue
        if stored.size < n_block_rows:
            mat_bytes = matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes
            filtered_bytes = matrix.data.nbytes + matrix.indices.nbytes + 4 * (stored.size + 1)
            _check_pack_memory(retained_bytes + mat_bytes + filtered_bytes, "dense partner CSR slice")
            matrix = matrix[stored]
        if not np.all(np.isfinite(matrix.data)):
            raise ValueError("pair projection requires finite IFC3 after Gamma folding")
        pair_i_part = (stored % n_modes).astype(np.int32)
        pair_j_part = (3 * first + stored // n_modes).astype(np.int64)
        retained_bytes += (
            matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes
            + pair_i_part.nbytes + pair_j_part.nbytes
        )
        pair_i.append(pair_i_part)
        pair_j.append(pair_j_part)
        chunks.append((n_pairs, n_pairs + stored.size, matrix))
        n_pairs += stored.size
    final_bytes = retained_bytes + 4 * n_pairs + 8 * n_pairs + 8 * (n_modes + 1)
    _check_pack_memory(final_bytes, "dense pair layout")
    j_ptr = np.searchsorted(np.concatenate(pair_j), np.arange(n_modes + 1)).astype(np.int64)
    return GammaPairCSR(n_modes, np.concatenate(pair_i), j_ptr, tuple(chunks))


def project_scalar(third, eigenvectors, frequency, physical, sigma, population, hbar_factor, broadening_cutoff):
    """Return scalar ``(n, 2)`` phase space and linewidth in THz.

    ``third`` holds IFC3 in eV/Angstrom^3 (``numpy.ndarray`` or zero-filled
    ``sparse.COO``) and is never modified. ``eigenvectors`` are the real
    ``(n, n)`` mass-rescaled eigenvectors, ``frequency`` is ``(1, n)`` in THz,
    ``physical`` the boolean mode mask, ``sigma`` the finite positive scalar
    Gaussian width in THz, ``population`` the ``(n,)`` occupations, and
    ``hbar_factor`` the package's classical hbar compensation. Inputs are
    validated before packing and converted to float64.
    """
    sigma = _validate_width(sigma)
    _resolve_broadening_cutoff("gauss", broadening_cutoff)
    _logging.info("Projection started (amorphous pair-first)")
    return _project(
        pack_gamma_pairs(third),
        eigenvectors,
        2 * np.pi * np.asarray(frequency, dtype=np.float64),
        physical,
        sigma,
        population,
        hbar_factor,
        broadening_cutoff=broadening_cutoff,
    )


def _block_sizes(layout: GammaPairCSR) -> tuple[int, int]:
    """Choose column and mode blocks from the problem and the allocation budget.

    Returns ``(columns, modes)``. Block sizes depend only on ``n``, the CSR
    size, and the allocation budget (``allocation_bytes() * _WORKSPACE_FRACTION``,
    capped at ``_WORKSPACE_MULTIPLIER`` times the input), never on free memory.

    Raises
    ------
    MemoryError
        If even one column and one mode exceed the budget.
    """
    n_modes = layout.n_modes
    columns, modes = min(_COLUMN_BLOCK, n_modes), min(_MODE_BLOCK, n_modes)
    max_chunk = max((stop - start for start, stop, _ in layout.chunks), default=0)
    value_bytes = np.dtype(np.float64).itemsize

    def workspace_bytes(column_count: int, mode_count: int) -> int:
        """Float64 eigenvectors, transpose, stage-1/2 buffers, and stage-3 tile scratch."""
        stage3_scratch = 4 * _ROW_BLOCK * column_count + n_modes * column_count
        return value_bytes * (
            2 * n_modes * n_modes
            + layout.pair_i.size * column_count
            + mode_count * n_modes * column_count
            + n_modes * (min(column_count, _STAGE1_COLUMNS) + mode_count)
            + max_chunk * min(column_count, _STAGE1_COLUMNS)
            + stage3_scratch
        )

    input_bytes = n_modes * n_modes * value_bytes + sum(
        matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes for _, _, matrix in layout.chunks
    )
    allocation = allocation_bytes()
    budget = min(
        int(allocation * _WORKSPACE_FRACTION),
        max(_MIN_WORKSPACE_BYTES, _WORKSPACE_MULTIPLIER * input_bytes, workspace_bytes(1, 1)),
    )
    while workspace_bytes(columns, modes) > budget:
        if columns > 1:
            columns = max(1, columns // 2)
        elif modes > 1:
            modes = max(1, modes // 2)
        else:
            raise MemoryError(
                f"pair-first projection needs {workspace_bytes(1, 1)} bytes of workspace; "
                f"budget {budget} bytes ({_WORKSPACE_FRACTION} of the {allocation}-byte allocation)"
            )
    return columns, modes


def _plan_tiles(
    modes: np.ndarray,
    omega: np.ndarray,
    physical: np.ndarray,
    threshold: float,
    column_start: int = 0,
    column_stop: int | None = None,
) -> np.ndarray:
    """Plan int64 ``(tiles, 7)`` rows ``(slot, initial, channel, row_start, row_stop, column_start, column_stop)``.

    ``modes`` holds the ``(block,)`` initial indices, ``omega`` the sorted
    ``(n,)`` angular frequencies in rad/ps, ``physical`` the boolean mask.
    When ``column_stop`` is given, tiles are clipped to ``[column_start,
    column_stop)`` and empty tiles are omitted so tile memory stays bounded to
    one mode block at a time.
    """
    n_modes = omega.size
    if column_stop is None:
        column_stop = n_modes
    # Ignore trailing nonfinite inactive entries if called directly without pre-cleaning.
    finite_end = n_modes
    while finite_end > 0 and not np.isfinite(omega[finite_end - 1]):
        finite_end -= 1
    omega_finite = omega[:finite_end]
    col_stop = min(column_stop, finite_end)
    if col_stop <= column_start:
        return np.empty((0, 7), dtype=np.int64)
    w_col = omega_finite[column_start:col_stop]
    col_phys = physical[column_start:col_stop]
    if not np.any(col_phys):
        return np.empty((0, 7), dtype=np.int64)
    w_col_phys = w_col[col_phys]
    plans = []
    # Keep 32 rows at small/medium sizes and cap at _ROW_BLOCK for large cells.
    row_block = _ROW_BLOCK if n_modes <= _ROW_BLOCK else min(
        _ROW_BLOCK, max(_SMALL_ROW_BLOCK, (n_modes // 256) * 16),
    )
    padding = threshold * 1e-6 + 1e-12
    margin = threshold + padding
    c_min = w_col_phys[0] - margin
    c_max = w_col_phys[-1] + margin
    for slot, initial in enumerate(modes):
        wi = omega[initial]
        for channel in (0, 1):
            if channel == 0:
                r_lo = int(np.searchsorted(omega_finite, wi - c_max, side="left"))
                r_hi = int(np.searchsorted(omega_finite, wi - c_min, side="right"))
            else:
                r_lo = int(np.searchsorted(omega_finite, c_min - wi, side="left"))
                r_hi = int(np.searchsorted(omega_finite, c_max - wi, side="right"))
            if r_hi <= r_lo:
                continue
            r_phys = np.flatnonzero(physical[r_lo:r_hi]) + r_lo
            if r_phys.size == 0:
                continue
            targets = wi + (2 * channel - 1) * omega_finite[r_phys]
            lower = np.searchsorted(w_col, targets - margin, side="left") + column_start
            upper = np.searchsorted(w_col, targets + margin, side="right") + column_start
            keep = upper > lower
            if not np.any(keep):
                continue
            rows = r_phys[keep]
            lo_k = lower[keep]
            hi_k = upper[keep]
            # Bound the actual index span (row_stop - row_start <= row_block) so
            # gaps in the physical mask cannot blow up Stage-3 tile scratch.
            offset = 0
            while offset < rows.size:
                row_start = int(rows[offset])
                end = offset
                while (
                    end + 1 < rows.size
                    and end - offset + 1 < row_block
                    and int(rows[end + 1]) - row_start + 1 <= row_block
                ):
                    end += 1
                row_stop = int(rows[end]) + 1
                tile_left = min(int(lo_k[offset]), int(lo_k[end]))
                tile_right = max(int(hi_k[offset]), int(hi_k[end]))
                if tile_right > tile_left:
                    plans.append((slot, int(initial), channel, row_start, row_stop, tile_left, tile_right))
                offset = end + 1
    return np.asarray(plans, dtype=np.int64).reshape(-1, 7)


def _project(
    layout: GammaPairCSR,
    eigenvectors: np.ndarray,
    omega: np.ndarray,
    physical: np.ndarray,
    sigma: float,
    population: np.ndarray,
    hbar_factor: float = 1.0,
    *,
    broadening_cutoff: float | None = None,
) -> np.ndarray:
    """Project Gamma IFC3 to ``(n, 2)`` phase-space/THz in pure NumPy.

    ``layout`` owns IFC3 in eV/Angstrom^3. ``eigenvectors`` are the real
    mass-rescaled ``(n, n)`` eigenvectors, ``omega`` the ``(n,)`` angular
    frequencies in rad/ps (any order), ``physical`` the boolean ``(n,)`` mask,
    ``sigma`` the finite positive Gaussian width in THz, and ``population`` the
    ``(n,)`` occupation, with its classical hbar compensation supplied
    separately. Triplets with ``|delta omega| >= broadening_cutoff * 2*pi*sigma``
    are excluded; ``None`` selects the Gaussian default of
    ``dirac_kernel._DEFAULT_BROADENING_CUTOFFS``. Only strictly accepted
    physical triplets enter the Gaussian, occupation, and frequency-division
    arithmetic.
    """
    n_modes = layout.n_modes
    sigma = _validate_width(sigma)
    broadening_cutoff = _resolve_broadening_cutoff("gauss", broadening_cutoff)
    omega = np.asarray(omega, dtype=np.float64).reshape(-1)
    physical = np.asarray(physical, dtype=bool).reshape(-1)
    population = np.asarray(population, dtype=np.float64).reshape(-1)
    eigenvectors = np.asarray(eigenvectors, dtype=np.float64)
    if (
        omega.shape != (n_modes,)
        or physical.shape != (n_modes,)
        or population.shape != (n_modes,)
        or eigenvectors.shape != (n_modes, n_modes)
    ):
        raise ValueError("amorphous projection inputs do not match the packed layout shape")
    active_omega = omega[physical]
    if not np.all(np.isfinite(active_omega)) or np.any(active_omega == 0):
        raise ValueError("every physical mode requires a finite nonzero frequency")
    if not np.all(np.isfinite(population[physical])):
        raise ValueError("every physical mode requires a finite population")
    reduced = np.zeros((n_modes, 2), dtype=np.float64)
    if not np.any(physical):
        return reduced

    # Replace nonfinite inactive frequencies on a private copy so sorting and
    # binary-search window bounds never see NaN or Inf.
    omega = np.where(physical, omega, 0.0)
    # The tile planner needs ascending frequencies; permute the modes if they are not.
    order = np.argsort(omega, kind="stable")
    is_sorted = bool(np.all(order == np.arange(n_modes)))
    if not is_sorted:
        omega = omega[order]
        physical = physical[order]
        population = population[order]
        eigenvectors = eigenvectors[:, order]

    column_block, mode_block = _block_sizes(layout)
    mode_indices = np.flatnonzero(physical)
    blocks = [mode_indices[start:start + mode_block] for start in range(0, mode_indices.size, mode_block)]
    # Same evaluation order as the established projector, so both select
    # identical triplets at the window boundary for any cutoff.
    threshold = broadening_cutoff * 2 * np.pi * sigma
    angular_sigma = 2 * np.pi * sigma
    eigenvectors = np.ascontiguousarray(eigenvectors)
    eigenvectors_t = np.ascontiguousarray(eigenvectors.T)
    omega = np.ascontiguousarray(omega)
    population = np.ascontiguousarray(population)
    physical = np.ascontiguousarray(physical)
    scales = np.zeros(n_modes, dtype=np.float64)
    scales[physical] = _three_phonon_prefactor(omega[physical])
    contracted_buffer = np.empty(layout.pair_i.size * column_block, dtype=np.float64)
    intermediate_buffer = np.empty(mode_block * n_modes * column_block, dtype=np.float64)
    _logging.info(
        "Amorphous pair-first projection (NumPy): columns=%d, modes=%d",
        column_block,
        mode_block,
    )

    for column_start in range(0, n_modes, column_block):
        column_stop = min(n_modes, column_start + column_block)
        width = column_stop - column_start
        # Stage 1: contract owned CSR pair rows (index k) with column modes.
        contracted = contracted_buffer[:layout.pair_i.size * width].reshape(-1, width)
        column_slices = [
            (
                offset,
                np.ascontiguousarray(
                    eigenvectors[:, column_start + offset:min(column_stop, column_start + offset + _STAGE1_COLUMNS)]
                ),
            )
            for offset in range(0, width, _STAGE1_COLUMNS)
        ]
        for start, stop, matrix in layout.chunks:
            for offset, columns in column_slices:
                contracted[start:stop, offset:offset + columns.shape[1]] = matrix @ columns

        for block in blocks:
            # Plan tiles one mode block at a time to keep tile-table memory bounded.
            tiles = _plan_tiles(block, omega, physical, threshold, column_start, column_stop)
            if not tiles.size:
                continue
            trim_start, trim_stop = int(tiles[:, 5].min()), int(tiles[:, 6].max())
            trim_width = trim_stop - trim_start
            intermediate = intermediate_buffer[:block.size * n_modes * trim_width].reshape(
                block.size, n_modes, trim_width
            )
            initial_vectors = np.ascontiguousarray(eigenvectors[:, block])
            # Stage 2: contract central index i into (block, j, columns).
            for partner_j in range(n_modes):
                start, stop = int(layout.j_ptr[partner_j]), int(layout.j_ptr[partner_j + 1])
                if stop > start:
                    np.matmul(
                        initial_vectors[layout.pair_i[start:stop]].T,
                        contracted[start:stop, trim_start - column_start:trim_stop - column_start],
                        out=intermediate[:, partner_j, :],
                    )
                else:
                    intermediate[:, partner_j, :] = 0.0

            # Stage 3: contract partner j on window tiles and reduce strictly accepted pairs.
            for slot, initial, channel, r0, r1, c0, c1 in tiles:
                base = omega[initial] + (2 * channel - 1) * omega[r0:r1]
                diff = base[:, None] - omega[None, c0:c1]
                mask = (np.abs(diff) < threshold) & physical[r0:r1, None] & physical[None, c0:c1]
                if not mask.any():
                    continue
                ri, ci = np.nonzero(mask)
                potential = eigenvectors_t[r0:r1] @ intermediate[slot, :, c0 - trim_start:c1 - trim_start]
                phase = gaussian_delta(diff[ri, ci], angular_sigma)
                occupation = population_delta(
                    channel, population[r0 + ri], population[c0 + ci], population[initial], False
                )
                weight = phase * occupation
                squared = (potential[ri, ci] ** 2) / (omega[r0 + ri] * omega[c0 + ci]) * scales[initial]
                reduced[initial, 0] += weight.sum()
                reduced[initial, 1] += ((squared * hbar_factor) * weight).sum()
        _logging.info("Amorphous pair-first projection: columns %d/%d", column_stop, n_modes)

    if not is_sorted:
        reduced[order] = reduced.copy()
    return reduced
