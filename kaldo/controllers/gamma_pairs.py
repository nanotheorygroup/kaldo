"""Pair-ordered compressed rows of the Gamma-folded third-order IFC.

The amorphous scalar projection contracts IFC3 one ``(i, j)`` pair row at a
time. This module packs the Gamma tensor ``Phi[i, j, k]`` into rows ordered by
``(j, i)`` with ``k`` as the column, summing translation copies in owned
float64 data. Stored entries are read in batches, so the folded cube is never
built and the source is never modified.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.sparse import csr_matrix
from sparse import COO

from kaldo.observables.thirdorder import gamma_mode_coords

if TYPE_CHECKING:
    from kaldo.observables.thirdorder import ThirdOrder

_PAIR_BATCH_ENTRIES = 1_000_000
_PAIR_CHUNK_ENTRIES = 8_000_000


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

    Dense storage is converted to ``sparse.COO`` on entry; a dense IFC3 is
    practical only for small cells. Stored entries are first sorted by pair,
    keeping one int64 key per entry, then gathered in chunks of at most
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
    value = third.value
    if not isinstance(value, COO):
        value = COO.from_numpy(np.asarray(value))
    if value.dtype.kind not in "biuf":
        raise TypeError("pair projection requires real IFC3 values")
    if value.fill_value != 0:
        raise ValueError("pair projection requires zero-filled sparse IFC3")
    n_atoms, n_translations, n_entries = len(third.atoms), third.n_translations, value.nnz
    n_modes = 3 * n_atoms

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
