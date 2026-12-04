"""Pair-ordered compressed rows of the Gamma-folded third-order IFC.

The amorphous scalar projection contracts IFC3 one ``(i, j)`` pair row at a
time. This module packs the Gamma tensor ``Phi[i, j, k]`` into rows ordered by
``(j, i)`` with ``k`` as the column, summing translation copies in owned
float64 data. It reads the source only through
:meth:`~kaldo.observables.thirdorder.ThirdOrder._gamma_entries` and
:meth:`~kaldo.observables.thirdorder.ThirdOrder._gamma_slab`, never builds the
folded cube, and never modifies the source.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.sparse import csr_matrix
from sparse import COO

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

    Sparse storage is read in batches of stored entries and sorted by pair;
    dense storage is read one partner-``j`` slab at a time, with at most
    ``(n_modes, n_modes)`` scratch.

    Raises
    ------
    TypeError
        If the IFC3 values are not real, or ``3*n_atoms`` exceeds the int32
        range of ``pair_i``.
    ValueError
        If the storage does not match the atoms and translation support, or
        the Gamma tensor is not finite.
    """
    n_modes = 3 * len(third.atoms)
    if n_modes > np.iinfo(np.int32).max:
        raise TypeError("pair packing requires int32 Cartesian indices")
    if not isinstance(third.value, COO):
        return _pack_dense(third, n_modes)  # the first slab read validates the storage
    third._gamma_entries(slice(0, 0))  # validates storage even when there are no entries
    return _pack_sparse(third, third.value.nnz, n_modes)


def _pack_dense(third: ThirdOrder, n_modes: int) -> GammaPairCSR:
    """Pack dense storage one ``(n_modes, n_modes)`` slab per partner ``j``."""
    pairs, chunks = [], []
    j_ptr = np.zeros(n_modes + 1, dtype=np.int64)
    for partner_j in range(n_modes):
        slab = third._gamma_slab(partner_j)
        if not np.all(np.isfinite(slab)):
            raise ValueError("pair projection requires finite IFC3")
        active = np.flatnonzero(np.any(slab != 0, axis=1)).astype(np.int32)
        start, stop = int(j_ptr[partner_j]), int(j_ptr[partner_j]) + active.size
        pairs.append(active)
        if active.size:
            chunks.append((start, stop, csr_matrix(slab[active], dtype=np.float64)))
        j_ptr[partner_j + 1] = stop
    return GammaPairCSR(n_modes, np.concatenate(pairs), j_ptr, tuple(chunks))


def _pack_sparse(third: ThirdOrder, n_entries: int, n_modes: int) -> GammaPairCSR:
    """Sort stored entries by pair, then gather columns and values in chunks.

    The first pass keeps one int64 key per stored entry and its sorting
    permutation. The second gathers at most ``_PAIR_CHUNK_ENTRIES`` entries per
    chunk; a chunk never splits a pair row, and duplicates from translation
    copies are summed within it.
    """
    pair_keys = np.empty(n_entries, dtype=np.int64)
    for start in range(0, n_entries, _PAIR_BATCH_ENTRIES):
        stop = min(start + _PAIR_BATCH_ENTRIES, n_entries)
        central, partner_j, _, _ = third._gamma_entries(slice(start, stop))
        pair_keys[start:stop] = partner_j * n_modes + central
    order = np.argsort(pair_keys, kind="stable")
    pair_ids, row_starts = [], []
    previous = -1
    for start in range(0, n_entries, _PAIR_BATCH_ENTRIES):
        keys = pair_keys[order[start:start + _PAIR_BATCH_ENTRIES]]
        distinct = np.concatenate(([keys[0] != previous], keys[1:] != keys[:-1]))
        offsets = np.flatnonzero(distinct)
        pair_ids.append(keys[offsets])
        row_starts.append(start + offsets)
        previous = keys[-1]
    del pair_keys
    pair_ids = np.concatenate(pair_ids) if pair_ids else np.empty(0, dtype=np.int64)
    raw_ptr = np.concatenate((*row_starts, np.array([n_entries], dtype=np.int64)))
    pair_i = (pair_ids % n_modes).astype(np.int32)
    j_ptr = np.searchsorted(pair_ids, np.arange(n_modes + 1, dtype=np.int64) * n_modes)
    del pair_ids, row_starts
    chunks = []
    start = 0
    while start < pair_i.size:
        target = min(n_entries, int(raw_ptr[start]) + _PAIR_CHUNK_ENTRIES)
        stop = max(start + 1, int(np.searchsorted(raw_ptr, target, side="right")) - 1)
        stop = min(stop, pair_i.size)
        offset, end = int(raw_ptr[start]), int(raw_ptr[stop])
        pointer_dtype = np.int32 if end - offset <= np.iinfo(np.int32).max else np.int64
        indices = np.empty(end - offset, dtype=pointer_dtype)
        data = np.empty(end - offset, dtype=np.float64)
        for position in range(offset, end, _PAIR_BATCH_ENTRIES):
            selection = order[position:min(position + _PAIR_BATCH_ENTRIES, end)]
            _, _, partner_k, values = third._gamma_entries(selection)
            destination = slice(position - offset, position - offset + selection.size)
            indices[destination] = partner_k
            data[destination] = values
        if not np.all(np.isfinite(data)):
            raise ValueError("pair projection requires finite IFC3")
        indptr = (raw_ptr[start:stop + 1] - offset).astype(pointer_dtype)
        matrix = csr_matrix((data, indices, indptr), shape=(stop - start, n_modes), copy=False)
        matrix.sum_duplicates()
        if not np.all(np.isfinite(matrix.data)):
            raise ValueError("pair projection requires finite IFC3 after Gamma folding")
        chunks.append((start, stop, matrix))
        start = stop
    return GammaPairCSR(n_modes, pair_i, j_ptr.astype(np.int64, copy=False), tuple(chunks))
