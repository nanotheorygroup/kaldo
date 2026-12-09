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

if TYPE_CHECKING:
    from kaldo.observables.thirdorder import ThirdOrder

_PAIR_BATCH_ENTRIES = 1_000_000
_PAIR_CHUNK_ENTRIES = 8_000_000


def _rank8_ifc3(value, n_atoms, n_translations):
    """Normalize legacy flattened IFC3 storage without densifying COO data."""
    expected = (
        n_atoms,
        3,
        n_translations,
        n_atoms,
        3,
        n_translations,
        n_atoms,
        3,
    )
    if getattr(value, "ndim", None) == 8:
        if value.shape != expected:
            raise ValueError(
                f"third-order IFC shape {value.shape} does not match {expected}"
            )
        return value
    flattened = (
        n_atoms * 3,
        n_translations * n_atoms * 3,
        n_translations * n_atoms * 3,
    )
    if getattr(value, "ndim", None) == 3 and value.shape == flattened:
        return value.reshape(expected)
    raise ValueError(
        "third-order IFC value must have rank 8, or the legacy flattened "
        f"shape {flattened}"
    )


def gamma_mode_coords(value, n_atoms, n_translations, selection=slice(None)):
    """Int64 Gamma mode indices ``(3, batch)`` of the selected stored COO IFC3 entries.

    ``selection`` is a slice or an integer array of positions among the stored
    entries. The rows are the ``(central, partner-j, partner-k)`` Cartesian
    mode indices with the translations dropped; at Gamma both Fourier phases
    are one, so entries that share mode indices add. Accepts the rank-8 or the
    flattened rank-3 layout of ``_rank8_ifc3``. Computing the indices directly
    avoids sparse's multi-axis sum, which reshapes to ``n_modes**3`` rows and
    promotes coordinates narrower than int64 to uint64 (rejected by
    ``ufunc.reduceat``).
    """
    if value.fill_value != 0:
        raise ValueError("Gamma folding requires zero-filled sparse IFC3")
    n_modes = 3 * n_atoms
    coords = value.coords[:, selection]
    if coords.dtype.kind not in "iu":
        raise ValueError("third-order IFC coordinates must be integers")
    if any(np.any(axis < 0) or np.any(axis >= size) for axis, size in zip(coords, value.shape)):
        raise ValueError("third-order IFC coordinates are outside its shape")
    modes = np.empty((3, coords.shape[1]), dtype=np.int64)
    if value.shape == (n_modes, n_translations * n_modes, n_translations * n_modes):
        modes[0] = coords[0]
        np.remainder(coords[1], n_modes, out=modes[1], dtype=np.int64, casting="unsafe")
        np.remainder(coords[2], n_modes, out=modes[2], dtype=np.int64, casting="unsafe")
        return modes
    rank8 = (n_atoms, 3, n_translations, n_atoms, 3, n_translations, n_atoms, 3)
    if value.shape == rank8:
        for row, (atom, cartesian) in enumerate(((0, 1), (3, 4), (6, 7))):
            np.multiply(coords[atom], 3, out=modes[row], dtype=np.int64, casting="unsafe")
            modes[row] += coords[cartesian].astype(np.int64, copy=False)
        return modes
    _rank8_ifc3(value, n_atoms, n_translations)  # Raises the shape error for any other layout.
    raise AssertionError(f"unreachable for IFC3 shape {value.shape}")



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
    rank8 = _rank8_ifc3(value, n_atoms, n_translations)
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
