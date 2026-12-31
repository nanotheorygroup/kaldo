r"""Single-pass FP64 process-centric three-phonon projection for symmetric amorphous IFC3.

Computes ``V[a, b, c] = sum_{i,j,k} Phi[i, j, k] e[i, a] e[j, b] e[k, c]`` once per
energy-conserving triplet ``a + b <-> c`` with ``a <= b`` and scatters the exact
mergers/splits into phase space and linewidths for all three modes.
"""

from typing import Callable, NamedTuple

import numpy as np
import torch

from kaldo.controllers.anharmonic import GAMMA_TO_THZ, HBAR, csr_tensor, free_memory_bytes
from kaldo.helpers.logger import get_logger

logging = get_logger()

SYMMETRY_TOLERANCE = 1e-13
_ATOMS_PER_BLOCK = 16
_GROUP = 64
_BATCH = 8
_ROWS = 64
_MAX_PROCESSES = 2**23
_FEWEST_COLUMNS = 256
_USABLE_SHARE = 0.7
_CPU_SCRATCH_BYTES = 256 * 1024**2
_LOOKUP_CHUNK = 2**25


class Broadening(NamedTuple):
    function: Callable
    width: float
    threshold: float


class Vibrations(NamedTuple):
    omega: np.ndarray
    eigenvectors: np.ndarray


class AtomBlock(NamedTuple):
    rows: slice
    columns: torch.Tensor
    pairs: slice
    pair_row: torch.Tensor
    pair_column: torch.Tensor


class PackedIfc3(NamedTuple):
    coordinates: np.ndarray
    matrix: torch.Tensor
    blocks: list
    asymmetry: float


def pack_ifc3(i, j, k, data, n_modes, device):
    """Pack Gamma IFC3 triplets into spatially blocked CSR format and check permutation symmetry."""
    coordinates = _neighbours_together(j // 3, k // 3, n_modes // 3)
    place = np.empty(n_modes, dtype=np.int64)
    place[coordinates] = np.arange(n_modes)
    place_t = torch.from_numpy(place).to(device)
    keys = torch.zeros(len(data), dtype=torch.int64, device=device)
    for index in (j, k, i):
        keys.mul_(n_modes).add_(place_t[torch.from_numpy(index).to(device)])
    keys, values = sum_repeated(keys, torch.from_numpy(data).to(device))
    pairs, entries_per_pair = torch.unique_consecutive(keys // n_modes, return_counts=True)
    first_entry = torch.nn.functional.pad(torch.cumsum(entries_per_pair, 0), (1, 0))
    index_type = torch.int32 if len(keys) < 2**31 else torch.int64
    matrix = csr_tensor(first_entry.to(index_type), (keys % n_modes).to(index_type), values, (len(pairs), n_modes))
    return PackedIfc3(coordinates, matrix, _atom_blocks(pairs, n_modes), _exchange_asymmetry(keys, values, n_modes))


def _neighbours_together(j_atoms, k_atoms, n_atoms):
    connected = np.zeros((n_atoms, n_atoms), dtype=bool)
    connected[j_atoms, k_atoms] = True
    connected |= connected.T
    neighbours = [np.flatnonzero(row) for row in connected]
    degree = connected.sum(axis=1)
    free, links, order = np.ones(n_atoms, dtype=bool), np.zeros(n_atoms, dtype=np.int64), []
    while len(order) < n_atoms:
        covered, shared = np.zeros(n_atoms, dtype=bool), np.zeros(n_atoms, dtype=np.int64)
        for size in range(min(_ATOMS_PER_BLOCK, n_atoms - len(order))):
            cost = degree - shared if size else -links
            atom = int(np.argmin(np.where(free, cost, n_atoms + 1)))
            order.append(atom)
            free[atom] = False
            links[neighbours[atom]] += 1
            new = neighbours[atom][~covered[neighbours[atom]]]
            covered[new] = True
            shared += connected[new].sum(axis=0)
    return (3 * np.array(order)[:, None] + np.arange(3)).ravel()


def sum_repeated(keys, values):
    keys, order = torch.sort(keys)
    values = values[order]
    if len(keys) and bool((keys[1:] == keys[:-1]).any()):
        keys, group = torch.unique_consecutive(keys, return_inverse=True)
        sums = torch.zeros((len(keys), *values.shape[1:]), dtype=values.dtype, device=values.device)
        values = sums.index_add_(0, group, values)
    return keys, values


def _exchange_asymmetry(keys, values, n_modes):
    worst, squares = 0.0, [0.0, 0.0]
    for start in range(0, len(keys), _LOOKUP_CHUNK):
        chunk = slice(start, start + _LOOKUP_CHUNK)
        pair, i = keys[chunk] // n_modes, keys[chunk] % n_modes
        j, k = pair // n_modes, pair % n_modes
        for number, exchanged in enumerate(((k * n_modes + j) * n_modes + i, (j * n_modes + i) * n_modes + k)):
            found = torch.searchsorted(keys, exchanged).clamp_(max=len(keys) - 1)
            is_stored = keys[found] == exchanged
            difference = values[chunk] - torch.where(is_stored, values[found], 0.0)
            worst = max(worst, float(difference.abs().max()))
            squares[number] += float((difference.square() * torch.where(is_stored, 1.0, 2.0)).sum())
    largest = float(values.abs().max()) if len(values) else 0.0
    return max(worst / largest, max(squares)**0.5 / float(values.norm())) if largest > 0 else 0.0


def _atom_blocks(pairs, n_modes):
    j, k = pairs // n_modes, pairs % n_modes
    starts = torch.arange(0, n_modes, 3 * _ATOMS_PER_BLOCK, device=pairs.device)
    bounds = torch.searchsorted(j, starts).tolist() + [len(pairs)]
    blocks = []
    for row, first, last in zip(starts.tolist(), bounds, bounds[1:]):
        columns, pair_column = torch.unique(k[first:last], return_inverse=True)
        rows = slice(row, min(row + 3 * _ATOMS_PER_BLOCK, n_modes))
        blocks.append(AtomBlock(rows, columns, slice(first, last), j[first:last] - row, pair_column))
    return blocks


def project_symmetric_processes(triplets, vibrations, population, broadening, device):
    """Return ``(n_active, 2)`` phase space and linewidths in FP64, or ``None`` if IFC3 is asymmetric or cannot fit."""
    *indices, data = triplets
    n_modes = len(vibrations.eigenvectors)
    ifc3 = pack_ifc3(*indices, data, n_modes, device)
    if ifc3.asymmetry > SYMMETRY_TOLERANCE:
        logging.info(
            f"The third-order force constants change by {ifc3.asymmetry:.1e} (relative) when their atoms are "
            "exchanged; falling back to the streaming loop."
        )
        return None

    omega = vibrations.omega
    reach = broadening.threshold * (1 + 1e-6) + 1e-12
    n_central = np.searchsorted(omega, (omega[-1] + reach) / 2, side="right")

    with torch.inference_mode():
        eigenvectors = torch.from_numpy(
            np.ascontiguousarray(vibrations.eigenvectors[ifc3.coordinates], dtype=np.float64)
        ).to(device)
        sizes = _choose_sizes(ifc3, len(omega), device)
        if sizes is None:
            logging.info("Symmetric glass projection does not fit in scratch budget; falling back to streaming loop.")
            return None
        group, n_columns = sizes
        logging.info(
            f"Glass projection ({device.type}): {n_central} of {len(omega)} vibrations calculate, "
            f"{group} at a time, {n_columns} columns"
        )
        reducer = _ProcessSum(omega, population, broadening, device)
        groups = _slices(slice(0, n_central), group)
        if not groups:
            return reducer.result()

        largest_group = groups[0].stop - groups[0].start
        scratch = eigenvectors.new_empty(len(eigenvectors) * largest_group * n_columns)
        for central in groups:
            values = _contract_first(ifc3.matrix, eigenvectors[:, central].contiguous())
            dense_blocks = [_dense_block(block, values) for block in ifc3.blocks]
            first_column = np.searchsorted(omega, 2 * omega[central.start] - reach)
            for columns in _slices(slice(first_column, len(omega)), n_columns):
                right = eigenvectors[:, columns]
                contracted = scratch[:len(right) * values.shape[1] * right.shape[1]].view(
                    len(right), values.shape[1], -1
                )
                for block, dense in zip(ifc3.blocks, dense_blocks):
                    torch.mm(
                        dense.flatten(0, 1),
                        right.index_select(0, block.columns),
                        out=contracted[block.rows].flatten(0, 1),
                    )
                for a in _slices(central, _BATCH):
                    for part in _split_windows(_energy_windows(omega, a, columns, reach), a):
                        local = slice(a.start - central.start, a.stop - central.start)
                        widest = int((part.c_stop - part.c_start).max())
                        couplings = eigenvectors.new_zeros((a.stop - a.start, len(part.b_start), _ROWS, widest))
                        _write_couplings(couplings, eigenvectors, contracted[:, local], part, columns.start)
                        reducer.add(couplings, a, part)
        return reducer.result()


def _choose_sizes(ifc3, n_active, device):
    n_pairs, n_modes = ifc3.matrix.shape
    free = free_memory_bytes(device) if device.type == "cuda" else _CPU_SCRATCH_BYTES
    dense_entries = sum((block.rows.stop - block.rows.start) * len(block.columns) for block in ifc3.blocks)
    for group in (_GROUP, _GROUP // 2, _GROUP // 4, _BATCH):
        for_values = 2 * 8 * n_pairs * group
        for_blocks = 8 * dense_entries * group
        for_columns = _USABLE_SHARE * free - for_values - for_blocks
        n_columns = min(n_active, int(for_columns // (8 * n_modes * (group + 1))))
        if n_columns >= min(n_active, _FEWEST_COLUMNS):
            return group, n_columns
    return None


def _slices(whole, size):
    return [slice(start, min(start + size, whole.stop)) for start in range(whole.start, whole.stop, size)]


def _contract_first(matrix, left):
    if not len(matrix):
        return left.new_zeros((0, left.shape[1]))
    return torch.sparse.mm(matrix, left)


def _dense_block(block, values):
    n_rows = block.rows.stop - block.rows.start
    dense = torch.zeros((n_rows, values.shape[1], len(block.columns)), dtype=torch.float64, device=values.device)
    dense[block.pair_row, :, block.pair_column] = values[block.pairs]
    return dense


class Windows(NamedTuple):
    b_start: np.ndarray
    b_stop: np.ndarray
    c_start: np.ndarray
    c_stop: np.ndarray


def _energy_windows(omega, a, columns, reach):
    slowest, fastest = omega[a.start], omega[a.stop - 1]
    first = max(a.start, np.searchsorted(omega, omega[columns.start] - fastest - reach))
    last = np.searchsorted(omega, omega[columns.stop - 1] - slowest + reach, side="right")
    b_start = np.arange(first, last, _ROWS)
    b_stop = np.minimum(b_start + _ROWS, last)
    c_start = np.searchsorted(omega, slowest + omega[b_start] - reach)
    c_stop = np.searchsorted(omega, fastest + omega[b_stop - 1] + reach, side="right")
    windows = Windows(b_start, b_stop, np.maximum(c_start, columns.start), np.minimum(c_stop, columns.stop))
    used = windows.c_stop > windows.c_start
    return Windows(*(bounds[used] for bounds in windows))


def _split_windows(windows, a):
    if not len(windows.b_start):
        return
    widest = int((windows.c_stop - windows.c_start).max())
    n_blocks = max(1, _MAX_PROCESSES // ((a.stop - a.start) * _ROWS * widest))
    for start in range(0, len(windows.b_start), n_blocks):
        yield Windows(*(bounds[start:start + n_blocks] for bounds in windows))


def _write_couplings(couplings, eigenvectors, contracted, windows, left):
    for block in range(len(windows.b_start)):
        b_start, b_stop, c_start, c_stop = (int(bounds[block]) for bounds in windows)
        rows = eigenvectors[:, b_start:b_stop].T
        of_each_a = contracted[:, :, c_start - left:c_stop - left].unbind(1)
        results = couplings[:, block, :b_stop - b_start, :c_stop - c_start].unbind(0)
        for columns, result in zip(of_each_a, results):
            torch.mm(rows, columns, out=result)


class _ProcessSum:
    def __init__(self, omega, population, broadening, device):
        self.n_active = len(population)
        self.broadening = broadening
        self.width = torch.tensor(broadening.width, dtype=torch.float64, device=device)
        self.omega = torch.from_numpy(np.append(omega, np.inf)).to(device)
        self.population = torch.from_numpy(np.append(population, 0.0)).to(device)
        self.phase_space = torch.zeros_like(self.population)
        self.gamma = torch.zeros_like(self.population)

    def add(self, couplings, a, windows):
        n_a, _, n_b, n_c = couplings.shape
        device = couplings.device
        a_idx = torch.arange(a.start, a.stop, device=device)
        b_start, b_stop, c_start, c_stop = torch.from_numpy(np.stack(windows)).to(device)
        b, c = self._places(b_start, b_stop, n_b), self._places(c_start, c_stop, n_c)
        omega_a = self.omega[a_idx].view(n_a, 1, 1, 1)
        omega_b, omega_c = self.omega[b][None, :, :, None], self.omega[c][None, :, None, :]
        once = 0.5 * (1 + torch.sign(b[None, :, :, None] - a_idx.view(n_a, 1, 1, 1)))
        merger = once * self._delta(omega_a + omega_b - omega_c)
        split = once * 0.5 * (self._delta(omega_c - omega_a - omega_b) + self._delta(omega_c - omega_b - omega_a))
        prefactor = np.pi * HBAR / 4 * GAMMA_TO_THZ
        strength = couplings.square() * (prefactor / (omega_a * omega_b * omega_c))
        for total, factor in ((self.phase_space, 1.0), (self.gamma, strength)):
            self._add_mergers(merger * factor, a_idx, b, c, total)
            self._add_splits(split * factor, a_idx, b, c, total)

    def _delta(self, mismatch):
        mismatch = mismatch.abs()
        return torch.where(mismatch < self.broadening.threshold, self.broadening.function(mismatch, self.width), 0.0)

    def _places(self, start, stop, length):
        places = start[:, None] + torch.arange(length, device=start.device)
        return torch.where(places < stop[:, None], places, self.n_active)

    def _add_mergers(self, rate, a, b, c, total):
        n_a, n_b, n_c = self.population[a], self.population[b], self.population[c]
        ab = rate.sum(3)
        of_a = (ab * n_b[None, :, :]).sum((1, 2)) - (rate.sum(2) * n_c[None, :, :]).sum((1, 2))
        total.index_add_(0, a, of_a)
        of_b = (ab * n_a[:, None, None]).sum(0) - (rate.sum(0) * n_c[:, None, :]).sum(2)
        total.index_add_(0, b.flatten(), of_b.flatten())

    def _add_splits(self, rate, a, b, c, total):
        n_a, n_b = self.population[a], self.population[b]
        ac, bc = rate.sum(2), rate.sum(0)
        of_c = ac.sum(0) + (ac * n_a[:, None, None]).sum(0) + (bc * n_b[:, :, None]).sum(1)
        total.index_add_(0, c.flatten(), of_c.flatten())

    def result(self):
        return torch.stack((self.phase_space, self.gamma), dim=-1)[:self.n_active].cpu().numpy()
