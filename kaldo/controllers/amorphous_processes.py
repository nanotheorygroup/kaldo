r"""Phase space and linewidths of a glass, one three-phonon process after the other.

One vibration can split into two, or two can merge into one. Both are the same process ``a + b <-> c`` with
``omega_a + omega_b ~ omega_c``, seen from different members. Its coupling is

    V[a, b, c] = sum_ijk Phi[i, j, k] e[i, a] e[j, b] e[k, c].

With the vibrations sorted by frequency and ``a <= b``,

    rate = hbar pi / 4 * V**2 / (omega_a omega_b omega_c) * delta(omega_a + omega_b - omega_c)

adds to the linewidths

    of a:  rate * (n_b - n_c),        of b:  rate * (n_a - n_c),        of c:  rate * (1 + n_a + n_b).

For ``a = b`` the process counts half. The phase space is the same sum without ``V**2 / (omega_a omega_b omega_c)``.
These are the terms of :func:`kaldo.controllers.anharmonic.calculate_ps_and_gamma`, in another order. In the code,
*mergers* are the terms of ``a`` and ``b``, which merge into ``c``, and *splits* are the terms of ``c``, which splits
into ``a`` and ``b``.

In floating point, whether a process at the very edge of the broadening counts depends on the order of the sum. Each
member keeps the order of kALDo's loop over all pairs: ``(omega_a + omega_b) - omega_c`` for ``a`` and ``b``, and half
each of ``(omega_c - omega_a) - omega_b`` and ``(omega_c - omega_b) - omega_a`` for ``c``.

When the IFC3 is symmetric under exchange of its atoms, the three members share one coupling, and one pass over the
processes is enough. Otherwise kALDo contracts the member whose linewidth is wanted with the first index ``i`` and sums
over both orders of the other two. That takes four passes with the indices in another order, see ``_FOUR_PASSES``.

Two kinds of zeros are never calculated, and nothing else is left out:

- *Force constants that are exactly zero.* The atoms are ordered so that neighbours stand together. For a block of
  atoms ``j`` only the atoms ``k`` that share force constants with it are multiplied.
- *Processes that do not conserve energy.* For a few neighbouring ``a`` and ``b`` the possible ``c`` are one short
  range of the sorted vibrations. The exact condition of the broadening function is then applied to each process in it.

The slowest member ``a`` always calculates the coupling. As ``2 omega_a <= omega_c``, only vibrations up to half of the
highest frequency do so.

The steps, for a group of vibrations ``a`` at a time:

    values[jk, a] = sum_i Phi[jk, i] e[i, a]                sparse
    contracted[j, a, c] = sum_k values[jk, a] e[k, c]       blocks of neighbouring atoms
    V[a, b, c] = sum_j e[j, b] contracted[j, a, c]          c inside the energy window of a and b

Three sizes divide the work: ``_GROUP`` vibrations ``a`` share the first two products; ``_BATCH`` of them share the
energy windows; and each window belongs to ``_ROWS`` neighbouring vibrations ``b``.

The last two steps may run in single precision. The rest is FP64, so small contributions still add up correctly.

The groups are independent, so several cards can share them. Each card holds all vibrations and force constants and has
its own sums, which are added at the end. A card works through its calls by itself. One thread hands them out, a few
hundred to each card in turn, and nothing in between may wait for a card.
"""

from itertools import zip_longest
from typing import Callable, NamedTuple

import numpy as np
import torch

from kaldo.controllers.anharmonic import GAMMA_TO_THZ, HBAR, csr_tensor, free_memory_bytes
from kaldo.helpers.logger import get_logger

logging = get_logger()

# Largest asymmetry of the IFC3 (see _exchange_asymmetry) that takes one pass. In double precision that is rounding
# only: summing translations or averaging over the six orders leaves some 1e-16. In single precision it is one unit of
# rounding, 1.2e-7. There one pass is an approximation if the asymmetry is real. This limits the asymmetry, not the
# error of a linewidth.
SYMMETRY_TOLERANCES = {torch.float64: 1e-13, torch.float32: 2.0**-23}
_ATOMS_PER_BLOCK = 16
_GROUP = 64  # vibrations a that share the products with the force constants
_BATCH = 8  # vibrations a that share the energy windows
_ROWS = 64  # vibrations b that share one energy window
_BLOCKS_PER_TURN = 32  # blocks of atoms multiplied before the next card gets work
_WINDOWS_PER_TURN = 32  # one product each for every a of a batch; an L40S took 256 products without waiting, not 448
_MAX_PROCESSES = 2**23  # processes summed at a time, 8 bytes each in several temporary arrays
_FEWEST_COLUMNS = 256  # vibrations c held at a time; fewer make the products slow
_USABLE_SHARE = 0.7  # of the free memory; the rest is for smaller arrays and the workspace of the libraries
_CPU_SCRATCH_BYTES = 2**32
_LOOKUP_CHUNK = 2**25


class Broadening(NamedTuple):
    """The broadening function ``delta(mismatch, width)``; it counts for mismatches below ``threshold`` (rad/ps)."""
    function: Callable
    width: float
    threshold: float


class Vibrations(NamedTuple):
    """The active vibrations of a glass, sorted by frequency.

    omega : (n_active,) float64 array, angular frequencies in rad/ps
    eigenvectors : (n_modes, n_active) float64 array, mass-scaled, one column per vibration
    """
    omega: np.ndarray
    eigenvectors: np.ndarray


class AtomBlock(NamedTuple):
    """Neighbouring atoms ``j`` and the coordinates ``k`` that share force constants with them."""
    rows: slice  # coordinates j, in the order of PackedIfc3.coordinates
    columns: torch.Tensor  # coordinates k
    pairs: slice  # the pairs (j, k) of this block
    pair_row: torch.Tensor  # place of each pair in rows
    pair_column: torch.Tensor  # place of each pair in columns


class Pass(NamedTuple):
    """One pass over all processes: the IFC3 index that goes with each member, and who gets how much of the rates."""
    indices: tuple  # of a, b, c
    to_a: float
    to_b: float
    to_c_from_ab: float  # with the mismatch (omega_c - omega_a) - omega_b
    to_c_from_ba: float  # with the mismatch (omega_c - omega_b) - omega_a


_ONE_PASS = Pass((0, 1, 2), 1.0, 1.0, 0.5, 0.5)
_FOUR_PASSES = (
    Pass((0, 1, 2), 1.0, 0.0, 0.0, 0.0),  # Phi[a, b, c]
    Pass((1, 0, 2), 0.0, 1.0, 0.0, 0.0),  # Phi[b, a, c]
    Pass((1, 2, 0), 0.0, 0.0, 0.5, 0.0),  # Phi[c, a, b]
    Pass((2, 1, 0), 0.0, 0.0, 0.0, 0.5),  # Phi[c, b, a]
)


class PackedIfc3(NamedTuple):
    """IFC3 with one row per pair ``(j, k)`` that has force constants.

    coordinates : (n_modes,) int array, the original coordinate at each place of the new order
    matrix : (n_pairs, n_modes) float64 CSR tensor over ``i``, pairs sorted by ``(j, k)``
    blocks : list of AtomBlock
    asymmetry : float, see :func:`_exchange_asymmetry`
    """
    coordinates: np.ndarray
    matrix: torch.Tensor
    blocks: list
    asymmetry: float

    def to(self, device):
        """Return the same on ``device``; what is there already is not copied."""
        matrix = csr_tensor(self.matrix.crow_indices().to(device), self.matrix.col_indices().to(device),
                            self.matrix.values().to(device), self.matrix.shape)
        blocks = [AtomBlock(*(x.to(device) if isinstance(x, torch.Tensor) else x for x in block))
                  for block in self.blocks]
        return self._replace(matrix=matrix, blocks=blocks)


# ---------------------------------------------------------------------------
# Force constants
# ---------------------------------------------------------------------------
def pack_ifc3(i, j, k, data, n_modes, device):
    """Return the :class:`PackedIfc3` of the entries.

    ``i``, ``j``, ``k`` are integer arrays and ``data`` a float64 array, all ``(n_entries,)``. Repeated entries, for
    example of several translations, are summed first.
    """
    coordinates = _neighbours_together(j // 3, k // 3, n_modes // 3)
    place = np.empty(n_modes, dtype=np.int64)
    place[coordinates] = np.arange(n_modes)
    place = torch.from_numpy(place).to(device)
    keys = torch.zeros(len(data), dtype=torch.int64, device=device)
    for index in (j, k, i):
        keys.mul_(n_modes).add_(place[torch.from_numpy(index).to(device)])
    keys, values = sum_repeated(keys, torch.from_numpy(data).to(device))
    pairs, entries_per_pair = torch.unique_consecutive(keys // n_modes, return_counts=True)
    first_entry = torch.nn.functional.pad(torch.cumsum(entries_per_pair, 0), (1, 0))
    index_type = torch.int32 if len(keys) < 2**31 else torch.int64
    matrix = csr_tensor(first_entry.to(index_type), (keys % n_modes).to(index_type), values, (len(pairs), n_modes))
    return PackedIfc3(coordinates, matrix, _atom_blocks(pairs, n_modes), _exchange_asymmetry(keys, values, n_modes))


def _neighbours_together(j_atoms, k_atoms, n_atoms):
    """Return all coordinates, ordered so that consecutive blocks of atoms share most of their neighbours.

    A block starts with the free atom that has most neighbours in the blocks before. It grows by the atom that adds the
    fewest new neighbours.
    """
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
    """Return the sorted distinct ``keys`` and the sum of the ``values`` of each; ``values`` has a row per key."""
    keys, order = torch.sort(keys)
    values = values[order]
    if len(keys) and bool((keys[1:] == keys[:-1]).any()):
        keys, group = torch.unique_consecutive(keys, return_inverse=True)
        sums = torch.zeros((len(keys), *values.shape[1:]), dtype=values.dtype, device=values.device)
        values = sums.index_add_(0, group, values)
    return keys, values


def _exchange_asymmetry(keys, values, n_modes):
    """Return how much the entries differ from their exchanged partners.

    This is the larger of two numbers: the largest difference relative to the largest entry, and the L2 norm of all
    differences relative to that of all entries. The first notices a few wrong entries, the second notices small
    differences in very many entries.

    ``keys`` are the sorted ``(j * n_modes + k) * n_modes + i``. An entry that is not stored is zero. Two exchanges
    generate all six orders of the three atoms.
    """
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
            # An entry without a partner differs in both places, and only one of them is visited.
            squares[number] += float((difference.square() * torch.where(is_stored, 1.0, 2.0)).sum())
    largest = float(values.abs().max()) if len(values) else 0.0
    return max(worst / largest, max(squares)**0.5 / float(values.norm())) if largest > 0 else 0.0


def _atom_blocks(pairs, n_modes):
    """Cut the sorted ``pairs`` ``j * n_modes + k`` into the :class:`AtomBlock` of consecutive atoms ``j``."""
    j, k = pairs // n_modes, pairs % n_modes
    starts = torch.arange(0, n_modes, 3 * _ATOMS_PER_BLOCK, device=pairs.device)
    bounds = torch.searchsorted(j, starts).tolist() + [len(pairs)]
    blocks = []
    for row, first, last in zip(starts.tolist(), bounds, bounds[1:]):
        columns, pair_column = torch.unique(k[first:last], return_inverse=True)
        rows = slice(row, min(row + 3 * _ATOMS_PER_BLOCK, n_modes))
        blocks.append(AtomBlock(rows, columns, slice(first, last), j[first:last] - row, pair_column))
    return blocks


# ---------------------------------------------------------------------------
# Projection
# ---------------------------------------------------------------------------
def project_processes(triplets, vibrations, populations, broadening, dtype, devices, with_four_passes=True):
    """Return the phase space and the linewidths of every vibration for several sets of populations.

    Parameters
    ----------
    triplets : (i, j, k, data)
        IFC3 at Gamma: three integer arrays and a float64 array, all ``(n_entries,)``, in units of
        :mod:`kaldo.observables.thirdorder`. ``i`` goes with the vibration whose linewidth is wanted.
    vibrations : Vibrations
    populations : (n_active, n_sets) float64 array
        Occupations, for example one column per temperature.
    broadening : Broadening
    dtype : torch.dtype
        Number format of the products with ``e[j, b]`` and ``e[k, c]``. Everything else is FP64, above all the squares
        and the sums.
    devices : list of torch.device
        They share the work. A device may be named more than once.
    with_four_passes : bool
        False gives up on IFC3 that need four passes.

    Returns
    -------
    (n_active, n_sets, 2) float64 array, or None after giving up
        Phase space in ps/rad and linewidth in rad/ps.
    """
    *indices, data = triplets
    n_modes = len(vibrations.eigenvectors)
    ifc3 = pack_ifc3(*indices, data, n_modes, devices[0])
    if ifc3.asymmetry <= SYMMETRY_TOLERANCES[dtype]:
        if ifc3.asymmetry > SYMMETRY_TOLERANCES[torch.float64]:
            logging.info(f"The third-order force constants change by {ifc3.asymmetry:.1e} (relative) when their "
                         "atoms are exchanged. As an approximation, 'fp32' neglects that; 'fp64' does not.")
        return _project_pass(ifc3, _ONE_PASS, vibrations, populations, broadening, dtype, devices)
    logging.info(f"The third-order force constants change by {ifc3.asymmetry:.1e} (relative) when their atoms are "
                 f"exchanged, so {'four passes are' if with_four_passes else 'the streaming loop is'} used. "
                 "Symmetric ones can be several times faster.")
    if not with_four_passes:
        return None
    total = _project_pass(ifc3, _FOUR_PASSES[0], vibrations, populations, broadening, dtype, devices)
    for next_pass in _FOUR_PASSES[1:]:
        ifc3 = None  # frees the memory before the next copy
        ifc3 = pack_ifc3(*(indices[index] for index in next_pass.indices), data, n_modes, devices[0])
        total += _project_pass(ifc3, next_pass, vibrations, populations, broadening, dtype, devices)
    return total


def _project_pass(ifc3, this_pass, vibrations, populations, broadening, dtype, devices):
    """Return the part of :func:`project_processes` that the :class:`Pass` ``this_pass`` gives."""
    omega = vibrations.omega
    reach = broadening.threshold * (1 + 1e-6) + 1e-12  # the windows are a little too large, never too small
    n_central = np.searchsorted(omega, (omega[-1] + reach) / 2, side="right")  # a <= b, so 2 omega_a <= omega_c
    with torch.inference_mode():
        on_host = torch.from_numpy(vibrations.eigenvectors[ifc3.coordinates])
        eigenvectors = on_host.to(device=devices[0], dtype=dtype)
        shares = [_Share(ifc3.to(device), eigenvectors.to(device),
                         _ProcessSum(omega, populations, broadening, this_pass, device)) for device in devices]
        sizes = [_choose_sizes(share.ifc3, len(omega), dtype, device, devices.count(device))
                 for share, device in zip(shares, devices)]
        group, n_columns = (min(size) for size in zip(*sizes))
        logging.info(f"Glass projection ({devices[0].type}): {n_central} of {len(omega)} vibrations calculate, "
                     f"{group} at a time, {n_columns} columns")
        groups = _slices(slice(0, n_central), group)
        turns = [_project_groups(share, groups[number::len(shares)], on_host, omega, reach, n_columns)
                 for number, share in enumerate(shares)]
        for _ in zip_longest(*turns):
            pass
        return sum(share.reducer.result() for share in shares)


class _Share(NamedTuple):
    """What one card holds: everything it needs, and its own sums."""
    ifc3: PackedIfc3
    eigenvectors: torch.Tensor
    reducer: "_ProcessSum"


def _project_groups(share, groups, on_host, omega, reach, n_columns):
    """Add the processes of the ``groups`` of vibrations ``a`` to the sums of ``share``.

    This is a generator without values. It stops whenever another card can get work.
    """
    ifc3, eigenvectors, reducer = share
    if not groups:
        return
    largest_group = groups[0].stop - groups[0].start
    scratch = eigenvectors.new_empty(len(eigenvectors) * largest_group * n_columns)
    for central in groups:
        values = _contract_first(ifc3.matrix, _send(on_host[:, central], eigenvectors.device))
        dense_blocks = []
        for blocks in _parts(ifc3.blocks, _BLOCKS_PER_TURN):
            dense_blocks += [_dense_block(block, values, eigenvectors.dtype) for block in blocks]
            yield
        first_column = np.searchsorted(omega, 2 * omega[central.start] - reach)
        for columns in _slices(slice(first_column, len(omega)), n_columns):
            right = eigenvectors[:, columns]
            contracted = scratch[:len(right) * values.shape[1] * right.shape[1]].view(len(right), values.shape[1], -1)
            for blocks in _parts(list(zip(ifc3.blocks, dense_blocks)), _BLOCKS_PER_TURN):
                _contract_blocks(blocks, right, contracted)
                yield
            for a in _slices(central, _BATCH):
                for part in _split_windows(_energy_windows(omega, a, columns, reach), a):
                    local = slice(a.start - central.start, a.stop - central.start)
                    couplings = _no_couplings(eigenvectors, a.stop - a.start, part)
                    for blocks in _parts(range(len(part.b_start)), _WINDOWS_PER_TURN):
                        _write_couplings(couplings, blocks, eigenvectors, contracted[:, local], part, columns.start)
                        yield
                    reducer.add(couplings, a, part)
                    yield


def _send(array, device):
    """Return the tensor ``array`` of the host on ``device``, without waiting for the work given to the card before."""
    if device.type != "cuda":
        return array.to(device)
    pinned = array.contiguous().pin_memory()  # always a new copy, which PyTorch keeps until the card has read it
    return pinned.to(device, non_blocking=True)


def _choose_sizes(ifc3, n_active, dtype, device, n_shares=1):
    """Return how many vibrations ``a`` and ``c`` are held at a time, from the memory left beside the inputs.

    ``n_shares`` parts of the work use the memory of ``device`` at the same time.
    """
    n_pairs, n_modes = ifc3.matrix.shape
    free = (free_memory_bytes(device) if device.type == "cuda" else _CPU_SCRATCH_BYTES) / n_shares
    dense_entries = sum((block.rows.stop - block.rows.start) * len(block.columns) for block in ifc3.blocks)
    for group in (_GROUP, _GROUP // 2, _GROUP // 4, _BATCH):
        for_values = 2 * 8 * n_pairs * group
        for_blocks = dtype.itemsize * dense_entries * group
        for_columns = _USABLE_SHARE * free - for_values - for_blocks
        n_columns = min(n_active, int(for_columns // (dtype.itemsize * n_modes * (group + 1))))
        if n_columns >= min(n_active, _FEWEST_COLUMNS):
            return group, n_columns
    raise MemoryError(f"Projecting {n_active} vibrations does not fit into the {free / 1e9:.1f} GB left on {device}")


def _parts(items, size):
    """Cut a list or range into parts of at most ``size`` items."""
    return [items[start:start + size] for start in range(0, len(items), size)]


def _slices(whole, size):
    """Cut the slice ``whole`` into slices of at most ``size``."""
    return [slice(start, min(start + size, whole.stop)) for start in range(whole.start, whole.stop, size)]


def _contract_first(matrix, left):
    """Return ``values[jk, a] = sum_i Phi[jk, i] left[i, a]``; also without any force constants."""
    if not len(matrix):
        return left.new_zeros((0, left.shape[1]))
    return torch.sparse.mm(matrix, left)


def _dense_block(block, values, dtype):
    """Return ``values[jk, a]`` of the :class:`AtomBlock` ``block`` as an array ``[j, a, k]`` with all its zeros."""
    n_rows = block.rows.stop - block.rows.start
    dense = torch.zeros((n_rows, values.shape[1], len(block.columns)), dtype=dtype, device=values.device)
    dense[block.pair_row, :, block.pair_column] = values[block.pairs].to(dtype)
    return dense


def _contract_blocks(blocks, right, contracted):
    """Write ``contracted[j, a, c] = sum_k values[jk, a] right[k, c]`` for ``blocks``, pairs of block and values."""
    for block, dense in blocks:
        torch.mm(dense.flatten(0, 1), right.index_select(0, block.columns), out=contracted[block.rows].flatten(0, 1))


class Windows(NamedTuple):
    """Blocks of vibrations ``b`` and the range of ``c`` that each can reach; every array has one entry per block."""
    b_start: np.ndarray
    b_stop: np.ndarray
    c_start: np.ndarray
    c_stop: np.ndarray


def _energy_windows(omega, a, columns, reach):
    """Return the :class:`Windows` of the vibrations ``a`` with ``b >= a`` and ``c`` inside ``columns``."""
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
    """Yield parts of ``windows`` with at most ``_MAX_PROCESSES`` processes, or one block if that alone has more."""
    if not len(windows.b_start):
        return
    widest = int((windows.c_stop - windows.c_start).max())
    n_blocks = max(1, _MAX_PROCESSES // ((a.stop - a.start) * _ROWS * widest))
    for start in range(0, len(windows.b_start), n_blocks):
        yield Windows(*(bounds[start:start + n_blocks] for bounds in windows))


def _no_couplings(eigenvectors, n_a, windows):
    """Return zeros for ``V[a, block, b, c]`` of all ``windows``; places outside a window stay zero."""
    widest = int((windows.c_stop - windows.c_start).max())
    return eigenvectors.new_zeros((n_a, len(windows.b_start), _ROWS, widest))


def _write_couplings(couplings, blocks, eigenvectors, contracted, windows, left):
    """Write ``V[a, block, b, c] = sum_j e[j, b] contracted[j, a, c]`` for the ``blocks`` of ``windows``.

    ``left`` is the vibration of the first column of ``contracted``.
    """
    for block in blocks:
        b_start, b_stop, c_start, c_stop = (int(bounds[block]) for bounds in windows)
        rows = eigenvectors[:, b_start:b_stop].T
        of_each_a = contracted[:, :, c_start - left:c_stop - left].unbind(1)
        results = couplings[:, block, :b_stop - b_start, :c_stop - c_start].unbind(0)
        for columns, result in zip(of_each_a, results):
            torch.mm(rows, columns, out=result)


class _ProcessSum:
    """Adds the processes to the phase space and the linewidths of their three members, in FP64."""

    def __init__(self, omega, populations, broadening, this_pass, device):
        self.n_active, n_sets = populations.shape
        self.broadening, self.this_pass = broadening, this_pass
        # Once on the card; the broadening functions would send a number each time.
        self.width = torch.tensor(broadening.width, dtype=torch.float64, device=device)
        # One more place for "no vibration": infinitely fast, so that no process with it conserves energy.
        self.omega = torch.from_numpy(np.append(omega, np.inf)).to(device)
        self.populations = torch.from_numpy(np.vstack([populations, np.zeros(n_sets)])).to(device)
        self.phase_space = torch.zeros_like(self.populations)
        self.gamma = torch.zeros_like(self.populations)

    def add(self, couplings, a, windows):
        """Add the processes with ``couplings[a, block, b, c]``, see :func:`_write_couplings`.

        In the sums below, ``w`` counts the blocks, each with its own energy window, and ``s`` the sets of populations.
        """
        n_a, _, n_b, n_c = couplings.shape
        a = torch.arange(a.start, a.stop, device=couplings.device)
        b_start, b_stop, c_start, c_stop = _send(torch.from_numpy(np.stack(windows)), couplings.device)
        b, c = self._places(b_start, b_stop, n_b), self._places(c_start, c_stop, n_c)
        omega_a = self.omega[a].view(n_a, 1, 1, 1)
        omega_b, omega_c = self.omega[b][None, :, :, None], self.omega[c][None, :, None, :]
        # a < b counts once, a = b half, a > b is the same process again
        once = 0.5 * (1 + torch.sign(b[None, :, :, None] - a.view(n_a, 1, 1, 1)))
        merger = once * self._delta(omega_a + omega_b - omega_c)
        split = once * (self.this_pass.to_c_from_ab * self._delta(omega_c - omega_a - omega_b)
                        + self.this_pass.to_c_from_ba * self._delta(omega_c - omega_b - omega_a))
        prefactor = np.pi * HBAR / 4 * GAMMA_TO_THZ
        strength = couplings.double().square() * (prefactor / (omega_a * omega_b * omega_c))
        for total, factor in ((self.phase_space, 1.0), (self.gamma, strength)):
            self._add_mergers(merger * factor, a, b, c, total)
            self._add_splits(split * factor, a, b, c, total)

    def _delta(self, mismatch):
        """Return the broadening function, zero from its threshold on and for "no vibration"."""
        mismatch = mismatch.abs()
        inside = mismatch < self.broadening.threshold
        return torch.where(inside, self.broadening.function(mismatch, self.width), 0.0)

    def _places(self, start, stop, length):
        """Return the ``(block, length)`` vibrations from ``start`` on, and "no vibration" from ``stop`` on."""
        places = start[:, None] + torch.arange(length, device=start.device)
        return torch.where(places < stop[:, None], places, self.n_active)

    def _add_mergers(self, rate, a, b, c, total):
        """Give ``rate[a, block, b, c]`` to ``a`` with ``n_b - n_c`` and to ``b`` with ``n_a - n_c``."""
        n_a, n_b, n_c = self.populations[a], self.populations[b], self.populations[c]
        ab = rate.sum(3)
        if self.this_pass.to_a:
            of_a = torch.einsum("awb,wbs->as", ab, n_b) - torch.einsum("awc,wcs->as", rate.sum(2), n_c)
            total.index_add_(0, a, of_a, alpha=self.this_pass.to_a)
        if self.this_pass.to_b:
            of_b = torch.einsum("awb,as->wbs", ab, n_a) - torch.einsum("wbc,wcs->wbs", rate.sum(0), n_c)
            total.index_add_(0, b.flatten(), of_b.flatten(0, 1), alpha=self.this_pass.to_b)

    def _add_splits(self, rate, a, b, c, total):
        """Give ``rate[a, block, b, c]``, which holds the shares of ``c`` already, to ``c`` with ``1 + n_a + n_b``."""
        n_a, n_b = self.populations[a], self.populations[b]
        ac, bc = rate.sum(2), rate.sum(0)
        of_c = ac.sum(0)[..., None] + torch.einsum("awc,as->wcs", ac, n_a) + torch.einsum("wbc,wbs->wcs", bc, n_b)
        total.index_add_(0, c.flatten(), of_c.flatten(0, 1))

    def result(self):
        """Return the ``(n_active, n_sets, 2)`` phase space and linewidths as a NumPy array."""
        return torch.stack((self.phase_space, self.gamma), dim=-1)[:self.n_active].cpu().numpy()
