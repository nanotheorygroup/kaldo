r"""Thermal conductivity of a glass in the QHGK method, as a sum over all pairs of vibrations.

Two vibrations ``n`` and ``m`` exchange heat through the flux operator ``S``, broadened by their linewidths:

    D[n, a, b] = sum_m S_a[n, m] S_b[n, m] / (4 omega_n omega_m) * pi * delta(omega_n - omega_m, sigma_nm)

with ``sigma_nm = 2 (bandwidth_n + bandwidth_m)``. The conductivity is the same sum with the heat capacity ``c[n, m]``
of the pair. Every pair counts, however small its share. The terms are those of
:func:`kaldo.conductivity.calculate_diffusivity` and of ``HarmonicWithQTemp.heat_capacity_2d``. Here a few rows ``n``
at a time go through the card, so that no array over all pairs is needed besides the eigenvectors ``e``:

    S_a[n, m] = sum_ij e[i, n] D_a[i, j] e[j, m],

where the derivative ``D_a`` of the dynamical matrix is sparse. With symmetric force constants it changes its sign when
its atoms are exchanged. Then ``S_a[n, m] S_b[n, m]`` is the same for ``(m, n)``, and half of the pairs are enough.
"""

from typing import NamedTuple

import ase.units as units
import numpy as np
import torch

from kaldo.controllers.amorphous_processes import sum_repeated
from kaldo.controllers.anharmonic import csr_tensor, free_host_memory_bytes, free_memory_bytes
from kaldo.observables.harmonic_with_q_temp import EQUAL_FREQUENCY_TOLERANCE

_ARRAYS_PER_ROW = 20  # arrays over the columns that exist at the same time for each row, rounded up
_MOST_ROWS = 1024
_MOST_ROWS_SHARED = 256  # on several cards; later rows have fewer pairs, and small blocks share them evenly
_CPU_ROWS = 64
_USABLE_SHARE = 0.7
_KELVIN_TO_JOULE = units.kB / units.J
_SYMMETRY_TOLERANCE = 1e-13  # relative to the largest entry; summing images leaves some 1e-16


class PairModes(NamedTuple):
    """What the pairs need of each vibration, as arrays of the same length."""
    frequency: np.ndarray  # THz
    bandwidth: np.ndarray  # half linewidth, rad/ps
    population: np.ndarray
    heat_capacity: np.ndarray  # J/K
    is_physical: np.ndarray
    is_thermal: np.ndarray  # physical and inside the frequency limits of the calculation

    @property
    def omega(self):
        return 2 * np.pi * self.frequency


class FluxOperators(NamedTuple):
    """The flux operators along x, y and z, of which a few rows are calculated when they are needed."""
    transposed_derivatives: list  # three sparse matrices (n_modes, n_modes)
    eigenvectors: torch.Tensor
    is_antisymmetric: bool

    @classmethod
    def build(cls, rows, columns, values, eigenvectors, device):
        """Take the entries ``D_a[rows, columns] = values[:, a]`` and real ``eigenvectors``, one column per mode."""
        n_modes = len(eigenvectors)
        rows, columns, values, eigenvectors = (
            torch.as_tensor(np.asarray(array), device=device) for array in (rows, columns, values, eigenvectors))
        keys, values = sum_repeated(columns * n_modes + rows, values)
        columns, rows = keys // n_modes, keys % n_modes
        first_entry = torch.searchsorted(columns, torch.arange(n_modes + 1, device=device))
        transposed = [csr_tensor(first_entry, rows, along.contiguous(), (n_modes, n_modes)) for along in values.T]
        if not len(keys):  # no force constants, for example with a distance_threshold of zero
            return cls(transposed, eigenvectors, True)
        exchanged = rows * n_modes + columns
        found = torch.searchsorted(keys, exchanged).clamp_(max=len(keys) - 1)
        sums = values + torch.where((keys[found] == exchanged)[:, None], values[found], 0.0)
        return cls(transposed, eigenvectors, bool(sums.abs().max() <= _SYMMETRY_TOLERANCE * values.abs().max()))

    def to(self, device):
        """Return the same on ``device``; what is there already is not copied."""
        derivatives = [
            csr_tensor(x.crow_indices().to(device), x.col_indices().to(device), x.values().to(device), x.shape)
            for x in self.transposed_derivatives]
        return FluxOperators(derivatives, self.eigenvectors.to(device), self.is_antisymmetric)

    def rows(self, part, first_column):
        """Return ``S[n, m]`` along x, y and z for ``n`` in the slice ``part`` and ``m >= first_column``."""
        left, right = self.eigenvectors[:, part], self.eigenvectors[:, first_column:]
        return [torch.sparse.mm(derivative, left).T @ right for derivative in self.transposed_derivatives]


class FluxStore:
    """The rows of the flux operators of one glass in host memory, for sums at further temperatures and statistics.

    The matrix products of :meth:`FluxOperators.rows` are nearly all of the work of a sum, and they depend on the
    vibrations only. The first sum that finds room for all of its rows fills the store. Later ones read it if they need
    the same pairs and have memory for as many rows at a time. Any other sum calculates its rows and stores nothing.
    """

    def __init__(self):
        self.rows_per_block, self.is_half = None, None
        self.blocks = {}  # first row: the three operators

    def suits(self, n_modes, rows_per_block, is_half):
        """Return whether a sum with these blocks can use the store, which it reserves if it is empty."""
        if self.rows_per_block is None:
            starts = np.arange(0, n_modes, rows_per_block)
            lengths = np.minimum(rows_per_block, n_modes - starts)
            n_bytes = 3 * 8 * int((lengths * (n_modes - starts if is_half else n_modes)).sum())
            if n_bytes > free_host_memory_bytes() / 2:
                return False
            self.rows_per_block, self.is_half = rows_per_block, is_half
        return self.is_half == is_half and self.rows_per_block <= rows_per_block


def sum_over_pairs(flux, modes, temperature, curve, threshold=None, with_antiresonant=False, devices=None,
                   store=None):
    """Return the conductivity times the volume, and the diffusivity, of each vibration.

    Parameters
    ----------
    flux : FluxOperators
    modes : PairModes
    temperature : float
        ``k_B T / h`` in THz.
    curve : callable
        Broadening function ``curve(difference, width)`` in rad/ps.
    threshold : float, optional
        Leave out pairs whose frequencies differ by more than ``threshold`` bandwidths of ``m``.
    with_antiresonant : bool
        Add the terms with ``omega_n + omega_m``.
    devices : list of torch.device, optional
        They share the blocks of rows. The default is the device of ``flux``.
    store : FluxStore, optional
        Keeps the rows of ``flux`` for the next sum, see there.

    Returns
    -------
    conductivity, diffusivity : two (n_modes, 3, 3) float64 arrays
    """
    n_modes = len(modes.frequency)
    devices = devices or [flux.eigenvectors.device]
    is_half_enough = flux.is_antisymmetric and threshold is None  # the threshold is not the same for (m, n)
    shares = []
    for device in devices:
        columns = PairModes(*(torch.as_tensor(np.asarray(values), device=device) for values in modes))
        sums = torch.zeros((2, n_modes, 3, 3), dtype=torch.float64, device=device)
        shares.append((flux.to(device), columns, sums))
    step = min(_rows_at_a_time(n_modes, device, devices.count(device)) for device in devices)
    if len(devices) > 1:
        step = min(step, _MOST_ROWS_SHARED)
    if store and not store.suits(n_modes, step, is_half_enough):
        store = None
    if store:
        step = store.rows_per_block
    calculated = {}
    for number, start in enumerate(range(0, n_modes, step)):
        flux, columns, sums = shares[number % len(shares)]
        part = slice(start, min(start + step, n_modes))
        first_column = start if is_half_enough else 0
        rows, others = PairModes(*(x[part, None] for x in columns)), PairModes(*(x[first_column:] for x in columns))
        weights = _resonant_weights(rows, others, temperature, curve, threshold)
        if with_antiresonant:
            weights += _antiresonant_weights(rows, others, temperature, curve)
        if store and start in store.blocks:
            operators = [rows_along.to(sums.device) for rows_along in store.blocks[start]]
        else:
            operators = calculated[start] = flux.rows(part, first_column)
        for a in range(3):
            for b in range(a, 3):
                terms = weights * (operators[a] * operators[b])
                sums[:, part, a, b] += terms.sum(dim=2)
                if is_half_enough:  # the same terms for the later rows
                    sums[:, part.stop:, a, b] += terms[:, :, part.stop - start:].sum(dim=1)
                sums[:, :, b, a] = sums[:, :, a, b]
        if number % len(shares) == len(shares) - 1 or part.stop == n_modes:  # every card has work; now wait for them
            if store:
                store.blocks.update({first: [x.cpu() for x in block] for first, block in calculated.items()})
            calculated = {}
    conductivity, diffusivity = sum(sums.cpu().numpy() for _, _, sums in shares)
    return conductivity, diffusivity


def _rows_at_a_time(n_modes, device, n_shares=1):
    if device.type != "cuda":
        return _CPU_ROWS
    row_bytes = _ARRAYS_PER_ROW * 8 * n_modes
    return int(np.clip(_USABLE_SHARE * free_memory_bytes(device) / n_shares // row_bytes, 1, _MOST_ROWS))


def _resonant_weights(n, m, temperature, curve, threshold):
    """Return the factors of ``S_a S_b`` in the conductivity and in the diffusivity, stacked."""
    difference = n.omega - m.omega
    kernel, omega_product = _broadened(n, m, difference, curve)
    if threshold is not None:
        kernel = torch.where(difference.abs() < threshold * 2 * np.pi * m.bandwidth, kernel, 0.0)
    kernel = kernel / (4 * omega_product)

    # hbar omega_n omega_m / T * (n_n - n_m) / (omega_m - omega_n), and its limit for equal frequencies
    difference = n.frequency - m.frequency
    scale = torch.maximum(n.frequency.abs(), m.frequency.abs()).clamp(min=1.0)
    is_degenerate = difference.abs() <= EQUAL_FREQUENCY_TOLERANCE * scale
    slope = (n.population - m.population) / torch.where(is_degenerate, 1.0, -difference)
    heat_capacity = torch.where(
        is_degenerate, (n.heat_capacity + m.heat_capacity) / 2,
        _KELVIN_TO_JOULE / temperature * n.frequency * m.frequency * slope)
    return _stacked(n, m, kernel, heat_capacity)


def _antiresonant_weights(n, m, temperature, curve):
    """Return the same factors for the terms with the sum of the two frequencies."""
    kernel, omega_product = _broadened(n, m, n.omega + m.omega, curve)
    kernel = kernel * (n.omega - m.omega)**2 / (16 * omega_product**2)
    total = n.frequency + m.frequency
    heat_capacity = (_KELVIN_TO_JOULE / temperature * n.frequency * m.frequency * (1 + n.population + m.population)
                     / torch.where(total > 0, total, 1.0))
    return _stacked(n, m, kernel, heat_capacity)


def _broadened(n, m, argument, curve):
    """Return ``pi * curve`` and ``omega_n omega_m``; pairs that do not count have 0 and 1."""
    width = 2 * (n.bandwidth + m.bandwidth)
    counts = n.is_physical & m.is_physical & (n.frequency > 0) & (m.frequency > 0) & (width > 0)
    kernel = np.pi * curve(argument, torch.where(counts, width, 1.0))
    kernel = torch.where(counts & torch.isfinite(kernel), kernel, 0.0)
    return kernel, torch.where(counts, n.omega * m.omega, 1.0)


def _stacked(n, m, kernel, heat_capacity):
    return torch.stack([torch.where(n.is_thermal & m.is_thermal, kernel * heat_capacity, 0.0), kernel])
