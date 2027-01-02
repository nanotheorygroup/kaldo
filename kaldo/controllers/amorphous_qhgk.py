r"""Row-tiled single-device QHGK conductivity and diffusivity for glasses."""

from typing import NamedTuple

import ase.units as units
import numpy as np
import torch

from kaldo.controllers.amorphous_processes import sum_repeated
from kaldo.controllers.anharmonic import csr_tensor, free_memory_bytes
from kaldo.observables.harmonic_with_q_temp import EQUAL_FREQUENCY_TOLERANCE

_ARRAYS_PER_ROW = 20
_MOST_ROWS = 1024
_CPU_ROWS = 64
_USABLE_SHARE = 0.7
_KELVIN_TO_JOULE = units.kB / units.J
_SYMMETRY_TOLERANCE = 1e-13


class PairModes(NamedTuple):
    frequency: np.ndarray
    bandwidth: np.ndarray
    population: np.ndarray
    heat_capacity: np.ndarray
    is_physical: np.ndarray
    is_thermal: np.ndarray

    @property
    def omega(self):
        return 2 * np.pi * self.frequency


class FluxOperators(NamedTuple):
    transposed_derivatives: list
    eigenvectors: torch.Tensor
    is_antisymmetric: bool

    @classmethod
    def build(cls, rows, columns, values, eigenvectors, device):
        """Build sparse transposed derivatives and real float64 eigenvectors on ``device``."""
        ev_np = np.asarray(eigenvectors)
        if np.iscomplexobj(ev_np):
            ev_np = ev_np.real
        ev_t = torch.as_tensor(np.ascontiguousarray(ev_np, dtype=np.float64), device=device)
        n_modes = len(ev_t)
        rows_t = torch.as_tensor(np.asarray(rows, dtype=np.int64), device=device)
        cols_t = torch.as_tensor(np.asarray(columns, dtype=np.int64), device=device)
        vals_t = torch.as_tensor(np.asarray(values, dtype=np.float64), device=device)
        keys, vals_t = sum_repeated(cols_t * n_modes + rows_t, vals_t)
        cols_t, rows_t = keys // n_modes, keys % n_modes
        first_entry = torch.searchsorted(cols_t, torch.arange(n_modes + 1, device=device))
        transposed = [csr_tensor(first_entry, rows_t, along.contiguous(), (n_modes, n_modes)) for along in vals_t.T]
        if not len(keys):
            return cls(transposed, ev_t, True)
        exchanged = rows_t * n_modes + cols_t
        found = torch.searchsorted(keys, exchanged).clamp_(max=len(keys) - 1)
        sums = vals_t + torch.where((keys[found] == exchanged)[:, None], vals_t[found], 0.0)
        return cls(transposed, ev_t, bool(sums.abs().max() <= _SYMMETRY_TOLERANCE * vals_t.abs().max()))

    def rows(self, part, first_column):
        left, right = self.eigenvectors[:, part], self.eigenvectors[:, first_column:]
        return [torch.sparse.mm(derivative, left).T @ right for derivative in self.transposed_derivatives]


def sum_over_pairs(flux, modes, temperature, curve, threshold=None, with_antiresonant=False):
    """Return ``(conductivity * volume, diffusivity)`` as two ``(n_modes, 3, 3)`` float64 arrays."""
    device = flux.eigenvectors.device
    n_modes = len(modes.frequency)
    is_half_enough = flux.is_antisymmetric and threshold is None
    with torch.inference_mode():
        columns = PairModes(*(torch.as_tensor(np.asarray(values), device=device) for values in modes))
        sums = torch.zeros((2, n_modes, 3, 3), dtype=torch.float64, device=device)
        step = _rows_at_a_time(n_modes, device)
        for start in range(0, n_modes, step):
            part = slice(start, min(start + step, n_modes))
            first_column = start if is_half_enough else 0
            rows = PairModes(*(x[part, None] for x in columns))
            others = PairModes(*(x[first_column:] for x in columns))
            weights = _resonant_weights(rows, others, temperature, curve, threshold)
            if with_antiresonant:
                weights += _antiresonant_weights(rows, others, temperature, curve)
            operators = flux.rows(part, first_column)
            for a in range(3):
                for b in range(a, 3):
                    terms = weights * (operators[a] * operators[b])
                    sums[:, part, a, b] += terms.sum(dim=2)
                    if is_half_enough:
                        sums[:, part.stop:, a, b] += terms[:, :, part.stop - start:].sum(dim=1)
        for a in range(3):
            for b in range(a + 1, 3):
                sums[:, :, b, a] = sums[:, :, a, b]
        conductivity, diffusivity = sums.cpu().numpy()
    return conductivity, diffusivity


def _rows_at_a_time(n_modes, device):
    if device.type != "cuda":
        return _CPU_ROWS
    row_bytes = _ARRAYS_PER_ROW * 8 * n_modes
    return int(np.clip(_USABLE_SHARE * free_memory_bytes(device) // row_bytes, 1, _MOST_ROWS))


def _resonant_weights(n, m, temperature, curve, threshold):
    difference = n.omega - m.omega
    kernel, omega_product = _broadened(n, m, difference, curve)
    if threshold is not None:
        kernel = torch.where(difference.abs() < threshold * 2 * np.pi * m.bandwidth, kernel, 0.0)
    kernel = kernel / (4 * omega_product)

    difference = n.frequency - m.frequency
    scale = torch.maximum(n.frequency.abs(), m.frequency.abs()).clamp(min=1.0)
    is_degenerate = difference.abs() <= EQUAL_FREQUENCY_TOLERANCE * scale
    slope = (n.population - m.population) / torch.where(is_degenerate, 1.0, -difference)
    heat_capacity = torch.where(
        is_degenerate,
        (n.heat_capacity + m.heat_capacity) / 2,
        _KELVIN_TO_JOULE / temperature * n.frequency * m.frequency * slope,
    )
    return _stacked(n, m, kernel, heat_capacity)


def _antiresonant_weights(n, m, temperature, curve):
    kernel, omega_product = _broadened(n, m, n.omega + m.omega, curve)
    kernel = kernel * (n.omega - m.omega)**2 / (16 * omega_product**2)
    total = n.frequency + m.frequency
    heat_capacity = (
        _KELVIN_TO_JOULE / temperature * n.frequency * m.frequency * (1 + n.population + m.population)
        / torch.where(total > 0, total, 1.0)
    )
    return _stacked(n, m, kernel, heat_capacity)


def _broadened(n, m, argument, curve):
    width = 2 * (n.bandwidth + m.bandwidth)
    counts = n.is_physical & m.is_physical & (n.frequency > 0) & (m.frequency > 0) & (width > 0)
    kernel = np.pi * curve(argument, torch.where(counts, width, 1.0))
    kernel = torch.where(counts & torch.isfinite(kernel), kernel, 0.0)
    return kernel, torch.where(counts, n.omega * m.omega, 1.0)


def _stacked(n, m, kernel, heat_capacity):
    return torch.stack([torch.where(n.is_thermal & m.is_thermal, kernel * heat_capacity, 0.0), kernel])
