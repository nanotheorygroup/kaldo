"""The sum over pairs of a glass against the arrays over all pairs that it replaces."""

import numpy as np
import pytest
import torch

import kaldo.controllers.amorphous_qhgk as amorphous_qhgk
import kaldo.observables.harmonic_with_q_temp as hwqwt
from kaldo.conductivity import _calculate_antiresonant_diffusivity, calculate_diffusivity
from kaldo.controllers.anharmonic import free_host_memory_bytes
from kaldo.controllers.dirac_kernel import gaussian_delta, lorentz_delta, triangular_delta
from kaldo.tests.test_amorphous_processes import SHARED

N_MODES = 40
TEMPERATURE = 300.0
SHAPES = {"lorentz": lorentz_delta, "gauss": gaussian_delta, "triangle": triangular_delta}


class _Glass(hwqwt.HarmonicWithQTemp):
    """Vibrations with given frequencies: two exactly equal, two nearly equal, one zero and one imaginary."""

    def __init__(self, is_classic, asymmetry=0.0, **limits):
        rng = np.random.default_rng(5)
        frequency = np.sort(rng.uniform(1, 15, N_MODES))
        frequency[:2] = -0.5, 0.0
        frequency[11], frequency[21] = frequency[10], frequency[20] * (1 + 1e-7)
        derivatives = rng.normal(size=(3, N_MODES, N_MODES)) * (rng.uniform(size=(N_MODES, N_MODES)) < 0.3)
        self.derivatives = derivatives - (1 - asymmetry) * derivatives.transpose(0, 2, 1)
        self.eigenvectors = np.linalg.qr(rng.normal(size=(N_MODES, N_MODES)))[0]
        self.flux = self.eigenvectors.T @ self.derivatives @ self.eigenvectors
        self.bandwidth = rng.uniform(0.05, 1.0, N_MODES)
        self.bandwidth[[1, 5, 6]] = 0.0
        self.temperature, self.is_classic = TEMPERATURE, is_classic
        self.hbar = hwqwt.units._hbar * (hwqwt.CLASSICAL_HBAR_SCALE if is_classic else 1)
        self.min_frequency, self.max_frequency = limits.get("min_frequency", 0.0), limits.get("max_frequency")
        self.storage = "memory"
        self._lazy__frequency = frequency[np.newaxis]
        self._physical = np.arange(N_MODES) >= 3

    frequency = property(lambda self: self._lazy__frequency)
    physical_mode = property(lambda self: self._physical[np.newaxis])
    population = property(lambda self: self._calculate_population())
    heat_capacity = property(lambda self: self._calculate_heat_capacity())


def _sum_over_pairs(glass, shape, device="cpu", **options):
    kelvin_to_thz = hwqwt.units.kB / hwqwt.units.J / (2 * np.pi * glass.hbar) * 1e-12
    modes = amorphous_qhgk.PairModes(
        glass.frequency[0], glass.bandwidth, glass.population[0], glass.heat_capacity[0], glass._physical,
        hwqwt._active_thermal_modes(glass)[0])
    rows, columns = np.nonzero(glass.derivatives.any(axis=0))
    halves = glass.derivatives[:, rows, columns].T / 2  # every entry comes twice, as from two images of an atom
    flux = amorphous_qhgk.FluxOperators.build(
        np.tile(rows, 2), np.tile(columns, 2), np.vstack([halves, halves]), glass.eigenvectors, device)
    return amorphous_qhgk.sum_over_pairs(flux, modes, TEMPERATURE * kelvin_to_thz, SHAPES[shape], **options)


def _from_full_arrays(glass, shape, threshold, with_antiresonant):
    omega = 2 * np.pi * glass.frequency[0]
    conductivity, diffusivity = np.zeros((2, N_MODES, 3, 3))
    for a in range(3):
        for b in range(3):
            pair = (omega, glass.flux[a], glass.flux[b], glass.bandwidth, glass._physical, SHAPES[shape])
            resonant = calculate_diffusivity(*pair, False, threshold)
            conductivity[:, a, b] = (glass._calculate_2d_heat_capacity() * resonant).sum(axis=1)
            diffusivity[:, a, b] = resonant.sum(axis=1)
            if with_antiresonant:
                other = _calculate_antiresonant_diffusivity(*pair)
                conductivity[:, a, b] += (glass._calculate_2d_heat_capacity_antiresonant() * other).sum(axis=1)
                diffusivity[:, a, b] += other.sum(axis=1)
    return conductivity, diffusivity


@pytest.mark.parametrize("limits", [{}, dict(min_frequency=3.0, max_frequency=12.0)])
@pytest.mark.parametrize("threshold, with_antiresonant", [(None, False), (2.0, False), (None, True)])
@pytest.mark.parametrize("is_classic", [False, True])
@pytest.mark.parametrize("shape", SHAPES)
def test_sum_equals_the_full_arrays(shape, is_classic, threshold, with_antiresonant, limits, monkeypatch):
    monkeypatch.setattr(amorphous_qhgk, "_CPU_ROWS", 7)
    glass = _Glass(is_classic, **limits)
    results = _sum_over_pairs(glass, shape, threshold=threshold, with_antiresonant=with_antiresonant)
    expected = _from_full_arrays(glass, shape, threshold, with_antiresonant)
    for result, reference in zip(results, expected):
        assert np.abs(reference).max() > 0
        np.testing.assert_allclose(result, reference, rtol=1e-12, atol=1e-13 * np.abs(reference).max())


def test_asymmetric_force_constants_use_all_pairs():
    glass = _Glass(is_classic=False, asymmetry=1e-9)
    for result, reference in zip(_sum_over_pairs(glass, "lorentz"), _from_full_arrays(glass, "lorentz", None, False)):
        np.testing.assert_allclose(result, reference, rtol=1e-12, atol=1e-13 * np.abs(reference).max())


def test_without_force_constants_nothing_conducts():
    glass = _Glass(is_classic=False)
    glass.derivatives = np.zeros_like(glass.derivatives)
    for result in _sum_over_pairs(glass, "lorentz"):
        np.testing.assert_array_equal(result, 0)


@SHARED
@pytest.mark.parametrize("asymmetry", [0, 1e-9])
def test_several_devices_give_the_result_of_one(names, asymmetry, monkeypatch):
    monkeypatch.setattr(amorphous_qhgk, "_MOST_ROWS_SHARED", 5)
    glass, devices = _Glass(is_classic=False, asymmetry=asymmetry), [torch.device(name) for name in names]
    alone = _sum_over_pairs(glass, "lorentz", devices[0])
    for result, reference in zip(_sum_over_pairs(glass, "lorentz", devices[0], devices=devices), alone):
        np.testing.assert_allclose(result, reference, rtol=1e-12, atol=1e-13 * np.abs(reference).max())


@SHARED
@pytest.mark.parametrize("asymmetry", [0, 1e-9])
def test_stored_flux_gives_the_same_sums(names, asymmetry, monkeypatch):
    calls, rows = [], amorphous_qhgk.FluxOperators.rows
    monkeypatch.setattr(amorphous_qhgk.FluxOperators, "rows", lambda *args: calls.append(args[1:]) or rows(*args))
    monkeypatch.setattr(amorphous_qhgk, "_MOST_ROWS_SHARED", 7)
    devices, store = [torch.device(name) for name in names], amorphous_qhgk.FluxStore()
    options = dict(device=devices[0], devices=devices)
    first, second = _Glass(is_classic=False, asymmetry=asymmetry), _Glass(is_classic=True, asymmetry=asymmetry)
    expected = [_sum_over_pairs(glass, "lorentz", **options) for glass in (first, second)]
    calls.clear()
    np.testing.assert_array_equal(_sum_over_pairs(first, "lorentz", store=store, **options), expected[0])
    assert len(calls) == len(store.blocks) == -(-N_MODES // 7)
    monkeypatch.setattr(amorphous_qhgk, "_MOST_ROWS_SHARED", 9)  # as if more memory were free now
    np.testing.assert_allclose(_sum_over_pairs(second, "lorentz", store=store, **options), expected[1], rtol=1e-12,
                               atol=1e-13 * np.abs(expected[1]).max())
    assert len(calls) == len(store.blocks)


def test_flux_is_stored_only_with_room_for_all_of_it(monkeypatch):
    monkeypatch.setattr(amorphous_qhgk, "_CPU_ROWS", 7)
    glass, store = _Glass(is_classic=False), amorphous_qhgk.FluxStore()
    expected = _sum_over_pairs(glass, "lorentz", store=store)
    n_bytes = sum(x.numel() * 8 for block in store.blocks.values() for x in block)
    for free, is_stored in ((2 * n_bytes - 1, False), (2 * n_bytes, True)):
        monkeypatch.setattr(amorphous_qhgk, "free_host_memory_bytes", lambda: free)
        store = amorphous_qhgk.FluxStore()
        np.testing.assert_array_equal(_sum_over_pairs(glass, "lorentz", store=store), expected)
        assert bool(store.blocks) == is_stored


@pytest.mark.parametrize("n_rows, threshold", [(7, 2.0), (5, None)])
def test_a_sum_with_other_blocks_leaves_the_store_alone(n_rows, threshold, monkeypatch):
    monkeypatch.setattr(amorphous_qhgk, "_CPU_ROWS", 7)
    glass, store = _Glass(is_classic=False), amorphous_qhgk.FluxStore()
    _sum_over_pairs(glass, "lorentz", store=store)
    blocks = dict(store.blocks)
    monkeypatch.setattr(amorphous_qhgk, "_CPU_ROWS", n_rows)  # fewer: as if less memory were free now
    np.testing.assert_array_equal(_sum_over_pairs(glass, "lorentz", threshold=threshold, store=store),
                                  _sum_over_pairs(glass, "lorentz", threshold=threshold))
    assert store.blocks == blocks


V1 = {"memory/job/memory.limit_in_bytes": 5000, "memory/job/memory.usage_in_bytes": 3000,
      "memory/job/memory.stat": "inactive_file 1 total_inactive_file 400", "memory/job/a step/tasks": ""}
V2 = {"job/memory.max": 5000, "job/memory.current": 3000, "job/memory.stat": "inactive_file 400",
      "job/a step/memory.max": "max"}


@pytest.mark.parametrize("groups, files, expected", [
    ("0::/job/a step", V2, 2400),
    ("4:cpu,memory:/job/a step\n0::/elsewhere", V1, 2400),
    ("0::/", {"cgroup.procs": ""}, 8192),  # no limit
    ("0::/job/a step", {"cgroup.procs": ""}, 0),  # the group cannot be seen, for example from inside a container
    ("0::/job/a step", {**V2, "job/memory.stat": "anon 5"}, 0),
    ("0::/job/a step", {**V2, "job/memory.max": "many"}, 0),
    ("4:cpu:/", {"cgroup.procs": ""}, 0),
])
def test_free_host_memory_respects_the_limit_of_a_job(groups, files, expected, tmp_path):
    files = {f"sys/fs/cgroup/{name}": text for name, text in files.items()}
    files |= {"proc/meminfo": "MemFree: 1 kB MemAvailable: 8 kB", "proc/self/cgroup": groups}
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(str(text))
    assert free_host_memory_bytes(tmp_path) == expected
    assert free_host_memory_bytes(tmp_path / "elsewhere") == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA card")
def test_card_and_processor_agree():
    glass = _Glass(is_classic=False)
    for card, processor in zip(_sum_over_pairs(glass, "lorentz", device="cuda"), _sum_over_pairs(glass, "lorentz")):
        np.testing.assert_allclose(card, processor, rtol=1e-12, atol=1e-13 * np.abs(processor).max())
