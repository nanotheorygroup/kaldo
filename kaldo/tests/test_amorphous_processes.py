"""The glass projection by processes, against a plain sum over all of them."""

from types import SimpleNamespace

import numpy as np
import pytest
import sparse
import torch

import kaldo.controllers.amorphous_processes as processes
import kaldo.controllers.amorphous_projection as projection
import kaldo.controllers.anharmonic as anharmonic
from kaldo.controllers.amorphous_projection import stream_amorphous_ps_and_gamma
from kaldo.controllers.anharmonic import GAMMA_TO_THZ, HBAR
from kaldo.controllers.dirac_kernel import gaussian_delta, lorentz_delta, triangular_delta
from kaldo.phonons import Phonons
from kaldo.tests.test_amorphous_streaming_projection import _make_synthetic_amorphous_fc

SIGMA = 0.2  # THz
N_MODES = 36
DELTA = {"gauss": (gaussian_delta, 2), "lorentz": (lorentz_delta, 2), "triangle": (triangular_delta, 1)}


@pytest.fixture
def glass():
    """A random glass: symmetric IFC3 with many zeros, three equal frequencies and two inactive modes."""
    rng = np.random.default_rng(5)
    ifc3 = rng.normal(size=(N_MODES, ) * 3) * (rng.uniform(size=(N_MODES, ) * 3) < 0.1)
    ifc3 = sum(ifc3.transpose(order) for order in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)))
    omega = rng.uniform(1.0, 25.0, size=N_MODES)
    omega[[3, 7, 11]] = 4.0
    omega[5] = 8.0
    omega[[0, 20]] = 0.0, -2.0
    return SimpleNamespace(ifc3=ifc3, eigenvectors=rng.normal(scale=0.3, size=(N_MODES, N_MODES)), omega=omega,
                           sigma=SIGMA)


def _project(glass, population, shape="gauss", precision="fp64", third=None):
    ifc3 = sparse.COO.from_numpy(glass.ifc3)
    return stream_amorphous_ps_and_gamma(
        third=third or SimpleNamespace(gamma_contracted_value=lambda: ifc3),
        eigenvectors=glass.eigenvectors,
        omega=glass.omega,
        physical_mode=np.ones(N_MODES, dtype=bool),
        population=population,
        sigma=glass.sigma,
        broadening_shape=shape,
        is_balanced=False,
        precision=precision,
    )


def _project_two_sets(glass, population, shape="gauss"):
    """The first of two sets of populations, which always come from the processes, never from the loop."""
    first, second = projection.glass_ps_and_gamma(
        SimpleNamespace(gamma_contracted_value=lambda: sparse.COO.from_numpy(glass.ifc3)), glass.eigenvectors,
        glass.omega, np.ones(N_MODES, dtype=bool), [population, 2 * population], [1, 1], glass.sigma, shape)
    assert not np.array_equal(first, second)
    return first


def _populations(omega, statistics):
    active = np.where(omega > 0, omega, 1.0)
    return np.where(omega > 0, 1 / np.expm1(active / 15.0) if statistics == "quantum" else 15.0 / active, 0.0)


def _sum_over_all_processes(glass, population, shape):
    """Phase space and linewidths straight from their definition, without any window or symmetry."""
    function, cut = DELTA[shape]
    width = 2 * np.pi * glass.sigma
    e, w, n = glass.eigenvectors, glass.omega, population
    couplings = np.einsum("ijk,ia,jb,kc->abc", glass.ifc3, e, e, e, optimize=True)
    active = (w[:, None, None] > 0) & (w[None, :, None] > 0) & (w[None, None, :] > 0)
    product = np.where(active, w[:, None, None] * w[None, :, None] * w[None, None, :], 1.0)
    rates = np.pi * HBAR / 4 * GAMMA_TO_THZ * couplings**2 / product
    expected = np.zeros((N_MODES, 2))
    for sign, weight in ((1, n[:, None] - n[None, :]), (-1, 0.5 * (1 + n[:, None] + n[None, :]))):
        mismatch = np.abs(w[:, None, None] + sign * w[None, :, None] - w[None, None, :])
        delta = np.where(active & (mismatch < cut * width), function(mismatch, width), 0.0) * weight
        expected += np.stack([delta.sum(axis=(1, 2)), (delta * rates).sum(axis=(1, 2))], axis=1)
    return expected


@pytest.mark.parametrize("statistics", ["quantum", "classical"])
@pytest.mark.parametrize("shape", list(DELTA))
def test_one_pass_equals_the_sum_over_all_processes(glass, shape, statistics):
    population = _populations(glass.omega, statistics)
    expected = _sum_over_all_processes(glass, population, shape)
    np.testing.assert_allclose(_project(glass, population, shape), expected, rtol=1e-12)


def test_block_sizes_do_not_change_the_result(glass, monkeypatch):
    population = _populations(glass.omega, "quantum")
    expected = _project(glass, population)
    for name, size in dict(_ATOMS_PER_BLOCK=2, _GROUP=5, _BATCH=2, _ROWS=3, _MAX_PROCESSES=50).items():
        monkeypatch.setattr(processes, name, size)
    monkeypatch.setattr(processes, "_choose_sizes", lambda *_: (5, 7))
    np.testing.assert_allclose(_project(glass, population), expected, rtol=1e-12)


def test_single_precision_changes_the_linewidths_by_rounding_only(glass):
    population = _populations(glass.omega, "quantum")
    expected = _project(glass, population)
    single = _project(glass, population, precision="fp32")
    np.testing.assert_allclose(single[:, 0], expected[:, 0], rtol=1e-12)
    np.testing.assert_allclose(single[:, 1], expected[:, 1], rtol=1e-5)
    assert np.linalg.norm(single[:, 1] - expected[:, 1]) > 1e-12 * np.linalg.norm(expected[:, 1])


def test_small_force_constants_still_add_up_in_single_precision(glass):
    population = _populations(glass.omega, "quantum")
    expected = _project(glass, population, precision="fp32")
    glass.ifc3 = glass.ifc3 * 2.0**-40
    small = _project(glass, population, precision="fp32")
    np.testing.assert_allclose(small[:, 1] * 2.0**80, expected[:, 1], rtol=1e-12)


@pytest.mark.parametrize("asymmetry", [0.0, 0.3])
@pytest.mark.parametrize("shape", ["gauss", "lorentz"])
def test_processes_on_the_edge_of_the_broadening_count_as_in_the_loop_over_pairs(glass, shape, asymmetry):
    """Mismatches of exactly the threshold, where the order of the frequency sum decides."""
    rng = np.random.default_rng(4)
    glass.ifc3 *= 1 + rng.normal(scale=asymmetry, size=glass.ifc3.shape)
    glass.omega, glass.sigma = 0.1 * np.sort(rng.integers(1, 12, size=N_MODES)), 0.1 / (4 * np.pi)
    a, b, c = glass.omega[:, None, None], glass.omega[None, :, None], glass.omega[None, None, :]
    assert np.any((np.abs(a + b - c) < 0.1) != (np.abs(c - a - b) < 0.1))
    population = _populations(glass.omega, "quantum")
    expected = _sum_over_all_processes(glass, population, shape)
    for project in (_project, _project_two_sets):
        np.testing.assert_allclose(project(glass, population, shape), expected, rtol=1e-12)


@pytest.mark.parametrize("second_share", [0.3, -1.0])
def test_translations_are_summed_before_the_coupling_is_squared(glass, second_share):
    """Two translations add up; when they cancel, the phase space stays."""
    population = _populations(glass.omega, "quantum")
    expected = _project(glass, population)
    expected[:, 1] *= (1 + second_share)**2
    two = np.zeros((N_MODES, 2 * N_MODES, 2 * N_MODES))
    two[:, :N_MODES, :N_MODES], two[:, N_MODES:, :N_MODES] = glass.ifc3, second_share * glass.ifc3
    third = SimpleNamespace(value=sparse.COO.from_numpy(two), atoms=range(N_MODES // 3), n_translations=2)
    np.testing.assert_allclose(_project(glass, population, third=third), expected, rtol=1e-12)


@pytest.mark.parametrize("shape", list(DELTA))
def test_an_asymmetric_ifc3_equals_the_sum_over_all_processes(glass, shape):
    glass.ifc3 *= 1 + np.random.default_rng(3).normal(scale=0.3, size=glass.ifc3.shape)
    population = _populations(glass.omega, "quantum")
    expected = _sum_over_all_processes(glass, population, shape)
    np.testing.assert_allclose(_project_two_sets(glass, population, shape), expected, rtol=1e-12)
    np.testing.assert_allclose(_project(glass, population, shape), expected, rtol=1e-12)


@pytest.mark.parametrize("asymmetry, precision, n_sets, takes_loop", [
    (0.3, "fp64", 1, True), (0.0, "fp64", 1, False), (0.3, "fp32", 1, False), (0.3, "fp64", 2, False)])
def test_one_asymmetric_condition_in_double_precision_takes_the_loop(
        glass, asymmetry, precision, n_sets, takes_loop, monkeypatch):
    glass.ifc3 *= 1 + np.random.default_rng(3).normal(scale=asymmetry, size=glass.ifc3.shape)
    loops, loop = [], projection._streaming_loop
    monkeypatch.setattr(projection, "_streaming_loop", lambda *a, **options: loops.append(1) or loop(*a, **options))
    population = _populations(glass.omega, "quantum")
    _project_two_sets(glass, population) if n_sets == 2 else _project(glass, population, precision=precision)
    assert len(loops) == takes_loop


def test_a_small_asymmetry_is_noticed(glass):
    glass.ifc3[1, 2, 3] += 1e-12 * np.abs(glass.ifc3).max()
    i, j, k = np.nonzero(glass.ifc3)
    packed = processes.pack_ifc3(i, j, k, glass.ifc3[i, j, k], N_MODES, torch.device("cpu"))
    assert packed.asymmetry > processes.SYMMETRY_TOLERANCES[torch.float64]


def test_small_differences_in_very_many_small_entries_are_noticed(glass):
    noise = np.random.default_rng(3).uniform(-0.5e-7, 0.5e-7, size=glass.ifc3.shape) * np.abs(glass.ifc3).max()
    is_large = np.abs(glass.ifc3) > 0.99 * np.abs(glass.ifc3).max()
    ifc3 = np.where(is_large, glass.ifc3, 1e-3 * glass.ifc3) + noise * (glass.ifc3 != 0)
    i, j, k = np.nonzero(ifc3)
    packed = processes.pack_ifc3(i, j, k, ifc3[i, j, k], N_MODES, torch.device("cpu"))
    assert packed.asymmetry > processes.SYMMETRY_TOLERANCES[torch.float32]


@pytest.mark.parametrize("with_stored_zeros", [False, True])
def test_asymmetry_equals_that_of_the_full_array(with_stored_zeros):
    ifc3 = np.zeros((6, 6, 6))
    ifc3[0, 0, 0] = 1
    ifc3[1, 1:, 1:] = 2e-8  # most exchanged partners are not stored
    i, j, k = np.indices(ifc3.shape).reshape(3, -1) if with_stored_zeros else np.nonzero(ifc3)
    packed = processes.pack_ifc3(i, j, k, ifc3[i, j, k], 6, torch.device("cpu"))
    expected = max(np.linalg.norm(ifc3 - ifc3.swapaxes(0, axis)) / np.linalg.norm(ifc3) for axis in (1, 2))
    np.testing.assert_allclose(packed.asymmetry, expected, rtol=1e-12)
    assert packed.asymmetry > processes.SYMMETRY_TOLERANCES[torch.float32]


def test_asymmetry_within_single_precision_takes_one_pass(glass, monkeypatch):
    noise = np.random.default_rng(3).uniform(-0.5e-8, 0.5e-8, size=glass.ifc3.shape)
    glass.ifc3 += noise * np.abs(glass.ifc3).max() * (glass.ifc3 != 0)
    passes, project = [], processes._project_pass
    monkeypatch.setattr(processes, "_project_pass", lambda *args: passes.append(args[1]) or project(*args))
    population = _populations(glass.omega, "quantum")
    double, single = _project_two_sets(glass, population), _project(glass, population, precision="fp32")
    assert len(passes) == 4 + 1
    assert (np.linalg.norm(single - double, axis=0) < 1e-6 * np.linalg.norm(double, axis=0)).all()


def test_ifc3_with_nonzero_fill_value_is_refused(glass):
    ones = sparse.COO(np.zeros((3, 0), dtype=int), np.zeros(0), shape=(N_MODES, ) * 3, fill_value=1.0)
    with pytest.raises(ValueError, match="fill value"):
        stream_amorphous_ps_and_gamma(
            SimpleNamespace(gamma_contracted_value=lambda: ones), glass.eigenvectors, glass.omega,
            np.ones(N_MODES, dtype=bool), _populations(glass.omega, "quantum"), SIGMA, "gauss", False)


def test_balanced_populations_of_zero_are_refused(glass):
    ifc3 = sparse.COO.from_numpy(glass.ifc3)
    with pytest.raises(ValueError, match="is_balanced"):
        stream_amorphous_ps_and_gamma(
            SimpleNamespace(gamma_contracted_value=lambda: ifc3), glass.eigenvectors, glass.omega,
            np.ones(N_MODES, dtype=bool), np.zeros(N_MODES), SIGMA, "gauss", True)


@pytest.mark.parametrize("has_stored_triplets", [False, True])
def test_balanced_linewidths_at_very_low_temperature_are_refused(has_stored_triplets):
    phonons = Phonons(forceconstants=_make_synthetic_amorphous_fc(seed=11, n_atoms=8), temperature=1,
                      third_bandwidth=0.25, is_balanced=True, storage="memory")
    if has_stored_triplets:
        phonons.sparse_phase
    with pytest.raises(ValueError, match="is_balanced"):
        phonons.bandwidth


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA card")
def test_card_and_processor_agree(glass, monkeypatch):
    population = _populations(glass.omega, "quantum")
    on_card = _project(glass, population)
    monkeypatch.setattr(projection, "glass_devices", lambda n_modes: [torch.device("cpu")])
    np.testing.assert_allclose(on_card, _project(glass, population), rtol=1e-12)


# Devices that share the work. A card named twice shows whether two shares disturb each other.
SHARED = pytest.mark.parametrize("names", [
    ["cpu"] * 2, ["cpu"] * 3, ["cpu"] * 40,
    pytest.param(["cuda:0"] * 2, marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA card")),
    pytest.param(["cuda:0", "cuda:1"],
                 marks=pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two CUDA cards")),
], ids=lambda names: f"{len(names)}-{names[-1]}")


@SHARED
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("is_symmetric", [True, False])
def test_several_devices_give_the_result_of_one(glass, monkeypatch, names, precision, is_symmetric):
    if not is_symmetric:
        glass.ifc3[1, 2, 3] += 0.5
    devices = [torch.device(name) for name in names]
    monkeypatch.setattr(processes, "_GROUP", 3)  # more groups than most of the lists have devices
    monkeypatch.setattr(processes, "_BLOCKS_PER_TURN", 1)
    monkeypatch.setattr(processes, "_ATOMS_PER_BLOCK", 2)
    population = _populations(glass.omega, "quantum")

    def project(devices):
        monkeypatch.setattr(projection, "glass_devices", lambda n_modes: devices)
        third = SimpleNamespace(gamma_contracted_value=lambda: sparse.COO.from_numpy(glass.ifc3))
        return projection.glass_ps_and_gamma(third, glass.eigenvectors, glass.omega, np.ones(N_MODES, dtype=bool),
                                             [population, 2 * population], [1, 1], glass.sigma, "gauss", precision)

    np.testing.assert_allclose(project(devices), project(devices[:1]), rtol=1e-12 if precision == "fp64" else 1e-5)


@pytest.mark.parametrize("n_modes, models, free, expected", [
    (4095, "AAAA", (40, 40, 40, 40), [1]),  # too small to share, and the usual card stays the usual one
    (4096, "AAAA", (40, 40, 40, 40), [1, 0]),
    (9000, "AAAA", (40, 40, 40, 40), [1, 0, 2, 3]),
    (9000, "AAAA", (40, 40, 10, 33), [1, 0, 3]),  # one card is busy
    (9000, "AAAA", (40, 5, 40, 40), [0, 2, 3]),  # the usual card is busy
    (9000, "ABAB", (40, 40, 80, 40), [1, 3]),  # two models
])
def test_which_cards_share_a_glass(monkeypatch, n_modes, models, free, expected):
    monkeypatch.setattr(anharmonic, "free_memory_bytes", lambda device: 1e9 * free[device.index])
    for name, answer in dict(is_available=lambda: True, device_count=lambda: 4, current_device=lambda: 1,
                             get_device_name=lambda card: models[card]).items():
        monkeypatch.setattr(torch.cuda, name, answer)
    devices = anharmonic.glass_devices(n_modes)
    assert [1 if device.index is None else device.index for device in devices] == expected
