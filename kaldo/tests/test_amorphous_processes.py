"""FP64 single-pass glass projection against a plain sum over all processes, plus validation guards."""

from types import SimpleNamespace

import numpy as np
import pytest
import sparse
import torch

import kaldo.controllers.amorphous_processes as processes
import kaldo.controllers.amorphous_projection as projection
from kaldo.conductivity import Conductivity
from kaldo.controllers.amorphous_projection import stream_amorphous_ps_and_gamma
from kaldo.controllers.anharmonic import GAMMA_TO_THZ, HBAR
from kaldo.controllers.dirac_kernel import gaussian_delta, lorentz_delta, triangular_delta
from kaldo.observables import harmonic_with_q
from kaldo.observables.harmonic_with_q import HarmonicWithQ
from kaldo.observables.harmonic_with_q_temp import HarmonicWithQTemp
from kaldo.phonons import Phonons
from kaldo.tests.test_amorphous_streaming_projection import _make_synthetic_amorphous_fc

SIGMA = 0.2  # THz
N_MODES = 36
DELTA = {"gauss": (gaussian_delta, 2), "lorentz": (lorentz_delta, 2), "triangle": (triangular_delta, 1)}


@pytest.fixture
def glass():
    """A random glass: symmetric IFC3 with many zeros, three equal frequencies and two inactive modes."""
    rng = np.random.default_rng(5)
    ifc3 = rng.normal(size=(N_MODES,) * 3) * (rng.uniform(size=(N_MODES,) * 3) < 0.1)
    ifc3 = sum(ifc3.transpose(order) for order in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)))
    omega = rng.uniform(1.0, 25.0, size=N_MODES)
    omega[[3, 7, 11]] = 4.0
    omega[5] = 8.0
    omega[[0, 20]] = 0.0, -2.0
    return SimpleNamespace(
        ifc3=ifc3,
        eigenvectors=rng.normal(scale=0.3, size=(N_MODES, N_MODES)),
        omega=omega,
        sigma=SIGMA,
    )


def _project(glass, population, shape="gauss", third=None):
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
    )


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


def test_memory_fallback_uses_streaming_loop(glass, monkeypatch):
    population = _populations(glass.omega, "quantum")
    expected = _project(glass, population)
    loops, loop = [], projection._streaming_loop
    monkeypatch.setattr(processes, "_choose_sizes", lambda *_: None)
    monkeypatch.setattr(projection, "_streaming_loop", lambda *a, **kw: loops.append(1) or loop(*a, **kw))
    np.testing.assert_allclose(_project(glass, population), expected, rtol=1e-12)
    assert loops == [1]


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
    np.testing.assert_allclose(_project(glass, population, shape), expected, rtol=1e-12)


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
def test_an_asymmetric_ifc3_falls_back_to_streaming_loop(glass, shape, monkeypatch):
    glass.ifc3 *= 1 + np.random.default_rng(3).normal(scale=0.3, size=glass.ifc3.shape)
    loops, loop = [], projection._streaming_loop
    monkeypatch.setattr(projection, "_streaming_loop", lambda *a, **kw: loops.append(1) or loop(*a, **kw))
    population = _populations(glass.omega, "quantum")
    expected = _sum_over_all_processes(glass, population, shape)
    np.testing.assert_allclose(_project(glass, population, shape), expected, rtol=1e-12)
    assert loops == [1]


def test_a_small_asymmetry_is_noticed(glass):
    glass.ifc3[1, 2, 3] += 1e-12 * np.abs(glass.ifc3).max()
    i, j, k = np.nonzero(glass.ifc3)
    packed = processes.pack_ifc3(i, j, k, glass.ifc3[i, j, k], N_MODES, torch.device("cpu"))
    assert packed.asymmetry > processes.SYMMETRY_TOLERANCE


@pytest.mark.parametrize("with_stored_zeros", [False, True])
def test_asymmetry_equals_that_of_the_full_array(with_stored_zeros):
    ifc3 = np.zeros((6, 6, 6))
    ifc3[0, 0, 0] = 1
    ifc3[1, 1:, 1:] = 2e-8
    i, j, k = np.indices(ifc3.shape).reshape(3, -1) if with_stored_zeros else np.nonzero(ifc3)
    packed = processes.pack_ifc3(i, j, k, ifc3[i, j, k], 6, torch.device("cpu"))
    expected = max(np.linalg.norm(ifc3 - ifc3.swapaxes(0, axis)) / np.linalg.norm(ifc3) for axis in (1, 2))
    np.testing.assert_allclose(packed.asymmetry, expected, rtol=1e-12)


def test_ifc3_with_nonzero_fill_value_is_refused(glass):
    ones = sparse.COO(np.zeros((3, 0), dtype=int), np.zeros(0), shape=(N_MODES,) * 3, fill_value=1.0)
    with pytest.raises(ValueError, match="fill value"):
        stream_amorphous_ps_and_gamma(
            SimpleNamespace(gamma_contracted_value=lambda: ones), glass.eigenvectors, glass.omega,
            np.ones(N_MODES, dtype=bool), _populations(glass.omega, "quantum"), SIGMA, "gauss", False)


def test_nonzero_fill_value_is_also_refused_via_sparse_phase():
    fc = _make_synthetic_amorphous_fc(seed=11, n_atoms=6)
    n_modes = 3 * len(fc.atoms)
    fc.third.value = sparse.COO(
        np.zeros((3, 0), dtype=int), np.zeros(0), shape=(n_modes,) * 3, fill_value=1.0
    )
    phonons = Phonons(forceconstants=fc, temperature=300, third_bandwidth=0.25, storage="memory")
    with pytest.raises(ValueError, match="fill value"):
        phonons.sparse_phase


def test_invalid_sigma_still_refused_when_sparse_phase_cached():
    fc = _make_synthetic_amorphous_fc(seed=11, n_atoms=6)
    phonons = Phonons(forceconstants=fc, temperature=300, third_bandwidth=0.25, storage="memory")
    _ = phonons.sparse_phase
    phonons.third_bandwidth = [0.1, 0.4]
    with pytest.raises(ValueError):
        _ = phonons.bandwidth


def test_balanced_populations_of_zero_are_refused(glass):
    ifc3 = sparse.COO.from_numpy(glass.ifc3)
    with pytest.raises(ValueError, match="is_balanced"):
        stream_amorphous_ps_and_gamma(
            SimpleNamespace(gamma_contracted_value=lambda: ifc3), glass.eigenvectors, glass.omega,
            np.ones(N_MODES, dtype=bool), np.zeros(N_MODES), SIGMA, "gauss", True)


@pytest.mark.parametrize("has_stored_triplets", [False, True])
def test_balanced_linewidths_at_very_low_temperature_are_refused(has_stored_triplets):
    phonons = Phonons(
        forceconstants=_make_synthetic_amorphous_fc(seed=11, n_atoms=8),
        temperature=1,
        third_bandwidth=0.25,
        is_balanced=True,
        storage="memory",
    )
    if has_stored_triplets:
        phonons.sparse_phase
    with pytest.raises(ValueError, match="is_balanced"):
        phonons.bandwidth


def test_private_given_frequency_casts_to_float64_and_checks_shape():
    fc = _make_synthetic_amorphous_fc(seed=11, n_atoms=4)
    hq = HarmonicWithQTemp(
        temperature=300, is_classic=False, q_point=np.zeros(3),
        second=fc.second, storage="memory", is_amorphous=True,
    )
    hq._given_frequency = np.arange(12, dtype=np.int64)
    assert hq.frequency.dtype == np.float64
    assert hq.heat_capacity.sum() > 0.0

    hq_bad = HarmonicWithQTemp(
        temperature=300, is_classic=False, q_point=np.zeros(3),
        second=fc.second, storage="memory", is_amorphous=True,
    )
    hq_bad._given_frequency = np.ones(5, dtype=np.float64)
    with pytest.raises(ValueError, match="cached frequency shape"):
        _ = hq_bad.frequency


@pytest.mark.parametrize("storage", ["memory", "formatted", "numpy", "hdf5"])
def test_a_glass_solves_for_its_vibrations_once(storage, tmp_path, monkeypatch):
    fc = _make_synthetic_amorphous_fc(seed=31, n_atoms=6)
    solves, solve = [], HarmonicWithQ.calculate_eigensystem

    def counted(self, only_eigenvals):
        solves.append(only_eigenvals)
        return solve(self, only_eigenvals)

    monkeypatch.setattr(HarmonicWithQ, "calculate_eigensystem", counted)
    monkeypatch.setattr(harmonic_with_q, "MIN_N_MODES_TO_STORE", 0)
    phonons = Phonons(
        forceconstants=fc, temperature=300, third_bandwidth=0.25, storage=storage, folder=str(tmp_path)
    )
    Conductivity(phonons=phonons, method="qhgk", storage=storage).conductivity
    assert solves == [False]


def test_frequencies_alone_need_no_eigenvectors(monkeypatch):
    fc = _make_synthetic_amorphous_fc(seed=31, n_atoms=6)
    solves, solve = [], HarmonicWithQ.calculate_eigensystem
    monkeypatch.setattr(
        HarmonicWithQ, "calculate_eigensystem",
        lambda self, only_eigenvals: solves.append(only_eigenvals) or solve(self, only_eigenvals),
    )
    frequency = Phonons(forceconstants=fc, temperature=300, third_bandwidth=0.25, storage="memory").frequency
    assert solves == [True]
    phonons = Phonons(forceconstants=fc, temperature=300, third_bandwidth=0.25, storage="memory")
    _ = phonons._eigensystem
    np.testing.assert_allclose(phonons.frequency, frequency, rtol=1e-10, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA card")
def test_card_and_processor_agree(glass, monkeypatch):
    population = _populations(glass.omega, "quantum")
    on_card = _project(glass, population)
    monkeypatch.setattr(projection, "get_torch_device", lambda: torch.device("cpu"))
    np.testing.assert_allclose(on_card, _project(glass, population), rtol=1e-12)
