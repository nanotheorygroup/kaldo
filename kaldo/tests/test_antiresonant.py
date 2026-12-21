from types import SimpleNamespace

import ase.units as units
import numpy as np
import pytest

from kaldo.conductivity import Conductivity, _calculate_antiresonant_diffusivity, calculate_diffusivity
from kaldo.controllers.dirac_kernel import lorentz_delta
from kaldo.forceconstants import ForceConstants
from kaldo.observables.harmonic_with_q_temp import HarmonicWithQTemp
from kaldo.phonons import Phonons


@pytest.fixture(scope="module")
def phonons():
    forceconstants = ForceConstants.from_folder(folder="kaldo/tests/si-amorphous", format="eskm")
    phonons = Phonons(
        forceconstants=forceconstants,
        is_classic=False,
        temperature=300,
        third_bandwidth=1 / 4.135,
        broadening_shape="triangle",
        storage="memory",
    )
    return phonons


def test_antiresonant_vanishes_on_equal_frequency_pairs():
    """The (w_n - w_m)^2 / (4 w_n w_m) prefactor must vanish identically when w_n == w_m."""
    omega = np.array([0.0, 2.0, 2.0, 5.0])
    bw = np.array([0.0, 0.3, 0.3, 0.4])
    phys = np.array([False, True, True, True])
    sij = np.ones((4, 4))

    d_res = calculate_diffusivity(omega, sij, sij, bw, phys, lorentz_delta, False)
    d_full = calculate_diffusivity(omega, sij, sij, bw, phys, lorentz_delta, True)
    delta = d_full - d_res

    # Diagonal and degenerate (1, 2) pairs must receive zero antiresonant contribution.
    np.testing.assert_allclose(np.diag(delta), 0.0, atol=0.0)
    assert delta[1, 2] == 0.0
    assert delta[2, 1] == 0.0
    # Unphysical mode row/column must remain zero.
    np.testing.assert_allclose(delta[0, :], 0.0, atol=0.0)
    np.testing.assert_allclose(delta[:, 0], 0.0, atol=0.0)
    # Distinct-frequency pair (1, 3) matches exact Eq. (S10) value.
    w1, w3 = 2.0, 5.0
    g13 = 0.3 + 0.4
    expected = ((w1 - w3) ** 2 / (16.0 * (w1 * w3) ** 2)) * (g13 / ((w1 + w3) ** 2 + g13 ** 2))
    np.testing.assert_allclose(delta[1, 3], expected, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(delta[3, 1], expected, rtol=1e-12, atol=0.0)


def test_antiresonant_heat_capacity_quantum_and_classical_limits():
    """c_nm^anti matches (hbar w_n w_m / T)(1 + n_n + n_m)/(w_n + w_m) and -> k_B classically."""
    fc = ForceConstants.from_folder(
        folder="kaldo/tests/si-crystal",
        supercell=[3, 3, 3],
        format="eskm",
        only_second=True,
    )
    q = np.array([0.25, 0.25, 0.25])
    h_q = HarmonicWithQTemp(q_point=q, second=fc.second, temperature=300.0, is_classic=False, storage="memory")
    c_anti_q = h_q._calculate_2d_heat_capacity_antiresonant()
    freqs = h_q.frequency.flatten()
    n_be = h_q.population.flatten()
    kB_J = units.kB / units.J
    temp_thz = 300.0 * kB_J / (2 * np.pi * h_q.hbar) * 1e-12
    expected_q = kB_J * (freqs[:, None] * freqs[None, :]) * (1.0 + n_be[:, None] + n_be[None, :]) / (
        temp_thz * (freqs[:, None] + freqs[None, :])
    )
    np.testing.assert_allclose(c_anti_q, expected_q, rtol=1e-12, atol=0.0)
    # Quantum antiresonant weight strictly exceeds the resonant two-mode heat capacity for all modes.
    assert np.all(c_anti_q > h_q.heat_capacity_2d)

    h_cl = HarmonicWithQTemp(q_point=q, second=fc.second, temperature=300.0, is_classic=True, storage="memory")
    c_anti_cl = h_cl._calculate_2d_heat_capacity_antiresonant()
    np.testing.assert_allclose(c_anti_cl, kB_J, rtol=1e-8, atol=0.0)


def test_antiresonant_excludes_nonpositive_opposite_frequency_pairs():
    """Opposite-sign imaginary/real frequency pairs (-f, +f) must stay finite and zeroed."""
    stub = SimpleNamespace(
        temperature=300.0,
        hbar=units._hbar,
        frequency=np.array([[-2.0, 0.0, 2.0, 5.0]]),
        physical_mode=np.array([[True, True, True, True]]),
        population=np.array([[0.0, 0.0, 1.5, 0.4]]),
    )
    c_anti = HarmonicWithQTemp._calculate_2d_heat_capacity_antiresonant(stub)
    assert np.all(np.isfinite(c_anti))
    np.testing.assert_allclose(c_anti[:2, :], 0.0, atol=0.0)
    np.testing.assert_allclose(c_anti[:, :2], 0.0, atol=0.0)
    assert c_anti[2, 3] > 0.0

    omega = 2.0 * np.pi * stub.frequency.flatten()
    bw = np.array([0.2, 0.0, 0.3, 0.4])
    sij = np.ones((4, 4))
    d_anti = _calculate_antiresonant_diffusivity(omega, sij, sij, bw, stub.physical_mode.flatten(), lorentz_delta)
    assert np.all(np.isfinite(d_anti))
    np.testing.assert_allclose(d_anti[:2, :], 0.0, atol=0.0)
    np.testing.assert_allclose(d_anti[:, :2], 0.0, atol=0.0)
    assert np.all(np.isfinite(c_anti * d_anti))


def test_af_conductivity_without_antiresonant(phonons):
    cond = Conductivity(phonons=phonons, method="qhgk", storage="memory")
    cond.diffusivity_bandwidth = phonons.bandwidth.reshape((phonons.n_k_points, phonons.n_modes))
    cond = cond.conductivity.sum(axis=0).diagonal().mean()
    np.testing.assert_approx_equal(cond, 0.804, significant=3)


def test_af_conductivity_with_antiresonant(phonons):
    cond = Conductivity(phonons=phonons, method="qhgk", storage="memory")
    cond.is_diffusivity_including_antiresonant = True
    cond.diffusivity_bandwidth = phonons.bandwidth.reshape((phonons.n_k_points, phonons.n_modes))
    cond = cond.conductivity.sum(axis=0).diagonal().mean()
    np.testing.assert_approx_equal(cond, 0.813, significant=3)


def test_af_conductivity_without_antiresonant_gauss(phonons):
    cond = Conductivity(phonons=phonons, method="qhgk", storage="memory")
    cond.diffusivity_shape = "gauss"
    cond.diffusivity_bandwidth = phonons.bandwidth.reshape((phonons.n_k_points, phonons.n_modes))
    cond = cond.conductivity.sum(axis=0).diagonal().mean()
    np.testing.assert_approx_equal(cond, 0.8305, significant=3)


def test_af_conductivity_with_antiresonant_gauss(phonons):
    cond = Conductivity(phonons=phonons, method="qhgk", storage="memory")
    cond.diffusivity_shape = "gauss"
    cond.is_diffusivity_including_antiresonant = True
    cond.diffusivity_bandwidth = phonons.bandwidth.reshape((phonons.n_k_points, phonons.n_modes))
    cond = cond.conductivity.sum(axis=0).diagonal().mean()
    np.testing.assert_approx_equal(cond, 0.831, significant=3)
