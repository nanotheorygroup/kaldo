"""
Unit and regression test for the kaldo package.
"""
import numpy as np
import pytest
from ase import units

from kaldo.forceconstants import ForceConstants
from kaldo.phonons import Phonons


@pytest.fixture(scope="session")
def forceconstants():
    return ForceConstants.from_folder(
        folder='kaldo/tests/si-crystal',
        supercell=[3, 3, 3],
        format='eskm',
    )


@pytest.fixture(scope="session")
def phonons(forceconstants):
    print("Preparing phonons object.")
    return Phonons(
        forceconstants=forceconstants,
        kpts=[5, 5, 5],
        is_classic=False,
        temperature=300,
        storage='memory',
    )


def test_phonon_free_energy(phonons):
    physical_mode = phonons.physical_mode.reshape(phonons.frequency.shape)
    free_energy = phonons.free_energy[physical_mode].sum()
    # Free energy now includes zero-point energy: F = k_B*T*ln(1 - exp(-hbar*omega/(k_B*T))) + hbar*omega/2
    # At 300K, ZPE dominates over thermal contribution, giving positive total free energy
    # Expected range in eV for Si at 300K with ZPE included
    assert 0.090 < free_energy < 0.095, f"Unexpected free energy: {free_energy} eV"


def test_phonon_free_energy_classical(forceconstants):
    """Classical F = kT ln(hbar omega / kT) per mode; no ZPE."""
    T = 300.0
    ph = Phonons(
        forceconstants=forceconstants,
        kpts=[5, 5, 5],
        is_classic=True,
        temperature=T,
        storage='memory',
    )
    physical = ph.physical_mode.reshape(ph.frequency.shape)
    valid = physical & (ph.frequency > 0)
    omega = ph.frequency[valid] * 2.0 * np.pi * 1.0e12
    kBT_J = units._k * T
    expected = ((kBT_J / units._e) * np.log(units._hbar * omega / kBT_J)).sum() / ph.n_k_points
    got = ph.free_energy[physical].sum()
    np.testing.assert_allclose(got, expected, rtol=1e-12)
    # Distinct from the quantum result (ZPE-dominated at 300 K for Si)
    ph_q = Phonons(
        forceconstants=forceconstants,
        kpts=[5, 5, 5],
        is_classic=False,
        temperature=T,
        storage='memory',
    )
    assert not np.isclose(got, ph_q.free_energy[physical].sum())


def _make_signed_frequency_fc(target_freqs_thz):
    """Build a real 2-atom crystal ForceConstants with exact signed THz frequencies."""
    from ase import Atoms
    from kaldo.observables.secondorder import SecondOrder

    freqs = np.asarray(target_freqs_thz, dtype=np.float64)
    assert freqs.shape == (6,)
    atoms = Atoms(
        "Si2",
        positions=[[0.0, 0.0, 0.0], [2.0, 2.0, 2.0]],
        cell=np.diag([4.0, 4.0, 4.0]),
        pbc=True,
    )
    conv_unit = units.mol / (10.0 * units.J)
    masses = np.repeat(atoms.get_masses(), 3)
    diag_dyn = np.sign(freqs) * (2.0 * np.pi * freqs) ** 2
    phi = np.diag(diag_dyn * masses / conv_unit).reshape(2, 3, 2, 3)
    val2 = phi[np.newaxis, :, :, np.newaxis, :, :]
    sec = SecondOrder.from_supercell(
        atoms=atoms,
        grid_type="C",
        supercell=np.array([1, 1, 1]),
        value=val2,
        is_acoustic_sum=False,
        folder="memory",
    )
    sec.storage = "memory"
    return ForceConstants(atoms=atoms, supercell=[1, 1, 1], second_order=sec)


@pytest.mark.parametrize("is_classic", [False, True])
def test_harmonic_with_q_temp_excludes_nonpositive_and_honors_window(is_classic):
    """HarmonicWithQTemp keeps signed frequencies, excludes <= 0, and honors min/max cutoffs (#343)."""
    from kaldo.observables.harmonic_with_q_temp import HarmonicWithQTemp

    target = np.array([-2.0, 0.0, 2.0, 2.0, 5.0, 10.0])
    fc = _make_signed_frequency_fc(target)
    q_off = np.array([0.25, 0.25, 0.25])

    hwq = HarmonicWithQTemp(
        q_point=q_off,
        second=fc.second,
        temperature=300.0,
        is_classic=is_classic,
        storage="memory",
    )
    np.testing.assert_allclose(hwq.frequency[0], target, rtol=1e-12, atol=1e-12)

    with np.errstate(all="raise"):
        pop = hwq.population[0]
        cv = hwq.heat_capacity[0]
        cv2d = hwq.heat_capacity_2d
        cv2d_anti = hwq._calculate_2d_heat_capacity_antiresonant()

    assert np.all(np.isfinite(pop))
    assert np.all(np.isfinite(cv))
    assert np.all(np.isfinite(cv2d))
    assert np.all(np.isfinite(cv2d_anti))

    # Nonpositive modes (-2, 0 THz) are zeroed in 1D and along both axes of 2D pair matrices.
    np.testing.assert_array_equal(pop[:2], 0.0)
    np.testing.assert_array_equal(cv[:2], 0.0)
    np.testing.assert_array_equal(cv2d[:2, :], 0.0)
    np.testing.assert_array_equal(cv2d[:, :2], 0.0)
    np.testing.assert_array_equal(cv2d_anti[:2, :], 0.0)
    np.testing.assert_array_equal(cv2d_anti[:, :2], 0.0)

    # Positive modes (including degenerate pair at 2.0 THz) remain valid and match analytic limits.
    assert np.all(pop[2:] > 0.0)
    assert np.all(cv[2:] > 0.0)
    np.testing.assert_allclose(cv2d[2, 3], cv[2], rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(cv2d[3, 2], cv[3], rtol=1e-12, atol=0.0)
    assert cv2d[2, 4] > 0.0
    assert cv2d_anti[2, 4] > 0.0
    if is_classic:
        kB_J = units.kB / units.J
        np.testing.assert_allclose(cv[2:], kB_J, rtol=1e-8, atol=0.0)
        np.testing.assert_allclose(cv2d[2:, 2:], kB_J, rtol=1e-8, atol=0.0)

    # Both min_frequency and max_frequency cutoffs are honored (keeps only 5.0 THz).
    hwq_win = HarmonicWithQTemp(
        q_point=q_off,
        second=fc.second,
        temperature=300.0,
        is_classic=is_classic,
        min_frequency=3.0,
        max_frequency=6.0,
        storage="memory",
    )
    expected_mask = np.array([False, False, False, False, True, False])
    np.testing.assert_array_equal(hwq_win.population[0] > 0.0, expected_mask)
    np.testing.assert_array_equal(hwq_win.heat_capacity[0] > 0.0, expected_mask)
    np.testing.assert_allclose(hwq_win.population[0, 4], pop[4], rtol=1e-12)
    np.testing.assert_allclose(hwq_win.heat_capacity[0, 4], cv[4], rtol=1e-12)
    expected_2d = expected_mask[:, None] & expected_mask[None, :]
    np.testing.assert_array_equal(hwq_win.heat_capacity_2d > 0.0, expected_2d)
    np.testing.assert_array_equal(
        hwq_win._calculate_2d_heat_capacity_antiresonant() > 0.0, expected_2d
    )

    # Even with min_frequency=None, nonpositive frequencies remain excluded.
    hwq_none = HarmonicWithQTemp(
        q_point=q_off,
        second=fc.second,
        temperature=300.0,
        is_classic=is_classic,
        min_frequency=None,
        storage="memory",
    )
    np.testing.assert_array_equal(hwq_none.population[0, :2], 0.0)
    np.testing.assert_array_equal(hwq_none.heat_capacity[0, :2], 0.0)
    np.testing.assert_array_equal(hwq_none.heat_capacity_2d[:2, :], 0.0)
    np.testing.assert_array_equal(hwq_none.heat_capacity_2d[:, :2], 0.0)


@pytest.mark.parametrize("is_nw", [False, True])
def test_phonons_mesh_thermal_window_and_gamma_exclusions(is_nw):
    """Phonons.physical_mode and mesh thermal getters exclude <= 0, preserve Gamma exclusions, and honor cutoffs (#343)."""
    target = np.array([-2.0, 0.0, 2.0, 2.0, 5.0, 10.0])
    fc = _make_signed_frequency_fc(target)

    ph_def = Phonons(
        forceconstants=fc,
        kpts=[2, 1, 1],
        temperature=300.0,
        is_nw=is_nw,
        storage="memory",
    )
    # Signed frequencies preserved for stability diagnostics.
    np.testing.assert_allclose(ph_def.frequency[0], target, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ph_def.frequency[1], target, rtol=1e-12, atol=1e-12)

    n_ac = 4 if is_nw else 3
    expected_gamma = np.array([i >= n_ac and target[i] > 0 for i in range(6)])
    expected_nongamma = np.array([False, False, True, True, True, True])
    np.testing.assert_array_equal(ph_def.physical_mode[0], expected_gamma)
    np.testing.assert_array_equal(ph_def.physical_mode[1], expected_nongamma)

    # min_frequency=None still excludes exact zero and negative frequencies.
    ph_none = Phonons(
        forceconstants=fc,
        kpts=[2, 1, 1],
        temperature=300.0,
        min_frequency=None,
        is_nw=is_nw,
        storage="memory",
    )
    np.testing.assert_array_equal(ph_none.physical_mode, ph_def.physical_mode)

    # Both cutoffs applied across physical_mode, population, heat_capacity, heat_capacity_2d, ZPE, free_energy.
    ph_win = Phonons(
        forceconstants=fc,
        kpts=[2, 1, 1],
        temperature=300.0,
        min_frequency=3.0,
        max_frequency=6.0,
        is_nw=is_nw,
        storage="memory",
    )
    win_mask = np.array([[False, False, False, False, True, False]] * 2)
    np.testing.assert_array_equal(ph_win.physical_mode, win_mask)
    for arr in (ph_win.population, ph_win.heat_capacity, ph_win.zero_point_harmonic_energy):
        assert np.all(np.isfinite(arr))
        np.testing.assert_array_equal(arr > 0.0, win_mask)
    assert np.all(np.isfinite(ph_win.free_energy))
    np.testing.assert_array_equal(ph_win.free_energy[~win_mask], 0.0)
    assert np.all(np.isfinite(ph_win.heat_capacity_2d))
    win_2d = win_mask[:, :, None] & win_mask[:, None, :]
    np.testing.assert_array_equal(ph_win.heat_capacity_2d > 0.0, win_2d)


def test_transport_zero_and_negative_frequencies_masked_before_division():
    """Velocity, diffusivity, Dirac-delta selection, and sparse_potential mask omega <= 0 before division (#343)."""
    import torch
    from kaldo.conductivity import calculate_diffusivity
    from kaldo.controllers import anharmonic as aha
    from kaldo.controllers.dirac_kernel import lorentz_delta
    from kaldo.observables.harmonic_with_q import HarmonicWithQ

    # 1. HarmonicWithQ velocity on exact zero & negative modes.
    target = np.array([-2.0, 0.0, 2.0, 2.0, 5.0, 10.0])
    fc = _make_signed_frequency_fc(target)
    hq = HarmonicWithQ(q_point=np.array([0.25, 0.25, 0.25]), second=fc.second, storage="memory")
    with np.errstate(all="raise"):
        vel = hq.velocity[0]
    assert np.all(np.isfinite(vel))
    np.testing.assert_array_equal(vel[:2], 0.0)

    # 2. calculate_diffusivity (resonant + antiresonant) masks omega <= 0 and zero linewidths before division.
    omega_1d = np.array([0.0, -2.0, 2.0, 5.0])
    sij = np.ones((4, 4))
    bw = np.array([0.0, 0.0, 0.3, 0.4])
    phys_all = np.ones(4, dtype=bool)
    for include_anti in (False, True):
        with np.errstate(all="raise"):
            diff = calculate_diffusivity(
                omega_1d, sij, sij, bw, phys_all, lorentz_delta, include_anti
            )
        assert np.all(np.isfinite(diff))
        np.testing.assert_array_equal(diff[:2, :], 0.0)
        np.testing.assert_array_equal(diff[:, :2], 0.0)
        assert diff[2, 2] > 0.0

    # 3. calculate_dirac_delta_crystal / amorphous & sparse_potential_mu guard omega <= 0.
    omega_2d = np.array([[0.0, -2.0, 2.0, 4.0]], dtype=np.float64)
    phys_2d = np.ones((1, 4), dtype=bool)
    sigma_tf = torch.tensor(1.0, dtype=torch.float64)
    index_kpp = torch.tensor([0], dtype=torch.long)
    assert (
        aha.calculate_dirac_delta_crystal(
            omega_2d, phys_2d, sigma_tf, "gauss", index_kpp, 0, 0, 1, 1, 4
        )
        is None
    )
    assert (
        aha.calculate_dirac_delta_crystal(
            omega_2d, phys_2d, sigma_tf, "gauss", index_kpp, 0, 1, 1, 1, 4
        )
        is None
    )
    sp_crys = aha.calculate_dirac_delta_crystal(
        omega_2d, phys_2d, sigma_tf, "gauss", index_kpp, 0, 2, 1, 1, 4
    )
    assert sp_crys is not None
    idx_crys = sp_crys.indices.numpy()
    assert np.all(idx_crys >= 2)

    assert (
        aha.calculate_dirac_delta_amorphous(1, 0, omega_2d, phys_2d, sigma_tf, "gauss", 4)
        is None
    )
    assert (
        aha.calculate_dirac_delta_amorphous(1, 1, omega_2d, phys_2d, sigma_tf, "gauss", 4)
        is None
    )

    # Direct sparse_potential_mu call with a synthetic index hitting omega == 0 masks before division.
    fake_phase = aha.SparseTensor(
        indices=torch.tensor([[0, 2], [2, 3]], dtype=torch.int64),
        values=torch.tensor([1.0, 1.0], dtype=torch.float64),
        dense_shape=[4, 4],
    )
    eye_evec = torch.eye(4, dtype=torch.complex128).unsqueeze(0)
    chi = torch.ones((1, 1), dtype=torch.complex128)
    third_dense = torch.ones((4, 4, 4), dtype=torch.complex128)
    sp_pot = aha.sparse_potential_mu(
        nu_single=2,
        evect_tf=eye_evec,
        sparse_phase=fake_phase,
        index_k=0,
        mu=2,
        n_k_points=1,
        n_modes=4,
        is_plus=1,
        is_sparse=False,
        index_kpp_full=index_kpp,
        _chi_k=chi,
        second_minus=eye_evec,
        second_minus_chi=chi,
        third_tf=third_dense,
        n_translations=1,
        omega=omega_2d,
        hbar=units._hbar,
    )
    vals = sp_pot.values.numpy()
    assert np.all(np.isfinite(vals))
    assert vals[0] == 0.0
    assert vals[1] > 0.0

    # Sparse fallback (third_nu=None) must match cached third_nu and dense layout for n_t > 1.
    rng = np.random.default_rng(0)
    n_m, n_t = 3, 2
    third_arr = rng.normal(size=(n_m, n_t * n_m, n_t * n_m))
    # Build CSR with production (t1, t2, m1, m2) pre-permuted row ordering.
    flat = third_arr.reshape(n_m, n_t, n_m, n_t, n_m).transpose(1, 3, 2, 4, 0).reshape(-1, n_m)
    rows, cols = np.nonzero(flat)
    third_csr = aha.build_csr_tensor(rows, cols, flat[rows, cols], flat.shape, torch.device("cpu"))
    ev2 = torch.as_tensor(
        rng.normal(size=(1, n_m, n_m)) + 1j * rng.normal(size=(1, n_m, n_m)),
        dtype=torch.complex128,
        device="cpu",
    )
    chi2 = torch.as_tensor(
        np.exp(2j * np.pi * rng.uniform(size=(1, n_t))), dtype=torch.complex128, device="cpu"
    )
    phase2 = aha.SparseTensor(
        indices=torch.tensor([[0, 1], [1, 2]], dtype=torch.int64),
        values=torch.tensor([1.0, 1.0], dtype=torch.float64),
        dense_shape=[n_m, n_m],
    )
    omega2 = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float64)
    kpp2 = torch.tensor([0], dtype=torch.long)
    cached_third_nu = aha.spmm_real_complex(third_csr, ev2[0, :, 1:2]).reshape(n_t * n_t, n_m * n_m)
    pot_cached = aha.sparse_potential_mu(
        1, ev2, phase2, 0, 1, 1, n_m, 1, True, kpp2, chi2, ev2, chi2,
        third_csr, n_t, omega2, units._hbar, third_nu=cached_third_nu,
    )
    pot_fallback = aha.sparse_potential_mu(
        1, ev2, phase2, 0, 1, 1, n_m, 1, True, kpp2, chi2, ev2, chi2,
        third_csr, n_t, omega2, units._hbar, third_nu=None,
    )
    pot_dense = aha.sparse_potential_mu(
        1, ev2, phase2, 0, 1, 1, n_m, 1, False, kpp2, chi2, ev2, chi2,
        torch.as_tensor(third_arr, dtype=torch.complex128, device="cpu"),
        n_t, omega2, units._hbar, third_nu=None,
    )
    np.testing.assert_allclose(pot_fallback.values.numpy(), pot_cached.values.numpy(), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(pot_fallback.values.numpy(), pot_dense.values.numpy(), rtol=1e-12, atol=1e-14)


def test_free_energy_warning_distinguishes_gamma_acoustic_roundoff_from_unstable_modes(caplog):
    """Tiny negative Gamma acoustic roundoff does not warn as structural instability; real unstable modes do (#343)."""
    import logging

    # Case 1: Only tiny negative roundoff (-1e-6 THz) on Gamma acoustic mode 0,
    # including when a strictly positive ultra-soft optical mode (5e-4 THz) is present.
    for spectrum in (
        [-1e-6, 0.0, 1e-6, 3.0, 5.0, 8.0],
        [-1e-6, 0.0, 1e-6, 5e-4, 5.0, 8.0],
    ):
        fc_roundoff = _make_signed_frequency_fc(spectrum)
        ph_ok = Phonons(forceconstants=fc_roundoff, kpts=[1, 1, 1], temperature=300.0, storage="memory")
        with caplog.at_level(logging.WARNING, logger="kaldo"):
            caplog.clear()
            fe_ok = ph_ok.free_energy
        assert np.all(np.isfinite(fe_ok))
        assert not any("structural instability" in rec.message for rec in caplog.records)

    # Case 2: Small imaginary optical mode (-5e-4 THz) at Gamma pushes a zero acoustic mode into [3:] -> must warn.
    fc_opt_soft = _make_signed_frequency_fc([-5e-4, 0.0, 0.0, 0.0, 5.0, 10.0])
    ph_opt_soft = Phonons(forceconstants=fc_opt_soft, kpts=[1, 1, 1], temperature=300.0, storage="memory")
    with caplog.at_level(logging.WARNING, logger="kaldo"):
        caplog.clear()
        fe_opt = ph_opt_soft.free_energy
    assert np.all(np.isfinite(fe_opt))
    assert any("structural instability" in rec.message for rec in caplog.records)

    # Case 3: Genuine unstable mode (-2.0 THz) outside Gamma acoustic exclusions.
    fc_unstable = _make_signed_frequency_fc([-2.0, 0.0, 2.0, 2.0, 5.0, 10.0])
    ph_bad = Phonons(forceconstants=fc_unstable, kpts=[2, 1, 1], temperature=300.0, storage="memory")
    with caplog.at_level(logging.WARNING, logger="kaldo"):
        caplog.clear()
        fe_bad = ph_bad.free_energy
    assert np.all(np.isfinite(fe_bad))
    assert any("unstable" in rec.message and "structural instability" in rec.message for rec in caplog.records)
