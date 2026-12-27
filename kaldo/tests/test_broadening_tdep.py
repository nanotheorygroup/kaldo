"""Regression tests for the TDEP adaptive-broadening kernel.

`Phonons(broadening_kernel="tdep", ...)` should

  * produce finite, physically sensible phase_space / bandwidth values,
  * leave the existing ShengBTE kernel exactly as before (back-compat),
  * give per-mode phase_space that is symmetry-invariant across orbit-
    equivalent k-points to machine precision — unlike the ShengBTE kernel,
    which has up to ~13 % per-mode asymmetry due to degenerate-subspace
    gauge freedom in velocity vectors.

Citations:
  ShengBTE  bitbucket.org/sousaw/shengbte/src
            Src/config.f90 :: base_sigma (kept as `calculate_broadening_shengbte`)
  TDEP      github.com/tdep-developers/tdep
            src/libolle/type_qpointmesh_integrationweights.f90 :: adaptive_sigma
            src/libolle/lo_electron_dispersion_relations.f90  :: default_smearing
            src/thermal_conductivity_2023/phononevents_gaussian.f90 :: sigma triplet
  LDT       Ethan Meitz's port, LatticeDynamicsToolkit.jl
            src/harmonic/dispersion.jl :: _adaptive_sigma, _default_smearing
"""

import numpy as np
import pytest
from kaldo.forceconstants import ForceConstants
from kaldo.phonons import Phonons
import kaldo.controllers.anharmonic as aha


@pytest.fixture(scope="module")
def si_forceconstants():
    return ForceConstants.from_folder(
        "kaldo/tests/si-crystal", supercell=(3, 3, 3), format="eskm"
    )


def test_broadening_shengbte_alias():
    """`calculate_broadening` keeps working as an alias for back-compat."""
    assert aha.calculate_broadening is aha.calculate_broadening_shengbte


def test_default_smearing_per_band_floor_applied():
    """Flat bands get the max/5 floor, not a zero σ."""
    n_k, n_m = 8, 3
    freq = np.zeros((n_k, n_m))
    freq[:, 0] = np.linspace(0.0, 10.0, n_k)  # wide gap
    freq[:, 1] = 5.0                           # flat
    freq[:, 2] = np.linspace(0.0, 0.01, n_k)   # tiny gap
    sigma = aha.calculate_default_smearing_per_band(freq)
    assert sigma.shape == (n_m,)
    # Band 0 dominates; band 1 is fully flat (gap==0) and band 2 tiny; both
    # must be floored to max(σ_default)/5.
    floor = sigma.max() / 5.0
    assert sigma[1] >= floor - 1e-12
    assert sigma[2] >= floor - 1e-12


def test_adaptive_sigma_tdep_clamping():
    """σ is clamped into [0.25·default_σ, 4·default_σ] times scale."""
    radius = 0.1
    # huge velocity → clamp to upper bound
    velocity = 1.0e6 * np.ones((1, 1, 3))
    default_sigma = np.array([1.0])
    sigma = aha.calculate_adaptive_sigma_tdep(radius, velocity, default_sigma, scale=1.0)
    assert np.allclose(sigma[0, 0], 4.0)
    # zero velocity → clamp to lower bound
    sigma = aha.calculate_adaptive_sigma_tdep(radius, np.zeros((1, 1, 3)), default_sigma, scale=1.0)
    assert np.allclose(sigma[0, 0], 0.25)


def test_tdep_kernel_runs_and_is_finite(si_forceconstants, tmp_path):
    """Smoke test: TDEP kernel produces finite phase_space / bandwidth."""
    ph = Phonons(
        forceconstants=si_forceconstants, kpts=(3, 3, 3), temperature=300,
        is_classic=True, folder=str(tmp_path / "tdep_smoke"),
        broadening_kernel="tdep",
    )
    assert np.all(np.isfinite(ph.phase_space))
    assert np.all(np.isfinite(ph.bandwidth))
    assert ph.phase_space.max() > 0.0
    assert ph.bandwidth.max() > 0.0


def test_shengbte_default_unchanged(si_forceconstants, tmp_path):
    """Default behaviour (no kwarg) matches `broadening_kernel='shengbte'`."""
    ph_default = Phonons(
        forceconstants=si_forceconstants, kpts=(3, 3, 3), temperature=300,
        is_classic=True, folder=str(tmp_path / "default"),
    )
    ph_explicit = Phonons(
        forceconstants=si_forceconstants, kpts=(3, 3, 3), temperature=300,
        is_classic=True, folder=str(tmp_path / "explicit"),
        broadening_kernel="shengbte",
    )
    # rtol=0, atol=0: the two runs must agree exactly; the default kernel is
    # claimed bit-for-bit unchanged, not merely close.
    np.testing.assert_allclose(ph_default.phase_space, ph_explicit.phase_space, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(ph_default.bandwidth, ph_explicit.bandwidth, rtol=0.0, atol=0.0)


def test_invalid_kernel_rejected(si_forceconstants, tmp_path):
    with pytest.raises(ValueError, match="broadening_kernel"):
        Phonons(
            forceconstants=si_forceconstants, kpts=(3, 3, 3), temperature=300,
            is_classic=True, folder=str(tmp_path / "bad_kernel"),
            broadening_kernel="nonsense",
        )


def test_tdep_phase_space_is_symmetry_invariant(si_forceconstants, tmp_path):
    """
    Core result: with the TDEP kernel, per-mode phase_space agrees across
    orbit-equivalent k-points to machine precision in the FULL-BZ path
    (no symmetry reduction). This is the gauge-invariance property the
    ShengBTE kernel lacks.

    Orbit {4, 8, 10, 12, 20, 24} for Si 3×3×3 identified by spglib.
    """
    ph = Phonons(
        forceconstants=si_forceconstants, kpts=(3, 3, 3), temperature=300,
        is_classic=True, folder=str(tmp_path / "tdep_orbit"),
        broadening_kernel="tdep",
    )
    orbit = [4, 8, 10, 12, 20, 24]
    ref = ph.phase_space[orbit[0]]
    for ik in orbit[1:]:
        np.testing.assert_allclose(
            ph.phase_space[ik], ref, rtol=1e-10, atol=1e-6,
            err_msg=f"per-mode phase_space at ik={ik} violates orbit-equivalence",
        )


def test_shengbte_phase_space_asymmetric_as_expected(si_forceconstants, tmp_path):
    """
    Sanity check on the ShengBTE kernel: per-mode phase_space DOES have the
    documented gauge asymmetry across orbit members (up to ~13 %). This guards
    against accidental changes that would silently "fix" that behaviour —
    users who want the fix should explicitly opt into the TDEP kernel.
    """
    ph = Phonons(
        forceconstants=si_forceconstants, kpts=(3, 3, 3), temperature=300,
        is_classic=True, folder=str(tmp_path / "sheng_orbit"),
        broadening_kernel="shengbte",
    )
    rel = np.abs(ph.phase_space[10] - ph.phase_space[12]) / np.maximum(np.abs(ph.phase_space[12]), 1e-30)
    assert rel.max() > 0.05, "ShengBTE kernel lost its expected per-mode asymmetry"


def test_broadening_tdep_returns_thz_matching_cumulant_rad_s():
    """BTE calculate_broadening_tdep returns THz widths matching cumulant rad/s without 2pi double-count."""
    a = 5.43
    cell_inv = np.eye(3, dtype=np.float64) / a
    n_k_points = 64
    radius = aha.calculate_bz_cell_radius(cell_inv, n_k_points)

    # Band 0 has default_sigma = 1.0 THz: test zero-velocity floor, mid-range
    # (unclamped in THz, would have hit the 4x ceiling under the old 2pi bug),
    # and huge-velocity ceiling.
    frequency = np.array([[0.0], [1.0], [2.0]], dtype=np.float64)
    v_mid = 1.0 / (radius / np.sqrt(2.0))  # gives exactly 1.0 THz unclamped
    velocity = np.array(
        [[[0.0, 0.0, 0.0]], [[v_mid, 0.0, 0.0]], [[1e5, 0.0, 0.0]]],
        dtype=np.float64,
    )
    for scale in (1.0, 0.5):
        sigma_thz = aha.calculate_broadening_tdep(
            velocity, frequency, cell_inv, n_k_points, smearing_prefactor=scale
        )
        expected_thz = np.array([[0.25 * scale], [1.0 * scale], [4.0 * scale]])
        np.testing.assert_allclose(sigma_thz, expected_thz, rtol=1e-13, atol=0.0)

        # Exact equivalence with cumulant F2's rad/s call (scaled by 1e12 s/ps).
        omega_rad_s = 2.0 * np.pi * frequency * 1e12
        default_rad_s = aha.calculate_default_smearing_per_band(omega_rad_s)
        sigma_rad_s = aha.calculate_adaptive_sigma_tdep(
            radius, velocity * 1e12, default_rad_s, scale=scale
        )
        np.testing.assert_allclose(
            2.0 * np.pi * sigma_thz * 1e12, sigma_rad_s, rtol=1e-13, atol=0.0
        )


def test_broadening_tdep_dirac_delta_crystal_seam():
    """TDEP BTE sigma passes through combine_sigma_triplet_tdep and calculate_dirac_delta_crystal once."""
    import torch

    a = 5.43
    cell_inv = np.eye(3, dtype=np.float64) / a
    n_k_points = 8
    n_modes = 1
    frequency = np.linspace(1.0, 8.0, n_k_points, dtype=np.float64).reshape(n_k_points, n_modes)
    omega = 2.0 * np.pi * frequency
    radius = aha.calculate_bz_cell_radius(cell_inv, n_k_points)
    # Pick unclamped velocities giving ~1 THz per mode.
    v_mag = 1.0 / (radius / np.sqrt(2.0))
    velocity = np.zeros((n_k_points, n_modes, 3), dtype=np.float64)
    velocity[:, 0, 0] = v_mag * np.linspace(0.6, 1.4, n_k_points)

    sigma_mode_thz = aha.calculate_broadening_tdep(
        velocity, frequency, cell_inv, n_k_points, smearing_prefactor=1.0
    )
    index_k = 4
    index_kpp_np = (index_k - np.arange(n_k_points, dtype=np.int32)) % n_k_points
    index_kpp_full = torch.tensor(index_kpp_np, dtype=torch.long)
    sigma_triplet_thz = aha.combine_sigma_triplet_tdep(
        torch.tensor(sigma_mode_thz, dtype=torch.float64), index_k, 0, index_kpp_full
    )

    physical_mode = np.ones((n_k_points, n_modes), dtype=bool)
    sparse_phase = aha.calculate_dirac_delta_crystal(
        omega=omega,
        physical_mode=physical_mode,
        sigma_tf=sigma_triplet_thz,
        broadening_shape="gauss",
        index_kpp_full=index_kpp_full,
        index_k=index_k,
        mu=0,
        is_plus=0,
        n_k_points=n_k_points,
        n_modes=n_modes,
    )
    assert sparse_phase is not None
    # Direct rad/ps TDEP triplet sigma without any 2pi round-trip.
    default_rad_ps = aha.calculate_default_smearing_per_band(omega)
    sigma_mode_rad_ps = aha.calculate_adaptive_sigma_tdep(radius, velocity, default_rad_ps, scale=1.0)
    all_sig_rad_ps = np.sqrt(
        sigma_mode_rad_ps[index_k, 0] ** 2
        + sigma_mode_rad_ps[:, 0] ** 2
        + sigma_mode_rad_ps[index_kpp_np, 0] ** 2
    )
    all_delta_omega = omega[index_k, 0] - omega[:, 0] - omega[index_kpp_np, 0]
    expected_kp = np.flatnonzero(np.abs(all_delta_omega) < 2.0 * all_sig_rad_ps)
    assert 0 < expected_kp.size < n_k_points

    idx_np = sparse_phase.indices.numpy()
    np.testing.assert_array_equal(idx_np[:, 0], expected_kp)
    np.testing.assert_array_equal(idx_np[:, 1], index_kpp_np[expected_kp])

    expected_delta = np.asarray(
        aha.gaussian_delta(all_delta_omega[expected_kp], all_sig_rad_ps[expected_kp]),
        dtype=np.float64,
    )
    np.testing.assert_allclose(sparse_phase.values.numpy(), expected_delta, rtol=1e-13, atol=0.0)


def test_tdep_cache_paths_isolate_kernels_cleanly(si_forceconstants, tmp_path):
    """Adaptive TDEP uses clean kern_tdep paths across Phonons, Conductivity, and resume paths."""
    from kaldo.conductivity import Conductivity

    base = str(tmp_path / "cache")
    proj = str(tmp_path / "proj")

    def make_ph(**kwargs):
        return Phonons(
            forceconstants=si_forceconstants,
            kpts=(3, 3, 3),
            temperature=300,
            is_classic=False,
            folder=base,
            storage="formatted",
            projection_output_dir=proj,
            **kwargs,
        )

    ph_sheng = make_ph(broadening_kernel="shengbte")
    ph_tdep = make_ph(broadening_kernel="tdep")
    ph_tdep_sp05 = make_ph(broadening_kernel="tdep", smearing_prefactor=0.5)
    ph_tdep_sp_a = make_ph(broadening_kernel="tdep", smearing_prefactor=1.0000001)
    ph_tdep_sp_b = make_ph(broadening_kernel="tdep", smearing_prefactor=1.0000002)
    ph_tdep_fixed = make_ph(broadening_kernel="tdep", third_bandwidth=0.5, smearing_prefactor=0.5)
    ph_sheng_fixed = make_ph(broadening_kernel="shengbte", third_bandwidth=0.5)
    ph_tdep_zero_tb = make_ph(broadening_kernel="tdep", third_bandwidth=0.0)
    ph_lorentz = make_ph(broadening_shape="lorentz")

    ph_label = (
        "<temperature>/<statistics>/<third_bandwidth>/<broadening_shape>/"
        "<broadening_kernel>/<is_balanced>/<include_isotopes>/<use_q_symmetry>"
    )
    cond_label = (
        "<diffusivity_bandwidth>/<diffusivity_threshold>/<temperature>/"
        "<statistics>/<third_bandwidth>/<broadening_kernel>/"
        "<include_isotopes>/<method>/<length>/<finite_length_method>"
    )

    # Layer 1: Phonons anharmonic storage paths.
    p_sheng = ph_sheng.get_folder_from_label(ph_label)
    p_tdep = ph_tdep.get_folder_from_label(ph_label)
    p_sp05 = ph_tdep_sp05.get_folder_from_label(ph_label)
    p_sp_a = ph_tdep_sp_a.get_folder_from_label(ph_label)
    p_sp_b = ph_tdep_sp_b.get_folder_from_label(ph_label)
    p_tdep_fixed = ph_tdep_fixed.get_folder_from_label(ph_label)
    p_sheng_fixed = ph_sheng_fixed.get_folder_from_label(ph_label)
    p_tdep_zero = ph_tdep_zero_tb.get_folder_from_label(ph_label)

    assert p_sheng == f"{base}/3_3_3/300/quantum"
    assert "kern_" not in p_sheng
    assert p_tdep == p_sheng + "/kern_tdep"
    assert p_sp05 == p_sheng + "/kern_tdep_sp0.5"
    assert p_sp_a != p_sp_b
    assert p_sp_a.endswith("/kern_tdep_sp1.0000001")
    assert p_sp_b.endswith("/kern_tdep_sp1.0000002")
    assert p_tdep_fixed == p_sheng_fixed
    assert "kern_" not in p_tdep_fixed
    assert p_tdep_zero.endswith("/tb_0.0/kern_tdep")

    # Layer 2: Conductivity storage paths (conductivity, mean_free_path, diffusivity).
    c_sheng = Conductivity(phonons=ph_sheng, method="rta", storage="formatted").get_folder_from_label(cond_label)
    c_tdep = Conductivity(phonons=ph_tdep, method="rta", storage="formatted").get_folder_from_label(cond_label)
    c_sp05 = Conductivity(phonons=ph_tdep_sp05, method="rta", storage="formatted").get_folder_from_label(cond_label)
    c_sp_a = Conductivity(phonons=ph_tdep_sp_a, method="rta", storage="formatted").get_folder_from_label(cond_label)
    c_sp_b = Conductivity(phonons=ph_tdep_sp_b, method="rta", storage="formatted").get_folder_from_label(cond_label)
    c_tdep_fixed = Conductivity(
        phonons=ph_tdep_fixed, method="rta", storage="formatted"
    ).get_folder_from_label(cond_label)
    c_sheng_fixed = Conductivity(
        phonons=ph_sheng_fixed, method="rta", storage="formatted"
    ).get_folder_from_label(cond_label)

    assert "kern_" not in c_sheng
    assert c_tdep == c_sheng + "/kern_tdep"
    assert c_sp05 == c_sheng + "/kern_tdep_sp0.5"
    assert c_sp_a != c_sp_b
    assert c_tdep_fixed == c_sheng_fixed
    assert "kern_" not in c_tdep_fixed

    # Layer 3: projection_output_dir resume paths (clean physical segments, no hashes).
    r_sheng = ph_sheng._projection_resume_dir()
    r_tdep = ph_tdep._projection_resume_dir()
    r_sp05 = ph_tdep_sp05._projection_resume_dir()
    r_sp_a = ph_tdep_sp_a._projection_resume_dir()
    r_sp_b = ph_tdep_sp_b._projection_resume_dir()
    r_tdep_fixed = ph_tdep_fixed._projection_resume_dir()
    r_sheng_fixed = ph_sheng_fixed._projection_resume_dir()
    r_lorentz = ph_lorentz._projection_resume_dir()
    r_ws = make_ph(ifc_interpolation="wigner-seitz")._projection_resume_dir()
    r_grid_f = make_ph(grid_type="F")._projection_resume_dir()
    r_fmin = make_ph(min_frequency=0.5)._projection_resume_dir()
    r_fmin_none = make_ph(min_frequency=None)._projection_resume_dir()
    r_fmax = make_ph(max_frequency=12.0)._projection_resume_dir()
    r_mesh_a = Phonons(
        forceconstants=si_forceconstants,
        kpts=(2, 3, 4),
        temperature=300,
        storage="memory",
        projection_output_dir=proj,
    )._projection_resume_dir()
    r_mesh_b = Phonons(
        forceconstants=si_forceconstants,
        kpts=(4, 3, 2),
        temperature=300,
        storage="memory",
        projection_output_dir=proj,
    )._projection_resume_dir()

    assert r_sheng == f"{proj}/3_3_3"
    assert r_tdep == f"{proj}/3_3_3/kern_tdep"
    assert r_sp05 == f"{proj}/3_3_3/kern_tdep_sp0.5"
    assert r_sp_a != r_sp_b
    assert r_tdep_fixed == r_sheng_fixed == f"{proj}/3_3_3/tb_0.5"
    assert r_lorentz == f"{proj}/3_3_3/br_lorentz"
    assert r_ws == f"{proj}/3_3_3/wigner_seitz"
    assert r_grid_f == f"{proj}/3_3_3/grid_F"
    assert r_fmin == f"{proj}/3_3_3/fmin_0.5"
    assert r_fmin_none == f"{proj}/3_3_3/fmin_none"
    assert r_fmax == f"{proj}/3_3_3/fmax_12.0"
    assert r_mesh_a == f"{proj}/2_3_4"
    assert r_mesh_b == f"{proj}/4_3_2"


def test_tdep_disk_cache_isolates_from_shengbte_phonons(si_forceconstants, tmp_path, monkeypatch):
    """Phonons formatted/numpy disk storage keeps adaptive TDEP isolated from ShengBTE."""
    folder = str(tmp_path / "ph_cache")
    ph_probe = Phonons(
        forceconstants=si_forceconstants,
        kpts=(2, 2, 2),
        temperature=300,
        is_classic=False,
        folder=folder,
        storage="formatted",
        broadening_kernel="tdep",
    )
    label = (
        "<temperature>/<statistics>/<third_bandwidth>/<broadening_shape>/"
        "<broadening_kernel>/<is_balanced>/<include_isotopes>/<use_q_symmetry>"
    )
    tdep_dir = ph_probe.get_folder_from_label(label)
    sheng_dir = tdep_dir.replace("/kern_tdep", "")
    assert sheng_dir != tdep_dir

    # Plant poisoned files in the default ShengBTE folder.
    poison_bw = np.full((ph_probe.n_k_points, ph_probe.n_modes), 999.0, dtype=np.float64)
    poison_ps = np.full((ph_probe.n_phonons, 2), 888.0, dtype=np.float64)
    ph_probe._save_property("bandwidth", sheng_dir, poison_bw, format="formatted")
    ph_probe._save_property("_ps_and_gamma", sheng_dir, poison_ps, format="numpy")

    tdep_ps_gamma = np.column_stack(
        [np.full(ph_probe.n_phonons, 1.25), np.full(ph_probe.n_phonons, 0.12)]
    )
    sheng_ps_gamma = np.column_stack(
        [np.full(ph_probe.n_phonons, 2.50), np.full(ph_probe.n_phonons, 0.24)]
    )
    calls = []

    def fake_select(self, is_gamma_tensor_enabled=False):
        calls.append(self.broadening_kernel)
        return tdep_ps_gamma if self.broadening_kernel == "tdep" else sheng_ps_gamma

    monkeypatch.setattr(Phonons, "_select_algorithm_for_phase_space_and_gamma", fake_select)

    # First adaptive TDEP run must miss ShengBTE files and write kern_tdep.
    ph1 = Phonons(
        forceconstants=si_forceconstants,
        kpts=(2, 2, 2),
        temperature=300,
        is_classic=False,
        folder=folder,
        storage="formatted",
        broadening_kernel="tdep",
    )
    bw1 = ph1.bandwidth
    assert calls == ["tdep"]
    np.testing.assert_allclose(bw1, 0.12, rtol=0.0, atol=1e-12)

    # Second fresh adaptive TDEP run must hit kern_tdep without recomputing.
    ph2 = Phonons(
        forceconstants=si_forceconstants,
        kpts=(2, 2, 2),
        temperature=300,
        is_classic=False,
        folder=folder,
        storage="formatted",
        broadening_kernel="tdep",
    )
    bw2 = ph2.bandwidth
    ps2 = ph2.phase_space
    assert calls == ["tdep"]
    np.testing.assert_allclose(bw2, 0.12, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(ps2, 1.25, rtol=0.0, atol=1e-12)

    # Default ShengBTE run on the same folder stays isolated and hits its own files.
    ph_sh = Phonons(
        forceconstants=si_forceconstants,
        kpts=(2, 2, 2),
        temperature=300,
        is_classic=False,
        folder=folder,
        storage="formatted",
        broadening_kernel="shengbte",
    )
    bw_sh = ph_sh.bandwidth
    assert calls == ["tdep"]
    np.testing.assert_allclose(bw_sh, 999.0, rtol=0.0, atol=1e-12)


def test_tdep_disk_cache_misses_legacy_and_hits_current_conductivity(si_forceconstants, tmp_path, monkeypatch):
    """Conductivity storage isolates adaptive TDEP from legacy/default paths for all three properties."""
    from kaldo.conductivity import Conductivity

    folder = str(tmp_path / "cond_cache")
    cond_label = (
        "<diffusivity_bandwidth>/<diffusivity_threshold>/<temperature>/"
        "<statistics>/<third_bandwidth>/<broadening_kernel>/"
        "<include_isotopes>/<method>/<length>/<finite_length_method>"
    )

    def make_ph(kernel):
        return Phonons(
            forceconstants=si_forceconstants,
            kpts=(2, 2, 2),
            temperature=300,
            is_classic=False,
            folder=folder,
            storage="formatted",
            broadening_kernel=kernel,
        )

    ph_sh_probe = make_ph("shengbte")
    c_rta_sh_probe = Conductivity(phonons=ph_sh_probe, method="rta", storage="formatted")
    c_rta_np_probe = Conductivity(phonons=ph_sh_probe, method="rta", storage="numpy")
    c_qhgk_sh_probe = Conductivity(phonons=ph_sh_probe, method="qhgk", storage="formatted")
    legacy_rta_dir = c_rta_sh_probe.get_folder_from_label(cond_label)
    legacy_qhgk_dir = c_qhgk_sh_probe.get_folder_from_label(cond_label)

    # Plant poisoned legacy/ShengBTE files at /rta/300/quantum and /qhgk/300/quantum.
    n_ph = ph_sh_probe.n_phonons
    poison_mfp = np.full((n_ph, 3), 777.0, dtype=np.float64)
    poison_cond = np.full((n_ph, 3, 3), 666.0, dtype=np.float64)
    poison_diff = np.full((ph_sh_probe.n_k_points, ph_sh_probe.n_modes), 555.0, dtype=np.float64)
    c_rta_np_probe._save_property("mean_free_path", legacy_rta_dir, poison_mfp, format="numpy")
    c_rta_sh_probe._save_property("conductivity", legacy_rta_dir, poison_cond, format="formatted")
    c_qhgk_sh_probe._save_property("conductivity", legacy_qhgk_dir, poison_cond, format="formatted")
    c_qhgk_sh_probe._save_property("diffusivity", legacy_qhgk_dir, poison_diff, format="formatted")

    rta_calls = []
    qhgk_calls = []
    expected_mfp = np.full((n_ph, 3), 12.5, dtype=np.float64)
    expected_qhgk_cond = np.full((n_ph, 3, 3), 42.0, dtype=np.float64)
    expected_qhgk_diff = np.full((ph_sh_probe.n_k_points, ph_sh_probe.n_modes), 3.5, dtype=np.float64)

    def fake_mfp_sc(self):
        rta_calls.append(self.phonons.broadening_kernel)
        return expected_mfp.copy()

    def fake_qhgk(self):
        qhgk_calls.append(self.phonons.broadening_kernel)
        return expected_qhgk_cond.copy(), expected_qhgk_diff.copy()

    monkeypatch.setattr(Conductivity, "_calculate_mfp_sc", fake_mfp_sc)
    monkeypatch.setattr(Conductivity, "calculate_conductivity_and_diffusivity_qhgk", fake_qhgk)

    # First adaptive TDEP RTA run misses ShengBTE /rta/300/quantum and writes kern_tdep.
    c_rta_1 = Conductivity(phonons=make_ph("tdep"), method="rta", storage="numpy")
    cond1 = c_rta_1.conductivity
    mfp1 = c_rta_1.mean_free_path
    assert rta_calls == ["tdep"]
    np.testing.assert_allclose(mfp1, expected_mfp, rtol=0.0, atol=1e-12)
    assert not np.allclose(cond1, poison_cond)

    # Second fresh adaptive TDEP RTA run hits kern_tdep without recomputing.
    c_rta_2 = Conductivity(phonons=make_ph("tdep"), method="rta", storage="numpy")
    cond2 = c_rta_2.conductivity
    mfp2 = c_rta_2.mean_free_path
    assert rta_calls == ["tdep"]
    np.testing.assert_allclose(cond2, cond1, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(mfp2, expected_mfp, rtol=0.0, atol=1e-12)

    # Adaptive TDEP formatted conductivity also misses legacy /rta/300/quantum and caches separately.
    c_rta_fmt_1 = Conductivity(phonons=make_ph("tdep"), method="rta", storage="formatted")
    cond_fmt_1 = c_rta_fmt_1.conductivity
    assert rta_calls == ["tdep", "tdep"]
    np.testing.assert_allclose(cond_fmt_1, cond1, rtol=0.0, atol=1e-12)
    c_rta_fmt_2 = Conductivity(phonons=make_ph("tdep"), method="rta", storage="formatted")
    np.testing.assert_allclose(c_rta_fmt_2.conductivity, cond1, rtol=0.0, atol=1e-12)
    assert rta_calls == ["tdep", "tdep"]

    # Adaptive TDEP QHGK misses legacy /qhgk/300/quantum and caches conductivity + diffusivity.
    c_qhgk_1 = Conductivity(phonons=make_ph("tdep"), method="qhgk", storage="formatted")
    qcond1 = c_qhgk_1.conductivity
    qdiff1 = c_qhgk_1.diffusivity
    assert qhgk_calls == ["tdep"]
    np.testing.assert_allclose(qcond1, expected_qhgk_cond, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(qdiff1, expected_qhgk_diff, rtol=0.0, atol=1e-12)

    c_qhgk_2 = Conductivity(phonons=make_ph("tdep"), method="qhgk", storage="formatted")
    qcond2 = c_qhgk_2.conductivity
    qdiff2 = c_qhgk_2.diffusivity
    assert qhgk_calls == ["tdep"]
    np.testing.assert_allclose(qcond2, expected_qhgk_cond, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(qdiff2, expected_qhgk_diff, rtol=0.0, atol=1e-12)

    # Default ShengBTE stays on the preserved /rta/300/quantum path and hits the existing file.
    c_rta_sh = Conductivity(phonons=make_ph("shengbte"), method="rta", storage="formatted")
    np.testing.assert_allclose(c_rta_sh.conductivity, poison_cond, rtol=0.0, atol=1e-12)
    assert rta_calls == ["tdep", "tdep"]


def test_tdep_projection_resume_dir_misses_legacy_and_isolates_kernels(si_forceconstants, tmp_path, monkeypatch):
    """projection_output_dir isolates adaptive TDEP (and prefactors) from legacy/ShengBTE checkpoints."""
    import os
    import kaldo.phonons as phonons_mod

    proj_dir = str(tmp_path / "proj_resume")

    def make_payload(val, n_modes, n_k):
        dense_shape = np.array([n_k * n_modes, n_k * n_modes], dtype=np.int64)
        idx = np.array([[0, 0]], dtype=np.int64)
        vals = np.array([val], dtype=np.float64)
        entry = (idx, vals, dense_shape)
        return [([entry, None], [entry, None]) for _ in range(n_modes)]

    # Plant a poisoned kpt_00000 checkpoint in the legacy/ShengBTE resume directory.
    ph_sh_probe = Phonons(
        forceconstants=si_forceconstants,
        kpts=(2, 2, 2),
        temperature=300,
        is_classic=True,
        storage="memory",
        n_workers=1,
        projection_output_dir=proj_dir,
        broadening_kernel="shengbte",
    )
    legacy_dir = ph_sh_probe._projection_resume_dir()
    os.makedirs(legacy_dir, exist_ok=True)
    phonons_mod._save_kpoint_projection(
        legacy_dir, 0, make_payload(999.0, ph_sh_probe.n_modes, ph_sh_probe.n_k_points)
    )
    open(os.path.join(legacy_dir, "kpt_00000.done"), "w").close()

    worker_calls = []

    def fake_worker(index_k, **kwargs):
        kernel = kwargs["broadening_kernel"]
        worker_calls.append((kernel, index_k))
        val = 1.0 if kernel == "tdep" else 2.0
        return make_payload(val, kwargs["n_modes"], kwargs["n_k_points"])

    monkeypatch.setattr(phonons_mod, "_compute_kpoint_projection", fake_worker)

    # First adaptive TDEP run misses the poisoned legacy kpt_00000 checkpoint.
    ph_tdep_1 = Phonons(
        forceconstants=si_forceconstants,
        kpts=(2, 2, 2),
        temperature=300,
        is_classic=True,
        storage="memory",
        n_workers=1,
        projection_output_dir=proj_dir,
        broadening_kernel="tdep",
    )
    phase_1, _ = ph_tdep_1._project_crystal()
    assert len(worker_calls) == ph_tdep_1.n_k_points
    np.testing.assert_allclose(phase_1[0][0].values.numpy(), [1.0], rtol=0.0, atol=1e-12)

    # Second adaptive TDEP run with same prefactor resumes all k-points without worker calls.
    worker_calls.clear()
    ph_tdep_2 = Phonons(
        forceconstants=si_forceconstants,
        kpts=(2, 2, 2),
        temperature=300,
        is_classic=True,
        storage="memory",
        n_workers=1,
        projection_output_dir=proj_dir,
        broadening_kernel="tdep",
    )
    phase_2, _ = ph_tdep_2._project_crystal()
    assert worker_calls == []
    np.testing.assert_allclose(phase_2[0][0].values.numpy(), [1.0], rtol=0.0, atol=1e-12)

    # Adaptive TDEP with a different smearing_prefactor uses its own resume subdirectory.
    worker_calls.clear()
    ph_tdep_sp05 = Phonons(
        forceconstants=si_forceconstants,
        kpts=(2, 2, 2),
        temperature=300,
        is_classic=True,
        storage="memory",
        n_workers=1,
        projection_output_dir=proj_dir,
        broadening_kernel="tdep",
        smearing_prefactor=0.5,
    )
    ph_tdep_sp05._project_crystal()
    assert len(worker_calls) == ph_tdep_sp05.n_k_points

    # Default ShengBTE keeps using the preserved parent directory and resumes kpt_00000.
    worker_calls.clear()
    ph_sh = Phonons(
        forceconstants=si_forceconstants,
        kpts=(2, 2, 2),
        temperature=300,
        is_classic=True,
        storage="memory",
        n_workers=1,
        projection_output_dir=proj_dir,
        broadening_kernel="shengbte",
    )
    phase_sh, _ = ph_sh._project_crystal()
    assert len(worker_calls) == ph_sh.n_k_points - 1
    np.testing.assert_allclose(phase_sh[0][0].values.numpy(), [999.0], rtol=0.0, atol=1e-12)
