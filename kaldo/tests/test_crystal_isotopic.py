"""
Unit and regression test for the kaldo package.
"""

# Import package, test suite, and other packages as needed
from kaldo.forceconstants import ForceConstants
import numpy as np
from kaldo.phonons import Phonons
from kaldo.conductivity import Conductivity
import pytest


@pytest.fixture(scope="session")
def phonons():
    print("Preparing phonons object.")
    forceconstants = ForceConstants.from_folder(folder="kaldo/tests/si-crystal", supercell=[3, 3, 3], format="eskm")
    phonons = Phonons(
        forceconstants=forceconstants,
        kpts=[5, 5, 5],
        is_classic=False,
        temperature=300,
        include_isotopes=True,
        third_bandwidth=0.5,  # fixed: gauge-invariant regression config (#290)
        storage="memory",
    )
    return phonons


def test_qhgk_conductivity(phonons):
    cond = Conductivity(phonons=phonons, method="qhgk", storage="memory",
                        diffusivity_bandwidth=1.0).conductivity.sum(axis=0)
    cond = np.abs(np.mean(cond.diagonal()))
    np.testing.assert_allclose(cond, 2.993298, rtol=5e-3, atol=0.0)


def test_rta_conductivity(phonons):
    cond = np.abs(
        np.mean(Conductivity(phonons=phonons, method="rta", storage="memory").conductivity.sum(axis=0).diagonal())
    )
    np.testing.assert_allclose(cond, 187.558456, rtol=5e-3, atol=0.0)


def test_isotopic_bandwidth_amorphous_returns_zeros():
    """include_isotopes=True on an amorphous system returns zero array with shape (n_k_points, n_modes)."""
    fc = ForceConstants.from_folder(folder="kaldo/tests/si-amorphous", format="eskm", only_second=True)
    ph = Phonons(
        forceconstants=fc,
        temperature=300,
        include_isotopes=True,
        storage="memory",
    )
    iso_bw = ph.isotopic_bandwidth
    assert iso_bw.shape == (ph.n_k_points, ph.n_modes)
    np.testing.assert_array_equal(iso_bw, 0.0)


def test_isotopic_bandwidth_rejects_invalid_broadening_shape():
    """Unknown broadening_shape raises ValueError instead of crashing with UnboundLocalError."""
    fc = ForceConstants.from_folder(
        folder="kaldo/tests/si-crystal", supercell=[3, 3, 3], format="eskm", only_second=True
    )
    ph = Phonons(
        forceconstants=fc,
        kpts=[2, 2, 2],
        temperature=300,
        include_isotopes=True,
        third_bandwidth=0.5,
        broadening_shape="invalid_shape",
        g_factor=np.array([1e-4, 1e-4]),
        storage="memory",
    )
    with pytest.raises(ValueError, match="broadening_shape"):
        _ = ph.isotopic_bandwidth


def test_isotopic_bandwidth_disk_cache_isolates_broadening_shape(tmp_path):
    """Reusing one folder across broadening_shape='gauss' and 'lorentz' does not reload stale isotopic_bandwidth."""
    fc = ForceConstants.from_folder(
        folder="kaldo/tests/si-crystal", supercell=[3, 3, 3], format="eskm", only_second=True
    )
    shared = str(tmp_path / "iso_shared")
    g_fac = np.array([1e-4, 1e-4])
    ph_gauss = Phonons(
        forceconstants=fc,
        kpts=[2, 2, 2],
        temperature=300,
        include_isotopes=True,
        third_bandwidth=0.5,
        broadening_shape="gauss",
        g_factor=g_fac,
        folder=shared,
        storage="formatted",
    )
    ph_lorentz = Phonons(
        forceconstants=fc,
        kpts=[2, 2, 2],
        temperature=300,
        include_isotopes=True,
        third_bandwidth=0.5,
        broadening_shape="lorentz",
        g_factor=g_fac,
        folder=shared,
        storage="formatted",
    )
    ph_lorentz_fresh = Phonons(
        forceconstants=fc,
        kpts=[2, 2, 2],
        temperature=300,
        include_isotopes=True,
        third_bandwidth=0.5,
        broadening_shape="lorentz",
        g_factor=g_fac,
        folder=str(tmp_path / "iso_fresh"),
        storage="formatted",
    )
    bw_gauss = ph_gauss.isotopic_bandwidth
    bw_lorentz = ph_lorentz.isotopic_bandwidth
    bw_lorentz_fresh = ph_lorentz_fresh.isotopic_bandwidth
    assert ph_gauss.get_folder_from_label("<third_bandwidth>/<broadening_shape>") == f"{shared}/2_2_2/tb_0.5"
    assert (
        ph_lorentz.get_folder_from_label("<third_bandwidth>/<broadening_shape>")
        == f"{shared}/2_2_2/tb_0.5/br_lorentz"
    )
    np.testing.assert_allclose(bw_lorentz, bw_lorentz_fresh, rtol=1e-12, atol=0.0)
    assert not np.allclose(bw_lorentz, bw_gauss)


def test_isotopic_calculate_base_sigma_sum_of_squares_no_nodal_plane():
    """calculate_base_sigma sums squared projections along columns cellinv[:, j] / N_j (#368)."""
    from kaldo.controllers.isotopic import calculate_base_sigma

    # Non-symmetric skewed cell so row vs column convention of cell_inv is strictly tested.
    cell = np.array([[2.5, 0.4, 0.0], [0.0, 3.0, 0.6], [0.3, 0.0, 4.0]], dtype=np.float64)
    cell_inv = np.linalg.inv(cell)
    k_size = np.array([4, 5, 6], dtype=np.float64)
    b_steps = [cell_inv[:, j] / k_size[j] for j in range(3)]
    diag_step = b_steps[0] + b_steps[1] + b_steps[2]

    # Pick a velocity strictly perpendicular to diag_step (collapsed to 0 under the old bug)
    # plus a generic velocity vector.
    v_perp = np.cross(diag_step, np.array([1.0, 0.0, 0.0]))
    v_perp = v_perp / np.linalg.norm(v_perp) * 50.0
    v_gen = np.array([12.0, -7.0, 23.0])
    vel = np.array([[v_perp, v_gen]])

    got = calculate_base_sigma(vel, cell_inv, k_size)
    expected = np.array(
        [[np.sqrt(sum(np.dot(v, dk) ** 2 for dk in b_steps) / 6.0) for v in (v_perp, v_gen)]]
    )
    np.testing.assert_allclose(got, expected, rtol=1e-13, atol=0.0)
    assert got[0, 0] > 0.5


def test_isotopic_bandwidth_tdep_kernel_cubic_isotropy_and_cache_isolation(tmp_path):
    """broadening_kernel='tdep' gives cubic-isotropic isotopic_bandwidth, honors smearing_prefactor, and isolates cache (#368)."""
    from kaldo.controllers.anharmonic import calculate_broadening_tdep
    from kaldo.controllers.dirac_kernel import gaussian_delta

    fc = ForceConstants.from_folder(
        folder="kaldo/tests/si-crystal", supercell=[3, 3, 3], format="eskm", only_second=True
    )
    shared = str(tmp_path / "iso_kern_shared")
    g_fac = np.array([1e-4, 1e-4])

    ph_sb = Phonons(
        forceconstants=fc,
        kpts=[3, 3, 3],
        temperature=300,
        include_isotopes=True,
        broadening_kernel="shengbte",
        g_factor=g_fac,
        folder=shared,
        storage="formatted",
    )
    ph_td = Phonons(
        forceconstants=fc,
        kpts=[3, 3, 3],
        temperature=300,
        include_isotopes=True,
        broadening_kernel="tdep",
        g_factor=g_fac,
        folder=shared,
        storage="formatted",
    )
    ph_td_fresh = Phonons(
        forceconstants=fc,
        kpts=[3, 3, 3],
        temperature=300,
        include_isotopes=True,
        broadening_kernel="tdep",
        g_factor=g_fac,
        folder=str(tmp_path / "iso_kern_fresh"),
        storage="formatted",
    )
    ph_td_sp = Phonons(
        forceconstants=fc,
        kpts=[3, 3, 3],
        temperature=300,
        include_isotopes=True,
        broadening_kernel="tdep",
        smearing_prefactor=2.0,
        g_factor=g_fac,
        folder=shared,
        storage="formatted",
    )

    lbl = "<third_bandwidth>/<broadening_shape>/<broadening_kernel>"
    assert ph_sb.get_folder_from_label(lbl) == f"{shared}/3_3_3"
    assert ph_td.get_folder_from_label(lbl) == f"{shared}/3_3_3/kern_tdep"
    assert ph_td_sp.get_folder_from_label(lbl) == f"{shared}/3_3_3/kern_tdep_sp2.0"

    bw_sb = ph_sb.isotopic_bandwidth
    bw_td = ph_td.isotopic_bandwidth
    bw_td_fresh = ph_td_fresh.isotopic_bandwidth
    bw_td_sp = ph_td_sp.isotopic_bandwidth
    np.testing.assert_allclose(bw_td, bw_td_fresh, rtol=1e-12, atol=0.0)
    assert not np.allclose(bw_td, bw_sb)
    assert not np.allclose(bw_td_sp, bw_td)

    # Across the four cubic-equivalent <111> star points, both the non-degenerate LA mode (2)
    # and the degenerate TA pair mean (0, 1) must be cubic-isotropic under broadening_kernel='tdep'.
    q_pts = ph_td._reciprocal_grid.fractional_points
    star_iks = [
        ik
        for ik, q in enumerate(q_pts)
        if any(np.allclose(q, t) for t in ([1 / 3, 0, 0], [0, 1 / 3, 0], [0, 0, 1 / 3], [1 / 3, 1 / 3, 1 / 3]))
    ]
    assert len(star_iks) == 4
    star_la = [float(bw_td[ik, 2]) for ik in star_iks]
    star_ta_mean = [float(np.mean(bw_td[ik, :2])) for ik in star_iks]
    assert np.mean(star_la) > 0.0 and np.mean(star_ta_mean) > 0.0
    assert np.ptp(star_la) / np.mean(star_la) < 1e-6
    assert np.ptp(star_ta_mean) / np.mean(star_ta_mean) < 1e-6

    # Quantitative Tamura check with smearing_prefactor=2.0 on both a degenerate TA mode (0)
    # and a non-degenerate LA mode (2), confirming exact TDEP width units (2*pi*sigma),
    # velocity_norm forwarding, and no extra refine_sigma clamping.
    sig_ref = calculate_broadening_tdep(
        ph_td_sp.velocity,
        ph_td_sp.frequency,
        ph_td_sp.forceconstants.cell_inv,
        ph_td_sp.n_k_points,
        smearing_prefactor=2.0,
        velocity_norm=ph_td_sp._velocity_rms(),
    )
    omegas = ph_td_sp.omega
    phys = ph_td_sp.physical_mode.reshape((ph_td_sp.n_k_points, ph_td_sp.n_modes))
    evecs = ph_td_sp.eigenvectors.reshape((ph_td_sp.n_k_points, ph_td_sp.n_atoms, 3, ph_td_sp.n_modes))
    ik_ref = star_iks[0]
    for mu_ref in (0, 2):
        sigma = sig_ref[ik_ref, mu_ref]
        delta_w = np.abs(omegas - omegas[ik_ref, mu_ref])
        cond = (delta_w < 3 * 2 * np.pi * sigma) & phys
        ev_cond = np.transpose(evecs, (0, 3, 1, 2))[cond]
        ov = np.abs(np.einsum("nix,ix->ni", ev_cond, np.conj(evecs[ik_ref, :, :, mu_ref]))) ** 2
        g_mode = np.einsum("ni,i->n", ov, g_fac)
        expected_bw = (np.pi / 2.0) * np.sum(
            (omegas[cond] ** 2) * gaussian_delta(delta_w[cond], 2 * np.pi * sigma) * g_mode / ph_td_sp.n_k_points
        )
        np.testing.assert_allclose(bw_td_sp[ik_ref, mu_ref], expected_bw, rtol=1e-12, atol=0.0)

    # A 1x1x1 crystalline mesh has zero inter-q spacing, yielding zero TDEP widths -> must raise ValueError.
    ph_1x1x1 = Phonons(
        forceconstants=fc,
        kpts=[1, 1, 1],
        temperature=300,
        include_isotopes=True,
        broadening_kernel="tdep",
        g_factor=g_fac,
        storage="memory",
    )
    with pytest.raises(ValueError, match="nonpositive widths"):
        _ = ph_1x1x1.isotopic_bandwidth
