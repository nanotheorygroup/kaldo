"""Regression tests for U(d)-invariant degenerate velocity blocks, TDEP broadening, and BTE conductivity (#331)."""

import numpy as np
import pytest

import kaldo.controllers.anharmonic as aha
from kaldo.conductivity import (
    Conductivity,
    _average_scattering_matrix_degenerate,
    _degenerate_bte_block,
    calculate_conductivity_per_mode,
    mfp_matthiessen,
)
from kaldo.forceconstants import ForceConstants
from kaldo.observables.harmonic_with_q import HarmonicWithQ, degenerate_groups
from kaldo.phonons import Phonons


@pytest.fixture(scope="module")
def si_fc():
    return ForceConstants.from_folder(
        folder="kaldo/tests/si-crystal",
        supercell=[3, 3, 3],
        format="eskm",
    )


def _random_unitary(d, rng):
    z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    q, r = np.linalg.qr(z)
    phase = np.diag(r)
    phase = phase / np.where(np.abs(phase) > 0, np.abs(phase), 1.0)
    return q * phase[np.newaxis, :]


def _make_rotated_eigensystem_fn(orig_fn, seed=2026):
    """Wrap HarmonicWithQ.calculate_eigensystem to apply a random U(d) on every degenerate subspace."""
    rng = np.random.default_rng(seed)
    unitaries = {}

    def wrapped(self, only_eigenvals):
        esystem = orig_fn(self, only_eigenvals)
        if only_eigenvals:
            return esystem
        arr = np.array(esystem, dtype=np.complex128, copy=True)
        evals = arr[0].real
        freq = np.abs(evals) ** 0.5 * np.sign(evals) / (2.0 * np.pi)
        q_key = tuple(np.round(self.q_point, 12))
        evects = arr[1:].astype(np.complex128, copy=True)
        for group in degenerate_groups(freq):
            d_g = group.stop - group.start
            if d_g <= 1:
                continue
            key = (q_key, group.start, group.stop)
            if key not in unitaries:
                unitaries[key] = _random_unitary(d_g, rng)
            evects[:, group] = evects[:, group] @ unitaries[key]
        arr[1:] = evects
        return arr

    return wrapped


def _block_traces(deg_blocks):
    """Extract U(d)-invariant ``(Tr(V)/d, Tr(V_a V_b)/d)`` for each degenerate block."""
    out = {}
    for ik, group, v_block in deg_blocks:
        d_g = group.stop - group.start
        vm = np.einsum("amm->a", v_block).real / d_g
        vo = np.einsum("amn,bnm->ab", v_block, v_block).real / d_g
        out[(ik, group.start, group.stop)] = (vm, vo)
    return out


def _rta_cond_factor(v_block, gamma_g, length):
    mfp_rta, _, m_tilde, traceless_rta = _degenerate_bte_block(v_block, gamma_g, length)
    prod = np.zeros((3, 3), dtype=np.float64)
    np.multiply(
        m_tilde,
        mfp_rta[np.newaxis, :],
        out=prod,
        where=(m_tilde != 0.0) & (mfp_rta[np.newaxis, :] != 0.0),
    )
    return mfp_rta, prod + traceless_rta


def test_degenerate_bte_and_tdep_unitary_invariance_and_sc_inverse_parity(si_fc, monkeypatch):
    """Random U(d) rotations leave TDEP sigma and RTA/SC/inverse conductivity invariant, with exact SC==inverse."""
    kwargs = dict(
        forceconstants=si_fc,
        kpts=[3, 3, 3],
        is_classic=False,
        temperature=300,
        broadening_kernel="tdep",
        storage="memory",
    )
    ph_ref = Phonons(**kwargs)
    traces_ref = _block_traces(ph_ref._degenerate_velocity_blocks)
    v_rms_ref = ph_ref._velocity_rms()
    sigma_ref = aha.calculate_broadening_tdep(
        ph_ref.velocity,
        ph_ref.frequency,
        ph_ref.forceconstants.cell_inv,
        ph_ref.n_k_points,
        smearing_prefactor=ph_ref.smearing_prefactor,
        velocity_norm=v_rms_ref,
    )
    k_rta_ref = Conductivity(phonons=ph_ref, method="rta", storage="memory").conductivity.sum(axis=0)
    k_inv_ref = Conductivity(phonons=ph_ref, method="inverse", storage="memory").conductivity.sum(axis=0)
    k_sc_ref = Conductivity(
        phonons=ph_ref, method="sc", n_iterations=200, tolerance=1e-12, storage="memory"
    ).conductivity.sum(axis=0)
    k_rta_ms_ref = Conductivity(
        phonons=ph_ref, method="rta", length=(1000, 0, 0), finite_length_method="ms", storage="memory"
    ).conductivity.sum(axis=0)
    k_inv_ms_ref = Conductivity(
        phonons=ph_ref, method="inverse", length=(1000, 0, 0), finite_length_method="ms", storage="memory"
    ).conductivity.sum(axis=0)
    k_sc_ms_ref = Conductivity(
        phonons=ph_ref,
        method="sc",
        n_iterations=200,
        tolerance=1e-12,
        length=(1000, 0, 0),
        finite_length_method="ms",
        storage="memory",
    ).conductivity.sum(axis=0)
    k_bal_ref = Conductivity(
        phonons=ph_ref, method="inverse", length=(1000, 0, 0), finite_length_method="ballistic", storage="memory"
    ).conductivity.sum(axis=0)

    # Converged SC must match direct inverse solve on both bulk and finite-length ms.
    np.testing.assert_allclose(k_sc_ref, k_inv_ref, rtol=1e-9, atol=1e-8)
    np.testing.assert_allclose(k_sc_ms_ref, k_inv_ms_ref, rtol=1e-9, atol=1e-8)

    monkeypatch.setattr(
        HarmonicWithQ,
        "calculate_eigensystem",
        _make_rotated_eigensystem_fn(HarmonicWithQ.calculate_eigensystem),
    )

    ph_rot = Phonons(**kwargs)
    traces_rot = _block_traces(ph_rot._degenerate_velocity_blocks)
    v_rms_rot = ph_rot._velocity_rms()
    sigma_rot = aha.calculate_broadening_tdep(
        ph_rot.velocity,
        ph_rot.frequency,
        ph_rot.forceconstants.cell_inv,
        ph_rot.n_k_points,
        smearing_prefactor=ph_rot.smearing_prefactor,
        velocity_norm=v_rms_rot,
    )
    k_rta_rot = Conductivity(phonons=ph_rot, method="rta", storage="memory").conductivity.sum(axis=0)
    k_inv_rot = Conductivity(phonons=ph_rot, method="inverse", storage="memory").conductivity.sum(axis=0)
    k_sc_rot = Conductivity(
        phonons=ph_rot, method="sc", n_iterations=200, tolerance=1e-12, storage="memory"
    ).conductivity.sum(axis=0)
    k_rta_ms_rot = Conductivity(
        phonons=ph_rot, method="rta", length=(1000, 0, 0), finite_length_method="ms", storage="memory"
    ).conductivity.sum(axis=0)
    k_inv_ms_rot = Conductivity(
        phonons=ph_rot, method="inverse", length=(1000, 0, 0), finite_length_method="ms", storage="memory"
    ).conductivity.sum(axis=0)
    k_sc_ms_rot = Conductivity(
        phonons=ph_rot,
        method="sc",
        n_iterations=200,
        tolerance=1e-12,
        length=(1000, 0, 0),
        finite_length_method="ms",
        storage="memory",
    ).conductivity.sum(axis=0)
    k_bal_rot = Conductivity(
        phonons=ph_rot, method="inverse", length=(1000, 0, 0), finite_length_method="ballistic", storage="memory"
    ).conductivity.sum(axis=0)

    assert np.max(np.abs(ph_rot.velocity - ph_ref.velocity)) > 1.0
    assert traces_rot.keys() == traces_ref.keys()
    for key in traces_ref:
        np.testing.assert_allclose(traces_rot[key][0], traces_ref[key][0], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(traces_rot[key][1], traces_ref[key][1], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(v_rms_rot, v_rms_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sigma_rot, sigma_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(k_rta_rot, k_rta_ref, rtol=1e-10, atol=1e-9)
    np.testing.assert_allclose(k_inv_rot, k_inv_ref, rtol=1e-10, atol=1e-9)
    np.testing.assert_allclose(k_sc_rot, k_sc_ref, rtol=1e-10, atol=1e-9)
    np.testing.assert_allclose(k_rta_ms_rot, k_rta_ms_ref, rtol=1e-10, atol=1e-9)
    np.testing.assert_allclose(k_inv_ms_rot, k_inv_ms_ref, rtol=1e-10, atol=1e-9)
    np.testing.assert_allclose(k_sc_ms_rot, k_sc_ms_ref, rtol=1e-10, atol=1e-9)
    np.testing.assert_allclose(k_bal_rot, k_bal_ref, rtol=1e-12, atol=1e-12)


def test_degenerate_bte_ms_schur_complement_and_singular_blocks():
    """Schur-complement finite-length BTE matches exact commuting mode-by-mode solve and stays U(d)-invariant."""
    v_block = np.zeros((3, 2, 2), dtype=np.complex128)
    v_block[0] = np.diag([1.0, 3.0])
    gamma_g = 1.0
    length = (2.0, 0, 0)

    # Exact RTA sum over the doublet: 1/(1 + 2*1/2) + 9/(1 + 2*3/2) = 0.5 + 2.25 = 2.75.
    mfp_diag, cond_diag = _rta_cond_factor(v_block, gamma_g, length)
    np.testing.assert_allclose(2.0 * cond_diag[0, 0], 2.75, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(2.0 * mfp_diag[0], 1.0 / 2.0 + 3.0 / 4.0, rtol=1e-14, atol=1e-14)

    # Exact 3-mode BTE with commuting doublet [0, 1] + singleton [2] and block-constant scattering-in P S P.
    s_raw = np.array(
        [
            [-0.1, -0.2, -0.3],
            [-0.15, -0.05, -0.1],
            [-0.25, -0.35, -0.1],
        ],
        dtype=np.float64,
    )
    s_proj = _average_scattering_matrix_degenerate(s_raw.copy(), [(0, 2)])
    v_exact = np.array([1.0, 3.0, 2.0])
    rates_exact = np.array([1.0 + 2 * 1.0 / 2.0, 1.0 + 2 * 3.0 / 2.0, 1.5 + 2 * 2.0 / 2.0])
    lam_exact = np.linalg.solve(np.diag(rates_exact) + s_proj, v_exact)
    kappa_exact = float(np.dot(v_exact, lam_exact))

    # Schur-complement solve after rotating the doublet by a random U(2).
    u = _random_unitary(2, np.random.default_rng(7))
    v_rot = np.einsum("ij,ajk,kl->ail", u.conj().T, v_block, u)
    mfp_rot0, tau_eff, m_tilde, traceless_rta = _degenerate_bte_block(v_rot, gamma_g, length)
    tau_schur = np.array([tau_eff[0], tau_eff[0], 1.0 / rates_exact[2]])
    rhs_schur = np.array([mfp_rot0[0], mfp_rot0[0], v_exact[2] / rates_exact[2]])
    lam_schur = np.linalg.solve(np.eye(3) + tau_schur[:, np.newaxis] * s_proj, rhs_schur)
    kappa_schur = (
        2.0 * (m_tilde[0, 0] * lam_schur[0] + traceless_rta[0, 0])
        + v_exact[2] * lam_schur[2]
    )
    np.testing.assert_allclose(lam_schur[0], np.mean(lam_exact[:2]), rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(kappa_schur, kappa_exact, rtol=1e-14, atol=1e-14)

    # Random U(2) rotation leaves RTA block invariants unchanged to machine precision.
    mfp_rot, cond_rot = _rta_cond_factor(v_rot, gamma_g, length)
    np.testing.assert_allclose(mfp_rot, mfp_diag, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(cond_rot, cond_diag, rtol=1e-14, atol=1e-14)

    # Singular zero-linewidth block stays U(2)-invariant despite ~1e-17 eigenvalue roundoff.
    v_sing = np.zeros((3, 2, 2), dtype=np.complex128)
    v_sing[0] = np.diag([0.0, 1.0])
    v_sing[1] = np.diag([1.0, 0.0])
    mfp_s, cond_s = _rta_cond_factor(v_sing, 0.0, (2.0, 2.0, 2.0))
    v_sing_rot = np.einsum("ij,ajk,kl->ail", u.conj().T, v_sing, u)
    mfp_sr, cond_sr = _rta_cond_factor(v_sing_rot, 0.0, (2.0, 2.0, 2.0))
    np.testing.assert_allclose(mfp_sr, mfp_s, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(cond_sr, cond_s, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(cond_sr[0, 1], 0.0, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(2.0 * cond_sr[0, 0], 1.0, rtol=1e-13, atol=1e-13)

    # Per-axis Frobenius scaling keeps anisotropic bulk zero-linewidth invariant and preserves small velocities.
    v_aniso = np.zeros((3, 2, 2), dtype=np.complex128)
    v_aniso[0] = np.diag([100.0, 0.0])
    v_aniso[1] = np.diag([6e-5, 6e-5])
    v_aniso_rot = np.einsum("ij,ajk,kl->ail", u.conj().T, v_aniso, u)
    _, cond_a = _rta_cond_factor(v_aniso, 0.0, None)
    _, cond_ar = _rta_cond_factor(v_aniso_rot, 0.0, None)
    assert np.isinf(cond_a[1, 1]) and np.isinf(cond_ar[1, 1])

    v_small = np.zeros((3, 2, 2), dtype=np.complex128)
    v_small[0] = np.diag([1e-13, 1e-13])
    mfp_small, _ = _rta_cond_factor(v_small, 0.0, (2.0, 0, 0))
    np.testing.assert_allclose(mfp_small[0], 1.0, rtol=1e-13, atol=0.0)


def test_partially_masked_group_zero_linewidth_and_sc_zero_edge_cases(si_fc):
    """Partially masked groups stay diagonal, zero linewidth has no NaNs, and SC-zero equals RTA."""
    ph = Phonons(
        forceconstants=si_fc,
        kpts=[2, 2, 2],
        is_classic=False,
        temperature=300,
        storage="memory",
    )
    deg_blocks = [
        (ik, grp, blk)
        for ik, grp, blk in ph._degenerate_velocity_blocks
        if np.all(ph.physical_mode[ik, grp])
    ]
    assert deg_blocks, "Expected at least one physical degenerate group in Si 2x2x2"
    ik, group, _ = deg_blocks[0]

    # Mask only one mode of the degenerate group so it is partially selected.
    phys = ph.physical_mode.copy()
    phys[ik, group] = False
    phys[ik, group.start] = True
    ph._lazy__physical_mode = phys
    bw = np.full((ph.n_k_points, ph.n_modes), 2.0, dtype=np.float64)
    ph._lazy__bandwidth = bw

    cond = Conductivity(phonons=ph, method="rta", storage="memory").conductivity
    cond_2d = cond.reshape((ph.n_k_points, ph.n_modes, 3, 3))
    volume = np.abs(np.linalg.det(ph.atoms.cell))
    v_keep = ph.velocity[ik, group.start]
    c_keep = ph.heat_capacity[ik, group.start]
    expected_keep = (c_keep * np.outer(v_keep, v_keep) / 2.0) * 1e22 / (volume * ph.n_k_points)
    np.testing.assert_allclose(cond_2d[ik, group.start], expected_keep, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(cond_2d[ik, group.start + 1:group.stop], 0.0, rtol=0.0, atol=0.0)

    # Scalar zero-linewidth modes with v=(1,0,0) produce no NaNs for bulk or finite lengths.
    v_scalar = np.array([[1.0, 0.0, 0.0]])
    g_zero = np.array([0.0])
    p_one = np.array([True])
    with np.errstate(divide="ignore", invalid="ignore"):
        mfp_bulk = mfp_matthiessen(g_zero, v_scalar, None, p_one)
        cond_bulk = calculate_conductivity_per_mode(np.array([1.0]), v_scalar, mfp_bulk, p_one, 1)
    assert np.isinf(mfp_bulk[0, 0]) and not np.any(np.isnan(mfp_bulk))
    assert np.isinf(cond_bulk[0, 0, 0]) and not np.any(np.isnan(cond_bulk))
    mfp_ms = mfp_matthiessen(g_zero, v_scalar, (2.0, 2.0, 2.0), p_one)
    cond_ms = calculate_conductivity_per_mode(np.array([1.0]), v_scalar, mfp_ms, p_one, 1)
    np.testing.assert_allclose(mfp_ms, [[1.0, 0.0, 0.0]], rtol=0.0, atol=1e-15)
    assert not np.any(np.isnan(cond_ms))

    # Zero linewidth on a crystal non-degenerate mode with nonzero velocity stays ±inf without NaNs
    # across RTA, inverse, and SC (without contaminating coupled finite modes).
    ph_zero = Phonons(
        forceconstants=si_fc,
        kpts=[3, 3, 3],
        is_classic=False,
        temperature=300,
        third_bandwidth=0.5,
        storage="memory",
    )
    deg_mask = np.zeros((ph_zero.n_k_points, ph_zero.n_modes), dtype=bool)
    for d_ik, d_grp, _ in ph_zero._degenerate_velocity_blocks:
        deg_mask[d_ik, d_grp] = True
    nondeg = (~deg_mask) & ph_zero.physical_mode & (np.abs(ph_zero.velocity[:, :, 0]) > 1.0)
    assert np.any(nondeg)
    idx_k, idx_m = np.argwhere(nondeg)[0]
    flat_z = idx_k * ph_zero.n_modes + idx_m
    zero_bw = 2.0 * ph_zero.bandwidth
    zero_bw[idx_k, idx_m] = 0.0
    ph_zero._lazy__bandwidth = zero_bw
    ps_gamma = ph_zero._ps_gamma_and_gamma_tensor.copy()
    ps_gamma[flat_z, 2:] = 0.0
    ps_gamma[:, 2 + flat_z] = 0.0
    ph_zero._lazy___ps_gamma_and_gamma_tensor = ps_gamma
    c_zero_rta = Conductivity(phonons=ph_zero, method="rta", storage="memory")
    c_zero_inv = Conductivity(phonons=ph_zero, method="inverse", storage="memory")
    c_zero_sc = Conductivity(
        phonons=ph_zero, method="sc", n_iterations=100, tolerance=1e-10, storage="memory"
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        mfp_inv_z = c_zero_inv.mean_free_path
        mfp_sc_z = c_zero_sc.mean_free_path
        cond_zero = c_zero_rta.conductivity
    c_mode = cond_zero.reshape((ph_zero.n_k_points, ph_zero.n_modes, 3, 3))[idx_k, idx_m]
    assert np.isinf(c_mode[0, 0]) and not np.any(np.isnan(c_mode))
    other = ph_zero.physical_mode.reshape(-1).copy()
    other[flat_z] = False
    for mfp_z in (mfp_inv_z, mfp_sc_z):
        assert not np.any(np.isnan(mfp_z))
        assert np.isinf(mfp_z[flat_z, 0])
        assert np.sign(mfp_z[flat_z, 0]) == np.sign(ph_zero.velocity[idx_k, idx_m, 0])
        assert np.all(np.isfinite(mfp_z[other]))
    np.testing.assert_allclose(mfp_sc_z[other], mfp_inv_z[other], rtol=1e-7, atol=1e-7)

    # SC with n_iterations=0 matches RTA identically (both bulk and finite-length ms).
    ph_sc0 = Phonons(
        forceconstants=si_fc,
        kpts=[2, 2, 2],
        is_classic=False,
        temperature=300,
        storage="memory",
    )
    ph_sc0._lazy__bandwidth = np.ones((ph_sc0.n_k_points, ph_sc0.n_modes), dtype=np.float64)
    c_rta = Conductivity(phonons=ph_sc0, method="rta", storage="memory")
    c_sc0 = Conductivity(phonons=ph_sc0, method="sc", n_iterations=0, storage="memory")
    np.testing.assert_allclose(c_sc0.mean_free_path, c_rta.mean_free_path, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(c_sc0.conductivity, c_rta.conductivity, rtol=1e-13, atol=1e-13)

    # Singular rank-1 bounded zero-linewidth physical block runs cleanly through RTA, SC (>0 iter), and inverse.
    ph_sing = Phonons(
        forceconstants=si_fc,
        kpts=[2, 2, 2],
        is_classic=False,
        temperature=300,
        storage="memory",
    )
    phys_blocks = [
        (ik, grp, blk)
        for ik, grp, blk in ph_sing._degenerate_velocity_blocks
        if np.all(ph_sing.physical_mode[ik, grp])
    ]
    assert phys_blocks, "Expected at least one physical degenerate group"
    ik_s, grp_s, _ = phys_blocks[0]
    assert np.all(ph_sing.physical_mode[ik_s, grp_s])
    d_s = grp_s.stop - grp_s.start
    rank1 = np.full((d_s, d_s), 1.0 / d_s, dtype=np.complex128)
    v_rank1 = np.broadcast_to(rank1, (3, d_s, d_s)).copy()
    ph_sing._deg_blocks_cache = (ph_sing.get_folder_from_label(""), [(ik_s, grp_s, v_rank1)])
    bw_s = np.ones((ph_sing.n_k_points, ph_sing.n_modes), dtype=np.float64)
    bw_s[ik_s, grp_s] = 0.0
    ph_sing._lazy__bandwidth = bw_s
    ph_sing._lazy___ps_gamma_and_gamma_tensor = np.zeros(
        (ph_sing.n_phonons, 2 + ph_sing.n_phonons), dtype=np.float64
    )
    kw_s = dict(phonons=ph_sing, length=(2.0, 2.0, 2.0), finite_length_method="ms", storage="memory")
    c_rta_s = Conductivity(method="rta", **kw_s)
    c_inv_s = Conductivity(method="inverse", **kw_s)
    c_sc_s = Conductivity(method="sc", n_iterations=5, **kw_s)
    mfp_s_block = c_inv_s.mean_free_path.reshape((ph_sing.n_k_points, ph_sing.n_modes, 3))[ik_s, grp_s]
    np.testing.assert_allclose(mfp_s_block, 1.0 / d_s, rtol=1e-13, atol=1e-13)
    cond_s_block = c_inv_s.conductivity.reshape((ph_sing.n_k_points, ph_sing.n_modes, 3, 3))[ik_s, grp_s]
    expected_block_sum = ph_sing.heat_capacity[ik_s, grp_s.start] * 1e22 / (volume * ph_sing.n_k_points)
    np.testing.assert_allclose(cond_s_block.sum(axis=0), expected_block_sum, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(c_inv_s.mean_free_path, c_rta_s.mean_free_path, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(c_sc_s.mean_free_path, c_rta_s.mean_free_path, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(c_inv_s.conductivity, c_rta_s.conductivity, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(c_sc_s.conductivity, c_rta_s.conductivity, rtol=1e-13, atol=1e-13)
    assert not np.any(np.isnan(c_inv_s.conductivity))
    assert not np.any(np.isnan(c_sc_s.conductivity))


def test_tdep_broadening_averages_clamped_baseline_on_degenerate_group():
    """Bands meeting at a degeneracy share identical clamped TDEP sigma when velocity_norm is supplied."""
    freq = np.array(
        [
            [5.0, 5.0],
            [5.1, 8.0],
            [5.2, 11.0],
        ],
        dtype=np.float64,
    )
    velocity = np.zeros((3, 2, 3), dtype=np.float64)
    velocity_norm = np.zeros((3, 2), dtype=np.float64)
    cell_inv = np.eye(3) / 5.43

    sigma = aha.calculate_broadening_tdep(
        velocity, freq, cell_inv, n_k_points=3, velocity_norm=velocity_norm
    )
    np.testing.assert_allclose(sigma[0, 0], sigma[0, 1], rtol=1e-14, atol=1e-14)
    assert sigma[1, 1] > sigma[1, 0]


def test_si_cubic_bte_isotropy_and_qhgk_agreement(si_fc):
    """Cubic Si bulk RTA, SC, and inverse conductivities are strictly isotropic, with RTA matching QHGK."""
    ph = Phonons(
        forceconstants=si_fc,
        kpts=[4, 4, 4],
        is_classic=False,
        temperature=300,
        third_bandwidth=0.5,
        storage="memory",
    )
    kappa_rta = Conductivity(phonons=ph, method="rta", storage="memory").conductivity.sum(axis=0)
    kappa_qhgk = Conductivity(phonons=ph, method="qhgk", storage="memory").conductivity.sum(axis=0)
    kappa_inv = Conductivity(phonons=ph, method="inverse", storage="memory").conductivity.sum(axis=0)
    kappa_sc = Conductivity(
        phonons=ph, method="sc", n_iterations=200, tolerance=1e-12, storage="memory"
    ).conductivity.sum(axis=0)

    for kappa in (kappa_rta, kappa_inv, kappa_sc):
        diag = np.diag(kappa)
        mean_diag = float(np.mean(diag))
        off_diag = kappa - np.diag(diag)
        assert np.ptp(diag) / mean_diag < 1e-6
        assert np.max(np.abs(off_diag)) / mean_diag < 1e-6

    np.testing.assert_allclose(kappa_rta, kappa_qhgk, rtol=5e-3, atol=0.05)
    np.testing.assert_allclose(kappa_sc, kappa_inv, rtol=1e-9, atol=1e-8)


def test_si_tdep_bte_isotropy(si_fc):
    """TDEP adaptive broadening + trace RTA and inverse BTE preserve cubic isotropy on Si."""
    ph = Phonons(
        forceconstants=si_fc,
        kpts=[4, 4, 4],
        is_classic=False,
        temperature=300,
        broadening_kernel="tdep",
        storage="memory",
    )
    for method in ("rta", "inverse"):
        kappa = Conductivity(phonons=ph, method=method, storage="memory").conductivity.sum(axis=0)
        diag = np.diag(kappa)
        mean_diag = float(np.mean(diag))
        off_diag = kappa - np.diag(diag)
        assert np.ptp(diag) / mean_diag < 1e-5
        assert np.max(np.abs(off_diag)) / mean_diag < 1e-5


def test_mgo_nac_rta_isotropy_and_single_pass_nac(monkeypatch):
    """Polar MgO NAC RTA is cubic-isotropic and evaluates NAC DMs once per q-point."""
    fc = ForceConstants.from_folder(
        folder="kaldo/tests/mgo",
        supercell=[5, 5, 5],
        format="qe-d3q",
        only_second=True,
    )
    ph = Phonons(
        forceconstants=fc,
        kpts=[4, 4, 4],
        is_classic=False,
        temperature=300,
        is_nac=True,
        storage="memory",
    )

    dm_calls = 0
    orig_dm = HarmonicWithQ._calculate_nac_dynamical_matrices_for_qs

    def counted_dm(self, *args, **kwargs):
        nonlocal dm_calls
        dm_calls += 1
        return orig_dm(self, *args, **kwargs)

    monkeypatch.setattr(HarmonicWithQ, "_calculate_nac_dynamical_matrices_for_qs", counted_dm)

    ph._degenerate_velocity_blocks
    ph.velocity
    assert dm_calls == ph.n_k_points

    ph._lazy__bandwidth = np.ones((ph.n_k_points, ph.n_modes), dtype=np.float64)
    kappa = Conductivity(phonons=ph, method="rta", storage="memory").conductivity.sum(axis=0)
    diag = np.diag(kappa)
    mean_diag = float(np.mean(diag))
    off_diag = kappa - np.diag(diag)
    assert np.ptp(diag) / mean_diag < 1e-6
    assert np.max(np.abs(off_diag)) / mean_diag < 1e-6


def test_gan_wurtzite_sticking_plane_symmetry():
    """Wurtzite GaN recovers off-diagonal c-axis velocity weight at q_z = 1/2 and 6mm isotropy."""
    fc = ForceConstants.from_folder(
        folder="kaldo/tests/gan",
        supercell=[5, 5, 5],
        format="qe-d3q",
        only_second=True,
    )
    ph = Phonons(
        forceconstants=fc,
        kpts=[4, 4, 4],
        is_classic=False,
        temperature=300,
        storage="memory",
    )
    ph._lazy__bandwidth = np.ones((ph.n_k_points, ph.n_modes), dtype=np.float64)
    kappa = Conductivity(phonons=ph, method="rta", storage="memory").conductivity.sum(axis=0)

    assert abs(kappa[0, 0] - kappa[1, 1]) / kappa[0, 0] < 1e-6
    off_diag = kappa - np.diag(np.diag(kappa))
    assert np.max(np.abs(off_diag)) / kappa[0, 0] < 1e-6

    vel = ph.velocity.reshape((-1, 3))
    cv = ph.heat_capacity.reshape(-1)
    phys = ph.physical_mode.reshape(-1)
    volume = np.abs(np.linalg.det(ph.atoms.cell))
    naive_zz = np.sum(cv[phys] * vel[phys, 2] ** 2) * 1e22 / (volume * ph.n_k_points)
    assert kappa[2, 2] > 1.2 * naive_zz


@pytest.mark.parametrize("storage", ["formatted", "numpy", "hdf5"])
def test_cold_disk_reload_matches_warm_bte_and_tdep(si_fc, tmp_path, storage):
    """A fresh Phonons reloading velocity from disk reproduces identical blocks, TDEP sigma, RTA, and inverse."""
    folder = str(tmp_path / f"reload_{storage}")
    kwargs = dict(
        forceconstants=si_fc,
        kpts=[3, 3, 3],
        is_classic=False,
        temperature=300,
        third_bandwidth=0.5,
        folder=folder,
        storage=storage,
    )
    ph_warm = Phonons(**kwargs)
    traces_warm = _block_traces(ph_warm._degenerate_velocity_blocks)
    v_rms_warm = ph_warm._velocity_rms()
    sigma_warm = aha.calculate_broadening_tdep(
        ph_warm.velocity,
        ph_warm.frequency,
        ph_warm.forceconstants.cell_inv,
        ph_warm.n_k_points,
        velocity_norm=v_rms_warm,
    )
    kappa_rta_warm = Conductivity(phonons=ph_warm, method="rta", storage="memory").conductivity.sum(axis=0)
    kappa_inv_warm = Conductivity(phonons=ph_warm, method="inverse", storage="memory").conductivity.sum(axis=0)

    ph_cold = Phonons(**kwargs)
    traces_cold = _block_traces(ph_cold._degenerate_velocity_blocks)
    v_rms_cold = ph_cold._velocity_rms()
    sigma_cold = aha.calculate_broadening_tdep(
        ph_cold.velocity,
        ph_cold.frequency,
        ph_cold.forceconstants.cell_inv,
        ph_cold.n_k_points,
        velocity_norm=v_rms_cold,
    )
    kappa_rta_cold = Conductivity(phonons=ph_cold, method="rta", storage="memory").conductivity.sum(axis=0)
    kappa_inv_cold = Conductivity(phonons=ph_cold, method="inverse", storage="memory").conductivity.sum(axis=0)

    assert traces_cold.keys() == traces_warm.keys()
    for key in traces_warm:
        np.testing.assert_allclose(traces_cold[key][0], traces_warm[key][0], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(traces_cold[key][1], traces_warm[key][1], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(v_rms_cold, v_rms_warm, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sigma_cold, sigma_warm, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(kappa_rta_cold, kappa_rta_warm, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(kappa_inv_cold, kappa_inv_warm, rtol=1e-12, atol=1e-12)

    if storage == "numpy":
        # Mutating a physical setting (ifc_interpolation) on a disk-backed instance
        # must recompute velocity and degenerate blocks under the new path, not reuse stale ones.
        gan_fc = ForceConstants.from_folder(
            folder="kaldo/tests/gan-vasp",
            supercell=[4, 4, 2],
            format="vasp-sheng",
            only_second=True,
        )
        ph_mut = Phonons(
            forceconstants=gan_fc,
            kpts=[2, 2, 4],
            is_classic=False,
            temperature=300,
            ifc_interpolation="auto",
            folder=str(tmp_path / "mut_interp"),
            storage="numpy",
        )
        vel_auto = ph_mut.velocity.copy()
        traces_auto = _block_traces(ph_mut._degenerate_velocity_blocks)

        ph_mut.ifc_interpolation = "periodic"
        vel_per_mut = ph_mut.velocity.copy()
        traces_per_mut = _block_traces(ph_mut._degenerate_velocity_blocks)

        ph_per_fresh = Phonons(
            forceconstants=gan_fc,
            kpts=[2, 2, 4],
            is_classic=False,
            temperature=300,
            ifc_interpolation="periodic",
            folder=str(tmp_path / "fresh_periodic"),
            storage="numpy",
        )
        vel_per_fresh = ph_per_fresh.velocity
        traces_per_fresh = _block_traces(ph_per_fresh._degenerate_velocity_blocks)

        assert np.max(np.abs(vel_auto - vel_per_fresh)) > 1e-2
        np.testing.assert_allclose(vel_per_mut, vel_per_fresh, rtol=1e-12, atol=1e-12)
        assert traces_per_mut.keys() == traces_per_fresh.keys()
        for key in traces_per_fresh:
            np.testing.assert_allclose(
                traces_per_mut[key][1], traces_per_fresh[key][1], rtol=1e-12, atol=1e-12
            )
        assert any(
            np.max(np.abs(traces_auto[k][1] - traces_per_fresh[k][1])) > 1e-2
            for k in traces_per_fresh
            if k in traces_auto
        )


def test_bandwidth_does_not_alias_anharmonic_bandwidth(si_fc):
    """Reading Phonons.bandwidth with include_isotopes=True does not mutate anharmonic_bandwidth."""
    ph = Phonons(
        forceconstants=si_fc,
        kpts=[2, 2, 2],
        is_classic=False,
        temperature=300,
        third_bandwidth=0.5,
        include_isotopes=True,
        storage="memory",
    )
    anh_before = ph.anharmonic_bandwidth.copy()
    bw = ph.bandwidth
    anh_after = ph.anharmonic_bandwidth
    np.testing.assert_array_equal(anh_after, anh_before)
    np.testing.assert_allclose(bw, anh_before + ph.isotopic_bandwidth, rtol=1e-14, atol=1e-14)
