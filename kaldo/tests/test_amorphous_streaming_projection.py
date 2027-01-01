"""Behavioral and parity tests for streaming amorphous three-phonon projection."""

import os
from types import SimpleNamespace

import numpy as np
import pytest
import sparse
import torch
from ase import Atoms

import kaldo.controllers.anharmonic as aha
from kaldo.controllers.amorphous_projection import (
    _build_j_chunks,
    stream_amorphous_ps_and_gamma,
)
from kaldo.forceconstants import ForceConstants
from kaldo.observables.harmonic_with_q_temp import CLASSICAL_HBAR_SCALE
from kaldo.observables.secondorder import SecondOrder
from kaldo.observables.thirdorder import ThirdOrder
from kaldo.phonons import Phonons
from kaldo.storable import LAZY_PREFIX


def _make_synthetic_amorphous_fc(seed: int = 7, n_atoms: int = 8) -> ForceConstants:
    """Build a small valid periodic amorphous ForceConstants fixture."""
    rng = np.random.default_rng(seed)
    n_modes = 3 * n_atoms
    cell = np.diag([6.0, 6.0, 6.0])
    positions = rng.uniform(0.5, 5.5, size=(n_atoms, 3))
    atoms = Atoms(
        symbols=["Si"] * n_atoms,
        positions=positions,
        cell=cell,
        pbc=[True, True, True],
    )

    # Symmetric positive-semidefinite dynamical/IFC2 matrix with 3 acoustic zero modes.
    rand_m = rng.normal(size=(n_modes, n_modes))
    ifc2_mat = rand_m.T @ rand_m + 0.5 * np.eye(n_modes)
    # Project out uniform translations so 3 acoustic modes sit near zero.
    trans = np.zeros((n_modes, 3))
    for alpha in range(3):
        trans[alpha::3, alpha] = 1.0 / np.sqrt(n_atoms)
    proj = np.eye(n_modes) - trans @ trans.T
    ifc2_mat = proj @ ifc2_mat @ proj
    ifc2 = ifc2_mat.reshape((n_atoms, 3, 1, n_atoms, 3))

    # Sparse symmetric-ish IFC3 with realistic sparsity (~20% of entries).
    nnz = max(60, n_modes * n_modes)
    i_idx = rng.integers(0, n_modes, size=nnz)
    j_idx = rng.integers(0, n_modes, size=nnz)
    k_idx = rng.integers(0, n_modes, size=nnz)
    vals = rng.normal(scale=0.1, size=nnz)
    ifc3 = sparse.COO(
        np.vstack([i_idx, j_idx, k_idx]),
        vals,
        shape=(n_modes, n_modes, n_modes),
        has_duplicates=True,
    )

    second = SecondOrder.from_supercell(
        atoms=atoms, supercell=(1, 1, 1), grid_type="C", value=ifc2, folder="."
    )
    third = ThirdOrder.from_supercell(
        atoms=atoms, supercell=(1, 1, 1), grid_type="C", value=ifc3, folder="."
    )
    return ForceConstants(
        atoms=atoms,
        supercell=(1, 1, 1),
        third_supercell=(1, 1, 1),
        second_order=second,
        third_order=third,
        folder=".",
    )


@pytest.mark.parametrize("broadening_shape", ["gauss", "lorentz", "triangle"])
@pytest.mark.parametrize("is_balanced", [False, True])
@pytest.mark.parametrize("is_classic", [False, True])
def test_streaming_matches_legacy_projection_all_modes(
    broadening_shape, is_balanced, is_classic
):
    """Streaming matches legacy _project_amorphous + calculate_ps_and_gamma to machine precision."""
    fc = _make_synthetic_amorphous_fc(seed=11, n_atoms=8)
    ph = Phonons(
        forceconstants=fc,
        is_classic=is_classic,
        temperature=300,
        third_bandwidth=0.25,
        broadening_shape=broadening_shape,
        is_balanced=is_balanced,
        storage="memory",
    )

    # Compute legacy reference explicitly via _project_amorphous.
    ph.n_k_points = 1
    ph.n_phonons = ph.n_modes
    sparse_phase, sparse_potential = ph._project_amorphous()
    hbar_factor = CLASSICAL_HBAR_SCALE if is_classic else 1
    expected = aha.calculate_ps_and_gamma(
        sparse_phase,
        sparse_potential,
        ph.population.flatten(),
        is_balanced,
        ph.n_phonons,
        True,
        is_gamma_tensor_enabled=True,
        hbar_factor=hbar_factor,
    )

    # Fresh Phonons routes through stream_amorphous_ps_and_gamma without materializing sparse tensors.
    ph_stream = Phonons(
        forceconstants=fc,
        is_classic=is_classic,
        temperature=300,
        third_bandwidth=0.25,
        broadening_shape=broadening_shape,
        is_balanced=is_balanced,
        storage="memory",
    )
    actual_scalar = ph_stream._ps_and_gamma
    actual_tensor = ph_stream._ps_gamma_and_gamma_tensor

    np.testing.assert_allclose(actual_scalar, expected[:, :2], rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(actual_tensor, expected, rtol=1e-11, atol=1e-12)
    assert not hasattr(ph_stream, LAZY_PREFIX + "_sparse_phase_and_potential")


def test_streaming_unsorted_and_nonpositive_modes_preserve_index_order():
    """Shuffled frequencies and nonpositive/NaN modes map back accurately in scalar and tensor outputs."""
    rng = np.random.default_rng(19)
    n_atoms = 6
    n_modes = 3 * n_atoms

    evect = rng.normal(scale=0.3, size=(n_modes, n_modes))
    omega = rng.uniform(2.0, 25.0, size=n_modes)
    omega[4] = -1.5
    omega[9] = 0.0
    omega[13] = np.nan
    phys = np.ones(n_modes, dtype=bool)
    phys[2] = False
    valid_w = phys & np.isfinite(omega) & (omega > 0)
    safe_w = np.where(valid_w, omega, 1.0)
    pop = np.where(valid_w, 1.0 / np.expm1(safe_w / 15.0), 0.0)

    # Sparse IFC3 in rank-8 layout with multiple translations (n_t = 2) to test translation folding.
    n_t = 2
    nnz = 400
    coords = np.vstack([
        rng.integers(0, n_atoms, size=nnz),
        rng.integers(0, 3, size=nnz),
        rng.integers(0, n_t, size=nnz),
        rng.integers(0, n_atoms, size=nnz),
        rng.integers(0, 3, size=nnz),
        rng.integers(0, n_t, size=nnz),
        rng.integers(0, n_atoms, size=nnz),
        rng.integers(0, 3, size=nnz),
    ])
    vals = rng.normal(scale=0.1, size=nnz)
    rank8_coo = sparse.COO(
        coords,
        vals,
        shape=(n_atoms, 3, n_t, n_atoms, 3, n_t, n_atoms, 3),
        has_duplicates=True,
    )
    atoms = Atoms(symbols=["Si"] * n_atoms, positions=np.zeros((n_atoms, 3)), cell=np.eye(3) * 5.0, pbc=True)
    third_rank8 = ThirdOrder.from_supercell(atoms, (2, 1, 1), "C", value=rank8_coo, folder=".")
    third_flat = ThirdOrder.from_supercell(
        atoms,
        (2, 1, 1),
        "C",
        value=rank8_coo.reshape((n_modes, n_t * n_modes, n_t * n_modes)),
        folder=".",
    )
    third_dense = SimpleNamespace(gamma_contracted_value=lambda: third_rank8.gamma_contracted_value().todense())

    out_rank8 = stream_amorphous_ps_and_gamma(
        third=third_rank8,
        eigenvectors=evect,
        omega=omega,
        physical_mode=phys,
        population=pop,
        sigma=0.3,
        broadening_shape="gauss",
        is_balanced=False,
        is_gamma_tensor_enabled=True,
    )
    out_flat = stream_amorphous_ps_and_gamma(
        third=third_flat,
        eigenvectors=evect,
        omega=omega,
        physical_mode=phys,
        population=pop,
        sigma=0.3,
        broadening_shape="gauss",
        is_balanced=False,
        is_gamma_tensor_enabled=True,
    )
    out_dense = stream_amorphous_ps_and_gamma(
        third=third_dense,
        eigenvectors=evect,
        omega=omega,
        physical_mode=phys,
        population=pop,
        sigma=0.3,
        broadening_shape="gauss",
        is_balanced=False,
        is_gamma_tensor_enabled=True,
    )

    np.testing.assert_allclose(out_rank8, out_flat, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(out_rank8, out_dense, rtol=1e-12, atol=1e-13)

    # Compare against permuting inputs into sorted order and un-permuting the output.
    perm = rng.permutation(n_modes)
    out_perm = stream_amorphous_ps_and_gamma(
        third=third_rank8,
        eigenvectors=evect[:, perm],
        omega=omega[perm],
        physical_mode=phys[perm],
        population=pop[perm],
        sigma=0.3,
        broadening_shape="gauss",
        is_balanced=False,
        is_gamma_tensor_enabled=True,
    )
    inv_perm = np.argsort(perm)
    np.testing.assert_allclose(out_perm[inv_perm, :2], out_rank8[:, :2], rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(
        out_perm[inv_perm][:, 2 + inv_perm], out_rank8[:, 2:], rtol=1e-12, atol=1e-13
    )

    # Inactive/nonpositive rows and columns must be identically zero.
    for bad in (2, 4, 9, 13):
        assert np.all(out_rank8[bad] == 0.0)
        assert np.all(out_rank8[:, 2 + bad] == 0.0)


def test_streaming_reuses_cached_sparse_projection_when_present(tmp_path, monkeypatch):
    """Default runs stream without writing sparse files; existing disk/memory caches load once."""
    fc = _make_synthetic_amorphous_fc(seed=23, n_atoms=6)
    folder = str(tmp_path / "run")
    sparse_label = "<third_bandwidth>/<broadening_shape>/<broadening_kernel>/<use_q_symmetry>"

    # 1. Default streaming run must NOT create _sparse_phase_and_potential files or memory cache.
    ph_stream = Phonons(
        forceconstants=fc,
        is_classic=False,
        temperature=300,
        third_bandwidth=0.25,
        broadening_shape="gauss",
        storage="numpy",
        folder=folder,
    )
    bw_stream = ph_stream.bandwidth
    sparse_dir = ph_stream.get_folder_from_label(sparse_label)
    mu_list_file = os.path.join(sparse_dir, "_sparse_phase_and_potential_mu_list.npy")
    assert not os.path.exists(mu_list_file)
    assert not hasattr(ph_stream, LAZY_PREFIX + "_sparse_phase_and_potential")

    # 2. Explicit sparse_phase access materializes and saves _sparse_phase_and_potential on disk.
    _ = ph_stream.sparse_phase
    assert os.path.isfile(mu_list_file)

    # 3. A fresh Phonons at a new temperature reloads the disk cache ONCE (not 3x) and skips streaming.
    ph_disk = Phonons(
        forceconstants=fc,
        is_classic=False,
        temperature=350,
        third_bandwidth=0.25,
        broadening_shape="gauss",
        storage="numpy",
        folder=folder,
    )
    load_calls = []
    orig_load = ph_disk._load_property

    def counting_load(prop_name, f, format="formatted"):
        if prop_name == "_sparse_phase_and_potential":
            load_calls.append(prop_name)
        return orig_load(prop_name, f, format)

    monkeypatch.setattr(ph_disk, "_load_property", counting_load)
    monkeypatch.setattr(
        "kaldo.phonons.stream_amorphous_ps_and_gamma",
        lambda *a, **kw: pytest.fail("streaming should not run when disk cache exists"),
    )
    bw_disk_350 = ph_disk.bandwidth
    assert len(load_calls) == 1
    assert not hasattr(ph_disk, LAZY_PREFIX + "_sparse_phase_and_potential")

    # Compare 350 K disk-cache bandwidth against a fresh streaming run at 350 K.
    ph_stream_350 = Phonons(
        forceconstants=fc,
        is_classic=False,
        temperature=350,
        third_bandwidth=0.25,
        broadening_shape="gauss",
        storage="memory",
    )
    # Restore streaming for the comparison instance.
    monkeypatch.undo()
    np.testing.assert_allclose(bw_disk_350, ph_stream_350.bandwidth, rtol=1e-11, atol=1e-12)

    # 4. In-memory cache reuse also skips streaming and matches.
    ph_mem = Phonons(
        forceconstants=fc,
        is_classic=False,
        temperature=300,
        third_bandwidth=0.25,
        broadening_shape="gauss",
        storage="memory",
    )
    _ = ph_mem.sparse_phase
    assert hasattr(ph_mem, LAZY_PREFIX + "_sparse_phase_and_potential")
    np.testing.assert_allclose(ph_mem.bandwidth, bw_stream, rtol=1e-11, atol=1e-12)


def test_streaming_edge_cases_and_validation():
    """Empty IFC3 preserves phase space, skewed degrees cap padding, and sigma validation is uniform."""
    fc = _make_synthetic_amorphous_fc(seed=29, n_atoms=6)
    n_modes = 3 * len(fc.atoms)
    empty_coo = sparse.COO(
        np.empty((3, 0), dtype=np.int64), np.empty(0), shape=(n_modes, n_modes, n_modes)
    )
    fc_empty = ForceConstants(
        atoms=fc.atoms,
        supercell=(1, 1, 1),
        third_supercell=(1, 1, 1),
        second_order=fc.second,
        third_order=ThirdOrder.from_supercell(
            atoms=fc.atoms, supercell=(1, 1, 1), grid_type="C", value=empty_coo, folder="."
        ),
        folder=".",
    )
    ph_empty_stream = Phonons(
        forceconstants=fc_empty,
        is_classic=False,
        temperature=300,
        third_bandwidth=0.25,
        broadening_shape="gauss",
        storage="memory",
    )
    ph_empty_legacy = Phonons(
        forceconstants=fc_empty,
        is_classic=False,
        temperature=300,
        third_bandwidth=0.25,
        broadening_shape="gauss",
        storage="memory",
    )
    _ = ph_empty_legacy.sparse_phase
    assert float(ph_empty_legacy.phase_space.sum()) > 0.0
    np.testing.assert_allclose(
        ph_empty_stream.phase_space, ph_empty_legacy.phase_space, rtol=1e-12, atol=1e-13
    )
    assert np.all(ph_empty_stream.bandwidth == 0.0)
    assert np.all(ph_empty_stream._ps_gamma_and_gamma_tensor[:, 1:] == 0.0)

    # All-inactive modes return zeros.
    third_empty = SimpleNamespace(gamma_contracted_value=lambda: empty_coo)
    evect = np.eye(n_modes)
    omega = np.linspace(1.0, float(n_modes), n_modes)
    phys = np.ones(n_modes, dtype=bool)
    pop = np.ones(n_modes)
    out_inactive = stream_amorphous_ps_and_gamma(
        third=third_empty,
        eigenvectors=evect,
        omega=omega,
        physical_mode=np.zeros(n_modes, dtype=bool),
        population=pop,
        sigma=0.2,
        broadening_shape="gauss",
        is_balanced=False,
    )
    assert np.all(out_inactive == 0.0)

    # 1-element positive array streams identically to scalar; invalid bandwidths fail consistently
    # whether accessing bandwidth (streaming) or sparse_phase (legacy).
    ph_arr_ok = Phonons(
        forceconstants=fc,
        is_classic=False,
        temperature=300,
        third_bandwidth=np.array([0.25]),
        broadening_shape="gauss",
        storage="memory",
    )
    ph_scalar_ok = Phonons(
        forceconstants=fc,
        is_classic=False,
        temperature=300,
        third_bandwidth=0.25,
        broadening_shape="gauss",
        storage="memory",
    )
    np.testing.assert_allclose(ph_arr_ok.bandwidth, ph_scalar_ok.bandwidth, rtol=1e-12, atol=1e-13)
    assert not hasattr(ph_arr_ok, LAZY_PREFIX + "_sparse_phase_and_potential")

    for bad_sigma in (None, 0.0, -0.1, np.nan, np.inf, True, np.array([-0.1]), np.array([0.1, 0.2])):
        ph_bad = Phonons(
            forceconstants=fc,
            is_classic=False,
            temperature=300,
            third_bandwidth=bad_sigma,
            broadening_shape="gauss",
            storage="memory",
        )
        with pytest.raises(ValueError, match="third_bandwidth"):
            _ = ph_bad.bandwidth
        with pytest.raises(ValueError, match="third_bandwidth"):
            _ = ph_bad.sparse_phase

    with pytest.raises(ValueError, match="not implemented"):
        stream_amorphous_ps_and_gamma(
            third=third_empty, eigenvectors=evect, omega=omega, physical_mode=phys,
            population=pop, sigma=0.2, broadening_shape="invalid", is_balanced=False,
        )

    # Skewed degree distributions must strictly respect the <=2x padding cap.
    for counts in (
        np.where(np.arange(6000) % 128 == 0, 6000, 47).astype(np.int64),
        np.where(np.arange(6144) % 128 == 0, 32, 1).astype(np.int64),
    ):
        j_ptr = np.concatenate([[0], np.cumsum(counts)])
        chunks = _build_j_chunks(j_ptr, counts.size, torch.device("cpu"))
        total_pairs = int(j_ptr[-1])
        total_padded = sum(cn * md for _, _, cn, md, _, _, _ in chunks)
        assert total_padded <= 2 * total_pairs


def test_si_amorphous_streaming_matches_legacy_end_to_end():
    """Real 216-atom si-amorphous bandwidth & phase_space match legacy _project_amorphous."""
    fc = ForceConstants.from_folder("kaldo/tests/si-amorphous", supercell=[1, 1, 1], format="eskm")
    ph_stream = Phonons(
        forceconstants=fc,
        is_classic=False,
        temperature=300,
        third_bandwidth=0.05 / 4.135,
        broadening_shape="gauss",
        storage="memory",
    )
    bw_stream = ph_stream.bandwidth
    ps_stream = ph_stream.phase_space
    assert not hasattr(ph_stream, LAZY_PREFIX + "_sparse_phase_and_potential")

    ph_legacy = Phonons(
        forceconstants=fc,
        is_classic=False,
        temperature=300,
        third_bandwidth=0.05 / 4.135,
        broadening_shape="gauss",
        storage="memory",
    )
    _ = ph_legacy.sparse_phase
    np.testing.assert_allclose(bw_stream, ph_legacy.bandwidth, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(ps_stream, ph_legacy.phase_space, rtol=1e-11, atol=1e-12)
