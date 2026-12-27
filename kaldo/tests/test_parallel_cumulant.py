"""Parallel F1/F2 over IBZ q1 vs the serial path.

n_workers=2 must match n_workers=1. Flattened IFC tables are attached
via SharedMemory (not pickled nested quartet/triplet lists).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from kaldo.forceconstants import ForceConstants
from kaldo.cumulant import F1_from_fc, F2_from_fc
from kaldo.cumulant.thermodynamics import _harmonic_thermo

NE_IFC = Path(__file__).parent / "cumulant_fixtures" / "LJ" / "Neon_14K_4UC"
THERMO_MESH = (5, 5, 5)
SUPERCELL = (4, 4, 4)
REF_T_K = 14.0


def _have_ne_fixture():
    return (NE_IFC / "infile.forceconstant").exists() and \
           (NE_IFC / "infile.ucposcar").exists()


@pytest.mark.parametrize("mesh", [(3, 3, 3), (4, 4, 2)])
def test_cumulant_ibz_matches_phonons(mesh):
    """Preserve C-order indices, time reversal and orbit sizes on a polar cell."""
    from ase.build import bulk
    from kaldo.cumulant.free_energy import _q1_sampling
    from kaldo.phonons import _get_ir_kgrid_data

    atoms = bulk("GaN", "wurtzite", a=3.19, c=5.19)
    expected, _, reps, _ = _get_ir_kgrid_data(atoms, list(mesh), grid_type="C")
    points, weights, mapping = _q1_sampling(atoms, mesh, True)
    np.testing.assert_array_equal(mapping, expected)
    np.testing.assert_array_equal(points, reps)
    assert weights == {i: np.count_nonzero(expected == i) for i in reps}


def test_cumulants_skip_rotation_tables(ne_fc, monkeypatch):
    """F2 uses symmetry for adaptive widths even when q1 runs over the full mesh."""
    import kaldo.phonons

    def unexpected_rotation_tables(*args, **kwargs):
        raise AssertionError("Cumulants only need the IBZ map")

    monkeypatch.setattr(kaldo.phonons, "_get_ir_kgrid_data", unexpected_rotation_tables)
    args = dict(fc=ne_fc, masses_amu=ne_fc.atoms.get_masses(), kmesh=(3, 3, 3), T_K=REF_T_K)
    for evaluator in (F1_from_fc, F2_from_fc):
        reduced = evaluator(**args, use_q_symmetry=True)
        full = evaluator(**args, use_q_symmetry=False)
        for key in reduced:
            np.testing.assert_allclose(reduced[key], full[key], rtol=1e-9, atol=1e-12)


def test_batched_modes_match_single_points_across_batch_boundary():
    """A complex two-atom dynamical matrix exercises both Cartesian axes."""
    from kaldo.cumulant.free_energy import _mesh_eigens, dynmat_and_eigs

    rng = np.random.default_rng(76)
    positions = rng.random((2, 3))
    masses = np.array([1.0, 2.0])
    neighbors = [
        [(j, positions[j] + rng.normal(size=3), None, rng.normal(size=(3, 3)))
         for j in range(2)] for _ in range(2)
    ]
    cart = rng.normal(size=(515, 3))
    omega, vectors = _mesh_eigens(neighbors, positions, masses, cart)
    for iq in (0, 511, 512, 514):
        w, v = dynmat_and_eigs(neighbors, positions, masses, cart[iq])
        np.testing.assert_allclose(omega[iq], w, rtol=1e-12)
        # Compare eigenvectors up to an arbitrary complex phase.
        np.testing.assert_allclose(np.abs(v.conj().T @ vectors[iq]), np.eye(6), atol=1e-12)


def test_quartet_mode_contraction_matches_scatter():
    """Direct quartet-space Psi4 matches the original real-space scatter."""
    from kaldo.cumulant.free_energy import (
        _contract_psi4, _sum_psi4_q2,
        build_psi4_realspace_v,
    )

    rng = np.random.default_rng(123)
    n_quartets = 11
    nb = 6
    qd = {
        "a1": rng.integers(0, 2, n_quartets, dtype=np.int32),
        "a2": rng.integers(0, 2, n_quartets, dtype=np.int32),
        "a3": rng.integers(0, 2, n_quartets, dtype=np.int32),
        "a4": rng.integers(0, 2, n_quartets, dtype=np.int32),
        "lv2c": rng.standard_normal((n_quartets, 3)),
        "lv3c": rng.standard_normal((n_quartets, 3)),
        "lv4c": rng.standard_normal((n_quartets, 3)),
        "ifc": rng.standard_normal((n_quartets, 3, 3, 3, 3)),
        "nb": nb,
    }
    q1 = rng.standard_normal(3)
    q2 = rng.standard_normal(3)
    M1 = rng.standard_normal((nb, nb, nb)) + 1j * rng.standard_normal((nb, nb, nb))
    M2 = rng.standard_normal((nb, nb, nb)) + 1j * rng.standard_normal((nb, nb, nb))

    A = build_psi4_realspace_v(qd, q1, q2)
    tmp = np.einsum("kab,abcd->kcd", M1, A)
    expected = np.einsum("kcd,lcd->kl", tmp, M2)

    def contract(blocks, points, batch, tile):
        right = _sum_psi4_q2(qd, blocks, points, batch, tile)
        return _contract_psi4(qd["a1"], qd["a2"], qd["lv2c"], right, M1, q1, tile)

    actual = contract(M2[None], q2[None], 1, n_quartets)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

    q2_batch = rng.standard_normal((4, 3))
    M2_batch = rng.standard_normal((4, nb, nb, nb)) \
        + 1j * rng.standard_normal((4, nb, nb, nb))
    expected_batch = np.stack([
        np.einsum("kab,abcd,lcd->kl", M1, build_psi4_realspace_v(qd, q1, q), block)
        for q, block in zip(q2_batch, M2_batch)
    ])
    for q, block, ref in zip(q2_batch, M2_batch, expected_batch):
        np.testing.assert_allclose(contract(block[None], q[None], 1, 3), ref,
                                   rtol=1e-12, atol=1e-12)
    for batch in (1, 3, 4):
        np.testing.assert_allclose(contract(M2_batch, q2_batch, batch, 3),
                                   expected_batch.sum(axis=0), rtol=1e-12, atol=1e-12)


def test_triplet_mode_contraction_matches_scatter():
    """Direct triplet-space Psi3 matches the original real-space scatter."""
    from kaldo.cumulant.free_energy import (
        _prepare_psi3, _psi3_batch_tiled,
        build_psi3_realspace,
    )

    rng = np.random.default_rng(456)
    n_triplets = 13
    nb = 6
    td = {
        "a1": rng.integers(0, 2, n_triplets, dtype=np.int32),
        "a2": rng.integers(0, 2, n_triplets, dtype=np.int32),
        "a3": rng.integers(0, 2, n_triplets, dtype=np.int32),
        "lv2c": rng.standard_normal((n_triplets, 3)),
        "lv3c": rng.standard_normal((n_triplets, 3)),
        "ifc": rng.standard_normal((n_triplets, 3, 3, 3)),
        "nb": nb,
    }
    batch = 4
    q2 = rng.standard_normal((batch, 3))
    q3 = rng.standard_normal((batch, 3))
    e1 = rng.standard_normal((nb, nb)) + 1j * rng.standard_normal((nb, nb))
    e2 = rng.standard_normal((batch, nb, nb)) \
        + 1j * rng.standard_normal((batch, nb, nb))
    e3 = rng.standard_normal((batch, nb, nb)) \
        + 1j * rng.standard_normal((batch, nb, nb))

    expected = []
    for ib in range(batch):
        A = build_psi3_realspace(td, q2[ib], q3[ib])
        T1 = np.einsum("abc,ak->kbc", A, np.conj(e1))
        T2 = np.einsum("kbc,bl->klc", T1, np.conj(e2[ib]))
        expected.append(np.einsum("klc,cm->klm", T2, np.conj(e3[ib])))

    actual = _psi3_batch_tiled(td, _prepare_psi3(td), e1, e2, e3, q2, q3, n_triplets)
    tiled = _psi3_batch_tiled(td, None, e1, e2, e3, q2, q3, term_tile=3)
    np.testing.assert_allclose(tiled, np.asarray(expected), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(actual, np.asarray(expected), rtol=1e-12, atol=1e-12)


@pytest.fixture(scope="module")
def ne_fc():
    if not _have_ne_fixture():
        pytest.skip("LJ Ne 14K_4UC fixture unavailable")
    return ForceConstants.from_folder(
        folder=str(NE_IFC), supercell=SUPERCELL, format="tdep", include_fourth=True,
    )


@pytest.mark.skipif(not _have_ne_fixture(), reason="LJ Ne 14K_4UC fixture unavailable")
def test_parallel_F1_matches_serial(ne_fc):
    masses = np.asarray(ne_fc.atoms.get_masses())
    serial = F1_from_fc(
        ne_fc, masses_amu=masses, kmesh=THERMO_MESH, T_K=REF_T_K,
        use_q_symmetry=True, is_classic=False, n_workers=1,
    )
    parallel = F1_from_fc(
        ne_fc, masses_amu=masses, kmesh=THERMO_MESH, T_K=REF_T_K,
        use_q_symmetry=True, is_classic=False, n_workers=2,
    )
    for key in ("F1", "S1", "Cv1", "U1"):
        np.testing.assert_allclose(
            parallel[key], serial[key], rtol=1e-7,
            err_msg=f"parallel F1 {key} drifted from serial",
        )


@pytest.mark.skipif(not _have_ne_fixture(), reason="LJ Ne 14K_4UC fixture unavailable")
def test_parallel_F2_matches_serial(ne_fc):
    masses = np.asarray(ne_fc.atoms.get_masses())
    serial = F2_from_fc(
        ne_fc, masses_amu=masses, kmesh=THERMO_MESH, T_K=REF_T_K,
        sigma_THz=None, use_q_symmetry=True, is_classic=False, n_workers=1,
    )
    parallel = F2_from_fc(
        ne_fc, masses_amu=masses, kmesh=THERMO_MESH, T_K=REF_T_K,
        sigma_THz=None, use_q_symmetry=True, is_classic=False, n_workers=2,
    )
    for key in ("F2", "S2", "Cv2", "U2"):
        np.testing.assert_allclose(
            parallel[key], serial[key], rtol=1e-7,
            err_msg=f"parallel F2 {key} drifted from serial",
        )


def test_parallel_harmonic_matches_serial(ne_fc):
    """Phase-1 F_H/S_H on two processes matches the in-process Phonons loop."""
    serial = _harmonic_thermo(
        ne_fc, THERMO_MESH, T_K=REF_T_K, is_classic=False, n_workers=1,
    )
    parallel = _harmonic_thermo(
        ne_fc, THERMO_MESH, T_K=REF_T_K, is_classic=False, n_workers=2,
    )
    for key in ("F_H", "U_H", "S_H", "Cv_H"):
        np.testing.assert_allclose(
            parallel[key], serial[key], rtol=1e-7,
            err_msg=f"parallel harmonic {key} drifted from serial",
        )


def test_n_workers_zero_raises_F1(ne_fc):
    masses = np.asarray(ne_fc.atoms.get_masses())
    with pytest.raises(ValueError, match="n_workers must be >= 1"):
        F1_from_fc(
            ne_fc, masses_amu=masses, kmesh=(2, 2, 2), T_K=REF_T_K,
            use_q_symmetry=True, n_workers=0,
        )


@pytest.mark.skipif(not _have_ne_fixture(), reason="LJ Ne 14K_4UC fixture unavailable")
def test_q2_batch_size_kwarg_matches_default(ne_fc):
    """Explicit q2 batch sizes change only the summation grouping."""
    masses = np.asarray(ne_fc.atoms.get_masses())
    default = F2_from_fc(
        ne_fc, masses_amu=masses, kmesh=THERMO_MESH, T_K=REF_T_K,
        sigma_THz=None, use_q_symmetry=True, is_classic=False, n_workers=1,
    )
    batched = F2_from_fc(
        ne_fc, masses_amu=masses, kmesh=THERMO_MESH, T_K=REF_T_K,
        sigma_THz=None, use_q_symmetry=True, is_classic=False, n_workers=1,
        q2_batch_size=1,
    )
    for key in ("F2", "S2", "Cv2", "U2"):
        np.testing.assert_allclose(
            batched[key], default[key], rtol=1e-10,
            err_msg=f"q2_batch_size=1 drifted from the default batch on {key}",
        )


@pytest.mark.skipif(not _have_ne_fixture(), reason="LJ Ne 14K_4UC fixture unavailable")
def test_parallel_harmonic_preserves_dynmat(ne_fc):
    """Sharding frequencies over processes must not mutate the cached dynmat."""
    from kaldo.cumulant.thermodynamics import _parallel_phonon_frequencies
    from kaldo.phonons import Phonons

    ph = Phonons(
        forceconstants=ne_fc, kpts=list(THERMO_MESH), temperature=REF_T_K,
        is_classic=False, storage="memory",
    )
    dyn_before = ne_fc.second.dynmat
    assert hasattr(dyn_before, "numpy")  # cached as a TF tensor
    freqs = _parallel_phonon_frequencies(ph, 2)
    assert np.all(np.isfinite(freqs))
    # Row-by-row parity with the serial Phonons loop (same HarmonicWithQ
    # kwargs, same q points in the same order).
    np.testing.assert_allclose(
        freqs, np.asarray(ph.frequency), rtol=1e-10, atol=1e-12,
    )
    assert ne_fc.second._dynmat is dyn_before
    ne_fc.second.dynmat.numpy()  # the call sites the mutation used to break


def test_q2_batch_size_validation():
    """Only None selects the default; everything else must be a positive int."""
    from kaldo.cumulant.free_energy import _validate_q2_batch_size

    assert _validate_q2_batch_size(None) is None
    assert _validate_q2_batch_size(3) == 3
    assert _validate_q2_batch_size(np.int64(2)) == 2
    for bad in (True, False, np.bool_(True), 1.9, 2.0, 0, -1, "4"):
        with pytest.raises(ValueError):
            _validate_q2_batch_size(bad)


@pytest.mark.parametrize("bad", [-1, 0, 1.9, True, np.bool_(True), "4"])
@pytest.mark.parametrize("fn_name", ["F1_vectorized", "F2_vectorized"])
def test_q2_batch_size_rejected_before_eigensolves(monkeypatch, fn_name, bad):
    """Both evaluators reject a bad batch size before any eigensolve runs."""
    import kaldo.cumulant.free_energy as fe

    def _sentinel(*args, **kwargs):
        raise AssertionError("eigensolver ran before q2_batch_size validation")

    monkeypatch.setattr(fe, "dynmat_and_eigs", _sentinel)
    fn = getattr(fe, fn_name)
    with pytest.raises(ValueError, match="q2_batch_size"):
        fn([], [], np.ones(2), np.zeros((2, 3)), np.eye(3), (1, 1, 1), 10.0,
           q2_batch_size=bad)


def _synthetic_triplet_table(cancel, seed=3):
    rng = np.random.default_rng(seed)
    ifc1 = rng.standard_normal((3, 3, 3))
    ifc2 = -ifc1 if cancel else rng.standard_normal((3, 3, 3))
    return dict(
        a1=np.array([0, 0], dtype=np.int32),
        a2=np.array([1, 1], dtype=np.int32),
        a3=np.array([0, 0], dtype=np.int32),
        lv2c=np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        lv3c=np.array([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]]),
        ifc=np.stack([ifc1, ifc2]),
        nb=6,
    )


def test_psi3_term_tiling_preserves_complex_interference():
    """Tiles sum the complex amplitude before squaring: a cancelling pair stays zero."""
    from kaldo.cumulant.free_energy import (
        _TD_ARRAY_KEYS, _prepare_psi3,
        _psi3_batch_tiled, _slice_terms,
    )

    rng = np.random.default_rng(7)
    TD = _synthetic_triplet_table(cancel=True)
    nb = TD["nb"]
    e1 = rng.standard_normal((nb, nb)) + 1j * rng.standard_normal((nb, nb))
    e2 = rng.standard_normal((1, nb, nb)) + 1j * rng.standard_normal((1, nb, nb))
    e3 = rng.standard_normal((1, nb, nb)) + 1j * rng.standard_normal((1, nb, nb))
    q2 = rng.standard_normal((1, 3))
    q3 = rng.standard_normal((1, 3))

    untiled = _psi3_batch_tiled(TD, _prepare_psi3(TD), e1, e2, e3, q2, q3, term_tile=2)
    tiled = _psi3_batch_tiled(TD, None, e1, e2, e3, q2, q3, term_tile=1)
    assert np.max(np.abs(tiled)) == 0.0  # exact complex cancellation survives tiling
    np.testing.assert_allclose(tiled, untiled, rtol=0.0, atol=1e-13)
    # One term alone is far from zero, so squaring per tile would not cancel.
    one = _psi3_batch_tiled(
        _slice_terms(TD, _TD_ARRAY_KEYS, slice(0, 1)), None, e1, e2, e3, q2, q3, term_tile=1,
    )
    assert np.max(np.abs(one)) > 0.0

    TD_mix = _synthetic_triplet_table(cancel=False)
    untiled_mix = _psi3_batch_tiled(TD_mix, _prepare_psi3(TD_mix), e1, e2, e3, q2, q3, term_tile=2)
    tiled_mix = _psi3_batch_tiled(TD_mix, None, e1, e2, e3, q2, q3, term_tile=1)
    np.testing.assert_allclose(tiled_mix, untiled_mix, rtol=1e-14, atol=1e-14)


def test_psi4_term_tiling_is_exact():
    """The quartet kernel is linear in the term axis; a cancelling pair stays zero."""
    from kaldo.cumulant.free_energy import (
        _contract_psi4, _sum_psi4_q2,
    )

    rng = np.random.default_rng(11)
    nb = 6
    ifc1 = rng.standard_normal((3, 3, 3, 3))
    QD = dict(
        a1=np.array([0, 0], dtype=np.int32),
        a2=np.array([1, 1], dtype=np.int32),
        a3=np.array([0, 0], dtype=np.int32),
        a4=np.array([1, 1], dtype=np.int32),
        lv2c=np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        lv3c=np.array([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]]),
        lv4c=np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
        ifc=np.stack([ifc1, -ifc1]),
        nb=nb,
    )
    e = rng.standard_normal((nb, nb)) + 1j * rng.standard_normal((nb, nb))
    M1 = np.einsum("ib,jb->bij", e, np.conj(e))
    M2 = M1[None]
    q1 = rng.standard_normal(3)
    q2 = rng.standard_normal((1, 3))

    def contract(n, tile):
        right = _sum_psi4_q2(QD, M2, q2, batch=1, term_tile=tile)
        return _contract_psi4(QD["a1"][:n], QD["a2"][:n], QD["lv2c"][:n],
                              right[:n], M1, q1, tile)

    untiled = contract(2, 2)
    tiled = contract(2, 1)
    assert np.array_equal(tiled, untiled)
    assert np.max(np.abs(tiled)) == 0.0
    one = contract(1, 1)
    assert np.max(np.abs(one)) > 0.0


@pytest.mark.skipif(not _have_ne_fixture(), reason="LJ Ne 14K_4UC fixture unavailable")
def test_tiny_workspace_budget_forces_term_tiling(ne_fc, monkeypatch):
    """A tight budget that splits IFC3 across multiple tiles reproduces the default result."""
    import kaldo.cumulant.free_energy as fe
    from kaldo.cumulant.constants import AMU

    masses = np.asarray(ne_fc.atoms.get_masses())
    # Compact mesh keeps tiled contraction fast under coverage instrumentation
    # while still exercising IBZ q1 symmetry and multiple (q1, q2) pairs.
    tile_mesh = (3, 3, 3)
    default = F2_from_fc(
        ne_fc, masses_amu=masses, kmesh=tile_mesh, T_K=REF_T_K,
        sigma_THz=None, use_q_symmetry=True, is_classic=False, n_workers=1,
    )
    TD = fe.flatten_triplets(
        fe._triplets_from_fc(ne_fc), masses * AMU, np.asarray(ne_fc.atoms.cell),
    )
    n_terms, m = TD["a1"].shape[0], int(TD["nb"])
    target_terms = 64
    assert n_terms > target_terms  # the tiling below must split the term axis with a remainder tile
    prep = fe._IFC3_COLUMN_BYTES
    per_b_term = fe._IFC3_PHASE_BYTES
    per_tile_term = max(3 * prep, prep + per_b_term)
    # Target sized so the headroom-adjusted budget admits about target_terms
    # per tile: usable = 0.9 * target - 512 KiB.
    budget = int((169 * m ** 3 + target_terms * per_tile_term + 512 * 1024) / 0.9) + 1
    monkeypatch.setattr(fe, "_Q2_WORKSPACE_BYTES", budget)
    usable = int(0.9 * budget) - 512 * 1024
    tile_cap = (usable - 169 * m ** 3) // per_tile_term
    seen_tiles = []
    orig_prepare = fe._prepare_psi3

    def _spy(TD_t):
        seen_tiles.append(int(TD_t["a1"].shape[0]))
        return orig_prepare(TD_t)

    monkeypatch.setattr(fe, "_prepare_psi3", _spy)
    tiled = F2_from_fc(
        ne_fc, masses_amu=masses, kmesh=tile_mesh, T_K=REF_T_K,
        sigma_THz=None, use_q_symmetry=True, is_classic=False, n_workers=1,
    )
    for key in ("F2", "S2", "Cv2", "U2"):
        np.testing.assert_allclose(
            tiled[key], default[key], rtol=1e-10, atol=1e-12,
            err_msg=f"term tiling drifted from the default batch on {key}",
        )
    # The preparation really ran per tile and every tile respected the plan.
    assert seen_tiles, "term tiling never reached the sparse projection"
    assert max(seen_tiles) <= tile_cap
    assert max(seen_tiles) < n_terms
    assert len(set(seen_tiles)) >= 2  # verifies both full tiles and remainder tile ran


@pytest.mark.parametrize("n_terms,m,target_bytes", [(4096, 3, 2 * 1024 ** 2), (9000, 6, 16 * 1024 ** 2)])
def test_tiled_kernel_traced_peak_under_budget(monkeypatch, n_terms, m, target_bytes):
    """tracemalloc peak of a tiled contraction stays under the injected target."""
    import tracemalloc

    import kaldo.cumulant.free_energy as fe

    rng = np.random.default_rng(5)
    n_atoms = m // 3
    TD = dict(
        a1=rng.integers(0, n_atoms, n_terms).astype(np.int32),
        a2=rng.integers(0, n_atoms, n_terms).astype(np.int32),
        a3=rng.integers(0, n_atoms, n_terms).astype(np.int32),
        lv2c=rng.standard_normal((n_terms, 3)),
        lv3c=rng.standard_normal((n_terms, 3)),
        ifc=rng.standard_normal((n_terms, 3, 3, 3)),
        nb=m,
    )
    e1 = rng.standard_normal((m, m)) + 1j * rng.standard_normal((m, m))
    e2 = rng.standard_normal((1, m, m)) + 1j * rng.standard_normal((1, m, m))
    e3 = rng.standard_normal((1, m, m)) + 1j * rng.standard_normal((1, m, m))
    q2 = rng.standard_normal((1, 3))
    q3 = rng.standard_normal((1, 3))

    monkeypatch.setattr(fe, "_Q2_WORKSPACE_BYTES", target_bytes)
    q2_batch, term_tile = fe._plan_q2_batches(
        None, fe._F2_Q2_BATCH_SIZE, n_terms,
        prep_per_term_bytes=fe._IFC3_COLUMN_BYTES,
        per_b_term_bytes=fe._IFC3_PHASE_BYTES,
        per_b_free_bytes=169 * m ** 3,
    )
    assert q2_batch == 1 and term_tile < n_terms  # tiling must be active

    tracemalloc.start()
    out = fe._psi3_batch_tiled(TD, None, e1, e2, e3, q2, q3, term_tile)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert np.all(np.isfinite(np.abs(out)))
    assert peak <= target_bytes, f"traced peak {peak} exceeds target {target_bytes}"
