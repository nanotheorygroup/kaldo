"""Gamma-only cubic projection: the established projector and the pair-first projector.

Both are checked against a dense ``einsum`` contraction of all three mode legs
on small synthetic IFC3 tensors.
"""

from types import SimpleNamespace
import tracemalloc

from ase import Atoms
import ase.units as units
import numpy as np
import pytest
from sparse import COO
import tensorflow as tf

from kaldo.controllers import amorphous_projection, anharmonic
from kaldo.controllers.amorphous_projection import pack_gamma_pairs
from kaldo.grid import SupercellGrid, TranslationSupport
from kaldo.observables.harmonic_with_q_temp import CLASSICAL_HBAR_SCALE, HarmonicWithQTemp
from kaldo.observables.thirdorder import ThirdOrder
from kaldo.phonons import Phonons


def _projection_input(values: np.ndarray, bandwidth: float = 0.12) -> SimpleNamespace:
    """Prepare real Gamma input from IFC3 ``(n,n,n)`` in eV/Angstrom^3.

    Frequencies are in THz and the mass-rescaled eigenvectors have inverse
    square-root atomic-mass units, with unit masses used in this fixture.
    """
    n_modes = values.shape[0]
    random = np.random.default_rng(301)
    eigenvectors = np.linalg.qr(random.normal(size=(n_modes, n_modes)))[0]
    return SimpleNamespace(
        frequency=np.arange(1, n_modes + 1, dtype=float)[None, :],
        _rescaled_eigenvectors=eigenvectors[None, :, :],
        forceconstants=SimpleNamespace(
            third=SimpleNamespace(gamma_contracted_value=lambda: COO.from_numpy(values))
        ),
        n_modes=n_modes,
        n_phonons=n_modes,
        n_k_points=1,
        physical_mode=np.ones((1, n_modes), dtype=bool),
        third_bandwidth=bandwidth,
        broadening_shape="gauss",
        _broadening_cutoff=2.0,
    )


def _dense_projection_reference(
    values: np.ndarray, phonons: SimpleNamespace
) -> tuple[list[list[tf.SparseTensor | None]], list[list[tf.SparseTensor | None]]]:
    """Contract IFC3 ``(n,n,n)`` in eV/Angstrom^3 with all three mode legs.

    Eigenvectors ``(n,n)`` carry inverse square-root atomic-mass units and
    angular frequencies ``(n,)`` are in rad/ps. Return the production sparse
    phase and squared-potential conventions without its staged contraction.
    """
    eigenvectors = phonons._rescaled_eigenvectors[0]
    angular_frequency = 2 * np.pi * phonons.frequency.flatten()
    mode_potential = np.einsum(
        "abc,an,bp,cq->npq", values, eigenvectors, eigenvectors, eigenvectors
    )
    squared_potential = mode_potential ** 2
    squared_potential /= (
        angular_frequency[:, None, None]
        * angular_frequency[None, :, None]
        * angular_frequency[None, None, :]
    )
    squared_potential *= np.pi * units._hbar / 4 * anharmonic.GAMMA_TO_THZ
    phases = []
    potentials = []
    for mode_index in range(phonons.n_modes):
        if not phonons.physical_mode[0, mode_index]:
            phases.append([None] * 2)
            potentials.append([None] * 2)
            continue
        phases.append([])
        potentials.append([])
        for is_plus in (0, 1):
            phase = anharmonic.calculate_dirac_delta_amorphous(
                is_plus,
                mode_index,
                angular_frequency[None, :],
                phonons.physical_mode,
                tf.constant(phonons.third_bandwidth, dtype=tf.float64),
                phonons.broadening_shape,
                phonons.n_phonons,
                phonons._broadening_cutoff,
            )
            phases[-1].append(phase)
            if phase is None:
                potentials[-1].append(None)
            else:
                partner_indices = phase.indices.numpy()
                potentials[-1].append(tf.SparseTensor(
                    phase.indices,
                    squared_potential[mode_index, partner_indices[:, 0], partner_indices[:, 1]],
                    phase.dense_shape,
                ))
    return phases, potentials


@pytest.mark.parametrize("broadening_shape", ["gauss", "triangle", "lorentz"])
@pytest.mark.parametrize("is_classic", [False, True])
def test_projection_matches_dense_contraction_and_reducer(broadening_shape, is_classic):
    random = np.random.default_rng(304)
    values = random.normal(size=(6, 6, 6))
    values[random.random(values.shape) < 0.5] = 0.0
    phonons = _projection_input(values)
    phonons.broadening_shape = broadening_shape
    phonons.physical_mode[0, 3] = False

    phases, potentials = Phonons._project_amorphous(phonons)
    expected_phases, expected_potentials = _dense_projection_reference(values, phonons)

    for actual_modes, expected_modes in ((phases, expected_phases), (potentials, expected_potentials)):
        assert len(actual_modes) == len(expected_modes) == phonons.n_modes
        for actual_channels, expected_channels in zip(actual_modes, expected_modes):
            assert len(actual_channels) == len(expected_channels)
            for actual, expected in zip(actual_channels, expected_channels):
                if expected is None:
                    assert actual is None
                else:
                    assert isinstance(actual, tf.SparseTensor)
                    assert actual.indices.dtype == tf.int64
                    assert actual.values.dtype == tf.float64
                    np.testing.assert_array_equal(actual.indices.numpy(), expected.indices.numpy())
                    np.testing.assert_array_equal(actual.dense_shape.numpy(), expected.dense_shape.numpy())
                    np.testing.assert_allclose(actual.values.numpy(), expected.values.numpy(), rtol=1e-12, atol=1e-14)

    hbar_factor = CLASSICAL_HBAR_SCALE if is_classic else 1.0
    phonons.hbar = units._hbar * hbar_factor
    phonons.temperature = 300.0
    population = HarmonicWithQTemp._calculate_population(phonons).flatten()
    for is_balanced in (False, True):
        actual = anharmonic.calculate_ps_and_gamma(
            phases, potentials, population, is_balanced, phonons.n_phonons, True, hbar_factor=hbar_factor
        )
        expected = anharmonic.calculate_ps_and_gamma(
            expected_phases, expected_potentials, population, is_balanced, phonons.n_phonons, True,
            hbar_factor=hbar_factor,
        )
        assert np.any(expected[:, 0] > 0)
        assert np.any(expected[:, 1] > 0)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)


def _third(value, translations: int = 1) -> ThirdOrder:
    """Build IFC3 in eV/Angstrom^3 with literal translation axes."""
    n_atoms = value.shape[0] if value.ndim == 8 else value.shape[0] // 3
    atoms = Atoms("H" * n_atoms, positions=np.zeros((n_atoms, 3)), cell=np.eye(3), pbc=True)
    grid = SupercellGrid(np.eye(3, dtype=int))
    support = TranslationSupport(
        np.column_stack((np.arange(translations), np.zeros((translations, 2), dtype=int))), grid, provenance="file",
    )
    return ThirdOrder(
        atoms=atoms, replicated_positions=atoms.positions[None], supercell=(1, 1, 1),
        value=value, supercell_grid=grid, translation_support=support, folder="",
    )


def _unpack(layout) -> np.ndarray:
    """Expand the pair layout back to the dense Gamma tensor (small tests only)."""
    dense = np.zeros((layout.n_modes,) * 3)
    partner_j = np.repeat(np.arange(layout.n_modes), np.diff(layout.j_ptr))
    for start, stop, matrix in layout.chunks:
        dense[layout.pair_i[start:stop], partner_j[start:stop]] = matrix.toarray()
    return dense


@pytest.mark.parametrize("rank", [3, 8])
@pytest.mark.parametrize("is_dense", [False, True])
def test_pair_layout_folds_translations_across_batches_and_chunks(monkeypatch, rank, is_dense):
    """Translation copies sum at Gamma; batch and chunk boundaries never split a pair row."""
    monkeypatch.setattr(amorphous_projection, "_PAIR_BATCH_ENTRIES", 7)
    monkeypatch.setattr(amorphous_projection, "_PAIR_CHUNK_ENTRIES", 9)
    random = np.random.default_rng(601)
    values = random.integers(-4, 5, size=(2, 3, 2, 2, 3, 2, 2, 3)).astype(float)
    values[random.random(values.shape) < 0.7] = 0
    expected = values.sum(axis=(2, 5)).reshape((6,) * 3)
    if rank == 3:
        values = values.reshape((6, 12, 12))
    if is_dense:
        source = values
    else:
        source = COO.from_numpy(values)
        source.coords = source.coords.astype(np.uint64)
    before = values.copy()

    layout = pack_gamma_pairs(_third(source, translations=2))

    np.testing.assert_array_equal(_unpack(layout), expected)
    assert len(layout.chunks) > 1
    np.testing.assert_array_equal(source if is_dense else source.todense(), before)


def test_dense_packing_holds_one_block_beside_the_output(monkeypatch):
    """A fully populated dense IFC3 is folded per partner atom, never as coordinate and sort arrays of every entry."""
    n_atoms = 24
    monkeypatch.setattr(amorphous_projection, "_PAIR_CHUNK_ENTRIES", 3 * (3 * n_atoms) ** 2)
    value = np.random.default_rng(3).standard_normal((3 * n_atoms,) * 3)
    third = _third(value)
    tracemalloc.start()
    try:
        layout = pack_gamma_pairs(third)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    np.testing.assert_array_equal(_unpack(layout), value)
    output = sum(matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes for *_, matrix in layout.chunks)
    # Sparse conversion of every entry alone needs 3 int64 coordinates per entry, three times the input.
    assert peak < output + value.nbytes / 2


@pytest.mark.parametrize("n_modes", [96, 648])
def test_tile_plan_covers_exactly_the_energy_window(n_modes):
    """Every physical triplet inside the window falls in exactly one tile."""
    omega = np.floor(np.arange(n_modes, dtype=float) / 2)
    physical = np.ones(n_modes, dtype=bool)
    physical[:3] = False
    physical[::17] = False
    active = np.flatnonzero(physical)
    modes = active[[5, len(active) // 2, -2]]
    threshold = 1.
    tiles = amorphous_projection._plan_tiles(modes, omega, physical, threshold)
    for slot, initial in enumerate(modes):
        for channel in (0, 1):
            expected = np.abs(omega[initial] + (2 * channel - 1) * omega[:, None] - omega[None, :]) < threshold
            expected &= physical[:, None] & physical[None, :]
            seen = np.zeros((n_modes, n_modes), dtype=np.int16)
            for _, _, _, first, last, left, right in tiles[(tiles[:, 0] == slot) & (tiles[:, 2] == channel)]:
                selected = np.abs(
                    omega[initial] + (2 * channel - 1) * omega[first:last, None] - omega[None, left:right]
                ) < threshold
                selected &= physical[first:last, None] & physical[None, left:right]
                seen[first:last, left:right] += selected
            np.testing.assert_array_equal(seen, expected)


@pytest.mark.parametrize("shuffled", [False, True])
def test_pair_first_matches_dense_reference(monkeypatch, shuffled):
    """Tiny blocks force partial tiles and split column/mode blocks; frequencies are degenerate and masked.

    With ``shuffled`` the modes are passed out of frequency order and must be
    returned in the order given. Includes a masked zero-frequency mode with
    infinite population to verify strict pair filtering avoids 0 * inf = NaN.
    """
    for name, value in (("_COLUMN_BLOCK", 4), ("_MODE_BLOCK", 2), ("_ROW_BLOCK", 2), ("_STAGE1_COLUMNS", 3)):
        monkeypatch.setattr(amorphous_projection, name, value)
    random = np.random.default_rng(602)
    values = random.normal(size=(9,) * 3)
    values[random.random(values.shape) < 0.7] = 0
    phonons = _projection_input(values, bandwidth=0.19)
    phonons.frequency[0] = [0, 1, 1, 2, 3, 3, 4, 6, 7]
    phonons.physical_mode[0, [0, 4]] = False
    phonons.temperature = 300.0
    phonons.hbar = units._hbar
    with np.errstate(divide="ignore"):
        population = HarmonicWithQTemp._calculate_population(phonons).flatten()
        phases, potentials = _dense_projection_reference(values, phonons)
    expected = anharmonic.calculate_ps_and_gamma(phases, potentials, population, False, 9, True, hbar_factor=1.0)
    order = random.permutation(9) if shuffled else np.arange(9)

    actual = amorphous_projection._project(
        pack_gamma_pairs(_third(COO.from_numpy(values))), phonons._rescaled_eigenvectors[0][:, order],
        2 * np.pi * phonons.frequency[0][order], phonons.physical_mode[0][order], phonons.third_bandwidth,
        population[order], 1.0,
    )

    assert isinstance(actual, np.ndarray)
    assert np.all(np.isfinite(actual))
    np.testing.assert_allclose(actual[:, 0], expected[order, 0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(actual[:, 1], expected[order, 1], rtol=1e-12, atol=1e-13)


def test_workspace_budget_shrinks_blocks_and_refuses_impossible(monkeypatch):
    """Blocks follow the allocation budget; an impossible budget raises."""
    layout = SimpleNamespace(n_modes=9, pair_i=np.arange(60), chunks=())
    monkeypatch.setattr(amorphous_projection, "allocation_bytes", lambda: 40000)
    columns, modes = amorphous_projection._block_sizes(layout)
    assert 1 <= columns < 9 and 1 <= modes <= 9
    monkeypatch.setattr(amorphous_projection, "allocation_bytes", lambda: 1)
    with pytest.raises(MemoryError, match="allocation"):
        amorphous_projection._block_sizes(layout)


@pytest.mark.parametrize("bad_sigma", [None, True, np.bool_(True), 0.0, -0.1, np.nan, np.inf, [0.1], "0.1"])
def test_invalid_width_raises_before_packing(monkeypatch, bad_sigma):
    """Scalar width validation runs before any COO/CSR packing."""
    called = []
    monkeypatch.setattr(amorphous_projection, "pack_gamma_pairs", lambda *a, **k: called.append(1))
    with pytest.raises(ValueError, match="third_bandwidth"):
        amorphous_projection.project_scalar(
            None, np.eye(3), np.ones((1, 3)), np.ones((1, 3), dtype=bool), bad_sigma, np.ones(3), 1.0, None
        )
    assert not called


def test_active_zero_or_nonfinite_inputs_raise():
    """Active (physical) modes must have finite nonzero frequencies and finite populations."""
    values = np.zeros((3, 3, 3), dtype=np.float64)
    layout = pack_gamma_pairs(_third(COO.from_numpy(values)))
    eye = np.eye(3, dtype=np.float64)
    physical = np.ones(3, dtype=bool)
    for bad_omega in ([0.0, 1.0, 2.0], [np.nan, 1.0, 2.0], [np.inf, 1.0, 2.0]):
        with pytest.raises(ValueError, match="finite nonzero frequency"):
            amorphous_projection._project(layout, eye, np.array(bad_omega), physical, 0.1, np.ones(3), 1.0)
    for bad_pop in ([np.nan, 1.0, 1.0], [np.inf, 1.0, 1.0]):
        with pytest.raises(ValueError, match="finite population"):
            amorphous_projection._project(
                layout, eye, np.array([1.0, 2.0, 3.0]), physical, 0.1, np.array(bad_pop), 1.0
            )


def test_pack_memory_preflight_refuses_oversized_coo(monkeypatch):
    """Oversized COO sort raises MemoryError before allocating sort buffers."""
    values = np.ones((3, 3, 3), dtype=np.float64)
    third = _third(COO.from_numpy(values))
    monkeypatch.setattr(amorphous_projection, "allocation_bytes", lambda: 16)
    with pytest.raises(MemoryError, match="COO pair sort"):
        pack_gamma_pairs(third)


@pytest.mark.parametrize("shuffled", [False, True])
def test_masked_nonfinite_frequency_does_not_drop_active_triplets(shuffled):
    """A masked NaN/Inf frequency must match a masked zero frequency on every active mode."""
    values = np.ones((3, 3, 3), dtype=np.float64)
    layout = pack_gamma_pairs(_third(COO.from_numpy(values)))
    eye = np.eye(3, dtype=np.float64)
    physical = np.array([True, True, False])
    population = np.array([2.0, 1.0, np.inf])
    order = np.array([2, 0, 1]) if shuffled else np.arange(3)

    ref = amorphous_projection._project(
        layout, eye[:, order], np.array([1.0, 2.0, 0.0])[order], physical[order], 0.05, population[order], 1.0
    )
    for bad_inactive in (np.nan, np.inf, -np.inf):
        actual = amorphous_projection._project(
            layout,
            eye[:, order],
            np.array([1.0, 2.0, bad_inactive])[order],
            physical[order],
            0.05,
            population[order],
            1.0,
        )
        np.testing.assert_allclose(actual, ref, rtol=1e-13, atol=1e-13)
        assert actual[np.nonzero(order == 1)[0][0], 0] > 4.0


def test_pack_memory_guards_account_for_simultaneous_dense_and_coo_peak(monkeypatch):
    """Dense and COO packing refuse allocations smaller than simultaneous live peak storage."""
    dense_values = np.ones((6, 6, 6), dtype=np.float64)
    dense_third = _third(dense_values)
    monkeypatch.setattr(amorphous_projection, "allocation_bytes", lambda: 1800)
    with pytest.raises(MemoryError, match="allocation"):
        pack_gamma_pairs(dense_third)

    coo_values = np.ones((6, 6, 6), dtype=np.float64)
    coo_third = _third(COO.from_numpy(coo_values))
    monkeypatch.setattr(amorphous_projection, "allocation_bytes", lambda: 4600)
    with pytest.raises(MemoryError, match="allocation"):
        pack_gamma_pairs(coo_third)


def test_plan_tiles_bounds_row_span_across_physical_mask_gaps(monkeypatch):
    """Gaps of masked modes must not cause a planned tile to span more than _ROW_BLOCK rows."""
    monkeypatch.setattr(amorphous_projection, "_ROW_BLOCK", 4)
    n = 30
    omega = np.linspace(1.0, 1.05, n)
    physical = np.zeros(n, dtype=bool)
    physical[[0, 1, 20, 21, 29]] = True
    tiles = amorphous_projection._plan_tiles(np.array([0]), omega, physical, threshold=2.0)
    assert tiles.size > 0
    row_spans = tiles[:, 4] - tiles[:, 3]
    assert int(row_spans.max()) <= 4
