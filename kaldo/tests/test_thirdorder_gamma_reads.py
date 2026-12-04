"""Reads of stored IFC3 used before and during projection.

``ThirdOrder._gamma_entries`` and ``_gamma_slab`` must reproduce
:meth:`ThirdOrder.gamma_contracted_value`, the tensor a Gamma-only
calculation consumes, for every supported storage form.
``ThirdOrder._check_finite`` must find any NaN or infinity without densifying.
"""
import ast
import tracemalloc
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from sparse import COO

from kaldo.grid import SupercellGrid, TranslationSupport
from kaldo.observables.thirdorder import ThirdOrder

_N_ATOMS, _N_TRANSLATIONS = 3, 2
_N_MODES = 3 * _N_ATOMS
_RANK8 = (_N_ATOMS, 3, _N_TRANSLATIONS, _N_ATOMS, 3, _N_TRANSLATIONS, _N_ATOMS, 3)
_RANK3 = (_N_MODES, _N_TRANSLATIONS * _N_MODES, _N_TRANSLATIONS * _N_MODES)


def _third(value, n_atoms: int = _N_ATOMS, n_translations: int = _N_TRANSLATIONS) -> ThirdOrder:
    """IFC3 in eV/Angstrom^3 on ``n_atoms`` atoms with literal translation axes."""
    atoms = Atoms("H" * n_atoms, positions=np.zeros((n_atoms, 3)), cell=np.eye(3), pbc=True)
    grid = SupercellGrid(np.eye(3, dtype=int))
    support = TranslationSupport(
        np.column_stack((np.arange(n_translations), np.zeros((n_translations, 2), dtype=int))), grid,
        provenance="file",
    )
    return ThirdOrder(
        atoms=atoms, replicated_positions=atoms.positions[None], supercell=(1, 1, 1),
        value=value, supercell_grid=grid, translation_support=support, folder="",
    )


def _random_rank8(seed: int = 7) -> np.ndarray:
    """Sparse-ish random rank-eight IFC3 with nonzero entries on both translations."""
    random = np.random.default_rng(seed)
    values = random.normal(size=_RANK8)
    values[random.random(_RANK8) < 0.6] = 0
    return values


def _expected_gamma(values: np.ndarray) -> np.ndarray:
    """Gamma tensor ``(n,n,n)``: both translation axes summed, by direct NumPy."""
    return values.sum(axis=(2, 5)).reshape((_N_MODES,) * 3)


def _sparse_storage(values: np.ndarray, rank: int, unsigned: bool) -> COO:
    source = COO.from_numpy(values if rank == 8 else values.reshape(_RANK3))
    if unsigned:
        source.coords = source.coords.astype(np.uint64)
    return source


@pytest.mark.parametrize("unsigned", [False, True])
@pytest.mark.parametrize("rank", [3, 8])
def test_gamma_entries_reassemble_the_gamma_tensor(rank, unsigned):
    values = _random_rank8()
    third = _third(_sparse_storage(values, rank, unsigned))
    half = third.value.nnz // 2
    gamma = np.zeros((_N_MODES,) * 3)
    for selection in (slice(0, half), np.arange(half, third.value.nnz)):
        i, j, k, data = third._gamma_entries(selection)
        assert i.dtype == j.dtype == k.dtype == np.int64 and data.dtype == np.float64
        np.add.at(gamma, (i, j, k), data)
    np.testing.assert_allclose(gamma, _expected_gamma(values), rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(gamma, third.gamma_contracted_value().todense(), rtol=1e-14, atol=1e-14)


def test_gamma_entries_reports_translation_copies_separately():
    values = np.zeros(_RANK8)
    values[0, 0, 0, 1, 1, 0, 2, 2] = 1.5
    values[0, 0, 1, 1, 1, 1, 2, 2] = 2.5
    i, j, k, data = _third(COO.from_numpy(values))._gamma_entries(slice(None))
    np.testing.assert_array_equal(np.column_stack((i, j, k)), [[0, 4, 8], [0, 4, 8]])
    np.testing.assert_array_equal(np.sort(data), [1.5, 2.5])


@pytest.mark.parametrize("case", ["shape", "complex", "fill", "dense"])
def test_gamma_entries_rejects_unsupported_storage(case):
    source = COO.from_numpy(_random_rank8())
    if case == "shape":
        source = COO.from_numpy(np.ones((3, 4, 3)))
    elif case == "complex":
        source = source.astype(complex)
    elif case == "fill":
        source = COO(np.empty((8, 0), dtype=int), np.empty(0), shape=_RANK8, fill_value=1.0)
    elif case == "dense":
        source = source.todense()
    with pytest.raises(TypeError if case in ("complex", "dense") else ValueError):
        _third(source)._gamma_entries(slice(None))


def _dense_storage(values: np.ndarray, layout: str) -> np.ndarray:
    if layout == "rank3-C":
        return np.ascontiguousarray(values.reshape(_RANK3))
    if layout == "rank3-Fortran":
        return np.asfortranarray(values.reshape(_RANK3))
    if layout == "rank3-strided":
        padded = np.zeros((_RANK3[0], 2 * _RANK3[1], _RANK3[2]))
        padded[:, ::2, :] = values.reshape(_RANK3)
        return padded[:, ::2, :]
    return np.asfortranarray(values)


@pytest.mark.parametrize("layout", ["rank3-C", "rank3-Fortran", "rank3-strided", "rank8-Fortran"])
def test_gamma_slab_matches_gamma_tensor_for_every_memory_order(layout):
    values = _random_rank8()
    third = _third(_dense_storage(values, layout))
    expected = _expected_gamma(values)
    for partner_j in range(_N_MODES):
        slab = third._gamma_slab(partner_j)
        assert slab.shape == (_N_MODES, _N_MODES) and slab.dtype == np.float64
        assert not np.shares_memory(slab, third.value)
        np.testing.assert_allclose(slab, expected[:, partner_j, :], rtol=1e-14, atol=1e-14)


@pytest.mark.parametrize("fortran", [False, True])
def test_gamma_slab_scratch_is_bounded_by_one_slab(fortran):
    n_atoms, n_translations = 12, 3
    n_modes = 3 * n_atoms
    source = np.random.default_rng(3).normal(size=(n_modes, n_translations * n_modes, n_translations * n_modes))
    if fortran:
        source = np.asfortranarray(source)
    third = _third(source, n_atoms=n_atoms, n_translations=n_translations)
    third._gamma_slab(0)
    tracemalloc.start()
    try:
        third._gamma_slab(n_modes // 2)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    slab_bytes = n_modes * n_modes * 8
    assert peak < 8 * slab_bytes < source.nbytes / 4


@pytest.mark.parametrize("case", ["sparse", "below", "above"])
def test_gamma_slab_rejects_sparse_storage_and_out_of_range_partner(case):
    values = _random_rank8()
    third = _third(COO.from_numpy(values) if case == "sparse" else values)
    partner_j = {"sparse": 0, "below": -1, "above": _N_MODES}[case]
    with pytest.raises(TypeError if case == "sparse" else ValueError):
        third._gamma_slab(partner_j)


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("layout", ["sparse", "sparse-fill", "rank3-C", "rank3-Fortran", "rank3-strided", "rank8"])
def test_check_finite_finds_any_non_finite_value(monkeypatch, layout, bad_value):
    """One bad value is found in every storage, also when blocks are smaller than the tensor."""
    monkeypatch.setattr("kaldo.observables.thirdorder._FINITE_CHECK_ENTRIES", 7)
    values = _random_rank8()
    if layout.startswith("sparse"):
        source = COO.from_numpy(values)
    else:
        source = _dense_storage(values, layout if layout != "rank8" else "rank8-Fortran")
    _third(source)._check_finite()
    if layout == "sparse":
        source.data[-1] = bad_value
    elif layout == "sparse-fill":
        source = COO(source.coords, source.data, shape=source.shape, fill_value=bad_value)
    else:
        source[(-1,) * source.ndim] = bad_value
    with pytest.raises(ValueError, match="NaN or infinite"):
        _third(source)._check_finite()


def test_check_finite_does_not_densify_sparse_storage():
    """Boolean scratch is bounded by one block, far below the dense tensor."""
    shape = (40, 3, 1, 40, 3, 1, 40, 3)
    source = COO(np.zeros((8, 1), dtype=np.int64), np.ones(1), shape=shape)
    third = _third(source, n_atoms=40, n_translations=1)
    tracemalloc.start()
    try:
        third._check_finite()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < np.prod(shape) * np.dtype(np.float64).itemsize // 1000


def test_controllers_import_no_private_name_from_observables():
    """Controllers depend on observables only through public names."""
    controllers = Path(__file__).resolve().parents[1] / "controllers"
    violations = []
    for path in sorted(controllers.glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("kaldo.observables"):
                violations += [f"{path.name}: {alias.name}" for alias in node.names if alias.name.startswith("_")]
    assert not violations
