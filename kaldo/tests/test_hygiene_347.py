"""Regression tests for getter side effects, Conductivity delegation, and error handling (#347)."""

import logging as py_logging
from types import SimpleNamespace
import numpy as np
import pytest
from ase import Atoms

from kaldo.conductivity import Conductivity
from kaldo.forceconstants import ForceConstants
from kaldo.grid import SupercellGrid, TranslationSupport
from kaldo.interfaces.eskm_io import import_sparse_third
from kaldo.phonons import Phonons


def test_use_q_symmetry_getter_does_not_mutate_state():
    """Reading Phonons.use_q_symmetry must be side-effect-free."""
    atoms = Atoms("H", cell=np.eye(3), pbc=True)
    grid = SupercellGrid(np.diag([2, 1, 1]))
    second = SimpleNamespace(
        atoms=atoms,
        translation_support=TranslationSupport.periodic(SupercellGrid(np.eye(3, dtype=int))),
    )
    expanded_support = TranslationSupport([[0, 0, 0], [1, 0, 0], [2, 0, 0]], grid, provenance="file")

    class _FakeThird:
        value = np.ones((1,))
        n_replicas = 2

        def get_interpolation(self, mode):
            return SimpleNamespace(support=expanded_support)

    fc = SimpleNamespace(
        atoms=atoms,
        second=second,
        _third=_FakeThird(),
        third=_FakeThird(),
        third_supercell=(2, 1, 1),
        supercell=(1, 1, 1),
        n_atoms=1,
        n_modes=3,
    )
    ph = Phonons(
        forceconstants=fc,
        kpts=(2, 1, 1),
        temperature=300,
        storage="memory",
        is_nac=False,
        use_q_symmetry=True,
    )

    # Pure property read must not mutate _use_q_symmetry.
    assert ph.use_q_symmetry is True
    assert ph._use_q_symmetry is True

    # Explicit anharmonic resolution performs the documented downgrade.
    assert ph._resolve_use_q_symmetry() is False
    assert ph.use_q_symmetry is False


def test_conductivity_delegates_phonons_attributes_and_fixes_rta_warning(caplog, tmp_path):
    fc = ForceConstants.from_folder(
        folder="kaldo/tests/si-crystal",
        supercell=[3, 3, 3],
        format="eskm",
        only_second=True,
    )
    ph = Phonons(
        forceconstants=fc,
        kpts=[2, 2, 2],
        temperature=300,
        is_classic=False,
        storage="memory",
        folder=str(tmp_path / "initial"),
    )

    with caplog.at_level(py_logging.WARNING):
        cond_default = Conductivity(phonons=ph, method="rta", storage="memory")
    assert not any("n_iterations" in msg for msg in caplog.messages)
    assert cond_default.n_iterations == 0
    assert cond_default.folder == ph.folder
    assert cond_default.temperature == 300.0
    assert cond_default.ifc_cache_key == ph.ifc_cache_key

    # Live delegation reflects updates on phonons.
    ph.folder = str(tmp_path / "updated")
    ph.temperature = 400.0
    assert cond_default.folder == str(tmp_path / "updated")
    assert cond_default.temperature == 400.0

    # Per-instance override does not mutate phonons.
    cond_default.folder = str(tmp_path / "override")
    assert cond_default.folder == str(tmp_path / "override")
    assert ph.folder == str(tmp_path / "updated")

    # Explicit nonzero n_iterations with method='rta' still emits a warning.
    caplog.clear()
    with caplog.at_level(py_logging.WARNING):
        cond_warn = Conductivity(phonons=ph, method="rta", n_iterations=5, storage="memory")
    assert any("n_iterations" in msg for msg in caplog.messages)
    assert cond_warn.n_iterations == 0


def test_eskm_import_sparse_third_raises_on_missing_or_corrupt_file(tmp_path):
    atoms = Atoms("Si", cell=np.eye(3) * 5.4, pbc=True)
    missing = str(tmp_path / "DOES_NOT_EXIST")
    with pytest.raises(FileNotFoundError):
        import_sparse_third(atoms, supercell=(1, 1, 1), filename=missing)

    bad_file = tmp_path / "CORRUPT_THIRD"
    bad_file.write_text("not numeric data\n")
    with pytest.raises(ValueError):
        import_sparse_third(atoms, supercell=(1, 1, 1), filename=str(bad_file), third_energy_threshold=1e-3)


def test_mean_free_path_unsupported_method_raises_not_implemented_and_plotter_recovers(tmp_path):
    """Conductivity.mean_free_path raises NotImplementedError for qhgk and plotter handles empty DOS groups."""
    from kaldo.controllers.plotter import _Plotter

    fc = ForceConstants.from_folder(
        folder="kaldo/tests/si-crystal",
        supercell=[3, 3, 3],
        format="eskm",
        only_second=True,
    )
    ph = Phonons(
        forceconstants=fc,
        kpts=[1, 1, 1],
        temperature=300,
        is_classic=False,
        storage="memory",
        folder=str(tmp_path / "qhgk_plot"),
    )
    cond = Conductivity(
        phonons=ph,
        method="qhgk",
        diffusivity_bandwidth=0.5,
        storage="memory",
    )
    with pytest.raises(NotImplementedError, match="qhgk"):
        _ = cond.mean_free_path

    plotter = _Plotter(ph)
    dos_data, labels = plotter._calculate_dos(
        p_atoms_list=[[], [0], [1]], p_atoms_labels=["empty", "Si0"], direction=None, bandwidth=0.1, n_points=50
    )
    assert len(dos_data) == 2
    assert labels == ["Si0", None]
