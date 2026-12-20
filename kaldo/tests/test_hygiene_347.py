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
        _third=None,
        third=None,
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

    # Before IFC3 is loaded, qsym is active in storage labels.
    assert ph.get_folder_from_label("<use_q_symmetry>").endswith("/qsym")

    # Attach expanded IFC3: pure property read must not mutate _use_q_symmetry.
    fc._third = _FakeThird()
    fc.third = fc._third
    assert ph.use_q_symmetry is True
    assert ph._use_q_symmetry is True

    # Storage label resolution invokes _resolve_use_q_symmetry() and downgrades cleanly.
    assert not ph.get_folder_from_label("<use_q_symmetry>").endswith("/qsym")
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

    # Per-instance folder override does not mutate phonons.
    cond_default.folder = str(tmp_path / "override")
    assert cond_default.folder == str(tmp_path / "override")
    assert ph.folder == str(tmp_path / "updated")

    # Mutating physics-coupled delegated attributes directly on Conductivity raises AttributeError
    # so storage labels and kernels cannot silently diverge from phonons.
    with pytest.raises(AttributeError, match="delegated from phonons"):
        cond_default.temperature = 500.0
    with pytest.raises(AttributeError, match="delegated from phonons"):
        cond_default.is_classic = True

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
    # Both default threshold (None) and positive threshold must fail fast on corrupt input.
    with pytest.raises(ValueError, match="Malformed third-order entry"):
        import_sparse_third(atoms, supercell=(1, 1, 1), filename=str(bad_file))
    with pytest.raises(ValueError):
        import_sparse_third(atoms, supercell=(1, 1, 1), filename=str(bad_file), third_energy_threshold=1e-3)

    bad_tokens = tmp_path / "BAD_TOKENS_THIRD"
    bad_tokens.write_text("1 1 1 1 1 not_a_float 2.0 3.0\n")
    with pytest.raises(ValueError, match="Malformed third-order entry"):
        import_sparse_third(atoms, supercell=(1, 1, 1), filename=str(bad_tokens))


def test_mean_free_path_unsupported_method_raises_not_implemented_and_plotter_recovers(tmp_path, monkeypatch):
    """Conductivity.mean_free_path raises NotImplementedError for qhgk and plot_amorphous completes."""
    import os
    import matplotlib
    matplotlib.use("Agg")
    from kaldo.controllers.plotter import DEFAULT_FOLDER, _Plotter, plot_amorphous

    fc = ForceConstants.from_folder(
        folder="kaldo/tests/si-crystal",
        supercell=[3, 3, 3],
        format="eskm",
        only_second=True,
    )
    out_dir = tmp_path / "qhgk_plot"
    ph = Phonons(
        forceconstants=fc,
        kpts=[1, 1, 1],
        temperature=300,
        is_classic=False,
        storage="memory",
        folder=str(out_dir),
    )
    # Supply synthetic bandwidth/phase_space so plot_amorphous exercises the real QHGK path end-to-end.
    ph._lazy__bandwidth = np.full((1, ph.n_modes), 0.5)
    ph._lazy__phase_space = np.ones((1, ph.n_modes))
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

    # End-to-end plot_amorphous with default method='qhgk' skips MFP cleanly and writes conductivity plots.
    monkeypatch.chdir(tmp_path)
    plot_amorphous(ph, is_showing=False)
    plot_dir = ph.get_folder_from_label(base_folder=DEFAULT_FOLDER)
    assert os.path.exists(os.path.join(plot_dir, "kappa_per_mode.png"))
    assert os.path.exists(os.path.join(plot_dir, "kappa_cumulative_freq.png"))
    assert not os.path.exists(os.path.join(plot_dir, "mfp.png"))


def test_cumulant_shared_array_store_cleanup_continues_after_oserror_and_buffererror():
    """_SharedArrayStore.close_and_unlink handles expected close/unlink errors and cleans remaining blocks."""
    from kaldo.cumulant.free_energy import _SharedArrayStore

    calls = []

    class _FakeShm:
        def __init__(self, name, close_err=None, unlink_err=None):
            self.name = name
            self.close_err = close_err
            self.unlink_err = unlink_err

        def close(self):
            calls.append(("close", self.name))
            if self.close_err is not None:
                raise self.close_err

        def unlink(self):
            calls.append(("unlink", self.name))
            if self.unlink_err is not None:
                raise self.unlink_err

    store = _SharedArrayStore({})
    store._shms = [
        _FakeShm("a", close_err=BufferError("exported pointer"), unlink_err=FileNotFoundError()),
        _FakeShm("b", close_err=OSError("bad fd"), unlink_err=OSError("perm denied")),
        _FakeShm("c"),
    ]
    store.close_and_unlink()
    assert calls == [
        ("close", "a"), ("unlink", "a"),
        ("close", "b"), ("unlink", "b"),
        ("close", "c"), ("unlink", "c"),
    ]
    assert store._shms == []
