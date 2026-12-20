"""Regression tests for clean Storable paths and persistence invariants (#346)."""

import os
import h5py
import numpy as np
import pytest
import tensorflow as tf

from kaldo.conductivity import Conductivity
from kaldo.forceconstants import ForceConstants
from kaldo.observables.observable import Observable
from kaldo.phonons import Phonons
from kaldo.storable import Storable, lazy_property, resolve_hdf5_location


class _DummyStorable(Storable):
    def __init__(self, folder, storage="hdf5", kpts=(2, 2, 2)):
        self.folder = folder
        self.storage = storage
        self.kpts = np.array(kpts)
        self.calls = 0

    @lazy_property(label="")
    def sample_array(self):
        self.calls += 1
        return np.array([1.0, 2.5, 4.0], dtype=np.float64)


def test_hdf5_storage_resolves_absolute_and_nested_folders_without_cwd_leak(tmp_path, monkeypatch):
    """HDF5 storage writes beside the configured folder, never .hdf5 in CWD."""
    cwd_dir = tmp_path / "cwd"
    cwd_dir.mkdir()
    monkeypatch.chdir(cwd_dir)

    # 1. Absolute folder path
    abs_folder = str(tmp_path / "runs" / "si_abs")
    obj_abs = _DummyStorable(folder=abs_folder, storage="hdf5")
    first = obj_abs.sample_array
    assert obj_abs.calls == 1
    assert not (cwd_dir / ".hdf5").exists()
    assert list(cwd_dir.iterdir()) == []
    expected_h5 = tmp_path / "runs" / "si_abs.hdf5"
    assert expected_h5.exists()
    with h5py.File(expected_h5, "r") as handle:
        assert "2_2_2/sample_array" in handle

    reloaded = _DummyStorable(folder=abs_folder, storage="hdf5")
    np.testing.assert_allclose(reloaded.sample_array, first, rtol=0.0, atol=0.0)
    assert reloaded.calls == 0

    # 2. Nested relative folder path
    nested_rel = "nested/sub/run"
    obj_rel = _DummyStorable(folder=nested_rel, storage="hdf5")
    _ = obj_rel.sample_array
    assert (cwd_dir / "nested" / "sub" / "run.hdf5").exists()
    assert not (cwd_dir / "nested.hdf5").exists()

    # 3. Current-directory folder='.' resolves bijectively to <abs_cwd>.hdf5
    #    and never collides with any subdirectory name (such as 'data' or '_kaldo').
    obj_dot = _DummyStorable(folder=".", storage="hdf5")
    _ = obj_dot.sample_array
    assert (tmp_path / "cwd.hdf5").exists()
    assert not (cwd_dir / "..hdf5").exists()
    assert not (cwd_dir / "data.hdf5").exists()

    h5_dot, _ = obj_dot._get_hdf5_location("sample_array", obj_dot.get_folder_from_label(""))
    for sibling_name in ("data", "_kaldo", "cwd"):
        obj_sib = _DummyStorable(folder=sibling_name, storage="hdf5")
        h5_sib, _ = obj_sib._get_hdf5_location("sample_array", obj_sib.get_folder_from_label(""))
        assert os.path.abspath(h5_dot) != os.path.abspath(h5_sib)

    # 4. folder='.' does not hijack unrelated custom destinations
    h5_custom, key_custom = obj_dot._get_hdf5_location("prop", "other/2_2_2")
    assert h5_custom == os.path.normpath("other/2_2_2.hdf5")
    assert key_custom == "prop"

    # 5. Parent-directory paths ('..', '../') resolve to <abs_parent>.hdf5, never '...hdf5' in CWD
    child_cwd = tmp_path / "parent_case" / "child"
    child_cwd.mkdir(parents=True)
    monkeypatch.chdir(child_cwd)
    obj_parent = _DummyStorable(folder="../", storage="hdf5")
    _ = obj_parent.sample_array
    assert not (child_cwd / "...hdf5").exists()
    assert (tmp_path / "parent_case.hdf5").exists()

    # 6. Filesystem root folders have no sibling HDF5 path and raise ValueError
    with pytest.raises(ValueError, match="filesystem root"):
        resolve_hdf5_location("frequency", "/2_2_2/300", base_folder="/")


def test_observable_save_hdf5_creates_parent_and_avoids_cwd_leak(tmp_path, monkeypatch):
    cwd_dir = tmp_path / "cwd"
    cwd_dir.mkdir()
    monkeypatch.chdir(cwd_dir)

    target_folder = str(tmp_path / "nested_obs" / "ifc")
    obs = Observable(folder=target_folder)
    obs.value = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
    obs.save("second", format="hdf5")

    expected_h5 = tmp_path / "nested_obs" / "ifc.hdf5"
    assert expected_h5.exists()
    assert list(cwd_dir.iterdir()) == []
    with h5py.File(expected_h5, "r") as handle:
        np.testing.assert_allclose(handle["second"][()], obs.value, rtol=0.0, atol=0.0)


def test_corrupt_hdf5_raises_oserror_instead_of_silent_recompute(tmp_path):
    """Storable must not silently swallow OSError from a corrupt HDF5 file."""
    folder = str(tmp_path / "bad_run")
    corrupt_h5 = tmp_path / "bad_run.hdf5"
    corrupt_h5.write_bytes(b"corrupted-not-hdf5")

    obj = _DummyStorable(folder=folder, storage="hdf5")
    with pytest.raises(OSError):
        _ = obj.sample_array
    assert obj.calls == 0


def test_numpy_load_disallows_pickled_objects(tmp_path):
    """Storable numpy loader enforces allow_pickle=False."""
    folder = str(tmp_path / "pickled")
    obj = _DummyStorable(folder=folder, storage="numpy")
    target_dir = obj.get_folder_from_label("")
    os.makedirs(target_dir, exist_ok=True)
    np.save(
        os.path.join(target_dir, "sample_array.npy"),
        np.array([{"unsafe": 1}], dtype=object),
        allow_pickle=True,
    )
    with pytest.raises(ValueError, match="Object arrays cannot be loaded"):
        _ = obj.sample_array


def test_calculate_lambda_tensor_respects_storage_and_avoids_cwd(tmp_path, monkeypatch):
    """calculate_lambda_tensor never writes lamdb__*.npy in CWD and validates cache identity."""
    si_folder = os.path.abspath("kaldo/tests/si-crystal")
    cwd_dir = tmp_path / "cwd"
    cwd_dir.mkdir()
    monkeypatch.chdir(cwd_dir)

    fc = ForceConstants.from_folder(
        folder=si_folder,
        supercell=[3, 3, 3],
        format="eskm",
    )
    ph_mem = Phonons(
        forceconstants=fc,
        kpts=[2, 2, 2],
        temperature=300,
        is_classic=False,
        storage="memory",
        folder=str(tmp_path / "mem_run"),
    )
    cond_mem = Conductivity(phonons=ph_mem, method="inverse", storage="memory")
    n_phys = int(ph_mem.physical_mode.sum())
    scat_inv_1 = np.eye(n_phys, dtype=np.float64)
    scat_inv_2 = np.eye(n_phys, dtype=np.float64) * 2.0

    cond_mem.calculate_lambda_tensor(0, scat_inv_1, cache_tag="inv")
    assert list(cwd_dir.iterdir()) == []
    assert not (tmp_path / "mem_run").exists()
    expected_lambd_1 = cond_mem._lambd.copy()
    expected_psi_1 = cond_mem._psi.copy()
    expected_psi_inv_1 = cond_mem._psi_inv.copy()

    cond_mem.calculate_lambda_tensor(0, scat_inv_2)
    expected_lambd_2 = cond_mem._lambd.copy()
    np.testing.assert_allclose(expected_lambd_2, 2.0 * expected_lambd_1, rtol=1e-12, atol=1e-12)

    for storage_mode in ("numpy", "hdf5"):
        run_dir = str(tmp_path / f"disk_{storage_mode}")
        ph_disk = Phonons(
            forceconstants=fc,
            kpts=[2, 2, 2],
            temperature=300,
            is_classic=False,
            storage=storage_mode,
            folder=run_dir,
        )
        cond_disk = Conductivity(phonons=ph_disk, method="inverse", storage=storage_mode)

        # Direct calls without cache_tag always evaluate the supplied matrix (never stale cache).
        cond_disk.calculate_lambda_tensor(0, scat_inv_1)
        np.testing.assert_allclose(cond_disk._lambd, expected_lambd_1, rtol=1e-12, atol=1e-12)
        cond_disk.calculate_lambda_tensor(0, scat_inv_2)
        np.testing.assert_allclose(cond_disk._lambd, expected_lambd_2, rtol=1e-12, atol=1e-12)
        assert list(cwd_dir.iterdir()) == []

        # Tagged calls persist under folder and isolate distinct tags ('inv' vs 'gamma_evects').
        cond_disk.calculate_lambda_tensor(0, scat_inv_1, cache_tag="inv")
        cond_disk.calculate_lambda_tensor(0, scat_inv_2, cache_tag="gamma_evects")
        assert list(cwd_dir.iterdir()) == []

        # Reload on a fresh Conductivity instance without calling eig again.
        cond_reload = Conductivity(phonons=ph_disk, method="inverse", storage=storage_mode)

        def fail_eig(*args, **kwargs):
            raise AssertionError("expected cached lambda tensor hit")

        with monkeypatch.context() as mp:
            mp.setattr(np.linalg, "eig", fail_eig)
            cond_reload.calculate_lambda_tensor(0, scat_inv_1, cache_tag="inv")
            np.testing.assert_allclose(cond_reload._lambd, expected_lambd_1, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(cond_reload._psi, expected_psi_1, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(cond_reload._psi_inv, expected_psi_inv_1, rtol=1e-12, atol=1e-12)
            cond_reload.calculate_lambda_tensor(0, scat_inv_2, cache_tag="gamma_evects")
            np.testing.assert_allclose(cond_reload._lambd, expected_lambd_2, rtol=1e-12, atol=1e-12)

        # Partial HDF5 group (simulating crash mid-write) or missing completion marker
        # (simulating SIGKILL with all 3 names present) must miss and replace atomically on retry.
        if storage_mode == "hdf5":
            label = (
                "<temperature>/<statistics>/<third_bandwidth>/"
                "<broadening_shape>/<broadening_kernel>/<is_balanced>/"
                "<include_isotopes>/<use_q_symmetry>"
            )
            folder = cond_disk.get_folder_from_label(label)
            h5_path, grp_key = cond_disk._get_hdf5_location("lambda_tensor_partial_0", folder)
            with h5py.File(h5_path, "a") as handle:
                grp = handle.create_group(grp_key)
                grp.create_dataset("lambd", data=np.full_like(expected_lambd_1, -999.0))
                grp.create_dataset("psi", data=np.zeros_like(expected_psi_1))
                grp.create_dataset("psi_inv", data=np.zeros_like(expected_psi_inv_1))
                # Deliberately omit attrs['complete'] = True (simulates SIGKILL mid-write).
            cond_retry = Conductivity(phonons=ph_disk, method="inverse", storage="hdf5")
            cond_retry.calculate_lambda_tensor(0, scat_inv_2, cache_tag="partial")
            np.testing.assert_allclose(cond_retry._lambd, expected_lambd_2, rtol=1e-12, atol=1e-12)
            cond_verify = Conductivity(phonons=ph_disk, method="inverse", storage="hdf5")
            with monkeypatch.context() as mp:
                mp.setattr(np.linalg, "eig", fail_eig)
                cond_verify.calculate_lambda_tensor(0, scat_inv_2, cache_tag="partial")
                np.testing.assert_allclose(cond_verify._lambd, expected_lambd_2, rtol=1e-12, atol=1e-12)

            # KeyboardInterrupt during HDF5 save removes the incomplete group cleanly.
            _, int_grp_key = cond_disk._get_hdf5_location("lambda_tensor_interrupted_0", folder)
            orig_create = h5py.Group.create_dataset

            def interrupt_on_psi_inv(self_grp, name, *args, **kwargs):
                if name == "psi_inv":
                    raise KeyboardInterrupt("simulated SIGINT")
                return orig_create(self_grp, name, *args, **kwargs)

            with monkeypatch.context() as mp:
                mp.setattr(h5py.Group, "create_dataset", interrupt_on_psi_inv)
                with pytest.raises(KeyboardInterrupt):
                    cond_disk._save_lambda_tuple(
                        folder, "interrupted", 0, expected_lambd_1, expected_psi_1, expected_psi_inv_1
                    )
            with h5py.File(h5_path, "r") as handle:
                assert int_grp_key not in handle
        else:
            # KeyboardInterrupt before os.replace cleans up the temporary NPZ archive.
            label = (
                "<temperature>/<statistics>/<third_bandwidth>/"
                "<broadening_shape>/<broadening_kernel>/<is_balanced>/"
                "<include_isotopes>/<use_q_symmetry>"
            )
            folder = cond_disk.get_folder_from_label(label)
            before_files = set(os.listdir(folder)) if os.path.exists(folder) else set()

            def interrupt_replace(src, dst):
                raise KeyboardInterrupt("simulated SIGINT")

            with monkeypatch.context() as mp:
                mp.setattr(os, "replace", interrupt_replace)
                with pytest.raises(KeyboardInterrupt):
                    cond_disk._save_lambda_tuple(
                        folder, "interrupted", 0, expected_lambd_1, expected_psi_1, expected_psi_inv_1
                    )
            after_files = set(os.listdir(folder)) if os.path.exists(folder) else set()
            assert after_files == before_files


def test_frequency_filter_bounds_isolate_storable_and_resume_caches(tmp_path):
    """Changing min_frequency or max_frequency (including min_frequency=None) never reuses stale masks."""
    fc = ForceConstants.from_folder(
        folder="kaldo/tests/si-crystal",
        supercell=[3, 3, 3],
        format="eskm",
        only_second=True,
    )
    shared = str(tmp_path / "freq_bounds")
    proj = str(tmp_path / "proj_bounds")

    ph_default = Phonons(
        forceconstants=fc,
        kpts=[2, 2, 2],
        temperature=300,
        storage="numpy",
        folder=shared,
        projection_output_dir=proj,
    )
    ph_none = Phonons(
        forceconstants=fc,
        kpts=[2, 2, 2],
        temperature=300,
        storage="numpy",
        folder=shared,
        projection_output_dir=proj,
        min_frequency=None,
    )
    ph_high = Phonons(
        forceconstants=fc,
        kpts=[2, 2, 2],
        temperature=300,
        storage="numpy",
        folder=shared,
        projection_output_dir=proj,
        min_frequency=10.0,
    )
    ph_capped = Phonons(
        forceconstants=fc,
        kpts=[2, 2, 2],
        temperature=300,
        storage="numpy",
        folder=shared,
        projection_output_dir=proj,
        max_frequency=10.0,
    )

    assert ph_default.get_folder_from_label("") == f"{shared}/2_2_2"
    assert ph_none.get_folder_from_label("") == f"{shared}/2_2_2/fmin_none"
    assert ph_high.get_folder_from_label("") == f"{shared}/2_2_2/fmin_10.0"
    assert ph_capped.get_folder_from_label("") == f"{shared}/2_2_2/fmax_10.0"
    assert ph_none._projection_resume_dir() == f"{proj}/2_2_2/fmin_none"

    mask_default = ph_default.physical_mode
    mask_none = ph_none.physical_mode
    mask_high = ph_high.physical_mode
    mask_capped = ph_capped.physical_mode

    assert mask_high.sum() < mask_default.sum()
    assert mask_capped.sum() < mask_default.sum()
    assert mask_none.sum() >= mask_default.sum()
    assert not np.array_equal(mask_high, mask_default)
    assert not np.array_equal(mask_capped, mask_default)


def test_projection_resume_dir_separates_polar_nac_on_and_off(tmp_path):
    """Polar active NAC checkpoints live under /nac and never collide with nonpolar or /nac_off."""
    fc_polar = ForceConstants.from_folder(
        folder="kaldo/tests/mgo",
        supercell=[5, 5, 5],
        only_second=True,
        format="qe-d3q",
    )
    fc_polar.second.folder = str(tmp_path / "mgo_sec")
    proj = str(tmp_path / "proj_polar")
    ph_on = Phonons(
        forceconstants=fc_polar,
        kpts=[2, 2, 2],
        temperature=300,
        storage="memory",
        projection_output_dir=proj,
    )
    ph_off = Phonons(
        forceconstants=fc_polar,
        kpts=[2, 2, 2],
        temperature=300,
        storage="memory",
        projection_output_dir=proj,
        is_nac=False,
    )
    assert ph_on._projection_resume_dir() == f"{proj}/2_2_2/nac"
    assert ph_off._projection_resume_dir() == f"{proj}/2_2_2/nac_off"


@pytest.mark.parametrize("storage_mode", ["numpy", "formatted", "hdf5"])
def test_sparse_phase_and_potential_roundtrip_all_disk_formats(tmp_path, storage_mode):
    """_sparse_phase_and_potential reloads cleanly without pickle under numpy, formatted, and hdf5."""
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
        storage=storage_mode,
        folder=str(tmp_path / f"sparse_{storage_mode}"),
    )
    n_ph = ph.n_phonons
    sparse_phase = [[None, None] for _ in range(n_ph)]
    sparse_pot = [[None, None] for _ in range(n_ph)]
    idx = np.array([[0, 1], [2, 3]], dtype=np.int64)
    shape = [n_ph, n_ph]
    sparse_phase[3][0] = tf.SparseTensor(indices=idx, values=np.array([1.25, 0.5]), dense_shape=shape)
    sparse_pot[3][0] = tf.SparseTensor(indices=idx, values=np.array([2.5, -0.75]), dense_shape=shape)

    folder = ph.get_folder_from_label("<third_bandwidth>/<broadening_shape>/<broadening_kernel>/<use_q_symmetry>")
    ph._save_property("_sparse_phase_and_potential", folder, (sparse_phase, sparse_pot), format=storage_mode)
    restored_phase, restored_pot = ph._load_property("_sparse_phase_and_potential", folder, format=storage_mode)

    assert restored_phase[0] == [None, None]
    assert restored_phase[3][1] is None
    np.testing.assert_array_equal(restored_phase[3][0].indices.numpy(), idx)
    np.testing.assert_allclose(restored_phase[3][0].values.numpy(), [1.25, 0.5], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(restored_pot[3][0].values.numpy(), [2.5, -0.75], rtol=0.0, atol=0.0)
