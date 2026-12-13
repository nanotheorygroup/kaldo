"""Disk round trip of the sparse phase-space and potential tensors.

``_sparse_phase_and_potential`` is stored as per-mode NumPy records whatever
the requested storage, so a fresh ``Phonons`` sharing the cache folder must
reload it instead of projecting again, under every disk storage option.
"""
from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf

from kaldo.forceconstants import ForceConstants
from kaldo.phonons import Phonons

_TESTS = Path(__file__).resolve().parent
_SPARSE_LABEL = "<third_bandwidth>/<broadening_shape>/<broadening_kernel>/<use_q_symmetry>"


@pytest.fixture(scope="module")
def amorphous_forceconstants() -> ForceConstants:
    """32-atom a-Si Tersoff IFC2/IFC3 at Gamma."""
    return ForceConstants.from_folder(
        folder=str(_TESTS / "data" / "input" / "amorphous-si-tersoff-32"), format="numpy",
        supercell=(1, 1, 1), third_supercell=(1, 1, 1), is_acoustic_sum=True,
    )


@pytest.fixture(scope="module")
def crystal_forceconstants() -> ForceConstants:
    """Crystalline Si from a 3x3x3 eskm supercell."""
    return ForceConstants.from_folder(folder=str(_TESTS / "si-crystal"), supercell=(3, 3, 3), format="eskm")


def _phonons(forceconstants: ForceConstants, system: str, storage: str) -> Phonons:
    """Phonons at 300 K with a fixed Gaussian width of 0.05 eV expressed in THz."""
    options = dict(
        forceconstants=forceconstants, temperature=300.0, third_bandwidth=0.05 / 4.135,
        broadening_shape="gauss", storage=storage, folder="cache",
    )
    if system == "crystal":
        options["kpts"] = (2, 2, 2)
    return Phonons(**options)


def _assert_same_sparse(original, reloaded) -> None:
    """Indices, values, and shapes agree exactly for every mode and channel."""
    assert len(original) == len(reloaded)
    for original_channels, reloaded_channels in zip(original, reloaded):
        assert len(original_channels) == len(reloaded_channels)
        for original_tensor, reloaded_tensor in zip(original_channels, reloaded_channels):
            if original_tensor is None:
                assert reloaded_tensor is None
                continue
            assert isinstance(reloaded_tensor, tf.SparseTensor)
            np.testing.assert_array_equal(original_tensor.indices, reloaded_tensor.indices)
            np.testing.assert_array_equal(original_tensor.values, reloaded_tensor.values)
            np.testing.assert_array_equal(original_tensor.dense_shape, reloaded_tensor.dense_shape)


@pytest.mark.parametrize("storage", ["numpy", "formatted", "hdf5"])
@pytest.mark.parametrize("system", ["amorphous", "crystal"])
def test_sparse_tensors_reload_from_disk_without_projection(
    request, monkeypatch, tmp_path, system, storage,
):
    forceconstants = request.getfixturevalue(f"{system}_forceconstants")
    monkeypatch.chdir(tmp_path)
    phonons = _phonons(forceconstants, system, storage)
    phases, potentials = phonons.sparse_phase, phonons.sparse_potential
    folder = Path(phonons.get_folder_from_label(_SPARSE_LABEL))
    assert (folder / "_sparse_phase_and_potential_mu_list.npy").is_file()

    def _no_projection(self):
        raise AssertionError("sparse tensors were projected again despite a cache on disk")

    monkeypatch.setattr(Phonons, "_project_amorphous", _no_projection)
    monkeypatch.setattr(Phonons, "_project_crystal", _no_projection)
    fresh = _phonons(forceconstants, system, storage)
    _assert_same_sparse(phases, fresh.sparse_phase)
    _assert_same_sparse(potentials, fresh.sparse_potential)


def test_memory_storage_ignores_sparse_cache_on_disk(amorphous_forceconstants, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    _phonons(amorphous_forceconstants, "amorphous", "numpy").sparse_phase
    memory = _phonons(amorphous_forceconstants, "amorphous", "memory")
    folder = memory.get_folder_from_label(_SPARSE_LABEL)
    with pytest.raises(KeyError):
        memory._load_property("_sparse_phase_and_potential", folder, format="memory")
