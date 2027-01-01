"""The option ``Phonons(linewidth_precision=...)``: folders, stored triplets and where it does not exist."""

import numpy as np
import pytest

from kaldo.conductivity import Conductivity
from kaldo.forceconstants import ForceConstants
from kaldo.phonons import Phonons
from kaldo.tests.test_amorphous_streaming_projection import _make_synthetic_amorphous_fc


@pytest.fixture(scope="module")
def forceconstants():
    return _make_synthetic_amorphous_fc(seed=23, n_atoms=6)


def _phonons(forceconstants, precision, **options):
    settings = dict(temperature=300, third_bandwidth=0.25, storage="memory")
    return Phonons(forceconstants=forceconstants, linewidth_precision=precision, **{**settings, **options})


def test_each_precision_has_its_own_folder(forceconstants, tmp_path):
    options = dict(storage="numpy", folder=str(tmp_path / "run"))
    double = _phonons(forceconstants, "fp64", **options)
    double.sparse_phase  # stores the triplets, in double precision
    results = {name: _phonons(forceconstants, name, **options).bandwidth for name in ("fp64", "fp32")}
    assert not np.array_equal(results["fp64"], results["fp32"])
    np.testing.assert_allclose(results["fp32"], results["fp64"], rtol=1e-5)
    for name, expected in results.items():
        np.testing.assert_array_equal(_phonons(forceconstants, name, **options).bandwidth, expected)


def test_only_the_new_precision_changes_the_folder_name(forceconstants):
    label = "<temperature>/<is_balanced>/<linewidth_precision>"
    assert _phonons(forceconstants, "fp64")._get_folder_path_components(label) == ["300"]
    assert _phonons(forceconstants, "fp32")._get_folder_path_components(label) == ["300", "fp32"]


def test_conductivity_is_stored_by_precision(forceconstants):
    folders = {
        Conductivity(phonons=_phonons(forceconstants, name), method="qhgk").get_folder_from_label(
            "<temperature>/<linewidth_precision>/<method>")
        for name in ("fp64", "fp32")
    }
    assert len(folders) == 2


@pytest.mark.parametrize("options", [dict(is_balanced=True), dict(kpts=(2, 2, 2))])
def test_single_precision_is_refused_where_it_does_not_exist(forceconstants, options):
    with pytest.raises(ValueError, match="only for amorphous systems"):
        _phonons(forceconstants, "fp32", **options)


def test_single_precision_is_refused_for_a_crystal():
    crystal = ForceConstants.from_folder("kaldo/tests/si-crystal", supercell=[3, 3, 3], format="eskm")
    with pytest.raises(ValueError, match="only for amorphous systems"):
        _phonons(crystal, "fp32")


def test_unknown_precision_is_refused(forceconstants):
    with pytest.raises(ValueError, match="linewidth_precision"):
        _phonons(forceconstants, "fp16")


def test_scattering_tensor_is_refused_in_single_precision(forceconstants):
    with pytest.raises(ValueError, match="scattering tensor"):
        _phonons(forceconstants, "fp32")._ps_gamma_and_gamma_tensor
