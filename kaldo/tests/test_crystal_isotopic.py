"""
Unit and regression test for the kaldo package.
"""

# Import package, test suite, and other packages as needed
from kaldo.forceconstants import ForceConstants
import numpy as np
from kaldo.phonons import Phonons
from kaldo.conductivity import Conductivity
import pytest


@pytest.fixture(scope="session")
def phonons():
    print("Preparing phonons object.")
    forceconstants = ForceConstants.from_folder(folder="kaldo/tests/si-crystal", supercell=[3, 3, 3], format="eskm")
    phonons = Phonons(
        forceconstants=forceconstants,
        kpts=[5, 5, 5],
        is_classic=False,
        temperature=300,
        include_isotopes=True,
        third_bandwidth=0.5,  # fixed: gauge-invariant regression config (#290)
        storage="memory",
    )
    return phonons


def test_qhgk_conductivity(phonons):
    cond = Conductivity(phonons=phonons, method="qhgk", storage="memory",
                        diffusivity_bandwidth=1.0).conductivity.sum(axis=0)
    cond = np.abs(np.mean(cond.diagonal()))
    np.testing.assert_allclose(cond, 2.993298, rtol=5e-3, atol=0.0)


def test_rta_conductivity(phonons):
    cond = np.abs(
        np.mean(Conductivity(phonons=phonons, method="rta", storage="memory").conductivity.sum(axis=0).diagonal())
    )
    np.testing.assert_allclose(cond, 187.558456, rtol=5e-3, atol=0.0)


def test_isotopic_bandwidth_amorphous_returns_zeros():
    """include_isotopes=True on an amorphous system returns zero array with shape (n_k_points, n_modes)."""
    fc = ForceConstants.from_folder(folder="kaldo/tests/si-amorphous", format="eskm", only_second=True)
    ph = Phonons(
        forceconstants=fc,
        temperature=300,
        include_isotopes=True,
        storage="memory",
    )
    iso_bw = ph.isotopic_bandwidth
    assert iso_bw.shape == (ph.n_k_points, ph.n_modes)
    np.testing.assert_array_equal(iso_bw, 0.0)


def test_isotopic_bandwidth_rejects_invalid_broadening_shape():
    """Unknown broadening_shape raises ValueError instead of crashing with UnboundLocalError."""
    fc = ForceConstants.from_folder(
        folder="kaldo/tests/si-crystal", supercell=[3, 3, 3], format="eskm", only_second=True
    )
    ph = Phonons(
        forceconstants=fc,
        kpts=[2, 2, 2],
        temperature=300,
        include_isotopes=True,
        third_bandwidth=0.5,
        broadening_shape="invalid_shape",
        g_factor=np.array([1e-4, 1e-4]),
        storage="memory",
    )
    with pytest.raises(ValueError, match="broadening_shape"):
        _ = ph.isotopic_bandwidth


def test_isotopic_bandwidth_disk_cache_isolates_broadening_shape(tmp_path):
    """Reusing one folder across broadening_shape='gauss' and 'lorentz' does not reload stale isotopic_bandwidth."""
    fc = ForceConstants.from_folder(
        folder="kaldo/tests/si-crystal", supercell=[3, 3, 3], format="eskm", only_second=True
    )
    shared = str(tmp_path / "iso_shared")
    g_fac = np.array([1e-4, 1e-4])
    ph_gauss = Phonons(
        forceconstants=fc,
        kpts=[2, 2, 2],
        temperature=300,
        include_isotopes=True,
        third_bandwidth=0.5,
        broadening_shape="gauss",
        g_factor=g_fac,
        folder=shared,
        storage="formatted",
    )
    ph_lorentz = Phonons(
        forceconstants=fc,
        kpts=[2, 2, 2],
        temperature=300,
        include_isotopes=True,
        third_bandwidth=0.5,
        broadening_shape="lorentz",
        g_factor=g_fac,
        folder=shared,
        storage="formatted",
    )
    ph_lorentz_fresh = Phonons(
        forceconstants=fc,
        kpts=[2, 2, 2],
        temperature=300,
        include_isotopes=True,
        third_bandwidth=0.5,
        broadening_shape="lorentz",
        g_factor=g_fac,
        folder=str(tmp_path / "iso_fresh"),
        storage="formatted",
    )
    bw_gauss = ph_gauss.isotopic_bandwidth
    bw_lorentz = ph_lorentz.isotopic_bandwidth
    bw_lorentz_fresh = ph_lorentz_fresh.isotopic_bandwidth
    assert ph_gauss.get_folder_from_label("<third_bandwidth>/<broadening_shape>") == f"{shared}/2_2_2/tb_0.5"
    assert (
        ph_lorentz.get_folder_from_label("<third_bandwidth>/<broadening_shape>")
        == f"{shared}/2_2_2/tb_0.5/br_lorentz"
    )
    np.testing.assert_allclose(bw_lorentz, bw_lorentz_fresh, rtol=1e-12, atol=0.0)
    assert not np.allclose(bw_lorentz, bw_gauss)
