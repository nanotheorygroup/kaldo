"""Cache reuse must preserve the physical request and leave its inputs untouched."""

from pathlib import Path

import numpy as np
import pytest

from kaldo.forceconstants import ForceConstants
from kaldo.conductivity import Conductivity
from kaldo.observables.harmonic_with_q import HarmonicWithQ, _HarmonicIFCInterpolation
from kaldo.observables.harmonic_with_q_temp import HarmonicWithQTemp
from kaldo.phonons import Phonons

_FIXTURE = Path(__file__).parent / "data" / "input" / "amorphous-si-tersoff-32"


@pytest.fixture
def forceconstants():
    return ForceConstants.from_folder(
        folder=str(_FIXTURE), format="numpy", supercell=(1, 1, 1),
        is_acoustic_sum=True, only_second=True,
    )


def test_total_bandwidth_does_not_mutate_anharmonic_results():
    phonons = object.__new__(Phonons)
    phonons.storage = "memory"
    phonons.include_isotopes = True
    phonons.n_k_points, phonons.n_modes = 1, 3
    reduced = np.array([[0., 1.], [0., 2.], [0., 3.]])
    phonons._lazy___ps_and_gamma = reduced
    phonons._lazy__isotopic_bandwidth = np.array([[.1, .2, .3]])
    before = reduced.copy()

    # Bandwidths are in THz; anharmonic + isotopic sum is exact to float64 roundoff.
    np.testing.assert_allclose(phonons.bandwidth, [[1.1, 2.2, 3.3]], rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(reduced, before)
    np.testing.assert_array_equal(phonons.anharmonic_bandwidth, [[1., 2., 3.]])


def test_amorphous_isotopic_bandwidth_returns_zero_array(forceconstants):
    phonons = Phonons(forceconstants, temperature=300., storage="memory")
    np.testing.assert_array_equal(phonons.isotopic_bandwidth, np.zeros((1, phonons.n_modes)))


@pytest.mark.parametrize("owner", ["mesh", "single-q"])
def test_fractional_temperatures_do_not_share_populations(forceconstants, tmp_path, owner):
    def calculation(temperature, storage):
        if owner == "mesh":
            return Phonons(forceconstants, temperature=temperature, storage=storage, folder=str(tmp_path))
        return HarmonicWithQTemp(
            temperature, False, q_point=np.zeros(3), second=forceconstants.second,
            storage=storage, folder=str(tmp_path), is_amorphous=True,
        )

    first = calculation(300.1, "numpy").population
    cached = calculation(300.9, "numpy").population
    expected = calculation(300.9, "memory").population
    assert not np.allclose(first, expected, rtol=1e-6, atol=0)
    np.testing.assert_allclose(cached, expected, rtol=1e-12, atol=0)


@pytest.mark.parametrize("window", [dict(max_frequency=0.), dict(min_frequency=100.)])
def test_frequency_window_does_not_reuse_another_physical_mask(forceconstants, tmp_path, window):
    first = Phonons(forceconstants, temperature=300., storage="numpy", folder=str(tmp_path))
    assert first.physical_mode.any()
    restricted = Phonons(forceconstants, temperature=300., storage="numpy", folder=str(tmp_path), **window)
    assert not restricted.physical_mode.any()
    assert restricted.get_folder_from_label("<third_bandwidth>") != first.get_folder_from_label("<third_bandwidth>")


@pytest.mark.parametrize("owner", ["mesh", "single-q"])
@pytest.mark.parametrize("change", ["masses", "ifc2"])
def test_changed_harmonic_source_does_not_load_old_frequencies(forceconstants, tmp_path, owner, change):
    def calculation(storage):
        if owner == "mesh":
            return Phonons(forceconstants, temperature=300., storage=storage, folder=str(tmp_path))
        return HarmonicWithQ(
            q_point=np.zeros(3), second=forceconstants.second, storage=storage,
            folder=str(tmp_path), is_amorphous=True,
        )

    first = calculation("numpy").frequency
    if change == "masses":
        atoms = forceconstants.second.atoms
        atoms.set_masses(4 * atoms.get_masses())
    else:
        forceconstants.second.value = 4 * forceconstants.second.value
    expected = calculation("memory").frequency
    assert not np.allclose(first, expected, rtol=1e-6, atol=1e-10)
    np.testing.assert_allclose(calculation("numpy").frequency, expected, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("change", ["dtype", "positions", "cell", "pbc"])
def test_fourier_plan_refreshes_when_its_source_changes(forceconstants, change):
    second = forceconstants.second

    def harmonic():
        return HarmonicWithQ(q_point=np.zeros(3), second=second, storage="memory", is_amorphous=True)

    old_plan = harmonic()._get_ifc_interpolation_plan()
    if change == "dtype":
        second.value = second.value.view(np.int64).copy()
    elif change == "positions":
        second.atoms.positions[1, 0] += .1
    elif change == "cell":
        second.atoms.cell[0] *= 1.1
    else:
        second.atoms.pbc = False
    current = harmonic()._get_ifc_interpolation_plan()
    assert current is not old_plan
    expected = _HarmonicIFCInterpolation.build(second, "auto")
    for actual_matrix, expected_matrix in zip(current.matrices(np.zeros(3)), expected.matrices(np.zeros(3))):
        np.testing.assert_allclose(actual_matrix, expected_matrix, rtol=1e-12, atol=1e-10)


def test_changed_ifc3_does_not_load_old_linewidths(forceconstants, tmp_path):
    forceconstants._third = ForceConstants.from_folder(
        folder=str(_FIXTURE), format="numpy", supercell=(1, 1, 1),
    ).third

    def calculation(storage):
        return Phonons(forceconstants, temperature=300., third_bandwidth=.05 / 4.135,
                       storage=storage, folder=str(tmp_path))

    first = calculation("numpy").anharmonic_bandwidth
    replacement = forceconstants.third.value.copy()
    replacement.data *= 2
    forceconstants.third.value = replacement
    expected = calculation("memory").anharmonic_bandwidth
    np.testing.assert_allclose(expected, 4 * first, rtol=1e-10, atol=1e-13)
    np.testing.assert_allclose(calculation("numpy").anharmonic_bandwidth, expected, rtol=1e-10, atol=1e-13)


def test_mesh_order_does_not_share_cached_row_order(tmp_path):
    forceconstants = ForceConstants.from_folder(
        folder=str(Path(__file__).parent / "si-crystal"), supercell=(3, 3, 3), format="eskm", only_second=True,
    )

    def calculation(order, storage):
        return Phonons(forceconstants, kpts=(2, 3, 1), grid_type=order, temperature=300.,
                       storage=storage, folder=str(tmp_path))

    first = calculation("C", "numpy").frequency
    expected = calculation("F", "memory").frequency
    assert not np.allclose(first, expected, rtol=1e-6, atol=1e-10)
    np.testing.assert_allclose(calculation("F", "numpy").frequency, expected, rtol=1e-10, atol=1e-10)


def test_anharmonic_namespace_resolves_lazy_ifc3_before_source_identity(tmp_path):
    class LazyForceConstants(ForceConstants):
        @property
        def third(self):
            self._third = self.available_third
            return self._third

    loaded = ForceConstants.from_folder(folder=str(_FIXTURE), format="numpy", supercell=(1, 1, 1))
    lazy = object.__new__(LazyForceConstants)
    lazy.__dict__.update(loaded.__dict__)
    lazy.available_third, lazy._third = loaded.third, None
    phonons = Phonons(lazy, temperature=300., folder=str(tmp_path), storage="numpy")
    label = "<third_bandwidth>/<broadening_shape>/<broadening_cutoff>/<broadening_kernel>/<use_q_symmetry>"
    assert lazy._third is None
    first = phonons.get_folder_from_label(label)
    assert lazy._third is lazy.available_third
    assert first == phonons.get_folder_from_label(label)


@pytest.mark.parametrize("options", [
    dict(broadening_shape="lorentz"),
    dict(diffusivity_shape="gauss"),
    dict(is_diffusivity_including_antiresonant=True),
])
def test_transport_cache_distinguishes_scattering_and_diffusivity_settings(tmp_path, options):
    forceconstants = ForceConstants.from_folder(folder=str(_FIXTURE), format="numpy", supercell=(1, 1, 1))

    def result(storage, **settings):
        shape = settings.pop("broadening_shape", "gauss")
        phonons = Phonons(forceconstants, temperature=300., third_bandwidth=.05 / 4.135,
                          broadening_shape=shape, storage=storage, folder=str(tmp_path))
        return Conductivity(phonons, method="qhgk", storage=storage, **settings).conductivity

    first = result("numpy")
    expected = result("memory", **options)
    assert not np.allclose(first, expected, rtol=1e-6, atol=1e-12)
    np.testing.assert_allclose(result("numpy", **options), expected, rtol=1e-10, atol=1e-12)


def test_qhgk_diffusivity_is_available_after_loading_cached_conductivity(forceconstants, tmp_path):
    def calculation():
        phonons = Phonons(forceconstants, temperature=300., storage="numpy", folder=str(tmp_path))
        return Conductivity(phonons, method="qhgk", diffusivity_bandwidth=.1, storage="numpy")

    first = calculation()
    first.conductivity
    expected = first._diffusivity.copy()
    fresh = calculation()
    fresh.conductivity  # Reading the conductivity file does not recreate its in-memory co-result.
    actual = fresh.diffusivity
    assert isinstance(actual, np.ndarray)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("property_name,shape", [("conductivity", (4, 3, 3)), ("mean_free_path", (4, 3))])
def test_formatted_transport_round_trip_preserves_every_mode(tmp_path, property_name, shape):
    conductivity = object.__new__(Conductivity)
    conductivity.n_phonons = shape[0]
    values = np.arange(1, np.prod(shape) + 1, dtype=float).reshape(shape)
    folder = str(tmp_path / "transport")
    conductivity._save_property(property_name, folder, values, format="formatted")
    actual = conductivity._load_property(property_name, folder, format="formatted")
    np.testing.assert_array_equal(actual, values)


def test_tdep_smearing_prefactor_uses_full_precision_in_cache_path(forceconstants, tmp_path):
    """Distinct TDEP smearing prefactors near 1.0 must not collapse via %g formatting."""
    first = Phonons(
        forceconstants, temperature=300., broadening_kernel="tdep",
        smearing_prefactor=1.000001, storage="numpy", folder=str(tmp_path),
    )
    second = Phonons(
        forceconstants, temperature=300., broadening_kernel="tdep",
        smearing_prefactor=1.000002, storage="numpy", folder=str(tmp_path),
    )
    assert first.get_folder_from_label("<broadening_kernel>") != second.get_folder_from_label("<broadening_kernel>")


def test_harmonic_cache_key_tracks_nac_direction_at_gamma_only_and_is_unversioned(tmp_path):
    """Single-q NAC direction enters the Gamma cache key only; off-Gamma shares the key."""
    mgo_fc = ForceConstants.from_folder(
        folder=str(Path(__file__).parent / "mgo"), supercell=[5, 5, 5], only_second=True, format="qe-d3q",
    )
    second = mgo_fc.second
    second.folder = str(tmp_path)

    g_x = HarmonicWithQ(np.zeros(3), second, storage="memory", nac_q_direction=(1, 0, 0))
    g_y = HarmonicWithQ(np.zeros(3), second, storage="memory", nac_q_direction=(0, 1, 0))
    g_img_x = HarmonicWithQ(np.array([1.0, 0.0, 0.0]), second, storage="memory", nac_q_direction=(1, 0, 0))
    g_img_y = HarmonicWithQ(np.array([1.0, 0.0, 0.0]), second, storage="memory", nac_q_direction=(0, 1, 0))
    g_bvk_explicit = HarmonicWithQ(
        np.zeros(3), second, storage="memory", nac_q_direction=(1, 0, 0),
        nac_bvk_supercell_matrix=np.diag(second.supercell),
    )
    assert not g_x.ifc_cache_key.startswith(("v2_", "v3_", "v4_", "v5_"))
    assert g_x.ifc_cache_key != g_y.ifc_cache_key
    assert g_img_x.ifc_cache_key == g_x.ifc_cache_key
    assert g_img_x.ifc_cache_key != g_img_y.ifc_cache_key
    assert g_bvk_explicit.ifc_cache_key == g_x.ifc_cache_key

    q_x = HarmonicWithQ(np.array([0.2, 0.0, 0.0]), second, storage="memory", nac_q_direction=(1, 0, 0))
    q_y = HarmonicWithQ(np.array([0.2, 0.0, 0.0]), second, storage="memory", nac_q_direction=(0, 1, 0))
    assert q_x.ifc_cache_key == q_y.ifc_cache_key

    ph_off = Phonons(mgo_fc, kpts=(1, 1, 1), temperature=300., storage="memory", is_nac=np.bool_(False))
    cond_off = Conductivity(phonons=ph_off, method="qhgk", storage="memory")
    assert "/nac_off/" in ph_off._add_grid_components("root")
    assert "/nac_off/" in cond_off._add_grid_components("root")


def test_phonons_ifc_cache_key_memoizes_ifc3_digest(forceconstants, tmp_path, monkeypatch):
    """Repeated ifc_cache_key reads must hash third.value once until replaced."""
    import kaldo.observables.thirdorder as thirdorder_module

    forceconstants._third = ForceConstants.from_folder(
        folder=str(_FIXTURE), format="numpy", supercell=(1, 1, 1),
    ).third
    calls = []
    original = thirdorder_module._ifc3_source_digest

    def counting(value):
        calls.append(1)
        return original(value)

    monkeypatch.setattr(thirdorder_module, "_ifc3_source_digest", counting)
    phonons = Phonons(forceconstants, temperature=300., storage="memory", folder=str(tmp_path))
    first = phonons.ifc_cache_key
    second = phonons.ifc_cache_key
    assert first == second
    assert len(calls) == 1
    assert not first.startswith(("v4_", "v5_"))


def test_harmonic_cache_key_matches_runtime_nac_directional_tolerance_and_velocity_stencil(tmp_path):
    """Near-Gamma points inside the NAC runtime tolerance or velocity stencil split by direction."""
    from kaldo.controllers.nac import NAC_VELOCITY_DIRECTIONS_CART, NAC_VELOCITY_Q_LENGTH
    import ase.units as units

    mgo_fc = ForceConstants.from_folder(
        folder=str(Path(__file__).parent / "mgo"), supercell=[5, 5, 5], only_second=True, format="qe-d3q",
    )
    second = mgo_fc.second
    second.folder = str(tmp_path)

    # Near-Gamma point inside QE/Gonze runtime tolerance: warm/cold disk caches must not collide.
    q_near = np.array([1e-8, 0.0, 0.0])
    folder = str(tmp_path / "mgo_near_gamma")
    near_x = HarmonicWithQ(q_near, second, folder=folder, storage="numpy", nac_q_direction=(1, 0, 0))
    near_y = HarmonicWithQ(q_near, second, folder=folder, storage="numpy", nac_q_direction=(0, 1, 0))
    near_x.storage = "numpy"
    near_y.storage = "numpy"
    assert near_x.ifc_cache_key != near_y.ifc_cache_key
    _ = near_x.frequency
    cold_y = HarmonicWithQ(q_near, second, storage="memory", nac_q_direction=(0, 1, 0)).frequency
    np.testing.assert_allclose(near_y.frequency, cold_y, rtol=1e-12, atol=1e-12)

    # Point whose velocity finite-difference stencil lands on Gamma must also track nac_q_direction.
    static_data = near_x._nac_precomputed["static_data"]
    d0 = np.asarray(NAC_VELOCITY_DIRECTIONS_CART[0], dtype=float)
    dq_red = static_data["primitive_cell"] @ (d0 / np.linalg.norm(d0) * NAC_VELOCITY_Q_LENGTH) / units.Bohr
    st_x = HarmonicWithQ(dq_red, second, storage="memory", nac_q_direction=(1, 0, 0))
    st_y = HarmonicWithQ(dq_red, second, storage="memory", nac_q_direction=(0, 1, 0))
    assert st_x.ifc_cache_key != st_y.ifc_cache_key

    # Ordinary off-Gamma point stays direction-independent.
    off_x = HarmonicWithQ(np.array([0.2, 0.0, 0.0]), second, storage="memory", nac_q_direction=(1, 0, 0))
    off_y = HarmonicWithQ(np.array([0.2, 0.0, 0.0]), second, storage="memory", nac_q_direction=(0, 1, 0))
    assert off_x.ifc_cache_key == off_y.ifc_cache_key


def test_inplace_ifc3_mutation_invalidates_fresh_phonons_disk_cache(tmp_path):
    """In-place edits of third.value.data must miss old disk caches for a fresh Phonons."""
    fc = ForceConstants.from_folder(folder=str(_FIXTURE), format="numpy", supercell=(1, 1, 1))
    folder = str(tmp_path / "inplace")
    opts = dict(temperature=300., third_bandwidth=0.05 / 4.135, storage="numpy", folder=folder)

    first = Phonons(fc, **opts)
    bw_first = np.asarray(first.bandwidth).copy()

    # Double IFC3 in place (same COO object and same data array) -> linewidth quadruples.
    fc.third.value.data *= 2.0
    second_run = Phonons(fc, **opts)
    assert second_run.ifc_cache_key != first.ifc_cache_key
    bw_second = np.asarray(second_run.bandwidth)
    cold_second = np.asarray(
        Phonons(fc, temperature=300., third_bandwidth=0.05 / 4.135, storage="memory").bandwidth
    )
    # Bandwidths reach ~63 THz; allow float64 roundoff across cached vs fresh eigensolve.
    np.testing.assert_allclose(bw_second, cold_second, rtol=1e-11, atol=1e-11)
    assert float(np.max(bw_second)) > 3.5 * float(np.max(bw_first))

    # Reassigning IFC2 refreshes the harmonic digest and misses the old cache.
    freq_before = np.asarray(second_run.frequency).copy()
    fc.second.value = fc.second.value * 2.0
    third_run = Phonons(fc, **opts)
    assert third_run.ifc_cache_key != second_run.ifc_cache_key
    freq_after = np.asarray(third_run.frequency)
    np.testing.assert_allclose(freq_after, freq_before * np.sqrt(2.0), rtol=1e-11, atol=1e-11)


def test_harmonic_cache_key_tracks_effective_nac_factor_and_qe_masses(tmp_path):
    """Changing atoms.info['nac_factor'] misses cached Gonze frequencies, while defaults share one key."""
    from dataclasses import replace
    from ase import Atoms
    import ase.units as units
    from kaldo.observables.secondorder import SecondOrder

    def make_polar_second(folder, nac_factor=None):
        atoms = Atoms(
            "NaCl",
            positions=[[0.0, 0.0, 0.0], [2.82, 0.0, 0.0]],
            cell=np.eye(3) * 5.64,
            pbc=True,
        )
        atoms.info["dielectric"] = np.eye(3) * 2.4
        atoms.set_array(
            "charges",
            np.array([np.eye(3) * 1.1, -np.eye(3) * 1.1], dtype=np.float64),
        )
        if nac_factor is not None:
            atoms.info["nac_factor"] = nac_factor
        value = np.zeros((1, 2, 3, 8, 2, 3), dtype=np.float64)
        for atom in range(2):
            for axis in range(3):
                value[0, atom, axis, 0, atom, axis] = 10.0
                value[0, atom, axis, 0, 1 - atom, axis] = -10.0
        return SecondOrder.from_supercell(
            atoms=atoms,
            grid_type="C",
            supercell=(2, 2, 2),
            value=value,
            is_acoustic_sum=True,
            folder=str(folder),
        )

    q_point = np.array([0.08, 0.01, 0.03], dtype=np.float64)
    shared_hwq = str(tmp_path / "hwq_shared")

    second_default = make_polar_second(tmp_path / "sec_default")
    second_explicit = make_polar_second(
        tmp_path / "sec_explicit", nac_factor=units.Hartree * units.Bohr
    )
    second_doubled = make_polar_second(
        tmp_path / "sec_doubled", nac_factor=2.0 * units.Hartree * units.Bohr
    )

    hwq_default = HarmonicWithQ(q_point, second_default, folder=shared_hwq, storage="numpy")
    hwq_explicit = HarmonicWithQ(q_point, second_explicit, folder=shared_hwq, storage="numpy")
    hwq_doubled = HarmonicWithQ(q_point, second_doubled, folder=shared_hwq, storage="numpy")
    hwq_default.storage = "numpy"
    hwq_doubled.storage = "numpy"

    assert hwq_explicit.ifc_cache_key == hwq_default.ifc_cache_key
    assert hwq_doubled.ifc_cache_key != hwq_default.ifc_cache_key

    freq_default = np.asarray(hwq_default.frequency).copy()
    freq_doubled = np.asarray(hwq_doubled.frequency).copy()
    cold_doubled = np.asarray(
        HarmonicWithQ(q_point, second_doubled, storage="memory").frequency
    )
    assert float(np.max(np.abs(freq_doubled - freq_default))) > 0.1
    np.testing.assert_allclose(freq_doubled, cold_doubled, rtol=1e-12, atol=1e-12)

    # QE q2r ignores atoms.info["nac_factor"] but uses qe_header masses.
    mgo_fc = ForceConstants.from_folder(
        folder=str(Path(__file__).parent / "mgo"),
        supercell=[5, 5, 5],
        only_second=True,
        format="qe-d3q",
    )
    mgo_second = mgo_fc.second
    mgo_second.folder = str(tmp_path / "mgo_sec")
    key_base = HarmonicWithQ(q_point, mgo_second, storage="memory").ifc_cache_key
    mgo_second.atoms.info["nac_factor"] = 2.0 * units.Hartree * units.Bohr
    key_with_factor = HarmonicWithQ(q_point, mgo_second, storage="memory").ifc_cache_key
    assert key_with_factor == key_base

    header = mgo_second._qe_q2r_header
    mgo_second._qe_q2r_header = replace(
        header, type_masses_amu=header.type_masses_amu * 1.5
    )
    key_with_mass = HarmonicWithQ(q_point, mgo_second, storage="memory").ifc_cache_key
    assert key_with_mass != key_base
