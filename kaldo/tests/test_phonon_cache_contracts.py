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

    np.testing.assert_allclose(phonons.bandwidth, [[1.1, 2.2, 3.3]])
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
