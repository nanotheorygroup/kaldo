"""``Phonons.at_conditions``: several temperatures and statistics from one projection."""

import numpy as np
import pytest

import kaldo.controllers.amorphous_projection as amorphous_projection
import kaldo.controllers.amorphous_qhgk as amorphous_qhgk
from kaldo.conductivity import Conductivity
from kaldo.forceconstants import ForceConstants
from kaldo.observables import harmonic_with_q
from kaldo.observables.harmonic_with_q import HarmonicWithQ
from kaldo.phonons import Phonons
from kaldo.tests.test_amorphous_streaming_projection import _make_synthetic_amorphous_fc

CONDITIONS = [(300, "quantum"), (300, "classical"), (100, "quantum")]


@pytest.fixture(scope="module")
def forceconstants():
    return _make_synthetic_amorphous_fc(seed=31, n_atoms=6)


def _phonons(forceconstants, **options):
    settings = dict(temperature=300, third_bandwidth=0.25, storage="memory")
    return Phonons(forceconstants=forceconstants, **{**settings, **options})


def _alone(forceconstants, temperature, statistics, **options):
    return _phonons(forceconstants, temperature=temperature, is_classic=statistics == "classical", **options)


@pytest.fixture
def projections(monkeypatch):
    """The number of population sets of each projection."""
    sizes, project = [], amorphous_projection.project_processes

    def counted(triplets, vibrations, populations, *others, **options):
        sizes.append(populations.shape[1])
        return project(triplets, vibrations, populations, *others, **options)

    monkeypatch.setattr(amorphous_projection, "project_processes", counted)
    return sizes


@pytest.mark.parametrize("storage", ["memory", "formatted", "hdf5"])
def test_one_projection_gives_the_results_of_separate_objects(forceconstants, storage, tmp_path, projections):
    together = dict(storage=storage, folder=str(tmp_path / "together"))
    others = _phonons(forceconstants, **together).at_conditions(CONDITIONS)
    widths = [other.bandwidth for other in others]
    kappas = [Conductivity(phonons=other, method="qhgk", storage="memory").conductivity for other in others]
    assert projections == [3]
    for condition, width, kappa in zip(CONDITIONS, widths, kappas):
        alone = _alone(forceconstants, *condition, storage=storage, folder=str(tmp_path / "alone"))
        np.testing.assert_allclose(width, alone.bandwidth, rtol=1e-11)
        expected = Conductivity(phonons=alone, method="qhgk", storage="memory").conductivity
        np.testing.assert_allclose(kappa, expected, rtol=2e-7, atol=1e-12)  # stored as float32


def test_the_flux_is_calculated_once_for_all_conditions(forceconstants, monkeypatch):
    calls, rows = [], amorphous_qhgk.FluxOperators.rows
    monkeypatch.setattr(amorphous_qhgk.FluxOperators, "rows", lambda *args: calls.append(args[1:]) or rows(*args))
    counts = []
    for other in _phonons(forceconstants).at_conditions(CONDITIONS):
        Conductivity(phonons=other, method="qhgk", storage="memory").conductivity
        counts.append(len(calls))
    assert counts[0] > 0 and counts == counts[:1] * len(CONDITIONS)


def test_only_missing_conditions_are_calculated(forceconstants, tmp_path, projections):
    options = dict(storage="numpy", folder=str(tmp_path))
    _alone(forceconstants, *CONDITIONS[0], **options).bandwidth
    _phonons(forceconstants, **options).at_conditions(CONDITIONS)
    _phonons(forceconstants, **options).at_conditions(CONDITIONS)
    assert projections == [1, 2]


def test_the_original_object_is_unchanged(forceconstants):
    phonons = _phonons(forceconstants)
    population, heat_capacity = phonons.population.copy(), phonons.heat_capacity.copy()
    hot, = phonons.at_conditions([(900, "classical")])
    expected = _alone(forceconstants, 900, "classical")
    np.testing.assert_array_equal(hot.population, expected.population)
    np.testing.assert_array_equal(hot.heat_capacity, expected.heat_capacity)
    np.testing.assert_array_equal(phonons.population, population)
    np.testing.assert_array_equal(phonons.heat_capacity, heat_capacity)
    assert np.shares_memory(hot._eigensystem, phonons._eigensystem)


@pytest.mark.parametrize("storage", ["memory", "numpy"])
def test_temperatures_within_one_kelvin_are_kept_apart(forceconstants, storage, tmp_path):
    options = dict(storage=storage, folder=str(tmp_path))
    phonons = _phonons(forceconstants, temperature=300.2, **options)
    first = phonons.bandwidth.copy()
    others = phonons.at_conditions([(300.2, "quantum"), (300.7, "quantum")])
    np.testing.assert_allclose(others[0].bandwidth, first, rtol=1e-11)
    for warm in (others[1], _phonons(forceconstants, temperature=300.7, **options)):
        expected = _alone(forceconstants, 300.7, "quantum")
        np.testing.assert_allclose(warm.population, expected.population, rtol=1e-12)
        np.testing.assert_allclose(warm.bandwidth, expected.bandwidth, rtol=1e-11)


def test_unknown_statistics_are_refused(forceconstants):
    with pytest.raises(ValueError, match="'quantum' or 'classical'"):
        _phonons(forceconstants).at_conditions([(300, "classic")])


def test_a_crystal_gives_the_results_of_separate_objects():
    crystal = ForceConstants.from_folder("kaldo/tests/si-crystal", supercell=[3, 3, 3], format="eskm")
    options = dict(kpts=(2, 2, 2), third_bandwidth=0.5)
    for condition, other in zip(CONDITIONS, _phonons(crystal, **options).at_conditions(CONDITIONS)):
        np.testing.assert_allclose(other.bandwidth, _alone(crystal, *condition, **options).bandwidth, rtol=1e-11)


@pytest.mark.parametrize("together", [True, False])
@pytest.mark.parametrize("storage", ["memory", "formatted", "numpy", "hdf5"])
def test_a_glass_solves_for_its_vibrations_once(forceconstants, storage, together, tmp_path, monkeypatch):
    solves, solve = [], HarmonicWithQ.calculate_eigensystem

    def counted(self, only_eigenvals):
        solves.append(only_eigenvals)
        return solve(self, only_eigenvals)

    monkeypatch.setattr(HarmonicWithQ, "calculate_eigensystem", counted)
    monkeypatch.setattr(harmonic_with_q, "MIN_N_MODES_TO_STORE", 0)  # store as a large glass does
    phonons = _phonons(forceconstants, storage=storage, folder=str(tmp_path))
    for one in phonons.at_conditions(CONDITIONS) if together else [phonons]:
        Conductivity(phonons=one, method="qhgk", storage=storage, folder=str(tmp_path)).conductivity
    assert solves == [False]


def test_frequencies_alone_need_no_eigenvectors(forceconstants, monkeypatch):
    solves, solve = [], HarmonicWithQ.calculate_eigensystem
    monkeypatch.setattr(HarmonicWithQ, "calculate_eigensystem",
                        lambda self, only_eigenvals: solves.append(only_eigenvals) or solve(self, only_eigenvals))
    frequency = _phonons(forceconstants).frequency
    assert solves == [True]
    phonons = _phonons(forceconstants)
    phonons._eigensystem
    np.testing.assert_allclose(phonons.frequency, frequency, rtol=1e-10, atol=1e-6)


def test_the_triplets_of_a_glass_use_the_frequencies_of_its_one_solution(forceconstants, monkeypatch):
    solves, solve = [], HarmonicWithQ.calculate_eigensystem
    monkeypatch.setattr(HarmonicWithQ, "calculate_eigensystem",
                        lambda self, only_eigenvals: solves.append(only_eigenvals) or solve(self, only_eigenvals))
    _phonons(forceconstants).sparse_phase
    assert solves == [False]
