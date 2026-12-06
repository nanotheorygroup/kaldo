"""Public scalar routing and caching of the amorphous pair-first projection (32-atom a-Si fixture)."""

from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from kaldo.controllers import _amorphous_projection, anharmonic
from kaldo.forceconstants import ForceConstants
from kaldo.observables.harmonic_with_q_temp import CLASSICAL_HBAR_SCALE
from kaldo.phonons import Phonons

_FIXTURE = Path(__file__).resolve().parent / "data" / "input" / "amorphous-si-tersoff-32"
_REDUCED_LABEL = (
    "<temperature>/<statistics>/<third_bandwidth>/<broadening_shape>/"
    "<broadening_kernel>/<is_balanced>/<use_q_symmetry>"
)


@pytest.fixture(scope="module")
def forceconstants() -> ForceConstants:
    """Load the 32-atom Si IFC2/IFC3 fixture in eV/Angstrom powers."""
    return ForceConstants.from_folder(
        folder=str(_FIXTURE), format="numpy", supercell=(1, 1, 1),
        third_supercell=(1, 1, 1), is_acoustic_sum=True,
    )


def _phonons(forceconstants: ForceConstants, **options) -> Phonons:
    """Gamma phonons at 300 K with a Gaussian width in THz."""
    parameters = dict(temperature=300.0, third_bandwidth=0.05 / 4.135, broadening_shape="gauss", storage="memory")
    parameters.update(options)
    return Phonons(forceconstants=forceconstants, **parameters)


def _established(phonons: Phonons, tensor: bool = False) -> np.ndarray:
    """Phase space and linewidth (plus the collision tensor) from the per-triplet sparse projector."""
    phases, potentials = phonons._project_amorphous()
    return anharmonic.calculate_ps_and_gamma(
        phases, potentials, phonons.population.flatten(), phonons.is_balanced, phonons.n_phonons, True, tensor,
        CLASSICAL_HBAR_SCALE if phonons.is_classic else 1,
    )


def _assert_reduced(actual: np.ndarray, expected: np.ndarray) -> None:
    np.testing.assert_allclose(actual[:, 0], expected[:, 0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(actual[:, 1:], expected[:, 1:], rtol=1e-12, atol=1e-13)


def _spy(monkeypatch, name: str) -> Mock:
    spy = Mock(wraps=getattr(_amorphous_projection, name))
    monkeypatch.setattr(_amorphous_projection, name, spy)
    return spy


@pytest.mark.parametrize("is_classic", [False, True])
def test_scalar_request_streams_and_matches_established_projector(forceconstants, monkeypatch, is_classic):
    phonons = _phonons(forceconstants, is_classic=is_classic)
    expected = _established(phonons)
    streaming = _spy(monkeypatch, "_project")
    monkeypatch.setattr(Phonons, "_project_amorphous", Mock(side_effect=AssertionError("established projector")))

    actual = np.column_stack((phonons.phase_space.ravel(), phonons.anharmonic_bandwidth.ravel()))

    assert streaming.call_count == 1
    _assert_reduced(actual, expected)
    assert np.all(actual[phonons.physical_mode.ravel(), 1] > 0)


@pytest.mark.parametrize("case", ["lorentz", "balanced", "tensor"])
def test_other_requests_use_established_projector(forceconstants, monkeypatch, case):
    phonons = _phonons(
        forceconstants, broadening_shape="lorentz" if case == "lorentz" else "gauss", is_balanced=case == "balanced",
    )
    tensor = case == "tensor"
    expected = _established(phonons, tensor)
    monkeypatch.setattr(_amorphous_projection, "_project", Mock(side_effect=AssertionError("pair-first")))

    _assert_reduced(phonons._select_algorithm_for_phase_space_and_gamma(tensor), expected)


def test_scalar_projection_is_bitwise_reproducible_and_independent_of_workers(forceconstants, monkeypatch):
    """Fixed blocks and a fixed reduction partition: same bits for repeats and for 1, 2, and 8 workers.

    Harmonic inputs are computed once: ``n_workers`` also sets the eigensolver's
    LAPACK threads, whose rounding is not bitwise reproducible across thread counts.
    Two-row tiles and a small job area split each mode's sum over many jobs.
    """
    monkeypatch.setattr(_amorphous_projection, "_ROW_BLOCK", 2)
    monkeypatch.setattr(_amorphous_projection, "_REDUCTION_JOB_AREA", 64)
    phonons = _phonons(forceconstants)
    inputs = (
        forceconstants.third, phonons._rescaled_eigenvectors[0], phonons.frequency, phonons.physical_mode,
        phonons.third_bandwidth, phonons.population.flatten(), 1.0,
    )
    reference = _amorphous_projection.project_scalar(*inputs, 1, phonons._broadening_cutoff)
    for n_workers in (1, 2, 8):
        np.testing.assert_array_equal(
            _amorphous_projection.project_scalar(*inputs, n_workers, phonons._broadening_cutoff), reference,
            err_msg=f"n_workers={n_workers}",
        )


def test_dense_ifc3_streams_and_matches_established_projector(forceconstants, monkeypatch):
    phonons = _phonons(forceconstants)
    expected = _established(phonons)
    monkeypatch.setattr(forceconstants.third, "value", forceconstants.third.value.todense())
    streaming = _spy(monkeypatch, "_project")

    _assert_reduced(phonons._ps_and_gamma, expected)
    assert streaming.call_count == 1


def test_existing_reduced_cache_loads_before_projection(forceconstants, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    phonons = _phonons(forceconstants, storage="numpy", folder="cache")
    cached = np.arange(phonons.n_modes * 2, dtype=np.float64).reshape(phonons.n_modes, 2)
    phonons._save_property("_ps_and_gamma", phonons.get_folder_from_label(_REDUCED_LABEL), cached, format="numpy")
    forbidden = Mock(side_effect=AssertionError("cache miss"))
    monkeypatch.setattr(_amorphous_projection, "_project", forbidden)
    monkeypatch.setattr(Phonons, "_project_amorphous", forbidden)

    np.testing.assert_array_equal(phonons._ps_and_gamma, cached)


def test_sparse_projection_on_disk_is_reweighted_at_another_temperature(forceconstants, monkeypatch, tmp_path):
    """A stored sparse projection at the same width and shape serves later temperatures without projecting."""
    monkeypatch.chdir(tmp_path)
    source = _phonons(forceconstants, storage="formatted", folder="cache")
    phases, potentials = source.sparse_phase, source.sparse_potential
    target = _phonons(forceconstants, storage="formatted", folder="cache", temperature=600.0)
    expected = anharmonic.calculate_ps_and_gamma(
        phases, potentials, target.population.flatten(), False, target.n_phonons, True, False, 1,
    )
    forbidden = Mock(side_effect=AssertionError("new projection despite a stored sparse projection"))
    monkeypatch.setattr(_amorphous_projection, "_project", forbidden)
    monkeypatch.setattr(Phonons, "_project_amorphous", forbidden)

    np.testing.assert_array_equal(target._ps_and_gamma, expected)
