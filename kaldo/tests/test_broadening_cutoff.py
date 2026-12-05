"""The energy-conservation cutoff ``Phonons(broadening_cutoff=...)``.

Triplets with ``|delta omega| >= broadening_cutoff * 2*pi*sigma`` are excluded.
``None`` resolves to 2 widths for Gaussian and Lorentzian broadening and 1 for
the triangle, the values that were hard-coded before the option existed.
"""
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from kaldo.conductivity import Conductivity
from kaldo.controllers import _amorphous_projection, anharmonic
from kaldo.forceconstants import ForceConstants
from kaldo.phonons import Phonons

_TESTS = Path(__file__).resolve().parent
_WIDTH = 0.05 / 4.135  # THz
_REDUCED_LABEL = (
    "<temperature>/<statistics>/<third_bandwidth>/<broadening_shape>/<broadening_cutoff>/"
    "<broadening_kernel>/<is_balanced>/<use_q_symmetry>"
)
_SPARSE_LABEL = "<third_bandwidth>/<broadening_shape>/<broadening_cutoff>/<broadening_kernel>/<use_q_symmetry>"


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


def _phonons(forceconstants, system: str, **options) -> Phonons:
    parameters = dict(temperature=300.0, third_bandwidth=_WIDTH, broadening_shape="gauss", storage="memory")
    if system == "crystal":
        parameters["kpts"] = (3, 3, 3)
    parameters.update(options)
    return Phonons(forceconstants=forceconstants, **parameters)


def _reduced_and_route(phonons: Phonons, monkeypatch) -> tuple[np.ndarray, str]:
    """Compute ``_ps_and_gamma`` and report which projector served it."""
    with monkeypatch.context() as patch:
        streaming = Mock(wraps=_amorphous_projection._project)
        patch.setattr(_amorphous_projection, "_project", streaming)
        result = phonons._ps_and_gamma
    if not phonons._is_amorphous:
        return result, "crystal"
    return result, "streaming" if streaming.called else "established"


@pytest.mark.parametrize("system,shape,route", [
    ("amorphous", "gauss", "streaming"), ("amorphous", "lorentz", "established"),
    ("amorphous", "triangle", "established"), ("crystal", "gauss", "crystal"), ("crystal", "triangle", "crystal"),
])
def test_default_cutoff_equals_the_per_shape_value_and_keeps_cache_paths(request, monkeypatch, system, shape, route):
    forceconstants = request.getfixturevalue(f"{system}_forceconstants")
    default = _phonons(forceconstants, system, broadening_shape=shape)
    explicit = _phonons(
        forceconstants, system, broadening_shape=shape, broadening_cutoff=1 if shape == "triangle" else 2,
    )
    default_result, default_route = _reduced_and_route(default, monkeypatch)
    assert default_route == route
    # Equal up to roundoff: the TensorFlow projector is not bitwise repeatable, and the two objects may
    # take their frequencies from different Gamma solves (eigenvalue-only vs full, ~1e-11 (rad/ps)^2).
    np.testing.assert_allclose(default_result, explicit._ps_and_gamma, rtol=1e-10, atol=1e-13)
    for label in (_REDUCED_LABEL, _SPARSE_LABEL):
        assert default.get_folder_from_label(label) == explicit.get_folder_from_label(label)
        assert "bc_" not in default.get_folder_from_label(label)


@pytest.mark.parametrize("system,shape", [("amorphous", "gauss"), ("amorphous", "lorentz"), ("crystal", "lorentz")])
def test_wider_cutoff_never_decreases_phase_space_or_linewidth(request, system, shape):
    """Adding triplets adds non-negative terms wherever the occupation factors are non-negative.

    The decay factor ``(1 + n' + n'')/2`` is always positive. The absorption
    factor ``n' - n''`` is non-negative when ``omega'' >= omega'``, which the
    window ``|omega + omega' - omega''| < c*2*pi*sigma`` guarantees for initial
    modes with ``omega >= c*2*pi*sigma``; those modes are compared.
    """
    forceconstants = request.getfixturevalue(f"{system}_forceconstants")
    narrow = _phonons(forceconstants, system, broadening_shape=shape, broadening_cutoff=2.0)
    wide = _phonons(forceconstants, system, broadening_shape=shape, broadening_cutoff=4.0)
    omega = narrow.omega.reshape(-1)
    compared = narrow.physical_mode.reshape(-1) & (omega >= 4.0 * 2 * np.pi * _WIDTH)
    assert compared.sum() > 0.9 * narrow.physical_mode.sum()
    narrow_result, wide_result = narrow._ps_and_gamma[compared], wide._ps_and_gamma[compared]
    assert np.all(wide_result >= narrow_result * (1 - 1e-12))
    assert np.any(wide_result[:, 0] > narrow_result[:, 0] * (1 + 1e-6))


def test_streaming_equals_established_route_at_a_non_default_cutoff(amorphous_forceconstants, monkeypatch):
    streaming = _phonons(amorphous_forceconstants, "amorphous", broadening_cutoff=3.0)
    phases, potentials = streaming._project_amorphous()
    expected = anharmonic.calculate_ps_and_gamma(
        phases, potentials, streaming.population.flatten(), False, streaming.n_phonons, True, False, 1,
    )
    actual, route = _reduced_and_route(streaming, monkeypatch)
    assert route == "streaming"
    default = _phonons(amorphous_forceconstants, "amorphous")._ps_and_gamma
    np.testing.assert_allclose(actual[:, 0], expected[:, 0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(actual[:, 1], expected[:, 1], rtol=1e-12, atol=1e-13)
    assert not np.allclose(actual, default, rtol=1e-6, atol=0)


@pytest.mark.parametrize("value,error", [(np.nan, ValueError), (0.0, ValueError), (-1, ValueError), ("2", TypeError)])
def test_invalid_cutoff_is_rejected_at_construction(amorphous_forceconstants, value, error):
    with pytest.raises(error, match="broadening_cutoff"):
        _phonons(amorphous_forceconstants, "amorphous", broadening_cutoff=value)


def test_sparse_cache_at_one_cutoff_is_not_reused_at_another(amorphous_forceconstants, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    first = _phonons(amorphous_forceconstants, "amorphous", storage="formatted", folder="cache")
    first.sparse_phase
    second = _phonons(
        amorphous_forceconstants, "amorphous", storage="formatted", folder="cache", broadening_cutoff=3.0,
    )
    assert second.get_folder_from_label(_SPARSE_LABEL) == first.get_folder_from_label(_SPARSE_LABEL) + "/bc_3.0"
    assert second._load_sparse_projection() is None
    projection = Mock(wraps=second._project_amorphous)
    monkeypatch.setattr(second, "_project_amorphous", projection)
    second.sparse_phase
    assert projection.call_count == 1


def test_conductivity_cache_at_one_cutoff_is_not_reused_at_another(amorphous_forceconstants, monkeypatch, tmp_path):
    """A conductivity stored at the default cutoff must not be returned for another cutoff."""
    monkeypatch.chdir(tmp_path)

    def conductivity(storage: str, **options) -> np.ndarray:
        phonons = _phonons(amorphous_forceconstants, "amorphous", storage=storage, folder="cache", **options)
        return Conductivity(phonons=phonons, method="qhgk", storage=storage).conductivity.sum(axis=0)

    conductivity("numpy")
    cached = conductivity("numpy", broadening_cutoff=0.5)
    fresh = conductivity("memory", broadening_cutoff=0.5)
    np.testing.assert_allclose(cached, fresh, rtol=1e-12, atol=1e-12)
    assert not np.allclose(fresh, conductivity("memory"), rtol=1e-3)
