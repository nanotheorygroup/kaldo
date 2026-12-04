"""Non-finite IFC3 is rejected before any projection, whatever the route.

NaN or infinite force constants are defective input, not an unsupported
option: the streaming and established projectors raise the same
``ValueError`` and neither starts work on such data.
"""
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from sparse import COO

from kaldo.controllers import _amorphous_projection
from kaldo.forceconstants import ForceConstants
from kaldo.phonons import Phonons

_TESTS = Path(__file__).resolve().parent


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


def _corrupt(source, storage: str, bad_value: float):
    """Copy of ``source`` in the requested storage with one nonzero IFC3 entry set to ``bad_value``."""
    sparse = source.copy() if isinstance(source, COO) else COO.from_numpy(np.asarray(source))
    if storage == "sparse":
        sparse.data[0] = bad_value
        return sparse
    dense = sparse.todense()
    dense[tuple(sparse.coords[:, 0])] = bad_value
    return dense


@pytest.mark.parametrize("bad_value", [np.nan, np.inf])
@pytest.mark.parametrize("storage", ["sparse", "dense"])
@pytest.mark.parametrize("route", ["streaming", "established", "sparse-request", "crystal"])
def test_non_finite_ifc3_raises_before_projection(request, monkeypatch, route, storage, bad_value):
    forceconstants = request.getfixturevalue(f"{'crystal' if route == 'crystal' else 'amorphous'}_forceconstants")
    monkeypatch.setattr(forceconstants.third, "value", _corrupt(forceconstants.third.value, storage, bad_value))
    options = dict(temperature=300.0, third_bandwidth=0.05 / 4.135, broadening_shape="gauss", storage="memory")
    if route == "established":
        options["broadening_shape"] = "lorentz"
    if route == "crystal":
        options["kpts"] = (2, 2, 2)
    phonons = Phonons(forceconstants=forceconstants, **options)
    is_eligible, eligibility = _amorphous_projection.is_eligible, []

    def recording_is_eligible(*args):
        eligibility.append(is_eligible(*args))
        return eligibility[-1]

    monkeypatch.setattr(_amorphous_projection, "is_eligible", recording_is_eligible)
    started = Mock(side_effect=AssertionError("projection started on non-finite IFC3"))
    monkeypatch.setattr(_amorphous_projection, "pack_gamma_pairs", started)
    monkeypatch.setattr(Phonons, "_project_amorphous", started)
    monkeypatch.setattr(Phonons, "_project_crystal", started)

    with pytest.raises(ValueError, match="NaN or infinite"):
        phonons.sparse_phase if route in ("sparse-request", "crystal") else phonons._ps_and_gamma
    assert eligibility == {"streaming": [True], "established": [False]}.get(route, [])
    assert not started.called
