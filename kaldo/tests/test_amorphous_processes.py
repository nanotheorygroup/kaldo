"""Input that the projection of a glass refuses."""

from types import SimpleNamespace

import numpy as np
import pytest
import sparse

from kaldo.controllers.amorphous_projection import stream_amorphous_ps_and_gamma
from kaldo.phonons import Phonons
from kaldo.tests.test_amorphous_streaming_projection import _make_synthetic_amorphous_fc

SIGMA = 0.2  # THz
N_MODES = 36


@pytest.fixture
def glass():
    """A random glass: symmetric IFC3 with many zeros, three equal frequencies and two inactive modes."""
    rng = np.random.default_rng(5)
    ifc3 = rng.normal(size=(N_MODES, ) * 3) * (rng.uniform(size=(N_MODES, ) * 3) < 0.1)
    ifc3 = sum(ifc3.transpose(order) for order in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)))
    omega = rng.uniform(1.0, 25.0, size=N_MODES)
    omega[[3, 7, 11]] = 4.0
    omega[5] = 8.0
    omega[[0, 20]] = 0.0, -2.0
    return SimpleNamespace(ifc3=ifc3, eigenvectors=rng.normal(scale=0.3, size=(N_MODES, N_MODES)), omega=omega,
                           sigma=SIGMA)


def _populations(omega, statistics):
    active = np.where(omega > 0, omega, 1.0)
    return np.where(omega > 0, 1 / np.expm1(active / 15.0) if statistics == "quantum" else 15.0 / active, 0.0)


def test_ifc3_with_nonzero_fill_value_is_refused(glass):
    ones = sparse.COO(np.zeros((3, 0), dtype=int), np.zeros(0), shape=(N_MODES, ) * 3, fill_value=1.0)
    with pytest.raises(ValueError, match="fill value"):
        stream_amorphous_ps_and_gamma(
            SimpleNamespace(gamma_contracted_value=lambda: ones), glass.eigenvectors, glass.omega,
            np.ones(N_MODES, dtype=bool), _populations(glass.omega, "quantum"), SIGMA, "gauss", False)


def test_balanced_populations_of_zero_are_refused(glass):
    ifc3 = sparse.COO.from_numpy(glass.ifc3)
    with pytest.raises(ValueError, match="is_balanced"):
        stream_amorphous_ps_and_gamma(
            SimpleNamespace(gamma_contracted_value=lambda: ifc3), glass.eigenvectors, glass.omega,
            np.ones(N_MODES, dtype=bool), np.zeros(N_MODES), SIGMA, "gauss", True)


@pytest.mark.parametrize("has_stored_triplets", [False, True])
def test_balanced_linewidths_at_very_low_temperature_are_refused(has_stored_triplets):
    phonons = Phonons(forceconstants=_make_synthetic_amorphous_fc(seed=11, n_atoms=8), temperature=1,
                      third_bandwidth=0.25, is_balanced=True, storage="memory")
    if has_stored_triplets:
        phonons.sparse_phase
    with pytest.raises(ValueError, match="is_balanced"):
        phonons.bandwidth
