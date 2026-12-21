"""Regression tests for degenerate-pair heat capacity in HarmonicWithQTemp."""

import numpy as np

from kaldo.conductivity import Conductivity
from kaldo.forceconstants import ForceConstants
from kaldo.observables.harmonic_with_q_temp import HarmonicWithQTemp
from kaldo.phonons import Phonons


def test_heat_capacity_2d_handles_ulp_split_degeneracy_at_si_x():
    """Degenerate modes split by eigensolver rounding must use the analytical limit."""
    fc = ForceConstants.from_folder(
        folder="kaldo/tests/si-crystal",
        supercell=[3, 3, 3],
        format="eskm",
        only_second=True,
    )
    h = HarmonicWithQTemp(
        q_point=np.array([0.5, 0.0, 0.5]),
        second=fc.second,
        temperature=300.0,
        is_classic=False,
        storage="memory",
    )
    freqs = h.frequency.flatten()
    c2d = h.heat_capacity_2d
    c1d = h.heat_capacity.flatten()

    # Si at X has two-fold degenerate pairs (0,1), (2,3), (4,5).
    for m, n in ((0, 1), (2, 3), (4, 5)):
        assert abs(freqs[m] - freqs[n]) < 1e-6 * max(abs(freqs[m]), abs(freqs[n]), 1.0)
        expected = 0.5 * (c1d[m] + c1d[n])
        np.testing.assert_allclose(c2d[m, n], expected, rtol=1e-10, atol=0.0)
        np.testing.assert_allclose(c2d[n, m], expected, rtol=1e-10, atol=0.0)


def test_qhgk_cubic_si_isotropy_with_degenerate_heat_capacity():
    """Fixing ULP degeneracy in heat_capacity_2d restores cubic isotropy in Si QHGK."""
    fc = ForceConstants.from_folder(
        folder="kaldo/tests/si-crystal",
        supercell=[3, 3, 3],
        format="eskm",
        only_second=True,
    )
    phonons = Phonons(
        forceconstants=fc,
        kpts=[4, 4, 4],
        is_classic=False,
        temperature=300.0,
        storage="memory",
    )
    kappa = Conductivity(
        phonons=phonons,
        method="qhgk",
        diffusivity_bandwidth=0.5,
        storage="memory",
    ).conductivity.sum(axis=0)
    diag = np.diag(kappa)
    np.testing.assert_allclose(diag, diag.mean(), rtol=1e-5, atol=0.0)
