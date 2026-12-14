"""
Dispersion plots along a manually defined band path (wurtzite GaN).

ASE spreads the k-points of a band path over its segments in proportion to
their length, with rounded counts, so the k-points are not evenly spaced in
index. The dispersion must be drawn at path-length positions, otherwise the
bands drift away from the high-symmetry labels.
"""

import numpy as np
import pytest

from kaldo.controllers.plotter import _Plotter, plot_dispersion
from kaldo.forceconstants import ForceConstants
from kaldo.phonons import Phonons

PATH_LABELS = 'GMKGALHA'


@pytest.fixture(scope="module")
def gan_phonons():
    forceconstants = ForceConstants.from_folder(folder="kaldo/tests/gan", supercell=[5, 5, 5],
                                                only_second=True, format="qe-d3q")
    return Phonons(forceconstants=forceconstants, kpts=[3, 3, 3], storage="memory")


@pytest.fixture(scope="module")
def gan_path(gan_phonons):
    return gan_phonons.atoms.cell.bandpath(PATH_LABELS, npoints=61)


def test_high_symmetry_kpoints_sit_on_their_labels(gan_phonons, gan_path):
    q, Q, point_names, frequency, _, _ = _Plotter(gan_phonons)._calculate_dispersion_data(
        manually_defined_path=gan_path)
    assert len(q) == len(gan_path.kpts) == len(frequency)
    assert point_names == ['$\\Gamma$' if label == 'G' else label for label in PATH_LABELS]
    # Walk the path in order: G appears three times, each occurrence must land on its own label.
    label_indices = []
    start = 0
    for label in PATH_LABELS:
        matches = np.all(np.isclose(gan_path.kpts[start:], gan_path.special_points[label], atol=1e-10), axis=1)
        start += int(np.argmax(matches))
        assert matches.any(), label
        label_indices.append(start)
    np.testing.assert_allclose(q[label_indices], Q, rtol=0, atol=1e-12)
    assert np.all(np.diff(q) >= 0)


def test_plot_dispersion_with_manual_path_writes_outputs(gan_phonons, gan_path, tmp_path):
    plot_dispersion(gan_phonons, manually_defined_path=gan_path, is_showing=False, folder=str(tmp_path))
    for name in ('dispersion_dos.png', 'velocity.png', 'q', 'Q_val', 'dispersion', 'point_names'):
        assert (tmp_path / name).exists()
    assert np.loadtxt(tmp_path / 'dispersion').shape == (len(gan_path.kpts), gan_phonons.n_modes)
