"""
Wurtzite GaN second-order force constants loaded through the VASP path,
validated against phonopy on the identical symmetrized force constants.

The fixture derives from Togo's ab-initio GaN dataset (NIMS MDR xp68kn42d,
CC-BY-4.0) on a 4x4x2 supercell. Force constants were symmetrized with
phonopy 3.5.1 (``symmetrize_force_constants()``) and written in full
``FORCE_CONSTANTS_2ND`` text format. Reference frequencies below were computed
by reloading that exact written file in phonopy 3.5.1 with NAC off and ASE
atomic masses ``[14.007, 14.007, 69.723, 69.723]`` amu (matching the
POSCAR-only kALDo VASP path).

This validates the C-ordered VASP replica convention (#279 item 2) on an
anisotropic hexagonal cell where F-order misinterpretation shifts finite-q
modes by >2 THz. The out-of-plane point ``(0, 0, 0.25)`` is incommensurate
with the 2-replica c-axis, discriminating Wigner-Seitz interpolation from
periodic interpolation.

Measured agreement after text round-trip: <= 3e-6 THz on Gamma optical and
finite-q modes, and <= 1.5e-4 THz on Gamma acoustic modes.
"""
import numpy as np
import pytest

from kaldo.forceconstants import ForceConstants
from kaldo.observables.harmonic_with_q import HarmonicWithQ

# phonopy 3.5.1 on the reloaded FORCE_CONSTANTS_2ND, NAC off,
# ASE masses [14.007, 14.007, 69.723, 69.723] amu, frequencies in THz.
PHONOPY_REFERENCE = {
    (0.00, 0.00, 0.00): [
        0.000000, 0.000000, 0.000000, 4.107162, 4.107162, 9.819538,
        15.501534, 16.177481, 16.177481, 16.434224, 16.434224, 20.310885,
    ],
    (0.25, 0.00, 0.00): [
        3.100305, 3.368472, 5.104532, 6.188602, 6.796286, 8.891742,
        16.100895, 16.468800, 17.239496, 18.517657, 19.944290, 21.021662,
    ],
    (0.00, 0.00, 0.25): [
        1.781316, 1.781316, 3.886252, 3.886252, 4.100074, 8.819981,
        16.203634, 16.203634, 16.385249, 16.385249, 17.801541, 21.115946,
    ],
}


@pytest.fixture(scope="session")
def gan_second():
    fc = ForceConstants.from_folder(
        folder="kaldo/tests/gan-vasp",
        supercell=[4, 4, 2],
        format="vasp-sheng",
        only_second=True,
    )
    return fc.second


@pytest.mark.parametrize("q_point", list(PHONOPY_REFERENCE))
def test_wigner_seitz_frequencies_match_phonopy(gan_second, q_point):
    harmonic = HarmonicWithQ(
        np.array(q_point),
        gan_second,
        storage="memory",
        ifc_interpolation="wigner-seitz",
    )
    assert harmonic.is_nac is False
    assert harmonic._resolve_live_interpolation()[0] == "wigner-seitz"
    frequencies = np.sort(np.asarray(harmonic.frequency).flatten())
    reference = np.array(PHONOPY_REFERENCE[q_point])
    np.testing.assert_allclose(frequencies, reference, rtol=0.0, atol=1e-3)


def test_auto_selects_wigner_seitz_at_incommensurate_c_axis_q(gan_second):
    """Default auto mode selects Wigner-Seitz and matches phonopy along c."""
    q_point = (0.00, 0.00, 0.25)
    harmonic = HarmonicWithQ(
        np.array(q_point),
        gan_second,
        storage="memory",
        ifc_interpolation="auto",
    )
    assert harmonic._resolve_live_interpolation()[0] == "wigner-seitz"
    frequencies = np.sort(np.asarray(harmonic.frequency).flatten())
    np.testing.assert_allclose(
        frequencies, PHONOPY_REFERENCE[q_point], rtol=0.0, atol=1e-3
    )


def test_periodic_in_plane_frequencies_match_phonopy(gan_second):
    """At a commensurate in-plane q, explicit periodic interpolation agrees."""
    q_point = (0.25, 0.00, 0.00)
    harmonic = HarmonicWithQ(
        np.array(q_point),
        gan_second,
        storage="memory",
        ifc_interpolation="periodic",
    )
    assert harmonic._resolve_live_interpolation()[0] == "periodic"
    frequencies = np.sort(np.asarray(harmonic.frequency).flatten())
    np.testing.assert_allclose(
        frequencies, PHONOPY_REFERENCE[q_point], rtol=0.0, atol=1e-3
    )
