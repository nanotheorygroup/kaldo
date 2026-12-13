"""Public API contract for ordinary IFC interpolation."""

import logging as _logging
import warnings

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.calculators.emt import EMT

from kaldo.forceconstants import ForceConstants
from kaldo.grid import SupercellGrid, TranslationSupport
from kaldo.observables.harmonic_with_q import HarmonicWithQ, _resolve_nac_activation
from kaldo.observables.secondorder import SecondOrder
from kaldo.phonons import Phonons


def _wire_second(translations=None, values=None, pbc=(False, False, True)):
    """One H atom on a 1x1x3 wire with a hand-written IFC2 tensor."""
    atoms = Atoms("H", positions=[[0.0, 0.0, 0.0]], cell=np.diag([4.0, 4.0, 2.0]),
                  pbc=pbc)
    grid = SupercellGrid(np.diag([1, 1, 3]))
    if translations is None:
        support = TranslationSupport.periodic(grid)
    else:
        support = TranslationSupport(translations, grid, provenance="file")
    value = np.zeros((1, 1, 3, support.size, 1, 3))
    if values is not None:
        for translation_id, datum in enumerate(values):
            for axis in range(3):
                value[0, 0, axis, translation_id, 0, axis] = datum
    return SecondOrder.from_supercell(
        atoms=atoms,
        grid_type="C",
        supercell=(1, 1, 3),
        value=value,
        translation_support=support,
    )


@pytest.fixture(scope="module")
def cu_second(tmp_path_factory):
    atoms = bulk("Cu", "fcc", a=3.61, cubic=True)
    forceconstants = ForceConstants(
        atoms=atoms,
        supercell=(2, 2, 2),
        folder=str(tmp_path_factory.mktemp("fc_cu_interpolation")),
    )
    forceconstants.second.calculate(
        calculator=EMT(), delta_shift=1.0e-3, is_storing=False
    )
    return forceconstants.second


def test_auto_resolves_compact_periodic_input_to_wigner_seitz(cu_second):
    harmonic = HarmonicWithQ(
        np.array([0.1, 0.2, 0.3]), cu_second, storage="memory"
    )

    assert harmonic.ifc_interpolation == "auto"
    assert harmonic.ifc_interpolation_resolved == "wigner-seitz"


def test_explicit_periodic_override_is_honored(cu_second):
    q_point = np.array([0.1, 0.2, 0.3])
    periodic = HarmonicWithQ(
        q_point,
        cu_second,
        storage="memory",
        ifc_interpolation="periodic",
    )
    wigner_seitz = HarmonicWithQ(
        q_point,
        cu_second,
        storage="memory",
        ifc_interpolation="wigner-seitz",
    )

    assert periodic.ifc_interpolation_resolved == "periodic"
    assert np.max(np.abs(periodic.frequency - wigner_seitz.frequency)) > 1.0e-4


def test_invalid_or_removed_interpolation_arguments_fail_loudly(cu_second):
    with pytest.raises(ValueError, match="ifc_interpolation"):
        HarmonicWithQ(
            np.zeros(3), cu_second, ifc_interpolation="unfolded"
        )
    with pytest.raises(ValueError, match="ifc_interpolation"):
        HarmonicWithQ(
            np.zeros(3), cu_second, is_unfolding=True, ifc_interpolation="bogus"
        )
    with pytest.raises(ValueError, match="contradicts"):
        HarmonicWithQ(
            np.zeros(3), cu_second, is_unfolding=True, ifc_interpolation="periodic"
        )
    unfolding = HarmonicWithQ(
        np.zeros(3), cu_second, storage="memory", is_unfolding=True
    )
    assert unfolding.ifc_interpolation_resolved == "wigner-seitz"
    neutral = HarmonicWithQ(
        np.zeros(3), cu_second, storage="memory", is_unfolding=1,
        ifc_interpolation="auto",
    )
    assert neutral.is_unfolding is True
    assert neutral.ifc_interpolation == "wigner-seitz"


def test_phonons_warns_only_about_unknown_keywords(tmp_path):
    """An unknown keyword emits a FutureWarning that names it; known ones are silent."""
    forceconstants = ForceConstants(atoms=bulk("Cu", "fcc", a=3.61, cubic=True),
                                    supercell=(2, 2, 2), folder=str(tmp_path))
    with pytest.warns(FutureWarning, match="unknown_option"):
        Phonons(forceconstants=forceconstants, storage="memory", unknown_option=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        Phonons(forceconstants=forceconstants, storage="memory",
                ifc_interpolation="periodic")
        Phonons(forceconstants=forceconstants, storage="memory")


def test_np_bool_false_disables_nac():
    """np.bool_(False) must behave exactly like the False singleton."""
    atoms = Atoms("H", positions=[[0.0, 0.0, 0.0]], cell=np.eye(3), pbc=True)
    atoms.info["dielectric"] = np.eye(3)
    atoms.set_array("charges", np.ones((1, 3, 3)))
    assert _resolve_nac_activation(atoms, np.bool_(False)) is False
    assert _resolve_nac_activation(atoms, None) is True


def test_active_nac_rejects_partial_pbc():
    """NAC needs full periodicity; a polar wire must fail loudly, not fold."""
    second = _wire_second(values=(0.0, 1.0, 1.0))
    second.atoms.info["dielectric"] = np.eye(3)
    second.atoms.set_array("charges", np.ones((1, 3, 3)))
    with pytest.raises(NotImplementedError, match="all three directions"):
        HarmonicWithQ(np.zeros(3), second, storage="memory")
    nac_off = HarmonicWithQ(
        np.zeros(3), second, storage="memory", is_nac=np.bool_(False)
    )
    assert nac_off.is_nac is False


def test_auto_preserves_literal_file_phases_on_a_wire():
    """Literal 0, +-2 translations carry their own off-mesh Fourier phases.

    At q_z = 1/4 the literal translations +-2 contribute exp(+-i pi) = -1,
    while their folded periodic-class representatives do not. The default
    must keep the file phases; the explicit periodic override folds them and
    says so, even though the support size equals the supercell size.
    """
    translations = [[0, 0, 0], [0, 0, 2], [0, 0, -2]]
    second = _wire_second(translations=translations, values=(0.0, 1.0, 1.0))
    q_point = np.array([0.0, 0.0, 0.25])

    literal = HarmonicWithQ(q_point, second, storage="memory")
    assert literal.ifc_interpolation_resolved == "file"
    plan = literal._get_ifc_interpolation_plan()
    assert plan.resolved_mode == "file"
    np.testing.assert_array_equal(plan.support.translations, translations)
    dynamical, _ = plan.matrices(q_point)
    unit_block = np.asarray(second.dynmat)[0][0, 0, 1, 0, 0]
    np.testing.assert_allclose(dynamical[0, 0], -2.0 * unit_block, rtol=1e-12)

    folded = HarmonicWithQ(
        q_point, second, storage="memory", ifc_interpolation="periodic"
    )
    folded_plan = folded._get_ifc_interpolation_plan()
    assert folded_plan.resolved_mode == "periodic"
    folded_dynamical, _ = folded_plan.matrices(q_point)
    expected = unit_block * np.exp(
        2j * np.pi * folded_plan.support.translations @ q_point
    )[1:].sum()
    np.testing.assert_allclose(folded_dynamical[0, 0], expected, rtol=1e-12)
    assert abs(folded_dynamical[0, 0] - dynamical[0, 0]) > 0.1 * abs(unit_block)


def test_explicit_periodic_override_warns_on_equal_size_folding(caplog):
    """Folding 0, +-2 into 0, +-1 changes phases although 3 == 3."""
    second = _wire_second(
        translations=[[0, 0, 0], [0, 0, 2], [0, 0, -2]], values=(0.0, 1.0, 1.0)
    )
    with caplog.at_level(_logging.WARNING):
        HarmonicWithQ(
            np.array([0.0, 0.0, 0.25]), second, storage="memory",
            ifc_interpolation="periodic",
        )._get_ifc_interpolation_plan()
    assert any("folds" in message for message in caplog.messages)


def test_warmed_harmonic_cache_respects_live_pbc(caplog):
    """A warmed 3D plan must not bypass the partial-periodicity guards."""
    second = _wire_second(values=(0.0, 1.0, 1.0), pbc=(True, True, True))
    q_point = np.array([0.0, 0.0, 0.25])
    warmed = HarmonicWithQ(
        q_point, second, storage="memory", ifc_interpolation="wigner-seitz"
    )
    warmed_plan = warmed._get_ifc_interpolation_plan()
    assert warmed_plan.resolved_mode == "wigner-seitz"

    second.atoms.pbc = (False, False, True)
    with pytest.raises(NotImplementedError, match="all three directions"):
        HarmonicWithQ(
            q_point, second, storage="memory", ifc_interpolation="wigner-seitz"
        )._get_ifc_interpolation_plan()
    with caplog.at_level(_logging.WARNING):
        fallback = HarmonicWithQ(q_point, second, storage="memory")
        assert fallback._get_ifc_interpolation_plan().resolved_mode == "periodic"
        HarmonicWithQ(
            q_point, second, storage="memory"
        )._get_ifc_interpolation_plan()
    assert sum("fall back" in message for message in caplog.messages) == 1

    second.atoms.pbc = (True, True, True)
    rewarmed = HarmonicWithQ(
        q_point, second, storage="memory", ifc_interpolation="wigner-seitz"
    )
    assert rewarmed._get_ifc_interpolation_plan() is warmed_plan


def test_harmonic_plan_cache_tracks_geometry_mutations():
    """The IFC2 assembly consumes positions and cell for every plan."""
    second = _wire_second(values=(0.0, 1.0, 1.0), pbc=(True, True, True))
    q_point = np.array([0.0, 0.0, 0.25])
    before = HarmonicWithQ(
        q_point, second, storage="memory"
    )._get_ifc_interpolation_plan()
    second.atoms.positions[0, 0] += 0.3
    after = HarmonicWithQ(
        q_point, second, storage="memory"
    )._get_ifc_interpolation_plan()
    assert after is not before
    second.atoms.positions[0, 0] -= 0.3
    restored = HarmonicWithQ(
        q_point, second, storage="memory"
    )._get_ifc_interpolation_plan()
    assert restored is before


def test_harmonic_cache_key_is_live_and_keeps_the_3d_format(cu_second):
    full = HarmonicWithQ(np.zeros(3), cu_second, storage="memory")
    assert full.ifc_cache_key == (
        "v2_wigner-seitz_" + cu_second.translation_support.digest[:16]
    )
    second = _wire_second(values=(0.0, 1.0, 1.0), pbc=(True, True, True))
    harmonic = HarmonicWithQ(np.zeros(3), second, storage="memory")
    assert harmonic.ifc_cache_key == (
        "v2_wigner-seitz_" + second.translation_support.digest[:16]
    )
    second.atoms.pbc = (False, False, True)
    assert harmonic.ifc_cache_key == (
        "v2_periodic_"
        + second.translation_support.digest[:16]
        + "_pbc-001_periodic"
    )


def test_default_third_order_falls_back_to_periodic_for_a_wire(tmp_path, caplog):
    """A wire periodic only along z has no Wigner-Seitz images; like second
    order, the default third order keeps the periodic representation."""
    atoms = bulk("Cu", "fcc", a=3.61, cubic=True)
    atoms.center(vacuum=6.0, axis=(0, 1))
    atoms.pbc = (False, False, True)
    fc = ForceConstants(atoms=atoms, supercell=(1, 1, 3), third_supercell=(1, 1, 3),
                        folder=str(tmp_path))
    fc.second.calculate(EMT(), delta_shift=1e-3, is_storing=False)
    fc.third.calculate(EMT(), delta_shift=1e-3, is_storing=False)
    settings = dict(forceconstants=fc, kpts=(1, 1, 3), temperature=300, is_nw=True,
                    storage="memory")
    with caplog.at_level(_logging.WARNING):
        default = Phonons(**settings).bandwidth
    assert sum("Unhinted harmonic" in message for message in caplog.messages) == 1
    assert sum("third-order" in message for message in caplog.messages) == 1
    periodic = Phonons(ifc_interpolation="periodic", **settings).bandwidth
    np.testing.assert_allclose(default, periodic)
    assert np.all(np.isfinite(default))
    assert fc.third.get_interpolation("auto").resolved_mode == "periodic"
