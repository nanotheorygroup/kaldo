"""Cache identity contracts for provenance-aware IFC interpolation."""

from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms

from kaldo.forceconstants import ForceConstants
from kaldo.grid import SupercellGrid, TranslationSupport
from kaldo.phonons import Phonons


def _forceconstants(
    *, third_supercell=(2, 1, 1), third_support=None, third_hint=None, pbc=True
):
    atoms = Atoms("H", cell=np.eye(3), pbc=pbc)
    second_grid = SupercellGrid(np.eye(3, dtype=int))
    second = SimpleNamespace(
        atoms=atoms,
        translation_support=TranslationSupport.periodic(second_grid),
    )
    third = (
        None
        if third_support is None
        else SimpleNamespace(
            translation_support=third_support,
            ifc_interpolation_hint=third_hint,
        )
    )
    return SimpleNamespace(
        atoms=atoms,
        second=second,
        _third=third,
        third_supercell=third_supercell,
        supercell=(1, 1, 1),
        n_atoms=1,
        n_modes=3,
    )


def _phonons(forceconstants, tmp_path, **kwargs):
    return Phonons(
        forceconstants=forceconstants,
        kpts=(1, 1, 1),
        temperature=300,
        storage="memory",
        folder=str(tmp_path),
        is_nac=False,
        **kwargs,
    )


def test_clean_physical_paths_and_no_ifc_cache_key(tmp_path):
    """Storable paths use only clean physical parameters with no version prefixes or hashes."""
    fc_default = _forceconstants(third_supercell=(2, 1, 1))
    ph_default = Phonons(
        forceconstants=fc_default,
        kpts=(1, 1, 1),
        temperature=300,
        storage="memory",
        folder=str(tmp_path / "run"),
    )
    ph_periodic = Phonons(
        forceconstants=fc_default,
        kpts=(1, 1, 1),
        temperature=300,
        storage="memory",
        folder=str(tmp_path / "run"),
        ifc_interpolation="periodic",
    )
    ph_ws = Phonons(
        forceconstants=fc_default,
        kpts=(1, 1, 1),
        temperature=300,
        storage="memory",
        folder=str(tmp_path / "run"),
        ifc_interpolation="wigner-seitz",
    )
    ph_nac_on = Phonons(
        forceconstants=_polar_forceconstants(),
        kpts=(2, 2, 2),
        temperature=300,
        storage="memory",
        folder=str(tmp_path / "polar"),
    )
    ph_nac_off = Phonons(
        forceconstants=_polar_forceconstants(),
        kpts=(2, 2, 2),
        temperature=300,
        storage="memory",
        folder=str(tmp_path / "polar"),
        is_nac=False,
    )

    assert not hasattr(ph_default, "ifc_cache_key")
    assert ph_default.get_folder_from_label("") == str(tmp_path / "run")
    assert ph_periodic.get_folder_from_label("") == str(tmp_path / "run") + "/periodic"
    assert ph_ws.get_folder_from_label("") == str(tmp_path / "run") + "/wigner_seitz"
    assert ph_nac_on.get_folder_from_label("") == str(tmp_path / "polar") + "/2_2_2"
    assert ph_nac_off.get_folder_from_label("") == str(tmp_path / "polar") + "/2_2_2/nac_off"
    for path in (
        ph_default.get_folder_from_label("<temperature>/<statistics>"),
        ph_periodic.get_folder_from_label("<temperature>/<statistics>"),
        ph_ws.get_folder_from_label("<temperature>/<statistics>"),
        ph_nac_on.get_folder_from_label("<temperature>/<statistics>"),
        ph_nac_off.get_folder_from_label("<temperature>/<statistics>"),
    ):
        assert "/ifc_" not in path
        assert "v4_" not in path
        assert "v2_" not in path


def test_storage_path_is_stable_across_lazy_ifc3_loading(tmp_path):
    """Loading forceconstants._third mid-session must not mutate harmonic or anharmonic paths."""
    forceconstants = _forceconstants(third_supercell=(2, 1, 1))
    phonons = _phonons(forceconstants, tmp_path / "stable")
    before_harmonic = phonons.get_folder_from_label("")
    before_temp = phonons.get_folder_from_label("<temperature>/<statistics>")

    grid = SupercellGrid(np.diag([2, 1, 1]))
    forceconstants._third = SimpleNamespace(
        translation_support=TranslationSupport(
            [[0, 0, 0], [2, 0, 0]], grid, provenance="file"
        )
    )

    assert phonons.get_folder_from_label("") == before_harmonic
    assert phonons.get_folder_from_label("<temperature>/<statistics>") == before_temp


def test_is_unfolding_maps_to_wigner_seitz_plan(tmp_path):
    """is_unfolding=True selects the wigner-seitz interpolation plan."""
    forceconstants = _forceconstants(pbc=(True, True, False))

    phonons = _phonons(forceconstants, tmp_path, is_unfolding=True)
    assert phonons.is_unfolding is True
    assert phonons.ifc_interpolation == "wigner-seitz"


def test_is_nw_with_unfolding_constructs(tmp_path):
    """is_nw combined with is_unfolding is accepted by the new API."""
    forceconstants = _forceconstants(pbc=(False, False, True))

    phonons = _phonons(forceconstants, tmp_path, is_nw=True, is_unfolding=True)
    assert phonons.is_nw is True
    assert phonons.ifc_interpolation == "wigner-seitz"


def test_third_interpolation_cache_keys_on_content_not_object_identity():
    """An in-place IFC3 mutation must invalidate the interpolation cache."""
    forceconstants = ForceConstants.from_folder(
        folder="kaldo/tests/si-crystal/qe",
        supercell=(3, 3, 3),
        third_supercell=(3, 3, 3),
        format="qe-sheng",
    )
    third = forceconstants.third
    before = float(np.abs(third.get_interpolation("wigner-seitz").value.data).sum())
    third.value.data[0] *= 3.0
    try:
        after = float(
            np.abs(third.get_interpolation("wigner-seitz").value.data).sum()
        )
    finally:
        third.value.data[0] /= 3.0
    assert after != before


def test_second_digest_memo_hits_on_identity_and_misses_on_reassignment(monkeypatch):
    """The IFC2 digest runs once per source tensor and refreshes on reassignment."""
    import kaldo.observables.harmonic_with_q as hwq_module
    from kaldo.observables.harmonic_with_q import HarmonicWithQ

    forceconstants = ForceConstants.from_folder(
        folder="kaldo/tests/si-crystal",
        supercell=(3, 3, 3),
        format="eskm",
        only_second=True,
    )
    calls = []
    original = hwq_module._ifc2_source_digest

    def counting(value):
        calls.append(1)
        return original(value)

    monkeypatch.setattr(hwq_module, "_ifc2_source_digest", counting)
    q_point = np.array([0.25, 0.0, 0.0])
    first = HarmonicWithQ(q_point, forceconstants.second, storage="memory").frequency.flatten()
    HarmonicWithQ(q_point, forceconstants.second, storage="memory").frequency
    assert len(calls) == 1
    forceconstants.second.value = forceconstants.second.value * 1.05
    try:
        del forceconstants.second._dynmat
    except AttributeError:
        pass
    scaled = HarmonicWithQ(q_point, forceconstants.second, storage="memory").frequency.flatten()
    assert len(calls) == 2
    np.testing.assert_allclose(scaled, first * np.sqrt(1.05), rtol=1e-6)


def _polar_forceconstants(pbc=True):
    forceconstants = _forceconstants(pbc=pbc)
    atoms = forceconstants.second.atoms
    atoms.info["dielectric"] = np.eye(3)
    atoms.set_array("charges", np.ones((1, 3, 3)))
    return forceconstants


def test_public_selector_matrix(tmp_path):
    """The public keyword, is_unfolding, and their combinations."""
    forceconstants = _forceconstants()
    assert _phonons(forceconstants, tmp_path / "a").ifc_interpolation == "auto"
    explicit = _phonons(
        forceconstants, tmp_path / "b", ifc_interpolation="periodic"
    )
    assert explicit.ifc_interpolation == "periodic"
    assert explicit.ifc_interpolation_resolved == "periodic"
    assert _phonons(
        forceconstants, tmp_path / "c", is_unfolding=True
    ).ifc_interpolation == "wigner-seitz"
    assert _phonons(
        forceconstants, tmp_path / "d", is_unfolding=True, ifc_interpolation="auto"
    ).ifc_interpolation == "wigner-seitz"
    assert _phonons(
        forceconstants,
        tmp_path / "e",
        is_unfolding=True,
        ifc_interpolation="wigner-seitz",
    ).ifc_interpolation == "wigner-seitz"
    assert _phonons(forceconstants, tmp_path / "f", is_unfolding=1).is_unfolding is True
    with pytest.raises(ValueError, match="contradicts"):
        _phonons(
            forceconstants,
            tmp_path / "g",
            is_unfolding=True,
            ifc_interpolation="periodic",
        )
    with pytest.raises(ValueError, match="ifc_interpolation"):
        _phonons(
            forceconstants,
            tmp_path / "h",
            is_unfolding=True,
            ifc_interpolation="bogus",
        )


def test_private_alias_keeps_230_precedence(tmp_path):
    """The silent 2.3.0 alias wins over is_unfolding and stays validated."""
    forceconstants = _forceconstants()
    assert _phonons(
        forceconstants,
        tmp_path / "a",
        is_unfolding=True,
        _ifc_interpolation="periodic",
    ).ifc_interpolation == "periodic"
    assert _phonons(
        forceconstants, tmp_path / "b", is_unfolding=True, _ifc_interpolation="auto"
    ).ifc_interpolation == "auto"
    with pytest.raises(ValueError, match="_ifc_interpolation"):
        _phonons(forceconstants, tmp_path / "c", _ifc_interpolation="bogus")
    with pytest.raises(ValueError, match="disagree"):
        _phonons(
            forceconstants,
            tmp_path / "d",
            ifc_interpolation="auto",
            _ifc_interpolation="periodic",
        )
    agreeing = _phonons(
        forceconstants,
        tmp_path / "e",
        ifc_interpolation="periodic",
        _ifc_interpolation="periodic",
    )
    assert agreeing.ifc_interpolation == "periodic"


def test_public_selector_emits_no_future_warning(tmp_path):
    import warnings

    forceconstants = _forceconstants()
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        _phonons(forceconstants, tmp_path, ifc_interpolation="wigner-seitz")


def test_periodic_is_rejected_with_active_nac(tmp_path):
    with pytest.raises(ValueError, match="periodic"):
        Phonons(
            forceconstants=_polar_forceconstants(),
            kpts=(1, 1, 1),
            temperature=300,
            storage="memory",
            folder=str(tmp_path / "polar"),
            ifc_interpolation="periodic",
        )
    nac_off = Phonons(
        forceconstants=_polar_forceconstants(),
        kpts=(1, 1, 1),
        temperature=300,
        storage="memory",
        folder=str(tmp_path / "off"),
        is_nac=np.bool_(False),
        ifc_interpolation="periodic",
    )
    assert nac_off.is_nac is False
    assert nac_off.ifc_interpolation == "periodic"


def test_phonons_rejects_stored_nac_and_ws_caches_on_partial_pbc(tmp_path):
    """A pre-populated disk cache must not bypass partial-PBC guards on Phonons."""
    import os

    polar_fc = _polar_forceconstants(pbc=(False, False, True))
    polar_ph = Phonons(
        forceconstants=polar_fc,
        kpts=(1, 1, 1),
        temperature=300,
        storage="numpy",
        folder=str(tmp_path / "polar"),
    )
    polar_folder = polar_ph.get_folder_from_label("")
    os.makedirs(polar_folder, exist_ok=True)
    np.save(
        os.path.join(polar_folder, "frequency.npy"),
        np.zeros((1, 3), dtype=np.float64),
    )
    with pytest.raises(NotImplementedError, match="all three directions"):
        _ = polar_ph.frequency

    ws_fc = _forceconstants(pbc=(False, False, True))
    ws_ph = Phonons(
        forceconstants=ws_fc,
        kpts=(1, 1, 1),
        temperature=300,
        storage="numpy",
        folder=str(tmp_path / "ws"),
        is_unfolding=True,
    )
    # Construction and metadata inspection stay valid; reading cached data fails.
    assert ws_ph.ifc_interpolation == "wigner-seitz"
    ws_folder = ws_ph.get_folder_from_label("")
    os.makedirs(ws_folder, exist_ok=True)
    np.save(
        os.path.join(ws_folder, "frequency.npy"),
        np.zeros((1, 3), dtype=np.float64),
    )
    with pytest.raises(NotImplementedError, match="all three directions"):
        _ = ws_ph.frequency
