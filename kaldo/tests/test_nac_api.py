import numpy as np
import pytest
from ase.build import bulk

from kaldo.forceconstants import ForceConstants
from kaldo.observables.harmonic_with_q import HarmonicWithQ, _resolve_nac_activation


def nacl_phonopy_debug_supercell_matrix():
    return np.array([[-2, 2, 2], [2, -2, 2], [2, 2, -2]], dtype=int)


def nacl_phonopy_debug_supercell_matrix_att3():
    return np.diag([8, 8, 8]).astype(int)


@pytest.fixture
def nac_second_order(tmp_path_factory):
    forceconstants = ForceConstants.from_folder(
        folder="kaldo/tests/nacl_phonopy",
        supercell=[8, 8, 8],
        only_second=True,
        is_acoustic_sum=True,
        format="shengbte-qe",
    )
    forceconstants.second.folder = str(tmp_path_factory.mktemp("nac_runtime_cache"))
    # The machinery tests attach charges to the file constants and exercise the
    # non-analytic correction pipeline as if they were total force constants.
    forceconstants.second.atoms.info.pop("dipole_subtracted_fc", None)
    forceconstants.second._qe_q2r_header = None
    return forceconstants.second


def test_second_order_nac_short_range_force_constants_use_lazy_numpy_cache(
    nac_second_order, tmp_path, monkeypatch
):
    original_folder = nac_second_order.folder
    nac_second_order.folder = str(tmp_path)
    try:
        expected = np.arange(2 * 4 * 3 * 3, dtype=float).reshape(2, 4, 3, 3)
        calls = {"count": 0}

        def calculate_once():
            calls["count"] += 1
            return expected

        monkeypatch.setattr(
            nac_second_order,
            "calculate_nac_short_range_force_constants",
            calculate_once,
        )
        np.testing.assert_allclose(
            nac_second_order.nac_short_range_force_constants,
            expected,
            rtol=0.0,
            atol=0.0,
        )
        assert calls["count"] == 1
        default_key = nac_second_order._nac_short_range_cache_key()
        assert (tmp_path / f"nac_short_range_force_constants_{default_key}.npy").exists()
        assert not (tmp_path / "nac_short_range_force_constants.npy").exists()
        assert (
            nac_second_order._nac_short_range_cache_key(np.diag(nac_second_order.supercell))
            == default_key
        )

        def fail_if_recomputed():
            raise AssertionError(
                "cached NAC short-range force constants were not reused"
            )

        monkeypatch.setattr(
            nac_second_order,
            "calculate_nac_short_range_force_constants",
            fail_if_recomputed,
        )
        np.testing.assert_allclose(
            nac_second_order.nac_short_range_force_constants,
            expected,
            rtol=0.0,
            atol=0.0,
        )
    finally:
        nac_second_order.folder = original_folder


def test_second_order_nac_short_range_force_constants_use_matrix_specific_cache(
    nac_second_order, tmp_path, monkeypatch
):
    original_folder = nac_second_order.folder
    nac_second_order.folder = str(tmp_path)
    try:
        matrix = nacl_phonopy_debug_supercell_matrix()
        expected = np.arange(2 * 64 * 3 * 3, dtype=float).reshape(2, 64, 3, 3)
        calls = {"count": 0}

        def calculate_once(nac_bvk_supercell_matrix=None):
            calls["count"] += 1
            np.testing.assert_array_equal(nac_bvk_supercell_matrix, matrix)
            return expected

        monkeypatch.setattr(
            nac_second_order,
            "calculate_nac_short_range_force_constants",
            calculate_once,
        )
        actual = nac_second_order.get_nac_short_range_force_constants(matrix)
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=0.0)
        assert calls["count"] == 1

        matrix_key = nac_second_order._nac_short_range_cache_key(matrix)
        assert matrix_key != nac_second_order._nac_short_range_cache_key()
        property_name = "nac_short_range_force_constants_" + matrix_key
        assert (tmp_path / f"{property_name}.npy").exists()

        def fail_if_recomputed(nac_bvk_supercell_matrix=None):
            raise AssertionError("matrix-specific NAC cache was not reused")

        monkeypatch.setattr(
            nac_second_order,
            "calculate_nac_short_range_force_constants",
            fail_if_recomputed,
        )
        actual = nac_second_order.get_nac_short_range_force_constants(matrix)
        np.testing.assert_allclose(actual, expected)
    finally:
        nac_second_order.folder = original_folder


def test_second_order_nac_short_range_force_constants_reuse_in_memory_matrix_cache(
    nac_second_order, tmp_path, monkeypatch
):
    original_folder = nac_second_order.folder
    nac_second_order.folder = str(tmp_path)
    try:
        matrix = nacl_phonopy_debug_supercell_matrix()
        expected = np.arange(2 * 64 * 3 * 3, dtype=float).reshape(2, 64, 3, 3)

        def calculate_once(nac_bvk_supercell_matrix=None):
            np.testing.assert_array_equal(nac_bvk_supercell_matrix, matrix)
            return expected

        monkeypatch.setattr(
            nac_second_order,
            "calculate_nac_short_range_force_constants",
            calculate_once,
        )
        first = nac_second_order.get_nac_short_range_force_constants(matrix)
        np.testing.assert_allclose(first, expected)

        def fail_if_loaded(*args, **kwargs):
            raise AssertionError("matrix-specific NAC array was not reused from memory")

        monkeypatch.setattr(nac_second_order, "_load_property", fail_if_loaded)
        monkeypatch.setattr(
            nac_second_order,
            "calculate_nac_short_range_force_constants",
            fail_if_loaded,
        )
        second = nac_second_order.get_nac_short_range_force_constants(matrix)
        np.testing.assert_allclose(second, expected)
    finally:
        nac_second_order.folder = original_folder


def test_nac_velocity_shape_and_finite(nac_second_order):
    phonon = HarmonicWithQ(
        q_point=np.array([0.1, 0.0, 0.0]),
        second=nac_second_order,
        storage="memory",
        nac_bvk_supercell_matrix=nacl_phonopy_debug_supercell_matrix_att3(),
    )
    velocity = phonon.velocity
    assert velocity.shape == (1, 6, 3)
    assert np.isfinite(velocity).all()


def test_dielectric_without_charges_raises():
    forceconstants = ForceConstants.from_folder(
        folder="kaldo/tests/nacl_phonopy",
        supercell=[8, 8, 8],
        only_second=True,
        is_acoustic_sum=True,
        format="shengbte-qe",
    )
    second = forceconstants.second
    # These fixtures attach reference charges by hand and exercise the
    # machinery on the file constants as if they were totals.
    second.atoms.info.pop("dipole_subtracted_fc", None)
    if "charges" in second.atoms.arrays:
        del second.atoms.arrays["charges"]
    assert "dielectric" in second.atoms.info
    with pytest.raises(ValueError, match="charges"):
        HarmonicWithQ(q_point=np.zeros(3), second=second, storage="memory")
    # Explicit NAC-off is a diagnostic model and therefore does not require a
    # complete polar block that it has been instructed not to use.
    harmonic = HarmonicWithQ(
        q_point=np.zeros(3), second=second, storage="memory", is_nac=False
    )
    assert harmonic.is_nac is False


def test_scalar_charges_are_not_polar_metadata():
    """A LAMMPS-style per-atom charge column is not a Born-charge block."""
    from ase import Atoms

    atoms = Atoms("NaCl", positions=[[0, 0, 0], [2.8, 0, 0]], cell=np.eye(3) * 5.6)
    atoms.set_array("charges", np.array([1.0, -1.0]))
    assert _resolve_nac_activation(atoms, None) is False

    atoms.info["dielectric"] = np.eye(3) * 2.5
    with pytest.raises(ValueError, match=r"has shape \(2,\)"):
        _resolve_nac_activation(atoms, None)
    with pytest.raises(ValueError, match=r"has shape \(2,\)"):
        _resolve_nac_activation(atoms, True)
    assert _resolve_nac_activation(atoms, False) is False


def test_required_nac_without_polar_metadata_has_actionable_error(nac_second_order):
    """An explicit NAC request should identify missing data and alternatives."""
    second = nac_second_order
    second.atoms.info.pop("dielectric", None)
    if "charges" in second.atoms.arrays:
        del second.atoms.arrays["charges"]

    with pytest.raises(ValueError) as error:
        HarmonicWithQ(
            q_point=np.zeros(3), second=second, storage="memory", is_nac=True
        )

    message = str(error.value)
    assert "atoms.info['dielectric'] is missing" in message
    assert "atoms.arrays['charges'] is missing" in message
    assert "is_nac=None for automatic detection" in message
    assert "is_nac=False to disable NAC" in message


# ---- QE q2r short-range convention ----
# q2r.x writes dipole-subtracted IFCs when the file embeds dielectric and Born
# data. The loader preserves that provenance and the harmonic NAC path adds the
# matching QE rigid-ion correction without applying Gonze subtraction again.
@pytest.fixture(scope="module")
def mgo_second(tmp_path_factory):
    forceconstants = ForceConstants.from_folder(
        folder="kaldo/tests/mgo",
        supercell=[5, 5, 5],
        only_second=True,
        format="qe-d3q",
    )
    second = forceconstants.second
    second.folder = str(tmp_path_factory.mktemp("mgo_nac_test"))
    return second


def test_embedded_charges_mark_the_convention(mgo_second):
    assert mgo_second.atoms.info.get("dipole_subtracted_fc") is True
    assert "dielectric" in mgo_second.atoms.info
    assert "charges" in mgo_second.atoms.arrays


def test_explicit_nac_control_supports_auto_required_and_off_modes(mgo_second):
    """NAC defaults to auto but can be required or disabled explicitly."""
    q_point = np.array([0.3, 0.0, 0.3], dtype=np.float64)
    automatic = HarmonicWithQ(
        q_point=q_point,
        second=mgo_second,
        storage="memory",
        ifc_interpolation="auto",
    )
    required = HarmonicWithQ(
        q_point=q_point,
        second=mgo_second,
        storage="memory",
        ifc_interpolation="auto",
        is_nac=True,
    )
    disabled = HarmonicWithQ(
        q_point=q_point,
        second=mgo_second,
        storage="memory",
        ifc_interpolation="auto",
        is_nac=False,
    )

    assert automatic.is_nac is True
    assert required.is_nac is True
    assert disabled.is_nac is False
    assert disabled.get_folder_from_label("").endswith("/nac_off")
    assert disabled.get_folder_from_label("") != automatic.get_folder_from_label("")
    np.testing.assert_allclose(
        required.frequency,
        automatic.frequency,
        rtol=0.0,
        atol=0.0,
    )
    assert np.max(np.abs(disabled.frequency - automatic.frequency)) > 0.1


@pytest.mark.parametrize(
    "q_point, expected_frequency_cm, degenerate_pairs",
    [
        pytest.param(
            [0.3, 0.0, 0.3],
            [239.7640, 239.7640, 367.6916, 422.9322, 422.9322, 582.6500],
            ((0, 1), (3, 4)),
            id="q-0.3-0-0.3",
        ),
        pytest.param(
            [0.1, 0.0, 0.0],
            [77.0501, 77.0501, 135.2487, 389.4064, 389.4064, 691.1982],
            ((0, 1), (3, 4)),
            id="q-0.1-0-0",
        ),
        pytest.param(
            [0.15, 0.15, 0.15],
            [113.7407, 113.7407, 200.8237, 387.8639, 387.8639, 684.7630],
            ((0, 1), (3, 4)),
            id="q-0.15-0.15-0.15",
        ),
        pytest.param(
            [0.3, 0.1, 0.0],
            [203.9083, 210.4709, 344.9263, 386.7525, 394.9880, 643.5431],
            (),
            id="q-0.3-0.1-0",
        ),
    ],
)
def test_qe_q2r_frequencies_match_matdyn_off_gamma(
    mgo_second, q_point, expected_frequency_cm, degenerate_pairs
):
    """Match all four QE matdyn.x controls retained by the legacy-bug branch."""
    phonon = HarmonicWithQ(
        q_point=np.asarray(q_point, dtype=np.float64),
        second=mgo_second,
        storage="memory",
        ifc_interpolation="auto",
    )
    frequency_cm = phonon.frequency[0] * 33.3564095198152
    assert frequency_cm.shape == (6,)
    assert np.isfinite(frequency_cm).all()
    # QE 7.6 matdyn.x with asr='simple'. These replace branch-generated values
    # from the plain replica transform and cover several directions away from
    # the defining q2r mesh without relaxing the former single-point tolerance.
    np.testing.assert_allclose(
        frequency_cm,
        expected_frequency_cm,
        rtol=0.0,
        atol=1.0e-2,
    )
    for left, right in degenerate_pairs:
        np.testing.assert_allclose(
            frequency_cm[left],
            frequency_cm[right],
            rtol=0.0,
            atol=5.0e-6,
        )


def test_qe_nac_velocity_uses_the_corrected_dispersion_gradient(mgo_second):
    """Keep the QE velocity correction without relaxing the legacy tolerance."""
    phonon = HarmonicWithQ(
        q_point=np.array([0.3, 0.0, 0.3], dtype=np.float64),
        second=mgo_second,
        storage="memory",
        ifc_interpolation="auto",
    )
    velocity_norm = np.linalg.norm(np.asarray(phonon.velocity), axis=-1).reshape(-1)
    # The removed reference [33.906, 33.906, 32.844, 8.682, 8.682, 21.596]
    # came from a velocity operator that was not the gradient of the dynamical
    # matrix. Central finite differences give the corrected values below.
    np.testing.assert_allclose(
        velocity_norm,
        [29.512, 29.512, 46.846, 9.993, 9.993, 32.476],
        rtol=0.0,
        atol=5.0e-3,
    )


def test_bvk_matrix_must_match_the_force_constant_grid(nac_second_order):
    """The short-range pipeline pairs the interleaved force constants (fixed
    enumeration on the FC supercell) with the mapping's translation ordering,
    so any other BvK lattice must be refused loudly instead of failing as an
    opaque broadcast error, or worse, silently mispairing blocks."""
    non_diagonal = np.array([[-2, 2, 2], [2, -2, 2], [2, 2, -2]], dtype=int)
    with pytest.raises(NotImplementedError, match="diag"):
        nac_second_order.calculate_nac_short_range_force_constants(non_diagonal)
    mismatched_diagonal = np.diag([4, 4, 4]).astype(int)
    with pytest.raises(NotImplementedError, match="diag"):
        nac_second_order.calculate_nac_short_range_force_constants(mismatched_diagonal)


def test_scalar_charge_column_is_not_polar_metadata():
    """A per-atom charge column (LAMMPS/extxyz) must not look like Born data."""
    atoms = bulk("Si", "diamond", a=5.43)
    atoms.set_array("charges", np.full(len(atoms), 0.3))
    assert _resolve_nac_activation(atoms, None) is False
    with pytest.raises(ValueError, match=r"shape \(2,\)"):
        _resolve_nac_activation(atoms, True)


def test_born_charges_without_dielectric_point_to_is_nac_false():
    """Nonzero Born charges without a dielectric tensor fail actionably."""
    atoms = bulk("Si", "diamond", a=5.43)
    atoms.set_array("charges", np.tile(np.eye(3) * 2.0, (len(atoms), 1, 1)))
    with pytest.raises(ValueError, match="is_nac=False"):
        _resolve_nac_activation(atoms, None)


def test_nac_input_guards():
    """Deferred or invalid NAC inputs fail loudly instead of being ignored."""
    from types import SimpleNamespace
    from kaldo.controllers.nac import build_mapping, normalize_bvk_supercell_matrix

    with pytest.raises(ValueError, match="integer-valued"):
        normalize_bvk_supercell_matrix(np.diag([1.9, 2.0, 2.0]))
    with pytest.raises(ValueError, match="integer-valued"):
        normalize_bvk_supercell_matrix(np.diag([100000.5, 2.0, 2.0]))
    with pytest.raises(ValueError, match="integer-valued"):
        normalize_bvk_supercell_matrix(np.full((3, 3), np.inf))

    fake_second = SimpleNamespace(supercell=np.array([[3, 1, 0], [0, 3, 0], [0, 0, 3]]))
    with pytest.raises(NotImplementedError, match="diagonal supercells only"):
        build_mapping(fake_second)


def test_nac_gamma_guards(mgo_second):
    """Zero approach direction and thresholded NAC diagnostics are rejected."""
    with pytest.raises(ValueError, match="nonzero direction"):
        HarmonicWithQ(np.zeros(3), mgo_second, storage="memory", nac_q_direction=(0, 0, 0))
    with pytest.raises(ValueError, match="distance_threshold"):
        HarmonicWithQ(np.zeros(3), mgo_second, storage="memory", distance_threshold=15.0)
    with pytest.raises(ValueError, match="finite 3-vector"):
        HarmonicWithQ(np.zeros(3), mgo_second, storage="memory", nac_q_direction=(1, 0))
    with pytest.raises(NotImplementedError, match="heat-flux operator"):
        HarmonicWithQ(
            np.array([0.2, 0.0, 0.0]), mgo_second, storage="memory"
        ).calculate_sij(0)


def test_nac_dispersion_pins_a_degenerate_pair(mgo_second):
    """MgO at q=(0.3, 0, 0.3): one acoustic and one optical degenerate pair."""
    q_point = np.array([0.3, 0.0, 0.3])
    frequency_expected = np.array(
        [7.18794357, 7.18794363, 11.02311516, 12.67918914, 12.67918918, 17.46740768]
    )
    frequency = HarmonicWithQ(q_point, mgo_second, storage="memory", is_unfolding=True).frequency
    np.testing.assert_array_almost_equal(frequency_expected, frequency.flatten(), decimal=2)


def test_phonons_forwards_nac_q_direction(monkeypatch):
    """The kwarg reaches every HarmonicWithQ construction, cubic symmetry aside."""
    import kaldo.phonons as phonons_module
    from kaldo.phonons import Phonons

    forceconstants = ForceConstants.from_folder(
        folder="kaldo/tests/mgo", supercell=[5, 5, 5], format="qe-d3q", only_second=True
    )
    captured = []
    original = phonons_module.HarmonicWithQ

    def capturing(*args, **kwargs):
        captured.append(kwargs.get("nac_q_direction"))
        return original(*args, **kwargs)

    monkeypatch.setattr(phonons_module, "HarmonicWithQ", capturing)
    phonons = Phonons(
        forceconstants=forceconstants, kpts=[1, 1, 1], temperature=300,
        storage="memory", nac_q_direction=(0, 1, 0),
    )
    phonons.frequency
    assert captured and all(tuple(d) == (0, 1, 0) for d in captured)


def _make_polar_rocksalt_second(
    folder,
    *,
    a=5.64,
    charge_scale=1.1,
    dielectric_scale=2.4,
    nac_factor=None,
    mass_scale=1.0,
    ifc_scale=1.0,
    ifc_dtype=np.float64,
    swap_translations=False,
    pbc=True,
):
    """Build a compact 2x2x2 polar rocksalt SecondOrder for fast NAC cache tests."""
    from ase import Atoms
    from kaldo.grid import SupercellGrid, TranslationSupport
    from kaldo.observables.secondorder import SecondOrder

    atoms = Atoms(
        "NaCl",
        positions=[[0.0, 0.0, 0.0], [a / 2.0, 0.0, 0.0]],
        cell=np.eye(3) * a,
        pbc=pbc,
    )
    if mass_scale != 1.0:
        atoms.set_masses(atoms.get_masses() * mass_scale)
    atoms.info["dielectric"] = np.eye(3, dtype=np.float64) * dielectric_scale
    atoms.set_array(
        "charges",
        np.array(
            [np.eye(3) * charge_scale, -np.eye(3) * charge_scale],
            dtype=np.float64,
        ),
    )
    if nac_factor is not None:
        atoms.info["nac_factor"] = nac_factor

    grid = SupercellGrid(np.diag([2, 2, 2]), order="C")
    support = TranslationSupport.periodic(grid, order="C")
    if swap_translations:
        swapped = support.translations.copy()
        swapped[[1, 2]] = swapped[[2, 1]]
        support = TranslationSupport(swapped, grid, provenance="periodic")

    value = np.zeros((1, 2, 3, 8, 2, 3), dtype=np.float64)
    for atom in range(2):
        for axis in range(3):
            value[0, atom, axis, 0, atom, axis] = 12.0 * ifc_scale
            value[0, atom, axis, 0, 1 - atom, axis] = -8.0 * ifc_scale
            value[0, atom, axis, 1, 1 - atom, axis] = -3.0 * ifc_scale
            value[0, atom, axis, 2, 1 - atom, axis] = -1.0 * ifc_scale
    value = value.astype(ifc_dtype)
    return SecondOrder.from_supercell(
        atoms=atoms,
        grid_type="C",
        supercell=(2, 2, 2),
        value=value,
        is_acoustic_sum=False,
        folder=str(folder),
        translation_support=support,
    )


def test_conductivity_inherits_nac_off_cache_namespace(tmp_path, monkeypatch):
    """Conductivity with is_nac=False must not reuse polar transport caches."""
    from kaldo.conductivity import Conductivity
    from kaldo.phonons import Phonons

    fc = ForceConstants.from_folder(
        folder="kaldo/tests/mgo",
        supercell=[5, 5, 5],
        only_second=True,
        format="qe-d3q",
    )
    fc.second.folder = str(tmp_path / "mgo_sec")
    shared = str(tmp_path / "transport")

    ph_on = Phonons(
        forceconstants=fc, kpts=(3, 1, 1), temperature=300.0, storage="numpy", folder=shared
    )
    ph_off = Phonons(
        forceconstants=fc,
        kpts=(3, 1, 1),
        temperature=300.0,
        storage="numpy",
        folder=shared,
        is_nac=False,
    )
    ph_off_np = Phonons(
        forceconstants=fc,
        kpts=(3, 1, 1),
        temperature=300.0,
        storage="memory",
        folder=shared,
        is_nac=np.bool_(False),
    )

    cond_on = Conductivity(phonons=ph_on, method="rta", storage="numpy")
    cond_off = Conductivity(phonons=ph_off, method="rta", storage="numpy")
    cond_off_np = Conductivity(phonons=ph_off_np, method="rta", storage="memory")

    assert not cond_on.get_folder_from_label("").endswith("/nac_off")
    assert cond_off.get_folder_from_label("").endswith("/nac_off")
    assert cond_off_np.get_folder_from_label("").endswith("/nac_off")
    assert cond_off.get_folder_from_label("") != cond_on.get_folder_from_label("")

    # Supply uniform finite linewidths so RTA transport runs without IFC3.
    const_bw = np.full((ph_on.n_k_points, ph_on.n_modes), 0.5, dtype=np.float64)
    monkeypatch.setattr(Phonons, "bandwidth", property(lambda self: const_bw))

    kappa_on = np.asarray(cond_on.conductivity).copy()
    kappa_off = np.asarray(cond_off.conductivity).copy()
    kappa_off_cold = np.asarray(cond_off_np.conductivity).copy()

    assert np.isfinite(kappa_on).all()
    assert np.isfinite(kappa_off).all()
    assert float(np.max(np.abs(kappa_on - kappa_off))) > 1e-1
    np.testing.assert_allclose(kappa_off, kappa_off_cold, rtol=1e-12, atol=1e-12)

    # A fresh Conductivity(is_nac=False) in the same folder reloads the /nac_off/ cache.
    ph_off_reload = Phonons(
        forceconstants=fc,
        kpts=(3, 1, 1),
        temperature=300.0,
        storage="numpy",
        folder=shared,
        is_nac=False,
    )
    cond_off_reload = Conductivity(phonons=ph_off_reload, method="rta", storage="numpy")

    def fail_if_recomputed(*args, **kwargs):
        raise AssertionError("expected /nac_off/ conductivity cache hit")

    monkeypatch.setattr(cond_off_reload, "_save_property", fail_if_recomputed)
    np.testing.assert_allclose(
        cond_off_reload.conductivity, kappa_off_cold, rtol=1e-12, atol=1e-12
    )


def test_second_order_nac_short_range_disk_reuse_and_default_bvk_sharing(
    tmp_path, monkeypatch
):
    """Fresh SecondOrder reuses keyed disk cache and shares default and explicit diagonal BvK."""
    shared = tmp_path / "shared_sec"
    second_a = _make_polar_rocksalt_second(shared)
    fc_default = second_a.nac_short_range_force_constants.copy()

    def fail_if_called(*args, **kwargs):
        raise AssertionError("cached Gonze short-range IFCs should be reused")

    # Explicit diag(supercell) hits the same in-memory entry as matrix=None.
    monkeypatch.setattr(second_a, "_load_property", fail_if_called)
    monkeypatch.setattr(second_a, "calculate_nac_short_range_force_constants", fail_if_called)
    fc_diag = second_a.get_nac_short_range_force_constants(np.diag(second_a.supercell))
    np.testing.assert_allclose(fc_diag, fc_default, rtol=0.0, atol=0.0)

    # Fresh SecondOrder with identical inputs reuses the keyed disk file.
    second_b = _make_polar_rocksalt_second(shared)
    monkeypatch.setattr(second_b, "calculate_nac_short_range_force_constants", fail_if_called)
    fc_reloaded = second_b.nac_short_range_force_constants
    np.testing.assert_allclose(fc_reloaded, fc_default, rtol=0.0, atol=0.0)


def test_second_order_nac_does_not_rehash_ifc2_at_every_q(tmp_path, monkeypatch):
    """Repeated HarmonicWithQ evaluations hash IFC2 once until value is replaced."""
    import kaldo.observables.secondorder as secondorder_module

    second = _make_polar_rocksalt_second(tmp_path / "sec")
    calls = []
    original = secondorder_module._ifc2_source_digest

    def counting(value):
        calls.append(1)
        return original(value)

    monkeypatch.setattr(secondorder_module, "_ifc2_source_digest", counting)
    q_points = [
        np.array([0.05, 0.0, 0.0]),
        np.array([0.10, 0.02, 0.0]),
        np.array([0.15, 0.05, 0.05]),
        np.array([0.20, 0.10, 0.0]),
        np.array([0.25, 0.25, 0.25]),
    ]
    for q_point in q_points:
        HarmonicWithQ(q_point, second, storage="memory").frequency
    assert len(calls) == 1

    second.value = second.value * 1.1
    HarmonicWithQ(q_points[0], second, storage="memory").frequency
    assert len(calls) == 2


def test_second_order_nac_refreshes_on_warm_and_fresh_input_mutations(tmp_path):
    """Mutating IFC2, support, geometry, charges, dielectric, nac_factor, or masses never returns stale caches."""
    import ase.units as units
    from kaldo.grid import TranslationSupport

    shared = tmp_path / "shared"
    q_point = np.array([0.08, 0.01, 0.03], dtype=np.float64)

    # Warm the shared folder and the warm SecondOrder object.
    warm = _make_polar_rocksalt_second(shared)
    fc_base = warm.nac_short_range_force_constants.copy()
    freq_base = np.asarray(HarmonicWithQ(q_point, warm, storage="memory").frequency).copy()

    # Omitted nac_factor and explicit default Hartree*Bohr share the exact same key.
    explicit_default = _make_polar_rocksalt_second(
        tmp_path / "explicit_default", nac_factor=units.Hartree * units.Bohr
    )
    assert explicit_default._nac_short_range_cache_key() == warm._nac_short_range_cache_key()
    assert explicit_default._nac_precomputed_cache_key() == warm._nac_precomputed_cache_key()

    # 1. Reassigned IFC2 value.
    cold_ifc = _make_polar_rocksalt_second(tmp_path / "cold_ifc", ifc_scale=1.5)
    fc_cold_ifc = cold_ifc.nac_short_range_force_constants.copy()
    warm.value = cold_ifc.value.copy()
    np.testing.assert_allclose(
        warm.nac_short_range_force_constants, fc_cold_ifc, rtol=1e-12, atol=1e-12
    )
    fresh_ifc = _make_polar_rocksalt_second(shared, ifc_scale=1.5)
    np.testing.assert_allclose(
        fresh_ifc.nac_short_range_force_constants, fc_cold_ifc, rtol=1e-12, atol=1e-12
    )
    assert float(np.max(np.abs(fc_cold_ifc - fc_base))) > 0.5

    # 2. Typed IFC2 dtype distinction (float32 vs float64).
    fresh_f32 = _make_polar_rocksalt_second(shared, ifc_dtype=np.float32)
    assert fresh_f32._nac_short_range_cache_key() != _make_polar_rocksalt_second(
        tmp_path / "ref_f64"
    )._nac_short_range_cache_key()
    cold_f32 = _make_polar_rocksalt_second(tmp_path / "cold_f32", ifc_dtype=np.float32)
    np.testing.assert_allclose(
        fresh_f32.nac_short_range_force_constants,
        cold_f32.nac_short_range_force_constants,
        rtol=1e-12,
        atol=1e-12,
    )

    # 3. Translation support swap with identical IFC2 bytes.
    cold_swap = _make_polar_rocksalt_second(tmp_path / "cold_swap", swap_translations=True)
    fc_cold_swap = cold_swap.nac_short_range_force_constants.copy()
    warm_swap = _make_polar_rocksalt_second(shared)
    _ = warm_swap.nac_short_range_force_constants
    swapped_t = warm_swap.translation_support.translations.copy()
    swapped_t[[1, 2]] = swapped_t[[2, 1]]
    warm_swap.translation_support = TranslationSupport(
        swapped_t, warm_swap.supercell_grid, provenance="periodic"
    )
    np.testing.assert_allclose(
        warm_swap.nac_short_range_force_constants, fc_cold_swap, rtol=1e-12, atol=1e-12
    )
    fresh_swap = _make_polar_rocksalt_second(shared, swap_translations=True)
    np.testing.assert_allclose(
        fresh_swap.nac_short_range_force_constants, fc_cold_swap, rtol=1e-12, atol=1e-12
    )
    assert float(np.max(np.abs(fc_cold_swap - fc_base))) > 0.5

    # 4. Born charges doubled (in-place mutation on warm object and fresh object).
    cold_chg = _make_polar_rocksalt_second(tmp_path / "cold_chg", charge_scale=2.2)
    fc_cold_chg = cold_chg.nac_short_range_force_constants.copy()
    freq_cold_chg = np.asarray(HarmonicWithQ(q_point, cold_chg, storage="memory").frequency)
    warm_chg = _make_polar_rocksalt_second(shared)
    _ = warm_chg.nac_short_range_force_constants
    _ = warm_chg.get_nac_precomputed()
    warm_chg.atoms.arrays["charges"] *= 2.0
    np.testing.assert_allclose(
        warm_chg.nac_short_range_force_constants, fc_cold_chg, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        HarmonicWithQ(q_point, warm_chg, storage="memory").frequency,
        freq_cold_chg,
        rtol=1e-12,
        atol=1e-12,
    )
    fresh_chg = _make_polar_rocksalt_second(shared, charge_scale=2.2)
    np.testing.assert_allclose(
        fresh_chg.nac_short_range_force_constants, fc_cold_chg, rtol=1e-12, atol=1e-12
    )
    assert float(np.max(np.abs(fc_cold_chg - fc_base))) > 0.1

    # 5. Dielectric scaled (in-place on warm object and fresh object).
    cold_eps = _make_polar_rocksalt_second(tmp_path / "cold_eps", dielectric_scale=3.6)
    fc_cold_eps = cold_eps.nac_short_range_force_constants.copy()
    warm_eps = _make_polar_rocksalt_second(shared)
    _ = warm_eps.nac_short_range_force_constants
    warm_eps.atoms.info["dielectric"] *= 1.5
    np.testing.assert_allclose(
        warm_eps.nac_short_range_force_constants, fc_cold_eps, rtol=1e-12, atol=1e-12
    )
    fresh_eps = _make_polar_rocksalt_second(shared, dielectric_scale=3.6)
    np.testing.assert_allclose(
        fresh_eps.nac_short_range_force_constants, fc_cold_eps, rtol=1e-12, atol=1e-12
    )
    assert float(np.max(np.abs(fc_cold_eps - fc_base))) > 0.05

    # 6. Effective nac_factor doubled (warm and fresh).
    doubled_factor = 2.0 * units.Hartree * units.Bohr
    cold_fac = _make_polar_rocksalt_second(tmp_path / "cold_fac", nac_factor=doubled_factor)
    fc_cold_fac = cold_fac.nac_short_range_force_constants.copy()
    freq_cold_fac = np.asarray(HarmonicWithQ(q_point, cold_fac, storage="memory").frequency)
    warm_fac = _make_polar_rocksalt_second(shared)
    _ = warm_fac.nac_short_range_force_constants
    _ = warm_fac.get_nac_precomputed()
    warm_fac.atoms.info["nac_factor"] = doubled_factor
    np.testing.assert_allclose(
        warm_fac.nac_short_range_force_constants, fc_cold_fac, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        HarmonicWithQ(q_point, warm_fac, storage="memory").frequency,
        freq_cold_fac,
        rtol=1e-12,
        atol=1e-12,
    )
    fresh_fac = _make_polar_rocksalt_second(shared, nac_factor=doubled_factor)
    np.testing.assert_allclose(
        fresh_fac.nac_short_range_force_constants, fc_cold_fac, rtol=1e-12, atol=1e-12
    )
    assert float(np.max(np.abs(fc_cold_fac - fc_base))) > 0.05

    # 7. Geometry scaled consistently (warm and fresh).
    cold_geo = _make_polar_rocksalt_second(tmp_path / "cold_geo", a=5.90)
    fc_cold_geo = cold_geo.nac_short_range_force_constants.copy()
    freq_cold_geo = np.asarray(HarmonicWithQ(q_point, cold_geo, storage="memory").frequency)
    warm_geo = _make_polar_rocksalt_second(shared)
    _ = warm_geo.nac_short_range_force_constants
    _ = warm_geo.get_nac_precomputed()
    scale = 5.90 / 5.64
    warm_geo.atoms.set_cell(warm_geo.atoms.cell * scale, scale_atoms=True)
    warm_geo.replicated_positions = warm_geo.replicated_positions * scale
    warm_geo._replicated_atoms = None
    np.testing.assert_allclose(
        warm_geo.nac_short_range_force_constants, fc_cold_geo, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        HarmonicWithQ(q_point, warm_geo, storage="memory").frequency,
        freq_cold_geo,
        rtol=1e-12,
        atol=1e-12,
    )
    fresh_geo = _make_polar_rocksalt_second(shared, a=5.90)
    np.testing.assert_allclose(
        fresh_geo.nac_short_range_force_constants, fc_cold_geo, rtol=1e-12, atol=1e-12
    )
    assert float(np.max(np.abs(fc_cold_geo - fc_base))) > 0.01

    # 8. Masses doubled on warm object: precomputed refreshes, force constants remain mass-independent.
    warm_mass = _make_polar_rocksalt_second(shared)
    key_before_mass = warm_mass._nac_short_range_cache_key()
    _ = warm_mass.get_nac_precomputed()
    warm_mass.atoms.set_masses(warm_mass.atoms.get_masses() * 2.0)
    assert warm_mass._nac_short_range_cache_key() == key_before_mass
    freq_heavy = np.asarray(HarmonicWithQ(q_point, warm_mass, storage="memory").frequency)
    np.testing.assert_allclose(
        freq_heavy, freq_base / np.sqrt(2.0), rtol=1e-12, atol=1e-12
    )
    cold_heavy = _make_polar_rocksalt_second(tmp_path / "cold_heavy", mass_scale=2.0)
    np.testing.assert_allclose(
        cold_heavy.nac_short_range_force_constants, fc_base, rtol=1e-12, atol=1e-12
    )


def test_second_order_nac_guards_and_qe_bypass_run_ahead_of_caches(tmp_path, monkeypatch):
    """Full-PBC, provenance, and QE bypass checks fire even after caches are warm."""
    from dataclasses import replace
    from kaldo.controllers import nac

    second = _make_polar_rocksalt_second(tmp_path / "gonze_guards")
    _ = second.nac_short_range_force_constants
    _ = second.get_nac_precomputed()

    # Flipping atoms.pbc must fail ahead of both memory and keyed disk caches.
    second.atoms.pbc = (True, True, False)
    with pytest.raises(NotImplementedError, match="all three directions"):
        _ = second.nac_short_range_force_constants
    with pytest.raises(NotImplementedError, match="all three directions"):
        second.get_nac_short_range_force_constants(np.diag(second.supercell))
    with pytest.raises(NotImplementedError, match="all three directions"):
        second.get_nac_precomputed()
    with pytest.raises(NotImplementedError, match="all three directions"):
        second.calculate_nac_short_range_force_constants()

    # Restoring full PBC and adding a bare dipole_subtracted_fc marker must fail ahead of caches.
    second.atoms.pbc = (True, True, True)
    second.atoms.info["dipole_subtracted_fc"] = True
    with pytest.raises(NotImplementedError, match="dipole-subtracted"):
        _ = second.nac_short_range_force_constants
    with pytest.raises(NotImplementedError, match="dipole-subtracted"):
        second.get_nac_short_range_force_constants(np.diag(second.supercell))
    with pytest.raises(NotImplementedError, match="dipole-subtracted"):
        second.get_nac_precomputed()

    # QE q2r bypasses Gonze subtraction, writes no Gonze .npy file, and refreshes on IFC2/header edits.
    mgo_fc = ForceConstants.from_folder(
        folder="kaldo/tests/mgo",
        supercell=[5, 5, 5],
        only_second=True,
        format="qe-d3q",
    )
    qe_dir = tmp_path / "qe_bypass"
    mgo = mgo_fc.second
    mgo.folder = str(qe_dir)

    def fail_if_gonze(*args, **kwargs):
        raise AssertionError("QE q2r must not run Gonze dipole subtraction")

    monkeypatch.setattr(nac, "_dipole_dipole_dynamical_matrix", fail_if_gonze)
    fc_qe_1 = mgo.nac_short_range_force_constants.copy()
    assert not qe_dir.exists() or list(qe_dir.glob("*.npy")) == []

    mgo.value = mgo.value * 1.5
    fc_qe_2 = mgo.nac_short_range_force_constants
    np.testing.assert_allclose(fc_qe_2, fc_qe_1 * 1.5, rtol=1e-12, atol=1e-12)

    bundle_1 = mgo.get_nac_precomputed()
    masses_1 = bundle_1["static_data"]["masses"].copy()
    mgo._qe_q2r_header = replace(
        mgo._qe_q2r_header, type_masses_amu=mgo._qe_q2r_header.type_masses_amu * 2.0
    )
    bundle_2 = mgo.get_nac_precomputed()
    np.testing.assert_allclose(
        bundle_2["static_data"]["masses"], masses_1 * 2.0, rtol=1e-12, atol=1e-12
    )


def test_second_order_nac_and_ordinary_paths_share_typed_ifc2_digest(tmp_path):
    """Ordinary-first and NAC-first share one typed IFC2 digest and distinguish dtypes."""
    q_point = np.array([0.08, 0.01, 0.03], dtype=np.float64)

    # 1. Ordinary-first (is_nac=False) vs NAC-first must produce identical Gonze keys.
    ordinary_first = _make_polar_rocksalt_second(tmp_path / "ord_first")
    nac_first = _make_polar_rocksalt_second(tmp_path / "nac_first")
    _ = HarmonicWithQ(q_point, ordinary_first, storage="memory", is_nac=False).frequency
    assert (
        ordinary_first._nac_short_range_cache_key()
        == nac_first._nac_short_range_cache_key()
    )

    # 2. Same raw bytes interpreted as native <f8 vs big-endian >f8 after ordinary-first.
    shared = tmp_path / "shared_endian"
    raw_scalar = bytes.fromhex("4010000000002040")
    val_le = float(np.frombuffer(raw_scalar, dtype="<f8")[0])
    val_be = float(np.frombuffer(raw_scalar, dtype=">f8")[0])
    assert abs(val_le - val_be) > 3.0

    sec_le = _make_polar_rocksalt_second(shared)
    sec_be = _make_polar_rocksalt_second(shared)
    arr_le = np.zeros_like(sec_le.value, dtype="<f8")
    for atom in range(2):
        for axis in range(3):
            arr_le[0, atom, axis, 0, atom, axis] = val_le
            arr_le[0, atom, axis, 0, 1 - atom, axis] = -val_le
    raw_bytes = arr_le.tobytes()
    arr_be = np.frombuffer(raw_bytes, dtype=">f8").reshape(arr_le.shape).copy()
    assert arr_le.tobytes() == arr_be.tobytes()
    assert arr_le.dtype != arr_be.dtype

    sec_le.value = arr_le
    sec_be.value = arr_be
    _ = HarmonicWithQ(q_point, sec_le, storage="memory", is_nac=False).frequency
    _ = HarmonicWithQ(q_point, sec_be, storage="memory", is_nac=False).frequency
    assert sec_le._nac_short_range_cache_key() != sec_be._nac_short_range_cache_key()

    fc_le = sec_le.nac_short_range_force_constants.copy()
    fc_be = sec_be.nac_short_range_force_constants.copy()

    cold_be = _make_polar_rocksalt_second(tmp_path / "cold_be")
    cold_be.value = arr_be.copy()
    fc_cold_be = cold_be.nac_short_range_force_constants.copy()

    assert float(np.max(np.abs(fc_le - fc_be))) > 1.0
    np.testing.assert_allclose(fc_be, fc_cold_be, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "phonons_extra",
    [{"broadening_kernel": "tdep"}, {"third_bandwidth": 0.5}],
    ids=["tdep", "fixed_tb"],
)
def test_nac_gonze_c_type_gauge_matches_non_nac_anharmonic_and_transport(phonons_extra):
    """Gonze NAC returns C-type eigenvectors/derivatives matching non-NAC as Z* -> 0 (#363)."""
    from kaldo.conductivity import Conductivity
    from kaldo.phonons import Phonons

    fc = ForceConstants.from_folder(
        "kaldo/tests/si-crystal", supercell=[3, 3, 3], format="eskm"
    )
    fc.second.storage = "memory"
    eps_z = 1e-4
    fc.atoms.arrays["charges"] = np.array(
        [eps_z * np.eye(3), -eps_z * np.eye(3)], dtype=float
    )
    fc.atoms.info["dielectric"] = np.eye(3, dtype=float)

    q_red = np.array([1.0 / 3.0, 0.0, 0.0])
    h_off = HarmonicWithQ(q_point=q_red, second=fc.second, is_nac=False, storage="memory")
    h_on = HarmonicWithQ(q_point=q_red, second=fc.second, is_nac=True, storage="memory")
    assert h_on._build_nac_static_data_runtime()["convention"] == "gonze_total"

    D_off = np.asarray(h_off._dynmat_fourier)
    D_on = h_on._calculate_nac_dynamical_matrix()
    np.testing.assert_allclose(D_on, D_off, rtol=1e-6, atol=1e-6)

    w2_on = h_on._eigensystem[0, :]
    e_on = h_on._eigensystem[1:, :]
    np.testing.assert_allclose(D_on @ e_on, e_on * w2_on[np.newaxis, :], rtol=1e-12, atol=1e-10)

    # Non-degenerate modes (indices 2, 3 at [1/3, 0, 0]) match polarization and derivative velocity.
    e_off = np.asarray(h_off._eigensystem)[1:, :]
    for mode_idx in (2, 3):
        overlap = abs(np.vdot(e_off[:, mode_idx], e_on[:, mode_idx]))
        assert overlap == pytest.approx(1.0, abs=1e-7)

    vel_on, deg_blocks = h_on._calculate_velocity_and_deg_blocks()
    freq_on = h_on.frequency[0]
    dD_c = [h_on.calculate_dynmat_derivatives(alpha) for alpha in range(3)]
    for alpha in range(3):
        v_diag = np.real(np.einsum("im,ij,jm->m", e_on.conj(), dD_c[alpha], e_on)) / (
            8.0 * np.pi**2 * freq_on
        )
        np.testing.assert_allclose(v_diag[[2, 3]], vel_on[0, [2, 3], alpha], rtol=1e-9, atol=1e-9)

    for group, v_block in deg_blocks:
        sub = e_on[:, group]
        scale_g = 1.0 / (8.0 * np.pi**2 * float(np.mean(freq_on[group])))
        v_from_dD = [scale_g * (sub.conj().T @ dD_c[a] @ sub) for a in range(3)]
        for a in range(3):
            for b in range(3):
                tr_ref = float(np.trace(v_block[a] @ v_block[b]).real)
                tr_dD = float(np.trace(v_from_dD[a] @ v_from_dD[b]).real)
                np.testing.assert_allclose(tr_dD, tr_ref, rtol=1e-9, atol=1e-9)

    # Full 3-phonon linewidths and BTE conductivity agree to O(Z*^2) instead of 92x error.
    p_off = Phonons(
        forceconstants=fc, kpts=[3, 3, 3], temperature=300,
        is_nac=False, storage="memory", **phonons_extra,
    )
    p_on = Phonons(
        forceconstants=fc, kpts=[3, 3, 3], temperature=300,
        is_nac=True, storage="memory", **phonons_extra,
    )
    np.testing.assert_allclose(p_on.bandwidth, p_off.bandwidth, rtol=1e-5, atol=1e-6)
    for method in ("rta", "inverse"):
        k_off = Conductivity(phonons=p_off, method=method, storage="memory").conductivity.sum(axis=0)
        k_on = Conductivity(phonons=p_on, method=method, storage="memory").conductivity.sum(axis=0)
        np.testing.assert_allclose(k_on, k_off, rtol=1e-5, atol=1e-4)

    # Rigidly translating primitive + replicated atoms so only atom 1 crosses the cell
    # boundary (0.25 + 0.87 = 1.12) genuinely exercises unwrapped (wrap=False) coordinates.
    if phonons_extra == {"third_bandwidth": 0.5}:
        shift_cart = np.array([0.87, -0.51, 0.29]) @ fc.atoms.cell.array
        fc_shift = ForceConstants.from_folder(
            "kaldo/tests/si-crystal", supercell=[3, 3, 3], format="eskm"
        )
        fc_shift.second.storage = "memory"
        fc_shift.atoms.positions += shift_cart
        fc_shift.second.replicated_atoms.positions += shift_cart
        fc_shift.atoms.arrays["charges"] = np.array(
            [eps_z * np.eye(3), -eps_z * np.eye(3)], dtype=float
        )
        fc_shift.atoms.info["dielectric"] = np.eye(3, dtype=float)
        p_shift = Phonons(
            forceconstants=fc_shift, kpts=[3, 3, 3], temperature=300,
            is_nac=True, storage="memory", third_bandwidth=0.5,
        )
        np.testing.assert_allclose(p_shift.bandwidth, p_on.bandwidth, rtol=1e-10, atol=1e-10)
        k_shift = Conductivity(phonons=p_shift, method="rta", storage="memory").conductivity.sum(axis=0)
        k_on_rta = Conductivity(phonons=p_on, method="rta", storage="memory").conductivity.sum(axis=0)
        np.testing.assert_allclose(k_shift, k_on_rta, rtol=1e-10, atol=1e-8)


def test_nac_qe_q2r_c_type_gauge_matches_non_nac_anharmonic_and_transport():
    """QE q2r NAC returns C-type eigenvectors/derivatives matching non-NAC as Z* -> 0 (#363)."""
    from dataclasses import replace

    from kaldo.conductivity import Conductivity
    from kaldo.observables.thirdorder import ThirdOrder
    from kaldo.phonons import Phonons

    fc_mgo = ForceConstants.from_folder(
        "kaldo/tests/mgo", supercell=[5, 5, 5], format="qe-d3q", only_second=True
    )
    fc_mgo.second.storage = "memory"
    hdr = fc_mgo.second._qe_q2r_header
    fc_mgo.second._qe_q2r_header = replace(hdr, born=hdr.born * 1e-5)
    fc_mgo.second._nac_precomputed_cache.clear()
    fc_mgo.second._nac_short_range_force_constants_cache.clear()

    q_red = np.array([0.2, 0.4, 0.1])
    h_off = HarmonicWithQ(q_point=q_red, second=fc_mgo.second, is_nac=False, storage="memory")
    h_on = HarmonicWithQ(q_point=q_red, second=fc_mgo.second, is_nac=True, storage="memory")
    assert h_on._build_nac_static_data_runtime()["convention"] == "qe_q2r"

    D_off = np.asarray(h_off._dynmat_fourier)
    D_on = h_on._calculate_nac_dynamical_matrix()
    np.testing.assert_allclose(D_on, D_off, rtol=1e-6, atol=1e-5)

    w2_on = h_on._eigensystem[0, :]
    e_on = h_on._eigensystem[1:, :]
    np.testing.assert_allclose(D_on @ e_on, e_on * w2_on[np.newaxis, :], rtol=1e-12, atol=1e-10)

    freq_on = h_on.frequency[0]
    vel_on = h_on.velocity[0]
    for alpha in range(3):
        dD = h_on.calculate_dynmat_derivatives(alpha)
        v_from_dD = np.real(np.einsum("im,ij,jm->m", e_on.conj(), dD, e_on)) / (
            8.0 * np.pi**2 * freq_on
        )
        np.testing.assert_allclose(v_from_dD, vel_on[:, alpha], rtol=1e-8, atol=1e-8)

    # Boundary-crossing unwrapped shift (Mg at 0.63, O at 1.13) keeps qe_q2r C-type gauge exact.
    shift_mgo = np.array([0.63, 0.0, 0.0]) @ fc_mgo.atoms.cell.array
    fc_mgo_shift = ForceConstants.from_folder(
        "kaldo/tests/mgo", supercell=[5, 5, 5], format="qe-d3q", only_second=True
    )
    fc_mgo_shift.second.storage = "memory"
    fc_mgo_shift.atoms.positions += shift_mgo
    fc_mgo_shift.second.replicated_atoms.positions += shift_mgo
    hdr_s = fc_mgo_shift.second._qe_q2r_header
    fc_mgo_shift.second._qe_q2r_header = replace(hdr_s, born=hdr_s.born * 1e-5)
    fc_mgo_shift.second._nac_precomputed_cache.clear()
    fc_mgo_shift.second._nac_short_range_force_constants_cache.clear()
    h_shift_off = HarmonicWithQ(q_point=q_red, second=fc_mgo_shift.second, is_nac=False, storage="memory")
    h_shift_on = HarmonicWithQ(q_point=q_red, second=fc_mgo_shift.second, is_nac=True, storage="memory")
    np.testing.assert_allclose(
        h_shift_on._calculate_nac_dynamical_matrix(),
        np.asarray(h_shift_off._dynmat_fourier),
        rtol=1e-6,
        atol=1e-5,
    )

    # Attach a symmetric IFC3 with both same-sublattice and cross-sublattice terms
    # so any L-type vs C-type phase mismatch strongly alters 3-phonon interference.
    third_sc = np.array([2, 2, 2])
    n_rep = int(np.prod(third_sc))
    val3 = np.zeros((2, 3, n_rep, 2, 3, n_rep, 2, 3), dtype=np.float64)
    for a in range(3):
        val3[0, a, 0, 0, a, 0, 0, a] = 4.0
        val3[0, a, 0, 1, a, 0, 0, a] = 5.0
        val3[0, a, 0, 0, a, 0, 1, a] = 5.0
        val3[1, a, 0, 0, a, 0, 0, a] = 5.0
    third = ThirdOrder.from_supercell(
        atoms=fc_mgo.atoms, grid_type="C", supercell=third_sc, value=val3, folder="memory"
    )
    third.storage = "memory"
    fc = ForceConstants(
        atoms=fc_mgo.atoms,
        supercell=[5, 5, 5],
        third_supercell=third_sc,
        second_order=fc_mgo.second,
        third_order=third,
    )

    p_off = Phonons(
        forceconstants=fc, kpts=[3, 3, 3], temperature=300,
        third_bandwidth=0.5, is_nac=False, storage="memory",
    )
    p_on = Phonons(
        forceconstants=fc, kpts=[3, 3, 3], temperature=300,
        third_bandwidth=0.5, is_nac=True, storage="memory",
    )
    from kaldo.observables.harmonic_with_q import degenerate_groups

    # Compare U(d)-invariant degenerate-group mean linewidths (exact on non-degenerate
    # modes and independent of the arbitrary eigensolver basis inside degenerate sets).
    bw_on_g = p_on.bandwidth.copy()
    bw_off_g = p_off.bandwidth.copy()
    for ik in range(p_off.n_k_points):
        for grp in degenerate_groups(p_off.frequency[ik]):
            bw_on_g[ik, grp] = np.mean(bw_on_g[ik, grp])
            bw_off_g[ik, grp] = np.mean(bw_off_g[ik, grp])
    np.testing.assert_allclose(bw_on_g, bw_off_g, rtol=1e-6, atol=1e-8)
    k_off = Conductivity(phonons=p_off, method="rta", storage="memory").conductivity.sum(axis=0)
    k_on = Conductivity(phonons=p_on, method="rta", storage="memory").conductivity.sum(axis=0)
    np.testing.assert_allclose(k_on, k_off, rtol=1e-6, atol=1e-4)


def _build_pair_potential_ifc3(atoms, sc, *, r_cut=2.5, alpha=2.5, amp=50.0):
    """Build symmetry-exact, ASR-satisfying nearest-neighbor pair-potential IFC3."""
    n_atoms = len(atoms)
    cell = np.asarray(atoms.cell.array, dtype=float)
    pos = np.asarray(atoms.positions, dtype=float)
    nx, ny, nz = (int(x) for x in sc)
    n_rep = nx * ny * nz

    def rep_idx(lvec):
        lmod = np.mod(lvec, sc)
        return int((lmod[0] * ny + lmod[1]) * nz + lmod[2])

    val3 = np.zeros(
        (n_atoms, 3, n_rep, n_atoms, 3, n_rep, n_atoms, 3), dtype=np.float64
    )
    eye = np.eye(3)
    for i in range(n_atoms):
        for lx in (-1, 0, 1):
            for ly in (-1, 0, 1):
                for lz in (-1, 0, 1):
                    L = np.array([lx, ly, lz], dtype=int)
                    for j in range(n_atoms):
                        if i == j and lx == 0 and ly == 0 and lz == 0:
                            continue
                        d = (pos[j] + L @ cell) - pos[i]
                        r = float(np.linalg.norm(d))
                        if r > r_cut:
                            continue
                        r0, rL = rep_idx((0, 0, 0)), rep_idx(L)
                        V = amp * np.exp(-alpha * r)
                        d1, d2, d3 = -alpha * V, alpha**2 * V, -alpha**3 * V
                        c1 = d3 / r**3 - 3.0 * d2 / r**4 + 3.0 * d1 / r**5
                        c2 = d2 / r**2 - d1 / r**3
                        T = c1 * np.einsum("a,b,c->abc", d, d, d) + c2 * (
                            np.einsum("ab,c->abc", eye, d)
                            + np.einsum("ac,b->abc", eye, d)
                            + np.einsum("bc,a->abc", eye, d)
                        )
                        val3[i, :, r0, i, :, r0, i, :] += -T
                        val3[i, :, r0, i, :, rL, j, :] += +T
                        val3[i, :, rL, j, :, r0, i, :] += +T
                        val3[i, :, rL, j, :, rL, j, :] += -T
    return val3


@pytest.mark.parametrize("convention", ["qe_q2r", "gonze_total"])
def test_nac_full_polar_c_type_gauge_matrix_elements_and_transport(convention):
    """Full-strength polar MgO (Z* = +-2 e, 9.17 THz LO-TO splitting) matches L-type+atom-phase 3-phonon oracle (#363)."""
    import ase.units as units
    from kaldo.conductivity import Conductivity
    from kaldo.controllers.anharmonic import (
        GAMMA_TO_THZ,
        HBAR,
        calculate_broadening_tdep,
    )
    from kaldo.grid import QGrid
    from kaldo.observables.harmonic_with_q import degenerate_groups
    from kaldo.observables.secondorder import SecondOrder
    from kaldo.observables.thirdorder import ThirdOrder
    from kaldo.phonons import Phonons

    sc3 = np.array([3, 3, 3])
    fc_mgo = ForceConstants.from_folder(
        "kaldo/tests/mgo", supercell=[5, 5, 5], format="qe-d3q", only_second=True
    )
    fc_mgo.second.storage = "memory"
    if convention == "qe_q2r":
        sec = fc_mgo.second
        atoms = fc_mgo.atoms
        bz_rtol = 1e-10
    else:
        # Reconstruct 3x3x3 total MgO IFC2 from the commensurate polar dynamical matrices
        # so gonze_total exercises the exact real MgO dispersion and 9.17 THz LO-TO splitting.
        atoms = fc_mgo.atoms.copy()
        atoms.info.pop("dipole_subtracted_fc", None)
        q_grid = QGrid(tuple(sc3), order="C").fractional_points
        sqrt_m = np.repeat(np.sqrt(atoms.get_masses()), 3)
        conv_unit = units.mol / (10.0 * units.J)
        sd = fc_mgo.second.get_nac_precomputed()["static_data"]
        D_comm = np.empty((27, 6, 6), dtype=np.complex128)
        for iq, q in enumerate(q_grid):
            if np.allclose(q, 0.0):
                hq0 = HarmonicWithQ(q_point=q, second=fc_mgo.second, is_nac=False, storage="memory")
                D_comm[iq] = np.asarray(hq0._dynmat_fourier) + sd["qe_kernel"].correction(
                    np.zeros(3), np.zeros(3)
                )
            else:
                D_comm[iq] = HarmonicWithQ(
                    q_point=q, second=fc_mgo.second, is_nac=True, storage="memory"
                )._calculate_nac_dynamical_matrix()
        R_grid = np.array(
            [(lx, ly, lz) for lx in range(3) for ly in range(3) for lz in range(3)],
            dtype=float,
        )
        phi_r = (
            np.einsum("rq,qij->rij", np.exp(-2j * np.pi * (R_grid @ q_grid.T)) / 27.0, D_comm).real
            * sqrt_m[np.newaxis, :, np.newaxis]
            * sqrt_m[np.newaxis, np.newaxis, :]
        ) / conv_unit
        val2 = phi_r.reshape(27, 2, 3, 2, 3).transpose(1, 2, 0, 3, 4)[np.newaxis, ...]
        sec = SecondOrder.from_supercell(
            atoms=atoms,
            grid_type="C",
            supercell=sc3,
            value=val2,
            is_acoustic_sum=False,
            folder="memory",
        )
        sec.storage = "memory"
        bz_rtol = 1e-4

    val3 = _build_pair_potential_ifc3(atoms, sc3)

    # 1. Confirm full-strength polar NAC is active (9.17 THz Gamma LO-TO splitting).
    h_gam = HarmonicWithQ(q_point=np.zeros(3), second=sec, is_nac=True, storage="memory")
    assert h_gam._build_nac_static_data_runtime()["convention"] == convention
    f_gam = h_gam.frequency[0]
    assert float(f_gam[-1] - f_gam[3]) > 8.0

    # 2. C-type polar dynamical matrix is Brillouin-zone periodic (L-type flips Mg-O sign by 200%).
    q_test = np.array([0.2, 0.3, 0.1])
    h_q = HarmonicWithQ(q_point=q_test, second=sec, is_nac=True, storage="memory")
    h_qG = HarmonicWithQ(
        q_point=q_test + np.array([1.0, 0.0, 0.0]), second=sec, is_nac=True, storage="memory"
    )
    D_q = h_q._calculate_nac_dynamical_matrix()
    D_qG = h_qG._calculate_nac_dynamical_matrix()
    d_scale = float(np.max(np.abs(D_q)))
    np.testing.assert_allclose(D_qG, D_q, rtol=bz_rtol, atol=bz_rtol * d_scale)

    # 3. C-type derivatives match NAC group velocities at full physical Z*.
    e_q = h_q._eigensystem[1:, :]
    f_q = h_q.frequency[0]
    v_q = h_q.velocity[0]
    for alpha in range(3):
        dD = h_q.calculate_dynmat_derivatives(alpha)
        v_from_dD = np.real(np.einsum("im,ij,jm->m", e_q.conj(), dD, e_q)) / (
            8.0 * np.pi**2 * f_q
        )
        np.testing.assert_allclose(v_from_dD, v_q[:, alpha], rtol=1e-8, atol=1e-8)

    # 4. Production Phonons.sparse_potential matches independent L-type + atom-position-phase oracle
    #    on both absorption and decay channels at full physical Born charges.
    third = ThirdOrder.from_supercell(
        atoms=atoms, grid_type="C", supercell=sc3, value=val3, folder="memory"
    )
    third.storage = "memory"
    fc = ForceConstants(
        atoms=atoms,
        supercell=sec.supercell,
        third_supercell=sc3,
        second_order=sec,
        third_order=third,
    )
    ph = Phonons(
        forceconstants=fc,
        kpts=[3, 3, 3],
        temperature=300,
        broadening_kernel="tdep",
        is_nac=True,
        storage="memory",
    )
    q_pts = ph._reciprocal_grid.fractional_points
    n_k, n_m = ph.n_k_points, ph.n_modes
    sp_pot = ph.sparse_potential
    omega = ph.omega.reshape(n_k, n_m)
    inv_sqrt_m = np.repeat(1.0 / np.sqrt(atoms.get_masses()), 3)
    r_frac = atoms.get_scaled_positions(wrap=False)
    R_list = np.array(
        [(lx, ly, lz) for lx in range(3) for ly in range(3) for lz in range(3)],
        dtype=float,
    )
    v3_raw = val3.reshape(n_m, 27, n_m, 27, n_m)

    # Independent L-type eigenvectors directly from _calculate_nac_dynamical_matrices_for_qs.
    e_l_all = np.empty((n_k, n_m, n_m), dtype=np.complex128)
    for ik, q in enumerate(q_pts):
        hq = HarmonicWithQ(q_point=q, second=sec, is_nac=True, storage="memory")
        _, e_l_all[ik] = np.linalg.eigh(
            hq._calculate_nac_dynamical_matrices_for_qs(np.array([q]))[0]
        )

    prefactor = np.pi * HBAR / 4.0 * GAMMA_TO_THZ / n_k
    q_to_ik = {tuple(np.round(q % 1.0, 8)): ik for ik, q in enumerate(q_pts)}
    nondeg = [
        {g.start for g in degenerate_groups(ph.frequency[ik]) if g.stop - g.start == 1}
        for ik in range(n_k)
    ]
    # Compute production per-mode TDEP widths so candidate triples are selected inside
    # the 2 * 2pi * sigma_triplet energy window independently of sparse_potential output.
    sigma_mode = calculate_broadening_tdep(
        ph.velocity,
        ph.frequency,
        ph.forceconstants.cell_inv,
        n_k,
        smearing_prefactor=ph.smearing_prefactor,
        velocity_norm=ph._velocity_rms(),
    )

    checked = {0: 0, 1: 0}
    max_bug_rel = 0.0
    for is_plus in (0, 1):
        sign = 1 if is_plus else -1
        for ik in range(1, n_k):
            if checked[is_plus] >= 15:
                break
            for mu in nondeg[ik]:
                if checked[is_plus] >= 15:
                    break
                nu = ik * n_m + mu
                st = sp_pot[nu][is_plus]
                prod_map = (
                    {}
                    if st is None
                    else {
                        (int(a), int(b)): float(v)
                        for (a, b), v in zip(st.indices.numpy(), st.values.numpy())
                    }
                )
                for ikp in range(1, n_k):
                    if checked[is_plus] >= 15:
                        break
                    ikpp = q_to_ik[tuple(np.round((q_pts[ik] + sign * q_pts[ikp]) % 1.0, 8))]
                    if ikpp == 0:
                        continue
                    for mup in nondeg[ikp]:
                        for mupp in nondeg[ikpp]:
                            sigma_triplet = float(
                                np.sqrt(
                                    sigma_mode[ik, mu] ** 2
                                    + sigma_mode[ikp, mup] ** 2
                                    + sigma_mode[ikpp, mupp] ** 2
                                )
                            )
                            if (
                                abs(omega[ik, mu] + sign * omega[ikp, mup] - omega[ikpp, mupp])
                                >= 1.99 * 2.0 * np.pi * sigma_triplet
                            ):
                                continue
                            q1 = q_pts[ik]
                            q2 = q_pts[ikp] if is_plus else -q_pts[ikp]
                            q3 = -q_pts[ikpp]
                            e1 = e_l_all[ik, :, mu]
                            e2 = e_l_all[ikp, :, mup] if is_plus else e_l_all[ikp, :, mup].conj()
                            e3 = e_l_all[ikpp, :, mupp].conj()
                            u1 = np.repeat(np.exp(2j * np.pi * (r_frac @ q1)), 3)
                            u2 = np.repeat(np.exp(2j * np.pi * (r_frac @ q2)), 3)
                            u3 = np.repeat(np.exp(2j * np.pi * (r_frac @ q3)), 3)
                            ph2 = np.exp(2j * np.pi * (R_list @ q2))
                            ph3 = np.exp(2j * np.pi * (R_list @ q3))
                            amp_exact = np.einsum(
                                "irjsk,r,s,i,j,k->",
                                v3_raw,
                                ph2,
                                ph3,
                                u1 * e1 * inv_sqrt_m,
                                u2 * e2 * inv_sqrt_m,
                                u3 * e3 * inv_sqrt_m,
                            )
                            denom = omega[ik, mu] * omega[ikp, mup] * omega[ikpp, mupp]
                            expected = prefactor * (abs(amp_exact) ** 2) / denom
                            if expected <= 1e-12:
                                continue
                            amp_l_bug = np.einsum(
                                "irjsk,r,s,i,j,k->",
                                v3_raw,
                                ph2,
                                ph3,
                                e1 * inv_sqrt_m,
                                e2 * inv_sqrt_m,
                                e3 * inv_sqrt_m,
                            )
                            wrong_l = prefactor * (abs(amp_l_bug) ** 2) / denom
                            val_kaldo = prod_map.get((ikp * n_m + mup, ikpp * n_m + mupp), 0.0)
                            np.testing.assert_allclose(val_kaldo, expected, rtol=1e-11, atol=1e-14)
                            max_bug_rel = max(max_bug_rel, abs(wrong_l - expected) / expected)
                            checked[is_plus] += 1
                            if checked[is_plus] >= 15:
                                break
                        if checked[is_plus] >= 15:
                            break
    assert checked[0] >= 15 and checked[1] >= 15
    # Confirm the test discriminates strongly against the L-type gauge mismatch.
    assert max_bug_rel > 0.5

    # 5. End-to-end BTE conductivity (bulk RTA/inverse and finite-length MS SC == inverse) at full Z*.
    k_rta = Conductivity(phonons=ph, method="rta", storage="memory").conductivity.sum(axis=0)
    k_inv = Conductivity(phonons=ph, method="inverse", storage="memory").conductivity.sum(axis=0)
    ms_kw = dict(phonons=ph, length=(1e3, 1e3, 1e3), finite_length_method="ms", storage="memory")
    k_inv_ms = Conductivity(method="inverse", **ms_kw).conductivity.sum(axis=0)
    k_sc_ms = Conductivity(method="sc", n_iterations=100, tolerance=1e-10, **ms_kw).conductivity.sum(
        axis=0
    )
    for k in (k_rta, k_inv, k_inv_ms, k_sc_ms):
        diag = np.diag(k)
        assert np.all(diag > 0.0)
        assert np.ptp(diag) / np.mean(diag) < 1e-6
        np.testing.assert_allclose(k, k.T, rtol=1e-7, atol=1e-7 * np.mean(diag))
        # Default nac_q_direction=(1, 0, 0) along b1=[-1, -1, 1] lowers O_h -> D_3d at the
        # single Gamma grid point (weight 1/27), leaving small O(1/N_k) ~ 1e-3 off-diagonals.
        off_diag = k - np.diag(diag)
        np.testing.assert_allclose(off_diag, 0.0, rtol=0.0, atol=5e-3 * np.mean(diag))
    np.testing.assert_allclose(k_sc_ms, k_inv_ms, rtol=1e-8, atol=1e-6)
