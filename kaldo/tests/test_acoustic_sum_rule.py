"""Tests for SecondOrder.load and ForceConstants.from_folder is_acoustic_sum handling (#354)."""

import numpy as np

from kaldo.forceconstants import ForceConstants
from kaldo.interfaces import qe_io
from kaldo.observables.secondorder import SecondOrder


def test_qe_load_respects_is_acoustic_sum_false_and_preserves_default():
    folder = "kaldo/tests/mgo"
    qe_header = qe_io.read_q2r_header(f"{folder}/espresso.ifc2")
    raw_fc, supercell, _ = qe_io.read_second_order_qe_matrix(
        f"{folder}/espresso.ifc2", header=qe_header
    )
    n_atoms = len(qe_header.to_ase_atoms())
    n_rep = int(np.prod(supercell))
    raw_expected = raw_fc.reshape((n_atoms, 3, n_rep, n_atoms, 3)).transpose(3, 4, 2, 0, 1)[
        np.newaxis, ...
    ]

    so_off = SecondOrder.load(folder=folder, supercell=(5, 5, 5), format="qe-d3q", is_acoustic_sum=False)
    assert so_off.is_acoustic_sum is False
    np.testing.assert_allclose(so_off.value, raw_expected, rtol=0.0, atol=1e-14)

    so_default = SecondOrder.load(folder=folder, supercell=(5, 5, 5), format="qe-d3q")
    assert so_default.is_acoustic_sum is True
    assert np.max(np.abs(so_default.value[0].sum(axis=(2, 3)))) < 1e-12


def test_from_folder_propagates_resolved_is_acoustic_sum():
    fc_qe_off = ForceConstants.from_folder(
        folder="kaldo/tests/mgo",
        supercell=(5, 5, 5),
        format="qe-d3q",
        only_second=True,
        is_acoustic_sum=False,
    )
    assert fc_qe_off.is_acoustic_sum is False
    assert fc_qe_off.second.is_acoustic_sum is False

    fc_qe_default = ForceConstants.from_folder(
        folder="kaldo/tests/mgo",
        supercell=(5, 5, 5),
        format="qe-d3q",
        only_second=True,
    )
    assert fc_qe_default.is_acoustic_sum is True
    assert fc_qe_default.second.is_acoustic_sum is True

    fc_eskm_default = ForceConstants.from_folder(
        folder="kaldo/tests/si-crystal",
        supercell=(3, 3, 3),
        format="eskm",
        only_second=True,
    )
    assert fc_eskm_default.is_acoustic_sum is False
    assert fc_eskm_default.second.is_acoustic_sum is False
