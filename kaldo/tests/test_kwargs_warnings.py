"""Tests for unknown-argument warnings in Conductivity and Observable (#337)."""

import warnings
import numpy as np
import pytest

from kaldo.conductivity import Conductivity
from kaldo.forceconstants import ForceConstants
from kaldo.observables.harmonic_with_q import HarmonicWithQ
from kaldo.observables.observable import Observable
from kaldo.phonons import Phonons


@pytest.fixture(scope="module")
def si_phonons():
    fc = ForceConstants.from_folder(
        folder="kaldo/tests/si-crystal",
        supercell=[3, 3, 3],
        format="eskm",
        only_second=True,
    )
    return Phonons(
        forceconstants=fc,
        kpts=[2, 2, 2],
        is_classic=False,
        temperature=300,
        storage="memory",
    )


def test_conductivity_warns_on_unknown_kwargs(si_phonons):
    with pytest.warns(FutureWarning, match="max_n_iterations"):
        cond = Conductivity(
            phonons=si_phonons,
            method="sc",
            max_n_iterations=71,
            storage="memory",
        )
    assert cond.n_iterations is None


def test_conductivity_n_iterations_sets_cap_without_warning(si_phonons):
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        cond = Conductivity(
            phonons=si_phonons,
            method="sc",
            n_iterations=71,
            storage="memory",
        )
    assert cond.n_iterations == 71


def test_observable_and_subclasses_warn_on_unknown_arguments(si_phonons):
    import os
    from kaldo.observables.harmonic_with_q_temp import HarmonicWithQTemp

    this_file = os.path.abspath(__file__)

    with pytest.warns(FutureWarning, match="bogus_kwarg") as direct_kw:
        Observable(folder="data", bogus_kwarg=123)
    assert os.path.abspath(direct_kw[0].filename) == this_file

    with pytest.warns(FutureWarning, match="1 positional argument") as direct_pos:
        Observable("data", "secret_positional_value")
    assert "secret_positional_value" not in str(direct_pos[0].message)
    assert os.path.abspath(direct_pos[0].filename) == this_file

    with pytest.warns(FutureWarning, match="typo_opt") as sub_rec:
        HarmonicWithQ(
            np.array([0.0, 0.0, 0.0]),
            si_phonons.forceconstants.second,
            storage="memory",
            typo_opt=True,
        )
    assert os.path.abspath(sub_rec[0].filename) == this_file

    with pytest.warns(FutureWarning, match="deep_typo") as deep_rec:
        HarmonicWithQTemp(
            300.0,
            False,
            np.array([0.0, 0.0, 0.0]),
            si_phonons.forceconstants.second,
            storage="memory",
            deep_typo=True,
        )
    assert os.path.abspath(deep_rec[0].filename) == this_file

    from kaldo.observables.forceconstant import ForceConstant
    from kaldo.observables.thirdorder import ThirdOrder

    with pytest.warns(FutureWarning, match="factory_typo") as fc_factory_rec:
        ForceConstant.from_supercell(
            atoms=si_phonons.atoms,
            supercell=(1, 1, 1),
            grid_type="C",
            factory_typo=True,
        )
    assert os.path.abspath(fc_factory_rec[0].filename) == this_file

    with pytest.warns(FutureWarning, match="third_factory_typo") as third_factory_rec:
        ThirdOrder.from_supercell(
            atoms=si_phonons.atoms,
            supercell=(1, 1, 1),
            grid_type="C",
            third_factory_typo=True,
        )
    assert os.path.abspath(third_factory_rec[0].filename) == this_file

    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        HarmonicWithQ(
            np.array([0.0, 0.0, 0.0]),
            si_phonons.forceconstants.second,
            storage="memory",
        )
