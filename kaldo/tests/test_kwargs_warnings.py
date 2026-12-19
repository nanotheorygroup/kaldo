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
    with pytest.warns(FutureWarning, match="bogus_kwarg"):
        Observable(folder="data", bogus_kwarg=123)

    with pytest.warns(FutureWarning, match="positional arguments"):
        Observable("data", "unexpected_extra")

    with pytest.warns(FutureWarning, match="typo_opt"):
        HarmonicWithQ(
            np.array([0.0, 0.0, 0.0]),
            si_phonons.forceconstants.second,
            storage="memory",
            typo_opt=True,
        )

    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        HarmonicWithQ(
            np.array([0.0, 0.0, 0.0]),
            si_phonons.forceconstants.second,
            storage="memory",
        )
