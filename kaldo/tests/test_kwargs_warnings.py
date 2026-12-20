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
    import inspect
    import os

    this_file = os.path.abspath(__file__)
    expected_line = inspect.currentframe().f_lineno + 2
    with pytest.warns(FutureWarning, match=r"\['alpha_bad', 'max_n_iterations'\]") as rec:
        cond = Conductivity(
            phonons=si_phonons,
            method="sc",
            max_n_iterations=71,
            alpha_bad="secret_kw_value",
            storage="memory",
        )
    assert cond.n_iterations is None
    assert "secret_kw_value" not in str(rec[0].message)
    assert os.path.abspath(rec[0].filename) == this_file
    assert rec[0].lineno == expected_line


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


def test_observable_and_subclasses_warn_on_unknown_arguments(si_phonons, monkeypatch):
    import inspect
    import os
    from kaldo.observables.harmonic_with_q_temp import HarmonicWithQTemp

    this_file = os.path.abspath(__file__)

    line_direct_kw = inspect.currentframe().f_lineno + 2
    with pytest.warns(FutureWarning, match=r"\['alpha_kw', 'bogus_kwarg'\]") as direct_kw:
        Observable(folder="data", bogus_kwarg="secret_kw", alpha_kw=1)
    assert "secret_kw" not in str(direct_kw[0].message)
    assert os.path.abspath(direct_kw[0].filename) == this_file
    assert direct_kw[0].lineno == line_direct_kw

    line_direct_pos = inspect.currentframe().f_lineno + 2
    with pytest.warns(FutureWarning, match="1 positional argument") as direct_pos:
        Observable("data", "secret_positional_value")
    assert "secret_positional_value" not in str(direct_pos[0].message)
    assert os.path.abspath(direct_pos[0].filename) == this_file
    assert direct_pos[0].lineno == line_direct_pos

    line_plural_combo = inspect.currentframe().f_lineno + 5
    with pytest.warns(
        FutureWarning,
        match=r"2 positional arguments and keyword arguments \['a_bad', 'z_bad'\]",
    ) as combo_rec:
        Observable("data", "secret1", "secret2", z_bad="secret_z", a_bad="secret_a")
    msg = str(combo_rec[0].message)
    assert "secret1" not in msg and "secret2" not in msg
    assert "secret_z" not in msg and "secret_a" not in msg
    assert os.path.abspath(combo_rec[0].filename) == this_file
    assert combo_rec[0].lineno == line_plural_combo

    line_sub = inspect.currentframe().f_lineno + 2
    with pytest.warns(FutureWarning, match="typo_opt") as sub_rec:
        HarmonicWithQ(
            np.array([0.0, 0.0, 0.0]),
            si_phonons.forceconstants.second,
            storage="memory",
            typo_opt=True,
        )
    assert os.path.abspath(sub_rec[0].filename) == this_file
    assert sub_rec[0].lineno == line_sub

    line_deep = inspect.currentframe().f_lineno + 2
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
    assert deep_rec[0].lineno == line_deep

    from kaldo.observables.forceconstant import ForceConstant
    from kaldo.observables.thirdorder import ThirdOrder

    line_fc_factory = inspect.currentframe().f_lineno + 2
    with pytest.warns(FutureWarning, match="factory_typo") as fc_factory_rec:
        ForceConstant.from_supercell(
            atoms=si_phonons.atoms,
            supercell=(1, 1, 1),
            grid_type="C",
            factory_typo=True,
        )
    assert os.path.abspath(fc_factory_rec[0].filename) == this_file
    assert fc_factory_rec[0].lineno == line_fc_factory

    line_third_factory = inspect.currentframe().f_lineno + 2
    with pytest.warns(FutureWarning, match="third_factory_typo") as third_factory_rec:
        ThirdOrder.from_supercell(
            atoms=si_phonons.atoms,
            supercell=(1, 1, 1),
            grid_type="C",
            third_factory_typo=True,
        )
    assert os.path.abspath(third_factory_rec[0].filename) == this_file
    assert third_factory_rec[0].lineno == line_third_factory

    # Stack-level resolution must not depend on os.getcwd().
    with monkeypatch.context() as mp:
        mp.setattr(os, "getcwd", lambda: (_ for _ in ()).throw(FileNotFoundError("deleted cwd")))
        line_no_cwd = inspect.currentframe().f_lineno + 2
        with pytest.warns(FutureWarning, match="no_cwd_typo") as no_cwd_rec:
            Observable(folder="/data", no_cwd_typo=True)
    assert os.path.abspath(no_cwd_rec[0].filename) == this_file
    assert no_cwd_rec[0].lineno == line_no_cwd

    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        HarmonicWithQ(
            np.array([0.0, 0.0, 0.0]),
            si_phonons.forceconstants.second,
            storage="memory",
        )
