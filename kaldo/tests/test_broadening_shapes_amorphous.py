"""
Unit and regression test for the kaldo package.
"""

# Imports
from kaldo.forceconstants import ForceConstants
from kaldo.phonons import Phonons
import numpy as np
import pytest


# NOTE: the scope of this fixture needs to be 'function' for these tests to work properly.
@pytest.fixture(scope="function")
def phonons():
    print("Preparing phonons object.")

    # Create a finite difference object
    forceconstants = ForceConstants.from_folder(folder="kaldo/tests/si-amorphous", format="eskm")

    # # Create a phonon object
    phonons = Phonons(
        forceconstants=forceconstants,
        is_classic=False,
        temperature=300,
        third_bandwidth=0.05 / 4.135,
        storage="memory",
    )
    return phonons


def test_gaussian_broadening(phonons):
    phonons.broadening_shape = "gauss"
    np.testing.assert_approx_equal(phonons.bandwidth[0][250], 2.637789, significant=4)


def test_lorentz_broadening(phonons):
    phonons.broadening_shape = "lorentz"
    np.testing.assert_approx_equal(phonons.bandwidth[0][250], 2.297890, significant=4)


def test_triangle_broadening(phonons):
    phonons.broadening_shape = "triangle"
    np.testing.assert_approx_equal(phonons.bandwidth[0][250], 2.741297, significant=4)


def test_dirac_kernel_mixed_tensor_scalar_inputs():
    import torch
    from kaldo.controllers.dirac_kernel import gaussian_delta, lorentz_delta, triangular_delta

    dw_np = np.array([0.0, 0.4, 1.5], dtype=np.float64)
    sig_f = 1.0
    dw_t = torch.tensor(dw_np, dtype=torch.float64)
    sig_t = torch.tensor(sig_f, dtype=torch.float64)
    for fn in (gaussian_delta, triangular_delta, lorentz_delta):
        expected = fn(dw_np, sig_f)
        out_ts = fn(dw_t, sig_f)
        out_st = fn(0.4, sig_t)
        assert isinstance(out_ts, torch.Tensor)
        assert isinstance(out_st, torch.Tensor)
        np.testing.assert_allclose(out_ts.numpy(), expected, rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(out_st.item(), expected[1], rtol=1e-12, atol=1e-13)
