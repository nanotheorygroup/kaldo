"""Bundled isotope variances remain available when the remote database cannot be reached."""

import urllib.error

import numpy as np
import pytest

from kaldo.controllers import isotopic


@pytest.mark.parametrize("error", [
    urllib.error.HTTPError("http://invalid", 503, "unavailable", None, None),
    urllib.error.URLError("DNS unavailable"),
    TimeoutError("connection timed out"),
    ConnectionError("connection reset"),
])
def test_network_failure_uses_bundled_isotope_variances(monkeypatch, error):
    def unavailable():
        raise error

    monkeypatch.setattr(isotopic, "download_isotope_data", unavailable)
    actual = isotopic.compute_gfactor(np.array([14, 6, 14]))
    np.testing.assert_array_equal(actual, [0.00020070043953754622, 7.387230454537788e-05, 0.00020070043953754622])
