import numbers

import scipy.special
import numpy as np
from kaldo.helpers.logger import get_logger
logging = get_logger()

IS_DEFAULT_RESCALING = False
# Default energy-conservation cutoff per broadening shape, in multiples of the
# angular width 2*pi*sigma. A Gaussian cut at 2 widths discards erfc(2) = 0.47%
# of its weight; the Lorentzian of ``lorentz_delta`` (half-width sigma/2) cut at
# 2 widths discards 1 - (2/pi) arctan(4) = 15.6%. The triangle has compact
# support at 1 width, so a larger cutoff adds only exact zeros.
_DEFAULT_BROADENING_CUTOFFS = {"gauss": 2.0, "lorentz": 2.0, "triangle": 1.0}


def _validate_broadening_cutoff(broadening_cutoff):
    """Return ``broadening_cutoff`` as a float, or None to request the per-shape default.

    Raises ``TypeError`` for a non-real value and ``ValueError`` unless the
    value is finite and positive.
    """
    if broadening_cutoff is None:
        return None
    if isinstance(broadening_cutoff, (bool, np.bool_)) or not isinstance(broadening_cutoff, numbers.Real):
        raise TypeError(f"broadening_cutoff must be a real number or None, got {broadening_cutoff!r}")
    cutoff = float(broadening_cutoff)
    if not np.isfinite(cutoff) or cutoff <= 0:
        raise ValueError(f"broadening_cutoff must be finite and positive, got {broadening_cutoff!r}")
    return cutoff


def _resolve_broadening_cutoff(broadening_shape, broadening_cutoff=None):
    """Return the energy-conservation cutoff in multiples of the angular width.

    Triplets with ``|delta omega| >= cutoff * 2*pi*sigma`` are excluded from
    the broadened delta. ``None`` selects ``_DEFAULT_BROADENING_CUTOFFS`` for
    ``broadening_shape``; an explicit value is validated by
    :func:`_validate_broadening_cutoff`.
    """
    if broadening_shape not in _DEFAULT_BROADENING_CUTOFFS:
        raise ValueError("Broadening function not implemented")
    cutoff = _validate_broadening_cutoff(broadening_cutoff)
    return _DEFAULT_BROADENING_CUTOFFS[broadening_shape] if cutoff is None else cutoff


def gaussian_delta(delta_omega, sigma):
    gaussian = 1 / np.sqrt(np.pi * sigma ** 2) * np.exp(-delta_omega ** 2 / (sigma ** 2))
    return gaussian



def triangular_delta(delta_omega, sigma):
    delta_omega = np.abs(delta_omega)
    deltaa = np.abs(sigma)
    out = np.zeros_like(delta_omega)
    if (delta_omega < deltaa).any():
        out[delta_omega < deltaa] = (1. / deltaa * (1 - delta_omega / deltaa))[delta_omega < deltaa]
    return out



def lorentz_delta(delta_omega, sigma):
    lorentzian = 1 / np.pi * 1 / 2 * sigma / (delta_omega ** 2 + (sigma / 2) ** 2)
    return lorentzian
