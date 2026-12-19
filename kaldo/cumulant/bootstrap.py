"""
Bootstrap standard errors for the F_offset / S_offset / U_offset / Cv_offset
Monte-Carlo estimates.

Mirrors Julia ``CumulantAnalysis.jl/src/bootstrap.jl::bootstrap_corrections``.
For n_boot iterations, resample sample indices with replacement, recompute
``calculate_cumulants`` on the resampled arrays, and take the std of each
quantity over the boot distribution.

The analytic corrections (F1, F2, S1, ..., Cv2) have no bootstrap SE -
they come from closed-form mode-basis sums with no sampling.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
import time

import numpy as np
from numba import njit

from kaldo.helpers.logger import get_logger
from .constants import KB_eV_per_K
from .estimator import calculate_cumulants

logging = get_logger()


@njit(cache=True, nogil=True)
def _resample(rows, idx, temperature):
    """Centered moments of a paired draw, without constructing six copies."""
    n = len(idx)
    sx = sy = sz = 0.0
    for i in idx:
        sx += rows[i, 0]
        sy += rows[i, 1]
        sz += rows[i, 2]
    mx, my, mz = sx / n, sy / n, sz / n
    xy = xyy = xz = 0.0
    for i in idx:
        dx = rows[i, 0] - mx
        dy = rows[i, 1] - my
        xy += dx * dy
        xyy += dx * dy * dy
        xz += dx * (rows[i, 2] - mz)
    scale = 1.0 / (KB_eV_per_K * temperature ** 2)
    first = scale * (xy / n)
    second = -2 * first / temperature + scale ** 2 * (xyy / n) + scale * (xz / n)
    return mx, -first, mx - temperature * first, -temperature * second


def bootstrap_corrections(V, V2, V3, V4, V_ref, T_K, Nat, n_boot=5000, seed=None,
                           verbose=False, dV_ref_dT=None, n_workers=1):
    """
    Parameters
    ----------
    V, V2, V3, V4, V_ref : (N_conf,) arrays in eV per supercell.
    T_K : temperature in K.
    Nat : number of atoms in the supercell (for per-atom normalization).
    n_boot : bootstrap resample count.
    seed : RNG seed. Each replicate gets a separate stream independent of
        worker scheduling. Draws differ from the original serial bootstrap.
    verbose : report elapsed time.
    n_workers : maximum number of bootstrap threads. None uses all CPUs.
    dV_ref_dT : optional (N_conf,) explicit ∂V_ref/∂T in eV/K (quantum
        Bose-weight term; omit or pass zeros for classical).

    Returns
    -------
    (point, se) : two dicts with keys F0, U0 (eV/atom) and
        S0, Cv0 (kB/atom).
    """
    rng = np.random.default_rng(seed)
    N = len(V)
    dV_ref_dT = None if dV_ref_dT is None else np.asarray(dV_ref_dT)

    F_c, S_c, U_c, Cv_c = calculate_cumulants(
        V, V2, V3, V4, V_ref, T_K, dV_ref_dT=dV_ref_dT,
    )
    point = dict(
        F0=F_c / Nat,
        U0=U_c / Nat,
        S0=S_c / (Nat * KB_eV_per_K),
        Cv0=Cv_c / (Nat * KB_eV_per_K),
    )

    if n_workers is not None and n_workers < 1:
        raise ValueError("n_workers must be >= 1 or None")
    rows = np.empty((N, 3))
    rows[:, 0] = V - V2 - V3 - V4
    rows[:, 1] = V_ref
    rows[:, 2] = 0.0 if dV_ref_dT is None else dV_ref_dT
    seeds = rng.integers(0, 2**63, size=n_boot, dtype=np.uint64)
    workers = max(1, min(n_workers or os.cpu_count() or 1, n_boot))
    samples = np.empty((n_boot, 4))

    def run(start):
        # Each task owns its index array and writes disjoint result rows.
        for i in range(start, n_boot, workers):
            idx = np.random.default_rng(seeds[i]).integers(0, N, size=N)
            samples[i] = _resample(rows, idx, T_K)

    t0 = time.time()
    if workers == 1:
        run(0)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(run, range(workers)))
    if verbose:
        logging.info(f"  boot {n_boot}/{n_boot}  ({time.time()-t0:.1f}s)")
    F_b, S_b, U_b, Cv_b = samples.T

    se = dict(
        F0=np.std(F_b, ddof=0) / Nat,
        U0=np.std(U_b, ddof=0) / Nat,
        S0=np.std(S_b, ddof=0) / (Nat * KB_eV_per_K),
        Cv0=np.std(Cv_b, ddof=0) / (Nat * KB_eV_per_K),
    )
    return point, se
