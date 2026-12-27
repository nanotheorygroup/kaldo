"""Batched supercell energies for V0 sampling."""
from math import factorial

import numpy as np
from numba import njit


def batch_width(requested, nconf, workers):
    if requested is None:
        # Amortize the one-time polynomial construction over enough draws.
        requested = 64 if nconf >= max(128, 32 * workers) else 1
    elif (isinstance(requested, (bool, np.bool_))
          or not isinstance(requested, (int, np.integer)) or requested < 1):
        raise ValueError("v0_batch_size must be a positive integer or None")
    return min(int(requested), (nconf + workers - 1) // workers)


def _terms(contractors, order):
    """Combine equal Cartesian displacement products, including periodic images.

    Group interactions by their smallest atom first. All permutations of a
    product occur in one group, so sorting needs only a small temporary array.
    """
    atoms = np.column_stack([getattr(contractors, f"a{i}_{order}")
                             for i in range(1, order + 1)])
    phi = getattr(contractors, f"phi{order}").reshape(len(atoms), 3 ** order)
    if np.any((atoms < 0) | (atoms >= contractors.n_atoms_sc)):
        raise ValueError("Invalid supercell atom in force constants")
    group = atoms.min(axis=1)
    perm = group.argsort(kind="stable")
    offsets = np.bincount(group).cumsum()
    axes = np.indices((3,) * order, dtype=np.int32).reshape(order, -1).T
    indices, weights = [], []
    for chunk in np.split(perm, offsets[:-1]):
        block = phi[chunk]
        row, component = np.nonzero(block)
        if not len(row):
            continue
        coords = 3 * atoms[chunk[row]].astype(np.int32) + axes[component]
        coords.sort(axis=1)
        sort = np.lexsort(coords.T[::-1])
        coords = coords[sort]
        starts = np.r_[0, 1 + np.flatnonzero(np.any(coords[1:] != coords[:-1], axis=1))]
        coeff = np.add.reduceat(block[row, component][sort], starts)
        keep = coeff != 0
        indices.append(coords[starts[keep]])
        weights.append(coeff[keep] / factorial(order))
    if not indices:
        return np.empty((0, order), dtype=np.int32), np.empty(0)
    return np.concatenate(indices), np.concatenate(weights)


def prepare_polynomials(contractors):
    arrays = {}
    for order in (2, 3, 4):
        arrays[f"idx{order}"], arrays[f"w{order}"] = _terms(contractors, order)
    return arrays


@njit(cache=True, nogil=True)
def _evaluate(u, indices, weights, out):
    # Consecutive samples are contiguous. Each term updates a whole batch.
    for t in range(len(weights)):
        i, j = indices[t, 0], indices[t, 1]
        w = weights[t]
        if indices.shape[1] == 2:
            for r in range(len(out)):
                out[r] += w * u[i, r] * u[j, r]
        elif indices.shape[1] == 3:
            k = indices[t, 2]
            for r in range(len(out)):
                out[r] += w * u[i, r] * u[j, r] * u[k, r]
        else:
            k, l = indices[t, 2], indices[t, 3]
            for r in range(len(out)):
                out[r] += w * u[i, r] * u[j, r] * u[k, r] * u[l, r]


def evaluate_batch(polynomials, u, outputs):
    for order, out in enumerate(outputs, 2):
        _evaluate(u, polynomials[f"idx{order}"], polynomials[f"w{order}"], out)
