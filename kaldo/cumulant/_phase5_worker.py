"""Phase-5 config worker (one LAMMPS per process).

This module is imported by spawn workers. It must not import
``kaldo.cumulant.thermodynamics`` or ``kaldo.forceconstants`` itself; those
pull TensorFlow. Parent-package ``__init__`` may still run on spawn, which
is a separate issue. Keep *this* file's imports limited to sampler,
contractors, the energy evaluator, and ASE.

Each worker owns:
  * its own ``LAMMPSlib`` / ASE calculator + ``BatchEnergyEvaluator``
  * a jumped RNG stream on a pickled ``SCSampler``
  * in-process V2/V3/V4 (no inner thread pool)
"""
from __future__ import annotations

import os

import numpy as np

from kaldo.cumulant._energy_evaluator import BatchEnergyEvaluator


def _lammps_log_path():
    """Per-process LAMMPS log so n_workers>1 does not collide on one file.

    The caller removes the file after a clean run; it survives on failure
    as a debug aid. ``KALDO_CUMULANT_LAMMPS_LOG_DIR`` redirects it.
    """
    import tempfile
    log_dir = os.environ.get("KALDO_CUMULANT_LAMMPS_LOG_DIR", tempfile.gettempdir())
    os.makedirs(log_dir, exist_ok=True)
    return os.path.join(log_dir, f"cumulant_thermo_lammps_{os.getpid()}.log")


def close_calc_and_remove_log(calc, log_path):
    """Close a keep_alive LAMMPS handle, then remove its log.

    Called only after a clean run; on failure the log stays as a debug aid.
    The handle must close first so the file is not unlinked under an open
    writer.
    """
    if log_path is None:
        return
    lmp = getattr(calc, "lmp", None)
    if lmp is not None:
        try:
            lmp.close()
        except Exception as exc:
            import logging
            logging.getLogger(__name__).warning(
                "could not close the LAMMPS handle (%s); keeping %s", exc, log_path,
            )
            return
    try:
        os.unlink(log_path)
    except OSError:
        pass


def _load_contractors(spec):
    """Unpickle a tiny contractor table, or rebuild from ``tdep_folder``.

    Production Phase-5 shards must not pickle ``phi4`` into every worker
    (hundreds of MB per process). Pass ``tdep_folder`` and rebuild locally.
    Tests may still ship a small ``contractors`` object.
    """
    contractors = spec.get("contractors")
    if contractors is None:
        folder = spec.get("tdep_folder")
        if not folder:
            raise ValueError("Phase-5 worker needs contractors= or tdep_folder=")
        from .contractors import SCContractors
        contractors = SCContractors.from_tdep_folder(
            folder, include_fourth=spec.get("include_fourth", True),
        )
    return contractors


def build_energy_eval(spec):
    """Build a worker-local ``BatchEnergyEvaluator`` from picklable spec fields.

    The returned evaluator carries ``lammps_log_path`` (or None) so the
    caller can remove the log after a clean run.
    """
    from ase import Atoms

    atoms = Atoms(
        spec["species"],
        positions=spec["eq"],
        cell=spec["cell"],
        pbc=True,
    )
    log_path = None
    if spec.get("lammps_cmds") is not None:
        from ase.calculators.lammpslib import LAMMPSlib

        kwargs = dict(spec.get("lammps_kwargs") or {})
        log_path = _lammps_log_path()
        atoms.calc = LAMMPSlib(
            lmpcmds=list(spec["lammps_cmds"]),
            keep_alive=True,
            log_file=log_path,
            **kwargs,
        )
    else:
        calculator = spec["calculator"]
        if calculator is None:
            raise ValueError("Phase-5 worker needs lammps_cmds= or calculator=")
        # One rule repo-wide (finite difference and Phase 5 alike): a class
        # or factory is called once per worker, an instance is used as is.
        # validate_parallel_calculator vetted it in the parent.
        atoms.calc = calculator() if callable(calculator) else calculator
    evaluator = BatchEnergyEvaluator(atoms, spec["eq"])
    evaluator.lammps_log_path = log_path
    return evaluator


def run_phase5_loop(nconf, sampler, contractors, energy_eval, verbose=False, logger=None,
                    progress=None, progress_index=None, polynomials=None, batch_size=1):
    """Serial Phase-5 loop over ``nconf`` draws. Used by n_workers=1 and by each worker."""
    V = np.zeros(nconf)
    V2 = np.zeros(nconf)
    V3 = np.zeros(nconf)
    V4 = np.zeros(nconf)
    V2_tilde = np.zeros(nconf)
    dV2_tilde_dT = np.zeros(nconf)
    import time
    t0 = time.time()
    progress_every = max(1, min(10, nconf // 100))
    if polynomials is not None:
        from ._polynomial import evaluate_batch
        displacements = np.empty((3 * sampler.n_sc, batch_size))
    for n in range(nconf):
        u, z = sampler.draw_with_z()
        V[n] = energy_eval.energy(u)
        if polynomials is None:
            V2[n] = contractors.V2(u)
            V3[n] = contractors.V3(u)
            V4[n] = contractors.V4(u)
        else:
            r = n % batch_size
            displacements[:, r] = u.ravel()
            if r + 1 == batch_size or n + 1 == nconf:
                rows = slice(n - r, n + 1)
                evaluate_batch(polynomials, displacements, (V2[rows], V3[rows], V4[rows]))
        V2_tilde[n], dV2_tilde_dT[n] = sampler.V2_tilde_and_dT_from_z(z)
        if progress is not None and ((n + 1) % progress_every == 0 or n + 1 == nconf):
            progress[progress_index, 0] = n + 1
        if verbose and logger is not None and (n + 1) % max(1, nconf // 10) == 0:
            logger.info(f"  n={n+1}/{nconf}  ({time.time()-t0:.1f}s)")
    return V, V2, V3, V4, V2_tilde, dV2_tilde_dT


def eval_u_chunk(spec):
    """Evaluate V/V2/V3/V4 on a fixed list of displacements (no RNG).

    Used by tests so parallel vs serial can match bit-for-bit on contractors
    and energy, independent of jumped sample streams.
    """
    contractors = _load_contractors(spec)
    energy_eval = build_energy_eval(spec)
    us = spec["us"]
    n = len(us)
    V = np.empty(n)
    V2 = np.empty(n)
    V3 = np.empty(n)
    V4 = np.empty(n)
    for i, u in enumerate(us):
        V[i] = energy_eval.energy(u)
        V2[i] = contractors.V2(u)
        V3[i] = contractors.V3(u)
        V4[i] = contractors.V4(u)
    close_calc_and_remove_log(energy_eval.atoms.calc, energy_eval.lammps_log_path)
    return V, V2, V3, V4


def run_phase5_chunk(spec):
    """Process-pool entry: jumped RNG, own LAMMPS, serial contractors."""
    paths = spec.get("polynomial_paths")
    polynomials = {k: np.load(p, mmap_mode="r") for k, p in paths.items()} if paths else None
    contractors = None if paths else _load_contractors(spec)
    sampler = spec["sampler"]
    # worker_id + 1: jumped(0) is the identity, so worker 0 would otherwise
    # draw the exact serial stream and pooling a serial and a parallel run
    # at one seed would silently duplicate a whole worker's samples.
    sampler.rng = np.random.Generator(
        np.random.PCG64(spec["seed"]).jumped(int(spec["worker_id"]) + 1)
    )
    energy_eval = build_energy_eval(spec)
    progress_shm = None
    progress = None
    try:
        if spec.get("progress_shm_name") is not None:
            from multiprocessing import shared_memory
            progress_shm = shared_memory.SharedMemory(name=spec["progress_shm_name"])
            progress = np.ndarray(
                tuple(spec["progress_shape"]), dtype=np.int64, buffer=progress_shm.buf,
            )
        result = run_phase5_loop(
            int(spec["n_local"]), sampler, contractors, energy_eval,
            progress=progress, progress_index=int(spec["worker_id"]),
            polynomials=polynomials, batch_size=spec.get("batch_size", 1),
        )
        close_calc_and_remove_log(energy_eval.atoms.calc, energy_eval.lammps_log_path)
        return result
    finally:
        progress = None
        if progress_shm is not None:
            progress_shm.close()
