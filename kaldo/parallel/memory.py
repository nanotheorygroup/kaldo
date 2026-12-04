"""Memory estimation for parallel second- and third-order calculations.

Estimates per-worker memory cost before parallelizing and crashes if n_workers
would otherwise exhaust memory through swap thrashing (Linux fork+overcommit
hides the true cost from the OOM killer).

Known limitation: the probe measures host RSS only; GPU memory used by
TensorFlow/torch calculators is not captured by the estimate. An instance that
holds torch weights on a GPU is copied there by the probe, which the estimate
does not see either; pass a factory for GPU calculators.
"""

import gc
import math
import os
import pickle
import psutil
from kaldo.helpers.logger import get_logger
from kaldo.parallel.executor import worker_count

logging = get_logger()

# Memory estimation constants
#
# FORK_BASE_OVERHEAD_MB: With Linux fork+CoW, a child inherits parent memory
#   by sharing pages; only dirtied pages count against the child. For a Python
#   worker that mostly runs numpy on pre-existing arrays, dirty pages are
#   typically 5-20 MB of process-private state.
# PARENT_RESERVE_MB: Headroom for parent process growth (mostly general
#   allocation noise; in-memory result lists are already covered by the
#   per-worker accumulation_buffer on the worker side).
# DEFAULT_HEADROOM_FRACTION: The amount of memory that should be reserved
#   for other processes. We leave a buffer of 5% of the available
#   (not total) RAM. Example: if there's 30 Gb available it leaves 1.5 Gb unused
FORK_BASE_OVERHEAD_MB = 15
PARENT_RESERVE_MB = 50
DEFAULT_HEADROOM_FRACTION = 0.05
ACCUMULATION_SAFETY_FACTOR = 1.15
ASE_ATOMS_METADATA_BYTES = 4096


def probe_calculator_memory_mb(calculator, replicated_atoms):
    """Instantiate or copy one calculator and run one force evaluation to measure RSS delta.

    Parameters
    ----------
    calculator : callable or ASE Calculator instance or None
        The calculator factory or instance. If callable, called with no
        arguments to produce a calculator. An instance is copied through
        pickle, the way each worker receives it, so the probe never
        initialises the object that is later sent to the workers.
        If None, probes a copy of the calculator attached to
        ``replicated_atoms`` (matching how workers behave when
        ``calculator=None`` in ``calculate_third``).
    replicated_atoms : ASE Atoms
        The supercell atoms object used for the probe force evaluation.

    Returns
    -------
    float
        Measured RSS delta in MB, floored at 0.

    Notes
    -----
    Exceptions from the calculator propagate — if the calculator is broken,
    the probe surfaces the same error the real calculation would hit.
    """
    process = psutil.Process()
    gc.collect()
    rss_before = process.memory_info().rss

    atoms_copy = replicated_atoms.copy()
    if calculator is None:
        # Atoms.copy() drops the attached calculator; probe the one the workers will use.
        calculator = replicated_atoms.calc
    # Probe a copy made through pickle, as each worker gets one, never the caller's
    # instance: the force call initialises lazy calculators (calorine's CPUNEP
    # builds its C++ handle on first use), after which the instance can no
    # longer be pickled for the workers.
    atoms_copy.calc = calculator() if callable(calculator) else pickle.loads(pickle.dumps(calculator))
    atoms_copy.get_forces()

    gc.collect()
    rss_after = process.memory_info().rss

    delta_mb = (rss_after - rss_before) / (1024 * 1024)
    # RSS can decrease due to GC of other objects; floor at 0
    delta_mb = max(0.0, delta_mb)

    del atoms_copy

    logging.info(f'Memory probe: calculator + one force evaluation = {delta_mb:.1f} MB')
    return delta_mb


def estimate_worker_memory_mb(n_atoms, n_replicas, use_scratch,
                              calculator_memory_mb, jat_flush_every, mode='third'):
    """Estimate peak memory per worker in MB.

    Parameters
    ----------
    n_atoms : int
        Number of atoms in the unit cell.
    n_replicas : int
        Supercell multiplicity (product of supercell dimensions).
    use_scratch : bool
        Whether scratch_dir is set (bounds accumulation buffer).
    calculator_memory_mb : float
        Calculator memory cost in MB (from probe or default).
    jat_flush_every : int
        Flush window size for scratch mode. Only matters for third order calculations
        as second order does not flush partial contributions unlike third order.
    mode : {'third', 'second'}
        Which calculation the estimate applies to. Second order has no
        per-worker accumulation buffer (each worker only holds a
        ``(3, n_replicas*n_atoms*3)`` array), so the buffer term is dropped.

    Returns
    -------
    float
        Estimated peak memory per worker in MB.
    """
    n_total = n_replicas * n_atoms

    base_overhead = FORK_BASE_OVERHEAD_MB

    # replicated_atoms.copy(): positions + numbers + cell + ASE metadata
    atoms_copy_bytes = (
        n_total * 3 * 8       # positions (float64)
        + n_total * 8          # atomic numbers (int64)
        + 9 * 8               # cell (3x3 float64)
        + ASE_ATOMS_METADATA_BYTES
    )
    atoms_copy_mb = atoms_copy_bytes / (1024 * 1024)

    # Peak temporaries during calculate_gradient: ~5 concurrent arrays
    # (shift, phi_partial inner, phi_partial outer,
    #  forces from get_forces, reshaped grad)
    peak_temp_bytes = 5 * n_total * 3 * 8
    peak_temp_mb = peak_temp_bytes / (1024 * 1024)

    # Accumulation buffer (third-order only). Second-order workers just
    # hold a (3, n_total*3) array which is trivial compared to peak_temp.
    if mode == 'second':
        buffer_mb = 0.0
    else:
        n_k = n_total * 3  # length of force vector per computation
        if use_scratch:
            # Bounded by flush window: jat_flush_every jats × 9 (icoord,jcoord) pairs
            # Each entry: 5 int64 coords (40B) + 1 float64 value (8B) = 48B per k-index
            buffer_bytes = (jat_flush_every * 9 * n_k * 48
                            * ACCUMULATION_SAFETY_FACTOR)
        else:
            # In-memory: worst-case all jat pairs for one iat
            # Each scalar entry in Python lists: ~80B overhead (int/float objects + list pointers)
            n_entries = n_total * 9 * n_k
            buffer_bytes = n_entries * 80 * ACCUMULATION_SAFETY_FACTOR

        buffer_mb = buffer_bytes / (1024 * 1024)

    total = base_overhead + atoms_copy_mb + calculator_memory_mb + peak_temp_mb + buffer_mb
    return total


def resolve_n_workers(requested_workers, n_atoms, n_replicas, use_scratch,
                      calculator, replicated_atoms, jat_flush_every=50,
                      mode='third'):
    """Return a memory-safe ``n_workers``, raising if an explicit request is unsafe.

    Parameters
    ----------
    requested_workers : int or None
        User-requested ``n_workers``. ``None`` means kaldo chooses the
        largest safe value based on memory profiling and the CPUs available
        to this process (:func:`~kaldo.parallel.worker_count`).
    n_atoms : int
        Unit cell atom count.
    n_replicas : int
        Supercell multiplicity.
    use_scratch : bool
        Whether ``scratch_dir`` is set.
    calculator : callable or ASE Calculator instance or None
        The calculator factory/instance for probing.
    replicated_atoms : ASE Atoms
        Supercell atoms for probing.
    jat_flush_every : int
        Flush window size for scratch mode.
        Default: 50
    mode : {'third', 'second'}
        Which calculation the estimate applies to (see
        ``estimate_worker_memory_mb``).
        Default: 'third'

    Returns
    -------
    int
        Safe number of workers (``>= 1``).

    Raises
    ------
    MemoryError
        If ``requested_workers`` is explicit and exceeds the value that
        memory profiling says is safe for this system.
    """
    if requested_workers == 1:
        return 1

    calc_mb = probe_calculator_memory_mb(calculator, replicated_atoms)
    estimate_mb = estimate_worker_memory_mb(
        n_atoms, n_replicas, use_scratch,
        calc_mb, jat_flush_every, mode=mode,
    )

    vm = psutil.virtual_memory()
    available_mb = vm.available / (1024 * 1024)
    total_mb = vm.total / (1024 * 1024)

    headroom = float(os.environ.get('KALDO_MEMORY_HEADROOM', DEFAULT_HEADROOM_FRACTION))
    usable_mb = available_mb * (1 - headroom)

    safe_workers = max(1, math.floor((usable_mb - PARENT_RESERVE_MB) / estimate_mb))

    if requested_workers is None:
        available = worker_count(None)
        auto = min(available, safe_workers)
        logging.info(
            f'Auto-selecting n_workers={auto} '
            f'(memory-safe cap={safe_workers}, available CPUs={available}). '
            f'n_atoms={n_atoms}, n_replicas={n_replicas}, mode={mode}; '
            f'est. {estimate_mb:.0f} MB/worker; '
            f'{usable_mb:.0f} MB usable of {total_mb:.0f} MB total.'
        )
        return auto

    if requested_workers > safe_workers:
        raise MemoryError(
            f'Requested n_workers={requested_workers} exceeds the memory-safe '
            f'limit of {safe_workers} for this system. '
            f'n_atoms={n_atoms}, n_replicas={n_replicas}, mode={mode}; '
            f'est. {estimate_mb:.0f} MB/worker; '
            f'{usable_mb:.0f} MB usable of {total_mb:.0f} MB total. '
            f'Reduce n_workers or set n_workers=None for auto-selection. '
        )

    return requested_workers


_CGROUP_ROOT = '/sys/fs/cgroup'


def _cgroup_memory_limits(proc_cgroup='/proc/self/cgroup', root=_CGROUP_ROOT):
    """Yield the memory limits in bytes of this process's cgroup and its ancestors.

    Reads cgroup v2 ``memory.max`` and cgroup v1 ``memory.limit_in_bytes``.
    ``max`` (no limit) and unreadable files yield nothing.
    """
    try:
        with open(proc_cgroup) as handle:
            lines = handle.read().splitlines()
    except OSError:
        return
    for line in lines:
        hierarchy, controllers, path = (line.split(':', 2) + ['', ''])[:3]
        if hierarchy == '0' and controllers == '':
            base, filename = root, 'memory.max'
        elif 'memory' in controllers.split(','):
            base, filename = os.path.join(root, 'memory'), 'memory.limit_in_bytes'
        else:
            continue
        parts = [part for part in path.split('/') if part]
        for depth in range(len(parts), -1, -1):
            try:
                with open(os.path.join(base, *parts[:depth], filename)) as handle:
                    value = handle.read().strip()
            except OSError:
                continue
            if value.isdigit():
                yield int(value)


def allocation_bytes():
    """Memory this process may hold, in bytes: physical RAM, or a smaller cgroup limit.

    Fixed for a node and job, unlike free memory, so decisions derived from it
    (block sizes, solver drivers) repeat from run to run.
    """
    return min([psutil.virtual_memory().total, *_cgroup_memory_limits()])
