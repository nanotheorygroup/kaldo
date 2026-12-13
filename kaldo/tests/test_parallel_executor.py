"""
Tests for ``kaldo.parallel.get_executor``:

1. Worker processes are capped to one OpenMP / MKL / OpenBLAS thread by
   default, so internally-multithreaded calculators (PyNEP, numpy+MKL,
   torch CPU) don't oversubscribe when ``n_workers > 1``.
2. User-set env vars are respected (not clobbered by the cap).
3. ``worker_threads=None`` opts out of the cap.
"""

import os

import pytest

from kaldo.parallel import get_executor


def _report_thread_caps(_=None):
    """Pickle-friendly worker task: return the worker's thread-cap env vars."""
    return {
        'OMP_NUM_THREADS': os.environ.get('OMP_NUM_THREADS'),
        'MKL_NUM_THREADS': os.environ.get('MKL_NUM_THREADS'),
        'OPENBLAS_NUM_THREADS': os.environ.get('OPENBLAS_NUM_THREADS'),
    }


def test_default_worker_caps_threads_to_one(monkeypatch):
    # Same env hygiene as test_worker_threads_override: under spawn the
    # worker inherits the parent's env, so any pre-set OMP_NUM_THREADS
    # would short-circuit the cap. Clear the env first.
    for var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        monkeypatch.delenv(var, raising=False)
    with get_executor(backend='process', n_workers=2) as executor:
        result = executor.submit(_report_thread_caps).result()
    assert result['OMP_NUM_THREADS'] == '1'
    assert result['MKL_NUM_THREADS'] == '1'
    assert result['OPENBLAS_NUM_THREADS'] == '1'


def test_worker_threads_override(monkeypatch):
    # Clear inherited caps so the worker starts in the unset state the
    # _init_worker_thread_caps docstring describes ("user-set caps are
    # respected; unset variables are capped to n_threads"). Without this,
    # spawn-context workers inherit whatever the parent xdist worker has
    # in its env (often OMP_NUM_THREADS=1 from a previous test), which
    # silently overrides the n_threads argument we're trying to verify.
    for var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        monkeypatch.delenv(var, raising=False)
    with get_executor(backend='process', n_workers=2, worker_threads=4) as executor:
        result = executor.submit(_report_thread_caps).result()
    assert result['OMP_NUM_THREADS'] == '4'
    assert result['MKL_NUM_THREADS'] == '4'


def test_worker_threads_none_respects_caller_env(monkeypatch):
    """With worker_threads=None and OMP_NUM_THREADS set in the caller,
    the worker should inherit the caller's value."""
    monkeypatch.setenv('OMP_NUM_THREADS', '8')
    with get_executor(backend='process', n_workers=2, worker_threads=None) as executor:
        result = executor.submit(_report_thread_caps).result()
    assert result['OMP_NUM_THREADS'] == '8'


def test_worker_threads_none_warns_when_omp_unset(monkeypatch):
    """Opting out of the cap with OMP unset is the footgun path — warn loudly."""
    monkeypatch.delenv('OMP_NUM_THREADS', raising=False)
    with pytest.warns(RuntimeWarning, match='OMP_NUM_THREADS'):
        executor = get_executor(backend='process', n_workers=2, worker_threads=None)
    executor.shutdown(wait=True)


def test_default_cap_does_not_override_caller_env(monkeypatch):
    """User-set OMP_NUM_THREADS must survive the worker initializer."""
    monkeypatch.setenv('OMP_NUM_THREADS', '6')
    with get_executor(backend='process', n_workers=2) as executor:
        result = executor.submit(_report_thread_caps).result()
    assert result['OMP_NUM_THREADS'] == '6'


# -- __main__ guard detection ------------------------------------------------

def test_require_main_process_raises_when_called_from_worker(monkeypatch):
    """If a parallel get_executor() call happens from inside a spawn-imported
    worker module (i.e. the user forgot the ``if __name__ == '__main__':``
    guard), we should raise a helpful error instead of letting Python crash
    deep inside the multiprocessing bootstrap path with a less obvious
    ``RuntimeError: bootstrap``."""
    import multiprocessing
    from kaldo.parallel.executor import _require_main_process

    class FakeProcess:
        name = 'SpawnPoolWorker-1'

    monkeypatch.setattr(multiprocessing, 'current_process', lambda: FakeProcess())
    with pytest.raises(RuntimeError, match="if __name__ == '__main__'"):
        _require_main_process(n_workers=4)


def test_require_main_process_no_op_for_serial(monkeypatch):
    """Serial calls (n_workers <= 1) must never raise even from a worker
    context — they don't spawn anything, so there's nothing to guard."""
    import multiprocessing
    from kaldo.parallel.executor import _require_main_process

    class FakeProcess:
        name = 'SpawnPoolWorker-1'

    monkeypatch.setattr(multiprocessing, 'current_process', lambda: FakeProcess())
    _require_main_process(n_workers=1)        # must not raise


def test_require_main_process_raises_for_n_workers_none_in_worker(monkeypatch):
    """``n_workers=None`` is the auto-parallel path: use all CPUs. From a
    worker context that's still wrong (we'd spawn a pool inside a worker),
    so we must raise."""
    import multiprocessing
    from kaldo.parallel.executor import _require_main_process

    class FakeProcess:
        name = 'SpawnPoolWorker-1'

    monkeypatch.setattr(multiprocessing, 'current_process', lambda: FakeProcess())
    with pytest.raises(RuntimeError):
        _require_main_process(n_workers=None)


def test_require_main_process_no_op_in_main_process():
    """The normal path: called from the main interpreter, never raises."""
    from kaldo.parallel.executor import _require_main_process
    _require_main_process(n_workers=None)
    _require_main_process(n_workers=4)
    _require_main_process(n_workers=1)


def test_default_mp_context_picks_spawn_when_tf_loaded(monkeypatch):
    """When TensorFlow is imported in the parent, fork is unsafe (TF eagerly
    creates threads at import; forking leaves the child's runtime in a
    half-initialized state, causing silent deadlocks under xdist + parallel
    kaldo — see PR #231 CI hang). The context picker must avoid fork.
    """
    import sys as _sys
    from kaldo.parallel.executor import _default_mp_context
    monkeypatch.setitem(_sys.modules, 'tensorflow', object())
    ctx = _default_mp_context()
    assert ctx.get_start_method() == 'spawn'


def test_worker_count_honors_the_cpu_affinity_mask(monkeypatch):
    """``None`` counts CPUs this process may run on, not CPUs in the machine."""
    from kaldo.parallel import worker_count

    monkeypatch.delattr(os, "process_cpu_count", raising=False)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 3}, raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 64)
    assert worker_count(None) == 2
    monkeypatch.delattr(os, "sched_getaffinity")
    assert worker_count(None) == 64


@pytest.mark.parametrize("value", [0, -1, 1.5, True, "2"])
def test_worker_count_rejects_non_positive_or_non_integer_requests(value):
    from kaldo.parallel import worker_count

    with pytest.raises(ValueError, match="n_workers"):
        worker_count(value)


def test_worker_count_passes_explicit_requests_through():
    import numpy as np

    from kaldo.parallel import worker_count

    assert worker_count(3) == 3 and worker_count(np.int64(5)) == 5
