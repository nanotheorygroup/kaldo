"""Scoped spawn-time thread caps and a single-shutdown pool lifecycle.

Shared by the three cumulant process pools (harmonic frequencies, the F1/F2
q1 reduction, Phase-5 sampling). TF-free so spawn workers can import the
package without side effects.
"""
from __future__ import annotations

import os
import threading
from contextlib import contextmanager

THREAD_CAP_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "TF_NUM_INTRAOP_THREADS",
    "TF_NUM_INTEROP_THREADS",
)
_CAPS_LOCK = threading.Lock()


@contextmanager
def _scoped_spawn_thread_caps():
    """Pin the thread-cap environment variables to "1" inside the scope.

    Spawn children inherit the environment at exec time, before any BLAS or
    TF import, so caps set here bind where a pool initializer runs too late.
    One cumulant worker handles one configuration or one q point at a time
    and must not thread internally. On exit the previous environment is
    restored exactly, absent keys included, so nothing leaks into the parent
    or into later pools. The lock serializes concurrent scopes.
    """
    with _CAPS_LOCK:
        saved = {var: os.environ.get(var) for var in THREAD_CAP_VARS}
        for var in THREAD_CAP_VARS:
            os.environ[var] = "1"
        try:
            yield
        finally:
            for var, old in saved.items():
                if old is None:
                    os.environ.pop(var, None)
                else:
                    os.environ[var] = old


def _reap_in_background(executor, on_cleanup):
    """Cancel the queue, wait out running siblings, then clean up, off-thread.

    The failing caller re-raises immediately; shared resources (shared
    memory, temp files) must outlive still-running siblings, so their
    cleanup waits here instead of racing them into FileNotFoundError.
    """
    def _reap():
        try:
            executor.shutdown(wait=True, cancel_futures=True)
        finally:
            if on_cleanup is not None:
                on_cleanup()

    threading.Thread(target=_reap, name="kaldo-pool-reaper", daemon=True).start()


def run_scoped_pool(make_executor, submit, collect, on_cleanup=None):
    """Create a pool, submit, collect, and shut down exactly once per path.

    ``shutdown(wait=False, cancel_futures=True)`` inside a ``with`` block is
    unreliable: ``Executor.__exit__`` calls ``shutdown(wait=True)`` again,
    which reassigns the internal cancel flag and can beat the queue
    management thread to it, so every queued task still runs. The executor
    is therefore owned here, outside any context manager, and ``shutdown``
    runs exactly once per outcome: ``wait=True`` after a clean collect,
    followed by ``on_cleanup``; on any failure, KeyboardInterrupt included,
    a daemon reaper thread issues the sole cancelling shutdown and runs
    ``on_cleanup`` only after running siblings finished, while the caller
    re-raises immediately. The thread-cap scope covers creation and
    submission (workers spawn lazily on submit) and the environment is
    restored before results are collected.
    """
    with _scoped_spawn_thread_caps():
        try:
            executor = make_executor()
        except BaseException:
            # No executor exists: run the cleanup synchronously so shared
            # resources created before this call never leak.
            if on_cleanup is not None:
                on_cleanup()
            raise
        try:
            handle = submit(executor)
        except BaseException:
            _reap_in_background(executor, on_cleanup)
            raise
    try:
        result = collect(executor, handle)
    except BaseException:
        _reap_in_background(executor, on_cleanup)
        raise
    executor.shutdown(wait=True)
    if on_cleanup is not None:
        on_cleanup()
    return result
