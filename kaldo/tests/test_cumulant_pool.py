"""Scoped thread caps and single-shutdown pool lifecycle (kaldo.cumulant._pool).

The caps scope must pin the seven thread-cap env vars to "1" across pool
creation and submission and restore the exact prior environment, absent keys
included. The lifecycle helper must cancel genuinely: shutdown(cancel_futures)
inside a ``with`` block loses the race against ``__exit__``'s second
shutdown, which is the bug these tests pin.
"""
from __future__ import annotations

import os
import time

import numpy as np
import pytest

from kaldo.cumulant._pool import THREAD_CAP_VARS, _scoped_spawn_thread_caps, run_scoped_pool
from kaldo.parallel import get_executor


def test_scoped_caps_pin_and_restore_preset(monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "8")
    monkeypatch.delenv("MKL_NUM_THREADS", raising=False)
    with _scoped_spawn_thread_caps():
        for var in THREAD_CAP_VARS:
            assert os.environ[var] == "1"
    assert os.environ["OMP_NUM_THREADS"] == "8"
    assert "MKL_NUM_THREADS" not in os.environ


def test_scoped_caps_restore_on_failure(monkeypatch):
    monkeypatch.setenv("TF_NUM_INTRAOP_THREADS", "4")
    monkeypatch.delenv("NUMEXPR_NUM_THREADS", raising=False)
    with pytest.raises(RuntimeError, match="boom"):
        with _scoped_spawn_thread_caps():
            raise RuntimeError("boom")
    assert os.environ["TF_NUM_INTRAOP_THREADS"] == "4"
    assert "NUMEXPR_NUM_THREADS" not in os.environ


def _fail_fast():
    raise RuntimeError("worker failed")


def _sleep_and_mark(path, i):
    time.sleep(0.3)
    with open(path, "a") as fh:
        fh.write(f"{i}\n")
    return i


def test_run_scoped_pool_cancels_queued_tasks(tmp_path):
    """A failed task cancels the queue instead of waiting it out.

    One worker, one gate task that fails, many queued sleeps that would take
    seconds if the double-shutdown race reset the cancel flag.
    """
    mark = tmp_path / "ran.txt"

    def _make():
        return get_executor(backend="process", n_workers=1)

    def _submit(executor):
        futures = [executor.submit(_fail_fast)]
        futures += [executor.submit(_sleep_and_mark, str(mark), i) for i in range(10)]
        return futures

    def _collect(executor, futures):
        return [f.result() for f in futures]

    t0 = time.time()
    with pytest.raises(RuntimeError, match="worker failed"):
        run_scoped_pool(_make, _submit, _collect)
    elapsed = time.time() - t0
    # Ten 0.3 s sleeps on one worker take 3 s when nothing is cancelled.
    assert elapsed < 2.5, f"queued tasks were not cancelled ({elapsed:.1f}s)"
    ran = mark.read_text().splitlines() if mark.exists() else []
    assert len(ran) <= 2, f"queued tasks ran instead of being cancelled: {ran}"


def _env_probe(_):
    return {var: os.environ.get(var) for var in THREAD_CAP_VARS}


def test_run_scoped_pool_workers_see_caps(monkeypatch):
    """Spawned workers inherit the pinned caps even with a preset parent value."""
    monkeypatch.setenv("OMP_NUM_THREADS", "8")

    def _make():
        return get_executor(backend="process", n_workers=1, worker_threads=None)

    def _submit(executor):
        return [executor.submit(_env_probe, 0)]

    def _collect(executor, futures):
        return futures[0].result()

    seen = run_scoped_pool(_make, _submit, _collect)
    assert seen["OMP_NUM_THREADS"] == "1"
    # And the parent preset is back untouched for the next pool.
    assert os.environ["OMP_NUM_THREADS"] == "8"


def _identity(x):
    return x


def test_run_scoped_pool_success_path():
    def _make():
        return get_executor(backend="process", n_workers=2)

    def _submit(executor):
        return [executor.submit(_identity, i) for i in range(5)]

    def _collect(executor, futures):
        return [f.result() for f in futures]

    assert run_scoped_pool(_make, _submit, _collect) == list(range(5))
    assert np.all(np.isfinite(np.arange(3)))


def _sleep_marked(path, dur):
    time.sleep(dur)
    with open(path, "a") as fh:
        fh.write("done\n")
    return dur


def test_failure_defers_cleanup_until_siblings_finish(tmp_path):
    """The caller re-raises at once; cleanup waits for the running sibling."""
    sibling = tmp_path / "sibling.txt"
    cleaned = tmp_path / "cleaned.txt"
    box = {}

    def _make():
        return get_executor(backend="process", n_workers=2)

    def _submit(executor):
        futs = [executor.submit(_sleep_marked, str(sibling), 1.5),
                executor.submit(_fail_fast)]
        # Slow queued tasks: instant ones could all drain before the reaper's
        # cancel lands and the cancellation assertion would race.
        futs += [executor.submit(_sleep_marked, str(sibling) + ".queued", 0.3)
                 for _ in range(8)]
        box["futs"] = futs
        return futs

    def _collect(executor, futs):
        from concurrent.futures import as_completed
        return [f.result() for f in as_completed(futs)]

    def _cleanup():
        cleaned.write_text("cleaned")

    with pytest.raises(RuntimeError, match="worker failed"):
        run_scoped_pool(_make, _submit, _collect, on_cleanup=_cleanup)
    # Relative ordering, not wall clock: at the moment the failure surfaced
    # the sibling was still sleeping, so neither its marker nor the shared
    # cleanup can exist yet.
    assert not sibling.exists()
    assert not cleaned.exists()
    deadline = time.time() + 10.0
    while not cleaned.exists() and time.time() < deadline:
        time.sleep(0.05)
    assert cleaned.exists(), "reaper never ran on_cleanup"
    assert sibling.exists(), "the running sibling did not finish cleanly"
    futs = box["futs"]
    assert futs[0].done() and not futs[0].cancelled()
    assert type(futs[1].exception()) is RuntimeError
    assert any(f.cancelled() for f in futs[2:]), "queued tasks were not cancelled"


def test_make_executor_failure_runs_cleanup_once(monkeypatch):
    """A failing constructor cleans up synchronously and restores the env."""
    monkeypatch.setenv("OMP_NUM_THREADS", "8")
    calls = []

    def _make():
        raise OSError("no file descriptors")

    def _submit(executor):
        raise AssertionError("submit must not run")

    def _collect(executor, handle):
        raise AssertionError("collect must not run")

    with pytest.raises(OSError, match="file descriptors"):
        run_scoped_pool(_make, _submit, _collect, on_cleanup=lambda: calls.append(1))
    assert calls == [1]
    assert os.environ["OMP_NUM_THREADS"] == "8"
