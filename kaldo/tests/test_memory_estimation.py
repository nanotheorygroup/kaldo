"""
Tests for the memory estimation and worker-resolution system.

Relevant code:
 kaldo/parallel/memory.py - resolve_n_workers, estimate_worker_memory_mb,
                           probe_calculator_memory_mb
"""

import logging as _logging
import pickle
import threading
from unittest import mock

import pytest
from ase.build import bulk
from ase.calculators.emt import EMT

from kaldo.parallel import worker_count
from kaldo.parallel.memory import (
    estimate_worker_memory_mb,
    probe_calculator_memory_mb,
    resolve_n_workers,
)


@pytest.fixture(scope="module")
def al_atoms_fixture():
    atoms = bulk('Al', 'fcc', a=4.05, cubic=True)
    replicated_atoms = atoms.repeat((1, 1, 2))
    replicated_atoms.calc = EMT()
    return atoms, replicated_atoms


# ---------------------------------------------------------------------------
# estimate_worker_memory_mb
# ---------------------------------------------------------------------------

def test_scratch_estimate_smaller_than_inmemory():
    """Scratch mode bounds accumulation; should estimate less than in-memory."""
    scratch = estimate_worker_memory_mb(8, 27, True, 10.0, 50)
    inmem = estimate_worker_memory_mb(8, 27, False, 10.0, 50)
    assert scratch < inmem, f"scratch ({scratch:.1f}) >= inmem ({inmem:.1f})"


# ---------------------------------------------------------------------------
# probe_calculator_memory_mb
# ---------------------------------------------------------------------------

def test_probe_with_emt():
    """Probing EMT should return a small non-negative float."""
    atoms = bulk('Al', 'fcc', a=4.05, cubic=True).repeat((1, 1, 2))
    result = probe_calculator_memory_mb(EMT, atoms)
    assert isinstance(result, float)
    assert result >= 0.0
    assert result < 100.0  # EMT is tiny


def test_probe_failure_propagates():
    """A broken calculator factory should raise, not silently return None."""
    atoms = bulk('Al', 'fcc', a=4.05, cubic=True)

    def broken_factory():
        raise RuntimeError("calculator init failed")

    with pytest.raises(RuntimeError, match="calculator init failed"):
        probe_calculator_memory_mb(broken_factory, atoms)


# ---------------------------------------------------------------------------
# resolve_n_workers
# ---------------------------------------------------------------------------

def _mock_virtual_memory(available_mb, total_mb):
    return mock.MagicMock(
        available=int(available_mb * 1024 * 1024),
        total=int(total_mb * 1024 * 1024),
    )


def test_resolve_returns_request_when_safe():
    """Explicit request within the safe limit should pass through unchanged."""
    atoms = bulk('Al', 'fcc', a=4.05, cubic=True).repeat((1, 1, 2))

    with mock.patch('kaldo.parallel.memory.psutil') as mock_psutil:
        mock_psutil.virtual_memory.return_value = _mock_virtual_memory(100_000, 128_000)
        mock_psutil.Process.return_value.memory_info.return_value.rss = 100 * 1024 * 1024

        result = resolve_n_workers(
            requested_workers=4,
            n_atoms=4, n_replicas=2,
            use_scratch=True, jat_flush_every=50,
            calculator=EMT,
            replicated_atoms=atoms,
        )
        assert result == 4


def test_resolve_raises_when_explicit_exceeds_safe():
    """Explicit request above the safe limit must raise MemoryError."""
    atoms = bulk('Al', 'fcc', a=4.05, cubic=True).repeat((1, 1, 2))

    with mock.patch('kaldo.parallel.memory.psutil') as mock_psutil:
        mock_psutil.virtual_memory.return_value = _mock_virtual_memory(1000, 2000)
        mock_psutil.Process.return_value.memory_info.return_value.rss = 100 * 1024 * 1024

        with pytest.raises(MemoryError) as excinfo:
            resolve_n_workers(
                requested_workers=64,
                n_atoms=4, n_replicas=2,
                use_scratch=True, jat_flush_every=50,
                calculator=EMT,
                replicated_atoms=atoms,
            )

    msg = str(excinfo.value)
    assert 'n_workers=64' in msg
    assert 'n_atoms=4' in msg
    assert 'MB/worker' in msg


def test_resolve_raises_in_tight_memory():
    """Even very low memory with a large request should raise MemoryError."""
    atoms = bulk('Al', 'fcc', a=4.05, cubic=True).repeat((1, 1, 2))

    with mock.patch('kaldo.parallel.memory.psutil') as mock_psutil:
        mock_psutil.virtual_memory.return_value = _mock_virtual_memory(10, 10)
        mock_psutil.Process.return_value.memory_info.return_value.rss = 5 * 1024 * 1024

        with pytest.raises(MemoryError):
            resolve_n_workers(
                requested_workers=32,
                n_atoms=4, n_replicas=2,
                use_scratch=True, jat_flush_every=50,
                calculator=EMT,
                replicated_atoms=atoms,
            )


def test_resolve_auto_selects_when_none(caplog):
    """n_workers=None should auto-pick and log the choice with atom count."""
    atoms = bulk('Al', 'fcc', a=4.05, cubic=True).repeat((1, 1, 2))

    with mock.patch('kaldo.parallel.memory.psutil') as mock_psutil:
        mock_psutil.virtual_memory.return_value = _mock_virtual_memory(100_000, 128_000)
        mock_psutil.Process.return_value.memory_info.return_value.rss = 100 * 1024 * 1024

        with caplog.at_level(_logging.INFO, logger='kaldo'):
            result = resolve_n_workers(
                requested_workers=None,
                n_atoms=4, n_replicas=2,
                use_scratch=True, jat_flush_every=50,
                calculator=EMT,
                replicated_atoms=atoms,
            )

    assert result >= 1
    assert result <= worker_count(None)
    auto_log = [rec.message for rec in caplog.records if 'Auto-selecting' in rec.message]
    assert auto_log, 'Expected an auto-selection INFO log'
    assert 'n_atoms=4' in auto_log[0]


def test_second_order_estimate_smaller_than_third():
    """mode='second' accumulates a rank-2 buffer instead of rank-3 slabs, so
    its per-worker estimate must come in below mode='third' for the same
    system."""
    est3 = estimate_worker_memory_mb(4, 8, False, 10.0, 50, mode='third')
    est2 = estimate_worker_memory_mb(4, 8, False, 10.0, 50, mode='second')
    assert est2 < est3


def test_resolve_headroom_env_reduces_safe_workers(monkeypatch):
    """KALDO_MEMORY_HEADROOM reserves a larger fraction of available memory,
    so raising it must strictly reduce the auto-selected worker count
    (bounded below by 1)."""
    atoms = bulk('Al', 'fcc', a=4.05, cubic=True).repeat((1, 1, 2))
    kwargs = dict(requested_workers=None, n_atoms=4, n_replicas=2,
                  use_scratch=True, jat_flush_every=50,
                  calculator=EMT, replicated_atoms=atoms)
    with mock.patch('kaldo.parallel.memory.psutil') as mock_psutil, \
            mock.patch('kaldo.parallel.memory.worker_count', return_value=64):
        mock_psutil.virtual_memory.return_value = _mock_virtual_memory(100_000, 128_000)
        mock_psutil.Process.return_value.memory_info.return_value.rss = 100 * 1024 * 1024
        monkeypatch.delenv('KALDO_MEMORY_HEADROOM', raising=False)
        baseline = resolve_n_workers(**kwargs)
        monkeypatch.setenv('KALDO_MEMORY_HEADROOM', '0.999')
        clamped = resolve_n_workers(**kwargs)
    assert 1 <= clamped < baseline


def test_probe_reattaches_calculator_when_none():
    """Regression: Atoms.copy() drops the attached calculator, so the
    calculator=None path must probe a copy of the attached one."""
    atoms = bulk('Al', 'fcc', a=4.05, cubic=True).repeat((1, 1, 2))
    atoms.calc = EMT()
    delta = probe_calculator_memory_mb(None, atoms)
    assert delta >= 0.0


class _LazyHandleCalculator(EMT):
    """Picklable while fresh, like calorine's CPUNEP; the first force call
    creates a handle that cannot be pickled."""

    def calculate(self, *args, **kwargs):
        self._handle = threading.Lock()
        super().calculate(*args, **kwargs)


@pytest.mark.parametrize('attached', [False, True], ids=['argument', 'atoms_calc'])
def test_probe_leaves_the_callers_calculator_picklable(attached):
    """The probe evaluates forces on a copy, so the instance that is later
    pickled for the workers has never run a force call."""
    atoms = bulk('Al', 'fcc', a=4.05, cubic=True).repeat((1, 1, 2))
    calc = _LazyHandleCalculator()
    if attached:
        atoms.calc = calc
    probe_calculator_memory_mb(None if attached else calc, atoms)
    pickle.dumps(calc)


def test_allocation_is_the_smallest_cgroup_limit_on_the_path_or_ram(tmp_path, monkeypatch):
    """cgroup v2 limits of the process's group and its ancestors bound the allocation; 'max' does not."""
    from kaldo.parallel import memory

    root = tmp_path / "cgroup"
    (root / "job" / "step").mkdir(parents=True)
    (root / "memory.max").write_text("max\n")
    (root / "job" / "memory.max").write_text(f"{3 * 1024 ** 3}\n")
    (root / "job" / "step" / "memory.max").write_text("max\n")
    proc = tmp_path / "proc_cgroup"
    proc.write_text("0::/job/step\n")
    assert sorted(memory._cgroup_memory_limits(str(proc), str(root))) == [3 * 1024 ** 3]

    v1 = tmp_path / "v1"
    (v1 / "memory" / "slurm").mkdir(parents=True)
    (v1 / "memory" / "slurm" / "memory.limit_in_bytes").write_text("2048\n")
    proc.write_text("5:cpu,cpuacct:/slurm\n4:memory:/slurm\n")
    assert list(memory._cgroup_memory_limits(str(proc), str(v1))) == [2048]

    monkeypatch.setattr(memory, "_cgroup_memory_limits", lambda: iter([2048, 4096]))
    assert memory.allocation_bytes() == 2048
    monkeypatch.setattr(memory, "_cgroup_memory_limits", lambda: iter([]))
    assert memory.allocation_bytes() == memory.psutil.virtual_memory().total
