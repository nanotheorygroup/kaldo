# AGENTS.md

This file is the single source of truth for AI coding agents and contributors working in this repository (`CLAUDE.md` delegates here via `@AGENTS.md`).

## Project overview

κALDo (`kaldo`) is a Python package for computing vibrational, elastic, and thermal transport properties of crystalline, disordered, and amorphous materials. It implements the Boltzmann Transport Equation (BTE) for crystals and the Quasi-Harmonic Green-Kubo (QHGK) method for disordered systems, with CPU and TensorFlow-GPU code paths. It interfaces with ab initio codes (Quantum ESPRESSO, VASP), MD packages (LAMMPS), ML potentials (NEP, MACE, MatterSim, Orb, DeepMD via ASE), and external phonon codes (ShengBTE, phono3py, hiPhive, TDEP).

## Tech stack

- Python 3.10+
- `numpy`, `scipy`, `ase`, `sparse`, `opt_einsum`, `h5py`, `pandas`, `scikit-learn`, `seekpath`, `hiphive`
- TensorFlow >= 2.13 (hard dependency per `requirements.txt`; GPU acceleration with CPU fallback)
- `pytest` + `pytest-cov` for tests; `codecov` for coverage upload

## Common commands

- `pytest`: run the test suite (from repo root)
- `pytest kaldo/tests/test_crystal.py`: run a single test file
- `pytest kaldo/tests/test_crystal.py::test_name`: run one test
- `pip install -e .`: editable install for development
- CI is CircleCI (`.circleci/config.yml`)

## Project structure

- `kaldo/`: package source
  - `phonons.py`, `conductivity.py`, `quasiharmonic.py`, `forceconstants.py`, `grid.py`, `storable.py`: top-level modules for the public API
  - `controllers/`: anharmonic scattering, dirac kernel, displacement, isotopic, NAC, plotting, sigma2
  - `observables/`: force constants, harmonic-with-q, second/third-order tensors
  - `interfaces/`: I/O for eskm, gpumd, hiPhive, QE, ShengBTE, TDEP
  - `parallel/`: process-pool executor for ML calculators
  - `helpers/`: logger and small utilities
  - `tests/`: pytest suite with reference data per material (`si-crystal/`, `si-amorphous/`, `mgo/`, etc.)
- `cli/`: command-line entry points
- `docs/`: documentation source
- `dockerfiles/`, `Dockerfile`, `doc.Dockerfile`: container builds
- **Examples live in `nanotheorygroup/kaldo-examples`** — do not add or modify files under `examples/` in this repository.

## Storage & persistence contract

kALDo's `Storable` output tree (`formatted`, `numpy`, `hdf5`) is a **human-inspectable scientific output hierarchy**, not an opaque hashed cache:

- **Physical parameters only:** Storage directory and HDF5 group paths must contain only clean, user-facing physical parameters (`<folder>/<kpts>/<temperature>/<statistics>/<method>/...`, plus short human-readable tags for non-default physical settings such as `nac_off`, `periodic`, `qsym`, `br_<shape>`, `kern_tdep`, `balanced`).
- **No path versioning or hashes:** Never add version prefixes (`v2_`, `v3_`, `v4_`, ...), SHA/content digests, or bug-fix invalidation suffixes (e.g., `_sigma_thz`) to `Storable` directory paths or HDF5 group paths. Changing IFCs, masses, or upgrading across physics fixes uses a fresh `folder`; do not invent versioned directory trees or metadata sidecars to auto-invalidate stale disk caches.
- **Stable paths within a session:** A storage path must never mutate mid-session when a lazy attribute (such as `forceconstants.third`) is loaded.
- **No `Storable` bypasses:** Never write raw `.npy`/`.hdf5`/`.dat` cache files directly into the working directory or ignore `folder` and `storage='memory'`.
- **HDF5 & NumPy hygiene:** Resolve HDF5 files from the configured base `folder` (`<folder>.hdf5`), not `name.split('/')[0]`. Do not introduce `allow_pickle=True` for numeric array persistence, and do not swallow arbitrary `OSError`s as cache misses.

## Conventions

- **Style**: line length 119 (see `setup.cfg` `[flake8]` and `[yapf]`). Indent 4 spaces, no tabs.
- **Linting/formatting**: `flake8` and `yapf` are the configured tools. Don't introduce `ruff`/`black` without an explicit decision — it would touch every file.
- **Testing**: tests live under `kaldo/tests/`, named `test_*.py`. Use `tmp_path` for filesystem isolation. Reference materials sit in subdirectories alongside the test files (e.g., `kaldo/tests/si-crystal/`). Use `np.testing.assert_allclose` with explicit `rtol`/`atol` chosen for the physics. Do not silently edit, delete, skip, or loosen tolerances in pre-existing tests to make a change pass; if an existing test must change, call it out explicitly to the maintainer with the reason.
- **Numerical code**: prefer `np.einsum` / `opt_einsum.contract` over chained `np.dot`/`np.tensordot`. Be explicit about dtype (`float64` vs `float32`). Don't compare floats with `==`.
- **TensorFlow & GPU dispatch**: TensorFlow is a required dependency — top-level `import tensorflow as tf` is the project convention (do not wrap it in `try/except` pretending it is optional). GPU paths must still run cleanly on CPU-only machines.
- **API hygiene & error handling**:
  - Do not add silent `**kwargs` sinks to public constructors — validate arguments explicitly (or emit `FutureWarning` when deprecating legacy callers).
  - Do not mutate object state as a hidden side effect of reading a `@property` getter.
  - Do not use bare `except:` or blanket `except Exception:` blocks that silently swallow failures.
- **Simplicity & scope**: Keep fixes minimal and directly scoped to the issue. Do not overload boolean `is_*` flags with string modes, invent speculative defensive machinery (e.g., deleted-CWD fallbacks, multi-step crash-recovery state machines, synthetic stub shims), or write bloated monkeypatched tests for implausible edge cases. Push back on automated-review nitpicks that add complexity without fixing a real bug.
- **Git, versioning & PRs**: `versioneer` manages package versions from git tags — never edit `kaldo/_version.py` or `versioneer.py` by hand. Write concise, plain-English commit messages and PR descriptions with no AI co-authorship trailers (`Co-Authored-By: Claude`, etc.) and no internal agent, model, or review-tool names; pass multiline PR bodies via `--body-file` (or single-quoted heredocs) so the shell never expands `$`.

## What is in scope

This is a research library used by external groups for thermal-transport calculations. Changes should keep that scope. Avoid:

- Adding heavyweight new frameworks unless `requirements.txt` already pulls them.
- Introducing a new compute paradigm or low-level acceleration library (multithreading, multiprocessing/multicore pools, shared memory, Numba, Cython, ctypes/cffi, C/C++/Rust/CUDA extensions, JAX, PyTorch, CuPy, Dask, Ray) without explicit maintainer approval.
- Breaking the CPU code path in pursuit of a GPU optimization.
- Restructuring directories or changing public API names without a clear reason and migration note in the docs.
- Reformatting unrelated files in the same PR as a logic change.
