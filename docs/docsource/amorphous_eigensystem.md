# Amorphous Gamma eigensystem

Amorphous calculations (`kpts=(1, 1, 1)` and a one-cell harmonic supercell)
diagonalize a single real dynamical matrix at Gamma. kALDo assembles that
matrix once, directly in the float64 buffer that will hold the eigensystem,
and diagonalizes it in place with a multithreaded LAPACK divide-and-conquer
driver. No complex Fourier matrix, derivative kernels or TensorFlow tensor is
created on this route, and it runs on the CPU even when a GPU is available.
It needs only kALDo's required dependencies (NumPy, SciPy, Numba and
threadpoolctl); oneMKL is optional.

## When the route is selected

The route applies to `Phonons` and `HarmonicWithQ` requests with
`is_amorphous=True` at the Gamma point, without an active non-analytic
correction, with `distance_threshold=None`, and with a dense float64 NumPy
IFC2 of shape `(1, N, 3, S, N, 3)`. Other requests keep the TensorFlow route.

The dynamical matrix element for atoms `i`, `j` and Cartesian components
`a`, `b` is the Gamma sum over the `S` stored translations of
`phi[i, a, s, j, b] / sqrt(m_i m_j)`, in (rad/ps)^2. As before, only the lower
triangle in C order is read, so finite-difference IFCs that are slightly
asymmetric give the same eigenvalues as the historical solver. The returned
eigensystem keeps its `(3N+1, 3N)` float64 C-order layout: eigenvalues in the
first row and eigenvector `k` in column `k`.

## Memory

For `n = 3N` modes and `S` stored translations, the route holds, in bytes:

- **IFC2 source**, retained: `8 S n^2`. Assembly reads it in place whatever
  its memory layout (C or Fortran order, or strided) and makes no copy.
- **Output eigensystem**: `8 n (n + 1)`, the `(n+1, n)` array that is
  returned. The matrix is assembled directly into it, so assembly needs only
  `O(n)` further memory.
- **Solver workspace**, released after the solve: `16 n^2` for divide and
  conquer (`dsyevd`), or `8 n^2` for MRRR (`dsyevr`), which keeps its
  eigenvectors in a separate array and is slower; both add `O(n)`.
- **Eigenvalues only** (`frequency` before any eigenvector property): one
  `8 n^2` scratch matrix and `O(n)` workspace.

`dsyevd` is used unless its workspace, added to the eigensystem and the IFC2,
exceeds 90% of the allocation; then `dsyevr` is used. The allocation is the
node's RAM, or the job's cgroup memory limit when that is smaller (as under
SLURM or in a container). Free memory is not consulted, so the same request
on the same allocation always selects the same driver. If the selected
driver then cannot allocate its workspace, because memory is held elsewhere
in the process, a `MemoryError` reports the driver, its workspace and the
budget; the driver is not switched at run time. SciPy's 32-bit integer
`dsyevd` workspace limits it to `n <= 32766` (about 10,900 atoms); larger
SciPy requests use `dsyevr`.

## Backend and threads

SciPy's LAPACK is always available. If Intel oneMKL is installed (for example
`pip install kaldo[mkl]`, a conda `mkl` package, or an `intel-oneapi-mkl`
module on `LD_LIBRARY_PATH`), its 64-bit integer interface is loaded
privately and used instead; in our measurements it was 2 to 6 times faster
than SciPy's bundled OpenBLAS, and SciPy has not been benchmarked above
`n = 32766`, so install MKL for large systems. The environment variable
`KALDO_GAMMA_LAPACK` chooses explicitly, and is read at every solve:

- unset, empty, or `auto`: MKL when it can be loaded, otherwise SciPy;
- `scipy`: SciPy only; kALDo loads neither MKL nor its OpenMP runtime
  (`libiomp5`), though NumPy or SciPy may themselves be linked to MKL;
- `mkl`: MKL required; an `ImportError` is raised if it cannot be loaded.

Any other value raises `ValueError`. The log reports the backend, driver and
thread count of every solve.

`Phonons(n_workers=...)` sets the eigensolver threads (and the threads of the
assembly). The default `1` is serial; `None` uses the CPUs available to the
process. The previous Numba, BLAS and MKL thread settings are restored after
each solve, including after a failure.

## Reuse and disk storage

An eigensystem that is still referenced, for example by `Phonons._eigensystem`
under memory storage, is shared with later Gamma requests on the same IFC2
and masses, so frequencies, participation ratios and flux operators do not
diagonalize again. The reuse ignores `n_workers` and the backend of the later
request. The share is keyed on the IFC2 contents and the masses:
replacing `second.value` or changing the masses (`atoms.set_masses`) gives a
new solve, and also refreshes the mass-weighted matrix and the Fourier
interpolation plan used by the flux operators. Editing the IFC2 array in place is not detected; assign a new
array instead. Only a weak reference is kept, so the eigensystem is freed
with its last user. Shared arrays are borrowed: take a copy, for example
`np.array(phonons.eigenvectors)`, before modifying one.

Requesting `frequency` first performs a separate eigenvalue-only solve;
request `eigenvectors` first when both are needed. Under disk storage
(`numpy`, `hdf5`, `formatted`), computed results are written to disk rather
than kept in memory. The per-q-point results of this route (eigensystem,
frequencies, flux operators) are therefore written too, under `single_q/` in
the cache folder, at every system size: a first run diagonalizes as it would
under memory storage, and later runs on the same folder, at any temperature,
read them without diagonalizing. The folder then holds the eigensystem twice,
`8 n (n + 1)` bytes each, plus six `8 n^2` arrays for the flux operators and
dynamical-matrix derivatives and one `8 n^2` array per temperature.

## Reproducibility and eigenvector gauge

Results are reproducible at three levels.

1. **Bitwise repeatability.** Running the same script again with the same
   inputs, `n_workers`, LAPACK backend and allocation gives bitwise-identical
   eigenvalues and eigenvectors, with either backend. "The same script"
   includes the order of requests: `frequency` requested before any
   eigenvector property comes from an eigenvalue-only solve, whose
   eigenvalues differ from those of the full solve at roundoff (about
   `1e-11` (rad/ps)^2 on a 32-atom cell). It also includes other live objects:
   a shared eigensystem (below) is reused whatever the `n_workers` or backend
   of the later request. MKL can select different code paths on
   different processors; to fix its code path across machines, set
   `MKL_CBWR` (MKL's Conditional Numerical Reproducibility control, for
   example `MKL_CBWR=COMPATIBLE`, at some cost in speed) before starting
   Python.
2. **Agreement across thread counts, drivers, and backends.** Different
   `n_workers`, `dsyevd` against `dsyevr`, or SciPy against MKL round
   differently, so results agree to roundoff rather than bitwise. Every
   eigenvector is given a fixed sign: its component of largest magnitude is
   positive, the lowest index winning exact ties. The established TensorFlow
   route applies the same convention to amorphous Gamma eigenvectors. A mode
   separated from its neighbours by a gap `g` then agrees between solvers to
   about `eps * ||D|| / g`. The sign is not stable for a vector whose two
   largest components agree to roundoff.
3. **Nearly degenerate modes.** When two modes are closer than the numerical
   resolution, about `n * eps * ||D||`, the float64 matrix does not determine
   their eigenvectors: any rotation within the pair is an equally valid
   result, and different solvers return different ones. Per-mode quantities
   computed from eigenvectors, such as participation ratios, per-mode
   diffusivities and linewidths, can then differ between solvers. Quantities
   summed over the pair, such as the conductivity, do not. The exactly
   degenerate translational modes at Gamma are nonphysical and excluded.

## Limits

Time grows as `n^3` and the full eigensystem needs `3 x 8 n^2` bytes with
`dsyevd` or `2 x 8 n^2` with `dsyevr`, plus the IFC2. At 50,000 atoms
(`n = 150000`) that is 503 or 335 GiB, plus 168 GiB for a resident one-cell
IFC2, and about 14 hours with MKL on 30 cores, extrapolating a measured
25,920-atom solve (`n = 77760`, 7019 s) as `n^3`. Such runs need a
large-memory node, or a distributed solver (for example ELPA or ScaLAPACK over MPI),
which this route does not provide. Eigenvalues alone need one `8 n^2`
matrix and `O(n)` workspace.
