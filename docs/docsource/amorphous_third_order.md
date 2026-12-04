# Amorphous third-order projection

For a single-cell amorphous calculation at Gamma, `Phonons.phase_space` and
`Phonons.anharmonic_bandwidth` are reduced during projection, without
building the per-triplet sparse tensor that `sparse_phase` and
`sparse_potential` return. The streaming projector uses float64 throughout
and assumes no permutation symmetry and no IFC thresholding beyond the
energy window. It selects the same triplets as the established projector;
results agree to float64 roundoff, because contraction and summation order
differ.

## When the projection is selected

The route applies to `Phonons.phase_space` and `anharmonic_bandwidth` when
`kpts=(1, 1, 1)`, the harmonic supercell contains one cell,
`broadening_shape="gauss"`, and `is_balanced=False`, at any
`broadening_cutoff`. Both quantum and classical statistics are supported. It
requires a finite, nonnegative scalar `third_bandwidth` in THz, finite sorted
frequencies, and strictly positive frequencies on physical modes. A zero width or empty physical selection
returns zeros.

The source IFC3 must be a real float64 NumPy array or zero-filled
`sparse.COO`. Eigenvectors, frequencies, and populations must use the
supported real float64 NumPy representations; eigenvectors and physical
populations must be finite. Eligibility is decided before any work. Other
broadening shapes, balanced or collision-tensor calculations, unsupported
array types, and non-float64 inputs use the established projector. Once a
request is eligible, every error is raised; none reroutes the calculation.

IFC3 containing NaN or infinite values is defective input rather than an
unsupported option: every projection route, crystal included, raises
`ValueError` before projecting it.

## Contraction, shapes, and units

For `N` atoms, `n=3*N` Cartesian modes, and `S` translations, IFC3 has shape
`(n, S*n, S*n)` or `(N, 3, S, N, 3, S, N, 3)` in eV/Angstrom cubed.
Translations are summed at Gamma into owned, chunked float64 CSR rows ordered
by the Cartesian pair `(j, i)`. The authoritative source remains unchanged.
Mass-rescaled eigenvectors have shape `(n, n)` and inverse square-root atomic
mass units. Frequencies `(1, n)` and the supplied Gaussian width are in THz;
the reducer converts them to angular frequencies in rad/ps. Populations
`(n,)` and the boolean physical mask are dimensionless.

The third Cartesian index is contracted first, in column blocks, and then
the initial modes, in blocks. Because frequencies are sorted, the final
contraction visits only the tiles that enclose each energy window, and
within each tile it applies the established selection
`abs(delta_omega) < broadening_cutoff * 2*pi*sigma` in rad/ps. The
`broadening_cutoff` default for Gaussian broadening is 2, which discards
erfc(2) = 0.47% of the Gaussian weight; a larger value adds triplets and
cost (see the `Phonons` documentation).
The reduced float64 array has shape `(n, 2)`: phase space followed by
linewidth in THz. Public scalar properties retain shape `(1, n)`.
Phase space has inverse-angular-frequency units, or ps with dimensionless
radians, and retains the package's occupation and Gaussian normalization.
Classical values include the internal inverse-hbar population scaling and
cannot be compared directly with quantum phase-space magnitudes.

## Memory and CPU workers

The private planner starts with at most 512 columns and 256 initial modes.
Its estimated scratch budget in bytes is
`min(0.25*allocation, max(128 MiB, 8*(CSR_bytes + 8*n**2), minimum_feasible_scratch))`.
Here `allocation` is physical RAM, or the job's cgroup memory limit when that
is smaller (as under SLURM or in a container); it is fixed for a node and job,
unlike free memory. `CSR_bytes` counts CSR data, indices, and row pointers,
and `minimum_feasible_scratch` is the estimate for one column and one mode
with one worker. Columns are reduced first, then mode blocks; a budget too
small for the minimum raises `MemoryError`. Block sizes do not depend on
`n_workers`: when the requested threads' scratch does not fit beside the
blocks, fewer threads run, and the log says so.
This bounds estimated projection scratch, not total process RSS. The source
IFCs remain resident, and IFC loading, CSR packing, and other retained arrays
can set the peak. No persistent CSR cache is created.

`n_workers=1` remains the default. On this route, larger values use CPU
threads, and `None` selects the CPUs available to this process (its affinity
mask when available, otherwise the CPU count). The route uses neither worker
processes nor a GPU. BLAS limits are managed through `threadpoolctl`; these
limits are process-global, so simultaneous projections in one process can
interfere with each other's thread limits.

For fixed harmonic inputs, the scalar projection is bitwise reproducible from
run to run and bitwise independent of `n_workers`: block sizes and the
reduction partition depend only on the problem and the allocation, and
partial sums are added in a fixed order. Through `Phonons`, `n_workers` also
sets the threads of the Gamma eigensolver (see the Amorphous Gamma
eigensystem page), whose LAPACK rounding varies with the thread count, so results at different `n_workers`
are not bitwise equal. Running the same script again with the same
`n_workers`, LAPACK backend (`KALDO_GAMMA_LAPACK`) and memory allocation
repeats bitwise; the eigensystem page lists what "the same script" covers. Frequencies and phase space agree to roundoff, and so
do linewidths of modes separated from their neighbours by a resolvable gap.
Eigenvectors of nearly degenerate modes are defined only up to a rotation
within their subspace, so the individual linewidths of such modes can differ
by more, while their sum over the subspace is insensitive to the rotation.

The reducer is compiled with Numba, a required dependency, on the first
eligible calculation in a process, so the first call can be slower for small
systems. If the compiled module cannot be loaded, for example because SciPy
exposes an unsupported BLAS interface, kALDo logs one warning and uses a NumPy
reducer that performs the same operation. Errors during the calculation
itself propagate. TensorFlow remains a dependency for harmonic, crystal,
explicit sparse, and tensor calculations.

## Caches

Reduced results (`_ps_and_gamma`) keep their cache folders, layout, and
`memory`, `numpy`, `hdf5`, and `formatted` storage, and they load before any
projection is attempted. An existing collision-tensor cache can still supply
its first two columns. A non-default `broadening_cutoff` adds a `bc_<value>`
component to the `Phonons` and `Conductivity` cache folders; the default
leaves folders unchanged.

Eligible scalar calculations do not populate the per-triplet
sparse cache. Explicit `sparse_phase` and `sparse_potential` requests retain
their TensorFlow sparse types, persistence formats, and loading behavior.
When no reduced result exists, an existing sparse projection at the same
width, broadening shape, cutoff, and kernel (in memory, or on disk under
any disk storage) is reweighted for the requested temperature and statistics before
streaming is considered. Because temperature is fixed per `Phonons` object,
a temperature sweep reuses the projection only through disk storage: request
`sparse_phase` once with `storage="numpy"`, `"hdf5"` or `"formatted"`, and
later objects with the same folder, width, shape, cutoff, and kernel reweight
it. Otherwise each temperature streams anew.

## Reproducing timings

Run the following from the repository root in a fresh Python process. It
uses the public scalar properties and memory storage. Harmonic setup and IFC
loading precede the timer. The cold time includes CSR packing and first-use
JIT compilation. Warm repeats explicitly remove the in-memory reduced and
sparse caches, so they measure recomputation, including repacking, rather
than cache hits. The cache attribute names used for invalidation are private.
Repeats are compared bitwise, which the reproducibility guarantee above
permits.

```python
import os
os.environ.update(CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1",
                  OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  TF_NUM_INTRAOP_THREADS="2", TF_NUM_INTEROP_THREADS="1")
import resource
import sys
import time
import numpy as np
from threadpoolctl import threadpool_limits
from kaldo.forceconstants import ForceConstants
from kaldo.phonons import Phonons

with threadpool_limits(limits=1, user_api="blas"):
    forceconstants = ForceConstants.from_folder(
        folder="kaldo/tests/data/input/amorphous-si-tersoff-32",
        format="numpy", supercell=(1, 1, 1), is_acoustic_sum=True,
    )
    phonons = Phonons(forceconstants=forceconstants, temperature=300.0,
                      kpts=(1, 1, 1), third_bandwidth=0.05 / 4.135,
                      broadening_shape="gauss", is_balanced=False,
                      is_classic=False, n_workers=1, storage="memory")
    for name in ("frequency", "physical_mode", "population", "eigenvectors"):
        getattr(phonons, name)
    timings = []
    for repeat in range(3):
        for name in ("phase_space", "anharmonic_bandwidth", "_ps_and_gamma",
                     "_sparse_phase_and_potential"):
            vars(phonons).pop("_lazy__" + name, None)
        started = time.perf_counter()
        phase = phonons.phase_space
        linewidth = phonons.anharmonic_bandwidth
        timings.append(time.perf_counter() - started)
        if repeat == 0:
            reference = (phase.copy(), linewidth.copy())
        np.testing.assert_array_equal(phase, reference[0])
        np.testing.assert_array_equal(linewidth, reference[1])
print("cold seconds:", timings[0], "warm median seconds:", np.median(timings[1:]))
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
print("process peak MiB:", peak / (1024**2 if sys.platform == "darwin" else 1024))
```

`resource` reports a process-lifetime peak on Linux/macOS, including imports
and IFC loading. For the 216-atom fixture, use
`folder="kaldo/tests/si-amorphous"` and `format="eskm"`; select classical
statistics with `is_classic=True`. Keep CPU affinity and worker/thread counts
fixed when comparing revisions.

### Representative timings

Measured with the script above on a 32-core (64-thread) x86-64 workstation
shared with other jobs, CPU only, BLAS one thread, quantum statistics at
300 K, Gaussian width `0.05/4.135` THz. Each value is the range of two fresh
processes. "Established" times one cold call of the per-triplet projector
followed by its reduction, at `n_workers=1`. Process peaks were about 0.8 GiB
for 32 atoms and 1.0 GiB for 216 atoms on every route.

<table>
  <thead><tr><th>Atoms (modes)</th><th>n_workers</th><th>Cold seconds</th><th>Warm seconds</th><th>Established seconds</th></tr></thead>
  <tbody>
    <tr><td>32 (96)</td><td>1</td><td>1.44–1.45</td><td>0.026–0.028</td><td>0.86–1.03</td></tr>
    <tr><td>216 (648)</td><td>1</td><td>4.8–5.4</td><td>3.5–3.9</td><td>24–29</td></tr>
    <tr><td>216 (648)</td><td>8</td><td>3.4–3.8</td><td>2.1–2.5</td><td>not measured</td></tr>
  </tbody>
</table>

The cold 32-atom time is dominated by JIT compilation. Absolute times depend
on the machine and its load; compare revisions on the same machine with
interleaved runs.

At production size, on the same workstation, a 1920-atom amorphous carbon
cell (5760 modes, IFCs from finite differences of a machine-learned
potential) with `n_workers=32` and width `0.5/4.136` THz at 300 K took
456–460 s for the cold projection (CSR packing and JIT included; one run per
statistic). The projection stage raised the
resident set from 24.0 GiB to a peak of 52.9 GiB. The process peak, 83.6 GiB,
was set by loading the compressed IFC3, not by the projection. QHGK
conductivity from the resulting linewidths equalled an earlier production
run's to the stored float32 precision.
