# Choosing IFC interpolation

Interatomic force constants (IFCs) describe interactions between atoms in
periodic copies of a simulation cell. To calculate a phonon at an arbitrary q
point, kALDo must decide which periodic copy represents each interaction and
which Fourier phase belongs to it. The `ifc_interpolation` option controls that
choice.

## The short answer

For normal calculations, use the default:

```python
from kaldo.phonons import Phonons

phonons = Phonons(
    forceconstants=forceconstants,
    kpts=(9, 9, 9),
    # ifc_interpolation="auto",  # This is the default.
    storage="numpy",
)
```

`"auto"` uses information recorded by the force-constant loader to select the
representation appropriate for each input. This is the recommended setting for
crystalline and periodically repeated amorphous systems.

Only change the option when reproducing a specific interpolation convention or
diagnosing a difference from an older calculation.

## Available options

<table>
  <thead>
    <tr>
      <th>Value</th>
      <th>What kALDo does</th>
      <th>When to use it</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>"auto"</code></td>
      <td>Uses the representation associated with the loaded IFC source.</td>
      <td>All normal calculations. This is the default and recommended choice.</td>
    </tr>
    <tr>
      <td><code>"wigner-seitz"</code></td>
      <td>Assigns each compact IFC block to the shortest periodic image of its specific atom pair. Geometrically tied images share the block.</td>
      <td>Controlled comparisons or an explicit compact-IFC calculation.</td>
    </tr>
    <tr>
      <td><code>"periodic"</code></td>
      <td>Uses the translation stored inside the finite supercell instead of choosing the shortest image for each atom pair, matching kALDo's historical interpolation.</td>
      <td>Developer diagnostics and comparison with legacy NAC-off results. It is not recommended for production calculations.</td>
    </tr>
  </tbody>
</table>

`ifc_interpolation` refers to the interpolation of real-space force constants.
It does not unfold a phonon band structure.

## Why `"auto"` is source aware

Different file formats do not store the translation axes of their IFC tensors
in the same way. Applying one interpolation rule to every source can move,
merge, or discard interactions. The loaders therefore retain enough
provenance for `"auto"` to make the following choices.

### Compact periodic IFCs

NumPy, ESKM/LAMMPS, hiphive, GPUMD, and VASP/phonopy-style inputs normally
store one representative of each periodic supercell class. kALDo uses
pair-dependent Wigner--Seitz images for these inputs. The image is chosen from
the complete cell geometry and the positions of the two interacting atoms,
which is important for skew and low-symmetry cells.

### Quantum Espresso q2r IFC2

A Quantum Espresso (QE) q2r harmonic file uses its header geometry to build
the pair-dependent Wigner--Seitz representation. This applies whether or not
the file contains the dielectric tensor and Born charges needed for a
non-analytic correction (NAC).

### Files with explicit translations

TDEP and ShengBTE `FORCE_CONSTANTS_3RD` can store the actual lattice
translation of each interaction. `"auto"` preserves those translations rather
than folding them into a compact supercell representation.

### QE d3q IFC3

QE d3q third-order IFCs retain their validated native direct-periodic
convention. It is normal for the second- and third-order IFCs in one workflow
to resolve to different representations when they come from different
sources.

## Wigner--Seitz in this context

Here, Wigner--Seitz means a shortest-image construction in real space. For
each nonzero IFC block, kALDo finds the periodic copy that gives the shortest
Cartesian separation for that atom pair. If symmetry produces several equally
short images, kALDo distributes the block evenly among them.

This makes the result independent of an arbitrary choice of unit-cell origin. Moving a crystal rigidly and wrapping its atoms back into the cell changes how interactions are labelled, but it must not change frequencies, subspace-summed linewidths, or thermal conductivity. Per-mode velocities and individual linewidths inside a degenerate subspace depend on the eigenvector basis the solver returns and are compared only through basis-invariant quantities.

This use of Wigner--Seitz is unrelated to the Wigner transport equation or to
the coherence contribution to thermal conductivity.

## Polar materials and NAC

For a polar calculation, leave `ifc_interpolation="auto"`. kALDo then uses the
Wigner--Seitz representation needed to combine the interpolated short-range
IFCs with the long-range dipole term.

The `"periodic"` mode deliberately uses the historical direct-periodic
representation and cannot be combined consistently with active NAC. kALDo
rejects that combination. A developer who intentionally wants the legacy
short-range diagnostic must also set `is_nac=False`:

```python
legacy_diagnostic = Phonons(
    forceconstants=forceconstants,
    kpts=(9, 9, 9),
    ifc_interpolation="periodic",
    is_nac=False,
    storage="numpy",
)
```

For the underlying polar-phonon conventions, see
[Non-analytic corrections for polar crystals](https://github.com/nanotheorygroup/kaldo/blob/main/docs/docsource/non_analytic_corrections.md).

## Periodicity requirements

Pair-dependent Wigner--Seitz interpolation currently requires periodic
boundary conditions in all three directions.

- Three-dimensional crystals are supported.
- A periodically repeated amorphous bulk cell is supported. The entire
  disordered cell is the reference cell, and boundary-crossing pairs receive
  their nearest periodic images without assuming crystal symmetry.
- True slabs, nanowires, and isolated clusters are not yet supported by the
  Wigner--Seitz interpolation kernel. An explicit
  `ifc_interpolation="wigner-seitz"` request therefore raises an error.

For compatibility with earlier kALDo releases, `ifc_interpolation="auto"` keeps running on systems that are not periodic in all three directions. Literal file translations are preserved for both the second and the third order. Unhinted compact IFCs fall back to the historical periodic representation, and kALDo logs that fallback once per source. Wigner--Seitz source hints (such as QE q2r), explicit `ifc_interpolation="wigner-seitz"`, and active NAC require full three-dimensional periodicity and raise an error otherwise. The fallback lets existing workflows run, but it is not a validated shortest-image treatment for slabs, wires, or isolated systems. Treat transport derivatives from such models with care.

The `is_nw=True` option changes the Gamma-point acoustic-mode mask; it does not
provide axis-only IFC interpolation for a nanowire.

## Relation to `is_unfolding` and earlier releases

The `is_unfolding` argument remains available as a backward-compatible alias.

- `is_unfolding=True` selects `ifc_interpolation="wigner-seitz"`, also when combined with `ifc_interpolation="auto"`.
- `is_unfolding=False` leaves the choice to `ifc_interpolation`.
- `is_unfolding=True` together with `ifc_interpolation="periodic"` is contradictory and raises a `ValueError`.

The kALDo 2.3.0 documentation already listed `ifc_interpolation`, but the 2.3.0 `Phonons` constructor silently ignored it and used the mode selected by `is_unfolding` (the default when `is_unfolding=False`). Scripts that passed `ifc_interpolation` to `Phonons` now honor the requested mode.

## Interpreting changed results

The corrected interpolation can change off-mesh dispersions, group
velocities, three-phonon matrix elements, scattering rates, and thermal
conductivity. Frequencies sampled on the force-constant supercell's
commensurate q mesh may remain unchanged because periodically equivalent
images have the same phase on that mesh. Unchanged commensurate frequencies
therefore do not prove that derivatives or transport quantities used the same
real-space geometry.

On-disk storage paths use clean, human-readable physical settings (such as
`/periodic` or `/wigner_seitz` when an explicit override is requested). When
switching force-constant inputs, atomic masses, or upgrading from older
releases across an interpolation fix, use a fresh `folder` (and fresh
`projection_output_dir` if set) so stale caches are not reused.

## Troubleshooting

### A warning says explicit translations are being folded

The input file stores literal lattice translations, but an explicit override
requested a compact representation. Prefer `"auto"` unless that conversion is
the purpose of the calculation.

### `"periodic"` is rejected for a polar input

NAC is active. Use the default `"auto"` for the physical polar calculation.
Use `is_nac=False` only when deliberately constructing a legacy short-range
comparison.

### Wigner--Seitz interpolation rejects the boundary conditions

Wigner--Seitz interpolation was explicitly requested for a structure that is
not periodic in all three directions. This interpolation is currently
supported only for fully periodic systems.

With `"auto"` on slabs, wires, and isolated systems, kALDo preserves literal file translations and native gauge hints and moves only unhinted compact IFCs to the historical periodic representation, with a one-time warning. That compatibility path is not a validated shortest-image treatment for partially periodic or nonperiodic geometries. Use a fully periodic model when Wigner--Seitz interpolation is required, and assess other geometries according to the assumptions of your calculation.
