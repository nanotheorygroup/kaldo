.. _phonons-frontmatter:

.. currentmodule:: kaldo.phonons

#######
Phonons
#######

Building the Phonons class object is the intermediate step between finishing your ForceConstants object, and
initializing the Conductivity object. The keyword arguments given to this class help kALDo make the correct
approximations regarding the periodicity of your system and the conditions of your material when calculating the
thermal conductivity (e.g. temperature of the material).

************************
Periodicity and k-points
************************

The primary way that kALDo handles low-symmetry systems is through the grid of points to sample in reciprocal space,
adjusted through the ``kpts`` argument. The argument here should be an array or list of three natural numbers,
such as (2, 2, 2). You will need to converge the final thermal conductivity of the material against increasingly
dense k-grids to ensure the reliability of your calculation. Increasing the number of ``kpts`` along a lattice vector
is the equivalent to increasing the wavelength of a vibrational normal mode along that axis. See our
:doc:`Introduction <introduction>` section for more details.

Your choice of ``kpts`` should strive to sample each direction in reciprocal space equally by scaling the number of
points in that direction according to the magnitude of the reciprocal lattice vector. A quick way to do this is by
taking the inverse of the magnitude of the real space lattice vector. For a concrete example, imagine a cubic lattice
with lengths :math:`a_{1} < a_{2} < a_{3}`. We know our ``kpts`` should roughly follow :math:`n_{1} > n_{2} > n_{3}`.
More specifically, we want to minimize the differences of the following terms:

.. math::
    \frac{n_{1}}{a_{1}} \approx \frac{n_{2}}{a_{2}} \approx \frac{n_{1}}{a_{1}}

Which leads to us solving a series of inequalities. We will demonstrate the idea here by solving for the bounds on
:math:`n_{2}`, and then using the known relationship between the magnitudes of the lattice vectors to setup an
inequality. The result yields:

.. math::
    \frac{n_{3} \cdot a_{2}}{a_{3}} \leq n_{2} \leq \frac{n_{1} \cdot a_{2}}{a_{1}}

The example was given for a sample that's periodic in each direction, however it will be true for less symmetric
samples as well with the modification that you can ignore any direction lacking symmetry. The non-periodic direction
should be set to 1, so for amorphous samples the ``kpts`` argument should be (1,1,1). For 2D materials, set the
out-of-plane direction to 1, and for nanowires use a value greater than 1 for direction along the wire.

.. hint::
   Kaldo assumes a q-grid that goes from 0 to :math:`\frac{2\pi}{a}` and will output with that convention.

Scalar amorphous Gaussian calculations automatically use a float64 CPU
projection that reduces phase space and linewidths without retaining every
allowed triplet. Eligible calculations do not create the per-triplet sparse
cache; explicit sparse outputs remain available. On this route,
``n_workers`` controls CPU threads, with its default of 1 unchanged.

``n_workers`` therefore has two meanings: worker *processes* for per-q
(crystal) projection, and *threads* for the amorphous Gamma eigensolver and
scalar projection, which run in the calling process. ``n_workers=None`` uses
the CPUs available to this process (its affinity mask, such as a scheduler
allocation) in both cases. The threaded steps set thread limits process-wide,
so do not run two kALDo calculations concurrently in one Python process.
Because eigensolver rounding depends on the thread count, results at
different ``n_workers`` agree to roundoff rather than bitwise. The same
script run again with the same ``n_workers``, LAPACK backend (environment
variable ``KALDO_GAMMA_LAPACK``) and memory allocation repeats bitwise.
See :doc:`Amorphous third-order projection <amorphous_third_order>` for
eligibility, cache behavior, memory limits, reproducibility, and benchmarks,
and :doc:`Amorphous Gamma eigensystem <amorphous_eigensystem>` for the
eigensolver.

***************************************
Polar crystals and non-analytic effects
***************************************

``is_nac`` is an explicit three-state control. Its default, ``None``, selects
automatic behavior: kALDo uses the harmonic non-analytic correction when the
loaded structure has both ``atoms.info['dielectric']`` and nonzero Born
effective charges in ``atoms.arrays['charges']``. ``is_nac=True`` requires
that complete polar input, while ``is_nac=False`` deliberately disables the
correction for debugging or comparison with a short-range theoretical model.

For example, the following evaluates the NAC-off spectrum of a polar input:

.. code-block:: python

   phonons_without_nac = Phonons(
       forceconstants=forceconstants,
       kpts=(5, 5, 5),
       is_nac=False,
       storage="memory",
   )

The force-constant provenance determines the numerical convention. Total
finite-supercell IFCs use the VASP/phonopy Gonze construction: kALDo removes the
long-range dipole term on the commensurate q mesh and restores the matching
term after short-range interpolation. A polar QE ``espresso.ifc2`` file is
different because q2r has already removed its rigid-ion term. The QE loader
preserves that fact and kALDo restores QE's matching term without performing a
second subtraction. The input provenance selects the path; the two
conventions are not user-selectable methods or interchangeable fallbacks.

The default real-space handling is source aware. Compact IFC tensors from
VASP, ShengBTE, numpy, and similar inputs store one representative of each
periodic supercell class, and those blocks are partitioned over the
pair-dependent Wigner--Seitz shortest images. Formats such as TDEP can record
actual lattice translations for individual IFC terms, which are retained
directly. Every QE q2r harmonic body uses the header geometry and
pair-dependent Wigner--Seitz reconstruction validated against ``matdyn.x``,
whether or not the optional polar metadata is present; for a polar q2r file,
those same weights keep the short-range body consistent with QE's long-range
restoration. QE d3q IFC3 files retain d3q's native direct-periodic
third-order gauge. The default ``ifc_interpolation="auto"`` preserves these
source-aware choices. ``"wigner-seitz"`` explicitly folds translations by
periodic class and applies pair-dependent shortest images, while
``"periodic"`` selects the historical direct-periodic diagnostic.

See :doc:`Choosing IFC interpolation <ifc_interpolation>` for user-facing
guidance, examples, source-specific behavior, and migration from
``is_unfolding``.

A periodically repeated amorphous simulation cell follows the same geometry
without assuming any space-group symmetry: the entire disordered cell is the
reference cell and atom pairs crossing its boundary receive their nearest
periodic images. Slabs, wires, and isolated clusters keep the historical
periodic translation model; kALDo does not invent images through a
nonperiodic direction.

The optional
``nac_bvk_supercell_matrix`` identifies the Born--von Karman cell that defines
the force constants when it cannot be inferred as
``diag(forceconstants.second.supercell)``. It is not a remeshing request and
should normally be omitted. A different matrix is rejected for QE q2r data.
At exact Gamma the non-analytic term depends on the approach direction.
``nac_q_direction=(h, k, l)`` (reduced reciprocal coordinates, default
``(1, 0, 0)``) sets it, on ``HarmonicWithQ`` for a single point and on
``Phonons`` for every Gamma point of the grid.

See :doc:`Non-analytic corrections for polar crystals
<non_analytic_corrections>` for the physical model, supported input
conventions, examples, validation, and limitations.

***************
Classical Limit
***************

Probably the second most important setting is the ``is_classic`` argument. By defaut, kALDo uses the Bose-Einstein
distribution to describe the phonon population at a given temperature which assumes quantized energy.
The :doc:`Introduction <introduction>` section will provide more details, however because of this population choice the heat capacity
also becomes affected. Close to, or above the Debye Temperature you should switch the ``is_classic`` Boolean to True which
changes the calculation of mode population to the classical limit as described in the theory section. In general, the
heat capacities and scattering will both increase, shortening the lifetimes and increasing the energy per mode

***********************************
General vs. Case-Specific Arguments
***********************************

This section is intended to clarify which arguments need to be set for all users, and which should be used in
more specific situations. If you are a beginner to intermediate user, avoid the case-specific arguemnts. Advanced users
can read more on the details of each case-specific argument in :ref:`the phonons api <phonons-api>` section, and in some
cases the :doc:`Introduction <introduction>` section.

.. list-table:: General Arguments
   :align: center
   :widths: auto

   * - ForceConstants
     - Temperature
     - is_classic
     - folder
   * - kpts
     - broadening_shape
     - third_bandwidth
     - storage

.. list-table:: Case-Specific Arguments
   :align: center
   :widths: auto

   * - min_frequency
     - max_frequency
     - is_symmetrizing_frequency
     - is_antisymmetrizing_velocity
   * - is_balanced
     - ifc_interpolation
     - is_nac
     - is_nw
   * - g_factor
     - include_isotopes
     - iso_speed_up
     - broadening_kernel
   * - smearing_prefactor
     - n_workers
     - projection_output_dir
     - use_q_symmetry
   * - nac_bvk_supercell_matrix
     - broadening_cutoff
     -
     -

.. _phonons-api:

*************
API Reference
*************

.. rubric:: Methods

.. autosummary::
   :nosignatures:
   :template: minimal_module.rst

   Phonons.pdos

.. rubric:: Attributes

.. autosummary::
  :nosignatures:
  :template: minimal_module.rst

   Phonons.physical_mode
   Phonons.participation_ratio
   Phonons.bandwidth
   Phonons.isotopic_bandwidth
   Phonons.anharmonic_bandwidth
   Phonons.frequency
   Phonons.omega
   Phonons.velocity
   Phonons.heat_capacity
   Phonons.heat_capacity_2d
   Phonons.population
   Phonons.phase_space
   Phonons.eigenvalues
   Phonons.eigenvectors

.. autoclass:: Phonons
   :members:


   
