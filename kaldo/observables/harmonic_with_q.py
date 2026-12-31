from dataclasses import dataclass
from functools import cached_property

from kaldo.grid import TranslationSupport, WignerSeitzImages
from kaldo.observables.forceconstant import (
    require_full_pbc_for_nac,
    resolve_ifc_interpolation as _resolve_ifc_interpolation,
    validate_ifc_interpolation,
    warn_file_translation_folding,
    warn_partial_pbc_fallback,
)
from kaldo.observables.observable import Observable
from kaldo.observables.secondorder import _ifc2_source_digest
import numpy as np
from hashlib import sha256
from ase import units
from ase import Atoms
from kaldo.storable import FOLDER_NAME, lazy_property, Storable
import torch
from kaldo.helpers.logger import get_logger, log_size
from kaldo.controllers.nac import (
    normalize_bvk_supercell_matrix,
    ensure_kernel_cache,
    dynamical_matrices,
    NAC_VELOCITY_Q_LENGTH,
    NAC_VELOCITY_CUTOFF_FREQUENCY,
    NAC_VELOCITY_DIRECTIONS_CART,
    _PHONOPY_TO_KALDO_DM,
    degenerate_sets,
    _to_phonopy_dm,
    _phonopy_frequencies_from_eigenvalues,
)

# from numpy.linalg import eigh

logging = get_logger()

MIN_N_MODES_TO_STORE = 1000
DEGENERACY_TOLERANCE = 1e-6
_GPU_HARMONIC_MIN_MODES = 128


def _torch_device(n_modes):
    """Select CUDA for large harmonic matrices and CPU otherwise.

    Small crystalline dynamical matrices (for example 6x6 in silicon) are
    several times faster on CPU because GPU kernel launch overhead dominates.
    Apple MPS does not support float64/complex128, so only CUDA is used.
    """
    if n_modes >= _GPU_HARMONIC_MIN_MODES and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def signed_frequency(eigenvalues):
    """Return the frequencies in THz of dynamical-matrix eigenvalues; those of negative ones are negative."""
    return (np.abs(eigenvalues) ** 0.5 * np.sign(eigenvalues) / (np.pi * 2.0)).real


def degenerate_groups(frequencies, tolerance=DEGENERACY_TOLERANCE):
    """Partition sorted mode frequencies into degenerate index slices.

    Adjacent modes share a group when their frequency stays within
    ``tolerance * max(abs(f_anchor), abs(f), 1.0)`` of the group's first mode,
    matching the relative degeneracy scale in
    :meth:`HarmonicWithQTemp._calculate_2d_heat_capacity`.
    """
    freq = np.asarray(frequencies, dtype=np.float64).reshape(-1)
    n_modes = freq.size
    if n_modes == 0:
        return []
    groups = []
    start = 0
    anchor = freq[0]
    for i in range(1, n_modes):
        scale = max(abs(anchor), abs(freq[i]), 1.0)
        if abs(freq[i] - anchor) > tolerance * scale:
            groups.append(slice(start, i))
            start = i
            anchor = freq[i]
    groups.append(slice(start, n_modes))
    return groups
# DM conversion: 1 Ry/bohr²/amu in (rad/ps)² = (Ry_to_eV/Å²) × eV_to_10Jmol
# = (units.Ry/units.Bohr²) × (units.mol/(10*units.J))
# Used to convert kALDo-unit DM to phonopy-unit DM for cross-validation.


# The shared source-aware resolution lives in
# kaldo.observables.forceconstant.resolve_ifc_interpolation; keep a thin
# wrapper here so 2.3.0 keyword calls using ``second=...`` continue to work.
_validate_ifc_interpolation = validate_ifc_interpolation


def resolve_ifc_interpolation(second, requested_mode):
    """Resolve source-aware ``auto`` for an ordinary (NAC-off) IFC2 body."""
    return _resolve_ifc_interpolation(second, requested_mode)


def _geometry_digest(atoms):
    """Content digest of the live positions and cell for plan-cache identity."""
    digest = sha256()
    digest.update(np.ascontiguousarray(atoms.positions, dtype=float).tobytes())
    digest.update(np.ascontiguousarray(np.asarray(atoms.cell), dtype=float).tobytes())
    return digest.hexdigest()[:16]


@dataclass(frozen=True)
class _HarmonicIFCInterpolation:
    """Immutable Fourier plan for one second-order IFC representation.

    ``values`` follows ``(i, alpha, translation, j, beta)``.  A direct plan
    has one phase per stored translation.  A Wigner--Seitz plan partitions
    each periodic IFC block over every tied shortest image of the *atom pair*.
    The Fourier phase stays in kALDo's integer-translation gauge.  Pair-aware
    Wigner--Seitz plans differentiate the complete Cartesian pair vector
    ``R + r_j - r_i``.  A periodic plan whose source declares the native periodic
    gauge (``ifc_interpolation_hint == 'periodic'``) differentiates the stored
    translation ``R`` only; every other periodic plan keeps the historical
    pair-aware displacement ``R + r_j - r_i``.
    """

    values: np.ndarray
    support: TranslationSupport
    positions: np.ndarray
    cell: np.ndarray
    resolved_mode: str
    images: WignerSeitzImages | None = None
    include_pair_displacement: bool = True
    folded_file_translations: bool = False

    @classmethod
    def build(cls, second, requested_mode, resolved=None):
        """Resolve provenance, fold only on request, and prepare pair images."""
        support = second.translation_support
        if resolved is None:
            resolved = resolve_ifc_interpolation(second, requested_mode)
        pbc = tuple(bool(p) for p in second.atoms.pbc)
        if (
            requested_mode == "auto"
            and resolved == "periodic"
            and not all(pbc)
            and getattr(second, "ifc_interpolation_hint", None) is None
        ):
            warn_partial_pbc_fallback(second, pbc, "Unhinted harmonic")
        values = np.asarray(second.dynmat)[0]
        if values.shape[2] != support.size:
            raise ValueError(
                "second-order IFC translation axis does not match its "
                f"TranslationSupport: {values.shape[2]} != {support.size}"
            )

        folded_changed = False
        if resolved in ("periodic", "wigner-seitz"):
            # Explicit periodic/WS choices intentionally forget any literal
            # file translation and first form one tensor per periodic class.
            folded = np.zeros(
                (
                    values.shape[0],
                    values.shape[1],
                    support.supercell.size,
                    values.shape[3],
                    values.shape[4],
                ),
                dtype=values.dtype,
            )
            for source_id, class_id in enumerate(support.class_ids):
                folded[:, :, class_id, :, :] += values[:, :, source_id, :, :]
            periodic_support = TranslationSupport.periodic(
                support.supercell, order=support.supercell.order
            )
            # Compare literal translations against their class representatives:
            # folding can change the Fourier phases even when the support size
            # equals the supercell size (for example 0, +-2 -> 0, +-1).
            folded_changed = bool(
                support.provenance == "file"
                and not np.array_equal(
                    support.translations,
                    periodic_support.translations[support.class_ids],
                )
            )
            if folded_changed and requested_mode != "auto":
                warn_file_translation_folding(second, requested_mode, "harmonic")
            support = periodic_support
            values = folded

        positions = np.array(second.atoms.positions, dtype=float, copy=True)
        cell = np.array(second.atoms.cell, dtype=float, copy=True)
        images = (
            WignerSeitzImages.build(support, positions, cell, pbc=second.atoms.pbc)
            if resolved == "wigner-seitz"
            else None
        )
        # Translation-only derivative phases apply only when the source itself
        # declares the native periodic gauge (hint == 'periodic'). Other
        # periodic plans, including the amorphous route, keep the historical
        # pair displacement.
        include_pair_displacement = not (
            resolved == "periodic"
            and getattr(second, "ifc_interpolation_hint", None) == "periodic"
        )
        return cls(
            values,
            support,
            positions,
            cell,
            resolved,
            images,
            include_pair_displacement,
            folded_changed,
        )

    @cached_property
    def _assembly(self):
        """Flattened per-image assembly arrays, resolved once per plan.

        One row per (stored translation, atom pair, tied image) with a
        nonzero IFC block, ordered translation-major then pair-lexicographic
        then image-lexicographic: the accumulation order of the equivalent
        triple loop, so the scatter assembly in :meth:`matrices` reproduces
        it bit for bit.
        """
        nonzero = np.any(self.values != 0, axis=(1, 4)).transpose(1, 0, 2)
        source_ids, atom_is, atom_js = np.nonzero(nonzero)
        blocks = self.values[atom_is, :, source_ids, atom_js, :]
        if self.images is None:
            translations = self.support.translations[source_ids]
            fractional_positions = self.positions @ np.linalg.inv(self.cell)
            pair_offsets = (
                fractional_positions[atom_js] - fractional_positions[atom_is]
                if self.include_pair_displacement
                else 0.0
            )
            displacements = (translations + pair_offsets) @ self.cell
            weights = np.ones(len(source_ids))
        else:
            image_ids, translations, displacements, weights = self.images.image_table(
                source_ids, atom_is, atom_js
            )
            atom_is = atom_is[image_ids]
            atom_js = atom_js[image_ids]
            blocks = blocks[image_ids]
        return atom_is, atom_js, blocks, translations, displacements, weights

    def matrices(self, q_point, distance_threshold=None):
        """Return the dynamical matrix and its three Cartesian phase kernels.

        The derivative kernels omit the explicit factor ``i``.  kALDo's flux
        projection consumes their imaginary parts, so storing ``-d`` here is
        equivalent to evaluating the real part of ``i*d*D(q)`` in the existing
        velocity convention.
        """
        q_point = np.asarray(q_point, dtype=float)
        n_atoms = len(self.positions)
        atom_is, atom_js, blocks, translations, displacements, weights = self._rows_within(distance_threshold)
        phases = np.exp(2j * np.pi * (translations @ q_point))
        contributions = (weights * phases)[:, None, None] * blocks
        # Unbuffered scatter adds apply strictly in row order, keeping the
        # loop's per-element accumulation sequence.
        dynamical = np.zeros((n_atoms, n_atoms, 3, 3), dtype=np.complex128)
        np.add.at(dynamical, (atom_is, atom_js), contributions)
        derivatives = np.zeros((3, n_atoms, n_atoms, 3, 3), dtype=np.complex128)
        for direction in range(3):
            np.subtract.at(
                derivatives[direction],
                (atom_is, atom_js),
                displacements[:, direction][:, None, None] * contributions,
            )
        n_modes = 3 * n_atoms
        return (
            dynamical.transpose(0, 2, 1, 3).reshape(n_modes, n_modes),
            derivatives.transpose(0, 1, 3, 2, 4).reshape(3, n_modes, n_modes),
        )

    def gamma_matrix(self, distance_threshold=None):
        """Return the real dynamical matrix at Gamma, equal to that of :meth:`matrices`, without the derivatives."""
        atom_is, atom_js, blocks, _, _, weights = self._rows_within(distance_threshold)
        n_atoms = len(self.positions)
        dynamical = np.zeros((n_atoms, n_atoms, 3, 3), dtype=np.float64)
        np.add.at(dynamical, (atom_is, atom_js), weights[:, None, None] * blocks)
        return dynamical.transpose(0, 2, 1, 3).reshape(3 * n_atoms, 3 * n_atoms)

    def gamma_derivatives(self, distance_threshold=None):
        """Return the entries of the real derivatives along x, y and z at Gamma, those of :meth:`matrices`.

        Returns
        -------
        rows, columns, values : arrays (n_entries,), (n_entries,), (n_entries, 3)
            Entries of the same place, from several images of an atom, are to be summed.
        """
        atom_is, atom_js, blocks, _, displacements, weights = self._rows_within(distance_threshold)
        rows, columns = np.broadcast_arrays(
            3 * atom_is[:, None, None] + np.arange(3)[:, None], 3 * atom_js[:, None, None] + np.arange(3))
        values = -(displacements * weights[:, None])[:, None, None, :] * np.asarray(blocks)[..., None]
        return rows.reshape(-1), columns.reshape(-1), values.reshape(-1, 3)

    def _rows_within(self, distance_threshold):
        """Return the rows of ``_assembly`` with atoms closer than ``distance_threshold``, or all."""
        if distance_threshold is None:
            return self._assembly
        kept = np.linalg.norm(self._assembly[4], axis=1) < distance_threshold
        return tuple(rows[kept] for rows in self._assembly)

    def real_space_moments(self, distance_threshold=None):
        """Return first and second Cartesian moments of the ordinary IFCs.

        The moments use exactly the same pair-specific shortest images and
        tie weights as the Fourier interpolation.  With
        ``d = r_i - (R + r_j)`` they are ``sum(d_x D)`` and
        ``-sum(d_x d_y D)``, matching the long-wavelength expansion consumed
        by :meth:`ForceConstants.elastic_prop`. Unlike :meth:`matrices`, the
        moments always differentiate the full pair vector, matching the
        historical elastic expansion.
        """
        n_atoms = len(self.positions)
        first = np.zeros((n_atoms, 3, n_atoms, 3, 3), dtype=np.complex128)
        second = np.zeros((n_atoms, 3, n_atoms, 3, 3, 3), dtype=np.complex128)
        fractional_positions = self.positions @ np.linalg.inv(self.cell)

        for source_id, source_translation in enumerate(self.support.translations):
            for atom_i in range(n_atoms):
                for atom_j in range(n_atoms):
                    block = self.values[atom_i, :, source_id, atom_j, :]
                    if not np.any(block):
                        continue
                    if self.images is None:
                        displacements = (
                            source_translation
                            + fractional_positions[atom_j]
                            - fractional_positions[atom_i]
                        )[np.newaxis, :] @ self.cell
                        weights = np.ones(1)
                    else:
                        _, displacements, weights = self.images.image(
                            source_id, atom_i, atom_j
                        )
                    for displacement, weight in zip(displacements, weights):
                        if (
                            distance_threshold is not None
                            and np.linalg.norm(displacement) >= distance_threshold
                        ):
                            continue
                        distance = -displacement
                        weighted_block = weight * block
                        first[atom_i, :, atom_j, :, :] += np.einsum(
                            "ab,x->abx", weighted_block, distance
                        )
                        second[atom_i, :, atom_j, :, :, :] -= np.einsum(
                            "ab,x,y->abxy", weighted_block, distance, distance
                        )
        return first, second


def _resolve_nac_activation(atoms, requested):
    """Resolve ``None``/``False``/``True`` to an active NAC boolean.

    ``None`` is the normal automatic mode: complete dielectric and nonzero
    Born-charge data activate NAC, while an entirely absent polar block does
    not. ``False`` deliberately bypasses even incomplete polar metadata for
    NAC-off diagnostics. ``True`` requires a complete, nonzero polar block so
    an explicit request cannot silently evaluate the ordinary IFC path.
    """
    if requested is not None:
        if not isinstance(requested, (bool, np.bool_)):
            raise TypeError(
                "is_nac must be True, False, or None for automatic detection"
            )
        # np.bool_(False) is not the singleton False, so normalize before any
        # identity comparison.
        requested = bool(requested)
    if requested is False:
        return False

    has_dielectric = "dielectric" in atoms.info
    charges = atoms.get_array("charges") if "charges" in atoms.arrays else None
    # Born effective charges are (n_atoms, 3, 3) tensors. A plain per-atom
    # charge column (shape (n_atoms,), the LAMMPS/extxyz convention) is not
    # polar metadata: it must neither activate NAC nor be mistaken for an
    # incomplete polar block.
    has_charges = (
        charges is not None and charges.ndim == 3 and charges.shape[-2:] == (3, 3)
    )
    has_nonzero_charges = bool(
        has_charges and charges.size and np.max(np.abs(charges)) > 1.0e-8
    )

    if requested is True and not (has_dielectric and has_nonzero_charges):
        problems = []
        if not has_dielectric:
            problems.append("atoms.info['dielectric'] is missing")
        if not has_charges:
            if charges is not None:
                problems.append(
                    f"atoms.arrays['charges'] has shape {charges.shape} but "
                    "Born effective charges must have shape (n_atoms, 3, 3)"
                )
            else:
                problems.append("atoms.arrays['charges'] is missing")
        elif not has_nonzero_charges:
            problems.append("atoms.arrays['charges'] contains no nonzero Born charges")
        problem_summary = " and ".join(problems)
        raise ValueError(
            f"is_nac=True was requested, but {problem_summary}. "
            "NAC requires a dielectric tensor and nonzero Born effective "
            "charges. Provide both polar-response tensors, use is_nac=None "
            "for automatic detection, or use is_nac=False to disable NAC."
        )

    if has_dielectric != has_charges:
        if not has_dielectric:
            missing = "atoms.info['dielectric'] is missing"
        elif charges is not None:
            missing = (
                f"atoms.arrays['charges'] has shape {charges.shape} but Born "
                "effective charges must have shape (n_atoms, 3, 3)"
            )
        else:
            missing = "atoms.arrays['charges'] is missing"
        raise ValueError(
            f"{missing}: the non-analytic correction needs both "
            "a dielectric tensor and Born effective charges. Pass "
            "is_nac=False to compute without NAC."
        )
    return bool(has_dielectric and has_nonzero_charges)


class HarmonicWithQ(Observable, Storable):
    """Harmonic observable at one q point, including provenance-aware NAC."""

    # Define storage formats for harmonic properties
    _store_formats = {
        'frequency': 'formatted',
        'velocity': 'formatted',
        'participation_ratio': 'formatted',
        '_dynmat_derivatives_x': 'numpy',
        '_dynmat_derivatives_y': 'numpy', 
        '_dynmat_derivatives_z': 'numpy',
        '_dynmat_fourier': 'numpy',
        '_eigensystem': 'numpy',
        '_sij_x': 'numpy',
        '_sij_y': 'numpy',
        '_sij_z': 'numpy'
    }

    def __init__(
        self,
        q_point,
        second,
        distance_threshold=None,
        storage="numpy",
        folder=FOLDER_NAME,
        is_nw=False,
        is_unfolding=False,
        ifc_interpolation="auto",
        is_amorphous=False,
        is_nac=None,
        nac_bvk_supercell_matrix=None,
        nac_q_direction=(1, 0, 0),
        *kargs,
        **kwargs,
    ):
        """Initialize a q-point calculation and its optional polar correction.

        ``is_nac=None`` (the default) activates NAC when ``second.atoms`` has a
        dielectric tensor and nonzero Born effective charges. ``False``
        explicitly returns the NAC-off harmonic model for diagnostics, while
        ``True`` requires complete polar metadata. Input provenance selects
        either the generic total-IFC Gonze convention or the native QE q2r
        convention; it is not a user-selectable method.

        ``ifc_interpolation='auto'`` uses Wigner--Seitz interpolation for
        compact periodic IFC tensors and retains literal translations from
        formats that provide them. All QE q2r input uses its header-driven,
        pair-specific Wigner--Seitz representation; a periodic q2r route is
        available only as an explicit diagnostic. ``'wigner-seitz'`` and
        ``'periodic'`` are explicit overrides. Active NAC requires
        Wigner--Seitz interpolation; use ``is_nac=False`` with ``'periodic'``
        for a legacy diagnostic.

        ``nac_q_direction`` is a reduced reciprocal direction used only for
        the directional Gamma limit. ``nac_bvk_supercell_matrix`` identifies
        the force-constant BvK grid; it is not a request to remesh IFCs.
        """
        super().__init__(folder=folder, *kargs, **kwargs)
        # Input arguments
        self.q_point = q_point
        self.atoms = second.atoms
        self.n_modes = self.atoms.positions.shape[0] * 3
        self.supercell = second.supercell
        self.second = second
        self.distance_threshold = distance_threshold
        self.physical_mode = np.ones((1, self.n_modes), dtype=bool)
        # Arguments for specific physical assumptions
        self.is_amorphous = is_amorphous
        # Validate the requested mode first: a bogus string is an error even
        # when is_unfolding would override it.
        ifc_interpolation = _validate_ifc_interpolation(ifc_interpolation)
        if bool(is_unfolding):
            if ifc_interpolation == "periodic":
                raise ValueError(
                    "is_unfolding=True requests Wigner-Seitz interpolation and "
                    "contradicts ifc_interpolation='periodic'; pass only one "
                    "of them."
                )
            ifc_interpolation = "wigner-seitz"
        self.is_unfolding = bool(is_unfolding)
        self.ifc_interpolation = ifc_interpolation
        self.is_nac = _resolve_nac_activation(self.atoms, is_nac)
        self._nac_requested = None if is_nac is None else bool(is_nac)
        if self.is_nac and self.ifc_interpolation == "periodic":
            raise ValueError(
                "ifc_interpolation='periodic' is incompatible with active NAC: "
                "the polar short-range reconstruction and long-range restoration "
                "require matching Wigner-Seitz weights. Use "
                "ifc_interpolation='auto' (recommended), 'wigner-seitz', or set "
                "is_nac=False for a periodic-path diagnostic."
            )
        if self.is_nac:
            self.ifc_interpolation_resolved = "wigner-seitz"
        else:
            self.ifc_interpolation_resolved = resolve_ifc_interpolation(
                self.second, self.ifc_interpolation
            )
        self._given_frequency = None
        self._ifc_interpolation_plan = None
        self._ifc_interpolation_plan_key = None
        self._ifc_matrices = None
        self._ifc_matrices_plan = None
        self.nac_bvk_supercell_matrix = normalize_bvk_supercell_matrix(
            nac_bvk_supercell_matrix
        )
        self.nac_q_direction = np.array(nac_q_direction, dtype=float, copy=True)
        if self.is_nac and (
            self.nac_q_direction.shape != (3,)
            or not np.all(np.isfinite(self.nac_q_direction))
        ):
            raise ValueError(
                f"nac_q_direction must be a finite 3-vector, got {nac_q_direction!r}"
            )
        if self.is_nac and np.linalg.norm(self.nac_q_direction) == 0:
            raise ValueError(
                "nac_q_direction must be a nonzero direction: it replaces q at "
                "Gamma, where the non-analytic term depends on the approach "
                "direction."
            )
        if self.is_nac and self.distance_threshold is not None:
            raise ValueError(
                "distance_threshold is not applied on the non-analytic path "
                "yet; pass is_nac=False for a thresholded diagnostic."
            )
        self._nac_precomputed = None
        self._nac_runtime_cache = {}
        if self.is_nac and self._nac_precomputed is None:
            self._nac_precomputed = self.second.get_nac_precomputed(
                self._resolve_nac_bvk_supercell_matrix()
            )
        self.is_nw = is_nw
        if (q_point == [0, 0, 0]).all():
            if self.is_nw:
                self.physical_mode[0, :4] = False
            else:
                self.physical_mode[0, :3] = False
        if self.n_modes > MIN_N_MODES_TO_STORE:
            self.storage = storage
        else:
            self.storage = 'memory'

    def _resolve_live_interpolation(self):
        """Resolve the interpolation rule against the live boundary conditions."""
        pbc = tuple(bool(p) for p in self.atoms.pbc)
        if self.is_nac:
            return "wigner-seitz", pbc
        return resolve_ifc_interpolation(self.second, self.ifc_interpolation), pbc

    def _load_property(self, property_name, folder, format='formatted'):
        """Validate live periodicity constraints before reusing cached data."""
        if self.is_nac:
            require_full_pbc_for_nac(self.atoms)
        else:
            resolved, pbc = self._resolve_live_interpolation()
            if resolved == "wigner-seitz" and not all(pbc):
                raise NotImplementedError(
                    "Wigner-Seitz IFC interpolation currently requires "
                    "periodic boundary conditions in all three directions. "
                    "Partial-periodic nanowires and slabs need an "
                    "axis-restricted image search, which is not implemented."
                )
        return super()._load_property(property_name, folder, format)

    def _load_formatted_property(self, property_name, name):
        """Override formatted loading for HarmonicWithQ-specific properties"""
        if '_sij' in property_name:
            loaded = []
            for alpha in range(3):
                loaded.append(np.loadtxt(name + '_' + str(alpha) + '.dat', skiprows=1, dtype=complex))
            return np.array(loaded).transpose(1, 0)
        else:
            # Use default implementation for other properties
            return super()._load_formatted_property(property_name, name)
    
    def _save_formatted_property(self, property_name, name, data):
        """Override formatted saving for HarmonicWithQ-specific properties"""
        if '_sij' in property_name:
            fmt = '%.18e'
            for alpha in range(3):
                np.savetxt(name + '_' + str(alpha) + '.dat', data[..., alpha].flatten(), fmt=fmt, 
                          header=str(data[..., 0].shape))
        else:
            # Use default implementation for other properties
            super()._save_formatted_property(property_name, name, data)

    def _resolve_nac_bvk_supercell_matrix(self):
        """Return the explicit BvK matrix or the diagonal IFC-grid default."""
        if self.nac_bvk_supercell_matrix is not None:
            return np.array(self.nac_bvk_supercell_matrix, dtype=int, copy=True)
        supercell = np.asarray(self.second.supercell, dtype=int)
        if supercell.shape != (3,):
            raise ValueError(
                "The non-analytic correction requires second.supercell to be a diagonal 3-vector "
                "when nac_bvk_supercell_matrix is not provided."
            )
        return np.diag(supercell)

    def _calculate_nac_dynamical_matrix_for_q(
        self, q_red, _static_data=None, _mapping=None
    ):
        """Construct one full polar dynamical matrix at reduced ``q_red``."""
        return self._calculate_nac_dynamical_matrices_for_qs(
            np.array([q_red], dtype=float),
            _static_data,
            _mapping,
        )[0]

    def _calculate_nac_velocity_direction_data(
        self, direction_index, static_data, _mapping=None
    ):
        """Finite-difference the polar matrix along one Cartesian direction."""
        if direction_index not in range(4):
            raise ValueError(f"direction_index must be in 0..3, got {direction_index}")
        direction_cart = np.array(
            NAC_VELOCITY_DIRECTIONS_CART[direction_index], dtype=float, copy=True
        )
        dq_cart = (
            direction_cart / np.linalg.norm(direction_cart) * NAC_VELOCITY_Q_LENGTH
        )
        # reciprocal_lattice is inv(C) for the row-vector cell, so C maps Cartesian q back to reduced.
        dq_red = static_data["primitive_cell"] @ dq_cart / units.Bohr
        q_red = np.array(self.q_point, dtype=float, copy=True)
        dm_minus = _to_phonopy_dm(
            self._calculate_nac_dynamical_matrix_for_q(
                q_red - dq_red, static_data, _mapping
            )
        )
        dm_plus = _to_phonopy_dm(
            self._calculate_nac_dynamical_matrix_for_q(
                q_red + dq_red, static_data, _mapping
            )
        )
        delta_dm = dm_plus - dm_minus
        ddm_fd = delta_dm / (2 * NAC_VELOCITY_Q_LENGTH)
        return {"ddm_fd": ddm_fd}

    def _ensure_nac_runtime_data(self, static_data, mapping):
        """Attach only the runtime caches required by the selected convention."""
        static_data, mapping = ensure_kernel_cache(static_data, mapping)
        effective_matrix = self._resolve_nac_bvk_supercell_matrix()
        current_getter = self.second.get_nac_short_range_force_constants
        getter_identity = getattr(current_getter, "__func__", current_getter)
        fc_cache = self._nac_runtime_cache.get("fc_short")
        if fc_cache is None or fc_cache["getter_identity"] is not getter_identity:
            fc_short = current_getter(effective_matrix)
            fc_cache = {
                "getter_identity": getter_identity,
                "fc_short": fc_short,
                "fc_short_converted": fc_short * static_data["nac_conversion"],
            }
            self._nac_runtime_cache["fc_short"] = fc_cache
        static_data["fc_short"] = fc_cache["fc_short"]
        static_data["fc_short_converted"] = fc_cache["fc_short_converted"]
        return static_data, mapping

    def _nac_q_direction_carts(self, q_reds, static_data):
        """Return Cartesian q vectors and directional Gamma replacements."""
        q_reds = np.atleast_2d(np.asarray(q_reds, dtype=float))
        reciprocal_lattice = static_data["reciprocal_lattice"]
        q_carts = np.einsum("ab,qb->qa", reciprocal_lattice, q_reds, optimize=True)
        q_direction_carts = np.array(q_carts, dtype=float, copy=True)
        inactive = (
            np.linalg.norm(q_carts, axis=1) < static_data["q_direction_tolerance"]
        )
        if np.any(inactive):
            nac_direction_cart = reciprocal_lattice @ self.nac_q_direction
            q_direction_carts[inactive] = nac_direction_cart
        return q_carts, q_direction_carts

    def _calculate_nac_dynamical_matrices_for_qs(
        self,
        q_reds,
        _static_data=None,
        _mapping=None,
    ):
        """Evaluate the common NAC controller for a batch of reduced q points."""
        require_full_pbc_for_nac(self.atoms)
        static_data = (
            _static_data
            if _static_data is not None
            else self._build_nac_static_data_runtime()
        )
        mapping = (
            _mapping
            if _mapping is not None
            else self._build_nac_mapping_runtime(static_data)
        )
        static_data, mapping = self._ensure_nac_runtime_data(static_data, mapping)
        q_reds = np.atleast_2d(np.asarray(q_reds, dtype=float))
        _, q_direction_carts = self._nac_q_direction_carts(q_reds, static_data)
        dm_final = dynamical_matrices(
            q_reds,
            static_data,
            mapping,
            q_direction_carts=q_direction_carts,
            fc=static_data.get("fc_short_converted"),
        )
        return dm_final

    def _project_nac_group_velocity_raw(self, ddms, eigenvectors, frequencies):
        """Project ddm_fd tensors onto eigenmodes with degenerate perturbation theory.

        ddms[0] is the d0 direction used to lift degeneracy.
        ddms[1:] are the x/y/z axes (d1, d2, d3) for the velocity components.
        Returns gv_raw of shape (n_modes, 3) in phonopy DM derivative units.
        """
        gv_raw = np.zeros((len(frequencies), 3), dtype=float)
        sets = degenerate_sets(frequencies)
        for indices in sets:
            subspace = eigenvectors[:, indices]
            perturbation = subspace.conj().T @ ddms[0] @ subspace
            _, rotation = np.linalg.eigh((perturbation + perturbation.conj().T) / 2)
            rotated = subspace @ rotation
            for axis, ddm in enumerate(ddms[1:]):
                projected = rotated.conj().T @ ddm @ rotated
                gv_raw[np.array(indices), axis] = np.real(np.diag(projected))
        return gv_raw

    def _scale_nac_group_velocity_raw(self, gv_raw, frequencies):
        """Scale raw projected derivatives to group velocity in Å×THz.

        Applies gv = (1/2ω) × dω²/dk, expressed in phonopy units as
        _PHONOPY_TO_KALDO_DM / (8π² × freq_THz).
        """
        scaling = np.zeros(len(frequencies), dtype=float)
        cutoff_mask = (np.abs(frequencies) > NAC_VELOCITY_CUTOFF_FREQUENCY).astype(
            np.int64
        )
        active = cutoff_mask.astype(bool)
        # The finite-difference step is taken per 1/Bohr (phonopy convention),
        # so converting the projected derivative to A/ps needs the extra Bohr.
        scaling[active] = (
            _PHONOPY_TO_KALDO_DM * units.Bohr / (8.0 * np.pi**2 * frequencies[active])
        )
        gv_scaled = gv_raw * scaling[:, np.newaxis]
        gv_scaled[~active] = 0.0
        return gv_scaled, scaling, cutoff_mask

    def _calculate_nac_velocity_data(self):
        """Return polar frequencies and group velocities from batched differences."""
        static_data = self._build_nac_static_data_runtime()
        mapping = self._build_nac_mapping_runtime(static_data)
        q_red = np.array(self.q_point, dtype=float, copy=True)
        q_samples = [q_red]
        for direction_cart in NAC_VELOCITY_DIRECTIONS_CART:
            dq_cart = (
                direction_cart / np.linalg.norm(direction_cart) * NAC_VELOCITY_Q_LENGTH
            )
            # reciprocal_lattice is inv(C) for the row-vector cell, so C maps Cartesian q back to reduced.
            dq_red = static_data["primitive_cell"] @ dq_cart / units.Bohr
            q_samples.extend((q_red - dq_red, q_red + dq_red))
        q_samples = np.array(q_samples, dtype=float)
        dm_all = self._calculate_nac_dynamical_matrices_for_qs(
            q_samples, static_data, mapping
        )
        dm_q = _to_phonopy_dm(dm_all[0])
        eigenvalues, eigenvectors = np.linalg.eigh(dm_q)
        frequencies = _phonopy_frequencies_from_eigenvalues(eigenvalues.real)
        ddms = []
        for index in range(len(NAC_VELOCITY_DIRECTIONS_CART)):
            dm_minus = _to_phonopy_dm(dm_all[1 + 2 * index])
            dm_plus = _to_phonopy_dm(dm_all[2 + 2 * index])
            ddms.append((dm_plus - dm_minus) / (2 * NAC_VELOCITY_Q_LENGTH))
        gv_raw = self._project_nac_group_velocity_raw(ddms, eigenvectors, frequencies)
        gv_scaled, scaling, cutoff_mask = self._scale_nac_group_velocity_raw(
            gv_raw, frequencies
        )
        deg_blocks = []
        for group in degenerate_groups(frequencies):
            d_g = group.stop - group.start
            if d_g <= 1:
                continue
            if not np.all(cutoff_mask[group]):
                deg_blocks.append(
                    (group, np.zeros((3, d_g, d_g), dtype=np.complex128))
                )
                continue
            subspace = eigenvectors[:, group]
            scale_g = float(np.mean(scaling[group]))
            v_block = np.empty((3, d_g, d_g), dtype=np.complex128)
            for axis, ddm in enumerate(ddms[1:]):
                projected = subspace.conj().T @ ddm @ subspace
                v_block[axis] = 0.5 * (projected + projected.conj().T) * scale_g
            deg_blocks.append((group, v_block))
        return {
            "frequencies": frequencies,
            "gv_scaled": gv_scaled,
            "deg_blocks": deg_blocks,
        }

    def _build_nac_static_data_runtime(self):
        """Return cached q-independent data for the active NAC convention."""
        require_full_pbc_for_nac(self.atoms)
        if self._nac_precomputed is not None:
            return self._nac_precomputed["static_data"]
        matrix = self._resolve_nac_bvk_supercell_matrix()
        self._nac_precomputed = self.second.get_nac_precomputed(matrix)
        data = self._nac_precomputed["static_data"]
        return data

    def _build_nac_mapping_runtime(self, static_data):
        """Return the cached Wigner--Seitz map for the defining IFC grid."""
        require_full_pbc_for_nac(self.atoms)
        if self._nac_precomputed is not None:
            return self._nac_precomputed["mapping"]
        self._nac_precomputed = self.second.get_nac_precomputed(
            self._resolve_nac_bvk_supercell_matrix()
        )
        return self._nac_precomputed["mapping"]

    def _nac_l_to_c_matrix(self, matrix_l):
        """Convert a Hermitian L-type operator at ``self.q_point`` to C-type gauge."""
        scaled = self.atoms.get_scaled_positions(wrap=False)
        atom_phases = np.exp(
            2j * np.pi * (scaled @ np.asarray(self.q_point, dtype=float))
        )
        phase = np.repeat(atom_phases, 3)
        matrix_c = (phase[:, np.newaxis] * matrix_l) * phase.conj()[np.newaxis, :]
        return 0.5 * (matrix_c + matrix_c.conj().T)

    def _calculate_nac_dynamical_matrix(self, _static_data=None, _mapping=None):
        """Construct the full polar dynamical matrix at ``self.q_point`` in C-type gauge."""
        dyn_l = self._calculate_nac_dynamical_matrices_for_qs(
            np.array([self.q_point], dtype=float),
            _static_data,
            _mapping,
        )[0]
        return self._nac_l_to_c_matrix(dyn_l)

    @lazy_property(label='<q_point>')
    def frequency(self):
        frequency = self.calculate_frequency()[np.newaxis, :]
        return frequency

    @lazy_property(label='<q_point>')
    def velocity(self):
        velocity = self.calculate_velocity()
        return velocity

    @lazy_property(label='<q_point>')
    def participation_ratio(self):
        participation_ratio = self.calculate_participation_ratio()
        return participation_ratio

    @lazy_property(label='<q_point>')
    def _dynmat_derivatives_x(self):
        """Cartesian x derivative of the dynamical matrix."""
        return self.calculate_dynmat_derivatives(direction=0)

    @lazy_property(label='<q_point>')
    def _dynmat_derivatives_y(self):
        """Cartesian y derivative of the dynamical matrix."""
        return self.calculate_dynmat_derivatives(direction=1)

    @lazy_property(label='<q_point>')
    def _dynmat_derivatives_z(self):
        """Cartesian z derivative of the dynamical matrix."""
        return self.calculate_dynmat_derivatives(direction=2)

    @lazy_property(label='<q_point>')
    def _dynmat_fourier(self):
        dynmat_fourier = self.calculate_dynmat_fourier()
        return dynmat_fourier

    @lazy_property(label='<q_point>')
    def _eigensystem(self):
        """Eigenvalues and column eigenvectors of the dynamical matrix."""
        return self.calculate_eigensystem(only_eigenvals=False)

    @lazy_property(label='<q_point>')
    def _sij_x(self):
        _sij = self.calculate_sij(direction=0)
        return _sij

    @lazy_property(label='<q_point>')
    def _sij_y(self):
        _sij = self.calculate_sij(direction=1)
        return _sij

    @lazy_property(label='<q_point>')
    def _sij_z(self):
        _sij = self.calculate_sij(direction=2)
        return _sij

    def calculate_frequency(self):
        """Diagonalize the dynamical matrix and return signed THz frequencies.

        Negative dynamical-matrix eigenvalues represent imaginary modes.  kALDo
        retains their sign instead of discarding that stability information.
        """
        if self._given_frequency is not None:
            freq = np.asarray(self._given_frequency, dtype=np.float64).reshape(-1)
            if freq.shape != (self.n_modes,):
                raise ValueError(f"cached frequency shape {freq.shape} != ({self.n_modes},)")
            return freq
        return signed_frequency(self.calculate_eigensystem(only_eigenvals=True))

    def _get_ifc_interpolation_plan(self):
        """Build or synchronize the q-independent ordinary-IFC Fourier plan.

        Checks the live boundary conditions and geometry on every lookup so
        mutating ``atoms.pbc``, positions, or cell on an existing instance
        invalidates retained plans and matrices before calculation.
        """
        resolved, pbc = self._resolve_live_interpolation()
        if resolved == "wigner-seitz" and not all(pbc):
            raise NotImplementedError(
                "Wigner-Seitz IFC interpolation currently requires "
                "periodic boundary conditions in all three directions. "
                "Partial-periodic nanowires and slabs need an "
                "axis-restricted image search, which is not implemented."
            )
        if (
            self.ifc_interpolation == "auto"
            and resolved == "periodic"
            and not all(pbc)
            and getattr(self.second, "ifc_interpolation_hint", None) is None
        ):
            warn_partial_pbc_fallback(self.second, pbc, "Unhinted harmonic")
        source_value = getattr(self.second, "value", None)
        if source_value is None:
            source_value = self.second.dynmat
        # The cached strong reference pins the array, so an identity hit
        # can never alias a recycled id; reassignment misses and re-digests,
        # but in-place edits of a cached source go undetected.
        cached_digest = getattr(self.second, "_ifc2_digest_cache", None)
        if cached_digest is None or cached_digest[0] is not source_value:
            cached_digest = (source_value, _ifc2_source_digest(source_value))
            self.second._ifc2_digest_cache = cached_digest
        include_pair_displacement = not (
            resolved == "periodic"
            and getattr(self.second, "ifc_interpolation_hint", None)
            == "periodic"
        )
        key = (
            resolved,
            pbc,
            self.second.translation_support.digest,
            cached_digest[1],
            include_pair_displacement,
            # The assembly consumes positions and cell for every plan, not
            # only for Wigner-Seitz image searches.
            _geometry_digest(self.atoms),
        )
        if (
            self._ifc_interpolation_plan is not None
            and self._ifc_interpolation_plan_key == key
        ):
            return self._ifc_interpolation_plan
        cache = getattr(self.second, "_ifc_interpolation_plan_cache", None)
        if cache is None:
            cache = {}
            self.second._ifc_interpolation_plan_cache = cache
        if key in cache:
            plan = cache[key]
            if (
                self.ifc_interpolation != "auto"
                and plan.folded_file_translations
            ):
                warn_file_translation_folding(
                    self.second, self.ifc_interpolation, "harmonic"
                )
        else:
            plan = _HarmonicIFCInterpolation.build(
                # Pass the public request for the folding warning and the
                # live resolution for the representation: ``file`` is
                # provenance used by the plan builder, not a
                # user-selectable interpolation mode.
                self.second,
                self.ifc_interpolation,
                resolved=resolved,
            )
            cache[key] = plan
        self._ifc_interpolation_plan = plan
        self._ifc_interpolation_plan_key = key
        self._ifc_matrices = None
        self._ifc_matrices_plan = None
        return self._ifc_interpolation_plan

    def _get_ifc_matrices(self):
        """Assemble the dynamical matrix and derivative kernels for the live plan."""
        plan = self._get_ifc_interpolation_plan()
        if self._ifc_matrices is None or self._ifc_matrices_plan is not plan:
            self._ifc_matrices = plan.matrices(
                self.q_point, self.distance_threshold
            )
            self._ifc_matrices_plan = plan
        return self._ifc_matrices

    def calculate_participation_ratio(self):
        n_atoms = self.n_modes // 3
        with torch.inference_mode():
            eigenvectors = torch.as_tensor(
                self._eigensystem[1:, :], device="cpu"
            ).T.reshape(self.n_modes, n_atoms, 3)
            atom_weight = (eigenvectors.abs() ** 2).sum(dim=2)
            participation_ratio = (atom_weight.square().sum(dim=1) * n_atoms).reciprocal()
        return participation_ratio.cpu().numpy()

    def _calculate_nac_dynmat_derivatives(self, direction):
        """Return one Cartesian derivative of the full polar dynamical matrix in C-type gauge.

        The NAC kernel is evaluated by a centered finite difference of the
        L-type polar dynamical matrix in Cartesian reciprocal space so that
        basis-vector displacements are differentiated properly, then rotated
        into the C-type gauge matching :meth:`_calculate_nac_eigensystem`.
        """
        static_data = self._build_nac_static_data_runtime()
        mapping = self._build_nac_mapping_runtime(static_data)
        data = self._calculate_nac_velocity_direction_data(
            1 + direction, static_data, mapping
        )
        return self._nac_l_to_c_matrix(
            data["ddm_fd"] * (_PHONOPY_TO_KALDO_DM * units.Bohr)
        )

    def calculate_dynmat_derivatives(self, direction):
        """Return the pair-aware Cartesian Fourier kernel for one direction."""
        if self.is_nac:
            return self._calculate_nac_dynmat_derivatives(direction)
        dir = ['_x', '_y', '_z']
        type = complex if (not self.is_amorphous) else float
        log_size((1, self.n_modes, self.n_modes), type,
                 name='dynamical_matrix_derivative' + dir[direction])
        _, derivatives = self._get_ifc_matrices()
        derivative = derivatives[direction]
        if self.is_amorphous and (self.q_point == np.array([0, 0, 0])).all():
            # At Gamma a real IFC has a real Fourier derivative in the
            # amorphous Allen--Feldman convention.  The interpolation plan
            # stores complex arrays so it can also represent crystal q points;
            # discard that identically-zero imaginary storage component before
            # the real-valued velocity contraction.
            derivative = derivative.real
        return derivative

    def _require_flux_operator(self):
        if self.is_nac:
            raise NotImplementedError(
                "the heat-flux operator is not defined on the non-analytic "
                "path yet: the NAC derivative is a Hermitian finite "
                "difference while the flux projection consumes the ordinary "
                "kernel's imaginary parts. Group velocities are unaffected. "
                "Pass is_nac=False for sij-based diffusivity."
            )

    def gamma_flux_derivatives(self):
        """Return the entries of the derivatives in :meth:`calculate_sij` for a glass, see ``gamma_derivatives``."""
        self._require_flux_operator()
        return self._get_ifc_interpolation_plan().gamma_derivatives(self.distance_threshold)

    def calculate_sij(self, direction):
        """Project a dynamical-matrix derivative into the phonon eigenbasis.

        For crystal modes this computes ``e_m^dagger (dD/dq) e_n``.  The
        diagonal imaginary part, combined with ``1/sqrt(omega_m omega_n)`` in
        :meth:`calculate_velocity`, gives the group velocity.  The full matrix
        is also the heat-flux operator used by diffusivity calculations.

        Parameters
        ----------
        direction : int
            Cartesian derivative direction: 0, 1, or 2.
        """
        self._require_flux_operator()
        q_point = self.q_point
        shape = (3 * self.atoms.positions.shape[0], 3 * self.atoms.positions.shape[0])
        if self.is_amorphous and (self.q_point == np.array([0, 0, 0])).all():
            type = float
        else:
            type = complex
        eigenvects = self._eigensystem[1:, :]
        if direction == 0:
            dynmat_derivatives = self._dynmat_derivatives_x
        if direction == 1:
            dynmat_derivatives = self._dynmat_derivatives_y
        if direction == 2:
            dynmat_derivatives = self._dynmat_derivatives_z
        if self.atoms.positions.shape[0] > 500:
            # We want to print only for big systems
            logging.info('Flux operators for q = ' + str(q_point) + ', direction = ' + str(direction))
            dir = ['_x', '_y', '_z']
            log_size(shape, type, name='sij' + dir[direction])
        device = _torch_device(self.n_modes)
        with torch.inference_mode():
            if self.is_amorphous and (self.q_point == np.array([0, 0, 0])).all():
                # In this Gamma-only amorphous branch both the IFC matrix and
                # its eigenvectors are physically real; keep the real-valued
                # Allen--Feldman flux projection.
                eigenvects = torch.as_tensor(eigenvects, device=device)
                if eigenvects.is_complex():
                    eigenvects = eigenvects.real
                eigenvects = eigenvects.to(dtype=torch.float64)
                dynmat_derivatives = torch.as_tensor(dynmat_derivatives, device=device)
                if dynmat_derivatives.is_complex():
                    dynmat_derivatives = dynmat_derivatives.real
                dynmat_derivatives = dynmat_derivatives.to(dtype=torch.float64)
                sij = eigenvects.T @ (dynmat_derivatives @ eigenvects)
            else:
                eigenvects = torch.as_tensor(
                    eigenvects, dtype=torch.complex128, device=device
                )
                dynmat_derivatives = torch.as_tensor(
                    dynmat_derivatives, dtype=torch.complex128, device=device
                )
                sij = eigenvects.mH @ (dynmat_derivatives @ eigenvects)
        return sij.cpu().numpy()

    def _calculate_velocity_and_deg_blocks(self):
        """Return ``(velocity, deg_blocks)`` in a single pass.

        ``velocity`` has shape ``(1, n_modes, 3)`` and matches
        :meth:`calculate_velocity`. ``deg_blocks`` is a list of
        ``(group_slice, v_block)`` pairs where ``v_block`` has shape
        ``(3, d, d)`` for degenerate mode groups (``d > 1``) at crystalline
        q-points, and ``[]`` for amorphous systems or non-degenerate q-points.
        """
        if self.is_nac:
            data = self._calculate_nac_velocity_data()
            return data["gv_scaled"][np.newaxis, ...], data["deg_blocks"]

        frequency = np.asarray(self.frequency[0], dtype=np.float64)
        velocity = np.zeros((self.n_modes, 3), dtype=np.float64)
        positive = frequency > 0.0
        inv_freq = np.zeros(self.n_modes, dtype=np.float64)
        inv_freq[positive] = 1.0 / (4.0 * np.pi * frequency[positive])

        groups = (
            []
            if self.is_amorphous
            else [g for g in degenerate_groups(frequency) if g.stop - g.start > 1]
        )
        deg_blocks = [
            (
                group,
                np.zeros(
                    (3, group.stop - group.start, group.stop - group.start),
                    dtype=np.complex128,
                ),
            )
            for group in groups
        ]
        scales = [
            (-1.0j / (4.0 * np.pi * float(np.mean(frequency[group]))))
            if np.all(positive[group])
            else None
            for group in groups
        ]

        for alpha, attr in enumerate(("_sij_x", "_sij_y", "_sij_z")):
            sij_np = np.asarray(getattr(self, attr))
            velocity[:, alpha] = np.diagonal(sij_np).imag * inv_freq
            for (_, v_block), group, scale_g in zip(deg_blocks, groups, scales):
                if scale_g is None:
                    continue
                blk = scale_g * sij_np[group, group]
                v_block[alpha] = 0.5 * (blk + blk.conj().T)
            del sij_np

        return velocity[np.newaxis, ...], deg_blocks

    def calculate_velocity(self):
        return self._calculate_velocity_and_deg_blocks()[0]

    def _calculate_nac_eigensystem(self, only_eigenvals=False):
        """Diagonalize the full NAC-corrected dynamical matrix in C-type gauge."""
        dyn_s = self._calculate_nac_dynamical_matrix()
        if only_eigenvals:
            return np.linalg.eigvalsh(dyn_s).real
        eigenvals, eigenvects = np.linalg.eigh(dyn_s)
        return np.vstack((eigenvals[np.newaxis, :], eigenvects))

    def calculate_dynmat_fourier(self):
        """Fourier transform IFCs using the selected translation convention."""
        if self.is_amorphous and (self.q_point == np.array([0, 0, 0])).all():
            log_size((self.n_modes, self.n_modes), float, name='dynmat_fourier')
            return self._get_ifc_interpolation_plan().gamma_matrix(self.distance_threshold)
        log_size((self.n_modes, self.n_modes), complex, name='dynmat_fourier')
        dynamical, _ = self._get_ifc_matrices()
        if (self.q_point == np.array([0, 0, 0])).all():
            # Every image phase is one at Gamma, so the matrix is exactly
            # real; keep the historical float64 artifact.
            dynamical = dynamical.real
        return dynamical

    def calculate_eigensystem(self, only_eigenvals):
        """Return eigenvalues, optionally together with column eigenvectors."""
        if self.is_nac:
            return self._calculate_nac_eigensystem(only_eigenvals=only_eigenvals)
        device = _torch_device(self.n_modes)
        with torch.inference_mode():
            dyn_s = torch.as_tensor(self._dynmat_fourier, device=device)
            if only_eigenvals:
                esystem = torch.linalg.eigvalsh(dyn_s)
            else:
                log_size(self._dynmat_fourier.shape, type=complex, name='eigensystem')
                eigenvals, eigenvects = torch.linalg.eigh(dyn_s)
                esystem = torch.cat(
                    (eigenvals.to(dtype=eigenvects.dtype).unsqueeze(0), eigenvects),
                    dim=0,
                )
        return esystem.cpu().numpy()

    def phonon_mode_frames(self, mode_index, amplitude=0.1, time_step=0.01, n_steps=100):
        """
        Generate frames animating a single phonon eigenmode over the
        replicated supercell.

        For mode (s) at wavevector (q) the displacement of atom *i* inside
        unit-cell replica (l) at time (t) is

            u_{lia}(t) = amplitude * Re[ e_{sia}(q)/sqrt(m_i) * exp(i(2*pi*q.R_l - w_s*t)) ]

        where R_l are the replica positions and w_s = 2*pi*f_s (rad/ps).
        Acoustic modes at Gamma (w_s ~ 0) use a small artificial frequency
        so they oscillate as rigid translations rather than drifting unbounded.

        Parameters
        ----------
        mode_index : int
            Phonon branch index (0-based, ascending frequency).
        amplitude : float
            Peak displacement in Angstroms.
        time_step : float
            Frame interval in picoseconds.
        n_steps : int
            Number of frames after the equilibrium frame.

        Returns
        -------
        frames : list[ase.Atoms]
        """
        if not (0 <= mode_index < self.n_modes):
            raise IndexError(
                f"mode_index {mode_index} out of range [0, {self.n_modes - 1}]."
            )

        n_atoms = len(self.atoms)
        n_replicas = self.second.n_replicas

        # Eigenvector for this mode, mass-weighted displacement pattern
        eigvec = np.array(self._eigensystem)[1:, mode_index]
        masses = np.repeat(self.atoms.get_masses(), 3)
        disp_cell = eigvec / np.sqrt(masses)
        norm = np.linalg.norm(disp_cell)
        if norm > 0:
            disp_cell /= norm
        disp_cell = (amplitude * disp_cell).reshape(n_atoms, 3)

        freq = float(self.frequency[0, mode_index])
        omega = 2.0 * np.pi * abs(freq)

        # For acoustic modes at Gamma, use the lowest optical frequency
        # so rigid translations still oscillate visually
        if omega < 1e-3:
            physical = self.physical_mode[0]
            optical_freqs = np.abs(self.frequency[0, physical])
            omega = 2.0 * np.pi * optical_freqs.min() if optical_freqs.size > 0 else 1.0

        # Replica phases: q . R_l in fractional coordinates
        rep_pos = self.second.replicated_atoms.positions.reshape(n_replicas, n_atoms, 3)
        R_l = rep_pos[:, 0, :] - self.atoms.positions[0]
        cell_inv = self.second.cell_inv
        phase_l = R_l.dot(cell_inv.dot(self.q_point))

        # Supercell geometry
        eq_positions = self.second.replicated_atoms.positions.copy()
        supercell_cell = self.second.replicated_atoms.cell
        symbols = list(self.atoms.get_chemical_symbols()) * n_replicas

        info = {
            'frequency_THz': freq,
            'q_point': list(self.q_point),
            'mode_index': mode_index,
            'amplitude_A': amplitude,
        }

        frames = []
        for step in range(n_steps + 1):
            t = step * time_step
            pf = np.exp(1j * (2.0 * np.pi * phase_l - omega * t))
            displacements = np.real(
                disp_cell[np.newaxis, :, :] * pf[:, np.newaxis, np.newaxis]
            ).reshape(n_replicas * n_atoms, 3)

            frame = Atoms(
                symbols=symbols,
                positions=eq_positions + displacements,
                cell=supercell_cell,
                pbc=True,
            )
            frame.info = {**info, 'time_ps': t}
            frames.append(frame)

        return frames
