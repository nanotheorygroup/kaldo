from dataclasses import dataclass
from functools import cached_property

from kaldo.grid import TranslationSupport, WignerSeitzImages
from kaldo.observables.observable import Observable
from kaldo.observables.secondorder import (
    harmonic_cache_key,
    harmonic_geometry_key,
    harmonic_source_key,
    share_gamma_eigensystem,
    shared_gamma_eigensystem,
)
import numpy as np
from ase import units
from ase import Atoms
from opt_einsum import contract
from kaldo.storable import FOLDER_NAME, lazy_property, Storable
import tensorflow as tf
from kaldo.helpers.logger import get_logger, log_size
from kaldo.controllers import amorphous_eigensystem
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
# DM conversion: 1 Ry/bohr²/amu in (rad/ps)² = (Ry_to_eV/Å²) × eV_to_10Jmol
# = (units.Ry/units.Bohr²) × (units.mol/(10*units.J))
# Used to convert kALDo-unit DM to phonopy-unit DM for cross-validation.


_IFC_INTERPOLATION_MODES = ("auto", "wigner-seitz", "periodic")


def _validate_ifc_interpolation(mode):
    """Validate the public IFC interpolation selector without aliases."""
    if mode not in _IFC_INTERPOLATION_MODES:
        raise ValueError(
            f"ifc_interpolation={mode!r} is invalid; choose one of "
            f"{_IFC_INTERPOLATION_MODES}"
        )
    return mode


def resolve_ifc_interpolation(second, requested_mode):
    """Resolve source-aware ``auto`` for an ordinary (NAC-off) IFC2 body."""
    requested_mode = _validate_ifc_interpolation(requested_mode)
    if requested_mode != "auto":
        return requested_mode
    hint = getattr(second, "ifc_interpolation_hint", None)
    if hint is not None:
        if hint not in ("periodic", "wigner-seitz"):
            raise ValueError(f"second.ifc_interpolation_hint={hint!r} is invalid")
        return hint
    if not np.all(np.asarray(second.atoms.pbc, dtype=bool)):
        # Slabs, wires, and molecules keep the historical periodic
        # convention; the pair-image search needs full periodicity.
        return "periodic"
    if second.translation_support.provenance == "file":
        return "file"
    return "wigner-seitz"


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

    @classmethod
    def build(cls, second, requested_mode):
        """Resolve provenance, fold only on request, and prepare pair images."""
        support = second.translation_support
        resolved = resolve_ifc_interpolation(second, requested_mode)
        values = np.asarray(second.dynmat)[0]
        if values.shape[2] != support.size:
            raise ValueError(
                "second-order IFC translation axis does not match its "
                f"TranslationSupport: {values.shape[2]} != {support.size}"
            )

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
            if support.provenance == "file" and support.size != support.supercell.size:
                logging.warning(
                    "ifc_interpolation=%r folds %d file-provided translations "
                    "into %d periodic classes by explicit user request.",
                    requested_mode,
                    support.size,
                    support.supercell.size,
                )
            support = TranslationSupport.periodic(
                support.supercell, order=support.supercell.order
            )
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
        atom_is, atom_js, blocks, translations, displacements, weights = (
            self._assembly
        )
        if distance_threshold is not None:
            kept = np.linalg.norm(displacements, axis=1) < distance_threshold
            atom_is, atom_js, blocks = atom_is[kept], atom_js[kept], blocks[kept]
            translations, displacements, weights = (
                translations[kept],
                displacements[kept],
                weights[kept],
            )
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
            raise TypeError("is_nac must be True, False, or None for automatic detection")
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
        if is_unfolding:
            ifc_interpolation = "wigner-seitz"
        self.ifc_interpolation = _validate_ifc_interpolation(ifc_interpolation)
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
        self._ifc_interpolation_plan = None
        self._ifc_matrices = None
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
        uses_nac_direction = (
            self._uses_nac_q_direction(self._nac_precomputed["static_data"])
            if self.is_nac
            else False
        )
        self.ifc_cache_key = (
            "harm-"
            + self.ifc_interpolation_resolved
            + "_"
            + harmonic_cache_key(
                self.second,
                self.ifc_interpolation_resolved,
                distance_threshold=self.distance_threshold,
                is_nac=self.is_nac,
                nac_bvk_supercell_matrix=self.nac_bvk_supercell_matrix,
                nac_q_direction=self.nac_q_direction if uses_nac_direction else None,
            )
        )
        self.is_nw = is_nw
        if (q_point == [0, 0, 0]).all():
            if self.is_nw:
                self.physical_mode[0, :4] = False
            else:
                self.physical_mode[0, :3] = False
        # Small systems keep per-q results in memory, to avoid one folder per q
        # point. The real Gamma route has a single folder, and Phonons builds a
        # new instance per property, so it honours disk storage at every size;
        # otherwise each property would diagonalize again.
        if self.n_modes > MIN_N_MODES_TO_STORE or (storage != 'memory' and self._is_real_gamma()):
            self.storage = storage
        else:
            self.storage = 'memory'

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

    @staticmethod
    def _nac_q_direction_mask(q_reds, static_data):
        """Return Cartesian q vectors and which points fall inside the directional Gamma tolerance."""
        q_reds = np.atleast_2d(np.asarray(q_reds, dtype=float))
        reciprocal_lattice = static_data["reciprocal_lattice"]
        q_carts = np.einsum("ab,qb->qa", reciprocal_lattice, q_reds, optimize=True)
        inactive = np.linalg.norm(q_carts, axis=1) < static_data["q_direction_tolerance"]
        return q_carts, inactive

    def _uses_nac_q_direction(self, static_data):
        """Whether ``self.q_point`` or any NAC velocity stencil point uses ``nac_q_direction``."""
        q_red = np.asarray(self.q_point, dtype=float)
        stencil = [q_red]
        prim_cell = static_data["primitive_cell"]
        for direction_cart in NAC_VELOCITY_DIRECTIONS_CART:
            direction_vec = np.asarray(direction_cart, dtype=float)
            dq_cart = direction_vec / np.linalg.norm(direction_vec) * NAC_VELOCITY_Q_LENGTH
            dq_red = prim_cell @ dq_cart / units.Bohr
            stencil.append(q_red - dq_red)
            stencil.append(q_red + dq_red)
        q_reds = np.asarray(stencil, dtype=float)
        _, inactive = self._nac_q_direction_mask(q_reds, static_data)
        if np.any(inactive):
            return True
        # Also detect reciprocal-lattice images of Gamma under the active convention.
        qe_kernel = static_data.get("qe_kernel")
        if qe_kernel is not None:
            return any(qe_kernel.is_gamma(q) for q in q_reds)
        q_wrapped = q_reds - np.rint(q_reds)
        _, wrapped_inactive = self._nac_q_direction_mask(q_wrapped, static_data)
        return bool(np.any(wrapped_inactive))

    def _nac_q_direction_carts(self, q_reds, static_data):
        """Return Cartesian q vectors and directional Gamma replacements."""
        q_carts, inactive = self._nac_q_direction_mask(q_reds, static_data)
        q_direction_carts = np.array(q_carts, dtype=float, copy=True)
        if np.any(inactive):
            nac_direction_cart = static_data["reciprocal_lattice"] @ self.nac_q_direction
            q_direction_carts[inactive] = nac_direction_cart
        return q_carts, q_direction_carts

    def _calculate_nac_dynamical_matrices_for_qs(
        self,
        q_reds,
        _static_data=None,
        _mapping=None,
    ):
        """Evaluate the common NAC controller for a batch of reduced q points."""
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
        gv_scaled, _, _ = self._scale_nac_group_velocity_raw(gv_raw, frequencies)
        return {"frequencies": frequencies, "gv_scaled": gv_scaled}

    def _build_nac_static_data_runtime(self):
        """Return cached q-independent data for the active NAC convention."""
        if self._nac_precomputed is not None:
            return self._nac_precomputed["static_data"]
        matrix = self._resolve_nac_bvk_supercell_matrix()
        self._nac_precomputed = self.second.get_nac_precomputed(matrix)
        data = self._nac_precomputed["static_data"]
        return data

    def _build_nac_mapping_runtime(self, static_data):
        """Return the cached Wigner--Seitz map for the defining IFC grid."""
        if self._nac_precomputed is not None:
            return self._nac_precomputed["mapping"]
        self._nac_precomputed = self.second.get_nac_precomputed(
            self._resolve_nac_bvk_supercell_matrix()
        )
        return self._nac_precomputed["mapping"]

    def _calculate_nac_dynamical_matrix(self, _static_data=None, _mapping=None):
        """Construct the full polar dynamical matrix at ``self.q_point``."""
        return self._calculate_nac_dynamical_matrices_for_qs(
            np.array([self.q_point], dtype=float),
            _static_data,
            _mapping,
        )[0]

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
        eigenvals = self.calculate_eigensystem(only_eigenvals=True)
        frequency = np.abs(eigenvals) ** 0.5 * np.sign(eigenvals) / (np.pi * 2.0)
        return frequency.real

    def _get_ifc_interpolation_plan(self):
        """Build the q-independent ordinary-IFC Fourier plan once."""
        if self._ifc_interpolation_plan is None:
            cache = getattr(self.second, "_ifc_interpolation_plan_cache", None)
            if cache is None:
                cache = {}
                self.second._ifc_interpolation_plan_cache = cache
            key = (
                self.ifc_interpolation_resolved,
                self.second.translation_support.digest,
                harmonic_geometry_key(self.second),
                *harmonic_source_key(self.second),
            )
            if key not in cache:
                # Plans for an earlier IFC2 or mass state can no longer be requested: release them.
                for stale in [old for old in cache if old[2:] != key[2:]]:
                    del cache[stale]
                cache[key] = _HarmonicIFCInterpolation.build(
                    # Pass the public request, not its internal resolution:
                    # ``file`` is provenance used by the plan builder, not a
                    # user-selectable interpolation mode.
                    self.second,
                    self.ifc_interpolation,
                )
            self._ifc_interpolation_plan = cache[key]
        return self._ifc_interpolation_plan

    def _get_ifc_matrices(self):
        """Assemble the dynamical matrix and derivative kernels once per q."""
        if self._ifc_matrices is None:
            self._ifc_matrices = self._get_ifc_interpolation_plan().matrices(
                self.q_point, self.distance_threshold
            )
        return self._ifc_matrices

    def calculate_participation_ratio(self):
        n_atoms = self.n_modes // 3
        if self._is_real_gamma():
            return amorphous_eigensystem.participation_ratio(self._eigensystem[1:])
        eigenvectors = self._eigensystem[1:, :]
        eigenvectors = tf.transpose(eigenvectors)
        eigenvectors = np.reshape(eigenvectors, (self.n_modes, n_atoms, 3))
        conjugate = tf.math.conj(eigenvectors)
        participation_ratio = tf.math.reduce_sum(eigenvectors*conjugate, axis=2)
        participation_ratio = tf.math.square(participation_ratio)
        participation_ratio = tf.math.reciprocal(tf.math.reduce_sum(participation_ratio, axis=1) * n_atoms)
        return participation_ratio

    def _calculate_nac_dynmat_derivatives(self, direction):
        """Return one Cartesian derivative of the full polar dynamical matrix.

        The NAC kernel is evaluated by a centered finite difference in Cartesian
        reciprocal space.  This differentiates the long-range correction and
        the short-range IFC contribution in the same Fourier convention.
        """
        static_data = self._build_nac_static_data_runtime()
        mapping = self._build_nac_mapping_runtime(static_data)
        data = self._calculate_nac_velocity_direction_data(
            1 + direction, static_data, mapping
        )
        return data["ddm_fd"] * (_PHONOPY_TO_KALDO_DM * units.Bohr)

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
        return tf.convert_to_tensor(derivative)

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
        if self.is_nac:
            raise NotImplementedError(
                "the heat-flux operator is not defined on the non-analytic "
                "path yet: the NAC derivative is a Hermitian finite "
                "difference while the flux projection consumes the ordinary "
                "kernel's imaginary parts. Group velocities are unaffected. "
                "Pass is_nac=False for sij-based diffusivity."
            )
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
        if self.is_amorphous and (self.q_point == np.array([0, 0, 0])).all():
            # TensorFlow's Hermitian eigensolver keeps a complex dtype because
            # the common Fourier container is complex.  In this Gamma-only
            # amorphous branch both the IFC matrix and its eigenvectors are
            # physically real; restore that contract before the real-valued
            # Allen--Feldman flux projection.
            eigenvects = tf.math.real(eigenvects)
            dynmat_derivatives = tf.math.real(dynmat_derivatives)
            sij = tf.tensordot(eigenvects, dynmat_derivatives, (0, 1))
            sij = tf.tensordot(eigenvects, sij, (0, 1))
        else:
            eigenvects = tf.cast(eigenvects, tf.complex128)
            dynmat_derivatives = tf.cast(dynmat_derivatives, tf.complex128)
            sij = tf.tensordot(eigenvects, dynmat_derivatives, (0, 1))
            sij = tf.tensordot(tf.math.conj(eigenvects), sij, (0, 1))
        return sij

    def calculate_velocity(self):
        if self.is_nac:
            return self._calculate_nac_velocity_data()["gv_scaled"][np.newaxis, ...]
        frequency = self.frequency[0]
        velocity = np.zeros((self.n_modes, 3))
        inverse_sqrt_freq = tf.cast(tf.convert_to_tensor(1 / np.sqrt(frequency)), tf.complex128)
        if self.is_amorphous:
            inverse_sqrt_freq = tf.cast(inverse_sqrt_freq, tf.float64)
        for alpha in range(3):
            if alpha == 0:
                sij = self._sij_x
            if alpha == 1:
                sij = self._sij_y
            if alpha == 2:
                sij = self._sij_z
            velocity_AF = 1 / (2 * np.pi) * contract('mn,m,n->mn', sij,
                                                     inverse_sqrt_freq, inverse_sqrt_freq, backend='tensorflow') / 2
            velocity_AF = tf.where(tf.math.is_nan(tf.math.real(velocity_AF)), 0., velocity_AF)
            velocity[..., alpha] = contract('mm->m', velocity_AF.numpy().imag)
        return velocity[np.newaxis, ...]

    def _calculate_nac_eigensystem(self, only_eigenvals=False):
        """Diagonalize the full NAC-corrected dynamical matrix."""
        dyn_s = self._calculate_nac_dynamical_matrix()
        if only_eigenvals:
            return np.linalg.eigvalsh(dyn_s).real
        eigenvals, eigenvects = np.linalg.eigh(dyn_s)
        return np.vstack((eigenvals[np.newaxis, :], eigenvects))

    def calculate_dynmat_fourier(self):
        """Fourier transform IFCs using the selected translation convention."""
        log_size((self.n_modes, self.n_modes), complex, name='dynmat_fourier')
        dynamical, _ = self._get_ifc_matrices()
        if (self.q_point == np.array([0, 0, 0])).all():
            # Every image phase is one at Gamma, so the matrix is exactly
            # real; keep the historical float64 artifact.
            dynamical = dynamical.real
        return tf.convert_to_tensor(dynamical)

    def _is_real_gamma(self):
        """Whether the amorphous Gamma matrix takes the real dense eigensolver."""
        return (
            self.is_amorphous and (np.asarray(self.q_point) == 0).all()
            and amorphous_eigensystem.is_eligible(self.second, self.distance_threshold, self.is_nac)
        )

    def _calculate_real_gamma_eigensystem(self, only_eigenvals):
        """Solve, or reuse, the eigensystem shared by this IFC2 source and masses.

        ``second`` holds the shared eigensystem weakly, so the short-lived
        per-property instances created by ``Phonons`` reuse one that is still
        alive elsewhere without retaining it.
        """
        eigensystem = shared_gamma_eigensystem(self.second)
        if eigensystem is not None:
            return eigensystem[0].copy() if only_eigenvals else eigensystem
        if only_eigenvals:
            return amorphous_eigensystem.gamma_eigenvalues(self.second)
        eigensystem = amorphous_eigensystem.gamma_eigensystem(self.second)
        share_gamma_eigensystem(self.second, eigensystem)
        return eigensystem

    def calculate_eigensystem(self, only_eigenvals):
        """Return eigenvalues, optionally together with column eigenvectors."""
        if self.is_nac:
            return self._calculate_nac_eigensystem(only_eigenvals=only_eigenvals)
        if self._is_real_gamma():
            return self._calculate_real_gamma_eigensystem(only_eigenvals)
        dyn_s = self._dynmat_fourier

        if only_eigenvals:
            esystem = tf.linalg.eigvalsh(dyn_s)
        else:
            log_size(self._dynmat_fourier.shape, type=complex, name='eigensystem')
            esystem = tf.linalg.eigh(dyn_s)
            esystem = tf.concat(axis=0, values=(esystem[0][tf.newaxis, :], esystem[1]))
            if self.is_amorphous and esystem.dtype == tf.float64:
                # Same eigenvector sign convention as the real Gamma route, so
                # both routes return the same gauge.
                esystem = esystem.numpy()
                amorphous_eigensystem.fix_column_signs(esystem[1:])
                esystem = tf.convert_to_tensor(esystem)
        return esystem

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
