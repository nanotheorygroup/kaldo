from kaldo.observables.forceconstant import ForceConstant, require_full_pbc_for_nac
from ase import Atoms
from hashlib import sha256
import os
import torch
import ase.io
import numpy as np
from numpy.typing import ArrayLike
from kaldo.interfaces.eskm_io import import_from_files
import kaldo.interfaces.shengbte_io as shengbte_io
import kaldo.interfaces.vasp_io as vasp_io
import kaldo.interfaces.qe_io as qe_io
from kaldo.interfaces.tdep_io import parse_tdep_forceconstant
from kaldo.controllers.displacement import calculate_second, try_symmetrize_ifc
from kaldo.parallel import is_parallel, validate_parallel_calculator, maybe_warn_ml_delta_shift
import ase.units as units
from kaldo.helpers.logger import get_logger, log_size
from kaldo.helpers.tools import array_digest
from kaldo.storable import Storable
import kaldo.controllers.nac as nac

logging = get_logger()


def _ifc2_source_digest(source_value):
    """Content identity of IFC2, including dtype, with bounded dense hashing scratch."""
    if hasattr(source_value, "todense"):
        source_value = source_value.todense()
    return array_digest(source_value)


def source_digest(second):
    """Content digest of ``second``'s IFC2 source (``value``, else ``dynmat``), memoized on ``second``.

    Accepts any object with those attributes, not only ``SecondOrder``. The
    memo holds a strong reference to the source so a recycled object id cannot
    alias it. Replacing the array re-digests, while in-place edits of the same
    array object are not detected.
    """
    source_value = getattr(second, "value", None)
    if source_value is None:
        source_value = getattr(second, "dynmat", None)
    if source_value is None:
        return "uninitialized"
    cached = getattr(second, "_ifc2_digest_cache", None)
    if cached is None or cached[0] is not source_value:
        cached = (source_value, _ifc2_source_digest(source_value))
        second._ifc2_digest_cache = cached
    return cached[1]


def _digest_parts(parts):
    """Combine digest tokens into an unversioned 16-hex SHA-256 key."""
    digest = sha256()
    for part in parts:
        digest.update(str(part).encode("utf-8"))
        digest.update(b"\x00")
    return digest.hexdigest()[:16]


def _nac_qe_header_digest(qe_header):
    """Digest every QE q2r header field consumed by the rigid-ion kernel."""
    return array_digest(
        np.asarray(qe_header.at_columns, dtype=np.float64),
        np.asarray(qe_header.tau, dtype=np.float64),
        np.asarray(qe_header.born, dtype=np.float64),
        np.asarray(qe_header.dielectric, dtype=np.float64),
        np.asarray(qe_header.q_grid, dtype=np.int64),
        np.asarray(
            [qe_header.alpha, qe_header.alat_bohr, qe_header.volume_bohr3],
            dtype=np.float64,
        ),
        np.asarray(qe_header.atom_masses_amu, dtype=np.float64),
    )


def acoustic_sum_rule(dynmat):
    n_unit = dynmat[0].shape[0]
    sumrulecorr = 0.0
    for i in range(n_unit):
        off_diag_sum = np.sum(dynmat[0, i, :, :, :, :], axis=(-2, -3))
        dynmat[0, i, :, 0, i, :] -= off_diag_sum
        sumrulecorr += np.sum(off_diag_sum)
    logging.info("error sum rule: " + str(sumrulecorr))
    return dynmat


class SecondOrder(ForceConstant, Storable):
    """Second-order IFC observable with format-aware NAC preparation caches."""

    _store_formats = {
        "nac_short_range_force_constants": "numpy",
    }

    def __init__(self, value: ArrayLike | None, is_acoustic_sum: bool = False, *kargs, **kwargs):
        """Initialize IFCs and optionally enforce the translational sum rule."""
        # Apply the acoustic sum rule before the base class validates and
        # stores the tensor. ``value`` is None for an empty finite-difference
        # object; calculate() applies the rule after generating IFCs instead.
        self.is_acoustic_sum = is_acoustic_sum
        if is_acoustic_sum and value is not None:
            value = acoustic_sum_rule(value)

        super().__init__(value=value, *kargs, **kwargs)

        self.n_modes = self.atoms.positions.shape[0] * 3
        self._ifc2_digest_cache = None
        self._qe_interleaved_fc_cache = None
        self._nac_precomputed_cache = {}
        self._nac_short_range_force_constants_cache = {}
        self.storage = "numpy"

    def _effective_nac_bvk_matrix(self, matrix=None):
        """Return the normalized 3x3 BvK supercell matrix used for NAC caching."""
        if matrix is not None:
            return nac.normalize_bvk_supercell_matrix(matrix)
        raw = np.asarray(self.supercell)
        if raw.shape == (3,):
            return np.diag(np.asarray(raw, dtype=np.int64))
        if raw.shape == (3, 3):
            return np.asarray(raw, dtype=np.int64)
        return raw

    def _nac_geometry_digest(self):
        """Digest primitive and replicated geometry, species, and PBC."""
        atoms = self.atoms
        replicated = getattr(self, "_replicated_atoms", None)
        if replicated is not None:
            rep_cell = np.asarray(replicated.cell.array, dtype=np.float64)
            rep_positions = np.asarray(replicated.positions, dtype=np.float64).reshape(-1, 3)
            rep_numbers = np.asarray(replicated.numbers, dtype=np.int64).reshape(-1)
        else:
            rep_cell = np.asarray(self._replicated_cell, dtype=np.float64)
            rep_positions = np.asarray(self.replicated_positions, dtype=np.float64).reshape(-1, 3)
            rep_numbers = np.tile(
                np.asarray(atoms.numbers, dtype=np.int64),
                len(self.replicated_positions),
            )
        return array_digest(
            np.asarray(atoms.positions, dtype=np.float64),
            np.asarray(atoms.cell.array, dtype=np.float64),
            np.asarray(atoms.pbc, dtype=bool),
            np.asarray(atoms.numbers, dtype=np.int64),
            rep_cell,
            rep_positions,
            rep_numbers,
        )

    def _nac_polar_tokens(self):
        """Return digest tokens for Born charges, dielectric tensor, and effective nac_factor."""
        atoms = self.atoms
        if "dielectric" in atoms.info:
            dielectric = array_digest(np.asarray(atoms.info["dielectric"], dtype=np.float64))
        else:
            dielectric = "missing"
        if "charges" in atoms.arrays:
            charges = array_digest(np.asarray(atoms.get_array("charges"), dtype=np.float64))
        else:
            charges = "missing"
        raw_factor = atoms.info.get("nac_factor", units.Hartree * units.Bohr)
        effective_factor = array_digest(np.float64(float(raw_factor)))
        return (dielectric, charges, effective_factor)

    def _qe_interleaved_fc_key(self):
        """Identity of the compact interleaved QE short-range IFC body."""
        atoms = self.atoms
        return _digest_parts(
            [
                source_digest(self),
                str(self.translation_support.digest),
                str(self.supercell_grid.order),
                array_digest(
                    np.asarray(self.supercell_grid.matrix, dtype=np.int64),
                    np.asarray(atoms.positions, dtype=np.float64),
                    np.asarray(atoms.cell.array, dtype=np.float64),
                ),
            ]
        )

    def _get_qe_interleaved_fc(self):
        """Return cached compact QE short-range IFCs, rebuilding when inputs change."""
        key = self._qe_interleaved_fc_key()
        cached = getattr(self, "_qe_interleaved_fc_cache", None)
        if (
            cached is None
            or cached[0] != key
            or getattr(self, "_qe_interleaved_fc", None) is None
        ):
            fc = nac._build_interleaved_fc(self)
            self._qe_interleaved_fc_cache = (key, fc)
            self._qe_interleaved_fc = fc
            return fc
        return cached[1]

    def _nac_short_range_cache_key(self, matrix=None):
        """Unversioned digest of every input to Gonze short-range IFC subtraction."""
        effective_bvk = self._effective_nac_bvk_matrix(matrix)
        return _digest_parts(
            [
                source_digest(self),
                str(self.translation_support.digest),
                str(self.supercell_grid.order),
                array_digest(
                    np.asarray(self.supercell_grid.matrix, dtype=np.int64),
                    np.asarray(self.supercell, dtype=np.int64),
                    np.asarray(effective_bvk, dtype=np.int64),
                ),
                self._nac_geometry_digest(),
                *self._nac_polar_tokens(),
            ]
        )

    def _nac_precomputed_cache_key(self, matrix=None):
        """Unversioned digest of every input to q-independent NAC precomputation."""
        effective_bvk = self._effective_nac_bvk_matrix(matrix)
        qe_header = getattr(self, "_qe_q2r_header", None)
        is_qe = bool(getattr(qe_header, "has_zstar", False))
        parts = [
            "qe_q2r" if is_qe else "gonze_total",
            array_digest(
                np.asarray(self.supercell, dtype=np.int64),
                np.asarray(effective_bvk, dtype=np.int64),
            ),
            self._nac_geometry_digest(),
        ]
        if is_qe:
            parts.append(_nac_qe_header_digest(qe_header))
        else:
            parts.append(array_digest(np.asarray(self.atoms.get_masses(), dtype=np.float64)))
            parts.extend(self._nac_polar_tokens())
        return _digest_parts(parts)

    @property
    def nac_short_range_force_constants(self):
        """Return cached Gonze short-range IFCs for the default BvK grid."""
        return self.get_nac_short_range_force_constants()

    def _refuse_dipole_subtracted_fc(self):
        """Reject short-range IFCs whose matching restoration is unavailable.

        Exactly one dipole term must be removed and restored. A parsed q2r
        header supplies the QE restoration convention; a bare legacy marker
        proves subtraction occurred but does not contain enough native data to
        reconstruct it safely.
        """
        if self.atoms.info.get("dipole_subtracted_fc", False) and not getattr(
            getattr(self, "_qe_q2r_header", None), "has_zstar", False
        ):
            raise NotImplementedError(
                "These force constants are marked as QE dipole-subtracted, but "
                "their native q2r lattice, q-grid, and Ewald metadata are missing. "
                "The QE rigid-ion term cannot be reconstructed safely, while the "
                "generic Gonze path would subtract the dipole part a second time. "
                "Reload the original .fc file through a QE interface, or re-run "
                "q2r.x without epsil and provide dielectric/Born tensors separately "
                "with total force constants."
            )

    def get_nac_short_range_force_constants(self, nac_bvk_supercell_matrix=None):
        """Return convention-correct short-range IFCs for harmonic NAC.

        QE q2r IFCs are already short range, so they are converted only to the
        controller's compact atom-major ordering without another subtraction.
        Total-IFC inputs are converted once through the Gonze
        commensurate-mesh subtraction and cached by their full input key.
        """
        require_full_pbc_for_nac(self.atoms)
        self._refuse_dipole_subtracted_fc()
        matrix = nac.normalize_bvk_supercell_matrix(nac_bvk_supercell_matrix)
        if getattr(getattr(self, "_qe_q2r_header", None), "has_zstar", False):
            # A q2r file written with epsil=.true. already contains QE's
            # short-range IFCs. Do not run Gonze subtraction or share its cache.
            return self._get_qe_interleaved_fc()

        key = self._nac_short_range_cache_key(matrix)
        if key in self._nac_short_range_force_constants_cache:
            return self._nac_short_range_force_constants_cache[key]

        if getattr(self, "storage", "numpy") == "memory":
            force_constants = (
                self.calculate_nac_short_range_force_constants()
                if matrix is None
                else self.calculate_nac_short_range_force_constants(matrix)
            )
            self._nac_short_range_force_constants_cache[key] = force_constants
            return force_constants

        property_name = "nac_short_range_force_constants_" + key
        folder = self.get_folder_from_label("")
        try:
            loaded = self._load_property(property_name, folder, format="numpy")
            logging.info("Loading " + folder + "/" + property_name)
            self._nac_short_range_force_constants_cache[key] = loaded
            return loaded
        except (FileNotFoundError, KeyError):
            logging.info(
                folder
                + "/"
                + property_name
                + " not found in numpy format, calculating "
                + property_name
            )
            if matrix is None:
                force_constants = self.calculate_nac_short_range_force_constants()
            else:
                force_constants = self.calculate_nac_short_range_force_constants(matrix)
            self._save_property(property_name, folder, force_constants, format="numpy")
            self._nac_short_range_force_constants_cache[key] = force_constants
            return force_constants

    def _build_nac_static_data(self, matrix=None):
        """Delegate construction of q-independent NAC physics to the controller."""
        return nac.build_static_data(self, matrix)

    def _build_nac_mapping(self, matrix=None):
        """Build the Wigner--Seitz map for this IFC supercell."""
        return nac.build_mapping(self, matrix)

    def get_nac_precomputed(self, nac_bvk_supercell_matrix=None):
        """Return cached NAC kernel data and any convention-required mapping."""
        require_full_pbc_for_nac(self.atoms)
        self._refuse_dipole_subtracted_fc()
        matrix = nac.normalize_bvk_supercell_matrix(nac_bvk_supercell_matrix)
        key = self._nac_precomputed_cache_key(matrix)
        if key not in self._nac_precomputed_cache:
            static_data = self._build_nac_static_data(matrix)
            if static_data.get("convention") == "qe_q2r":
                # QE q2r IFCs are already short range, but matdyn.x still uses
                # Wigner--Seitz shortest-vector weighting to interpolate their
                # finite-supercell images away from the commensurate mesh. A
                # different BvK lattice would require resampling those IFCs;
                # the defining diagonal matrix is the only supported mapping.
                expected = np.diag(np.asarray(self.supercell, dtype=int))
                if matrix is not None and not np.array_equal(matrix, expected):
                    raise NotImplementedError(
                        "nac_bvk_supercell_matrix cannot remesh QE q2r force "
                        f"constants; expected diag(supercell)={expected.tolist()}, "
                        f"got {matrix.tolist()}"
                    )
                mapping = self._build_nac_mapping(matrix)
            else:
                mapping = self._build_nac_mapping(matrix)
            static_data, mapping = nac.ensure_kernel_cache(static_data, mapping)
            self._nac_precomputed_cache[key] = {
                "static_data": static_data,
                "mapping": mapping,
            }
        return self._nac_precomputed_cache[key]

    def calculate_nac_short_range_force_constants(self, nac_bvk_supercell_matrix=None):
        """Remove the Gonze dipole term once and inverse-transform the remainder.

        Polar q2r inputs bypass this operation because q2r already performed
        the corresponding QE subtraction before writing the IFC body.
        """
        require_full_pbc_for_nac(self.atoms)
        self._refuse_dipole_subtracted_fc()
        if getattr(getattr(self, "_qe_q2r_header", None), "has_zstar", False):
            return self._get_qe_interleaved_fc()
        if "dielectric" not in self.atoms.info or "charges" not in self.atoms.arrays:
            raise ValueError(
                "NAC short-range force constants require atoms.info['dielectric'] "
                "and atoms.arrays['charges']."
            )
        matrix = nac.normalize_bvk_supercell_matrix(nac_bvk_supercell_matrix)
        supercell = self.supercell if matrix is None else matrix
        bundle = self.get_nac_precomputed(matrix)
        static_data = bundle["static_data"]
        mapping = bundle["mapping"]
        qpoints = nac._commensurate_points(supercell, static_data["reciprocal_lattice"])
        dynmats = np.zeros(
            (len(qpoints), len(self.atoms) * 3, len(self.atoms) * 3),
            dtype=np.complex128,
        )
        logging.info(
            "Calculating NAC short-range force constants from "
            + str(len(qpoints))
            + " commensurate q-points."
        )
        fc_full = nac._build_interleaved_fc(self)
        conversion = units.mol / (10 * units.J)
        svecs = mapping.get("phase_svecs", mapping["svecs"])
        fc_full_converted = fc_full * conversion
        for i_q, q_point in enumerate(qpoints):
            dynmat = nac._short_range_dynamical_matrix(
                fc_full_converted,
                q_point,
                svecs,
                mapping["multi"],
                static_data["masses"],
                mapping["s2p_map"],
                mapping["p2s_map"],
                phase_weights=mapping["phase_weights"],
                target_mask=mapping["target_mask"],
            )
            dynmat -= nac._dipole_dipole_dynamical_matrix(
                q_point,
                static_data,
                mapping,
            )
            dynmats[i_q] = (dynmat + dynmat.conj().T) / 2
        return nac._inverse_transform_dynmats_to_force_constants(
            dynmats, qpoints, mapping, static_data["masses"]
        )

    @classmethod
    def from_supercell(cls,
                       atoms: Atoms,
                       grid_type: str,
                       supercell: tuple[int, int, int] = None,
                       value: ArrayLike | None = None,
                       is_acoustic_sum: bool = False,
                       folder: str = "kALDo", translation_support=None, ifc_interpolation_hint=None):
        """Construct an IFC2 container on a physical supercell topology.

        ``supercell`` determines periodic equivalence, whereas
        ``translation_support`` determines the ordered Fourier axis stored by
        ``value``.  They normally coincide for compact finite-displacement
        data but deliberately differ for literal file translations and
        Wigner--Seitz interpolation.
        """
        # acoustic sum rule will be applied later in SecondOrder.__init__ if applicable
        ifc = super().from_supercell(
            atoms=atoms,
            supercell=supercell,
            grid_type=grid_type,
            value=value,
            is_acoustic_sum=is_acoustic_sum,
            folder=folder,
            translation_support=translation_support,
            ifc_interpolation_hint=ifc_interpolation_hint,
        )
        return ifc

    @classmethod
    def load(cls,
             folder: str,
             supercell: tuple[int, int, int] | np.ndarray = (1, 1, 1),
             format: str = "numpy",
             is_acoustic_sum: bool | None = None,
             supercell_matrix: np.ndarray | None = None):
        """
        Load second order force constants from a folder in the given format, used for library internally.

        To load force constants data, ``ForceConstants.from_folder`` is recommended.

        Parameters
        ----------
        folder : str
            Specifies where to load the data files.
        supercell : tuple[int, int, int] or ndarray
            Diagonal repetitions or an integer 3 by 3 supercell matrix for
            the second-order force constants. Matrix topology is currently
            supported by the TDEP loader; other file formats require a
            diagonal three-vector.
            Default: (1, 1, 1)
        format : str
            Format of the second order force constant information being loaded into SecondOrder object.
            Default: 'sparse'
        is_acoustic_sum : bool or None, optional
            If True, apply the acoustic sum rule to the loaded force constants;
            if False, leave them unmodified. When None (default), preserves the
            legacy per-format defaults (True for QE/VASP/ShengBTE loaders,
            False otherwise).
        supercell_matrix : np.ndarray, optional
            Expected 3x3 integer supercell expansion matrix. For TDEP the
            structure files remain authoritative, and a supplied matrix must
            match their inferred (possibly non-diagonal) tiling.
            Default: None

        Returns
        -------
        second_order : SecondOrder object
            A new instance of the SecondOrder class
        """

        qe_vasp_sheng_formats = (
            "vasp-sheng",
            "shengbte",
            "qe-sheng",
            "shengbte-qe",
            "qe-d3q",
            "shengbte-d3q",
            "vasp-d3q",
        )
        effective_asr = (
            format in qe_vasp_sheng_formats
            if is_acoustic_sum is None
            else bool(is_acoustic_sum)
        )

        supplied_matrix = np.asarray(supercell)
        if supplied_matrix.shape == (3, 3) and format != "tdep":
            diagonal = np.diag(supplied_matrix)
            if np.array_equal(supplied_matrix, np.diag(diagonal)):
                # Legacy readers operate on repetition triples. A diagonal
                # matrix carries exactly the same topology and is losslessly
                # normalized here; only genuine non-diagonal topology is
                # unsupported.
                rounded = np.rint(diagonal)
                if not np.allclose(diagonal, rounded, rtol=0, atol=1e-12) or np.any(
                    rounded <= 0
                ):
                    raise ValueError(
                        "diagonal supercell matrix entries must be positive integers"
                    )
                supercell = tuple(int(value) for value in rounded)
            else:
                raise ValueError(
                    f"format={format!r} does not encode a non-diagonal IFC2 "
                    "topology; use format='tdep' or a diagonal supercell"
                )

        match format:
            case "numpy":
                replicated_atoms_file = "replicated_atoms.xyz"
                config_file = os.path.join(folder, replicated_atoms_file)
                replicated_atoms = ase.io.read(config_file, format="extxyz")

                n_replicas = np.prod(supercell)
                n_total_atoms = replicated_atoms.positions.shape[0]
                n_unit_atoms = int(n_total_atoms / n_replicas)
                unit_symbols = []
                unit_positions = []
                for i in range(n_unit_atoms):
                    unit_symbols.append(replicated_atoms.get_chemical_symbols()[i])
                    unit_positions.append(replicated_atoms.positions[i])
                unit_cell = replicated_atoms.cell / supercell

                atoms = Atoms(unit_symbols, positions=unit_positions, cell=unit_cell, pbc=[1, 1, 1])

                _second_order = np.load(os.path.join(folder, "second.npy"), allow_pickle=False)
                second_order = SecondOrder(
                    atoms=atoms,
                    replicated_positions=replicated_atoms.positions,
                    supercell=supercell,
                    value=_second_order,
                    is_acoustic_sum=effective_asr,
                    folder=folder,
                )

            case "eskm" | "lammps":
                dynmat_file = os.path.join(folder, "Dyn.form")
                if format == "eskm":
                    config_file = os.path.join(folder, "CONFIG")
                    replicated_atoms = ase.io.read(config_file, format="dlp4")
                elif format == "lammps":
                    config_file = os.path.join(folder, "replicated_atoms.xyz")
                    replicated_atoms = ase.io.read(config_file, format="extxyz")
                n_replicas = np.prod(supercell)
                n_total_atoms = replicated_atoms.positions.shape[0]
                n_unit_atoms = int(n_total_atoms / n_replicas)
                unit_symbols = []
                unit_positions = []
                for i in range(n_unit_atoms):
                    unit_symbols.append(replicated_atoms.get_chemical_symbols()[i])
                    unit_positions.append(replicated_atoms.positions[i])
                unit_cell = replicated_atoms.cell / supercell

                atoms = Atoms(unit_symbols, positions=unit_positions, cell=unit_cell, pbc=[1, 1, 1])

                _second_order, _ = import_from_files(
                    replicated_atoms=replicated_atoms, dynmat_file=dynmat_file, supercell=supercell
                )
                second_order = SecondOrder(
                    atoms=atoms,
                    replicated_positions=replicated_atoms.positions,
                    supercell=supercell,
                    value=_second_order,
                    is_acoustic_sum=effective_asr,
                    folder=folder,
                )

            case ("vasp-sheng" | "shengbte") | ("qe-sheng" | "shengbte-qe") | ("qe-d3q" | "shengbte-d3q") | "vasp-d3q":
                config_file = os.path.join(folder, "CONTROL")
                try:
                    atoms, supercell, charges = shengbte_io.import_control_file(config_file)
                    if charges is not None:
                        atoms.info['dielectric'] = charges[0, :, :]
                        atoms.set_array('charges', charges[1:, :, :], shape=(3, 3))
                except FileNotFoundError:
                    config_file = os.path.join(folder, "POSCAR")
                    logging.info("Trying to open POSCAR")
                    atoms = ase.io.read(config_file)

                # Create a finite difference object
                # TODO: we need to read the grid type here
                n_replicas = np.prod(supercell)
                n_unit_atoms = atoms.positions.shape[0]
                qe_header = None
                match format:
                    case ("qe-sheng" | "shengbte-qe") | ("qe-d3q" | "shengbte-d3q"):
                        # load QE second order force constant
                        filename = os.path.join(folder, "espresso.ifc2")
                        if not os.path.isfile(filename):
                            raise FileNotFoundError(f"File {filename} not found.")
                        qe_header = qe_io.read_q2r_header(filename)
                        # q2r's header fixes the lattice and atom order used
                        # by every IFC block. Do not let an independently
                        # relaxed CONTROL/POSCAR silently reinterpret them.
                        qe_io.validate_q2r_auxiliary_structure(qe_header, atoms)
                        control_dielectric = atoms.info.get("dielectric")
                        control_charges = (
                            atoms.get_array("charges")
                            if "charges" in atoms.arrays
                            else None
                        )
                        atoms = qe_header.to_ase_atoms(auxiliary=atoms)
                        n_unit_atoms = len(atoms)
                        _second_order, supercell, charges = (
                            qe_io.read_second_order_qe_matrix(
                                filename, header=qe_header
                            )
                        )
                        n_replicas = np.prod(supercell)
                        if qe_header.has_zstar:
                            atoms.info['dielectric'] = charges[0, :, :]
                            atoms.set_array('charges', charges[1:, :, :], shape=(3, 3))
                            # q2r subtracts the dipole-dipole part before the back
                            # transform when the file carries Born charges, so these
                            # force constants are already short-range.
                            atoms.info["dipole_subtracted_fc"] = True
                        elif control_dielectric is not None and control_charges is not None:
                            atoms.info["dielectric"] = control_dielectric
                            atoms.set_array("charges", control_charges, shape=(3, 3))
                        _second_order = _second_order.reshape(
                            (n_unit_atoms, 3, n_replicas, n_unit_atoms, 3)
                        )
                        _second_order = _second_order.transpose(3, 4, 2, 0, 1)
                        # must match the C-order flattening of (t1, t2, t3) in the reshape above
                        grid_type = "C"
                    case _:
                        # load VASP second order force constant
                        filename = os.path.join(folder, "FORCE_CONSTANTS_2ND")
                        if not os.path.isfile(filename):
                            filename = os.path.join(folder, "FORCE_CONSTANTS")
                        if not os.path.isfile(filename):
                            raise FileNotFoundError(f"File {filename} not found.")
                        _second_order = vasp_io.read_second_order_matrix(
                            filename, supercell
                        )
                        _second_order = _second_order.reshape(
                            (n_unit_atoms, 3, n_replicas, n_unit_atoms, 3)
                        )
                        # the reader's replica axis is C-ordered, like the QE
                        # case above; declared together with the vasp-* case in
                        # ThirdOrder.load (see #272 for the QE analogue)
                        grid_type = "C"
                second_order = SecondOrder.from_supercell(
                    atoms=atoms,
                    grid_type=grid_type,
                    supercell=supercell,
                    value=_second_order[np.newaxis, ...],
                    is_acoustic_sum=effective_asr,
                    ifc_interpolation_hint=(
                        "wigner-seitz" if qe_header is not None else None
                    ),
                    folder=folder,
                )
                if qe_header is not None:
                    second_order._qe_q2r_header = qe_header

            case "hiphive":
                filename = "atom_prim.xyz"
                # TODO: add replicated filename in example
                replicated_filename = "replicated_atoms.xyz"
                try:
                    import kaldo.interfaces.hiphive_io as hiphive_io
                except ImportError:
                    logging.error(
                        "In order to use hiphive along with kaldo, hiphive is required. \
                        Please consider installing hihphive. More info can be found at: \
                        https://hiphive.materialsmodeling.org/"
                    )

                atom_prime_file = os.path.join(folder, filename)
                replicated_atom_prime_file = os.path.join(folder, replicated_filename)
                # TODO: Make this independent of replicated file
                atoms = ase.io.read(atom_prime_file)
                try:
                    replicated_atoms = ase.io.read(replicated_atom_prime_file)
                except FileNotFoundError:
                    logging.warning(
                        "Replicated atoms file not found. Please check if the file exists. Using the unit cell atoms instead."
                    )
                    replicated_atoms = atoms * (supercell[0], 1, 1) * (1, supercell[1], 1) * (1, 1, supercell[2])
                # Create a finite difference object
                if "model2.fcs" in os.listdir(folder):
                    _second_order = hiphive_io.import_second_from_hiphive(
                        folder, np.prod(supercell), atoms.positions.shape[0]
                    )
                    second_order = SecondOrder(
                        atoms=atoms,
                        replicated_positions=replicated_atoms.positions,
                        supercell=supercell,
                        value=_second_order,
                        is_acoustic_sum=effective_asr,
                        folder=folder,
                    )

            case "tdep":
                from kaldo.interfaces.tdep_io import (
                    build_nondiag_observable_kwargs,
                    attach_snf_metadata,
                    resolve_tdep_supercell,
                )
                from kaldo.grid import SupercellGrid

                uc, sc, diagonal_supercell = resolve_tdep_supercell(folder, supercell, supercell_matrix)
                fc_file = os.path.join(folder, "infile.forceconstant")

                matrix = np.rint(
                    np.asarray(sc.cell) @ np.linalg.inv(np.asarray(uc.cell))
                ).astype(int)
                physical_grid = SupercellGrid(matrix, order="C")
                d2, support = parse_tdep_forceconstant(
                    fc_file=fc_file,
                    primitive=uc,
                    supercell_grid=physical_grid,
                    return_support=True,
                )
                if diagonal_supercell is None:
                    # Per-pair lattice vectors from the file, not the det(M)
                    # congruence classes: exact at commensurate q either way,
                    # but only the per-pair table matches TDEP/phonopy/ALAMODE
                    # between commensurate points (issue #297).
                    kw = build_nondiag_observable_kwargs(uc, sc)
                    mapping = kw.pop("_mapping")
                    second_order = SecondOrder(
                        value=d2,
                        is_acoustic_sum=effective_asr,
                        folder=folder,
                        translation_support=support,
                        **kw,
                    )
                    return attach_snf_metadata(second_order, mapping)

                supercell = diagonal_supercell
                second_order = SecondOrder.from_supercell(
                    atoms=uc,
                    supercell=supercell,
                    grid_type="C",
                    value=d2,
                    is_acoustic_sum=effective_asr,
                    folder=folder,
                    translation_support=support,
                )

            case "gpumd":
                from kaldo.interfaces import gpumd_io
                meta = gpumd_io.read_gpumd_fc(folder)
                apply_asr = effective_asr and not meta["acoustic_sum_applied"]
                second_order = SecondOrder.from_supercell(
                    atoms=meta["atoms"],
                    grid_type=meta["grid_order"],
                    supercell=meta["supercell"],
                    value=meta["fc2"],
                    is_acoustic_sum=apply_asr,
                    folder=folder,
                )

            case _:
                raise ValueError(f"{format} is not a valid format")

        return second_order


    @property
    def dynmat(self):
        try:
            return self._dynmat
        except AttributeError:
            self._dynmat = self.calculate_dynmat()
            return self._dynmat

    def calculate(self, calculator=None, delta_shift=1e-3, is_storing=True, is_verbose=False, n_workers=1,
                  scratch_dir=None, keep_scratch=False, use_symmetry=False, symprec=1e-5, symmetrize=True):
        """
        Calculate second-order force constants with finite differences.

        This is the method typically reached through ``fc.second.calculate(...)``.
        It can either load an existing ``second.npy`` from ``self.folder`` when
        ``is_storing`` is enabled, or compute the harmonic force constants from
        the current structure and calculator.

        See the *Parallel runs with ML calculators* section of the
        ForceConstants documentation for the recommended pattern when
        running ML calculators (Orb, MACE, MatterSim, CPUNEP) in
        parallel: define a no-arg factory function at module top level
        and pass it (without parentheses) as ``calculator``.

        Parameters
        ----------
        calculator : callable or ASE Calculator instance or None
            For serial runs, pass an ASE Calculator instance (the existing
            kaldo idiom). For parallel runs, pass a callable that returns
            a fresh ASE Calculator: a class with a no-arg constructor, a
            top-level factory function, ``functools.partial``, etc. Each
            worker invokes the callable once to build its own isolated
            calculator. If None, ``replicated_atoms`` must already have
            a calculator attached.
        delta_shift : float, optional
            Finite-difference displacement in Angstrom. The default
            ``1e-3`` is tuned for analytical calculators (EMT, LAMMPS).
            ML potentials in float32 (Orb, MACE, MatterSim, ...) need
            ``1e-2`` or larger because float32 force noise (~1e-7 eV/Å)
            divided by a tiny delta produces FC noise that swamps the
            physics. A warning fires when ``delta_shift < 1e-2`` and the
            calculator looks ML-based.
            Default: 1e-3
        is_storing : bool, optional
            If True, try to load an existing result from ``self.folder`` first
            and save newly computed data after the calculation.
            Default: True
        is_verbose : bool, optional
            If True, log per-atom progress information.
            Default: False
        n_workers : int or None, optional
            Number of worker processes used for the displaced-atom finite-
            difference tasks. ``1`` runs serially, ``None`` uses all available
            workers. Each worker is capped to one OpenMP / MKL / OpenBLAS
            thread so that calculators with internal multithreading (PyNEP,
            torch CPU, numpy+MKL) don't oversubscribe. Override by setting
            ``OMP_NUM_THREADS`` / ``MKL_NUM_THREADS`` in the environment
            before invoking.
            Default: 1
        scratch_dir : str or None, optional
            Optional scratch directory for atom-by-atom intermediate files used
            for recovery of interrupted calculations. Pass an explicit path to
            override. Pass an empty string ``''`` to disable scratch files and
            fall back to in-memory accumulation.
            Default: ``{folder}/second_order`` when ``self.folder`` is set,
            ``n_workers > 1``, and ``use_symmetry=False``. With
            ``use_symmetry=True`` the auto-default is suppressed (the two
            modes are mutually incompatible — see the ``use_symmetry``
            docstring below).
        keep_scratch : bool, optional
            If True, keep scratch files after successful assembly.
            Default: False
        use_symmetry : bool, optional
            If True, use the crystal spacegroup to reduce the number of
            atoms displaced by the FD method. Only spacegroup operations
            compatible with the supercell shape are used (e.g. an in-plane
            subgroup for slab supercells). Requires a diagonal integer
            supercell expansion. Not compatible with ``scratch_dir`` —
            pass ``scratch_dir=None`` (the default) when enabling.
            Default: False
        symprec : float, optional
            precision for symmetry using spglib.
            Default: 1e-5
        symmetrize : bool, optional
            If True, project freshly computed force constants onto the
            space-group-invariant subspace (full-group average). Exact
            force constants are a fixed point, so this only removes
            finite-difference noise and symmetry violations from
            potentials that do not exactly respect the crystal symmetry
            (e.g. rotationally unconstrained ML potentials). Skipped
            with a warning when the symmetry analysis is unavailable.
            Force constants loaded from ``self.folder`` are never
            re-projected. Default: True
        """
        if is_parallel(n_workers):
            validate_parallel_calculator(calculator, method='SecondOrder.calculate')
        maybe_warn_ml_delta_shift(calculator, delta_shift, method='SecondOrder.calculate')
        atoms = self.atoms
        replicated_atoms = self.replicated_atoms
        # Attach the calculator instance to replicated_atoms once and skip the
        # per-atom rebind in _compute_iat_second. Some calculator libraries
        # require a calculator to stay bound to a single atoms object.
        if n_workers == 1 and calculator is not None and not callable(calculator):
            replicated_atoms.calc = calculator
            worker_calculator = None
        else:
            worker_calculator = calculator
        # Auto-resolve the default scratch directory only for parallel runs;
        # serial stays in memory to avoid creating unexpected directories.
        # use_symmetry is incompatible with scratch_dir (calculate_second
        # raises ValueError on the combo), so don't auto-assign in that case.
        if (scratch_dir is None and self.folder and is_parallel(n_workers)
                and not use_symmetry):
            scratch_dir = os.path.join(self.folder, 'second_order')
        elif scratch_dir == '':
            scratch_dir = None

        if is_storing:
            try:
                self.value = SecondOrder.load(
                    folder=self.folder, supercell=self.supercell, format="numpy", is_acoustic_sum=self.is_acoustic_sum
                ).value

            except FileNotFoundError:
                logging.info("Second order not found. Calculating.")
                self.value = calculate_second(
                    atoms,
                    replicated_atoms,
                    delta_shift,
                    is_verbose=is_verbose,
                    n_workers=n_workers,
                    calculator=worker_calculator,
                    scratch_dir=scratch_dir,
                    keep_scratch=keep_scratch,
                    use_symmetry=use_symmetry,
                    symprec=symprec,
                )
                if symmetrize:
                    self.value = try_symmetrize_ifc(2, self.value, atoms, self.supercell, symprec)
                self.save("second")
                if calculator is not None:
                    self.replicated_atoms.calc = calculator() if callable(calculator) else calculator
                self.replicated_atoms.get_forces()
                ase.io.write(self.folder + "/replicated_atoms.xyz", self.replicated_atoms, "extxyz")
            else:
                logging.info("Reading stored second")
        else:
            self.value = calculate_second(
                atoms,
                replicated_atoms,
                delta_shift,
                is_verbose=is_verbose,
                n_workers=n_workers,
                calculator=worker_calculator,
                scratch_dir=scratch_dir,
                keep_scratch=keep_scratch,
                use_symmetry=use_symmetry,
                symprec=symprec,
            )
            if symmetrize:
                self.value = try_symmetrize_ifc(2, self.value, atoms, self.supercell, symprec)
        if self.is_acoustic_sum:
            self.value = acoustic_sum_rule(self.value)
        self._ifc2_digest_cache = None

    def symmetrize(self, symprec=1e-5):
        """Project the stored force constants onto the space-group-invariant subspace.

        See kaldo.controllers.displacement.symmetrize_ifc_second. Invalidates
        the cached dynamical matrix. Diagonal supercells only.
        """
        from kaldo.controllers.displacement import symmetrize_ifc_second
        if getattr(self, '_snf_mapping', None) is not None:
            # The projector interprets self.supercell as an (nx, ny, nz) grid;
            # the SNF-linearized (n_rep, 1, 1) form would silently symmetrize
            # against the wrong replica lattice.
            raise NotImplementedError(
                'symmetrize() supports diagonal supercells only; this observable '
                'was loaded on a non-diagonal (SNF) replica mapping.'
            )
        self.value = symmetrize_ifc_second(self.value, self.atoms, self.supercell, symprec)
        self._ifc2_digest_cache = None
        try:
            del self._dynmat
        except AttributeError:
            pass

    def calculate_dynmat(self):
        evtotenjovermol = units.mol / (10 * units.J)
        mass = self.atoms.get_masses()
        shape = self.value.shape
        log_size(shape, float, name="dynmat")
        dynmat = self.value * 1 / np.sqrt(mass[np.newaxis, :, np.newaxis, np.newaxis, np.newaxis, np.newaxis])
        dynmat /= np.sqrt(mass[np.newaxis, np.newaxis, np.newaxis, np.newaxis, :, np.newaxis])
        return torch.as_tensor(dynmat * evtotenjovermol, dtype=torch.float64, device="cpu")


