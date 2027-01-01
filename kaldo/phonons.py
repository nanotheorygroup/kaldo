"""
kaldo
Anharmonic Lattice Dynamics

"""

import copy
import functools
import os
import warnings

from kaldo.storable import (
    FOLDER_NAME,
    LAZY_PREFIX,
    Storable,
    _get_storage_format,
    frequency_filter_components,
    is_calculated,
    lazy_property,
    pbc_components,
)
from kaldo.helpers.logger import log_size
from kaldo.grid import QGrid
from kaldo.observables.forceconstant import (
    require_full_pbc_for_nac,
    validate_ifc_interpolation,
)
from kaldo.observables.harmonic_with_q import (
    HarmonicWithQ,
    degenerate_groups,
    resolve_ifc_interpolation,
    signed_frequency,
)
from kaldo.observables.harmonic_with_q_temp import HarmonicWithQTemp, CLASSICAL_HBAR_SCALE, temperature_label
from kaldo.forceconstants import ForceConstants
import kaldo.controllers.anharmonic as aha
from kaldo.controllers.amorphous_projection import (
    LINEWIDTH_PRECISIONS,
    glass_ps_and_gamma,
    require_nonzero_occupations,
    stream_amorphous_ps_and_gamma,
    validate_amorphous_sigma,
)
from kaldo.controllers.amorphous_qhgk import FluxStore
import torch
import kaldo.controllers.isotopic as isotopic
from concurrent.futures import as_completed
from kaldo.parallel import dispatch_with_resume, get_executor
from scipy import stats
import numpy as np
from scipy.integrate import trapezoid
from numpy.typing import ArrayLike
import ase.units as units
from kaldo.helpers.tools import timeit
from kaldo.helpers.logger import get_logger

logging = get_logger()

_LINEWIDTHS_LABEL = (
    '<temperature>/<statistics>/<third_bandwidth>/<broadening_shape>/<broadening_kernel>/<is_balanced>/'
    '<use_q_symmetry>/<linewidth_precision>'
)
# Lazy properties that Phonons.at_conditions shares between temperatures and statistics.
_SAME_AT_ANY_CONDITION = (
    'frequency', 'physical_mode', 'participation_ratio', 'velocity', '_eigensystem', 'eigenvalues',
    'isotopic_bandwidth', 'zero_point_harmonic_energy', '_sparse_phase_and_potential'
)

# Constants
GAMMA_TO_THZ = 1e11 * units.mol * (units.mol / (10 * units.J)) ** 2
THZ_TO_MEV = units.J * units._hbar * 2 * np.pi * 1e15


def _get_ir_kgrid_data(atoms, kpts, grid_type='C'):
    """
    Compute the IBZ mapping and per-equivalent-kpoint column-permutation tables
    using spglib, aligned with kALDo's k-point ordering.

    Parameters
    ----------
    atoms : ASE Atoms
        Primitive unit cell.
    kpts : array-like (3,)
        k-point mesh dimensions.
    grid_type : str
        kALDo grid ordering ('C' or 'F').

    Returns
    -------
    ir_mapping : np.ndarray (n_k_points,)
        ir_mapping[ik] = index of the IBZ representative for k-point ik.
    krot_perm : list of (np.ndarray or None), length n_k_points
        For IBZ representatives: None.
        For non-IBZ ik: int array (n_k_points,) where krot_perm[ik][ik']
        is the index of S^{-1}·q_{ik'}, where S is the rotation mapping
        q_{ir_mapping[ik]} to q_{ik}.
    ibz_indices : list of int
        Sorted list of IBZ representative k-point indices.
    krot_cart : list of (np.ndarray or None), length n_k_points
        For IBZ representatives: None.
        For non-IBZ ik: (3, 3) float array, the Cartesian rotation matrix R
        such that v(q_ik) = R @ v(q_irr) for any vector quantity (e.g. velocity).
    """
    try:
        import spglib
    except ImportError:
        raise ImportError(
            "spglib is required for q-space symmetry reduction. "
            "Install with: pip install spglib"
        )

    kpts_arr = np.asarray(kpts, dtype=int)
    n_k_points = int(np.prod(kpts_arr))
    grid = QGrid(tuple(kpts_arr), order=grid_type)

    # Integer grid coordinates (0..Ni-1) and fractional equivalents.
    k_indices = grid.addresses  # (n_k_points, 3) int
    q_fracs = k_indices / kpts_arr.astype(float)  # (n_k_points, 3) in [0,1)

    # Build spglib structure tuple.
    cell = atoms.cell[:]
    scaled_pos = atoms.get_scaled_positions()
    numbers = atoms.get_atomic_numbers()
    spg_struct = (cell, scaled_pos, numbers)

    # --- IBZ mapping via spglib -------------------------------------------
    spg_mapping, spg_grid_address = spglib.get_ir_reciprocal_mesh(
        kpts_arr.tolist(), spg_struct, is_shift=[0, 0, 0], is_time_reversal=True)

    # spg_grid_address[i] contains integer coords in [0, Ni).
    # Build a map from spglib's linear index to kALDo's linear index.
    spg_to_kaldo = np.empty(n_k_points, dtype=int)
    for i_spg, addr in enumerate(spg_grid_address):
        addr_w = np.asarray(addr, dtype=int) % kpts_arr
        spg_to_kaldo[i_spg] = int(np.ravel_multi_index(addr_w, kpts_arr.tolist(), order=grid_type))

    ir_mapping = np.empty(n_k_points, dtype=int)
    for i_spg in range(n_k_points):
        ik = spg_to_kaldo[i_spg]
        ik_irr = spg_to_kaldo[int(spg_mapping[i_spg])]
        ir_mapping[ik] = ik_irr

    ibz_indices = sorted(set(ir_mapping.tolist()))

    # --- Rotation permutation tables for gamma-tensor replication -----------
    # Symmetry operations: R is a (3,3) integer matrix in fractional real-space.
    # Action on fractional reciprocal-space coords: k' = (R^{-1})^T k.
    # Inverse of that action: k = R^T k'.  (since ((R^{-1})^T)^{-1} = R^T)
    sym = spglib.get_symmetry(spg_struct)
    rotations_frac = sym['rotations']   # (n_ops, 3, 3) integer

    def _apply_rot_to_mesh(R_mat):
        """
        Apply integer rotation matrix R_mat (3,3) to every fractional k-point
        and return the array of resulting mesh indices.
        """
        # (R_mat @ q.T).T = q @ R_mat.T for each row-vector q.
        q_rot = q_fracs @ R_mat.T        # (n_k_points, 3)
        q_rot = q_rot % 1.0
        # Collapse floating-point values sitting just below 1.0 to 0.
        q_rot[np.abs(q_rot - 1.0) < 1e-9] = 0.0
        q_int = np.round(q_rot * kpts_arr).astype(int) % kpts_arr
        return np.ravel_multi_index(q_int.T, kpts_arr.tolist(), order=grid_type)

    # For each non-IBZ k-point ik, find the rotation S in reciprocal space
    # (= (R^{-1})^T) that maps q_{ir_mapping[ik]} to q_{ik}, then store:
    #   krot_perm : permutation of the full mesh by S^{-1} = R^T (for gamma tensor)
    #   krot_cart : 3x3 Cartesian rotation matrix R_cart = A @ R @ A^{-1}
    #               where A = cell.T, for rotating vector quantities (e.g. velocity).
    krot_perm = [None] * n_k_points
    krot_cart = [None] * n_k_points
    A = cell.T                      # columns are lattice vectors
    A_inv = np.linalg.inv(A)

    for ik in range(n_k_points):
        ik_irr = ir_mapping[ik]
        if ik == ik_irr:
            continue

        q_irr = q_fracs[ik_irr]
        q_target = q_fracs[ik]

        found = False
        for R in rotations_frac:
            # Compute (R^{-1})^T = round(inv(R))^T acting on q_irr.
            R_inv = np.round(np.linalg.inv(R)).astype(int)
            R_recip = R_inv.T  # (R^{-1})^T
            q_test = R_recip @ q_irr
            q_test = q_test % 1.0
            q_test[np.abs(q_test - 1.0) < 1e-9] = 0.0
            if np.allclose(q_test, q_target, atol=1e-9):
                # S^{-1} = R^T applied to the full mesh gives the permutation.
                krot_perm[ik] = _apply_rot_to_mesh(R.T)
                # Cartesian rotation: R acts on fractional real-space coords,
                # so R_cart = A @ R @ A^{-1} transforms Cartesian vectors.
                krot_cart[ik] = A @ R @ A_inv
                found = True
                break

        if not found:
            # Time-reversal fallback: q_ik = -R_recip · q_irr (mod 1).
            # spglib's get_ir_reciprocal_mesh(is_time_reversal=True) identifies
            # q and -R_recip·q as equivalent for any rotation R in the point
            # group. The R = I case (q_ik = -q_irr) is the most common, but for
            # non-centrosymmetric crystals where -I is not a point group
            # rotation, equivalence may require the composition of a non-trivial
            # rotation with time reversal.
            # Γ(-R_recip·q,μ;q',μ') = Γ(q,μ;-R_recip·q',μ'), so permuting the
            # k'-axis by q'→-R_recip·q' (mesh permutation by -R.T) correctly
            # replicates the gamma tensor. Velocity is odd under inversion and
            # transforms as v(-R_recip·q) = -R_cart · v(q), so R_cart = -A·R·A⁻¹.
            for R in rotations_frac:
                R_inv = np.round(np.linalg.inv(R)).astype(int)
                R_recip = R_inv.T
                q_neg = (-R_recip @ q_irr) % 1.0
                q_neg[np.abs(q_neg - 1.0) < 1e-9] = 0.0
                if np.allclose(q_neg, q_target, atol=1e-9):
                    krot_perm[ik] = _apply_rot_to_mesh(-R.T)
                    krot_cart[ik] = -(A @ R @ A_inv)
                    found = True
                    break

        if not found:
            raise RuntimeError(
                f"No spglib symmetry operation found mapping IBZ k-point "
                f"{ik_irr} to k-point {ik}. "
                "Ensure the k-mesh is commensurate with the crystal symmetry."
            )

    return ir_mapping, krot_perm, ibz_indices, krot_cart


def _compute_kpoint_projection(
    index_k,
    n_modes,
    n_k_points,
    omega,
    physical_mode,
    evect_np,
    third_sparse_data,
    chi_k_np,
    velocity_np,
    cell_inv,
    kpts,
    broadening_shape,
    broadening_kernel,
    sigma_mode_np,
    third_bandwidth,
    hbar,
    n_translations,
    is_sparse,
    kpoint_maps,
):
    """Project both three-phonon channels for every mode at one q point.

    ``third_sparse_data`` and ``chi_k_np`` already share the selected IFC3
    translation support of length ``n_translations``. For each initial branch,
    exact reciprocal-grid arithmetic supplies the momentum partner q'', the
    broadening kernel selects energy-conserving ``(q',mu',mu'')`` triplets,
    and :func:`kaldo.controllers.anharmonic.sparse_potential_mu` contracts the
    corresponding IFC3 matrix elements.

    All arguments are NumPy objects or scalars so this function can run in a
    process worker. PyTorch tensors are local to the worker and are converted
    back to ``(indices, values, dense_shape)`` payloads before the process
    boundary. The result contains one ``(phase, potential)`` pair per initial
    branch, each with decay and absorption entries (or ``None`` when no
    physical triplet survives the energy window).
    """
    device = aha.get_torch_device()
    with torch.inference_mode():
        evect_t = torch.as_tensor(evect_np, dtype=torch.complex128, device=device)
        second_minus = evect_t.conj()
        chi_k_t = torch.as_tensor(chi_k_np, dtype=torch.complex128, device=device)
        second_minus_chi = chi_k_t.conj()
        velocity_t = torch.as_tensor(velocity_np, dtype=torch.float64, device=device)
        omega_t = torch.as_tensor(omega, dtype=torch.float64, device=device)
        sigma_mode_t = (
            torch.as_tensor(sigma_mode_np, dtype=torch.float64, device=device)
            if sigma_mode_np is not None else None
        )

        if is_sparse:
            rows, cols, data, shape = third_sparse_data
            third_t = aha.build_csr_tensor(rows, cols, data, shape, device)
        else:
            third_t = torch.as_tensor(third_sparse_data, dtype=torch.complex128, device=device)

        # Precompute channel-only quantities once across all mu at this q point.
        channel_cache = []
        for is_plus in (0, 1):
            index_kpp_full = torch.as_tensor(
                kpoint_maps[(index_k, is_plus)], dtype=torch.long, device=device
            )
            second, second_chi = (
                (evect_t, chi_k_t) if is_plus else (second_minus, second_minus_chi)
            )
            second_T = second.transpose(1, 2).contiguous()
            third_ev = evect_t[index_kpp_full].conj()
            third_chi = chi_k_t[index_kpp_full].conj()
            chi_prod = (second_chi.unsqueeze(2) * third_chi.unsqueeze(1)).reshape(
                n_k_points, n_translations * n_translations
            )
            if third_bandwidth:
                sigma_shared = torch.tensor(third_bandwidth, dtype=torch.float64, device=device)
            elif broadening_kernel == "tdep":
                sigma_shared = None
            else:
                sigma_shared = aha.calculate_broadening_shengbte(
                    velocity_t, cell_inv, kpts, index_kpp_full
                )
            channel_cache.append((index_kpp_full, second_T, third_ev, chi_prod, sigma_shared))

        results = []
        for mu in range(n_modes):
            nu_single = index_k * n_modes + mu
            if not physical_mode[index_k, mu]:
                results.append(([None, None], [None, None]))
                continue

            # Contract the initial mode leg once and share across decay/absorption.
            # Sparse crystal rows are pre-permuted into (t1, t2, m1, m2) order.
            if is_sparse:
                third_nu = aha.spmm_real_complex(
                    third_t, evect_t[index_k, :, mu:mu + 1]
                ).reshape(n_translations * n_translations, n_modes * n_modes)
            else:
                third_nu = (
                    torch.tensordot(evect_t[index_k, :, mu], third_t, dims=([0], [0]))
                    .reshape(n_translations, n_modes, n_translations, n_modes)
                    .permute(0, 2, 1, 3)
                    .reshape(n_translations * n_translations, n_modes * n_modes)
                )

            phase_list = []
            potential_list = []
            for is_plus in (0, 1):
                index_kpp_full, second_T, third_ev, chi_prod, sigma_shared = channel_cache[is_plus]
                if sigma_shared is not None:
                    sigma_t = sigma_shared
                else:
                    sigma_t = aha.combine_sigma_triplet_tdep(
                        sigma_mode_t, int(index_k), int(mu), index_kpp_full
                    )

                dirac_delta_result = aha.calculate_dirac_delta_crystal(
                    omega_t, physical_mode, sigma_t, broadening_shape,
                    index_kpp_full, index_k, mu, is_plus, n_k_points, n_modes,
                )
                if not dirac_delta_result:
                    phase_list.append(None)
                    potential_list.append(None)
                    continue

                potential_result = aha.sparse_potential_mu(
                    nu_single,
                    evect_t,
                    dirac_delta_result,
                    index_k,
                    mu,
                    n_k_points,
                    n_modes,
                    is_plus,
                    is_sparse,
                    index_kpp_full,
                    chi_k_t,
                    second_minus,
                    second_minus_chi,
                    third_t,
                    n_translations,
                    omega_t,
                    hbar,
                    third_nu=third_nu,
                    chi_prod=chi_prod,
                    second_T=second_T,
                    third_ev=third_ev,
                )
                phase_list.append(Phonons._sparse_tensor_to_numpy(dirac_delta_result))
                potential_list.append(Phonons._sparse_tensor_to_numpy(potential_result))

            results.append((phase_list, potential_list))
    return results


def _save_kpoint_projection(output_dir, index_k, results):
    """Save per-k-point projection results to disk."""
    save_dict = {}
    for mu, (phase_list, pot_list) in enumerate(results):
        for ip, (phase, pot) in enumerate(zip(phase_list, pot_list)):
            prefix = f'mu{mu}_ip{ip}'
            if phase is not None:
                indices, values, dense_shape = phase
                save_dict[f'{prefix}_phase_indices'] = indices
                save_dict[f'{prefix}_phase_values'] = values
                save_dict[f'{prefix}_phase_shape'] = np.array(dense_shape)
            if pot is not None:
                indices, values, dense_shape = pot
                save_dict[f'{prefix}_pot_indices'] = indices
                save_dict[f'{prefix}_pot_values'] = values
                save_dict[f'{prefix}_pot_shape'] = np.array(dense_shape)
    save_dict['n_modes'] = np.array(len(results))
    np.savez(os.path.join(output_dir, f'kpt_{index_k:05d}.npz'), **save_dict)
    # Sentinel is written by dispatch_with_resume after this returns.


def _load_kpoint_projection(output_dir, index_k, n_modes):
    """Load per-k-point projection results from disk."""
    path = os.path.join(output_dir, f'kpt_{index_k:05d}.npz')
    with np.load(path, allow_pickle=False) as data:
        results = []
        for mu in range(n_modes):
            phase_list = []
            pot_list = []
            for ip in range(2):
                prefix = f'mu{mu}_ip{ip}'
                phase_key = f'{prefix}_phase_indices'
                if phase_key in data:
                    phase_list.append((
                        data[f'{prefix}_phase_indices'],
                        data[f'{prefix}_phase_values'],
                        tuple(data[f'{prefix}_phase_shape']),
                    ))
                else:
                    phase_list.append(None)
                pot_key = f'{prefix}_pot_indices'
                if pot_key in data:
                    pot_list.append((
                        data[f'{prefix}_pot_indices'],
                        data[f'{prefix}_pot_values'],
                        tuple(data[f'{prefix}_pot_shape']),
                    ))
                else:
                    pot_list.append(None)
            results.append((phase_list, pot_list))
    return results


class Phonons(Storable):
    """
    The Phonons object exposes all the phononic properties of a system by manipulation
    of the quantities passed into the ForceConstant object. The arguments passed in here
    reflect assumptions to be made about the macroscopic system e.g. the temperature, or
    whether the system is amorphous or a nanowire.
    The ForceConstants, and temperature are the only two required parameters, though we
    highly recommend the switch controlling whether to use quantum/classical statistics
    (``is_classic``) and the number of k-points to consider (``kpts``).
    For most users, you will not need to access any Phonon object functions directly
    , but only reference an attribute (e.g. Phonons.frequency). Please check out the
    examples for details on our recommendations for retrieving, and plotting data.

    Parameters
    ----------
    forceconstants : ForceConstants
        Contains all the information about the system and the derivatives
        of the potential energy.
    temperature : float
        Defines the temperature of the simulation
        Units: K
    is_classic : bool
        Specifies if the system is treated with classical or quantum
        statistics.
        Default: False
    kpts : (int, int, int)
        Defines the number of k points to use to create the k mesh
        Default: (1, 1, 1)
    min_frequency : float
        Ignores all phonons with frequency below ``min_frequency``
        Units: Thz
        Default: 0.
    max_frequency : float
        Ignores all phonons with frequency above ``max_frequency``
        Units: THz
        Default: None
    third_bandwidth : float
        Defines the width of the energy conservation smearing in the phonons
        scattering calculation. If ``None`` the width is calculated
        dynamically. Otherwise the input value corresponds to the width.
        Units: THz
        Default: None
    broadening_shape : string
        Defines the algorithm to use for line-broadening when enforcing
        energy conservation rules for three-phonon scattering.
        Options: 'gauss', 'lorentz' and 'triangle'.
        Default: ``'gauss'``
    broadening_kernel : string
        Chooses how the adaptive σ of the energy-conservation δ is computed
        when ``third_bandwidth`` is ``None``.

        * ``'shengbte'`` (default): per-pair σ from the velocity difference
          projected on the reciprocal basis, as in
          bitbucket.org/sousaw/shengbte/src (`base_sigma` in
          ``Src/config.f90``). NOT invariant under the crystal point group
          on degenerate modes — see ``calculate_broadening_shengbte``.
        * ``'tdep'``: per-mode σ from the mode speed (using the U(d)-invariant
          subspace RMS speed ``sqrt(Tr(V · V) / d)`` and group-averaged
          baseline clamp on degenerate subspaces), combined as
          ``σ_triplet = √(σ₁² + σ₂² + σ₃²)``. Ported from
          github.com/tdep-developers/tdep (`adaptive_sigma` in
          ``src/libolle/type_qpointmesh_integrationweights.f90``,
          triplet combination in
          ``src/thermal_conductivity_2023/phononevents_gaussian.f90``).
          Gauge-invariant and symmetry-consistent across orbit-equivalent
          k-points. Recommended when using ``use_q_symmetry=True``.

        Default: ``'shengbte'``
    smearing_prefactor : float
        TDEP ``scale`` parameter. Only used when ``broadening_kernel='tdep'``.
        Default: ``1.0``
    folder : string
        Specifies where to store the data files.
        Default: ``'output'``.
    storage : string
        Defines the strategy used to store observables. The ``default`` strategy
        stores formatted text files for most harmonic properties but relies on
        numpy arrays for large arrays like the gamma tensor. The ``memory`` option
        doesn't generate any output except what is printed in your script.
        Options: ``'default'``, ``'formatted'``, ``'numpy'``, ``'memory'``, ``'hdf5'``
        Default: ``'formatted'``
    grid_type : string
        Specifies whether the atoms in the replicated system were repeated using
        a C-like index ordering which changes the last axis the fastest or
        FORTRAN-like index ordering which changes the first index fastest.
        Options: ``'C'``, ``'F'``
        Default: ``'C'``
    is_balanced : bool
        Enforce detailed balance when calculating anharmonic properties. Useful for
        simulations where it may be difficult to get a sufficiently dense k-point grid.
        Default: False
    linewidth_precision : string
        Number format of the matrix products that project the third-order force
        constants of a glass onto its vibrations. ``'fp32'`` is several times
        faster on most cards; squares and sums stay in double precision, so
        only rounding changes. One exception: force constants that change
        when their atoms are exchanged, by up to 1.2e-7 (relative), count as
        symmetric. That is an approximation, and it is logged. The number
        limits the asymmetry, not the error of a linewidth, which can be
        larger for single vibrations. ``'fp64'`` always calculates exactly.
        ``'fp32'`` exists for the phase space and the linewidths of
        amorphous systems with ``is_balanced=False``.
        Options: ``'fp64'``, ``'fp32'``
        Default: ``'fp64'``
    ifc_interpolation : str or None, optional
        Selects how real-space force constants are interpolated to arbitrary
        q. ``"auto"`` lets each source keep its own convention: pair-dependent
        Wigner--Seitz images for compact periodic data and QE q2r, literal
        translations for TDEP and for ShengBTE third order, and the native
        gauge for QE d3q third order. ``"wigner-seitz"`` applies pair-dependent
        Wigner--Seitz images to every source and requires periodic boundary
        conditions in all three directions. ``"periodic"`` selects the
        historical direct-periodic diagnostic and cannot be combined with
        active NAC. With partial or no periodicity, literal file translations
        are preserved for both IFC orders, unhinted compact IFCs fall back to
        the periodic representation with a one-time warning, and explicit
        Wigner--Seitz interpolation or active NAC raises an error.
        Default: None, which resolves to ``"auto"``.
    is_unfolding : bool
        Backward-compatible alias for ``ifc_interpolation="wigner-seitz"``.
        Combining ``is_unfolding=True`` with ``ifc_interpolation="periodic"``
        raises ``ValueError``; combining it with ``"auto"`` or
        ``"wigner-seitz"`` selects Wigner--Seitz interpolation.
        Despite the name, it does not unfold a phonon band structure.
        Default: False
    is_nac : bool or None, optional
        Controls the harmonic long-range correction. ``None`` automatically
        activates it when the loaded atoms have a dielectric tensor and
        nonzero Born effective charges. ``False`` explicitly evaluates the
        NAC-off model; ``True`` requires complete polar metadata.
        Default: None
    g_factor : (n_atoms) array , optional
        It contains the isotopic g factor for each atom of the unit cell.
        The g factor is the relative mass variance of an element's natural isotopic distribution.
        More reference can be found: M. Berglund, M.E. Wieser, Isotopic compositions of the elements 2009 (IUPAC technical report), Pure Appl. Chem. 83 (2011) 397–410.
        When left to None, the g factors are downloaded from the NIST database, falling back to the
        bundled legacy copy of that database when the network is unreachable. Elements without a
        usable natural isotopic composition in either source (such as Tc and Pm) raise a ValueError,
        so pass this argument explicitly to study them.
        Default: None
    is_symmetrizing_frequency : bool, optional
        Reserved compatibility option. It is retained in the public
        constructor but is not currently applied to computed frequencies.
        Default: False
    is_antisymmetrizing_velocity : bool, optional
        Reserved compatibility option. It is retained in the public
        constructor but is not currently applied to computed velocities.
        Default: False
    include_isotopes: bool, optional.
        Defines if you want to include isotopic scattering bandwidths.
        Default: False.
    iso_speed_up: bool, optional.
        Defines if you want to truncate the energy-conservation delta
        in the isotopic scattering computation. Default is True.
    is_nw: bool, optional
        Treat the four lowest Gamma modes as the acoustic subspace of a
        nanowire (one longitudinal, one torsional, and two flexural modes).
        This flag does not define partial periodic boundary conditions,
        restrict IFC image searches to a wire axis, select a conductivity
        component, or assign an effective cross-sectional area. True
        partially periodic IFC interpolation is not currently implemented.
        Default: False
    n_workers : int, optional
        Number of worker processes used for per-q projection calculations.
        Set to 1 for serial execution.
        Default: 1
    projection_output_dir : str, optional
        Directory used for restartable per-q projection checkpoints. If it is
        omitted, completed per-q results are retained in memory instead.
        Checkpoints are separated into clean subdirectories by reciprocal mesh,
        grid order, NAC state, explicit interpolation mode, frequency filter
        bounds, and broadening settings. Use a separate directory whenever
        force constants, structure, atomic masses, or polar/NAC inputs change.
        Default: None
    nac_bvk_supercell_matrix : array-like (3, 3), optional
        Born--von Karman grid used by the harmonic long-range correction.
        It must describe the defining force-constant supercell because NAC
        remeshing is not implemented. The same value is propagated to
        frequencies, eigenvectors, thermodynamics, and transport. NAC is active
        when the loaded atoms contain both a dielectric tensor and nonzero Born
        effective charges; this argument does not enable it.
        Default: None
    nac_q_direction : array-like (3,), optional
        Reduced reciprocal direction used to evaluate the non-analytic term
        exactly at Gamma, where it depends on the approach direction.
        Default: (1, 0, 0)
    use_q_symmetry : bool, optional
        Reduce the per-k-point projection cost by computing only the
        irreducible Brillouin zone (IBZ) representatives via spglib and
        replicating the gamma tensor to symmetry-equivalent k-points. The
        speedup equals the IBZ reduction factor (e.g. ~7x for Si diamond
        on a 3x3x3 mesh).

        Limitations to be aware of:

        * Per-cell gamma tensor entries Γ[(k, μ), (k', μ')] are only
          replicated along the k' axis. Within a degenerate subspace at
          k' the μ' index is not rotated, so individual matrix elements
          can split between swapped μ' modes. Marginal sums
          Γ_total[k, μ] = Σ_{k', μ'} Γ[(k, μ), (k', μ')] remain correct
          and are what the BTE conductivity kernel uses.
        * Per-mode phase_space, bandwidth, and Γ-tensor diagonals carry a
          documented gauge artifact with the default ShengBTE broadening
          kernel across orbit-equivalent k-points (eigenvectors are
          basis-dependent within degenerate subspaces); with adaptive
          broadening results differ from the full-BZ run at the O(0.5%)
          level on Si 3x3x3. Use ``broadening_kernel='tdep'`` for strict
          per-mode invariance.
        Default: False

    Returns
    -------
    Phonons Object
    """
    
    # Define storage formats for phonon properties
    # This encapsulates the storage strategy within the class
    _store_formats = {
        'physical_mode': 'formatted',
        'frequency': 'formatted',
        'participation_ratio': 'formatted',
        'velocity': 'formatted',
        'heat_capacity': 'formatted',
        'population': 'formatted',
        'bandwidth': 'formatted',
        'phase_space': 'formatted',
        'diffusivity': 'numpy',
        'flux': 'numpy',
        '_dynmat_derivatives': 'numpy',
        '_eigensystem': 'numpy',
        '_ps_and_gamma': 'numpy',
        '_ps_gamma_and_gamma_tensor': 'numpy',
        '_generalized_diffusivity': 'numpy'
    }

    def __init__(self,
                 forceconstants: ForceConstants,
                 temperature: float | None = None,
                 *,
                 is_classic: bool = False,
                 kpts: tuple[int, int, int] = (1, 1, 1),
                 min_frequency: float = 0.,
                 max_frequency: float | None = None,
                 third_bandwidth: float | None = None,
                 broadening_shape: str = "gauss",
                 broadening_kernel: str = "shengbte",
                 smearing_prefactor: float = 1.0,
                 folder: str = FOLDER_NAME,
                 storage: str = "formatted",
                 grid_type: str = "C",
                 is_balanced: bool = False,
                 linewidth_precision: str = "fp64",
                 is_unfolding: bool = False,
                 g_factor: ArrayLike = None,
                 is_symmetrizing_frequency: bool = False, 
                 is_antisymmetrizing_velocity: bool = False,
                 include_isotopes: bool = False,
                 iso_speed_up: bool = True,
                 is_nw: bool = False,
                 n_workers: int = 1,
                 projection_output_dir: str | None = None,
                 use_q_symmetry: bool = False,
                 is_nac: bool | None = None,
                 nac_bvk_supercell_matrix=None,
                 nac_q_direction=(1, 0, 0),
                 ifc_interpolation: str | None = None,
                 _ifc_interpolation: str | None = None,
                 **kwargs):
        if kwargs:
            warnings.warn(
                f"Phonons ignores unknown keyword arguments {sorted(kwargs)}; "
                "passing them will raise TypeError in a future release.",
                FutureWarning, stacklevel=2,
            )
        self.forceconstants = forceconstants
        if n_workers is not None and n_workers < 1:
            raise ValueError(f"n_workers must be >= 1 or None, got {n_workers}")
        self.n_workers = n_workers
        self.projection_output_dir = projection_output_dir
        self.is_classic = is_classic
        if temperature is not None:
            self.temperature = float(temperature)
        self.folder = folder
        self.kpts = np.array(kpts)
        self._grid_type = grid_type
        self._reciprocal_grid = QGrid(tuple(self.kpts), order=self._grid_type)
        if ifc_interpolation is not None:
            validate_ifc_interpolation(ifc_interpolation)
        if _ifc_interpolation is not None:
            validate_ifc_interpolation(_ifc_interpolation, name="_ifc_interpolation")
        if ifc_interpolation is not None and _ifc_interpolation is not None:
            if ifc_interpolation != _ifc_interpolation:
                raise ValueError(
                    f"ifc_interpolation={ifc_interpolation!r} and the "
                    f"compatibility alias _ifc_interpolation="
                    f"{_ifc_interpolation!r} disagree; pass only "
                    "ifc_interpolation."
                )
            _ifc_interpolation = None
        if _ifc_interpolation is not None:
            # 2.3.0 compatibility: the private alias selects the mode directly,
            # even when is_unfolding=True is also passed.
            selected = _ifc_interpolation
        elif ifc_interpolation is not None:
            if bool(is_unfolding) and ifc_interpolation == "periodic":
                raise ValueError(
                    "is_unfolding=True requests Wigner-Seitz interpolation "
                    "and contradicts ifc_interpolation='periodic'; pass only "
                    "one of them."
                )
            if bool(is_unfolding) and ifc_interpolation == "auto":
                selected = "wigner-seitz"
            else:
                selected = ifc_interpolation
        else:
            selected = "wigner-seitz" if bool(is_unfolding) else "auto"
        self.is_unfolding = bool(is_unfolding)
        self.ifc_interpolation = selected
        if is_nac is not None and not isinstance(is_nac, (bool, np.bool_)):
            raise TypeError(
                "is_nac must be True, False, or None for automatic detection"
            )
        self.is_nac = None if is_nac is None else bool(is_nac)
        self._nac_requested = self.is_nac
        if self.ifc_interpolation != "auto":
            logging.info("Using IFC interpolation mode %s.", self.ifc_interpolation)
        self.min_frequency = min_frequency
        self.max_frequency = max_frequency
        self.broadening_shape = broadening_shape
        valid_kernels = ("shengbte", "tdep")
        if broadening_kernel not in valid_kernels:
            raise ValueError(
                f"broadening_kernel={broadening_kernel!r} not in {valid_kernels}"
            )
        self.broadening_kernel = broadening_kernel
        self.smearing_prefactor = float(smearing_prefactor)
        self.is_nw = is_nw
        self.third_bandwidth = third_bandwidth
        self.storage = storage
        self.is_symmetrizing_frequency = is_symmetrizing_frequency
        self.is_antisymmetrizing_velocity = is_antisymmetrizing_velocity
        self.is_balanced = is_balanced
        self.nac_bvk_supercell_matrix = nac_bvk_supercell_matrix
        self.nac_q_direction = nac_q_direction
        self.atoms = self.forceconstants.atoms
        second_atoms = self.forceconstants.second.atoms
        born_charges = (
            second_atoms.get_array("charges")
            if "charges" in second_atoms.arrays
            else None
        )
        has_polar_data = (
            "dielectric" in second_atoms.info
            and born_charges is not None
            and born_charges.ndim == 3
            and born_charges.shape[-2:] == (3, 3)
            and np.any(np.abs(born_charges) > 1.0e-8)
        )
        self._has_polar_data = has_polar_data
        if (
            self.ifc_interpolation == "periodic"
            and self.is_nac is not False
            and has_polar_data
        ):
            raise ValueError(
                "the periodic interpolation diagnostic cannot be used with "
                "active NAC; set is_nac=False for a periodic-path diagnostic."
            )
        if self.ifc_interpolation == "auto":
            self.ifc_interpolation_resolved = (
                "wigner-seitz"
                if self.is_nac is not False and has_polar_data
                else resolve_ifc_interpolation(
                    self.forceconstants.second, self.ifc_interpolation
                )
            )
        else:
            self.ifc_interpolation_resolved = self.ifc_interpolation
        self.supercell = np.array(self.forceconstants.supercell)
        self.n_k_points = int(np.prod(self.kpts))
        self.n_atoms = self.forceconstants.n_atoms
        self.n_modes = self.forceconstants.n_modes
        self.n_phonons = self.n_k_points * self.n_modes
        self.linewidth_precision = self._validate_linewidth_precision(linewidth_precision)
        self._flux_store = None  # shared by the objects of at_conditions
        self.g_factor = g_factor
        self.include_isotopes = include_isotopes
        self.iso_speed_up = iso_speed_up
        self.use_q_symmetry = use_q_symmetry

        # Warn when combining IBZ replication with the ShengBTE broadening
        # kernel: ShengBTE's per-pair σ is not invariant under the crystal
        # point group on degenerate modes, so the per-cell Γ tensor and
        # per-mode phase_space / bandwidth values carry a documented gauge
        # artifact across orbit-equivalent k-points (up to ~13% on Si 3×3×3).
        # Marginal sums (Γ_total[k, μ], Σ_μ phase_space[k, μ]) are still
        # correct; the TDEP kernel (broadening_kernel='tdep') gives per-mode
        # invariance to machine precision.
        if (self._use_q_symmetry and self.broadening_kernel == "shengbte"
                and not self.third_bandwidth):
            logging.warning(
                "use_q_symmetry=True with broadening_kernel='shengbte' "
                "produces per-mode phase_space / bandwidth / gamma-tensor "
                "values that are NOT symmetry-invariant across orbit-"
                "equivalent k-points (gauge artifact in degenerate "
                "subspaces). Marginal sums remain correct. For strict "
                "per-mode invariance use broadening_kernel='tdep'."
            )

    @property
    def use_q_symmetry(self):
        """Whether symmetry replication is active for the anharmonic projection."""
        return self._use_q_symmetry

    @use_q_symmetry.setter
    def use_q_symmetry(self, value):
        self._use_q_symmetry = bool(value)

    def _resolve_use_q_symmetry(self):
        """Validate ``use_q_symmetry`` against loaded IFC3 support, downgrading if unsupported."""
        if not self._use_q_symmetry:
            return False
        third = getattr(self.forceconstants, "_third", None)
        if third is None or getattr(third, "value", None) is None:
            return self._use_q_symmetry
        interpolation = third.get_interpolation(self.ifc_interpolation)
        if interpolation.support.size != third.n_replicas:
            logging.warning(
                "use_q_symmetry is not yet validated for an IFC3 "
                "translation support expanded beyond the physical "
                "supercell classes (%d translations, %d classes): "
                "falling back to the full q-point grid for the "
                "anharmonic projection.",
                interpolation.support.size,
                third.n_replicas,
            )
            self._use_q_symmetry = False
        return self._use_q_symmetry

    def _has_fixed_third_bandwidth(self):
        """Return whether an explicit fixed third_bandwidth overrides adaptive sigma."""
        tb = self.third_bandwidth
        if tb is None:
            return False
        if isinstance(tb, np.ndarray) or np.ndim(tb) > 0:
            return bool(np.any(tb))
        return bool(tb)

    def _broadening_kernel_cache_component(self):
        """Return the path component for adaptive non-default broadening kernels.

        Returns ``None`` for default ShengBTE or when an explicit
        ``third_bandwidth`` overrides adaptive broadening, matching the worker
        branch in :func:`_compute_kpoint_projection`. For adaptive TDEP, emits
        ``kern_tdep`` (plus a prefactor suffix when ``smearing_prefactor != 1.0``).
        """
        if self._has_fixed_third_bandwidth() or self.broadening_kernel == "shengbte":
            return None
        if self.broadening_kernel == "tdep":
            component = "kern_tdep"
            if self.smearing_prefactor != 1.0:
                component += "_sp" + repr(float(self.smearing_prefactor))
            return component
        return "kern_" + str(self.broadening_kernel)

    def _projection_resume_dir(self):
        """Return the physical-parameter resume directory under ``projection_output_dir``."""
        if self.projection_output_dir is None:
            return None
        parts = [
            self.projection_output_dir,
            f"{int(self.kpts[0])}_{int(self.kpts[1])}_{int(self.kpts[2])}",
        ]
        if self._grid_type != "C":
            parts.append("grid_" + str(self._grid_type))
        if self._nac_requested is False:
            parts.append("nac_off")
        elif self.is_nac is True or (self.is_nac is None and self._has_polar_data):
            parts.append("nac")
        parts.extend(pbc_components(self))
        if self.ifc_interpolation == "periodic":
            parts.append("periodic")
        elif self.ifc_interpolation == "wigner-seitz":
            parts.append("wigner_seitz")
        parts.extend(frequency_filter_components(self))
        if self.broadening_shape != "gauss":
            parts.append("br_" + str(self.broadening_shape))
        if self._has_fixed_third_bandwidth():
            parts.append("tb_" + str(float(np.mean(self.third_bandwidth))))
        else:
            kernel_component = self._broadening_kernel_cache_component()
            if kernel_component is not None:
                parts.append(kernel_component)
        return os.path.join(*parts)

    def _get_folder_path_components(self, label):
        """Get folder path components for Phonons-specific attributes."""
        components = []
        
        if '<temperature>' in label and hasattr(self, 'temperature'):
            components.append(temperature_label(self.temperature))
            
        if '<statistics>' in label:
            if self.is_classic:
                components.append('classic')
            else:
                components.append('quantum')
                
        if '<third_bandwidth>' in label and self.third_bandwidth is not None:
            components.append('tb_' + str(np.mean(self.third_bandwidth)))
            
        if '<include_isotopes>' in label and self.include_isotopes:
            components.append('isotopes')

        if '<use_q_symmetry>' in label:
            # An anharmonic label implies IFC3 work; resolving the object here
            # lets the supported-topology downgrade settle before the storage
            # path is fixed.
            self.forceconstants.third
            if self._resolve_use_q_symmetry():
                components.append('qsym')

        # broadening_shape and is_balanced both affect the anharmonic
        # scattering integrand. Only emit a path component when the value
        # differs from the default ('gauss' / False) so existing user
        # caches stay at the same paths.
        if '<broadening_shape>' in label and self.broadening_shape != 'gauss':
            components.append('br_' + str(self.broadening_shape))

        # broadening_kernel (and its smearing prefactor) change the adaptive
        # sigma whenever no explicit fixed third_bandwidth is active. Only emit
        # a component for non-default adaptive kernels so existing ShengBTE and
        # fixed-width caches keep their paths.
        if '<broadening_kernel>' in label:
            component = self._broadening_kernel_cache_component()
            if component is not None:
                components.append(component)

        if '<is_balanced>' in label and self.is_balanced:
            components.append('balanced')

        if '<linewidth_precision>' in label and self.linewidth_precision != 'fp64':
            components.append(self.linewidth_precision)

        return components

    def _load_formatted_property(self, property_name, name):
        """Override formatted loading for Phonons-specific properties"""
        if property_name == 'physical_mode':
            loaded = super()._load_formatted_property(property_name, name)
            if loaded.ndim == 1 and loaded.size == self.n_k_points * self.n_modes:
                loaded = loaded.reshape((self.n_k_points, self.n_modes))
            return np.round(loaded, 0).astype(bool)
        else:
            return super()._load_formatted_property(property_name, name)
    
    def _save_formatted_property(self, property_name, name, data):
        """Override formatted saving for Phonons-specific properties"""
        if property_name == 'physical_mode':
            fmt = '%d'
            np.savetxt(name + '.dat', data, fmt=fmt, header=str(data.shape))
        elif property_name == 'velocity':
            fmt = '%.18e'
            for alpha in range(3):
                np.savetxt(name + '_' + str(alpha) + '.dat', data[..., alpha], fmt=fmt, 
                          header=str(data[..., 0].shape))
        else:
            # Use default implementation for other properties
            super()._save_formatted_property(property_name, name, data)



    @lazy_property(label='')
    def physical_mode(self):
        """
        Calculate physical modes. Non-physical modes are the first 3 modes of q=(0, 0, 0)
        (first 4 for ``is_nw=True``), any mode with nonpositive frequency (``<= 0``), and
        all modes outside ``[min_frequency, max_frequency]``.

        Returns
        -------
        physical_mode : np array(n_k_points, n_modes)
            bool
        """
        q_points = self._reciprocal_grid.fractional_points
        physical_mode = np.zeros((self.n_k_points, self.n_modes), dtype=bool)

        for ik in range(len(q_points)):
            q_point = q_points[ik]
            phonon = HarmonicWithQ(
                q_point=q_point,
                second=self.forceconstants.second,
                distance_threshold=self.forceconstants.distance_threshold,
                folder=self.folder,
                storage=self.storage,
                is_nw=self.is_nw,
                ifc_interpolation=self.ifc_interpolation,
                is_amorphous=self._is_amorphous,
                is_nac=self.is_nac,
                nac_bvk_supercell_matrix=self.nac_bvk_supercell_matrix,
                nac_q_direction=self.nac_q_direction,
            )

            physical_mode[ik] = phonon.physical_mode
        physical_mode[self.frequency <= 0] = False
        if self.min_frequency is not None:
            physical_mode[self.frequency < self.min_frequency] = False
        if self.max_frequency is not None:
            physical_mode[self.frequency > self.max_frequency] = False
        return physical_mode


    @lazy_property(label='')
    def frequency(self):
        """Calculate phonons frequency

        Returns
        -------
        frequency : np array(n_k_points, n_modes)
             frequency in THz
        """
        if self._is_amorphous and self._has_eigensystem:
            return signed_frequency(self._eigensystem[:, 0])
        q_points = self._reciprocal_grid.fractional_points
        frequency = np.zeros((self.n_k_points, self.n_modes))

        for ik in range(len(q_points)):
            q_point = q_points[ik]
            phonon = HarmonicWithQ(
                q_point=q_point,
                second=self.forceconstants.second,
                distance_threshold=self.forceconstants.distance_threshold,
                folder=self.folder,
                storage=self.storage,
                is_nw=self.is_nw,
                ifc_interpolation=self.ifc_interpolation,
                is_amorphous=self._is_amorphous,
                is_nac=self.is_nac,
                nac_bvk_supercell_matrix=self.nac_bvk_supercell_matrix,
                nac_q_direction=self.nac_q_direction,
            )

            frequency[ik] = phonon.frequency

        return frequency


    @lazy_property(label='')
    def participation_ratio(self):
        """
        Calculates the participation ratio of each normal mode. Participation ratio's
        represent the fraction of atoms that are displaced meaning a value of 1 corresponds
        to translation. Defined by equations in DOI: 10.1103/PhysRevB.53.11469

        Returns
        -------
        participation_ratio : np array(n_k_points, n_modes)
             atomic participation
        """
        q_points = self._reciprocal_grid.fractional_points
        participation_ratio = np.zeros((self.n_k_points, self.n_modes))
        for ik in range(len(q_points)):
            q_point = q_points[ik]
            phonon = HarmonicWithQ(
                q_point=q_point,
                second=self.forceconstants.second,
                distance_threshold=self.forceconstants.distance_threshold,
                folder=self.folder,
                storage=self.storage,
                is_nw=self.is_nw,
                ifc_interpolation=self.ifc_interpolation,
                is_amorphous=self._is_amorphous,
                is_nac=self.is_nac,
                nac_bvk_supercell_matrix=self.nac_bvk_supercell_matrix,
                nac_q_direction=self.nac_q_direction,
            )

            participation_ratio[ik] = phonon.participation_ratio

        return participation_ratio


    def _make_harmonic_with_q(self, q_point):
        return HarmonicWithQ(
            q_point=q_point,
            second=self.forceconstants.second,
            distance_threshold=self.forceconstants.distance_threshold,
            folder=self.folder,
            storage=self.storage,
            is_nw=self.is_nw,
            ifc_interpolation=self.ifc_interpolation,
            is_amorphous=self._is_amorphous,
            is_nac=self.is_nac,
            nac_bvk_supercell_matrix=self.nac_bvk_supercell_matrix,
            nac_q_direction=self.nac_q_direction,
        )

    def _compute_velocity_and_deg_blocks(self):
        q_points = self._reciprocal_grid.fractional_points
        velocity = np.zeros((self.n_k_points, self.n_modes, 3), dtype=np.float64)
        if self._is_amorphous:
            for ik, q_point in enumerate(q_points):
                phonon = self._make_harmonic_with_q(q_point)
                velocity[ik] = phonon.velocity
            return velocity, []

        deg_blocks = []
        for ik, q_point in enumerate(q_points):
            phonon = self._make_harmonic_with_q(q_point)
            vel_q, q_blocks = phonon._calculate_velocity_and_deg_blocks()
            velocity[ik] = vel_q[0]
            for group, v_block in q_blocks:
                deg_blocks.append((ik, group, v_block))
        return velocity, deg_blocks

    @lazy_property(label='')
    def velocity(self):
        """
        Calculates the velocity using Hellmann-Feynman theorem.

        Returns
        -------
        velocity : np.array(n_k_points, n_unit_cell * 3, 3)
             velocity in 100m/s or A/ps
        """
        velocity, deg_blocks = self._compute_velocity_and_deg_blocks()
        self._deg_blocks_cache = (self.get_folder_from_label(''), deg_blocks)
        return velocity

    @property
    def _degenerate_velocity_blocks(self):
        """Return compact ``[(ik, group_slice, v_block), ...]`` for degenerate crystalline groups."""
        if self._is_amorphous:
            return []
        cache_key = self.get_folder_from_label('')
        cached = getattr(self, '_deg_blocks_cache', None)
        if cached is not None and cached[0] == cache_key:
            return cached[1]

        vel_format = _get_storage_format(self, 'velocity')
        if not is_calculated('velocity', self, label='', format=vel_format):
            _ = self.velocity
            cached = getattr(self, '_deg_blocks_cache', None)
            if cached is not None and cached[0] == cache_key:
                return cached[1]

        frequency = self.frequency
        q_points = self._reciprocal_grid.fractional_points
        deg_blocks = []
        for ik, q_point in enumerate(q_points):
            if not any(g.stop - g.start > 1 for g in degenerate_groups(frequency[ik])):
                continue
            phonon = self._make_harmonic_with_q(q_point)
            _, q_blocks = phonon._calculate_velocity_and_deg_blocks()
            for group, v_block in q_blocks:
                deg_blocks.append((ik, group, v_block))
        self._deg_blocks_cache = (cache_key, deg_blocks)
        return deg_blocks

    def _velocity_rms(self):
        """Return U(d)-invariant per-mode RMS speed ``sqrt(Tr(V . V) / d)`` in A/ps."""
        vel = np.asarray(self.velocity, dtype=np.float64)
        rms = np.linalg.norm(vel, axis=-1)
        for ik, group, v_block in self._degenerate_velocity_blocks:
            d_g = group.stop - group.start
            speed_sq = float(np.einsum("amn,anm->", v_block, v_block).real) / d_g
            rms[ik, group] = np.sqrt(max(speed_sq, 0.0))
        return rms


    @lazy_property(label='')
    def _eigensystem(self):
        """
        Calculate the eigensystems, for each k point in k_points.

        Returns
        -------
        _eigensystem : np.array(n_k_points, n_unit_cell * 3 + 1, n_unit_cell * 3)
            eigensystem is calculated for each k point, the three dimensional array
            records the eigenvalues in the first column of the second dimension.

            If the system is not amorphous, these values are stored as complex numbers.
        """
        type = complex if (not self._is_amorphous) else float
        q_points = self._reciprocal_grid.fractional_points
        shape = (self.n_k_points, self.n_modes + 1, self.n_modes)
        log_size(shape, name='eigensystem', type=type)
        eigensystem = np.zeros(shape, dtype=type)
        for ik in range(len(q_points)):
            q_point = q_points[ik]
            phonon = HarmonicWithQ(
                q_point=q_point,
                second=self.forceconstants.second,
                distance_threshold=self.forceconstants.distance_threshold,
                folder=self.folder,
                storage=self.storage,
                is_nw=self.is_nw,
                ifc_interpolation=self.ifc_interpolation,
                is_amorphous=self._is_amorphous,
                is_nac=self.is_nac,
                nac_bvk_supercell_matrix=self.nac_bvk_supercell_matrix,
                nac_q_direction=self.nac_q_direction,
            )

            eigensystem[ik] = phonon._eigensystem

        return eigensystem


    @lazy_property(label='<temperature>/<statistics>')
    def heat_capacity(self):
        """
        Calculate the heat capacity for each k point in k_points and each mode.
        If classical, it returns the Boltzmann constant in J/K. If quantum it returns the derivative of the
        Bose-Einstein weighted by each phonons energy
        :math:`c_\\mu = k_B \\frac{\\nu_\\mu^2}{ \\tilde T^2} n_\\mu (n_\\mu + 1)`, 
        where the frequency :math:`\\nu` and the temperature :math:`\\tilde T` are in THz.

        Returns
        -------
        c_v : np.array(n_k_points, n_modes)
            heat capacity in J/K for each k point and each mode
        """
        q_points = self._reciprocal_grid.fractional_points
        c_v = np.zeros((self.n_k_points, self.n_modes))
        for ik in range(len(q_points)):
            q_point = q_points[ik]
            phonon = HarmonicWithQTemp(
                q_point=q_point,
                second=self.forceconstants.second,
                distance_threshold=self.forceconstants.distance_threshold,
                folder=self.folder,
                storage=self.storage,
                temperature=self.temperature,
                is_classic=self.is_classic,
                is_nw=self.is_nw,
                ifc_interpolation=self.ifc_interpolation,
                is_amorphous=self._is_amorphous,
                is_nac=self.is_nac,
                nac_bvk_supercell_matrix=self.nac_bvk_supercell_matrix,
                nac_q_direction=self.nac_q_direction,
                min_frequency=self.min_frequency,
                max_frequency=self.max_frequency,
                frequency=self._known_frequency(ik),
            )
            c_v[ik] = phonon.heat_capacity
        mask = self.physical_mode.reshape(c_v.shape)
        return np.where(mask, c_v, 0.0)


    @lazy_property(label='<temperature>/<statistics>')
    def heat_capacity_2d(self):
        """
        Calculate the generalized 2d heat capacity for each k point in k_points and each mode.
        If classical, it returns the Boltzmann constant in W/m/K.

        Returns
        -------
        heat_capacity_2d : np.array(n_k_points, n_modes, n_modes)
            heat capacity in W/m/K for each k point and each modes couple.
        """
        q_points = self._reciprocal_grid.fractional_points
        shape = (self.n_k_points, self.n_modes, self.n_modes)
        log_size(shape, name='heat_capacity_2d', type=float)
        heat_capacity_2d = np.zeros(shape)
        for ik in range(len(q_points)):
            q_point = q_points[ik]
            phonon = HarmonicWithQTemp(
                q_point=q_point,
                second=self.forceconstants.second,
                distance_threshold=self.forceconstants.distance_threshold,
                folder=self.folder,
                storage=self.storage,
                temperature=self.temperature,
                is_classic=self.is_classic,
                is_nw=self.is_nw,
                ifc_interpolation=self.ifc_interpolation,
                is_amorphous=self._is_amorphous,
                is_nac=self.is_nac,
                nac_bvk_supercell_matrix=self.nac_bvk_supercell_matrix,
                nac_q_direction=self.nac_q_direction,
                min_frequency=self.min_frequency,
                max_frequency=self.max_frequency,
            )

            heat_capacity_2d[ik] = phonon.heat_capacity_2d
        mask = self.physical_mode.reshape((self.n_k_points, self.n_modes))
        return np.where(mask[:, :, np.newaxis] & mask[:, np.newaxis, :], heat_capacity_2d, 0.0)


    @lazy_property(label='<temperature>/<statistics>')
    def population(self):
        """
        Calculate the phonons population for each k point in k_points and each mode.
        If quantum, it returns the Bose-Einstein distribution.
        If classical, it returns the equipartition occupation k_B*T/(hbar*omega)
        scaled by the internal 1/CLASSICAL_HBAR_SCALE convention, minus 1/2
        (see kaldo.observables.harmonic_with_q_temp); the convention factors
        cancel in the scattering rates, so bandwidth and conductivity are
        unaffected, but the array itself is not the physical occupation.

        Returns
        -------
        population : np.array(n_k_points, n_modes)
            population for each k point and each mode
        """
        q_points = self._reciprocal_grid.fractional_points
        population = np.zeros((self.n_k_points, self.n_modes))
        for ik in range(len(q_points)):
            q_point = q_points[ik]
            phonon = HarmonicWithQTemp(
                q_point=q_point,
                second=self.forceconstants.second,
                distance_threshold=self.forceconstants.distance_threshold,
                folder=self.folder,
                storage=self.storage,
                temperature=self.temperature,
                is_classic=self.is_classic,
                is_nw=self.is_nw,
                ifc_interpolation=self.ifc_interpolation,
                is_amorphous=self._is_amorphous,
                is_nac=self.is_nac,
                nac_bvk_supercell_matrix=self.nac_bvk_supercell_matrix,
                nac_q_direction=self.nac_q_direction,
                min_frequency=self.min_frequency,
                max_frequency=self.max_frequency,
                frequency=self._known_frequency(ik),
            )

            population[ik] = phonon.population
        mask = self.physical_mode.reshape(population.shape)
        return np.where(mask, population, 0.0)

    @lazy_property(label='<temperature>/<statistics>')
    def free_energy(self):
        """
        Harmonic free energy, already Brillouin-zone averaged,
        returned in eV per mode.

        Quantum (``is_classic=False``, default)::

            F = k_B T ln(1 - exp(-hbar*omega/(k_B T))) + hbar*omega/2

        Classical (``is_classic=True``)::

            F = k_B T ln(hbar*omega / (k_B T))

        where ``omega = 2*pi*frequency`` (rad/s). The classical form has no
        zero-point energy.

        Returns
        -------
        ndarray
            Free energy array with shape matching frequency array. Non-physical modes
            (including acoustic modes at Gamma point and modes with imaginary frequencies)
            have zero free energy in the returned array.

        Notes
        -----
        - Quantum at T=0: only the zero-point energy contributes
        - Classical at T=0 is undefined (``ln`` singularity); zeros are returned
          with a warning
        - Modes with imaginary frequencies (negative frequency values) are automatically
          excluded and will trigger a warning, as they may indicate structural instability
        """
        # At T=0, quantum F = ZPE only; classical F is undefined
        if self.temperature == 0:
            if self.is_classic:
                logging.warning(
                    "Classical harmonic free energy is undefined at T=0; returning zeros."
                )
                return np.zeros_like(self.frequency)
            return self.zero_point_harmonic_energy

        # Distinguish tiny Gamma acoustic numerical roundoff from genuine unstable modes.
        # Because frequencies are sorted ascending, an imaginary optical mode at Gamma sorts
        # into the first n_acoustic slots and pushes a zero acoustic mode into [n_acoustic:].
        q_points = self._reciprocal_grid.fractional_points
        gamma_acoustic = np.zeros(self.frequency.shape, dtype=bool)
        gamma_extra_nonpos = False
        n_acoustic = 4 if self.is_nw else 3
        roundoff_tol_thz = 1e-3
        for ik, q_point in enumerate(q_points):
            if (q_point == [0, 0, 0]).all():
                gamma_acoustic[ik, :n_acoustic] = True
                if np.any(self.frequency[ik, n_acoustic:] <= 0.0):
                    gamma_extra_nonpos = True

        neg_mask = self.frequency < 0
        unstable_mask = neg_mask & ~gamma_acoustic
        acoustic_neg = neg_mask & gamma_acoustic
        if np.any(unstable_mask) or (np.any(acoustic_neg) and gamma_extra_nonpos):
            n_neg = int(np.sum(neg_mask))
            min_freq = float(np.min(self.frequency[neg_mask]))
            logging.warning(
                f"Found {n_neg} modes with imaginary frequencies (min {min_freq:.3e} THz), "
                f"including unstable modes outside the Gamma acoustic exclusions. "
                f"These modes will be excluded from free energy calculation. "
                f"This may indicate structural instability."
            )
        elif np.any(acoustic_neg & (self.frequency < -roundoff_tol_thz)):
            min_acoustic = float(np.min(self.frequency[acoustic_neg]))
            logging.warning(
                f"Gamma acoustic modes have sizeable negative frequencies "
                f"(min {min_acoustic:.3e} THz), which may indicate acoustic sum "
                f"rule violation or structural instability. They remain excluded."
            )
        elif np.any(acoustic_neg):
            min_acoustic = float(np.min(self.frequency[acoustic_neg]))
            logging.info(
                f"Excluded {int(np.sum(acoustic_neg))} Gamma acoustic modes with small "
                f"negative numerical roundoff (min {min_acoustic:.3e} THz)."
            )

        physical = self.physical_mode.reshape(self.frequency.shape)
        valid_modes = physical & (self.frequency > 0)
        kBT_J = units._k * self.temperature
        omega = self.frequency * 2.0 * np.pi * 1.0e12

        if self.is_classic:
            # F = k_B T ln(hbar omega / k_B T) per mode (eV), then BZ-average
            ln_term = np.zeros_like(self.frequency)
            ln_term[valid_modes] = np.log(
                units._hbar * omega[valid_modes] / kBT_J
            )
            f_cell = (kBT_J / units._e) * ln_term
            return f_cell / self.n_k_points

        x_vals = units._hbar * omega / kBT_J
        ln_term = np.zeros_like(x_vals)
        # Only calculate for physical modes with positive frequencies
        # This avoids both log(0) for low frequencies and log(negative) for imaginary frequencies
        ln_term[valid_modes] = np.log1p(-np.exp(-x_vals[valid_modes]))  # ln(1 − e^{-x})

        # Thermal contribution: k_B*T*ln(1 - exp(-hbar*omega/(k_B*T))) in eV
        thermal_part_eV = (kBT_J / units._e) * ln_term

        # Zero-point energy: use the existing method to avoid code duplication (in eV)
        zpe_part = self.zero_point_harmonic_energy * self.n_k_points

        # Combine thermal and zero-point energy contributions
        f_cell = thermal_part_eV + zpe_part
        return f_cell / self.n_k_points

    @property
    def _thermodynamic_modes(self):
        """Boolean mask of modes that enter the thermodynamic sums:
        physical modes with positive (real) frequencies. Shared by
        free_energy and zero_point_harmonic_energy so their exclusions
        cannot diverge."""
        return self.physical_mode.reshape(self.frequency.shape) & (self.frequency > 0)

    @lazy_property(label='')
    def zero_point_harmonic_energy(self):
        """
        Harmonic zero-point energy, Brillouin-zone averaged,
        returned in eV per mode.

        Non-physical modes and modes with imaginary (negative) frequencies
        contribute zero, matching the ``free_energy`` contract; summing
        hbar*omega/2 over imaginary modes would otherwise poison the total
        with negative spurious contributions on unstable structures.

        This is a quantum quantity (hbar*omega/2); it has no classical
        counterpart and ``free_energy`` with ``is_classic=True`` does not
        include it.
        """
        zpe_cell = np.zeros_like(self.frequency)
        valid = self._thermodynamic_modes
        zpe_cell[valid] = 0.5 * units._hbar * self.frequency[valid] * 2.0 * np.pi * 1.0e12 / units._e
        return zpe_cell / self.n_k_points


    @lazy_property(label='<temperature>/<statistics>/<third_bandwidth>/<broadening_shape>/<broadening_kernel>/<is_balanced>/<include_isotopes>/<use_q_symmetry>/<linewidth_precision>')
    def bandwidth(self):
        """
        Calculate the phonons bandwidth, the inverse of the lifetime, for each k point in k_points and each mode.

        Returns
        -------
        bandwidth : np.array(n_k_points, n_modes)
            bandwidth for each k point and each mode
        """
        gamma = self.anharmonic_bandwidth
        if self.include_isotopes:
            gamma = gamma + self.isotopic_bandwidth
        return gamma


    @lazy_property(label='<third_bandwidth>/<broadening_shape>/<broadening_kernel>')
    def isotopic_bandwidth(self):
        """ 
        Calculate the isotopic bandwidth with Tamura perturbative formula.
        Defined by equations in DOI:https://doi.org/10.1103/PhysRevB.27.858

        Returns
        -------
        isotopic_bw : np array(n_k_points, n_modes)
             atomic participation
        """
        if self._is_amorphous:
            logging.warning('isotopic scattering not implemented for amorphous systems')
            return np.zeros((self.n_k_points, self.n_modes))
        else:
            if self.g_factor is not None:
                isotopic_bw=isotopic.compute_isotopic_bw(self)
            else:
                atoms=self.atoms
                logging.warning('input isotopic gfactors are missing, using isotopic concentrations from ase database (NIST)')
                self.g_factor=isotopic.compute_gfactor(atoms.get_atomic_numbers() )
                logging.info('g factors='+str(self.g_factor))
                isotopic_bw = isotopic.compute_isotopic_bw(self)

            return isotopic_bw


    @lazy_property(label=_LINEWIDTHS_LABEL)
    def anharmonic_bandwidth(self):
        """
        Calculate the phonons bandwidth, the inverse of the lifetime, for each k point in k_points and each mode.

        Returns
        -------
        bandwidth : np.array(n_k_points, n_modes)
            bandwidth for each k point and each mode
        """
        gamma = self._ps_and_gamma[:, 1].reshape(self.n_k_points, self.n_modes)
        return gamma


    @lazy_property(label=_LINEWIDTHS_LABEL)
    def phase_space(self):
        """
        Calculate the 3-phonons-processes phase_space, for each k point in k_points and each mode.

        With ``is_classic=True`` the values carry the internal
        1/CLASSICAL_HBAR_SCALE population convention (see
        kaldo.observables.harmonic_with_q_temp), so classical and quantum
        phase spaces are not directly comparable in magnitude.

        Returns
        -------
        phase_space : np.array(n_k_points, n_modes)
            phase_space for each k point and each mode
        """
        ps = self._ps_and_gamma[:, 0].reshape(self.n_k_points, self.n_modes)
        return ps


    @lazy_property(label='')
    def eigenvalues(self):
        """
        Calculates the eigenvalues of the dynamical matrix in Thz^2.

        Returns
        -------
        eigenvalues : np array(n_phonons)
             Eigenvalues of the dynamical matrix
        """
        eigenvalues = self._eigensystem[:, 0, :]
        return eigenvalues


    @property
    def eigenvectors(self):
        """
        Calculates the eigenvectors of the dynamical matrix.

        Returns
        -------
        eigenvectors : np array(n_phonons, n_phonons)
             Eigenvectors of the dynamical matrix
        """
        eigenvectors = self._eigensystem[:, 1:, :]
        return eigenvectors


    @lazy_property(label=_LINEWIDTHS_LABEL)
    def _ps_and_gamma(self):
        store_format = self._store_formats.get('_ps_gamma_and_gamma_tensor', 'numpy') \
            if self.storage == 'formatted' else self.storage
        if is_calculated('_ps_gamma_and_gamma_tensor', self, _LINEWIDTHS_LABEL, \
                         format=store_format):
            ps_and_gamma = self._ps_gamma_and_gamma_tensor[:, :2]
        else:
            ps_and_gamma = self._select_algorithm_for_phase_space_and_gamma(is_gamma_tensor_enabled=False)
        return ps_and_gamma


    @lazy_property(label=_LINEWIDTHS_LABEL)
    def _ps_gamma_and_gamma_tensor(self):
        ps_gamma_and_gamma_tensor = self._select_algorithm_for_phase_space_and_gamma(is_gamma_tensor_enabled=True)
        return ps_gamma_and_gamma_tensor

    @lazy_property(label='<third_bandwidth>/<broadening_shape>/<broadening_kernel>/<use_q_symmetry>')
    def _sparse_phase_and_potential(self):
        """
        Calculate both sparse phase and potential tensors for anharmonic interactions.
        
        Returns
        -------
        tuple : (sparse_phase, sparse_potential)
            Both sparse tensor data structures
        """
        # Calculate from scratch
        if self._is_amorphous:
            return self._project_amorphous()
        else:
            return self._project_crystal()

    @staticmethod
    def _sparse_tensor_to_numpy(sparse_tensor):
        """Convert one sparse interaction tensor to a picklable payload.

        Parallel projection workers and NumPy persistence share this
        ``(indices, values, dense_shape)`` boundary. Keeping it on
        :class:`Phonons` makes serialization part of the high-level phonon
        storage workflow rather than the anharmonic physics controller.
        """
        if sparse_tensor is None:
            return None
        return (
            sparse_tensor.indices.numpy(),
            sparse_tensor.values.numpy(),
            tuple(sparse_tensor.dense_shape.numpy()),
        )

    @staticmethod
    def _numpy_to_sparse_tensor(data):
        """Reconstruct one sparse interaction tensor from a worker payload."""
        if data is None:
            return None
        indices, values, dense_shape = data
        return aha.SparseTensor(
            indices=indices,
            values=values,
            dense_shape=dense_shape,
        )

    def _convert_sparse_tensors_to_per_mu_arrays(self, sparse_phase, sparse_potential):
        """Convert the phase/potential tensor collections for NumPy storage.

        The two tensors for a process share sparse indices and shape, so each
        stored record keeps those coordinates once and carries the two value
        arrays separately.

        Parameters
        ----------
        sparse_phase, sparse_potential : list
            Per-mode pairs of TensorFlow sparse tensors for absorption and
            emission processes.

        Returns
        -------
        list
            One serializable dictionary per phonon mode.
        """
        per_mu_data = []
        for nu_single, phase_by_process in enumerate(sparse_phase):
            mu_data = {'exists': False, 'tensors': []}
            for is_plus, phase_tensor in enumerate(phase_by_process):
                if phase_tensor is None:
                    continue
                potential_tensor = sparse_potential[nu_single][is_plus]

                # Use the worker payload boundary here as well, ensuring the
                # in-memory and on-disk representations cannot drift.
                indices, phase_values, dense_shape = self._sparse_tensor_to_numpy(
                    phase_tensor
                )
                _, potential_values, _ = self._sparse_tensor_to_numpy(potential_tensor)
                mu_data["tensors"].append(
                    {
                        'is_plus': is_plus,
                        'indices': indices,
                        'phase_values': phase_values,
                        'potential_values': potential_values,
                        'dense_shape': dense_shape
                    }
                )
                mu_data["exists"] = True
            per_mu_data.append(mu_data)
        
        return per_mu_data
    
    def _convert_per_mu_arrays_to_sparse_tensors(self, per_mu_data):
        """Reconstruct phase/potential tensor collections from NumPy records.

        Parameters
        ----------
        per_mu_data : list
            Dictionaries produced by
            :meth:`_convert_sparse_tensors_to_per_mu_arrays`.

        Returns
        -------
        tuple
            ``(sparse_phase, sparse_potential)`` with two process slots per
            phonon mode.
        """
        sparse_phase = []
        sparse_potential = []
        for mu_data in per_mu_data:
            sparse_phase.append([None, None])
            sparse_potential.append([None, None])
            if not mu_data["exists"]:
                continue

            for tensor_data in mu_data["tensors"]:
                is_plus = tensor_data["is_plus"]
                indices = tensor_data["indices"]
                dense_shape = tensor_data["dense_shape"]
                sparse_phase[-1][is_plus] = self._numpy_to_sparse_tensor(
                    (indices, tensor_data["phase_values"], dense_shape)
                )
                sparse_potential[-1][is_plus] = self._numpy_to_sparse_tensor(
                    (indices, tensor_data["potential_values"], dense_shape)
                )
        return sparse_phase, sparse_potential

    def _load_property(self, property_name, folder, format='formatted'):
        """
        Override to enforce periodicity guards before storage reuse and handle
        custom loading for sparse tensors.
        """
        second = self.forceconstants.second
        if self.is_nac is True or (self.is_nac is None and self._has_polar_data):
            require_full_pbc_for_nac(second.atoms)
        else:
            pbc = tuple(bool(p) for p in second.atoms.pbc)
            harmonic_live = resolve_ifc_interpolation(second, self.ifc_interpolation)
            if harmonic_live == "wigner-seitz" and not all(pbc):
                raise NotImplementedError(
                    "Wigner-Seitz IFC interpolation currently requires "
                    "periodic boundary conditions in all three directions. "
                    "Partial-periodic nanowires and slabs need an "
                    "axis-restricted image search, which is not implemented."
                )
        if property_name == '_sparse_phase_and_potential' and format != 'memory':
            # Custom loading for sparse tensors from per-mu numeric .npz archives
            base_name = os.path.join(folder, property_name)
            saved_mus = np.load(f'{base_name}_mu_list.npy', allow_pickle=False)
            n_phonons = self.n_phonons
            per_mu_data = [{'exists': False, 'tensors': []} for _ in range(n_phonons)]

            for nu_single in saved_mus:
                nu_idx = int(nu_single)
                mu_filename = f'{base_name}_mu_{nu_idx}.npz'
                with np.load(mu_filename, allow_pickle=False) as archive:
                    tensors = []
                    for is_plus in archive['is_plus']:
                        ip_idx = int(is_plus)
                        tensors.append(
                            {
                                'is_plus': ip_idx,
                                'indices': archive[f'ip{ip_idx}_indices'],
                                'phase_values': archive[f'ip{ip_idx}_phase_values'],
                                'potential_values': archive[f'ip{ip_idx}_potential_values'],
                                'dense_shape': tuple(archive[f'ip{ip_idx}_dense_shape'].tolist()),
                            }
                        )
                    per_mu_data[nu_idx] = {'exists': bool(tensors), 'tensors': tensors}

            return self._convert_per_mu_arrays_to_sparse_tensors(per_mu_data)
        else:
            # Use parent method for other properties
            return super()._load_property(property_name, folder, format)

    def _save_property(self, property_name, folder, data, format='formatted'):
        """
        Override to handle custom storage for sparse tensors.
        """
        if property_name == '_sparse_phase_and_potential':
            if format == 'memory':
                return
            if format != 'numpy':
                logging.warning(
                    f'Sparse tensors cannot be saved in {format} format. Using numeric npz storage instead.'
                )
            sparse_phase, sparse_potential = data
            per_mu_data = self._convert_sparse_tensors_to_per_mu_arrays(sparse_phase, sparse_potential)
            os.makedirs(folder, exist_ok=True)
            base_name = os.path.join(folder, property_name)

            saved_mus = []
            for nu_single, mu_data in enumerate(per_mu_data):
                if mu_data['exists']:
                    arrays = {}
                    present_is_plus = []
                    for tensor_data in mu_data['tensors']:
                        ip_idx = int(tensor_data['is_plus'])
                        present_is_plus.append(ip_idx)
                        arrays[f'ip{ip_idx}_indices'] = np.asarray(tensor_data['indices'])
                        arrays[f'ip{ip_idx}_phase_values'] = np.asarray(tensor_data['phase_values'])
                        arrays[f'ip{ip_idx}_potential_values'] = np.asarray(tensor_data['potential_values'])
                        arrays[f'ip{ip_idx}_dense_shape'] = np.asarray(tensor_data['dense_shape'], dtype=np.int64)
                    arrays['is_plus'] = np.asarray(present_is_plus, dtype=np.int32)
                    np.savez(f'{base_name}_mu_{nu_single}.npz', **arrays)
                    saved_mus.append(nu_single)

            np.save(f'{base_name}_mu_list.npy', np.array(saved_mus, dtype=np.int32))
            logging.info(f'{base_name} stored as {len(saved_mus)} per-mu archives')
        else:
            # Use parent method for other properties
            super()._save_property(property_name, folder, data, format)

    @property
    def sparse_phase(self):
        """
        Sparse phase space tensor for anharmonic interactions.
        
        Returns
        -------
        sparse_phase : list
            List of sparse tensors containing phase space information
        """
        return self._sparse_phase_and_potential[0]

    @property
    def sparse_potential(self):
        """
        Sparse potential tensor for anharmonic interactions.
        
        Returns
        -------
        sparse_potential : list
            List of sparse tensors containing potential information
        """
        return self._sparse_phase_and_potential[1]


    @property
    def omega(self):
        """
        Calculates the angular frequencies from the diagonalized dynamical matrix.

        Returns
        -------
        frequency : np.array(n_k_points, n_modes)
            frequency in rad
        """
        return self.frequency * 2 * np.pi


    @property
    def _rescaled_eigenvectors(self):
        n_atoms = self.n_atoms
        n_modes = self.n_modes
        masses = self.atoms.get_masses()
        rescaled_eigenvectors = self.eigenvectors[:, :, :].reshape(
            (self.n_k_points, n_atoms, 3, n_modes)) / np.sqrt(
            masses[np.newaxis, :, np.newaxis, np.newaxis])
        rescaled_eigenvectors = rescaled_eigenvectors.reshape((self.n_k_points, n_modes, n_modes))
        return rescaled_eigenvectors


    @property
    def _is_amorphous(self):
        is_amorphous = (
            np.array_equal(self.kpts, (1, 1, 1))
            and self.forceconstants.supercell_grid.size == 1
        )
        return is_amorphous


    def pdos(self, p_atoms=None, direction=None, bandwidth=0.05, n_points=200):
        """Calculate the atom projected phonon density of states.
        Total density of states can be computed by specifying all atom indices in p_atoms.
        p_atoms input format is flexible:
        - Providing a list of atom indices will return the single pdos summed over those atoms
        - Providing a list of lists of atom indices will return one pdos for each set of indices

        Returns
        -------
            frequency : np array(n_points)
                Frequencies
            pdos : np.array(n_projections, n_points)
                pdos for each set of projected atoms and directions
        """
        if p_atoms is None:
            p_atoms = list(range(self.n_atoms))

        n_proj = len(p_atoms)

        if n_proj == 0:
            logging.error('No atoms provided for projection.')
            raise IndexError('Cannot project on an empty set of atoms.')

        else:
            try:
                _ = iter(p_atoms[0])

            except TypeError as e:
                n_proj = 1
                p_atoms = [p_atoms]

        n_modes = self.n_modes
        eigensystem = self._eigensystem
        eigenvals = eigensystem[:, 0, :]
        normal_modes = eigensystem[:, 1:, :]
        frequency = np.real(np.abs(eigenvals) ** .5 * np.sign(eigenvals) / (np.pi * 2.))

        # Get physical mode mask to filter out acoustic modes at Gamma and other non-physical modes
        physical_mode = self.physical_mode

        fmin, fmax = frequency.min(), frequency.max()

        f_grid = np.linspace(0.9 * fmin, 1.1 * fmax, n_points)

        p_dos = np.zeros((n_proj,n_points), dtype=float)
        for ip in range(n_proj):

            n_atoms = len(p_atoms[ip])
            atom_mask = np.zeros(n_modes, dtype=bool)
            for p in p_atoms[ip]:
                i0 = 3 * p
                atom_mask[i0:i0+3] = True

            masked_modes = normal_modes[:, atom_mask, :]

            if isinstance(direction, str):
                logging.error('Direction type not implemented.')
                raise NotImplementedError('Direction type not implemented.')

            else:
                ix = 3 * np.arange(n_atoms, dtype=int)
                iy,iz = ix + 1, ix + 2

                proj = None
                if direction is None:
                    proj = np.abs(masked_modes[:, ix, :]) ** 2
                    proj += np.abs(masked_modes[:, iy, :]) ** 2
                    proj += np.abs(masked_modes[:, iz, :]) ** 2

                else:
                    direction = np.array(direction, dtype=float)
                    direction /= np.linalg.norm(direction)

                    proj = masked_modes[:, ix, :] * direction[0]
                    proj += masked_modes[:, iy, :] * direction[1]
                    proj += masked_modes[:, iz, :] * direction[2]
                    proj = np.abs(proj) ** 2

            for i in range(n_points):
                x = (frequency - f_grid[i]) / np.sqrt(bandwidth)
                amp = stats.norm.pdf(x)
                # Apply physical mode mask when summing
                for j in range(proj.shape[1]):
                    p_dos[ip, i] += np.sum(amp * proj[:, j, :] * physical_mode)

            p_dos[ip] *= 3 * n_atoms / trapezoid(p_dos[ip], f_grid)

        return f_grid, p_dos

    def _allowed_third_phonons_index(self, index_q, is_plus):
        """Return exact mesh ids satisfying three-phonon momentum conservation.

        For every ``q'`` the reciprocal grid returns ``q+q'`` for absorption
        and ``q-q'`` for decay, wrapped by integer mesh arithmetic. No floating
        tolerance or real-space supercell representation enters this mapping.
        """
        return self._reciprocal_grid.momentum_partner_ids(index_q, is_plus)

    @property
    def _ir_kgrid_data(self):
        """Cached (ir_mapping, krot_perm, ibz_indices) from spglib."""
        try:
            return self.__ir_kgrid_data
        except AttributeError:
            self.__ir_kgrid_data = _get_ir_kgrid_data(
                self.atoms, self.kpts, self._grid_type)
            n_irr = len(self.__ir_kgrid_data[2])
            logging.info(
                f'q-symmetry: IBZ has {n_irr} of {self.n_k_points} k-points '
                f'(reduction factor {self.n_k_points / n_irr:.1f}x)'
            )
            return self.__ir_kgrid_data

    def _validate_linewidth_precision(self, precision):
        """Return ``precision`` if it exists for this system."""
        if precision not in LINEWIDTH_PRECISIONS:
            raise ValueError(f"linewidth_precision={precision!r} not in {tuple(LINEWIDTH_PRECISIONS)}")
        if precision != 'fp64' and (self.is_balanced or not self._is_amorphous):
            raise ValueError(f"linewidth_precision={precision!r} exists only for amorphous systems (one unit cell, "
                             "kpts=(1, 1, 1)) with is_balanced=False")
        return precision

    def at_conditions(self, conditions):
        """Return this object at several temperatures and statistics, one ``Phonons`` for each.

        The vibrations are shared. For a glass the couplings, nearly all of the work, are calculated once for all
        conditions; the results are the same as from separate objects, and are stored in the same folders. For
        crystals and with ``is_balanced=True`` each object calculates its linewidths when they are asked for.

        The first QHGK conductivity of a glass keeps its flux operators in the host memory for the others. That takes
        12 bytes times the number of vibrations squared, until these objects are deleted.

        Parameters
        ----------
        conditions : list of (float, str)
            Temperature in K, and ``'quantum'`` or ``'classical'``.

        Returns
        -------
        list of Phonons
            In the order of ``conditions``, for example for ``Conductivity(phonons=...)``.

        Examples
        --------
        >>> for phonons in phonons.at_conditions([(300, 'quantum'), (300, 'classical')]):
        ...     print(Conductivity(phonons=phonons, method='qhgk').conductivity.sum(axis=0))
        """
        self._solve_glass_vibrations()
        others = [self._at_condition(float(temperature), statistics) for temperature, statistics in conditions]
        store = FluxStore() if self._is_amorphous and len(others) > 1 else None
        for other in others:
            other._flux_store = store
        storage_format = _get_storage_format(self, '_ps_and_gamma')
        missing = [other for other in others
                   if not is_calculated('_ps_and_gamma', other, _LINEWIDTHS_LABEL, format=storage_format)]
        if missing and self._is_amorphous and not self.is_balanced and self._stored_glass_triplets() is None:
            for other, ps_and_gamma in zip(missing, self._glass_ps_and_gamma(missing)):
                setattr(other, LAZY_PREFIX + '_ps_and_gamma', ps_and_gamma)
                if storage_format != 'memory':
                    folder = other.get_folder_from_label(_LINEWIDTHS_LABEL)
                    other._save_property('_ps_and_gamma', folder, ps_and_gamma, format=storage_format)
        return others

    def _glass_ps_and_gamma(self, conditions):
        """Return the phase space and linewidths of a glass, one ``(n_modes, 2)`` array for each of ``conditions``.

        ``conditions`` are ``Phonons`` that differ from this one in temperature and statistics only.
        """
        return glass_ps_and_gamma(
            self.forceconstants.third, self._rescaled_eigenvectors[0], self.omega[0], self.physical_mode.reshape(-1),
            [condition.population.reshape(-1) for condition in conditions],
            [condition._hbar_factor for condition in conditions],
            self.third_bandwidth, self.broadening_shape, self.linewidth_precision)

    @property
    def _hbar_factor(self):
        """Cancels the 1/CLASSICAL_HBAR_SCALE that classical populations carry, see ``harmonic_with_q_temp``."""
        return CLASSICAL_HBAR_SCALE if self.is_classic else 1

    def _known_frequency(self, ik):
        """Return the frequencies for a ``HarmonicWithQ`` of the same glass, where calculating them again is slow."""
        return self.frequency[ik] if self._is_amorphous else None

    def _solve_glass_vibrations(self):
        """Solve for the vibrations of a glass, unless they are known; ``frequency`` then follows from the solution."""
        if self._is_amorphous and not self._has_eigensystem:
            self._eigensystem

    @property
    def _has_eigensystem(self):
        return is_calculated('_eigensystem', self, format=_get_storage_format(self, '_eigensystem'))

    def _at_condition(self, temperature, statistics):
        """Return a copy at another temperature and statistics that keeps only what does not depend on them."""
        if statistics not in ('quantum', 'classical'):
            raise ValueError(f"statistics must be 'quantum' or 'classical', got {statistics!r}")
        other = copy.copy(self)
        for name in list(vars(other)):
            if name.startswith(LAZY_PREFIX) and name[len(LAZY_PREFIX):] not in _SAME_AT_ANY_CONDITION:
                delattr(other, name)
        other.temperature, other.is_classic = temperature, statistics == 'classical'
        return other

    def _stored_glass_triplets(self):
        """Return ``(sparse_phase, sparse_potential)`` of a glass if they exist already, else ``None``.

        They are double precision, so a calculation in single precision never uses them.
        """
        if self.linewidth_precision != 'fp64':
            return None
        name = '_sparse_phase_and_potential'
        if hasattr(self, LAZY_PREFIX + name):
            return self._sparse_phase_and_potential
        if _get_storage_format(self, name) == 'memory':
            return None
        folder = self.get_folder_from_label(
            '<third_bandwidth>/<broadening_shape>/<broadening_kernel>/<use_q_symmetry>')
        if not os.path.isfile(os.path.join(folder, name + '_mu_list.npy')):
            return None
        return self._sparse_phase_and_potential

    def _select_algorithm_for_phase_space_and_gamma(self, is_gamma_tensor_enabled=True):
        if is_gamma_tensor_enabled and self.linewidth_precision != 'fp64':
            raise ValueError("linewidth_precision='fp32' gives phase space and linewidths only; the scattering "
                             "tensor needs 'fp64'")
        self.n_k_points = np.prod(self.kpts)
        self.n_phonons = self.n_k_points * self.n_modes
        self.is_gamma_tensor_enabled = is_gamma_tensor_enabled
        self._solve_glass_vibrations()
        # Reshape population to 1D for unified indexing
        population_flat = self.population.flatten()

        if self._is_amorphous:
            triplets = self._stored_glass_triplets()
            if triplets is None and not self.is_balanced and not is_gamma_tensor_enabled:
                return self._glass_ps_and_gamma([self])[0]
            if triplets is None:
                return stream_amorphous_ps_and_gamma(
                    third=self.forceconstants.third,
                    eigenvectors=self._rescaled_eigenvectors[0],
                    omega=self.omega[0],
                    physical_mode=self.physical_mode.reshape(-1),
                    population=population_flat,
                    sigma=self.third_bandwidth,
                    broadening_shape=self.broadening_shape,
                    is_balanced=self.is_balanced,
                    hbar_factor=self._hbar_factor,
                    is_gamma_tensor_enabled=self.is_gamma_tensor_enabled,
                    precision=self.linewidth_precision,
                )
            if self.is_balanced:
                active = self.physical_mode.reshape(-1).astype(bool) & (self.omega.reshape(-1) > 0)
                require_nonzero_occupations(population_flat[active])
            sparse_phase, sparse_potential = triplets
        else:
            sparse_phase, sparse_potential = self._sparse_phase_and_potential

        ps_and_gamma = aha.calculate_ps_and_gamma(
            sparse_phase,
            sparse_potential,
            population_flat,
            self.is_balanced,
            self.n_phonons,
            self._is_amorphous,
            self.is_gamma_tensor_enabled,
            self._hbar_factor
        )
        if not self._is_amorphous:
            ps_and_gamma[:, 0] /= self.n_k_points

        # Replicate IBZ results to symmetry-equivalent k-points.
        if not self._is_amorphous and self._resolve_use_q_symmetry():
            ir_mapping, krot_perm, _, _ = self._ir_kgrid_data
            n_k = self.n_k_points
            n_m = self.n_modes
            for ik in range(n_k):
                ik_irr = ir_mapping[ik]
                if ik == ik_irr:
                    continue
                # Scalar columns (phase space, bandwidth): direct copy.
                ps_and_gamma[ik * n_m:(ik + 1) * n_m, :2] = \
                    ps_and_gamma[ik_irr * n_m:(ik_irr + 1) * n_m, :2]
                # Gamma-tensor columns: replicate with k-index permutation.
                if is_gamma_tensor_enabled:
                    perm = krot_perm[ik]   # (n_k,) int array
                    for mu in range(n_m):
                        row_irr = ps_and_gamma[ik_irr * n_m + mu, 2:].reshape(n_k, n_m)
                        ps_and_gamma[ik * n_m + mu, 2:] = row_irr[perm, :].reshape(n_k * n_m)

        return ps_and_gamma


    @timeit
    def _project_amorphous(self):
        """Project Gamma-only IFC3 onto amorphous normal modes.

        A periodically repeated amorphous cell is treated as one large unit
        cell sampled only at Gamma. Every integer-translation phase is then
        one, so literal or pair-image IFC3 blocks enter only through their sum
        over the two translation axes. Folding that sum here is exact and does
        not invoke the off-Gamma IFC3 interpolation compiler.

        This does *not* make real-space image geometry irrelevant to amorphous
        transport. The heat-flux operator uses the first Cartesian moment of
        IFC2 and therefore obtains pair-specific nearest displacements from
        :class:`HarmonicWithQ`. Gamma frequencies contain only the zeroth IFC2
        moment and can remain unchanged when that displacement is wrong.

        Returns
        -------
        sparse_phase, sparse_potential : tuple[list, list]
            Energy-conservation entries and squared three-phonon potentials
            for each Gamma mode and absorption/emission channel.
        """
        self._solve_glass_vibrations()
        frequency = self.frequency
        omega = 2 * np.pi * frequency
        rescaled_eigenvectors = self._rescaled_eigenvectors.astype(np.float64)

        third = self.forceconstants.third
        # Sum the independently translated j and k legs because q'=q''=0.
        # The resulting rank-three tensor follows the historical
        # (central, partner-j, partner-k) mode ordering.
        gamma_third = third.gamma_contracted_value()
        if not hasattr(gamma_third, "coords"):
            from sparse import COO

            gamma_third = COO.from_numpy(np.asarray(gamma_third))
        n_modes = self.n_modes
        coords = gamma_third.coords
        third_rows = coords[1].astype(np.int64) * n_modes + coords[2].astype(np.int64)
        third_cols = coords[0].astype(np.int64)
        third_data = np.asarray(gamma_third.data, dtype=np.float64)

        device = aha.get_torch_device()
        physical_mode = self.physical_mode.reshape((self.n_k_points, n_modes))
        logging.info("Projection started")
        hbar = units._hbar
        broadening_shape = self.broadening_shape
        n_phonons = self.n_phonons
        prefactor = np.pi * hbar / 4.0 * GAMMA_TO_THZ

        sparse_phase = [[None, None] for _ in range(n_phonons)]
        sparse_potential = [[None, None] for _ in range(n_phonons)]
        active_modes = [
            nu for nu in range(n_phonons)
            if physical_mode[0, nu] and omega[0, nu] > 0
        ]
        # Cap block scratch (third_blk + scaled_blk) at ~256 MB.
        block_size = max(1, min(32, int((256 * 1024 ** 2) // max(1, 2 * n_modes * n_modes * 8))))

        sigma_val = validate_amorphous_sigma(self.third_bandwidth)
        with torch.inference_mode():
            evect_t = torch.as_tensor(rescaled_eigenvectors[0], dtype=torch.float64, device=device)
            evect_T = evect_t.T.contiguous()
            omega_t = torch.as_tensor(omega, dtype=torch.float64, device=device)
            omega_0 = omega_t[0]
            sigma_t = torch.tensor(sigma_val, dtype=torch.float64, device=device)
            third_csr = aha.build_csr_tensor(
                third_rows, third_cols, third_data, (n_modes * n_modes, n_modes), device
            )

            next_log = 0
            for start in range(0, len(active_modes), block_size):
                batch_modes = active_modes[start:start + block_size]
                if batch_modes[0] >= next_log:
                    logging.info(
                        "calculating third " + f"{batch_modes[0]}" + ": "
                        + f"{100 * batch_modes[0] / n_phonons:.2f}%"
                    )
                    next_log = ((batch_modes[0] // 200) + 1) * 200

                batch_len = len(batch_modes)
                idx_m = torch.as_tensor(batch_modes, dtype=torch.long, device=device)
                third_blk = (
                    torch.sparse.mm(third_csr, evect_t[:, idx_m])
                    .T.reshape(batch_len, n_modes, n_modes)
                )
                scaled_blk = torch.matmul(torch.matmul(evect_T, third_blk), evect_t)

                for bi, nu_single in enumerate(batch_modes):
                    scaled_pot = scaled_blk[bi]
                    w0 = omega_0[nu_single]
                    for is_plus in (0, 1):
                        dirac_delta_result = aha.calculate_dirac_delta_amorphous(
                            is_plus, nu_single, omega_t, physical_mode, sigma_t,
                            broadening_shape, n_phonons,
                        )
                        if not dirac_delta_result:
                            continue
                        sparse_phase[nu_single][is_plus] = dirac_delta_result
                        idx_dev = dirac_delta_result.indices.to(device=device, dtype=torch.long)
                        mup_vec = idx_dev[:, 0]
                        mupp_vec = idx_dev[:, 1]
                        w1 = omega_0[mup_vec]
                        w2 = omega_0[mupp_vec]
                        valid_w = (w0 > 0) & (w1 > 0) & (w2 > 0)
                        denom_w = torch.where(valid_w, w0 * w1 * w2, torch.ones_like(w1))
                        raw_pot = scaled_pot[mup_vec, mupp_vec].square()
                        pot_times_dirac = torch.where(
                            valid_w,
                            raw_pot * prefactor / denom_w,
                            torch.zeros_like(w1),
                        )
                        sparse_potential[nu_single][is_plus] = aha.SparseTensor(
                            indices=dirac_delta_result.indices,
                            values=pot_times_dirac.cpu(),
                            dense_shape=dirac_delta_result.dense_shape,
                        )
        return sparse_phase, sparse_potential


    @timeit
    def _project_crystal(self):
        """Project source-aware IFC3 onto all allowed crystal phonon triplets.

        The selected interpolation object owns both the rank-eight IFC3 tensor
        and the ordered translation support used by its two Fourier legs. A
        literal file or Wigner--Seitz compilation may have support size
        ``S != |det(M)|``; every reshape and phase contraction in this method
        therefore uses ``S`` and never the physical replica count.

        Sparse IFCs remain sparse until the normal-mode contraction. Work is
        distributed over initial q points, with optional per-q restart files
        organized by physical mesh, NAC, interpolation, frequency-filter, and
        broadening settings under ``projection_output_dir``. The return value
        is the pair ``(sparse_phase, sparse_potential)`` consumed by
        :func:`kaldo.controllers.anharmonic.calculate_ps_and_gamma`.
        """
        # IFC3 interpolation may expand the translation axes beyond the
        # |det(M)| periodic classes. Keep that support size distinct from the
        # physical replica count throughout the Fourier projection.
        interpolation = self.forceconstants.third.get_interpolation(
            self.ifc_interpolation
        )
        n_translations = interpolation.support.size
        try:
            sparse_third = interpolation.value.reshape((self.n_modes, -1))
            rows = np.asarray(sparse_third.coords[1], dtype=np.int64)
            cols = np.asarray(sparse_third.coords[0], dtype=np.int64)
            # Pre-permute row index (t1, m1, t2, m2) -> (t1, t2, m1, m2) once so
            # worker SpMM outputs land directly in (n_trans^2, n_modes^2) order.
            m2 = rows % self.n_modes
            rem = rows // self.n_modes
            t2 = rem % n_translations
            rem = rem // n_translations
            m1 = rem % self.n_modes
            t1 = rem // self.n_modes
            perm_rows = ((t1 * n_translations + t2) * self.n_modes + m1) * self.n_modes + m2
            third_sparse_data = (
                perm_rows,
                cols,
                np.asarray(sparse_third.data, dtype=np.float64),
                ((self.n_modes * n_translations) ** 2, self.n_modes),
            )
            is_sparse = True
        except AttributeError:
            # The dense projection kernel consumes the historical rank-3
            # layout (central mode, translated mode, translated mode).  The
            # interpolation compiler exposes rank 8 so its two translation
            # axes are explicit; reshape without changing storage order.
            third_sparse_data = np.asarray(interpolation.value).reshape(
                (
                    self.n_modes,
                    n_translations * self.n_modes,
                    n_translations * self.n_modes,
                )
            )
            is_sparse = False

        k_mesh = self._reciprocal_grid.fractional_points
        n_k_points = k_mesh.shape[0]
        chi_k_np = interpolation.support.phases(k_mesh)
        evect_np = np.array(self._rescaled_eigenvectors)
        physical_mode = self.physical_mode.reshape((self.n_k_points, self.n_modes))
        omega = self.omega
        velocity_np = np.array(self.velocity)
        cell_inv = self.forceconstants.cell_inv
        kpts = self.kpts
        hbar = units._hbar
        n_modes = self.n_modes

        # Determine which k-points to compute.  When q-symmetry is enabled
        # only IBZ representatives need full projection; equivalents are
        # skipped here and replicated in _select_algorithm_for_phase_space_and_gamma.
        if self._resolve_use_q_symmetry():
            _, _, ibz_compute, _ = self._ir_kgrid_data
        else:
            ibz_compute = list(range(n_k_points))

        # Pre-compute k-point mappings (avoids passing self to workers)
        kpoint_maps = {}
        for ik in ibz_compute:
            for is_plus in (0, 1):
                kpoint_maps[(ik, is_plus)] = self._allowed_third_phonons_index(ik, is_plus)

        logging.info("Projection started")

        # Precompute per-mode σ once when using the TDEP kernel; workers use
        # it via combine_sigma_triplet_tdep. None for the ShengBTE kernel.
        sigma_mode_np = None
        if not self.third_bandwidth and self.broadening_kernel == "tdep":
            sigma_mode_np = aha.calculate_broadening_tdep(
                self.velocity, self.frequency, cell_inv, n_k_points,
                smearing_prefactor=self.smearing_prefactor,
                velocity_norm=self._velocity_rms(),
            )

        # Shared config for all k-point workers (all numpy, picklable)
        shared = dict(
            n_modes=n_modes, n_k_points=n_k_points, omega=omega,
            physical_mode=physical_mode, evect_np=evect_np,
            third_sparse_data=third_sparse_data, chi_k_np=chi_k_np,
            velocity_np=velocity_np, cell_inv=cell_inv, kpts=kpts,
            broadening_shape=self.broadening_shape,
            broadening_kernel=self.broadening_kernel,
            sigma_mode_np=sigma_mode_np,
            third_bandwidth=self.third_bandwidth,
            hbar=hbar,
            n_translations=n_translations,
            is_sparse=is_sparse,
            kpoint_maps=kpoint_maps,
        )

        worker_fn = functools.partial(_compute_kpoint_projection, **shared)
        output_dir = self._projection_resume_dir()

        # Memory handling:
        # - output_dir set: write to disk inside the loop and DROP the
        #   in-memory result so peak memory stays at O(1) k-points. The
        #   assembly loop later loads each k-point from disk one at a
        #   time. This is the memory-bug fix vs. PR #231.
        # - output_dir None: accumulate in a dict (legacy in-memory mode).
        kpoint_results = {} if output_dir is None else None

        n_ibz = len(ibz_compute)
        for n_done, (ik, result) in enumerate(dispatch_with_resume(
            ibz_compute, worker_fn,
            n_workers=self.n_workers,
            output_dir=output_dir,
            sentinel_prefix="kpt_",
            log_progress=False,
        ), start=1):
            if output_dir is not None:
                _save_kpoint_projection(output_dir, ik, result)
                # result dropped here — assembly loop reads from disk.
            else:
                kpoint_results[ik] = result
            logging.info(f'Completed IBZ k-point {n_done}/{n_ibz} (index {ik})')

        # All-None placeholder used for non-IBZ k-points under q-symmetry.
        _null_results = [([None, None], [None, None])] * n_modes

        # Assemble into the flat sparse_phase / sparse_potential lists.
        # Non-IBZ k-points get all-None tensors; their ps_and_gamma rows are
        # filled by replication in _select_algorithm_for_phase_space_and_gamma.
        sparse_phase = []
        sparse_potential = []
        ibz_set = set(ibz_compute)
        for ik in range(n_k_points):
            if ik not in ibz_set:
                results = _null_results
            elif kpoint_results is not None and ik in kpoint_results:
                results = kpoint_results[ik]
            elif output_dir:
                results = _load_kpoint_projection(output_dir, ik, n_modes)
            else:
                raise RuntimeError(f'Missing results for k-point {ik}')

            for mu in range(n_modes):
                phase_list, pot_list = results[mu]
                sparse_phase.append(
                    [
                        self._numpy_to_sparse_tensor(phase_list[0]),
                        self._numpy_to_sparse_tensor(phase_list[1]),
                    ]
                )
                sparse_potential.append(
                    [
                        self._numpy_to_sparse_tensor(pot_list[0]),
                        self._numpy_to_sparse_tensor(pot_list[1]),
                    ]
                )

        return sparse_phase, sparse_potential
