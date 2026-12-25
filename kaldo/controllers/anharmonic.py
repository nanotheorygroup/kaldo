"""Three-phonon phase space, IFC3 projection, and collision kernels.

Crystal scattering has two logically separate sums. Reciprocal-grid momentum
conservation selects allowed mode triplets and a broadened delta approximates
energy conservation. Independently, each of the two real-space IFC3
translation axes contributes its Fourier phase. ``sparse_potential_mu`` is the
boundary where those source-aware phases and the three phonon eigenvectors are
contracted; the remaining routines form phase space, linewidths, and the
linearized collision operator from the projected matrix elements.
"""

import numpy as np
import ase.units as units
import tensorflow as tf
from opt_einsum import contract
from kaldo.helpers.logger import get_logger, log_size
from kaldo.helpers.tools import timeit
from kaldo.controllers.dirac_kernel import gaussian_delta, triangular_delta, lorentz_delta
from kaldo.observables.harmonic_with_q import degenerate_groups

logging = get_logger()

# Constants
GAMMA_TO_THZ = 1e11 * units.mol * (units.mol / (10 * units.J)) ** 2
HBAR = units._hbar
THZ_TO_MEV = units.J * HBAR * 2 * np.pi * 1e15


def calculate_ps_and_gamma(sparse_phase, sparse_potential, population, is_balanced, n_phonons, is_amorphous,
                           is_gamma_tensor_enabled=False, hbar_factor=1):
    # Set up the output array
    if is_gamma_tensor_enabled:
        shape = (n_phonons, 2 + n_phonons)
        log_size(shape, name="scattering_tensor")
        ps_and_gamma = np.zeros((n_phonons, 2 + n_phonons))
    else:
        ps_and_gamma = np.zeros((n_phonons, 2))

    for nu_single in range(n_phonons):
        population_0 = population[nu_single]

        for is_plus in (0, 1):
            if sparse_phase[nu_single][is_plus] is None:
                continue

            # Extract indices - both cases use the same 2D format now
            nup_vec, nupp_vec = tf.unstack(sparse_phase[nu_single][is_plus].indices, axis=1)
            sparse_phase_nu = sparse_phase[nu_single][is_plus].values
            # Apply hbar_factor to potential values for classical/quantum
            sparse_pot_nu = sparse_potential[nu_single][is_plus].values * hbar_factor
            
            # Use direct indexing for both cases
            population_1 = tf.gather(population, nup_vec)
            population_2 = tf.gather(population, nupp_vec)
                
            single_pop_delta = population_delta(is_plus, population_1, population_2, population_0, is_balanced)

            # Accumulate phase space and gamma
            ps_and_gamma[nu_single, 0] += tf.reduce_sum(sparse_phase_nu * single_pop_delta)
            contrib = sparse_pot_nu * sparse_phase_nu * single_pop_delta
            ps_and_gamma[nu_single, 1] += tf.reduce_sum(contrib)

            # Handle gamma tensor for crystal case
            if is_gamma_tensor_enabled:
                nup = tf.cast(nup_vec, tf.int32)
                nupp = tf.cast(nupp_vec, tf.int32)
                result_nup = tf.math.bincount(nup, contrib, n_phonons)
                result_nupp = tf.math.bincount(nupp, contrib, n_phonons)
                if is_plus:
                    ps_and_gamma[nu_single, 2:] -= result_nup
                else:
                    ps_and_gamma[nu_single, 2:] += result_nup
                ps_and_gamma[nu_single, 2:] += result_nupp
                    
    return ps_and_gamma


def sparse_potential_mu(
    nu_single, evect_tf, sparse_phase, index_k, mu, n_k_points, n_modes, is_plus, is_sparse,
    index_kpp_full, _chi_k, second_minus, second_minus_chi, third_tf, n_translations, omega, hbar
):
    """Project IFC3 onto one initial phonon and all allowed partner modes.

    Wigner--Seitz interpolation and file-provided translations may require
    more Fourier translations than the ``|det(M)|`` periodic classes of the
    finite-displacement supercell.  The two IFC3 legs share an ordered support
    of size ``n_translations``; only this dimension belongs in the phase and
    tensor reshapes below.

    The real-space contraction is
    ``sum_Rj,Rk Phi3 exp(2*pi*i*(q'.Rj + q''.Rk))``. Integer translations, not
    basis offsets, appear in these phases because the atomic basis is already
    carried by the phonon eigenvectors. Adding basis positions here would mix
    eigenvector gauges and reintroduce origin dependence.

    Parameters
    ----------
    nu_single, index_k, mu : int
        Flattened and ``(q, branch)`` ids of the initial phonon.
    evect_tf : Tensor
        Mass-rescaled eigenvectors with shape ``(n_q, n_modes, n_modes)``.
    sparse_phase : SparseTensor
        Allowed partner indices for one decay or absorption channel.
    is_plus : bool
        Select absorption when true and decay when false.
    third_tf : Tensor or SparseTensor
        IFC3 reshaped so its two translation axes each have length
        ``n_translations``.
    _chi_k : Tensor
        Fourier phases ``exp(2*pi*i*q.R)`` with shape
        ``(n_q, n_translations)``.
    n_translations : int
        Size of the compiled or literal IFC3 translation support.
    omega : array-like
        Positive angular frequencies in kALDo's internal units.

    Returns
    -------
    tensorflow.SparseTensor
        Frequency-normalized squared matrix elements on exactly the indices
        supplied by ``sparse_phase``.
    """
    nup_vec, nupp_vec = tf.unstack(sparse_phase.indices, axis=1)

    index_kp_vec, mup_vec = tf.unravel_index(nup_vec, (n_k_points, n_modes))
    index_kpp_vec, mupp_vec = tf.unravel_index(nupp_vec, (n_k_points, n_modes))

    second, second_chi = (evect_tf, _chi_k) if is_plus else (second_minus, second_minus_chi)
    third = tf.math.conj(tf.gather(evect_tf, index_kpp_full))
    third_chi = tf.math.conj(tf.gather(_chi_k, index_kpp_full))

    chi_prod = tf.einsum("kt,kl->ktl", second_chi, third_chi)
    chi_prod = tf.reshape(chi_prod, (n_k_points, n_translations**2))

    if is_sparse:
        third_nu_tf = tf.sparse.sparse_dense_matmul(third_tf, evect_tf[index_k, :, mu, tf.newaxis])
    else:
        third_nu_tf = contract("ijk,i->jk", third_tf, evect_tf[index_k, :, mu], backend="tensorflow")
        third_nu_tf = tf.reshape(third_nu_tf, (n_translations * n_translations, n_modes, n_modes))

    third_nu_tf = tf.cast(tf.reshape(third_nu_tf, (n_translations, n_modes, n_translations, n_modes)), dtype=tf.complex128)
    third_nu_tf = tf.transpose(third_nu_tf, (0, 2, 1, 3))
    third_nu_tf = tf.reshape(third_nu_tf, (n_translations * n_translations, n_modes, n_modes))

    scaled_potential = tf.tensordot(chi_prod, third_nu_tf, (1, 0))
    scaled_potential = tf.einsum("kij,kim->kjm", scaled_potential, second)
    scaled_potential = tf.einsum("kjm,kjn->kmn", scaled_potential, third)
    scaled_potential = tf.gather_nd(scaled_potential, tf.stack([index_kp_vec, mup_vec, mupp_vec], axis=-1))

    pot_times_dirac = tf.cast(tf.abs(scaled_potential) ** 2, dtype=tf.float64)
    omega_flat = tf.cast(tf.reshape(omega, (-1,)), dtype=tf.float64)
    w0 = omega_flat[nu_single]
    w1 = tf.gather(omega_flat, nup_vec)
    w2 = tf.gather(omega_flat, nupp_vec)
    valid_w = (w0 > 0) & (w1 > 0) & (w2 > 0)
    denom_w = tf.where(valid_w, w0 * w1 * w2, tf.ones_like(w1))
    pot_times_dirac = tf.where(
        valid_w,
        pot_times_dirac * (np.pi * hbar / 4 * GAMMA_TO_THZ / n_k_points) / denom_w,
        tf.zeros_like(w1),
    )

    # Return as sparse tensor using the same indices as sparse_phase
    sparse_potential_tensor = tf.SparseTensor(
        indices=sparse_phase.indices,
        values=pot_times_dirac,
        dense_shape=sparse_phase.dense_shape
    )
    return sparse_potential_tensor



def population_delta(is_plus, population_1, population_2, population_0, is_balanced):
    if is_plus:
        population_delta = population_1 - population_2
        if is_balanced:
            population_delta = 0.5 * (population_1 + 1) * population_2 / population_0
            population_delta += 0.5 * population_1 * (population_2 + 1) / (1 + population_0)
    else:
        population_delta = 0.5 * (1 + population_1 + population_2)
        if is_balanced:
            population_delta = 0.25 * population_1 * population_2 / population_0
            population_delta += 0.25 * (population_1 + 1) * (population_2 + 1) / (1 + population_0)

    return population_delta

def calculate_dirac_delta_crystal(
    omega,
    physical_mode,
    sigma_tf,
    broadening_shape,
    index_kpp_full,
    index_k,
    mu,
    is_plus,
    n_k_points,
    n_modes,
    default_delta_threshold=2
):
    """
    Calculate the Dirac delta function for crystalline materials.

    Args:
        (various): Parameters describing the phonon properties and material

    Returns:
        tuple: Dirac delta function and related indices
    """
    active_mode = np.asarray(physical_mode, dtype=bool) & (np.asarray(omega) > 0)
    if not active_mode[index_k, mu]:
        return None

    if broadening_shape == "gauss":
        broadening_function = gaussian_delta
    elif broadening_shape == "triangle":
        broadening_function = triangular_delta
    elif broadening_shape == "lorentz":
        broadening_function = lorentz_delta
    else:
        raise ValueError("Broadening function not implemented")

    second_sign = int(is_plus) * 2 - 1
    omegas_difference = tf.abs(
        omega[index_k, mu] + second_sign * omega[:, :, tf.newaxis] - tf.gather(omega, index_kpp_full)[:, tf.newaxis, :]
    )

    condition = (
        (omegas_difference < default_delta_threshold * 2 * np.pi * sigma_tf)
        & (active_mode[:, :, np.newaxis])
        & (active_mode[index_kpp_full, np.newaxis, :])
    )
    interactions = tf.where(condition)

    if interactions.shape[0] <= 0:
        return None

    index_kp_vec = tf.cast(interactions[:, 0], dtype=tf.int32)
    index_kpp_vec = tf.gather(index_kpp_full, index_kp_vec)
    mup_vec = tf.cast(interactions[:, 1], dtype=tf.int32)
    mupp_vec = tf.cast(interactions[:, 2], dtype=tf.int32)
    coords_1 = tf.stack((index_kp_vec, mup_vec), axis=-1)
    coords_2 = tf.stack((index_kpp_vec, mupp_vec), axis=-1)
    omegas_difference_tf = (
        omega[index_k, mu] + second_sign * tf.gather_nd(omega, coords_1) - tf.gather_nd(omega, coords_2)
    )

    if sigma_tf.shape != []:
        coords_3 = tf.stack((index_kp_vec, mup_vec, mupp_vec), axis=-1)
        sigma_tf = tf.gather_nd(sigma_tf, coords_3)
    dirac_delta_tf = broadening_function(omegas_difference_tf, 2 * np.pi * sigma_tf)
    
    # Convert to flattened indices to match amorphous format (n_phonons, n_phonons)
    nup_indices = tf.cast(index_kp_vec * n_modes + mup_vec, tf.int64)
    nupp_indices = tf.cast(index_kpp_vec * n_modes + mupp_vec, tf.int64)
    
    sparse_phase = tf.sparse.SparseTensor(tf.stack([
        nup_indices,
        nupp_indices,
    ], axis=-1), dirac_delta_tf,
        [n_k_points * n_modes, n_k_points * n_modes])

    return sparse_phase


def calculate_dirac_delta_amorphous(
    is_plus,
    mu,
    omega,
    physical_mode,
    sigma_tf,
    broadening_shape,
    n_phonons,
    default_delta_threshold=2):
    """
    Calculate the Dirac delta function for amorphous materials.

    Args:
        (various): Parameters describing the phonon properties and material

    Returns:
        tuple: Dirac delta function and related indices
    """
    active_mode = np.asarray(physical_mode, dtype=bool)[0] & (np.asarray(omega)[0] > 0)
    if not active_mode[mu]:
        return None

    if broadening_shape == "triangle":
        delta_threshold = 1
    else:
        delta_threshold = default_delta_threshold

    if broadening_shape == "gauss":
        broadening_function = gaussian_delta
    elif broadening_shape == "triangle":
        broadening_function = triangular_delta
    elif broadening_shape == "lorentz":
        broadening_function = lorentz_delta
    else:
        raise ValueError("Broadening function not implemented")


    second_sign = int(is_plus) * 2 - 1
    omegas_difference = np.abs(omega[0, mu] + second_sign * omega[0, :, np.newaxis] - omega[0, np.newaxis, :])
    condition = (
        (omegas_difference < delta_threshold * 2 * np.pi * sigma_tf)
        & (active_mode[:, np.newaxis])
        & (active_mode[np.newaxis, :])
    )
    interactions = tf.where(condition)

    if interactions.shape[0] <= 0:
        return None

    mup_vec = interactions[:, 0]
    mupp_vec = interactions[:, 1]

    omegas_difference_tf = tf.abs(omega[0, mu] + second_sign * omega[0, mup_vec] - omega[0, mupp_vec])
    sparse_phase = broadening_function(omegas_difference_tf, 2 * np.pi * sigma_tf)

    sparse_phase = tf.sparse.SparseTensor(tf.stack([
        tf.cast(mup_vec, tf.int64),
        tf.cast(mupp_vec, tf.int64),
    ], axis=-1), sparse_phase,
        [n_phonons, n_phonons])

    return sparse_phase


# ---------------------------------------------------------------------------
# ShengBTE adaptive broadening (pair-based)
# ---------------------------------------------------------------------------
#
# Reference: Li, W., Carrete, J., Katcho, N. A., & Mingo, N.
# ShengBTE: A solver of the Boltzmann transport equation for phonons.
# Comput. Phys. Commun. 185, 1747-1758 (2014).
# doi:10.1016/j.cpc.2014.02.015

def calculate_broadening_shengbte(velocity_tf, cell_inv, k_size, index_kpp_vec):
    """
    ShengBTE-style adaptive broadening σ for the Dirac δ function in 3-phonon
    scattering.

    σ(q', μ', q'', μ'') = sqrt( (1/6) Σ_α [(v(q',μ') − v(q'',μ'')) · b_α/N_α]² )

    Ported from ShengBTE (bitbucket.org/sousaw/shengbte/src), specifically
      * `base_sigma(v)` in `Src/config.f90`
      * call sites in `Src/processes.f90` (e.g. line 122):
          sigma = scalebroad * base_sigma(vel_j - velocity(:, k, ss_p))

    Args:
        velocity_tf (tf.Tensor):   shape (n_k, n_m, 3), mode velocities
        cell_inv    (np.ndarray):  shape (3, 3), inverse unit cell; rows are the
                                   reciprocal basis vectors (no 2π)
        k_size      (array-like):  shape (3,), mesh dimensions
        index_kpp_vec (tf.Tensor): shape (n_k,) int — for each q' index,
                                   the corresponding q'' = q ± q' index

    Returns:
        tf.Tensor, shape (n_k, n_m, n_m): per-pair σ

    Notes
    -----
    This kernel is NOT invariant under the crystal point group when velocities
    at degenerate modes are specified in an arbitrary basis within the
    degenerate subspace (as numerical diagonalizers do by default). This shows
    up as a per-mode asymmetry of phase_space, bandwidth, and gamma tensor
    across symmetry-equivalent k-points. Use `calculate_broadening_tdep` for
    a gauge-invariant alternative when mode-resolved, symmetry-consistent
    results are needed (e.g. when combining with `use_q_symmetry=True`).

    Reference
    ---------
    Li, W., Carrete, J., Katcho, N. A., & Mingo, N. *ShengBTE: A solver of
    the Boltzmann transport equation for phonons.* Comput. Phys. Commun.
    **185**, 1747-1758 (2014). doi:10.1016/j.cpc.2014.02.015
    """
    velocity_difference = velocity_tf[:, :, tf.newaxis, :] - tf.gather(velocity_tf, index_kpp_vec)[:, tf.newaxis, :, :]
    delta_k = cell_inv / k_size
    base_sigma = tf.reduce_sum((tf.tensordot(velocity_difference, delta_k, [-1, 1])) ** 2, axis=-1)
    base_sigma = tf.sqrt(base_sigma / 6.0)
    return base_sigma


# Backwards-compatible alias. Prefer `calculate_broadening_shengbte` in new code.
calculate_broadening = calculate_broadening_shengbte


# ---------------------------------------------------------------------------
# TDEP adaptive broadening (per-mode, gauge-invariant)
# ---------------------------------------------------------------------------
#
# Reference: Hellman, O., Steneteg, P., Abrikosov, I. A., & Simak, S. I.
# Temperature dependent effective potential method for accurate free energy
# calculations of solids. Phys. Rev. B 87, 104111 (2013).
# doi:10.1103/PhysRevB.87.104111
#
# Ported from TDEP (github.com/tdep-developers/tdep), specifically
#   * `default_smearing` in `src/libolle/lo_electron_dispersion_relations.f90`
#     (builds a per-band baseline σ from max adjacent-frequency spacing)
#   * `adaptive_sigma(radius, gradient, default_sigma, scale)` in
#     `src/libolle/type_qpointmesh_integrationweights.f90`
#   * triplet combination σ = sqrt(σ₁² + σ₂² + σ₃²) in
#     `src/thermal_conductivity_2023/phononevents_gaussian.f90:95`
#
# Also mirrored in Ethan Meitz's LatticeDynamicsToolkit.jl
# (`src/harmonic/dispersion.jl::_adaptive_sigma`, `_default_smearing`).
#
# Physics: σ is computed per-mode from the mode speed. On non-degenerate
# modes |v(q, μ)| is gauge-invariant; on degenerate subspaces the individual
# diagonal |v| depends on the eigenbasis, so crystal callers pass the
# U(d)-invariant subspace RMS speed sqrt(Tr(V · V) / d) via ``velocity_norm``
# and average the baseline clamp across each degenerate group. Unlike the
# ShengBTE kernel (velocity difference in a Cartesian basis), the resulting σ
# is invariant under both degenerate-subspace U(d) rotations and the crystal
# point group.

ADAPTIVE_SIGMA_LARGEFACTOR = 4.0
ADAPTIVE_SIGMA_SMALLFACTOR = 0.25
ADAPTIVE_SIGMA_PREFACTOR = 2.0 * np.pi / np.sqrt(2.0)


def calculate_default_smearing_per_band(frequency):
    """
    TDEP-style baseline smearing per band.

    For each band μ, σ_default[μ] = max_j |f[j+1,μ] − f[j,μ]| over the sorted
    frequency list. Then the whole vector is floored by max(σ_default) / 5
    to avoid pathologically small σ on flat bands.

    Args:
        frequency (np.ndarray): shape (n_k, n_m), phonon frequencies in any
                                consistent unit (e.g. THz, rad/ps, or rad/s)

    Returns:
        np.ndarray, shape (n_m,): baseline σ per band, same units as frequency.
    """
    frequency = np.asarray(frequency)
    n_k, n_m = frequency.shape
    sigma_default = np.zeros(n_m, dtype=np.float64)
    for mu in range(n_m):
        f_sorted = np.sort(frequency[:, mu])
        gaps = np.abs(np.diff(f_sorted))
        sigma_default[mu] = gaps.max() if gaps.size else 0.0
    # Floor: help avoid issues when bands are flat. Matches TDEP's
    # `f = maximum(σs) / 5.0; σs = max.(σs, Ref(f))` in LDT.
    floor = sigma_default.max() / 5.0
    sigma_default = np.maximum(sigma_default, floor)
    return sigma_default


def calculate_adaptive_sigma_tdep(radius, velocity, default_sigma, scale=1.0,
                                  velocity_norm=None):
    """
    TDEP per-mode adaptive σ, matching TDEP ``adaptive_sigma`` and the Julia
    LDT ``_adaptive_sigma`` port (pinned by kaldo/tests/test_broadening_tdep.py).

        σ = scale * (2π/√2) * radius * speed(q, μ)

    clamped into [0.25 · default_σ · scale, 4 · default_σ · scale].

    Unit contract: ``radius`` is in 1/Å (excluding 2π) and
    ``ADAPTIVE_SIGMA_PREFACTOR = 2π/√2`` supplies the 2π factor converting
    ``radius`` to rad/Å. Multiplying by ``speed = ‖dω/dq‖`` (q in rad/Å)
    yields σ in angular frequency units (rad/s for Å/s velocities, or
    rad/ps for Å/ps velocities), and the clamp bounds inherit the units of
    ``default_sigma``. The cumulant F2 caller
    (kaldo/cumulant/free_energy.py) evaluates dω/dq in Å/s, passes a rad/s
    baseline, and receives widths in rad/s. The BTE caller
    (calculate_broadening_tdep below) converts THz frequencies to rad/ps
    for the baseline, evaluates σ in rad/ps with Å/ps speeds, and
    converts the result back to THz.

    Args:
        radius        (float):       effective per-q-point BZ-cell radius
        velocity      (np.ndarray):  shape (n_k, n_m, 3), mode velocities
        default_sigma (np.ndarray):  shape (n_m,) or (n_k, n_m), baseline σ
                                     (see `calculate_default_smearing_per_band`)
        scale         (float):       smearing prefactor (default 1.0)
        velocity_norm (np.ndarray, optional): shape (n_k, n_m) precomputed
                                     mode speed (e.g. U(d)-invariant subspace
                                     RMS speed). Defaults to ``‖velocity‖``.

    Returns:
        np.ndarray, shape (n_k, n_m): per-mode σ.
    """
    if velocity_norm is None:
        v_norm = np.linalg.norm(np.asarray(velocity), axis=-1)  # (n_k, n_m)
    else:
        v_norm = np.asarray(velocity_norm, dtype=np.float64)
    sigma = scale * ADAPTIVE_SIGMA_PREFACTOR * radius * v_norm
    default_sigma = np.asarray(default_sigma, dtype=np.float64)
    if default_sigma.ndim == 1:
        default_sigma = default_sigma[np.newaxis, :]
    low = default_sigma * ADAPTIVE_SIGMA_SMALLFACTOR * scale
    high = default_sigma * ADAPTIVE_SIGMA_LARGEFACTOR * scale
    sigma = np.maximum(sigma, low)
    sigma = np.minimum(sigma, high)
    return sigma


def calculate_bz_cell_radius(cell_inv, n_k_points):
    """
    Effective radius for TDEP's ``adaptive_sigma``.

    Matches TDEP (``src/libolle/type_qpointmesh_gridgeneration.f90``):

        V_primitive = |det(cell)| = 1 / |det(cell_inv)|
        r = cbrt( 3 / (V_primitive × N_q × 4π) )

    Note: TDEP operates in atomic units (bohr), and the formula is
    dimension-agnostic as long as ``cell_inv`` and the velocity used
    downstream share the same length unit. With ``radius`` in 1/Å (no
    2π), ``ADAPTIVE_SIGMA_PREFACTOR = 2π/√2`` supplies the 2π factor
    converting ``radius`` to rad/Å, so ``(2π/√2) * radius * ‖v‖`` with
    ``v = dω/dq`` (q in rad/Å) yields σ in angular frequency units
    (rad/s for Å/s velocities, or rad/ps for Å/ps velocities).

    This is NOT the Brillouin-zone volume including the (2π)³ factor:
    including (2π)³ in the volume multiplies the radius and the unclamped
    width σ by an extra factor of 2π because ``ADAPTIVE_SIGMA_PREFACTOR``
    already includes 2π.

    Args:
        cell_inv    (np.ndarray): inverse unit cell ``inv(cell)`` without 2π
        n_k_points  (int):        number of q-points in the mesh

    Returns:
        float: effective radius in reciprocal length units, matching
               ``cell_inv`` (Å⁻¹ for a cell in Å), without 2π.
    """
    cell_inv = np.asarray(cell_inv)
    # Primitive real-space volume V = 1 / |det(cell_inv)|  (cell_inv has no 2π).
    V_primitive = 1.0 / abs(np.linalg.det(cell_inv))
    return (3.0 / (V_primitive * float(n_k_points) * 4.0 * np.pi)) ** (1.0 / 3.0)


def calculate_broadening_tdep(velocity, frequency, cell_inv, n_k_points,
                              smearing_prefactor=1.0, velocity_norm=None):
    """
    TDEP-style adaptive broadening: per-mode σ (U(d)-invariant when
    ``velocity_norm`` provides the degenerate-subspace RMS speed).

    Args:
        velocity           (np.ndarray): shape (n_k, n_m, 3) in Å/ps
        frequency          (np.ndarray): shape (n_k, n_m) in THz
        cell_inv           (np.ndarray): shape (3, 3) in 1/Å (without 2π)
        n_k_points         (int):        mesh size (prod of kpts)
        smearing_prefactor (float):      TDEP `scale`, default 1.0
        velocity_norm      (np.ndarray, optional): shape (n_k, n_m) in Å/ps.
                                         When supplied, replaces ``‖velocity‖``
                                         and group-averages the per-band
                                         baseline clamp on degenerate subspaces.

    Returns:
        np.ndarray, shape (n_k, n_m): per-mode σ in THz (cyclic), matching
        `calculate_broadening_shengbte` and `third_bandwidth` so
        `calculate_dirac_delta_crystal` applies the 2π conversion once.

    Reference
    ---------
    Hellman, O., Steneteg, P., Abrikosov, I. A., & Simak, S. I.
    *Temperature dependent effective potential method for accurate free
    energy calculations of solids.* Phys. Rev. B **87**, 104111 (2013).
    doi:10.1103/PhysRevB.87.104111
    """
    freq = np.asarray(frequency, dtype=np.float64)
    omega = 2.0 * np.pi * freq
    default_sigma_omega = calculate_default_smearing_per_band(omega)
    if velocity_norm is not None:
        default_sigma_omega = np.broadcast_to(
            default_sigma_omega, freq.shape
        ).copy()
        for ik in range(freq.shape[0]):
            for group in degenerate_groups(freq[ik]):
                if group.stop - group.start > 1:
                    default_sigma_omega[ik, group] = np.mean(
                        default_sigma_omega[ik, group]
                    )
    radius = calculate_bz_cell_radius(cell_inv, n_k_points)
    sigma_omega = calculate_adaptive_sigma_tdep(
        radius,
        velocity,
        default_sigma_omega,
        scale=smearing_prefactor,
        velocity_norm=velocity_norm,
    )
    return sigma_omega / (2.0 * np.pi)


def combine_sigma_triplet_tdep(sigma_mode, index_k, mu, index_kpp_full):
    """
    Build the triplet σ for (q, μ) × (all q', μ') × (q'', μ''[q']) processes:

        σ_triplet[q', μ', μ''] = √( σ[q, μ]² + σ[q', μ']² + σ[q''(q'), μ'']² )

    Matches TDEP (`src/thermal_conductivity_2023/phononevents_gaussian.f90:95`)
    where `sigma = sqrt(sig1**2 + sig2**2 + sig3**2)` with `sig1, sig2, sig3`
    coming from `adaptive_sigma(radius, vel_i, default_smearing[b_i], scale)`.

    Args:
        sigma_mode     (tf.Tensor): shape (n_k, n_m), per-mode σ
        index_k        (int):       q-point index of the "central" mode
        mu             (int):       mode index of the "central" mode
        index_kpp_full (tf.Tensor): shape (n_k,) int — q''(q') partner index

    Returns:
        tf.Tensor, shape (n_k, n_m, n_m): triplet σ indexed by (q', μ', μ'').
    """
    sig1_sq = sigma_mode[index_k, mu] ** 2                               # scalar
    sig2_sq = sigma_mode[:, :, tf.newaxis] ** 2                          # (n_k, n_m, 1)
    sig3_sq = tf.gather(sigma_mode, index_kpp_full)[:, tf.newaxis, :] ** 2  # (n_k, 1, n_m)
    return tf.sqrt(sig1_sq + sig2_sq + sig3_sq)
