"""Three-phonon phase space, IFC3 projection, and collision kernels.

Crystal scattering has two logically separate sums. Reciprocal-grid momentum
conservation selects allowed mode triplets and a broadened delta approximates
energy conservation. Independently, each of the two real-space IFC3
translation axes contributes its Fourier phase. ``sparse_potential_mu`` is the
boundary where those source-aware phases and the three phonon eigenvectors are
contracted; the remaining routines form phase space, linewidths, and the
linearized collision operator from the projected matrix elements.
"""

from dataclasses import dataclass
from pathlib import Path
import warnings

import numpy as np
import scipy.sparse as sp
import ase.units as units
import torch
from kaldo.helpers.logger import get_logger, log_size
from kaldo.helpers.tools import timeit
from kaldo.controllers.dirac_kernel import gaussian_delta, triangular_delta, lorentz_delta
from kaldo.observables.harmonic_with_q import degenerate_groups

logging = get_logger()

# Constants
GAMMA_TO_THZ = 1e11 * units.mol * (units.mol / (10 * units.J)) ** 2
HBAR = units._hbar
THZ_TO_MEV = units.J * HBAR * 2 * np.pi * 1e15
_MODES_PER_CARD = 2048  # vibrations of a glass for each card that takes part
_LEAST_FREE_SHARE = 0.8  # of the largest free memory of all cards


@dataclass(frozen=True)
class SparseTensor:
    """Lightweight CPU coordinate-value container for sparse three-phonon channels.

    Stores ``indices`` (``int64``, shape ``(nnz, 2)``), ``values`` (``float64``,
    shape ``(nnz,)``), and ``dense_shape`` (``int64``, shape ``(2,)``) as CPU
    PyTorch tensors so ``.numpy()`` and persistence payloads stay lightweight
    and never pin GPU VRAM across modes.
    """

    indices: torch.Tensor
    values: torch.Tensor
    dense_shape: torch.Tensor

    def __init__(self, indices, values, dense_shape):
        object.__setattr__(
            self, "indices", torch.as_tensor(indices, dtype=torch.int64, device="cpu")
        )
        object.__setattr__(
            self, "values", torch.as_tensor(values, dtype=torch.float64, device="cpu")
        )
        object.__setattr__(
            self,
            "dense_shape",
            torch.as_tensor(dense_shape, dtype=torch.int64, device="cpu"),
        )


def get_torch_device():
    """Return CUDA device when available, otherwise CPU.

    Apple MPS does not support float64/complex128, so only CUDA is selected.
    """
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def glass_devices(n_modes):
    """Return the devices that share the work on a glass with ``n_modes`` vibrations.

    That is the usual one, or several CUDA cards when each gets at least ``_MODES_PER_CARD`` vibrations. Only cards of
    the same model as the usual one take part, and only with nearly as much free memory as the emptiest.
    """
    usual = get_torch_device()
    if usual.type != "cuda":
        return [usual]
    n_wanted = n_modes // _MODES_PER_CARD
    if n_wanted < 2 or torch.cuda.device_count() < 2:
        logging.info(f"1 of {torch.cuda.device_count()} cards works on {n_modes} vibrations")
        return [usual]
    current = torch.cuda.current_device()
    cards = [current] + [card for card in range(torch.cuda.device_count()) if card != current]
    same_model = [card for card in cards if torch.cuda.get_device_name(card) == torch.cuda.get_device_name(current)]
    free = {card: free_memory_bytes(torch.device("cuda", card)) for card in same_model}
    fit = [card for card in same_model if free[card] >= _LEAST_FREE_SHARE * max(free.values())]
    for card in cards:
        if card not in fit:
            reason = f"only {free[card] / 1e9:.1f} GB are free" if card in free else "it is another model"
            logging.info(f"Card {card} is left out: {reason}")
    used = fit[:n_wanted]
    logging.info(f"{len(used)} of {len(cards)} cards share the work on {n_modes} vibrations: {used}")
    return [torch.device("cuda", card) for card in used]


def free_memory_bytes(device):
    """Return the memory of a CUDA device that new tensors can use."""
    unused_by_torch = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    return torch.cuda.mem_get_info(device)[0] + unused_by_torch


def free_host_memory_bytes(system=Path("/")):
    """Return the host memory that this process can still use, or 0 where that cannot be read, as on macOS.

    A batch system or container may allow less than the machine has. Such a limit belongs to the control group of the
    process or to one above it. File caches count as free, because they make way.
    """
    try:
        meminfo = (system / "proc/meminfo").read_text().split()
        free = [1024 * int(meminfo[meminfo.index("MemAvailable:") + 1])]
        groups = [line.split(":", 2) for line in (system / "proc/self/cgroup").read_text().splitlines()]
        paths = {controller: path for _, controllers, path in groups for controller in controllers.split(",")}
        if "memory" in paths:  # version 1
            root, path = system / "sys/fs/cgroup/memory", paths["memory"]
            limit, usage, cache = "memory.limit_in_bytes", "memory.usage_in_bytes", "total_inactive_file"
        else:  # version 2
            root, path = system / "sys/fs/cgroup", paths[""]
            limit, usage, cache = "memory.max", "memory.current", "inactive_file"
        group = root / path.lstrip("/")
        if not group.is_dir():
            return 0
        for folder in (group, *group.parents):
            if folder == root.parent:
                break
            if (folder / limit).exists() and (folder / limit).read_text().strip() != "max":
                statistics = (folder / "memory.stat").read_text().split()
                used = int((folder / usage).read_text()) - int(statistics[statistics.index(cache) + 1])
                free.append(int((folder / limit).read_text()) - used)
    except (OSError, ValueError, IndexError, KeyError):
        return 0
    return max(0, min(free))


def _resolve_device(*values):
    """Return the device of the first tensor argument, else ``get_torch_device()``."""
    for value in values:
        if isinstance(value, torch.Tensor):
            return value.device
    return get_torch_device()


def build_csr_tensor(rows, cols, data, shape, device):
    """Build a canonical sorted float64 CSR tensor on ``device``."""
    mat = sp.coo_matrix((data, (rows, cols)), shape=shape, dtype=np.float64).tocsr()
    mat.sort_indices()
    crow = torch.from_numpy(mat.indptr.astype(np.int64)).to(device)
    col = torch.from_numpy(mat.indices.astype(np.int64)).to(device)
    val = torch.from_numpy(mat.data.astype(np.float64)).to(device)
    return csr_tensor(crow, col, val, shape)


def csr_tensor(first_entry, columns, values, shape):
    """Return the CSR tensor of these arrays, which are not checked, without PyTorch's notice about its beta state."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta state")
        return torch.sparse_csr_tensor(first_entry, columns, values, size=shape, check_invariants=False)


def spmm_real_complex(csr_f64, mat_c128):
    """Multiply real float64 CSR matrix by complex128 dense 2D matrix."""
    re = torch.sparse.mm(csr_f64, mat_c128.real.contiguous())
    im = torch.sparse.mm(csr_f64, mat_c128.imag.contiguous())
    return torch.complex(re, im)


def calculate_ps_and_gamma(sparse_phase, sparse_potential, population, is_balanced, n_phonons, is_amorphous,
                           is_gamma_tensor_enabled=False, hbar_factor=1):
    # Set up the output array
    if is_gamma_tensor_enabled:
        shape = (n_phonons, 2 + n_phonons)
        log_size(shape, name="scattering_tensor")
        ps_and_gamma = np.zeros((n_phonons, 2 + n_phonons), dtype=np.float64)
    else:
        ps_and_gamma = np.zeros((n_phonons, 2), dtype=np.float64)

    pop = np.asarray(population, dtype=np.float64)

    for nu_single in range(n_phonons):
        population_0 = pop[nu_single]

        for is_plus in (0, 1):
            phase_entry = sparse_phase[nu_single][is_plus]
            if phase_entry is None:
                continue

            indices = np.asarray(phase_entry.indices, dtype=np.int64)
            nup_vec = indices[:, 0]
            nupp_vec = indices[:, 1]
            sparse_phase_nu = np.asarray(phase_entry.values, dtype=np.float64)
            # Apply hbar_factor to potential values for classical/quantum
            sparse_pot_nu = (
                np.asarray(sparse_potential[nu_single][is_plus].values, dtype=np.float64)
                * hbar_factor
            )

            population_1 = pop[nup_vec]
            population_2 = pop[nupp_vec]

            single_pop_delta = population_delta(
                is_plus, population_1, population_2, population_0, is_balanced
            )

            # Accumulate phase space and gamma
            ps_and_gamma[nu_single, 0] += float(np.dot(sparse_phase_nu, single_pop_delta))
            contrib = sparse_pot_nu * sparse_phase_nu * single_pop_delta
            ps_and_gamma[nu_single, 1] += float(np.sum(contrib))

            # Handle gamma tensor for crystal case
            if is_gamma_tensor_enabled:
                result_nup = np.bincount(nup_vec, weights=contrib, minlength=n_phonons)
                result_nupp = np.bincount(nupp_vec, weights=contrib, minlength=n_phonons)
                if is_plus:
                    ps_and_gamma[nu_single, 2:] -= result_nup
                else:
                    ps_and_gamma[nu_single, 2:] += result_nup
                ps_and_gamma[nu_single, 2:] += result_nupp

    return ps_and_gamma


def sparse_potential_mu(
    nu_single, evect_tf, sparse_phase, index_k, mu, n_k_points, n_modes, is_plus, is_sparse,
    index_kpp_full, _chi_k, second_minus, second_minus_chi, third_tf, n_translations, omega, hbar,
    third_nu=None, chi_prod=None, second_T=None, third_ev=None,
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
    evect_tf : torch.Tensor
        Mass-rescaled eigenvectors with shape ``(n_q, n_modes, n_modes)``.
    sparse_phase : SparseTensor
        Allowed partner indices for one decay or absorption channel.
    is_plus : bool
        Select absorption when true and decay when false.
    third_tf : torch.Tensor
        IFC3 reshaped so its two translation axes each have length
        ``n_translations`` (real ``float64`` CSR when ``is_sparse=True`` or
        dense rank-3 tensor when ``is_sparse=False``).
    _chi_k : torch.Tensor
        Fourier phases ``exp(2*pi*i*q.R)`` with shape
        ``(n_q, n_translations)``.
    n_translations : int
        Size of the compiled or literal IFC3 translation support.
    omega : array-like
        Positive angular frequencies in kALDo's internal units.

    Returns
    -------
    SparseTensor
        Frequency-normalized squared matrix elements on exactly the indices
        supplied by ``sparse_phase``.
    """
    with torch.inference_mode():
        device = _resolve_device(evect_tf)
        evect_t = torch.as_tensor(evect_tf, dtype=torch.complex128, device=device)

        idx_t = torch.as_tensor(sparse_phase.indices, dtype=torch.long, device=device)
        nup_vec = idx_t[:, 0]
        nupp_vec = idx_t[:, 1]

        index_kp_vec = torch.div(nup_vec, n_modes, rounding_mode="floor")
        mup_vec = nup_vec % n_modes
        mupp_vec = nupp_vec % n_modes

        if chi_prod is None or second_T is None or third_ev is None:
            kpp_t = torch.as_tensor(index_kpp_full, dtype=torch.long, device=device)
            chi_k_t = torch.as_tensor(_chi_k, dtype=torch.complex128, device=device)
            second_minus_t = torch.as_tensor(second_minus, dtype=torch.complex128, device=device)
            second_minus_chi_t = torch.as_tensor(second_minus_chi, dtype=torch.complex128, device=device)
            second, second_chi = (evect_t, chi_k_t) if is_plus else (second_minus_t, second_minus_chi_t)
            second_T = second.transpose(1, 2).contiguous()
            third_ev = evect_t[kpp_t].conj()
            third_chi = chi_k_t[kpp_t].conj()
            chi_prod = (second_chi.unsqueeze(2) * third_chi.unsqueeze(1)).reshape(
                n_k_points, n_translations * n_translations
            )

        if third_nu is None:
            if is_sparse:
                third_nu_t = spmm_real_complex(third_tf, evect_t[index_k, :, mu:mu + 1])
                third_nu_t = (
                    third_nu_t.reshape(n_translations, n_modes, n_translations, n_modes)
                    .permute(0, 2, 1, 3)
                    .reshape(n_translations * n_translations, n_modes * n_modes)
                )
            else:
                third_dense = torch.as_tensor(third_tf, dtype=torch.complex128, device=device)
                third_nu_t = torch.tensordot(evect_t[index_k, :, mu], third_dense, dims=([0], [0]))
                third_nu_t = (
                    third_nu_t.reshape(n_translations, n_modes, n_translations, n_modes)
                    .permute(0, 2, 1, 3)
                    .reshape(n_translations * n_translations, n_modes * n_modes)
                )
        else:
            third_nu_t = third_nu

        scaled_potential = (chi_prod @ third_nu_t).reshape(n_k_points, n_modes, n_modes)
        scaled_potential = torch.bmm(torch.bmm(second_T, scaled_potential), third_ev)
        pot_sel = scaled_potential[index_kp_vec, mup_vec, mupp_vec]

        pot_sq = pot_sel.real * pot_sel.real + pot_sel.imag * pot_sel.imag
        omega_flat = torch.as_tensor(omega, dtype=torch.float64, device=device).reshape(-1)
        w0 = omega_flat[nu_single]
        w1 = omega_flat[nup_vec]
        w2 = omega_flat[nupp_vec]
        valid_w = (w0 > 0) & (w1 > 0) & (w2 > 0)
        denom_w = torch.where(valid_w, w0 * w1 * w2, torch.ones_like(w1))
        pot_times_dirac = torch.where(
            valid_w,
            pot_sq * (np.pi * hbar / 4.0 * GAMMA_TO_THZ / n_k_points) / denom_w,
            torch.zeros_like(w1),
        )

    return SparseTensor(
        indices=sparse_phase.indices,
        values=pot_times_dirac.cpu(),
        dense_shape=sparse_phase.dense_shape,
    )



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
    omega_np = omega.detach().cpu().numpy() if isinstance(omega, torch.Tensor) else np.asarray(omega)
    active_mode = np.asarray(physical_mode, dtype=bool) & (omega_np > 0)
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

    with torch.inference_mode():
        device = _resolve_device(sigma_tf, omega)
        sigma_t = torch.as_tensor(sigma_tf, dtype=torch.float64, device=device)
        omega_t = torch.as_tensor(omega, dtype=torch.float64, device=device)
        active_t = torch.as_tensor(active_mode, dtype=torch.bool, device=device)
        kpp_t = torch.as_tensor(index_kpp_full, dtype=torch.long, device=device)

        second_sign = int(is_plus) * 2 - 1
        omegas_difference_signed = (
            omega_t[index_k, mu]
            + second_sign * omega_t.unsqueeze(2)
            - omega_t[kpp_t].unsqueeze(1)
        )
        condition = (
            (omegas_difference_signed.abs() < default_delta_threshold * 2.0 * np.pi * sigma_t)
            & active_t.unsqueeze(2)
            & active_t[kpp_t].unsqueeze(1)
        )
        interactions = torch.nonzero(condition, as_tuple=False)

        if interactions.shape[0] <= 0:
            return None

        index_kp_vec = interactions[:, 0]
        index_kpp_vec = kpp_t[index_kp_vec]
        mup_vec = interactions[:, 1]
        mupp_vec = interactions[:, 2]
        omegas_difference_sel = omegas_difference_signed[index_kp_vec, mup_vec, mupp_vec]

        sigma_sel = sigma_t[index_kp_vec, mup_vec, mupp_vec] if sigma_t.ndim != 0 else sigma_t
        dirac_delta_vals = broadening_function(omegas_difference_sel, 2.0 * np.pi * sigma_sel)

        # Convert to flattened indices to match amorphous format (n_phonons, n_phonons)
        nup_indices = index_kp_vec * n_modes + mup_vec
        nupp_indices = index_kpp_vec * n_modes + mupp_vec
        indices = torch.stack((nup_indices, nupp_indices), dim=-1)

    return SparseTensor(
        indices=indices.cpu(),
        values=dirac_delta_vals.cpu(),
        dense_shape=[n_k_points * n_modes, n_k_points * n_modes],
    )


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
    omega_np = omega.detach().cpu().numpy() if isinstance(omega, torch.Tensor) else np.asarray(omega)
    active_mode = np.asarray(physical_mode, dtype=bool)[0] & (omega_np[0] > 0)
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


    with torch.inference_mode():
        device = _resolve_device(sigma_tf, omega)
        sigma_t = torch.as_tensor(sigma_tf, dtype=torch.float64, device=device)
        omega_0 = torch.as_tensor(omega[0], dtype=torch.float64, device=device)
        active_t = torch.as_tensor(active_mode, dtype=torch.bool, device=device)

        second_sign = int(is_plus) * 2 - 1
        omegas_difference = torch.abs(
            omega_0[mu] + second_sign * omega_0.unsqueeze(1) - omega_0.unsqueeze(0)
        )
        condition = (
            (omegas_difference < delta_threshold * 2.0 * np.pi * sigma_t)
            & active_t.unsqueeze(1)
            & active_t.unsqueeze(0)
        )
        interactions = torch.nonzero(condition, as_tuple=False)

        if interactions.shape[0] <= 0:
            return None

        mup_vec = interactions[:, 0]
        mupp_vec = interactions[:, 1]
        omegas_difference_sel = omegas_difference[mup_vec, mupp_vec]
        sparse_phase_vals = broadening_function(omegas_difference_sel, 2.0 * np.pi * sigma_t)

    return SparseTensor(
        indices=interactions.cpu(),
        values=sparse_phase_vals.cpu(),
        dense_shape=[n_phonons, n_phonons],
    )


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
        velocity_tf (torch.Tensor):   shape (n_k, n_m, 3), mode velocities
        cell_inv    (np.ndarray):     shape (3, 3), inverse unit cell; rows are the
                                      reciprocal basis vectors (no 2π)
        k_size      (array-like):     shape (3,), mesh dimensions
        index_kpp_vec (torch.Tensor): shape (n_k,) int — for each q' index,
                                      the corresponding q'' = q ± q' index

    Returns:
        torch.Tensor, shape (n_k, n_m, n_m): per-pair σ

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
    with torch.inference_mode():
        device = _resolve_device(velocity_tf)
        vel_t = torch.as_tensor(velocity_tf, dtype=torch.float64, device=device)
        kpp_t = torch.as_tensor(index_kpp_vec, dtype=torch.long, device=device)
        delta_k_t = torch.as_tensor(np.asarray(cell_inv) / np.asarray(k_size), dtype=torch.float64, device=device)
        v_proj = torch.matmul(vel_t, delta_k_t.T)
        v_diff = v_proj.unsqueeze(2) - v_proj[kpp_t].unsqueeze(1)
        base_sigma = torch.sqrt((v_diff * v_diff).sum(dim=-1) / 6.0)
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
        sigma_mode     (torch.Tensor): shape (n_k, n_m), per-mode σ
        index_k        (int):          q-point index of the "central" mode
        mu             (int):          mode index of the "central" mode
        index_kpp_full (torch.Tensor): shape (n_k,) int — q''(q') partner index

    Returns:
        torch.Tensor, shape (n_k, n_m, n_m): triplet σ indexed by (q', μ', μ'').
    """
    with torch.inference_mode():
        device = _resolve_device(sigma_mode)
        sigma_t = torch.as_tensor(sigma_mode, dtype=torch.float64, device=device)
        kpp_t = torch.as_tensor(index_kpp_full, dtype=torch.long, device=device)
        sig1_sq = sigma_t[index_k, mu].square()
        sig2_sq = sigma_t.square().unsqueeze(2)
        sig3_sq = sigma_t[kpp_t].square().unsqueeze(1)
        return torch.sqrt(sig1_sq + sig2_sq + sig3_sq)
