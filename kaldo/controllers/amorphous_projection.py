"""Phase space and linewidths of amorphous systems at Gamma: the entrance, and the streaming loop.

Phase space and linewidths alone, with ``is_balanced=False``, come from
:func:`glass_ps_and_gamma`, which prepares them for
:mod:`kaldo.controllers.amorphous_processes`; the method is described there. The
streaming loop described here calculates the rest: the full scattering tensor,
``is_balanced=True``, and one set of populations in double precision when the IFC3
change with the exchange of their atoms. Four passes over the processes are not
faster than the loop there.

The loop computes ``V[mu, r, c] = sum_{i,j,k} Phi[i,j,k] e[i,mu] e[j,r] e[k,c]`` for
amorphous (Gamma-only) systems without materializing the O(N_modes^3)
per-mode sparse triplet lists:

1. Pack the folded Gamma IFC3 into unique ``(j, i)`` pair rows with a CSR
   matrix over ``k`` (``n_pairs << n_modes^2`` on large disordered cells).
2. Stage 1 (sparse ``k -> c``): contract ``k`` against frequency-sorted column
   blocks of ``e`` with ``torch.sparse.mm``.
3. Stage 2 (pair-sparse ``i -> mu``): contract only active ``i`` partners per
   ``j`` into ``(mode_block, n_modes, col_block)`` via padded batched
   ``torch.bmm`` chunks, skipping any ``(col_block, mode_block)`` pair whose
   energy windows are empty.
4. Stage 3 (energy-windowed ``j -> r``): contract ``j`` only over each
   channel's contiguous frequency-band slice ``[r_lo, r_hi)`` in one batched
   ``torch.matmul`` and reduce directly into phase space, linewidths, and
   (optionally) the full scattering tensor with zero host-device syncs.

Peak working memory is bounded to O(N_modes^2) across all broadening shapes
(``gauss``, ``lorentz``, ``triangle``), balanced/unbalanced occupations,
classical/quantum statistics, and both scalar and full-tensor reductions.
"""

import numbers

import numpy as np
import torch

from kaldo.controllers.amorphous_processes import Broadening, Vibrations, project_processes
from kaldo.controllers.anharmonic import (
    GAMMA_TO_THZ,
    HBAR,
    build_csr_tensor,
    free_memory_bytes,
    get_torch_device,
    glass_devices,
    population_delta,
)
from kaldo.controllers.dirac_kernel import (
    DELTA_THRESHOLD,
    gaussian_delta,
    lorentz_delta,
    triangular_delta,
)
from kaldo.helpers.logger import get_logger, log_size
from kaldo.helpers.tools import timeit

logging = get_logger()

LINEWIDTH_PRECISIONS = {"fp64": torch.float64, "fp32": torch.float32}
_CPU_WORKSPACE_BYTES = 256 * 1024 ** 2
_CUDA_WORKSPACE_SHARE = 0.7  # of the memory left beside the eigenvectors and the IFC3
_STAGE3_SCRATCH_BYTES = 64 * 1024 ** 2
_MAX_COL_BLOCK = 128
_MAX_MODE_BLOCK = 64
_J_CHUNK = 128


def _resolve_broadening(broadening_shape: str):
    if broadening_shape == "gauss":
        return gaussian_delta, DELTA_THRESHOLD
    if broadening_shape == "lorentz":
        return lorentz_delta, DELTA_THRESHOLD
    if broadening_shape == "triangle":
        return triangular_delta, 1
    raise ValueError(f"Broadening function {broadening_shape!r} not implemented")


def validate_amorphous_sigma(sigma) -> float:
    """Validate and return a finite positive scalar broadening width for amorphous projection."""
    if isinstance(sigma, (bool, np.bool_)):
        raise ValueError(
            f"amorphous projection requires a finite positive scalar third_bandwidth, got {sigma!r}"
        )
    if isinstance(sigma, (np.ndarray, list, tuple)):
        arr = np.asarray(sigma)
        if arr.dtype == bool or arr.size != 1:
            raise ValueError(
                f"amorphous projection requires a finite positive scalar third_bandwidth, got {sigma!r}"
            )
        sigma = arr.reshape(-1)[0].item()
    if isinstance(sigma, (bool, np.bool_)) or not isinstance(sigma, numbers.Real):
        raise ValueError(
            f"amorphous projection requires a finite positive scalar third_bandwidth, got {sigma!r}"
        )
    width = float(sigma)
    if not np.isfinite(width) or width <= 0.0:
        raise ValueError(
            f"amorphous projection requires a finite positive scalar third_bandwidth, got {sigma!r}"
        )
    return width


def _extract_gamma_triplets(third, n_modes: int):
    """Extract folded Gamma-point ``(i, j, k, data)`` triplets without COO.sum overhead."""
    value = getattr(third, "value", None)
    if (
        value is not None
        and hasattr(value, "coords")
        and hasattr(value, "data")
        and getattr(value, "fill_value", 0) == 0
        and hasattr(third, "atoms")
        and hasattr(third, "n_translations")
    ):
        n_atoms = len(third.atoms)
        n_t = int(third.n_translations)
        if 3 * n_atoms == n_modes:
            rank8_shape = (n_atoms, 3, n_t, n_atoms, 3, n_t, n_atoms, 3)
            flat_shape = (n_modes, n_t * n_modes, n_t * n_modes)
            if value.shape == rank8_shape:
                coords = value.coords
                i_idx = np.asarray(coords[0], dtype=np.int64) * 3 + np.asarray(coords[1], dtype=np.int64)
                j_idx = np.asarray(coords[3], dtype=np.int64) * 3 + np.asarray(coords[4], dtype=np.int64)
                k_idx = np.asarray(coords[6], dtype=np.int64) * 3 + np.asarray(coords[7], dtype=np.int64)
                return i_idx, j_idx, k_idx, np.asarray(value.data, dtype=np.float64)
            if value.shape == flat_shape:
                coords = value.coords
                i_idx = np.asarray(coords[0], dtype=np.int64)
                j_idx = np.asarray(coords[1], dtype=np.int64) % n_modes
                k_idx = np.asarray(coords[2], dtype=np.int64) % n_modes
                return i_idx, j_idx, k_idx, np.asarray(value.data, dtype=np.float64)

    gamma_third = third.gamma_contracted_value()
    if hasattr(gamma_third, "coords"):
        if np.any(gamma_third.fill_value != 0):
            raise ValueError(f"third-order force constants must have fill value 0, got {gamma_third.fill_value}")
        coords = gamma_third.coords
        i_idx = np.asarray(coords[0], dtype=np.int64)
        j_idx = np.asarray(coords[1], dtype=np.int64)
        k_idx = np.asarray(coords[2], dtype=np.int64)
        data = np.asarray(gamma_third.data, dtype=np.float64)
    else:
        arr = np.asarray(gamma_third, dtype=np.float64)
        nz = np.nonzero(arr)
        i_idx, j_idx, k_idx = (
            nz[0].astype(np.int64),
            nz[1].astype(np.int64),
            nz[2].astype(np.int64),
        )
        data = arr[nz]
    return i_idx, j_idx, k_idx, data


def _pack_gamma_pair_csr(i_idx, j_idx, k_idx, data, n_modes: int, device):
    """Fold Gamma IFC3 into unique ``(j, i)`` pair rows and a CSR tensor over ``k``."""
    if data.size == 0:
        empty_i64 = np.empty(0, dtype=np.int64)
        return None, empty_i64, np.zeros(n_modes + 1, dtype=np.int64)

    pair_keys = j_idx * n_modes + i_idx
    unique_pairs, inv_pair = np.unique(pair_keys, return_inverse=True)
    pair_j = unique_pairs // n_modes
    pair_i = unique_pairs % n_modes
    j_ptr = np.searchsorted(pair_j, np.arange(n_modes + 1, dtype=np.int64))
    csr = build_csr_tensor(inv_pair, k_idx, data, (unique_pairs.size, n_modes), device)
    return csr, pair_i, j_ptr


def _build_j_chunks(j_ptr: np.ndarray, n_modes: int, device: torch.device):
    """Precompute padded scatter indices per ``j``-chunk, capping padding bloat to <=2x."""
    j_counts = np.diff(j_ptr)
    chunks = []
    j0 = 0
    while j0 < n_modes:
        if j_counts[j0] == 0:
            j0 += 1
            continue
        j1 = j0 + 1
        max_d = int(j_counts[j0])
        cur_pairs = max_d
        while j1 < n_modes and (j1 - j0) < _J_CHUNK:
            d = int(j_counts[j1])
            next_max_d = max(max_d, d)
            next_pairs = cur_pairs + d
            next_padded = (j1 - j0 + 1) * next_max_d
            if next_padded > 2 * next_pairs:
                break
            max_d = next_max_d
            cur_pairs = next_pairs
            j1 += 1
        counts = j_counts[j0:j1]
        chunk_n = j1 - j0
        p_start = int(j_ptr[j0])
        p_stop = int(j_ptr[j1])
        n_p = p_stop - p_start
        local_j = np.repeat(np.arange(chunk_n, dtype=np.int64), counts)
        offsets = np.arange(n_p, dtype=np.int64) - np.repeat(
            j_ptr[j0:j1] - p_start, counts
        )
        flat_dst = torch.from_numpy(local_j * max_d + offsets).to(device)
        chunks.append((j0, j1, chunk_n, max_d, p_start, p_stop, flat_dst))
        j0 = j1
    return chunks


def _choose_block_sizes(
    n_modes: int,
    n_pairs: int,
    total_padded_rows: int,
    max_chunk_padded: int,
    max_chunk_n: int,
    workspace_bytes: float,
) -> tuple[int, int]:
    """Choose ``(col_block, mode_block)`` keeping live Stage-1/2 buffers within ``workspace_bytes``."""
    col_block = min(_MAX_COL_BLOCK, n_modes)
    mode_block = min(_MAX_MODE_BLOCK, n_modes)

    def live_bytes(cb: int, mb: int) -> int:
        # Account for contracted + pad_c_chunks + inter + per-chunk (pad_e + out_chunk)
        # with 2x headroom for temporary overlap during reassignment.
        return 2 * 8 * (
            (n_pairs + total_padded_rows) * cb
            + (mb * n_modes + max_chunk_n * mb) * cb
            + max_chunk_padded * mb
        )

    while live_bytes(col_block, mode_block) > workspace_bytes:
        if mode_block > 16 and mode_block >= col_block:
            mode_block = max(1, mode_block // 2)
        elif col_block > 1:
            col_block = max(1, col_block // 2)
        elif mode_block > 1:
            mode_block = max(1, mode_block // 2)
        else:
            break
    return col_block, mode_block


def _channel_row_bounds(
    w_mu_min: float,
    w_mu_max: float,
    w_c_min: float,
    w_c_max: float,
    omega_s: np.ndarray,
    first_active: int,
    margin: float,
) -> list[tuple[int, int, int]]:
    """Return non-empty ``(is_plus, r_lo, r_hi)`` active row slices for ``(mode_block, col_block)``."""
    bounds = []
    for is_plus in (0, 1):
        if is_plus == 0:
            r_lo = max(first_active, int(np.searchsorted(omega_s, w_mu_min - w_c_max - margin, side="left")))
            r_hi = int(np.searchsorted(omega_s, w_mu_max - w_c_min + margin, side="right"))
        else:
            r_lo = max(first_active, int(np.searchsorted(omega_s, w_c_min - w_mu_max - margin, side="left")))
            r_hi = int(np.searchsorted(omega_s, w_c_max - w_mu_min + margin, side="right"))
        if r_hi > r_lo:
            bounds.append((is_plus, r_lo, r_hi))
    return bounds


def _pad_contracted_chunks(
    contracted: torch.Tensor, j_chunks, device: torch.device
) -> list[torch.Tensor]:
    """Scatter Stage-1 rows into padded ``(chunk_n, max_d, col_width)`` slabs once per col_block."""
    col_width = contracted.shape[1]
    padded = []
    for _, _, chunk_n, max_d, p_start, p_stop, flat_dst in j_chunks:
        pad_c = torch.zeros((chunk_n * max_d, col_width), dtype=torch.float64, device=device)
        pad_c.index_copy_(0, flat_dst, contracted[p_start:p_stop])
        padded.append(pad_c.view(chunk_n, max_d, col_width))
    return padded


def _stage2_contract_i(
    evect_block: torch.Tensor,
    pad_c_chunks: list[torch.Tensor],
    pair_i_t: torch.Tensor,
    j_chunks,
    n_modes: int,
    col_width: int,
    device: torch.device,
) -> torch.Tensor:
    """Contract central index ``i`` into ``(block_len, n_modes, col_width)``."""
    block_len = evect_block.shape[1]
    inter = torch.zeros((block_len, n_modes, col_width), dtype=torch.float64, device=device)
    for (j0, j1, chunk_n, max_d, p_start, p_stop, flat_dst), pad_c in zip(j_chunks, pad_c_chunks):
        pad_e = torch.zeros((chunk_n * max_d, block_len), dtype=torch.float64, device=device)
        pad_e.index_copy_(0, flat_dst, evect_block.index_select(0, pair_i_t[p_start:p_stop]))
        out_chunk = torch.bmm(pad_e.view(chunk_n, max_d, block_len).transpose(1, 2), pad_c)
        inter[:, j0:j1, :] = out_chunk.transpose(0, 1)
    return inter


def glass_ps_and_gamma(third, eigenvectors, omega, physical_mode, populations, hbar_factors, sigma, broadening_shape,
                       precision="fp64"):
    """Return the phase space and the linewidths of a glass for several sets of populations at once.

    Parameters
    ----------
    third : ThirdOrder
    eigenvectors : (n_modes, n_modes) float array, mass-scaled, one column per mode
    omega : (n_modes,) float array, angular frequencies in rad/ps
    physical_mode : (n_modes,) bool array
    populations : list of (n_modes,) float arrays, for example one per temperature
    hbar_factors : list of float, one factor of the linewidths per population
    sigma : float, ``third_bandwidth`` in THz
    broadening_shape : {'gauss', 'lorentz', 'triangle'}
    precision : key of ``LINEWIDTH_PRECISIONS``
        Number format of the matrix products; squares and sums are always double precision.

    Returns
    -------
    list of (n_modes, 2) float64 arrays, one per population
    """
    function, threshold = _resolve_broadening(broadening_shape)
    width = 2.0 * np.pi * validate_amorphous_sigma(sigma)
    omega = np.asarray(omega, dtype=np.float64)
    population_sets = np.stack(populations, axis=1).astype(np.float64)
    result = np.zeros((*population_sets.shape, 2), dtype=np.float64)
    active = np.flatnonzero(np.asarray(physical_mode, dtype=bool) & np.isfinite(omega) & (omega > 0.0))
    active = active[np.argsort(omega[active], kind="stable")]
    if active.size:
        first, last = active[0], active[-1]
        is_one_range = np.array_equal(active, np.arange(first, last + 1))  # the usual order; a slice needs no copy
        columns = slice(first, last + 1) if is_one_range else active
        processes = project_processes(
            _extract_gamma_triplets(third, omega.size),
            Vibrations(omega[active], np.asarray(eigenvectors, dtype=np.float64)[:, columns]),
            population_sets[active],
            Broadening(function, width, threshold * width),
            LINEWIDTH_PRECISIONS[precision],
            glass_devices(omega.size),
            with_four_passes=len(populations) > 1 or precision != "fp64",
        )
        if processes is None:
            return [_streaming_loop(third, eigenvectors, omega, physical_mode, populations[0], sigma, broadening_shape,
                                    is_balanced=False, hbar_factor=hbar_factors[0], is_gamma_tensor_enabled=False)]
        result[active] = processes
        result[..., 1] *= hbar_factors
    return list(np.moveaxis(result, 1, 0))


def require_nonzero_occupations(population):
    """Raise if a vibration is not occupied: ``is_balanced=True`` divides by the occupations."""
    if np.any(population <= 0.0):
        raise ValueError("is_balanced=True divides by the occupations, but some are zero at this temperature")


@timeit
def stream_amorphous_ps_and_gamma(
    third,
    eigenvectors: np.ndarray,
    omega: np.ndarray,
    physical_mode: np.ndarray,
    population: np.ndarray,
    sigma,
    broadening_shape: str,
    is_balanced: bool,
    hbar_factor: float = 1.0,
    is_gamma_tensor_enabled: bool = False,
    precision: str = "fp64",
) -> np.ndarray:
    """Compute Gamma-only phase space, linewidths, and optional gamma tensor.

    Phase space and linewidths with ``is_balanced=False`` come from :func:`glass_ps_and_gamma`, the rest from
    the streaming loop, which exists in double precision only.
    """
    if not is_balanced and not is_gamma_tensor_enabled:
        return glass_ps_and_gamma(third, eigenvectors, omega, physical_mode, [population], [hbar_factor], sigma,
                                  broadening_shape, precision)[0]
    if precision != "fp64":
        raise ValueError(f"precision={precision!r} exists only for is_balanced=False and without the gamma tensor")
    return _streaming_loop(third, eigenvectors, omega, physical_mode, population, sigma, broadening_shape, is_balanced,
                           hbar_factor, is_gamma_tensor_enabled)


def _streaming_loop(third, eigenvectors, omega, physical_mode, population, sigma, broadening_shape, is_balanced,
                    hbar_factor, is_gamma_tensor_enabled):
    """Calculate :func:`stream_amorphous_ps_and_gamma` with the loop described at the top, in double precision."""
    broadening_fn, delta_threshold = _resolve_broadening(broadening_shape)
    sigma_val = validate_amorphous_sigma(sigma)

    omega_np = np.asarray(omega, dtype=np.float64).reshape(-1)
    n_modes = omega_np.size
    phys_np = np.asarray(physical_mode, dtype=bool).reshape(-1)
    pop_np = np.asarray(population, dtype=np.float64).reshape(-1)
    evect_np = np.asarray(eigenvectors, dtype=np.float64)

    out_cols = 2 + n_modes if is_gamma_tensor_enabled else 2
    if is_gamma_tensor_enabled:
        log_size((n_modes, out_cols), name="scattering_tensor")
    out_np = np.zeros((n_modes, out_cols), dtype=np.float64)

    active_np = phys_np & np.isfinite(omega_np) & (omega_np > 0.0)
    n_active = int(np.count_nonzero(active_np))
    if n_active == 0:
        return out_np
    if is_balanced:
        require_nonzero_occupations(pop_np[active_np])

    # Sort modes by frequency; all inactive modes map to 0.0 and sit in [0, first_active),
    # so active modes occupy one contiguous slice [first_active, n_modes).
    omega_clean = np.where(active_np, omega_np, 0.0)
    order = np.argsort(omega_clean, kind="stable")
    is_sorted = bool(np.all(order == np.arange(n_modes)))
    if not is_sorted:
        omega_s = omega_clean[order]
        pop_s = pop_np[order]
        evect_s = np.ascontiguousarray(evect_np[:, order])
    else:
        omega_s = omega_clean
        pop_s = pop_np
        evect_s = np.ascontiguousarray(evect_np)
    first_active = n_modes - n_active

    device = get_torch_device()
    triplets = _extract_gamma_triplets(third, n_modes)
    csr_ji_k, pair_i_np, j_ptr = _pack_gamma_pair_csr(*triplets, n_modes, device)
    n_pairs = pair_i_np.size

    if n_pairs > 0:
        j_chunks = _build_j_chunks(j_ptr, n_modes, device)
        total_padded_rows = sum(chunk_n * max_d for _, _, chunk_n, max_d, _, _, _ in j_chunks)
        max_chunk_padded = max((chunk_n * max_d for _, _, chunk_n, max_d, _, _, _ in j_chunks), default=0)
        max_chunk_n = max((chunk_n for _, _, chunk_n, _, _, _, _ in j_chunks), default=0)
        workspace_bytes = _CPU_WORKSPACE_BYTES
        if device.type == "cuda":
            basis_bytes = 2 * evect_s.nbytes
            workspace_bytes = _CUDA_WORKSPACE_SHARE * (free_memory_bytes(device) - basis_bytes)
        col_block, mode_block = _choose_block_sizes(
            n_modes, n_pairs, total_padded_rows, max_chunk_padded, max_chunk_n, workspace_bytes
        )
    else:
        j_chunks = []
        col_block = min(_MAX_COL_BLOCK, n_active)
        mode_block = min(_MAX_MODE_BLOCK, n_active)

    angular_sigma = 2.0 * np.pi * sigma_val
    threshold = delta_threshold * angular_sigma
    margin = threshold + threshold * 1e-6 + 1e-12
    prefactor = (np.pi * HBAR / 4.0 * GAMMA_TO_THZ) * float(hbar_factor)

    logging.info(
        "Streaming amorphous projection (%s): modes=%d, pairs=%d, col_block=%d, mode_block=%d",
        device.type,
        n_modes,
        n_pairs,
        col_block,
        mode_block,
    )

    with torch.inference_mode():
        omega_t = torch.from_numpy(omega_s).to(device=device, dtype=torch.float64)
        pop_t = torch.from_numpy(pop_s).to(device=device, dtype=torch.float64)
        angular_sigma_t = torch.tensor(angular_sigma, dtype=torch.float64, device=device)
        out_t = torch.zeros((n_modes, out_cols), dtype=torch.float64, device=device)

        if n_pairs > 0:
            evect_t = torch.from_numpy(evect_s).to(device=device, dtype=torch.float64)
            evect_T = evect_t.T.contiguous()
            pair_i_t = torch.from_numpy(pair_i_np).to(device=device)
        else:
            evect_t = evect_T = pair_i_t = None

        for col_start in range(first_active, n_modes, col_block):
            col_stop = min(n_modes, col_start + col_block)
            w_c_min, w_c_max = float(omega_s[col_start]), float(omega_s[col_stop - 1])
            col_width = col_stop - col_start

            if n_pairs > 0:
                # Stage 1: sparse contraction over k into (n_pairs, col_width).
                contracted = torch.sparse.mm(csr_ji_k, evect_t[:, col_start:col_stop])
                pad_c_chunks = _pad_contracted_chunks(contracted, j_chunks, device)
                del contracted
            else:
                pad_c_chunks = None

            w_c_t = omega_t[col_start:col_stop][None, None, :]
            pop_c_t = pop_t[col_start:col_stop][None, None, :]

            for mu_lo in range(first_active, n_modes, mode_block):
                mu_hi = min(n_modes, mu_lo + mode_block)
                channels = _channel_row_bounds(
                    float(omega_s[mu_lo]),
                    float(omega_s[mu_hi - 1]),
                    w_c_min,
                    w_c_max,
                    omega_s,
                    first_active,
                    margin,
                )
                if not channels:
                    continue

                block_len = mu_hi - mu_lo
                if n_pairs > 0:
                    evect_block = evect_t[:, mu_lo:mu_hi].contiguous()
                    # Stage 2: pair-sparse contraction over i into (block_len, n_modes, col_width).
                    inter = _stage2_contract_i(
                        evect_block,
                        pad_c_chunks,
                        pair_i_t,
                        j_chunks,
                        n_modes,
                        col_width,
                        device,
                    )
                else:
                    inter = None

                w_mu_t = omega_t[mu_lo:mu_hi][:, None, None]
                pop_mu_t = pop_t[mu_lo:mu_hi][:, None, None]
                # Cap Stage-3 dense tile (block_len, r_chunk, col_width) scratch to ~64 MB
                # (12 concurrent float64-equivalent tiles with IFC3, 7 without).
                tiles_per_row = 12 if n_pairs > 0 else 7
                r_chunk = max(
                    1,
                    int(_STAGE3_SCRATCH_BYTES // max(1, tiles_per_row * 8 * block_len * col_width)),
                )

                # Stage 3: batched energy-windowed contraction over j and streaming reduction.
                for is_plus, r_lo, r_hi in channels:
                    sign = 1.0 if is_plus else -1.0
                    r_sign = -1.0 if is_plus else 1.0
                    for ra in range(r_lo, r_hi, r_chunk):
                        rb = min(r_hi, ra + r_chunk)
                        w_r_t = omega_t[ra:rb][None, :, None]
                        pop_r_t = pop_t[ra:rb][None, :, None]

                        diff = torch.abs(w_mu_t + sign * w_r_t - w_c_t)
                        mask = diff < threshold

                        phase = torch.where(mask, broadening_fn(diff, angular_sigma_t), 0.0)
                        pop_d = population_delta(
                            is_plus, pop_r_t, pop_c_t, pop_mu_t, is_balanced
                        )
                        weight = torch.where(mask, phase * pop_d, 0.0)
                        out_t[mu_lo:mu_hi, 0] += weight.sum(dim=(1, 2))

                        if n_pairs > 0:
                            pot = torch.matmul(evect_T[ra:rb], inter)
                            w_denom = torch.where(mask, w_mu_t * w_r_t * w_c_t, 1.0)
                            contrib = torch.where(
                                mask, (pot.square() * (prefactor / w_denom)) * weight, 0.0
                            )
                            out_t[mu_lo:mu_hi, 1] += contrib.sum(dim=(1, 2))

                            if is_gamma_tensor_enabled:
                                out_t[mu_lo:mu_hi, 2 + ra:2 + rb] += r_sign * contrib.sum(dim=2)
                                out_t[mu_lo:mu_hi, 2 + col_start:2 + col_stop] += contrib.sum(dim=1)
                            del pot, w_denom, contrib
                        del diff, mask, phase, pop_d, weight

        result = out_t.cpu().numpy()

    if not is_sorted:
        out_np[order, :2] = result[:, :2]
        if is_gamma_tensor_enabled:
            inv_order = np.argsort(order)
            out_np[:, 2:] = result[inv_order][:, 2 + inv_order]
    else:
        out_np = result
    return out_np
