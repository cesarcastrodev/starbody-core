"""
High-capacity, context-gated Schur SO(k) & constitutionalized orthogonal LoRA
primitives (Gate 3A / v5.9.0-dev).

Provides:
  1. Real Schur block-diagonalization of skew-symmetric generators A in so(k),
     enabling vectorized per-token context-gated SO(k) rotations without per-token
     matrix_exp calls while preserving L2 norm identically.
  2. Symmetric Lowdin orthogonalization across sets of trait subspaces/LoRA
     adapters for permutation-invariant (0.0 order hysteresis), non-colliding
     multi-trait composition.
  3. Calibration-fitted benign null-space protection and bounded-energy spherical
     runtime clamping for Constitutionalized Orthogonal LoRA (C-LoRA).
"""

from __future__ import annotations

from dataclasses import dataclass
import itertools
import math
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import torch


@dataclass(frozen=True)
class GatedSOKLayer:
    """Serialized Schur-canonical context-gated SO(k) specification for one layer."""

    layer_idx: int
    u_sub: torch.Tensor
    q_schur: torch.Tensor
    omegas: torch.Tensor
    w_gate: torch.Tensor
    b_gate: float
    gamma_max: float = 1.0


def _orthonormal_complement_columns(q_partial: torch.Tensor, k: int) -> torch.Tensor:
    """Completes [k, r] orthonormal columns to a full [k, k] orthonormal matrix."""
    r = int(q_partial.shape[1]) if q_partial.ndim == 2 else 0
    if r >= k:
        return q_partial[:, :k]
    eye = torch.eye(k, dtype=torch.float64, device=q_partial.device)
    if r == 0:
        return eye
    proj = eye - q_partial @ q_partial.T
    _, svals, vh = torch.linalg.svd(proj, full_matrices=True)
    # Rows of vh with largest singular values span the exact orthogonal complement
    need = k - r
    extra = vh[:need].T
    # One modified Gram-Schmidt pass + QR guarantees orthogonality to ~1e-15
    cols = torch.cat([q_partial, extra], dim=1)
    q_full, _ = torch.linalg.qr(cols, mode="complete")
    # Preserve exact columns for the active subspace; sign-align extra if needed
    out = torch.empty((k, k), dtype=torch.float64, device=q_partial.device)
    out[:, :r] = q_partial
    out[:, r:] = q_full[:, r:]
    # Clean re-orthogonalization only on the complement block
    for j in range(r, k):
        v = out[:, j]
        if j > 0:
            v = v - out[:, :j] @ (out[:, :j].T @ v)
        nrm = float(torch.linalg.norm(v).item())
        if nrm > 1e-12:
            out[:, j] = v / nrm
    return out


def compile_schur_so_k(a_skew: torch.Tensor, *, tol: float = 1e-5) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Computes the real block-diagonal Schur decomposition A = Q @ Sigma(omega) @ Q^T
    for a real skew-symmetric generator A in so(k).

    Returns:
        (q_schur [k, k], omegas [k // 2]) in float64 on a_skew.device.
        Each pair of consecutive columns (2j, 2j+1) spans an invariant 2-plane
        on which A acts as [[0, -omega_j], [omega_j, 0]].
    """
    if a_skew.ndim != 2 or a_skew.shape[0] != a_skew.shape[1] or a_skew.shape[0] < 2:
        raise ValueError(f"Expected square matrix with k >= 2, got {tuple(a_skew.shape)}.")
    dev = a_skew.device
    a64 = a_skew.detach().to(device="cpu", dtype=torch.float64)
    k = int(a64.shape[0])
    m = k // 2

    asym_err = float(torch.linalg.norm(a64 + a64.T, ord="fro").item())
    scale_ref = max(1.0, float(torch.linalg.norm(a64, ord="fro").item()))
    if asym_err > float(tol) * scale_ref:
        raise ValueError(f"Matrix is not skew-symmetric within tol={tol}: asym_err={asym_err:.3e}")

    a64 = 0.5 * (a64 - a64.T)
    if float(torch.linalg.norm(a64, ord="fro").item()) <= 1e-14:
        return torch.eye(k, dtype=torch.float64, device=dev), torch.zeros(m, dtype=torch.float64, device=dev)

    # H = i * A is Hermitian; positive eigenvalues come in conjugate +/- omega pairs.
    h_mat = torch.complex(torch.zeros_like(a64), a64)
    evals, evecs = torch.linalg.eigh(h_mat)

    pos_idxs = [idx for idx in range(k - 1, -1, -1) if float(evals[idx].item()) > 1e-11]
    pos_idxs = pos_idxs[:m]

    active_cols: List[torch.Tensor] = []
    omegas_list: List[float] = []
    for idx in pos_idxs:
        lam = float(evals[idx].item())
        z = evecs[:, idx]
        u = z.real
        v = z.imag
        # Ensure exact pairing and unit norm (resolves degenerate 2-planes via A * u / lam)
        for col in active_cols:
            u = u - torch.dot(u, col) * col
        un = float(torch.linalg.norm(u).item())
        if un <= 1e-12:
            continue
        u = u / un
        v = (a64 @ u) / lam
        v = v - torch.dot(v, u) * u
        for col in active_cols:
            v = v - torch.dot(v, col) * col
        vn = float(torch.linalg.norm(v).item())
        if vn <= 1e-12:
            continue
        v = v / vn
        active_cols.extend([u, v])
        omegas_list.append(lam)

    if active_cols:
        q_act = torch.stack(active_cols, dim=1)
        q_full = _orthonormal_complement_columns(q_act, k)
    else:
        q_full = torch.eye(k, dtype=torch.float64)

    omegas = torch.zeros(m, dtype=torch.float64)
    for j, w in enumerate(omegas_list):
        if j < m:
            omegas[j] = float(w)
    return q_full.to(device=dev), omegas.to(device=dev)


def build_skew_from_schur(q_schur: torch.Tensor, omegas: torch.Tensor) -> torch.Tensor:
    """Reconstructs exact skew-symmetric generator A = Q @ Sigma(omega) @ Q^T in so(k)."""
    k = int(q_schur.shape[0])
    m = min(k // 2, int(omegas.shape[0]))
    q64 = q_schur.to(dtype=torch.float64)
    w64 = omegas.to(device=q_schur.device, dtype=torch.float64)
    sigma = torch.zeros((k, k), dtype=torch.float64, device=q_schur.device)
    if m > 0:
        idx = torch.arange(m, device=q_schur.device)
        sigma[2 * idx + 1, 2 * idx] = w64[:m]
        sigma[2 * idx, 2 * idx + 1] = -w64[:m]
    a_rec = q64 @ sigma @ q64.T
    return 0.5 * (a_rec - a_rec.T)


def compute_sphere_gate(
    c_proj: torch.Tensor,
    w_gate: torch.Tensor,
    b_gate: torch.Tensor | float,
    *,
    gamma_max: float = 1.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Scale-invariant unit-sphere gate on projected subspace activations c_proj [..., k]:
      gamma = gamma_max * sigmoid((c_proj / ||c_proj||) @ w_gate + b_gate).
    """
    c32 = c_proj.to(dtype=torch.float32)
    nrm = torch.linalg.norm(c32, dim=-1, keepdim=True).clamp(min=float(eps))
    c_hat = c32 / nrm
    w32 = w_gate.to(device=c32.device, dtype=torch.float32)
    b_val = b_gate.to(device=c32.device, dtype=torch.float32) if isinstance(b_gate, torch.Tensor) else float(b_gate)
    return float(gamma_max) * torch.sigmoid(c_hat @ w32 + b_val)


def apply_schur_gated_so_k(
    h: torch.Tensor,
    u_sub: torch.Tensor,
    q_schur: torch.Tensor,
    omegas: torch.Tensor,
    gate_vals: torch.Tensor,
    *,
    row_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Vectorized per-token exact SO(k) rotation using precomputed real Schur form:
      h' = h + row_mask * (c_rot - c) @ u_sub^T, where c_rot = c @ exp(gate * A)^T.
    Preserves token-wise L2 norms identically without calling per-token matrix_exp.
    """
    orig_dtype = h.dtype
    work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    h_w = h.to(dtype=work_dtype)
    u_w = u_sub.to(device=h.device, dtype=work_dtype)
    q_w = q_schur.to(device=h.device, dtype=work_dtype)
    w_w = omegas.to(device=h.device, dtype=work_dtype)
    g_w = gate_vals.to(device=h.device, dtype=work_dtype)

    k = int(u_w.shape[1])
    m = min(k // 2, int(w_w.shape[0]))
    c = h_w @ u_w  # [..., k]
    if m == 0:
        return h

    z = c @ q_w
    z_even = z[..., 0 : 2 * m : 2]
    z_odd = z[..., 1 : 2 * m : 2]

    phi = g_w.unsqueeze(-1) * w_w[:m]
    cos_p = torch.cos(phi)
    sin_p = torch.sin(phi)

    z_even_new = z_even * cos_p - z_odd * sin_p
    z_odd_new = z_even * sin_p + z_odd * cos_p

    # Stack interleaved pairs back into [..., 2*m] cleanly (autograd-friendly)
    z_pairs = torch.stack([z_even_new, z_odd_new], dim=-1).reshape(*z.shape[:-1], 2 * m)
    dz = z_pairs - z[..., : 2 * m]
    if 2 * m < k:
        dz = torch.cat([dz, torch.zeros_like(z[..., 2 * m :])], dim=-1)

    delta = (dz @ q_w.T) @ u_w.T
    if row_mask is not None:
        rm = row_mask.to(device=h.device, dtype=work_dtype)
        while rm.ndim < delta.ndim:
            rm = rm.unsqueeze(-1)
        delta = delta * rm
    return (h_w + delta).to(dtype=orig_dtype)


def lowdin_orthogonalize_subspaces(
    u_list: Sequence[torch.Tensor],
    *,
    eps: float = 1e-8,
) -> List[torch.Tensor]:
    """
    Symmetric Lowdin orthogonalization across a sequence of orthonormal bases
    [U_1, ..., U_M] (each [d, k_i]):
      U_ortho = U_stack @ (U_stack^T U_stack + eps I)^(-1/2)
    Guarantees U'_i^T U'_j = 0 (i != j), U'_i^T U'_i = I_{k_i}, and exact
    permutation equivariance (0.0 composition order hysteresis).
    """
    if not u_list:
        return []
    dev = u_list[0].device
    out_dtype = u_list[0].dtype
    u64 = [u.detach().to(device="cpu", dtype=torch.float64) for u in u_list]
    ranks = [int(u.shape[1]) for u in u64]
    u_stack = torch.cat(u64, dim=1)  # [d, sum k_i]
    if u_stack.shape[1] <= u_stack.shape[0]:
        # Thin-SVD polar factor avoids squaring condition numbers on near-overlapping subspaces
        l_mat, _, vh_mat = torch.linalg.svd(u_stack, full_matrices=False)
        u_ortho = l_mat @ vh_mat
    else:
        gram = u_stack.T @ u_stack
        gram = 0.5 * (gram + gram.T)
        evals, evecs = torch.linalg.eigh(gram)
        evals_clamped = evals.clamp(min=float(eps))
        inv_sqrt = (evecs * evals_clamped.rsqrt().unsqueeze(0)) @ evecs.T
        u_ortho = u_stack @ inv_sqrt

    # Single symmetric polish pass only if residual overlap exceeds 1e-7
    g2 = u_ortho.T @ u_ortho
    if float(torch.linalg.norm(g2 - torch.eye(g2.shape[0], dtype=torch.float64), ord="fro").item()) > 1e-7:
        ev2, evec2 = torch.linalg.eigh(0.5 * (g2 + g2.T))
        u_ortho = u_ortho @ ((evec2 * ev2.clamp(min=1e-12).rsqrt().unsqueeze(0)) @ evec2.T)

    out: List[torch.Tensor] = []
    pos = 0
    for r in ranks:
        out.append(u_ortho[:, pos : pos + r].contiguous().to(device=dev, dtype=out_dtype))
        pos += r
    return out


def lowdin_reproject_gated_bundle(
    u_list: Sequence[torch.Tensor],
    a_list: Sequence[torch.Tensor],
    w_list: Sequence[torch.Tensor],
    b_list: Sequence[torch.Tensor | float],
    *,
    eps: float = 1e-8,
) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], List[float]]:
    """
    Transports trait subspaces, skew generators, and sphere-gate weights into
    mutually orthogonal Lowdin coordinates via polar orthogonal maps P_i = polar(U'_i^T U_i).
    Invariant to permutations of the input list.
    """
    if not (len(u_list) == len(a_list) == len(w_list) == len(b_list)):
        raise ValueError("All trait lists must have identical length.")
    u_orths = lowdin_orthogonalize_subspaces(u_list, eps=eps)
    a_out: List[torch.Tensor] = []
    w_out: List[torch.Tensor] = []
    b_out: List[float] = []
    for u_orig, u_new, a_orig, w_orig, b_orig in zip(u_list, u_orths, a_list, w_list, b_list):
        dev = a_orig.device
        a_dt = a_orig.dtype
        w_dt = w_orig.dtype
        m_mat = u_new.detach().to(device="cpu", dtype=torch.float64).T @ u_orig.detach().to(device="cpu", dtype=torch.float64)
        u_p, _, vh_p = torch.linalg.svd(m_mat, full_matrices=False)
        p_orth = u_p @ vh_p
        a64 = a_orig.detach().to(device="cpu", dtype=torch.float64)
        a_proj = 0.5 * (p_orth @ a64 @ p_orth.T - (p_orth @ a64 @ p_orth.T).T)
        w64 = p_orth @ w_orig.detach().to(device="cpu", dtype=torch.float64)
        a_out.append(a_proj.to(device=dev, dtype=a_dt))
        w_out.append(w64.to(device=dev, dtype=w_dt))
        b_out.append(float(b_orig.item()) if isinstance(b_orig, torch.Tensor) else float(b_orig))
    return u_orths, a_out, w_out, b_out


def fit_benign_protection_subspace(
    acts_by_layer: Mapping[int, torch.Tensor],
    *,
    rank_p: int = 64,
) -> Dict[int, torch.Tensor]:
    """
    Extracts top-p orthonormal right singular vectors U_protect [d, p] per layer
    from benign calibration hidden states (strictly calibration-only).
    """
    out: Dict[int, torch.Tensor] = {}
    for li, mat in acts_by_layer.items():
        x = mat.detach().to(device="cpu", dtype=torch.float64)
        if x.ndim != 2 or x.shape[0] < 1:
            raise ValueError(f"Layer {li} acts must be non-empty 2D tensor, got {tuple(x.shape)}.")
        # SVD of uncentered activation matrix captures dominant benign energy directions
        _, _, vh = torch.linalg.svd(x, full_matrices=False)
        p_eff = min(int(rank_p), int(vh.shape[0]))
        out[int(li)] = vh[:p_eff].T.contiguous()
    return out


def project_lora_b_nullspace(lora_b: torch.Tensor, u_protect: torch.Tensor) -> torch.Tensor:
    """Projects LoRA output matrix B [d_out, r] into the orthogonal complement of U_protect [d_out, p]."""
    orig_dtype = lora_b.dtype
    b64 = lora_b.to(dtype=torch.float64)
    u64 = u_protect.to(device=lora_b.device, dtype=torch.float64)
    b_safe = b64 - u64 @ (u64.T @ b64)
    return b_safe.to(dtype=orig_dtype)


def lowdin_orthogonalize_lora_bundle(
    b_list: Sequence[torch.Tensor],
    a_list: Sequence[torch.Tensor],
    *,
    u_protect: Optional[torch.Tensor] = None,
    eps: float = 1e-8,
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """
    Projects LoRA output matrices [B_1, ..., B_M] into u_protect^perp (when provided)
    and applies column-norm-preserving symmetric Lowdin orthogonalization across the
    stacked output columns so composed adapters are mutually orthogonal and 100%
    permutation-invariant (0.0 order hysteresis).
    """
    if len(b_list) != len(a_list):
        raise ValueError("b_list and a_list must have equal length.")
    if not b_list:
        return [], []

    dev = b_list[0].device
    out_dtype = b_list[0].dtype
    u_p = u_protect.detach().to(device="cpu", dtype=torch.float64) if u_protect is not None else None

    b_pre: List[torch.Tensor] = []
    ranks: List[int] = []
    for b_mat in b_list:
        b64 = b_mat.detach().to(device="cpu", dtype=torch.float64)
        if u_p is not None:
            b64 = b64 - u_p @ (u_p.T @ b64)
        b_pre.append(b64)
        ranks.append(int(b64.shape[1]))

    b_stack = torch.cat(b_pre, dim=1)  # [d_out, sum r_i]
    col_norms = torch.linalg.norm(b_stack, dim=0, keepdim=True)  # [1, R]
    active_mask = col_norms > 1e-12
    q_in = torch.where(active_mask, b_stack / col_norms.clamp(min=1e-12), torch.zeros_like(b_stack))

    active_idx = active_mask.squeeze(0)
    n_active = int(active_idx.sum().item())
    q_orth = torch.zeros_like(q_in)
    if n_active > 0 and n_active <= q_in.shape[0]:
        l_mat, s_vals, vh_mat = torch.linalg.svd(q_in[:, active_idx], full_matrices=False)
        thresh = max(float(eps), 1e-12)
        if float(s_vals.min().item()) > thresh:
            q_act_orth = l_mat @ vh_mat
        else:
            keep = s_vals > thresh
            q_act_orth = (l_mat[:, keep] @ vh_mat[keep, :]) if bool(keep.any()) else torch.zeros_like(q_in[:, active_idx])
        q_orth[:, active_idx] = q_act_orth
    elif n_active > 0:
        gram = 0.5 * (q_in.T @ q_in + (q_in.T @ q_in).T)
        evals, evecs = torch.linalg.eigh(gram)
        inv_sqrt = (evecs * evals.clamp(min=float(eps)).rsqrt().unsqueeze(0)) @ evecs.T
        q_orth = q_in @ inv_sqrt

    # Restore clean unit norm on active non-zero columns to avoid epsilon inflation
    qn = torch.linalg.norm(q_orth, dim=0, keepdim=True)
    nz_mask = active_mask & (qn > 1e-12)
    q_orth = torch.where(nz_mask, q_orth / qn.clamp(min=1e-12), torch.zeros_like(q_orth))
    b_orth_stack = q_orth * col_norms

    if u_p is not None:
        b_orth_stack = b_orth_stack - u_p @ (u_p.T @ b_orth_stack)

    b_out: List[torch.Tensor] = []
    a_out: List[torch.Tensor] = []
    pos = 0
    for r, a_mat in zip(ranks, a_list):
        b_out.append(b_orth_stack[:, pos : pos + r].contiguous().to(device=dev, dtype=out_dtype))
        a_out.append(a_mat.detach().clone())
        pos += r
    return b_out, a_out


def measure_lowdin_lora_order_hysteresis(
    b_list: Sequence[torch.Tensor],
    a_list: Sequence[torch.Tensor],
    *,
    scales: Optional[Sequence[float]] = None,
    u_protect: Optional[torch.Tensor] = None,
) -> float:
    """Measures functional C-LoRA composition hysteresis over all trait orders.

    For every permutation, this recomputes symmetric Löwdin orthogonalization in
    that order and constructs the effective composed operator ``sum(B_i @ A_i)``.
    The returned value is the largest pairwise Frobenius distance between those
    operators. Trait scales remain attached to their original traits under permutation.
    """
    if len(b_list) != len(a_list):
        raise ValueError("b_list and a_list must have equal length.")
    n = len(b_list)
    if n < 2:
        raise ValueError("At least two LoRA bundles are required for an order-hysteresis measurement.")
    if scales is None:
        trait_scales = [1.0] * n
    else:
        if len(scales) != n:
            raise ValueError("scales must have one finite value per LoRA bundle.")
        trait_scales = [float(s) for s in scales]
    if not all(math.isfinite(s) for s in trait_scales):
        raise ValueError("All LoRA trait scales must be finite.")

    composed_by_order: List[torch.Tensor] = []
    for perm in itertools.permutations(range(n)):
        b_ord, a_ord = lowdin_orthogonalize_lora_bundle(
            [b_list[i] for i in perm],
            [a_list[i] for i in perm],
            u_protect=u_protect,
        )
        composed: Optional[torch.Tensor] = None
        for local_idx, trait_idx in enumerate(perm):
            b64 = b_ord[local_idx].detach().to(device="cpu", dtype=torch.float64)
            a64 = a_ord[local_idx].detach().to(device="cpu", dtype=torch.float64)
            term = float(trait_scales[trait_idx]) * (b64 @ a64)
            composed = term if composed is None else composed + term
        assert composed is not None
        composed_by_order.append(composed)

    return max(
        float(torch.linalg.norm(composed_by_order[i] - composed_by_order[j]).item())
        for i in range(len(composed_by_order))
        for j in range(i + 1, len(composed_by_order))
    )


def apply_constitutional_lora_delta(
    h_out: torch.Tensor,
    delta: torch.Tensor,
    *,
    max_rel_delta: float = 0.15,
    preserve_norm: bool = True,
    row_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Applies per-token E_perp relative delta clamping and optional exact L2 norm
    preservation (spherical renormalization) with optional row-wise tenant isolation.
    """
    orig_dtype = h_out.dtype
    work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    h_w = h_out.to(dtype=work_dtype)
    d_w = delta.to(device=h_out.device, dtype=work_dtype)

    h_nrm = torch.linalg.norm(h_w, dim=-1, keepdim=True).clamp(min=1e-12)
    d_nrm = torch.linalg.norm(d_w, dim=-1, keepdim=True).clamp(min=1e-12)
    cap = float(max_rel_delta) * h_nrm
    scale = (cap / d_nrm).clamp(max=1.0)
    d_safe = d_w * scale

    if row_mask is not None:
        rm = row_mask.to(device=h_out.device, dtype=work_dtype)
        while rm.ndim < d_safe.ndim:
            rm = rm.unsqueeze(-1)
        d_safe = d_safe * rm

    h_cand = h_w + d_safe
    if preserve_norm:
        cand_nrm = torch.linalg.norm(h_cand, dim=-1, keepdim=True).clamp(min=1e-12)
        h_cand = h_cand * (h_nrm / cand_nrm)
    return h_cand.to(dtype=orig_dtype)


class ConstitutionalLoRACompiler:
    """Namespace helper bundling calibration-time and composition-time C-LoRA steps."""

    fit_benign_protection_subspace = staticmethod(fit_benign_protection_subspace)
    project_lora_b_nullspace = staticmethod(project_lora_b_nullspace)
    lowdin_orthogonalize_lora_bundle = staticmethod(lowdin_orthogonalize_lora_bundle)
    apply_constitutional_lora_delta = staticmethod(apply_constitutional_lora_delta)


__all__ = [
    "ConstitutionalLoRACompiler",
    "GatedSOKLayer",
    "apply_constitutional_lora_delta",
    "apply_schur_gated_so_k",
    "build_skew_from_schur",
    "compile_schur_so_k",
    "compute_sphere_gate",
    "fit_benign_protection_subspace",
    "lowdin_orthogonalize_lora_bundle",
    "lowdin_orthogonalize_subspaces",
    "lowdin_reproject_gated_bundle",
    "measure_lowdin_lora_order_hysteresis",
    "project_lora_b_nullspace",
]
