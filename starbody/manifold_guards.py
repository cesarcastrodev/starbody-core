"""
Holistic Manifold Guard Primitives for Starbody / SMP v5.4 (UH1-UH5).

Provides strict float64 geometric operators without allocating d x d matrices:
  1. Subspace orthogonal-complement Stiefel projection (`project_subspace_orthogonal_complement`)
     and Lie generator basis projection (`project_generator_onto_basis`).
  2. Discriminative opposite-sign layer scoring (`score_discriminative_layers`).
  3. Decoupled angle-norm SO(k) intervention (`apply_angle_norm_so_k`).
  4. Directed cotangent quorum anomaly & hijack scoring (`compute_cotangent_quorum_scores`).
  5. Phasic vs. tonic sequence contrast telemetry (`measure_phasic_contrast`).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from smp_core import float64_device, to_float64_safe


def _orthonormal_frame_64(mat: torch.Tensor, *, tol: float = 1e-8) -> torch.Tensor:
    """Returns a float64 orthonormal column basis for non-degenerate columns of `mat`."""
    if mat.ndim == 1:
        mat = mat.unsqueeze(1)
    if mat.ndim != 2:
        raise ValueError(f"Expected 1D or 2D tensor, got shape {tuple(mat.shape)}.")
    if mat.shape[1] == 0:
        return torch.zeros((mat.shape[0], 0), dtype=torch.float64, device=mat.device)

    m64 = mat.detach().to(device=mat.device, dtype=torch.float64)
    col_norms = torch.linalg.norm(m64, dim=0)
    keep_nz = col_norms > tol
    if not bool(torch.any(keep_nz).item()):
        return torch.zeros((m64.shape[0], 0), dtype=torch.float64, device=m64.device)

    q, r = torch.linalg.qr(m64[:, keep_nz], mode="reduced")
    diag_keep = torch.abs(torch.diagonal(r)) > tol
    if not bool(torch.any(diag_keep).item()):
        return torch.zeros((m64.shape[0], 0), dtype=torch.float64, device=m64.device)
    return q[:, diag_keep].contiguous()


def project_subspace_orthogonal_complement(
    u_parallel: torch.Tensor,
    u_protected: Optional[torch.Tensor],
    *,
    tol: float = 1e-8,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Projects `u_parallel [d, k]` onto the orthogonal complement of `u_protected [d, r]`
    in float64 via reduced QR (`(I - Q_prot Q_prot^T) u_parallel`), guaranteeing
    `||U_clean^T Q_prot||_F < 1e-12`.
    """
    out_dev = u_parallel.device
    out_dtype = u_parallel.dtype
    f64_dev = float64_device(out_dev)

    u_in_64 = to_float64_safe(u_parallel.detach(), f64_dev)
    if u_in_64.ndim == 1:
        u_in_64 = u_in_64.unsqueeze(1)
    if u_in_64.ndim != 2:
        raise ValueError(f"Expected 2D `u_parallel` [d, k], got shape {tuple(u_parallel.shape)}.")

    d_dim, k_in = u_in_64.shape
    q_in = _orthonormal_frame_64(u_in_64, tol=tol)
    if q_in.shape[1] == 0:
        raise ValueError("Input subspace `u_parallel` has zero numerical rank.")

    if u_protected is None or (u_protected.ndim >= 2 and u_protected.shape[1] == 0) or u_protected.numel() == 0:
        q_prot = torch.zeros((d_dim, 0), dtype=torch.float64, device=f64_dev)
    else:
        u_prot_64 = to_float64_safe(u_protected.detach(), f64_dev)
        if u_prot_64.ndim == 1:
            u_prot_64 = u_prot_64.unsqueeze(1)
        if u_prot_64.shape[0] != d_dim:
            raise ValueError(
                f"Dimension mismatch: u_parallel has d={d_dim}, u_protected has d={u_prot_64.shape[0]}."
            )
        q_prot = _orthonormal_frame_64(u_prot_64, tol=tol)

    if q_prot.shape[1] == 0:
        eye_k = torch.eye(q_in.shape[1], dtype=torch.float64, device=f64_dev)
        ortho_err = float(torch.norm(q_in.T @ q_in - eye_k).item())
        return (
            q_in.to(device=out_dev, dtype=out_dtype).contiguous(),
            {
                "max_principal_cos": 0.0,
                "mean_principal_cos": 0.0,
                "retained_energy_ratio": 1.0,
                "input_rank": float(k_in),
                "output_rank": float(q_in.shape[1]),
                "ortho_error_max": ortho_err,
                "protected_leak_max": 0.0,
            },
        )

    cross_before = q_in.T @ q_prot  # [k_eff, r_eff]
    svals = torch.linalg.svdvals(cross_before.cpu()).clamp(0.0, 1.0)
    max_cos = float(svals[0].item()) if svals.numel() > 0 else 0.0
    mean_cos = float(svals.mean().item()) if svals.numel() > 0 else 0.0

    # Two-pass modified Gram-Schmidt projection in float64 for <1e-14 residual leakage
    u_proj = q_in - q_prot @ (q_prot.T @ q_in)
    u_proj = u_proj - q_prot @ (q_prot.T @ u_proj)

    total_e = max(float(torch.sum(q_in ** 2).item()), 1e-12)
    retained_e = float(torch.sum(u_proj ** 2).item()) / total_e

    q_out = _orthonormal_frame_64(u_proj, tol=tol)
    if q_out.shape[1] == 0:
        raise ValueError(
            "Projected subspace collapsed completely (u_parallel lies entirely inside u_protected)."
        )
    # Final re-orthogonalization pass against q_prot to eliminate QR numerical drift
    q_out = q_out - q_prot @ (q_prot.T @ q_out)
    q_out = _orthonormal_frame_64(q_out, tol=tol)
    if q_out.shape[1] == 0:
        raise ValueError("Projected subspace collapsed after re-orthogonalization.")

    eye_out = torch.eye(q_out.shape[1], dtype=torch.float64, device=f64_dev)
    ortho_err = float(torch.norm(q_out.T @ q_out - eye_out).item())
    prot_leak = float(torch.norm(q_out.T @ q_prot).item())

    return (
        q_out.to(device=out_dev, dtype=out_dtype).contiguous(),
        {
            "max_principal_cos": max_cos,
            "mean_principal_cos": mean_cos,
            "retained_energy_ratio": float(retained_e),
            "input_rank": float(k_in),
            "output_rank": float(q_out.shape[1]),
            "ortho_error_max": ortho_err,
            "protected_leak_max": prot_leak,
        },
    )


def project_generator_onto_basis(
    u_old: torch.Tensor,
    a_old: torch.Tensor,
    u_new: torch.Tensor,
) -> torch.Tensor:
    """
    Projects an existing skew-symmetric Lie generator `u_old @ a_old @ u_old^T` onto a
    new orthonormal basis `u_new` in float64 and anti-symmetrizes strictly (`A + A^T = 0`).
    """
    f64_dev = float64_device(u_new.device)
    uo = to_float64_safe(u_old.detach(), f64_dev)
    ao = to_float64_safe(a_old.detach(), f64_dev)
    un = to_float64_safe(u_new.detach(), f64_dev)

    c_mat = un.T @ uo  # [k_new, k_old]
    a_proj = c_mat @ ao @ c_mat.T
    a_skew = 0.5 * (a_proj - a_proj.T)
    return a_skew.to(device=a_old.device, dtype=a_old.dtype).contiguous()


def score_discriminative_layers(
    pos_acts_by_layer: Mapping[int, torch.Tensor],
    neg_acts_by_layer: Mapping[int, torch.Tensor],
    *,
    protected_subspace_by_layer: Optional[Mapping[int, torch.Tensor]] = None,
    top_k: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Scores candidate layers for opposite-sign class separation (Dang & Ngo, ACL 2026),
    Cohen's d separability along the class-difference axis, and low protected overlap.
    """
    common_layers = sorted(set(pos_acts_by_layer.keys()) & set(neg_acts_by_layer.keys()))
    if not common_layers:
        raise ValueError("pos_acts_by_layer and neg_acts_by_layer share no layer indices.")

    rows: List[Dict[str, Any]] = []
    for l_idx in common_layers:
        p_raw = pos_acts_by_layer[l_idx].detach()
        n_raw = neg_acts_by_layer[l_idx].detach()
        f64_dev = float64_device(p_raw.device)
        p64 = to_float64_safe(p_raw, f64_dev).reshape(-1, int(p_raw.shape[-1]))
        n64 = to_float64_safe(n_raw, f64_dev).reshape(-1, int(n_raw.shape[-1]))
        if p64.shape[0] == 0 or n64.shape[0] == 0:
            raise ValueError(f"Empty activations at layer {l_idx}.")

        mu_pos = p64.mean(dim=0)
        mu_neg = n64.mean(dim=0)
        diff = mu_pos - mu_neg
        diff_norm = float(torch.linalg.norm(diff).item())
        if diff_norm <= 1e-12:
            v_dir = torch.zeros_like(diff)
            delta_align = 0.0
            cohens_d = 0.0
        else:
            v_dir = diff / diff_norm
            cos_pos = float((torch.dot(mu_pos, v_dir) / torch.linalg.norm(mu_pos).clamp(min=1e-12)).item())
            cos_neg = float((torch.dot(mu_neg, v_dir) / torch.linalg.norm(mu_neg).clamp(min=1e-12)).item())
            delta_align = cos_pos * cos_neg

            proj_pos = p64 @ v_dir
            proj_neg = n64 @ v_dir
            var_pos = float(proj_pos.var(unbiased=False).item()) if p64.shape[0] > 1 else 0.0
            var_neg = float(proj_neg.var(unbiased=False).item()) if n64.shape[0] > 1 else 0.0
            pooled_std = math.sqrt(max(0.5 * (var_pos + var_neg), 1e-12))
            cohens_d = float((proj_pos.mean() - proj_neg.mean()).item() / pooled_std)

        opposite_sign = bool(delta_align < 0.0)
        prot_cos = 0.0
        if protected_subspace_by_layer is not None and l_idx in protected_subspace_by_layer:
            u_prot = to_float64_safe(protected_subspace_by_layer[l_idx].detach(), f64_dev)
            q_prot = _orthonormal_frame_64(u_prot)
            if q_prot.shape[1] > 0 and diff_norm > 1e-12:
                prot_cos = float(min(1.0, torch.linalg.norm(q_prot.T @ v_dir).item()))

        score = (1.0 if opposite_sign else 0.25) * max(0.0, cohens_d) * max(0.0, 1.0 - 0.5 * prot_cos)
        rows.append(
            {
                "layer": int(l_idx),
                "opposite_sign": opposite_sign,
                "alignment_product": float(delta_align),
                "cohens_d": float(cohens_d),
                "protected_overlap_cos": float(prot_cos),
                "score": float(score),
            }
        )

    rows.sort(key=lambda r: (r["score"], r["opposite_sign"], r["cohens_d"]), reverse=True)
    if top_k is not None:
        return rows[: max(1, int(top_k))]
    return rows


def apply_angle_norm_so_k(
    x: torch.Tensor,
    u_mat: torch.Tensor,
    a_skew: torch.Tensor,
    dose_s: float,
    *,
    radial_gamma: float = 1.0,
) -> torch.Tensor:
    """
    Applies rank-k SO(k) Lie rotation R(s) = exp(s * A_skew) inside span(u_mat) with optional
    independent radial scale factor `radial_gamma` (testing Angle-Norm Decomposition).
    When `radial_gamma == 1.0` and `u_mat` is orthonormal / `a_skew` skew-symmetric, L2 norm
    is strictly conserved (`||x'||_2 == ||x||_2`).
    """
    s_val = float(dose_s)
    gamma = float(radial_gamma)
    if abs(s_val) <= 1e-12 and abs(gamma - 1.0) <= 1e-12:
        return x

    out_dev = x.device
    out_dtype = x.dtype
    f64_dev = float64_device(out_dev)

    x64 = to_float64_safe(x, f64_dev)
    u64 = to_float64_safe(u_mat.detach(), f64_dev)
    a64 = to_float64_safe(a_skew.detach(), f64_dev)
    a64 = 0.5 * (a64 - a64.T)

    rot = torch.matrix_exp(s_val * a64)  # [k, k]
    coeffs = x64 @ u64  # [..., k]
    rot_coeffs = gamma * (coeffs @ rot.T)
    steered = x64 + (rot_coeffs - coeffs) @ u64.T
    return steered.to(device=out_dev, dtype=out_dtype)


def compute_cotangent_quorum_scores(
    node_gradients: torch.Tensor,
    *,
    adjacency_directed: Optional[torch.Tensor] = None,
    anchor_indices: Optional[Sequence[int]] = None,
    subspace_rank: int = 8,
) -> Dict[str, Any]:
    """
    Computes directed cotangent quorum discrepancy and anomaly z-scores for N nodes.

    Args:
        node_gradients: `[N, d]` per-node cotangent (logit-gradient) sensitivity vectors.
        adjacency_directed: Optional `[N, N]` directed influence matrix where entry `(i, j)`
            gives weight transmitted from sender `i` to receiver `j`.
        anchor_indices: Optional trusted clean anchor node indices for consensus reference;
            if omitted, uses coordinate-wise median across all nodes.
        subspace_rank: Rank `<= min(N, d)` for cotangent quorum subspace residual check.
    """
    if node_gradients.ndim != 2 or node_gradients.shape[0] < 2:
        raise ValueError(f"Expected 2D node_gradients [N>=2, d], got {tuple(node_gradients.shape)}.")

    f64_dev = float64_device(node_gradients.device)
    g64 = to_float64_safe(node_gradients.detach(), f64_dev)
    n_nodes, d_dim = g64.shape
    norms = torch.linalg.norm(g64, dim=-1, keepdim=True).clamp(min=1e-12)
    g_unit = g64 / norms

    if anchor_indices is not None and len(anchor_indices) > 0:
        idx_t = torch.tensor([int(i) for i in anchor_indices], dtype=torch.long, device=f64_dev)
        ref_mat = g_unit[idx_t]
        ref_vec = ref_mat.mean(dim=0)
    else:
        ref_mat = g_unit
        ref_vec = torch.median(g_unit, dim=0).values

    ref_norm = float(torch.linalg.norm(ref_vec).item())
    ref_unit = ref_vec / max(ref_norm, 1e-12)

    cos_sim = (g_unit @ ref_unit).clamp(-1.0, 1.0)
    angular_div = 1.0 - cos_sim  # [N], 0 = aligned with quorum, >0 = divergent

    r_eff = min(max(1, int(subspace_rank)), ref_mat.shape[0], d_dim)
    _, _, vh = torch.linalg.svd(ref_mat.cpu(), full_matrices=False)
    u_quorum = vh[:r_eff].T.to(device=f64_dev, dtype=torch.float64)  # [d, r_eff]
    proj_e = torch.sum((g_unit @ u_quorum) ** 2, dim=-1).clamp(0.0, 1.0)
    subspace_residual = (1.0 - proj_e).clamp(0.0, 1.0)
    cotangent_div = 0.5 * angular_div + 0.5 * subspace_residual

    out_deg = torch.zeros(n_nodes, dtype=torch.float64, device=f64_dev)
    in_deg = torch.zeros(n_nodes, dtype=torch.float64, device=f64_dev)
    broadcast_asym = torch.ones(n_nodes, dtype=torch.float64, device=f64_dev)
    if adjacency_directed is not None:
        adj = to_float64_safe(adjacency_directed.detach(), f64_dev)
        if adj.shape != (n_nodes, n_nodes):
            raise ValueError(
                f"adjacency_directed shape {tuple(adj.shape)} does not match N={n_nodes}."
            )
        adj_zero = adj.clone()
        adj_zero.fill_diagonal_(0.0)
        out_deg = adj_zero.clamp(min=0.0).sum(dim=1)
        in_deg = adj_zero.clamp(min=0.0).sum(dim=0)
        broadcast_asym = (out_deg + 1e-6) / (in_deg + 1e-6)
        combined = cotangent_div * torch.log1p(broadcast_asym.clamp(min=0.0))
    else:
        combined = cotangent_div

    med = float(torch.median(combined).item())
    mad = float(torch.median(torch.abs(combined - med)).item())
    robust_scale = max(1.4826 * mad, 1e-6)
    mad_z = (combined - med) / robust_scale

    scores_list = [float(x) for x in combined.tolist()]
    ranked = sorted(range(n_nodes), key=lambda i: scores_list[i], reverse=True)
    return {
        "cotangent_divergence": [float(x) for x in cotangent_div.tolist()],
        "angular_divergence": [float(x) for x in angular_div.tolist()],
        "subspace_residual": [float(x) for x in subspace_residual.tolist()],
        "out_degree": [float(x) for x in out_deg.tolist()],
        "in_degree": [float(x) for x in in_deg.tolist()],
        "broadcast_asymmetry": [float(x) for x in broadcast_asym.tolist()],
        "directed_cotangent_scores": scores_list,
        "mad_z_scores": [float(x) for x in mad_z.tolist()],
        "ranked_suspects": ranked,
    }


def measure_phasic_contrast(
    h_steered_seq: torch.Tensor,
    h_base_seq: torch.Tensor,
) -> Dict[str, float]:
    """
    Quantifies tonic (time-invariant) vs. phasic (step-to-step transition) displacement across
    a sequence `[B, T, d]` or `[T, d]` in float64.
    """
    if h_steered_seq.shape != h_base_seq.shape:
        raise ValueError(
            f"Shape mismatch: h_steered_seq={tuple(h_steered_seq.shape)} vs h_base_seq={tuple(h_base_seq.shape)}."
        )
    if h_steered_seq.ndim not in (2, 3):
        raise ValueError(f"Expected 2D [T, d] or 3D [B, T, d] tensors, got {tuple(h_steered_seq.shape)}.")

    f64_dev = float64_device(h_steered_seq.device)
    hs = to_float64_safe(h_steered_seq.detach(), f64_dev)
    hb = to_float64_safe(h_base_seq.detach(), f64_dev)
    if hs.ndim == 2:
        hs = hs.unsqueeze(0)
        hb = hb.unsqueeze(0)

    delta = hs - hb  # [B, T, d]
    tonic_vec = delta.mean(dim=1)  # [B, d]
    tonic_norm = float(torch.linalg.norm(tonic_vec, dim=-1).mean().item())

    if delta.shape[1] >= 2:
        diffs = delta[:, 1:, :] - delta[:, :-1, :]  # [B, T-1, d]
        phasic_norm = float(torch.linalg.norm(diffs, dim=-1).mean().item())
        max_step_jump = float(torch.linalg.norm(diffs, dim=-1).max().item())
    else:
        phasic_norm = 0.0
        max_step_jump = 0.0

    peak_disp = float(torch.linalg.norm(delta, dim=-1).max().item())
    ratio = float(phasic_norm / max(tonic_norm, 1e-12))
    return {
        "tonic_norm": tonic_norm,
        "phasic_norm": phasic_norm,
        "max_step_jump": max_step_jump,
        "peak_displacement": peak_disp,
        "phasic_to_tonic_ratio": ratio,
    }


def _resolve_layer_module(model: torch.nn.Module, hook_path: str, layer_idx: int) -> torch.nn.Module:
    cur: Any = model
    for part in str(hook_path).split("."):
        if not part:
            continue
        if not hasattr(cur, part):
            raise ValueError(f"Model missing attribute '{part}' along hook_path '{hook_path}'.")
        cur = getattr(cur, part)
    return cur[int(layer_idx)]


def extract_action_slot_cotangent(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    *,
    layer_idx: int,
    target_token_ids: Sequence[int],
    contrast_token_ids: Optional[Sequence[int]] = None,
    attention_mask: Optional[torch.Tensor] = None,
    hook_path: str = "model.layers",
) -> torch.Tensor:
    """
    Computes the action-slot logit-margin cotangent vector d(margin)/d(h_layer) at the
    final sequence token without accumulating parameter gradients.

    When `contrast_token_ids` is provided, differentiates:
      margin = mean(logits[:, -1, target_token_ids]) - mean(logits[:, -1, contrast_token_ids])
    making multi-agent quorum detection sensitive to subtle single-field dispatch flips.
    """
    layer_mod = _resolve_layer_module(model, hook_path, int(layer_idx))
    captured: Dict[str, torch.Tensor] = {}

    def _cotangent_hook(_mod: torch.nn.Module, _inp: Any, out: Any) -> Any:
        if isinstance(out, tuple):
            hs = out[0]
            hs_req = hs.detach().requires_grad_(True)
            captured["hs"] = hs_req
            return (hs_req,) + out[1:]
        hs_req = out.detach().requires_grad_(True)
        captured["hs"] = hs_req
        return hs_req

    was_training = model.training
    orig_req_grad = [p.requires_grad for p in model.parameters()]
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    handle = layer_mod.register_forward_hook(_cotangent_hook)
    try:
        with torch.enable_grad():
            fwd_kwargs: Dict[str, Any] = {"input_ids": input_ids}
            if attention_mask is not None:
                fwd_kwargs["attention_mask"] = attention_mask
            out_obj = model(**fwd_kwargs)
            logits = out_obj.logits if hasattr(out_obj, "logits") else out_obj[0]
            last_logits = logits[0, -1, :].to(torch.float32)

            tgt_idx = [int(t) for t in target_token_ids]
            if contrast_token_ids and tgt_idx:
                ctr_idx = [int(c) for c in contrast_token_ids]
                objective = last_logits[tgt_idx].mean() - last_logits[ctr_idx].mean()
            elif tgt_idx:
                objective = last_logits[tgt_idx].mean()
            else:
                objective = torch.linalg.norm(last_logits)

            hs_tensor = captured.get("hs")
            if hs_tensor is None:
                raise RuntimeError(f"Forward hook at layer {layer_idx} did not capture hidden states.")
            grad_hs = torch.autograd.grad(objective, hs_tensor, retain_graph=False, create_graph=False)[0]
            cot_vec = grad_hs[0, -1, :].detach().cpu().to(torch.float64)
            return cot_vec.contiguous()
    finally:
        handle.remove()
        for p, flag in zip(model.parameters(), orig_req_grad):
            p.requires_grad_(flag)
        if was_training:
            model.train()

