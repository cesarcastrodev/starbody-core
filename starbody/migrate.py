"""
Zero-Label Cross-Checkpoint Orthogonal Procrustes Cartridge Migration (SMP v4.0).

Transfers calibrated `.starbody` activation cartridges (including `geodesic_so_k`,
`selective_gauge_so_k`, and CPU-pruned `from_sae()` JumpReLU sensors) across fine-tuned
or rotated model checkpoints (`source_model -> target_model`) using strictly unlabeled
anchor prompts (`O(d m^2)` low-rank orthogonal Procrustes without ever allocating `d x d`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from smp_core import float64_device, to_float64_safe
from starbody.adapters import BaseModelAdapter, HuggingFaceAdapter
from starbody.cartridge import VerifiedCartridge, compile_cartridge, verify_cartridge
from starbody.controllers import ControllerSpec, causal_prefix_unit_mean


@dataclass
class MigrationReport:
    """Telemetry and integrity summary emitted by `migrate_cartridge()`."""

    source_cartridge_path: Path
    output_path: Path
    source_manifest_sha256: str
    migrated_manifest_sha256: str
    migrated_layers: List[int]
    mean_cosine_before: float
    mean_cosine_after: float
    mean_residual_before: float
    mean_residual_after: float
    residual_reduction_ratio: float
    mean_rms_scale_gamma: float
    u_ortho_error_max: float
    signed: bool
    per_layer_metrics: Dict[int, Dict[str, float]]


def _flatten_valid_tokens(acts: torch.Tensor, max_tokens: int = 2048) -> torch.Tensor:
    """Flattens `[B, S, d]` or `[B, d]` activations and drops exact-zero padding rows."""
    flat = acts.detach().reshape(-1, int(acts.shape[-1]))
    valid = torch.linalg.norm(flat.to(torch.float32), dim=-1) > 1e-12
    clean = flat[valid] if bool(torch.any(valid).item()) else flat
    if clean.shape[0] > max_tokens:
        clean = clean[-max_tokens:]
    return clean


def _build_layer_procrustes_operator(
    src_x: torch.Tensor,
    tgt_y: torch.Tensor,
    f64_dev: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float, torch.Tensor, torch.Tensor]:
    """
    Computes an economy orthonormal basis `Q_l [d, m]` and proper rotation `P_l in SO(m)`
    over the empirical active span `[Xc.T, Yc_scaled.T]` such that `T_row = I + Q_l (P_l - I_m) Q_l^T`
    minimizes `||(X - mu_x) T_row - (Y - mu_y) / gamma||_F^2`.
    """
    x64 = to_float64_safe(src_x.detach(), f64_dev)
    y64 = to_float64_safe(tgt_y.detach(), f64_dev)
    mu_x = x64.mean(dim=0)
    mu_y = y64.mean(dim=0)
    xc = x64 - mu_x.unsqueeze(0)
    yc = y64 - mu_y.unsqueeze(0)

    nx = float(torch.linalg.norm(xc).item())
    ny = float(torch.linalg.norm(yc).item())
    gamma = (ny / max(nx, 1e-12)) if (nx > 1e-10 and ny > 1e-10) else 1.0
    yc_scaled = yc / max(gamma, 1e-12)

    joint_mat = torch.cat([xc.T, yc_scaled.T], dim=1)  # [d, 2*N]

    # Economy SVD on CPU in float64 to build minimal spanning orthonormal frame Q_l [d, m]
    u_q, s_q, _ = torch.linalg.svd(joint_mat.cpu(), full_matrices=False)
    s_max = float(s_q[0].item()) if s_q.numel() > 0 else 0.0
    keep = int(torch.sum(s_q > max(1e-7 * s_max, 1e-10)).item()) if s_max > 0.0 else 0
    if keep <= 0:
        d_dim = int(joint_mat.shape[0])
        q_l = torch.zeros((d_dim, 1), dtype=torch.float64, device=f64_dev)
        q_l[0, 0] = 1.0
        p_l = torch.ones((1, 1), dtype=torch.float64, device=f64_dev)
        eye_m = torch.ones((1, 1), dtype=torch.float64, device=f64_dev)
        return q_l, p_l, eye_m, mu_x, float(gamma), mu_y, xc

    q_l = u_q[:, :keep].to(device=f64_dev, dtype=torch.float64).contiguous()
    x_sub = xc @ q_l  # [N, m]
    y_sub = yc_scaled @ q_l  # [N, m]
    cross = x_sub.T @ y_sub  # [m, m]

    u_p, _, vh_p = torch.linalg.svd(cross.cpu(), full_matrices=False)
    det_sign = float(torch.linalg.det(u_p @ vh_p).item())
    if det_sign < 0.0 and u_p.shape[1] > 0:
        u_p = u_p.clone()
        u_p[:, -1] = -u_p[:, -1]
    p_l = (u_p @ vh_p).to(device=f64_dev, dtype=torch.float64).contiguous()
    eye_m = torch.eye(keep, dtype=torch.float64, device=f64_dev)
    return q_l, p_l, eye_m, mu_x, float(gamma), mu_y, yc_scaled


def _transport_cols(v_old: torch.Tensor, q_l: torch.Tensor, p_l: torch.Tensor, eye_m: torch.Tensor) -> torch.Tensor:
    """Applies `R^T v = (I + Q_l (P_l^T - I_m) Q_l^T) v` to column vectors `[d, ...]`."""
    was_1d = v_old.ndim == 1
    v2 = v_old.unsqueeze(1) if was_1d else v_old
    v_trans = v2 + q_l @ ((p_l.T - eye_m) @ (q_l.T @ v2))
    return v_trans.squeeze(1) if was_1d else v_trans


def _transport_rows(r_old: torch.Tensor, q_l: torch.Tensor, p_l: torch.Tensor, eye_m: torch.Tensor) -> torch.Tensor:
    """Applies `r R = r (I + Q_l (P_l - I_m) Q_l^T)` to row vectors `[..., d]`."""
    was_1d = r_old.ndim == 1
    r2 = r_old.unsqueeze(0) if was_1d else r_old
    r_trans = r2 + ((r2 @ q_l) @ (p_l - eye_m)) @ q_l.T
    return r_trans.squeeze(0) if was_1d else r_trans


@torch.no_grad()
def migrate_cartridge(
    source_model: Optional[Union[nn.Module, BaseModelAdapter]],
    target_model: Optional[Union[nn.Module, BaseModelAdapter]],
    cartridge_path: Union[str, Path],
    anchor_prompts: Union[Sequence[Any], torch.Tensor],
    output_path: Union[str, Path],
    tokenizer: Optional[Any] = None,
    recenter_thresholds: bool = True,
    signing_key: Optional[Union[str, Path, bytes]] = None,
    public_key: Optional[Union[str, Path, bytes]] = None,
    require_signature: bool = False,
    source_activations: Optional[Dict[int, torch.Tensor]] = None,
    target_activations: Optional[Dict[int, torch.Tensor]] = None,
    nullspace_stabilize: bool = False,
    canary_nullspace_rank: int = 8,
    signing_profile: Optional[str] = None,
    policy: Optional[str] = None,
) -> MigrationReport:
    """
    Migrates an existing `.starbody` cartridge from `source_model` to `target_model` via
    low-rank orthogonal Procrustes alignment on unlabeled `anchor_prompts`.
    Optionally accepts pre-captured `source_activations` / `target_activations` dicts
    (`{layer_idx: Tensor[B, S, d]}`) so multi-billion parameter checkpoints never need
    to coexist in GPU memory simultaneously.
    """
    src_path = Path(cartridge_path)
    out_path = Path(output_path)
    is_tensor_anchors = isinstance(anchor_prompts, torch.Tensor)
    n_anchors = int(anchor_prompts.shape[0]) if is_tensor_anchors else len(anchor_prompts)
    if n_anchors <= 0 and (source_activations is None or target_activations is None):
        raise ValueError("anchor_prompts must contain at least 1 prompt or batch item for Procrustes alignment.")

    ver: VerifiedCartridge = verify_cartridge(
        src_path,
        public_key=public_key,
        require_signature=require_signature,
        policy=policy,
    )
    manifest = dict(ver.manifest)
    layer_indices = [int(x) for x in (manifest.get("layer_indices") or [])]
    if not layer_indices:
        raise ValueError("Cartridge manifest has no layer_indices.")

    d_manifest = int(manifest.get("d_model", 0))
    anchors_arg: Any = anchor_prompts if is_tensor_anchors else list(anchor_prompts)

    if source_activations is not None:
        src_acts = {int(k): v for k, v in source_activations.items()}
        src_d = int(next(iter(src_acts.values())).shape[-1])
    else:
        if source_model is None:
            raise ValueError("Provide either source_model or source_activations.")
        src_adapter = (
            source_model
            if isinstance(source_model, BaseModelAdapter)
            else HuggingFaceAdapter(source_model, tokenizer=tokenizer)
        )
        src_d = int(src_adapter.d_model)
        src_acts = src_adapter.capture_activations(anchors_arg, layer_indices)

    tgt_hook_path = str(manifest.get("hook_path", "model.layers"))
    if target_activations is not None:
        tgt_acts = {int(k): v for k, v in target_activations.items()}
        tgt_d = int(next(iter(tgt_acts.values())).shape[-1])
    else:
        if target_model is None:
            raise ValueError("Provide either target_model or target_activations.")
        tgt_adapter = (
            target_model
            if isinstance(target_model, BaseModelAdapter)
            else HuggingFaceAdapter(target_model, tokenizer=tokenizer)
        )
        tgt_d = int(tgt_adapter.d_model)
        tgt_hook_path = str(getattr(tgt_adapter, "layer_path", tgt_hook_path))
        tgt_acts = tgt_adapter.capture_activations(anchors_arg, layer_indices)

    if src_d != tgt_d or (d_manifest > 0 and src_d != d_manifest):
        raise ValueError(f"d_model mismatch: manifest={d_manifest}, source={src_d}, target={tgt_d}.")

    f64_dev = torch.device("cpu")
    new_tensors: Dict[str, torch.Tensor] = {}
    per_layer_metrics: Dict[int, Dict[str, float]] = {}

    cos_before_list: List[float] = []
    cos_after_list: List[float] = []
    res_before_list: List[float] = []
    res_after_list: List[float] = []
    gamma_list: List[float] = []
    u_ortho_max = 0.0

    guard_pol = dict(manifest.get("guard_policy") or {})
    b_energy = dict(guard_pol.get("baseline_energy_by_layer") or {})
    b_spread = dict(guard_pol.get("baseline_rel_spread_by_layer") or {})

    for l_idx in layer_indices:
        prefix = f"layer_{l_idx}."
        src_tok = _flatten_valid_tokens(src_acts[l_idx])
        tgt_tok = _flatten_valid_tokens(tgt_acts[l_idx])

        q_l, p_l, eye_m, mu_x, gamma, mu_y, yc_scaled = _build_layer_procrustes_operator(
            src_tok, tgt_tok, f64_dev
        )
        xc_64 = to_float64_safe(src_tok.detach(), f64_dev) - mu_x.unsqueeze(0)
        xc_rot = _transport_rows(xc_64, q_l, p_l, eye_m)

        # Target benign syntax subspace (orthogonal fluency protector when nullspace_stabilize=True)
        v_fluency: Optional[torch.Tensor] = None
        if nullspace_stabilize and tgt_tok.shape[0] > 2:
            yt_c = to_float64_safe(tgt_tok.detach(), f64_dev) - mu_y.unsqueeze(0)
            _, _, vh_t = torch.linalg.svd(yt_c, full_matrices=False)
            r_fl = min(max(1, int(canary_nullspace_rank)), int(vh_t.shape[0]), int(tgt_tok.shape[-1]) // 4)
            if r_fl >= 1:
                v_fluency = vh_t[:r_fl].T  # [d, r_fl]

        denom = max(float(torch.linalg.norm(yc_scaled).item()), 1e-12)
        res_before = float(torch.linalg.norm(xc_64 - yc_scaled).item()) / denom
        res_after = float(torch.linalg.norm(xc_rot - yc_scaled).item()) / denom
        cos_before = float(
            torch.sum(xc_64 * yc_scaled).item()
            / max(float(torch.linalg.norm(xc_64).item()) * denom, 1e-12)
        )
        cos_after = float(
            torch.sum(xc_rot * yc_scaled).item()
            / max(float(torch.linalg.norm(xc_rot).item()) * denom, 1e-12)
        )

        # Copy and transport all tensors for layer l_idx
        u_key = f"{prefix}u_parallel"
        for k_name, t_val in ver.tensors.items():
            if not k_name.startswith(prefix):
                continue
            suffix = k_name[len(prefix) :]
            if suffix == "u_parallel":
                u64 = to_float64_safe(t_val.detach(), f64_dev)
                u_rot = _transport_cols(u64, q_l, p_l, eye_m)
                if v_fluency is not None and (int(u_rot.shape[0]) - int(u_rot.shape[1]) > int(v_fluency.shape[1])):
                    # Strip excess component lying inside dominant target benign syntax PCs
                    u_proj = u_rot - v_fluency @ (v_fluency.T @ u_rot)
                    if float(torch.linalg.svdvals(u_proj)[-1].item()) > 0.25:
                        u_rot = u_proj
                q_u, r_u = torch.linalg.qr(u_rot, mode="reduced")
                diag_sign = torch.sign(torch.diagonal(r_u))
                diag_sign[diag_sign == 0] = 1.0
                u_clean = q_u * diag_sign.unsqueeze(0)
                eye_u = torch.eye(int(u_clean.shape[1]), dtype=torch.float64, device=f64_dev)
                u_ortho_max = max(u_ortho_max, float(torch.linalg.norm(u_clean.T @ u_clean - eye_u).item()))
                new_tensors[k_name] = u_clean.to(dtype=torch.float32).contiguous()
            elif suffix in ("cond_vec", "householder_u", "slerp_proto", "erase_left", "erase_right"):
                v64 = to_float64_safe(t_val.detach(), f64_dev)
                v_rot = _transport_cols(v64, q_l, p_l, eye_m)
                if suffix in ("cond_vec", "householder_u", "slerp_proto"):
                    v_rot = v_rot / torch.linalg.norm(v_rot).clamp(min=1e-12)
                new_tensors[k_name] = v_rot.to(dtype=torch.float32).contiguous()
            elif suffix == "gauge_sensors":
                s64 = to_float64_safe(t_val.detach(), f64_dev)
                s_rot = _transport_rows(s64, q_l, p_l, eye_m)
                s_rot = s_rot / torch.linalg.norm(s_rot, dim=-1, keepdim=True).clamp(min=1e-12)
                new_tensors[k_name] = s_rot.to(dtype=torch.float32).contiguous()
            elif suffix == "sae_w_enc":
                w64 = to_float64_safe(t_val.detach(), f64_dev)
                w_rot = _transport_cols(w64, q_l, p_l, eye_m) / max(gamma, 1e-12)
                new_tensors[k_name] = w_rot.to(dtype=torch.float32).contiguous()
            elif suffix == "sae_b_dec":
                b64 = to_float64_safe(t_val.detach(), f64_dev)
                b_new = mu_y - gamma * _transport_rows(mu_x - b64, q_l, p_l, eye_m)
                new_tensors[k_name] = b_new.to(dtype=torch.float32).contiguous()
            elif suffix == "baseline_mean":
                bm64 = to_float64_safe(t_val.detach(), f64_dev)
                bm_new = mu_y + gamma * _transport_rows(bm64 - mu_x, q_l, p_l, eye_m)
                new_tensors[k_name] = bm_new.to(dtype=torch.float32).contiguous()
            elif suffix == "erase_mean":
                em64 = to_float64_safe(t_val.detach(), f64_dev)
                em_new = mu_y + gamma * _transport_rows(em64 - mu_x, q_l, p_l, eye_m)
                new_tensors[k_name] = em_new.to(dtype=torch.float32).contiguous()
            else:
                new_tensors[k_name] = t_val.detach().cpu().clone()

        if recenter_thresholds:
            src_u_seq = causal_prefix_unit_mean(src_acts[l_idx]).cpu().to(torch.float32)
            tgt_u_seq = causal_prefix_unit_mean(tgt_acts[l_idx]).cpu().to(torch.float32)
            src_u = src_u_seq[:, -1, :] if src_u_seq.ndim == 3 else src_u_seq
            tgt_u = tgt_u_seq[:, -1, :] if tgt_u_seq.ndim == 3 else tgt_u_seq
            tgt_u_all = _flatten_valid_tokens(tgt_u_seq)
            gate_mode_m = str(((manifest.get("controller_spec") or {}).get("custom_params") or {}).get("gate_mode", "sigmoid")).lower().strip()

            if f"{prefix}sae_w_enc" in new_tensors:
                w_enc_new = new_tensors[f"{prefix}sae_w_enc"]
                b_enc_new = new_tensors.get(f"{prefix}sae_b_enc", torch.zeros(w_enc_new.shape[1], dtype=torch.float32))
                b_dec_new = new_tensors.get(f"{prefix}sae_b_dec")
                j_thr_new = new_tensors.get(f"{prefix}sae_jumprelu_thr")
                x_t_seq = tgt_acts[l_idx].cpu().to(torch.float32)
                x_t_in = (x_t_seq - b_dec_new) if b_dec_new is not None else x_t_seq
                pre_t = x_t_in @ w_enc_new + b_enc_new
                if j_thr_new is not None:
                    z_t = torch.where((pre_t > j_thr_new) & (pre_t > 0.0), pre_t, torch.zeros_like(pre_t))
                else:
                    z_t = torch.relu(pre_t)
                valid_t = (torch.linalg.norm(x_t_seq, dim=-1, keepdim=True) > 1e-12).to(torch.float32)
                z_t = z_t * valid_t
                z_max_t = z_t.max(dim=1).values if z_t.ndim == 3 else z_t

                if nullspace_stabilize:
                    pol_w_m = new_tensors.get(f"{prefix}sae_policy_weights")
                    feat_w_m = new_tensors.get(f"{prefix}sae_feature_weights")
                    if pol_w_m is not None and f"{prefix}gauge_thresholds" in new_tensors:
                        sc_tgt = z_max_t @ pol_w_m.T  # [B, M]
                        q_floor = torch.quantile(sc_tgt, 0.99, dim=0) * 1.03 + 1e-4
                        new_tensors[f"{prefix}gauge_thresholds"] = torch.maximum(
                            new_tensors[f"{prefix}gauge_thresholds"],
                            q_floor.to(dtype=torch.float32),
                        ).contiguous()
                    elif feat_w_m is not None and f"{prefix}sensor_threshold" in new_tensors:
                        sc_tgt = z_max_t @ feat_w_m.reshape(-1)
                        q_floor = float(torch.quantile(sc_tgt, 0.99).item()) * 1.03 + 1e-4
                        old_th = float(new_tensors[f"{prefix}sensor_threshold"].reshape(-1)[0].item())
                        new_tensors[f"{prefix}sensor_threshold"] = torch.tensor([max(old_th, q_floor)], dtype=torch.float32)
            else:
                if f"{prefix}gauge_sensors" in new_tensors and f"{prefix}gauge_thresholds" in new_tensors:
                    s_old = ver.tensors[f"{prefix}gauge_sensors"].detach().cpu().to(torch.float32)
                    s_new = new_tensors[f"{prefix}gauge_sensors"]
                    delta_t = (tgt_u @ s_new.T).mean(dim=0) - (src_u @ s_old.T).mean(dim=0)
                    shifted_thr = new_tensors[f"{prefix}gauge_thresholds"] + delta_t
                    if nullspace_stabilize or gate_mode_m == "hard_deadband":
                        sc_tgt_all = tgt_u_all @ s_new.T
                        q_floor = torch.quantile(sc_tgt_all, 0.995, dim=0) * 1.03 + 1e-4
                        shifted_thr = torch.maximum(shifted_thr, q_floor.to(dtype=torch.float32))
                    new_tensors[f"{prefix}gauge_thresholds"] = shifted_thr.contiguous()
                if f"{prefix}cond_vec" in new_tensors and f"{prefix}sensor_threshold" in new_tensors:
                    c_old = ver.tensors[f"{prefix}cond_vec"].detach().cpu().to(torch.float32)
                    c_new = new_tensors[f"{prefix}cond_vec"]
                    delta_c = (tgt_u @ c_new).mean() - (src_u @ c_old).mean()
                    shifted_c = new_tensors[f"{prefix}sensor_threshold"] + delta_c
                    if nullspace_stabilize or gate_mode_m == "hard_deadband":
                        sc_c_all = tgt_u_all @ c_new
                        q_floor_c = float(torch.quantile(sc_c_all, 0.995).item()) * 1.03 + 1e-4
                        shifted_c = torch.maximum(shifted_c, torch.tensor([q_floor_c], dtype=torch.float32))
                    new_tensors[f"{prefix}sensor_threshold"] = shifted_c.contiguous()

        l_key = str(l_idx)
        if l_key in b_energy:
            b_energy[l_key] = round(float(b_energy[l_key]) * (gamma ** 2), 6)

        cos_before_list.append(cos_before)
        cos_after_list.append(cos_after)
        res_before_list.append(res_before)
        res_after_list.append(res_after)
        gamma_list.append(float(gamma))
        per_layer_metrics[l_idx] = {
            "cosine_before": round(cos_before, 6),
            "cosine_after": round(cos_after, 6),
            "residual_before": round(res_before, 6),
            "residual_after": round(res_after, 6),
            "rms_scale_gamma": round(float(gamma), 6),
        }

    # Include any non-layer-prefixed tensors verbatim
    for k_name, t_val in ver.tensors.items():
        if k_name not in new_tensors and not any(k_name.startswith(f"layer_{i}.") for i in layer_indices):
            new_tensors[k_name] = t_val.detach().cpu().clone()

    mean_cos_b = sum(cos_before_list) / max(1, len(cos_before_list))
    mean_cos_a = sum(cos_after_list) / max(1, len(cos_after_list))
    mean_res_b = sum(res_before_list) / max(1, len(res_before_list))
    mean_res_a = sum(res_after_list) / max(1, len(res_after_list))
    red_ratio = mean_res_b / max(mean_res_a, 1e-8)
    mean_gamma = sum(gamma_list) / max(1, len(gamma_list))

    if b_energy:
        guard_pol["baseline_energy_by_layer"] = b_energy
        guard_pol["baseline_rel_spread_by_layer"] = b_spread
        manifest["guard_policy"] = guard_pol

    manifest["model_name"] = f"{manifest.get('model_name', 'model')}->migrated"
    manifest["hook_path"] = tgt_hook_path
    cal_sum = dict(manifest.get("calibration_summary") or {})
    cal_sum["migration"] = {
        "source_manifest_sha256": ver.manifest_sha256,
        "anchor_prompt_count": n_anchors,
        "mean_cosine_before": round(mean_cos_b, 6),
        "mean_cosine_after": round(mean_cos_a, 6),
        "mean_residual_before": round(mean_res_b, 6),
        "mean_residual_after": round(mean_res_a, 6),
        "residual_reduction_ratio": round(red_ratio, 4),
        "mean_rms_scale_gamma": round(mean_gamma, 6),
        "u_ortho_error_max": float(f"{u_ortho_max:.3e}"),
    }
    manifest["calibration_summary"] = cal_sum

    receipt = dict(ver.receipt)
    receipt["migrated_from_manifest_sha256"] = ver.manifest_sha256
    ctrl_spec = ControllerSpec.from_dict(manifest.get("controller_spec")) if manifest.get("controller_spec") else None

    from starbody.cartridge import public_key_from_signing_key

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if ctrl_spec is not None:
        manifest["controller_spec"] = ctrl_spec.to_dict()
    manifest["format_version"] = "2.0.0"
    compiled_path = compile_cartridge(
        output_path=out_path,
        manifest_dict=manifest,
        tensors_dict=new_tensors,
        receipt_dict=receipt,
        signing_key=signing_key,
        signing_profile=signing_profile,
    )
    ver_pub = public_key_from_signing_key(signing_key) if signing_key is not None else public_key
    ver_new = verify_cartridge(compiled_path, public_key=ver_pub, require_signature=bool(signing_key))
    return MigrationReport(
        source_cartridge_path=src_path,
        output_path=compiled_path,
        source_manifest_sha256=ver.manifest_sha256,
        migrated_manifest_sha256=ver_new.manifest_sha256,
        migrated_layers=layer_indices,
        mean_cosine_before=round(mean_cos_b, 6),
        mean_cosine_after=round(mean_cos_a, 6),
        mean_residual_before=round(mean_res_b, 6),
        mean_residual_after=round(mean_res_a, 6),
        residual_reduction_ratio=round(red_ratio, 4),
        mean_rms_scale_gamma=round(mean_gamma, 6),
        u_ortho_error_max=u_ortho_max,
        signed=bool(ver_new.signature_valid),
        per_layer_metrics=per_layer_metrics,
    )
