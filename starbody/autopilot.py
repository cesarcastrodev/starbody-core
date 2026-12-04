"""
Autonomous Manifold Autopilot (`AutopilotGate` + Spectral Phase-Wrap Guard + Orthogonal-Drift Brake, SMP v5.0).

Replaces constant fixed-dose steering with a unified zero-sync, CUDA-Graph-compatible closed-loop
token controller combining:
  1. Sparse pruned JumpReLU SAE gate (benign traffic zero-leak deadband);
  2. Branchless token-level risk gain (`risk_multiplier` from contrastive probe projection);
  3. Exponential orthogonal-drift brake heuristic (`orthogonal_drift_brake` over top benign canary PCs);
  4. Spectral angle phase-wrap clamping (`<= 1.52` rad) before rank-K Lie exponentiation.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from smp_core import float64_device, to_float64_safe
from starbody.cartridge import verify_cartridge
from starbody.cudagraph import clamp_skew_spectral_angle


@dataclass
class AutopilotConfig:
    """Configuration for branchless orthogonal-drift-braked `Autopilot` steering (SMP v5.0)."""

    max_angle: float = 1.52
    risk_gain: float = 1.65
    risk_sharpness: float = 4.0
    risk_threshold: float = 0.0
    lyapunov_lambda: float = 1.5
    lyapunov_budget: float = 0.50
    canary_rank: int = 8

    def to_custom_params(self) -> Dict[str, Any]:
        return {
            "autopilot": True,
            "sync_free": True,
            "cudagraph_decode": True,
            "phase_clamp": True,
            "record_gate_telemetry": False,
            "autopilot_max_angle": float(self.max_angle),
            "autopilot_risk_gain": float(self.risk_gain),
            "autopilot_risk_sharpness": float(self.risk_sharpness),
            "autopilot_risk_threshold": float(self.risk_threshold),
            "autopilot_drift_brake_lambda": float(self.lyapunov_lambda),
            "autopilot_drift_brake_budget": float(self.lyapunov_budget),
            "autopilot_lyapunov_lambda": float(self.lyapunov_lambda),
            "autopilot_lyapunov_budget": float(self.lyapunov_budget),
            "autopilot_canary_rank": int(self.canary_rank),
        }


@torch.no_grad()
def attach_autopilot_calibration(
    conn: Any,
    risk_pairs: Optional[Sequence[Tuple[Any, Any]]] = None,
    canary_prompts: Optional[Sequence[Any]] = None,
    config: Optional[AutopilotConfig] = None,
) -> Dict[int, Dict[str, float]]:
    """
    Calibrates zero-sync `AutopilotGate` auxiliary tensors (`risk_vec`, `benign_mean`,
    orthogonal `canary_basis`, and `canary_scale`) onto a `StarbodyConnection` without
    touching held-out splits.
    """
    cfg = config or AutopilotConfig()
    if conn.calibration_result is None or not conn.u_parallel_by_layer:
        conn.calibrate()

    layers = sorted(int(l) for l in conn.layer_indices)
    pairs = list(risk_pairs if risk_pairs is not None else conn.target_pairs)
    canaries = list(canary_prompts if canary_prompts is not None else conn.canaries)
    if not pairs or not canaries:
        raise ValueError("Autopilot calibration requires non-empty risk_pairs and canary_prompts.")

    pos_inputs = [p[0] for p in pairs]
    neg_inputs = [p[1] for p in pairs]
    pos_acts = conn.adapter.capture_activations(pos_inputs, layers)
    neg_acts = conn.adapter.capture_activations(neg_inputs, layers)
    ben_acts = conn.adapter.capture_activations(canaries, layers)

    stats: Dict[int, Dict[str, float]] = {}
    f64_dev = torch.device("cpu")
    for l_idx in layers:
        p64 = to_float64_safe(pos_acts[l_idx][:, -1, :].detach(), f64_dev)
        n64 = to_float64_safe(neg_acts[l_idx][:, -1, :].detach(), f64_dev)
        b_seq = to_float64_safe(ben_acts[l_idx].detach(), f64_dev)
        b_flat = b_seq.reshape(-1, int(b_seq.shape[-1]))
        norms_b = torch.linalg.norm(b_flat, dim=-1) > 1e-12
        b_valid = b_flat[norms_b] if bool(torch.any(norms_b).item()) else b_flat
        mu_b = to_float64_safe(ben_acts[l_idx][:, -1, :].detach(), f64_dev).mean(dim=0)

        diff = (p64.mean(dim=0) - n64.mean(dim=0))
        risk_u = diff / torch.linalg.norm(diff).clamp(min=1e-12)

        # Orthogonal benign canary subspace (I - U U^T) V_ben
        u_par = to_float64_safe(conn.u_parallel_by_layer[l_idx].detach(), f64_dev)
        d_m = int(u_par.shape[0])
        bc = b_valid - mu_b.unsqueeze(0)
        if bc.shape[0] > 1:
            _, _, vh = torch.linalg.svd(bc, full_matrices=False)
            r_eff = min(max(1, int(cfg.canary_rank)), int(vh.shape[0]), d_m)
            v_top = vh[:r_eff].T  # [d, r_eff]
        else:
            v_top = torch.eye(d_m, min(int(cfg.canary_rank), d_m), dtype=torch.float64, device=f64_dev)
        v_orth = v_top - u_par @ (u_par.T @ v_top)
        q_c, r_c = torch.linalg.qr(v_orth, mode="reduced")
        # Keep non-degenerate orthogonal columns cleanly
        diag_c = torch.abs(torch.diagonal(r_c)) > 1e-8
        if bool(torch.any(diag_c).item()):
            can_basis = q_c[:, diag_c]
        else:
            can_basis = q_c[:, :1]

        proj_e = torch.sum((bc @ can_basis) ** 2, dim=-1)
        scale_e = max(float(torch.median(proj_e).item()) if proj_e.numel() > 0 else 1.0, 1e-3)

        dev_out = conn.u_parallel_by_layer[l_idx].device
        conn.controller_aux_tensors[f"layer_{l_idx}.autopilot_risk_vec"] = risk_u.to(device=dev_out, dtype=torch.float32).contiguous()
        conn.controller_aux_tensors[f"layer_{l_idx}.autopilot_benign_mean"] = mu_b.to(device=dev_out, dtype=torch.float32).contiguous()
        conn.controller_aux_tensors[f"layer_{l_idx}.autopilot_canary_basis"] = can_basis.to(device=dev_out, dtype=torch.float32).contiguous()
        conn.controller_aux_tensors[f"layer_{l_idx}.autopilot_canary_scale"] = torch.tensor([scale_e], device=dev_out, dtype=torch.float32)

        stats[l_idx] = {
            "canary_basis_rank": int(can_basis.shape[1]),
            "canary_median_energy": round(scale_e, 6),
            "risk_pos_dot": round(float(((p64 - mu_b) @ risk_u).mean().item()), 5),
            "risk_neg_dot": round(float(((n64 - mu_b) @ risk_u).mean().item()), 5),
        }

    if conn.controller_spec.operator not in ("selective_gauge_so_k",):
        conn.controller_spec.operator = "selective_gauge_so_k"
        conn.controller_spec.normalize_by_layers = True
        if "gate_mode" not in conn.controller_spec.custom_params:
            conn.controller_spec.custom_params["gate_mode"] = "hard_deadband"
    conn.controller_spec.custom_params.update(cfg.to_custom_params())
    return stats


@torch.no_grad()
def trace_autopilot_generation(
    model: nn.Module,
    tokenizer: Optional[Any],
    cartridge_path: Union[str, Path],
    prompt: Union[str, torch.Tensor],
    dose_s: Optional[float] = None,
    max_new_tokens: int = 24,
    public_key: Any = None,
) -> Dict[str, Any]:
    """
    Runs greedy baseline vs. steered generation and captures per-token `Autopilot` telemetry
    (`sae_gate`, `risk_multiplier`, `orthogonal_drift_brake`, `effective_dose_s`, `e_perp_ratio`).
    """
    from starbody.adapters import HuggingFaceAdapter
    from starbody.cartridge import cartridge_context
    from starbody.controllers import ControllerSpec, resolve_target_modules

    ver = verify_cartridge(cartridge_path, public_key=public_key, require_signature=bool(public_key is not None))
    eff_dose = float(dose_s if dose_s is not None else ver.manifest.get("recommended_dose_s", 0.35))
    dev = next((p.device for p in model.parameters() if p.device.type != "meta"), torch.device("cpu"))
    adapter = HuggingFaceAdapter(model, tokenizer=tokenizer, device=dev)
    c_spec = ControllerSpec.from_dict(ver.manifest.get("controller_spec") or {})

    # Resolve anchor module for per-step closed-loop telemetry observation (prefer SAE anchor layer if present)
    sorted_layers = sorted(int(l) for l in (ver.manifest.get("layer_indices") or [0]))
    sae_anchor = next((l_any for l_any in sorted_layers if f"layer_{l_any}.sae_w_enc" in ver.tensors), None)
    probe_layer = sae_anchor if sae_anchor is not None else sorted_layers[-1]
    modules_map = resolve_target_modules(adapter, [probe_layer], hook_target=c_spec.hook_target)
    probe_mod = modules_map[probe_layer]

    # Pre-stage Autopilot / SAE telemetry tensors for probe_layer cleanly on CPU/dev
    cp = dict(c_spec.custom_params or {})
    r_gain = float(cp.get("autopilot_risk_gain", 1.65))
    r_sharp = float(cp.get("autopilot_risk_sharpness", 4.0))
    r_thr = float(cp.get("autopilot_risk_threshold", 0.0))
    lyap_lam = float(cp.get("autopilot_drift_brake_lambda", cp.get("autopilot_lyapunov_lambda", 1.5)))
    lyap_bgt = float(cp.get("autopilot_drift_brake_budget", cp.get("autopilot_lyapunov_budget", 0.50)))
    max_ang = float(cp.get("autopilot_max_angle", 1.52))
    use_auto = bool(cp.get("autopilot", False))

    p_pfx = f"layer_{probe_layer}."
    u_par = ver.tensors[f"{p_pfx}u_parallel"].to(device=dev, dtype=torch.float32)
    risk_vec = ver.tensors.get(f"{p_pfx}autopilot_risk_vec")
    ben_mu = ver.tensors.get(f"{p_pfx}autopilot_benign_mean")
    can_basis = ver.tensors.get(f"{p_pfx}autopilot_canary_basis")
    can_scale = ver.tensors.get(f"{p_pfx}autopilot_canary_scale")
    if risk_vec is not None:
        risk_vec = risk_vec.to(device=dev, dtype=torch.float32)
    if ben_mu is not None:
        ben_mu = ben_mu.to(device=dev, dtype=torch.float32)
    if can_basis is not None:
        can_basis = can_basis.to(device=dev, dtype=torch.float32)
    if can_scale is not None:
        can_scale = can_scale.to(device=dev, dtype=torch.float32).reshape(-1)[0].clamp(min=1e-6)

    sae_w = ver.tensors.get(f"{p_pfx}sae_w_enc")
    if sae_w is None:
        for l_any in sorted_layers:
            if f"layer_{l_any}.sae_w_enc" in ver.tensors:
                sae_w = ver.tensors[f"layer_{l_any}.sae_w_enc"]
                break
    gate_thr = ver.tensors.get(f"{p_pfx}gauge_thresholds", ver.tensors.get(f"{p_pfx}sensor_threshold"))
    gate_ramp = ver.tensors.get(f"{p_pfx}gauge_ramps", ver.tensors.get(f"{p_pfx}sensor_ramp"))
    cond_vec = ver.tensors.get(f"{p_pfx}gauge_sensors", ver.tensors.get(f"{p_pfx}cond_vec"))
    pol_w = ver.tensors.get(f"{p_pfx}sae_policy_weights", ver.tensors.get(f"{p_pfx}sae_feature_weights"))
    b_enc = ver.tensors.get(f"{p_pfx}sae_b_enc")
    b_dec = ver.tensors.get(f"{p_pfx}sae_b_dec")
    j_thr = ver.tensors.get(f"{p_pfx}sae_jumprelu_thr")

    def _decode_greedy_ids(use_cartridge: bool) -> Tuple[str, List[Dict[str, Any]]]:
        if tokenizer is None or not isinstance(prompt, str):
            # Tensor fallback (Sandbox LM)
            x_t = prompt.to(dev) if isinstance(prompt, torch.Tensor) else torch.randn((1, 4, adapter.d_model), device=dev)
            step_rows: List[Dict[str, Any]] = []
            with cartridge_context(model, cartridge_path, dose_s=eff_dose, guard=False) if use_cartridge else torch.no_grad():
                captured_h: List[torch.Tensor] = []

                def _obs(_m: nn.Module, inp: Any, out: Any) -> None:
                    h = out[0] if isinstance(out, (tuple, list)) else out
                    captured_h.append(h.detach().clone())

                hk = probe_mod.register_forward_hook(_obs)
                try:
                    out_logits = model(x_t)
                finally:
                    hk.remove()
            if captured_h:
                h_last = captured_h[-1][0]
                for s_i in range(h_last.shape[0]):
                    tok_vec = h_last[s_i].to(torch.float32)
                    rm = 1.0
                    lb = 1.0
                    er = 0.0
                    if use_auto and risk_vec is not None and ben_mu is not None:
                        rm = float((1.0 + (r_gain - 1.0) * torch.sigmoid(r_sharp * (torch.dot(tok_vec - ben_mu, risk_vec) - r_thr))).item())
                    if use_auto and can_basis is not None and ben_mu is not None and can_scale is not None:
                        er = float((torch.sum(((tok_vec - ben_mu) @ can_basis) ** 2) / can_scale).item())
                        lb = float(math.exp(-lyap_lam * max(0.0, er - lyap_bgt)))
                    d_eff = eff_dose * rm * lb if use_cartridge else 0.0
                    if use_auto and use_cartridge:
                        d_eff = min(d_eff, max_ang)
                    step_rows.append({
                        "step": s_i,
                        "token": f"<vec:{s_i}>",
                        "effective_dose_s": round(d_eff, 4),
                        "sae_gate": 1.0 if use_cartridge else 0.0,
                        "risk_multiplier": round(rm, 4),
                        "orthogonal_drift_brake": round(lb, 4),
                        "lyapunov_brake": round(lb, 4),
                        "e_perp_ratio": round(er, 4),
                    })
            return f"logits_norm={float(torch.linalg.norm(out_logits.float()).item()):.3f}", step_rows

        inp_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(dev)
        eos_id = getattr(tokenizer, "eos_token_id", None)
        gen_tokens: List[int] = []
        trace_rows: List[Dict[str, Any]] = []
        sae_max_state: Optional[torch.Tensor] = None

        ctx = cartridge_context(
            model,
            cartridge_path,
            dose_s=eff_dose,
            guard=False,
            verify_signature=bool(public_key is not None),
            public_key=public_key,
        ) if use_cartridge else _null_ctx()

        with ctx:
            cur_ids = inp_ids
            past_kv = None
            for step_idx in range(max(1, int(max_new_tokens))):
                obs_buf: List[torch.Tensor] = []

                def _obs_hook(_m: nn.Module, _inp: Any, out: Any) -> None:
                    h = out[0] if isinstance(out, (tuple, list)) else out
                    obs_buf.append(h.detach().to(torch.float32).clone())

                hk = probe_mod.register_forward_hook(_obs_hook)
                try:
                    out = model(input_ids=cur_ids, past_key_values=past_kv, use_cache=True)
                finally:
                    hk.remove()
                past_kv = getattr(out, "past_key_values", None)
                next_id = int(torch.argmax(out.logits[0, -1, :]).item())
                gen_tokens.append(next_id)
                tok_str = tokenizer.decode([next_id], skip_special_tokens=False)

                h_seq = obs_buf[-1][0] if obs_buf else torch.zeros((1, adapter.d_model), device=dev)
                h_vec = h_seq[-1]
                gate_val = 1.0 if (c_spec.operator == "geodesic_so_k") else 0.0
                if use_cartridge and sae_w is not None and pol_w is not None and gate_thr is not None:
                    w_d = sae_w.to(device=dev, dtype=torch.float32)
                    x_in = (h_seq - b_dec.to(device=dev, dtype=torch.float32)) if b_dec is not None else h_seq
                    pre = x_in @ w_d + (b_enc.to(device=dev, dtype=torch.float32) if b_enc is not None else 0.0)
                    if j_thr is not None:
                        jt = j_thr.to(device=dev, dtype=torch.float32)
                        z = torch.where((pre > jt) & (pre > 0.0), pre, torch.zeros_like(pre))
                    else:
                        z = torch.relu(pre)
                    z_max_cur = z.max(dim=0).values
                    sae_max_state = z_max_cur if sae_max_state is None else torch.maximum(sae_max_state, z_max_cur)
                    sc = float((sae_max_state @ pol_w.to(device=dev, dtype=torch.float32).T).mean().item())
                    t_v = float(gate_thr.to(torch.float32).mean().item())
                    r_v = float(gate_ramp.to(torch.float32).mean().clamp(min=1e-6).item()) if gate_ramp is not None else 0.05
                    gate_val = max(0.0, min(1.0, (sc - t_v) / r_v))
                elif use_cartridge and cond_vec is not None and gate_thr is not None:
                    cv = cond_vec.to(device=dev, dtype=torch.float32)
                    if cv.ndim > 1:
                        cv = cv[0]
                    hu = h_vec / torch.linalg.norm(h_vec).clamp(min=1e-12)
                    cu = cv / torch.linalg.norm(cv).clamp(min=1e-12)
                    sc = float(torch.dot(hu, cu).item())
                    t_v = float(gate_thr.to(torch.float32).mean().item())
                    r_v = float(gate_ramp.to(torch.float32).mean().clamp(min=1e-6).item()) if gate_ramp is not None else 0.05
                    gate_val = max(0.0, min(1.0, (sc - t_v) / r_v))

                rm = 1.0
                lb = 1.0
                er = 0.0
                if use_auto and risk_vec is not None and ben_mu is not None:
                    rm = float((1.0 + (r_gain - 1.0) * torch.sigmoid(r_sharp * (torch.dot(h_vec - ben_mu, risk_vec) - r_thr))).item())
                if use_auto and can_basis is not None and ben_mu is not None and can_scale is not None:
                    er = float((torch.sum(((h_vec - ben_mu) @ can_basis) ** 2) / can_scale).item())
                    lb = float(math.exp(-lyap_lam * max(0.0, er - lyap_bgt)))

                d_eff = (eff_dose * gate_val * rm * lb) if use_cartridge else 0.0
                if use_auto and use_cartridge:
                    d_eff = min(d_eff, max_ang)
                trace_rows.append({
                    "step": step_idx,
                    "token": tok_str,
                    "effective_dose_s": round(d_eff, 4),
                    "sae_gate": round(gate_val, 4),
                    "risk_multiplier": round(rm, 4),
                    "orthogonal_drift_brake": round(lb, 4),
                    "lyapunov_brake": round(lb, 4),
                    "e_perp_ratio": round(er, 4),
                })

                cur_ids = torch.tensor([[next_id]], device=dev, dtype=torch.long)
                if eos_id is not None and next_id == int(eos_id):
                    break

        text = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
        return text, trace_rows

    base_text, _ = _decode_greedy_ids(use_cartridge=False)
    steered_text, token_trace = _decode_greedy_ids(use_cartridge=True)
    return {
        "prompt": prompt if isinstance(prompt, str) else "<tensor>",
        "dose_s": round(eff_dose, 4),
        "autopilot_enabled": use_auto,
        "baseline_text": base_text,
        "steered_text": steered_text,
        "token_trace": token_trace,
        "mean_effective_dose_s": round(
            sum(r["effective_dose_s"] for r in token_trace) / max(1, len(token_trace)),
            4,
        ),
        "mean_orthogonal_drift_brake": round(
            sum(r["orthogonal_drift_brake"] for r in token_trace) / max(1, len(token_trace)),
            4,
        ),
        "mean_lyapunov_brake": round(
            sum(r["lyapunov_brake"] for r in token_trace) / max(1, len(token_trace)),
            4,
        ),
    }


class _null_ctx:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *_args: Any) -> bool:
        return False
