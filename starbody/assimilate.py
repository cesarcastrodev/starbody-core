"""
Endogenous Model Assimilation Engine for Starbody / SMP v3.7.

Internalizes verified `.starbody` steering cartridges directly into a model's native
weights or standard PEFT LoRA adapters — eliminating runtime PyTorch hooks cleanly:
  - Tier 1 (`mode="weight_fold"`): <1s closed-form low-rank orthogonal weight folding
    with optional canary-covariance null-space protection.
  - Tier 2 (`mode="lora_export"`): closed-form factorization directly into HuggingFace
    PEFT `adapter_model.safetensors` + `adapter_config.json` for vLLM / SGLang serving.
  - Tier 3 (`mode="self_distill"`): manifold-regularized KL + hidden MSE + E_perp-barrier
    self-distillation for dynamic conditional controllers (CASTGate / HomeostaticPIDGate).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from safetensors.torch import save_file as safetensors_save_file
import torch
import torch.nn as nn
import torch.nn.functional as F

from smp_core import DriveExperimentVault, enforce_precision_and_seed, float64_device, to_float64_safe
from starbody.adapters import HuggingFaceAdapter, _unwrap_peft_or_wrapper, is_quantized_or_dispatched
from starbody.cartridge import VerifiedCartridge, _extract_layer_tensors_from_dict, cartridge_context, verify_cartridge
from starbody.controllers import ControllerSpec, compute_layer_weights


@dataclass
class AssimilationReport:
    """Audit report returned by `starbody.assimilate(...)`."""

    mode: str
    cartridge_manifest_sha256: str
    dose_s: float
    modified_layers: List[int]
    target_modules: List[str]
    output_dir: Optional[Path]
    adapter_safetensors_sha256: Optional[str]
    receipt_path: Optional[Path]
    ledger_head_sha256: Optional[str]
    null_space_protected: bool
    metrics: Dict[str, Any] = field(default_factory=dict)
    model: Optional[nn.Module] = None


def _extract_logits_and_device(raw_out: Any, fallback_dev: torch.device) -> Tuple[torch.Tensor, torch.device]:
    if hasattr(raw_out, "logits") and isinstance(raw_out.logits, torch.Tensor):
        t = raw_out.logits
    elif isinstance(raw_out, (tuple, list)) and isinstance(raw_out[0], torch.Tensor):
        t = raw_out[0]
    elif isinstance(raw_out, torch.Tensor):
        t = raw_out
    else:
        raise TypeError(f"Unsupported model output type for assimilation: {type(raw_out).__name__}")
    return t, t.device if t.device.type != "meta" else fallback_dev


def _find_layer_output_linears(
    layer: nn.Module,
    d_model: int,
    hook_target: str = "residual",
) -> List[Tuple[str, nn.Linear]]:
    """
    Identifies residual-writing `nn.Linear` submodules inside `layer` with `out_features == d_model`
    matching `hook_target` (`residual`, `mlp_down`, or `attn_o_proj`).
    """
    target_key = str(hook_target or "residual").lower().strip()
    mlp_paths = (
        "mlp.down_proj",
        "mlp.dense_4h_to_h",
        "mlp.c_proj",
        "feed_forward.w2",
        "fc2",
    )
    attn_paths = (
        "self_attn.o_proj",
        "attention.dense",
        "attn.out_proj",
        "attn.c_proj",
        "self_attention.dense",
        "fc1",
    )
    if target_key == "mlp_down":
        preferred_paths: Tuple[str, ...] = mlp_paths
    elif target_key == "attn_o_proj":
        preferred_paths = attn_paths
    else:
        preferred_paths = (
            "self_attn.o_proj",
            "mlp.down_proj",
            "attention.dense",
            "mlp.dense_4h_to_h",
            "attn.out_proj",
            "attn.c_proj",
            "mlp.c_proj",
            "feed_forward.w2",
        )
    found: List[Tuple[str, nn.Linear]] = []
    seen_ids: set[int] = set()
    for p_str in preferred_paths:
        cur: Any = layer
        for part in p_str.split("."):
            cur = getattr(cur, part, None)
            if cur is None:
                break
        if isinstance(cur, nn.Linear) and cur.out_features == d_model and id(cur) not in seen_ids:
            found.append((p_str, cur))
            seen_ids.add(id(cur))
            if target_key in ("mlp_down", "attn_o_proj"):
                return found

    if found:
        return found

    # Generic fallback (e.g., _Block with fc1 / fc2): prefer last linear writing to residual
    all_out_linears: List[Tuple[str, nn.Linear]] = []
    for name, mod in layer.named_modules():
        if isinstance(mod, nn.Linear) and mod.out_features == d_model:
            all_out_linears.append((name or "linear", mod))
    if all_out_linears:
        return [all_out_linears[0] if target_key == "attn_o_proj" else all_out_linears[-1]]
    return []


def _build_layer_low_rank_factors(
    ver: VerifiedCartridge,
    l_idx: int,
    eff_s: float,
    f64_dev: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], int]:
    """
    Computes exact float64 low-rank operator factors `(B_64 [D, r], C_64 [D, r], bias_add_64 [D] | None, rank)`
    representing the linear residual transformation `y -> y + B_64 @ (C_64^T @ y) + bias_add_64`.
    """
    u_map, a_map, _ = _extract_layer_tensors_from_dict(ver.tensors)
    u_64 = to_float64_safe(u_map[l_idx], f64_dev)  # [D, k]
    a_64 = to_float64_safe(a_map[l_idx], f64_dev)  # [k, k]
    d_model, rank_k = int(u_64.shape[0]), int(u_64.shape[1])

    spec_dict = ver.manifest.get("controller_spec") or {}
    op = str(spec_dict.get("operator") or ver.manifest.get("intervention") or "geodesic_so_k").lower().strip()

    if op == "householder":
        h_raw = ver.tensors.get(f"layer_{l_idx}.householder_u")
        h_vec = to_float64_safe(h_raw, f64_dev).reshape(-1) if h_raw is not None else u_64[:, 0]
        h_vec = h_vec / torch.linalg.norm(h_vec).clamp(min=1e-12)
        b_64 = (-2.0 * eff_s) * h_vec.unsqueeze(1)  # [D, 1]
        c_64 = h_vec.unsqueeze(1)  # [D, 1]
        return b_64, c_64, None, 1

    if op == "leace_erase":
        pl_raw = ver.tensors.get(f"layer_{l_idx}.erase_left")
        pr_raw = ver.tensors.get(f"layer_{l_idx}.erase_right")
        mu_raw = ver.tensors.get(f"layer_{l_idx}.erase_mean")
        p_l = to_float64_safe(pl_raw, f64_dev).reshape(-1) if pl_raw is not None else u_64[:, 0]
        p_r = to_float64_safe(pr_raw, f64_dev).reshape(-1) if pr_raw is not None else u_64[:, 0]
        b_64 = (-eff_s) * p_l.unsqueeze(1)  # [D, 1]
        c_64 = p_r.unsqueeze(1)  # [D, 1]
        bias_add: Optional[torch.Tensor] = None
        if mu_raw is not None:
            mu_64 = to_float64_safe(mu_raw, f64_dev).reshape(-1)
            bias_add = eff_s * torch.dot(mu_64, p_r) * p_l
        return b_64, c_64, bias_add, 1

    if op == "affine_loreft":
        w_raw = ver.tensors.get(f"layer_{l_idx}.affine_w")
        b_raw = ver.tensors.get(f"layer_{l_idx}.affine_b")
        h0_raw = ver.tensors.get(f"layer_{l_idx}.affine_h0")
        w_64 = to_float64_safe(w_raw, f64_dev) if w_raw is not None else torch.eye(rank_k, dtype=torch.float64, device=f64_dev)
        ident_k = torch.eye(rank_k, dtype=torch.float64, device=f64_dev)
        b_64 = eff_s * (u_64 @ (w_64 - ident_k))  # [D, k]
        c_64 = u_64  # [D, k]
        bias_vec = to_float64_safe(b_raw, f64_dev).reshape(-1) if b_raw is not None else torch.zeros(rank_k, dtype=torch.float64, device=f64_dev)
        if h0_raw is not None:
            h0_64 = to_float64_safe(h0_raw, f64_dev).reshape(-1)
            bias_vec = bias_vec - (w_64 - ident_k) @ (u_64.T @ h0_64)
        bias_add = eff_s * (u_64 @ bias_vec)
        return b_64, c_64, bias_add, rank_k

    # Default & geodesic_so_k / slerp linearized SO(k) rotation fold: U (exp(s * A) - I_k) U^T
    ident_k = torch.eye(rank_k, dtype=torch.float64, device=f64_dev)
    rot_delta = torch.matrix_exp(eff_s * a_64) - ident_k  # [k, k]
    b_64 = u_64 @ rot_delta  # [D, k]
    c_64 = u_64  # [D, k]
    return b_64, c_64, None, rank_k


@torch.no_grad()
def _capture_linear_inputs(
    adapter: HuggingFaceAdapter,
    targets: Dict[Tuple[int, str], nn.Linear],
    prompts: Sequence[Any],
) -> Dict[Tuple[int, str], torch.Tensor]:
    """Captures pristine input activations entering target `nn.Linear` submodules under `try...finally`."""
    buckets: Dict[Tuple[int, str], List[torch.Tensor]] = {k: [] for k in targets}
    handles: List[Any] = []

    def _make_pre_hook(key: Tuple[int, str]):
        def _pre(_mod: nn.Module, inputs: Tuple[Any, ...]) -> None:
            if not inputs or not isinstance(inputs[0], torch.Tensor):
                return
            x_in = inputs[0].detach().cpu().to(torch.float32).reshape(-1, inputs[0].shape[-1])
            buckets[key].append(x_in)

        return _pre

    try:
        for key, mod in targets.items():
            handles.append(mod.register_forward_pre_hook(_make_pre_hook(key)))
        for item in prompts:
            _ = adapter.forward_item(item)
    finally:
        for h in handles:
            h.remove()

    return {
        key: torch.cat(vals, dim=0)
        for key, vals in buckets.items()
        if vals
    }


def _tensor_to_float64(w_param: torch.Tensor, dest_dev: torch.device) -> torch.Tensor:
    if hasattr(w_param, "quant_state") and getattr(w_param, "quant_state") is not None:
        import bitsandbytes.functional as bnb_f  # type: ignore[import-not-found]

        deq = bnb_f.dequantize_4bit(w_param.data, w_param.quant_state)
        return deq.detach().to(device=dest_dev, dtype=torch.float64)
    if hasattr(w_param, "dequantize") and not w_param.is_floating_point():
        deq = w_param.dequantize()
        return deq.detach().to(device=dest_dev, dtype=torch.float64)
    return to_float64_safe(w_param.detach(), dest_dev)


def _extract_linear_weight_f64(lin_mod: nn.Module, dest_dev: torch.device) -> torch.Tensor:
    """Extracts dense float64 linear weight [out_features, in_features], supporting 4-bit bitsandbytes, packed tensors, and accelerate CPU-offload hooks."""
    w_param = lin_mod.weight
    if w_param.device.type == "meta":
        hf_hook = getattr(lin_mod, "_hf_hook", None)
        w_map = getattr(hf_hook, "weights_map", None) if hf_hook is not None else None
        if w_map is not None and "weight" in w_map:
            return _tensor_to_float64(w_map["weight"], dest_dev)
        if hf_hook is not None and hasattr(hf_hook, "pre_forward"):
            hf_hook.pre_forward(lin_mod)
            try:
                w_mat = lin_mod.weight
                if w_mat.device.type == "meta":
                    raise RuntimeError(
                        f"Linear weight for '{type(lin_mod).__name__}' remained on 'meta' device after accelerate pre_forward."
                    )
                return _tensor_to_float64(w_mat, dest_dev)
            finally:
                if hasattr(hf_hook, "post_forward"):
                    hf_hook.post_forward(lin_mod, None)
        raise RuntimeError(
            f"Linear weight for '{type(lin_mod).__name__}' is an unbacked 'meta' tensor without an accelerate offload hook."
        )
    return _tensor_to_float64(w_param, dest_dev)


def _select_weight_work_device(lin_mod: nn.Module, default_f64_dev: torch.device, is_quant: bool) -> torch.device:
    """Routes float64 weight reconstruction to CPU when quantized, CPU-offloaded, or CUDA headroom < 3.5 GB."""
    if is_quant or lin_mod.weight.device.type == "meta" or getattr(lin_mod, "_hf_hook", None) is not None:
        return torch.device("cpu")
    w_dev = lin_mod.weight.device
    if w_dev.type == "cuda" and torch.cuda.is_available():
        try:
            free_bytes, _ = torch.cuda.mem_get_info(w_dev)
            if free_bytes < int(3.5 * (1024 ** 3)):
                return torch.device("cpu")
        except Exception:
            pass
    return default_f64_dev


def _null_space_project_a(
    a_64: torch.Tensor,  # [r, in_features]
    z_inputs: Optional[torch.Tensor],
    null_space_rank: int,
    f64_dev: torch.device,
) -> torch.Tensor:
    if z_inputs is None or z_inputs.numel() == 0:
        return a_64
    z_64 = z_inputs.to(device=torch.device("cpu"), dtype=torch.float64)
    in_f = int(a_64.shape[1])
    _, _, vh = torch.linalg.svd(z_64, full_matrices=False)
    r_c = min(int(null_space_rank), int(vh.shape[0]), max(1, in_f // 3))
    if r_c <= 0:
        return a_64
    v_can = vh[:r_c].T.to(device=a_64.device, dtype=torch.float64)  # [in_features, r_c]
    return a_64 - (a_64 @ v_can) @ v_can.T


def assimilate(
    model: nn.Module,
    cartridge_path: Union[str, Path],
    mode: str = "weight_fold",
    dose_s: Optional[float] = None,
    output_dir: Optional[Union[str, Path]] = None,
    inplace: bool = False,
    verify_signature: bool = False,
    public_key: Any = None,
    null_space_canaries: Optional[Sequence[Any]] = None,
    null_space_rank: int = 4,
    distill_prompts: Optional[Sequence[Any]] = None,
    steps: int = 12,
    lr: float = 3e-4,
    lambda_perp: float = 0.5,
    merge_weights: bool = True,
    ledger_path: Optional[Union[str, Path]] = None,
) -> AssimilationReport:
    """
    Assimilates a verified `.starbody` cartridge directly into `model` weights or PEFT LoRA adapters:
      - `mode="weight_fold"`: closed-form rank-k orthogonal weight fold (<1s, zero data required)
      - `mode="lora_export"`: writes standard HuggingFace PEFT `adapter_model.safetensors` + `adapter_config.json`
      - `mode="self_distill"`: KL + hidden-MSE + E_perp-regularized self-distillation for dynamic gates
    """
    enforce_precision_and_seed(20261117)
    mode_key = str(mode).lower().strip()
    if mode_key not in ("weight_fold", "lora_export", "self_distill"):
        raise ValueError(f"Unsupported assimilate mode '{mode}'. Choose from 'weight_fold', 'lora_export', 'self_distill'.")

    ver = verify_cartridge(cartridge_path, public_key=public_key, require_signature=verify_signature)
    is_quant, is_disp = is_quantized_or_dispatched(model)
    if mode_key == "weight_fold" and is_quant:
        raise ValueError(
            "Cannot execute `weight_fold` directly onto packed quantized weights; "
            "use `mode='lora_export'` or `mode='self_distill'` with `merge_weights=False` instead."
        )

    if mode_key == "lora_export" or (mode_key == "self_distill" and not merge_weights):
        work_model = model
    else:
        work_model = model if inplace else copy.deepcopy(model)
        if not inplace and not is_disp:
            src_dev = HuggingFaceAdapter._infer_device(model)
            work_model.to(src_dev)

    work_model.eval()
    work_model.requires_grad_(False)

    adapter = HuggingFaceAdapter(work_model)
    unwrapped = _unwrap_peft_or_wrapper(work_model)
    _ = unwrapped
    expected_d = ver.manifest.get("d_model")
    if expected_d is not None and int(expected_d) != adapter.d_model:
        raise ValueError(f"Model d_model mismatch: cartridge expects {expected_d}, model has {adapter.d_model}.")

    ceiling = float(ver.manifest.get("s_cert_ceiling", 10.0))
    chosen_dose = float(ver.manifest.get("recommended_dose_s", min(0.1, ceiling))) if dose_s is None else float(dose_s)
    chosen_dose = max(-ceiling, min(ceiling, chosen_dose))

    u_map, _, _ = _extract_layer_tensors_from_dict(ver.tensors)
    layers = adapter.get_layers()
    target_indices = sorted(idx for idx in u_map if 0 <= idx < len(layers))
    if not target_indices:
        raise ValueError("No matching layer indices between cartridge and model.")

    spec_dict = ver.manifest.get("controller_spec") or {}
    eff_hook_target = str(spec_dict.get("hook_target", "residual")).lower().strip()
    normalize_flag = bool(spec_dict.get("normalize_by_layers", ver.manifest.get("normalize_by_layers", False)))
    layer_weights = compute_layer_weights(
        target_indices,
        schedule=spec_dict.get("layer_schedule", "uniform"),
        normalize_by_layers=normalize_flag,
    )

    linear_targets: Dict[Tuple[int, str], nn.Linear] = {}
    for l_idx in target_indices:
        for sub_name, lin_mod in _find_layer_output_linears(layers[l_idx], adapter.d_model, hook_target=eff_hook_target):
            linear_targets[(l_idx, sub_name)] = lin_mod
    if not linear_targets:
        raise ValueError("No residual-writing nn.Linear submodules found inside target layers.")

    f64_dev = float64_device(adapter.device)
    null_inputs: Dict[Tuple[int, str], torch.Tensor] = {}
    if null_space_canaries:
        null_inputs = _capture_linear_inputs(adapter, linear_targets, list(null_space_canaries))

    out_dir_path: Optional[Path] = Path(output_dir) if output_dir is not None else None
    if out_dir_path is not None:
        out_dir_path.mkdir(parents=True, exist_ok=True)

    adapter_sha: Optional[str] = None
    receipt_path: Optional[Path] = None
    ledger_head: Optional[str] = None
    metrics: Dict[str, Any] = {
        "layer_count": len(target_indices),
        "linear_targets_count": len(linear_targets),
        "hook_target": eff_hook_target,
    }

    if mode_key in ("weight_fold", "lora_export"):
        lora_tensors: Dict[str, torch.Tensor] = {}
        peft_target_names: set[str] = set()
        hook_prefix = adapter.hook_path_prefix()
        max_rank = 1
        max_delta_frob = 0.0

        # Precompute baseline canary outputs on unmodified model for drift check if canaries given
        base_can_out: Optional[torch.Tensor] = None
        if null_space_canaries:
            with torch.no_grad():
                base_can_out = _extract_logits_and_device(adapter.forward_item(null_space_canaries[0]), adapter.device)[0].detach().cpu()

        for (l_idx, sub_name), lin_mod in linear_targets.items():
            eff_s = chosen_dose * float(layer_weights[l_idx])
            b_64, c_64, bias_add_64, r_k = _build_layer_low_rank_factors(ver, l_idx, eff_s, f64_dev)
            max_rank = max(max_rank, r_k)

            w_dev = lin_mod.weight.device
            work_f64_dev = _select_weight_work_device(lin_mod, f64_dev, is_quant)
            b_64_w = b_64.to(device=work_f64_dev, dtype=torch.float64)
            c_64_w = c_64.to(device=work_f64_dev, dtype=torch.float64)
            w_64 = _extract_linear_weight_f64(lin_mod, work_f64_dev)  # [d_model, in_features]
            a_64 = c_64_w.T @ w_64  # [r_k, in_features]
            if null_space_canaries:
                a_64 = _null_space_project_a(a_64, null_inputs.get((l_idx, sub_name)), null_space_rank, work_f64_dev)

            delta_w_64 = b_64_w @ a_64  # [d_model, in_features]
            max_delta_frob = max(max_delta_frob, float(torch.linalg.norm(delta_w_64).item()))

            if mode_key == "weight_fold":
                with torch.no_grad():
                    lin_mod.weight.copy_((w_64 + delta_w_64).to(device=w_dev, dtype=lin_mod.weight.dtype))
                    if lin_mod.bias is not None:
                        b_old_64 = to_float64_safe(lin_mod.bias.detach(), work_f64_dev)
                        b_new_64 = b_old_64 + b_64_w @ (c_64_w.T @ b_old_64)
                        if bias_add_64 is not None:
                            n_sub = sum(1 for (li, _) in linear_targets if li == l_idx)
                            b_new_64 = b_new_64 + (bias_add_64.to(work_f64_dev) / max(1, n_sub))
                        lin_mod.bias.copy_(b_new_64.to(device=lin_mod.bias.device, dtype=lin_mod.bias.dtype))
            else:
                leaf_name = sub_name.split(".")[-1]
                peft_target_names.add(leaf_name)
                key_base = f"base_model.model.{hook_prefix}.{l_idx}.{sub_name}"
                # lora_A: [r, in_features], lora_B: [d_model, r] (clean float32 CPU tensors)
                lora_tensors[f"{key_base}.lora_A.weight"] = a_64.detach().cpu().to(torch.float32).contiguous()
                lora_tensors[f"{key_base}.lora_B.weight"] = b_64_w.detach().cpu().to(torch.float32).contiguous()

        metrics["max_weight_delta_frobenius"] = round(max_delta_frob, 6)
        if base_can_out is not None and mode_key == "weight_fold" and null_space_canaries:
            with torch.no_grad():
                post_can_out = _extract_logits_and_device(adapter.forward_item(null_space_canaries[0]), adapter.device)[0].detach().cpu()
            can_drift = float(torch.linalg.norm((post_can_out - base_can_out).to(torch.float64)).item())
            metrics["canary_output_drift_l2"] = round(can_drift, 6)

        if mode_key == "lora_export":
            if out_dir_path is None:
                raise ValueError("`output_dir` is required when `mode='lora_export'`.")
            adapter_file = out_dir_path / "adapter_model.safetensors"
            safetensors_save_file(lora_tensors, str(adapter_file))
            adapter_sha = hashlib.sha256(adapter_file.read_bytes()).hexdigest()
            adapter_cfg = {
                "peft_type": "LORA",
                "task_type": "CAUSAL_LM",
                "r": int(max_rank),
                "lora_alpha": int(max_rank),
                "lora_dropout": 0.0,
                "bias": "none",
                "fan_in_fan_out": False,
                "target_modules": sorted(peft_target_names),
                "base_model_name_or_path": ver.manifest.get("model_name"),
                "starbody_manifest_sha256": ver.manifest_sha256,
            }
            (out_dir_path / "adapter_config.json").write_text(json.dumps(adapter_cfg, indent=2), encoding="utf-8")
        elif out_dir_path is not None:
            weights_file = out_dir_path / "assimilated_deltas.safetensors"
            saved_w = {
                f"layer_{l_idx}.{sub_name}.weight": lin_mod.weight.detach().cpu().contiguous()
                for (l_idx, sub_name), lin_mod in linear_targets.items()
            }
            safetensors_save_file(saved_w, str(weights_file))
            adapter_sha = hashlib.sha256(weights_file.read_bytes()).hexdigest()

    else:
        # Tier 3: E_perp-regularized Self-Distillation for dynamic CAST/PID controllers
        from starbody.connect import DEFAULT_CANARIES

        items: List[Any] = list(distill_prompts) if distill_prompts else (list(null_space_canaries) if null_space_canaries else list(DEFAULT_CANARIES[:2]))
        if not items:
            raise ValueError("`distill_prompts` cannot be empty for `mode='self_distill'`.")

        # 1. Capture clean baseline activations & Teacher (cartridge-steered) targets under no_grad
        teacher_logits: List[torch.Tensor] = []
        base_acts_by_item: List[Dict[int, torch.Tensor]] = []
        teacher_acts_by_item: List[Dict[int, torch.Tensor]] = []

        with torch.no_grad():
            for item in items:
                base_acts = adapter.capture_activations([item], target_indices)
                base_acts_by_item.append({k: v.detach().cpu().to(torch.float32) for k, v in base_acts.items()})

            with cartridge_context(
                work_model,
                cartridge_path,
                dose_s=chosen_dose,
                guard=False,
                verify_signature=verify_signature,
                public_key=public_key,
            ):
                for item in items:
                    t_acts = adapter.capture_activations([item], target_indices)
                    teacher_acts_by_item.append({k: v.detach().cpu().to(torch.float32) for k, v in t_acts.items()})
                    raw_out = adapter.forward_item(item)
                    t_logits, _ = _extract_logits_and_device(raw_out, adapter.device)
                    teacher_logits.append(t_logits.detach().cpu().to(torch.float32))

        # 2. Attach differentiable float32 LoRA parameters via temporary hooks cleanly inside try...finally
        lora_rank = max(2, min(8, int(ver.manifest.get("rank_k", 4))))
        lora_pairs: Dict[Tuple[int, str], Tuple[nn.Parameter, nn.Parameter]] = {}
        opt_params: List[nn.Parameter] = []
        for key, lin_mod in linear_targets.items():
            p_dev = lin_mod.weight.device
            p_a = nn.Parameter(torch.randn((lora_rank, lin_mod.in_features), dtype=torch.float32, device=p_dev) * 0.01)
            p_b = nn.Parameter(torch.zeros((lin_mod.out_features, lora_rank), dtype=torch.float32, device=p_dev))
            lora_pairs[key] = (p_a, p_b)
            opt_params.extend([p_a, p_b])

        student_acts: Dict[int, torch.Tensor] = {}
        hook_handles: List[Any] = []
        u_cpu_32 = {l_idx: u_map[l_idx].detach().cpu().to(torch.float32) for l_idx in target_indices}

        def _make_lora_hook(p_a: nn.Parameter, p_b: nn.Parameter):
            def _h(_mod: nn.Module, inputs: Tuple[Any, ...], out: Any) -> Any:
                if not inputs or not isinstance(inputs[0], torch.Tensor) or not isinstance(out, torch.Tensor):
                    return out
                x_in = inputs[0].to(torch.float32)
                delta = (x_in @ p_a.T) @ p_b.T
                return out + delta.to(dtype=out.dtype)

            return _h

        def _make_act_capture_hook(l_idx: int):
            def _ah(_mod: nn.Module, _inputs: Tuple[Any, ...], out: Any) -> Any:
                prim = out[0] if isinstance(out, (tuple, list)) else out
                if isinstance(prim, torch.Tensor):
                    student_acts[l_idx] = prim
                return out

            return _ah

        loss_initial: Optional[float] = None
        loss_final: Optional[float] = None
        e_perp_post = 0.0

        try:
            for key, lin_mod in linear_targets.items():
                pa, pb = lora_pairs[key]
                hook_handles.append(lin_mod.register_forward_hook(_make_lora_hook(pa, pb)))
            for l_idx in target_indices:
                hook_handles.append(layers[l_idx].register_forward_hook(_make_act_capture_hook(l_idx)))

            optimizer = torch.optim.AdamW(opt_params, lr=float(lr))
            with torch.enable_grad():
                for step_i in range(max(1, int(steps))):
                    optimizer.zero_grad()
                    total_loss = torch.zeros((), dtype=torch.float32, device=torch.device("cpu"))
                    for idx_it, item in enumerate(items):
                        student_acts.clear()
                        s_raw = adapter.forward_item(item)
                        s_logits, _ = _extract_logits_and_device(s_raw, adapter.device)
                        s_log_cpu = s_logits.cpu().to(torch.float32)
                        t_log_cpu = teacher_logits[idx_it]
                        kl = F.kl_div(
                            F.log_softmax(s_log_cpu, dim=-1),
                            F.softmax(t_log_cpu, dim=-1),
                            reduction="batchmean",
                        )
                        hid_loss = torch.zeros((), dtype=torch.float32)
                        perp_loss = torch.zeros((), dtype=torch.float32)
                        for l_idx in target_indices:
                            s_h = student_acts[l_idx].cpu().to(torch.float32)
                            t_h = teacher_acts_by_item[idx_it][l_idx]
                            b_h = base_acts_by_item[idx_it][l_idx]
                            denom = torch.mean(torch.sum(b_h ** 2, dim=-1)).clamp(min=1.0).detach()
                            hid_loss = hid_loss + torch.mean(torch.sum((s_h - t_h) ** 2, dim=-1)) / denom
                            shift_b = s_h - b_h
                            u_m = u_cpu_32[l_idx]
                            proj_par = (shift_b @ u_m) @ u_m.T
                            shift_perp = shift_b - proj_par
                            perp_loss = perp_loss + torch.mean(torch.sum(shift_perp ** 2, dim=-1)) / denom
                        n_l = float(max(1, len(target_indices)))
                        total_loss = total_loss + kl + (hid_loss / n_l) + float(lambda_perp) * (perp_loss / n_l)

                    total_loss = total_loss / float(len(items))
                    total_loss.backward()
                    optimizer.step()
                    cur_val = float(total_loss.detach().item())
                    if loss_initial is None:
                        loss_initial = cur_val
                    loss_final = cur_val
        finally:
            for h in hook_handles:
                h.remove()

        # Fold learned adapters into weights (or export safetensors)
        lora_tensors_sd: Dict[str, torch.Tensor] = {}
        hook_prefix = adapter.hook_path_prefix()
        peft_targets_sd: set[str] = set()
        with torch.no_grad():
            did_merge = bool(merge_weights and not is_quant)
            for (l_idx, sub_name), lin_mod in linear_targets.items():
                pa, pb = lora_pairs[(l_idx, sub_name)]
                if did_merge:
                    delta_w = (pb.detach() @ pa.detach()).to(device=lin_mod.weight.device, dtype=lin_mod.weight.dtype)
                    lin_mod.weight.add_(delta_w)
                peft_targets_sd.add(sub_name.split(".")[-1])
                key_base = f"base_model.model.{hook_prefix}.{l_idx}.{sub_name}"
                lora_tensors_sd[f"{key_base}.lora_A.weight"] = pa.detach().cpu().to(torch.float32).contiguous()
                lora_tensors_sd[f"{key_base}.lora_B.weight"] = pb.detach().cpu().to(torch.float32).contiguous()

            # Measure post-assimilation E_perp drift vs teacher on item 0 (attach read-only LoRA hooks if unmerged/4-bit)
            probe_l = target_indices[-1]
            eval_handles: List[Any] = []
            try:
                if not did_merge:
                    for key, lin_mod in linear_targets.items():
                        pa_d, pb_d = lora_pairs[key]
                        eval_handles.append(lin_mod.register_forward_hook(_make_lora_hook(pa_d.detach(), pb_d.detach())))
                post_acts = adapter.capture_activations([items[0]], [probe_l])[probe_l].cpu()
            finally:
                for eh in eval_handles:
                    eh.remove()
            diff_p = to_float64_safe(post_acts[:, -1, :] - base_acts_by_item[0][probe_l][:, -1, :], torch.device("cpu"))
            u_64 = to_float64_safe(u_cpu_32[probe_l], torch.device("cpu"))
            dp = diff_p - (diff_p @ u_64) @ u_64.T
            e_perp_post = float(torch.mean(torch.sum(dp ** 2, dim=-1)).item())

        if out_dir_path is not None:
            adapter_file = out_dir_path / "adapter_model.safetensors"
            safetensors_save_file(lora_tensors_sd, str(adapter_file))
            adapter_sha = hashlib.sha256(adapter_file.read_bytes()).hexdigest()
            (out_dir_path / "adapter_config.json").write_text(
                json.dumps({
                    "peft_type": "LORA",
                    "task_type": "CAUSAL_LM",
                    "r": lora_rank,
                    "lora_alpha": lora_rank,
                    "lora_dropout": 0.0,
                    "bias": "none",
                    "target_modules": sorted(peft_targets_sd),
                    "base_model_name_or_path": ver.manifest.get("model_name"),
                    "starbody_manifest_sha256": ver.manifest_sha256,
                }, indent=2),
                encoding="utf-8",
            )

        metrics["distill_steps"] = int(max(1, int(steps)))
        metrics["distill_loss_initial"] = round(float(loss_initial or 0.0), 6)
        metrics["distill_loss_final"] = round(float(loss_final or 0.0), 6)
        metrics["e_perp_post"] = round(e_perp_post, 6)
        metrics["e_perp_eval_mode"] = "merged_weights" if did_merge else "unmerged_adapter_hook"

    target_mod_names = sorted({sub for (_, sub) in linear_targets.keys()})
    receipt_payload = {
        "event_type": "ASSIMILATION_RECEIPT",
        "mode": mode_key,
        "cartridge_manifest_sha256": ver.manifest_sha256,
        "model_name": ver.manifest.get("model_name"),
        "dose_s": chosen_dose,
        "modified_layers": target_indices,
        "target_modules": target_mod_names,
        "null_space_protected": bool(null_space_canaries),
        "adapter_safetensors_sha256": adapter_sha,
        "metrics": metrics,
    }
    if out_dir_path is not None:
        receipt_path = out_dir_path / "assimilation_receipt.json"
        receipt_path.write_text(json.dumps(receipt_payload, indent=2, sort_keys=True), encoding="utf-8")

    if ledger_path is not None:
        lp = Path(ledger_path)
        lp.parent.mkdir(parents=True, exist_ok=True)
        vault = DriveExperimentVault(local_fallback_dir=str(lp.parent))
        vault.ledger_path = lp
        vault._ensure_ledger_initialized()
        ledger_head = vault.append_ledger_entry(
            "ASSIMILATION_RECEIPT",
            f"ASSIMILATE_{mode_key.upper()}_{ver.manifest_sha256[:12]}",
            receipt_payload,
        )

    work_model.eval()
    work_model.requires_grad_(False)
    return AssimilationReport(
        mode=mode_key,
        cartridge_manifest_sha256=ver.manifest_sha256,
        dose_s=chosen_dose,
        modified_layers=target_indices,
        target_modules=target_mod_names,
        output_dir=out_dir_path,
        adapter_safetensors_sha256=adapter_sha,
        receipt_path=receipt_path,
        ledger_head_sha256=ledger_head,
        null_space_protected=bool(null_space_canaries),
        metrics=metrics,
        model=work_model,
    )
