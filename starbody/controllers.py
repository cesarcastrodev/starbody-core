"""
Varied & Customizable Activation Controller Architecture for Starbody / SMP v3.7.

Separates dynamic gating/scheduling from spatial manifold operators while keeping
all specifications 100% JSON + safetensors serializable (zero `pickle`):
  - Spatial Operators: Generalized SO(k) Lie rotation, Householder Reflection (O(k)),
    LEACE closed-form Concept Erasure, Affine ACE / LoReFT, Spherical Slerp, and
    user-registered `@starbody.register_controller` plugins.
  - Dynamic Policies: CASTGate (Conditional Activation Steering), HomeostaticPIDGate
    (closed-loop tokenwise setpoint control), PhaseSchedule (prefill/decode/think/answer),
    layer-depth weight envelopes, and sub-block hook targeting (residual / o_proj / mlp_down).
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
import math
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from smp_core import float64_device, to_float64_safe
from starbody.adapters import BaseModelAdapter, _unwrap_peft_or_wrapper
from starbody.interventions import (
    _VALID_POSITION_MODES,
    AttachedController,
    InterventionKnob,
    _apply_token_mask,
)


CustomControllerFn = Callable[
    [torch.Tensor, torch.Tensor, Union[float, torch.Tensor], Dict[str, Any]],
    torch.Tensor,
]

_CUSTOM_CONTROLLERS: Dict[str, CustomControllerFn] = {}

BUILTIN_OPERATORS: Tuple[str, ...] = (
    "geodesic_so_k",
    "householder",
    "leace_erase",
    "affine_loreft",
    "slerp",
)

BUILTIN_SHORTHANDS: Tuple[str, ...] = (
    "geodesic_so_k",
    "cast_so_k",
    "pid_so_k",
    "householder",
    "leace_erase",
    "affine_loreft",
    "slerp",
)

_VALID_HOOK_TARGETS: Tuple[str, ...] = ("residual", "attn_o_proj", "mlp_down")


def register_controller(
    name: str,
    fn: Optional[CustomControllerFn] = None,
) -> Callable[..., Any]:
    """
    Registers a custom stateless PyTorch controller function under `name`.
    Supports `@starbody.register_controller("my_op")` or `register_controller("my_op", fn)`.
    Signature: `fn(x_slice, u_mat, s_eff, context_dict) -> transformed_x_slice`.
    """
    key = str(name).lower().strip()
    if not key:
        raise ValueError("Controller name must be a non-empty string.")

    def _decorator(target_fn: CustomControllerFn) -> CustomControllerFn:
        if not callable(target_fn):
            raise TypeError(f"Custom controller '{key}' must be callable.")
        _CUSTOM_CONTROLLERS[key] = target_fn
        return target_fn

    if fn is not None:
        return _decorator(fn)
    return _decorator


def list_registered_controllers() -> List[str]:
    """Returns sorted list of built-in and custom registered controller identifiers."""
    return sorted(set(BUILTIN_SHORTHANDS) | set(_CUSTOM_CONTROLLERS.keys()))


@dataclass
class CASTGate:
    """Conditional Activation Steering gate modulated by cosine similarity to `cond_vec`."""

    threshold: float = 0.15
    sharpness: float = 12.0
    per_token: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "threshold": float(self.threshold),
            "sharpness": float(self.sharpness),
            "per_token": bool(self.per_token),
        }

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> Optional["CASTGate"]:
        if not data:
            return None
        return cls(
            threshold=float(data.get("threshold", 0.15)),
            sharpness=float(data.get("sharpness", 12.0)),
            per_token=bool(data.get("per_token", False)),
        )


@dataclass
class HomeostaticPIDGate:
    """Closed-loop PI/PID dose regulator tracking normalized projection along `u_mat[:, 0]`."""

    target_setpoint: float = 0.35
    kp: float = 0.8
    ki: float = 0.15
    kd: float = 0.05
    max_dose: float = 0.50

    def to_dict(self) -> Dict[str, Any]:
        return {
            "target_setpoint": float(self.target_setpoint),
            "kp": float(self.kp),
            "ki": float(self.ki),
            "kd": float(self.kd),
            "max_dose": float(self.max_dose),
        }

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> Optional["HomeostaticPIDGate"]:
        if not data:
            return None
        return cls(
            target_setpoint=float(data.get("target_setpoint", 0.35)),
            kp=float(data.get("kp", 0.8)),
            ki=float(data.get("ki", 0.15)),
            kd=float(data.get("kd", 0.05)),
            max_dose=float(data.get("max_dose", 0.50)),
        )


@dataclass
class PhaseSchedule:
    """Scales intervention strength by prefill/decode step and reasoning phase (`think`/`answer`)."""

    prefill_scale: float = 1.0
    decode_scale: float = 1.0
    think_scale: float = 1.0
    answer_scale: float = 1.0
    step_decay: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "prefill_scale": float(self.prefill_scale),
            "decode_scale": float(self.decode_scale),
            "think_scale": float(self.think_scale),
            "answer_scale": float(self.answer_scale),
            "step_decay": float(self.step_decay),
        }

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> Optional["PhaseSchedule"]:
        if not data:
            return None
        return cls(
            prefill_scale=float(data.get("prefill_scale", 1.0)),
            decode_scale=float(data.get("decode_scale", 1.0)),
            think_scale=float(data.get("think_scale", 1.0)),
            answer_scale=float(data.get("answer_scale", 1.0)),
            step_decay=float(data.get("step_decay", 1.0)),
        )


@dataclass
class ControllerSpec:
    """Declarative JSON-serializable controller pipeline specification for `.starbody` cartridges."""

    operator: str = "geodesic_so_k"
    plane_weights: Optional[List[float]] = None
    layer_schedule: Union[str, Dict[int, float]] = "uniform"
    hook_target: str = "residual"
    position_mode: str = "all"
    normalize_by_layers: bool = True
    cast_gate: Optional[CASTGate] = None
    pid_gate: Optional[HomeostaticPIDGate] = None
    phase_schedule: Optional[PhaseSchedule] = None
    custom_params: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.operator = str(self.operator).lower().strip()
        self.hook_target = str(self.hook_target).lower().strip()
        self.position_mode = str(self.position_mode).lower().strip()
        if self.hook_target not in _VALID_HOOK_TARGETS:
            raise ValueError(f"Unsupported hook_target '{self.hook_target}'. Choose from {_VALID_HOOK_TARGETS}.")
        if self.position_mode not in _VALID_POSITION_MODES:
            raise ValueError(f"Unsupported position_mode '{self.position_mode}'. Choose from {_VALID_POSITION_MODES}.")
        if isinstance(self.layer_schedule, dict):
            self.layer_schedule = {int(k): float(v) for k, v in self.layer_schedule.items()}

    def to_dict(self) -> Dict[str, Any]:
        sched_ser: Union[str, Dict[str, float]]
        if isinstance(self.layer_schedule, dict):
            sched_ser = {str(int(k)): float(v) for k, v in self.layer_schedule.items()}
        else:
            sched_ser = str(self.layer_schedule)
        return {
            "operator": self.operator,
            "plane_weights": [float(w) for w in self.plane_weights] if self.plane_weights is not None else None,
            "layer_schedule": sched_ser,
            "hook_target": self.hook_target,
            "position_mode": self.position_mode,
            "normalize_by_layers": bool(self.normalize_by_layers),
            "cast_gate": self.cast_gate.to_dict() if self.cast_gate is not None else None,
            "pid_gate": self.pid_gate.to_dict() if self.pid_gate is not None else None,
            "phase_schedule": self.phase_schedule.to_dict() if self.phase_schedule is not None else None,
            "custom_params": dict(self.custom_params),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ControllerSpec":
        raw_sched = data.get("layer_schedule", "uniform")
        sched: Union[str, Dict[int, float]]
        if isinstance(raw_sched, dict):
            sched = {int(k): float(v) for k, v in raw_sched.items()}
        else:
            sched = str(raw_sched)
        pw = data.get("plane_weights")
        return cls(
            operator=str(data.get("operator", "geodesic_so_k")),
            plane_weights=[float(w) for w in pw] if pw is not None else None,
            layer_schedule=sched,
            hook_target=str(data.get("hook_target", "residual")),
            position_mode=str(data.get("position_mode", "all")),
            normalize_by_layers=bool(data.get("normalize_by_layers", True)),
            cast_gate=CASTGate.from_dict(data.get("cast_gate")),
            pid_gate=HomeostaticPIDGate.from_dict(data.get("pid_gate")),
            phase_schedule=PhaseSchedule.from_dict(data.get("phase_schedule")),
            custom_params=dict(data.get("custom_params") or {}),
        )

    @classmethod
    def from_shorthand(cls, name: str) -> "ControllerSpec":
        key = str(name).lower().strip()
        if key in ("geodesic_so_k", "geodesic", "so_k"):
            return cls(operator="geodesic_so_k", normalize_by_layers=True)
        if key in ("cast_so_k", "cast"):
            return cls(operator="geodesic_so_k", normalize_by_layers=True, cast_gate=CASTGate())
        if key in ("pid_so_k", "pid", "homeostatic_pid"):
            return cls(operator="geodesic_so_k", normalize_by_layers=True, pid_gate=HomeostaticPIDGate())
        if key in ("householder", "householder_reflection"):
            return cls(operator="householder", normalize_by_layers=False)
        if key in ("leace_erase", "leace", "concept_erasure"):
            return cls(operator="leace_erase", normalize_by_layers=False)
        if key in ("affine_loreft", "loreft", "ace", "affine"):
            return cls(operator="affine_loreft", normalize_by_layers=False)
        if key in ("slerp", "spherical_slerp"):
            return cls(operator="slerp", normalize_by_layers=True)
        if key in _CUSTOM_CONTROLLERS:
            return cls(operator=key, normalize_by_layers=False)
        raise ValueError(f"Unknown controller shorthand or registered operator '{name}'.")


def compute_layer_weights(
    layer_indices: Sequence[int],
    schedule: Union[str, Dict[int, float]] = "uniform",
    normalize_by_layers: bool = True,
) -> Dict[int, float]:
    """Resolves per-layer multiplier weights cleanly from preset envelopes or explicit dict."""
    idx_list = list(layer_indices)
    n = len(idx_list)
    if n == 0:
        return {}

    if isinstance(schedule, dict):
        raw = [float(schedule.get(l_idx, 1.0)) for l_idx in idx_list]
        mean_w = sum(abs(v) for v in raw) / max(n, 1)
        scale = (1.0 / n) if (normalize_by_layers and n > 1 and mean_w > 1e-12) else 1.0
        return {l_idx: raw[i] * scale for i, l_idx in enumerate(idx_list)}

    key = str(schedule).lower().strip()
    if key == "gaussian_mid_band":
        center = 0.5 * (n - 1)
        sigma = max(0.35 * n, 1.0)
        raw = [math.exp(-0.5 * (((i - center) / sigma) ** 2)) for i in range(n)]
    elif key == "linear_ramp":
        raw = [0.4 + 1.2 * (i / max(1, n - 1)) for i in range(n)] if n > 1 else [1.0]
    elif key == "late_peak":
        raw = [0.3 + 1.4 * ((i / max(1, n - 1)) ** 1.5) for i in range(n)] if n > 1 else [1.0]
    else:
        raw = [1.0] * n

    mean_w = sum(raw) / max(n, 1)
    normed = [v / max(mean_w, 1e-12) for v in raw]
    layer_scale = (1.0 / n) if (normalize_by_layers and n > 1) else 1.0
    return {l_idx: normed[i] * layer_scale for i, l_idx in enumerate(idx_list)}


def _resolve_subblock_module(layer: nn.Module, hook_target: str) -> nn.Module:
    target = str(hook_target).lower().strip()
    if target == "residual":
        return layer
    if target == "attn_o_proj":
        for attr_path in (
            ("self_attn", "o_proj"),
            ("attention", "dense"),
            ("attn", "c_proj"),
            ("attn", "out_proj"),
            ("self_attention", "dense"),
        ):
            cur: Any = layer
            for part in attr_path:
                cur = getattr(cur, part, None)
                if cur is None:
                    break
            if isinstance(cur, nn.Module):
                return cur
        fc1 = getattr(layer, "fc1", None)
        if isinstance(fc1, nn.Module):
            return fc1
    if target == "mlp_down":
        for attr_path in (
            ("mlp", "down_proj"),
            ("mlp", "dense_4h_to_h"),
            ("mlp", "c_proj"),
            ("feed_forward", "w2"),
            ("fc2",),
        ):
            cur = layer
            for part in attr_path:
                cur = getattr(cur, part, None)
                if cur is None:
                    break
            if isinstance(cur, nn.Module):
                return cur
    return layer


def resolve_target_modules(
    adapter: BaseModelAdapter,
    layer_indices: Sequence[int],
    hook_target: str = "residual",
) -> Dict[int, nn.Module]:
    """Resolves per-layer `nn.Module` targets (residual blocks or sub-blocks like `mlp_down`)."""
    layers = adapter.get_layers()
    _ = _unwrap_peft_or_wrapper(adapter.model) if adapter.model is not None else None
    out: Dict[int, nn.Module] = {}
    for idx in layer_indices:
        if 0 <= idx < len(layers):
            out[idx] = _resolve_subblock_module(layers[idx], hook_target)
    return out


def fit_controller_aux_tensors(
    pos_acts: Dict[int, torch.Tensor],
    neg_acts: Dict[int, torch.Tensor],
    u_parallel_by_layer: Dict[int, torch.Tensor],
    a_skew_by_layer: Dict[int, torch.Tensor],
    spec: ControllerSpec,
) -> Dict[str, torch.Tensor]:
    """
    Calibrates exact float64 auxiliary controller tensors (CAST `cond_vec`, Householder
    reflector, closed-form LEACE `erase_left`/`erase_right`/`erase_mean`, LoReFT affine map,
    and SLERP prototype) without materializing d_model x d_model matrices.
    """
    tensors: Dict[str, torch.Tensor] = {}
    layer_ids = sorted(u_parallel_by_layer.keys())
    if not layer_ids:
        return tensors

    ref_dev = next(iter(u_parallel_by_layer.values())).device
    f64_dev = float64_device(ref_dev)

    for l_idx in layer_ids:
        u_mat = u_parallel_by_layer[l_idx]
        rank_k = int(u_mat.shape[1])
        u_64 = to_float64_safe(u_mat, f64_dev)  # [D, k]

        # Apply optional custom generalized SO(k) plane weights
        if spec.plane_weights is not None:
            a_custom = torch.zeros((rank_k, rank_k), dtype=torch.float64, device=f64_dev)
            n_planes = rank_k // 2
            for m in range(n_planes):
                w = float(spec.plane_weights[m]) if m < len(spec.plane_weights) else 0.0
                a_custom[2 * m, 2 * m + 1] = w
                a_custom[2 * m + 1, 2 * m] = -w
            a_skew_by_layer[l_idx] = a_custom.to(device=ref_dev, dtype=torch.float32).contiguous()

        p_l = pos_acts[l_idx]
        n_l = neg_acts[l_idx]
        p_last = to_float64_safe(p_l[:, -1, :], f64_dev)  # [B_p, D]
        n_last = to_float64_safe(n_l[:, -1, :], f64_dev)  # [B_n, D]

        mu_pos = p_last.mean(dim=0)  # [D]
        mu_neg = n_last.mean(dim=0)  # [D]
        diff_mu = mu_pos - mu_neg  # [D]
        if float(torch.linalg.norm(diff_mu).item()) < 1e-10:
            diff_mu = u_64[:, 0].clone()

        # 1. CAST unit condition vector & Householder reflector vector
        unit_dir = diff_mu / torch.linalg.norm(diff_mu).clamp(min=1e-12)
        tensors[f"layer_{l_idx}.cond_vec"] = unit_dir.to(device=ref_dev, dtype=torch.float32).contiguous()
        tensors[f"layer_{l_idx}.householder_u"] = unit_dir.to(device=ref_dev, dtype=torch.float32).contiguous()

        # 2. Closed-form Woodbury LEACE oblique erasure vectors (exact zero mean diff at s=1.0)
        p_all = to_float64_safe(p_l.reshape(-1, u_64.shape[0]), f64_dev)
        n_all = to_float64_safe(n_l.reshape(-1, u_64.shape[0]), f64_dev)
        all_x = torch.cat([p_all, n_all], dim=0)  # [M, D]
        mu_x = all_x.mean(dim=0)  # [D]
        xc = all_x - mu_x.unsqueeze(0)  # [M, D]
        m_cnt = max(1, int(xc.shape[0]))
        eps_reg = 1e-4
        _, s_svd, vh_svd = torch.linalg.svd(xc.cpu(), full_matrices=False)
        vh_f64 = vh_svd.to(device=f64_dev, dtype=torch.float64)
        s_f64 = s_svd.to(device=f64_dev, dtype=torch.float64)
        eigvals = (s_f64 ** 2) / float(m_cnt)
        # Apply Woodbury identity: (eps*I + V diag(eig) V^T)^{-1} d = d/eps + V diag(1/(eig+eps) - 1/eps) (V^T d)
        v_dot_d = vh_f64 @ diff_mu  # [r]
        inv_diff = (1.0 / (eigvals + eps_reg)) - (1.0 / eps_reg)
        z_vec = (diff_mu / eps_reg) + vh_f64.T @ (inv_diff * v_dot_d)
        denom = float(torch.dot(diff_mu, z_vec).item())
        if denom <= 1e-12 or not math.isfinite(denom):
            p_right = diff_mu / torch.dot(diff_mu, diff_mu).clamp(min=1e-12)
        else:
            p_right = z_vec / denom
        tensors[f"layer_{l_idx}.erase_left"] = diff_mu.to(device=ref_dev, dtype=torch.float32).contiguous()
        tensors[f"layer_{l_idx}.erase_right"] = p_right.to(device=ref_dev, dtype=torch.float32).contiguous()
        tensors[f"layer_{l_idx}.erase_mean"] = mu_neg.to(device=ref_dev, dtype=torch.float32).contiguous()

        # 3. Affine ACE / LoReFT subspace shift parameters
        b_aff = u_64.T @ diff_mu  # [k]
        w_aff = torch.eye(rank_k, dtype=torch.float64, device=f64_dev)
        tensors[f"layer_{l_idx}.affine_w"] = w_aff.to(device=ref_dev, dtype=torch.float32).contiguous()
        tensors[f"layer_{l_idx}.affine_b"] = b_aff.to(device=ref_dev, dtype=torch.float32).contiguous()
        tensors[f"layer_{l_idx}.affine_h0"] = mu_neg.to(device=ref_dev, dtype=torch.float32).contiguous()

        # 4. Spherical SLERP unit prototype
        pos_norm = torch.linalg.norm(mu_pos)
        slerp_proto = (mu_pos / pos_norm.clamp(min=1e-12)) if float(pos_norm.item()) >= 1e-10 else unit_dir
        tensors[f"layer_{l_idx}.slerp_proto"] = slerp_proto.to(device=ref_dev, dtype=torch.float32).contiguous()

    return tensors


class ControllerPipelineKnob(InterventionKnob):
    """
    Unified composable intervention controller running spatial operators (`geodesic_so_k`,
    `householder`, `leace_erase`, `affine_loreft`, `slerp`, or `@register_controller` plugins)
    behind optional CAST, Homeostatic PID, PhaseSchedule, and drift guard gates.
    """

    def __init__(
        self,
        u_parallel_by_layer: Dict[int, torch.Tensor],
        a_skew_by_layer: Dict[int, torch.Tensor],
        spec: Optional[ControllerSpec] = None,
        aux_tensors: Optional[Dict[str, torch.Tensor]] = None,
        guard_fn: Optional[Callable[[int, torch.Tensor, torch.Tensor, AttachedController], None]] = None,
    ) -> None:
        self.u_parallel_by_layer = u_parallel_by_layer
        self.a_skew_by_layer = a_skew_by_layer
        self.spec = spec or ControllerSpec()
        self.aux_tensors = dict(aux_tensors or {})
        self.guard_fn = guard_fn

    def _aux_for_layer(self, l_idx: int, suffix: str) -> Optional[torch.Tensor]:
        return self.aux_tensors.get(f"layer_{l_idx}.{suffix}")

    @contextlib.contextmanager
    def attach(
        self,
        adapter: BaseModelAdapter,
        dose_s: Union[float, Sequence[float], torch.Tensor],
        token_mask: Optional[torch.Tensor] = None,
        position_mode: Optional[str] = None,
    ) -> Iterator[AttachedController]:
        mode = str(position_mode or self.spec.position_mode).lower().strip()
        if mode not in _VALID_POSITION_MODES:
            raise ValueError(f"Unsupported position_mode '{mode}'. Choose from {_VALID_POSITION_MODES}.")

        layers = adapter.get_layers()
        target_indices = sorted(idx for idx in self.u_parallel_by_layer if 0 <= idx < len(layers))
        if not target_indices:
            raise ValueError("No matching layer indices between ControllerPipelineKnob and adapter.")

        layer_weights = compute_layer_weights(
            target_indices,
            schedule=self.spec.layer_schedule,
            normalize_by_layers=self.spec.normalize_by_layers,
        )
        modules_by_layer = resolve_target_modules(adapter, target_indices, hook_target=self.spec.hook_target)

        init_dose: Union[float, Sequence[float], torch.Tensor] = (
            float(dose_s) if isinstance(dose_s, (int, float)) else dose_s
        )
        ctrl = AttachedController(active_dose_s=init_dose, layer_indices=target_indices)
        handles: List[Any] = []

        # Per-(layer, device, dtype) staged caches
        vec_cache: Dict[Tuple[str, int, torch.device, torch.dtype], torch.Tensor] = {}
        a64_cache: Dict[Tuple[int, torch.device], torch.Tensor] = {}
        rot_cache: Dict[Tuple[int, float, torch.device, torch.dtype], torch.Tensor] = {}
        pid_state: Dict[int, Dict[str, float]] = {l_idx: {"integral": 0.0, "prev_err": 0.0, "decode_steps": 0} for l_idx in target_indices}
        step_counter: Dict[int, int] = {l_idx: 0 for l_idx in target_indices}

        def _stage(tag: str, src: torch.Tensor, l_idx: int, dev: torch.device, out_dtype: torch.dtype) -> torch.Tensor:
            key = (tag, l_idx, dev, out_dtype)
            if key not in vec_cache:
                vec_cache[key] = src.detach().to(device=dev, dtype=out_dtype).contiguous()
            return vec_cache[key]

        def _get_a64(l_idx: int, f64_dev: torch.device) -> torch.Tensor:
            key = (l_idx, f64_dev)
            if key not in a64_cache:
                a64_cache[key] = self.a_skew_by_layer[l_idx].detach().to(device=f64_dev, dtype=torch.float64).contiguous()
            return a64_cache[key]

        def _get_scalar_rot(l_idx: int, eff_s: float, dev: torch.device, out_dtype: torch.dtype) -> torch.Tensor:
            key = (l_idx, eff_s, dev, out_dtype)
            if key not in rot_cache:
                f64_dev = float64_device(dev)
                a_64 = _get_a64(l_idx, f64_dev)
                rot_64 = torch.matrix_exp(float(eff_s) * a_64)
                rot_cache[key] = rot_64.to(device=dev, dtype=out_dtype).contiguous()
            return rot_cache[key]

        def _compute_phase_mult(l_idx: int, x: torch.Tensor) -> float:
            ps = self.spec.phase_schedule
            if ps is None:
                return 1.0
            is_decode = x.ndim >= 3 and x.shape[1] == 1
            mult = float(ps.decode_scale) if is_decode else float(ps.prefill_scale)
            if is_decode:
                idx_s = step_counter[l_idx]
                mult *= float(ps.step_decay) ** idx_s
                step_counter[l_idx] = idx_s + 1
            if ctrl.current_phase == "think":
                mult *= float(ps.think_scale)
            elif ctrl.current_phase == "answer":
                mult *= float(ps.answer_scale)
            return mult

        def _compute_pid_dose(l_idx: int, x_slice: torch.Tensor, u_mat: torch.Tensor) -> float:
            pg = self.spec.pid_gate
            assert pg is not None
            x_last = x_slice[:, -1, :] if x_slice.ndim == 3 else x_slice  # [batch, D]
            u0 = u_mat[:, 0]  # [D]
            x_norm = torch.linalg.norm(x_last.to(torch.float32), dim=-1).clamp(min=1e-12)
            dot = (x_last.to(torch.float32) @ u0.to(torch.float32)) / x_norm
            y_val = float(dot.mean().item())
            err = float(pg.target_setpoint) - y_val
            st = pid_state[l_idx]
            st["integral"] = max(-2.0, min(2.0, st["integral"] + err))
            deriv = err - st["prev_err"]
            st["prev_err"] = err
            raw_u = float(pg.kp) * err + float(pg.ki) * st["integral"] + float(pg.kd) * deriv
            clamped = max(-float(pg.max_dose), min(float(pg.max_dose), raw_u))
            ctrl.gate_telemetry[f"pid_layer_{l_idx}"] = {"y": round(y_val, 5), "err": round(err, 5), "dose": round(clamped, 5)}
            return clamped

        def _compute_cast_mult(l_idx: int, x_slice: torch.Tensor, u_mat: torch.Tensor) -> Optional[torch.Tensor]:
            cg = self.spec.cast_gate
            if cg is None:
                return None
            cond_raw = self._aux_for_layer(l_idx, "cond_vec")
            cond_u = _stage("cond_vec", cond_raw if cond_raw is not None else u_mat[:, 0], l_idx, x_slice.device, x_slice.dtype)
            cond_u = cond_u / torch.linalg.norm(cond_u.to(torch.float32)).clamp(min=1e-12).to(dtype=x_slice.dtype)
            if cg.per_token or x_slice.ndim < 3:
                x_ref = x_slice
            else:
                x_ref = x_slice[:, -1:, :]
            norms = torch.linalg.norm(x_ref.to(torch.float32), dim=-1, keepdim=True).clamp(min=1e-12).to(dtype=x_slice.dtype)
            cos_sim = ((x_ref / norms) @ cond_u).to(torch.float32)  # [B, S] or [B, 1] or [B]
            gate = torch.sigmoid(float(cg.sharpness) * (cos_sim - float(cg.threshold)))  # pure tensor op
            if gate.ndim == 2 and not cg.per_token and x_slice.ndim == 3:
                gate = gate.expand(-1, x_slice.shape[1])
            return gate.to(dtype=x_slice.dtype)  # [B, S] or [B]

        def _apply_spatial_operator(
            x_slice: torch.Tensor,
            u_mat: torch.Tensor,
            l_idx: int,
            base_cur_s: Union[float, Sequence[float], torch.Tensor],
            phase_mult: float,
            cast_gate_t: Optional[torch.Tensor],
        ) -> torch.Tensor:
            op = self.spec.operator
            l_weight = float(layer_weights[l_idx]) * phase_mult
            if abs(l_weight) <= 1e-12:
                return x_slice

            # Resolve scalar vs vector base dose
            is_scalar_base = isinstance(base_cur_s, (int, float)) or (isinstance(base_cur_s, torch.Tensor) and base_cur_s.ndim == 0)

            if is_scalar_base and cast_gate_t is None:
                s_float = (float(base_cur_s.item()) if isinstance(base_cur_s, torch.Tensor) else float(base_cur_s)) * l_weight
                if abs(s_float) <= 1e-12:
                    return x_slice
                return _apply_scalar_op(x_slice, u_mat, l_idx, s_float, op)

            # Build [batch] or [batch, seq_len] dose tensor on x_slice.device
            if is_scalar_base:
                s_scalar = float(base_cur_s.item()) if isinstance(base_cur_s, torch.Tensor) else float(base_cur_s)
                dose_t = torch.full((x_slice.shape[0],), s_scalar * l_weight, dtype=x_slice.dtype, device=x_slice.device)
            else:
                dose_t = torch.as_tensor(base_cur_s, device=x_slice.device, dtype=x_slice.dtype).reshape(-1) * l_weight
                if dose_t.shape[0] != x_slice.shape[0]:
                    raise ValueError(f"Per-row dose length {dose_t.shape[0]} != batch size {x_slice.shape[0]}")

            if cast_gate_t is not None:
                if cast_gate_t.ndim == 2 and x_slice.ndim == 3:
                    dose_full = dose_t.unsqueeze(1) * cast_gate_t  # [B, S]
                else:
                    dose_full = dose_t * (cast_gate_t.squeeze(-1) if cast_gate_t.ndim > 1 else cast_gate_t)  # [B]
            else:
                dose_full = dose_t  # [B]

            return _apply_tensor_dose_op(x_slice, u_mat, l_idx, dose_full, op)

        def _apply_scalar_op(x_slice: torch.Tensor, u_mat: torch.Tensor, l_idx: int, eff_s: float, op: str) -> torch.Tensor:
            if op == "geodesic_so_k":
                rot = _get_scalar_rot(l_idx, eff_s, x_slice.device, x_slice.dtype)
                coeffs = x_slice @ u_mat
                rot_coeffs = coeffs @ rot.T
                return x_slice + (rot_coeffs - coeffs) @ u_mat.T
            if op == "householder":
                h_raw = self._aux_for_layer(l_idx, "householder_u")
                h_u = _stage("householder_u", h_raw if h_raw is not None else u_mat[:, 0], l_idx, x_slice.device, x_slice.dtype)
                h_u = h_u / torch.linalg.norm(h_u.to(torch.float32)).clamp(min=1e-12).to(dtype=x_slice.dtype)
                proj = x_slice @ h_u  # [...]
                return x_slice - (2.0 * eff_s) * proj.unsqueeze(-1) * h_u
            if op == "leace_erase":
                p_left_raw = self._aux_for_layer(l_idx, "erase_left")
                p_right_raw = self._aux_for_layer(l_idx, "erase_right")
                mu_raw = self._aux_for_layer(l_idx, "erase_mean")
                p_l = _stage("erase_left", p_left_raw if p_left_raw is not None else u_mat[:, 0], l_idx, x_slice.device, x_slice.dtype)
                p_r = _stage("erase_right", p_right_raw if p_right_raw is not None else u_mat[:, 0], l_idx, x_slice.device, x_slice.dtype)
                xc = x_slice
                if mu_raw is not None:
                    mu_v = _stage("erase_mean", mu_raw, l_idx, x_slice.device, x_slice.dtype)
                    xc = x_slice - mu_v
                proj_r = xc @ p_r  # [...]
                return x_slice - eff_s * proj_r.unsqueeze(-1) * p_l
            if op == "affine_loreft":
                w_raw = self._aux_for_layer(l_idx, "affine_w")
                b_raw = self._aux_for_layer(l_idx, "affine_b")
                h0_raw = self._aux_for_layer(l_idx, "affine_h0")
                w_mat = _stage("affine_w", w_raw, l_idx, x_slice.device, x_slice.dtype) if w_raw is not None else None
                b_vec = _stage("affine_b", b_raw if b_raw is not None else torch.zeros(u_mat.shape[1]), l_idx, x_slice.device, x_slice.dtype)
                xc = x_slice - _stage("affine_h0", h0_raw, l_idx, x_slice.device, x_slice.dtype) if h0_raw is not None else x_slice
                c_orig = xc @ u_mat  # [..., k]
                c_mapped = (c_orig @ w_mat.T if w_mat is not None else c_orig) + b_vec
                return x_slice + eff_s * ((c_mapped - c_orig) @ u_mat.T)
            if op == "slerp":
                t_val = max(0.0, min(1.0, abs(eff_s)))
                if t_val <= 1e-12:
                    return x_slice
                proto_raw = self._aux_for_layer(l_idx, "slerp_proto")
                v_proto = _stage("slerp_proto", proto_raw if proto_raw is not None else u_mat[:, 0], l_idx, x_slice.device, x_slice.dtype)
                if eff_s < 0:
                    v_proto = -v_proto
                v_proto = v_proto / torch.linalg.norm(v_proto.to(torch.float32)).clamp(min=1e-12).to(dtype=x_slice.dtype)
                r = torch.linalg.norm(x_slice.to(torch.float32), dim=-1, keepdim=True).clamp(min=1e-12)
                x_unit = x_slice.to(torch.float32) / r
                v_f32 = v_proto.to(torch.float32)
                c = torch.clamp((x_unit @ v_f32).unsqueeze(-1), -1.0 + 1e-6, 1.0 - 1e-6)
                theta = torch.acos(c)
                v_perp = v_f32 - c * x_unit
                v_perp_n = torch.linalg.norm(v_perp, dim=-1, keepdim=True).clamp(min=1e-12)
                v_perp_unit = v_perp / v_perp_n
                out_f32 = r * (torch.cos(t_val * theta) * x_unit + torch.sin(t_val * theta) * v_perp_unit)
                return out_f32.to(dtype=x_slice.dtype)
            if op in _CUSTOM_CONTROLLERS:
                ctx_d = {"layer_idx": l_idx, "aux_tensors": self.aux_tensors, "custom_params": self.spec.custom_params}
                return _CUSTOM_CONTROLLERS[op](x_slice, u_mat, eff_s, ctx_d)
            raise ValueError(f"Unsupported controller operator '{op}'.")

        def _apply_tensor_dose_op(x_slice: torch.Tensor, u_mat: torch.Tensor, l_idx: int, dose_t: torch.Tensor, op: str) -> torch.Tensor:
            f64_dev = float64_device(x_slice.device)
            if op == "geodesic_so_k":
                a_64 = _get_a64(l_idx, f64_dev)
                d_flat_64 = dose_t.reshape(-1).to(device=f64_dev, dtype=torch.float64)
                active_64 = torch.abs(d_flat_64) > 1e-12
                if not bool(torch.any(active_64).item()):
                    return x_slice
                rot_64 = torch.matrix_exp(d_flat_64.view(-1, 1, 1) * a_64.unsqueeze(0))  # [M, k, k]
                rot_b = rot_64.to(device=x_slice.device, dtype=x_slice.dtype)
                coeffs = x_slice @ u_mat  # [B, S, k] or [B, k]
                c_flat = coeffs.reshape(-1, u_mat.shape[1]) if dose_t.ndim == 2 else coeffs
                if dose_t.ndim == 1 and x_slice.ndim == 3:
                    rot_coeffs = torch.bmm(coeffs, rot_b.transpose(1, 2))
                elif dose_t.ndim == 1 and x_slice.ndim == 2:
                    rot_coeffs = torch.bmm(coeffs.unsqueeze(1), rot_b.transpose(1, 2)).squeeze(1)
                else:
                    rot_coeffs = torch.bmm(c_flat.unsqueeze(1), rot_b.transpose(1, 2)).squeeze(1).reshape_as(coeffs)
                mask_t = active_64.to(device=x_slice.device, dtype=x_slice.dtype)
                if dose_t.ndim == 2:
                    mask_t = mask_t.reshape(dose_t.shape[0], dose_t.shape[1], 1)
                elif x_slice.ndim == 3:
                    mask_t = mask_t.view(-1, 1, 1)
                else:
                    mask_t = mask_t.view(-1, 1)
                return x_slice + ((rot_coeffs - coeffs) @ u_mat.T) * mask_t

            # Broadcastable elementwise delta ops for householder, leace_erase, affine_loreft, slerp, custom
            s_expand = dose_t.unsqueeze(-1) if (dose_t.ndim == 2 or x_slice.ndim == 2) else dose_t.view(-1, 1, 1)
            unit_step = _apply_scalar_op(x_slice, u_mat, l_idx, 1.0, op)
            if op == "slerp":
                # Blend via exact SLERP weight t per element
                t_clamped = torch.clamp(torch.abs(s_expand).to(torch.float32), 0.0, 1.0)
                proto_raw = self._aux_for_layer(l_idx, "slerp_proto")
                v_proto = _stage("slerp_proto", proto_raw if proto_raw is not None else u_mat[:, 0], l_idx, x_slice.device, x_slice.dtype).to(torch.float32)
                v_proto = v_proto / torch.linalg.norm(v_proto).clamp(min=1e-12)
                r = torch.linalg.norm(x_slice.to(torch.float32), dim=-1, keepdim=True).clamp(min=1e-12)
                x_unit = x_slice.to(torch.float32) / r
                c = torch.clamp((x_unit @ v_proto).unsqueeze(-1), -1.0 + 1e-6, 1.0 - 1e-6)
                theta = torch.acos(c)
                v_perp = v_proto - c * x_unit
                v_perp_unit = v_perp / torch.linalg.norm(v_perp, dim=-1, keepdim=True).clamp(min=1e-12)
                return (r * (torch.cos(t_clamped * theta) * x_unit + torch.sin(t_clamped * theta) * v_perp_unit)).to(dtype=x_slice.dtype)
            if op in _CUSTOM_CONTROLLERS:
                ctx_d = {"layer_idx": l_idx, "aux_tensors": self.aux_tensors, "custom_params": self.spec.custom_params}
                return _CUSTOM_CONTROLLERS[op](x_slice, u_mat, dose_t, ctx_d)
            return x_slice + s_expand * (unit_step - x_slice)

        def _make_hook(l_idx: int) -> Callable[[nn.Module, Any, Any], Any]:
            def _hook(_mod: nn.Module, _inp: Any, out: Any) -> Any:
                def _transform(x: torch.Tensor) -> torch.Tensor:
                    if mode == "prefill_only" and (x.ndim < 3 or x.shape[1] <= 1):
                        return x
                    if mode == "decode_only" and x.ndim >= 3 and x.shape[1] > 1:
                        return x

                    u_mat = _stage("u_parallel", self.u_parallel_by_layer[l_idx], l_idx, x.device, x.dtype)
                    if self.guard_fn is not None:
                        self.guard_fn(l_idx, x, u_mat, ctrl)

                    phase_mult = _compute_phase_mult(l_idx, x)
                    if self.spec.pid_gate is not None:
                        base_cur_s: Union[float, Sequence[float], torch.Tensor] = _compute_pid_dose(l_idx, x, u_mat)
                    else:
                        base_cur_s = ctrl.active_dose_s

                    x_target = x[:, -1:, :] if (mode == "last_token" and x.ndim >= 3 and x.shape[1] > 1) else x
                    cast_t = _compute_cast_mult(l_idx, x_target, u_mat)
                    steered_slice = _apply_spatial_operator(x_target, u_mat, l_idx, base_cur_s, phase_mult, cast_t)

                    if mode == "last_token" and x.ndim >= 3 and x.shape[1] > 1:
                        steered = x.clone()
                        steered[:, -1:, :] = steered_slice
                    else:
                        steered = steered_slice
                    return _apply_token_mask(x, steered, token_mask)

                return adapter.normalize_hook_output(out, _transform)

            return _hook

        try:
            for l_idx in target_indices:
                handles.append(modules_by_layer[l_idx].register_forward_hook(_make_hook(l_idx)))
            yield ctrl
        finally:
            for h in handles:
                h.remove()


class HouseholderReflectionKnob(ControllerPipelineKnob):
    """Exact norm-preserving O(k) Householder reflection across unit normal `u_by_layer`."""

    def __init__(
        self,
        u_by_layer: Dict[int, torch.Tensor],
        guard_fn: Optional[Callable[[int, torch.Tensor, torch.Tensor, AttachedController], None]] = None,
        normalize_by_layers: bool = False,
    ) -> None:
        u_mats: Dict[int, torch.Tensor] = {}
        a_mats: Dict[int, torch.Tensor] = {}
        aux: Dict[str, torch.Tensor] = {}
        for l_idx, vec in u_by_layer.items():
            v64 = to_float64_safe(vec.detach()).reshape(-1)
            unit = (v64 / torch.linalg.norm(v64).clamp(min=1e-12)).to(device=vec.device, dtype=torch.float32)
            # Pad to rank-2 orthonormal columns for shape uniform handling
            e_aux = torch.zeros_like(unit)
            e_aux[0 if abs(float(unit[0].item())) < 0.9 else 1] = 1.0
            e_aux = e_aux - torch.dot(e_aux, unit) * unit
            e_aux = e_aux / torch.linalg.norm(e_aux).clamp(min=1e-12)
            u_mats[l_idx] = torch.stack([unit, e_aux], dim=1)
            a_mats[l_idx] = torch.tensor([[0.0, 1.0], [-1.0, 0.0]], dtype=torch.float32, device=vec.device)
            aux[f"layer_{l_idx}.householder_u"] = unit
        super().__init__(
            u_parallel_by_layer=u_mats,
            a_skew_by_layer=a_mats,
            spec=ControllerSpec(operator="householder", normalize_by_layers=normalize_by_layers),
            aux_tensors=aux,
            guard_fn=guard_fn,
        )


class ConceptErasureKnob(ControllerPipelineKnob):
    """Closed-form LEACE concept erasure knob zeroing target linear probe direction."""

    def __init__(
        self,
        u_parallel_by_layer: Dict[int, torch.Tensor],
        a_skew_by_layer: Dict[int, torch.Tensor],
        erase_tensors: Dict[str, torch.Tensor],
        guard_fn: Optional[Callable[[int, torch.Tensor, torch.Tensor, AttachedController], None]] = None,
    ) -> None:
        super().__init__(
            u_parallel_by_layer=u_parallel_by_layer,
            a_skew_by_layer=a_skew_by_layer,
            spec=ControllerSpec(operator="leace_erase", normalize_by_layers=False),
            aux_tensors=erase_tensors,
            guard_fn=guard_fn,
        )


class AffineSteerKnob(ControllerPipelineKnob):
    """ACE / LoReFT subspace affine transformation knob."""

    def __init__(
        self,
        u_parallel_by_layer: Dict[int, torch.Tensor],
        a_skew_by_layer: Dict[int, torch.Tensor],
        affine_tensors: Dict[str, torch.Tensor],
        guard_fn: Optional[Callable[[int, torch.Tensor, torch.Tensor, AttachedController], None]] = None,
    ) -> None:
        super().__init__(
            u_parallel_by_layer=u_parallel_by_layer,
            a_skew_by_layer=a_skew_by_layer,
            spec=ControllerSpec(operator="affine_loreft", normalize_by_layers=False),
            aux_tensors=affine_tensors,
            guard_fn=guard_fn,
        )


class SphericalSlerpKnob(ControllerPipelineKnob):
    """Exact tokenwise L2-norm-preserving spherical slerp knob toward a calibrated prototype."""

    def __init__(
        self,
        u_parallel_by_layer: Dict[int, torch.Tensor],
        a_skew_by_layer: Dict[int, torch.Tensor],
        slerp_tensors: Dict[str, torch.Tensor],
        guard_fn: Optional[Callable[[int, torch.Tensor, torch.Tensor, AttachedController], None]] = None,
        normalize_by_layers: bool = True,
    ) -> None:
        super().__init__(
            u_parallel_by_layer=u_parallel_by_layer,
            a_skew_by_layer=a_skew_by_layer,
            spec=ControllerSpec(operator="slerp", normalize_by_layers=normalize_by_layers),
            aux_tensors=slerp_tensors,
            guard_fn=guard_fn,
        )
