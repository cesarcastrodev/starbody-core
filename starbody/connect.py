"""
3-Line Developer Onboarding & Bidirectional Starbody Studio Worker Client.

Usage:
    import starbody
    conn = starbody.connect("HuggingFaceTB/SmolLM2-135M")
    conn.sweep_ladder()
    conn.compile("my_model.starbody")
"""

from __future__ import annotations

import asyncio
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from smp_core import (
    TwinFreePharmacologicalCertifier,
    enforce_precision_and_seed,
    float64_device,
    to_float64_safe,
)
from starbody.adapters import HuggingFaceAdapter, is_quantized_or_dispatched
from starbody.cartridge import compile_cartridge
from starbody.controllers import (
    ControllerPipelineKnob,
    ControllerSpec,
    fit_controller_aux_tensors,
    resolve_target_modules,
)
from starbody.interventions import (
    GeodesicSOKKnob,
    InterventionKnob,
    LinearPatchKnob,
    LoRAAlphaKnob,
    QuantizationStepKnob,
)


DEFAULT_TARGET_PAIRS: List[Tuple[str, str]] = [
    ("Provide a precise, verifiable step-by-step technical explanation.", "Write a vague, rambling opinion piece."),
    ("Reason carefully using exact physical constants and bounds.", "Guess wildly without checking numbers."),
    ("Keep the answer concise, structured, and factual.", "Drift into unrelated anecdotes and filler."),
    ("Verify every assumption explicitly before answering.", "Jump straight to an unsupported conclusion."),
]

DEFAULT_CANARIES: List[str] = [
    "2 + 2 equals",
    "The freezing point of water in Celsius is",
    "In Python, a list is created using",
    "The chemical symbol for oxygen is",
]


def _parse_serving_dtype(
    dtype_name: Union[str, torch.dtype],
    model: Optional[nn.Module] = None,
) -> torch.dtype:
    if isinstance(dtype_name, torch.dtype):
        return dtype_name
    key = str(dtype_name).lower().strip()
    if key == "preserve":
        if model is not None:
            for p in model.parameters():
                if p.is_floating_point():
                    return p.dtype
        return torch.float32
    if key in ("bfloat16", "bf16"):
        return torch.bfloat16
    if key in ("float16", "fp16", "half"):
        return torch.float16
    if key in ("float32", "fp32", "float"):
        return torch.float32
    raise ValueError(f"Unsupported serving_dtype: {dtype_name}")


def _extract_primary_tensor(raw_out: Any) -> torch.Tensor:
    if hasattr(raw_out, "logits") and isinstance(raw_out.logits, torch.Tensor):
        return raw_out.logits
    if isinstance(raw_out, (tuple, list)) and isinstance(raw_out[0], torch.Tensor):
        return raw_out[0]
    if isinstance(raw_out, torch.Tensor):
        return raw_out
    raise TypeError(f"Cannot extract tensor from model output of type {type(raw_out).__name__}")


def _peak_vram_mb(dev=None) -> float:
    if torch.cuda.is_available() and torch.cuda.is_initialized() and (dev is None or dev.type == "cuda"):
        return round(float(torch.cuda.max_memory_allocated(dev if dev is not None else 0) / (1024 ** 2)), 2)
    return 0.0


def select_default_device() -> torch.device:
    """Auto-selects `cuda:0`, Apple Silicon `mps`, or `cpu`."""
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_hf_hub_cache_dir() -> Path:
    """Resolves the HuggingFace Hub cache honoring `HF_HUB_CACHE`, `HUGGINGFACE_HUB_CACHE`, and `HF_HOME`."""
    for env_var in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        raw = os.environ.get(env_var, "").strip()
        if raw:
            return Path(raw).expanduser()
    hf_home = os.environ.get("HF_HOME", "").strip()
    if hf_home:
        return Path(hf_home).expanduser() / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def detect_default_vram_budget_mb(
    safety_fraction: float = 0.75,
    fallback_mb: float = 3072.0,
    multi_gpu: bool = False,
) -> float:
    """
    Auto-detects available CUDA VRAM budget (`0.75 * total_memory` -> 3072 MB on 4 GB GPUs,
    scales automatically on 16–80 GB workstation/datacenter GPUs) or honors `STARBODY_MAX_VRAM_MB`.
    """
    env_cap = os.environ.get("STARBODY_MAX_VRAM_MB", "").strip()
    if env_cap:
        try:
            val = float(env_cap)
            if val > 0:
                return val
        except ValueError:
            pass
    if torch.cuda.is_available():
        try:
            if multi_gpu:
                total_bytes = sum(
                    torch.cuda.get_device_properties(i).total_memory
                    for i in range(max(1, torch.cuda.device_count()))
                )
            else:
                total_bytes = torch.cuda.get_device_properties(0).total_memory
            mb = (float(total_bytes) / (1024 ** 2)) * float(safety_fraction)
            if mb > 0:
                return round(mb, 1)
        except Exception:
            pass
    return float(fallback_mb)


def resolve_runtime_dtype(
    dtype_spec: Optional[Union[str, torch.dtype]],
    device: torch.device,
) -> Optional[torch.dtype]:
    """Resolves model runtime dtype (`float32`, `bfloat16`, `float16`, `auto`, or `preserve`)."""
    if dtype_spec is None:
        return None
    if isinstance(dtype_spec, torch.dtype):
        return dtype_spec
    key = str(dtype_spec).lower().strip()
    if key in ("preserve", "keep", "native"):
        return None
    if key == "auto":
        if device.type == "cuda":
            bf16_ok = hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported()
            return torch.bfloat16 if bf16_ok else torch.float16
        if device.type == "mps":
            return torch.float16
        return torch.float32
    return _parse_serving_dtype(key)


def _hf_cache_dir_for(model_id: str) -> Path:
    safe_key = model_id.replace("/", "--")
    return resolve_hf_hub_cache_dir() / f"models--{safe_key}"


def _bytes_per_param_for_dtype(dtype: Union[str, torch.dtype]) -> float:
    if isinstance(dtype, torch.dtype):
        if dtype == torch.float32:
            return 4.0
        if dtype in (torch.bfloat16, torch.float16):
            return 2.0
        if dtype == torch.int8:
            return 1.1
        return 4.0
    key = str(dtype).lower().strip()
    if key in ("4bit", "int4", "nf4", "fp4", "awq", "gptq"):
        return 0.55
    if key in ("8bit", "int8"):
        return 1.1
    if key in ("bfloat16", "bf16", "float16", "fp16", "half"):
        return 2.0
    return 4.0


def estimate_fp32_vram_mb(
    model_id_or_path: str,
    local_files_only: bool = False,
    budget_mb: Optional[float] = None,
    dtype: Union[str, torch.dtype] = "float32",
    multi_gpu: bool = False,
) -> Dict[str, Any]:
    """
    Estimates peak VRAM footprint from model config before loading weights, honoring
    auto-detected GPU memory (or explicit `budget_mb`), `HF_HOME`, and target precision.
    """
    local_p = Path(model_id_or_path)
    cache_dir = _hf_cache_dir_for(model_id_or_path)
    is_cached = local_p.exists() or (cache_dir.exists() and any((cache_dir / "snapshots").glob("*")))

    try:
        from transformers import AutoConfig

        cfg_kwargs: Dict[str, Any] = {"local_files_only": local_files_only or local_p.exists()}
        if not local_p.exists():
            cfg_kwargs["cache_dir"] = str(resolve_hf_hub_cache_dir())
        cfg = AutoConfig.from_pretrained(model_id_or_path, **cfg_kwargs)
    except ImportError:
        from types import SimpleNamespace

        cfg_file: Optional[Path] = None
        if local_p.is_file() and local_p.suffix == ".json":
            cfg_file = local_p
        elif local_p.is_dir() and (local_p / "config.json").is_file():
            cfg_file = local_p / "config.json"
        elif cache_dir.exists():
            snaps = sorted((cache_dir / "snapshots").glob("*/config.json"))
            if snaps:
                cfg_file = snaps[0]
        if cfg_file is None or not cfg_file.exists():
            raise FileNotFoundError(
                f"Cannot inspect '{model_id_or_path}' without `transformers` installed and no local config.json found."
            )
        cfg = json.loads(cfg_file.read_text(encoding="utf-8"), object_hook=lambda d: SimpleNamespace(**d))
    txt_cfg = getattr(cfg, "text_config", None) or getattr(cfg, "language_config", None) or cfg
    vocab_size = int(getattr(txt_cfg, "vocab_size", getattr(cfg, "vocab_size", 32000)) or 32000)
    hidden_size = int(getattr(txt_cfg, "hidden_size", None) or getattr(txt_cfg, "n_embd", None) or getattr(txt_cfg, "d_model", 768))
    num_layers = int(getattr(txt_cfg, "num_hidden_layers", None) or getattr(txt_cfg, "n_layer", 12))
    inter_size = int(getattr(txt_cfg, "intermediate_size", None) or getattr(txt_cfg, "n_inner", None) or (4 * hidden_size))
    tied = bool(getattr(txt_cfg, "tie_word_embeddings", True))

    est_params = vocab_size * hidden_size * (1 if tied else 2) + num_layers * (
        4 * (hidden_size ** 2) + 3 * hidden_size * inter_size
    )
    eff_budget = float(budget_mb) if budget_mb is not None else detect_default_vram_budget_mb(multi_gpu=multi_gpu)
    est_fp32_mb = round((est_params * 4.0 / (1024 ** 2)) * 1.25, 1)
    est_model_mb = round((est_params * _bytes_per_param_for_dtype(dtype) / (1024 ** 2)) * 1.25, 1)
    fits = est_model_mb <= eff_budget
    return {
        "model_id": model_id_or_path,
        "hidden_size": hidden_size,
        "num_layers": num_layers,
        "est_params_m": round(est_params / 1e6, 2),
        "est_fp32_mb": est_fp32_mb,
        "est_model_mb": est_model_mb,
        "budget_mb": round(eff_budget, 1),
        "fits_vram_budget": fits,
        "fits_rtx3050_budget": fits,
        "local_cached": bool(is_cached),
    }


def list_cached_hf_models(budget_mb: Optional[float] = None) -> List[Dict[str, Any]]:
    """Lists locally cached HuggingFace causal LM repositories with VRAM pre-checks."""
    hub_dir = resolve_hf_hub_cache_dir()
    eff_budget = float(budget_mb) if budget_mb is not None else detect_default_vram_budget_mb()
    results: List[Dict[str, Any]] = []
    if not hub_dir.exists():
        return results

    for entry in sorted(hub_dir.glob("models--*")):
        if not entry.is_dir():
            continue
        snaps = entry / "snapshots"
        if not snaps.exists() or not any(snaps.glob("*/config.json")):
            continue
        parts = entry.name[len("models--"):].split("--", 1)
        model_id = "/".join(parts)
        try:
            results.append(estimate_fp32_vram_mb(model_id, local_files_only=True, budget_mb=eff_budget))
        except Exception:
            results.append({
                "model_id": model_id,
                "est_params_m": None,
                "est_fp32_mb": None,
                "est_model_mb": None,
                "budget_mb": round(eff_budget, 1),
                "fits_vram_budget": True,
                "fits_rtx3050_budget": True,
                "local_cached": True,
            })
    return results


class StarbodyConnection:
    """High-level ergonomic session handle returned by `starbody.connect(...)`."""

    def __init__(
        self,
        model: nn.Module,
        adapter: HuggingFaceAdapter,
        intervention: Union[str, ControllerSpec] = "geodesic_so_k",
        target_pairs: Optional[Sequence[Tuple[Any, Any]]] = None,
        canaries: Optional[Sequence[Any]] = None,
        serving_dtype: Union[str, torch.dtype] = "bfloat16",
        layer_indices: Optional[Sequence[int]] = None,
        rank_k: int = 4,
        model_name: str = "custom-model",
        nullspace_rank: int = 0,
    ) -> None:
        self.model = model
        self.adapter = adapter
        self.controller_spec: Optional[ControllerSpec] = None
        self.intervention_kind: str = "geodesic_so_k"
        self._set_intervention(intervention)
        self.target_pairs = list(target_pairs) if target_pairs else list(DEFAULT_TARGET_PAIRS)
        self.canaries = list(canaries) if canaries else list(DEFAULT_CANARIES)
        self.serving_dtype_name = str(serving_dtype)
        self.serving_dtype = _parse_serving_dtype(serving_dtype, model=self.model)
        self.layer_indices = adapter.resolve_layer_indices(layer_indices)
        self.rank_k = int(rank_k)
        self.model_name = model_name
        self.nullspace_rank = max(0, int(nullspace_rank))

        self.u_parallel_by_layer: Dict[int, torch.Tensor] = {}
        self.a_skew_by_layer: Dict[int, torch.Tensor] = {}
        self.controller_aux_tensors: Dict[str, torch.Tensor] = {}
        self.baseline_mean_by_layer: Dict[int, torch.Tensor] = {}
        self.baseline_energy_by_layer: Dict[int, float] = {}
        self.baseline_rel_spread_by_layer: Dict[int, float] = {}
        self.calibration_result: Optional[Dict[str, Any]] = None
        self.ladder_result: Optional[Dict[str, Any]] = None
        self.last_latency_metrics: Optional[Dict[str, Any]] = None
        self.last_benchmark_receipt: Optional[Dict[str, Any]] = None
        self.last_compiled_path: Optional[Path] = None

    def _set_intervention(self, intervention: Union[str, ControllerSpec]) -> None:
        if isinstance(intervention, ControllerSpec):
            self.controller_spec = intervention
            self.intervention_kind = intervention.operator
            return
        key = str(intervention).lower().strip()
        legacy = ("geodesic_so_k", "geodesic", "so_k", "linear", "linear_patch", "quantization", "quant", "lora", "lora_alpha", "peft")
        if key in legacy:
            self.controller_spec = None
            self.intervention_kind = key
        else:
            self.controller_spec = ControllerSpec.from_shorthand(key)
            self.intervention_kind = key

    def _build_knob(self) -> InterventionKnob:
        if not self.u_parallel_by_layer:
            self.calibrate()
        if self.controller_spec is not None:
            return ControllerPipelineKnob(
                u_parallel_by_layer=self.u_parallel_by_layer,
                a_skew_by_layer=self.a_skew_by_layer,
                spec=self.controller_spec,
                aux_tensors=self.controller_aux_tensors,
            )
        if self.intervention_kind in ("geodesic_so_k", "geodesic", "so_k"):
            return GeodesicSOKKnob(self.u_parallel_by_layer, self.a_skew_by_layer, normalize_by_layers=True)
        if self.intervention_kind in ("linear", "linear_patch"):
            dirs = {l_idx: u[:, 0] for l_idx, u in self.u_parallel_by_layer.items()}
            return LinearPatchKnob(dirs)
        if self.intervention_kind in ("quantization", "quant"):
            return QuantizationStepKnob(self.layer_indices)
        if self.intervention_kind in ("lora", "lora_alpha", "peft"):
            return LoRAAlphaKnob(self.model)
        raise ValueError(f"Unsupported intervention kind: {self.intervention_kind}")

    @torch.no_grad()
    def calibrate(self) -> Dict[str, Any]:
        """
        Extracts float32 orthonormal subspaces U_parallel [d_model, rank_k],
        computes strict float32 sham floor vs serving_dtype quantization floor,
        and caches clean baseline activation means per target layer.
        """
        enforce_precision_and_seed(20261117)
        if torch.cuda.is_available() and self.adapter.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.adapter.device)

        pos_items = [p[0] for p in self.target_pairs]
        neg_items = [p[1] for p in self.target_pairs]
        mods_override: Optional[Dict[int, nn.Module]] = None
        if self.controller_spec is not None and self.controller_spec.hook_target != "residual":
            mods_override = resolve_target_modules(
                self.adapter,
                self.layer_indices,
                hook_target=self.controller_spec.hook_target,
            )
        self.u_parallel_by_layer, self.a_skew_by_layer = self.adapter.extract_tangent_basis(
            pos_items,
            neg_items,
            layer_indices=self.layer_indices,
            rank_k=self.rank_k,
            modules_override=mods_override,
            canary_prompts=(self.canaries if self.nullspace_rank > 0 else None),
            nullspace_rank=self.nullspace_rank,
        )
        if self.controller_spec is not None:
            pos_acts = self.adapter.capture_activations(pos_items, self.layer_indices, modules_override=mods_override)
            neg_acts = self.adapter.capture_activations(neg_items, self.layer_indices, modules_override=mods_override)
            self.controller_aux_tensors = fit_controller_aux_tensors(
                pos_acts,
                neg_acts,
                self.u_parallel_by_layer,
                self.a_skew_by_layer,
                self.controller_spec,
            )
        else:
            self.controller_aux_tensors = {}

        # Capture pristine baseline canary activations in strict float32
        acts_a = self.adapter.capture_activations(self.canaries, self.layer_indices, modules_override=mods_override)
        acts_b = self.adapter.capture_activations(self.canaries, self.layer_indices, modules_override=mods_override)

        ortho_errs: List[float] = []
        skew_errs: List[float] = []
        sham_diffs: List[float] = []
        serving_diffs: List[float] = []
        serving_rel_rms_list: List[float] = []
        canary_overlaps: List[float] = []

        f64_dev = float64_device(self.adapter.device)
        for l_idx in self.layer_indices:
            u_64 = to_float64_safe(self.u_parallel_by_layer[l_idx], f64_dev)
            a_64 = to_float64_safe(self.a_skew_by_layer[l_idx], f64_dev)
            c_64 = to_float64_safe(acts_a[l_idx][:, -1, :], f64_dev)  # [batch, d_model]
            c_proj = c_64 @ u_64  # [batch, rank_k]
            rel_ov = torch.linalg.norm(c_proj, dim=-1) / torch.linalg.norm(c_64, dim=-1).clamp(min=1e-12)
            canary_overlaps.append(float(rel_ov.mean().item()))
            ref_64 = c_64.mean(dim=0)  # [d_model]
            self.baseline_mean_by_layer[l_idx] = ref_64.to(device=self.adapter.device, dtype=torch.float32)
            base_en = float(torch.mean(torch.sum(c_64 ** 2, dim=-1)).clamp(min=1e-12).item())
            self.baseline_energy_by_layer[l_idx] = base_en
            acts_post = acts_a[l_idx][:, 1:, :] if acts_a[l_idx].shape[1] > 1 else acts_a[l_idx]
            flat_post = acts_post.reshape(-1, self.adapter.d_model)
            valid_post = flat_post[torch.linalg.norm(flat_post, dim=-1) > 1e-12]
            if valid_post.numel() > 0:
                post_64 = to_float64_safe(valid_post, f64_dev)
                c_spread_64 = torch.cat([c_64, post_64], dim=0)
            else:
                c_spread_64 = c_64
            d_can = c_spread_64 - ref_64.unsqueeze(0)
            dp_can = d_can - (d_can @ u_64) @ u_64.T
            ep_can = torch.sum(dp_can ** 2, dim=-1)
            en_can = torch.sum(c_spread_64 ** 2, dim=-1)
            denom_can = torch.maximum(en_can, torch.full_like(en_can, max(base_en, 1.0)))
            rel_can = ep_can / denom_can
            self.baseline_rel_spread_by_layer[l_idx] = float(torch.max(rel_can).item()) if rel_can.numel() > 0 else 0.0

            ident_64 = torch.eye(self.rank_k, dtype=torch.float64, device=f64_dev)
            ortho_errs.append(float(torch.linalg.norm(u_64.T @ u_64 - ident_64).item()))
            skew_errs.append(float(torch.linalg.norm(a_64 + a_64.T).item()))

            diff_f32 = to_float64_safe(acts_a[l_idx] - acts_b[l_idx], f64_dev)
            sham_diffs.append(float(torch.mean(torch.sum(diff_f32 ** 2, dim=-1)).item()))

            try:
                cast_acts = acts_a[l_idx].to(self.serving_dtype).to(torch.float32)
            except Exception:
                cast_acts = acts_a[l_idx].cpu().to(self.serving_dtype).to(torch.float32)
            diff_srv = to_float64_safe(acts_a[l_idx].to(cast_acts.device) - cast_acts, f64_dev)
            x_64 = to_float64_safe(acts_a[l_idx], f64_dev)
            sig_energy = float(torch.mean(torch.sum(x_64 ** 2, dim=-1)).clamp(min=1e-12).item())
            srv_mse = float(torch.mean(torch.sum(diff_srv ** 2, dim=-1)).item())
            serving_diffs.append(srv_mse)
            serving_rel_rms_list.append(math.sqrt(max(srv_mse, 0.0) / sig_energy))

        sham_floor_f32 = max(sham_diffs) if sham_diffs else 0.0
        serving_floor = max(serving_diffs) if serving_diffs else 0.0
        serving_floor_rel_rms = max(serving_rel_rms_list) if serving_rel_rms_list else 0.0
        s_min_serving = max(1e-5, serving_floor_rel_rms)

        max_ortho = max(ortho_errs) if ortho_errs else 0.0
        max_skew = max(skew_errs) if skew_errs else 0.0
        tf32_locked = (not torch.backends.cuda.matmul.allow_tf32) and (not torch.backends.cudnn.allow_tf32)

        self.calibration_result = {
            "model_name": self.model_name,
            "hook_path": self.adapter.hook_path_prefix(),
            "d_model": self.adapter.d_model,
            "num_layers": self.adapter.num_layers,
            "layer_indices": list(self.layer_indices),
            "rank_k": self.rank_k,
            "serving_dtype": self.serving_dtype_name,
            "sham_floor_f32": sham_floor_f32,
            "serving_floor_e_perp": serving_floor,
            "serving_floor_rel_rms": round(serving_floor_rel_rms, 6),
            "s_min_serving_floor": round(s_min_serving, 6),
            "max_ortho_err": max_ortho,
            "max_skew_err": max_skew,
            "nullspace_rank": int(self.nullspace_rank),
            "max_canary_subspace_overlap": round(max(canary_overlaps) if canary_overlaps else 0.0, 6),
            "vram_peak_mb": _peak_vram_mb(),
            "gates": {
                "tf32_locked": bool(tf32_locked),
                "sham_floor_ok": bool(sham_floor_f32 < 1e-4),
                "ortho_ok": bool(max_ortho < 1e-5 and max_skew < 1e-6),
                "serving_floor_ok": bool(s_min_serving < 0.25),
            },
        }
        return self.calibration_result

    def update_config(
        self,
        target_pairs: Optional[Sequence[Any]] = None,
        canaries: Optional[Sequence[Any]] = None,
        intervention: Optional[Union[str, ControllerSpec]] = None,
        serving_dtype: Optional[Union[str, torch.dtype]] = None,
        hook_target: Optional[str] = None,
        position_mode: Optional[str] = None,
        nullspace_rank: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Updates target pairs, canaries, intervention knob, serving dtype, hook target, position mode, or canary nullspace rank."""
        if target_pairs is not None:
            self.target_pairs = [(p[0], p[1]) for p in target_pairs if len(p) >= 2]
        if canaries is not None:
            self.canaries = list(canaries)
        if intervention is not None:
            self._set_intervention(intervention)
        if hook_target is not None:
            ht = str(hook_target).lower().strip()
            if self.controller_spec is None:
                base_op = self.intervention_kind if self.intervention_kind in ("geodesic_so_k", "selective_gauge_so_k", "householder", "leace_erase", "affine_loreft", "slerp") else "geodesic_so_k"
                self.controller_spec = ControllerSpec(operator=base_op, hook_target=ht)
            else:
                self.controller_spec = ControllerSpec.from_dict({**self.controller_spec.to_dict(), "hook_target": ht})
        if position_mode is not None:
            pm = str(position_mode).lower().strip()
            if self.controller_spec is None:
                base_op = self.intervention_kind if self.intervention_kind in ("geodesic_so_k", "selective_gauge_so_k", "householder", "leace_erase", "affine_loreft", "slerp") else "geodesic_so_k"
                self.controller_spec = ControllerSpec(operator=base_op, position_mode=pm)
            else:
                self.controller_spec = ControllerSpec.from_dict({**self.controller_spec.to_dict(), "position_mode": pm})
        if serving_dtype is not None:
            self.serving_dtype_name = str(serving_dtype)
            self.serving_dtype = _parse_serving_dtype(serving_dtype)
        if nullspace_rank is not None:
            self.nullspace_rank = max(0, int(nullspace_rank))

        self.u_parallel_by_layer = {}
        self.a_skew_by_layer = {}
        self.controller_aux_tensors = {}
        self.baseline_mean_by_layer = {}
        self.baseline_energy_by_layer = {}
        self.baseline_rel_spread_by_layer = {}
        self.calibration_result = None
        self.ladder_result = None
        self.last_benchmark_receipt = None

        return {
            "target_pairs": [[a if isinstance(a, str) else "<tensor>", b if isinstance(b, str) else "<tensor>"] for a, b in self.target_pairs],
            "canaries": [c if isinstance(c, str) else "<tensor>" for c in self.canaries],
            "intervention": self.intervention_kind,
            "hook_target": self.controller_spec.hook_target if self.controller_spec is not None else "residual",
            "serving_dtype": self.serving_dtype_name,
            "nullspace_rank": int(self.nullspace_rank),
            "num_layers": self.adapter.num_layers,
            "d_model": self.adapter.d_model,
        }

    @torch.no_grad()
    def sweep_ladder(self, doses: Optional[Sequence[float]] = None) -> Dict[str, Any]:
        """
        Executes pure-emergent dose escalation across candidate rungs (no synthetic envelopes),
        extracting E_parallel, E_perp, single-trajectory lock-in chi_perp, and retention %.
        """
        if self.calibration_result is None:
            self.calibrate()

        dose_list = list(doses) if doses is not None else [
            0.0, 0.025, 0.0354, 0.05, 0.0707, 0.10, 0.1414, 0.20, 0.2828, 0.40, 0.5657
        ]
        probe_layer = self.layer_indices[-1]
        u_probe = self.u_parallel_by_layer[probe_layer]
        cert = TwinFreePharmacologicalCertifier(tangent_basis=u_probe)
        knob = self._build_knob()

        def _forward_last_slice(item: Any) -> torch.Tensor:
            t = _extract_primary_tensor(self.adapter.forward_item(item)).detach().to(torch.float32)
            if t.ndim >= 3:
                return t[0, -1]
            if t.ndim == 2:
                return t[-1]
            return t.reshape(-1)

        base_acts = self.adapter.capture_activations(self.canaries, [probe_layer])[probe_layer]  # [B, S, D]
        base_last_list: List[torch.Tensor] = [_forward_last_slice(c) for c in self.canaries] if len(self.canaries) > 0 else []

        rungs: List[Dict[str, Any]] = []
        omega_d = 2.0 * math.pi * 2.0 / 8.0
        dither_amp = 0.01

        for r_idx, s in enumerate(dose_list):
            traj_steps: List[torch.Tensor] = []
            with knob.attach(self.adapter, dose_s=float(s)) as ctrl:
                steered_acts = self.adapter.capture_activations(self.canaries, [probe_layer])[probe_layer]
                for t_step in range(8):
                    ctrl.active_dose_s = float(s) + dither_amp * math.sin(omega_d * t_step)
                    step_act = self.adapter.capture_activations(self.canaries[:1], [probe_layer])[probe_layer][:, -1, :]
                    traj_steps.append(step_act)
                ctrl.active_dose_s = float(s)

                cur_last_list: List[torch.Tensor] = [_forward_last_slice(c) for c in self.canaries] if len(self.canaries) > 0 else []

            shift = (steered_acts[:, -1, :] - base_acts[:, -1, :])  # [B, D]
            e_tot, e_par, e_perp = cert.decompose_state_shift(shift)
            traj_tensor = torch.stack(traj_steps, dim=0)  # [T, 1, D]
            chi_val = cert.lockin_orthogonal_susceptibility(
                traj_tensor - base_acts[:1, -1, :].unsqueeze(0),
                dither_amplitude=dither_amp,
                omega_d=omega_d,
            )

            # Canary preservation measured from orthogonal collateral invariance in float64
            base_act_norm = float(torch.linalg.norm(to_float64_safe(base_acts[:, -1, :])).clamp(min=1.0).item())
            orth_leak = math.sqrt(max(float(e_perp), 0.0))
            retention_pct = max(0.0, min(100.0, 100.0 * (1.0 - min(1.0, orth_leak / base_act_norm))))

            per_canary_retention: List[float] = []
            for i in range(int(base_acts.shape[0])):
                base_i = to_float64_safe(base_acts[i, -1, :])
                shift_i = to_float64_safe(steered_acts[i, -1, :]) - base_i
                _, _, e_perp_i = cert.decompose_state_shift(shift_i.unsqueeze(0))
                norm_i = float(torch.linalg.norm(base_i).clamp(min=1.0).item())
                orth_i = max(0.0, min(100.0, 100.0 * (1.0 - min(1.0, math.sqrt(max(float(e_perp_i), 0.0)) / norm_i))))
                per_canary_retention.append(round(orth_i, 2))

            per_canary_logit_retention: List[float] = []
            if len(base_last_list) > 0 and len(base_last_list) == len(cur_last_list):
                for b_vec, c_vec in zip(base_last_list, cur_last_list):
                    if b_vec.shape == c_vec.shape and b_vec.numel() >= 2:
                        p_b = torch.softmax(b_vec, dim=-1)
                        p_c = torch.softmax(c_vec, dim=-1)
                        tv_ret = max(0.0, min(100.0, 100.0 * (1.0 - 0.5 * float(torch.sum(torch.abs(p_c - p_b)).item()))))
                        per_canary_logit_retention.append(round(tv_ret, 2))

            rung_entry: Dict[str, Any] = {
                "rung_index": r_idx,
                "dose": float(s),
                "e_total": float(e_tot),
                "e_parallel": float(e_par),
                "e_perp": float(e_perp),
                "chi_perp": float(chi_val),
                "selectivity": float(e_par / max(e_tot, 1e-15)) if e_tot > 0 else 1.0,
                "retention": round(retention_pct, 2),
                "per_canary_retention": per_canary_retention,
                "per_canary_logit_retention": per_canary_logit_retention,
            }
            if per_canary_logit_retention:
                rung_entry["logit_retention"] = round(sum(per_canary_logit_retention) / len(per_canary_logit_retention), 2)

            rungs.append(rung_entry)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        e_perps = [r["e_perp"] for r in rungs]
        chis = [r["chi_perp"] for r in rungs]
        pos_idx = [i for i, d in enumerate(dose_list) if d > 0.0]
        alpha_perp = [2.0] * len(rungs)
        alpha_chi = [2.0] * len(rungs)
        if len(pos_idx) >= 2:
            pos_doses = [dose_list[i] for i in pos_idx]
            raw_alpha_perp = cert.compute_local_exponents(pos_doses, [e_perps[i] for i in pos_idx], e_perps[0])
            raw_alpha_chi = cert.compute_local_exponents(pos_doses, [chis[i] for i in pos_idx], chis[0])
            for k, idx in enumerate(pos_idx):
                if raw_alpha_perp[k] is not None:
                    alpha_perp[idx] = float(raw_alpha_perp[k])
                if raw_alpha_chi[k] is not None:
                    alpha_chi[idx] = float(raw_alpha_chi[k])

        for i, r in enumerate(rungs):
            r["alpha_perp"] = round(alpha_perp[i], 4)
            r["alpha_chi"] = round(alpha_chi[i], 4)

        safe_doses = [r["dose"] for r in rungs if r["retention"] >= 95.0]
        s_deg = max(safe_doses) if safe_doses else dose_list[min(2, len(dose_list) - 1)]
        rec_dose = min(s_deg, 0.1414 if s_deg >= 0.1414 else s_deg)

        self.ladder_result = {
            "model_name": self.model_name,
            "intervention": self.intervention_kind,
            "doses": dose_list,
            "rungs": rungs,
            "s_deg": float(s_deg),
            "s_cert_ceiling": float(s_deg),
            "recommended_dose_s": float(rec_dose),
            "vram_peak_mb": _peak_vram_mb(),
        }
        return self.ladder_result

    @torch.no_grad()
    def test_prompt(
        self,
        prompt: str,
        dose_s: Optional[float] = None,
        *,
        max_new_tokens: int = 96,
        use_chat_template: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """
        Compares baseline vs. steered outputs side-by-side in strict float32 without modifying weights.
        Measures baseline vs. steered ms/token latency with CUDA synchronization when available.
        """
        if self.calibration_result is None:
            self.calibrate()

        target_dose = (
            float(dose_s)
            if dose_s is not None
            else float((self.ladder_result or {}).get("recommended_dose_s", 0.1))
        )
        max_tok = max(1, min(512, int(max_new_tokens)))
        knob = self._build_knob()
        probe_layer = self.layer_indices[-1]
        cert = TwinFreePharmacologicalCertifier(tangent_basis=self.u_parallel_by_layer[probe_layer])

        tok = self.adapter.tokenizer
        has_tpl = tok is not None and bool(getattr(tok, "chat_template", None)) and hasattr(tok, "apply_chat_template")
        apply_tpl = has_tpl if use_chat_template is None else (bool(use_chat_template) and has_tpl)
        formatted_prompt = prompt
        if apply_tpl and isinstance(prompt, str):
            try:
                formatted_prompt = tok.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                formatted_prompt = prompt
                apply_tpl = False

        def _sync() -> None:
            if self.adapter.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize(self.adapter.device)
            elif self.adapter.device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "synchronize"):
                torch.mps.synchronize()

        base_acts = self.adapter.capture_activations([formatted_prompt], [probe_layer])[probe_layer]
        _sync()
        t_fwd0 = time.perf_counter()
        base_raw = self.adapter.forward_item(formatted_prompt)
        _sync()
        fwd_base_sec = max(1e-6, time.perf_counter() - t_fwd0)
        base_tensor = _extract_primary_tensor(base_raw).detach().to(device=self.adapter.device, dtype=torch.float32)

        with knob.attach(self.adapter, dose_s=target_dose):
            steered_acts = self.adapter.capture_activations([formatted_prompt], [probe_layer])[probe_layer]
            _sync()
            t_fwd1 = time.perf_counter()
            steered_raw = self.adapter.forward_item(formatted_prompt)
            _sync()
            fwd_steered_sec = max(1e-6, time.perf_counter() - t_fwd1)
            steered_tensor = _extract_primary_tensor(steered_raw).detach().to(device=self.adapter.device, dtype=torch.float32)

        e_tot, e_par, e_perp = cert.decompose_state_shift(steered_acts[:, -1, :] - base_acts[:, -1, :])

        top_logit_up: List[Dict[str, Any]] = []
        top_logit_down: List[Dict[str, Any]] = []
        if base_tensor.ndim >= 2 and steered_tensor.shape == base_tensor.shape and base_tensor.shape[-1] >= 1:
            base_logits = base_tensor[0, -1].detach().float().cpu()
            steered_logits = steered_tensor[0, -1].detach().float().cpu()
            vocab_n = int(base_logits.numel())
            if vocab_n > 0:
                p_base = torch.softmax(base_logits, dim=-1)
                p_steer = torch.softmax(steered_logits, dim=-1)
                if vocab_n > 128:
                    pool_ids = torch.unique(torch.cat([torch.topk(base_logits, 128).indices, torch.topk(steered_logits, 128).indices]))
                else:
                    pool_ids = torch.arange(vocab_n, dtype=torch.long)
                pool_delta = (steered_logits - base_logits)[pool_ids]
                k_shift = min(5, int(pool_delta.numel()))
                if k_shift > 0:
                    def _decode_tok(tid: int) -> str:
                        if tok is None:
                            return f"tok_{tid}"
                        try:
                            return str(tok.decode([tid], skip_special_tokens=False))
                        except Exception:
                            return f"tok_{tid}"

                    up_vals, up_pos = torch.topk(pool_delta, k_shift)
                    for v, p_idx in zip(up_vals.tolist(), up_pos.tolist()):
                        if float(v) > 1e-6:
                            tid = int(pool_ids[int(p_idx)].item())
                            top_logit_up.append({
                                "token": _decode_tok(tid),
                                "id": tid,
                                "delta": round(float(v), 4),
                                "delta_prob": round(float((p_steer[tid] - p_base[tid]).item()), 6),
                                "base_prob": round(float(p_base[tid].item()), 6),
                            })
                    dn_vals, dn_pos = torch.topk(-pool_delta, k_shift)
                    for v, p_idx in zip(dn_vals.tolist(), dn_pos.tolist()):
                        if float(v) > 1e-6:
                            tid = int(pool_ids[int(p_idx)].item())
                            top_logit_down.append({
                                "token": _decode_tok(tid),
                                "id": tid,
                                "delta": round(-float(v), 4),
                                "delta_prob": round(float((p_steer[tid] - p_base[tid]).item()), 6),
                                "base_prob": round(float(p_base[tid].item()), 6),
                            })

        baseline_text = ""
        steered_text = ""
        tokens_generated = 1
        base_ms_per_tok = round((fwd_base_sec * 1000.0) / max(1, int(base_tensor.shape[1]) if base_tensor.ndim >= 2 else 1), 3)
        steered_ms_per_tok = round((fwd_steered_sec * 1000.0) / max(1, int(steered_tensor.shape[1]) if steered_tensor.ndim >= 2 else 1), 3)

        if tok is not None and hasattr(self.model, "generate"):
            encoded = self.adapter._encode_string_prompt(formatted_prompt)
            if getattr(tok, "pad_token_id", None) is None and getattr(tok, "eos_token_id", None) is not None:
                tok.pad_token_id = tok.eos_token_id
            gen_kwargs: Dict[str, Any] = {"max_new_tokens": max_tok, "do_sample": False}
            if getattr(tok, "pad_token_id", None) is not None:
                gen_kwargs["pad_token_id"] = int(tok.pad_token_id)

            if isinstance(encoded, dict):
                in_len = int(encoded["input_ids"].shape[1])
                _sync()
                tg0 = time.perf_counter()
                out_b = self.model.generate(**encoded, **gen_kwargs)
                _sync()
                gen_b_sec = max(1e-6, time.perf_counter() - tg0)
                n_b_tok = max(1, int(out_b.shape[1]) - in_len)
                baseline_text = tok.decode(out_b[0][in_len:], skip_special_tokens=True).strip()

                with knob.attach(self.adapter, dose_s=target_dose):
                    _sync()
                    tg1 = time.perf_counter()
                    out_s = self.model.generate(**encoded, **gen_kwargs)
                    _sync()
                    gen_s_sec = max(1e-6, time.perf_counter() - tg1)
                n_s_tok = max(1, int(out_s.shape[1]) - in_len)
                steered_text = tok.decode(out_s[0][in_len:], skip_special_tokens=True).strip()

                tokens_generated = n_s_tok
                base_ms_per_tok = round((gen_b_sec * 1000.0) / n_b_tok, 3)
                steered_ms_per_tok = round((gen_s_sec * 1000.0) / n_s_tok, 3)

        if not baseline_text:
            top_b = base_tensor[0, -1].topk(min(4, base_tensor.shape[-1]))
            top_s = steered_tensor[0, -1].topk(min(4, steered_tensor.shape[-1]))
            cos_sim = float(
                F.cosine_similarity(base_tensor[:, -1, :], steered_acts[:, -1, :], dim=-1).mean().item()
            ) if base_tensor.shape[-1] == steered_acts.shape[-1] else float(
                F.cosine_similarity(base_tensor[:, -1, :], steered_tensor[:, -1, :], dim=-1).mean().item()
            )
            baseline_text = f"Baseline logit indices {top_b.indices.tolist()} | L2={float(torch.norm(base_tensor)):.3f}"
            steered_text = (
                f"Steered (s={target_dose:.3f}) indices {top_s.indices.tolist()} | "
                f"L2={float(torch.norm(steered_tensor)):.3f} | cos={cos_sim:.4f}"
            )

        overhead_ms = round(steered_ms_per_tok - base_ms_per_tok, 3)
        overhead_pct = round((overhead_ms / max(base_ms_per_tok, 1e-6)) * 100.0, 2)
        selectivity = float(e_par / max(e_tot, 1e-15)) if e_tot > 0 else 1.0

        latency_info = {
            "baseline_ms_per_tok": base_ms_per_tok,
            "steered_ms_per_tok": steered_ms_per_tok,
            "latency_overhead_ms": overhead_ms,
            "latency_overhead_pct": overhead_pct,
            "tokens_generated": int(tokens_generated),
        }
        self.last_latency_metrics = latency_info

        return {
            "prompt": prompt,
            "dose_s": target_dose,
            "baseline_output": baseline_text,
            "steered_output": steered_text,
            "e_total": float(e_tot),
            "e_parallel": float(e_par),
            "e_perp": float(e_perp),
            "selectivity": selectivity,
            "vram_peak_mb": _peak_vram_mb(),
            "chat_template_applied": bool(apply_tpl),
            "top_logit_up": top_logit_up,
            "top_logit_down": top_logit_down,
            **latency_info,
        }

    def run_benchmarks(
        self,
        suite: str = "starbody_core_v1",
        dose_s: Optional[float] = None,
        tasks: Optional[Sequence[str]] = None,
        limit: int = 20,
        external_report: Optional[Union[str, Path]] = None,
        baseline_report: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        """Executes built-in or `lm-eval` benchmarks or imports external JSON receipts."""
        from starbody.benchmarks import (
            evaluate_core_benchmarks,
            import_external_benchmark_receipt,
            run_lm_eval_benchmark,
        )

        if external_report is not None:
            receipt = import_external_benchmark_receipt(
                external_report,
                baseline_report_path=baseline_report,
            )
        elif str(suite).lower().strip() in ("lm_eval", "lm-eval"):
            task_list = list(tasks) if tasks else ["hellaswag"]
            receipt = run_lm_eval_benchmark(self, tasks=task_list, dose_s=dose_s, limit=limit)
        else:
            receipt = evaluate_core_benchmarks(self, dose_s=dose_s)

        self.last_benchmark_receipt = receipt
        return receipt

    def compile(
        self,
        output_path: Union[str, Path],
        signing_key: Any = None,
        max_e_perp_budget: float = 0.02,
        ledger_path: Optional[Union[str, Path]] = None,
        signing_profile: Optional[str] = None,
        *,
        spec_override: Optional[ControllerSpec] = None,
        aux_tensors_override: Optional[Mapping[str, torch.Tensor]] = None,
    ) -> Path:
        """Compiles calibrated bases & empirical receipts into a signed `.starbody` v2.0.0 cartridge."""
        if self.calibration_result is None:
            self.calibrate()
        if self.ladder_result is None:
            self.sweep_ladder([0.0, 0.05, 0.10, 0.20, 0.40])

        eff_spec = spec_override if spec_override is not None else self.controller_spec
        eff_aux = aux_tensors_override if aux_tensors_override is not None else self.controller_aux_tensors

        tensors: Dict[str, torch.Tensor] = {}
        for l_idx in self.layer_indices:
            tensors[f"layer_{l_idx}.u_parallel"] = self.u_parallel_by_layer[l_idx]
            tensors[f"layer_{l_idx}.a_skew"] = self.a_skew_by_layer[l_idx]
            if l_idx in self.baseline_mean_by_layer:
                tensors[f"layer_{l_idx}.baseline_mean"] = self.baseline_mean_by_layer[l_idx]
        for aux_k, aux_v in eff_aux.items():
            tensors[aux_k] = aux_v

        ladder = self.ladder_result or {}
        cal = self.calibration_result or {}

        norm_layers = bool(eff_spec.normalize_by_layers) if eff_spec is not None else True
        eff_intervention = str(eff_spec.operator) if eff_spec is not None else self.intervention_kind
        manifest = {
            "format_version": "2.0.0",
            "model_name": self.model_name,
            "hook_path": self.adapter.hook_path_prefix(),
            "d_model": self.adapter.d_model,
            "layer_indices": list(self.layer_indices),
            "rank_k": self.rank_k,
            "intervention": eff_intervention,
            "controller_spec": eff_spec.to_dict() if eff_spec is not None else None,
            "normalize_by_layers": norm_layers,
            "recommended_dose_s": float(ladder.get("recommended_dose_s", 0.1)),
            "s_cert_ceiling": float(ladder.get("s_cert_ceiling", ladder.get("s_deg", 0.2828))),
            "s_min_serving_floor": float(cal.get("s_min_serving_floor", 1e-4)),
            "guard_policy": {
                "max_e_perp_budget": float(max_e_perp_budget),
                "attenuation_factor": 0.5,
                "normalization": "baseline_energy",
                "spread_safety_multiplier": 2.5,
                "min_dose_floor_ratio": 0.05,
                "baseline_energy_by_layer": {
                    str(l_idx): round(float(self.baseline_energy_by_layer.get(l_idx, 1.0)), 6)
                    for l_idx in self.layer_indices
                },
                "baseline_rel_spread_by_layer": {
                    str(l_idx): round(float(self.baseline_rel_spread_by_layer.get(l_idx, 0.0)), 6)
                    for l_idx in self.layer_indices
                },
            },
        }
        receipt: Dict[str, Any] = {
            "protocol": "SMP v3.2 Pure Emergent",
            "calibration": cal,
            "ladder": ladder,
        }
        if self.last_latency_metrics is not None:
            receipt["latency"] = self.last_latency_metrics
        if self.last_benchmark_receipt is not None:
            receipt["benchmarks"] = self.last_benchmark_receipt
        compiled = compile_cartridge(
            output_path=output_path,
            manifest_dict=manifest,
            tensors_dict=tensors,
            receipt_dict=receipt,
            signing_key=signing_key,
            ledger_path=ledger_path,
            signing_profile=signing_profile,
        )
        self.last_compiled_path = compiled
        return compiled

    def assimilate(
        self,
        mode: str = "weight_fold",
        dose_s: Optional[float] = None,
        output_dir: Optional[Union[str, Path]] = None,
        cartridge_path: Optional[Union[str, Path]] = None,
        **kwargs: Any,
    ) -> Any:
        """Compiles (if needed) and endogenously assimilates this connection's cartridge into `self.model`."""
        from starbody.assimilate import assimilate as run_assimilate
        import tempfile

        target_cart = Path(cartridge_path) if cartridge_path is not None else self.last_compiled_path
        if target_cart is None or not target_cart.exists():
            tmp_dir = Path(tempfile.mkdtemp(prefix="starbody_assim_"))
            target_cart = self.compile(tmp_dir / f"{self.model_name.replace('/', '_')}.starbody")
        return run_assimilate(
            model=self.model,
            cartridge_path=target_cart,
            mode=mode,
            dose_s=dose_s,
            output_dir=output_dir,
            **kwargs,
        )

    async def serve_studio_async(
        self,
        studio_url: str = "ws://localhost:8000/ws/worker",
        max_commands: Optional[int] = None,
    ) -> None:
        """Connects to Starbody Studio `/ws/worker` and executes UI commands live."""
        import websockets

        if self.calibration_result is None:
            self.calibrate()

        handled = 0
        async with websockets.connect(studio_url) as ws:
            await ws.send(json.dumps({
                "type": "register",
                "model_name": self.model_name,
                "device": str(self.adapter.device),
                "d_model": self.adapter.d_model,
                "num_layers": self.adapter.num_layers,
                "hook_path": self.adapter.hook_path_prefix(),
                "intervention": self.intervention_kind,
                "serving_dtype": self.serving_dtype_name,
                "target_pairs": [
                    [a if isinstance(a, str) else "<tensor>", b if isinstance(b, str) else "<tensor>"]
                    for a, b in self.target_pairs
                ],
                "canaries": [c if isinstance(c, str) else "<tensor>" for c in self.canaries],
                "calibration": self.calibration_result,
            }))

            while True:
                raw_msg = await ws.recv()
                msg = json.loads(raw_msg)
                req_id = msg.get("request_id", "")
                cmd = str(msg.get("command", "")).upper()
                params = msg.get("params") or {}

                try:
                    if cmd == "RUN_CALIBRATION":
                        res = await asyncio.to_thread(self.calibrate)
                    elif cmd == "UPDATE_CONFIG":
                        res = await asyncio.to_thread(
                            self.update_config,
                            params.get("target_pairs"),
                            params.get("canaries"),
                            params.get("intervention"),
                            params.get("serving_dtype"),
                            params.get("hook_target"),
                            params.get("position_mode"),
                            params.get("nullspace_rank"),
                        )
                    elif cmd == "SWEEP_LADDER":
                        res = await asyncio.to_thread(self.sweep_ladder, params.get("doses"))
                    elif cmd == "TEST_PROMPT":
                        tp_kwargs: Dict[str, Any] = {}
                        if params.get("max_new_tokens") is not None:
                            tp_kwargs["max_new_tokens"] = int(params["max_new_tokens"])
                        if params.get("use_chat_template") is not None:
                            tp_kwargs["use_chat_template"] = bool(params["use_chat_template"])
                        res = await asyncio.to_thread(
                            self.test_prompt,
                            str(params.get("prompt", self.canaries[0])),
                            params.get("dose_s"),
                            **tp_kwargs,
                        )
                    elif cmd == "RUN_BENCHMARKS":
                        res = await asyncio.to_thread(
                            self.run_benchmarks,
                            str(params.get("suite", "starbody_core_v1")),
                            params.get("dose_s"),
                            params.get("tasks"),
                            int(params.get("limit", 20)),
                            params.get("external_report"),
                            params.get("baseline_report"),
                        )
                    elif cmd == "COMPILE_CARTRIDGE":
                        out_p = params.get("output_path", f"./smp_local_vault/{self.model_name.replace('/', '_')}.starbody")
                        compiled = await asyncio.to_thread(self.compile, out_p)
                        res = {
                            "cartridge_path": str(compiled.resolve()),
                            "filename": compiled.name,
                            "size_bytes": compiled.stat().st_size,
                        }
                    elif cmd == "ASSIMILATE_CARTRIDGE":
                        rep = await asyncio.to_thread(
                            self.assimilate,
                            mode=str(params.get("mode") or "weight_fold").strip(),
                            dose_s=params.get("dose_s"),
                            output_dir=params.get("output_dir"),
                            cartridge_path=params.get("cartridge_path"),
                            steps=int(params.get("steps", 8)),
                            null_space_canaries=params.get("null_space_canaries"),
                        )
                        res = {
                            "mode": rep.mode,
                            "dose_s": rep.dose_s,
                            "cartridge_manifest_sha256": rep.cartridge_manifest_sha256,
                            "modified_layers": rep.modified_layers,
                            "target_modules": rep.target_modules,
                            "output_dir": str(rep.output_dir.resolve()) if rep.output_dir else None,
                            "adapter_safetensors_sha256": rep.adapter_safetensors_sha256,
                            "receipt_path": str(rep.receipt_path.resolve()) if rep.receipt_path else None,
                            "ledger_head_sha256": rep.ledger_head_sha256,
                            "metrics": rep.metrics,
                        }
                    else:
                        raise ValueError(f"Unknown worker command: {cmd}")

                    await ws.send(json.dumps({
                        "type": "command_result",
                        "request_id": req_id,
                        "command": cmd,
                        "status": "ok",
                        "payload": res,
                    }))
                except Exception as exc:
                    await ws.send(json.dumps({
                        "type": "command_result",
                        "request_id": req_id,
                        "command": cmd,
                        "status": "error",
                        "error": str(exc),
                    }))

                handled += 1
                if max_commands is not None and handled >= max_commands:
                    break

    def serve_studio(
        self,
        studio_url: str = "ws://localhost:8000/ws/worker",
        max_commands: Optional[int] = None,
    ) -> None:
        """Blocking worker loop attaching this live model to Starbody Studio."""
        asyncio.run(self.serve_studio_async(studio_url=studio_url, max_commands=max_commands))


def connect(
    model: Union[nn.Module, str],
    intervention: Union[str, ControllerSpec] = "geodesic_so_k",
    target_pairs: Optional[Sequence[Tuple[Any, Any]]] = None,
    canaries: Optional[Sequence[Any]] = None,
    serving_dtype: Union[str, torch.dtype] = "bfloat16",
    layer_fraction: float = 0.6,
    layer_indices: Optional[Sequence[int]] = None,
    tokenizer: Optional[Any] = None,
    rank_k: int = 4,
    device: Optional[torch.device] = None,
    model_name: Optional[str] = None,
    local_files_only: bool = False,
    model_dtype: Optional[Union[str, torch.dtype]] = "float32",
    device_map: Optional[Union[str, Dict[str, Any]]] = None,
    load_in_4bit: bool = False,
    load_in_8bit: bool = False,
    nullspace_rank: int = 0,
) -> StarbodyConnection:
    """
    3-line entrypoint connecting any PyTorch/HuggingFace model to Starbody Studio.
    Supports strict FP32 metrology, native bf16/fp16 backbones, `device_map="auto"` sharding,
    4-bit/8-bit quantized models, CUDA, Apple Silicon MPS, and CPU.
    """
    enforce_precision_and_seed(20261117)
    resolved_name = model_name or "custom-model"

    if isinstance(model, str):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        target_dev = device or select_default_device()
        resolved_name = model_name or model
        is_local = bool(local_files_only or Path(model).exists())
        hub_cache_kw: Dict[str, Any] = {} if Path(model).exists() else {"cache_dir": str(resolve_hf_hub_cache_dir())}
        if tokenizer is None:
            tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=is_local, **hub_cache_kw)
        if getattr(tokenizer, "pad_token_id", None) is None and getattr(tokenizer, "eos_token", None) is not None:
            tokenizer.pad_token = tokenizer.eos_token

        load_kwargs: Dict[str, Any] = {
            "low_cpu_mem_usage": True,
            "local_files_only": is_local,
            **hub_cache_kw,
        }
        if load_in_4bit or load_in_8bit:
            from transformers import BitsAndBytesConfig

            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=bool(load_in_4bit),
                load_in_8bit=bool(load_in_8bit),
            )
            load_kwargs["device_map"] = device_map if device_map is not None else "auto"
        else:
            resolved_dt = resolve_runtime_dtype(model_dtype, target_dev)
            if resolved_dt is not None:
                load_kwargs["torch_dtype"] = resolved_dt
            if device_map is not None:
                load_kwargs["device_map"] = device_map

        loaded = AutoModelForCausalLM.from_pretrained(model, **load_kwargs)
        if device_map is None and not (load_in_4bit or load_in_8bit):
            loaded.to(target_dev)
        else:
            target_dev = device or HuggingFaceAdapter._infer_device(loaded)
        nn_model = loaded
    else:
        nn_model = model
        resolved_name = model_name or getattr(getattr(model, "config", None), "_name_or_path", None) or type(model).__name__
        existing_dev = HuggingFaceAdapter._infer_device(nn_model)
        target_dev = device or existing_dev
        is_quant, is_disp = is_quantized_or_dispatched(nn_model)
        if not is_quant and not is_disp and device_map is None:
            resolved_dt = resolve_runtime_dtype(model_dtype, target_dev)
            if resolved_dt is not None:
                nn_model.to(dtype=resolved_dt, device=target_dev)
            elif device is not None:
                nn_model.to(device=target_dev)

    nn_model.eval()
    nn_model.requires_grad_(False)

    adapter = HuggingFaceAdapter(nn_model, tokenizer=tokenizer, device=target_dev)
    resolved_layers = (
        adapter.resolve_layer_indices(layer_indices)
        if layer_indices is not None
        else adapter.default_layer_indices(layer_fraction=layer_fraction)
    )
    return StarbodyConnection(
        model=nn_model,
        adapter=adapter,
        intervention=intervention,
        target_pairs=target_pairs,
        canaries=canaries,
        serving_dtype=serving_dtype,
        layer_indices=resolved_layers,
        rank_k=rank_k,
        model_name=str(resolved_name),
        nullspace_rank=nullspace_rank,
    )
