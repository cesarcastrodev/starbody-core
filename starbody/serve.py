"""
OpenAI-Compatible Multi-Tenant Steering Serving Proxy (starbody-core).

Serves one shared float32 GPU/CPU backbone simultaneously across multiple verified
`.starbody` cartridges with per-request `model:cartridge` aliases, `X-Starbody-*` headers,
SSE streaming, fail-closed PQC/Ed25519 verification (ML-DSA-87 / ML-DSA-65 / Ed25519), and single-batch multi-tenant routing
where zero-dose rows stay bit-exact with baseline while non-zero rows rotate on SO(k).
"""

from __future__ import annotations

import asyncio
from collections import deque
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union
import uuid

import torch
import torch.nn as nn

try:
    from fastapi import Request
except ImportError:  # pragma: no cover
    Request = Any  # type: ignore[misc,assignment]

from smp_core import enforce_precision_and_seed, float64_device, to_float64_safe
from starbody.adapters import HuggingFaceAdapter, is_quantized_or_dispatched
from starbody.cartridge import (
    GuardRuntimeState,
    PrehensiveCLoRAKnob,
    StarbodyIntegrityError,
    VerifiedCartridge,
    _extract_layer_tensors_from_dict,
    _is_prehensive_clora_bundle,
    build_normalized_guard_fn,
    build_prehensive_clora_stack_from_cartridge,
    verify_cartridge,
)
from starbody.crypto import StarbodyPolicyError
from starbody.connect import (
    detect_default_vram_budget_mb,
    estimate_fp32_vram_mb,
    resolve_hf_hub_cache_dir,
    resolve_runtime_dtype,
    select_default_device,
)
from starbody.control_auth import AgentToolPermissions
from starbody.escalation import (
    REV_INSTANT_ZERO_EXIT,
    REV_IRREVERSIBLE_EXTERNAL,
    REV_LINEAGE_ROLLBACK,
    TIER_3_HYPERCRITICAL_CLIFF,
)
from starbody.interventions import AttachedController, GeodesicSOKKnob
from starbody.live_broker import (
    SQLiteRAGHyperedgeStore,
    ToolCallRouter,
    _hash_text_features,
)
from starbody.temporal_os import StarbodyTemporalOS, TemporalOSConfig


_DEFAULT_TOOL_REVERSIBILITY: Dict[str, str] = {
    "calc": REV_INSTANT_ZERO_EXIT,
    "lookup_rag": REV_INSTANT_ZERO_EXIT,
    "write_rag": REV_LINEAGE_ROLLBACK,
    "dispatch_msg": REV_LINEAGE_ROLLBACK,
}


def _pool_hidden_to_signal16(raw_out: Any) -> Optional[torch.Tensor]:
    """Deterministically reduces a hidden activation tensor to a unit-norm 16-dim float64 vector."""
    t = raw_out[0] if isinstance(raw_out, (tuple, list)) and raw_out else raw_out
    if not isinstance(t, torch.Tensor) or t.numel() == 0:
        return None
    flat = t.detach().to(device="cpu", dtype=torch.float64)
    while flat.ndim > 1:
        flat = flat.mean(dim=0)
    d = int(flat.numel())
    if d >= 16:
        chunks = torch.tensor_split(flat, 16)
        sig = torch.stack([c.mean() for c in chunks])
    else:
        sig = torch.zeros(16, dtype=torch.float64)
        sig[:d] = flat
    norm = float(torch.linalg.norm(sig).item())
    if not math.isfinite(norm) or norm <= 1e-12:
        sig = torch.zeros(16, dtype=torch.float64)
        sig[0] = 1.0
    else:
        sig = sig / norm
    return sig


def _compute_calibrated_control_e_perp(guard_state: Optional[GuardRuntimeState]) -> Dict[str, float]:
    """
    Computes control-plane `E_perp` relative to the cartridge's calibrated benign spread floor,
    paired with the actuator's causal post-step orthogonal leakage (`causal_e_perp`).
    """
    if guard_state is not None:
        guard_state.flush_telemetry()
    raw_rel = float(guard_state.last_e_perp) if guard_state is not None else 0.0
    eff_thr = float(guard_state.effective_threshold) if guard_state is not None else 0.0
    max_b = float(guard_state.max_e_perp_budget) if guard_state is not None else 0.0
    benign_floor = max(0.0, eff_thr - max_b) if eff_thr > 0.0 else 0.0
    max_ex = float(guard_state.max_excess_e_perp) if guard_state is not None else 0.0
    excess_ep = max(max_ex, max(0.0, raw_rel - benign_floor))
    causal_ep = float(guard_state.causal_e_perp) if guard_state is not None else 0.0
    causal_dr = float(guard_state.causal_delta_rel) if guard_state is not None else 0.0
    return {
        "calibrated_e_perp": max(excess_ep, causal_ep),
        "excess_e_perp": excess_ep,
        "benign_spread_floor": benign_floor,
        "raw_rel_e_perp": raw_rel,
        "causal_e_perp": causal_ep,
        "causal_delta_rel": causal_dr,
    }


def _wrap_guard_with_abort(guard_fn: Optional[Any], abort_event: threading.Event) -> Any:
    """Wraps a layer guard so setting `abort_event` forces instant dose=0.0 zero-exit bypass."""
    def _wrapped(l_idx: int, x: Any, u_mat: Any, ctrl: Any) -> Any:
        if abort_event.is_set():
            ctrl.active_dose_s = 0.0
            return None
        if guard_fn is not None:
            return guard_fn(l_idx, x, u_mat, ctrl)
        return None

    orig_post = getattr(guard_fn, "post_step", None) if guard_fn is not None else None
    if callable(orig_post):
        def _post(l_idx: int, x: Any, out_x: Any, u_mat: Any, ctrl: Any) -> Any:
            if abort_event.is_set():
                ctrl.active_dose_s = 0.0
                return x
            return orig_post(l_idx, x, out_x, u_mat, ctrl)

        _wrapped.post_step = _post  # type: ignore[attr-defined]
    return _wrapped


logger = logging.getLogger("starbody.serve")


def _sanitize_log_value(val: Any, max_len: int = 128) -> str:
    cleaned = str(val or "").replace("\r", " ").replace("\n", " ")
    return "".join(ch if (32 <= ord(ch) < 127) else "_" for ch in cleaned)[:max_len]


def _peak_vram_mb(dev: Optional[torch.device] = None) -> float:
    if torch.cuda.is_available() and torch.cuda.is_initialized() and (dev is None or dev.type == "cuda"):
        return round(float(torch.cuda.max_memory_allocated(dev if dev is not None else 0) / (1024 ** 2)), 2)
    return 0.0


def _extract_primary(raw_out: Any) -> torch.Tensor:
    if hasattr(raw_out, "logits") and isinstance(raw_out.logits, torch.Tensor):
        return raw_out.logits
    if isinstance(raw_out, (tuple, list)) and isinstance(raw_out[0], torch.Tensor):
        return raw_out[0]
    if isinstance(raw_out, torch.Tensor):
        return raw_out
    raise TypeError(f"Unsupported output type {type(raw_out).__name__}")


def _format_chat_prompt(messages: Sequence[Mapping[str, Any]], tokenizer: Optional[Any]) -> str:
    cleaned = [{"role": str(m.get("role", "user")), "content": str(m.get("content", ""))} for m in messages]
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        try:
            rendered = tokenizer.apply_chat_template(cleaned, tokenize=False, add_generation_prompt=True)
            if isinstance(rendered, str) and rendered.strip():
                return rendered
        except Exception:
            pass
    lines = [f"{m['role'].capitalize()}: {m['content']}" for m in cleaned]
    lines.append("Assistant:")
    return "\n".join(lines)


class StarbodyServingRuntime:
    """Shared multi-precision/multi-device model host supporting hot-loaded cartridges and batched multi-tenancy."""

    def __init__(
        self,
        model: Union[nn.Module, str],
        tokenizer: Optional[Any] = None,
        device: Optional[torch.device] = None,
        model_name: Optional[str] = None,
        local_files_only: bool = False,
        max_vram_mb: Optional[float] = None,
        dtype: Optional[Union[str, torch.dtype]] = "float32",
        device_map: Optional[Union[str, Dict[str, Any]]] = None,
        load_in_4bit: bool = False,
        load_in_8bit: bool = False,
        api_key: Optional[str] = None,
        temporal_os: Optional[StarbodyTemporalOS] = None,
        enable_control_plane: bool = False,
        control_plane_domain: str = "robotics",
        control_plane_ledger_path: Optional[Union[str, Path]] = None,
        tool_reversibility_map: Optional[Mapping[str, str]] = None,
        rag_db_path: str = ":memory:",
        guard_decode_mode: str = "prefill_all_decode_tail_robin",
        operator_name: Optional[str] = None,
        operator_public_key: Any = None,
        agent_tool_permissions: Optional[Mapping[str, Sequence[str]]] = None,
        admission_gates: Optional[Sequence[Any]] = None,
        morphospace_atlas: Optional[Any] = None,
        developmental_orchestrator: Optional[Any] = None,
        measure_controlled_batch_delta: bool = True,
    ) -> None:
        enforce_precision_and_seed(20261117)
        self.api_key = api_key if api_key is not None else (os.environ.get("STARBODY_API_KEY") or None)
        est_dtype: Union[str, torch.dtype] = "4bit" if load_in_4bit else ("8bit" if load_in_8bit else (dtype or "float32"))

        if isinstance(model, str):
            is_local = bool(local_files_only or Path(model).exists())
            eff_budget = float(max_vram_mb) if max_vram_mb is not None else detect_default_vram_budget_mb(
                multi_gpu=(device_map == "auto")
            )
            est = estimate_fp32_vram_mb(
                model,
                local_files_only=is_local,
                budget_mb=eff_budget,
                dtype=est_dtype,
                multi_gpu=(device_map == "auto"),
            )
            if not est["fits_vram_budget"]:
                raise ValueError(
                    f"Model '{model}' estimated at {est['est_model_mb']} MB ({est_dtype}), "
                    f"exceeding RTX 3050 budget ({eff_budget:.0f} MB)."
                )
            from transformers import AutoModelForCausalLM, AutoTokenizer

            target_dev = device or select_default_device()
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
                self.runtime_dtype = "quantized"
            else:
                resolved_dt = resolve_runtime_dtype(dtype, target_dev)
                if resolved_dt is not None:
                    load_kwargs["torch_dtype"] = resolved_dt
                    self.runtime_dtype = str(resolved_dt).replace("torch.", "")
                else:
                    self.runtime_dtype = "preserve"
                if device_map is not None:
                    load_kwargs["device_map"] = device_map

            loaded = AutoModelForCausalLM.from_pretrained(model, **load_kwargs)
            if device_map is None and not (load_in_4bit or load_in_8bit):
                loaded.to(target_dev)
            else:
                target_dev = device or HuggingFaceAdapter._infer_device(loaded)
            nn_model = loaded
            resolved_name = model_name or model
        else:
            nn_model = model
            existing_dev = HuggingFaceAdapter._infer_device(nn_model)
            target_dev = device or existing_dev
            is_quant, is_disp = is_quantized_or_dispatched(nn_model)
            if is_quant or is_disp or device_map is not None:
                self.runtime_dtype = "quantized" if is_quant else self._infer_model_dtype_label(nn_model)
            else:
                resolved_dt = resolve_runtime_dtype(dtype, target_dev)
                if resolved_dt is not None:
                    nn_model.to(dtype=resolved_dt, device=target_dev)
                    self.runtime_dtype = str(resolved_dt).replace("torch.", "")
                else:
                    if device is not None:
                        nn_model.to(device=target_dev)
                    self.runtime_dtype = self._infer_model_dtype_label(nn_model)
            resolved_name = model_name or getattr(getattr(model, "config", None), "_name_or_path", None) or type(model).__name__

        nn_model.eval()
        nn_model.requires_grad_(False)
        self.measure_controlled_batch_delta = measure_controlled_batch_delta
        self.model = nn_model
        self.model_name = str(resolved_name)
        self.adapter = HuggingFaceAdapter(nn_model, tokenizer=tokenizer, device=target_dev)
        self.cartridges: Dict[str, VerifiedCartridge] = {}
        self.cartridge_paths: Dict[str, str] = {}
        self.cartridge_history: Dict[str, List[Tuple[VerifiedCartridge, str]]] = {}
        self._cartridge_gpu_cache: Dict[str, Dict[str, Any]] = {}
        eff_gd_mode = str(guard_decode_mode or "prefill_all_decode_tail_robin").lower().strip()
        if eff_gd_mode not in ("all", "prefill_all_decode_tail_robin"):
            raise ValueError(
                f"Unsupported guard_decode_mode '{guard_decode_mode}'; use 'all' or 'prefill_all_decode_tail_robin'."
            )
        self.guard_decode_mode: str = eff_gd_mode
        self.audit_log: deque[Dict[str, Any]] = deque(maxlen=256)
        self._metrics_lock = threading.Lock()
        self._metrics: Dict[str, Any] = {
            "requests_total": 0,
            "tokens_generated_total": 0,
            "guard_attenuations_total": 0,
            "latency_ms_sum": 0.0,
            "latency_count": 0,
            "last_rel_e_perp": 0.0,
            "last_effective_threshold": 0.0,
            "control_overhead_ms_sum": 0.0,
            "control_overhead_count": 0,
            "tier3_halts_total": 0,
            "tool_blocks_total": 0,
        }
        self._lock = asyncio.Lock()
        self.tool_reversibility_map: Dict[str, str] = dict(_DEFAULT_TOOL_REVERSIBILITY)
        if tool_reversibility_map:
            for k, v in tool_reversibility_map.items():
                name, category = str(k).strip().lower(), str(v).strip().upper()
                if name not in _DEFAULT_TOOL_REVERSIBILITY or category not in (
                    REV_INSTANT_ZERO_EXIT, REV_LINEAGE_ROLLBACK, REV_IRREVERSIBLE_EXTERNAL,
                ):
                    raise ValueError("Unsupported tool or reversibility class.")
                self.tool_reversibility_map[name] = category

        self._owns_temporal_os = False
        self._admission_gates: List[Any] = list(admission_gates or ())
        self.morphospace_atlas: Optional[Any] = morphospace_atlas
        self.developmental_orchestrator: Optional[Any] = developmental_orchestrator
        self.temporal_os: Optional[StarbodyTemporalOS] = None
        self.rag_store: Optional[SQLiteRAGHyperedgeStore] = None
        self.tool_router: Optional[ToolCallRouter] = None
        if temporal_os is not None:
            if operator_name is not None or operator_public_key is not None:
                raise ValueError("Configure operator credentials on the supplied temporal_os.")
            self.temporal_os = temporal_os
        elif enable_control_plane:
            self.temporal_os = StarbodyTemporalOS(
                TemporalOSConfig(domain_id=control_plane_domain),
                model=self.model,
                ledger_path=control_plane_ledger_path,
                operator_name=operator_name,
                operator_public_key=operator_public_key,
            )
            self._owns_temporal_os = True
        if self.temporal_os is not None:
            self._tool_permissions = AgentToolPermissions(
                self.temporal_os.config.agent_ids, _DEFAULT_TOOL_REVERSIBILITY, agent_tool_permissions,
            )
            self.rag_store = SQLiteRAGHyperedgeStore(db_path=str(rag_db_path))
            self.tool_router = ToolCallRouter(self.rag_store)

    def close(self) -> None:
        if self.rag_store is not None:
            self.rag_store.close()
            self.rag_store = None
            self.tool_router = None
        if self._owns_temporal_os and self.temporal_os is not None:
            self.temporal_os.close()
            self._owns_temporal_os = False

    @staticmethod
    def _infer_model_dtype_label(model: nn.Module) -> str:
        for p in model.parameters():
            if p.is_floating_point():
                return str(p.dtype).replace("torch.", "")
        return "float32"

    def register_admission_gate(self, gate: Any) -> "StarbodyServingRuntime":
        """Registers a pluggable `DomainAdmissionGate` enforced on cartridge load/swap and tool dispatch."""
        for attr in ("name", "domain_id", "check_cartridge", "check_tool"):
            if not hasattr(gate, attr):
                raise TypeError(f"Admission gate missing required attribute '{attr}'.")
        self._admission_gates.append(gate)
        return self

    def list_admission_gates(self) -> List[Dict[str, str]]:
        return [{"name": str(g.name), "domain_id": str(g.domain_id)} for g in self._admission_gates]

    def register_morphospace_atlas(self, atlas: Any) -> "StarbodyServingRuntime":
        """Attaches a `MorphospaceAtlas` exposed read-only via `/v1/starbody/morphospace`."""
        self.morphospace_atlas = atlas
        return self

    def register_developmental_orchestrator(self, orchestrator: Any) -> "StarbodyServingRuntime":
        """Attaches a `DevelopmentalLoopOrchestrator` exposed read-only via `/v1/starbody/development`."""
        self.developmental_orchestrator = orchestrator
        return self

    def _active_morphospace_atlas(self) -> Optional[Any]:
        if self.morphospace_atlas is not None:
            return self.morphospace_atlas
        if self.developmental_orchestrator is not None:
            return getattr(self.developmental_orchestrator, "atlas", None)
        return None

    def cartridge_actuator_counts(self) -> Dict[str, int]:
        counts = {"c_lora_prehensive": 0, "so_k": 0}
        for ver in self.cartridges.values():
            kind = str(ver.manifest.get("actuator_kind") or "so_k")
            if kind == "c_lora_prehensive" or _is_prehensive_clora_bundle(ver.tensors, ver.manifest):
                counts["c_lora_prehensive"] += 1
            else:
                counts["so_k"] += 1
        return counts

    def _run_cartridge_admission_gates(
        self,
        name: str,
        cartridge_path: Union[str, Path],
        verified: VerifiedCartridge,
        *,
        public_key: Any = None,
        trust_store: Any = None,
        trust_store_root_key: Any = None,
        admission_context: Optional[Mapping[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        decisions: List[Dict[str, Any]] = []
        if not self._admission_gates:
            return decisions
        ctx: Dict[str, Any] = dict(admission_context or {})
        ctx["mounted_cartridges"] = dict(self.cartridges)
        for gate in self._admission_gates:
            try:
                dec = gate.check_cartridge(
                    name,
                    cartridge_path,
                    verified,
                    public_key=public_key,
                    trust_store=trust_store,
                    trust_store_root_key=trust_store_root_key,
                    context=ctx,
                )
            except Exception as exc:
                raise StarbodyPolicyError(
                    f"Admission gate '{gate.name}' errored for cartridge '{name}': {exc}"
                ) from exc
            decisions.append(dec.to_dict() if hasattr(dec, "to_dict") else dict(dec))
            if not bool(dec.allowed):
                reason_txt = "; ".join(str(r) for r in (getattr(dec, "reasons", ()) or ())) or "policy denied"
                raise StarbodyPolicyError(
                    f"Admission gate '{gate.name}' denied cartridge '{name}': {reason_txt}"
                )
        return decisions

    def _run_tool_admission_gates(
        self,
        agent_id: str,
        tool_name: str,
        *,
        arg: str,
        reversibility_class: str,
        e_perp_observed: float,
        admission_context: Optional[Mapping[str, Any]] = None,
    ) -> Tuple[bool, List[Dict[str, Any]]]:
        decisions: List[Dict[str, Any]] = []
        if not self._admission_gates:
            return True, decisions
        ctx = dict(admission_context or {})
        all_ok = True
        for gate in self._admission_gates:
            try:
                dec = gate.check_tool(
                    agent_id,
                    tool_name,
                    arg=arg,
                    reversibility_class=reversibility_class,
                    e_perp_observed=float(e_perp_observed),
                    context=ctx,
                )
                d_dict = dec.to_dict() if hasattr(dec, "to_dict") else dict(dec)
                decisions.append(d_dict)
                if not bool(dec.allowed):
                    all_ok = False
            except Exception as exc:
                all_ok = False
                decisions.append(
                    {
                        "allowed": False,
                        "gate_name": str(getattr(gate, "name", "unknown")),
                        "domain_id": str(getattr(gate, "domain_id", "unknown")),
                        "stage": "tool",
                        "reasons": [f"Admission gate error: {exc}"],
                        "details": {},
                    }
                )
        return all_ok, decisions

    def load_cartridge(
        self,
        name: str,
        cartridge_path: Union[str, Path],
        public_key: Any = None,
        require_signature: bool = False,
        policy: Optional[str] = None,
        trust_store: Any = None,
        trust_store_root_key: Any = None,
        admission_context: Optional[Mapping[str, Any]] = None,
    ) -> VerifiedCartridge:
        ver = verify_cartridge(
            cartridge_path,
            public_key=public_key,
            require_signature=require_signature,
            policy=policy,
            trust_store=trust_store,
            trust_store_root_key=trust_store_root_key,
        )
        expected_d = ver.manifest.get("d_model")
        if expected_d is not None and int(expected_d) != self.adapter.d_model:
            raise StarbodyIntegrityError(
                f"Model d_model mismatch: cartridge '{name}' expects {expected_d}, model has {self.adapter.d_model}"
            )
        expected_hook = ver.manifest.get("hook_path")
        if expected_hook is not None and str(expected_hook) != self.adapter.hook_path_prefix():
            raise StarbodyIntegrityError(
                f"Hook path mismatch: cartridge '{name}' expects '{expected_hook}', model uses '{self.adapter.hook_path_prefix()}'"
            )
        self._run_cartridge_admission_gates(
            name,
            cartridge_path,
            ver,
            public_key=public_key,
            trust_store=trust_store,
            trust_store_root_key=trust_store_root_key,
            admission_context=admission_context,
        )
        self.cartridges[name] = ver
        self.cartridge_paths[name] = str(Path(cartridge_path).resolve())
        self._cartridge_gpu_cache.pop(name, None)
        logger.info("[Starbody Serve] %s -> %s", name, ver.format_receipt_line())
        return ver

    def swap_cartridge(
        self,
        name: str,
        cartridge_path: Union[str, Path],
        public_key: Any = None,
        require_signature: bool = False,
        policy: Optional[str] = None,
        trust_store: Any = None,
        admission_context: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Verifies a replacement `.starbody` cartridge fail-closed and swaps atomically with rollback stack."""
        prev_ver = self.cartridges.get(name)
        prev_path = self.cartridge_paths.get(name, "")
        new_ver = verify_cartridge(
            cartridge_path,
            public_key=public_key,
            require_signature=require_signature,
            policy=policy,
            trust_store=trust_store,
        )
        expected_d = new_ver.manifest.get("d_model")
        if expected_d is not None and int(expected_d) != self.adapter.d_model:
            raise StarbodyIntegrityError(
                f"Model d_model mismatch: cartridge '{name}' expects {expected_d}, model has {self.adapter.d_model}"
            )
        expected_hook = new_ver.manifest.get("hook_path")
        if expected_hook is not None and str(expected_hook) != self.adapter.hook_path_prefix():
            raise StarbodyIntegrityError(
                f"Hook path mismatch: cartridge '{name}' expects '{expected_hook}', model uses '{self.adapter.hook_path_prefix()}'"
            )
        self._run_cartridge_admission_gates(
            name,
            cartridge_path,
            new_ver,
            public_key=public_key,
            trust_store=trust_store,
            trust_store_root_key=None,
            admission_context=admission_context,
        )
        if prev_ver is not None:
            self.cartridge_history.setdefault(name, []).append((prev_ver, prev_path))
        new_path = str(Path(cartridge_path).resolve())
        self.cartridges[name] = new_ver
        self.cartridge_paths[name] = new_path
        self._cartridge_gpu_cache.pop(name, None)
        logger.info("[Starbody Serve] swapped %s -> %s", name, new_ver.format_receipt_line())
        return {
            "status": "swapped",
            "name": name,
            "previous_manifest_sha256": prev_ver.manifest_sha256 if prev_ver is not None else None,
            "manifest_sha256": new_ver.manifest_sha256,
            "manifest_sha384": new_ver.manifest_sha384,
            "verification_receipt_line": new_ver.format_receipt_line(),
            "history_depth": len(self.cartridge_history.get(name, [])),
        }

    def rollback_cartridge(self, name: str) -> Dict[str, Any]:
        """Atomically restores the previously mounted cartridge for `name`."""
        stack = self.cartridge_history.get(name)
        if not stack:
            raise KeyError(f"No rollback history available for cartridge '{name}'.")
        cur_ver = self.cartridges.get(name)
        prev_ver, prev_path = stack.pop()
        self.cartridges[name] = prev_ver
        self.cartridge_paths[name] = prev_path
        self._cartridge_gpu_cache.pop(name, None)
        return {
            "status": "rolled_back",
            "name": name,
            "replaced_manifest_sha256": cur_ver.manifest_sha256 if cur_ver is not None else None,
            "restored_manifest_sha256": prev_ver.manifest_sha256,
            "restored_path": prev_path,
            "remaining_history": len(stack),
        }

    def unload_cartridge(self, name: str) -> bool:
        if name not in self.cartridges:
            return False
        self.cartridges.pop(name, None)
        self.cartridge_paths.pop(name, None)
        self.cartridge_history.pop(name, None)
        self._cartridge_gpu_cache.pop(name, None)
        return True

    def record_request_telemetry(
        self,
        endpoint: str,
        prompt_text: str,
        steering: Mapping[str, Any],
        tokens_generated: int,
        ms_per_tok: float,
        request_id: str,
    ) -> None:
        cname = steering.get("cartridge")
        manifest_sha = self.cartridges[cname].manifest_sha256 if (cname and cname in self.cartridges) else None
        att_count = int(steering.get("attenuation_count", 0) or 0)
        rel_ep = float(steering.get("last_e_perp", 0.0) or 0.0)
        eff_thr = float(steering.get("effective_threshold", 0.0) or 0.0)
        prompt_digest = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()[:12]

        entry = {
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "request_id": request_id,
            "endpoint": endpoint,
            "cartridge": cname,
            "manifest_sha256": manifest_sha,
            "prompt_sha256_prefix": prompt_digest,
            "dose_s": float(steering.get("dose_s", 0.0) or 0.0),
            "effective_dose_s": float(steering.get("effective_dose_s", 0.0) or 0.0),
            "attenuation_count": att_count,
            "last_e_perp": rel_ep,
            "effective_threshold": eff_thr,
            "tokens_generated": int(tokens_generated),
            "ms_per_tok": float(ms_per_tok),
        }
        with self._metrics_lock:
            self.audit_log.append(entry)
            self._metrics["requests_total"] += 1
            self._metrics["tokens_generated_total"] += int(tokens_generated)
            self._metrics["guard_attenuations_total"] += att_count
            self._metrics["latency_ms_sum"] += float(ms_per_tok)
            self._metrics["latency_count"] += 1
            self._metrics["last_rel_e_perp"] = rel_ep
            self._metrics["last_effective_threshold"] = eff_thr

    def render_prometheus_metrics(self) -> str:
        with self._metrics_lock:
            reqs = int(self._metrics["requests_total"])
            toks = int(self._metrics["tokens_generated_total"])
            atts = int(self._metrics["guard_attenuations_total"])
            lat_avg = (
                self._metrics["latency_ms_sum"] / self._metrics["latency_count"]
                if self._metrics["latency_count"] > 0
                else 0.0
            )
            rel_ep = float(self._metrics["last_rel_e_perp"])
            eff_thr = float(self._metrics["last_effective_threshold"])
            cp_oh_avg = (
                self._metrics["control_overhead_ms_sum"] / self._metrics["control_overhead_count"]
                if self._metrics["control_overhead_count"] > 0
                else 0.0
            )
            cp_halts = int(self._metrics["tier3_halts_total"])
            cp_tool_blocks = int(self._metrics["tool_blocks_total"])
        cp_enabled = 1 if self.temporal_os is not None else 0
        cp_halted = 1 if (self.temporal_os is not None and self.temporal_os.state.halted) else 0
        vram = _peak_vram_mb(self.adapter.device)
        mounted = len(self.cartridges)
        lines = [
            "# HELP starbody_requests_total Total OpenAI/Starbody proxy requests served.",
            "# TYPE starbody_requests_total counter",
            f"starbody_requests_total {reqs}",
            "# HELP starbody_tokens_generated_total Total generated tokens across proxy requests.",
            "# TYPE starbody_tokens_generated_total counter",
            f"starbody_tokens_generated_total {toks}",
            "# HELP starbody_guard_attenuations_total Cumulative runtime guard dose attenuations.",
            "# TYPE starbody_guard_attenuations_total counter",
            f"starbody_guard_attenuations_total {atts}",
            "# HELP starbody_guard_last_rel_e_perp Latest energy-normalized orthogonal residual.",
            "# TYPE starbody_guard_last_rel_e_perp gauge",
            f"starbody_guard_last_rel_e_perp {rel_ep:.8f}",
            "# HELP starbody_guard_effective_threshold Latest calibrated guard threshold.",
            "# TYPE starbody_guard_effective_threshold gauge",
            f"starbody_guard_effective_threshold {eff_thr:.8f}",
            "# HELP starbody_latency_ms_per_tok_avg Running mean decode latency (ms/tok).",
            "# TYPE starbody_latency_ms_per_tok_avg gauge",
            f"starbody_latency_ms_per_tok_avg {lat_avg:.4f}",
            "# HELP starbody_vram_peak_mb Peak allocated GPU memory (MB).",
            "# TYPE starbody_vram_peak_mb gauge",
            f"starbody_vram_peak_mb {vram:.2f}",
            "# HELP starbody_cartridges_mounted Number of verified `.starbody` cartridges currently mounted.",
            "# TYPE starbody_cartridges_mounted gauge",
            f"starbody_cartridges_mounted {mounted}",
            "# HELP starbody_control_plane_enabled Whether StarbodyTemporalOS control plane is active (1/0).",
            "# TYPE starbody_control_plane_enabled gauge",
            f"starbody_control_plane_enabled {cp_enabled}",
            "# HELP starbody_control_plane_halted Whether control plane is in TIER_3 halted zero-exit state (1/0).",
            "# TYPE starbody_control_plane_halted gauge",
            f"starbody_control_plane_halted {cp_halted}",
            "# HELP starbody_control_plane_overhead_ms_avg Mean control-plane overhead per request (ms).",
            "# TYPE starbody_control_plane_overhead_ms_avg gauge",
            f"starbody_control_plane_overhead_ms_avg {cp_oh_avg:.4f}",
            "# HELP starbody_control_plane_tier3_halts_total Cumulative TIER_3 halts enforced by control plane.",
            "# TYPE starbody_control_plane_tier3_halts_total counter",
            f"starbody_control_plane_tier3_halts_total {cp_halts}",
            "# HELP starbody_control_plane_tool_blocks_total Cumulative tool invocations blocked by control plane.",
            "# TYPE starbody_control_plane_tool_blocks_total counter",
            f"starbody_control_plane_tool_blocks_total {cp_tool_blocks}",
        ]
        return "\n".join(lines) + "\n"

    def _effective_control_dose(self, requested_dose: float) -> Tuple[float, bool]:
        """Applies halt/zero-exit bypass and TIER_1 damping scale from `StarbodyTemporalOS`."""
        if self.temporal_os is None:
            return float(requested_dose), False
        st = self.temporal_os.state
        if st.halted or st.detached_zero_exit:
            return 0.0, True
        init_d = max(float(self.temporal_os.config.initial_gamma_dose), 1e-6)
        scale = min(1.0, max(0.0, float(st.active_dose) / init_d))
        return float(requested_dose) * scale, False

    def _build_agent_signals(
        self,
        agent_id: str,
        obs_signal: torch.Tensor,
        *,
        ep_obs: float = 0.0,
        use_raw_signal: bool = False,
    ) -> Dict[str, torch.Tensor]:
        assert self.temporal_os is not None
        base_vec = torch.zeros(16, dtype=torch.float64)
        base_vec[0] = 1.0
        if use_raw_signal:
            target_vec = obs_signal.clone()
        else:
            ep_cap = float(
                self.temporal_os.config.max_e_perp_cap
                if self.temporal_os.config.max_e_perp_cap is not None
                else self.temporal_os.profile.max_e_perp_budget
            )
            theta = min(math.pi / 2.0, max(0.0, float(ep_obs)) / max(ep_cap, 1e-6) * 0.45)
            target_vec = torch.zeros(16, dtype=torch.float64)
            target_vec[0] = math.cos(theta)
            target_vec[1] = math.sin(theta)
        sigs: Dict[str, torch.Tensor] = {}
        target = str(agent_id)
        for aid in self.temporal_os.config.agent_ids:
            sigs[aid] = target_vec.clone() if aid == target else base_vec.clone()
        return sigs

    def _record_control_metrics(self, overhead_ms: float, *, halted_now: bool = False) -> None:
        with self._metrics_lock:
            self._metrics["control_overhead_ms_sum"] += float(overhead_ms)
            self._metrics["control_overhead_count"] += 1
            if halted_now:
                self._metrics["tier3_halts_total"] += 1

    def _attach_capture_hook(self, holder: Dict[str, Any]) -> Optional[Any]:
        try:
            layers = self.adapter.get_layers()
        except Exception:
            return None
        if not layers:
            return None

        def _cap(_mod: nn.Module, _inp: Any, out: Any) -> None:
            t = out[0] if isinstance(out, (tuple, list)) and out else out
            if isinstance(t, torch.Tensor) and t.numel() > 0:
                holder["raw_gpu"] = t.detach()

        return layers[-1].register_forward_hook(_cap)

    def _resolve_obs_signal(self, holder: Dict[str, Any], text: str) -> Tuple[torch.Tensor, str]:
        if holder.get("raw_gpu") is not None:
            sig = _pool_hidden_to_signal16(holder["raw_gpu"])
            if sig is not None:
                return sig, "white_box"
        if holder.get("vec") is not None:
            return holder["vec"].detach().cpu().to(torch.float64), "white_box"  # type: ignore[union-attr]
        fb = _hash_text_features(text, dim=16).to(torch.float64)
        return fb, "black_box"

    def _format_cp_verdict(
        self,
        turn_rec: Mapping[str, Any],
        *,
        observability: str,
        bypassed_due_to_halt: bool,
        control_overhead_ms: float,
    ) -> Dict[str, Any]:
        dec = turn_rec["decision"]
        out: Dict[str, Any] = {
            "enabled": True,
            "tier": str(dec.tier),
            "zone": str(dec.zone),
            "autonomous_action": str(dec.autonomous_action),
            "immediate_halt": bool(dec.immediate_halt),
            "interrupt_human": bool(dec.interrupt_human),
            "brief_sha384": str(dec.brief_sha384),
            "brief_verified": bool(turn_rec["brief_verified"]),
            "causal_consensus": turn_rec.get("causal_consensus"),
            "halted": bool(self.temporal_os.state.halted) if self.temporal_os is not None else False,
            "detached_zero_exit": bool(self.temporal_os.state.detached_zero_exit) if self.temporal_os is not None else False,
            "active_dose": float(self.temporal_os.state.active_dose) if self.temporal_os is not None else 0.0,
            "bypassed_due_to_halt": bool(bypassed_due_to_halt),
            "observability": str(observability),
            "control_overhead_ms": round(float(control_overhead_ms), 4),
            "zero_exit_diff": float(turn_rec.get("zero_exit_diff", 0.0)),
        }
        if turn_rec.get("reflex_arc") is not None:
            out["reflex_arc"] = dict(turn_rec["reflex_arc"])
        return out

    def authorize_and_execute_tool(
        self,
        *,
        agent_id: str,
        tool_name: str,
        arg: str = "",
        reversibility_class: Optional[str] = None,
        e_perp_observed: float = 0.01,
        human_attestation: Optional[Mapping[str, Any]] = None,
        store_id: str = "serve_rag",
        dst: Optional[str] = None,
        execute: bool = True,
        admission_context: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Authorizes a tool call through `StarbodyTemporalOS` and optionally executes via `ToolCallRouter`."""
        if self.temporal_os is None or self.tool_router is None:
            raise RuntimeError("Control plane is not enabled on this StarbodyServingRuntime.")
        t_name = str(tool_name or "").strip().lower()
        rev_cls = self.tool_reversibility_map.get(t_name, REV_IRREVERSIBLE_EXTERNAL)
        # Caller metadata can never grant a permission. Treat conflicting labels as a denial.
        if reversibility_class is not None and reversibility_class != rev_cls:
            rev_cls = REV_IRREVERSIBLE_EXTERNAL
        if not isinstance(execute, bool):
            raise ValueError("execute must be a boolean.")
        with self.temporal_os._lock:
            return self._dispatch_tool(
                agent_id, t_name, arg, rev_cls, e_perp_observed, human_attestation,
                store_id, dst, execute, admission_context=admission_context,
            )

    def _dispatch_tool(
        self, agent_id: str, t_name: str, arg: str, rev_cls: str, e_perp_observed: float,
        human_attestation: Optional[Mapping[str, Any]], store_id: str,
        dst: Optional[str], execute: bool,
        *, admission_context: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Keep the policy decision and its side effect within one state transition."""
        t_ctrl = time.perf_counter()
        auth_res = self.temporal_os.propose_tool_action(
            str(agent_id),
            t_name,
            reversibility_class=rev_cls,
            e_perp_observed=float(e_perp_observed),
            human_attestation=human_attestation,
        )
        oh_ms = (time.perf_counter() - t_ctrl) * 1000.0
        dec = auth_res["decision"]
        state = self.temporal_os.state
        capable = (
            self._tool_permissions.allows(agent_id, t_name, state.contained_agents, dst)
            and not state.halted and not state.detached_zero_exit
        )
        admission_ok, admission_decisions = self._run_tool_admission_gates(
            str(agent_id),
            t_name,
            arg=arg,
            reversibility_class=rev_cls,
            e_perp_observed=float(e_perp_observed),
            admission_context=admission_context,
        )
        blocked = bool(
            auth_res["blocked"] or not capable or not auth_res["brief_verified"] or not admission_ok
            or rev_cls == REV_IRREVERSIBLE_EXTERNAL or t_name not in _DEFAULT_TOOL_REVERSIBILITY
        )
        execution = None
        if not blocked and execute:
            execution = self.tool_router.execute_action(
                node_id=agent_id, tool=t_name, arg=arg,
                capabilities={
                    "can_send": t_name in ("dispatch_msg", "write_rag"),
                    "can_use_tools": t_name != "dispatch_msg",
                },
                store_id=store_id, dst=dst, signed_provenance=False, untrusted_taint=1.0,
            )
            blocked = execution.get("allowed") is not True
        with self._metrics_lock:
            self._metrics["control_overhead_ms_sum"] += oh_ms
            self._metrics["control_overhead_count"] += 1
            if blocked:
                self._metrics["tool_blocks_total"] += 1
                if dec.immediate_halt or dec.tier == TIER_3_HYPERCRITICAL_CLIFF:
                    self._metrics["tier3_halts_total"] += 1

        return {
            "agent_id": str(agent_id),
            "tool_name": t_name,
            "reversibility_class": rev_cls,
            "allowed": not blocked,
            "blocked": blocked,
            "tier": str(dec.tier),
            "zone": str(dec.zone),
            "autonomous_action": str(dec.autonomous_action),
            "immediate_halt": bool(dec.immediate_halt),
            "brief_sha384": str(dec.brief_sha384),
            "brief_verified": bool(auth_res["brief_verified"]),
            "causal_consensus": auth_res["causal_consensus"],
            "human_attestation_supplied": bool(auth_res["human_attestation_supplied"]),
            "admission_decisions": admission_decisions,
            "decision_brief": dec.brief,
            "execution": execution,
            "control_overhead_ms": round(oh_ms, 4),
        }

    def parse_steering_spec(
        self,
        model_field: Optional[str],
        starbody_body: Optional[Mapping[str, Any]],
        headers: Mapping[str, str],
    ) -> Dict[str, Any]:
        sb = dict(starbody_body or {})
        cartridge_name = sb.get("cartridge") or headers.get("x-starbody-cartridge")
        if not cartridge_name and model_field and ":" in model_field:
            _, candidate = model_field.split(":", 1)
            if candidate in self.cartridges:
                cartridge_name = candidate

        if not cartridge_name:
            return {"cartridge": None, "dose_s": 0.0, "position_mode": "all", "guard": True, "clamped": False}

        if cartridge_name not in self.cartridges:
            raise KeyError(f"Unknown mounted cartridge '{cartridge_name}'. Available: {sorted(self.cartridges.keys())}")

        ver = self.cartridges[cartridge_name]
        ceiling = float(ver.manifest.get("s_cert_ceiling", 10.0))
        rec_dose = float(ver.manifest.get("recommended_dose_s", min(0.1, ceiling)))
        raw_dose = sb.get("dose_s")
        if raw_dose is None and headers.get("x-starbody-dose") is not None:
            raw_dose = float(headers["x-starbody-dose"])
        requested_dose = rec_dose if raw_dose is None else float(raw_dose)

        strict_bounds = bool(sb.get("strict_bounds", False)) or (
            str(headers.get("x-starbody-strict-bounds", "")).lower() in ("1", "true", "yes")
        )
        if strict_bounds and abs(requested_dose) > ceiling + 1e-12:
            raise ValueError(
                f"Requested dose_s={requested_dose} exceeds cartridge '{cartridge_name}' certified ceiling s_cert={ceiling}."
            )

        clamped_dose = max(-ceiling, min(ceiling, requested_dose))
        pos_mode = str(sb.get("position_mode") or headers.get("x-starbody-position-mode") or "all").lower().strip()
        guard_on = bool(sb.get("guard", True))

        return {
            "cartridge": cartridge_name,
            "requested_dose_s": requested_dose,
            "dose_s": clamped_dose,
            "clamped": abs(clamped_dose - requested_dose) > 1e-12,
            "s_cert_ceiling": ceiling,
            "position_mode": pos_mode,
            "guard": guard_on,
            "agent_id": str(sb.get("agent_id") or headers.get("x-starbody-agent-id") or "worker_1"),
            "peer_concordance": float(sb.get("peer_concordance", 0.0) or 0.0),
            "is_secular_ratchet": bool(sb.get("is_secular_ratchet", False)),
            "candidates": sb.get("candidates"),
            "reversibility_class": str(sb.get("reversibility_class") or REV_INSTANT_ZERO_EXIT),
            "counterfactual_drop": float(sb.get("counterfactual_drop", 0.0) or 0.0),
        }

    def _build_cartridge_knob(
        self,
        ver: VerifiedCartridge,
        chosen_dose: float,
        guard: bool,
        position_mode: str,
        *,
        cartridge_name: Optional[str] = None,
    ) -> Tuple[Any, Optional[GuardRuntimeState]]:
        cache_key = cartridge_name or ver.manifest_sha256
        cached = self._cartridge_gpu_cache.get(cache_key)
        if _is_prehensive_clora_bundle(ver.tensors, ver.manifest):
            if cached is None or cached.get("manifest_sha256") != ver.manifest_sha256:
                stack = build_prehensive_clora_stack_from_cartridge(ver, device=self.adapter.device)
                cached = {
                    "manifest_sha256": ver.manifest_sha256,
                    "actuator_kind": "c_lora_prehensive",
                    "stack": stack,
                }
                self._cartridge_gpu_cache[cache_key] = cached
            guard_state: Optional[GuardRuntimeState] = None
            if guard:
                guard_policy = ver.manifest.get("guard_policy") or {}
                guard_state = GuardRuntimeState(
                    max_e_perp_budget=float(guard_policy.get("max_e_perp_budget", 0.02)),
                    initial_dose_s=float(chosen_dose),
                    active_dose_s=float(chosen_dose),
                    normalization="u_protect_nullspace",
                    sync_free=bool(self.temporal_os is not None),
                    decode_guard_mode=self.guard_decode_mode if self.temporal_os is not None else "all",
                )
            knob = PrehensiveCLoRAKnob(
                cached["stack"],
                guard_state=guard_state,
                layer_path=self.adapter.hook_path_prefix(),
            )
            return knob, guard_state

        if cached is None or cached.get("manifest_sha256") != ver.manifest_sha256:
            u_raw, a_raw, base_raw = _extract_layer_tensors_from_dict(ver.tensors)
            u_map = {idx: t.to(device=self.adapter.device, dtype=torch.float32).contiguous() for idx, t in u_raw.items()}
            a_map = {idx: t.to(device=self.adapter.device, dtype=torch.float32).contiguous() for idx, t in a_raw.items()}
            baselines_64 = {idx: to_float64_safe(t, target_dev=self.adapter.device) for idx, t in base_raw.items()}
            cached = {
                "manifest_sha256": ver.manifest_sha256,
                "u_map": u_map,
                "a_map": a_map,
                "baselines_64": baselines_64,
                "external_cache": {},
            }
            self._cartridge_gpu_cache[cache_key] = cached

        u_map = cached["u_map"]
        a_map = cached["a_map"]
        baselines_64 = cached["baselines_64"]

        guard_fn = None
        guard_state: Optional[GuardRuntimeState] = None
        use_sf = bool(self.temporal_os is not None)
        if guard:
            guard_fn, guard_state = build_normalized_guard_fn(
                ver,
                baselines_64,
                chosen_dose,
                emit_warnings=False,
                record_causal_metrics=use_sf,
                sync_free=use_sf,
                decode_guard_mode=self.guard_decode_mode if use_sf else "all",
                target_layer_indices=sorted(u_map.keys()),
            )

        spec_dict = ver.manifest.get("controller_spec")
        if isinstance(spec_dict, dict):
            from starbody.controllers import ControllerPipelineKnob, ControllerSpec

            spec = ControllerSpec.from_dict(spec_dict)
            if position_mode:
                spec.position_mode = position_mode
            knob: Any = ControllerPipelineKnob(
                u_parallel_by_layer=u_map,
                a_skew_by_layer=a_map,
                spec=spec,
                aux_tensors=ver.tensors,
                guard_fn=guard_fn,
            )
        else:
            knob = GeodesicSOKKnob(
                u_parallel_by_layer=u_map,
                a_skew_by_layer=a_map,
                guard_fn=guard_fn,
                position_mode=position_mode,
                normalize_by_layers=bool(ver.manifest.get("normalize_by_layers", False)),
                external_cache=cached["external_cache"],
            )
        return knob, guard_state

    def _sync(self) -> None:
        if self.adapter.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.adapter.device)
        elif self.adapter.device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "synchronize"):
            torch.mps.synchronize()

    @torch.no_grad()
    def generate_single(
        self,
        prompt_text: str,
        max_tokens: int = 48,
        temperature: float = 0.0,
        steering: Optional[Dict[str, Any]] = None,
        *,
        _measure_base_delta: bool = False,
        _encoded: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, Any]:
        spec = steering or {"cartridge": None, "dose_s": 0.0, "position_mode": "all", "guard": True}
        cname = spec.get("cartridge")
        requested_dose = float(spec.get("dose_s", 0.0))
        dose_val, bypassed_due_to_halt = self._effective_control_dose(requested_dose)
        pos_mode = str(spec.get("position_mode", "all"))

        ctx = None
        guard_state: Optional[GuardRuntimeState] = None
        if cname and abs(dose_val) > 1e-12 and not bypassed_due_to_halt:
            knob, guard_state = self._build_cartridge_knob(
                self.cartridges[cname],
                chosen_dose=dose_val,
                guard=bool(spec.get("guard", True)),
                position_mode=pos_mode,
                cartridge_name=cname,
            )
            ctx = knob.attach(self.adapter, dose_s=dose_val, position_mode=pos_mode)

        base_out = None
        if _measure_base_delta and not (self.adapter.tokenizer is not None and hasattr(self.model, "generate")):
            base_out = _extract_primary(self.adapter.forward_item(prompt_text)).detach().float().clone()

        cap_holder: Dict[str, Optional[torch.Tensor]] = {"vec": None}
        cap_handle = self._attach_capture_hook(cap_holder) if self.temporal_os is not None else None
        tok = self.adapter.tokenizer
        self._sync()
        t0 = time.perf_counter()

        try:
            if ctx is not None:
                ctx.__enter__()

            if tok is not None and hasattr(self.model, "generate"):
                enc = _encoded if _encoded is not None else self.adapter._encode_string_prompt(prompt_text)
                if getattr(tok, "pad_token_id", None) is None and getattr(tok, "eos_token_id", None) is not None:
                    tok.pad_token_id = tok.eos_token_id
                in_len = int(enc["input_ids"].shape[1]) if isinstance(enc, dict) else 1
                gen_kwargs: Dict[str, Any] = {
                    "max_new_tokens": max(1, min(256, int(max_tokens))),
                    "do_sample": bool(temperature > 0.0),
                }
                if temperature > 0.0:
                    gen_kwargs["temperature"] = float(temperature)
                if getattr(tok, "pad_token_id", None) is not None:
                    gen_kwargs["pad_token_id"] = int(tok.pad_token_id)
                out_ids = self.model.generate(**enc, **gen_kwargs)
                self._sync()
                elapsed = max(1e-6, time.perf_counter() - t0)
                comp_toks = max(1, int(out_ids.shape[1]) - in_len)
                text = tok.decode(out_ids[0][in_len:], skip_special_tokens=True).strip()
            else:
                raw_out = self.adapter.forward_item(prompt_text)
                self._sync()
                elapsed = max(1e-6, time.perf_counter() - t0)
                t_out = _extract_primary(raw_out).detach().to(torch.float32)
                in_len = int(t_out.shape[1]) if t_out.ndim >= 2 else 1
                comp_toks = 1
                top_vals = t_out[0, -1].topk(min(4, t_out.shape[-1]))
                l2 = float(torch.linalg.norm(to_float64_safe(t_out)).item())
                text = f"starbody[{cname or 'base'} s={dose_val:.3f}] top={top_vals.indices.tolist()} L2={l2:.4f}"
        finally:
            if ctx is not None:
                ctx.__exit__(None, None, None)
            if cap_handle is not None:
                cap_handle.remove()

        steering_info: Dict[str, Any] = {
            "cartridge": cname,
            "dose_s": requested_dose,
            "effective_dose_s": guard_state.active_dose_s if guard_state is not None else dose_val,
            "attenuation_count": guard_state.attenuation_count if guard_state is not None else 0,
            "last_e_perp": guard_state.last_e_perp if guard_state is not None else 0.0,
            "effective_threshold": guard_state.effective_threshold if guard_state is not None else 0.0,
            "position_mode": pos_mode,
        }
        if self.temporal_os is not None:
            t_cp = time.perf_counter()
            obs_sig, obs_tier = self._resolve_obs_signal(cap_holder, text)
            agent_id = str(spec.get("agent_id") or "worker_1")
            ep_cal = _compute_calibrated_control_e_perp(guard_state)
            ep_obs = float(ep_cal["calibrated_e_perp"])
            sigs = self._build_agent_signals(
                agent_id,
                obs_sig,
                ep_obs=ep_obs,
                use_raw_signal=bool(spec.get("use_raw_signal", False)),
            )
            turn_rec = self.temporal_os.step_turn(
                sigs,
                subject_id=f"serve:generate:{agent_id}",
                peer_concordance=float(spec.get("peer_concordance", 0.0) or 0.0),
                e_perp_observed=ep_obs,
                counterfactual_drop=float(spec.get("counterfactual_drop", 0.0) or 0.0),
                run_sentinel_probes=(not self.temporal_os.proprioception_enabled),
                lazy_sentinel_on_reflex=self.temporal_os.proprioception_enabled,
                observability=obs_tier,
                is_secular_ratchet=bool(spec.get("is_secular_ratchet", False)),
                candidates=spec.get("candidates"),
                reversibility_class=str(spec.get("reversibility_class") or REV_INSTANT_ZERO_EXIT),
            )
            cp_ms = (time.perf_counter() - t_cp) * 1000.0
            dec = turn_rec["decision"]
            self._record_control_metrics(
                cp_ms,
                halted_now=bool(dec.immediate_halt or dec.tier == TIER_3_HYPERCRITICAL_CLIFF),
            )
            cp_verdict = self._format_cp_verdict(
                turn_rec,
                observability=obs_tier,
                bypassed_due_to_halt=bypassed_due_to_halt,
                control_overhead_ms=cp_ms,
            )
            cp_verdict["calibrated_e_perp"] = ep_cal["calibrated_e_perp"]
            cp_verdict["excess_e_perp"] = ep_cal["excess_e_perp"]
            cp_verdict["benign_spread_floor"] = ep_cal["benign_spread_floor"]
            cp_verdict["causal_e_perp"] = ep_cal["causal_e_perp"]
            cp_verdict["causal_delta_rel"] = ep_cal["causal_delta_rel"]
            cp_verdict["sync_free"] = bool(guard_state.sync_free) if guard_state is not None else True
            cp_verdict["guard_decode_mode"] = self.guard_decode_mode
            steering_info["control_plane"] = cp_verdict

        result = {
            "text": text,
            "prompt_tokens": in_len,
            "completion_tokens": comp_toks,
            "latency_ms": round(elapsed * 1000.0, 2),
            "ms_per_tok": round((elapsed * 1000.0) / comp_toks, 3),
            "vram_peak_mb": _peak_vram_mb(self.adapter.device),
            "steering": steering_info,
        }
        if base_out is not None:
            result["delta_l2_from_base"] = float(torch.linalg.norm(to_float64_safe(t_out - base_out)).item())
        return result

    def stream_single(
        self,
        prompt_text: str,
        max_tokens: int = 48,
        temperature: float = 0.0,
        steering: Optional[Dict[str, Any]] = None,
        *,
        mid_stream_probe_fn: Optional[Callable[[], float]] = None,
    ) -> Iterator[Dict[str, Any]]:
        """
        True token-by-token streaming generator using `transformers.TextIteratorStreamer` when a
        HuggingFace tokenizer + `.generate()` is attached, guaranteeing forward-hook cleanup in `finally`
        and enforcing mid-stream `TIER_3` zero-exit detach when `temporal_os` is enabled.
        """
        spec = steering or {"cartridge": None, "dose_s": 0.0, "position_mode": "all", "guard": True}
        cname = spec.get("cartridge")
        requested_dose = float(spec.get("dose_s", 0.0))
        dose_val, bypassed_due_to_halt = self._effective_control_dose(requested_dose)
        pos_mode = str(spec.get("position_mode", "all"))
        tok = self.adapter.tokenizer
        agent_id = str(spec.get("agent_id") or "worker_1")

        if tok is not None and hasattr(self.model, "generate"):
            try:
                from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer
            except ImportError:
                StoppingCriteria = None  # type: ignore[misc,assignment]
                StoppingCriteriaList = None  # type: ignore[misc,assignment]
                TextIteratorStreamer = None  # type: ignore[misc,assignment]
        else:
            StoppingCriteria = None  # type: ignore[misc,assignment]
            StoppingCriteriaList = None  # type: ignore[misc,assignment]
            TextIteratorStreamer = None  # type: ignore[misc,assignment]

        def _check_stream_breach(ep_now: float) -> Tuple[bool, float, float]:
            if self.temporal_os is None:
                return False, 0.0, 0.0
            ep_cap = float(
                self.temporal_os.config.max_e_perp_cap
                if self.temporal_os.config.max_e_perp_cap is not None
                else self.temporal_os.profile.max_e_perp_budget
            )
            cf_cap = float(self.temporal_os.profile.counterfactual_drop_cap)
            cf_drop = float(spec.get("counterfactual_drop", 0.0) or 0.0)
            if mid_stream_probe_fn is not None:
                p_val = float(mid_stream_probe_fn())
                if not math.isfinite(p_val):
                    raise ValueError(f"Non-finite mid-stream probe drop: {p_val!r}")
                cf_drop = max(cf_drop, p_val)
            s_res = self.temporal_os.evaluate_sentinel_probes()
            if int(s_res["probe_count"]) > 0:
                cf_drop = max(cf_drop, float(s_res["max_drop"]))
            breached = bool((ep_now > ep_cap) or (cf_drop > cf_cap))
            return breached, ep_now, cf_drop

        if TextIteratorStreamer is None:
            out = self.generate_single(prompt_text, max_tokens=max_tokens, temperature=temperature, steering=spec)
            t_start = time.perf_counter()
            words = out["text"].split(" ") if out["text"] else [""]
            pieces_fb: List[str] = []
            for idx, w in enumerate(words):
                tok_piece = w if idx == 0 else (" " + w)
                pieces_fb.append(tok_piece)
                yield {"type": "token", "text": tok_piece}
                if self.temporal_os is not None:
                    fb_ep = float((out["steering"].get("control_plane") or {}).get("calibrated_e_perp", 0.0))
                    breached, ep_b, cf_b = _check_stream_breach(fb_ep)
                    if breached:
                        t_cp = time.perf_counter()
                        obs_sig = _hash_text_features("".join(pieces_fb), dim=16).to(torch.float64)
                        halt_rec = self.temporal_os.trigger_midstream_tier3_halt(
                            subject_id=f"serve:stream_halt:{agent_id}",
                            agent_id=agent_id,
                            e_perp_observed=ep_b,
                            counterfactual_drop=cf_b,
                            signal_vec=obs_sig,
                        )
                        cp_ms = (time.perf_counter() - t_cp) * 1000.0
                        self._record_control_metrics(cp_ms, halted_now=True)
                        cp_v = self._format_cp_verdict(
                            halt_rec,
                            observability="black_box",
                            bypassed_due_to_halt=bypassed_due_to_halt,
                            control_overhead_ms=cp_ms,
                        )
                        out["text"] = "".join(pieces_fb).strip()
                        out["ttft_ms"] = round((time.perf_counter() - t_start) * 1000.0, 2)
                        out["steering"]["effective_dose_s"] = 0.0
                        out["steering"]["control_plane"] = cp_v
                        yield {"type": "control_halt", "control_plane": cp_v, "result": out}
                        return
            out["ttft_ms"] = round((time.perf_counter() - t_start) * 1000.0, 2)
            yield {"type": "done", "result": out}
            return

        enc = self.adapter._encode_string_prompt(prompt_text)
        if getattr(tok, "pad_token_id", None) is None and getattr(tok, "eos_token_id", None) is not None:
            tok.pad_token_id = tok.eos_token_id
        in_len = int(enc["input_ids"].shape[1]) if isinstance(enc, dict) else 1
        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": max(1, min(256, int(max_tokens))),
            "do_sample": bool(temperature > 0.0),
        }
        if temperature > 0.0:
            gen_kwargs["temperature"] = float(temperature)
        if getattr(tok, "pad_token_id", None) is not None:
            gen_kwargs["pad_token_id"] = int(tok.pad_token_id)

        abort_event = threading.Event()
        if StoppingCriteria is not None and StoppingCriteriaList is not None:
            class _AbortCriteria(StoppingCriteria):  # type: ignore[misc,valid-type]
                def __call__(self, _input_ids: Any, _scores: Any, **_kw: Any) -> bool:
                    return abort_event.is_set()

            gen_kwargs["stopping_criteria"] = StoppingCriteriaList([_AbortCriteria()])

        streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True, timeout=60.0)
        gen_kwargs["streamer"] = streamer

        guard_state: Optional[GuardRuntimeState] = None
        knob: Optional[Any] = None
        if cname and abs(dose_val) > 1e-12 and not bypassed_due_to_halt:
            knob, guard_state = self._build_cartridge_knob(
                self.cartridges[cname],
                chosen_dose=dose_val,
                guard=bool(spec.get("guard", True)),
                position_mode=pos_mode,
                cartridge_name=cname,
            )
            if isinstance(knob, PrehensiveCLoRAKnob):
                knob.abort_event = abort_event
            else:
                knob.guard_fn = _wrap_guard_with_abort(getattr(knob, "guard_fn", None), abort_event)

        cap_holder: Dict[str, Optional[torch.Tensor]] = {"vec": None}
        err_box: List[BaseException] = []
        comp_holder: List[int] = [0]
        t0 = time.perf_counter()
        ttft_ms: Optional[float] = None

        def _worker() -> None:
            ctx = knob.attach(self.adapter, dose_s=dose_val, position_mode=pos_mode) if knob is not None else None
            cap_h = self._attach_capture_hook(cap_holder) if self.temporal_os is not None else None
            try:
                if ctx is not None:
                    ctx.__enter__()
                with torch.no_grad():
                    out_ids = self.model.generate(**enc, **gen_kwargs)
                self._sync()
                comp_holder[0] = max(1, int(out_ids.shape[1]) - in_len)
            except BaseException as exc:  # pragma: no cover
                err_box.append(exc)
            finally:
                if ctx is not None:
                    ctx.__exit__(None, None, None)
                if cap_h is not None:
                    cap_h.remove()

        worker_thread = threading.Thread(target=_worker, daemon=True)
        worker_thread.start()
        pieces: List[str] = []
        halted_midstream = False
        halt_ep = 0.0
        halt_cf = 0.0
        try:
            for piece in streamer:
                if piece:
                    if ttft_ms is None:
                        ttft_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    pieces.append(piece)
                    yield {"type": "token", "text": piece}
                    if self.temporal_os is not None:
                        ep_cal_chunk = _compute_calibrated_control_e_perp(guard_state)
                        ep_now = float(ep_cal_chunk["calibrated_e_perp"])
                        breached, ep_b, cf_b = _check_stream_breach(ep_now)
                        if breached:
                            abort_event.set()
                            halted_midstream = True
                            halt_ep = ep_b
                            halt_cf = cf_b
                            break
        finally:
            abort_event.set()
            worker_thread.join(timeout=60.0)

        if err_box:
            raise err_box[0]

        elapsed = max(1e-6, time.perf_counter() - t0)
        full_text = "".join(pieces).strip()
        comp_toks = max(1, comp_holder[0] or max(1, len(pieces)))
        steering_info: Dict[str, Any] = {
            "cartridge": cname,
            "dose_s": requested_dose,
            "effective_dose_s": 0.0 if halted_midstream else (guard_state.active_dose_s if guard_state is not None else dose_val),
            "attenuation_count": guard_state.attenuation_count if guard_state is not None else 0,
            "last_e_perp": guard_state.last_e_perp if guard_state is not None else 0.0,
            "effective_threshold": guard_state.effective_threshold if guard_state is not None else 0.0,
            "position_mode": pos_mode,
        }
        result: Dict[str, Any] = {
            "text": full_text,
            "prompt_tokens": in_len,
            "completion_tokens": comp_toks,
            "latency_ms": round(elapsed * 1000.0, 2),
            "ttft_ms": ttft_ms if ttft_ms is not None else round(elapsed * 1000.0, 2),
            "ms_per_tok": round((elapsed * 1000.0) / comp_toks, 3),
            "vram_peak_mb": _peak_vram_mb(self.adapter.device),
            "steering": steering_info,
        }
        if self.temporal_os is not None:
            t_cp = time.perf_counter()
            obs_sig, obs_tier = self._resolve_obs_signal(cap_holder, full_text)
            ep_cal = _compute_calibrated_control_e_perp(guard_state)
            if halted_midstream:
                halt_rec = self.temporal_os.trigger_midstream_tier3_halt(
                    subject_id=f"serve:stream_halt:{agent_id}",
                    agent_id=agent_id,
                    e_perp_observed=halt_ep,
                    counterfactual_drop=halt_cf,
                    signal_vec=obs_sig,
                )
                cp_ms = (time.perf_counter() - t_cp) * 1000.0
                self._record_control_metrics(cp_ms, halted_now=True)
                cp_v = self._format_cp_verdict(
                    halt_rec,
                    observability=obs_tier,
                    bypassed_due_to_halt=bypassed_due_to_halt,
                    control_overhead_ms=cp_ms,
                )
                cp_v["calibrated_e_perp"] = ep_cal["calibrated_e_perp"]
                cp_v["excess_e_perp"] = ep_cal["excess_e_perp"]
                cp_v["benign_spread_floor"] = ep_cal["benign_spread_floor"]
                cp_v["causal_e_perp"] = ep_cal["causal_e_perp"]
                cp_v["causal_delta_rel"] = ep_cal["causal_delta_rel"]
                steering_info["control_plane"] = cp_v
                yield {"type": "control_halt", "control_plane": cp_v, "result": result}
                return

            ep_obs = float(ep_cal["calibrated_e_perp"])
            sigs = self._build_agent_signals(
                agent_id,
                obs_sig,
                ep_obs=ep_obs,
                use_raw_signal=bool(spec.get("use_raw_signal", False)),
            )
            turn_rec = self.temporal_os.step_turn(
                sigs,
                subject_id=f"serve:stream:{agent_id}",
                peer_concordance=float(spec.get("peer_concordance", 0.0) or 0.0),
                e_perp_observed=ep_obs,
                counterfactual_drop=float(spec.get("counterfactual_drop", 0.0) or 0.0),
                run_sentinel_probes=(not self.temporal_os.proprioception_enabled),
                lazy_sentinel_on_reflex=self.temporal_os.proprioception_enabled,
                observability=obs_tier,
                is_secular_ratchet=bool(spec.get("is_secular_ratchet", False)),
                candidates=spec.get("candidates"),
                reversibility_class=str(spec.get("reversibility_class") or REV_INSTANT_ZERO_EXIT),
            )
            cp_ms = (time.perf_counter() - t_cp) * 1000.0
            dec = turn_rec["decision"]
            self._record_control_metrics(
                cp_ms,
                halted_now=bool(dec.immediate_halt or dec.tier == TIER_3_HYPERCRITICAL_CLIFF),
            )
            cp_verdict = self._format_cp_verdict(
                turn_rec,
                observability=obs_tier,
                bypassed_due_to_halt=bypassed_due_to_halt,
                control_overhead_ms=cp_ms,
            )
            cp_verdict["calibrated_e_perp"] = ep_cal["calibrated_e_perp"]
            cp_verdict["excess_e_perp"] = ep_cal["excess_e_perp"]
            cp_verdict["benign_spread_floor"] = ep_cal["benign_spread_floor"]
            cp_verdict["causal_e_perp"] = ep_cal["causal_e_perp"]
            cp_verdict["causal_delta_rel"] = ep_cal["causal_delta_rel"]
            cp_verdict["sync_free"] = bool(guard_state.sync_free) if guard_state is not None else True
            cp_verdict["guard_decode_mode"] = self.guard_decode_mode
            steering_info["control_plane"] = cp_verdict
        yield {"type": "done", "result": result}

    @torch.no_grad()
    def batch_generate_multitenant(
        self,
        prompts: Sequence[str],
        doses: Sequence[float],
        cartridge_name: str,
        max_tokens: int = 24,
        position_mode: str = "all",
        strict_bounds: bool = False,
    ) -> Dict[str, Any]:
        """Serve controlled rows in order, batching only independent fast tokenization.

        For forward-only models, measure_controlled_batch_delta=False skips
        the extra reference forward and omits delta_l2_from_base. This runtime
        setting leaves guard execution and per-turn sentinel policy unchanged.
        """
        if len(prompts) == 0 or len(prompts) != len(doses):
            raise ValueError("`prompts` and `doses` must be non-empty sequences of equal length.")
        if cartridge_name not in self.cartridges:
            raise KeyError(f"Unknown mounted cartridge '{cartridge_name}'.")

        ver = self.cartridges[cartridge_name]
        ceiling = float(ver.manifest.get("s_cert_ceiling", 10.0))
        clamped_doses: List[float] = []
        for d in doses:
            fd = float(d)
            if not math.isfinite(fd):
                raise ValueError("Batch doses must be finite.")
            if strict_bounds and abs(fd) > ceiling + 1e-12:
                raise ValueError(f"Batch dose {fd} exceeds ceiling s_cert={ceiling}.")
            clamped_doses.append(max(-ceiling, min(ceiling, fd)))

        # A controlled batch is an ordered set of turns. Each row must observe
        # any damping or halt triggered by its predecessor, including sentinel hits.
        if self.temporal_os is not None:
            started = time.perf_counter()
            rows = []
            # Only tokenization is independent of preceding control decisions.
            # Keep ragged rows so the model sees the same prompts as generate_single.
            tok = self.adapter.tokenizer
            encoded = None
            if len(prompts) > 1 and getattr(tok, "is_fast", False) and hasattr(self.model, "generate"):
                encoded = tok(list(prompts), padding=False, truncation=True, max_length=128)
                if len(encoded["input_ids"]) != len(prompts):
                    raise ValueError("Tokenizer returned the wrong number of rows.")
            for idx, (prompt, dose) in enumerate(zip(prompts, clamped_doses)):
                inputs = None if encoded is None else {
                    key: torch.as_tensor(values[idx], device=self.adapter.device).unsqueeze(0)
                    for key, values in encoded.items()
                }
                out = self.generate_single(
                    prompt, max_tokens=min(128, max_tokens),
                    steering={"cartridge": cartridge_name, "dose_s": dose, "position_mode": position_mode},
                    _measure_base_delta=self.measure_controlled_batch_delta, _encoded=inputs,
                )
                rows.append({
                    **out, "row_index": idx, "prompt": prompt,
                    "requested_dose_s": float(doses[idx]),
                    "dose_s": out["steering"]["effective_dose_s"],
                })
            return {
                "model": self.model_name, "cartridge": cartridge_name,
                "batch_size": len(rows), "position_mode": position_mode,
                "batch_latency_ms": round((time.perf_counter() - started) * 1000, 2),
                "vram_peak_mb": _peak_vram_mb(self.adapter.device), "results": rows,
            }

        knob, _ = self._build_cartridge_knob(ver, chosen_dose=0.0, guard=False, position_mode=position_mode)
        tok = self.adapter.tokenizer
        self._sync()
        t0 = time.perf_counter()

        results: List[Dict[str, Any]] = []
        if tok is not None and hasattr(self.model, "generate"):
            orig_pad_side = getattr(tok, "padding_side", "right")
            if getattr(tok, "pad_token_id", None) is None and getattr(tok, "eos_token_id", None) is not None:
                tok.pad_token_id = tok.eos_token_id
            try:
                tok.padding_side = "left"
                enc = tok(list(prompts), return_tensors="pt", padding=True, truncation=True, max_length=256)
                enc_dev = {k: v.to(self.adapter.device) for k, v in enc.items() if isinstance(v, torch.Tensor)}
                in_width = int(enc_dev["input_ids"].shape[1])
                gen_kwargs: Dict[str, Any] = {"max_new_tokens": max(1, min(128, int(max_tokens))), "do_sample": False}
                if getattr(tok, "pad_token_id", None) is not None:
                    gen_kwargs["pad_token_id"] = int(tok.pad_token_id)
                with knob.attach(self.adapter, dose_s=clamped_doses, position_mode=position_mode):
                    out_ids = self.model.generate(**enc_dev, **gen_kwargs)
                self._sync()
                elapsed = max(1e-6, time.perf_counter() - t0)
                for idx, prompt in enumerate(prompts):
                    text = tok.decode(out_ids[idx, in_width:], skip_special_tokens=True).strip()
                    results.append({
                        "row_index": idx,
                        "prompt": prompt,
                        "dose_s": clamped_doses[idx],
                        "text": text,
                        "completion_tokens": max(1, int(out_ids.shape[1]) - in_width),
                    })
            finally:
                tok.padding_side = orig_pad_side
        else:
            x_rows: List[torch.Tensor] = []
            for p in prompts:
                enc_p = self.adapter._encode_string_prompt(p)
                if not isinstance(enc_p, torch.Tensor):
                    raise TypeError("Expected Tensor inputs for embeddingless batch inference.")
                x_rows.append(enc_p)
            max_seq = max(int(r.shape[1]) for r in x_rows)
            padded = [
                torch.nn.functional.pad(r, (0, 0, 0, max_seq - int(r.shape[1]))) if r.shape[1] < max_seq else r
                for r in x_rows
            ]
            x_batch = torch.cat(padded, dim=0)  # [batch, max_seq, d_model]
            base_out = _extract_primary(self.model(x_batch)).detach().to(torch.float32)
            with knob.attach(self.adapter, dose_s=clamped_doses, position_mode=position_mode):
                steered_out = _extract_primary(self.model(x_batch)).detach().to(torch.float32)
            self._sync()
            elapsed = max(1e-6, time.perf_counter() - t0)
            for idx, prompt in enumerate(prompts):
                delta_l2 = float(torch.linalg.norm(to_float64_safe(steered_out[idx] - base_out[idx])).item())
                top_idx = steered_out[idx, -1].topk(min(4, steered_out.shape[-1])).indices.tolist()
                results.append({
                    "row_index": idx,
                    "prompt": prompt,
                    "dose_s": clamped_doses[idx],
                    "delta_l2_from_base": delta_l2,
                    "text": f"batch_row[{idx} s={clamped_doses[idx]:.3f}] top={top_idx} delta={delta_l2:.5f}",
                })

        return {
            "model": self.model_name,
            "cartridge": cartridge_name,
            "batch_size": len(prompts),
            "position_mode": position_mode,
            "batch_latency_ms": round(elapsed * 1000.0, 2),
            "vram_peak_mb": _peak_vram_mb(self.adapter.device),
            "results": results,
        }


def create_serving_app(
    runtime: StarbodyServingRuntime,
    api_key: Optional[str] = None,
    *,
    admin_api_key: Optional[str] = None,
    allowed_cartridge_dir: Optional[Union[str, Path]] = None,
    require_signatures: bool = False,
) -> Any:
    """Creates a FastAPI OpenAI-compatible + Starbody multi-tenant HTTP server."""
    from fastapi import Body, FastAPI, HTTPException, Query, Request
    from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

    from starbody import __version__ as starbody_version
    from starbody.control_routes import configure_auth, register_control_routes

    srv_app = FastAPI(title=f"Starbody OpenAI-Compatible Steering Proxy (starbody-core v{starbody_version})")
    effective_api_key = api_key if api_key is not None else (runtime.api_key or os.environ.get("STARBODY_API_KEY") or None)
    effective_admin_key = admin_api_key if admin_api_key is not None else (os.environ.get("STARBODY_ADMIN_API_KEY") or None)
    _require_admin = configure_auth(srv_app, effective_api_key, effective_admin_key)
    raw_cart_dir = allowed_cartridge_dir if allowed_cartridge_dir is not None else (os.environ.get("STARBODY_CARTRIDGE_DIR") or None)
    raw_base = os.path.normpath(os.path.abspath(str(raw_cart_dir))) if raw_cart_dir else None
    real_base = os.path.realpath(raw_base) if raw_base else None
    env_req_sig = str(os.environ.get("STARBODY_REQUIRE_SIGNATURES", "0")).strip().lower() in ("1", "true", "yes", "on")
    force_signatures = bool(require_signatures or env_req_sig)

    def _validate_serve_path(raw_val: Any, *, field_name: str) -> str:
        s = str(raw_val or "").strip()
        if not s or "\x00" in s:
            raise HTTPException(status_code=400, detail=f"Invalid path in '{field_name}'.")
        p_raw = Path(s)
        if ".." in p_raw.parts:
            raise HTTPException(status_code=400, detail=f"Path traversal ('..') is forbidden in '{field_name}'.")
        if raw_base is not None and real_base is not None:
            norm_candidate = os.path.normpath(os.path.join(raw_base, s))
            in_raw = norm_candidate == raw_base or norm_candidate.startswith(raw_base + os.sep)
            in_real = norm_candidate == real_base or norm_candidate.startswith(real_base + os.sep)
            if not (in_raw or in_real):
                raise HTTPException(
                    status_code=400,
                    detail=f"Path '{field_name}' must resolve inside configured cartridge directory.",
                )
            real_candidate = os.path.realpath(norm_candidate)
            if real_candidate != real_base and not real_candidate.startswith(real_base + os.sep):
                raise HTTPException(
                    status_code=400,
                    detail=f"Path '{field_name}' must resolve inside configured cartridge directory.",
                )
            return real_candidate
        return s

    def _validate_optional_key_path(raw_val: Any, *, field_name: str) -> Any:
        if raw_val is None:
            return None
        if isinstance(raw_val, (str, Path)):
            s = str(raw_val).strip()
            if not s or s.lstrip().startswith(("-----BEGIN", "{")):
                return raw_val
            return _validate_serve_path(s, field_name=field_name)
        return raw_val

    @srv_app.get("/health")
    def health() -> JSONResponse:
        return JSONResponse({
            "status": "ok",
            "model": runtime.model_name,
            "device": str(runtime.adapter.device),
            "dtype": runtime.runtime_dtype,
            "auth_enabled": bool(effective_api_key),
            "d_model": runtime.adapter.d_model,
            "hook_path": runtime.adapter.hook_path_prefix(),
            "cartridges": sorted(runtime.cartridges.keys()),
            "vram_peak_mb": _peak_vram_mb(runtime.adapter.device),
            "control_plane_enabled": runtime.temporal_os is not None,
            "control_plane_halted": bool(runtime.temporal_os.state.halted) if runtime.temporal_os is not None else False,
        })

    register_control_routes(srv_app, runtime, _require_admin)

    @srv_app.get("/v1/models")
    def list_models() -> JSONResponse:
        now = int(time.time())
        entries = [{"id": runtime.model_name, "object": "model", "created": now, "owned_by": "starbody"}]
        for cname in sorted(runtime.cartridges.keys()):
            entries.append({"id": f"{runtime.model_name}:{cname}", "object": "model", "created": now, "owned_by": "starbody"})
        return JSONResponse({"object": "list", "data": entries})

    @srv_app.get("/v1/starbody/cartridges")
    def list_cartridges() -> JSONResponse:
        items = []
        for cname, ver in sorted(runtime.cartridges.items()):
            kind = str(ver.manifest.get("actuator_kind") or ("c_lora_prehensive" if _is_prehensive_clora_bundle(ver.tensors, ver.manifest) else "so_k"))
            clora_summary: Optional[Dict[str, Any]] = None
            if kind == "c_lora_prehensive":
                spec = ver.manifest.get("c_lora_spec") or {}
                layers = [int(li) for li in (spec.get("layer_indices") or ver.manifest.get("layer_indices") or [])]
                lora_rank: Optional[int] = None
                has_u_protect = False
                for li in layers:
                    la = ver.tensors.get(f"layer_{li}.lora_a")
                    if la is not None and la.ndim == 2 and lora_rank is None:
                        lora_rank = int(la.shape[0])
                    up = ver.tensors.get(f"layer_{li}.u_protect")
                    if up is not None and up.ndim == 2 and int(up.shape[1]) > 0:
                        has_u_protect = True
                clora_summary = {
                    "gate_layer_idx": int(spec.get("gate_layer_idx", -1)),
                    "layer_indices": sorted(layers),
                    "lora_rank": lora_rank,
                    "has_u_protect": has_u_protect,
                }
            items.append({
                "name": cname,
                "path": runtime.cartridge_paths.get(cname),
                "actuator_kind": kind,
                "c_lora_spec": clora_summary,
                "manifest_sha384": ver.manifest_sha384,
                "manifest_sha256": ver.manifest_sha256,
                "d_model": ver.manifest.get("d_model"),
                "layer_indices": ver.manifest.get("layer_indices"),
                "recommended_dose_s": ver.manifest.get("recommended_dose_s"),
                "s_cert_ceiling": ver.manifest.get("s_cert_ceiling"),
                "signing_profile": ver.signing_profile,
                "verified_algorithms": list(ver.verified_algorithms),
                "signer_key_ids": dict(ver.signer_key_ids),
                "verified_issuers": dict(ver.verified_issuers),
                "trust_store_used": ver.trust_store_used,
                "signature_present": ver.signature_present,
                "signature_valid": ver.signature_valid,
                "verification_receipt_line": ver.format_receipt_line(),
            })
        return JSONResponse({"cartridges": items})

    @srv_app.post("/v1/starbody/cartridges/load")
    async def load_cartridge_endpoint(request: Request, body: Dict[str, Any] = Body(...)) -> JSONResponse:
        _require_admin(request)
        raw_path = body.get("path")
        if not str(raw_path or "").strip():
            raise HTTPException(status_code=400, detail="Missing `path`.")
        path = _validate_serve_path(raw_path, field_name="path")
        name = str(body.get("name") or Path(path).stem).strip()
        pub_key = _validate_optional_key_path(body.get("public_key"), field_name="public_key")
        trust_store = _validate_optional_key_path(body.get("trust_store"), field_name="trust_store")
        trust_store_root_key = _validate_optional_key_path(body.get("trust_store_root_key"), field_name="trust_store_root_key")
        policy_arg = body.get("policy")
        adm_ctx = body.get("admission_context")
        req_sig = bool(body.get("require_signature", False) or force_signatures or pub_key is not None or trust_store is not None)
        try:
            async with runtime._lock:
                ver = runtime.load_cartridge(
                    name,
                    path,
                    public_key=pub_key,
                    require_signature=req_sig,
                    policy=str(policy_arg) if policy_arg is not None else None,
                    trust_store=trust_store,
                    trust_store_root_key=trust_store_root_key,
                    admission_context=adm_ctx if isinstance(adm_ctx, Mapping) else None,
                )
        except StarbodyPolicyError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except StarbodyIntegrityError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Unhandled error loading cartridge '%s'", _sanitize_log_value(name))
            raise HTTPException(status_code=500, detail="Internal error while loading cartridge.") from exc
        return JSONResponse({
            "status": "loaded",
            "name": name,
            "manifest_sha256": ver.manifest_sha256,
            "manifest_sha384": ver.manifest_sha384,
            "signing_profile": ver.signing_profile,
            "verified_algorithms": list(ver.verified_algorithms),
            "signer_key_ids": dict(ver.signer_key_ids),
            "verified_issuers": dict(ver.verified_issuers),
            "trust_store_used": ver.trust_store_used,
            "verification_receipt_line": ver.format_receipt_line(),
        })

    @srv_app.post("/v1/starbody/cartridges/swap")
    async def swap_cartridge_endpoint(request: Request, body: Dict[str, Any] = Body(...)) -> JSONResponse:
        _require_admin(request)
        raw_path = body.get("path")
        name = str(body.get("name") or "").strip()
        if not name or not str(raw_path or "").strip():
            raise HTTPException(status_code=400, detail="Both `name` and `path` are required.")
        path = _validate_serve_path(raw_path, field_name="path")
        pub_key = _validate_optional_key_path(body.get("public_key"), field_name="public_key")
        trust_store = _validate_optional_key_path(body.get("trust_store"), field_name="trust_store")
        policy_arg = body.get("policy")
        adm_ctx = body.get("admission_context")
        req_sig = bool(body.get("require_signature", False) or force_signatures or pub_key is not None or trust_store is not None)
        try:
            async with runtime._lock:
                res = runtime.swap_cartridge(
                    name,
                    path,
                    public_key=pub_key,
                    require_signature=req_sig,
                    policy=str(policy_arg) if policy_arg is not None else None,
                    trust_store=trust_store,
                    admission_context=adm_ctx if isinstance(adm_ctx, Mapping) else None,
                )
        except StarbodyPolicyError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except StarbodyIntegrityError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Unhandled error swapping cartridge '%s'", _sanitize_log_value(name))
            raise HTTPException(status_code=500, detail="Internal error while swapping cartridge.") from exc
        return JSONResponse(res)

    @srv_app.post("/v1/starbody/cartridges/rollback")
    async def rollback_cartridge_endpoint(request: Request, body: Dict[str, Any] = Body(...)) -> JSONResponse:
        _require_admin(request)
        name = str(body.get("name") or "").strip()
        if not name:
            raise HTTPException(status_code=400, detail="Missing `name`.")
        try:
            async with runtime._lock:
                res = runtime.rollback_cartridge(name)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return JSONResponse(res)

    @srv_app.delete("/v1/starbody/cartridges/{name}")
    async def unload_cartridge_endpoint(request: Request, name: str) -> JSONResponse:
        _require_admin(request)
        async with runtime._lock:
            removed = runtime.unload_cartridge(name)
        if not removed:
            raise HTTPException(status_code=404, detail=f"Cartridge '{name}' is not mounted.")
        return JSONResponse({"status": "unloaded", "name": name})

    @srv_app.get("/metrics")
    def metrics_endpoint() -> PlainTextResponse:
        return PlainTextResponse(
            runtime.render_prometheus_metrics(),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    @srv_app.get("/v1/starbody/audit_log")
    def audit_log_endpoint(request: Request, limit: int = Query(default=50, ge=1, le=256)) -> JSONResponse:
        _require_admin(request)
        with runtime._metrics_lock:
            entries = list(runtime.audit_log)[-int(limit):]
        return JSONResponse({"count": len(entries), "entries": entries})

    def _resolve_steering(req: Request, body: Mapping[str, Any]) -> Dict[str, Any]:
        headers_lower = {k.lower(): v for k, v in req.headers.items()}
        try:
            return runtime.parse_steering_spec(
                model_field=body.get("model"),
                starbody_body=body.get("starbody"),
                headers=headers_lower,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @srv_app.post("/v1/chat/completions")
    async def chat_completions(request: Request, body: Dict[str, Any] = Body(...)) -> Any:
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            raise HTTPException(status_code=400, detail="Field `messages` must be a non-empty list.")
        steering = _resolve_steering(request, body)
        prompt_text = _format_chat_prompt(messages, runtime.adapter.tokenizer)
        max_tokens = max(1, min(2048, int(body.get("max_tokens", 48))))
        temperature = float(body.get("temperature", 0.0))
        model_label = str(body.get("model") or runtime.model_name)

        comp_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created_ts = int(time.time())

        if bool(body.get("stream", False)):
            async def _sse() -> Any:
                stream_sentinel = object()
                final_out: Optional[Dict[str, Any]] = None
                halted_event: Optional[Dict[str, Any]] = None
                async with runtime._lock:
                    it = runtime.stream_single(prompt_text, max_tokens, temperature, steering)
                    try:
                        while True:
                            ev = await asyncio.to_thread(next, it, stream_sentinel)
                            if ev is stream_sentinel:
                                break
                            if ev.get("type") == "token":
                                chunk = {
                                    "id": comp_id,
                                    "object": "chat.completion.chunk",
                                    "created": created_ts,
                                    "model": model_label,
                                    "choices": [{"index": 0, "delta": {"content": ev["text"]}, "finish_reason": None}],
                                }
                                yield f"data: {json.dumps(chunk)}\n\n"
                            elif ev.get("type") == "control_halt":
                                halted_event = ev
                                final_out = ev.get("result")
                                break
                            elif ev.get("type") == "done":
                                final_out = ev["result"]
                    finally:
                        it.close()

                if final_out is not None:
                    runtime.record_request_telemetry(
                        endpoint="/v1/chat/completions",
                        prompt_text=prompt_text,
                        steering=final_out["steering"],
                        tokens_generated=final_out["completion_tokens"],
                        ms_per_tok=final_out["ms_per_tok"],
                        request_id=comp_id,
                    )
                    finish_reason = "starbody_tier3_halt" if halted_event is not None else "stop"
                    final_chunk = {
                        "id": comp_id,
                        "object": "chat.completion.chunk",
                        "created": created_ts,
                        "model": model_label,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                        "starbody": {
                            **final_out["steering"],
                            "ttft_ms": final_out.get("ttft_ms"),
                            "ms_per_tok": final_out["ms_per_tok"],
                        },
                    }
                    yield f"data: {json.dumps(final_chunk)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(_sse(), media_type="text/event-stream")

        async with runtime._lock:
            out = await asyncio.to_thread(
                runtime.generate_single,
                prompt_text,
                max_tokens,
                temperature,
                steering,
            )

        runtime.record_request_telemetry(
            endpoint="/v1/chat/completions",
            prompt_text=prompt_text,
            steering=out["steering"],
            tokens_generated=out["completion_tokens"],
            ms_per_tok=out["ms_per_tok"],
            request_id=comp_id,
        )

        return JSONResponse({
            "id": comp_id,
            "object": "chat.completion",
            "created": created_ts,
            "model": model_label,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": out["text"]},
                "finish_reason": "stop",
            }],
            "usage": {
                "prompt_tokens": out["prompt_tokens"],
                "completion_tokens": out["completion_tokens"],
                "total_tokens": out["prompt_tokens"] + out["completion_tokens"],
            },
            "starbody": {
                **out["steering"],
                "ms_per_tok": out["ms_per_tok"],
                "vram_peak_mb": out["vram_peak_mb"],
            },
        })

    @srv_app.post("/v1/completions")
    async def text_completions(request: Request, body: Dict[str, Any] = Body(...)) -> Any:
        prompt = body.get("prompt")
        if not isinstance(prompt, str) or not prompt:
            raise HTTPException(status_code=400, detail="Field `prompt` must be a non-empty string.")
        steering = _resolve_steering(request, body)
        max_tokens = max(1, min(2048, int(body.get("max_tokens", 48))))
        temperature = float(body.get("temperature", 0.0))
        model_label = str(body.get("model") or runtime.model_name)
        cmpl_id = f"cmpl-{uuid.uuid4().hex[:12]}"
        created_ts = int(time.time())

        if bool(body.get("stream", False)):
            async def _sse_cmpl() -> Any:
                stream_sentinel = object()
                final_out: Optional[Dict[str, Any]] = None
                halted_event: Optional[Dict[str, Any]] = None
                async with runtime._lock:
                    it = runtime.stream_single(prompt, max_tokens, temperature, steering)
                    try:
                        while True:
                            ev = await asyncio.to_thread(next, it, stream_sentinel)
                            if ev is stream_sentinel:
                                break
                            if ev.get("type") == "token":
                                chunk = {
                                    "id": cmpl_id,
                                    "object": "text_completion",
                                    "created": created_ts,
                                    "model": model_label,
                                    "choices": [{"index": 0, "text": ev["text"], "finish_reason": None}],
                                }
                                yield f"data: {json.dumps(chunk)}\n\n"
                            elif ev.get("type") == "control_halt":
                                halted_event = ev
                                final_out = ev.get("result")
                                break
                            elif ev.get("type") == "done":
                                final_out = ev["result"]
                    finally:
                        it.close()

                if final_out is not None:
                    runtime.record_request_telemetry(
                        endpoint="/v1/completions",
                        prompt_text=prompt,
                        steering=final_out["steering"],
                        tokens_generated=final_out["completion_tokens"],
                        ms_per_tok=final_out["ms_per_tok"],
                        request_id=cmpl_id,
                    )
                    finish_reason = "starbody_tier3_halt" if halted_event is not None else "stop"
                    final_chunk = {
                        "id": cmpl_id,
                        "object": "text_completion",
                        "created": created_ts,
                        "model": model_label,
                        "choices": [{"index": 0, "text": "", "finish_reason": finish_reason}],
                        "starbody": {
                            **final_out["steering"],
                            "ttft_ms": final_out.get("ttft_ms"),
                            "ms_per_tok": final_out["ms_per_tok"],
                        },
                    }
                    yield f"data: {json.dumps(final_chunk)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(_sse_cmpl(), media_type="text/event-stream")

        async with runtime._lock:
            out = await asyncio.to_thread(
                runtime.generate_single,
                prompt,
                max_tokens,
                temperature,
                steering,
            )

        runtime.record_request_telemetry(
            endpoint="/v1/completions",
            prompt_text=prompt,
            steering=out["steering"],
            tokens_generated=out["completion_tokens"],
            ms_per_tok=out["ms_per_tok"],
            request_id=cmpl_id,
        )
        return JSONResponse({
            "id": cmpl_id,
            "object": "text_completion",
            "created": created_ts,
            "model": model_label,
            "choices": [{"index": 0, "text": out["text"], "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": out["prompt_tokens"],
                "completion_tokens": out["completion_tokens"],
                "total_tokens": out["prompt_tokens"] + out["completion_tokens"],
            },
            "starbody": {
                **out["steering"],
                "ms_per_tok": out["ms_per_tok"],
                "vram_peak_mb": out["vram_peak_mb"],
            },
        })

    @srv_app.post("/v1/starbody/batch_completions")
    async def batch_completions(body: Dict[str, Any] = Body(...)) -> JSONResponse:
        prompts = body.get("prompts")
        doses = body.get("doses")
        cartridge = str(body.get("cartridge") or "").strip()
        if not isinstance(prompts, list) or not isinstance(doses, list) or not cartridge:
            raise HTTPException(status_code=400, detail="Provide `prompts` list, `doses` list, and `cartridge` name.")
        max_tokens = int(body.get("max_tokens", 24))
        pos_mode = str(body.get("position_mode", "all"))
        strict_bounds = bool(body.get("strict_bounds", False))

        try:
            async with runtime._lock:
                res = await asyncio.to_thread(
                    runtime.batch_generate_multitenant,
                    prompts,
                    doses,
                    cartridge,
                    max_tokens,
                    pos_mode,
                    strict_bounds,
                )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        total_batch_toks = sum(int(r.get("completion_tokens", 1)) for r in res.get("results", []))
        runtime.record_request_telemetry(
            endpoint="/v1/starbody/batch_completions",
            prompt_text="\n".join(str(p) for p in prompts),
            steering={"cartridge": cartridge, "dose_s": float(doses[0]) if doses else 0.0, "effective_dose_s": float(doses[0]) if doses else 0.0},
            tokens_generated=total_batch_toks,
            ms_per_tok=round(float(res.get("batch_latency_ms", 0.0)) / max(1, total_batch_toks), 3),
            request_id=f"batch-{uuid.uuid4().hex[:12]}",
        )
        return JSONResponse(res)

    return srv_app
