"""
Adapter Distillation, Matrix-Free Composition, Compression & Fail-Closed PEFT LoRA Packaging.

Promotes the empirical Tier-3 distillation defaults, factorized Stiefel orthogonalization,
reduced-QR SVD truncation, symmetric int8 factor quantization, and zero-pickle signed
`.starbody` PEFT LoRA wrapping/unwrapping (`wrap_peft_lora` / `unwrap_peft_lora`).
"""

from __future__ import annotations

from dataclasses import dataclass
import hmac
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple, Union

from safetensors.torch import load_file as safetensors_load, save as safetensors_save
import torch

from starbody.cartridge import compile_cartridge, verify_cartridge
from starbody.crypto import (
    StarbodyIntegrityError,
    StarbodyPolicyError,
    compute_digests,
    strict_json_loads,
)
from starbody.domains.profiles import compile_domain_cartridge


DEFAULT_TIER3_LAMBDA_PERP: float = 4.0
PEFT_TENSOR_PREFIX: str = "peft."
PEFT_SCALE_PREFIX: str = "peft_scale."
PEFT_INT8_SCHEME: str = "per_short_axis_int8_v1"

_LAYER_INDEX_RE = re.compile(r"(?:layers?|blocks?|h)\.(\d+)\.")

_ALLOWED_RESTORE_DTYPES: Dict[str, torch.dtype] = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float64": torch.float64,
    "int8": torch.int8,
    "uint8": torch.uint8,
    "int16": torch.int16,
    "int32": torch.int32,
    "bool": torch.bool,
}


@dataclass(frozen=True)
class Tier3DistillConfig:
    """Validated hyperparameter defaults for Tier-3 off-manifold-penalized distillation (E1/E2)."""

    rank: int = 8
    lora_alpha: int = 16
    epochs: int = 6
    lr: float = 4e-4
    lambda_perp: float = DEFAULT_TIER3_LAMBDA_PERP
    separate_refusal_teacher: bool = True


def _validate_lora_pair(name: str, b_mat: torch.Tensor, a_mat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    if not isinstance(b_mat, torch.Tensor) or not isinstance(a_mat, torch.Tensor):
        raise TypeError(f"Factor pair '{name}' must contain torch.Tensor objects.")
    if b_mat.ndim != 2 or a_mat.ndim != 2:
        raise ValueError(
            f"Factor pair '{name}' must contain 2D (B, A) matrices; got {tuple(b_mat.shape)}, {tuple(a_mat.shape)}."
        )
    if b_mat.shape[1] != a_mat.shape[0]:
        raise ValueError(
            f"Factor pair '{name}' rank mismatch: B has shape {tuple(b_mat.shape)}, A has shape {tuple(a_mat.shape)}."
        )
    return b_mat.detach().cpu().to(torch.float64), a_mat.detach().cpu().to(torch.float64)


def compose_factorized_lora_deltas(
    pairs_a: Mapping[str, Tuple[torch.Tensor, torch.Tensor]],
    scale_a: float,
    pairs_b: Mapping[str, Tuple[torch.Tensor, torch.Tensor]],
    scale_b: float,
    *,
    orthogonalize: bool = True,
    output_dtype: torch.dtype = torch.float32,
) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
    """
    Composes two factorized LoRA delta dicts `{module_key: (B, A)}` without materializing dense
    `d_out x d_in` matrices.

    When `orthogonalize=True`, projects `B_b` onto the orthogonal complement of `range(B_a)` via
    two-pass Stiefel SVD/Gram-Schmidt in float64 even when `scale_a == 0.0`.
    """
    s_a = float(scale_a)
    s_b = float(scale_b)
    composed: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    all_keys = sorted(set(pairs_a.keys()) | set(pairs_b.keys()))

    for key in all_keys:
        in_a = key in pairs_a
        in_b = key in pairs_b
        if in_a and in_b:
            ba64, aa64 = _validate_lora_pair(key, pairs_a[key][0], pairs_a[key][1])
            bb64, ab64 = _validate_lora_pair(key, pairs_b[key][0], pairs_b[key][1])
            if ba64.shape[0] != bb64.shape[0] or aa64.shape[1] != ab64.shape[1]:
                raise ValueError(
                    f"Module '{key}' outer shape mismatch: "
                    f"({ba64.shape[0]}, {aa64.shape[1]}) vs ({bb64.shape[0]}, {ab64.shape[1]})."
                )
            if orthogonalize and ba64.shape[1] > 0:
                u, s, _ = torch.linalg.svd(ba64, full_matrices=False)
                if s.numel() > 0:
                    thresh = 1e-10 * max(float(s[0].item()), 1e-12)
                    q_a = u[:, s > thresh]
                    if q_a.shape[1] > 0:
                        # Two-pass classical Gram-Schmidt for float64 numerical orthogonality.
                        bb64 = bb64 - q_a @ (q_a.T @ bb64)
                        bb64 = bb64 - q_a @ (q_a.T @ bb64)
            b_cat = torch.cat([s_a * ba64, s_b * bb64], dim=1)
            a_cat = torch.cat([aa64, ab64], dim=0)
            composed[key] = (
                b_cat.to(output_dtype).contiguous(),
                a_cat.to(output_dtype).contiguous(),
            )
        elif in_a:
            ba64, aa64 = _validate_lora_pair(key, pairs_a[key][0], pairs_a[key][1])
            composed[key] = (
                (s_a * ba64).to(output_dtype).contiguous(),
                aa64.to(output_dtype).contiguous(),
            )
        else:
            bb64, ab64 = _validate_lora_pair(key, pairs_b[key][0], pairs_b[key][1])
            composed[key] = (
                (s_b * bb64).to(output_dtype).contiguous(),
                ab64.to(output_dtype).contiguous(),
            )
    return composed


def factorized_svd_truncate(
    b_mat: torch.Tensor,
    a_mat: torch.Tensor,
    svd_rank: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Truncates factorized `B @ A` to `svd_rank` via reduced QR + tiny `(r x r)` core SVD
    without materializing the dense `[d_out, d_in]` product.
    """
    rank = int(svd_rank)
    if rank < 1:
        raise ValueError(f"svd_rank must be >= 1, got {svd_rank}.")
    b64, a64 = _validate_lora_pair("factorized_svd_truncate", b_mat, a_mat)

    qb, rb = torch.linalg.qr(b64, mode="reduced")
    qa, ra = torch.linalg.qr(a64.T, mode="reduced")
    core = rb @ ra.T
    u, s, vh = torch.linalg.svd(core, full_matrices=False)
    r_keep = min(rank, int(u.shape[1]), int(vh.shape[0]))
    if r_keep == 0:
        return (
            torch.zeros((b64.shape[0], 0), dtype=b_mat.dtype).contiguous(),
            torch.zeros((0, a64.shape[1]), dtype=a_mat.dtype).contiguous(),
        )
    sq = torch.sqrt(s[:r_keep].clamp(min=0.0))
    b_new = (qb @ u[:, :r_keep]) * sq.unsqueeze(0)
    a_new = sq.unsqueeze(1) * (vh[:r_keep, :] @ qa.T)
    return b_new.to(b_mat.dtype).contiguous(), a_new.to(a_mat.dtype).contiguous()


def quantize_factor_int8(tensor: torch.Tensor, *, axis: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-channel int8 quantization returning `(q_int8, scale_fp32)`."""
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"Expected torch.Tensor, got {type(tensor).__name__}.")
    if tensor.ndim == 0:
        raise ValueError("Cannot per-channel quantize a 0-D scalar tensor.")
    norm_axis = axis if axis >= 0 else tensor.ndim + axis
    if not (0 <= norm_axis < tensor.ndim):
        raise ValueError(f"axis={axis} out of bounds for tensor with {tensor.ndim} dimensions.")

    t32 = tensor.detach().cpu().to(torch.float32)
    reduce_dims = tuple(i for i in range(t32.ndim) if i != norm_axis)
    if reduce_dims:
        max_abs = t32.abs().amax(dim=reduce_dims, keepdim=True)
    else:
        max_abs = t32.abs()
    scale = (max_abs / 127.0).clamp(min=1e-12).to(torch.float32)
    q = torch.round(t32 / scale).clamp(-127, 127).to(torch.int8)
    return q.contiguous(), scale.contiguous()


def dequantize_factor_int8(
    q_tensor: torch.Tensor,
    scale: torch.Tensor,
    *,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Dequantizes a `(q_int8, scale_fp32)` factor pair back to `dtype`."""
    return (q_tensor.to(torch.float32) * scale.to(torch.float32)).to(dtype).contiguous()


def _extract_layer_index(key: str, used: Set[int], fallback_next: int) -> Tuple[int, int]:
    match = _LAYER_INDEX_RE.search(key)
    if match is not None:
        cand = int(match.group(1))
        if cand not in used:
            return cand, fallback_next
    while fallback_next in used:
        fallback_next += 1
    return fallback_next, fallback_next + 1


def _build_peft_summary_tensors(
    raw_tensors: Mapping[str, torch.Tensor],
    *,
    max_layers: int = 4,
) -> Dict[str, torch.Tensor]:
    """
    Constructs valid float32-safe orthonormal `(layer_<idx>.u_parallel, layer_<idx>.a_skew)` pairs
    satisfying `verify_cartridge`'s float64 geometry invariants for PEFT LoRA wrappers.
    """
    limit = max(1, int(max_layers))
    lora_b_keys = [k for k, t in sorted(raw_tensors.items()) if "lora_B" in k and t.ndim == 2 and min(t.shape) >= 1]
    candidates = lora_b_keys or [k for k, t in sorted(raw_tensors.items()) if t.ndim == 2 and min(t.shape) >= 1]

    summary: Dict[str, torch.Tensor] = {}
    used_indices: Set[int] = set()
    next_idx = 0

    for key in candidates[:limit]:
        mat = raw_tensors[key].detach().cpu().to(torch.float64)
        if mat.shape[0] < mat.shape[1]:
            mat = mat.T
        rows, cols = int(mat.shape[0]), int(mat.shape[1])
        k = min(cols, 4, rows)
        idx, next_idx = _extract_layer_index(key, used_indices, next_idx)
        used_indices.add(idx)

        q_ok: Optional[torch.Tensor] = None
        sub = mat[:, :k]
        if float(torch.linalg.norm(sub).item()) > 1e-8:
            q, r = torch.linalg.qr(sub, mode="reduced")
            diag_ok = bool(torch.all(torch.abs(torch.diagonal(r)) > 1e-8).item())
            if diag_ok:
                q32 = q.to(torch.float32).contiguous()
                q64 = q32.to(torch.float64)
                ortho_err = float(torch.linalg.norm(q64.T @ q64 - torch.eye(k, dtype=torch.float64)).item())
                if ortho_err < 1e-6:
                    q_ok = q32
        if q_ok is None:
            q_ok = torch.eye(rows, k, dtype=torch.float32).contiguous()

        summary[f"layer_{idx}.u_parallel"] = q_ok
        summary[f"layer_{idx}.a_skew"] = torch.zeros((k, k), dtype=torch.float32)

    if not summary:
        summary["layer_0.u_parallel"] = torch.eye(2, 1, dtype=torch.float32).contiguous()
        summary["layer_0.a_skew"] = torch.zeros((1, 1), dtype=torch.float32)
    return summary


def wrap_peft_lora(
    adapter_dir: Union[str, Path],
    output_path: Union[str, Path],
    *,
    signing_key: Any = None,
    signing_profile: Optional[str] = None,
    domain_id: Optional[str] = None,
    domain_metadata: Optional[Mapping[str, Any]] = None,
    manifest_extra: Optional[Mapping[str, Any]] = None,
    ledger_path: Optional[Union[str, Path]] = None,
    summary_layers: int = 4,
    enforce_size_limit: bool = True,
    quantize_int8: bool = False,
) -> Dict[str, Any]:
    """
    Packages a PEFT LoRA directory (`adapter_model.safetensors` + optional `adapter_config.json`)
    into a zero-pickle, optionally PQC-signed `.starbody` v2.0.0 cartridge.

    Uses `preserve_dtypes=True` so native `float16`, `bfloat16`, and `int8` PEFT payloads stay
    compact without `float32` bloat (while manifold summary geometry tensors remain `float32`).
    When `quantize_int8=True`, 2D+ floating tensors with `numel >= 64` are additionally
    compressed via `per_short_axis_int8_v1` (short-axis per-rank `int8` + `float32` scale).
    """
    src_dir = Path(adapter_dir)
    safetensors_path = src_dir / "adapter_model.safetensors"
    if not safetensors_path.is_file():
        raise FileNotFoundError(f"PEFT adapter weights not found: {safetensors_path}")

    raw_bytes = safetensors_path.read_bytes()
    source_sha384 = compute_digests(raw_bytes)["sha384"]
    raw_tensors = safetensors_load(str(safetensors_path), device="cpu")
    if not raw_tensors:
        raise StarbodyIntegrityError(f"PEFT adapter '{safetensors_path}' contains no tensors.")

    cfg_path = src_dir / "adapter_config.json"
    has_cfg = cfg_path.is_file()
    adapter_config: Dict[str, Any] = {}
    if has_cfg:
        loaded_cfg = strict_json_loads(cfg_path.read_bytes())
        if not isinstance(loaded_cfg, dict):
            raise StarbodyIntegrityError(f"Expected JSON object in '{cfg_path}'.")
        adapter_config = loaded_cfg

    tensors_dict: Dict[str, torch.Tensor] = {}
    tensor_dtypes: Dict[str, str] = {}
    quantized_keys: List[str] = []
    for k in sorted(raw_tensors.keys()):
        t = raw_tensors[k]
        dtype_name = str(t.dtype).replace("torch.", "")
        if dtype_name not in _ALLOWED_RESTORE_DTYPES:
            raise StarbodyPolicyError(f"Unsupported PEFT tensor dtype '{dtype_name}' on key '{k}'.")
        tensor_dtypes[k] = dtype_name
        if quantize_int8 and t.ndim >= 2 and t.is_floating_point() and int(t.numel()) >= 64:
            short_axis = min(range(t.ndim), key=lambda d: int(t.shape[d]))
            q_t, scale_t = quantize_factor_int8(t, axis=short_axis)
            tensors_dict[f"{PEFT_TENSOR_PREFIX}{k}"] = q_t
            tensors_dict[f"{PEFT_SCALE_PREFIX}{k}"] = scale_t
            quantized_keys.append(k)
        else:
            tensors_dict[f"{PEFT_TENSOR_PREFIX}{k}"] = t

    summary = _build_peft_summary_tensors(raw_tensors, max_layers=summary_layers)
    tensors_dict.update(summary)

    manifest: Dict[str, Any] = dict(manifest_extra or {})
    manifest["artifact_kind"] = "peft_lora_v1"
    peft_manifest_entry: Dict[str, Any] = {
        "format": "starbody.peft_lora.v1",
        "tensor_prefix": PEFT_TENSOR_PREFIX,
        "tensor_count": len(raw_tensors),
        "tensor_dtypes": tensor_dtypes,
        "has_adapter_config": has_cfg,
        "adapter_config": adapter_config,
    }
    if quantized_keys:
        peft_manifest_entry["quantization"] = {
            "scheme": PEFT_INT8_SCHEME,
            "scale_prefix": PEFT_SCALE_PREFIX,
            "quantized_keys": quantized_keys,
        }
    manifest["peft_adapter"] = peft_manifest_entry
    receipt = {
        "source": "wrap_peft_lora",
        "tensor_count": len(raw_tensors),
        "source_safetensors_sha384": source_sha384,
    }

    if domain_id is not None:
        if domain_metadata is None:
            raise StarbodyPolicyError(
                f"`domain_metadata` is required when wrapping PEFT adapter for domain '{domain_id}'."
            )
        out_path = compile_domain_cartridge(
            domain_id,
            output_path,
            manifest,
            tensors_dict,
            receipt,
            domain_metadata=domain_metadata,
            signing_key=signing_key,
            ledger_path=ledger_path,
            signing_profile=signing_profile,
            enforce_size_limit=enforce_size_limit,
            preserve_dtypes=True,
        )
    else:
        out_path = compile_cartridge(
            output_path=output_path,
            manifest_dict=manifest,
            tensors_dict=tensors_dict,
            receipt_dict=receipt,
            signing_key=signing_key,
            ledger_path=ledger_path,
            signing_profile=signing_profile,
            preserve_dtypes=True,
        )

    out_bytes = out_path.read_bytes()
    return {
        "output_path": str(out_path),
        "cartridge_bytes": len(out_bytes),
        "archive_sha384": compute_digests(out_bytes)["sha384"],
        "tensor_count": len(raw_tensors),
        "domain_id": domain_id,
        "quantize_int8": bool(quantized_keys),
        "quantized_tensor_count": len(quantized_keys),
    }


def unwrap_peft_lora(
    cartridge_path: Union[str, Path],
    output_dir: Union[str, Path],
    *,
    public_key: Any = None,
    trust_store: Any = None,
    trust_store_root_key: Any = None,
    require_signature: bool = True,
    policy: Optional[str] = None,
    strict_pqc: bool = False,
    expected_archive_sha384: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Fail-closed verification and materialization of a wrapped PEFT LoRA `.starbody` cartridge
    back into `adapter_model.safetensors` (+ `adapter_config.json` when present).

    Defaults to `require_signature=True` so unsigned or unpinned archives are rejected before
    creating or modifying files inside `output_dir`. Supports `per_short_axis_int8_v1`
    dequantization back to each tensor's recorded dtype.
    """
    path = Path(cartridge_path)
    if not path.exists():
        raise StarbodyIntegrityError(f"Cartridge file not found: {path}")

    raw_archive_bytes = path.read_bytes()
    actual_archive_sha384 = compute_digests(raw_archive_bytes)["sha384"]
    if expected_archive_sha384 is not None:
        exp = str(expected_archive_sha384).strip().lower()
        if len(exp) != 96 or not hmac.compare_digest(actual_archive_sha384, exp):
            raise StarbodyIntegrityError(
                f"Whole-archive SHA-384 mismatch: expected '{exp}', got '{actual_archive_sha384}'."
            )

    eff_require_sig = bool(require_signature or strict_pqc)
    verified = verify_cartridge(
        path,
        public_key=public_key,
        require_signature=eff_require_sig,
        policy=policy,
        trust_store=trust_store,
        trust_store_root_key=trust_store_root_key,
    )
    if strict_pqc and not any(alg in ("ml-dsa-87", "ml-dsa-65") for alg in verified.verified_algorithms):
        raise StarbodyPolicyError(
            f"strict_pqc=True requires verified ML-DSA-87 or ML-DSA-65 signature; got {verified.verified_algorithms}."
        )

    peft_meta = verified.manifest.get("peft_adapter")
    if not isinstance(peft_meta, Mapping) or peft_meta.get("format") != "starbody.peft_lora.v1":
        raise StarbodyPolicyError("Cartridge does not contain a valid `starbody.peft_lora.v1` payload.")

    prefix = str(peft_meta.get("tensor_prefix", PEFT_TENSOR_PREFIX))
    if not prefix:
        raise StarbodyIntegrityError("Invalid empty `tensor_prefix` in `peft_adapter` metadata.")
    dtype_map = peft_meta.get("tensor_dtypes")
    if not isinstance(dtype_map, Mapping) or not dtype_map:
        raise StarbodyIntegrityError("Missing or empty `tensor_dtypes` map in `peft_adapter` metadata.")
    expected_keys = {str(k) for k in dtype_map.keys()}

    quant_meta = peft_meta.get("quantization")
    scale_prefix: Optional[str] = None
    quantized_keys: Set[str] = set()
    if quant_meta is not None:
        if not isinstance(quant_meta, Mapping):
            raise StarbodyIntegrityError("Malformed `quantization` object in `peft_adapter` metadata.")
        if quant_meta.get("scheme") != PEFT_INT8_SCHEME:
            raise StarbodyPolicyError(f"Unsupported PEFT quantization scheme: {quant_meta.get('scheme')!r}.")
        scale_prefix = str(quant_meta.get("scale_prefix", PEFT_SCALE_PREFIX))
        if not scale_prefix or scale_prefix == prefix:
            raise StarbodyIntegrityError("Invalid `scale_prefix` in `peft_adapter.quantization`.")
        q_keys_raw = quant_meta.get("quantized_keys")
        if not isinstance(q_keys_raw, list) or not q_keys_raw or not all(isinstance(k, str) and k for k in q_keys_raw):
            raise StarbodyIntegrityError("Invalid `quantized_keys` list in `peft_adapter.quantization`.")
        if len(q_keys_raw) != len(set(q_keys_raw)):
            raise StarbodyIntegrityError("Duplicate keys in `peft_adapter.quantization.quantized_keys`.")
        quantized_keys = set(q_keys_raw)
        if not quantized_keys.issubset(expected_keys):
            extra_q = sorted(quantized_keys - expected_keys)
            raise StarbodyIntegrityError(f"`quantized_keys` references unknown tensor(s): {extra_q}.")

    scales: Dict[str, torch.Tensor] = {}
    for full_key in sorted(verified.tensors.keys()):
        if scale_prefix is not None and full_key.startswith(scale_prefix):
            orig_key = full_key[len(scale_prefix) :]
            if not orig_key or orig_key not in quantized_keys:
                raise StarbodyIntegrityError(
                    f"Unexpected quantization scale tensor '{full_key}' not registered in `quantized_keys`."
                )
            scales[orig_key] = verified.tensors[full_key].detach().cpu()
        elif quant_meta is None and full_key.startswith(PEFT_SCALE_PREFIX):
            raise StarbodyIntegrityError(
                f"Unexpected quantization scale tensor '{full_key}' present without `quantization` metadata."
            )

    if quantized_keys and set(scales.keys()) != quantized_keys:
        missing_s = sorted(quantized_keys - set(scales.keys()))
        raise StarbodyIntegrityError(f"Missing quantization scale tensor(s): {missing_s}.")

    restored: Dict[str, torch.Tensor] = {}
    for full_key in sorted(verified.tensors.keys()):
        if not full_key.startswith(prefix):
            continue
        orig_key = full_key[len(prefix) :]
        if not orig_key or orig_key not in dtype_map:
            raise StarbodyIntegrityError(f"Unexpected PEFT tensor '{orig_key}' absent from `tensor_dtypes`.")
        dtype_name = str(dtype_map[orig_key])
        target_dtype = _ALLOWED_RESTORE_DTYPES.get(dtype_name)
        if target_dtype is None:
            raise StarbodyPolicyError(f"Unsupported restore dtype '{dtype_name}' for tensor '{orig_key}'.")
        raw_t = verified.tensors[full_key].detach().cpu()
        if orig_key in quantized_keys:
            if raw_t.dtype != torch.int8:
                raise StarbodyIntegrityError(
                    f"Quantized PEFT tensor '{orig_key}' must have dtype int8, got {raw_t.dtype}."
                )
            restored[orig_key] = dequantize_factor_int8(raw_t, scales[orig_key], dtype=target_dtype)
        else:
            restored[orig_key] = raw_t.to(target_dtype).contiguous()

    if not restored or set(restored.keys()) != expected_keys:
        missing = sorted(expected_keys - set(restored.keys()))
        raise StarbodyIntegrityError(f"PEFT payload missing expected tensor(s): {missing}.")

    # Serialize safetensors + JSON completely before touching output_dir on disk.
    out_safetensors = safetensors_save(restored)
    has_cfg = bool(peft_meta.get("has_adapter_config", False))
    cfg_text: Optional[str] = None
    if has_cfg:
        cfg_obj = peft_meta.get("adapter_config")
        if not isinstance(cfg_obj, Mapping):
            raise StarbodyIntegrityError("Malformed `adapter_config` object in `peft_adapter` metadata.")
        cfg_text = json.dumps(dict(cfg_obj), indent=2, sort_keys=True, allow_nan=False) + "\n"

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "adapter_model.safetensors"
    model_path.write_bytes(out_safetensors)
    cfg_path: Optional[Path] = None
    if cfg_text is not None:
        cfg_path = out_dir / "adapter_config.json"
        cfg_path.write_text(cfg_text, encoding="utf-8")

    return {
        "output_dir": str(out_dir),
        "adapter_model_path": str(model_path),
        "adapter_config_path": str(cfg_path) if cfg_path is not None else None,
        "tensor_count": len(restored),
        "archive_sha384": actual_archive_sha384,
        "manifest_sha384": verified.manifest_sha384,
        "signing_profile": verified.signing_profile,
        "verified_algorithms": list(verified.verified_algorithms),
        "verification_receipt": verified.verification_receipt(),
    }


__all__ = [
    "DEFAULT_TIER3_LAMBDA_PERP",
    "PEFT_INT8_SCHEME",
    "PEFT_SCALE_PREFIX",
    "PEFT_TENSOR_PREFIX",
    "Tier3DistillConfig",
    "compose_factorized_lora_deltas",
    "dequantize_factor_int8",
    "factorized_svd_truncate",
    "quantize_factor_int8",
    "unwrap_peft_lora",
    "wrap_peft_lora",
]
