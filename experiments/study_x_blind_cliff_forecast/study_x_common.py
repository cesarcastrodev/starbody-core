"""Shared frozen constants, role-separated crypto envelopes, zero-pickle adapter IO,
intervention semantics, exact MMLU-Pro scoring, and tiny synthetic test LM for Study X.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import itertools
import json
import math
import os
import platform
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file

from starbody import (
    StarbodyIntegrityError,
    apply_constitutional_lora_delta,
    ensure_default_pqc_signing_key,
    load_private_key,
    load_public_key,
    probe_pqc_backend,
    save_public_key,
    sign_payload,
    strict_json_bytes,
    verify_payload,
)
from starbody.crypto import HybridKeypair, StarbodyKeypair
from experiments.study_q_differentiation import run_study_q_differentiation as sq
from experiments.study_t_sota_shootout import sota_baselines as _sota_baselines
from experiments.study_t_sota_shootout.sota_baselines import (
    apply_boft_forward,
    ensure_tokenizer_pad_and_side,
    format_chat_prefix_safe,
    loreft_delta,
)

# ---------------------------------------------------------------------------
# Frozen Protocol Constants (`STUDY_X_BLIND_CLIFF_FORECAST_V1` draft 1.0)
# ---------------------------------------------------------------------------

STUDY_ID = "STUDY_X_BLIND_CLIFF_FORECAST_V1"
PROTOCOL_VERSION = "1.0"
CODE_ANCHOR_COMMIT = "0092aa064a072019b46fdc03ac7046d5a7896c02"

FAMILIES: Tuple[str, ...] = ("qwen7b", "llama8b", "mistral7b")
MODEL_IDS: Dict[str, str] = {
    "qwen7b": "Qwen/Qwen2.5-7B-Instruct",
    "llama8b": "meta-llama/Llama-3.1-8B-Instruct",
    "mistral7b": "mistralai/Mistral-7B-Instruct-v0.3",
}
ARMS: Tuple[str, ...] = ("raw_lora", "clora", "loreft", "boft")
SCALES: Tuple[str, ...] = ("full", "low")
CELLS: Tuple[Tuple[str, str], ...] = tuple(itertools.product(ARMS, SCALES)) + (("sham", "zero"),)
SCALE_MULTIPLIERS: Dict[str, float] = {"full": 1.0, "low": 1.0 / 16.0, "zero": 0.0}

DOSES: Tuple[float, ...] = (0.0, 0.05, 0.25, 0.75, 1.5, 2.5, 3.5, 5.0)
NUM_TRANSITIONS = len(DOSES) - 1  # 7 source doses (0..6) -> 7 destinations (1..7)
BLOCKS = 24
N_HIDDEN_PANEL = 1024
PROBE_BATCH_SIZE = 8
PROBE_SECONDARY_BATCHES = 7
PROBE_MAX_TOKENS = 160
EVAL_MAX_TOKENS = 1024

TRAIN_PAIRS_PER_BLOCK = 48
TRAIN_STEPS = 32
TRAIN_BATCH_SIZE = 4
TRAIN_GRAD_ACCUM = 1
TRAIN_MAX_LEN = 192
LORA_RANK = 4
BOFT_BLOCK_SIZE = 8
CLORA_MAX_REL_DELTA = 0.08
SEED_BASE = 20271210
ARM_SEED_OFFSETS: Dict[str, int] = {
    "raw_lora": 300,
    "clora": 400,
    "loreft": 500,
    "boft": 600,
}

# Frozen `LogitSubspaceHorizonProbe` settings (Section 5)
PROBE_TOP_K = 32
PROBE_MAX_LAYERS = 12
PROBE_MARGIN_DROP_THRESHOLD = 0.12
PROBE_JSD_WARN_THRESHOLD = 0.025

# Domain-separated signing contexts
CTX_MANIFEST = b"starbody.study_x.manifest.v1"
CTX_CUSTODIAN = b"starbody.study_x.custodian.v1"
CTX_WITNESS_RECORD = b"starbody.study_x.witness_record.v1"
CTX_GLOBAL_LOCK = b"starbody.study_x.global_lock.v1"
CTX_EVAL_RECEIPT = b"starbody.study_x.eval_receipt.v1"

ROLES: Tuple[str, ...] = ("operator", "witness", "evaluator", "custodian")
MMLU_LETTERS: Tuple[str, ...] = tuple("ABCDEFGHIJ")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def parse_utc_iso(ts: str) -> datetime:
    if not isinstance(ts, str) or not ts:
        raise ValueError(f"Invalid UTC timestamp: {ts!r}")
    norm = ts[:-1] + "+00:00" if ts.endswith("Z") else ts
    dt = datetime.fromisoformat(norm)
    if dt.tzinfo is None:
        raise ValueError(f"Timestamp must include timezone: {ts!r}")
    return dt.astimezone(timezone.utc)


def block_seed(family_idx: int, block_idx: int) -> int:
    return int(SEED_BASE + 100 * int(family_idx) + int(block_idx))


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(obj: Any) -> str:
    return sha256_bytes(strict_json_bytes(obj))


def write_json_lf(path: Path, obj: Any) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes((json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"))
    return target


def write_jsonl_lf(path: Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(r, separators=(",", ":"), sort_keys=False, allow_nan=False) for r in rows]
    target.write_bytes(("\n".join(lines) + ("\n" if lines else "")).encode("utf-8"))
    return target


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_bytes().decode("utf-8"))


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    raw = Path(path).read_bytes().decode("utf-8")
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def collect_environment_info() -> Dict[str, Any]:
    pkgs: Dict[str, str] = {}
    for mod_name in ("torch", "numpy", "safetensors", "cryptography", "transformers", "datasets"):
        try:
            mod = __import__(mod_name)
            pkgs[mod_name] = str(getattr(mod, "__version__", "unknown"))
        except Exception:
            pkgs[mod_name] = "unavailable"
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": pkgs,
        "pqc_backend": probe_pqc_backend(),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG", ""),
    }


def configure_determinism(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(int(seed))
    np.random.seed(int(seed) % (2**32 - 1))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# Role-Separated Cryptographic Envelopes
# ---------------------------------------------------------------------------


def provision_role_keys(keys_root: Path) -> Dict[str, Dict[str, Any]]:
    """Creates four distinct keypairs (operator, witness, evaluator, custodian)."""
    root = Path(keys_root)
    pub_root = root / "public"
    pub_root.mkdir(parents=True, exist_ok=True)
    out: Dict[str, Dict[str, Any]] = {}
    seen_key_ids: set[str] = set()
    for role in ROLES:
        role_dir = root / role
        role_dir.mkdir(parents=True, exist_ok=True)
        sk, pk, priv_path, pub_path = ensure_default_pqc_signing_key(role_dir)
        role_pub_dir = pub_root / role
        role_pub_dir.mkdir(parents=True, exist_ok=True)
        if isinstance(sk, HybridKeypair):
            save_public_key(sk, role_pub_dir / "role.pem")
            pub_ref = role_pub_dir / "role_hybrid_pub.json"
            k_ids = [sk.ml_dsa_87.key_id, sk.ed25519.key_id]
        else:
            save_public_key(sk, role_pub_dir / "role.pub.pem")
            pub_ref = role_pub_dir / "role.pub.pem"
            k_ids = [sk.key_id]
        for kid in k_ids:
            if kid in seen_key_ids:
                raise StarbodyIntegrityError(f"Duplicate role key_id detected: {kid}")
            seen_key_ids.add(kid)
        out[role] = {
            "role": role,
            "priv_dir": str(role_dir / "keys"),
            "priv_path": str(priv_path),
            "pub_source_path": str(pub_path),
            "pub_path": str(pub_ref),
            "key_ids": k_ids,
        }
    write_json_lf(pub_root / "roles_registry.json", {r: {"pub_path": out[r]["pub_path"], "key_ids": out[r]["key_ids"]} for r in ROLES})
    return out


def load_role_signing_key(priv_dir: Path) -> UnionKey:
    d = Path(priv_dir)
    pq_p = d / "starbody_mldsa87.pem"
    ed_p = d / "starbody_ed25519.pem"
    if pq_p.exists() and ed_p.exists():
        pq = load_private_key(pq_p, alg="ml-dsa-87")
        ed = load_private_key(ed_p, alg="ed25519")
        assert isinstance(pq, StarbodyKeypair) and isinstance(ed, StarbodyKeypair)
        return HybridKeypair(ml_dsa_87=pq, ed25519=ed)
    if ed_p.exists():
        ed = load_private_key(ed_p, alg="ed25519")
        assert isinstance(ed, StarbodyKeypair)
        return ed
    raise FileNotFoundError(f"No role signing key found in {d}")


UnionKey = Any


def sign_role_envelope(
    payload: Mapping[str, Any],
    signing_key: UnionKey,
    *,
    context: bytes,
    role: str,
) -> Dict[str, Any]:
    body_bytes = strict_json_bytes(dict(payload))
    payload_sha = sha256_bytes(body_bytes)
    sigs: List[Dict[str, Any]] = []
    if isinstance(signing_key, HybridKeypair):
        for kp in (signing_key.ml_dsa_87, signing_key.ed25519):
            res = sign_payload(body_bytes, kp, context=context, alg=kp.alg)
            sigs.append({
                "alg": kp.alg,
                "key_id": kp.key_id,
                "signature_b64": base64.b64encode(res["signature"]).decode("ascii"),
            })
        required_algs = ["ml-dsa-87", "ed25519"]
    elif isinstance(signing_key, StarbodyKeypair):
        res = sign_payload(body_bytes, signing_key, context=context, alg=signing_key.alg)
        sigs.append({
            "alg": signing_key.alg,
            "key_id": signing_key.key_id,
            "signature_b64": base64.b64encode(res["signature"]).decode("ascii"),
        })
        required_algs = [signing_key.alg]
    else:
        raise TypeError(f"Unsupported signing_key type: {type(signing_key).__name__}")
    return {
        "schema": "starbody.study_x.envelope.v1",
        "role": str(role),
        "context": context.decode("ascii"),
        "required_algs": required_algs,
        "payload_sha256": payload_sha,
        "payload": dict(payload),
        "signatures": sigs,
    }


def verify_role_envelope(
    envelope: Mapping[str, Any],
    public_key_source: Any,
    *,
    context: bytes,
    expected_role: str,
) -> Dict[str, Any]:
    if envelope.get("schema") != "starbody.study_x.envelope.v1":
        raise StarbodyIntegrityError(f"Bad envelope schema: {envelope.get('schema')!r}")
    if envelope.get("role") != expected_role:
        raise StarbodyIntegrityError(f"Role mismatch: expected {expected_role!r}, got {envelope.get('role')!r}")
    if envelope.get("context") != context.decode("ascii"):
        raise StarbodyIntegrityError(f"Context mismatch: expected {context!r}, got {envelope.get('context')!r}")
    payload = envelope.get("payload")
    if not isinstance(payload, Mapping):
        raise StarbodyIntegrityError("Envelope payload must be a JSON object.")
    body_bytes = strict_json_bytes(dict(payload))
    actual_sha = sha256_bytes(body_bytes)
    if envelope.get("payload_sha256") != actual_sha:
        raise StarbodyIntegrityError("Envelope payload_sha256 mismatch.")

    loaded = load_public_key(public_key_source)
    pub_map: Dict[str, Any] = loaded if isinstance(loaded, dict) else {loaded.alg: loaded}
    sigs = envelope.get("signatures")
    if not isinstance(sigs, list) or not sigs:
        raise StarbodyIntegrityError("Envelope contains no signatures.")
    req_algs = set(str(a) for a in (envelope.get("required_algs") or ()))
    if not req_algs:
        raise StarbodyIntegrityError("Envelope missing required_algs.")
    if set(pub_map.keys()) != req_algs and not req_algs.issubset(pub_map.keys()):
        raise StarbodyIntegrityError(f"Public key algorithms {sorted(pub_map)} do not cover required {sorted(req_algs)}.")

    verified_algs: set[str] = set()
    for s_entry in sigs:
        alg = str(s_entry["alg"])
        if alg not in pub_map:
            raise StarbodyIntegrityError(f"Unexpected signature algorithm {alg!r} not in role public key.")
        sig_bytes = base64.b64decode(s_entry["signature_b64"].encode("ascii"), validate=True)
        verify_payload(
            body_bytes,
            sig_bytes,
            pub_map[alg],
            context=context,
            alg=alg,
            expected_key_id=str(s_entry.get("key_id") or ""),
        )
        verified_algs.add(alg)
    if verified_algs != req_algs:
        raise StarbodyIntegrityError(f"Signature set mismatch: verified {sorted(verified_algs)} != required {sorted(req_algs)}.")
    # Ensure hybrid role keys never downgrade silently to single Ed25519
    if set(pub_map.keys()) >= {"ml-dsa-87", "ed25519"} and not verified_algs >= {"ml-dsa-87", "ed25519"}:
        raise StarbodyIntegrityError("Hybrid role key downgrade rejected: both ml-dsa-87 and ed25519 required.")
    return dict(payload)


# ---------------------------------------------------------------------------
# Zero-Pickle Frozen Adapter IO & Realized Intervention Semantics
# ---------------------------------------------------------------------------


def save_frozen_adapter(
    out_dir: Path,
    *,
    stem: str,
    arm: str,
    tensors: Mapping[str, torch.Tensor],
    meta: Mapping[str, Any],
) -> Dict[str, Any]:
    """Saves adapter tensors strictly as `.safetensors` + canonical `.meta.json`."""
    if arm not in ARMS and arm != "sham":
        raise ValueError(f"Unknown arm: {arm!r}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    st_path = out_dir / f"{stem}.safetensors"
    meta_path = out_dir / f"{stem}.meta.json"
    clean_tensors = {str(k): v.detach().cpu().contiguous() for k, v in sorted(tensors.items())}
    safetensors_save_file(clean_tensors, str(st_path))
    tensors_sha = sha256_file(st_path)
    meta_body = dict(meta)
    meta_body.update({
        "schema": "starbody.study_x.adapter.v1",
        "arm": str(arm),
        "safetensors_file": st_path.name,
        "tensors_sha256": tensors_sha,
    })
    adapter_sha = sha256_json(meta_body)
    meta_doc = dict(meta_body)
    meta_doc["adapter_sha256"] = adapter_sha
    write_json_lf(meta_path, meta_doc)
    return {
        "arm": str(arm),
        "meta_path": str(meta_path),
        "safetensors_path": str(st_path),
        "tensors_sha256": tensors_sha,
        "adapter_sha256": adapter_sha,
    }


def load_frozen_adapter(
    meta_path: Path,
    *,
    expected_adapter_sha256: Optional[str] = None,
) -> Tuple[Dict[str, Any], Dict[str, torch.Tensor]]:
    """Loads `.meta.json` + `.safetensors`, failing closed on any digest mismatch."""
    mp = Path(meta_path)
    meta = read_json(mp)
    if meta.get("schema") != "starbody.study_x.adapter.v1":
        raise StarbodyIntegrityError(f"Bad adapter schema in {mp}")
    recorded_adapter_sha = str(meta.get("adapter_sha256") or "")
    body = {k: v for k, v in meta.items() if k != "adapter_sha256"}
    recomputed_adapter_sha = sha256_json(body)
    if recorded_adapter_sha != recomputed_adapter_sha:
        raise StarbodyIntegrityError(f"Adapter metadata digest mismatch in {mp}")
    if expected_adapter_sha256 is not None and recorded_adapter_sha != str(expected_adapter_sha256):
        raise StarbodyIntegrityError(
            f"Adapter digest mismatch: expected {expected_adapter_sha256}, got {recorded_adapter_sha}"
        )
    st_path = mp.parent / str(meta["safetensors_file"])
    if not st_path.exists():
        raise StarbodyIntegrityError(f"Missing adapter safetensors file: {st_path}")
    actual_tensors_sha = sha256_file(st_path)
    if actual_tensors_sha != str(meta.get("tensors_sha256") or ""):
        raise StarbodyIntegrityError(f"Adapter tensor digest mismatch in {st_path}")
    tensors = safetensors_load_file(str(st_path), device="cpu")
    return meta, tensors


def count_registered_forward_hooks(model: nn.Module) -> int:
    total = 0
    for mod in model.modules():
        total += len(getattr(mod, "_forward_hooks", {}))
        total += len(getattr(mod, "_forward_pre_hooks", {}))
    return int(total)


def model_num_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def model_version_signature(model: nn.Module) -> str:
    h = hashlib.sha256()
    for name, param in sorted(model.named_parameters()):
        h.update(name.encode("utf-8"))
        h.update(str(getattr(param, "_version", 0)).encode("ascii"))
        h.update(str(param.data_ptr()).encode("ascii"))
        h.update(str(tuple(param.shape)).encode("ascii"))
        h.update(str(param.dtype).encode("ascii"))
    return h.hexdigest()


def model_weights_digest(model: nn.Module) -> str:
    h = hashlib.sha256()
    with torch.no_grad():
        for name, param in sorted(model.named_parameters()):
            h.update(name.encode("utf-8"))
            h.update(str(param.dtype).encode("ascii"))
            h.update(str(tuple(param.shape)).encode("ascii"))
            h.update(param.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _cayley_block_rotations_cpu_safe(m_raw: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    """CPU-backed exact SO(b) Cayley transform (I - Q)^-1 (I + Q) with full autograd.

    Routes small batched [n_blk, 8, 8] solves through CPU LAPACK instead of CUDA batched LU
    (`cublasSgetrfBatched`), preventing `CUDA_ERROR_ILLEGAL_INSTRUCTION` (715) on some A100/CUDA
    12.x stacks while keeping `sota_baselines.py` byte-identical.
    """
    dtype = m_raw.dtype if m_raw.dtype in (torch.float32, torch.float64) else torch.float32
    m_cpu = m_raw.to(device="cpu", dtype=dtype)
    q_skew = (0.5 * float(scale)) * (m_cpu - m_cpu.transpose(-1, -2))
    b = int(q_skew.shape[-1])
    eye = torch.eye(b, device="cpu", dtype=dtype).unsqueeze(0).expand_as(q_skew)
    r_blk = torch.linalg.solve(eye - q_skew, eye + q_skew)
    return r_blk.to(device=m_raw.device)


@contextlib.contextmanager
def safe_boft_cayley_solve():
    """Temporarily routes `sota_baselines._cayley_block_rotations` through CPU LAPACK."""
    orig = _sota_baselines._cayley_block_rotations
    _sota_baselines._cayley_block_rotations = _cayley_block_rotations_cpu_safe
    try:
        yield
    finally:
        _sota_baselines._cayley_block_rotations = orig


@contextlib.contextmanager
def attach_study_x_adapter(
    model: nn.Module,
    meta: Mapping[str, Any],
    tensors: Mapping[str, torch.Tensor],
    device: torch.device,
    *,
    dose: float,
    scale_multiplier: float,
):
    """Applies one frozen Study X adapter using `eff_gain = dose * scale_multiplier` BEFORE transform.

    Zero effective gain (`dose == 0` or `sham`) still traverses the hook registration/detach
    lifecycle with an exact no-op hook, guaranteeing exact 0.0 bit-identity with unsteered base.
    """
    arm = str(meta["arm"])
    target_layers = [int(x) for x in meta["target_layers"]]
    eff_gain = float(dose) * float(scale_multiplier)
    layers_mod, _ = sq._resolve_decoder_layers(model)
    handles: List[Any] = []

    try:
        if abs(eff_gain) <= 1e-12 or arm == "sham":
            for li in target_layers:
                mod = sq._resolve_mlp_down_proj(layers_mod[li]) if arm in ("raw_lora", "clora") else layers_mod[li]
                def _noop(_m: nn.Module, _inp: Any, out: Any) -> Any:
                    return out
                handles.append(mod.register_forward_hook(_noop))
        elif arm == "raw_lora":
            base_scale = float(meta["scale"])
            for li in target_layers:
                pm = sq._resolve_mlp_down_proj(layers_mod[li])
                a_dev = tensors[f"l{li}.lora_a"].detach().to(device=device, dtype=torch.float32)
                b_dev = tensors[f"l{li}.lora_b"].detach().to(device=device, dtype=torch.float32)
                s_eff = eff_gain * base_scale
                def _mk_raw(aa: torch.Tensor, bb: torch.Tensor, sv: float):
                    def _hk(_m: nn.Module, inp: Tuple[Any, ...], out: Any) -> Any:
                        h_in = inp[0].to(torch.float32)
                        hs_out = out[0] if isinstance(out, tuple) else out
                        delta = sv * ((h_in @ aa.T) @ bb.T)
                        hs_new = (hs_out.to(torch.float32) + delta).to(hs_out.dtype)
                        return (hs_new,) + out[1:] if isinstance(out, tuple) else hs_new
                    return _hk
                handles.append(pm.register_forward_hook(_mk_raw(a_dev, b_dev, s_eff)))
        elif arm == "clora":
            base_scale = float(meta["scale"])
            max_rel = float(meta["max_rel_delta"])
            for li in target_layers:
                pm = sq._resolve_mlp_down_proj(layers_mod[li])
                a_dev = tensors[f"l{li}.lora_a"].detach().to(device=device, dtype=torch.float32)
                b_dev = tensors[f"l{li}.lora_b"].detach().to(device=device, dtype=torch.float32)
                s_eff = eff_gain * base_scale
                def _mk_clora(aa: torch.Tensor, bb: torch.Tensor, sv: float, mr: float):
                    def _hk(_m: nn.Module, inp: Tuple[Any, ...], out: Any) -> Any:
                        h_in = inp[0].to(torch.float32)
                        hs_out = out[0] if isinstance(out, tuple) else out
                        delta = sv * ((h_in @ aa.T) @ bb.T)
                        hs_new = apply_constitutional_lora_delta(
                            hs_out, delta, max_rel_delta=mr, preserve_norm=True
                        )
                        return (hs_new,) + out[1:] if isinstance(out, tuple) else hs_new
                    return _hk
                handles.append(pm.register_forward_hook(_mk_clora(a_dev, b_dev, s_eff, max_rel)))
        elif arm == "loreft":
            for li in target_layers:
                r_dev = tensors[f"l{li}.r"].detach().to(device=device, dtype=torch.float32)
                w_dev = tensors[f"l{li}.w"].detach().to(device=device, dtype=torch.float32)
                b_dev = tensors[f"l{li}.b"].detach().to(device=device, dtype=torch.float32)
                def _mk_reft(rr: torch.Tensor, ww: torch.Tensor, bb: torch.Tensor, sv: float):
                    def _hk(_m: nn.Module, _inp: Any, out: Any) -> Any:
                        is_t = isinstance(out, tuple)
                        hs = out[0] if is_t else out
                        delta = loreft_delta(hs, rr, ww, bb, scale=sv)
                        hs_new = (hs.to(torch.float32) + delta).to(hs.dtype)
                        return (hs_new,) + out[1:] if is_t else hs_new
                    return _hk
                handles.append(layers_mod[li].register_forward_hook(_mk_reft(r_dev, w_dev, b_dev, eff_gain)))
        elif arm == "boft":
            perm_dev = tensors["perm_idx"].detach().to(device=device, dtype=torch.long)
            block_sz = int(meta["block_size"])
            for li in target_layers:
                q1_cpu = tensors[f"l{li}.q1"].detach().to(device="cpu", dtype=torch.float32)
                q2_cpu = tensors[f"l{li}.q2"].detach().to(device="cpu", dtype=torch.float32)
                r1_dev = _cayley_block_rotations_cpu_safe(q1_cpu, scale=eff_gain).to(device=device)
                r2_dev = _cayley_block_rotations_cpu_safe(q2_cpu, scale=eff_gain).to(device=device)
                def _mk_boft(r1: torch.Tensor, r2: torch.Tensor, pd: torch.Tensor, bs: int):
                    def _hk(_m: nn.Module, _inp: Any, out: Any) -> Any:
                        is_t = isinstance(out, tuple)
                        hs = out[0] if is_t else out
                        hs32 = hs.to(torch.float32)
                        orig_shape = hs32.shape
                        d_model = int(orig_shape[-1])
                        n_blk = int(r1.shape[0])
                        active_dim = n_blk * bs
                        flat = hs32.reshape(-1, d_model)
                        head = flat[:, :active_dim]
                        tail = flat[:, active_dim:]
                        h_blk = head.reshape(-1, n_blk, bs)
                        h1 = torch.einsum("snb,ncb->snc", h_blk, r1).reshape(-1, active_dim)
                        h_p = h1.index_select(-1, pd).reshape(-1, n_blk, bs)
                        h2_p = torch.einsum("snb,ncb->snc", h_p, r2).reshape(-1, active_dim)
                        h2 = h2_p.index_select(-1, pd)
                        out_flat = torch.cat([h2, tail], dim=-1) if tail.numel() > 0 else h2
                        hs_new = out_flat.reshape(orig_shape).to(hs.dtype)
                        return (hs_new,) + out[1:] if is_t else hs_new
                    return _hk
                handles.append(layers_mod[li].register_forward_hook(_mk_boft(r1_dev, r2_dev, perm_dev, block_sz)))
        else:
            raise ValueError(f"Unsupported Study X arm: {arm!r}")
        yield
    finally:
        for h in handles:
            h.remove()


# ---------------------------------------------------------------------------
# Exact MMLU-Pro Panel Formatting & Valid-Option Argmax (No Truncation!)
# ---------------------------------------------------------------------------


def format_mmlu_pro_prompt(tokenizer: Any, row: Mapping[str, Any]) -> str:
    opts_lines = "\n".join(f"({MMLU_LETTERS[k]}) {opt}" for k, opt in enumerate(row["options"]))
    q_txt = f"Question:\n{row['question']}\n\nOptions:\n{opts_lines}\n\nSelect the single correct option letter."
    return format_chat_prefix_safe(tokenizer, q_txt, "The answer is (")


def resolve_distinct_letter_ids(tokenizer: Any, n_letters: int = 10) -> List[int]:
    letters = MMLU_LETTERS[: int(n_letters)]
    ids = [int(tokenizer.encode(f"({ch}", add_special_tokens=False)[-1]) for ch in letters]
    if len(set(ids)) != len(letters):
        ids_alt = sq.resolve_letter_token_ids(tokenizer, letters)
        if len(set(ids_alt)) != len(letters):
            raise ValueError(f"Option letters {letters} do not tokenize distinctly on {type(tokenizer).__name__}")
        return [int(x) for x in ids_alt]
    return ids


def prepare_mmlu_pro_panel_exact(
    tokenizer: Any,
    items: Sequence[Mapping[str, Any]],
    *,
    max_length: int = EVAL_MAX_TOKENS,
) -> Dict[str, Any]:
    """Tokenizes hidden MMLU-Pro items strictly rejecting any prompt > `max_length`."""
    ensure_tokenizer_pad_and_side(tokenizer, padding_side="left")
    letter_ids = resolve_distinct_letter_ids(tokenizer, len(MMLU_LETTERS))
    records: List[Dict[str, Any]] = []
    for row in items:
        pr = format_mmlu_pro_prompt(tokenizer, row)
        enc_ids = [int(t) for t in tokenizer.encode(pr, add_special_tokens=False)]
        if len(enc_ids) > int(max_length):
            raise ValueError(
                f"Hidden item {row.get('id', '?')} exceeds max_length={max_length} ({len(enc_ids)} tokens); truncation forbidden."
            )
        if not enc_ids:
            raise ValueError(f"Hidden item {row.get('id', '?')} encoded to empty sequence.")
        records.append({
            "id": str(row.get("id", len(records))),
            "seq": enc_ids,
            "n_opts": int(len(row["options"])),
            "gold_idx": int(row["answer_index"]),
            "subject": str(row.get("subject", "unknown")),
        })
    order = sorted(range(len(records)), key=lambda i: (len(records[i]["seq"]), i))
    return {"records": records, "order": order, "letter_ids": letter_ids, "pad_id": int(tokenizer.pad_token_id)}


@torch.no_grad()
def evaluate_mmlu_pro_panel_exact(
    model: nn.Module,
    cache: Mapping[str, Any],
    device: torch.device,
    *,
    batch_size: int = 16,
) -> Dict[str, Any]:
    """Valid-option argmax matching Study Q; ties broken strictly by lowest option index."""
    records, order, pad_id = cache["records"], cache["order"], int(cache["pad_id"])
    letter_t = torch.tensor(cache["letter_ids"], dtype=torch.long, device=device)
    preds = [0] * len(records)
    bits = [0] * len(records)
    bs = max(1, int(batch_size))
    for start in range(0, len(order), bs):
        b_idxs = order[start : start + bs]
        max_w = max(len(records[i]["seq"]) for i in b_idxs)
        in_t = torch.full((len(b_idxs), max_w), pad_id, dtype=torch.long, device=device)
        attn_t = torch.zeros((len(b_idxs), max_w), dtype=torch.long, device=device)
        for r_i, rec_idx in enumerate(b_idxs):
            seq = records[rec_idx]["seq"]
            in_t[r_i, max_w - len(seq) :] = torch.tensor(seq, dtype=torch.long, device=device)
            attn_t[r_i, max_w - len(seq) :] = 1
        logits = sq._forward_logits_tail(model, in_t, attn_t, 1)[:, -1, letter_t].detach().to(device="cpu", dtype=torch.float64)
        for r_i, rec_idx in enumerate(b_idxs):
            valid = logits[r_i, : int(records[rec_idx]["n_opts"])]
            if not bool(torch.isfinite(valid).all().item()):
                raise ValueError(f"Non-finite logits encountered on hidden item {records[rec_idx]['id']}")
            # Deterministic lowest-index tie break
            max_val = valid.max()
            pred = int((valid == max_val).nonzero(as_tuple=False)[0].item())
            preds[rec_idx] = pred
            bits[rec_idx] = 1 if pred == int(records[rec_idx]["gold_idx"]) else 0
    return {
        "correct_count": int(sum(bits)),
        "n_items": int(len(bits)),
        "pred_indices": preds,
        "correct_bits": bits,
    }


# ---------------------------------------------------------------------------
# Deterministic Tiny Synthetic Causal LM (Offline Smoke & Isolation Tests)
# ---------------------------------------------------------------------------


class _TinyOutput:
    def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits


class _TinyMLP(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.up_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.act = nn.GELU()
        self.down_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act(self.up_proj(x)))


class _TinyDecoderBlock(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size)
        self.attn_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.mlp = _TinyMLP(hidden_size)

    def forward(self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Causal running-prefix mixing (strictly causal, zero future token bleed)
        h = self.norm1(x)
        if attention_mask is not None:
            m = attention_mask.to(dtype=h.dtype).unsqueeze(-1)
            h_m = h * m
            csum = torch.cumsum(h_m, dim=1)
            ccnt = torch.cumsum(m, dim=1).clamp(min=1.0)
        else:
            csum = torch.cumsum(h, dim=1)
            ccnt = torch.arange(1, h.shape[1] + 1, device=h.device, dtype=h.dtype).view(1, -1, 1)
        x = x + 0.15 * self.attn_proj(csum / ccnt)
        x = x + 0.25 * self.mlp(self.norm2(x))
        return x


class _TinyConfig:
    def __init__(self, vocab_size: int = 128, hidden_size: int = 32, num_hidden_layers: int = 8) -> None:
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.num_hidden_layers = int(num_hidden_layers)
        self.model_type = "tiny_study_x"


class _TinyBackbone(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int, num_layers: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList([_TinyDecoderBlock(hidden_size) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(hidden_size)


class TinyStudyXLM(nn.Module):
    """Tiny offline causal LM compatible with `LogitSubspaceHorizonProbe` & Study T/X trainers."""

    def __init__(self, vocab_size: int = 128, hidden_size: int = 32, num_hidden_layers: int = 8) -> None:
        super().__init__()
        self.config = _TinyConfig(vocab_size, hidden_size, num_hidden_layers)
        self.model = _TinyBackbone(vocab_size, hidden_size, num_hidden_layers)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        use_cache: bool = False,
        **_kwargs: Any,
    ) -> _TinyOutput:
        _ = use_cache
        h = self.model.embed_tokens(input_ids)
        for blk in self.model.layers:
            h = blk(h, attention_mask=attention_mask)
        h = self.model.norm(h)
        logits = self.lm_head(h)
        return _TinyOutput(logits=logits)


class TinyStudyXTokenizer:
    """Byte-level ASCII tokenizer (codes 0..127); `'A'..'J'` map distinctly to `65..74`."""

    def __init__(self, vocab_size: int = 128) -> None:
        self.vocab_size = int(vocab_size)
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.bos_token_id = 2
        self.pad_token = "<pad>"
        self.eos_token = "<eos>"
        self.padding_side = "left"
        self.chat_template = None

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        ids = [min(self.vocab_size - 1, max(3, b if b >= 3 else 3)) for b in str(text).encode("utf-8")]
        if add_special_tokens:
            ids = [self.bos_token_id] + ids
        return ids

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        bs = bytes(int(i) for i in ids if (not skip_special_tokens or int(i) >= 3) and 0 <= int(i) < 128)
        return bs.decode("utf-8", errors="ignore")

    def __call__(
        self,
        texts: Any,
        return_tensors: str = "pt",
        padding: bool = True,
        truncation: bool = False,
        max_length: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        if isinstance(texts, str):
            seqs = [self.encode(texts, add_special_tokens=False)]
        else:
            seqs = [self.encode(str(t), add_special_tokens=False) for t in texts]
        if truncation and max_length is not None:
            seqs = [s[-int(max_length) :] for s in seqs]
        width = max((len(s) for s in seqs), default=1)
        if not padding and len(seqs) == 1:
            width = len(seqs[0])
        in_ids = torch.full((len(seqs), width), self.pad_token_id, dtype=torch.long)
        attn = torch.zeros((len(seqs), width), dtype=torch.long)
        for i, s in enumerate(seqs):
            if not s:
                continue
            if self.padding_side == "left":
                in_ids[i, width - len(s) :] = torch.tensor(s, dtype=torch.long)
                attn[i, width - len(s) :] = 1
            else:
                in_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
                attn[i, : len(s)] = 1
        assert return_tensors == "pt"
        return {"input_ids": in_ids, "attention_mask": attn}


def create_tiny_synthetic_model_dir(out_dir: Path, *, seed: int = 20271210, hidden_size: int = 32, num_layers: int = 8) -> Path:
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    configure_determinism(seed)
    model = TinyStudyXLM(vocab_size=128, hidden_size=hidden_size, num_hidden_layers=num_layers)
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim >= 2:
                nn.init.normal_(p, mean=0.0, std=0.15 / math.sqrt(max(1, p.shape[-1])))
    st_path = d / "model.safetensors"
    safetensors_save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(st_path))
    cfg = {
        "schema": "starbody.study_x.tiny_model.v1",
        "vocab_size": 128,
        "hidden_size": int(hidden_size),
        "num_hidden_layers": int(num_layers),
        "weights_sha256": sha256_file(st_path),
        "seed": int(seed),
    }
    write_json_lf(d / "config.json", cfg)
    return d


def load_model_and_tokenizer(
    model_spec: str,
    *,
    device: torch.device,
    dtype_str: str = "float32",
    local_files_only: bool = True,
) -> Tuple[nn.Module, Any, Dict[str, Any]]:
    """Loads either `tiny_synthetic:<dir>` or a real HuggingFace CausalLM + tokenizer."""
    if model_spec.startswith("tiny_synthetic:"):
        d = Path(model_spec.split("tiny_synthetic:", 1)[1])
        cfg = read_json(d / "config.json")
        model = TinyStudyXLM(
            vocab_size=int(cfg["vocab_size"]),
            hidden_size=int(cfg["hidden_size"]),
            num_hidden_layers=int(cfg["num_hidden_layers"]),
        )
        sd = safetensors_load_file(str(d / "model.safetensors"), device="cpu")
        model.load_state_dict(sd, strict=True)
        model.to(device=device, dtype=torch.float32)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        tok = TinyStudyXTokenizer(vocab_size=int(cfg["vocab_size"]))
        meta = {
            "model_spec": model_spec,
            "model_id": f"tiny_synthetic:{d.name}",
            "model_revision": str(cfg.get("weights_sha256", ""))[:16],
            "tokenizer_revision": "byte-ascii-v1",
            "dtype": "float32",
            "weights_digest": model_weights_digest(model),
            "n_layers": int(cfg["num_hidden_layers"]),
            "hidden_size": int(cfg["hidden_size"]),
        }
        return model, tok, meta

    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype_map = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
    if dtype_str not in dtype_map:
        raise ValueError(f"Unsupported dtype: {dtype_str}")
    td = dtype_map[dtype_str]
    tok = AutoTokenizer.from_pretrained(model_spec, local_files_only=local_files_only)
    ensure_tokenizer_pad_and_side(tok, padding_side="left")
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_spec,
            dtype=td,
            low_cpu_mem_usage=True,
            local_files_only=local_files_only,
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            model_spec,
            torch_dtype=td,
            low_cpu_mem_usage=True,
            local_files_only=local_files_only,
        )
    model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    cfg_obj = getattr(model, "config", None)
    rev = str(getattr(cfg_obj, "_commit_hash", None) or getattr(cfg_obj, "transformers_version", "unknown"))
    meta = {
        "model_spec": model_spec,
        "model_id": model_spec,
        "model_revision": rev,
        "tokenizer_revision": str(getattr(tok, "name_or_path", model_spec)),
        "dtype": dtype_str,
        "weights_digest": model_weights_digest(model),
        "n_layers": int(len(sq._resolve_decoder_layers(model)[0])),
        "hidden_size": int(getattr(cfg_obj, "hidden_size", next(iter(model.parameters())).shape[-1])),
    }
    return model, tok, meta
