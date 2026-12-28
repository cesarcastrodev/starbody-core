"""
Self-Contained `.starbody` Cartridge Compiler & Fail-Closed Verified Loader (SMP v5.3 / Format v2.0.0).

Supports:
  - v2.0.0 Crypto-Agile PQC bundles (default):
      * `manifest.json`: strictly signature-free canonical UTF-8 JSON (`allow_nan=False`),
        carrying SHA-384 + SHA-256 integrity digests, ledger checkpoint anchors, and `signing_policy`
      * `signatures.json` + `signatures/<alg>_<key_id>.sig`: detached NIST FIPS 204 ML-DSA-87 /
        ML-DSA-65 and/or Ed25519 signatures computed directly over raw UTF-8 `manifest.json` bytes
      * `tensors.safetensors`: contiguous float32 steering bases
      * `receipt.json`: empirical calibration & dose-ladder certification evidence
  - 100% backward compatibility verifying legacy `starbody.v1` bundles (`signature.ed25519`)

Zero pickle is ever used anywhere in serialization or deserialization.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
import hashlib
import hmac
import json
import logging
import math
from pathlib import Path
import threading
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union
import warnings
import zipfile

from safetensors.torch import load as safetensors_load
from safetensors.torch import save as safetensors_save
import torch

from smp_core import float64_device, to_float64_safe
from starbody.adapters import HuggingFaceAdapter
from starbody.crypto import (
    DEFAULT_HYBRID_PROFILE,
    SIGNING_PROFILES,
    HybridKeypair,
    LoadedPublicKey,
    StarbodyCryptoBackendError,
    StarbodyIntegrityError,
    StarbodyKeyRevokedError,
    StarbodyKeypair,
    StarbodyPolicyError,
    StarbodySignatureError,
    StarbodyTrustStore,
    _write_secret_bytes,
    compute_digests,
    compute_key_fingerprint,
    derive_public_key,
    generate_hybrid_keypair,
    generate_keypair,
    load_private_key,
    load_public_key,
    load_trust_store,
    normalize_alg_name,
    probe_pqc_backend,
    resolve_signing_profile,
    save_private_key,
    save_public_key,
    sign_payload,
    strict_json_bytes,
    strict_json_loads,
    verify_payload,
)
from starbody.interventions import AttachedController, GeodesicSOKKnob
from starbody.ledger import read_head_summary


logger = logging.getLogger("starbody.cartridge")
_FIXED_ZIP_TIME = (2026, 1, 1, 0, 0, 0)
MAX_MANIFEST_BYTES = 2 * 1024 * 1024
MAX_RECEIPT_BYTES = 16 * 1024 * 1024
MAX_SIG_BYTES = 64 * 1024
DEFAULT_MAX_TENSORS_BYTES = 512 * 1024 * 1024

_STALE_MANIFEST_KEYS = frozenset({
    "integrity",
    "signing_policy",
    "tensors_sha256",
    "receipt_sha256",
    "ledger_head_sha256",
    "signature_present",
    "signatures",
})


@dataclass
class VerifiedCartridge:
    """Validated in-memory representation of a `.starbody` cartridge (v1.x or v2.0.0)."""

    manifest: Dict[str, Any]
    receipt: Dict[str, Any]
    tensors: Dict[str, torch.Tensor]
    tensors_sha256: str
    receipt_sha256: str
    manifest_sha256: str
    signature_present: bool
    signature_valid: Optional[bool]
    ledger_head_sha256: str
    format_version: str = "starbody.v1"
    tensors_sha384: str = ""
    receipt_sha384: str = ""
    manifest_sha384: str = ""
    ledger_head_sha384: str = ""
    ledger_entry_index: int = 0
    signing_profile: str = "legacy-v1"
    verified_algorithms: List[str] = field(default_factory=list)
    signer_key_ids: Dict[str, str] = field(default_factory=dict)
    signer_key_fingerprints: Dict[str, str] = field(default_factory=dict)
    verified_issuers: Dict[str, str] = field(default_factory=dict)
    trust_store_used: bool = False
    zero_pickle: bool = True

    def verification_receipt(self) -> Dict[str, Any]:
        """Structured auditable verification receipt emitted after fail-closed validation."""
        if self.signature_valid is True:
            status = "VERIFIED"
        elif self.signature_present:
            status = "UNVERIFIED_SIGNED"
        else:
            status = "UNSIGNED"
        return {
            "status": status,
            "format_version": self.format_version,
            "serialization_format": "safetensors",
            "zero_pickle": self.zero_pickle,
            "signing_profile": self.signing_profile,
            "signature_present": self.signature_present,
            "signature_valid": self.signature_valid,
            "verified_algorithms": list(self.verified_algorithms),
            "signer_key_ids": dict(self.signer_key_ids),
            "signer_key_fingerprints": dict(self.signer_key_fingerprints),
            "verified_issuers": dict(self.verified_issuers),
            "trust_store_used": self.trust_store_used,
            "manifest_sha384": self.manifest_sha384,
            "manifest_sha256": self.manifest_sha256,
            "tensors_sha384": self.tensors_sha384,
        }

    def format_receipt_line(self) -> str:
        """Crisp single-line verification receipt suitable for load logs and CLI output."""
        rec = self.verification_receipt()
        ver_lbl = (
            self.format_version
            if self.format_version.startswith(("v", "starbody."))
            else f"v{self.format_version}"
        )
        algs = ",".join(self.verified_algorithms) or "none"
        keys = ",".join(f"{a}:{k}" for a, k in sorted(self.signer_key_ids.items())) or "none"
        parts = [
            rec["status"],
            ver_lbl,
            f"profile={self.signing_profile}",
            f"algs={algs}",
            f"keys={keys}",
        ]
        issuers = sorted({v for v in self.verified_issuers.values() if v})
        if issuers:
            parts.append(f"issuer={','.join(issuers)}")
        parts.append(f"sha384={self.manifest_sha384[:16]}")
        parts.append("format=safetensors (0 pickle)")
        return " | ".join(parts)


@dataclass
class GuardRuntimeState:
    """Live telemetry & dose attenuation log attached during `apply_cartridge(..., guard=True)`."""

    max_e_perp_budget: float
    initial_dose_s: float
    active_dose_s: Union[float, List[float]]
    attenuation_count: int = 0
    last_e_perp: float = 0.0
    last_raw_e_perp: float = 0.0
    effective_threshold: float = 0.0
    normalization: str = "baseline_energy"
    min_dose_floor_ratio: float = 0.05
    max_row_e_perp: float = 0.0
    mean_row_e_perp: float = 0.0
    max_excess_e_perp: float = 0.0
    causal_e_perp: float = 0.0
    causal_delta_rel: float = 0.0
    causal_norm_drift: float = 0.0
    causal_rollback_count: int = 0
    exited: bool = False
    uncalibrated_baseline_used: bool = False
    sync_free: bool = False
    decode_guard_mode: str = "all"
    per_row_attenuations: Dict[int, int] = field(default_factory=dict)
    events: List[Dict[str, Any]] = field(default_factory=list)
    _flush_fn: Optional[Callable[[], None]] = field(default=None, repr=False, compare=False)

    def flush_telemetry(self) -> None:
        """Flushes deferred sync-free GPU scalar accumulators into host float fields."""
        if callable(self._flush_fn):
            self._flush_fn()


def _read_ledger_head_hash(ledger_path: Optional[Path] = None) -> str:
    return str(read_head_summary(ledger_path)["ledger_head_sha256"])


def _canonical_json_bytes_v1(obj: Dict[str, Any]) -> bytes:
    return json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False).encode("utf-8")


def _import_ed25519() -> Tuple[Any, Any, Any]:
    try:
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric.ed25519 import (
            Ed25519PrivateKey,
            Ed25519PublicKey,
        )

        return serialization, Ed25519PrivateKey, Ed25519PublicKey
    except ImportError as exc:
        raise StarbodyCryptoBackendError(
            "Ed25519 signing requires the `cryptography` package (`pip install cryptography`)."
        ) from exc


def generate_ed25519_keypair(
    private_key_path: Union[str, Path],
    public_key_path: Optional[Union[str, Path]] = None,
) -> Tuple[Path, Path]:
    """Generates a PKCS8/SPKI PEM Ed25519 keypair for legacy/hybrid `.starbody` signing."""
    serialization, Ed25519PrivateKey, _ = _import_ed25519()
    priv_p = Path(private_key_path)
    pub_p = Path(public_key_path) if public_key_path is not None else priv_p.with_suffix(".pub.pem")
    priv_p.parent.mkdir(parents=True, exist_ok=True)
    pub_p.parent.mkdir(parents=True, exist_ok=True)

    priv_key = Ed25519PrivateKey.generate()
    pub_key = priv_key.public_key()

    priv_pem = priv_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    pub_pem = pub_key.public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    priv_p.write_bytes if False else _write_secret_bytes(priv_p, priv_pem)
    pub_p.write_bytes(pub_pem)
    return priv_p, pub_p


def load_ed25519_private_key(path: Union[str, Path]) -> Any:
    """Loads an Ed25519PrivateKey from a PEM file."""
    serialization, Ed25519PrivateKey, _ = _import_ed25519()
    key = serialization.load_pem_private_key(Path(path).read_bytes(), password=None)
    if not isinstance(key, Ed25519PrivateKey):
        raise TypeError(f"Expected Ed25519PrivateKey in {path}, got {type(key).__name__}")
    return key


def load_ed25519_public_key(path: Union[str, Path]) -> Any:
    """Loads an Ed25519PublicKey from a PEM file."""
    serialization, _, Ed25519PublicKey = _import_ed25519()
    key = serialization.load_pem_public_key(Path(path).read_bytes())
    if not isinstance(key, Ed25519PublicKey):
        raise TypeError(f"Expected Ed25519PublicKey in {path}, got {type(key).__name__}")
    return key


def ensure_default_signing_key(
    vault_dir: Union[str, Path] = Path("./smp_local_vault"),
) -> Tuple[Any, Any, Path, Path]:
    """Returns `(priv_key, pub_key, priv_path, pub_path)` under `<vault_dir>/keys/`, creating if absent."""
    keys_dir = Path(vault_dir) / "keys"
    priv_p = keys_dir / "starbody_ed25519.pem"
    pub_p = keys_dir / "starbody_ed25519.pub.pem"
    if not (priv_p.exists() and pub_p.exists()):
        generate_ed25519_keypair(priv_p, pub_p)
    return load_ed25519_private_key(priv_p), load_ed25519_public_key(pub_p), priv_p, pub_p


def ensure_default_pqc_signing_key(
    vault_dir: Union[str, Path] = Path("./smp_local_vault"),
) -> Tuple[Any, Any, Path, Path]:
    """
    Returns `(signing_key, public_key_or_map, priv_path, pub_path)` under `<vault_dir>/keys/`.
    Uses Hybrid CNSA 2.0 (`ml-dsa-87` + `ed25519`) when native PQC signing is available,
    falling back transparently to `ensure_default_signing_key` otherwise.
    """
    if not probe_pqc_backend().get("can_sign", False):
        return ensure_default_signing_key(vault_dir)

    keys_dir = Path(vault_dir) / "keys"
    keys_dir.mkdir(parents=True, exist_ok=True)
    mldsa_priv_p = keys_dir / "starbody_mldsa87.pem"
    ed_priv_p = keys_dir / "starbody_ed25519.pem"
    pub_json_p = keys_dir / "starbody_hybrid_pub.json"

    if mldsa_priv_p.exists() and ed_priv_p.exists():
        pq_kp = load_private_key(mldsa_priv_p, alg="ml-dsa-87")
        ed_kp = load_private_key(ed_priv_p, alg="ed25519")
        assert isinstance(pq_kp, StarbodyKeypair) and isinstance(ed_kp, StarbodyKeypair)
        hyb = HybridKeypair(ml_dsa_87=pq_kp, ed25519=ed_kp)
        if not pub_json_p.exists():
            save_public_key(hyb, keys_dir / "starbody.pem")
        return hyb, hyb.public_key_map(), mldsa_priv_p, pub_json_p

    if ed_priv_p.exists():
        ed_kp = load_private_key(ed_priv_p, alg="ed25519")
        pq_kp = generate_keypair("ml-dsa-87")
        assert isinstance(ed_kp, StarbodyKeypair) and isinstance(pq_kp, StarbodyKeypair)
        hyb = HybridKeypair(ml_dsa_87=pq_kp, ed25519=ed_kp)
    else:
        hyb = generate_hybrid_keypair()

    save_private_key(hyb, keys_dir / "starbody.pem", raw_seed=False)
    save_public_key(hyb, keys_dir / "starbody.pem")
    return hyb, hyb.public_key_map(), mldsa_priv_p, pub_json_p


def public_key_from_signing_key(signing_key: Any) -> Any:
    """Derives the pinned public key (or hybrid key map) from a private signing key."""
    pub = derive_public_key(signing_key)
    if pub is not None:
        return pub
    if hasattr(signing_key, "public_key") and callable(signing_key.public_key):
        return signing_key.public_key()
    raise StarbodyIntegrityError("Cannot derive a pinned public key from the signing key.")


def _sign_bytes_v1(data: bytes, signing_key: Any) -> bytes:
    if isinstance(signing_key, (str, Path)):
        signing_key = load_ed25519_private_key(signing_key)
    if isinstance(signing_key, StarbodyKeypair):
        signing_key = signing_key.native_priv
    if hasattr(signing_key, "sign") and callable(signing_key.sign):
        sig = signing_key.sign(data)
        if not isinstance(sig, (bytes, bytearray)):
            raise TypeError("signing_key.sign(...) must return raw signature bytes.")
        return bytes(sig)
    if callable(signing_key):
        sig = signing_key(data)
        if not isinstance(sig, (bytes, bytearray)):
            raise TypeError("Callable signing_key must return raw signature bytes.")
        return bytes(sig)
    raise TypeError(
        "Unsupported signing_key: provide a PEM path, cryptography Ed25519PrivateKey, or callable(bytes) -> bytes."
    )


def _verify_signature_bytes_v1(data: bytes, sig: bytes, public_key: Any) -> bool:
    if isinstance(public_key, (str, Path)):
        p_key = Path(public_key)
        if p_key.suffix.lower() == ".json":
            try:
                loaded_any = load_public_key(p_key, alg="ed25519")
                if isinstance(loaded_any, Mapping) and "ed25519" in loaded_any:
                    public_key = loaded_any["ed25519"]
                else:
                    public_key = loaded_any
            except Exception:
                return False
        else:
            try:
                public_key = load_ed25519_public_key(public_key)
            except Exception:
                return False
    if isinstance(public_key, Mapping) and "ed25519" in public_key:
        public_key = public_key["ed25519"]
    if isinstance(public_key, LoadedPublicKey):
        if public_key.alg != "ed25519" or public_key.native_pub is None:
            return False
        public_key = public_key.native_pub
    if hasattr(public_key, "verify") and callable(public_key.verify):
        try:
            res = public_key.verify(sig, data)
            return True if res is None else bool(res)
        except Exception:
            return False
    if callable(public_key):
        return bool(public_key(data, sig))
    return False


def _is_legacy_v1_compile(manifest_dict: Mapping[str, Any], signing_key: Any, signing_profile: Optional[str]) -> bool:
    if signing_profile is not None:
        return False
    if str(manifest_dict.get("format_version", "")) != "starbody.v1":
        return False
    if signing_key is None or callable(signing_key) and not isinstance(signing_key, (str, Path, StarbodyKeypair, HybridKeypair, Mapping)):
        return True
    if isinstance(signing_key, HybridKeypair):
        return False
    if isinstance(signing_key, Mapping):
        return False
    if isinstance(signing_key, StarbodyKeypair):
        return signing_key.alg == "ed25519"
    if isinstance(signing_key, (str, Path)):
        try:
            return getattr(load_private_key(signing_key), "alg", "") == "ed25519"
        except Exception:
            return False
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

        return isinstance(signing_key, Ed25519PrivateKey)
    except Exception:
        return False


def _expand_signing_keys_for_v2(
    signing_key: Any,
    policy_spec: Mapping[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """Returns `(signers_by_alg, expected_key_ids)` for v2.0.0 compilation."""
    required = list(policy_spec["required_algs"])
    if not required:
        return {}, {}

    if required == ["custom"]:
        return {"custom": signing_key}, {"custom": "custom"}

    key_map: Dict[str, StarbodyKeypair] = {}
    if isinstance(signing_key, HybridKeypair):
        key_map["ml-dsa-87"] = signing_key.ml_dsa_87
        key_map["ed25519"] = signing_key.ed25519
    elif isinstance(signing_key, Mapping):
        for k_alg, k_val in signing_key.items():
            loaded = load_private_key(k_val, alg=str(k_alg))
            assert isinstance(loaded, StarbodyKeypair)
            key_map[loaded.alg] = loaded
    else:
        loaded = load_private_key(signing_key)
        if isinstance(loaded, HybridKeypair):
            key_map["ml-dsa-87"] = loaded.ml_dsa_87
            key_map["ed25519"] = loaded.ed25519
        else:
            assert isinstance(loaded, StarbodyKeypair)
            key_map[loaded.alg] = loaded

    signers: Dict[str, StarbodyKeypair] = {}
    expected_ids: Dict[str, str] = {}
    for alg in required:
        if alg not in key_map:
            raise StarbodyPolicyError(
                f"Signing profile '{policy_spec['profile']}' requires key for '{alg}', which was not provided."
            )
        kp = key_map[alg]
        signers[alg] = kp
        expected_ids[alg] = kp.key_id
    return signers, expected_ids


def _is_geometry_tensor_key(key: str) -> bool:
    """Returns True for manifold geometry tensors whose invariants require float32+ precision."""
    if key in (
        "u_parallel",
        "a_skew",
        "baseline_mean",
        "prehension.u_pos",
        "prehension.u_neg",
        "prehension.u_drift",
        "prehension.w_pos",
    ):
        return True
    return key.startswith("layer_") and key.endswith(
        (".u_parallel", ".a_skew", ".baseline_mean", ".u_protect", ".lora_a", ".lora_b")
    )


def compile_cartridge(
    output_path: Union[str, Path],
    manifest_dict: Dict[str, Any],
    tensors_dict: Dict[str, torch.Tensor],
    receipt_dict: Dict[str, Any],
    signing_key: Any = None,
    ledger_path: Optional[Union[str, Path]] = None,
    signing_profile: Optional[str] = None,
    preserve_dtypes: bool = False,
) -> Path:
    """
    Compiles a deterministic `.starbody` cartridge archive using `safetensors` (zero pickle).

    By default writes `.starbody` v2.0.0 (`manifest.json` signature-free, `signatures.json` +
    `signatures/<alg>_<key_id>.sig` detached over raw UTF-8 `manifest.json` bytes, SHA-384 + SHA-256).
    Explicitly passing `format_version == "starbody.v1"` without `signing_profile` and without PQC keys
    preserves legacy v1 compilation for existing v1 compatibility tests.
    When `preserve_dtypes=True`, non-geometry payload tensors retain their native safetensors dtype
    (e.g. `float16`, `bfloat16`, `int8`) while manifold geometry tensors remain `float32`.
    """
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    clean_tensors: Dict[str, torch.Tensor] = {}
    for key in sorted(tensors_dict.keys()):
        t = tensors_dict[key]
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"Expected Tensor for key '{key}', got {type(t).__name__}")
        t_clean = t.detach().cpu().contiguous()
        if not preserve_dtypes or _is_geometry_tensor_key(key):
            t_clean = t_clean.to(torch.float32)
        clean_tensors[key] = t_clean

    tensors_bytes = safetensors_save(clean_tensors)
    lp = Path(ledger_path) if ledger_path is not None else None

    if _is_legacy_v1_compile(manifest_dict, signing_key, signing_profile):
        receipt_bytes = _canonical_json_bytes_v1(receipt_dict)
        tensors_sha = hashlib.sha256(tensors_bytes).hexdigest()
        receipt_sha = hashlib.sha256(receipt_bytes).hexdigest()
        ledger_head = manifest_dict.get("ledger_head_sha256") or _read_ledger_head_hash(lp)

        manifest = dict(manifest_dict)
        manifest["serialization_format"] = "safetensors"
        manifest["tensors_sha256"] = tensors_sha
        manifest["receipt_sha256"] = receipt_sha
        manifest["ledger_head_sha256"] = str(ledger_head)
        manifest["signature_present"] = signing_key is not None

        manifest_bytes = _canonical_json_bytes_v1(manifest)
        manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()

        entries: List[Tuple[str, bytes]] = [
            ("manifest.json", manifest_bytes),
            ("receipt.json", receipt_bytes),
            ("tensors.safetensors", tensors_bytes),
        ]
        if signing_key is not None:
            entries.append(("signature.ed25519", _sign_bytes_v1(manifest_sha.encode("utf-8"), signing_key)))
    else:
        policy_spec = resolve_signing_profile(signing_key, signing_profile=signing_profile)
        signers, expected_key_ids = _expand_signing_keys_for_v2(signing_key, policy_spec)

        receipt_bytes = strict_json_bytes(receipt_dict)
        tensors_dig = compute_digests(tensors_bytes)
        receipt_dig = compute_digests(receipt_bytes)
        ledger_sum = read_head_summary(lp)
        ledger_sha256 = str(manifest_dict.get("ledger_head_sha256") or ledger_sum["ledger_head_sha256"])
        ledger_sha384 = str(manifest_dict.get("ledger_head_sha384") or ledger_sum["ledger_head_sha384"])
        ledger_idx = int(manifest_dict.get("ledger_entry_index") if manifest_dict.get("ledger_entry_index") is not None else ledger_sum["ledger_entry_index"])

        manifest = {k: v for k, v in manifest_dict.items() if k not in _STALE_MANIFEST_KEYS}
        manifest["format_version"] = "2.0.0"
        manifest["serialization_format"] = "safetensors"
        manifest["integrity"] = {
            "primary_hash_alg": "sha384",
            "tensors_digests": tensors_dig,
            "receipt_digests": receipt_dig,
            "tensors_sha256": tensors_dig["sha256"],
            "ledger_head_sha256": ledger_sha256,
            "ledger_head_sha384": ledger_sha384,
            "ledger_entry_index": ledger_idx,
        }
        ctx_bytes = policy_spec["context"]
        manifest["signing_policy"] = {
            "profile": policy_spec["profile"],
            "context": ctx_bytes.decode("ascii") if isinstance(ctx_bytes, (bytes, bytearray)) else None,
            "required_algs": list(policy_spec["required_algs"]),
            "expected_key_ids": expected_key_ids,
        }

        # Strict canonical JSON serialized ONCE; signatures bind these exact UTF-8 bytes
        manifest_bytes = strict_json_bytes(manifest)
        manifest_sha384 = compute_digests(manifest_bytes)["sha384"]

        entries = [
            ("manifest.json", manifest_bytes),
            ("receipt.json", receipt_bytes),
            ("tensors.safetensors", tensors_bytes),
        ]

        sig_records: List[Dict[str, str]] = []
        if signers:
            assert isinstance(ctx_bytes, (bytes, bytearray))
            for alg in policy_spec["required_algs"]:
                signer_obj = signers[alg]
                if alg == "custom":
                    raw_sig = bytes(signer_obj(manifest_bytes))
                    key_id = "custom"
                else:
                    signed = sign_payload(manifest_bytes, signer_obj, context=ctx_bytes, alg=alg)
                    raw_sig = signed["signature"]
                    key_id = signed["key_id"]
                sig_rel_path = f"signatures/{alg}_{key_id}.sig"
                sig_records.append({"alg": alg, "key_id": key_id, "file": sig_rel_path})
                entries.append((sig_rel_path, raw_sig))

        sigs_envelope = {
            "manifest_sha384": manifest_sha384,
            "signatures": sig_records,
        }
        entries.append(("signatures.json", strict_json_bytes(sigs_envelope)))

    with zipfile.ZipFile(out_file, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arc_name, payload in sorted(entries, key=lambda x: x[0]):
            zi = zipfile.ZipInfo(filename=arc_name, date_time=_FIXED_ZIP_TIME)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(zi, payload)

    return out_file


def _extract_layer_tensors_from_dict(tensors: Dict[str, torch.Tensor]) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
    u_map: Dict[int, torch.Tensor] = {}
    a_map: Dict[int, torch.Tensor] = {}
    base_map: Dict[int, torch.Tensor] = {}

    for k, v in tensors.items():
        if k.startswith("layer_") and k.endswith(".u_parallel"):
            idx = int(k.split(".")[0].split("_")[1])
            u_map[idx] = v
        elif k.startswith("layer_") and k.endswith(".a_skew"):
            idx = int(k.split(".")[0].split("_")[1])
            a_map[idx] = v
        elif k.startswith("layer_") and k.endswith(".baseline_mean"):
            idx = int(k.split(".")[0].split("_")[1])
            base_map[idx] = v

    if not u_map and "u_parallel" in tensors and "a_skew" in tensors:
        u_map[0] = tensors["u_parallel"]
        a_map[0] = tensors["a_skew"]
        if "baseline_mean" in tensors:
            base_map[0] = tensors["baseline_mean"]

    return u_map, a_map, base_map


_STATIC_ALLOWED_MEMBERS = frozenset({
    "manifest.json",
    "receipt.json",
    "tensors.safetensors",
    "signatures.json",
    "signature.ed25519",
})


def _is_allowed_archive_member(name: str) -> bool:
    if name in _STATIC_ALLOWED_MEMBERS:
        return True
    if name.startswith("signatures/") and name.endswith(".sig"):
        rel = name[len("signatures/") :]
        return bool(rel) and ("/" not in rel) and ("\\" not in rel) and (".." not in rel)
    return False


def _is_prehensive_clora_bundle(
    tensors: Mapping[str, torch.Tensor],
    manifest: Optional[Mapping[str, Any]] = None,
) -> bool:
    if manifest is not None and str(manifest.get("actuator_kind") or "") == "c_lora_prehensive":
        return True
    has_so = any(k == "u_parallel" or k.endswith(".u_parallel") for k in tensors.keys())
    return ("prehension.u_pos" in tensors) and (not has_so)


def _check_ortho_f64(mat: torch.Tensor, label: str, *, tol: float = 1e-5) -> None:
    if mat.ndim != 2 or mat.shape[0] < 1 or mat.shape[1] < 1:
        raise StarbodyIntegrityError(f"Expected non-empty 2D tensor for {label}, got {tuple(mat.shape)}.")
    if mat.shape[1] > mat.shape[0]:
        raise StarbodyIntegrityError(f"Basis {label} has K={mat.shape[1]} > D={mat.shape[0]}.")
    m64 = mat.to(dtype=torch.float64)
    if not bool(torch.isfinite(m64).all().item()):
        raise StarbodyIntegrityError(f"Non-finite entry detected in {label}.")
    eye_k = torch.eye(int(m64.shape[1]), dtype=torch.float64)
    ortho_err = float(torch.linalg.norm(m64.T @ m64 - eye_k, ord="fro").item())
    if ortho_err >= float(tol):
        raise StarbodyIntegrityError(f"{label} fails float64 orthogonality: {ortho_err:.3e} >= {tol:.1e}.")


def _validate_prehensive_clora_geometry(
    tensors: Mapping[str, torch.Tensor],
    manifest: Optional[Mapping[str, Any]] = None,
) -> None:
    """Validates `c_lora_prehensive` cartridge tensors and `c_lora_spec` fail-closed."""
    for name, t in tensors.items():
        if not bool(torch.isfinite(t).all().item()):
            raise StarbodyIntegrityError(f"Non-finite entry detected in tensor '{name}'.")

    spec = (manifest or {}).get("c_lora_spec")
    if not isinstance(spec, Mapping):
        raise StarbodyIntegrityError("c_lora_prehensive cartridge missing `c_lora_spec` manifest object.")
    gate_idx_raw = spec.get("gate_layer_idx")
    if isinstance(gate_idx_raw, bool) or not isinstance(gate_idx_raw, int) or gate_idx_raw < 0:
        raise StarbodyIntegrityError(f"Invalid `c_lora_spec.gate_layer_idx`: {gate_idx_raw!r}.")
    raw_layers = spec.get("layer_indices")
    if (
        not isinstance(raw_layers, list)
        or not raw_layers
        or any(isinstance(li, bool) or not isinstance(li, int) for li in raw_layers)
    ):
        raise StarbodyIntegrityError(f"Invalid `c_lora_spec.layer_indices`: {raw_layers!r}.")
    if raw_layers != sorted(set(raw_layers)):
        raise StarbodyIntegrityError("`c_lora_spec.layer_indices` must be strictly sorted and unique.")
    if any(li <= gate_idx_raw for li in raw_layers):
        raise StarbodyIntegrityError(
            f"All `c_lora_spec.layer_indices` ({raw_layers}) must be strictly > gate_layer_idx ({gate_idx_raw})."
        )

    if "prehension.u_pos" not in tensors or "prehension.u_neg" not in tensors:
        raise StarbodyIntegrityError("c_lora_prehensive cartridge missing `prehension.u_pos` or `prehension.u_neg`.")
    u_pos = tensors["prehension.u_pos"]
    u_neg = tensors["prehension.u_neg"]
    _check_ortho_f64(u_pos, "prehension.u_pos")
    _check_ortho_f64(u_neg, "prehension.u_neg")
    d_dim = int(u_pos.shape[0])
    if int(u_neg.shape[0]) != d_dim:
        raise StarbodyIntegrityError(
            f"Hidden dim mismatch: prehension.u_pos D={d_dim} != prehension.u_neg D={int(u_neg.shape[0])}."
        )
    if manifest is not None and manifest.get("d_model") is not None and int(manifest["d_model"]) != d_dim:
        raise StarbodyIntegrityError(
            f"Manifest d_model={manifest['d_model']} != prehension.u_pos D={d_dim}."
        )

    if "prehension.u_drift" in tensors:
        u_drift = tensors["prehension.u_drift"]
        if u_drift.ndim != 2 or int(u_drift.shape[0]) != d_dim:
            raise StarbodyIntegrityError(f"Incompatible `prehension.u_drift` shape: {tuple(u_drift.shape)}.")
        if int(u_drift.shape[1]) > 0:
            _check_ortho_f64(u_drift, "prehension.u_drift")

    if "prehension.w_pos" in tensors:
        w_pos = tensors["prehension.w_pos"]
        if w_pos.ndim != 1 or int(w_pos.shape[0]) != d_dim:
            raise StarbodyIntegrityError(
                f"Incompatible `prehension.w_pos` shape: {tuple(w_pos.shape)}, expected ({d_dim},)."
            )

    for li in raw_layers:
        a_key = f"layer_{li}.lora_a"
        b_key = f"layer_{li}.lora_b"
        p_key = f"layer_{li}.u_protect"
        if a_key not in tensors or b_key not in tensors:
            raise StarbodyIntegrityError(f"Missing `{a_key}` or `{b_key}` for C-LoRA layer {li}.")
        la = tensors[a_key]
        lb = tensors[b_key]
        if la.ndim != 2 or lb.ndim != 2 or la.shape[0] < 1 or la.shape[1] < 1 or lb.shape[0] < 1:
            raise StarbodyIntegrityError(f"Invalid LoRA shapes at layer {li}: A={tuple(la.shape)}, B={tuple(lb.shape)}.")
        if int(la.shape[0]) != int(lb.shape[1]):
            raise StarbodyIntegrityError(
                f"LoRA rank mismatch at layer {li}: A={tuple(la.shape)}, B={tuple(lb.shape)}."
            )
        if int(lb.shape[0]) != d_dim:
            raise StarbodyIntegrityError(
                f"LoRA output dim mismatch at layer {li}: B.shape[0]={int(lb.shape[0])} != d_model={d_dim}."
            )
        if p_key in tensors:
            up = tensors[p_key]
            if up.ndim != 2 or int(up.shape[0]) != int(lb.shape[0]):
                raise StarbodyIntegrityError(
                    f"Incompatible `{p_key}` shape {tuple(up.shape)} for B shape {tuple(lb.shape)}."
                )
            if int(up.shape[1]) > 0:
                _check_ortho_f64(up, p_key)
                b64 = lb.to(dtype=torch.float64)
                b_norm = float(torch.linalg.norm(b64, ord="fro").item())
                if b_norm > 1e-12:
                    up64 = up.to(dtype=torch.float64)
                    leak_ratio = float(torch.linalg.norm(up64.T @ b64, ord="fro").item()) / b_norm
                    if leak_ratio >= 1e-4:
                        raise StarbodyIntegrityError(
                            f"Layer {li} lora_b violates u_protect nullspace: leak_ratio={leak_ratio:.3e} >= 1e-4."
                        )


def _validate_tensor_geometry(
    tensors: Dict[str, torch.Tensor],
    manifest: Optional[Mapping[str, Any]] = None,
) -> None:
    if _is_prehensive_clora_bundle(tensors, manifest):
        _validate_prehensive_clora_geometry(tensors, manifest)
        return

    u_map, a_map, _ = _extract_layer_tensors_from_dict(tensors)
    if not u_map:
        raise StarbodyIntegrityError("Cartridge contains no layer tangent bases (`layer_*.u_parallel`).")

    for l_idx, u_t in u_map.items():
        if l_idx not in a_map:
            raise StarbodyIntegrityError(f"Missing `a_skew` generator for layer {l_idx}.")
        a_t = a_map[l_idx]
        if u_t.ndim != 2 or a_t.ndim != 2 or u_t.shape[1] != a_t.shape[0] or a_t.shape[0] != a_t.shape[1]:
            raise StarbodyIntegrityError(
                f"Incompatible tensor shapes at layer {l_idx}: u={tuple(u_t.shape)}, a={tuple(a_t.shape)}"
            )
        k_dim = int(u_t.shape[1])
        u_64 = u_t.to(torch.float64)
        a_64 = a_t.to(torch.float64)
        ortho_err = float(torch.linalg.norm(u_64.T @ u_64 - torch.eye(k_dim, dtype=torch.float64)).item())
        skew_err = float(torch.linalg.norm(a_64 + a_64.T).item())
        if ortho_err >= 1e-5:
            raise StarbodyIntegrityError(f"Layer {l_idx} U_parallel fails float64 orthogonality: {ortho_err}")
        if skew_err >= 1e-6:
            raise StarbodyIntegrityError(f"Layer {l_idx} A_skew fails skew-symmetry: {skew_err}")


def _resolve_verifier_for_alg(public_key: Any, alg: str) -> Any:
    if alg == "custom":
        if callable(public_key) and not isinstance(public_key, (str, Path, Mapping)):
            return public_key
        if isinstance(public_key, Mapping) and "custom" in public_key:
            return public_key["custom"]
        raise StarbodySignatureError("Custom verifier callable not provided for `custom-callable` profile.")

    norm_alg = normalize_alg_name(alg)
    if isinstance(public_key, (str, Path, Mapping, HybridKeypair, StarbodyKeypair, LoadedPublicKey)):
        loaded = load_public_key(public_key)
    else:
        loaded = load_public_key(public_key)

    if isinstance(loaded, dict):
        if norm_alg not in loaded:
            raise StarbodySignatureError(
                f"Public keyset missing required algorithm '{norm_alg}' (available: {sorted(loaded.keys())})."
            )
        return loaded[norm_alg]
    if loaded.alg != norm_alg:
        raise StarbodySignatureError(
            f"Public key algorithm '{loaded.alg}' does not match required algorithm '{norm_alg}'."
        )
    return loaded


def _read_bounded_zip_member(zf: zipfile.ZipFile, name: str, max_bytes: int) -> bytes:
    """Reads a ZIP member with strict upper bounds on both header and decompressed stream size."""
    info = zf.getinfo(name)
    limit = int(max_bytes)
    if limit <= 0:
        raise ValueError(f"max_bytes must be positive, got {limit}")
    if info.file_size > limit:
        raise StarbodyIntegrityError(
            f"ZIP member '{name}' declared size {info.file_size} exceeds limit {limit} bytes (zip bomb blocked)."
        )
    with zf.open(info, "r") as handle:
        data = handle.read(limit + 1)
    if len(data) > limit:
        raise StarbodyIntegrityError(
            f"ZIP member '{name}' decompressed size exceeds limit {limit} bytes (zip bomb blocked)."
        )
    return data


def verify_cartridge(
    cartridge_path: Union[str, Path],
    public_key: Any = None,
    require_signature: bool = False,
    policy: Optional[str] = None,
    trust_store: Any = None,
    trust_store_root_key: Any = None,
    max_tensors_bytes: int = DEFAULT_MAX_TENSORS_BYTES,
) -> VerifiedCartridge:
    """
    Verifies a `.starbody` v2.0.0 or legacy v1.x cartridge fail-closed (verify-before-decompress):
      1. Blocks duplicate ZIP members, path traversal, non-allowlisted entries, and oversized members.
      2. Reads and parses `manifest.json` strictly (`NaN`/`Infinity` rejected) without decompressing tensors.
      3. Verifies detached ML-DSA-87 / ML-DSA-65 / Ed25519 signatures and exact signing_policy over raw
         UTF-8 `manifest.json` bytes against `public_key` or `trust_store` BEFORE decompressing `tensors.safetensors`.
      4. Decompresses `receipt.json` & `tensors.safetensors` under explicit size bounds, checks SHA-384 + SHA-256 digests,
         loads safetensors weights, and asserts float64 orthogonality (<1e-5) and skew-symmetry (<1e-6).
    """
    if public_key is not None and trust_store is not None:
        raise StarbodyPolicyError("Provide either `public_key` or `trust_store`, not both.")
    ts: Optional[StarbodyTrustStore] = (
        load_trust_store(trust_store, root_public_key=trust_store_root_key) if trust_store is not None else None
    )
    effective_require_sig = bool(require_signature or ts is not None)

    path = Path(cartridge_path)
    if not path.exists():
        raise StarbodyIntegrityError(f"Cartridge file not found: {path}")

    try:
        with zipfile.ZipFile(path, "r") as zf:
            raw_names = zf.namelist()
            if len(raw_names) != len(set(raw_names)):
                raise StarbodyIntegrityError(
                    "Duplicate ZIP member detected in cartridge archive (shadowing attack blocked)."
                )
            names = set(raw_names)
            unexpected = sorted(n for n in names if not _is_allowed_archive_member(n))
            if unexpected:
                raise StarbodyIntegrityError(
                    f"Forbidden or unexpected archive member(s) in cartridge: {unexpected}"
                )
            for req in ("manifest.json", "receipt.json", "tensors.safetensors"):
                if req not in names:
                    raise StarbodyIntegrityError(f"Cartridge missing required member '{req}'")

            # Verify-before-decompress: read only bounded manifest & signature metadata first.
            manifest_bytes = _read_bounded_zip_member(zf, "manifest.json", MAX_MANIFEST_BYTES)
            manifest = strict_json_loads(manifest_bytes)
            if not isinstance(manifest, dict):
                raise StarbodyIntegrityError("Cartridge manifest.json must be a JSON object.")
            manifest_dig = compute_digests(manifest_bytes)

            sigs_json_bytes = (
                _read_bounded_zip_member(zf, "signatures.json", MAX_SIG_BYTES) if "signatures.json" in names else None
            )
            legacy_sig_bytes = (
                _read_bounded_zip_member(zf, "signature.ed25519", MAX_SIG_BYTES)
                if "signature.ed25519" in names
                else None
            )
            zip_sig_files = {
                n: _read_bounded_zip_member(zf, n, MAX_SIG_BYTES)
                for n in sorted(names)
                if n.startswith("signatures/") and n.endswith(".sig")
            }

            fmt_ver = str(manifest.get("format_version", "starbody.v1"))
            is_v2 = fmt_ver.startswith("2.") or ("integrity" in manifest and "signing_policy" in manifest)

            if not is_v2:
                if policy is not None and policy not in ("legacy-v1", "v1"):
                    raise StarbodyPolicyError(
                        f"Cartridge uses legacy format '{fmt_ver}', rejected under strict policy '{policy}'."
                    )
                if sigs_json_bytes is not None or zip_sig_files:
                    raise StarbodyPolicyError("Legacy v1 cartridge must not contain v2 `signatures.json` entries.")

                sig_present = legacy_sig_bytes is not None and bool(manifest.get("signature_present", False))
                sig_valid: Optional[bool] = None
                verified_algs: List[str] = []
                signer_key_ids: Dict[str, str] = {}
                signer_key_fingerprints: Dict[str, str] = {}
                verified_issuers: Dict[str, str] = {}
                if effective_require_sig and public_key is None and ts is None:
                    raise StarbodySignatureError(
                        "Signature verification was required but no pinned public key or trust store was supplied."
                    )
                if effective_require_sig and not sig_present:
                    raise StarbodySignatureError("Cartridge signature required, but `signature.ed25519` is absent.")
                if sig_present and ts is not None and legacy_sig_bytes is not None:
                    msg_v1 = manifest_dig["sha256"].encode("utf-8")
                    for lk, ts_entry in ts.revoked_keys_for_alg("ed25519"):
                        if _verify_signature_bytes_v1(msg_v1, legacy_sig_bytes, lk):
                            raise StarbodyKeyRevokedError(
                                f"Legacy v1 Ed25519 signer '{lk.key_id}' (issuer='{ts_entry.issuer}') was revoked: "
                                f"{ts_entry.revoked_reason or 'revoked'}."
                            )
                    for lk, ts_entry in ts.active_keys_for_alg("ed25519"):
                        if _verify_signature_bytes_v1(msg_v1, legacy_sig_bytes, lk):
                            sig_valid = True
                            verified_algs = ["ed25519"]
                            signer_key_ids = {"ed25519": lk.key_id}
                            signer_key_fingerprints = {"ed25519": lk.fingerprint_sha384}
                            verified_issuers = {"ed25519": ts_entry.issuer}
                            break
                    if sig_valid is not True:
                        raise StarbodySignatureError(
                            "Legacy v1 Ed25519 signature did not match any active pinned key in trust store."
                        )
                elif sig_present and public_key is not None and legacy_sig_bytes is not None:
                    sig_valid = _verify_signature_bytes_v1(
                        manifest_dig["sha256"].encode("utf-8"), legacy_sig_bytes, public_key
                    )
                    if not sig_valid:
                        raise StarbodySignatureError("Ed25519 signature verification failed on cartridge manifest.")
                    verified_algs = ["ed25519"]

                # Signatures (or explicit unsigned check) passed -> now decompress receipt & tensors under bounds.
                receipt_bytes = _read_bounded_zip_member(zf, "receipt.json", MAX_RECEIPT_BYTES)
                receipt = strict_json_loads(receipt_bytes)
                if not isinstance(receipt, dict):
                    raise StarbodyIntegrityError("Cartridge receipt.json must be a JSON object.")
                tensors_bytes = _read_bounded_zip_member(zf, "tensors.safetensors", int(max_tensors_bytes))
                tensors_dig = compute_digests(tensors_bytes)
                receipt_dig = compute_digests(receipt_bytes)

                expected_tensors_sha = str(manifest.get("tensors_sha256", ""))
                expected_receipt_sha = str(manifest.get("receipt_sha256", ""))
                if not hmac.compare_digest(tensors_dig["sha256"], expected_tensors_sha):
                    raise StarbodyIntegrityError(
                        f"SHA-256 mismatch on tensors.safetensors: expected {expected_tensors_sha}, got {tensors_dig['sha256']}"
                    )
                if not hmac.compare_digest(receipt_dig["sha256"], expected_receipt_sha):
                    raise StarbodyIntegrityError(
                        f"SHA-256 mismatch on receipt.json: expected {expected_receipt_sha}, got {receipt_dig['sha256']}"
                    )

                try:
                    tensors = safetensors_load(tensors_bytes)
                except Exception as exc:
                    raise StarbodyIntegrityError(f"Failed safetensors load: {exc}") from exc
                _validate_tensor_geometry(tensors, manifest=manifest)

                return VerifiedCartridge(
                    manifest=manifest,
                    receipt=receipt,
                    tensors=tensors,
                    tensors_sha256=tensors_dig["sha256"],
                    receipt_sha256=receipt_dig["sha256"],
                    manifest_sha256=manifest_dig["sha256"],
                    signature_present=sig_present,
                    signature_valid=sig_valid,
                    ledger_head_sha256=str(manifest.get("ledger_head_sha256", "")),
                    format_version=fmt_ver,
                    tensors_sha384=tensors_dig["sha384"],
                    receipt_sha384=receipt_dig["sha384"],
                    manifest_sha384=manifest_dig["sha384"],
                    ledger_head_sha384="",
                    ledger_entry_index=0,
                    signing_profile="legacy-v1",
                    verified_algorithms=verified_algs,
                    signer_key_ids=signer_key_ids,
                    signer_key_fingerprints=signer_key_fingerprints,
                    verified_issuers=verified_issuers,
                    trust_store_used=(ts is not None),
                )

            # ---------------- v2.0.0 Fail-Closed Crypto-Agile Path (Verify BEFORE Tensor Decompression) ----------------
            if legacy_sig_bytes is not None:
                raise StarbodyPolicyError("Legacy `signature.ed25519` member is forbidden inside v2.0.0 cartridge.")
            if fmt_ver != "2.0.0":
                raise StarbodyPolicyError(f"Unsupported v2 cartridge format_version '{fmt_ver}'.")

            integrity = manifest.get("integrity")
            signing_policy = manifest.get("signing_policy")
            if not isinstance(integrity, Mapping) or not isinstance(signing_policy, Mapping):
                raise StarbodyPolicyError("v2.0.0 cartridge manifest missing `integrity` or `signing_policy` object.")

            t_dig_exp = integrity.get("tensors_digests")
            r_dig_exp = integrity.get("receipt_digests")
            if not isinstance(t_dig_exp, Mapping) or not isinstance(r_dig_exp, Mapping):
                raise StarbodyIntegrityError("v2.0.0 cartridge missing `tensors_digests` or `receipt_digests`.")

            profile = str(signing_policy.get("profile", ""))
            manifest_ctx_str = signing_policy.get("context")
            required_algs = signing_policy.get("required_algs")
            expected_key_ids = signing_policy.get("expected_key_ids")
            if not isinstance(required_algs, list) or not isinstance(expected_key_ids, Mapping):
                raise StarbodyPolicyError("Malformed `signing_policy` in v2.0.0 manifest.")

            if profile == "unsigned":
                if required_algs or expected_key_ids or manifest_ctx_str is not None:
                    raise StarbodyPolicyError(
                        "Unsigned v2.0.0 policy must have empty required_algs/expected_key_ids and null context."
                    )
            elif profile == "custom-callable":
                if required_algs != ["custom"] or manifest_ctx_str != "starbody.cartridge.v2.custom-callable":
                    raise StarbodyPolicyError("Tampered `custom-callable` signing_policy in manifest.")
            else:
                if profile not in SIGNING_PROFILES:
                    raise StarbodyPolicyError(f"Unknown v2.0.0 signing_policy.profile '{profile}'.")
                canon = SIGNING_PROFILES[profile]
                if required_algs != list(canon["required_algs"]):
                    raise StarbodyPolicyError(
                        f"Signing policy algorithm list tampered: profile '{profile}' requires {list(canon['required_algs'])}, got {required_algs}."
                    )
                if manifest_ctx_str != canon["context"].decode("ascii"):
                    raise StarbodyPolicyError(
                        f"Signing policy context tampered: expected '{canon['context'].decode('ascii')}', got '{manifest_ctx_str}'."
                    )

            if policy is not None and profile != policy:
                raise StarbodyPolicyError(
                    f"Cartridge signing profile '{profile}' rejected by required policy '{policy}'."
                )

            if sigs_json_bytes is None:
                raise StarbodySignatureError("v2.0.0 cartridge missing required `signatures.json`.")
            sigs_env = strict_json_loads(sigs_json_bytes)
            if not isinstance(sigs_env, Mapping) or not isinstance(sigs_env.get("signatures"), list):
                raise StarbodySignatureError("Malformed `signatures.json` envelope in v2.0.0 cartridge.")

            if not hmac.compare_digest(manifest_dig["sha384"], str(sigs_env.get("manifest_sha384", ""))):
                raise StarbodySignatureError(
                    "signatures.json manifest_sha384 does not match raw manifest.json bytes."
                )

            sig_entries = sigs_env["signatures"]
            sig_by_alg: Dict[str, Tuple[str, str, bytes]] = {}
            referenced_files: set[str] = set()
            for row in sig_entries:
                if not isinstance(row, Mapping):
                    raise StarbodySignatureError("Malformed entry inside `signatures.json`.")
                alg_raw = str(row.get("alg", ""))
                key_id = str(row.get("key_id", ""))
                rel_file = str(row.get("file", ""))
                if not alg_raw or not key_id or not rel_file:
                    raise StarbodySignatureError("Signature metadata entry missing alg, key_id, or file.")
                if alg_raw in sig_by_alg:
                    raise StarbodySignatureError(f"Duplicate signature entry for algorithm '{alg_raw}'.")
                expected_file = f"signatures/{alg_raw}_{key_id}.sig"
                if rel_file != expected_file or rel_file not in zip_sig_files:
                    raise StarbodySignatureError(
                        f"Detached signature file mismatch or missing in archive: '{rel_file}'."
                    )
                referenced_files.add(rel_file)
                sig_by_alg[alg_raw] = (key_id, rel_file, zip_sig_files[rel_file])

            unreferenced = sorted(set(zip_sig_files.keys()) - referenced_files)
            if unreferenced:
                raise StarbodyIntegrityError(
                    f"Unreferenced signature artifact(s) detected in cartridge: {unreferenced}"
                )

            req_set = {str(a) for a in required_algs}
            if set(sig_by_alg.keys()) != req_set:
                extra = sorted(set(sig_by_alg.keys()) - req_set)
                missing = sorted(req_set - set(sig_by_alg.keys()))
                if missing:
                    raise StarbodyPolicyError(
                        f"Cartridge missing required signature(s) {missing} under profile '{profile}'."
                    )
                raise StarbodyPolicyError(
                    f"Unexpected extra signature algorithm(s) {extra} in signatures.json under profile '{profile}'."
                )
            if set(str(k) for k in expected_key_ids.keys()) != req_set:
                raise StarbodyPolicyError("Manifest `expected_key_ids` keys do not match `required_algs`.")

            for alg_s in [str(a) for a in required_algs]:
                if not hmac.compare_digest(sig_by_alg[alg_s][0], str(expected_key_ids[alg_s])):
                    raise StarbodySignatureError(
                        f"Detached signature key_id '{sig_by_alg[alg_s][0]}' does not match manifest expected_key_ids['{alg_s}']='{expected_key_ids[alg_s]}'."
                    )

            sig_present = bool(required_algs) and len(sig_by_alg) == len(required_algs)
            if effective_require_sig and public_key is None and ts is None:
                raise StarbodySignatureError(
                    "Signature verification was required but no pinned public key or trust store was supplied."
                )
            if effective_require_sig and (profile == "unsigned" or not sig_present):
                raise StarbodySignatureError("Cartridge signature required, but bundle is unsigned.")

            sig_valid = None
            verified_algs = []
            signer_key_ids = {k: str(v) for k, v in expected_key_ids.items()}
            signer_key_fingerprints = {}
            verified_issuers = {}

            if sig_present and (public_key is not None or ts is not None):
                ctx_bytes = str(manifest_ctx_str).encode("ascii")
                for alg in required_algs:
                    alg_s = str(alg)
                    exp_kid, _, raw_sig = sig_by_alg[alg_s]
                    if ts is not None:
                        if alg_s == "custom":
                            raise StarbodyPolicyError("Trust store cannot verify `custom-callable` signing profile.")
                        verifier_key, ts_entry = ts.resolve_active_key(alg_s, exp_kid)
                        lk_ver = verify_payload(
                            manifest_bytes,
                            raw_sig,
                            verifier_key,
                            context=ctx_bytes,
                            alg=alg_s,
                            expected_key_id=exp_kid,
                        )
                        verified_issuers[alg_s] = ts_entry.issuer
                        signer_key_fingerprints[alg_s] = lk_ver.fingerprint_sha384
                    else:
                        verifier_key = _resolve_verifier_for_alg(public_key, alg_s)
                        if alg_s == "custom":
                            if not bool(verifier_key(manifest_bytes, raw_sig)):
                                raise StarbodySignatureError("Custom signature verification failed on raw manifest.json.")
                        else:
                            lk_ver = verify_payload(
                                manifest_bytes,
                                raw_sig,
                                verifier_key,
                                context=ctx_bytes,
                                alg=alg_s,
                                expected_key_id=exp_kid,
                            )
                            signer_key_fingerprints[alg_s] = lk_ver.fingerprint_sha384
                    verified_algs.append(alg_s)
                sig_valid = True

            # Signatures verified (or explicitly permitted unsigned) -> now decompress receipt & tensors under bounds.
            receipt_bytes = _read_bounded_zip_member(zf, "receipt.json", MAX_RECEIPT_BYTES)
            receipt = strict_json_loads(receipt_bytes)
            if not isinstance(receipt, dict):
                raise StarbodyIntegrityError("Cartridge receipt.json must be a JSON object.")
            tensors_bytes = _read_bounded_zip_member(zf, "tensors.safetensors", int(max_tensors_bytes))
    except zipfile.BadZipFile as exc:
        raise StarbodyIntegrityError(f"Corrupt cartridge ZIP archive: {exc}") from exc

    tensors_dig = compute_digests(tensors_bytes)
    receipt_dig = compute_digests(receipt_bytes)

    if not hmac.compare_digest(tensors_dig["sha384"], str(t_dig_exp.get("sha384", ""))):
        sha256_also = ""
        if not hmac.compare_digest(tensors_dig["sha256"], str(t_dig_exp.get("sha256", ""))):
            sha256_also = " and SHA-256 mismatch"
        raise StarbodyIntegrityError(
            f"SHA-384 mismatch{sha256_also} on tensors.safetensors: expected {t_dig_exp.get('sha384')}, got {tensors_dig['sha384']}"
        )
    if not hmac.compare_digest(tensors_dig["sha256"], str(t_dig_exp.get("sha256", ""))) or not hmac.compare_digest(
        tensors_dig["sha256"], str(integrity.get("tensors_sha256", ""))
    ):
        raise StarbodyIntegrityError(
            f"SHA-256 mismatch on tensors.safetensors: expected {t_dig_exp.get('sha256')}, got {tensors_dig['sha256']}"
        )
    if not hmac.compare_digest(receipt_dig["sha384"], str(r_dig_exp.get("sha384", ""))):
        sha256_also = ""
        if not hmac.compare_digest(receipt_dig["sha256"], str(r_dig_exp.get("sha256", ""))):
            sha256_also = " and SHA-256 mismatch"
        raise StarbodyIntegrityError(
            f"SHA-384 mismatch{sha256_also} on receipt.json: expected {r_dig_exp.get('sha384')}, got {receipt_dig['sha384']}"
        )
    if not hmac.compare_digest(receipt_dig["sha256"], str(r_dig_exp.get("sha256", ""))):
        raise StarbodyIntegrityError(
            f"SHA-256 mismatch on receipt.json: expected {r_dig_exp.get('sha256')}, got {receipt_dig['sha256']}"
        )

    try:
        tensors = safetensors_load(tensors_bytes)
    except Exception as exc:
        raise StarbodyIntegrityError(f"Failed safetensors load: {exc}") from exc
    _validate_tensor_geometry(tensors, manifest=manifest)

    return VerifiedCartridge(
        manifest=manifest,
        receipt=receipt,
        tensors=tensors,
        tensors_sha256=tensors_dig["sha256"],
        receipt_sha256=receipt_dig["sha256"],
        manifest_sha256=manifest_dig["sha256"],
        signature_present=sig_present,
        signature_valid=sig_valid,
        ledger_head_sha256=str(integrity.get("ledger_head_sha256", "")),
        format_version=fmt_ver,
        tensors_sha384=tensors_dig["sha384"],
        receipt_sha384=receipt_dig["sha384"],
        manifest_sha384=manifest_dig["sha384"],
        ledger_head_sha384=str(integrity.get("ledger_head_sha384", "")),
        ledger_entry_index=int(integrity.get("ledger_entry_index", 0) or 0),
        signing_profile=profile,
        verified_algorithms=verified_algs,
        signer_key_ids=signer_key_ids,
        signer_key_fingerprints=signer_key_fingerprints,
        verified_issuers=verified_issuers,
        trust_store_used=(ts is not None),
    )


class AttachedCartridgeHandle:
    """Live runtime handle managing a mounted `.starbody` cartridge and hook teardown."""

    def __init__(
        self,
        model: torch.nn.Module,
        verified: VerifiedCartridge,
        ctx_manager: Any,
        ctrl: AttachedController,
        guard_state: Optional[GuardRuntimeState],
    ) -> None:
        self.model = model
        self.verified = verified
        self._ctx_manager = ctx_manager
        self.controller = ctrl
        self.guard_state = guard_state
        self._detached = False

    @property
    def verification_receipt(self) -> Dict[str, Any]:
        return self.verified.verification_receipt()

    @property
    def verification_receipt_line(self) -> str:
        return self.verified.format_receipt_line()

    def detach(self) -> None:
        if not self._detached:
            if self._ctx_manager is not None:
                self._ctx_manager.__exit__(None, None, None)
                self._ctx_manager = None
            if getattr(self.model, "starbody_detach", None) == self.detach:
                delattr(self.model, "starbody_detach")
            if hasattr(self.model, "_starbody_guard_state"):
                delattr(self.model, "_starbody_guard_state")
            self._detached = True


def build_normalized_guard_fn(
    verified: VerifiedCartridge,
    baselines_64: Dict[int, torch.Tensor],
    chosen_dose: float,
    emit_warnings: bool = True,
    *,
    allow_full_exit: Optional[bool] = None,
    require_calibrated_baseline: Optional[bool] = None,
    batch_aggregation: Optional[str] = None,
    hard_exit_multiplier: Optional[float] = None,
    max_causal_e_perp: Optional[float] = None,
    max_causal_norm_drift: Optional[float] = None,
    record_causal_metrics: bool = False,
    sync_free: bool = False,
    decode_guard_mode: str = "all",
    target_layer_indices: Optional[Sequence[int]] = None,
) -> Tuple[Callable[[int, torch.Tensor, torch.Tensor, AttachedController], None], GuardRuntimeState]:
    """
    Constructs an energy-normalized orthogonal-drift guard callback and telemetry state.

    Supports both scalar doses (`batch_aggregation="max"` default so single bad rows are not
    diluted) and multi-tenant per-row dose lists/tensors (attenuating only offending rows),
    explicit exit to `0.0` (`allow_full_exit=True` or `hard_exit_multiplier`), uncalibrated
    baseline rejection (`require_calibrated_baseline=True`), and a causal `post_step` rollback
    hook checking `x_post - x_pre` orthogonality and L2 norm conservation.
    """
    guard_policy = verified.manifest.get("guard_policy") or {}
    max_budget = float(guard_policy.get("max_e_perp_budget", 0.02))
    attenuation_factor = float(guard_policy.get("attenuation_factor", 0.5))
    normalization = str(guard_policy.get("normalization", "baseline_energy"))
    spread_mult = float(guard_policy.get("spread_safety_multiplier", 2.5))

    eff_allow_full_exit = bool(
        allow_full_exit if allow_full_exit is not None else guard_policy.get("allow_full_exit", False)
    )
    min_floor_ratio = 0.0 if eff_allow_full_exit else float(guard_policy.get("min_dose_floor_ratio", 0.05))
    eff_require_cal = bool(
        require_calibrated_baseline
        if require_calibrated_baseline is not None
        else guard_policy.get("require_calibrated_baseline", False)
    )
    eff_agg = str(
        batch_aggregation if batch_aggregation is not None else guard_policy.get("batch_aggregation", "max")
    ).lower().strip()
    if eff_agg not in ("max", "mean"):
        raise ValueError(f"Unsupported batch_aggregation '{eff_agg}'; use 'max' or 'mean'.")

    eff_hard_mult_raw = (
        hard_exit_multiplier if hard_exit_multiplier is not None else guard_policy.get("hard_exit_multiplier")
    )
    eff_hard_mult = float(eff_hard_mult_raw) if eff_hard_mult_raw is not None else None

    eff_max_causal_ep_raw = (
        max_causal_e_perp if max_causal_e_perp is not None else guard_policy.get("max_causal_e_perp")
    )
    eff_max_causal_ep = float(eff_max_causal_ep_raw) if eff_max_causal_ep_raw is not None else None

    eff_max_causal_nd_raw = (
        max_causal_norm_drift if max_causal_norm_drift is not None else guard_policy.get("max_causal_norm_drift")
    )
    eff_max_causal_nd = float(eff_max_causal_nd_raw) if eff_max_causal_nd_raw is not None else None

    base_energy_map = {int(k): float(v) for k, v in (guard_policy.get("baseline_energy_by_layer") or {}).items()}
    base_spread_map = {int(k): float(v) for k, v in (guard_policy.get("baseline_rel_spread_by_layer") or {}).items()}

    eff_decode_mode = str(decode_guard_mode or "all").lower().strip()
    if eff_decode_mode not in ("all", "prefill_all_decode_tail_robin"):
        raise ValueError(
            f"Unsupported decode_guard_mode '{decode_guard_mode}'; use 'all' or 'prefill_all_decode_tail_robin'."
        )

    guard_state = GuardRuntimeState(
        max_e_perp_budget=max_budget,
        initial_dose_s=chosen_dose,
        active_dose_s=chosen_dose,
        normalization=normalization,
        min_dose_floor_ratio=min_floor_ratio,
        sync_free=bool(sync_free),
        decode_guard_mode=eff_decode_mode,
    )
    initial_row_doses: Dict[int, float] = {}

    if sync_free:
        sorted_targets = sorted(int(i) for i in (target_layer_indices or baselines_64.keys()))
        first_layer_idx = sorted_targets[0] if sorted_targets else None
        last_layer_idx = sorted_targets[-1] if sorted_targets else None
        upstream_layers = sorted_targets[:-1]
        sf_state: Dict[str, Any] = {
            "decode_step": -1,
            "active_upstream": upstream_layers[0] if upstream_layers else None,
            "checked_last": False,
            "acc": None,
            "u_work": {},
            "ref_work": {},
        }

        def _ensure_acc(dev: torch.device, dt: torch.dtype) -> Dict[str, torch.Tensor]:
            acc = sf_state["acc"]
            if acc is None:
                z = torch.zeros((), device=dev, dtype=torch.float32)
                acc = {
                    "last_rel": z.clone(),
                    "max_excess": z.clone(),
                    "last_thr": torch.tensor(float(max_budget), device=dev, dtype=torch.float32),
                    "max_causal_ep": z.clone(),
                    "max_causal_dr": z.clone(),
                    "max_causal_nd": z.clone(),
                }
                sf_state["acc"] = acc
            return acc

        def _should_check_layer(l_idx: int, x: torch.Tensor) -> bool:
            is_prefill = (x.ndim < 3) or (int(x.shape[1]) > 1)
            if eff_decode_mode == "all" or is_prefill or last_layer_idx is None:
                return True
            if l_idx == first_layer_idx:
                sf_state["decode_step"] += 1
                if upstream_layers:
                    sf_state["active_upstream"] = upstream_layers[sf_state["decode_step"] % len(upstream_layers)]
            return (l_idx == last_layer_idx) or (l_idx == sf_state["active_upstream"])

        def _get_sf_tensors(l_idx: int, x: torch.Tensor, u_mat: torch.Tensor) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
            key = (l_idx, x.device, x.dtype)
            u_map_sf = sf_state["u_work"]
            if key not in u_map_sf:
                u_map_sf[key] = u_mat.detach().to(device=x.device, dtype=x.dtype).contiguous()
            ref_map_sf = sf_state["ref_work"]
            if key not in ref_map_sf:
                ref_raw = baselines_64.get(l_idx)
                ref_map_sf[key] = (
                    ref_raw.detach().to(device=x.device, dtype=x.dtype).contiguous().reshape(1, -1)
                    if ref_raw is not None
                    else None
                )
            return ref_map_sf[key], u_map_sf[key]

        def _flush_sf() -> None:
            acc = sf_state["acc"]
            if acc is None:
                return
            vals = torch.stack([
                acc["last_rel"],
                acc["max_excess"],
                acc["last_thr"],
                acc["max_causal_ep"],
                acc["max_causal_dr"],
                acc["max_causal_nd"],
            ]).detach().cpu().tolist()
            guard_state.last_e_perp = float(vals[0])
            guard_state.max_row_e_perp = max(guard_state.max_row_e_perp, float(vals[0]))
            guard_state.max_excess_e_perp = max(guard_state.max_excess_e_perp, float(vals[1]))
            guard_state.effective_threshold = float(vals[2])
            guard_state.causal_e_perp = max(guard_state.causal_e_perp, float(vals[3]))
            guard_state.causal_delta_rel = max(guard_state.causal_delta_rel, float(vals[4]))
            guard_state.causal_norm_drift = max(guard_state.causal_norm_drift, float(vals[5]))

        guard_state._flush_fn = _flush_sf

        def _sf_guard_fn(l_idx: int, x: torch.Tensor, u_mat: torch.Tensor, _ctrl: AttachedController) -> None:
            do_chk = _should_check_layer(l_idx, x)
            sf_state["checked_last"] = do_chk
            if not do_chk:
                return
            ref_w, u_w = _get_sf_tensors(l_idx, x, u_mat)
            if ref_w is None:
                if eff_require_cal:
                    raise StarbodyPolicyError(
                        f"Missing calibrated baseline for layer {l_idx} (`require_calibrated_baseline=True`; TOFU seeding blocked)."
                    )
                guard_state.uncalibrated_baseline_used = True
                return
            acc = _ensure_acc(x.device, x.dtype)
            xl = x.detach()[:, -1, :] if x.ndim == 3 else x.detach()
            if xl.ndim == 1:
                xl = xl.unsqueeze(0)
            be_val = max(base_energy_map.get(l_idx, 1.0), 1.0)
            bf_val = max(0.0, spread_mult * base_spread_map.get(l_idx, 0.0))
            rel_thr_val = max_budget + bf_val
            d = xl - ref_w
            raw = ((d * d).sum(dim=-1) - (d @ u_w).square().sum(dim=-1)).clamp_min(0.0)
            x_en = (xl * xl).sum(dim=-1).clamp_min(be_val)
            rel = (raw / x_en).max().to(torch.float32)
            excess = (rel - bf_val).clamp_min(0.0)
            acc["last_rel"] = rel
            acc["max_excess"] = torch.maximum(acc["max_excess"], excess)
            acc["last_thr"] = acc["last_thr"].new_tensor(float(rel_thr_val))

        def _sf_post_step(
            l_idx: int,
            x_pre: torch.Tensor,
            x_post: torch.Tensor,
            u_mat: torch.Tensor,
            ctrl: AttachedController,
        ) -> torch.Tensor:
            if not record_causal_metrics and eff_max_causal_ep is None and eff_max_causal_nd is None:
                return x_post
            if not sf_state["checked_last"]:
                return x_post
            if eff_max_causal_ep is not None or eff_max_causal_nd is not None:
                # Preserve exact rollback semantics when explicit causal rollback limits are requested.
                f64_dev = float64_device(x_pre.device)
                pre_last = x_pre.detach()[:, -1, :] if x_pre.ndim == 3 else x_pre.detach()
                post_last = x_post.detach()[:, -1, :] if x_post.ndim == 3 else x_post.detach()
                if pre_last.ndim == 1:
                    pre_last = pre_last.unsqueeze(0)
                    post_last = post_last.unsqueeze(0)
                pre_64 = pre_last.to(device=f64_dev, dtype=torch.float64)
                post_64 = post_last.to(device=f64_dev, dtype=torch.float64)
                diff_64 = post_64 - pre_64
                u_64 = u_mat.detach().to(device=f64_dev, dtype=torch.float64)
                diff_perp = diff_64 - (diff_64 @ u_64) @ u_64.T
                n_pre = torch.linalg.norm(pre_64, dim=-1).clamp(min=1e-12)
                n_post = torch.linalg.norm(post_64, dim=-1)
                ep_rows = torch.sum(diff_perp ** 2, dim=-1).clamp(min=0.0) / torch.clamp(n_pre ** 2, min=1.0)
                nd_rows = torch.abs(n_post - n_pre) / n_pre
                dr_rows = torch.linalg.norm(diff_64, dim=-1) / n_pre
                acc = _ensure_acc(x_pre.device, x_pre.dtype)
                acc["max_causal_ep"] = torch.maximum(acc["max_causal_ep"], ep_rows.max().to(device=x_pre.device, dtype=torch.float32))
                acc["max_causal_dr"] = torch.maximum(acc["max_causal_dr"], dr_rows.max().to(device=x_pre.device, dtype=torch.float32))
                acc["max_causal_nd"] = torch.maximum(acc["max_causal_nd"], nd_rows.max().to(device=x_pre.device, dtype=torch.float32))
                ep_bad = ep_rows > eff_max_causal_ep if eff_max_causal_ep is not None else torch.zeros_like(ep_rows, dtype=torch.bool)
                nd_bad = nd_rows > eff_max_causal_nd if eff_max_causal_nd is not None else torch.zeros_like(nd_rows, dtype=torch.bool)
                if bool(torch.any(ep_bad | nd_bad).item()):
                    guard_state.causal_rollback_count += 1
                    guard_state.exited = True
                    ctrl.active_dose_s = 0.0
                    guard_state.active_dose_s = 0.0
                    return x_pre
                return x_post

            _, u_w = _get_sf_tensors(l_idx, x_pre, u_mat)
            acc = _ensure_acc(x_pre.device, x_pre.dtype)
            pre_last = x_pre.detach()[:, -1, :] if x_pre.ndim == 3 else x_pre.detach()
            post_last = x_post.detach()[:, -1, :] if x_post.ndim == 3 else x_post.detach()
            if pre_last.ndim == 1:
                pre_last = pre_last.unsqueeze(0)
                post_last = post_last.unsqueeze(0)
            dl = post_last - pre_last
            dl_en = (dl * dl).sum(dim=-1)
            n_pre_sq = (pre_last * pre_last).sum(dim=-1).clamp_min(1.0)
            n_pre = (pre_last * pre_last).sum(dim=-1).clamp_min(1e-12).sqrt()
            n_post = (post_last * post_last).sum(dim=-1).clamp_min(0.0).sqrt()
            c_ep = ((dl_en - (dl @ u_w).square().sum(dim=-1)).clamp_min(0.0) / n_pre_sq).max().to(torch.float32)
            c_dr = (dl_en.clamp_min(0.0).sqrt() / n_pre).max().to(torch.float32)
            c_nd = ((n_post - n_pre).abs() / n_pre).max().to(torch.float32)
            acc["max_causal_ep"] = torch.maximum(acc["max_causal_ep"], c_ep)
            acc["max_causal_dr"] = torch.maximum(acc["max_causal_dr"], c_dr)
            acc["max_causal_nd"] = torch.maximum(acc["max_causal_nd"], c_nd)
            return x_post

        setattr(_sf_guard_fn, "post_step", _sf_post_step)
        return _sf_guard_fn, guard_state

    def _guard_fn(l_idx: int, x: torch.Tensor, u_mat: torch.Tensor, ctrl: AttachedController) -> None:
        f64_dev = float64_device(x.device)
        x_last = x.detach()[:, -1, :] if x.ndim == 3 else x.detach()
        if x_last.ndim == 1:
            x_last = x_last.unsqueeze(0)
        x_64 = x_last.to(device=f64_dev, dtype=torch.float64)
        ref_64 = baselines_64.get(l_idx)
        if ref_64 is None:
            if eff_require_cal:
                raise StarbodyPolicyError(
                    f"Missing calibrated baseline for layer {l_idx} (`require_calibrated_baseline=True`; TOFU seeding blocked)."
                )
            baselines_64[l_idx] = x_64.mean(dim=0)
            guard_state.uncalibrated_baseline_used = True
            guard_state.last_e_perp = 0.0
            guard_state.last_raw_e_perp = 0.0
            guard_state.max_row_e_perp = 0.0
            guard_state.mean_row_e_perp = 0.0
            return
        if ref_64.device != f64_dev or ref_64.dtype != torch.float64:
            ref_64 = ref_64.to(device=f64_dev, dtype=torch.float64)
            baselines_64[l_idx] = ref_64

        delta_64 = x_64 - ref_64.unsqueeze(0)
        u_64 = u_mat.detach().to(device=f64_dev, dtype=torch.float64)
        proj_par = (delta_64 @ u_64) @ u_64.T
        delta_perp = delta_64 - proj_par

        raw_rows = torch.sum(delta_perp ** 2, dim=-1).clamp(min=0.0)  # [B]
        x_energy_rows = torch.sum(x_64 ** 2, dim=-1).clamp(min=1e-12)  # [B]
        base_energy = base_energy_map.get(l_idx, max(float(torch.sum(ref_64 ** 2).item()), 1.0))
        base_spread = base_spread_map.get(l_idx, 0.0)
        denom_rows = torch.clamp(x_energy_rows, min=max(base_energy, 1.0))
        rel_rows = raw_rows / denom_rows
        spike_rows = raw_rows / max(base_energy, 1.0)

        rel_threshold = max_budget + spread_mult * base_spread
        spike_threshold = max(10.0, 16.0 * base_spread)
        max_row_ep = float(rel_rows.max().item())
        mean_row_ep = float(rel_rows.mean().item())
        max_raw_ep = float(raw_rows.max().item())
        mean_raw_ep = float(raw_rows.mean().item())

        guard_state.max_row_e_perp = max_row_ep
        guard_state.mean_row_e_perp = mean_row_ep
        guard_state.effective_threshold = rel_threshold

        # Multi-tenant per-row dose branch (list/tuple or 1D+ tensor)
        is_scalar = isinstance(ctrl.active_dose_s, (int, float)) or (
            isinstance(ctrl.active_dose_s, torch.Tensor) and ctrl.active_dose_s.ndim == 0
        )
        if not is_scalar:
            guard_state.last_e_perp = max_row_ep
            guard_state.last_raw_e_perp = max_raw_ep
            if isinstance(ctrl.active_dose_s, torch.Tensor):
                cur_list = [float(v) for v in ctrl.active_dose_s.reshape(-1).tolist()]
                is_tensor_dose = True
            else:
                cur_list = [float(v) for v in ctrl.active_dose_s]
                is_tensor_dose = False

            n_rows = min(len(cur_list), int(rel_rows.shape[0]))
            any_changed = False
            for r_i in range(n_rows):
                if r_i not in initial_row_doses:
                    initial_row_doses[r_i] = abs(cur_list[r_i])
                prev_r = cur_list[r_i]
                if abs(prev_r) <= 1e-12:
                    continue
                ep_r = float(rel_rows[r_i].item())
                raw_r = float(raw_rows[r_i].item())
                spk_r = float(spike_rows[r_i].item())
                exceeded_r = (ep_r > rel_threshold) or (base_spread > 0.0 and spk_r > spike_threshold)
                if not exceeded_r:
                    continue
                if eff_hard_mult is not None and ep_r > eff_hard_mult * rel_threshold:
                    new_r = 0.0
                    guard_state.exited = True
                else:
                    floor_r = initial_row_doses[r_i] * min_floor_ratio
                    cand_r = abs(prev_r) * attenuation_factor
                    if cand_r <= floor_r and min_floor_ratio == 0.0:
                        new_r = 0.0
                        guard_state.exited = True
                    else:
                        new_r = math.copysign(max(cand_r, floor_r), prev_r)
                if abs(new_r) >= abs(prev_r) - 1e-12 and new_r != 0.0:
                    continue
                cur_list[r_i] = new_r
                any_changed = True
                guard_state.attenuation_count += 1
                guard_state.per_row_attenuations[r_i] = guard_state.per_row_attenuations.get(r_i, 0) + 1
                ev_r = {
                    "layer_idx": l_idx,
                    "row_idx": r_i,
                    "e_perp": ep_r,
                    "raw_e_perp": raw_r,
                    "rel_e_perp": ep_r,
                    "budget": max_budget,
                    "effective_threshold": rel_threshold,
                    "prev_dose_s": prev_r,
                    "attenuated_dose_s": new_r,
                    "exited": abs(new_r) <= 1e-12,
                }
                guard_state.events.append(ev_r)
                ctrl.events.append(ev_r)

            if any_changed:
                if is_tensor_dose:
                    ref_t = ctrl.active_dose_s
                    assert isinstance(ref_t, torch.Tensor)
                    ctrl.active_dose_s = torch.tensor(cur_list, device=ref_t.device, dtype=ref_t.dtype)
                else:
                    ctrl.active_dose_s = cur_list
                guard_state.active_dose_s = list(cur_list)
            return

        # Scalar dose path
        rel_e_perp = max_row_ep if eff_agg == "max" else mean_row_ep
        raw_e_perp = max_raw_ep if eff_agg == "max" else mean_raw_ep
        energy_spike_ratio = float(spike_rows.max().item()) if eff_agg == "max" else float(spike_rows.mean().item())

        guard_state.last_e_perp = rel_e_perp
        guard_state.last_raw_e_perp = raw_e_perp

        exceeded = (rel_e_perp > rel_threshold) or (base_spread > 0.0 and energy_spike_ratio > spike_threshold)
        if exceeded:
            prev = float(ctrl.active_dose_s.item()) if isinstance(ctrl.active_dose_s, torch.Tensor) else float(ctrl.active_dose_s)
            if abs(prev) <= 1e-12:
                return
            if eff_hard_mult is not None and rel_e_perp > eff_hard_mult * rel_threshold:
                new_dose = 0.0
                guard_state.exited = True
            else:
                floor_abs = abs(guard_state.initial_dose_s) * min_floor_ratio
                candidate = prev * attenuation_factor
                new_dose = math.copysign(max(abs(candidate), floor_abs), prev) if (abs(candidate) > 1e-12 or floor_abs > 0.0) else 0.0
                if abs(new_dose) <= 1e-12:
                    new_dose = 0.0
                    guard_state.exited = True
            if abs(new_dose) >= abs(prev) - 1e-12 and new_dose != 0.0:
                return
            ctrl.active_dose_s = new_dose
            guard_state.active_dose_s = new_dose
            guard_state.attenuation_count += 1
            ev = {
                "layer_idx": l_idx,
                "e_perp": rel_e_perp,
                "raw_e_perp": raw_e_perp,
                "rel_e_perp": rel_e_perp,
                "budget": max_budget,
                "effective_threshold": rel_threshold,
                "prev_dose_s": prev,
                "attenuated_dose_s": new_dose,
                "exited": abs(new_dose) <= 1e-12,
            }
            guard_state.events.append(ev)
            ctrl.events.append(ev)
            if emit_warnings:
                msg = (
                    f"[Starbody Guard] Normalized drift rel_E_perp={rel_e_perp:.4e} "
                    f"(raw={raw_e_perp:.4e}) exceeded threshold={rel_threshold:.4e} "
                    f"at layer {l_idx}; attenuating dose 50%: {prev:.5f} -> {new_dose:.5f}"
                )
                logger.warning(msg)
                warnings.warn(msg, RuntimeWarning, stacklevel=2)

    def _post_step(
        l_idx: int,
        x_pre: torch.Tensor,
        x_post: torch.Tensor,
        u_mat: torch.Tensor,
        ctrl: AttachedController,
    ) -> torch.Tensor:
        if not record_causal_metrics and eff_max_causal_ep is None and eff_max_causal_nd is None:
            return x_post
        f64_dev = float64_device(x_pre.device)
        pre_last = x_pre.detach()[:, -1, :] if x_pre.ndim == 3 else x_pre.detach()
        post_last = x_post.detach()[:, -1, :] if x_post.ndim == 3 else x_post.detach()
        if pre_last.ndim == 1:
            pre_last = pre_last.unsqueeze(0)
            post_last = post_last.unsqueeze(0)
        pre_64 = pre_last.to(device=f64_dev, dtype=torch.float64)
        post_64 = post_last.to(device=f64_dev, dtype=torch.float64)
        diff_64 = post_64 - pre_64

        u_64 = u_mat.detach().to(device=f64_dev, dtype=torch.float64)
        diff_perp = diff_64 - (diff_64 @ u_64) @ u_64.T
        n_pre = torch.linalg.norm(pre_64, dim=-1).clamp(min=1e-12)
        n_post = torch.linalg.norm(post_64, dim=-1)
        delta_rel_rows = torch.linalg.norm(diff_64, dim=-1) / n_pre
        ep_causal_rows = torch.sum(diff_perp ** 2, dim=-1).clamp(min=0.0) / torch.clamp(n_pre ** 2, min=1.0)
        nd_causal_rows = torch.abs(n_post - n_pre) / n_pre

        max_ep = float(ep_causal_rows.max().item())
        max_dr = float(delta_rel_rows.max().item())
        max_nd = float(nd_causal_rows.max().item())
        guard_state.causal_e_perp = max(guard_state.causal_e_perp, max_ep)
        guard_state.causal_delta_rel = max(guard_state.causal_delta_rel, max_dr)
        guard_state.causal_norm_drift = max(guard_state.causal_norm_drift, max_nd)

        ep_bad = (
            ep_causal_rows > eff_max_causal_ep
            if eff_max_causal_ep is not None
            else torch.zeros_like(ep_causal_rows, dtype=torch.bool)
        )
        nd_bad = (
            nd_causal_rows > eff_max_causal_nd
            if eff_max_causal_nd is not None
            else torch.zeros_like(nd_causal_rows, dtype=torch.bool)
        )
        bad_rows = ep_bad | nd_bad
        if not bool(torch.any(bad_rows).item()):
            return x_post

        guard_state.causal_rollback_count += 1
        guard_state.exited = True
        guard_state.events.append(
            {
                "layer_idx": l_idx,
                "event": "causal_rollback",
                "causal_e_perp": max_ep,
                "causal_delta_rel": max_dr,
                "causal_norm_drift": max_nd,
            }
        )
        is_scalar = isinstance(ctrl.active_dose_s, (int, float)) or (
            isinstance(ctrl.active_dose_s, torch.Tensor) and ctrl.active_dose_s.ndim == 0
        )
        if is_scalar or x_post.ndim < 2 or bool(torch.all(bad_rows).item()):
            ctrl.active_dose_s = 0.0
            guard_state.active_dose_s = 0.0
            return x_pre

        bad_mask = bad_rows.to(device=x_post.device)
        while bad_mask.ndim < x_post.ndim:
            bad_mask = bad_mask.unsqueeze(-1)
        if isinstance(ctrl.active_dose_s, torch.Tensor):
            d_list = [float(v) for v in ctrl.active_dose_s.reshape(-1).tolist()]
            for i in range(min(len(d_list), int(bad_rows.shape[0]))):
                if bool(bad_rows[i].item()):
                    d_list[i] = 0.0
            ctrl.active_dose_s = torch.tensor(d_list, device=ctrl.active_dose_s.device, dtype=ctrl.active_dose_s.dtype)
            guard_state.active_dose_s = list(d_list)
        elif isinstance(ctrl.active_dose_s, list):
            d_list = [float(v) for v in ctrl.active_dose_s]
            for i in range(min(len(d_list), int(bad_rows.shape[0]))):
                if bool(bad_rows[i].item()):
                    d_list[i] = 0.0
            ctrl.active_dose_s = d_list
            guard_state.active_dose_s = list(d_list)
        return torch.where(bad_mask, x_pre, x_post)

    setattr(_guard_fn, "post_step", _post_step)
    return _guard_fn, guard_state


def compile_prehensive_clora_cartridge(
    output_path: Union[str, Path],
    stack: Any,
    *,
    manifest_extra: Optional[Mapping[str, Any]] = None,
    receipt_dict: Optional[Mapping[str, Any]] = None,
    d_model: Optional[int] = None,
    hook_path: Optional[str] = None,
    s_cert_ceiling: float = 2.0,
    recommended_dose_s: float = 1.0,
    signing_key: Any = None,
    ledger_path: Optional[Union[str, Path]] = None,
    signing_profile: Optional[str] = None,
) -> Path:
    """Compiles a `MultiLayerPrehensiveCLoRAStack` into a signed `.starbody` cartridge (zero pickle)."""
    from dataclasses import asdict

    gate = stack.gate
    gate_cfg_dict = asdict(gate.config)
    layer_indices = sorted(int(li) for li in stack.layer_indices)
    gate_layer_idx = int(stack.gate_layer_idx)
    if any(li <= gate_layer_idx for li in layer_indices):
        raise ValueError(
            f"All layer_indices ({layer_indices}) must be strictly > gate_layer_idx ({gate_layer_idx})."
        )

    eff_d = int(d_model) if d_model is not None else int(gate.u_pos.shape[0])
    tensors: Dict[str, torch.Tensor] = {
        "prehension.u_pos": gate.u_pos.detach().cpu().to(torch.float32).contiguous(),
        "prehension.u_neg": gate.u_neg.detach().cpu().to(torch.float32).contiguous(),
        "prehension.w_pos": gate.w_pos.detach().cpu().to(torch.float32).contiguous(),
    }
    if int(gate.u_drift.shape[1]) > 0:
        tensors["prehension.u_drift"] = gate.u_drift.detach().cpu().to(torch.float32).contiguous()

    layers_meta: Dict[str, Dict[str, Any]] = {}
    for li in layer_indices:
        r_mod = stack.routers[str(li)]
        tensors[f"layer_{li}.lora_a"] = r_mod.lora_a.detach().cpu().to(torch.float32).contiguous()
        tensors[f"layer_{li}.lora_b"] = r_mod.lora_b.detach().cpu().to(torch.float32).contiguous()
        if int(r_mod.u_protect.shape[1]) > 0:
            tensors[f"layer_{li}.u_protect"] = r_mod.u_protect.detach().cpu().to(torch.float32).contiguous()
        layers_meta[str(li)] = {
            "scale": float(r_mod.scale),
            "max_rel_delta": float(r_mod.max_rel_delta),
            "preserve_norm": bool(r_mod.preserve_norm),
        }

    manifest: Dict[str, Any] = dict(manifest_extra or {})
    manifest["actuator_kind"] = "c_lora_prehensive"
    manifest["d_model"] = eff_d
    if hook_path is not None:
        manifest["hook_path"] = str(hook_path)
    manifest["layer_indices"] = layer_indices
    manifest["s_cert_ceiling"] = float(s_cert_ceiling)
    manifest["recommended_dose_s"] = float(recommended_dose_s)
    manifest["c_lora_spec"] = {
        "gate_layer_idx": gate_layer_idx,
        "layer_indices": layer_indices,
        "gate_config": gate_cfg_dict,
        "layers": layers_meta,
    }
    _validate_prehensive_clora_geometry(tensors, manifest)

    receipt = dict(receipt_dict or {"actuator_kind": "c_lora_prehensive", "gate_layer_idx": gate_layer_idx, "layer_indices": layer_indices})
    return compile_cartridge(
        output_path=output_path,
        manifest_dict=manifest,
        tensors_dict=tensors,
        receipt_dict=receipt,
        signing_key=signing_key,
        ledger_path=ledger_path,
        signing_profile=signing_profile,
    )


def build_prehensive_clora_stack_from_cartridge(
    verified: VerifiedCartridge,
    *,
    device: Optional[torch.device] = None,
) -> Any:
    """Reconstructs a `MultiLayerPrehensiveCLoRAStack` from a verified `c_lora_prehensive` cartridge."""
    from starbody.prehension import (
        MultiLayerPrehensiveCLoRAStack,
        PrehensiveCLoRARouter,
        PrehensiveGateConfig,
        SignedPrehensionGate,
    )

    if not _is_prehensive_clora_bundle(verified.tensors, verified.manifest):
        raise StarbodyIntegrityError("Cartridge is not a `c_lora_prehensive` bundle.")
    _validate_prehensive_clora_geometry(verified.tensors, verified.manifest)

    spec = verified.manifest["c_lora_spec"]
    g_cfg_raw = dict(spec.get("gate_config") or {})
    gate_cfg = PrehensiveGateConfig(**g_cfg_raw)
    target_dev = device or torch.device("cpu")

    u_pos = verified.tensors["prehension.u_pos"].to(device=target_dev, dtype=torch.float64)
    u_neg = verified.tensors["prehension.u_neg"].to(device=target_dev, dtype=torch.float64)
    u_drift_t = verified.tensors.get("prehension.u_drift")
    u_drift = (
        u_drift_t.to(device=target_dev, dtype=torch.float64)
        if (u_drift_t is not None and int(u_drift_t.shape[1]) > 0)
        else None
    )
    w_pos_t = verified.tensors.get("prehension.w_pos")
    w_pos = w_pos_t.to(device=target_dev, dtype=torch.float64) if w_pos_t is not None else None

    gate = SignedPrehensionGate(u_pos, u_neg, u_drift=u_drift, w_pos=w_pos, config=gate_cfg)
    layers_meta = spec.get("layers") or {}
    routers: Dict[int, PrehensiveCLoRARouter] = {}
    for li in spec["layer_indices"]:
        li_int = int(li)
        la = verified.tensors[f"layer_{li_int}.lora_a"].to(device=target_dev, dtype=torch.float32)
        lb = verified.tensors[f"layer_{li_int}.lora_b"].to(device=target_dev, dtype=torch.float32)
        up_t = verified.tensors.get(f"layer_{li_int}.u_protect")
        up = (
            up_t.to(device=target_dev, dtype=torch.float64)
            if (up_t is not None and int(up_t.shape[1]) > 0)
            else None
        )
        l_meta = layers_meta.get(str(li_int)) or {}
        routers[li_int] = PrehensiveCLoRARouter(
            lb,
            la,
            gate,
            u_protect=up,
            scale=float(l_meta.get("scale", 1.0)),
            max_rel_delta=float(l_meta.get("max_rel_delta", 0.15)),
            preserve_norm=bool(l_meta.get("preserve_norm", False)),
            config=gate_cfg,
        )
    return MultiLayerPrehensiveCLoRAStack(gate, int(spec["gate_layer_idx"]), routers)


class AttachedPrehensiveController:
    """`AttachedController`-compatible handle returned by `PrehensiveCLoRAKnob.attach()`."""

    def __init__(self, stack: Any, dose_s: Any) -> None:
        self.stack = stack
        self.active_dose_s: Any = list(dose_s) if isinstance(dose_s, (list, tuple)) else dose_s
        self.events: List[Dict[str, Any]] = []

    @property
    def last_gate_stats(self) -> Dict[str, Any]:
        return dict(getattr(self.stack, "last_gate_stats", {}))


class PrehensiveCLoRAKnob:
    """Runtime knob mounting a verified `MultiLayerPrehensiveCLoRAStack` with abort & causal metrics."""

    def __init__(
        self,
        stack: Any,
        *,
        guard_state: Optional[GuardRuntimeState] = None,
        guard_fn: Optional[Any] = None,
        abort_event: Optional[threading.Event] = None,
        layer_path: Optional[str] = None,
    ) -> None:
        self.stack = stack
        self.guard_state = guard_state
        self.guard_fn = guard_fn
        self.abort_event = abort_event
        self.layer_path = layer_path

    @contextlib.contextmanager
    def attach(
        self,
        adapter_or_model: Any,
        dose_s: Union[float, Sequence[float], torch.Tensor] = 1.0,
        position_mode: str = "all",
    ) -> Iterator[AttachedPrehensiveController]:
        _ = position_mode
        from starbody.prehension import _resolve_decoder_blocks, _resolve_mlp_down_proj_block

        model = adapter_or_model.model if isinstance(adapter_or_model, HuggingFaceAdapter) else adapter_or_model
        eff_layer_path = self.layer_path
        if eff_layer_path is None and isinstance(adapter_or_model, HuggingFaceAdapter):
            eff_layer_path = adapter_or_model.hook_path_prefix()

        ctrl = AttachedPrehensiveController(self.stack, dose_s)

        def _is_zero_dose(val: Any) -> bool:
            if isinstance(val, torch.Tensor):
                return bool(torch.all(val == 0.0).item())
            if isinstance(val, (list, tuple)):
                return all(abs(float(x)) <= 0.0 for x in val)
            return float(val) == 0.0

        if _is_zero_dose(dose_s) or (self.abort_event is not None and self.abort_event.is_set()):
            ctrl.active_dose_s = 0.0
            self.stack.last_gate_stats = {"gate_g": [], "zero_exit": True}
            yield ctrl
            return

        blocks = _resolve_decoder_blocks(model, layer_path=eff_layer_path)
        n_blocks = len(blocks)
        if self.stack.gate_layer_idx >= n_blocks or any(li >= n_blocks for li in self.stack.layer_indices):
            raise ValueError(
                f"Layer index out of range for model with {n_blocks} blocks: "
                f"gate={self.stack.gate_layer_idx}, targets={self.stack.layer_indices}."
            )

        cached: Dict[str, Any] = {"g": None, "mask": None}
        handles: List[Any] = []

        def _capture_mask(_mod: Any, _args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> None:
            from starbody.prehension import _current_token_mask
            cached["mask"] = _current_token_mask(_args, kwargs)

        def _gate_hook(_mod: Any, _inp: Any, out: Any) -> None:
            if self.abort_event is not None and self.abort_event.is_set():
                ctrl.active_dose_s = 0.0
                cached["g"] = None
                self.stack.last_gate_stats = {"gate_g": [], "zero_exit": True, "aborted": True}
                return
            if _is_zero_dose(ctrl.active_dose_s):
                cached["g"] = None
                self.stack.last_gate_stats = {"gate_g": [], "zero_exit": True}
                return
            hs = out[0] if isinstance(out, tuple) else out
            g_row, g_stats = self.stack.gate.compute_gate(hs, token_mask=cached["mask"])
            cached["g"] = g_row
            self.stack.last_gate_stats = g_stats

        def _make_down_hook(li: int, router_mod: Any):
            def _down_hook(_mod: Any, inp: Any, out: Any) -> Any:
                if self.abort_event is not None and self.abort_event.is_set():
                    ctrl.active_dose_s = 0.0
                    if self.guard_state is not None:
                        self.guard_state.active_dose_s = 0.0
                        self.guard_state.exited = True
                    return out
                g_cur = cached["g"]
                if g_cur is None or _is_zero_dose(ctrl.active_dose_s):
                    return out
                h_in = inp[0]
                h_out = out
                squeezed_2d = False
                if h_in.ndim == 2 and h_out.ndim == 2:
                    h_in = h_in.unsqueeze(1)
                    h_out = h_out.unsqueeze(1)
                    squeezed_2d = True
                raw_d = ctrl.active_dose_s
                if isinstance(raw_d, (list, tuple)):
                    dose_arg: Union[float, torch.Tensor] = torch.tensor(
                        [float(x) for x in raw_d], device=h_out.device, dtype=torch.float64
                    )
                elif isinstance(raw_d, torch.Tensor):
                    dose_arg = raw_d.to(device=h_out.device, dtype=torch.float64)
                else:
                    dose_arg = float(raw_d)

                h_mod, _ = router_mod(
                    h_in,
                    h_out,
                    dose_s=dose_arg,
                    gate_override=g_cur,
                    token_mask=cached["mask"],
                )
                if self.guard_state is not None:
                    f64_dev = float64_device(h_out.device)
                    pre_last = h_out.detach()[:, -1, :].to(device=f64_dev, dtype=torch.float64)
                    post_last = h_mod.detach()[:, -1, :].to(device=f64_dev, dtype=torch.float64)
                    diff_64 = post_last - pre_last
                    n_pre = torch.linalg.norm(pre_last, dim=-1).clamp(min=1e-12)
                    max_dr = float((torch.linalg.norm(diff_64, dim=-1) / n_pre).max().item())
                    up = router_mod.u_protect
                    if int(up.shape[1]) > 0:
                        u_p64 = up.detach().to(device=f64_dev, dtype=torch.float64)
                        proj = (diff_64 @ u_p64) @ u_p64.T
                        max_ep = float((torch.sum(proj ** 2, dim=-1).clamp(min=0.0) / torch.clamp(n_pre ** 2, min=1.0)).max().item())
                    else:
                        max_ep = float((torch.sum(diff_64 ** 2, dim=-1).clamp(min=0.0) / torch.clamp(n_pre ** 2, min=1.0)).max().item())
                    self.guard_state.causal_delta_rel = max(self.guard_state.causal_delta_rel, max_dr)
                    self.guard_state.causal_e_perp = max(self.guard_state.causal_e_perp, max_ep)
                    self.guard_state.last_e_perp = max(self.guard_state.last_e_perp, max_ep)
                return h_mod.squeeze(1) if squeezed_2d else h_mod

            return _down_hook

        try:
            handles.append(model.register_forward_pre_hook(_capture_mask, with_kwargs=True))
            handles.append(blocks[self.stack.gate_layer_idx].register_forward_hook(_gate_hook))
            for li in self.stack.layer_indices:
                down_mod = _resolve_mlp_down_proj_block(blocks[li])
                handles.append(down_mod.register_forward_hook(_make_down_hook(li, self.stack.routers[str(li)])))
            yield ctrl
        finally:
            for h in handles:
                h.remove()


def apply_cartridge(
    model: torch.nn.Module,
    cartridge_path: Union[str, Path],
    dose_s: Optional[float] = None,
    guard: bool = True,
    verify_signature: bool = False,
    public_key: Any = None,
    policy: Optional[str] = None,
    trust_store: Any = None,
    trust_store_root_key: Any = None,
) -> AttachedCartridgeHandle:
    """
    Verifies and attaches a `.starbody` cartridge directly onto `model`, attaching
    `model.starbody_detach()` and live orthogonal drift attenuation (`guard=True`).
    """
    verified = verify_cartridge(
        cartridge_path,
        public_key=public_key,
        require_signature=verify_signature,
        policy=policy,
        trust_store=trust_store,
        trust_store_root_key=trust_store_root_key,
    )
    logger.info("[Starbody Verify] %s", verified.format_receipt_line())
    adapter = HuggingFaceAdapter(model)

    expected_d_model = verified.manifest.get("d_model")
    if expected_d_model is not None and int(expected_d_model) != adapter.d_model:
        raise StarbodyIntegrityError(
            f"Model d_model mismatch: cartridge expects {expected_d_model}, model has {adapter.d_model}"
        )

    expected_hook = verified.manifest.get("hook_path")
    if expected_hook is not None and str(expected_hook) != adapter.hook_path_prefix():
        raise StarbodyIntegrityError(
            f"Hook path mismatch: cartridge expects '{expected_hook}', model uses '{adapter.hook_path_prefix()}'"
        )

    ceiling = float(verified.manifest.get("s_cert_ceiling", 10.0))
    default_dose = float(verified.manifest.get("recommended_dose_s", min(0.1, ceiling)))
    chosen_dose = default_dose if dose_s is None else float(dose_s)
    chosen_dose = max(-ceiling, min(ceiling, chosen_dose))

    if hasattr(model, "starbody_detach") and callable(getattr(model, "starbody_detach")):
        try:
            model.starbody_detach()
        except Exception:
            pass

    if _is_prehensive_clora_bundle(verified.tensors, verified.manifest):
        stack = build_prehensive_clora_stack_from_cartridge(verified, device=adapter.device)
        guard_state: Optional[GuardRuntimeState] = None
        if guard:
            guard_policy = verified.manifest.get("guard_policy") or {}
            guard_state = GuardRuntimeState(
                max_e_perp_budget=float(guard_policy.get("max_e_perp_budget", 0.02)),
                initial_dose_s=float(chosen_dose),
                active_dose_s=float(chosen_dose),
                normalization="u_protect_nullspace",
            )
        knob: Any = PrehensiveCLoRAKnob(stack, guard_state=guard_state, layer_path=adapter.hook_path_prefix())
        cm = knob.attach(adapter, dose_s=chosen_dose)
        ctrl = cm.__enter__()
        handle = AttachedCartridgeHandle(model=model, verified=verified, ctx_manager=cm, ctrl=ctrl, guard_state=guard_state)
        setattr(model, "starbody_detach", handle.detach)
        setattr(model, "_starbody_guard_state", guard_state)
        return handle

    u_raw, a_raw, base_raw = _extract_layer_tensors_from_dict(verified.tensors)
    u_by_layer = {idx: t.to(device=adapter.device, dtype=torch.float32) for idx, t in u_raw.items()}
    a_by_layer = {idx: t.to(device=adapter.device, dtype=torch.float32) for idx, t in a_raw.items()}
    baselines_64: Dict[int, torch.Tensor] = {
        idx: to_float64_safe(t, target_dev=adapter.device) for idx, t in base_raw.items()
    }

    guard_fn: Optional[Callable[[int, torch.Tensor, torch.Tensor, AttachedController], None]] = None
    guard_state = None
    if guard:
        guard_fn, guard_state = build_normalized_guard_fn(verified, baselines_64, chosen_dose, emit_warnings=True)

    spec_dict = verified.manifest.get("controller_spec")
    if isinstance(spec_dict, dict):
        from starbody.controllers import ControllerPipelineKnob, ControllerSpec

        spec = ControllerSpec.from_dict(spec_dict)
        knob = ControllerPipelineKnob(
            u_parallel_by_layer=u_by_layer,
            a_skew_by_layer=a_by_layer,
            spec=spec,
            aux_tensors=verified.tensors,
            guard_fn=guard_fn,
        )
    else:
        knob = GeodesicSOKKnob(
            u_parallel_by_layer=u_by_layer,
            a_skew_by_layer=a_by_layer,
            guard_fn=guard_fn,
            normalize_by_layers=bool(verified.manifest.get("normalize_by_layers", False)),
        )
    cm = knob.attach(adapter, dose_s=chosen_dose)
    ctrl = cm.__enter__()
    handle = AttachedCartridgeHandle(model=model, verified=verified, ctx_manager=cm, ctrl=ctrl, guard_state=guard_state)
    setattr(model, "starbody_detach", handle.detach)
    setattr(model, "_starbody_guard_state", guard_state)
    return handle


@contextlib.contextmanager
def cartridge_context(
    model: torch.nn.Module,
    cartridge_path: Union[str, Path],
    dose_s: Optional[float] = None,
    guard: bool = True,
    verify_signature: bool = False,
    public_key: Any = None,
    policy: Optional[str] = None,
    trust_store: Any = None,
) -> Iterator[AttachedCartridgeHandle]:
    """Context manager wrapping `apply_cartridge` with guaranteed `try...finally` detach."""
    handle = apply_cartridge(
        model,
        cartridge_path,
        dose_s=dose_s,
        guard=guard,
        verify_signature=verify_signature,
        public_key=public_key,
        policy=policy,
        trust_store=trust_store,
    )
    try:
        yield handle
    finally:
        handle.detach()
