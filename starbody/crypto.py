"""
Crypto-Agile PQC Layer for `.starbody` v2.0.0 Cartridges & Hash-Chained Ledgers.

Implements:
  - NIST FIPS 204 ML-DSA-87 (CNSA 2.0 default: 2,592 B pub / 4,627 B sig)
  - NIST FIPS 204 ML-DSA-65 (Category 3: 1,952 B pub / 3,309 B sig)
  - RFC 8032 Ed25519 classical / hybrid component (32 B pub / 64 B sig)
  - Dual-signing `hybrid-ed25519-ml-dsa-87` mode bound to mode-specific contexts
  - Runtime OpenSSL 4.0+ / pyca/cryptography probe + pure-Python `mldsa-py` verify fallback
  - Strictly 32-byte seed-only ML-DSA private key serialization
  - Strict JSON canonical serialization (`allow_nan=False`) signed as raw UTF-8 bytes
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import hmac
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple, Union


class StarbodyIntegrityError(RuntimeError):
    """Raised fail-closed whenever a `.starbody` bundle or ledger fails integrity checks."""


class StarbodySignatureError(StarbodyIntegrityError):
    """Normalized fail-closed error for all signature, key-id, and signature-format failures."""


class StarbodyKeyRevokedError(StarbodySignatureError):
    """Raised fail-closed when a cartridge or ledger is signed by a revoked key in a trust store."""


class StarbodyPolicyError(StarbodyIntegrityError):
    """Raised fail-closed when signing policy, profile, context, or format version mismatches."""


class StarbodyCryptoBackendError(RuntimeError):
    """Raised when PQC signing or verification is requested without an available backend."""


ALG_SPECS: Dict[str, Dict[str, Any]] = {
    "ml-dsa-87": {
        "seed_bytes": 32,
        "pub_bytes": 2592,
        "sig_bytes": 4627,
        "spki_prefix": bytes.fromhex("30820a32300b060960864801650304031303820a2100"),
    },
    "ml-dsa-65": {
        "seed_bytes": 32,
        "pub_bytes": 1952,
        "sig_bytes": 3309,
        "spki_prefix": bytes.fromhex("308207b2300b0609608648016503040312038207a100"),
    },
    "ed25519": {
        "seed_bytes": 32,
        "pub_bytes": 32,
        "sig_bytes": 64,
        "spki_prefix": None,
    },
}

SIGNING_PROFILES: Dict[str, Dict[str, Any]] = {
    "cnsa-2.0": {
        "context": b"starbody.cartridge.v2.ml-dsa-87",
        "required_algs": ("ml-dsa-87",),
    },
    "pqc-cat3": {
        "context": b"starbody.cartridge.v2.ml-dsa-65",
        "required_algs": ("ml-dsa-65",),
    },
    "hybrid-cnsa-2.0": {
        "context": b"starbody.cartridge.v2.hybrid-ed25519-ml-dsa-87",
        "required_algs": ("ml-dsa-87", "ed25519"),
    },
    "ed25519-v2": {
        "context": b"starbody.cartridge.v2.ed25519",
        "required_algs": ("ed25519",),
    },
}

DEFAULT_PQC_PROFILE = "cnsa-2.0"
DEFAULT_HYBRID_PROFILE = "hybrid-cnsa-2.0"
LEDGER_CHECKPOINT_CONTEXT = b"starbody.ledger.v2.ml-dsa-87"
TRUST_STORE_CONTEXTS: Dict[str, bytes] = {
    "ml-dsa-87": b"starbody.trust_store.v1.ml-dsa-87",
    "ml-dsa-65": b"starbody.trust_store.v1.ml-dsa-65",
    "ed25519": b"starbody.trust_store.v1.ed25519",
}
_MAX_MLDSA_PLAIN_PEM_BYTES = 256
_MAX_MLDSA_ENC_PEM_BYTES = 640

# Test / simulation switches: allow testing mldsa-py verify fallback or missing backend cleanly
_FORCE_DISABLE_CRYPTOGRAPHY_MLDSA: bool = False
_FORCE_DISABLE_MLDSA_PY: bool = False
_PROBE_CACHE: Optional[Tuple[Tuple[bool, bool], Dict[str, Any]]] = None


def probe_pqc_backend(force_refresh: bool = False) -> Dict[str, Any]:
    """
    Probes ML-DSA capability at runtime (attempting actual keygen) rather than
    checking `cryptography.__version__`, since older OpenSSL builds lack ML-DSA.
    """
    global _PROBE_CACHE
    toggles = (bool(_FORCE_DISABLE_CRYPTOGRAPHY_MLDSA), bool(_FORCE_DISABLE_MLDSA_PY))
    if not force_refresh and _PROBE_CACHE is not None and _PROBE_CACHE[0] == toggles:
        return dict(_PROBE_CACHE[1])

    result: Dict[str, Any] = {
        "backend": "none",
        "can_sign": False,
        "can_verify": False,
        "algorithms": ["ed25519"],
    }

    if not _FORCE_DISABLE_CRYPTOGRAPHY_MLDSA:
        try:
            from cryptography.hazmat.primitives.asymmetric import mldsa as _cmldsa

            _test_k = _cmldsa.MLDSA87PrivateKey.generate()
            if len(_test_k.public_key().public_bytes_raw()) == ALG_SPECS["ml-dsa-87"]["pub_bytes"]:
                result = {
                    "backend": "cryptography",
                    "can_sign": True,
                    "can_verify": True,
                    "algorithms": ["ml-dsa-87", "ml-dsa-65", "ed25519"],
                }
                _PROBE_CACHE = (toggles, result)
                return dict(result)
        except Exception:
            pass

    if not _FORCE_DISABLE_MLDSA_PY:
        try:
            import mldsa as _pmldsa  # type: ignore[import-not-found]

            if hasattr(_pmldsa, "VerificationKey") and hasattr(_pmldsa, "ParameterSet"):
                result = {
                    "backend": "mldsa-py",
                    "can_sign": False,
                    "can_verify": True,
                    "algorithms": ["ml-dsa-87", "ml-dsa-65", "ed25519"],
                }
                _PROBE_CACHE = (toggles, result)
                return dict(result)
        except Exception:
            pass

    _PROBE_CACHE = (toggles, result)
    return dict(result)


def compute_digests(data: bytes) -> Dict[str, str]:
    """Computes SHA-384 (primary CNSA 2.0) and SHA-256 hex digests for raw bytes."""
    return {
        "sha384": hashlib.sha384(data).hexdigest(),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def strict_json_bytes(obj: Any) -> bytes:
    """
    Deterministic compact ASCII JSON serializer with `allow_nan=False`.
    Signature computations sign these exact bytes without ever re-serializing.
    """
    try:
        return json.dumps(
            obj,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise StarbodyIntegrityError(f"Non-canonical or non-finite JSON value rejected: {exc}") from exc


def _reject_json_constant(token: str) -> Any:
    raise StarbodyIntegrityError(f"Forbidden non-finite JSON constant '{token}' rejected.")


def strict_json_loads(raw: Union[bytes, str]) -> Any:
    """Strict UTF-8 JSON parser rejecting `NaN`, `Infinity`, and `-Infinity`."""
    try:
        text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else str(raw)
        return json.loads(text, parse_constant=_reject_json_constant)
    except StarbodyIntegrityError:
        raise
    except Exception as exc:
        raise StarbodyIntegrityError(f"Corrupt JSON payload: {exc}") from exc


def normalize_alg_name(alg: str) -> str:
    clean = str(alg).strip().lower().replace("_", "-")
    aliases = {
        "mldsa87": "ml-dsa-87",
        "ml-dsa-87": "ml-dsa-87",
        "mldsa65": "ml-dsa-65",
        "ml-dsa-65": "ml-dsa-65",
        "ed25519": "ed25519",
        "hybrid-ed25519-ml-dsa-87": "hybrid-ed25519-ml-dsa-87",
        "hybrid-mldsa87-ed25519": "hybrid-ed25519-ml-dsa-87",
        "hybrid": "hybrid-ed25519-ml-dsa-87",
    }
    if clean not in aliases:
        raise ValueError(f"Unsupported cryptographic algorithm '{alg}'.")
    return aliases[clean]


def _write_secret_bytes(target: Path, data: bytes) -> None:
    """Atomically writes private key bytes with restrictive `0o600` owner-only permissions."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    fd = os.open(str(tmp), flags, 0o600)
    try:
        try:
            os.fchmod(fd, 0o600)  # type: ignore[attr-defined]
        except Exception:
            pass
        os.write(fd, data)
        os.fsync(fd)
    finally:
        os.close(fd)
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    os.replace(tmp, target)
    try:
        os.chmod(target, 0o600)
    except OSError:
        pass


def _normalize_passphrase(passphrase: Optional[Union[str, bytes]]) -> Optional[bytes]:
    if passphrase is None:
        return None
    pwd = passphrase.encode("utf-8") if isinstance(passphrase, str) else bytes(passphrase)
    if not pwd:
        raise ValueError("Passphrase cannot be empty.")
    return pwd


def _validate_context(context: Union[bytes, bytearray], *, alg: str) -> bytes:
    if not isinstance(context, (bytes, bytearray)) or not context:
        raise ValueError("Signature context must be non-empty bytes.")
    ctx = bytes(context)
    if len(ctx) > 255:
        raise StarbodyPolicyError(f"Signature context exceeds 255 bytes (got {len(ctx)}).")
    if normalize_alg_name(alg) == "ed25519" and b"\x00" in ctx:
        raise StarbodyPolicyError("Ed25519 domain-separation context must not contain NUL bytes.")
    return ctx


def compute_key_fingerprint(alg: str, raw_public_key_bytes: bytes) -> str:
    """Full 384-bit (96 hex char) SHA-384 fingerprint of `alg + ':' + raw_public_key_bytes`."""
    norm_alg = normalize_alg_name(alg)
    if norm_alg not in ALG_SPECS:
        raise ValueError(f"compute_key_fingerprint requires a single key algorithm, got '{alg}'.")
    expected_len = int(ALG_SPECS[norm_alg]["pub_bytes"])
    if not isinstance(raw_public_key_bytes, (bytes, bytearray)) or len(raw_public_key_bytes) != expected_len:
        actual = len(raw_public_key_bytes) if isinstance(raw_public_key_bytes, (bytes, bytearray)) else -1
        raise StarbodySignatureError(
            f"Invalid raw public key length for {norm_alg}: expected {expected_len} bytes, got {actual}."
        )
    raw = bytes(raw_public_key_bytes)
    return hashlib.sha384(norm_alg.encode("ascii") + b":" + raw).hexdigest()


def compute_key_id(alg: str, raw_public_key_bytes: bytes) -> str:
    """Deterministic key ID: first 16 hex chars of SHA-384(alg.encode('ascii') + b':' + raw_pub)."""
    return compute_key_fingerprint(alg, raw_public_key_bytes)[:16]


@dataclass(frozen=True)
class LoadedPublicKey:
    alg: str
    raw_bytes: bytes
    key_id: str
    native_pub: Any = field(default=None, repr=False, compare=False)

    @property
    def fingerprint_sha384(self) -> str:
        return compute_key_fingerprint(self.alg, self.raw_bytes)


@dataclass
class StarbodyKeypair:
    alg: str
    key_id: str
    public_bytes: bytes
    _seed_bytes: bytes = field(repr=False)
    native_priv: Any = field(default=None, repr=False)
    native_pub: Any = field(default=None, repr=False)

    @property
    def fingerprint_sha384(self) -> str:
        return compute_key_fingerprint(self.alg, self.public_bytes)

    @property
    def public_key(self) -> LoadedPublicKey:
        return LoadedPublicKey(
            alg=self.alg,
            raw_bytes=self.public_bytes,
            key_id=self.key_id,
            native_pub=self.native_pub,
        )

    def public_bytes_raw(self) -> bytes:
        return self.public_bytes

    def seed_bytes_raw(self) -> bytes:
        return self._seed_bytes

    def __repr__(self) -> str:
        return (
            f"StarbodyKeypair(alg={self.alg!r}, key_id={self.key_id!r}, "
            f"pub_bytes={len(self.public_bytes)}, seed=<REDACTED>)"
        )


@dataclass
class HybridKeypair:
    ml_dsa_87: StarbodyKeypair
    ed25519: StarbodyKeypair
    profile: str = DEFAULT_HYBRID_PROFILE

    @property
    def key_ids(self) -> Dict[str, str]:
        return {
            "ml-dsa-87": self.ml_dsa_87.key_id,
            "ed25519": self.ed25519.key_id,
        }

    def public_key_map(self) -> Dict[str, LoadedPublicKey]:
        return {
            "ml-dsa-87": self.ml_dsa_87.public_key,
            "ed25519": self.ed25519.public_key,
        }

    def to_public_keyset_dict(self) -> Dict[str, Any]:
        return {
            "format": "starbody.public_keyset.v2",
            "profile": self.profile,
            "keys": {
                alg: {
                    "alg": pk.alg,
                    "key_id": pk.key_id,
                    "public_key_b64": base64.b64encode(pk.raw_bytes).decode("ascii"),
                }
                for alg, pk in self.public_key_map().items()
            },
        }

    def __repr__(self) -> str:
        return (
            f"HybridKeypair(profile={self.profile!r}, "
            f"ml_dsa_87_key_id={self.ml_dsa_87.key_id!r}, "
            f"ed25519_key_id={self.ed25519.key_id!r}, seeds=<REDACTED>)"
        )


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
            "Ed25519 requires the `cryptography` package (`pip install cryptography`)."
        ) from exc


def _require_mldsa_native(for_signing: bool = False) -> Tuple[Any, Any]:
    probe = probe_pqc_backend()
    if probe["backend"] != "cryptography":
        action = "signing" if for_signing else "key loading/verification"
        raise StarbodyCryptoBackendError(
            f"ML-DSA {action} requires `cryptography>=50.0.0` (OpenSSL 4.0+); "
            f"detected runtime backend={probe['backend']}."
        )
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import mldsa as _cmldsa

    return serialization, _cmldsa


def generate_keypair(alg: str = "ml-dsa-87") -> Union[StarbodyKeypair, HybridKeypair]:
    """Generates a single (`ml-dsa-87`, `ml-dsa-65`, `ed25519`) or hybrid keypair."""
    norm = normalize_alg_name(alg)
    if norm == "hybrid-ed25519-ml-dsa-87":
        return generate_hybrid_keypair()

    if norm == "ed25519":
        _, Ed25519PrivateKey, _ = _import_ed25519()
        priv = Ed25519PrivateKey.generate()
        pub = priv.public_key()
        seed = priv.private_bytes_raw()
        pub_raw = pub.public_bytes_raw()
        return StarbodyKeypair(
            alg="ed25519",
            key_id=compute_key_id("ed25519", pub_raw),
            public_bytes=pub_raw,
            _seed_bytes=seed,
            native_priv=priv,
            native_pub=pub,
        )

    _, cmldsa = _require_mldsa_native(for_signing=True)
    cls = cmldsa.MLDSA87PrivateKey if norm == "ml-dsa-87" else cmldsa.MLDSA65PrivateKey
    priv = cls.generate()
    pub = priv.public_key()
    seed = priv.private_bytes_raw()
    if len(seed) != 32:
        raise StarbodyCryptoBackendError(f"Expected 32-byte ML-DSA seed, got {len(seed)} bytes.")
    pub_raw = pub.public_bytes_raw()
    return StarbodyKeypair(
        alg=norm,
        key_id=compute_key_id(norm, pub_raw),
        public_bytes=pub_raw,
        _seed_bytes=seed,
        native_priv=priv,
        native_pub=pub,
    )


def generate_hybrid_keypair() -> HybridKeypair:
    """Generates paired `ml-dsa-87` + `ed25519` keys for `hybrid-cnsa-2.0` dual signing."""
    pq = generate_keypair("ml-dsa-87")
    cl = generate_keypair("ed25519")
    assert isinstance(pq, StarbodyKeypair) and isinstance(cl, StarbodyKeypair)
    return HybridKeypair(ml_dsa_87=pq, ed25519=cl)


def _native_priv_to_keypair(priv: Any) -> StarbodyKeypair:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    if isinstance(priv, Ed25519PrivateKey):
        pub_raw = priv.public_key().public_bytes_raw()
        return StarbodyKeypair(
            alg="ed25519",
            key_id=compute_key_id("ed25519", pub_raw),
            public_bytes=pub_raw,
            _seed_bytes=priv.private_bytes_raw(),
            native_priv=priv,
            native_pub=priv.public_key(),
        )
    if not _FORCE_DISABLE_CRYPTOGRAPHY_MLDSA:
        try:
            from cryptography.hazmat.primitives.asymmetric import mldsa as _cmldsa

            if isinstance(priv, _cmldsa.MLDSA87PrivateKey):
                alg = "ml-dsa-87"
            elif isinstance(priv, _cmldsa.MLDSA65PrivateKey):
                alg = "ml-dsa-65"
            else:
                alg = ""
            if alg:
                pub_raw = priv.public_key().public_bytes_raw()
                seed = priv.private_bytes_raw()
                if len(seed) != 32:
                    raise StarbodyCryptoBackendError(f"Non-seed ML-DSA key length {len(seed)} rejected.")
                return StarbodyKeypair(
                    alg=alg,
                    key_id=compute_key_id(alg, pub_raw),
                    public_bytes=pub_raw,
                    _seed_bytes=seed,
                    native_priv=priv,
                    native_pub=priv.public_key(),
                )
        except ImportError:
            pass
    raise TypeError(f"Unsupported private key object: {type(priv).__name__}")


def _native_pub_to_loaded(pub: Any) -> LoadedPublicKey:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    if isinstance(pub, Ed25519PublicKey):
        raw = pub.public_bytes_raw()
        return LoadedPublicKey(alg="ed25519", raw_bytes=raw, key_id=compute_key_id("ed25519", raw), native_pub=pub)
    if not _FORCE_DISABLE_CRYPTOGRAPHY_MLDSA:
        try:
            from cryptography.hazmat.primitives.asymmetric import mldsa as _cmldsa

            if isinstance(pub, _cmldsa.MLDSA87PublicKey):
                alg = "ml-dsa-87"
            elif isinstance(pub, _cmldsa.MLDSA65PublicKey):
                alg = "ml-dsa-65"
            else:
                alg = ""
            if alg:
                raw = pub.public_bytes_raw()
                return LoadedPublicKey(alg=alg, raw_bytes=raw, key_id=compute_key_id(alg, raw), native_pub=pub)
        except ImportError:
            pass
    raise TypeError(f"Unsupported public key object: {type(pub).__name__}")


def save_private_key(
    key: Union[StarbodyKeypair, HybridKeypair, Any],
    path: Union[str, Path],
    *,
    raw_seed: bool = False,
    passphrase: Optional[Union[str, bytes]] = None,
) -> Union[Path, Dict[str, Path]]:
    """
    Serializes private key material strictly using 32-byte seed-only format
    (raw 32-byte `.seed` file or compact seed-only PKCS#8 PEM, optionally encrypted
    via PBES2/BestAvailableEncryption) with owner-only `0o600` file permissions.
    """
    pwd_bytes = _normalize_passphrase(passphrase)
    if raw_seed and pwd_bytes is not None:
        raise ValueError("Cannot encrypt raw `.seed` output; set `raw_seed=False` when providing `passphrase`.")

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(key, HybridKeypair):
        stem = target.with_suffix("")
        ext = ".seed" if raw_seed else ".pem"
        p_pq = save_private_key(
            key.ml_dsa_87, stem.parent / f"{stem.name}_mldsa87{ext}", raw_seed=raw_seed, passphrase=pwd_bytes
        )
        p_cl = save_private_key(
            key.ed25519, stem.parent / f"{stem.name}_ed25519{ext}", raw_seed=raw_seed, passphrase=pwd_bytes
        )
        assert isinstance(p_pq, Path) and isinstance(p_cl, Path)
        return {"ml-dsa-87": p_pq, "ed25519": p_cl}

    kp = key if isinstance(key, StarbodyKeypair) else _native_priv_to_keypair(key)
    if len(kp._seed_bytes) != 32:
        raise StarbodyIntegrityError(f"Private key seed must be exactly 32 bytes, got {len(kp._seed_bytes)}.")

    if raw_seed:
        _write_secret_bytes(target, kp._seed_bytes)
        return target

    from cryptography.hazmat.primitives import serialization

    enc_alg = (
        serialization.BestAvailableEncryption(pwd_bytes)
        if pwd_bytes is not None
        else serialization.NoEncryption()
    )
    pem = kp.native_priv.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=enc_alg,
    )
    max_len = _MAX_MLDSA_ENC_PEM_BYTES if pwd_bytes is not None else _MAX_MLDSA_PLAIN_PEM_BYTES
    if kp.alg.startswith("ml-dsa") and len(pem) >= max_len:
        raise StarbodyIntegrityError(
            f"Refusing non-seed-only ML-DSA private PEM ({len(pem)} bytes >= {max_len})."
        )
    _write_secret_bytes(target, pem)
    return target


def load_private_key(
    source: Union[str, Path, StarbodyKeypair, HybridKeypair, Any],
    alg: Optional[str] = None,
    *,
    passphrase: Optional[Union[str, bytes]] = None,
) -> Union[StarbodyKeypair, HybridKeypair]:
    """Loads a 32-byte seed-only ML-DSA or Ed25519 private key from file/object (encrypted or plaintext PEM)."""
    if isinstance(source, (StarbodyKeypair, HybridKeypair)):
        return source
    if not isinstance(source, (str, Path)):
        return _native_priv_to_keypair(source)

    pwd_bytes = _normalize_passphrase(passphrase)
    p = Path(source)
    raw = p.read_bytes()
    # Raw 32-byte Ed25519 / ML-DSA seeds can randomly begin with byte 0x7b ('{')
    # or leading whitespace followed by 0x7b, so check fixed 32-byte raw seeds before JSON.
    if len(raw) == 32 and p.suffix.lower() != ".json":
        inferred = alg
        if inferred is None:
            low = p.name.lower()
            if "65" in low:
                inferred = "ml-dsa-65"
            elif "ed25519" in low:
                inferred = "ed25519"
            else:
                inferred = "ml-dsa-87"
        norm = normalize_alg_name(inferred)
        if norm == "ed25519":
            _, Ed25519PrivateKey, _ = _import_ed25519()
            return _native_priv_to_keypair(Ed25519PrivateKey.from_private_bytes(raw))
        _, cmldsa = _require_mldsa_native(for_signing=True)
        cls = cmldsa.MLDSA87PrivateKey if norm == "ml-dsa-87" else cmldsa.MLDSA65PrivateKey
        return _native_priv_to_keypair(cls.from_seed_bytes(raw))
    if p.suffix.lower() == ".json" or raw.lstrip().startswith(b"{"):
        return _load_hybrid_signing_descriptor(p, raw, passphrase=pwd_bytes)

    if b"-----BEGIN" in raw:
        from cryptography.hazmat.primitives import serialization

        is_encrypted = b"ENCRYPTED PRIVATE KEY" in raw
        try:
            loaded = serialization.load_pem_private_key(raw, password=pwd_bytes)
        except TypeError as exc:
            raise StarbodyCryptoBackendError(f"Passphrase required or invalid for encrypted private key '{p}': {exc}") from exc
        except ValueError as exc:
            if is_encrypted:
                raise StarbodyCryptoBackendError(f"Invalid passphrase or corrupt encrypted private key '{p}': {exc}") from exc
            raise StarbodyCryptoBackendError(
                f"Unable to load private key PEM '{p}' in current crypto runtime: {exc}"
            ) from exc
        except Exception as exc:
            # OpenSSL without ML-DSA raises UnsupportedAlgorithm on ML-DSA PKCS8 PEM
            raise StarbodyCryptoBackendError(
                f"Unable to load private key PEM '{p}' in current crypto runtime: {exc}"
            ) from exc
        kp = _native_priv_to_keypair(loaded)
        max_len = _MAX_MLDSA_ENC_PEM_BYTES if is_encrypted else _MAX_MLDSA_PLAIN_PEM_BYTES
        if kp.alg.startswith("ml-dsa") and len(raw) >= max_len:
            raise StarbodyIntegrityError("Non-seed expanded ML-DSA PEM rejected; use 32-byte seed-only format.")
        if alg is not None and normalize_alg_name(alg) != kp.alg:
            raise StarbodyPolicyError(f"Expected private key alg '{alg}', loaded '{kp.alg}'.")
        return kp

    raise StarbodyIntegrityError(f"Unrecognized private key format in {p} ({len(raw)} bytes).")


HYBRID_SIGNING_KEY_FORMAT = "starbody.hybrid_signing_key.v1"


def write_hybrid_signing_descriptor(
    out_dir: Union[str, Path],
    *,
    mldsa_name: str,
    ed25519_name: str,
    filename: str = "starbody_hybrid.json",
) -> Path:
    """Write a non-secret pointer file naming the hybrid PEM/seed pair."""
    target = Path(out_dir) / filename
    payload = {
        "format": HYBRID_SIGNING_KEY_FORMAT,
        "ml-dsa-87": mldsa_name,
        "ed25519": ed25519_name,
    }
    target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return target


def _load_hybrid_signing_descriptor(
    path: Path,
    raw: bytes,
    *,
    passphrase: Optional[bytes] = None,
) -> HybridKeypair:
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise StarbodyIntegrityError(f"Unrecognized private key JSON in {path}: {exc}") from exc
    if not isinstance(doc, dict) or doc.get("format") != HYBRID_SIGNING_KEY_FORMAT:
        raise StarbodyIntegrityError(
            f"{path} is not a {HYBRID_SIGNING_KEY_FORMAT} signing descriptor "
            "(public keysets cannot be used as --signing-key)."
        )
    mldsa_name = doc.get("ml-dsa-87")
    ed_name = doc.get("ed25519")
    if not isinstance(mldsa_name, str) or not isinstance(ed_name, str):
        raise StarbodyIntegrityError(f"{path} is missing ml-dsa-87/ed25519 relative key paths.")
    mldsa_path = (path.parent / mldsa_name).resolve()
    ed_path = (path.parent / ed_name).resolve()
    if path.parent.resolve() not in mldsa_path.parents and mldsa_path.parent != path.parent.resolve():
        raise StarbodyIntegrityError(f"Hybrid signing descriptor path escapes key directory: {mldsa_name}")
    if path.parent.resolve() not in ed_path.parents and ed_path.parent != path.parent.resolve():
        raise StarbodyIntegrityError(f"Hybrid signing descriptor path escapes key directory: {ed_name}")
    pq = load_private_key(mldsa_path, alg="ml-dsa-87", passphrase=passphrase)
    ed = load_private_key(ed_path, alg="ed25519", passphrase=passphrase)
    if not isinstance(pq, StarbodyKeypair) or not isinstance(ed, StarbodyKeypair):
        raise StarbodyIntegrityError(f"Hybrid signing descriptor {path} did not resolve to ML-DSA-87 + Ed25519 keys.")
    return HybridKeypair(ml_dsa_87=pq, ed25519=ed)


def save_public_key(
    key: Union[StarbodyKeypair, HybridKeypair, LoadedPublicKey, Any],
    path: Union[str, Path],
    *,
    raw_bytes: bool = False,
) -> Union[Path, Dict[str, Path]]:
    """Saves SPKI `.pub.pem`, raw public bytes, or `starbody.public_keyset.v2` JSON."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(key, HybridKeypair):
        stem = target.with_suffix("")
        ext = ".pub" if raw_bytes else ".pub.pem"
        p_pq = save_public_key(key.ml_dsa_87.public_key, stem.parent / f"{stem.name}_mldsa87{ext}", raw_bytes=raw_bytes)
        p_cl = save_public_key(key.ed25519.public_key, stem.parent / f"{stem.name}_ed25519{ext}", raw_bytes=raw_bytes)
        js_p = stem.parent / f"{stem.name}_hybrid_pub.json"
        js_p.write_text(json.dumps(key.to_public_keyset_dict(), indent=2, sort_keys=True), encoding="utf-8")
        assert isinstance(p_pq, Path) and isinstance(p_cl, Path)
        return {"ml-dsa-87": p_pq, "ed25519": p_cl, "keyset": js_p}

    if isinstance(key, StarbodyKeypair):
        lk = key.public_key
    elif isinstance(key, LoadedPublicKey):
        lk = key
    else:
        lk = _native_pub_to_loaded(key)

    if raw_bytes:
        target.write_bytes(lk.raw_bytes)
        return target

    if lk.native_pub is not None:
        from cryptography.hazmat.primitives import serialization

        pem = lk.native_pub.public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        target.write_bytes(pem)
        return target

    prefix = ALG_SPECS[lk.alg]["spki_prefix"]
    if prefix is None:
        raise StarbodyCryptoBackendError("Cannot serialize Ed25519 PEM without native public object.")
    der = prefix + lk.raw_bytes
    b64 = base64.encodebytes(der).decode("ascii")
    pem_str = f"-----BEGIN PUBLIC KEY-----\n{b64}-----END PUBLIC KEY-----\n"
    target.write_bytes(pem_str.encode("ascii"))
    return target


def _parse_pem_public_key(raw_pem: bytes, alg_hint: Optional[str] = None) -> LoadedPublicKey:
    from cryptography.hazmat.primitives import serialization

    lines = [ln.strip() for ln in raw_pem.splitlines() if ln.strip() and not ln.strip().startswith(b"-----")]
    try:
        der = base64.b64decode(b"".join(lines), validate=True)
    except Exception as exc:
        raise StarbodySignatureError(f"Malformed PEM public key encoding: {exc}") from exc

    # Prefer explicit ML-DSA ASN.1 SPKI prefix inspection so verify-only `mldsa-py` works cleanly
    # even when `cryptography` / OpenSSL lacks native ML-DSA.
    for cand_alg in ("ml-dsa-87", "ml-dsa-65"):
        spec = ALG_SPECS[cand_alg]
        prefix = spec["spki_prefix"]
        exp_total = len(prefix) + int(spec["pub_bytes"])
        if len(der) == exp_total and der.startswith(prefix):
            raw_pub = der[len(prefix) :]
            if alg_hint is not None and normalize_alg_name(alg_hint) != cand_alg:
                raise StarbodySignatureError(f"Public key algorithm mismatch: expected {alg_hint}, got {cand_alg}.")
            native_pub = None
            if probe_pqc_backend()["backend"] == "cryptography":
                try:
                    native_pub = serialization.load_pem_public_key(raw_pem)
                except Exception:
                    native_pub = None
            return LoadedPublicKey(
                alg=cand_alg,
                raw_bytes=raw_pub,
                key_id=compute_key_id(cand_alg, raw_pub),
                native_pub=native_pub,
            )

    try:
        native = serialization.load_pem_public_key(raw_pem)
    except Exception as exc:
        raise StarbodySignatureError(f"Failed to parse public key PEM: {exc}") from exc
    lk = _native_pub_to_loaded(native)
    if alg_hint is not None and normalize_alg_name(alg_hint) != lk.alg:
        raise StarbodySignatureError(f"Public key algorithm mismatch: expected {alg_hint}, got {lk.alg}.")
    return lk


def _loaded_pub_from_raw(raw_bytes: bytes, alg_hint: Optional[str] = None) -> LoadedPublicKey:
    if alg_hint is not None:
        norm = normalize_alg_name(alg_hint)
        if norm not in ALG_SPECS or len(raw_bytes) != int(ALG_SPECS[norm]["pub_bytes"]):
            raise StarbodySignatureError(
                f"Malformed raw public key for {norm}: got {len(raw_bytes)} bytes."
            )
        cand_alg = norm
    else:
        matched = [a for a, sp in ALG_SPECS.items() if len(raw_bytes) == int(sp["pub_bytes"])]
        if len(matched) != 1:
            raise StarbodySignatureError(f"Cannot infer algorithm from raw public key length {len(raw_bytes)}.")
        cand_alg = matched[0]

    native_pub = None
    if cand_alg == "ed25519":
        _, _, Ed25519PublicKey = _import_ed25519()
        native_pub = Ed25519PublicKey.from_public_bytes(raw_bytes)
    elif probe_pqc_backend()["backend"] == "cryptography":
        from cryptography.hazmat.primitives.asymmetric import mldsa as _cmldsa

        cls = _cmldsa.MLDSA87PublicKey if cand_alg == "ml-dsa-87" else _cmldsa.MLDSA65PublicKey
        native_pub = cls.from_public_bytes(raw_bytes)
    return LoadedPublicKey(
        alg=cand_alg,
        raw_bytes=bytes(raw_bytes),
        key_id=compute_key_id(cand_alg, raw_bytes),
        native_pub=native_pub,
    )


def load_public_key(
    source: Union[str, Path, bytes, LoadedPublicKey, StarbodyKeypair, HybridKeypair, Mapping[str, Any], Any],
    alg: Optional[str] = None,
) -> Union[LoadedPublicKey, Dict[str, LoadedPublicKey]]:
    """
    Loads a single public key (`LoadedPublicKey`) or a keyset (`Dict[alg, LoadedPublicKey]`)
    from PEM, raw bytes, keyset JSON, directory, or native cryptography objects.
    """
    if isinstance(source, LoadedPublicKey):
        if alg is not None and source.alg != normalize_alg_name(alg):
            raise StarbodySignatureError(f"Expected public key alg {alg}, got {source.alg}.")
        return source
    if isinstance(source, StarbodyKeypair):
        return load_public_key(source.public_key, alg=alg)
    if isinstance(source, HybridKeypair):
        return source.public_key_map()
    if isinstance(source, (bytes, bytearray)):
        if b"-----BEGIN" in source:
            return _parse_pem_public_key(bytes(source), alg_hint=alg)
        return _loaded_pub_from_raw(bytes(source), alg_hint=alg)
    if isinstance(source, Mapping):
        if source.get("format") == "starbody.public_keyset.v2" and isinstance(source.get("keys"), Mapping):
            out: Dict[str, LoadedPublicKey] = {}
            for k_alg, entry in source["keys"].items():
                norm_k = normalize_alg_name(str(entry.get("alg", k_alg)))
                raw_k = base64.b64decode(entry["public_key_b64"])
                out[norm_k] = _loaded_pub_from_raw(raw_k, alg_hint=norm_k)
            return out
        return {normalize_alg_name(str(k)): load_public_key(v, alg=str(k)) for k, v in source.items()}  # type: ignore[misc]
    if isinstance(source, (str, Path)):
        p = Path(source)
        if not p.exists():
            raise StarbodyIntegrityError(f"Public key path not found: {p}")
        if p.is_dir():
            out_dir: Dict[str, LoadedPublicKey] = {}
            for child in sorted(p.iterdir()):
                if child.is_file() and (child.name.endswith(".pub.pem") or child.name.endswith("_pub.json")):
                    loaded_c = load_public_key(child)
                    if isinstance(loaded_c, LoadedPublicKey):
                        out_dir[loaded_c.alg] = loaded_c
                    elif isinstance(loaded_c, dict):
                        out_dir.update(loaded_c)
            if not out_dir:
                raise StarbodyIntegrityError(f"No public keys found in directory: {p}")
            return out_dir
        raw_file = p.read_bytes()
        if b"-----BEGIN" in raw_file:
            return _parse_pem_public_key(raw_file, alg_hint=alg)
        # Raw Ed25519 / ML-DSA public keys have exact fixed byte sizes (32, 1952, 2592)
        # and can randomly begin with byte 0x7b ('{'), so check fixed raw lengths before JSON.
        if p.suffix.lower() != ".json" and len(raw_file) in {int(s["pub_bytes"]) for s in ALG_SPECS.values()}:
            return _loaded_pub_from_raw(raw_file, alg_hint=alg)
        if p.suffix.lower() == ".json" or raw_file.lstrip().startswith(b"{"):
            obj = strict_json_loads(raw_file)
            if isinstance(obj, Mapping):
                return load_public_key(obj, alg=alg)
        return _loaded_pub_from_raw(raw_file, alg_hint=alg)

    return _native_pub_to_loaded(source)


def resolve_signing_profile(signing_key: Any, signing_profile: Optional[str] = None) -> Dict[str, Any]:
    """Resolves profile, context bytes, and required algorithm list for compile-time signing."""
    if signing_key is None:
        return {"profile": "unsigned", "context": None, "required_algs": ()}

    if callable(signing_key) and not isinstance(signing_key, (str, Path, StarbodyKeypair, HybridKeypair, Mapping)):
        prof = signing_profile or "custom-callable"
        return {"profile": prof, "context": b"starbody.cartridge.v2.custom-callable", "required_algs": ("custom",)}

    if isinstance(signing_key, HybridKeypair) or (
        isinstance(signing_key, Mapping) and {"ml-dsa-87", "ed25519"}.issubset({normalize_alg_name(k) for k in signing_key.keys()})
    ):
        prof = signing_profile or DEFAULT_HYBRID_PROFILE
        if prof not in SIGNING_PROFILES:
            raise StarbodyPolicyError(f"Unknown signing profile '{prof}'.")
        return {"profile": prof, **SIGNING_PROFILES[prof]}

    if isinstance(signing_key, (str, Path)):
        kp = load_private_key(signing_key)
        if isinstance(kp, HybridKeypair):
            prof = signing_profile or DEFAULT_HYBRID_PROFILE
            if prof not in SIGNING_PROFILES:
                raise StarbodyPolicyError(f"Unknown signing profile '{prof}'.")
            return {"profile": prof, **SIGNING_PROFILES[prof]}
        assert isinstance(kp, StarbodyKeypair)
        detected_alg = kp.alg
    elif isinstance(signing_key, StarbodyKeypair):
        detected_alg = signing_key.alg
    else:
        detected_alg = _native_priv_to_keypair(signing_key).alg

    default_prof = {
        "ml-dsa-87": "cnsa-2.0",
        "ml-dsa-65": "pqc-cat3",
        "ed25519": "ed25519-v2",
    }[detected_alg]
    prof = signing_profile or default_prof
    if prof not in SIGNING_PROFILES:
        raise StarbodyPolicyError(f"Unknown signing profile '{prof}'.")
    spec = SIGNING_PROFILES[prof]
    if spec["required_algs"] != (detected_alg,):
        raise StarbodyPolicyError(
            f"Signing key alg '{detected_alg}' is incompatible with profile '{prof}' (requires {list(spec['required_algs'])})."
        )
    return {"profile": prof, **spec}


def sign_payload(
    payload: bytes,
    signing_key: Union[StarbodyKeypair, Any, Path, str],
    *,
    context: bytes,
    alg: Optional[str] = None,
) -> Dict[str, Any]:
    """Signs raw UTF-8 `payload` under domain-separation `context`."""
    if not isinstance(payload, (bytes, bytearray)):
        raise TypeError("sign_payload requires raw bytes payload.")
    if not isinstance(context, (bytes, bytearray)) or not context:
        raise ValueError("sign_payload requires non-empty context bytes.")
    ctx = bytes(context)
    msg = bytes(payload)

    kp = signing_key if isinstance(signing_key, StarbodyKeypair) else load_private_key(signing_key, alg=alg)
    if not isinstance(kp, StarbodyKeypair):
        raise StarbodyPolicyError("sign_payload expects a single algorithm key (use hybrid keys per algorithm).")
    if alg is not None and normalize_alg_name(alg) != kp.alg:
        raise StarbodyPolicyError(f"Key alg mismatch: expected {alg}, got {kp.alg}.")
    ctx = _validate_context(ctx, alg=kp.alg)

    if kp.alg == "ed25519":
        sig = kp.native_priv.sign(ctx + b"\x00" + msg)
    else:
        _require_mldsa_native(for_signing=True)
        sig = kp.native_priv.sign(msg, context=ctx)

    return {"alg": kp.alg, "key_id": kp.key_id, "signature": bytes(sig)}


def verify_payload(
    payload: bytes,
    signature: bytes,
    public_key: Any,
    *,
    context: bytes,
    alg: Optional[str] = None,
    expected_key_id: Optional[str] = None,
) -> LoadedPublicKey:
    """
    Verifies `signature` over raw UTF-8 `payload` under domain-separation `context`.
    Normalizes all invalid signatures and length errors into `StarbodySignatureError`.
    """
    if not isinstance(payload, (bytes, bytearray)):
        raise StarbodySignatureError("Verification payload must be raw bytes.")
    if not isinstance(signature, (bytes, bytearray)):
        raise StarbodySignatureError("Signature must be raw bytes.")
    ctx = bytes(context)
    msg = bytes(payload)
    sig = bytes(signature)

    try:
        loaded_any = load_public_key(public_key, alg=alg)
    except StarbodyCryptoBackendError:
        raise
    except StarbodyIntegrityError as exc:
        raise StarbodySignatureError(str(exc)) from exc
    except Exception as exc:
        raise StarbodySignatureError(f"Malformed public key: {exc}") from exc

    if isinstance(loaded_any, dict):
        if alg is None:
            raise StarbodySignatureError("Ambiguous keyset passed to verify_payload without specifying `alg`.")
        norm_req = normalize_alg_name(alg)
        if norm_req not in loaded_any:
            raise StarbodySignatureError(f"Public keyset does not contain algorithm '{norm_req}'.")
        lk = loaded_any[norm_req]
    else:
        lk = loaded_any

    if alg is not None and lk.alg != normalize_alg_name(alg):
        raise StarbodySignatureError(f"Algorithm mismatch: expected {alg}, key is {lk.alg}.")
    ctx = _validate_context(ctx, alg=lk.alg)

    if expected_key_id is not None and not hmac.compare_digest(str(expected_key_id), lk.key_id):
        raise StarbodySignatureError(
            f"Signer key_id mismatch for {lk.alg}: manifest expected {expected_key_id}, key has {lk.key_id}."
        )

    expected_sig_len = int(ALG_SPECS[lk.alg]["sig_bytes"])
    if len(sig) != expected_sig_len:
        raise StarbodySignatureError(
            f"Invalid {lk.alg} signature length: expected {expected_sig_len} bytes, got {len(sig)}."
        )

    if lk.alg == "ed25519":
        from cryptography.exceptions import InvalidSignature

        try:
            assert lk.native_pub is not None
            lk.native_pub.verify(sig, ctx + b"\x00" + msg)
            return lk
        except InvalidSignature as exc:
            raise StarbodySignatureError("Ed25519 signature verification failed.") from exc
        except Exception as exc:
            raise StarbodySignatureError(f"Ed25519 verification error: {exc}") from exc

    probe = probe_pqc_backend()
    if probe["backend"] == "cryptography" and lk.native_pub is not None:
        from cryptography.exceptions import InvalidSignature

        try:
            lk.native_pub.verify(sig, msg, context=ctx)
            return lk
        except InvalidSignature as exc:
            raise StarbodySignatureError(f"{lk.alg.upper()} signature verification failed.") from exc
        except Exception as exc:
            raise StarbodySignatureError(f"{lk.alg.upper()} verification error: {exc}") from exc

    if probe["backend"] == "mldsa-py" or (probe["backend"] == "cryptography" and lk.native_pub is None and not _FORCE_DISABLE_MLDSA_PY):
        try:
            import mldsa as _pmldsa  # type: ignore[import-not-found]
        except ImportError as exc:
            raise StarbodyCryptoBackendError(
                f"Cannot verify {lk.alg}: neither OpenSSL ML-DSA nor `mldsa>=1.0.1` fallback is available."
            ) from exc

        param = _pmldsa.ParameterSet.ML_DSA_87 if lk.alg == "ml-dsa-87" else _pmldsa.ParameterSet.ML_DSA_65
        try:
            vk = _pmldsa.VerificationKey(lk.raw_bytes, parameters=param)
            vk.verify(sig, msg, context=ctx)
            return lk
        except Exception as exc:
            raise StarbodySignatureError(f"{lk.alg.upper()} fallback signature verification failed: {exc}") from exc

    raise StarbodyCryptoBackendError(
        f"Cannot verify {lk.alg}: no PQC backend available (install `cryptography>=50.0.0` or `mldsa>=1.0.1`)."
    )


def derive_public_key(signing_key: Any) -> Any:
    """Derives the public key or public key map from a private signing key input (if possible)."""
    if signing_key is None or (
        callable(signing_key) and not isinstance(signing_key, (str, Path, StarbodyKeypair, HybridKeypair, Mapping))
    ):
        return None
    if isinstance(signing_key, HybridKeypair):
        return signing_key.public_key_map()
    if isinstance(signing_key, StarbodyKeypair):
        return signing_key.public_key
    if isinstance(signing_key, Mapping):
        return {k: load_private_key(v, alg=str(k)).public_key for k, v in signing_key.items()}
    kp = load_private_key(signing_key)
    return kp.public_key if isinstance(kp, StarbodyKeypair) else kp.public_key_map()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True)
class TrustedKeyEntry:
    """Pinned publisher public key record stored inside a `starbody.trust_store.v1` file."""

    alg: str
    key_id: str
    public_key_b64: str
    issuer: str
    status: str = "active"
    added_at: str = ""
    revoked_at: Optional[str] = None
    revoked_reason: Optional[str] = None
    notes: str = ""
    fingerprint_sha384: str = ""

    def to_dict(self) -> Dict[str, Any]:
        fp = self.fingerprint_sha384
        if not fp and self.public_key_b64:
            fp = compute_key_fingerprint(self.alg, base64.b64decode(self.public_key_b64, validate=True))
        return {
            "alg": self.alg,
            "key_id": self.key_id,
            "fingerprint_sha384": fp,
            "public_key_b64": self.public_key_b64,
            "issuer": self.issuer,
            "status": self.status,
            "added_at": self.added_at,
            "revoked_at": self.revoked_at,
            "revoked_reason": self.revoked_reason,
            "notes": self.notes,
        }


def _verify_trust_store_root_signature(
    core_dict: Mapping[str, Any],
    root_sig: Any,
    root_public_key: Any,
) -> None:
    if not isinstance(root_sig, Mapping):
        raise StarbodySignatureError("Signed trust store required (`root_public_key` supplied), but `root_signature` is absent.")
    alg_raw = str(root_sig.get("alg", ""))
    try:
        alg = normalize_alg_name(alg_raw)
    except ValueError as exc:
        raise StarbodyPolicyError(f"Unsupported trust-store root signature algorithm '{alg_raw}'.") from exc
    if alg not in TRUST_STORE_CONTEXTS:
        raise StarbodyPolicyError(f"Invalid trust-store root signature algorithm '{alg}'.")

    expected_ctx = TRUST_STORE_CONTEXTS[alg]
    if str(root_sig.get("context", "")) != expected_ctx.decode("ascii"):
        raise StarbodyPolicyError(
            f"Trust store root_signature context mismatch: expected '{expected_ctx.decode('ascii')}', got '{root_sig.get('context')}'."
        )
    core_bytes = strict_json_bytes(core_dict)
    actual_sha384 = compute_digests(core_bytes)["sha384"]
    if not hmac.compare_digest(actual_sha384, str(root_sig.get("store_sha384", ""))):
        raise StarbodySignatureError("Trust store root_signature SHA-384 digest mismatch.")

    expected_kid = str(root_sig.get("key_id", ""))
    try:
        sig_bytes = base64.b64decode(str(root_sig.get("signature_b64", "")), validate=True)
    except Exception as exc:
        raise StarbodySignatureError(f"Malformed base64 root_signature in trust store: {exc}") from exc

    verify_payload(
        core_bytes,
        sig_bytes,
        root_public_key,
        context=expected_ctx,
        alg=alg,
        expected_key_id=expected_kid or None,
    )


class StarbodyTrustStore:
    """
    Fail-closed local trust store mapping pinned publisher keys (`alg`, `key_id`)
    to explicit `issuer` identities and `active` / `revoked` lifecycle status.
    Supports optional offline root-key signatures over the canonical trust-store body.
    """

    FORMAT = "starbody.trust_store.v1"

    def __init__(self, entries: Iterable[TrustedKeyEntry] = ()) -> None:
        self._entries: Dict[Tuple[str, str], TrustedKeyEntry] = {}
        for entry in entries:
            self._entries[(normalize_alg_name(entry.alg), entry.key_id)] = entry

    def __len__(self) -> int:
        return len(self._entries)

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        root_public_key: Any = None,
    ) -> "StarbodyTrustStore":
        if not isinstance(data, Mapping) or data.get("format") != cls.FORMAT:
            raise StarbodyPolicyError(f"Unsupported trust store format: expected '{cls.FORMAT}'.")
        raw_keys = data.get("keys")
        if not isinstance(raw_keys, list):
            raise StarbodyIntegrityError("Malformed trust store: `keys` must be a list.")

        if root_public_key is not None:
            core_dict = {"format": data.get("format"), "keys": raw_keys}
            _verify_trust_store_root_signature(core_dict, data.get("root_signature"), root_public_key)

        entries: List[TrustedKeyEntry] = []
        for row in raw_keys:
            if not isinstance(row, Mapping):
                raise StarbodyIntegrityError("Malformed trust store entry: expected JSON object.")
            alg = normalize_alg_name(str(row.get("alg", "")))
            if alg not in ALG_SPECS:
                raise StarbodyIntegrityError(f"Trust store entry contains unsupported algorithm '{alg}'.")
            status = str(row.get("status", "active"))
            if status not in ("active", "revoked"):
                raise StarbodyIntegrityError(f"Invalid trust store key status '{status}'.")
            issuer = str(row.get("issuer", "")).strip()
            if not issuer:
                raise StarbodyIntegrityError("Trust store key entry missing non-empty `issuer`.")
            pub_b64 = str(row.get("public_key_b64", ""))
            try:
                raw_pub = base64.b64decode(pub_b64, validate=True)
            except Exception as exc:
                raise StarbodyIntegrityError(f"Malformed base64 public key in trust store: {exc}") from exc
            computed_fp = compute_key_fingerprint(alg, raw_pub)
            computed_kid = computed_fp[:16]
            recorded_kid = str(row.get("key_id", ""))
            if not hmac.compare_digest(computed_kid, recorded_kid):
                raise StarbodyIntegrityError(
                    f"Trust store tamper detected for {alg}: recorded key_id '{recorded_kid}' != computed '{computed_kid}'."
                )
            recorded_fp = row.get("fingerprint_sha384")
            if recorded_fp is not None and str(recorded_fp) and not hmac.compare_digest(computed_fp, str(recorded_fp)):
                raise StarbodyIntegrityError(
                    f"Trust store tamper detected for {alg}: fingerprint_sha384 mismatch."
                )
            entries.append(
                TrustedKeyEntry(
                    alg=alg,
                    key_id=computed_kid,
                    public_key_b64=pub_b64,
                    issuer=issuer,
                    status=status,
                    added_at=str(row.get("added_at") or ""),
                    revoked_at=str(row["revoked_at"]) if row.get("revoked_at") is not None else None,
                    revoked_reason=str(row["revoked_reason"]) if row.get("revoked_reason") is not None else None,
                    notes=str(row.get("notes") or ""),
                    fingerprint_sha384=computed_fp,
                )
            )
        return cls(entries)

    @classmethod
    def load(
        cls,
        path: Union[str, Path],
        *,
        root_public_key: Any = None,
    ) -> "StarbodyTrustStore":
        p = Path(path)
        if not p.exists():
            raise StarbodyIntegrityError(f"Trust store file not found: {p}")
        data = strict_json_loads(p.read_bytes())
        return cls.from_dict(data, root_public_key=root_public_key)

    def to_dict(self) -> Dict[str, Any]:
        ordered = [self._entries[k].to_dict() for k in sorted(self._entries.keys())]
        return {"format": self.FORMAT, "keys": ordered}

    def save(self, path: Union[str, Path]) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f"{target.name}.tmp")
        payload = json.dumps(self.to_dict(), indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n"
        with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, target)
        return target

    def save_signed(
        self,
        path: Union[str, Path],
        root_signing_key: Any,
        *,
        alg: Optional[str] = None,
        passphrase: Optional[Union[str, bytes]] = None,
    ) -> Path:
        """Saves `trust_store` atomically with a detached root signature over `{format, keys}`."""
        kp = load_private_key(root_signing_key, alg=alg, passphrase=passphrase)
        if not isinstance(kp, StarbodyKeypair) or kp.alg not in TRUST_STORE_CONTEXTS:
            raise StarbodyPolicyError("Trust store root signing requires a single StarbodyKeypair.")
        core_dict = self.to_dict()
        core_bytes = strict_json_bytes(core_dict)
        ctx = TRUST_STORE_CONTEXTS[kp.alg]
        signed = sign_payload(core_bytes, kp, context=ctx, alg=kp.alg)
        envelope = {
            **core_dict,
            "root_signature": {
                "alg": kp.alg,
                "key_id": signed["key_id"],
                "fingerprint_sha384": kp.fingerprint_sha384,
                "context": ctx.decode("ascii"),
                "store_sha384": compute_digests(core_bytes)["sha384"],
                "signature_b64": base64.b64encode(signed["signature"]).decode("ascii"),
            },
        }
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f"{target.name}.tmp")
        payload = json.dumps(envelope, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n"
        with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, target)
        return target

    def add_key(self, public_key: Any, *, issuer: str, notes: str = "") -> List[TrustedKeyEntry]:
        clean_issuer = str(issuer).strip()
        if not clean_issuer:
            raise ValueError("Trust store `issuer` must be non-empty.")
        loaded = load_public_key(public_key)
        pub_items: List[LoadedPublicKey] = (
            [loaded[k] for k in sorted(loaded.keys())] if isinstance(loaded, dict) else [loaded]
        )
        added: List[TrustedKeyEntry] = []
        now_iso = _utc_now_iso()
        for lk in pub_items:
            pub_b64 = base64.b64encode(lk.raw_bytes).decode("ascii")
            existing = self._entries.get((lk.alg, lk.key_id))
            if existing is not None and not hmac.compare_digest(existing.public_key_b64, pub_b64):
                raise StarbodyIntegrityError(
                    f"Key ID collision detected for {lk.alg}:{lk.key_id}; refusing overwrite."
                )
            entry = TrustedKeyEntry(
                alg=lk.alg,
                key_id=lk.key_id,
                public_key_b64=pub_b64,
                issuer=clean_issuer,
                status="active",
                added_at=now_iso,
                notes=str(notes),
                fingerprint_sha384=lk.fingerprint_sha384,
            )
            self._entries[(lk.alg, lk.key_id)] = entry
            added.append(entry)
        return added

    def revoke_key(
        self,
        key_id: str,
        *,
        reason: str = "revoked",
        alg: Optional[str] = None,
    ) -> List[TrustedKeyEntry]:
        clean_kid = str(key_id).strip()
        target_alg = normalize_alg_name(alg) if alg is not None else None
        matches = [
            k for k in sorted(self._entries.keys())
            if k[1] == clean_kid and (target_alg is None or k[0] == target_alg)
        ]
        if not matches:
            raise KeyError(f"Key '{clean_kid}' not found in trust store.")
        clean_reason = str(reason).strip() or "revoked"
        now_iso = _utc_now_iso()
        updated: List[TrustedKeyEntry] = []
        for k in matches:
            old = self._entries[k]
            rev = TrustedKeyEntry(
                alg=old.alg,
                key_id=old.key_id,
                public_key_b64=old.public_key_b64,
                issuer=old.issuer,
                status="revoked",
                added_at=old.added_at,
                revoked_at=now_iso,
                revoked_reason=clean_reason,
                notes=old.notes,
                fingerprint_sha384=old.fingerprint_sha384,
            )
            self._entries[k] = rev
            updated.append(rev)
        return updated

    def resolve_active_key(self, alg: str, key_id: str) -> Tuple[LoadedPublicKey, TrustedKeyEntry]:
        norm_alg = normalize_alg_name(alg)
        clean_kid = str(key_id).strip()
        entry = self._entries.get((norm_alg, clean_kid))
        if entry is None:
            raise StarbodySignatureError(
                f"Signer key '{norm_alg}:{clean_kid}' is not pinned in trust store (untrusted publisher)."
            )
        if entry.status == "revoked":
            raise StarbodyKeyRevokedError(
                f"Signer key '{norm_alg}:{clean_kid}' (issuer='{entry.issuer}') was revoked: "
                f"{entry.revoked_reason or 'revoked'}."
            )
        raw_pub = base64.b64decode(entry.public_key_b64, validate=True)
        return _loaded_pub_from_raw(raw_pub, alg_hint=norm_alg), entry

    def _entries_by_status(self, alg: str, status: str) -> List[Tuple[LoadedPublicKey, TrustedKeyEntry]]:
        norm_alg = normalize_alg_name(alg)
        out: List[Tuple[LoadedPublicKey, TrustedKeyEntry]] = []
        for (e_alg, _), entry in sorted(self._entries.items()):
            if e_alg == norm_alg and entry.status == status:
                raw_pub = base64.b64decode(entry.public_key_b64, validate=True)
                out.append((_loaded_pub_from_raw(raw_pub, alg_hint=norm_alg), entry))
        return out

    def active_keys_for_alg(self, alg: str) -> List[Tuple[LoadedPublicKey, TrustedKeyEntry]]:
        return self._entries_by_status(alg, "active")

    def revoked_keys_for_alg(self, alg: str) -> List[Tuple[LoadedPublicKey, TrustedKeyEntry]]:
        return self._entries_by_status(alg, "revoked")

    def list_entries(self, *, include_revoked: bool = True) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for k in sorted(self._entries.keys()):
            entry = self._entries[k]
            if not include_revoked and entry.status != "active":
                continue
            out.append(entry.to_dict())
        return out


def load_trust_store(
    source: Union[StarbodyTrustStore, str, Path, Mapping[str, Any]],
    *,
    root_public_key: Any = None,
) -> StarbodyTrustStore:
    """Loads a `StarbodyTrustStore` from an instance, JSON file path, or mapping (optionally root-signed)."""
    if isinstance(source, StarbodyTrustStore):
        if root_public_key is not None:
            raise StarbodyPolicyError(
                "Pass trust store file/dict rather than an in-memory StarbodyTrustStore when `root_public_key` is required."
            )
        return source
    if isinstance(source, (str, Path)):
        return StarbodyTrustStore.load(source, root_public_key=root_public_key)
    if isinstance(source, Mapping):
        return StarbodyTrustStore.from_dict(source, root_public_key=root_public_key)
    raise TypeError(f"Unsupported trust_store source: {type(source).__name__}")
