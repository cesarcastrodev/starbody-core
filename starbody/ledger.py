"""
Crypto-Agile Hash-Chained Ledger & Detached ML-DSA-87 Checkpoint Sealing (v2.0.0).

Maintains 100% backward compatibility with the unbroken 78-entry v1 `ledger_smp_v1.json`
SHA-256 chain while adding:
  - SHA-384 entry digests & rolling cumulative chain digests
  - Detached ML-DSA-87 checkpoint seals (`context = b"starbody.ledger.v2.ml-dsa-87"`)
  - V2 append support (`prev_sha384`, `payload_sha384`) verifiable by both v1 and v2 readers
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Mapping, Optional, Union

from starbody.crypto import (
    LEDGER_CHECKPOINT_CONTEXT,
    StarbodyIntegrityError,
    StarbodyPolicyError,
    StarbodySignatureError,
    compute_digests,
    load_private_key,
    sign_payload,
    strict_json_bytes,
    strict_json_loads,
    verify_payload,
)

GENESIS_SHA256 = "0" * 64
GENESIS_SHA384 = "0" * 96


def compute_entry_sha384(entry: Mapping[str, Any]) -> str:
    """Computes deterministic SHA-384 hex digest of a canonicalized ledger entry."""
    return hashlib.sha384(strict_json_bytes(dict(entry))).hexdigest()


def _canonical_v1_sha256_for_body(entry_body: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(dict(entry_body), sort_keys=True).encode("utf-8")).hexdigest()


def _atomic_write_json(target_path: Path, payload: Any) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    serialized = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False)
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write(serialized)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, target_path)


class StarbodyLedger:
    """Fail-closed verifier, appender, and ML-DSA-87 checkpoint sealer for SMP ledgers."""

    def __init__(
        self,
        ledger_path: Union[str, Path],
        genesis_prev_hash: str = GENESIS_SHA256,
    ) -> None:
        self.ledger_path = Path(ledger_path)
        self.genesis_prev_hash = str(genesis_prev_hash)

    def load_entries(self) -> List[Dict[str, Any]]:
        if not self.ledger_path.exists():
            raise StarbodyIntegrityError(f"Ledger file not found: {self.ledger_path}")
        raw = self.ledger_path.read_bytes()
        data = strict_json_loads(raw)
        if not isinstance(data, list):
            raise StarbodyIntegrityError(f"Ledger must be a JSON list, got {type(data).__name__}.")
        return data

    def verify_chain(self) -> Dict[str, Any]:
        """
        Verifies unbroken SHA-256 chain (v1 + v2 entries) and any embedded v2 SHA-384
        payload/link commitments, returning head & cumulative SHA-384 summary.
        """
        entries = self.load_entries()
        expected_prev_sha256 = self.genesis_prev_hash
        expected_prev_sha384 = GENESIS_SHA384
        chain_cum_sha384 = GENESIS_SHA384
        head_sha256 = self.genesis_prev_hash
        head_sha384 = GENESIS_SHA384
        head_index = 0

        for idx, entry in enumerate(entries):
            if not isinstance(entry, Mapping):
                raise StarbodyIntegrityError(f"Ledger entry at position {idx} is not a JSON object.")
            prev_h = str(entry.get("prev_hash", ""))
            if not hmac.compare_digest(prev_h, expected_prev_sha256):
                raise StarbodyIntegrityError(
                    f"Ledger chain broken at position {idx} (index={entry.get('index')}): prev_hash mismatch."
                )
            body_copy = {k: v for k, v in entry.items() if k != "entry_hash"}
            computed_sha256 = _canonical_v1_sha256_for_body(body_copy)
            recorded_sha256 = str(entry.get("entry_hash", ""))
            if not hmac.compare_digest(computed_sha256, recorded_sha256):
                raise StarbodyIntegrityError(
                    f"Ledger tamper/corruption at position {idx} (index={entry.get('index')}): SHA-256 mismatch."
                )

            if "prev_sha384" in entry:
                if not hmac.compare_digest(str(entry["prev_sha384"]), expected_prev_sha384):
                    raise StarbodyIntegrityError(
                        f"Ledger v2 prev_sha384 mismatch at position {idx} (index={entry.get('index')})."
                    )
            if "payload_sha384" in entry:
                actual_p384 = compute_digests(strict_json_bytes(entry.get("payload", {})))["sha384"]
                if not hmac.compare_digest(str(entry["payload_sha384"]), actual_p384):
                    raise StarbodyIntegrityError(
                        f"Ledger v2 payload_sha384 mismatch at position {idx} (index={entry.get('index')})."
                    )

            entry_sha384 = compute_entry_sha384(entry)
            chain_cum_sha384 = hashlib.sha384(
                f"{chain_cum_sha384}:{entry_sha384}".encode("ascii")
            ).hexdigest()
            expected_prev_sha256 = computed_sha256
            expected_prev_sha384 = entry_sha384
            head_sha256 = computed_sha256
            head_sha384 = entry_sha384
            head_index = int(entry.get("index", idx + 1))

        return {
            "chain_ok": True,
            "num_entries": len(entries),
            "head_index": head_index,
            "head_sha256": head_sha256,
            "head_sha384": head_sha384,
            "chain_cumulative_sha384": chain_cum_sha384,
        }

    def append_entry(
        self,
        entry_type: str,
        study_id: str,
        payload: Dict[str, Any],
        *,
        ledger_policy: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Appends a dual-hashed (v1 SHA-256 compatible + v2 SHA-384) ledger entry atomically."""
        if not self.ledger_path.exists():
            _atomic_write_json(self.ledger_path, [])
        status = self.verify_chain()
        entries = self.load_entries()
        payload_bytes = strict_json_bytes(payload)
        payload_sha384 = compute_digests(payload_bytes)["sha384"]

        entry_body: Dict[str, Any] = {
            "index": len(entries) + 1,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "entry_type": str(entry_type),
            "study_id": str(study_id),
            "prev_hash": status["head_sha256"],
            "prev_sha384": status["head_sha384"],
            "payload_sha384": payload_sha384,
            "payload": payload,
        }
        if ledger_policy is not None:
            entry_body["ledger_policy"] = str(ledger_policy)
        entry_body["entry_hash"] = _canonical_v1_sha256_for_body(entry_body)
        entries.append(entry_body)
        _atomic_write_json(self.ledger_path, entries)
        return entry_body


def read_head_summary(ledger_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Reads head SHA-256, SHA-384, and entry index from the first existing ledger candidate."""
    candidates: List[Path] = []
    if ledger_path is not None:
        candidates.append(Path(ledger_path))
    else:
        candidates.extend([
            Path("./smp_local_vault/ledger_smp_v1.json"),
            Path("./ledger_smp_v1.json"),
        ])

    for cand in candidates:
        if cand.exists():
            entries = StarbodyLedger(cand).load_entries()
            if not entries:
                return {
                    "ledger_head_sha256": GENESIS_SHA256,
                    "ledger_head_sha384": GENESIS_SHA384,
                    "ledger_entry_index": 0,
                }
            head = entries[-1]
            h256 = str(head.get("entry_hash", ""))
            if len(h256) != 64:
                raise StarbodyIntegrityError(f"Invalid ledger head entry_hash in {cand}")
            return {
                "ledger_head_sha256": h256,
                "ledger_head_sha384": compute_entry_sha384(head),
                "ledger_entry_index": int(head.get("index", len(entries))),
            }

    return {
        "ledger_head_sha256": GENESIS_SHA256,
        "ledger_head_sha384": GENESIS_SHA384,
        "ledger_entry_index": 0,
    }


def seal_ledger_checkpoint(
    ledger_path: Union[str, Path],
    signing_key: Any,
    output_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Verifies `ledger_path` without mutating it, constructs a canonical checkpoint summary,
    and signs it using ML-DSA-87 under context `b"starbody.ledger.v2.ml-dsa-87"`.
    """
    kp = load_private_key(signing_key)
    if getattr(kp, "alg", None) != "ml-dsa-87":
        raise StarbodyPolicyError(
            f"Ledger checkpoint sealing requires `ml-dsa-87`, got '{getattr(kp, 'alg', type(kp).__name__)}'."
        )

    status = StarbodyLedger(ledger_path).verify_chain()
    checkpoint_dict: Dict[str, Any] = {
        "checkpoint_version": "2.0.0",
        "context": LEDGER_CHECKPOINT_CONTEXT.decode("ascii"),
        "alg": "ml-dsa-87",
        "key_id": kp.key_id,
        "entry_count": int(status["num_entries"]),
        "head_index": int(status["head_index"]),
        "head_entry_hash_sha256": str(status["head_sha256"]),
        "head_entry_sha384": str(status["head_sha384"]),
        "chain_cumulative_sha384": str(status["chain_cumulative_sha384"]),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    cp_bytes = strict_json_bytes(checkpoint_dict)
    cp_sha384 = compute_digests(cp_bytes)["sha384"]
    signed = sign_payload(cp_bytes, kp, context=LEDGER_CHECKPOINT_CONTEXT, alg="ml-dsa-87")

    envelope: Dict[str, Any] = {
        "checkpoint": checkpoint_dict,
        "checkpoint_sha384": cp_sha384,
        "alg": "ml-dsa-87",
        "key_id": signed["key_id"],
        "signature_b64": base64.b64encode(signed["signature"]).decode("ascii"),
    }
    if output_path is not None:
        _atomic_write_json(Path(output_path), envelope)
    return envelope


def verify_ledger_checkpoint(
    ledger_path: Union[str, Path],
    checkpoint_or_path: Union[str, Path, Mapping[str, Any]],
    public_key: Any,
) -> Dict[str, Any]:
    """
    Verifies an ML-DSA-87 ledger checkpoint fail-closed against `ledger_path` and `public_key`.
    """
    status = StarbodyLedger(ledger_path).verify_chain()

    if isinstance(checkpoint_or_path, (str, Path)):
        cp_path = Path(checkpoint_or_path)
        if not cp_path.exists():
            raise StarbodyIntegrityError(f"Ledger checkpoint file not found: {cp_path}")
        envelope = strict_json_loads(cp_path.read_bytes())
    elif isinstance(checkpoint_or_path, Mapping):
        envelope = dict(checkpoint_or_path)
    else:
        raise StarbodyIntegrityError("Unsupported checkpoint_or_path type.")

    if not isinstance(envelope, Mapping) or not isinstance(envelope.get("checkpoint"), Mapping):
        raise StarbodyIntegrityError("Malformed ledger checkpoint envelope: missing `checkpoint` object.")

    checkpoint = dict(envelope["checkpoint"])
    if str(envelope.get("alg", "")) != "ml-dsa-87" or str(checkpoint.get("alg", "")) != "ml-dsa-87":
        raise StarbodyPolicyError("Ledger checkpoint algorithm must be `ml-dsa-87`.")
    if str(checkpoint.get("context", "")) != LEDGER_CHECKPOINT_CONTEXT.decode("ascii"):
        raise StarbodyPolicyError(
            f"Ledger checkpoint context mismatch: expected '{LEDGER_CHECKPOINT_CONTEXT.decode('ascii')}', "
            f"got '{checkpoint.get('context')}'."
        )

    cp_bytes = strict_json_bytes(checkpoint)
    actual_cp_sha384 = compute_digests(cp_bytes)["sha384"]
    if not hmac.compare_digest(actual_cp_sha384, str(envelope.get("checkpoint_sha384", ""))):
        raise StarbodySignatureError("Ledger checkpoint SHA-384 mismatch.")

    expected_key_id = str(envelope.get("key_id", ""))
    if not hmac.compare_digest(expected_key_id, str(checkpoint.get("key_id", ""))):
        raise StarbodySignatureError("Ledger checkpoint envelope key_id disagrees with checkpoint body.")

    try:
        sig_bytes = base64.b64decode(str(envelope.get("signature_b64", "")), validate=True)
    except Exception as exc:
        raise StarbodySignatureError(f"Malformed base64 signature in ledger checkpoint: {exc}") from exc

    verified_pub = verify_payload(
        cp_bytes,
        sig_bytes,
        public_key,
        context=LEDGER_CHECKPOINT_CONTEXT,
        alg="ml-dsa-87",
        expected_key_id=expected_key_id,
    )

    mismatches: List[str] = []
    if int(checkpoint.get("entry_count", -1)) != int(status["num_entries"]):
        mismatches.append(f"entry_count ({checkpoint.get('entry_count')} != {status['num_entries']})")
    if int(checkpoint.get("head_index", -1)) != int(status["head_index"]):
        mismatches.append(f"head_index ({checkpoint.get('head_index')} != {status['head_index']})")
    if not hmac.compare_digest(str(checkpoint.get("head_entry_hash_sha256", "")), str(status["head_sha256"])):
        mismatches.append("head_entry_hash_sha256")
    if not hmac.compare_digest(str(checkpoint.get("head_entry_sha384", "")), str(status["head_sha384"])):
        mismatches.append("head_entry_sha384")
    if not hmac.compare_digest(str(checkpoint.get("chain_cumulative_sha384", "")), str(status["chain_cumulative_sha384"])):
        mismatches.append("chain_cumulative_sha384")
    if mismatches:
        raise StarbodyIntegrityError(
            f"Ledger checkpoint does not match current ledger state: {', '.join(mismatches)}"
        )

    return {
        "checkpoint_valid": True,
        "chain_ok": True,
        "alg": verified_pub.alg,
        "key_id": verified_pub.key_id,
        "entry_count": int(status["num_entries"]),
        "head_index": int(status["head_index"]),
        "head_sha256": str(status["head_sha256"]),
        "head_sha384": str(status["head_sha384"]),
        "chain_cumulative_sha384": str(status["chain_cumulative_sha384"]),
    }
