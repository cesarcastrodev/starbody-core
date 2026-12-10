"""
Core Human Identity Guard & Signed Attestation Envelopes (`starbody.attestation.v1`).

Provides:
  - `is_valid_human_identity`: hardens human signer checks against empty strings,
    invisible Unicode control/formatting spoofs (`Cf`/`Cc`/`Cs`), Cyrillic/Greek
    homoglyphs, leetspeak obfuscations, and non-human/AI agent tokens.
  - `HumanAttestationBuilder`: builds and verifies fail-closed cryptographic attestation
    envelopes with custom domain-separation contexts, meanings, SHA-384 artifact digests,
    and an optional `identity_verifier` callback for enterprise X.509 / OIDC PKI hooks.
"""

from __future__ import annotations

import base64
import binascii
from datetime import datetime, timezone
import hmac
from typing import AbstractSet, Any, Callable, Dict, Mapping, Optional
import unicodedata

from starbody.crypto import (
    HybridKeypair,
    StarbodyIntegrityError,
    StarbodyPolicyError,
    compute_digests,
    load_private_key,
    sign_payload,
    strict_json_bytes,
    verify_payload,
)


_NON_HUMAN_SIGNER_TOKENS = frozenset({
    "ai",
    "llm",
    "agent",
    "bot",
    "robot",
    "model",
    "auto",
    "automated",
    "system",
    "starbody",
    "claude",
    "gpt",
    "gemini",
    "autonomous",
    "admin",
    "administrator",
    "root",
    "superuser",
    "sysadmin",
    "service",
    "serviceaccount",
    "svc",
    "anonymous",
    "unknown",
    "guest",
    "nobody",
    "default",
})


_HOMOGLYPH_FOLD_TABLE = str.maketrans({
    # Cyrillic uppercase & lowercase confusables
    "\u0410": "a", "\u0430": "a",  # А, а
    "\u0412": "b", "\u0432": "b",  # В, в
    "\u0415": "e", "\u0435": "e",  # Е, е
    "\u0406": "i", "\u0456": "i",  # І, і
    "\u041a": "k", "\u043a": "k",  # К, к
    "\u041c": "m", "\u043c": "m",  # М, м
    "\u041d": "h", "\u043d": "h",  # Н, н
    "\u041e": "o", "\u043e": "o",  # О, о
    "\u0420": "p", "\u0440": "p",  # Р, р
    "\u0421": "c", "\u0441": "c",  # С, с
    "\u0422": "t", "\u0442": "t",  # Т, т
    "\u0423": "y", "\u0443": "y",  # У, у
    "\u0425": "x", "\u0445": "x",  # Х, х
    # Greek uppercase & lowercase confusables
    "\u0391": "a", "\u03b1": "a",  # Α, α
    "\u0392": "b", "\u03b2": "b",  # Β, β
    "\u0395": "e", "\u03b5": "e",  # Ε, ε
    "\u0397": "h", "\u03b7": "h",  # Η, η
    "\u0399": "i", "\u03b9": "i",  # Ι, ι
    "\u039a": "k", "\u03ba": "k",  # Κ, κ
    "\u039c": "m", "\u03bc": "m",  # Μ, μ
    "\u039d": "n",                 # Ν
    "\u039f": "o", "\u03bf": "o",  # Ο, ο
    "\u03a1": "p", "\u03c1": "p",  # Ρ, ρ
    "\u03a4": "t", "\u03c4": "t",  # Τ, τ
    "\u03a5": "u", "\u03c5": "u",  # Υ, υ
    "\u03a7": "x", "\u03c7": "x",  # Χ, χ
})

_LEET_FOLD_TABLE = str.maketrans({
    "0": "o",
    "1": "i",
    "3": "e",
    "4": "a",
    "5": "s",
    "7": "t",
})


def _strip_combining_marks(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def is_valid_human_identity(identity: Any) -> bool:
    """
    Validates that a purported signer string identifies a plausible human
    rather than an empty token, service account, Unicode confusable/zero-width spoof,
    or automated AI/agent label.
    """
    if not isinstance(identity, str):
        return False
    # Block invisible formatting / control / surrogate characters (\u200b, \u202e, NUL, etc.)
    if any(unicodedata.category(ch) in ("Cf", "Cc", "Cs") for ch in identity):
        return False

    nfkc = unicodedata.normalize("NFKC", identity)
    clean = " ".join(nfkc.strip().split())
    if len(clean) < 3 or not any(ch.isalpha() for ch in clean):
        return False

    stripped = _strip_combining_marks(clean)
    folded = stripped.translate(_HOMOGLYPH_FOLD_TABLE).lower()
    leet_folded = folded.translate(_LEET_FOLD_TABLE)

    for variant in (folded, leet_folded):
        tokens = [
            tok.strip(".,:;()[]{}<>_-/\"'")
            for tok in variant.replace("_", " ").replace("-", " ").replace(".", " ").split()
            if tok.strip(".,:;()[]{}<>_-/\"'")
        ]
        if not tokens:
            return False
        if variant in _NON_HUMAN_SIGNER_TOKENS:
            return False
        if any(tok in _NON_HUMAN_SIGNER_TOKENS for tok in tokens):
            return False
        for tok in tokens:
            tok_alpha = "".join(ch for ch in tok if ch.isalpha())
            if tok_alpha in _NON_HUMAN_SIGNER_TOKENS:
                return False
            if any(tok_alpha.startswith(prefix) and len(tok_alpha) <= 8 for prefix in ("gpt", "llm", "bot")):
                return False
        skeleton = "".join(ch for ch in variant if ch.isalnum())
        if skeleton in _NON_HUMAN_SIGNER_TOKENS:
            return False
        if any(skeleton.startswith(prefix) and len(skeleton) <= 8 for prefix in ("gpt", "llm", "bot")):
            return False
    return True


VALID_ATTESTATION_MEANINGS = frozenset({"review", "approval", "authorship", "responsibility"})
DEFAULT_ATTESTATION_CONTEXT = b"starbody.attestation.v1"


def _utc_iso_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class HumanAttestationBuilder:
    """
    Builds and verifies domain-separated signed human attestation envelopes
    over canonical JSON artifacts (`SHA-384` + `SHA-256` + ML-DSA-87 / ML-DSA-65 / Ed25519).
    """

    def __init__(
        self,
        *,
        context: bytes = DEFAULT_ATTESTATION_CONTEXT,
        regulation: str = "Starbody Human Attestation v1",
        record_format: str = "starbody.attestation.v1",
        valid_meanings: Optional[AbstractSet[str]] = None,
        identity_verifier: Optional[Callable[[str], bool]] = None,
        extra_manifestation_defaults: Optional[Mapping[str, Any]] = None,
    ) -> None:
        if not isinstance(context, (bytes, bytearray)):
            raise ValueError("context must be bytes or bytearray.")
        ctx_bytes = bytes(context)
        if not (1 <= len(ctx_bytes) <= 255) or b"\x00" in ctx_bytes:
            raise ValueError("context must be 1..255 NUL-free bytes.")
        self.context = ctx_bytes
        self.regulation = str(regulation)
        self.record_format = str(record_format)
        self.valid_meanings = frozenset(
            str(m).strip().lower() for m in (valid_meanings or VALID_ATTESTATION_MEANINGS)
        )
        self._identity_verifier = identity_verifier
        self._extra_defaults = dict(extra_manifestation_defaults or {})

    def _check_identity(self, identity: Any) -> bool:
        if not isinstance(identity, str):
            return False
        if any(unicodedata.category(ch) in ("Cf", "Cc", "Cs") for ch in identity):
            return False
        if not identity.strip():
            return False
        if self._identity_verifier is not None:
            return bool(self._identity_verifier(identity))
        return is_valid_human_identity(identity)

    def build_and_sign_record(
        self,
        artifact_payload: Mapping[str, Any],
        *,
        human_signer_name: str,
        signer_role: str,
        signing_meaning: str,
        signing_key: Any,
        alg: Optional[str] = None,
        extra_manifestation: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Builds a canonical attestation manifestation and signs both manifestation and artifact."""
        if not self._check_identity(human_signer_name):
            raise StarbodyPolicyError(
                f"Attestation requires a valid human signer identity; got '{human_signer_name}'."
            )
        role_clean = str(signer_role).strip()
        if not role_clean:
            raise StarbodyPolicyError("Signer role must be non-empty.")

        meaning_clean = str(signing_meaning).strip().lower()
        if meaning_clean not in self.valid_meanings:
            raise StarbodyPolicyError(
                f"Invalid attestation signing_meaning '{signing_meaning}'; "
                f"must be one of {sorted(self.valid_meanings)}."
            )

        artifact_dict = dict(artifact_payload)
        artifact_bytes = strict_json_bytes(artifact_dict)
        art_dig = compute_digests(artifact_bytes)

        manifestation: Dict[str, Any] = {"regulation": self.regulation}
        manifestation.update(self._extra_defaults)
        if extra_manifestation is not None:
            manifestation.update(dict(extra_manifestation))
        manifestation.update({
            "human_signer_name": " ".join(human_signer_name.strip().split()),
            "signer_role": role_clean,
            "signing_meaning": meaning_clean,
            "signed_at_utc": _utc_iso_now(),
            "artifact_sha384": art_dig["sha384"],
            "artifact_sha256": art_dig["sha256"],
        })

        kp = load_private_key(signing_key, alg=alg)
        if isinstance(kp, HybridKeypair):
            target_alg = (alg or "ml-dsa-87").strip().lower()
            kp = kp.ed25519 if target_alg == "ed25519" else kp.ml_dsa_87
        sign_target = {"manifestation": manifestation, "artifact": artifact_dict}
        signed = sign_payload(
            strict_json_bytes(sign_target),
            kp,
            context=self.context,
            alg=kp.alg,
        )
        return {
            "record_format": self.record_format,
            "context": self.context.decode("ascii"),
            "alg": signed["alg"],
            "key_id": signed["key_id"],
            "manifestation": manifestation,
            "artifact": artifact_dict,
            "signature_b64": base64.b64encode(signed["signature"]).decode("ascii"),
        }

    def verify_record(self, envelope: Mapping[str, Any], public_key: Any) -> Dict[str, Any]:
        """Verifies attestation envelope format, context, human signer, SHA-384 digest, and signature fail-closed."""
        if envelope.get("record_format") != self.record_format:
            raise StarbodyPolicyError("Unsupported attestation record format.")
        if "context" in envelope and envelope.get("context") != self.context.decode("ascii"):
            raise StarbodyPolicyError(
                f"Attestation context mismatch: expected '{self.context.decode('ascii')}', "
                f"got '{envelope.get('context')}'."
            )
        manifestation = envelope.get("manifestation")
        artifact = envelope.get("artifact")
        if not isinstance(manifestation, Mapping) or not isinstance(artifact, Mapping):
            raise StarbodyIntegrityError("Attestation record missing `manifestation` or `artifact` object.")

        signer = str(manifestation.get("human_signer_name", ""))
        if not self._check_identity(signer):
            raise StarbodyPolicyError(f"Invalid attestation human signer '{signer}'.")
        meaning = str(manifestation.get("signing_meaning", "")).strip().lower()
        if meaning not in self.valid_meanings:
            raise StarbodyPolicyError(f"Invalid attestation signing_meaning '{meaning}'.")

        art_dig = compute_digests(strict_json_bytes(dict(artifact)))
        if not hmac.compare_digest(art_dig["sha384"], str(manifestation.get("artifact_sha384", ""))):
            raise StarbodyIntegrityError("Attestation artifact_sha384 tamper mismatch.")

        try:
            sig_bytes = base64.b64decode(str(envelope.get("signature_b64", "")), validate=True)
        except (binascii.Error, ValueError) as exc:
            raise StarbodyIntegrityError(f"Malformed attestation signature_b64: {exc}") from exc

        alg = str(envelope.get("alg", "")) or None
        key_id = str(envelope.get("key_id", "")) or None
        sign_target = strict_json_bytes({"manifestation": dict(manifestation), "artifact": dict(artifact)})
        lk = verify_payload(
            sign_target,
            sig_bytes,
            public_key,
            context=self.context,
            alg=alg,
            expected_key_id=key_id,
        )
        return {
            "verified": True,
            "alg": lk.alg,
            "key_id": lk.key_id,
            "human_signer_name": signer,
            "signing_meaning": meaning,
            "artifact_sha384": art_dig["sha384"],
        }


__all__ = [
    "DEFAULT_ATTESTATION_CONTEXT",
    "HumanAttestationBuilder",
    "VALID_ATTESTATION_MEANINGS",
    "is_valid_human_identity",
]
