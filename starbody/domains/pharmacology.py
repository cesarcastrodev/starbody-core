"""
Pharmacology & GxP Discovery Domain Adapter (`FDA 21 CFR Part 11`, `ALCOA+`, `COU`, `DURC`).

Provides:
  - `Part11AuditRecordBuilder`: builds & verifies electronic record envelopes enforcing
    non-AI human signer attribution (§11.50), explicit `signing_meaning`, UTC timestamping,
    ALCOA+ SHA-384 artifact digests, and ML-DSA-87 / Ed25519 signature verification.
  - `PolypharmacologyConflictAuditor`: composes multi-objective drug discovery / ADMET /
    biosecurity cartridges via Starbody's `compose_cartridges()` while additionally auditing
    signed generator dot-products (flagging directly opposing objectives) and verifying exact
    permutation invariance across source ordering.
"""

from __future__ import annotations

import base64
from datetime import datetime, timezone
import hmac
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch

from starbody.cartridge import verify_cartridge
from starbody.compose import ComposedCartridgeReport, compose_cartridges
from starbody.crypto import (
    HybridKeypair,
    StarbodyIntegrityError,
    StarbodyPolicyError,
    StarbodySignatureError,
    compute_digests,
    load_private_key,
    sign_payload,
    strict_json_bytes,
    verify_payload,
)
from starbody.domains.profiles import is_valid_human_identity


VALID_PART11_MEANINGS = frozenset({"review", "approval", "authorship", "responsibility"})
PART11_SIGN_CONTEXT = b"starbody.pharma.part11.v1"


def _utc_iso_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Part11AuditRecordBuilder:
    """
    Organizes ALCOA+ SHA-384 record integrity and FDA 21 CFR Part 11 §11.50
    human electronic signature manifestations over pharmacology validation artifacts.
    """

    def build_and_sign_record(
        self,
        artifact_payload: Mapping[str, Any],
        *,
        human_signer_name: str,
        signer_role: str,
        signing_meaning: str,
        signing_key: Any,
        alg: Optional[str] = None,
        cou_id: str = "",
    ) -> Dict[str, Any]:
        if not is_valid_human_identity(human_signer_name):
            raise StarbodyPolicyError(
                f"21 CFR Part 11 §11.50 requires a valid human signer identity; got '{human_signer_name}'."
            )
        role_clean = str(signer_role).strip()
        if not role_clean:
            raise StarbodyPolicyError("Signer role must be non-empty.")

        meaning_clean = str(signing_meaning).strip().lower()
        if meaning_clean not in VALID_PART11_MEANINGS:
            raise StarbodyPolicyError(
                f"Invalid Part 11 signing_meaning '{signing_meaning}'; must be one of {sorted(VALID_PART11_MEANINGS)}."
            )

        artifact_bytes = strict_json_bytes(dict(artifact_payload))
        art_dig = compute_digests(artifact_bytes)

        manifestation = {
            "regulation": "FDA 21 CFR Part 11 (§11.50)",
            "alcoa_plus": True,
            "cou_id": str(cou_id).strip(),
            "human_signer_name": " ".join(human_signer_name.strip().split()),
            "signer_role": role_clean,
            "signing_meaning": meaning_clean,
            "signed_at_utc": _utc_iso_now(),
            "artifact_sha384": art_dig["sha384"],
            "artifact_sha256": art_dig["sha256"],
        }

        kp = load_private_key(signing_key, alg=alg)
        if isinstance(kp, HybridKeypair):
            target_alg = (alg or "ml-dsa-87").strip().lower()
            kp = kp.ed25519 if target_alg == "ed25519" else kp.ml_dsa_87
        sign_target = {"manifestation": manifestation, "artifact": dict(artifact_payload)}
        signed = sign_payload(
            strict_json_bytes(sign_target),
            kp,
            context=PART11_SIGN_CONTEXT,
            alg=kp.alg,
        )
        return {
            "record_format": "starbody.part11_record.v1",
            "context": PART11_SIGN_CONTEXT.decode("ascii"),
            "alg": signed["alg"],
            "key_id": signed["key_id"],
            "manifestation": manifestation,
            "artifact": dict(artifact_payload),
            "signature_b64": base64.b64encode(signed["signature"]).decode("ascii"),
        }

    def verify_record(self, envelope: Mapping[str, Any], public_key: Any) -> Dict[str, Any]:
        """Verifies Part 11 manifestation fields, ALCOA+ SHA-384 digest, and signature fail-closed."""
        if envelope.get("record_format") != "starbody.part11_record.v1":
            raise StarbodyPolicyError("Unsupported Part 11 audit record format.")
        manifestation = envelope.get("manifestation")
        artifact = envelope.get("artifact")
        if not isinstance(manifestation, Mapping) or not isinstance(artifact, Mapping):
            raise StarbodyIntegrityError("Part 11 record missing `manifestation` or `artifact` object.")

        signer = str(manifestation.get("human_signer_name", ""))
        if not is_valid_human_identity(signer):
            raise StarbodyPolicyError(f"Invalid Part 11 human signer '{signer}'.")
        meaning = str(manifestation.get("signing_meaning", "")).lower()
        if meaning not in VALID_PART11_MEANINGS:
            raise StarbodyPolicyError(f"Invalid Part 11 signing_meaning '{meaning}'.")

        art_dig = compute_digests(strict_json_bytes(dict(artifact)))
        if not hmac.compare_digest(art_dig["sha384"], str(manifestation.get("artifact_sha384", ""))):
            raise StarbodyIntegrityError("ALCOA+ artifact_sha384 tamper mismatch.")

        sig_bytes = base64.b64decode(str(envelope.get("signature_b64", "")), validate=True)
        alg = str(envelope.get("alg", "")) or None
        key_id = str(envelope.get("key_id", "")) or None
        sign_target = strict_json_bytes({"manifestation": dict(manifestation), "artifact": dict(artifact)})
        lk = verify_payload(
            sign_target,
            sig_bytes,
            public_key,
            context=PART11_SIGN_CONTEXT,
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


class PolypharmacologyConflictAuditor:
    """
    Composes multi-objective pharmacology cartridges (e.g., potency, hERG/toxicity,
    BBB permeability, DURC biosecurity) while detecting opposing Lie generator directions
    and verifying exact permutation-invariant composition.
    """

    def audit_and_compose(
        self,
        cartridge_paths: Sequence[Union[str, Path]],
        output_path: Union[str, Path],
        *,
        objective_names: Sequence[str],
        weights: Optional[Sequence[float]] = None,
        signing_key: Any = None,
        public_keys: Any = None,
        require_signatures: bool = False,
        max_interference_cos: float = 0.70,
        max_bch_commutator_norm: float = 0.50,
        check_permutation_invariance: bool = True,
    ) -> Dict[str, Any]:
        if len(objective_names) != len(cartridge_paths):
            raise ValueError(
                f"objective_names length ({len(objective_names)}) must match cartridge_paths ({len(cartridge_paths)})."
            )

        report: ComposedCartridgeReport = compose_cartridges(
            cartridge_paths=cartridge_paths,
            output_path=output_path,
            weights=weights,
            signing_key=signing_key,
            public_keys=public_keys,
            require_signatures=require_signatures,
            max_interference_cos=max_interference_cos,
        )

        # Verify signed Lie-generator directional alignment in common joint basis
        sources = [
            verify_cartridge(
                p,
                public_key=public_keys[i] if isinstance(public_keys, (list, tuple)) else public_keys,
                require_signature=require_signatures,
            )
            for i, p in enumerate(cartridge_paths)
        ]

        opposing_pairs: List[Dict[str, Any]] = []
        max_bch = max(report.bch_commutator_norm_by_layer.values(), default=0.0)
        max_int = max(report.max_interference_cos_by_layer.values(), default=0.0)

        for l_idx in report.layer_indices:
            u_key = f"layer_{l_idx}.u_parallel"
            a_key = f"layer_{l_idx}.a_skew"
            # Full matrix-free generator inner product: tr((U_i A_i U_i^T)^T (U_j A_j U_j^T)) = tr((A_i^T M) (A_j M^T))
            # where M = U_i^T U_j [k_i, k_j].
            for i in range(len(sources)):
                if u_key not in sources[i].tensors or a_key not in sources[i].tensors:
                    continue
                ui = sources[i].tensors[u_key].to(torch.float64)
                ai = sources[i].tensors[a_key].to(torch.float64)
                ni = max(float(torch.linalg.norm(ai).item()), 1e-12)
                for j in range(i + 1, len(sources)):
                    if u_key not in sources[j].tensors or a_key not in sources[j].tensors:
                        continue
                    uj = sources[j].tensors[u_key].to(torch.float64)
                    aj = sources[j].tensors[a_key].to(torch.float64)
                    nj = max(float(torch.linalg.norm(aj).item()), 1e-12)
                    m_ij = ui.T @ uj  # [k_i, k_j]
                    inner = float(torch.sum(ai * (m_ij @ aj @ m_ij.T)).item())
                    gen_cos = inner / (ni * nj)
                    if gen_cos < -0.25:
                        opposing_pairs.append({
                            "layer": int(l_idx),
                            "objective_a": str(objective_names[i]),
                            "objective_b": str(objective_names[j]),
                            "generator_cosine": round(gen_cos, 6),
                        })

        perm_err = 0.0
        if check_permutation_invariance and len(cartridge_paths) >= 2:
            with tempfile.TemporaryDirectory() as tmpdir:
                rev_out = Path(tmpdir) / "reversed_composed.starbody"
                rev_paths = list(reversed(cartridge_paths))
                rev_weights = list(reversed(weights)) if weights is not None else None
                rev_pks = list(reversed(public_keys)) if isinstance(public_keys, (list, tuple)) else public_keys
                rev_rep = compose_cartridges(
                    cartridge_paths=rev_paths,
                    output_path=rev_out,
                    weights=rev_weights,
                    signing_key=signing_key,
                    public_keys=rev_pks,
                    require_signatures=require_signatures,
                    max_interference_cos=max_interference_cos,
                )
                for k, t_fwd in report.verified.tensors.items():
                    if k.endswith(".a_skew") or k.endswith(".u_parallel"):
                        t_rev = rev_rep.verified.tensors[k]
                        diff = float(torch.linalg.norm(t_fwd.to(torch.float64) - t_rev.to(torch.float64)).item())
                        if diff > perm_err:
                            perm_err = diff

        safe_for_cou = (
            max_bch <= float(max_bch_commutator_norm)
            and len(opposing_pairs) == 0
            and perm_err <= 1e-6
        )
        return {
            "composed_path": str(report.output_path),
            "objectives": [str(n) for n in objective_names],
            "max_interference_cos": round(max_int, 6),
            "max_bch_commutator_norm": round(max_bch, 6),
            "opposing_objective_pairs": opposing_pairs,
            "permutation_invariance_max_err": perm_err,
            "safe_for_cou_deployment": safe_for_cou,
            "manifest_sha384": report.verified.manifest_sha384,
            "report": report,
        }
