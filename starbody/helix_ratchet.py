"""
Quantized Helical Ratchet Controller & Regulated Lineage Commits (`starbody.helix_ratchet`).

Converts a completed Open-Helix steering cycle into a discrete, signed `.starbody`
v2.0.0 delta cartridge governed by:
  - `DomainProfile` pitch and `E_perp` envelopes (`require_human_ratchet=True` enforced
    fail-closed for `healthcare` and `pharmacology`).
  - `MonotonicSequenceGuard` anti-replay monotonic lineage sequence checks.
  - `HumanAttestationBuilder` cryptographic human sign-off bound to `(domain_id,
    scope_id, sequence_num, delta_sha384)`.
  - Isolated `StarbodyLedger` hash-chained commit (`HELICAL_RATCHET_COMMIT`) and optional
    `starbody.vis_frame.v1` frame emission.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import hmac
import math
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Union

import torch

from starbody.attestation import HumanAttestationBuilder
from starbody.cartridge import verify_cartridge
from starbody.crypto import StarbodyIntegrityError, StarbodyPolicyError, compute_digests
from starbody.domains.profiles import compile_domain_cartridge, get_domain_profile
from starbody.ledger import StarbodyLedger
from starbody.manifold_guards import (
    PITCH_REGIME_CLOSED_LOOP,
    PITCH_REGIME_OPEN_HELIX,
    PITCH_REGIME_UNRAVELED,
)
from starbody.replay import MonotonicSequenceGuard
from starbody.vis_frame import build_vis_frame, oklch_vsup_encode, role_hue_for_name, verify_vis_frame

HELICAL_RATCHET_ATTESTATION_CONTEXT = b"starbody.helix.ratchet.v1"
HELICAL_RATCHET_RECORD_FORMAT = "starbody.helical_ratchet_attestation.v1"
HELICAL_RATCHET_LEDGER_ENTRY_TYPE = "HELICAL_RATCHET_COMMIT"

_PROTECTED_ROOT_LEDGER = (Path(__file__).resolve().parents[1] / "ledger_smp_v1.json").resolve()
_ALLOWED_COMMIT_REGIMES = frozenset({PITCH_REGIME_OPEN_HELIX, PITCH_REGIME_CLOSED_LOOP})


def compute_tensors_sha384(tensors: Mapping[str, torch.Tensor]) -> str:
    """Computes deterministic zero-pickle SHA-384 digest over tensor metadata and raw byte buffers."""
    if not tensors:
        raise ValueError("tensors mapping must be non-empty.")
    h = hashlib.sha384()
    for name in sorted(tensors.keys()):
        ten = tensors[name]
        if not isinstance(ten, torch.Tensor):
            raise TypeError(f"Expected torch.Tensor for key '{name}', got {type(ten).__name__}.")
        t_cpu = ten.detach().cpu().contiguous()
        header = f"{name}|{str(t_cpu.dtype)}|{tuple(t_cpu.shape)}|".encode("utf-8")
        h.update(header)
        raw_bytes = t_cpu.view(torch.uint8).reshape(-1).numpy().tobytes()
        h.update(raw_bytes)
    return h.hexdigest()


def build_ratchet_attestation_payload(
    *,
    domain_id: str,
    scope_id: str,
    sequence_num: int,
    pitch: float,
    e_perp_observed: float,
    secular_z: float,
    delta_sha384: str,
) -> Dict[str, Any]:
    """Builds canonical attestation artifact payload bound to a discrete helical ratchet delta."""
    return {
        "domain_id": str(domain_id).strip().lower(),
        "scope_id": str(scope_id),
        "sequence_num": int(sequence_num),
        "pitch": round(float(pitch), 6),
        "e_perp_observed": round(float(e_perp_observed), 6),
        "secular_z": round(float(secular_z), 6),
        "delta_sha384": str(delta_sha384).strip().lower(),
    }


@dataclass
class HelicalRatchetCommitReport:
    """Verified audit summary returned by `commit_helical_ratchet()`."""

    domain_id: str
    scope_id: str
    sequence_num: int
    cartridge_path: str
    cartridge_sha384: str
    manifest_sha384: str
    delta_sha384: str
    pitch: float
    regime: str
    e_perp_observed: float
    secular_z: float
    human_attestation_required: bool
    human_attestation_verified: bool
    human_signer_name: Optional[str]
    ledger_entry_index: Optional[int]
    ledger_head_sha384: Optional[str]
    vis_frame_sha384: Optional[str]
    vis_frame: Optional[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def commit_helical_ratchet(
    *,
    domain_id: str,
    scope_id: str,
    sequence_num: int,
    output_cartridge_path: Union[str, Path],
    manifest_spec: Mapping[str, Any],
    tensors: Mapping[str, torch.Tensor],
    domain_metadata: Mapping[str, Any],
    sequence_guard: MonotonicSequenceGuard,
    pitch: float,
    e_perp_observed: float,
    secular_z: float,
    regime: str = PITCH_REGIME_OPEN_HELIX,
    signing_key: Any = None,
    signing_profile: Optional[str] = None,
    attestation_record: Optional[Mapping[str, Any]] = None,
    attestation_public_key: Any = None,
    attestation_builder: Optional[HumanAttestationBuilder] = None,
    ledger_path: Optional[Union[str, Path]] = None,
    emit_vis_frame: bool = False,
    prev_vis_frame_sha384: Optional[str] = None,
    extra_receipt: Optional[Mapping[str, Any]] = None,
) -> HelicalRatchetCommitReport:
    """
    Executes a quantized secular ratchet commit:
      1. Enforces DomainProfile pitch, E_perp, and signature policies.
      2. Checks MonotonicSequenceGuard before side effects (no replay allowed).
      3. Enforces HumanAttestationBuilder verification when `require_human_ratchet=True`
         (mandatory for `healthcare` and `pharmacology`).
      4. Compiles a signed `.starbody` v2.0.0 cartridge delta, advances the monotonic sequence,
         records a `HELICAL_RATCHET_COMMIT` ledger entry, and optionally emits a `vis_frame.v1`.
    """
    profile = get_domain_profile(domain_id)
    scope_str = str(scope_id).strip()
    if not scope_str:
        raise ValueError("scope_id must be a non-empty string.")

    pitch_f = float(pitch)
    e_perp_f = float(e_perp_observed)
    secular_f = float(secular_z)
    if not (math.isfinite(pitch_f) and math.isfinite(e_perp_f) and math.isfinite(secular_f)):
        raise ValueError("pitch, e_perp_observed, and secular_z must be finite numbers.")
    if pitch_f < 0.0 or e_perp_f < 0.0:
        raise ValueError(f"pitch and e_perp_observed must be non-negative (got pitch={pitch_f}, e_perp={e_perp_f}).")

    regime_norm = str(regime).strip().upper()
    if regime_norm == PITCH_REGIME_UNRAVELED:
        raise StarbodyPolicyError("Cannot commit helical ratchet while regime is UNRAVELED.")
    if regime_norm not in _ALLOWED_COMMIT_REGIMES:
        raise StarbodyPolicyError(f"Invalid ratchet pitch regime {regime!r}.")
    if e_perp_f > profile.max_e_perp_budget:
        raise StarbodyPolicyError(
            f"Observed E_perp={e_perp_f:.6f} exceeds '{profile.domain_id}' budget {profile.max_e_perp_budget:.6f}."
        )
    if pitch_f > profile.max_pitch:
        raise StarbodyPolicyError(
            f"Helical pitch={pitch_f:.6f} exceeds '{profile.domain_id}' max_pitch={profile.max_pitch:.6f}."
        )
    if profile.require_signature and signing_key is None:
        raise StarbodyPolicyError(
            f"Domain '{profile.domain_id}' requires a cryptographic signing_key for ratchet commits."
        )

    seq_i = sequence_guard.check(scope_str, sequence_num)
    delta_sha384 = compute_tensors_sha384(tensors)

    if ledger_path is not None:
        resolved_ledger = Path(ledger_path).resolve()
        if resolved_ledger == _PROTECTED_ROOT_LEDGER:
            raise StarbodyPolicyError(
                "Refusing to append helical ratchet entries to protected root `ledger_smp_v1.json`; "
                "use an isolated project ledger path."
            )

    human_verified = False
    human_signer: Optional[str] = None
    if profile.require_human_ratchet or attestation_record is not None:
        if attestation_record is None or attestation_public_key is None:
            raise StarbodyPolicyError(
                f"Domain '{profile.domain_id}' enforces quantized ratchets (require_human_ratchet=True) "
                "and blocks unattested secular updates; supply `attestation_record` and `attestation_public_key`."
            )
        builder = attestation_builder or HumanAttestationBuilder(
            context=HELICAL_RATCHET_ATTESTATION_CONTEXT,
            regulation=f"Starbody Helical Ratchet Governance ({profile.domain_id})",
            record_format=HELICAL_RATCHET_RECORD_FORMAT,
        )
        ver_att = builder.verify_record(attestation_record, attestation_public_key)
        artifact = attestation_record.get("artifact")
        if not isinstance(artifact, Mapping):
            raise StarbodyIntegrityError("Helical ratchet attestation missing structured `artifact` payload.")
        art_dom = str(artifact.get("domain_id", "")).strip().lower()
        art_scope = str(artifact.get("scope_id", ""))
        art_seq_raw = artifact.get("sequence_num")
        if isinstance(art_seq_raw, bool) or not isinstance(art_seq_raw, int):
            raise StarbodyIntegrityError(f"Attestation artifact invalid sequence_num: {art_seq_raw!r}.")
        art_delta = str(artifact.get("delta_sha384", "")).strip().lower()
        if art_dom != profile.domain_id or art_scope != scope_str or int(art_seq_raw) != seq_i:
            raise StarbodyIntegrityError(
                "Helical ratchet attestation artifact mismatch against (domain_id, scope_id, sequence_num)."
            )
        if not hmac.compare_digest(art_delta, delta_sha384):
            raise StarbodyIntegrityError(
                "Helical ratchet attestation `delta_sha384` does not match candidate tensors."
            )
        human_verified = bool(ver_att.get("verified", False))
        human_signer = str(ver_att.get("human_signer_name") or "") or None

    receipt_dict: Dict[str, Any] = dict(extra_receipt) if extra_receipt is not None else {}
    receipt_dict["helical_ratchet"] = {
        "domain_id": profile.domain_id,
        "scope_id": scope_str,
        "sequence_num": seq_i,
        "pitch": round(pitch_f, 6),
        "regime": regime_norm,
        "e_perp_observed": round(e_perp_f, 6),
        "secular_z": round(secular_f, 6),
        "delta_sha384": delta_sha384,
        "human_attestation_required": bool(profile.require_human_ratchet),
        "human_attestation_verified": human_verified,
        "human_signer_name": human_signer,
    }

    compiled_path = compile_domain_cartridge(
        profile.domain_id,
        output_cartridge_path,
        manifest_spec,
        tensors,
        receipt_dict,
        domain_metadata=domain_metadata,
        signing_key=signing_key,
        ledger_path=ledger_path,
        signing_profile=signing_profile,
        enforce_signing_profile=bool(signing_profile is not None),
    )

    from starbody.cartridge import public_key_from_signing_key

    pub_k = public_key_from_signing_key(signing_key) if signing_key is not None else None
    verified_cart = verify_cartridge(
        compiled_path,
        public_key=pub_k,
        require_signature=bool(signing_key is not None),
    )
    archive_sha384 = compute_digests(compiled_path.read_bytes())["sha384"]

    ledger_idx: Optional[int] = None
    ledger_head_sha384: Optional[str] = None
    if ledger_path is not None:
        ledger_obj = StarbodyLedger(ledger_path)
        entry = ledger_obj.append_entry(
            entry_type=HELICAL_RATCHET_LEDGER_ENTRY_TYPE,
            study_id=f"helix:{profile.domain_id}:{scope_str}",
            payload={
                "domain_id": profile.domain_id,
                "scope_id": scope_str,
                "sequence_num": seq_i,
                "cartridge_sha384": archive_sha384,
                "manifest_sha384": verified_cart.manifest_sha384,
                "delta_sha384": delta_sha384,
                "pitch": round(pitch_f, 6),
                "regime": regime_norm,
                "e_perp_observed": round(e_perp_f, 6),
                "secular_z": round(secular_f, 6),
                "human_attestation_verified": human_verified,
                "human_signer_name": human_signer,
            },
        )
        ledger_idx = int(entry["index"])
        ledger_head_sha384 = ledger_obj.verify_chain()["head_sha384"]

    committed_seq = sequence_guard.commit(scope_str, seq_i)

    vis_frame_obj: Optional[Dict[str, Any]] = None
    vis_frame_sha384: Optional[str] = None
    if emit_vis_frame:
        anom = min(1.0, e_perp_f / max(profile.max_e_perp_budget, 1e-12))
        oklch = oklch_vsup_encode(anom, role_hue_for_name(profile.domain_id), 0.96)
        vis_frame_obj = build_vis_frame(
            turn_index=max(0, committed_seq - 1),
            scenario=f"helical_ratchet:{profile.domain_id}",
            nodes=[
                {
                    "id": scope_str,
                    "role": profile.domain_id,
                    "observability": "white_box",
                    "epistemic_confidence": 0.96,
                    "anomaly_energy": anom,
                    "oklch": list(oklch),
                    "pos_spectral": [
                        round(math.cos(pitch_f), 6),
                        round(math.sin(pitch_f), 6),
                        round(secular_f, 6),
                    ],
                }
            ],
            edges=[],
            metrics={
                "e_perp_observed": round(e_perp_f, 6),
                "e_perp_budget": round(profile.max_e_perp_budget, 6),
                "sequence_num": committed_seq,
                "human_attestation_verified": human_verified,
            },
            prev_frame_sha384=prev_vis_frame_sha384,
            helical_telemetry={
                "pitch": round(pitch_f, 6),
                "regime": regime_norm,
                "secular_z": round(secular_f, 6),
                "lineage_sequence": committed_seq,
                "human_attestation_verified": human_verified,
            },
        )
        verify_vis_frame(vis_frame_obj, expected_prev_sha384=prev_vis_frame_sha384)
        vis_frame_sha384 = str(vis_frame_obj["frame_sha384"])

    return HelicalRatchetCommitReport(
        domain_id=profile.domain_id,
        scope_id=scope_str,
        sequence_num=committed_seq,
        cartridge_path=str(compiled_path),
        cartridge_sha384=archive_sha384,
        manifest_sha384=verified_cart.manifest_sha384,
        delta_sha384=delta_sha384,
        pitch=round(pitch_f, 6),
        regime=regime_norm,
        e_perp_observed=round(e_perp_f, 6),
        secular_z=round(secular_f, 6),
        human_attestation_required=bool(profile.require_human_ratchet),
        human_attestation_verified=human_verified,
        human_signer_name=human_signer,
        ledger_entry_index=ledger_idx,
        ledger_head_sha384=ledger_head_sha384,
        vis_frame_sha384=vis_frame_sha384,
        vis_frame=vis_frame_obj,
    )


__all__ = [
    "HELICAL_RATCHET_ATTESTATION_CONTEXT",
    "HELICAL_RATCHET_LEDGER_ENTRY_TYPE",
    "HELICAL_RATCHET_RECORD_FORMAT",
    "HelicalRatchetCommitReport",
    "build_ratchet_attestation_payload",
    "commit_helical_ratchet",
    "compute_tensors_sha384",
]
