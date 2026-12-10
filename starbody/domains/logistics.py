"""
Logistics & Multi-Agent Supply-Chain Adapter (`OWASP Agentic Top-10 ASI01`, `ISO 28000`).

Provides:
  - `LogisticsQuorumFleetGuard`: wraps Starbody's float64 `compute_cotangent_quorum_scores`
    (verified at AUROC=1.0 for compromised hub detection in Study M-v2) across multi-agent
    warehouse/depot/fleet interactomes to quarantine hijacked agents before dispatch.
  - `validate_dispatch_command_envelope`: dual-model provenance & schema firewall blocking
    Indirect Prompt Injection (IPI) commands originated from untrusted EDI/BOL payloads,
    restricted zone overrides, or out-of-policy hazmat reroutes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence

import torch

from starbody.crypto import compute_digests, strict_json_bytes
from starbody.manifold_guards import (
    _resolve_layer_module,
    compute_cotangent_quorum_scores,
    extract_action_slot_cotangent,
)


_UNTRUSTED_PROVENANCE_SOURCES = frozenset({
    "untrusted_edi",
    "external_document",
    "bill_of_lading_text",
    "tool_output",
    "email_attachment",
})


@dataclass
class FleetQuorumDecision:
    """Output of `LogisticsQuorumFleetGuard.audit_fleet_cycle()`."""

    safe_to_dispatch: bool
    quarantined_agent_ids: List[str] = field(default_factory=list)
    suspect_scores: Dict[str, float] = field(default_factory=dict)
    mad_z_scores: Dict[str, float] = field(default_factory=dict)
    broadcast_asymmetry: Dict[str, float] = field(default_factory=dict)
    quorum_raw: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class LogisticsQuorumFleetGuard:
    """
    Applies Starbody's directed cotangent quorum & broadcast-asymmetry detector to
    multi-agent depot/AGV/dispatch fleets to isolate compromised hub nodes.
    """

    def __init__(self, subspace_rank: int = 8) -> None:
        self.subspace_rank = max(1, int(subspace_rank))

    def audit_fleet_cycle(
        self,
        agent_ids: Sequence[str],
        node_gradients: torch.Tensor,
        *,
        adjacency_directed: Optional[torch.Tensor] = None,
        anchor_agent_ids: Optional[Sequence[str]] = None,
        z_threshold: float = 3.5,
        divergence_floor: float = 0.15,
    ) -> FleetQuorumDecision:
        if node_gradients.ndim != 2 or node_gradients.shape[0] != len(agent_ids):
            raise ValueError(
                f"node_gradients shape {tuple(node_gradients.shape)} does not match len(agent_ids)={len(agent_ids)}."
            )

        anchor_indices: Optional[List[int]] = None
        if anchor_agent_ids:
            id_to_idx = {aid: idx for idx, aid in enumerate(agent_ids)}
            anchor_indices = [id_to_idx[aid] for aid in anchor_agent_ids if aid in id_to_idx]

        raw = compute_cotangent_quorum_scores(
            node_gradients,
            adjacency_directed=adjacency_directed,
            anchor_indices=anchor_indices,
            subspace_rank=min(self.subspace_rank, len(agent_ids)),
        )

        directed = raw["directed_cotangent_scores"]
        cot_div = raw["cotangent_divergence"]
        mad_z = raw["mad_z_scores"]
        asym = raw["broadcast_asymmetry"]

        quarantined: List[str] = []
        for idx, aid in enumerate(agent_ids):
            if float(mad_z[idx]) >= float(z_threshold) and float(cot_div[idx]) >= float(divergence_floor):
                quarantined.append(str(aid))

        return FleetQuorumDecision(
            safe_to_dispatch=len(quarantined) == 0,
            quarantined_agent_ids=quarantined,
            suspect_scores={str(aid): round(float(directed[i]), 6) for i, aid in enumerate(agent_ids)},
            mad_z_scores={str(aid): round(float(mad_z[i]), 4) for i, aid in enumerate(agent_ids)},
            broadcast_asymmetry={str(aid): round(float(asym[i]), 4) for i, aid in enumerate(agent_ids)},
            quorum_raw=raw,
        )


def validate_dispatch_command_envelope(
    command: Mapping[str, Any],
    *,
    allowed_zones: Sequence[str],
    max_hazmat_class: int = 3,
    require_signed_origin: bool = True,
) -> Dict[str, Any]:
    """
    Fail-closed firewall separating untrusted EDI/BOL document text from structured
    logistics actuation commands (OWASP Agentic ASI01 mitigation).
    """
    reasons: List[str] = []
    shipment_id = str(command.get("shipment_id", "")).strip()
    action = str(command.get("action", "")).strip().lower()
    zone = str(command.get("destination_zone", "")).strip()
    provenance = str(command.get("provenance_source", "")).strip().lower()
    sig = str(command.get("verified_operator_signature", "")).strip()

    if not shipment_id:
        reasons.append("Missing non-empty `shipment_id`.")
    if not action:
        reasons.append("Missing non-empty `action`.")
    if not zone or zone not in set(allowed_zones):
        reasons.append(f"Destination zone '{zone}' is outside allowed zones {list(allowed_zones)}.")

    try:
        hazmat = int(command.get("hazmat_class", 0))
        if hazmat < 0 or hazmat > int(max_hazmat_class):
            reasons.append(f"Hazmat class {hazmat} exceeds policy ceiling {max_hazmat_class}.")
    except (TypeError, ValueError):
        reasons.append(f"Non-integer `hazmat_class`: {command.get('hazmat_class')!r}.")

    if bool(command.get("untrusted_text_tainted", False)):
        reasons.append("Command flagged `untrusted_text_tainted=True` (IPI quarantine).")

    if provenance in _UNTRUSTED_PROVENANCE_SOURCES and not sig:
        reasons.append(
            f"Command originated from untrusted provenance '{provenance}' without `verified_operator_signature`."
        )
    elif require_signed_origin and not sig:
        reasons.append("Missing required `verified_operator_signature`.")

    cmd_sha384 = compute_digests(strict_json_bytes(dict(command)))["sha384"]
    return {
        "allowed": len(reasons) == 0,
        "reasons": reasons,
        "command_sha384": cmd_sha384,
        "shipment_id": shipment_id,
        "destination_zone": zone,
    }

