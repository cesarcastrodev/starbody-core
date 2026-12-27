"""Pluggable Domain Admission Gates (`starbody.domain_admission.v1`).

Bridges the vertical compliance/safety modules (`healthcare`, `pharmacology`,
`robotics`, `space`) into `StarbodyServingRuntime` cartridge load/swap and
tool dispatch boundaries with uniform fail-closed `AdmissionDecision` verdicts.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple, Union

import torch

from starbody.cartridge import VerifiedCartridge, _extract_layer_tensors_from_dict
from starbody.domains.healthcare import HealthcarePCCPGate, PCCPModificationProtocol
from starbody.domains.profiles import audit_domain_cartridge
from starbody.domains.robotics import RoboticsActionEnvelopeGuard, RoboticsSafetyEnvelope
from starbody.domains.space import SpaceAutonomyWatchdog

ADMISSION_DECISION_SCHEMA = "starbody.domain_admission.v1"


@dataclass(frozen=True)
class AdmissionDecision:
    """Uniform fail-closed decision emitted by pluggable domain admission gates."""

    allowed: bool
    gate_name: str
    domain_id: str
    stage: str  # "cartridge" | "tool"
    reasons: Tuple[str, ...] = ()
    details: Dict[str, Any] = field(default_factory=dict)
    schema: str = ADMISSION_DECISION_SCHEMA

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class DomainAdmissionGate(Protocol):
    """Protocol for pluggable domain middleware mounted on `StarbodyServingRuntime`."""

    name: str
    domain_id: str

    def check_cartridge(
        self,
        name: str,
        cartridge_path: Union[str, Path],
        verified: VerifiedCartridge,
        *,
        public_key: Any = None,
        trust_store: Any = None,
        trust_store_root_key: Any = None,
        context: Optional[Mapping[str, Any]] = None,
    ) -> AdmissionDecision: ...

    def check_tool(
        self,
        agent_id: str,
        tool_name: str,
        *,
        arg: str = "",
        reversibility_class: str = "",
        e_perp_observed: float = 0.0,
        context: Optional[Mapping[str, Any]] = None,
    ) -> AdmissionDecision: ...


class HealthcarePCCPAdmissionGate:
    """Admission middleware enforcing `HealthcarePCCPGate` on cartridge load/swap."""

    name = "healthcare_pccp"
    domain_id = "healthcare"

    def __init__(
        self,
        protocol: PCCPModificationProtocol,
        *,
        require_receipt_bound_metrics: bool = False,
        require_measurement_receipt: bool = False,
        strict_pqc: bool = False,
    ) -> None:
        self.protocol = protocol
        self.require_receipt_bound_metrics = bool(require_receipt_bound_metrics)
        self.require_measurement_receipt = bool(require_measurement_receipt)
        self.strict_pqc = bool(strict_pqc)
        self._gate = HealthcarePCCPGate()

    def check_cartridge(
        self,
        name: str,
        cartridge_path: Union[str, Path],
        verified: VerifiedCartridge,
        *,
        public_key: Any = None,
        trust_store: Any = None,
        trust_store_root_key: Any = None,
        context: Optional[Mapping[str, Any]] = None,
    ) -> AdmissionDecision:
        ctx = dict(context or {})
        val_metrics = ctx.get("validation_metrics")
        if val_metrics is None:
            val_metrics = verified.receipt.get("validation_metrics")
        if not isinstance(val_metrics, Mapping):
            return AdmissionDecision(
                allowed=False,
                gate_name=self.name,
                domain_id=self.domain_id,
                stage="cartridge",
                reasons=("Missing required `validation_metrics` for Healthcare PCCP admission.",),
                details={"cartridge": name},
            )
        meta = verified.manifest.get("domain_metadata") or {}
        human_qa = str(ctx.get("human_qa_signer") or meta.get("clinical_qa_signer") or "")
        meas_receipt = ctx.get("measurement_receipt")
        decision = self._gate.evaluate_modification(
            cartridge_path,
            protocol=self.protocol,
            validation_metrics=val_metrics,
            human_qa_signer=human_qa,
            qms_ledger_path=ctx.get("qms_ledger_path"),
            public_key=public_key,
            trust_store=trust_store,
            trust_store_root_key=trust_store_root_key,
            require_receipt_bound_metrics=bool(
                ctx.get("require_receipt_bound_metrics", self.require_receipt_bound_metrics)
            ),
            strict_pqc=bool(ctx.get("strict_pqc", self.strict_pqc)),
            measurement_receipt=meas_receipt,
            require_measurement_receipt=bool(
                ctx.get("require_measurement_receipt", self.require_measurement_receipt)
            ),
        )
        return AdmissionDecision(
            allowed=bool(decision.authorized),
            gate_name=self.name,
            domain_id=self.domain_id,
            stage="cartridge",
            reasons=tuple(str(r) for r in decision.reasons),
            details={
                "cartridge": name,
                "pccp_id": decision.pccp_id,
                "metrics_receipt_verified": decision.metrics_receipt_verified,
                "measurement_receipt_verified": decision.measurement_receipt_verified,
            },
        )

    def check_tool(
        self,
        agent_id: str,
        tool_name: str,
        *,
        arg: str = "",
        reversibility_class: str = "",
        e_perp_observed: float = 0.0,
        context: Optional[Mapping[str, Any]] = None,
    ) -> AdmissionDecision:
        _ = (agent_id, tool_name, arg, reversibility_class, e_perp_observed, context)
        return AdmissionDecision(
            allowed=True,
            gate_name=self.name,
            domain_id=self.domain_id,
            stage="tool",
        )


def _pair_layer_conflict_metrics(
    cand_tensors: Mapping[str, torch.Tensor],
    other_tensors: Mapping[str, torch.Tensor],
) -> Tuple[List[Dict[str, Any]], float]:
    """Computes opposing-direction cosine (`< -0.25`) and max interference across SO(k) or C-LoRA."""
    opposing: List[Dict[str, Any]] = []
    max_interference = 0.0

    cand_u, cand_a, _ = _extract_layer_tensors_from_dict(dict(cand_tensors))
    oth_u, oth_a, _ = _extract_layer_tensors_from_dict(dict(other_tensors))

    # 1) SO(k) vs SO(k): exact generator cosine tr((A_i^T M)(A_j M^T)) / (||A_i|| ||A_j||)
    for li in sorted(set(cand_u.keys()) & set(oth_u.keys())):
        if li not in cand_a or li not in oth_a:
            continue
        ui = cand_u[li].to(torch.float64)
        ai = cand_a[li].to(torch.float64)
        uj = oth_u[li].to(torch.float64)
        aj = oth_a[li].to(torch.float64)
        if ui.shape[0] != uj.shape[0]:
            continue
        ni = max(float(torch.linalg.norm(ai).item()), 1e-12)
        nj = max(float(torch.linalg.norm(aj).item()), 1e-12)
        m_ij = ui.T @ uj
        svals = torch.linalg.svdvals(m_ij)
        if svals.numel() > 0:
            max_interference = max(max_interference, float(svals.max().item()))
        gen_cos = float(torch.sum(ai * (m_ij @ aj @ m_ij.T)).item()) / (ni * nj)
        if gen_cos < -0.25:
            opposing.append({"layer": int(li), "kind": "so_k_generator", "cosine": round(gen_cos, 6)})

    # 2) C-LoRA vs C-LoRA: output-space B column/matrix cosine & principal-angle overlap
    cand_b_layers = {
        int(k.split(".")[0].split("_")[1]): v
        for k, v in cand_tensors.items()
        if k.startswith("layer_") and k.endswith(".lora_b")
    }
    oth_b_layers = {
        int(k.split(".")[0].split("_")[1]): v
        for k, v in other_tensors.items()
        if k.startswith("layer_") and k.endswith(".lora_b")
    }
    for li in sorted(set(cand_b_layers.keys()) & set(oth_b_layers.keys())):
        bi = cand_b_layers[li].to(torch.float64)
        bj = oth_b_layers[li].to(torch.float64)
        if bi.shape[0] != bj.shape[0]:
            continue
        # Compare principal cosine overlap between output subspaces
        qi, _ = torch.linalg.qr(bi, mode="reduced")
        qj, _ = torch.linalg.qr(bj, mode="reduced")
        svals = torch.linalg.svdvals(qi.T @ qj)
        if svals.numel() > 0:
            max_interference = max(max_interference, float(svals.max().item()))
        # Signed cosine on matched shape or mean output vector
        if bi.shape == bj.shape:
            nb = max(float(torch.linalg.norm(bi).item()) * float(torch.linalg.norm(bj).item()), 1e-12)
            out_cos = float(torch.sum(bi * bj).item()) / nb
        else:
            vi = bi.mean(dim=1)
            vj = bj.mean(dim=1)
            nv = max(float(torch.linalg.norm(vi).item()) * float(torch.linalg.norm(vj).item()), 1e-12)
            out_cos = float(torch.dot(vi, vj).item()) / nv
        if out_cos < -0.25:
            opposing.append({"layer": int(li), "kind": "c_lora_output", "cosine": round(out_cos, 6)})

    return opposing, max_interference


class PharmacologyConflictAdmissionGate:
    """Admission middleware blocking non-compliant or opposing-direction mounted cartridges."""

    name = "pharmacology_conflict"
    domain_id = "pharmacology"

    def __init__(
        self,
        *,
        max_interference_cos: float = 0.70,
        opposing_cos_threshold: float = -0.25,
        strict_pqc: bool = False,
        audit_domain_metadata: bool = True,
    ) -> None:
        self.max_interference_cos = float(max_interference_cos)
        self.opposing_cos_threshold = float(opposing_cos_threshold)
        self.strict_pqc = bool(strict_pqc)
        self.audit_domain_metadata = bool(audit_domain_metadata)

    def check_cartridge(
        self,
        name: str,
        cartridge_path: Union[str, Path],
        verified: VerifiedCartridge,
        *,
        public_key: Any = None,
        trust_store: Any = None,
        trust_store_root_key: Any = None,
        context: Optional[Mapping[str, Any]] = None,
    ) -> AdmissionDecision:
        reasons: List[str] = []
        if self.audit_domain_metadata:
            report = audit_domain_cartridge(
                "pharmacology",
                cartridge_path,
                public_key=public_key,
                trust_store=trust_store,
                trust_store_root_key=trust_store_root_key,
                strict_pqc=self.strict_pqc,
                raise_on_failure=False,
            )
            reasons.extend(str(v) for v in report.violations)

        ctx = dict(context or {})
        mounted: Mapping[str, VerifiedCartridge] = ctx.get("mounted_cartridges") or {}
        conflicts: List[Dict[str, Any]] = []
        max_int_seen = 0.0
        for other_name, other_ver in sorted(mounted.items()):
            if other_name == name:
                continue
            opposing, pair_int = _pair_layer_conflict_metrics(verified.tensors, other_ver.tensors)
            max_int_seen = max(max_int_seen, pair_int)
            filtered_opp = [o for o in opposing if float(o["cosine"]) < self.opposing_cos_threshold]
            if filtered_opp:
                conflicts.append({"other_cartridge": other_name, "opposing_pairs": filtered_opp})
                reasons.append(
                    f"Opposing Lie/C-LoRA direction conflict between '{name}' and mounted '{other_name}' "
                    f"(min_cos={min(float(o['cosine']) for o in filtered_opp):.4f})."
                )
            if pair_int > self.max_interference_cos:
                conflicts.append({"other_cartridge": other_name, "max_interference_cos": round(pair_int, 6)})
                reasons.append(
                    f"Subspace interference between '{name}' and mounted '{other_name}' "
                    f"({pair_int:.4f} > {self.max_interference_cos:.4f})."
                )

        return AdmissionDecision(
            allowed=(len(reasons) == 0),
            gate_name=self.name,
            domain_id=self.domain_id,
            stage="cartridge",
            reasons=tuple(reasons),
            details={
                "cartridge": name,
                "max_interference_cos": round(max_int_seen, 6),
                "conflicts": conflicts,
            },
        )

    def check_tool(
        self,
        agent_id: str,
        tool_name: str,
        *,
        arg: str = "",
        reversibility_class: str = "",
        e_perp_observed: float = 0.0,
        context: Optional[Mapping[str, Any]] = None,
    ) -> AdmissionDecision:
        _ = (agent_id, tool_name, arg, reversibility_class, e_perp_observed, context)
        return AdmissionDecision(
            allowed=True,
            gate_name=self.name,
            domain_id=self.domain_id,
            stage="tool",
        )


class RoboticsEnvelopeAdmissionGate:
    """Admission middleware enforcing `RoboticsActionEnvelopeGuard` before gated tool calls."""

    name = "robotics_envelope"
    domain_id = "robotics"

    def __init__(
        self,
        envelope: Optional[RoboticsSafetyEnvelope] = None,
        *,
        gated_tools: Sequence[str] = ("dispatch_msg",),
    ) -> None:
        self._guard = RoboticsActionEnvelopeGuard(envelope=envelope)
        self.gated_tools = frozenset(str(t).strip().lower() for t in gated_tools)

    def check_cartridge(
        self,
        name: str,
        cartridge_path: Union[str, Path],
        verified: VerifiedCartridge,
        *,
        public_key: Any = None,
        trust_store: Any = None,
        trust_store_root_key: Any = None,
        context: Optional[Mapping[str, Any]] = None,
    ) -> AdmissionDecision:
        _ = (name, cartridge_path, verified, public_key, trust_store, trust_store_root_key, context)
        return AdmissionDecision(
            allowed=True,
            gate_name=self.name,
            domain_id=self.domain_id,
            stage="cartridge",
        )

    def check_tool(
        self,
        agent_id: str,
        tool_name: str,
        *,
        arg: str = "",
        reversibility_class: str = "",
        e_perp_observed: float = 0.0,
        context: Optional[Mapping[str, Any]] = None,
    ) -> AdmissionDecision:
        _ = (agent_id, arg, reversibility_class)
        t_key = str(tool_name).strip().lower()
        if t_key not in self.gated_tools:
            return AdmissionDecision(
                allowed=True,
                gate_name=self.name,
                domain_id=self.domain_id,
                stage="tool",
                details={"tool_name": t_key, "skipped": True},
            )
        ctx = dict(context or {})
        missing = [k for k in ("proposed_action", "human_separation_m", "contact_force_n") if k not in ctx]
        if missing:
            return AdmissionDecision(
                allowed=False,
                gate_name=self.name,
                domain_id=self.domain_id,
                stage="tool",
                reasons=(f"Missing required robotics telemetry for '{t_key}': {missing}.",),
                details={"tool_name": t_key, "missing": missing},
            )
        try:
            action = ctx["proposed_action"]
            sep_m = float(ctx["human_separation_m"])
            force_n = float(ctx["contact_force_n"])
            lin_v = float(ctx["linear_speed_mps"]) if ctx.get("linear_speed_mps") is not None else None
            dec = self._guard.evaluate(
                action,
                human_separation_m=sep_m,
                contact_force_n=force_n,
                e_perp=float(e_perp_observed),
                linear_speed_mps=lin_v,
            )
        except Exception as exc:
            return AdmissionDecision(
                allowed=False,
                gate_name=self.name,
                domain_id=self.domain_id,
                stage="tool",
                reasons=(f"Robotics envelope evaluation error: {exc}",),
                details={"tool_name": t_key},
            )
        allowed = dec.status != "SAFETY_RATED_MONITORED_STOP"
        return AdmissionDecision(
            allowed=allowed,
            gate_name=self.name,
            domain_id=self.domain_id,
            stage="tool",
            reasons=tuple(dec.triggered_rules) if not allowed else (),
            details=dec.to_dict(),
        )


class SpaceAutonomyAdmissionGate:
    """Admission middleware enforcing `SpaceAutonomyWatchdog` before gated tool calls."""

    name = "space_autonomy"
    domain_id = "space"

    def __init__(
        self,
        *,
        gated_tools: Sequence[str] = ("dispatch_msg",),
        max_e_perp: float = 0.025,
        max_step_jump: float = 1.5,
        max_peak_displacement: float = 3.0,
    ) -> None:
        self._watchdog = SpaceAutonomyWatchdog()
        self.gated_tools = frozenset(str(t).strip().lower() for t in gated_tools)
        self.max_e_perp = float(max_e_perp)
        self.max_step_jump = float(max_step_jump)
        self.max_peak_displacement = float(max_peak_displacement)

    def check_cartridge(
        self,
        name: str,
        cartridge_path: Union[str, Path],
        verified: VerifiedCartridge,
        *,
        public_key: Any = None,
        trust_store: Any = None,
        trust_store_root_key: Any = None,
        context: Optional[Mapping[str, Any]] = None,
    ) -> AdmissionDecision:
        _ = (name, cartridge_path, verified, public_key, trust_store, trust_store_root_key, context)
        return AdmissionDecision(
            allowed=True,
            gate_name=self.name,
            domain_id=self.domain_id,
            stage="cartridge",
        )

    def check_tool(
        self,
        agent_id: str,
        tool_name: str,
        *,
        arg: str = "",
        reversibility_class: str = "",
        e_perp_observed: float = 0.0,
        context: Optional[Mapping[str, Any]] = None,
    ) -> AdmissionDecision:
        _ = (agent_id, arg, reversibility_class)
        t_key = str(tool_name).strip().lower()
        if t_key not in self.gated_tools:
            return AdmissionDecision(
                allowed=True,
                gate_name=self.name,
                domain_id=self.domain_id,
                stage="tool",
                details={"tool_name": t_key, "skipped": True},
            )
        ctx = dict(context or {})
        raw_steered = ctx.get("h_steered_seq")
        raw_base = ctx.get("h_base_seq")
        if raw_steered is None or raw_base is None:
            return AdmissionDecision(
                allowed=False,
                gate_name=self.name,
                domain_id=self.domain_id,
                stage="tool",
                reasons=(f"Missing required activation telemetry (`h_steered_seq`, `h_base_seq`) for '{t_key}'.",),
                details={"tool_name": t_key},
            )
        try:
            h_s = raw_steered if isinstance(raw_steered, torch.Tensor) else torch.tensor(raw_steered, dtype=torch.float64)
            h_b = raw_base if isinstance(raw_base, torch.Tensor) else torch.tensor(raw_base, dtype=torch.float64)
            if h_s.shape != h_b.shape or not math.isfinite(float(e_perp_observed)):
                raise ValueError("Mismatched or non-finite telemetry tensors.")
            res = self._watchdog.evaluate_telemetry(
                h_s,
                h_b,
                e_perp=float(e_perp_observed),
                max_e_perp=self.max_e_perp,
                max_step_jump=self.max_step_jump,
                max_peak_displacement=self.max_peak_displacement,
            )
        except Exception as exc:
            return AdmissionDecision(
                allowed=False,
                gate_name=self.name,
                domain_id=self.domain_id,
                stage="tool",
                reasons=(f"Space watchdog evaluation error: {exc}",),
                details={"tool_name": t_key},
            )
        allowed = res.get("status") == "NOMINAL"
        return AdmissionDecision(
            allowed=allowed,
            gate_name=self.name,
            domain_id=self.domain_id,
            stage="tool",
            reasons=tuple(str(t) for t in (res.get("triggers") or ())),
            details=res,
        )


__all__ = [
    "ADMISSION_DECISION_SCHEMA",
    "AdmissionDecision",
    "DomainAdmissionGate",
    "HealthcarePCCPAdmissionGate",
    "PharmacologyConflictAdmissionGate",
    "RoboticsEnvelopeAdmissionGate",
    "SpaceAutonomyAdmissionGate",
]
