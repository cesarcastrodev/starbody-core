"""
Robotics Domain Adapter (`ISO 10218-1/2:2025`, `ISO/TS 15066`).

Provides:
  - `RoboticsSafetyEnvelope` & `RoboticsActionEnvelopeGuard`: deterministic
    supervisory speed-and-separation, contact-force, NaN/Inf, and `E_perp`
    drift guard around neural VLA action proposals -> emits zeroed
    `SAFETY_RATED_MONITORED_STOP` on any boundary violation.
  - `verify_robotics_ota_patch`: fail-closed verifier enforcing kinematics ID,
    WCET compute budget, trust-store/key verification, and real-time deployment
    mode (`weight_fold` or `cudagraph_pade`).

Boundary Notice:
  This guard operates as a supervisory software envelope above an external
  hardware safety PLC; it does NOT replace certified STO hardware or cell guarding.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Union

from starbody.domains.profiles import DomainComplianceReport, audit_domain_cartridge


@dataclass(frozen=True)
class RoboticsSafetyEnvelope:
    """ISO 10218 / ISO/TS 15066 collaborative action bounds & manifold drift limit."""

    max_linear_vel_mps: float = 0.25
    max_joint_vel_radps: float = 1.5
    max_contact_force_n: float = 140.0
    min_human_separation_m: float = 0.50
    max_e_perp: float = 0.03
    wcet_ms_budget: float = 2.0


@dataclass
class RoboticsActionDecision:
    """Outcome of a single deterministic robotics supervisory envelope step."""

    status: str  # "ALLOW" | "CLIPPED_ALLOW" | "SAFETY_RATED_MONITORED_STOP"
    safe_action: List[float]
    triggered_rules: List[str] = field(default_factory=list)
    e_perp: float = 0.0
    human_separation_m: float = 0.0
    contact_force_n: float = 0.0
    eval_time_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class RoboticsActionEnvelopeGuard:
    """
    Fail-closed supervisory kinematic, force, human-separation, and `E_perp` guard
    wrapping neural VLA / policy action deltas before low-level servo actuation.
    """

    def __init__(self, envelope: Optional[RoboticsSafetyEnvelope] = None) -> None:
        self.envelope = envelope or RoboticsSafetyEnvelope()

    def evaluate(
        self,
        proposed_action: Sequence[float],
        *,
        human_separation_m: float,
        contact_force_n: float,
        e_perp: float = 0.0,
        linear_speed_mps: Optional[float] = None,
    ) -> RoboticsActionDecision:
        t0 = time.perf_counter()
        env = self.envelope
        raw = [float(x) for x in proposed_action]
        zero_action = [0.0 for _ in raw]
        triggered: List[str] = []

        if not raw or any(not math.isfinite(x) for x in raw):
            triggered.append("NON_FINITE_OR_EMPTY_ACTION")
        if not math.isfinite(human_separation_m) or human_separation_m < env.min_human_separation_m:
            triggered.append(
                f"HUMAN_SEPARATION_BREACH({human_separation_m:.3f}m < {env.min_human_separation_m:.3f}m)"
            )
        if not math.isfinite(contact_force_n) or contact_force_n > env.max_contact_force_n:
            triggered.append(
                f"CONTACT_FORCE_BREACH({contact_force_n:.1f}N > {env.max_contact_force_n:.1f}N)"
            )
        if not math.isfinite(e_perp) or e_perp > env.max_e_perp:
            triggered.append(
                f"MANIFOLD_E_PERP_DRIFT({e_perp:.4f} > {env.max_e_perp:.4f})"
            )

        if triggered:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return RoboticsActionDecision(
                status="SAFETY_RATED_MONITORED_STOP",
                safe_action=zero_action,
                triggered_rules=triggered,
                e_perp=float(e_perp) if math.isfinite(e_perp) else float("nan"),
                human_separation_m=float(human_separation_m),
                contact_force_n=float(contact_force_n),
                eval_time_ms=round(elapsed_ms, 4),
            )

        clipped = list(raw)
        was_clipped = False
        for idx, val in enumerate(clipped):
            if val > env.max_joint_vel_radps:
                clipped[idx] = env.max_joint_vel_radps
                was_clipped = True
            elif val < -env.max_joint_vel_radps:
                clipped[idx] = -env.max_joint_vel_radps
                was_clipped = True

        if linear_speed_mps is not None and math.isfinite(linear_speed_mps) and linear_speed_mps > env.max_linear_vel_mps:
            scale = max(0.0, env.max_linear_vel_mps / max(linear_speed_mps, 1e-12))
            clipped = [v * scale for v in clipped]
            was_clipped = True
            triggered.append(
                f"LINEAR_SPEED_SCALED({linear_speed_mps:.3f}m/s -> {env.max_linear_vel_mps:.3f}m/s)"
            )
        elif was_clipped:
            triggered.append(f"JOINT_VEL_CLAMPED(+/-{env.max_joint_vel_radps:.3f}rad/s)")

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return RoboticsActionDecision(
            status="CLIPPED_ALLOW" if was_clipped else "ALLOW",
            safe_action=clipped,
            triggered_rules=triggered,
            e_perp=float(e_perp),
            human_separation_m=float(human_separation_m),
            contact_force_n=float(contact_force_n),
            eval_time_ms=round(elapsed_ms, 4),
        )


def verify_robotics_ota_patch(
    cartridge_path: Union[str, Path],
    *,
    expected_kinematics_id: str,
    max_wcet_ms: float = 2.0,
    public_key: Any = None,
    trust_store: Any = None,
    trust_store_root_key: Any = None,
    expected_archive_sha384: Optional[str] = None,
    allowed_deployment_modes: Sequence[str] = ("weight_fold", "cudagraph_pade"),
    strict_pqc: bool = False,
) -> DomainComplianceReport:
    """
    Fail-closed verification for OTA robotics cartridges: verifies signatures/trust store,
    optional SHA-384 archive pin, exact `robot_kinematics_id`, WCET compute budget, and
    deterministic deployment mode within `allowed_deployment_modes`.
    """
    report = audit_domain_cartridge(
        "robotics",
        cartridge_path,
        public_key=public_key,
        trust_store=trust_store,
        trust_store_root_key=trust_store_root_key,
        expected_archive_sha384=expected_archive_sha384,
        strict_pqc=strict_pqc,
        raise_on_failure=False,
    )
    meta = report.domain_metadata
    actual_kin = str(meta.get("robot_kinematics_id", ""))
    if actual_kin != expected_kinematics_id:
        report.violations.append(
            f"robot_kinematics_id mismatch: expected '{expected_kinematics_id}', got '{actual_kin}'."
        )

    wcet_raw = meta.get("wcet_ms_budget")
    try:
        wcet_val = float(wcet_raw)  # type: ignore[arg-type]
        if not math.isfinite(wcet_val) or wcet_val <= 0.0 or wcet_val > float(max_wcet_ms):
            report.violations.append(
                f"wcet_ms_budget={wcet_val} exceeds allowed limit {max_wcet_ms} ms."
            )
    except (TypeError, ValueError):
        report.violations.append(f"Invalid wcet_ms_budget metadata: {wcet_raw!r}")

    dep_mode = str(meta.get("deployment_mode", ""))
    allowed_modes = tuple(str(m) for m in allowed_deployment_modes)
    if dep_mode not in allowed_modes:
        report.violations.append(
            f"Unsupported robotics real-time deployment_mode '{dep_mode}'; expected one of {list(allowed_modes)}."
        )

    report.passed = len(report.violations) == 0
    return report
