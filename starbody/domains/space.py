"""
Space Travel & Spacecraft Autonomy Domain Adapter (`CCSDS 355.0-B SDLS`, `CNSA 2.0`, `NPR 7150.2D`).

Provides:
  - `SpaceUplinkAudit` & `SpaceUplinkVerifier`: fail-closed delta-uplink gate enforcing
    offline PQC/crypto integrity, compact `<= 512 KB` sizing, monotonic anti-replay
    `uplink_sequence_num`, and DSN transfer-time / compression accounting vs full weights.
  - `SpaceAutonomyWatchdog`: wraps Starbody's float64 `measure_phasic_contrast` plus
    `E_perp` telemetry to trigger `SAFE_MODE_ROLLBACK` on activation shock or drift.

Boundary Notice:
  Provides cryptographic uplink packaging and software telemetry rollbacks; does NOT
  constitute rad-hard hardware scrubbing or formal DO-178C / NPR 7150.2D flight qualification.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch

from starbody.crypto import StarbodyPolicyError
from starbody.domains.profiles import DomainComplianceReport, audit_domain_cartridge
from starbody.manifold_guards import measure_phasic_contrast
from starbody.replay import MonotonicSequenceGuard


@dataclass
class SpaceUplinkAudit:
    """Result of validating a `.starbody` behavioral uplink before spacecraft activation."""

    accepted: bool
    reasons: List[str] = field(default_factory=list)
    cartridge_bytes: int = 0
    sequence_num: int = 0
    last_accepted_seq: int = 0
    compression_ratio_vs_7b_fp16: float = 0.0
    dsn_transfer_seconds: float = 0.0
    compliance_report: Optional[DomainComplianceReport] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class SpaceUplinkVerifier:
    """
    Stateful fail-closed ground/onboard verifier enforcing CCSDS-style anti-replay sequence
    monotonicity, archive compactness (`<= 512 KB`), and optional strict CNSA 2.0 ML-DSA-87.
    """

    def __init__(
        self,
        initial_sequence_num: int = 0,
        state_path: Optional[Union[str, Path]] = None,
    ) -> None:
        if isinstance(initial_sequence_num, bool):
            raise StarbodyPolicyError(f"Invalid initial_sequence_num: {initial_sequence_num!r}")
        init_val = max(0, int(initial_sequence_num))
        self._replay_guard = MonotonicSequenceGuard(initial_sequence=init_val, state_path=state_path)
        self.default_initial_seq = self._replay_guard.initial_sequence
        self._seq_by_craft: Dict[str, int] = self._replay_guard._seq_by_scope

    def last_sequence_for(self, spacecraft_id: str) -> int:
        return self._replay_guard.last_sequence_for(spacecraft_id)

    def verify_uplink(
        self,
        cartridge_path: Union[str, Path],
        *,
        expected_spacecraft_id: str,
        dsn_bitrate_bps: float = 2000.0,
        full_model_bytes: int = 15_000_000_000,
        public_key: Any = None,
        trust_store: Any = None,
        trust_store_root_key: Any = None,
        strict_pqc: bool = False,
        expected_archive_sha384: Optional[str] = None,
    ) -> SpaceUplinkAudit:
        report = audit_domain_cartridge(
            "space",
            cartridge_path,
            public_key=public_key,
            trust_store=trust_store,
            trust_store_root_key=trust_store_root_key,
            strict_pqc=strict_pqc,
            expected_archive_sha384=expected_archive_sha384,
            raise_on_failure=False,
        )
        reasons = list(report.violations)
        meta = report.domain_metadata
        craft = str(meta.get("spacecraft_id", ""))
        if craft != expected_spacecraft_id:
            reasons.append(
                f"spacecraft_id mismatch: expected '{expected_spacecraft_id}', got '{craft or 'missing'}'."
            )

        seq_val = -1
        try:
            seq_val = self._replay_guard.check(expected_spacecraft_id, meta.get("uplink_sequence_num"))
        except StarbodyPolicyError as exc:
            reasons.append(str(exc))

        c_bytes = max(1, int(report.cartridge_bytes))
        compression_ratio = float(full_model_bytes) / float(c_bytes)
        dsn_sec = (float(c_bytes) * 8.0) / max(float(dsn_bitrate_bps), 1.0)

        accepted = len(reasons) == 0
        if accepted:
            self._replay_guard.commit(expected_spacecraft_id, seq_val)
            report.passed = True
        else:
            report.violations = reasons
            report.passed = False

        return SpaceUplinkAudit(
            accepted=accepted,
            reasons=reasons,
            cartridge_bytes=int(report.cartridge_bytes),
            sequence_num=seq_val,
            last_accepted_seq=self.last_sequence_for(expected_spacecraft_id),
            compression_ratio_vs_7b_fp16=round(compression_ratio, 2),
            dsn_transfer_seconds=round(dsn_sec, 3),
            compliance_report=report,
        )


class SpaceAutonomyWatchdog:
    """
    Onboard activation watchdog measuring phasic transition spikes (`measure_phasic_contrast`)
    and orthogonal leakage (`E_perp`), commanding `SAFE_MODE_ROLLBACK` on excursion.
    """

    def evaluate_telemetry(
        self,
        h_steered_seq: torch.Tensor,
        h_base_seq: torch.Tensor,
        *,
        e_perp: float,
        max_e_perp: float = 0.025,
        max_step_jump: float = 1.5,
        max_peak_displacement: float = 3.0,
    ) -> Dict[str, Any]:
        triggers: List[str] = []
        if not torch.isfinite(h_steered_seq).all() or not torch.isfinite(h_base_seq).all():
            return {
                "status": "SAFE_MODE_ROLLBACK",
                "triggers": ["NON_FINITE_ACTIVATION_TENSOR"],
                "e_perp": float(e_perp),
                "phasic_metrics": {},
            }

        metrics = measure_phasic_contrast(h_steered_seq, h_base_seq)
        if not math.isfinite(e_perp) or e_perp > float(max_e_perp):
            triggers.append(f"E_PERP_EXCURSION({e_perp:.4f} > {max_e_perp:.4f})")
        if metrics["max_step_jump"] > float(max_step_jump):
            triggers.append(f"PHASIC_STEP_JUMP({metrics['max_step_jump']:.4f} > {max_step_jump:.4f})")
        if metrics["peak_displacement"] > float(max_peak_displacement):
            triggers.append(
                f"PEAK_DISPLACEMENT({metrics['peak_displacement']:.4f} > {max_peak_displacement:.4f})"
            )

        return {
            "status": "SAFE_MODE_ROLLBACK" if triggers else "NOMINAL",
            "triggers": triggers,
            "e_perp": float(e_perp),
            "phasic_metrics": metrics,
        }
