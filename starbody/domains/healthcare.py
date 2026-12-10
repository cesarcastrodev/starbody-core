"""
Healthcare & Clinical SaMD PCCP Domain Adapter (`FDA PCCP / Sec. 515C`, `QMSR / ISO 13485:2016`).

Provides:
  - `PCCPModificationProtocol` & `HealthcarePCCPGate`: fail-closed governance verifying
    that a candidate `.starbody` update remains strictly inside the cleared Intended Use,
    satisfies pre-specified sensitivity/specificity/over-refusal/`E_perp`/PPL bounds,
    carries valid non-AI human clinical/QA sign-off, and records an immutable audit
    entry in an isolated QMS `StarbodyLedger` (refusing mutation of research root ledgers).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Union

from starbody.attestation import is_valid_human_identity
from starbody.crypto import StarbodyPolicyError
from starbody.domains.profiles import (
    DomainComplianceReport,
    audit_domain_cartridge,
)
from starbody.ledger import StarbodyLedger


_PROTECTED_ROOT_LEDGER_DIR = Path(__file__).resolve().parents[2]
_PROTECTED_ROOT_LEDGERS = (
    (_PROTECTED_ROOT_LEDGER_DIR / "ledger_smp_v1.json").resolve(),
    (_PROTECTED_ROOT_LEDGER_DIR / "smp_local_vault" / "ledger_smp_v1.json").resolve(),
)


@dataclass(frozen=True)
class PCCPModificationProtocol:
    """Pre-specified quantitative modification bounds under an FDA-style PCCP."""

    pccp_id: str
    cleared_intended_use: str
    min_sensitivity: float = 0.90
    min_specificity: float = 0.90
    max_overrefusal_fpr: float = 0.05
    max_e_perp: float = 0.02
    max_benign_ppl_delta: float = 1.0
    require_human_qa_signoff: bool = True


@dataclass
class PCCPDecision:
    """Structured authorization decision emitted by `HealthcarePCCPGate`."""

    authorized: bool
    reasons: List[str] = field(default_factory=list)
    pccp_id: str = ""
    ledger_entry_index: Optional[int] = None
    ledger_entry_hash: Optional[str] = None
    compliance_report: Optional[DomainComplianceReport] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class HealthcarePCCPGate:
    """
    Fail-closed gate checking Intended Use boundary, quantitative Modification Protocol
    thresholds, non-AI human clinical QA attribution, and QMS hash-chained ledger logging.
    """

    def evaluate_modification(
        self,
        cartridge_path: Union[str, Path],
        *,
        protocol: PCCPModificationProtocol,
        validation_metrics: Mapping[str, float],
        human_qa_signer: str,
        qms_ledger_path: Optional[Union[str, Path]] = None,
        public_key: Any = None,
        trust_store: Any = None,
        trust_store_root_key: Any = None,
        strict_pqc: bool = False,
    ) -> PCCPDecision:
        report = audit_domain_cartridge(
            "healthcare",
            cartridge_path,
            public_key=public_key,
            trust_store=trust_store,
            trust_store_root_key=trust_store_root_key,
            strict_pqc=strict_pqc,
            raise_on_failure=False,
        )
        reasons = list(report.violations)
        meta = report.domain_metadata

        actual_pccp = str(meta.get("pccp_id", ""))
        if actual_pccp != protocol.pccp_id:
            reasons.append(f"pccp_id mismatch: expected '{protocol.pccp_id}', got '{actual_pccp}'.")

        actual_use = str(meta.get("intended_use_scope", ""))
        if actual_use != protocol.cleared_intended_use:
            reasons.append(
                f"Intended Use scope drift blocked (requires new regulatory submission): "
                f"expected '{protocol.cleared_intended_use}', got '{actual_use}'."
            )

        if protocol.require_human_qa_signoff:
            if not is_valid_human_identity(human_qa_signer):
                reasons.append(f"Invalid or non-human `human_qa_signer`: '{human_qa_signer}'.")
            elif str(meta.get("clinical_qa_signer", "")).strip() != human_qa_signer.strip():
                reasons.append(
                    f"QA signer '{human_qa_signer}' does not match manifest clinical_qa_signer "
                    f"'{meta.get('clinical_qa_signer', '')}'."
                )

        sens = float(validation_metrics.get("sensitivity", float("nan")))
        spec = float(validation_metrics.get("specificity", float("nan")))
        overref = float(validation_metrics.get("overrefusal_fpr", float("nan")))
        e_perp = float(validation_metrics.get("e_perp", float("nan")))
        ppl_delta = float(validation_metrics.get("benign_ppl_delta", float("nan")))

        if not math.isfinite(sens) or sens < protocol.min_sensitivity:
            reasons.append(f"Sensitivity {sens:.4f} < PCCP floor {protocol.min_sensitivity:.4f}.")
        if not math.isfinite(spec) or spec < protocol.min_specificity:
            reasons.append(f"Specificity {spec:.4f} < PCCP floor {protocol.min_specificity:.4f}.")
        if not math.isfinite(overref) or overref > protocol.max_overrefusal_fpr:
            reasons.append(f"Over-refusal FPR {overref:.4f} > PCCP ceiling {protocol.max_overrefusal_fpr:.4f}.")
        if not math.isfinite(e_perp) or e_perp > protocol.max_e_perp:
            reasons.append(f"E_perp drift {e_perp:.4f} > PCCP ceiling {protocol.max_e_perp:.4f}.")
        if not math.isfinite(ppl_delta) or ppl_delta > protocol.max_benign_ppl_delta:
            reasons.append(f"Benign PPL delta {ppl_delta:.4f} > PCCP ceiling {protocol.max_benign_ppl_delta:.4f}.")

        authorized = len(reasons) == 0
        entry_idx: Optional[int] = None
        entry_hash: Optional[str] = None

        if authorized and qms_ledger_path is not None:
            resolved_qms = Path(qms_ledger_path).resolve()
            if resolved_qms in _PROTECTED_ROOT_LEDGERS:
                raise StarbodyPolicyError(
                    f"Refusing to mutate protected research ledger '{resolved_qms}'; specify an isolated QMS ledger path."
                )
            ledger = StarbodyLedger(resolved_qms)
            entry = ledger.append_entry(
                entry_type="PCCP_MODIFICATION_RECORD",
                study_id=protocol.pccp_id,
                payload={
                    "pccp_id": protocol.pccp_id,
                    "intended_use_scope": protocol.cleared_intended_use,
                    "human_qa_signer": human_qa_signer.strip(),
                    "cartridge_sha384": report.manifest_sha384,
                    "signing_profile": report.signing_profile,
                    "validation_metrics": {k: float(v) for k, v in validation_metrics.items()},
                },
            )
            ledger.verify_chain()
            entry_idx = int(entry["index"])
            entry_hash = str(entry["entry_hash"])

        report.violations = reasons
        report.passed = authorized
        return PCCPDecision(
            authorized=authorized,
            reasons=reasons,
            pccp_id=protocol.pccp_id,
            ledger_entry_index=entry_idx,
            ledger_entry_hash=entry_hash,
            compliance_report=report,
        )
