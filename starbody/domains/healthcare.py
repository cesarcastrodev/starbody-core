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
import hmac
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Union

from starbody.attestation import is_valid_human_identity
from starbody.cartridge import verify_cartridge
from starbody.crypto import (
    StarbodyIntegrityError,
    StarbodyPolicyError,
    StarbodySignatureError,
    compute_digests,
    strict_json_bytes,
)
from starbody.domains.profiles import (
    DomainComplianceReport,
    audit_domain_cartridge,
)
from starbody.ledger import StarbodyLedger
from starbody.metrology import verify_measurement_receipt


_PROTECTED_ROOT_LEDGER_DIR = Path(__file__).resolve().parents[2]
_PROTECTED_ROOT_LEDGERS = (
    (_PROTECTED_ROOT_LEDGER_DIR / "ledger_smp_v1.json").resolve(),
    (_PROTECTED_ROOT_LEDGER_DIR / "smp_local_vault" / "ledger_smp_v1.json").resolve(),
)


def compute_validation_metrics_sha384(validation_metrics: Mapping[str, float]) -> str:
    """Computes the canonical SHA-384 digest over numeric clinical validation metrics."""
    cleaned: Dict[str, float] = {}
    for k, v in validation_metrics.items():
        val = float(v)
        if not math.isfinite(val):
            raise StarbodyPolicyError(f"Non-finite validation metric '{k}': {v!r}.")
        cleaned[str(k)] = val
    return compute_digests(strict_json_bytes(cleaned))["sha384"]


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
    metrics_receipt_verified: bool = False
    compliance_report: Optional[DomainComplianceReport] = None
    measurement_receipt_verified: Optional[bool] = None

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
        expected_archive_sha384: Optional[str] = None,
        require_receipt_bound_metrics: bool = False,
        strict_pqc: bool = False,
        measurement_receipt: Optional[Mapping[str, Any]] = None,
        require_measurement_receipt: bool = False,
    ) -> PCCPDecision:
        report = audit_domain_cartridge(
            "healthcare",
            cartridge_path,
            public_key=public_key,
            trust_store=trust_store,
            trust_store_root_key=trust_store_root_key,
            expected_archive_sha384=expected_archive_sha384,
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

        actual_metrics_sha384 = ""
        metrics_receipt_verified = False
        try:
            actual_metrics_sha384 = compute_validation_metrics_sha384(validation_metrics)
        except (StarbodyIntegrityError, StarbodyPolicyError, TypeError, ValueError) as exc:
            reasons.append(f"Invalid `validation_metrics` payload for canonical SHA-384 digest: {exc}")

        meta_hash = str(meta.get("validation_metrics_sha384", "")).strip().lower()
        receipt_hash = ""
        if report.manifest_sha384:
            try:
                verified = verify_cartridge(
                    cartridge_path,
                    public_key=public_key,
                    trust_store=trust_store,
                    trust_store_root_key=trust_store_root_key,
                    require_signature=True,
                )
                receipt_hash = str(verified.receipt.get("validation_metrics_sha384", "")).strip().lower()
            except (StarbodyIntegrityError, StarbodyPolicyError, StarbodySignatureError) as exc:
                reasons.append(f"Unable to read verified receipt for metrics binding: {exc}")

        if receipt_hash and meta_hash and not hmac.compare_digest(receipt_hash, meta_hash):
            reasons.append(
                "Conflicting `validation_metrics_sha384` between signed manifest domain_metadata and cartridge receipt."
            )
        else:
            bound_hash = receipt_hash or meta_hash
            if bound_hash:
                if (
                    len(bound_hash) == 96
                    and actual_metrics_sha384
                    and hmac.compare_digest(actual_metrics_sha384, bound_hash)
                ):
                    metrics_receipt_verified = True
                else:
                    reasons.append(
                        f"Signed `validation_metrics_sha384` mismatch: expected '{bound_hash}', "
                        f"got '{actual_metrics_sha384 or 'invalid'}'."
                    )
            elif require_receipt_bound_metrics:
                reasons.append(
                    "`require_receipt_bound_metrics=True` requires signed `validation_metrics_sha384` "
                    "in the cartridge receipt or `domain_metadata`."
                )

        meas_receipt_verified: Optional[bool] = None
        if measurement_receipt is not None:
            try:
                has_sigs = bool(measurement_receipt.get("signatures"))
                m_ver = verify_measurement_receipt(
                    measurement_receipt,
                    public_key=public_key,
                    trust_store=trust_store,
                    trust_store_root_key=trust_store_root_key,
                    require_signature=bool(has_sigs or require_measurement_receipt),
                    strict_pqc=bool(strict_pqc),
                )
                if actual_metrics_sha384 and not hmac.compare_digest(
                    str(m_ver["validation_metrics_sha384"]), actual_metrics_sha384
                ):
                    reasons.append(
                        "Provided `measurement_receipt` validation_metrics_sha384 does not match `validation_metrics`."
                    )
                    meas_receipt_verified = False
                elif not m_ver.get("hygiene_passed", True):
                    reasons.append("Provided `measurement_receipt` reported failed runtime `hygiene_audit`.")
                    meas_receipt_verified = False
                else:
                    meas_receipt_verified = True
            except (StarbodyIntegrityError, StarbodyPolicyError, StarbodySignatureError, ValueError, TypeError) as exc:
                reasons.append(f"Invalid `measurement_receipt`: {exc}")
                meas_receipt_verified = False
        elif require_measurement_receipt:
            reasons.append("`require_measurement_receipt=True` requires a verified `starbody.measurement.v1` receipt.")
            meas_receipt_verified = False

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
                    "validation_metrics_sha384": actual_metrics_sha384,
                    "metrics_receipt_verified": metrics_receipt_verified,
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
            metrics_receipt_verified=metrics_receipt_verified,
            compliance_report=report,
            measurement_receipt_verified=meas_receipt_verified,
        )
