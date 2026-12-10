"""
Starter External Ramification Plugin for `starbody-core`.

Demonstrates how an independently named vertical package registers a declarative `DomainProfile`
via `[project.entry-points."starbody.profiles"]` and reuses Starbody's core cryptographic,
attestation, anti-replay, and PEFT LoRA packaging primitives without modifying `starbody-core`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Union

from starbody.attestation import HumanAttestationBuilder
from starbody.distill import wrap_peft_lora
from starbody.domains.profiles import DomainComplianceReport, DomainProfile, audit_domain_cartridge
from starbody.replay import MonotonicSequenceGuard


TEMPLATE_DOMAIN_ID = "template-vertical"
TEMPLATE_ATTESTATION_CONTEXT = b"example.template_vertical.attest.v1"

TEMPLATE_PROFILE = DomainProfile(
    domain_id=TEMPLATE_DOMAIN_ID,
    display_name="External Vertical Ramification Starter Template",
    standards=("Example Internal Governance v1", "NIST FIPS 204 ML-DSA-87 / SHA-384"),
    recommended_deployment_mode="weight_fold_or_peft_wrap",
    allowed_signing_profiles=("hybrid-cnsa-2.0", "cnsa-2.0", "pqc-cat3", "ed25519-v2"),
    require_signature=True,
    strict_pqc_recommended=True,
    max_cartridge_bytes=2 * 1024 * 1024,
    max_e_perp_budget=0.03,
    max_interference_cos=0.60,
    required_metadata=("deployment_unit_id", "policy_revision", "operator_org"),
    boundary_disclaimer=(
        "Template policy plugin built on starbody-core; replace standards and thresholds before "
        "vertical deployment. Does not grant regulatory certification or hardware interlock authority."
    ),
)


def get_profile() -> DomainProfile:
    """Entry-point hook (`starbody.profiles`) returning this vertical's `DomainProfile`."""
    return TEMPLATE_PROFILE


def build_attestation_builder(
    *,
    identity_verifier: Optional[Callable[[str], bool]] = None,
) -> HumanAttestationBuilder:
    """Returns a domain-separated `HumanAttestationBuilder` for human sign-off envelopes."""
    return HumanAttestationBuilder(
        context=TEMPLATE_ATTESTATION_CONTEXT,
        regulation="Template Vertical Sign-Off Policy v1",
        record_format="template_vertical.attestation.v1",
        identity_verifier=identity_verifier,
    )


def build_replay_guard(state_path: Optional[Union[str, Path]] = None) -> MonotonicSequenceGuard:
    """Returns a monotonic anti-replay counter optionally persisted atomically to `state_path`."""
    return MonotonicSequenceGuard(initial_sequence=0, state_path=state_path)


def package_adapter(
    adapter_dir: Union[str, Path],
    output_path: Union[str, Path],
    *,
    deployment_unit_id: str,
    policy_revision: str,
    operator_org: str,
    signing_key: Any = None,
    signing_profile: Optional[str] = None,
    quantize_int8: bool = True,
) -> Dict[str, Any]:
    """Wraps a PEFT LoRA adapter directory into a domain-pinned `.starbody` cartridge."""
    return wrap_peft_lora(
        adapter_dir,
        output_path,
        signing_key=signing_key,
        signing_profile=signing_profile,
        domain_id=TEMPLATE_DOMAIN_ID,
        domain_metadata={
            "deployment_unit_id": deployment_unit_id,
            "policy_revision": policy_revision,
            "operator_org": operator_org,
        },
        quantize_int8=quantize_int8,
    )


def audit_adapter(
    cartridge_path: Union[str, Path],
    *,
    public_key: Any = None,
    trust_store: Any = None,
    strict_pqc: bool = False,
    expected_archive_sha384: Optional[str] = None,
) -> DomainComplianceReport:
    """Runs fail-closed `audit_domain_cartridge()` against `TEMPLATE_PROFILE`."""
    return audit_domain_cartridge(
        TEMPLATE_DOMAIN_ID,
        cartridge_path,
        public_key=public_key,
        trust_store=trust_store,
        strict_pqc=strict_pqc,
        expected_archive_sha384=expected_archive_sha384,
        raise_on_failure=False,
    )


__all__ = [
    "TEMPLATE_ATTESTATION_CONTEXT",
    "TEMPLATE_DOMAIN_ID",
    "TEMPLATE_PROFILE",
    "audit_adapter",
    "build_attestation_builder",
    "build_replay_guard",
    "get_profile",
    "package_adapter",
]
