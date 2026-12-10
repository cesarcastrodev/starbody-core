"""
Domain Profiles & Fail-Closed `.starbody` Compilation/Audit Policies (SMP v5.4).

Defines declarative safety, cryptographic, size, and telemetry envelopes across
five high-consequence verticals:
  1. `robotics`      - ISO 10218-1/2:2025, ISO/TS 15066 collaborative runtime bounds
  2. `logistics`     - OWASP Agentic ASI01 & ISO 28000 supply-chain quorum/EDI hygiene
  3. `space`         - CCSDS 355.0-B SDLS, NSA CNSA 2.0, NASA NPR 7150.2D delta uplinks
  4. `healthcare`    - FDA PCCP (FD&C Act Sec. 515C), QMSR/ISO 13485:2016, ISO 14971
  5. `pharmacology`  - FDA 21 CFR Part 11, ALCOA+, FDA AI Credibility COU, biosecurity

Boundary Notice:
  Starbody domain modules provide research-grade cryptographic integrity,
  subspace drift telemetry, and deterministic envelope checks. They do NOT
  constitute certified hardware safety PLCs (ISO 10218/SIL-3/PLe), FDA SaMD
  marketing authorization, legally binding human 21 CFR Part 11 signatures,
  or DO-178C flight software qualification.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union
import unicodedata

import torch

from starbody.cartridge import (
    VerifiedCartridge,
    compile_cartridge,
    verify_cartridge,
)
from starbody.crypto import (
    StarbodyIntegrityError,
    StarbodyPolicyError,
    StarbodySignatureError,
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
    Validates that a purported QA/Part-11 signer string identifies a plausible human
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


@dataclass(frozen=True)
class DomainProfile:
    """Declarative compliance, sizing, cryptographic, and drift policy for one vertical."""

    domain_id: str
    display_name: str
    standards: Tuple[str, ...]
    recommended_deployment_mode: str
    allowed_signing_profiles: Tuple[str, ...]
    require_signature: bool
    strict_pqc_recommended: bool
    max_cartridge_bytes: int
    max_e_perp_budget: float
    max_interference_cos: float
    required_metadata: Tuple[str, ...]
    boundary_disclaimer: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "domain_id": self.domain_id,
            "display_name": self.display_name,
            "standards": list(self.standards),
            "recommended_deployment_mode": self.recommended_deployment_mode,
            "allowed_signing_profiles": list(self.allowed_signing_profiles),
            "require_signature": self.require_signature,
            "strict_pqc_recommended": self.strict_pqc_recommended,
            "max_cartridge_bytes": self.max_cartridge_bytes,
            "max_e_perp_budget": self.max_e_perp_budget,
            "max_interference_cos": self.max_interference_cos,
            "required_metadata": list(self.required_metadata),
            "boundary_disclaimer": self.boundary_disclaimer,
        }


@dataclass
class DomainComplianceReport:
    """Structured fail-closed audit result from `audit_domain_cartridge()`."""

    domain_id: str
    cartridge_path: str
    passed: bool
    violations: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    cartridge_bytes: int = 0
    signing_profile: str = ""
    verified_algorithms: List[str] = field(default_factory=list)
    manifest_sha384: str = ""
    domain_metadata: Dict[str, Any] = field(default_factory=dict)
    verification_receipt: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


DOMAIN_PROFILES: Dict[str, DomainProfile] = {
    "robotics": DomainProfile(
        domain_id="robotics",
        display_name="Embodied Robotics & VLA Edge Safety",
        standards=("ISO 10218-1/2:2025", "ISO/TS 15066", "NIST CNSA 2.0 / FIPS 204"),
        recommended_deployment_mode="weight_fold_or_cudagraph",
        allowed_signing_profiles=("hybrid-cnsa-2.0", "cnsa-2.0", "pqc-cat3", "ed25519-v2"),
        require_signature=True,
        strict_pqc_recommended=True,
        max_cartridge_bytes=2 * 1024 * 1024,
        max_e_perp_budget=0.03,
        max_interference_cos=0.60,
        required_metadata=(
            "robot_kinematics_id",
            "wcet_ms_budget",
            "safety_plc_envelope_id",
            "deployment_mode",
        ),
        boundary_disclaimer=(
            "Governs OTA behavioral adapters and supervisory E_perp/kinematic envelopes only; "
            "does NOT replace hardware safety PLCs, STO relays, force-torque interlocks, or ISO 10218 cell certification."
        ),
    ),
    "logistics": DomainProfile(
        domain_id="logistics",
        display_name="Autonomous Supply-Chain & Multi-Agent Fleet Quorum",
        standards=("OWASP Agentic Top-10 ASI01", "ISO 28000", "NIST FIPS 204"),
        recommended_deployment_mode="selective_gauge_plus_quorum",
        allowed_signing_profiles=("hybrid-cnsa-2.0", "cnsa-2.0", "pqc-cat3", "ed25519-v2"),
        require_signature=True,
        strict_pqc_recommended=False,
        max_cartridge_bytes=4 * 1024 * 1024,
        max_e_perp_budget=0.04,
        max_interference_cos=0.65,
        required_metadata=(
            "fleet_zone_id",
            "edi_schema_version",
            "quorum_anchor_count",
            "operator_org",
        ),
        boundary_disclaimer=(
            "Detects multi-agent cotangent hijack anomalies and enforces command provenance firewalls; "
            "does NOT replace DOT/IATA hazardous-materials transport licensing or physical depot access controls."
        ),
    ),
    "space": DomainProfile(
        domain_id="space",
        display_name="Spacecraft Autonomy, Deep-Space Delta Uplinks & SEU Watchdog",
        standards=("CCSDS 355.0-B SDLS", "NSA CNSA 2.0", "NASA NPR 7150.2D"),
        recommended_deployment_mode="delta_uplink_weight_fold",
        allowed_signing_profiles=("cnsa-2.0", "hybrid-cnsa-2.0"),
        require_signature=True,
        strict_pqc_recommended=True,
        max_cartridge_bytes=512 * 1024,
        max_e_perp_budget=0.025,
        max_interference_cos=0.50,
        required_metadata=(
            "spacecraft_id",
            "uplink_sequence_num",
            "dsn_max_bitrate_bps",
            "mission_phase",
        ),
        boundary_disclaimer=(
            "Provides compact PQC-signed delta updates, replay sequence checks, and telemetry rollbacks; "
            "does NOT constitute rad-hard SEU scrubbing hardware or formal DO-178C / NPR 7150.2D Class-A flight qualification."
        ),
    ),
    "healthcare": DomainProfile(
        domain_id="healthcare",
        display_name="Clinical AI SaMD PCCP Governance & QMS Auditability",
        standards=("FDA PCCP / FD&C Act Sec. 515C", "FDA QMSR / ISO 13485:2016", "ISO 14971", "HIPAA"),
        recommended_deployment_mode="pccp_gated_lora_or_fold",
        allowed_signing_profiles=("hybrid-cnsa-2.0", "cnsa-2.0", "pqc-cat3", "ed25519-v2"),
        require_signature=True,
        strict_pqc_recommended=True,
        max_cartridge_bytes=8 * 1024 * 1024,
        max_e_perp_budget=0.02,
        max_interference_cos=0.55,
        required_metadata=(
            "pccp_id",
            "intended_use_scope",
            "clinical_qa_signer",
            "qms_version",
        ),
        boundary_disclaimer=(
            "Automates quantitative PCCP boundary gating and QMS ledger linkage inside local workflows; "
            "does NOT grant FDA 510(k)/PMA/De Novo clearance or practice-of-medicine clinical oversight."
        ),
    ),
    "pharmacology": DomainProfile(
        domain_id="pharmacology",
        display_name="Polypharmacology Composition, 21 CFR Part 11 & Biosecurity",
        standards=("FDA 21 CFR Part 11", "ALCOA+", "FDA AI Credibility COU", "DURC Biosecurity"),
        recommended_deployment_mode="multi_objective_composed_adapter",
        allowed_signing_profiles=("hybrid-cnsa-2.0", "cnsa-2.0", "pqc-cat3", "ed25519-v2"),
        require_signature=True,
        strict_pqc_recommended=True,
        max_cartridge_bytes=8 * 1024 * 1024,
        max_e_perp_budget=0.035,
        max_interference_cos=0.65,
        required_metadata=(
            "cou_id",
            "human_signer_name",
            "signing_meaning",
            "biosecurity_policy_version",
        ),
        boundary_disclaimer=(
            "Organizes ALCOA+/Part-11 record bindings and measures multi-objective Lie generator conflicts; "
            "human electronic signature authority and wet-lab toxicology validation remain mandatory."
        ),
    ),
}


def get_domain_profile(domain_id: str) -> DomainProfile:
    """Returns the canonical `DomainProfile` for a supported vertical."""
    key = str(domain_id).strip().lower()
    if key not in DOMAIN_PROFILES:
        valid = ", ".join(sorted(DOMAIN_PROFILES.keys()))
        raise ValueError(f"Unknown Starbody domain '{domain_id}'. Valid domains: {valid}.")
    return DOMAIN_PROFILES[key]


def list_domain_profiles() -> List[Dict[str, Any]]:
    """Returns serializable dictionaries for all supported Starbody domain profiles."""
    return [DOMAIN_PROFILES[k].to_dict() for k in sorted(DOMAIN_PROFILES.keys())]


def _validate_domain_metadata(profile: DomainProfile, domain_metadata: Mapping[str, Any]) -> Dict[str, Any]:
    if not isinstance(domain_metadata, Mapping):
        raise StarbodyPolicyError(f"Domain '{profile.domain_id}' requires a mapping for `domain_metadata`.")
    cleaned: Dict[str, Any] = {}
    missing: List[str] = []
    for k, v in domain_metadata.items():
        cleaned[str(k)] = v
    for req_key in profile.required_metadata:
        val = cleaned.get(req_key)
        if val is None or (isinstance(val, str) and not val.strip()):
            missing.append(req_key)
    if missing:
        raise StarbodyPolicyError(
            f"Domain '{profile.domain_id}' compilation missing required metadata fields: {missing}."
        )
    return cleaned


def compile_domain_cartridge(
    domain_id: str,
    output_path: Union[str, Path],
    manifest_dict: Mapping[str, Any],
    tensors_dict: Mapping[str, torch.Tensor],
    receipt_dict: Mapping[str, Any],
    *,
    domain_metadata: Mapping[str, Any],
    signing_key: Any = None,
    ledger_path: Optional[Union[str, Path]] = None,
    signing_profile: Optional[str] = None,
    enforce_size_limit: bool = True,
) -> Path:
    """
    Compiles a `.starbody` v2.0.0 cartridge annotated and size-checked against `domain_id`.
    Fails closed if required domain metadata is absent or the archive exceeds `max_cartridge_bytes`.
    """
    profile = get_domain_profile(domain_id)
    cleaned_meta = _validate_domain_metadata(profile, domain_metadata)

    manifest = dict(manifest_dict)
    manifest["domain_profile"] = profile.domain_id
    manifest["domain_standards"] = list(profile.standards)
    manifest["domain_metadata"] = cleaned_meta
    manifest.setdefault("max_e_perp_budget", profile.max_e_perp_budget)

    out_path = compile_cartridge(
        output_path=output_path,
        manifest_dict=manifest,
        tensors_dict=dict(tensors_dict),
        receipt_dict=dict(receipt_dict),
        signing_key=signing_key,
        ledger_path=ledger_path,
        signing_profile=signing_profile,
    )

    archive_bytes = out_path.stat().st_size
    if enforce_size_limit and archive_bytes > profile.max_cartridge_bytes:
        try:
            out_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise StarbodyPolicyError(
            f"Compiled cartridge ({archive_bytes} bytes) exceeds '{profile.domain_id}' "
            f"domain cap ({profile.max_cartridge_bytes} bytes)."
        )
    return out_path


def audit_domain_cartridge(
    domain_id: str,
    cartridge_path: Union[str, Path],
    *,
    public_key: Any = None,
    trust_store: Any = None,
    trust_store_root_key: Any = None,
    strict_pqc: bool = False,
    require_signature: Optional[bool] = None,
    raise_on_failure: bool = False,
) -> DomainComplianceReport:
    """
    Fail-closed domain compliance audit combining core `verify_cartridge()` with
    vertical size, metadata, E_perp, signing profile, and PQC requirements.
    """
    profile = get_domain_profile(domain_id)
    path = Path(cartridge_path)
    violations: List[str] = []
    warnings: List[str] = []

    if not path.exists():
        msg = f"Cartridge file not found: {path}"
        if raise_on_failure:
            raise StarbodyIntegrityError(msg)
        return DomainComplianceReport(
            domain_id=profile.domain_id,
            cartridge_path=str(path),
            passed=False,
            violations=[msg],
        )

    cartridge_bytes = int(path.stat().st_size)
    if cartridge_bytes > profile.max_cartridge_bytes:
        violations.append(
            f"Archive size {cartridge_bytes} bytes exceeds domain limit {profile.max_cartridge_bytes} bytes."
        )

    eff_require_sig = profile.require_signature if require_signature is None else bool(require_signature)
    if strict_pqc:
        eff_require_sig = True

    verified: Optional[VerifiedCartridge] = None
    try:
        verified = verify_cartridge(
            path,
            public_key=public_key,
            trust_store=trust_store,
            trust_store_root_key=trust_store_root_key,
            require_signature=eff_require_sig,
        )
    except (StarbodyIntegrityError, StarbodyPolicyError, StarbodySignatureError) as exc:
        if raise_on_failure:
            raise
        violations.append(f"Core cryptographic/integrity verification failed: {exc}")

    if verified is None:
        return DomainComplianceReport(
            domain_id=profile.domain_id,
            cartridge_path=str(path),
            passed=False,
            violations=violations,
            warnings=warnings,
            cartridge_bytes=cartridge_bytes,
        )

    manifest = verified.manifest
    actual_domain = str(manifest.get("domain_profile", "")).strip().lower()
    if actual_domain != profile.domain_id:
        violations.append(
            f"Manifest domain_profile mismatch: expected '{profile.domain_id}', got '{actual_domain or 'missing'}'."
        )

    raw_meta = manifest.get("domain_metadata")
    domain_meta: Dict[str, Any] = dict(raw_meta) if isinstance(raw_meta, Mapping) else {}
    if not isinstance(raw_meta, Mapping):
        violations.append("Manifest missing structured `domain_metadata` object.")
    else:
        for req_key in profile.required_metadata:
            val = domain_meta.get(req_key)
            if val is None or (isinstance(val, str) and not val.strip()):
                violations.append(f"Missing or empty required domain_metadata field '{req_key}'.")

    raw_budget = manifest.get("max_e_perp_budget")
    if raw_budget is not None:
        try:
            budget_val = float(raw_budget)
            if not math.isfinite(budget_val) or budget_val <= 0.0:
                violations.append(f"Invalid non-finite or non-positive max_e_perp_budget: {raw_budget}")
            elif budget_val > profile.max_e_perp_budget:
                violations.append(
                    f"Manifest max_e_perp_budget={budget_val:.4f} exceeds domain cap {profile.max_e_perp_budget:.4f}."
                )
        except (TypeError, ValueError):
            violations.append(f"Non-numeric max_e_perp_budget in manifest: {raw_budget!r}")

    if verified.signing_profile and verified.signing_profile not in profile.allowed_signing_profiles:
        violations.append(
            f"Signing profile '{verified.signing_profile}' is not permitted for '{profile.domain_id}' "
            f"(allowed: {list(profile.allowed_signing_profiles)})."
        )

    has_pqc = any(alg in ("ml-dsa-87", "ml-dsa-65") for alg in verified.verified_algorithms)
    if strict_pqc and not has_pqc:
        violations.append(
            f"strict_pqc=True requires verified ML-DSA-87 or ML-DSA-65 signature; got {verified.verified_algorithms}."
        )
    elif profile.strict_pqc_recommended and not has_pqc:
        warnings.append(
            f"Domain '{profile.domain_id}' recommends PQC signing (CNSA 2.0 ML-DSA-87); "
            f"currently verified with {verified.verified_algorithms or ['unsigned']}."
        )

    passed = len(violations) == 0
    if not passed and raise_on_failure:
        raise StarbodyPolicyError(f"Domain '{profile.domain_id}' audit failed: {'; '.join(violations)}")

    return DomainComplianceReport(
        domain_id=profile.domain_id,
        cartridge_path=str(path),
        passed=passed,
        violations=violations,
        warnings=warnings,
        cartridge_bytes=cartridge_bytes,
        signing_profile=verified.signing_profile,
        verified_algorithms=list(verified.verified_algorithms),
        manifest_sha384=verified.manifest_sha384,
        domain_metadata=domain_meta,
        verification_receipt=verified.verification_receipt(),
    )
