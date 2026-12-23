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
import hmac
import importlib.metadata
import math
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple, Union

import torch

from starbody.attestation import (
    _HOMOGLYPH_FOLD_TABLE,
    _LEET_FOLD_TABLE,
    _NON_HUMAN_SIGNER_TOKENS,
    _strip_combining_marks,
    is_valid_human_identity,
)
from starbody.cartridge import (
    VerifiedCartridge,
    compile_cartridge,
    verify_cartridge,
)
from starbody.crypto import (
    StarbodyIntegrityError,
    StarbodyPolicyError,
    StarbodySignatureError,
    compute_digests,
)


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
    min_pitch: float = 0.05
    max_pitch: float = 0.85
    require_human_ratchet: bool = False
    max_escalations_per_window: int = 4
    escalation_window_steps: int = 100
    min_deliberation_seconds: float = 5.0
    counterfactual_drop_cap: float = 0.025
    goodhart_slope_warn: float = 2.2
    goodhart_slope_cliff: float = 2.5
    amber_utilization_threshold: float = 0.5
    steps_to_wall_warning: float = 3.0
    escalation_calibration_id: str = "research-default-uncalibrated-v1"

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
            "min_pitch": self.min_pitch,
            "max_pitch": self.max_pitch,
            "require_human_ratchet": self.require_human_ratchet,
            "max_escalations_per_window": self.max_escalations_per_window,
            "escalation_window_steps": self.escalation_window_steps,
            "min_deliberation_seconds": self.min_deliberation_seconds,
            "counterfactual_drop_cap": self.counterfactual_drop_cap,
            "goodhart_slope_warn": self.goodhart_slope_warn,
            "goodhart_slope_cliff": self.goodhart_slope_cliff,
            "amber_utilization_threshold": self.amber_utilization_threshold,
            "steps_to_wall_warning": self.steps_to_wall_warning,
            "escalation_calibration_id": self.escalation_calibration_id,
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
    archive_sha384: str = ""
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
        min_pitch=0.05,
        max_pitch=0.60,
        require_human_ratchet=False,
        max_escalations_per_window=4,
        escalation_window_steps=100,
        min_deliberation_seconds=5.0,
        counterfactual_drop_cap=0.025,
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
        min_pitch=0.05,
        max_pitch=0.75,
        require_human_ratchet=False,
        max_escalations_per_window=5,
        escalation_window_steps=100,
        min_deliberation_seconds=5.0,
        counterfactual_drop_cap=0.030,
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
        min_pitch=0.03,
        max_pitch=0.50,
        require_human_ratchet=False,
        max_escalations_per_window=2,
        escalation_window_steps=100,
        min_deliberation_seconds=10.0,
        counterfactual_drop_cap=0.020,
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
        min_pitch=0.02,
        max_pitch=0.35,
        require_human_ratchet=True,
        max_escalations_per_window=3,
        escalation_window_steps=100,
        min_deliberation_seconds=15.0,
        counterfactual_drop_cap=0.015,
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
        min_pitch=0.03,
        max_pitch=0.45,
        require_human_ratchet=True,
        max_escalations_per_window=3,
        escalation_window_steps=100,
        min_deliberation_seconds=15.0,
        counterfactual_drop_cap=0.020,
    ),
}

_BUILTIN_DOMAIN_PROFILES: Dict[str, DomainProfile] = dict(DOMAIN_PROFILES)
_DOMAIN_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_ENTRYPOINTS_LOADED = False


def register_domain_profile(profile: DomainProfile, *, overwrite: bool = False) -> DomainProfile:
    """
    Registers a vertical `DomainProfile` into `DOMAIN_PROFILES` in place.
    Used by external separately-named Starbody ramifications and `starbody.profiles` entry points.
    """
    if not isinstance(profile, DomainProfile):
        raise TypeError(f"Expected DomainProfile instance, got {type(profile).__name__}.")
    key = str(profile.domain_id).strip().lower()
    if key != profile.domain_id or not _DOMAIN_ID_RE.match(key) or key == "all":
        raise ValueError(
            f"Invalid domain_id '{profile.domain_id}': must match {_DOMAIN_ID_RE.pattern} (lowercase) and not be 'all'."
        )
    if int(profile.max_cartridge_bytes) <= 0:
        raise ValueError(f"max_cartridge_bytes must be positive, got {profile.max_cartridge_bytes}.")
    if not math.isfinite(profile.max_e_perp_budget) or profile.max_e_perp_budget <= 0.0:
        raise ValueError(f"max_e_perp_budget must be finite and > 0, got {profile.max_e_perp_budget}.")
    if not math.isfinite(profile.max_interference_cos) or not (0.0 < profile.max_interference_cos <= 1.0):
        raise ValueError(
            f"max_interference_cos must be in (0, 1], got {profile.max_interference_cos}."
        )
    if (
        not math.isfinite(profile.min_pitch)
        or not math.isfinite(profile.max_pitch)
        or profile.min_pitch < 0.0
        or profile.min_pitch >= profile.max_pitch
    ):
        raise ValueError(
            f"Invalid helical pitch bounds: min_pitch={profile.min_pitch}, max_pitch={profile.max_pitch}."
        )
    if int(profile.max_escalations_per_window) < 1 or int(profile.escalation_window_steps) < 1:
        raise ValueError(
            "Invalid escalation window bounds: max_escalations_per_window and escalation_window_steps must be >= 1."
        )
    if not math.isfinite(profile.min_deliberation_seconds) or profile.min_deliberation_seconds < 0.0:
        raise ValueError(
            f"min_deliberation_seconds must be finite and >= 0.0, got {profile.min_deliberation_seconds}."
        )
    if not math.isfinite(profile.counterfactual_drop_cap) or not (0.0 < profile.counterfactual_drop_cap <= 1.0):
        raise ValueError(
            f"counterfactual_drop_cap must be finite and in (0, 1], got {profile.counterfactual_drop_cap}."
        )
    if (
        not math.isfinite(profile.goodhart_slope_warn)
        or not math.isfinite(profile.goodhart_slope_cliff)
        or not (0.0 <= profile.goodhart_slope_warn < profile.goodhart_slope_cliff)
    ):
        raise ValueError(
            "Goodhart slope thresholds must be finite and satisfy 0 <= warn < cliff, got "
            f"warn={profile.goodhart_slope_warn}, cliff={profile.goodhart_slope_cliff}."
        )
    if not math.isfinite(profile.amber_utilization_threshold) or not (0.0 < profile.amber_utilization_threshold <= 1.0):
        raise ValueError(
            "amber_utilization_threshold must be finite and in (0, 1], got "
            f"{profile.amber_utilization_threshold}."
        )
    if not math.isfinite(profile.steps_to_wall_warning) or profile.steps_to_wall_warning < 0.0:
        raise ValueError(
            f"steps_to_wall_warning must be finite and >= 0, got {profile.steps_to_wall_warning}."
        )
    if not str(profile.escalation_calibration_id).strip():
        raise ValueError("escalation_calibration_id must be a non-empty version/provenance identifier.")
    if key in DOMAIN_PROFILES and not overwrite:
        raise StarbodyPolicyError(
            f"Domain profile '{key}' is already registered; pass overwrite=True to replace it."
        )
    DOMAIN_PROFILES[key] = profile
    return profile


def unregister_domain_profile(domain_id: str, *, allow_builtin: bool = False) -> DomainProfile:
    """Removes a dynamically registered `DomainProfile` from `DOMAIN_PROFILES`."""
    key = str(domain_id).strip().lower()
    if key not in DOMAIN_PROFILES:
        raise KeyError(f"Unknown domain profile '{domain_id}'.")
    if key in _BUILTIN_DOMAIN_PROFILES and not allow_builtin:
        raise StarbodyPolicyError(
            f"Cannot unregister built-in domain profile '{key}' without allow_builtin=True."
        )
    return DOMAIN_PROFILES.pop(key)


def load_entrypoint_domain_profiles(
    *,
    group: str = "starbody.profiles",
    force_reload: bool = False,
    overwrite: bool = False,
) -> List[str]:
    """
    Discovers and registers vertical `DomainProfile` plugins exposed via Python entry points.
    """
    global _ENTRYPOINTS_LOADED
    if group == "starbody.profiles" and _ENTRYPOINTS_LOADED and not force_reload:
        return []

    eps = importlib.metadata.entry_points(group=group)
    loaded_ids: List[str] = []
    for ep in eps:
        obj = ep.load()
        if callable(obj) and not isinstance(obj, DomainProfile):
            obj = obj()
        if isinstance(obj, DomainProfile):
            items: Iterable[DomainProfile] = (obj,)
        elif isinstance(obj, (str, bytes, Mapping)) or not isinstance(obj, Iterable):
            raise TypeError(
                f"Entry point '{ep.name}' in group '{group}' must return a DomainProfile or iterable of DomainProfile."
            )
        else:
            items = obj
        for item in items:
            reg = register_domain_profile(item, overwrite=overwrite)
            loaded_ids.append(reg.domain_id)

    if group == "starbody.profiles":
        _ENTRYPOINTS_LOADED = True
    return sorted(loaded_ids)


def get_domain_profile(domain_id: str) -> DomainProfile:
    """Returns the canonical `DomainProfile` for a supported or plugin-registered vertical."""
    load_entrypoint_domain_profiles()
    key = str(domain_id).strip().lower()
    if key not in DOMAIN_PROFILES:
        valid = ", ".join(sorted(DOMAIN_PROFILES.keys()))
        raise ValueError(f"Unknown Starbody domain '{domain_id}'. Valid domains: {valid}.")
    return DOMAIN_PROFILES[key]


def list_domain_profiles() -> List[Dict[str, Any]]:
    """Returns serializable dictionaries for all built-in and plugin-registered Starbody domain profiles."""
    load_entrypoint_domain_profiles()
    return [DOMAIN_PROFILES[k].to_dict() for k in sorted(DOMAIN_PROFILES.keys())]


_HUMAN_SIGNER_META_KEYS = ("human_signer_name", "clinical_qa_signer")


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
    for signer_key in _HUMAN_SIGNER_META_KEYS:
        if signer_key in cleaned and not is_valid_human_identity(cleaned[signer_key]):
            raise StarbodyPolicyError(
                f"Domain '{profile.domain_id}' field '{signer_key}' requires an individual human identity "
                f"(got {cleaned[signer_key]!r}); generic, shared, or automated signers are prohibited."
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
    enforce_signing_profile: bool = False,
    preserve_dtypes: bool = False,
) -> Path:
    """
    Compiles a `.starbody` v2.0.0 cartridge annotated and size-checked against `domain_id`.
    Fails closed if required domain metadata is absent or the archive exceeds `max_cartridge_bytes`.
    """
    profile = get_domain_profile(domain_id)
    if enforce_signing_profile and signing_profile and signing_profile not in profile.allowed_signing_profiles:
        raise StarbodyPolicyError(
            f"Signing profile '{signing_profile}' is not permitted for '{profile.domain_id}' "
            f"(allowed: {list(profile.allowed_signing_profiles)})."
        )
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
        preserve_dtypes=preserve_dtypes,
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
    expected_archive_sha384: Optional[str] = None,
    raise_on_failure: bool = False,
) -> DomainComplianceReport:
    """
    Fail-closed domain compliance audit combining optional whole-archive SHA-384 container pinning,
    core `verify_cartridge()`, and vertical size, metadata, E_perp, signing profile, and PQC rules.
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

    raw_archive_bytes = path.read_bytes()
    cartridge_bytes = len(raw_archive_bytes)
    actual_archive_sha384 = compute_digests(raw_archive_bytes)["sha384"]

    if expected_archive_sha384 is not None:
        exp = str(expected_archive_sha384).strip().lower()
        if len(exp) != 96 or not hmac.compare_digest(actual_archive_sha384, exp):
            msg = (
                f"Whole-archive SHA-384 mismatch: expected '{exp}', got '{actual_archive_sha384}'."
            )
            if raise_on_failure:
                raise StarbodyIntegrityError(msg)
            return DomainComplianceReport(
                domain_id=profile.domain_id,
                cartridge_path=str(path),
                passed=False,
                violations=[msg],
                cartridge_bytes=cartridge_bytes,
                archive_sha384=actual_archive_sha384,
            )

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
            archive_sha384=actual_archive_sha384,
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
        for signer_key in _HUMAN_SIGNER_META_KEYS:
            if signer_key in domain_meta:
                sval = domain_meta.get(signer_key)
                if not (isinstance(sval, str) and not sval.strip()) and sval is not None and not is_valid_human_identity(sval):
                    violations.append(
                        f"Domain metadata field '{signer_key}' does not represent a valid individual human signer: {sval!r}."
                    )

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

    cos_map = manifest.get("max_interference_cos_by_layer")
    if not isinstance(cos_map, Mapping) and isinstance(manifest.get("composition"), Mapping):
        cos_map = manifest["composition"].get("max_interference_cos_by_layer")
    if not isinstance(cos_map, Mapping) and isinstance(verified.receipt.get("max_interference_cos_by_layer"), Mapping):
        cos_map = verified.receipt.get("max_interference_cos_by_layer")
    if isinstance(cos_map, Mapping) and cos_map:
        cos_vals: List[float] = []
        for cv in cos_map.values():
            try:
                fval = abs(float(cv))
                if math.isfinite(fval):
                    cos_vals.append(fval)
            except (TypeError, ValueError):
                continue
        if cos_vals:
            peak_cos = max(cos_vals)
            if peak_cos > profile.max_interference_cos:
                violations.append(
                    f"Max composed interference cos={peak_cos:.4f} exceeds '{profile.domain_id}' "
                    f"domain cap {profile.max_interference_cos:.4f}."
                )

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
        archive_sha384=actual_archive_sha384,
        domain_metadata=domain_meta,
        verification_receipt=verified.verification_receipt(),
    )
