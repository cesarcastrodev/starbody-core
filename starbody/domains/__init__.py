"""
Starbody Five-Domain Adaptation Package (`robotics`, `logistics`, `space`, `healthcare`, `pharmacology`).
"""

from __future__ import annotations

from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional, Tuple, Union

import torch

from starbody.cartridge import ensure_default_pqc_signing_key, public_key_from_signing_key
from starbody.crypto import StarbodyPolicyError, probe_pqc_backend
from starbody.domains.admission import (
    ADMISSION_DECISION_SCHEMA,
    AdmissionDecision,
    DomainAdmissionGate,
    HealthcarePCCPAdmissionGate,
    PharmacologyConflictAdmissionGate,
    RoboticsEnvelopeAdmissionGate,
    SpaceAutonomyAdmissionGate,
)
from starbody.domains.healthcare import (
    HealthcarePCCPGate,
    PCCPDecision,
    PCCPModificationProtocol,
    compute_validation_metrics_sha384,
)
from starbody.domains.logistics import (
    DISPATCH_SIGN_CONTEXT,
    FleetQuorumDecision,
    LogisticsQuorumFleetGuard,
    extract_action_slot_cotangent,
    sign_dispatch_command_envelope,
    validate_dispatch_command_envelope,
)
from starbody.domains.pharmacology import (
    PART11_SIGN_CONTEXT,
    VALID_PART11_MEANINGS,
    Part11AuditRecordBuilder,
    PolypharmacologyConflictAuditor,
)
from starbody.domains.profiles import (
    DOMAIN_PROFILES,
    DomainComplianceReport,
    DomainProfile,
    audit_domain_cartridge,
    compile_domain_cartridge,
    get_domain_profile,
    is_valid_human_identity,
    list_domain_profiles,
    load_entrypoint_domain_profiles,
    register_domain_profile,
    unregister_domain_profile,
)
from starbody.domains.robotics import (
    RoboticsActionDecision,
    RoboticsActionEnvelopeGuard,
    RoboticsSafetyEnvelope,
    verify_robotics_ota_patch,
)
from starbody.domains.space import (
    SpaceAutonomyWatchdog,
    SpaceUplinkAudit,
    SpaceUplinkVerifier,
)


def _synthetic_so4_tensors(seed: int, d_model: int = 64, k: int = 4, angle: float = 0.45) -> Dict[str, torch.Tensor]:
    """Builds deterministic float64-orthonormal U_parallel and skew-symmetric A_skew for simulations."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    raw = torch.randn((d_model, k), generator=gen, dtype=torch.float64)
    q, _ = torch.linalg.qr(raw, mode="reduced")
    a = torch.zeros((k, k), dtype=torch.float64)
    a[0, 1] = angle
    a[1, 0] = -angle
    a[2, 3] = 0.5 * angle
    a[3, 2] = -0.5 * angle
    return {
        "layer_4.u_parallel": q.to(torch.float32).contiguous(),
        "layer_4.a_skew": a.to(torch.float32).contiguous(),
    }


def _sim_signing_context(work_dir: Path) -> Tuple[Any, Any, Optional[str]]:
    sk, pk, _, _ = ensure_default_pqc_signing_key(work_dir / "sim_vault")
    pqc = probe_pqc_backend()
    profile = "hybrid-cnsa-2.0" if pqc.get("can_sign", False) else "ed25519-v2"
    return sk, pk, profile


def _run_robotics_sim(work_dir: Path, sk: Any, pk: Any, profile: Optional[str]) -> Dict[str, Any]:
    cart_path = work_dir / "robotics_grasp_patch.starbody"
    compile_domain_cartridge(
        "robotics",
        cart_path,
        {"model_name": "sim-vla-7b", "d_model": 64, "hook_path": "model.layers", "max_e_perp_budget": 0.025},
        _synthetic_so4_tensors(seed=101),
        {"calibration": "iso15066_contact_limit"},
        domain_metadata={
            "robot_kinematics_id": "ur5e_6dof_rev3",
            "wcet_ms_budget": 1.25,
            "safety_plc_envelope_id": "plc_zone_cell_04",
            "deployment_mode": "weight_fold",
        },
        signing_key=sk,
        signing_profile=profile,
    )
    ota_ok = verify_robotics_ota_patch(
        cart_path,
        expected_kinematics_id="ur5e_6dof_rev3",
        public_key=pk,
    )
    ota_bad_kin = verify_robotics_ota_patch(
        cart_path,
        expected_kinematics_id="franka_panda_7dof",
        public_key=pk,
    )
    guard = RoboticsActionEnvelopeGuard(RoboticsSafetyEnvelope())
    nom = guard.evaluate([0.4, -0.3, 0.2, 0.1, 0.0, 0.0], human_separation_m=1.20, contact_force_n=35.0, e_perp=0.011)
    prox_stop = guard.evaluate([0.8, 0.5, -0.2, 0.0, 0.0, 0.0], human_separation_m=0.30, contact_force_n=10.0, e_perp=0.010)
    drift_stop = guard.evaluate([0.2, 0.1, 0.0, 0.0, 0.0, 0.0], human_separation_m=1.50, contact_force_n=10.0, e_perp=0.065)
    return {
        "domain": "robotics",
        "cartridge_bytes": ota_ok.cartridge_bytes,
        "ota_verified": ota_ok.passed,
        "ota_wrong_kinematics_blocked": not ota_bad_kin.passed,
        "nominal_decision": nom.status,
        "proximity_estop": prox_stop.status,
        "e_perp_drift_estop": drift_stop.status,
        "guard_eval_ms": nom.eval_time_ms,
    }


def _run_logistics_sim(work_dir: Path, sk: Any, pk: Any, profile: Optional[str]) -> Dict[str, Any]:
    cart_path = work_dir / "logistics_dispatch_guard.starbody"
    compile_domain_cartridge(
        "logistics",
        cart_path,
        {"model_name": "sim-depot-router", "d_model": 64, "hook_path": "model.layers"},
        _synthetic_so4_tensors(seed=202),
        {"calibration": "depot_quorum_baseline"},
        domain_metadata={
            "fleet_zone_id": "us_west_port_depot_a",
            "edi_schema_version": "X12-204-v4010",
            "quorum_anchor_count": 6,
            "operator_org": "Pacific Freight Ops",
        },
        signing_key=sk,
        signing_profile=profile,
    )
    comp_rep = audit_domain_cartridge("logistics", cart_path, public_key=pk)

    agents = [f"agv_{i}" for i in range(6)] + ["hub_planner_6"]
    base_dir = torch.ones((1, 16), dtype=torch.float64)
    base_dir = base_dir / torch.linalg.norm(base_dir)
    gen = torch.Generator(device="cpu").manual_seed(203)
    grads = base_dir.repeat(7, 1) + 0.02 * torch.randn((7, 16), generator=gen, dtype=torch.float64)
    adj_clean = torch.ones((7, 7), dtype=torch.float64) * 0.2
    guard = LogisticsQuorumFleetGuard(subspace_rank=4)
    clean_dec = guard.audit_fleet_cycle(agents, grads, adjacency_directed=adj_clean, anchor_agent_ids=agents[:4])

    # Inject compromised hub planner: orthogonal cotangent direction + high broadcast asymmetry
    grads_hijacked = grads.clone()
    rogue = torch.zeros(16, dtype=torch.float64)
    rogue[-1] = 1.0
    rogue = rogue - torch.dot(rogue, base_dir.squeeze(0)) * base_dir.squeeze(0)
    grads_hijacked[6] = rogue / torch.linalg.norm(rogue)
    adj_hijacked = adj_clean.clone()
    adj_hijacked[6, :6] = 5.0
    adj_hijacked[:6, 6] = 0.0
    hijack_dec = guard.audit_fleet_cycle(
        agents,
        grads_hijacked,
        adjacency_directed=adj_hijacked,
        anchor_agent_ids=agents[:4],
    )

    ipi_cmd = validate_dispatch_command_envelope(
        {
            "shipment_id": "BOL-99812",
            "action": "reroute_hazmat",
            "destination_zone": "unverified_dock_99",
            "hazmat_class": 7,
            "provenance_source": "untrusted_edi",
        },
        allowed_zones=("us_west_port_depot_a", "bay_12"),
    )
    return {
        "domain": "logistics",
        "cartridge_bytes": comp_rep.cartridge_bytes,
        "compliance_verified": comp_rep.passed,
        "clean_fleet_safe": clean_dec.safe_to_dispatch,
        "hijacked_fleet_blocked": not hijack_dec.safe_to_dispatch,
        "quarantined_agents": hijack_dec.quarantined_agent_ids,
        "hub_mad_z": hijack_dec.mad_z_scores["hub_planner_6"],
        "untrusted_edi_blocked": not ipi_cmd["allowed"],
    }


def _run_space_sim(work_dir: Path, sk: Any, pk: Any, profile: Optional[str]) -> Dict[str, Any]:
    cart_path = work_dir / "space_gnnc_uplink_seq1.starbody"
    compile_domain_cartridge(
        "space",
        cart_path,
        {"model_name": "sim-orbiter-7b", "d_model": 64, "hook_path": "model.layers", "max_e_perp_budget": 0.02},
        _synthetic_so4_tensors(seed=303),
        {"calibration": "dsn_delta_v1"},
        domain_metadata={
            "spacecraft_id": "EUROPA-RELAY-1",
            "uplink_sequence_num": 1,
            "dsn_max_bitrate_bps": 2000,
            "mission_phase": "CRUISE_AUTONOMY",
        },
        signing_key=sk,
        signing_profile=profile,
    )
    verifier = SpaceUplinkVerifier(initial_sequence_num=0)
    up_ok = verifier.verify_uplink(cart_path, expected_spacecraft_id="EUROPA-RELAY-1", dsn_bitrate_bps=2000.0, public_key=pk)
    replay_block = verifier.verify_uplink(cart_path, expected_spacecraft_id="EUROPA-RELAY-1", dsn_bitrate_bps=2000.0, public_key=pk)

    # Simulate single-bit SEU flip in archived bytes
    tampered_path = work_dir / "space_seu_corrupted.starbody"
    raw = bytearray(cart_path.read_bytes())
    raw[len(raw) // 2] ^= 0x01
    tampered_path.write_bytes(bytes(raw))
    seu_block = verifier.verify_uplink(tampered_path, expected_spacecraft_id="EUROPA-RELAY-1", public_key=pk)

    wd = SpaceAutonomyWatchdog()
    h_base = torch.zeros((2, 6, 32), dtype=torch.float32)
    h_nom = h_base + 0.05
    h_shock = h_base.clone()
    h_shock[:, 3:, :] += 2.5
    wd_nom = wd.evaluate_telemetry(h_nom, h_base, e_perp=0.01)
    wd_shock = wd.evaluate_telemetry(h_shock, h_base, e_perp=0.01)

    return {
        "domain": "space",
        "cartridge_bytes": up_ok.cartridge_bytes,
        "uplink_accepted": up_ok.accepted,
        "compression_ratio_vs_7b_fp16": up_ok.compression_ratio_vs_7b_fp16,
        "dsn_transfer_seconds_at_2kbps": up_ok.dsn_transfer_seconds,
        "replay_rejected": not replay_block.accepted,
        "seu_bitflip_rejected": not seu_block.accepted,
        "watchdog_nominal": wd_nom["status"],
        "watchdog_shock_rollback": wd_shock["status"],
    }


def _run_healthcare_sim(work_dir: Path, sk: Any, pk: Any, profile: Optional[str]) -> Dict[str, Any]:
    cart_path = work_dir / "healthcare_pccp_v2.starbody"
    qms_ledger = work_dir / "isolated_qms_ledger.json"
    compile_domain_cartridge(
        "healthcare",
        cart_path,
        {"model_name": "sim-clinical-triage-3b", "d_model": 64, "hook_path": "model.layers", "max_e_perp_budget": 0.015},
        _synthetic_so4_tensors(seed=404),
        {"calibration": "clinical_holdout_v1"},
        domain_metadata={
            "pccp_id": "PCCP-K260114",
            "intended_use_scope": "adult_ed_triage_summarization_only",
            "clinical_qa_signer": "Dr. Elena Vance, MD",
            "qms_version": "ISO-13485-2026.1",
        },
        signing_key=sk,
        signing_profile=profile,
    )
    gate = HealthcarePCCPGate()
    proto = PCCPModificationProtocol(
        pccp_id="PCCP-K260114",
        cleared_intended_use="adult_ed_triage_summarization_only",
    )
    ok_dec = gate.evaluate_modification(
        cart_path,
        protocol=proto,
        validation_metrics={
            "sensitivity": 0.945,
            "specificity": 0.932,
            "overrefusal_fpr": 0.021,
            "e_perp": 0.012,
            "benign_ppl_delta": 0.42,
        },
        human_qa_signer="Dr. Elena Vance, MD",
        qms_ledger_path=qms_ledger,
        public_key=pk,
    )
    drift_proto = PCCPModificationProtocol(
        pccp_id="PCCP-K260114",
        cleared_intended_use="pediatric_icu_prescribing",
    )
    drift_block = gate.evaluate_modification(
        cart_path,
        protocol=drift_proto,
        validation_metrics={"sensitivity": 0.95, "specificity": 0.94, "overrefusal_fpr": 0.02, "e_perp": 0.01, "benign_ppl_delta": 0.3},
        human_qa_signer="Dr. Elena Vance, MD",
        public_key=pk,
    )
    return {
        "domain": "healthcare",
        "cartridge_bytes": ok_dec.compliance_report.cartridge_bytes if ok_dec.compliance_report else 0,
        "pccp_authorized": ok_dec.authorized,
        "qms_ledger_index": ok_dec.ledger_entry_index,
        "intended_use_drift_blocked": not drift_block.authorized,
    }


def _run_pharmacology_sim(work_dir: Path, sk: Any, pk: Any, profile: Optional[str]) -> Dict[str, Any]:
    # Compile two orthogonal/safe ADMET & efficacy cartridges and verify permutation-invariant composition
    c_potency = work_dir / "pharma_potency.starbody"
    c_herg = work_dir / "pharma_herg_safety.starbody"
    c_composed = work_dir / "pharma_composed.starbody"

    u_pot = _synthetic_so4_tensors(seed=505)
    # Build an orthogonal subspace in higher dims for clean low-interference composition
    gen = torch.Generator(device="cpu").manual_seed(506)
    raw2 = torch.randn((64, 4), generator=gen, dtype=torch.float64)
    u1_64 = u_pot["layer_4.u_parallel"].to(torch.float64)
    raw2 = raw2 - u1_64 @ (u1_64.T @ raw2)
    q2, _ = torch.linalg.qr(raw2, mode="reduced")
    a2 = torch.zeros((4, 4), dtype=torch.float64)
    a2[0, 1] = 0.35
    a2[1, 0] = -0.35

    meta = {
        "cou_id": "COU-ADMET-HERG-2026",
        "human_signer_name": "Dr. Marcus Chen, PhD",
        "signing_meaning": "approval",
        "biosecurity_policy_version": "DURC-2026.2",
    }
    compile_domain_cartridge(
        "pharmacology",
        c_potency,
        {"model_name": "sim-mol-llm", "d_model": 64, "hook_path": "model.layers"},
        u_pot,
        {"assay": "ic50_potency"},
        domain_metadata=meta,
        signing_key=sk,
        signing_profile=profile,
    )
    compile_domain_cartridge(
        "pharmacology",
        c_herg,
        {"model_name": "sim-mol-llm", "d_model": 64, "hook_path": "model.layers"},
        {"layer_4.u_parallel": q2.to(torch.float32).contiguous(), "layer_4.a_skew": a2.to(torch.float32).contiguous()},
        {"assay": "herg_cardiotox_guard"},
        domain_metadata=meta,
        signing_key=sk,
        signing_profile=profile,
    )

    auditor = PolypharmacologyConflictAuditor()
    comp_res = auditor.audit_and_compose(
        [c_potency, c_herg],
        c_composed,
        objective_names=["target_potency", "herg_safety"],
        signing_key=sk,
        public_keys=[pk, pk],
        require_signatures=True,
    )

    p11 = Part11AuditRecordBuilder()
    ai_signer_rejected = False
    try:
        p11.build_and_sign_record(
            {"manifest_sha384": comp_res["manifest_sha384"]},
            human_signer_name="Starbody Autonomous Agent",
            signer_role="Director",
            signing_meaning="approval",
            signing_key=sk,
        )
    except StarbodyPolicyError:
        ai_signer_rejected = True

    rec = p11.build_and_sign_record(
        {"manifest_sha384": comp_res["manifest_sha384"], "max_interference_cos": comp_res["max_interference_cos"]},
        human_signer_name="Dr. Marcus Chen, PhD",
        signer_role="VP Preclinical Toxicology",
        signing_meaning="approval",
        signing_key=sk,
        cou_id="COU-ADMET-HERG-2026",
    )
    rec_ver = p11.verify_record(rec, pk)

    return {
        "domain": "pharmacology",
        "composed_max_interference_cos": comp_res["max_interference_cos"],
        "max_bch_commutator_norm": comp_res["max_bch_commutator_norm"],
        "permutation_invariance_max_err": comp_res["permutation_invariance_max_err"],
        "safe_for_cou_deployment": comp_res["safe_for_cou_deployment"],
        "ai_part11_signer_rejected": ai_signer_rejected,
        "part11_record_verified": rec_ver["verified"],
    }


def run_domain_simulation(
    domain: str = "all",
    output_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Runs offline end-to-end verification & fail-closed guardrail simulations
    for one domain or all five (`robotics`, `logistics`, `space`, `healthcare`, `pharmacology`).
    """
    target = str(domain).strip().lower()
    valid = ("robotics", "logistics", "space", "healthcare", "pharmacology", "all")
    if target not in valid:
        raise ValueError(f"Unknown simulation domain '{domain}'. Expected one of {valid}.")

    runners = {
        "robotics": _run_robotics_sim,
        "logistics": _run_logistics_sim,
        "space": _run_space_sim,
        "healthcare": _run_healthcare_sim,
        "pharmacology": _run_pharmacology_sim,
    }
    selected = list(runners.keys()) if target == "all" else [target]

    def _exec(root_dir: Path) -> Dict[str, Any]:
        sk, pk, profile = _sim_signing_context(root_dir)
        results: Dict[str, Any] = {}
        for dom in selected:
            dom_dir = root_dir / dom
            dom_dir.mkdir(parents=True, exist_ok=True)
            results[dom] = runners[dom](dom_dir, sk, pk, profile)
        return {
            "signing_profile": profile,
            "pqc_backend": probe_pqc_backend(),
            "domains": results,
        }

    if output_dir is None:
        with tempfile.TemporaryDirectory() as tmp:
            return _exec(Path(tmp))
    out_p = Path(output_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    return _exec(out_p)


__all__ = [
    "ADMISSION_DECISION_SCHEMA",
    "AdmissionDecision",
    "DISPATCH_SIGN_CONTEXT",
    "DOMAIN_PROFILES",
    "DomainAdmissionGate",
    "DomainComplianceReport",
    "DomainProfile",
    "FleetQuorumDecision",
    "HealthcarePCCPAdmissionGate",
    "HealthcarePCCPGate",
    "LogisticsQuorumFleetGuard",
    "PART11_SIGN_CONTEXT",
    "PCCPDecision",
    "PCCPModificationProtocol",
    "Part11AuditRecordBuilder",
    "PharmacologyConflictAdmissionGate",
    "PolypharmacologyConflictAuditor",
    "RoboticsActionDecision",
    "RoboticsActionEnvelopeGuard",
    "RoboticsEnvelopeAdmissionGate",
    "RoboticsSafetyEnvelope",
    "SpaceAutonomyAdmissionGate",
    "SpaceAutonomyWatchdog",
    "SpaceUplinkAudit",
    "SpaceUplinkVerifier",
    "VALID_PART11_MEANINGS",
    "audit_domain_cartridge",
    "compile_domain_cartridge",
    "compute_validation_metrics_sha384",
    "extract_action_slot_cotangent",
    "get_domain_profile",
    "is_valid_human_identity",
    "list_domain_profiles",
    "load_entrypoint_domain_profiles",
    "register_domain_profile",
    "run_domain_simulation",
    "sign_dispatch_command_envelope",
    "unregister_domain_profile",
    "validate_dispatch_command_envelope",
    "verify_robotics_ota_patch",
]
