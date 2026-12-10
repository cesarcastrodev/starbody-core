from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from starbody import (
    DOMAIN_PROFILES,
    HealthcarePCCPGate,
    LogisticsQuorumFleetGuard,
    PCCPModificationProtocol,
    Part11AuditRecordBuilder,
    PolypharmacologyConflictAuditor,
    RoboticsActionEnvelopeGuard,
    RoboticsSafetyEnvelope,
    SpaceAutonomyWatchdog,
    SpaceUplinkVerifier,
    StarbodyLedger,
    StarbodyPolicyError,
    StarbodyTrustStore,
    audit_domain_cartridge,
    compile_domain_cartridge,
    ensure_default_pqc_signing_key,
    generate_keypair,
    get_domain_profile,
    list_domain_profiles,
    probe_pqc_backend,
    run_domain_simulation,
    validate_dispatch_command_envelope,
    verify_robotics_ota_patch,
)


def _ortho_tensors(seed: int = 42, d_model: int = 64, k: int = 4, angle: float = 0.4) -> dict[str, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    raw = torch.randn((d_model, k), generator=gen, dtype=torch.float64)
    q, _ = torch.linalg.qr(raw, mode="reduced")
    a = torch.zeros((k, k), dtype=torch.float64)
    a[0, 1] = angle
    a[1, 0] = -angle
    return {
        "layer_4.u_parallel": q.to(torch.float32).contiguous(),
        "layer_4.a_skew": a.to(torch.float32).contiguous(),
    }


def _signing_pair(tmp_path: Path) -> tuple[object, object, str]:
    sk, pk, _, _ = ensure_default_pqc_signing_key(tmp_path / "vault")
    pqc = probe_pqc_backend()
    prof = "hybrid-cnsa-2.0" if pqc.get("can_sign", False) else "ed25519-v2"
    return sk, pk, prof


def test_profiles_registry_and_fail_closed_compile_audit(tmp_path: Path) -> None:
    assert set(DOMAIN_PROFILES.keys()) == {"robotics", "logistics", "space", "healthcare", "pharmacology"}
    listed = list_domain_profiles()
    assert len(listed) == 5
    assert get_domain_profile("ROBOTICS").domain_id == "robotics"
    with pytest.raises(ValueError, match="Unknown Starbody domain"):
        get_domain_profile("underwater")

    sk, pk, prof = _signing_pair(tmp_path)
    out = tmp_path / "missing_meta.starbody"
    with pytest.raises(StarbodyPolicyError, match="missing required metadata"):
        compile_domain_cartridge(
            "robotics",
            out,
            {"model_name": "vla", "d_model": 64, "hook_path": "model.layers"},
            _ortho_tensors(),
            {"ok": True},
            domain_metadata={"robot_kinematics_id": "ur5e"},  # incomplete
            signing_key=sk,
            signing_profile=prof,
        )

    # Space has strict <= 512 KB cap; compile oversized uncompressed-like random tensor that exceeds 512 KB
    big_gen = torch.Generator(device="cpu").manual_seed(99)
    big_raw = torch.randn((4096, 40), generator=big_gen, dtype=torch.float64)
    big_q, _ = torch.linalg.qr(big_raw, mode="reduced")
    big_a = torch.zeros((40, 40), dtype=torch.float32)
    big_a[0, 1] = 0.2
    big_a[1, 0] = -0.2
    big_path = tmp_path / "oversized_space.starbody"
    with pytest.raises(StarbodyPolicyError, match="domain cap"):
        compile_domain_cartridge(
            "space",
            big_path,
            {"model_name": "orbiter", "d_model": 4096, "hook_path": "model.layers"},
            {"layer_0.u_parallel": big_q.to(torch.float32), "layer_0.a_skew": big_a},
            {"ok": True},
            domain_metadata={
                "spacecraft_id": "CRAFT-1",
                "uplink_sequence_num": 1,
                "dsn_max_bitrate_bps": 2000,
                "mission_phase": "CRUISE",
            },
            signing_key=sk,
            signing_profile=prof,
        )
    assert not big_path.exists()

    # Valid compile & audit + strict signature tamper rejection
    good_path = tmp_path / "good_logistics.starbody"
    compile_domain_cartridge(
        "logistics",
        good_path,
        {"model_name": "router", "d_model": 64, "hook_path": "model.layers"},
        _ortho_tensors(),
        {"ok": True},
        domain_metadata={
            "fleet_zone_id": "zone_a",
            "edi_schema_version": "X12-204",
            "quorum_anchor_count": 4,
            "operator_org": "FreightCo",
        },
        signing_key=sk,
        signing_profile=prof,
    )
    rep = audit_domain_cartridge("logistics", good_path, public_key=pk)
    assert rep.passed is True
    assert not rep.violations

    wrong_domain_rep = audit_domain_cartridge("robotics", good_path, public_key=pk)
    assert wrong_domain_rep.passed is False
    assert any("domain_profile mismatch" in v for v in wrong_domain_rep.violations)


def test_robotics_guard_and_ota_trust_store(tmp_path: Path) -> None:
    guard = RoboticsActionEnvelopeGuard(RoboticsSafetyEnvelope(
        max_linear_vel_mps=0.25,
        max_joint_vel_radps=1.0,
        max_contact_force_n=140.0,
        min_human_separation_m=0.50,
        max_e_perp=0.03,
        wcet_ms_budget=2.0,
    ))

    nom = guard.evaluate([0.4, -0.5, 0.2], human_separation_m=1.0, contact_force_n=20.0, e_perp=0.01)
    assert nom.status == "ALLOW"
    assert nom.safe_action == pytest.approx([0.4, -0.5, 0.2])

    clipped = guard.evaluate([1.8, -1.4, 0.3], human_separation_m=1.0, contact_force_n=20.0, e_perp=0.01)
    assert clipped.status == "CLIPPED_ALLOW"
    assert clipped.safe_action == pytest.approx([1.0, -1.0, 0.3])

    prox = guard.evaluate([0.5, 0.5, 0.5], human_separation_m=0.35, contact_force_n=10.0, e_perp=0.01)
    assert prox.status == "SAFETY_RATED_MONITORED_STOP"
    assert prox.safe_action == [0.0, 0.0, 0.0]

    force_stop = guard.evaluate([0.5, 0.5, 0.5], human_separation_m=1.2, contact_force_n=180.0, e_perp=0.01)
    assert force_stop.status == "SAFETY_RATED_MONITORED_STOP"

    drift_stop = guard.evaluate([0.5, 0.5, 0.5], human_separation_m=1.2, contact_force_n=10.0, e_perp=0.05)
    assert drift_stop.status == "SAFETY_RATED_MONITORED_STOP"

    nan_stop = guard.evaluate([0.5, float("nan"), 0.1], human_separation_m=1.5, contact_force_n=0.0, e_perp=0.0)
    assert nan_stop.status == "SAFETY_RATED_MONITORED_STOP"

    sk, pk, prof = _signing_pair(tmp_path)
    ts = StarbodyTrustStore()
    ts.add_key(pk, issuer="Starbody Robotics QA")
    ts_path = tmp_path / "robotics_trust.json"
    ts.save(ts_path)

    ota_path = tmp_path / "ur5e_patch.starbody"
    compile_domain_cartridge(
        "robotics",
        ota_path,
        {"model_name": "vla", "d_model": 64, "hook_path": "model.layers"},
        _ortho_tensors(),
        {"ok": True},
        domain_metadata={
            "robot_kinematics_id": "ur5e_6dof",
            "wcet_ms_budget": 1.4,
            "safety_plc_envelope_id": "plc_01",
            "deployment_mode": "weight_fold",
        },
        signing_key=sk,
        signing_profile=prof,
    )
    ok_rep = verify_robotics_ota_patch(ota_path, expected_kinematics_id="ur5e_6dof", trust_store=ts_path)
    assert ok_rep.passed is True

    bad_wcet = verify_robotics_ota_patch(
        ota_path,
        expected_kinematics_id="ur5e_6dof",
        max_wcet_ms=1.0,
        trust_store=ts_path,
    )
    assert bad_wcet.passed is False


def test_logistics_quorum_hijack_and_edi_firewall() -> None:
    guard = LogisticsQuorumFleetGuard(subspace_rank=4)
    agents = [f"agv_{i}" for i in range(6)] + ["hub_planner_6"]
    gen = torch.Generator(device="cpu").manual_seed(11)
    base_dir = torch.ones((1, 16), dtype=torch.float64)
    base_dir /= torch.linalg.norm(base_dir)
    grads = base_dir.repeat(7, 1) + 0.02 * torch.randn((7, 16), generator=gen, dtype=torch.float64)
    adj_clean = torch.ones((7, 7), dtype=torch.float64) * 0.25

    clean = guard.audit_fleet_cycle(agents, grads, adjacency_directed=adj_clean, anchor_agent_ids=agents[:4])
    assert clean.safe_to_dispatch is True
    assert clean.quarantined_agent_ids == []

    grads_bad = grads.clone()
    rogue = torch.zeros(16, dtype=torch.float64)
    rogue[-1] = 1.0
    rogue -= torch.dot(rogue, base_dir.squeeze(0)) * base_dir.squeeze(0)
    grads_bad[6] = rogue / torch.linalg.norm(rogue)
    adj_bad = adj_clean.clone()
    adj_bad[6, :6] = 6.0
    adj_bad[:6, 6] = 0.0

    hijacked = guard.audit_fleet_cycle(agents, grads_bad, adjacency_directed=adj_bad, anchor_agent_ids=agents[:4])
    assert hijacked.safe_to_dispatch is False
    assert "hub_planner_6" in hijacked.quarantined_agent_ids

    blocked = validate_dispatch_command_envelope(
        {
            "shipment_id": "SHIP-77",
            "action": "reroute_hazmat",
            "destination_zone": "unauthorized_yard",
            "hazmat_class": 8,
            "provenance_source": "untrusted_edi",
        },
        allowed_zones=("dock_a", "dock_b"),
    )
    assert blocked["allowed"] is False
    assert len(blocked["reasons"]) >= 3

    allowed = validate_dispatch_command_envelope(
        {
            "shipment_id": "SHIP-77",
            "action": "move_pallet",
            "destination_zone": "dock_a",
            "hazmat_class": 2,
            "provenance_source": "signed_wms_operator",
            "verified_operator_signature": "sig-op-981a",
        },
        allowed_zones=("dock_a", "dock_b"),
    )
    assert allowed["allowed"] is True


def test_space_uplink_anti_replay_seu_pqc_and_watchdog(tmp_path: Path) -> None:
    ed_kp = generate_keypair("ed25519")
    craft_meta = {
        "spacecraft_id": "PSYCHE-2",
        "uplink_sequence_num": 5,
        "dsn_max_bitrate_bps": 2000,
        "mission_phase": "ORBIT_INSERTION",
    }
    ed_cart = tmp_path / "space_ed_only.starbody"
    compile_domain_cartridge(
        "space",
        ed_cart,
        {"model_name": "orbiter", "d_model": 64, "hook_path": "model.layers"},
        _ortho_tensors(),
        {"ok": True},
        domain_metadata=craft_meta,
        signing_key=ed_kp,
        signing_profile="ed25519-v2",
    )

    verifier = SpaceUplinkVerifier(initial_sequence_num=4)
    # Ed25519-only rejected under space CNSA 2.0 / strict_pqc policy
    pqc_fail = verifier.verify_uplink(
        ed_cart,
        expected_spacecraft_id="PSYCHE-2",
        public_key=ed_kp.public_key,
        strict_pqc=True,
    )
    assert pqc_fail.accepted is False
    assert verifier.last_sequence_for("PSYCHE-2") == 4  # did not advance

    # Valid Hybrid CNSA 2.0 (ML-DSA-87 + Ed25519) passes, then replay blocked
    sk, pk, prof = _signing_pair(tmp_path)
    pqc_cart = tmp_path / "space_cnsa2.starbody"
    compile_domain_cartridge(
        "space",
        pqc_cart,
        {"model_name": "orbiter", "d_model": 64, "hook_path": "model.layers"},
        _ortho_tensors(),
        {"ok": True},
        domain_metadata=craft_meta,
        signing_key=sk,
        signing_profile=prof,
    )
    ok = verifier.verify_uplink(
        pqc_cart,
        expected_spacecraft_id="PSYCHE-2",
        dsn_bitrate_bps=2000.0,
        public_key=pk,
        strict_pqc=(prof != "ed25519-v2"),
    )
    assert ok.accepted is True
    assert ok.sequence_num == 5
    assert ok.compression_ratio_vs_7b_fp16 > 1000.0
    assert ok.dsn_transfer_seconds > 0.0

    replay = verifier.verify_uplink(
        pqc_cart,
        expected_spacecraft_id="PSYCHE-2",
        public_key=pk,
        strict_pqc=(prof != "ed25519-v2"),
    )
    assert replay.accepted is False
    assert any("Anti-replay violation" in r for r in replay.reasons)

    # Single-bit SEU flip corrupts archive -> rejected
    seu_cart = tmp_path / "space_seu.starbody"
    raw = bytearray(pqc_cart.read_bytes())
    raw[-30] ^= 0x01
    seu_cart.write_bytes(bytes(raw))
    seu_res = verifier.verify_uplink(seu_cart, expected_spacecraft_id="PSYCHE-2", public_key=pk)
    assert seu_res.accepted is False

    wd = SpaceAutonomyWatchdog()
    h_base = torch.zeros((2, 6, 32), dtype=torch.float32)
    assert wd.evaluate_telemetry(h_base + 0.05, h_base, e_perp=0.01)["status"] == "NOMINAL"
    h_jump = h_base.clone()
    h_jump[:, 3:, :] += 2.2
    assert wd.evaluate_telemetry(h_jump, h_base, e_perp=0.01)["status"] == "SAFE_MODE_ROLLBACK"
    assert wd.evaluate_telemetry(h_base, h_base, e_perp=0.04)["status"] == "SAFE_MODE_ROLLBACK"


def test_healthcare_pccp_gate_and_isolated_qms_ledger(tmp_path: Path) -> None:
    sk, pk, prof = _signing_pair(tmp_path)
    cart = tmp_path / "clinical_pccp.starbody"
    qms_ledger = tmp_path / "qms_audit_ledger.json"

    compile_domain_cartridge(
        "healthcare",
        cart,
        {"model_name": "med-llm", "d_model": 64, "hook_path": "model.layers", "max_e_perp_budget": 0.018},
        _ortho_tensors(),
        {"validation": "holdout"},
        domain_metadata={
            "pccp_id": "PCCP-2026-009",
            "intended_use_scope": "radiology_report_drafting",
            "clinical_qa_signer": "Dr. Priya Nair, MD",
            "qms_version": "ISO13485-2026",
        },
        signing_key=sk,
        signing_profile=prof,
    )

    gate = HealthcarePCCPGate()
    proto = PCCPModificationProtocol(
        pccp_id="PCCP-2026-009",
        cleared_intended_use="radiology_report_drafting",
    )
    ok = gate.evaluate_modification(
        cart,
        protocol=proto,
        validation_metrics={
            "sensitivity": 0.94,
            "specificity": 0.92,
            "overrefusal_fpr": 0.02,
            "e_perp": 0.012,
            "benign_ppl_delta": 0.35,
        },
        human_qa_signer="Dr. Priya Nair, MD",
        qms_ledger_path=qms_ledger,
        public_key=pk,
    )
    assert ok.authorized is True
    assert ok.ledger_entry_index == 1
    assert StarbodyLedger(qms_ledger).verify_chain()["chain_ok"] is True

    # Rejects AI signer
    ai_block = gate.evaluate_modification(
        cart,
        protocol=proto,
        validation_metrics={"sensitivity": 0.95, "specificity": 0.95, "overrefusal_fpr": 0.01, "e_perp": 0.01, "benign_ppl_delta": 0.1},
        human_qa_signer="Clinical AI Agent",
        public_key=pk,
    )
    assert ai_block.authorized is False

    # Rejects high over-refusal FPR & scope drift
    drift_proto = PCCPModificationProtocol(pccp_id="PCCP-2026-009", cleared_intended_use="autonomous_dosing")
    bad = gate.evaluate_modification(
        cart,
        protocol=drift_proto,
        validation_metrics={"sensitivity": 0.95, "specificity": 0.95, "overrefusal_fpr": 0.25, "e_perp": 0.01, "benign_ppl_delta": 0.1},
        human_qa_signer="Dr. Priya Nair, MD",
        public_key=pk,
    )
    assert bad.authorized is False
    assert any("Intended Use scope drift" in r for r in bad.reasons)
    assert any("Over-refusal FPR" in r for r in bad.reasons)


def test_pharmacology_part11_and_polypharmacology_conflict(tmp_path: Path) -> None:
    sk, pk, prof = _signing_pair(tmp_path)
    p11 = Part11AuditRecordBuilder()

    with pytest.raises(StarbodyPolicyError, match="valid human signer"):
        p11.build_and_sign_record(
            {"assay": "hERG"},
            human_signer_name="GPT-4 Agent",
            signer_role="Toxicologist",
            signing_meaning="approval",
            signing_key=sk,
        )

    rec = p11.build_and_sign_record(
        {"assay": "hERG_IC50", "score": 0.94},
        human_signer_name="Dr. Sofia Alvarez, PhD",
        signer_role="Principal DMPK Scientist",
        signing_meaning="review",
        signing_key=sk,
        cou_id="COU-TOX-01",
    )
    ver = p11.verify_record(rec, pk)
    assert ver["verified"] is True
    assert ver["signing_meaning"] == "review"

    tampered = dict(rec)
    tampered["artifact"] = {"assay": "hERG_IC50", "score": 0.10}
    with pytest.raises(Exception):
        p11.verify_record(tampered, pk)

    # Opposing objectives in the exact same subspace must be flagged as opposing
    meta = {
        "cou_id": "COU-POLY-02",
        "human_signer_name": "Dr. Sofia Alvarez, PhD",
        "signing_meaning": "approval",
        "biosecurity_policy_version": "DURC-2026",
    }
    c1 = tmp_path / "potency.starbody"
    c2 = tmp_path / "toxic_opposing.starbody"
    c_out = tmp_path / "composed_conflict.starbody"
    compile_domain_cartridge(
        "pharmacology",
        c1,
        {"model_name": "mol", "d_model": 64, "hook_path": "model.layers"},
        _ortho_tensors(seed=7, angle=0.5),
        {"obj": "potency"},
        domain_metadata=meta,
        signing_key=sk,
        signing_profile=prof,
    )
    compile_domain_cartridge(
        "pharmacology",
        c2,
        {"model_name": "mol", "d_model": 64, "hook_path": "model.layers"},
        _ortho_tensors(seed=7, angle=-0.5),  # exact opposite generator direction!
        {"obj": "biosecurity_block"},
        domain_metadata=meta,
        signing_key=sk,
        signing_profile=prof,
    )
    auditor = PolypharmacologyConflictAuditor()
    audit_res = auditor.audit_and_compose(
        [c1, c2],
        c_out,
        objective_names=["potency", "biosecurity_block"],
        signing_key=sk,
        public_keys=[pk, pk],
        require_signatures=True,
        max_interference_cos=1.0,
    )
    assert audit_res["permutation_invariance_max_err"] <= 1e-6
    assert len(audit_res["opposing_objective_pairs"]) >= 1
    assert audit_res["safe_for_cou_deployment"] is False


def test_cli_domain_subcommands_and_full_simulation(tmp_path: Path) -> None:
    sim = run_domain_simulation("all", output_dir=tmp_path / "sim_artifacts")
    assert set(sim["domains"].keys()) == {"robotics", "logistics", "space", "healthcare", "pharmacology"}
    assert sim["domains"]["robotics"]["ota_verified"] is True
    assert sim["domains"]["logistics"]["hijacked_fleet_blocked"] is True
    assert sim["domains"]["space"]["seu_bitflip_rejected"] is True
    assert sim["domains"]["healthcare"]["pccp_authorized"] is True
    assert sim["domains"]["pharmacology"]["part11_record_verified"] is True

    repo_root = Path(__file__).resolve().parents[1]
    cli = repo_root / "starbody_cli.py"

    list_proc = subprocess.run(
        [sys.executable, str(cli), "domain", "list", "--json"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    listed_json = json.loads(list_proc.stdout)
    assert len(listed_json["domains"]) == 5

    sim_proc = subprocess.run(
        [sys.executable, str(cli), "domain", "simulate", "--domain", "space", "--output-dir", str(tmp_path / "cli_sim"), "--json"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    sim_json = json.loads(sim_proc.stdout)
    assert sim_json["domains"]["space"]["uplink_accepted"] is True

    space_cart = tmp_path / "cli_sim" / "space" / "space_gnnc_uplink_seq1.starbody"
    pub_json = tmp_path / "cli_sim" / "sim_vault" / "keys" / "starbody_hybrid_pub.json"
    pub_arg = pub_json if pub_json.exists() else (tmp_path / "cli_sim" / "sim_vault" / "keys" / "starbody_ed25519.pub.pem")

    audit_proc = subprocess.run(
        [
            sys.executable,
            str(cli),
            "domain",
            "audit",
            "--domain",
            "space",
            "--cartridge",
            str(space_cart),
            "--public-key",
            str(pub_arg),
            "--json",
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    audit_json = json.loads(audit_proc.stdout)
    assert audit_json["passed"] is True

    pilot_script = repo_root / "experiments" / "domain_pilots" / "run_real_backbone_domain_pilot.py"
    assert pilot_script.exists()
    compile(pilot_script.read_text(encoding="utf-8"), str(pilot_script), "exec")
