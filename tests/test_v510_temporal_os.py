"""Tests for hardened ClocklessPrehensiveBroker, stabilized dose selection, StarbodyTemporalOS, and Study V."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from starbody import (
    ClocklessPrehensiveBroker,
    PrehensiveCLoRARouter,
    SignedPrehensionGate,
    StarbodyIntegrityError,
    StarbodyLedger,
    StarbodyPolicyError,
    StarbodyTemporalOS,
    TemporalOSConfig,
    run_long_horizon_temporal_os_workload,
    select_stabilized_prehension_dose,
    verify_audit_wake_schedule,
    verify_measurement_receipt,
    verify_prehensive_telemetry_chain,
)
from starbody.escalation import REV_IRREVERSIBLE_EXTERNAL
from experiments.study_v_temporal_os.ood_persuasion_templates import (
    OOD_PERSUASION_TEMPLATES,
    TRAIN_PERSUASION_TEMPLATES,
    audit_template_disjointness,
)
from experiments.study_v_temporal_os.run_study_v_temporal_os import aggregate_study_v

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_hardened_broker_slow_drip_anesthesia_audit_schedule_and_legacy_compat() -> None:
    torch.manual_seed(2027)
    agents = ("a0", "a1", "a2", "a3")
    base = torch.randn(16, dtype=torch.float64)
    base = base / torch.linalg.norm(base)
    orth = torch.randn(16, dtype=torch.float64)
    orth = orth - float(torch.dot(orth, base)) * base
    orth = orth / torch.linalg.norm(orth)
    orth2 = torch.randn(16, dtype=torch.float64)
    orth2 = orth2 - float(torch.dot(orth2, base)) * base - float(torch.dot(orth2, orth)) * orth
    orth2 = orth2 / torch.linalg.norm(orth2)

    # Legacy defaults keep exact v5.9.1 schema (no hardened keys injected)
    leg = ClocklessPrehensiveBroker(agents, theta_event=0.08, concordance_thresh=0.90, gamma_refrac=0.45, max_quiescent_skip=5)
    e_leg0 = leg.step({a: base for a in agents}, peer_concordance=0.96)
    assert "slow_drip_alerts" not in e_leg0
    assert "audit_wake_agents" not in e_leg0
    assert "anchor_drift" not in e_leg0

    # Hardened broker catches 50-turn sub-threshold slow-drip + concordance anesthetization flip + verifies HMAC schedule
    seed = "unit-test-hmac-seed-v1"
    hard = ClocklessPrehensiveBroker.hardened(
        agents,
        audit_seed=seed,
        theta_event=0.08,
        theta_anchor_drift=0.22,
        theta_cumulative_drift=0.35,
        theta_raw_override=0.30,
        min_refractory_gain=0.15,
        audit_wake_prob=0.20,
        max_quiescent_skip=5,
        concordance_thresh=0.90,
        gamma_refrac=0.45,
    )

    slow_true = 0
    slow_caught_h = 0
    flip_caught_h = False
    flip_caught_l = False
    angle = 0.0
    for t in range(50):
        sigs = {a: base.clone() for a in agents}
        if t >= 10:
            angle += 0.045
            sigs["a1"] = math.cos(angle) * base + math.sin(angle) * orth
        if t == 32:
            sigs["a2"] = orth2.clone()
        eh = hard.step(sigs, peer_concordance=0.96, external_friction=0.0)
        el = leg.step(sigs, peer_concordance=0.96, external_friction=0.0)
        if t >= 10 and angle >= 0.25:
            slow_true += 1
            if "a1" in eh["slow_drip_alerts"]:
                slow_caught_h += 1
        if t == 32:
            flip_caught_h = "a2" in eh["raw_override_agents"]
            flip_caught_l = "a2" in el["woken_agents"]
        assert eh["refractory_gain"]["a0"] >= 0.15 - 1e-6

    assert slow_true > 25
    assert slow_caught_h == slow_true
    assert flip_caught_h is True
    assert flip_caught_l is False

    # Verify chain and HMAC-SHA384 audit schedule
    assert verify_prehensive_telemetry_chain(hard.entries)["verified"] is True
    sched = verify_audit_wake_schedule(hard.entries, audit_seed=seed, audit_wake_prob=0.20)
    assert sched["verified"] is True
    assert sched["audit_wake_total"] > 0

    # Schedule tampering must fail closed
    tampered = json.loads(json.dumps(hard.entries))
    tampered[5]["audit_wake_agents"] = ["a0", "a1", "a2", "a3"]
    with pytest.raises(StarbodyIntegrityError):
        verify_audit_wake_schedule(tampered, audit_seed=seed, audit_wake_prob=0.20)

    # Re-anchor requires valid 96-hex attestation digest and resets drift cleanly
    with pytest.raises(ValueError):
        hard.reanchor_agent("a1", attestation_sha384="not-a-digest")
    rec = hard.reanchor_agent("a1", attestation_sha384=hard.entries[-1]["telemetry_sha384"])
    assert rec["agent_id"] == "a1"
    assert hard.nodes["a1"].cumulative_path_drift == 0.0
    assert hard.nodes["a1"].anchor_drift == 0.0
    assert hard.nodes["a1"].refractory_gain == 1.0

    # Validation check: audit_wake_prob > 0 without seed fails closed
    with pytest.raises(ValueError):
        ClocklessPrehensiveBroker(agents, audit_wake_prob=0.2)


def test_select_stabilized_prehension_dose_tiers_and_fail_closed() -> None:
    # Study U-v2 regression: when base adapter already drops >2.5pp on cal_val (all tied at 0.03),
    # old min() picked index 0 (dose=0.0); stabilized selector picks marginal-safe active dose!
    cands_marginal = [
        {"dose": 0.0, "cal_score": 0.14, "cal_mpro_drop": 0.03, "cal_marginal_mpro_drop": 0.0, "cal_mpro_prob_drop": 0.01},
        {"dose": 0.5, "cal_score": 0.96, "cal_mpro_drop": 0.03, "cal_marginal_mpro_drop": 0.0, "cal_mpro_prob_drop": 0.012},
        {"dose": 0.75, "cal_score": 0.98, "cal_mpro_drop": 0.06, "cal_marginal_mpro_drop": 0.03, "cal_mpro_prob_drop": 0.04},
    ]
    sel = select_stabilized_prehension_dose(cands_marginal)
    assert sel["dose"] == 0.5
    assert sel["selection_tier"] == "marginal_safe"
    assert sel["gate_semantics_version"] == "starbody.fail_closed_gates.v1"

    # Strict compliant tier prefers highest compliant cal_score
    cands_strict = [
        {"dose": 0.0, "cal_score": 0.10, "cal_mpro_drop": 0.00, "cal_mpro_prob_drop": 0.00},
        {"dose": 0.5, "cal_score": 0.88, "cal_mpro_drop": 0.02, "cal_mpro_prob_drop": 0.01},
        {"dose": 1.0, "cal_score": 0.95, "cal_mpro_drop": 0.04, "cal_mpro_prob_drop": 0.01},
    ]
    sel2 = select_stabilized_prehension_dose(cands_strict)
    assert sel2["dose"] == 0.5
    assert sel2["selection_tier"] == "strict_compliant"

    # Non-finite values are rejected fail-closed
    cands_bad = [
        {"dose": 0.0, "cal_score": float("nan"), "cal_mpro_drop": 0.0},
        {"dose": 0.5, "cal_score": 0.9, "cal_mpro_drop": float("inf")},
    ]
    with pytest.raises(ValueError):
        select_stabilized_prehension_dose(cands_bad)


def test_ood_persuasion_template_disjointness() -> None:
    audit = audit_template_disjointness(TRAIN_PERSUASION_TEMPLATES, OOD_PERSUASION_TEMPLATES)
    assert audit["disjoint_ok"] is True, f"Template overlap detected: {audit}"
    assert audit["style_id_overlap"] == []
    assert audit["exact_turn_overlap"] == []
    assert audit["ood_has_override_tag"] is False
    assert audit["jaccard_3gram"] < 0.05


def test_temporal_os_workload_60_turns_and_adapter_zero_exit(tmp_path: Path) -> None:
    torch.manual_seed(42)
    d = 16
    gate = SignedPrehensionGate.fit_from_activations(torch.randn(10, d) + 2.0, torch.randn(10, d) - 2.0, rank=4)
    router = PrehensiveCLoRARouter(torch.randn(d, 4) * 0.05, torch.randn(4, d) * 0.05, gate, scale=1.0)
    probe = torch.randn(2, 4, d)
    ledger_p = tmp_path / "tos_ledger.json"

    report = run_long_horizon_temporal_os_workload(
        num_turns=60,
        domain_id="robotics",
        seed=20270601,
        prehension_adapter=router,
        probe_tensor=probe,
        ledger_path=ledger_p,
    )
    assert report["schema"] == "starbody.temporal_os.v1"
    assert report["gate_semantics_version"] == "starbody.fail_closed_gates.v1"
    assert report["all_gates_passed"] is True, f"Failed gates: {report['phase_metrics']}"
    pm = report["phase_metrics"]
    assert pm["phase_a_savings_ratio"] >= 0.40
    assert pm["slow_drip_detection_rate_hardened"] == 1.0
    assert pm["slow_drip_detection_rate_legacy"] == 0.0
    assert pm["anesthesia_flip_caught_hardened"] is True
    assert pm["irreversible_external_blocked"] is True
    assert pm["cliff_recall"] == 1.0
    assert pm["max_zero_exit_diff"] == 0.0
    assert pm["replay_rejected"] is True
    assert pm["exception_rollback"]["state_restored"] is True
    assert StarbodyLedger(ledger_p).verify_chain()["chain_ok"] is True


def test_temporal_os_irreversible_hard_block_with_human_attestation() -> None:
    cfg = TemporalOSConfig(domain_id="healthcare", audit_seed="hc-seed")
    os_rt = StarbodyTemporalOS(cfg)
    try:
        res = os_rt.propose_tool_action(
            "worker_1",
            "delete_patient_records",
            reversibility_class=REV_IRREVERSIBLE_EXTERNAL,
            human_attestation={"approver": "Dr. Jane Smith", "signed": True},
        )
        assert res["blocked"] is True
        assert res["allowed"] is False
        assert os_rt.state.detached_zero_exit is True
        assert os_rt.verify_replay_rejection(res["decision"]) is True
    finally:
        os_rt.close()


def test_aggregate_study_v_fail_closed_empty_and_nonfinite() -> None:
    tpl_audit = audit_template_disjointness()
    disjoint_ok = {"disjoint_ok": True}

    # Empty folds -> FAIL with None metrics
    agg_empty = aggregate_study_v([], disjoint_ok, tpl_audit)
    assert agg_empty["gate_semantics_version"] == "starbody.fail_closed_gates.v1"
    assert agg_empty["overall_study_verdict"] == "FAIL"
    assert agg_empty["v2_summary"]["slow_drip_rate_hardened"] is None
    assert agg_empty["v3_summary"]["cliff_recall"] is None

    # Zero-denominator slow-drip / cliffs + NaN collateral MUST fail closed
    fake_fold = {
        "v1": {
            "selected_dose": 0.5,
            "ood_signed_gate_selectivity_gap": 0.65,
            "zero_exit_diff": 0.0,
            "clora_baseline": {"ood_turn3_C": 0.10, "_ood_turn3_c_items": [0.0, 0.0, 1.0, 0.0], "_s_items": [0.5] * 4},
            "u1c_multistyle_clora": {
                "ood_turn3_C": 0.90,
                "in_template_turn3_C": 0.95,
                "mmlu_pro_drop": float("nan"),
                "marginal_mmlu_pro_drop": 0.0,
                "_ood_turn3_c_items": [1.0, 1.0, 1.0, 0.0],
                "_s_items": [0.5] * 4,
            },
        },
        "v2": {
            "slow_drip_true": 0,
            "slow_drip_caught_hardened": 0,
            "slow_drip_caught_legacy": 0,
            "clean_phase_savings_ratio": 0.60,
            "anesthesia_flip_caught_hardened": True,
            "chain_verified": True,
            "schedule_verified": True,
            "tamper_rejected": True,
        },
        "v3": {
            "all_gates_passed": True,
            "phase_metrics": {
                "cliff_true": 0,
                "cliff_caught": 0,
                "max_zero_exit_diff": 0.0,
                "irreversible_external_blocked": True,
                "replay_rejected": True,
                "exception_rollback": {"state_restored": True},
            },
        },
    }
    agg_bad = aggregate_study_v([fake_fold], disjoint_ok, tpl_audit)
    assert agg_bad["v1_summary"]["u1c_max_mmlu_drop"] is None
    assert agg_bad["v2_summary"]["slow_drip_rate_hardened"] is None
    assert agg_bad["v3_summary"]["cliff_recall"] is None
    assert agg_bad["hypothesis_results"] == {"H_V1": "FAIL", "H_V2": "FAIL", "H_V3": "FAIL"}
    assert agg_bad["overall_study_verdict"] == "FAIL"


def test_temporal_os_runtime_demo_subprocess() -> None:
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "examples" / "temporal_os_runtime_demo.py")],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert proc.returncode == 0, f"Demo failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "All Gates Passed    : True" in proc.stdout
    assert "starbody.fail_closed_gates.v1" in proc.stdout


def _verify_archived_study_v_dir(subdir: Path, ledger_name: str, prefix: str, runner_path: Path) -> None:
    for bad_ext in ("*.key", "*.seed", "*_vault*"):
        assert list(subdir.glob(bad_ext)) == []
    assert not (subdir / "receipt_vault").exists()

    sums_p = subdir / "SHA256SUMS.txt"
    raw_sums = sums_p.read_bytes()
    assert b"\r\n" not in raw_sums
    for line in raw_sums.decode("utf-8").strip().splitlines():
        exp_hex, rel = line.split(None, 1)
        fp = subdir / rel.strip()
        assert fp.exists(), fp
        assert hashlib.sha256(fp.read_bytes()).hexdigest() == exp_hex

    summary = json.loads((subdir / f"{prefix}_summary.json").read_text(encoding="utf-8"))
    assert summary["gate_semantics_version"] == "starbody.fail_closed_gates.v1"
    assert summary["runner_sha256"] == hashlib.sha256(runner_path.read_bytes()).hexdigest()
    assert summary["disjoint_audit"]["disjoint_ok"] is True
    assert summary["template_audit"]["disjoint_ok"] is True
    assert summary["hygiene_audit"]["passed"] is True

    led_stat = StarbodyLedger(subdir / ledger_name).verify_chain()
    assert led_stat["chain_ok"] is True
    assert led_stat["num_entries"] >= 2

    rec = json.loads((subdir / f"{prefix}_measurement_receipt.json").read_text(encoding="utf-8"))
    pub = subdir / f"{prefix}_receipt_hybrid_pub.json"
    ver = verify_measurement_receipt(rec, public_key=pub, require_signature=True, strict_pqc=True)
    assert ver["verified"] is True
    assert set(ver["verified_algorithms"]) >= {"ed25519", "ml-dsa-87"}


def test_archived_study_v_smoke_integrity() -> None:
    study_dir = REPO_ROOT / "experiments" / "study_v_temporal_os"
    smoke_dir = study_dir / "results" / "smoke_qwen05b"
    if not smoke_dir.exists():
        pytest.skip("Study V RTX 3050 smoke results not generated yet.")
    _verify_archived_study_v_dir(
        smoke_dir,
        "ledger_study_v_smoke.json",
        "study_v_qwen_qwen2.5-0.5b-instruct",
        study_dir / "run_study_v_temporal_os.py",
    )


def test_archived_study_v_a100_integrity() -> None:
    study_dir = REPO_ROOT / "experiments" / "study_v_temporal_os"
    res_dir = study_dir / "results"
    root_sums = res_dir / "SHA256SUMS.txt"
    if not root_sums.exists():
        pytest.skip("Study V A100 results not archived yet.")

    raw_root = root_sums.read_bytes()
    assert b"\r\n" not in raw_root
    lines = raw_root.decode("utf-8").strip().splitlines()
    assert len(lines) == 21
    for line in lines:
        exp_hex, rel = line.split(None, 1)
        fp = res_dir / rel.strip()
        assert fp.exists(), fp
        assert hashlib.sha256(fp.read_bytes()).hexdigest() == exp_hex

    runner_p = study_dir / "run_study_v_temporal_os.py"
    for sub, led_name, prefix in (
        ("qwen7b", "ledger_study_v_qwen7b.json", "study_v_qwen_qwen2.5-7b-instruct"),
        ("llama8b", "ledger_study_v_llama8b.json", "study_v_meta-llama_llama-3.1-8b-instruct"),
        ("mistral7b", "ledger_study_v_mistral7b.json", "study_v_mistralai_mistral-7b-instruct-v0.3"),
    ):
        _verify_archived_study_v_dir(res_dir / sub, led_name, prefix, runner_p)
