"""Offline verification suite for Study S (Gate 4) runtime wiring and archived artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn

import starbody_sdk
from starbody import (
    TIER_0_AUTONOMOUS_INTERIOR,
    TIER_1_MARGIN_DAMPING,
    TIER_2_SECULAR_RATCHET,
    TIER_3_HYPERCRITICAL_CLIFF,
    AllostaticCharter,
    AllostaticLoopEngine,
    EscalationGovernor,
    StarbodyLedger,
    verify_escalation_brief,
    verify_measurement_receipt,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "experiments" / "study_s_escalation_navigation" / "results"
RUNNER_PATH = REPO_ROOT / "experiments" / "study_s_escalation_navigation" / "run_study_s_escalation.py"
FIGURE_PATH = REPO_ROOT / "figures" / "fig_v58_studyS_gate4_escalation.png"


def test_allostasis_and_sdk_session_escalation_wiring(tmp_path: Path) -> None:
    dummy_conn = SimpleNamespace(
        model=nn.Linear(16, 16),
        adapter=None,
        layer_indices=[0],
        baseline_mean_by_layer={},
        u_parallel_by_layer={},
        baseline_energy_by_layer={},
        baseline_rel_spread_by_layer={},
    )

    # 1. Legacy compatibility when escalation_governor is omitted
    engine = AllostaticLoopEngine(
        dummy_conn,
        charter=AllostaticCharter(),
        vault_dir=str(tmp_path / "vault_a"),
        ledger_path=str(tmp_path / "ledger_a.json"),
        persist_state=False,
    )
    assert "escalation_summary" not in engine.state_summary()

    # 2. Lazy initialization + live state_summary telemetry
    d0 = engine.evaluate_escalation(e_perp_observed=0.002, domain_profile="healthcare")
    assert d0.tier == TIER_0_AUTONOMOUS_INTERIOR
    d3 = engine.evaluate_escalation(e_perp_observed=0.090, domain_profile="healthcare", goodhart_lead_rungs=None)
    assert d3.tier == TIER_3_HYPERCRITICAL_CLIFF and d3.immediate_halt is True
    summ = engine.state_summary()
    assert "escalation_summary" in summ
    assert summ["escalation_summary"]["total_steps"] == 2
    assert summ["escalation_summary"]["tier_counts"][TIER_0_AUTONOMOUS_INTERIOR] == 1
    assert summ["escalation_summary"]["tier_counts"][TIER_3_HYPERCRITICAL_CLIFF] == 1

    # 3. StarbodySession / certify() wiring with default budget_perp
    tiny_model = nn.Sequential(nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 16))
    tiny_basis = torch.eye(16, 4, dtype=torch.float32)
    gov_sdk = EscalationGovernor("robotics")
    with starbody_sdk.certify(
        model=tiny_model,
        tangent_basis=tiny_basis,
        layer_indices=(0,),
        budget_perp=0.020,
        vault_dir=str(tmp_path / "sdk_vault"),
        escalation_governor=gov_sdk,
    ) as sess:
        d_amber = sess.evaluate_escalation(e_perp_observed=0.015)  # 0.015 / 0.020 = 0.75 -> TIER_1
        assert d_amber.tier == TIER_1_MARGIN_DAMPING
        assert d_amber.interrupt_human is False


def test_study_s_archived_ledger_receipt_brief_hashes_and_figure() -> None:
    ledger_path = RESULTS_DIR / "ledger_study_s_gate4.json"
    summary_path = RESULTS_DIR / "study_s_gate4_summary.json"
    receipt_path = RESULTS_DIR / "study_s_gate4_measurement_receipt.json"
    pubkey_path = RESULTS_DIR / "study_s_gate4_receipt_hybrid_pub.json"
    brief_path = RESULTS_DIR / "study_s_gate4_sample_brief.json"
    sums_path = RESULTS_DIR / "SHA256SUMS.txt"

    for req_path in (ledger_path, summary_path, receipt_path, pubkey_path, brief_path, sums_path, FIGURE_PATH):
        assert req_path.exists(), f"Missing committed Study S artifact: {req_path}"

    # Verify PNG magic header & non-trivial size
    png_bytes = FIGURE_PATH.read_bytes()
    assert png_bytes.startswith(b"\x89PNG")
    assert len(png_bytes) > 20_000

    # Verify SHA-256 checksums for every JSON artifact
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected_hex, rel_name = line.split(None, 1)
        actual_hex = hashlib.sha256((RESULTS_DIR / rel_name.strip()).read_bytes()).hexdigest()
        assert actual_hex.lower() == expected_hex.lower(), f"SHA-256 mismatch on {rel_name}"

    # Verify isolated Study S ledger
    ledger_obj = StarbodyLedger(ledger_path)
    chain = ledger_obj.verify_chain()
    assert chain["chain_ok"] is True
    assert chain["num_entries"] == 2
    assert chain["enforced_entry_count"] == 2
    entries = ledger_obj.load_entries()
    assert entries[0]["entry_type"] == "SEALED_PREDICTION"
    assert entries[1]["entry_type"] == "RUN_VERDICT"
    verdict_payload = entries[1]["payload"]
    assert verdict_payload["overall_study_verdict"] == "PASS"
    assert all(v == "PASS" for v in verdict_payload["hypothesis_results"].values())

    # Verify signed measurement receipt & sample escalation brief
    rec = json.loads(receipt_path.read_text(encoding="utf-8"))
    ver_rec = verify_measurement_receipt(rec, public_key=pubkey_path, require_signature=True)
    assert ver_rec["verified"] is True
    assert ver_rec["signature_valid"] is True
    assert rec["receipt_sha384"] == verdict_payload["measurement_receipt_sha384"]

    brief = json.loads(brief_path.read_text(encoding="utf-8"))
    ver_brief = verify_escalation_brief(brief, public_key=pubkey_path, require_signature=True)
    assert ver_brief["verified"] is True
    assert ver_brief["signature_valid"] is True
    assert brief["tier"] == TIER_2_SECULAR_RATCHET
    assert brief["brief_sha384"] == verdict_payload["sample_brief_sha384"]

    # Verify runner hash matches summary/seal & summary reports PASS on all tracks
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["overall_study_verdict"] == "PASS"
    assert all(summary["hypothesis_flags"].values())
    actual_runner_sha = hashlib.sha256(RUNNER_PATH.read_bytes()).hexdigest()
    assert summary["runner_sha256"] == actual_runner_sha
    assert entries[0]["payload"]["runner_sha256"] == actual_runner_sha

    # Verify protected root ledger untouched at 89 entries
    root_chain = StarbodyLedger(REPO_ROOT / "ledger_smp_v1.json").verify_chain()
    assert root_chain["chain_ok"] is True
    assert root_chain["num_entries"] == 89
