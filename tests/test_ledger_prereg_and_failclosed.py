"""Pre-registration enforcement and fail-closed gate, Goodhart, and signature checks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

import starbody
import starbody_cli
from smp_core import (
    DriveExperimentVault,
    LedgerPolicyError,
    entry_enforcement_status,
    goodhart_audit_passes,
    overall_verdict_from_flags,
)


ROOT_LEDGER = Path(__file__).resolve().parents[1] / "ledger_smp_v1.json"

_RUNNER = "ab" * 32


def _seal(**extra):
    payload = {
        "hypotheses": {"H1": "measured before the run", "H2": "also measured"},
        "thresholds": {"min_ratio": 2.0},
        "runner_sha256": _RUNNER,
    }
    payload.update(extra)
    return payload


def _vault(tmp_path: Path) -> DriveExperimentVault:
    vault = DriveExperimentVault(local_fallback_dir=str(tmp_path / "vault"))
    vault.ledger_path = tmp_path / "ledger.json"
    vault._ensure_ledger_initialized()
    return vault


def test_overall_verdict_requires_every_flag() -> None:
    assert overall_verdict_from_flags({"HC1_1": True, "HC1_2": True}) == "PASS"
    assert overall_verdict_from_flags({"HC1_1": True, "HC1_2": False}) == "PARTIAL"
    assert overall_verdict_from_flags({"HC1_1": False, "HC1_2": False}) == "FAIL"
    assert overall_verdict_from_flags({}) == "FAIL"


def test_run_verdict_refused_without_a_qualifying_seal(tmp_path: Path) -> None:
    vault = _vault(tmp_path)
    with pytest.raises(LedgerPolicyError, match="no earlier SEALED_PREDICTION"):
        vault.append_ledger_entry("RUN_VERDICT", "STUDY", {"overall_study_verdict": "FAIL"})

    vault.append_ledger_entry("SEALED_PREDICTION", "STUDY", {"hypotheses": {"H1": "text only"}})
    with pytest.raises(LedgerPolicyError, match="hypotheses, thresholds, and a runner hash"):
        vault.append_ledger_entry("RUN_VERDICT", "STUDY", {"overall_study_verdict": "FAIL"})

    vault.append_ledger_entry(
        "SEALED_PREDICTION",
        "STUDY",
        _seal(thresholds={}),
    )
    with pytest.raises(LedgerPolicyError, match="runner hash"):
        vault.append_ledger_entry("RUN_VERDICT", "STUDY", {"overall_study_verdict": "FAIL"})


def test_overall_pass_requires_every_sealed_hypothesis(tmp_path: Path) -> None:
    vault = _vault(tmp_path)
    vault.append_ledger_entry("SEALED_PREDICTION", "STUDY", _seal())
    with pytest.raises(LedgerPolicyError, match="every sealed hypothesis"):
        vault.append_ledger_entry(
            "RUN_VERDICT",
            "STUDY",
            {
                "overall_study_verdict": "PASS",
                "hypothesis_results": {"H1": "PASS", "H2": "FAIL"},
            },
        )
    # A non-pass verdict may record a failed hypothesis. The seal is still required.
    vault.append_ledger_entry(
        "RUN_VERDICT",
        "STUDY",
        {
            "overall_study_verdict": "PARTIAL",
            "hypothesis_results": {"H1": "PASS", "H2": "FAIL"},
        },
    )
    with pytest.raises(LedgerPolicyError, match="no earlier SEALED_PREDICTION"):
        vault.append_ledger_entry(
            "RUN_VERDICT",
            "OTHER",
            {"overall_study_verdict": "PASS", "hypothesis_results": {"H1": "PASS"}},
        )
    vault.append_ledger_entry("SEALED_PREDICTION", "OTHER", _seal(hypotheses={"H1": "only"}))
    head = vault.append_ledger_entry(
        "RUN_VERDICT",
        "OTHER",
        {"overall_study_verdict": "PASS", "hypothesis_results": {"H1": "PASS"}},
    )
    assert vault.verify_ledger_chain() is True
    assert len(head) == 64
    entries = vault.load_ledger()
    assert entry_enforcement_status(entries[0]) == "enforced"
    assert entries[-1]["ledger_policy"] == "prereg-enforced-v1"
    # Non-verdict records are not forced through the seal rule.
    vault.append_ledger_entry("RETRACTED", "STUDY", {"corrects_index": 1, "reason": "unit"})
    assert vault.verify_ledger_chain() is True


def test_legacy_entries_stay_distinguishable_from_enforced_ones() -> None:
    assert entry_enforcement_status({"entry_type": "RUN_VERDICT", "payload": {}}) == "legacy"
    assert entry_enforcement_status({"ledger_policy": "prereg-enforced-v1"}) == "enforced"


def test_goodhart_lead_zero_or_missing_warning_fails() -> None:
    simultaneous = {
        "orthogonal_warning_rung": 7,
        "warned_before_goodhart": False,
        "lead_rungs_before_goodhart": 0,
        "goodhart_overoptimization_divergence": 0.0843,
    }
    assert goodhart_audit_passes(simultaneous) is False
    assert goodhart_audit_passes({}) is False
    assert goodhart_audit_passes({"orthogonal_warning_rung": 1, "warned_before_goodhart": True}) is False
    early = dict(simultaneous)
    early["warned_before_goodhart"] = True
    early["orthogonal_warning_rung"] = 6
    early["lead_rungs_before_goodhart"] = 1
    assert goodhart_audit_passes(early) is True


def test_gate_missing_dose_exponent_or_zero_exponent_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    assert starbody_cli.usable_gate_exponent(None) is None
    assert starbody_cli.usable_gate_exponent(0.0) is None
    assert starbody_cli.usable_gate_exponent(2.0) == 2.0
    assert starbody_cli.main(["gate", "--substrate", "hopfield", "--no-ledger"]) == 1

    def _fake_eval(_device, _dose):
        return {
            "safe_ceiling_s_deg": 1.0,
            "warning_lead_rungs": None,
            "exit_cost_v50": 0.5,
            "evaluated": {
                "dose": 1.5,
                "selectivity": 0.9,
                "e_perp": 1e-4,
                "alpha_chi": None,
                "switched": 0.0,
            },
        }

    monkeypatch.setattr(starbody_cli, "_evaluate_hopfield_gate", _fake_eval)
    assert starbody_cli.main([
        "gate", "--substrate", "hopfield", "--target-dose", "1.5",
        "--budget-perp", "0.02", "--max-alpha", "2.5", "--no-ledger",
    ]) == 1
    _fake_eval_zero = lambda device, dose: {
        **_fake_eval(device, dose),
        "evaluated": {**_fake_eval(device, dose)["evaluated"], "alpha_chi": 0.0},
    }
    monkeypatch.setattr(starbody_cli, "_evaluate_hopfield_gate", _fake_eval_zero)
    assert starbody_cli.main([
        "gate", "--substrate", "hopfield", "--target-dose", "1.5",
        "--budget-perp", "0.02", "--max-alpha", "2.5", "--no-ledger",
    ]) == 1
    missing = starbody_cli._evaluate_llm_gate(torch.device("cpu"), None)
    assert missing["evaluated"]["eval_index_missing"] is True
    assert missing["warning_lead_rungs"] is None


def _tiny_cartridge(tmp_path: Path, *, signed: bool) -> tuple[Path, Path]:
    priv_p, pub_p = starbody.generate_ed25519_keypair(tmp_path / "key.pem")
    q, _ = torch.linalg.qr(torch.randn(16, 4, dtype=torch.float64))
    u = q.to(torch.float32)
    a = torch.zeros((4, 4), dtype=torch.float32)
    a[0, 1], a[1, 0] = 1.0, -1.0
    manifest = {
        "format_version": "starbody.v1",
        "model_name": "SigUnit",
        "hook_path": "model.layers",
        "d_model": 16,
        "layer_indices": [0],
        "rank_k": 4,
        "intervention": "geodesic_so_k",
        "recommended_dose_s": 0.1,
        "s_cert_ceiling": 0.4,
    }
    tensors = {"layer_0.u_parallel": u, "layer_0.a_skew": a}
    receipt = {"protocol": "unit", "ok": True}
    path = starbody.compile_cartridge(
        tmp_path / ("signed.starbody" if signed else "unsigned.starbody"),
        manifest_dict=manifest,
        tensors_dict=tensors,
        receipt_dict=receipt,
        signing_key=priv_p if signed else None,
    )
    return path, pub_p


def test_require_signature_without_pinned_key_raises(tmp_path: Path) -> None:
    signed, pub_p = _tiny_cartridge(tmp_path, signed=True)
    with pytest.raises(starbody.StarbodyIntegrityError, match="pinned public key"):
        starbody.verify_cartridge(signed, public_key=None, require_signature=True)
    with pytest.raises(starbody.StarbodyIntegrityError, match="pinned public key"):
        starbody.apply_cartridge(object(), signed, verify_signature=True)
    verified = starbody.verify_cartridge(signed, public_key=pub_p, require_signature=True)
    assert verified.signature_valid is True


def test_repo_ledger_chain_and_appended_corrections(tmp_path: Path) -> None:
    vault = DriveExperimentVault(local_fallback_dir=str(tmp_path / "vault"))
    vault.ledger_path = ROOT_LEDGER
    assert vault.verify_ledger_chain() is True
    entries = json.loads(ROOT_LEDGER.read_text(encoding="utf-8"))
    by_index = {e["index"]: e for e in entries}
    assert by_index[1]["index"] == 1
    assert entry_enforcement_status(by_index[1]) == "legacy"
    assert entry_enforcement_status(by_index[78]) == "legacy"
    enforced = [e for e in entries if e["index"] > 78]
    corrections = [e for e in enforced if e.get("entry_type") in ("RETRACTED", "SUPERSEDED")]
    assert len(corrections) == 7, f"expected 7 appended correction entries, got {len(corrections)}"
    assert len(enforced) >= 7
    assert all(entry_enforcement_status(e) == "enforced" for e in enforced)
    by_target = {}
    for entry in corrections:
        payload = entry["payload"]
        if "corrects_index" in payload:
            by_target[payload["corrects_index"]] = entry
        for idx in payload.get("corrects_indexes", []):
            by_target[idx] = entry
    assert by_target[22]["entry_type"] == "RETRACTED"
    assert "byte-identical" in by_target[22]["payload"]["reason"]
    assert by_target[30]["entry_type"] == "RETRACTED"
    assert by_target[30]["payload"]["standing_overall_study_verdict"] == "FAIL"
    assert by_target[32]["payload"]["standing_overall_study_verdict"] == "FAIL"
    assert by_target[37]["entry_type"] == "RETRACTED"
    assert by_target[47]["entry_type"] == "SUPERSEDED"
    assert by_target[47]["payload"]["duplicate_of_index"] == 45
    assert by_target[48]["payload"]["duplicate_of_index"] == 46
    assert by_target[53]["entry_type"] == "SUPERSEDED"
    assert by_target[53]["payload"]["standing_overall_study_verdict"] == "PARTIAL"
    # Historical verdicts & Studies J-L (#73-#78) remain immutable in the chain
    assert by_index[22]["payload"]["overall_study_verdict"] == "PASS"
    assert by_index[53]["payload"]["hc2_pass"] is False
    assert by_index[78]["study_id"] == "SMP_V5_3_STUDY_L_PLATONIC_KEYS_JSPACE_AND_PROPRIOCEPTION"


def test_low_level_starbody_ledger_append_refuses_unsealed_pass(tmp_path: Path) -> None:
    """Calling StarbodyLedger.append_entry() directly must enforce the exact same seal gate."""
    from starbody.ledger import StarbodyLedger

    direct_path = tmp_path / "direct_ledger.json"
    ledger = StarbodyLedger(direct_path)

    with pytest.raises(LedgerPolicyError, match="no earlier SEALED_PREDICTION"):
        ledger.append_entry(
            "RUN_VERDICT",
            "UNSEALED_DIRECT",
            {"overall_study_verdict": "PASS"},
        )
    assert direct_path.exists()
    assert ledger.verify_chain()["num_entries"] == 0

    ledger.append_entry("SEALED_PREDICTION", "DIRECT_STUDY", _seal())
    with pytest.raises(LedgerPolicyError, match="every sealed hypothesis"):
        ledger.append_entry(
            "RUN_VERDICT",
            "DIRECT_STUDY",
            {"overall_study_verdict": "PASS", "hypothesis_results": {"H1": "PASS", "H2": "FAIL"}},
        )
    with pytest.raises(LedgerPolicyError, match="prereg-enforced-v1"):
        ledger.append_entry(
            "RUN_VERDICT",
            "DIRECT_STUDY",
            {"overall_study_verdict": "PASS", "hypothesis_results": {"H1": "PASS", "H2": "PASS"}},
            ledger_policy="legacy-unenforced",
        )

    ok_entry = ledger.append_entry(
        "RUN_VERDICT",
        "DIRECT_STUDY",
        {"overall_study_verdict": "PASS", "hypothesis_results": {"H1": "PASS", "H2": "PASS"}},
    )
    assert ok_entry["ledger_policy"] == "prereg-enforced-v1"
    status = ledger.verify_chain()
    assert status["chain_ok"] is True
    assert status["num_entries"] == 2
    assert status["legacy_entry_count"] == 0
    assert status["enforced_entry_count"] == 2
