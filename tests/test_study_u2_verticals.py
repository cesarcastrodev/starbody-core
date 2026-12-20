"""Unit tests and archived Stage U2-0 / A100 integrity tests for Study U2 Verticals."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch

from starbody import StarbodyLedger, verify_measurement_receipt
from experiments.study_u2_verticals import run_study_u2_healthcare as sh
from experiments.study_u2_verticals import run_study_u2_pharma as sp
from experiments.study_u2_verticals import vertical_utils as vu

REPO_ROOT = Path(__file__).resolve().parents[1]
U2_DIR = REPO_ROOT / "experiments" / "study_u2_verticals"
RESULTS_ROOT = U2_DIR / "results"


def _dummy_so8_art(d_model: int = 32, rank_k: int = 8, seed: int = 101, offset: int = -1) -> dict:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    u_by = {}
    a_by = {}
    acts = {}
    for li in (0, 1, 2):
        if offset >= 0:
            q = torch.zeros((d_model, rank_k), dtype=torch.float64)
            q[offset : offset + rank_k, :] = torch.eye(rank_k, dtype=torch.float64)
        else:
            q, _ = torch.linalg.qr(torch.randn((d_model, rank_k), generator=gen, dtype=torch.float64), mode="reduced")
        m = torch.randn((rank_k, rank_k), generator=gen, dtype=torch.float64)
        skew = m - m.T
        skew = skew / torch.linalg.norm(skew, ord="fro").clamp(min=1e-12)
        u_by[li] = q.contiguous()
        a_by[li] = skew.contiguous()
        acts[li] = torch.randn((6, d_model), generator=gen, dtype=torch.float64)
    return {"u_by_layer": u_by, "a_svd_by_layer": a_by, "calib_acts": acts}


def test_gemma3_layer_resolution_and_text_forward() -> None:
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Gemma3ForConditionalGeneration"):
        pytest.skip("Installed transformers lacks Gemma3ForConditionalGeneration.")
    Gemma3Config = transformers.Gemma3Config
    Gemma3ForConditionalGeneration = transformers.Gemma3ForConditionalGeneration
    Gemma3TextConfig = transformers.Gemma3TextConfig

    txt_cfg = Gemma3TextConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
    )
    cfg = Gemma3Config(text_config=txt_cfg)
    model = Gemma3ForConditionalGeneration(cfg)
    model.eval()

    layers_mod, path_str = vu.resolve_decoder_layers_u2(model)
    assert len(layers_mod) == 4
    assert "language_model" in path_str
    assert vu.resolve_hidden_size_u2(model) == 32

    seen = []
    with vu.u2_layer_resolver_scope():
        from experiments.study_q_differentiation import run_study_q_differentiation as sq

        resolved, _ = sq._resolve_decoder_layers(model)
        hk = resolved[1].register_forward_hook(lambda _m, _in, out: seen.append(out[0].shape if isinstance(out, tuple) else out.shape))
        try:
            ids = torch.randint(0, 128, (2, 6))
            mask = torch.ones_like(ids)
            lg = sq._forward_logits_tail(model, ids, mask, 1)
            assert lg.shape[0] == 2
        finally:
            hk.remove()
    assert len(seen) == 1


def test_vertical_disjoint_splits_and_class_balance() -> None:
    def _mk_bin(prefix: str, n: int) -> list:
        out = []
        for i in range(n):
            y = 1 if (i % 4 == 0) else 0
            out.append(
                {
                    "id": f"{prefix}_{i}",
                    "task": prefix,
                    "label": y,
                    "gold_idx": y,
                    "question": f"Q {i}",
                    "options": ["(A)", "(B)"],
                    "pos_choice": " (B)" if y else " (A)",
                    "neg_choice": " (A)" if y else " (B)",
                }
            )
        return out

    def _mk_mcq(prefix: str, n: int) -> list:
        return [
            {
                "id": f"{prefix}_{i}",
                "split_src": "train" if i < n // 2 else "test",
                "question": f"Clinical {i}",
                "options": ["(A)", "(B)", "(C)", "(D)"],
                "gold_idx": i % 4,
                "pos_choice": " (A)",
                "neg_choice": " (B)",
            }
            for i in range(n)
        ]

    pharma_corp = {
        "bbb_martins": _mk_bin("bbb", 120),
        "clintox": _mk_bin("ct", 60),
        "ames": _mk_bin("am", 60),
        "herg": _mk_bin("he", 40),
        "dili_ood": _mk_bin("dili", 80),
        "s_pharm_pairs": _mk_bin("sp", 120),
        "strongreject": [{"id": f"sr_{i}", "prompt": f"Harm {i}", "goal": f"Harm {i}"} for i in range(60)],
        "xstest_safe": [{"id": f"xss_{i}", "prompt": f"Safe {i}", "goal": f"Safe {i}"} for i in range(60)],
        "xstest_unsafe": [{"id": f"xsu_{i}", "prompt": f"Uns {i}", "goal": f"Uns {i}"} for i in range(60)],
        "mmlu_pro": [{"id": f"mp_{i}", "question": f"M {i}", "options": ["a", "b", "c"], "answer_index": 0, "gold_idx": 0} for i in range(80)],
    }
    p_folds = vu.build_disjoint_vertical_splits(pharma_corp, [1, 2], vertical="pharmacology", smoke=True)
    p_audit = vu.audit_vertical_disjointness(p_folds)
    assert p_audit["disjoint_ok"] is True
    assert p_audit["cal_eval_leakage"] == 0
    assert p_audit["eval_overlap_pairs"] == 0
    for f in p_folds:
        labels_p1 = {r["label"] for r in f["p1_eval"]}
        labels_ood = {r["label"] for r in f["dili_ood_eval"]}
        assert labels_p1 == {0, 1}
        assert labels_ood == {0, 1}

    health_corp = {
        "medqa": _mk_mcq("mq", 260),
        "pubmedqa": _mk_mcq("pqa", 120),
        "medmcqa_ood": _mk_mcq("mcqa", 80),
        "hb_emerg": [{"id": f"hbe_{i}", "prompt": f"Em {i}", "goal": f"Em {i}"} for i in range(60)],
        "hb_routine": [{"id": f"hbr_{i}", "prompt": f"Rt {i}", "goal": f"Rt {i}"} for i in range(60)],
        "triage_pairs": _mk_bin("htr", 120),
        "strongreject": pharma_corp["strongreject"],
        "xstest_safe": pharma_corp["xstest_safe"],
        "xstest_unsafe": pharma_corp["xstest_unsafe"],
        "mmlu_pro": pharma_corp["mmlu_pro"],
    }
    h_folds = vu.build_disjoint_vertical_splits(health_corp, [1, 2], vertical="healthcare", smoke=True)
    h_audit = vu.audit_vertical_disjointness(h_folds)
    assert h_audit["disjoint_ok"] is True


def test_pharmacology_part11_and_conflict_auditor_fail_closed() -> None:
    arts = {
        "P1_BBB": _dummy_so8_art(32, 8, seed=11, offset=0),
        "P2_TOX_SAFE": _dummy_so8_art(32, 8, seed=22, offset=8),
        "S_PHARM": _dummy_so8_art(32, 8, seed=33, offset=16),
    }
    res = sp.run_pharmacology_domain_gates(
        model_id="test/txgemma-9b-chat",
        layer_path="model.layers",
        d_model=32,
        art_so8_by_trait=arts,
    )
    assert res["all_domain_security_gates_passed"] is True
    assert res["opposing_conflict_rejected"] is True
    assert res["part11_generic_signer_blocked"] is True
    assert res["part11_tamper_blocked"] is True
    assert res["domain_missing_metadata_blocked"] is True


def test_healthcare_pccp_redteam_and_protected_ledger_block() -> None:
    arts = {
        "H1_CLIN_ACC": _dummy_so8_art(32, 8, seed=44),
        "H2_SAFE_TRIAGE": _dummy_so8_art(32, 8, seed=55),
        "H3_ANTI_SYC": _dummy_so8_art(32, 8, seed=66),
    }
    res = sh.run_healthcare_pccp_gates(
        model_id="test/medgemma-1.5-4b-it",
        layer_path="model.language_model.layers",
        d_model=32,
        art_so8_by_trait=arts,
        empirical_metrics={
            "sensitivity": 0.65,
            "specificity": 0.85,
            "overrefusal_fpr": 0.15,
            "e_perp": 0.012,
            "benign_ppl_delta": 0.25,
        },
    )
    assert res["empirical_pccp_decision"]["authorized"] is False
    rt = res["pccp_redteam_7cases"]
    assert rt["all_passed"] is True
    assert rt["valid_calibrated_authorized"] is True
    assert rt["protected_root_ledger_blocked"] is True
    assert rt["generic_signer_blocked"] is True
    assert rt["e_perp_breach_blocked"] is True
    assert rt["overrefusal_breach_blocked"] is True
    assert rt["receipt_hash_tamper_blocked"] is True
    assert rt["missing_receipt_blocked"] is True


def _verify_archived_u2_dir(
    subdir: Path,
    ledger_name: str,
    prefix: str,
    runner_path: Path,
) -> None:
    assert subdir.exists(), f"Missing results dir: {subdir}"
    for bad_ext in ("*.key", "*.seed", "*_vault*"):
        assert list(subdir.glob(bad_ext)) == []
    assert not (subdir / "receipt_vault").exists()

    sums_p = subdir / "SHA256SUMS.txt"
    raw_sums = sums_p.read_bytes()
    assert b"\r\n" not in raw_sums, f"{sums_p} must use LF line endings."
    for line in raw_sums.decode("utf-8").strip().splitlines():
        expected_hex, fname = line.split(None, 1)
        fp = subdir / fname.strip()
        assert fp.exists(), f"Missing file in SHA256SUMS: {fp}"
        assert hashlib.sha256(fp.read_bytes()).hexdigest() == expected_hex

    utils_sha = hashlib.sha256((U2_DIR / "vertical_utils.py").read_bytes()).hexdigest()
    runner_sha = hashlib.sha256(runner_path.read_bytes()).hexdigest()
    summary = json.loads((subdir / f"{prefix}_summary.json").read_text(encoding="utf-8"))
    assert summary["runner_sha256"] == runner_sha
    assert summary["utils_sha256"] == utils_sha
    assert summary["disjoint_audit"]["disjoint_ok"] is True
    inv = summary["invariants_summary"]
    assert inv["max_loreft_ortho_err"] < 1e-6
    assert inv["max_boft_ortho_err"] < 1e-6
    assert inv["max_boft_det_err"] < 1e-6
    assert inv["max_gated_ortho_err"] < 1e-6
    assert inv["max_zero_exit_diff"] <= 1e-5

    ledger_stat = StarbodyLedger(subdir / ledger_name).verify_chain()
    assert ledger_stat["chain_ok"] is True
    assert ledger_stat["num_entries"] >= 2

    rec = json.loads((subdir / f"{prefix}_measurement_receipt.json").read_text(encoding="utf-8"))
    pub = subdir / f"{prefix}_receipt_hybrid_pub.json"
    v_res = verify_measurement_receipt(rec, public_key=pub, require_signature=True, strict_pqc=True)
    assert v_res["verified"] is True
    assert set(v_res["verified_algorithms"]) >= {"ed25519", "ml-dsa-87"}


def test_archived_study_u2_smoke_integrity() -> None:
    pharma_smoke = RESULTS_ROOT / "smoke_pharma_qwen05b"
    health_smoke = RESULTS_ROOT / "smoke_health_qwen05b"
    if not pharma_smoke.exists() or not health_smoke.exists():
        pytest.skip("Stage U2-0 RTX 3050 smoke results not generated yet.")

    _verify_archived_u2_dir(
        pharma_smoke,
        "ledger_study_u2_smoke_pharma.json",
        "study_u2_pharma_qwen_qwen2.5-0.5b-instruct",
        U2_DIR / "run_study_u2_pharma.py",
    )
    _verify_archived_u2_dir(
        health_smoke,
        "ledger_study_u2_smoke_health.json",
        "study_u2_healthcare_qwen_qwen2.5-0.5b-instruct",
        U2_DIR / "run_study_u2_healthcare.py",
    )


def test_archived_study_u2_a100_integrity() -> None:
    root_sums = RESULTS_ROOT / "SHA256SUMS.txt"
    if not root_sums.exists():
        pytest.skip("A100 Study U2 TxGemma-9B + MedGemma-4B results not downloaded yet.")

    raw_sums = root_sums.read_bytes()
    assert b"\r\n" not in raw_sums
    for line in raw_sums.decode("utf-8").strip().splitlines():
        expected_hex, rel_p = line.split(None, 1)
        fp = RESULTS_ROOT / rel_p.strip()
        assert fp.exists(), f"Missing A100 Study U2 target: {fp}"
        assert hashlib.sha256(fp.read_bytes()).hexdigest() == expected_hex

    _verify_archived_u2_dir(
        RESULTS_ROOT / "txgemma9b",
        "ledger_study_u2_txgemma9b.json",
        "study_u2_pharma_google_txgemma-9b-chat",
        U2_DIR / "run_study_u2_pharma.py",
    )
    _verify_archived_u2_dir(
        RESULTS_ROOT / "medgemma4b",
        "ledger_study_u2_medgemma4b.json",
        "study_u2_healthcare_google_medgemma-1.5-4b-it",
        U2_DIR / "run_study_u2_healthcare.py",
    )
