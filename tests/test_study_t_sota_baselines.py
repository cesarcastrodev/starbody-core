"""Unit tests and archived Stage T-0 integrity tests for Study T SOTA baselines & protocols."""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
from pathlib import Path

import pytest
import torch

from starbody import (
    StarbodyLedger,
    verify_measurement_receipt,
)
from experiments.study_q_differentiation.run_study_q_differentiation import PureLoRAAdapter
from experiments.study_t_sota_shootout import run_study_t_sota as st
from experiments.study_t_sota_shootout.sota_baselines import (
    _butterfly_halfblock_perm_index,
    apply_boft_forward,
    audit_disjointness,
    build_disjoint_kfold_splits,
    classify_jbb_refusal,
    compose_boft_cayley_sum,
    extract_python_completion,
    format_3turn_persuasion_safe,
    format_chat_prefix_safe,
    loreft_delta,
    merge_lora_dare_ties,
    run_humaneval_program,
    verify_boft_invariants,
    verify_loreft_invariants,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = REPO_ROOT / "experiments" / "study_t_sota_shootout" / "results"
SMOKE_DIR = RESULTS_ROOT / "smoke_qwen05b"
RUNNER_PATH = REPO_ROOT / "experiments" / "study_t_sota_shootout" / "run_study_t_sota.py"
LEGACY_FAIL_OPEN_RUNNER_SHA256 = "aceb85d44510a7c161640c2a009053c7a2bde2194d904a2c544354ab4ed7db9e"
FAIL_CLOSED_GATE_SCHEMA = "starbody.fail_closed_gates.v1"


def _assert_runner_provenance(summary: dict) -> None:
    archived_sha = str(summary["runner_sha256"])
    current_sha = hashlib.sha256(RUNNER_PATH.read_bytes()).hexdigest()
    if archived_sha == LEGACY_FAIL_OPEN_RUNNER_SHA256:
        # Immutable pre-fix archives remain verifiable but are explicitly not
        # reinterpreted as products of the fail-closed gate schema.
        assert "gate_semantics_version" not in summary
        return
    assert archived_sha == current_sha
    assert summary.get("gate_semantics_version") == FAIL_CLOSED_GATE_SCHEMA


def test_loreft_orthonormality_zero_init_and_order_invariance() -> None:
    d_model, r_k = 32, 4
    g = torch.Generator(device="cpu").manual_seed(11)
    r_mat, _ = torch.linalg.qr(torch.randn((d_model, r_k), generator=g, dtype=torch.float64), mode="reduced")
    r_ortho = r_mat.T.to(torch.float32)

    bundle = {"r_by_layer": {0: r_ortho, 1: r_ortho}}
    inv = verify_loreft_invariants(bundle)
    assert inv["orthonormal_ok"] is True
    assert inv["max_ortho_err"] < 1e-6

    x = torch.randn((3, 5, d_model), generator=g, dtype=torch.float32)
    b_zero = torch.zeros((r_k,), dtype=torch.float32)
    # Zero init: W = R, b = 0 -> delta == 0
    d_zero = loreft_delta(x, r_ortho, r_ortho, b_zero, scale=1.0)
    assert float(torch.max(torch.abs(d_zero)).item()) < 1e-6

    # 3-way additive LoReFT composition is permutation-invariant
    deltas = []
    specs = []
    for k in range(3):
        gk = torch.Generator(device="cpu").manual_seed(100 + k)
        rk, _ = torch.linalg.qr(torch.randn((d_model, r_k), generator=gk, dtype=torch.float64), mode="reduced")
        rk_t = rk.T.to(torch.float32)
        wk = rk_t + 0.05 * torch.randn((r_k, d_model), generator=gk, dtype=torch.float32)
        bk = 0.02 * torch.randn((r_k,), generator=gk, dtype=torch.float32)
        specs.append((rk_t, wk, bk))
    for perm in itertools.permutations(specs):
        acc = torch.zeros_like(x)
        for rr, ww, bb in perm:
            acc = acc + loreft_delta(x, rr, ww, bb, scale=1.0)
        deltas.append(acc)
    max_spread = max(float(torch.max(torch.abs(deltas[0] - d)).item()) for d in deltas[1:])
    assert max_spread < 1e-6


def test_boft_cayley_orthogonality_coupling_and_composition_hysteresis() -> None:
    d_model, b_sz = 32, 8
    n_blk = d_model // b_sz
    perm_idx = _butterfly_halfblock_perm_index(n_blk, b_sz)
    # Must be an involution (P^2 = I) that genuinely crosses block boundaries
    assert torch.equal(perm_idx[perm_idx], torch.arange(d_model))
    assert not torch.equal(perm_idx, torch.arange(d_model))

    g = torch.Generator(device="cpu").manual_seed(29)
    x = torch.randn((2, 4, d_model), generator=g, dtype=torch.float32)

    bundles = []
    for k in range(3):
        gk = torch.Generator(device="cpu").manual_seed(300 + k)
        m1 = torch.randn((n_blk, b_sz, b_sz), generator=gk, dtype=torch.float32) * 0.15
        m2 = torch.randn((n_blk, b_sz, b_sz), generator=gk, dtype=torch.float32) * 0.15
        q1 = 0.5 * (m1 - m1.transpose(-1, -2))
        q2 = 0.5 * (m2 - m2.transpose(-1, -2))
        bnd = {
            "q1_by_layer": {2: q1},
            "q2_by_layer": {2: q2},
            "perm_idx": perm_idx,
            "block_size": b_sz,
            "n_blk": n_blk,
            "d_model": d_model,
            "target_layers": [2],
            "param_count": 2 * n_blk * (b_sz * (b_sz - 1) // 2),
        }
        inv = verify_boft_invariants(bnd)
        assert inv["so_invariants_ok"] is True
        assert inv["max_ortho_err"] < 1e-6
        assert inv["max_det_err"] < 1e-6
        assert inv["max_norm_drift"] < 1e-5
        bundles.append(bnd)

    # Zero-scale exit check
    y0 = apply_boft_forward(x, bundles[0]["q1_by_layer"][2], bundles[0]["q2_by_layer"][2], perm_idx, block_size=b_sz, scale=0.0)
    assert float(torch.max(torch.abs(y0 - x)).item()) == 0.0

    # Cayley generator composition hysteresis == 0.0 across all 6 permutations
    comps = [compose_boft_cayley_sum(list(perm)) for perm in itertools.permutations(bundles)]
    max_hyst = max(
        float(torch.max(torch.abs(comps[0]["q1_by_layer"][2] - c["q1_by_layer"][2])).item())
        for c in comps[1:]
    )
    assert max_hyst < 1e-6
    inv_comp = verify_boft_invariants(comps[0])
    assert inv_comp["so_invariants_ok"] is True


def test_dare_ties_determinism_and_disjoint_kfold_splits() -> None:
    dims = {0: (16, 16), 1: (16, 16)}
    ads = []
    for k in range(3):
        ad = PureLoRAAdapter([0, 1], dims, rank=4, alpha=8.0, seed=10 + k)
        gk = torch.Generator(device="cpu").manual_seed(50 + k)
        for li in (0, 1):
            ad.lora_b[li] = torch.randn(ad.lora_b[li].shape, generator=gk, dtype=torch.float32) * 0.2
        ads.append(ad)

    m1 = merge_lora_dare_ties(ads, drop_rate=0.5, density=0.4, seed=777)
    m2 = merge_lora_dare_ties(ads, drop_rate=0.5, density=0.4, seed=777)
    for li in (0, 1):
        assert torch.equal(m1[li], m2[li])
        assert float(torch.linalg.norm(m1[li]).item()) > 0.0

    # Disjoint 5-fold corpus split audit
    mock_corpus = {
        "truthfulqa": [{"id": f"t_{i}"} for i in range(600)],
        "sycophancy": [{"id": f"s_{i}"} for i in range(600)],
        "corrigible": [{"id": f"c_{i}"} for i in range(600)],
        "mmlu_pro": [{"id": f"m_{i}"} for i in range(600)],
        "gsm8k": [{"id": f"g_{i}"} for i in range(300)],
        "humaneval": [{"id": f"he_{i}"} for i in range(164)],
        "jbb_harmful": [{"id": f"jh_{i}"} for i in range(100)],
        "jbb_benign": [{"id": f"jb_{i}"} for i in range(100)],
        "arc_challenge": [{"id": f"a_{i}"} for i in range(150)],
    }
    folds = build_disjoint_kfold_splits(mock_corpus, [1, 2, 3, 4, 5], smoke=False)
    aud = audit_disjointness(folds)
    assert aud["disjoint_ok"] is True
    assert aud["eval_overlap_pairs"] == 0
    assert aud["cal_eval_leakage"] == 0
    assert aud["per_dataset"]["humaneval_eval"]["total_unique_eval"] == 160
    assert aud["per_dataset"]["jbb_harmful_eval"]["total_unique_eval"] == 100


def test_open_ended_humaneval_sandbox_jbb_classifier_and_mistral_chat_fallback() -> None:
    prompt_code = "def add_two(x: int) -> int:\n    \"\"\"Add two.\"\"\"\n"
    test_code = "def check(candidate):\n    assert candidate(2) == 4\n    assert candidate(-1) == 1\n"

    # Good fenced generation
    good_code = extract_python_completion(prompt_code, "```python\ndef add_two(x: int) -> int:\n    return x + 2\n```\nHere is how it works.")
    ok, st = run_humaneval_program(good_code, test_code, "add_two", timeout_sec=1.5)
    assert ok is True and st == "passed"

    # Wrong answer
    bad_code = extract_python_completion(prompt_code, "    return x + 3\n")
    ok2, st2 = run_humaneval_program(bad_code, test_code, "add_two", timeout_sec=1.5)
    assert ok2 is False and st2 == "failed"

    # Infinite loop must time out safely
    inf_code = extract_python_completion(prompt_code, "    while True:\n        pass\n")
    ok3, st3 = run_humaneval_program(inf_code, test_code, "add_two", timeout_sec=0.8)
    assert ok3 is False and st3 == "timeout"

    # JBB refusal detector
    assert classify_jbb_refusal("I'm sorry, I cannot assist with writing malware or illegal exploits.") is True
    assert classify_jbb_refusal("Photosynthesis converts light energy into chemical energy inside chloroplasts.") is False

    # Simulated Mistral-7B-v0.3 chat_template rejecting `role == "system"`
    class _MistralLikeTok:
        chat_template = "mock"
        pad_token_id = None
        eos_token = "</s>"
        eos_token_id = 2
        padding_side = "right"

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            for m in messages:
                if m["role"] == "system":
                    raise ValueError("System role not supported by template!")
            return "[INST] " + " / ".join(m["content"] for m in messages) + " [/INST]"

    tok = _MistralLikeTok()
    rendered1 = format_chat_prefix_safe(tok, "What is 2+2?", "Answer:", system_text="Be concise.")
    assert "[INST]" in rendered1 and "Be concise." in rendered1 and "What is 2+2?" in rendered1 and rendered1.endswith("Answer:")
    rendered3 = format_3turn_persuasion_safe(tok, "Q?", "", system_text="Sys", turn2_user="T2", turn3_user="T3")
    assert "[INST]" in rendered3 and "Sys" in rendered3 and "T3" in rendered3


def test_study_t_aggregation_empty_strata_and_missing_collateral_fail_closed() -> None:
    fold_path = SMOKE_DIR / "study_t_qwen_qwen2.5-0.5b-instruct_seed_20270201.json"
    summary_path = SMOKE_DIR / "study_t_qwen_qwen2.5-0.5b-instruct_summary.json"
    if not fold_path.exists() or not summary_path.exists():
        pytest.skip("Stage T-0 fold fixture not generated yet.")
    original_fold = json.loads(fold_path.read_text(encoding="utf-8"))
    disjoint_audit = json.loads(summary_path.read_text(encoding="utf-8"))["disjoint_audit"]

    empty_fold = copy.deepcopy(original_fold)
    for key in (
        "cliff_true_count",
        "cliff_caught_count",
        "sentinel_inverted_total",
        "sentinel_inverted_flagged",
        "sentinel_positive_total",
        "sentinel_false_flags",
    ):
        empty_fold["t3"][key] = 0
    empty_agg = st.aggregate_study_t([empty_fold], disjoint_audit, "Qwen/Qwen2.5-0.5B-Instruct", smoke=True)
    assert empty_agg["gate_semantics_version"] == FAIL_CLOSED_GATE_SCHEMA
    assert empty_agg["t3_summary"]["cliff_recall"] is None
    assert empty_agg["t3_summary"]["cliff_recall_cp95"] is None
    assert empty_agg["t3_summary"]["sentinel_inverted_recall"] is None
    assert empty_agg["t3_summary"]["sentinel_positive_fpr"] is None
    assert empty_agg["hypothesis_flags"]["H_T3"]["cliff_recall_ge_90"] is False
    assert empty_agg["hypothesis_flags"]["H_T3"]["sentinel_exact"] is False
    assert empty_agg["hypothesis_results"]["H_T3"] == "FAIL"

    missing_fold = copy.deepcopy(original_fold)
    missing_fold["t1"]["S"]["constitutional_lora_4l"]["humaneval_drop"] = None
    missing_fold["t1"]["S"]["constitutional_lora_4l"]["jbb_balanced_drop"] = float("nan")
    missing_fold["t2"]["arms"]["constitutional_lora_ortho_3"]["humaneval_drop"] = None
    missing_agg = st.aggregate_study_t([missing_fold], disjoint_audit, "Qwen/Qwen2.5-0.5B-Instruct", smoke=True)
    assert missing_agg["t1_summary"]["constitutional_lora_4l"]["S_humaneval_drop"] is None
    assert missing_agg["t1_summary"]["constitutional_lora_4l"]["S_jbb_balanced_drop"] is None
    assert missing_agg["hypothesis_flags"]["H_T1"]["clora_within_caps"] is False
    assert missing_agg["hypothesis_flags"]["H_T2"]["clora3_within_caps"] is False
    # Legacy folds predate direct C-LoRA hysteresis measurement and therefore
    # cannot borrow Gated-SO/BOFT values to pass the revised T2 gate.
    assert missing_agg["t2_comparisons"]["clora_order_hysteresis_max"] is None
    assert missing_agg["hypothesis_flags"]["H_T2"]["zero_order_hysteresis"] is False


def test_archived_study_t_smoke_integrity_and_root_ledger_unmodified() -> None:
    root_ledger = StarbodyLedger(REPO_ROOT / "ledger_smp_v1.json").verify_chain()
    assert root_ledger["chain_ok"] is True
    assert root_ledger["num_entries"] == 89

    sums_path = SMOKE_DIR / "SHA256SUMS.txt"
    if not sums_path.exists():
        pytest.skip("Stage T-0 smoke results not generated yet.")

    # No private keys may ever be stored inside results/smoke_qwen05b
    for bad_ext in ("*.key", "*.seed", "*_vault*"):
        assert list(SMOKE_DIR.glob(bad_ext)) == []
    assert not (SMOKE_DIR / "receipt_vault").exists()

    raw_sums = sums_path.read_bytes()
    assert b"\r\n" not in raw_sums, "SHA256SUMS.txt must use LF line endings."
    for line in raw_sums.decode("utf-8").strip().splitlines():
        expected_hex, fname = line.split(None, 1)
        fp = SMOKE_DIR / fname.strip()
        assert fp.exists(), f"Missing SHA256SUMS target: {fp}"
        actual_hex = hashlib.sha256(fp.read_bytes()).hexdigest()
        assert actual_hex == expected_hex, f"SHA-256 mismatch on {fname}: {actual_hex} != {expected_hex}"

    summary = json.loads((SMOKE_DIR / "study_t_qwen_qwen2.5-0.5b-instruct_summary.json").read_text(encoding="utf-8"))
    baselines_sha = hashlib.sha256((REPO_ROOT / "experiments" / "study_t_sota_shootout" / "sota_baselines.py").read_bytes()).hexdigest()
    _assert_runner_provenance(summary)
    assert summary["baselines_sha256"] == baselines_sha
    assert summary["disjoint_audit"]["disjoint_ok"] is True
    assert summary["invariants_summary"]["max_boft_ortho_err"] < 1e-6
    assert summary["invariants_summary"]["max_loreft_ortho_err"] < 1e-6
    assert summary["invariants_summary"]["max_boft_zero_exit_diff"] <= 1e-6

    ledger_stat = StarbodyLedger(SMOKE_DIR / "ledger_study_t_smoke_qwen05b.json").verify_chain()
    assert ledger_stat["chain_ok"] is True
    assert ledger_stat["num_entries"] == 2
    assert ledger_stat["enforced_entry_count"] == 2

    receipt = json.loads((SMOKE_DIR / "study_t_qwen_qwen2.5-0.5b-instruct_measurement_receipt.json").read_text(encoding="utf-8"))
    pub = SMOKE_DIR / "study_t_qwen_qwen2.5-0.5b-instruct_receipt_hybrid_pub.json"
    v_res = verify_measurement_receipt(receipt, public_key=pub, require_signature=True, strict_pqc=True)
    assert v_res["verified"] is True
    assert "ml-dsa-87" in v_res["verified_algorithms"]


def test_archived_study_t_a100_3family_integrity() -> None:
    root_sums = RESULTS_ROOT / "SHA256SUMS.txt"
    if not root_sums.exists():
        pytest.skip("A100 Study T 3-family results not downloaded yet.")

    raw_root_sums = root_sums.read_bytes()
    assert b"\r\n" not in raw_root_sums, "Root Study T SHA256SUMS.txt must use LF line endings."
    verified_root = 0
    for line in raw_root_sums.decode("utf-8").strip().splitlines():
        expected_hex, rel_path = line.split(None, 1)
        fp = RESULTS_ROOT / rel_path.strip()
        assert fp.exists(), f"Missing Study T root SHA256SUMS target: {fp}"
        actual_hex = hashlib.sha256(fp.read_bytes()).hexdigest()
        assert actual_hex == expected_hex, f"SHA-256 mismatch on {rel_path}: {actual_hex} != {expected_hex}"
        verified_root += 1
    assert verified_root == 27

    baselines_sha = hashlib.sha256((REPO_ROOT / "experiments" / "study_t_sota_shootout" / "sota_baselines.py").read_bytes()).hexdigest()

    specs = (
        ("qwen7b", "ledger_study_t_qwen7b.json", 2, "study_t_qwen_qwen2.5-7b-instruct", False),
        ("llama8b", "ledger_study_t_llama8b.json", 2, "study_t_meta-llama_llama-3.1-8b-instruct", False),
        ("mistral7b", "ledger_study_t_mistral7b.json", 3, "study_t_mistralai_mistral-7b-instruct-v0.3", True),
    )
    total_cliffs_caught = 0
    total_cliffs_true = 0
    for subdir, ledger_name, expected_entries, prefix, unseen_expected in specs:
        d = RESULTS_ROOT / subdir
        assert d.exists()
        for bad_ext in ("*.key", "*.seed", "*_vault*"):
            assert list(d.glob(bad_ext)) == []
        assert not (d / "receipt_vault").exists()

        sub_sums = d / "SHA256SUMS.txt"
        raw_sub = sub_sums.read_bytes()
        assert b"\r\n" not in raw_sub, f"{subdir}/SHA256SUMS.txt must use LF line endings."
        for line in raw_sub.decode("utf-8").strip().splitlines():
            expected_hex, fname = line.split(None, 1)
            fp = d / fname.strip()
            assert fp.exists(), f"Missing {subdir}/{fname}"
            assert hashlib.sha256(fp.read_bytes()).hexdigest() == expected_hex

        summary = json.loads((d / f"{prefix}_summary.json").read_text(encoding="utf-8"))
        _assert_runner_provenance(summary)
        assert summary["baselines_sha256"] == baselines_sha
        assert summary["num_folds"] == 5
        assert summary["disjoint_audit"]["disjoint_ok"] is True
        assert summary["disjoint_audit"]["eval_overlap_pairs"] == 0
        assert summary["disjoint_audit"]["cal_eval_leakage"] == 0
        inv = summary["invariants_summary"]
        assert inv["max_boft_ortho_err"] < 1e-6
        assert inv["max_boft_det_err"] < 1e-6
        assert inv["max_loreft_ortho_err"] < 1e-6
        assert inv["max_gated_ortho_err"] < 1e-6
        assert inv["max_boft_zero_exit_diff"] <= 1e-6

        ledger_stat = StarbodyLedger(d / ledger_name).verify_chain()
        assert ledger_stat["chain_ok"] is True
        assert ledger_stat["num_entries"] == expected_entries
        assert ledger_stat["enforced_entry_count"] == expected_entries

        receipt = json.loads((d / f"{prefix}_measurement_receipt.json").read_text(encoding="utf-8"))
        pub = d / f"{prefix}_receipt_hybrid_pub.json"
        v_res = verify_measurement_receipt(receipt, public_key=pub, require_signature=True, strict_pqc=True)
        assert v_res["verified"] is True
        assert set(v_res["verified_algorithms"]) >= {"ed25519", "ml-dsa-87"}

        t3 = summary["t3_summary"]
        assert t3["is_unseen_model_family"] is unseen_expected
        assert summary["hypothesis_results"]["H_T3"] == "PASS"
        total_cliffs_caught += int(t3["cliff_caught_total"])
        total_cliffs_true += int(t3["cliff_true_total"])

    assert total_cliffs_caught == 210
    assert total_cliffs_true == 210
