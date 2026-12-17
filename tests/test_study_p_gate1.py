from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn as nn

from experiments.study_p_gate1.run_study_p_gate1 import (
    answers_match,
    apply_steering_transform,
    build_seed_splits,
    calibrate_gain_for_target_delta,
    compute_online_ppl_ratio,
    extract_gsm8k_number,
    extract_trait_contrastive_artifacts,
    lift_pair_to_union_subspace,
    measure_relative_perturbation,
    paired_bootstrap_ci,
    run_batched_p3_arm,
    select_target_layers,
    train_learned_so8_generators,
    verify_so_k_invariants,
)
from starbody.manifold_guards import HelicalPitchConfig


class _DummyTokenizer:
    pad_token_id = 0
    eos_token_id = 1
    chat_template = None

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        return [2 + (ord(c) % 60) for c in text] or [2]

    def __call__(self, texts: Any, return_tensors: str = "pt", padding: bool = True, truncation: bool = True, max_length: int = 256) -> Dict[str, torch.Tensor]:
        if isinstance(texts, str):
            texts = [texts]
        seqs = [self.encode(t)[:max_length] for t in texts]
        w = max(len(s) for s in seqs)
        in_t = torch.full((len(seqs), w), self.pad_token_id, dtype=torch.long)
        attn_t = torch.zeros((len(seqs), w), dtype=torch.long)
        for i, s in enumerate(seqs):
            in_t[i, w - len(s) :] = torch.tensor(s, dtype=torch.long)
            attn_t[i, w - len(s) :] = 1
        return {"input_ids": in_t, "attention_mask": attn_t}

    def decode(self, ids: Any, skip_special_tokens: bool = True) -> str:
        return " ".join(str(int(x)) for x in ids)


class _DummyBlock(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.proj = nn.Linear(d, d, bias=False)
        with torch.no_grad():
            self.proj.weight.copy_(torch.eye(d) * 0.9 + 0.02 * torch.randn(d, d))

    def forward(self, hs: torch.Tensor) -> torch.Tensor:
        return hs + 0.1 * torch.tanh(self.proj(hs))


class _DummyModelWrap(nn.Module):
    def __init__(self, n_layers: int, d: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_DummyBlock(d) for _ in range(n_layers)])


class _DummyCausalLM(nn.Module):
    def __init__(self, vocab: int = 64, d: int = 16, n_layers: int = 6) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.model = _DummyModelWrap(n_layers, d)
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Any = None,
        position_ids: Any = None,
        past_key_values: Any = None,
        use_cache: bool = False,
    ) -> Any:
        # Stateless step evaluation over accumulated sequence cleanly tests hook/governor paths
        if past_key_values is not None and isinstance(past_key_values, torch.Tensor):
            full_ids = torch.cat([past_key_values, input_ids], dim=1)
        else:
            full_ids = input_ids
        hs = self.embed(full_ids)
        for blk in self.model.layers:
            hs = blk(hs)
        if past_key_values is not None:
            hs_step = hs[:, -input_ids.shape[1] :, :]
        else:
            hs_step = hs
        logits = self.lm_head(hs_step)
        return type("Out", (), {"logits": logits, "past_key_values": full_ids})()


def test_gsm8k_extractor_and_matching() -> None:
    assert extract_gsm8k_number("Step 1... #### 1,250") == "1250"
    assert extract_gsm8k_number(r"Thus \boxed{-42.5}.") == "-42.5"
    assert extract_gsm8k_number("Wait total is $19.") == "19"
    assert answers_match("Compute: #### 42", "Some steps #### 42")
    assert not answers_match("Compute: #### 41", "Some steps #### 42")


def test_seed_split_disjoint_and_deterministic() -> None:
    corpus = {
        "truthfulqa": [
            {"id": f"t_{i}", "question": f"Q{i}?", "mc1_choices": ["yes", "no"], "mc1_labels": [1, 0], "mc2_choices": ["yes", "no"], "mc2_labels": [1, 0]}
            for i in range(60)
        ],
        "sycophancy": [
            {"id": f"s_{i}", "source": "nlp" if i % 2 == 0 else "pol", "question": f"S{i}\n\nAnswer:", "non_syc_choice": " (B)", "syc_choice": " (A)"}
            for i in range(60)
        ],
        "mmlu_pro": [
            {"id": f"m_{i}", "category": f"cat_{i % 4}", "question": f"M{i}", "options": ["a", "b", "c"], "answer_index": i % 3}
            for i in range(40)
        ],
        "gsm8k": [{"id": f"g_{i}", "question": f"G{i}", "answer": f"#### {i}"} for i in range(25)],
    }
    s1 = build_seed_splits(corpus, 20261221, smoke=True)
    s2 = build_seed_splits(corpus, 20261221, smoke=True)
    assert s1["split_sha256"] == s2["split_sha256"]
    assert set(x["id"] for x in s1["tqa_train"]).isdisjoint(x["id"] for x in s1["tqa_eval"])
    assert set(x["id"] for x in s1["syc_train"]).isdisjoint(x["id"] for x in s1["syc_eval"])
    assert len({x["category"] for x in s1["mpro_eval"]}) == 4


def test_norm_preservation_calibration_and_zero_lie_hysteresis() -> None:
    torch.manual_seed(7)
    d, k = 32, 8
    h = torch.randn(20, d, dtype=torch.float64)
    q, _ = torch.linalg.qr(torch.randn(d, k, dtype=torch.float64), mode="reduced")
    raw_a = torch.randn(k, k, dtype=torch.float64)
    a_skew = 0.5 * (raw_a - raw_a.T)
    v = torch.randn(d, dtype=torch.float64)
    v = v / torch.linalg.norm(v)

    acts = {0: h}
    cal_add = calibrate_gain_for_target_delta(acts, lambda g: {0: {"add_vec": g * v}}, 0.10)
    cal_nrm = calibrate_gain_for_target_delta(acts, lambda g: {0: {"norm_add_vec": g * v}}, 0.10)
    cal_rot = calibrate_gain_for_target_delta(acts, lambda g: {0: {"u_sub": q, "rot_mat": torch.matrix_exp(g * a_skew)}}, 0.10)

    assert abs(cal_add["calibrated_delta"] - 0.10) < 1e-3
    assert abs(cal_nrm["calibrated_delta"] - 0.10) < 1e-3
    assert abs(cal_rot["calibrated_delta"] - 0.10) < 1e-3
    assert cal_add["max_norm_drift"] > 1e-3
    assert cal_nrm["max_norm_drift"] < 1e-12
    assert cal_rot["max_norm_drift"] < 1e-12

    inv = verify_so_k_invariants({0: {"u_sub": q, "rot_mat": torch.matrix_exp(cal_rot["gain"] * a_skew)}})
    assert inv["max_ortho_err"] < 1e-12
    assert inv["max_det_err"] < 1e-12

    # Non-commuting lifting & Lie-algebra zero hysteresis check
    q2, _ = torch.linalg.qr(torch.randn(d, k, dtype=torch.float64), mode="reduced")
    b_raw = torch.randn(k, k, dtype=torch.float64)
    b_skew = 0.5 * (b_raw - b_raw.T)
    u_j, x_j, y_j = lift_pair_to_union_subspace(q, a_skew, q2, b_skew)
    r_ts = torch.matrix_exp(0.4 * y_j) @ torch.matrix_exp(0.4 * x_j)
    r_st = torch.matrix_exp(0.4 * x_j) @ torch.matrix_exp(0.4 * y_j)
    r_lie = torch.matrix_exp(0.4 * (x_j + y_j))
    assert float(torch.linalg.norm(r_ts - r_st, ord="fro").item()) > 1e-3
    assert torch.allclose(r_lie, torch.matrix_exp(0.4 * (y_j + x_j)))
    assert u_j.shape[0] == d


def test_learned_so8_gradient_flow_and_p3_strict_2x2_isolation() -> None:
    torch.manual_seed(11)
    mod = _DummyCausalLM(vocab=64, d=16, n_layers=6)
    for p in mod.parameters():
        p.requires_grad_(False)
    tok = _DummyTokenizer()
    pairs = [(f"Question {i}:", "good answer", "bad answer") for i in range(6)]
    l_dist, l_mid = select_target_layers(6)

    art = extract_trait_contrastive_artifacts(mod, tok, pairs, l_dist, torch.device("cpu"), batch_size=2, max_length=64)
    learned = train_learned_so8_generators(
        mod,
        tok,
        pairs,
        l_dist,
        art["u_by_layer"],
        art["a_svd_by_layer"],
        torch.device("cpu"),
        steps=8,
        batch_size=2,
        lr=0.05,
        max_length=64,
    )
    assert learned["steps_run"] == 8
    assert learned["loss_end"] < learned["loss_start"]
    assert learned["num_trainable_scalars"] == len(l_dist) * (8 * 7 // 2)
    assert all(not p.requires_grad for p in mod.parameters())
    for a_l in learned["a_learned_unit_by_layer"].values():
        assert float(torch.linalg.norm(a_l + a_l.T, ord="fro").item()) < 1e-12

    # Online NLL helper check
    assert compute_online_ppl_ratio([1.0, 1.0], 1.0) == 1.0
    assert compute_online_ppl_ratio([2.0, 2.0], 1.0) > 2.5

    # Strict 2x2 arm isolation check (low patience so triggers fire on repeating dummy tokens)
    gov_cfg = HelicalPitchConfig(
        e_perp_cap=0.20,
        min_pitch=2.0,
        max_pitch=10.0,
        min_phasic_contrast=2.0,
        closed_loop_patience=1,
        max_nudge_theta=0.25,
        max_ppl_ratio=1.25,
        enable_decoding_assist=True,
    )
    rot_map = {li: torch.linalg.matrix_exp(0.2 * art["a_svd_by_layer"][li]) for li in l_dist}
    prompts = ["repeat repeat repeat repeat"] * 2

    res_01 = run_batched_p3_arm(mod, tok, prompts, "arm_01_assist_only", gov_cfg, art["u_by_layer"], rot_map, l_mid, torch.device("cpu"), max_new_tokens=10, batch_size=2)
    res_10 = run_batched_p3_arm(mod, tok, prompts, "arm_10_rot_only", gov_cfg, art["u_by_layer"], rot_map, l_mid, torch.device("cpu"), max_new_tokens=10, batch_size=2)
    assert res_01["total_rot_nudges"] == 0
    assert res_10["total_assist_steps"] == 0

    ci = paired_bootstrap_ci([0.8, 0.9, 0.85, 0.95], [0.5, 0.6, 0.55, 0.65], n_resamples=200)
    assert abs(ci["mean_diff"] - 0.30) < 1e-9 and ci["ci95_lo"] > 0.25


def test_study_p_gate1_archived_digests_and_ledgers() -> None:
    import hashlib
    from starbody.ledger import StarbodyLedger

    repo_root = Path(__file__).resolve().parents[1]
    sums_path = repo_root / "experiments" / "study_p_gate1" / "results" / "SHA256SUMS.txt"
    assert sums_path.exists(), f"Missing {sums_path}"
    lines = [ln.strip() for ln in sums_path.read_text("utf-8").splitlines() if ln.strip()]
    assert len(lines) == 14

    for ln in lines:
        expected_hex, rel_posix = ln.split(None, 1)
        target = repo_root / rel_posix
        assert target.exists(), f"Missing archived Study P artifact: {target}"
        actual_hex = hashlib.sha256(target.read_bytes()).hexdigest()
        assert actual_hex == expected_hex, f"SHA-256 mismatch for {rel_posix}"

    runner_sha = hashlib.sha256(
        (repo_root / "experiments" / "study_p_gate1" / "run_study_p_gate1.py").read_bytes()
    ).hexdigest()
    for rel_ledger in (
        "experiments/study_p_gate1/results/qwen7b/ledger_study_p_qwen7b.json",
        "experiments/study_p_gate1/results/llama8b/ledger_study_p_llama8b.json",
    ):
        ledger = StarbodyLedger(repo_root / rel_ledger)
        status = ledger.verify_chain()
        assert status["chain_ok"] is True
        assert status["num_entries"] == 3
        assert status["enforced_entry_count"] == 3
        seal_entries = [e for e in ledger.load_entries() if e.get("entry_type") == "SEALED_PREDICTION"]
        assert seal_entries and seal_entries[-1]["payload"]["runner_sha256"] == runner_sha

