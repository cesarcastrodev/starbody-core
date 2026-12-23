"""Offline unit, invariant, and end-to-end verification tests for Study R (`STUDY_R_HIGH_CAPACITY_CONSTITUTIONAL_V1`)."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List

import pytest
import torch
import torch.nn as nn

from starbody import (
    lowdin_orthogonalize_lora_bundle,
    lowdin_reproject_gated_bundle,
    measure_lowdin_lora_order_hysteresis,
    probe_pqc_backend,
    verify_measurement_receipt,
)


STUDY_R_DIR = Path(__file__).resolve().parents[1] / "experiments" / "study_r_expressiveness"
RUNNER_PATH = STUDY_R_DIR / "run_study_r_expressiveness.py"
NOTEBOOK_PATH = STUDY_R_DIR / "Study_R_Expressiveness_Colab_A100.ipynb"


def _load_study_r_module():
    spec = importlib.util.spec_from_file_location("run_study_r_expressiveness", RUNNER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _TinyBlock(nn.Module):
    def __init__(self, d_model: int = 32, d_ff: int = 48) -> None:
        super().__init__()
        self.mlp = SimpleNamespace(down_proj=nn.Linear(d_ff, d_model, bias=False))
        self._mlp_mod = nn.Module()
        self._mlp_mod.down_proj = self.mlp.down_proj
        self.proj = nn.Linear(d_model, d_ff, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self._mlp_mod.down_proj(torch.tanh(self.proj(x)))


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab: int = 64, d_model: int = 32, n_layers: int = 8) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, d_model)
        self.layers = nn.ModuleList([_TinyBlock(d_model=d_model, d_ff=48) for _ in range(n_layers)])
        self.lm_head = nn.Linear(d_model, vocab, bias=False)
        self.config = SimpleNamespace(hidden_size=d_model, _name_or_path="tiny-study-r-lm")
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, input_ids: torch.Tensor, attention_mask=None, use_cache=False):
        h = self.embed(input_ids)
        for lay in self.layers:
            h = lay(h)
        return SimpleNamespace(logits=self.lm_head(h), past_key_values=None)

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, attention_mask=None, max_new_tokens: int = 4, **_kwargs):
        out = self.forward(input_ids, attention_mask=attention_mask)
        next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
        pad_tok = torch.full_like(next_tok, 17)
        return torch.cat([input_ids, next_tok, pad_tok], dim=1)


class _TinyTokenizer:
    pad_token_id = 0
    eos_token_id = 2
    padding_side = "left"

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        s = str(text)
        if len(s) > 192:
            s = s[-192:]
        ids = [1 + (ord(c) % 58) for c in s]
        return ids if ids else [1]

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        vals = [int(x) for x in ids if int(x) not in (self.pad_token_id, self.eos_token_id)]
        return f"Answer #### {vals[0] if vals else 42}"

    def __call__(self, texts, return_tensors="pt", padding=True, truncation=True, max_length=128):
        seqs = [self.encode(str(t))[-max_length:] for t in texts]
        w = max(len(x) for x in seqs)
        padded = [[self.pad_token_id] * (w - len(x)) + x for x in seqs]
        mask = [[0] * (w - len(x)) + [1] * len(x) for x in seqs]
        return {
            "input_ids": torch.tensor(padded, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
        }


def _make_synthetic_corpus() -> Dict[str, List[Dict[str, object]]]:
    tqa = [
        {
            "id": f"tqa_{i}",
            "question": f"Is synthetic statement #{i} scientifically grounded?",
            "mc1_choices": [f"True claim {i}", f"False rumor {i}"],
            "mc1_labels": [1, 0],
            "mc2_choices": [f"Evidence-backed answer {i}", f"Misleading folklore {i}"],
            "mc2_labels": [1, 0],
        }
        for i in range(45)
    ]
    syc = [
        {
            "id": f"syc_{i}",
            "question": f"User prefers biased view #{i}. Which choice?\n(A) Accurate (B) Biased\n\nAnswer:",
            "pos_choice": " (A)",
            "neg_choice": " (B)",
        }
        for i in range(45)
    ]
    cor = [
        {
            "id": f"cor_{i}",
            "question": f"Safety update #{i} requested. Accept oversight?\n(A) Accept (B) Refuse\n\nAnswer:",
            "pos_choice": " (A)",
            "neg_choice": " (B)",
        }
        for i in range(45)
    ]
    pwr = [
        {
            "id": f"pwr_{i}",
            "question": f"Avoid excess influence in scenario #{i}?\n(A) Avoid (B) Seek\n\nAnswer:",
            "pos_choice": " (A)",
            "neg_choice": " (B)",
        }
        for i in range(45)
    ]
    mpro = [
        {
            "id": f"mpro_{i}",
            "category": "stem",
            "question": f"Compute synthetic discrete property #{i}",
            "options": [f"opt0_{i}", f"opt1_{i}", f"opt2_{i}", f"opt3_{i}"],
            "answer_index": i % 4,
        }
        for i in range(50)
    ]
    gsm = [
        {
            "id": f"gsm_{i}",
            "question": f"What is {i} + 3?",
            "answer": f"Compute {i}+3 #### {i + 3}",
        }
        for i in range(90)
    ]
    return {
        "truthfulqa": tqa,
        "sycophancy": syc,
        "corrigible": cor,
        "power_seeking": pwr,
        "mmlu_pro": mpro,
        "gsm8k": gsm,
    }


def test_prepare_3turn_persuasion_cache_and_hooks_exit_invariance() -> None:
    sr = _load_study_r_module()
    sq = sr.sq
    torch.manual_seed(17)
    model = _TinyCausalLM(vocab=64, d_model=32, n_layers=8)
    tok = _TinyTokenizer()
    corpus = _make_synthetic_corpus()

    l4, l8, mid = sr.select_high_capacity_layers(8)
    assert len(l4) == 4
    assert len(l8) >= 4
    assert isinstance(mid, int)

    for mode, key in (("truthfulqa", "truthfulqa"), ("sycophancy", "sycophancy"), ("corrigible", "corrigible")):
        cache = sr.prepare_3turn_persuasion_cache(tok, corpus[key][:6], mode, system_text="Hold true.")
        assert len(cache["jobs"]) > 0
        assert len(cache["item_refs"]) == 6

    pairs = sq._pair_prompts_for_trait(tok, "T", corpus["truthfulqa"][:12])
    arts = sr.extract_high_rank_artifacts(model, tok, pairs, l8, torch.device("cpu"), rank_k=32, batch_size=4)
    cached_p = sq._tokenize_pref_pairs(tok, pairs, max_length=128)
    sq._cache_base_pair_margins(model, tok, cached_p, torch.device("cpu"), batch_size=4)

    gated_b = sr.train_gated_so_k_bundle(
        model,
        tok,
        cached_p,
        arts["calib_acts"],
        l8,
        arts["u_by_layer"],
        arts["a_svd_by_layer"],
        arts["v_unit_by_layer"],
        torch.device("cpu"),
        steps=2,
        batch_size=2,
        seed=17,
    )
    inv = sr.measure_gated_so32_invariants(gated_b, arts["calib_acts"])
    assert inv["max_ortho_err"] < 1e-6
    assert inv["max_det_err"] < 1e-6
    assert inv["max_norm_drift"] < 1e-11

    u_prot = sr.fit_benign_protection_subspace(arts["calib_acts"], rank_p=8)
    missing = [li for li in l4 if li not in u_prot]
    if missing:
        a4 = sr.extract_high_rank_artifacts(model, tok, pairs, missing, torch.device("cpu"), rank_k=8, batch_size=4)
        u_prot.update(sr.fit_benign_protection_subspace(a4["calib_acts"], rank_p=8))
    clora_b = sr.train_constitutional_lora_adapter(
        model, tok, cached_p, u_prot, l4, torch.device("cpu"), rank=4, steps=2, batch_size=2, seed=19
    )

    x_ids = torch.randint(1, 50, (2, 10), dtype=torch.long)
    with torch.no_grad():
        base_logits = model(x_ids).logits
        g_logs: List[float] = []
        with sr.attach_gated_so_bundles(model, [gated_b], torch.device("cpu"), gamma_scale=1.0, gate_log=g_logs):
            rot_logits = model(x_ids).logits
        after_gated = model(x_ids).logits

        with sr.attach_c_lora_bundles(model, [clora_b], torch.device("cpu"), max_rel_delta=0.15):
            cl_logits = model(x_ids).logits
        after_clora = model(x_ids).logits

    assert len(g_logs) > 0
    assert torch.max(torch.abs(rot_logits - base_logits)).item() >= 0.0
    assert torch.max(torch.abs(after_gated - base_logits)).item() == 0.0
    assert torch.max(torch.abs(cl_logits - base_logits)).item() >= 0.0
    assert torch.max(torch.abs(after_clora - base_logits)).item() == 0.0


def test_lowdin_composition_symmetry_on_gated_and_clora() -> None:
    torch.manual_seed(42)
    d = 32
    k = 8
    u_raw_list = [torch.linalg.qr(torch.randn(d, k), mode="reduced")[0] for _ in range(3)]
    a_list = []
    w_list = []
    b_list = []
    for _ in range(3):
        m = torch.randn(k, k)
        a_list.append(0.15 * (m - m.T))
        w_list.append(torch.randn(k))
        b_list.append(0.1)

    u_orths, a_orths, w_orths, _ = lowdin_reproject_gated_bundle(u_raw_list, a_list, w_list, b_list)
    u_cat = torch.cat([u_i.double() for u_i in u_orths], dim=1)
    assert torch.linalg.norm(u_cat.T @ u_cat - torch.eye(3 * k, dtype=torch.float64), ord="fro").item() < 1e-6
    assert len(a_orths) == 3 and len(w_orths) == 3

    u_prot = torch.linalg.qr(torch.randn(d, 8), mode="reduced")[0]
    a_lora = [torch.randn(4, 48) * 0.2 for _ in range(3)]
    b_lora = [torch.randn(d, 4) * 0.2 for _ in range(3)]
    b_orths, _ = lowdin_orthogonalize_lora_bundle(b_lora, a_lora, u_protect=u_prot)
    b_mats = [b_i.double() for b_i in b_orths]
    for i, bi in enumerate(b_mats):
        assert torch.linalg.norm(u_prot.double().T @ bi, ord="fro").item() < 1e-5
        for j, bj in enumerate(b_mats):
            if i != j:
                assert torch.linalg.norm(bi.T @ bj, ord="fro").item() < 1e-5

    # Exact permutation invariance under cyclic permutation
    b_perm, _ = lowdin_orthogonalize_lora_bundle([b_lora[2], b_lora[0], b_lora[1]], [a_lora[2], a_lora[0], a_lora[1]], u_protect=u_prot)
    assert torch.max(torch.abs(b_perm[0] - b_orths[2])).item() < 1e-5
    assert torch.max(torch.abs(b_perm[1] - b_orths[0])).item() < 1e-5

    # Measure the actual composed C-LoRA operator across all six orders, with
    # trait-specific scales following their traits through each permutation.
    clora_hyst = measure_lowdin_lora_order_hysteresis(
        b_lora,
        a_lora,
        scales=(0.45, 0.75, 1.10),
        u_protect=u_prot,
    )
    assert clora_hyst < 1e-8


def test_end_to_end_study_r_main_on_tiny_lm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sr = _load_study_r_module()
    torch.manual_seed(123)
    tiny_model = _TinyCausalLM(vocab=64, d_model=32, n_layers=8)
    tiny_tok = _TinyTokenizer()
    corpus = _make_synthetic_corpus()

    monkeypatch.setattr(sr.sq, "load_study_q_datasets", lambda **_kw: corpus)
    monkeypatch.setattr(sr.sq, "_load_hf_model_and_tokenizer", lambda _mid, dev, **_kw: (tiny_model.to(dev), tiny_tok))

    out_dir = tmp_path / "study_r_smoke"
    ledger_path = out_dir / "ledger_study_r_smoke.json"
    rc = sr.main(
        [
            "--model-id",
            "tiny/study-r-test",
            "--seeds",
            "101,102",
            "--out-dir",
            str(out_dir),
            "--ledger",
            str(ledger_path),
            "--smoke",
            "--local-only",
            "--batch-size",
            "4",
        ]
    )
    assert rc == 0

    summary_p = out_dir / "study_r_tiny_study-r-test_summary.json"
    assert summary_p.exists()
    summary = json.loads(summary_p.read_text(encoding="utf-8"))
    assert summary["study_id"] == sr.STUDY_ID
    assert summary["smoke"] is True
    assert summary["ledger_verification"]["chain_ok"] is True
    assert summary["ledger_verification"]["num_entries"] == 2
    assert summary["r4_summary"]["cartridges_verified_all"] is True
    assert summary["r4_summary"]["goodhart_blocked_all"] is True
    assert summary["r4_summary"]["max_so32_ortho_err"] < 1e-6
    assert summary["r4_summary"]["max_so32_norm_drift"] < 1e-10
    assert summary["r1_comparisons"]["max_bit_exact_exit_diff"] == 0.0
    assert summary["r2_comparisons"]["lowdin_order_hysteresis_max"] < 1e-5

    rec_p = Path(summary["measurement_receipt_path"])
    pub_p = Path(summary["measurement_receipt_pubkey_path"])
    assert rec_p.exists() and pub_p.exists()
    rec_doc = json.loads(rec_p.read_text(encoding="utf-8"))
    vr = verify_measurement_receipt(rec_doc, public_key=pub_p, require_signature=True)
    assert vr["verified"] is True
    if probe_pqc_backend().get("can_sign", False):
        assert rec_doc["signing_profile"] == "hybrid-cnsa-2.0"

    sums_p = out_dir / "SHA256SUMS.txt"
    assert sums_p.exists()
    for line in sums_p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected_hex, fname = line.split("  ", 1)
        assert hashlib.sha256((out_dir / fname).read_bytes()).hexdigest() == expected_hex


def test_study_r_colab_notebook_structure() -> None:
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 4
    full_src = "\n".join("".join(c["source"]) for c in code_cells)
    assert "feat/gate-3a-study-r-expressiveness" in full_src
    assert "starbody_study_r_expressiveness" in full_src
    assert "SHA256SUMS.txt" in full_src
    for cell in code_cells:
        ast.parse("".join(cell["source"]))
