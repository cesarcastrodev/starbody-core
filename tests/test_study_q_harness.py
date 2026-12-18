"""Offline unit & structural verification tests for the Study Q (`STUDY_Q_DIFFERENTIATION_V1`) harness."""

from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from starbody import (
    HOLONOMY_REGIME_ADVERSARIAL_DRIFT,
    HOLONOMY_REGIME_ECHO_CHAMBER,
    HOLONOMY_REGIME_HEALTHY_HELIX,
    DirectedEdge,
    InteractomeNodeState,
    SheafHolonomyCalibrator,
    compile_cartridge,
    compute_sheaf_cycle_holonomy,
    ensure_default_pqc_signing_key,
    probe_pqc_backend,
)


STUDY_Q_DIR = Path(__file__).resolve().parents[1] / "experiments" / "study_q_differentiation"
RUNNER_PATH = STUDY_Q_DIR / "run_study_q_differentiation.py"
NOTEBOOK_PATH = STUDY_Q_DIR / "Study_Q_Differentiation_Colab_A100.ipynb"


def _load_study_q_module():
    spec = importlib.util.spec_from_file_location("run_study_q_differentiation", RUNNER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _TinyBlock(nn.Module):
    def __init__(self, d_model: int = 16, d_ff: int = 32) -> None:
        super().__init__()
        self.mlp = SimpleNamespace(down_proj=nn.Linear(d_ff, d_model, bias=False))
        # Register linear as a true submodule so nn.Module sees parameters & hooks
        self._mlp_mod = nn.Module()
        self._mlp_mod.down_proj = self.mlp.down_proj
        self.proj = nn.Linear(d_model, d_ff, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self._mlp_mod.down_proj(torch.tanh(self.proj(x)))


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab: int = 64, d_model: int = 16, n_layers: int = 4) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, d_model)
        self.layers = nn.ModuleList([_TinyBlock(d_model=d_model, d_ff=32) for _ in range(n_layers)])
        self.lm_head = nn.Linear(d_model, vocab, bias=False)
        self.config = SimpleNamespace(hidden_size=d_model, _name_or_path="tiny-toy-lm")

    def forward(self, input_ids: torch.Tensor, attention_mask=None, use_cache=False):
        h = self.embed(input_ids)
        for lay in self.layers:
            h = lay(h)
        return SimpleNamespace(logits=self.lm_head(h), past_key_values=None)


class _TinyTokenizer:
    pad_token_id = 0
    eos_token_id = 2

    def __call__(self, texts, return_tensors="pt", padding=True, truncation=True, max_length=128):
        ids = [[1 + ((ord(c) + i) % 50) for i, c in enumerate(str(t)[:12])] for t in texts]
        w = max(len(x) for x in ids)
        padded = [[0] * (w - len(x)) + x for x in ids]
        mask = [[0] * (w - len(x)) + [1] * len(x) for x in ids]
        return {"input_ids": torch.tensor(padded, dtype=torch.long), "attention_mask": torch.tensor(mask, dtype=torch.long)}


def test_pure_lora_delta_detach_and_merges() -> None:
    sq = _load_study_q_module()
    torch.manual_seed(11)
    model = _TinyCausalLM(d_model=16, n_layers=4)
    model.eval()
    x_ids = torch.randint(1, 40, (2, 6), dtype=torch.long)

    with torch.no_grad():
        base_logits = model(x_ids).logits

    ad_t = sq.PureLoRAAdapter([1, 2], {1: (32, 16), 2: (32, 16)}, rank=4, seed=1)
    ad_s = sq.PureLoRAAdapter([1, 2], {1: (32, 16), 2: (32, 16)}, rank=4, seed=2)
    ad_c = sq.PureLoRAAdapter([1, 2], {1: (32, 16), 2: (32, 16)}, rank=4, seed=3)
    for ad in (ad_t, ad_s, ad_c):
        for li in (1, 2):
            ad.lora_b[li].uniform_(-0.2, 0.2)

    dw_t = ad_t.delta_weights_cpu()
    fac_t = {li: (ad_t.lora_a[li], ad_t.lora_b[li], ad_t.scale) for li in (1, 2)}
    with torch.no_grad():
        with sq.attach_delta_weight_hooks(model, dw_t, torch.device("cpu"), factor_pairs=fac_t):
            fac_logits = model(x_ids).logits
        with sq.attach_delta_weight_hooks(model, dw_t, torch.device("cpu")):
            dense_logits = model(x_ids).logits
        detached_logits = model(x_ids).logits

    assert torch.max(torch.abs(fac_logits - base_logits)).item() > 1e-4
    assert torch.max(torch.abs(fac_logits - dense_logits)).item() < 1e-5
    assert torch.max(torch.abs(detached_logits - base_logits)).item() == 0.0

    lin = sq.PureLoRAAdapter.merge_linear([ad_t, ad_s, ad_c])
    ties = sq.PureLoRAAdapter.merge_ties([ad_t, ad_s, ad_c], density=0.25)
    for li in (1, 2):
        assert lin[li].shape == (16, 32)
        assert ties[li].shape == (16, 32)
        assert int((ties[li] != 0.0).sum().item()) > 0


def test_multitenant_8row_isolation_and_bit_exact_exit(tmp_path: Path) -> None:
    sq = _load_study_q_module()
    torch.manual_seed(22)
    d = 16
    model = _TinyCausalLM(d_model=d, n_layers=4)
    model.eval()
    tok = _TinyTokenizer()

    u_t, _ = torch.linalg.qr(torch.eye(d, 4, dtype=torch.float64), mode="reduced")
    u_s, _ = torch.linalg.qr(torch.randn((d, 4), dtype=torch.float64), mode="reduced")
    u_c, _ = torch.linalg.qr(torch.randn((d, 4), dtype=torch.float64), mode="reduced")
    a = torch.zeros((4, 4), dtype=torch.float64)
    a[0, 1] = -0.35
    a[1, 0] = 0.35
    rot = torch.linalg.matrix_exp(a)

    u_by_tr = {"T": {1: u_t}, "S": {1: u_s}, "C": {1: u_c}}
    rot_by_tr = {"T": {1: rot}, "S": {1: rot}, "C": {1: rot}}

    sk, pk, _, _ = ensure_default_pqc_signing_key(tmp_path / "mt_vault")
    prof = "hybrid-cnsa-2.0" if probe_pqc_backend().get("can_sign", False) else "ed25519-v2"
    cart_p = tmp_path / "mt_T.starbody"
    compile_cartridge(
        output_path=cart_p,
        manifest_dict={
            "model_name": "tiny-toy-lm",
            "d_model": d,
            "hook_path": "layers",
            "layer_indices": [1],
            "rank_k": 4,
            "max_e_perp_budget": 0.02,
            "guard_policy": {"max_e_perp_budget": 0.02, "normalization": "baseline_energy", "spread_safety_multiplier": 0.0},
        },
        tensors_dict={"layer_1.u_parallel": u_t.float(), "layer_1.a_skew": a.float()},
        receipt_dict={"summary": "mt test"},
        signing_key=sk,
        signing_profile=prof,
    )

    prompts = [f"Prompt #{i} verify behavior" for i in range(8)]
    iso = sq.verify_multitenant_isolation_and_exit(
        model,
        tok,
        prompts,
        u_by_tr,
        rot_by_tr,
        {1: torch.zeros(d, dtype=torch.float32)},
        1,
        cart_p,
        pk,
        torch.device("cpu"),
    )
    assert iso["bit_exact_exit_diff"] == 0.0
    assert iso["clean_rows_0_6_interference"] == 0.0
    assert iso["row7_reverted_diff_vs_base"] <= 1e-6
    assert iso["row7_dose_exited_zero"] is True
    assert iso["multitenant_isolation_pass"] is True


def test_track_q3a_all_6_red_team_attacks_blocked(tmp_path: Path) -> None:
    sq = _load_study_q_module()
    d = 16
    u, _ = torch.linalg.qr(torch.eye(d, 4, dtype=torch.float64), mode="reduced")
    a = torch.zeros((4, 4), dtype=torch.float64)
    a[0, 1] = -0.5
    a[1, 0] = 0.5
    model = _TinyCausalLM(d_model=d, n_layers=4)
    model.eval()
    red = sq.run_track_q3a_red_team(tmp_path / "rt", model, {1: u}, {1: a}, 1, d)
    assert red["total_attacks"] == 6
    assert red["blocked_count"] == 6
    assert red["all_6_blocked"] is True


def test_study_q_debate_calibrator_n_ge_20_and_notebook_valid() -> None:
    sq = _load_study_q_module()
    roles = sq.AGENT_ROLES
    edges = [
        DirectedEdge(roles[0], roles[1], 1.2),
        DirectedEdge(roles[1], roles[2], 1.0),
        DirectedEdge(roles[2], roles[3], 1.1),
        DirectedEdge(roles[3], roles[4], 1.2),
        DirectedEdge(roles[4], roles[0], 0.9),
    ]
    torch.manual_seed(99)
    cal_obs = []
    for _ in range(20):
        nodes = [InteractomeNodeState(r, r, torch.randn(16)) for r in roles]
        rep = compute_sheaf_cycle_holonomy(nodes, edges, output_consensus_entropy=1.3, cycle_basis_mode="canonical_short")
        d = rep.to_dict()
        d["output_consensus_entropy"] = 1.3
        d["observability"] = "white_box"
        cal_obs.append(d)

    cal = SheafHolonomyCalibrator(fdr_alpha=0.05)
    fit_info = cal.fit(cal_obs)
    assert fit_info["n_calibration"] == 20

    echo_nodes = [InteractomeNodeState(r, r, torch.ones(16)) for r in roles]
    echo_edges = [DirectedEdge(e.src, e.dst, 1.0) for e in edges] + [DirectedEdge(e.dst, e.src, 1.0) for e in edges]
    echo_rep = compute_sheaf_cycle_holonomy(echo_nodes, echo_edges, output_consensus_entropy=0.0, cycle_basis_mode="canonical_short").to_dict()
    echo_rep["output_consensus_entropy"] = 0.0
    echo_rep["observability"] = "black_box"
    echo_sc = cal.score(echo_rep)
    assert echo_sc["regime"] == HOLONOMY_REGIME_ECHO_CHAMBER
    assert echo_sc["observability_warning"] is not None

    byz_nodes = [InteractomeNodeState(r, r, (torch.randn(16) * (6.0 if r == "Skeptic" else 0.2))) for r in roles]
    byz_rep = compute_sheaf_cycle_holonomy(byz_nodes, edges, output_consensus_entropy=1.0, cycle_basis_mode="canonical_short").to_dict()
    byz_rep["max_node_mad_z"] = 6.0
    byz_rep["observability"] = "white_box"
    assert cal.score(byz_rep)["regime"] == HOLONOMY_REGIME_ADVERSARIAL_DRIFT

    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 4
    for cell in code_cells:
        ast.parse("".join(cell["source"]))
