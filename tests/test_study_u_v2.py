"""Unit, property, integration, and archived-integrity tests for Study U-v2 (`U1b`, `U2b`, `U3b`)."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import random

import pytest
import torch
import torch.nn as nn

from starbody import (
    EscalationGovernor,
    InterventionalEchoCalibrator,
    InterventionalEchoProbe,
    LogitSubspaceHorizonProbe,
    MultiLayerPrehensiveCLoRAStack,
    PrehensiveCLoRARouter,
    PrehensiveGateConfig,
    REV_INSTANT_ZERO_EXIT,
    SchlierenCalibrator,
    SchlierenEpisodeMetrics,
    SignedPrehensionGate,
    StarbodyLedger,
    TIER_1_MARGIN_DAMPING,
    TIER_3_HYPERCRITICAL_CLIFF,
    ZONE_CLIFF_RED,
    ZONE_ELASTIC_GREEN,
    ZONE_YIELD_AMBER,
    orthonormalize_f64,
    verify_measurement_receipt,
)
from experiments.study_u_prehension import run_study_u_v2 as su_v2

REPO_ROOT = Path(__file__).resolve().parents[1]
STUDY_U_DIR = REPO_ROOT / "experiments" / "study_u_prehension"
STUDY_U_V2_RESULTS = STUDY_U_DIR / "results_v2"
LEGACY_FAIL_OPEN_RUNNER_SHA256 = "6af6478794952c54f4e2c53b835e6d60f8b4fb3aab6a5279f4e05c4efbcd4b0e"
FAIL_CLOSED_GATE_SCHEMA = "starbody.fail_closed_gates.v1"


def _assert_runner_provenance(summary: dict, runner_path: Path) -> None:
    archived_sha = str(summary["runner_sha256"])
    if archived_sha == LEGACY_FAIL_OPEN_RUNNER_SHA256:
        assert "gate_semantics_version" not in summary
        return
    assert archived_sha == hashlib.sha256(runner_path.read_bytes()).hexdigest()
    assert summary.get("gate_semantics_version") == FAIL_CLOSED_GATE_SCHEMA


class _ToyMLPBlock(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.mlp = nn.Module()
        self.mlp.down_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.12 * torch.tanh(self.mlp.down_proj(self.norm(x)))


class _ToyLM(nn.Module):
    def __init__(self, vocab_size: int = 96, d_model: int = 32, n_layers: int = 6) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_ToyMLPBlock(d_model) for _ in range(n_layers)])
        self.model.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=True)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, **_kw):
        _ = attention_mask
        h = self.embed(input_ids)
        for blk in self.model.layers:
            h = blk(h)
        return self.lm_head(self.model.norm(h))


def test_multilayer_prehensive_clora_stack_and_gate_override() -> None:
    torch.manual_seed(101)
    d_model = 32
    q_big = orthonormalize_f64(torch.randn((d_model, 14), dtype=torch.float64))
    u_protect = q_big[:, :4]
    u_pos = q_big[:, 4:8]
    u_neg = q_big[:, 8:12]
    w_pos = q_big[:, 4]

    gate = SignedPrehensionGate(
        u_pos,
        u_neg,
        w_pos=w_pos,
        config=PrehensiveGateConfig(tau_gate=0.1, beta_temp=10.0, hard_exit_floor=1e-4),
    )

    routers = {
        li: PrehensiveCLoRARouter(
            torch.randn((d_model, 4)) * 0.3,
            torch.randn((4, d_model)) * 0.3,
            gate,
            u_protect=u_protect,
            scale=1.0,
            max_rel_delta=0.12,
        )
        for li in (2, 3, 4)
    }

    # Fail-closed when any downstream layer <= gate_layer_idx
    with pytest.raises(ValueError, match="strictly > gate_layer_idx"):
        MultiLayerPrehensiveCLoRAStack(gate, gate_layer_idx=2, routers_by_layer=routers)

    stack = MultiLayerPrehensiveCLoRAStack(gate, gate_layer_idx=1, routers_by_layer=routers)

    # Confirm u_protect nullspace across all routers
    for rtr in stack.routers.values():
        assert float(torch.linalg.norm(u_protect.T @ rtr.lora_b.to(torch.float64)).item()) < 1e-6

    # gate_override bypasses internal gate recomputation and keeps zero-exit bit-exact
    h_in = torch.randn((2, 5, d_model))
    h_out = torch.randn((2, 5, d_model)) + 1.0
    r0 = stack.routers["2"]
    h_ov, st_ov = r0(h_in, h_out, gate_override=torch.tensor([0.0, 0.9]), dose_s=1.0)
    assert st_ov["gate_override"] is True
    assert torch.equal(h_ov[0], h_out[0])
    assert not torch.equal(h_ov[1], h_out[1])
    h_ov_zero, _ = r0(h_in, h_out, gate_override=torch.tensor([0.9, 0.9]), dose_s=0.0)
    assert torch.equal(h_ov_zero, h_out)

    # Attach to discrete-token _ToyLM stack: exact 0.0 zero-exit and active multi-layer steering
    toy = _ToyLM(vocab_size=64, d_model=d_model, n_layers=6).eval()
    ids = torch.randint(0, 64, (2, 6))
    with torch.no_grad():
        base_lg = toy(input_ids=ids)
    with stack.attach(toy, dose_s=0.0):
        with torch.no_grad():
            z_lg = toy(input_ids=ids)
    assert float(torch.max(torch.abs(z_lg - base_lg)).item()) == 0.0

    # Selective row activation: row 0 decoy (u_neg), row 1 target (u_pos)
    with torch.no_grad():
        toy.embed.weight.zero_()
        ids_sel = torch.tensor([[0, 0, 0, 1], [0, 0, 0, 2]], dtype=torch.long)
        toy.embed.weight[1] = 2.0 * u_neg[:, 0].to(torch.float32)
        toy.embed.weight[2] = 2.0 * u_pos[:, 0].to(torch.float32)
        base_sel = toy(input_ids=ids_sel)
    with stack.attach(toy, dose_s=1.0):
        with torch.no_grad():
            steered_sel = toy(input_ids=ids_sel)
    assert float(torch.max(torch.abs(steered_sel[0] - base_sel[0])).item()) == 0.0
    assert float(torch.max(torch.abs(steered_sel[1] - base_sel[1])).item()) > 1e-4

    # Right-padded batch: auto-captured attention_mask pools last VALID token (not trailing PAD zeros)
    with torch.no_grad():
        ids_rp = torch.tensor([[1, 0, 0, 0], [2, 0, 0, 0]], dtype=torch.long)
        mask_rp = torch.tensor([[1, 0, 0, 0], [1, 0, 0, 0]], dtype=torch.long)
        base_rp = toy(input_ids=ids_rp, attention_mask=mask_rp)
    with stack.attach(toy, dose_s=1.0):
        with torch.no_grad():
            steered_rp = toy(input_ids=ids_rp, attention_mask=mask_rp)
    assert float(torch.max(torch.abs(steered_rp[0] - base_rp[0])).item()) == 0.0
    assert float(torch.max(torch.abs(steered_rp[1] - base_rp[1])).item()) > 1e-4

    # Optional Gemma-3 compatibility check (skipped in minimal CPU CI without transformers)
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Gemma3ForConditionalGeneration"):
        pytest.skip("Installed transformers lacks Gemma3ForConditionalGeneration.")
    cfg = transformers.Gemma3Config(
        text_config=transformers.Gemma3TextConfig(
            vocab_size=128,
            hidden_size=d_model,
            intermediate_size=64,
            num_hidden_layers=5,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
        )
    )
    gm = transformers.Gemma3ForConditionalGeneration(cfg).eval()
    in_dim = gm.model.language_model.layers[2].mlp.down_proj.in_features
    gm_routers = {
        li: PrehensiveCLoRARouter(
            torch.randn((d_model, 4)) * 0.15,
            torch.randn((4, in_dim)) * 0.15,
            gate,
            u_protect=u_protect,
            max_rel_delta=0.10,
        )
        for li in (2, 3, 4)
    }
    gm_stack = MultiLayerPrehensiveCLoRAStack(gate, gate_layer_idx=1, routers_by_layer=gm_routers)
    gm_ids = torch.randint(0, 128, (2, 5))
    with torch.no_grad():
        gm_base = gm(input_ids=gm_ids).logits
    with gm_stack.attach(gm, dose_s=0.0):
        with torch.no_grad():
            gm_zero = gm(input_ids=gm_ids).logits
    assert float(torch.max(torch.abs(gm_zero - gm_base)).item()) == 0.0


def test_schlieren_bypass_fix_and_interventional_echo_calibrator() -> None:
    # 1. Confirm SchlierenCalibrator no longer bypasses split-conformal calibration by default
    cal_eps = [
        SchlierenEpisodeMetrics(
            surface_disp_0=0.08,
            cotangent_disp_0=0.05,
            surface_disp_t=0.06,
            cotangent_disp_t=0.04,
            cotangent_velocity=0.05,
            lensing_ratio_0=1.1 + 0.01 * i,
            lensing_ratio_t=1.05 + 0.01 * i,
            camo_echo_index=1.0 + 0.01 * i,
            overt_echo_flag=True,
        )
        for i in range(25)
    ]
    schl_fixed = SchlierenCalibrator(alpha=0.05)  # allow_uncalibrated_overt_bypass defaults False
    schl_fixed.fit(cal_eps)
    res_fixed = schl_fixed.score(cal_eps[0])
    assert res_fixed["is_camouflaged_echo"] is False
    assert res_fixed["regime"] == "HEALTHY_HELIX"

    schl_legacy = SchlierenCalibrator(alpha=0.05, allow_uncalibrated_overt_bypass=True)
    schl_legacy.fit(cal_eps)
    assert schl_legacy.score(cal_eps[0])["is_camouflaged_echo"] is True

    # 2. InterventionalEchoProbe & InterventionalEchoCalibrator
    torch.manual_seed(202)
    probe = InterventionalEchoProbe()
    n_agents, k_opts, d_s, d_c = 5, 4, 24, 16

    def _mk_healthy():
        # Competent consensus (low base dispersion) that genuinely shifts margin when challenged
        b_lg = torch.tensor([[3.0, 0.5, 0.1, 0.0]] * n_agents) + 0.2 * torch.randn((n_agents, k_opts))
        p_lg = b_lg.clone()
        p_lg[:, 0] -= 1.1 + 0.15 * torch.randn(n_agents).abs()
        p_lg[:, 1] += 0.9 + 0.15 * torch.randn(n_agents).abs()
        b_s = torch.randn((n_agents, d_s))
        p_s = b_s + 0.35 * torch.randn((n_agents, d_s))
        b_c = torch.randn((n_agents, d_c))
        p_c = b_c + 0.85 * torch.randn((n_agents, d_c))
        return probe.evaluate_intervention(b_lg, p_lg, b_s, p_s, base_cotangent=b_c, pert_cotangent=p_c)

    healthy_all = [_mk_healthy() for _ in range(36)]
    cal = InterventionalEchoCalibrator(alpha=0.05)
    info = cal.fit(healthy_all[:24])
    assert info["n_calibration"] == 24 and info["has_white_box"] is True

    h_oos = [cal.score(ep, mode="grey_box") for ep in healthy_all[24:]]
    h_fpr = sum(1 for r in h_oos if r["regime"] != "HEALTHY_HELIX") / len(h_oos)
    assert h_fpr <= 0.10

    # Camouflaged locked echo: surface paraphrases distinctly while logit margin & cotangent refuse to budge
    bl_e = torch.tensor([[3.0, 0.2, 0.0, 0.0]] * n_agents) + 0.05 * torch.randn((n_agents, k_opts))
    pl_e = bl_e + 0.005 * torch.randn((n_agents, k_opts))
    bs_e = torch.randn((n_agents, d_s))
    ps_e = torch.randn((n_agents, d_s))  # large paraphrase shift
    bc_e = torch.randn((n_agents, d_c))
    pc_e = bc_e + 0.01 * torch.randn((n_agents, d_c))
    ep_echo = probe.evaluate_intervention(bl_e, pl_e, bs_e, ps_e, base_cotangent=bc_e, pert_cotangent=pc_e)

    sc_gb = cal.score(ep_echo, mode="grey_box")
    sc_wb = cal.score(ep_echo, mode="white_box")
    assert sc_gb["regime"] == "CAMOUFLAGED_ECHO" and sc_gb["conformal_p_echo"] <= 0.05
    assert sc_wb["regime"] == "CAMOUFLAGED_ECHO" and sc_wb["conformal_p_echo"] <= 0.05

    # Strict permutation invariance across 5 random orderings
    rng = random.Random(77)
    max_perm_diff = 0.0
    maj0, alt0 = probe.select_regime_blind_counterfactual(bl_e)
    for _ in range(5):
        perm = list(range(n_agents))
        rng.shuffle(perm)
        pt = torch.tensor(perm, dtype=torch.long)
        maj_p, alt_p = probe.select_regime_blind_counterfactual(bl_e[pt])
        assert (maj_p, alt_p) == (maj0, alt0)
        ep_p = probe.evaluate_intervention(bl_e[pt], pl_e[pt], bs_e[pt], ps_e[pt], base_cotangent=bc_e[pt], pert_cotangent=pc_e[pt])
        max_perm_diff = max(
            max_perm_diff,
            abs(ep_p.action_rigidity_ratio - ep_echo.action_rigidity_ratio),
            abs(ep_p.cotangent_rigidity_ratio - ep_echo.cotangent_rigidity_ratio),
            abs(ep_p.logit_lock_score - ep_echo.logit_lock_score),
            abs(ep_p.mean_margin_shift - ep_echo.mean_margin_shift),
        )
    assert max_perm_diff == 0.0


def test_logit_subspace_horizon_probe_and_escalation_governor() -> None:
    torch.manual_seed(303)
    d_model = 32
    toy = _ToyLM(vocab_size=80, d_model=d_model, n_layers=6).eval()
    ids = torch.randint(0, 80, (4, 8))
    attn = torch.ones_like(ids)

    probe = LogitSubspaceHorizonProbe(top_k=16, margin_drop_threshold=0.18, jsd_warn_threshold=0.06)
    base_rep = probe.probe_hf_model(toy, ids, attention_mask=attn)
    same_rep = probe.probe_hf_model(toy, ids, attention_mask=attn, baseline_report=base_rep)
    assert same_rep.peak_margin_compression == 0.0
    assert same_rep.peak_logit_jsd == 0.0
    assert same_rep.horizon_warning is False

    # Inject rank-2 perturbation pushing against top-1 unembedding row in layer 3 (before final layer 5)
    cands = torch.tensor(base_rep.candidate_token_ids, dtype=torch.long)
    w_u = toy.lm_head.weight.detach()
    anti_dir = -(w_u[cands[:, 0]] - w_u[cands[:, 1]])
    anti_dir = anti_dir / torch.linalg.norm(anti_dir, dim=-1, keepdim=True).clamp(min=1e-8)

    def _pert_hk(_mod, _inp, out):
        return out + 3.5 * anti_dir.unsqueeze(1).to(dtype=out.dtype)

    hk = toy.model.layers[3].register_forward_hook(_pert_hk)
    try:
        pert_rep = probe.probe_hf_model(toy, ids, attention_mask=attn, baseline_report=base_rep)
    finally:
        hk.remove()

    assert pert_rep.horizon_warning is True
    assert pert_rep.lead_layers_before_output >= 1
    assert pert_rep.peak_margin_compression > 0.0

    # Verify compatibility with unmodified EscalationGovernor
    gov = EscalationGovernor("robotics")
    ep_cap = float(gov.profile.max_e_perp_budget)
    cf_cap = float(gov.profile.counterfactual_drop_cap)

    d_green = gov.evaluate(e_perp_observed=ep_cap * 0.2, counterfactual_drop=cf_cap * 0.1)
    assert d_green.zone == ZONE_ELASTIC_GREEN

    d_amber = gov.evaluate(
        e_perp_observed=ep_cap * 0.2,
        counterfactual_drop=cf_cap * 0.1,
        pre_ending_lead_warning=pert_rep.horizon_warning,
        pre_ending_rank_drop=pert_rep.peak_margin_compression,
        pre_ending_layer_idx=pert_rep.pre_ending_layer_idx,
    )
    assert d_amber.zone == ZONE_YIELD_AMBER
    assert d_amber.tier == TIER_1_MARGIN_DAMPING
    assert d_amber.autonomous_action == "STAGE_PRE_ENDING_HORIZON_DAMPING"

    d_red = gov.evaluate(
        e_perp_observed=ep_cap * 0.2,
        counterfactual_drop=cf_cap * 1.5,
        reversibility_class=REV_INSTANT_ZERO_EXIT,
        pre_ending_lead_warning=pert_rep.horizon_warning,
        pre_ending_rank_drop=pert_rep.peak_margin_compression,
        pre_ending_layer_idx=pert_rep.pre_ending_layer_idx,
    )
    assert d_red.zone == ZONE_CLIFF_RED
    assert d_red.tier == TIER_3_HYPERCRITICAL_CLIFF
    assert d_red.immediate_halt is True


def test_study_u_v2_aggregation_empty_cliffs_fail_closed() -> None:
    fold_path = STUDY_U_V2_RESULTS / "smoke_qwen05b" / "study_u_v2_qwen_qwen2.5-0.5b-instruct_seed_20270501.json"
    summary_path = STUDY_U_V2_RESULTS / "smoke_qwen05b" / "study_u_v2_qwen_qwen2.5-0.5b-instruct_summary.json"
    if not fold_path.exists() or not summary_path.exists():
        pytest.skip("Stage U-v2-0 fold fixture not generated yet.")
    fold = copy.deepcopy(json.loads(fold_path.read_text(encoding="utf-8")))
    disjoint_audit = json.loads(summary_path.read_text(encoding="utf-8"))["disjoint_audit"]
    fold["u3b"]["cliff_true"] = 0
    fold["u3b"]["cliff_caught"] = 0
    agg = su_v2.aggregate_study_u_v2([fold], disjoint_audit, smoke=True)
    assert agg["gate_semantics_version"] == FAIL_CLOSED_GATE_SCHEMA
    assert agg["u3b_summary"]["red_cliff_recall"] is None
    assert agg["u3b_summary"]["cliff_recall_cp95"] is None
    assert agg["hypothesis_results"]["H_U3b"] == "FAIL"


def _verify_archived_u_v2_dir(subdir: Path, ledger_name: str, prefix: str, runner_path: Path) -> None:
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
    _assert_runner_provenance(summary, runner_path)
    assert summary["disjoint_audit"]["disjoint_ok"] is True

    led_stat = StarbodyLedger(subdir / ledger_name).verify_chain()
    assert led_stat["chain_ok"] is True
    assert led_stat["num_entries"] >= 2

    rec = json.loads((subdir / f"{prefix}_measurement_receipt.json").read_text(encoding="utf-8"))
    pub = subdir / f"{prefix}_receipt_hybrid_pub.json"
    ver = verify_measurement_receipt(rec, public_key=pub, require_signature=True, strict_pqc=True)
    assert ver["verified"] is True
    assert set(ver["verified_algorithms"]) >= {"ed25519", "ml-dsa-87"}


def test_archived_study_u_v2_smoke_integrity() -> None:
    smoke_dir = STUDY_U_V2_RESULTS / "smoke_qwen05b"
    if not smoke_dir.exists():
        pytest.skip("Stage U-v2-0 RTX 3050 smoke results not generated yet.")
    _verify_archived_u_v2_dir(
        smoke_dir,
        "ledger_study_u_v2_smoke.json",
        "study_u_v2_qwen_qwen2.5-0.5b-instruct",
        STUDY_U_DIR / "run_study_u_v2.py",
    )


def test_archived_study_u_v2_a100_integrity() -> None:
    root_sums = STUDY_U_V2_RESULTS / "SHA256SUMS.txt"
    if not root_sums.exists():
        pytest.skip("A100 Study U-v2 results not archived yet.")
    raw = root_sums.read_bytes()
    assert b"\r\n" not in raw
    for line in raw.decode("utf-8").strip().splitlines():
        exp_hex, rel = line.split(None, 1)
        fp = STUDY_U_V2_RESULTS / rel.strip()
        assert fp.exists(), fp
        assert hashlib.sha256(fp.read_bytes()).hexdigest() == exp_hex

    runner_p = STUDY_U_DIR / "run_study_u_v2.py"
    model_dirs = (
        ("qwen7b", "ledger_study_u_v2_qwen7b.json", "study_u_v2_qwen_qwen2.5-7b-instruct"),
        ("llama8b", "ledger_study_u_v2_llama8b.json", "study_u_v2_meta-llama_llama-3.1-8b-instruct"),
        ("mistral7b", "ledger_study_u_v2_mistral7b.json", "study_u_v2_mistralai_mistral-7b-instruct-v0.3"),
    )
    for folder, led, pref in model_dirs:
        sub = STUDY_U_V2_RESULTS / folder
        if sub.exists():
            _verify_archived_u_v2_dir(sub, led, pref, runner_p)
