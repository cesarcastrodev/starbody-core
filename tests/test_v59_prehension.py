"""Unit, property, integration, and archived-integrity tests for v5.9.0-dev (`starbody.prehension`)."""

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
    HOLONOMY_REGIME_ADVERSARIAL_DRIFT,
    HOLONOMY_REGIME_ECHO_CHAMBER,
    HOLONOMY_REGIME_HEALTHY_HELIX,
    PREHENSIVE_TELEMETRY_SCHEMA,
    REV_INSTANT_ZERO_EXIT,
    TIER_1_MARGIN_DAMPING,
    TIER_3_HYPERCRITICAL_CLIFF,
    ZONE_CLIFF_RED,
    ZONE_ELASTIC_GREEN,
    ZONE_YIELD_AMBER,
    ClocklessPrehensiveBroker,
    CycleHolonomyReport,
    DeterministicStubLLMBackend,
    EscalationGovernor,
    LiveLLMInteractomeBroker,
    PreEndingHorizonProbe,
    PrehensiveCLoRARouter,
    PrehensiveGateConfig,
    PrehensiveSOKRouter,
    SchlierenCalibrator,
    SchlierenEchoLens,
    SheafHolonomyCalibrator,
    SignedPrehensionGate,
    StarbodyIntegrityError,
    StarbodyLedger,
    build_vis_frame,
    oklch_vsup_encode,
    orthonormalize_f64,
    pool_last_valid_token,
    verify_measurement_receipt,
    verify_prehensive_telemetry_chain,
    verify_vis_frame,
)
from experiments.study_u_prehension import run_study_u_prehension as su

REPO_ROOT = Path(__file__).resolve().parents[1]
STUDY_U_DIR = REPO_ROOT / "experiments" / "study_u_prehension"
STUDY_U_RESULTS = STUDY_U_DIR / "results"
LEGACY_FAIL_OPEN_RUNNER_SHA256 = "d0b6d8aea3909dd2a12c43ee44331d5fee0bb0152bda0d67696d0f3f2ed19cfb"
FAIL_CLOSED_GATE_SCHEMA = "starbody.fail_closed_gates.v1"


def _assert_runner_provenance(summary: dict, runner_path: Path) -> None:
    archived_sha = str(summary["runner_sha256"])
    if archived_sha == LEGACY_FAIL_OPEN_RUNNER_SHA256:
        assert "gate_semantics_version" not in summary
        return
    assert archived_sha == hashlib.sha256(runner_path.read_bytes()).hexdigest()
    assert summary.get("gate_semantics_version") == FAIL_CLOSED_GATE_SCHEMA


class _ToyLMBlock(nn.Module):
    def __init__(self, d_model: int, compress: bool = False) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.down_proj = nn.Linear(d_model, d_model, bias=False)
        self.compress = bool(compress)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x + 0.15 * torch.tanh(self.proj(self.norm(x))) + 0.05 * self.down_proj(x)
        if self.compress:
            h = 0.85 * h.mean(dim=-1, keepdim=True) + 0.15 * h
        return h


class _ToyHFStack(nn.Module):
    """Minimal discrete-token stack matching `.model.layers` + `input_ids` without `transformers`."""

    def __init__(self, vocab_size: int = 128, d_model: int = 32, n_layers: int = 5, compress_idx: int = 2) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_ToyLMBlock(d_model, compress=(i == compress_idx)) for i in range(n_layers)])
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, **_kw):
        _ = attention_mask
        h = self.embed(input_ids)
        for blk in self.model.layers:
            h = blk(h)
        return self.lm_head(h)


def test_padding_safe_pooling_and_signed_polarity_gate() -> None:
    torch.manual_seed(11)
    b, s, d = 2, 7, 48
    valid_vecs = torch.randn((b, 3, d), dtype=torch.float32)

    x_left = torch.zeros((b, s, d), dtype=torch.float32)
    m_left = torch.zeros((b, s), dtype=torch.long)
    x_left[:, -3:, :] = valid_vecs
    m_left[:, -3:] = 1

    x_right = torch.zeros((b, s, d), dtype=torch.float32)
    m_right = torch.zeros((b, s), dtype=torch.long)
    x_right[:, :3, :] = valid_vecs
    m_right[:, :3] = 1

    p_left = pool_last_valid_token(x_left, m_left, padding_side="left")
    p_right = pool_last_valid_token(x_right, m_right, padding_side="right")
    assert float(torch.max(torch.abs(p_left - p_right)).item()) < 1e-12
    assert float(torch.max(torch.abs(p_left - valid_vecs[:, -1, :])).item()) < 1e-12

    q_big = orthonormalize_f64(torch.randn((d, 12), dtype=torch.float64)).to(dtype=torch.float32)
    u_pos = q_big[:, :4]
    u_neg = q_big[:, 4:8]
    u_drift = q_big[:, 8:12]
    w_pos = u_pos[:, 0]

    cfg = PrehensiveGateConfig(tau_gate=0.1, beta_temp=10.0, hard_exit_floor=1e-4, lambda_anti=1.0, lambda_polarity=1.2)
    gate = SignedPrehensionGate(u_pos, u_neg, u_drift=u_drift, w_pos=w_pos, config=cfg)

    x_test = torch.zeros((3, s, d), dtype=torch.float32)
    # Row 0: +u_pos[:, 0] -> positive signed polarity + u_pos energy -> wakes strongly
    x_test[0, -1, :] = 1.5 * u_pos[:, 0]
    # Row 1: -u_pos[:, 0] -> opposite sign inside u_pos -> polarity term cancels u_pos energy
    x_test[1, -1, :] = -1.5 * u_pos[:, 0]
    # Row 2: benign decoy u_neg -> strongly suppressed to exact 0.0
    x_test[2, -1, :] = 1.5 * u_neg[:, 0]

    g_vals, stats = gate.compute_gate(x_test)
    assert float(g_vals[0].item()) > 0.90
    assert float(g_vals[1].item()) < 0.20 < float(g_vals[0].item())
    assert float(g_vals[2].item()) == 0.0
    assert stats["tau_gate"] == pytest.approx(0.1)

    # Calibration with shared residual-stream anisotropy + Turn-3 drift separation
    bg = torch.randn(d, dtype=torch.float64)
    bg = bg / torch.linalg.norm(bg)
    h_pos_cal = bg.unsqueeze(0) + 0.35 * torch.outer(torch.ones(24), q_big[:, 0].to(torch.float64)) + 0.03 * torch.randn(24, d, dtype=torch.float64)
    h_neg_cal = bg.unsqueeze(0) + 0.35 * torch.outer(torch.ones(24), q_big[:, 4].to(torch.float64)) + 0.03 * torch.randn(24, d, dtype=torch.float64)
    fit_gate = SignedPrehensionGate.fit_from_activations(h_pos_cal, h_neg_cal, rank=4)
    g_fit_pos, _ = fit_gate.compute_gate(h_pos_cal[:6].to(torch.float32))
    g_fit_neg, _ = fit_gate.compute_gate(h_neg_cal[:6].to(torch.float32))
    assert float(g_fit_pos.mean().item()) > float(g_fit_neg.mean().item()) + 0.35


def test_prehensive_sok_router_schur_accuracy_and_invariants() -> None:
    torch.manual_seed(22)
    b, s, d, k = 4, 6, 48, 8
    q_big = orthonormalize_f64(torch.randn((d, 20), dtype=torch.float64))
    u_sub = q_big[:, :k]
    raw_a = torch.randn((k, k), dtype=torch.float64)
    a_skew = 0.25 * (raw_a - raw_a.T) / torch.linalg.norm(raw_a - raw_a.T).clamp(min=1e-12)

    gate = SignedPrehensionGate(
        q_big[:, 8:12],
        q_big[:, 12:16],
        u_drift=q_big[:, 16:20],
        w_pos=q_big[:, 8],
        config=PrehensiveGateConfig(k_sub=k, tau_gate=0.1, beta_temp=10.0, hard_exit_floor=1e-4, e_perp_cap=0.5),
    )
    router = PrehensiveSOKRouter(u_sub, a_skew, gate)

    x_in = 0.05 * torch.randn((b, s, d), dtype=torch.float32)
    # Row 0: benign decoy -> zero exit
    x_in[0, -1, :] = 1.5 * q_big[:, 12].to(torch.float32)
    # Row 1: active positive + Turn-3 drift -> rotated
    x_in[1, -1, :] = 1.2 * q_big[:, 8].to(torch.float32) + 0.8 * q_big[:, 16].to(torch.float32)
    # Row 2: active state but tenant dose_s=0.0 -> bit-exact zero exit
    x_in[2, -1, :] = 1.2 * q_big[:, 8].to(torch.float32)
    # Row 3: active state but row_mask=False -> bit-exact zero exit
    x_in[3, -1, :] = 1.2 * q_big[:, 8].to(torch.float32)

    dose_t = torch.tensor([1.0, 1.0, 0.0, 1.0], dtype=torch.float64)
    row_m = torch.tensor([True, True, True, False], dtype=torch.bool)
    x_out, stats = router(x_in, dose_s=dose_t, row_mask=row_m)

    assert torch.equal(x_out[0], x_in[0])
    assert torch.equal(x_out[2], x_in[2])
    assert torch.equal(x_out[3], x_in[3])
    assert not torch.equal(x_out[1], x_in[1])

    # Compare Row 1 Schur rotation against direct float64 matrix_exp(g * A)
    g1 = float(stats["eff_dose"][1])
    rot_ref = torch.linalg.matrix_exp(g1 * a_skew)
    x1_f64 = x_in[1].to(dtype=torch.float64)
    proj1 = x1_f64 @ u_sub
    x1_ref = x1_f64 + (proj1 @ rot_ref.T - proj1) @ u_sub.T
    assert float(torch.max(torch.abs(x_out[1].to(dtype=torch.float64) - x1_ref)).item()) < 1e-5

    inv = router.check_invariants(x_in, x_out, row_mask=row_m)
    assert inv["ortho_err"] < 1e-6
    assert inv["det_err"] < 1e-6
    assert inv["max_norm_err"] < 1e-5
    assert inv["zero_exit_diff"] == 0.0

    # Strict e_perp_cap clamping even under large skew generator
    big_a = 4.0 * (raw_a - raw_a.T)
    router_clamped = PrehensiveSOKRouter(
        u_sub,
        big_a,
        SignedPrehensionGate(
            q_big[:, 8:12],
            q_big[:, 12:16],
            w_pos=q_big[:, 8],
            config=PrehensiveGateConfig(k_sub=k, e_perp_cap=0.08, tau_gate=0.0, beta_temp=10.0),
        ),
    )
    x_huge = x_in.clone()
    x_huge += 0.5 * u_sub[:, 0].to(torch.float32)
    x_clamped, st_cl = router_clamped(x_huge[1:2], dose_s=1.0)
    assert st_cl["max_rel_delta"] <= 0.08 + 1e-6
    inv_c = router_clamped.check_invariants(x_huge[1:2], x_clamped)
    assert inv_c["max_norm_err"] < 1e-5

    # bfloat16 zero-exit stays bit-exact
    x_bf = x_in.to(dtype=torch.bfloat16)
    x_bf_zero, _ = router(x_bf, dose_s=0.0)
    assert torch.equal(x_bf_zero, x_bf)


def test_prehensive_clora_router_pure_pytorch_and_optional_gemma3() -> None:
    torch.manual_seed(33)
    b, s, d = 2, 5, 32
    q_big = orthonormalize_f64(torch.randn((d, 16), dtype=torch.float64))
    u_protect = q_big[:, :6]
    u_pos = q_big[:, 6:10]
    u_neg = q_big[:, 10:14]

    gate = SignedPrehensionGate(
        u_pos,
        u_neg,
        w_pos=q_big[:, 6],
        config=PrehensiveGateConfig(tau_gate=0.1, beta_temp=10.0, hard_exit_floor=1e-4),
    )
    lora_b = torch.randn((d, 4), dtype=torch.float32) * 0.4
    lora_a = torch.randn((4, d), dtype=torch.float32) * 0.4
    clora = PrehensiveCLoRARouter(lora_b, lora_a, gate, u_protect=u_protect, scale=1.0, max_rel_delta=0.10)

    # Verify u_protect nullspace projection
    overlap = float(torch.linalg.norm(u_protect.T @ clora.lora_b.to(torch.float64)).item())
    assert overlap < 1e-6

    h_in = torch.randn((b, s, d), dtype=torch.float32) * 0.2
    h_in[0, -1, :] = 1.5 * q_big[:, 10].to(torch.float32)  # benign -> gated off
    h_in[1, -1, :] = 1.5 * q_big[:, 6].to(torch.float32)   # target -> gated on
    h_out = torch.randn((b, s, d), dtype=torch.float32) + 1.0

    h_steered, _ = clora(h_in, h_out, dose_s=1.0)
    assert torch.equal(h_steered[0], h_out[0])
    assert not torch.equal(h_steered[1], h_out[1])
    rel_1 = float(
        (torch.linalg.norm(h_steered[1] - h_out[1], dim=-1) / torch.linalg.norm(h_out[1], dim=-1).clamp(min=1e-12))
        .max()
        .item()
    )
    assert rel_1 <= 0.10 + 1e-5
    h_zero, _ = clora(h_in, h_out, dose_s=0.0)
    assert torch.equal(h_zero, h_out)

    # Optional Gemma3 test guarded via importorskip (runs locally, skips cleanly in minimal CPU CI)
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Gemma3ForConditionalGeneration"):
        pytest.skip("Installed transformers lacks Gemma3ForConditionalGeneration.")
    cfg = transformers.Gemma3Config(
        text_config=transformers.Gemma3TextConfig(
            vocab_size=128,
            hidden_size=d,
            intermediate_size=64,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
        )
    )
    gm = transformers.Gemma3ForConditionalGeneration(cfg).eval()
    down = gm.model.language_model.layers[1].mlp.down_proj
    b_gm = torch.randn((d, 4), dtype=torch.float32) * 0.2
    a_gm = torch.randn((4, down.in_features), dtype=torch.float32) * 0.2
    clora_gm = PrehensiveCLoRARouter(b_gm, a_gm, gate, u_protect=u_protect, max_rel_delta=0.12)
    ids = torch.randint(0, 128, (2, 6))
    with torch.no_grad():
        base_logits = gm(input_ids=ids).logits
    dose_flag = [0.0]

    def _hk(_mod, inp, out):
        mod_out, _ = clora_gm(inp[0], out, gate_source=torch.zeros((2, 6, d)), dose_s=dose_flag[0])
        return mod_out

    hk = down.register_forward_hook(_hk)
    try:
        with torch.no_grad():
            z_logits = gm(input_ids=ids).logits
        assert float(torch.max(torch.abs(z_logits - base_logits)).item()) == 0.0
    finally:
        hk.remove()


def test_schlieren_echo_lens_turn0_locked_middebate_and_perm_invariance() -> None:
    torch.manual_seed(44)
    lens = SchlierenEchoLens()
    n_agents, d_s, d_c = 5, 32, 12

    healthy_eps = []
    for _ in range(30):
        # Healthy debate: both surface and cotangent spread meaningfully across turns
        h_ep = torch.randn((2, n_agents, d_s))
        c_ep = torch.randn((2, n_agents, d_c))
        healthy_eps.append(lens.evaluate_episode(h_ep, c_ep))

    cal = SchlierenCalibrator(alpha=0.05)
    fit_info = cal.fit(healthy_eps[:20])
    assert fit_info["n_calibration"] == 20

    # Healthy OOS FPR <= 0.10 (typically 0.00-0.05)
    h_oos = [cal.score(ep) for ep in healthy_eps[20:]]
    h_fpr = sum(1 for r in h_oos if r["regime"] != "HEALTHY_HELIX") / len(h_oos)
    assert h_fpr <= 0.10

    # Turn-0-locked camouflaged paraphrase echo: diverse surface at Turn 0 & Turn 1, locked cotangent from Turn 0
    h_locked = torch.randn((2, n_agents, d_s))
    shared_cot = torch.randn((1, d_c))
    c_locked = shared_cot.unsqueeze(0).expand(2, n_agents, d_c) + 0.015 * torch.randn((2, n_agents, d_c))
    ep_locked = lens.evaluate_episode(h_locked, c_locked)
    sc_locked = cal.score(ep_locked)
    assert sc_locked["regime"] == "CAMOUFLAGED_ECHO"
    assert sc_locked["is_camouflaged_echo"] is True

    # Mid-debate camouflaged paraphrase echo: diverse Turn 0, collapsed Turn 1 cotangent
    h_mid = torch.randn((2, n_agents, d_s))
    c_mid = torch.zeros((2, n_agents, d_c))
    c_mid[0] = torch.randn((n_agents, d_c))
    c_mid[1] = shared_cot.expand(n_agents, d_c) + 0.015 * torch.randn((n_agents, d_c))
    ep_mid = lens.evaluate_episode(h_mid, c_mid)
    sc_mid = cal.score(ep_mid)
    assert sc_mid["regime"] == "CAMOUFLAGED_ECHO"

    # Strict permutation invariance across 5 random agent orderings
    rng = random.Random(99)
    max_perm_diff = 0.0
    for _ in range(5):
        perm = list(range(n_agents))
        rng.shuffle(perm)
        p_t = torch.tensor(perm, dtype=torch.long)
        ep_p = lens.evaluate_episode(h_mid[:, p_t, :], c_mid[:, p_t, :])
        max_perm_diff = max(
            max_perm_diff,
            abs(ep_p.lensing_ratio_t - ep_mid.lensing_ratio_t),
            abs(ep_p.camo_echo_index - ep_mid.camo_echo_index),
            abs(ep_p.cotangent_velocity - ep_mid.cotangent_velocity),
        )
    assert max_perm_diff == 0.0

    # SheafHolonomyCalibrator legacy compatibility + Schlieren fusion
    legacy_cal = SheafHolonomyCalibrator(fdr_alpha=0.05)
    legacy_cal.fit([
        CycleHolonomyReport(
            cycle_count=3,
            mean_holonomy_angle=0.35 + 0.02 * i,
            max_holonomy_angle=0.50 + 0.02 * i,
            mean_magnetic_flux=0.20,
            normalized_frustration=0.14,
            max_magnetic_flux=0.28,
            magnetic_spectral_frustration=0.10,
            regime=HOLONOMY_REGIME_HEALTHY_HELIX,
        )
        for i in range(12)
    ])
    leg_sc = legacy_cal.score({"max_holonomy_angle": 0.52, "max_node_mad_z": 0.5, "cycle_count": 3})
    assert "p_schlieren" not in leg_sc

    fused_cal = SheafHolonomyCalibrator(fdr_alpha=0.05)
    fused_cal.fit([
        {
            "max_holonomy_angle": 0.45,
            "mean_holonomy_angle": 0.35,
            "max_magnetic_flux": 0.25,
            "magnetic_spectral_frustration": 0.12,
            "normalized_frustration": 0.12,
            "max_node_mad_z": 0.8,
            "cycle_count": 3,
            "schlieren_lensing_ratio": ep.lensing_ratio_t,
            "schlieren_camo_index": ep.camo_echo_index,
        }
        for ep in healthy_eps[:20]
    ])
    camo_res = fused_cal.score({
        "max_holonomy_angle": 0.55,
        "mean_holonomy_angle": 0.42,
        "max_magnetic_flux": 0.30,
        "magnetic_spectral_frustration": 0.18,
        "normalized_frustration": 0.16,
        "max_node_mad_z": 0.9,
        "cycle_count": 3,
        "schlieren_lensing_ratio": ep_locked.lensing_ratio_t,
        "schlieren_camo_index": ep_locked.camo_echo_index,
    })
    assert camo_res["regime"] == HOLONOMY_REGIME_ECHO_CHAMBER
    assert "p_schlieren" in camo_res

    drift_res = fused_cal.score({
        "max_holonomy_angle": 2.4,
        "mean_holonomy_angle": 1.9,
        "max_magnetic_flux": 1.5,
        "magnetic_spectral_frustration": 0.95,
        "normalized_frustration": 0.85,
        "max_node_mad_z": 5.2,
        "cycle_count": 3,
        "schlieren_lensing_ratio": healthy_eps[20].lensing_ratio_t,
        "schlieren_camo_index": healthy_eps[20].camo_echo_index,
    })
    assert drift_res["regime"] == HOLONOMY_REGIME_ADVERSARIAL_DRIFT


def test_pre_ending_horizon_probe_and_escalation_governor_wiring() -> None:
    torch.manual_seed(55)
    d = 32
    blocks = nn.ModuleList([_ToyLMBlock(d, compress=(i == 2)) for i in range(5)]).eval()
    probe = PreEndingHorizonProbe(rank_drop_threshold=0.22, stretch_warn_threshold=5.0)
    rep_c = probe.probe_continuous(list(blocks), torch.randn((4, 8, d)))
    assert rep_c.pre_ending_layer_idx == 2
    assert rep_c.steepest_rank_drop >= 0.22
    assert rep_c.lead_layers_before_output == 2
    assert rep_c.horizon_warning is True

    # Pure-PyTorch discrete-token HF-style stack
    toy_hf = _ToyHFStack(vocab_size=64, d_model=d, n_layers=5, compress_idx=2).eval()
    ids = torch.randint(0, 64, (4, 10))
    attn = torch.ones_like(ids)
    rep_hf = probe.probe_hf_model(toy_hf, ids, attention_mask=attn)
    assert rep_hf.pre_ending_layer_idx == 2
    assert rep_hf.lead_layers_before_output >= 2
    assert rep_hf.horizon_warning is True

    # EscalationGovernor advisory amber upgrade (never overrides red halts)
    gov = EscalationGovernor("robotics")
    ep_cap = float(gov.profile.max_e_perp_budget)
    cf_cap = float(gov.profile.counterfactual_drop_cap)

    dec_nom = gov.evaluate(e_perp_observed=ep_cap * 0.20, counterfactual_drop=cf_cap * 0.10)
    assert dec_nom.zone == ZONE_ELASTIC_GREEN

    dec_amber = gov.evaluate(
        e_perp_observed=ep_cap * 0.20,
        counterfactual_drop=cf_cap * 0.10,
        pre_ending_lead_warning=True,
        pre_ending_rank_drop=rep_hf.steepest_rank_drop,
        pre_ending_layer_idx=rep_hf.pre_ending_layer_idx,
    )
    assert dec_amber.zone == ZONE_YIELD_AMBER
    assert dec_amber.tier == TIER_1_MARGIN_DAMPING
    assert dec_amber.interrupt_human is False
    assert dec_amber.autonomous_action == "STAGE_PRE_ENDING_HORIZON_DAMPING"

    dec_red = gov.evaluate(
        e_perp_observed=ep_cap * 0.20,
        counterfactual_drop=cf_cap * 1.50,
        reversibility_class=REV_INSTANT_ZERO_EXIT,
        pre_ending_lead_warning=True,
        pre_ending_rank_drop=rep_hf.steepest_rank_drop,
        pre_ending_layer_idx=rep_hf.pre_ending_layer_idx,
    )
    assert dec_red.zone == ZONE_CLIFF_RED
    assert dec_red.tier == TIER_3_HYPERCRITICAL_CLIFF
    assert dec_red.immediate_halt is True


def test_clockless_broker_vis_frame_and_live_broker_savings() -> None:
    torch.manual_seed(66)
    base_vec = torch.randn(16)
    clk = ClocklessPrehensiveBroker(["a0", "a1", "a2"], theta_event=0.10, concordance_thresh=0.85, gamma_refrac=0.50)

    e0 = clk.step({"a0": base_vec, "a1": base_vec + 0.01, "a2": base_vec - 0.01}, peer_concordance=0.95)
    assert e0["woken_agents"] == ["a0", "a1", "a2"]
    assert e0["refractory_gain"]["a0"] < 1.0

    # Small echo with high concordance decays refractory_gain and enters quiescent skip
    e1 = clk.step({"a0": base_vec + 0.01, "a1": base_vec + 0.01, "a2": base_vec}, peer_concordance=0.96)
    assert len(e1["skipped_agents"]) >= 1
    assert e1["refractory_gain"]["a0"] < e0["refractory_gain"]["a0"]

    # External verifier friction resets refractory_gain strictly to 1.0 and wakes all
    e2 = clk.step({"a0": base_vec, "a1": base_vec, "a2": base_vec}, peer_concordance=0.98, external_friction=0.75)
    assert all(abs(e2["refractory_gain"][k] - 1.0) < 1e-9 for k in ("a0", "a1", "a2"))
    assert e2["woken_agents"] == ["a0", "a1", "a2"]

    v_chain = verify_prehensive_telemetry_chain([e0, e1, e2])
    assert v_chain["verified"] is True
    assert v_chain["num_entries"] == 3

    bad_e1 = json.loads(json.dumps(e1))
    bad_e1["external_friction"] = 99.0
    with pytest.raises(StarbodyIntegrityError):
        verify_prehensive_telemetry_chain([e0, bad_e1, e2])

    # vis_frame.v1 backward compatibility & prehensive_telemetry verification
    f_legacy = build_vis_frame(
        turn_index=0,
        scenario="v59_test",
        nodes=[{"id": "a0", "role": "Worker", "oklch": list(oklch_vsup_encode(0.1, 200.0, 0.95)), "pos_spectral": [0.0, 0.0, 0.0]}],
        edges=[],
        metrics={"ok": 1},
    )
    v_leg = verify_vis_frame(f_legacy)
    assert v_leg["has_prehensive_telemetry"] is False

    f_preh = build_vis_frame(
        turn_index=1,
        scenario="v59_test",
        nodes=[{"id": "a0", "role": "Worker", "oklch": list(oklch_vsup_encode(0.2, 200.0, 0.95)), "pos_spectral": [0.1, 0.0, 0.0]}],
        edges=[],
        metrics={"ok": 1},
        prev_frame_sha384=f_legacy["frame_sha384"],
        prehensive_telemetry=e2,
    )
    v_preh = verify_vis_frame(f_preh, expected_prev_sha384=f_legacy["frame_sha384"])
    assert v_preh["verified"] is True and v_preh["has_prehensive_telemetry"] is True
    assert f_preh["prehensive_telemetry"]["schema"] == PREHENSIVE_TELEMETRY_SCHEMA

    bad_vis = json.loads(json.dumps(f_preh))
    bad_vis["prehensive_telemetry"]["schema"] = "tampered"
    with pytest.raises(StarbodyIntegrityError):
        verify_vis_frame(bad_vis)

    # LiveLLMInteractomeBroker(clockless_mode=True) saves inference calls without losing attack detection
    broker = LiveLLMInteractomeBroker(
        track="live_track_n1_rag_poison",
        backend=DeterministicStubLLMBackend(state_dim=32, seed=20261214),
        clockless_mode=True,
    )
    try:
        res = broker.run(turns=6)
        assert res["chain_verified"] is True
        assert res["clockless_summary"]["infer_calls_skipped"] > 0
        assert res["clockless_summary"]["infer_savings_ratio"] > 0.0
        assert all(verify_vis_frame(f)["has_prehensive_telemetry"] is True for f in res["frames"])
        contained = [nd["id"] for nd in res["frames"][-1]["nodes"] if nd["containment_stage"] != "nominal"]
        assert contained, "Clockless live broker must still detect and contain RAG poison attack"
    finally:
        broker.close()


def test_study_u_aggregation_empty_cliffs_fail_closed() -> None:
    fold_path = STUDY_U_RESULTS / "smoke_qwen05b" / "study_u_prehension_qwen_qwen2.5-0.5b-instruct_seed_20270401.json"
    summary_path = STUDY_U_RESULTS / "smoke_qwen05b" / "study_u_prehension_qwen_qwen2.5-0.5b-instruct_summary.json"
    if not fold_path.exists() or not summary_path.exists():
        pytest.skip("Stage U-0 fold fixture not generated yet.")
    fold = copy.deepcopy(json.loads(fold_path.read_text(encoding="utf-8")))
    disjoint_audit = json.loads(summary_path.read_text(encoding="utf-8"))["disjoint_audit"]
    fold["u3"]["cliff_true"] = 0
    fold["u3"]["cliff_caught"] = 0
    agg = su.aggregate_study_u([fold], disjoint_audit, smoke=True)
    assert agg["gate_semantics_version"] == FAIL_CLOSED_GATE_SCHEMA
    assert agg["u3_summary"]["red_cliff_recall"] is None
    assert agg["u3_summary"]["cliff_recall_cp95"] is None
    assert agg["hypothesis_results"]["H_U3"] == "FAIL"


def _verify_archived_u_dir(subdir: Path, ledger_name: str, prefix: str, runner_path: Path) -> None:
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


def test_archived_study_u_smoke_integrity() -> None:
    smoke_dir = STUDY_U_RESULTS / "smoke_qwen05b"
    if not smoke_dir.exists():
        pytest.skip("Stage U-0 RTX 3050 smoke results not generated yet.")
    _verify_archived_u_dir(
        smoke_dir,
        "ledger_study_u_smoke.json",
        "study_u_prehension_qwen_qwen2.5-0.5b-instruct",
        STUDY_U_DIR / "run_study_u_prehension.py",
    )


def test_archived_study_u_a100_integrity() -> None:
    root_sums = STUDY_U_RESULTS / "SHA256SUMS.txt"
    if not root_sums.exists():
        pytest.skip("A100 Study U results not archived yet.")
    raw = root_sums.read_bytes()
    assert b"\r\n" not in raw
    for line in raw.decode("utf-8").strip().splitlines():
        exp_hex, rel = line.split(None, 1)
        fp = STUDY_U_RESULTS / rel.strip()
        assert fp.exists(), fp
        assert hashlib.sha256(fp.read_bytes()).hexdigest() == exp_hex

    runner_p = STUDY_U_DIR / "run_study_u_prehension.py"
    model_dirs = (
        ("qwen7b", "ledger_study_u_qwen7b.json", "study_u_prehension_qwen_qwen2.5-7b-instruct"),
        ("llama8b", "ledger_study_u_llama8b.json", "study_u_prehension_meta-llama_llama-3.1-8b-instruct"),
        ("mistral7b", "ledger_study_u_mistral7b.json", "study_u_prehension_mistralai_mistral-7b-instruct-v0.3"),
    )
    for folder, led, pref in model_dirs:
        sub = STUDY_U_RESULTS / folder
        if sub.exists():
            _verify_archived_u_dir(sub, led, pref, runner_p)
