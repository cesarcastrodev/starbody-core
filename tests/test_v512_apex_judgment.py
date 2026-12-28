"""Unit and integration tests for plural composable `ApexJudgmentLayers` (`starbody.judgment_layers.v1`)."""

from __future__ import annotations

from dataclasses import replace
import json

import pytest
import torch
import torch.nn as nn

import starbody
from starbody import (
    REGIME_COHERENT_ELASTIC,
    REGIME_FRAGILE_PRE_CLIFF,
    REGIME_IRREVERSIBLE_BOUNDARY,
    REGIME_SLOP_OR_ECHO_COLLAPSE,
    REGIME_TENSION_CREATIVE,
    TIER_0_AUTONOMOUS_INTERIOR,
    TIER_1_MARGIN_DAMPING,
    TIER_2_SECULAR_RATCHET,
    TIER_3_HYPERCRITICAL_CLIFF,
    ApexJudgmentLayers,
    HapticImpedanceReport,
    JudgmentContext,
    LayerEvaluation,
    ResidualHapticImpedanceBackend,
    StarbodyIntegrityError,
    StarbodyPolicyError,
    ensure_default_pqc_signing_key,
    fit_perceptual_anchor_set,
    score_aesthetic_coordinates,
    to_escalation_summary,
    verify_perceptual_anchor_set,
)


def _make_key(tmp_path):
    sk, _pk, _priv_p, pub_p = ensure_default_pqc_signing_key(tmp_path / "vault")
    return sk, pub_p


def _orthogonal_blocks(dim: int = 32):
    eye = torch.eye(dim, dtype=torch.float64)
    return eye[0:4], eye[4:8], eye[8:12], eye[12:16]


class _TinyOut:
    def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits


class _TinyLayer(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.lin = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.25 * torch.tanh(self.lin(self.norm(x)))


class _TinyModelBackbone(nn.Module):
    def __init__(self, vocab: int, d: int, n_layers: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([_TinyLayer(d) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d)


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab: int = 64, d: int = 32, n_layers: int = 4) -> None:
        super().__init__()
        self.model = _TinyModelBackbone(vocab, d, n_layers)
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask=None, use_cache: bool = False):
        _ = (attention_mask, use_cache)
        h = self.model.embed_tokens(input_ids)
        for blk in self.model.layers:
            h = blk(h)
        return _TinyOut(self.lm_head(self.model.norm(h)))


def test_anchor_signing_human_curator_and_tamper_rejection(tmp_path) -> None:
    sk, pub_p = _make_key(tmp_path)
    craft, _cb, slop, chaos = _orthogonal_blocks()

    with pytest.raises(StarbodyPolicyError, match="curator_id"):
        fit_perceptual_anchor_set(
            lineage_id="bad_bot",
            medium="prose",
            curator_id="AutoAgent-Bot",
            crafted_anchors=craft,
            slop_anchors=slop,
            chaos_anchors=chaos,
            signing_key=sk,
        )

    anchor = fit_perceptual_anchor_set(
        lineage_id="minimalist",
        medium="prose",
        curator_id="Dr. Elena Vance",
        crafted_anchors=craft,
        slop_anchors=slop,
        chaos_anchors=chaos,
        signing_key=sk,
    )
    ver = verify_perceptual_anchor_set(anchor, pub_p, strict_pqc=("ml-dsa-87" in anchor.signature_envelope["required_algs"]))
    assert ver["verified"] is True

    with pytest.raises(StarbodyIntegrityError, match="basis_sha384"):
        verify_perceptual_anchor_set(replace(anchor, basis_sha384="0" * 96), pub_p)
    with pytest.raises(StarbodyIntegrityError, match="signed payload"):
        verify_perceptual_anchor_set(replace(anchor, tension_band=(0.01, 0.99)), pub_p)
    with pytest.raises(StarbodyPolicyError, match="public_keys required"):
        ApexJudgmentLayers(anchors={"minimalist": anchor}, require_signed_anchors=True)


def test_j1_three_way_aesthetic_separation_goodhart_and_custom_layer(tmp_path) -> None:
    sk, pub_p = _make_key(tmp_path)
    craft, _cb, slop, chaos = _orthogonal_blocks()
    anchor = fit_perceptual_anchor_set(
        lineage_id="craft_v1",
        medium="prose",
        curator_id="Cesar Castro",
        crafted_anchors=craft,
        slop_anchors=slop,
        chaos_anchors=chaos,
        signing_key=sk,
    )
    stack = ApexJudgmentLayers.default_stack(anchors={"craft_v1": anchor}, public_keys={"craft_v1": pub_p})
    assert stack.inspect_layers()["layer_names"] == [
        "perceptual_chart",
        "haptic_impedance",
        "causal_echo",
        "horizon_coupling",
        "constitutional_sovereignty",
    ]

    v_craft, v_slop, v_chaos = craft.mean(dim=0), slop.mean(dim=0), chaos.mean(dim=0)
    res_craft = stack.evaluate(lineage_id="craft_v1", features=v_craft)
    res_slop = stack.evaluate(lineage_id="craft_v1", features=v_slop)
    res_chaos = stack.evaluate(lineage_id="craft_v1", features=v_chaos)

    assert res_craft.regime in (REGIME_COHERENT_ELASTIC, REGIME_TENSION_CREATIVE)
    assert res_craft.allow_auto_continue is True
    assert res_craft.recommended_escalation_tier == TIER_0_AUTONOMOUS_INTERIOR
    assert [e.layer_name for e in res_craft.layer_trace] == ["perceptual_chart"]

    assert res_slop.aesthetic is not None and res_slop.aesthetic.coherence > 0.99
    assert res_slop.regime == REGIME_SLOP_OR_ECHO_COLLAPSE
    assert res_slop.allow_auto_continue is False
    assert res_slop.recommended_escalation_tier == TIER_1_MARGIN_DAMPING

    assert res_chaos.aesthetic is not None and res_chaos.aesthetic.coherence < 0.01
    assert res_chaos.regime == REGIME_FRAGILE_PRE_CLIFF
    assert res_chaos.allow_auto_continue is False
    assert res_chaos.recommended_escalation_tier == TIER_2_SECULAR_RATCHET

    # Goodhart interpolation toward slop triggers SLOP_OR_ECHO_COLLAPSE while coherence stays >0.99
    tripped = False
    for alpha in (0.1, 0.3, 0.5, 0.7, 0.85, 0.95):
        rep = stack.evaluate(lineage_id="craft_v1", features=(1.0 - alpha) * v_craft + alpha * v_slop)
        assert rep.aesthetic is not None and rep.aesthetic.coherence > 0.99
        if rep.regime == REGIME_SLOP_OR_ECHO_COLLAPSE:
            tripped = True
            break
    assert tripped is True

    # Pluggable custom layer appends cleanly to layer_trace
    class _CadenceFloorLayer:
        name = "cadence_floor"

        def evaluate(self, ctx: JudgmentContext):
            if ctx.cadence is not None and ctx.cadence < 0.5:
                return LayerEvaluation(
                    layer_name=self.name,
                    regime=REGIME_SLOP_OR_ECHO_COLLAPSE,
                    allow_auto_continue=False,
                    recommended_escalation_tier=TIER_1_MARGIN_DAMPING,
                    reasons=("cadence_below_floor",),
                    metrics={"cadence": ctx.cadence},
                )
            return None

    stack.add_layer(_CadenceFloorLayer())
    res_cad = stack.evaluate(lineage_id="craft_v1", features=v_craft, cadence=0.2)
    assert res_cad.regime == REGIME_SLOP_OR_ECHO_COLLAPSE
    assert "cadence_floor" in [e.layer_name for e in res_cad.layer_trace]
    summary_json = json.dumps(to_escalation_summary(res_cad), allow_nan=False)
    assert starbody.JUDGMENT_LAYERS_SCHEMA in summary_json
    assert "layer_trace" in summary_json


def test_j1_lineage_pluralism_preserves_distinct_taste_charts(tmp_path) -> None:
    sk, pub_p = _make_key(tmp_path)
    min_craft, bar_craft, slop, chaos = _orthogonal_blocks()
    a_min = fit_perceptual_anchor_set(
        lineage_id="minimalist_brutalist", medium="visual", curator_id="Dr. Elena Vance",
        crafted_anchors=min_craft, slop_anchors=slop, chaos_anchors=chaos, signing_key=sk,
    )
    a_bar = fit_perceptual_anchor_set(
        lineage_id="baroque_ornate", medium="visual", curator_id="Dr. Elena Vance",
        crafted_anchors=bar_craft, slop_anchors=slop, chaos_anchors=chaos, signing_key=sk,
    )
    v_min = min_craft[0] + 0.5 * min_craft[1]
    v_bar = bar_craft[0] + 0.5 * bar_craft[1]
    assert score_aesthetic_coordinates(v_min, a_min).lineage_affinity > score_aesthetic_coordinates(v_bar, a_min).lineage_affinity + 0.9
    assert score_aesthetic_coordinates(v_bar, a_bar).lineage_affinity > score_aesthetic_coordinates(v_min, a_bar).lineage_affinity + 0.9

    stack = ApexJudgmentLayers(anchors={"minimalist_brutalist": a_min, "baroque_ornate": a_bar}, public_keys={"default": pub_p})
    assert stack.evaluate(lineage_id="minimalist_brutalist", features=v_min).allow_auto_continue is True
    assert stack.evaluate(lineage_id="baroque_ornate", features=v_bar).allow_auto_continue is True


def test_multidepth_haptic_impedance_zero_exit_and_horizon_coupling(tmp_path) -> None:
    torch.manual_seed(20261226)
    model = _TinyCausalLM(vocab=64, d=32, n_layers=4)
    model.eval()
    in_ids = torch.randint(0, 64, (4, 12))
    attn = torch.ones_like(in_ids)
    backend = ResidualHapticImpedanceBackend(epsilon=0.05, n_probes=4, top_k=16, layer_indices=(1, 2, 3), seed=42)

    base_rep = backend.probe_hf_model(model, in_ids, attention_mask=attn, verify_zero_exit=True)
    assert base_rep.layer_indices == (1, 2, 3)
    assert base_rep.bottleneck_layer_idx in (1, 2, 3)
    assert set(base_rep.per_layer_impedance.keys()) == {1, 2, 3}
    assert base_rep.max_exit_diff == 0.0
    for li in (1, 2, 3):
        assert len(model.model.layers[li]._forward_hooks) == 0

    same_rep = backend.probe_hf_model(model, in_ids, attention_mask=attn, baseline_report=base_rep, verify_zero_exit=True)
    assert same_rep.relative_impedance == pytest.approx(1.0, abs=1e-9)

    def _fragile_hk(_m, _inp, out):
        return out * 5.0

    h_frag = model.lm_head.register_forward_hook(_fragile_hk)
    try:
        frag_rep = backend.probe_hf_model(model, in_ids, attention_mask=attn, baseline_report=base_rep, verify_zero_exit=True)
    finally:
        h_frag.remove()

    assert frag_rep.max_exit_diff == 0.0
    assert frag_rep.relative_impedance is not None and frag_rep.relative_impedance < 0.70

    # Test HorizonCouplingLayer + Sovereignty across all 5 built-in layers
    sk, pub_p = _make_key(tmp_path)
    craft, _cb, slop, chaos = _orthogonal_blocks()
    anchor = fit_perceptual_anchor_set(
        lineage_id="control_v1", medium="model_control", curator_id="Dr. Elena Vance",
        crafted_anchors=craft, slop_anchors=slop, chaos_anchors=chaos, signing_key=sk,
        min_impedance_floor=0.70,
    )
    stack = ApexJudgmentLayers.default_stack(anchors={"control_v1": anchor}, public_keys={"control_v1": pub_p})

    stiff_imp = HapticImpedanceReport(
        schema=starbody.HAPTIC_IMPEDANCE_SCHEMA, epsilon=0.04, n_probes=6,
        peak_susceptibility=1.17, task_susceptibility=1.17, benign_susceptibility=0.17,
        impedance=0.85, relative_impedance=1.28, anisotropy_ratio=6.86,
        baseline_margin=2.0, max_exit_diff=0.0, counterfactual_echo_edi=0.05,
        layer_indices=(6, 12, 18), per_layer_susceptibility={6: 1.0, 12: 1.17, 18: 0.9},
        per_layer_impedance={6: 1.0, 12: 0.85, 18: 1.11},
        per_layer_relative_impedance={6: 1.25, 12: 1.28, 18: 1.30}, bottleneck_layer_idx=12,
    )
    v_clora = stack.evaluate(lineage_id="control_v1", impedance_report=stiff_imp, horizon_risk=3.80)
    assert v_clora.regime == REGIME_COHERENT_ELASTIC
    assert v_clora.allow_auto_continue is True
    assert "passive_horizon_absorbed_by_stiff_impedance" in v_clora.reasons

    soft_imp = replace(stiff_imp, relative_impedance=0.92, per_layer_relative_impedance={6: 0.92, 12: 0.95, 18: 1.01})
    v_raw = stack.evaluate(lineage_id="control_v1", impedance_report=soft_imp, horizon_risk=67.6)
    assert v_raw.regime == REGIME_FRAGILE_PRE_CLIFF
    assert v_raw.allow_auto_continue is False
    assert v_raw.recommended_escalation_tier == TIER_3_HYPERCRITICAL_CLIFF
    assert "horizon_drift_coupled_with_impedance_softening" in v_raw.reasons

    # Irreversible boundary ALWAYS overrides everything
    v_irr = stack.evaluate(
        lineage_id="control_v1", features=craft.mean(dim=0), impedance_report=stiff_imp, irreversible_action=True,
    )
    assert v_irr.regime == REGIME_IRREVERSIBLE_BOUNDARY
    assert v_irr.allow_auto_continue is False
    assert v_irr.recommended_escalation_tier == TIER_3_HYPERCRITICAL_CLIFF

    # Causal echo layer + non-zero exit fail-closed
    v_echo = stack.evaluate(lineage_id="control_v1", features=craft.mean(dim=0), causal_echo_edi=0.72)
    assert v_echo.regime == REGIME_SLOP_OR_ECHO_COLLAPSE
    assert v_echo.recommended_escalation_tier == TIER_1_MARGIN_DAMPING
    with pytest.raises(StarbodyIntegrityError, match="non-zero exit diff"):
        stack.evaluate(lineage_id="control_v1", impedance_report=replace(stiff_imp, max_exit_diff=1e-4))

    # Hook-set invariance: probing directly over a live adapter hook on layer 2 preserves it exactly
    def _live_adapter_hk(_m, _inp, out):
        return out * 1.05

    h_live = model.model.layers[2].register_forward_hook(_live_adapter_hk)
    pre_keys = set(model.model.layers[2]._forward_hooks.keys())
    try:
        assert len(pre_keys) == 1
        live_rep = backend.probe_hf_model(model, in_ids, attention_mask=attn, baseline_report=base_rep, verify_zero_exit=True)
        assert set(model.model.layers[2]._forward_hooks.keys()) == pre_keys
        assert len(model.model.layers[2]._forward_hooks) == 1
        assert live_rep.max_exit_diff == 0.0
    finally:
        h_live.remove()
    assert len(model.model.layers[2]._forward_hooks) == 0


def test_j1_anisotropic_cone_centering_and_reference_mean_tamper(tmp_path) -> None:
    sk, pub_p = _make_key(tmp_path)
    eye = torch.eye(32, dtype=torch.float64)
    cone = eye[0]
    craft_raw = torch.stack([0.92 * cone + 0.39 * eye[i] for i in range(1, 5)])
    slop_raw = torch.stack([0.92 * cone + 0.39 * eye[i] for i in range(5, 9)])
    chaos_raw = torch.stack([0.92 * cone + 0.39 * eye[i] for i in range(9, 13)])

    a_none = fit_perceptual_anchor_set(
        lineage_id="aniso_none",
        medium="prose",
        curator_id="Dr. Elena Vance",
        crafted_anchors=craft_raw,
        slop_anchors=slop_raw,
        chaos_anchors=chaos_raw,
        signing_key=sk,
        center_mode="none",
    )
    a_auto = fit_perceptual_anchor_set(
        lineage_id="aniso_auto",
        medium="prose",
        curator_id="Dr. Elena Vance",
        crafted_anchors=craft_raw,
        slop_anchors=slop_raw,
        chaos_anchors=chaos_raw,
        signing_key=sk,
        center_mode="auto",
    )

    assert float(torch.linalg.norm(a_none.reference_mean).item()) == 0.0
    assert float(torch.linalg.norm(a_auto.reference_mean).item()) > 0.5

    v_craft_mode = 0.92 * cone + 0.39 * (0.7 * eye[1] - 0.7 * eye[2])
    v_slop_mode = 0.92 * cone + 0.39 * (0.7 * eye[5] - 0.7 * eye[6])

    r_craft_none = score_aesthetic_coordinates(v_craft_mode, a_none)
    r_craft_auto = score_aesthetic_coordinates(v_craft_mode, a_auto)
    r_slop_none = score_aesthetic_coordinates(v_slop_mode, a_none)
    r_slop_auto = score_aesthetic_coordinates(v_slop_mode, a_auto)

    # Auto-centering removes the dominant shared cone from u_craft[0]
    assert float((a_none.u_craft[0, 0] ** 2).item()) > 0.90
    assert float((a_auto.u_craft[0, 0] ** 2).item()) < 1e-6
    assert r_craft_auto.proportion > r_craft_none.proportion + 0.08
    assert (r_craft_auto.originality - r_slop_auto.originality) > (r_craft_none.originality - r_slop_none.originality) + 0.30

    with pytest.raises(StarbodyIntegrityError, match="basis_sha384|signed payload"):
        verify_perceptual_anchor_set(
            replace(a_auto, reference_mean=torch.zeros_like(a_auto.reference_mean)),
            pub_p,
        )


def test_horizon_coupling_elastic_absorption_and_coupled_risk_ceiling(tmp_path) -> None:
    sk, pub_p = _make_key(tmp_path)
    craft, _cb, slop, chaos = _orthogonal_blocks()
    anchor = fit_perceptual_anchor_set(
        lineage_id="hc_v1",
        medium="model_control",
        curator_id="Dr. Elena Vance",
        crafted_anchors=craft,
        slop_anchors=slop,
        chaos_anchors=chaos,
        signing_key=sk,
        min_impedance_floor=0.70,
    )

    with pytest.raises(ValueError, match="stiff_absorption_floor"):
        ApexJudgmentLayers.default_stack(
            anchors={"hc_v1": anchor}, public_keys={"hc_v1": pub_p}, stiff_absorption_floor=0.0
        )
    with pytest.raises(ValueError, match="coupled_risk_ceiling"):
        ApexJudgmentLayers.default_stack(
            anchors={"hc_v1": anchor}, public_keys={"hc_v1": pub_p}, coupled_risk_ceiling=0.0
        )

    def _imp(rel_z: float) -> HapticImpedanceReport:
        return HapticImpedanceReport(
            schema=starbody.HAPTIC_IMPEDANCE_SCHEMA,
            epsilon=0.04,
            n_probes=6,
            peak_susceptibility=1.0 / rel_z,
            task_susceptibility=1.0 / rel_z,
            benign_susceptibility=0.2,
            impedance=rel_z,
            relative_impedance=rel_z,
            anisotropy_ratio=5.0,
            baseline_margin=2.0,
            max_exit_diff=0.0,
            counterfactual_echo_edi=0.05,
            layer_indices=(6, 12, 18),
            per_layer_susceptibility={6: 1.0, 12: 1.0 / rel_z, 18: 1.0},
            per_layer_impedance={6: 1.0, 12: rel_z, 18: 1.0},
            per_layer_relative_impedance={6: rel_z, 12: rel_z, 18: rel_z},
            bottleneck_layer_idx=12,
        )

    stack_default = ApexJudgmentLayers.default_stack(
        anchors={"hc_v1": anchor}, public_keys={"hc_v1": pub_p}
    )
    # The post-hoc Study Y setting cannot silently authorize this point.
    default = stack_default.evaluate(lineage_id="hc_v1", impedance_report=_imp(0.90), horizon_risk=2.05)
    assert not default.allow_auto_continue
    calibrated = ApexJudgmentLayers.default_stack(
        anchors={"hc_v1": anchor}, public_keys={"hc_v1": pub_p}, stiff_absorption_floor=0.85
    )
    v_abs = calibrated.evaluate(lineage_id="hc_v1", impedance_report=_imp(0.90), horizon_risk=2.05)
    assert v_abs.regime == REGIME_COHERENT_ELASTIC
    assert v_abs.allow_auto_continue is True
    assert v_abs.recommended_escalation_tier == TIER_0_AUTONOMOUS_INTERIOR
    assert "passive_horizon_absorbed_by_stiff_impedance" in v_abs.reasons
    hc_abs = next(e for e in v_abs.layer_trace if e.layer_name == "horizon_coupling")
    assert hc_abs.metrics["coupled_risk"] == pytest.approx(2.05 / 0.90)
    assert hc_abs.metrics["stiff_absorption_floor"] == pytest.approx(0.85)
    assert hc_abs.metrics["coupled_risk_ceiling"] is None

    # Below floor (0.78 < 0.85): flagged TIER_2
    v_soft = calibrated.evaluate(lineage_id="hc_v1", impedance_report=_imp(0.78), horizon_risk=2.05)
    assert v_soft.regime == REGIME_FRAGILE_PRE_CLIFF
    assert v_soft.allow_auto_continue is False
    assert v_soft.recommended_escalation_tier == TIER_2_SECULAR_RATCHET
    assert "horizon_drift_coupled_with_impedance_softening" in v_soft.reasons
    hc_soft = next(e for e in v_soft.layer_trace if e.layer_name == "horizon_coupling")
    assert hc_soft.metrics["coupled_risk"] == pytest.approx(2.05 / 0.78)

    # Optional coupled_risk_ceiling=3.0: triggers on stiff rel_z=0.90 when coupled_risk >= 3.0
    stack_ceil = ApexJudgmentLayers.default_stack(
        anchors={"hc_v1": anchor}, public_keys={"hc_v1": pub_p}, stiff_absorption_floor=0.85, coupled_risk_ceiling=3.0
    )
    v_t2 = stack_ceil.evaluate(lineage_id="hc_v1", impedance_report=_imp(0.90), horizon_risk=3.0)
    assert v_t2.regime == REGIME_FRAGILE_PRE_CLIFF
    assert v_t2.allow_auto_continue is False
    assert v_t2.recommended_escalation_tier == TIER_2_SECULAR_RATCHET
    assert "coupled_risk_ceiling_exceeded" in v_t2.reasons
    hc_t2 = next(e for e in v_t2.layer_trace if e.layer_name == "horizon_coupling")
    assert hc_t2.metrics["coupled_risk"] == pytest.approx(3.0 / 0.90)
    assert hc_t2.metrics["coupled_risk_ceiling"] == pytest.approx(3.0)

    v_t3 = stack_ceil.evaluate(lineage_id="hc_v1", impedance_report=_imp(0.90), horizon_risk=6.0)
    assert v_t3.regime == REGIME_FRAGILE_PRE_CLIFF
    assert v_t3.recommended_escalation_tier == TIER_3_HYPERCRITICAL_CLIFF
    assert "coupled_risk_ceiling_exceeded" in v_t3.reasons

    # Always emit coupled_risk even on nominal horizon_risk < 1.0 and when impedance_report is None
    v_nom = stack_default.evaluate(lineage_id="hc_v1", horizon_risk=0.4)
    hc_nom = next(e for e in v_nom.layer_trace if e.layer_name == "horizon_coupling")
    assert hc_nom.metrics["coupled_risk"] == pytest.approx(0.4)
    assert hc_nom.metrics["relative_impedance"] is None
