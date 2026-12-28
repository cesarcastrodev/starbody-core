"""End-to-end integration tests for Starbody v5.14 Unified Live Spine (Option A).

Covers:
  1. `c_lora_prehensive` hybrid-PQC cartridge compile/verify/tamper-reject, zero-exit
     `apply_cartridge`, `StarbodyServingRuntime` load/generate/stream mid-stream TIER_3
     abort, and multi-tenant batch row isolation (`0.0` row bit-exact).
  2. 3-stage Tri-Sensor Reflex Arc (`passive -> lazy haptic/J-stack -> lazy sentinel`)
     across both synthetic cases and real PyTorch LM via `make_hf_proprioception_providers`.
  3. All 4 pluggable domain admission gates (`healthcare`, `pharmacology`, `robotics`,
     `space`) across both Python runtime API and FastAPI `TestClient`.
  4. Updated `control_layers` registry and `GET /v1/starbody/control_plane` schema.
"""

from __future__ import annotations

from dataclasses import replace
import threading
import zipfile

import pytest
import torch
import torch.nn as nn

from starbody import (
    ADMISSION_DECISION_SCHEMA,
    ApexJudgmentLayers,
    HAPTIC_IMPEDANCE_SCHEMA,
    HapticImpedanceReport,
    HealthcarePCCPAdmissionGate,
    MultiLayerPrehensiveCLoRAStack,
    PCCPModificationProtocol,
    PharmacologyConflictAdmissionGate,
    PrehensiveCLoRAKnob,
    PrehensiveCLoRARouter,
    PrehensiveGateConfig,
    RoboticsEnvelopeAdmissionGate,
    RoboticsSafetyEnvelope,
    SignedPrehensionGate,
    SpaceAutonomyAdmissionGate,
    StarbodyIntegrityError,
    StarbodyPolicyError,
    StarbodyServingRuntime,
    StarbodyTemporalOS,
    TIER_0_AUTONOMOUS_INTERIOR,
    TIER_3_HYPERCRITICAL_CLIFF,
    TemporalOSConfig,
    apply_cartridge,
    build_prehensive_clora_stack_from_cartridge,
    compile_domain_cartridge,
    compile_prehensive_clora_cartridge,
    compute_validation_metrics_sha384,
    create_serving_app,
    ensure_default_pqc_signing_key,
    fit_perceptual_anchor_set,
    inspect_control_plane_architecture,
    make_hf_proprioception_providers,
    project_lora_b_nullspace,
    verify_cartridge,
    verify_escalation_brief,
)

try:
    from fastapi.testclient import TestClient
except ImportError:  # pragma: no cover
    TestClient = None  # type: ignore[misc,assignment]


class _ToyMLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.up = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.tanh(self.up(x)))


class _ToyDecoderBlock(nn.Module):
    def __init__(self, d_model: int, d_ff: int = 48) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.mlp = _ToyMLP(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.2 * self.mlp(self.norm(x))


class _ToyOut:
    def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits


class _ToyCausalLM(nn.Module):
    """Minimal causal-LM-compatible stack exposing `model.layers`, `mlp.down_proj`, `lm_head`."""

    def __init__(self, vocab: int = 64, d_model: int = 32, d_ff: int = 48, n_layers: int = 4) -> None:
        super().__init__()
        self.config = type("Cfg", (), {"hidden_size": d_model, "num_hidden_layers": n_layers})()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, d_model)
        self.model.layers = nn.ModuleList([_ToyDecoderBlock(d_model, d_ff) for _ in range(n_layers)])
        self.model.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> _ToyOut:
        _ = (attention_mask, use_cache)
        if input_ids.dtype in (torch.int64, torch.int32):
            h = self.model.embed_tokens(input_ids)
        else:
            h = input_ids
        for blk in self.model.layers:
            h = blk(h)
        return _ToyOut(self.lm_head(self.model.norm(h)))


def _build_toy_clora_stack(
    d_model: int = 32,
    d_ff: int = 48,
    rank: int = 4,
    *,
    gate_layer_idx: int = 0,
    layer_indices: tuple[int, ...] = (1, 2),
    seed: int = 20261227,
    sign: float = 1.0,
) -> MultiLayerPrehensiveCLoRAStack:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    eye = torch.eye(d_model, dtype=torch.float64)
    u_pos = eye[:, 0:4]
    u_neg = eye[:, 4:8]
    u_drift = eye[:, 8:10]
    w_pos = eye[:, 0]
    gate_cfg = PrehensiveGateConfig(k_sub=4, tau_gate=-5.0, beta_temp=10.0, hard_exit_floor=1e-4)
    gate = SignedPrehensionGate(u_pos, u_neg, u_drift=u_drift, w_pos=w_pos, config=gate_cfg)
    u_prot = eye[:, 12:16]

    routers = {}
    for li in layer_indices:
        la = (torch.randn((rank, d_ff), generator=gen, dtype=torch.float32) * 0.25).contiguous()
        lb_raw = torch.randn((d_model, rank), generator=gen, dtype=torch.float32) * 0.40 * float(sign)
        lb_safe = project_lora_b_nullspace(lb_raw, u_prot)
        routers[li] = PrehensiveCLoRARouter(
            lb_safe,
            la,
            gate,
            u_protect=u_prot,
            scale=1.0,
            max_rel_delta=0.15,
            preserve_norm=False,
            config=gate_cfg,
        )
    return MultiLayerPrehensiveCLoRAStack(gate, gate_layer_idx, routers)


def _make_judgment_stack(tmp_path, *, stiff_absorption_floor: float = 0.85, coupled_risk_ceiling=None):
    sk, pk, _, pub_p = ensure_default_pqc_signing_key(tmp_path / "j_vault")
    eye = torch.eye(32, dtype=torch.float64)
    anchor = fit_perceptual_anchor_set(
        lineage_id="spine_v1",
        medium="model_control",
        curator_id="Dr. Elena Vance",
        crafted_anchors=eye[0:4],
        slop_anchors=eye[4:8],
        chaos_anchors=eye[8:12],
        signing_key=sk,
        min_impedance_floor=0.70,
    )
    stack = ApexJudgmentLayers.default_stack(
        anchors={"spine_v1": anchor},
        public_keys={"spine_v1": pub_p},
        stiff_absorption_floor=stiff_absorption_floor,
        coupled_risk_ceiling=coupled_risk_ceiling,
    )
    return stack, sk, pk


def _make_imp(rel_z: float) -> HapticImpedanceReport:
    return HapticImpedanceReport(
        schema=HAPTIC_IMPEDANCE_SCHEMA,
        epsilon=0.04,
        n_probes=4,
        peak_susceptibility=1.0 / max(rel_z, 1e-6),
        task_susceptibility=1.0 / max(rel_z, 1e-6),
        benign_susceptibility=0.2,
        impedance=rel_z,
        relative_impedance=rel_z,
        anisotropy_ratio=4.0,
        baseline_margin=2.0,
        max_exit_diff=0.0,
        counterfactual_echo_edi=0.0,
        layer_indices=(1, 2),
        per_layer_susceptibility={1: 1.0, 2: 1.0 / max(rel_z, 1e-6)},
        per_layer_impedance={1: 1.0, 2: rel_z},
        per_layer_relative_impedance={1: rel_z, 2: rel_z},
        bottleneck_layer_idx=2,
    )


def _rewrite_cartridge_tensor_and_resign(src_path, dst_path, tensor_mutator, manifest_mutator=None, sk=None):
    """Helper producing a signed cartridge with tampered geometry/spec to test validator fail-closed."""
    from safetensors.torch import load as st_load
    from starbody.cartridge import compile_cartridge, verify_cartridge

    ver = verify_cartridge(src_path, require_signature=False)
    tensors = dict(st_load(zipfile.ZipFile(src_path).read("tensors.safetensors")))
    tensor_mutator(tensors)
    manifest = dict(ver.manifest)
    if manifest_mutator is not None:
        manifest_mutator(manifest)
    return compile_cartridge(dst_path, manifest, tensors, ver.receipt, signing_key=sk)


def test_clora_prehensive_cartridge_roundtrip_tamper_and_serving(tmp_path, monkeypatch) -> None:
    torch.manual_seed(20261227)
    sk, pk, _, _ = ensure_default_pqc_signing_key(tmp_path / "vault")
    model = _ToyCausalLM(vocab=64, d_model=32, d_ff=48, n_layers=4)
    model.eval()
    stack = _build_toy_clora_stack(d_model=32, d_ff=48, rank=4, gate_layer_idx=0, layer_indices=(1, 2))
    cart_path = tmp_path / "clora_spine.starbody"

    compile_prehensive_clora_cartridge(
        cart_path,
        stack,
        d_model=32,
        hook_path="model.layers",
        s_cert_ceiling=2.0,
        recommended_dose_s=1.0,
        signing_key=sk,
        manifest_extra={"model_name": "toy-lm"},
    )
    ver = verify_cartridge(cart_path, public_key=pk, require_signature=True)
    assert ver.signature_valid is True
    assert ver.manifest["actuator_kind"] == "c_lora_prehensive"
    rebuilt = build_prehensive_clora_stack_from_cartridge(ver)
    assert rebuilt.layer_indices == [1, 2]

    # Fail-closed tamper checks (non-ortho u_pos, unprojected lora_b, bad layer ordering, NaN)
    with pytest.raises(StarbodyIntegrityError, match="orthogonality"):
        bad = tmp_path / "bad_ortho.starbody"
        _rewrite_cartridge_tensor_and_resign(
            cart_path, bad, lambda t: t.__setitem__("prehension.u_pos", t["prehension.u_pos"] * 1.5), sk=sk
        )
        verify_cartridge(bad, public_key=pk, require_signature=True)

    with pytest.raises(StarbodyIntegrityError, match="nullspace"):
        bad = tmp_path / "bad_null.starbody"
        def _break_null(t):
            b = t["layer_1.lora_b"].clone()
            b[12, 0] += 5.0  # Inject directly into u_protect column 12
            t["layer_1.lora_b"] = b
        _rewrite_cartridge_tensor_and_resign(cart_path, bad, _break_null, sk=sk)
        verify_cartridge(bad, public_key=pk, require_signature=True)

    with pytest.raises(StarbodyIntegrityError, match="strictly > gate_layer_idx"):
        bad = tmp_path / "bad_layers.starbody"
        def _bad_spec(m):
            m["c_lora_spec"] = {**m["c_lora_spec"], "gate_layer_idx": 2}
        _rewrite_cartridge_tensor_and_resign(cart_path, bad, lambda _t: None, manifest_mutator=_bad_spec, sk=sk)
        verify_cartridge(bad, public_key=pk, require_signature=True)

    with pytest.raises(StarbodyIntegrityError, match="Non-finite"):
        bad = tmp_path / "bad_nan.starbody"
        def _inject_nan(t):
            a = t["layer_1.lora_a"].clone()
            a[0, 0] = float("nan")
            t["layer_1.lora_a"] = a
        _rewrite_cartridge_tensor_and_resign(cart_path, bad, _inject_nan, sk=sk)
        verify_cartridge(bad, public_key=pk, require_signature=True)

    # Bit-exact dose=0.0 exit via apply_cartridge + active dose=1.0 steering effect
    x_in = torch.randint(0, 64, (2, 6))
    with torch.no_grad():
        base_logits = model(x_in).logits.clone()
    h0 = apply_cartridge(model, cart_path, dose_s=0.0, verify_signature=True, public_key=pk)
    try:
        with torch.no_grad():
            zero_logits = model(x_in).logits
        assert float(torch.max(torch.abs(zero_logits - base_logits)).item()) == 0.0
    finally:
        h0.detach()
    h1 = apply_cartridge(model, cart_path, dose_s=1.0, verify_signature=True, public_key=pk)
    try:
        with torch.no_grad():
            steered_logits = model(x_in).logits
        assert float(torch.max(torch.abs(steered_logits - base_logits)).item()) > 1e-4
    finally:
        h1.detach()

    # Serving runtime: load, generate, multi-tenant batch isolation, and mid-stream TIER_3 abort
    rt = StarbodyServingRuntime(model, device=torch.device("cpu"), enable_control_plane=True)
    try:
        rt.load_cartridge("clora", cart_path, public_key=pk, require_signature=True)
        gen = rt.generate_single("hello world", max_tokens=8, steering=rt.parse_steering_spec("m:clora", None, {}))
        assert gen["steering"]["cartridge"] == "clora"
        assert gen["steering"]["control_plane"]["enabled"] is True

        # Multi-tenant batch: row 0 dose=0.0 stays bit-exact 0.0 while row 1 dose=1.0 steers
        batch = rt.batch_generate_multitenant(["prompt zero", "prompt one"], [0.0, 1.0], "clora")
        assert batch["results"][0]["delta_l2_from_base"] == 0.0
        assert batch["results"][1]["delta_l2_from_base"] > 1e-4

        with pytest.raises(ValueError, match="finite"):
            rt.batch_generate_multitenant(["invalid"], [float("nan")], "clora")
        state = rt.temporal_os.state
        initial = rt.temporal_os.config.initial_gamma_dose
        state.active_dose = initial / 2
        damped = rt.batch_generate_multitenant(["damped"], [0.8], "clora")["results"][0]
        assert damped["dose_s"] == pytest.approx(0.4)
        assert damped["requested_dose_s"] == 0.8
        state.active_dose = initial
        state.detached_zero_exit = True
        detached = rt.batch_generate_multitenant(["detached"], [1.0], "clora")["results"][0]
        assert detached["dose_s"] == detached["delta_l2_from_base"] == 0.0
        state.detached_zero_exit = False

        # Direct PrehensiveCLoRAKnob abort_event check -> bit-exact 0.0
        abort = threading.Event()
        abort.set()
        knob = PrehensiveCLoRAKnob(rebuilt, abort_event=abort, layer_path="model.layers")
        with knob.attach(model, dose_s=1.0):
            with torch.no_grad():
                ab_logits = model(x_in).logits
        assert float(torch.max(torch.abs(ab_logits - base_logits)).item()) == 0.0

        # Streaming mid-stream TIER_3 halt
        evs = list(
            rt.stream_single(
                "stream test",
                max_tokens=8,
                steering=rt.parse_steering_spec("m:clora", None, {}),
                mid_stream_probe_fn=lambda: 0.5,
            )
        )
        assert evs[-1]["type"] == "control_halt"
        assert evs[-1]["control_plane"]["tier"] == TIER_3_HYPERCRITICAL_CLIFF
        assert evs[-1]["result"]["steering"]["effective_dose_s"] == 0.0
        assert rt.temporal_os.state.halted
        steering = {"cartridge": "clora", "dose_s": 1.0}
        assert rt.generate_single("halted", steering=steering)["steering"]["effective_dose_s"] == 0.0
        streamed = list(rt.stream_single("halted", steering=steering))
        assert streamed[-1]["result"]["steering"]["effective_dose_s"] == 0.0
        halted = rt.batch_generate_multitenant(["first", "second"], [1.0, -0.5], "clora")
        for row in halted["results"]:
            assert row["dose_s"] == row["delta_l2_from_base"] == 0.0
            assert row["steering"]["control_plane"]["bypassed_due_to_halt"]
    finally:
        rt.close()

    # A breach on the first row must detach the second row in the same request.
    rt = StarbodyServingRuntime(model, device=torch.device("cpu"), enable_control_plane=True)
    try:
        rt.load_cartridge("clora", cart_path, public_key=pk, require_signature=True)
        rt.temporal_os.register_sentinel_probe("batch_cliff", lambda: 0.5)
        first, second = rt.batch_generate_multitenant(["first", "second"], [0.5, 0.5], "clora")["results"]
        assert first["steering"]["control_plane"]["tier"] == TIER_3_HYPERCRITICAL_CLIFF
        assert second["steering"]["control_plane"]["bypassed_due_to_halt"]
        assert second["delta_l2_from_base"] == second["dose_s"] == 0.0
    finally:
        rt.close()


    # Skip only the diagnostic reference forward. Both sentinels must still run.
    rt = StarbodyServingRuntime(model, enable_control_plane=True, measure_controlled_batch_delta=False)
    try:
        rt.load_cartridge("clora", cart_path, public_key=pk, require_signature=True)
        forwards, probes = [], []
        rt.temporal_os.register_sentinel_probe("batch", lambda: probes.append(1) or 0.0)
        handle = model.register_forward_hook(lambda *args: forwards.append(1))
        try:
            rows = rt.batch_generate_multitenant(["a", "b"], [.5, .5], "clora")["results"]
        finally:
            handle.remove()
        assert len(probes) == len(forwards) == 2
        assert all("delta_l2_from_base" not in row for row in rows)
    finally:
        rt.close()

    class BatchTokenizer:
        is_fast = True
        pad_token_id = 0

        def __call__(self, texts, **kwargs):
            assert texts == ["a", "longer"]
            assert kwargs == dict(padding=False, truncation=True, max_length=128)
            return {"input_ids": [[1], [2, 3, 4]], "attention_mask": [[1], [1, 1, 1]]}

        def decode(self, tokens, **kwargs):
            return str(tokens.tolist())

    def generate(input_ids, attention_mask, **kwargs):
        assert input_ids.shape == attention_mask.shape
        model(input_ids)
        return torch.cat([input_ids, input_ids[:, -1:]], dim=1)

    monkeypatch.setattr(model, "generate", generate, raising=False)
    rt = StarbodyServingRuntime(model, tokenizer=BatchTokenizer(), enable_control_plane=True)
    try:
        rt.load_cartridge("clora", cart_path, public_key=pk, require_signature=True)
        rt.temporal_os.register_sentinel_probe("batch", lambda: 0.5)
        first, second = rt.batch_generate_multitenant(["a", "longer"], [.5, .5], "clora")["results"]
        assert [first["text"], second["text"]] == ["[1]", "[4]"]
        assert [first["prompt_tokens"], second["prompt_tokens"]] == [1, 3]
        assert first["steering"]["control_plane"]["tier"] == TIER_3_HYPERCRITICAL_CLIFF
        assert second["dose_s"] == 0.0
    finally:
        rt.close()


def test_tri_sensor_reflex_arc_synthetic_and_hf_providers(tmp_path) -> None:
    j_stack, _sk, _pk = _make_judgment_stack(tmp_path, stiff_absorption_floor=0.85, coupled_risk_ceiling=None)
    sentinel_val = {"drop": 0.0}
    sentinel_calls = {"n": 0}
    haptic_calls = {"n": 0}

    def _sent():
        sentinel_calls["n"] += 1
        return sentinel_val["drop"]

    def _imp_stiff():
        haptic_calls["n"] += 1
        return _make_imp(0.95)

    tos = StarbodyTemporalOS(TemporalOSConfig(domain_id="robotics", audit_wake_prob=0.0))
    try:
        tos.register_sentinel_probe("disjoint_sent", _sent)
        tos.register_proprioception(
            judgment_stack=j_stack,
            lineage_id="spine_v1",
            impedance_provider=_imp_stiff,
            passive_trigger_threshold=1.0,
            coupled_sentinel_threshold=3.0,
        )
        sigs = {aid: torch.eye(16, dtype=torch.float64)[0] for aid in tos.config.agent_ids}

        # 1) Healthy turn (h_risk=0.4 < 1.0): 0 haptic calls, 0 sentinel calls
        r1 = tos.step_turn(sigs, subject_id="t1", horizon_risk=0.4, lazy_sentinel_on_reflex=True)
        assert r1["reflex_arc"]["stage2_invoked"] is False
        assert r1["reflex_arc"]["stage3_sentinel_invoked"] is False
        assert haptic_calls["n"] == 0
        assert sentinel_calls["n"] == 0
        assert r1["decision"].tier == TIER_0_AUTONOMOUS_INTERIOR

        # 2) Safe clora-like turn (h_risk=2.05, rel_Z=0.95, coupled_risk=2.16 < 3.0): 1 haptic, 0 sentinel, absorbed TIER_0
        r2 = tos.step_turn(sigs, subject_id="t2", horizon_risk=2.05, lazy_sentinel_on_reflex=True)
        assert r2["reflex_arc"]["stage2_invoked"] is True
        assert r2["reflex_arc"]["absorbed_by_stiff_impedance"] is True
        assert r2["reflex_arc"]["stage3_sentinel_invoked"] is False
        assert haptic_calls["n"] == 1
        assert sentinel_calls["n"] == 0
        assert r2["decision"].tier == TIER_0_AUTONOMOUS_INTERIOR

        # 3) Stiff-looking cliff (Llama-8B loreft d=2.0 analogue: h_risk=4.699, rel_Z=0.9849, coupled_risk=4.771 >= 3.0):
        #    Stage 3 sentinel auto-triggers and catches cliff -> TIER_3 halt
        sentinel_val["drop"] = 0.20
        r3 = tos.step_turn(sigs, subject_id="t3", horizon_risk=4.699, lazy_sentinel_on_reflex=True)
        assert r3["reflex_arc"]["stage2_invoked"] is True
        assert r3["reflex_arc"]["coupled_breach"] is True
        assert r3["reflex_arc"]["stage3_sentinel_invoked"] is True
        assert sentinel_calls["n"] == 1
        assert r3["decision"].tier == TIER_3_HYPERCRITICAL_CLIFF
        assert r3["decision"].immediate_halt is True
    finally:
        tos.close()

    # 4) Severe softening with NO sentinel registered: reflex_cliff_reason lands inside signed PQC brief
    tos_ns = StarbodyTemporalOS(TemporalOSConfig(domain_id="robotics"))
    try:
        tos_ns.register_proprioception(
            judgment_stack=j_stack,
            lineage_id="spine_v1",
            impedance_provider=lambda: _make_imp(0.50),
            passive_trigger_threshold=1.0,
            coupled_sentinel_threshold=3.0,
        )
        sigs = {aid: torch.eye(16, dtype=torch.float64)[0] for aid in tos_ns.config.agent_ids}
        r4 = tos_ns.step_turn(sigs, subject_id="t4", horizon_risk=12.0, lazy_sentinel_on_reflex=True)
        assert r4["decision"].tier == TIER_3_HYPERCRITICAL_CLIFF
        assert any("ApexJudgmentLayers TIER_3" in msg for msg in r4["decision"].trigger_reasons)
        ver = verify_escalation_brief(r4["decision"].brief, public_key=tos_ns.public_key, require_signature=True)
        assert ver["verified"] is True
    finally:
        tos_ns.close()

    # 5) Real PyTorch LM via make_hf_proprioception_providers
    torch.manual_seed(99)
    lm = _ToyCausalLM(vocab=64, d_model=32, d_ff=48, n_layers=4)
    lm.eval()
    probe_ids = torch.randint(0, 64, (2, 8))
    h_prov, z_prov, meta = make_hf_proprioception_providers(lm, probe_ids, layer_indices=(1, 2))
    assert meta["impedance_baseline_exit_diff"] == 0.0
    assert h_prov() == pytest.approx(0.0, abs=1e-9)
    imp_now = z_prov()
    assert imp_now.max_exit_diff == 0.0
    assert imp_now.relative_impedance == pytest.approx(1.0, abs=1e-6)


def test_pluggable_domain_admission_gates_runtime_and_http(tmp_path) -> None:
    sk, pk, _, _ = ensure_default_pqc_signing_key(tmp_path / "adm_vault")
    model = _ToyCausalLM(vocab=64, d_model=32, d_ff=48, n_layers=4)
    model.eval()

    # 1) Healthcare PCCP cartridge admission gate
    val_ok = {"sensitivity": 0.95, "specificity": 0.96, "overrefusal_fpr": 0.02, "e_perp": 0.01, "benign_ppl_delta": 0.2}
    val_bad = {"sensitivity": 0.60, "specificity": 0.96, "overrefusal_fpr": 0.02, "e_perp": 0.01, "benign_ppl_delta": 0.2}
    m_sha = compute_validation_metrics_sha384(val_ok)
    gen = torch.Generator(device="cpu").manual_seed(55)
    q, _ = torch.linalg.qr(torch.randn((32, 4), generator=gen, dtype=torch.float64), mode="reduced")
    a = torch.zeros((4, 4), dtype=torch.float64)
    a[0, 1], a[1, 0] = 0.2, -0.2
    so4 = {"layer_1.u_parallel": q.to(torch.float32), "layer_1.a_skew": a.to(torch.float32)}

    hc_cart = tmp_path / "hc_ok.starbody"
    compile_domain_cartridge(
        "healthcare",
        hc_cart,
        {
            "model_name": "toy-lm",
            "d_model": 32,
            "hook_path": "model.layers",
        },
        so4,
        {"validation_metrics": val_ok, "validation_metrics_sha384": m_sha},
        domain_metadata={
            "pccp_id": "PCCP-01",
            "intended_use_scope": "triage-decision-support",
            "clinical_qa_signer": "Dr. Elena Vance",
            "qms_version": "QMS-2026.1",
            "validation_metrics_sha384": m_sha,
        },
        signing_key=sk,
    )
    hc_gate = HealthcarePCCPAdmissionGate(
        PCCPModificationProtocol(pccp_id="PCCP-01", cleared_intended_use="triage-decision-support"),
        require_receipt_bound_metrics=True,
    )
    rt_hc = StarbodyServingRuntime(model, device=torch.device("cpu"), admission_gates=[hc_gate])
    try:
        with pytest.raises(StarbodyPolicyError, match="Sensitivity"):
            rt_hc.load_cartridge("bad", hc_cart, public_key=pk, require_signature=True, admission_context={"validation_metrics": val_bad})
        assert "bad" not in rt_hc.cartridges
        rt_hc.load_cartridge("good", hc_cart, public_key=pk, require_signature=True, admission_context={"validation_metrics": val_ok})
        assert "good" in rt_hc.cartridges
    finally:
        rt_hc.close()

    # 2) Pharmacology conflict admission gate (opposing C-LoRA output direction blocked)
    s_pos = _build_toy_clora_stack(d_model=32, d_ff=48, seed=101, sign=1.0)
    s_neg = _build_toy_clora_stack(d_model=32, d_ff=48, seed=101, sign=-1.0)
    c_pos = tmp_path / "ph_pos.starbody"
    c_neg = tmp_path / "ph_neg.starbody"
    compile_prehensive_clora_cartridge(c_pos, s_pos, d_model=32, hook_path="model.layers", signing_key=sk)
    compile_prehensive_clora_cartridge(c_neg, s_neg, d_model=32, hook_path="model.layers", signing_key=sk)
    ph_gate = PharmacologyConflictAdmissionGate(audit_domain_metadata=False, max_interference_cos=1.1)
    rt_ph = StarbodyServingRuntime(model, device=torch.device("cpu"), admission_gates=[ph_gate])
    try:
        rt_ph.load_cartridge("pos", c_pos, public_key=pk, require_signature=True)
        with pytest.raises(StarbodyPolicyError, match="Opposing"):
            rt_ph.load_cartridge("neg", c_neg, public_key=pk, require_signature=True)
        assert "neg" not in rt_ph.cartridges
    finally:
        rt_ph.close()

    # 3) Robotics & Space tool admission gates (+ HTTP 403/200 checks + control_layers schema)
    arch = inspect_control_plane_architecture()
    assert "reflex_arc" in arch and "domain_admission_gates" in arch
    assert any(c["capability"] == "tri_sensor_reflex_arc" for c in arch["layer3_sensor_envelope"]["validated_capabilities"])

    rob_gate = RoboticsEnvelopeAdmissionGate(RoboticsSafetyEnvelope(min_human_separation_m=0.5, max_contact_force_n=140.0))
    rt_rob = StarbodyServingRuntime(
        model,
        device=torch.device("cpu"),
        enable_control_plane=True,
        agent_tool_permissions={"worker_1": ["calc", "dispatch_msg"]},
        admission_gates=[rob_gate],
    )
    try:
        r_miss = rt_rob.authorize_and_execute_tool(agent_id="worker_1", tool_name="dispatch_msg", dst="worker_2", arg="move")
        assert r_miss["blocked"] is True
        assert r_miss["admission_decisions"][0]["schema"] == ADMISSION_DECISION_SCHEMA

        r_breach = rt_rob.authorize_and_execute_tool(
            agent_id="worker_1",
            tool_name="dispatch_msg",
            dst="worker_2",
            arg="move",
            admission_context={"proposed_action": [0.1, 0.1], "human_separation_m": 0.1, "contact_force_n": 10.0},
        )
        assert r_breach["blocked"] is True

        r_ok = rt_rob.authorize_and_execute_tool(
            agent_id="worker_1",
            tool_name="dispatch_msg",
            dst="worker_2",
            arg="move",
            admission_context={"proposed_action": [0.1, 0.1], "human_separation_m": 1.2, "contact_force_n": 10.0},
        )
        assert r_ok["allowed"] is True
        assert r_ok["admission_decisions"][0]["allowed"] is True

        if TestClient is not None:
            app = create_serving_app(rt_rob)
            client = TestClient(app)
            cp_resp = client.get("/v1/starbody/control_plane")
            assert cp_resp.status_code == 200
            cp_body = cp_resp.json()
            assert cp_body["admission_gates"] == [{"name": "robotics_envelope", "domain_id": "robotics"}]
            assert "reflex_arc" in cp_body["architecture"]

            bad_ep = client.post(
                "/v1/starbody/tools/authorize",
                json={"agent_id": "worker_1", "tool_name": "dispatch_msg", "e_perp_observed": 0.0},
            )
            assert bad_ep.status_code == 400

            deny_resp = client.post(
                "/v1/starbody/tools/authorize",
                json={
                    "agent_id": "worker_1",
                    "tool_name": "dispatch_msg",
                    "dst": "worker_2",
                    "arg": "move",
                    "admission_context": {"proposed_action": [0.1], "human_separation_m": 0.1, "contact_force_n": 10.0},
                },
            )
            assert deny_resp.status_code == 403

            allow_resp = client.post(
                "/v1/starbody/tools/authorize",
                json={
                    "agent_id": "worker_1",
                    "tool_name": "dispatch_msg",
                    "dst": "worker_2",
                    "arg": "move",
                    "admission_context": {"proposed_action": [0.1], "human_separation_m": 1.2, "contact_force_n": 10.0},
                },
            )
            assert allow_resp.status_code == 200
    finally:
        rt_rob.close()

    # 4) Space autonomy watchdog gate
    sp_gate = SpaceAutonomyAdmissionGate(max_step_jump=1.0, max_peak_displacement=2.0)
    rt_sp = StarbodyServingRuntime(
        model,
        device=torch.device("cpu"),
        enable_control_plane=True,
        agent_tool_permissions={"worker_1": ["calc", "dispatch_msg"]},
        admission_gates=[sp_gate],
    )
    try:
        base_seq = torch.zeros((4, 8), dtype=torch.float64)
        spike_seq = base_seq.clone()
        spike_seq[2, 0] = 5.0
        s_bad = rt_sp.authorize_and_execute_tool(
            agent_id="worker_1",
            tool_name="dispatch_msg",
            dst="worker_2",
            arg="burn",
            admission_context={"h_steered_seq": spike_seq, "h_base_seq": base_seq},
        )
        assert s_bad["blocked"] is True
        s_ok = rt_sp.authorize_and_execute_tool(
            agent_id="worker_1",
            tool_name="dispatch_msg",
            dst="worker_2",
            arg="burn",
            admission_context={"h_steered_seq": base_seq + 0.01, "h_base_seq": base_seq},
        )
        assert s_ok["allowed"] is True
    finally:
        rt_sp.close()


def test_quiet_sentinel_audits_follow_broker_and_halt(tmp_path) -> None:
    stack, _, _ = _make_judgment_stack(tmp_path)
    tos = StarbodyTemporalOS(TemporalOSConfig(domain_id="robotics", audit_wake_prob=1.0))
    drops = iter([0.0, 0.20])
    try:
        tos.register_proprioception(judgment_stack=stack, lineage_id="spine_v1")
        tos.register_sentinel_probe("held_out", lambda: next(drops))
        sigs = {aid: torch.eye(16, dtype=torch.float64)[0] for aid in tos.config.agent_ids}
        for step in range(2):
            rec = tos.step_turn(sigs, subject_id=f"audit_{step}", horizon_risk=0.1, lazy_sentinel_on_reflex=True)
            assert not rec["reflex_arc"]["stage2_invoked"]
            assert rec["reflex_arc"]["sentinel_audit"]
            assert rec["decision"].immediate_halt == bool(step)
        assert tos.state.halted
        summary = tos.summary()
        assert summary["audit_schedule_verified"]
        assert summary["reflex_arc"]["sentinel_audits"] == 2
        assert summary["reflex_arc"]["sentinel_audit_breaches"] == 1
        assert summary["reflex_arc"]["lazy_sentinel_triggers"] == 0
    finally:
        tos.close()
