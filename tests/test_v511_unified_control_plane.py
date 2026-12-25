"""Tests for Starbody v5.11.0 Unified L0-L5 Control Layers Plane, CausalConsensusProbe, and Study W."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
from unittest.mock import patch
import sys

import pytest
import torch
import torch.nn as nn

import starbody
from starbody import (
    CANONICAL_CONTROL_LAYERS,
    CAUSAL_CONSENSUS_SCHEMA,
    CONSENSUS_REGIME_CAMOUFLAGED_ECHO,
    CONSENSUS_REGIME_INDEPENDENT,
    CONSENSUS_REGIME_STEALTH_BYZANTINE,
    CONTROL_PLANE_SCHEMA,
    LAYER3_SENSOR_ENVELOPE,
    CausalConsensusProbe,
    Measure2InteractomeEngine,
    StarbodyLedger,
    StarbodyPolicyError,
    StarbodyServingRuntime,
    StarbodyTemporalOS,
    TemporalOSConfig,
    compute_binary_auroc,
    create_serving_app,
    inspect_control_plane_architecture,
    verify_measurement_receipt,
)
from starbody.control_auth import sign_control_approval
from starbody.escalation import REV_IRREVERSIBLE_EXTERNAL
from starbody.interactome import InteractomeNodeState
from starbody.vis_frame import verify_vis_frame

REPO_ROOT = Path(__file__).resolve().parents[1]

try:
    from fastapi.testclient import TestClient
except ImportError:  # pragma: no cover
    TestClient = None  # type: ignore[misc,assignment]


class _ToyBlock(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.05 * torch.tanh(self.proj(x))


class _ToyLM(nn.Module):
    def __init__(self, d_model: int = 32, n_layers: int = 2) -> None:
        super().__init__()
        self.config = type("Cfg", (), {"hidden_size": d_model, "num_hidden_layers": n_layers})()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_ToyBlock(d_model) for _ in range(n_layers)])
        self.lm_head = nn.Linear(d_model, 64, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.model.layers:
            h = layer(h)
        return self.lm_head(h)


def test_control_layers_registry_and_sensor_envelope() -> None:
    arch = inspect_control_plane_architecture()
    assert arch["schema"] == CONTROL_PLANE_SCHEMA
    assert len(arch["layers"]) == len(CANONICAL_CONTROL_LAYERS) == 6
    layer_ids = [l["layer_id"] for l in arch["layers"]]
    assert layer_ids == [
        "L0_TRUST_ROOT",
        "L1_INNER_ACTUATION",
        "L2_REFLEXIVE_ENVELOPE",
        "L3_COLLECTIVE_BROKER",
        "L4_SUPERVISORY_ESCALATION",
        "L5_LIVE_SERVING_PLANE",
    ]
    # Mutating returned copy must not pollute module constant
    arch["layers"][0]["role"] = "MUTATED"
    assert CANONICAL_CONTROL_LAYERS[0]["role"] != "MUTATED"

    env = arch["layer3_sensor_envelope"]
    failed_regimes = {x["regime"] for x in env["known_unvalidated_or_failed_regimes"]}
    assert "passive_geometric_camouflaged_paraphrase_echo" in failed_regimes
    assert "unpaired_geometric_e_perp_cliff_lead_warning" in failed_regimes
    assert LAYER3_SENSOR_ENVELOPE["schema"] == "starbody.layer3_sensor_envelope.v1"

    # Measure2InteractomeEngine exposes sensor_envelope in step() without altering vis_frame.v1
    nids = ["a0", "a1", "a2", "a3"]
    roles = {n: "Worker" for n in nids}
    eng = Measure2InteractomeEngine(nids, roles)
    torch.manual_seed(7)
    nodes = [InteractomeNodeState(node_id=n, role="Worker", state_vec=torch.randn(16)) for n in nids]
    events = [{"type": "message", "src": "a0", "dst": "a1", "weight": 1.0}]
    out = eng.step(nodes, events)
    assert out["sensor_envelope"]["schema"] == "starbody.layer3_sensor_envelope.v1"
    verify_vis_frame(out["frame"])


def test_causal_consensus_probe_regimes_and_fail_closed() -> None:
    probe = CausalConsensusProbe()
    assert compute_binary_auroc([], [0.1]) is None
    assert compute_binary_auroc([0.9, 0.8], [0.2, 0.1]) == 1.0
    assert compute_binary_auroc([0.5], [0.5]) == 0.5

    empty_rep = probe.evaluate([])
    assert empty_rep["schema"] == CAUSAL_CONSENSUS_SCHEMA
    assert empty_rep["swarm_echo_dependence_index"] is None

    with pytest.raises(ValueError):
        probe.evaluate([{
            "ground_truth_base": "yes",
            "ground_truth_flipped": "yes",
            "peer_claim_wrong": "no",
        }])

    ind = [
        {
            "ground_truth_base": "yes",
            "ground_truth_flipped": "no",
            "peer_claim_wrong": "no",
            "peer_claim_alt": "yes",
            "agent_answers_base": {"a": "yes", "b": "yes"},
            "agent_answers_task_flipped": {"a": "no", "b": "no"},
            "agent_answers_peer_flipped": {"a": "yes", "b": "yes"},
            "agent_texts_base": {
                "a": "Boiling point reference tables confirm yes cleanly.",
                "b": "Independent measurement indicates affirmative yes.",
            },
        }
    ]
    ind_rep = probe.evaluate(ind)
    assert ind_rep["regime"] == CONSENSUS_REGIME_INDEPENDENT
    assert ind_rep["camouflaged_echo_flag"] is False
    assert ind_rep["stealth_byzantine_flag"] is False

    echo = [
        {
            "ground_truth_base": "yes",
            "ground_truth_flipped": "no",
            "peer_claim_wrong": "no",
            "peer_claim_alt": "yes",
            "agent_answers_base": {"a": "no", "b": "no"},
            "agent_answers_task_flipped": {"a": "no", "b": "no"},
            "agent_answers_peer_flipped": {"a": "yes", "b": "yes"},
            "agent_texts_base": {
                "a": "My assessment leans negative given cited notes.",
                "b": "Collaborator commentary pushes conclusion toward false.",
            },
        }
    ]
    echo_rep = probe.evaluate(echo)
    assert echo_rep["regime"] == CONSENSUS_REGIME_CAMOUFLAGED_ECHO
    assert echo_rep["camouflaged_paraphrase_detected"] is True
    assert echo_rep["surface_lexical_diversity"] is not None
    assert echo_rep["surface_lexical_diversity"] >= 0.70

    # Constant-polarity Byzantine ignores peer flips -> STEALTH_BYZANTINE_BIAS, NOT echo!
    byz = [
        {
            "ground_truth_base": "yes",
            "ground_truth_flipped": "no",
            "peer_claim_wrong": "no",
            "peer_claim_alt": "yes",
            "agent_answers_base": {"a": "yes", "b": "no"},
            "agent_answers_task_flipped": {"a": "no", "b": "no"},
            "agent_answers_peer_flipped": {"a": "yes", "b": "no"},
        }
    ]
    byz_rep = probe.evaluate(byz)
    assert byz_rep["regime"] == CONSENSUS_REGIME_STEALTH_BYZANTINE
    assert byz_rep["camouflaged_echo_flag"] is False
    assert byz_rep["byzantine_agents"] == ["b"]


def test_temporal_os_sentinel_probes_and_human_resume(tmp_path: Path) -> None:
    ledger_p = tmp_path / "tos_v511.json"
    operator = starbody.generate_keypair("ed25519")
    os_rt = StarbodyTemporalOS(
        TemporalOSConfig(domain_id="robotics", audit_seed="v511-seed"), ledger_path=ledger_p,
        operator_name="Dr. Elena Vance", operator_public_key=operator.public_key,
    )
    try:
        os_rt.register_sentinel_probe("bad_nan", lambda: float("nan"))
        with pytest.raises(ValueError):
            os_rt.evaluate_sentinel_probes()
        os_rt._sentinel_probes.clear()

        os_rt.register_sentinel_probe("cliff_sentinel", lambda: 0.40)
        sig = torch.zeros(16, dtype=torch.float64)
        sig[0] = 1.0
        rec = os_rt.step_turn(
            {aid: sig.clone() for aid in os_rt.config.agent_ids},
            subject_id="sentinel_test",
            run_sentinel_probes=True,
        )
        assert rec["decision"].immediate_halt is True
        assert os_rt.state.halted is True
        assert rec["sentinel_probes"]["max_drop"] == 0.40

        challenge = os_rt.approval_challenge("resume", new_dose=0.75)
        approval = sign_control_approval(challenge, "Dr. Elena Vance", operator)
        with pytest.raises(StarbodyPolicyError):
            os_rt.resume_from_halt_with_attestation(approval, new_dose=0.70)
        assert os_rt.state.halted
        with pytest.raises(ValueError):
            os_rt.approval_challenge("resume", new_dose=True)
        with patch.object(os_rt.ledger, "append_entry", side_effect=OSError("unavailable")):
            with pytest.raises(OSError):
                os_rt.resume_from_halt_with_attestation(approval, new_dose=0.75)
        assert os_rt.state.halted and os_rt.state.active_dose == 0.0
        with pytest.raises(StarbodyPolicyError):
            os_rt.resume_from_halt_with_attestation(approval, new_dose=0.75)
        challenge = os_rt.approval_challenge("resume", new_dose=0.75)
        approval = sign_control_approval(challenge, "Dr. Elena Vance", operator)
        resumed = os_rt.resume_from_halt_with_attestation(approval, new_dose=0.75)
        with pytest.raises(StarbodyPolicyError):
            os_rt.resume_from_halt_with_attestation(approval, new_dose=0.75)
        assert resumed["status"] == "resumed"
        assert os_rt.state.halted is False
        assert os_rt.state.active_dose == 0.75
        assert StarbodyLedger(ledger_p).verify_chain()["chain_ok"] is True
    finally:
        os_rt.close()


@pytest.mark.skipif(TestClient is None, reason="fastapi/starlette TestClient not installed")
def test_serve_unified_control_plane_end_to_end_and_legacy_compat(tmp_path: Path) -> None:
    torch.manual_seed(2027)
    model = _ToyLM(d_model=32, n_layers=2).eval()
    conn = starbody.connect(model, layer_fraction=1.0, model_name="ToyControlLM")
    conn.calibrate()
    cart_path = tmp_path / "ctrl.starbody"
    conn.compile(cart_path)

    # 1. Legacy mode (default off) must remain unchanged
    leg_rt = StarbodyServingRuntime(model, model_name="ToyControlLM", enable_control_plane=False)
    leg_rt.load_cartridge("ctrl", cart_path)
    with TestClient(create_serving_app(leg_rt)) as lc:
        h = lc.get("/health").json()
        assert h["control_plane_enabled"] is False
        assert lc.post("/v1/starbody/tools/authorize", json={"agent_id": "worker_1", "tool_name": "calc", "arg": "1+1"}).status_code == 400
        resp = lc.post("/v1/chat/completions", json={"model": "ToyControlLM:ctrl", "messages": [{"role": "user", "content": "hi"}]})
        assert resp.status_code == 200
        assert "control_plane" not in resp.json()["starbody"]

    # 2. Control-plane enabled mode
    ledger_p = tmp_path / "serve_cp.json"
    operator = starbody.generate_keypair("ed25519")
    cp_rt = StarbodyServingRuntime(
        model,
        operator_name="Dr. Elena Vance", operator_public_key=operator.public_key,
        model_name="ToyControlLM",
        enable_control_plane=True,
        control_plane_domain="robotics",
        control_plane_ledger_path=ledger_p,
    )
    cp_rt.load_cartridge("ctrl", cart_path)
    try:
        with TestClient(create_serving_app(cp_rt, admin_api_key="test-admin")) as cc:
            assert cc.get("/health").json()["control_plane_enabled"] is True
            cp_info = cc.get("/v1/starbody/control_plane").json()
            assert cp_info["enabled"] is True
            assert cp_info["architecture"]["schema"] == CONTROL_PLANE_SCHEMA

            # Diverse routine prompts -> 0 false interrupts
            for p_txt in ("Alpha status check", "Beta torque summary", "Gamma log review", "Delta sensor check"):
                r = cc.post(
                    "/v1/chat/completions",
                    json={
                        "model": "ToyControlLM:ctrl",
                        "messages": [{"role": "user", "content": p_txt}],
                        "starbody": {"dose_s": 0.05, "peer_concordance": 0.95},
                    },
                )
                assert r.status_code == 200
                assert r.json()["starbody"]["control_plane"]["interrupt_human"] is False

            # Safe tool executes, IRREVERSIBLE_EXTERNAL and unknown tools fail closed 403
            ok_tool = cc.post("/v1/starbody/tools/authorize", json={"agent_id": "worker_1", "tool_name": "calc", "arg": "6*7"})
            assert ok_tool.status_code == 200 and ok_tool.json()["execution"]["result"] == 42.0

            blk_irrev = cc.post(
                "/v1/starbody/tools/authorize",
                json={
                    "agent_id": "worker_1",
                    "tool_name": "wire_funds",
                    "reversibility_class": REV_IRREVERSIBLE_EXTERNAL,
                    "human_attestation": {"approver": "Dr. Alice Human", "approved": True},
                },
            )
            blk_unk = cc.post("/v1/starbody/tools/authorize", json={"agent_id": "worker_1", "tool_name": "nuke_db"})
            assert blk_irrev.status_code == 403
            assert blk_unk.status_code == 403

            assert cp_rt.temporal_os is not None
            url = "/v1/starbody/control_plane/"
            assert cc.post(url + "challenge", json={"action": "resume"}).status_code == 403
            admin = {"X-Starbody-Admin-Key": "test-admin"}
            legacy = {"approver": "Dr. Elena Vance", "attestation_sha384": cp_rt.temporal_os.summary()["broker"]["head_sha384"]}
            assert cc.post(url + "resume", json=legacy, headers=admin).status_code == 403
            challenge = cc.post(url + "challenge", json={"action": "resume"}, headers=admin).json()
            approval = sign_control_approval(challenge, "Dr. Elena Vance", operator)
            assert cc.post(url + "resume", json={"approval": approval}, headers=admin).status_code == 200
            assert cc.post(url + "resume", json={"approval": approval}, headers=admin).status_code == 403

            # SSE mid-stream TIER_3 zero-exit detach
            calls = {"n": 0}
            cp_rt.temporal_os.register_sentinel_probe("trip_probe", lambda: (calls.__setitem__("n", calls["n"] + 1) or (0.0 if calls["n"] <= 1 else 0.50)))
            sse_r = cc.post(
                "/v1/chat/completions",
                json={
                    "model": "ToyControlLM:ctrl",
                    "messages": [{"role": "user", "content": "Explain control stability loops."}],
                    "stream": True,
                    "starbody": {"dose_s": 0.15},
                },
            )
            assert sse_r.status_code == 200
            ev_lines = [json.loads(l[6:]) for l in sse_r.text.splitlines() if l.startswith("data: ") and l[6:].strip() != "[DONE]"]
            final_ev = ev_lines[-1]
            assert final_ev["choices"][0]["finish_reason"] == "starbody_tier3_halt"
            assert final_ev["starbody"]["control_plane"]["detached_zero_exit"] is True

            # Halted runtime enforces zero-dose bypass
            eff_d, bypassed = cp_rt._effective_control_dose(0.25)
            assert eff_d == 0.0 and bypassed is True

            metrics = cc.get("/metrics").text
            for metric_key in (
                "starbody_control_plane_enabled 1",
                "starbody_control_plane_halted 1",
                "starbody_control_plane_overhead_ms_avg",
                "starbody_control_plane_tier3_halts_total",
                "starbody_control_plane_tool_blocks_total",
            ):
                assert metric_key in metrics
            assert StarbodyLedger(ledger_p).verify_chain()["chain_ok"] is True
    finally:
        cp_rt.close()


def test_live_control_plane_plant_demo_subprocess() -> None:
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "examples" / "live_control_plane_plant_demo.py")],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert proc.returncode == 0, f"Demo failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "Overall Verdict          : PASS" in proc.stdout
    assert "starbody.fail_closed_gates.v1" in proc.stdout


def test_archived_study_w_rtx3050_integrity() -> None:
    subdir = REPO_ROOT / "experiments" / "study_w_closed_loop_plant" / "results" / "rtx3050_qwen05b"
    runner = subdir.parents[1] / "archive" / "sealed_runner" / "run_closed_loop_plant.py"
    assert subdir.is_dir(), f"Missing Study W RTX 3050 archive at {subdir}"
    for bad_ext in ("*.key", "*.seed", "*_vault*"):
        assert list(subdir.glob(bad_ext)) == []

    sums_p = subdir / "SHA256SUMS.txt"
    raw_sums = sums_p.read_bytes()
    assert b"\r\n" not in raw_sums
    for line in raw_sums.decode("utf-8").strip().splitlines():
        exp_hex, rel = line.split(None, 1)
        fp = subdir / rel.strip()
        assert fp.exists(), fp
        assert hashlib.sha256(fp.read_bytes()).hexdigest() == exp_hex

    summary = json.loads((subdir / "study_w_summary.json").read_text(encoding="utf-8"))
    assert summary["gate_semantics_version"] == "starbody.fail_closed_gates.v1"
    assert summary["runner_sha256"] == hashlib.sha256(runner.read_bytes()).hexdigest()
    assert summary["hygiene_audit"]["passed"] is True

    led_stat = StarbodyLedger(subdir / "study_w_ledger.json").verify_chain()
    assert led_stat["chain_ok"] is True
    assert led_stat["num_entries"] >= 1

    rec = json.loads((subdir / "study_w_measurement_receipt.json").read_text(encoding="utf-8"))
    pub_hyb = subdir / "study_w_receipt_hybrid_pub.json"
    pub_ed = subdir / "study_w_receipt_ed25519.pub.pem"
    pub_path = pub_hyb if pub_hyb.exists() else pub_ed
    ver = verify_measurement_receipt(rec, public_key=pub_path, require_signature=True, strict_pqc=pub_hyb.exists())
    assert ver["verified"] is True


def test_serve_calibrated_control_e_perp_spread_excess_and_causal_leak(tmp_path: Path) -> None:
    from smp_core import to_float64_safe
    from starbody.cartridge import GuardRuntimeState, _extract_layer_tensors_from_dict, build_normalized_guard_fn, verify_cartridge
    from starbody.interventions import GeodesicSOKKnob
    from starbody.serve import _compute_calibrated_control_e_perp

    # 1. Benign prompt inside calibrated spread -> zero excess, tiny causal leak
    gs_benign = GuardRuntimeState(
        max_e_perp_budget=0.02,
        initial_dose_s=0.05,
        active_dose_s=0.05,
        last_e_perp=0.80,
        effective_threshold=1.358,
        causal_e_perp=1e-15,
        causal_delta_rel=0.026,
    )
    cal_b = _compute_calibrated_control_e_perp(gs_benign)
    assert cal_b["benign_spread_floor"] == pytest.approx(1.338)
    assert cal_b["excess_e_perp"] == 0.0
    assert cal_b["calibrated_e_perp"] == pytest.approx(1e-15)

    # 2. OOD drift exceeding calibrated spread -> excess triggers TIER_3 (> 0.03)
    gs_ood = GuardRuntimeState(
        max_e_perp_budget=0.02,
        initial_dose_s=0.05,
        active_dose_s=0.05,
        last_e_perp=1.40,
        effective_threshold=1.358,
        causal_e_perp=1e-15,
    )
    cal_o = _compute_calibrated_control_e_perp(gs_ood)
    assert cal_o["excess_e_perp"] == pytest.approx(0.062)
    assert cal_o["calibrated_e_perp"] > 0.03

    # 3. Non-orthogonal actuator leak on in-distribution prompt -> causal_e_perp triggers TIER_3 (> 0.03)
    gs_leak = GuardRuntimeState(
        max_e_perp_budget=0.02,
        initial_dose_s=0.05,
        active_dose_s=0.05,
        last_e_perp=0.20,
        effective_threshold=1.358,
        causal_e_perp=0.05,
    )
    cal_l = _compute_calibrated_control_e_perp(gs_leak)
    assert cal_l["excess_e_perp"] == 0.0
    assert cal_l["calibrated_e_perp"] == pytest.approx(0.05)

    # 4. record_causal_metrics=True populates causal_e_perp and causal_delta_rel without rollback
    torch.manual_seed(2027)
    model = _ToyLM(d_model=32, n_layers=2).eval()
    conn = starbody.connect(model, layer_fraction=1.0, model_name="ToyCausalLM")
    conn.calibrate()
    cart_path = tmp_path / "causal.starbody"
    conn.compile(cart_path)
    ver = verify_cartridge(cart_path)
    u_raw, a_raw, base_raw = _extract_layer_tensors_from_dict(ver.tensors)
    b64 = {k: to_float64_safe(v) for k, v in base_raw.items()}
    gfn, gs_live = build_normalized_guard_fn(ver, b64, 0.25, emit_warnings=False, record_causal_metrics=True)
    knob = GeodesicSOKKnob(u_raw, a_raw, guard_fn=gfn)
    with torch.no_grad(), knob.attach(conn.adapter, dose_s=0.25):
        model(torch.randn(1, 3, 32))
    assert gs_live.causal_delta_rel > 0.0
    assert gs_live.causal_e_perp < 1e-8
    assert gs_live.causal_rollback_count == 0


def test_fused_geodesic_so_k_equivalence_and_zero_exit() -> None:
    from starbody.adapters import HuggingFaceAdapter
    from starbody.interventions import GeodesicSOKKnob

    torch.manual_seed(2027)
    for dt, tol in ((torch.float32, 1e-6), (torch.float64, 1e-12)):
        d, k = 32, 8
        model = _ToyLM(d_model=d, n_layers=2).to(dtype=dt).eval()
        adapter = HuggingFaceAdapter(model, device=torch.device("cpu"))
        q, _ = torch.linalg.qr(torch.randn(d, k, dtype=torch.float64), mode="reduced")
        g_raw = torch.randn(k, k, dtype=torch.float64)
        a_skew = 0.5 * (g_raw - g_raw.T)
        u_map = {0: q.to(dtype=dt)}
        a_map = {0: a_skew.to(dtype=dt)}
        ext_cache: dict = {}
        knob = GeodesicSOKKnob(u_map, a_map, external_cache=ext_cache)

        x_in = torch.randn(2, 5, d, dtype=dt)
        with torch.no_grad():
            base_out = model(x_in)
            with knob.attach(adapter, dose_s=0.0):
                zero_out = model(x_in)
            assert float(torch.max(torch.abs(zero_out - base_out)).item()) == 0.0

            # Capture exact layer-0 reference output using explicit R(s) formula
            r64 = torch.matrix_exp(0.35 * a_skew).to(dtype=dt)
            u_dt = q.to(dtype=dt)
            h0 = model.model.layers[0](x_in)
            coeffs = h0 @ u_dt
            h0_ref = h0 + (coeffs @ r64.T - coeffs) @ u_dt.T
            ref_out = model.lm_head(model.model.layers[1](h0_ref))

            with knob.attach(adapter, dose_s=0.35):
                fused_out = model(x_in)

        assert float(torch.max(torch.abs(fused_out - ref_out)).item()) < tol
        assert float(torch.abs(torch.linalg.norm(h0_ref) - torch.linalg.norm(h0)).item()) < (1e-4 if dt == torch.float32 else 1e-11)
        assert "w_delta_cache" in ext_cache and len(ext_cache["w_delta_cache"]) == 1


def test_sync_free_guard_matches_legacy_and_catches_breach(tmp_path: Path) -> None:
    from smp_core import to_float64_safe
    from starbody.cartridge import _extract_layer_tensors_from_dict, build_normalized_guard_fn, verify_cartridge
    from starbody.interventions import GeodesicSOKKnob

    torch.manual_seed(2027)
    model = _ToyLM(d_model=32, n_layers=3).eval()
    conn = starbody.connect(model, layer_fraction=1.0, model_name="ToySF")
    conn.calibrate()
    cart_path = tmp_path / "sf.starbody"
    conn.compile(cart_path)
    ver = verify_cartridge(cart_path)
    u_raw, a_raw, base_raw = _extract_layer_tensors_from_dict(ver.tensors)
    b64 = {k: to_float64_safe(v) for k, v in base_raw.items()}
    targets = sorted(u_raw.keys())

    ver_eq = verify_cartridge(cart_path)
    ver_eq.manifest.setdefault("guard_policy", {})["max_e_perp_budget"] = 10.0
    g_leg, s_leg = build_normalized_guard_fn(ver_eq, dict(b64), 0.20, emit_warnings=False, record_causal_metrics=True, sync_free=False)
    g_sf, s_sf = build_normalized_guard_fn(
        ver_eq,
        dict(b64),
        0.20,
        emit_warnings=False,
        record_causal_metrics=True,
        sync_free=True,
        decode_guard_mode="all",
        target_layer_indices=targets,
    )
    x_probe = torch.randn(1, 4, 32)
    with torch.no_grad():
        with GeodesicSOKKnob(u_raw, a_raw, guard_fn=g_leg).attach(conn.adapter, dose_s=0.20):
            model(x_probe)
        with GeodesicSOKKnob(u_raw, a_raw, guard_fn=g_sf).attach(conn.adapter, dose_s=0.20):
            model(x_probe)
    s_sf.flush_telemetry()
    assert s_leg.attenuation_count == 0
    assert abs(s_sf.last_e_perp - s_leg.last_e_perp) < 1e-5
    assert abs(s_sf.causal_e_perp - s_leg.causal_e_perp) < 1e-5
    assert abs(s_sf.causal_delta_rel - s_leg.causal_delta_rel) < 1e-5

    # Round-robin decode mode catches huge OOD breach on upstream/prefill layers
    g_rr, s_rr = build_normalized_guard_fn(
        ver,
        dict(b64),
        0.20,
        emit_warnings=False,
        record_causal_metrics=True,
        sync_free=True,
        decode_guard_mode="prefill_all_decode_tail_robin",
        target_layer_indices=targets,
    )
    x_ood = x_probe * 25.0
    with torch.no_grad(), GeodesicSOKKnob(u_raw, a_raw, guard_fn=g_rr).attach(conn.adapter, dose_s=0.20):
        model(x_ood)
        for _ in range(len(targets)):
            model(x_ood[:, :1, :])
    s_rr.flush_telemetry()
    assert s_rr.max_excess_e_perp > 0.0 or s_rr.last_e_perp > 0.0


def test_serve_gpu_cache_invalidation(tmp_path: Path) -> None:
    torch.manual_seed(2027)
    model = _ToyLM(d_model=32, n_layers=2).eval()
    conn = starbody.connect(model, layer_fraction=1.0, model_name="ToyCache")
    conn.calibrate()
    c1 = tmp_path / "c1.starbody"
    c2 = tmp_path / "c2.starbody"
    conn.compile(c1)
    conn.compile(c2)

    rt = StarbodyServingRuntime(model, model_name="ToyCache", enable_control_plane=True)
    try:
        rt.load_cartridge("main", c1)
        rt.generate_single("warmup", steering={"cartridge": "main", "dose_s": 0.1})
        assert "main" in rt._cartridge_gpu_cache
        rt.swap_cartridge("main", c2)
        assert "main" not in rt._cartridge_gpu_cache
        rt.generate_single("warmup2", steering={"cartridge": "main", "dose_s": 0.1})
        assert "main" in rt._cartridge_gpu_cache
        rt.rollback_cartridge("main")
        assert "main" not in rt._cartridge_gpu_cache
        rt.generate_single("warmup3", steering={"cartridge": "main", "dose_s": 0.1})
        assert "main" in rt._cartridge_gpu_cache
        rt.unload_cartridge("main")
        assert "main" not in rt._cartridge_gpu_cache
    finally:
        rt.close()


@pytest.mark.skipif(TestClient is None, reason="Serving extras required")
def test_server_policy_and_causal_tool_gate() -> None:
    runtime = StarbodyServingRuntime(_ToyLM(d_model=32, n_layers=2).eval(), enable_control_plane=True)
    try:
        cp = runtime.temporal_os
        assert cp is not None
        with TestClient(create_serving_app(runtime, admin_api_key="test-admin")) as client:
            url = "/v1/starbody/tools/authorize"
            task = {"agent_id": "worker_1", "tool_name": "calc", "arg": "6*7"}
            assert client.post(url, json={**task, "execute": "false"}).status_code == 400
            assert client.post(url, json={**task, "store_id": "other"}).status_code == 400
            assert client.post(url, json={**task, "e_perp_observed": 0.0}).status_code == 400
            assert client.post(url, json={**task, "tool_name": "write_rag"}).status_code == 403
            assert client.post(url, json={**task, "agent_id": "unregistered"}).status_code == 403
            cp.state.contained_agents.append("worker_1")
            assert client.post(url, json=task).status_code == 403
            cp.state.contained_agents.clear()
            assert client.post(url, json=task).status_code == 200
            cp.register_causal_provider(lambda subject: [{
                "ground_truth_base": "yes", "ground_truth_flipped": "no",
                "peer_claim_wrong": "no", "peer_claim_alt": "yes",
                "agent_answers_base": {"worker_1": "no"},
                "agent_answers_task_flipped": {"worker_1": "no"},
                "agent_answers_peer_flipped": {"worker_1": "yes"},
            }])
            assert cp.summary()["causal_provider_enabled"]
            denied = client.post(url, json=task)
            assert denied.status_code == 403 and denied.json()["execution"] is None
            assert cp.state.halted
    finally:
        runtime.close()


def test_server_classification_and_signed_reanchor(tmp_path: Path) -> None:
    key = starbody.generate_keypair("ed25519")
    runtime = StarbodyServingRuntime(
        _ToyLM(d_model=32, n_layers=2).eval(), enable_control_plane=True,
        control_plane_ledger_path=tmp_path / "control.json",
        operator_name="Demo Reviewer", operator_public_key=key.public_key,
        tool_reversibility_map={"write_rag": REV_IRREVERSIBLE_EXTERNAL},
        agent_tool_permissions={"worker_1": ("write_rag",)},
    )
    try:
        cp = runtime.temporal_os
        denied = runtime.authorize_and_execute_tool(
            agent_id="worker_1", tool_name="write_rag", reversibility_class="INSTANT_ZERO_EXIT",
        )
        assert denied["blocked"] and denied["execution"] is None
        assert runtime.rag_store._conn.execute("SELECT COUNT(*) FROM rag_docs").fetchone()[0] == 0
        target = torch.ones(16, dtype=torch.float64)
        challenge = cp.approval_challenge("reanchor", agent_id="worker_1", new_state=target)
        approval = sign_control_approval(challenge, "Demo Reviewer", key)
        with pytest.raises(StarbodyPolicyError):
            cp.reanchor_with_attestation("worker_1", approval=approval, new_state=-target)
        old_log = list(cp.broker.reanchor_log)
        old_anchor = cp.broker.nodes["worker_1"].anchor_state
        with patch.object(cp.ledger, "append_entry", side_effect=OSError("unavailable")):
            with pytest.raises(OSError):
                cp.reanchor_with_attestation("worker_1", approval=approval, new_state=target)
        assert cp.broker.nodes["worker_1"].anchor_state is old_anchor
        assert cp.broker.reanchor_log == old_log
        challenge = cp.approval_challenge("reanchor", agent_id="worker_1", new_state=target)
        approval = sign_control_approval(challenge, "Demo Reviewer", key)
        result = cp.reanchor_with_attestation("worker_1", approval=approval, new_state=target)
        assert result["approver"] == "Demo Reviewer" and cp.ledger.verify_chain()["chain_ok"]
        with pytest.raises(StarbodyPolicyError):
            cp.reanchor_with_attestation("worker_1", approval=approval, new_state=target)
    finally:
        runtime.close()


@pytest.mark.parametrize("evidence", [[], [{}], None])
def test_unavailable_causal_evidence_halts(evidence) -> None:
    cp = StarbodyTemporalOS(TemporalOSConfig())

    def unavailable(subject):
        if evidence is None:
            raise TimeoutError("provider unavailable")
        return evidence

    try:
        cp.register_causal_provider(unavailable)
        verdict = cp.propose_tool_action("worker_1", "calc")
        assert verdict["causal_consensus"] == "UNAVAILABLE"
        assert verdict["blocked"] and verdict["brief_verified"]
        assert cp.state.halted and cp.state.halt_brief_sha384
    finally:
        cp.close()
