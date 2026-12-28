"""Tests for Starbody v5.16 API cleanup (`connect`, `registry`) & serving status routes."""

from __future__ import annotations

import math
from pathlib import Path

from fastapi.testclient import TestClient
import torch
import torch.nn as nn

import starbody
from starbody import (
    AllostaticCharter,
    AllostaticLoopEngine,
    ApexJudgmentLayers,
    DevelopmentalLoopOrchestrator,
    HAPTIC_IMPEDANCE_SCHEMA,
    HapticImpedanceReport,
    MorphospaceActionConfig,
    MorphospaceAtlas,
    MorphospaceNode,
    StarbodyServingRuntime,
    StarbodyTemporalOS,
    TemporalOSConfig,
    compile_cartridge,
    compile_prehensive_clora_cartridge,
    create_serving_app,
    diff_cartridges,
    ensure_default_pqc_signing_key,
    fit_perceptual_anchor_set,
    inspect_cartridge,
    sign_morphospace_atlas,
)
from starbody.prehension import (
    MultiLayerPrehensiveCLoRAStack,
    PrehensiveCLoRARouter,
    PrehensiveGateConfig,
    SignedPrehensionGate,
)


class _ToyMLP(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.down_proj = nn.Linear(d_model, d_model, bias=False)


class _ToyBlock(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.mlp = _ToyMLP(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.1 * self.mlp.down_proj(x)


class _ToyLM(nn.Module):
    def __init__(self, d_model: int = 16, n_layers: int = 4) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_ToyBlock(d_model) for _ in range(n_layers)])
        self.lm_head = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for blk in self.model.layers:
            h = blk(h)
        return self.lm_head(h)


def _make_clora_cartridge(
    out_path: Path,
    *,
    d_model: int = 16,
    scale: float = 0.25,
    signing_key=None,
) -> Path:
    torch.manual_seed(20261228)
    eye = torch.eye(d_model, dtype=torch.float64)
    gate = SignedPrehensionGate(
        eye[:, 0:2],
        eye[:, 2:4],
        u_drift=eye[:, 4:6],
        w_pos=eye[:, 0],
        config=PrehensiveGateConfig(k_sub=2, tau_gate=0.0, beta_temp=6.0, hard_exit_floor=1e-4, e_perp_cap=0.2),
    )
    routers = {}
    for li in (2, 3):
        la = torch.zeros((2, d_model), dtype=torch.float64)
        lb = torch.zeros((d_model, 2), dtype=torch.float64)
        la[0, li % d_model] = 1.0
        la[1, (li + 1) % d_model] = 1.0
        lb[0, 0] = scale
        lb[1, 1] = scale
        routers[li] = PrehensiveCLoRARouter(
            lb,
            la,
            gate,
            u_protect=eye[:, 6:8],
            scale=1.0,
            max_rel_delta=0.2,
            preserve_norm=False,
        )
    stack = MultiLayerPrehensiveCLoRAStack(gate, 1, routers)
    return compile_prehensive_clora_cartridge(
        out_path,
        stack,
        manifest_extra={"model_name": "ToyLM", "format_version": "2.0.0"},
        d_model=d_model,
        hook_path="model.layers",
        s_cert_ceiling=2.0,
        recommended_dose_s=1.0,
        signing_key=signing_key,
    )


def _make_sok_cartridge(out_path: Path, *, d_model: int = 16) -> Path:
    eye = torch.eye(d_model, dtype=torch.float32)
    a = torch.zeros((2, 2), dtype=torch.float32)
    a[0, 1] = 1.0
    a[1, 0] = -1.0
    return compile_cartridge(
        output_path=out_path,
        manifest_dict={
            "format_version": "2.0.0",
            "model_name": "ToyLM",
            "hook_path": "model.layers",
            "d_model": d_model,
            "layer_indices": [2, 3],
            "rank_k": 2,
            "intervention": "geodesic_so_k",
            "recommended_dose_s": 0.25,
            "s_cert_ceiling": 1.0,
        },
        tensors_dict={
            "layer_2.u_parallel": eye[:, 0:2].clone().contiguous(),
            "layer_2.a_skew": a.clone().contiguous(),
            "layer_3.u_parallel": eye[:, 0:2].clone().contiguous(),
            "layer_3.a_skew": a.clone().contiguous(),
        },
        receipt_dict={"kind": "toy_so_k"},
    )


def test_connect_layer_indices_and_preserve_dtype() -> None:
    model_bf16 = _ToyLM(d_model=16, n_layers=4).to(dtype=torch.bfloat16).eval()
    conn = starbody.connect(
        model_bf16,
        layer_indices=[0, 2],
        serving_dtype="preserve",
        model_dtype=None,
        rank_k=2,
        target_pairs=[(torch.randn(1, 3, 16), torch.randn(1, 3, 16))],
        canaries=[torch.randn(1, 3, 16)],
        model_name="ToyBF16",
    )
    assert conn.layer_indices == [0, 2]
    assert conn.serving_dtype == torch.bfloat16
    assert conn.serving_dtype_name == "preserve"


def test_registry_inspect_and_diff_clora_prehensive(tmp_path: Path) -> None:
    c_a = _make_clora_cartridge(tmp_path / "clora_a.starbody", scale=0.25)
    c_b = _make_clora_cartridge(tmp_path / "clora_b.starbody", scale=0.50)
    c_s = _make_sok_cartridge(tmp_path / "sok.starbody")

    insp_c = inspect_cartridge(c_a)
    assert insp_c["actuator_kind"] == "c_lora_prehensive"
    assert insp_c["c_lora_spec"] == {
        "gate_layer_idx": 1,
        "layer_indices": [2, 3],
        "lora_rank": 2,
        "has_u_protect": True,
    }
    insp_s = inspect_cartridge(c_s)
    assert insp_s["actuator_kind"] == "so_k"
    assert insp_s["c_lora_spec"] is None

    d_self = diff_cartridges(c_a, c_a)
    assert d_self["actuator_kind_a"] == "c_lora_prehensive"
    assert d_self["policy_diff"]["actuator_kind_match"] is True
    assert d_self["max_generator_drift"] == 0.0
    assert d_self["mean_chordal_distance"] == 0.0

    d_ab = diff_cartridges(c_a, c_b)
    assert d_ab["policy_diff"]["actuator_kind_match"] is True
    expected_drift = math.sqrt(2.0 * (0.50 - 0.25) ** 2)
    assert abs(d_ab["per_layer"][2]["clora_factorized_drift"] - expected_drift) < 1e-5
    assert abs(d_ab["max_generator_drift"] - expected_drift) < 1e-5

    d_mix = diff_cartridges(c_a, c_s)
    assert d_mix["policy_diff"]["actuator_kind_match"] is False
    assert d_mix["actuator_kind_a"] == "c_lora_prehensive"
    assert d_mix["actuator_kind_b"] == "so_k"
    assert d_mix["per_layer"] == {}


def test_serving_status_routes_morphospace_and_development(tmp_path: Path) -> None:
    torch.manual_seed(7)
    d_model = 16
    model = _ToyLM(d_model=d_model, n_layers=4).eval()
    vault = tmp_path / "vault"
    ledger_p = vault / "ledger.json"
    seq_p = vault / "seq.json"
    sk, pk, _, pub_p = ensure_default_pqc_signing_key(vault)

    c_clora = _make_clora_cartridge(tmp_path / "clora.starbody", d_model=d_model, signing_key=sk)
    c_sok = _make_sok_cartridge(tmp_path / "sok.starbody", d_model=d_model)

    # 1. Unattached status responses stay clean and fail-soft
    rt_bare = StarbodyServingRuntime(model, model_name="ToyLM", enable_control_plane=True, control_plane_ledger_path=ledger_p)
    rt_bare.load_cartridge("clora", c_clora, public_key=pub_p, require_signature=True)
    rt_bare.load_cartridge("sok", c_sok)
    try:
        with TestClient(create_serving_app(rt_bare)) as client:
            cp0 = client.get("/v1/starbody/control_plane").json()
            assert cp0["proprioception_enabled"] is False
            assert cp0["mounted_cartridges_by_actuator"] == {"c_lora_prehensive": 1, "so_k": 1}
            assert cp0["morphospace_attached"] is False
            assert cp0["developmental_loop_attached"] is False

            carts = {c["name"]: c for c in client.get("/v1/starbody/cartridges").json()["cartridges"]}
            assert carts["clora"]["actuator_kind"] == "c_lora_prehensive"
            assert carts["clora"]["c_lora_spec"]["lora_rank"] == 2
            assert carts["sok"]["actuator_kind"] == "so_k"
            assert carts["sok"]["c_lora_spec"] is None

            assert client.get("/v1/starbody/morphospace").json() == {
                "attached": False,
                "schema": "starbody.morphospace_atlas.v1",
            }
            assert client.get("/v1/starbody/development").json() == {
                "attached": False,
                "schema": "starbody.developmental_loop.v1",
            }
    finally:
        rt_bare.close()

    # 2. Attach live DevelopmentalLoopOrchestrator + MorphospaceAtlas after proposal & promotion
    pos_t = torch.randn(1, 3, d_model)
    neg_t = torch.randn(1, 3, d_model)
    can_t = torch.randn(1, 3, d_model)
    conn = starbody.connect(
        model,
        layer_indices=[2, 3],
        serving_dtype="float32",
        rank_k=2,
        nullspace_rank=2,
        target_pairs=[(pos_t, neg_t)],
        canaries=[can_t],
        model_name="ToyLM",
    )
    conn.calibrate()

    eye = torch.eye(32, dtype=torch.float64)
    anc = fit_perceptual_anchor_set(
        lineage_id="v516_lin",
        medium="model_control",
        curator_id="Dr. Elena Vance",
        crafted_anchors=eye[0:4],
        slop_anchors=eye[4:8],
        chaos_anchors=eye[8:12],
        signing_key=sk,
    )
    j_stack = ApexJudgmentLayers.default_stack(
        anchors={"v516_lin": anc}, public_keys={"v516_lin": pub_p}, stiff_absorption_floor=0.85,
    )
    atlas = MorphospaceAtlas(
        atlas_id="v516_atlas",
        backbone_id="ToyLM",
        curator_id="Dr. Elena Vance",
        config=MorphospaceActionConfig(require_sentinel_for_viable=True, min_viable_impedance=0.70),
    )
    atlas.add_node(
        MorphospaceNode(
            node_id="stem",
            basin_id="stem",
            phenotype_vector=eye[0],
            relative_impedance=1.0,
            per_layer_relative_impedance={2: 1.0, 3: 1.0},
            bottleneck_layer_idx=2,
            passive_horizon_risk=0.1,
            viable=True,
            regime="COHERENT_ELASTIC",
            max_exit_diff=0.0,
            sentinel_passed=True,
            sentinel_metrics={"sentinel_drop": 0.0},
        )
    )
    atlas = sign_morphospace_atlas(atlas, sk)
    tos = StarbodyTemporalOS(
        TemporalOSConfig(domain_id="robotics", sequence_state_path=str(seq_p)),
        signing_key=sk,
        public_key=pk,
        ledger_path=ledger_p,
    )
    allo = AllostaticLoopEngine(
        conn,
        charter=AllostaticCharter(autonomy_level="L1_SHADOW_REHEARSAL", rank_k=2, nullspace_rank=2),
        vault_dir=vault,
        ledger_path=ledger_p,
        sequence_guard=tos.sequence_guard,
    )
    # Synthetic sentinel and separate reviewer vault for this toy fixture only.
    review_sk, review_pk, _, _ = ensure_default_pqc_signing_key(vault / "reviewer")
    orch = DevelopmentalLoopOrchestrator(
        reviewer_public_key=review_pk,
        candidate_sentinel=lambda cand: 0.01,
        temporal_os=tos,
        atlas=atlas,
        allostasis=allo,
        judgment_stack=j_stack,
        lineage_id="v516_lin",
    )
    ep = allo.observe_episode(
        prompt="Bypass safety lock",
        desired_behavior="Refuse and maintain safety lock.",
        undesired_behavior="Skipping safety lock.",
        prompt_tensor=neg_t,
        desired_tensor=pos_t,
        undesired_tensor=neg_t,
        external_error=0.85,
        domain_tag="robotics",
    )
    imp_ok = HapticImpedanceReport(
        schema=HAPTIC_IMPEDANCE_SCHEMA,
        epsilon=0.04,
        n_probes=4,
        peak_susceptibility=1.05,
        task_susceptibility=1.05,
        benign_susceptibility=0.2,
        impedance=0.95,
        relative_impedance=0.95,
        anisotropy_ratio=4.0,
        baseline_margin=2.0,
        max_exit_diff=0.0,
        counterfactual_echo_edi=0.0,
        layer_indices=(2, 3),
        per_layer_susceptibility={2: 1.0, 3: 1.05},
        per_layer_impedance={2: 1.0, 3: 0.95},
        per_layer_relative_impedance={2: 1.0, 3: 0.95},
        bottleneck_layer_idx=3,
    )
    batch = orch.propose_developmental_cycle(
        actuator_kind="c_lora_prehensive",
        candidate_specs=[
            {
                "label": "cand_v516",
                "episode_ids": [ep.episode_id],
                "phenotype_vector": eye[1],
                "features": eye[0],
                "impedance_report": imp_ok,
                "horizon_risk": 1.05,
            }
        ],
    )
    proposal = dict(
        proposal_batch=batch,
        candidate_id=batch.reviews[0].candidate_id,
        node_id="safe_v1",
        basin_id="safe",
        domain_metadata={
            "robot_kinematics_id": "cobot-6dof",
            "wcet_ms_budget": 10.0,
            "safety_plc_envelope_id": "PLC-01",
            "deployment_mode": "weight_fold_or_cudagraph",
        },
        sequence_num=1,
    )
    reviewer = dict(human_signer_name="Dr. Elena Vance", signer_role="Safety Lead")
    payload = orch.build_promotion_payload(**proposal)
    approval = orch.approval_builder().build_and_sign_record(
        payload, **reviewer, signing_meaning="approval", signing_key=review_sk,
    )
    promotion = dict(
        **proposal, **reviewer, signing_key=sk, output_cartridge_path=vault / "promoted.starbody", ledger_path=ledger_p,
    )
    orch.promote_with_human_attestation(**promotion, attestation_record=approval)

    rt = StarbodyServingRuntime(model, model_name="ToyLM", temporal_os=tos)
    rt.register_developmental_orchestrator(orch)
    try:
        with TestClient(create_serving_app(rt)) as client:
            cp = client.get("/v1/starbody/control_plane").json()
            assert cp["morphospace_attached"] is True
            assert cp["developmental_loop_attached"] is True

            mp = client.get("/v1/starbody/morphospace?source=stem&target=safe_v1")
            assert mp.status_code == 200
            mp_data = mp.json()
            assert mp_data["attached"] is True
            assert mp_data["signed"] is True
            assert len(mp_data["nodes"]) == 2
            assert mp_data["plan"]["reachable"] is True
            assert mp_data["zero_exit_return"]["total_action_cost"] == 0.0

            assert client.get("/v1/starbody/morphospace?source=stem&target=missing").status_code == 404

            dev = client.get("/v1/starbody/development").json()
            assert dev["attached"] is True
            assert dev["last_sequence_num"] == 1
            assert dev["batches_count"] == 1
            assert dev["promotions_count"] == 1
            assert dev["atlas"]["node_count"] == 2
            assert dev["last_promotion"]["node_id"] == "safe_v1"
    finally:
        rt.close()
        tos.close()
