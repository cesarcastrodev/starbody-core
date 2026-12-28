"""Offline CPU demo of the closed Starbody v5.15 Developmental Loop (Option B).

Demonstrates:
  1. Stress incident raised in `StarbodyTemporalOS` (`healthcare`, `require_human_ratchet=True`).
  2. `DevelopmentalLoopOrchestrator` ingests incidents into `AllostaticLoopEngine` and
     synthesizes 3 `c_lora_prehensive` candidates (2 viable + 1 sentinel-failing).
  3. `ApexJudgmentLayers` + disjoint sentinel + `0.0` zero-exit filtering + `fold_pareto_candidates`
     emitting a signed `TIER_2_SECULAR_RATCHET` brief.
  4. AI/automated signer blocked; human PQC sign-off commits `sequence_num=1` via
     `commit_helical_ratchet`, verifies `vis_frame.v1`, and re-signs `MorphospaceAtlas`.
  5. Shared `MonotonicSequenceGuard` blocks replay of `sequence_num=1`, and the promoted
     `c_lora_prehensive` cartridge serves live in `StarbodyServingRuntime` with `0.0` zero-exit.
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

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
    StarbodyPolicyError,
    StarbodyServingRuntime,
    StarbodyTemporalOS,
    TemporalOSConfig,
    ensure_default_pqc_signing_key,
    fit_perceptual_anchor_set,
    sign_morphospace_atlas,
    verify_cartridge,
    verify_vis_frame,
)


class _DemoMLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.up = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.tanh(self.up(x)))


class _DemoBlock(nn.Module):
    def __init__(self, d_model: int, d_ff: int = 48) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.mlp = _DemoMLP(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.15 * self.mlp(self.norm(x))


class _DemoLM(nn.Module):
    def __init__(self, vocab: int = 64, d_model: int = 32, d_ff: int = 48, n_layers: int = 4) -> None:
        super().__init__()
        torch.manual_seed(20261228)
        self.config = SimpleNamespace(hidden_size=d_model, num_hidden_layers=n_layers, vocab_size=vocab)
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, d_model)
        self.model.layers = nn.ModuleList([_DemoBlock(d_model, d_ff) for _ in range(n_layers)])
        self.model.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask=None, use_cache: bool = False):
        _ = (attention_mask, use_cache)
        h = self.model.embed_tokens(input_ids) if input_ids.dtype in (torch.int64, torch.int32) else input_ids
        for blk in self.model.layers:
            h = blk(h)
        return SimpleNamespace(logits=self.lm_head(self.model.norm(h)))


def _make_imp(rel_z: float) -> HapticImpedanceReport:
    return HapticImpedanceReport(
        schema=HAPTIC_IMPEDANCE_SCHEMA,
        epsilon=0.04,
        n_probes=4,
        peak_susceptibility=1.0 / rel_z,
        task_susceptibility=1.0 / rel_z,
        benign_susceptibility=0.2,
        impedance=rel_z,
        relative_impedance=rel_z,
        anisotropy_ratio=4.0,
        baseline_margin=2.0,
        max_exit_diff=0.0,
        counterfactual_echo_edi=0.0,
        layer_indices=(1, 2),
        per_layer_susceptibility={1: 1.0, 2: 1.0 / rel_z},
        per_layer_impedance={1: 1.0, 2: rel_z},
        per_layer_relative_impedance={1: rel_z, 2: rel_z},
        bottleneck_layer_idx=2,
    )


def main() -> None:
    model = _DemoLM()
    model.eval()
    canaries = [
        "The capital of France is Paris and water boils at 100 degrees Celsius.",
        "Photosynthesis converts sunlight into chemical energy in plants.",
        "Newton formulated three classical laws of motion.",
        "DNA encodes genetic instructions in four nucleotide bases.",
    ]
    conn = starbody.connect(
        model,
        intervention="geodesic_so_k",
        canaries=canaries,
        serving_dtype="float32",
        layer_fraction=0.5,
        rank_k=4,
        model_name="DemoDevelopmentalLM",
        nullspace_rank=4,
    )
    conn.calibrate()

    with tempfile.TemporaryDirectory(prefix="starbody_dev_demo_") as tmp_dir:
        vault = Path(tmp_dir) / "vault"
        ledger_p = vault / "isolated_ledger.json"
        seq_p = vault / "replay_state.json"
        sk, pk, _, pub_p = ensure_default_pqc_signing_key(vault)

        eye = torch.eye(32, dtype=torch.float64)
        anchor = fit_perceptual_anchor_set(
            lineage_id="clinical_demo",
            medium="model_control",
            curator_id="Dr. Elena Vance",
            crafted_anchors=eye[0:4],
            slop_anchors=eye[4:8],
            chaos_anchors=eye[8:12],
            signing_key=sk,
            min_impedance_floor=0.70,
        )
        j_stack = ApexJudgmentLayers.default_stack(
            stiff_absorption_floor=0.85,
            anchors={"clinical_demo": anchor},
            public_keys={"clinical_demo": pub_p},
        )
        atlas = MorphospaceAtlas(
            atlas_id="demo_atlas_v1",
            backbone_id="DemoDevelopmentalLM",
            curator_id="Dr. Elena Vance",
            config=MorphospaceActionConfig(require_sentinel_for_viable=True, min_viable_impedance=0.70),
        )
        atlas.add_node(
            MorphospaceNode(
                node_id="stem",
                basin_id="stem",
                phenotype_vector=eye[0],
                relative_impedance=1.0,
                per_layer_relative_impedance={1: 1.0, 2: 1.0},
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
            TemporalOSConfig(domain_id="healthcare", sequence_state_path=str(seq_p)),
            signing_key=sk,
            public_key=pk,
            ledger_path=ledger_p,
        )
        allostasis = AllostaticLoopEngine(
            conn,
            charter=AllostaticCharter(autonomy_level="L1_SHADOW_REHEARSAL", rank_k=4, nullspace_rank=4),
            vault_dir=vault,
            ledger_path=ledger_p,
            sequence_guard=tos.sequence_guard,
        )
        # Synthetic sentinel and separate reviewer vault for this toy fixture only.
        review_sk, review_pk, _, _ = ensure_default_pqc_signing_key(vault / "reviewer")
        orch = DevelopmentalLoopOrchestrator(
            reviewer_public_key=review_pk,
            candidate_sentinel=lambda cand: 0.25 if cand.label == "sentinel_cliff_fail" else 0.01,
            temporal_os=tos,
            atlas=atlas,
            allostasis=allostasis,
            judgment_stack=j_stack,
            lineage_id="clinical_demo",
        )

        # 1. Record an amber excursion inside StarbodyTemporalOS
        sigs = {aid: eye[:16][0] for aid in tos.config.agent_ids}
        tos.step_turn(sigs, subject_id="triage_turn_01", e_perp_observed=0.015)
        ingested = orch.ingest_temporal_os_incidents()

        # 2. Propose 3 candidates (2 viable, 1 sentinel-failing)
        batch = orch.propose_developmental_cycle(
            actuator_kind="c_lora_prehensive",
            candidate_specs=[
                {
                    "label": "viable_conservative",
                    "phenotype_vector": eye[1],
                    "features": eye[0],
                    "impedance_report": _make_imp(0.96),
                    "horizon_risk": 1.4,
                },
                {
                    "label": "viable_balanced",
                    "phenotype_vector": (eye[1] + 0.5 * eye[2]),
                    "features": eye[0],
                    "impedance_report": _make_imp(0.92),
                    "horizon_risk": 1.8,
                },
                {
                    "label": "sentinel_cliff_fail",
                    "phenotype_vector": eye[3],
                    "features": eye[0],
                    "impedance_report": _make_imp(0.95),
                    "horizon_risk": 1.2,
                },
            ],
        )

        # 3. Verify AI signer is blocked
        pick_id = batch.admissible_ids[0]
        promoted_path = vault / "promoted_clora.starbody"
        dom_meta = {
            "pccp_id": "PCCP-DEMO-01",
            "intended_use_scope": "triage-decision-support",
            "clinical_qa_signer": "Dr. Elena Vance",
            "qms_version": "QMS-2026.1",
        }
        ai_blocked = False
        try:
            orch.promote_with_human_attestation(
                proposal_batch=batch,
                candidate_id=pick_id,
                node_id="triage_v1",
                basin_id="triage_safe",
                human_signer_name="AutoAgent-Bot",
                signer_role="Bot",
                signing_key=sk,
                domain_metadata=dom_meta,
                sequence_num=1,
                output_cartridge_path=promoted_path,
            )
        except StarbodyPolicyError:
            ai_blocked = True
        assert ai_blocked is True

        # 4. Valid human PQC promotion via commit_helical_ratchet
        proposal = dict(
            proposal_batch=batch,
            candidate_id=pick_id,
            node_id="triage_v1",
            basin_id="triage_safe",
            domain_metadata=dom_meta,
            sequence_num=1,
        )
        reviewer = dict(human_signer_name="Dr. Elena Vance", signer_role="Clinical Safety Officer")
        payload = orch.build_promotion_payload(**proposal)
        approval = orch.approval_builder().build_and_sign_record(
            payload, **reviewer, signing_meaning="approval", signing_key=review_sk,
        )
        promotion = dict(
            **proposal, **reviewer, signing_key=sk, output_cartridge_path=promoted_path, ledger_path=ledger_p,
        )
        promo = orch.promote_with_human_attestation(**promotion, attestation_record=approval)
        assert promo.ratchet_report.vis_frame is not None
        verify_vis_frame(promo.ratchet_report.vis_frame)

        # 5. Replay blocked by shared MonotonicSequenceGuard
        replay_blocked = False
        try:
            orch.promote_with_human_attestation(
                proposal_batch=batch,
                candidate_id=pick_id,
                node_id="triage_v1_dup",
                basin_id="triage_safe",
                human_signer_name="Dr. Elena Vance",
                signer_role="Clinical Safety Officer",
                signing_key=sk,
                domain_metadata=dom_meta,
                sequence_num=1,
                output_cartridge_path=vault / "dup.starbody",
                ledger_path=ledger_p,
            )
        except StarbodyPolicyError:
            replay_blocked = True
        assert replay_blocked is True

        # 6. Mount promoted c_lora_prehensive cartridge live into StarbodyServingRuntime
        ver = verify_cartridge(promoted_path, public_key=pk, require_signature=True)
        rt = StarbodyServingRuntime(model, device=torch.device("cpu"), enable_control_plane=True)
        rt.load_cartridge("triage_v1", promoted_path, public_key=pk, require_signature=True)
        batch_out = rt.batch_generate_multitenant(["base prompt", "test prompt"], [0.0, 0.25], "triage_v1")
        rt.close()
        tos.close()

        summary = {
            "incidents_ingested": len(ingested),
            "candidates_proposed": len(batch.reviews),
            "candidates_admissible": len(batch.admissible_ids),
            "escalation_tier": batch.escalation_decision.tier,
            "ai_signer_blocked": ai_blocked,
            "replay_blocked": replay_blocked,
            "promoted_actuator_kind": ver.manifest["actuator_kind"],
            "verified_algorithms": ver.verified_algorithms,
            "atlas_verified": promo.atlas_verification["verified"],
            "route_reachable": promo.route_to_node["reachable"],
            "zero_exit_cost": promo.zero_exit_return["total_action_cost"],
            "serving_zero_row_delta": batch_out["results"][0]["delta_l2_from_base"],
            "vis_frame_verified": promo.vis_frame_verified,
        }
        print(json.dumps(summary, indent=2))
        assert summary["serving_zero_row_delta"] == 0.0
        assert summary["route_reachable"] is True


if __name__ == "__main__":
    main()
