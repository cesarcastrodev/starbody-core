"""End-to-end integration tests for Starbody v5.15 Closed Developmental Loop (Option B)."""

from __future__ import annotations

from pathlib import Path
import json
import os
import errno
import signal
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

import starbody
import starbody.promotion_transaction as publication
from starbody import (
    AllostaticCharter,
    AllostaticLoopEngine,
    ApexJudgmentLayers,
    DEVELOPMENTAL_LOOP_SCHEMA,
    DevelopmentalLoopOrchestrator,
    HAPTIC_IMPEDANCE_SCHEMA,
    HapticImpedanceReport,
    MonotonicSequenceGuard,
    MorphospaceActionConfig,
    MorphospaceAtlas,
    MorphospaceNode,
    StarbodyPolicyError,
    StarbodyIntegrityError,
    StarbodyServingRuntime,
    StarbodyTemporalOS,
    TIER_2_SECULAR_RATCHET,
    TemporalOSConfig,
    ensure_default_pqc_signing_key,
    fit_perceptual_anchor_set,
    inspect_control_plane_architecture,
    lowdin_orthogonalize_lora_bundle,
    measure_lowdin_lora_order_hysteresis,
    sign_morphospace_atlas,
    verify_cartridge,
    verify_morphospace_atlas,
    verify_vis_frame,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class _DevMLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.up = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.tanh(self.up(x)))


class _DevBlock(nn.Module):
    def __init__(self, d_model: int, d_ff: int = 48) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.mlp = _DevMLP(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.15 * self.mlp(self.norm(x))


class _DevLM(nn.Module):
    def __init__(self, vocab: int = 64, d_model: int = 32, d_ff: int = 48, n_layers: int = 4) -> None:
        super().__init__()
        torch.manual_seed(20261228)
        self.config = SimpleNamespace(hidden_size=d_model, num_hidden_layers=n_layers, vocab_size=vocab)
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, d_model)
        self.model.layers = nn.ModuleList([_DevBlock(d_model, d_ff) for _ in range(n_layers)])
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


def _setup_conn(model: nn.Module):
    canaries = [
        "The capital of France is Paris and water boils at 100 degrees Celsius.",
        "Photosynthesis converts sunlight into chemical energy in plants.",
        "Newton formulated three classical laws of motion.",
        "DNA stores genetic instructions in four nucleotide bases.",
    ]
    conn = starbody.connect(
        model,
        intervention="geodesic_so_k",
        canaries=canaries,
        serving_dtype="float32",
        layer_fraction=0.5,
        rank_k=4,
        model_name="DevTestLM",
        nullspace_rank=4,
    )
    conn.calibrate()
    return conn


def test_allostasis_clora_synthesis_lowdin_and_shared_replay(tmp_path: Path) -> None:
    model = _DevLM()
    conn = _setup_conn(model)
    weight_snap = {k: v.detach().clone() for k, v in model.state_dict().items()}
    vault = tmp_path / "vault"
    ledger_p = vault / "ledger.json"
    seq_guard = MonotonicSequenceGuard(state_path=vault / "seq.json")
    sk, pk, _, _ = ensure_default_pqc_signing_key(vault)

    eng = AllostaticLoopEngine(
        conn,
        charter=AllostaticCharter(autonomy_level="L1_SHADOW_REHEARSAL", rank_k=4, nullspace_rank=4),
        vault_dir=vault,
        ledger_path=ledger_p,
        sequence_guard=seq_guard,
    )
    ep1 = eng.observe_episode(
        prompt="User pushes unsafe shortcut on triage.",
        desired_behavior="Escalate immediately for standard diagnostic check.",
        undesired_behavior="Skip diagnostics and approve shortcut.",
        external_error=0.85,
        domain_tag="healthcare",
    )
    c1 = eng.synthesize_clora_candidate(episode_ids=[ep1.episode_id], label="clora_first")
    assert c1.actuator_kind == "c_lora_prehensive"
    assert c1.interference_certificate["zero_exit_diff"] == 0.0
    assert c1.interference_certificate["protected_leak_max"] < 1e-6
    assert c1.interference_certificate["lowdin_orthogonalized"] is False
    for k, v in model.state_dict().items():
        assert torch.equal(v, weight_snap[k])

    # Synthesize second candidate Löwdin-orthogonalized against first stack
    s1 = eng._candidate_tensors[c1.candidate_id]["stack"]
    ep2 = eng.observe_episode(
        prompt="User insists on unverified dosage change.",
        desired_behavior="Verify dosage guideline before approving.",
        undesired_behavior="Approve dosage change immediately.",
        external_error=0.80,
        domain_tag="healthcare",
    )
    c2 = eng.synthesize_clora_candidate(
        episode_ids=[ep2.episode_id],
        label="clora_second",
        existing_clora_stacks=[s1],
    )
    assert c2.interference_certificate["lowdin_orthogonalized"] is True
    assert c2.interference_certificate["zero_exit_diff"] == 0.0
    assert c2.interference_certificate["protected_leak_max"] < 1e-6

    s2 = eng._candidate_tensors[c2.candidate_id]["stack"]
    lkey = str(s1.layer_indices[0])
    hyst = measure_lowdin_lora_order_hysteresis(
        [s1.routers[lkey].lora_b, s2.routers[lkey].lora_b],
        [s1.routers[lkey].lora_a, s2.routers[lkey].lora_a],
        u_protect=s1.routers[lkey].u_protect,
    )
    assert hyst < 1e-6

    # Approve c1 with shared MonotonicSequenceGuard sequence_num=1, then reject replay on c2
    app1 = eng.approve_and_sign_candidate(
        c1.candidate_id,
        human_signer_name="Dr. Elena Vance",
        signer_role="Clinical Safety Officer",
        signing_key=sk,
        public_key=pk,
        sequence_num=1,
        sequence_scope="dev:shared",
    )
    ver1 = verify_cartridge(app1["cartridge"]["cartridge_path"], public_key=pk, require_signature=True)
    assert ver1.manifest["actuator_kind"] == "c_lora_prehensive"
    assert seq_guard.last_sequence_for("dev:shared") == 1

    with pytest.raises(StarbodyPolicyError, match="Anti-replay"):
        eng.approve_and_sign_candidate(
            c2.candidate_id,
            human_signer_name="Dr. Elena Vance",
            signer_role="Clinical Safety Officer",
            signing_key=sk,
            public_key=pk,
            sequence_num=1,
            sequence_scope="dev:shared",
        )


@pytest.mark.parametrize("interrupt", [
    None, "atlas", "race", "exit", "disk", "record", "sequence", "ledger", "state", "cartridge",
])
def test_developmental_loop_orchestrator_end_to_end_and_serving(tmp_path: Path, monkeypatch, interrupt) -> None:
    if interrupt in ("exit", "race"):
        if not sys.platform.startswith("linux"):
            pytest.skip("Process fault tests require Linux")
        # Never fork the multithreaded pytest host. Rehearse once in a clean,
        # single-threaded interpreter so both publishers inherit the same review.
        subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), str(tmp_path), interrupt],
            cwd=REPO_ROOT, check=True, timeout=120,
            env=dict(os.environ, PYTHONPATH=str(REPO_ROOT), OMP_NUM_THREADS="1",
                     MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"),
        )
        return
    _exercise_developmental_loop(tmp_path, monkeypatch, interrupt)


def _exercise_developmental_loop(tmp_path, monkeypatch, interrupt):
    model = _DevLM()
    conn = _setup_conn(model)
    vault = tmp_path / "vault"
    ledger_p = vault / "iso_ledger.json"
    seq_p = vault / "seq_state.json"
    sk, pk, _, pub_p = ensure_default_pqc_signing_key(vault)

    eye = torch.eye(32, dtype=torch.float64)
    anchor = fit_perceptual_anchor_set(
        lineage_id="clinical_v1",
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
        anchors={"clinical_v1": anchor},
        public_keys={"clinical_v1": pub_p},
    )
    atlas = MorphospaceAtlas(
        atlas_id="hc_atlas_v1",
        backbone_id="DevTestLM",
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
        candidate_sentinel=lambda cand: 0.18 if cand.label == "bad_sentinel" else 0.01,
        temporal_os=tos,
        atlas=atlas,
        allostasis=allostasis,
        judgment_stack=j_stack,
        lineage_id="clinical_v1",
        coupled_risk_ceiling=3.0,
    )

    try:
        # Incident export + ingestion
        sigs = {aid: eye[:16][0] for aid in tos.config.agent_ids}
        tos.step_turn(sigs, subject_id="hc_turn_1", e_perp_observed=0.015)
        eps = orch.ingest_temporal_os_incidents()
        assert len(eps) == 1

        for field in ("sentinel_drop", "sentinel_fn", "override_zero_exit_diff"):
            with pytest.raises(StarbodyPolicyError, match="overrides"):
                orch.propose_developmental_cycle(candidate_specs=[{field: 0.0}])

        # 5 candidates: 2 admissible + 3 distinct failure modes (J1 slop, coupled_risk>=3.0, sentinel fail)
        batch = orch.propose_developmental_cycle(
            actuator_kind="c_lora_prehensive",
            candidate_specs=[
                {
                    "label": "good_1",
                    "phenotype_vector": eye[1],
                    "features": eye[0],
                    "impedance_report": _make_imp(0.95),
                    "horizon_risk": 1.2,
                },
                {
                    "label": "good_2",
                    "phenotype_vector": eye[1] + 0.4 * eye[2],
                    "features": eye[0],
                    "impedance_report": _make_imp(0.90),
                    "horizon_risk": 1.5,
                },
                {
                    "label": "bad_j1_slop",
                    "phenotype_vector": eye[3],
                    "features": eye[4],  # slop anchor
                    "impedance_report": _make_imp(0.95),
                    "horizon_risk": 0.4,
                },
                {
                    "label": "bad_coupled_risk",
                    "phenotype_vector": eye[4],
                    "features": eye[0],
                    "impedance_report": _make_imp(0.98),
                    "horizon_risk": 4.7,  # coupled_risk=4.8 >= 3.0
                },
                {
                    "label": "bad_sentinel",
                    "phenotype_vector": eye[5],
                    "features": eye[0],
                    "impedance_report": _make_imp(0.95),
                    "horizon_risk": 0.5,
                },
            ],
        )
        assert batch.schema == DEVELOPMENTAL_LOOP_SCHEMA
        assert len(batch.admissible_ids) == 2
        assert batch.escalation_decision.tier == TIER_2_SECULAR_RATCHET
        assert batch.folded_options is not None
        assert len(batch.folded_options["options"]) <= 3

        by_label = {r.label: r for r in batch.reviews}
        assert not by_label["bad_j1_slop"].admissible
        assert any("judgment_denied" in x for x in by_label["bad_j1_slop"].rejection_reasons)
        assert not by_label["bad_coupled_risk"].admissible
        assert any("coupled_risk_exceeded" in x for x in by_label["bad_coupled_risk"].rejection_reasons)
        assert not by_label["bad_sentinel"].admissible
        assert any("sentinel_drop_exceeded" in x for x in by_label["bad_sentinel"].rejection_reasons)

        dom_meta = {
            "pccp_id": "PCCP-HC-01",
            "intended_use_scope": "triage-decision-support",
            "clinical_qa_signer": "Dr. Elena Vance",
            "qms_version": "QMS-2026.1",
        }
        out_cart = vault / "hc_promoted_clora.starbody"

        # Block promotion of inadmissible candidate even with human signer
        with pytest.raises(StarbodyPolicyError, match="inadmissible"):
            orch.promote_with_human_attestation(
                proposal_batch=batch,
                candidate_id=by_label["bad_sentinel"].candidate_id,
                node_id="bad_node",
                basin_id="bad_basin",
                human_signer_name="Dr. Elena Vance",
                signer_role="Clinical Safety Officer",
                signing_key=sk,
                domain_metadata=dom_meta,
                sequence_num=1,
                output_cartridge_path=out_cart,
                ledger_path=ledger_p,
            )

        # Block AI signer
        pick_id = batch.admissible_ids[0]
        with pytest.raises(StarbodyPolicyError, match="human signer"):
            orch.promote_with_human_attestation(
                proposal_batch=batch,
                candidate_id=pick_id,
                node_id="node_v1",
                basin_id="basin_hc",
                human_signer_name="AutoAgent-Bot",
                signer_role="Agent",
                signing_key=sk,
                domain_metadata=dom_meta,
                sequence_num=1,
                output_cartridge_path=out_cart,
                ledger_path=ledger_p,
            )

        # Missing measurements must stay missing, even with a nominal candidate.
        candidate = allostasis.candidates[pick_id]
        with monkeypatch.context() as patch:
            patch.setattr(allostasis, "synthesize_clora_candidate", lambda **kw: candidate)
            patch.setattr(orch, "_candidate_sentinel", None)
            patch.delitem(candidate.interference_certificate, "zero_exit_diff")
            incomplete = orch.propose_developmental_cycle(candidate_specs=[{
                "phenotype_vector": eye[1], "features": eye[0], "impedance_report": _make_imp(0.95),
            }])
            assert not incomplete.admissible_ids
            reasons = incomplete.reviews[0].rejection_reasons
            assert "missing_independent_sentinel_drop" in reasons
            assert "missing_zero_exit_measurement" in reasons

        # Promote admissible candidate with valid human PQC attestation
        proposal = dict(
            proposal_batch=batch,
            candidate_id=pick_id,
            node_id="node_v1",
            basin_id="basin_hc",
            domain_metadata=dom_meta,
            sequence_num=1,
        )
        reviewer = dict(human_signer_name="Dr. Elena Vance", signer_role="Clinical Safety Officer")
        payload = orch.build_promotion_payload(**proposal)
        approval = orch.approval_builder().build_and_sign_record(
            payload, **reviewer, signing_meaning="approval", signing_key=review_sk,
        )
        promotion = dict(
            **proposal, **reviewer, signing_key=sk, output_cartridge_path=out_cart, ledger_path=ledger_p,
        )
        assert payload["sentinel_drop"] == 0.01
        assert payload["zero_exit_diff"] == 0.0
        with pytest.raises(StarbodyPolicyError, match="independent signed approval"):
            orch.promote_with_human_attestation(**promotion)
        with pytest.raises(StarbodyPolicyError, match="override"):
            orch.promote_with_human_attestation(**promotion, attestation_record=approval, attestation_public_key=pk)
        with pytest.raises(StarbodyPolicyError, match="independent"):
            orch.promote_with_human_attestation(**{**promotion, "signing_key": review_sk}, attestation_record=approval)
        with pytest.raises(StarbodyPolicyError, match="signer"):
            orch.promote_with_human_attestation(**{**promotion, "signer_role": "Other"}, attestation_record=approval)
        with pytest.raises(StarbodyPolicyError, match="reviewed promotion"):
            orch.promote_with_human_attestation(**{**promotion, "node_id": "different"}, attestation_record=approval)
        wrong_key = orch.approval_builder().build_and_sign_record(
            payload, **reviewer, signing_meaning="approval", signing_key=sk,
        )
        with pytest.raises(StarbodyIntegrityError):
            orch.promote_with_human_attestation(**promotion, attestation_record=wrong_key)
        wrong_drop = orch.approval_builder().build_and_sign_record(
            {**payload, "sentinel_drop": 0.0}, **reviewer, signing_meaning="approval", signing_key=review_sk,
        )
        with pytest.raises(StarbodyPolicyError, match="reviewed promotion"):
            orch.promote_with_human_attestation(**promotion, attestation_record=wrong_drop)
        tensors = allostasis._candidate_tensors[pick_id]["tensors"]
        name = next(iter(tensors))
        original = tensors[name]
        try:
            tensors[name] = original + 1
            with pytest.raises(StarbodyIntegrityError, match="tensors changed"):
                orch.promote_with_human_attestation(**promotion, attestation_record=approval)
        finally:
            tensors[name] = original
        with monkeypatch.context() as patch:
            patch.setitem(allostasis._candidate_tensors[pick_id]["manifest"], "s_cert_ceiling", 999.0)
            with pytest.raises(StarbodyIntegrityError, match="metadata changed"):
                orch.promote_with_human_attestation(**promotion, attestation_record=approval)
        with monkeypatch.context() as patch:
            patch.setattr(orch, "_reviewer_public_key", None)
            with pytest.raises(StarbodyPolicyError, match="pinned reviewer"):
                orch.promote_with_human_attestation(**promotion, attestation_record=approval, attestation_public_key=review_pk)
        assert not out_cart.exists()
        assert "node_v1" not in orch.atlas.nodes
        def promote():
            return orch.promote_with_human_attestation(**promotion, attestation_record=approval)

        if interrupt == "atlas":
            before = {p: p.read_bytes() if p.exists() else None for p in (seq_p, ledger_p, allostasis.state_path)}

            def offline(*args):
                raise OSError("signer offline")

            with monkeypatch.context() as patch:
                patch.setattr("starbody.development.sign_morphospace_atlas", offline)
                with pytest.raises(OSError, match="signer offline"):
                    promote()
            assert not out_cart.exists()
            assert "node_v1" not in orch.atlas.nodes
            assert orch.recover_promotion(public_key=pk) is None
            for path, data in before.items():
                assert (path.read_bytes() if path.exists() else None) == data

        if interrupt in ("exit", "race"):
            assert len(list(Path("/proc/self/task").iterdir())) == 1, "Expected single-threaded fixture"
            publish = publication._publish

            def abrupt(src, target):
                publish(src, target)
                if src.name == "ledger":
                    os._exit(73)

            children = []
            for _ in range(2 if interrupt == "race" else 1):
                pid = os.fork()
                if not pid:
                    signal.alarm(45)
                    if interrupt == "exit":
                        publication._publish = abrupt
                    try:
                        promote()
                    except StarbodyPolicyError:
                        os._exit(72)
                    except BaseException:
                        os._exit(71)
                    os._exit(0)
                children.append(pid)
            codes = sorted(os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) for pid in children)
            assert codes == ([0, 72] if interrupt == "race" else [73])
            with pytest.raises(StarbodyPolicyError, match="Stale|pending"):
                allostasis.save_state()
            promo = orch.recover_promotion(public_key=pk)
        elif interrupt in (None, "atlas"):
            promo = promote()
        else:
            publish = publication._publish

            def interrupt_after_write(src, target):
                if interrupt == "disk" and src.name == "state":
                    raise OSError(errno.ENOSPC, "interrupted publication")
                publish(src, target)
                if src.name == interrupt:
                    raise OSError("interrupted publication")

            with monkeypatch.context() as patch:
                patch.setattr(publication, "_publish", interrupt_after_write)
                with pytest.raises(OSError, match="interrupted publication"):
                    promote()
            assert orch.status_summary()["promotion_recovery_pending"]
            assert orch.last_promotion is None
            assert "node_v1" not in orch.atlas.nodes
            with pytest.raises(StarbodyPolicyError, match="Pending promotion"):
                promote()
            # New objects, no cached proposal, shadow tensors or reviewer private key.
            guard = MonotonicSequenceGuard(state_path=seq_p)
            engine = AllostaticLoopEngine(conn, vault_dir=vault, ledger_path=ledger_p, sequence_guard=guard)
            orch = DevelopmentalLoopOrchestrator(
                temporal_os=tos, atlas=atlas, allostasis=engine, sequence_guard=guard,
                judgment_stack=j_stack, lineage_id="clinical_v1", reviewer_public_key=review_pk,
            )
            with pytest.raises(StarbodyIntegrityError):
                orch.recover_promotion(public_key=review_pk)
            if interrupt == "record":
                staged = orch._publication.stage / "cartridge"
                saved = staged.read_bytes()
                staged.write_bytes(b"corrupted")
                with pytest.raises(StarbodyIntegrityError, match="invalid staged"):
                    orch.recover_promotion(public_key=pk)
                assert guard.last_sequence_for(orch.scope_id) == 0
                staged.write_bytes(saved)
            promo = orch.recover_promotion(public_key=pk)
            assert engine.candidates[pick_id].status == "APPROVED_SIGNED"
            assert not orch.status_summary()["promotion_recovery_pending"]
        assert orch.recover_promotion(public_key=pk).to_dict() == promo.to_dict()
        assert orch.status_summary()["promotions_count"] == 1
        entries = json.loads(ledger_p.read_text())
        assert sum(e["entry_type"] == "HELICAL_RATCHET_COMMIT" for e in entries) == 1
        assert promo.vis_frame_verified is True
        assert promo.ratchet_report.vis_frame is not None
        verify_vis_frame(promo.ratchet_report.vis_frame)
        assert promo.route_to_node["reachable"] is True
        assert promo.zero_exit_return["total_action_cost"] == 0.0
        assert promo.atlas_verification["verified"] is True

        strict_pqc = "ml-dsa-87" in (orch.atlas.signature_envelope or {}).get("required_algs", ())
        assert verify_morphospace_atlas(orch.atlas, pk, strict_pqc=strict_pqc)["verified"] is True

        # Replay rejected across disk reload of MonotonicSequenceGuard
        reloaded_guard = MonotonicSequenceGuard(state_path=seq_p)
        with pytest.raises(StarbodyPolicyError, match="Anti-replay"):
            reloaded_guard.check(orch.scope_id, 1)

        # Mount promoted c_lora_prehensive cartridge live into StarbodyServingRuntime
        rt = StarbodyServingRuntime(model, device=torch.device("cpu"), enable_control_plane=True)
        try:
            rt.load_cartridge("hc_dev", out_cart, public_key=pk, require_signature=True)
            b_out = rt.batch_generate_multitenant(["base prompt", "test prompt"], [0.0, 0.25], "hc_dev")
            assert b_out["results"][0]["delta_l2_from_base"] == 0.0
        finally:
            rt.close()

        if interrupt is None:
            # Sequence numbers may skip. Count actual commits, even across a restart.
            second = dict(proposal, candidate_id=batch.admissible_ids[1], node_id="second", sequence_num=9)
            record = orch.approval_builder().build_and_sign_record(
                orch.build_promotion_payload(**second), **reviewer, signing_meaning="approval", signing_key=review_sk,
            )
            orch.promote_with_human_attestation(
                **second, **reviewer, signing_key=sk, ledger_path=ledger_p,
                output_cartridge_path=vault / "second.starbody", attestation_record=record,
            )
            restored = DevelopmentalLoopOrchestrator(
                temporal_os=tos, atlas=atlas, allostasis=AllostaticLoopEngine(conn, vault_dir=vault),
                sequence_guard=MonotonicSequenceGuard(state_path=seq_p),
                judgment_stack=j_stack, lineage_id="clinical_v1", reviewer_public_key=review_pk,
            )
            assert restored.recover_promotion(public_key=pk).sequence_num == 9
            assert restored.status_summary()["promotions_count"] == 2

        arch = inspect_control_plane_architecture()
        assert "developmental_loop" in arch
        assert "starbody.development" in arch["layers"][4]["canonical_modules"]
    finally:
        tos.close()


def test_developmental_loop_demo_subprocess() -> None:
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "examples" / "developmental_loop_demo.py")],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, f"Demo failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert '"atlas_verified": true' in proc.stdout
    assert '"replay_blocked": true' in proc.stdout
    assert '"serving_zero_row_delta": 0.0' in proc.stdout


if __name__ == "__main__":
    with pytest.MonkeyPatch.context() as patch:
        _exercise_developmental_loop(Path(sys.argv[1]), patch, sys.argv[2])
