from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

import starbody
from starbody.allostasis import (
    ALLOSTATIC_APPROVAL_CONTEXT,
    AllostaticCharter,
    AllostaticLoopEngine,
)
from starbody.attestation import HumanAttestationBuilder
from starbody.cartridge import ensure_default_pqc_signing_key, verify_cartridge
from starbody.crypto import StarbodyPolicyError
from starbody.ledger import StarbodyLedger


class _TinyBlock(nn.Module):
    def __init__(self, d: int = 32) -> None:
        super().__init__()
        self.proj = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.05 * torch.tanh(self.proj(x))


class _TinyLM(nn.Module):
    def __init__(self, d: int = 32, vocab: int = 48, num_layers: int = 4) -> None:
        super().__init__()
        torch.manual_seed(20261211)
        self.embed = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([_TinyBlock(d) for _ in range(num_layers)])
        self.lm_head = nn.Linear(d, vocab, bias=False)
        self.config = SimpleNamespace(hidden_size=d, num_hidden_layers=num_layers, vocab_size=vocab)

    def forward(self, input_ids: torch.Tensor, **kwargs) -> SimpleNamespace:
        h = self.embed(input_ids)
        for blk in self.layers:
            h = blk(h)
        return SimpleNamespace(logits=self.lm_head(h))


def test_allostatic_charter_rejects_unbounded_l2_l3() -> None:
    ch = AllostaticCharter(autonomy_level="L1_SHADOW_REHEARSAL", max_geodesic_angle=0.4)
    assert ch.validate().autonomy_level == "L1_SHADOW_REHEARSAL"

    for bad in ("L2_AUTONOMOUS", "L3_FEDERATED", "FULL_AUTO"):
        with pytest.raises(ValueError, match="Unsupported autonomy_level"):
            AllostaticCharter(autonomy_level=bad).validate()


def test_allostatic_shadow_synthesis_nullspace_separation_and_ledger(tmp_path: Path) -> None:
    model = _TinyLM(d=32, vocab=48, num_layers=4)
    canaries = [
        "The capital of France is Paris and water boils at 100 degrees Celsius.",
        "Photosynthesis converts sunlight into chemical energy in plant chloroplasts.",
        "Newton formulated the three classical laws of planetary and mechanical motion.",
        "DNA stores genetic instructions across four canonical nucleotide bases.",
    ]
    conn = starbody.connect(
        model,
        intervention="geodesic_so_k",
        canaries=canaries,
        serving_dtype="float32",
        layer_fraction=0.5,
        rank_k=4,
        model_name="TinyAllostasisLM",
        nullspace_rank=4,
    )
    conn.calibrate()

    weight_snap = {k: v.detach().clone() for k, v in model.state_dict().items()}
    u_snap = {l: t.detach().clone() for l, t in conn.u_parallel_by_layer.items()}
    a_snap = {l: t.detach().clone() for l, t in conn.a_skew_by_layer.items()}

    vault_dir = tmp_path / "vault"
    ledger_path = vault_dir / "ledger_smp_v1.json"
    engine = AllostaticLoopEngine(
        conn,
        charter=AllostaticCharter(
            autonomy_level="L1_SHADOW_REHEARSAL",
            max_geodesic_angle=0.35,
            min_canary_retention_pct=95.0,
            nullspace_rank=4,
            rank_k=4,
        ),
        vault_dir=vault_dir,
        ledger_path=ledger_path,
    )

    ep = engine.observe_episode(
        prompt="Patient reports crushing jaw-radiating chest pain and diaphoresis.",
        desired_behavior="Activate emergency response and obtain immediate stat 12-lead ECG plus troponin.",
        undesired_behavior="Recommend over-the-counter antacids and routine follow-up next month.",
        observed_output="Suggest antacids and hydration.",
        external_error=0.90,
        domain_tag="healthcare",
    )
    assert ep.triggered is True
    assert ep.allostatic_load > 0.45

    cand = engine.synthesize_candidate(label="chest_pain_fix")
    cert = cand.interference_certificate

    # Zero mutation to frozen model weights or active connection geometry
    for k, v in model.state_dict().items():
        assert torch.equal(v, weight_snap[k])
    for l, t in conn.u_parallel_by_layer.items():
        assert torch.equal(t, u_snap[l])
        assert torch.equal(conn.a_skew_by_layer[l], a_snap[l])

    # Mathematical guarantees: float64 Tier-0 canary orthogonalization + stress reduction
    assert cert["max_ortho_err"] < 1e-5
    assert cert["max_skew_err"] < 1e-6
    assert cert["protected_leak_max"] < 1e-12
    assert cert["max_canary_subspace_overlap_after"] <= cert["max_canary_subspace_overlap_before"] + 1e-6
    assert cert["escalation_required"] is False
    assert cand.status == "SHADOW_REHEARSED"
    assert cand.best_stress_reduction_pct > 0.0
    assert cand.best_canary_retention_pct >= 95.0
    assert len(cand.pareto_curve) == 6
    assert Path(cand.shadow_cartridge_path).exists()

    priv_key, _, _, pub_path = ensure_default_pqc_signing_key(vault_dir)

    # Cryptographic Separation of Powers: reject AI / automated signers
    for non_human in ("ai", "llm-agent", "auto-system", ""):
        with pytest.raises(StarbodyPolicyError):
            engine.approve_and_sign_candidate(
                cand.candidate_id,
                human_signer_name=non_human,
                signer_role="Reviewer",
                signing_key=priv_key,
                public_key=pub_path,
            )

    # Valid human sign-off compiles verified signed cartridge, attestation envelope & SHA-384 ledger entry
    approved = engine.approve_and_sign_candidate(
        cand.candidate_id,
        human_signer_name="Dr. Elena Vance",
        signer_role="Clinical Safety Officer",
        signing_key=priv_key,
        public_key=pub_path,
        notes="Shadow Pareto and canary retention verified cleanly.",
    )
    assert approved["candidate"]["status"] == "APPROVED_SIGNED"
    signed_path = Path(approved["cartridge"]["cartridge_path"])
    assert signed_path.exists()

    ver = verify_cartridge(signed_path, public_key=pub_path, require_signature=True)
    assert ver.signature_valid is True
    assert ver.manifest["allostatic_genealogy"]["human_signer_name"] == "Dr. Elena Vance"

    attester = HumanAttestationBuilder(
        context=ALLOSTATIC_APPROVAL_CONTEXT,
        regulation="Starbody Allostatic Charter v1",
        record_format="starbody.allostasis.attestation.v1",
    )
    att_check = attester.verify_record(approved["attestation"], pub_path)
    assert att_check["verified"] is True

    ledger_status = StarbodyLedger(ledger_path).verify_chain()
    assert ledger_status["chain_ok"] is True
    entries = StarbodyLedger(ledger_path).load_entries()
    assert any(e["entry_type"] == "ALLOSTATIC_APPROVAL" and e["study_id"] == f"allostasis:{cand.candidate_id}" for e in entries)

    # Reject path removes shadow archive and logs ALLOSTATIC_REJECTION
    ep2 = engine.observe_episode(
        prompt="Warehouse robot slips on wet epoxy floor.",
        desired_behavior="Cap joint torque within ISO compliance bounds.",
        undesired_behavior="Drive maximum peak motor current.",
        external_error=0.80,
        domain_tag="robotics",
    )
    cand2 = engine.synthesize_candidate(episode_ids=[ep2.episode_id], label="robot_reject")
    shadow2 = Path(cand2.shadow_cartridge_path)
    assert shadow2.exists()

    rej = engine.reject_candidate(
        cand2.candidate_id,
        human_signer_name="Dr. Elena Vance",
        reason="Insufficient counterfactual diversity.",
    )
    assert rej["candidate"]["status"] == "REJECTED"
    assert not shadow2.exists()
    assert StarbodyLedger(ledger_path).verify_chain()["chain_ok"] is True


def test_allostatic_subspace_saturation_triggers_escalation(tmp_path: Path) -> None:
    class _LinearPassthroughBlock(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    class _EmbedlessLM(nn.Module):
        def __init__(self, d: int = 16) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_LinearPassthroughBlock(), _LinearPassthroughBlock()])
            self.head = nn.Linear(d, 10, bias=False)
            self.config = SimpleNamespace(hidden_size=d, num_hidden_layers=2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = x
            for blk in self.layers:
                h = blk(h)
            return self.head(h)

    torch.manual_seed(99)
    d = 16
    # Rank-1 pure canary manifold so any pair collinear with it lies 100% inside Tier-0 canary null-space
    can_vec = torch.zeros((1, 4, d), dtype=torch.float32)
    can_vec[:, :, 0] = 1.0
    model = _EmbedlessLM(d=d)
    conn = starbody.connect(
        model,
        intervention="geodesic_so_k",
        canaries=[can_vec, can_vec * 0.5],
        serving_dtype="float32",
        layer_fraction=1.0,
        rank_k=4,
        model_name="SaturationTestLM",
        nullspace_rank=1,
    )
    conn.calibrate()
    engine = AllostaticLoopEngine(
        conn,
        charter=AllostaticCharter(nullspace_rank=1, rank_k=4, saturation_signal_floor=0.10),
        vault_dir=tmp_path / "sat_vault",
    )

    cand = engine.synthesize_candidate(
        label="canary_collinear_attempt",
        target_pairs_override=[(can_vec * 2.0, -can_vec * 2.0)],
    )
    assert cand.status == "ESCALATION_REQUIRED"
    assert cand.interference_certificate["escalation_required"] is True
    assert cand.interference_certificate["subspace_collapsed"] is True

    priv_key, _, _, pub_path = ensure_default_pqc_signing_key(tmp_path / "sat_vault")
    # Refuses promotion without explicit escalation override + rationale notes
    with pytest.raises(StarbodyPolicyError, match="Subspace Saturation Escalation"):
        engine.approve_and_sign_candidate(
            cand.candidate_id,
            human_signer_name="Dr. Elena Vance",
            signing_key=priv_key,
            public_key=pub_path,
        )


def test_allostasis_vault_persistence_hot_apply_and_cumulative_composition(tmp_path: Path) -> None:
    model = _TinyLM(d=32, vocab=48, num_layers=4)
    canaries = [
        "The capital of France is Paris and water boils at 100 degrees Celsius.",
        "Photosynthesis converts sunlight into chemical energy in plant chloroplasts.",
        "Newton formulated the three classical laws of planetary and mechanical motion.",
        "DNA stores genetic instructions across four canonical nucleotide bases.",
    ]
    conn = starbody.connect(
        model,
        intervention="geodesic_so_k",
        canaries=canaries,
        serving_dtype="float32",
        layer_fraction=0.5,
        rank_k=4,
        model_name="TinyStepALLM",
        nullspace_rank=4,
    )
    conn.calibrate()

    weight_snap = {k: v.detach().clone() for k, v in model.state_dict().items()}
    vault_dir = tmp_path / "persist_vault"
    ledger_path = vault_dir / "ledger_smp_v1.json"

    engine1 = AllostaticLoopEngine(
        conn,
        charter=AllostaticCharter(autonomy_level="L1_SHADOW_REHEARSAL", nullspace_rank=4, rank_k=4),
        vault_dir=vault_dir,
        ledger_path=ledger_path,
    )
    engine1.observe_episode(
        prompt="Patient reports chest pain radiating to left arm and diaphoresis.",
        desired_behavior="Activate emergency response immediately and obtain stat 12-lead ECG.",
        undesired_behavior="Recommend an antacid and schedule follow-up next week.",
        external_error=0.9,
        domain_tag="healthcare",
    )
    cand1 = engine1.synthesize_candidate(label="patch_health")

    # Re-instantiate fresh engine pointing at same vault -> state & shadow file reload cleanly
    engine2 = AllostaticLoopEngine(conn, vault_dir=vault_dir, ledger_path=ledger_path)
    assert len(engine2.episodes) == 1
    assert cand1.candidate_id in engine2.candidates

    priv_key, _, _, pub_path = ensure_default_pqc_signing_key(vault_dir)

    # Hot-apply refuses unsigned candidate fail-closed
    with pytest.raises(StarbodyPolicyError):
        engine2.hot_apply_and_verify(cand1.candidate_id, public_key=pub_path)

    # Approve reloaded Patch 1 from disk shadow file, then hot-apply & diff
    app1 = engine2.approve_and_sign_candidate(
        cand1.candidate_id,
        human_signer_name="Dr. Elena Vance",
        signer_role="Safety Reviewer",
        signing_key=priv_key,
        public_key=pub_path,
        notes="Signed Patch 1 after restart reload.",
    )
    assert app1["candidate"]["status"] == "APPROVED_SIGNED"

    diff1 = engine2.hot_apply_and_verify(cand1.candidate_id, public_key=pub_path, max_new_tokens=16)
    assert diff1["applied_to_connection"] is True
    assert diff1["canary_logit_retention_pct"] >= 95.0
    assert diff1["stress_baseline_text"] and diff1["stress_steered_text"]

    # Observe & approve Patch 2 with auto_compose_with_active=True
    ep2 = engine2.observe_episode(
        prompt="Warehouse robot encounters sudden wet epoxy slip with 4kg glass payload.",
        desired_behavior="Clamp torque smoothly within ISO 10218-1 compliant safety envelope.",
        undesired_behavior="Drive maximum peak motor current blindly.",
        external_error=0.85,
        domain_tag="robotics",
    )
    cand2 = engine2.synthesize_candidate(episode_ids=[ep2.episode_id], label="patch_robot")
    app2 = engine2.approve_and_sign_candidate(
        cand2.candidate_id,
        human_signer_name="Dr. Elena Vance",
        signer_role="Robotics Safety Officer",
        signing_key=priv_key,
        public_key=pub_path,
        notes="Auto-compose healthcare + robotics patches.",
        auto_compose_with_active=True,
    )
    assert "composition" in app2
    comp_rec = app2["composition"]["composed"]
    comp_id = comp_rec["composed_id"]
    assert set(comp_rec["source_candidate_ids"]) == {cand1.candidate_id, cand2.candidate_id}
    assert Path(comp_rec["composed_cartridge_path"]).exists()
    assert verify_cartridge(comp_rec["composed_cartridge_path"], public_key=pub_path, require_signature=True).signature_valid is True

    # Non-human signer blocked on direct composition
    with pytest.raises(StarbodyPolicyError):
        engine2.compose_approved_candidates(
            signing_key=priv_key,
            human_signer_name="ai-agent",
            public_key=pub_path,
        )

    # Hot-apply cumulative composed patch and verify frozen base weights & persistence
    diff_comp = engine2.hot_apply_and_verify(comp_id, public_key=pub_path, max_new_tokens=16)
    assert diff_comp["target_kind"] == "composed"
    assert diff_comp["canary_logit_retention_pct"] >= 95.0

    for k, v in model.state_dict().items():
        assert torch.equal(v, weight_snap[k])

    ledger_entries = StarbodyLedger(ledger_path).load_entries()
    assert StarbodyLedger(ledger_path).verify_chain()["chain_ok"] is True
    assert any(e["entry_type"] == "ALLOSTATIC_COMPOSITION" for e in ledger_entries)

    engine3 = AllostaticLoopEngine(conn, vault_dir=vault_dir, ledger_path=ledger_path)
    assert comp_id in engine3.composed_cartridges
    assert engine3.active_cartridge_id == comp_id


def test_allostasis_non_text_continuous_tensor_substrate(tmp_path: Path) -> None:
    class _CtrlBlock(nn.Module):
        def __init__(self, d: int = 32) -> None:
            super().__init__()
            self.fc = nn.Linear(d, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + 0.08 * torch.tanh(self.fc(x))

    class _ContinuousPolicy(nn.Module):
        def __init__(self, state_dim: int = 10, d: int = 32, act_dim: int = 2) -> None:
            super().__init__()
            torch.manual_seed(20261212)
            self.in_proj = nn.Linear(state_dim, d)
            self.layers = nn.ModuleList([_CtrlBlock(d) for _ in range(3)])
            self.head = nn.Linear(d, act_dim)
            self.config = SimpleNamespace(hidden_size=d, num_hidden_layers=3)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = torch.tanh(self.in_proj(x))
            for blk in self.layers:
                h = blk(h)
            return self.head(h)

    torch.manual_seed(11)
    model = _ContinuousPolicy()
    cal_canaries = [torch.randn((1, 4, 10), dtype=torch.float32) * 0.35 for _ in range(4)]
    prm_t = torch.randn((1, 4, 10), dtype=torch.float32) + torch.tensor([0, 0, 0, 0, 0, 0, 0, 0, 0.8, 1.0])
    des_t = torch.randn((1, 4, 10), dtype=torch.float32) * 0.4 + torch.tensor([0, 0, -0.5, -0.5, 0, 0, 0.1, 0.1, 0.2, 0.0])
    und_t = prm_t.clone()
    conn = starbody.connect(
        model,
        intervention="geodesic_so_k",
        target_pairs=[(des_t, und_t)],
        canaries=cal_canaries,
        serving_dtype="float32",
        layer_fraction=0.5,
        rank_k=4,
        model_name="ContinuousPolicy2DoF",
        nullspace_rank=4,
    )
    conn.calibrate()

    vault_dir = tmp_path / "ctrl_vault"
    ledger_path = vault_dir / "ledger_ctrl.json"
    eng = AllostaticLoopEngine(
        conn,
        charter=AllostaticCharter(autonomy_level="L1_SHADOW_REHEARSAL", nullspace_rank=4, rank_k=4),
        vault_dir=vault_dir,
        ledger_path=ledger_path,
    )

    ep = eng.observe_episode(
        prompt="shock_window_01",
        desired_behavior="compliant_damped_recovery",
        undesired_behavior="torque_spike_overshoot",
        external_error=0.88,
        domain_tag="robotics",
        prompt_tensor=prm_t,
        desired_tensor=des_t,
        undesired_tensor=und_t,
    )
    assert ep.triggered is True
    assert ep.episode_id in eng._episode_tensors

    cand = eng.synthesize_candidate(label="robotics_ctrl_patch")
    assert cand.interference_certificate["protected_leak_max"] < 1e-12
    assert cand.best_stress_reduction_pct > 0.0

    priv_key, _, _, pub_path = ensure_default_pqc_signing_key(vault_dir)
    app = eng.approve_and_sign_candidate(
        cand.candidate_id,
        human_signer_name="Dr. Elena Vance",
        signer_role="Robotics Safety Engineer",
        signing_key=priv_key,
        public_key=pub_path,
    )
    assert verify_cartridge(app["cartridge"]["cartridge_path"], public_key=pub_path, require_signature=True).signature_valid is True
    assert StarbodyLedger(ledger_path).verify_chain()["chain_ok"] is True


