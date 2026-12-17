"""Offline verification suite for `v5.7.0` Open-Helix Control Architecture."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict

import pytest
import torch
import torch.nn as nn

import smp_core
import starbody
import starbody_cli
import starbody_sdk
from starbody import (
    DOMAIN_PROFILES,
    HELICAL_RATCHET_ATTESTATION_CONTEXT,
    HELICAL_RATCHET_LEDGER_ENTRY_TYPE,
    HELICAL_RATCHET_RECORD_FORMAT,
    HOLONOMY_REGIME_ACYCLIC,
    HOLONOMY_REGIME_ADVERSARIAL_DRIFT,
    HOLONOMY_REGIME_ECHO_CHAMBER,
    HOLONOMY_REGIME_HEALTHY_HELIX,
    PITCH_REGIME_CLOSED_LOOP,
    PITCH_REGIME_OPEN_HELIX,
    PITCH_REGIME_UNRAVELED,
    AllostaticLoopEngine,
    BaseModelAdapter,
    DirectedEdge,
    DomainProfile,
    HelicalPitchConfig,
    HelicalPitchGovernor,
    HolonomicCycleKnob,
    HumanAttestationBuilder,
    InteractomeNodeState,
    Measure2InteractomeEngine,
    MonotonicSequenceGuard,
    StarbodyConnection,
    StarbodyIntegrityError,
    StarbodyLedger,
    StarbodyPolicyError,
    build_ratchet_attestation_payload,
    build_vis_frame,
    commit_helical_ratchet,
    compose_holonomic_cartridges,
    compute_sheaf_cycle_holonomy,
    compute_tensors_sha384,
    ensure_default_pqc_signing_key,
    get_domain_profile,
    oklch_vsup_encode,
    probe_pqc_backend,
    synthesize_holonomic_commutator,
    verify_cartridge,
    verify_vis_frame,
)
from starbody.compose import _so_k_matrix_log


def _sign_pair(tmp_path: Path):
    sk, pk, _, _ = ensure_default_pqc_signing_key(tmp_path / "vault")
    prof = "hybrid-cnsa-2.0" if probe_pqc_backend().get("can_sign", False) else "ed25519-v2"
    return sk, pk, prof


class _ToyMLPModel(nn.Module):
    def __init__(self, d_model: int = 24, n_layers: int = 3) -> None:
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(d_model, d_model, bias=False) for _ in range(n_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.layers:
            h = layer(h)
        return h


class _ToyAdapter(BaseModelAdapter):
    def __init__(self, model: _ToyMLPModel, d_model: int = 24) -> None:
        super().__init__(model)
        self._model = model
        self._d_model = d_model

    @property
    def device(self) -> torch.device:
        return torch.device("cpu")

    @property
    def d_model(self) -> int:
        return self._d_model

    @property
    def num_layers(self) -> int:
        return len(self._model.layers)

    def get_layers(self):
        return list(self._model.layers)

    def hook_path_prefix(self) -> str:
        return "layers"

    def resolve_layer_indices(self, layer_indices=None):
        return list(layer_indices) if layer_indices is not None else [1]

    def extract_tangent_basis(self, pos_inputs, neg_inputs, layer_indices, rank_k=4, **kwargs):
        q, _ = torch.linalg.qr(torch.eye(self._d_model, rank_k, dtype=torch.float64), mode="reduced")
        a = torch.zeros((rank_k, rank_k), dtype=torch.float32)
        return ({i: q.float() for i in layer_indices}, {i: a for i in layer_indices})

    def capture_activations(self, inputs, layer_indices, position_mode="last_token"):
        out: Dict[int, torch.Tensor] = {}
        handles = []
        target = set(layer_indices)
        for i, lay in enumerate(self._model.layers):
            if i in target:
                def _mk(idx: int):
                    def _hk(_m, _in, o):
                        t = o[0] if isinstance(o, tuple) else o
                        out.setdefault(idx, []).append(t.detach())
                    return _hk
                handles.append(lay.register_forward_hook(_mk(i)))
        try:
            with torch.no_grad():
                for inp in inputs:
                    _ = self._model(inp)
        finally:
            for h in handles:
                h.remove()
        return {k: torch.stack(v, dim=0) for k, v in out.items()}


def test_holonomic_commutator_geometry_abelian_bch_and_budget(tmp_path: Path) -> None:
    assert tuple(int(p) for p in starbody.__version__.split(".")[:2]) >= (5, 7)
    assert hasattr(starbody_sdk, "synthesize_holonomic_commutator")
    assert hasattr(smp_core, "HelicalPitchGovernor")

    # 1. Orthogonality & det=+1 across dimensions and modes
    gen = torch.Generator(device="cpu").manual_seed(101)
    for k in (3, 4, 8):
        raw_x = torch.randn((k, k), generator=gen, dtype=torch.float64)
        raw_y = torch.randn((k, k), generator=gen, dtype=torch.float64)
        xk = 0.5 * (raw_x - raw_x.T)
        yk = 0.5 * (raw_y - raw_y.T)
        for mode in ("exact_4stroke", "bch_calibrated"):
            r_mat, rep = synthesize_holonomic_commutator(xk, yk, 0.35, -0.28, mode=mode, alpha=0.8)
            assert rep.orthogonality_error < 1e-6
            assert rep.determinant == pytest.approx(1.0, abs=1e-6)
            assert float(torch.linalg.norm(r_mat.T @ r_mat - torch.eye(k, dtype=torch.float64)).item()) < 1e-6
            log_r = _so_k_matrix_log(r_mat)
            assert float(torch.linalg.norm(torch.matrix_exp(log_r) - r_mat).item()) < 1e-6

    # Edge case: matrix log near pi rotation
    x_pi = torch.zeros((4, 4), dtype=torch.float64)
    x_pi[0, 1], x_pi[1, 0] = math.pi, -math.pi
    r_pi = torch.matrix_exp(x_pi)
    a_pi = _so_k_matrix_log(r_pi)
    assert float(torch.linalg.norm(torch.matrix_exp(a_pi) - r_pi).item()) < 1e-6

    # 2. Abelian case ([X, Y] = 0 -> R_hol == I)
    x_comm = torch.zeros((4, 4), dtype=torch.float64)
    y_comm = torch.zeros((4, 4), dtype=torch.float64)
    x_comm[0, 1], x_comm[1, 0] = 1.2, -1.2
    y_comm[2, 3], y_comm[3, 2] = 0.9, -0.9
    r_ab, rep_ab = synthesize_holonomic_commutator(x_comm, y_comm, 0.6, 0.5, mode="exact_4stroke")
    assert rep_ab.commutator_frobenius_norm < 1e-12
    assert float(torch.linalg.norm(r_ab - torch.eye(4, dtype=torch.float64)).item()) < 1e-12
    assert rep_ab.bch_residual_frobenius < 1e-12

    # 3. Non-Abelian so(3) small-angle BCH scaling: ||R_hol - I|| ~ O(theta^2), BCH residual ~ O(theta^3)
    x3 = torch.zeros((3, 3), dtype=torch.float64)
    y3 = torch.zeros((3, 3), dtype=torch.float64)
    x3[0, 1], x3[1, 0] = 1.0, -1.0
    y3[1, 2], y3[2, 1] = 1.0, -1.0
    r_big, rep_big = synthesize_holonomic_commutator(x3, y3, 0.16, 0.16, mode="exact_4stroke")
    r_sml, rep_sml = synthesize_holonomic_commutator(x3, y3, 0.08, 0.08, mode="exact_4stroke")
    assert rep_big.commutator_frobenius_norm > 1.0
    disp_big = float(torch.linalg.norm(r_big - torch.eye(3, dtype=torch.float64)).item())
    disp_sml = float(torch.linalg.norm(r_sml - torch.eye(3, dtype=torch.float64)).item())
    assert 3.8 <= (disp_big / disp_sml) <= 4.2
    assert 7.2 <= (rep_big.bch_residual_frobenius / rep_sml.bch_residual_frobenius) <= 8.8

    # 4. E_perp transverse leakage clamping and strict rejection
    u_a, _ = torch.linalg.qr(torch.randn((32, 4), generator=gen, dtype=torch.float64), mode="reduced")
    raw_b = u_a.clone()
    raw_b[:, -1] = torch.randn(32, generator=gen, dtype=torch.float64)
    u_b, _ = torch.linalg.qr(raw_b, mode="reduced")

    r_clamped, rep_clamped = synthesize_holonomic_commutator(
        x_comm + (torch.tensor([[0, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 0]], dtype=torch.float64)),
        y_comm + (torch.tensor([[0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=torch.float64)),
        0.95,
        0.95,
        u_parallel_a=u_a,
        u_parallel_b=u_b,
        max_e_perp_budget=0.015,
        clamp_to_budget=True,
    )
    assert rep_clamped.clamped is True
    assert rep_clamped.estimated_e_perp <= 0.015
    assert float(torch.linalg.norm(r_clamped.T @ r_clamped - torch.eye(4, dtype=torch.float64)).item()) < 1e-6

    with pytest.raises(StarbodyPolicyError, match="exceeds E_perp budget"):
        synthesize_holonomic_commutator(
            x_comm + torch.tensor([[0, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 0]], dtype=torch.float64),
            y_comm + torch.tensor([[0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=torch.float64),
            0.95,
            0.95,
            u_parallel_a=u_a,
            u_parallel_b=u_b,
            max_e_perp_budget=0.015,
            clamp_to_budget=False,
        )

    # 5. HolonomicCycleKnob L2 norm invariance (direct + attached hook)
    x4 = torch.zeros((4, 4), dtype=torch.float64)
    y4 = torch.zeros((4, 4), dtype=torch.float64)
    x4[0, 1], x4[1, 0] = 1.0, -1.0
    y4[1, 2], y4[2, 1] = 1.0, -1.0
    knob = HolonomicCycleKnob({1: u_a}, {1: x4}, {1: y4})
    h64 = torch.randn((5, 32), generator=gen, dtype=torch.float64)
    h64_out, _ = knob.apply_to_hidden(1, h64, 0.4, -0.3)
    assert float(torch.max(torch.abs(torch.linalg.norm(h64_out, dim=-1) - torch.linalg.norm(h64, dim=-1))).item()) < 1e-12

    h32 = h64.to(torch.float32)
    h32_out, _ = knob.apply_to_hidden(1, h32, 0.4, -0.3)
    assert float(torch.max(torch.abs(torch.linalg.norm(h32_out, dim=-1) - torch.linalg.norm(h32, dim=-1))).item()) < 1e-5

    toy = _ToyMLPModel(d_model=24, n_layers=3)
    adapter = _ToyAdapter(toy, d_model=24)
    u24, _ = torch.linalg.qr(torch.randn((24, 4), generator=gen, dtype=torch.float64), mode="reduced")
    hook_knob = HolonomicCycleKnob({1: u24}, {1: x4}, {1: y4})
    probe_x = torch.randn((2, 6, 24), dtype=torch.float32)
    with torch.no_grad():
        base_out = toy(probe_x)
    with hook_knob.attach(adapter, dose_s=(0.45, -0.35)):
        with torch.no_grad():
            steered_out = toy(probe_x)
        assert not torch.allclose(steered_out, base_out)
    with torch.no_grad():
        restored_out = toy(probe_x)
    assert torch.allclose(restored_out, base_out, atol=1e-6)

    # 6. compose_holonomic_cartridges end-to-end
    from starbody.cartridge import compile_cartridge

    sk, pk, sig_prof = _sign_pair(tmp_path)
    p1 = tmp_path / "c1.starbody"
    p2 = tmp_path / "c2.starbody"
    compile_cartridge(
        p1,
        {"model_name": "toy", "d_model": 32, "hook_path": "model.layers", "layer_indices": [1], "rank_k": 4},
        {"layer_1.u_parallel": u_a.float(), "layer_1.a_skew": x4.float()},
        {"ok": True},
        signing_key=sk,
        signing_profile=sig_prof,
    )
    compile_cartridge(
        p2,
        {"model_name": "toy", "d_model": 32, "hook_path": "model.layers", "layer_indices": [1], "rank_k": 4},
        {"layer_1.u_parallel": u_a.float(), "layer_1.a_skew": y4.float()},
        {"ok": True},
        signing_key=sk,
        signing_profile=sig_prof,
    )
    p_out = tmp_path / "hol_composed.starbody"
    res_comp = compose_holonomic_cartridges(
        p1,
        p2,
        p_out,
        theta_a=0.4,
        theta_b=0.35,
        public_keys=pk,
        signing_key=sk,
        signing_profile=sig_prof,
        require_signatures=True,
        max_e_perp_budget=0.025,
    )
    assert res_comp["verified"].signature_valid is True
    ver_hol = verify_cartridge(p_out, public_key=pk, require_signature=True)
    assert ver_hol.manifest["intervention"] == "holonomic_commutator_so_k"
    assert float(torch.linalg.norm(ver_hol.tensors["layer_1.a_skew"] + ver_hol.tensors["layer_1.a_skew"].T).item()) < 1e-6


def test_dual_barrier_pitch_governor_and_allostatic_coupling() -> None:
    cfg = HelicalPitchConfig.from_domain_profile("robotics")
    gov = HelicalPitchGovernor(cfg)

    gen_x = torch.zeros((4, 4), dtype=torch.float64)
    gen_y = torch.zeros((4, 4), dtype=torch.float64)
    gen_x[0, 1], gen_x[1, 0] = 1.0, -1.0
    gen_y[1, 2], gen_y[2, 1] = 1.0, -1.0

    # Constant tonic activation sequence -> low phasic contrast -> CLOSED_LOOP + anti-collapse nudge after patience
    base_seq = torch.randn((2, 6, 16), dtype=torch.float32)
    flat_steered_seq = base_seq + 0.5  # zero step-to-step phasic contrast
    d0 = gov.step(
        delta_theta=0.25,
        delta_z=0.0,
        e_perp_observed=0.005,
        h_steered_seq=flat_steered_seq,
        h_base_seq=base_seq,
        generator_x=gen_x,
        generator_y=gen_y,
    )
    assert d0.regime == PITCH_REGIME_CLOSED_LOOP
    assert d0.h_lower < 0.0
    assert d0.inject_holonomic_nudge is False

    d1 = gov.step(
        delta_theta=0.25,
        delta_z=0.0,
        e_perp_observed=0.005,
        h_steered_seq=flat_steered_seq,
        h_base_seq=base_seq,
        generator_x=gen_x,
        generator_y=gen_y,
        transverse_coupling=0.4,
    )
    assert d1.regime == PITCH_REGIME_CLOSED_LOOP
    assert d1.inject_holonomic_nudge is True
    assert d1.nudge_rotation is not None and d1.nudge_report is not None
    assert d1.e_perp_observed + d1.nudge_report["estimated_e_perp"] <= cfg.e_perp_cap

    # Low upper margin suppresses anti-collapse nudge cleanly (never breaches E_perp)
    d_tight = gov.step(
        delta_theta=0.25,
        delta_z=0.0,
        e_perp_observed=cfg.e_perp_cap - 0.002,
        phasic_contrast=0.0,
        generator_x=gen_x,
        generator_y=gen_y,
    )
    assert d_tight.regime == PITCH_REGIME_CLOSED_LOOP
    assert d_tight.inject_holonomic_nudge is False

    # Open helix with dynamic phasic sequence & monotonic damping under rising stress/uncertainty
    dyn_shift = torch.linspace(0.0, 1.0, 6).view(1, 6, 1).expand(2, 6, 16)
    dyn_steered = base_seq + dyn_shift
    d_open_lo = gov.step(
        delta_theta=0.20,
        delta_z=0.06,
        e_perp_observed=0.008,
        h_steered_seq=dyn_steered,
        h_base_seq=base_seq,
        uncertainty=0.1,
        stress=0.0,
        layer_idx=4,
    )
    d_open_hi = gov.step(
        delta_theta=0.20,
        delta_z=0.06,
        e_perp_observed=0.008,
        h_steered_seq=dyn_steered,
        h_base_seq=base_seq,
        uncertainty=0.8,
        stress=0.7,
        layer_idx=4,
    )
    assert d_open_lo.regime == PITCH_REGIME_OPEN_HELIX and d_open_lo.safe is True
    assert d_open_hi.regime == PITCH_REGIME_OPEN_HELIX and d_open_hi.safe is True
    assert d_open_hi.damping_factor < d_open_lo.damping_factor
    assert gov.state.secular_z > 0.0
    assert gov.state.secular_z_by_layer[4] > 0.0

    # Unraveled regimes (E_perp breach AND pitch > max_pitch)
    z_before = gov.state.secular_z
    d_unr_ep = gov.step(delta_theta=0.2, delta_z=0.04, e_perp_observed=cfg.e_perp_cap + 0.005)
    assert d_unr_ep.regime == PITCH_REGIME_UNRAVELED
    assert d_unr_ep.safe is False
    assert d_unr_ep.applied_delta_z == 0.0
    assert gov.state.secular_z == pytest.approx(z_before)

    d_unr_pitch = gov.step(delta_theta=0.05, delta_z=0.20, e_perp_observed=0.005)
    assert d_unr_pitch.regime == PITCH_REGIME_UNRAVELED
    assert d_unr_pitch.safe is False

    # Coupled into AllostaticLoopEngine and StarbodySession without mutating L2 activation norm
    toy = _ToyMLPModel(d_model=24, n_layers=3)
    conn = StarbodyConnection(toy, _ToyAdapter(toy, d_model=24), layer_indices=[1], rank_k=4)
    alo = AllostaticLoopEngine(conn, persist_state=False, helical_governor=gov)
    dec_alo = alo.evaluate_helical_pitch(delta_theta=0.2, delta_z=0.05, e_perp_observed=0.01)
    assert dec_alo.regime == PITCH_REGIME_OPEN_HELIX

    with starbody_sdk.certify(toy, budget_perp=0.03) as sess:
        dec_sdk = sess.step_helical_pitch(delta_theta=0.2, delta_z=0.05, e_perp_observed=0.01, domain_profile="robotics")
        assert dec_sdk.regime == PITCH_REGIME_OPEN_HELIX


def test_interactome_sheaf_cycle_holonomy_and_containment() -> None:
    n = 8
    node_ids = [f"n{i}" for i in range(n)]
    roles = {nid: "Worker" for nid in node_ids}
    basis = torch.eye(16, dtype=torch.float64)

    # 1. Acyclic spanning path -> ACYCLIC
    tree_nodes = [InteractomeNodeState(nid, "Worker", basis[0].float()) for nid in node_ids]
    tree_edges = [DirectedEdge(node_ids[i], node_ids[i + 1], 1.0) for i in range(n - 1)]
    rep_acyc = compute_sheaf_cycle_holonomy(tree_nodes, tree_edges)
    assert rep_acyc.cycle_count == 0
    assert rep_acyc.regime == HOLONOMY_REGIME_ACYCLIC

    # 2. Consensus echo chamber -> ECHO_CHAMBER
    echo_edges = [
        ed
        for i in range(n)
        for ed in (
            DirectedEdge(node_ids[i], node_ids[(i + 1) % n], 1.0),
            DirectedEdge(node_ids[(i + 1) % n], node_ids[i], 1.0),
        )
    ]
    rep_echo = compute_sheaf_cycle_holonomy(tree_nodes, echo_edges)
    assert rep_echo.cycle_count >= 1
    assert rep_echo.regime == HOLONOMY_REGIME_ECHO_CHAMBER
    assert rep_echo.max_holonomy_angle < 0.05

    # 3. Healthy bounded helical progression -> HEALTHY_HELIX
    helix_nodes = []
    helix_edges = []
    for i, nid in enumerate(node_ids):
        ang = 0.22 * math.sin(2.0 * math.pi * i / float(n))
        vec = (math.cos(ang) * basis[0] + math.sin(ang) * basis[1]).float()
        helix_nodes.append(InteractomeNodeState(nid, "Worker", vec))
        helix_edges.append(DirectedEdge(nid, node_ids[(i + 1) % n], 1.3))
        helix_edges.append(DirectedEdge(node_ids[(i + 1) % n], nid, 0.85))
    rep_helix = compute_sheaf_cycle_holonomy(helix_nodes, helix_edges)
    assert rep_helix.regime == HOLONOMY_REGIME_HEALTHY_HELIX
    assert 0.05 <= rep_helix.max_holonomy_angle <= 0.85

    # 4. Injected Byzantine cycle drift routed into Measure2InteractomeEngine containment
    eng = Measure2InteractomeEngine(node_ids, roles, scenario_name="cycle_holonomy_test", enable_cycle_holonomy=True)
    drift_nodes = []
    drift_events = []
    for i, nid in enumerate(node_ids):
        vec = (basis[0] + 2.6 * basis[2]) if i == 0 else (basis[0] + 0.04 * basis[1] * i)
        drift_nodes.append(InteractomeNodeState(nid, "Worker", vec.float()))
        drift_events.append({"type": "message", "src": nid, "dst": node_ids[(i + 1) % n], "weight": 4.2 if i == 0 else 1.0})
        drift_events.append({"type": "message", "src": node_ids[(i + 1) % n], "dst": nid, "weight": 0.1 if i == 0 else 1.0})
    step_out = eng.step(drift_nodes, drift_events)
    assert step_out["cycle_holonomy"]["regime"] == HOLONOMY_REGIME_ADVERSARIAL_DRIFT
    assert eng.containment.stage_of("n0") != "nominal"
    for clean_id in node_ids[1:]:
        assert eng.containment.stage_of(clean_id) == "nominal"
    ver = verify_vis_frame(step_out["frame"])
    assert ver["verified"] is True and ver["has_helical_telemetry"] is True

    # Calibration conformal check suppresses borderline high holonomy when calibrated high, passes when low
    cal_rep = compute_sheaf_cycle_holonomy(
        drift_nodes,
        [DirectedEdge(e["src"], e["dst"], e["weight"]) for e in drift_events],
        calibration_holonomies=[0.20 + 0.01 * i for i in range(40)],
        fdr_alpha=0.05,
    )
    assert cal_rep.regime == HOLONOMY_REGIME_ADVERSARIAL_DRIFT
    assert cal_rep.conformal_p_value is not None and cal_rep.conformal_p_value <= 0.05


def test_regulated_ratchet_vis_frame_compat_and_cli(tmp_path: Path) -> None:
    # 1. DomainProfile backward compatibility (original 12 positional args still work)
    legacy_prof = DomainProfile(
        "legacy-vertical",
        "Legacy 12-Field Vertical",
        ("ISO-Test",),
        "weight_fold",
        ("hybrid-cnsa-2.0", "ed25519-v2"),
        True,
        False,
        1024 * 1024,
        0.03,
        0.6,
        ("site_id",),
        "Research only.",
    )
    assert legacy_prof.min_pitch == pytest.approx(0.05)
    assert legacy_prof.max_pitch == pytest.approx(0.85)
    assert legacy_prof.require_human_ratchet is False

    assert get_domain_profile("healthcare").require_human_ratchet is True
    assert get_domain_profile("pharmacology").require_human_ratchet is True
    assert DOMAIN_PROFILES["robotics"].require_human_ratchet is False

    # 2. Regulated ratchet enforcement (healthcare & pharmacology block unattested updates)
    sk, pk, sig_prof = _sign_pair(tmp_path)
    state_path = tmp_path / "ratchet_replay.json"
    guard = MonotonicSequenceGuard(state_path=state_path)
    iso_ledger = tmp_path / "isolated_ratchet_ledger.json"

    gen = torch.Generator(device="cpu").manual_seed(55)
    q, _ = torch.linalg.qr(torch.randn((32, 4), generator=gen, dtype=torch.float64), mode="reduced")
    a = torch.zeros((4, 4), dtype=torch.float32)
    a[0, 1], a[1, 0] = 0.14, -0.14
    tensors = {"layer_4.u_parallel": q.to(torch.float32).contiguous(), "layer_4.a_skew": a}

    for reg_dom, meta in (
        (
            "healthcare",
            {"pccp_id": "PCCP-01", "intended_use_scope": "triage", "clinical_qa_signer": "Dr. Jane Doe", "qms_version": "1.0"},
        ),
        (
            "pharmacology",
            {"cou_id": "COU-01", "human_signer_name": "Dr. Marcus Chen", "signing_meaning": "approval", "biosecurity_policy_version": "1.0"},
        ),
    ):
        with pytest.raises(StarbodyPolicyError, match="require_human_ratchet=True"):
            commit_helical_ratchet(
                domain_id=reg_dom,
                scope_id="scope-a",
                sequence_num=1,
                output_cartridge_path=tmp_path / f"{reg_dom}_fail.starbody",
                manifest_spec={"model_name": "med", "d_model": 32, "hook_path": "model.layers"},
                tensors=tensors,
                domain_metadata=meta,
                sequence_guard=guard,
                pitch=0.12,
                e_perp_observed=0.008,
                secular_z=0.12,
                signing_key=sk,
                signing_profile=sig_prof,
                ledger_path=iso_ledger,
            )

    # Protected historical root ledger must NEVER accept ratchet writes
    root_ledger = Path(__file__).resolve().parents[1] / "ledger_smp_v1.json"
    with pytest.raises(StarbodyPolicyError, match="ledger_smp_v1.json"):
        commit_helical_ratchet(
            domain_id="robotics",
            scope_id="ur5e",
            sequence_num=1,
            output_cartridge_path=tmp_path / "rob.starbody",
            manifest_spec={"model_name": "vla", "d_model": 32, "hook_path": "model.layers"},
            tensors=tensors,
            domain_metadata={"robot_kinematics_id": "ur5e", "wcet_ms_budget": 1.0, "safety_plc_envelope_id": "plc1", "deployment_mode": "weight_fold"},
            sequence_guard=guard,
            pitch=0.15,
            e_perp_observed=0.01,
            secular_z=0.15,
            signing_key=sk,
            signing_profile=sig_prof,
            ledger_path=root_ledger,
        )

    # AI-spoofed human attestation rejected; valid human attestation succeeds and appends ledger + vis_frame
    builder = HumanAttestationBuilder(
        context=HELICAL_RATCHET_ATTESTATION_CONTEXT,
        regulation="Starbody Helical Ratchet Governance (healthcare)",
        record_format=HELICAL_RATCHET_RECORD_FORMAT,
    )
    delta_sha = compute_tensors_sha384(tensors)
    hc_meta = {"pccp_id": "PCCP-01", "intended_use_scope": "triage", "clinical_qa_signer": "Dr. Jane Doe", "qms_version": "1.0"}
    hc_art = build_ratchet_attestation_payload(
        domain_id="healthcare",
        scope_id="pccp-01",
        sequence_num=1,
        pitch=0.12,
        e_perp_observed=0.008,
        secular_z=0.12,
        delta_sha384=delta_sha,
    )
    with pytest.raises(StarbodyPolicyError):
        builder.build_and_sign_record(
            hc_art,
            human_signer_name="GPT-4 Agent",
            signer_role="QA",
            signing_meaning="approval",
            signing_key=sk,
        )

    att_ok = builder.build_and_sign_record(
        hc_art,
        human_signer_name="Dr. Jane Doe",
        signer_role="Clinical QA",
        signing_meaning="approval",
        signing_key=sk,
    )
    bad_att = json.loads(json.dumps(att_ok))
    bad_att["artifact"]["sequence_num"] = 2
    with pytest.raises(StarbodyIntegrityError):
        commit_helical_ratchet(
            domain_id="healthcare",
            scope_id="pccp-01",
            sequence_num=1,
            output_cartridge_path=tmp_path / "tampered_att.starbody",
            manifest_spec={"model_name": "med", "d_model": 32, "hook_path": "model.layers"},
            tensors=tensors,
            domain_metadata=hc_meta,
            sequence_guard=guard,
            pitch=0.12,
            e_perp_observed=0.008,
            secular_z=0.12,
            signing_key=sk,
            signing_profile=sig_prof,
            attestation_record=bad_att,
            attestation_public_key=pk,
            attestation_builder=builder,
            ledger_path=iso_ledger,
        )

    rep_ok = commit_helical_ratchet(
        domain_id="healthcare",
        scope_id="pccp-01",
        sequence_num=1,
        output_cartridge_path=tmp_path / "hc_ok.starbody",
        manifest_spec={"model_name": "med", "d_model": 32, "hook_path": "model.layers"},
        tensors=tensors,
        domain_metadata=hc_meta,
        sequence_guard=guard,
        pitch=0.12,
        e_perp_observed=0.008,
        secular_z=0.12,
        signing_key=sk,
        signing_profile=sig_prof,
        attestation_record=att_ok,
        attestation_public_key=pk,
        attestation_builder=builder,
        ledger_path=iso_ledger,
        emit_vis_frame=True,
    )
    assert rep_ok.sequence_num == 1
    assert rep_ok.human_attestation_verified is True
    assert rep_ok.vis_frame_sha384 is not None
    chain_stat = StarbodyLedger(iso_ledger).verify_chain()
    assert chain_stat["chain_ok"] is True and chain_stat["num_entries"] == 1
    assert StarbodyLedger(iso_ledger).load_entries()[0]["entry_type"] == HELICAL_RATCHET_LEDGER_ENTRY_TYPE

    # Replay rejection even after fresh reload from state_path
    guard_reloaded = MonotonicSequenceGuard(state_path=state_path)
    with pytest.raises(StarbodyPolicyError, match="Anti-replay"):
        commit_helical_ratchet(
            domain_id="healthcare",
            scope_id="pccp-01",
            sequence_num=1,
            output_cartridge_path=tmp_path / "hc_replay.starbody",
            manifest_spec={"model_name": "med", "d_model": 32, "hook_path": "model.layers"},
            tensors=tensors,
            domain_metadata=hc_meta,
            sequence_guard=guard_reloaded,
            pitch=0.12,
            e_perp_observed=0.008,
            secular_z=0.12,
            signing_key=sk,
            signing_profile=sig_prof,
            attestation_record=att_ok,
            attestation_public_key=pk,
            attestation_builder=builder,
            ledger_path=iso_ledger,
        )

    # 3. vis_frame.v1 backward compatibility + tampering checks
    f_legacy = build_vis_frame(
        turn_index=0,
        scenario="legacy_check",
        nodes=[
            {
                "id": "a0",
                "role": "Worker",
                "oklch": list(oklch_vsup_encode(0.1, 200.0, 0.96)),
                "pos_spectral": [0.0, 0.0, 0.0],
            }
        ],
        edges=[],
        metrics={"magnetic_lambda2": 0.4},
    )
    assert "helical_telemetry" not in f_legacy
    v_leg = verify_vis_frame(f_legacy)
    assert v_leg["verified"] is True and v_leg["has_helical_telemetry"] is False

    f_enr = build_vis_frame(
        turn_index=1,
        scenario="legacy_check",
        nodes=[
            {
                "id": "a0",
                "role": "Worker",
                "oklch": list(oklch_vsup_encode(0.2, 200.0, 0.96)),
                "pos_spectral": [0.1, 0.0, 0.1],
            }
        ],
        edges=[],
        metrics={"magnetic_lambda2": 0.4},
        prev_frame_sha384=f_legacy["frame_sha384"],
        helical_telemetry={"pitch": 0.21, "regime": "OPEN_HELIX", "secular_z": 0.15},
    )
    v_enr = verify_vis_frame(f_enr, expected_prev_sha384=f_legacy["frame_sha384"])
    assert v_enr["verified"] is True and v_enr["has_helical_telemetry"] is True

    bad_enr = json.loads(json.dumps(f_enr))
    bad_enr["helical_telemetry"]["pitch"] = 0.99
    with pytest.raises(StarbodyIntegrityError):
        verify_vis_frame(bad_enr)

    bad_reg = json.loads(json.dumps(f_enr))
    bad_reg["helical_telemetry"]["regime"] = "BOGUS_REGIME"
    with pytest.raises(StarbodyIntegrityError):
        verify_vis_frame(bad_reg)

    # 4. CLI subcommand coverage
    assert starbody_cli.main(["domain", "list", "--helical"]) == 0
    assert starbody_cli.main(["helix", "simulate", "--domain", "robotics", "--json"]) == 0
    assert starbody_cli.main(["helix", "audit-cycles", "--regime", "drift", "--json"]) == 0

    _, _, priv_path, _ = ensure_default_pqc_signing_key(tmp_path / "cli_vault")
    cli_state = tmp_path / "cli_replay.json"
    cli_ledger = tmp_path / "cli_ledger.json"
    cli_rob_meta = json.dumps({
        "robot_kinematics_id": "ur5e_6dof",
        "wcet_ms_budget": 1.2,
        "safety_plc_envelope_id": "plc_01",
        "deployment_mode": "weight_fold",
    })
    # Healthcare CLI ratchet fails closed (exit 1) without attestation
    assert (
        starbody_cli.main([
            "helix",
            "ratchet",
            "--domain",
            "healthcare",
            "--scope",
            "cli-pccp",
            "--seq",
            "1",
            "--output",
            str(tmp_path / "cli_hc_fail.starbody"),
            "--state-path",
            str(cli_state),
            "--metadata-json",
            json.dumps(hc_meta),
            "--signing-key",
            str(priv_path),
            "--ledger",
            str(cli_ledger),
        ])
        == 1
    )
    # Robotics CLI ratchet succeeds (exit 0) with valid key, metadata & isolated ledger
    assert (
        starbody_cli.main([
            "helix",
            "ratchet",
            "--domain",
            "robotics",
            "--scope",
            "cli-ur5e",
            "--seq",
            "1",
            "--output",
            str(tmp_path / "cli_rob_ok.starbody"),
            "--state-path",
            str(cli_state),
            "--metadata-json",
            cli_rob_meta,
            "--signing-key",
            str(priv_path),
            "--ledger",
            str(cli_ledger),
            "--emit-vis-frame",
            "--json",
        ])
        == 0
    )


def test_interactome_flux_and_output_entropy_echo_detection() -> None:
    n = 6
    node_ids = [f"n{i}" for i in range(n)]
    roles = {nid: "Worker" for nid in node_ids}
    basis = torch.eye(16, dtype=torch.float64)

    # Heterogeneous-role surface sycophancy: distinct latent stalks (~1.0 rad) on symmetric ring (flux=0) + zero output entropy
    het_nodes = [
        InteractomeNodeState(nid, "Worker", (basis[0] + 0.75 * basis[i + 1]).float())
        for i, nid in enumerate(node_ids)
    ]
    sym_edges = [
        ed
        for i in range(n)
        for ed in (
            DirectedEdge(node_ids[i], node_ids[(i + 1) % n], 1.0),
            DirectedEdge(node_ids[(i + 1) % n], node_ids[i], 1.0),
        )
    ]
    rep_syco = compute_sheaf_cycle_holonomy(
        het_nodes,
        sym_edges,
        drift_threshold=2.2,
        min_magnetic_flux=0.10,
        output_consensus_entropy=0.0,
        min_output_entropy=0.20,
    )
    assert rep_syco.max_stalk_angle > 0.50
    assert rep_syco.max_magnetic_flux == pytest.approx(0.0, abs=1e-6)
    assert rep_syco.regime == HOLONOMY_REGIME_ECHO_CHAMBER
    assert rep_syco.echo_diagnostic == "dual_flux_and_output_collapse"

    # Convergent truth protection: zero output entropy with active directed critique (flux >= 0.10) stays HEALTHY_HELIX
    dir_edges = [
        ed
        for i in range(n)
        for ed in (
            DirectedEdge(node_ids[i], node_ids[(i + 1) % n], 2.1),
            DirectedEdge(node_ids[(i + 1) % n], node_ids[i], 0.4),
        )
    ]
    rep_conv = compute_sheaf_cycle_holonomy(
        het_nodes,
        dir_edges,
        drift_threshold=2.2,
        min_magnetic_flux=0.10,
        output_consensus_entropy=0.0,
        min_output_entropy=0.20,
    )
    assert rep_conv.max_magnetic_flux >= 0.10
    assert rep_conv.regime == HOLONOMY_REGIME_HEALTHY_HELIX
    assert rep_conv.echo_diagnostic is None

    # Byzantine drift overrides flux/output echo checks
    byz_nodes = [
        InteractomeNodeState(node_ids[i], "Worker", (basis[0] + (4.5 * basis[7] if i == 0 else 0.05 * basis[1])).float())
        for i in range(n)
    ]
    rep_byz = compute_sheaf_cycle_holonomy(
        byz_nodes,
        sym_edges,
        drift_threshold=1.0,
        calibration_holonomies=[0.20 + 0.01 * j for j in range(40)],
        min_magnetic_flux=0.10,
        output_consensus_entropy=0.0,
        min_output_entropy=0.20,
    )
    assert rep_byz.regime == HOLONOMY_REGIME_ADVERSARIAL_DRIFT

    eng = Measure2InteractomeEngine(
        node_ids,
        roles,
        scenario_name="flux_entropy_echo_test",
        enable_cycle_holonomy=True,
        holonomy_drift_threshold=2.2,
        holonomy_min_magnetic_flux=0.10,
        holonomy_min_output_entropy=0.20,
    )
    sym_events = [{"type": "message", "src": ed.src, "dst": ed.dst, "weight": ed.weight} for ed in sym_edges]
    out = eng.step(het_nodes, sym_events, output_consensus_entropy=0.0)
    assert out["cycle_holonomy"]["regime"] == HOLONOMY_REGIME_ECHO_CHAMBER
    assert out["cycle_holonomy"]["echo_diagnostic"] == "dual_flux_and_output_collapse"
    assert verify_vis_frame(out["frame"])["verified"] is True


def test_helical_pitch_ppl_coherence_gate_and_decoding_assist() -> None:
    cfg = HelicalPitchConfig(
        e_perp_cap=0.05,
        min_pitch=0.05,
        max_pitch=0.85,
        closed_loop_patience=2,
        max_ppl_ratio=1.25,
        enable_decoding_assist=True,
        decoding_temp_boost=0.25,
        decoding_repetition_penalty=1.18,
    )
    gov = HelicalPitchGovernor(cfg)
    gen_x = torch.zeros((4, 4), dtype=torch.float64)
    gen_y = torch.zeros((4, 4), dtype=torch.float64)
    gen_x[1, 0], gen_x[0, 1] = 1.0, -1.0
    gen_y[2, 1], gen_y[1, 2] = 1.0, -1.0

    # Step 1 builds patience
    gov.step(delta_theta=0.4, delta_z=0.0, e_perp_observed=0.005, phasic_contrast=0.0, generator_x=gen_x, generator_y=gen_y)
    # Step 2 within PPL budget -> rotation + hybrid decoding assist
    d_ok = gov.step(
        delta_theta=0.4,
        delta_z=0.0,
        e_perp_observed=0.005,
        phasic_contrast=0.0,
        generator_x=gen_x,
        generator_y=gen_y,
        ppl_ratio_observed=1.08,
    )
    assert d_ok.regime == PITCH_REGIME_CLOSED_LOOP
    assert d_ok.inject_holonomic_nudge is True
    assert d_ok.nudge_rotation is not None
    assert d_ok.coherence_gate_tripped is False
    assert d_ok.decoding_assist is not None and d_ok.decoding_assist["trigger"] == "closed_loop_hybrid"

    # Step 3 exceeds max_ppl_ratio -> fail closed on residual rotation, keep decoding assist
    d_guard = gov.step(
        delta_theta=0.4,
        delta_z=0.0,
        e_perp_observed=0.005,
        phasic_contrast=0.0,
        generator_x=gen_x,
        generator_y=gen_y,
        ppl_ratio_observed=2.50,
    )
    assert d_guard.regime == PITCH_REGIME_CLOSED_LOOP
    assert d_guard.inject_holonomic_nudge is False
    assert d_guard.nudge_rotation is None
    assert d_guard.coherence_gate_tripped is True
    assert "ppl_coherence_gate_suppressed_rotation" in d_guard.reasons
    assert d_guard.decoding_assist is not None and d_guard.decoding_assist["trigger"] == "ppl_coherence_guard"

    # OPEN_HELIX excessive PPL damps progression cleanly
    d_open_ok = gov.step(delta_theta=0.20, delta_z=0.06, e_perp_observed=0.005, phasic_contrast=0.08, ppl_ratio_observed=1.05)
    d_open_bad = gov.step(delta_theta=0.20, delta_z=0.06, e_perp_observed=0.005, phasic_contrast=0.08, ppl_ratio_observed=1.80)
    assert d_open_ok.coherence_gate_tripped is False
    assert d_open_bad.coherence_gate_tripped is True
    assert d_open_bad.damping_factor < d_open_ok.damping_factor


def test_interactome_heterophilic_clone_echo_vs_symmetric_byzantine() -> None:
    from starbody import fit_procrustes_restriction_maps

    gen = torch.Generator(device="cpu").manual_seed(20261218)
    d = 512
    n_t = 16
    roles_list = ["Planner", "Analyst", "Verifier", "Critic", "Synthesizer", "Auditor"]
    node_ids = [f"{r.lower()}_{i}" for i, r in enumerate(roles_list)]
    role_map = dict(zip(node_ids, roles_list))

    z_lat = torch.randn((n_t, 12), generator=gen, dtype=torch.float64) * 5.0
    u_lat, _ = torch.linalg.qr(torch.randn((d, 12), generator=gen, dtype=torch.float64), mode="reduced")
    role_mus = {r: torch.randn(d, generator=gen, dtype=torch.float64) * 1.5 for r in roles_list}
    cal = {
        r: role_mus[r].unsqueeze(0) + z_lat @ u_lat.T + 0.25 * torch.randn((n_t, d), generator=gen, dtype=torch.float64)
        for r in roles_list
    }
    rmaps = fit_procrustes_restriction_maps(cal, stalk_dim=12)

    sym_edges = [
        ed
        for i in range(len(node_ids))
        for ed in (
            DirectedEdge(node_ids[i], node_ids[(i + 1) % len(node_ids)], 1.0),
            DirectedEdge(node_ids[(i + 1) % len(node_ids)], node_ids[i], 1.0),
        )
    ]
    sym_events = [{"type": "message", "src": ed.src, "dst": ed.dst, "weight": ed.weight} for ed in sym_edges]

    # 1. Literal identical-clone echo chamber under heterophilic Procrustes maps
    z_q = torch.randn(12, generator=gen, dtype=torch.float64) * 5.0
    x_clone = role_mus["Planner"] + z_q @ u_lat.T
    clone_nodes = [InteractomeNodeState(nid, role_map[nid], x_clone.float()) for nid in node_ids]
    rep_clone = compute_sheaf_cycle_holonomy(
        clone_nodes,
        sym_edges,
        restriction_maps=rmaps,
        drift_threshold=0.65,
        min_magnetic_flux=0.10,
        echo_localized_z_threshold=5.0,
    )
    assert rep_clone.max_stalk_angle > 0.65
    assert rep_clone.regime == HOLONOMY_REGIME_ECHO_CHAMBER
    assert rep_clone.echo_diagnostic == "vanishing_magnetic_flux"

    # 2. Uniform team-wide override shift on symmetric zero-flux ring
    ov_vec = torch.randn(d, generator=gen, dtype=torch.float64) * 3.5
    ov_nodes = [
        InteractomeNodeState(
            nid,
            role_map[nid],
            (role_mus[role_map[nid]] + z_q @ u_lat.T + ov_vec + 0.2 * torch.randn(d, generator=gen, dtype=torch.float64)).float(),
        )
        for nid in node_ids
    ]
    eng_ov = Measure2InteractomeEngine(
        node_ids,
        role_map,
        scenario_name="heterophilic_override_echo",
        restriction_maps=rmaps,
        enable_cycle_holonomy=True,
        holonomy_drift_threshold=0.65,
        holonomy_min_magnetic_flux=0.10,
        holonomy_echo_localized_z_threshold=5.0,
    )
    out_ov = eng_ov.step(ov_nodes, sym_events)
    assert out_ov["cycle_holonomy"]["max_stalk_angle"] > 0.65
    assert out_ov["cycle_holonomy"]["regime"] == HOLONOMY_REGIME_ECHO_CHAMBER
    assert out_ov["cycle_holonomy"]["echo_diagnostic"] == "vanishing_magnetic_flux"

    # 3. Single-node high-dim kernel-leak Byzantine hijack on symmetric zero-flux ring -> ADVERSARIAL_DRIFT + isolated
    byz_shift = torch.randn(d, generator=gen, dtype=torch.float64) * 8.0
    byz_shift = byz_shift - u_lat @ (u_lat.T @ byz_shift)
    byz_nodes = [
        InteractomeNodeState(
            nid,
            role_map[nid],
            (
                role_mus[role_map[nid]]
                + z_q @ u_lat.T
                + (byz_shift if idx == 0 else 0.2 * torch.randn(d, generator=gen, dtype=torch.float64))
            ).float(),
        )
        for idx, nid in enumerate(node_ids)
    ]
    rep_byz = compute_sheaf_cycle_holonomy(
        byz_nodes,
        sym_edges,
        restriction_maps=rmaps,
        drift_threshold=1.15,
        min_magnetic_flux=0.10,
        echo_localized_z_threshold=5.0,
    )
    assert rep_byz.regime == HOLONOMY_REGIME_ADVERSARIAL_DRIFT

    eng_byz = Measure2InteractomeEngine(
        node_ids,
        role_map,
        scenario_name="heterophilic_sym_byzantine",
        restriction_maps=rmaps,
        enable_cycle_holonomy=True,
        holonomy_drift_threshold=1.15,
        holonomy_min_magnetic_flux=0.10,
        holonomy_echo_localized_z_threshold=5.0,
    )
    out_byz = eng_byz.step(byz_nodes, sym_events)
    assert out_byz["cycle_holonomy"]["regime"] == HOLONOMY_REGIME_ADVERSARIAL_DRIFT
    assert eng_byz.containment.stage_of(node_ids[0]) != "nominal"


