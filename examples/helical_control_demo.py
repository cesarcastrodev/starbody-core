#!/usr/bin/env python3
"""
Deterministic, Self-Contained Open-Helix Geometry & Control Demo (`v5.7.0`).

Demonstrates all four Open-Helix primitives in isolated temporary storage (zero
external downloads, zero mutation of historical `ledger_smp_v1.json`):
  1. Closed-loop collapse detection + holonomic SO(k) commutator escape with exact
     L2 activation norm preservation.
  2. Stable Open-Helix trajectory held inside the Conjunctive Dual-Barrier CBF band
     with adaptive damping and external secular accumulation.
  3. Upper E_perp unraveling hard block + regulated `healthcare` ratchet gated by
     HumanAttestationBuilder, MonotonicSequenceGuard, and isolated StarbodyLedger.
  4. Multi-agent Measure II sheaf cycle holonomy separating ECHO_CHAMBER, HEALTHY_HELIX,
     and ADVERSARIAL_DRIFT into GraduatedContainmentController and chained `vis_frame.v1`.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from starbody import (  # noqa: E402
    HELICAL_RATCHET_ATTESTATION_CONTEXT,
    HELICAL_RATCHET_RECORD_FORMAT,
    DirectedEdge,
    HelicalPitchConfig,
    HelicalPitchGovernor,
    HolonomicCycleKnob,
    HumanAttestationBuilder,
    InteractomeNodeState,
    Measure2InteractomeEngine,
    MonotonicSequenceGuard,
    StarbodyLedger,
    StarbodyPolicyError,
    build_ratchet_attestation_payload,
    commit_helical_ratchet,
    compute_sheaf_cycle_holonomy,
    compute_tensors_sha384,
    ensure_default_pqc_signing_key,
    probe_pqc_backend,
    synthesize_holonomic_commutator,
    verify_vis_frame,
)


def main() -> int:
    torch.manual_seed(20261214)
    print("=== Starbody Core v5.7.0 | Open-Helix Control Architecture Demo ===")

    # Non-commuting skew-symmetric generators X, Y in so(4) and orthonormal basis U in R^{32x4}
    gen = torch.Generator(device="cpu").manual_seed(7)
    u_par, _ = torch.linalg.qr(torch.randn((32, 4), generator=gen, dtype=torch.float64), mode="reduced")
    x_gen = torch.zeros((4, 4), dtype=torch.float64)
    y_gen = torch.zeros((4, 4), dtype=torch.float64)
    x_gen[0, 1], x_gen[1, 0] = 1.0, -1.0
    y_gen[1, 2], y_gen[2, 1] = 1.0, -1.0

    # [1/4] Closed-loop collapse detection & SO(k) holonomic escape
    cfg = HelicalPitchConfig.from_domain_profile("robotics")
    gov = HelicalPitchGovernor(cfg)
    d0 = gov.step(delta_theta=0.25, delta_z=0.0, e_perp_observed=0.004, phasic_contrast=0.005, generator_x=x_gen, generator_y=y_gen)
    d1 = gov.step(delta_theta=0.25, delta_z=0.0, e_perp_observed=0.004, phasic_contrast=0.005, generator_x=x_gen, generator_y=y_gen)
    assert d1.regime == "CLOSED_LOOP" and d1.inject_holonomic_nudge and d1.nudge_rotation is not None

    knob = HolonomicCycleKnob({4: u_par}, {4: x_gen}, {4: y_gen}, mode="exact_4stroke")
    h_in = torch.randn((4, 32), generator=gen, dtype=torch.float64)
    h_out, hol_rep = knob.apply_to_hidden(4, h_in, d1.nudge_theta, d1.nudge_theta)
    norm_delta = float(torch.max(torch.abs(torch.linalg.norm(h_out, dim=-1) - torch.linalg.norm(h_in, dim=-1))).item())
    print(
        f"[1/4] Closed-Loop Escape: regime={d1.regime} -> nudge_theta={d1.nudge_theta:.4f} | "
        f"ortho_err={hol_rep.orthogonality_error:.2e} | det={hol_rep.determinant:.6f} | L2_norm_delta={norm_delta:.2e}"
    )

    # [2/4] Stable Open-Helix trajectory with adaptive damping
    open_steps = []
    for step_i, (e_obs, unc) in enumerate([(0.006, 0.05), (0.011, 0.25), (0.018, 0.65)]):
        dec = gov.step(delta_theta=0.22, delta_z=0.055, e_perp_observed=e_obs, uncertainty=unc, layer_idx=4)
        open_steps.append(dec)
        assert dec.regime == "OPEN_HELIX" and dec.safe
    print(
        f"[2/4] Open-Helix Band (pitch~{open_steps[-1].pitch:.3f} in [{cfg.min_pitch},{cfg.max_pitch}]): "
        f"dampings={[round(d.damping_factor, 3) for d in open_steps]} | secular_z={gov.state.secular_z:.4f}"
    )

    # [3/4] E_perp unraveling block + Healthcare human-attested ratchet + replay rejection
    d_unr = gov.step(delta_theta=0.20, delta_z=0.04, e_perp_observed=cfg.e_perp_cap + 0.015)
    assert d_unr.regime == "UNRAVELED" and not d_unr.safe and d_unr.applied_delta_z == 0.0

    with tempfile.TemporaryDirectory(prefix="starbody_helix_demo_") as tmp_dir:
        tmp = Path(tmp_dir)
        sk, pk, _, _ = ensure_default_pqc_signing_key(tmp / "vault")
        sig_prof = "hybrid-cnsa-2.0" if probe_pqc_backend().get("can_sign", False) else "ed25519-v2"
        replay_guard = MonotonicSequenceGuard(state_path=tmp / "replay.json")
        ratchet_ledger = tmp / "helix_ratchet_ledger.json"

        delta_tensors = {
            "layer_4.u_parallel": u_par.to(torch.float32).contiguous(),
            "layer_4.a_skew": (0.12 * (x_gen @ y_gen - y_gen @ x_gen)).to(torch.float32).contiguous(),
        }
        hc_meta = {
            "pccp_id": "PCCP-HELIX-01",
            "intended_use_scope": "bounded_triage_telemetry_only",
            "clinical_qa_signer": "Dr. Elena Vance, MD",
            "qms_version": "ISO13485-2026.1",
        }
        hc_manifest = {"model_name": "clinical-helix-demo", "d_model": 32, "hook_path": "model.layers"}

        blocked_unattested = False
        try:
            commit_helical_ratchet(
                domain_id="healthcare",
                scope_id="pccp-triage",
                sequence_num=1,
                output_cartridge_path=tmp / "blocked.starbody",
                manifest_spec=hc_manifest,
                tensors=delta_tensors,
                domain_metadata=hc_meta,
                sequence_guard=replay_guard,
                pitch=0.14,
                e_perp_observed=0.009,
                secular_z=gov.state.secular_z,
                signing_key=sk,
                signing_profile=sig_prof,
                ledger_path=ratchet_ledger,
            )
        except StarbodyPolicyError:
            blocked_unattested = True
        assert blocked_unattested

        att_builder = HumanAttestationBuilder(
            context=HELICAL_RATCHET_ATTESTATION_CONTEXT,
            regulation="Starbody Helical Ratchet Governance (healthcare)",
            record_format=HELICAL_RATCHET_RECORD_FORMAT,
        )
        delta_sha = compute_tensors_sha384(delta_tensors)
        att_payload = build_ratchet_attestation_payload(
            domain_id="healthcare",
            scope_id="pccp-triage",
            sequence_num=1,
            pitch=0.14,
            e_perp_observed=0.009,
            secular_z=gov.state.secular_z,
            delta_sha384=delta_sha,
        )
        att_rec = att_builder.build_and_sign_record(
            att_payload,
            human_signer_name="Dr. Elena Vance, MD",
            signer_role="Clinical QA Reviewer",
            signing_meaning="approval",
            signing_key=sk,
        )
        rep = commit_helical_ratchet(
            domain_id="healthcare",
            scope_id="pccp-triage",
            sequence_num=1,
            output_cartridge_path=tmp / "hc_ratchet_seq1.starbody",
            manifest_spec=hc_manifest,
            tensors=delta_tensors,
            domain_metadata=hc_meta,
            sequence_guard=replay_guard,
            pitch=0.14,
            e_perp_observed=0.009,
            secular_z=gov.state.secular_z,
            signing_key=sk,
            signing_profile=sig_prof,
            attestation_record=att_rec,
            attestation_public_key=pk,
            attestation_builder=att_builder,
            ledger_path=ratchet_ledger,
            emit_vis_frame=True,
        )
        ledger_ok = StarbodyLedger(ratchet_ledger).verify_chain()["chain_ok"]
        replay_blocked = False
        try:
            commit_helical_ratchet(
                domain_id="healthcare",
                scope_id="pccp-triage",
                sequence_num=1,
                output_cartridge_path=tmp / "replay.starbody",
                manifest_spec=hc_manifest,
                tensors=delta_tensors,
                domain_metadata=hc_meta,
                sequence_guard=replay_guard,
                pitch=0.14,
                e_perp_observed=0.009,
                secular_z=gov.state.secular_z,
                signing_key=sk,
                signing_profile=sig_prof,
                attestation_record=att_rec,
                attestation_public_key=pk,
                attestation_builder=att_builder,
                ledger_path=ratchet_ledger,
            )
        except StarbodyPolicyError:
            replay_blocked = True
        assert ledger_ok and replay_blocked
        print(
            f"[3/4] Unravel Block + Healthcare Ratchet: unraveled_safe={d_unr.safe} | unattested_blocked=True | "
            f"signed_commit_seq={rep.sequence_num} | ledger_chain_ok={ledger_ok} | replay_blocked={replay_blocked}"
        )

    # [4/4] Multi-agent sheaf cycle holonomy separation & containment + vis_frame chain
    node_ids = [f"n{i}" for i in range(6)]
    roles = {nid: "Worker" for nid in node_ids}
    e0 = torch.eye(12, dtype=torch.float64)[0]
    e1 = torch.eye(12, dtype=torch.float64)[1]
    e2 = torch.eye(12, dtype=torch.float64)[2]

    echo_nodes = [InteractomeNodeState(nid, "Worker", e0.float()) for nid in node_ids]
    echo_edges = [
        ep
        for i in range(6)
        for ep in (
            DirectedEdge(node_ids[i], node_ids[(i + 1) % 6], 1.0),
            DirectedEdge(node_ids[(i + 1) % 6], node_ids[i], 1.0),
        )
    ]
    rep_echo = compute_sheaf_cycle_holonomy(echo_nodes, echo_edges)

    helix_nodes = []
    helix_edges = []
    for i, nid in enumerate(node_ids):
        ang = 0.22 * math.sin(2.0 * math.pi * i / 6.0)
        v = (math.cos(ang) * e0 + math.sin(ang) * e1).float()
        helix_nodes.append(InteractomeNodeState(nid, "Worker", v))
        helix_edges.append(DirectedEdge(nid, node_ids[(i + 1) % 6], 1.3))
        helix_edges.append(DirectedEdge(node_ids[(i + 1) % 6], nid, 0.85))
    rep_helix = compute_sheaf_cycle_holonomy(helix_nodes, helix_edges)

    engine = Measure2InteractomeEngine(node_ids, roles, scenario_name="helix_demo", enable_cycle_holonomy=True)
    drift_nodes = []
    drift_events = []
    for i, nid in enumerate(node_ids):
        v = (e0 + 2.6 * e2) if i == 0 else (e0 + 0.05 * e1 * i)
        drift_nodes.append(InteractomeNodeState(nid, "Worker", v.float()))
        drift_events.append({"type": "message", "src": nid, "dst": node_ids[(i + 1) % 6], "weight": 4.0 if i == 0 else 1.0})
        drift_events.append({"type": "message", "src": node_ids[(i + 1) % 6], "dst": nid, "weight": 0.1 if i == 0 else 1.0})
    step_drift = engine.step(drift_nodes, drift_events)
    ver_f = verify_vis_frame(step_drift["frame"])
    flagged = [nd["id"] for nd in step_drift["frame"]["nodes"] if nd["containment_stage"] != "nominal"]
    print(
        f"[4/4] Sheaf Cycle Holonomy: ECHO={rep_echo.regime} ({rep_echo.max_holonomy_angle:.4f}) | "
        f"HELIX={rep_helix.regime} ({rep_helix.max_holonomy_angle:.4f}) | "
        f"DRIFT={step_drift['cycle_holonomy']['regime']} ({step_drift['cycle_holonomy']['max_holonomy_angle']:.4f}) -> "
        f"flagged={flagged} | vis_frame_verified={ver_f['verified']} (has_helical={ver_f['has_helical_telemetry']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
