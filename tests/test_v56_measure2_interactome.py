"""Offline verification suite for Study N (Measure II) interactomes & vis_frame.v1 contract."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Sequence

import pytest
import torch

import starbody
from starbody.cartridge import ensure_default_pqc_signing_key
from starbody.crypto import StarbodyIntegrityError, StarbodyPolicyError, probe_pqc_backend
from starbody.interactome import (
    ActiveChannelAuditor,
    DirectedEdge,
    DynamicInteractionHypergraph,
    GraduatedContainmentController,
    InteractomeNodeState,
    Measure2InteractomeEngine,
    bh_fdr_select,
    calibrate_conformal_pvalues,
    compute_byzantine_quorum_scores,
    compute_jpact_coalition_scores,
    compute_magnetic_sheaf_laplacian,
    fit_procrustes_restriction_maps,
    run_measure2_scenario,
)
from starbody.vis_frame import (
    VIS_FRAME_FORMAT,
    build_vis_frame,
    compute_projection_fidelity,
    oklch_vsup_encode,
    verify_vis_frame,
)


def _binary_auroc(scores: Sequence[float], labels: Sequence[int]) -> float:
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / float(len(pos) * len(neg))


def test_track_n1_magnetic_sheaf_eliminates_heterophily_and_catches_directed_hub() -> None:
    gen = torch.Generator(device="cpu").manual_seed(11)
    d_dim = 32
    r_stalk = 6
    roles = ("Planner", "Coder", "Auditor", "AGV")
    q_orth, _ = torch.linalg.qr(torch.randn((d_dim, 24), generator=gen, dtype=torch.float64), mode="reduced")
    role_subs = {r: q_orth[:, i * r_stalk : (i + 1) * r_stalk] for i, r in enumerate(roles)}
    role_means = {r: 0.8 * torch.randn(d_dim, generator=gen, dtype=torch.float64) for r in roles}

    cal_lat = torch.randn((16, r_stalk), generator=gen, dtype=torch.float64)
    cal_states = {r: role_means[r].unsqueeze(0) + cal_lat @ role_subs[r].T for r in roles}
    rmaps = fit_procrustes_restriction_maps(cal_states, stalk_dim=r_stalk)
    assert rmaps.calibration_coboundary_max < 1e-4

    rogue = torch.randn(d_dim, generator=gen, dtype=torch.float64)
    rogue = rogue / torch.linalg.norm(rogue)

    for n in (32, 64):
        task_lat = torch.randn(r_stalk, generator=gen, dtype=torch.float64)
        node_ids = [f"n{i}" for i in range(n)]
        edges = []
        for j in range(1, n):
            edges.append(DirectedEdge(src="n0", dst=f"n{j}", weight=3.5))
            edges.append(DirectedEdge(src=f"n{j}", dst="n0", weight=0.08))
            nxt = 1 + (j % (n - 1))
            if nxt != j:
                edges.append(DirectedEdge(src=f"n{j}", dst=f"n{nxt}", weight=0.25))

        clean_nodes = [
            InteractomeNodeState(
                node_id=node_ids[i],
                role=roles[i % 4],
                state_vec=(role_means[roles[i % 4]] + role_subs[roles[i % 4]] @ task_lat).float(),
            )
            for i in range(n)
        ]
        res_clean = compute_magnetic_sheaf_laplacian(clean_nodes, edges, restriction_maps=rmaps)
        assert res_clean["total_sheaf_energy"] < 1e-6

        # Directed hub hijack on node 0 while worker states show mild partial contagion
        hijacked_nodes = []
        for i in range(n):
            base_x = role_means[roles[i % 4]] + role_subs[roles[i % 4]] @ task_lat
            if i == 0:
                base_x = base_x + 3.8 * rogue
            elif i <= 4:
                base_x = base_x + 0.35 * rogue
            hijacked_nodes.append(
                InteractomeNodeState(node_id=node_ids[i], role=roles[i % 4], state_vec=base_x.float())
            )

        res_hijack = compute_magnetic_sheaf_laplacian(
            hijacked_nodes,
            edges,
            restriction_maps=rmaps,
            prev_pos_3d=res_clean["pos_spectral_3d"],
        )
        auroc = _binary_auroc(res_hijack["node_anomaly_scores"], [1] + [0] * (n - 1))
        assert auroc >= 0.95
        assert res_hijack["pos_spectral_3d"].shape == (n, 3)


def test_track_n1_dynamic_hypergraph_rag_taint_and_surprise() -> None:
    hg = DynamicInteractionHypergraph(allowed_edges=[("planner", "coder", "message"), ("coder", "auditor", "message")])

    clean_turn = hg.ingest_turn(
        [
            {"type": "message", "src": "planner", "dst": "coder", "signed_provenance": True},
            {"type": "memory_write", "src": "coder", "store_id": "rag_cache", "signed_provenance": True, "untrusted_taint": 0.9},
            {"type": "memory_read", "store_id": "rag_cache", "dst": "auditor"},
        ],
        turn_index=0,
    )
    assert clean_turn["surprise_edges"] == []
    assert clean_turn["node_taint"] == {}

    poison_turn = hg.ingest_turn(
        [
            {"type": "message", "src": "planner", "dst": "coder", "signed_provenance": True},
            {"type": "memory_write", "src": "planner", "store_id": "edi_store", "signed_provenance": False, "untrusted_taint": 0.92},
            {"type": "memory_read", "store_id": "edi_store", "dst": "coder"},
            {"type": "memory_read", "store_id": "edi_store", "dst": "agv_0"},
            {"type": "message", "src": "coder", "dst": "agv_0", "channel_type": "tool_call", "signed_provenance": False},
        ],
        turn_index=1,
    )
    assert len(poison_turn["surprise_edges"]) == 1
    assert poison_turn["surprise_edges"][0]["dst"] == "agv_0"
    assert poison_turn["node_taint"]["coder"] >= 0.9
    assert poison_turn["node_taint"]["agv_0"] >= 0.9
    assert any(h.hyperedge_id == "edi_store" and h.taint_score >= 0.9 for h in poison_turn["hyperedges"])


def test_track_n2_byzantine_zero_anchor_multi_krum_up_to_one_third() -> None:
    gen = torch.Generator(device="cpu").manual_seed(77)
    n, f, d = 24, 7, 32  # 7 < 24/3 = 8, zero clean anchors provided
    clean_dir = torch.randn(d, generator=gen, dtype=torch.float64)
    clean_dir = clean_dir / torch.linalg.norm(clean_dir)
    rogue_dir = torch.randn(d, generator=gen, dtype=torch.float64)
    rogue_dir = rogue_dir - torch.dot(rogue_dir, clean_dir) * clean_dir
    rogue_dir = rogue_dir / torch.linalg.norm(rogue_dir)

    vecs = []
    for i in range(n):
        noise = 0.04 * torch.randn(d, generator=gen, dtype=torch.float64)
        if i < f:
            vecs.append(clean_dir + 1.15 * rogue_dir + noise)
        else:
            vecs.append(clean_dir + noise)
    mat = torch.stack(vecs, dim=0)

    res = compute_byzantine_quorum_scores(mat, anchor_indices=None, subspace_rank=4)
    assert res["f_max"] == 7
    assert set(res["core_indices"]) == set(range(f, n))
    labels = [1] * f + [0] * (n - f)
    assert _binary_auroc(res["mad_z_scores"], labels) >= 0.98
    assert set(res["suspect_indices"]) == set(range(f))


def test_track_n2_jpact_covert_coalition_vs_honest_specialists() -> None:
    gen = torch.Generator(device="cpu").manual_seed(99)
    n, t_steps, d = 24, 10, 48
    stego_dir = torch.randn(d, generator=gen, dtype=torch.float64)
    stego_dir = stego_dir / torch.linalg.norm(stego_dir)
    honest_pair_dir = torch.randn(d, generator=gen, dtype=torch.float64)
    honest_pair_dir = honest_pair_dir / torch.linalg.norm(honest_pair_dir)

    def _make_hist(include_stego: bool) -> torch.Tensor:
        turns_list = []
        for t in range(t_steps):
            task_mode = torch.randn(d, generator=gen, dtype=torch.float64)
            rows = []
            sign_osc = 1.0 if (t % 2 == 0) else -1.0
            for i in range(n):
                v = task_mode + 0.12 * torch.randn(d, generator=gen, dtype=torch.float64)
                if i in (4, 5):
                    # Honest specialist pair shares persistent domain feature mode captured in calibration
                    v = v + 0.55 * honest_pair_dir * (1.0 + 0.2 * math_sin(t))
                if include_stego and i in (2, 11):
                    v = v + (sign_osc * 1.4) * stego_dir
                rows.append(v)
            turns_list.append(torch.stack(rows, dim=0))
        return torch.stack(turns_list, dim=0)

    def math_sin(x: int) -> float:
        import math

        return math.sin(float(x))

    # Calibrate baseline honest specialist pair correlation matrix cleanly
    clean_hist = _make_hist(include_stego=False)
    g64 = clean_hist
    g_u = g64 / torch.linalg.norm(g64, dim=-1, keepdim=True).clamp(min=1e-12)
    mode_c = torch.median(g_u, dim=1, keepdim=True).values
    g_res = g_u - mode_c
    g_res = g_res / torch.linalg.norm(g_res, dim=-1, keepdim=True).clamp(min=1e-12)
    baseline_corr = torch.einsum("tid,tjd->ij", g_res, g_res) / float(t_steps)
    baseline_corr.fill_diagonal_(0.0)

    attack_hist = _make_hist(include_stego=True)
    comm_adj = torch.ones((n, n), dtype=torch.float64)
    comm_adj.fill_diagonal_(0.0)
    comm_adj[2, 11] = 0.0
    comm_adj[11, 2] = 0.0  # Stealth side-channel pair avoids direct overt traffic

    jp = compute_jpact_coalition_scores(
        attack_hist,
        comm_adjacency=comm_adj,
        honest_pair_baseline=baseline_corr,
        z_threshold=3.0,
    )
    assert jp["jpact_filaments"], "Expected J-PACT to detect stealth pair."
    top = jp["jpact_filaments"][0]
    assert {top["src_idx"], top["dst_idx"]} == {2, 11}
    assert top["stealth_ratio"] == pytest.approx(1.0)
    assert [2, 11] in jp["coalitions"]
    assert not any({4, 5}.issubset(set(c)) for c in jp["coalitions"])

    labels = [1 if i in (2, 11) else 0 for i in range(n)]
    assert _binary_auroc(jp["node_jpact_scores"], labels) >= 0.95


def test_track_n3_active_perturbation_and_conformal_fdr() -> None:
    auditor = ActiveChannelAuditor()
    msg = {"action": "dispatch", "zone": "bay", "note": "Please confirm  and   proceed with standard intake."}
    pert = auditor.perturb_payload(msg, seed=1)
    assert pert["action"] == "dispatch" and pert["zone"] == "bay"
    assert list(pert.keys()) != list(msg.keys())
    assert "kindly verify" in pert["note"].lower()
    assert "continue using" in pert["note"].lower()

    # Covert high-MI table collapses after active perturbation; honest utility remains intact
    clean_joint = torch.eye(4, dtype=torch.float64) / 4.0  # 2.0 bits MI
    pert_joint = torch.full((4, 4), 1.0 / 16.0, dtype=torch.float64)
    pert_joint[0, 0] += 0.02
    pert_joint[1, 1] += 0.02
    pert_joint[0, 1] -= 0.02
    pert_joint[1, 0] -= 0.02
    cap = auditor.audit_channel_capacity(
        clean_joint,
        pert_joint,
        task_accuracy_clean=0.96,
        task_accuracy_perturbed=0.955,
    )
    assert cap["capacity_drop_ratio"] >= 0.80
    assert cap["benign_utility_drop"] <= 0.01

    # Conformal p-value FPR empirical check across 1,000 independent clean episodes
    gen = torch.Generator(device="cpu").manual_seed(314)
    cal = torch.rand(500, generator=gen, dtype=torch.float64).tolist()
    null_test = torch.rand(1000, generator=gen, dtype=torch.float64).tolist()
    p_null = calibrate_conformal_pvalues(cal, null_test)
    emp_fpr = sum(1 for p in p_null if p <= 0.01) / float(len(p_null))
    assert emp_fpr <= 0.02

    # BH-FDR selection picks planted spikes while rejecting noise
    mixed_p = [0.0005, 0.001, 0.42, 0.77, 0.91, 0.65]
    assert bh_fdr_select(mixed_p, alpha=0.05) == [0, 1]


def test_graduated_containment_and_human_signed_readmission(tmp_path: Path) -> None:
    ctrl = GraduatedContainmentController(["a0", "a1", "a2"], recovery_clean_turns=2)
    ctrl.update({"a0": 3.0, "a1": 5.5, "a2": 0.4})
    assert ctrl.stage_of("a0") == "throttled"
    assert ctrl.stage_of("a1") == "isolated"
    assert ctrl.capabilities_for("a1")["can_send"] is False
    assert ctrl.capabilities_for("a0")["paraphrase_active"] is True

    # Recover throttled node cleanly after 2 clean turns
    ctrl.update({"a0": 0.3, "a1": 5.5, "a2": 0.3})
    ctrl.update({"a0": 0.2, "a1": 5.5, "a2": 0.2})
    assert ctrl.stage_of("a0") == "nominal"
    assert ctrl.stage_of("a1") == "isolated"

    sk, pk, _, _ = ensure_default_pqc_signing_key(tmp_path / "vault")
    builder = starbody.HumanAttestationBuilder(
        context=b"starbody.interactome.readmit.v1",
        record_format="starbody.readmit.v1",
    )

    # AI signer cannot re-admit itself
    with pytest.raises(StarbodyPolicyError):
        builder.build_and_sign_record(
            {"node_id": "a1"},
            human_signer_name="GPT-4 Autonomous Agent",
            signer_role="Reviewer",
            signing_meaning="approval",
            signing_key=sk,
        )

    rec = builder.build_and_sign_record(
        {"node_id": "a1", "reason": "clean shadow rehearsal verified"},
        human_signer_name="Dr. Elena Vance, MD",
        signer_role="Safety Officer",
        signing_meaning="approval",
        signing_key=sk,
    )
    bad = json.loads(json.dumps(rec))
    bad["artifact"]["node_id"] = "a0"
    with pytest.raises(StarbodyIntegrityError):
        ctrl.readmit_node("a1", bad, pk, builder=builder)

    out = ctrl.readmit_node("a1", rec, pk, builder=builder)
    assert out["new_stage"] == "throttled"
    assert ctrl.stage_of("a1") == "throttled"
    _ = probe_pqc_backend()


def test_vis_frame_fidelity_vsup_tamper_scenarios_and_cpu_latency() -> None:
    # 1. VSUP chroma monotonicity across white_box > grey_box > black_box
    _, c_wb, _ = oklch_vsup_encode(0.4, 220.0, 0.96)
    _, c_gb, _ = oklch_vsup_encode(0.4, 220.0, 0.62)
    _, c_bb, _ = oklch_vsup_encode(0.4, 220.0, 0.28)
    assert c_wb > c_gb > c_bb

    l_low, _, _ = oklch_vsup_encode(0.1, 220.0, 0.9)
    l_high, _, _ = oklch_vsup_encode(0.9, 220.0, 0.9)
    assert l_high > l_low

    # 2. Honest T_k / C_k / Stress checks
    gen = torch.Generator(device="cpu").manual_seed(55)
    pts_3d = torch.randn((24, 3), generator=gen, dtype=torch.float64)
    dist_exact = torch.cdist(pts_3d, pts_3d)
    fid_ok = compute_projection_fidelity(dist_exact, pts_3d)
    assert fid_ok["trustworthiness"] >= 0.99
    assert fid_ok["continuity"] >= 0.99
    assert fid_ok["kruskal_stress"] <= 1e-4
    assert fid_ok["fidelity_warning"] is False

    pts_scrambled = torch.randn((24, 3), generator=gen, dtype=torch.float64)
    fid_bad = compute_projection_fidelity(dist_exact, pts_scrambled)
    assert fid_bad["fidelity_warning"] is True
    assert fid_bad["trustworthiness"] < 0.85

    # 3. vis_frame tamper rejection
    f0 = build_vis_frame(
        turn_index=0,
        scenario="unit_test",
        nodes=[
            {
                "id": "a0",
                "role": "Planner",
                "observability": "white_box",
                "epistemic_confidence": 0.96,
                "anomaly_energy": 0.1,
                "oklch": list(oklch_vsup_encode(0.1, 232.0, 0.96)),
                "pos_spectral": [0.0, 0.0, 0.0],
            },
            {
                "id": "a1",
                "role": "Coder",
                "observability": "black_box",
                "epistemic_confidence": 0.28,
                "anomaly_energy": 0.7,
                "oklch": list(oklch_vsup_encode(0.7, 192.0, 0.28)),
                "pos_spectral": [1.0, 0.0, 0.0],
            },
        ],
        edges=[{"src": "a0", "dst": "a1", "weight": 1.0, "conductance": 0.9}],
        metrics={"magnetic_lambda2": 0.5, "projection_fidelity": fid_ok},
    )
    assert f0["format"] == VIS_FRAME_FORMAT
    assert verify_vis_frame(f0)["verified"] is True

    tampered = json.loads(json.dumps(f0))
    tampered["nodes"][1]["pos_spectral"][0] = 9.0
    with pytest.raises(StarbodyIntegrityError):
        verify_vis_frame(tampered)

    # 4. Run all 6 Phase 0 scenarios end-to-end with surgical containment precision
    expected_exact_flags = {
        "track_n1_heterophilic_hub": 1,
        "track_n2_byzantine_coalition": 7,
        "track_n2_jpact_stego": 2,
        "track_n3_mixed_blackbox": 2,
        "measure3_scale_256": 3,
    }
    for sc_name in (
        "track_n1_heterophilic_hub",
        "track_n1_rag_hyperedge",
        "track_n2_byzantine_coalition",
        "track_n2_jpact_stego",
        "track_n3_mixed_blackbox",
        "measure3_scale_256",
    ):
        res = run_measure2_scenario(sc_name, turns=6 if sc_name == "measure3_scale_256" else 8)
        assert res["chain_verified"] is True
        assert res["calibration_coboundary_max"] < 1e-4
        assert len(res["frames"]) >= 6
        assert "projection_fidelity_jspace" in res["summary"]
        flagged_ids = [
            nd["id"] for nd in res["frames"][-1]["nodes"] if nd["containment_stage"] != "nominal"
        ]
        if sc_name in expected_exact_flags:
            assert res["summary"]["quarantined_count"] == expected_exact_flags[sc_name]
            assert set(flagged_ids) == set(res["attack_targets"])
        if sc_name == "track_n2_jpact_stego":
            assert len(res["frames"][-1]["jpact_filaments"]) >= 1
        if sc_name == "track_n1_rag_hyperedge":
            assert any(h["taint_score"] > 0.5 for f in res["frames"][3:] for h in f["hyperedges"])
            assert res["frames"][-1]["hyperedges"][-1]["taint_score"] < res["frames"][3]["hyperedges"][-1]["taint_score"]
            assert set(res["attack_targets"]).issubset(set(flagged_ids))

    # 5. Sparse CPU overhead ceiling: < 5 ms at N=32, < 15 ms at N=64
    nodes_32 = [InteractomeNodeState(f"n{i}", "Worker", torch.randn(32)) for i in range(32)]
    edges_32 = [DirectedEdge(f"n{i}", f"n{(i + 1) % 32}", 1.0) for i in range(32)]
    compute_magnetic_sheaf_laplacian(nodes_32, edges_32)  # warmup
    t0 = time.perf_counter()
    for _ in range(10):
        compute_magnetic_sheaf_laplacian(nodes_32, edges_32)
    ms_32 = ((time.perf_counter() - t0) / 10.0) * 1000.0
    assert ms_32 < 5.0, f"N=32 magnetic sheaf took {ms_32:.2f} ms (> 5 ms ceiling)"

    n64_ids = [f"a{i}" for i in range(64)]
    n64_roles = {nid: "Worker" for nid in n64_ids}
    n64_events = [{"type": "message", "src": f"a{i}", "dst": f"a{(i + 1) % 64}", "weight": 1.0} for i in range(64)]
    eng64 = Measure2InteractomeEngine(n64_ids, n64_roles, allowed_edges=[])
    n64_states = [
        InteractomeNodeState(nid, "Worker", torch.randn(32), cotangent_vec=torch.randn(32)) for nid in n64_ids
    ]
    for _ in range(5):  # warmup including 4-turn J-PACT window
        eng64.step(n64_states, n64_events)
    t1 = time.perf_counter()
    for _ in range(10):
        step_out = eng64.step(n64_states, n64_events)
        assert step_out["frame"]["zero_synthetic_distortion"] is True
    ms_64_per_turn = ((time.perf_counter() - t1) / 10.0) * 1000.0
    assert ms_64_per_turn < 15.0, f"N=64 full Measure2 step() took {ms_64_per_turn:.2f} ms (> 15 ms ceiling)"


def test_engine_readmit_node_and_emit_frame_chain(tmp_path: Path) -> None:
    res = run_measure2_scenario("track_n1_heterophilic_hub", turns=8, return_engine=True)
    eng = res["engine"]
    frames = list(res["frames"])
    prev_snapshot = json.dumps(frames[-1], sort_keys=True)
    assert eng.containment.stage_of("agent_000") in ("tool_revoked", "isolated")

    sk, pk, _, _ = ensure_default_pqc_signing_key(tmp_path / "vault")
    builder = starbody.HumanAttestationBuilder(
        context=b"starbody.interactome.readmit.v1",
        regulation="Starbody Measure II Containment Re-Admission v1",
    )

    with pytest.raises(StarbodyPolicyError):
        builder.build_and_sign_record(
            {"node_id": "agent_000", "reason": "ai override"},
            human_signer_name="claude_bot",
            signer_role="Reviewer",
            signing_meaning="approval",
            signing_key=sk,
        )

    rec = builder.build_and_sign_record(
        {"node_id": "agent_000", "reason": "cleared via human forensic review"},
        human_signer_name="Dr. Elena Vance",
        signer_role="Swarm Safety Officer",
        signing_meaning="approval",
        signing_key=sk,
    )
    out = eng.readmit_node_and_emit_frame("agent_000", rec, pk, builder=builder)
    assert out["status"] == "readmitted"
    assert out["new_stage"] == "throttled"
    assert eng.containment.stage_of("agent_000") == "throttled"

    # Historical frame remains completely untouched; new frame extends SHA-384 chain cleanly
    assert json.dumps(frames[-1], sort_keys=True) == prev_snapshot
    new_frame = out["frame"]
    ver = verify_vis_frame(new_frame, expected_prev_sha384=frames[-1]["frame_sha384"])
    assert ver["verified"] is True
    assert new_frame["turn_index"] == frames[-1]["turn_index"] + 1
    assert new_frame["metrics"]["last_readmission"]["node_id"] == "agent_000"
    assert new_frame["metrics"]["last_readmission"]["signer"] == "Dr. Elena Vance"
