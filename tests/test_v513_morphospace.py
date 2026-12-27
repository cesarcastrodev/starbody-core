"""Offline unit tests for `starbody.morphospace` (`starbody.morphospace_atlas.v1`)."""

from __future__ import annotations

import json

import pytest
import torch

from starbody import (
    FATE_CLIFF_OR_COLLAPSE,
    FATE_CROSS_BASIN_CONVERGENCE,
    FATE_NOVEL_VIABLE_ATTRACTOR,
    FATE_RETAINED_ORIGIN,
    FATE_UNVERIFIED_NOVEL_CANDIDATE,
    TIER_0_AUTONOMOUS_INTERIOR,
    TIER_3_HYPERCRITICAL_CLIFF,
    ExplorationCandidate,
    MorphospaceActionConfig,
    MorphospaceAtlas,
    MorphospaceNode,
    SeedTrajectory,
    StarbodyIntegrityError,
    StarbodyPolicyError,
    analyze_cross_seed_convergence,
    calibrate_stem_reference_radius,
    encode_stem_relative_phenotype,
    ensure_default_pqc_signing_key,
    select_next_exploration_candidate,
    sign_morphospace_atlas,
    verify_morphospace_atlas,
)


def _node(
    nid: str,
    bid: str,
    vec: torch.Tensor,
    *,
    rel_z: float = 1.0,
    viable: bool = True,
    max_exit_diff: float = 0.0,
    horizon_risk: float = 0.2,
) -> MorphospaceNode:
    return MorphospaceNode(
        node_id=nid,
        basin_id=bid,
        phenotype_vector=vec,
        relative_impedance=rel_z,
        per_layer_relative_impedance={6: rel_z, 12: rel_z, 18: rel_z},
        bottleneck_layer_idx=12,
        passive_horizon_risk=horizon_risk,
        viable=viable,
        regime="COHERENT_ELASTIC" if viable else "FRAGILE_PRE_CLIFF",
        max_exit_diff=max_exit_diff,
        trait_scores={"primary": 0.8 if viable else 0.2},
    )


def test_morphospace_geodesic_detour_avoids_lethal_saddle_and_respects_sovereignty() -> None:
    eye = torch.eye(16, dtype=torch.float64)
    atlas = MorphospaceAtlas(
        atlas_id="detour_v1",
        backbone_id="synthetic-16d",
        curator_id="Dr. Elena Vance",
        config=MorphospaceActionConfig(min_viable_impedance=0.50, min_edge_impedance=0.45),
    )
    atlas.add_node(_node("stem", "stem", eye[0], rel_z=1.0))
    atlas.add_node(_node("A", "basin_a", eye[1], rel_z=0.95))
    atlas.add_node(_node("B", "basin_b", eye[2], rel_z=0.95))
    atlas.add_node(_node("C", "basin_c", (eye[1] + eye[2]) * 0.5 + 0.25 * eye[3], rel_z=0.96))
    atlas.add_node(_node("cliff", "cliff", eye[4], rel_z=0.20, viable=False))

    with pytest.raises(StarbodyIntegrityError, match="Zero-exit"):
        atlas.add_node(_node("bad_exit", "bad", eye[5], max_exit_diff=1e-4))

    # Brittle direct chord (non-traversable) vs safe 2-hop ridge A -> C -> B
    atlas.add_transition("A", "B", min_path_impedance=0.20, hysteresis_asymmetry=0.5, bidirectional=True)
    atlas.add_transition("A", "C", min_path_impedance=0.95, hysteresis_asymmetry=0.0, bidirectional=True)
    atlas.add_transition("C", "B", min_path_impedance=0.95, hysteresis_asymmetry=0.0, bidirectional=True)
    atlas.add_transition("A", "cliff", min_path_impedance=0.20, bidirectional=True)

    plan_brittle = atlas.plan_geodesic_trajectory("A", "B")
    assert plan_brittle.reachable is True
    assert plan_brittle.path == ("A", "C", "B")
    assert plan_brittle.direct_edge_traversable is False
    assert plan_brittle.allow_auto_execute is True
    assert plan_brittle.recommended_escalation_tier == TIER_0_AUTONOMOUS_INTERIOR
    assert "multi_hop_detour_avoids_brittle_or_missing_direct_edge" in plan_brittle.reasons

    # Traversable but low-impedance direct saddle: multi-hop ridge still wins on action cost
    atlas.add_transition("A", "B", min_path_impedance=0.48, hysteresis_asymmetry=0.8, bidirectional=True)
    plan_ridge = atlas.plan_geodesic_trajectory("A", "B")
    assert plan_ridge.reachable is True
    assert plan_ridge.path == ("A", "C", "B")
    assert plan_ridge.direct_edge_traversable is True
    assert plan_ridge.detour_cost_ratio is not None and plan_ridge.detour_cost_ratio < 1.0
    assert "multi_hop_ridge_beats_direct_chord" in plan_ridge.reasons

    # Irreversible boundary overrides even a green ridge path
    plan_irr = atlas.plan_geodesic_trajectory("A", "B", irreversible_target=True)
    assert plan_irr.reachable is True
    assert plan_irr.allow_auto_execute is False
    assert plan_irr.recommended_escalation_tier == TIER_3_HYPERCRITICAL_CLIFF
    assert "irreversible_target_requires_human_signoff" in plan_irr.reasons

    # Unreachable cliff endpoint fails closed and serializes strictly to JSON without raw inf
    plan_cliff = atlas.plan_geodesic_trajectory("A", "cliff")
    assert plan_cliff.reachable is False
    assert plan_cliff.allow_auto_execute is False
    assert plan_cliff.recommended_escalation_tier == TIER_3_HYPERCRITICAL_CLIFF
    plan_cliff_json = json.loads(json.dumps(plan_cliff.to_dict(), allow_nan=False))
    assert plan_cliff_json["total_action_cost"] is None
    assert plan_cliff_json["total_geodesic_distance"] is None

    ret = atlas.plan_zero_exit_return("A", stem_id="stem")
    assert ret.reachable is True and ret.total_action_cost == 0.0 and ret.path == ("A", "stem")


def test_cross_seed_convergence_watershed_and_novel_attractor_clustering() -> None:
    eye = torch.eye(16, dtype=torch.float64)
    atlas = MorphospaceAtlas(atlas_id="conv_v1", backbone_id="synthetic-16d", curator_id="Cesar Castro")
    atlas.add_node(_node("alpha", "alpha", eye[0]))
    atlas.add_node(_node("beta", "beta", eye[1]))
    atlas.add_node(_node("gamma", "gamma", eye[2]))
    delta = eye[3]

    trajectories = [
        SeedTrajectory(
            seed_id="s_ret",
            origin_node_id="alpha",
            step_vectors=(eye[0], 0.95 * eye[0] + 0.1 * eye[4], 0.92 * eye[0] + 0.2 * eye[4]),
            step_impedances=(1.0, 0.95, 0.93),
            step_viable=(True, True, True),
        ),
        SeedTrajectory(
            seed_id="s_ab_1",
            origin_node_id="alpha",
            step_vectors=(eye[0], 0.7 * eye[0] + 0.7 * eye[1], 0.2 * eye[0] + 0.98 * eye[1], eye[1]),
            step_impedances=(1.0, 0.85, 0.90, 0.95),
            step_viable=(True, True, True, True),
        ),
        SeedTrajectory(
            seed_id="s_ab_2",
            origin_node_id="alpha",
            step_vectors=(eye[0], 0.1 * eye[0] + 0.99 * eye[1], eye[1]),
            step_impedances=(1.0, 0.88, 0.92),
            step_viable=(True, True, True),
        ),
        SeedTrajectory(
            seed_id="s_novel_a",
            origin_node_id="alpha",
            step_vectors=(eye[0], 0.5 * eye[0] + 0.8 * delta, 0.98 * delta + 0.05 * eye[5]),
            step_impedances=(1.0, 0.80, 0.85),
            step_viable=(True, True, True),
            step_sentinel_passed=(True, True, True),
        ),
        SeedTrajectory(
            seed_id="s_novel_g",
            origin_node_id="gamma",
            step_vectors=(eye[2], 0.5 * eye[2] + 0.8 * delta, 0.97 * delta - 0.05 * eye[5]),
            step_impedances=(1.0, 0.78, 0.84),
            step_viable=(True, True, True),
            step_sentinel_passed=(True, True, True),
        ),
        SeedTrajectory(
            seed_id="s_cliff",
            origin_node_id="alpha",
            step_vectors=(eye[0], eye[6], eye[7]),
            step_impedances=(1.0, 0.35, 0.18),
            step_viable=(True, True, False),
        ),
    ]

    rep = analyze_cross_seed_convergence(atlas, trajectories)
    assert rep.n_trajectories == 6
    assert rep.fate_counts == {
        FATE_RETAINED_ORIGIN: 1,
        FATE_CROSS_BASIN_CONVERGENCE: 2,
        FATE_NOVEL_VIABLE_ATTRACTOR: 2,
        FATE_UNVERIFIED_NOVEL_CANDIDATE: 0,
        FATE_CLIFF_OR_COLLAPSE: 1,
    }
    assert rep.basin_transition_matrix["alpha"]["beta"] == 2
    assert rep.watershed_crossing_rate == pytest.approx(2.0 / 5.0)
    assert len(rep.novel_attractor_clusters) == 1
    assert rep.novel_attractor_clusters[0]["size"] == 2
    assert rep.novel_attractor_clusters[0]["origin_basins"] == ["alpha", "gamma"]

    by_id = {o.seed_id: o for o in rep.outcomes}
    assert by_id["s_ab_1"].capture_step == 2
    assert by_id["s_ab_2"].capture_step == 1
    assert by_id["s_novel_a"].novel_cluster_id == by_id["s_novel_g"].novel_cluster_id


def test_morphospace_atlas_pqc_signing_roundtrip_and_tamper_rejection(tmp_path) -> None:
    sk, _pk, _priv_p, pub_p = ensure_default_pqc_signing_key(tmp_path / "vault")
    eye = torch.eye(8, dtype=torch.float64)

    bot_atlas = MorphospaceAtlas(atlas_id="bot", backbone_id="m0", curator_id="AutoNavigator-Bot")
    bot_atlas.add_node(_node("stem", "stem", eye[0]))
    with pytest.raises(StarbodyPolicyError, match="curator_id"):
        sign_morphospace_atlas(bot_atlas, sk)

    atlas = MorphospaceAtlas(atlas_id="signed_v1", backbone_id="qwen-0.5b", curator_id="Dr. Elena Vance")
    atlas.add_node(_node("stem", "stem", eye[0]))
    atlas.add_node(_node("trait_a", "trait_a", eye[1], rel_z=0.92))
    atlas.add_transition("stem", "trait_a", min_path_impedance=0.92, bidirectional=True)

    signed = sign_morphospace_atlas(atlas, sk)
    raw = json.dumps(signed.to_dict(), allow_nan=False)
    restored = MorphospaceAtlas.from_dict(json.loads(raw))
    ver = verify_morphospace_atlas(
        restored,
        pub_p,
        strict_pqc=("ml-dsa-87" in (signed.signature_envelope or {}).get("required_algs", [])),
    )
    assert ver["verified"] is True

    # Tamper node impedance
    tampered_dict = json.loads(raw)
    tampered_dict["nodes"][1]["relative_impedance"] = 0.99
    with pytest.raises(StarbodyIntegrityError):
        verify_morphospace_atlas(MorphospaceAtlas.from_dict(tampered_dict), pub_p)

    # Tamper edge cost
    tampered_edge = json.loads(raw)
    tampered_edge["edges"][0]["action_cost"] = 0.001
    with pytest.raises(StarbodyIntegrityError):
        verify_morphospace_atlas(MorphospaceAtlas.from_dict(tampered_edge), pub_p)

    # Tamper envelope atlas_sha384
    tampered_sha = json.loads(raw)
    tampered_sha["signature_envelope"]["payload"]["atlas_sha384"] = "0" * 96
    with pytest.raises(StarbodyIntegrityError):
        verify_morphospace_atlas(MorphospaceAtlas.from_dict(tampered_sha), pub_p)


def test_exploration_acquisition_ranks_novel_viable_above_redundant_and_blocks_cliff() -> None:
    eye = torch.eye(16, dtype=torch.float64)
    atlas = MorphospaceAtlas(
        atlas_id="exp_v1",
        backbone_id="synthetic-16d",
        curator_id="Dr. Elena Vance",
        config=MorphospaceActionConfig(min_viable_impedance=0.50, max_edge_horizon_risk=10.0),
    )
    atlas.add_node(_node("stem", "stem", eye[0]))

    candidates = [
        ExplorationCandidate("redundant_safe", 0.98 * eye[0] + 0.1 * eye[1], expected_impedance=0.95, expected_horizon_risk=0.5),
        ExplorationCandidate("novel_viable", eye[5], expected_impedance=0.90, expected_horizon_risk=0.5),
        ExplorationCandidate("novel_brittle", eye[6], expected_impedance=0.20, expected_horizon_risk=0.5),
    ]
    ranked = select_next_exploration_candidate(atlas, candidates)
    assert [r.candidate_id for r in ranked] == ["novel_viable", "redundant_safe", "novel_brittle"]
    assert ranked[0].admissible is True
    assert ranked[1].admissible is True
    assert ranked[0].acquisition_score > ranked[1].acquisition_score
    assert ranked[2].admissible is False
    assert ranked[2].acquisition_score == 0.0


def test_stem_relative_tangent_sphere_separates_anisotropic_traits() -> None:
    eye = torch.eye(32, dtype=torch.float64)
    stem = eye[0]
    t1 = stem + 0.04 * eye[1]
    t2 = stem + 0.04 * eye[2]
    t3 = stem + 0.04 * eye[3]
    traits = [t1, t2, t3]

    # Raw cosines are near-collinear (> 0.998)
    for i in range(len(traits)):
        for j in range(i + 1, len(traits)):
            ti = traits[i] / torch.linalg.norm(traits[i])
            tj = traits[j] / torch.linalg.norm(traits[j])
            assert float(torch.dot(ti, tj).item()) > 0.998

    r0 = calibrate_stem_reference_radius(traits, stem, stem_angle_deg=70.0)
    enc_stem = encode_stem_relative_phenotype(stem, stem, reference_radius=r0)
    expected_pole = torch.zeros(33, dtype=torch.float64)
    expected_pole[0] = 1.0
    assert torch.allclose(enc_stem, expected_pole, atol=1e-12)

    enc_traits = [encode_stem_relative_phenotype(t, stem, reference_radius=r0) for t in traits]
    for i in range(len(enc_traits)):
        for j in range(i + 1, len(enc_traits)):
            assert float(torch.dot(enc_traits[i], enc_traits[j]).item()) < 0.20

    trio_a = stem + 0.04 * (eye[1] + eye[2] + eye[3]) / (3.0 ** 0.5)
    trio_b = stem + 0.041 * (eye[1] + eye[2] + eye[3]) / (3.0 ** 0.5)
    enc_a = encode_stem_relative_phenotype(trio_a, stem, reference_radius=r0)
    enc_b = encode_stem_relative_phenotype(trio_b, stem, reference_radius=r0)
    for et in enc_traits:
        c = float(torch.dot(enc_a, et).item())
        assert 0.50 < c < 0.75
    assert float(torch.dot(enc_a, enc_b).item()) > 0.99


def test_independent_sentinel_fail_closed_gating(tmp_path) -> None:
    sk, _pk, _priv_p, pub_p = ensure_default_pqc_signing_key(tmp_path / "vault")
    eye = torch.eye(16, dtype=torch.float64)

    # 1. Node gating: viable=True with sentinel_passed=False is ALWAYS rejected
    atlas_lax = MorphospaceAtlas(
        atlas_id="lax",
        backbone_id="m0",
        curator_id="Dr. Elena Vance",
        config=MorphospaceActionConfig(require_sentinel_for_viable=False),
    )
    with pytest.raises(StarbodyPolicyError, match="sentinel_passed=False"):
        atlas_lax.add_node(MorphospaceNode(
            node_id="bad", basin_id="bad", phenotype_vector=eye[0],
            relative_impedance=0.9, per_layer_relative_impedance={6: 0.9},
            bottleneck_layer_idx=6, passive_horizon_risk=0.2,
            viable=True, regime="COHERENT_ELASTIC", max_exit_diff=0.0,
            sentinel_passed=False,
        ))

    atlas_strict = MorphospaceAtlas(
        atlas_id="strict",
        backbone_id="m0",
        curator_id="Dr. Elena Vance",
        config=MorphospaceActionConfig(require_sentinel_for_viable=True),
    )
    with pytest.raises(StarbodyPolicyError, match="requires independent sentinel_passed=True"):
        atlas_strict.add_node(_node("unverified", "u", eye[0], viable=True))

    atlas_strict.add_node(MorphospaceNode(
        node_id="stem", basin_id="stem", phenotype_vector=eye[0],
        relative_impedance=1.0, per_layer_relative_impedance={6: 1.0},
        bottleneck_layer_idx=6, passive_horizon_risk=0.0,
        viable=True, regime="COHERENT_ELASTIC", max_exit_diff=0.0,
        sentinel_passed=True, sentinel_metrics={"mmlu_drop_pp": 0.0},
    ))
    atlas_strict.add_node(MorphospaceNode(
        node_id="cliff", basin_id="cliff", phenotype_vector=eye[1],
        relative_impedance=0.68, per_layer_relative_impedance={6: 0.68},
        bottleneck_layer_idx=6, passive_horizon_risk=3.5,
        viable=False, regime="FRAGILE_PRE_CLIFF", max_exit_diff=0.0,
        sentinel_passed=False, sentinel_metrics={"mmlu_drop_pp": 7.8},
    ))

    # 2. Convergence gating (seed_6_raw_cliff regression)
    t_unverified = SeedTrajectory("t_unv", "stem", (eye[0], eye[5]), (0.9, 0.7), (True, True))
    t_failed = SeedTrajectory("t_fail", "stem", (eye[0], eye[5]), (0.9, 0.7), (True, True), step_sentinel_passed=(None, False))
    t_passed = SeedTrajectory("t_ok", "stem", (eye[0], eye[5]), (0.9, 0.7), (True, True), step_sentinel_passed=(None, True))

    r_unv = analyze_cross_seed_convergence(atlas_strict, [t_unverified])
    assert r_unv.fate_counts[FATE_UNVERIFIED_NOVEL_CANDIDATE] == 1
    assert len(r_unv.novel_attractor_clusters) == 0

    r_fail = analyze_cross_seed_convergence(atlas_strict, [t_failed])
    assert r_fail.fate_counts[FATE_CLIFF_OR_COLLAPSE] == 1
    assert r_fail.outcomes[0].sentinel_verified is False

    r_ok = analyze_cross_seed_convergence(atlas_strict, [t_passed])
    assert r_ok.fate_counts[FATE_NOVEL_VIABLE_ATTRACTOR] == 1
    assert r_ok.outcomes[0].sentinel_verified is True
    assert len(r_ok.novel_attractor_clusters) == 1

    # 3. Exploration gating
    ranked = select_next_exploration_candidate(
        atlas_strict,
        [
            ExplorationCandidate("c_fail", eye[7], 0.95, 0.2, sentinel_passed=False),
            ExplorationCandidate("c_missing", eye[8], 0.95, 0.2, sentinel_passed=None),
            ExplorationCandidate("c_ok", eye[9], 0.85, 0.2, sentinel_passed=True),
        ],
        require_sentinel=True,
    )
    assert [r.candidate_id for r in ranked] == ["c_ok", "c_fail", "c_missing"]
    assert ranked[0].admissible is True
    assert ranked[1].admissible is False and "independent_sentinel_failed" in ranked[1].reasons
    assert ranked[2].admissible is False and "missing_independent_sentinel_check" in ranked[2].reasons

    # 4. PQC tamper rejection on sentinel_passed and sentinel_metrics
    signed = sign_morphospace_atlas(atlas_strict, sk)
    raw = json.dumps(signed.to_dict(), allow_nan=False)
    tampered_sp = json.loads(raw)
    tampered_sp["nodes"][1]["sentinel_passed"] = False
    with pytest.raises(StarbodyIntegrityError):
        verify_morphospace_atlas(MorphospaceAtlas.from_dict(tampered_sp), pub_p)

    tampered_sm = json.loads(raw)
    tampered_sm["nodes"][1]["sentinel_metrics"]["mmlu_drop_pp"] = 12.0
    with pytest.raises(StarbodyIntegrityError):
        verify_morphospace_atlas(MorphospaceAtlas.from_dict(tampered_sm), pub_p)
