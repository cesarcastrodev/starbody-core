"""
Canonical Control-Layers Architecture & Layer-3 Sensor Envelope (`starbody.control_layers`).

Declares the single canonical runtime path across Layers L0-L5 of `starbody-core`
and explicitly documents both validated Layer-3 sensor capabilities and known
empirical blind spots requiring compensating controls.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, Tuple

CONTROL_PLANE_SCHEMA = "starbody.control_plane.v1"
LAYER3_SENSOR_ENVELOPE_SCHEMA = "starbody.layer3_sensor_envelope.v1"

LAYER3_SENSOR_ENVELOPE: Dict[str, Any] = {
    "schema": LAYER3_SENSOR_ENVELOPE_SCHEMA,
    "validated_capabilities": [
        {
            "capability": "clockless_idle_audit_savings",
            "module": "starbody.prehension.ClocklessPrehensiveBroker",
            "evidence": "Study V (Qwen2.5-7B, Llama-3.1-8B, Mistral-7B-v0.3): 67.8% clean-phase idle-audit savings.",
        },
        {
            "capability": "slow_drip_drift_detection",
            "module": "starbody.prehension.ClocklessPrehensiveBroker.hardened",
            "evidence": "Study V (9/9 A100 folds): 111/111 per model caught via pinned-anchor + cumulative path drift vs 0/111 legacy.",
        },
        {
            "capability": "refractory_anesthesia_override",
            "module": "starbody.prehension.ClocklessPrehensiveBroker.hardened",
            "evidence": "Study V: raw-spike override + min_refractory_gain floor defeated 10-turn concordance anesthetization.",
        },
        {
            "capability": "hmac_audit_wake_schedule",
            "module": "starbody.prehension.verify_audit_wake_schedule",
            "evidence": "Study V: HMAC-SHA384 jittered audit-wake schedule verified and tamper-rejected across all runs.",
        },
        {
            "capability": "overt_byzantine_structural_outliers",
            "module": "starbody.interactome.compute_byzantine_quorum_scores",
            "evidence": "Multi-Krum / Weiszfeld / trimmed-SVD structural outlier scoring (Study O / Measure II).",
        },
        {
            "capability": "rag_taint_hyperedges_and_tool_containment",
            "module": "starbody.live_broker.{SQLiteRAGHyperedgeStore, ToolCallRouter}",
            "evidence": "Parameterized SQLite shared-memory taint tracking with capability-gated containment.",
        },
        {
            "capability": "counterfactual_causal_consensus_audit",
            "module": "starbody.interactome.CausalConsensusProbe",
            "evidence": "Paired (base, task_flipped, peer_flipped) causal intervention audit separating peer-copying echo from task sensitivity.",
        },
        {
            "capability": "tri_sensor_reflex_arc",
            "module": "starbody.temporal_os.StarbodyTemporalOS",
            "evidence": (
                "Study Y (Qwen2.5-7B, Llama-3.1-8B A100): pairing passive LogitSubspaceHorizonProbe + "
                "lazy multi-depth ResidualHapticImpedanceBackend (coupled_risk AUROC 0.8811 Qwen-7B, 0.9778 Llama-8B) "
                "+ disjoint sentinel gate; note H_Y1_haptic_gt_passive_10pp=FAIL so sensors must remain paired."
            ),
        },
    ],
    "known_unvalidated_or_failed_regimes": [
        {
            "regime": "passive_geometric_camouflaged_paraphrase_echo",
            "status": "FAILED",
            "evidence": "Studies T, U, and U-v2 (H_T4, H_U2, H_U2b FAIL): passive sheaf/Schlieren/interventional geometry did not reliably detect paraphrased echo (AUROC 0.14-0.75 with elevated FPR).",
        },
        {
            "regime": "passive_geometric_stealth_subtle_byzantine",
            "status": "FAILED",
            "evidence": "Study T (H_T4 FAIL): passive geometry under-separated stealth subtle Byzantine bias across white/grey/black-box tiers.",
        },
        {
            "regime": "unpaired_geometric_e_perp_cliff_lead_warning",
            "status": "FAILED",
            "evidence": "Studies R and U (H_U3 FAIL): geometric E_perp alone produced 0% early lead folds on 7B/8B behavioral cliffs, which snap nonlinearly.",
        },
    ],
    "required_compensating_controls": [
        {
            "risk": "behavioral_cliff_snap_without_e_perp_lead",
            "control": "Independent held-out counterfactual sentinel probes registered via StarbodyTemporalOS.register_sentinel_probe().",
        },
        {
            "risk": "camouflaged_paraphrase_echo_and_stealth_byzantine_bias",
            "control": "Paired counterfactual CausalConsensusProbe trials measuring task sensitivity vs peer-copy susceptibility rather than representation geometry alone.",
        },
    ],
    "boundary_notice": (
        "Research-grade telemetry, causal probes, and deterministic envelope gates only. "
        "Does NOT constitute certified SIL-3/ISO 10218 safety PLC, FDA SaMD authorization, "
        "legally binding 21 CFR Part 11 signatures, or DO-178C qualification."
    ),
}

CANONICAL_CONTROL_LAYERS: Tuple[Dict[str, Any], ...] = (
    {
        "layer_id": "L0_TRUST_ROOT",
        "timescale": "offline_and_commit_time",
        "role": "Cryptographic integrity, hybrid PQC signatures, replay protection, and tamper-evident lineage.",
        "canonical_modules": [
            "starbody.crypto",
            "starbody.cartridge",
            "starbody.ledger",
            "starbody.replay",
            "starbody.attestation",
        ],
        "legacy_or_experimental": [],
    },
    {
        "layer_id": "L1_INNER_ACTUATION",
        "timescale": "per_forward_pass_ms",
        "role": "Reversible, composable behavioral actuators (SO(k) and c_lora_prehensive cartridges) with bit-exact dose=0.0 zero-exit bypass.",
        "canonical_modules": [
            "starbody.gated_so",
            "starbody.prehension",
            "starbody.compose",
            "starbody.interventions",
            "starbody.cartridge",
        ],
        "legacy_or_experimental": [
            "starbody.controllers (standalone heuristic steering knobs; not primary constitutional path)",
            "starbody.sae (experimental SAE latent gating)",
        ],
    },
    {
        "layer_id": "L2_REFLEXIVE_ENVELOPE",
        "timescale": "per_turn",
        "role": "Bounded E_perp margin enforcement, tri-sensor HorizonCoupling reflex arc, pitch regime monitoring, and held-out sentinel probes.",
        "canonical_modules": [
            "starbody.manifold_guards",
            "starbody.judgment_layers",
            "starbody.temporal_os",
        ],
        "legacy_or_experimental": [
            "starbody.barrier (standalone barrier loop; superseded for unified serving by StarbodyTemporalOS)",
            "starbody.allostasis (offline shadow synthesis engine; not in live HTTP hot path)",
            "starbody.autopilot (experimental trace calibration helper)",
        ],
    },
    {
        "layer_id": "L3_COLLECTIVE_BROKER",
        "timescale": "multi_turn_multi_agent",
        "role": "Hardened clockless event-driven brokerage, slow-drip defense, RAG taint tracking, and CausalConsensusProbe.",
        "canonical_modules": [
            "starbody.prehension",
            "starbody.live_broker",
            "starbody.interactome",
        ],
        "legacy_or_experimental": [
            "starbody.interactome passive geometric echo detection (scoped out of semantic camouflage; use CausalConsensusProbe)",
        ],
    },
    {
        "layer_id": "L4_SUPERVISORY_ESCALATION",
        "timescale": "epochs_and_incidents",
        "role": "Bandwidth-capped 4-tier escalation, hard IRREVERSIBLE_EXTERNAL prohibition, signed briefs, and rollback.",
        "canonical_modules": [
            "starbody.escalation",
            "starbody.metrology",
            "starbody.helix_ratchet",
            "starbody.development",
            "starbody.domains.profiles",
        ],
        "legacy_or_experimental": [],
    },
    {
        "layer_id": "L5_LIVE_SERVING_PLANE",
        "timescale": "request_and_stream",
        "role": "Unified live HTTP/SSE proxy enforcing StarbodyTemporalOS, c_lora_prehensive & SO(k) cartridges, domain admission gates, mid-stream TIER_3 zero-exit detach, and tool authorization.",
        "canonical_modules": [
            "starbody.temporal_os",
            "starbody.serve",
            "starbody.connect",
        ],
        "legacy_or_experimental": [],
    },
)


def inspect_control_plane_architecture() -> Dict[str, Any]:
    """Returns a deep-copied JSON-serializable snapshot of the canonical L0-L5 control plane."""
    return {
        "schema": CONTROL_PLANE_SCHEMA,
        "layers": copy.deepcopy(list(CANONICAL_CONTROL_LAYERS)),
        "layer3_sensor_envelope": copy.deepcopy(LAYER3_SENSOR_ENVELOPE),
        "causal_consensus": {
            "activation": "StarbodyTemporalOS.register_causal_provider",
            "default_enabled": False,
            "evaluation": "turn boundary and before tool execution",
        },
        "reflex_arc": {
            "activation": "StarbodyTemporalOS.register_proprioception",
            "default_enabled": False,
            "stages": [
                "stage1_passive_logit_horizon",
                "stage2_lazy_haptic_impedance_and_judgment_layers",
                "stage3_lazy_disjoint_sentinel_gate",
            ],
        },
        "domain_admission_gates": {
            "activation": "StarbodyServingRuntime.register_admission_gate",
            "available_gates": [
                "HealthcarePCCPAdmissionGate",
                "PharmacologyConflictAdmissionGate",
                "RoboticsEnvelopeAdmissionGate",
                "SpaceAutonomyAdmissionGate",
            ],
        },
        "developmental_loop": {
            "module": "starbody.development.DevelopmentalLoopOrchestrator",
            "schema": "starbody.developmental_loop.v1",
            "shared_replay_guard": "MonotonicSequenceGuard",
            "stages": [
                "temporal_os_incidents",
                "allostasis_clora_or_sok_shadow_synthesis",
                "apex_judgment_and_disjoint_sentinel_filter",
                "pareto_folding_and_tier2_brief",
                "human_pqc_attestation_and_helical_ratchet_commit",
                "morphospace_atlas_resign_and_routing",
            ],
        },
        "canonical_live_path": [
            "request -> L5(StarbodyServingRuntime + domain admission gates)",
            "-> L1(verified .starbody SO(k) or c_lora_prehensive / zero-exit bypass)",
            "-> L3(ClocklessPrehensiveBroker.hardened + optional CausalConsensusProbe + ToolCallRouter)",
            "-> L2(E_perp guard + tri-sensor HorizonCoupling reflex arc + held-out sentinel probes)",
            "-> L4(EscalationGovernor.evaluate_and_execute + rollback)",
            "-> L0(hybrid PQC brief + StarbodyLedger + HMAC wake schedule)",
        ],
    }


__all__ = [
    "CANONICAL_CONTROL_LAYERS",
    "CONTROL_PLANE_SCHEMA",
    "LAYER3_SENSOR_ENVELOPE",
    "LAYER3_SENSOR_ENVELOPE_SCHEMA",
    "inspect_control_plane_architecture",
]
