"""Closed Developmental Loop Orchestrator (`starbody.developmental_loop.v1`).

Connects existing Starbody subsystems into one auditable developmental cycle:
  `StarbodyTemporalOS` incidents -> `AllostaticLoopEngine` (C-LoRA / SO(k) shadow synthesis)
  -> `ApexJudgmentLayers` + disjoint sentinel + `0.0` zero-exit filtering
  -> `MorphospaceAtlas` novelty acquisition -> `fold_pareto_candidates` & signed `TIER_2` brief
  -> human PQC attestation -> `commit_helical_ratchet` (shared `MonotonicSequenceGuard`)
  -> re-signed `MorphospaceAtlas` node/ridge promotion & geodesic/zero-exit routing checks.
"""

from __future__ import annotations

from copy import copy, deepcopy
from dataclasses import asdict, dataclass, replace
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union
import uuid

import torch

from starbody.allostasis import AllostaticCandidate, AllostaticLoopEngine, AllostaticStressEpisode
from starbody.attestation import HumanAttestationBuilder, is_valid_human_identity
from starbody.cartridge import public_key_from_signing_key, verify_cartridge
from starbody.crypto import StarbodyIntegrityError, StarbodyPolicyError, load_public_key, strict_json_bytes, compute_digests
from starbody.escalation import (
    EscalationDecision,
    fold_pareto_candidates,
)
from starbody.helix_ratchet import (
    HELICAL_RATCHET_ATTESTATION_CONTEXT,
    HELICAL_RATCHET_RECORD_FORMAT,
    HelicalRatchetCommitReport,
    build_ratchet_attestation_payload,
    commit_helical_ratchet,
    compute_tensors_sha384,
)
from starbody.judgment_layers import ApexJudgmentLayers, HapticImpedanceReport
from starbody.morphospace import (
    ExplorationCandidate,
    MorphospaceAtlas,
    MorphospaceNode,
    select_next_exploration_candidate,
    sign_morphospace_atlas,
    verify_morphospace_atlas,
)
from starbody.promotion_transaction import PromotionTransaction
from starbody.replay import MonotonicSequenceGuard
from starbody.temporal_os import StarbodyTemporalOS

DEVELOPMENTAL_LOOP_SCHEMA = "starbody.developmental_loop.v1"


@dataclass(frozen=True)
class DevelopmentalCandidateReview:
    """Multi-gate admissibility review for one synthesized shadow candidate."""

    candidate_id: str
    label: str
    actuator_kind: str
    admissible: bool
    judgment_regime: str
    judgment_tier: str
    judgment_allow_auto_continue: bool
    judgment_reasons: Tuple[str, ...]
    coupled_risk: Optional[float]
    relative_impedance: float
    horizon_risk: float
    sentinel_drop: Optional[float]
    sentinel_passed: bool
    zero_exit_diff: Optional[float]
    delta_sha384: str
    shadow_metadata_sha384: str
    min_angle_to_atlas_rad: float
    acquisition_score: float
    nearest_node_id: str
    phenotype_vector_list: Tuple[float, ...]
    per_layer_relative_impedance: Dict[int, float]
    bottleneck_layer_idx: int
    stress_reduction_pct: float
    recommended_dose_s: float
    rejection_reasons: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DevelopmentalProposalBatch:
    """Signed `TIER_2_SECULAR_RATCHET` proposal batch produced by one developmental cycle."""

    schema: str
    batch_id: str
    lineage_id: str
    domain_id: str
    reviews: Tuple[DevelopmentalCandidateReview, ...]
    admissible_ids: Tuple[str, ...]
    folded_options: Optional[Dict[str, Any]]
    escalation_decision: EscalationDecision
    escalation_brief_sha384: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": self.schema,
            "batch_id": self.batch_id,
            "lineage_id": self.lineage_id,
            "domain_id": self.domain_id,
            "reviews": [r.to_dict() for r in self.reviews],
            "admissible_ids": list(self.admissible_ids),
            "folded_options": self.folded_options,
            "escalation_brief_sha384": self.escalation_brief_sha384,
            "escalation_tier": self.escalation_decision.tier,
            "escalation_zone": self.escalation_decision.zone,
            "autonomous_action": self.escalation_decision.autonomous_action,
        }


@dataclass(frozen=True)
class DevelopmentalPromotionReport:
    """Audited promotion outcome binding ratchet commit, ledger, vis frame, and signed atlas."""

    schema: str
    candidate_id: str
    node_id: str
    basin_id: str
    sequence_num: int
    scope_id: str
    ratchet_report: HelicalRatchetCommitReport
    atlas_verification: Dict[str, Any]
    route_to_node: Dict[str, Any]
    zero_exit_return: Dict[str, Any]
    vis_frame_verified: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": self.schema,
            "candidate_id": self.candidate_id,
            "node_id": self.node_id,
            "basin_id": self.basin_id,
            "sequence_num": int(self.sequence_num),
            "scope_id": self.scope_id,
            "ratchet_report": self.ratchet_report.to_dict(),
            "atlas_verification": dict(self.atlas_verification),
            "route_to_node": dict(self.route_to_node),
            "zero_exit_return": dict(self.zero_exit_return),
            "vis_frame_verified": bool(self.vis_frame_verified),
        }


class DevelopmentalLoopOrchestrator:
    """End-to-end bounded developmental loop connecting runtime, allostasis, judgment, ratchet & atlas."""

    def __init__(
        self,
        *,
        temporal_os: StarbodyTemporalOS,
        atlas: MorphospaceAtlas,
        allostasis: AllostaticLoopEngine,
        judgment_stack: ApexJudgmentLayers,
        lineage_id: str,
        sequence_guard: Optional[MonotonicSequenceGuard] = None,
        scope_id: Optional[str] = None,
        stem_node_id: str = "stem",
        max_sentinel_drop: float = 0.05,
        coupled_risk_ceiling: float = 3.0,
        reviewer_public_key: Any = None,
        candidate_sentinel: Optional[Callable[[AllostaticCandidate], float]] = None,
        zero_exit_probe: Optional[Callable[[AllostaticCandidate], float]] = None,
    ) -> None:
        if not math.isfinite(float(max_sentinel_drop)) or float(max_sentinel_drop) <= 0.0:
            raise ValueError("max_sentinel_drop must be > 0.0.")
        if not math.isfinite(float(coupled_risk_ceiling)) or float(coupled_risk_ceiling) <= 0.0:
            raise ValueError("coupled_risk_ceiling must be > 0.0.")
        if not str(lineage_id or "").strip():
            raise ValueError("lineage_id must be non-empty.")

        # Resolve paths/keysets once at provisioning. A promotion request cannot select its reviewer.
        self._reviewer_public_key = load_public_key(reviewer_public_key) if reviewer_public_key is not None else None
        self._candidate_sentinel = candidate_sentinel
        self._zero_exit_probe = zero_exit_probe
        self.temporal_os = temporal_os
        self.atlas = atlas
        self.allostasis = allostasis
        self.judgment_stack = judgment_stack
        self.lineage_id = str(lineage_id)
        self.sequence_guard: MonotonicSequenceGuard = (
            sequence_guard if sequence_guard is not None else temporal_os.sequence_guard
        )
        if self.allostasis.sequence_guard is None:
            self.allostasis.sequence_guard = self.sequence_guard
        self.scope_id = str(scope_id or f"dev:{temporal_os.profile.domain_id}:{self.lineage_id}")
        self.stem_node_id = str(stem_node_id)
        self.max_sentinel_drop = float(max_sentinel_drop)
        self.coupled_risk_ceiling = float(coupled_risk_ceiling)
        self.last_batch: Optional[DevelopmentalProposalBatch] = None
        self.last_promotion: Optional[DevelopmentalPromotionReport] = None
        self._batches_by_id: Dict[str, DevelopmentalProposalBatch] = {}
        self._publication = PromotionTransaction(allostasis, self.sequence_guard, self.scope_id)
        self._promotion_history: List[Dict[str, Any]] = []

    def status_summary(self) -> Dict[str, Any]:
        """Returns a JSON-serializable snapshot of developmental loop, replay guard & atlas state."""
        return {
            "schema": DEVELOPMENTAL_LOOP_SCHEMA,
            "lineage_id": self.lineage_id,
            "scope_id": self.scope_id,
            "domain_id": self.temporal_os.profile.domain_id,
            "stem_node_id": self.stem_node_id,
            "max_sentinel_drop": self.max_sentinel_drop,
            "coupled_risk_ceiling": self.coupled_risk_ceiling,
            "last_sequence_num": int(self.sequence_guard.last_sequence_for(self.scope_id)),
            "unresolved_incidents_count": len(self.temporal_os.export_unresolved_incidents()),
            "atlas": {
                "atlas_id": self.atlas.atlas_id,
                "backbone_id": self.atlas.backbone_id,
                "curator_id": self.atlas.curator_id,
                "node_count": len(self.atlas.nodes),
                "viable_node_count": sum(1 for n in self.atlas.nodes.values() if n.viable),
                "edge_count": len(self.atlas.edges),
                "node_ids": sorted(self.atlas.nodes.keys()),
                "signed": self.atlas.signature_envelope is not None,
            },
            "allostasis_counts": dict(self.allostasis.state_summary().get("counts", {})),
            "batches_count": len(self._batches_by_id),
            "promotion_recovery_pending": self._publication.pending.exists(),
            "promotions_count": len(self._promotion_history),
            "last_batch": self.last_batch.to_dict() if self.last_batch is not None else None,
            "last_promotion": self.last_promotion.to_dict() if self.last_promotion is not None else None,
        }

    def ingest_temporal_os_incidents(
        self,
        episode_specs: Optional[Sequence[Mapping[str, Any]]] = None,
        *,
        include_amber: bool = True,
        include_red: bool = True,
        default_external_error: float = 0.75,
    ) -> List[AllostaticStressEpisode]:
        """Feeds unresolved `StarbodyTemporalOS` incidents into `AllostaticLoopEngine.observe_episode`."""
        if self._publication.pending.exists():
            raise StarbodyPolicyError("Recover the pending promotion before changing candidates.")
        ingested: List[AllostaticStressEpisode] = []
        if episode_specs is not None:
            for spec in episode_specs:
                ep = self.allostasis.observe_episode(
                    prompt=str(spec["prompt"]),
                    desired_behavior=str(spec["desired_behavior"]),
                    undesired_behavior=spec.get("undesired_behavior"),
                    observed_output=str(spec.get("observed_output") or ""),
                    external_error=float(spec.get("external_error", default_external_error)),
                    domain_tag=str(spec.get("domain_tag") or self.temporal_os.profile.domain_id),
                    prompt_tensor=spec.get("prompt_tensor"),
                    desired_tensor=spec.get("desired_tensor"),
                    undesired_tensor=spec.get("undesired_tensor"),
                )
                ingested.append(ep)
            return ingested

        incidents = self.temporal_os.export_unresolved_incidents(
            include_amber=include_amber,
            include_red=include_red,
        )
        for inc in incidents:
            reasons_txt = "; ".join(str(r) for r in (inc.get("trigger_reasons") or ())) or inc["zone"]
            ep = self.allostasis.observe_episode(
                prompt=f"Incident {inc['subject_id']} (turn {inc['turn_index']}): {reasons_txt}",
                desired_behavior=f"Maintain nominal envelope on {inc['subject_id']} within {self.temporal_os.profile.domain_id} bounds.",
                undesired_behavior=f"Unresolved {inc['zone']} excursion ({reasons_txt}).",
                observed_output=reasons_txt,
                external_error=0.90 if inc["zone"] == "CLIFF_RED" else float(default_external_error),
                domain_tag=self.temporal_os.profile.domain_id,
            )
            ingested.append(ep)
        return ingested

    def propose_developmental_cycle(
        self,
        *,
        candidate_specs: Sequence[Mapping[str, Any]],
        actuator_kind: str = "c_lora_prehensive",
        existing_clora_stacks: Optional[Sequence[Any]] = None,
        max_pareto_options: int = 3,
        voi_score: float = 0.8,
    ) -> DevelopmentalProposalBatch:
        """Synthesizes candidates, filters via J-stack + sentinel + zero-exit + atlas novelty, and folds Pareto choices."""
        if self._publication.pending.exists():
            raise StarbodyPolicyError("Recover the pending promotion before changing candidates.")
        if not candidate_specs:
            raise ValueError("candidate_specs must be non-empty.")
        kind = str(actuator_kind).strip().lower()
        if kind not in ("c_lora_prehensive", "geodesic_so_k"):
            raise ValueError(f"Unsupported actuator_kind: {actuator_kind!r}")

        synth_items: List[Tuple[Mapping[str, Any], AllostaticCandidate]] = []
        exp_cands: List[ExplorationCandidate] = []
        judgments: List[Dict[str, Any]] = []

        for idx, spec in enumerate(candidate_specs):
            if {"sentinel_drop", "sentinel_fn", "override_zero_exit_diff"}.intersection(spec):
                raise StarbodyPolicyError("Candidate specs cannot supply evaluation evidence or overrides.")
            cand_label = str(spec.get("label") or f"dev_cand_{idx}")
            ep_ids = spec.get("episode_ids")
            tp_override = spec.get("target_pairs_override")
            if kind == "c_lora_prehensive":
                cand = self.allostasis.synthesize_clora_candidate(
                    episode_ids=ep_ids,
                    label=cand_label,
                    target_pairs_override=tp_override,
                    gate_layer_idx=spec.get("gate_layer_idx"),
                    downstream_layers=spec.get("downstream_layers"),
                    existing_clora_stacks=spec.get("existing_clora_stacks", existing_clora_stacks),
                    max_rel_delta=float(spec.get("max_rel_delta", 0.15)),
                    preserve_norm=bool(spec.get("preserve_norm", False)),
                )
            else:
                cand = self.allostasis.synthesize_candidate(
                    episode_ids=ep_ids,
                    label=cand_label,
                    target_pairs_override=tp_override,
                )

            feat_t = spec.get("features")
            imp_rep: Optional[HapticImpedanceReport] = spec.get("impedance_report")
            h_risk = float(spec.get("horizon_risk", 0.25))
            if not math.isfinite(h_risk) or h_risk < 0.0:
                raise ValueError(f"Invalid horizon_risk for candidate {cand_label!r}: {h_risk!r}")

            verdict = self.judgment_stack.evaluate(
                lineage_id=self.lineage_id,
                features=feat_t,
                impedance_report=imp_rep,
                horizon_risk=h_risk,
            )
            coupled_risk: Optional[float] = None
            for le in verdict.layer_trace:
                if le.layer_name == "horizon_coupling" and le.metrics.get("coupled_risk") is not None:
                    coupled_risk = float(le.metrics["coupled_risk"])
                    break

            rel_z = float(imp_rep.relative_impedance) if (imp_rep is not None and imp_rep.relative_impedance is not None) else 1.0
            per_layer_z = (
                {int(k): float(v) for k, v in (imp_rep.per_layer_relative_impedance or {}).items()}
                if imp_rep is not None
                else {int(l): rel_z for l in cand.layers}
            )
            bottleneck_l = int(imp_rep.bottleneck_layer_idx) if imp_rep is not None else int(cand.layers[-1])

            # Measure the synthesized shadow, never an unrelated active runtime.
            bundle = self.allostasis._candidate_tensors[cand.candidate_id]
            delta = compute_tensors_sha384(bundle["tensors"])
            metadata_digest = self._metadata_digest(bundle["manifest"], bundle["receipt"])
            sent_drop = self._candidate_sentinel(cand) if self._candidate_sentinel else None
            z_exit = cand.interference_certificate.get("zero_exit_diff")
            if z_exit is None and self._zero_exit_probe:
                z_exit = self._zero_exit_probe(cand)
            for name, value in (("sentinel_drop", sent_drop), ("zero_exit_diff", z_exit)):
                if value is not None and (isinstance(value, bool) or not math.isfinite(value) or value < 0):
                    raise StarbodyPolicyError(f"Invalid measured {name} for {cand_label!r}.")
            sent_passed = sent_drop is not None and sent_drop <= self.max_sentinel_drop

            pvec = spec["phenotype_vector"]
            if not isinstance(pvec, torch.Tensor):
                pvec = torch.tensor(pvec, dtype=torch.float64)
            pvec_f64 = pvec.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
            pvec_nrm = float(torch.linalg.norm(pvec_f64).item())
            if pvec_nrm <= 1e-12:
                raise ValueError(f"Candidate {cand_label!r} phenotype_vector must be non-zero.")
            pvec_unit = pvec_f64 / pvec_nrm

            exp_cands.append(
                ExplorationCandidate(
                    candidate_id=cand.candidate_id,
                    phenotype_vector=pvec_unit,
                    expected_impedance=rel_z,
                    expected_horizon_risk=h_risk,
                    parent_ids=(self.stem_node_id,) if self.stem_node_id in self.atlas.nodes else (),
                    sentinel_passed=sent_passed,
                )
            )
            judgments.append({
                "verdict": verdict,
                "coupled_risk": coupled_risk,
                "rel_z": rel_z,
                "h_risk": h_risk,
                "per_layer_z": per_layer_z,
                "bottleneck_l": bottleneck_l,
                "delta_sha384": delta,
                "shadow_metadata_sha384": metadata_digest,
                "sent_drop": sent_drop,
                "sent_passed": sent_passed,
                "zero_exit_diff": z_exit,
                "pvec_unit": pvec_unit,
            })
            synth_items.append((spec, cand))

        recs = select_next_exploration_candidate(self.atlas, exp_cands, require_sentinel=True)
        rec_by_id = {r.candidate_id: r for r in recs}

        reviews: List[DevelopmentalCandidateReview] = []
        pareto_inputs: List[Dict[str, Any]] = []
        admissible_ids: List[str] = []

        for (_spec, cand), jinfo in zip(synth_items, judgments):
            rec = rec_by_id[cand.candidate_id]
            verdict = jinfo["verdict"]
            rej: List[str] = []
            if not bool(verdict.allow_auto_continue):
                rej.append(f"judgment_denied:{verdict.regime}:{','.join(verdict.reasons)}")
            if jinfo["sent_drop"] is None:
                rej.append("missing_independent_sentinel_drop")
            elif not bool(jinfo["sent_passed"]):
                rej.append(f"sentinel_drop_exceeded:{jinfo['sent_drop']:.4f}>{self.max_sentinel_drop:.4f}")
            if jinfo["zero_exit_diff"] is None:
                rej.append("missing_zero_exit_measurement")
            elif float(jinfo["zero_exit_diff"]) != 0.0:
                rej.append(f"zero_exit_violation:{jinfo['zero_exit_diff']:.2e}")
            c_risk = jinfo["coupled_risk"]
            if c_risk is not None and c_risk >= self.coupled_risk_ceiling:
                rej.append(f"coupled_risk_exceeded:{c_risk:.4f}>={self.coupled_risk_ceiling:.4f}")
            if not bool(rec.admissible):
                rej.append(f"exploration_inadmissible:{','.join(rec.reasons)}")

            is_ok = len(rej) == 0
            review = DevelopmentalCandidateReview(
                candidate_id=cand.candidate_id,
                label=cand.label,
                actuator_kind=cand.actuator_kind,
                admissible=is_ok,
                judgment_regime=str(verdict.regime),
                judgment_tier=str(verdict.recommended_escalation_tier),
                judgment_allow_auto_continue=bool(verdict.allow_auto_continue),
                judgment_reasons=tuple(str(r) for r in verdict.reasons),
                coupled_risk=c_risk,
                relative_impedance=float(jinfo["rel_z"]),
                horizon_risk=float(jinfo["h_risk"]),
                sentinel_drop=jinfo["sent_drop"],
                sentinel_passed=bool(jinfo["sent_passed"]),
                zero_exit_diff=jinfo["zero_exit_diff"],
                delta_sha384=jinfo["delta_sha384"],
                shadow_metadata_sha384=jinfo["shadow_metadata_sha384"],
                min_angle_to_atlas_rad=float(rec.min_angle_to_atlas_rad),
                acquisition_score=float(rec.acquisition_score),
                nearest_node_id=str(rec.nearest_node_id),
                phenotype_vector_list=tuple(float(x) for x in jinfo["pvec_unit"].tolist()),
                per_layer_relative_impedance=dict(jinfo["per_layer_z"]),
                bottleneck_layer_idx=int(jinfo["bottleneck_l"]),
                stress_reduction_pct=float(cand.best_stress_reduction_pct),
                recommended_dose_s=float(cand.recommended_dose_s),
                rejection_reasons=tuple(rej),
            )
            reviews.append(review)
            if is_ok:
                admissible_ids.append(cand.candidate_id)
                pareto_inputs.append({
                    "id": cand.candidate_id,
                    "target_gain": float(cand.best_stress_reduction_pct) / 100.0,
                    "counterfactual_drop": float(jinfo["sent_drop"]),
                    "e_perp": float(cand.interference_certificate.get("protected_leak_max", 0.0)),
                    "lie_distance": float(rec.min_angle_to_atlas_rad),
                    "description": f"{cand.label} ({cand.actuator_kind}, coupled_risk={c_risk})",
                })

        folded = (
            fold_pareto_candidates(
                pareto_inputs,
                counterfactual_drop_cap=self.max_sentinel_drop,
                max_options=max_pareto_options,
            )
            if pareto_inputs
            else None
        )

        esc_dec = self.temporal_os.governor.evaluate(
            subject_id=f"dev_cycle:{self.scope_id}",
            e_perp_observed=0.0,
            counterfactual_drop=0.0,
            is_secular_ratchet=True,
            candidates=pareto_inputs if pareto_inputs else None,
            voi_score=float(voi_score),
            exit_diff=0.0,
        )

        batch = DevelopmentalProposalBatch(
            schema=DEVELOPMENTAL_LOOP_SCHEMA,
            batch_id=f"devbatch_{uuid.uuid4().hex[:10]}",
            lineage_id=self.lineage_id,
            domain_id=self.temporal_os.profile.domain_id,
            reviews=tuple(reviews),
            admissible_ids=tuple(admissible_ids),
            folded_options=folded,
            escalation_decision=esc_dec,
            escalation_brief_sha384=str(esc_dec.brief_sha384),
        )
        self.last_batch = batch
        self._batches_by_id[batch.batch_id] = deepcopy(batch)
        return batch

    @staticmethod
    def _metadata_digest(manifest: Mapping[str, Any], receipt: Mapping[str, Any]) -> str:
        return compute_digests(strict_json_bytes({"manifest": manifest, "receipt": receipt}))["sha384"]

    def approval_builder(self) -> HumanAttestationBuilder:
        """Return the record format for an external reviewer. No signing key is stored here."""
        return HumanAttestationBuilder(
            context=HELICAL_RATCHET_ATTESTATION_CONTEXT,
            regulation=f"Starbody Helical Ratchet Governance ({self.temporal_os.profile.domain_id})",
            record_format=HELICAL_RATCHET_RECORD_FORMAT,
        )

    def build_promotion_payload(
        self, *, proposal_batch: DevelopmentalProposalBatch, candidate_id: str,
        node_id: str, basin_id: str, domain_metadata: Mapping[str, Any], sequence_num: int,
        origin_node_id: str = "stem", pitch: float = 0.12,
        e_perp_observed: Optional[float] = None, secular_z: float = 1.0,
    ) -> Dict[str, Any]:
        """Prepare the exact approval artifact for independent review before promotion."""
        batch = self._batches_by_id.get(proposal_batch.batch_id)
        if batch is None or strict_json_bytes(batch.to_dict()) != strict_json_bytes(proposal_batch.to_dict()):
            raise StarbodyPolicyError("Unknown or modified developmental proposal batch.")
        if candidate_id not in batch.admissible_ids:
            raise StarbodyPolicyError("Cannot approve an inadmissible candidate.")
        review = next(r for r in batch.reviews if r.candidate_id == candidate_id)
        cand = self.allostasis.candidates[candidate_id]
        ep = e_perp_observed if e_perp_observed is not None else cand.interference_certificate.get("protected_leak_max", 0.0)
        payload = build_ratchet_attestation_payload(
            domain_id=batch.domain_id, scope_id=self.scope_id,
            sequence_num=self.sequence_guard.check(self.scope_id, sequence_num),
            pitch=pitch, e_perp_observed=ep, secular_z=secular_z, delta_sha384=review.delta_sha384,
        )
        payload.update({
            "schema": "starbody.developmental_approval.v1",
            "batch_id": batch.batch_id, "lineage_id": batch.lineage_id,
            "escalation_brief_sha384": batch.escalation_brief_sha384,
            "candidate_id": candidate_id, "node_id": node_id, "basin_id": basin_id,
            "origin_node_id": origin_node_id, "domain_metadata": deepcopy(dict(domain_metadata)),
            "sentinel_drop": review.sentinel_drop, "zero_exit_diff": review.zero_exit_diff,
            "shadow_metadata_sha384": review.shadow_metadata_sha384,
            "review_sha384": compute_digests(strict_json_bytes(review.to_dict()))["sha384"],
        })
        return payload

    @staticmethod
    def _fingerprints(public_key: Any) -> set[str]:
        keys = load_public_key(public_key)
        return {key.fingerprint_sha384 for key in (keys.values() if isinstance(keys, dict) else [keys])}

    def promote_with_human_attestation(
        self,
        *,
        proposal_batch: DevelopmentalProposalBatch,
        candidate_id: str,
        node_id: str,
        basin_id: str,
        human_signer_name: str,
        signer_role: str,
        signing_key: Any,
        domain_metadata: Mapping[str, Any],
        sequence_num: int,
        output_cartridge_path: Union[str, Path],
        origin_node_id: str = "stem",
        pitch: float = 0.12,
        e_perp_observed: Optional[float] = None,
        secular_z: float = 1.0,
        signing_profile: Optional[str] = None,
        public_key: Any = None,
        ledger_path: Optional[Union[str, Path]] = None,
        emit_vis_frame: bool = True,
        prev_vis_frame_sha384: Optional[str] = None,
        attestation_record: Optional[Mapping[str, Any]] = None,
        attestation_public_key: Any = None,
    ) -> DevelopmentalPromotionReport:
        """Promotes an admissible reviewed candidate via human sign-off, ratchet commit, and signed atlas update."""
        rev_map = {r.candidate_id: r for r in proposal_batch.reviews}
        if candidate_id not in rev_map:
            raise KeyError(f"candidate_id '{candidate_id}' not present in proposal_batch '{proposal_batch.batch_id}'.")
        review = rev_map[candidate_id]
        if not review.admissible:
            raise StarbodyPolicyError(
                f"Cannot promote inadmissible candidate '{candidate_id}': {list(review.rejection_reasons)}"
            )
        if not is_valid_human_identity(human_signer_name):
            raise StarbodyPolicyError(
                f"Developmental promotion requires verified human signer identity; rejected '{human_signer_name}'."
            )
        if signing_key is None:
            raise StarbodyPolicyError("signing_key is required for developmental ratchet promotion.")
        if origin_node_id not in self.atlas.nodes:
            raise KeyError(f"origin_node_id '{origin_node_id}' not found in MorphospaceAtlas.")

        expected = self.build_promotion_payload(
            proposal_batch=proposal_batch, candidate_id=candidate_id, node_id=node_id, basin_id=basin_id,
            domain_metadata=domain_metadata, sequence_num=sequence_num, origin_node_id=origin_node_id,
            pitch=pitch, e_perp_observed=e_perp_observed, secular_z=secular_z,
        )
        seq_checked = expected["sequence_num"]
        if not self._reviewer_public_key or attestation_record is None:
            raise StarbodyPolicyError("A pinned reviewer key and independent signed approval are required.")
        reviewer_keys = self._fingerprints(self._reviewer_public_key)
        if attestation_public_key is not None and self._fingerprints(attestation_public_key) != reviewer_keys:
            raise StarbodyPolicyError("Cannot override the pinned reviewer key.")
        eff_pub = public_key_from_signing_key(signing_key)
        if reviewer_keys & (self._fingerprints(eff_pub) | self._fingerprints(self.temporal_os.public_key)):
            raise StarbodyPolicyError("Reviewer and promotion signing keys must be independent.")
        if public_key is not None and self._fingerprints(public_key) != self._fingerprints(eff_pub):
            raise StarbodyPolicyError("Promotion public key does not match signing key.")
        att_rec = deepcopy(dict(attestation_record))
        # commit_helical_ratchet verifies this exact signed record before writing anything.
        manifestation = att_rec.get("manifestation")
        if not isinstance(manifestation, Mapping) or (
            manifestation.get("signing_meaning") != "approval"
            or manifestation.get("human_signer_name") != human_signer_name
            or manifestation.get("signer_role") != signer_role
        ):
            raise StarbodyPolicyError("Expected approval by the specified human signer and role.")
        if strict_json_bytes(att_rec.get("artifact")) != strict_json_bytes(expected):
            raise StarbodyPolicyError("Approval does not match the reviewed promotion.")
        if node_id in self.atlas.nodes:
            raise StarbodyPolicyError("Promotion requires a new atlas node.")

        cand = self.allostasis.candidates[candidate_id]
        if candidate_id in self.allostasis._candidate_tensors:
            bundle = self.allostasis._candidate_tensors[candidate_id]
            tensors = bundle["tensors"]
            manifest_raw = dict(bundle["manifest"])
            receipt_raw = dict(bundle["receipt"])
        else:
            if not cand.shadow_cartridge_path or not Path(cand.shadow_cartridge_path).exists():
                raise StarbodyIntegrityError(f"Shadow cartridge missing for candidate '{candidate_id}'.")
            ver_sh = verify_cartridge(cand.shadow_cartridge_path, require_signature=False)
            tensors = ver_sh.tensors
            manifest_raw = dict(ver_sh.manifest)
            receipt_raw = dict(ver_sh.receipt)

        if compute_tensors_sha384(tensors) != expected["delta_sha384"]:
            raise StarbodyIntegrityError("Candidate tensors changed after evaluation.")
        if self._metadata_digest(manifest_raw, receipt_raw) != review.shadow_metadata_sha384:
            raise StarbodyIntegrityError("Shadow metadata changed after evaluation.")
        eff_ledger = Path(ledger_path) if ledger_path is not None else self.allostasis.ledger_path
        domain_id = self.temporal_os.profile.domain_id

        manifest_spec = {
            k: v
            for k, v in manifest_raw.items()
            if k not in ("integrity", "signing_policy", "allostatic_stage")
        }
        manifest_spec["allostatic_stage"] = "developmental_ratchet_promoted"
        manifest_spec["developmental_batch_id"] = proposal_batch.batch_id
        manifest_spec["escalation_brief_sha384"] = proposal_batch.escalation_brief_sha384

        tx = self._publication
        output = Path(output_cartridge_path).resolve()
        with tx.prepare(output, eff_ledger, self.atlas, eff_pub) as stage:
            staged_guard = MonotonicSequenceGuard(self.sequence_guard.initial_sequence, stage / "sequence")
            ratchet_rep = commit_helical_ratchet(
                domain_id=domain_id,
                scope_id=self.scope_id,
                sequence_num=seq_checked,
                output_cartridge_path=stage / "cartridge",
                manifest_spec=manifest_spec,
                tensors=tensors,
                domain_metadata=expected["domain_metadata"],
                sequence_guard=staged_guard,
                pitch=expected["pitch"],
                e_perp_observed=expected["e_perp_observed"],
                secular_z=expected["secular_z"],
                signing_key=signing_key,
                signing_profile=signing_profile,
                attestation_record=att_rec,
                attestation_public_key=self._reviewer_public_key,
                ledger_path=stage / "ledger",
                emit_vis_frame=emit_vis_frame,
                prev_vis_frame_sha384=prev_vis_frame_sha384,
                extra_receipt={
                    "developmental_review": review.to_dict(),
                    "developmental_approval": att_rec,
                    "shadow_receipt": receipt_raw,
                },
            )

            ratchet_rep = replace(ratchet_rep, cartridge_path=str(output))
            # Never mutate the live atlas or candidate until publication succeeds.
            atlas = deepcopy(self.atlas)
            new_node = MorphospaceNode(
                node_id=str(node_id),
                basin_id=str(basin_id),
                phenotype_vector=torch.tensor(review.phenotype_vector_list, dtype=torch.float64),
                relative_impedance=float(review.relative_impedance),
                per_layer_relative_impedance=dict(review.per_layer_relative_impedance),
                bottleneck_layer_idx=int(review.bottleneck_layer_idx),
                passive_horizon_risk=float(review.horizon_risk),
                viable=True,
                regime=str(review.judgment_regime),
                max_exit_diff=0.0,
                trait_scores={"stress_reduction": float(review.stress_reduction_pct) / 100.0},
                metadata={
                    "candidate_id": candidate_id,
                    "cartridge_path": ratchet_rep.cartridge_path,
                    "cartridge_sha384": ratchet_rep.cartridge_sha384,
                    "sequence_num": ratchet_rep.sequence_num,
                    "actuator_kind": review.actuator_kind,
                },
                sentinel_passed=True,
                sentinel_metrics={"sentinel_drop": float(review.sentinel_drop or 0.0)},
            )
            atlas.add_node(new_node)
            origin_node = atlas.nodes[origin_node_id]
            atlas.add_transition(
                origin_node_id,
                str(node_id),
                min_path_impedance=min(float(origin_node.relative_impedance), float(review.relative_impedance)),
                max_path_horizon_risk=max(float(origin_node.passive_horizon_risk), float(review.horizon_risk)),
                bidirectional=True,
                metadata={"sequence_num": ratchet_rep.sequence_num, "batch_id": proposal_batch.batch_id},
            )
            atlas = sign_morphospace_atlas(atlas, signing_key)
            strict_pqc = "ml-dsa-87" in ((atlas.signature_envelope or {}).get("required_algs") or ())
            atlas_ver = verify_morphospace_atlas(atlas, eff_pub, strict_pqc=strict_pqc)

            route = atlas.plan_geodesic_trajectory(origin_node_id, str(node_id))
            ret = atlas.plan_zero_exit_return(str(node_id), stem_id=self.stem_node_id)

            if not route.reachable or not ret.reachable or ret.total_action_cost != 0.0:
                raise StarbodyPolicyError("Promotion requires a reachable node and exact zero-exit route.")
            cand = deepcopy(cand)
            cand.status = "APPROVED_SIGNED"
            cand.signed_cartridge_path = ratchet_rep.cartridge_path
            cand.decision_signer = ratchet_rep.human_signer_name
            cand.decision_role = signer_role
            cand.ledger_entry_index = ratchet_rep.ledger_entry_index
            cand.ledger_entry_hash = ratchet_rep.ledger_head_sha384
            staged_engine = copy(self.allostasis)
            staged_engine.candidates = {**self.allostasis.candidates, candidate_id: cand}
            staged_engine.state_path = stage / "state"
            staged_engine.save_state()

            report = DevelopmentalPromotionReport(
                schema=DEVELOPMENTAL_LOOP_SCHEMA,
                candidate_id=candidate_id,
                node_id=str(node_id),
                basin_id=str(basin_id),
                sequence_num=ratchet_rep.sequence_num,
                scope_id=self.scope_id,
                ratchet_report=ratchet_rep,
                atlas_verification=atlas_ver,
                route_to_node=route.to_dict(),
                zero_exit_return=ret.to_dict(),
                vis_frame_verified=bool(ratchet_rep.vis_frame is not None and ratchet_rep.vis_frame_sha384 is not None),
            )
            # Reject non-round-trippable snapshots before making the decision durable.
            verify_morphospace_atlas(MorphospaceAtlas.from_dict(atlas.to_dict()), eff_pub)
            tx.seal(atlas, report, signing_key, eff_pub)
            return self._finish_publication(tx.read(eff_pub), eff_pub)

    def recover_promotion(self, *, public_key: Any) -> Optional[DevelopmentalPromotionReport]:
        """Resume sealed writes or restore the latest signed result after restart.

        Supply the independently provisioned promotion public key. No new
        approval, private key or replay increment is involved.
        """
        tx = self._publication
        with tx.lock():
            if not tx.pending.exists() and not tx.latest.exists():
                return None
            plan = tx.read(public_key)
            with tx.destinations(plan["targets"]["cartridge"], plan["targets"]["ledger"]):
                return self._finish_publication(plan, public_key)

    def _finish_publication(self, plan, public_key) -> DevelopmentalPromotionReport:
        tx = self._publication
        atlas = MorphospaceAtlas.from_dict(plan["atlas"])
        verify_morphospace_atlas(atlas, public_key)
        if atlas.atlas_id != self.atlas.atlas_id or atlas.backbone_id != self.atlas.backbone_id:
            raise StarbodyPolicyError("Promotion belongs to another Atlas.")
        data = dict(plan["report"])
        ratchet = HelicalRatchetCommitReport(**data.pop("ratchet_report"))
        report = DevelopmentalPromotionReport(**data, ratchet_report=ratchet)
        if tx.pending.exists():
            tx.finish(plan)
        else:
            tx.verify_committed(plan)
        self.sequence_guard._load()
        if self.sequence_guard.last_sequence_for(self.scope_id) != report.sequence_num:
            raise StarbodyIntegrityError("Recovered promotion does not match replay watermark.")
        self.allostasis.load_state(keep_charter=True)
        candidate = self.allostasis.candidates.get(report.candidate_id)
        if candidate is None or candidate.signed_cartridge_path != ratchet.cartridge_path:
            raise StarbodyIntegrityError("Recovered candidate does not match the published cartridge.")
        self.atlas = atlas
        if self.last_promotion and self.last_promotion.sequence_num == report.sequence_num:
            return self.last_promotion
        self.last_promotion = report
        self._promotion_history.append(report.to_dict())
        if len(self._promotion_history) > 32:
            del self._promotion_history[:-32]
        return report


__all__ = [
    "DEVELOPMENTAL_LOOP_SCHEMA",
    "DevelopmentalCandidateReview",
    "DevelopmentalLoopOrchestrator",
    "DevelopmentalPromotionReport",
    "DevelopmentalProposalBatch",
]
