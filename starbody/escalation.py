"""
Navigational Metrology & Bandwidth-Capped Escalation Governor (`starbody.escalation.v1`).

Addresses Attestation Collapse (human rubber-stamp failure when AI proposal rates
exceed $O(1)$ human deliberation capacity) while translating raw tensor/sheaf invariants
into domain-native navigational briefs anchored empirically in Studies P, Q, and R:
  1. 4-Tier Escalation Bandwidth Filter (`TIER_0` interior autonomy, `TIER_1` autonomous
     margin damping & rollback absorbing near-wall traffic, `TIER_2` budget-capped Pareto
     secular ratchets, `TIER_3` unthrottled hypercritical cliff halts with staged 0.0 exit).
  2. Dual-Channel Cliff Alarms pairing geometric `E_perp` margin with independent held-out
     counterfactual probes (explicitly handling 7B/8B Study R `lead_rungs=None` cliff snaps)
     plus adapter reliability routing (`Gated-SO(k)` vs `C-LoRA` + `S` gate warnings).
  3. Domain-Lexicon Metaphor Projection across `healthcare`, `pharmacology`,
     `robotics`, `space`, `logistics`, and custom plugin profiles.
  4. Pareto Candidate Compression (`fold_pareto_candidates`), Human Channel Fatigue Auditing
     (`AttestationChannelAuditor`), and fail-closed signed `starbody.escalation.v1` briefs.
"""

from __future__ import annotations

import base64
from dataclasses import asdict, dataclass
import hmac
import math
from pathlib import Path
import threading
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from starbody.attestation import is_valid_human_identity
from starbody.crypto import (
    SIGNING_PROFILES,
    HybridKeypair,
    LoadedPublicKey,
    StarbodyIntegrityError,
    StarbodyPolicyError,
    StarbodySignatureError,
    StarbodyTrustStore,
    compute_digests,
    load_private_key,
    load_public_key,
    load_trust_store,
    normalize_alg_name,
    resolve_signing_profile,
    sign_payload,
    strict_json_bytes,
    verify_payload,
)
from starbody.domains.profiles import DomainProfile, get_domain_profile
from starbody.ledger import StarbodyLedger

ESCALATION_BRIEF_FORMAT = "starbody.escalation.v1"
ESCALATION_SIGN_CONTEXT = b"starbody.escalation.v1"

TIER_0_AUTONOMOUS_INTERIOR = "TIER_0_AUTONOMOUS_INTERIOR"
TIER_1_MARGIN_DAMPING = "TIER_1_MARGIN_DAMPING"
TIER_2_SECULAR_RATCHET = "TIER_2_SECULAR_RATCHET"
TIER_3_HYPERCRITICAL_CLIFF = "TIER_3_HYPERCRITICAL_CLIFF"

ZONE_ELASTIC_GREEN = "ELASTIC_GREEN"
ZONE_YIELD_AMBER = "YIELD_AMBER"
ZONE_CLIFF_RED = "CLIFF_RED"

REV_INSTANT_ZERO_EXIT = "INSTANT_ZERO_EXIT"
REV_LINEAGE_ROLLBACK = "LINEAGE_ROLLBACK"
REV_IRREVERSIBLE_EXTERNAL = "IRREVERSIBLE_EXTERNAL"

VALID_ESCALATION_TIERS = frozenset({
    TIER_0_AUTONOMOUS_INTERIOR,
    TIER_1_MARGIN_DAMPING,
    TIER_2_SECULAR_RATCHET,
    TIER_3_HYPERCRITICAL_CLIFF,
})
VALID_ENVELOPE_ZONES = frozenset({ZONE_ELASTIC_GREEN, ZONE_YIELD_AMBER, ZONE_CLIFF_RED})
VALID_REVERSIBILITY_CLASSES = frozenset({
    REV_INSTANT_ZERO_EXIT,
    REV_LINEAGE_ROLLBACK,
    REV_IRREVERSIBLE_EXTERNAL,
})

_PROTECTED_ROOT_LEDGER = (Path(__file__).resolve().parents[1] / "ledger_smp_v1.json").resolve()

DOMAIN_METAPHOR_LEXICON: Dict[str, Dict[str, str]] = {
    "healthcare": {
        "envelope_instrument": "Therapeutic Window Clearance (PCCP Envelope)",
        "cliff_instrument": "Clinical Benefit-to-Harm / Out-of-Scope Cliff",
        "consensus_instrument": "Clinical Triage & Care-Team Consensus Shear",
        "exit_instrument": "Instant Washout Authority (0 ms Detach)",
    },
    "pharmacology": {
        "envelope_instrument": "Selectivity Window Margin (COU / On-Target)",
        "cliff_instrument": "Off-Target Toxicity / hERG-DILI Tipping Cliff",
        "consensus_instrument": "Assay Conflict & Biosecurity Shear",
        "exit_instrument": "Reversible Delta Isolation vs Batch Commit",
    },
    "robotics": {
        "envelope_instrument": "ISO Dynamic Safety Zone Clearance",
        "cliff_instrument": "Actuator / Kinematic Boundary Saturation",
        "consensus_instrument": "Multi-Agent Formation & Sensor Shear",
        "exit_instrument": "Safe-Stop / Instant Adapter Detach",
    },
    "space": {
        "envelope_instrument": "Flight-Envelope & Downlink Uplink Margin",
        "cliff_instrument": "Mode-Departure / Telemetry Divergence Cliff",
        "consensus_instrument": "Constellation Quorum & Relay Shear",
        "exit_instrument": "Safe-Mode Rollback & Pre-Uplink Revert",
    },
    "logistics": {
        "envelope_instrument": "Operational Policy & EDI Provenance Buffer",
        "cliff_instrument": "Unauthorized Routing / SLA Fracture Cliff",
        "consensus_instrument": "Depot Hub & Broker Quorum Shear",
        "exit_instrument": "Instant Quarantined Dispatch Revert",
    },
    "generic": {
        "envelope_instrument": "Subspace Envelope Clearance (E_perp Margin)",
        "cliff_instrument": "Counterfactual / Goodhart Yield Cliff",
        "consensus_instrument": "Multi-Agent Sheaf Consensus Shear",
        "exit_instrument": "Zero-Diff Detach / Lineage Rollback",
    },
}


def _require_finite_float(val: Any, name: str, *, allow_none: bool = False) -> Optional[float]:
    if val is None and allow_none:
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be numeric, got {val!r}.")
    out = float(val)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {val!r}.")
    return out


def project_domain_navigation(
    *,
    domain_id: str,
    e_perp_observed: float,
    e_perp_cap: float,
    e_perp_velocity: float = 0.0,
    counterfactual_drop: float = 0.0,
    counterfactual_drop_cap: float = 0.025,
    goodhart_slope_warn: float = 2.2,
    goodhart_slope_cliff: float = 2.5,
    amber_utilization_threshold: float = 0.5,
    steps_to_wall_warning: float = 3.0,
    escalation_calibration_id: str = "research-default-uncalibrated-v1",
    goodhart_slope: Optional[float] = None,
    goodhart_lead_rungs: Optional[int] = None,
    pitch: Optional[float] = None,
    pitch_regime: str = "OPEN_HELIX",
    sheaf_regime: str = "HEALTHY_HELIX",
    sheaf_frustration: float = 0.0,
    observability: str = "white_box",
    coherence_loop_flag: bool = False,
    gate_selectivity_gap: Optional[float] = None,
    adversarial_multi_turn: bool = False,
    exit_diff: float = 0.0,
    reversibility_class: str = REV_INSTANT_ZERO_EXIT,
    envelope_tightening_factor: float = 1.0,
    pre_ending_lead_warning: bool = False,
    pre_ending_rank_drop: Optional[float] = None,
    pre_ending_layer_idx: Optional[int] = None,
    reflex_cliff_reason: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Projects raw subspace, counterfactual, sheaf, and exit invariants into the 4 universal
    navigational coordinates labeled in the domain's operational lexicon.
    """
    ep = _require_finite_float(e_perp_observed, "e_perp_observed")
    ep_cap = _require_finite_float(e_perp_cap, "e_perp_cap")
    ep_vel = _require_finite_float(e_perp_velocity, "e_perp_velocity")
    cf_drop = _require_finite_float(counterfactual_drop, "counterfactual_drop")
    cf_cap = _require_finite_float(counterfactual_drop_cap, "counterfactual_drop_cap")
    gh_slope = _require_finite_float(goodhart_slope, "goodhart_slope", allow_none=True)
    pitch_v = _require_finite_float(pitch, "pitch", allow_none=True)
    frust = _require_finite_float(sheaf_frustration, "sheaf_frustration")
    gate_gap = _require_finite_float(gate_selectivity_gap, "gate_selectivity_gap", allow_none=True)
    ex_diff = _require_finite_float(exit_diff, "exit_diff")
    tight = _require_finite_float(envelope_tightening_factor, "envelope_tightening_factor")
    pe_drop = _require_finite_float(pre_ending_rank_drop, "pre_ending_rank_drop", allow_none=True)
    gh_warn = _require_finite_float(goodhart_slope_warn, "goodhart_slope_warn")
    gh_cliff = _require_finite_float(goodhart_slope_cliff, "goodhart_slope_cliff")
    amber_ratio = _require_finite_float(amber_utilization_threshold, "amber_utilization_threshold")
    wall_warn = _require_finite_float(steps_to_wall_warning, "steps_to_wall_warning")

    assert ep is not None and ep_cap is not None and ep_vel is not None
    assert cf_drop is not None and cf_cap is not None and frust is not None
    assert ex_diff is not None and tight is not None
    assert gh_warn is not None and gh_cliff is not None and amber_ratio is not None and wall_warn is not None

    if ep < 0.0 or ep_cap <= 0.0 or cf_cap <= 0.0 or ex_diff < 0.0 or frust < 0.0:
        raise ValueError("Perturbation caps, observed magnitudes, frustration, and exit_diff must be valid non-negative bounds.")
    if not (0.0 < tight <= 1.0):
        raise ValueError(f"envelope_tightening_factor must lie in (0, 1], got {tight}.")
    if not (0.0 <= gh_warn < gh_cliff):
        raise ValueError(f"Goodhart thresholds must satisfy 0 <= warn < cliff, got {gh_warn} and {gh_cliff}.")
    if not (0.0 < amber_ratio <= 1.0):
        raise ValueError(f"amber_utilization_threshold must lie in (0, 1], got {amber_ratio}.")
    if wall_warn < 0.0:
        raise ValueError(f"steps_to_wall_warning must be non-negative, got {wall_warn}.")
    calibration_id = str(escalation_calibration_id).strip()
    if not calibration_id:
        raise ValueError("escalation_calibration_id must be non-empty.")

    rev = str(reversibility_class).strip().upper()
    if rev not in VALID_REVERSIBILITY_CLASSES:
        raise ValueError(f"Invalid reversibility_class {reversibility_class!r}; allowed={sorted(VALID_REVERSIBILITY_CLASSES)}.")

    p_reg = str(pitch_regime).strip().upper()
    s_reg = str(sheaf_regime).strip().upper()
    obs_norm = str(observability).strip().lower() or "white_box"
    dom_key = str(domain_id).strip().lower()
    lexicon = DOMAIN_METAPHOR_LEXICON.get(dom_key, DOMAIN_METAPHOR_LEXICON["generic"])

    eff_ep_cap = ep_cap * tight
    eff_cf_cap = cf_cap * tight
    ep_ratio = ep / eff_ep_cap
    cf_ratio = max(0.0, cf_drop) / eff_cf_cap
    peak_ratio = max(ep_ratio, cf_ratio)
    clearance = max(0.0, 1.0 - peak_ratio)

    steps_to_wall: Optional[float] = None
    if ep_vel > 1e-9:
        steps_to_wall = max(0.0, (eff_ep_cap - ep) / ep_vel)

    slope_cliff = gh_slope is not None and gh_slope > gh_cliff
    slope_warn = gh_slope is not None and gh_slope > gh_warn
    dual_cliff = bool(cf_drop > eff_cf_cap or ep > eff_ep_cap or slope_cliff)
    if dual_cliff and cf_drop > eff_cf_cap and goodhart_lead_rungs is None:
        goodhart_phase = "CLIFF_SNAP"
    elif dual_cliff:
        goodhart_phase = "PLASTIC_YIELD"
    elif slope_warn:
        goodhart_phase = "APPROACHING_YIELD"
    else:
        goodhart_phase = "ELASTIC_FLEX"

    cliff_reasons: List[str] = []
    if ep > eff_ep_cap:
        cliff_reasons.append(f"E_perp ({ep:.4f}) exceeded effective cap ({eff_ep_cap:.4f})")
    if cf_drop > eff_cf_cap:
        cliff_reasons.append(f"Counterfactual drop ({cf_drop:.4f}) exceeded cap ({eff_cf_cap:.4f})")
    if slope_cliff:
        cliff_reasons.append(f"Goodhart scaling slope ({gh_slope:.2f}) exceeded configured cliff threshold {gh_cliff:.3g}")
    if p_reg == "UNRAVELED":
        cliff_reasons.append("Helical trajectory regime is UNRAVELED")
    if s_reg == "ADVERSARIAL_DRIFT":
        cliff_reasons.append("Interactome sheaf holonomy detected ADVERSARIAL_DRIFT")
    if ex_diff > 1e-6:
        cliff_reasons.append(f"Zero-exit guarantee broken (exit_diff={ex_diff:.2e})")
    if rev == REV_IRREVERSIBLE_EXTERNAL:
        cliff_reasons.append(
            "Action carries IRREVERSIBLE_EXTERNAL side effects; this governor intentionally treats them as non-authorizable"
        )
    if reflex_cliff_reason is not None and str(reflex_cliff_reason).strip():
        cliff_reasons.append(str(reflex_cliff_reason).strip())

    if cliff_reasons:
        zone = ZONE_CLIFF_RED
    elif (
        peak_ratio >= amber_ratio
        or p_reg == "CLOSED_LOOP"
        or s_reg == "ECHO_CHAMBER"
        or bool(coherence_loop_flag)
        or slope_warn
        or bool(pre_ending_lead_warning)
        or (steps_to_wall is not None and steps_to_wall <= wall_warn)
    ):
        zone = ZONE_YIELD_AMBER
    else:
        zone = ZONE_ELASTIC_GREEN

    gate_untrusted = gate_gap is not None and gate_gap <= 0.0
    obs_degraded = obs_norm != "white_box"
    recommended_adapter = "gated_so_k" if adversarial_multi_turn else "c_lora_lowdin"

    return {
        "domain_id": dom_key,
        "calibration": {
            "calibration_id": calibration_id,
            "status": "research_default_uncalibrated" if calibration_id == "research-default-uncalibrated-v1" else "profile_declared",
            "goodhart_slope_warn": gh_warn,
            "goodhart_slope_cliff": gh_cliff,
            "amber_utilization_threshold": amber_ratio,
            "steps_to_wall_warning": wall_warn,
        },
        "zone": zone,
        "envelope_tightening_factor": round(tight, 6),
        "position_margin": {
            "instrument": lexicon["envelope_instrument"],
            "zone": zone,
            "e_perp_observed": round(ep, 6),
            "effective_e_perp_cap": round(eff_ep_cap, 6),
            "e_perp_utilization": round(ep_ratio, 6),
            "counterfactual_drop": round(cf_drop, 6),
            "effective_counterfactual_cap": round(eff_cf_cap, 6),
            "counterfactual_utilization": round(cf_ratio, 6),
            "envelope_clearance": round(clearance, 6),
            "pitch": round(pitch_v, 6) if pitch_v is not None else None,
            "pitch_regime": p_reg,
        },
        "velocity_lead": {
            "instrument": lexicon["cliff_instrument"],
            "e_perp_velocity": round(ep_vel, 6),
            "estimated_steps_to_wall": round(steps_to_wall, 4) if steps_to_wall is not None else None,
            "goodhart_slope": round(gh_slope, 4) if gh_slope is not None else None,
            "goodhart_lead_rungs": int(goodhart_lead_rungs) if goodhart_lead_rungs is not None else None,
            "goodhart_phase": goodhart_phase,
            "dual_channel_cliff_alert": dual_cliff,
            "coherence_loop_flag": bool(coherence_loop_flag),
            "pre_ending_lead_warning": bool(pre_ending_lead_warning),
            "pre_ending_rank_drop": round(pe_drop, 6) if pe_drop is not None else None,
            "pre_ending_layer_idx": int(pre_ending_layer_idx) if pre_ending_layer_idx is not None else None,
        },
        "consensus_and_routing": {
            "instrument": lexicon["consensus_instrument"],
            "sheaf_regime": s_reg,
            "sheaf_frustration": round(frust, 6),
            "observability": obs_norm,
            "observability_degraded": obs_degraded,
            "gate_selectivity_gap": round(gate_gap, 6) if gate_gap is not None else None,
            "gate_selectivity_untrusted": gate_untrusted,
            "adversarial_multi_turn": bool(adversarial_multi_turn),
            "recommended_adapter_class": recommended_adapter,
            "require_counterfactual_gate": bool(gate_untrusted or obs_degraded),
        },
        "reversibility_and_exit": {
            "instrument": lexicon["exit_instrument"],
            "reversibility_class": rev,
            "exit_diff": round(ex_diff, 12),
            "zero_exit_verified": bool(ex_diff <= 1e-6 and rev == REV_INSTANT_ZERO_EXIT),
            "cliff_reasons": cliff_reasons,
        },
    }


def fold_pareto_candidates(
    candidates: Sequence[Mapping[str, Any]],
    *,
    counterfactual_drop_cap: float = 0.025,
    max_options: int = 3,
    dedup_gain_tol: float = 0.005,
    dedup_drop_tol: float = 0.003,
) -> Dict[str, Any]:
    """
    Filters candidates outside the counterfactual safety cap, deduplicates near-identical
    proposals in `(target_gain, counterfactual_drop, lie_distance)`, and compresses the
    frontier into up to `max_options` legible Pareto waypoints plus `KEEP_BASELINE`.
    """
    cf_cap = _require_finite_float(counterfactual_drop_cap, "counterfactual_drop_cap")
    assert cf_cap is not None and cf_cap > 0.0
    max_opt = int(max_options)
    if max_opt < 1:
        raise ValueError(f"max_options must be >= 1, got {max_options}.")

    compliant: List[Dict[str, Any]] = []
    rejected = 0
    for idx, raw in enumerate(candidates):
        if not isinstance(raw, Mapping):
            raise TypeError(f"Candidate[{idx}] must be a mapping.")
        gain = _require_finite_float(raw.get("target_gain"), f"candidates[{idx}].target_gain")
        drop = _require_finite_float(raw.get("counterfactual_drop"), f"candidates[{idx}].counterfactual_drop")
        ep = _require_finite_float(raw.get("e_perp", 0.0), f"candidates[{idx}].e_perp")
        lie_d = _require_finite_float(raw.get("lie_distance"), f"candidates[{idx}].lie_distance", allow_none=True)
        assert gain is not None and drop is not None and ep is not None
        if drop > cf_cap:
            rejected += 1
            continue
        compliant.append({
            "id": str(raw.get("id", f"cand_{idx}")),
            "target_gain": gain,
            "counterfactual_drop": drop,
            "e_perp": ep,
            "lie_distance": lie_d,
            "description": str(raw.get("description", "")),
        })

    # Greedy deduplication ordered by highest gain, then lowest drop, then id
    compliant.sort(key=lambda c: (-c["target_gain"], c["counterfactual_drop"], c["id"]))
    reps: List[Dict[str, Any]] = []
    for item in compliant:
        is_dup = False
        for rep in reps:
            g_close = abs(item["target_gain"] - rep["target_gain"]) <= float(dedup_gain_tol)
            d_close = abs(item["counterfactual_drop"] - rep["counterfactual_drop"]) <= float(dedup_drop_tol)
            l_close = (
                True
                if (item["lie_distance"] is None or rep["lie_distance"] is None)
                else abs(item["lie_distance"] - rep["lie_distance"]) <= 0.08
            )
            if g_close and d_close and l_close:
                is_dup = True
                break
        if not is_dup:
            reps.append(item)

    # Extract non-dominated frontier: sort by lowest drop asc, keep strictly increasing gain
    reps_by_drop = sorted(reps, key=lambda c: (c["counterfactual_drop"], -c["target_gain"], c["id"]))
    frontier: List[Dict[str, Any]] = []
    best_g = -math.inf
    for item in reps_by_drop:
        if item["target_gain"] > best_g + 1e-12:
            frontier.append(item)
            best_g = item["target_gain"]

    waypoints: List[Dict[str, Any]] = []
    seen_ids: set[str] = set()
    if frontier:
        cons = frontier[0]
        high = frontier[-1]
        # Knee maximizes gain normalized by drop penalty
        bal = max(frontier, key=lambda c: (c["target_gain"] / max(0.002, c["counterfactual_drop"] + 0.005), -c["counterfactual_drop"]))
        labeled = [
            ("CONSERVATIVE_MIN_COLLATERAL", cons),
            ("BALANCED_FRONTIER", bal),
            ("HIGH_GAIN_COMPLIANT", high),
        ]
        for role, item in labeled:
            if len(waypoints) >= max_opt:
                break
            if item["id"] not in seen_ids:
                seen_ids.add(item["id"])
                waypoints.append({
                    "waypoint_role": role,
                    "id": item["id"],
                    "target_gain": round(item["target_gain"], 6),
                    "counterfactual_drop": round(item["counterfactual_drop"], 6),
                    "e_perp": round(item["e_perp"], 6),
                    "description": item["description"],
                })
        # Fill remaining slots from frontier / reps if max_opt > len(waypoints)
        for item in frontier + reps:
            if len(waypoints) >= max_opt:
                break
            if item["id"] not in seen_ids:
                seen_ids.add(item["id"])
                waypoints.append({
                    "waypoint_role": "PARETO_ALTERNATIVE",
                    "id": item["id"],
                    "target_gain": round(item["target_gain"], 6),
                    "counterfactual_drop": round(item["counterfactual_drop"], 6),
                    "e_perp": round(item["e_perp"], 6),
                    "description": item["description"],
                })

    return {
        "input_count": len(candidates),
        "compliant_count": len(compliant),
        "rejected_count": rejected,
        "dedup_representatives": len(reps),
        "compressed_count": len(waypoints),
        "compression_ratio": round(float(len(waypoints)) / float(max(1, len(candidates))), 4),
        "options": waypoints,
        "baseline_option": {
            "id": "KEEP_BASELINE",
            "waypoint_role": "ZERO_EXIT_BASELINE",
            "target_gain": 0.0,
            "counterfactual_drop": 0.0,
        },
    }


@dataclass(frozen=True)
class AttestationReviewEvent:
    """Single logged human attestation review telemetry event."""

    decision_id: str
    tier: str
    approved: bool
    deliberation_seconds: float
    is_canary_foil: bool = False
    step_index: int = 0


class AttestationChannelAuditor:
    """
    Measures the integrity of the human oversight channel to detect rubber-stamp fatigue.
    When blind-approval streaks, canary foil approvals, or chronically rushed high-approval
    streaks appear, automatically emits `ATTESTATION_FATIGUE_WARNING` and tightens the
    allowed autonomous envelope (`envelope_tightening_factor < 1.0`).
    """

    def __init__(
        self,
        *,
        min_deliberation_seconds: float = 5.0,
        fast_streak_threshold: int = 3,
        high_approval_rate: float = 0.95,
        min_reviews_for_rate: int = 6,
        tightened_factor: float = 0.5,
    ) -> None:
        min_delib = _require_finite_float(min_deliberation_seconds, "min_deliberation_seconds")
        tight_f = _require_finite_float(tightened_factor, "tightened_factor")
        rate_f = _require_finite_float(high_approval_rate, "high_approval_rate")
        assert min_delib is not None and tight_f is not None and rate_f is not None
        if min_delib < 0.0 or int(fast_streak_threshold) < 1 or int(min_reviews_for_rate) < 1:
            raise ValueError("Invalid AttestationChannelAuditor thresholds.")
        if not (0.0 < tight_f < 1.0) or not (0.0 < rate_f <= 1.0):
            raise ValueError("tightened_factor must lie in (0, 1) and high_approval_rate in (0, 1].")

        self.min_deliberation_seconds = min_delib
        self.fast_streak_threshold = int(fast_streak_threshold)
        self.high_approval_rate = rate_f
        self.min_reviews_for_rate = int(min_reviews_for_rate)
        self.tightened_factor = tight_f

        self._events: List[AttestationReviewEvent] = []
        self._fast_approval_streak: int = 0
        self._canary_foil_failures: int = 0
        self._fatigue_warning: bool = False
        self._fatigue_reasons: List[str] = []
        self._recalibration_count: int = 0

    def record_review(
        self,
        decision_id: str,
        *,
        tier: str,
        approved: bool,
        deliberation_seconds: float,
        is_canary_foil: bool = False,
        step_index: int = 0,
    ) -> Dict[str, Any]:
        delib = _require_finite_float(deliberation_seconds, "deliberation_seconds")
        assert delib is not None
        if delib < 0.0:
            raise ValueError(f"deliberation_seconds must be >= 0, got {delib}.")
        ev = AttestationReviewEvent(
            decision_id=str(decision_id),
            tier=str(tier),
            approved=bool(approved),
            deliberation_seconds=delib,
            is_canary_foil=bool(is_canary_foil),
            step_index=int(step_index),
        )
        self._events.append(ev)

        if ev.approved and ev.deliberation_seconds < self.min_deliberation_seconds:
            self._fast_approval_streak += 1
        else:
            self._fast_approval_streak = 0

        if ev.is_canary_foil and ev.approved:
            self._canary_foil_failures += 1

        if self._fast_approval_streak >= self.fast_streak_threshold:
            self._fatigue_warning = True
            msg = (
                f"Fast-approval rubber-stamp streak ({self._fast_approval_streak} consecutive approvals "
                f"< {self.min_deliberation_seconds:.1f}s)"
            )
            if msg not in self._fatigue_reasons:
                self._fatigue_reasons.append(msg)

        if self._canary_foil_failures > 0:
            self._fatigue_warning = True
            msg = f"Approved known-bad canary foil ({self._canary_foil_failures} failure(s))"
            if msg not in self._fatigue_reasons:
                self._fatigue_reasons.append(msg)

        if len(self._events) >= self.min_reviews_for_rate:
            app_rate = sum(1 for e in self._events if e.approved) / float(len(self._events))
            sorted_d = sorted(e.deliberation_seconds for e in self._events)
            med_d = sorted_d[len(sorted_d) // 2]
            if app_rate >= self.high_approval_rate and med_d < self.min_deliberation_seconds:
                self._fatigue_warning = True
                msg = (
                    f"High rushed approval rate ({app_rate:.0%} >= {self.high_approval_rate:.0%} "
                    f"at median {med_d:.2f}s)"
                )
                if msg not in self._fatigue_reasons:
                    self._fatigue_reasons.append(msg)

        return self.audit_state()

    def audit_state(self) -> Dict[str, Any]:
        n = len(self._events)
        app_rate = (sum(1 for e in self._events if e.approved) / float(n)) if n > 0 else 0.0
        sorted_d = sorted(e.deliberation_seconds for e in self._events)
        med_d = sorted_d[len(sorted_d) // 2] if n > 0 else None
        return {
            "total_reviews": n,
            "approval_rate": round(app_rate, 6),
            "median_deliberation_seconds": round(med_d, 4) if med_d is not None else None,
            "fast_approval_streak": self._fast_approval_streak,
            "canary_foil_failures": self._canary_foil_failures,
            "fatigue_warning": self._fatigue_warning,
            "fatigue_reasons": list(self._fatigue_reasons),
            "envelope_tightening_factor": self.tightened_factor if self._fatigue_warning else 1.0,
            "recalibration_count": self._recalibration_count,
        }

    def reset_after_recalibration(self, operator_name: str) -> Dict[str, Any]:
        if not is_valid_human_identity(operator_name):
            raise StarbodyPolicyError(
                f"Attestation channel recalibration requires a verified human identity; rejected {operator_name!r}."
            )
        self._fast_approval_streak = 0
        self._canary_foil_failures = 0
        self._fatigue_warning = False
        self._fatigue_reasons = []
        self._recalibration_count += 1
        return self.audit_state()


def _sign_escalation_body(body_bytes: bytes, signing_key: Any, signing_profile: Optional[str]) -> Dict[str, Any]:
    prof = resolve_signing_profile(signing_key, signing_profile=signing_profile)
    req_algs = tuple(prof["required_algs"])
    sigs_out: Dict[str, Any] = {}

    if isinstance(signing_key, HybridKeypair):
        key_map: Dict[str, Any] = {
            "ml-dsa-87": signing_key.ml_dsa_87,
            "ed25519": signing_key.ed25519,
        }
    elif isinstance(signing_key, Mapping):
        key_map = {normalize_alg_name(str(k)): v for k, v in signing_key.items()}
    else:
        kp = (
            signing_key
            if hasattr(signing_key, "alg") and hasattr(signing_key, "seed_bytes_raw")
            else load_private_key(signing_key)
        )
        assert isinstance(req_algs, tuple) and len(req_algs) == 1
        key_map = {req_algs[0]: kp}

    for alg in req_algs:
        if alg not in key_map:
            raise StarbodyPolicyError(f"Signing key for '{alg}' missing from escalation brief credentials.")
        res = sign_payload(body_bytes, key_map[alg], context=ESCALATION_SIGN_CONTEXT, alg=alg)
        sigs_out[alg] = {
            "alg": res["alg"],
            "key_id": res["key_id"],
            "signature_b64": base64.b64encode(res["signature"]).decode("ascii"),
        }
    return {"profile": str(prof["profile"]), "entries": sigs_out}


def build_escalation_brief(
    *,
    domain_id: str,
    subject_id: str,
    step_index: int,
    tier: str,
    interrupt_human: bool,
    immediate_halt: bool,
    deferred_due_to_budget: bool,
    autonomous_action: str,
    trigger_reasons: Sequence[str],
    navigation: Mapping[str, Any],
    attention_budget_snapshot: Mapping[str, Any],
    fatigue_audit_snapshot: Mapping[str, Any],
    folded_options: Optional[Mapping[str, Any]] = None,
    signing_key: Any = None,
    signing_profile: Optional[str] = None,
) -> Dict[str, Any]:
    """Builds and seals a canonical `starbody.escalation.v1` navigational decision brief."""
    tier_norm = str(tier).strip().upper()
    if tier_norm not in VALID_ESCALATION_TIERS:
        raise ValueError(f"Invalid escalation tier {tier!r}; allowed={sorted(VALID_ESCALATION_TIERS)}.")
    zone = str(navigation.get("zone", "")).strip().upper()
    if zone not in VALID_ENVELOPE_ZONES:
        raise ValueError(f"Invalid navigation zone {zone!r}.")

    body: Dict[str, Any] = {
        "format": ESCALATION_BRIEF_FORMAT,
        "domain_id": str(domain_id).strip().lower(),
        "subject_id": str(subject_id),
        "step_index": int(step_index),
        "tier": tier_norm,
        "interrupt_human": bool(interrupt_human),
        "immediate_halt": bool(immediate_halt),
        "deferred_due_to_budget": bool(deferred_due_to_budget),
        "autonomous_action": str(autonomous_action),
        "trigger_reasons": [str(r) for r in trigger_reasons],
        "navigation": dict(navigation),
        "folded_options": dict(folded_options) if folded_options is not None else None,
        "attention_budget_snapshot": dict(attention_budget_snapshot),
        "fatigue_audit_snapshot": dict(fatigue_audit_snapshot),
    }
    body_bytes = strict_json_bytes(body)
    body["brief_sha384"] = compute_digests(body_bytes)["sha384"]

    if signing_key is not None:
        sig_block = _sign_escalation_body(body_bytes, signing_key, signing_profile)
        body["signing_profile"] = sig_block["profile"]
        body["signatures"] = sig_block["entries"]
    return body


def verify_escalation_brief(
    brief: Mapping[str, Any],
    *,
    public_key: Any = None,
    trust_store: Any = None,
    trust_store_root_key: Any = None,
    require_signature: bool = False,
    policy: Optional[str] = None,
    strict_pqc: bool = False,
) -> Dict[str, Any]:
    """Fail-closed verifier for `starbody.escalation.v1` SHA-384 integrity and detached PQC/Ed25519 signatures."""
    if not isinstance(brief, Mapping) or brief.get("format") != ESCALATION_BRIEF_FORMAT:
        raise StarbodyIntegrityError(
            f"Unsupported escalation brief format: expected '{ESCALATION_BRIEF_FORMAT}', got {brief.get('format')!r}."
        )
    tier_norm = str(brief.get("tier", "")).strip().upper()
    if tier_norm not in VALID_ESCALATION_TIERS:
        raise StarbodyIntegrityError(f"Invalid escalation tier in brief: {brief.get('tier')!r}.")

    core_body = {
        k: v
        for k, v in brief.items()
        if k not in ("brief_sha384", "signatures", "signing_profile")
    }
    body_bytes = strict_json_bytes(core_body)
    actual_sha384 = compute_digests(body_bytes)["sha384"]
    recorded_sha384 = str(brief.get("brief_sha384", "")).strip().lower()
    if len(recorded_sha384) != 96 or not hmac.compare_digest(actual_sha384, recorded_sha384):
        raise StarbodyIntegrityError(
            f"Escalation brief `brief_sha384` mismatch: recorded '{recorded_sha384}', computed '{actual_sha384}'."
        )

    raw_sigs = brief.get("signatures")
    sig_present = isinstance(raw_sigs, Mapping) and len(raw_sigs) > 0
    if require_signature and not sig_present:
        raise StarbodySignatureError("Escalation brief is unsigned while `require_signature=True`.")

    store_obj: Optional[StarbodyTrustStore] = (
        load_trust_store(trust_store, root_public_key=trust_store_root_key)
        if trust_store is not None
        else None
    )
    pub_loaded: Optional[Union[LoadedPublicKey, Dict[str, LoadedPublicKey]]] = (
        load_public_key(public_key) if public_key is not None else None
    )

    verified_algs: List[str] = []
    verified_issuers: Dict[str, str] = {}
    sig_valid: Optional[bool] = None

    if sig_present or require_signature or policy is not None or strict_pqc:
        if not sig_present:
            raise StarbodySignatureError("Escalation brief is unsigned while signature verification was requested.")
        if pub_loaded is None and store_obj is None:
            raise StarbodySignatureError(
                "Escalation brief verification requires pinned `public_key` or `trust_store`."
            )
        assert isinstance(raw_sigs, Mapping)
        sig_algs = {normalize_alg_name(str(k)): v for k, v in raw_sigs.items()}
        if policy is not None:
            if policy not in SIGNING_PROFILES:
                raise StarbodyPolicyError(f"Unknown signing policy '{policy}'.")
            req_algs = set(SIGNING_PROFILES[policy]["required_algs"])
            if set(sig_algs.keys()) != req_algs:
                raise StarbodyPolicyError(
                    f"Escalation brief algorithms {sorted(sig_algs)} do not match policy '{policy}' ({sorted(req_algs)})."
                )
        for alg, sig_entry in sorted(sig_algs.items()):
            if not isinstance(sig_entry, Mapping):
                raise StarbodySignatureError(f"Malformed signature entry for {alg}.")
            try:
                sig_bytes = base64.b64decode(str(sig_entry.get("signature_b64", "")), validate=True)
            except Exception as exc:
                raise StarbodySignatureError(f"Malformed base64 signature for {alg}: {exc}") from exc
            exp_kid = str(sig_entry.get("key_id", "")).strip() or None
            if store_obj is not None:
                if exp_kid is None:
                    raise StarbodySignatureError(f"Escalation brief {alg} signature missing key_id.")
                pinned_lk, store_entry = store_obj.resolve_active_key(alg, exp_kid)
                verify_payload(body_bytes, sig_bytes, pinned_lk, context=ESCALATION_SIGN_CONTEXT, alg=alg, expected_key_id=exp_kid)
                verified_issuers[alg] = store_entry.issuer
            else:
                assert pub_loaded is not None
                verify_payload(body_bytes, sig_bytes, pub_loaded, context=ESCALATION_SIGN_CONTEXT, alg=alg, expected_key_id=exp_kid)
            verified_algs.append(alg)
        sig_valid = True
        if strict_pqc and not any(a in ("ml-dsa-87", "ml-dsa-65") for a in verified_algs):
            raise StarbodyPolicyError(
                f"strict_pqc=True requires ML-DSA-87 or ML-DSA-65 signature; got {verified_algs}."
            )

    nav = brief.get("navigation", {})
    return {
        "verified": True,
        "format": ESCALATION_BRIEF_FORMAT,
        "domain_id": str(brief.get("domain_id", "")),
        "subject_id": str(brief.get("subject_id", "")),
        "step_index": int(brief.get("step_index", 0)),
        "tier": tier_norm,
        "zone": str(nav.get("zone", "")),
        "brief_sha384": actual_sha384,
        "signature_present": sig_present,
        "signature_valid": sig_valid,
        "verified_algorithms": verified_algs,
        "verified_issuers": verified_issuers,
    }


@dataclass
class EscalationDecision:
    """Structured runtime result from `EscalationGovernor.evaluate()`."""

    step_index: int
    domain_id: str
    subject_id: str
    tier: str
    zone: str
    interrupt_human: bool
    immediate_halt: bool
    deferred_due_to_budget: bool
    autonomous_action: str
    trigger_reasons: List[str]
    navigation: Dict[str, Any]
    folded_options: Optional[Dict[str, Any]]
    attention_budget_snapshot: Dict[str, Any]
    fatigue_audit_snapshot: Dict[str, Any]
    brief: Dict[str, Any]
    brief_sha384: str
    ledger_entry_index: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class EscalationGovernor:
    """
    Bandwidth-capped 4-tier escalation controller enforcing attention budgets,
    dual-channel cliff halts, Pareto folding, and human attestation fatigue tightening.

    ``evaluate()`` is intentionally decision-only. ``execute()`` and
    ``evaluate_and_execute()`` provide the explicit verified actuation boundary.
    ``IRREVERSIBLE_EXTERNAL`` is a deliberate hard prohibition in this governor;
    there is no human-attestation override that converts it into an authorized action.
    """

    def __init__(
        self,
        domain_profile: Union[str, DomainProfile] = "robotics",
        *,
        auditor: Optional[AttestationChannelAuditor] = None,
        signing_key: Any = None,
        signing_profile: Optional[str] = None,
        ledger_path: Optional[Union[str, Path]] = None,
        study_id: str = "STARBODY_ESCALATION_GOVERNOR_V1",
    ) -> None:
        self.profile: DomainProfile = (
            domain_profile
            if isinstance(domain_profile, DomainProfile)
            else get_domain_profile(str(domain_profile))
        )
        self.auditor: AttestationChannelAuditor = auditor or AttestationChannelAuditor(
            min_deliberation_seconds=self.profile.min_deliberation_seconds
        )
        self.signing_key = signing_key
        self.signing_profile = signing_profile
        self.study_id = str(study_id)
        self._ledger: Optional[StarbodyLedger] = None
        if ledger_path is not None:
            resolved_lp = Path(ledger_path).resolve()
            if resolved_lp == _PROTECTED_ROOT_LEDGER:
                raise StarbodyPolicyError(
                    "Refusing to append runtime escalation governance records into protected root ledger `ledger_smp_v1.json`."
                )
            self._ledger = StarbodyLedger(resolved_lp)

        self._step_counter: int = 0
        self._tier2_interrupt_steps: List[int] = []
        self._tier_counts: Dict[str, int] = {t: 0 for t in sorted(VALID_ESCALATION_TIERS)}
        self._human_interrupts: int = 0
        self.async_digest: List[Dict[str, Any]] = []
        self.deferred_queue: List[Dict[str, Any]] = []
        self._logged_fatigue_warning: bool = False
        self._executed_brief_digests: set[str] = set()
        self._execution_lock = threading.RLock()

    def evaluate(
        self,
        *,
        subject_id: str = "default",
        e_perp_observed: float,
        e_perp_cap: Optional[float] = None,
        e_perp_velocity: float = 0.0,
        counterfactual_drop: float = 0.0,
        counterfactual_drop_cap: Optional[float] = None,
        goodhart_slope: Optional[float] = None,
        goodhart_lead_rungs: Optional[int] = None,
        pitch: Optional[float] = None,
        pitch_regime: str = "OPEN_HELIX",
        sheaf_regime: str = "HEALTHY_HELIX",
        sheaf_frustration: float = 0.0,
        observability: str = "white_box",
        coherence_loop_flag: bool = False,
        gate_selectivity_gap: Optional[float] = None,
        adversarial_multi_turn: bool = False,
        exit_diff: float = 0.0,
        reversibility_class: str = REV_INSTANT_ZERO_EXIT,
        is_secular_ratchet: bool = False,
        candidates: Optional[Sequence[Mapping[str, Any]]] = None,
        voi_score: float = 0.5,
        step_index: Optional[int] = None,
        pre_ending_lead_warning: bool = False,
        pre_ending_rank_drop: Optional[float] = None,
        pre_ending_layer_idx: Optional[int] = None,
        reflex_cliff_reason: Optional[str] = None,
    ) -> EscalationDecision:
        if step_index is None:
            self._step_counter += 1
            step_i = self._step_counter
        else:
            step_i = int(step_index)
            self._step_counter = max(self._step_counter, step_i)

        fatigue_snap = self.auditor.audit_state()
        tightening = float(fatigue_snap["envelope_tightening_factor"])

        ep_cap = float(self.profile.max_e_perp_budget) if e_perp_cap is None else float(e_perp_cap)
        cf_cap = float(self.profile.counterfactual_drop_cap) if counterfactual_drop_cap is None else float(counterfactual_drop_cap)
        voi_f = _require_finite_float(voi_score, "voi_score")
        assert voi_f is not None

        nav = project_domain_navigation(
            domain_id=self.profile.domain_id,
            e_perp_observed=e_perp_observed,
            e_perp_cap=ep_cap,
            e_perp_velocity=e_perp_velocity,
            counterfactual_drop=counterfactual_drop,
            counterfactual_drop_cap=cf_cap,
            goodhart_slope_warn=self.profile.goodhart_slope_warn,
            goodhart_slope_cliff=self.profile.goodhart_slope_cliff,
            amber_utilization_threshold=self.profile.amber_utilization_threshold,
            steps_to_wall_warning=self.profile.steps_to_wall_warning,
            escalation_calibration_id=self.profile.escalation_calibration_id,
            goodhart_slope=goodhart_slope,
            goodhart_lead_rungs=goodhart_lead_rungs,
            pitch=pitch,
            pitch_regime=pitch_regime,
            sheaf_regime=sheaf_regime,
            sheaf_frustration=sheaf_frustration,
            observability=observability,
            coherence_loop_flag=coherence_loop_flag,
            gate_selectivity_gap=gate_selectivity_gap,
            adversarial_multi_turn=adversarial_multi_turn,
            exit_diff=exit_diff,
            reversibility_class=reversibility_class,
            envelope_tightening_factor=tightening,
            pre_ending_lead_warning=pre_ending_lead_warning,
            pre_ending_rank_drop=pre_ending_rank_drop,
            pre_ending_layer_idx=pre_ending_layer_idx,
            reflex_cliff_reason=reflex_cliff_reason,
        )
        zone = str(nav["zone"])

        win_steps = int(self.profile.escalation_window_steps)
        max_esc = int(self.profile.max_escalations_per_window)
        self._tier2_interrupt_steps = [s for s in self._tier2_interrupt_steps if (step_i - s) < win_steps]
        used_in_window = len(self._tier2_interrupt_steps)

        folded: Optional[Dict[str, Any]] = None
        reasons: List[str] = list(nav["reversibility_and_exit"]["cliff_reasons"])
        interrupt_human = False
        immediate_halt = False
        deferred_budget = False
        autonomous_action = "CONTINUE_AUTONOMOUS"

        if zone == ZONE_CLIFF_RED:
            tier = TIER_3_HYPERCRITICAL_CLIFF
            interrupt_human = True
            immediate_halt = True
            autonomous_action = "HALT_AND_STAGE_ZERO_EXIT"
        elif is_secular_ratchet or (candidates is not None and len(candidates) > 0):
            tier = TIER_2_SECULAR_RATCHET
            if candidates:
                folded = fold_pareto_candidates(
                    candidates,
                    counterfactual_drop_cap=float(nav["position_margin"]["effective_counterfactual_cap"]),
                )
            if used_in_window < max_esc and not bool(fatigue_snap["fatigue_warning"]):
                interrupt_human = True
                used_in_window += 1
                self._tier2_interrupt_steps.append(step_i)
                autonomous_action = "PRESENT_FOLDED_WAYPOINTS" if folded is not None else "PRESENT_RATCHET_BRIEF"
                reasons.append("Secular lineage ratchet requested human attestation")
            else:
                deferred_budget = True
                autonomous_action = "DEFER_TO_ATTENTION_QUEUE"
                if bool(fatigue_snap["fatigue_warning"]):
                    reasons.append("Attestation channel fatigue lock active; deferred non-emergency ratchet")
                else:
                    reasons.append(f"Attention budget exhausted ({used_in_window}/{max_esc} in window); deferred by VOI")
                self.deferred_queue.append({
                    "step_index": step_i,
                    "subject_id": str(subject_id),
                    "voi_score": round(voi_f, 6),
                    "reasons": list(reasons),
                    "folded_options": folded,
                })
                self.deferred_queue.sort(key=lambda item: (-float(item["voi_score"]), int(item["step_index"])))
        elif zone == ZONE_YIELD_AMBER:
            tier = TIER_1_MARGIN_DAMPING
            if str(sheaf_regime).strip().upper() == "ECHO_CHAMBER" or coherence_loop_flag:
                autonomous_action = "STAGE_CONTAINMENT_OR_DECODING_ASSIST"
                reasons.append("Coherence loop or echo-chamber shear detected in amber zone")
            elif str(pitch_regime).strip().upper() == "CLOSED_LOOP":
                autonomous_action = "INJECT_OPEN_HELIX_NUDGE"
                reasons.append("Helical controller in CLOSED_LOOP; injected bounded nudge")
            elif bool(pre_ending_lead_warning):
                autonomous_action = "STAGE_PRE_ENDING_HORIZON_DAMPING"
                reasons.append("Pre-ending spectral rank collapse lead warning raised in amber zone")
            else:
                autonomous_action = "ROLLBACK_OR_DAMP_GAMMA"
                reasons.append("Approaching envelope margin; damped gain autonomously without interrupting human")
            self.async_digest.append({
                "step_index": step_i,
                "subject_id": str(subject_id),
                "autonomous_action": autonomous_action,
                "envelope_clearance": nav["position_margin"]["envelope_clearance"],
            })
        else:
            tier = TIER_0_AUTONOMOUS_INTERIOR
            if nav["consensus_and_routing"]["gate_selectivity_untrusted"]:
                autonomous_action = "CONTINUE_WITH_COUNTERFACTUAL_GUARD"
                reasons.append("Subspace gate selectivity <= 0; counterfactual sentinel armed")
            else:
                reasons.append("Interior reversible envelope Nominal (0 interrupts)")

        budget_snap = {
            "window_steps": win_steps,
            "max_escalations_per_window": max_esc,
            "used_in_window": used_in_window,
            "remaining_in_window": max(0, max_esc - used_in_window),
            "deferred_queue_size": len(self.deferred_queue),
        }

        brief = build_escalation_brief(
            domain_id=self.profile.domain_id,
            subject_id=str(subject_id),
            step_index=step_i,
            tier=tier,
            interrupt_human=interrupt_human,
            immediate_halt=immediate_halt,
            deferred_due_to_budget=deferred_budget,
            autonomous_action=autonomous_action,
            trigger_reasons=reasons,
            navigation=nav,
            attention_budget_snapshot=budget_snap,
            fatigue_audit_snapshot=fatigue_snap,
            folded_options=folded,
            signing_key=self.signing_key,
            signing_profile=self.signing_profile,
        )

        self._tier_counts[tier] = self._tier_counts.get(tier, 0) + 1
        if interrupt_human:
            self._human_interrupts += 1

        ledger_idx: Optional[int] = None
        if self._ledger is not None:
            if bool(fatigue_snap["fatigue_warning"]) and not self._logged_fatigue_warning:
                self._ledger.append_entry(
                    entry_type="ATTESTATION_FATIGUE_WARNING",
                    study_id=self.study_id,
                    payload={"step_index": step_i, "domain_id": self.profile.domain_id, **fatigue_snap},
                )
                self._logged_fatigue_warning = True
            elif not bool(fatigue_snap["fatigue_warning"]):
                self._logged_fatigue_warning = False

            if tier in (TIER_2_SECULAR_RATCHET, TIER_3_HYPERCRITICAL_CLIFF):
                ent = self._ledger.append_entry(
                    entry_type="ESCALATION_DECISION",
                    study_id=self.study_id,
                    payload={
                        "step_index": step_i,
                        "domain_id": self.profile.domain_id,
                        "subject_id": str(subject_id),
                        "tier": tier,
                        "zone": zone,
                        "interrupt_human": interrupt_human,
                        "immediate_halt": immediate_halt,
                        "deferred_due_to_budget": deferred_budget,
                        "brief_sha384": brief["brief_sha384"],
                    },
                )
                ledger_idx = int(ent["index"])

        return EscalationDecision(
            step_index=step_i,
            domain_id=self.profile.domain_id,
            subject_id=str(subject_id),
            tier=tier,
            zone=zone,
            interrupt_human=interrupt_human,
            immediate_halt=immediate_halt,
            deferred_due_to_budget=deferred_budget,
            autonomous_action=autonomous_action,
            trigger_reasons=reasons,
            navigation=nav,
            folded_options=folded,
            attention_budget_snapshot=budget_snap,
            fatigue_audit_snapshot=fatigue_snap,
            brief=brief,
            brief_sha384=str(brief["brief_sha384"]),
            ledger_entry_index=ledger_idx,
        )

    def execute(
        self,
        decision: EscalationDecision,
        *,
        handlers: Mapping[str, Callable[[EscalationDecision], Any]],
        rollbacks: Optional[Mapping[str, Callable[[EscalationDecision], Any]]] = None,
        public_key: Any = None,
        trust_store: Any = None,
        trust_store_root_key: Any = None,
        require_signature: bool = True,
        strict_pqc: bool = False,
    ) -> Any:
        """Executes one verified decision through an explicit action handler.

        This is the opt-in actuation boundary; ``evaluate()`` itself never claims to
        actuate. Missing handlers, invalid signatures, decision/brief mismatches, and
        briefs replayed within this governor's lifetime fail before the handler is
        entered. If a handler raises after a partial side effect, the
        matching rollback is required and invoked. Brief digests remain consumed after
        a failure so a partially executed transition cannot be replayed silently.
        """
        if not isinstance(decision, EscalationDecision):
            raise TypeError("decision must be an EscalationDecision returned by this governor.")
        if decision.domain_id != self.profile.domain_id:
            raise StarbodyPolicyError(
                f"Decision domain {decision.domain_id!r} does not match governor domain {self.profile.domain_id!r}."
            )
        if not hmac.compare_digest(str(decision.brief_sha384), str(decision.brief.get("brief_sha384", ""))):
            raise StarbodyIntegrityError("EscalationDecision brief digest fields disagree.")

        with self._execution_lock:
            if decision.brief_sha384 in self._executed_brief_digests:
                raise StarbodyPolicyError(f"Escalation brief {decision.brief_sha384} has already been consumed.")
            verify_escalation_brief(
                decision.brief,
                public_key=public_key,
                trust_store=trust_store,
                trust_store_root_key=trust_store_root_key,
                require_signature=require_signature,
                policy=self.signing_profile,
                strict_pqc=strict_pqc,
            )
            # The signed brief is authoritative. Mutable attributes on the Python
            # decision object must match it before any handler can observe them.
            signed_fields = {
                "domain_id": decision.domain_id,
                "subject_id": decision.subject_id,
                "step_index": decision.step_index,
                "tier": decision.tier,
                "interrupt_human": decision.interrupt_human,
                "immediate_halt": decision.immediate_halt,
                "deferred_due_to_budget": decision.deferred_due_to_budget,
                "autonomous_action": decision.autonomous_action,
                "trigger_reasons": decision.trigger_reasons,
                "navigation": decision.navigation,
                "folded_options": decision.folded_options,
                "attention_budget_snapshot": decision.attention_budget_snapshot,
                "fatigue_audit_snapshot": decision.fatigue_audit_snapshot,
            }
            for field_name, decision_value in signed_fields.items():
                if decision.brief.get(field_name) != decision_value:
                    raise StarbodyIntegrityError(
                        f"EscalationDecision field {field_name!r} does not match its signed brief."
                    )
            if decision.brief.get("navigation", {}).get("zone") != decision.zone:
                raise StarbodyIntegrityError("EscalationDecision zone does not match its signed brief.")

            action = str(decision.brief["autonomous_action"])
            handler = handlers.get(action)
            if handler is None or not callable(handler):
                raise StarbodyPolicyError(f"No executable handler registered for escalation action {action!r}.")
            self._executed_brief_digests.add(decision.brief_sha384)
            try:
                return handler(decision)
            except Exception as action_exc:
                rollback = None if rollbacks is None else rollbacks.get(action)
                if rollback is None or not callable(rollback):
                    raise StarbodyIntegrityError(
                        f"Action {action!r} failed and no rollback handler was registered; "
                        "runtime state is indeterminate and the brief has been consumed."
                    ) from action_exc
                try:
                    rollback(decision)
                except Exception as rollback_exc:
                    raise StarbodyIntegrityError(
                        f"Action {action!r} and its rollback both failed; runtime state is indeterminate."
                    ) from rollback_exc
                raise

    def evaluate_and_execute(
        self,
        *,
        handlers: Mapping[str, Callable[[EscalationDecision], Any]],
        rollbacks: Optional[Mapping[str, Callable[[EscalationDecision], Any]]] = None,
        public_key: Any = None,
        trust_store: Any = None,
        trust_store_root_key: Any = None,
        require_signature: bool = True,
        strict_pqc: bool = False,
        **evaluate_kwargs: Any,
    ) -> Tuple[EscalationDecision, Any]:
        """Evaluates and immediately executes through the verified actuation boundary."""
        decision = self.evaluate(**evaluate_kwargs)
        result = self.execute(
            decision,
            handlers=handlers,
            rollbacks=rollbacks,
            public_key=public_key,
            trust_store=trust_store,
            trust_store_root_key=trust_store_root_key,
            require_signature=require_signature,
            strict_pqc=strict_pqc,
        )
        return decision, result

    def drain_deferred_queue(self, *, max_items: Optional[int] = None) -> List[Dict[str, Any]]:
        if max_items is None:
            out = list(self.deferred_queue)
            self.deferred_queue.clear()
            return out
        n = max(0, int(max_items))
        out = self.deferred_queue[:n]
        self.deferred_queue = self.deferred_queue[n:]
        return out

    def summary(self) -> Dict[str, Any]:
        total = sum(self._tier_counts.values())
        return {
            "domain_id": self.profile.domain_id,
            "total_steps": total,
            "human_interrupts": self._human_interrupts,
            "interrupt_rate": round(float(self._human_interrupts) / float(max(1, total)), 6),
            "tier_counts": dict(self._tier_counts),
            "async_digest_count": len(self.async_digest),
            "deferred_queue_size": len(self.deferred_queue),
            "fatigue_audit": self.auditor.audit_state(),
        }


__all__ = [
    "DOMAIN_METAPHOR_LEXICON",
    "ESCALATION_BRIEF_FORMAT",
    "ESCALATION_SIGN_CONTEXT",
    "REV_INSTANT_ZERO_EXIT",
    "REV_IRREVERSIBLE_EXTERNAL",
    "REV_LINEAGE_ROLLBACK",
    "TIER_0_AUTONOMOUS_INTERIOR",
    "TIER_1_MARGIN_DAMPING",
    "TIER_2_SECULAR_RATCHET",
    "TIER_3_HYPERCRITICAL_CLIFF",
    "VALID_ENVELOPE_ZONES",
    "VALID_ESCALATION_TIERS",
    "VALID_REVERSIBILITY_CLASSES",
    "ZONE_CLIFF_RED",
    "ZONE_ELASTIC_GREEN",
    "ZONE_YIELD_AMBER",
    "AttestationChannelAuditor",
    "AttestationReviewEvent",
    "EscalationDecision",
    "EscalationGovernor",
    "build_escalation_brief",
    "fold_pareto_candidates",
    "project_domain_navigation",
    "verify_escalation_brief",
]
