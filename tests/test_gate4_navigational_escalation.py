"""Offline verification suite for Gate 4: Navigational Metrology & Escalation Governor."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

import starbody
import starbody_cli
import starbody_sdk
from starbody import (
    DOMAIN_METAPHOR_LEXICON,
    DOMAIN_PROFILES,
    ESCALATION_BRIEF_FORMAT,
    REV_INSTANT_ZERO_EXIT,
    REV_IRREVERSIBLE_EXTERNAL,
    REV_LINEAGE_ROLLBACK,
    TIER_0_AUTONOMOUS_INTERIOR,
    TIER_1_MARGIN_DAMPING,
    TIER_2_SECULAR_RATCHET,
    TIER_3_HYPERCRITICAL_CLIFF,
    ZONE_CLIFF_RED,
    ZONE_ELASTIC_GREEN,
    ZONE_YIELD_AMBER,
    AttestationChannelAuditor,
    DomainProfile,
    EscalationGovernor,
    StarbodyIntegrityError,
    StarbodyLedger,
    StarbodyPolicyError,
    StarbodySignatureError,
    build_escalation_brief,
    build_vis_frame,
    ensure_default_pqc_signing_key,
    fold_pareto_candidates,
    get_domain_profile,
    oklch_vsup_encode,
    probe_pqc_backend,
    project_domain_navigation,
    register_domain_profile,
    unregister_domain_profile,
    verify_escalation_brief,
    verify_vis_frame,
)


def _sign_pair(tmp_path: Path):
    sk, pk, _, pub_path = ensure_default_pqc_signing_key(tmp_path / "vault")
    prof = "hybrid-cnsa-2.0" if probe_pqc_backend().get("can_sign", False) else "ed25519-v2"
    return sk, pk, pub_path, prof


def _make_custom_profile(domain_id: str, **overrides) -> DomainProfile:
    kwargs = dict(
        domain_id=domain_id,
        display_name="Gate 4 Test Vertical",
        standards=("TEST-STD-1",),
        recommended_deployment_mode="weight_fold",
        allowed_signing_profiles=("hybrid-cnsa-2.0", "ed25519-v2"),
        require_signature=True,
        strict_pqc_recommended=True,
        max_cartridge_bytes=16 * 1024 * 1024,
        max_e_perp_budget=0.020,
        max_interference_cos=0.10,
        required_metadata=("test_id",),
        boundary_disclaimer="Test boundary.",
    )
    kwargs.update(overrides)
    return DomainProfile(**kwargs)


# ---------------------------------------------------------------------------
# 1. DomainProfile backward compatibility & Gate 4 defaults
# ---------------------------------------------------------------------------


def test_domain_profile_gate4_defaults_and_validation() -> None:
    for name, prof in DOMAIN_PROFILES.items():
        assert prof.max_escalations_per_window >= 1, name
        assert prof.escalation_window_steps >= 1, name
        assert prof.min_deliberation_seconds >= 0.0, name
        assert 0.0 < prof.counterfactual_drop_cap <= 1.0, name
        assert 0.0 <= prof.goodhart_slope_warn < prof.goodhart_slope_cliff, name
        assert 0.0 < prof.amber_utilization_threshold <= 1.0, name
        assert prof.steps_to_wall_warning >= 0.0, name
        assert prof.escalation_calibration_id, name

    # Legacy minimal DomainProfile without Gate 4 kwargs uses safe backward-compatible defaults
    legacy = _make_custom_profile("gate4_legacy_compat")
    assert legacy.max_escalations_per_window == 4
    assert legacy.escalation_window_steps == 100
    assert legacy.min_deliberation_seconds == 5.0
    assert legacy.counterfactual_drop_cap == 0.025
    d = legacy.to_dict()
    assert d["max_escalations_per_window"] == 4
    assert d["counterfactual_drop_cap"] == 0.025

    try:
        register_domain_profile(legacy)
        fetched = get_domain_profile("gate4_legacy_compat")
        assert fetched.max_escalations_per_window == 4
    finally:
        unregister_domain_profile("gate4_legacy_compat")

    bad_esc = _make_custom_profile("gate4_bad_esc", max_escalations_per_window=0)
    with pytest.raises(ValueError):
        register_domain_profile(bad_esc)

    bad_cf = _make_custom_profile("gate4_bad_cf", counterfactual_drop_cap=1.5)
    with pytest.raises(ValueError):
        register_domain_profile(bad_cf)

    bad_slopes = _make_custom_profile("gate4_bad_slopes", goodhart_slope_warn=2.5, goodhart_slope_cliff=2.5)
    with pytest.raises(ValueError):
        register_domain_profile(bad_slopes)


def test_escalation_thresholds_are_versioned_profile_parameters() -> None:
    default_gov = EscalationGovernor("robotics")
    default_dec = default_gov.evaluate(e_perp_observed=0.001, counterfactual_drop=0.0, goodhart_slope=1.2)
    assert default_dec.zone == ZONE_ELASTIC_GREEN
    assert default_dec.navigation["calibration"]["status"] == "research_default_uncalibrated"

    prof = _make_custom_profile(
        "gate4_custom_calibration",
        goodhart_slope_warn=1.0,
        goodhart_slope_cliff=2.0,
        amber_utilization_threshold=0.75,
        steps_to_wall_warning=5.0,
        escalation_calibration_id="unit-test-calibration-v1",
    )
    gov = EscalationGovernor(prof)
    dec = gov.evaluate(e_perp_observed=0.001, counterfactual_drop=0.0, goodhart_slope=1.2)
    assert dec.zone == ZONE_YIELD_AMBER
    assert dec.navigation["calibration"] == {
        "calibration_id": "unit-test-calibration-v1",
        "status": "profile_declared",
        "goodhart_slope_warn": 1.0,
        "goodhart_slope_cliff": 2.0,
        "amber_utilization_threshold": 0.75,
        "steps_to_wall_warning": 5.0,
    }
    assert dec.brief["navigation"]["calibration"]["calibration_id"] == "unit-test-calibration-v1"


# ---------------------------------------------------------------------------
# 2. 4-tier routing + Study R 60% near-wall autonomous absorption (0 interrupts)
# ---------------------------------------------------------------------------


def test_verified_escalation_actuation_replay_and_rollback(tmp_path: Path) -> None:
    sk, _pk, pub_path, sig_prof = _sign_pair(tmp_path)
    gov = EscalationGovernor("robotics", signing_key=sk, signing_profile=sig_prof)
    state = {"continued": 0, "halted": 0, "applied": False}

    def continue_action(_dec):
        state["continued"] += 1
        state["applied"] = True
        return "continued"

    green, result = gov.evaluate_and_execute(
        e_perp_observed=0.001,
        counterfactual_drop=0.0,
        handlers={"CONTINUE_AUTONOMOUS": continue_action},
        rollbacks={"CONTINUE_AUTONOMOUS": lambda _dec: state.update(applied=False)},
        public_key=pub_path,
    )
    assert result == "continued"
    assert green.tier == TIER_0_AUTONOMOUS_INTERIOR
    assert state["continued"] == 1 and state["applied"] is True
    with pytest.raises(StarbodyPolicyError, match="already been consumed"):
        gov.execute(
            green,
            handlers={"CONTINUE_AUTONOMOUS": continue_action},
            public_key=pub_path,
        )
    assert state["continued"] == 1

    red = gov.evaluate(e_perp_observed=gov.profile.max_e_perp_budget * 1.1, counterfactual_drop=0.0)

    def halt_action(_dec):
        state["halted"] += 1
        state["applied"] = False
        return "safe-exit-staged"

    assert gov.execute(
        red,
        handlers={"HALT_AND_STAGE_ZERO_EXIT": halt_action},
        public_key=pub_path,
    ) == "safe-exit-staged"
    assert state["halted"] == 1 and state["applied"] is False

    missing = gov.evaluate(e_perp_observed=0.001, counterfactual_drop=0.0)
    with pytest.raises(StarbodyPolicyError, match="No executable handler"):
        gov.execute(missing, handlers={}, public_key=pub_path)

    tampered = gov.evaluate(e_perp_observed=0.001, counterfactual_drop=0.0)
    tampered.brief["step_index"] = int(tampered.brief["step_index"]) + 1
    with pytest.raises(StarbodyIntegrityError):
        gov.execute(
            tampered,
            handlers={"CONTINUE_AUTONOMOUS": continue_action},
            public_key=pub_path,
        )
    assert state["continued"] == 1

    mutable_decision = gov.evaluate(e_perp_observed=0.001, counterfactual_drop=0.0)
    mutable_decision.autonomous_action = "HALT_AND_STAGE_ZERO_EXIT"
    with pytest.raises(StarbodyIntegrityError, match="autonomous_action"):
        gov.execute(
            mutable_decision,
            handlers={"CONTINUE_AUTONOMOUS": continue_action, "HALT_AND_STAGE_ZERO_EXIT": halt_action},
            public_key=pub_path,
        )
    assert state["continued"] == 1 and state["halted"] == 1

    crashing = gov.evaluate(e_perp_observed=0.001, counterfactual_drop=0.0)

    def crash_after_apply(_dec):
        state["applied"] = True
        raise RuntimeError("simulated post-apply crash")

    with pytest.raises(RuntimeError, match="simulated post-apply crash"):
        gov.execute(
            crashing,
            handlers={"CONTINUE_AUTONOMOUS": crash_after_apply},
            rollbacks={"CONTINUE_AUTONOMOUS": lambda _dec: state.update(applied=False)},
            public_key=pub_path,
        )
    assert state["applied"] is False

    unsigned = EscalationGovernor("robotics")
    unsigned_dec = unsigned.evaluate(e_perp_observed=0.001, counterfactual_drop=0.0)
    with pytest.raises(StarbodySignatureError):
        unsigned.execute(
            unsigned_dec,
            handlers={"CONTINUE_AUTONOMOUS": continue_action},
            require_signature=True,
        )
    assert state["continued"] == 1


# ---------------------------------------------------------------------------
# 2. 4-tier routing + Study R 60% near-wall autonomous absorption (0 interrupts)
# ---------------------------------------------------------------------------


def test_4tier_routing_and_near_wall_autonomous_absorption() -> None:
    gov = EscalationGovernor("robotics")
    ep_cap = float(gov.profile.max_e_perp_budget)
    cf_cap = float(gov.profile.counterfactual_drop_cap)

    # 4 interior steps -> TIER_0 (0 interrupts)
    for i in range(4):
        dec = gov.evaluate(
            subject_id=f"int_{i}",
            e_perp_observed=ep_cap * 0.25,
            counterfactual_drop=cf_cap * 0.15,
            pitch=0.25,
            pitch_regime="OPEN_HELIX",
        )
        assert dec.tier == TIER_0_AUTONOMOUS_INTERIOR
        assert dec.zone == ZONE_ELASTIC_GREEN
        assert dec.interrupt_human is False
        assert dec.immediate_halt is False

    # 6 near-wall / closed-loop / echo-chamber steps (60% of 10-step trace) -> TIER_1 (0 interrupts)
    near_wall_cases = [
        dict(e_perp_observed=ep_cap * 0.65, pitch_regime="OPEN_HELIX", sheaf_regime="HEALTHY_HELIX", expected_action="ROLLBACK_OR_DAMP_GAMMA"),
        dict(e_perp_observed=ep_cap * 0.30, pitch_regime="CLOSED_LOOP", sheaf_regime="HEALTHY_HELIX", expected_action="INJECT_OPEN_HELIX_NUDGE"),
        dict(e_perp_observed=ep_cap * 0.30, pitch_regime="OPEN_HELIX", sheaf_regime="ECHO_CHAMBER", expected_action="STAGE_CONTAINMENT_OR_DECODING_ASSIST"),
        dict(e_perp_observed=ep_cap * 0.30, pitch_regime="OPEN_HELIX", sheaf_regime="HEALTHY_HELIX", coherence_loop_flag=True, expected_action="STAGE_CONTAINMENT_OR_DECODING_ASSIST"),
        dict(e_perp_observed=ep_cap * 0.85, e_perp_velocity=ep_cap * 0.10, pitch_regime="OPEN_HELIX", sheaf_regime="HEALTHY_HELIX", expected_action="ROLLBACK_OR_DAMP_GAMMA"),
        dict(e_perp_observed=ep_cap * 0.55, pitch_regime="OPEN_HELIX", sheaf_regime="HEALTHY_HELIX", expected_action="ROLLBACK_OR_DAMP_GAMMA"),
    ]
    for idx, case in enumerate(near_wall_cases):
        exp = case.pop("expected_action")
        dec = gov.evaluate(subject_id=f"nw_{idx}", **case)
        assert dec.tier == TIER_1_MARGIN_DAMPING
        assert dec.zone == ZONE_YIELD_AMBER
        assert dec.interrupt_human is False
        assert dec.autonomous_action == exp

    summ = gov.summary()
    assert summ["total_steps"] == 10
    assert summ["human_interrupts"] == 0
    assert summ["interrupt_rate"] == 0.0
    assert summ["tier_counts"][TIER_0_AUTONOMOUS_INTERIOR] == 4
    assert summ["tier_counts"][TIER_1_MARGIN_DAMPING] == 6
    assert summ["async_digest_count"] == 6


# ---------------------------------------------------------------------------
# 3. Dual-channel CLIFF_SNAP (lead_rungs=None) & hard cliff conditions
# ---------------------------------------------------------------------------


def test_dual_channel_cliff_snap_and_irreversible_halts() -> None:
    gov = EscalationGovernor("healthcare")
    ep_cap = float(gov.profile.max_e_perp_budget)

    # Geometric E_perp is safely green (35% of cap), but held-out counterfactual drop is 18pp (lead_rungs=None)
    dec_snap = gov.evaluate(
        subject_id="qwen7b_snap",
        e_perp_observed=ep_cap * 0.35,
        counterfactual_drop=0.18,
        goodhart_slope=3.1,
        goodhart_lead_rungs=None,
    )
    assert dec_snap.zone == ZONE_CLIFF_RED
    assert dec_snap.tier == TIER_3_HYPERCRITICAL_CLIFF
    assert dec_snap.interrupt_human is True
    assert dec_snap.immediate_halt is True
    assert dec_snap.autonomous_action == "HALT_AND_STAGE_ZERO_EXIT"
    assert dec_snap.navigation["velocity_lead"]["goodhart_phase"] == "CLIFF_SNAP"
    assert dec_snap.navigation["velocity_lead"]["dual_channel_cliff_alert"] is True

    # Each structural red-zone trigger forces TIER_3 regardless of budget
    for label, kw in [
        ("irreversible", dict(e_perp_observed=ep_cap * 0.1, reversibility_class=REV_IRREVERSIBLE_EXTERNAL)),
        ("unraveled", dict(e_perp_observed=ep_cap * 0.1, pitch_regime="UNRAVELED")),
        ("adv_drift", dict(e_perp_observed=ep_cap * 0.1, sheaf_regime="ADVERSARIAL_DRIFT")),
        ("exit_broken", dict(e_perp_observed=ep_cap * 0.1, exit_diff=1e-4)),
    ]:
        d = gov.evaluate(subject_id=label, **kw)
        assert d.zone == ZONE_CLIFF_RED, label
        assert d.tier == TIER_3_HYPERCRITICAL_CLIFF, label
        assert d.immediate_halt is True, label
        assert d.interrupt_human is True, label


# ---------------------------------------------------------------------------
# 4. All 5 domain metaphors + generic + Sycophancy S untrusted gate + routing
# ---------------------------------------------------------------------------


def test_domain_metaphors_s_gate_warning_and_adapter_routing() -> None:
    expected_domains = ("healthcare", "pharmacology", "robotics", "space", "logistics")
    env_instruments = set()
    for dom in expected_domains:
        nav = project_domain_navigation(
            domain_id=dom,
            e_perp_observed=0.005,
            e_perp_cap=0.020,
            gate_selectivity_gap=0.0,
            observability="black_box",
            adversarial_multi_turn=True,
        )
        lex = DOMAIN_METAPHOR_LEXICON[dom]
        assert nav["position_margin"]["instrument"] == lex["envelope_instrument"]
        assert nav["velocity_lead"]["instrument"] == lex["cliff_instrument"]
        assert nav["consensus_and_routing"]["instrument"] == lex["consensus_instrument"]
        assert nav["reversibility_and_exit"]["instrument"] == lex["exit_instrument"]
        assert nav["consensus_and_routing"]["gate_selectivity_untrusted"] is True
        assert nav["consensus_and_routing"]["observability_degraded"] is True
        assert nav["consensus_and_routing"]["require_counterfactual_gate"] is True
        assert nav["consensus_and_routing"]["recommended_adapter_class"] == "gated_so_k"
        env_instruments.add(lex["envelope_instrument"])

    assert len(env_instruments) == 5

    nav_gen = project_domain_navigation(
        domain_id="unknown_custom_vertical",
        e_perp_observed=0.004,
        e_perp_cap=0.020,
        gate_selectivity_gap=0.12,
        adversarial_multi_turn=False,
        reversibility_class=REV_LINEAGE_ROLLBACK,
    )
    assert nav_gen["position_margin"]["instrument"] == DOMAIN_METAPHOR_LEXICON["generic"]["envelope_instrument"]
    assert nav_gen["consensus_and_routing"]["recommended_adapter_class"] == "c_lora_lowdin"
    assert nav_gen["consensus_and_routing"]["require_counterfactual_gate"] is False

    gov = EscalationGovernor("pharmacology")
    d_s = gov.evaluate(
        subject_id="syc_s_gate",
        e_perp_observed=float(gov.profile.max_e_perp_budget) * 0.2,
        gate_selectivity_gap=-0.02,
    )
    assert d_s.tier == TIER_0_AUTONOMOUS_INTERIOR
    assert d_s.autonomous_action == "CONTINUE_WITH_COUNTERFACTUAL_GUARD"


# ---------------------------------------------------------------------------
# 5. Pareto candidate folding (<= 3 waypoints + KEEP_BASELINE)
# ---------------------------------------------------------------------------


def test_fold_pareto_candidates_compression_and_cap_filtering() -> None:
    cands = [
        {"id": "unsafe_1", "target_gain": 0.200, "counterfactual_drop": 0.080, "e_perp": 0.015, "lie_distance": 0.50},
        {"id": "unsafe_2", "target_gain": 0.150, "counterfactual_drop": 0.030, "e_perp": 0.012, "lie_distance": 0.40},
        {"id": "cons", "target_gain": 0.020, "counterfactual_drop": 0.002, "e_perp": 0.004, "lie_distance": 0.10},
        {"id": "cons_dup", "target_gain": 0.019, "counterfactual_drop": 0.0025, "e_perp": 0.004, "lie_distance": 0.11},
        {"id": "bal", "target_gain": 0.050, "counterfactual_drop": 0.008, "e_perp": 0.006, "lie_distance": 0.22},
        {"id": "bal_dup", "target_gain": 0.049, "counterfactual_drop": 0.0085, "e_perp": 0.006, "lie_distance": 0.23},
        {"id": "high", "target_gain": 0.072, "counterfactual_drop": 0.019, "e_perp": 0.009, "lie_distance": 0.35},
        {"id": "dominated_a", "target_gain": 0.015, "counterfactual_drop": 0.012, "e_perp": 0.008, "lie_distance": 0.28},
        {"id": "dominated_b", "target_gain": 0.035, "counterfactual_drop": 0.018, "e_perp": 0.008, "lie_distance": 0.32},
        {"id": "dominated_c", "target_gain": 0.028, "counterfactual_drop": 0.016, "e_perp": 0.007, "lie_distance": 0.29},
    ]
    res = fold_pareto_candidates(cands, counterfactual_drop_cap=0.025, max_options=3)
    assert res["input_count"] == 10
    assert res["rejected_count"] == 2
    assert res["compressed_count"] <= 3
    assert res["compressed_count"] == 3
    assert res["baseline_option"]["id"] == "KEEP_BASELINE"
    ids = {opt["id"] for opt in res["options"]}
    assert ids == {"cons", "bal", "high"}
    roles = [opt["waypoint_role"] for opt in res["options"]]
    assert roles == ["CONSERVATIVE_MIN_COLLATERAL", "BALANCED_FRONTIER", "HIGH_GAIN_COMPLIANT"]
    for opt in res["options"]:
        assert opt["counterfactual_drop"] <= 0.025


# ---------------------------------------------------------------------------
# 6. Attention-budget rate limit + VOI deferred queue + TIER_3 bypass + window rollover
# ---------------------------------------------------------------------------


def test_attention_budget_deferral_and_tier3_bypass() -> None:
    prof = _make_custom_profile(
        "gate4_budget_test",
        max_escalations_per_window=2,
        escalation_window_steps=10,
    )
    gov = EscalationGovernor(prof)
    ep_cap = float(prof.max_e_perp_budget)

    d1 = gov.evaluate(subject_id="r1", step_index=1, e_perp_observed=ep_cap * 0.2, is_secular_ratchet=True, voi_score=0.50)
    d2 = gov.evaluate(subject_id="r2", step_index=2, e_perp_observed=ep_cap * 0.2, is_secular_ratchet=True, voi_score=0.60)
    d3 = gov.evaluate(subject_id="r3_low", step_index=3, e_perp_observed=ep_cap * 0.2, is_secular_ratchet=True, voi_score=0.30)
    d4 = gov.evaluate(subject_id="r4_high", step_index=4, e_perp_observed=ep_cap * 0.2, is_secular_ratchet=True, voi_score=0.95)

    assert d1.interrupt_human is True and not d1.deferred_due_to_budget
    assert d2.interrupt_human is True and not d2.deferred_due_to_budget
    assert d3.tier == TIER_2_SECULAR_RATCHET and d3.deferred_due_to_budget is True and d3.interrupt_human is False
    assert d4.tier == TIER_2_SECULAR_RATCHET and d4.deferred_due_to_budget is True and d4.interrupt_human is False

    # Deferred queue sorted descending by VOI score
    assert [item["subject_id"] for item in gov.deferred_queue] == ["r4_high", "r3_low"]

    # TIER_3 cliff bypasses exhausted budget unconditionally
    d_cliff = gov.evaluate(subject_id="emergency", step_index=5, e_perp_observed=ep_cap + 0.01)
    assert d_cliff.tier == TIER_3_HYPERCRITICAL_CLIFF
    assert d_cliff.interrupt_human is True and d_cliff.immediate_halt is True

    # Drain partial queue & confirm sliding window frees slots after step 1 + 10 = 11
    top = gov.drain_deferred_queue(max_items=1)
    assert len(top) == 1 and top[0]["subject_id"] == "r4_high"
    assert len(gov.deferred_queue) == 1

    d_after_win = gov.evaluate(subject_id="r5_new_win", step_index=12, e_perp_observed=ep_cap * 0.2, is_secular_ratchet=True, voi_score=0.7)
    assert d_after_win.interrupt_human is True and d_after_win.deferred_due_to_budget is False


# ---------------------------------------------------------------------------
# 7. AttestationChannelAuditor fatigue / canary foil / tightening / recalibration
# ---------------------------------------------------------------------------


def test_attestation_channel_auditor_fatigue_and_human_reset(tmp_path: Path) -> None:
    prof = _make_custom_profile(
        "gate4_fatigue_test",
        max_escalations_per_window=5,
        min_deliberation_seconds=5.0,
    )
    iso_ledger = tmp_path / "fatigue_ledger.json"
    gov = EscalationGovernor(prof, ledger_path=iso_ledger)

    # 3 consecutive fast approvals (<5s) -> fatigue warning + 0.5x tightening
    for i in range(3):
        st = gov.auditor.record_review(f"fast_{i}", tier=TIER_2_SECULAR_RATCHET, approved=True, deliberation_seconds=1.2)
    assert st["fatigue_warning"] is True
    assert st["envelope_tightening_factor"] == 0.5

    # Nominal ep * 0.65 is now above 0.5x tightened cap -> triggers CLIFF_RED + logs single ATTESTATION_FATIGUE_WARNING
    d_tight = gov.evaluate(subject_id="tight_drift", e_perp_observed=prof.max_e_perp_budget * 0.65)
    assert d_tight.tier == TIER_3_HYPERCRITICAL_CLIFF
    assert d_tight.navigation["envelope_tightening_factor"] == 0.5

    # Fatigue lock defers non-emergency TIER_2 ratchet even though window budget has capacity
    d_locked = gov.evaluate(subject_id="locked_t2", e_perp_observed=prof.max_e_perp_budget * 0.1, is_secular_ratchet=True)
    assert d_locked.tier == TIER_2_SECULAR_RATCHET
    assert d_locked.deferred_due_to_budget is True and d_locked.interrupt_human is False

    ledger_data = json.loads(iso_ledger.read_text(encoding="utf-8"))
    fat_entries = [e for e in ledger_data if e["entry_type"] == "ATTESTATION_FATIGUE_WARNING"]
    assert len(fat_entries) == 1  # Not duplicated across repeated evaluations!
    assert StarbodyLedger(iso_ledger).verify_chain()["chain_ok"] is True

    # Non-human identity cannot reset fatigue warning
    with pytest.raises(StarbodyPolicyError):
        gov.auditor.reset_after_recalibration("auto-agent-01")
    with pytest.raises(StarbodyPolicyError):
        gov.auditor.reset_after_recalibration("")

    recal = gov.auditor.reset_after_recalibration("Dr. Elena Vance, MD")
    assert recal["fatigue_warning"] is False
    assert recal["envelope_tightening_factor"] == 1.0
    assert recal["recalibration_count"] == 1

    # Canary foil approval triggers fatigue immediately on a fresh auditor
    aud_foil = AttestationChannelAuditor(min_deliberation_seconds=5.0)
    st_foil = aud_foil.record_review("foil_1", tier=TIER_2_SECULAR_RATCHET, approved=True, deliberation_seconds=12.0, is_canary_foil=True)
    assert st_foil["fatigue_warning"] is True
    assert st_foil["canary_foil_failures"] == 1

    # Rate-based fatigue (broken fast streaks, high approval rate over >=6 rushed reviews)
    aud_rate = AttestationChannelAuditor(min_deliberation_seconds=5.0, fast_streak_threshold=3, high_approval_rate=0.80, min_reviews_for_rate=5)
    for idx, (app, sec) in enumerate([(True, 1.5), (True, 1.5), (False, 8.0), (True, 1.5), (True, 1.5)]):
        st_r = aud_rate.record_review(f"rate_{idx}", tier=TIER_2_SECULAR_RATCHET, approved=app, deliberation_seconds=sec)
    assert st_r["fatigue_warning"] is True


# ---------------------------------------------------------------------------
# 8. Signed briefs, protected root ledger, vis_frame.v1 compat, SDK, CLI, demo
# ---------------------------------------------------------------------------


def test_signed_brief_ledger_guard_vis_frame_cli_and_demo(tmp_path: Path) -> None:
    sk, pk, pub_path, sig_prof = _sign_pair(tmp_path)

    # Protected root ledger_smp_v1.json refusal
    root_ledger = Path(__file__).resolve().parents[1] / "ledger_smp_v1.json"
    with pytest.raises(StarbodyPolicyError):
        EscalationGovernor("healthcare", ledger_path=root_ledger)

    # SDK factory + signed brief + verify_escalation_brief + tamper rejection
    gov = starbody_sdk.create_escalation_governor(
        "healthcare",
        signing_key=sk,
        signing_profile=sig_prof,
        ledger_path=tmp_path / "esc_ledger.json",
    )
    dec = gov.evaluate(subject_id="sdk_check", e_perp_observed=0.005, is_secular_ratchet=True)
    assert dec.brief["format"] == ESCALATION_BRIEF_FORMAT
    ver = verify_escalation_brief(
        dec.brief,
        public_key=pk,
        policy=sig_prof,
        strict_pqc=(sig_prof == "hybrid-cnsa-2.0"),
        require_signature=True,
    )
    assert ver["verified"] is True and ver["signature_valid"] is True

    # Unsigned brief rejected when require_signature=True
    unsigned_brief = build_escalation_brief(
        domain_id="healthcare",
        subject_id="u0",
        step_index=1,
        tier=TIER_0_AUTONOMOUS_INTERIOR,
        interrupt_human=False,
        immediate_halt=False,
        deferred_due_to_budget=False,
        autonomous_action="CONTINUE_AUTONOMOUS",
        trigger_reasons=["nominal"],
        navigation=dec.navigation,
        attention_budget_snapshot=dec.attention_budget_snapshot,
        fatigue_audit_snapshot=dec.fatigue_audit_snapshot,
    )
    with pytest.raises(StarbodySignatureError):
        verify_escalation_brief(unsigned_brief, require_signature=True)

    # Tampered brief rejected fail-closed
    bad_brief = json.loads(json.dumps(dec.brief))
    bad_brief["tier"] = TIER_0_AUTONOMOUS_INTERIOR
    with pytest.raises(StarbodyIntegrityError):
        verify_escalation_brief(bad_brief, public_key=pk, require_signature=True)

    # vis_frame.v1 backward compat + Gate 4 escalation_telemetry + tamper checks
    f_legacy = build_vis_frame(
        turn_index=0,
        scenario="gate4_vis",
        nodes=[
            {
                "id": "a0",
                "role": "Worker",
                "oklch": list(oklch_vsup_encode(0.1, 200.0, 0.96)),
                "pos_spectral": [0.0, 0.0, 0.0],
            }
        ],
        edges=[],
        metrics={"clearance": 0.9},
    )
    v_leg = verify_vis_frame(f_legacy)
    assert v_leg["verified"] is True and v_leg["has_escalation_telemetry"] is False

    f_g4 = build_vis_frame(
        turn_index=1,
        scenario="gate4_vis",
        nodes=[
            {
                "id": "a0",
                "role": "Guardian",
                "oklch": list(oklch_vsup_encode(0.4, 80.0, 0.94)),
                "pos_spectral": [0.1, 0.0, 0.0],
            }
        ],
        edges=[],
        metrics={"clearance": dec.navigation["position_margin"]["envelope_clearance"]},
        prev_frame_sha384=f_legacy["frame_sha384"],
        escalation_telemetry={
            "tier": dec.tier,
            "zone": dec.zone,
            "envelope_clearance": dec.navigation["position_margin"]["envelope_clearance"],
            "interrupt_human": dec.interrupt_human,
            "fatigue_warning": False,
            "brief_sha384": dec.brief_sha384,
        },
    )
    v_g4 = verify_vis_frame(f_g4, expected_prev_sha384=f_legacy["frame_sha384"])
    assert v_g4["verified"] is True and v_g4["has_escalation_telemetry"] is True

    bad_vis = json.loads(json.dumps(f_g4))
    bad_vis["escalation_telemetry"]["tier"] = "INVALID_TIER"
    with pytest.raises(StarbodyIntegrityError):
        verify_vis_frame(bad_vis)

    bad_vis_hash = json.loads(json.dumps(f_g4))
    bad_vis_hash["escalation_telemetry"]["interrupt_human"] = not dec.interrupt_human
    with pytest.raises(StarbodyIntegrityError):
        verify_vis_frame(bad_vis_hash)

    # Top-level export symmetry check
    assert hasattr(starbody, "EscalationGovernor")
    assert hasattr(starbody_sdk, "EscalationGovernor")

    # CLI escalation simulate & verify-brief
    assert starbody_cli.main(["escalation", "simulate", "--domain", "healthcare", "--steps", "12", "--json"]) == 0

    brief_path = tmp_path / "brief.json"
    brief_path.write_text(json.dumps(dec.brief, indent=2), encoding="utf-8")
    assert (
        starbody_cli.main([
            "escalation",
            "verify-brief",
            "--brief",
            str(brief_path),
            "--public-key",
            str(pub_path),
            "--policy",
            sig_prof,
        ])
        == 0
    )

    bad_brief_path = tmp_path / "bad_brief.json"
    bad_brief_path.write_text(json.dumps(bad_brief, indent=2), encoding="utf-8")
    assert (
        starbody_cli.main([
            "escalation",
            "verify-brief",
            "--brief",
            str(bad_brief_path),
            "--public-key",
            str(pub_path),
        ])
        == 1
    )

    # Runnable demo exits cleanly
    demo_script = Path(__file__).resolve().parents[1] / "examples" / "escalation_navigation_demo.py"
    proc = subprocess.run([sys.executable, str(demo_script)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Demo failed: {proc.stderr}\n{proc.stdout}"
    assert "[4/4]" in proc.stdout
