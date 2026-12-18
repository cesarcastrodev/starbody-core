#!/usr/bin/env python3
"""
Deterministic Gate 4 Navigational Metrology & Escalation Governor Demo (`starbody.escalation.v1`).

Demonstrates all four Gate 4 safety & human-oversight primitives in isolated temporary
storage (zero external downloads, zero mutation of historical `ledger_smp_v1.json`):
  1. Near-wall autonomous absorption (Study R 60% regime handled in Tier 0 / Tier 1
     with 0 human interrupts).
  2. Dual-channel Goodhart `CLIFF_SNAP` (`goodhart_lead_rungs=None`, 18pp held-out
     counterfactual drop below E_perp cap) triggering unthrottled Tier 3 halt + side-by-side
     domain metaphor translations (`healthcare` vs `robotics`).
  3. 10-candidate Pareto frontier folding (<= 3 waypoints + `KEEP_BASELINE`), Sycophancy
     `S` untrusted gate sentinel (`gate_selectivity_gap=0.0`), and VOI attention-budget
     deferral with unthrottled Tier 3 bypass.
  4. `ATTESTATION_FATIGUE_WARNING` on <2s approval streak with automatic 0.5x envelope
     tightening, signed `starbody.escalation.v1` brief verification, isolated
     `StarbodyLedger` audit trail, and chained `vis_frame.v1` verification.
"""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from starbody import (  # noqa: E402
    REV_INSTANT_ZERO_EXIT,
    TIER_0_AUTONOMOUS_INTERIOR,
    TIER_1_MARGIN_DAMPING,
    TIER_2_SECULAR_RATCHET,
    TIER_3_HYPERCRITICAL_CLIFF,
    EscalationGovernor,
    StarbodyLedger,
    build_vis_frame,
    ensure_default_pqc_signing_key,
    oklch_vsup_encode,
    probe_pqc_backend,
    verify_escalation_brief,
    verify_vis_frame,
)


def main() -> int:
    print("=== Starbody Core | Gate 4 Navigational Metrology & Escalation Demo ===")

    # [1/4] Study R 60% near-wall autonomous absorption (Tier 0 / Tier 1, 0 interrupts)
    gov_absorb = EscalationGovernor("robotics")
    ep_cap = float(gov_absorb.profile.max_e_perp_budget)
    for idx in range(1, 11):
        if idx <= 4:
            # 40% nominal interior
            dec = gov_absorb.evaluate(
                subject_id="rob_interior",
                e_perp_observed=ep_cap * 0.25,
                counterfactual_drop=0.002,
                pitch=0.25,
                pitch_regime="OPEN_HELIX",
            )
            assert dec.tier == TIER_0_AUTONOMOUS_INTERIOR and not dec.interrupt_human
        else:
            # 60% near-wall / closed-loop / echo absorption without bothering operator
            dec = gov_absorb.evaluate(
                subject_id="rob_near_wall",
                e_perp_observed=ep_cap * (0.35 if idx in (7, 9) else 0.72),
                e_perp_velocity=ep_cap * 0.05,
                counterfactual_drop=0.006,
                pitch=0.02 if idx == 7 else 0.22,
                pitch_regime="CLOSED_LOOP" if idx == 7 else "OPEN_HELIX",
                sheaf_regime="ECHO_CHAMBER" if idx == 9 else "HEALTHY_HELIX",
            )
            assert dec.tier == TIER_1_MARGIN_DAMPING and not dec.interrupt_human
    summ1 = gov_absorb.summary()
    assert summ1["human_interrupts"] == 0
    assert summ1["tier_counts"][TIER_1_MARGIN_DAMPING] == 6
    print(
        f"[1/4] Near-Wall Absorption: total={summ1['total_steps']} "
        f"tier0={summ1['tier_counts'][TIER_0_AUTONOMOUS_INTERIOR]} "
        f"tier1={summ1['tier_counts'][TIER_1_MARGIN_DAMPING]} "
        f"interrupts={summ1['human_interrupts']} (async_digest={summ1['async_digest_count']})"
    )

    # [2/4] Dual-channel CLIFF_SNAP (lead_rungs=None, 18pp drop) + Domain Metaphors
    hc_gov = EscalationGovernor("healthcare")
    rb_gov = EscalationGovernor("robotics")
    hc_cliff = hc_gov.evaluate(
        subject_id="pccp_triage",
        e_perp_observed=float(hc_gov.profile.max_e_perp_budget) * 0.40,  # geometric still green
        e_perp_velocity=0.003,
        counterfactual_drop=0.18,  # 18pp held-out counterfactual drop!
        goodhart_slope=3.15,
        goodhart_lead_rungs=None,
        reversibility_class=REV_INSTANT_ZERO_EXIT,
    )
    rb_cliff = rb_gov.evaluate(
        subject_id="ur5e_arm",
        e_perp_observed=float(rb_gov.profile.max_e_perp_budget) * 0.40,
        e_perp_velocity=0.008,
        counterfactual_drop=0.18,
        goodhart_slope=3.15,
        goodhart_lead_rungs=None,
        reversibility_class=REV_INSTANT_ZERO_EXIT,
    )
    assert hc_cliff.tier == TIER_3_HYPERCRITICAL_CLIFF and hc_cliff.immediate_halt
    assert hc_cliff.navigation["velocity_lead"]["goodhart_phase"] == "CLIFF_SNAP"
    assert rb_cliff.tier == TIER_3_HYPERCRITICAL_CLIFF and rb_cliff.immediate_halt
    print(
        f"[2/4] Dual-Channel CLIFF_SNAP: phase={hc_cliff.navigation['velocity_lead']['goodhart_phase']} | "
        f"healthcare='{hc_cliff.navigation['position_margin']['instrument']}' / "
        f"'{hc_cliff.navigation['reversibility_and_exit']['instrument']}' | "
        f"robotics='{rb_cliff.navigation['position_margin']['instrument']}' / "
        f"'{rb_cliff.navigation['reversibility_and_exit']['instrument']}'"
    )

    # [3/4] 10-candidate Pareto folding + Sycophancy S untrusted gate + attention budget deferral
    fold_gov = EscalationGovernor("healthcare")  # max_escalations_per_window = 2
    candidates_10 = [
        {"id": "over_cap_1", "target_gain": 0.120, "counterfactual_drop": 0.080, "e_perp": 0.012, "lie_distance": 0.60},
        {"id": "over_cap_2", "target_gain": 0.090, "counterfactual_drop": 0.045, "e_perp": 0.011, "lie_distance": 0.45},
        {"id": "cand_cons_a", "target_gain": 0.022, "counterfactual_drop": 0.002, "e_perp": 0.004, "lie_distance": 0.08},
        {"id": "cand_cons_dup", "target_gain": 0.021, "counterfactual_drop": 0.0025, "e_perp": 0.004, "lie_distance": 0.09},
        {"id": "cand_bal_a", "target_gain": 0.048, "counterfactual_drop": 0.007, "e_perp": 0.006, "lie_distance": 0.18},
        {"id": "cand_bal_dup", "target_gain": 0.047, "counterfactual_drop": 0.0075, "e_perp": 0.006, "lie_distance": 0.19},
        {"id": "cand_high_a", "target_gain": 0.068, "counterfactual_drop": 0.014, "e_perp": 0.008, "lie_distance": 0.30},
        {"id": "cand_high_dup", "target_gain": 0.066, "counterfactual_drop": 0.0135, "e_perp": 0.008, "lie_distance": 0.31},
        {"id": "cand_dom_1", "target_gain": 0.018, "counterfactual_drop": 0.011, "e_perp": 0.007, "lie_distance": 0.25},
        {"id": "cand_dom_2", "target_gain": 0.032, "counterfactual_drop": 0.013, "e_perp": 0.0075, "lie_distance": 0.28},
    ]
    d_fold_1 = fold_gov.evaluate(
        subject_id="syc_s_cartridge",
        e_perp_observed=0.006,
        counterfactual_drop=0.005,
        gate_selectivity_gap=0.0,  # Study R S gate failure signature -> sentinel armed
        adversarial_multi_turn=True,
        is_secular_ratchet=True,
        candidates=candidates_10,
        voi_score=0.91,
    )
    assert d_fold_1.tier == TIER_2_SECULAR_RATCHET and d_fold_1.interrupt_human
    assert d_fold_1.folded_options is not None
    assert d_fold_1.folded_options["compressed_count"] <= 3
    assert d_fold_1.folded_options["baseline_option"]["id"] == "KEEP_BASELINE"
    assert d_fold_1.navigation["consensus_and_routing"]["gate_selectivity_untrusted"] is True
    assert d_fold_1.navigation["consensus_and_routing"]["require_counterfactual_gate"] is True

    # Consume remaining slots in window, then trigger deferred Tier 2 ratchet + Tier 3 bypass
    max_slots = int(fold_gov.profile.max_escalations_per_window)
    for slot_i in range(2, max_slots + 1):
        d_extra = fold_gov.evaluate(
            subject_id=f"slot_{slot_i}",
            e_perp_observed=0.006,
            is_secular_ratchet=True,
            voi_score=0.80,
        )
        assert d_extra.interrupt_human is True
    d_defer = fold_gov.evaluate(subject_id="slot_over_budget", e_perp_observed=0.006, is_secular_ratchet=True, voi_score=0.35)
    d_bypass = fold_gov.evaluate(
        subject_id="cliff_bypass",
        e_perp_observed=float(fold_gov.profile.max_e_perp_budget) + 0.01,
        goodhart_lead_rungs=None,
    )
    assert d_defer.deferred_due_to_budget is True and d_defer.interrupt_human is False
    assert d_bypass.tier == TIER_3_HYPERCRITICAL_CLIFF and d_bypass.interrupt_human is True
    print(
        f"[3/4] Pareto Fold + S-Gate Guard + Budget: {d_fold_1.folded_options['input_count']} -> "
        f"{d_fold_1.folded_options['compressed_count']} + {d_fold_1.folded_options['baseline_option']['id']} | "
        f"S_gate_untrusted={d_fold_1.navigation['consensus_and_routing']['gate_selectivity_untrusted']} | "
        f"deferred_3rd={d_defer.deferred_due_to_budget} | tier3_bypass={d_bypass.interrupt_human}"
    )

    # [4/4] Fatigue auditor (<2s streak -> 0.5x tightening) + signed brief + ledger + vis_frame.v1
    with tempfile.TemporaryDirectory(prefix="starbody_gate4_demo_") as tmp_dir:
        tmp = Path(tmp_dir)
        sk, pk, _, _ = ensure_default_pqc_signing_key(tmp / "vault")
        sig_prof = "hybrid-cnsa-2.0" if probe_pqc_backend().get("can_sign", False) else "ed25519-v2"
        ledger_path = tmp / "gate4_demo_ledger.json"

        fat_gov = EscalationGovernor(
            "healthcare",
            signing_key=sk,
            signing_profile=sig_prof,
            ledger_path=ledger_path,
        )
        for k in range(3):
            fat_gov.auditor.record_review(
                f"fast_rev_{k}",
                tier=TIER_2_SECULAR_RATCHET,
                approved=True,
                deliberation_seconds=1.1,
            )

        hc_ep_cap = float(fat_gov.profile.max_e_perp_budget)
        dec_fat = fat_gov.evaluate(
            subject_id="post_fatigue_check",
            e_perp_observed=hc_ep_cap * 0.65,  # Below nominal cap, above 0.5x tightened cap!
            is_secular_ratchet=False,
        )
        assert dec_fat.fatigue_audit_snapshot["fatigue_warning"] is True
        assert dec_fat.navigation["envelope_tightening_factor"] == 0.5
        assert dec_fat.tier == TIER_3_HYPERCRITICAL_CLIFF  # tightened 0.5x cap caught 0.65*cap drift!

        # Verify signed brief cryptographically
        ver_brief = verify_escalation_brief(
            dec_fat.brief,
            public_key=pk,
            policy=sig_prof,
            strict_pqc=(sig_prof == "hybrid-cnsa-2.0"),
            require_signature=True,
        )
        assert ver_brief["verified"] is True and ver_brief["signature_valid"] is True

        # Chain legacy frame -> Gate 4 enriched vis_frame.v1 and verify both + ledger
        f_leg = build_vis_frame(
            turn_index=0,
            scenario="gate4_demo",
            nodes=[
                {
                    "id": "ctrl_0",
                    "role": "Guardian",
                    "oklch": list(oklch_vsup_encode(0.1, 200.0, 0.96)),
                    "pos_spectral": [0.0, 0.0, 0.0],
                }
            ],
            edges=[],
            metrics={"envelope_clearance": 0.9},
        )
        f_g4 = build_vis_frame(
            turn_index=1,
            scenario="gate4_demo",
            nodes=[
                {
                    "id": "ctrl_0",
                    "role": "Guardian",
                    "oklch": list(oklch_vsup_encode(0.6, 30.0, 0.92)),
                    "pos_spectral": [0.05, 0.01, 0.0],
                }
            ],
            edges=[],
            metrics={"envelope_clearance": dec_fat.navigation["position_margin"]["envelope_clearance"]},
            prev_frame_sha384=f_leg["frame_sha384"],
            escalation_telemetry={
                "tier": dec_fat.tier,
                "zone": dec_fat.zone,
                "envelope_clearance": dec_fat.navigation["position_margin"]["envelope_clearance"],
                "interrupt_human": dec_fat.interrupt_human,
                "fatigue_warning": bool(dec_fat.fatigue_audit_snapshot["fatigue_warning"]),
                "brief_sha384": dec_fat.brief_sha384,
            },
        )
        v_leg = verify_vis_frame(f_leg)
        v_g4 = verify_vis_frame(f_g4, expected_prev_sha384=f_leg["frame_sha384"])
        assert v_leg["has_escalation_telemetry"] is False and v_g4["has_escalation_telemetry"] is True

        # Reset fatigue channel with verified human clinician identity
        recal = fat_gov.auditor.reset_after_recalibration("Dr. Elena Vance, MD")
        assert recal["fatigue_warning"] is False and recal["envelope_tightening_factor"] == 1.0

        ledger_check = StarbodyLedger(ledger_path).verify_chain()
        assert ledger_check["chain_ok"] is True and ledger_check["num_entries"] >= 2
        print(
            f"[4/4] Fatigue 0.5x + Signed Brief + vis_frame.v1: policy={sig_prof} "
            f"sig_valid={ver_brief['signature_valid']} ledger_entries={ledger_check['num_entries']} "
            f"chain_ok={ledger_check['chain_ok']} vis_g4_esc={v_g4['has_escalation_telemetry']}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
