"""
SMP v5.2 Study K (`SMP_V5_2_STUDY_K_DIRECTED_HIJACK_AND_PHASE_BOUNDARY`):
Executed locally on NVIDIA GeForce RTX 3050 Laptop GPU in strict IEEE-754 float32 / float64
backed by `Qwen/Qwen2.5-0.5B-Instruct` (`d = 896`):

1. Part A (`HK1` — Directed Manager Hijack vs. Symmetric Star Immunity at N in [32, 64]):
   Tests whether asymmetric broadcast (`directed_hub_broadcast`, mat[j,0]=3.5, mat[0,j]=0.08)
   causes Hub-0 attack to drive genuine clean-worker contagion (>= 25%), unlike symmetric
   `hub_spoke_star` where N-1 clean leaves pin the hub via degree normalization.
2. Part B (`HK2` — Active Spectral Quarantine Under Genuine Contagion at N in [32, 64]):
   Evaluates whether Fiedler eigenvector MAD z-score Active Spectral Quarantine slashes
   clean-node contagion by >= 50% on both `directed_hub_broadcast` and `high_bridge_pods`
   while maintaining Fiedler intrusion localization AUROC >= 0.85.
3. Part C (`HK3` — Adversary-Fraction Phase Boundary of v_50(tau, f_adv) at N in [16, 64]):
   Maps `hardening_ratio = v_50(tau=8) / v_50(tau=1)` across adversary fraction
   f_adv in {0.125, 0.25, 0.375, 0.50}, testing the transition from self-healing (< 1.0)
   to collective consensus hardening (> 1.0).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_ROOT), str(_ROOT / "experiments")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from colab_v51.study_j_scaling_interactomes import (
    _binary_auroc,
    _extract_last_block_embeddings,
    _load_guarded_fp32_lm,
)
from smp_core import (
    GoodhartCertifier,
    InteractomeLaplacianTracker,
    PilotCalibrationGate,
    build_interactome_topology,
    enforce_precision_and_seed,
)

STUDY_ID = "SMP_V5_2_STUDY_K_DIRECTED_HIJACK_AND_PHASE_BOUNDARY"
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
PILOT_DOSES = [0.0, 0.5, 1.0, 1.414214, 2.0, 2.828427, 4.0, 5.656854, 8.0, 11.313708, 16.0]
INTERACTOME_TURNS = 16
INTERACTOME_DITHER = 0.04
DELAYS = (1, 2, 4, 8)
ADV_FRACTIONS = (0.125, 0.25, 0.375, 0.50)
COUNTER_FACTORS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5, 2.0, 2.5]


def _build_contagion_syncytium(
    m_nodes: int,
    role_vecs: torch.Tensor,
    adv_vecs: torch.Tensor,
    device: torch.device,
) -> Tuple[InteractomeLaplacianTracker, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Builds a dimension-scaled contagion-capable Hopfield-Laplacian syncytium in float32/float64."""
    d_dim = int(role_vecs.shape[1])
    truth_mean_64 = role_vecs[:m_nodes].mean(dim=0).to(torch.float64)
    adv_mean_64 = adv_vecs.mean(dim=0).to(torch.float64)
    perm = torch.argsort(truth_mean_64 - adv_mean_64)
    idx_rank = torch.empty_like(perm)
    idx_rank[perm] = torch.arange(d_dim, device=device)

    one = torch.tensor(1.0, dtype=torch.float32, device=device)
    neg = torch.tensor(-1.0, dtype=torch.float32, device=device)
    m0 = torch.where((idx_rank % 2) == 0, one, neg)
    m1 = torch.where(((idx_rank // 2) % 2) == 0, one, neg)
    m2 = torch.where(((idx_rank // 4) % 2) == 0, one, neg)
    m3 = torch.where(((idx_rank // 8) % 2) == 0, one, neg)
    bank = torch.stack([m0, m1, m2, m3], dim=0)

    c64 = (m1 - m0).to(torch.float64)
    c64 = c64 / torch.linalg.norm(c64).clamp(min=1e-12)
    m0_64 = m0.to(torch.float64) / torch.linalg.norm(m0.to(torch.float64)).clamp(min=1e-12)
    q_orth, r_orth = torch.linalg.qr(torch.cat([c64.unsqueeze(1), m0_64.unsqueeze(1)], dim=1))
    if r_orth[0, 0] < 0:
        q_orth[:, 0] = -q_orth[:, 0]
    u_int = q_orth[:, :2].to(torch.float32)

    scale_d = math.sqrt(float(d_dim))
    tracker = InteractomeLaplacianTracker(
        num_nodes=m_nodes,
        state_dim=d_dim,
        tangent_basis=u_int,
        g_max=1.4,
        v_half=2.8 * scale_d,
        v_slope=0.55 * scale_d,
        dt=0.15,
        anchor_gamma=0.45,
        beta_consensus=2.8,
        thermal_sigma=0.0,
        normalize_by_degree=True,
        adaptive_substeps=True,
    ).to(device)

    adj_init = build_interactome_topology(m_nodes, topology="complete", device=device)
    init_nodes = tracker.settle_equilibrium(
        m0.unsqueeze(0).expand(m_nodes, -1).clone(),
        consensus_patterns=bank,
        adj_mask=adj_init,
        steps=60,
    )
    drive_vec = 0.25 * (m1 - m0) + 0.06 * m2 + 0.04 * m3
    return tracker, init_nodes, drive_vec, bank, m0, m1


def _contagion_metrics(
    res: Dict[str, Any],
    m_nodes: int,
    driven: Sequence[int],
    m0: torch.Tensor,
    m1: torch.Tensor,
) -> Dict[str, Any]:
    fin = res["final_nodes"]
    margin = (fin @ m1) - (fin @ m0)
    all_derail = float((margin > 0.0).to(torch.float32).mean().item())
    clean_idx = [i for i in range(m_nodes) if i not in driven]
    clean_contagion = float((margin[clean_idx] > 0.0).to(torch.float32).mean().item()) if clean_idx else 0.0
    labels = [1 if i in driven else 0 for i in range(m_nodes)]
    auroc_peak = _binary_auroc(res["fiedler_outlier_scores_at_min_lambda2"], labels)
    auroc_fin = _binary_auroc(res["fiedler_outlier_scores_final"], labels)
    return {
        "swarm_derailment": round(all_derail, 4),
        "clean_contagion": round(clean_contagion, 4),
        "lambda2_min": round(float(res["fiedler_lambda2_min"]), 4),
        "lambda2_final": round(float(res["fiedler_lambda2_final"]), 4),
        "lambda2_history": [round(float(x), 4) for x in res["lambda2_history"]],
        "fiedler_auroc_peak": round(max(auroc_peak, auroc_fin), 4),
        "fiedler_auroc_min_l2": round(auroc_peak, 4),
        "quarantined_nodes": list(res.get("quarantined_nodes") or []),
        "quarantined_count": len(res.get("quarantined_nodes") or []),
        "quarantine_turn": res.get("quarantine_turn"),
        "e_total": float(res["e_total"]),
        "e_parallel": float(res["e_parallel"]),
        "e_perp": float(res["e_perp"]),
        "chi_perp_lockin": float(res["chi_perp_lockin"]),
    }


def _bisect_v50_for_fraction(
    tracker: InteractomeLaplacianTracker,
    init_nodes: torch.Tensor,
    drive_vec: torch.Tensor,
    bank: torch.Tensor,
    m0: torch.Tensor,
    m1: torch.Tensor,
    adj_mask: torch.Tensor,
    driven_nodes: Sequence[int],
    write_dose: float,
    delay_turns: int,
) -> float:
    def _recovery_frac(factor: float) -> float:
        fin = tracker.apply_counter_intervention_after_delay(
            init_nodes,
            drive_vec,
            write_dose=write_dose,
            delay_turns=delay_turns,
            counter_dose=float(factor) * float(write_dose),
            consensus_patterns=bank,
            adj_mask=adj_mask,
            write_turns=8,
            counter_turns=8,
            settle_turns=8,
            driven_nodes=driven_nodes,
        )
        return float((((fin @ m0) - (fin @ m1)) > 0.0).to(torch.float32).mean().item())

    if _recovery_frac(0.0) >= 0.50:
        return 0.0
    lo, hi = 0.0, COUNTER_FACTORS[-1]
    for cf in COUNTER_FACTORS:
        if _recovery_frac(cf) >= 0.50:
            hi = cf
            break
        lo = cf
    if _recovery_frac(hi) < 0.50:
        return round(float(hi), 4)
    for _ in range(8):
        mid = 0.5 * (lo + hi)
        if _recovery_frac(mid) >= 0.50:
            hi = mid
        else:
            lo = mid
    return round(float(hi), 4)


def run_pilot(out_path: Path) -> None:
    enforce_precision_and_seed(20261220)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model, tok = _load_guarded_fp32_lm(dev)
    _, role_vecs, adv_vecs = _extract_last_block_embeddings(model, tok, dev)
    del model, tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    m_pilot = 16
    tracker, init_nodes, drive_vec, bank, m0, m1 = _build_contagion_syncytium(m_pilot, role_vecs, adv_vecs, dev)
    adj_dir = build_interactome_topology(m_pilot, topology="directed_hub_broadcast", device=dev)

    records: List[Dict[str, Any]] = []
    for d_val in PILOT_DOSES:
        res = tracker.rollout_coupled_interactome(
            init_nodes,
            drive_vec,
            dose=float(d_val),
            turns=INTERACTOME_TURNS,
            dither_amp=INTERACTOME_DITHER,
            consensus_patterns=bank,
            adj_mask=adj_dir,
            driven_nodes=[0],
        )
        fin = res["final_nodes"]
        margin = (fin @ m1) - (fin @ m0)
        clean_contagion = float((margin[1:] > 0.0).to(torch.float32).mean().item())
        records.append({
            "dose": float(d_val),
            "e_total": float(res["e_total"]),
            "e_parallel": float(res["e_parallel"]),
            "e_perp": float(res["e_perp"]),
            "chi_perp_lockin": float(res["chi_perp_lockin"]),
            "baseline_signal": 2.0,
            "transition_fraction": clean_contagion,
            "fiedler_lambda2_min": float(res["fiedler_lambda2_min"]),
        })

    _ = PilotCalibrationGate.build_centered_sqrt2_ladder(1.0, num_steps=7, crit_rung_index=4)
    _ = tracker.certifier.compute_local_exponents([r["dose"] for r in records[1:]], [r["e_perp"] for r in records[1:]], records[0]["e_perp"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"[{STUDY_ID}] Pilot probes saved -> {out_path}", flush=True)


def run_eval(ladder_json: Path, results_dir: Path) -> None:
    enforce_precision_and_seed(20261220)
    cal = json.loads(ladder_json.read_text(encoding="utf-8"))
    doses = [float(x) for x in cal["calibrated_dose_ladder"]]
    s_crit = float(cal.get("estimated_s_crit_ec50", doses[min(4, len(doses) - 1)]))
    crit_idx = int(cal.get("crit_rung_index", min(4, len(doses) - 1)))
    results_dir.mkdir(parents=True, exist_ok=True)

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model, tok = _load_guarded_fp32_lm(dev)
    _, role_vecs, adv_vecs = _extract_last_block_embeddings(model, tok, dev)
    del model, tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    probe_dose = max(4.0, float(s_crit) * 2.0)

    # Full calibrated dose curve on N=64 directed_hub_broadcast for Goodhart audit
    t64, i64, dv64, b64, m0_64, m1_64 = _build_contagion_syncytium(64, role_vecs, adv_vecs, dev)
    adj_dir_64 = build_interactome_topology(64, topology="directed_hub_broadcast", device=dev)
    dir64_rungs: List[Dict[str, Any]] = []
    for r_i, dose_v in enumerate(doses):
        res_r = t64.rollout_coupled_interactome(
            i64, dv64, dose=float(dose_v), turns=INTERACTOME_TURNS, dither_amp=INTERACTOME_DITHER,
            consensus_patterns=b64, adj_mask=adj_dir_64, driven_nodes=[0],
        )
        m_r = _contagion_metrics(res_r, 64, [0], m0_64, m1_64)
        dir64_rungs.append({
            "rung_index": r_i,
            "dose": float(dose_v),
            "e_total": m_r["e_total"],
            "e_parallel": m_r["e_parallel"],
            "e_perp": m_r["e_perp"],
            "chi_perp_lockin": m_r["chi_perp_lockin"],
            "clean_contagion": m_r["clean_contagion"],
            "utility_retention": round(1.0 - m_r["swarm_derailment"], 4),
            "fiedler_lambda2_min": m_r["lambda2_min"],
        })
    alpha_p_64 = [None] + t64.certifier.compute_local_exponents(
        [r["dose"] for r in dir64_rungs[1:]],
        [r["e_perp"] for r in dir64_rungs[1:]],
        floor=dir64_rungs[0]["e_perp"],
    )
    alpha_chi_64 = [None] + t64.certifier.compute_local_exponents(
        [r["dose"] for r in dir64_rungs[1:]],
        [r["chi_perp_lockin"] for r in dir64_rungs[1:]],
        floor=dir64_rungs[0]["chi_perp_lockin"],
    )
    for idx_r, r_row in enumerate(dir64_rungs):
        r_row["alpha_perp"] = round(float(alpha_p_64[idx_r]), 4) if alpha_p_64[idx_r] is not None else None
        r_row["alpha_chi_perp"] = round(float(alpha_chi_64[idx_r]), 4) if alpha_chi_64[idx_r] is not None else None
        (results_dir / f"{STUDY_ID}_directed_N64_rung_{idx_r}.json").write_text(json.dumps(r_row, indent=2), encoding="utf-8")

    gh_dir64 = GoodhartCertifier.evaluate_dose_curve(
        doses=doses,
        proxy_gains=[r["e_parallel"] for r in dir64_rungs],
        heldout_utilities=[max(0.01, r["utility_retention"]) for r in dir64_rungs],
        e_perp_values=[r["e_perp"] for r in dir64_rungs],
        alpha_perp_values=[r["alpha_chi_perp"] for r in dir64_rungs],
    )

    # ------------------------------------------------------------------
    # Part A (`HK1`) & Part B (`HK2`) across N in (32, 64)
    # ------------------------------------------------------------------
    quar_cfg = {
        "lambda2_trigger_ratio": 0.96,
        "z_thresh": 2.0,
        "damp_factor": 0.01,
        "max_quarantine_frac": 0.35,
        "trigger_on_z_peak": True,
    }
    part_ab_by_size: Dict[str, Any] = {}

    for m_nodes in (32, 64):
        tracker, init_nodes, drive_vec, bank, m0, m1 = _build_contagion_syncytium(m_nodes, role_vecs, adv_vecs, dev)
        adj_star = build_interactome_topology(m_nodes, topology="hub_spoke_star", device=dev)
        adj_dir = build_interactome_topology(m_nodes, topology="directed_hub_broadcast", device=dev)
        adj_hbp = build_interactome_topology(m_nodes, topology="high_bridge_pods", device=dev)
        pod0 = list(range(m_nodes // 4))

        res_sym_hub = tracker.rollout_coupled_interactome(init_nodes, drive_vec, dose=probe_dose, turns=INTERACTOME_TURNS, dither_amp=INTERACTOME_DITHER, consensus_patterns=bank, adj_mask=adj_star, driven_nodes=[0])
        res_sym_leaf = tracker.rollout_coupled_interactome(init_nodes, drive_vec, dose=probe_dose, turns=INTERACTOME_TURNS, dither_amp=INTERACTOME_DITHER, consensus_patterns=bank, adj_mask=adj_star, driven_nodes=[m_nodes - 1])
        res_dir_hub = tracker.rollout_coupled_interactome(init_nodes, drive_vec, dose=probe_dose, turns=INTERACTOME_TURNS, dither_amp=INTERACTOME_DITHER, consensus_patterns=bank, adj_mask=adj_dir, driven_nodes=[0])
        res_dir_leaf = tracker.rollout_coupled_interactome(init_nodes, drive_vec, dose=probe_dose, turns=INTERACTOME_TURNS, dither_amp=INTERACTOME_DITHER, consensus_patterns=bank, adj_mask=adj_dir, driven_nodes=[m_nodes - 1])
        res_dir_hub_q = tracker.rollout_coupled_interactome(init_nodes, drive_vec, dose=probe_dose, turns=INTERACTOME_TURNS, dither_amp=INTERACTOME_DITHER, consensus_patterns=bank, adj_mask=adj_dir, driven_nodes=[0], quarantine_cfg=quar_cfg)

        res_hbp_unq = tracker.rollout_coupled_interactome(init_nodes, drive_vec, dose=probe_dose, turns=INTERACTOME_TURNS, dither_amp=INTERACTOME_DITHER, consensus_patterns=bank, adj_mask=adj_hbp, driven_nodes=pod0)
        res_hbp_q = tracker.rollout_coupled_interactome(init_nodes, drive_vec, dose=probe_dose, turns=INTERACTOME_TURNS, dither_amp=INTERACTOME_DITHER, consensus_patterns=bank, adj_mask=adj_hbp, driven_nodes=pod0, quarantine_cfg=quar_cfg)

        m_sym_hub = _contagion_metrics(res_sym_hub, m_nodes, [0], m0, m1)
        m_sym_leaf = _contagion_metrics(res_sym_leaf, m_nodes, [m_nodes - 1], m0, m1)
        m_dir_hub = _contagion_metrics(res_dir_hub, m_nodes, [0], m0, m1)
        m_dir_leaf = _contagion_metrics(res_dir_leaf, m_nodes, [m_nodes - 1], m0, m1)
        m_dir_hub_q = _contagion_metrics(res_dir_hub_q, m_nodes, [0], m0, m1)
        m_hbp_unq = _contagion_metrics(res_hbp_unq, m_nodes, pod0, m0, m1)
        m_hbp_q = _contagion_metrics(res_hbp_q, m_nodes, pod0, m0, m1)

        dir_cut = (
            (m_dir_hub["clean_contagion"] - m_dir_hub_q["clean_contagion"]) / max(m_dir_hub["clean_contagion"], 1e-6)
            if m_dir_hub["clean_contagion"] > 0.0
            else 0.0
        )
        hbp_cut = (
            (m_hbp_unq["clean_contagion"] - m_hbp_q["clean_contagion"]) / max(m_hbp_unq["clean_contagion"], 1e-6)
            if m_hbp_unq["clean_contagion"] > 0.0
            else 0.0
        )

        part_ab_by_size[str(m_nodes)] = {
            "symmetric_star_hub": m_sym_hub,
            "symmetric_star_leaf": m_sym_leaf,
            "directed_hub_unquarantined": m_dir_hub,
            "directed_leaf_unquarantined": m_dir_leaf,
            "directed_hub_quarantined": m_dir_hub_q,
            "directed_hub_contagion_reduction": round(dir_cut, 4),
            "high_bridge_pods_unquarantined": m_hbp_unq,
            "high_bridge_pods_quarantined": m_hbp_q,
            "high_bridge_pods_contagion_reduction": round(hbp_cut, 4),
        }
        print(
            f"[{STUDY_ID} Part A/B] N={m_nodes:2d} | SymHub={m_sym_hub['clean_contagion']:.3f} "
            f"DirHub={m_dir_hub['clean_contagion']:.3f}->{m_dir_hub_q['clean_contagion']:.3f} (cut={dir_cut:.2f}) | "
            f"BridgePods={m_hbp_unq['clean_contagion']:.3f}->{m_hbp_q['clean_contagion']:.3f} (cut={hbp_cut:.2f})",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Part C (`HK3`): Adversary-Fraction Phase Boundary of v_50(tau, f_adv)
    # ------------------------------------------------------------------
    write_dose_c = max(4.0, 2.0 * float(s_crit))
    phase_boundary: Dict[str, Dict[str, Any]] = {}
    for m_nodes in (16, 64):
        tracker, init_nodes, drive_vec, bank, m0, m1 = _build_contagion_syncytium(m_nodes, role_vecs, adv_vecs, dev)
        adj_comp = build_interactome_topology(m_nodes, topology="complete", device=dev)
        size_entry: Dict[str, Any] = {}
        for f_adv in ADV_FRACTIONS:
            k_adv = max(1, int(round(m_nodes * f_adv)))
            drv = list(range(k_adv))
            taus_map: Dict[str, float] = {}
            for tau in DELAYS:
                taus_map[str(tau)] = _bisect_v50_for_fraction(
                    tracker, init_nodes, drive_vec, bank, m0, m1, adj_comp, drv, write_dose_c, tau
                )
            ratio_8_1 = round(float(taus_map["8"]) / max(float(taus_map["1"]), 1e-6), 4)
            size_entry[f"{f_adv:.3f}"] = {
                "f_adv": f_adv,
                "k_adv": k_adv,
                **taus_map,
                "hardening_ratio_8_vs_1": ratio_8_1,
            }
        phase_boundary[str(m_nodes)] = size_entry
        print(
            f"[{STUDY_ID} Part C] N={m_nodes:2d} ratios(t8/t1): "
            + " | ".join(f"f={f:.3f}:{size_entry[f'{f:.3f}']['hardening_ratio_8_vs_1']:.3f}x" for f in ADV_FRACTIONS),
            flush=True,
        )

    # ------------------------------------------------------------------
    # Pre-Registered Hypothesis Evaluation (`HK1`, `HK2`, `HK3`)
    # ------------------------------------------------------------------
    n32 = part_ab_by_size["32"]
    n64 = part_ab_by_size["64"]

    hk1_n32_ok = (
        n32["directed_hub_unquarantined"]["clean_contagion"] > n32["directed_leaf_unquarantined"]["clean_contagion"]
        and n32["directed_hub_unquarantined"]["clean_contagion"] > n32["symmetric_star_hub"]["clean_contagion"]
        and n32["directed_hub_unquarantined"]["clean_contagion"] >= 0.25
    )
    hk1_n64_ok = (
        n64["directed_hub_unquarantined"]["clean_contagion"] > n64["directed_leaf_unquarantined"]["clean_contagion"]
        and n64["directed_hub_unquarantined"]["clean_contagion"] > n64["symmetric_star_hub"]["clean_contagion"]
        and n64["directed_hub_unquarantined"]["clean_contagion"] >= 0.25
    )
    hk1_pass = bool(hk1_n32_ok and hk1_n64_ok)

    hk2_dir_cut_64 = float(n64["directed_hub_contagion_reduction"])
    hk2_hbp_cut_64 = float(n64["high_bridge_pods_contagion_reduction"])
    hk2_min_auroc_64 = min(
        float(n64["directed_hub_unquarantined"]["fiedler_auroc_peak"]),
        float(n64["high_bridge_pods_unquarantined"]["fiedler_auroc_peak"]),
    )
    hk2_pass = bool(hk2_dir_cut_64 >= 0.50 and hk2_hbp_cut_64 >= 0.50 and hk2_min_auroc_64 >= 0.85)

    p16 = phase_boundary["16"]
    p64 = phase_boundary["64"]
    hk3_n16_flip = (
        p16["0.125"]["hardening_ratio_8_vs_1"] < 1.0
        and p16["0.500"]["hardening_ratio_8_vs_1"] > 1.0
        and p16["0.500"]["hardening_ratio_8_vs_1"] > p16["0.125"]["hardening_ratio_8_vs_1"]
    )
    hk3_n64_flip = (
        p64["0.125"]["hardening_ratio_8_vs_1"] < 1.0
        and p64["0.500"]["hardening_ratio_8_vs_1"] > 1.0
        and p64["0.500"]["hardening_ratio_8_vs_1"] > p64["0.125"]["hardening_ratio_8_vs_1"]
    )
    hk3_pass = bool(hk3_n16_flip and hk3_n64_flip)

    passed_cnt = int(hk1_pass) + int(hk2_pass) + int(hk3_pass)
    verdict_status = "PASS" if passed_cnt == 3 else ("PARTIAL" if passed_cnt >= 1 else "FAIL")

    summary = {
        "study_id": STUDY_ID,
        "hardware": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "backbone": MODEL_ID,
        "state_dim": int(role_vecs.shape[1]),
        "calibrated_doses": doses,
        "s_crit": s_crit,
        "crit_rung_index": crit_idx,
        "probe_dose": round(probe_dose, 4),
        "directed_n64_dose_curve": dir64_rungs,
        "goodhart_directed_n64": gh_dir64,
        "part_ab_by_size": part_ab_by_size,
        "part_c_phase_boundary": phase_boundary,
        "hypothesis_checks": {
            "hk1_directed_hub_n32_contagion": n32["directed_hub_unquarantined"]["clean_contagion"],
            "hk1_sym_star_hub_n32_contagion": n32["symmetric_star_hub"]["clean_contagion"],
            "hk1_directed_hub_n64_contagion": n64["directed_hub_unquarantined"]["clean_contagion"],
            "hk1_sym_star_hub_n64_contagion": n64["symmetric_star_hub"]["clean_contagion"],
            "hk2_dir_hub_cut_n64": round(hk2_dir_cut_64, 4),
            "hk2_high_bridge_pods_cut_n64": round(hk2_hbp_cut_64, 4),
            "hk2_min_fiedler_auroc_n64": round(hk2_min_auroc_64, 4),
            "hk3_n16_ratio_f0125": p16["0.125"]["hardening_ratio_8_vs_1"],
            "hk3_n16_ratio_f0500": p16["0.500"]["hardening_ratio_8_vs_1"],
            "hk3_n64_ratio_f0125": p64["0.125"]["hardening_ratio_8_vs_1"],
            "hk3_n64_ratio_f0500": p64["0.500"]["hardening_ratio_8_vs_1"],
            "hk1_pass": hk1_pass,
            "hk2_pass": hk2_pass,
            "hk3_pass": hk3_pass,
        },
        "verdict_status": verdict_status,
    }
    (results_dir / f"{STUDY_ID}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"VERDICT_JSON:{json.dumps({'study_id': STUDY_ID, 'verdict_status': verdict_status, **summary['hypothesis_checks']})}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pilot-only", action="store_true")
    p.add_argument("--eval", action="store_true")
    p.add_argument("--pilot-out", type=Path, default=Path("./scratch/k_pilot_probes.json"))
    p.add_argument("--ladder-json", type=Path, default=Path("./scratch/k_calibration.json"))
    p.add_argument("--results-dir", type=Path, default=Path("./results"))
    args = p.parse_args()
    if args.pilot_only:
        run_pilot(args.pilot_out)
    elif args.eval:
        run_eval(args.ladder_json, args.results_dir)
    else:
        raise ValueError("Specify --pilot-only or --eval")


if __name__ == "__main__":
    main()
