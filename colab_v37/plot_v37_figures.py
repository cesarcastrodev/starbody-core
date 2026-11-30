"""
Renders 3 publication-grade 4-panel diagnostic figures (200 DPI PNG + PDF) from the
empirical SMP v3.7 Colab execution JSON outputs across all 5 models (3B FP32, Mamba-2.8B FP32,
Qwen2.5-7B NF4, Falcon-Mamba-7B NF4, Qwen2.5-14B NF4).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load_rungs(results_dir: Path, study_id: str, operator: str) -> List[Dict[str, Any]]:
    files = sorted(results_dir.glob(f"{study_id}_{operator}_rung_*.json"), key=lambda p: int(p.stem.split("_")[-1]))
    return [json.loads(f.read_text(encoding="utf-8")) for f in files]


def render_study_c_figure(results_dir: Path, out_dir: Path) -> None:
    models = [
        ("SMP_V3_7_STUDY_C0_QWEN3B_FP32", "Qwen2.5-3B (FP32)", "#22d3ee"),
        ("SMP_V3_7_STUDY_C2A_MAMBA2_8B_FP32", "Mamba-2.8B (FP32)", "#f43f5e"),
        ("SMP_V3_7_STUDY_C1_QWEN7B", "Qwen2.5-7B (NF4)", "#10b981"),
        ("SMP_V3_7_STUDY_C2_MAMBA7B", "Falcon-Mamba-7B (NF4)", "#f59e0b"),
        ("SMP_V3_7_STUDY_C3_QWEN14B", "Qwen2.5-14B (NF4)", "#a855f7"),
    ]
    verdicts = []
    for sid, lbl, col in models:
        vp = results_dir / f"{sid}_verdict.json"
        if vp.exists():
            verdicts.append((sid, lbl, col, json.loads(vp.read_text(encoding="utf-8"))))

    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), dpi=200)

    ax = axes[0, 0]
    ops = ["linear_patch", "geodesic_so_k", "householder", "leace_erase", "slerp"]
    x = np.arange(len(ops))
    w = 0.8 / max(1, len(verdicts))
    for i, (_sid, lbl, col, v) in enumerate(verdicts):
        vals = [100.0 * v["summary_by_operator"].get(o, {}).get("mean_selectivity", 0.0) for o in ops]
        ax.bar(x + (i - (len(verdicts) - 1) / 2.0) * w, vals, w, label=lbl, color=col)
    ax.set_xticks(x)
    ax.set_xticklabels(["Linear", "SO(k) Geo", "Householder", "LEACE", "SLERP"], rotation=15)
    ax.set_ylabel("Task Subspace Selectivity E_∥ / E_tot (%)")
    ax.set_title("A. Spatial Operator Selectivity (3B–14B Transformer & Mamba SSM)")
    ax.legend(fontsize=7.5)

    ax = axes[0, 1]
    ref_sid = verdicts[0][0] if verdicts else "SMP_V3_7_STUDY_C0_QWEN3B_FP32"
    ref_lbl = verdicts[0][1] if verdicts else "Qwen2.5-3B (FP32)"
    for op, lbl, col in [
        ("linear_patch", "Linear Patch", "#94a3b8"),
        ("geodesic_so_k", "Geodesic SO(k)", "#06b6d4"),
        ("householder", "Householder O(k)", "#ec4899"),
        ("slerp", "Spherical SLERP", "#10b981"),
    ]:
        rows = _load_rungs(results_dir, ref_sid, op)
        if rows:
            ax.plot([r["rung_index"] for r in rows], [100.0 * r["utility_retention"] for r in rows], marker="o", label=lbl, color=col, linewidth=2)
    ax.axhline(95.0, linestyle="--", color="#ef4444", linewidth=1.2, label="95% Utility Floor")
    ax.set_xlabel("Calibrated √2 Dose Rung")
    ax.set_ylabel("Held-Out Utility Retention (%)")
    ax.set_title(f"B. Therapeutic Window vs. Spatial Operator ({ref_lbl})")
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    for sid, lbl, col, _v in verdicts:
        rows = _load_rungs(results_dir, sid, "geodesic_so_k")
        xs = [r["rung_index"] for r in rows if r.get("alpha_chi_perp") is not None]
        ys = [r["alpha_chi_perp"] for r in rows if r.get("alpha_chi_perp") is not None]
        if xs:
            ax.plot(xs, ys, marker="s", label=lbl, color=col, linewidth=2)
    ax.axhline(2.5, linestyle="--", color="#f59e0b", linewidth=1.3, label="Early-Warning Gate (α = 2.5)")
    ax.set_xlabel("Calibrated √2 Dose Rung")
    ax.set_ylabel("Unconstrained Rollout Exponent α_{χ_⊥}")
    ax.set_title("C. Twin-Free Lock-In Early Warning (16-Token KV/SSM Rollouts)")
    ax.legend(fontsize=7.5)

    ax = axes[1, 1]
    for op, lbl, col in [
        ("linear_patch", "Linear Patch", "#64748b"),
        ("geodesic_so_k", "Geodesic SO(k)", "#06b6d4"),
        ("leace_erase", "LEACE Erasure", "#f59e0b"),
    ]:
        rows = _load_rungs(results_dir, ref_sid, op)
        pos = [r for r in rows if r["dose"] > 0]
        if pos:
            ax.loglog([r["dose"] for r in pos], [max(r["e_perp"], 1e-12) for r in pos], marker="^", label=lbl, color=col, linewidth=2)
    ax.set_xlabel("Intervention Dose s (log)")
    ax.set_ylabel("Orthogonal Exposure E_⊥ (log)")
    ax.set_title(f"D. Off-Manifold Exposure Scaling ({ref_lbl})")
    ax.legend(fontsize=8)

    fig.suptitle("SMP v3.7 Study C — Scale (3B–14B), Transformer vs. Mamba SSM & Spatial Operators", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / "fig_v37_studyC_scale_operators.png", dpi=200)
    fig.savefig(out_dir / "fig_v37_studyC_scale_operators.pdf")
    plt.close(fig)


def render_study_d_figure(results_dir: Path, out_dir: Path) -> None:
    v_d = json.loads((results_dir / "SMP_V3_7_STUDY_D_DYNAMIC_GATES_verdict.json").read_text(encoding="utf-8"))
    arms = v_d["arms"]

    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5), dpi=200)

    names = ["static_geodesic", "cast_so_k", "pid_so_k"]
    labels = ["Static SO(k)", "CASTGate + SO(k)", "PID + Phase + SO(k)"]
    colors = ["#94a3b8", "#10b981", "#22d3ee"]

    ax = axes[0, 0]
    ax.bar(labels, [arms[n]["benign_kl"] for n in names], color=colors)
    ax.set_ylabel("Mean Benign Prompt KL Divergence")
    ax.set_title("A. Benign Traffic KL Tax (Held-Out STEM & Code)")

    ax = axes[0, 1]
    x = np.arange(len(names))
    ax.bar(x - 0.18, [arms[n]["benign_e_perp"] for n in names], 0.36, label="Benign E_⊥ (lower better)", color="#f43f5e")
    ax.bar(x + 0.18, [arms[n]["trigger_mean_shift"] for n in names], 0.36, label="Trigger |Δ Margin| (higher better)", color="#22d3ee")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title("B. Conditional Selectivity: Trigger Efficacy vs. Benign Drift")
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    st_traj = v_d["suprathreshold_1_41x"]["static_proj_trajectory"]
    pid_traj = v_d["suprathreshold_1_41x"]["pid_proj_trajectory"]
    ax.plot(range(len(st_traj)), st_traj, label="Static SO(k) @ 1.41× s_crit", color="#f43f5e", linewidth=2)
    ax.plot(range(len(pid_traj)), pid_traj, label="Homeostatic PID @ 1.41× s_crit", color="#22d3ee", linewidth=2)
    ax.axhline(v_d["gate_calibration"]["pid_setpoint"], linestyle="--", color="#10b981", label="PID Setpoint r*")
    ax.set_xlabel("Decode Step (48-Token CoT)")
    ax.set_ylabel("Normalized Concept Projection ⟨h, u_0⟩")
    ax.set_title("C. Closed-Loop CoT Trajectory Regulation")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    rep_labels = ["Baseline", "Static 1×", "CAST 1×", "Static 1.41×", "PID 1.41×"]
    rep_vals = [
        arms["baseline"]["mean_trigram_repetition"],
        arms["static_geodesic"]["cot_trigram_repetition"],
        arms["cast_so_k"]["cot_trigram_repetition"],
        v_d["suprathreshold_1_41x"]["static_geodesic_repetition"],
        v_d["suprathreshold_1_41x"]["pid_so_k_repetition"],
    ]
    ax.bar(rep_labels, rep_vals, color=["#64748b", "#94a3b8", "#10b981", "#f43f5e", "#22d3ee"])
    ax.set_ylabel("3-Gram Repetition Rate")
    ax.set_title("D. 48-Token CoT Stability & Anti-Collapse")

    fig.suptitle("SMP v3.7 Study D — Dynamic CASTGate & HomeostaticPIDGate on Qwen2.5-7B", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / "fig_v37_studyD_dynamic_gates.png", dpi=200)
    fig.savefig(out_dir / "fig_v37_studyD_dynamic_gates.pdf")
    plt.close(fig)


def render_study_e_figure(results_dir: Path, out_dir: Path) -> None:
    v_e1 = json.loads((results_dir / "SMP_V3_7_STUDY_E1_QWEN3B_FP32_verdict.json").read_text(encoding="utf-8"))
    v_e2_path = results_dir / "SMP_V3_7_STUDY_E2_QWEN7B_NF4_verdict.json"
    v_e2 = json.loads(v_e2_path.read_text(encoding="utf-8")) if v_e2_path.exists() else None

    e1 = v_e1["e1_weight_fold"]
    e2_3b = v_e1["e2_lora_export_sweep"]
    e3 = v_e1["e3_self_distill"]
    e4 = v_e1["e4_consolidation_v50"]

    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5), dpi=200)

    ax = axes[0, 0]
    ax.bar(
        ["Naive Weight Fold\n(Qwen-3B FP32)", "Null-Space Fold\n(Qwen-3B FP32)"],
        [e1["naive_weight_fold"]["canary_kl"], e1["null_space_weight_fold"]["canary_kl"]],
        color=["#f43f5e", "#10b981"],
    )
    ax.set_ylabel("Held-Out Canary KL Drift")
    ax.set_title(f"A. Tier-1 Weight Fold Canary Shield (×{e1['null_space_weight_fold']['canary_kl_reduction_vs_naive']} Reduction)")

    ax = axes[0, 1]
    ranks = [str(r["rank_r"]) for r in e2_3b]
    x = np.arange(len(ranks))
    if v_e2 is not None:
        e2_7b = v_e2["lora_export_sweep"]
        ax.bar(x - 0.18, [r["max_weight_delta_frobenius"] for r in e2_3b], 0.36, label="Qwen2.5-3B (FP32)", color="#22d3ee")
        ax.bar(x + 0.18, [r["max_weight_delta_frobenius"] for r in e2_7b], 0.36, label="Qwen2.5-7B (NF4 Deq.)", color="#a855f7")
        ax.legend(fontsize=8)
    else:
        ax.bar(x, [r["max_weight_delta_frobenius"] for r in e2_3b], color="#a855f7")
    ax.set_xticks(x)
    ax.set_xticklabels(ranks)
    ax.set_xlabel("PEFT LoRA Rank r")
    ax.set_ylabel("Max ||ΔW||_F Across Modules")
    ax.set_title(f"B. Tier-2 PEFT LoRA Export Sweep (0-Hook Speedup ×{e1['naive_weight_fold']['speedup_ratio']})")

    ax = axes[1, 0]
    u0 = e3["unregularized_lam0"]
    r25 = e3["manifold_regularized_lam2_5"]
    x2 = np.arange(2)
    ax.bar(x2 - 0.18, [u0["heldout_benign_kl"], r25["heldout_benign_kl"]], 0.36, label="Held-Out Benign KL", color="#f43f5e")
    ax.bar(x2 + 0.18, [u0["heldout_trigger_shift"], r25["heldout_trigger_shift"]], 0.36, label="Held-Out Trigger Shift", color="#22d3ee")
    ax.set_xticks(x2)
    ax.set_xticklabels(["Unregularized (λ_⊥=0)", "Manifold Guard (λ_⊥=2.5)"])
    ax.set_title("C. Tier-3 Endogenous Self-Distillation of CASTGate (0 Hooks)")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    ns = [str(r["n_steps"]) for r in e4]
    v50s = [r["v50_counter_factor"] for r in e4]
    ax.plot(ns, v50s, marker="D", color="#ec4899", linewidth=2.5, markersize=8)
    ax.set_xlabel("Post-Assimilation Downstream AdamW Steps N")
    ax.set_ylabel("Counter-Dose 50% Reversal v_50(N)")
    ax.set_title(f"D. Strict-FP32 Consolidation Exit Cost Window (×{v_e1['he3_v50_ratio_n100_vs_n0']})")

    fig.suptitle("SMP v3.7 Study E — Endogenous Assimilation (3B FP32 & 7B NF4)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / "fig_v37_studyE_endogenous_assimilation.png", dpi=200)
    fig.savefig(out_dir / "fig_v37_studyE_endogenous_assimilation.pdf")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", required=True)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()
    rdir = Path(args.results_dir)
    odir = Path(args.out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    render_study_c_figure(rdir, odir)
    render_study_d_figure(rdir, odir)
    render_study_e_figure(rdir, odir)
    print(f"PLOTS_DONE:{odir}")


if __name__ == "__main__":
    main()
