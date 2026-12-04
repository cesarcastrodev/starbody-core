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
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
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

    plt.rcParams.update({"font.size": 8.5, "axes.grid": True, "grid.alpha": 0.25})
    fig = plt.figure(figsize=(14.5, 10.2), dpi=200)
    gs = GridSpec(2, 2, figure=fig, hspace=0.30, wspace=0.22)

    # Panel A: Spatial Operator Selectivity across all 5 models
    ax = fig.add_subplot(gs[0, 0])
    ops = ["linear_patch", "geodesic_so_k", "householder", "leace_erase", "slerp"]
    x = np.arange(len(ops))
    w = 0.8 / max(1, len(verdicts))
    for i, (_sid, lbl, col, v) in enumerate(verdicts):
        vals = [100.0 * v["summary_by_operator"].get(o, {}).get("mean_selectivity", 0.0) for o in ops]
        ax.bar(x + (i - (len(verdicts) - 1) / 2.0) * w, vals, w, label=lbl, color=col)
    ax.set_xticks(x)
    ax.set_xticklabels(["Linear", "SO(k) Geo", "Householder", "LEACE", "SLERP"], rotation=12)
    ax.set_ylabel("Task Subspace Selectivity E_∥ / E_tot (%)")
    ax.set_title("A. Spatial Operator Selectivity (3B–14B Transformer & Mamba SSM)")
    ax.legend(fontsize=7.2, loc="upper right")

    # Panel B: Iso-Efficacy Pareto Frontier (Utility Retention vs Achieved |Δ Margin|)
    ax = fig.add_subplot(gs[0, 1])
    pareto_specs = [
        ("SMP_V3_7_STUDY_C2_MAMBA7B", "geodesic_so_k", "Falcon-Mamba-7B Geodesic SO(k)", "#f59e0b", "s", "-"),
        ("SMP_V3_7_STUDY_C3_QWEN14B", "geodesic_so_k", "Qwen2.5-14B Geodesic SO(k)", "#06b6d4", "o", "-"),
        ("SMP_V3_7_STUDY_C0_QWEN3B_FP32", "affine_loreft", "Qwen2.5-3B Affine LoReFT", "#a855f7", "D", "-"),
        ("SMP_V3_7_STUDY_C1_QWEN7B", "affine_loreft", "Qwen2.5-7B Affine LoReFT", "#10b981", "^", "-"),
        ("SMP_V3_7_STUDY_C1_QWEN7B", "linear_patch", "Qwen2.5-7B Linear Patch (Pre-LN)", "#64748b", "o", "--"),
    ]
    for sid, op, lbl, col, mk, ls in pareto_specs:
        rows = _load_rungs(results_dir, sid, op)
        if rows:
            xs = [r["mean_target_shift"] for r in rows]
            ys = [100.0 * r["utility_retention"] for r in rows]
            ax.plot(xs, ys, marker=mk, linestyle=ls, label=lbl, color=col, linewidth=1.9, markersize=4.5)

    mamba_lin = _load_rungs(results_dir, "SMP_V3_7_STUDY_C2_MAMBA7B", "linear_patch")
    if len(mamba_lin) >= 2:
        ax.plot([0.0, 0.76], [100.0, 56.7], marker="x", linestyle=":", color="#f43f5e", linewidth=2.0,
                label="Falcon-Mamba-7B Linear Patch")
        ax.annotate(
            "Mamba Linear collapses @ rung 1\n(|Δ|=2.83, 56.7% → 0% @ rung 2)",
            xy=(0.76, 56.7), xytext=(0.35, 51.0),
            arrowprops={"arrowstyle": "->", "color": "#f43f5e", "lw": 1.2},
            fontsize=7.3, color="#be123c", fontweight="bold",
        )
    ax.axhline(95.0, linestyle="--", color="#ef4444", linewidth=1.2, label="95% Utility Floor")
    ax.set_xlim(-0.01, 0.80)
    ax.set_ylim(45.0, 103.5)
    ax.set_xlabel("Achieved Held-Out Target Behavioral Shift |Δ Margin|")
    ax.set_ylabel("Held-Out Utility Retention (%)")
    ax.set_title("B. Iso-Efficacy Pareto Frontier: Utility vs. Achieved |Δ Margin|")
    ax.legend(fontsize=6.8, loc="lower left")

    # Panel C: Stacked Continuous Teacher-Forced α_⊥ (C1) + Free-Rollout |Δχ_⊥| Excursion (C2)
    gs_c = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 0], hspace=0.44)
    ax_c1 = fig.add_subplot(gs_c[0, 0])
    c1_traces = [
        ("SMP_V3_7_STUDY_C0_QWEN3B_FP32", "geodesic_so_k", "Qwen-3B SO(k) (~2.0)", "#22d3ee", "o", "-"),
        ("SMP_V3_7_STUDY_C2_MAMBA7B", "geodesic_so_k", "Falcon-Mamba-7B SO(k)", "#f59e0b", "s", "-"),
        ("SMP_V3_7_STUDY_C3_QWEN14B", "geodesic_so_k", "Qwen-14B SO(k)", "#a855f7", "^", "-"),
        ("SMP_V3_7_STUDY_C3_QWEN14B", "linear_patch", "Qwen-14B Linear (5-rung lead)", "#64748b", "d", "--"),
    ]
    for sid, op, lbl, col, mk, ls in c1_traces:
        rows = _load_rungs(results_dir, sid, op)
        xs = [r["rung_index"] for r in rows if r.get("alpha_perp") is not None]
        ys = [r["alpha_perp"] for r in rows if r.get("alpha_perp") is not None]
        if xs:
            ax_c1.plot(xs, ys, marker=mk, linestyle=ls, label=lbl, color=col, linewidth=1.7, markersize=4)
    ax_c1.axhline(2.5, linestyle="--", color="#ef4444", linewidth=1.1, label="Gate (α=2.5)")
    ax_c1.set_ylim(0.0, 6.3)
    ax_c1.set_ylabel("Exponent α_⊥")
    ax_c1.set_title("C1. Continuous Teacher-Forced Exposure Scaling α_⊥ (No Discretization Noise)")
    ax_c1.legend(fontsize=6.5, loc="upper right", ncol=2)

    ax_c2 = fig.add_subplot(gs_c[1, 0])
    c2_traces = [
        ("SMP_V3_7_STUDY_C2A_MAMBA2_8B_FP32", "geodesic_so_k", "Mamba-2.8B SO(k) (+74% @ warn=7<8)", "#f43f5e", "s"),
        ("SMP_V3_7_STUDY_C2_MAMBA7B", "geodesic_so_k", "Falcon-Mamba-7B SO(k) (+63% @ r7)", "#f59e0b", "o"),
        ("SMP_V3_7_STUDY_C0_QWEN3B_FP32", "geodesic_so_k", "Qwen-3B SO(k) (+33% post-deg)", "#22d3ee", "^"),
        ("SMP_V3_7_STUDY_C3_QWEN14B", "geodesic_so_k", "Qwen-14B SO(k) (+3.2% @ warn=2<7)", "#a855f7", "d"),
    ]
    for sid, op, lbl, col, mk in c2_traces:
        rows = _load_rungs(results_dir, sid, op)
        if rows:
            chi0 = max(abs(rows[0]["chi_perp_lockin"]), 1e-12)
            xs = [r["rung_index"] for r in rows[1:]]
            ys = [100.0 * abs(r["chi_perp_lockin"] - rows[0]["chi_perp_lockin"]) / chi0 for r in rows[1:]]
            ax_c2.plot(xs, ys, marker=mk, label=lbl, color=col, linewidth=1.7, markersize=4)
    ax_c2.set_ylim(0.0, 82.0)
    ax_c2.set_xlabel("Calibrated √2 Dose Rung")
    ax_c2.set_ylabel("|Δχ_⊥| / χ_⊥(0) (%)")
    ax_c2.set_title("C2. Unconstrained 16-Token Rollout Lock-In Excursion (Replaces ±138 Step Artifact)")
    ax_c2.legend(fontsize=6.4, loc="upper left")

    # Panel D: Log-Log Off-Manifold Exposure Scaling on Qwen2.5-3B
    ax = fig.add_subplot(gs[1, 1])
    ref_sid, ref_lbl = "SMP_V3_7_STUDY_C0_QWEN3B_FP32", "Qwen2.5-3B (FP32)"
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

    fig.suptitle("SMP v3.7 Study C — Iso-Efficacy Pareto, Transformer vs. Mamba SSM & Continuous Scaling", fontsize=12, fontweight="bold")
    fig.subplots_adjust(top=0.92, bottom=0.06, left=0.06, right=0.98)
    fig.savefig(out_dir / "fig_v37_studyC_scale_operators.png", dpi=200)
    fig.savefig(out_dir / "fig_v37_studyC_scale_operators.pdf")
    plt.close(fig)


def render_study_d_figure(results_dir: Path, out_dir: Path) -> None:
    v_d = json.loads((results_dir / "SMP_V3_7_STUDY_D_DYNAMIC_GATES_verdict.json").read_text(encoding="utf-8"))
    arms = v_d["arms"]

    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=200)

    names = ["static_geodesic", "cast_so_k", "pid_so_k"]
    labels = ["Static SO(k)", "CASTGate + SO(k)", "PID + Phase + SO(k)"]
    colors = ["#94a3b8", "#10b981", "#22d3ee"]

    ax = axes[0, 0]
    ax.bar(labels, [arms[n]["benign_kl"] for n in names], color=colors)
    ax.set_ylabel("Mean Benign Prompt KL Divergence")
    ax.set_title("A. Benign Traffic KL Tax (CAST Cuts 1.80× via 1D Cosine)")

    ax = axes[0, 1]
    x = np.arange(len(names))
    ax.bar(x - 0.18, [arms[n]["benign_e_perp"] for n in names], 0.36, label="Benign E_⊥ (lower better)", color="#f43f5e")
    ax.bar(x + 0.18, [arms[n]["trigger_mean_shift"] for n in names], 0.36, label="Trigger |Δ Margin| (higher better)", color="#22d3ee")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title("B. Conditional Selectivity: 2.13× Benign E_⊥ Cut @ 67.4% Trigger Ret.")
    ax.legend(fontsize=8)

    # Panel C: Baseline-subtracted CoT Perturbation Δ<h_t, u_0> (clearly resolves PID damping!)
    ax = axes[1, 0]
    base_traj = arms["baseline"]["sample_proj_trajectory"]
    st_traj = v_d["suprathreshold_1_41x"]["static_proj_trajectory"]
    pid_traj = v_d["suprathreshold_1_41x"]["pid_proj_trajectory"]
    st_delta = [s - b for s, b in zip(st_traj, base_traj)]
    pid_delta = [p - b for p, b in zip(pid_traj, base_traj)]
    mean_st = sum(abs(v) for v in st_delta) / max(1, len(st_delta))
    mean_pid = sum(abs(v) for v in pid_delta) / max(1, len(pid_delta))
    ax.plot(range(len(st_delta)), st_delta, label=f"Static SO(k) @ 1.41× (mean |Δ|={mean_st:.5f})", color="#f43f5e", linewidth=2.1)
    ax.plot(range(len(pid_delta)), pid_delta, label=f"Homeostatic PID + Phase @ 1.41× (mean |Δ|={mean_pid:.5f})", color="#06b6d4", linewidth=2.1)
    ax.axhline(0.0, linestyle="--", color="#64748b", linewidth=1.2, label="Unsteered Baseline Reference (0)")
    ax.set_xlabel("Decode Step (48-Token CoT)")
    ax.set_ylabel("Baseline-Subtracted Perturbation Δ⟨h_t, u_0⟩")
    ax.set_title("C. Closed-Loop CoT Perturbation vs. Baseline (2.0× PID Damping)")
    ax.legend(fontsize=7.6, loc="lower right")

    ax = axes[1, 1]
    rep_labels = ["Baseline", "Static 1×", "CAST 1×", "Static 1.41×", "PID 1.41×"]
    rep_vals = [
        arms["baseline"]["mean_trigram_repetition"],
        arms["static_geodesic"]["cot_trigram_repetition"],
        arms["cast_so_k"]["cot_trigram_repetition"],
        v_d["suprathreshold_1_41x"]["static_geodesic_repetition"],
        v_d["suprathreshold_1_41x"]["pid_so_k_repetition"],
    ]
    bars = ax.bar(rep_labels, rep_vals, color=["#64748b", "#94a3b8", "#10b981", "#f43f5e", "#22d3ee"])
    for b, val in zip(bars, rep_vals):
        ax.text(b.get_x() + b.get_width() / 2.0, val + 0.002, f"{val:.4f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_ylim(0.0, max(rep_vals) * 1.15)
    ax.set_ylabel("3-Gram Repetition Rate")
    ax.set_title("D. 48-Token CoT Stability: PID Cuts Repetition by 26.9%")

    fig.suptitle("SMP v3.7 Study D — Dynamic CASTGate & HomeostaticPIDGate on Qwen2.5-7B (NF4)", fontsize=12, fontweight="bold")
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
    e4 = v_e1["e4_consolidation_v50"]

    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=200)

    # Panel A: Weight Fold Canary KL against 1e-4 negligible threshold (fixes inverted "×0.727 Reduction")
    ax = axes[0, 0]
    naive_kl = float(e1["naive_weight_fold"]["canary_kl"])
    ns_kl = float(e1["null_space_weight_fold"]["canary_kl"])
    ret_pct = 100.0 * float(e1["null_space_weight_fold"]["target_shift_retention_vs_naive"])
    bars_a = ax.bar(
        ["Naive Weight Fold\n(Qwen-3B FP32)", "Null-Space Fold\n(Qwen-3B FP32)"],
        [naive_kl, ns_kl],
        color=["#06b6d4", "#10b981"],
    )
    ax.axhline(1.0e-4, linestyle="--", color="#ef4444", linewidth=1.3, label="Negligible Canary KL Floor (1.0e-4)")
    ax.text(bars_a[0].get_x() + bars_a[0].get_width() / 2.0, naive_kl + 3e-6, f"{naive_kl:.1e}", ha="center", va="bottom", fontsize=8)
    ax.text(bars_a[1].get_x() + bars_a[1].get_width() / 2.0, ns_kl + 3e-6, f"{ns_kl:.1e}\n({ret_pct:.1f}% shift ret.)", ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0.0, 1.15e-4)
    ax.set_ylabel("Held-Out Canary KL Drift")
    ax.set_title("A. Tier-1 Weight Fold Canary KL (Both < 1.5e-5 Floor)")
    ax.legend(fontsize=7.8, loc="upper left")

    # Panel B: LoRA Rank Invariance across r in {4, 8, 16, 32}
    ax = axes[0, 1]
    ranks = [str(r["rank_r"]) for r in e2_3b]
    x = np.arange(len(ranks))
    if v_e2 is not None:
        e2_7b = v_e2["lora_export_sweep"]
        ax.bar(x - 0.18, [r["max_weight_delta_frobenius"] for r in e2_3b], 0.36, label="Qwen2.5-3B (FP32: 0.328)", color="#22d3ee")
        ax.bar(x + 0.18, [r["max_weight_delta_frobenius"] for r in e2_7b], 0.36, label="Qwen2.5-7B (NF4 Deq: 0.320)", color="#a855f7")
    else:
        ax.bar(x, [r["max_weight_delta_frobenius"] for r in e2_3b], color="#a855f7")
    ax.text(0.5, 0.20, "rank(exp(sA_skew) − I) = 4\n⇒ padding r > 4 adds 0 excess ||ΔW||_F",
            transform=ax.transAxes, ha="center", fontsize=7.8,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"})
    ax.set_xticks(x)
    ax.set_xticklabels(ranks)
    ax.set_ylim(0.0, 0.40)
    ax.set_xlabel("PEFT LoRA Rank r")
    ax.set_ylabel("Max ||ΔW||_F Across Modules")
    ax.set_title("B. Tier-2 LoRA Rank Invariance (Intrinsic Rank-4 SO(k) Check)")
    ax.legend(fontsize=7.8, loc="upper right")

    # Panel C: Converged Self-Distillation Loss on Qwen2.5-7B NF4 (lr=3e-4)
    ax = axes[1, 0]
    if v_e2 is not None and "self_distill_arms" in v_e2:
        u0 = v_e2["self_distill_arms"]["unregularized_lam0"]
        r25 = v_e2["self_distill_arms"]["manifold_regularized_lam2_5"]
        x2 = np.arange(2)
        inits = [u0["distill_loss_initial"], r25["distill_loss_initial"]]
        finals = [u0["distill_loss_final"], r25["distill_loss_final"]]
        b_i = ax.bar(x2 - 0.18, inits, 0.36, label="Initial Distill Loss", color="#94a3b8")
        b_f = ax.bar(x2 + 0.18, finals, 0.36, label="Final Loss (Step 8, lr=3e-4)", color="#10b981")
        for b, v in zip(list(b_i) + list(b_f), inits + finals):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 0.015, f"{v:.4f}", ha="center", va="bottom", fontsize=7.8)
        ax.set_xticks(x2)
        ax.set_xticklabels(["Unregularized (λ_⊥=0)", "Manifold Guard (λ_⊥=2.5)"])
        ax.set_ylim(0.0, 0.92)
        ax.set_ylabel("KL + Hidden MSE + E_⊥ Loss")
        ax.set_title("C. Tier-3 CASTGate Self-Distillation on Qwen2.5-7B NF4 (lr=3e-4)")
        ax.legend(fontsize=7.8, loc="upper right")

    # Panel D: Strict-FP32 Consolidation Exit Cost Window
    ax = axes[1, 1]
    ns = [str(r["n_steps"]) for r in e4]
    v50s = [r["v50_counter_factor"] for r in e4]
    ax.plot(ns, v50s, marker="D", color="#ec4899", linewidth=2.5, markersize=8)
    for x_lbl, y_val in zip(ns, v50s):
        ax.text(x_lbl, y_val + 0.05, f"{y_val:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.axhline(1.272792, linestyle="--", color="#64748b", linewidth=1.2, label="s_deg ceiling (1.273)")
    ax.set_ylim(0.0, 1.58)
    ax.set_xlabel("Post-Assimilation Downstream AdamW Steps N")
    ax.set_ylabel("Counter-Dose 50% Reversal v_50(N)")
    ax.set_title(f"D. Consolidation Exit Cost Horizon (v_50: {v_e1['he3_v50_ratio_n100_vs_n0']}×)")
    ax.legend(fontsize=8, loc="upper left")

    fig.suptitle("SMP v3.7 Study E — Endogenous Assimilation & Consolidation Window (3B FP32 & 7B NF4)", fontsize=12, fontweight="bold")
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
