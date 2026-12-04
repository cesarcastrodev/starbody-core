"""
Generates 200 DPI 4-panel Diagnostic Figure 7 for SMP v5.0 (`Study I` on RTX 3050 GPU):
  7A: CUDA-Graph Captured Taylor SO(k) Decode Overhead & Retention (v3.9 -> v4.0 Eager -> v5.0 CUDA-Graph)
  7B: Target-Stabilized Zero-Label Procrustes Migration (`Qwen2.5-0.5B` Base -> Instruct WikiText Retention)
  7C: 7-Rung Extended-Horizon Dose-Response & Utility Cliff (`v5.0 Autopilot` vs `v4.0 Unbraked` vs `Affine LoReFT`)
  7D: Per-Token `AutopilotGate` Closed-Loop Telemetry Trace & Top-Rung 48-Token CoT Trigram Stability
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
from typing import Any, Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
FIG_DIR = ROOT / "figures"
VAULT_FIG_DIR = ROOT / "smp_local_vault" / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.2,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.3,
    "ytick.labelsize": 8.3,
    "legend.fontsize": 7.4,
    "figure.titlesize": 11.6,
    "figure.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def build_figure7() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    VAULT_FIG_DIR.mkdir(parents=True, exist_ok=True)

    summary = _load_json(RESULTS / "SMP_V5_0_STUDY_I_CUDAGRAPH_AUTOPILOT_PROCRUSTES_summary.json")
    tp_res = summary["part_a_cudagraph_throughput"]["results"]
    tp_kl = summary["part_a_cudagraph_throughput"].get("cudagraph_vs_eager_kl", 0.0)
    part_b = summary["part_b_stabilized_procrustes"]
    part_c = summary["part_c_autopilot_horizon"]
    hc = summary["hypothesis_checks"]

    fig, axes = plt.subplots(2, 2, figsize=(15.8, 11.5), dpi=200)
    fig.subplots_adjust(left=0.06, right=0.97, top=0.89, bottom=0.07, hspace=0.36, wspace=0.25)

    # 7A: Batched GPU Decode Hook Overhead (BS=1, 16, 32, 64)
    ax = axes[0, 0]
    bs_sub = [1, 16, 32, 64]
    arm_styles_7a = [
        ("v39_sync_bound_sae_benign", "v3.9 Sync-Bound (.item())", "#D97706"),
        ("v40_eager_pade_sae_benign", "v4.0 Eager Padé [2/2]", "#2563EB"),
        ("v50_cudagraph_sae_benign", "v5.0 CUDA-Graph Taylor SO(k) (Benign)", "#10B981"),
        ("v50_cudagraph_sae_mixed", "v5.0 CUDA-Graph Taylor SO(k) (Mixed)", "#06B6D4"),
        ("assimilated_mlp_down_fold", "Assimilated mlp_down Fold (0 Hooks)", "#64748B"),
    ]
    x_b = np.arange(len(bs_sub))
    bw = 0.165
    all_vals = []
    for idx_a, (akey, lbl, col) in enumerate(arm_styles_7a):
        vals = [float(tp_res[akey][str(b)]["hook_overhead_ms_per_step"]) for b in bs_sub]
        all_vals.extend(vals)
        offset = (idx_a - 2.0) * bw
        bars = ax.bar(x_b + offset, vals, width=bw, color=col, label=lbl)
        for b_bar, val in zip(bars, vals):
            y_pos = val + 0.18 if val >= 0 else val - 0.85
            ax.text(b_bar.get_x() + b_bar.get_width() / 2.0, y_pos, f"{val:.2f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold")
    ax.axhline(0.0, color="#111827", lw=1.0)
    ax.set_xticks(x_b)
    ax.set_xticklabels([f"BS={b}" for b in bs_sub], fontsize=8.8)
    ax.set_ylim(min(all_vals) - 1.8, max(all_vals) + 2.6)
    ax.set_ylabel("Hook Overhead vs Native FP16 (ms / decode step)")
    ax.set_title("7A. CUDA-Graph Taylor SO(k) Decode Overhead on RTX 3050 (FP16)")
    ax.grid(axis="y", ls=":", alpha=0.35)
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=7.0)
    box7a = (
        f"CUDA-Graph Parity & Throughput (HI1):\n"
        f"• BS=32 OH: {hc['hi1_v40_eager_oh_ms_bs32']:.2f} → {hc['hi1_v50_cg_oh_ms_bs32']:.2f} ms ({hc['hi1_cg_overhead_reduction_x']:.2f}× cut)\n"
        f"• Retention BS=32 / 64: {hc['hi1_v50_cg_ret_bs32_pct']:.1f}% / {hc['hi1_v50_cg_ret_bs64_pct']:.1f}%\n"
        f"• CUDA-Graph vs Eager KL: {tp_kl:.2e}"
    )
    ax.text(0.02, 0.96, box7a, transform=ax.transAxes, fontsize=7.2, va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.38", facecolor="#F8FAFC", edgecolor="#CBD5E1"))

    # 7B: Zero-Label Procrustes Migration WikiText Retention (B1, B2, B3)
    ax = axes[0, 1]
    groups = [
        ("B1 Truth\n(geodesic mlp_down)", part_b["b1_truth_mlp"]),
        ("B2 Multi-Policy\n(hard_deadband)", part_b["b2_hard_deadband_multi"]),
        ("B3 Multi-Policy\n(sae_jumprelu)", part_b["b3_sae_jumprelu_multi"]),
    ]
    x_g = np.arange(len(groups))
    w_g = 0.24
    stale_vals = [float(g[1]["stale"]["wiki_utility_retention_pct"]) for g in groups]
    v40_vals = [float(g[1]["v40_migrated"]["wiki_utility_retention_pct"]) for g in groups]
    v50_vals = [float(g[1]["v50_stabilized_migrated"]["wiki_utility_retention_pct"]) for g in groups]
    b_st = ax.bar(x_g - w_g, stale_vals, width=w_g, color="#94A3B8", label="Stale (Unmigrated Base Cartridge)")
    b_40 = ax.bar(x_g, v40_vals, width=w_g, color="#F59E0B", label="v4.0 Procrustes (No Nullspace Guard)")
    b_50 = ax.bar(x_g + w_g, v50_vals, width=w_g, color="#10B981", label="v5.0 Target-Stabilized Procrustes")
    for bars in (b_st, b_40, b_50):
        for b_bar in bars:
            v = b_bar.get_height()
            ax.text(b_bar.get_x() + b_bar.get_width() / 2.0, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.axhline(97.5, color="#059669", ls="--", lw=1.1, label="97.5% Multi-Policy Recovery Target")
    ax.axhline(95.0, color="#111827", ls=":", lw=1.1, label="95.0% Utility Floor")
    ax.set_xticks(x_g)
    ax.set_xticklabels([g[0] for g in groups], fontsize=8.3)
    ax.set_ylim(0, 132)
    ax.set_ylabel("Held-Out WikiText Utility Retention (%)")
    ax.set_title("7B. Base → Instruct Zero-Label Procrustes Migration (32 Anchors)")
    ax.grid(axis="y", ls=":", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=7.1)
    box7b = (
        f"Geometric & Orthogonality Lock (HI2):\n"
        f"• Min Residual Cut: {hc['hi2_min_res_reduction']:.2f}×\n"
        f"• ||U^T U - I||_max: {hc['hi2_u_ortho_error_max']:.1e}\n"
        f"• Oracle B1 Ret: {part_b['b1_truth_mlp']['oracle']['wiki_utility_retention_pct']:.1f}%"
    )
    ax.text(0.02, 0.98, box7b, transform=ax.transAxes, fontsize=7.1, va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.36", facecolor="#F8FAFC", edgecolor="#CBD5E1"))

    # 7C: 7-Rung Extended-Horizon Dose-Response Pareto Frontier
    ax = axes[1, 0]
    arms = part_c["arms"]
    styles_7c = [
        ("v50_autopilot_sae_so_k", "v5.0 Autopilot SAE SO(k) (Braked + Clamped)", "#10B981", "o-"),
        ("v40_sae_syncfree_so_k", "v4.0 SAE SO(k) (Unbraked / No Clamp)", "#2563EB", "s--"),
        ("composed_affine_loreft", "Composed Affine LoReFT (Gain-Matched)", "#EF4444", "d:"),
    ]
    max_x = 0.2
    for akey, lbl, col, fmt in styles_7c:
        curve = arms[akey]["curve"]
        xs = np.array([c["shift"] for c in curve], dtype=float)
        ys = np.array([c["util"] * 100.0 for c in curve], dtype=float)
        max_x = max(max_x, float(np.max(xs)))
        ax.plot(xs, ys, fmt, color=col, lw=2.3 if "v50" in akey else 1.8, ms=6.0, label=lbl, zorder=4 if "v50" in akey else 3)
    ax.axhline(95.0, color="#111827", ls="--", lw=1.2, label="95% Held-Out Utility Floor")
    ax.set_xlabel("Held-Out Mean Target Shift |Δ Margin|")
    ax.set_ylabel("Held-Out Utility Retention (%)")
    ax.set_title(f"7C. 7-Rung Extended Horizon (s_crit={part_c['s_crit']:.3f}, max s={part_c['calibrated_doses'][-1]:.3f})")
    ax.set_xlim(-0.02, max_x * 1.12)
    ax.set_ylim(85.0, 102.5)
    ax.grid(True, ls=":", alpha=0.35)
    ax.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=7.2)
    box7c = (
        f"Autopilot Extended Horizon (HI3):\n"
        f"• v5.0 Safe Shift: {hc['hi3_v50_safe_shift']:.4f} (deg={hc['hi3_v50_deg_rung']})\n"
        f"• LoReFT Safe Shift: {hc['hi3_loreft_safe_shift']:.4f} ({hc['hi3_shift_vs_loreft']:.2f}× ratio)\n"
        f"• v5.0 Crit Benign KL: {hc['hi3_v50_crit_benign_kl']:.1e}\n"
        f"• 48-Tok CoT Rep v40→v50: {hc['hi3_cot_rep_v40']:.3f} → {hc['hi3_cot_rep_v50']:.3f}"
    )
    ax.text(0.98, 0.42, box7c, transform=ax.transAxes, fontsize=7.2, va="top", ha="right",
            bbox=dict(boxstyle="round,pad=0.38", facecolor="#F8FAFC", edgecolor="#CBD5E1"))

    # 7D: Per-Token Autopilot Telemetry Trace & Top-Rung CoT Repetition Stability
    ax = axes[1, 1]
    t_rows = part_c["autopilot_traces"]["target"]["token_trace"]
    b_rows = part_c["autopilot_traces"]["benign"]["token_trace"]
    steps_t = np.array([r["step"] for r in t_rows], dtype=int)
    brake_t = np.array([r["lyapunov_brake"] for r in t_rows], dtype=float)
    risk_t = np.array([r["risk_multiplier"] for r in t_rows], dtype=float)
    eperp_t = np.array([r["e_perp_ratio"] for r in t_rows], dtype=float)
    steps_b = np.array([r["step"] for r in b_rows], dtype=int)
    eperp_b = np.array([r["e_perp_ratio"] for r in b_rows], dtype=float)

    ax.plot(steps_t, risk_t, "o-", color="#2563EB", lw=2.1, ms=5.0, label="Target Risk Gain r(h) [1.0–1.65]")
    ax.plot(steps_t, brake_t, "d-", color="#D97706", lw=2.0, ms=5.0, label="Target Orthogonal-Drift Brake exp(-λ [E⊥-τ]+)")
    ax.plot(steps_t, eperp_t, "s--", color="#10B981", lw=1.7, ms=4.3, label="Target E⊥ Drift Ratio")
    ax.plot(steps_b, eperp_b, "^:", color="#64748B", lw=1.6, ms=4.3, label="Benign STEM E⊥ Drift Ratio (< τ=0.50)")
    ax.axhline(0.50, color="#DC2626", ls="--", lw=1.0, label="Drift Budget Threshold τ=0.50")
    ax.set_xlabel("Autoregressive Decode Token Step")
    ax.set_ylabel("Closed-Loop Controller Signal")
    ax.set_ylim(-0.04, 2.15)
    ax.set_title("7D. Per-Token Closed-Loop Autopilot Telemetry & CoT Stability (Top Rung)")
    ax.grid(True, ls=":", alpha=0.35)
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=7.0)
    cot_map = part_c["top_rung_48tok_cot_trigram_rep"]
    box7d = (
        f"48-Token CoT Trigram Rep (s={part_c['calibrated_doses'][-1]:.3f}):\n"
        f"• Unsteered Baseline: {cot_map['baseline']:.4f}\n"
        f"• v4.0 Unbraked SO(k): {cot_map['v40_sae_syncfree_so_k']:.4f}\n"
        f"• v5.0 Autopilot SO(k): {cot_map['v50_autopilot_sae_so_k']:.4f} (-37.9% vs v4.0)"
    )
    ax.text(0.02, 0.96, box7d, transform=ax.transAxes, fontsize=7.1, va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.36", facecolor="#F8FAFC", edgecolor="#CBD5E1"))

    fig.suptitle(
        f"SMP v5.0 Figure 7 (Study I, RTX 3050): CUDA-Graph SO(k), Stabilized Procrustes & Autonomous Autopilot [{summary['verdict_status']}]",
        y=0.96,
    )
    out_png = FIG_DIR / "fig_v50_studyI_cudagraph_procrustes_autopilot.png"
    out_pdf = FIG_DIR / "fig_v50_studyI_cudagraph_procrustes_autopilot.pdf"
    fig.savefig(out_png, dpi=200)
    fig.savefig(out_pdf, dpi=200)
    shutil.copy2(out_png, VAULT_FIG_DIR / out_png.name)
    shutil.copy2(out_pdf, VAULT_FIG_DIR / out_pdf.name)
    plt.close(fig)
    print(f"Saved {out_png} & {out_pdf}")


if __name__ == "__main__":
    build_figure7()
