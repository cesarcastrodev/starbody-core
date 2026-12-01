"""
Generates 200 DPI 4-panel Diagnostic Figure 6 for SMP v4.0 (`Study H` on RTX 3050 GPU):
  6A: Extended-Horizon Qwen2.5-0.5B-Instruct Multi-Policy Iso-Efficacy Pareto Frontier
  6B: Benign STEM KL Across Extended Horizon & Sync-Free Padé [2/2] Exactness
  6C: Zero-Label Cross-Checkpoint Procrustes Alignment (`Qwen2.5-0.5B` Base -> Instruct)
  6D: Sync-Bound (`v3.9`) vs. Sync-Free Padé (`v4.0`) vs. Zero-Hook `mlp_down` Fold Overhead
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


ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIG_DIR = ROOT / "figures"
VAULT_FIG_DIR = ROOT / "smp_local_vault" / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.3,
    "axes.titlesize": 10.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.3,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "legend.fontsize": 7.5,
    "figure.titlesize": 11.8,
    "figure.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def build_figure6() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    VAULT_FIG_DIR.mkdir(parents=True, exist_ok=True)

    summary = _load_json(RESULTS / "SMP_V4_0_STUDY_H_PROCRUSTES_AND_SYNCFREE_GPU_summary.json")
    part_a = summary["part_a_sae_horizon"]
    part_b = summary["part_b_procrustes"]
    part_c = summary["part_c_throughput"]["results"]
    hc = summary["hypothesis_checks"]

    fig, axes = plt.subplots(2, 2, figsize=(15.6, 11.4), dpi=200)
    fig.subplots_adjust(left=0.06, right=0.97, top=0.89, bottom=0.07, hspace=0.36, wspace=0.25)

    # 6A: Extended-Horizon Iso-Efficacy Pareto Frontier (Qwen2.5-0.5B-Instruct FP32)
    ax = axes[0, 0]
    arms = part_a["arms"]
    styles = [
        ("sae_jumprelu_syncfree_so_k", "Pruned SAE Padé Sync-Free (v4.0)", "#10B981", "o-"),
        ("hard_deadband_gauge_so_k", "Hard-Deadband Fisher Gauge", "#2563EB", "^-."),
        ("composed_affine_loreft", "Composed Affine LoReFT (static)", "#6B7280", "d:"),
    ]
    for akey, lbl, col, fmt in styles:
        curve = arms[akey]["curve"]
        xs = np.array([c["shift"] for c in curve], dtype=float)
        ys = np.array([c["util"] * 100.0 for c in curve], dtype=float)
        ax.plot(xs, ys, fmt, color=col, lw=2.3 if "sae" in akey else 1.8, ms=6.0, label=lbl, zorder=4 if "sae" in akey else 3)

    ax.axhline(95.0, color="#111827", ls="--", lw=1.2, label="95% Held-Out Utility Floor")
    ax.set_xlabel("Held-Out Mean Target Shift |Δ Margin|")
    ax.set_ylabel("Held-Out Utility Retention (%)")
    ax.set_title("6A. Qwen2.5-0.5B-Instruct SAE Horizon Pareto Frontier (s up to 1.56 rad)")
    ax.set_xlim(-0.02, 0.72)
    ax.set_ylim(-5, 108)
    ax.grid(True, ls=":", alpha=0.35)
    ax.legend(loc="lower left", frameon=True, framealpha=0.94)

    box6a = (
        f"7-Rung Ladder (max s={part_a['calibrated_doses'][-1]:.3f}):\n"
        f"• SAE Safe Shift: {hc['hh1_sae_safe_shift']:.4f} (99.8% util, deg=None)\n"
        f"• LoReFT Shift: {hc['hh1_loreft_safe_shift']:.4f} (95.1% util, kl=0.040)\n"
        f"• Shift Ratio: {hc['hh1_shift_vs_loreft']:.2f}× (<3.0× HH1 threshold)\n"
        f"• Hard-Deadband reaches 3.66 shift at 0% util"
    )
    ax.text(0.98, 0.76, box6a, transform=ax.transAxes, fontsize=7.4, va="top", ha="right",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#F8FAFC", edgecolor="#CBD5E1"))

    # 6B: Benign STEM KL vs Dose + Padé Exactness
    ax = axes[0, 1]
    for akey, lbl, col, fmt in styles:
        curve = arms[akey]["curve"]
        xs = np.array([c["dose"] for c in curve], dtype=float)
        kls = np.array([max(c["ben_kl"], 1e-8) for c in curve], dtype=float)
        ax.plot(xs, kls, fmt, color=col, lw=2.2 if "sae" in akey else 1.8, ms=5.5, label=lbl)
    ax.set_yscale("log")
    ax.set_ylim(4e-9, 2e1)
    ax.axhline(1e-5, color="#DC2626", ls="--", lw=1.1, label="1e-5 Benign Leak Ceiling")
    ax.set_xlabel("Steered Dose s (rad)")
    ax.set_ylabel("Benign STEM KL Divergence (log scale, floor=1e-8)")
    ax.set_title("6B. Zero Benign Leak Across 7 Rungs & Padé [2/2] Exactness")
    ax.grid(True, which="both", ls=":", alpha=0.35)
    ax.legend(loc="upper left", frameon=True, framealpha=0.94)
    box6b = (
        f"Exact Algebraic & Gate Fidelity:\n"
        f"• SAE Crit Benign KL: {hc['hh1_sae_crit_benign_kl']:.1e}\n"
        f"• Padé [2/2] vs Expm KL: {hc['hh1_pade_vs_exact_kl']:.1e}\n"
        f"• Order Hysteresis KL_sym: {hc['hh1_sae_order_sym_kl']:.1e}\n"
        f"• 128× SAE Pruned Err: {hc['hh1_max_pruned_err']:.1e}"
    )
    ax.text(0.98, 0.25, box6b, transform=ax.transAxes, fontsize=7.4, va="bottom", ha="right",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#F8FAFC", edgecolor="#CBD5E1"))

    # 6C: Zero-Label Cross-Checkpoint Procrustes Migration (Qwen2.5-0.5B Base -> Instruct)
    ax = axes[1, 0]
    cats = [
        "A1 Truth (mlp_down)\nSubspace Cosine",
        "A2 Multi-Policy\nSubspace Cosine",
        "A1 Normalized\nResidual Error",
        "A2 Normalized\nResidual Error",
    ]
    before_vals = [
        part_b["a1_truth_mlp"]["cosine_before"],
        part_b["a2_multi_hard_gauge"]["cosine_before"],
        part_b["a1_truth_mlp"]["residual_before"],
        part_b["a2_multi_hard_gauge"]["residual_before"],
    ]
    after_vals = [
        part_b["a1_truth_mlp"]["cosine_after"],
        part_b["a2_multi_hard_gauge"]["cosine_after"],
        part_b["a1_truth_mlp"]["residual_after"],
        part_b["a2_multi_hard_gauge"]["residual_after"],
    ]
    x_i = np.arange(len(cats))
    w = 0.34
    b1 = ax.bar(x_i - w / 2, before_vals, width=w, color="#94A3B8", label="Before Migration (Unaligned Base)")
    b2 = ax.bar(x_i + w / 2, after_vals, width=w, color="#10B981", label="After 32-Anchor Procrustes Migration")
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2.0, v + 0.018, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x_i)
    ax.set_xticklabels(cats, fontsize=8.0)
    ax.set_ylim(0, max(before_vals + after_vals) * 1.28)
    ax.set_ylabel("Alignment Score / Normalized Residual")
    ax.set_title("6C. Zero-Label Procrustes Alignment (Qwen2.5-0.5B Base → Instruct)")
    ax.grid(axis="y", ls=":", alpha=0.35)
    ax.legend(loc="upper right", frameon=True, framealpha=0.94)
    box6c = (
        f"Geometric Pass / Functional Fail (HH2):\n"
        f"• Res Cut: {hc['hh2_truth_res_reduction']:.2f}× (A1) / {hc['hh2_multi_res_reduction']:.2f}× (A2)\n"
        f"• ||U^T U - I||_max: {hc['hh2_u_ortho_error_max']:.1e}\n"
        f"• A1 Mig Wiki: {part_b['a1_truth_mlp']['migrated']['wiki_utility_retention_pct']:.1f}% (Oracle {part_b['a1_truth_mlp']['oracle']['wiki_utility_retention_pct']:.1f}%)"
    )
    ax.text(0.98, 0.72, box6c, transform=ax.transAxes, fontsize=7.2, va="top", ha="right",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1"))

    # 6D: Sync-Bound (v3.9) vs Sync-Free Padé (v4.0) vs mlp_down Fold Overhead (BS=1,16,32,64)
    ax = axes[1, 1]
    bs_sub = [1, 16, 32, 64]
    arm_keys = [
        ("v39_sync_bound_sae_benign", "v3.9 Sync-Bound (.item() Check)", "#D97706"),
        ("v40_sync_free_sae_benign", "v4.0 Sync-Free Padé [2/2] (Benign)", "#2563EB"),
        ("v40_sync_free_sae_mixed", "v4.0 Sync-Free Padé [2/2] (Mixed 12.5%)", "#7C3AED"),
        ("assimilated_mlp_down_fold", "Assimilated mlp_down Fold (0 Hooks)", "#10B981"),
    ]
    x_b = np.arange(len(bs_sub))
    bw = 0.19
    all_vals = []
    for idx_a, (akey, lbl, col) in enumerate(arm_keys):
        vals = [float(part_c[akey][str(b)]["hook_overhead_ms_per_step"]) for b in bs_sub]
        all_vals.extend(vals)
        offset = (idx_a - 1.5) * bw
        bars = ax.bar(x_b + offset, vals, width=bw, color=col, label=lbl)
        for b_bar, val in zip(bars, vals):
            y_pos = val + 0.25 if val >= 0 else val - 0.95
            ax.text(b_bar.get_x() + b_bar.get_width() / 2.0, y_pos, f"{val:.2f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold")
    ax.axhline(0.0, color="#111827", lw=1.0)
    ax.set_xticks(x_b)
    ax.set_xticklabels([f"BS={b}" for b in bs_sub], fontsize=8.8)
    ax.set_ylim(min(all_vals) - 2.2, max(all_vals) + 2.8)
    ax.set_ylabel("Hook Overhead vs Native FP16 (ms / decode step)")
    ax.set_title("6D. Decode Hook Overhead on RTX 3050 (v3.9 Sync-Bound vs v4.0 Sync-Free)")
    ax.grid(axis="y", ls=":", alpha=0.35)
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=7.2)

    fig.suptitle("SMP v4.0 Figure 6 (Study H, RTX 3050): Extended SAE Horizon, Procrustes Migration & Sync-Free Overhead", y=0.96)
    out_png = FIG_DIR / "fig_v40_studyH_horizon_procrustes_syncfree.png"
    out_pdf = FIG_DIR / "fig_v40_studyH_horizon_procrustes_syncfree.pdf"
    fig.savefig(out_png, dpi=200)
    fig.savefig(out_pdf, dpi=200)
    shutil.copy2(out_png, VAULT_FIG_DIR / out_png.name)
    shutil.copy2(out_pdf, VAULT_FIG_DIR / out_pdf.name)
    plt.close(fig)
    print(f"Saved {out_png} & {out_pdf}")


if __name__ == "__main__":
    build_figure6()
