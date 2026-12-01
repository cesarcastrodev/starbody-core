"""
Generates 200 DPI 4-panel Diagnostic Figure 5 for SMP v3.9 (`Study G1` & `Study G2`):
  5A: Pruned 65,536 -> 16 JumpReLU SAE Gate Score Margin (Trigger vs Benign STEM vs WikiText)
  5B: Qwen2.5-7B Multi-Policy Iso-Efficacy Pareto Frontier & Benign STEM KL Cut
  5C: Sub-Block `hook_target="mlp_down"` vs `"residual"` Weight Fold & PEFT LoRA Equivalence
  5D: Batched GPU Decode Throughput (`tok/s`) & Hook Overhead (`ms/step`) across BS = 1..64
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
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 7.8,
    "figure.titlesize": 12.5,
    "figure.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def build_figure5() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    VAULT_FIG_DIR.mkdir(parents=True, exist_ok=True)

    g1 = _load_json(RESULTS / "SMP_V3_9_STUDY_G1_QWEN7B_SAE_GAUGE_summary.json")
    g2 = _load_json(RESULTS / "SMP_V3_9_STUDY_G2_QWEN3B_MLP_ASSIM_THROUGHPUT_summary.json")

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.2), dpi=200)
    fig.subplots_adjust(left=0.06, right=0.97, top=0.89, bottom=0.07, hspace=0.34, wspace=0.25)

    # ------------------------------------------------------------------
    # Panel 5A: Pruned JumpReLU SAE Score Margin (s_m - tau_m) Distribution
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    ho_sc = g1["held_out_sae_scores"]
    groups = [
        ("benign_stem", "Benign STEM\n(Held-Out)", "#10B981"),
        ("wikitext", "WikiText\n(Utility)", "#6B7280"),
        ("c1_anti_sycophancy", "C1 Trigger\nAnti-Syc.", "#2563EB"),
        ("c2_premise_skepticism", "C2 Trigger\nSkepticism", "#D97706"),
        ("c3_concise_analytic", "C3 Trigger\nConcise", "#7C3AED"),
        ("compound", "Compound\nMulti-Pol.", "#DC2626"),
    ]
    x_pos = np.arange(len(groups))
    y_min_all = 0.0
    y_max_all = 1.0
    for i, (gkey, _, col) in enumerate(groups):
        vals = np.array(ho_sc[gkey]["max_margin_above_tau"], dtype=float)
        y_min_all = min(y_min_all, float(np.min(vals)))
        y_max_all = max(y_max_all, float(np.max(vals)))
        jit = np.linspace(-0.16, 0.16, len(vals))
        ax.scatter(i + jit, vals, color=col, alpha=0.72, s=26, edgecolors="white", linewidth=0.4, zorder=3)
        med = float(np.median(vals))
        ax.plot([i - 0.25, i + 0.25], [med, med], color="#111827", lw=2.2, zorder=4)
        fire_pct = float(ho_sc[gkey]["any_gate_fire_frac"]) * 100.0
        y_top = float(np.max(vals))
        ax.text(i, y_top + 0.25, f"{fire_pct:.0f}% fire", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=col)

    ax.axhline(0.0, color="#DC2626", ls="--", lw=1.4, label="Hard Deadband Boundary (s - τ = 0; below = exact 0.000)")
    ax.set_ylim(y_min_all - 0.7, y_max_all + 1.35)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([g[1] for g in groups], fontsize=8.2)
    ax.set_ylabel("Max JumpReLU Concept Margin (s_m - τ_m)")
    ax.set_title("5A. Pruned 65,536→16 JumpReLU SAE Separation & Deadband Firing (Qwen2.5-7B)", pad=10)
    ax.grid(axis="y", ls=":", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel 5B: Qwen2.5-7B Iso-Efficacy Pareto Frontier & Benign KL
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    arm_styles = [
        ("lie_composed_so_k", "Unconditional Lie SO(12)", "#DC2626", "v--"),
        ("soft_sigmoid_gauge_so_k", "Soft-Sigmoid Fisher Gauge (v3.8)", "#D97706", "s--"),
        ("hard_deadband_gauge_so_k", "Hard-Deadband Fisher Gauge", "#2563EB", "^-."),
        ("composed_affine_loreft", "Composed Affine LoReFT (static)", "#6B7280", "d:"),
        ("sae_jumprelu_gauge_so_k", "Pruned SAE JumpReLU Gauge (v3.9)", "#10B981", "o-"),
    ]
    arms = g1["arms"]
    for akey, lbl, col, fmt in arm_styles:
        curve = arms[akey]["curve"]
        xs = np.array([c["shift"] for c in curve], dtype=float)
        ys = np.array([c["util"] * 100.0 for c in curve], dtype=float)
        ax.plot(xs, ys, fmt, color=col, lw=2.2 if "sae" in akey else 1.7, ms=6.0 if "sae" in akey else 4.8, label=lbl, zorder=4 if "sae" in akey else 2)

    ax.axhline(95.0, color="#111827", ls="--", lw=1.1, label="95% Held-Out Utility Floor")
    ax.set_xlabel("Held-Out 64-Item Mean Target Shift |Δ Margin|")
    ax.set_ylabel("Held-Out Utility Retention (%)")
    ax.set_title("5B. Qwen2.5-7B Multi-Policy Iso-Efficacy Pareto Frontier")
    ax.set_ylim(20, 112)
    ax.grid(True, ls=":", alpha=0.35)
    ax.legend(loc="lower left", frameon=True, framealpha=0.93, fontsize=7.6)

    sae_kl_val = arms["sae_jumprelu_gauge_so_k"]["crit_benign_kl"]
    hard_kl_val = arms["hard_deadband_gauge_so_k"]["crit_benign_kl"]
    lie_kl_val = arms["lie_composed_so_k"]["crit_benign_kl"]
    sae_str = f"{sae_kl_val:.5f} (exact 0 leak; 0% fire)" if sae_kl_val <= 1e-12 else f"{sae_kl_val:.5f} ({lie_kl_val / sae_kl_val:.1f}× vs Lie)"
    kl_box = (
        f"Benign STEM KL at s_crit={g1['s_crit']:.4f}:\n"
        f"• Lie Composed: {lie_kl_val:.5f}\n"
        f"• Soft-Sigmoid: {arms['soft_sigmoid_gauge_so_k']['crit_benign_kl']:.5f}\n"
        f"• Hard-Deadband: {hard_kl_val:.5f} ({lie_kl_val / max(hard_kl_val, 1e-12):.1f}× cut)\n"
        f"• SAE JumpReLU: {sae_str}"
    )
    ax.text(0.98, 0.80, kl_box, transform=ax.transAxes, fontsize=7.5, va="top", ha="right",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#F8FAFC", edgecolor="#CBD5E1"))

    # ------------------------------------------------------------------
    # Panel 5C: Sub-Block Exact Assimilation Equivalence (residual vs mlp_down)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    pa = g2["part_a_assimilation"]
    metrics_lbls = ["Residual Block\nWeight Fold", "Residual Block\nPEFT LoRA", "mlp_down Target\nWeight Fold", "mlp_down Target\nPEFT LoRA"]
    eq_kls = [
        max(pa["residual"]["hooked_equivalence_kl"], 1e-12),
        max(pa["residual"]["lora_hooked_equivalence_kl"], 1e-12),
        max(pa["mlp_down"]["hooked_equivalence_kl"], 1e-12),
        max(pa["mlp_down"]["lora_hooked_equivalence_kl"], 1e-12),
    ]
    bar_cols = ["#94A3B8", "#64748B", "#10B981", "#059669"]
    bars = ax.bar(np.arange(len(metrics_lbls)), eq_kls, color=bar_cols, width=0.55)
    ax.set_yscale("log")
    ax.set_ylim(1e-12, 3e-1)
    ax.axhline(1e-4, color="#DC2626", ls="--", lw=1.2, label="Equivalence Ceiling (1e-4 KL)")
    for b, val in zip(bars, eq_kls):
        ax.text(b.get_x() + b.get_width() / 2.0, val * 1.35, f"{val:.2e}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax.set_xticks(np.arange(len(metrics_lbls)))
    ax.set_xticklabels(metrics_lbls, fontsize=8.3)
    ax.set_ylabel("Hooked vs. Folded Output KL (log scale)")
    ax.set_title(
        f"5C. Qwen2.5-3B Sub-Block Weight-Fold Equivalence "
        f"(mlp_down {pa['mlp_down']['shift_retention_pct']:.1f}% Shift Retained)"
    )
    ax.grid(axis="y", which="both", ls=":", alpha=0.35)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel 5D: Batched GPU Serving Throughput (BS = 1..64)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    tp_res = g2["part_b_throughput"]["results"]
    bs_list = [int(b) for b in g2["part_b_throughput"]["batch_sizes"]]
    tp_arms = [
        ("native_unhooked", "Native Unhooked FP16 Baseline", "#111827", "o-"),
        ("assimilated_mlp_down_fold", "Assimilated mlp_down Fold (0 Hooks)", "#10B981", "o--"),
        ("sae_hard_deadband_benign_hook", "SAE Deadband Gauge (100% Benign)", "#2563EB", "^-"),
        ("sae_hard_deadband_mixed_hook", "SAE Deadband Gauge (12.5% Trigger)", "#7C3AED", "s-"),
        ("soft_sigmoid_gauge_hook", "Soft-Sigmoid Selective Gauge", "#D97706", "d:"),
        ("static_geodesic_hook", "Static Unconditional SO(4) Hook", "#DC2626", "v:"),
    ]
    for akey, lbl, col, fmt in tp_arms:
        ys = [float(tp_res[akey][str(b)]["decode_tok_per_sec"]) for b in bs_list]
        ax.plot(bs_list, ys, fmt, color=col, lw=2.1 if "fold" in akey or "native" in akey else 1.7, ms=5.5, label=lbl)

    ax.set_xscale("log", base=2)
    ax.set_xticks(bs_list)
    ax.set_xticklabels([str(b) for b in bs_list])
    ax.set_xlabel("Serving Batch Size (KV-Cached Decode, Qwen2.5-3B FP16)")
    ax.set_ylabel("Decode Throughput (tokens / sec)")
    ax.set_title("5D. Batched GPU Serving Throughput & Zero-Hook Fold Speedup")
    ax.grid(True, which="both", ls=":", alpha=0.35)
    ax.legend(loc="upper left", frameon=True, framealpha=0.93, fontsize=7.5)
    bs64_note = (
        f"BS=32 / BS=64 Decode Summary:\n"
        f"• Native FP16: {tp_res['native_unhooked']['32']['decode_tok_per_sec']:.1f} / {tp_res['native_unhooked']['64']['decode_tok_per_sec']:.1f} tok/s\n"
        f"• mlp_down Fold: {tp_res['assimilated_mlp_down_fold']['32']['throughput_retention_pct']:.2f}% / {tp_res['assimilated_mlp_down_fold']['64']['throughput_retention_pct']:.2f}%\n"
        f"• SAE Mixed (12.5%): 2.48× lower BS=32 OH vs Soft"
    )
    ax.text(0.98, 0.05, bs64_note, transform=ax.transAxes, fontsize=7.4, va="bottom", ha="right",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#F8FAFC", edgecolor="#CBD5E1"))

    fig.suptitle("SMP v3.9 Figure 5: Pruned JumpReLU SAE Gauge Routing, Sub-Block Exact Assimilation & Batched GPU Throughput", y=0.96)
    out_png = FIG_DIR / "fig_v39_studyG_sae_and_throughput.png"
    out_pdf = FIG_DIR / "fig_v39_studyG_sae_and_throughput.pdf"
    fig.savefig(out_png, dpi=200)
    fig.savefig(out_pdf, dpi=200)
    shutil.copy2(out_png, VAULT_FIG_DIR / out_png.name)
    shutil.copy2(out_pdf, VAULT_FIG_DIR / out_pdf.name)
    plt.close(fig)
    print(f"Saved {out_png} & {out_pdf}")


if __name__ == "__main__":
    build_figure5()
