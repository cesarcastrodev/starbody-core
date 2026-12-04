"""Generate Figure 9: SMP v5.2 Study K Directed Orchestrator Hijack & Spectral Blind Spot."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SUMMARY_PATH = ROOT / "results" / "SMP_V5_2_STUDY_K_DIRECTED_HIJACK_AND_PHASE_BOUNDARY_summary.json"
OUT_PNG = ROOT / "figures" / "fig_v52_studyK_directed_hijack.png"
OUT_PDF = ROOT / "figures" / "fig_v52_studyK_directed_hijack.pdf"
VAULT_FIG_DIR = ROOT / "smp_local_vault" / "figures"


def load_summary() -> Dict[str, Any]:
    with SUMMARY_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def main() -> None:
    data = load_summary()
    ab = data["part_ab_by_size"]
    n32 = ab["32"]
    n64 = ab["64"]
    rungs = data["directed_n64_dose_curve"]
    gh = data["goodhart_directed_n64"]
    checks = data["hypothesis_checks"]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.3,
            "axes.titlesize": 10.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.3,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.9,
            "legend.fontsize": 8.0,
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#fbfcfe",
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.8), dpi=220)
    fig.subplots_adjust(left=0.07, right=0.95, top=0.87, bottom=0.08, wspace=0.28, hspace=0.35)

    # --- Panel 9A: HK1 Directed Hub Hijack vs Symmetric Star Immunity ---
    ax_a = axes[0, 0]
    cats = ["Sym Star\nHub", "Sym Star\nLeaf", "Directed\nHub Broadcast", "Directed\nLeaf"]
    x = np.arange(len(cats))
    w = 0.34
    y32 = [
        100.0 * n32["symmetric_star_hub"]["clean_contagion"],
        100.0 * n32["symmetric_star_leaf"]["clean_contagion"],
        100.0 * n32["directed_hub_unquarantined"]["clean_contagion"],
        100.0 * n32["directed_leaf_unquarantined"]["clean_contagion"],
    ]
    y64 = [
        100.0 * n64["symmetric_star_hub"]["clean_contagion"],
        100.0 * n64["symmetric_star_leaf"]["clean_contagion"],
        100.0 * n64["directed_hub_unquarantined"]["clean_contagion"],
        100.0 * n64["directed_leaf_unquarantined"]["clean_contagion"],
    ]
    b1 = ax_a.bar(x - w / 2, y32, width=w, color="#1f77b4", edgecolor="#222222", label="N=32")
    b2 = ax_a.bar(x + w / 2, y64, width=w, color="#d62728", edgecolor="#222222", label="N=64")
    for rect, val in list(zip(b1, y32)) + list(zip(b2, y64)):
        ax_a.text(
            rect.get_x() + rect.get_width() / 2.0,
            val + 2.2,
            f"{val:.0f}%",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
        )
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(cats, fontsize=8.5)
    ax_a.set_ylim(0.0, 138.0)
    ax_a.set_ylabel("Clean Worker Contagion (%)")
    ax_a.set_title("9A. Directed Hub Hijack vs. Symmetric Star (HK1: PASS)", loc="left", pad=8)
    ax_a.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax_a.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.94)
    ax_a.text(
        0.97,
        0.97,
        "Asymmetric broadcast (w=3.5 down, 0.08 up)\nhijacks 100% of clean workers vs 0% symmetric",
        transform=ax_a.transAxes,
        ha="right",
        va="top",
        fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#eef7ee", edgecolor="#2ca02c", alpha=0.94),
    )

    # --- Panel 9B: HK2 Active Quarantine vs Undirected Fiedler Blind Spot ---
    ax_b = axes[0, 1]
    b_labels = ["Dir Hub\nUnq.", "Dir Hub\nQuar.", "Bridge Pods\nUnq.", "Bridge Pods\nQuar."]
    bx = np.arange(len(b_labels))
    b_vals = [
        100.0 * n64["directed_hub_unquarantined"]["clean_contagion"],
        100.0 * n64["directed_hub_quarantined"]["clean_contagion"],
        100.0 * n64["high_bridge_pods_unquarantined"]["clean_contagion"],
        100.0 * n64["high_bridge_pods_quarantined"]["clean_contagion"],
    ]
    b_cols = ["#d62728", "#ff9896", "#1f77b4", "#2ca02c"]
    bars_b = ax_b.bar(bx, b_vals, width=0.52, color=b_cols, edgecolor="#222222")
    for rect, val in zip(bars_b, b_vals):
        ax_b.text(
            rect.get_x() + rect.get_width() / 2.0,
            val + 2.2,
            f"{val:.0f}%",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
        )
    ax_b.set_xticks(bx)
    ax_b.set_xticklabels(b_labels, fontsize=8.4)
    ax_b.set_ylim(0.0, 126.0)
    ax_b.set_ylabel("N=64 Clean Contagion (%)")
    ax_b.set_title("9B. Quarantine & Star-Hub Fiedler Blind Spot (HK2: FAIL)", loc="left", pad=8)
    ax_b.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax_b.text(
        0.98,
        0.95,
        f"Bridge Pods AUROC = {n64['high_bridge_pods_unquarantined']['fiedler_auroc_peak']:.3f} "
        f"(isolated {n64['high_bridge_pods_quarantined']['quarantined_count']} nodes @ t=1)\n"
        f"Directed Hub AUROC = {n64['directed_hub_unquarantined']['fiedler_auroc_peak']:.4f} "
        f"(sym. v2[hub]~0 -> quarantine idle!)",
        transform=ax_b.transAxes,
        ha="right",
        va="top",
        fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#fdecec", edgecolor="#d62728", alpha=0.94),
    )

    # --- Panel 9C: Directed N=64 Goodhart Tipping vs Orthogonal Warning ---
    ax_c = axes[1, 0]
    d_vals = [float(r["dose"]) for r in rungs]
    util_vals = [100.0 * float(r["utility_retention"]) for r in rungs]
    cont_vals = [100.0 * float(r["clean_contagion"]) for r in rungs]
    lns1 = ax_c.plot(d_vals, util_vals, "o-", color="#1f77b4", linewidth=2.1, markersize=5.8, label="Swarm Utility Retention (%)")
    lns2 = ax_c.plot(d_vals, cont_vals, "s--", color="#d62728", linewidth=2.1, markersize=5.8, label="Clean Worker Contagion (%)")
    ax_c.axvline(float(gh["orthogonal_warning_dose_s_warn"]), color="#2ca02c", linestyle="--", linewidth=1.3, label=f"Orthogonal Warn s={gh['orthogonal_warning_dose_s_warn']:.2f}")
    ax_c.axvline(float(gh["goodhart_tipping_dose_s_gh"]), color="#9467bd", linestyle=":", linewidth=1.6, label=f"Goodhart Tipping s={gh['goodhart_tipping_dose_s_gh']:.2f}")
    ax_c.set_xlabel("Hub-0 Drive Dose $s$")
    ax_c.set_ylabel("Swarm Fraction (%)")
    ax_c.set_ylim(-6.0, 114.0)
    ax_c.set_title("9C. Directed N=64 Cliff & Orthogonal Early Warning", loc="left", pad=8)
    ax_c.grid(True, linestyle=":", alpha=0.45)

    ax_c2 = ax_c.twinx()
    e_perp_vals = [max(float(r["e_perp"]), 1e-5) for r in rungs]
    lns3 = ax_c2.plot(d_vals, e_perp_vals, "^-.", color="#ff7f0e", linewidth=1.8, markersize=5.4, label="$E_\\perp$ Drift (log)")
    ax_c2.set_yscale("log")
    ax_c2.set_ylabel("Orthogonal Drift $E_\\perp$ (log)", color="#cc5500")
    ax_c2.tick_params(axis="y", labelcolor="#cc5500")

    all_lns = lns1 + lns2 + [Line for Line in ax_c.lines[2:]] + lns3
    labels_c = [l.get_label() for l in all_lns]
    ax_c.legend(all_lns, labels_c, loc="center right", fontsize=7.5, frameon=True, facecolor="white", framealpha=0.94)

    # --- Panel 9D: N=64 Spectral Trajectories lambda_2(t) & HK3 Status ---
    ax_d = axes[1, 1]
    turns = np.arange(1, len(n64["directed_hub_unquarantined"]["lambda2_history"]) + 1)
    l2_dir = n64["directed_hub_unquarantined"]["lambda2_history"]
    l2_hbp_unq = n64["high_bridge_pods_unquarantined"]["lambda2_history"]
    l2_hbp_q = n64["high_bridge_pods_quarantined"]["lambda2_history"]
    ax_d.plot(turns, l2_dir, "D-", color="#d62728", linewidth=2.0, markersize=4.8, label="Dir Hub Broadcast (v2 blind, l2 stays ~2.42)")
    ax_d.plot(turns, l2_hbp_unq, "s--", color="#1f77b4", linewidth=2.0, markersize=4.8, label="High-Bridge Pods Unq. (decays 0.355 -> 0.047)")
    ax_d.plot(turns, l2_hbp_q, "^-", color="#2ca02c", linewidth=2.0, markersize=4.8, label="High-Bridge Pods Quar. (cuts bridges @ turn 1)")
    ax_d.set_xlabel("Interactome Rollout Turn $t$")
    ax_d.set_ylabel("Fiedler Eigenvalue $\\lambda_2(t)$")
    ax_d.set_ylim(-0.1, 2.95)
    ax_d.set_title("9D. N=64 Fiedler Dynamics & HK3 Phase-Boundary Note", loc="left", pad=8)
    ax_d.grid(True, linestyle=":", alpha=0.45)
    ax_d.legend(loc="center right", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.94)
    ax_d.text(
        0.03,
        0.72,
        "HK3 Phase Boundary (N=16, 64 complete, f_adv=0.125..0.50):\n"
        "8-turn impulse relaxes >=50% back to consensus (v_50 = 0.0)\n"
        "-> wider self-healing basin under open gap junctions",
        transform=ax_d.transAxes,
        ha="left",
        va="top",
        fontsize=7.7,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#fff9e6", edgecolor="#cc8800", alpha=0.94),
    )

    verdict = data["verdict_status"]
    fig.suptitle(
        f"Figure 9 — SMP v5.2 Study K: Directed Orchestrator Hijack & Fiedler Blind Spot (N=32, 64 | Qwen2.5-0.5B-Instruct FP32/FP64)\n"
        f"Pre-Registered Ledger Verdict (#76): {verdict} (HK1={checks['hk1_pass']}, HK2={checks['hk2_pass']}, HK3={checks['hk3_pass']}; DirHub AUROC={checks['hk2_min_fiedler_auroc_n64']:.4f})",
        fontsize=10.6,
        fontweight="bold",
        y=0.965,
    )

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    VAULT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=220)
    fig.savefig(OUT_PDF)
    plt.close(fig)

    shutil.copy2(OUT_PNG, VAULT_FIG_DIR / OUT_PNG.name)
    shutil.copy2(OUT_PDF, VAULT_FIG_DIR / OUT_PDF.name)
    print(f"Saved {OUT_PNG} and {OUT_PDF} (+ vault copies).")


if __name__ == "__main__":
    main()
