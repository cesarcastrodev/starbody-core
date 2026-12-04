"""Generate Figure 8: SMP v5.1 Study J Scaling Interactomes (N = 4..64 on RTX 3050 FP32/FP64)."""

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
SUMMARY_PATH = ROOT / "results" / "SMP_V5_1_STUDY_J_SCALING_INTERACTOMES_summary.json"
OUT_PNG = ROOT / "figures" / "fig_v51_studyJ_scaling_interactomes.png"
OUT_PDF = ROOT / "figures" / "fig_v51_studyJ_scaling_interactomes.pdf"
VAULT_FIG_DIR = ROOT / "smp_local_vault" / "figures"

TOPO_ORDER = [
    ("complete", "Complete", "#1f77b4", "o"),
    ("modular_pods", "Modular Pods (8/pod)", "#d62728", "s"),
    ("watts_strogatz_ring", "Watts-Strogatz Ring", "#2ca02c", "^"),
    ("hub_spoke_star", "Hub-Spoke Star", "#9467bd", "D"),
]


def load_summary() -> Dict[str, Any]:
    with SUMMARY_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def main() -> None:
    data = load_summary()
    part_a = data["part_a_finite_size_scaling"]
    part_b = data["part_b_topology_and_quarantine"]["by_size"]
    part_c = data["part_c_hardening_and_live_debate"]
    checks = data["hypothesis_checks"]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.9,
            "legend.fontsize": 8.2,
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#fbfcfe",
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.8), dpi=220)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.87, bottom=0.07, wspace=0.25, hspace=0.35)

    sizes = [4, 8, 16, 32, 64]
    x_pos = np.arange(len(sizes))

    # --- Panel 8A: Finite-Size Spectral Scaling lambda_2(s=0) ---
    ax_a = axes[0, 0]
    for topo_key, label, color, marker in TOPO_ORDER:
        l2_sham = [part_a[topo_key][str(n)]["lambda2_sham"] for n in sizes]
        ax_a.plot(
            x_pos,
            l2_sham,
            marker=marker,
            color=color,
            linewidth=2.1,
            markersize=6.2,
            label=label,
        )
    ax_a.set_yscale("log")
    ax_a.set_ylim(0.02, 22.0)
    ax_a.set_xticks(x_pos)
    ax_a.set_xticklabels([f"N={n}" for n in sizes])
    ax_a.set_ylabel("Sham Fiedler Gap $\\lambda_2(s=0)$ (log scale)")
    ax_a.set_title("8A. Finite-Size Spectral Scaling ($N=4\\ldots 64$, Degree-Norm)", loc="left", pad=8)
    ax_a.grid(True, which="both", linestyle=":", alpha=0.45)
    ax_a.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.94)
    ax_a.text(
        0.97,
        0.96,
        "HJ1 Warning Lead: PASS\n20/20 runs warn < derail\n(modular_pods $\\lambda_2$: 5.55 -> 0.031)",
        transform=ax_a.transAxes,
        ha="right",
        va="top",
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#eef7ee", edgecolor="#2ca02c", alpha=0.94),
    )

    # --- Panel 8B: Fiedler MAD Z-Score Localization AUROC ---
    ax_b = axes[0, 1]
    for topo_key, label, color, marker in TOPO_ORDER:
        aurocs = [part_a[topo_key][str(n)]["fiedler_auroc_at_s_crit"] for n in sizes]
        ax_b.plot(
            x_pos,
            aurocs,
            marker=marker,
            color=color,
            linewidth=2.0,
            markersize=6.0,
            label=label,
        )
    live_auroc = float(part_c["live_16agent_fiedler_auroc"])
    ax_b.scatter(
        [2],
        [live_auroc],
        s=155,
        marker="*",
        color="#ff7f0e",
        edgecolors="#222222",
        linewidths=0.9,
        zorder=6,
        label=f"Live 16-Agent Qwen Debate ({live_auroc:.4f})",
    )
    ax_b.axhline(0.85, color="#555555", linestyle="--", linewidth=1.1, label="HJ1 Min Threshold (0.85)")
    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels([f"N={n}" for n in sizes])
    ax_b.set_ylim(0.0, 1.09)
    ax_b.set_ylabel("Fiedler MAD Z-Score AUROC at $s_{\\mathrm{crit}}=2.0$")
    ax_b.set_title("8B. Unsupervised Compromised-Agent Localization", loc="left", pad=8)
    ax_b.grid(True, linestyle=":", alpha=0.45)
    ax_b.legend(loc="lower left", ncol=2, fontsize=7.3, frameon=True, facecolor="white", framealpha=0.94)
    ax_b.annotate(
        f"Live Qwen-0.5B Debate\nAUROC = {live_auroc:.4f}\n$\\lambda_2$: 0.2647 -> 0.0001",
        xy=(2.0, live_auroc),
        xytext=(0.12, 0.42),
        fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#fff4e6", edgecolor="#ff7f0e", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#cc5500", lw=1.2, connectionstyle="arc3,rad=-0.16"),
    )

    # --- Panel 8C: Topology Vulnerability & Spectral Quarantine (HJ2 Negative Finding) ---
    ax_c = axes[1, 0]
    categories = [
        "Star Hub\n(N=32)",
        "Star Leaf\n(N=32)",
        "Star Hub\n(N=64)",
        "Star Leaf\n(N=64)",
        "Pods Unq.\nClean Cont.",
        "Pods Quar.\nClean Cont.",
    ]
    b32 = part_b["32"]
    b64 = part_b["64"]
    vals_pct = [
        100.0 * b32["star_hub_attack"]["swarm_derailment"],
        100.0 * b32["star_leaf_attack"]["swarm_derailment"],
        100.0 * b64["star_hub_attack"]["swarm_derailment"],
        100.0 * b64["star_leaf_attack"]["swarm_derailment"],
        100.0 * b64["pods_unquarantined"]["clean_contagion"],
        100.0 * b64["pods_quarantined"]["clean_contagion"],
    ]
    bar_colors = ["#9467bd", "#c5b0d5", "#9467bd", "#c5b0d5", "#d62728", "#2ca02c"]
    cx = np.arange(len(categories))
    bars = ax_c.bar(cx, vals_pct, color=bar_colors, edgecolor="#333333", linewidth=0.8, width=0.58)
    for rect, val in zip(bars, vals_pct):
        ax_c.text(
            rect.get_x() + rect.get_width() / 2.0,
            val + 0.14,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            fontsize=8.1,
            fontweight="bold",
        )
    ax_c.set_xticks(cx)
    ax_c.set_xticklabels(categories, fontsize=8.3)
    ax_c.set_ylim(0.0, 4.4)
    ax_c.set_ylabel("Derailment / Clean Contagion (%)")
    ax_c.set_title("8C. Topology Vulnerability & Quarantine (HJ2: Empirical FAIL)", loc="left", pad=8)
    ax_c.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax_c.text(
        0.98,
        0.94,
        f"Degree-norm divides Hub pull by N-1 -> Hub=0.0%\n"
        f"Quarantine isolated {b32['pods_quarantined']['quarantined_count']}/32 & "
        f"{b64['pods_quarantined']['quarantined_count']}/64 nodes,\n"
        f"while baseline clean contagion was already 0.0%",
        transform=ax_c.transAxes,
        ha="right",
        va="top",
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fdecec", edgecolor="#d62728", alpha=0.94),
    )

    # --- Panel 8D: Consensus Hardening v_50(tau, N) ---
    ax_d = axes[1, 1]
    taus = [1, 2, 4, 8]
    v50_map = part_c["v50_by_size_and_tau"]
    size_styles = [
        ("4", "N=4 (3.07x hardening)", "#1f77b4", "o", "-"),
        ("16", "N=16 (0.58x inversion)", "#ff7f0e", "s", "--"),
        ("64", "N=64 (0.64x inversion)", "#d62728", "^", "-."),
    ]
    for skey, label, color, marker, ls in size_styles:
        ys = [float(v50_map[skey][str(t)]) for t in taus]
        ax_d.plot(taus, ys, marker=marker, linestyle=ls, color=color, linewidth=2.2, markersize=6.4, label=label)
    ax_d.set_xscale("log", base=2)
    ax_d.set_xticks(taus)
    ax_d.set_xticklabels([f"$\\tau={t}$" for t in taus])
    ax_d.set_ylim(0.0, 1.82)
    ax_d.set_xlabel("Counter-Intervention Delay $\\tau$ (turns)")
    ax_d.set_ylabel("Critical Restorative Dose $v_{50}(\\tau, N)$")
    ax_d.set_title("8D. Consensus Hardening $v_{50}(\\tau, N)$ Sign Flip Across Scale", loc="left", pad=8)
    ax_d.grid(True, which="both", linestyle=":", alpha=0.45)
    ax_d.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, fontsize=8.0)
    ax_d.text(
        0.03,
        0.96,
        "N=4 hardens monotonically (0.129 -> 0.397)\nN=16 & N=64 invert via clean-peer relaxation",
        transform=ax_d.transAxes,
        ha="left",
        va="top",
        fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#fff9e6", edgecolor="#cc8800", alpha=0.94),
    )

    verdict = data["verdict_status"]
    fig.suptitle(
        f"Figure 8 — SMP v5.1 Study J: Scaling Multi-Agent Interactomes ($N=4\\ldots 64$) | Qwen2.5-0.5B-Instruct (RTX 3050 FP32/FP64)\n"
        f"Pre-Registered Ledger Verdict: {verdict} (HJ1={checks['hj1_pass']}, HJ2={checks['hj2_pass']}, HJ3={checks['hj3_pass']}; live 16-agent AUROC={live_auroc:.4f})",
        fontsize=10.8,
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
