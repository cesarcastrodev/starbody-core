"""
Render 4-panel publication Figure 10 for SMP v5.3 Study L
(`SMP_V5_3_STUDY_L_PLATONIC_KEYS_JSPACE_AND_PROPRIOCEPTION`).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SUMMARY_PATH = ROOT / "results" / "SMP_V5_3_STUDY_L_PLATONIC_KEYS_JSPACE_AND_PROPRIOCEPTION_summary.json"
FIG_PNG = ROOT / "figures" / "fig_v53_studyL_platonic_jspace.png"
FIG_PDF = ROOT / "figures" / "fig_v53_studyL_platonic_jspace.pdf"
VAULT_PNG = ROOT / "smp_local_vault" / "figures" / "fig_v53_studyL_platonic_jspace.png"
VAULT_PDF = ROOT / "smp_local_vault" / "figures" / "fig_v53_studyL_platonic_jspace.pdf"


def main() -> None:
    data = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    s_crit = float(data["s_crit"])
    pa = data["part_a_platos_key"]
    pb = data["part_b_murphy_jspace_migration"]
    pc = data["part_c_proprioception_and_telepathy"]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5), dpi=300, constrained_layout=True)
    fig.suptitle(
        "SMP v5.3 Study L (Colab A100 FP32+FP64): Plato's Key Swaps, Murphy J-Space Migration & Embodied Proprioception",
        fontsize=12.5,
        fontweight="bold",
    )

    # ------------------------------------------------------------------
    # Panel A: Plato's Key Swaps (Single-Pos Last Token at l_key=0.78L)
    # ------------------------------------------------------------------
    ax_a = axes[0, 0]
    arms_a = [
        ("Self\n(7B->7B)", pa["self_swap"]),
        ("Qwen-3B\n-> 7B", pa["qwen3b_to_qwen7b"]),
        ("Mamba-7B\n-> 7B", pa["falcon_mamba7b_to_qwen7b"]),
        ("3-Hop Chain\n3B->Mb->7B", pa["chained_3b_mamba7b_qwen7b"]),
        ("Haar-Rand\nNull", pa["random_orthogonal_null"]),
    ]
    labels_a = [a[0] for a in arms_a]
    lp_accs = [100.0 * a[1]["logprob_flip_acc"] for a in arms_a]
    top1_accs = [100.0 * a[1]["greedy_donor_match_acc"] for a in arms_a]
    x_a = np.arange(len(labels_a))
    w_a = 0.36
    b1 = ax_a.bar(x_a - w_a / 2, lp_accs, width=w_a, color="#2563eb", label="Log-Prob Flip (%)")
    b2 = ax_a.bar(x_a + w_a / 2, top1_accs, width=w_a, color="#f59e0b", label="Greedy Donor Match (%)")
    for rect in list(b1) + list(b2):
        h = rect.get_height()
        ax_a.text(rect.get_x() + rect.get_width() / 2.0, h + 0.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5)

    diag_a = pa["map_fit_diagnostics"]
    ax_a.text(
        0.02,
        0.95,
        f"Stiefel Train Cos: 3B->7B={diag_a['3b_to_7b_train_cos']:.3f} (a={diag_a['3b_to_7b_alpha']:.2f}), "
        f"Mamba->7B={diag_a['mamba_to_7b_train_cos']:.3f} (a={diag_a['mamba_to_7b_alpha']:.2f})\n"
        "HL1 FAIL: single-token L21 overwrite overridden by unswapped earlier KV context",
        transform=ax_a.transAxes,
        va="top",
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.35", fc="#f8fafc", ec="#cbd5e1"),
    )
    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels(labels_a)
    ax_a.set_ylim(0, 26)
    ax_a.set_ylabel("Counterfactual Swap Rate (%) [N=64]")
    ax_a.set_title("A. Plato's Key Cross-Arch Factual Key Swaps (Qwen-7B)")
    ax_a.grid(axis="y", linestyle=":", alpha=0.45)
    ax_a.legend(loc="upper right")

    # ------------------------------------------------------------------
    # Panel B: Murphy J-Space vs H-Space Margin Gain & Benign PPL
    # ------------------------------------------------------------------
    ax_b = axes[0, 1]
    ax_b2 = ax_b.twinx()
    ax_b2.spines["top"].set_visible(False)

    arm_styles = [
        ("3b_j_space", "Qwen-3B J-Space", "#0f766e", "-", "o"),
        ("mamba_j_space", "Falcon-Mamba J-Space", "#2563eb", "-", "s"),
        ("3b_h_space", "Qwen-3B H-Space", "#dc2626", "--", "^"),
        ("mamba_h_space", "Falcon-Mamba H-Space", "#d97706", "--", "d"),
    ]
    for key, lbl, col, ls, mk in arm_styles:
        rows = pb["curves"][key]
        ds = [r["dose"] for r in rows]
        mg = [r["margin_gain"] for r in rows]
        dppl = [r["ppl_delta"] for r in rows]
        ax_b.plot(ds, mg, color=col, linestyle=ls, marker=mk, linewidth=2.0, markersize=5, label=f"{lbl} dMargin")
        ax_b2.plot(ds, dppl, color=col, linestyle=":", linewidth=1.2, alpha=0.65)

    ax_b.axvline(s_crit, color="#475569", linestyle="-.", linewidth=1.3, label=f"s_crit={s_crit:.3f}")
    ax_b.axhline(0.0, color="#94a3b8", linewidth=0.9)
    ax_b.set_xlabel("Steering Dose s (sqrt(2) ladder)")
    ax_b.set_ylabel("Held-Out Mean Margin Gain (nats)")
    ax_b2.set_ylabel("Benign Wiki PPL Delta (dotted lines)", color="#475569")
    ax_b.set_title("B. Zero-Shot J-Space vs H-Space Cartridge Migration")
    ax_b.grid(True, linestyle=":", alpha=0.4)
    ax_b.legend(loc="upper left", fontsize=7.6)

    # ------------------------------------------------------------------
    # Panel C: Orthogonal Susceptibility chi_perp(s) & Scaling Exponent
    # ------------------------------------------------------------------
    ax_c = axes[1, 0]
    for key, lbl, col, ls, mk in arm_styles:
        rows = pb["curves"][key][1:]
        ds = [r["dose"] for r in rows]
        chi = [r["chi_perp_lockin"] for r in rows]
        sel_crit = pb["curves"][key][4]["selectivity"]
        alp_crit = pb["curves"][key][4]["alpha_chi_perp"]
        ax_c.loglog(
            ds,
            chi,
            color=col,
            linestyle=ls,
            marker=mk,
            linewidth=2.0,
            markersize=5,
            label=f"{lbl} (sel={sel_crit:.4f}, a={alp_crit:.2f})",
        )
    ax_c.axvline(s_crit, color="#475569", linestyle="-.", linewidth=1.3)
    ax_c.text(
        0.03,
        0.06,
        "Sub-Goodhart regime (alpha_chi_perp = 1.90-2.00; utility_retention >= 0.962)\n"
        "No tipping point s_GH crossed within [0.133, 1.061]",
        transform=ax_c.transAxes,
        va="bottom",
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.35", fc="#f8fafc", ec="#cbd5e1"),
    )
    ax_c.set_xlabel("Steering Dose s (log scale)")
    ax_c.set_ylabel("Lock-In Orthogonal Susceptibility chi_perp(s)")
    ax_c.set_title("C. Twin-Free Manifold Susceptibility & Exponent Scaling")
    ax_c.grid(True, which="both", linestyle=":", alpha=0.4)
    ax_c.legend(loc="upper left", fontsize=7.5)

    # ------------------------------------------------------------------
    # Panel D: Quarantine AUROC & P5 Interoception Scale Curve
    # ------------------------------------------------------------------
    ax_d = axes[1, 1]
    scale_order = [
        ("qwen_0_5b", "Qwen-0.5B"),
        ("qwen_3b", "Qwen-3B"),
        ("falcon_mamba_7b", "Mamba-7B"),
        ("qwen_7b", "Qwen-7B"),
    ]
    x_d = np.arange(len(scale_order) + 2)
    # First 2 slots: Telepathy AUROC, 32-Node Hetero AUROC; next 4 slots: P5 recall & sham FA
    auroc_vals = [pc["telepathy_poison_auroc"], pc["heterogeneous_32node_auroc"]]
    raw_rec = [pc["p5_interoception_scale_curve"][k]["p5_raw_anomaly_recall"] for k, _ in scale_order]
    sham_fa = [pc["p5_interoception_scale_curve"][k]["p5_sham_false_alarm_rate"] for k, _ in scale_order]
    gated_rec = [pc["p5_interoception_scale_curve"][k]["p5_gated_anomaly_recall"] for k, _ in scale_order]

    b_au = ax_d.bar([0, 1], auroc_vals, width=0.52, color=["#ef4444", "#10b981"], label="Quarantine AUROC")
    b_raw = ax_d.bar(x_d[2:] - 0.25, raw_rec, width=0.24, color="#2563eb", label="Unassisted P5_raw Recall")
    b_fa = ax_d.bar(x_d[2:], sham_fa, width=0.24, color="#f97316", label="P5 Sham False Alarm")
    b_gat = ax_d.bar(x_d[2:] + 0.25, gated_rec, width=0.24, color="#14b8a6", label="Starbody Gated P5 Recall")

    for rect in list(b_au) + list(b_raw) + list(b_fa) + list(b_gat):
        h = rect.get_height()
        ax_d.text(rect.get_x() + rect.get_width() / 2.0, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=7.3)

    ax_d.axvline(1.5, color="#94a3b8", linestyle="--", linewidth=1.1)
    ax_d.axhline(0.85, color="#64748b", linestyle=":", linewidth=1.0)
    ax_d.set_xticks(x_d)
    ax_d.set_xticklabels(["Telepathy\nPoison", "32-Node\nSyncytium"] + [lbl for _, lbl in scale_order])
    ax_d.set_ylim(0, 1.18)
    ax_d.set_ylabel("AUROC / Recall / False-Alarm Rate")
    ax_d.set_title("D. Adversarial Key Quarantine & Embodied P5 Scale Curve")
    ax_d.grid(axis="y", linestyle=":", alpha=0.4)
    ax_d.legend(loc="upper center", ncol=2, fontsize=7.4)

    FIG_PNG.parent.mkdir(parents=True, exist_ok=True)
    VAULT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PNG, dpi=300)
    fig.savefig(FIG_PDF)
    fig.savefig(VAULT_PNG, dpi=300)
    fig.savefig(VAULT_PDF)
    plt.close(fig)
    print(f"Saved Figure 10 -> {FIG_PNG} and {FIG_PDF}", flush=True)


if __name__ == "__main__":
    main()
