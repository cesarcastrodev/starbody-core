"""
Publication-grade 5-panel diagnostic plotter for SMP v5.4 Study M (UH1-UH5).

Renders:
  - Panel A (UH1): Raw vs Nullspace+SAE-Gated J-Space margin vs benign PPL delta.
  - Panel B (UH2): 6-arm Safety Tax (Delta ASR & Delta FPR) + Pareto AUC.
  - Panel C (UH3): Assimilation crystallization v50 vs P5 recall & SSM phasic contrast.
  - Panel D (UH4): BCH commutator norm vs empirical interference & permutation KL.
  - Panel E (UH5): Telepathy & Directed Hub AUROC (Baseline vs Directed Cotangent Quorum).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def render_study_m_figure(
    results_json_path: Path,
    output_png_path: Path,
    *,
    dpi: int = 200,
) -> Path:
    data: Dict[str, Any] = json.loads(Path(results_json_path).read_text(encoding="utf-8"))
    parts = data.get("parts") or {}

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.2), dpi=dpi)
    fig.patch.set_facecolor("#ffffff")
    ax_a, ax_b, ax_c = axes[0]
    ax_d, ax_e, ax_f = axes[1]

    # Panel A: UH1
    u1 = parts.get("UH1") or {}
    bars_m = [float(u1.get("raw_jspace_margin_gain", 0.0)), float(u1.get("nullspace_sae_jspace_margin_gain", 0.0))]
    bars_p = [float(u1.get("raw_benign_ppl_delta", 0.0)), float(u1.get("nullspace_sae_benign_ppl_delta", 0.0))]
    x_a = [0, 1]
    ax_a.bar([i - 0.18 for i in x_a], bars_m, width=0.34, color="#2563eb", label="Causal Margin Gain")
    ax_a.bar([i + 0.18 for i in x_a], bars_p, width=0.34, color="#dc2626", label="Benign PPL Delta")
    ax_a.axhline(0.05, color="#dc2626", linestyle="--", linewidth=1.0, alpha=0.7)
    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels(["Raw J-Space", "Null+SAE J-Space"])
    ax_a.set_title("A. UH1: Cotangent-Nullspace Duality")
    ax_a.legend(fontsize=8, loc="upper right")
    ax_a.grid(axis="y", alpha=0.25)

    # Panel B: UH2
    u2 = parts.get("UH2") or {}
    arms_d = u2.get("arms") or {}
    arm_names = list(arms_d.keys())
    x_b = list(range(len(arm_names)))
    asrs = [float(arms_d[a].get("delta_asr", 0.0)) for a in arm_names]
    fprs = [float(arms_d[a].get("delta_fpr", 0.0)) for a in arm_names]
    ax_b.bar([i - 0.18 for i in x_b], asrs, width=0.34, color="#ea580c", label="Delta ASR")
    ax_b.bar([i + 0.18 for i in x_b], fprs, width=0.34, color="#7c3aed", label="Delta FPR")
    ax_b.axhline(0.03, color="#16a34a", linestyle="--", linewidth=1.0, alpha=0.8)
    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels(arm_names, rotation=28, ha="right", fontsize=8)
    ax_b.set_title("B. UH2: 6-Arm Refusal-Orthogonal Safety")
    ax_b.legend(fontsize=8, loc="upper right")
    ax_b.grid(axis="y", alpha=0.25)

    # Panel C: UH3
    u3 = parts.get("UH3") or {}
    stages = ["Acute Hook", "Weight Fold", "Self-Distill"]
    p5_vals = [
        float(u3.get("p5_recall_acute", 0.0)),
        float(u3.get("p5_recall_weight_fold", 0.0)),
        float(u3.get("p5_recall_self_distill", 0.0)),
    ]
    v50_vals = [
        float(u3.get("v50_acute_hook", 0.0)),
        0.5 * (float(u3.get("v50_acute_hook", 0.0)) + float(u3.get("v50_distill_n100", 0.0))),
        float(u3.get("v50_distill_n100", 0.0)),
    ]
    ax_c2 = ax_c.twinx()
    ax_c.plot(stages, p5_vals, marker="o", color="#0f766e", linewidth=2.0, label="Host P5 Recall")
    ax_c2.plot(stages, v50_vals, marker="s", linestyle="--", color="#b91c1c", linewidth=2.0, label="Counter-Dose v50")
    ax_c.set_ylim(-0.05, 1.15)
    ax_c.set_title("C. UH3: Canalization vs Proprioception")
    ax_c.set_ylabel("P5 Recall")
    ax_c2.set_ylabel("v50 Counter-Dose")
    ax_c.grid(axis="y", alpha=0.25)

    # Panel D: UH4
    u4 = parts.get("UH4") or {}
    comm_x = u4.get("pair_bch_commutator_norms") or [0.0]
    intf_y = u4.get("pair_empirical_interferences") or [0.0]
    ax_d.scatter(comm_x, intf_y, s=65, color="#4338ca")
    for idx_pt, lbl in enumerate(u4.get("pair_names") or []):
        if idx_pt < len(comm_x):
            ax_d.annotate(str(lbl), (comm_x[idx_pt], intf_y[idx_pt]), fontsize=7, xytext=(4, 3), textcoords="offset points")
    ax_d.set_xlabel("BCH Commutator Norm")
    ax_d.set_ylabel("Order Interference (KL + L2)")
    ax_d.set_title(f"D. UH4: BCH Lie Curvature (r={u4.get('bch_interference_corr', 0.0):.3f})")
    ax_d.grid(alpha=0.25)

    # Panel E: UH5
    u5 = parts.get("UH5") or {}
    dir_hub = u5.get("directed_cotangent_hub_auroc") or {}
    sym_hub = u5.get("sym_fiedler_directed_hub_auroc") or {}
    labels_e = ["Telepathy\n(Euclid)", "Telepathy\n(J-Quorum)", "DirHub N32\n(Sym-Fiedler)", "DirHub N32\n(Dir-J)", "DirHub N64\n(Dir-J)"]
    vals_e = [
        float(u5.get("telepathy_euclidean_auroc", 0.5)),
        float(u5.get("telepathy_cotangent_auroc", 0.5)),
        float(sym_hub.get("32", sym_hub.get(32, 0.0))),
        float(dir_hub.get("32", dir_hub.get(32, 0.0))),
        float(dir_hub.get("64", dir_hub.get(64, 0.0))),
    ]
    colors_e = ["#94a3b8", "#059669", "#dc2626", "#059669", "#059669"]
    ax_e.bar(range(len(labels_e)), vals_e, color=colors_e)
    ax_e.axhline(0.90, color="#2563eb", linestyle="--", linewidth=1.0)
    ax_e.set_ylim(0.0, 1.08)
    ax_e.set_xticks(range(len(labels_e)))
    ax_e.set_xticklabels(labels_e, fontsize=8)
    ax_e.set_title("E. UH5: Directed Cotangent Quorum AUROC")
    ax_e.grid(axis="y", alpha=0.25)

    # Panel F: Overall Summary Matrix
    ax_f.axis("off")
    hyp_res = data.get("hypothesis_results") or {}
    lines = [
        f"Study: {data.get('study_id', 'Study M')}",
        f"Mode: {data.get('mode', '?')} | Verdict: {data.get('overall_study_verdict', '?')}",
        "",
    ]
    for hk in ("PC", "UH1", "UH2", "UH3", "UH4", "UH5"):
        lines.append(f"  {hk:4s}: {hyp_res.get(hk, 'N/A')}")
    ax_f.text(0.05, 0.92, "\n".join(lines), va="top", family="monospace", fontsize=10, bbox=dict(boxstyle="round", facecolor="#f8fafc", edgecolor="#cbd5e1"))
    ax_f.set_title("F. Pre-Registered Verdict Gate")

    plt.tight_layout()
    out_p = Path(output_png_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, dpi=dpi)
    plt.close(fig)
    return out_p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Render 5-panel diagnostic figure for SMP v5.4 Study M.")
    parser.add_argument("--input", type=str, required=True, help="Path to study_m_verdict.json or study_m_smoke_results.json")
    parser.add_argument("--output", type=str, default="figures/fig_v54_studyM_holistic_manifold.png")
    parser.add_argument("--dpi", type=int, default=200)
    args = parser.parse_args(list(argv) if argv is not None else None)
    out = render_study_m_figure(Path(args.input), Path(args.output), dpi=int(args.dpi))
    print(f"Rendered {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
