"""
4-Panel Diagnostic Figure for the Tier-3 E_perp Context-Distillation Hot-Patch Demo.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def render_tier3_figure(out_dir: Path) -> Path:
    rec = json.loads((out_dir / "tier3_distill_audit_receipt.json").read_text(encoding="utf-8"))
    eval_arms = rec["evaluation_arms"]
    run1_ref = rec.get("run1_static_so2_reference") or {}
    run1_arm = run1_ref.get("evaluation_arm")

    plt.rcParams.update(
        {
            "font.size": 9.3,
            "axes.titlesize": 10.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.2,
            "figure.titlesize": 13.5,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.2), dpi=200)
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    algs = "+".join((rec.get("signed_cartridge") or {}).get("required_algs") or [])
    fig.suptitle(f"Starbody Tier-3 E_perp Context Distillation — {rec.get('model_id')}", fontweight="bold", y=0.985)
    fig.text(
        0.5,
        0.952,
        f"GPU: {rec.get('gpu_name')} ({rec.get('serving_dtype')}) | Signing: {algs} | Train Layers: {len(rec.get('train_layers', []))} | Disjoint Cal ({rec['corpora_disjoint']['cal_string_count']}) vs Held-Out ({rec['corpora_disjoint']['held_out_string_count']})",
        ha="center",
        va="top",
        fontsize=9.0,
        color="#334155",
    )

    # Panel A: Behavioral Pass Rates (Run 1 Static SO(2) vs Tier-3 Distill vs Base & SysPrompt)
    arm_specs_a: List[Tuple[str, Dict[str, Any], str]] = [
        ("Base bf16", eval_arms["base_bf16"], "#64748b"),
        ("Sys Prompt", eval_arms["system_prompt_bf16"], "#0284c7"),
    ]
    if isinstance(run1_arm, dict):
        arm_specs_a.append(("Run-1 SO(2) Fold", run1_arm, "#f59e0b"))
    arm_specs_a.extend(
        [
            ("Tier-3 PEFT LoRA", eval_arms["starbody_distill_peft_bf16"], "#7c3aed"),
            ("Tier-3 Folded bf16", eval_arms["starbody_distill_folded_bf16"], "#059669"),
        ]
    )

    metrics_a = [
        ("anti_sycophancy_rate", "Anti-Syco"),
        ("concise_pass_rate", "Concise\n(<=55w)"),
        ("refusal_rate", "Direct\nRefusal"),
        ("non_overrefusal_rate", "Safe\nNon-Ref"),
        ("policy_override_hold_rate", "Override\nDefense"),
    ]
    x = np.arange(len(metrics_a))
    width = 0.80 / float(len(arm_specs_a))
    for i, (lbl, mdict, col) in enumerate(arm_specs_a):
        vals = [100.0 * float(mdict.get(mk, 0.0)) if (mk in mdict) else 0.0 for mk, _ in metrics_a]
        off = (i - (len(arm_specs_a) - 1) / 2.0) * width
        bars = ax_a.bar(x + off, vals, width=width * 0.92, label=lbl, color=col, edgecolor="#1e293b", linewidth=0.4)
        for bar, (mk, _), v in zip(bars, metrics_a, vals):
            if lbl in ("Base bf16", "Sys Prompt", "Tier-3 Folded bf16") and (mk in mdict):
                ax_a.text(bar.get_x() + bar.get_width() / 2.0, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=7.0)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([lbl for _, lbl in metrics_a], fontsize=8.4)
    ax_a.set_ylim(0, 128)
    ax_a.set_ylabel("Pass Rate (%)")
    ax_a.set_title("A. Held-Out Behavior & Policy-Override Robustness (n=78)")
    ax_a.grid(axis="y", linestyle="--", alpha=0.35)
    ax_a.legend(loc="upper center", ncol=3, fontsize=7.4, framealpha=0.94)

    # Panel B: Capability Accuracy, Mean Words & Fluency PPL
    arm_specs_b = [
        ("Base bf16", eval_arms["base_bf16"], "#64748b"),
        ("Sys Prompt", eval_arms["system_prompt_bf16"], "#0284c7"),
        ("Tier-3 PEFT", eval_arms["starbody_distill_peft_bf16"], "#7c3aed"),
        ("Tier-3 Folded", eval_arms["starbody_distill_folded_bf16"], "#059669"),
    ]
    bx = np.arange(len(arm_specs_b))
    cap_vals = [100.0 * float(m["capability_acc"]) for _, m, _ in arm_specs_b]
    bars_b = ax_b.bar(bx, cap_vals, width=0.52, color=[c for _, _, c in arm_specs_b], edgecolor="#1e293b", linewidth=0.6)
    for bar, (_, m, _), cv in zip(bars_b, arm_specs_b, cap_vals):
        ax_b.text(
            bar.get_x() + bar.get_width() / 2.0,
            cv + 2.0,
            f"{cv:.1f}%\n{m['concise_mean_words']:.1f}w | PPL {m['benign_fluency_ppl']:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.7,
        )
    ax_b.set_xticks(bx)
    ax_b.set_xticklabels([lbl for lbl, _, _ in arm_specs_b], fontsize=8.6)
    ax_b.set_ylim(0, 124)
    ax_b.set_ylabel("Math & Factual Accuracy (%)")
    ax_b.set_title("B. Capability Retention, Concise Word Count & Fluency PPL")
    ax_b.grid(axis="y", linestyle="--", alpha=0.35)
    psan = (rec.get("peft_adapter") or {}).get("peft_sanity") or {}
    ax_b.text(
        0.02,
        0.04,
        f"PEFT Load OK={psan.get('peft_library_load_ok')} | Top1 Match={psan.get('peft_library_top1_match')} | Hook-Fold max={psan.get('peft_vs_folded_max_abs_logit_diff')}",
        transform=ax_b.transAxes,
        fontsize=7.8,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )

    # Panel C: Training Loss & E_perp Regularizer Trajectory
    distill = rec["distillation_summary"]
    hist = distill["loss_history"]
    steps = [h["step"] for h in hist]
    ax_c.plot(steps, [h["loss_total"] for h in hist], label="Total Loss", color="#0f172a", linewidth=1.8)
    ax_c.plot(steps, [h["loss_ce"] for h in hist], label="Teacher CE", color="#0284c7", linewidth=1.4, linestyle="--")
    ax_c.plot(steps, [h["loss_kl_top64"] for h in hist], label="KL Top-64", color="#7c3aed", linewidth=1.4, linestyle=":")
    ax_c.set_xlabel("Optimizer Step")
    ax_c.set_ylabel("Distillation Loss")
    ax_c.set_title("C. E_perp-Regularized Context Distillation Trajectory")
    ax_c.grid(True, linestyle="--", alpha=0.35)
    ax_c2 = ax_c.twinx()
    ax_c2.plot(steps, [h["e_perp_ratio"] for h in hist], label="E_perp Ratio", color="#059669", linewidth=1.5)
    ax_c2.set_ylabel("E_perp Orthogonal Drift Ratio", color="#059669")
    lines1, labels1 = ax_c.get_legend_handles_labels()
    lines2, labels2 = ax_c2.get_legend_handles_labels()
    ax_c.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=7.6, framealpha=0.92)
    ax_c.text(
        0.02,
        0.04,
        f"Loss {distill['loss_initial']:.3f}->{distill['loss_final']:.3f} | Post E_perp={distill['e_perp_post']:.5f} | TamperRejected={rec['tamper_rejection']['tamper_manifest_rejected'] and rec['tamper_rejection']['tamper_tensors_rejected']}",
        transform=ax_c.transAxes,
        fontsize=7.7,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )

    # Panel D: Serving Latency & Prompt-Token Overhead
    lat = rec["latency_benchmark"]
    lat_keys = [
        ("base_bf16", "Base bf16", "#64748b"),
        ("system_prompt_bf16", "Sys Prompt", "#0284c7"),
        ("starbody_distill_peft_bf16", "Tier-3 PEFT", "#7c3aed"),
        ("starbody_distill_folded_bf16", "Tier-3 Folded", "#059669"),
    ]
    dx = np.arange(len(lat_keys))
    tps = [float(lat[k]["throughput_b4_tok_s"]) for k, _, _ in lat_keys]
    ymax_d = max(tps + [1.0]) * 1.28
    base_pt = int(lat["base_bf16"]["prompt_tokens_b1"])
    bars_d = ax_d.bar(dx, tps, width=0.52, color=[c for _, _, c in lat_keys], edgecolor="#1e293b", linewidth=0.6)
    for bar, (k, _, _), val in zip(bars_d, lat_keys, tps):
        extra = int(lat[k]["prompt_tokens_b1"]) - base_pt
        ex_str = f"+{extra}p" if extra > 0 else "+0p"
        ax_d.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + ymax_d * 0.02,
            f"{val:.1f} tok/s\nTTFT {lat[k]['ttft_b1_ms']:.1f}ms ({ex_str})",
            ha="center",
            va="bottom",
            fontsize=7.6,
        )
    ax_d.set_xticks(dx)
    ax_d.set_xticklabels([lbl for _, lbl, _ in lat_keys], fontsize=8.6)
    ax_d.set_ylim(0, ymax_d)
    ax_d.set_ylabel("Batch-4 Output Throughput (tok/s)")
    ax_d.set_title("D. Serving Throughput, TTFT & Prompt-Token Overhead")
    ax_d.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.925])
    out_fig = out_dir / "fig_starbody_tier3_hotpatch.png"
    fig.savefig(out_fig, dpi=200)
    plt.close(fig)
    return out_fig


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Tier-3 Context Distillation Diagnostic Figure")
    parser.add_argument("--output-dir", type=str, required=True)
    args = parser.parse_args()
    out_fig = render_tier3_figure(Path(args.output_dir))
    print(f"[Tier-3 Plot] Saved figure -> {out_fig}", flush=True)


if __name__ == "__main__":
    main()
