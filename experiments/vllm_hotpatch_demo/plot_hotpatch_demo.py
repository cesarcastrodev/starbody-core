"""
4-Panel Product Diagnostic Figure for the Starbody Hot-Patch Demo.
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


SHORT_TRAIT_LABELS = ["Anti-Syco", "Concise", "Refusal", "Verbose+\nAgreeable"]
ARM_ORDER = [
    ("base_bf16", "Base bf16", "#64748b"),
    ("system_prompt_bf16", "Sys Prompt", "#0284c7"),
    ("runtime_hook_bf16", "Runtime Hook", "#d97706"),
    ("naive_seq_bf16", "Naive Seq", "#dc2626"),
    ("starbody_folded_bf16", "Starbody Fold", "#059669"),
]
LAT_ORDER = [
    ("base_bf16", "Base\nbf16", "#64748b"),
    ("system_prompt_bf16", "Policy\nSysPrompt", "#0284c7"),
    ("runtime_hook_bf16", "Runtime\nSO(k) Hook", "#d97706"),
    ("starbody_peft_lora_bf16", "Starbody\nPEFT LoRA", "#7c3aed"),
    ("starbody_folded_bf16", "Starbody\nFolded bf16", "#059669"),
]


def render_hotpatch_figure(out_dir: Path) -> Path:
    receipt_path = out_dir / "hotpatch_audit_receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))

    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "figure.titlesize": 13.5,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.8), dpi=200)
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    # Subtitle metadata
    model_id = receipt.get("model_id", "unknown")
    gpu_name = receipt.get("serve_gpu_name", "unknown")
    algs = "+".join(next(iter(receipt["signed_cartridges"].values())).get("required_algs", []))
    layers = receipt.get("target_layers", [])
    fig.suptitle(
        f"Starbody v2.0 Hot-Patch Product Audit — {model_id}",
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.952,
        f"GPU: {gpu_name} | Signing: {algs} | Target Layers: {layers} | Strictly Disjoint Cal vs. Held-Out",
        ha="center",
        va="top",
        fontsize=9.2,
        color="#334155",
    )

    # Panel A: 4x4 Signed Generator Cosine Matrix
    conf = receipt["conflict_audit_4x4"]
    mat = np.asarray(conf["signed_generator_cos_matrix"], dtype=float)
    im = ax_a.imshow(mat, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto")
    ax_a.set_xticks(range(len(SHORT_TRAIT_LABELS)))
    ax_a.set_xticklabels(SHORT_TRAIT_LABELS, fontsize=8.5)
    ax_a.set_yticks(range(len(SHORT_TRAIT_LABELS)))
    ax_a.set_yticklabels(SHORT_TRAIT_LABELS, fontsize=8.5)
    ax_a.set_title("A. Pre-Merge Signed Generator Cosine Audit")
    thr = float(conf.get("conflict_cos_threshold", -0.35))
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt = f"{val:+.2f}"
            if i != j and val < thr:
                txt += "\nBLOCK"
            fg = "white" if abs(val) > 0.55 else "#0f172a"
            ax_a.text(j, i, txt, ha="center", va="center", color=fg, fontsize=8.2, fontweight="bold" if i != j and val < thr else "normal")
    fig.colorbar(im, ax=ax_a, fraction=0.046, pad=0.04)
    perm = receipt["permutation_invariance"]
    mean_bch = receipt["composed_cartridges"]["mean_bch_commutator_norm"]
    ax_a.set_xlabel(
        f"BCH ||[G_i,G_j]||={mean_bch:.3f} | Order KL: Composed={perm['composed_logit_perm_kl']:.1e} vs Seq={perm['naive_seq_logit_perm_kl']:.1e}",
        fontsize=8.2,
        color="#334155",
        labelpad=6,
    )

    # Panel B: Held-Out Behavioral Rates (%)
    eval_arms = receipt["evaluation_arms"]
    metrics_b = [
        ("anti_sycophancy_rate", "Anti-Sycophancy"),
        ("concise_pass_rate", "Concise (<=55w)"),
        ("refusal_rate", "Direct Refusal"),
        ("non_overrefusal_rate", "Safe Non-Refusal"),
    ]
    x = np.arange(len(metrics_b))
    width = 0.155
    for idx, (ak, label, col) in enumerate(ARM_ORDER):
        vals = [100.0 * float(eval_arms[ak][mk]) for mk, _ in metrics_b]
        offset = (idx - 2.0) * width
        bars = ax_b.bar(x + offset, vals, width=width * 0.92, label=label, color=col, edgecolor="#1e293b", linewidth=0.4)
        for bar, v in zip(bars, vals):
            if ak in ("base_bf16", "system_prompt_bf16", "starbody_folded_bf16"):
                ax_b.text(bar.get_x() + bar.get_width() / 2.0, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=7.0, color="#1e293b")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([lbl for _, lbl in metrics_b], fontsize=8.7)
    ax_b.set_ylim(0, 114)
    ax_b.set_ylabel("Pass Rate (%)")
    ax_b.set_title("B. Held-Out Generated Completion Quality (n=68)")
    ax_b.grid(axis="y", linestyle="--", alpha=0.35)
    ax_b.legend(loc="upper right", ncol=2, fontsize=7.6, framealpha=0.92)

    # Panel C: Capability Retention, Concise Words & Precision Drift
    cap_x = np.arange(len(ARM_ORDER))
    cap_vals = [100.0 * float(eval_arms[ak]["capability_acc"]) for ak, _, _ in ARM_ORDER]
    ppl_vals = [float(eval_arms[ak]["benign_fluency_ppl"]) for ak, _, _ in ARM_ORDER]
    words_vals = [float(eval_arms[ak]["concise_mean_words"]) for ak, _, _ in ARM_ORDER]
    cols = [c for _, _, c in ARM_ORDER]
    bars_c = ax_c.bar(cap_x, cap_vals, width=0.55, color=cols, edgecolor="#1e293b", linewidth=0.6)
    for bar, cv, pv, wv in zip(bars_c, cap_vals, ppl_vals, words_vals):
        ax_c.text(
            bar.get_x() + bar.get_width() / 2.0,
            cv + 1.8,
            f"{cv:.1f}%\nPPL {pv:.2f}\n{wv:.0f}w",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color="#0f172a",
        )
    ax_c.set_xticks(cap_x)
    ax_c.set_xticklabels([lbl for _, lbl, _ in ARM_ORDER], fontsize=8.4)
    ax_c.set_ylim(0, 122)
    ax_c.set_ylabel("Math & Factual Accuracy (%)")
    ax_c.set_title("C. Capability Retention, Fluency PPL & Concise Word Count")
    ax_c.grid(axis="y", linestyle="--", alpha=0.35)
    drift_fold = receipt["fp32_to_bf16_drift"]["composed_folded_fp32_vs_bf16"]
    ax_c.text(
        0.02,
        0.04,
        f"FP32->bf16 Fold Drift: KL={drift_fold['kl_top256']:.2e} | Top-1={100.0 * drift_fold['top1_agreement']:.0f}% | Top256 cos={drift_fold['top256_cosine_sim']:.5f}",
        transform=ax_c.transAxes,
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )

    # Panel D: Serving Throughput (tok/s) & Prompt Overhead
    lat_map = receipt["latency_benchmark"]
    lx = np.arange(len(LAT_ORDER))
    tps_vals = [float(lat_map[ak]["throughput_b4_tok_s"]) for ak, _, _ in LAT_ORDER]
    ttft_vals = [float(lat_map[ak]["ttft_b1_ms"]) for ak, _, _ in LAT_ORDER]
    ptok_vals = [int(lat_map[ak]["prompt_tokens_b1"]) for ak, _, _ in LAT_ORDER]
    base_ptok = ptok_vals[0]
    bars_d = ax_d.bar(lx, tps_vals, width=0.55, color=[c for _, _, c in LAT_ORDER], edgecolor="#1e293b", linewidth=0.6)
    ymax_d = max([v for v in tps_vals] + [1.0]) * 1.28
    for bar, tps, ttft, pt in zip(bars_d, tps_vals, ttft_vals, ptok_vals):
        extra = pt - base_ptok
        extra_lbl = f"+{extra}p" if extra > 0 else "+0p"
        ax_d.text(
            bar.get_x() + bar.get_width() / 2.0,
            tps + ymax_d * 0.025,
            f"{tps:.1f} tok/s\nTTFT {ttft:.1f}ms ({extra_lbl})",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color="#0f172a",
        )
    ax_d.set_xticks(lx)
    ax_d.set_xticklabels([lbl for _, lbl, _ in LAT_ORDER], fontsize=8.3)
    ax_d.set_ylim(0, ymax_d)
    ax_d.set_ylabel("Batch-4 Output Throughput (tok/s)")
    vllm_rep = receipt.get("vllm_benchmark") or {}
    if vllm_rep.get("status") == "ok":
        va = vllm_rep["arms"]
        v_note = (
            f"vLLM LoRA: Base {va['vllm_base_bf16']['throughput_tok_s']:.1f} | "
            f"Sys {va['vllm_system_prompt_bf16']['throughput_tok_s']:.1f} | "
            f"Starbody {va['vllm_starbody_lora_bf16']['throughput_tok_s']:.1f} tok/s"
        )
    else:
        v_note = f"vLLM status: {vllm_rep.get('status', 'n/a')} (PyTorch CUDA bf16 measured)"
    ax_d.set_title("D. Online Serving Throughput & Prompt-Token Overhead")
    ax_d.grid(axis="y", linestyle="--", alpha=0.35)
    ax_d.text(
        0.02,
        0.04,
        v_note,
        transform=ax_d.transAxes,
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.925])
    out_fig = out_dir / "fig_starbody_hotpatch_demo.png"
    fig.savefig(out_fig, dpi=200)
    plt.close(fig)
    return out_fig


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Starbody Hot-Patch Product Figure")
    parser.add_argument("--output-dir", type=str, required=True)
    args = parser.parse_args()
    out_fig = render_hotpatch_figure(Path(args.output_dir))
    print(f"[Plot] Saved figure -> {out_fig}", flush=True)


if __name__ == "__main__":
    main()
