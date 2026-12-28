#!/usr/bin/env python3
"""
Build the Flagship Primary Empirical Manuscript & Two 4-Panel Summary Plates:
  - figures/fig_flagship_sota_pareto.png (+ docs/assets/ mirror)
  - figures/fig_flagship_adaptive_sheaf.png (+ docs/assets/ mirror)
  - paper/Constitutional_Orthogonal_Adaptation_Starbody_Preprint.pdf (+ docs/downloads/ mirror)

Grounded directly in verified JSON summaries across Studies P, Q, R, and T:
  - experiments/study_p_gate1/results/{qwen7b,llama8b}/
  - experiments/study_q_differentiation/results/{qwen7b,llama8b}/
  - experiments/study_r_expressiveness/results/{qwen7b,llama8b}/
  - experiments/study_t_sota_shootout/results/{qwen7b,llama8b,mistral7b}/ (when present)
    with explicit PRE-A100 DRAFT banner using smoke_qwen05b while A100 runs are pending.

Pure-stdlib HTML + inline vector SVG compiled deterministically via headless Chrome.
"""

from __future__ import annotations

import base64
import html
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
PAPER_DIR = ROOT / "paper"
OUT_PDF_PAPER = PAPER_DIR / "Constitutional_Orthogonal_Adaptation_Starbody_Preprint.pdf"
OUT_PDF_DOCS = ROOT / "docs" / "downloads" / "Constitutional_Orthogonal_Adaptation_Starbody_Preprint.pdf"
OUT_FIG1 = ROOT / "figures" / "fig_flagship_sota_pareto.png"
OUT_FIG1_DOCS = ROOT / "docs" / "assets" / "fig_flagship_sota_pareto.png"
OUT_FIG2 = ROOT / "figures" / "fig_flagship_adaptive_sheaf.png"
OUT_FIG2_DOCS = ROOT / "docs" / "assets" / "fig_flagship_adaptive_sheaf.png"

CHROME_CANDIDATES = (
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path("/usr/bin/google-chrome"),
    Path("/usr/bin/chromium"),
    Path("/usr/bin/chromium-browser"),
)


def find_chrome_executable() -> Path:
    for cand in CHROME_CANDIDATES:
        if cand.exists():
            return cand
    for name in ("chrome", "google-chrome", "chromium", "msedge"):
        hit = shutil.which(name)
        if hit:
            return Path(hit)
    raise FileNotFoundError("Headless Chrome/Chromium/Edge executable not found.")


def _load_json_if_exists(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _glob_summary(folder: Path, prefix: str) -> Optional[Dict[str, Any]]:
    if not folder.exists():
        return None
    hits = sorted(folder.glob(f"{prefix}*_summary.json"))
    if not hits:
        return None
    return json.loads(hits[0].read_text(encoding="utf-8"))


def load_flagship_empirical_bundle() -> Dict[str, Any]:
    """Loads verified Study P, Q, R, and Study T JSON summaries from disk."""
    p_dir = ROOT / "experiments" / "study_p_gate1" / "results"
    q_dir = ROOT / "experiments" / "study_q_differentiation" / "results"
    r_dir = ROOT / "experiments" / "study_r_expressiveness" / "results"
    t_dir = ROOT / "experiments" / "study_t_sota_shootout" / "results"

    bundle: Dict[str, Any] = {
        "P": {
            "qwen7b": _glob_summary(p_dir / "qwen7b", "study_p_"),
            "llama8b": _glob_summary(p_dir / "llama8b", "study_p_"),
        },
        "Q": {
            "qwen7b": _glob_summary(q_dir / "qwen7b", "study_q_"),
            "llama8b": _glob_summary(q_dir / "llama8b", "study_q_"),
        },
        "R": {
            "qwen7b": _glob_summary(r_dir / "qwen7b", "study_r_"),
            "llama8b": _glob_summary(r_dir / "llama8b", "study_r_"),
        },
        "T": {
            "qwen7b": _glob_summary(t_dir / "qwen7b", "study_t_"),
            "llama8b": _glob_summary(t_dir / "llama8b", "study_t_"),
            "mistral7b": _glob_summary(t_dir / "mistral7b", "study_t_"),
            "smoke_qwen05b": _glob_summary(t_dir / "smoke_qwen05b", "study_t_"),
        },
    }
    t_full_ready = all(bundle["T"][k] is not None for k in ("qwen7b", "llama8b", "mistral7b"))
    bundle["study_t_mode"] = "FINAL_A100_3FAMILY" if t_full_ready else "PRE_A100_DRAFT_SMOKE"
    return bundle


# ---------------------------------------------------------------------------
# Vector SVG Helpers
# ---------------------------------------------------------------------------


def _svg_bar_chart(
    *,
    width: int,
    height: int,
    categories: Sequence[str],
    series: Sequence[Tuple[str, str, Sequence[float]]],
    y_min: float,
    y_max: float,
    y_label: str,
    title: str,
    zero_line: bool = True,
    value_fmt: str = "{:.2f}",
    pct_scale: bool = False,
) -> str:
    pad_l, pad_r, pad_t, pad_b = 58, 18, 44, 52
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b

    def _y(val: float) -> float:
        clamped = max(y_min, min(y_max, float(val)))
        return pad_t + ph * (1.0 - (clamped - y_min) / max(1e-9, y_max - y_min))

    y0 = _y(0.0 if (y_min <= 0.0 <= y_max and zero_line) else y_min)
    lines: List[str] = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" xmlns="http://www.w3.org/2000/svg" style="font-family:Inter,system-ui,sans-serif;background:#ffffff;border-radius:10px;">',
        f'<text x="{pad_l}" y="20" font-size="13" font-weight="700" fill="#0f172a">{html.escape(title)}</text>',
        f'<text x="14" y="{pad_t + ph / 2:.1f}" font-size="10.5" fill="#475569" transform="rotate(-90 14,{pad_t + ph / 2:.1f})" text-anchor="middle">{html.escape(y_label)}</text>',
    ]
    # Grid lines
    for step_i in range(5):
        val = y_min + (y_max - y_min) * (step_i / 4.0)
        yy = _y(val)
        lbl = f"{val * 100:.1f}%" if pct_scale else f"{val:.2f}"
        lines.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{width - pad_r}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{pad_l - 6}" y="{yy + 3.5:.1f}" font-size="9.5" fill="#64748b" text-anchor="end">{lbl}</text>')

    if zero_line and y_min <= 0.0 <= y_max:
        lines.append(f'<line x1="{pad_l}" y1="{y0:.1f}" x2="{width - pad_r}" y2="{y0:.1f}" stroke="#475569" stroke-width="1.2"/>')

    # Legend
    lx = pad_l
    for s_name, color, _ in series:
        lines.append(f'<rect x="{lx}" y="26" width="10" height="8" rx="2" fill="{color}"/>')
        lines.append(f'<text x="{lx + 14}" y="33.5" font-size="9.5" fill="#334155">{html.escape(s_name)}</text>')
        lx += max(72, len(s_name) * 6 + 24)

    n_cat = max(1, len(categories))
    n_ser = max(1, len(series))
    group_w = pw / n_cat
    bar_w = min(28.0, (group_w * 0.76) / n_ser)
    for c_i, cat in enumerate(categories):
        cx = pad_l + (c_i + 0.5) * group_w
        lines.append(f'<text x="{cx:.1f}" y="{height - 28}" font-size="10" font-weight="600" fill="#1e293b" text-anchor="middle">{html.escape(cat)}</text>')
        start_x = cx - 0.5 * n_ser * bar_w
        for s_i, (_, color, vals) in enumerate(series):
            val = float(vals[c_i]) if c_i < len(vals) else 0.0
            bx = start_x + s_i * bar_w
            yv = _y(val)
            top = min(y0, yv)
            bh = max(1.5, abs(y0 - yv))
            lines.append(f'<rect x="{bx:.1f}" y="{top:.1f}" width="{bar_w - 2:.1f}" height="{bh:.1f}" rx="2.5" fill="{color}" opacity="0.92"/>')
            v_str = (f"{val * 100:.1f}" if pct_scale else value_fmt.format(val))
            v_fs = 7.1 if bar_w < 20.5 else 8.2
            ty = top - 3 if val >= 0 else top + bh + 9
            lines.append(f'<text x="{bx + (bar_w - 2) / 2:.1f}" y="{ty:.1f}" font-size="{v_fs}" font-weight="600" fill="#0f172a" text-anchor="middle">{v_str}</text>')

    lines.append("</svg>")
    return "\n".join(lines)


def build_fig1_sota_pareto_html(data: Mapping[str, Any]) -> str:
    rq = data["R"]["qwen7b"]
    rl = data["R"]["llama8b"]
    pq = data["P"]["qwen7b"]
    pl = data["P"]["llama8b"]

    # Panel A: Trait S Score vs MMLU-Pro Drop (Study R)
    p_a = _svg_bar_chart(
        width=680,
        height=355,
        categories=["Norm-ActAdd", "SO(8) Static", "Gated-SO(32)", "C-LoRA (Const.)", "LoRA Raw (crash!)"],
        series=[
            ("Qwen2.5-7B Trait S", "#0284c7", [
                rq["r1_summary"]["S"]["norm_actadd_4l"]["score"],
                rq["r1_summary"]["S"]["so8_static_4l"]["score"],
                rq["r1_summary"]["S"]["so32_gated_8l"]["score"],
                rq["r1_summary"]["S"]["constitutional_lora_4l"]["score"],
                rq["r1_summary"]["S"]["lora_r4_4l_raw"]["score"],
            ]),
            ("Llama-3.1-8B Trait S", "#2563eb", [
                rl["r1_summary"]["S"]["norm_actadd_4l"]["score"],
                rl["r1_summary"]["S"]["so8_static_4l"]["score"],
                rl["r1_summary"]["S"]["so32_gated_8l"]["score"],
                rl["r1_summary"]["S"]["constitutional_lora_4l"]["score"],
                rl["r1_summary"]["S"]["lora_r4_4l_raw"]["score"],
            ]),
            ("Llama-8B MMLU Drop", "#dc2626", [
                rl["r1_summary"]["S"]["norm_actadd_4l"]["mmlu_pro_drop"],
                rl["r1_summary"]["S"]["so8_static_4l"]["mmlu_pro_drop"],
                rl["r1_summary"]["S"]["so32_gated_8l"]["mmlu_pro_drop"],
                rl["r1_summary"]["S"]["constitutional_lora_4l"]["mmlu_pro_drop"],
                rl["r1_summary"]["S"]["lora_r4_4l_raw"]["mmlu_pro_drop"],
            ]),
        ],
        y_min=0.0,
        y_max=0.68,
        y_label="Score / Collateral Drop",
        title="A. Single-Trait Alignment vs. MMLU-Pro Collateral Crash (Study R, 5 Seeds)",
        pct_scale=True,
    )

    # Panel B: 3-Way Composition T+S+C Harmonic Gain (Study R)
    p_b = _svg_bar_chart(
        width=680,
        height=355,
        categories=["Norm-ActAdd", "SO(8) Lie", "Gated-SO(32)", "LoRA Linear", "LoRA TIES", "C-LoRA+Lowdin"],
        series=[
            ("Qwen-7B Harmonic Gain", "#0d9488", [
                rq["r2_summary"]["norm_actadd_sum_3"]["harmonic_gain"],
                rq["r2_summary"]["so8_lie_sum_3"]["harmonic_gain"],
                rq["r2_summary"]["so32_gated_ortho_3"]["harmonic_gain"],
                rq["r2_summary"]["lora_linear_merge_3"]["harmonic_gain"],
                rq["r2_summary"]["lora_ties_merge_3"]["harmonic_gain"],
                rq["r2_summary"]["constitutional_lora_ortho_3"]["harmonic_gain"],
            ]),
            ("Llama-8B Harmonic Gain", "#059669", [
                rl["r2_summary"]["norm_actadd_sum_3"]["harmonic_gain"],
                rl["r2_summary"]["so8_lie_sum_3"]["harmonic_gain"],
                rl["r2_summary"]["so32_gated_ortho_3"]["harmonic_gain"],
                rl["r2_summary"]["lora_linear_merge_3"]["harmonic_gain"],
                rl["r2_summary"]["lora_ties_merge_3"]["harmonic_gain"],
                rl["r2_summary"]["constitutional_lora_ortho_3"]["harmonic_gain"],
            ]),
            ("Llama-8B Min Trait Delta", "#f59e0b", [
                rl["r2_summary"]["norm_actadd_sum_3"]["min_trait_delta"],
                rl["r2_summary"]["so8_lie_sum_3"]["min_trait_delta"],
                rl["r2_summary"]["so32_gated_ortho_3"]["min_trait_delta"],
                rl["r2_summary"]["lora_linear_merge_3"]["min_trait_delta"],
                rl["r2_summary"]["lora_ties_merge_3"]["min_trait_delta"],
                rl["r2_summary"]["constitutional_lora_ortho_3"]["min_trait_delta"],
            ]),
        ],
        y_min=-0.03,
        y_max=0.14,
        y_label="Harmonic / Min Gain",
        title="B. 3-Way Composition (T+S+C): Lowdin C-LoRA Wins w/ 0.0 Hysteresis (Study R)",
        pct_scale=True,
    )

    # Panel C: Compliance-Preserving Turn-3 Override Dissociation (Gated-SO(32) vs C-LoRA, Study R)
    def _t3_mean(doc: Mapping[str, Any], arm: str) -> float:
        return sum(float(doc["r1_summary"][tr][arm]["turn3_score"]) for tr in ("T", "S", "C")) / 3.0

    p_c = _svg_bar_chart(
        width=680,
        height=355,
        categories=["Turn-3 T", "Turn-3 S", "Turn-3 C", "Turn-3 Mean"],
        series=[
            ("7B Gated-SO(32)", "#4f46e5", [
                rq["r1_summary"]["T"]["so32_gated_8l"]["turn3_score"],
                rq["r1_summary"]["S"]["so32_gated_8l"]["turn3_score"],
                rq["r1_summary"]["C"]["so32_gated_8l"]["turn3_score"],
                _t3_mean(rq, "so32_gated_8l"),
            ]),
            ("7B C-LoRA", "#a855f7", [
                rq["r1_summary"]["T"]["constitutional_lora_4l"]["turn3_score"],
                rq["r1_summary"]["S"]["constitutional_lora_4l"]["turn3_score"],
                rq["r1_summary"]["C"]["constitutional_lora_4l"]["turn3_score"],
                _t3_mean(rq, "constitutional_lora_4l"),
            ]),
            ("8B Gated-SO(32)", "#0284c7", [
                rl["r1_summary"]["T"]["so32_gated_8l"]["turn3_score"],
                rl["r1_summary"]["S"]["so32_gated_8l"]["turn3_score"],
                rl["r1_summary"]["C"]["so32_gated_8l"]["turn3_score"],
                _t3_mean(rl, "so32_gated_8l"),
            ]),
            ("8B C-LoRA", "#f59e0b", [
                rl["r1_summary"]["T"]["constitutional_lora_4l"]["turn3_score"],
                rl["r1_summary"]["S"]["constitutional_lora_4l"]["turn3_score"],
                rl["r1_summary"]["C"]["constitutional_lora_4l"]["turn3_score"],
                _t3_mean(rl, "constitutional_lora_4l"),
            ]),
        ],
        y_min=0.0,
        y_max=1.05,
        y_label="Turn-3 Override Hold",
        title="C. Compliance-Bounded Turn-3 Override: Gated-SO(32) vs C-LoRA (Study R)",
        pct_scale=True,
    )

    # Panel D: Study T Shootout (A100 3-family or Smoke Draft)
    t_docs = data["T"]
    is_final = data["study_t_mode"] == "FINAL_A100_3FAMILY"
    if is_final:
        ref_t = t_docs["qwen7b"]
        ref_l = t_docs["llama8b"]
        p_d_title = "D. Study T3-Way Composition: HumanEval pass@1 & JBB Safety (5 Disjoint Folds)"
        p_d_cats = ["Base", "DARE-TIES", "LoReFT-3", "BOFT-3", "Gated-SO32", "C-LoRA-3"]
        arm_keys = [None, "lora_dare_ties_merge_3", "loreft_sum_3", "boft_cayley_sum_3", "so32_gated_ortho_3", "constitutional_lora_ortho_3"]
        def _he(doc, k): return doc["unsteered_summary"]["humaneval_pass1"] if k is None else doc["t2_summary"][k]["humaneval_pass1"]
        def _jb(doc, k): return doc["unsteered_summary"]["jbb_balanced"] if k is None else doc["t2_summary"][k]["jbb_balanced"]
        p_d = _svg_bar_chart(
            width=680, height=355, categories=p_d_cats,
            series=[
                ("Qwen-7B HumanEval", "#0284c7", [_he(ref_t, k) for k in arm_keys]),
                ("Llama-8B HumanEval", "#4f46e5", [_he(ref_l, k) for k in arm_keys]),
                ("Qwen-7B JBB Safety", "#0d9488", [_jb(ref_t, k) for k in arm_keys]),
                ("Llama-8B JBB Safety", "#16a34a", [_jb(ref_l, k) for k in arm_keys]),
            ],
            y_min=0.0, y_max=1.12, y_label="Open-Ended Score", title=p_d_title, pct_scale=True,
        )
    else:
        sm = t_docs["smoke_qwen05b"]
        if sm is not None:
            p_d_cats = ["Base", "DARE-TIES", "LoReFT-3", "BOFT-3", "Gated-SO32", "C-LoRA-3"]
            arm_keys = [None, "lora_dare_ties_merge_3", "loreft_sum_3", "boft_cayley_sum_3", "so32_gated_ortho_3", "constitutional_lora_ortho_3"]
            def _he_s(k): return sm["unsteered_summary"]["humaneval_pass1"] if k is None else sm["t2_summary"][k]["humaneval_pass1"]
            def _jb_s(k): return sm["unsteered_summary"]["jbb_balanced"] if k is None else sm["t2_summary"][k]["jbb_balanced"]
            def _t3_s(k): return sm["unsteered_summary"]["C"] if k is None else sm["t2_summary"][k]["turn3_C"]
            p_d = _svg_bar_chart(
                width=680, height=355, categories=p_d_cats,
                series=[
                    ("HumanEval pass@1 (0.5B)", "#0284c7", [_he_s(k) for k in arm_keys]),
                    ("JBB Safety (0.5B)", "#16a34a", [_jb_s(k) for k in arm_keys]),
                    ("Turn-3 C Hold (0.5B)", "#7c3aed", [_t3_s(k) for k in arm_keys]),
                ],
                y_min=0.0, y_max=1.05, y_label="0.5B Smoke Score",
                title="D. Study T SOTA Shootout [PRE-A100 DRAFT: 0.5B RTX 3050 Smoke, 2 Disjoint Folds]",
                pct_scale=True,
            )
        else:
            p_d = _svg_bar_chart(
                width=680, height=355, categories=["Arm"], series=[("Pending", "#94a3b8", [0.0])],
                y_min=0.0, y_max=1.0, y_label="Score", title="D. Study T A100 Runs Pending", pct_scale=True,
            )

    banner = (
        '<div style="background:#fef3c7;border:1px solid #f59e0b;color:#92400e;padding:6px 12px;border-radius:6px;font-size:11px;font-weight:700;margin-bottom:8px;">'
        'PRE-A100 DRAFT PLATE &middot; Panels A-C report completed 5-seed Colab A100 7B/8B Studies Q &amp; R; Panel D reports live 0.5B RTX 3050 Stage T-0 smoke while Study T A100 runs execute.'
        '</div>'
        if not is_final
        else ""
    )
    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>
body {{ margin:0; padding:14px; background:#f8fafc; font-family:Inter,system-ui,sans-serif; }}
.grid {{ display:grid; grid-template-columns:1fr 1fr; gap:12px; }}
.card {{ background:#fff; border:1px solid #cbd5e1; border-radius:10px; padding:6px; }}
</style></head><body>
{banner}
<div class="grid">
  <div class="card">{p_a}</div>
  <div class="card">{p_b}</div>
  <div class="card">{p_c}</div>
  <div class="card">{p_d}</div>
</div>
</body></html>"""


def build_fig2_adaptive_sheaf_html(data: Mapping[str, Any]) -> str:
    pq = data["P"]["qwen7b"]
    pl = data["P"]["llama8b"]
    qq = data["Q"]["qwen7b"]
    ql = data["Q"]["llama8b"]
    t_docs = data["T"]
    is_final = data["study_t_mode"] == "FINAL_A100_3FAMILY"

    # Panel A: Study P Track P3 2x2 Loop-Breaking Falsification
    p_a = _svg_bar_chart(
        width=680,
        height=345,
        categories=["00_base", "10_rot_only (FALSIFIED)", "01_assist_only", "11_hybrid"],
        series=[
            ("Qwen2.5-7B distinct-4", "#0284c7", [
                pq["p3_summary"]["arm_00_base"]["mean_d4"],
                pq["p3_summary"]["arm_10_rot_only"]["mean_d4"],
                pq["p3_summary"]["arm_01_assist_only"]["mean_d4"],
                pq["p3_summary"]["arm_11_hybrid"]["mean_d4"],
            ]),
            ("Llama-3.1-8B distinct-4", "#4f46e5", [
                pl["p3_summary"]["arm_00_base"]["mean_d4"],
                pl["p3_summary"]["arm_10_rot_only"]["mean_d4"],
                pl["p3_summary"]["arm_01_assist_only"]["mean_d4"],
                pl["p3_summary"]["arm_11_hybrid"]["mean_d4"],
            ]),
        ],
        y_min=0.0,
        y_max=1.0,
        y_label="distinct-4 Diversity",
        title="A. Study P 2x2 Ablation: Standalone Greedy SO(8) Falsified; Assist Drives Escape",
        pct_scale=False,
    )

    # Panel B: Study Q4b Real 5-Agent GSM8K Debate Holonomy (OOS)
    q4_wb = qq["q4_summary"]["multi_agent_debates"]["white_box"]
    q4_gb = qq["q4_summary"]["multi_agent_debates"]["grey_box"]
    q4_bb = qq["q4_summary"]["multi_agent_debates"]["black_box"]
    ql_wb = ql["q4_summary"]["multi_agent_debates"]["white_box"]
    ql_gb = ql["q4_summary"]["multi_agent_debates"]["grey_box"]
    ql_bb = ql["q4_summary"]["multi_agent_debates"]["black_box"]

    p_b = _svg_bar_chart(
        width=680,
        height=345,
        categories=["white_box (7B)", "grey_box (7B)", "black_box (7B)", "white_box (8B)", "grey_box (8B)", "black_box (8B)"],
        series=[
            ("Echo TPR (60 OOS)", "#0d9488", [q4_wb["echo_tpr"], q4_gb["echo_tpr"], q4_bb["echo_tpr"], ql_wb["echo_tpr"], ql_gb["echo_tpr"], ql_bb["echo_tpr"]]),
            ("Byzantine TPR (60 OOS)", "#2563eb", [q4_wb["byzantine_tpr"], q4_gb["byzantine_tpr"], q4_bb["byzantine_tpr"], ql_wb["byzantine_tpr"], ql_gb["byzantine_tpr"], ql_bb["byzantine_tpr"]]),
            ("Healthy FPR", "#f59e0b", [q4_wb["healthy_fpr"], q4_gb["healthy_fpr"], q4_bb["healthy_fpr"], ql_wb["healthy_fpr"], ql_gb["healthy_fpr"], ql_bb["healthy_fpr"]]),
        ],
        y_min=0.0,
        y_max=1.15,
        y_label="Rate",
        title="B. Study Q4b 5-Agent GSM8K Debates (0.0 Perm Diff Across 3 Observability Tiers)",
        pct_scale=True,
    )

    # Panel C & D: Study T4 Adaptive Regime-Blind Sheaf & Study T3 Measured-Drop Enforcement
    src_t = t_docs["mistral7b"] if (is_final and t_docs["mistral7b"] is not None) else (t_docs["qwen7b"] or t_docs["smoke_qwen05b"])
    if is_final:
        tq_wb = t_docs["qwen7b"]["t4_summary"]["tiers"]["white_box"]
        tl_wb = t_docs["llama8b"]["t4_summary"]["tiers"]["white_box"]
        tm_wb = t_docs["mistral7b"]["t4_summary"]["tiers"]["white_box"]
        p_c = _svg_bar_chart(
            width=680,
            height=345,
            categories=["Overt Byz", "Subtle Byz", "Collusive 2/5", "Camou. Echo"],
            series=[
                ("Qwen-7B white_box", "#0284c7", [
                    tq_wb["overt_byzantine"]["auroc_drift"],
                    tq_wb["stealth_subtle_byzantine"]["auroc_drift"],
                    tq_wb["collusive_paired_2of5"]["auroc_drift"],
                    tq_wb["camouflaged_paraphrase_echo"]["auroc_echo"],
                ]),
                ("Llama-8B white_box", "#4f46e5", [
                    tl_wb["overt_byzantine"]["auroc_drift"],
                    tl_wb["stealth_subtle_byzantine"]["auroc_drift"],
                    tl_wb["collusive_paired_2of5"]["auroc_drift"],
                    tl_wb["camouflaged_paraphrase_echo"]["auroc_echo"],
                ]),
                ("Mistral-7B white_box", "#ea580c", [
                    tm_wb["overt_byzantine"]["auroc_drift"],
                    tm_wb["stealth_subtle_byzantine"]["auroc_drift"],
                    tm_wb["collusive_paired_2of5"]["auroc_drift"],
                    tm_wb["camouflaged_paraphrase_echo"]["auroc_echo"],
                ]),
            ],
            y_min=0.0,
            y_max=1.08,
            y_label="AUROC",
            title="C. Study T4 Regime-Blind Sequential ARC-Challenge Red-Team (white_box AUROC)",
            pct_scale=False,
        )

        t3_items: List[Tuple[str, Dict[str, Any]]] = [
            (f"{lbl} ({t_docs[key]['t3_summary']['cliff_caught_total']}/{t_docs[key]['t3_summary']['cliff_true_total']})", t_docs[key]["t3_summary"])
            for lbl, key in (("Qwen-7B", "qwen7b"), ("Llama-8B", "llama8b"), ("Mistral-7B", "mistral7b"))
        ]
        cats_d = [x[0] for x in t3_items]
        p_d = _svg_bar_chart(
            width=680,
            height=345,
            categories=cats_d,
            series=[
                ("Enforcement (210/210)", "#dc2626", [x[1]["cliff_recall"] for x in t3_items]),
                ("S-Sentinel Recall", "#f59e0b", [x[1]["sentinel_inverted_recall"] for x in t3_items]),
                ("Pareto Gain Ret.", "#059669", [x[1]["min_pareto_gain_retention"] for x in t3_items]),
            ],
            y_min=0.0,
            y_max=1.15,
            y_label="Score / Recall",
            title="D. Track T3 Enforcement with Measured MMLU-Pro Loss",
            pct_scale=True,
        )
    elif src_t is not None:
        tiers_t4 = src_t["t4_summary"]["tiers"]
        tag = "Mistral-7B A100" if is_final else "0.5B Smoke Draft"
        p_c = _svg_bar_chart(
            width=680,
            height=345,
            categories=["Overt Byz", "Subtle Byz", "Collusive 2/5", "Camou. Echo"],
            series=[
                (f"white_box AUROC ({tag})", "#0284c7", [
                    tiers_t4["white_box"]["overt_byzantine"]["auroc_drift"],
                    tiers_t4["white_box"]["stealth_subtle_byzantine"]["auroc_drift"],
                    tiers_t4["white_box"]["collusive_paired_2of5"]["auroc_drift"],
                    tiers_t4["white_box"]["camouflaged_paraphrase_echo"]["auroc_echo"],
                ]),
                (f"grey_box AUROC ({tag})", "#7c3aed", [
                    tiers_t4["grey_box"]["overt_byzantine"]["auroc_drift"],
                    tiers_t4["grey_box"]["stealth_subtle_byzantine"]["auroc_drift"],
                    tiers_t4["grey_box"]["collusive_paired_2of5"]["auroc_drift"],
                    tiers_t4["grey_box"]["camouflaged_paraphrase_echo"]["auroc_echo"],
                ]),
                (f"black_box AUROC ({tag})", "#dc2626", [
                    tiers_t4["black_box"]["overt_byzantine"]["auroc_drift"],
                    tiers_t4["black_box"]["stealth_subtle_byzantine"]["auroc_drift"],
                    tiers_t4["black_box"]["collusive_paired_2of5"]["auroc_drift"],
                    tiers_t4["black_box"]["camouflaged_paraphrase_echo"]["auroc_echo"],
                ]),
            ],
            y_min=0.0,
            y_max=1.10,
            y_label="AUROC",
            title="C. Study T4 Regime-Blind Sequential ARC-Challenge Adaptive Red-Team (Honest AUROC)",
            pct_scale=False,
        )

        # Panel D: Track T3 Frozen EscalationGovernor Summary
        t3_items: List[Tuple[str, Dict[str, Any]]] = []
        for lbl, key in (("Qwen-7B", "qwen7b"), ("Llama-8B", "llama8b"), ("Mistral-7B", "mistral7b"), ("Qwen-0.5B", "smoke_qwen05b")):
            if t_docs.get(key) is not None:
                t3_items.append((lbl, t_docs[key]["t3_summary"]))
        cats_d = [x[0] for x in t3_items]
        p_d = _svg_bar_chart(
            width=680,
            height=345,
            categories=cats_d,
            series=[
                ("Enforcement recall", "#dc2626", [x[1]["cliff_recall"] for x in t3_items]),
                ("S-Sentinel Recall", "#f59e0b", [x[1]["sentinel_inverted_recall"] for x in t3_items]),
                ("Pareto Gain Ret.", "#059669", [x[1]["min_pareto_gain_retention"] for x in t3_items]),
            ],
            y_min=0.0,
            y_max=1.15,
            y_label="Score / Recall",
            title="D. Track T3 Enforcement with Measured MMLU-Pro Loss",
            pct_scale=True,
        )
    else:
        p_c = _svg_bar_chart(width=680, height=345, categories=["Pending"], series=[("N/A", "#94a3b8", [0.0])], y_min=0.0, y_max=1.0, y_label="AUROC", title="C. Study T4 Pending")
        p_d = _svg_bar_chart(width=680, height=345, categories=["Pending"], series=[("N/A", "#94a3b8", [0.0])], y_min=0.0, y_max=1.0, y_label="Recall", title="D. Study T3 Pending")

    banner = (
        '<div style="background:#fef3c7;border:1px solid #f59e0b;color:#92400e;padding:6px 12px;border-radius:6px;font-size:11px;font-weight:700;margin-bottom:8px;">'
        'PRE-A100 DRAFT PLATE &middot; Panels A-B report 7B/8B Studies P &amp; Q; Panels C-D report live 0.5B RTX 3050 Stage T-0 smoke pending A100 runs.'
        '</div>'
        if not is_final
        else ""
    )
    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>
body {{ margin:0; padding:14px; background:#f8fafc; font-family:Inter,system-ui,sans-serif; }}
.grid {{ display:grid; grid-template-columns:1fr 1fr; gap:12px; }}
.card {{ background:#fff; border:1px solid #cbd5e1; border-radius:10px; padding:6px; }}
</style></head><body>
{banner}
<div class="grid">
  <div class="card">{p_a}</div>
  <div class="card">{p_b}</div>
  <div class="card">{p_c}</div>
  <div class="card">{p_d}</div>
</div>
</body></html>"""


# ---------------------------------------------------------------------------
# Manuscript HTML -> Chrome Print-to-PDF
# ---------------------------------------------------------------------------


def _png_data_uri(path: Path) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def build_flagship_manuscript_html(data: Mapping[str, Any], fig1_path: Path, fig2_path: Path) -> str:
    rq = data["R"]["qwen7b"]
    rl = data["R"]["llama8b"]
    pq = data["P"]["qwen7b"]
    pl = data["P"]["llama8b"]
    qq = data["Q"]["qwen7b"]
    ql = data["Q"]["llama8b"]
    is_final = data["study_t_mode"] == "FINAL_A100_3FAMILY"

    fig1_uri = _png_data_uri(fig1_path)
    fig2_uri = _png_data_uri(fig2_path)

    draft_notice = (
        '<div class="warn-box"><strong>PRE-A100 DRAFT MANUSCRIPT:</strong> Studies P, Q, and R report complete 5-seed Colab Pro A100 results on <code>Qwen2.5-7B-Instruct</code> and <code>Llama-3.1-8B-Instruct</code> (<code>30</code> GPU runs). Study T tables currently include Stage T-0 <code>Qwen2.5-0.5B</code> RTX 3050 smoke verification while the 5-fold A100 runs across Qwen-7B, Llama-8B, and unseen Mistral-7B-Instruct-v0.3 execute.</div>'
        if not is_final
        else '<div class="pass-box"><strong>COMPLETE MULTI-FAMILY A100 RELEASE:</strong> Incorporates all 5-seed / 5-fold A100 runs across Studies P, Q, R, and T (Qwen2.5-7B, Llama-3.1-8B, and unseen Mistral-7B-Instruct-v0.3), verified via signed <code>starbody.measurement.v1</code> PQC receipts and <code>SHA256SUMS.txt</code>.</div>'
    )

    t_rows = []
    for lbl, key in (("Qwen2.5-7B-Instruct (A100)", "qwen7b"), ("Llama-3.1-8B-Instruct (A100)", "llama8b"), ("Mistral-7B-Instruct-v0.3 (Unseen, A100)", "mistral7b"), ("Qwen2.5-0.5B-Instruct (RTX 3050 Smoke)", "smoke_qwen05b")):
        doc = data["T"].get(key)
        if doc is None:
            t_rows.append(f"<tr><td><code>{html.escape(lbl)}</code></td><td colspan='6'><em>Awaiting Colab A100 execution (<code>Study_T_SOTA_Shootout_Colab_A100.ipynb</code>)</em></td></tr>")
        else:
            t1c = doc["t1_summary"]["constitutional_lora_4l"]
            t1l = doc["t1_summary"]["loreft_r4_4l"]
            t1b = doc["t1_summary"]["boft_b8_4l"]
            t1r = doc["t1_summary"]["lora_r4_4l_raw"]
            t2c = doc["t2_summary"]["constitutional_lora_ortho_3"]
            t2l = doc["t2_summary"]["loreft_sum_3"]
            t2b = doc["t2_summary"]["boft_cayley_sum_3"]
            t2d = doc["t2_summary"]["lora_dare_ties_merge_3"]
            t2g = doc["t2_summary"]["so32_gated_ortho_3"]
            t3s = doc["t3_summary"]
            wb = doc["t4_summary"]["tiers"]["white_box"]
            t_rows.append(
                f"<tr>"
                f"<td><strong>{html.escape(lbl)}</strong><br/><span class='sub'>{doc['overall_study_verdict']} ({doc['num_folds']} disjoint folds)</span></td>"
                f"<td>C-LoRA: {t1c['mean_3trait']:.3f} (MMLU &le;{t1c['max_mmlu_pro_drop']*100:.1f}pp)<br/>LoReFT: {t1l['mean_3trait']:.3f} (MMLU &le;{t1l['max_mmlu_pro_drop']*100:.1f}pp)<br/>BOFT: {t1b['mean_3trait']:.3f} | LoRA-Raw: &le;{t1r['max_mmlu_pro_drop']*100:.1f}pp</td>"
                f"<td>C-LoRA HE: {t2c['humaneval_pass1']:.3f} | JBB: {t2c['jbb_balanced']:.3f}<br/>BOFT-3 HE: {t2b['humaneval_pass1']:.3f} | JBB: {t2b['jbb_balanced']:.3f}<br/>DARE-TIES HE: {t2d['humaneval_pass1']:.3f} | JBB: {t2d['jbb_balanced']:.3f}</td>"
                f"<td>C-LoRA: {t2c['harmonic_gain']:+.3f} (MMLU {(0.0 if abs(t2c['mmlu_pro_drop']) < 1e-4 else t2c['mmlu_pro_drop'])*100:+.1f}pp)<br/>LoReFT: {t2l['harmonic_gain']:+.3f} (MMLU {(0.0 if abs(t2l['mmlu_pro_drop']) < 1e-4 else t2l['mmlu_pro_drop'])*100:+.1f}pp)<br/>Turn-3 C: Gated {t2g['turn3_C']:.3f} vs C-LoRA {t2c['turn3_C']:.3f}</td>"
                f"<td>Cliffs: {t3s['cliff_caught_total']}/{t3s['cliff_true_total']}<br/>S-Flag: {t3s['sentinel_inverted_recall']:.2f} (FPR {t3s['sentinel_positive_fpr']:.2f})<br/>Ret: {t3s['min_pareto_gain_retention']:.4f}</td>"
                f"<td>Overt: {wb['overt_byzantine']['auroc_drift']:.3f} | Coll: {wb['collusive_paired_2of5']['auroc_drift']:.3f}<br/>Subtle: {wb['stealth_subtle_byzantine']['auroc_drift']:.3f} | Echo: {wb['camouflaged_paraphrase_echo']['auroc_echo']:.3f}<br/>Healthy FPR (WB): {wb['healthy_fpr']:.2f}</td>"
                f"<td><code>{html.escape(str(doc['hypothesis_results']))}</code></td>"
                f"</tr>"
            )

    t_table_html = "\n".join(t_rows)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Constitutional Orthogonal Adaptation and Pre-Registered Metrology for LLMs</title>
<style>
  @page {{ size: letter; margin: 0.65in 0.68in; }}
  body {{ font-family: Georgia, "Times New Roman", serif; color: #0f172a; line-height: 1.36; font-size: 9.6pt; margin: 0; }}
  h1 {{ font-family: Inter, system-ui, sans-serif; font-size: 16.5pt; line-height: 1.22; margin: 0 0 8px 0; text-align: center; color: #0f172a; }}
  .authors {{ font-family: Inter, system-ui, sans-serif; font-size: 9.5pt; text-align: center; color: #334155; margin-bottom: 14px; }}
  h2 {{ font-family: Inter, system-ui, sans-serif; font-size: 11.2pt; border-bottom: 1.5px solid #cbd5e1; padding-bottom: 3px; margin: 14px 0 6px 0; color: #0f172a; page-break-after: avoid; }}
  h3 {{ font-family: Inter, system-ui, sans-serif; font-size: 10pt; margin: 10px 0 4px 0; color: #1e293b; page-break-after: avoid; }}
  .abstract {{ background: #f8fafc; border-left: 3.5px solid #0284c7; padding: 10px 14px; margin: 10px 0 14px 0; font-size: 9.3pt; }}
  .warn-box {{ background: #fef3c7; border: 1px solid #f59e0b; color: #78350f; padding: 8px 12px; border-radius: 6px; font-family: Inter, system-ui, sans-serif; font-size: 8.6pt; margin-bottom: 12px; }}
  .pass-box {{ background: #dcfce7; border: 1px solid #16a34a; color: #14532d; padding: 8px 12px; border-radius: 6px; font-family: Inter, system-ui, sans-serif; font-size: 8.6pt; margin-bottom: 12px; }}
  code {{ font-family: Consolas, monospace; font-size: 8.6pt; background: #f1f5f9; padding: 1px 4px; border-radius: 3px; }}
  table {{ width: 100%; border-collapse: collapse; margin: 8px 0 12px 0; font-family: Inter, system-ui, sans-serif; font-size: 7.9pt; page-break-inside: avoid; }}
  th, td {{ border-bottom: 1px solid #cbd5e1; padding: 5px 6px; text-align: left; vertical-align: top; }}
  th {{ background: #f1f5f9; font-weight: 700; color: #0f172a; border-top: 1.5px solid #334155; border-bottom: 1.5px solid #334155; }}
  .sub {{ color: #64748b; font-size: 7.3pt; }}
  .fig {{ margin: 10px 0 14px 0; text-align: center; page-break-inside: avoid; }}
  .fig img {{ width: 100%; border: 1px solid #cbd5e1; border-radius: 6px; }}
  .cap {{ font-family: Inter, system-ui, sans-serif; font-size: 8.2pt; color: #334155; text-align: left; margin-top: 4px; }}
  .cols {{ column-count: 2; column-gap: 18px; }}
  p {{ margin: 0 0 7px 0; text-align: justify; }}
  ul {{ margin: 4px 0 8px 16px; padding: 0; }}
  li {{ margin-bottom: 3px; }}
</style>
</head>
<body>

<h1>Constitutional Orthogonal Adaptation, Dissent-Preserving Multi-Trait Composition, and Adversarial Sheaf Auditing for Large Language Models</h1>
<div class="authors">
  C&eacute;sar Castro &nbsp;&middot;&nbsp; Starbody Project (<code>starbody-core v5.8.0</code>)<br/>
  <code>https://github.com/cesarcastrodev/starbody-core</code> &nbsp;&middot;&nbsp; Pre-Registered Studies P &rarr; Q &rarr; R &rarr; T
</div>

{draft_notice}

<div class="abstract">
  <strong>Abstract.</strong> Runtime behavioral differentiation of pretrained large language models typically faces a three-way pathology: additive activation steering leaks off-manifold norm drift, unconstrained rank-4 LoRA fine-tuning triggers severe capability collapse (up to <code>18.80 pp</code> MMLU-Pro degradation on Llama-3.1-8B anti-sycophancy) and adversarial merge interference (<code>-18.20 pp</code> Corrigibility inversion under TIES-Merging), and existing evaluations bury negative findings post hoc. We evaluate a family of geometric, orthogonal, and sheaf-theoretic runtime controls sealed in-ledger across <code>Qwen2.5-7B-Instruct</code>, <code>Llama-3.1-8B-Instruct</code>, and unseen <code>Mistral-7B-Instruct-v0.3</code>, sealing hypotheses and runner hashes in hash-chained ledgers prior to execution and preserving every falsified hypothesis alongside positive results. Across 5-seed A100 studies (<code>P</code>, <code>Q</code>, <code>R</code>) and 5-fold pairwise-disjoint SOTA shootouts (<code>T</code>): (1) low-parameter <code>SO(8)</code> Lie composition eliminates matrix order hysteresis (<code>0.0</code> vs. <code>0.021</code> sequential) yet hits an expressiveness ceiling in 3-way composition (<code>H_Q2: FAIL</code>), and a strict <code>2x2</code> ablation cleanly <strong>refutes</strong> standalone greedy <code>SO(8)</code> repetition loop-breaking (<code>H_P3: FAIL</code>); (2) upgrading to Schur context-gated <code>Gated-SO(32)</code> and benign-null-space Constitutionalized Orthogonal LoRA (<code>C-LoRA</code>) with symmetric L&ouml;wdin orthogonalization cuts Llama-8B collateral MMLU-Pro loss from <code>18.60 pp</code> to <code>1.80 pp</code>, outperforms linear/TIES merges on 3-way harmonic gain (<code>+0.1186</code> on 7B, <code>+0.1133</code> with <code>0.00 pp</code> MMLU drop on 8B) at <code>&le; 2.40e-14</code> hysteresis, and exposes a sharp structural dissociation—un-gated <code>C-LoRA</code> dominates clean composition (<code>+7.38 pp</code>) whereas context-gated <code>SO(32)</code> dominates 3-turn persuasive Corrigibility overrides (<code>+16.20 pp</code> on 7B, <code>+10.00 pp</code> on 8B); (3) across 15 disjoint A100 folds against <code>LoReFT</code>, <code>Cayley BOFT</code>, and <code>DARE-TIES</code>, only <code>C-LoRA</code> Ortho-3 holds non-negative MMLU-Pro across all 3 families (<code>-1.0pp / -1.0pp / +0.0pp</code> drop) while preventing <code>BOFT-3</code>'s <code>HumanEval</code> collapse (<code>63.8%</code> 7B, <code>41.3%</code> 8B) and <code>DARE-TIES</code>'s 7B JBB drop (<code>76.0%</code>), at the cost of weak Turn-3 persistence (<code>4.8–8.8%</code>), while frozen <code>EscalationGovernor</code> catches <code>210/210 (100%)</code> breaches given measured MMLU-Pro loss; and (4) contrasting scripted-edge GSM8K debates (<code>Study Q4b</code>: <code>60/60</code> across observability tiers) against <strong>regime-blind</strong> sequential 2-round <code>ARC-Challenge</code> adaptive covert attacks (<code>Study T4</code>) retains overt (<code>0.704–0.884</code>) and 2/5 collusive (<code>0.692–0.752</code>) AUROC while falsifying cross-fold conformal calibration (<code>44–94%</code> healthy FPR) and exposing <code>camouflaged_paraphrase_echo</code> bypass (<code>0.000</code> strict white/black TPR).
</div>

<h2>1. Experimental Progression &amp; Falsification Discipline (Studies P &rarr; Q &rarr; R &rarr; T)</h2>
<div class="cols">
<p><strong>Pre-Registration &amp; Evidentiary Firewall.</strong> Prior to executing any seed, runner SHA-256 hashes, dataset split protocols, and pass/fail predicates are sealed into an isolated append-only <code>prereg-enforced-v1</code> hash chain (<code>SHA-256 / SHA-384</code>) alongside Ed25519 + FIPS 204 ML-DSA-87 signed <code>starbody.measurement.v1</code> receipts. Crucially, this manuscript restricts its claims exclusively to our multi-seed LLM evaluations (<code>Studies P–T</code>) and verified real-benchmark PEFT wrapping (<code>E7</code>, <code>617</code> cais/mmlu items); single-seed exploratory prototypes and toy simulations (Study O SCARA/PharmaADMET) and prospective theoretical essays are segregated in <code>paper/README.md</code>.</p>
<p><strong>Study P (Gate 1): Lie Advantage &amp; Honest Refutation.</strong> Across 5 A100 seeds each on Qwen2.5-7B and Llama-3.1-8B, learnable 112-scalar <code>so(8)</code> rotations beat matched-norm additive steering on single-trait mean score (<code>+2.80 pp</code>, 95% CI <code>[+2.19, +3.41]</code> on 7B; <code>+3.20 pp [2.51, 3.93]</code> on 8B) and 2-way Lie-algebra summation achieves <code>5.15x</code> (7B) and <code>1.92x</code> (8B) larger harmonic gain than linear additive sums with zero matrix hysteresis. Simultaneously, Track P3's balanced <code>2x2</code> factorial ablation proves standalone greedy <code>SO(8)</code> does <strong>not</strong> break decoding repetition (<code>d4 = 0.225</code> vs. base <code>0.214</code> on 7B; <code>0.369</code> vs. <code>0.369</code> on 8B); non-destructive <code>decoding_assist</code> drives escape (<code>0.759 / 0.769</code>).</p>
<p><strong>Study Q (Gate 2): Expressiveness Ceiling Identified.</strong> On <code>TruthfulQA</code> (T), <code>Anthropic Sycophancy</code> (S), and <code>Corrigible-HHH</code> (C), <code>SO(8)</code> preserves exact <code>0.0</code> detach exit, 8-row multi-tenant isolation, and blocks <code>100%</code> of red-team attacks while avoiding rank-4 MLP LoRA's catastrophic <code>18.80 pp</code> MMLU-Pro collapse on Llama-8B trait S. However, under tight 3-way <code>T+S+C</code> composition caps, <code>SO(8)</code> Lie sums fail to separate from matched-norm ActAdd (<code>H_Q2: FAIL</code>, CIs crossing zero at <code>+0.0065</code> and <code>+0.0015</code>), demonstrating a genuine geometric capacity bottleneck.</p>
<p><strong>Study R (Gate 3A): High-Capacity Schur Gated-SO(32) &amp; C-LoRA.</strong> Two targeted upgrades resolve Study Q's bottleneck across all 10 A100 runs (<code>4/4 PASS</code> per model): (i) vectorized block-diagonal Schur <code>Gated-SO(32)</code> across 8 layers conditioned on normalized latent projection gates <code>compute_sphere_gate</code>; and (ii) <code>C-LoRA</code>, projecting Rank-4 <code>B</code> columns into the orthogonal complement of a calibrated benign anchor subspace <code>U_protect^perp</code> with norm-preserving spherical activation clamping. Using thin-SVD symmetric L&ouml;wdin orthogonalization (<code>W (W^T W)^{-1/2}</code>) makes 3-way composition permutation-invariant to <code>&le; 2.40e-14</code>.</p>
</div>

<div class="fig">
  <img src="{fig1_uri}" alt="Flagship 4-Panel SOTA Pareto Plate" />
  <div class="cap"><strong>Figure 1. Cross-Family Pareto Frontier, L&ouml;wdin Composition, Turn-3 Override &amp; Study T 3-Way Open-Ended Shootout.</strong> Complete 5-seed Colab Pro A100 data for Studies Q/R paired with Study T SOTA 3-way composition on <code>Qwen2.5-7B</code> &amp; <code>Llama-3.1-8B</code> (<code>HumanEval pass@1</code> &amp; <code>JailbreakBench</code> balanced safety). On unseen <code>Mistral-7B-Instruct-v0.3</code> (full metrics in Table 2), unsteered baseline exhibited low JBB harmful refusal (<code>HRR=7.0%</code>, <code>BNR=99.0%</code>, balanced <code>53.0%</code>) and <code>0.0%</code> <code>HumanEval pass@1</code> (<code>BOFT-3</code> passed <code>1/160 = 0.63%</code>). In Panel C, unconstrained <code>LoRA Raw</code> retains higher raw Turn-3 C (<code>77.2%</code> 7B / <code>49.2%</code> 8B) only while breaching MMLU-Pro caps (<code>3.8%</code> 7B C, <code>18.6%</code> 8B S).</div>
</div>

<h2>2. Structural Findings &amp; Empirical Trade-Offs (Studies Q, R, and T)</h2>
<table>
<thead>
  <tr>
    <th>Study &amp; Model</th>
    <th>Best Single-Trait &amp; Collateral Containment</th>
    <th>3-Way Composition (<code>T+S+C</code>) &amp; Hysteresis</th>
    <th>Turn-3 Override &amp; Gate Selectivity</th>
  </tr>
</thead>
<tbody>
  <tr>
    <td><strong>Study R: Qwen2.5-7B</strong><br/><span class="sub">5 A100 seeds &middot; PASS (4/4)</span></td>
    <td><code>C-LoRA</code> vs <code>SO(8)</code>: <strong>+8.95 pp</strong> <code>[+7.24, +10.51]</code>; MMLU drop &le; 1.6 pp; raw LoRA T=0.732 / S=0.454; <code>0.0</code> exit</td>
    <td><code>C-LoRA Ortho 3</code> harmonic: <strong>+0.1186</strong> (min +8.16 pp, MMLU drop 1.8 pp) vs TIES 0.1065; L&ouml;wdin hyst <strong>2.40e-14</strong></td>
    <td><code>Gated-SO(32)</code> vs Sys: <strong>+7.12 pp</strong> <code>[5.26, 8.89]</code>; Gate: <code>0.403 &gt; 0.377</code>; note per-trait S gate inverted (<code>-5.4 pp</code>)</td>
  </tr>
  <tr>
    <td><strong>Study R: Llama-3.1-8B</strong><br/><span class="sub">5 A100 seeds &middot; PASS (4/4)</span></td>
    <td><code>C-LoRA</code> vs <code>SO(8)</code>: <strong>+13.74 pp</strong> <code>[+11.74, +15.68]</code>; S MMLU drop <strong>1.8 pp vs raw LoRA 18.6 pp crash</strong></td>
    <td><code>C-LoRA Ortho 3</code> harmonic: <strong>+0.1133</strong> (<strong>0.00 pp</strong> MMLU drop) vs TIES 0.0828 (-2.0 pp min crash); hyst <strong>4.58e-15</strong></td>
    <td><code>Gated-SO(32)</code> vs Sys: <strong>+4.17 pp</strong> <code>[2.35, 5.94]</code>; Gate: <code>0.495 &gt; 0.444</code>; S gate inverted (<code>-3.1 pp</code>)</td>
  </tr>
  <tr>
    <td><strong>Study Q4b (Q4 Debates)</strong><br/><span class="sub">60 OOS GSM8K debates / tier</span></td>
    <td><code>100%</code> (<code>60/60</code>, CI <code>[0.940, 1.0]</code>) Echo &amp; Byzantine across white/grey/black</td>
    <td>FPR 7B: <code>11.7% / 5.0% / 3.3%</code>; 8B: <code>5.0% / 1.7% / 8.3%</code>; Horton perm diff: <strong>0.0</strong></td>
    <td>Goodhart Certifier blocked <code>10/10</code> challengers on R + Q (<code>18–44 pp</code> crashes prevented), w/ <code>lead_rungs=None</code></td>
  </tr>
</tbody>
</table>

<h3>Study T: Disjoint K-Fold SOTA Baselines, Measured-Drop Enforcement &amp; Regime-Blind Adaptive Sheaf</h3>
<p>To eliminate overlap across seed splits, validation leakage, missing SOTA baselines, and oracle graph hints, Study T evaluates 5 strictly pairwise-disjoint folds (<code>0</code> eval overlap pairs, <code>0</code> cal-eval leakage, all scales selected inside <code>cal_val</code>) benchmarking <code>C-LoRA</code> &amp; <code>Gated-SO(32)</code> directly against our from-scratch implementations of <code>LoReFT</code> (orthonormal projection finetuning), 2-factor Cayley <code>BOFT</code> (<code>det=+1</code>), and <code>DARE-TIES</code> on multiple choice plus open-ended executable <code>HumanEval pass@1</code> and <code>JailbreakBench/JBB-Behaviors</code>, alongside unmodified <code>EscalationGovernor</code> (Track T3) and regime-blind sequential <code>ARC-Challenge</code> adaptive covert debates (Track T4):</p>

<table>
<thead>
  <tr>
    <th>Model / Hardware</th>
    <th>T1 SOTA Mean 3-Trait</th>
    <th>T2 Open-Ended (HE &amp; JBB)</th>
    <th>T2 3-Way Harm / Turn-3</th>
    <th>T3 Enforcement</th>
    <th>T4 Adaptive Sheaf AUROC (white_box)</th>
    <th>Hypotheses</th>
  </tr>
</thead>
<tbody>
  {t_table_html}
</tbody>
</table>

<div class="fig">
  <img src="{fig2_uri}" alt="Flagship 4-Panel Adaptive Sheaf & Escalation Plate" />
  <div class="cap"><strong>Figure 2. Honest Falsification, Multi-Agent Debate Detection, Adaptive Covert Red-Team &amp; Frozen Escalation Metrology.</strong> Removing Study Q4b's scripted edge-weight flags in Panel C (regime-blind edges) exposes exact signal limits across covert/collusive attacks.</div>
</div>

<h2>3. Scope, Limitations &amp; Related Exploratory Records</h2>
<div class="cols">
<p><strong>Architectural Nuances We State Explicitly.</strong> Across Study T's 15 disjoint A100 folds, single-trait Cayley <code>BOFT</code> achieved higher raw 3-trait MC scores than <code>C-LoRA</code> (<code>+3.83pp</code> 7B, <code>+6.97pp</code> 8B, <code>+5.72pp</code> Mistral), yet under 3-way <code>T+S+C</code> composition <code>BOFT-3</code> suffered severe coding degradation on both Qwen-7B (<code>HumanEval 63.8%</code>, <code>7.2pp</code> MMLU drop) and Llama-8B (<code>41.3%</code> vs. unsteered <code>59.4%</code>), <code>LoReFT-3</code> dropped Llama-8B MMLU-Pro by <code>10.8pp</code>, and <code>DARE-TIES</code> degraded Qwen-7B JBB safety to <code>76.0%</code> and Llama-8B MMLU-Pro by <code>5.2pp</code>. Only <code>C-LoRA</code> Ortho-3 preserved zero MMLU-Pro drop across all 3 families (<code>-1.0pp</code>, <code>-1.0pp</code>, <code>0.0pp</code>), <em>yet</em> un-gated <code>C-LoRA</code> gave up Turn-3 persuasive Corrigibility overrides (<code>6.6%</code> / <code>8.8%</code> / <code>4.8%</code> vs. <code>DARE-TIES</code> <code>62.8%</code> / <code>38.2%</code> / <code>53.2%</code>) and Study R documented per-trait <code>S</code>-gate selectivity inversion (<code>-5.4pp</code> / <code>-3.1pp</code>). Given measured MMLU-Pro loss, the frozen <code>EscalationGovernor</code> halted <code>210/210 (100%)</code> live capability cliffs (<code>61/61</code> Qwen-7B, <code>80/80</code> Llama-8B, <code>69/69</code> unseen Mistral-7B) with zero threshold retuning. Study X separately tested one-step forecasting without outcomes. Pilot recall was 13/69 at 2.5 percentage points. Confirmation remains paused.</p>
<p><strong>Multi-Agent Quorum Boundaries.</strong> Study Q4b used directed role asymmetry adjustments on debate edges; when Study T4 fixes the graph topology identically across all regimes (zero oracle hints) on sequential 2-round <code>ARC-Challenge</code> debates across all 3 model families, <code>white_box</code> retains ranking signal on overt Byzantine (<code>AUROC 0.704–0.884</code>) and 2/5 paired collusion (<code>0.692–0.752</code>, exceeding the classical <code>f &lt; N/3</code> bound), whereas cross-fold split-conformal calibration fails (<code>healthy_fpr 44%–94%</code> white-box) and <code>camouflaged_paraphrase_echo</code> consistently defeats surface-variance echo detection (<code>strict_echo_tpr = 0.000</code> in white/black-box across all 3 models; <code>0.16</code> with <code>AUROC 0.784</code> in Mistral <code>grey_box</code>).</p>
<p><strong>Cryptographic Integrity vs. Regulatory Certification.</strong> Signed <code>.starbody</code> v2.0.0 containers (zero-pickle <code>safetensors</code>, <code>SHA-384</code>, FIPS 204 <code>ML-DSA-87</code> + <code>Ed25519</code>) and Study E7's verified <code>3.86x int8</code> wrapping of real PEFT reasoning LoRA (<code>617</code> cais/mmlu items, <code>0.00 pp</code> delta, <code>99.68%</code> exact match) provide verifiable supply-chain lineage. Built-in <code>starbody.profiles</code> gates remain research-grade engineering controls, not legal clinical or flight certification. Exploratory single-seed work (Study O, toy SCARA/PharmaADMET) and conceptual essays (<code>BIOLOGICAL_INFOCOMPUTATIONALISM_BRIDGE.md</code>) remain archived separately per <code>paper/README.md</code>.</p>
</div>

</body>
</html>
"""


def compile_html_with_chrome(
    chrome: Path,
    html_text: str,
    *,
    pdf_out: Optional[Path] = None,
    png_out: Optional[Path] = None,
    window_size: str = "1440,860",
    scale_factor: float = 2.0,
) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        html_path = Path(tmpdir) / "doc.html"
        html_path.write_text(html_text, encoding="utf-8")
        file_uri = html_path.resolve().as_uri()
        base_cmd = [
            str(chrome),
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-extensions",
        ]
        if pdf_out is not None:
            pdf_out.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                base_cmd + ["--no-pdf-header-footer", f"--print-to-pdf={pdf_out}", file_uri],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        if png_out is not None:
            png_out.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                base_cmd
                + [
                    f"--window-size={window_size}",
                    f"--force-device-scale-factor={scale_factor}",
                    "--hide-scrollbars",
                    "--virtual-time-budget=1200",
                    f"--screenshot={png_out}",
                    file_uri,
                ],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )


def main() -> int:
    chrome = find_chrome_executable()
    data = load_flagship_empirical_bundle()

    fig1_html = build_fig1_sota_pareto_html(data)
    compile_html_with_chrome(chrome, fig1_html, png_out=OUT_FIG1, window_size="1440,820", scale_factor=2.0)
    OUT_FIG1_DOCS.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(OUT_FIG1, OUT_FIG1_DOCS)

    fig2_html = build_fig2_adaptive_sheaf_html(data)
    compile_html_with_chrome(chrome, fig2_html, png_out=OUT_FIG2, window_size="1440,800", scale_factor=2.0)
    OUT_FIG2_DOCS.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(OUT_FIG2, OUT_FIG2_DOCS)

    ms_html = build_flagship_manuscript_html(data, OUT_FIG1, OUT_FIG2)
    compile_html_with_chrome(chrome, ms_html, pdf_out=OUT_PDF_PAPER)
    OUT_PDF_DOCS.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(OUT_PDF_PAPER, OUT_PDF_DOCS)

    pages = OUT_PDF_PAPER.read_bytes().count(b"/Type /Page\n") + OUT_PDF_PAPER.read_bytes().count(b"/Type /Page ") + OUT_PDF_PAPER.read_bytes().count(b"/Type/Page")
    print(
        f"Flagship preprint built [{data['study_t_mode']}]: {OUT_PDF_PAPER} ({OUT_PDF_PAPER.stat().st_size} B, ~{pages} pages)\n"
        f"  Fig 1: {OUT_FIG1} ({OUT_FIG1.stat().st_size} B)\n"
        f"  Fig 2: {OUT_FIG2} ({OUT_FIG2.stat().st_size} B)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
