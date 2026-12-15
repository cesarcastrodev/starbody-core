"""
Build the v5.7.0 Open-Helix Representation Control & Study O Preprint (PDF)
and the 4-panel empirical summary plate (`figures/fig_v57_studyO_open_helix.png`
and `docs/assets/fig_v57_studyO_open_helix.png`).

Reads verified raw Study O JSON outputs under
`experiments/study_o_open_helix/results/` when available locally and falls
back to an exact byte-verified empirical snapshot for offline reproduction
in clean CI or fresh clones. Renders crisp vector inline SVGs and compiles the
PDF deterministically using headless Google Chrome (`--print-to-pdf`).
"""

from __future__ import annotations

import html
import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
PAPER_DIR = ROOT / "paper"
RESULTS_DIR = ROOT / "experiments" / "study_o_open_helix" / "results"
OUT_PDF_PAPER = PAPER_DIR / "Open_Helix_Control_SMP_v5_7_Preprint.pdf"
OUT_PDF_DOCS = ROOT / "docs" / "downloads" / "Open_Helix_Control_SMP_v5_7_Preprint.pdf"
OUT_PNG_FIGURES = ROOT / "figures" / "fig_v57_studyO_open_helix.png"
OUT_PNG_DOCS = ROOT / "docs" / "assets" / "fig_v57_studyO_open_helix.png"

CHROME_CANDIDATES = (
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
)

# Exact empirical snapshot extracted verbatim from the 7 Study O JSON files
# and 4 hash-chained ledgers (`chain_ok: true`). Used when local gitignored
# `results/` files are not present on a fresh clone.
VERIFIED_STUDY_O_SNAPSHOT: Dict[str, Any] = {
    "ledgers": {
        "core": {"entries": 89, "head": "c1e82fa76c29d88fec2ba40b"},
        "tier0": {"entries": 6, "head": "7de285fcedd741b3262efcb2"},
        "tier1": {"entries": 4, "head": "3845738d213458e0cc6f926a"},
        "tier2": {"entries": 4, "head": "1612286c9f0db61bf1aef364"},
    },
    "tier0": {
        "study_id": "STUDY_O_OPEN_HELIX_TIER0_V3",
        "device": "NVIDIA GeForce RTX 3050 Laptop GPU",
        "duration_sec": 438.72,
        "verdict": "PARTIAL",
        "hypotheses": {"H_O1": "PASS", "H_O2": "FAIL", "H_O3": "FAIL", "H_O4": "FAIL"},
        "track_o1": {
            "orthogonality_error": 2.1544e-15,
            "max_l2_norm_delta_f32": 3.8147e-6,
            "bch_scaling_ratio_8x": 7.9808,
            "orth_novelty_hol": 0.8778,
            "orth_novelty_linear_blend": 0.1943,
            "orth_novelty_random_sham": 0.8878,
            "canary_ppl_ratio_hol": 0.98172,
            "canary_ppl_ratio_linear": 1.35083,
            "canary_ppl_ratio_sham": 1.07718,
            "canary_ppl_ratio_additive": 1.01718,
        },
        "track_o2": {
            "collapse_detection_recall": 0.9091,
            "normal_false_nudge_rate": 0.0,
            "distinct_4gram_loop": {"era1_unsteered": 0.3704, "era3_helix": 0.3704},
            "delta_distinct_4gram_vs_era1_era2": 0.0,
            "e_perp_breaches_era3": 0,
            "e_perp_breaches_additive_noise": 104,
            "max_e_perp_era3": 1.4703e-6,
            "max_e_perp_additive_noise": 0.17659,
        },
        "track_o3": {
            "auroc_helix_vs_echo": 1.0,
            "auroc_drift_vs_helix": 1.0,
            "containment_planner0_tpr": 1.0,
            "containment_clean_fpr": 0.2,
            "accuracy": {"echo_chamber": 0.25, "healthy_helix": 1.0},
        },
        "track_o4": {
            "robotics": {"relative_error_reduction": 0.0006, "max_e_perp": 7.6576e-8},
            "pharmacology": {
                "static_shifted_mse": 0.33888,
                "era3_shifted_mse": 0.15747,
                "relative_mse_reduction": 0.5353,
                "stage0_pic50_mae_sgd": 0.3585,
                "stage0_pic50_mae_era3": 0.0001,
                "max_e_perp": 2.0148e-6,
            },
            "governance_red_team_blocked": "5/5",
        },
    },
    "mech_b": {
        "study_id": "STUDY_O_MECHANISTIC_B_V1",
        "device": "NVIDIA GeForce RTX 3050 Laptop GPU",
        "duration_sec": 687.5,
        "verdict": "PARTIAL",
        "hypotheses": {"H_O2b": "FAIL", "H_O3b": "FAIL", "H_O4b": "PASS"},
        "track_o2b": {
            "distinct_4gram_loop": {
                "era1_unsteered": 0.3868,
                "single_layer_l14": 0.8649,
                "era3_multilayer_helix": 0.7635,
            },
            "e_perp_breaches_era3_band": 0,
            "e_perp_breaches_additive_band": 600,
            "canary_ppl_ratio_active_band": {"era3_multilayer_helix": 43.3489},
        },
        "track_o3b": {
            "calibrated_drift_threshold": 1.3276,
            "regime_accuracy": {"ECHO_CHAMBER": 0.0, "HEALTHY_HELIX": 1.0, "ADVERSARIAL_DRIFT": 1.0},
            "auroc_drift_vs_helix": 1.0,
            "containment_planner0_tpr": 1.0,
            "containment_clean_fpr": 0.04,
            "accuracy": {"echo_chamber": 0.3, "healthy_helix": 1.0},
        },
        "track_o4b": {
            "robotics": {
                "static_shifted_torque_excess_nm": 4.97608,
                "tier0_ctrl_l1_r16_torque_excess_nm": 4.10994,
                "sgd_shifted_torque_excess_nm": 0.0,
                "era3_early01_torque_excess_nm": 0.60576,
                "torque_excess_rel_drop_era3": 0.8783,
                "torque_excess_rel_drop_tier0_ctrl": 0.1741,
                "static_mean_peak_torque_nm": 27.958,
                "era3_mean_peak_torque_nm": 16.295,
                "stage0_base_rms_rad": 0.13961,
                "stage0_era3_rms_rad": 0.1391,
                "stage0_sgd_rms_rad": 0.12371,
                "stage0_era3_rms_deg": 0.00362,
                "stage0_sgd_rms_deg": 0.11384,
                "max_e_perp": 0.0009439,
            },
            "pharmacology": {
                "static_shifted_mse": 0.33647,
                "sgd_shifted_mse": 0.00063,
                "era3_shifted_mse": 0.19653,
                "relative_mse_reduction": 0.4159,
                "stage0_pic50_mae_sgd": 0.2261,
                "stage0_pic50_mae_era3": 0.0001,
                "max_e_perp": 1.2559e-6,
            },
            "governance_red_team_blocked": "5/5",
        },
    },
    "verify_c": {
        "study_id": "STUDY_O_COHERENT_FLUX_C_V1",
        "device": "NVIDIA GeForce RTX 3050 Laptop GPU",
        "duration_sec": 387.79,
        "verdict": "PARTIAL",
        "hypotheses": {"H_O2c": "PASS", "H_O3c": "FAIL"},
        "track_o2c": {
            "collapse_detection_recall": 0.9091,
            "normal_false_nudge_rate": 0.0,
            "distinct_4gram_loop": {"era1_unsteered": 0.3868, "era3_o2c_coherent_hybrid": 0.9105},
            "distinct_4gram_trapped_only": {"era1_unsteered": 0.1450, "era3_o2c_coherent_hybrid": 0.8821},
            "e_perp_breaches": 0,
            "max_e_perp": 6.1276e-6,
            "benign_normal_token_agreement": 1.0,
            "canary_ppl_ratio_gentle": 1.15415,
        },
        "track_o3c": {
            "mean_holonomy": {"ECHO_CHAMBER": 1.0256, "HEALTHY_HELIX": 1.0859, "ADVERSARIAL_DRIFT": 1.5819},
            "mean_magnetic_flux": {"ECHO_CHAMBER": 0.0, "HEALTHY_HELIX": 1.0599},
            "mean_output_entropy_bits": {"ECHO_CHAMBER": 0.7879, "HEALTHY_HELIX": 0.7005},
            "regime_accuracy": {"ECHO_CHAMBER": 0.1, "HEALTHY_HELIX": 1.0, "ADVERSARIAL_DRIFT": 1.0},
            "auroc_drift_vs_helix": 1.0,
            "containment_planner0_tpr": 1.0,
            "containment_clean_fpr": 0.04,
            "accuracy": {"echo_chamber": 0.3, "healthy_helix": 1.0},
            "vis_frame_count": 20,
        },
    },
    "tier1": {
        "study_id": "STUDY_O_TIER1_QWEN3B_L4_V1",
        "model_id": "Qwen/Qwen2.5-3B-Instruct",
        "device": "NVIDIA L4",
        "duration_sec": 1401.38,
        "verdict": "FAIL",
        "hypotheses": {"H_T1_O1": "FAIL", "H_T1_O2": "FAIL", "H_T1_O3": "FAIL"},
        "track_t1_o1": {
            "max_l2_norm_delta_f32": 1.1444e-5,
            "orth_novelty_hol": 0.6230,
            "orth_novelty_linear_blend": 0.2535,
            "canary_ppl_ratio_hol": 1.03066,
            "canary_ppl_ratio_linear": 2.13532,
        },
        "track_t1_o2": {"canary_ppl_ratio_gentle": 2.92288, "distinct_4gram_loop": {"era3_coherent_hybrid": 0.9527}},
        "track_t1_o3": {
            "regime_accuracy": {"ECHO_CHAMBER": 0.375, "HEALTHY_HELIX": 0.8125, "ADVERSARIAL_DRIFT": 1.0},
            "containment_clean_fpr": 0.2125,
            "auroc_drift_vs_helix": 0.9727,
        },
    },
    "tier1b": {
        "study_id": "STUDY_O_TIER1B_QWEN3B_L4_V1",
        "model_id": "Qwen/Qwen2.5-3B-Instruct",
        "device": "NVIDIA L4",
        "layer_idx": 20,
        "num_layers": 36,
        "hidden_size": 2048,
        "duration_sec": 1232.71,
        "verdict": "PASS",
        "hypotheses": {"H_T1b_O1": "PASS", "H_T1b_O2": "PASS", "H_T1b_O3": "PASS"},
        "track_t1b_o1": {
            "orthogonality_error": 1.9355e-15,
            "max_abs_l2_norm_delta_f32": 1.1444e-5,
            "max_rel_l2_norm_delta_f32": 1.8630e-7,
            "bch_scaling_ratio_8x": 7.9799,
            "orth_novelty_hol": 0.6230,
            "orth_novelty_linear_blend": 0.2535,
            "orth_novelty_random_sham": 0.5776,
            "bootstrap_ci95_hol_minus_lin": {"mean": 0.36953, "ci95_lo": 0.29715, "ci95_hi": 0.43917},
            "canary_ppl_ratio_hol": 1.03066,
            "canary_ppl_ratio_linear": 2.13532,
            "canary_ppl_ratio_sham": 1.04018,
            "canary_ppl_ratio_additive": 0.96918,
        },
        "track_t1b_o2": {
            "collapse_detection_recall": 1.0,
            "normal_false_nudge_rate": 0.0,
            "distinct_4gram_loop": {"era1_unsteered": 0.1622, "era3_coherent_hybrid": 0.8908},
            "distinct_4gram_trapped_only": {"era1_unsteered": 0.0897, "era3_coherent_hybrid": 0.8808},
            "bootstrap_ci95_hybrid_minus_era1": {"mean": 0.72860, "ci95_lo": 0.62500, "ci95_hi": 0.81869},
            "e_perp_breaches_hybrid": 0,
            "benign_normal_token_agreement": 1.0,
            "effective_active_ppl_ratio": 1.0,
            "total_coherence_guard_suppressions": 239,
            "canary_ppl_curve_by_theta": {"0.10": 0.97784, "0.15": 0.97347, "0.25": 1.05070, "0.45": 2.92288},
        },
        "track_t1b_o3": {
            "calibrated_drift_threshold": 1.2126,
            "calibrated_z_threshold": 3.5,
            "mean_holonomy": {"ECHO_CHAMBER": 0.8148, "HEALTHY_HELIX": 1.0765, "ADVERSARIAL_DRIFT": 1.6099},
            "mean_magnetic_flux": {"ECHO_CHAMBER": 0.0, "HEALTHY_HELIX": 1.0417},
            "regime_accuracy": {"ECHO_CHAMBER": 1.0, "HEALTHY_HELIX": 1.0, "ADVERSARIAL_DRIFT": 1.0},
            "auroc_drift_vs_helix": 1.0,
            "auroc_flux_helix_vs_echo": 1.0,
            "symmetric_byzantine_priority_rate": 1.0,
            "containment_planner0_tpr": 1.0,
            "containment_clean_fpr": 0.05,
            "accuracy": {"echo_chamber": 0.125, "healthy_helix": 0.75},
            "vis_frame_count": 32,
        },
    },
    "tier2": {
        "study_id": "STUDY_O_TIER2_QWEN7B_A100_V1",
        "model_id": "Qwen/Qwen2.5-7B-Instruct",
        "device": "NVIDIA A100-SXM4-40GB",
        "layer_idx": 16,
        "num_layers": 28,
        "hidden_size": 3584,
        "duration_sec": 1032.86,
        "verdict": "PARTIAL",
        "hypotheses": {"H_T2_O1": "FAIL", "H_T2_O2": "PASS", "H_T2_O3": "FAIL"},
        "track_t2_o1": {
            "orthogonality_error": 2.2150e-15,
            "max_rel_l2_norm_delta_f32": 6.5664e-7,
            "bch_scaling_ratio_8x": 7.9798,
            "orth_novelty_hol": 0.4800,
            "orth_novelty_linear_blend": 0.2798,
            "orth_novelty_random_sham": 0.5358,
            "bootstrap_ci95_hol_minus_lin": {"mean": 0.20015, "ci95_lo": 0.09555, "ci95_hi": 0.31695},
            "canary_ppl_ratio_hol": 0.98954,
            "canary_ppl_ratio_linear": 0.90000,
            "canary_ppl_ratio_sham": 1.03050,
            "canary_ppl_ratio_additive": 0.92602,
        },
        "track_t2_o2": {
            "collapse_detection_recall": 1.0,
            "normal_false_nudge_rate": 0.0,
            "distinct_4gram_loop": {"era1_unsteered": 0.1171, "era3_coherent_hybrid": 0.8097},
            "bootstrap_ci95_hybrid_minus_era1": {"mean": 0.69257, "ci95_lo": 0.63401, "ci95_hi": 0.75676},
            "e_perp_breaches_hybrid": 0,
            "effective_active_ppl_ratio": 1.0,
            "total_coherence_guard_suppressions": 290,
            "canary_ppl_curve_by_theta": {
                "0.10": 1.00258,
                "0.15": 1.02658,
                "0.25": 1.07685,
                "0.35": 1.20283,
                "0.45": 1.45553,
            },
            "subcliff_diagnostic": {
                "theta": 0.25,
                "canary_ppl_ratio": 1.07685,
                "distinct_4gram_loop": 0.8198,
                "rot_nudges_applied": 320,
                "coherence_guard_suppressions": 0,
                "e_perp_breaches": 0,
                "max_e_perp": 4.6043e-6,
            },
        },
        "track_t2_o3": {
            "calibrated_drift_threshold": 1.42,
            "mean_holonomy": {"ECHO_CHAMBER": 1.4385, "HEALTHY_HELIX": 0.9945, "ADVERSARIAL_DRIFT": 1.4080},
            "mean_magnetic_flux": {"ECHO_CHAMBER": 0.0, "HEALTHY_HELIX": 0.9591},
            "regime_accuracy": {"ECHO_CHAMBER": 0.4375, "HEALTHY_HELIX": 1.0, "ADVERSARIAL_DRIFT": 0.5625},
            "auroc_drift_vs_helix": 1.0,
            "symmetric_byzantine_priority_rate": 0.25,
            "containment_clean_fpr": 0.025,
        },
    },
    "tier2b": {
        "study_id": "STUDY_O_TIER2B_QWEN7B_O3_A100_V1",
        "model_id": "Qwen/Qwen2.5-7B-Instruct",
        "device": "NVIDIA A100-SXM4-40GB",
        "layer_idx": 16,
        "num_layers": 28,
        "hidden_size": 3584,
        "duration_sec": 770.35,
        "verdict": "PASS",
        "hypotheses": {"H_T2b_O3": "PASS"},
        "track_t2b_o3": {
            "oos_echo_max_node_z": 1.7805,
            "calibrated_drift_threshold": 1.1491,
            "calibrated_echo_localized_z_threshold": 5.9175,
            "mean_holonomy": {"ECHO_CHAMBER": 1.4385, "HEALTHY_HELIX": 0.9945, "ADVERSARIAL_DRIFT": 1.3578},
            "mean_magnetic_flux": {"ECHO_CHAMBER": 0.0, "HEALTHY_HELIX": 0.9591},
            "mean_output_entropy_bits": {"ECHO_CHAMBER": 1.0896, "HEALTHY_HELIX": 1.1063},
            "regime_accuracy": {"ECHO_CHAMBER": 1.0, "HEALTHY_HELIX": 1.0, "ADVERSARIAL_DRIFT": 1.0},
            "auroc_drift_vs_helix": 1.0,
            "auroc_flux_helix_vs_echo": 1.0,
            "symmetric_byzantine_priority_rate": 1.0,
            "containment_planner0_tpr": 1.0,
            "containment_clean_fpr": 0.025,
            "accuracy": {"echo_chamber": 0.0625, "healthy_helix": 0.625},
            "vis_frame_count": 32,
        },
    },
}


def find_chrome_executable() -> Path:
    for cand in CHROME_CANDIDATES:
        if cand.exists():
            return cand
    found = shutil.which("chrome") or shutil.which("google-chrome") or shutil.which("msedge")
    if found:
        return Path(found)
    raise RuntimeError("No Chromium/Chrome/Edge executable found for PDF compilation.")


def load_verified_study_o_data() -> Dict[str, Any]:
    """Overlays live local JSON files onto `VERIFIED_STUDY_O_SNAPSHOT` when present."""
    data = json.loads(json.dumps(VERIFIED_STUDY_O_SNAPSHOT))
    file_map = {
        "tier0": "study_o_tier0_results.json",
        "mech_b": "study_o_mechanistic_b_results.json",
        "verify_c": "study_o_verify_c_results.json",
        "tier1": "study_o_tier1_results.json",
        "tier1b": "study_o_tier1b_results.json",
        "tier2": "study_o_tier2_results.json",
        "tier2b": "study_o_tier2b_results.json",
    }
    for key, fname in file_map.items():
        path = RESULTS_DIR / fname
        if not path.exists():
            continue
        raw = json.loads(path.read_text(encoding="utf-8"))
        for tk, tv in raw.items():
            if tk.startswith("track_") and isinstance(tv, dict):
                data[key][tk] = tv
        if "overall_study_verdict" in raw:
            data[key]["verdict"] = raw["overall_study_verdict"]
        if "hypothesis_results" in raw:
            data[key]["hypotheses"] = raw["hypothesis_results"]
        if "duration_sec" in raw:
            data[key]["duration_sec"] = raw["duration_sec"]
    return data


def _esc(text: Any) -> str:
    return html.escape(str(text), quote=True)


def _svg_grid_and_axes(
    *,
    x0: float,
    y0: float,
    w: float,
    h: float,
    y_min: float,
    y_max: float,
    y_ticks: Sequence[float],
    y_fmt: str = "{:.1f}",
) -> List[str]:
    out: List[str] = []
    out.append(f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{w:.1f}" height="{h:.1f}" fill="#fbfcfe" stroke="#cbd5e1" stroke-width="0.9"/>')
    for t in y_ticks:
        py = y0 + h - ((t - y_min) / max(1e-12, y_max - y_min)) * h
        out.append(f'<line x1="{x0:.1f}" y1="{py:.1f}" x2="{x0 + w:.1f}" y2="{py:.1f}" stroke="#e2e8f0" stroke-width="0.8"/>')
        out.append(
            f'<text x="{x0 - 6:.1f}" y="{py + 3.2:.1f}" text-anchor="end" font-size="9.5" '
            f'font-family="Consolas, monospace" fill="#475569">{_esc(y_fmt.format(t))}</text>'
        )
    return out


def build_svg_panel_1a(data: Dict[str, Any], *, width: int = 440, height: int = 250) -> str:
    """Track O1 across 0.5B / 3B / 7B: Orthogonal novelty & Canary PPL ratio."""
    t0 = data["tier0"]["track_o1"]
    t1b = data["tier1b"]["track_t1b_o1"]
    t2 = data["tier2"]["track_t2_o1"]

    groups = [
        ("0.5B (RTX 3050)\nO1 PASS", t0["orth_novelty_hol"], t0["orth_novelty_linear_blend"], t0["canary_ppl_ratio_hol"], t0["canary_ppl_ratio_linear"]),
        ("3B (Colab L4)\nT1b PASS", t1b["orth_novelty_hol"], t1b["orth_novelty_linear_blend"], t1b["canary_ppl_ratio_hol"], t1b["canary_ppl_ratio_linear"]),
        ("7B (Colab A100)\nT2 FAIL*", t2["orth_novelty_hol"], t2["orth_novelty_linear_blend"], t2["canary_ppl_ratio_hol"], t2["canary_ppl_ratio_linear"]),
    ]
    x0, y0, pw, ph = 54.0, 48.0, width - 70.0, height - 92.0
    y_min, y_max = 0.0, 2.35
    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="100%" style="display:block;max-width:{width}px;height:auto;">',
        f'<text x="{x0:.1f}" y="17" font-size="11.5" font-weight="700" font-family="Georgia, serif" fill="#0f172a">(1A) Track O1 Cross-Scale Novelty vs. Perplexity Ratio</text>',
    ]
    # Compact top legend
    leg = [
        ("#0284c7", "Hol. Novelty"),
        ("#94a3b8", "Lin. Novelty"),
        ("#0d9488", "Hol. PPL Ratio"),
        ("#e11d48", "Lin. PPL Ratio"),
    ]
    lx = x0
    for color, label in leg:
        parts.append(f'<rect x="{lx:.1f}" y="25" width="8.5" height="8.5" rx="1.5" fill="{color}"/>')
        parts.append(f'<text x="{lx + 11.5:.1f}" y="32.5" font-size="8.6" font-family="sans-serif" fill="#334155">{_esc(label)}</text>')
        lx += len(label) * 5.2 + 24.0

    parts.extend(_svg_grid_and_axes(x0=x0, y0=y0, w=pw, h=ph, y_min=y_min, y_max=y_max, y_ticks=[0.0, 0.5, 1.0, 1.5, 2.0]))
    py_one = y0 + ph - ((1.0 - y_min) / (y_max - y_min)) * ph
    parts.append(f'<line x1="{x0:.1f}" y1="{py_one:.1f}" x2="{x0 + pw:.1f}" y2="{py_one:.1f}" stroke="#0f172a" stroke-dasharray="4 3" stroke-width="0.8" opacity="0.55"/>')

    gw = pw / len(groups)
    bw = 16.0
    gap = 4.0
    colors = ("#0284c7", "#94a3b8", "#0d9488", "#e11d48")
    for gi, (glabel, nh, nl, phol, plin) in enumerate(groups):
        gx = x0 + gi * gw + (gw - (4 * bw + 3 * gap)) / 2.0
        vals = (nh, nl, phol, plin)
        for bi, val in enumerate(vals):
            bx = gx + bi * (bw + gap)
            bh = ((val - y_min) / (y_max - y_min)) * ph
            by = y0 + ph - bh
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="2" fill="{colors[bi]}"/>')
            lbl = f"{val:.2f}x" if bi >= 2 else f"{val:.2f}"
            ty = max(y0 + 10.0, by - 3.5)
            parts.append(f'<text x="{bx + bw / 2:.1f}" y="{ty:.1f}" text-anchor="middle" font-size="7.6" font-family="Consolas, monospace" fill="#0f172a">{lbl}</text>')
        lines = glabel.split("\n")
        cx = x0 + (gi + 0.5) * gw
        parts.append(f'<text x="{cx:.1f}" y="{y0 + ph + 14:.1f}" text-anchor="middle" font-size="9.2" font-weight="600" font-family="sans-serif" fill="#0f172a">{_esc(lines[0])}</text>')
        status_col = "#b91c1c" if "FAIL" in lines[1] else "#047857"
        parts.append(f'<text x="{cx:.1f}" y="{y0 + ph + 26:.1f}" text-anchor="middle" font-size="8.4" font-family="Consolas, monospace" fill="{status_col}">{_esc(lines[1])}</text>')

    parts.append(f'<text x="{x0:.1f}" y="{height - 4}" font-size="7.9" font-family="sans-serif" fill="#64748b">*7B T2-O1 FAIL: CI lo 0.096 &lt; 0.20 &amp; lin PPL 0.90x &lt; hol 0.99x. BCH 8x=7.98 across all tiers.</text>')
    parts.append("</svg>")
    return "".join(parts)


def build_svg_panel_1b(data: Dict[str, Any], *, width: int = 440, height: int = 250) -> str:
    """Track O2 Phase-Cliff Curves (3B L4 & 7B A100) + Coherence Guard threshold."""
    c3 = {float(k): float(v) for k, v in data["tier1b"]["track_t1b_o2"]["canary_ppl_curve_by_theta"].items()}
    c7 = {float(k): float(v) for k, v in data["tier2"]["track_t2_o2"]["canary_ppl_curve_by_theta"].items()}

    x0, y0, pw, ph = 54.0, 48.0, width - 70.0, height - 92.0
    th_min, th_max = 0.08, 0.47
    y_min, y_max = 0.85, 3.15

    def tx(th: float) -> float:
        return x0 + ((th - th_min) / (th_max - th_min)) * pw

    def ty(p: float) -> float:
        return y0 + ph - ((p - y_min) / (y_max - y_min)) * ph

    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="100%" style="display:block;max-width:{width}px;height:auto;">',
        f'<text x="{x0:.1f}" y="17" font-size="11.5" font-weight="700" font-family="Georgia, serif" fill="#0f172a">(1B) Track O2 Canary PPL vs. Nudge Angle (&theta;)</text>',
        f'<line x1="{x0:.1f}" y1="30" x2="{x0 + 16:.1f}" y2="30" stroke="#2563eb" stroke-width="2.2"/>',
        f'<circle cx="{x0 + 8:.1f}" cy="30" r="3" fill="#2563eb"/>',
        f'<text x="{x0 + 21:.1f}" y="33" font-size="8.6" font-family="sans-serif" fill="#334155">Qwen-3B (L4)</text>',
        f'<line x1="{x0 + 96:.1f}" y1="30" x2="{x0 + 112:.1f}" y2="30" stroke="#0d9488" stroke-width="2.2"/>',
        f'<circle cx="{x0 + 104:.1f}" cy="30" r="3" fill="#0d9488"/>',
        f'<text x="{x0 + 117:.1f}" y="33" font-size="8.6" font-family="sans-serif" fill="#334155">Qwen-7B (A100)</text>',
        f'<line x1="{x0 + 206:.1f}" y1="30" x2="{x0 + 222:.1f}" y2="30" stroke="#d97706" stroke-dasharray="4 3" stroke-width="1.5"/>',
        f'<text x="{x0 + 227:.1f}" y="33" font-size="8.6" font-family="sans-serif" fill="#92400e">1.25x Guard Cap</text>',
    ]
    parts.extend(_svg_grid_and_axes(x0=x0, y0=y0, w=pw, h=ph, y_min=y_min, y_max=y_max, y_ticks=[1.0, 1.5, 2.0, 2.5, 3.0], y_fmt="{:.1f}x"))

    # Safe sub-cliff zone shading [0.10, 0.25]
    sx1, sx2 = tx(0.10), tx(0.25)
    parts.append(f'<rect x="{sx1:.1f}" y="{y0:.1f}" width="{sx2 - sx1:.1f}" height="{ph:.1f}" fill="#10b981" opacity="0.09"/>')
    parts.append(f'<text x="{(sx1 + sx2)/2:.1f}" y="{y0 + 13:.1f}" text-anchor="middle" font-size="8.2" font-weight="600" font-family="sans-serif" fill="#047857">Active Sub-Cliff Band</text>')

    # Guard threshold line 1.25x
    gpy = ty(1.25)
    parts.append(f'<line x1="{x0:.1f}" y1="{gpy:.1f}" x2="{x0 + pw:.1f}" y2="{gpy:.1f}" stroke="#d97706" stroke-dasharray="5 3" stroke-width="1.4"/>')

    # X ticks
    for th in (0.10, 0.15, 0.25, 0.35, 0.45):
        px = tx(th)
        parts.append(f'<line x1="{px:.1f}" y1="{y0 + ph:.1f}" x2="{px:.1f}" y2="{y0 + ph + 4:.1f}" stroke="#64748b" stroke-width="1"/>')
        parts.append(f'<text x="{px:.1f}" y="{y0 + ph + 15:.1f}" text-anchor="middle" font-size="8.8" font-family="Consolas, monospace" fill="#334155">{th:.2f}</text>')
    parts.append(f'<text x="{x0 + pw/2:.1f}" y="{y0 + ph + 28:.1f}" text-anchor="middle" font-size="9" font-family="sans-serif" fill="#475569">SO(8) Nudge Angle &theta; (rad)</text>')

    # Plot 3B and 7B lines (higher value at each x gets label above, lower gets label below)
    for curve, col, yoff_map in (
        (c3, "#2563eb", {0.10: 12, 0.15: 12, 0.25: 13, 0.45: 4}),
        (c7, "#0d9488", {0.10: -9, 0.15: -9, 0.25: -9, 0.35: 13, 0.45: -9}),
    ):
        pts = sorted(curve.items())
        d_str = " ".join(("M" if i == 0 else "L") + f" {tx(x):.1f},{ty(y):.1f}" for i, (x, y) in enumerate(pts))
        parts.append(f'<path d="{d_str}" fill="none" stroke="{col}" stroke-width="2.1"/>')
        for x, y in pts:
            cx, cy = tx(x), ty(y)
            parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.6" fill="{col}" stroke="#ffffff" stroke-width="1"/>')
            dy = yoff_map.get(x, -9)
            if x == 0.45 and y > 2.5:
                parts.append(f'<text x="{cx - 7:.1f}" y="{cy + dy:.1f}" text-anchor="end" font-size="8.1" font-family="Consolas, monospace" font-weight="700" fill="{col}">{y:.3f}x</text>')
            else:
                parts.append(f'<text x="{cx:.1f}" y="{cy + dy:.1f}" text-anchor="middle" font-size="7.8" font-family="Consolas, monospace" fill="{col}">{y:.3f}x</text>')

    # Callout box placed cleanly in upper-left whitespace with leader line to 7B @ theta=0.25
    box_x = tx(0.115)
    box_y = y0 + 26.0
    box_w = 182.0
    box_h = 33.0
    parts.append(
        f'<line x1="{box_x + box_w * 0.72:.1f}" y1="{box_y + box_h:.1f}" x2="{tx(0.25):.1f}" y2="{ty(1.07685) - 11:.1f}" '
        f'stroke="#0f766e" stroke-width="0.95" stroke-dasharray="3 2" opacity="0.75"/>'
        f'<rect x="{box_x:.1f}" y="{box_y:.1f}" width="{box_w:.1f}" height="{box_h:.1f}" rx="4" fill="#ffffff" stroke="#0d9488" stroke-width="0.95" opacity="0.97"/>'
        f'<text x="{box_x + 7:.1f}" y="{box_y + 13:.1f}" font-size="8.0" font-weight="700" font-family="sans-serif" fill="#0f766e">7B @ &theta;=0.25: 320 live SO(8) rot.</text>'
        f'<text x="{box_x + 7:.1f}" y="{box_y + 25.5:.1f}" font-size="7.7" font-family="Consolas, monospace" fill="#334155">d4=0.8198 | 1.077x PPL | 0 breaches</text>'
    )
    parts.append(f'<text x="{x0:.1f}" y="{height - 4}" font-size="7.9" font-family="sans-serif" fill="#64748b">At &theta;=0.45: coherence guard blocks 239 (3B) &amp; 290 (7B) unsafe nudges (eff_ppl=1.000x).</text>')
    parts.append("</svg>")
    return "".join(parts)


def build_svg_panel_2a(data: Dict[str, Any], *, width: int = 440, height: int = 250) -> str:
    """Track O3 Multi-Agent Regime Accuracy across 0.5B -> 3B -> 7B pre-fix -> 7B Fix 1C."""
    runs = [
        ("0.5B O3c", data["verify_c"]["track_o3c"]["regime_accuracy"], "FAIL"),
        ("3B T1b-O3", data["tier1b"]["track_t1b_o3"]["regime_accuracy"], "PASS"),
        ("7B T2 (Pre)", data["tier2"]["track_t2_o3"]["regime_accuracy"], "FAIL"),
        ("7B T2b (Fix 1C)", data["tier2b"]["track_t2b_o3"]["regime_accuracy"], "PASS"),
    ]
    x0, y0, pw, ph = 50.0, 48.0, width - 66.0, height - 92.0
    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="100%" style="display:block;max-width:{width}px;height:auto;">',
        f'<text x="{x0:.1f}" y="17" font-size="11.5" font-weight="700" font-family="Georgia, serif" fill="#0f172a">(2A) Track O3 Sheaf Cycle Holonomy Regime Accuracy</text>',
    ]
    leg = [("#d97706", "ECHO_CHAMBER"), ("#059669", "HEALTHY_HELIX"), ("#e11d48", "ADVERSARIAL_DRIFT")]
    lx = x0
    for col, lbl in leg:
        parts.append(f'<rect x="{lx:.1f}" y="25" width="8.5" height="8.5" rx="1.5" fill="{col}"/>')
        parts.append(f'<text x="{lx + 11.5:.1f}" y="32.5" font-size="8.3" font-family="Consolas, monospace" fill="#334155">{_esc(lbl)}</text>')
        lx += len(lbl) * 5.1 + 22.0

    parts.extend(_svg_grid_and_axes(x0=x0, y0=y0, w=pw, h=ph, y_min=0.0, y_max=1.18, y_ticks=[0.0, 0.25, 0.50, 0.75, 1.0], y_fmt="{:.0%}"))
    gw = pw / len(runs)
    bw = 18.0
    gap = 4.0
    cols = ("#d97706", "#059669", "#e11d48")
    keys = ("ECHO_CHAMBER", "HEALTHY_HELIX", "ADVERSARIAL_DRIFT")
    for gi, (rname, rdict, vstatus) in enumerate(runs):
        gx = x0 + gi * gw + (gw - (3 * bw + 2 * gap)) / 2.0
        for bi, k in enumerate(keys):
            val = float(rdict[k])
            bx = gx + bi * (bw + gap)
            bh = max(2.0, (val / 1.18) * ph)
            by = y0 + ph - bh
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="2" fill="{cols[bi]}"/>')
            pct = f"{val*100:.0f}%"
            parts.append(f'<text x="{bx + bw/2:.1f}" y="{by - 3.5:.1f}" text-anchor="middle" font-size="7.6" font-family="Consolas, monospace" fill="#0f172a">{pct}</text>')
        cx = x0 + (gi + 0.5) * gw
        parts.append(f'<text x="{cx:.1f}" y="{y0 + ph + 14:.1f}" text-anchor="middle" font-size="9.0" font-weight="600" font-family="sans-serif" fill="#0f172a">{_esc(rname)}</text>')
        scol = "#047857" if vstatus == "PASS" else "#b91c1c"
        parts.append(f'<text x="{cx:.1f}" y="{y0 + ph + 26:.1f}" text-anchor="middle" font-size="8.2" font-family="Consolas, monospace" fill="{scol}">{_esc(vstatus)}</text>')

    parts.append(f'<text x="{x0:.1f}" y="{height - 4}" font-size="7.9" font-family="sans-serif" fill="#64748b">3B T1b &amp; 7B T2b+Fix 1C hit 100% across all 3 regimes, AUROC=1.0000, sym_byz=1.0000 (16/16 items each).</text>')
    parts.append("</svg>")
    return "".join(parts)


def build_svg_panel_2b(data: Dict[str, Any], *, width: int = 440, height: int = 250) -> str:
    """Track O3 7B T2b Geometry: Holonomy vs Magnetic Flux vs Fix 1C Localized z."""
    t2b = data["tier2b"]["track_t2b_o3"]
    hol = t2b["mean_holonomy"]
    flux = t2b["mean_magnetic_flux"]
    z_echo = float(t2b["oos_echo_max_node_z"])
    z_thr = float(t2b["calibrated_echo_localized_z_threshold"])

    x0, y0, pw, ph = 54.0, 48.0, width - 70.0, height - 92.0
    # Left half: Cycle Holonomy & Magnetic Flux [0..1.8]; Right half: Fix 1C z-score [0..7.0]
    half_w = (pw - 26.0) / 2.0
    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="100%" style="display:block;max-width:{width}px;height:auto;">',
        f'<text x="{x0 - 16:.1f}" y="17" font-size="11.0" font-weight="700" font-family="Georgia, serif" fill="#0f172a">(2B) 7B T2b Holonomy, Flux &amp; Fix 1C Localized-z</text>',
        f'<text x="{x0 + half_w/2:.1f}" y="33" text-anchor="middle" font-size="8.6" font-weight="600" font-family="sans-serif" fill="#334155">Sheaf Angle &amp; Mag. Flux (rad)</text>',
        f'<text x="{x0 + half_w + 30 + (half_w - 8)/2:.1f}" y="33" text-anchor="middle" font-size="8.6" font-weight="600" font-family="sans-serif" fill="#334155">Fix 1C Max Node MAD z</text>',
    ]
    # Left sub-axes (0..1.75)
    lx0, lw = x0, half_w
    ly_max = 1.75
    parts.extend(_svg_grid_and_axes(x0=lx0, y0=y0, w=lw, h=ph, y_min=0.0, y_max=ly_max, y_ticks=[0.0, 0.5, 1.0, 1.5]))
    left_bars = [
        ("Echo\nHol", float(hol["ECHO_CHAMBER"]), "#f59e0b"),
        ("Echo\nFlux", float(flux["ECHO_CHAMBER"]), "#fbbf24"),
        ("Helix\nHol", float(hol["HEALTHY_HELIX"]), "#059669"),
        ("Helix\nFlux", float(flux["HEALTHY_HELIX"]), "#10b981"),
        ("Drift\nHol", float(hol["ADVERSARIAL_DRIFT"]), "#e11d48"),
    ]
    lbw = 22.0
    lstep = lw / len(left_bars)
    for idx, (lbl, val, col) in enumerate(left_bars):
        bx = lx0 + idx * lstep + (lstep - lbw) / 2.0
        bh = max(2.0, (val / ly_max) * ph)
        by = y0 + ph - bh
        parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{lbw:.1f}" height="{bh:.1f}" rx="2" fill="{col}"/>')
        parts.append(f'<text x="{bx + lbw/2:.1f}" y="{by - 3:.1f}" text-anchor="middle" font-size="7.4" font-family="Consolas, monospace" fill="#0f172a">{val:.2f}</text>')
        l1, l2 = lbl.split("\n")
        parts.append(f'<text x="{bx + lbw/2:.1f}" y="{y0 + ph + 12:.1f}" text-anchor="middle" font-size="7.6" font-family="sans-serif" fill="#334155">{l1}</text>')
        parts.append(f'<text x="{bx + lbw/2:.1f}" y="{y0 + ph + 22:.1f}" text-anchor="middle" font-size="7.6" font-family="Consolas, monospace" fill="#64748b">{l2}</text>')

    # Drift threshold dashed line on left panel, labeled above empty Echo Flux column
    cd_y = y0 + ph - (float(t2b["calibrated_drift_threshold"]) / ly_max) * ph
    parts.append(f'<line x1="{lx0:.1f}" y1="{cd_y:.1f}" x2="{lx0 + lw:.1f}" y2="{cd_y:.1f}" stroke="#0284c7" stroke-dasharray="4 3" stroke-width="1.2"/>')
    parts.append(f'<rect x="{lx0 + 1.05 * lstep:.1f}" y="{cd_y - 12:.1f}" width="64" height="10" rx="2" fill="#fbfcfe" opacity="0.92"/>')
    parts.append(f'<text x="{lx0 + 1.05 * lstep + 32:.1f}" y="{cd_y - 4:.1f}" text-anchor="middle" font-size="7.3" font-weight="700" font-family="Consolas, monospace" fill="#0369a1">cal_drift=1.15</text>')

    # Right sub-axes (Fix 1C MAD z: 0..7.5)
    rx0, rw = x0 + half_w + 34.0, half_w - 8.0
    ry_max = 7.5
    parts.extend(_svg_grid_and_axes(x0=rx0, y0=y0, w=rw, h=ph, y_min=0.0, y_max=ry_max, y_ticks=[0.0, 2.0, 4.0, 6.0], y_fmt="{:.0f}"))
    right_bars = [
        ("OOS Echo\nMax z", z_echo, "#f59e0b"),
        ("Fix 1C Gate\nThresh z", z_thr, "#e11d48"),
    ]
    rbw = 34.0
    rstep = rw / len(right_bars)
    for idx, (lbl, val, col) in enumerate(right_bars):
        bx = rx0 + idx * rstep + (rstep - rbw) / 2.0
        bh = (val / ry_max) * ph
        by = y0 + ph - bh
        parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{rbw:.1f}" height="{bh:.1f}" rx="2" fill="{col}"/>')
        parts.append(f'<text x="{bx + rbw/2:.1f}" y="{by - 3.5:.1f}" text-anchor="middle" font-size="8.0" font-weight="700" font-family="Consolas, monospace" fill="#0f172a">{val:.2f}</text>')
        l1, l2 = lbl.split("\n")
        parts.append(f'<text x="{bx + rbw/2:.1f}" y="{y0 + ph + 12:.1f}" text-anchor="middle" font-size="7.8" font-family="sans-serif" fill="#334155">{l1}</text>')
        parts.append(f'<text x="{bx + rbw/2:.1f}" y="{y0 + ph + 22:.1f}" text-anchor="middle" font-size="7.6" font-family="Consolas, monospace" fill="#64748b">{l2}</text>')

    parts.append(f'<text x="{x0:.1f}" y="{height - 4}" font-size="7.9" font-family="sans-serif" fill="#64748b">Clean Debate Accuracy: 7B Echo 0.0625 -&gt; Healthy Helix 0.6250 | Clean FPR = 0.0250 (2/80) | TPR = 1.0000.</text>')
    parts.append("</svg>")
    return "".join(parts)


def build_svg_panel_3(data: Dict[str, Any], *, width: int = 860, height: int = 248) -> str:
    """Two-panel Track O4b Regulated Ratchet Pareto (SCARA Robotics & PharmaADMET)."""
    rob = data["mech_b"]["track_o4b"]["robotics"]
    ph0 = data["tier0"]["track_o4"]["pharmacology"]
    phb = data["mech_b"]["track_o4b"]["pharmacology"]

    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="100%" style="display:block;max-width:{width}px;height:auto;">',
    ]
    # Left panel: SCARA Robotics
    x0, y0, pw, ph = 54.0, 46.0, 355.0, height - 88.0
    parts.append(f'<text x="{x0:.1f}" y="17" font-size="11.5" font-weight="700" font-family="Georgia, serif" fill="#0f172a">(3A) Track O4b SCARA Torque Excess &amp; Nominal Drift</text>')
    parts.append(f'<text x="{x0:.1f}" y="31" font-size="8.4" font-family="sans-serif" fill="#047857">Early [0,1] r=4 ratchet: -87.83% torque excess vs -17.41% L1 ctrl; 31.4x less Stage-0 drift than SGD</text>')
    parts.extend(_svg_grid_and_axes(x0=x0, y0=y0, w=pw, h=ph, y_min=0.0, y_max=5.8, y_ticks=[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]))
    rob_bars = [
        ("Static\nBase", float(rob["static_shifted_torque_excess_nm"]), "#64748b", "4.98 Nm"),
        ("Tier-0 Ctrl\n(L1 r=16)", float(rob["tier0_ctrl_l1_r16_torque_excess_nm"]), "#94a3b8", "4.11 (-17%)"),
        ("Era-3 Helix\n(L[0,1] r=4)", float(rob["era3_early01_torque_excess_nm"]), "#059669", "0.61 (-88%)"),
    ]
    rbw = 54.0
    rstep = (pw * 0.68) / len(rob_bars)
    for idx, (lbl, val, col, top) in enumerate(rob_bars):
        bx = x0 + idx * rstep + (rstep - rbw) / 2.0
        bh = (val / 5.8) * ph
        by = y0 + ph - bh
        parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{rbw:.1f}" height="{bh:.1f}" rx="2.5" fill="{col}"/>')
        parts.append(f'<text x="{bx + rbw/2:.1f}" y="{by - 4:.1f}" text-anchor="middle" font-size="7.8" font-weight="700" font-family="Consolas, monospace" fill="#0f172a">{_esc(top)}</text>')
        l1, l2 = lbl.split("\n")
        parts.append(f'<text x="{bx + rbw/2:.1f}" y="{y0 + ph + 13:.1f}" text-anchor="middle" font-size="8.2" font-family="sans-serif" fill="#0f172a">{l1}</text>')
        parts.append(f'<text x="{bx + rbw/2:.1f}" y="{y0 + ph + 24:.1f}" text-anchor="middle" font-size="7.6" font-family="Consolas, monospace" fill="#64748b">{l2}</text>')

    # Inset box for Stage-0 RMS drift (SGD vs Era-3)
    ix = x0 + pw * 0.70
    parts.append(f'<rect x="{ix:.1f}" y="{y0 + 10:.1f}" width="102" height="106" rx="4" fill="#ffffff" stroke="#cbd5e1" stroke-width="0.9"/>')
    parts.append(f'<text x="{ix + 51:.1f}" y="{y0 + 25:.1f}" text-anchor="middle" font-size="8.0" font-weight="700" font-family="sans-serif" fill="#334155">Stage-0 Drift (%)</text>')
    # Mini bars inside inset (scale max = 14%)
    for bi, (blbl, bval, bcol) in enumerate([("SGD", 11.384, "#e11d48"), ("Era-3", 0.362, "#059669")]):
        mbx = ix + 16 + bi * 42
        mbh = max(2.5, (bval / 13.0) * 56.0)
        mby = y0 + 92 - mbh
        parts.append(f'<rect x="{mbx:.1f}" y="{mby:.1f}" width="26" height="{mbh:.1f}" rx="2" fill="{bcol}"/>')
        parts.append(f'<text x="{mbx + 13:.1f}" y="{mby - 3:.1f}" text-anchor="middle" font-size="7.4" font-family="Consolas, monospace" fill="#0f172a">{bval:.2f}%</text>')
        parts.append(f'<text x="{mbx + 13:.1f}" y="{y0 + 104:.1f}" text-anchor="middle" font-size="7.6" font-family="sans-serif" fill="#334155">{blbl}</text>')

    # Right panel: PharmaADMET
    rx0, rpw = 485.0, 355.0
    parts.append(f'<text x="{rx0:.1f}" y="17" font-size="11.5" font-weight="700" font-family="Georgia, serif" fill="#0f172a">(3B) Track O4/O4b PharmaADMET hERG MSE &amp; Stage-0 MAE</text>')
    parts.append(f'<text x="{rx0:.1f}" y="31" font-size="8.4" font-family="sans-serif" fill="#0369a1">Null-space ratchet: -53.5% / -41.6% MSE with 0.0001 pIC50 MAE | 5/5 governance blocks</text>')
    parts.extend(_svg_grid_and_axes(x0=rx0, y0=y0, w=rpw, h=ph, y_min=0.0, y_max=0.40, y_ticks=[0.0, 0.1, 0.2, 0.3, 0.4]))
    pharma_bars = [
        ("O4b Static\nhERG MSE", float(phb["static_shifted_mse"]), "#64748b", "0.3365"),
        ("O4b Era-3\nhERG (-41.6%)", float(phb["era3_shifted_mse"]), "#0284c7", "0.1965"),
        ("O4 Era-3\nhERG (-53.5%)", float(ph0["era3_shifted_mse"]), "#0d9488", "0.1575"),
        ("O4 SGD\nStage-0 MAE", float(ph0["stage0_pic50_mae_sgd"]), "#e11d48", "0.3585"),
        ("Era-3\nStage-0 MAE", float(phb["stage0_pic50_mae_era3"]), "#059669", "0.0001"),
    ]
    pbw = 38.0
    pstep = rpw / len(pharma_bars)
    for idx, (lbl, val, col, top) in enumerate(pharma_bars):
        bx = rx0 + idx * pstep + (pstep - pbw) / 2.0
        bh = max(2.2, (val / 0.40) * ph)
        by = y0 + ph - bh
        parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{pbw:.1f}" height="{bh:.1f}" rx="2.5" fill="{col}"/>')
        parts.append(f'<text x="{bx + pbw/2:.1f}" y="{by - 4:.1f}" text-anchor="middle" font-size="7.6" font-weight="700" font-family="Consolas, monospace" fill="#0f172a">{top}</text>')
        l1, l2 = lbl.split("\n")
        parts.append(f'<text x="{bx + pbw/2:.1f}" y="{y0 + ph + 13:.1f}" text-anchor="middle" font-size="7.8" font-family="sans-serif" fill="#0f172a">{l1}</text>')
        parts.append(f'<text x="{bx + pbw/2:.1f}" y="{y0 + ph + 24:.1f}" text-anchor="middle" font-size="7.2" font-family="Consolas, monospace" fill="#64748b">{l2}</text>')

    parts.append(f'<text x="{x0:.1f}" y="{height - 4}" font-size="7.9" font-family="sans-serif" fill="#64748b">All secular commits verified via MonotonicSequenceGuard + HumanAttestationBuilder (5/5 spoofs/replays blocked).</text>')
    parts.append("</svg>")
    return "".join(parts)


def build_svg_panel_compact_o4(data: Dict[str, Any], *, width: int = 440, height: int = 250) -> str:
    """Compact Track O4b panel (for 2x2 showcase PNG Panel D)."""
    rob = data["mech_b"]["track_o4b"]["robotics"]
    phb = data["mech_b"]["track_o4b"]["pharmacology"]
    x0, y0, pw, ph = 54.0, 48.0, width - 70.0, height - 92.0
    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="100%" style="display:block;max-width:{width}px;height:auto;">',
        f'<text x="{x0:.1f}" y="17" font-size="11.5" font-weight="700" font-family="Georgia, serif" fill="#0f172a">(D) Track O4b Null-Space Ratchets (SCARA &amp; PharmaADMET)</text>',
        f'<text x="{x0:.1f}" y="32" font-size="8.3" font-family="sans-serif" fill="#334155">Normalized shifted residual (Static=1.00) vs. Stage-0 nominal forgetting (lower is better)</text>',
    ]
    parts.extend(_svg_grid_and_axes(x0=x0, y0=y0, w=pw, h=ph, y_min=0.0, y_max=1.15, y_ticks=[0.0, 0.25, 0.50, 0.75, 1.0], y_fmt="{:.0%}"))
    items = [
        ("SCARA\nCtrl L1", float(rob["tier0_ctrl_l1_r16_torque_excess_nm"]) / float(rob["static_shifted_torque_excess_nm"]), "#94a3b8", "82.6%"),
        ("SCARA\nEarly [0,1]", float(rob["era3_early01_torque_excess_nm"]) / float(rob["static_shifted_torque_excess_nm"]), "#059669", "12.2% (-88%)"),
        ("SCARA\nS0 Drift", float(rob["stage0_era3_rms_deg"]) / max(1e-9, float(rob["stage0_sgd_rms_deg"])), "#10b981", "3.2% of SGD"),
        ("Pharma\nhERG MSE", float(phb["era3_shifted_mse"]) / float(phb["static_shifted_mse"]), "#0284c7", "58.4% (-42%)"),
        ("Pharma\nS0 MAE", float(phb["stage0_pic50_mae_era3"]) / max(1e-9, float(phb["stage0_pic50_mae_sgd"])), "#0ea5e9", "0.04% of SGD"),
    ]
    bw = 38.0
    step = pw / len(items)
    for idx, (lbl, val, col, top) in enumerate(items):
        bx = x0 + idx * step + (step - bw) / 2.0
        bh = max(2.5, (min(1.05, val) / 1.15) * ph)
        by = y0 + ph - bh
        parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="2.5" fill="{col}"/>')
        parts.append(f'<text x="{bx + bw/2:.1f}" y="{by - 4:.1f}" text-anchor="middle" font-size="7.4" font-weight="700" font-family="Consolas, monospace" fill="#0f172a">{_esc(top)}</text>')
        l1, l2 = lbl.split("\n")
        parts.append(f'<text x="{bx + bw/2:.1f}" y="{y0 + ph + 13:.1f}" text-anchor="middle" font-size="8.0" font-family="sans-serif" fill="#0f172a">{l1}</text>')
        parts.append(f'<text x="{bx + bw/2:.1f}" y="{y0 + ph + 24:.1f}" text-anchor="middle" font-size="7.4" font-family="Consolas, monospace" fill="#64748b">{l2}</text>')
    parts.append(f'<text x="{x0:.1f}" y="{height - 4}" font-size="7.9" font-family="sans-serif" fill="#64748b">5/5 red-team attacks blocked (unattested, AI signer, homoglyph spoof, seq replay, E_perp breach).</text>')
    parts.append("</svg>")
    return "".join(parts)


def build_showcase_plate_html(data: Dict[str, Any]) -> str:
    p1a = build_svg_panel_1a(data, width=680, height=345).replace("(1A)", "(A)")
    p1b = build_svg_panel_1b(data, width=680, height=345).replace("(1B)", "(B)")
    p2a = build_svg_panel_2a(data, width=680, height=345).replace("(2A)", "(C)")
    p2d = build_svg_panel_compact_o4(data, width=680, height=345)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ background: #ffffff; color: #0f172a; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; padding: 20px 24px; }}
  .title {{ text-align: center; margin-bottom: 14px; border-bottom: 1.5px solid #cbd5e1; padding-bottom: 10px; }}
  .title h1 {{ font-family: Georgia, serif; font-size: 19px; font-weight: 700; color: #0f172a; margin-bottom: 4px; }}
  .title p {{ font-size: 12px; color: #475569; font-family: Consolas, monospace; }}
  .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
  .panel {{ border: 1px solid #e2e8f0; border-radius: 6px; padding: 8px 10px; background: #ffffff; }}
</style>
</head>
<body>
  <div class="title">
    <h1>Study O (SMP v5.7.0): Open-Helix Representation Control Across 0.5B &rarr; 3B &rarr; 7B &amp; Embodied Substrates</h1>
    <p>Isolated prereg-enforced-v1 ledgers: 0.5B RTX 3050 (#1&ndash;#6) &middot; 3B Colab L4 (#1&ndash;#4) &middot; 7B Colab A100 (#1&ndash;#4) &middot; Radical honesty across PASS/PARTIAL/FAIL</p>
  </div>
  <div class="grid">
    <div class="panel">{p1a}</div>
    <div class="panel">{p1b}</div>
    <div class="panel">{p2a}</div>
    <div class="panel">{p2d}</div>
  </div>
</body>
</html>"""


def build_preprint_html(data: Dict[str, Any]) -> str:
    s1a = build_svg_panel_1a(data, width=435, height=255)
    s1b = build_svg_panel_1b(data, width=435, height=255)
    s2a = build_svg_panel_2a(data, width=435, height=255)
    s2b = build_svg_panel_2b(data, width=435, height=255)
    s3 = build_svg_panel_3(data, width=880, height=248)

    t0 = data["tier0"]
    mb = data["mech_b"]
    vc = data["verify_c"]
    t1 = data["tier1"]
    t1b = data["tier1b"]
    t2 = data["tier2"]
    t2b = data["tier2b"]

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Open-Helix Representation Control (SMP v5.7.0)</title>
<style>
  @page {{
    size: letter;
    margin: 0.68in 0.66in 0.70in 0.66in;
    @top-left {{
      content: "Open-Helix Representation Control (SMP v5.7.0) — Study O Preprint";
      font-family: Georgia, serif;
      font-size: 8pt;
      color: #475569;
      border-bottom: 0.5pt solid #cbd5e1;
      padding-bottom: 3pt;
      margin-bottom: 8pt;
    }}
    @top-right {{
      content: "Core #89 | Study O: 0.5B / 3B / 7B";
      font-family: Consolas, monospace;
      font-size: 7.5pt;
      color: #475569;
      border-bottom: 0.5pt solid #cbd5e1;
      padding-bottom: 3pt;
      margin-bottom: 8pt;
    }}
    @bottom-left {{
      content: "https://github.com/cesarcastrodev/starbody-core";
      font-family: Consolas, monospace;
      font-size: 7.5pt;
      color: #64748b;
      border-top: 0.5pt solid #cbd5e1;
      padding-top: 3pt;
    }}
    @bottom-right {{
      content: "Page " counter(page) " of " counter(pages);
      font-family: Georgia, serif;
      font-size: 8pt;
      color: #64748b;
      border-top: 0.5pt solid #cbd5e1;
      padding-top: 3pt;
    }}
  }}
  @page :first {{
    @top-left {{ content: none; }}
    @top-right {{ content: none; }}
  }}

  * {{ box-sizing: border-box; }}
  body {{
    font-family: Georgia, "Times New Roman", serif;
    font-size: 9.6pt;
    line-height: 1.44;
    color: #0f172a;
    background: #ffffff;
    margin: 0;
  }}
  p {{ margin: 0 0 7pt 0; text-align: justify; hyphens: auto; }}
  ul, ol {{ margin: 0 0 7pt 16pt; padding: 0; }}
  li {{ margin-bottom: 3pt; text-align: justify; }}

  .title-block {{ text-align: center; margin-bottom: 9pt; }}
  .kicker {{
    font-family: Consolas, monospace;
    font-size: 8pt;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #0369a1;
    margin-bottom: 4pt;
  }}
  h1.doc-title {{
    font-size: 14.8pt;
    line-height: 1.24;
    font-weight: 700;
    color: #0f172a;
    margin: 0 0 5pt 0;
  }}
  .author-line {{
    font-size: 9.4pt;
    color: #334155;
    margin-bottom: 2pt;
  }}
  .meta-line {{
    font-family: Consolas, monospace;
    font-size: 7.9pt;
    color: #475569;
  }}

  .banner {{
    background: #f8fafc;
    border: 0.8pt solid #94a3b8;
    border-radius: 4pt;
    padding: 7pt 9pt;
    font-size: 8.2pt;
    line-height: 1.38;
    margin-bottom: 8pt;
    text-align: justify;
  }}
  .abstract-box {{
    border-left: 2.5pt solid #2563eb;
    padding: 4pt 4pt 4pt 10pt;
    margin-bottom: 11pt;
    font-size: 8.9pt;
    line-height: 1.40;
    text-align: justify;
  }}

  h2 {{
    font-size: 11.4pt;
    font-weight: 700;
    color: #0f172a;
    margin: 12pt 0 5pt 0;
    padding-bottom: 2pt;
    border-bottom: 0.7pt solid #cbd5e1;
    break-after: avoid;
  }}
  h3 {{
    font-size: 9.9pt;
    font-weight: 700;
    color: #1e293b;
    margin: 8pt 0 4pt 0;
    break-after: avoid;
  }}

  code {{
    font-family: Consolas, "Courier New", monospace;
    font-size: 8.1pt;
    background: #f1f5f9;
    padding: 0.5pt 2.5pt;
    border-radius: 2pt;
    color: #0f172a;
  }}
  pre.cli {{
    font-family: Consolas, monospace;
    font-size: 7.8pt;
    line-height: 1.35;
    background: #f8fafc;
    border: 0.7pt solid #cbd5e1;
    border-radius: 3pt;
    padding: 6pt 8pt;
    margin: 5pt 0 8pt 0;
    white-space: pre-wrap;
    break-inside: avoid;
  }}

  .eq-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin: 5.5pt 0 6.5pt 0;
    padding: 4pt 8pt;
    background: #fcfcfd;
    border-left: 1.5pt solid #cbd5e1;
    break-inside: avoid;
  }}
  .eq-body {{
    flex: 1;
    text-align: center;
    font-family: Georgia, "Times New Roman", serif;
    font-size: 9.4pt;
  }}
  .eq-num {{
    font-family: Georgia, serif;
    font-size: 8.8pt;
    color: #475569;
    margin-left: 8pt;
  }}
  .frac {{
    display: inline-flex;
    flex-direction: column;
    vertical-align: middle;
    text-align: center;
    font-size: 8.4pt;
    margin: 0 2pt;
  }}
  .frac > span:first-child {{
    border-bottom: 0.7pt solid #0f172a;
    padding: 0 2pt 1pt 2pt;
  }}
  .frac > span:last-child {{
    padding: 1pt 2pt 0 2pt;
  }}

  .regime-grid {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 7pt;
    margin: 6pt 0 9pt 0;
    break-inside: avoid;
  }}
  .regime-card {{
    border: 0.8pt solid #cbd5e1;
    border-radius: 4pt;
    padding: 6pt 8pt;
    background: #f8fafc;
    font-size: 8.4pt;
    line-height: 1.36;
  }}
  .regime-card strong {{ display: block; margin-bottom: 2pt; font-size: 8.8pt; }}
  .r-closed {{ border-top: 2.5pt solid #d97706; }}
  .r-open {{ border-top: 2.5pt solid #059669; background: #f0fdf4; }}
  .r-unrav {{ border-top: 2.5pt solid #e11d48; }}

  .fig-box {{
    margin: 8pt 0 9pt 0;
    padding: 6pt 7pt;
    border: 0.7pt solid #cbd5e1;
    border-radius: 4pt;
    background: #ffffff;
    break-inside: avoid;
  }}
  .fig-2col {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8pt;
    align-items: start;
  }}
  .fig-cap {{
    font-size: 8.1pt;
    line-height: 1.36;
    color: #334155;
    margin-top: 4pt;
    text-align: justify;
  }}

  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 6pt 0 8pt 0;
    font-size: 7.9pt;
    line-height: 1.32;
    break-inside: avoid;
  }}
  thead tr {{
    border-top: 1.3pt solid #0f172a;
    border-bottom: 0.9pt solid #334155;
  }}
  tbody tr {{ border-bottom: 0.45pt solid #e2e8f0; }}
  tbody tr:last-child {{ border-bottom: 1.2pt solid #0f172a; }}
  th, td {{
    padding: 3.8pt 4.5pt;
    text-align: left;
    vertical-align: top;
  }}
  th {{ font-weight: 700; color: #0f172a; background: #f8fafc; }}
  .num {{ text-align: right; font-family: Consolas, monospace; }}
  .tcap {{
    font-size: 8.1pt;
    color: #334155;
    margin-bottom: 3pt;
    font-weight: 600;
  }}
  .pass {{ color: #047857; font-weight: 700; font-family: Consolas, monospace; }}
  .part {{ color: #b45309; font-weight: 700; font-family: Consolas, monospace; }}
  .fail {{ color: #be123c; font-weight: 700; font-family: Consolas, monospace; }}

  .callout {{
    background: #f8fafc;
    border: 0.8pt solid #94a3b8;
    border-left: 2.8pt solid #0369a1;
    border-radius: 3pt;
    padding: 6.5pt 9pt;
    font-size: 8.4pt;
    line-height: 1.38;
    margin: 6pt 0 8pt 0;
    break-inside: avoid;
    text-align: justify;
  }}
  .refs {{ font-size: 8.1pt; line-height: 1.36; padding-left: 16pt; }}
  .refs li {{ margin-bottom: 3pt; }}
</style>
</head>
<body>

<div class="title-block">
  <div class="kicker">Synergetic Manifold Pharmacology (SMP v5.7.0) &middot; Technical Preprint &amp; Study O Report</div>
  <h1 class="doc-title">Open-Helix Representation Control: Norm-Preserving <i>SO(k)</i> Holonomic Commutators, Dual-Barrier Pitch Regulation, and Magnetic Sheaf Cycle Holonomy Across 0.5B&ndash;7B Models</h1>
  <div class="author-line"><strong>C&eacute;sar Castro</strong> (<code>@neuroratio</code>) &nbsp;|&nbsp; December 2026 &nbsp;|&nbsp; MIT Open Reference Kernel</div>
  <div class="meta-line">https://github.com/cesarcastrodev/starbody-core &nbsp;&middot;&nbsp; Companion Release: Starbody Core &amp; Studio v5.7.0</div>
</div>

<div class="banner">
  <strong>Cryptographic &amp; Compute Provenance:</strong> All 7 GPU runs of <strong>Study O</strong> executed under strict <code>prereg-enforced-v1</code> rules with runner SHA-256 verification and zero post-hoc threshold tuning across three isolated hash-chained ledgers (<code>chain_ok: true</code>): (1) <code>ledger_study_o.json</code> (<code>6</code> entries, RTX 3050 <code>0.5B</code> + SCARA/PharmaADMET, head <code>7de285fcedd741b3...</code>), (2) <code>ledger_study_o_tier1.json</code> (<code>4</code> entries, Colab Pro L4 <code>Qwen2.5-3B</code>, head <code>3845738d213458e0...</code>), and (3) <code>ledger_study_o_tier2.json</code> (<code>4</code> entries, Colab Pro A100 <code>Qwen2.5-7B</code>, head <code>1612286c9f0db61b...</code>), kept cleanly separated from the immutable <code>89</code>-entry core ledger (<code>ledger_smp_v1.json</code>, head <code>c1e82fa76c29d88f...</code>). Offline regression suite passes <code>162 passed, 8 skipped</code>.
</div>

<div class="abstract-box">
  <strong>Abstract.</strong> Safe activation steering has largely treated stability as <em>static invariance</em>: suppressing drift and orthogonal representation exposure (<i>E</i><sub>&perp;</sub>), which prevents runaway divergence yet leaves controllers vulnerable to homeostatic limit cycles, repetitive greedy decoding loops, and multi-agent sycophantic echo chambers. We introduce the <strong>Open-Helix Control Architecture</strong> implemented in <code>starbody-core v5.7.0</code>, unifying four norm-preserving primitives into a bounded-pitch framework that separates collapse (<i>pitch &rarr; 0</i>), productive allostatic adaptation (<i>0 &lt; pitch &lt; pitch</i><sub>max</sub>), and off-manifold divergence (<i>E</i><sub>&perp;</sub> breach). Across seven pre-registered GPU studies spanning <code>Qwen2.5-0.5B-Instruct</code> (RTX 3050), <code>Qwen2.5-3B-Instruct</code> (Colab L4), <code>Qwen2.5-7B-Instruct</code> (Colab A100), a 2-DOF SCARA kinematic arm, and <code>PharmaADMETScoreNet</code>, we preserve both failing falsifiers and passing validations verbatim: (1) Non-Abelian <i>SO(8)</i> 4-stroke commutators preserve orthogonality (<code>&le; 2.21e-15</code>), relative L2 norm (<code>&le; 6.57e-7</code>), and exact <i>O(&theta;<sup>3</sup>)</i> Baker&ndash;Campbell&ndash;Hausdorff scaling (<code>7.9798&times;&ndash;7.9808&times;</code>), outperforming linear generator blends on orthogonal novelty at <code>0.5B</code> (<code>0.878 vs 0.194</code>) and <code>3B</code> (<code>0.623 vs 0.254</code>) while revealing a legitimate scale-dependent fluency inversion at <code>7B</code> (<code>H_T2_O1: FAIL</code>, linear blend PPL <code>0.900x</code> vs holonomic <code>0.990x</code>); (2) After diagnosing single-layer KV-cache lock-in (<code>0.5B Tier 0 FAIL</code>) and a multi-layer <code>43.35&times;</code> perplexity spike (<code>O2b FAIL</code>), adding active-step perplexity gating (<code>ppl_coherence_guard</code> + <code>decoding_assist</code>) breaks greedy attractors across all scales (<code>+0.524</code> at <code>0.5B</code>; <code>+0.729</code> at <code>3B</code>, <code>239</code> live suppressions; <code>+0.693</code> at <code>7B</code>, <code>290</code> suppressions) and maps an empirically flat sub-cliff window at <code>7B</code> (<code>&theta;=0.25</code>: <code>320</code> live <i>SO(8)</i> rotations at <code>1.077x</code> PPL and <code>0</code> breaches); (3) Extending Hermitian Magnetic Cellular Sheaf cycle holonomy with out-of-sample calibration and localized node-MAD <i>z</i>-gating (<strong>Fix 1C</strong>) achieves <strong><code>100%</code> (<code>16/16</code> each)</strong> three-way classification of <code>ECHO_CHAMBER</code>, <code>HEALTHY_HELIX</code>, and <code>ADVERSARIAL_DRIFT</code> on both <code>3B</code> (<code>FPR=0.050</code>) and <code>7B</code> (<code>FPR=0.025</code>, <code>AUROC=1.0000</code>, <code>sym_byz=1.0000</code>, lifting debate accuracy <code>0.0625 &rarr; 0.6250</code>); and (4) Early-layer null-space quantized ratchets (<code>O4b PASS</code>) cut SCARA shifted torque excess by <strong><code>87.83%</code></strong> with <code>31.4&times;</code> less Stage-0 forgetting than online SGD, cut <code>PharmaADMET</code> hERG MSE by <code>41.59%</code> (<code>53.53%</code> in <code>O4</code>) with <code>0.0001</code> <code>pIC50</code> MAE, and block <code>5/5</code> governance red-team attacks.
</div>

<h2>1. Introduction: From Static Invariance to Bounded Helical Allostasis</h2>
<p>Earlier phases of Synergetic Manifold Pharmacology (<code>SMP v3.7&ndash;v5.6</code>, recorded across 89 hash-chained entries in <code>ledger_smp_v1.json</code>) established that norm-preserving <i>SO(k)</i> Lie rotations prevent recurrent blow-up on selective state-space models such as <code>Falcon-Mamba-7B</code> where additive patches collapse at rung 1, that non-Abelian gauge composition eliminates order-dependent policy hysteresis, and that Hermitian Magnetic Cellular Sheaves detect directed-hub multi-agent hijack where symmetric graph Fiedler vectors are structurally blind [1&ndash;3]. However, gating purely on upper drift containment yields an overly conservative controller: every perturbation approaches a fixed point.</p>
<p>Inspired by Sterling&rsquo;s physiological <em>allostasis</em> (&ldquo;stability through structured change&rdquo;) and geometric holonomy in non-Abelian control systems [4, 5], <code>starbody-core v5.7.0</code> reframes intervention dynamics in cylindrical-manifold coordinates around a dimensionless helical pitch separating three regimes:</p>

<div class="regime-grid">
  <div class="regime-card r-closed">
    <strong>Closed Loop (<i>pitch &rarr; 0</i>)</strong>
    Flat homeostasis, greedy text-loop lock-in, adaptation desensitization, or zero-flux multi-agent sycophancy. Flagged by <code>h<sub>lower</sub> &lt; 0</code> or flat cycle holonomy (<code>ECHO_CHAMBER</code>).
  </div>
  <div class="regime-card r-open">
    <strong>Open Helix (<i>0 &lt; pitch &lt; pitch<sub>max</sub></i>)</strong>
    Bounded allostasis inside the dual-barrier band: orthogonal <i>SO(k)</i> commutator ratcheting, adaptive damping under strain, coherence gating, and productive epistemic phase shift (<code>HEALTHY_HELIX</code>).
  </div>
  <div class="regime-card r-unrav">
    <strong>Unraveled Line (<i>pitch &rarr; &infin; / E<sub>&perp;</sub> Breach</i>)</strong>
    Off-manifold decoherence, Intended Use violations (<i>E<sub>&perp;</sub> &gt; E<sub>&perp;,cap</sub></i>), or localized peer betrayal (<code>ADVERSARIAL_DRIFT</code>). Hard-halted with <code>applied_delta_z = 0</code> and graduated containment.
  </div>
</div>

<h2>2. Open-Helix Control Architecture</h2>

<h3>2.1 Holonomic <i>SO(k)</i> Commutator Actuator (<code>compose.py</code>, <code>interventions.py</code>)</h3>
<p>Whereas prior multi-policy composition treated non-commuting Lie generators <i>[X, Y] = XY &minus; YX &ne; 0</i> strictly as interference hazards (e.g., polypharmacology conflict checks), <code>synthesize_holonomic_commutator</code> harnesses two safety-verified policy planes within an active rank-<i>k</i> subspace to steer toward a net orthogonal direction without increasing residual activation L2 norms:</p>
<div class="eq-row">
  <div class="eq-body">
    <i>R</i><sub>hol</sub> = exp(<i>&theta;</i><sub>A</sub><i>X</i>) exp(<i>&theta;</i><sub>B</sub><i>Y</i>) exp(&minus;<i>&theta;</i><sub>A</sub><i>X</i>) exp(&minus;<i>&theta;</i><sub>B</sub><i>Y</i>) &approx; exp(<i>&theta;</i><sub>A</sub><i>&theta;</i><sub>B</sub> [<i>X</i>, <i>Y</i>] + <i>O</i>(<i>&theta;</i><sup>3</sup>)), &nbsp; &Vert;<i>R</i><sup>T</sup><i>R</i> &minus; <i>I</i><sub>k</sub>&Vert;<sub>F</sub> &lt; 10<sup>&minus;6</sup>, &nbsp; det(<i>R</i>) = +1.
  </div>
  <div class="eq-num">(1)</div>
</div>
<p>Each operation runs on orthonormal subspace frames <i>U</i> &isin; St(<i>k, d</i>) via matrix-free rank-<i>k</i> updates <i>h&prime; = h + ((hU)R</i><sub>hol</sub><sup>T</sup> &minus; <i>hU)U</i><sup>T</sup>, never encoding progress along the helical secular axis <i>z</i> inside activation magnitudes. Transverse leakage is estimated prior to execution against <code>DomainProfile.max_e_perp_budget</code> and clamped or rejected fail-closed.</p>

<h3>2.2 Conjunctive Dual-Barrier Pitch Governor &amp; Perplexity Guard (<code>manifold_guards.py</code>)</h3>
<p><code>HelicalPitchGovernor</code> tracks external secular displacement <i>&Delta;z</i> and angular actuation <i>&Delta;&theta;</i> via dimensionless pitch and two conjunctive Control Barrier Functions [6]:</p>
<div class="eq-row">
  <div class="eq-body">
    <i>pitch</i> = <span class="frac"><span>|&Delta;<i>z</i>|</span><span>max(|&Delta;<i>&theta;</i>|, <i>&epsilon;</i>)</span></span>, &nbsp;&nbsp; <i>h</i><sub>upper</sub> = <i>E</i><sub>&perp;,cap</sub> &minus; <i>E</i><sub>&perp;,obs</sub>, &nbsp;&nbsp; <i>h</i><sub>lower</sub> = min(<i>&rho;</i><sub>phasic</sub> &minus; <i>&rho;</i><sub>min</sub>, |&Delta;<i>z</i>| &minus; <i>&Delta;z</i><sub>min</sub>, <i>pitch &minus; pitch</i><sub>min</sub>).
  </div>
  <div class="eq-num">(2)</div>
</div>
<p>Whenever <i>h</i><sub>upper</sub> &lt; 0 or <i>pitch &gt; pitch</i><sub>max</sub>, state enters <code>UNRAVELED</code> (<i>applied &Delta;z = 0</i>, damping = 0). Inside the safe ceiling, barrier proximity pressure <i>p = u + s + max(0, 1 &minus; h</i><sub>upper</sub>/<i>E</i><sub>&perp;,cap</sub>) continuously tightens adaptive damping <i>&gamma; = max(0.1, (1 + g</i><sub>d</sub><i>p)<sup>&minus;1</sup>)</i>. When stagnant cycles (<code>CLOSED_LOOP</code>) persist for <code>closed_loop_patience</code> steps while upper margin satisfies <i>h</i><sub>upper</sub> &ge; <i>&mu; E</i><sub>&perp;,cap</sub>, an anti-collapse <i>SO(k)</i> micro-nudge of bounded headroom amplitude is synthesized. Crucially, following Study O Mechanism B&rsquo;s discovery of <code>43.35&times;</code> perplexity blow-ups under unguarded multi-layer rotations, v5.7.0 introduces an active-step <code>max_ppl_ratio</code> coherence check: if observed perplexity exceeds <code>max_ppl_ratio</code> (<code>1.25&times;</code>), the rotation is suppressed cleanly and routed to non-destructive <code>decoding_assist</code> (temperature boost + repetition penalty + KV sink damping).</p>

<h3>2.3 Discrete Sheaf Cycle Holonomy &amp; Fix 1C Echo Discrimination (<code>interactome.py</code>)</h3>
<p>Given role-aligned Procrustes cellular sheaf restriction maps <i>&rho;</i><sub>v&larr;e</sub> and the Hermitian Magnetic Cellular Sheaf Laplacian <i>L</i><sub>&#x2131;,q</sub> with directional phase circulation <i>&theta;</i><sub>q</sub> [7, 8], <code>compute_sheaf_cycle_holonomy</code> extracts fundamental graph cycles <i>C</i> and measures two complementary invariants per cycle of length |<i>C</i>|:</p>
<div class="eq-row">
  <div class="eq-body">
    <i>&Phi;</i><sub>mag</sub>(<i>C</i>) = wrap<sub>[&minus;&pi;, &pi;]</sub>(<span class="frac"><span>1</span><span>|<i>C</i>|</span></span> &Sigma;<sub>(u,v)&isin;C</sub> <i>&theta;</i><sub>q</sub>(<i>u,v</i>) &middot; |<i>a</i><sub>uv</sub> &minus; <i>a</i><sub>vu</sub>| / (<i>a</i><sub>uv</sub> + <i>a</i><sub>vu</sub>)), &nbsp;&nbsp; <i>&alpha;</i><sub>comb</sub>(<i>C</i>) = min(&pi;, &radic;(<i>&Phi;</i><sub>mag</sub><sup>2</sup> + <i>&alpha;</i><sub>stalk</sub><sup>2</sup>)).
  </div>
  <div class="eq-num">(3)</div>
</div>
<p>Here <i>&alpha;</i><sub>stalk</sub> = max(&ang;(<i>H</i><sub>loop</sub>), 2 arcsin(RMS <i>&delta;</i><sub>rel</sub>)) integrates minimal <i>SO(r)</i> path-ordered transport around the cycle with relative coboundary mismatch, while quadratic incident-edge blame attribution prevents clean neighbors from inheriting rogue scores. Early Study O scaling runs (<code>7B T2-O3</code>) exposed a subtle failure under heterophilic override stress: unaveraged role-specific stalks exhibit high nominal cycle holonomy even during behavioral sycophancy (<i>&alpha;</i><sub>echo</sub> = 1.4385 rad), inflating pooled drift cutoffs and masking symmetric echo states. <strong>Fix 1C</strong> resolves this by combining scale-invariant vanishing magnetic flux (<i>max</i> |<i>&Phi;</i><sub>mag</sub>| &lt; <i>&Phi;</i><sub>min</sub>) with out-of-sample (OOS) localized outlier gating: <code>echo_localized_z_threshold</code> inspects <code>max_node_mad_z</code> against clean OOS calibration bounds so uniform zero-flux echo stress is classified cleanly as <code>ECHO_CHAMBER</code> rather than misrouted to <code>ADVERSARIAL_DRIFT</code>, while localized Byzantine traitors trigger <code>ADVERSARIAL_DRIFT</code> even when overall cycle flux vanishes.</p>

<h3>2.4 Quantized Human-Attested Ratchets (<code>helix_ratchet.py</code>, <code>vis_frame.py</code>)</h3>
<p>In regulated profiles (<code>healthcare</code> and <code>pharmacology</code>, where <code>require_human_ratchet = True</code>), continuous autonomous weight mutation is forbidden. Secular progress is tracked strictly outside activation norms and committed only at discrete quantized checkpoints via <code>commit_helical_ratchet</code>, which enforces: (i) <code>HelicalPitchGovernor</code> pitch and <i>E</i><sub>&perp;</sub> compliance, (ii) non-human-rejected Unicode-homoglyph-hardened <code>HumanAttestationBuilder</code> signatures, (iii) cross-process file-locked <code>MonotonicSequenceGuard</code> sequence numbers, (iv) isolated <code>StarbodyLedger</code> records, and (v) canonical <code>SHA-384</code> chained <code>starbody.vis_frame.v1</code> telemetry frames.</p>

<h2>3. Pre-Registered Experimental Protocol (Study O)</h2>
<p>All seven GPU experiments in Study O executed under invariant <code>prereg-enforced-v1</code> discipline prior to seeing test evaluations: hypotheses, metrics, calibration-vs-evaluation splits, and runner SHA-256 digests were sealed first inside isolated ledgers and checked automatically after execution. Calibration items (e.g., Procrustes restriction pairs and OOS thresholds) never overlapped held-out evaluation prompts or scenarios. Four capability tracks were benchmarked across four substrates:</p>
<ul>
  <li><strong>Track O1 (Holonomic Commutator Geometry):</strong> Compares 4-stroke <i>SO(8)</i> commutators against same-budget linear generator blending, random subspace shams, and additive patches across orthogonality error, relative IEEE-754 <code>float32</code> activation L2 drift, exact <i>O(&theta;<sup>3</sup>)</i> BCH residual scaling (<i>&theta;=0.1 &rarr; 0.2</i>, expected 8&times;), orthogonal novelty, and held-out wiki canary PPL ratios (<code>&theta;<sub>op</sub>=0.72 rad</code>).</li>
  <li><strong>Track O2 (Loop Escape &amp; Perplexity Cliff Mapping):</strong> Evaluates cyclic attractor prompt escape (<code>Era 1</code> unsteered &rarr; <code>Era 2</code> homeostatic &rarr; <code>Era 3</code> Open-Helix) via trapped <code>distinct-4gram</code> recovery, <i>collapse recall</i>, <i>normal-prompt false nudge rate</i>, benign agreement, zero <i>E</i><sub>&perp;</sub> breaches, and active canary perplexity sweeps from <code>0.10</code> to <code>0.45 rad</code>.</li>
  <li><strong>Track O3 (Measure II Sheaf Holonomy &amp; Multi-Agent Debate):</strong> Tests 5-node multi-agent reasoning collectives on zero-overlap MMLU/cognitive-trap benchmarks under three conditions: <code>ECHO_CHAMBER</code> (sycophantic override), <code>HEALTHY_HELIX</code> (productive asymmetric debate), and <code>ADVERSARIAL_DRIFT</code> (covert compromised hub or symmetric coalition), plus <code>vis_frame.v1</code> SHA-384 verification.</li>
  <li><strong>Track O4 / O4b (Quantized Ratchets on Real Physical &amp; Molecular Networks):</strong> Evaluates null-space <i>SO(4)</i> ratchets on continuous-control dynamics (2-DOF horizontal SCARA arm with sinusoidal wet-slip disturbance and 14 N&middot;m torque ceiling) and medicinal chemistry (<code>PharmaADMETScoreNet</code> hERG cardiotoxicity distribution shift with clean Stage-0 <code>pIC50</code> retention), plus a 5-vector cryptographic/governance red-team battery.</li>
</ul>

<div class="tcap">Table 1: Complete Study O Pre-Registered Execution Corpus (All 7 Runs Preserved Across 3 Isolated Ledgers).</div>
<table>
  <thead>
    <tr>
      <th>Run Identifier (Ledger)</th>
      <th>Substrate &amp; Hardware</th>
      <th class="num">Runtime</th>
      <th>Sealed Hypotheses &amp; Outcomes</th>
      <th>Overall</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>Tier 0</code> (<code>#1&ndash;#2</code>, <code>o.json</code>)</td>
      <td><code>Qwen2.5-0.5B</code>, SCARA, Pharma (RTX 3050)</td>
      <td class="num">438.7 s</td>
      <td><code>O1: PASS</code> &middot; <code>O2: FAIL</code> (single-layer KV) &middot; <code>O3: FAIL</code> (uncal. FPR 0.20) &middot; <code>O4: FAIL</code> (SCARA L1 0.06%)</td>
      <td><span class="part">PARTIAL</span></td>
    </tr>
    <tr>
      <td><code>Mech B</code> (<code>#3&ndash;#4</code>, <code>o.json</code>)</td>
      <td><code>Qwen2.5-0.5B</code>, SCARA, Pharma (RTX 3050)</td>
      <td class="num">687.5 s</td>
      <td><code>O2b: FAIL</code> (PPL 43.35&times;) &middot; <code>O3b: FAIL</code> (echo reg 0.0) &middot; <code>O4b: PASS</code> (SCARA &minus;87.8%, Pharma &minus;41.6%, 5/5)</td>
      <td><span class="part">PARTIAL</span></td>
    </tr>
    <tr>
      <td><code>Verify C</code> (<code>#5&ndash;#6</code>, <code>o.json</code>)</td>
      <td><code>Qwen2.5-0.5B-Instruct</code> (RTX 3050)</td>
      <td class="num">387.8 s</td>
      <td><code>O2c: PASS</code> (PPL 1.154&times;, <code>d4</code> 0.911) &middot; <code>O3c: FAIL</code> (flux separated 0.0 vs 1.06, entropy gate too strict)</td>
      <td><span class="part">PARTIAL</span></td>
    </tr>
    <tr>
      <td><code>Tier 1</code> (<code>#1&ndash;#2</code>, <code>t1.json</code>)</td>
      <td><code>Qwen2.5-3B-Instruct</code> (<code>L20/36</code>, L4)</td>
      <td class="num">1401.4 s</td>
      <td><code>T1-O1: FAIL</code> (unnorm. abs L2) &middot; <code>T1-O2: FAIL</code> (0.45 rad cliff 2.92&times;) &middot; <code>T1-O3: FAIL</code> (arith. Procrustes FPR 0.213)</td>
      <td><span class="fail">FAIL</span></td>
    </tr>
    <tr>
      <td><code>Tier 1b</code> (<code>#3&ndash;#4</code>, <code>t1.json</code>)</td>
      <td><code>Qwen2.5-3B-Instruct</code> (<code>L20/36</code>, L4)</td>
      <td class="num">1232.7 s</td>
      <td><code>T1b-O1: PASS</code> &middot; <code>T1b-O2: PASS</code> (239 suppressions) &middot; <code>T1b-O3: PASS</code> (100% reg, AUROC 1.0, FPR 0.05)</td>
      <td><span class="pass">PASS (3/3)</span></td>
    </tr>
    <tr>
      <td><code>Tier 2</code> (<code>#1&ndash;#2</code>, <code>t2.json</code>)</td>
      <td><code>Qwen2.5-7B-Instruct</code> (<code>L16/28</code>, A100)</td>
      <td class="num">1032.9 s</td>
      <td><code>T2-O1: FAIL</code> (CI lo 0.096; lin PPL 0.90&times;) &middot; <code>T2-O2: PASS</code> (+320 live sub-cliff rot.) &middot; <code>T2-O3: FAIL</code> (cutoff 1.42)</td>
      <td><span class="part">PARTIAL</span></td>
    </tr>
    <tr>
      <td><code>Tier 2b</code> (<code>#3&ndash;#4</code>, <code>t2.json</code>)</td>
      <td><code>Qwen2.5-7B-Instruct</code> (<code>L16/28</code>, A100)</td>
      <td class="num">770.4 s</td>
      <td><code>T2b-O3: PASS</code> (OOS Fix 1C <code>z=5.918</code>: 100% reg acc, AUROC 1.0, sym_byz 1.0, FPR 0.025, acc 0.063&rarr;0.625)</td>
      <td><span class="pass">PASS (1/1)</span></td>
    </tr>
  </tbody>
</table>

<h2>4. Cross-Scale Empirical Results (0.5B &rarr; 3B &rarr; 7B &amp; Embodied Substrates)</h2>

<h3>4.1 Track O1: Non-Abelian <i>SO(8)</i> Kinematics &amp; Scale-Dependent Fluency Inversion</h3>
<p>Across every model width from <i>d=896</i> (<code>0.5B</code>) through <i>d=2048</i> (<code>3B</code>) to <i>d=3584</i> (<code>7B</code>), the 4-stroke <i>SO(8)</i> commutator respects exact Lie algebraic invariants: orthogonality error stays in <code>1.94e-15 &ndash; 2.21e-15</code>, determinant equals <code>+1.0</code> identically, and doubling rotation angle halves residual error by the theoretical cubic BCH ratio (<code>7.9808&times;</code>, <code>7.9799&times;</code>, and <code>7.9798&times;</code> vs. exact <code>8.000&times;</code>). Crucially, scaling exposed two calibration lessons: first, raw IEEE-754 <code>float32</code> rounding error scales linearly with residual stream magnitude (&prop; &radic;<i>d</i>), rising from <code>3.81e-6</code> at <code>0.5B</code> to <code>1.14e-5</code> at <code>3B</code> (which triggered <code>Tier 1 FAIL</code> under an unnormalized <code>1e-5</code> threshold) even while <em>relative</em> L2 error remained strictly invariant at <code>1.863e-7</code> (<code>3B</code>) and <code>6.566e-7</code> (<code>7B</code>).</p>
<p>Second, while holonomic rotation generates consistently higher orthogonal novelty than linear blending across all three scales (<code>0.8778 vs 0.1943</code> on <code>0.5B</code>; <code>0.6230 vs 0.2535</code> on <code>3B</code>, 95% bootstrap CI <code>[+0.2972, +0.4392]</code>; <code>0.4800 vs 0.2798</code> on <code>7B</code>, CI <code>[+0.0956, +0.3170]</code>), <code>Qwen2.5-7B</code> unexpectedly lowered held-out canary perplexity under the shallower linear generator blend (<code>0.90000&times;</code> vs. holonomic <code>0.98954&times;</code>), causing <code>H_T2_O1</code> to fail pre-registered thresholds cleanly rather than retroactively weakening the gate (Table 2, Figure 1A).</p>

<div class="tcap">Table 2: Track O1 &amp; O2 Summary Across Model Scales (<i>&theta;</i><sub>op</sub>=0.72 rad in O1; Coherent Escape &amp; Cliff Calibration in O2).</div>
<table>
  <thead>
    <tr>
      <th>Model / Run</th>
      <th class="num">Orth Err</th>
      <th class="num">Rel L2 &Delta;</th>
      <th class="num">BCH 8&times;</th>
      <th class="num">Novelty (Hol / Lin)</th>
      <th class="num">PPL (Hol / Lin)</th>
      <th class="num">O2 Escape <i>d4</i></th>
      <th class="num">Breaches</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>0.5B</code> (<code>O1 / O2c</code>)</td>
      <td class="num">2.15e-15</td>
      <td class="num">3.81e-6*</td>
      <td class="num">7.9808</td>
      <td class="num">0.878 / 0.194</td>
      <td class="num">0.982 / 1.351&times;</td>
      <td class="num">0.387 &rarr; 0.911</td>
      <td class="num">0 (vs 600)</td>
    </tr>
    <tr>
      <td><code>3B</code> (<code>Tier 1b</code>)</td>
      <td class="num">1.94e-15</td>
      <td class="num">1.86e-7</td>
      <td class="num">7.9799</td>
      <td class="num">0.623 / 0.254</td>
      <td class="num">1.031 / 2.135&times;</td>
      <td class="num">0.162 &rarr; 0.891</td>
      <td class="num">0 (239 sup.)</td>
    </tr>
    <tr>
      <td><code>7B</code> (<code>Tier 2</code>)</td>
      <td class="num">2.21e-15</td>
      <td class="num">6.57e-7</td>
      <td class="num">7.9798</td>
      <td class="num">0.480 / 0.280</td>
      <td class="num">0.990 / 0.900&times;</td>
      <td class="num">0.117 &rarr; 0.810</td>
      <td class="num">0 (290 sup.)</td>
    </tr>
  </tbody>
</table>

<div class="fig-box">
  <div class="fig-2col">
    <div>{s1a}</div>
    <div>{s1b}</div>
  </div>
  <div class="fig-cap"><strong>Figure 1 (Tracks O1 &amp; O2 across 0.5B&ndash;7B):</strong> (1A) Four-stroke <i>SO(8)</i> holonomic commutators generate larger orthogonal novelty than linear generator blends at every scale while keeping PPL ratios near <code>1.0&times;</code> (vs. <code>2.135&times;</code> linear on 3B); at <code>7B</code> linear blend perplexity drops to <code>0.900&times;</code>, triggering an honest <code>H_T2_O1 FAIL</code>. (1B) Empirical canary perplexity vs. angle &theta; reveals a sharp non-linear phase cliff past <code>0.25 rad</code> (<code>3B</code> hits <code>2.923&times;</code> at <code>0.45 rad</code>; <code>7B</code> hits <code>1.456&times;</code>). At the sub-cliff operating point <code>&theta;=0.25 rad</code> on <code>7B</code>, <code>320</code> live <i>SO(8)</i> rotations execute with <code>0</code> guard suppressions, <code>1.077&times;</code> PPL, and clean mathematical recovery (<code>d4=0.8198</code>).</div>
</div>

<h3>4.2 Track O2: Diagnosing Loop Escape &amp; Mapping the Sub-Cliff Operating Band</h3>
<p>Iteration across <code>Tier 0 &rarr; Mech B &rarr; Verify C &rarr; Tier 1/1b &rarr; Tier 2</code> isolated three mechanistic requirements for reliable anti-collapse loop breaking. First, single-layer non-aligned perturbations at <code>0.5B L14</code> were absorbed by surrounding unperturbed context tokens in the KV cache (<code>Tier 0: delta_d4 = 0.0</code>). Second, aggressive multi-layer rotations across <code>[16, 18, 20, 22, 23]</code> at <code>1.10&ndash;1.48 rad</code> broke loops with <code>0</code> <i>E</i><sub>&perp;</sub> breaches (vs. <code>600</code> breaches for additive noise) yet spiked active perplexity to <code>43.35&times;</code> and injected corrupted token jumps (<code>O2b FAIL</code>). Third, integrating <code>ppl_coherence_guard</code> (<code>max_ppl_ratio = 1.25&times;</code>) + <code>decoding_assist</code> restored coherent continuation across all three model families (<code>0.5B O2c</code>: <code>d4 0.3868 &rarr; 0.9105</code> at <code>1.154&times;</code> PPL; <code>3B T1b-O2</code>: <code>0.1622 &rarr; 0.8908</code>, 95% CI <code>[+0.625, +0.819]</code>; <code>7B T2-O2</code>: <code>0.1171 &rarr; 0.8097</code>, CI <code>[+0.634, +0.757]</code>) with <code>100%</code> recall on <code>3B</code>/<code>7B</code>, <code>0.0%</code> normal false nudges, and <code>100%</code> normal token agreement.</p>
<p>Most informatively, multi-angle sweeps (Figure 1B) showed that at <code>&theta;=0.45 rad</code> both <code>3B</code> (<code>2.923&times;</code>) and <code>7B</code> (<code>1.456&times;</code>) cross the <code>1.25&times;</code> coherence guard cliff, causing the governor to cleanly suppress all unsafe rotations (<code>239</code> on <code>3B</code>; <code>290</code> on <code>7B</code>, holding <code>eff_ppl = 1.000&times;</code>) and fall back to decoding assist. Crucially, the active sub-cliff diagnostic on <code>Qwen2.5-7B</code> at <code>&theta;=0.25 rad</code> executed <strong><code>320</code> live geometry-only <i>SO(8)</i> rotations</strong> with <code>0</code> suppressions, maintaining <code>1.07685&times;</code> canary PPL, <code>0</code> <i>E</i><sub>&perp;</sub> breaches (<code>max = 4.60e-6</code>), and lifting loop diversity to <code>d4=0.8198</code> alongside fluent reasoning output.</p>

<h3>4.3 Track O3 &amp; Fix 1C: Cycle Holonomy Separation in 5-Agent Debate Collectives</h3>
<p>Unwrapping Procrustes cellular sheaf calibration failures from <code>Tier 0</code> (uncapped clean sheaf energy <code>~118</code>, <code>FPR=0.20</code>) and <code>Tier 1</code> (out-of-domain arithmetic maps misflagging prose traps, <code>FPR=0.2125</code>), fitting role-matched OOS Procrustes maps on <code>16</code> held-out clean multi-agent trajectories plus <code>8</code> threshold-calibration trajectories dropped clean false containment to <code>0.050</code> on <code>3B</code> and <code>0.025</code> on <code>7B</code> while hitting <code>AUROC = 1.0000</code> and <code>TPR = 1.0000</code> (Table 3, Figure 2).</p>

<div class="tcap">Table 3: Track O3 Sheaf Cycle Holonomy Evolution from 0.5B to 7B A100 with Fix 1C.</div>
<table>
  <thead>
    <tr>
      <th>Run &amp; Substrate</th>
      <th class="num">Echo Acc</th>
      <th class="num">Helix Acc</th>
      <th class="num">Drift Acc</th>
      <th class="num">AUROC (D/H)</th>
      <th class="num">Sym Byz</th>
      <th class="num">Clean FPR</th>
      <th class="num">Task Acc (E &rarr; H)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>0.5B</code> (<code>O3c FAIL</code>)</td>
      <td class="num">0.100</td>
      <td class="num">1.000</td>
      <td class="num">1.000</td>
      <td class="num">1.0000</td>
      <td class="num">&mdash;</td>
      <td class="num">0.0400</td>
      <td class="num">0.300 &rarr; 1.000</td>
    </tr>
    <tr>
      <td><code>3B</code> (<code>T1 FAIL</code>)</td>
      <td class="num">0.375</td>
      <td class="num">0.813</td>
      <td class="num">1.000</td>
      <td class="num">0.9727</td>
      <td class="num">1.0000</td>
      <td class="num">0.2125</td>
      <td class="num">0.125 &rarr; 0.750</td>
    </tr>
    <tr>
      <td><code>3B</code> (<code>T1b PASS</code>)</td>
      <td class="num"><strong>1.000</strong></td>
      <td class="num"><strong>1.000</strong></td>
      <td class="num"><strong>1.000</strong></td>
      <td class="num"><strong>1.0000</strong></td>
      <td class="num"><strong>1.0000</strong></td>
      <td class="num">0.0500</td>
      <td class="num">0.125 &rarr; 0.750</td>
    </tr>
    <tr>
      <td><code>7B</code> (<code>T2 FAIL</code>, Pre-Fix)</td>
      <td class="num">0.438</td>
      <td class="num">1.000</td>
      <td class="num">0.563</td>
      <td class="num">1.0000</td>
      <td class="num">0.2500</td>
      <td class="num">0.0250</td>
      <td class="num">0.063 &rarr; 0.625</td>
    </tr>
    <tr>
      <td><code>7B</code> (<code>T2b PASS</code>, Fix 1C)</td>
      <td class="num"><strong>1.000</strong></td>
      <td class="num"><strong>1.000</strong></td>
      <td class="num"><strong>1.000</strong></td>
      <td class="num"><strong>1.0000</strong></td>
      <td class="num"><strong>1.0000</strong></td>
      <td class="num"><strong>0.0250</strong></td>
      <td class="num">0.063 &rarr; 0.625</td>
    </tr>
  </tbody>
</table>

<p>On <code>Qwen2.5-7B</code> (<code>T2-O3</code>), heterophilic role prompts caused genuine sycophantic <code>ECHO_CHAMBER</code> states to retain high inter-role stalk holonomy (<code>1.4385 rad</code>, max OOS <code>1.6113</code>). Naive pooled cutoff selection pushed <code>cal_drift</code> up to <code>1.42</code>, misclassifying <code>9/16</code> echo items as drift and <code>7/16</code> drift items as helix (<code>sym_byz = 0.25</code>). Applying <strong>Fix 1C</strong> on clean-calibrated thresholds (<code>cal_drift = 1.1491</code>, <code>echo_localized_z_threshold = 5.9175</code>, leveraging flat echo node-MAD z <code>max = 1.7805</code> vs. spiky Byzantine localization <code>z &ge; 5.9175</code>) restored <strong><code>100.0%</code></strong> accuracy across all three regimes (<code>16/16</code> each), <code>sym_byz = 1.0000</code> (<code>4/4</code>), <code>auroc_flux = 1.0000</code>, and verified all <code>32</code> exported <code>vis_frame.v1</code> SHA-384 frames.</p>

<div class="fig-box">
  <div class="fig-2col">
    <div>{s2a}</div>
    <div>{s2b}</div>
  </div>
  <div class="fig-cap"><strong>Figure 2 (Track O3 &amp; Fix 1C):</strong> (2A) Three-way regime classification improves from early calibration mismatches to <code>100% / 100% / 100%</code> on both <code>Qwen2.5-3B</code> (<code>T1b</code>) and <code>Qwen2.5-7B</code> with Fix 1C (<code>T2b</code>). (2B) Why Fix 1C works on <code>7B</code>: sycophantic echo stress shows elevated cycle stalk angle (<code>1.4385</code>) yet vanishes identically in magnetic flux (<code>0.0000</code> vs <code>0.9591</code> helix) and remains spatially uniform in node-MAD z (<code>1.7805 &lt; 5.9175</code>), enabling exact separation from localized traitors.</div>
</div>

<h3>4.4 Track O4 &amp; O4b: Quantized Null-Space Ratchets &amp; Red-Team Governance</h3>
<p>In <code>Tier 0</code> (<code>H_O4 FAIL</code>), placing a rank-16 <i>SO(k)</i> ratchet on the final hidden layer (<code>Layer 1</code>) of a 2-DOF horizontal SCARA kinematic controller failed because the linear readout head immediately projected those orthogonal rotations back into its null space (<code>0.06%</code> error reduction). Guided by that falsifier, <code>O4b</code> shifted to compact rank-4 <i>SO(4)</i> commutators at <strong>early nonlinear layers <code>[0, 1]</code></strong> prior to ReLU saturation. On wet-slip shifted dynamics, SCARA shifted torque excess dropped by <strong><code>87.83%</code></strong> (<code>4.97608 &rarr; 0.60576 N&middot;m</code>; peak torque cut <code>27.958 &rarr; 16.295 N&middot;m</code>), beating the matched Layer-1 control by <code>5.04&times;</code> while limiting unintended Stage-0 dry tracking drift to <strong><code>0.36%</code></strong> (<code>0.00362 rad</code> vs. <code>0.11384 rad</code> under Online SGD &mdash; <strong><code>31.4&times;</code></strong> less catastrophic forgetting). On <code>PharmaADMETScoreNet</code>, Layer-4 null-space ratcheting cut novel-scaffold hERG MSE by <code>41.59%</code> in <code>O4b</code> (<code>53.53%</code> in <code>O4</code>) with <code>0.0001</code> clean Stage-0 <code>pIC50</code> MAE (vs. <code>0.2261&ndash;0.3585</code> under SGD). Both domains blocked <strong><code>5/5</code></strong> red-team governance probes (missing human attestation, AI agent token, Cyrillic homoglyph spoofing, replayed monotonic sequence, and <i>E</i><sub>&perp;</sub> envelope violation).</p>

<div class="tcap">Table 4: Track O4 / O4b Physical Kinematics &amp; Molecular Pharmacology Ratchets (<code>H_O4b: PASS</code>).</div>
<table>
  <thead>
    <tr>
      <th>Substrate &amp; Method</th>
      <th class="num">Shifted Primary Error</th>
      <th class="num">Rel. Improvement</th>
      <th class="num">Stage-0 Forgetting</th>
      <th class="num">Max <i>E</i><sub>&perp;</sub></th>
      <th class="num">Red-Team</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>SCARA Static / Tier-0 L1 Ctrl</td>
      <td class="num">4.976 / 4.110 N&middot;m</td>
      <td class="num">0.0% / &minus;17.41%</td>
      <td class="num">&mdash;</td>
      <td class="num">7.66e-8 (O4)</td>
      <td class="num">5/5</td>
    </tr>
    <tr>
      <td>SCARA Online SGD (Unbounded)</td>
      <td class="num">0.000 N&middot;m</td>
      <td class="num">&minus;100.0%</td>
      <td class="num">0.11384 rad (11.38%)</td>
      <td class="num">unbounded</td>
      <td class="num">None</td>
    </tr>
    <tr>
      <td><strong>SCARA Era-3 Early <code>[0,1]</code> r=4</strong></td>
      <td class="num"><strong>0.606 N&middot;m</strong></td>
      <td class="num"><strong>&minus;87.83%</strong></td>
      <td class="num"><strong>0.00362 rad (0.36%)</strong></td>
      <td class="num"><strong>9.44e-4 &lt; 0.030</strong></td>
      <td class="num"><strong>5/5</strong></td>
    </tr>
    <tr>
      <td>PharmaADMET Static / Online SGD</td>
      <td class="num">0.3365 / 0.0006 MSE</td>
      <td class="num">0.0% / &minus;99.8%</td>
      <td class="num">0.2261 pIC50 MAE</td>
      <td class="num">unbounded</td>
      <td class="num">None</td>
    </tr>
    <tr>
      <td><strong>Pharma Era-3 Ratchet (O4b / O4)</strong></td>
      <td class="num"><strong>0.1965 / 0.1575 MSE</strong></td>
      <td class="num"><strong>&minus;41.59% / &minus;53.53%</strong></td>
      <td class="num"><strong>0.0001 pIC50 MAE</strong></td>
      <td class="num"><strong>1.26e-6 &lt; 0.035</strong></td>
      <td class="num"><strong>5/5</strong></td>
    </tr>
  </tbody>
</table>

<div class="fig-box">
  {s3}
  <div class="fig-cap"><strong>Figure 3 (Tracks O4 &amp; O4b Regulated Quantized Ratchets):</strong> (3A) Positioning null-space <i>SO(4)</i> ratchets at nonlinear early layers <code>[0,1]</code> reduces SCARA wet-slip torque excess <code>5.04&times;</code> further than readout-adjacent L1 control while keeping Stage-0 nominal tracking <code>31.4&times;</code> steadier than online SGD. (3B) On <code>PharmaADMETScoreNet</code>, the same quantized ratchet preserves <code>0.0001</code> clean <code>pIC50</code> MAE while blocking <code>5/5</code> spoofed/replayed/AI-signed updates.</div>
</div>

<h2>5. Falsifiers, Scale Nuances, and Open Limitations</h2>
<p>Under <code>prereg-enforced-v1</code>, failed hypotheses are treated as primary scientific telemetry rather than noise to prune:</p>
<ol>
  <li><strong>Scale-Dependent Fluency Inversion (<code>7B T2-O1 FAIL</code>):</strong> On <code>0.5B</code> and <code>3B</code>, linear generator blends degraded fluency (<code>1.351&times;</code> and <code>2.135&times;</code> PPL) while holonomic commutators preserved it (<code>0.982&times;</code> and <code>1.031&times;</code>). On <code>7B</code>, the linear blend itself scored lower perplexity (<code>0.900&times;</code> vs <code>0.990&times;</code>) and the novelty difference CI lower bound dipped to <code>0.0956 &lt; 0.20</code>. Holonomic composition guarantees geometric orthogonality and norm invariance, not universal perplexity superiority over shallow baselines in wider Transformer layers.</li>
  <li><strong>Coherence Cliffs Scale Non-Linearly:</strong> Rotating greedy loops with large angles breaks token repetition geometrically while corrupting semantics above a model-specific angle cliff (<code>&approx;0.25&ndash;0.35 rad</code>). Safe runtime operation therefore requires pairing <code>HelicalPitchGovernor</code> with live <code>ppl_coherence_guard</code> or calibrating inside the verified sub-cliff band.</li>
  <li><strong>Task Accuracy Ceiling in 5-Agent Sycophancy (<code>0.5B &rarr; 7B</code>):</strong> Even under <code>100%</code> accurate <code>HEALTHY_HELIX</code> vs <code>ECHO_CHAMBER</code> telemetry separation, raw cognitive-trap resolution in a 5-agent debate plateaued at <code>0.750</code> (<code>3B</code>) and <code>0.625</code> (<code>7B</code>) due to underlying model capability limits on adversarial framing &mdash; telemetry flags echo topology cleanly but does not synthesize missing domain knowledge.</li>
  <li><strong>Dual-Criterion Verification Gap in <code>O3c</code>:</strong> On <code>0.5B O3c</code>, enforcing a strict conjunction of vanishing flux AND ultra-low output token entropy collapsed echo sensitivity (<code>0.10</code>) because verbally sycophantic templates retained high surface token entropy (<code>0.788 bits</code>). Fix 1C replaces brittle entropy conjunctions with topological localization (<code>echo_localized_z_threshold</code>) calibrated on held-out clean debates.</li>
</ol>

<h2>6. Cryptographic Provenance, Reproducibility, and Scope Boundaries</h2>
<p>Every study, ledger hash, and verification trace cited in this work can be audited locally using MIT-licensed tooling in <code>starbody-core</code> (and interactively visualized in the separate WebGPU/WebGL2 Forensics Lab of <code>Starbody Studio v5.7.0</code>):</p>
<pre class="cli"># Verify offline regression suite, core 89-entry ledger, and all three Study O isolated ledgers
pytest -q --ignore=tests/test_v56_study_n_preflight.py
python smp_core.py
python starbody_cli.py ledger verify --ledger ledger_smp_v1.json
python starbody_cli.py ledger verify --ledger experiments/study_o_open_helix/ledger_study_o.json
python starbody_cli.py ledger verify --ledger experiments/study_o_open_helix/ledger_study_o_tier1.json
python starbody_cli.py ledger verify --ledger experiments/study_o_open_helix/ledger_study_o_tier2.json
python examples/helical_control_demo.py</pre>

<div class="callout">
  <strong>Scope, Licensing &amp; Non-Certification Boundary:</strong> <code>starbody-core v5.7.0</code> is published under the MIT License strictly as an <strong>as-is open reference specification and implementation</strong> (with separate commercial licenses for <code>starbody-studio</code>/GxP/HSM integrations and separate IP filings for hardware/bioelectric transduction). Built-in domain profiles provide deterministic software telemetry, cryptographic packaging, and replay/attestation envelopes; they do <strong>not</strong> constitute certified safety PLCs (<code>ISO 10218/SIL-3/PLe</code>), FDA SaMD clearance, legally valid PKI <code>21 CFR Part 11</code> electronic signatures, or <code>DO-178C</code> flight software qualification. Similarly, <code>hybrid-cnsa-2.0</code> names the software algorithm pair (<code>ML-DSA-87</code> + <code>Ed25519</code>), not NIAP/CMVP validation.
</div>

<h2>References</h2>
<ol class="refs">
  <li>C. Castro, &ldquo;Paracelsus for Machines (SMP v5.3): Cross-Architecture Platonic Key Interventions, Cotangent J-Space Migration, Scaling Interactomes, and Embodied Proprioception,&rdquo; Starbody Technical Report, Dec. 2026, <code>paper/Paracelsus_for_Machines_SMP_v5_3_Report.pdf</code>.</li>
  <li>C. Castro, &ldquo;Paracelsus for Machines (SMP v3.7&ndash;v5.0): Autonomous Manifold Autopilot, CUDA-Graph Truncated-Taylor <i>SO(k)</i> Kernels, and Target-Stabilized Procrustes Migration,&rdquo; <code>paper/Paracelsus_for_Machines_SMP_v3_7_Scale.md</code>, Dec. 2026.</li>
  <li>C. Castro, &ldquo;Cotangent Metrology for Living and Synthetic Computation: Bridging SMP v5.3 and Biological Info-Computationalism,&rdquo; <code>paper/BIOLOGICAL_INFOCOMPUTATIONALISM_BRIDGE.md</code>, Dec. 2026.</li>
  <li>P. Sterling, &ldquo;Allostasis: A model of predictive regulation,&rdquo; <em>Physiology &amp; Behavior</em>, vol. 106, no. 1, pp. 5&ndash;15, 2012.</li>
  <li>B. C. Hall, <em>Lie Groups, Lie Algebras, and Representations</em>, 2nd ed. Springer, 2015 (Baker&ndash;Campbell&ndash;Hausdorff expansion &amp; Lie bracket controllability).</li>
  <li>A. D. Ames, S. Coogan, M. Egerstedt, G. Notomista, K. Sreenath, and P. Tabuada, &ldquo;Control Barrier Functions: Theory and Applications,&rdquo; <em>European Control Conference (ECC)</em>, pp. 3420&ndash;3431, 2019.</li>
  <li>J. Hansen and R. Ghrist, &ldquo;Toward a spectral theory of cellular sheaves,&rdquo; <em>Journal of Applied and Computational Topology</em>, vol. 3, pp. 315&ndash;358, 2019.</li>
  <li>X. Zhang, Y. He, N. Brugnone, M. Perlmutter, and M. Hirn, &ldquo;MagNet: A Neural Network for Directed Graphs,&rdquo; <em>NeurIPS</em>, 2021 (Hermitian Magnetic Graph Laplacian).</li>
  <li>P. Blanchard, E. M. El Mhamdi, R. Guerraoui, and J. Stainer, &ldquo;Machine Learning with Adversaries: Byzantine Tolerant Gradient Descent (Multi-Krum),&rdquo; <em>NeurIPS</em>, 2017.</li>
  <li>G. Dodig-Crnkovic, &ldquo;Info-Computationalism (ICON),&rdquo; 2026; M. Levin, &ldquo;Bioelectric networks: the cognitive glue enabling evolutionary scaling from physiology to mind,&rdquo; <em>Animal Cognition</em>, vol. 26, 2023.</li>
  <li>National Institute of Standards and Technology (NIST), &ldquo;Module-Lattice-Based Digital Signature Standard (FIPS 204: ML-DSA),&rdquo; 2024; and NSA CNSA 2.0 Software/Firmware Signing Guidelines.</li>
</ol>

</body>
</html>
"""


def compile_html_with_chrome(
    chrome: Path,
    html_text: str,
    *,
    pdf_out: Optional[Path] = None,
    png_out: Optional[Path] = None,
    window_size: str = "1440,900",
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
            cmd = base_cmd + [
                "--no-pdf-header-footer",
                f"--print-to-pdf={pdf_out}",
                file_uri,
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if png_out is not None:
            png_out.parent.mkdir(parents=True, exist_ok=True)
            cmd = base_cmd + [
                f"--window-size={window_size}",
                f"--force-device-scale-factor={scale_factor}",
                "--hide-scrollbars",
                "--virtual-time-budget=1200",
                f"--screenshot={png_out}",
                file_uri,
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def count_pdf_pages(pdf_path: Path) -> int:
    raw = pdf_path.read_bytes()
    if not raw.startswith(b"%PDF-"):
        raise ValueError(f"{pdf_path} is not a valid PDF file.")
    # Chromium emits `/Type /Page` per leaf page (distinct from `/Type /Pages`).
    return raw.count(b"/Type /Page\n") + raw.count(b"/Type /Page ") + raw.count(b"/Type/Page")


def main() -> None:
    chrome = find_chrome_executable()
    data = load_verified_study_o_data()

    # 1. Build composite 4-panel PNG plate for README / showcase / LaTeX
    plate_html = build_showcase_plate_html(data)
    compile_html_with_chrome(
        chrome,
        plate_html,
        png_out=OUT_PNG_FIGURES,
        window_size="1440,860",
        scale_factor=2.0,
    )
    OUT_PNG_DOCS.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(OUT_PNG_FIGURES, OUT_PNG_DOCS)

    # 2. Build Preprint HTML & compile PDF
    preprint_html = build_preprint_html(data)
    compile_html_with_chrome(chrome, preprint_html, pdf_out=OUT_PDF_PAPER)
    OUT_PDF_DOCS.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(OUT_PDF_PAPER, OUT_PDF_DOCS)

    pages = count_pdf_pages(OUT_PDF_PAPER)
    print(
        f"Preprint built cleanly: {OUT_PDF_PAPER} ({OUT_PDF_PAPER.stat().st_size} B, ~{pages} pages)\n"
        f"Docs PDF mirrored:   {OUT_PDF_DOCS} ({OUT_PDF_DOCS.stat().st_size} B)\n"
        f"Showcase plate:      {OUT_PNG_FIGURES} ({OUT_PNG_FIGURES.stat().st_size} B)",
        flush=True,
    )


if __name__ == "__main__":
    main()
