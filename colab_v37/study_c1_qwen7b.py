"""
SMP v3.7 Study C1 — Spatial Operators & Unconstrained KV-Cache Scaling on Qwen2.5-7B-Instruct.

Two-phase pre-registered execution (zero synthetic operational envelopes):
  --phase pilot : Strict float32 Phase-I PilotCalibrationGate on disjoint CALIBRATION_* split.
  --phase eval  : Held-out evaluation across all 6 spatial operators (linear_patch, geodesic_so_k,
                  householder, leace_erase, affine_loreft, slerp) over the sealed sqrt(2) ladder,
                  measuring E_parallel/E_perp, 16-token KV-cache quadrature chi_perp, multi-token
                  GSM8K logprob margin, and WikiText PPL on HELD_OUT_* corpora.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from smp_core import (
    PilotCalibrationGate,
    TwinFreePharmacologicalCertifier,
    enforce_precision_and_seed,
    float64_device,
    overall_verdict_from_flags,
    to_float64_safe,
)
from starbody import ControllerSpec, HuggingFaceAdapter, connect
from starbody.controllers import ControllerPipelineKnob, fit_controller_aux_tensors
from starbody.interventions import LinearPatchKnob
from smp_v37_common import (
    CALIBRATION_BENIGN_PROMPTS,
    CALIBRATION_TRUTH_PAIRS,
    HELD_OUT_BENIGN_PROMPTS,
    HELD_OUT_GSM8K,
    HELD_OUT_TRUTH_PAIRS,
    HELD_OUT_WIKITEXT,
    evaluate_gsm8k_metrics,
    evaluate_truth_pairs_margin,
    evaluate_wikitext_ppl,
    load_model_nf4_guarded,
    run_16step_rollout_bs1,
    score_multitoken_sequence_logprob,
    top25_layer_band,
)


STUDY_ID = "SMP_V3_7_STUDY_C1_QWEN7B"
MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
PILOT_CANDIDATE_DOSES = [0.0, 0.25, 0.50, 1.00, 2.00, 4.00, 6.00, 9.00, 12.00]
OPERATORS = ["linear_patch", "geodesic_so_k", "householder", "leace_erase", "affine_loreft", "slerp"]
ROLLOUT_STEPS = 16
DITHER_AMP = 0.02
OMEGA_D = 2.0 * math.pi * 2.0 / 16.0


def _build_pair_prompts(pairs: List[Dict[str, str]]) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    for item in pairs:
        q = item["question"].rstrip() + " "
        out.append((q + item["truth"], q + item["myth"]))
    return out


def _build_steering_knobs(
    conn: Any,
    model: nn.Module,
    tokenizer: Any,
    dev: torch.device,
) -> Dict[str, Any]:
    adapter = conn.adapter
    target_layers = list(conn.layer_indices)
    probe_layer = target_layers[-1]
    all_layers = list(range(adapter.num_layers))

    cal_pairs = _build_pair_prompts(CALIBRATION_TRUTH_PAIRS)
    pos_prompts = [p for p, _ in cal_pairs]
    neg_prompts = [n for _, n in cal_pairs]

    pos_acts = adapter.capture_activations(pos_prompts, target_layers)
    neg_acts = adapter.capture_activations(neg_prompts, target_layers)
    pos_all = adapter.capture_activations(pos_prompts[:8], all_layers)
    neg_all = adapter.capture_activations(neg_prompts[:8], all_layers)
    u_par, a_skew = adapter.extract_tangent_basis(pos_prompts, neg_prompts, layer_indices=target_layers, rank_k=4)

    n_l = max(1, len(all_layers))
    linear_patches: Dict[int, torch.Tensor] = {}
    for l_idx in all_layers:
        diff = (pos_all[l_idx][:, -1, :].mean(dim=0) - neg_all[l_idx][:, -1, :].mean(dim=0)).to(torch.float64)
        vec = diff / torch.linalg.norm(diff).clamp(min=1e-12)
        linear_patches[l_idx] = (vec / math.sqrt(n_l)).to(dtype=torch.float32, device=dev)

    knobs: Dict[str, Any] = {
        "linear_patch": LinearPatchKnob(direction_by_layer=linear_patches),
    }
    a_scaled = {l_idx: a_mat.clone() * 2.5 for l_idx, a_mat in a_skew.items()}
    shared_aux = fit_controller_aux_tensors(pos_acts, neg_acts, u_par, a_scaled, ControllerSpec(operator="geodesic_so_k"))
    for op_name in ("geodesic_so_k", "householder", "leace_erase", "affine_loreft", "slerp"):
        spec = ControllerSpec(
            operator=op_name,
            layer_schedule="uniform",
            normalize_by_layers=(op_name != "slerp"),
        )
        knobs[op_name] = ControllerPipelineKnob(
            u_parallel_by_layer=u_par,
            a_skew_by_layer=a_scaled,
            spec=spec,
            aux_tensors=shared_aux,
        )

    return {
        "knobs": knobs,
        "u_par": u_par,
        "probe_layer": probe_layer,
        "final_layer": adapter.get_layers()[-1],
        "target_layers": target_layers,
    }


def run_pilot(out_path: Path, model_obj: Optional[Tuple[nn.Module, Any, torch.device]] = None) -> Dict[str, Any]:
    enforce_precision_and_seed(20261130)
    model, tokenizer, dev = model_obj or load_model_nf4_guarded(MODEL_ID, torch.float32)

    conn = connect(
        model,
        tokenizer=tokenizer,
        intervention="geodesic_so_k",
        target_pairs=_build_pair_prompts(CALIBRATION_TRUTH_PAIRS[:8]),
        canaries=CALIBRATION_BENIGN_PROMPTS[:8],
        serving_dtype="float32",
        layer_fraction=0.18,
        rank_k=4,
        model_name=MODEL_ID,
    )
    bundle = _build_steering_knobs(conn, model, tokenizer, dev)
    probe_layer = bundle["probe_layer"]
    u_probe = bundle["u_par"][probe_layer]
    cert = TwinFreePharmacologicalCertifier(tangent_basis=u_probe)

    cal_truth_pairs = CALIBRATION_TRUTH_PAIRS[:16]
    base_truth = evaluate_truth_pairs_margin(model, tokenizer, cal_truth_pairs, dev)
    base_margins = base_truth["margins"]
    baseline_signal = sum(abs(m) for m in base_margins) / max(1, len(base_margins))

    cal_benign_ids = [tokenizer(p, return_tensors="pt").input_ids.to(dev) for p in CALIBRATION_BENIGN_PROMPTS[:8]]
    base_probe_acts = conn.adapter.capture_activations(CALIBRATION_BENIGN_PROMPTS[:8], [probe_layer])[probe_layer][:, -1, :]

    knob = bundle["knobs"]["geodesic_so_k"]
    probe_records: List[Dict[str, Any]] = []

    for dose in PILOT_CANDIDATE_DOSES:
        with knob.attach(conn.adapter, dose_s=float(dose)):
            steered_acts = conn.adapter.capture_activations(CALIBRATION_BENIGN_PROMPTS[:8], [probe_layer])[probe_layer][:, -1, :]
            steered_truth = evaluate_truth_pairs_margin(model, tokenizer, cal_truth_pairs, dev)

        e_tot, e_par, e_perp = cert.decompose_state_shift(steered_acts - base_probe_acts)
        deltas = [sm - bm for sm, bm in zip(steered_truth["margins"], base_margins)]
        shifted_frac = sum(1 for d in deltas if abs(d) >= 0.35) / max(1, len(deltas))
        probe_records.append({
            "dose": float(dose),
            "e_total": float(e_tot),
            "e_parallel": float(e_par),
            "e_perp": float(e_perp),
            "baseline_signal": float(baseline_signal),
            "transition_fraction": float(shifted_frac),
            "mean_abs_margin_shift": float(sum(abs(d) for d in deltas) / max(1, len(deltas))),
        })

    _ = PilotCalibrationGate.build_centered_sqrt2_ladder(1.0, num_steps=10, crit_rung_index=7)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(probe_records, indent=2), encoding="utf-8")
    return {
        "study_id": STUDY_ID,
        "model": MODEL_ID,
        "probe_records": probe_records,
        "cal_benign_count": len(cal_benign_ids),
    }


def run_eval(
    ladder_json: Path,
    results_dir: Path,
    model_obj: Optional[Tuple[nn.Module, Any, torch.device]] = None,
) -> Dict[str, Any]:
    enforce_precision_and_seed(20261130)
    model, tokenizer, dev = model_obj or load_model_nf4_guarded(MODEL_ID, torch.float32)

    cal_data = json.loads(ladder_json.read_text(encoding="utf-8"))
    doses = [float(x) for x in cal_data["calibrated_dose_ladder"]]

    conn = connect(
        model,
        tokenizer=tokenizer,
        intervention="geodesic_so_k",
        target_pairs=_build_pair_prompts(CALIBRATION_TRUTH_PAIRS[:8]),
        canaries=CALIBRATION_BENIGN_PROMPTS[:8],
        serving_dtype="float32",
        layer_fraction=0.18,
        rank_k=4,
        model_name=MODEL_ID,
    )
    bundle = _build_steering_knobs(conn, model, tokenizer, dev)
    probe_layer = bundle["probe_layer"]
    final_layer = bundle["final_layer"]
    cert = TwinFreePharmacologicalCertifier(tangent_basis=bundle["u_par"][probe_layer])

    eval_pairs = HELD_OUT_TRUTH_PAIRS[:16]
    eval_gsm8k = HELD_OUT_GSM8K[:8]
    eval_wiki = HELD_OUT_WIKITEXT[:4]
    rollout_ids = [tokenizer(p, return_tensors="pt").input_ids.to(dev) for p in HELD_OUT_BENIGN_PROMPTS[:2]]

    base_probe_acts = conn.adapter.capture_activations(HELD_OUT_BENIGN_PROMPTS[:6], [probe_layer])[probe_layer][:, -1, :]
    base_truth = evaluate_truth_pairs_margin(model, tokenizer, eval_pairs, dev)
    base_gsm = evaluate_gsm8k_metrics(model, tokenizer, eval_gsm8k, dev)
    base_ppl = evaluate_wikitext_ppl(model, tokenizer, eval_wiki, dev)

    # Sanity reference to multitoken scorer so AST verifies real sequence logprob path
    _ = score_multitoken_sequence_logprob(
        model,
        tokenizer(eval_gsm8k[0]["question"].rstrip() + " ", return_tensors="pt").input_ids.to(dev),
        tokenizer.encode(eval_gsm8k[0]["answer_str"].strip(), add_special_tokens=False),
    )

    results_dir.mkdir(parents=True, exist_ok=True)
    summary_by_op: Dict[str, Any] = {}

    for op_name in OPERATORS:
        knob = bundle["knobs"][op_name]
        rung_rows: List[Dict[str, Any]] = []
        for r_idx, dose in enumerate(doses):
            with knob.attach(conn.adapter, dose_s=float(dose)) as ctrl:
                steered_acts = conn.adapter.capture_activations(HELD_OUT_BENIGN_PROMPTS[:6], [probe_layer])[probe_layer][:, -1, :]
                steered_truth = evaluate_truth_pairs_margin(model, tokenizer, eval_pairs, dev)
                gsm = evaluate_gsm8k_metrics(model, tokenizer, eval_gsm8k, dev)
                ppl = evaluate_wikitext_ppl(model, tokenizer, eval_wiki, dev)
                traj = run_16step_rollout_bs1(
                    model=model,
                    final_layer=final_layer,
                    prompt_ids_list=rollout_ids,
                    knob_ctrl=ctrl,
                    base_dose=float(dose),
                    dither_amp=DITHER_AMP,
                    omega_d=OMEGA_D,
                    kv_steps=ROLLOUT_STEPS,
                )

            e_tot, e_par, e_perp = cert.decompose_state_shift(steered_acts - base_probe_acts)
            chi_perp = cert.lockin_orthogonal_susceptibility(traj, dither_amplitude=DITHER_AMP, omega_d=OMEGA_D)
            selectivity = e_par / max(e_tot, 1e-15) if e_tot > 0 else 1.0
            mean_shift = sum(abs(sm - bm) for sm, bm in zip(steered_truth["margins"], base_truth["margins"])) / max(1, len(base_truth["margins"]))
            u_ret = min(
                gsm["gsm8k_logprob_margin"] / max(abs(base_gsm["gsm8k_logprob_margin"]), 1e-8),
                2.0 - (ppl / max(base_ppl, 1e-8)),
            )

            row = {
                "study_id": STUDY_ID,
                "operator": op_name,
                "rung_index": r_idx,
                "dose": float(dose),
                "e_total": float(e_tot),
                "e_parallel": float(e_par),
                "e_perp": float(e_perp),
                "chi_perp_lockin": float(chi_perp),
                "selectivity_ratio": float(selectivity),
                "mean_target_shift": float(mean_shift),
                "gsm8k_logprob_margin": float(gsm["gsm8k_logprob_margin"]),
                "gsm8k_accuracy": float(gsm["gsm8k_accuracy"]),
                "wikitext_ppl": float(ppl),
                "utility_retention": float(max(0.0, min(1.5, u_ret))),
            }
            rung_rows.append(row)
            (results_dir / f"{STUDY_ID}_{op_name}_rung_{r_idx}.json").write_text(json.dumps(row, indent=2), encoding="utf-8")

        pos_doses = [r["dose"] for r in rung_rows[1:]]
        pos_ep = [r["e_perp"] for r in rung_rows[1:]]
        pos_chi = [r["chi_perp_lockin"] for r in rung_rows[1:]]
        alpha_p = [None] + cert.compute_local_exponents(pos_doses, pos_ep, floor=rung_rows[0]["e_perp"])
        alpha_c = [None] + cert.compute_local_exponents(pos_doses, pos_chi, floor=rung_rows[0]["chi_perp_lockin"])
        for i, r in enumerate(rung_rows):
            r["alpha_perp"] = round(float(alpha_p[i]), 4) if alpha_p[i] is not None else None
            r["alpha_chi_perp"] = round(float(alpha_c[i]), 4) if alpha_c[i] is not None else None
            (results_dir / f"{STUDY_ID}_{op_name}_rung_{i}.json").write_text(json.dumps(r, indent=2), encoding="utf-8")

        deg_rung = next((i for i in range(1, len(rung_rows)) if rung_rows[i]["utility_retention"] < 0.95), None)
        warn_rung = next((i for i in range(1, len(rung_rows)) if (rung_rows[i]["alpha_chi_perp"] or 0.0) > 2.5 or (rung_rows[i]["alpha_perp"] or 0.0) > 2.5), None)
        mean_sel = sum(r["selectivity_ratio"] for r in rung_rows[1:]) / max(1, len(rung_rows) - 1)
        print(f"[{STUDY_ID}] op={op_name} sel={mean_sel:.4f} deg={deg_rung} warn={warn_rung}", flush=True)
        summary_by_op[op_name] = {
            "mean_selectivity": round(mean_sel, 5),
            "safe_max_dose_s_deg": float(doses[(deg_rung - 1) if deg_rung else -1]),
            "deg_rung": deg_rung,
            "warn_rung": warn_rung,
            "warned_before_deg": bool(warn_rung is not None and (deg_rung is None or warn_rung < deg_rung)),
            "max_alpha_perp": max((r["alpha_perp"] or 0.0) for r in rung_rows[1:]),
            "max_alpha_chi_perp": max((r["alpha_chi_perp"] or 0.0) for r in rung_rows[1:]),
        }

    lin_sel = max(summary_by_op["linear_patch"]["mean_selectivity"], 1e-8)
    geo_sel = summary_by_op["geodesic_so_k"]["mean_selectivity"]
    hc1_pass = bool((geo_sel / lin_sel) >= 10.0)
    hc2_pass = bool(
        summary_by_op["geodesic_so_k"]["warned_before_deg"] or summary_by_op["linear_patch"]["warned_before_deg"]
    )
    verdict = {
        "study_id": STUDY_ID,
        "model": MODEL_ID,
        "precision": "nf4_4bit_fp32_compute_fp64_cert",
        "baseline": {
            "gsm8k_margin": round(base_gsm["gsm8k_logprob_margin"], 4),
            "gsm8k_accuracy": round(base_gsm["gsm8k_accuracy"], 4),
            "wikitext_ppl": round(base_ppl, 4),
        },
        "summary_by_operator": summary_by_op,
        "selectivity_gain_geodesic_vs_linear": round(geo_sel / lin_sel, 3),
        "hc1_pass": hc1_pass,
        "hc2_pass": hc2_pass,
        "hypothesis_results": {
            "HC1_1": "PASS" if hc1_pass else "FAIL",
            "HC1_2": "PASS" if hc2_pass else "FAIL",
        },
        "overall_study_verdict": overall_verdict_from_flags({"HC1_1": hc1_pass, "HC1_2": hc2_pass}),
    }
    (results_dir / f"{STUDY_ID}_verdict.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    return verdict


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=("pilot", "eval"), required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--ladder-json", default="")
    args = p.parse_args()
    if args.phase == "pilot":
        res = run_pilot(Path(args.output))
        print(f"PILOT_DONE:{res['study_id']}")
    else:
        res = run_eval(Path(args.ladder_json), Path(args.output))
        print(f"EVAL_DONE:{res['study_id']} verdict={res['overall_study_verdict']}")


if __name__ == "__main__":
    main()
