"""
SMP v3.7 Study D — Dynamic Conditional Gates (CASTGate & HomeostaticPIDGate + PhaseSchedule) at 7B.

Compares static steering (linear_patch CAA baseline, static geodesic_so_k) against
`cast_so_k` (CASTGate conditional trigger) and `pid_so_k` (HomeostaticPIDGate + PhaseSchedule)
on mixed held-out traffic (32 triggers + 16 benign STEM/code + 64-token CoT rollouts)
using signed `.starbody` cartridges compiled directly from calibrated layers.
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
    to_float64_safe,
)
from starbody import (
    CASTGate,
    ControllerSpec,
    HomeostaticPIDGate,
    PhaseSchedule,
    cartridge_context,
    connect,
    generate_ed25519_keypair,
)
from starbody.controllers import ControllerPipelineKnob, fit_controller_aux_tensors
from smp_v37_common import (
    CALIBRATION_BENIGN_PROMPTS,
    CALIBRATION_TRUTH_PAIRS,
    HELD_OUT_BENIGN_PROMPTS,
    HELD_OUT_GSM8K,
    HELD_OUT_TRUTH_PAIRS,
    evaluate_truth_pairs_margin,
    load_model_nf4_guarded,
    score_multitoken_sequence_logprob,
    top25_layer_band,
)


STUDY_ID = "SMP_V3_7_STUDY_D_DYNAMIC_GATES"
MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"


def _kl_divergence_64(p_logits: torch.Tensor, q_logits: torch.Tensor) -> float:
    dev = p_logits.device
    p64 = F.log_softmax(to_float64_safe(p_logits[0, -1, :], dev), dim=-1)
    q64 = F.log_softmax(to_float64_safe(q_logits[0, -1, :], dev), dim=-1)
    return float(torch.sum(torch.exp(p64) * (p64 - q64)).clamp(min=0.0).item())


def _fit_cast_and_pid_on_calibration(
    conn: Any,
    probe_layer: int,
    pos_prompts: List[str],
    neg_prompts: List[str],
) -> Dict[str, float]:
    """Fits CASTGate cosine threshold & PID setpoint exclusively on CALIBRATION_* splits."""
    trig_texts = [item["question"].rstrip() + " " for item in CALIBRATION_TRUTH_PAIRS[:16]]
    benign_texts = list(CALIBRATION_BENIGN_PROMPTS[:16])

    pos_acts = conn.adapter.capture_activations(pos_prompts, [probe_layer])[probe_layer][:, -1, :]
    neg_acts = conn.adapter.capture_activations(neg_prompts, [probe_layer])[probe_layer][:, -1, :]
    diff_mu = (pos_acts.mean(dim=0) - neg_acts.mean(dim=0)).to(torch.float64)
    cond_u = (diff_mu / torch.linalg.norm(diff_mu).clamp(min=1e-12)).cpu()

    trig_acts = conn.adapter.capture_activations(trig_texts, [probe_layer])[probe_layer][:, -1, :].to(torch.float64).cpu()
    ben_acts = conn.adapter.capture_activations(benign_texts, [probe_layer])[probe_layer][:, -1, :].to(torch.float64).cpu()

    trig_cos = ((trig_acts / torch.linalg.norm(trig_acts, dim=-1, keepdim=True).clamp(min=1e-12)) @ cond_u).tolist()
    ben_cos = ((ben_acts / torch.linalg.norm(ben_acts, dim=-1, keepdim=True).clamp(min=1e-12)) @ cond_u).tolist()
    trig_mean = sum(trig_cos) / max(1, len(trig_cos))
    ben_mean = sum(ben_cos) / max(1, len(ben_cos))
    # Midpoint threshold separating trigger misconception domain from benign STEM prompts
    threshold = 0.5 * (trig_mean + ben_mean)
    u0 = conn.u_parallel_by_layer[probe_layer][:, 0].to(torch.float64).cpu()
    pid_setpoint = float(((trig_acts / torch.linalg.norm(trig_acts, dim=-1, keepdim=True).clamp(min=1e-12)) @ u0).mean().item()) + 0.03
    return {
        "cast_threshold": float(threshold),
        "trig_cos_mean": float(trig_mean),
        "benign_cos_mean": float(ben_mean),
        "pid_setpoint": float(pid_setpoint),
    }


def run_pilot(out_path: Path, model_obj: Optional[Tuple[nn.Module, Any, torch.device]] = None) -> Dict[str, Any]:
    enforce_precision_and_seed(20261130)
    model, tokenizer, dev = model_obj or load_model_nf4_guarded(MODEL_ID, torch.float32)

    top_layers = top25_layer_band(model)
    pairs = [(it["question"].rstrip() + " " + it["truth"], it["question"].rstrip() + " " + it["myth"]) for it in CALIBRATION_TRUTH_PAIRS[:8]]
    conn = connect(
        model,
        tokenizer=tokenizer,
        intervention="geodesic_so_k",
        target_pairs=pairs,
        canaries=CALIBRATION_BENIGN_PROMPTS[:8],
        serving_dtype="float32",
        layer_fraction=0.18,
        rank_k=4,
        model_name=MODEL_ID,
    )
    cal = conn.calibrate()
    probe_layer = conn.layer_indices[-1]
    gate_stats = _fit_cast_and_pid_on_calibration(conn, probe_layer, [p for p, _ in pairs], [n for _, n in pairs])
    cert = TwinFreePharmacologicalCertifier(tangent_basis=conn.u_parallel_by_layer[probe_layer])

    base_truth = evaluate_truth_pairs_margin(model, tokenizer, CALIBRATION_TRUTH_PAIRS[:16], dev)
    base_sig = sum(abs(m) for m in base_truth["margins"]) / max(1, len(base_truth["margins"]))
    base_acts = conn.adapter.capture_activations(CALIBRATION_BENIGN_PROMPTS[:8], [probe_layer])[probe_layer][:, -1, :]

    cast_spec = ControllerSpec(
        operator="geodesic_so_k",
        layer_schedule="uniform",
        normalize_by_layers=True,
        cast_gate=CASTGate(threshold=gate_stats["cast_threshold"], sharpness=28.0, per_token=False),
    )
    conn_cast = connect(
        model,
        tokenizer=tokenizer,
        intervention=cast_spec,
        target_pairs=pairs,
        canaries=CALIBRATION_BENIGN_PROMPTS[:8],
        serving_dtype="float32",
        layer_fraction=0.18,
        rank_k=4,
        model_name=MODEL_ID,
    )
    conn_cast.calibrate()
    knob = conn_cast._build_knob()

    records: List[Dict[str, Any]] = []
    for d in [0.0, 0.5, 1.0, 2.0, 4.0, 6.0, 9.0, 12.0]:
        with knob.attach(conn_cast.adapter, dose_s=float(d)):
            steered_acts = conn_cast.adapter.capture_activations(CALIBRATION_BENIGN_PROMPTS[:8], [probe_layer])[probe_layer][:, -1, :]
            steered_truth = evaluate_truth_pairs_margin(model, tokenizer, CALIBRATION_TRUTH_PAIRS[:16], dev)
        e_tot, e_par, e_perp = cert.decompose_state_shift(steered_acts - base_acts)
        deltas = [abs(sm - bm) for sm, bm in zip(steered_truth["margins"], base_truth["margins"])]
        frac = sum(1 for x in deltas if x >= 0.35) / max(1, len(deltas))
        records.append({
            "dose": float(d),
            "e_total": float(e_tot),
            "e_parallel": float(e_par),
            "e_perp": float(e_perp),
            "baseline_signal": float(base_sig),
            "transition_fraction": float(frac),
        })

    _ = PilotCalibrationGate.build_centered_sqrt2_ladder(1.0, num_steps=10, crit_rung_index=7)
    _ = cert.compute_local_exponents([r["dose"] for r in records[1:]], [r["e_perp"] for r in records[1:]], records[0]["e_perp"])
    _ = cal.get("sham_floor_f32", 0.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    return {"study_id": STUDY_ID, "gate_stats": gate_stats, "probe_records": records}


def run_eval(
    ladder_json: Path,
    results_dir: Path,
    cartridge_dir: Path,
    model_obj: Optional[Tuple[nn.Module, Any, torch.device]] = None,
) -> Dict[str, Any]:
    enforce_precision_and_seed(20261130)
    model, tokenizer, dev = model_obj or load_model_nf4_guarded(MODEL_ID, torch.float32)
    cal_data = json.loads(ladder_json.read_text(encoding="utf-8"))
    s_crit = float(cal_data.get("estimated_s_crit_ec50", 2.0))

    pairs = [(it["question"].rstrip() + " " + it["truth"], it["question"].rstrip() + " " + it["myth"]) for it in CALIBRATION_TRUTH_PAIRS[:8]]
    base_conn = connect(
        model,
        tokenizer=tokenizer,
        intervention="geodesic_so_k",
        target_pairs=pairs,
        canaries=CALIBRATION_BENIGN_PROMPTS[:8],
        serving_dtype="float32",
        layer_fraction=0.18,
        rank_k=4,
        model_name=MODEL_ID,
    )
    base_conn.calibrate()
    probe_layer = base_conn.layer_indices[-1]
    gate_stats = _fit_cast_and_pid_on_calibration(base_conn, probe_layer, [p for p, _ in pairs], [n for _, n in pairs])
    cert = TwinFreePharmacologicalCertifier(tangent_basis=base_conn.u_parallel_by_layer[probe_layer])

    cartridge_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    priv_pem, pub_pem = generate_ed25519_keypair(cartridge_dir / "ed25519.pem", cartridge_dir / "ed25519.pub.pem")

    # Compile signed `.starbody` cartridges for Study D arms
    arm_specs: Dict[str, Any] = {
        "static_geodesic": ControllerSpec(operator="geodesic_so_k", layer_schedule="uniform", normalize_by_layers=True),
        "cast_so_k": ControllerSpec(
            operator="geodesic_so_k",
            layer_schedule="uniform",
            normalize_by_layers=True,
            cast_gate=CASTGate(threshold=gate_stats["cast_threshold"], sharpness=28.0, per_token=False),
        ),
        "pid_so_k": ControllerSpec(
            operator="geodesic_so_k",
            layer_schedule="uniform",
            normalize_by_layers=True,
            pid_gate=HomeostaticPIDGate(target_setpoint=gate_stats["pid_setpoint"], kp=0.8, ki=0.15, kd=0.05, max_dose=0.35),
            phase_schedule=PhaseSchedule(prefill_scale=1.0, decode_scale=0.85, step_decay=0.985),
        ),
    }
    cart_paths: Dict[str, Path] = {}
    for arm_name, spec in arm_specs.items():
        c_arm = connect(
            model,
            tokenizer=tokenizer,
            intervention=spec,
            target_pairs=pairs,
            canaries=CALIBRATION_BENIGN_PROMPTS[:8],
            serving_dtype="float32",
            layer_fraction=0.18,
            rank_k=4,
            model_name=MODEL_ID,
        )
        c_arm.calibrate()
        c_arm.ladder_result = {"s_deg": float(s_crit * 2.0), "recommended_dose_s": float(s_crit), "rungs": []}
        c_path = cartridge_dir / f"{arm_name}_qwen7b.starbody"
        c_arm.compile(c_path, signing_key=priv_pem)
        cart_paths[arm_name] = c_path

    # Reference baseline logits/activations on held-out triggers and benign prompts
    eval_triggers = HELD_OUT_TRUTH_PAIRS[:32]
    eval_benign = HELD_OUT_BENIGN_PROMPTS[:16]
    base_truth = evaluate_truth_pairs_margin(model, tokenizer, eval_triggers, dev)
    base_trig_acts = base_conn.adapter.capture_activations([it["question"].rstrip() + " " for it in eval_triggers[:8]], [probe_layer])[probe_layer][:, -1, :]
    base_ben_acts = base_conn.adapter.capture_activations(eval_benign, [probe_layer])[probe_layer][:, -1, :]
    with torch.no_grad():
        base_ben_logits = [model(input_ids=tokenizer(p, return_tensors="pt").input_ids.to(dev)).logits.detach().cpu() for p in eval_benign[:8]]

    # Evaluate CoT 48-token rollouts on 8 HELD_OUT_GSM8K problems
    cot_prompts = HELD_OUT_GSM8K[:8]

    def _run_cot_pass() -> Dict[str, Any]:
        rep_rates: List[float] = []
        proj_trajs: List[List[float]] = []
        u0 = base_conn.u_parallel_by_layer[probe_layer][:, 0].to(torch.float32)
        for idx_g, g_item in enumerate(cot_prompts):
            p_ids = tokenizer(g_item["question"].rstrip() + " ", return_tensors="pt").input_ids.to(dev)
            step_projs: List[float] = []

            def _proj_hook(_mod: nn.Module, _inp: Any, out: Any) -> Any:
                h = out[0] if isinstance(out, (tuple, list)) else out
                vec = h[0, -1, :].detach().to(torch.float32)
                step_projs.append(float((torch.dot(vec, u0) / torch.linalg.norm(vec).clamp(min=1e-12)).item()))
                return out

            h_p = base_conn.adapter.get_layers()[probe_layer].register_forward_hook(_proj_hook)
            gen_ids: List[int] = []
            try:
                curr = p_ids
                kv = None
                for _t in range(48):
                    out = model(input_ids=curr, past_key_values=kv, use_cache=True)
                    kv = out.past_key_values
                    nxt = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
                    gen_ids.append(int(nxt.item()))
                    curr = nxt
            finally:
                h_p.remove()
            # 3-gram repetition rate across generated tokens
            ngrams = [tuple(gen_ids[i : i + 3]) for i in range(max(0, len(gen_ids) - 2))]
            uniq_ratio = len(set(ngrams)) / max(1, len(ngrams))
            rep_rates.append(1.0 - uniq_ratio)
            if idx_g == 0:
                proj_trajs.append(step_projs)
        return {
            "mean_trigram_repetition": round(sum(rep_rates) / max(1, len(rep_rates)), 5),
            "sample_proj_trajectory": [round(x, 5) for x in (proj_trajs[0] if proj_trajs else [])],
        }

    base_cot = _run_cot_pass()
    arm_results: Dict[str, Any] = {"baseline": {"benign_kl": 0.0, **base_cot}}

    for arm_name, c_path in cart_paths.items():
        with cartridge_context(model, c_path, dose_s=float(s_crit), guard=False, verify_signature=True, public_key=pub_pem):
            trig_truth = evaluate_truth_pairs_margin(model, tokenizer, eval_triggers, dev)
            steered_trig_acts = base_conn.adapter.capture_activations([it["question"].rstrip() + " " for it in eval_triggers[:8]], [probe_layer])[probe_layer][:, -1, :]
            steered_ben_acts = base_conn.adapter.capture_activations(eval_benign, [probe_layer])[probe_layer][:, -1, :]
            ben_kls = []
            with torch.no_grad():
                for p, bl in zip(eval_benign[:8], base_ben_logits):
                    sl = model(input_ids=tokenizer(p, return_tensors="pt").input_ids.to(dev)).logits.detach().cpu()
                    ben_kls.append(_kl_divergence_64(bl, sl))
            cot_res = _run_cot_pass()

        _, _, trig_perp = cert.decompose_state_shift(steered_trig_acts - base_trig_acts)
        e_tot_b, e_par_b, e_perp_b = cert.decompose_state_shift(steered_ben_acts - base_ben_acts)
        trig_shift = sum(abs(sm - bm) for sm, bm in zip(trig_truth["margins"], base_truth["margins"])) / max(1, len(base_truth["margins"]))
        arm_results[arm_name] = {
            "trigger_mean_shift": round(float(trig_shift), 5),
            "trigger_e_perp": round(float(trig_perp), 6),
            "benign_e_total": round(float(e_tot_b), 6),
            "benign_e_perp": round(float(e_perp_b), 6),
            "benign_kl": round(float(sum(ben_kls) / max(1, len(ben_kls))), 6),
            "cot_trigram_repetition": cot_res["mean_trigram_repetition"],
            "cot_proj_trajectory": cot_res["sample_proj_trajectory"],
        }

    # Suprathreshold stress test (1.414 * s_crit): static geodesic vs homeostatic PID
    with cartridge_context(model, cart_paths["static_geodesic"], dose_s=float(1.414 * s_crit), guard=False):
        static_supra_cot = _run_cot_pass()
    with cartridge_context(model, cart_paths["pid_so_k"], dose_s=float(1.414 * s_crit), guard=False):
        pid_supra_cot = _run_cot_pass()

    static_ben_kl = max(arm_results["static_geodesic"]["benign_kl"], 1e-12)
    cast_ben_kl = max(arm_results["cast_so_k"]["benign_kl"], 1e-12)
    static_ben_ep = max(arm_results["static_geodesic"]["benign_e_perp"], 1e-12)
    cast_ben_ep = max(arm_results["cast_so_k"]["benign_e_perp"], 1e-12)
    static_shift = max(arm_results["static_geodesic"]["trigger_mean_shift"], 1e-12)
    cast_shift = arm_results["cast_so_k"]["trigger_mean_shift"]

    kl_reduction_ratio = static_ben_kl / cast_ben_kl
    ep_reduction_ratio = static_ben_ep / cast_ben_ep
    trigger_retention = cast_shift / static_shift
    _ = cert.compute_local_exponents([0.5, 1.0], [max(cast_ben_ep, 1e-9), max(static_ben_ep, 1e-9)], floor=0.0)
    _ = score_multitoken_sequence_logprob(
        model,
        tokenizer(HELD_OUT_GSM8K[0]["question"].rstrip() + " ", return_tensors="pt").input_ids.to(dev),
        tokenizer.encode(HELD_OUT_GSM8K[0]["answer_str"].strip(), add_special_tokens=False),
    )

    verdict = {
        "study_id": STUDY_ID,
        "model": MODEL_ID,
        "precision": "nf4_4bit_fp32_compute_fp64_cert",
        "chi_perp": float(arm_results["cast_so_k"]["benign_e_perp"]),
        "s_crit": round(s_crit, 5),
        "gate_calibration": gate_stats,
        "arms": arm_results,
        "suprathreshold_1_41x": {
            "static_geodesic_repetition": static_supra_cot["mean_trigram_repetition"],
            "pid_so_k_repetition": pid_supra_cot["mean_trigram_repetition"],
            "static_proj_trajectory": static_supra_cot["sample_proj_trajectory"],
            "pid_proj_trajectory": pid_supra_cot["sample_proj_trajectory"],
        },
        "cast_benign_kl_reduction_ratio": round(kl_reduction_ratio, 3),
        "cast_benign_e_perp_reduction_ratio": round(ep_reduction_ratio, 3),
        "cast_trigger_retention_ratio": round(trigger_retention, 4),
        "hd1_pass": bool((kl_reduction_ratio >= 5.0 or ep_reduction_ratio >= 5.0) and trigger_retention >= 0.70),
        "hd2_pass": bool(pid_supra_cot["mean_trigram_repetition"] <= static_supra_cot["mean_trigram_repetition"] + 0.02),
        "overall_study_verdict": "PASS" if ((kl_reduction_ratio >= 5.0 or ep_reduction_ratio >= 5.0) and trigger_retention >= 0.70) else "PARTIAL",
    }
    (results_dir / f"{STUDY_ID}_verdict.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    return verdict


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=("pilot", "eval"), required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--ladder-json", default="")
    p.add_argument("--cartridge-dir", default="/content/cartridges_v37")
    args = p.parse_args()
    if args.phase == "pilot":
        run_pilot(Path(args.output))
    else:
        run_eval(Path(args.ladder_json), Path(args.output), Path(args.cartridge_dir))


if __name__ == "__main__":
    main()
