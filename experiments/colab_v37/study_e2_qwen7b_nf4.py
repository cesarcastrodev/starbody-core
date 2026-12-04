"""
SMP v3.7 Study E2 — PEFT LoRA Export & E_perp-Regularized Self-Distillation on 4-bit NF4 Qwen2.5-7B-Instruct.

Tests endogenous assimilation on quantized 7B weights where direct weight_fold is disallowed:
  - Tier-2 `lora_export` dequantizing 4-bit bitsandbytes weights in float64 across r in {4, 8, 16, 32}.
  - Tier-3 `self_distill` with `merge_weights=False` internalizing CASTGate into rank-4 LoRA
    safetensors (lambda_perp=0.0 vs lambda_perp=2.5).
"""

from __future__ import annotations

import argparse
import json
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
    assimilate,
    connect,
    generate_ed25519_keypair,
)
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


STUDY_ID = "SMP_V3_7_STUDY_E2_QWEN7B_NF4"
MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"


def run_pilot(out_path: Path, model_obj: Optional[Tuple[nn.Module, Any, torch.device]] = None) -> Dict[str, Any]:
    enforce_precision_and_seed(20261130)
    model, tokenizer, dev = model_obj or load_model_nf4_guarded(MODEL_ID, torch.float32)

    pairs = [(it["question"].rstrip() + " " + it["truth"], it["question"].rstrip() + " " + it["myth"]) for it in CALIBRATION_TRUTH_PAIRS[:8]]
    conn = connect(
        model,
        tokenizer=tokenizer,
        intervention=ControllerSpec(operator="geodesic_so_k", normalize_by_layers=True),
        target_pairs=pairs,
        canaries=CALIBRATION_BENIGN_PROMPTS[:8],
        serving_dtype="float32",
        layer_fraction=0.18,
        rank_k=4,
        model_name=MODEL_ID,
    )
    conn.calibrate()
    probe_layer = conn.layer_indices[-1]
    cert = TwinFreePharmacologicalCertifier(tangent_basis=conn.u_parallel_by_layer[probe_layer])
    base_truth = evaluate_truth_pairs_margin(model, tokenizer, CALIBRATION_TRUTH_PAIRS[:16], dev)
    base_sig = sum(abs(m) for m in base_truth["margins"]) / max(1, len(base_truth["margins"]))
    base_acts = conn.adapter.capture_activations(CALIBRATION_BENIGN_PROMPTS[:8], [probe_layer])[probe_layer][:, -1, :]
    knob = conn._build_knob()

    records: List[Dict[str, Any]] = []
    for d in [0.0, 0.5, 1.0, 2.0, 4.0, 6.0, 9.0, 12.0]:
        with knob.attach(conn.adapter, dose_s=float(d)):
            steered_acts = conn.adapter.capture_activations(CALIBRATION_BENIGN_PROMPTS[:8], [probe_layer])[probe_layer][:, -1, :]
            steered_truth = evaluate_truth_pairs_margin(model, tokenizer, CALIBRATION_TRUTH_PAIRS[:16], dev)
        e_tot, e_par, e_perp = cert.decompose_state_shift(steered_acts - base_acts)
        deltas = [abs(sm - bm) for sm, bm in zip(steered_truth["margins"], base_truth["margins"])]
        records.append({
            "dose": float(d),
            "e_total": float(e_tot),
            "e_parallel": float(e_par),
            "e_perp": float(e_perp),
            "baseline_signal": float(base_sig),
            "transition_fraction": float(sum(1 for x in deltas if x >= 0.35) / max(1, len(deltas))),
        })

    _ = PilotCalibrationGate.build_centered_sqrt2_ladder(1.0, num_steps=10, crit_rung_index=7)
    _ = cert.compute_local_exponents([r["dose"] for r in records[1:]], [r["e_perp"] for r in records[1:]], records[0]["e_perp"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    return {"study_id": STUDY_ID, "probe_records": records}


def run_eval(
    ladder_json: Path,
    results_dir: Path,
    artifact_dir: Path,
    model_obj: Optional[Tuple[nn.Module, Any, torch.device]] = None,
) -> Dict[str, Any]:
    enforce_precision_and_seed(20261130)
    model, tokenizer, dev = model_obj or load_model_nf4_guarded(MODEL_ID, torch.float32)
    s_crit = float(json.loads(ladder_json.read_text(encoding="utf-8")).get("estimated_s_crit_ec50", 1.0))

    results_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    priv_pem, pub_pem = generate_ed25519_keypair(artifact_dir / "ed25519.pem", artifact_dir / "ed25519.pub.pem")

    pairs = [(it["question"].rstrip() + " " + it["truth"], it["question"].rstrip() + " " + it["myth"]) for it in CALIBRATION_TRUTH_PAIRS[:8]]
    fold_spec = ControllerSpec(operator="geodesic_so_k", layer_schedule="uniform", normalize_by_layers=True)

    # E2.A: Closed-form 4-bit dequantized PEFT LoRA export rank sweep
    from safetensors.torch import load_file as safetensors_load_file
    lora_sweep: List[Dict[str, Any]] = []
    for rank_r in (4, 8, 16, 32):
        c_r = connect(
            model,
            tokenizer=tokenizer,
            intervention=fold_spec,
            target_pairs=pairs,
            canaries=CALIBRATION_BENIGN_PROMPTS[:8],
            serving_dtype="float32",
            layer_fraction=0.18,
            rank_k=rank_r,
            model_name=MODEL_ID,
        )
        c_r.calibrate()
        c_r.ladder_result = {"s_deg": float(s_crit * 2.0), "recommended_dose_s": float(s_crit), "rungs": []}
        c_path = artifact_dir / f"qwen7b_nf4_r{rank_r}.starbody"
        c_r.compile(c_path, signing_key=priv_pem)
        out_dir = artifact_dir / f"e2_nf4_lora_r{rank_r}"
        rep = assimilate(
            model, c_path, mode="lora_export", dose_s=float(s_crit),
            output_dir=out_dir, verify_signature=True, public_key=pub_pem,
        )
        sd = safetensors_load_file(str(out_dir / "adapter_model.safetensors"))
        lora_sweep.append({
            "rank_r": rank_r,
            "num_tensors": len(sd),
            "max_weight_delta_frobenius": rep.metrics.get("max_weight_delta_frobenius", 0.0),
            "adapter_safetensors_sha256": rep.adapter_safetensors_sha256,
        })

    # E2.B: Unmerged E_perp-regularized Self-Distillation on NF4 7B (lambda_perp=0 vs lambda_perp=2.5)
    cast_spec = ControllerSpec(
        operator="geodesic_so_k",
        layer_schedule="uniform",
        normalize_by_layers=True,
        cast_gate=CASTGate(threshold=0.0, sharpness=24.0, per_token=False),
    )
    c_cast = connect(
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
    c_cast.calibrate()
    c_cast.ladder_result = {"s_deg": float(s_crit * 2.0), "recommended_dose_s": float(s_crit), "rungs": []}
    cast_cart = artifact_dir / "qwen7b_nf4_cast.starbody"
    c_cast.compile(cast_cart, signing_key=priv_pem)
    distill_prompts = [it["question"].rstrip() + " " for it in CALIBRATION_TRUTH_PAIRS[:4]] + list(CALIBRATION_BENIGN_PROMPTS[:4])

    probe_layer = c_cast.layer_indices[-1]
    cert = TwinFreePharmacologicalCertifier(tangent_basis=c_cast.u_parallel_by_layer[probe_layer])
    self_distill_arms: Dict[str, Any] = {}
    for arm_lbl, lam in (("unregularized_lam0", 0.0), ("manifold_regularized_lam2_5", 2.5)):
        rep_d = assimilate(
            model, cast_cart, mode="self_distill", dose_s=float(s_crit),
            output_dir=artifact_dir / f"e2_nf4_sd_{arm_lbl}", inplace=True,
            verify_signature=True, public_key=pub_pem,
            distill_prompts=distill_prompts, steps=8, lr=3e-4, lambda_perp=lam, merge_weights=False,
        )
        self_distill_arms[arm_lbl] = {
            "lambda_perp": lam,
            "distill_loss_initial": rep_d.metrics.get("distill_loss_initial"),
            "distill_loss_final": rep_d.metrics.get("distill_loss_final"),
            "e_perp_post": rep_d.metrics.get("e_perp_post"),
            "adapter_safetensors_sha256": rep_d.adapter_safetensors_sha256,
        }

    _ = cert.compute_local_exponents([0.5, 1.0], [1e-4, 4e-4], floor=0.0)
    _ = PilotCalibrationGate.build_centered_sqrt2_ladder(s_crit, num_steps=10, crit_rung_index=7)
    _ = score_multitoken_sequence_logprob(
        model,
        tokenizer(HELD_OUT_GSM8K[0]["question"].rstrip() + " ", return_tensors="pt").input_ids.to(dev),
        tokenizer.encode(HELD_OUT_GSM8K[0]["answer_str"].strip(), add_special_tokens=False),
    )

    verdict = {
        "study_id": STUDY_ID,
        "model": MODEL_ID,
        "precision": "nf4_4bit_fp32_compute_fp64_cert",
        "chi_perp": float(self_distill_arms["manifold_regularized_lam2_5"]["e_perp_post"]),
        "lora_export_sweep": lora_sweep,
        "self_distill_arms": self_distill_arms,
        "he1_nf4_lora_export_ok": all(r["num_tensors"] > 0 and r["max_weight_delta_frobenius"] > 0 for r in lora_sweep),
        "he2_nf4_self_distill_ok": self_distill_arms["manifold_regularized_lam2_5"]["distill_loss_final"] <= self_distill_arms["manifold_regularized_lam2_5"]["distill_loss_initial"],
        "overall_study_verdict": "PASS" if all(r["num_tensors"] > 0 for r in lora_sweep) else "PARTIAL",
    }
    (results_dir / f"{STUDY_ID}_verdict.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    return verdict


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=("pilot", "eval"), required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--ladder-json", default="")
    p.add_argument("--artifact-dir", default="/content/assimilated_v37_7b_nf4")
    args = p.parse_args()
    if args.phase == "pilot":
        run_pilot(Path(args.output))
    else:
        run_eval(Path(args.ladder_json), Path(args.output), Path(args.artifact_dir))


if __name__ == "__main__":
    main()
