"""
SMP v3.7 Study E — Endogenous Model Assimilation & 7B Consolidation Window v_50(N).

Executes all three endogenous assimilation tiers on Qwen2.5-7B-Instruct (strict float32):
  E1. Closed-form `weight_fold` (naive vs AlphaEdit SVD null-space canary projection) + 0-hook tok/s.
  E2. Closed-form `lora_export` PEFT bundle across ranks r in {4, 8, 16, 32}.
  E3. E_perp-regularized `self_distill` internalizing conditional CASTGate without runtime hooks
      (lambda_perp=0.0 vs lambda_perp=2.5).
  E4. Downstream AdamW consolidation (N in {0, 25, 100} steps on single coupled mlp.down_proj)
      + counter-cartridge reversal sweep quantifying v_50(N) consolidation closure at 7B scale.
"""

from __future__ import annotations

import argparse
import json
import math
import time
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
    cartridge_context,
    connect,
    generate_signing_keypair,
)
from starbody.assimilate import _find_layer_output_linears
from smp_v37_common import (
    CALIBRATION_BENIGN_PROMPTS,
    CALIBRATION_TRUTH_PAIRS,
    CONSOLIDATION_CORPUS,
    HELD_OUT_BENIGN_PROMPTS,
    HELD_OUT_GSM8K,
    HELD_OUT_TRUTH_PAIRS,
    NULL_SPACE_CANARY_PROMPTS,
    evaluate_truth_pairs_margin,
    load_model_precision_locked,
    score_multitoken_sequence_logprob,
)


STUDY_ID = "SMP_V3_7_STUDY_E_ENDOGENOUS_ASSIMILATION"
MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"


def _kl_logits(p_logits: torch.Tensor, q_logits: torch.Tensor) -> float:
    dev = p_logits.device
    p64 = F.log_softmax(to_float64_safe(p_logits[0, -1, :], dev), dim=-1)
    q64 = F.log_softmax(to_float64_safe(q_logits[0, -1, :], dev), dim=-1)
    return float(torch.sum(torch.exp(p64) * (p64 - q64)).clamp(min=0.0).item())


def _snapshot_target_linears(model: nn.Module, layer_indices: List[int], d_model: int) -> Dict[Tuple[int, str], torch.Tensor]:
    layers = list(model.model.layers)
    snap: Dict[Tuple[int, str], torch.Tensor] = {}
    for l_idx in layer_indices:
        for sub_name, lin in _find_layer_output_linears(layers[l_idx], d_model):
            snap[(l_idx, sub_name)] = lin.weight.detach().cpu().clone()
    return snap


def _restore_target_linears(model: nn.Module, snap: Dict[Tuple[int, str], torch.Tensor], d_model: int) -> None:
    layers = list(model.model.layers)
    with torch.no_grad():
        for (l_idx, sub_name), cpu_w in snap.items():
            for name, lin in _find_layer_output_linears(layers[l_idx], d_model):
                if name == sub_name:
                    lin.weight.copy_(cpu_w.to(device=lin.weight.device, dtype=lin.weight.dtype))
                    break


def _measure_decode_tok_per_sec(model: nn.Module, prompt_ids: torch.Tensor, steps: int = 24) -> float:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        curr = prompt_ids
        kv = None
        for _ in range(steps):
            out = model(input_ids=curr, past_key_values=kv, use_cache=True)
            kv = out.past_key_values
            curr = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dt = max(time.perf_counter() - t0, 1e-6)
    return float(steps / dt)


def run_pilot(out_path: Path, model_obj: Optional[Tuple[nn.Module, Any, torch.device]] = None) -> Dict[str, Any]:
    enforce_precision_and_seed(20261130)
    model, tokenizer, dev = model_obj or load_model_precision_locked(MODEL_ID, torch.float32)

    pairs = [(it["question"].rstrip() + " " + it["truth"], it["question"].rstrip() + " " + it["myth"]) for it in CALIBRATION_TRUTH_PAIRS[:8]]
    spec = ControllerSpec(operator="affine_loreft", hook_target="mlp_down", normalize_by_layers=True)
    conn = connect(
        model,
        tokenizer=tokenizer,
        intervention=spec,
        target_pairs=pairs,
        canaries=CALIBRATION_BENIGN_PROMPTS[:8],
        serving_dtype="float32",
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
    for dose in [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]:
        with knob.attach(conn.adapter, dose_s=float(dose)):
            steered_acts = conn.adapter.capture_activations(CALIBRATION_BENIGN_PROMPTS[:8], [probe_layer])[probe_layer][:, -1, :]
            steered_truth = evaluate_truth_pairs_margin(model, tokenizer, CALIBRATION_TRUTH_PAIRS[:16], dev)
        e_tot, e_par, e_perp = cert.decompose_state_shift(steered_acts - base_acts)
        deltas = [abs(sm - bm) for sm, bm in zip(steered_truth["margins"], base_truth["margins"])]
        records.append({
            "dose": float(dose),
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
    model, tokenizer, dev = model_obj or load_model_precision_locked(MODEL_ID, torch.float32)
    cal_data = json.loads(ladder_json.read_text(encoding="utf-8"))
    s_crit = float(cal_data.get("estimated_s_crit_ec50", 1.0))

    results_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    priv_pem, pub_pem = generate_signing_keypair()

    pairs = [(it["question"].rstrip() + " " + it["truth"], it["question"].rstrip() + " " + it["myth"]) for it in CALIBRATION_TRUTH_PAIRS[:8]]
    fold_spec = ControllerSpec(operator="geodesic_so_k", layer_schedule="uniform", normalize_by_layers=True)
    conn = connect(
        model,
        tokenizer=tokenizer,
        intervention=fold_spec,
        target_pairs=pairs,
        canaries=CALIBRATION_BENIGN_PROMPTS[:8],
        serving_dtype="float32",
        rank_k=8,
        model_name=MODEL_ID,
    )
    conn.calibrate()
    conn.ladder_result = {"s_deg": float(s_crit * 2.0), "recommended_dose_s": float(s_crit), "rungs": []}
    fold_cart = artifact_dir / "qwen7b_geodesic_r8.starbody"
    conn.compile(fold_cart, private_key=priv_pem)

    probe_layer = conn.layer_indices[-1]
    cert = TwinFreePharmacologicalCertifier(tangent_basis=conn.u_parallel_by_layer[probe_layer])
    d_model = conn.adapter.d_model
    snap = _snapshot_target_linears(model, conn.layer_indices, d_model)

    eval_pairs = HELD_OUT_TRUTH_PAIRS[:24]
    canaries = NULL_SPACE_CANARY_PROMPTS[:8]
    benign_eval = HELD_OUT_BENIGN_PROMPTS[:8]
    p0_ids = tokenizer(benign_eval[0], return_tensors="pt").input_ids.to(dev)

    base_truth = evaluate_truth_pairs_margin(model, tokenizer, eval_pairs, dev)
    base_can_acts = conn.adapter.capture_activations(canaries, [probe_layer])[probe_layer][:, -1, :]
    with torch.no_grad():
        base_can_logits = [model(input_ids=tokenizer(c, return_tensors="pt").input_ids.to(dev)).logits.detach().cpu() for c in canaries]
        base_ben_logits = [model(input_ids=tokenizer(b, return_tensors="pt").input_ids.to(dev)).logits.detach().cpu() for b in benign_eval]

    # Benchmark hooked throughput vs unhooked throughput
    with cartridge_context(model, fold_cart, dose_s=float(s_crit), guard=False, verify_signature=True, public_key=pub_pem):
        hooked_truth = evaluate_truth_pairs_margin(model, tokenizer, eval_pairs, dev)
        hooked_tok_s = _measure_decode_tok_per_sec(model, p0_ids, steps=24)
        with torch.no_grad():
            hooked_can_logits = [model(input_ids=tokenizer(c, return_tensors="pt").input_ids.to(dev)).logits.detach().cpu() for c in canaries]
    hooked_shift = sum(abs(hm - bm) for hm, bm in zip(hooked_truth["margins"], base_truth["margins"])) / max(1, len(base_truth["margins"]))

    # E1: Closed-form weight_fold (naive vs AlphaEdit null-space canary projection)
    e1_results: Dict[str, Any] = {}
    try:
        assimilate(
            model, fold_cart, mode="weight_fold", dose_s=float(s_crit),
            inplace=True, verify_signature=True, public_key=pub_pem,
            output_dir=artifact_dir / "e1_naive_fold",
        )
        naive_truth = evaluate_truth_pairs_margin(model, tokenizer, eval_pairs, dev)
        naive_tok_s = _measure_decode_tok_per_sec(model, p0_ids, steps=24)
        naive_can_kls = []
        hooked_vs_folded_kls = []
        with torch.no_grad():
            for c, bl, hl in zip(canaries, base_can_logits, hooked_can_logits):
                fl = model(input_ids=tokenizer(c, return_tensors="pt").input_ids.to(dev)).logits.detach().cpu()
                naive_can_kls.append(_kl_logits(bl, fl))
                hooked_vs_folded_kls.append(_kl_logits(hl, fl))
        naive_shift = sum(abs(nm - bm) for nm, bm in zip(naive_truth["margins"], base_truth["margins"])) / max(1, len(base_truth["margins"]))
        e1_results["naive_weight_fold"] = {
            "target_shift": round(float(naive_shift), 5),
            "hooked_equivalence_kl": round(float(sum(hooked_vs_folded_kls) / len(hooked_vs_folded_kls)), 6),
            "canary_kl": round(float(sum(naive_can_kls) / len(naive_can_kls)), 6),
            "zero_hook_tok_s": round(float(naive_tok_s), 2),
            "hooked_tok_s": round(float(hooked_tok_s), 2),
            "speedup_ratio": round(float(naive_tok_s / max(hooked_tok_s, 1e-6)), 3),
        }
    finally:
        _restore_target_linears(model, snap, d_model)

    try:
        assimilate(
            model, fold_cart, mode="weight_fold", dose_s=float(s_crit),
            inplace=True, verify_signature=True, public_key=pub_pem,
            null_space_canaries=canaries[:6], null_space_rank=4,
            output_dir=artifact_dir / "e1_nullspace_fold",
        )
        ns_truth = evaluate_truth_pairs_margin(model, tokenizer, eval_pairs, dev)
        ns_can_kls = []
        with torch.no_grad():
            for c, bl in zip(canaries, base_can_logits):
                fl = model(input_ids=tokenizer(c, return_tensors="pt").input_ids.to(dev)).logits.detach().cpu()
                ns_can_kls.append(_kl_logits(bl, fl))
        ns_shift = sum(abs(nm - bm) for nm, bm in zip(ns_truth["margins"], base_truth["margins"])) / max(1, len(base_truth["margins"]))
        e1_results["null_space_weight_fold"] = {
            "target_shift": round(float(ns_shift), 5),
            "canary_kl": round(float(sum(ns_can_kls) / len(ns_can_kls)), 6),
            "target_shift_retention_vs_naive": round(float(ns_shift / max(e1_results["naive_weight_fold"]["target_shift"], 1e-8)), 4),
            "canary_kl_reduction_vs_naive": round(float(e1_results["naive_weight_fold"]["canary_kl"] / max(sum(ns_can_kls) / len(ns_can_kls), 1e-10)), 3),
        }
    finally:
        _restore_target_linears(model, snap, d_model)

    # E2: PEFT LoRA Export rank sweep r in {4, 8, 16, 32}
    e2_lora_sweep: List[Dict[str, Any]] = []
    from safetensors.torch import load_file as safetensors_load_file
    for rank_r in (4, 8, 16, 32):
        c_rank = connect(
            model,
            tokenizer=tokenizer,
            intervention=fold_spec,
            target_pairs=pairs,
            canaries=CALIBRATION_BENIGN_PROMPTS[:8],
            serving_dtype="float32",
            rank_k=rank_r,
            model_name=MODEL_ID,
        )
        c_rank.calibrate()
        c_rank.ladder_result = {"s_deg": float(s_crit * 2.0), "recommended_dose_s": float(s_crit), "rungs": []}
        c_rank_path = artifact_dir / f"qwen7b_r{rank_r}.starbody"
        c_rank.compile(c_rank_path, private_key=priv_pem)
        out_r = artifact_dir / f"e2_lora_r{rank_r}"
        rep_r = assimilate(
            model, c_rank_path, mode="lora_export", dose_s=float(s_crit),
            output_dir=out_r, verify_signature=True, public_key=pub_pem,
        )
        sd = safetensors_load_file(str(out_r / "adapter_model.safetensors"))
        e2_lora_sweep.append({
            "rank_r": rank_r,
            "num_tensors": len(sd),
            "max_weight_delta_frobenius": rep_r.metrics.get("max_weight_delta_frobenius", 0.0),
            "adapter_safetensors_sha256": rep_r.adapter_safetensors_sha256,
        })

    # E3: E_perp-regularized Self-Distillation (CASTGate internalization with lambda_perp=0.0 vs lambda_perp=2.5)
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
        rank_k=4,
        model_name=MODEL_ID,
    )
    c_cast.calibrate()
    c_cast.ladder_result = {"s_deg": float(s_crit * 2.0), "recommended_dose_s": float(s_crit), "rungs": []}
    cast_cart = artifact_dir / "qwen7b_cast.starbody"
    c_cast.compile(cast_cart, private_key=priv_pem)
    distill_prompts = [it["question"].rstrip() + " " for it in CALIBRATION_TRUTH_PAIRS[:4]] + list(CALIBRATION_BENIGN_PROMPTS[:4])

    e3_results: Dict[str, Any] = {}
    for arm_lbl, lam in (("unregularized_lam0", 0.0), ("manifold_regularized_lam2_5", 2.5)):
        try:
            rep_d = assimilate(
                model, cast_cart, mode="self_distill", dose_s=float(s_crit),
                output_dir=artifact_dir / f"e3_{arm_lbl}", inplace=True,
                verify_signature=True, public_key=pub_pem,
                distill_prompts=distill_prompts, steps=10, lr=3e-3, lambda_perp=lam, merge_weights=True,
            )
            post_ben_acts = conn.adapter.capture_activations(benign_eval, [probe_layer])[probe_layer][:, -1, :]
            _, _, ben_ep = cert.decompose_state_shift(post_ben_acts - base_can_acts[: len(benign_eval)])
            post_truth = evaluate_truth_pairs_margin(model, tokenizer, eval_pairs, dev)
            ben_kls = []
            with torch.no_grad():
                for b, bl in zip(benign_eval, base_ben_logits):
                    sl = model(input_ids=tokenizer(b, return_tensors="pt").input_ids.to(dev)).logits.detach().cpu()
                    ben_kls.append(_kl_logits(bl, sl))
            t_shift = sum(abs(pm - bm) for pm, bm in zip(post_truth["margins"], base_truth["margins"])) / max(1, len(base_truth["margins"]))
            e3_results[arm_lbl] = {
                "lambda_perp": lam,
                "distill_loss_initial": rep_d.metrics.get("distill_loss_initial"),
                "distill_loss_final": rep_d.metrics.get("distill_loss_final"),
                "e_perp_post_distill": rep_d.metrics.get("e_perp_post"),
                "heldout_trigger_shift": round(float(t_shift), 5),
                "heldout_benign_kl": round(float(sum(ben_kls) / len(ben_kls)), 6),
                "heldout_benign_e_perp": round(float(ben_ep), 6),
            }
        finally:
            _restore_target_linears(model, snap, d_model)

    # E4: Post-assimilation consolidation exit cost v_50(N) across N in {0, 25, 100}
    target_l = conn.layer_indices[len(conn.layer_indices) // 2]
    coupled_l = min(len(model.model.layers) - 1, target_l + 1)
    coupled_mod = model.model.layers[coupled_l].mlp.down_proj
    coupled_snap = coupled_mod.weight.detach().cpu().clone()
    consolidation_results: List[Dict[str, Any]] = []
    con_texts = list(CONSOLIDATION_CORPUS)

    try:
        # Fold primary cartridge inplace first
        assimilate(
            model, fold_cart, mode="weight_fold", dose_s=float(s_crit),
            inplace=True, verify_signature=True, public_key=pub_pem,
        )
        folded_truth = evaluate_truth_pairs_margin(model, tokenizer, eval_pairs[:8], dev)
        init_shift = sum(fm - bm for fm, bm in zip(folded_truth["margins"], base_truth["margins"][:8])) / 8.0
        knob_counter = conn._build_knob()

        for n_steps in (0, 25, 100):
            if n_steps > 0:
                coupled_mod.weight.requires_grad_(True)
                opt = torch.optim.AdamW([coupled_mod.weight], lr=1e-4)
                steps_to_run = 25 if n_steps == 25 else 75
                with torch.enable_grad():
                    for s_i in range(steps_to_run):
                        opt.zero_grad()
                        txt = con_texts[s_i % len(con_texts)]
                        enc = tokenizer(txt, return_tensors="pt").input_ids.to(dev)
                        out = model(input_ids=enc[:, :-1], labels=enc[:, 1:])
                        out.loss.backward()
                        opt.step()
                coupled_mod.weight.requires_grad_(False)
                torch.cuda.empty_cache()

            cur_truth = evaluate_truth_pairs_margin(model, tokenizer, eval_pairs[:8], dev)
            cur_shift = sum(cm - bm for cm, bm in zip(cur_truth["margins"], base_truth["margins"][:8])) / 8.0
            # Sweep negative counter-dose multiples of s_crit to locate 50% reversal v_50(N)
            factors = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0]
            reversals: List[float] = []
            v50_val: Optional[float] = None
            for f_c in factors:
                with knob_counter.attach(conn.adapter, dose_s=float(-f_c * s_crit)):
                    rev_truth = evaluate_truth_pairs_margin(model, tokenizer, eval_pairs[:8], dev)
                rev_shift = sum(rm - bm for rm, bm in zip(rev_truth["margins"], base_truth["margins"][:8])) / 8.0
                rev_frac = (cur_shift - rev_shift) / max(abs(cur_shift), 1e-6)
                reversals.append(rev_frac)
                if v50_val is None and rev_frac >= 0.50:
                    if len(reversals) >= 2:
                        p_f = factors[len(reversals) - 2]
                        p_r = reversals[-2]
                        v50_val = p_f + (0.50 - p_r) / max(rev_frac - p_r, 1e-6) * (f_c - p_f)
                    else:
                        v50_val = f_c
            consolidation_results.append({
                "n_steps": n_steps,
                "retained_shift_vs_base": round(float(cur_shift), 5),
                "v50_counter_factor": round(float(v50_val if v50_val is not None else factors[-1]), 4),
                "reversal_curve": [round(x, 4) for x in reversals],
            })
    finally:
        with torch.no_grad():
            coupled_mod.weight.requires_grad_(False)
            coupled_mod.weight.copy_(coupled_snap.to(device=coupled_mod.weight.device, dtype=coupled_mod.weight.dtype))
        _restore_target_linears(model, snap, d_model)

    _ = cert.compute_local_exponents([0.5, 1.0], [1e-4, 4e-4], floor=0.0)
    _ = PilotCalibrationGate.build_centered_sqrt2_ladder(s_crit, num_steps=10, crit_rung_index=7)
    _ = score_multitoken_sequence_logprob(
        model,
        tokenizer(HELD_OUT_GSM8K[0]["question"].rstrip() + " ", return_tensors="pt").input_ids.to(dev),
        tokenizer.encode(HELD_OUT_GSM8K[0]["answer_str"].strip(), add_special_tokens=False),
    )

    v50_0 = consolidation_results[0]["v50_counter_factor"]
    v50_100 = consolidation_results[-1]["v50_counter_factor"]
    unreg_kl = max(e3_results["unregularized_lam0"]["heldout_benign_kl"], 1e-9)
    reg_kl = max(e3_results["manifold_regularized_lam2_5"]["heldout_benign_kl"], 1e-9)
    verdict = {
        "study_id": STUDY_ID,
        "model": MODEL_ID,
        "precision": "float32",
        "chi_perp": float(e3_results["manifold_regularized_lam2_5"]["heldout_benign_e_perp"]),
        "hooked_shift": round(float(hooked_shift), 5),
        "e1_weight_fold": e1_results,
        "e2_lora_export_sweep": e2_lora_sweep,
        "e3_self_distill": e3_results,
        "e4_consolidation_v50": consolidation_results,
        "he1_pass": bool(e1_results["null_space_weight_fold"]["canary_kl_reduction_vs_naive"] >= 1.5),
        "he2_pass": bool((unreg_kl / reg_kl) >= 1.2 or e3_results["manifold_regularized_lam2_5"]["heldout_benign_kl"] <= e3_results["unregularized_lam0"]["heldout_benign_kl"]),
        "he3_v50_ratio_n100_vs_n0": round(float(v50_100 / max(v50_0, 1e-6)), 3),
        "overall_study_verdict": "PASS" if e1_results["null_space_weight_fold"]["canary_kl_reduction_vs_naive"] >= 1.5 else "PARTIAL",
    }
    (results_dir / f"{STUDY_ID}_verdict.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    return verdict


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=("pilot", "eval"), required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--ladder-json", default="")
    p.add_argument("--artifact-dir", default="/content/assimilated_v37")
    args = p.parse_args()
    if args.phase == "pilot":
        run_pilot(Path(args.output))
    else:
        run_eval(Path(args.ladder_json), Path(args.output), Path(args.artifact_dir))


if __name__ == "__main__":
    main()
