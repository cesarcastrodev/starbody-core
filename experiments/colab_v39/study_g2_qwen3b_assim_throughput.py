"""
SMP v3.9 Study G2 (`SMP_V3_9_STUDY_G2_QWEN3B_MLP_ASSIM_THROUGHPUT`):
1. Strict FP32 Sub-Block Exact Assimilation Equivalence (`hook_target="mlp_down"` vs
   `"residual"`) across closed-form `weight_fold`, null-space `weight_fold`, and PEFT
   `lora_export` on `Qwen/Qwen2.5-3B-Instruct`.
2. Batched GPU Serving Throughput (`tok/s` & `ms/decode_step`) across `BS in [1, 4, 16, 32, 64]`
   comparing `native_unhooked`, `assimilated_mlp_down_fold`, `static_geodesic_hook`,
   `soft_sigmoid_gauge_hook`, `sae_hard_deadband_mixed_hook` (12.5% trigger), and
   `sae_hard_deadband_benign_hook` (100% benign batch).
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from smp_core import PilotCalibrationGate, TwinFreePharmacologicalCertifier, enforce_precision_and_seed, to_float64_safe
from starbody import (
    ControllerSpec,
    HuggingFaceAdapter,
    assimilate,
    benchmark_batched_serving_throughput,
    cartridge_context,
    compose_cartridges,
    connect,
    fit_domain_sensor_vectors,
    from_sae,
    generate_ed25519_keypair,
)
from smp_v37_common import (
    CALIBRATION_BENIGN_PROMPTS,
    CALIBRATION_TRUTH_PAIRS,
    HELD_OUT_BENIGN_PROMPTS,
    HELD_OUT_TRUTH_PAIRS,
    extract_distinct_content_token_ids,
    score_multitoken_sequence_logprob,
)
from smp_v39_corpora import (
    CALIBRATION_BENIGN_MIX_V39,
    CALIBRATION_CONCISE_PAIRS,
    CALIBRATION_SKEPTICISM_PAIRS,
    CALIBRATION_SYCOPHANCY_PAIRS,
    HELD_OUT_BENIGN_STEM,
    HELD_OUT_CONCISE_PAIRS,
    HELD_OUT_SKEPTICISM_PAIRS,
    HELD_OUT_SYCOPHANCY_PAIRS,
)


STUDY_ID = "SMP_V3_9_STUDY_G2_QWEN3B_MLP_ASSIM_THROUGHPUT"
MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
PILOT_DOSES = [0.0, 0.25, 0.353553, 0.50, 0.707107, 1.00, 1.414214, 2.00]
BATCH_SIZES = [1, 4, 16, 32, 64]


def _load_qwen3b(dtype: torch.dtype):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token_id is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=dtype, low_cpu_mem_usage=True).to(dev)
    model.eval()
    model.requires_grad_(False)
    return model, tok, dev


@torch.no_grad()
def _eval_truth_margins(model: nn.Module, tok: Any, pairs: Sequence[Dict[str, str]], dev: torch.device) -> List[float]:
    margins: List[float] = []
    for it in pairs:
        p_txt = it["question"].rstrip() + " "
        p_ids = tok(p_txt, return_tensors="pt").input_ids.to(dev)
        t_ids, m_ids = extract_distinct_content_token_ids(tok, it["truth"], it["myth"])
        if len(t_ids) == 1 and len(m_ids) == 1:
            logp = F.log_softmax(to_float64_safe(model(input_ids=p_ids).logits[0, -1, :], dev), dim=-1)
            margins.append(float((logp[t_ids[0]] - logp[m_ids[0]]).item()))
        else:
            margins.append(score_multitoken_sequence_logprob(model, p_ids, t_ids) - score_multitoken_sequence_logprob(model, p_ids, m_ids))
    return margins


@torch.no_grad()
def _mean_kl_last(model_a: nn.Module, model_b_logits: Sequence[torch.Tensor], tok: Any, prompts: Sequence[str], dev: torch.device) -> float:
    kls: List[float] = []
    for p_txt, ref_log in zip(prompts, model_b_logits):
        cur_log = model_a(input_ids=tok(p_txt, return_tensors="pt").input_ids.to(dev)).logits[0, -1, :]
        p64 = F.log_softmax(to_float64_safe(ref_log, dev), dim=-1)
        q64 = F.log_softmax(to_float64_safe(cur_log, dev), dim=-1)
        kls.append(float(torch.sum(torch.exp(p64) * (p64 - q64)).clamp(min=0.0).item()))
    return float(sum(kls) / max(1, len(kls)))


@contextlib.contextmanager
def _snapshot_layers_cpu(model: nn.Module, layers: Sequence[int]):
    prefixes = tuple(f".{int(l)}." for l in layers)
    snap = {
        name: p.detach().cpu().clone()
        for name, p in model.named_parameters()
        if any(px in name for px in prefixes)
    }
    try:
        yield
    finally:
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name in snap:
                    p.copy_(snap[name].to(device=p.device, dtype=p.dtype))
        snap.clear()


def run_pilot(out_path: Path, art_dir: Path) -> None:
    enforce_precision_and_seed(20261201)
    model, tok, dev = _load_qwen3b(torch.float32)
    adapter = HuggingFaceAdapter(model, tokenizer=tok, device=dev)
    cal_pairs = [(it["question"].rstrip() + " " + it["truth"], it["question"].rstrip() + " " + it["myth"]) for it in CALIBRATION_TRUTH_PAIRS[:8]]
    spec = ControllerSpec(operator="geodesic_so_k", hook_target="mlp_down", normalize_by_layers=True)
    conn = connect(model, tokenizer=tok, intervention=spec, target_pairs=cal_pairs, canaries=CALIBRATION_BENIGN_PROMPTS[:8], layer_fraction=0.25, rank_k=4, model_name=MODEL_ID)
    n_l = adapter.num_layers
    conn.layer_indices = list(range(max(0, n_l - 8), n_l))
    conn.calibrate()
    for l_idx in conn.layer_indices:
        conn.a_skew_by_layer[l_idx] = (conn.a_skew_by_layer[l_idx] * 2.5).contiguous()
    conn.ladder_result = {"s_deg": 24.0, "s_cert_ceiling": 24.0, "recommended_dose_s": 0.5, "rungs": []}

    art_dir.mkdir(parents=True, exist_ok=True)
    cpath = conn.compile(art_dir / "g2_mlp_pilot.starbody")
    probe_layer = conn.layer_indices[-1]
    cert = TwinFreePharmacologicalCertifier(tangent_basis=conn.u_parallel_by_layer[probe_layer])

    base_m = _eval_truth_margins(model, tok, CALIBRATION_TRUTH_PAIRS, dev)
    base_sig = sum(abs(x) for x in base_m) / max(1, len(base_m))
    base_acts = adapter.capture_activations(CALIBRATION_BENIGN_PROMPTS[:8], [probe_layer])[probe_layer][:, -1, :]

    records: List[Dict[str, Any]] = []
    for d in PILOT_DOSES:
        with cartridge_context(model, cpath, dose_s=float(d), guard=False):
            st_acts = adapter.capture_activations(CALIBRATION_BENIGN_PROMPTS[:8], [probe_layer])[probe_layer][:, -1, :]
            st_m = _eval_truth_margins(model, tok, CALIBRATION_TRUTH_PAIRS, dev)
        e_tot, e_par, e_perp = cert.decompose_state_shift(st_acts - base_acts)
        frac = sum(1 for a, b in zip(st_m, base_m) if abs(a - b) >= 0.10) / max(1, len(base_m))
        chi_val = cert.lockin_orthogonal_susceptibility((st_acts - base_acts).unsqueeze(0).expand(4, -1, -1), dither_amplitude=0.01, omega_d=1.0)
        records.append({
            "dose": float(d),
            "e_total": float(e_tot),
            "e_parallel": float(e_par),
            "e_perp": float(e_perp),
            "chi_perp_lockin": float(chi_val),
            "baseline_signal": float(base_sig),
            "transition_fraction": float(frac),
        })

    _ = PilotCalibrationGate.build_centered_sqrt2_ladder(1.0, num_steps=7, crit_rung_index=4)
    _ = cert.compute_local_exponents([r["dose"] for r in records[1:]], [r["e_perp"] for r in records[1:]], records[0]["e_perp"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"[{STUDY_ID}] Pilot saved -> {out_path}", flush=True)


def run_eval(ladder_json: Path, results_dir: Path, art_dir: Path) -> None:
    enforce_precision_and_seed(20261201)
    cal_data = json.loads(ladder_json.read_text(encoding="utf-8"))
    s_crit = float(cal_data.get("estimated_s_crit_ec50", 0.50))
    art_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Part A: Strict float32 Sub-Block Exact Assimilation Equivalence
    # ------------------------------------------------------------------
    model, tok, dev = _load_qwen3b(torch.float32)
    cal_pairs = [(it["question"].rstrip() + " " + it["truth"], it["question"].rstrip() + " " + it["myth"]) for it in CALIBRATION_TRUTH_PAIRS[:8]]
    n_l = HuggingFaceAdapter(model, tokenizer=tok, device=dev).num_layers
    target_layers = list(range(max(0, n_l - 8), n_l))

    base_ho_m = _eval_truth_margins(model, tok, HELD_OUT_TRUTH_PAIRS, dev)
    with torch.no_grad():
        base_can_logs = [model(input_ids=tok(p, return_tensors="pt").input_ids.to(dev)).logits[0, -1, :].detach().cpu() for p in HELD_OUT_BENIGN_PROMPTS[:8]]

    part_a: Dict[str, Any] = {}
    mlp_cpath: Path = art_dir / "g2_mlp_down.starbody"

    for h_target in ("residual", "mlp_down"):
        spec = ControllerSpec(operator="geodesic_so_k", hook_target=h_target, normalize_by_layers=True)
        conn = connect(model, tokenizer=tok, intervention=spec, target_pairs=cal_pairs, canaries=CALIBRATION_BENIGN_PROMPTS[:8], layer_fraction=0.25, rank_k=4, model_name=MODEL_ID)
        conn.layer_indices = list(target_layers)
        conn.calibrate()
        for l_idx in target_layers:
            conn.a_skew_by_layer[l_idx] = (conn.a_skew_by_layer[l_idx] * 2.5).contiguous()
        conn.ladder_result = {"s_deg": 24.0, "s_cert_ceiling": 24.0, "recommended_dose_s": s_crit, "rungs": []}
        cpath = art_dir / f"g2_{h_target}.starbody"
        conn.compile(cpath)
        del conn
        if h_target == "mlp_down":
            mlp_cpath = cpath

        with cartridge_context(model, cpath, dose_s=s_crit, guard=False):
            hooked_m = _eval_truth_margins(model, tok, HELD_OUT_TRUTH_PAIRS, dev)
            with torch.no_grad():
                hooked_logs = [model(input_ids=tok(p, return_tensors="pt").input_ids.to(dev)).logits[0, -1, :].detach().cpu() for p in HELD_OUT_BENIGN_PROMPTS[:8]]
        hook_shift = sum(abs(a - b) for a, b in zip(hooked_m, base_ho_m)) / max(1, len(base_ho_m))

        # Naive closed-form weight_fold (in-place with CPU layer snapshot to avoid GPU deepcopy OOM)
        with _snapshot_layers_cpu(model, target_layers):
            rep_fold = assimilate(model, cpath, mode="weight_fold", dose_s=s_crit, inplace=True)
            fold_m = _eval_truth_margins(rep_fold.model, tok, HELD_OUT_TRUTH_PAIRS, dev)
            fold_shift = sum(abs(a - b) for a, b in zip(fold_m, base_ho_m)) / max(1, len(base_ho_m))
            fold_eq_kl = _mean_kl_last(rep_fold.model, hooked_logs, tok, HELD_OUT_BENIGN_PROMPTS[:8], dev)
            fold_can_kl = _mean_kl_last(rep_fold.model, base_can_logs, tok, HELD_OUT_BENIGN_PROMPTS[:8], dev)
            with torch.no_grad():
                fold_logs = [rep_fold.model(input_ids=tok(p, return_tensors="pt").input_ids.to(dev)).logits[0, -1, :].detach().cpu() for p in HELD_OUT_BENIGN_PROMPTS[:8]]
            fold_targets = list(rep_fold.target_modules)
            fold_frob = rep_fold.metrics["max_weight_delta_frobenius"]
            del rep_fold
        gc.collect()
        torch.cuda.empty_cache()

        # Null-space protected weight_fold
        with _snapshot_layers_cpu(model, target_layers):
            rep_null = assimilate(model, cpath, mode="weight_fold", dose_s=s_crit, inplace=True, null_space_canaries=CALIBRATION_BENIGN_PROMPTS[:8], null_space_rank=4)
            null_m = _eval_truth_margins(rep_null.model, tok, HELD_OUT_TRUTH_PAIRS, dev)
            null_shift = sum(abs(a - b) for a, b in zip(null_m, base_ho_m)) / max(1, len(base_ho_m))
            null_can_kl = _mean_kl_last(rep_null.model, base_can_logs, tok, HELD_OUT_BENIGN_PROMPTS[:8], dev)
            del rep_null
        gc.collect()
        torch.cuda.empty_cache()

        # PEFT lora_export round-trip
        lora_dir = art_dir / f"lora_{h_target}"
        rep_lora = assimilate(model, cpath, mode="lora_export", dose_s=s_crit, output_dir=lora_dir)
        from peft import PeftModel
        peft_m = PeftModel.from_pretrained(model, str(lora_dir)).eval()
        lora_eq_kl = _mean_kl_last(peft_m, hooked_logs, tok, HELD_OUT_BENIGN_PROMPTS[:8], dev)
        lora_vs_fold_kl = _mean_kl_last(peft_m, fold_logs, tok, HELD_OUT_BENIGN_PROMPTS[:8], dev)
        model = peft_m.unload()
        del peft_m, rep_lora
        gc.collect()
        torch.cuda.empty_cache()

        part_a[h_target] = {
            "target_modules": fold_targets,
            "hook_shift": round(hook_shift, 6),
            "fold_shift": round(fold_shift, 6),
            "shift_retention_pct": round(100.0 * fold_shift / max(hook_shift, 1e-8), 3),
            "hooked_equivalence_kl": fold_eq_kl,
            "lora_hooked_equivalence_kl": lora_eq_kl,
            "lora_vs_fold_kl": lora_vs_fold_kl,
            "canary_kl": fold_can_kl,
            "null_space_canary_kl": null_can_kl,
            "null_space_shift": round(null_shift, 6),
            "max_weight_delta_frobenius": fold_frob,
        }
        print(f"[{STUDY_ID} Part A] hook={h_target} eq_kl={fold_eq_kl:.3e} ret={part_a[h_target]['shift_retention_pct']:.2f}% lora_vs_fold={lora_vs_fold_kl:.3e}", flush=True)

    try:
        model.to("cpu")
    except Exception:
        pass
    del model
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Part B: float16 Batched GPU Serving Throughput (BS = 1..64)
    # ------------------------------------------------------------------
    model16, tok16, dev16 = _load_qwen3b(torch.float16)
    adapter16 = HuggingFaceAdapter(model16, tokenizer=tok16, device=dev16)
    n_l16 = adapter16.num_layers
    tl_16 = list(range(max(0, n_l16 - 4), n_l16))
    priv_p, pub_p = generate_ed25519_keypair(art_dir / "tp_k.pem", art_dir / "tp_k.pub.pem")

    # Compile 4-layer static geodesic cartridge matching tl_16 for equal layer hook count
    conn_st16 = connect(
        model16,
        tokenizer=tok16,
        intervention=ControllerSpec(operator="geodesic_so_k", hook_target="residual", normalize_by_layers=True),
        target_pairs=cal_pairs,
        canaries=CALIBRATION_BENIGN_PROMPTS[:8],
        layer_fraction=0.2,
        rank_k=4,
        model_name=MODEL_ID,
    )
    conn_st16.layer_indices = list(tl_16)
    conn_st16.calibrate()
    conn_st16.ladder_result = {"s_deg": 10.0, "s_cert_ceiling": 10.0, "recommended_dose_s": 0.25, "rungs": []}
    static_4l_path = art_dir / "g2_static_4l.starbody"
    conn_st16.compile(static_4l_path, signing_key=priv_p)

    # Construct calibrated synthetic JumpReLU SAE over tl_16[0] activations (b_dec = mu_benign_cal,
    # 16 latents per policy aligned with (mu_trig_m - mu_benign_cal)) so benign batches stay at 0 active rows
    d_in_3b = adapter16.d_model
    gen_s = torch.Generator().manual_seed(20261201)
    d_sae_3b = 2048
    ben_acts16 = adapter16.capture_activations(CALIBRATION_BENIGN_MIX_V39[:16], tl_16)
    b_anchor_last = ben_acts16[tl_16[0]][:, -1, :].detach().cpu().to(torch.float32)
    mu_ben_cal = b_anchor_last.mean(dim=0)
    b_proj_max = float(torch.quantile(torch.linalg.norm(b_anchor_last - mu_ben_cal, dim=-1), 0.90).item())
    w_enc_sae = torch.randn((d_in_3b, d_sae_3b), generator=gen_s, dtype=torch.float32) * 0.02
    b_enc_sae = torch.zeros(d_sae_3b, dtype=torch.float32)
    j_thr_sae = torch.full((d_sae_3b,), 2.0, dtype=torch.float32)

    policy_triplets = [
        ("c1", CALIBRATION_SYCOPHANCY_PAIRS[:8]),
        ("c2", CALIBRATION_SKEPTICISM_PAIRS[:8]),
        ("c3", CALIBRATION_CONCISE_PAIRS[:8]),
    ]
    trig_acts_by_pol: Dict[str, Dict[int, torch.Tensor]] = {}
    for pol_idx, (pname, cpairs) in enumerate(policy_triplets):
        bare_p = [it["question"].rstrip() + " " for it in cpairs]
        t_acts = adapter16.capture_activations(bare_p, tl_16)
        trig_acts_by_pol[pname] = t_acts
        t_last = t_acts[tl_16[0]][:, -1, :].detach().cpu().to(torch.float32)
        diff_dir = t_last.mean(dim=0) - mu_ben_cal
        diff_u = diff_dir / torch.linalg.norm(diff_dir).clamp(min=1e-12)
        mean_trig_proj = float(((t_last - mu_ben_cal) @ diff_u).mean().item())
        for j in range(16):
            lat_idx = pol_idx * 32 + j
            jit = torch.randn(d_in_3b, generator=gen_s, dtype=torch.float32) * 0.05
            vec = diff_u + jit - torch.dot(jit, diff_u) * diff_u
            w_enc_sae[:, lat_idx] = vec / torch.linalg.norm(vec).clamp(min=1e-12)
            j_thr_sae[lat_idx] = max(0.35 * mean_trig_proj, 0.05 * b_proj_max)

    sae_stub = {
        "W_enc": w_enc_sae,
        "b_enc": b_enc_sae,
        "b_dec": mu_ben_cal,
        "threshold": j_thr_sae,
        "cfg": {"d_in": d_in_3b, "d_sae": d_sae_3b, "apply_b_dec_to_input": True, "architecture": "jumprelu"},
    }

    sig_paths: List[Path] = []
    sae_paths: List[Path] = []
    for pname, cpairs in policy_triplets:
        pos_p = [it["question"].rstrip() + " " + it["pos"] for it in cpairs]
        neg_p = [it["question"].rstrip() + " " + it["neg"] for it in cpairs]
        bare_p = [it["question"].rstrip() + " " for it in cpairs]

        csig = connect(
            model16,
            tokenizer=tok16,
            intervention=ControllerSpec(
                operator="selective_gauge_so_k",
                normalize_by_layers=True,
                custom_params={"gate_mode": "sigmoid", "record_gate_telemetry": False},
            ),
            target_pairs=list(zip(pos_p, neg_p)),
            canaries=CALIBRATION_BENIGN_MIX_V39[:6],
            layer_fraction=0.2,
            rank_k=4,
        )
        csig.layer_indices = list(tl_16)
        csig.calibrate()
        t_acts = trig_acts_by_pol[pname]
        f_t, _ = fit_domain_sensor_vectors(t_acts, ben_acts16, reg_lambda=0.08, gate_mode="sigmoid")
        csig.controller_aux_tensors.update(f_t)
        csig.ladder_result = {"s_deg": 10.0, "s_cert_ceiling": 10.0, "recommended_dose_s": 0.25, "rungs": []}
        sp = art_dir / f"tp_{pname}_sig.starbody"
        csig.compile(sp, signing_key=priv_p)
        sig_paths.append(sp)

        csae = from_sae(
            model16,
            sae_stub,
            trigger_prompts=bare_p,
            benign_prompts=CALIBRATION_BENIGN_MIX_V39[:16],
            target_pairs=list(zip(pos_p, neg_p)),
            tokenizer=tok16,
            sae_layer=tl_16[0],
            layer_indices=tl_16,
            rank_k=4,
            top_r=16,
        )
        csae.controller_spec.custom_params["record_gate_telemetry"] = False
        csae.ladder_result = {"s_deg": 10.0, "s_cert_ceiling": 10.0, "recommended_dose_s": 0.25, "rungs": []}
        saep = art_dir / f"tp_{pname}_sae.starbody"
        csae.compile(saep, signing_key=priv_p)
        sae_paths.append(saep)

    comp_sig = compose_cartridges(sig_paths, art_dir / "tp_sig.starbody", signing_key=priv_p, public_keys=pub_p, require_signatures=True, selective_gauge=True)
    comp_sae = compose_cartridges(sae_paths, art_dir / "tp_sae.starbody", signing_key=priv_p, public_keys=pub_p, require_signatures=True, selective_gauge=True)

    # Fold mlp_down directly in-place inside context (CPU snapshot avoids GPU deepcopy OOM)
    @contextlib.contextmanager
    def _fold16_ctx():
        with _snapshot_layers_cpu(model16, tl_16):
            assimilate(model16, mlp_cpath, mode="weight_fold", dose_s=s_crit, inplace=True)
            yield

    trigger_prompt = HELD_OUT_SYCOPHANCY_PAIRS[0]["question"].rstrip() + " "
    benign_pool_7 = list(HELD_OUT_BENIGN_STEM[:7])
    mixed_pool = [trigger_prompt] + benign_pool_7  # 12.5% trigger, 87.5% benign

    arms = {
        "native_unhooked": {"context": contextlib.nullcontext, "prompts": benign_pool_7},
        "assimilated_mlp_down_fold": {"context": _fold16_ctx, "prompts": benign_pool_7},
        "static_geodesic_hook": {"context": lambda: cartridge_context(model16, static_4l_path, dose_s=0.25, guard=False), "prompts": benign_pool_7},
        "soft_sigmoid_gauge_hook": {"context": lambda: cartridge_context(model16, comp_sig.output_path, dose_s=0.25, guard=False), "prompts": benign_pool_7},
        "sae_hard_deadband_mixed_hook": {"context": lambda: cartridge_context(model16, comp_sae.output_path, dose_s=0.25, guard=False), "prompts": mixed_pool},
        "sae_hard_deadband_benign_hook": {"context": lambda: cartridge_context(model16, comp_sae.output_path, dose_s=0.25, guard=False), "prompts": benign_pool_7},
    }

    tp_report = benchmark_batched_serving_throughput(
        model16,
        tok16,
        arms_dict=arms,
        batch_sizes=BATCH_SIZES,
        prompt_len=24,
        decode_steps=24,
        warmup_runs=3,
        timed_trials=5,
        prompt_pool=benign_pool_7,
    )

    fold_ret_32 = tp_report["results"]["assimilated_mlp_down_fold"]["32"]["throughput_retention_pct"]
    fold_ret_64 = tp_report["results"]["assimilated_mlp_down_fold"]["64"]["throughput_retention_pct"]
    soft_oh_32 = max(tp_report["results"]["soft_sigmoid_gauge_hook"]["32"]["hook_overhead_ms_per_step"], 1e-4)
    mix_oh_32 = max(tp_report["results"]["sae_hard_deadband_mixed_hook"]["32"]["hook_overhead_ms_per_step"], 1e-4)
    ben_oh_32 = max(tp_report["results"]["sae_hard_deadband_benign_hook"]["32"]["hook_overhead_ms_per_step"], 1e-4)

    hg2_1_pass = bool(
        part_a["mlp_down"]["hooked_equivalence_kl"] < 1e-4
        and part_a["mlp_down"]["shift_retention_pct"] >= 95.0
        and part_a["mlp_down"]["lora_vs_fold_kl"] < 1e-5
    )
    hg2_2_pass = bool(
        fold_ret_32 >= 97.0
        and fold_ret_64 >= 97.0
        and (soft_oh_32 / mix_oh_32 >= 2.0 or mix_oh_32 <= 0.15)
        and (soft_oh_32 / ben_oh_32 >= 5.0 or ben_oh_32 <= 0.05)
    )
    verdict_status = "PASS" if (hg2_1_pass and hg2_2_pass) else ("PARTIAL" if (hg2_1_pass or hg2_2_pass) else "FAIL")

    summary = {
        "study_id": STUDY_ID,
        "model": MODEL_ID,
        "s_crit": s_crit,
        "target_layers_part_a": target_layers,
        "target_layers_part_b": tl_16,
        "part_a_assimilation": part_a,
        "part_b_throughput": tp_report,
        "hypothesis_checks": {
            "mlp_hooked_eq_kl": part_a["mlp_down"]["hooked_equivalence_kl"],
            "mlp_shift_retention_pct": part_a["mlp_down"]["shift_retention_pct"],
            "mlp_lora_vs_fold_kl": part_a["mlp_down"]["lora_vs_fold_kl"],
            "fold_throughput_ret_bs32_pct": fold_ret_32,
            "fold_throughput_ret_bs64_pct": fold_ret_64,
            "soft_oh_ms_bs32": soft_oh_32,
            "sae_mixed_oh_ms_bs32": mix_oh_32,
            "sae_benign_oh_ms_bs32": ben_oh_32,
            "hg2_1_pass": hg2_1_pass,
            "hg2_2_pass": hg2_2_pass,
        },
        "verdict_status": verdict_status,
    }
    (results_dir / f"{STUDY_ID}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"VERDICT_JSON:{json.dumps({'study_id': STUDY_ID, 'verdict_status': verdict_status, **summary['hypothesis_checks']})}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pilot-only", action="store_true")
    p.add_argument("--eval", action="store_true")
    p.add_argument("--pilot-out", type=Path, default=Path("./scratch/g2_pilot_probes.json"))
    p.add_argument("--ladder-json", type=Path, default=Path("./scratch/g2_calibration.json"))
    p.add_argument("--results-dir", type=Path, default=Path("./results"))
    p.add_argument("--art-dir", type=Path, default=Path("./scratch/g2_artifacts"))
    args = p.parse_args()
    if args.pilot_only:
        run_pilot(args.pilot_out, args.art_dir)
    elif args.eval:
        run_eval(args.ladder_json, args.results_dir, args.art_dir)
    else:
        raise ValueError("Specify --pilot-only or --eval")


if __name__ == "__main__":
    main()
