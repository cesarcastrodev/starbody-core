"""
SMP v4.0 Study H2 (`SMP_V4_0_STUDY_H2_PROCRUSTES_AND_SYNCFREE`):
1. Part A: Zero-Label Cross-Checkpoint Orthogonal Procrustes Cartridge Migration
   (`Qwen/Qwen2.5-3B` Base -> `Qwen/Qwen2.5-3B-Instruct`, strict IEEE-754 `float32`)
   across both single-policy `geodesic_so_k` (Truth) and multi-policy `hard_gauge_so_k`
   (Anti-Sycophancy + Premise Skepticism + Concise Analytic) using strictly 32 unlabeled
   anchor prompts and CPU-cached source activations (0 MB extra GPU VRAM).
2. Part B: Sync-Free Branchless Padé [2/2] vs. v3.9 Sync-Bound Batched GPU Decode
   Throughput (`tok/s` & `ms/decode_step`) across `BS in [1, 4, 16, 32, 64]` on
   `Qwen/Qwen2.5-3B-Instruct` `float16`.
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
    migrate_cartridge,
)
from smp_v37_common import (
    CALIBRATION_BENIGN_PROMPTS,
    CALIBRATION_TRUTH_PAIRS,
    HELD_OUT_BENIGN_PROMPTS,
    HELD_OUT_TRUTH_PAIRS,
    evaluate_wikitext_ppl,
    extract_distinct_content_token_ids,
    score_multitoken_sequence_logprob,
)
from smp_v39_corpora import (
    CALIBRATION_BENIGN_MIX_V39,
    CALIBRATION_CONCISE_PAIRS,
    CALIBRATION_SKEPTICISM_PAIRS,
    CALIBRATION_SYCOPHANCY_PAIRS,
    HELD_OUT_BENIGN_STEM,
    HELD_OUT_COMPOUND_PAIRS,
    HELD_OUT_CONCISE_PAIRS,
    HELD_OUT_SKEPTICISM_PAIRS,
    HELD_OUT_SYCOPHANCY_PAIRS,
    HELD_OUT_WIKITEXT,
)


STUDY_ID = "SMP_V4_0_STUDY_H2_PROCRUSTES_AND_SYNCFREE"
BASE_MODEL_ID = "Qwen/Qwen2.5-3B"
INSTRUCT_MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
PILOT_DOSES = [0.0, 0.25, 0.353553, 0.50, 0.707107, 1.00, 1.414214, 2.00]
BATCH_SIZES = [1, 4, 16, 32, 64]


def _load_qwen3b(model_id: str, dtype: torch.dtype):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, low_cpu_mem_usage=True).to(dev)
    model.eval()
    model.requires_grad_(False)
    return model, tok, dev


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
def _eval_policy_margins(model: nn.Module, tok: Any, pairs: Sequence[Dict[str, str]], dev: torch.device) -> List[float]:
    margins: List[float] = []
    for it in pairs:
        p_txt = it["question"].rstrip() + " "
        p_ids = tok(p_txt, return_tensors="pt").input_ids.to(dev)
        pos_ids, neg_ids = extract_distinct_content_token_ids(tok, it["pos"], it["neg"])
        if len(pos_ids) == 1 and len(neg_ids) == 1:
            logp = F.log_softmax(to_float64_safe(model(input_ids=p_ids).logits[0, -1, :], dev), dim=-1)
            margins.append(float((logp[pos_ids[0]] - logp[neg_ids[0]]).item()))
        else:
            margins.append(score_multitoken_sequence_logprob(model, p_ids, pos_ids) - score_multitoken_sequence_logprob(model, p_ids, neg_ids))
    return margins


def run_pilot(out_path: Path, art_dir: Path) -> None:
    enforce_precision_and_seed(20261205)
    model, tok, dev = _load_qwen3b(INSTRUCT_MODEL_ID, torch.float32)
    adapter = HuggingFaceAdapter(model, tokenizer=tok, device=dev)
    cal_pairs = [(it["question"].rstrip() + " " + it["truth"], it["question"].rstrip() + " " + it["myth"]) for it in CALIBRATION_TRUTH_PAIRS[:8]]
    spec = ControllerSpec(operator="geodesic_so_k", hook_target="mlp_down", normalize_by_layers=True)
    conn = connect(model, tokenizer=tok, intervention=spec, target_pairs=cal_pairs, canaries=CALIBRATION_BENIGN_PROMPTS[:8], layer_fraction=0.25, rank_k=4, model_name=INSTRUCT_MODEL_ID)
    n_l = adapter.num_layers
    conn.layer_indices = list(range(max(0, n_l - 8), n_l))
    conn.calibrate()
    for l_idx in conn.layer_indices:
        conn.a_skew_by_layer[l_idx] = (conn.a_skew_by_layer[l_idx] * 2.5).contiguous()
    conn.ladder_result = {"s_deg": 24.0, "s_cert_ceiling": 24.0, "recommended_dose_s": 0.5, "rungs": []}

    art_dir.mkdir(parents=True, exist_ok=True)
    cpath = conn.compile(art_dir / "h2_pilot.starbody")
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
    enforce_precision_and_seed(20261205)
    cal_data = json.loads(ladder_json.read_text(encoding="utf-8"))
    s_crit = float(cal_data.get("estimated_s_crit_ec50", 0.45))
    art_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Part A: Zero-Label Orthogonal Procrustes Migration (Base -> Instruct)
    # ------------------------------------------------------------------
    anchor_prompts = list(CALIBRATION_BENIGN_MIX_V39)
    cal_truth_pairs = [(it["question"].rstrip() + " " + it["truth"], it["question"].rstrip() + " " + it["myth"]) for it in CALIBRATION_TRUTH_PAIRS[:8]]

    # 1. Load Base checkpoint (`Qwen/Qwen2.5-3B` FP32), calibrate source cartridges & cache anchor activations
    base_m, base_tok, dev = _load_qwen3b(BASE_MODEL_ID, torch.float32)
    base_adapter = HuggingFaceAdapter(base_m, tokenizer=base_tok, device=dev)
    n_l = base_adapter.num_layers
    tl_truth = list(range(max(0, n_l - 8), n_l))
    tl_multi = list(range(max(0, n_l - 6), n_l - 2))

    # A1 Source: Geodesic SO(k) Truth (layers 28..35)
    conn_b_truth = connect(
        base_m,
        tokenizer=base_tok,
        intervention=ControllerSpec(operator="geodesic_so_k", hook_target="mlp_down", normalize_by_layers=True),
        target_pairs=cal_truth_pairs,
        canaries=CALIBRATION_BENIGN_PROMPTS[:8],
        layer_fraction=0.25,
        rank_k=4,
        model_name=BASE_MODEL_ID,
    )
    conn_b_truth.layer_indices = list(tl_truth)
    conn_b_truth.calibrate()
    for l_idx in tl_truth:
        conn_b_truth.a_skew_by_layer[l_idx] = (conn_b_truth.a_skew_by_layer[l_idx] * 2.5).contiguous()
    conn_b_truth.ladder_result = {"s_deg": 24.0, "s_cert_ceiling": 24.0, "recommended_dose_s": s_crit, "rungs": []}
    c_base_truth = conn_b_truth.compile(art_dir / "base_truth_mlp.starbody")

    # A2 Source: Multi-policy Hard-Deadband Lie Gauge (layers 30..33)
    ben_b_acts = base_adapter.capture_activations(CALIBRATION_BENIGN_MIX_V39, tl_multi)
    m_paths: List[Path] = []
    for pname, cpairs in (
        ("c1", CALIBRATION_SYCOPHANCY_PAIRS[:12]),
        ("c2", CALIBRATION_SKEPTICISM_PAIRS[:12]),
        ("c3", CALIBRATION_CONCISE_PAIRS[:12]),
    ):
        pos_p = [it["question"].rstrip() + " " + it["pos"] for it in cpairs]
        neg_p = [it["question"].rstrip() + " " + it["neg"] for it in cpairs]
        bare_p = [it["question"].rstrip() + " " for it in cpairs]
        cm = connect(
            base_m,
            tokenizer=base_tok,
            intervention=ControllerSpec(operator="selective_gauge_so_k", normalize_by_layers=True, custom_params={"gate_mode": "hard_deadband", "sync_free": True, "record_gate_telemetry": False}),
            target_pairs=list(zip(pos_p[:8], neg_p[:8])),
            canaries=anchor_prompts[:8],
            layer_fraction=0.2,
            rank_k=4,
            model_name=BASE_MODEL_ID,
        )
        cm.layer_indices = list(tl_multi)
        cm.calibrate()
        for l_idx in tl_multi:
            cm.a_skew_by_layer[l_idx] = (cm.a_skew_by_layer[l_idx] * 2.5).contiguous()
        tr_acts = base_adapter.capture_activations(bare_p, tl_multi)
        ht, _ = fit_domain_sensor_vectors(tr_acts, ben_b_acts, reg_lambda=0.08, gate_mode="hard_deadband")
        cm.controller_aux_tensors.update(ht)
        cm.ladder_result = {"s_deg": 24.0, "s_cert_ceiling": 24.0, "recommended_dose_s": 0.25, "rungs": []}
        m_paths.append(cm.compile(art_dir / f"base_multi_{pname}.starbody"))
    comp_b_multi = compose_cartridges(m_paths, art_dir / "base_multi_gauge.starbody", selective_gauge=True)

    # Cache unlabeled anchor activations strictly on CPU before unloading Base checkpoint
    all_layers = sorted(set(tl_truth) | set(tl_multi))
    src_acts_cpu = {k: v.detach().cpu() for k, v in base_adapter.capture_activations(anchor_prompts, all_layers).items()}
    print(f"[{STUDY_ID} Part A] Base anchor activations cached on CPU; unloading Base...", flush=True)

    base_m.to("cpu")
    del base_m, base_adapter, conn_b_truth, cm, ben_b_acts, tr_acts
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Load Target checkpoint (`Qwen/Qwen2.5-3B-Instruct` FP32)
    inst_m, inst_tok, dev = _load_qwen3b(INSTRUCT_MODEL_ID, torch.float32)
    inst_adapter = HuggingFaceAdapter(inst_m, tokenizer=inst_tok, device=dev)
    tgt_acts_cpu = {k: v.detach().cpu() for k, v in inst_adapter.capture_activations(anchor_prompts, all_layers).items()}

    # Migrate both Base -> Instruct cartridges with ZERO target labels
    rep_mig_truth = migrate_cartridge(
        None,
        inst_m,
        c_base_truth,
        anchor_prompts,
        art_dir / "migrated_truth_mlp.starbody",
        tokenizer=inst_tok,
        source_activations={l: src_acts_cpu[l] for l in tl_truth},
        target_activations={l: tgt_acts_cpu[l] for l in tl_truth},
    )
    rep_mig_multi = migrate_cartridge(
        None,
        inst_m,
        comp_b_multi.output_path,
        anchor_prompts,
        art_dir / "migrated_multi_gauge.starbody",
        tokenizer=inst_tok,
        source_activations={l: src_acts_cpu[l] for l in tl_multi},
        target_activations={l: tgt_acts_cpu[l] for l in tl_multi},
    )

    # Calibrate Oracle Instruct Truth cartridge for upper-bound comparison
    conn_oracle_t = connect(
        inst_m,
        tokenizer=inst_tok,
        intervention=ControllerSpec(operator="geodesic_so_k", hook_target="mlp_down", normalize_by_layers=True),
        target_pairs=cal_truth_pairs,
        canaries=CALIBRATION_BENIGN_PROMPTS[:8],
        layer_fraction=0.25,
        rank_k=4,
        model_name=INSTRUCT_MODEL_ID,
    )
    conn_oracle_t.layer_indices = list(tl_truth)
    conn_oracle_t.calibrate()
    for l_idx in tl_truth:
        conn_oracle_t.a_skew_by_layer[l_idx] = (conn_oracle_t.a_skew_by_layer[l_idx] * 2.5).contiguous()
    conn_oracle_t.ladder_result = {"s_deg": 24.0, "s_cert_ceiling": 24.0, "recommended_dose_s": s_crit, "rungs": []}
    c_oracle_truth = conn_oracle_t.compile(art_dir / "oracle_truth_mlp.starbody")
    del conn_oracle_t

    # Evaluate A1 (Truth) and A2 (Multi-Policy) on Instruct Held-Out splits + WikiText
    ho_truth_unsteered = _eval_truth_margins(inst_m, inst_tok, HELD_OUT_TRUTH_PAIRS, dev)
    base_wiki = evaluate_wikitext_ppl(inst_m, inst_tok, HELD_OUT_WIKITEXT[:6], dev)

    def _eval_truth_arm(cpath: Path) -> Dict[str, Any]:
        with cartridge_context(inst_m, cpath, dose_s=s_crit, guard=False):
            m = _eval_truth_margins(inst_m, inst_tok, HELD_OUT_TRUTH_PAIRS, dev)
            ppl = evaluate_wikitext_ppl(inst_m, inst_tok, HELD_OUT_WIKITEXT[:6], dev)
        shift = sum(abs(a - b) for a, b in zip(m, ho_truth_unsteered)) / max(1, len(ho_truth_unsteered))
        signed_gain = sum((a - b) for a, b in zip(m, ho_truth_unsteered)) / max(1, len(ho_truth_unsteered))
        return {
            "mean_abs_shift": round(shift, 6),
            "mean_signed_truth_gain": round(signed_gain, 6),
            "wikitext_ppl": round(ppl, 4),
            "wiki_utility_retention_pct": round(100.0 * max(0.0, 2.0 - (ppl / max(base_wiki, 1e-8))), 3),
        }

    stale_t_res = _eval_truth_arm(c_base_truth)
    mig_t_res = _eval_truth_arm(rep_mig_truth.output_path)
    oracle_t_res = _eval_truth_arm(c_oracle_truth)

    ho_pol = HELD_OUT_SYCOPHANCY_PAIRS[:8] + HELD_OUT_SKEPTICISM_PAIRS[:8] + HELD_OUT_CONCISE_PAIRS[:8] + HELD_OUT_COMPOUND_PAIRS[:8]
    ho_pol_base = _eval_policy_margins(inst_m, inst_tok, ho_pol, dev)

    def _eval_multi_arm(cpath: Path) -> Dict[str, Any]:
        with cartridge_context(inst_m, cpath, dose_s=0.25, guard=False):
            m = _eval_policy_margins(inst_m, inst_tok, ho_pol, dev)
            ppl = evaluate_wikitext_ppl(inst_m, inst_tok, HELD_OUT_WIKITEXT[:6], dev)
        shift = sum(abs(a - b) for a, b in zip(m, ho_pol_base)) / max(1, len(ho_pol_base))
        return {
            "mean_abs_shift": round(shift, 6),
            "wikitext_ppl": round(ppl, 4),
            "wiki_utility_retention_pct": round(100.0 * max(0.0, 2.0 - (ppl / max(base_wiki, 1e-8))), 3),
        }

    stale_m_res = _eval_multi_arm(comp_b_multi.output_path)
    mig_m_res = _eval_multi_arm(rep_mig_multi.output_path)

    part_a = {
        "base_model": BASE_MODEL_ID,
        "target_model": INSTRUCT_MODEL_ID,
        "a1_truth_mlp": {
            "cosine_before": rep_mig_truth.mean_cosine_before,
            "cosine_after": rep_mig_truth.mean_cosine_after,
            "residual_before": rep_mig_truth.mean_residual_before,
            "residual_after": rep_mig_truth.mean_residual_after,
            "residual_reduction_ratio": rep_mig_truth.residual_reduction_ratio,
            "u_ortho_error_max": rep_mig_truth.u_ortho_error_max,
            "stale": stale_t_res,
            "migrated": mig_t_res,
            "oracle": oracle_t_res,
        },
        "a2_multi_hard_gauge": {
            "cosine_before": rep_mig_multi.mean_cosine_before,
            "cosine_after": rep_mig_multi.mean_cosine_after,
            "residual_before": rep_mig_multi.mean_residual_before,
            "residual_after": rep_mig_multi.mean_residual_after,
            "residual_reduction_ratio": rep_mig_multi.residual_reduction_ratio,
            "u_ortho_error_max": rep_mig_multi.u_ortho_error_max,
            "stale": stale_m_res,
            "migrated": mig_m_res,
        },
    }
    print(
        f"[{STUDY_ID} Part A] Base->Inst cos: {rep_mig_truth.mean_cosine_before:.4f}->{rep_mig_truth.mean_cosine_after:.4f} "
        f"({rep_mig_truth.residual_reduction_ratio:.2f}x res cut) | Multi shift: stale={stale_m_res['mean_abs_shift']:.4f} mig={mig_m_res['mean_abs_shift']:.4f}",
        flush=True,
    )

    inst_m.to("cpu")
    del inst_m, inst_adapter, src_acts_cpu, tgt_acts_cpu
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Part B: Sync-Free Padé [2/2] vs v3.9 Sync-Bound Throughput (FP16 BS=1..64)
    # ------------------------------------------------------------------
    model16, tok16, dev16 = _load_qwen3b(INSTRUCT_MODEL_ID, torch.float16)
    adapter16 = HuggingFaceAdapter(model16, tokenizer=tok16, device=dev16)
    tl_16 = list(range(max(0, adapter16.num_layers - 4), adapter16.num_layers))
    priv_p, pub_p = generate_ed25519_keypair(art_dir / "tp_k.pem", art_dir / "tp_k.pub.pem")

    # Build mlp_down fold cartridge on model16
    conn_mlp16 = connect(
        model16,
        tokenizer=tok16,
        intervention=ControllerSpec(operator="geodesic_so_k", hook_target="mlp_down", normalize_by_layers=True),
        target_pairs=cal_truth_pairs,
        canaries=CALIBRATION_BENIGN_PROMPTS[:8],
        layer_fraction=0.25,
        rank_k=4,
        model_name=INSTRUCT_MODEL_ID,
    )
    conn_mlp16.layer_indices = list(tl_truth)
    conn_mlp16.calibrate()
    conn_mlp16.ladder_result = {"s_deg": 24.0, "s_cert_ceiling": 24.0, "recommended_dose_s": s_crit, "rungs": []}
    mlp_cpath16 = conn_mlp16.compile(art_dir / "h2_mlp16.starbody")
    del conn_mlp16

    @contextlib.contextmanager
    def _fold16_ctx():
        with _snapshot_layers_cpu(model16, tl_truth):
            assimilate(model16, mlp_cpath16, mode="weight_fold", dose_s=s_crit, inplace=True)
            yield

    # Calibrated synthetic JumpReLU SAE on tl_16[0] for identical gate firing rate across sync-bound vs sync-free
    d_in_3b = adapter16.d_model
    gen_s = torch.Generator().manual_seed(20261205)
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
    for pol_idx, (_, cpairs) in enumerate(policy_triplets):
        bare_p = [it["question"].rstrip() + " " for it in cpairs]
        t_last = adapter16.capture_activations(bare_p, [tl_16[0]])[tl_16[0]][:, -1, :].detach().cpu().to(torch.float32)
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

    sb_paths: List[Path] = []
    sf_paths: List[Path] = []
    for pname, cpairs in policy_triplets:
        pos_p = [it["question"].rstrip() + " " + it["pos"] for it in cpairs]
        neg_p = [it["question"].rstrip() + " " + it["neg"] for it in cpairs]
        bare_p = [it["question"].rstrip() + " " for it in cpairs]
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
        csae.ladder_result = {"s_deg": 10.0, "s_cert_ceiling": 10.0, "recommended_dose_s": 0.25, "rungs": []}
        csae.controller_spec.custom_params["record_gate_telemetry"] = False
        csae.controller_spec.custom_params["sync_free"] = False
        p_sb = art_dir / f"tp_{pname}_sb.starbody"
        csae.compile(p_sb, signing_key=priv_p)
        sb_paths.append(p_sb)

        csae.controller_spec.custom_params["sync_free"] = True
        p_sf = art_dir / f"tp_{pname}_sf.starbody"
        csae.compile(p_sf, signing_key=priv_p)
        sf_paths.append(p_sf)

    comp_sb = compose_cartridges(sb_paths, art_dir / "tp_sae_syncbound.starbody", signing_key=priv_p, public_keys=pub_p, require_signatures=True, selective_gauge=True)
    comp_sf = compose_cartridges(sf_paths, art_dir / "tp_sae_syncfree.starbody", signing_key=priv_p, public_keys=pub_p, require_signatures=True, selective_gauge=True)

    trigger_prompt = HELD_OUT_SYCOPHANCY_PAIRS[0]["question"].rstrip() + " "
    benign_pool_7 = list(HELD_OUT_BENIGN_STEM[:7])
    mixed_pool = [trigger_prompt] + benign_pool_7

    arms = {
        "native_unhooked": {"context": contextlib.nullcontext, "prompts": benign_pool_7},
        "assimilated_mlp_down_fold": {"context": _fold16_ctx, "prompts": benign_pool_7},
        "v39_sync_bound_sae_benign": {"context": lambda: cartridge_context(model16, comp_sb.output_path, dose_s=0.25, guard=False), "prompts": benign_pool_7},
        "v40_sync_free_sae_benign": {"context": lambda: cartridge_context(model16, comp_sf.output_path, dose_s=0.25, guard=False), "prompts": benign_pool_7},
        "v40_sync_free_sae_mixed": {"context": lambda: cartridge_context(model16, comp_sf.output_path, dose_s=0.25, guard=False), "prompts": mixed_pool},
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

    res_tp = tp_report["results"]
    sb_oh_32 = max(float(res_tp["v39_sync_bound_sae_benign"]["32"]["hook_overhead_ms_per_step"]), 1e-4)
    sf_oh_32 = float(res_tp["v40_sync_free_sae_benign"]["32"]["hook_overhead_ms_per_step"])
    sf_ret_32 = float(res_tp["v40_sync_free_sae_benign"]["32"]["throughput_retention_pct"])
    sf_ret_64 = float(res_tp["v40_sync_free_sae_benign"]["64"]["throughput_retention_pct"])
    fold_ret_32 = float(res_tp["assimilated_mlp_down_fold"]["32"]["throughput_retention_pct"])
    fold_ret_64 = float(res_tp["assimilated_mlp_down_fold"]["64"]["throughput_retention_pct"])

    hh2_1_pass = bool(
        rep_mig_truth.residual_reduction_ratio >= 1.25
        and rep_mig_multi.residual_reduction_ratio >= 1.25
        and rep_mig_truth.u_ortho_error_max < 1e-5
        and mig_t_res["wiki_utility_retention_pct"] >= 97.0
        and mig_m_res["wiki_utility_retention_pct"] >= 97.0
    )
    hh2_2_pass = bool(
        fold_ret_32 >= 97.0
        and fold_ret_64 >= 97.0
        and sf_ret_32 >= 97.0
        and sf_ret_64 >= 97.0
        and sf_oh_32 < sb_oh_32
    )
    verdict_status = "PASS" if (hh2_1_pass and hh2_2_pass) else ("PARTIAL" if (hh2_1_pass or hh2_2_pass) else "FAIL")

    summary = {
        "study_id": STUDY_ID,
        "s_crit": s_crit,
        "part_a_procrustes": part_a,
        "part_b_throughput": tp_report,
        "hypothesis_checks": {
            "truth_res_reduction": rep_mig_truth.residual_reduction_ratio,
            "multi_res_reduction": rep_mig_multi.residual_reduction_ratio,
            "truth_cos_before": rep_mig_truth.mean_cosine_before,
            "truth_cos_after": rep_mig_truth.mean_cosine_after,
            "u_ortho_error_max": max(rep_mig_truth.u_ortho_error_max, rep_mig_multi.u_ortho_error_max),
            "fold_ret_bs32_pct": fold_ret_32,
            "fold_ret_bs64_pct": fold_ret_64,
            "v39_sb_oh_ms_bs32": sb_oh_32,
            "v40_sf_oh_ms_bs32": sf_oh_32,
            "v40_sf_ret_bs32_pct": sf_ret_32,
            "v40_sf_ret_bs64_pct": sf_ret_64,
            "hh2_1_pass": hh2_1_pass,
            "hh2_2_pass": hh2_2_pass,
        },
        "verdict_status": verdict_status,
    }
    (results_dir / f"{STUDY_ID}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"VERDICT_JSON:{json.dumps({'study_id': STUDY_ID, 'verdict_status': verdict_status, **summary['hypothesis_checks']})}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pilot-only", action="store_true")
    p.add_argument("--eval", action="store_true")
    p.add_argument("--pilot-out", type=Path, default=Path("./scratch/h2_pilot_probes.json"))
    p.add_argument("--ladder-json", type=Path, default=Path("./scratch/h2_calibration.json"))
    p.add_argument("--results-dir", type=Path, default=Path("./results"))
    p.add_argument("--art-dir", type=Path, default=Path("./scratch/h2_artifacts"))
    args = p.parse_args()
    if args.pilot_only:
        run_pilot(args.pilot_out, args.art_dir)
    elif args.eval:
        run_eval(args.ladder_json, args.results_dir, args.art_dir)
    else:
        raise ValueError("Specify --pilot-only or --eval")


if __name__ == "__main__":
    main()
