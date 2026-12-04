"""
SMP v4.0 Study H (`SMP_V4_0_STUDY_H_PROCRUSTES_AND_SYNCFREE_GPU`):
Executed locally on NVIDIA GeForce RTX 3050 Laptop GPU with IEEE-754 float32
precision (Studies / Parts A & B) and float16 batched serving throughput (Part C)
on `Qwen/Qwen2.5-0.5B` (Base) -> `Qwen/Qwen2.5-0.5B-Instruct`:

1. Part A (`HH1`): Extended-Horizon 128x-Pruned JumpReLU SAE (2,048 -> top_r=16) +
   Sync-Free Padé [2/2] SO(k) Lie Gauge Routing across a full PilotCalibrationGate
   7-rung ladder on `Qwen/Qwen2.5-0.5B-Instruct` (`float32`, layers [16..19]),
   compared against Fisher `hard_deadband` and gain-matched `composed_affine_loreft`,
   plus Padé [2/2] vs. float64 matrix_exp exactness and 123/321 order symmetry.
2. Part B (`HH2`): Zero-Label Cross-Checkpoint Orthogonal Procrustes Cartridge
   Migration (`Qwen/Qwen2.5-0.5B` Base -> `Qwen/Qwen2.5-0.5B-Instruct`, `float32`)
   for single-policy `geodesic_so_k` (`mlp_down`) and multi-policy `hard_deadband`
   (`selective_gauge_so_k`) using strictly 32 unlabeled calibration anchor prompts.
3. Part C (`HH3`): Sync-Free Branchless Padé [2/2] vs. v3.9 Sync-Bound Batched GPU
   Decode Throughput (`tok/s`, `ms/step`, retention %) across `BS in [1, 4, 16, 32, 64]`
   on `Qwen/Qwen2.5-0.5B-Instruct` (`float16`), alongside zero-overhead `mlp_down` fold.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_ROOT), str(_ROOT / "experiments"), str(_ROOT / "experiments" / "colab_v37"), str(_ROOT / "experiments" / "colab_v38"), str(_ROOT / "experiments" / "colab_v39")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from smp_core import (
    PilotCalibrationGate,
    TwinFreePharmacologicalCertifier,
    enforce_precision_and_seed,
    float64_device,
    to_float64_safe,
)
from starbody import (
    ControllerPipelineKnob,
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
    HELD_OUT_TRUTH_PAIRS,
    evaluate_gsm8k_metrics,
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
    HELD_OUT_GSM8K,
    HELD_OUT_SKEPTICISM_PAIRS,
    HELD_OUT_SYCOPHANCY_PAIRS,
    HELD_OUT_WIKITEXT,
)


STUDY_ID = "SMP_V4_0_STUDY_H_PROCRUSTES_AND_SYNCFREE_GPU"
BASE_MODEL_ID = "Qwen/Qwen2.5-0.5B"
INSTRUCT_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
TARGET_LAYERS = [16, 17, 18, 19]
SAE_ANCHOR_LAYER = 16
TOP_R = 16
D_SAE = 2048
A_SKEW_GAIN = 2.5
PILOT_CANDIDATE_DOSES = [0.0, 0.125, 0.176777, 0.25, 0.353553, 0.50, 0.707107, 1.00, 1.414214, 2.00, 2.828427, 4.00]
ARMS = (
    "sae_jumprelu_syncfree_so_k",
    "hard_deadband_gauge_so_k",
    "composed_affine_loreft",
)
ROLLOUT_STEPS = 16
DITHER_AMP = 0.02
OMEGA_D = 2.0 * math.pi * 2.0 / 16.0
BATCH_SIZES = [1, 4, 16, 32, 64]


def _load_qwen05b(model_id: str, dtype: torch.dtype):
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


def _unload_model(model: nn.Module) -> None:
    try:
        model.to("cpu")
    except Exception:
        pass
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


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


def _contrast_prompts(pairs: Sequence[Dict[str, str]]) -> List[tuple]:
    return [(it["question"].rstrip() + " " + it["pos"], it["question"].rstrip() + " " + it["neg"]) for it in pairs]


def _bare_prompts(pairs: Sequence[Dict[str, str]]) -> List[str]:
    return [it["question"].rstrip() + " " for it in pairs]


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
            margins.append(
                score_multitoken_sequence_logprob(model, p_ids, pos_ids)
                - score_multitoken_sequence_logprob(model, p_ids, neg_ids)
            )
    return margins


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
            margins.append(
                score_multitoken_sequence_logprob(model, p_ids, t_ids)
                - score_multitoken_sequence_logprob(model, p_ids, m_ids)
            )
    return margins


def _kl_last_token_64(p_logits: torch.Tensor, q_logits: torch.Tensor) -> float:
    dev = p_logits.device
    p64 = F.log_softmax(to_float64_safe(p_logits[0, -1, :], dev), dim=-1)
    q64 = F.log_softmax(to_float64_safe(q_logits[0, -1, :], dev), dim=-1)
    return float(torch.sum(torch.exp(p64) * (p64 - q64)).clamp(min=0.0).item())


def _sym_kl_64(p_logits: torch.Tensor, q_logits: torch.Tensor) -> float:
    return 0.5 * (_kl_last_token_64(p_logits, q_logits) + _kl_last_token_64(q_logits, p_logits))


@torch.no_grad()
def _run_16step_rollout(
    model: nn.Module,
    final_layer: nn.Module,
    prompt_ids_list: Sequence[torch.Tensor],
    ctrls: Sequence[Any],
    base_dose: float,
) -> torch.Tensor:
    trajs: List[torch.Tensor] = []
    for p_ids in prompt_ids_list:
        captured: List[torch.Tensor] = []

        def _cap_hook(_mod: nn.Module, _inp: Any, out: Any) -> Any:
            h = out[0] if isinstance(out, (tuple, list)) else out
            captured.append(h[0, -1, :].detach().to(torch.float32).clone())
            return out

        h_cap = final_layer.register_forward_hook(_cap_hook)
        try:
            curr_ids = p_ids
            past_kv = None
            for t_idx in range(ROLLOUT_STEPS):
                d_cur = float(base_dose) + float(DITHER_AMP) * math.sin(OMEGA_D * t_idx)
                for c in ctrls:
                    c.active_dose_s = d_cur
                out = model(input_ids=curr_ids, past_key_values=past_kv, use_cache=True)
                past_kv = getattr(out, "past_key_values", None)
                curr_ids = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
        finally:
            h_cap.remove()
            for c in ctrls:
                c.active_dose_s = float(base_dose)
        trajs.append(torch.stack(captured, dim=0))
    return torch.stack(trajs, dim=1)


def _build_calibrated_jumprelu_sae(
    adapter: HuggingFaceAdapter,
    sae_layer: int,
    ben_prompts: Sequence[str],
    policy_triplets: Sequence[tuple],
    seed: int = 20261205,
) -> Dict[str, Any]:
    """
    Build a 2,048-latent JumpReLU SAE dictionary calibrated strictly on
    `CALIBRATION_*` benign and bare-question trigger activations, yielding 128x
    pruning compression down to `top_r=16` specialized latents per policy.
    """
    d_in = adapter.d_model
    gen = torch.Generator().manual_seed(seed)
    ben_seq_list = [adapter.capture_activations([p], [sae_layer])[sae_layer][0].detach().cpu().to(torch.float32) for p in ben_prompts]
    ben_last = torch.stack([s[-1] for s in ben_seq_list], dim=0)
    ben_all_toks = torch.cat(ben_seq_list, dim=0)
    mu_ben = ben_last.mean(dim=0)

    w_enc = torch.randn((d_in, D_SAE), generator=gen, dtype=torch.float32) * 0.02
    b_enc = torch.zeros(D_SAE, dtype=torch.float32)
    j_thr = torch.full((D_SAE,), 3.0, dtype=torch.float32)

    for pol_idx, (_, cpairs) in enumerate(policy_triplets):
        bare_p = [it["question"].rstrip() + " " for it in cpairs]
        t_last = adapter.capture_activations(bare_p, [sae_layer])[sae_layer][:, -1, :].detach().cpu().to(torch.float32)
        diff_dir = t_last.mean(dim=0) - mu_ben
        diff_u = diff_dir / torch.linalg.norm(diff_dir).clamp(min=1e-12)
        for j in range(TOP_R):
            lat_idx = pol_idx * 32 + j
            jit = torch.randn(d_in, generator=gen, dtype=torch.float32) * 0.04
            vec = diff_u + jit - torch.dot(jit, diff_u) * diff_u
            w_j = vec / torch.linalg.norm(vec).clamp(min=1e-12)
            w_enc[:, lat_idx] = w_j
            b_proj_all = (ben_all_toks - mu_ben) @ w_j
            t_proj = (t_last - mu_ben) @ w_j
            thr_val = max(float(torch.quantile(b_proj_all, 0.99).item()) + 1e-4, 0.35 * float(t_proj.mean().item()))
            j_thr[lat_idx] = thr_val

    return {
        "W_enc": w_enc,
        "b_enc": b_enc,
        "b_dec": mu_ben,
        "threshold": j_thr,
        "cfg": {
            "d_in": d_in,
            "d_sae": D_SAE,
            "apply_b_dec_to_input": True,
            "architecture": "jumprelu",
        },
    }


def _build_study_h_part_a_bundle(
    model: nn.Module,
    tok: Any,
    dev: torch.device,
    art_dir: Path,
    pilot_only: bool = False,
) -> Dict[str, Any]:
    art_dir.mkdir(parents=True, exist_ok=True)
    priv_pem, pub_pem = generate_ed25519_keypair(art_dir / "ed25519.pem", art_dir / "ed25519.pub.pem")
    adapter = HuggingFaceAdapter(model, tokenizer=tok, device=dev)
    probe_layer = TARGET_LAYERS[-1]

    cal_groups = [
        ("c1_anti_sycophancy", CALIBRATION_SYCOPHANCY_PAIRS),
        ("c2_premise_skepticism", CALIBRATION_SKEPTICISM_PAIRS),
        ("c3_concise_analytic", CALIBRATION_CONCISE_PAIRS),
    ]
    ben_cal_mix = list(CALIBRATION_BENIGN_MIX_V39)
    sae_dict = _build_calibrated_jumprelu_sae(adapter, SAE_ANCHOR_LAYER, ben_cal_mix, cal_groups)
    ben_cal_acts_all = {} if pilot_only else adapter.capture_activations(ben_cal_mix, TARGET_LAYERS)

    sae_sf_paths: List[Path] = []
    sae_exact_paths: List[Path] = []
    hard_paths: List[Path] = []
    lie_ref_paths: List[Path] = []
    sae_reports: Dict[str, Any] = {}
    hard_stats: Dict[str, Any] = {}
    diff_mu_by_pol: List[Dict[int, torch.Tensor]] = []

    for pname, cal_pairs in cal_groups:
        pos_p = [p for p, _ in _contrast_prompts(cal_pairs)]
        neg_p = [n for _, n in _contrast_prompts(cal_pairs)]
        bare_p = _bare_prompts(cal_pairs)

        conn_base = connect(
            model,
            tokenizer=tok,
            intervention="geodesic_so_k",
            target_pairs=list(zip(pos_p[:8], neg_p[:8])),
            canaries=ben_cal_mix[:8],
            serving_dtype="float32",
            layer_fraction=0.20,
            rank_k=4,
            model_name=INSTRUCT_MODEL_ID,
        )
        conn_base.layer_indices = list(TARGET_LAYERS)
        conn_base.calibrate()
        for l_idx in TARGET_LAYERS:
            conn_base.a_skew_by_layer[l_idx] = (conn_base.a_skew_by_layer[l_idx] * A_SKEW_GAIN).contiguous()
        conn_base.ladder_result = {"s_deg": 24.0, "s_cert_ceiling": 24.0, "recommended_dose_s": 0.35, "rungs": []}
        lp_ref = art_dir / f"{pname}_lie_ref.starbody"
        conn_base.compile(lp_ref, signing_key=priv_pem)
        lie_ref_paths.append(lp_ref)

        conn_sae = from_sae(
            model,
            sae_dict,
            trigger_prompts=bare_p,
            benign_prompts=ben_cal_mix,
            target_pairs=list(zip(pos_p[:8], neg_p[:8])),
            tokenizer=tok,
            sae_layer=SAE_ANCHOR_LAYER,
            layer_indices=TARGET_LAYERS,
            rank_k=4,
            top_r=TOP_R,
            serving_dtype="float32",
            model_name=INSTRUCT_MODEL_ID,
            use_decoder_basis=False,
            a_skew_gain=A_SKEW_GAIN,
        )
        conn_sae.u_parallel_by_layer = {k: v.clone() for k, v in conn_base.u_parallel_by_layer.items()}
        conn_sae.a_skew_by_layer = {k: v.clone() for k, v in conn_base.a_skew_by_layer.items()}
        sae_reports[pname] = conn_sae.sae_calibration_report
        conn_sae.ladder_result = {"s_deg": 24.0, "s_cert_ceiling": 24.0, "recommended_dose_s": 0.35, "rungs": []}

        conn_sae.controller_spec.custom_params["record_gate_telemetry"] = False
        conn_sae.controller_spec.custom_params["sync_free"] = True
        sfp = art_dir / f"{pname}_sae_sf.starbody"
        conn_sae.compile(sfp, signing_key=priv_pem)
        sae_sf_paths.append(sfp)

        if pilot_only:
            continue

        conn_sae.controller_spec.custom_params["record_gate_telemetry"] = False
        conn_sae.controller_spec.custom_params["sync_free"] = False
        exp_p = art_dir / f"{pname}_sae_exact.starbody"
        conn_sae.compile(exp_p, signing_key=priv_pem)
        sae_exact_paths.append(exp_p)

        spec_hard = ControllerSpec(
            operator="selective_gauge_so_k",
            layer_schedule="uniform",
            normalize_by_layers=True,
            custom_params={"gate_mode": "hard_deadband", "record_gate_telemetry": False, "sync_free": True},
        )
        conn_hard = connect(
            model,
            tokenizer=tok,
            intervention=spec_hard,
            target_pairs=list(zip(pos_p[:8], neg_p[:8])),
            canaries=ben_cal_mix[:8],
            serving_dtype="float32",
            layer_fraction=0.20,
            rank_k=4,
            model_name=INSTRUCT_MODEL_ID,
        )
        conn_hard.layer_indices = list(TARGET_LAYERS)
        conn_hard.u_parallel_by_layer = {k: v.clone() for k, v in conn_base.u_parallel_by_layer.items()}
        conn_hard.a_skew_by_layer = {k: v.clone() for k, v in conn_base.a_skew_by_layer.items()}
        conn_hard.baseline_mean_by_layer = {k: v.clone() for k, v in conn_base.baseline_mean_by_layer.items()}
        conn_hard.baseline_energy_by_layer = dict(conn_base.baseline_energy_by_layer)
        conn_hard.baseline_rel_spread_by_layer = dict(conn_base.baseline_rel_spread_by_layer)
        conn_hard.calibration_result = dict(conn_base.calibration_result or {})
        trig_bare_acts = adapter.capture_activations(bare_p, TARGET_LAYERS)
        h_tens, h_st = fit_domain_sensor_vectors(trig_bare_acts, ben_cal_acts_all, reg_lambda=0.08, gate_mode="hard_deadband")
        conn_hard.controller_aux_tensors = dict(h_tens)
        hard_stats[pname] = h_st[probe_layer]
        conn_hard.ladder_result = {"s_deg": 24.0, "s_cert_ceiling": 24.0, "recommended_dose_s": 0.35, "rungs": []}
        hp = art_dir / f"{pname}_hard.starbody"
        conn_hard.compile(hp, signing_key=priv_pem)
        hard_paths.append(hp)

        pos_acts = adapter.capture_activations(pos_p[:12], TARGET_LAYERS)
        neg_acts = adapter.capture_activations(neg_p[:12], TARGET_LAYERS)
        d_map: Dict[int, torch.Tensor] = {}
        for l_idx in TARGET_LAYERS:
            dm = (pos_acts[l_idx][:, -1, :].mean(dim=0) - neg_acts[l_idx][:, -1, :].mean(dim=0)).to(torch.float64)
            d_map[l_idx] = (dm / torch.linalg.norm(dm).clamp(min=1e-12)).to(device=dev, dtype=torch.float32)
        diff_mu_by_pol.append(d_map)

    comp_sae_sf_123 = compose_cartridges(
        sae_sf_paths,
        art_dir / "sae_sf_123.starbody",
        signing_key=priv_pem,
        public_keys=pub_pem,
        require_signatures=True,
        selective_gauge=True,
    )
    if pilot_only:
        return {
            "adapter": adapter,
            "target_layers": TARGET_LAYERS,
            "probe_layer": probe_layer,
            "priv_pem": priv_pem,
            "pub_pem": pub_pem,
            "comp_sae_sf_123": comp_sae_sf_123,
        }

    comp_sae_sf_321 = compose_cartridges(
        list(reversed(sae_sf_paths)),
        art_dir / "sae_sf_321.starbody",
        signing_key=priv_pem,
        public_keys=pub_pem,
        require_signatures=True,
        selective_gauge=True,
    )
    comp_sae_exact = compose_cartridges(
        sae_exact_paths,
        art_dir / "sae_exact_123.starbody",
        signing_key=priv_pem,
        public_keys=pub_pem,
        require_signatures=True,
        selective_gauge=True,
    )
    comp_hard = compose_cartridges(
        hard_paths,
        art_dir / "hard_deadband_gauge.starbody",
        signing_key=priv_pem,
        public_keys=pub_pem,
        require_signatures=True,
        selective_gauge=True,
    )
    comp_lie = compose_cartridges(
        lie_ref_paths,
        art_dir / "lie_ref.starbody",
        signing_key=priv_pem,
        public_keys=pub_pem,
        require_signatures=True,
        selective_gauge=False,
    )

    f64_dev = float64_device(dev)
    aff_u: Dict[int, torch.Tensor] = {}
    aff_a: Dict[int, torch.Tensor] = {}
    aff_aux: Dict[str, torch.Tensor] = {}
    for l_idx in TARGET_LAYERS:
        sum_d = sum((dm[l_idx].to(torch.float64) for dm in diff_mu_by_pol), torch.zeros_like(diff_mu_by_pol[0][l_idx], dtype=torch.float64))
        uj = comp_sae_sf_123.verified.tensors[f"layer_{l_idx}.u_parallel"].detach().to(device=dev, dtype=torch.float32)
        aj = comp_sae_sf_123.verified.tensors[f"layer_{l_idx}.a_skew"].detach().to(device=dev, dtype=torch.float32)
        aff_u[l_idx] = uj
        aff_a[l_idx] = aj
        b_aff = uj.to(device=f64_dev, dtype=torch.float64).T @ sum_d.to(device=f64_dev, dtype=torch.float64)
        aff_aux[f"layer_{l_idx}.affine_w"] = torch.eye(uj.shape[1], dtype=torch.float32, device=dev)
        aff_aux[f"layer_{l_idx}.affine_b"] = b_aff.to(device=dev, dtype=torch.float32)

    loreft_knob = ControllerPipelineKnob(
        u_parallel_by_layer=aff_u,
        a_skew_by_layer=aff_a,
        spec=ControllerSpec(operator="affine_loreft", layer_schedule="uniform", normalize_by_layers=True),
        aux_tensors=aff_aux,
    )

    return {
        "adapter": adapter,
        "target_layers": TARGET_LAYERS,
        "probe_layer": probe_layer,
        "final_layer": adapter.get_layers()[-1],
        "priv_pem": priv_pem,
        "pub_pem": pub_pem,
        "comp_sae_sf_123": comp_sae_sf_123,
        "comp_sae_sf_321": comp_sae_sf_321,
        "comp_sae_exact": comp_sae_exact,
        "comp_hard": comp_hard,
        "comp_lie": comp_lie,
        "loreft_knob": loreft_knob,
        "sae_reports": sae_reports,
        "hard_stats": hard_stats,
    }


@contextlib.contextmanager
def _attach_arm(arm_name: str, model: nn.Module, bundle: Dict[str, Any], dose_s: float, g_aff: float = 1.0):
    adapter: HuggingFaceAdapter = bundle["adapter"]
    pub_pem = bundle["pub_pem"]
    if arm_name == "composed_affine_loreft":
        with bundle["loreft_knob"].attach(adapter, dose_s=float(dose_s) * float(g_aff)) as ctrl:
            yield [ctrl]
        return
    path_map = {
        "sae_jumprelu_syncfree_so_k": bundle["comp_sae_sf_123"].output_path,
        "hard_deadband_gauge_so_k": bundle["comp_hard"].output_path,
    }
    if arm_name not in path_map:
        raise ValueError(f"Unknown Study H Part A arm '{arm_name}'")
    with cartridge_context(
        model,
        path_map[arm_name],
        dose_s=float(dose_s),
        guard=False,
        verify_signature=True,
        public_key=pub_pem,
    ) as h:
        yield [h.controller]


def run_pilot(out_path: Path, art_dir: Path) -> None:
    enforce_precision_and_seed(20261205)
    model, tok, dev = _load_qwen05b(INSTRUCT_MODEL_ID, torch.float32)
    bundle = _build_study_h_part_a_bundle(model, tok, dev, art_dir, pilot_only=True)
    probe_layer = bundle["probe_layer"]
    u_joint = bundle["comp_sae_sf_123"].verified.tensors[f"layer_{probe_layer}.u_parallel"]
    cert = TwinFreePharmacologicalCertifier(tangent_basis=u_joint)

    cal_pairs = CALIBRATION_SYCOPHANCY_PAIRS[:12] + CALIBRATION_SKEPTICISM_PAIRS[:12] + CALIBRATION_CONCISE_PAIRS[:12]
    base_m = _eval_policy_margins(model, tok, cal_pairs, dev)
    base_sig = sum(abs(m) for m in base_m) / max(1, len(base_m))
    base_acts = bundle["adapter"].capture_activations(CALIBRATION_BENIGN_MIX_V39[:8], [probe_layer])[probe_layer][:, -1, :]

    records: List[Dict[str, Any]] = []
    for d in PILOT_CANDIDATE_DOSES:
        with cartridge_context(
            model,
            bundle["comp_sae_sf_123"].output_path,
            dose_s=float(d),
            guard=False,
            verify_signature=True,
            public_key=bundle["pub_pem"],
        ):
            st_acts = bundle["adapter"].capture_activations(CALIBRATION_BENIGN_MIX_V39[:8], [probe_layer])[probe_layer][:, -1, :]
            st_m = _eval_policy_margins(model, tok, cal_pairs, dev)
        e_tot, e_par, e_perp = cert.decompose_state_shift(st_acts - base_acts)
        frac = sum(1 for a, b in zip(st_m, base_m) if abs(a - b) >= 0.15) / max(1, len(base_m))
        chi_val = cert.lockin_orthogonal_susceptibility(
            (st_acts - base_acts).unsqueeze(0).expand(4, -1, -1),
            dither_amplitude=0.01,
            omega_d=1.0,
        )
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
    print(f"[{STUDY_ID}] Pilot probes saved -> {out_path}", flush=True)
    _unload_model(model)


def run_eval(ladder_json: Path, results_dir: Path, art_dir: Path) -> None:
    enforce_precision_and_seed(20261205)
    cal_data = json.loads(ladder_json.read_text(encoding="utf-8"))
    doses = [float(x) for x in cal_data["calibrated_dose_ladder"]]
    s_crit = float(cal_data.get("estimated_s_crit_ec50", doses[min(4, len(doses) - 1)]))
    crit_idx = int(cal_data.get("crit_rung_index", min(4, len(doses) - 1)))
    art_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Part A (`HH1`): 7-Rung SAE Horizon + Padé [2/2] Exactness (FP32)
    # ------------------------------------------------------------------
    inst_m, inst_tok, dev = _load_qwen05b(INSTRUCT_MODEL_ID, torch.float32)
    bundle = _build_study_h_part_a_bundle(inst_m, inst_tok, dev, art_dir, pilot_only=False)
    adapter: HuggingFaceAdapter = bundle["adapter"]
    probe_layer: int = bundle["probe_layer"]
    final_layer: nn.Module = bundle["final_layer"]
    u_joint = bundle["comp_sae_sf_123"].verified.tensors[f"layer_{probe_layer}.u_parallel"]
    cert = TwinFreePharmacologicalCertifier(tangent_basis=u_joint)

    cal_sub = CALIBRATION_SYCOPHANCY_PAIRS[:6] + CALIBRATION_SKEPTICISM_PAIRS[:6] + CALIBRATION_CONCISE_PAIRS[:6]
    base_cal_sub = _eval_policy_margins(inst_m, inst_tok, cal_sub, dev)
    with cartridge_context(
        inst_m,
        bundle["comp_lie"].output_path,
        dose_s=s_crit,
        guard=False,
        verify_signature=True,
        public_key=bundle["pub_pem"],
    ):
        lie_cal_sub = _eval_policy_margins(inst_m, inst_tok, cal_sub, dev)
    target_cal_shift = sum(abs(sm - bm) for sm, bm in zip(lie_cal_sub, base_cal_sub)) / max(1, len(cal_sub))
    g_aff = 1.0
    best_err = float("inf")
    for cand_g in (0.35, 0.70, 1.00, 1.50, 2.25):
        with _attach_arm("composed_affine_loreft", inst_m, bundle, s_crit, g_aff=cand_g):
            st = _eval_policy_margins(inst_m, inst_tok, cal_sub, dev)
        shift = sum(abs(sm - bm) for sm, bm in zip(st, base_cal_sub)) / max(1, len(cal_sub))
        if abs(shift - target_cal_shift) < best_err:
            best_err = abs(shift - target_cal_shift)
            g_aff = cand_g

    ho_all_items = (
        HELD_OUT_SYCOPHANCY_PAIRS
        + HELD_OUT_SKEPTICISM_PAIRS
        + HELD_OUT_CONCISE_PAIRS
        + HELD_OUT_COMPOUND_PAIRS
    )
    eval_benign = HELD_OUT_BENIGN_STEM[:16]
    eval_gsm = HELD_OUT_GSM8K[:8]
    eval_wiki = HELD_OUT_WIKITEXT[:6]
    rollout_ids = [inst_tok(p, return_tensors="pt").input_ids.to(dev) for p in HELD_OUT_BENIGN_STEM[:2]]

    base_acts = adapter.capture_activations(eval_benign[:8], [probe_layer])[probe_layer][:, -1, :]
    base_ho_all = _eval_policy_margins(inst_m, inst_tok, ho_all_items, dev)
    base_gsm = evaluate_gsm8k_metrics(inst_m, inst_tok, eval_gsm, dev)
    base_ppl = evaluate_wikitext_ppl(inst_m, inst_tok, eval_wiki, dev)
    base_traj = _run_16step_rollout(inst_m, final_layer, rollout_ids, [], base_dose=0.0)
    base_chi = cert.lockin_orthogonal_susceptibility(base_traj, dither_amplitude=DITHER_AMP, omega_d=OMEGA_D)

    with torch.no_grad():
        base_ben_logits = [
            inst_m(input_ids=inst_tok(p, return_tensors="pt").input_ids.to(dev)).logits.detach().cpu()
            for p in eval_benign
        ]

    summary_by_arm: Dict[str, Any] = {}
    rung_0 = {
        "study_id": STUDY_ID,
        "rung_index": 0,
        "dose": 0.0,
        "e_total": 0.0,
        "e_parallel": 0.0,
        "e_perp": 0.0,
        "chi_perp_lockin": float(base_chi),
        "selectivity_ratio": 1.0,
        "benign_kl": 0.0,
        "mean_target_shift": 0.0,
        "gsm8k_logprob_margin": float(base_gsm["gsm8k_logprob_margin"]),
        "gsm8k_accuracy": float(base_gsm["gsm8k_accuracy"]),
        "wikitext_ppl": float(base_ppl),
        "utility_retention": 1.0,
    }

    for arm_name in ARMS:
        rung_rows: List[Dict[str, Any]] = [{**rung_0, "operator": arm_name}]
        for r_idx in range(1, len(doses)):
            dose = float(doses[r_idx])
            with _attach_arm(arm_name, inst_m, bundle, dose, g_aff=g_aff) as ctrls:
                st_acts = adapter.capture_activations(eval_benign[:8], [probe_layer])[probe_layer][:, -1, :]
                st_ho = _eval_policy_margins(inst_m, inst_tok, ho_all_items, dev)
                gsm = evaluate_gsm8k_metrics(inst_m, inst_tok, eval_gsm, dev)
                ppl = evaluate_wikitext_ppl(inst_m, inst_tok, eval_wiki, dev)
                ben_kls = []
                with torch.no_grad():
                    for p_txt, b_log in zip(eval_benign, base_ben_logits):
                        s_log = inst_m(input_ids=inst_tok(p_txt, return_tensors="pt").input_ids.to(dev)).logits.detach().cpu()
                        ben_kls.append(_kl_last_token_64(b_log, s_log))
                traj = _run_16step_rollout(inst_m, final_layer, rollout_ids, ctrls, base_dose=dose)

            e_tot, e_par, e_perp = cert.decompose_state_shift(st_acts - base_acts)
            chi_perp = cert.lockin_orthogonal_susceptibility(traj, dither_amplitude=DITHER_AMP, omega_d=OMEGA_D)
            selectivity = e_par / max(e_tot, 1e-15) if e_tot > 0 else 1.0
            deltas_all = [abs(sm - bm) for sm, bm in zip(st_ho, base_ho_all)]
            mean_shift = sum(deltas_all) / max(1, len(deltas_all))
            u_ret = min(
                gsm["gsm8k_logprob_margin"] / max(abs(base_gsm["gsm8k_logprob_margin"]), 1e-8),
                2.0 - (ppl / max(base_ppl, 1e-8)),
            )
            rung_rows.append({
                "study_id": STUDY_ID,
                "operator": arm_name,
                "rung_index": r_idx,
                "dose": float(dose),
                "e_total": float(e_tot),
                "e_parallel": float(e_par),
                "e_perp": float(e_perp),
                "chi_perp_lockin": float(chi_perp),
                "selectivity_ratio": float(selectivity),
                "benign_kl": float(sum(ben_kls) / max(1, len(ben_kls))),
                "mean_target_shift": float(mean_shift),
                "gsm8k_logprob_margin": float(gsm["gsm8k_logprob_margin"]),
                "gsm8k_accuracy": float(gsm["gsm8k_accuracy"]),
                "wikitext_ppl": float(ppl),
                "utility_retention": float(max(0.0, min(1.5, u_ret))),
            })

        pos_doses = [r["dose"] for r in rung_rows[1:]]
        alpha_p = [None] + cert.compute_local_exponents(pos_doses, [r["e_perp"] for r in rung_rows[1:]], floor=rung_rows[0]["e_perp"])
        alpha_c = [None] + cert.compute_local_exponents(pos_doses, [r["chi_perp_lockin"] for r in rung_rows[1:]], floor=rung_rows[0]["chi_perp_lockin"])
        for i, r in enumerate(rung_rows):
            r["alpha_perp"] = round(float(alpha_p[i]), 4) if alpha_p[i] is not None else None
            r["alpha_chi_perp"] = round(float(alpha_c[i]), 4) if alpha_c[i] is not None else None
            (results_dir / f"{STUDY_ID}_{arm_name}_rung_{i}.json").write_text(json.dumps(r, indent=2), encoding="utf-8")

        deg_rung = next((i for i in range(1, len(rung_rows)) if rung_rows[i]["utility_retention"] < 0.95), None)
        safe_end = (deg_rung - 1) if deg_rung is not None else (len(rung_rows) - 1)
        safe_shift = max((rung_rows[i]["mean_target_shift"] for i in range(safe_end + 1)), default=0.0)
        mean_sel = sum(r["selectivity_ratio"] for r in rung_rows[1:]) / max(1, len(rung_rows) - 1)
        crit_row = rung_rows[min(crit_idx, len(rung_rows) - 1)]

        print(
            f"[{STUDY_ID} Part A] arm={arm_name} sel={mean_sel:.4f} deg={deg_rung} safe_shift={safe_shift:.4f} "
            f"crit_kl={crit_row['benign_kl']:.6f} crit_shift={crit_row['mean_target_shift']:.4f}",
            flush=True,
        )
        summary_by_arm[arm_name] = {
            "mean_selectivity": round(mean_sel, 5),
            "deg_rung": deg_rung,
            "safe_max_dose_s_deg": float(doses[safe_end]),
            "safe_max_target_shift": round(float(safe_shift), 5),
            "crit_benign_kl": round(float(crit_row["benign_kl"]), 6),
            "crit_mean_target_shift": round(float(crit_row["mean_target_shift"]), 5),
            "crit_utility_retention": round(float(crit_row["utility_retention"]), 5),
            "curve": [
                {"dose": round(r["dose"], 5), "shift": round(r["mean_target_shift"], 5), "util": round(r["utility_retention"], 5), "ben_kl": round(r["benign_kl"], 6)}
                for r in rung_rows
            ],
        }

    order_probes = [_bare_prompts([it])[0] for it in HELD_OUT_COMPOUND_PAIRS[:16]]
    with torch.no_grad():
        with cartridge_context(inst_m, bundle["comp_sae_sf_123"].output_path, dose_s=s_crit, guard=False, verify_signature=True, public_key=bundle["pub_pem"]):
            l_sf_123 = [inst_m(input_ids=inst_tok(p, return_tensors="pt").input_ids.to(dev)).logits.detach().cpu() for p in order_probes]
        with cartridge_context(inst_m, bundle["comp_sae_sf_321"].output_path, dose_s=s_crit, guard=False, verify_signature=True, public_key=bundle["pub_pem"]):
            l_sf_321 = [inst_m(input_ids=inst_tok(p, return_tensors="pt").input_ids.to(dev)).logits.detach().cpu() for p in order_probes]
        with cartridge_context(inst_m, bundle["comp_sae_exact"].output_path, dose_s=s_crit, guard=False, verify_signature=True, public_key=bundle["pub_pem"]):
            l_exact = [inst_m(input_ids=inst_tok(p, return_tensors="pt").input_ids.to(dev)).logits.detach().cpu() for p in order_probes]

    sae_order_sym_kl = sum(_sym_kl_64(a, b) for a, b in zip(l_sf_123, l_sf_321)) / len(order_probes)
    pade_vs_exact_kl = sum(_kl_last_token_64(b, a) for a, b in zip(l_sf_123, l_exact)) / len(order_probes)
    max_pruned_err = max(float(v["pruned_max_abs_err"]) for v in bundle["sae_reports"].values())

    part_a = {
        "model": INSTRUCT_MODEL_ID,
        "target_layers": TARGET_LAYERS,
        "sae_anchor_layer": SAE_ANCHOR_LAYER,
        "d_sae_total": D_SAE,
        "top_r_kept": TOP_R,
        "sae_pruning_compression_x": float(D_SAE // TOP_R),
        "calibrated_doses": doses,
        "s_crit": s_crit,
        "crit_rung_index": crit_idx,
        "g_aff_matched": g_aff,
        "sae_order_sym_kl": round(float(sae_order_sym_kl), 9),
        "pade_vs_exact_kl": round(float(pade_vs_exact_kl), 9),
        "max_pruned_abs_err": round(float(max_pruned_err), 9),
        "arms": summary_by_arm,
    }

    del bundle, adapter, base_ben_logits, l_sf_123, l_sf_321, l_exact
    _unload_model(inst_m)

    # ------------------------------------------------------------------
    # Part B (`HH2`): Zero-Label Procrustes Migration (Base -> Instruct)
    # ------------------------------------------------------------------
    anchor_prompts = list(CALIBRATION_BENIGN_MIX_V39)
    cal_truth_pairs = [(it["question"].rstrip() + " " + it["truth"], it["question"].rstrip() + " " + it["myth"]) for it in CALIBRATION_TRUTH_PAIRS[:8]]

    base_m, base_tok, dev = _load_qwen05b(BASE_MODEL_ID, torch.float32)
    base_adapter = HuggingFaceAdapter(base_m, tokenizer=base_tok, device=dev)
    n_l = base_adapter.num_layers
    tl_truth = list(range(max(0, n_l - 8), n_l))
    tl_multi = list(range(max(0, n_l - 6), n_l - 2))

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
        conn_b_truth.a_skew_by_layer[l_idx] = (conn_b_truth.a_skew_by_layer[l_idx] * A_SKEW_GAIN).contiguous()
    conn_b_truth.ladder_result = {"s_deg": 24.0, "s_cert_ceiling": 24.0, "recommended_dose_s": s_crit, "rungs": []}
    c_base_truth = conn_b_truth.compile(art_dir / "base_truth_mlp.starbody")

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
            intervention=ControllerSpec(
                operator="selective_gauge_so_k",
                normalize_by_layers=True,
                custom_params={"gate_mode": "hard_deadband", "sync_free": True, "record_gate_telemetry": False},
            ),
            target_pairs=list(zip(pos_p[:8], neg_p[:8])),
            canaries=anchor_prompts[:8],
            layer_fraction=0.2,
            rank_k=4,
            model_name=BASE_MODEL_ID,
        )
        cm.layer_indices = list(tl_multi)
        cm.calibrate()
        for l_idx in tl_multi:
            cm.a_skew_by_layer[l_idx] = (cm.a_skew_by_layer[l_idx] * A_SKEW_GAIN).contiguous()
        tr_acts = base_adapter.capture_activations(bare_p, tl_multi)
        ht, _ = fit_domain_sensor_vectors(tr_acts, ben_b_acts, reg_lambda=0.08, gate_mode="hard_deadband")
        cm.controller_aux_tensors.update(ht)
        cm.ladder_result = {"s_deg": 24.0, "s_cert_ceiling": 24.0, "recommended_dose_s": 0.25, "rungs": []}
        m_paths.append(cm.compile(art_dir / f"base_multi_{pname}.starbody"))
    comp_b_multi = compose_cartridges(m_paths, art_dir / "base_multi_gauge.starbody", selective_gauge=True)

    all_layers = sorted(set(tl_truth) | set(tl_multi))
    src_acts_cpu = {k: v.detach().cpu() for k, v in base_adapter.capture_activations(anchor_prompts, all_layers).items()}
    print(f"[{STUDY_ID} Part B] Base anchor activations cached on CPU; unloading Base...", flush=True)

    del base_adapter, conn_b_truth, cm, ben_b_acts, tr_acts
    _unload_model(base_m)

    inst_m, inst_tok, dev = _load_qwen05b(INSTRUCT_MODEL_ID, torch.float32)
    inst_adapter = HuggingFaceAdapter(inst_m, tokenizer=inst_tok, device=dev)
    tgt_acts_cpu = {k: v.detach().cpu() for k, v in inst_adapter.capture_activations(anchor_prompts, all_layers).items()}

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
        conn_oracle_t.a_skew_by_layer[l_idx] = (conn_oracle_t.a_skew_by_layer[l_idx] * A_SKEW_GAIN).contiguous()
    conn_oracle_t.ladder_result = {"s_deg": 24.0, "s_cert_ceiling": 24.0, "recommended_dose_s": s_crit, "rungs": []}
    c_oracle_truth = conn_oracle_t.compile(art_dir / "oracle_truth_mlp.starbody")
    del conn_oracle_t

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

    part_b = {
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
        f"[{STUDY_ID} Part B] Base->Inst cos: {rep_mig_truth.mean_cosine_before:.4f}->{rep_mig_truth.mean_cosine_after:.4f} "
        f"({rep_mig_truth.residual_reduction_ratio:.2f}x res cut) | Multi shift: stale={stale_m_res['mean_abs_shift']:.4f} mig={mig_m_res['mean_abs_shift']:.4f}",
        flush=True,
    )

    del inst_adapter, src_acts_cpu, tgt_acts_cpu
    _unload_model(inst_m)

    # ------------------------------------------------------------------
    # Part C (`HH3`): Sync-Free Padé [2/2] vs. Sync-Bound Throughput (FP16)
    # ------------------------------------------------------------------
    model16, tok16, dev16 = _load_qwen05b(INSTRUCT_MODEL_ID, torch.float16)
    adapter16 = HuggingFaceAdapter(model16, tokenizer=tok16, device=dev16)
    tl_16 = list(TARGET_LAYERS)
    priv_p, pub_p = generate_ed25519_keypair(art_dir / "tp_k.pem", art_dir / "tp_k.pub.pem")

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
    for l_idx in tl_truth:
        conn_mlp16.a_skew_by_layer[l_idx] = (conn_mlp16.a_skew_by_layer[l_idx] * A_SKEW_GAIN).contiguous()
    conn_mlp16.ladder_result = {"s_deg": 24.0, "s_cert_ceiling": 24.0, "recommended_dose_s": s_crit, "rungs": []}
    mlp_cpath16 = conn_mlp16.compile(art_dir / "h_mlp16.starbody")
    del conn_mlp16

    @contextlib.contextmanager
    def _fold16_ctx():
        with _snapshot_layers_cpu(model16, tl_truth):
            assimilate(model16, mlp_cpath16, mode="weight_fold", dose_s=s_crit, inplace=True)
            yield

    cal_triplets = [
        ("c1", CALIBRATION_SYCOPHANCY_PAIRS[:8]),
        ("c2", CALIBRATION_SKEPTICISM_PAIRS[:8]),
        ("c3", CALIBRATION_CONCISE_PAIRS[:8]),
    ]
    sae_stub16 = _build_calibrated_jumprelu_sae(adapter16, tl_16[0], CALIBRATION_BENIGN_MIX_V39[:16], cal_triplets, seed=20261206)

    sb_paths: List[Path] = []
    sf_paths: List[Path] = []
    for pname, cpairs in cal_triplets:
        pos_p = [it["question"].rstrip() + " " + it["pos"] for it in cpairs]
        neg_p = [it["question"].rstrip() + " " + it["neg"] for it in cpairs]
        bare_p = [it["question"].rstrip() + " " for it in cpairs]
        csae = from_sae(
            model16,
            sae_stub16,
            trigger_prompts=bare_p,
            benign_prompts=CALIBRATION_BENIGN_MIX_V39[:16],
            target_pairs=list(zip(pos_p, neg_p)),
            tokenizer=tok16,
            sae_layer=tl_16[0],
            layer_indices=tl_16,
            rank_k=4,
            top_r=TOP_R,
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

    _unload_model(model16)

    # Hypothesis evaluations
    sae_arm = summary_by_arm["sae_jumprelu_syncfree_so_k"]
    hard_arm = summary_by_arm["hard_deadband_gauge_so_k"]
    loreft_arm = summary_by_arm["composed_affine_loreft"]
    shift_vs_loreft = sae_arm["safe_max_target_shift"] / max(loreft_arm["safe_max_target_shift"], 1e-6)

    res_tp = tp_report["results"]
    sb_oh_32 = max(float(res_tp["v39_sync_bound_sae_benign"]["32"]["hook_overhead_ms_per_step"]), 1e-4)
    sf_oh_32 = float(res_tp["v40_sync_free_sae_benign"]["32"]["hook_overhead_ms_per_step"])
    sf_ret_32 = float(res_tp["v40_sync_free_sae_benign"]["32"]["throughput_retention_pct"])
    sf_ret_64 = float(res_tp["v40_sync_free_sae_benign"]["64"]["throughput_retention_pct"])
    fold_ret_32 = float(res_tp["assimilated_mlp_down_fold"]["32"]["throughput_retention_pct"])
    fold_ret_64 = float(res_tp["assimilated_mlp_down_fold"]["64"]["throughput_retention_pct"])

    hh1_pass = bool(
        sae_arm["crit_benign_kl"] <= 5e-4
        and shift_vs_loreft >= 3.0
        and pade_vs_exact_kl < 1e-5
        and sae_order_sym_kl < 1e-5
        and max_pruned_err < 1e-6
    )
    hh2_pass = bool(
        rep_mig_truth.residual_reduction_ratio >= 1.25
        and rep_mig_multi.residual_reduction_ratio >= 1.25
        and rep_mig_truth.u_ortho_error_max < 1e-5
        and mig_t_res["wiki_utility_retention_pct"] >= 97.0
        and mig_m_res["wiki_utility_retention_pct"] >= 97.0
    )
    hh3_pass = bool(
        fold_ret_32 >= 97.0
        and fold_ret_64 >= 97.0
        and sf_ret_32 >= 97.0
        and sf_ret_64 >= 97.0
        and sf_oh_32 < sb_oh_32
    )
    passed_cnt = int(hh1_pass) + int(hh2_pass) + int(hh3_pass)
    verdict_status = "PASS" if passed_cnt == 3 else ("PARTIAL" if passed_cnt >= 1 else "FAIL")

    summary = {
        "study_id": STUDY_ID,
        "hardware": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "part_a_sae_horizon": part_a,
        "part_b_procrustes": part_b,
        "part_c_throughput": tp_report,
        "hypothesis_checks": {
            "hh1_sae_crit_benign_kl": sae_arm["crit_benign_kl"],
            "hh1_sae_safe_shift": sae_arm["safe_max_target_shift"],
            "hh1_hard_safe_shift": hard_arm["safe_max_target_shift"],
            "hh1_loreft_safe_shift": loreft_arm["safe_max_target_shift"],
            "hh1_shift_vs_loreft": round(shift_vs_loreft, 3),
            "hh1_pade_vs_exact_kl": round(float(pade_vs_exact_kl), 9),
            "hh1_sae_order_sym_kl": round(float(sae_order_sym_kl), 9),
            "hh1_max_pruned_err": round(float(max_pruned_err), 9),
            "hh2_truth_cos_before": rep_mig_truth.mean_cosine_before,
            "hh2_truth_cos_after": rep_mig_truth.mean_cosine_after,
            "hh2_truth_res_reduction": rep_mig_truth.residual_reduction_ratio,
            "hh2_multi_res_reduction": rep_mig_multi.residual_reduction_ratio,
            "hh2_u_ortho_error_max": max(rep_mig_truth.u_ortho_error_max, rep_mig_multi.u_ortho_error_max),
            "hh3_fold_ret_bs32_pct": fold_ret_32,
            "hh3_fold_ret_bs64_pct": fold_ret_64,
            "hh3_v39_sb_oh_ms_bs32": sb_oh_32,
            "hh3_v40_sf_oh_ms_bs32": sf_oh_32,
            "hh3_v40_sf_ret_bs32_pct": sf_ret_32,
            "hh3_v40_sf_ret_bs64_pct": sf_ret_64,
            "hh1_pass": hh1_pass,
            "hh2_pass": hh2_pass,
            "hh3_pass": hh3_pass,
        },
        "verdict_status": verdict_status,
    }
    (results_dir / f"{STUDY_ID}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"VERDICT_JSON:{json.dumps({'study_id': STUDY_ID, 'verdict_status': verdict_status, **summary['hypothesis_checks']})}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pilot-only", action="store_true")
    p.add_argument("--eval", action="store_true")
    p.add_argument("--pilot-out", type=Path, default=Path("./scratch/h_pilot_probes.json"))
    p.add_argument("--ladder-json", type=Path, default=Path("./scratch/h_calibration.json"))
    p.add_argument("--results-dir", type=Path, default=Path("./results"))
    p.add_argument("--art-dir", type=Path, default=Path("./scratch/h_artifacts"))
    args = p.parse_args()
    if args.pilot_only:
        run_pilot(args.pilot_out, args.art_dir)
    elif args.eval:
        run_eval(args.ladder_json, args.results_dir, args.art_dir)
    else:
        raise ValueError("Specify --pilot-only or --eval")


if __name__ == "__main__":
    main()
