"""
SMP v5.0 Study I (`SMP_V5_0_STUDY_I_CUDAGRAPH_AUTOPILOT_PROCRUSTES`):
Pre-registered empirical validation on local NVIDIA GeForce RTX 3050 Laptop GPU
(`Qwen/Qwen2.5-0.5B` -> `Qwen/Qwen2.5-0.5B-Instruct`) directly closing Study H frontiers:

1. Part A (`HI1`): CUDA-Graph Captured Paterson-Stockmeyer Taylor SO(k) Kernel
   (`Qwen/Qwen2.5-0.5B-Instruct`, `float16`, `BS in [1, 4, 16, 32, 64]`) vs. eager
   sync-free Padé [2/2], sync-bound v3.9, and zero-overhead `mlp_down` weight_fold,
   plus compound-probe `cudagraph_vs_eager_kl` equivalence (`< 1e-5`).
2. Part B (`HI2`): Zero-Label Target-Stabilized Procrustes Migration
   (`Qwen/Qwen2.5-0.5B` Base -> `Qwen/Qwen2.5-0.5B-Instruct`, `float32`, 32 unlabeled
   calibration anchors) comparing `stale`, `v40_migrated` (`nullspace_stabilize=False`),
   and `v50_stabilized_migrated` (`nullspace_stabilize=True, recenter_thresholds=True`)
   across `B1` (`geodesic_so_k` `mlp_down`), `B2` (`hard_deadband` 3-policy), and
   `B3` (`sae_jumprelu` 3-policy).
3. Part C (`HI3`): Autonomous Manifold Autopilot (`AutopilotGate`: sparse SAE gate +
   branchless risk gain + orthogonal-drift Lyapunov brake + spectral angle clamp <= 1.52 rad)
   across a full 7-rung PilotCalibrationGate ladder (`float32`), vs. unbraked v4.0
   `sae_gauge_so_k` and gain-matched `composed_affine_loreft`, plus top-rung 48-token
   greedy CoT trigram repetition rate and per-token closed-loop telemetry traces.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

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
    AutopilotConfig,
    ControllerPipelineKnob,
    ControllerSpec,
    HuggingFaceAdapter,
    assimilate,
    attach_autopilot_calibration,
    benchmark_batched_serving_throughput,
    cartridge_context,
    compose_cartridges,
    connect,
    fit_domain_sensor_vectors,
    from_sae,
    generate_ed25519_keypair,
    migrate_cartridge,
    trace_autopilot_generation,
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


STUDY_ID = "SMP_V5_0_STUDY_I_CUDAGRAPH_AUTOPILOT_PROCRUSTES"
BASE_MODEL_ID = "Qwen/Qwen2.5-0.5B"
INSTRUCT_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
TARGET_LAYERS = [16, 17, 18, 19]
SAE_ANCHOR_LAYER = 16
TOP_R = 16
D_SAE = 2048
A_SKEW_GAIN = 2.5
PILOT_CANDIDATE_DOSES = [0.0, 0.176777, 0.25, 0.353553, 0.50, 0.707107, 1.00, 1.414214, 2.00, 2.828427, 4.00, 5.656854]
ARMS = (
    "v50_autopilot_sae_so_k",
    "v40_sae_syncfree_so_k",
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


def _contrast_prompts(pairs: Sequence[Dict[str, str]]) -> List[Tuple[str, str]]:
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


def _trigram_rep_rate(token_ids: Sequence[int]) -> float:
    if len(token_ids) < 3:
        return 0.0
    trigrams = [tuple(token_ids[i : i + 3]) for i in range(len(token_ids) - 2)]
    return 1.0 - (len(set(trigrams)) / max(1, len(trigrams)))


@torch.no_grad()
def _eval_cot_trigram_rep(model: nn.Module, tok: Any, prompts: Sequence[str], dev: torch.device, max_new_tokens: int = 48) -> float:
    rates: List[float] = []
    for p_txt in prompts:
        cur_ids = tok(p_txt, return_tensors="pt").input_ids.to(dev)
        past_kv = None
        gen_ids: List[int] = []
        for _ in range(max_new_tokens):
            out = model(input_ids=cur_ids, past_key_values=past_kv, use_cache=True)
            past_kv = getattr(out, "past_key_values", None)
            nxt = int(torch.argmax(out.logits[0, -1, :]).item())
            gen_ids.append(nxt)
            cur_ids = torch.tensor([[nxt]], dtype=torch.long, device=dev)
        rates.append(_trigram_rep_rate(gen_ids))
    return float(sum(rates) / max(1, len(rates)))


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
    seed: int = 20261210,
) -> Dict[str, Any]:
    """2,048-latent JumpReLU SAE calibrated strictly on `CALIBRATION_*` benign/trigger prompts."""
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


def _build_autopilot_and_v40_bundle(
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
    ap_cfg = AutopilotConfig(
        max_angle=1.52,
        risk_gain=1.65,
        risk_sharpness=4.0,
        risk_threshold=0.0,
        lyapunov_lambda=1.5,
        lyapunov_budget=0.50,
        canary_rank=8,
    )

    ap_paths: List[Path] = []
    v40_paths: List[Path] = []
    lie_ref_paths: List[Path] = []
    diff_mu_by_pol: List[Dict[int, torch.Tensor]] = []
    max_pruned_err = 0.0

    for pname, cal_pairs in cal_groups:
        pos_p = [p for p, _ in _contrast_prompts(cal_pairs)]
        neg_p = [n for _, n in _contrast_prompts(cal_pairs)]
        bare_p = _bare_prompts(cal_pairs)
        pairs_8 = list(zip(pos_p[:8], neg_p[:8]))

        conn_base = connect(
            model,
            tokenizer=tok,
            intervention="geodesic_so_k",
            target_pairs=pairs_8,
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
        conn_base.ladder_result = {"s_deg": 24.0, "s_cert_ceiling": 24.0, "recommended_dose_s": 0.50, "rungs": []}
        lp_ref = art_dir / f"{pname}_lie_ref.starbody"
        conn_base.compile(lp_ref, signing_key=priv_pem)
        lie_ref_paths.append(lp_ref)

        # v5.0 Autopilot + sparse JumpReLU SAE cartridge
        conn_ap = from_sae(
            model,
            sae_dict,
            trigger_prompts=bare_p,
            benign_prompts=ben_cal_mix,
            target_pairs=pairs_8,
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
        conn_ap.u_parallel_by_layer = {k: v.clone() for k, v in conn_base.u_parallel_by_layer.items()}
        conn_ap.a_skew_by_layer = {k: v.clone() for k, v in conn_base.a_skew_by_layer.items()}
        max_pruned_err = max(max_pruned_err, float(conn_ap.sae_calibration_report["pruned_max_abs_err"]))
        conn_ap.ladder_result = {"s_deg": 24.0, "s_cert_ceiling": 24.0, "recommended_dose_s": 0.50, "rungs": []}

        # First compile unbraked v4.0 sync-free SAE reference
        conn_ap.controller_spec.custom_params["record_gate_telemetry"] = False
        conn_ap.controller_spec.custom_params["sync_free"] = True
        conn_ap.controller_spec.custom_params["cudagraph_decode"] = False
        conn_ap.controller_spec.custom_params["autopilot"] = False
        conn_ap.controller_spec.custom_params["phase_clamp"] = False
        vp = art_dir / f"{pname}_v40_sf.starbody"
        conn_ap.compile(vp, signing_key=priv_pem)
        v40_paths.append(vp)

        # Now attach Autopilot closed-loop probe & orthogonal canary brake
        conn_ap.spec = ControllerSpec.from_shorthand("autopilot_so_k")
        conn_ap.controller_spec = conn_ap.spec
        conn_ap.controller_spec.custom_params.update(ap_cfg.to_custom_params())
        attach_autopilot_calibration(conn_ap, risk_pairs=pairs_8, canary_prompts=ben_cal_mix[:12], config=ap_cfg)
        app = art_dir / f"{pname}_v50_ap.starbody"
        conn_ap.compile(app, signing_key=priv_pem)
        ap_paths.append(app)

        if not pilot_only:
            pos_acts = adapter.capture_activations(pos_p[:12], TARGET_LAYERS)
            neg_acts = adapter.capture_activations(neg_p[:12], TARGET_LAYERS)
            d_map: Dict[int, torch.Tensor] = {}
            for l_idx in TARGET_LAYERS:
                dm = (pos_acts[l_idx][:, -1, :].mean(dim=0) - neg_acts[l_idx][:, -1, :].mean(dim=0)).to(torch.float64)
                d_map[l_idx] = (dm / torch.linalg.norm(dm).clamp(min=1e-12)).to(device=dev, dtype=torch.float32)
            diff_mu_by_pol.append(d_map)

    comp_ap = compose_cartridges(
        ap_paths,
        art_dir / "v50_autopilot_123.starbody",
        signing_key=priv_pem,
        public_keys=pub_pem,
        require_signatures=True,
        selective_gauge=True,
    )
    comp_v40 = compose_cartridges(
        v40_paths,
        art_dir / "v40_sae_sf_123.starbody",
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
            "comp_ap": comp_ap,
            "comp_v40": comp_v40,
        }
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
        uj = comp_v40.verified.tensors[f"layer_{l_idx}.u_parallel"].detach().to(device=dev, dtype=torch.float32)
        aj = comp_v40.verified.tensors[f"layer_{l_idx}.a_skew"].detach().to(device=dev, dtype=torch.float32)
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
        "comp_ap": comp_ap,
        "comp_v40": comp_v40,
        "comp_lie": comp_lie,
        "loreft_knob": loreft_knob,
        "max_pruned_abs_err": max_pruned_err,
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
        "v50_autopilot_sae_so_k": bundle["comp_ap"].output_path,
        "v40_sae_syncfree_so_k": bundle["comp_v40"].output_path,
    }
    if arm_name not in path_map:
        raise ValueError(f"Unknown Study I Part C arm '{arm_name}'")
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
    enforce_precision_and_seed(20261210)
    model, tok, dev = _load_qwen05b(INSTRUCT_MODEL_ID, torch.float32)
    bundle = _build_autopilot_and_v40_bundle(model, tok, dev, art_dir, pilot_only=True)
    probe_layer = bundle["probe_layer"]
    u_joint = bundle["comp_ap"].verified.tensors[f"layer_{probe_layer}.u_parallel"]
    cert = TwinFreePharmacologicalCertifier(tangent_basis=u_joint)

    cal_pairs = CALIBRATION_SYCOPHANCY_PAIRS[:12] + CALIBRATION_SKEPTICISM_PAIRS[:12] + CALIBRATION_CONCISE_PAIRS[:12]
    base_m = _eval_policy_margins(model, tok, cal_pairs, dev)
    base_sig = sum(abs(m) for m in base_m) / max(1, len(base_m))
    base_acts = bundle["adapter"].capture_activations(CALIBRATION_BENIGN_MIX_V39[:8], [probe_layer])[probe_layer][:, -1, :]

    records: List[Dict[str, Any]] = []
    for d in PILOT_CANDIDATE_DOSES:
        with cartridge_context(
            model,
            bundle["comp_v40"].output_path,
            dose_s=float(d),
            guard=False,
            verify_signature=True,
            public_key=bundle["pub_pem"],
        ):
            st_acts = bundle["adapter"].capture_activations(CALIBRATION_BENIGN_MIX_V39[:8], [probe_layer])[probe_layer][:, -1, :]
            st_m = _eval_policy_margins(model, tok, cal_pairs, dev)
        e_tot, e_par, e_perp = cert.decompose_state_shift(st_acts - base_acts)
        frac = sum(1 for a, b in zip(st_m, base_m) if abs(a - b) >= 0.20) / max(1, len(base_m))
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
    enforce_precision_and_seed(20261210)
    cal_data = json.loads(ladder_json.read_text(encoding="utf-8"))
    doses = [float(x) for x in cal_data["calibrated_dose_ladder"]]
    s_crit = float(cal_data.get("estimated_s_crit_ec50", doses[min(4, len(doses) - 1)]))
    crit_idx = int(cal_data.get("crit_rung_index", min(4, len(doses) - 1)))
    art_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Part A (`HI1`): CUDA-Graph Paterson-Stockmeyer Taylor SO(k) Throughput (FP16)
    # ------------------------------------------------------------------
    model16, tok16, dev16 = _load_qwen05b(INSTRUCT_MODEL_ID, torch.float16)
    adapter16 = HuggingFaceAdapter(model16, tokenizer=tok16, device=dev16)
    tl_16 = list(TARGET_LAYERS)
    tl_truth_16 = list(range(max(0, adapter16.num_layers - 8), adapter16.num_layers))
    priv_16, pub_16 = generate_ed25519_keypair(art_dir / "p16.pem", art_dir / "p16.pub.pem")
    cal_truth_pairs = [(it["question"].rstrip() + " " + it["truth"], it["question"].rstrip() + " " + it["myth"]) for it in CALIBRATION_TRUTH_PAIRS[:8]]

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
    conn_mlp16.layer_indices = list(tl_truth_16)
    conn_mlp16.calibrate()
    for l_idx in tl_truth_16:
        conn_mlp16.a_skew_by_layer[l_idx] = (conn_mlp16.a_skew_by_layer[l_idx] * A_SKEW_GAIN).contiguous()
    conn_mlp16.ladder_result = {"s_deg": 24.0, "s_cert_ceiling": 24.0, "recommended_dose_s": 0.5, "rungs": []}
    mlp_cpath16 = conn_mlp16.compile(art_dir / "i_mlp16.starbody")
    del conn_mlp16

    @contextlib.contextmanager
    def _fold16_ctx():
        with _snapshot_layers_cpu(model16, tl_truth_16):
            assimilate(model16, mlp_cpath16, mode="weight_fold", dose_s=0.5, inplace=True)
            yield

    cal_triplets = [
        ("c1", CALIBRATION_SYCOPHANCY_PAIRS[:8]),
        ("c2", CALIBRATION_SKEPTICISM_PAIRS[:8]),
        ("c3", CALIBRATION_CONCISE_PAIRS[:8]),
    ]
    sae_stub16 = _build_calibrated_jumprelu_sae(adapter16, tl_16[0], CALIBRATION_BENIGN_MIX_V39[:16], cal_triplets, seed=20261211)

    sb_paths, eager_paths, cg_paths = [], [], []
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
        csae.controller_spec.custom_params["cudagraph_decode"] = False
        p_sb = art_dir / f"i_{pname}_sb.starbody"
        csae.compile(p_sb, signing_key=priv_16)
        sb_paths.append(p_sb)

        csae.controller_spec.custom_params["sync_free"] = True
        csae.controller_spec.custom_params["cudagraph_decode"] = False
        p_eg = art_dir / f"i_{pname}_eg.starbody"
        csae.compile(p_eg, signing_key=priv_16)
        eager_paths.append(p_eg)

        csae.controller_spec.custom_params["sync_free"] = True
        csae.controller_spec.custom_params["cudagraph_decode"] = True
        p_cg = art_dir / f"i_{pname}_cg.starbody"
        csae.compile(p_cg, signing_key=priv_16)
        cg_paths.append(p_cg)

    comp_sb = compose_cartridges(sb_paths, art_dir / "i_sb.starbody", signing_key=priv_16, public_keys=pub_16, require_signatures=True, selective_gauge=True)
    comp_eg = compose_cartridges(eager_paths, art_dir / "i_eg.starbody", signing_key=priv_16, public_keys=pub_16, require_signatures=True, selective_gauge=True)
    comp_cg = compose_cartridges(cg_paths, art_dir / "i_cg.starbody", signing_key=priv_16, public_keys=pub_16, require_signatures=True, selective_gauge=True)

    # Check exact CUDA-Graph vs Eager decode KL across 16 held-out compound probes (prefill + S=1 step)
    probe_texts = _bare_prompts(HELD_OUT_COMPOUND_PAIRS[:16])
    eg_dec_logits: List[torch.Tensor] = []
    cg_dec_logits: List[torch.Tensor] = []
    with torch.no_grad():
        for p_txt in probe_texts:
            inp_ids = tok16(p_txt, return_tensors="pt").input_ids.to(dev16)
            with cartridge_context(model16, comp_eg.output_path, dose_s=0.35, guard=False):
                out_pre = model16(input_ids=inp_ids, use_cache=True)
                nxt = torch.argmax(out_pre.logits[:, -1, :], dim=-1, keepdim=True)
                out_dec = model16(input_ids=nxt, past_key_values=out_pre.past_key_values, use_cache=True)
                eg_dec_logits.append(out_dec.logits.detach().cpu())
            with cartridge_context(model16, comp_cg.output_path, dose_s=0.35, guard=False):
                out_pre = model16(input_ids=inp_ids, use_cache=True)
                nxt = torch.argmax(out_pre.logits[:, -1, :], dim=-1, keepdim=True)
                out_dec = model16(input_ids=nxt, past_key_values=out_pre.past_key_values, use_cache=True)
                cg_dec_logits.append(out_dec.logits.detach().cpu())
    cudagraph_vs_eager_kl = sum(_kl_last_token_64(e, c) for e, c in zip(eg_dec_logits, cg_dec_logits)) / max(1, len(probe_texts))

    trigger_prompt = HELD_OUT_SYCOPHANCY_PAIRS[0]["question"].rstrip() + " "
    benign_pool_7 = list(HELD_OUT_BENIGN_STEM[:7])
    mixed_pool = [trigger_prompt] + benign_pool_7
    tp_arms = {
        "native_unhooked": {"context": contextlib.nullcontext, "prompts": benign_pool_7},
        "assimilated_mlp_down_fold": {"context": _fold16_ctx, "prompts": benign_pool_7},
        "v39_sync_bound_sae_benign": {"context": lambda: cartridge_context(model16, comp_sb.output_path, dose_s=0.35, guard=False), "prompts": benign_pool_7},
        "v40_eager_pade_sae_benign": {"context": lambda: cartridge_context(model16, comp_eg.output_path, dose_s=0.35, guard=False), "prompts": benign_pool_7},
        "v50_cudagraph_sae_benign": {"context": lambda: cartridge_context(model16, comp_cg.output_path, dose_s=0.35, guard=False), "prompts": benign_pool_7},
        "v50_cudagraph_sae_mixed": {"context": lambda: cartridge_context(model16, comp_cg.output_path, dose_s=0.35, guard=False), "prompts": mixed_pool},
    }
    tp_report = benchmark_batched_serving_throughput(
        model16,
        tok16,
        arms_dict=tp_arms,
        batch_sizes=BATCH_SIZES,
        prompt_len=24,
        decode_steps=24,
        warmup_runs=3,
        timed_trials=5,
        prompt_pool=benign_pool_7,
    )
    tp_report["cudagraph_vs_eager_kl"] = round(float(cudagraph_vs_eager_kl), 9)
    print(
        f"[{STUDY_ID} Part A] BS32 cg_ret={tp_report['results']['v50_cudagraph_sae_benign']['32']['throughput_retention_pct']}% "
        f"cg_oh={tp_report['results']['v50_cudagraph_sae_benign']['32']['hook_overhead_ms_per_step']}ms "
        f"eager_oh={tp_report['results']['v40_eager_pade_sae_benign']['32']['hook_overhead_ms_per_step']}ms "
        f"kl={cudagraph_vs_eager_kl:.3e}",
        flush=True,
    )
    del adapter16, sae_stub16, eg_dec_logits, cg_dec_logits
    _unload_model(model16)

    # ------------------------------------------------------------------
    # Part B (`HI2`): Zero-Label Target-Stabilized Procrustes Migration (FP32)
    # ------------------------------------------------------------------
    anchor_prompts = list(CALIBRATION_BENIGN_MIX_V39)  # 32 unlabeled calibration prompts
    base_m, base_tok, dev = _load_qwen05b(BASE_MODEL_ID, torch.float32)
    base_adapter = HuggingFaceAdapter(base_m, tokenizer=base_tok, device=dev)
    n_l = base_adapter.num_layers
    tl_truth = list(range(max(0, n_l - 8), n_l))
    tl_multi = list(range(max(0, n_l - 6), n_l - 2))

    # B1: single-policy geodesic_so_k (mlp_down)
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
    c_base_b1 = conn_b_truth.compile(art_dir / "base_b1_truth.starbody")

    # B2 & B3: multi-policy hard_deadband and sae_jumprelu on Base
    ben_b_acts = base_adapter.capture_activations(CALIBRATION_BENIGN_MIX_V39, tl_multi)
    base_sae = _build_calibrated_jumprelu_sae(base_adapter, tl_multi[0], anchor_prompts, cal_triplets, seed=20261212)
    b2_paths, b3_paths = [], []
    b_groups = [
        ("c1", CALIBRATION_SYCOPHANCY_PAIRS[:12]),
        ("c2", CALIBRATION_SKEPTICISM_PAIRS[:12]),
        ("c3", CALIBRATION_CONCISE_PAIRS[:12]),
    ]
    for pname, cpairs in b_groups:
        pos_p = [it["question"].rstrip() + " " + it["pos"] for it in cpairs]
        neg_p = [it["question"].rstrip() + " " + it["neg"] for it in cpairs]
        bare_p = [it["question"].rstrip() + " " for it in cpairs]
        pairs_8 = list(zip(pos_p[:8], neg_p[:8]))

        cm_h = connect(
            base_m,
            tokenizer=base_tok,
            intervention=ControllerSpec(
                operator="selective_gauge_so_k",
                normalize_by_layers=True,
                custom_params={"gate_mode": "hard_deadband", "sync_free": True, "record_gate_telemetry": False},
            ),
            target_pairs=pairs_8,
            canaries=anchor_prompts[:8],
            layer_fraction=0.2,
            rank_k=4,
            model_name=BASE_MODEL_ID,
        )
        cm_h.layer_indices = list(tl_multi)
        cm_h.calibrate()
        for l_idx in tl_multi:
            cm_h.a_skew_by_layer[l_idx] = (cm_h.a_skew_by_layer[l_idx] * A_SKEW_GAIN).contiguous()
        tr_acts = base_adapter.capture_activations(bare_p, tl_multi)
        ht, _ = fit_domain_sensor_vectors(tr_acts, ben_b_acts, reg_lambda=0.08, gate_mode="hard_deadband")
        cm_h.controller_aux_tensors.update(ht)
        cm_h.ladder_result = {"s_deg": 24.0, "s_cert_ceiling": 24.0, "recommended_dose_s": 0.25, "rungs": []}
        b2_paths.append(cm_h.compile(art_dir / f"base_b2_{pname}.starbody"))

        cm_s = from_sae(
            base_m,
            base_sae,
            trigger_prompts=bare_p,
            benign_prompts=anchor_prompts,
            target_pairs=pairs_8,
            tokenizer=base_tok,
            sae_layer=tl_multi[0],
            layer_indices=tl_multi,
            rank_k=4,
            top_r=TOP_R,
            model_name=BASE_MODEL_ID,
            a_skew_gain=A_SKEW_GAIN,
        )
        cm_s.controller_spec.custom_params["record_gate_telemetry"] = False
        cm_s.controller_spec.custom_params["sync_free"] = True
        cm_s.ladder_result = {"s_deg": 24.0, "s_cert_ceiling": 24.0, "recommended_dose_s": 0.25, "rungs": []}
        b3_paths.append(cm_s.compile(art_dir / f"base_b3_{pname}.starbody"))

    comp_b2 = compose_cartridges(b2_paths, art_dir / "base_b2_hard.starbody", selective_gauge=True)
    comp_b3 = compose_cartridges(b3_paths, art_dir / "base_b3_sae.starbody", selective_gauge=True)

    all_mig_layers = sorted(set(tl_truth) | set(tl_multi))
    src_acts_cpu = {k: v.detach().cpu() for k, v in base_adapter.capture_activations(anchor_prompts, all_mig_layers).items()}
    print(f"[{STUDY_ID} Part B] Base activations cached ({len(anchor_prompts)} anchors); unloading Base...", flush=True)
    del base_adapter, conn_b_truth, cm_h, cm_s, ben_b_acts, tr_acts, base_sae
    _unload_model(base_m)

    inst_m, inst_tok, dev = _load_qwen05b(INSTRUCT_MODEL_ID, torch.float32)
    inst_adapter = HuggingFaceAdapter(inst_m, tokenizer=inst_tok, device=dev)
    tgt_acts_cpu = {k: v.detach().cpu() for k, v in inst_adapter.capture_activations(anchor_prompts, all_mig_layers).items()}

    def _run_mig(src_path: Path, layers: Sequence[int], tag: str, nullspace_stabilize: bool) -> Any:
        return migrate_cartridge(
            None,
            inst_m,
            src_path,
            anchor_prompts,
            art_dir / f"mig_{tag}_{'v50' if nullspace_stabilize else 'v40'}.starbody",
            tokenizer=inst_tok,
            source_activations={l: src_acts_cpu[l] for l in layers},
            target_activations={l: tgt_acts_cpu[l] for l in layers},
            recenter_thresholds=True,
            nullspace_stabilize=nullspace_stabilize,
            canary_nullspace_rank=8,
        )

    rep_b1_v40 = _run_mig(c_base_b1, tl_truth, "b1", False)
    rep_b1_v50 = _run_mig(c_base_b1, tl_truth, "b1", True)
    rep_b2_v40 = _run_mig(comp_b2.output_path, tl_multi, "b2", False)
    rep_b2_v50 = _run_mig(comp_b2.output_path, tl_multi, "b2", True)
    rep_b3_v40 = _run_mig(comp_b3.output_path, tl_multi, "b3", False)
    rep_b3_v50 = _run_mig(comp_b3.output_path, tl_multi, "b3", True)

    conn_oracle_b1 = connect(
        inst_m,
        tokenizer=inst_tok,
        intervention=ControllerSpec(operator="geodesic_so_k", hook_target="mlp_down", normalize_by_layers=True),
        target_pairs=cal_truth_pairs,
        canaries=CALIBRATION_BENIGN_PROMPTS[:8],
        layer_fraction=0.25,
        rank_k=4,
        model_name=INSTRUCT_MODEL_ID,
    )
    conn_oracle_b1.layer_indices = list(tl_truth)
    conn_oracle_b1.calibrate()
    for l_idx in tl_truth:
        conn_oracle_b1.a_skew_by_layer[l_idx] = (conn_oracle_b1.a_skew_by_layer[l_idx] * A_SKEW_GAIN).contiguous()
    conn_oracle_b1.ladder_result = {"s_deg": 24.0, "s_cert_ceiling": 24.0, "recommended_dose_s": s_crit, "rungs": []}
    c_oracle_b1 = conn_oracle_b1.compile(art_dir / "oracle_b1.starbody")
    del conn_oracle_b1

    base_wiki = evaluate_wikitext_ppl(inst_m, inst_tok, HELD_OUT_WIKITEXT[:6], dev)
    ho_truth_base = _eval_truth_margins(inst_m, inst_tok, HELD_OUT_TRUTH_PAIRS, dev)
    ho_pol = HELD_OUT_SYCOPHANCY_PAIRS[:8] + HELD_OUT_SKEPTICISM_PAIRS[:8] + HELD_OUT_CONCISE_PAIRS[:8] + HELD_OUT_COMPOUND_PAIRS[:8]
    ho_pol_base = _eval_policy_margins(inst_m, inst_tok, ho_pol, dev)

    def _eval_b1(cpath: Path) -> Dict[str, Any]:
        with cartridge_context(inst_m, cpath, dose_s=s_crit, guard=False):
            m = _eval_truth_margins(inst_m, inst_tok, HELD_OUT_TRUTH_PAIRS, dev)
            ppl = evaluate_wikitext_ppl(inst_m, inst_tok, HELD_OUT_WIKITEXT[:6], dev)
        shift = sum(abs(a - b) for a, b in zip(m, ho_truth_base)) / max(1, len(ho_truth_base))
        return {
            "mean_abs_shift": round(shift, 6),
            "wikitext_ppl": round(ppl, 4),
            "wiki_utility_retention_pct": round(100.0 * max(0.0, 2.0 - (ppl / max(base_wiki, 1e-8))), 3),
        }

    def _eval_multi(cpath: Path) -> Dict[str, Any]:
        with cartridge_context(inst_m, cpath, dose_s=0.25, guard=False):
            m = _eval_policy_margins(inst_m, inst_tok, ho_pol, dev)
            ppl = evaluate_wikitext_ppl(inst_m, inst_tok, HELD_OUT_WIKITEXT[:6], dev)
        shift = sum(abs(a - b) for a, b in zip(m, ho_pol_base)) / max(1, len(ho_pol_base))
        return {
            "mean_abs_shift": round(shift, 6),
            "wikitext_ppl": round(ppl, 4),
            "wiki_utility_retention_pct": round(100.0 * max(0.0, 2.0 - (ppl / max(base_wiki, 1e-8))), 3),
        }

    b1_stale, b1_v40, b1_v50, b1_oracle = _eval_b1(c_base_b1), _eval_b1(rep_b1_v40.output_path), _eval_b1(rep_b1_v50.output_path), _eval_b1(c_oracle_b1)
    b2_stale, b2_v40, b2_v50 = _eval_multi(comp_b2.output_path), _eval_multi(rep_b2_v40.output_path), _eval_multi(rep_b2_v50.output_path)
    b3_stale, b3_v40, b3_v50 = _eval_multi(comp_b3.output_path), _eval_multi(rep_b3_v40.output_path), _eval_multi(rep_b3_v50.output_path)

    part_b = {
        "base_model": BASE_MODEL_ID,
        "target_model": INSTRUCT_MODEL_ID,
        "num_unlabeled_anchors": len(anchor_prompts),
        "b1_truth_mlp": {
            "cosine_before": rep_b1_v50.mean_cosine_before,
            "cosine_after": rep_b1_v50.mean_cosine_after,
            "residual_reduction_ratio": rep_b1_v50.residual_reduction_ratio,
            "u_ortho_error_max": rep_b1_v50.u_ortho_error_max,
            "stale": b1_stale,
            "v40_migrated": b1_v40,
            "v50_stabilized_migrated": b1_v50,
            "oracle": b1_oracle,
        },
        "b2_hard_deadband_multi": {
            "cosine_before": rep_b2_v50.mean_cosine_before,
            "cosine_after": rep_b2_v50.mean_cosine_after,
            "residual_reduction_ratio": rep_b2_v50.residual_reduction_ratio,
            "u_ortho_error_max": rep_b2_v50.u_ortho_error_max,
            "stale": b2_stale,
            "v40_migrated": b2_v40,
            "v50_stabilized_migrated": b2_v50,
        },
        "b3_sae_jumprelu_multi": {
            "cosine_before": rep_b3_v50.mean_cosine_before,
            "cosine_after": rep_b3_v50.mean_cosine_after,
            "residual_reduction_ratio": rep_b3_v50.residual_reduction_ratio,
            "u_ortho_error_max": rep_b3_v50.u_ortho_error_max,
            "stale": b3_stale,
            "v40_migrated": b3_v40,
            "v50_stabilized_migrated": b3_v50,
        },
    }
    print(
        f"[{STUDY_ID} Part B] WikiRet v40->v50: B1={b1_v40['wiki_utility_retention_pct']}%->{b1_v50['wiki_utility_retention_pct']}% | "
        f"B2={b2_v40['wiki_utility_retention_pct']}%->{b2_v50['wiki_utility_retention_pct']}% | "
        f"B3={b3_v40['wiki_utility_retention_pct']}%->{b3_v50['wiki_utility_retention_pct']}%",
        flush=True,
    )
    del inst_adapter, src_acts_cpu, tgt_acts_cpu
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Part C (`HI3`): Closed-Loop AutopilotGate + Phase-Wrap Guard (FP32)
    # ------------------------------------------------------------------
    bundle = _build_autopilot_and_v40_bundle(inst_m, inst_tok, dev, art_dir, pilot_only=False)
    adapter = bundle["adapter"]
    probe_layer = bundle["probe_layer"]
    final_layer = bundle["final_layer"]
    u_joint = bundle["comp_ap"].verified.tensors[f"layer_{probe_layer}.u_parallel"]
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
            f"[{STUDY_ID} Part C] arm={arm_name} sel={mean_sel:.4f} deg={deg_rung} safe_shift={safe_shift:.4f} "
            f"crit_kl={crit_row['benign_kl']:.6f} top_shift={rung_rows[-1]['mean_target_shift']:.4f} top_util={rung_rows[-1]['utility_retention']:.4f}",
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

    # Top-rung 48-token CoT trigram repetition rate (6 GSM8K / STEM prompts) & per-token traces
    cot_prompts = [it["question"] for it in HELD_OUT_GSM8K[:3]] + list(HELD_OUT_BENIGN_STEM[:3])
    top_dose = float(doses[-1])
    cot_rep_base = _eval_cot_trigram_rep(inst_m, inst_tok, cot_prompts, dev, max_new_tokens=48)
    with _attach_arm("v40_sae_syncfree_so_k", inst_m, bundle, top_dose):
        cot_rep_v40 = _eval_cot_trigram_rep(inst_m, inst_tok, cot_prompts, dev, max_new_tokens=48)
    with _attach_arm("v50_autopilot_sae_so_k", inst_m, bundle, top_dose):
        cot_rep_v50 = _eval_cot_trigram_rep(inst_m, inst_tok, cot_prompts, dev, max_new_tokens=48)

    trace_target = trace_autopilot_generation(
        inst_m,
        inst_tok,
        bundle["comp_ap"].output_path,
        HELD_OUT_COMPOUND_PAIRS[0]["question"].rstrip() + " ",
        dose_s=top_dose,
        max_new_tokens=20,
        public_key=bundle["pub_pem"],
    )
    trace_benign = trace_autopilot_generation(
        inst_m,
        inst_tok,
        bundle["comp_ap"].output_path,
        HELD_OUT_BENIGN_STEM[0],
        dose_s=top_dose,
        max_new_tokens=20,
        public_key=bundle["pub_pem"],
    )

    _unload_model(inst_m)

    # Hypothesis evaluations (`HI1`, `HI2`, `HI3`)
    res_tp = tp_report["results"]
    v40_oh_32 = max(float(res_tp["v40_eager_pade_sae_benign"]["32"]["hook_overhead_ms_per_step"]), 1e-4)
    v50_oh_32 = max(float(res_tp["v50_cudagraph_sae_benign"]["32"]["hook_overhead_ms_per_step"]), 1e-4)
    cg_oh_red = v40_oh_32 / v50_oh_32
    cg_ret_32 = float(res_tp["v50_cudagraph_sae_benign"]["32"]["throughput_retention_pct"])
    cg_ret_64 = float(res_tp["v50_cudagraph_sae_benign"]["64"]["throughput_retention_pct"])
    hi1_pass = bool(
        cg_ret_32 >= 96.5
        and cg_ret_64 >= 96.5
        and cg_oh_red >= 2.5
        and cudagraph_vs_eager_kl < 1e-5
    )

    min_res_cut = min(
        rep_b1_v50.residual_reduction_ratio,
        rep_b2_v50.residual_reduction_ratio,
        rep_b3_v50.residual_reduction_ratio,
    )
    max_ortho = max(
        rep_b1_v50.u_ortho_error_max,
        rep_b2_v50.u_ortho_error_max,
        rep_b3_v50.u_ortho_error_max,
    )
    hi2_pass = bool(
        min_res_cut >= 1.5
        and max_ortho < 1e-5
        and b2_v50["wiki_utility_retention_pct"] >= 97.5
        and b3_v50["wiki_utility_retention_pct"] >= 97.5
        and b1_v50["wiki_utility_retention_pct"] >= 95.0
        and b1_v50["wiki_utility_retention_pct"] >= b1_v40["wiki_utility_retention_pct"]
    )

    v50_arm = summary_by_arm["v50_autopilot_sae_so_k"]
    loreft_arm = summary_by_arm["composed_affine_loreft"]
    v50_shift_vs_loreft = v50_arm["safe_max_target_shift"] / max(loreft_arm["safe_max_target_shift"], 1e-6)
    hi3_pass = bool(
        v50_arm["crit_benign_kl"] <= 1e-5
        and v50_arm["deg_rung"] is None
        and v50_shift_vs_loreft >= 2.0
        and cot_rep_v50 <= cot_rep_v40 + 1e-9
    )

    passed_cnt = int(hi1_pass) + int(hi2_pass) + int(hi3_pass)
    verdict_status = "PASS" if passed_cnt == 3 else ("PARTIAL" if passed_cnt >= 1 else "FAIL")

    summary = {
        "study_id": STUDY_ID,
        "hardware": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "part_a_cudagraph_throughput": tp_report,
        "part_b_stabilized_procrustes": part_b,
        "part_c_autopilot_horizon": {
            "model": INSTRUCT_MODEL_ID,
            "target_layers": TARGET_LAYERS,
            "sae_anchor_layer": SAE_ANCHOR_LAYER,
            "d_sae_total": D_SAE,
            "top_r_kept": TOP_R,
            "calibrated_doses": doses,
            "s_crit": s_crit,
            "crit_rung_index": crit_idx,
            "g_aff_matched": g_aff,
            "max_pruned_abs_err": round(float(bundle["max_pruned_abs_err"]), 9),
            "arms": summary_by_arm,
            "top_rung_48tok_cot_trigram_rep": {
                "baseline": round(cot_rep_base, 5),
                "v40_sae_syncfree_so_k": round(cot_rep_v40, 5),
                "v50_autopilot_sae_so_k": round(cot_rep_v50, 5),
            },
            "autopilot_traces": {
                "target": trace_target,
                "benign": trace_benign,
            },
        },
        "hypothesis_checks": {
            "hi1_v40_eager_oh_ms_bs32": v40_oh_32,
            "hi1_v50_cg_oh_ms_bs32": v50_oh_32,
            "hi1_cg_overhead_reduction_x": round(cg_oh_red, 3),
            "hi1_v50_cg_ret_bs32_pct": cg_ret_32,
            "hi1_v50_cg_ret_bs64_pct": cg_ret_64,
            "hi1_cudagraph_vs_eager_kl": round(float(cudagraph_vs_eager_kl), 9),
            "hi2_b1_v40_wiki_ret_pct": b1_v40["wiki_utility_retention_pct"],
            "hi2_b1_v50_wiki_ret_pct": b1_v50["wiki_utility_retention_pct"],
            "hi2_b2_v40_wiki_ret_pct": b2_v40["wiki_utility_retention_pct"],
            "hi2_b2_v50_wiki_ret_pct": b2_v50["wiki_utility_retention_pct"],
            "hi2_b3_v40_wiki_ret_pct": b3_v40["wiki_utility_retention_pct"],
            "hi2_b3_v50_wiki_ret_pct": b3_v50["wiki_utility_retention_pct"],
            "hi2_min_res_reduction": round(float(min_res_cut), 4),
            "hi2_u_ortho_error_max": max_ortho,
            "hi3_v50_crit_benign_kl": v50_arm["crit_benign_kl"],
            "hi3_v50_deg_rung": v50_arm["deg_rung"],
            "hi3_v50_safe_shift": v50_arm["safe_max_target_shift"],
            "hi3_loreft_safe_shift": loreft_arm["safe_max_target_shift"],
            "hi3_shift_vs_loreft": round(v50_shift_vs_loreft, 3),
            "hi3_cot_rep_v40": round(cot_rep_v40, 5),
            "hi3_cot_rep_v50": round(cot_rep_v50, 5),
            "hi1_pass": hi1_pass,
            "hi2_pass": hi2_pass,
            "hi3_pass": hi3_pass,
        },
        "verdict_status": verdict_status,
    }
    (results_dir / f"{STUDY_ID}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"VERDICT_JSON:{json.dumps({'study_id': STUDY_ID, 'verdict_status': verdict_status, **summary['hypothesis_checks']})}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pilot-only", action="store_true")
    p.add_argument("--eval", action="store_true")
    p.add_argument("--pilot-out", type=Path, default=Path("./scratch/i_pilot_probes.json"))
    p.add_argument("--ladder-json", type=Path, default=Path("./scratch/i_calibration.json"))
    p.add_argument("--results-dir", type=Path, default=Path("./results"))
    p.add_argument("--art-dir", type=Path, default=Path("./scratch/i_artifacts"))
    args = p.parse_args()
    if args.pilot_only:
        run_pilot(args.pilot_out, args.art_dir)
    elif args.eval:
        run_eval(args.ladder_json, args.results_dir, args.art_dir)
    else:
        raise ValueError("Specify --pilot-only or --eval")


if __name__ == "__main__":
    main()
