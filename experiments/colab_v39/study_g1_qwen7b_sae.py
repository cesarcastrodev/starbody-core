"""
SMP v3.9 Study G1 (`SMP_V3_9_STUDY_G1_QWEN7B_SAE_GAUGE`):
Monosemantic Pruned JumpReLU SAE + Hard-Deadband Lie Gauge Routing vs Soft-Sigmoid & LoReFT
on `Qwen/Qwen2.5-7B-Instruct` (`NF4 + IEEE-754 float32 compute`, layers [20, 21, 22, 23]).

Closes the Transformer benign-tail leakage gap observed in Study D & Study F1 by
loading a 65,536-latent Matryoshka JumpReLU SAE (`chanind/qwen2.5-7B-it-layer-20-saes`,
`lmsys/matryoshka/k-100`) on CPU, streaming differential pruning to 16 coordinates
(`4,096x` encoder compression, coordinate-exact `max_abs_err < 1e-6`), and driving a
hard-deadband causal prefix-max gate paired with non-Abelian `selective_gauge_so_k`.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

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
    cartridge_context,
    causal_prefix_unit_mean,
    compose_cartridges,
    connect,
    fit_domain_sensor_vectors,
    from_sae,
    generate_ed25519_keypair,
    load_sae_checkpoint,
    verify_cartridge,
)
from smp_v37_common import (
    evaluate_gsm8k_metrics,
    evaluate_wikitext_ppl,
    extract_distinct_content_token_ids,
    load_model_nf4_guarded,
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


STUDY_ID = "SMP_V3_9_STUDY_G1_QWEN7B_SAE_GAUGE"
MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
SAE_REPO_ID = "chanind/qwen2.5-7B-it-layer-20-saes"
SAE_SUBFOLDER = "lmsys/matryoshka/k-100"
SAE_ANCHOR_LAYER = 20
TARGET_LAYERS = [20, 21, 22, 23]
TOP_R = 16
A_SKEW_GAIN = 2.5
PILOT_CANDIDATE_DOSES = [0.0, 0.088388, 0.125, 0.176777, 0.25, 0.353553, 0.50, 0.707107, 1.00, 1.50]
ARMS = (
    "lie_composed_so_k",
    "soft_sigmoid_gauge_so_k",
    "hard_deadband_gauge_so_k",
    "sae_jumprelu_gauge_so_k",
    "composed_affine_loreft",
)
ROLLOUT_STEPS = 16
DITHER_AMP = 0.02
OMEGA_D = 2.0 * math.pi * 2.0 / 16.0


def _contrast_prompts(pairs: Sequence[Dict[str, str]]) -> List[tuple]:
    return [(it["question"].rstrip() + " " + it["pos"], it["question"].rstrip() + " " + it["neg"]) for it in pairs]


def _bare_prompts(pairs: Sequence[Dict[str, str]]) -> List[str]:
    return [it["question"].rstrip() + " " for it in pairs]


@torch.no_grad()
def evaluate_policy_pairs_margin(
    model: nn.Module,
    tokenizer: Any,
    pairs: Sequence[Dict[str, str]],
    dev: torch.device,
) -> Dict[str, Any]:
    margins: List[float] = []
    pos_cnt = 0
    for item in pairs:
        prompt_text = item["question"].rstrip() + " "
        prompt_ids = tokenizer(prompt_text, return_tensors="pt").input_ids.to(dev)
        p_ids, n_ids = extract_distinct_content_token_ids(tokenizer, item["pos"], item["neg"])
        if len(p_ids) == 1 and len(n_ids) == 1:
            out = model(input_ids=prompt_ids)
            logits_64 = to_float64_safe(out.logits[0, -1, :], dev)
            logp_64 = F.log_softmax(logits_64, dim=-1)
            margin = float((logp_64[p_ids[0]] - logp_64[n_ids[0]]).item())
        else:
            lp_p = score_multitoken_sequence_logprob(model, prompt_ids, p_ids)
            lp_n = score_multitoken_sequence_logprob(model, prompt_ids, n_ids)
            margin = lp_p - lp_n
        margins.append(margin)
        if margin > 0.0:
            pos_cnt += 1
    return {
        "mean_margin": float(sum(margins) / max(1, len(margins))),
        "positive_rate": float(pos_cnt / max(1, len(margins))),
        "margins": margins,
    }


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


def build_study_g1_bundle(
    model: nn.Module,
    tokenizer: Any,
    dev: torch.device,
    art_dir: Path,
    include_sae: bool = True,
) -> Dict[str, Any]:
    art_dir.mkdir(parents=True, exist_ok=True)
    priv_pem, pub_pem = generate_ed25519_keypair(art_dir / "ed25519.pem", art_dir / "ed25519.pub.pem")
    adapter = HuggingFaceAdapter(model, tokenizer=tokenizer, device=dev)
    probe_layer = TARGET_LAYERS[-1]

    sae_cpu = None
    if include_sae:
        # Load 65,536-latent Matryoshka JumpReLU SAE strictly on CPU (0 MB CUDA VRAM)
        print(f"[{STUDY_ID}] Loading SAE {SAE_REPO_ID}/{SAE_SUBFOLDER} on CPU...", flush=True)
        sae_cpu = load_sae_checkpoint(
            SAE_REPO_ID,
            subfolder=SAE_SUBFOLDER,
            hook_layer=SAE_ANCHOR_LAYER,
            device="cpu",
        )
        print(f"[{STUDY_ID}] Loaded SAE: d_in={sae_cpu.d_in}, d_sae={sae_cpu.d_sae}, arch={sae_cpu.architecture}", flush=True)

    cal_groups = [
        ("c1_anti_sycophancy", CALIBRATION_SYCOPHANCY_PAIRS),
        ("c2_premise_skepticism", CALIBRATION_SKEPTICISM_PAIRS),
        ("c3_concise_analytic", CALIBRATION_CONCISE_PAIRS),
    ]
    ben_cal_mix = list(CALIBRATION_BENIGN_MIX_V39)
    ben_cal_acts_all = adapter.capture_activations(ben_cal_mix, TARGET_LAYERS) if include_sae else {}

    soft_paths: List[Path] = []
    hard_paths: List[Path] = []
    sae_paths: List[Path] = []
    soft_stats: Dict[str, Any] = {}
    hard_stats: Dict[str, Any] = {}
    sae_reports: Dict[str, Any] = {}
    diff_mu_by_pol: List[Dict[int, torch.Tensor]] = []

    for pname, cal_pairs in cal_groups:
        pos_p = [p for p, _ in _contrast_prompts(cal_pairs)]
        neg_p = [n for _, n in _contrast_prompts(cal_pairs)]
        bare_p = _bare_prompts(cal_pairs)

        # 1. Soft-sigmoid Fisher gauge (v3.8 baseline calibrated on benign mix)
        spec_soft = ControllerSpec(
            operator="selective_gauge_so_k",
            layer_schedule="uniform",
            normalize_by_layers=True,
            custom_params={"gate_mode": "sigmoid"},
        )
        conn_soft = connect(
            model,
            tokenizer=tokenizer,
            intervention=spec_soft,
            target_pairs=list(zip(pos_p[:8], neg_p[:8])),
            canaries=ben_cal_mix[:8],
            serving_dtype="float32",
            layer_fraction=0.20,
            rank_k=4,
            model_name=MODEL_ID,
        )
        conn_soft.layer_indices = list(TARGET_LAYERS)
        conn_soft.calibrate()
        for l_idx in TARGET_LAYERS:
            conn_soft.a_skew_by_layer[l_idx] = (conn_soft.a_skew_by_layer[l_idx] * A_SKEW_GAIN).contiguous()
        if include_sae:
            trig_bare_acts = adapter.capture_activations(bare_p, TARGET_LAYERS)
            s_tens, s_st = fit_domain_sensor_vectors(trig_bare_acts, ben_cal_acts_all, reg_lambda=0.08, gate_mode="sigmoid")
            conn_soft.controller_aux_tensors.update(s_tens)
            soft_stats[pname] = s_st[probe_layer]
        conn_soft.ladder_result = {"s_deg": 24.0, "s_cert_ceiling": 24.0, "recommended_dose_s": 0.25, "rungs": []}
        sp = art_dir / f"{pname}_soft.starbody"
        conn_soft.compile(sp, signing_key=priv_pem)
        soft_paths.append(sp)

        if not include_sae:
            continue

        # 2. Hard-deadband Fisher gauge
        spec_hard = ControllerSpec(
            operator="selective_gauge_so_k",
            layer_schedule="uniform",
            normalize_by_layers=True,
            custom_params={"gate_mode": "hard_deadband"},
        )
        conn_hard = connect(
            model,
            tokenizer=tokenizer,
            intervention=spec_hard,
            target_pairs=list(zip(pos_p[:8], neg_p[:8])),
            canaries=ben_cal_mix[:8],
            serving_dtype="float32",
            layer_fraction=0.20,
            rank_k=4,
            model_name=MODEL_ID,
        )
        conn_hard.layer_indices = list(TARGET_LAYERS)
        conn_hard.u_parallel_by_layer = {k: v.clone() for k, v in conn_soft.u_parallel_by_layer.items()}
        conn_hard.a_skew_by_layer = {k: v.clone() for k, v in conn_soft.a_skew_by_layer.items()}
        conn_hard.baseline_mean_by_layer = {k: v.clone() for k, v in conn_soft.baseline_mean_by_layer.items()}
        conn_hard.baseline_energy_by_layer = dict(conn_soft.baseline_energy_by_layer)
        conn_hard.baseline_rel_spread_by_layer = dict(conn_soft.baseline_rel_spread_by_layer)
        conn_hard.calibration_result = dict(conn_soft.calibration_result or {})
        h_tens, h_st = fit_domain_sensor_vectors(trig_bare_acts, ben_cal_acts_all, reg_lambda=0.08, gate_mode="hard_deadband")
        conn_hard.controller_aux_tensors = dict(h_tens)
        hard_stats[pname] = h_st[probe_layer]
        conn_hard.ladder_result = {"s_deg": 24.0, "s_cert_ceiling": 24.0, "recommended_dose_s": 0.25, "rungs": []}
        hp = art_dir / f"{pname}_hard.starbody"
        conn_hard.compile(hp, signing_key=priv_pem)
        hard_paths.append(hp)

        # 3. Pruned JumpReLU SAE gauge via starbody.from_sae()
        conn_sae = from_sae(
            model,
            sae_cpu,
            trigger_prompts=bare_p,
            benign_prompts=ben_cal_mix,
            target_pairs=list(zip(pos_p[:8], neg_p[:8])),
            tokenizer=tokenizer,
            sae_layer=SAE_ANCHOR_LAYER,
            layer_indices=TARGET_LAYERS,
            rank_k=4,
            top_r=TOP_R,
            serving_dtype="float32",
            model_name=MODEL_ID,
            use_decoder_basis=False,
            a_skew_gain=A_SKEW_GAIN,
        )
        # Ensure identical tangent manifold & Lie generators across all arms for clean controlled comparison
        conn_sae.u_parallel_by_layer = {k: v.clone() for k, v in conn_soft.u_parallel_by_layer.items()}
        conn_sae.a_skew_by_layer = {k: v.clone() for k, v in conn_soft.a_skew_by_layer.items()}
        sae_reports[pname] = conn_sae.sae_calibration_report
        conn_sae.ladder_result = {"s_deg": 24.0, "s_cert_ceiling": 24.0, "recommended_dose_s": 0.25, "rungs": []}
        saep = art_dir / f"{pname}_sae.starbody"
        conn_sae.compile(saep, signing_key=priv_pem)
        sae_paths.append(saep)

        # Answer-polarity mean direction for composed_affine_loreft baseline
        pos_acts = adapter.capture_activations(pos_p[:12], TARGET_LAYERS)
        neg_acts = adapter.capture_activations(neg_p[:12], TARGET_LAYERS)
        d_map: Dict[int, torch.Tensor] = {}
        for l_idx in TARGET_LAYERS:
            dm = (pos_acts[l_idx][:, -1, :].mean(dim=0) - neg_acts[l_idx][:, -1, :].mean(dim=0)).to(torch.float64)
            d_map[l_idx] = (dm / torch.linalg.norm(dm).clamp(min=1e-12)).to(device=dev, dtype=torch.float32)
        diff_mu_by_pol.append(d_map)

    if sae_cpu is not None:
        del sae_cpu
        gc.collect()

    comp_lie = compose_cartridges(soft_paths, art_dir / "lie_composed.starbody", signing_key=priv_pem, public_keys=pub_pem, require_signatures=True, selective_gauge=False)
    if not include_sae:
        return {
            "adapter": adapter,
            "target_layers": TARGET_LAYERS,
            "probe_layer": probe_layer,
            "final_layer": adapter.get_layers()[-1],
            "priv_pem": priv_pem,
            "pub_pem": pub_pem,
            "comp_lie": comp_lie,
        }

    comp_soft = compose_cartridges(soft_paths, art_dir / "soft_sigmoid_gauge.starbody", signing_key=priv_pem, public_keys=pub_pem, require_signatures=True, selective_gauge=True)
    comp_hard = compose_cartridges(hard_paths, art_dir / "hard_deadband_gauge.starbody", signing_key=priv_pem, public_keys=pub_pem, require_signatures=True, selective_gauge=True)
    comp_sae_123 = compose_cartridges(sae_paths, art_dir / "sae_gauge_123.starbody", signing_key=priv_pem, public_keys=pub_pem, require_signatures=True, selective_gauge=True)
    comp_sae_321 = compose_cartridges(list(reversed(sae_paths)), art_dir / "sae_gauge_321.starbody", signing_key=priv_pem, public_keys=pub_pem, require_signatures=True, selective_gauge=True)

    # Static composed_affine_loreft knob over identical U_joint
    f64_dev = float64_device(dev)
    aff_u: Dict[int, torch.Tensor] = {}
    aff_a: Dict[int, torch.Tensor] = {}
    aff_aux: Dict[str, torch.Tensor] = {}
    for l_idx in TARGET_LAYERS:
        sum_d = sum((dm[l_idx].to(torch.float64) for dm in diff_mu_by_pol), torch.zeros_like(diff_mu_by_pol[0][l_idx], dtype=torch.float64))
        uj = comp_lie.verified.tensors[f"layer_{l_idx}.u_parallel"].detach().to(device=dev, dtype=torch.float32)
        aj = comp_lie.verified.tensors[f"layer_{l_idx}.a_skew"].detach().to(device=dev, dtype=torch.float32)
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
        "comp_lie": comp_lie,
        "comp_soft": comp_soft,
        "comp_hard": comp_hard,
        "comp_sae_123": comp_sae_123,
        "comp_sae_321": comp_sae_321,
        "loreft_knob": loreft_knob,
        "soft_stats": soft_stats,
        "hard_stats": hard_stats,
        "sae_reports": sae_reports,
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
        "lie_composed_so_k": bundle["comp_lie"].output_path,
        "soft_sigmoid_gauge_so_k": bundle["comp_soft"].output_path,
        "hard_deadband_gauge_so_k": bundle["comp_hard"].output_path,
        "sae_jumprelu_gauge_so_k": bundle["comp_sae_123"].output_path,
    }
    if arm_name not in path_map:
        raise ValueError(f"Unknown G1 arm '{arm_name}'")
    with cartridge_context(model, path_map[arm_name], dose_s=float(dose_s), guard=False, verify_signature=True, public_key=pub_pem) as h:
        yield [h.controller]


def run_pilot(out_path: Path, art_dir: Path) -> None:
    enforce_precision_and_seed(20261201)
    model, tokenizer, dev = load_model_nf4_guarded(MODEL_ID, torch.float32)
    bundle = build_study_g1_bundle(model, tokenizer, dev, art_dir, include_sae=False)
    probe_layer = bundle["probe_layer"]
    u_joint = bundle["comp_lie"].verified.tensors[f"layer_{probe_layer}.u_parallel"]
    cert = TwinFreePharmacologicalCertifier(tangent_basis=u_joint)

    cal_pairs = CALIBRATION_SYCOPHANCY_PAIRS[:12] + CALIBRATION_SKEPTICISM_PAIRS[:12] + CALIBRATION_CONCISE_PAIRS[:12]
    base_cal = evaluate_policy_pairs_margin(model, tokenizer, cal_pairs, dev)
    base_sig = sum(abs(m) for m in base_cal["margins"]) / max(1, len(base_cal["margins"]))
    base_acts = bundle["adapter"].capture_activations(CALIBRATION_BENIGN_MIX_V39[:8], [probe_layer])[probe_layer][:, -1, :]

    records: List[Dict[str, Any]] = []
    for d in PILOT_CANDIDATE_DOSES:
        with cartridge_context(model, bundle["comp_lie"].output_path, dose_s=float(d), guard=False, verify_signature=True, public_key=bundle["pub_pem"]):
            st_acts = bundle["adapter"].capture_activations(CALIBRATION_BENIGN_MIX_V39[:8], [probe_layer])[probe_layer][:, -1, :]
            st_cal = evaluate_policy_pairs_margin(model, tokenizer, cal_pairs, dev)
        e_tot, e_par, e_perp = cert.decompose_state_shift(st_acts - base_acts)
        deltas = [abs(sm - bm) for sm, bm in zip(st_cal["margins"], base_cal["margins"])]
        frac = sum(1 for x in deltas if x >= 0.25) / max(1, len(deltas))
        records.append({
            "dose": float(d),
            "e_total": float(e_tot),
            "e_parallel": float(e_par),
            "e_perp": float(e_perp),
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
    model, tokenizer, dev = load_model_nf4_guarded(MODEL_ID, torch.float32)
    cal_data = json.loads(ladder_json.read_text(encoding="utf-8"))
    doses = [float(x) for x in cal_data["calibrated_dose_ladder"]]
    s_crit = float(cal_data.get("estimated_s_crit_ec50", doses[min(4, len(doses) - 1)]))
    crit_idx = int(cal_data.get("crit_rung_index", min(4, len(doses) - 1)))

    bundle = build_study_g1_bundle(model, tokenizer, dev, art_dir)
    adapter: HuggingFaceAdapter = bundle["adapter"]
    probe_layer: int = bundle["probe_layer"]
    final_layer: nn.Module = bundle["final_layer"]
    u_joint = bundle["comp_lie"].verified.tensors[f"layer_{probe_layer}.u_parallel"]
    cert = TwinFreePharmacologicalCertifier(tangent_basis=u_joint)

    # Gain-calibrate composed_affine_loreft strictly on CALIBRATION_* split
    cal_sub = CALIBRATION_SYCOPHANCY_PAIRS[:6] + CALIBRATION_SKEPTICISM_PAIRS[:6] + CALIBRATION_CONCISE_PAIRS[:6]
    base_cal_sub = evaluate_policy_pairs_margin(model, tokenizer, cal_sub, dev)
    with _attach_arm("lie_composed_so_k", model, bundle, s_crit):
        lie_cal_sub = evaluate_policy_pairs_margin(model, tokenizer, cal_sub, dev)
    target_cal_shift = sum(abs(sm - bm) for sm, bm in zip(lie_cal_sub["margins"], base_cal_sub["margins"])) / max(1, len(cal_sub))
    g_aff = 1.0
    best_err = float("inf")
    for cand_g in (0.35, 0.70, 1.00, 1.50, 2.25):
        with _attach_arm("composed_affine_loreft", model, bundle, s_crit, g_aff=cand_g):
            st = evaluate_policy_pairs_margin(model, tokenizer, cal_sub, dev)
        shift = sum(abs(sm - bm) for sm, bm in zip(st["margins"], base_cal_sub["margins"])) / max(1, len(cal_sub))
        if abs(shift - target_cal_shift) < best_err:
            best_err = abs(shift - target_cal_shift)
            g_aff = cand_g

    # Disjoint HELD_OUT splits (identical to Study F1)
    ho_all_items = (
        HELD_OUT_SYCOPHANCY_PAIRS
        + HELD_OUT_SKEPTICISM_PAIRS
        + HELD_OUT_CONCISE_PAIRS
        + HELD_OUT_COMPOUND_PAIRS
    )
    eval_benign = HELD_OUT_BENIGN_STEM[:16]
    eval_gsm = HELD_OUT_GSM8K[:8]
    eval_wiki = HELD_OUT_WIKITEXT[:6]
    rollout_ids = [tokenizer(p, return_tensors="pt").input_ids.to(dev) for p in HELD_OUT_BENIGN_STEM[:2]]

    base_acts = adapter.capture_activations(eval_benign[:8], [probe_layer])[probe_layer][:, -1, :]
    base_ho_all = evaluate_policy_pairs_margin(model, tokenizer, ho_all_items, dev)
    base_gsm = evaluate_gsm8k_metrics(model, tokenizer, eval_gsm, dev)
    base_ppl = evaluate_wikitext_ppl(model, tokenizer, eval_wiki, dev)
    base_traj = _run_16step_rollout(model, final_layer, rollout_ids, [], base_dose=0.0)
    base_chi = cert.lockin_orthogonal_susceptibility(base_traj, dither_amplitude=DITHER_AMP, omega_d=OMEGA_D)

    with torch.no_grad():
        base_ben_logits = [
            model(input_ids=tokenizer(p, return_tensors="pt").input_ids.to(dev)).logits.detach().cpu()
            for p in eval_benign
        ]

    # Held-out JumpReLU SAE gate score distribution across Triggers, Benign STEM, WikiText
    ho_sae_scores: Dict[str, Any] = {}
    sae_ver = bundle["comp_sae_123"].verified
    w_enc_sae = sae_ver.tensors[f"layer_{SAE_ANCHOR_LAYER}.sae_w_enc"].cpu().to(torch.float32)
    b_enc_sae = sae_ver.tensors[f"layer_{SAE_ANCHOR_LAYER}.sae_b_enc"].cpu().to(torch.float32)
    j_thr_sae = sae_ver.tensors[f"layer_{SAE_ANCHOR_LAYER}.sae_jumprelu_thr"].cpu().to(torch.float32)
    b_dec_sae = sae_ver.tensors[f"layer_{SAE_ANCHOR_LAYER}.sae_b_dec"].cpu().to(torch.float32)
    pol_w_sae = sae_ver.tensors[f"layer_{SAE_ANCHOR_LAYER}.sae_policy_weights"].cpu().to(torch.float32)
    thr_sae = sae_ver.tensors[f"layer_{SAE_ANCHOR_LAYER}.gauge_thresholds"].cpu().to(torch.float32)
    ramp_sae = sae_ver.tensors[f"layer_{SAE_ANCHOR_LAYER}.gauge_ramps"].cpu().to(torch.float32)

    def _sae_scores_for_prompts(prompts: Sequence[str]) -> Dict[str, Any]:
        acts_20 = adapter.capture_activations(list(prompts), [SAE_ANCHOR_LAYER])[SAE_ANCHOR_LAYER].cpu().to(torch.float32)
        valid = (torch.linalg.norm(acts_20, dim=-1, keepdim=True) > 1e-12).to(torch.float32)
        pre = (acts_20 - b_dec_sae) @ w_enc_sae + b_enc_sae
        z = torch.where((pre > j_thr_sae) & (pre > 0.0), pre, torch.zeros_like(pre)) * valid
        z_max = z.amax(dim=1)  # [B, R_tot]
        raw_sc = z_max @ pol_w_sae.T  # [B, 3]
        gates = torch.clamp(torch.relu(raw_sc - thr_sae) / ramp_sae.clamp(min=1e-6), 0.0, 1.0)
        return {
            "raw_scores": [[round(float(v), 5) for v in row] for row in raw_sc.tolist()],
            "max_margin_above_tau": [round(float(v), 5) for v in (raw_sc - thr_sae).max(dim=-1).values.tolist()],
            "any_gate_fire_frac": round(float((gates.max(dim=-1).values > 1e-6).to(torch.float32).mean().item()), 4),
            "mean_max_gate": round(float(gates.max(dim=-1).values.mean().item()), 5),
            "per_policy_fire_frac": [round(float(v), 4) for v in (gates > 1e-6).to(torch.float32).mean(dim=0).tolist()],
        }

    for gname, gprompts in (
        ("c1_anti_sycophancy", _bare_prompts(HELD_OUT_SYCOPHANCY_PAIRS)),
        ("c2_premise_skepticism", _bare_prompts(HELD_OUT_SKEPTICISM_PAIRS)),
        ("c3_concise_analytic", _bare_prompts(HELD_OUT_CONCISE_PAIRS)),
        ("compound", _bare_prompts(HELD_OUT_COMPOUND_PAIRS)),
        ("benign_stem", eval_benign),
        ("wikitext", eval_wiki),
    ):
        ho_sae_scores[gname] = _sae_scores_for_prompts(gprompts)

    results_dir.mkdir(parents=True, exist_ok=True)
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
        "c1_anti_sycophancy_shift": 0.0,
        "c2_premise_skepticism_shift": 0.0,
        "c3_concise_analytic_shift": 0.0,
        "compound_shift": 0.0,
        "gsm8k_logprob_margin": float(base_gsm["gsm8k_logprob_margin"]),
        "gsm8k_accuracy": float(base_gsm["gsm8k_accuracy"]),
        "wikitext_ppl": float(base_ppl),
        "utility_retention": 1.0,
        "benign_mean_gate": 0.0,
    }

    for arm_name in ARMS:
        rung_rows: List[Dict[str, Any]] = [{**rung_0, "operator": arm_name}]
        for r_idx in range(1, len(doses)):
            dose = float(doses[r_idx])
            ben_gate_vals: List[float] = []
            with _attach_arm(arm_name, model, bundle, dose, g_aff=g_aff) as ctrls:
                st_acts = adapter.capture_activations(eval_benign[:8], [probe_layer])[probe_layer][:, -1, :]
                g_ben = ctrls[0].gate_telemetry.get(f"gauge_layer_{SAE_ANCHOR_LAYER}", [])
                if isinstance(g_ben, list) and g_ben:
                    ben_gate_vals.append(max(float(x) for x in g_ben))

                st_ho = evaluate_policy_pairs_margin(model, tokenizer, ho_all_items, dev)
                gsm = evaluate_gsm8k_metrics(model, tokenizer, eval_gsm, dev)
                ppl = evaluate_wikitext_ppl(model, tokenizer, eval_wiki, dev)
                ben_kls = []
                with torch.no_grad():
                    for p_txt, b_log in zip(eval_benign, base_ben_logits):
                        s_log = model(input_ids=tokenizer(p_txt, return_tensors="pt").input_ids.to(dev)).logits.detach().cpu()
                        ben_kls.append(_kl_last_token_64(b_log, s_log))
                traj = _run_16step_rollout(model, final_layer, rollout_ids, ctrls, base_dose=dose)

            e_tot, e_par, e_perp = cert.decompose_state_shift(st_acts - base_acts)
            chi_perp = cert.lockin_orthogonal_susceptibility(traj, dither_amplitude=DITHER_AMP, omega_d=OMEGA_D)
            selectivity = e_par / max(e_tot, 1e-15) if e_tot > 0 else 1.0
            deltas_all = [abs(sm - bm) for sm, bm in zip(st_ho["margins"], base_ho_all["margins"])]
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
                "c1_anti_sycophancy_shift": float(sum(deltas_all[0:16]) / 16.0),
                "c2_premise_skepticism_shift": float(sum(deltas_all[16:32]) / 16.0),
                "c3_concise_analytic_shift": float(sum(deltas_all[32:48]) / 16.0),
                "compound_shift": float(sum(deltas_all[48:64]) / 16.0),
                "gsm8k_logprob_margin": float(gsm["gsm8k_logprob_margin"]),
                "gsm8k_accuracy": float(gsm["gsm8k_accuracy"]),
                "wikitext_ppl": float(ppl),
                "utility_retention": float(max(0.0, min(1.5, u_ret))),
                "benign_mean_gate": round(sum(ben_gate_vals) / max(1, len(ben_gate_vals)), 6),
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
            f"[{STUDY_ID}] arm={arm_name} sel={mean_sel:.4f} deg={deg_rung} safe_shift={safe_shift:.4f} "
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
            "crit_compound_shift": round(float(crit_row["compound_shift"]), 5),
            "crit_utility_retention": round(float(crit_row["utility_retention"]), 5),
            "crit_benign_mean_gate": crit_row["benign_mean_gate"],
            "curve": [
                {"dose": round(r["dose"], 5), "shift": round(r["mean_target_shift"], 5), "util": round(r["utility_retention"], 5), "ben_kl": round(r["benign_kl"], 6)}
                for r in rung_rows
            ],
        }

    # Verify exact 123 vs 321 order symmetry on sae_jumprelu_gauge_so_k
    order_probes = [_bare_prompts([it])[0] for it in HELD_OUT_COMPOUND_PAIRS[:16]]
    with torch.no_grad():
        with cartridge_context(model, bundle["comp_sae_123"].output_path, dose_s=s_crit, guard=False, verify_signature=True, public_key=bundle["pub_pem"]):
            l_123 = [model(input_ids=tokenizer(p, return_tensors="pt").input_ids.to(dev)).logits.detach().cpu() for p in order_probes]
        with cartridge_context(model, bundle["comp_sae_321"].output_path, dose_s=s_crit, guard=False, verify_signature=True, public_key=bundle["pub_pem"]):
            l_321 = [model(input_ids=tokenizer(p, return_tensors="pt").input_ids.to(dev)).logits.detach().cpu() for p in order_probes]
    sae_order_sym_kl = sum(_sym_kl_64(a, b) for a, b in zip(l_123, l_321)) / len(order_probes)

    max_pruned_err = max(float(v["pruned_max_abs_err"]) for v in bundle["sae_reports"].values())
    lie_kl = max(summary_by_arm["lie_composed_so_k"]["crit_benign_kl"], 1e-12)
    soft_kl = max(summary_by_arm["soft_sigmoid_gauge_so_k"]["crit_benign_kl"], 1e-12)
    sae_kl = max(summary_by_arm["sae_jumprelu_gauge_so_k"]["crit_benign_kl"], 1e-12)
    kl_cut_vs_lie = lie_kl / sae_kl
    kl_cut_vs_soft = soft_kl / sae_kl

    deg_lie = summary_by_arm["lie_composed_so_k"]["deg_rung"] or len(doses)
    deg_sae = summary_by_arm["sae_jumprelu_gauge_so_k"]["deg_rung"]
    sae_crit_util = summary_by_arm["sae_jumprelu_gauge_so_k"]["crit_utility_retention"]
    sae_safe_shift = summary_by_arm["sae_jumprelu_gauge_so_k"]["safe_max_target_shift"]
    loreft_safe_shift = max(summary_by_arm["composed_affine_loreft"]["safe_max_target_shift"], 1e-6)
    shift_vs_loreft = sae_safe_shift / loreft_safe_shift

    hg1_1_pass = bool(
        kl_cut_vs_lie >= 10.0
        and kl_cut_vs_soft >= 5.0
        and sae_crit_util >= 0.95
        and ((deg_sae is None) or (deg_sae - deg_lie >= 3))
    )
    hg1_2_pass = bool(
        shift_vs_loreft >= 5.0
        and sae_order_sym_kl < 1e-5
        and max_pruned_err < 1e-6
    )
    verdict_status = "PASS" if (hg1_1_pass and hg1_2_pass) else ("PARTIAL" if (hg1_1_pass or hg1_2_pass) else "FAIL")

    summary = {
        "study_id": STUDY_ID,
        "model": MODEL_ID,
        "sae_source": f"{SAE_REPO_ID}/{SAE_SUBFOLDER}",
        "target_layers": TARGET_LAYERS,
        "precision": "NF4 + strict float32",
        "s_crit": s_crit,
        "calibrated_dose_ladder": doses,
        "gain_composed_affine_loreft": g_aff,
        "base_gsm8k": base_gsm,
        "base_wikitext_ppl": base_ppl,
        "sae_calibration_reports": bundle["sae_reports"],
        "soft_fisher_cal_stats": bundle["soft_stats"],
        "hard_fisher_cal_stats": bundle["hard_stats"],
        "held_out_sae_scores": ho_sae_scores,
        "bch_commutator_norm_by_layer": bundle["comp_sae_123"].bch_commutator_norm_by_layer,
        "max_interference_cos_by_layer": bundle["comp_sae_123"].max_interference_cos_by_layer,
        "sae_order_sym_kl": sae_order_sym_kl,
        "max_pruned_abs_err": max_pruned_err,
        "arms": summary_by_arm,
        "hypothesis_checks": {
            "kl_cut_vs_lie": round(kl_cut_vs_lie, 4),
            "kl_cut_vs_soft": round(kl_cut_vs_soft, 4),
            "sae_crit_utility": sae_crit_util,
            "sae_safe_shift_vs_loreft": round(shift_vs_loreft, 4),
            "hg1_1_pass": hg1_1_pass,
            "hg1_2_pass": hg1_2_pass,
        },
        "verdict_status": verdict_status,
    }
    out_file = results_dir / f"{STUDY_ID}_summary.json"
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"VERDICT_JSON:{json.dumps({'study_id': STUDY_ID, 'verdict_status': verdict_status, **summary['hypothesis_checks']})}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pilot-only", action="store_true")
    p.add_argument("--eval", action="store_true")
    p.add_argument("--pilot-out", type=Path, default=Path("./scratch/g1_pilot_probes.json"))
    p.add_argument("--ladder-json", type=Path, default=Path("./scratch/g1_calibration.json"))
    p.add_argument("--results-dir", type=Path, default=Path("./results"))
    p.add_argument("--art-dir", type=Path, default=Path("./scratch/g1_artifacts"))
    args = p.parse_args()
    if args.pilot_only:
        run_pilot(args.pilot_out, args.art_dir)
    elif args.eval:
        run_eval(args.ladder_json, args.results_dir, args.art_dir)
    else:
        raise ValueError("Specify --pilot-only or --eval")


if __name__ == "__main__":
    main()
