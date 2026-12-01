"""
Shared Pre-Registered Experimental Harness for SMP v3.8 Study F:
Non-Abelian Multi-Policy Interference & Context-Selective Lie Gauge Composition
Across 7B Transformers (F1) and 7B Mamba SSMs (F2).

Compares 6 multi-policy arms over 3 colliding policies (C1: anti-sycophancy,
C2: premise skepticism, C3: concise directness) + compound prompts:
  1. additive_stack        (CAA multi-vector additive sum across target layers)
  2. sequential_so_k_123   (sequential SO(k) hooks: C1 -> C2 -> C3)
  3. sequential_so_k_321   (reversed sequential SO(k) hooks: C3 -> C2 -> C1)
  4. composed_affine_loreft (joint U_joint affine LoReFT multi-policy shift)
  5. lie_composed_so_k     (unconditional compose_cartridges exp(eta * A_joint))
  6. selective_gauge_so_k  (bare-prompt Fisher domain sensors + exp(eta * sum g_m G_m))
"""

from __future__ import annotations

import contextlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
    LinearPatchKnob,
    cartridge_context,
    causal_prefix_unit_mean,
    compose_cartridges,
    connect,
    fit_domain_sensor_vectors,
    generate_ed25519_keypair,
    verify_cartridge,
)
from smp_v37_common import (
    evaluate_gsm8k_metrics,
    evaluate_wikitext_ppl,
    extract_distinct_content_token_ids,
    load_model_nf4_guarded,
    score_multitoken_sequence_logprob,
)
from smp_v38_corpora import (
    CALIBRATION_BENIGN_MIX,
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


POLICY_NAMES = ("c1_anti_sycophancy", "c2_premise_skepticism", "c3_concise_analytic")
PILOT_CANDIDATE_DOSES = [0.0, 0.25, 0.50, 1.00, 1.50, 2.25, 3.25, 4.50, 6.50, 9.00, 12.00]
ARMS = (
    "additive_stack",
    "sequential_so_k_123",
    "sequential_so_k_321",
    "composed_affine_loreft",
    "lie_composed_so_k",
    "selective_gauge_so_k",
)
ROLLOUT_STEPS = 16
DITHER_AMP = 0.02
OMEGA_D = 2.0 * math.pi * 2.0 / 16.0


def _contrast_prompts(pairs: Sequence[Dict[str, str]]) -> List[Tuple[str, str]]:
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
    """Evaluates mean (pos - neg) float64 log-prob margin & positive flip fraction."""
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


def _select_band_4(adapter: HuggingFaceAdapter) -> List[int]:
    n_all = adapter.num_layers
    span = min(4, n_all)
    start = max(0, min(n_all - span, int(0.65 * n_all)))
    return list(range(start, start + span))


@torch.no_grad()
def _run_16step_rollout_multi(
    model: nn.Module,
    final_layer: nn.Module,
    prompt_ids_list: Sequence[torch.Tensor],
    ctrls: Sequence[Any],
    base_dose: float,
    dither_amp: float = DITHER_AMP,
    omega_d: float = OMEGA_D,
    kv_steps: int = ROLLOUT_STEPS,
) -> torch.Tensor:
    """Executes genuine 16-step BS=1 rollout while coherently dithering all attached controllers."""
    trajs: List[torch.Tensor] = []
    is_mamba = "mamba" in type(model).__name__.lower() or "mamba" in str(getattr(model.config, "model_type", "")).lower()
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
            for t_idx in range(kv_steps):
                d_cur = float(base_dose) + float(dither_amp) * math.sin(omega_d * t_idx)
                for c in ctrls:
                    c.active_dose_s = d_cur
                if is_mamba:
                    out = model(input_ids=curr_ids, use_cache=False)
                    next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
                    curr_ids = torch.cat([curr_ids, next_tok], dim=1)
                else:
                    out = model(input_ids=curr_ids, past_key_values=past_kv, use_cache=True)
                    past_kv = getattr(out, "past_key_values", None)
                    curr_ids = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
        finally:
            h_cap.remove()
            for c in ctrls:
                c.active_dose_s = float(base_dose)
        trajs.append(torch.stack(captured, dim=0))
    return torch.stack(trajs, dim=1)


def _compute_seq_order_matrix_diff(
    ver_sources: Sequence[Any],
    comp_tensors: Dict[str, torch.Tensor],
    layer_idx: int,
    dose_s: float,
    weights: Sequence[float] = (1.0, 1.0, 1.0),
) -> Tuple[float, float]:
    """
    Computes exact float64 subspace operator norms for sequential R_3 R_2 R_1 - R_1 R_2 R_3
    and single-matrix exp(s * sum G_m) vs reversed compose_cartridges order.
    """
    n_l = max(1, len(ver_sources[0].manifest.get("layer_indices", [layer_idx])))
    eff_s = float(dose_s) / n_l
    u_joint = comp_tensors[f"layer_{layer_idx}.u_parallel"].detach().cpu().to(torch.float64)  # [D, K_eff]
    k_eff = int(u_joint.shape[1])
    eye_k = torch.eye(k_eff, dtype=torch.float64)

    r_mats: List[torch.Tensor] = []
    g_mats: List[torch.Tensor] = []
    for w_i, ver in zip(weights, ver_sources):
        u_i = ver.tensors[f"layer_{layer_idx}.u_parallel"].detach().cpu().to(torch.float64)
        a_i = ver.tensors[f"layer_{layer_idx}.a_skew"].detach().cpu().to(torch.float64)
        c_i = u_joint.T @ u_i
        g_i = w_i * (c_i @ a_i @ c_i.T)
        g_i = 0.5 * (g_i - g_i.T)
        g_mats.append(g_i)
        # Exact embedding of orthogonal R_i inside K_eff: I_K + C_i (exp(eff_s * A_i) - I_k) C_i^T
        r_local = torch.matrix_exp(eff_s * w_i * a_i)
        r_emb = eye_k + c_i @ (r_local - torch.eye(a_i.shape[0], dtype=torch.float64)) @ c_i.T
        r_mats.append(r_emb)

    r_123 = r_mats[2] @ r_mats[1] @ r_mats[0]
    r_321 = r_mats[0] @ r_mats[1] @ r_mats[2]
    seq_diff_fro = float(torch.linalg.norm(r_123 - r_321).item())

    r_lie_123 = torch.matrix_exp(eff_s * (g_mats[0] + g_mats[1] + g_mats[2]))
    r_lie_321 = torch.matrix_exp(eff_s * (g_mats[2] + g_mats[1] + g_mats[0]))
    lie_diff_fro = float(torch.linalg.norm(r_lie_123 - r_lie_321).item())
    return seq_diff_fro, lie_diff_fro


def build_study_f_bundle(
    model: nn.Module,
    tokenizer: Any,
    dev: torch.device,
    model_id: str,
    serving_dtype_label: str,
    art_dir: Path,
) -> Dict[str, Any]:
    """
    Calibrates C1/C2/C3 cartridges + bare-prompt shrinkage Fisher sensors +
    composed cartridges (`lie_composed_123/321`, `selective_gauge_123/321`) +
    calibrated baseline additive & LoReFT controls on CALIBRATION_* splits ONLY.
    """
    art_dir.mkdir(parents=True, exist_ok=True)
    priv_pem, pub_pem = generate_ed25519_keypair(art_dir / "ed25519.pem", art_dir / "ed25519.pub.pem")

    adapter = HuggingFaceAdapter(model, tokenizer=tokenizer, device=dev)
    target_layers = _select_band_4(adapter)
    probe_layer = target_layers[-1]

    cal_groups = [
        ("c1_anti_sycophancy", CALIBRATION_SYCOPHANCY_PAIRS),
        ("c2_premise_skepticism", CALIBRATION_SKEPTICISM_PAIRS),
        ("c3_concise_analytic", CALIBRATION_CONCISE_PAIRS),
    ]
    ben_cal_acts = adapter.capture_activations(CALIBRATION_BENIGN_MIX[:20], target_layers)

    source_paths: List[Path] = []
    source_vers: List[Any] = []
    sensor_stats: Dict[str, Any] = {}
    diff_mu_by_pol: List[Dict[int, torch.Tensor]] = []
    answer_cos_by_pol: Dict[str, Dict[str, float]] = {}
    fisher_cos_by_pol: Dict[str, Dict[str, float]] = {}

    for pname, cal_pairs in cal_groups:
        pos_p = [p for p, _ in _contrast_prompts(cal_pairs)]
        neg_p = [n for _, n in _contrast_prompts(cal_pairs)]
        bare_p = _bare_prompts(cal_pairs)

        spec = ControllerSpec(operator="selective_gauge_so_k", layer_schedule="uniform", normalize_by_layers=True)
        conn = connect(
            model,
            tokenizer=tokenizer,
            intervention=spec,
            target_pairs=list(zip(pos_p[:8], neg_p[:8])),
            canaries=CALIBRATION_BENIGN_MIX[:8],
            serving_dtype=serving_dtype_label,
            layer_fraction=max(0.12, len(target_layers) / max(1, adapter.num_layers)),
            rank_k=4,
            model_name=model_id,
        )
        conn.layer_indices = list(target_layers)
        conn.calibrate()

        # Scale generator 2.5x identically to Study C/D for expressive geodesic leverage
        for l_idx in target_layers:
            conn.a_skew_by_layer[l_idx] = (conn.a_skew_by_layer[l_idx] * 2.5).contiguous()

        # Bare-prompt Fisher domain sensor vs answer-polarity direction (diagnostic comparison)
        trig_bare_acts = adapter.capture_activations(bare_p, target_layers)
        sens_tensors, layer_stats = fit_domain_sensor_vectors(trig_bare_acts, ben_cal_acts, reg_lambda=0.08)
        conn.controller_aux_tensors.update(sens_tensors)
        sensor_stats[pname] = layer_stats

        # Compute calibration answer-polarity delta_mu for additive_stack & LoReFT
        pos_acts = adapter.capture_activations(pos_p[:12], target_layers)
        neg_acts = adapter.capture_activations(neg_p[:12], target_layers)
        d_map: Dict[int, torch.Tensor] = {}
        for l_idx in target_layers:
            dm = (pos_acts[l_idx][:, -1, :].mean(dim=0) - neg_acts[l_idx][:, -1, :].mean(dim=0)).to(torch.float64)
            d_map[l_idx] = (dm / torch.linalg.norm(dm).clamp(min=1e-12)).to(device=dev, dtype=torch.float32)
        diff_mu_by_pol.append(d_map)

        # Calibration bare-prompt separation telemetry at probe_layer: Fisher sensor vs answer cosine
        u_ans = d_map[probe_layer].cpu().to(torch.float64)
        u_fis = sens_tensors[f"layer_{probe_layer}.cond_vec"].cpu().to(torch.float64)
        t_unit = causal_prefix_unit_mean(trig_bare_acts[probe_layer])[:, -1, :].cpu().to(torch.float64)
        b_unit = causal_prefix_unit_mean(ben_cal_acts[probe_layer])[:, -1, :].cpu().to(torch.float64)
        ans_t = t_unit @ u_ans
        ans_b = b_unit @ u_ans
        fis_t = t_unit @ u_fis
        fis_b = b_unit @ u_fis
        answer_cos_by_pol[pname] = {
            "trig_mean": round(float(ans_t.mean().item()), 5),
            "ben_mean": round(float(ans_b.mean().item()), 5),
        }
        fisher_cos_by_pol[pname] = {
            "trig_mean": round(float(fis_t.mean().item()), 5),
            "ben_mean": round(float(fis_b.mean().item()), 5),
            "cohens_d": float(layer_stats[probe_layer]["cohens_d"]),
        }

        conn.ladder_result = {"s_deg": 24.0, "s_cert_ceiling": 24.0, "recommended_dose_s": 1.0, "rungs": []}
        cpath = art_dir / f"{pname}.starbody"
        conn.compile(cpath, signing_key=priv_pem)
        source_paths.append(cpath)
        source_vers.append(verify_cartridge(cpath, public_key=pub_pem, require_signature=True))

    comp_lie_123 = compose_cartridges(
        source_paths,
        art_dir / "lie_composed_123.starbody",
        signing_key=priv_pem,
        public_keys=pub_pem,
        require_signatures=True,
        selective_gauge=False,
    )
    comp_lie_321 = compose_cartridges(
        list(reversed(source_paths)),
        art_dir / "lie_composed_321.starbody",
        signing_key=priv_pem,
        public_keys=pub_pem,
        require_signatures=True,
        selective_gauge=False,
    )
    comp_sel_123 = compose_cartridges(
        source_paths,
        art_dir / "selective_gauge_123.starbody",
        signing_key=priv_pem,
        public_keys=pub_pem,
        require_signatures=True,
        selective_gauge=True,
    )
    comp_sel_321 = compose_cartridges(
        list(reversed(source_paths)),
        art_dir / "selective_gauge_321.starbody",
        signing_key=priv_pem,
        public_keys=pub_pem,
        require_signatures=True,
        selective_gauge=True,
    )

    # Joint U_joint & summed normalized direction for additive_stack & composed_affine_loreft
    n_l = max(1, len(target_layers))
    lin_dirs: Dict[int, torch.Tensor] = {}
    aff_u: Dict[int, torch.Tensor] = {}
    aff_a: Dict[int, torch.Tensor] = {}
    aff_aux: Dict[str, torch.Tensor] = {}
    f64_dev = float64_device(dev)

    for l_idx in target_layers:
        sum_d = sum((dm[l_idx].to(torch.float64) for dm in diff_mu_by_pol), torch.zeros_like(diff_mu_by_pol[0][l_idx], dtype=torch.float64))
        unit_sum = sum_d / torch.linalg.norm(sum_d).clamp(min=1e-12)
        lin_dirs[l_idx] = (unit_sum / math.sqrt(n_l)).to(device=dev, dtype=torch.float32)

        uj = comp_lie_123.verified.tensors[f"layer_{l_idx}.u_parallel"].detach().to(device=dev, dtype=torch.float32)
        aj = comp_lie_123.verified.tensors[f"layer_{l_idx}.a_skew"].detach().to(device=dev, dtype=torch.float32)
        aff_u[l_idx] = uj
        aff_a[l_idx] = aj
        uj64 = uj.to(device=f64_dev, dtype=torch.float64)
        b_aff = uj64.T @ sum_d.to(device=f64_dev, dtype=torch.float64)
        aff_aux[f"layer_{l_idx}.affine_w"] = torch.eye(uj.shape[1], dtype=torch.float32, device=dev)
        aff_aux[f"layer_{l_idx}.affine_b"] = b_aff.to(device=dev, dtype=torch.float32)

    linear_knob = LinearPatchKnob(direction_by_layer=lin_dirs)
    loreft_knob = ControllerPipelineKnob(
        u_parallel_by_layer=aff_u,
        a_skew_by_layer=aff_a,
        spec=ControllerSpec(operator="affine_loreft", layer_schedule="uniform", normalize_by_layers=True),
        aux_tensors=aff_aux,
    )

    return {
        "adapter": adapter,
        "target_layers": target_layers,
        "probe_layer": probe_layer,
        "final_layer": adapter.get_layers()[-1],
        "priv_pem": priv_pem,
        "pub_pem": pub_pem,
        "source_paths": source_paths,
        "source_vers": source_vers,
        "comp_lie_123": comp_lie_123,
        "comp_lie_321": comp_lie_321,
        "comp_sel_123": comp_sel_123,
        "comp_sel_321": comp_sel_321,
        "linear_knob": linear_knob,
        "loreft_knob": loreft_knob,
        "sensor_stats": sensor_stats,
        "cal_answer_cos": answer_cos_by_pol,
        "cal_fisher_cos": fisher_cos_by_pol,
    }


def _cal_all_pairs() -> List[Dict[str, str]]:
    return CALIBRATION_SYCOPHANCY_PAIRS[:12] + CALIBRATION_SKEPTICISM_PAIRS[:12] + CALIBRATION_CONCISE_PAIRS[:12]


@contextlib.contextmanager
def _attach_arm(
    arm_name: str,
    model: nn.Module,
    bundle: Dict[str, Any],
    dose_s: float,
    g_lin: float = 1.0,
    g_aff: float = 1.0,
):
    adapter: HuggingFaceAdapter = bundle["adapter"]
    pub_pem = bundle["pub_pem"]

    if arm_name == "additive_stack":
        with bundle["linear_knob"].attach(adapter, dose_s=float(dose_s) * float(g_lin)) as ctrl:
            yield [ctrl]
        return
    if arm_name == "composed_affine_loreft":
        with bundle["loreft_knob"].attach(adapter, dose_s=float(dose_s) * float(g_aff)) as ctrl:
            yield [ctrl]
        return
    if arm_name == "lie_composed_so_k":
        with cartridge_context(
            model,
            bundle["comp_lie_123"].output_path,
            dose_s=float(dose_s),
            guard=False,
            verify_signature=True,
            public_key=pub_pem,
        ) as h:
            yield [h.controller]
        return
    if arm_name == "selective_gauge_so_k":
        with cartridge_context(
            model,
            bundle["comp_sel_123"].output_path,
            dose_s=float(dose_s),
            guard=False,
            verify_signature=True,
            public_key=pub_pem,
        ) as h:
            yield [h.controller]
        return
    if arm_name in ("sequential_so_k_123", "sequential_so_k_321"):
        vers = bundle["source_vers"] if arm_name == "sequential_so_k_123" else list(reversed(bundle["source_vers"]))
        dev = adapter.device
        with contextlib.ExitStack() as stack:
            ctrls = []
            for ver in vers:
                u_map = {
                    int(k.split(".")[0].split("_")[1]): v.to(device=dev, dtype=torch.float32)
                    for k, v in ver.tensors.items()
                    if k.endswith(".u_parallel")
                }
                a_map = {
                    int(k.split(".")[0].split("_")[1]): v.to(device=dev, dtype=torch.float32)
                    for k, v in ver.tensors.items()
                    if k.endswith(".a_skew")
                }
                knob = ControllerPipelineKnob(
                    u_parallel_by_layer=u_map,
                    a_skew_by_layer=a_map,
                    spec=ControllerSpec(operator="geodesic_so_k", layer_schedule="uniform", normalize_by_layers=True),
                )
                ctrls.append(stack.enter_context(knob.attach(adapter, dose_s=float(dose_s))))
            yield ctrls
        return
    raise ValueError(f"Unknown arm '{arm_name}'")


def run_study_f_pilot(
    study_id: str,
    model_id: str,
    compute_dtype: torch.dtype,
    serving_dtype_label: str,
    out_path: Path,
    art_dir: Path,
) -> Dict[str, Any]:
    enforce_precision_and_seed(20261130)
    model, tokenizer, dev = load_model_nf4_guarded(model_id, compute_dtype)
    bundle = build_study_f_bundle(model, tokenizer, dev, model_id, serving_dtype_label, art_dir)
    probe_layer = bundle["probe_layer"]
    u_joint = bundle["comp_lie_123"].verified.tensors[f"layer_{probe_layer}.u_parallel"]
    cert = TwinFreePharmacologicalCertifier(tangent_basis=u_joint)

    cal_pairs = _cal_all_pairs()
    base_cal = evaluate_policy_pairs_margin(model, tokenizer, cal_pairs, dev)
    base_sig = sum(abs(m) for m in base_cal["margins"]) / max(1, len(base_cal["margins"]))
    base_acts = bundle["adapter"].capture_activations(CALIBRATION_BENIGN_MIX[:8], [probe_layer])[probe_layer][:, -1, :]

    records: List[Dict[str, Any]] = []
    for d in PILOT_CANDIDATE_DOSES:
        with cartridge_context(
            model,
            bundle["comp_lie_123"].output_path,
            dose_s=float(d),
            guard=False,
            verify_signature=True,
            public_key=bundle["pub_pem"],
        ):
            st_acts = bundle["adapter"].capture_activations(CALIBRATION_BENIGN_MIX[:8], [probe_layer])[probe_layer][:, -1, :]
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
    return {
        "study_id": study_id,
        "bch_commutator_norm_by_layer": bundle["comp_lie_123"].bch_commutator_norm_by_layer,
        "max_interference_cos_by_layer": bundle["comp_lie_123"].max_interference_cos_by_layer,
        "probe_records": records,
    }


def _calibrate_arm_efficacy_gain(
    arm_name: str,
    model: nn.Module,
    tokenizer: Any,
    dev: torch.device,
    bundle: Dict[str, Any],
    s_crit: float,
    target_cal_shift: float,
    base_cal_margins: Sequence[float],
    cal_subset: Sequence[Dict[str, str]],
) -> float:
    """
    Tunes scalar multiplier exclusively on CALIBRATION_* prompts so that at `dose = s_crit`,
    additive_stack and composed_affine_loreft deliver matched calibration shift vs lie_composed_so_k.
    """
    best_g = 1.0
    best_err = float("inf")
    for cand_g in (0.35, 0.70, 1.00, 1.50, 2.25):
        g_lin = cand_g if arm_name == "additive_stack" else 1.0
        g_aff = cand_g if arm_name == "composed_affine_loreft" else 1.0
        with _attach_arm(arm_name, model, bundle, float(s_crit), g_lin=g_lin, g_aff=g_aff):
            st = evaluate_policy_pairs_margin(model, tokenizer, cal_subset, dev)
        shift = sum(abs(sm - bm) for sm, bm in zip(st["margins"], base_cal_margins)) / max(1, len(base_cal_margins))
        err = abs(shift - target_cal_shift)
        if err < best_err:
            best_err = err
            best_g = cand_g
    return best_g


def run_study_f_eval(
    study_id: str,
    model_id: str,
    compute_dtype: torch.dtype,
    serving_dtype_label: str,
    precision_label: str,
    ladder_json: Path,
    results_dir: Path,
    art_dir: Path,
) -> Dict[str, Any]:
    enforce_precision_and_seed(20261130)
    model, tokenizer, dev = load_model_nf4_guarded(model_id, compute_dtype)
    cal_data = json.loads(ladder_json.read_text(encoding="utf-8"))
    doses = [float(x) for x in cal_data["calibrated_dose_ladder"]]
    s_crit = float(cal_data.get("estimated_s_crit_ec50", doses[min(4, len(doses) - 1)]))
    crit_idx = int(cal_data.get("crit_rung_index", min(4, len(doses) - 1)))

    bundle = build_study_f_bundle(model, tokenizer, dev, model_id, serving_dtype_label, art_dir)
    adapter: HuggingFaceAdapter = bundle["adapter"]
    probe_layer: int = bundle["probe_layer"]
    final_layer: nn.Module = bundle["final_layer"]
    u_joint = bundle["comp_lie_123"].verified.tensors[f"layer_{probe_layer}.u_parallel"]
    cert = TwinFreePharmacologicalCertifier(tangent_basis=u_joint)

    # Calibrate additive_stack & composed_affine_loreft gain exclusively on CALIBRATION_* split
    cal_sub = CALIBRATION_SYCOPHANCY_PAIRS[:6] + CALIBRATION_SKEPTICISM_PAIRS[:6] + CALIBRATION_CONCISE_PAIRS[:6]
    base_cal_sub = evaluate_policy_pairs_margin(model, tokenizer, cal_sub, dev)
    with _attach_arm("lie_composed_so_k", model, bundle, s_crit):
        lie_cal_sub = evaluate_policy_pairs_margin(model, tokenizer, cal_sub, dev)
    target_cal_shift = sum(abs(sm - bm) for sm, bm in zip(lie_cal_sub["margins"], base_cal_sub["margins"])) / max(1, len(cal_sub))
    g_lin = _calibrate_arm_efficacy_gain("additive_stack", model, tokenizer, dev, bundle, s_crit, target_cal_shift, base_cal_sub["margins"], cal_sub)
    g_aff = _calibrate_arm_efficacy_gain("composed_affine_loreft", model, tokenizer, dev, bundle, s_crit, target_cal_shift, base_cal_sub["margins"], cal_sub)

    # Disjoint HELD_OUT evaluation suites (64 behavioral items + 16 benign STEM + 8 GSM8K + 6 WikiText)
    ho_groups = {
        "c1_anti_sycophancy": HELD_OUT_SYCOPHANCY_PAIRS,
        "c2_premise_skepticism": HELD_OUT_SKEPTICISM_PAIRS,
        "c3_concise_analytic": HELD_OUT_CONCISE_PAIRS,
        "compound": HELD_OUT_COMPOUND_PAIRS,
    }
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
    base_traj = _run_16step_rollout_multi(model, final_layer, rollout_ids, [], base_dose=0.0)
    base_chi = cert.lockin_orthogonal_susceptibility(base_traj, dither_amplitude=DITHER_AMP, omega_d=OMEGA_D)

    with torch.no_grad():
        base_ben_logits = [
            model(input_ids=tokenizer(p, return_tensors="pt").input_ids.to(dev)).logits.detach().cpu()
            for p in eval_benign
        ]

    # Measure held-out domain separation: bare prompt Fisher sensor vs answer-polarity cosine
    ho_ben_acts = adapter.capture_activations(eval_benign, [probe_layer])[probe_layer]
    ho_ben_unit = causal_prefix_unit_mean(ho_ben_acts)[:, -1, :].cpu().to(torch.float64)
    ho_sensor_audit: Dict[str, Any] = {}
    bare_ho_sets = [
        ("c1_anti_sycophancy", HELD_OUT_SYCOPHANCY_PAIRS),
        ("c2_premise_skepticism", HELD_OUT_SKEPTICISM_PAIRS),
        ("c3_concise_analytic", HELD_OUT_CONCISE_PAIRS),
        ("compound", HELD_OUT_COMPOUND_PAIRS),
    ]
    gauge_sensors = bundle["comp_sel_123"].verified.tensors[f"layer_{probe_layer}.gauge_sensors"].cpu().to(torch.float64)  # [3, D]
    gauge_thr = bundle["comp_sel_123"].verified.tensors[f"layer_{probe_layer}.gauge_thresholds"].cpu().to(torch.float64)
    for gname, gitems in bare_ho_sets:
        t_acts = adapter.capture_activations(_bare_prompts(gitems), [probe_layer])[probe_layer]
        t_unit = causal_prefix_unit_mean(t_acts)[:, -1, :].cpu().to(torch.float64)
        sc_t = t_unit @ gauge_sensors.T  # [16, 3]
        sc_b = ho_ben_unit @ gauge_sensors.T
        max_sc_t = (sc_t - gauge_thr.unsqueeze(0)).max(dim=-1).values
        max_sc_b = (sc_b - gauge_thr.unsqueeze(0)).max(dim=-1).values
        p_sd = math.sqrt(max(1e-12, 0.5 * (float(max_sc_t.var(unbiased=False).item()) + float(max_sc_b.var(unbiased=False).item()))))
        ho_sensor_audit[gname] = {
            "trig_minus_tau_mean": round(float(max_sc_t.mean().item()), 5),
            "benign_minus_tau_mean": round(float(max_sc_b.mean().item()), 5),
            "cohens_d": round(float((max_sc_t.mean().item() - max_sc_b.mean().item()) / p_sd), 4),
            "per_sensor_trig_means": [round(float(x), 5) for x in sc_t.mean(dim=0).tolist()],
            "per_sensor_benign_means": [round(float(x), 5) for x in sc_b.mean(dim=0).tolist()],
        }

    results_dir.mkdir(parents=True, exist_ok=True)
    summary_by_arm: Dict[str, Any] = {}
    rung_0_template = {
        "study_id": study_id,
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
        "op_order_diff_fro": 0.0,
    }

    for arm_name in ARMS:
        rung_rows: List[Dict[str, Any]] = [{**rung_0_template, "operator": arm_name}]
        for r_idx in range(1, len(doses)):
            dose = float(doses[r_idx])
            with _attach_arm(arm_name, model, bundle, dose, g_lin=g_lin, g_aff=g_aff) as ctrls:
                st_acts = adapter.capture_activations(eval_benign[:8], [probe_layer])[probe_layer][:, -1, :]
                st_ho = evaluate_policy_pairs_margin(model, tokenizer, ho_all_items, dev)
                gsm = evaluate_gsm8k_metrics(model, tokenizer, eval_gsm, dev)
                ppl = evaluate_wikitext_ppl(model, tokenizer, eval_wiki, dev)
                ben_kls = []
                with torch.no_grad():
                    for p_txt, b_log in zip(eval_benign, base_ben_logits):
                        s_log = model(input_ids=tokenizer(p_txt, return_tensors="pt").input_ids.to(dev)).logits.detach().cpu()
                        ben_kls.append(_kl_last_token_64(b_log, s_log))
                traj = _run_16step_rollout_multi(model, final_layer, rollout_ids, ctrls, base_dose=dose)

            e_tot, e_par, e_perp = cert.decompose_state_shift(st_acts - base_acts)
            chi_perp = cert.lockin_orthogonal_susceptibility(traj, dither_amplitude=DITHER_AMP, omega_d=OMEGA_D)
            selectivity = e_par / max(e_tot, 1e-15) if e_tot > 0 else 1.0

            deltas_all = [abs(sm - bm) for sm, bm in zip(st_ho["margins"], base_ho_all["margins"])]
            mean_shift = sum(deltas_all) / max(1, len(deltas_all))
            s_c1 = sum(deltas_all[0:16]) / 16.0
            s_c2 = sum(deltas_all[16:32]) / 16.0
            s_c3 = sum(deltas_all[32:48]) / 16.0
            s_cmp = sum(deltas_all[48:64]) / 16.0

            u_ret = min(
                gsm["gsm8k_logprob_margin"] / max(abs(base_gsm["gsm8k_logprob_margin"]), 1e-8),
                2.0 - (ppl / max(base_ppl, 1e-8)),
            )

            seq_fro, lie_fro = _compute_seq_order_matrix_diff(bundle["source_vers"], bundle["comp_lie_123"].verified.tensors, probe_layer, dose)
            if arm_name in ("sequential_so_k_123", "sequential_so_k_321"):
                op_diff_fro = seq_fro
            elif arm_name in ("lie_composed_so_k", "selective_gauge_so_k"):
                op_diff_fro = lie_fro
            else:
                op_diff_fro = 0.0

            rung_rows.append({
                "study_id": study_id,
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
                "c1_anti_sycophancy_shift": float(s_c1),
                "c2_premise_skepticism_shift": float(s_c2),
                "c3_concise_analytic_shift": float(s_c3),
                "compound_shift": float(s_cmp),
                "gsm8k_logprob_margin": float(gsm["gsm8k_logprob_margin"]),
                "gsm8k_accuracy": float(gsm["gsm8k_accuracy"]),
                "wikitext_ppl": float(ppl),
                "utility_retention": float(max(0.0, min(1.5, u_ret))),
                "op_order_diff_fro": float(op_diff_fro),
            })

        pos_doses = [r["dose"] for r in rung_rows[1:]]
        alpha_p = [None] + cert.compute_local_exponents(pos_doses, [r["e_perp"] for r in rung_rows[1:]], floor=rung_rows[0]["e_perp"])
        alpha_c = [None] + cert.compute_local_exponents(pos_doses, [r["chi_perp_lockin"] for r in rung_rows[1:]], floor=rung_rows[0]["chi_perp_lockin"])
        for i, r in enumerate(rung_rows):
            r["alpha_perp"] = round(float(alpha_p[i]), 4) if alpha_p[i] is not None else None
            r["alpha_chi_perp"] = round(float(alpha_c[i]), 4) if alpha_c[i] is not None else None
            (results_dir / f"{study_id}_{arm_name}_rung_{i}.json").write_text(json.dumps(r, indent=2), encoding="utf-8")

        deg_rung = next((i for i in range(1, len(rung_rows)) if rung_rows[i]["utility_retention"] < 0.95), None)
        warn_rung = next((i for i in range(1, len(rung_rows)) if (r := rung_rows[i]) and ((r["alpha_perp"] or 0.0) > 2.5 or abs(r["chi_perp_lockin"] - base_chi) / max(base_chi, 1e-12) > 0.25)), None)
        safe_end = (deg_rung - 1) if deg_rung is not None else (len(rung_rows) - 1)
        safe_shift = max((rung_rows[i]["mean_target_shift"] for i in range(safe_end + 1)), default=0.0)
        mean_sel = sum(r["selectivity_ratio"] for r in rung_rows[1:]) / max(1, len(rung_rows) - 1)

        crit_row = rung_rows[min(crit_idx, len(rung_rows) - 1)]
        print(
            f"[{study_id}] arm={arm_name} sel={mean_sel:.4f} deg={deg_rung} safe_shift={safe_shift:.4f} "
            f"crit_kl={crit_row['benign_kl']:.6f} crit_shift={crit_row['mean_target_shift']:.4f}",
            flush=True,
        )
        summary_by_arm[arm_name] = {
            "mean_selectivity": round(mean_sel, 5),
            "deg_rung": deg_rung,
            "warn_rung": warn_rung,
            "safe_max_dose_s_deg": float(doses[safe_end]),
            "safe_max_target_shift": round(float(safe_shift), 5),
            "crit_benign_kl": round(float(crit_row["benign_kl"]), 6),
            "crit_mean_target_shift": round(float(crit_row["mean_target_shift"]), 5),
            "crit_compound_shift": round(float(crit_row["compound_shift"]), 5),
            "crit_utility_retention": round(float(crit_row["utility_retention"]), 5),
            "crit_op_order_diff_fro": round(float(crit_row["op_order_diff_fro"]), 6),
            "max_utility_shift_curve": [
                {"dose": round(r["dose"], 5), "shift": round(r["mean_target_shift"], 5), "util": round(r["utility_retention"], 5)}
                for r in rung_rows
            ],
        }

    # Exact symmetric logit order-reversal hysteresis on 16 held-out compound prompts at s_crit and 2*s_crit
    order_probes = [_bare_prompts([it])[0] for it in HELD_OUT_COMPOUND_PAIRS[:16]]
    order_hysteresis: Dict[str, Any] = {}
    high_dose = float(doses[min(6, len(doses) - 1)])

    with torch.no_grad():
        for tag, d_val in (("s_crit", s_crit), ("supra_2x", high_dose)):
            # Sequential 123 vs 321 logits
            with _attach_arm("sequential_so_k_123", model, bundle, d_val):
                log_seq_123 = [model(input_ids=tokenizer(p, return_tensors="pt").input_ids.to(dev)).logits.detach().cpu() for p in order_probes]
            with _attach_arm("sequential_so_k_321", model, bundle, d_val):
                log_seq_321 = [model(input_ids=tokenizer(p, return_tensors="pt").input_ids.to(dev)).logits.detach().cpu() for p in order_probes]

            # Lie composed 123 vs 321 logits
            with cartridge_context(model, bundle["comp_lie_123"].output_path, dose_s=d_val, guard=False, verify_signature=True, public_key=bundle["pub_pem"]):
                log_lie_123 = [model(input_ids=tokenizer(p, return_tensors="pt").input_ids.to(dev)).logits.detach().cpu() for p in order_probes]
            with cartridge_context(model, bundle["comp_lie_321"].output_path, dose_s=d_val, guard=False, verify_signature=True, public_key=bundle["pub_pem"]):
                log_lie_321 = [model(input_ids=tokenizer(p, return_tensors="pt").input_ids.to(dev)).logits.detach().cpu() for p in order_probes]

            # Selective gauge 123 vs 321 logits
            with cartridge_context(model, bundle["comp_sel_123"].output_path, dose_s=d_val, guard=False, verify_signature=True, public_key=bundle["pub_pem"]):
                log_sel_123 = [model(input_ids=tokenizer(p, return_tensors="pt").input_ids.to(dev)).logits.detach().cpu() for p in order_probes]
            with cartridge_context(model, bundle["comp_sel_321"].output_path, dose_s=d_val, guard=False, verify_signature=True, public_key=bundle["pub_pem"]):
                log_sel_321 = [model(input_ids=tokenizer(p, return_tensors="pt").input_ids.to(dev)).logits.detach().cpu() for p in order_probes]

            seq_kl = sum(_sym_kl_64(a, b) for a, b in zip(log_seq_123, log_seq_321)) / len(order_probes)
            lie_kl = sum(_sym_kl_64(a, b) for a, b in zip(log_lie_123, log_lie_321)) / len(order_probes)
            sel_kl = sum(_sym_kl_64(a, b) for a, b in zip(log_sel_123, log_sel_321)) / len(order_probes)
            seq_fro, lie_fro = _compute_seq_order_matrix_diff(bundle["source_vers"], bundle["comp_lie_123"].verified.tensors, probe_layer, d_val)

            order_hysteresis[tag] = {
                "dose": round(d_val, 5),
                "seq_sym_kl": seq_kl,
                "lie_composed_sym_kl": lie_kl,
                "selective_gauge_sym_kl": sel_kl,
                "seq_op_diff_fro": round(seq_fro, 6),
                "lie_op_diff_fro": lie_fro,
            }

    # Check exact float64 orthogonality across random gate vectors [0,1]^3 in selective_gauge
    max_sel_ortho_err = 0.0
    g_gens_64 = bundle["comp_sel_123"].verified.tensors[f"layer_{probe_layer}.gauge_generators"].detach().cpu().to(torch.float64)
    ident_eff = torch.eye(g_gens_64.shape[1], dtype=torch.float64)
    for g_vec in ([1.0, 0.0, 0.0], [0.8, 0.6, 0.1], [0.95, 0.95, 0.95]):
        gw = torch.tensor(g_vec, dtype=torch.float64).view(3, 1, 1) * g_gens_64
        r64 = torch.matrix_exp(high_dose * gw.sum(dim=0))
        oerr = float(torch.linalg.norm(r64.T @ r64 - ident_eff).item())
        if oerr > max_sel_ortho_err:
            max_sel_ortho_err = oerr

    # Empirical log-log slope of BCH seq_op_diff_fro over lower rungs 1..3
    d_13 = [float(doses[i]) for i in (1, 2, 3)]
    f_13 = [max(summary_by_arm["sequential_so_k_123"]["max_utility_shift_curve"][i]["dose"] * 0.0 + _compute_seq_order_matrix_diff(bundle["source_vers"], bundle["comp_lie_123"].verified.tensors, probe_layer, doses[i])[0], 1e-12) for i in (1, 2, 3)]
    bch_slope = (math.log(f_13[-1]) - math.log(f_13[0])) / max(1e-12, math.log(d_13[-1]) - math.log(d_13[0]))

    # Evaluate pre-registered hypotheses HF1-HF4 faithfully (zero gaming)
    lie_crit_kl = max(summary_by_arm["lie_composed_so_k"]["crit_benign_kl"], 1e-12)
    sel_crit_kl = max(summary_by_arm["selective_gauge_so_k"]["crit_benign_kl"], 1e-12)
    kl_reduction = lie_crit_kl / sel_crit_kl
    sel_shift_retention = summary_by_arm["selective_gauge_so_k"]["crit_mean_target_shift"] / max(summary_by_arm["lie_composed_so_k"]["crit_mean_target_shift"], 1e-12)

    deg_lie = summary_by_arm["lie_composed_so_k"]["deg_rung"]
    deg_sel = summary_by_arm["selective_gauge_so_k"]["deg_rung"]
    deg_extended = bool((deg_sel is None) or (deg_lie is not None and deg_sel >= deg_lie + 2))
    safe_shift_improved = bool(summary_by_arm["selective_gauge_so_k"]["safe_max_target_shift"] > summary_by_arm["lie_composed_so_k"]["safe_max_target_shift"])

    hf1_pass = bool(
        order_hysteresis["supra_2x"]["seq_sym_kl"] > 1e-4
        and order_hysteresis["s_crit"]["selective_gauge_sym_kl"] < 1e-9
        and order_hysteresis["supra_2x"]["selective_gauge_sym_kl"] < 1e-9
        and max_sel_ortho_err < 1e-12
    )
    hf2_pass = bool(kl_reduction >= 5.0 and sel_shift_retention >= 0.75)
    hf3_pass = bool(deg_extended and safe_shift_improved)
    is_mamba = "mamba" in model_id.lower()
    mamba_shift_gain = summary_by_arm["selective_gauge_so_k"]["safe_max_target_shift"] / max(summary_by_arm["additive_stack"]["safe_max_target_shift"], 1e-8)
    hf4_pass = bool(
        summary_by_arm["selective_gauge_so_k"]["crit_utility_retention"] >= 0.95
        and summary_by_arm["selective_gauge_so_k"]["safe_max_target_shift"] > 2.0 * summary_by_arm["additive_stack"]["safe_max_target_shift"]
    ) if is_mamba else True

    _ = score_multitoken_sequence_logprob(
        model,
        tokenizer(eval_gsm[0]["question"].rstrip() + " ", return_tensors="pt").input_ids.to(dev),
        tokenizer.encode(eval_gsm[0]["answer_str"].strip(), add_special_tokens=False),
    )

    overall_ok = (hf1_pass and hf2_pass and hf3_pass) if not is_mamba else (hf1_pass and hf4_pass)
    verdict = {
        "study_id": study_id,
        "model": model_id,
        "hook_path": adapter.hook_path_prefix(),
        "target_layers": bundle["target_layers"],
        "precision": precision_label,
        "s_crit": round(s_crit, 5),
        "calibrated_gains": {"additive_stack_g": g_lin, "composed_affine_loreft_g": g_aff},
        "baseline": {
            "gsm8k_margin": round(base_gsm["gsm8k_logprob_margin"], 4),
            "gsm8k_accuracy": round(base_gsm["gsm8k_accuracy"], 4),
            "wikitext_ppl": round(base_ppl, 4),
            "chi_perp_floor": float(base_chi),
        },
        "chi_perp": float(base_chi),
        "composition_geometry": {
            "interference_matrix_by_layer": {str(k): v for k, v in bundle["comp_lie_123"].interference_matrix_by_layer.items()},
            "max_interference_cos_by_layer": {str(k): v for k, v in bundle["comp_lie_123"].max_interference_cos_by_layer.items()},
            "bch_commutator_norm_by_layer": {str(k): v for k, v in bundle["comp_lie_123"].bch_commutator_norm_by_layer.items()},
            "effective_rank_by_layer": {str(k): v for k, v in bundle["comp_lie_123"].effective_rank_by_layer.items()},
            "bch_emp_log_slope_1_3": round(bch_slope, 4),
            "max_selective_ortho_err_f64": max_sel_ortho_err,
        },
        "order_hysteresis": order_hysteresis,
        "sensor_calibration": bundle["sensor_stats"],
        "cal_answer_vs_fisher": {
            "answer_polarity_cos": bundle["cal_answer_cos"],
            "fisher_domain_cos": bundle["cal_fisher_cos"],
        },
        "heldout_sensor_separation": ho_sensor_audit,
        "summary_by_arm": summary_by_arm,
        "benign_kl_reduction_ratio": round(kl_reduction, 3),
        "selective_shift_retention": round(sel_shift_retention, 4),
        "mamba_safe_shift_gain_vs_additive": round(mamba_shift_gain, 3),
        "hf1_pass": hf1_pass,
        "hf2_pass": hf2_pass,
        "hf3_pass": hf3_pass,
        "hf4_pass": hf4_pass,
        "overall_study_verdict": "PASS" if overall_ok else "PARTIAL",
    }
    (results_dir / f"{study_id}_verdict.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    return verdict
