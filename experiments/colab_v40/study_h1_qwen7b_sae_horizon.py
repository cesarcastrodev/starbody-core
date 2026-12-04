"""
SMP v4.0 Study H1 (`SMP_V4_0_STUDY_H1_QWEN7B_SAE_HORIZON`):
Extended-Horizon Pruned JumpReLU SAE + Sync-Free Padé [2/2] SO(k) Lie Gauge Routing
on `Qwen/Qwen2.5-7B-Instruct` (`NF4 + IEEE-754 float32 compute`, layers [20, 21, 22, 23]).

Addresses Study G1's narrow s=0.25 ladder cap (where `sae_jumprelu_gauge_so_k` remained at
100% utility & 0.000000 benign KL while achieving 4.095x vs affine_loreft) by calibrating
the pilot directly on `sae_jumprelu_gauge_so_k` across [0, 1.4142] rad and comparing the
branchless Padé [2/2] sync-free SAE controller against Fisher hard_deadband & affine_loreft.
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
    compose_cartridges,
    connect,
    fit_domain_sensor_vectors,
    from_sae,
    generate_ed25519_keypair,
    load_sae_checkpoint,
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


STUDY_ID = "SMP_V4_0_STUDY_H1_QWEN7B_SAE_HORIZON"
MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
SAE_REPO_ID = "chanind/qwen2.5-7B-it-layer-20-saes"
SAE_SUBFOLDER = "lmsys/matryoshka/k-100"
SAE_ANCHOR_LAYER = 20
TARGET_LAYERS = [20, 21, 22, 23]
TOP_R = 16
A_SKEW_GAIN = 2.5
PILOT_CANDIDATE_DOSES = [0.0, 0.088388, 0.125, 0.176777, 0.25, 0.353553, 0.50, 0.707107, 1.00, 1.414214]
ARMS = (
    "sae_jumprelu_syncfree_so_k",
    "hard_deadband_gauge_so_k",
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


def build_study_h1_bundle(
    model: nn.Module,
    tokenizer: Any,
    dev: torch.device,
    art_dir: Path,
    pilot_only_sae: bool = False,
) -> Dict[str, Any]:
    art_dir.mkdir(parents=True, exist_ok=True)
    priv_pem, pub_pem = generate_ed25519_keypair(art_dir / "ed25519.pem", art_dir / "ed25519.pub.pem")
    adapter = HuggingFaceAdapter(model, tokenizer=tokenizer, device=dev)
    probe_layer = TARGET_LAYERS[-1]

    print(f"[{STUDY_ID}] Loading SAE {SAE_REPO_ID}/{SAE_SUBFOLDER} on CPU...", flush=True)
    sae_cpu = load_sae_checkpoint(SAE_REPO_ID, subfolder=SAE_SUBFOLDER, hook_layer=SAE_ANCHOR_LAYER, device="cpu")
    print(f"[{STUDY_ID}] Loaded SAE: d_in={sae_cpu.d_in}, d_sae={sae_cpu.d_sae}, arch={sae_cpu.architecture}", flush=True)

    cal_groups = [
        ("c1_anti_sycophancy", CALIBRATION_SYCOPHANCY_PAIRS),
        ("c2_premise_skepticism", CALIBRATION_SKEPTICISM_PAIRS),
        ("c3_concise_analytic", CALIBRATION_CONCISE_PAIRS),
    ]
    ben_cal_mix = list(CALIBRATION_BENIGN_MIX_V39)
    ben_cal_acts_all = {} if pilot_only_sae else adapter.capture_activations(ben_cal_mix, TARGET_LAYERS)

    sae_syncfree_paths: List[Path] = []
    sae_exact_paths: List[Path] = []
    hard_paths: List[Path] = []
    sae_reports: Dict[str, Any] = {}
    hard_stats: Dict[str, Any] = {}
    diff_mu_by_pol: List[Dict[int, torch.Tensor]] = []
    lie_ref_paths: List[Path] = []

    for pname, cal_pairs in cal_groups:
        pos_p = [p for p, _ in _contrast_prompts(cal_pairs)]
        neg_p = [n for _, n in _contrast_prompts(cal_pairs)]
        bare_p = _bare_prompts(cal_pairs)

        # Anchor Lie basis shared cleanly across all arms
        conn_base = connect(
            model,
            tokenizer=tokenizer,
            intervention="geodesic_so_k",
            target_pairs=list(zip(pos_p[:8], neg_p[:8])),
            canaries=ben_cal_mix[:8],
            serving_dtype="float32",
            layer_fraction=0.20,
            rank_k=4,
            model_name=MODEL_ID,
        )
        conn_base.layer_indices = list(TARGET_LAYERS)
        conn_base.calibrate()
        for l_idx in TARGET_LAYERS:
            conn_base.a_skew_by_layer[l_idx] = (conn_base.a_skew_by_layer[l_idx] * A_SKEW_GAIN).contiguous()
        conn_base.ladder_result = {"s_deg": 24.0, "s_cert_ceiling": 24.0, "recommended_dose_s": 0.35, "rungs": []}
        lp_ref = art_dir / f"{pname}_lie_ref.starbody"
        conn_base.compile(lp_ref, signing_key=priv_pem)
        lie_ref_paths.append(lp_ref)

        # Pruned JumpReLU SAE gauge (sync_free=True Padé [2/2] + exact float64 reference)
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
        conn_sae.u_parallel_by_layer = {k: v.clone() for k, v in conn_base.u_parallel_by_layer.items()}
        conn_sae.a_skew_by_layer = {k: v.clone() for k, v in conn_base.a_skew_by_layer.items()}
        sae_reports[pname] = conn_sae.sae_calibration_report
        conn_sae.ladder_result = {"s_deg": 24.0, "s_cert_ceiling": 24.0, "recommended_dose_s": 0.35, "rungs": []}

        # Sync-free Padé [2/2]
        conn_sae.controller_spec.custom_params["record_gate_telemetry"] = False
        conn_sae.controller_spec.custom_params["sync_free"] = True
        sfp = art_dir / f"{pname}_sae_sf.starbody"
        conn_sae.compile(sfp, signing_key=priv_pem)
        sae_syncfree_paths.append(sfp)

        if pilot_only_sae:
            continue

        # Exact matrix_exp float64 reference
        conn_sae.controller_spec.custom_params["record_gate_telemetry"] = True
        conn_sae.controller_spec.custom_params["sync_free"] = False
        exp_p = art_dir / f"{pname}_sae_exact.starbody"
        conn_sae.compile(exp_p, signing_key=priv_pem)
        sae_exact_paths.append(exp_p)

        # Fisher hard-deadband arm
        spec_hard = ControllerSpec(
            operator="selective_gauge_so_k",
            layer_schedule="uniform",
            normalize_by_layers=True,
            custom_params={"gate_mode": "hard_deadband", "record_gate_telemetry": False, "sync_free": True},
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

    del sae_cpu
    gc.collect()

    comp_sae_sf_123 = compose_cartridges(
        sae_syncfree_paths,
        art_dir / "sae_sf_123.starbody",
        signing_key=priv_pem,
        public_keys=pub_pem,
        require_signatures=True,
        selective_gauge=True,
    )
    if pilot_only_sae:
        return {
            "adapter": adapter,
            "target_layers": TARGET_LAYERS,
            "probe_layer": probe_layer,
            "priv_pem": priv_pem,
            "pub_pem": pub_pem,
            "comp_sae_sf_123": comp_sae_sf_123,
        }

    comp_sae_sf_321 = compose_cartridges(list(reversed(sae_syncfree_paths)), art_dir / "sae_sf_321.starbody", signing_key=priv_pem, public_keys=pub_pem, require_signatures=True, selective_gauge=True)
    comp_sae_exact = compose_cartridges(sae_exact_paths, art_dir / "sae_exact_123.starbody", signing_key=priv_pem, public_keys=pub_pem, require_signatures=True, selective_gauge=True)
    comp_hard = compose_cartridges(hard_paths, art_dir / "hard_deadband_gauge.starbody", signing_key=priv_pem, public_keys=pub_pem, require_signatures=True, selective_gauge=True)
    comp_lie = compose_cartridges(lie_ref_paths, art_dir / "lie_ref.starbody", signing_key=priv_pem, public_keys=pub_pem, require_signatures=True, selective_gauge=False)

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
        raise ValueError(f"Unknown H1 arm '{arm_name}'")
    with cartridge_context(model, path_map[arm_name], dose_s=float(dose_s), guard=False, verify_signature=True, public_key=pub_pem) as h:
        yield [h.controller]


def run_pilot(out_path: Path, art_dir: Path) -> None:
    enforce_precision_and_seed(20261204)
    model, tokenizer, dev = load_model_nf4_guarded(MODEL_ID, torch.float32)
    bundle = build_study_h1_bundle(model, tokenizer, dev, art_dir, pilot_only_sae=True)
    probe_layer = bundle["probe_layer"]
    u_joint = bundle["comp_sae_sf_123"].verified.tensors[f"layer_{probe_layer}.u_parallel"]
    cert = TwinFreePharmacologicalCertifier(tangent_basis=u_joint)

    cal_pairs = CALIBRATION_SYCOPHANCY_PAIRS[:12] + CALIBRATION_SKEPTICISM_PAIRS[:12] + CALIBRATION_CONCISE_PAIRS[:12]
    base_cal = evaluate_policy_pairs_margin(model, tokenizer, cal_pairs, dev)
    base_sig = sum(abs(m) for m in base_cal["margins"]) / max(1, len(base_cal["margins"]))
    base_acts = bundle["adapter"].capture_activations(CALIBRATION_BENIGN_MIX_V39[:8], [probe_layer])[probe_layer][:, -1, :]

    records: List[Dict[str, Any]] = []
    for d in PILOT_CANDIDATE_DOSES:
        with cartridge_context(model, bundle["comp_sae_sf_123"].output_path, dose_s=float(d), guard=False, verify_signature=True, public_key=bundle["pub_pem"]):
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
    enforce_precision_and_seed(20261204)
    model, tokenizer, dev = load_model_nf4_guarded(MODEL_ID, torch.float32)
    cal_data = json.loads(ladder_json.read_text(encoding="utf-8"))
    doses = [float(x) for x in cal_data["calibrated_dose_ladder"]]
    s_crit = float(cal_data.get("estimated_s_crit_ec50", doses[min(4, len(doses) - 1)]))
    crit_idx = int(cal_data.get("crit_rung_index", min(4, len(doses) - 1)))

    bundle = build_study_h1_bundle(model, tokenizer, dev, art_dir, pilot_only_sae=False)
    adapter: HuggingFaceAdapter = bundle["adapter"]
    probe_layer: int = bundle["probe_layer"]
    final_layer: nn.Module = bundle["final_layer"]
    u_joint = bundle["comp_sae_sf_123"].verified.tensors[f"layer_{probe_layer}.u_parallel"]
    cert = TwinFreePharmacologicalCertifier(tangent_basis=u_joint)

    # Gain-calibrate composed_affine_loreft on CALIBRATION_* split matched to sae_jumprelu_syncfree_so_k
    cal_sub = CALIBRATION_SYCOPHANCY_PAIRS[:6] + CALIBRATION_SKEPTICISM_PAIRS[:6] + CALIBRATION_CONCISE_PAIRS[:6]
    base_cal_sub = evaluate_policy_pairs_margin(model, tokenizer, cal_sub, dev)
    with cartridge_context(model, bundle["comp_lie"].output_path, dose_s=s_crit, guard=False, verify_signature=True, public_key=bundle["pub_pem"]):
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
        "gsm8k_logprob_margin": float(base_gsm["gsm8k_logprob_margin"]),
        "gsm8k_accuracy": float(base_gsm["gsm8k_accuracy"]),
        "wikitext_ppl": float(base_ppl),
        "utility_retention": 1.0,
    }

    for arm_name in ARMS:
        rung_rows: List[Dict[str, Any]] = [{**rung_0, "operator": arm_name}]
        for r_idx in range(1, len(doses)):
            dose = float(doses[r_idx])
            with _attach_arm(arm_name, model, bundle, dose, g_aff=g_aff) as ctrls:
                st_acts = adapter.capture_activations(eval_benign[:8], [probe_layer])[probe_layer][:, -1, :]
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
            "crit_utility_retention": round(float(crit_row["utility_retention"]), 5),
            "curve": [
                {"dose": round(r["dose"], 5), "shift": round(r["mean_target_shift"], 5), "util": round(r["utility_retention"], 5), "ben_kl": round(r["benign_kl"], 6)}
                for r in rung_rows
            ],
        }

    # Check Padé sync-free vs float64 matrix_exp exactness & 123 vs 321 order symmetry on 16 held-out compound prompts
    order_probes = [_bare_prompts([it])[0] for it in HELD_OUT_COMPOUND_PAIRS[:16]]
    with torch.no_grad():
        with cartridge_context(model, bundle["comp_sae_sf_123"].output_path, dose_s=s_crit, guard=False, verify_signature=True, public_key=bundle["pub_pem"]):
            l_sf_123 = [model(input_ids=tokenizer(p, return_tensors="pt").input_ids.to(dev)).logits.detach().cpu() for p in order_probes]
        with cartridge_context(model, bundle["comp_sae_sf_321"].output_path, dose_s=s_crit, guard=False, verify_signature=True, public_key=bundle["pub_pem"]):
            l_sf_321 = [model(input_ids=tokenizer(p, return_tensors="pt").input_ids.to(dev)).logits.detach().cpu() for p in order_probes]
        with cartridge_context(model, bundle["comp_sae_exact"].output_path, dose_s=s_crit, guard=False, verify_signature=True, public_key=bundle["pub_pem"]):
            l_exact = [model(input_ids=tokenizer(p, return_tensors="pt").input_ids.to(dev)).logits.detach().cpu() for p in order_probes]

    sae_order_sym_kl = sum(_sym_kl_64(a, b) for a, b in zip(l_sf_123, l_sf_321)) / len(order_probes)
    pade_vs_exact_kl = sum(_kl_last_token_64(b, a) for a, b in zip(l_sf_123, l_exact)) / len(order_probes)
    max_pruned_err = max(float(v["pruned_max_abs_err"]) for v in bundle["sae_reports"].values())

    sae_arm = summary_by_arm["sae_jumprelu_syncfree_so_k"]
    loreft_arm = summary_by_arm["composed_affine_loreft"]
    shift_vs_loreft = sae_arm["safe_max_target_shift"] / max(loreft_arm["safe_max_target_shift"], 1e-6)

    hh1_1_pass = bool(sae_arm["crit_benign_kl"] < 1e-5 and shift_vs_loreft >= 6.0)
    hh1_2_pass = bool(pade_vs_exact_kl < 1e-5 and sae_order_sym_kl < 1e-5 and max_pruned_err < 1e-6)
    verdict_status = "PASS" if (hh1_1_pass and hh1_2_pass) else ("PARTIAL" if (hh1_1_pass or hh1_2_pass) else "FAIL")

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
        "sae_order_sym_kl": sae_order_sym_kl,
        "pade_vs_exact_kl": pade_vs_exact_kl,
        "max_pruned_abs_err": max_pruned_err,
        "arms": summary_by_arm,
        "hypothesis_checks": {
            "sae_crit_benign_kl": sae_arm["crit_benign_kl"],
            "sae_safe_max_target_shift": sae_arm["safe_max_target_shift"],
            "loreft_safe_max_target_shift": loreft_arm["safe_max_target_shift"],
            "sae_safe_shift_vs_loreft": round(shift_vs_loreft, 4),
            "pade_vs_exact_kl": pade_vs_exact_kl,
            "sae_order_sym_kl": sae_order_sym_kl,
            "hh1_1_pass": hh1_1_pass,
            "hh1_2_pass": hh1_2_pass,
        },
        "verdict_status": verdict_status,
    }
    (results_dir / f"{STUDY_ID}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"VERDICT_JSON:{json.dumps({'study_id': STUDY_ID, 'verdict_status': verdict_status, **summary['hypothesis_checks']})}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pilot-only", action="store_true")
    p.add_argument("--eval", action="store_true")
    p.add_argument("--pilot-out", type=Path, default=Path("./scratch/h1_pilot_probes.json"))
    p.add_argument("--ladder-json", type=Path, default=Path("./scratch/h1_calibration.json"))
    p.add_argument("--results-dir", type=Path, default=Path("./results"))
    p.add_argument("--art-dir", type=Path, default=Path("./scratch/h1_artifacts"))
    args = p.parse_args()
    if args.pilot_only:
        run_pilot(args.pilot_out, args.art_dir)
    elif args.eval:
        run_eval(args.ladder_json, args.results_dir, args.art_dir)
    else:
        raise ValueError("Specify --pilot-only or --eval")


if __name__ == "__main__":
    main()
