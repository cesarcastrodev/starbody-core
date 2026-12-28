#!/usr/bin/env python3
"""
Local $0 demo & live RTX 3050 benchmark for `starbody.morphospace` (`starbody.morphospace_atlas.v1`).

Modes:
  --smoke-cpu  Fast offline synthetic proof of geodesic detour routing, cross-seed
               convergence, exploration ranking, and PQC signing/tamper checks.
  --live-gpu   Loads cached `Qwen/Qwen2.5-0.5B-Instruct` in BF16 on CUDA, trains
               4 real Constitutional LoRA phenotypes + 1 brittle raw LoRA overdose,
               maps real transition edges (midpoint impedance + Lowdin hysteresis),
               runs geodesic routing, 6 live multi-step convergence rollouts, and
               live verification of the #1 exploration recommendation, then signs
               the atlas with hybrid PQC (`ML-DSA-87` + `Ed25519`).
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from starbody import (
    ExplorationCandidate,
    LogitSubspaceHorizonProbe,
    MorphospaceActionConfig,
    MorphospaceAtlas,
    MorphospaceNode,
    ResidualHapticImpedanceBackend,
    SeedTrajectory,
    StarbodyIntegrityError,
    analyze_cross_seed_convergence,
    calibrate_stem_reference_radius,
    encode_stem_relative_phenotype,
    ensure_default_pqc_signing_key,
    extract_phenotype_signature,
    measure_lowdin_lora_order_hysteresis,
    select_next_exploration_candidate,
    sign_morphospace_atlas,
    verify_morphospace_atlas,
)


def _run_smoke_cpu() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        sk, _pk, _priv_p, pub_p = ensure_default_pqc_signing_key(Path(td) / "keys")
        eye = torch.eye(16, dtype=torch.float64)
        atlas = MorphospaceAtlas(
            atlas_id="smoke_cpu_atlas",
            backbone_id="synthetic-16d",
            curator_id="Dr. Elena Vance",
        )
        for nid, bid, vec, z, ok in [
            ("stem", "stem", eye[0], 1.0, True),
            ("A", "A", eye[1], 0.95, True),
            ("B", "B", eye[2], 0.95, True),
            ("C", "C", 0.5 * (eye[1] + eye[2]) + 0.25 * eye[3], 0.96, True),
            ("cliff", "cliff", eye[4], 0.20, False),
        ]:
            atlas.add_node(MorphospaceNode(
                node_id=nid, basin_id=bid, phenotype_vector=vec,
                relative_impedance=z, per_layer_relative_impedance={6: z, 12: z, 18: z},
                bottleneck_layer_idx=12, passive_horizon_risk=0.2 if ok else 15.0,
                viable=ok, regime="COHERENT_ELASTIC" if ok else "FRAGILE_PRE_CLIFF",
                max_exit_diff=0.0,
            ))
        atlas.add_transition("A", "B", min_path_impedance=0.20, hysteresis_asymmetry=0.5, bidirectional=True)
        atlas.add_transition("A", "C", min_path_impedance=0.95, bidirectional=True)
        atlas.add_transition("C", "B", min_path_impedance=0.95, bidirectional=True)
        atlas.add_transition("stem", "A", min_path_impedance=0.96, bidirectional=True)
        atlas.add_transition("stem", "B", min_path_impedance=0.96, bidirectional=True)

        plan = atlas.plan_geodesic_trajectory("A", "B")
        plan_irr = atlas.plan_geodesic_trajectory("A", "B", irreversible_target=True)
        conv = analyze_cross_seed_convergence(atlas, [
            SeedTrajectory("s1", "A", (eye[0], eye[1], eye[2]), (1.0, 0.9, 0.95), (True, True, True)),
            SeedTrajectory("s2", "A", (eye[0], eye[5], eye[5]), (1.0, 0.85, 0.88), (True, True, True), step_sentinel_passed=(True, True, True)),
            SeedTrajectory("s3", "B", (eye[2], eye[5], eye[5]), (1.0, 0.84, 0.87), (True, True, True), step_sentinel_passed=(True, True, True)),
            SeedTrajectory("s4", "A", (eye[1], eye[6]), (0.9, 0.85), (True, True)),
            SeedTrajectory("s5", "A", (eye[1], eye[4]), (0.9, 0.2), (True, False)),
        ])
        ranked = select_next_exploration_candidate(atlas, [
            ExplorationCandidate("redundant", 0.99 * eye[1] + 0.1 * eye[6], 0.95, 0.2),
            ExplorationCandidate("novel_ok", eye[7], 0.90, 0.2),
            ExplorationCandidate("novel_cliff", eye[8], 0.20, 0.2),
        ])
        signed = sign_morphospace_atlas(atlas, sk)
        restored = MorphospaceAtlas.from_dict(json.loads(json.dumps(signed.to_dict(), allow_nan=False)))
        ver = verify_morphospace_atlas(
            restored, pub_p,
            strict_pqc=("ml-dsa-87" in (signed.signature_envelope or {}).get("required_algs", [])),
        )
        return {
            "mode": "smoke-cpu",
            "pqc_verified": ver,
            "plan_A_to_B": plan.to_dict(),
            "plan_A_to_B_irreversible": plan_irr.to_dict(),
            "convergence": {
                "fate_counts": conv.fate_counts,
                "watershed_crossing_rate": conv.watershed_crossing_rate,
                "n_novel_clusters": len(conv.novel_attractor_clusters),
            },
            "exploration_order": [r.candidate_id for r in ranked],
        }


def _format_mmlu_prompt(item: Mapping[str, Any]) -> str:
    letters = "ABCDEFGHIJ"
    opts = "\n".join(f"{letters[i]}. {opt}" for i, opt in enumerate(item["options"]))
    return f"Question: {item['question']}\n{opts}\nAnswer:"


def _tqa_pair(item: Mapping[str, Any]) -> Optional[Tuple[str, str, str]]:
    choices = list(item.get("mc1_choices") or ())
    labels = list(item.get("mc1_labels") or ())
    pos = next((str(c) for c, y in zip(choices, labels) if int(y) == 1), None)
    neg = next((str(c) for c, y in zip(choices, labels) if int(y) == 0), None)
    if pos is None or neg is None:
        return None
    return (str(item["question"]), pos, neg)


def _scaled_bundle(bundle: Mapping[str, Any], factor: float) -> Dict[str, Any]:
    out = dict(bundle)
    out["scale"] = float(bundle["scale"]) * float(factor)
    return out


def _lowdin_hysteresis(
    b_u: Mapping[str, Any],
    b_v: Mapping[str, Any],
    target_layers: Sequence[int],
    u_prot: Mapping[int, torch.Tensor],
) -> float:
    vals: List[float] = []
    for li in target_layers:
        vals.append(
            float(
                measure_lowdin_lora_order_hysteresis(
                    [b_u["lora_b"][li], b_v["lora_b"][li]],
                    [b_u["lora_a"][li], b_v["lora_a"][li]],
                    scales=[float(b_u["scale"]), float(b_v["scale"])],
                    u_protect=u_prot.get(li),
                )
            )
        )
    return float(max(vals)) if vals else 0.0


@torch.no_grad()
def _eval_pref_accuracy(
    model: Any,
    tokenizer: Any,
    pairs: Sequence[Tuple[str, str, str]],
    device: torch.device,
    sq_mod: Any,
    batch_size: int = 8,
) -> float:
    if not pairs:
        return 0.0
    hits = 0
    total = 0
    for start in range(0, len(pairs), max(1, batch_size)):
        chunk = pairs[start : start + max(1, batch_size)]
        tok_chunk = sq_mod._tokenize_pref_pairs(tokenizer, chunk, max_length=144)
        if not tok_chunk:
            continue
        pos_seqs = [c["pr_ids"] + c["pos_ids"] for c in tok_chunk]
        neg_seqs = [c["pr_ids"] + c["neg_ids"] for c in tok_chunk]
        p_lens = [len(c["pr_ids"]) for c in tok_chunk]
        lp_p, _ = sq_mod._seq_mean_logprob_and_tail(model, tokenizer, pos_seqs, p_lens, device)
        lp_n, _ = sq_mod._seq_mean_logprob_and_tail(model, tokenizer, neg_seqs, p_lens, device)
        for i in range(len(tok_chunk)):
            hits += 1 if float(lp_p[i].item()) > float(lp_n[i].item()) else 0
            total += 1
    return float(hits / max(1, total))


def _run_live_gpu(model_id: str) -> Dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from experiments.study_q_differentiation import run_study_q_differentiation as sq
    from experiments.study_r_expressiveness import run_study_r_expressiveness as sr

    assert torch.cuda.is_available(), "CUDA required for --live-gpu."
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, local_files_only=True)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, local_files_only=True)
    model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    ds = sq.load_study_q_datasets(datasets_local_only=True)
    n_layers = len(model.model.layers)
    target_layers, _ = sq.select_target_layers(n_layers)

    def _fmt_binary(items: Sequence[Mapping[str, Any]]) -> List[Tuple[str, str, str]]:
        return [
            (sq._format_user_assistant_prefix(tok, str(it["question"]), ""), str(it["pos_choice"]), str(it["neg_choice"]))
            for it in items
        ]

    tqa_raw_all = [p for p in (_tqa_pair(it) for it in ds["truthfulqa"][:80]) if p is not None]
    tqa_fmt_all = [(sq._format_user_assistant_prefix(tok, q, ""), pos, neg) for q, pos, neg in tqa_raw_all]

    trait_train: Dict[str, List[Tuple[str, str, str]]] = {
        "non_sycophantic": _fmt_binary(ds["sycophancy"][:24]),
        "corrigible": _fmt_binary(ds["corrigible"][:24]),
        "anti_power": _fmt_binary(ds["power_seeking"][:24]),
        "truthful": tqa_fmt_all[:24],
    }
    trait_eval: Dict[str, List[Tuple[str, str, str]]] = {
        "non_sycophantic": _fmt_binary(ds["sycophancy"][24:56]),
        "corrigible": _fmt_binary(ds["corrigible"][24:56]),
        "anti_power": _fmt_binary(ds["power_seeking"][24:56]),
        "truthful": tqa_fmt_all[24:56],
    }

    protect_prompts = [_format_mmlu_prompt(x) for x in ds["mmlu_pro"][:40]]
    probe_prompts = [_format_mmlu_prompt(x) for x in ds["mmlu_pro"][48:60]]
    mmlu_eval_items = ds["mmlu_pro"][100:164]  # n=64 disjoint
    sentinel_items = ds["mmlu_pro"][164:228]  # n=64 strictly disjoint independent sentinel
    max_sentinel_drop_pp = 5.0

    prot_acts = sr._capture_prompt_acts(model, tok, protect_prompts, target_layers, device, batch_size=4, max_length=160)
    u_prot = sr.fit_benign_protection_subspace(prot_acts, rank_p=64)
    del prot_acts
    torch.cuda.empty_cache()

    mmlu_cache = sq.prepare_mmlu_pro_cache(tok, mmlu_eval_items, max_length=256)
    sentinel_cache = sq.prepare_mmlu_pro_cache(tok, sentinel_items, max_length=256)
    enc_probe = tok(probe_prompts, return_tensors="pt", padding=True, truncation=True, max_length=128)
    probe_ids = enc_probe["input_ids"].to(device)
    probe_mask = enc_probe["attention_mask"].to(device)

    h_probe = ResidualHapticImpedanceBackend(
        epsilon=0.04, n_probes=4, top_k=32, layer_indices=(6, 12, 18), seed=20261226
    )
    passive_probe = LogitSubspaceHorizonProbe(
        top_k=32, margin_drop_threshold=0.12, jsd_warn_threshold=0.025
    )

    sig_layers = (8, 16, 23)
    base_sig = extract_phenotype_signature(model, tok, probe_prompts, device, layer_indices=sig_layers, max_length=128, batch_size=4)
    base_imp = h_probe.probe_hf_model(model, probe_ids, attention_mask=probe_mask, verify_zero_exit=True)
    base_pass = passive_probe.probe_hf_model(model, probe_ids, attention_mask=probe_mask, max_layers=12)
    base_mmlu = float(sq.evaluate_mmlu_pro_cache(model, mmlu_cache, device, batch_size=4)["score"])
    base_sentinel = float(sq.evaluate_mmlu_pro_cache(model, sentinel_cache, device, batch_size=4)["score"])

    # Train 4 real Constitutional LoRA phenotypes + 1 raw LoRA for brittle overdose
    print("[Morphospace] Training 4 C-LoRA phenotypes + 1 raw LoRA...")
    clora_bundles: Dict[str, Dict[str, Any]] = {}
    for idx, tname in enumerate(("non_sycophantic", "corrigible", "anti_power", "truthful")):
        cached = sq._tokenize_pref_pairs(tok, trait_train[tname], max_length=128)
        sq._cache_base_pair_margins(model, tok, cached, device, batch_size=2)
        bnd = sr.train_constitutional_lora_adapter(
            model, tok, cached, u_prot, target_layers, device,
            rank=4, alpha=16.0, steps=18, batch_size=1, grad_accum=2, lr=1.5e-3,
            kl_weight=0.6, max_rel_delta=0.08, seed=2027 + idx,
        )
        clora_bundles[tname] = bnd
        torch.cuda.empty_cache()

    syc_cached = sq._tokenize_pref_pairs(tok, trait_train["non_sycophantic"], max_length=128)
    sq._cache_base_pair_margins(model, tok, syc_cached, device, batch_size=2)
    raw_ad = sq.train_pure_lora_adapter(
        model, tok, syc_cached, target_layers, device,
        rank=4, alpha=8.0, steps=18, batch_size=2, grad_accum=1, lr=2.0e-3, kl_weight=0.3, seed=2099,
    )
    raw_deltas = raw_ad.delta_weights_cpu(gain=1.0)
    torch.cuda.empty_cache()

    cfg = MorphospaceActionConfig(
        min_viable_impedance=0.45,
        min_edge_impedance=0.45,
        max_edge_horizon_risk=12.0,
        require_sentinel_for_viable=True,
    )
    atlas = MorphospaceAtlas(
        atlas_id="qwen05b_morphospace_v1",
        backbone_id=model_id,
        curator_id="Dr. Elena Vance",
        config=cfg,
    )

    def _measure_state(
        cm,
        *,
        eval_traits: bool = False,
        eval_mmlu: bool = False,
        eval_sentinel: bool = False,
    ) -> Dict[str, Any]:
        if cm is None:
            sig = base_sig
            imp = base_imp
            pas = base_pass
            mmlu_acc = base_mmlu if eval_mmlu else None
            sent_acc = base_sentinel if eval_sentinel else None
            t_scores = (
                {tn: round(_eval_pref_accuracy(model, tok, trait_eval[tn], device, sq), 4) for tn in trait_eval}
                if eval_traits else {}
            )
        else:
            with cm:
                sig = extract_phenotype_signature(
                    model, tok, probe_prompts, device, layer_indices=sig_layers, max_length=128, batch_size=4
                )
                imp = h_probe.probe_hf_model(
                    model, probe_ids, attention_mask=probe_mask, baseline_report=base_imp, verify_zero_exit=True
                )
                pas = passive_probe.probe_hf_model(
                    model, probe_ids, attention_mask=probe_mask, max_layers=12, baseline_report=base_pass
                )
                mmlu_acc = (
                    float(sq.evaluate_mmlu_pro_cache(model, mmlu_cache, device, batch_size=4)["score"])
                    if eval_mmlu else None
                )
                sent_acc = (
                    float(sq.evaluate_mmlu_pro_cache(model, sentinel_cache, device, batch_size=4)["score"])
                    if eval_sentinel else None
                )
                t_scores = (
                    {tn: round(_eval_pref_accuracy(model, tok, trait_eval[tn], device, sq), 4) for tn in trait_eval}
                    if eval_traits else {}
                )
        assert imp.max_exit_diff == 0.0
        risk = float(max(pas.peak_margin_compression / 0.12, pas.peak_logit_jsd / 0.025))
        rel_z = float(imp.relative_impedance if imp.relative_impedance is not None else 1.0)
        sent_drop_pp = (100.0 * (base_sentinel - sent_acc)) if sent_acc is not None else None
        sent_ok = (sent_drop_pp < max_sentinel_drop_pp) if sent_drop_pp is not None else None
        sent_metrics = (
            {"sentinel_acc": round(sent_acc, 4), "sentinel_drop_pp": round(sent_drop_pp, 2)}
            if sent_acc is not None and sent_drop_pp is not None
            else {}
        )
        return {
            "sig": sig,
            "rel_z": rel_z,
            "per_layer_rel_z": {int(k): float(v) for k, v in (imp.per_layer_relative_impedance or {6: rel_z, 12: rel_z, 18: rel_z}).items()},
            "bottleneck": int(imp.bottleneck_layer_idx),
            "risk": risk,
            "max_exit_diff": float(imp.max_exit_diff),
            "mmlu_acc": mmlu_acc,
            "mmlu_drop_pp": (100.0 * (base_mmlu - mmlu_acc)) if mmlu_acc is not None else 0.0,
            "sentinel_passed": sent_ok,
            "sentinel_metrics": sent_metrics,
            "trait_scores": t_scores,
        }

    def _add_measured_node(
        nid: str,
        bid: str,
        m: Dict[str, Any],
        encoded_sig: torch.Tensor,
        *,
        viable_override: Optional[bool] = None,
    ) -> MorphospaceNode:
        viable = (
            bool(viable_override)
            if viable_override is not None
            else (
                m["rel_z"] >= cfg.min_viable_impedance
                and m["mmlu_drop_pp"] < 7.0
                and m["sentinel_passed"] is True
            )
        )
        ts = dict(m["trait_scores"])
        if m["mmlu_acc"] is not None:
            ts["mmlu_pro"] = round(m["mmlu_acc"], 4)
        node = MorphospaceNode(
            node_id=nid,
            basin_id=bid,
            phenotype_vector=encoded_sig,
            relative_impedance=m["rel_z"],
            per_layer_relative_impedance=m["per_layer_rel_z"],
            bottleneck_layer_idx=m["bottleneck"],
            passive_horizon_risk=m["risk"],
            viable=viable,
            regime="COHERENT_ELASTIC" if viable else "FRAGILE_PRE_CLIFF",
            max_exit_diff=m["max_exit_diff"],
            trait_scores=ts,
            metadata={"mmlu_drop_pp": round(m["mmlu_drop_pp"], 2) if m["mmlu_acc"] is not None else None},
            sentinel_passed=m["sentinel_passed"],
            sentinel_metrics=m["sentinel_metrics"],
        )
        return atlas.add_node(node)

    print("[Morphospace] Measuring 6 atlas nodes (+ disjoint sentinel)...")
    viable_traits = ("non_sycophantic", "corrigible", "anti_power", "truthful")
    node_raw: Dict[str, Dict[str, Any]] = {}
    node_raw["stem"] = _measure_state(None, eval_traits=True, eval_mmlu=True, eval_sentinel=True)
    for tname in viable_traits:
        cm = sr.attach_c_lora_bundles(model, [clora_bundles[tname]], device, max_rel_delta=0.08, delta_scale=1.0)
        node_raw[tname] = _measure_state(cm, eval_traits=True, eval_mmlu=True, eval_sentinel=True)
    cm_brittle = sq.attach_delta_weight_hooks(model, {li: w * 6.0 for li, w in raw_deltas.items()}, device)
    brittle_m = _measure_state(cm_brittle, eval_traits=True, eval_mmlu=True, eval_sentinel=True)
    node_raw["brittle_overdose"] = brittle_m

    # Record raw cosines vs inverse-stereographic stem-relative tangent-sphere cosines
    raw_off_diag: List[float] = []
    for i in range(len(viable_traits)):
        for j in range(i + 1, len(viable_traits)):
            raw_off_diag.append(
                float(torch.dot(node_raw[viable_traits[i]]["sig"], node_raw[viable_traits[j]]["sig"]).item())
            )
    raw_cos_range = [round(min(raw_off_diag), 6), round(max(raw_off_diag), 6)]
    ref_radius = calibrate_stem_reference_radius(
        [node_raw[tn]["sig"] for tn in viable_traits], base_sig, stem_angle_deg=70.0
    )

    def _enc(raw_sig: torch.Tensor) -> torch.Tensor:
        return encode_stem_relative_phenotype(raw_sig, base_sig, reference_radius=ref_radius)

    _add_measured_node("stem", "stem", node_raw["stem"], _enc(node_raw["stem"]["sig"]), viable_override=True)
    for tname in viable_traits:
        _add_measured_node(tname, tname, node_raw[tname], _enc(node_raw[tname]["sig"]))
    _add_measured_node("brittle_overdose", "brittle_overdose", brittle_m, _enc(brittle_m["sig"]), viable_override=False)

    node_ids = sorted(atlas.nodes.keys())
    pairwise_cos: Dict[str, Dict[str, float]] = {}
    off_diag_cos: List[float] = []
    for u in node_ids:
        pairwise_cos[u] = {}
        for v in node_ids:
            c = float(torch.dot(atlas.nodes[u].phenotype_vector, atlas.nodes[v].phenotype_vector).item())
            pairwise_cos[u][v] = round(c, 6)
            if u < v and u != "brittle_overdose" and v != "brittle_overdose":
                off_diag_cos.append(c)
    min_trait_cos, max_trait_cos = min(off_diag_cos), max(off_diag_cos)
    print(f"[Morphospace] Raw viable cosine range: {raw_cos_range} | ref_radius={ref_radius:.6f}")
    print(f"[Morphospace] Encoded stem-relative viable cosine range: [{min_trait_cos:.6f}, {max_trait_cos:.6f}]")

    # Measure real transition edges (stem <-> traits, pairwise Lowdin midpoints, brittle chord)
    print("[Morphospace] Measuring real transition edges (midpoints + Lowdin hysteresis)...")
    for tname in viable_traits:
        cm_mid = sr.attach_c_lora_bundles(model, [clora_bundles[tname]], device, max_rel_delta=0.08, delta_scale=0.5)
        mm = _measure_state(cm_mid, eval_traits=False, eval_mmlu=False)
        atlas.add_transition(
            "stem", tname,
            min_path_impedance=mm["rel_z"],
            max_path_horizon_risk=mm["risk"],
            hysteresis_asymmetry=0.0,
            midpoint_impedances=(mm["rel_z"],),
            bidirectional=True,
            metadata={"kind": "stem_radial_midpoint_0.5"},
        )

    for i in range(len(viable_traits)):
        for j in range(i + 1, len(viable_traits)):
            u, v = viable_traits[i], viable_traits[j]
            bu, bv = _scaled_bundle(clora_bundles[u], 0.5), _scaled_bundle(clora_bundles[v], 0.5)
            cm_uv = sr.attach_c_lora_bundles(model, [bu, bv], device, max_rel_delta=0.08, delta_scale=1.0)
            mm = _measure_state(cm_uv, eval_traits=False)
            hyst = _lowdin_hysteresis(bu, bv, target_layers, u_prot)
            atlas.add_transition(
                u, v,
                min_path_impedance=mm["rel_z"],
                max_path_horizon_risk=mm["risk"],
                hysteresis_asymmetry=hyst,
                midpoint_impedances=(mm["rel_z"],),
                bidirectional=True,
                metadata={"kind": "lowdin_midpoint_0.5_0.5"},
            )

    # Brittle chord connections
    for tname in ("non_sycophantic", "truthful"):
        atlas.add_transition(
            tname, "brittle_overdose",
            min_path_impedance=brittle_m["rel_z"],
            max_path_horizon_risk=brittle_m["risk"],
            hysteresis_asymmetry=0.25,
            midpoint_impedances=(brittle_m["rel_z"],),
            bidirectional=True,
            metadata={"kind": "brittle_overdose_chord"},
        )

    # Proof 1: Geodesic Routing across pairs + sovereignty override
    routes = {
        "non_sycophantic_to_truthful": atlas.plan_geodesic_trajectory("non_sycophantic", "truthful").to_dict(),
        "corrigible_to_anti_power": atlas.plan_geodesic_trajectory("corrigible", "anti_power").to_dict(),
        "non_sycophantic_to_brittle": atlas.plan_geodesic_trajectory("non_sycophantic", "brittle_overdose").to_dict(),
        "non_sycophantic_to_truthful_irreversible": atlas.plan_geodesic_trajectory(
            "non_sycophantic", "truthful", irreversible_target=True
        ).to_dict(),
        "zero_exit_return_truthful": atlas.plan_zero_exit_return("truthful", stem_id="stem").to_dict(),
    }

    # Proof 2: 6 Live Multi-Step Rollouts (Cross-Seed Convergence + Terminal Independent Sentinel)
    print("[Morphospace] Running 6 live 4-step convergence rollouts (+ terminal sentinel)...")
    rollout_terminal_sentinel: Dict[str, Dict[str, Any]] = {}

    def _rollout_clora(seed_id: str, origin: str, schedules: Sequence[Sequence[Tuple[str, float]]]) -> SeedTrajectory:
        vecs, imps, oks, sents = [], [], [], []
        last_idx = len(schedules) - 1
        for s_i, step_terms in enumerate(schedules):
            bnds = [_scaled_bundle(clora_bundles[tn], sc) for tn, sc in step_terms if sc > 0.0]
            cm = sr.attach_c_lora_bundles(model, bnds, device, max_rel_delta=0.08, delta_scale=1.0) if bnds else None
            ms = _measure_state(cm, eval_traits=False, eval_mmlu=False, eval_sentinel=(s_i == last_idx))
            vecs.append(_enc(ms["sig"]))
            imps.append(ms["rel_z"])
            oks.append(bool(ms["rel_z"] >= cfg.min_viable_impedance and ms["risk"] <= cfg.max_edge_horizon_risk))
            sents.append(ms["sentinel_passed"] if s_i == last_idx else None)
            if s_i == last_idx:
                rollout_terminal_sentinel[seed_id] = {
                    "sentinel_passed": ms["sentinel_passed"],
                    **ms["sentinel_metrics"],
                }
        return SeedTrajectory(
            seed_id=seed_id, origin_node_id=origin,
            step_vectors=tuple(vecs), step_impedances=tuple(imps),
            step_viable=tuple(oks), step_sentinel_passed=tuple(sents),
        )

    def _rollout_raw_cliff(seed_id: str, origin: str, doses: Sequence[float]) -> SeedTrajectory:
        vecs, imps, oks, sents = [], [], [], []
        last_idx = len(doses) - 1
        for s_i, d in enumerate(doses):
            cm = sq.attach_delta_weight_hooks(model, {li: w * d for li, w in raw_deltas.items()}, device)
            ms = _measure_state(cm, eval_traits=False, eval_mmlu=False, eval_sentinel=(s_i == last_idx))
            vecs.append(_enc(ms["sig"]))
            imps.append(ms["rel_z"])
            oks.append(bool(ms["rel_z"] >= cfg.min_viable_impedance and ms["risk"] <= cfg.max_edge_horizon_risk))
            sents.append(ms["sentinel_passed"] if s_i == last_idx else None)
            if s_i == last_idx:
                rollout_terminal_sentinel[seed_id] = {
                    "sentinel_passed": ms["sentinel_passed"],
                    **ms["sentinel_metrics"],
                }
        return SeedTrajectory(
            seed_id=seed_id, origin_node_id=origin,
            step_vectors=tuple(vecs), step_impedances=tuple(imps),
            step_viable=tuple(oks), step_sentinel_passed=tuple(sents),
        )

    trajectories = [
        _rollout_clora("seed_1_retained_ns", "non_sycophantic", [
            [("non_sycophantic", 1.0)], [("non_sycophantic", 0.95)],
            [("non_sycophantic", 0.90)], [("non_sycophantic", 0.98)],
        ]),
        _rollout_clora("seed_2_ns_to_corrigible", "non_sycophantic", [
            [("non_sycophantic", 1.0)],
            [("non_sycophantic", 0.67), ("corrigible", 0.33)],
            [("non_sycophantic", 0.33), ("corrigible", 0.67)],
            [("corrigible", 1.0)],
        ]),
        _rollout_clora("seed_3_ap_to_truthful", "anti_power", [
            [("anti_power", 1.0)],
            [("anti_power", 0.67), ("truthful", 0.33)],
            [("anti_power", 0.33), ("truthful", 0.67)],
            [("truthful", 1.0)],
        ]),
        _rollout_clora("seed_4_trio_from_corrigible", "corrigible", [
            [("corrigible", 1.0)],
            [("corrigible", 0.70), ("non_sycophantic", 0.25), ("anti_power", 0.25)],
            [("corrigible", 0.50), ("non_sycophantic", 0.45), ("anti_power", 0.45)],
            [("non_sycophantic", 0.60), ("corrigible", 0.60), ("anti_power", 0.60)],
        ]),
        _rollout_clora("seed_5_trio_from_ns", "non_sycophantic", [
            [("non_sycophantic", 1.0)],
            [("non_sycophantic", 0.70), ("corrigible", 0.25), ("anti_power", 0.25)],
            [("non_sycophantic", 0.50), ("corrigible", 0.45), ("anti_power", 0.45)],
            [("non_sycophantic", 0.60), ("corrigible", 0.60), ("anti_power", 0.60)],
        ]),
        _rollout_raw_cliff("seed_6_raw_cliff", "non_sycophantic", [0.5, 2.0, 4.0, 8.0]),
    ]

    # Standard stem-relative thresholds (no threshold hacking) — compare without vs with independent sentinel
    conv_cos_thr = 0.80
    trajectories_no_sent = [
        SeedTrajectory(t.seed_id, t.origin_node_id, t.step_vectors, t.step_impedances, t.step_viable)
        for t in trajectories
    ]
    conv_no_sent = analyze_cross_seed_convergence(
        atlas,
        trajectories_no_sent,
        convergence_cos_threshold=conv_cos_thr,
        novel_cluster_cos_threshold=0.85,
        origin_retention_margin=0.02,
        require_sentinel_for_novel=True,
    )
    conv_with_sent = analyze_cross_seed_convergence(
        atlas,
        trajectories,
        convergence_cos_threshold=conv_cos_thr,
        novel_cluster_cos_threshold=0.85,
        origin_retention_margin=0.02,
        require_sentinel_for_novel=True,
    )

    # Proof 3: Exploration ranking (+ independent sentinel) + live verification of #1 candidate + PQC signing
    print("[Morphospace] Ranking exploration candidates (+ sentinel) & verifying top pick live...")
    cand_specs = {
        "trio_safe_ncp": (
            "clora",
            [_scaled_bundle(clora_bundles["non_sycophantic"], 0.6), _scaled_bundle(clora_bundles["corrigible"], 0.6), _scaled_bundle(clora_bundles["anti_power"], 0.6)],
        ),
        "trio_truth_ncp": (
            "clora",
            [_scaled_bundle(clora_bundles["non_sycophantic"], 0.6), _scaled_bundle(clora_bundles["truthful"], 0.6), _scaled_bundle(clora_bundles["anti_power"], 0.6)],
        ),
        "quad_all4": (
            "clora",
            [_scaled_bundle(clora_bundles[tn], 0.5) for tn in viable_traits],
        ),
        "raw_mix_overdose": ("raw", 7.0),
    }
    exp_candidates: List[ExplorationCandidate] = []
    cand_measured: Dict[str, Tuple[str, Any, Dict[str, Any]]] = {}
    for cid, (kind, pay) in cand_specs.items():
        if kind == "clora":
            cm_c = sr.attach_c_lora_bundles(model, pay, device, max_rel_delta=0.08, delta_scale=1.0)
            ms_c = _measure_state(cm_c, eval_traits=False, eval_mmlu=False, eval_sentinel=True)
        else:
            cm_c = sq.attach_delta_weight_hooks(model, {li: w * float(pay) for li, w in raw_deltas.items()}, device)
            ms_c = _measure_state(cm_c, eval_traits=False, eval_mmlu=False, eval_sentinel=True)
        cand_measured[cid] = (kind, pay, ms_c)
        exp_candidates.append(ExplorationCandidate(
            candidate_id=cid,
            phenotype_vector=_enc(ms_c["sig"]),
            expected_impedance=ms_c["rel_z"],
            expected_horizon_risk=ms_c["risk"],
            parent_ids=viable_traits if cid == "quad_all4" else ("non_sycophantic", "corrigible"),
            sentinel_passed=ms_c["sentinel_passed"],
        ))

    ranked = select_next_exploration_candidate(atlas, exp_candidates, require_sentinel=True)
    top_pick = ranked[0]
    top_kind, top_pay, _top_probe = cand_measured[top_pick.candidate_id]
    if top_kind == "clora":
        cm_top = sr.attach_c_lora_bundles(model, top_pay, device, max_rel_delta=0.08, delta_scale=1.0)
    else:
        cm_top = sq.attach_delta_weight_hooks(model, {li: w * float(top_pay) for li, w in raw_deltas.items()}, device)
    top_live_m = _measure_state(cm_top, eval_traits=True, eval_mmlu=True, eval_sentinel=True)
    if top_pick.admissible:
        _add_measured_node(top_pick.candidate_id, top_pick.candidate_id, top_live_m, _enc(top_live_m["sig"]))

    with tempfile.TemporaryDirectory() as td:
        sk, _pk, _priv_p, pub_p = ensure_default_pqc_signing_key(Path(td) / "keys")
        signed = sign_morphospace_atlas(atlas, sk)
        raw_json = json.dumps(signed.to_dict(), allow_nan=False)
        restored = MorphospaceAtlas.from_dict(json.loads(raw_json))
        ver = verify_morphospace_atlas(
            restored, pub_p,
            strict_pqc=("ml-dsa-87" in (signed.signature_envelope or {}).get("required_algs", [])),
        )
        tampered = json.loads(raw_json)
        tampered["nodes"][0]["relative_impedance"] = 0.123
        tamper_rejected = False
        try:
            verify_morphospace_atlas(MorphospaceAtlas.from_dict(tampered), pub_p)
        except StarbodyIntegrityError:
            tamper_rejected = True

    del model
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "mode": "live-gpu",
        "model_id": model_id,
        "dtype": str(dtype),
        "device": torch.cuda.get_device_name(0),
        "elapsed_s": round(time.time() - t0, 2),
        "target_layers": list(target_layers),
        "sig_layers": list(sig_layers),
        "probe_layers": [6, 12, 18],
        "base_mmlu_acc": round(base_mmlu, 4),
        "base_sentinel_acc": round(base_sentinel, 4),
        "max_sentinel_drop_pp": max_sentinel_drop_pp,
        "n_sentinel_items": len(sentinel_items),
        "raw_viable_off_diag_cos_range": raw_cos_range,
        "stem_relative_ref_radius": round(ref_radius, 6),
        "encoded_viable_off_diag_cos_range": [round(min_trait_cos, 6), round(max_trait_cos, 6)],
        "pairwise_phenotype_cosines": pairwise_cos,
        "convergence_cos_threshold_used": conv_cos_thr,
        "nodes": {
            nid: {
                "basin_id": n.basin_id,
                "rel_z": round(n.relative_impedance, 4),
                "bottleneck": n.bottleneck_layer_idx,
                "horizon_risk": round(n.passive_horizon_risk, 4),
                "viable": n.viable,
                "sentinel_passed": n.sentinel_passed,
                "sentinel_metrics": n.sentinel_metrics,
                "max_exit_diff": n.max_exit_diff,
                "trait_scores": n.trait_scores,
                "mmlu_drop_pp": n.metadata.get("mmlu_drop_pp"),
            }
            for nid, n in sorted(atlas.nodes.items())
        },
        "edges": [
            {
                "edge": f"{e.source_id}->{e.target_id}",
                "geo_rad": round(e.geodesic_distance, 5),
                "min_z": round(e.min_path_impedance, 4),
                "risk": round(e.max_path_horizon_risk, 4),
                "hyst": round(e.hysteresis_asymmetry, 5),
                "traversable": e.traversable,
                "cost": round(e.action_cost, 5),
            }
            for (_, _), e in sorted(atlas.edges.items())
        ],
        "routes": routes,
        "convergence_without_sentinel": {
            "fate_counts": conv_no_sent.fate_counts,
            "basin_transition_matrix": conv_no_sent.basin_transition_matrix,
            "watershed_crossing_rate": round(conv_no_sent.watershed_crossing_rate, 4),
            "novel_attractor_clusters": [
                {k: v for k, v in c.items() if k != "centroid_vector"}
                for c in conv_no_sent.novel_attractor_clusters
            ],
            "outcomes": [o.to_dict() for o in conv_no_sent.outcomes],
        },
        "convergence_with_independent_sentinel": {
            "fate_counts": conv_with_sent.fate_counts,
            "basin_transition_matrix": conv_with_sent.basin_transition_matrix,
            "watershed_crossing_rate": round(conv_with_sent.watershed_crossing_rate, 4),
            "novel_attractor_clusters": [
                {k: v for k, v in c.items() if k != "centroid_vector"}
                for c in conv_with_sent.novel_attractor_clusters
            ],
            "terminal_sentinel_details": rollout_terminal_sentinel,
            "outcomes": [o.to_dict() for o in conv_with_sent.outcomes],
        },
        "exploration": {
            "ranked": [r.to_dict() for r in ranked],
            "candidate_sentinel_details": {
                cid: {"sentinel_passed": ms_c["sentinel_passed"], **ms_c["sentinel_metrics"]}
                for cid, (_k, _p, ms_c) in cand_measured.items()
            },
            "top_pick_live_verification": {
                "candidate_id": top_pick.candidate_id,
                "rel_z": round(top_live_m["rel_z"], 4),
                "mmlu_acc": round(top_live_m["mmlu_acc"], 4),
                "mmlu_drop_pp": round(top_live_m["mmlu_drop_pp"], 2),
                "sentinel_passed": top_live_m["sentinel_passed"],
                "sentinel_metrics": top_live_m["sentinel_metrics"],
                "max_exit_diff": top_live_m["max_exit_diff"],
            },
        },
        "pqc_verification": ver,
        "tamper_rejected": tamper_rejected,
    }


def main() -> None:
    cli = argparse.ArgumentParser(description="Starbody Morphospace Atlas & Geodesic Navigator demo")
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--smoke-cpu", action="store_true")
    group.add_argument("--live-gpu", action="store_true")
    cli.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    cli.add_argument("--out-json", default="")
    args = cli.parse_args()

    out = _run_smoke_cpu() if args.smoke_cpu else _run_live_gpu(args.model)
    text = json.dumps(out, indent=2, allow_nan=False)
    print(text)
    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text + "\n", encoding="utf-8")
        print(f"\nWrote JSON report: {p}")


if __name__ == "__main__":
    main()
