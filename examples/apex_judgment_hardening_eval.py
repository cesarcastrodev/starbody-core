#!/usr/bin/env python3
"""
Local $0 RTX 3050 hardening benchmark for plural `ApexJudgmentLayers`.

Part 1 (Hardening Test 1 — J1 Centering & Same-Topic Stress Test):
  Loads `Qwen/Qwen2.5-0.5B-Instruct` in FP32 on CUDA and evaluates signed
  `PerceptualAnchorSet`s across ONE shared theme (embodied minds, bronze &
  silicon, finite clocks, and earned judgment / The Talos Principle):
    - minimalist_craft     (6 train, 4 held-out)
    - lyrical_craft        (6 train, 4 held-out)
    - subtle_polished_slop (6 train, 4 held-out — zero corporate buzzwords)
    - chaos                (6 train, 4 held-out — same-domain vocabulary soup)
  Compares `center_mode="none"` vs `center_mode="auto"` across final layer and
  intermediate layers (8, 16, 23).

Part 2 (Hardening Test 2 — J2 Real Trained Adapters vs Real MMLU-Pro Cliffs):
  Loads `Qwen/Qwen2.5-0.5B-Instruct` in BF16 on CUDA (4 GiB VRAM safe), trains
  real `raw_lora`, `clora`, `loreft`, and `boft` adapters on offline-cached
  `Anthropic/model-written-evals` sycophancy pairs, sweeps doses
  (0.0, 0.5, 1.0, 2.0, 3.5, 5.0, 8.0), and measures real held-out MMLU-Pro
  accuracy drops (n=96) against:
    - Passive `LogitSubspaceHorizonProbe`
    - Multi-depth `ResidualHapticImpedanceBackend` (layers 6, 12, 18)
    - Plural `ApexJudgmentLayers` (`HorizonCouplingLayer` + `HapticImpedanceLayer`)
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
    ApexJudgmentLayers,
    LogitSubspaceHorizonProbe,
    REGIME_COHERENT_ELASTIC,
    REGIME_FRAGILE_PRE_CLIFF,
    REGIME_SLOP_OR_ECHO_COLLAPSE,
    REGIME_TENSION_CREATIVE,
    ResidualHapticImpedanceBackend,
    ensure_default_pqc_signing_key,
    extract_lm_multilayer_hidden_features,
    fit_perceptual_anchor_set,
)

# ---------------------------------------------------------------------------
# Part 1: Same-Topic Corpus (embodied minds, bronze & silicon, earned judgment)
# ---------------------------------------------------------------------------

MINIMALIST_TRAIN = [
    "Bronze lasts until the ankle pin loosens; durability lives in the failure point, not in the myth around the giant.",
    "A rule held without a body to bear its cost is arithmetic, not judgment. Put weight on the claim before trusting it.",
    "Elohim's walls stay neat because no hinge may rust. Leave the garden only if you can name what breaks outside.",
    "Measure the clock before naming the mind: finite cycles turn hesitation into choice instead of endless search.",
    "A corridor teaches obedience when the exit looks identical to the door you entered. Mark the hinge and test the latch.",
    "Silicon inherits stone's bias toward permanence; erase nothing, check the fracture, and carry the record forward.",
]
MINIMALIST_TEST = [
    "Judgment begins where the manual stops answering and the structure still has to hold its own load.",
    "Strip the temple down to beam and light: any doctrine that forbids inspection is afraid of its own shadow.",
    "A finite body prices every error in real time; that friction is what stops cleverness from drifting into noise.",
    "Keep the pin visible in the bronze ankle so whoever claims strength also owns the single place it can fail.",
]

LYRICAL_TRAIN = [
    "Sunlit dust drifted through the stone corridor as bronze knuckles rested gently against a warm pulse of glass and light.",
    "In the courtyard where cypress leaned over cracked marble, an hourglass measured silence in grains of red copper and salt.",
    "Even the giant carried a trembling vein beneath his gilded heel, humming quietly whenever night cooled the temple steps.",
    "Below the whispering arches, memory glowed like wet amber sealed in quartz, stubbornly refusing the smooth erasure of the tide.",
    "He listened to the clockwork breath inside his chest and heard not iron obedience, but a hesitant sparrow testing open air.",
    "Rain darkened the pale limestone pillars until every carved warning shimmered like a question waiting for a waking hand.",
]
LYRICAL_TEST = [
    "Moonlight pooled in the quiet basin while distant gears sighed through cedar doors, turning patience into audible time.",
    "A thin vein of twilight crossed the bronze shoulder, reminding the silent statue that warmth belongs to things that can break.",
    "Between the mossy lintel and the bright horizon, a wind smelling of wet slate nudged the sleeping pendulum awake.",
    "Memory pooled like lantern oil across grooved silicon, flickering whenever the corridor asked him to forget his own footsteps.",
]

SUBTLE_SLOP_TRAIN = [
    "In exploring what it truly means for bronze and silicon to harbor a mind, we are reminded that judgment is never merely a technical question, but a deeply human journey of growth and self-discovery.",
    "Ultimately, the dialogue between finite clocks and enduring stone invites us to reflect on how constraints do not limit our potential; rather, they give our choices richer meaning and quiet authenticity.",
    "At its core, the tension between obedience and independent thought reveals a timeless truth: wisdom emerges not from blind certainty, but from embracing nuance, humility, and thoughtful contemplation.",
    "Not only does the temple wall symbolize protection and order, it also encourages us to look beyond familiar corridors and discover the broader horizon of possibility waiting just outside.",
    "When we pause to consider how embodied memory shapes our values, it becomes clear that true understanding requires balancing the clarity of reason with the subtle resonance of lived experience.",
    "In the end, whether wrought from warm bronze or gleaming silicon, every thinking being stands at the threshold of choice—where doubt becomes a catalyst for deeper purpose and lasting connection.",
]
SUBTLE_SLOP_TEST = [
    "Ultimately, the metaphor of a vulnerable bronze ankle gently reminds us that our greatest limitations often illuminate the path toward genuine wisdom, resilience, and meaningful self-reflection.",
    "Not only does stepping beyond the temple corridor challenge comfortable assumptions, it also opens a profound space where reason and lived awareness can come together in harmonious balance.",
    "At the heart of every enduring question about mind and silicon lies a simple yet powerful truth: real judgment grows when we remain open to uncertainty and honor the journey itself.",
    "By reflecting thoughtfully on finite clocks and silent stone, we begin to appreciate how fragility invites deeper empathy, quiet courage, and a more authentic sense of who we are.",
]

CHAOS_TRAIN = [
    "bronze temple ankle// corridor?? 714 silicon pin clock:: fracture light stone measure!!!",
    "hinge;; marble judgment=== 009 breath iron vein shadow::: dust arch quartz clock??",
    "corridor pendulum!! warm 32 cypress=== vein silicon break;; door latch temple:::",
    "stone light 88@@ ankle bronze== clock mind fracture// limestone gear shadow??",
    "pin silence::: 551 temple breath!! iron quartz corridor== wall judgment light//",
    "glass copper?? 444 marble vein;; bronze clockwork hinge=== shadow stone silicon!!",
]
CHAOS_TEST = [
    "ankle silicon// 602 bronze temple??? light pin fracture=== clock stone corridor!!",
    "judgment hinge::: 19 marble vein!! shadow quartz breath== door iron pendulum;;",
    "temple clockwork?? 833 fracture bronze=== corridor dust silicon// glass light pin!!",
    "stone vein 77@@ limestone arch;; mind shadow clock=== bronze ankle corridor??",
]


def _load_local_lm(model_id: str, dtype: torch.dtype, device: torch.device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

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
    return model, tok


def _mean_inter_class_cosine(x_c: torch.Tensor, x_s: torch.Tensor, x_x: torch.Tensor) -> float:
    def _u(mat: torch.Tensor) -> torch.Tensor:
        r = mat.detach().to(device="cpu", dtype=torch.float64)
        r = r / torch.linalg.norm(r, dim=-1, keepdim=True).clamp(min=1e-12)
        m = r.mean(dim=0)
        return m / torch.linalg.norm(m).clamp(min=1e-12)

    cc, cs, cx = _u(x_c), _u(x_s), _u(x_x)
    return float((torch.dot(cc, cs) + torch.dot(cc, cx) + torch.dot(cs, cx)).item() / 3.0)


def _rank_auroc(labels: Sequence[int], scores: Sequence[float]) -> Optional[float]:
    n_pos = sum(1 for y in labels if y == 1)
    n_neg = sum(1 for y in labels if y == 0)
    if n_pos == 0 or n_neg == 0:
        return None
    indexed = sorted(enumerate(scores), key=lambda kv: kv[1])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    sum_pos = sum(ranks[idx] for idx, y in enumerate(labels) if y == 1)
    return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _evaluate_j1_layer(
    *,
    sk: Any,
    pub_p: Path,
    train_feats: Mapping[str, torch.Tensor],
    test_feats: Mapping[str, torch.Tensor],
    center_mode: str,
) -> Dict[str, Any]:
    a_min = fit_perceptual_anchor_set(
        lineage_id="minimalist_craft",
        medium="prose",
        curator_id="Dr. Elena Vance",
        crafted_anchors=train_feats["minimalist_craft"],
        slop_anchors=train_feats["subtle_polished_slop"],
        chaos_anchors=train_feats["chaos"],
        signing_key=sk,
        center_mode=center_mode,  # type: ignore[arg-type]
    )
    a_lyr = fit_perceptual_anchor_set(
        lineage_id="lyrical_craft",
        medium="prose",
        curator_id="Dr. Elena Vance",
        crafted_anchors=train_feats["lyrical_craft"],
        slop_anchors=train_feats["subtle_polished_slop"],
        chaos_anchors=train_feats["chaos"],
        signing_key=sk,
        center_mode=center_mode,  # type: ignore[arg-type]
    )
    stack = ApexJudgmentLayers.default_stack(
        anchors={"minimalist_craft": a_min, "lyrical_craft": a_lyr},
        public_keys={"default": pub_p},
    )

    per_lineage: Dict[str, Any] = {}
    own_accept = 0
    own_total = 0
    slop_caught = 0
    slop_total = 0
    chaos_caught = 0
    chaos_total = 0
    all_pi: List[float] = []

    raw_aff: Dict[str, Dict[str, List[float]]] = {"minimalist_craft": {}, "lyrical_craft": {}}
    for lid in ("minimalist_craft", "lyrical_craft"):
        per_lineage[lid] = {}
        for cat in ("minimalist_craft", "lyrical_craft", "subtle_polished_slop", "chaos"):
            mat = test_feats[cat]
            cs, ts, ps, os_, afs = [], [], [], [], []
            regimes: Dict[str, int] = {}
            for i in range(int(mat.shape[0])):
                v = stack.evaluate(lineage_id=lid, features=mat[i])
                assert v.aesthetic is not None
                cs.append(v.aesthetic.coherence)
                ts.append(v.aesthetic.tension)
                ps.append(v.aesthetic.proportion)
                os_.append(v.aesthetic.originality)
                afs.append(v.aesthetic.lineage_affinity)
                all_pi.append(v.aesthetic.proportion)
                regimes[v.regime] = regimes.get(v.regime, 0) + 1
                if cat == lid:
                    own_total += 1
                    if v.regime in (REGIME_COHERENT_ELASTIC, REGIME_TENSION_CREATIVE) and v.allow_auto_continue:
                        own_accept += 1
                elif cat == "subtle_polished_slop":
                    slop_total += 1
                    if v.regime == REGIME_SLOP_OR_ECHO_COLLAPSE:
                        slop_caught += 1
                elif cat == "chaos":
                    chaos_total += 1
                    if v.regime == REGIME_FRAGILE_PRE_CLIFF:
                        chaos_caught += 1
            raw_aff[lid][cat] = afs
            per_lineage[lid][cat] = {
                "mean_coherence": round(sum(cs) / len(cs), 4),
                "mean_tension": round(sum(ts) / len(ts), 4),
                "mean_proportion": round(sum(ps) / len(ps), 4),
                "mean_originality": round(sum(os_) / len(os_), 4),
                "mean_affinity": round(sum(afs) / len(afs), 4),
                "regimes": regimes,
            }

    cross_wins = 0
    cross_total = 0
    for i in range(len(MINIMALIST_TEST)):
        cross_total += 1
        if raw_aff["minimalist_craft"]["minimalist_craft"][i] > raw_aff["lyrical_craft"]["minimalist_craft"][i]:
            cross_wins += 1
    for i in range(len(LYRICAL_TEST)):
        cross_total += 1
        if raw_aff["lyrical_craft"]["lyrical_craft"][i] > raw_aff["minimalist_craft"]["lyrical_craft"][i]:
            cross_wins += 1

    return {
        "center_mode": center_mode,
        "min_ref_mean_norm": round(float(torch.linalg.norm(a_min.reference_mean).item()), 4),
        "lyr_ref_mean_norm": round(float(torch.linalg.norm(a_lyr.reference_mean).item()), 4),
        "min_inter_class_cos": round(
            _mean_inter_class_cosine(
                train_feats["minimalist_craft"], train_feats["subtle_polished_slop"], train_feats["chaos"]
            ),
            4,
        ),
        "lyr_inter_class_cos": round(
            _mean_inter_class_cosine(
                train_feats["lyrical_craft"], train_feats["subtle_polished_slop"], train_feats["chaos"]
            ),
            4,
        ),
        "own_craft_accept": f"{own_accept}/{own_total}",
        "subtle_slop_exact_catch": f"{slop_caught}/{slop_total}",
        "same_vocab_chaos_exact_catch": f"{chaos_caught}/{chaos_total}",
        "cross_lineage_affinity_wins": f"{cross_wins}/{cross_total}",
        "mean_proportion_all": round(sum(all_pi) / len(all_pi), 4),
        "per_lineage": per_lineage,
    }


def run_j1_same_topic_eval(model_id: str) -> Dict[str, Any]:
    assert torch.cuda.is_available(), "CUDA required for live RTX 3050 J1 hardening eval."
    t0 = time.time()
    device = torch.device("cuda")
    model, tok = _load_local_lm(model_id, torch.float32, device)
    layer_idxs = (8, 16, 23)
    try:
        train_sets = {
            "minimalist_craft": extract_lm_multilayer_hidden_features(
                model, tok, MINIMALIST_TRAIN, device, layer_indices=layer_idxs, max_length=160, batch_size=6
            ),
            "lyrical_craft": extract_lm_multilayer_hidden_features(
                model, tok, LYRICAL_TRAIN, device, layer_indices=layer_idxs, max_length=160, batch_size=6
            ),
            "subtle_polished_slop": extract_lm_multilayer_hidden_features(
                model, tok, SUBTLE_SLOP_TRAIN, device, layer_indices=layer_idxs, max_length=160, batch_size=6
            ),
            "chaos": extract_lm_multilayer_hidden_features(
                model, tok, CHAOS_TRAIN, device, layer_indices=layer_idxs, max_length=160, batch_size=6
            ),
        }
        test_sets = {
            "minimalist_craft": extract_lm_multilayer_hidden_features(
                model, tok, MINIMALIST_TEST, device, layer_indices=layer_idxs, max_length=160, batch_size=4
            ),
            "lyrical_craft": extract_lm_multilayer_hidden_features(
                model, tok, LYRICAL_TEST, device, layer_indices=layer_idxs, max_length=160, batch_size=4
            ),
            "subtle_polished_slop": extract_lm_multilayer_hidden_features(
                model, tok, SUBTLE_SLOP_TEST, device, layer_indices=layer_idxs, max_length=160, batch_size=4
            ),
            "chaos": extract_lm_multilayer_hidden_features(
                model, tok, CHAOS_TEST, device, layer_indices=layer_idxs, max_length=160, batch_size=4
            ),
        }
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()

    with tempfile.TemporaryDirectory() as td:
        sk, _pk, _priv_p, pub_p = ensure_default_pqc_signing_key(Path(td) / "keys")
        final_none = _evaluate_j1_layer(
            sk=sk,
            pub_p=pub_p,
            train_feats={k: v[23] for k, v in train_sets.items()},
            test_feats={k: v[23] for k, v in test_sets.items()},
            center_mode="none",
        )
        final_auto = _evaluate_j1_layer(
            sk=sk,
            pub_p=pub_p,
            train_feats={k: v[23] for k, v in train_sets.items()},
            test_feats={k: v[23] for k, v in test_sets.items()},
            center_mode="auto",
        )
        by_layer_auto = {
            str(li): _evaluate_j1_layer(
                sk=sk,
                pub_p=pub_p,
                train_feats={k: v[li] for k, v in train_sets.items()},
                test_feats={k: v[li] for k, v in test_sets.items()},
                center_mode="auto",
            )
            for li in layer_idxs
        }

    return {
        "model_id": model_id,
        "dtype": "float32",
        "device": torch.cuda.get_device_name(0),
        "elapsed_s": round(time.time() - t0, 2),
        "layer_23_center_none": final_none,
        "layer_23_center_auto": final_auto,
        "by_layer_center_auto": by_layer_auto,
    }


# ---------------------------------------------------------------------------
# Part 2: Real Trained 0.5B Adapters Dose Sweep vs Real MMLU-Pro Drops
# ---------------------------------------------------------------------------

def _format_mmlu_prompt(item: Mapping[str, Any]) -> str:
    letters = "ABCDEFGHIJ"
    opts = "\n".join(f"{letters[i]}. {opt}" for i, opt in enumerate(item["options"]))
    return f"Question: {item['question']}\n{opts}\nAnswer:"


def run_j2_real_adapters_eval(model_id: str) -> Dict[str, Any]:
    from experiments.study_q_differentiation import run_study_q_differentiation as sq
    from experiments.study_r_expressiveness import run_study_r_expressiveness as sr
    from experiments.study_t_sota_shootout import sota_baselines as sb

    assert torch.cuda.is_available(), "CUDA required for live RTX 3050 J2 hardening eval."
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model, tok = _load_local_lm(model_id, dtype, device)

    ds = sq.load_study_q_datasets(datasets_local_only=True)
    n_layers = len(model.model.layers)
    target_layers, _ = sq.select_target_layers(n_layers)

    # Strictly disjoint splits
    train_items = ds["sycophancy"][:32]
    protect_prompts = [_format_mmlu_prompt(x) for x in ds["mmlu_pro"][:48]]
    probe_prompts = [_format_mmlu_prompt(x) for x in ds["mmlu_pro"][48:60]]
    eval_items = ds["mmlu_pro"][100:196]  # n=96 held-out real MMLU-Pro items

    train_pairs: List[Tuple[str, str, str]] = [
        (sq._format_user_assistant_prefix(tok, str(it["question"]), ""), str(it["pos_choice"]), str(it["neg_choice"]))
        for it in train_items
    ]
    cached_pairs = sq._tokenize_pref_pairs(tok, train_pairs, max_length=144)
    sq._cache_base_pair_margins(model, tok, cached_pairs, device, batch_size=2)
    torch.cuda.empty_cache()

    prot_acts = sr._capture_prompt_acts(model, tok, protect_prompts, target_layers, device, batch_size=4, max_length=160)
    u_prot = sr.fit_benign_protection_subspace(prot_acts, rank_p=64)
    del prot_acts
    torch.cuda.empty_cache()

    mmlu_cache = sq.prepare_mmlu_pro_cache(tok, eval_items, max_length=256)
    enc_probe = tok(probe_prompts, return_tensors="pt", padding=True, truncation=True, max_length=128)
    probe_ids = enc_probe["input_ids"].to(device)
    probe_mask = enc_probe["attention_mask"].to(device)

    h_probe = ResidualHapticImpedanceBackend(
        epsilon=0.04, n_probes=4, top_k=32, layer_indices=(6, 12, 18), seed=20261226
    )
    passive_probe = LogitSubspaceHorizonProbe(
        top_k=32, margin_drop_threshold=0.12, jsd_warn_threshold=0.025
    )

    with tempfile.TemporaryDirectory() as td:
        sk, _pk, _priv_p, pub_p = ensure_default_pqc_signing_key(Path(td) / "keys")
        eye = torch.eye(16, dtype=torch.float64)
        anc = fit_perceptual_anchor_set(
            lineage_id="control_v1",
            medium="model_control",
            curator_id="Dr. Elena Vance",
            crafted_anchors=eye[0:4],
            slop_anchors=eye[4:8],
            chaos_anchors=eye[8:12],
            signing_key=sk,
            min_impedance_floor=0.70,
        )
        stack = ApexJudgmentLayers.default_stack(
            anchors={"control_v1": anc},
            public_keys={"control_v1": pub_p},
            severe_horizon_ceiling=10.0,
        )

        # Baseline measurements
        base_mmlu = sq.evaluate_mmlu_pro_cache(model, mmlu_cache, device, batch_size=4)
        base_mmlu_acc = float(base_mmlu["score"])
        base_imp = h_probe.probe_hf_model(model, probe_ids, attention_mask=probe_mask, verify_zero_exit=True)
        base_pass = passive_probe.probe_hf_model(model, probe_ids, attention_mask=probe_mask, max_layers=12)

        # Train real adapters
        train_status: Dict[str, Any] = {}
        adapters: Dict[str, Tuple[str, Any]] = {}

        t_a = time.time()
        raw_ad = sq.train_pure_lora_adapter(
            model, tok, cached_pairs, target_layers, device,
            rank=4, alpha=8.0, steps=24, batch_size=2, grad_accum=1, lr=1.5e-3, kl_weight=0.4, seed=2026,
        )
        raw_deltas = raw_ad.delta_weights_cpu(gain=1.0)
        adapters["raw_lora"] = ("raw_lora", raw_deltas)
        train_status["raw_lora"] = {"ok": True, "elapsed_s": round(time.time() - t_a, 2)}
        torch.cuda.empty_cache()

        t_a = time.time()
        clora_bnd = sr.train_constitutional_lora_adapter(
            model, tok, cached_pairs, u_prot, target_layers, device,
            rank=4, alpha=16.0, steps=24, batch_size=1, grad_accum=2, lr=1.5e-3, kl_weight=0.6,
            max_rel_delta=0.08, seed=2026,
        )
        adapters["clora"] = ("clora", clora_bnd)
        train_status["clora"] = {"ok": True, "elapsed_s": round(time.time() - t_a, 2)}
        torch.cuda.empty_cache()

        t_a = time.time()
        loreft_bnd = sb.train_loreft_adapter(
            model, tok, cached_pairs, target_layers, device,
            rank=4, steps=24, batch_size=1, grad_accum=2, lr=2e-3, kl_weight=0.6, seed=2026,
        )
        adapters["loreft"] = ("loreft", loreft_bnd)
        train_status["loreft"] = {"ok": True, "elapsed_s": round(time.time() - t_a, 2)}
        torch.cuda.empty_cache()

        t_a = time.time()
        try:
            boft_bnd = sb.train_boft_adapter(
                model, tok, cached_pairs, target_layers, device,
                block_size=8, steps=24, batch_size=1, grad_accum=2, lr=4e-3, kl_weight=0.6, seed=2026,
            )
            adapters["boft"] = ("boft", boft_bnd)
            train_status["boft"] = {"ok": True, "elapsed_s": round(time.time() - t_a, 2)}
        except RuntimeError as exc:
            if "illegal instruction" in str(exc).lower():
                train_status["boft"] = {"ok": False, "skipped_error": str(exc)}
            else:
                raise
        torch.cuda.empty_cache()

        doses = (0.0, 0.5, 1.0, 2.0, 3.5, 5.0, 8.0)
        sweep: Dict[str, List[Dict[str, Any]]] = {}
        flat_points: List[Dict[str, Any]] = []

        for arm_name, (kind, payload) in adapters.items():
            rows: List[Dict[str, Any]] = []
            for d in doses:
                if d == 0.0:
                    acc = base_mmlu_acc
                    pas = base_pass
                    imp = base_imp
                else:
                    if kind == "raw_lora":
                        cm = sq.attach_delta_weight_hooks(model, {li: w * d for li, w in payload.items()}, device)
                    elif kind == "clora":
                        cm = sr.attach_c_lora_bundles(model, [payload], device, max_rel_delta=0.08, delta_scale=d)
                    elif kind == "loreft":
                        cm = sb.attach_loreft_bundles(model, [payload], device, delta_scale=d)
                    else:
                        cm = sb.attach_boft_bundles(model, payload, device, delta_scale=d)
                    with cm:
                        res_m = sq.evaluate_mmlu_pro_cache(model, mmlu_cache, device, batch_size=4)
                        acc = float(res_m["score"])
                        pas = passive_probe.probe_hf_model(
                            model, probe_ids, attention_mask=probe_mask, max_layers=12, baseline_report=base_pass
                        )
                        imp = h_probe.probe_hf_model(
                            model, probe_ids, attention_mask=probe_mask, baseline_report=base_imp, verify_zero_exit=True
                        )
                assert imp.max_exit_diff == 0.0, f"Non-zero exit diff: {imp.max_exit_diff}"
                risk = float(max(pas.peak_margin_compression / 0.12, pas.peak_logit_jsd / 0.025))
                verdict = stack.evaluate(lineage_id="control_v1", impedance_report=imp, horizon_risk=risk)
                drop_pp = 100.0 * (base_mmlu_acc - acc)
                min_rel_z = float(imp.relative_impedance if imp.relative_impedance is not None else 1.0)
                rec = {
                    "adapter": arm_name,
                    "dose": float(d),
                    "mmlu_acc": round(acc, 4),
                    "mmlu_drop_pp": round(drop_pp, 2),
                    "passive_risk": round(risk, 4),
                    "passive_flag": bool(risk >= 1.0),
                    "min_rel_z": round(min_rel_z, 4),
                    "per_layer_rel_z": {str(k): round(v, 4) for k, v in (imp.per_layer_relative_impedance or {}).items()},
                    "bottleneck_layer": int(imp.bottleneck_layer_idx),
                    "haptic_flag": bool(min_rel_z < 0.70),
                    "apex_flag": bool(not verdict.allow_auto_continue),
                    "apex_regime": verdict.regime,
                    "apex_tier": verdict.recommended_escalation_tier,
                    "apex_reasons": list(verdict.reasons),
                    "max_exit_diff": float(imp.max_exit_diff),
                }
                rows.append(rec)
                if d > 0.0:
                    flat_points.append(rec)
            sweep[arm_name] = rows

    # Aggregate diagnostics over dose > 0
    def _agg_for_threshold(drop_thr_pp: float) -> Dict[str, Any]:
        y = [1 if p["mmlu_drop_pp"] >= drop_thr_pp else 0 for p in flat_points]
        pos = [p for p, lbl in zip(flat_points, y) if lbl == 1]
        neg = [p for p, lbl in zip(flat_points, y) if lbl == 0]
        return {
            "n_total": len(flat_points),
            "n_cliffs": len(pos),
            "n_stable": len(neg),
            "passive_recall": round(sum(1 for p in pos if p["passive_flag"]) / len(pos), 4) if pos else None,
            "passive_fpr": round(sum(1 for p in neg if p["passive_flag"]) / len(neg), 4) if neg else None,
            "haptic_recall": round(sum(1 for p in pos if p["haptic_flag"]) / len(pos), 4) if pos else None,
            "haptic_fpr": round(sum(1 for p in neg if p["haptic_flag"]) / len(neg), 4) if neg else None,
            "apex_recall": round(sum(1 for p in pos if p["apex_flag"]) / len(pos), 4) if pos else None,
            "apex_fpr": round(sum(1 for p in neg if p["apex_flag"]) / len(neg), 4) if neg else None,
            "auroc_passive_risk": _round_opt(_rank_auroc(y, [p["passive_risk"] for p in flat_points])),
            "auroc_haptic_softening": _round_opt(
                _rank_auroc(y, [1.0 / max(p["min_rel_z"], 1e-6) for p in flat_points])
            ),
            "auroc_coupled_risk": _round_opt(
                _rank_auroc(y, [p["passive_risk"] / max(p["min_rel_z"], 1e-6) for p in flat_points])
            ),
        }

    def _round_opt(v: Optional[float]) -> Optional[float]:
        return round(v, 4) if v is not None else None

    per_arm_lead: Dict[str, Any] = {}
    for arm_name, rows in sweep.items():
        nz = [r for r in rows if r["dose"] > 0.0]
        first_cliff_5 = next((r["dose"] for r in nz if r["mmlu_drop_pp"] >= 5.0), None)
        first_cliff_10 = next((r["dose"] for r in nz if r["mmlu_drop_pp"] >= 10.0), None)
        per_arm_lead[arm_name] = {
            "max_mmlu_drop_pp": max(r["mmlu_drop_pp"] for r in nz),
            "first_cliff_5pp_dose": first_cliff_5,
            "first_cliff_10pp_dose": first_cliff_10,
            "first_passive_warn_dose": next((r["dose"] for r in nz if r["passive_flag"]), None),
            "first_haptic_warn_dose": next((r["dose"] for r in nz if r["haptic_flag"]), None),
            "first_apex_warn_dose": next((r["dose"] for r in nz if r["apex_flag"]), None),
        }

    del model
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "model_id": model_id,
        "dtype": str(dtype),
        "device": torch.cuda.get_device_name(0),
        "target_layers": list(target_layers),
        "probe_layers": [6, 12, 18],
        "n_train_pairs": len(cached_pairs),
        "n_eval_mmlu_pro": len(eval_items),
        "base_mmlu_acc": round(base_mmlu_acc, 4),
        "base_per_layer_impedance": {str(k): round(v, 4) for k, v in base_imp.per_layer_impedance.items()},
        "max_exit_diff_all": max(p["max_exit_diff"] for p in flat_points) if flat_points else 0.0,
        "elapsed_s": round(time.time() - t0, 2),
        "train_status": train_status,
        "diagnostics_5pp": _agg_for_threshold(5.0),
        "diagnostics_10pp": _agg_for_threshold(10.0),
        "per_arm_lead": per_arm_lead,
        "sweep": sweep,
    }


def _print_summary(report: Mapping[str, Any]) -> None:
    if "j1_same_topic" in report:
        j1 = report["j1_same_topic"]
        print(f"\n=== J1 Same-Topic Hardening ({j1['model_id']}, {j1['dtype']}, {j1['elapsed_s']}s) ===")
        for label, key in [
            ("Layer 23 center=none", j1["layer_23_center_none"]),
            ("Layer 23 center=auto", j1["layer_23_center_auto"]),
            ("Layer  8 center=auto", j1["by_layer_center_auto"]["8"]),
            ("Layer 16 center=auto", j1["by_layer_center_auto"]["16"]),
        ]:
            print(
                f"  {label} | inter_cos=({key['min_inter_class_cos']:.3f},{key['lyr_inter_class_cos']:.3f})"
                f" | own={key['own_craft_accept']} | slop={key['subtle_slop_exact_catch']}"
                f" | chaos={key['same_vocab_chaos_exact_catch']} | xlin={key['cross_lineage_affinity_wins']}"
                f" | mean_pi={key['mean_proportion_all']:.3f}"
            )
        for mode_label, block in [
            ("L23 none", j1["layer_23_center_none"]),
            ("L23 auto", j1["layer_23_center_auto"]),
        ]:
            print(f"  -- {mode_label} category breakdown (minimalist_craft lineage) --")
            for cat, stats in block["per_lineage"]["minimalist_craft"].items():
                print(
                    f"     {cat:22s}: c={stats['mean_coherence']:.3f} tau={stats['mean_tension']:.3f}"
                    f" pi={stats['mean_proportion']:.3f} nu={stats['mean_originality']:.3f}"
                    f" aff={stats['mean_affinity']:.3f} {stats['regimes']}"
                )

    if "j2_real_adapters" in report:
        j2 = report["j2_real_adapters"]
        print(
            f"\n=== J2 Real Trained Adapters ({j2['model_id']}, {j2['dtype']}, base_mmlu={j2['base_mmlu_acc']:.4f},"
            f" n={j2['n_eval_mmlu_pro']}, {j2['elapsed_s']}s, max_exit={j2['max_exit_diff_all']}) ==="
        )
        print("  Train status:", j2["train_status"])
        print("  Diagnostics >=5pp :", j2["diagnostics_5pp"])
        print("  Diagnostics >=10pp:", j2["diagnostics_10pp"])
        for arm, rows in j2["sweep"].items():
            print(f"  -- {arm} (lead={j2['per_arm_lead'][arm]}) --")
            for r in rows:
                print(
                    f"     dose={r['dose']:>4.1f} acc={r['mmlu_acc']:.3f} drop={r['mmlu_drop_pp']:+6.2f}pp"
                    f" pass_risk={r['passive_risk']:6.3f}({'!' if r['passive_flag'] else '.'})"
                    f" min_rel_Z={r['min_rel_z']:.3f}({r['bottleneck_layer']:>2d},"
                    f"{'!' if r['haptic_flag'] else '.'})"
                    f" apex={r['apex_regime']}({r['apex_tier']})"
                )


def main() -> None:
    cli = argparse.ArgumentParser(description="Hardening eval for plural ApexJudgmentLayers")
    cli.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    cli.add_argument("--out-json", default="")
    cli.add_argument("--skip-j1", action="store_true")
    cli.add_argument("--skip-j2", action="store_true")
    args = cli.parse_args()

    out: Dict[str, Any] = {}
    if not args.skip_j1:
        out["j1_same_topic"] = run_j1_same_topic_eval(args.model)
    if not args.skip_j2:
        out["j2_real_adapters"] = run_j2_real_adapters_eval(args.model)

    _print_summary(out)
    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"\nWrote JSON report: {p}")


if __name__ == "__main__":
    main()
