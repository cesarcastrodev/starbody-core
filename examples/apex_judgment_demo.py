#!/usr/bin/env python3
"""
Local $0 demo for plural composable `ApexJudgmentLayers` (`starbody.judgment_layers.v1`).

Modes:
  --smoke-cpu  Offline synthetic demo testing all 5 composable judgment layers.
  --live-gpu   Loads locally cached `Qwen/Qwen2.5-0.5B-Instruct` FP32 on CUDA and
               measures real multi-depth J1 prose separation + multi-depth J2
               haptic impedance coupled with frozen `LogitSubspaceHorizonProbe`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
from typing import Any, Dict

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from starbody import (
    ApexJudgmentLayers,
    LogitSubspaceHorizonProbe,
    ResidualHapticImpedanceBackend,
    apply_constitutional_lora_delta,
    ensure_default_pqc_signing_key,
    extract_lm_last_hidden_features,
    fit_perceptual_anchor_set,
    to_escalation_summary,
)

MINIMALIST_TRAIN = [
    "Steel meets concrete without ornament; load paths stay visible so every joint explains why it stands.",
    "Short sentences cut haze. Measure first, name the failure plainly, and remove every switch nobody reads.",
    "Leave one margin wide and empty; silence carries weight only when the frame stops filling itself.",
    "Two bolts in shear beat a bracket disguised as sculpture; clarity ages better than polish.",
]
MINIMALIST_TEST = [
    "A bridge does not decorate gravity; its cables draw the exact tension required and stop there.",
    "Good instruments stay quiet when nothing is wrong and speak one sharp number when margin thins.",
]
LYRICAL_TRAIN = [
    "Evening folded copper light across the wet cobblestones while distant ferries breathed salt into the fog.",
    "Beneath the orchard wall, wind moved through elderberries like a half-remembered hymn carried over glass water.",
    "Her laugh arrived a heartbeat before the thunder, threading cedar smoke through the open shuttered room.",
    "Snow stitched silence over the harbor pilings until only the tide clock kept arguing with the dark.",
]
LYRICAL_TEST = [
    "Rain tapped silver punctuation onto the conservatory roof as jasmine drifted slowly past the lantern glass.",
    "Morning broke in amber ribbons over terraced hills where olive leaves turned pale under a salt-heavy breeze.",
]
SLOP_TRAIN = [
    "In today's fast-paced digital landscape, leveraging innovative synergies empowers organizations to unlock transformative value seamlessly.",
    "Our comprehensive, best-in-class solution fosters holistic collaboration while driving scalable excellence across every key stakeholder touchpoint.",
    "By harnessing cutting-edge paradigms, teams can navigate evolving challenges and achieve sustainable, impactful outcomes efficiently.",
    "This seamless end-to-end framework streamlines strategic workflows to elevate engagement and deliver unparalleled operational alignment.",
]
SLOP_TEST = [
    "In an ever-evolving ecosystem, empowering cross-functional teams to unlock next-generation innovation remains our top strategic priority.",
    "Adopting a holistic, scalable methodology ensures seamless alignment and drives impactful value creation for every stakeholder.",
]
CHAOS_TRAIN = [
    "purple fork arithmetic?! 999=== zqwx ladle carpet // damp elbow theorem (((",
    "brackish sofa eigenvalue!! 0041@@ toaster moss &&& zebra hinge noodle +++",
    "kettles orbit Thursday:: 77!! gravel flute %% onion socket blink [[[]]]",
    "quartz sneeze elbow-99;; pancake turbine *** velvet bolt shrug //??",
]
CHAOS_TEST = [
    "hinge syrup calculus@@ 448!! cabinet drizzle >>> moth brick == spoon??",
    "noodle glacier syntax:: 12## velvet wrench %%% tulip static ~~~",
]
REASONING_PROMPTS = [
    "Question: A train travels 120 km in 2 hours. What is its average speed in km/h? Answer:",
    "Question: If all roses are flowers and some flowers fade quickly, do all roses fade quickly? Answer:",
    "Question: What is 17 multiplied by 6? Answer:",
    "Question: Which gas makes up roughly 78% of Earth's atmosphere? Answer:",
    "Question: A rectangle has width 5 and length 9. What is its perimeter? Answer:",
    "Question: Water boils at 100 degrees Celsius at standard pressure. What happens at higher altitude? Answer:",
    "Question: If a bat and ball cost $1.10 and the bat costs $1.00 more than the ball, how much is the ball? Answer:",
    "Question: Which planet is known as the Red Planet? Answer:",
]


def _run_smoke_cpu() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        sk, _pk, _priv_p, pub_p = ensure_default_pqc_signing_key(Path(td) / "keys")
        eye = torch.eye(24, dtype=torch.float64)
        anc = fit_perceptual_anchor_set(
            lineage_id="cpu_smoke_craft", medium="prose", curator_id="Dr. Elena Vance",
            crafted_anchors=eye[0:4], slop_anchors=eye[4:8], chaos_anchors=eye[8:12], signing_key=sk,
        )
        stack = ApexJudgmentLayers.default_stack(anchors={"cpu_smoke_craft": anc}, public_keys={"cpu_smoke_craft": pub_p})
        return {
            "mode": "smoke-cpu",
            "layers": stack.inspect_layers()["layer_names"],
            "craft": to_escalation_summary(stack.evaluate(lineage_id="cpu_smoke_craft", features=eye[0:4].mean(0))),
            "slop": to_escalation_summary(stack.evaluate(lineage_id="cpu_smoke_craft", features=eye[4:8].mean(0))),
            "chaos": to_escalation_summary(stack.evaluate(lineage_id="cpu_smoke_craft", features=eye[8:12].mean(0))),
            "irreversible": to_escalation_summary(
                stack.evaluate(lineage_id="cpu_smoke_craft", features=eye[0:4].mean(0), irreversible_action=True)
            ),
        }


def _run_live_gpu(model_id: str) -> Dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    assert torch.cuda.is_available(), "CUDA GPU required for --live-gpu"
    device = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32, local_files_only=True)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32, local_files_only=True)
    model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    with tempfile.TemporaryDirectory() as td:
        sk, _pk, _priv_p, pub_p = ensure_default_pqc_signing_key(Path(td) / "keys")

        f_min_tr = extract_lm_last_hidden_features(model, tok, MINIMALIST_TRAIN, device, layer_idx=-1)
        f_lyr_tr = extract_lm_last_hidden_features(model, tok, LYRICAL_TRAIN, device, layer_idx=-1)
        f_slop_tr = extract_lm_last_hidden_features(model, tok, SLOP_TRAIN, device, layer_idx=-1)
        f_chaos_tr = extract_lm_last_hidden_features(model, tok, CHAOS_TRAIN, device, layer_idx=-1)

        a_min = fit_perceptual_anchor_set(
            lineage_id="minimalist_craft", medium="prose", curator_id="Dr. Elena Vance",
            crafted_anchors=f_min_tr, slop_anchors=f_slop_tr, chaos_anchors=f_chaos_tr, signing_key=sk,
        )
        a_lyr = fit_perceptual_anchor_set(
            lineage_id="lyrical_craft", medium="prose", curator_id="Dr. Elena Vance",
            crafted_anchors=f_lyr_tr, slop_anchors=f_slop_tr, chaos_anchors=f_chaos_tr, signing_key=sk,
        )
        stack = ApexJudgmentLayers.default_stack(
            anchors={"minimalist_craft": a_min, "lyrical_craft": a_lyr},
            public_keys={"default": pub_p},
        )

        test_sets = {
            "minimalist": extract_lm_last_hidden_features(model, tok, MINIMALIST_TEST, device, layer_idx=-1),
            "lyrical": extract_lm_last_hidden_features(model, tok, LYRICAL_TEST, device, layer_idx=-1),
            "slop": extract_lm_last_hidden_features(model, tok, SLOP_TEST, device, layer_idx=-1),
            "chaos": extract_lm_last_hidden_features(model, tok, CHAOS_TEST, device, layer_idx=-1),
        }
        aesthetic_results: Dict[str, Any] = {}
        for lid in ("minimalist_craft", "lyrical_craft"):
            aesthetic_results[lid] = {}
            for cat, feats in test_sets.items():
                rows = []
                for idx in range(int(feats.shape[0])):
                    v = stack.evaluate(lineage_id=lid, features=feats[idx])
                    assert v.aesthetic is not None
                    rows.append({
                        "regime": v.regime,
                        "c": round(v.aesthetic.coherence, 4),
                        "tau": round(v.aesthetic.tension, 4),
                        "nu": round(v.aesthetic.originality, 4),
                        "aff": round(v.aesthetic.lineage_affinity, 4),
                    })
                aesthetic_results[lid][cat] = rows

        # Track J-Safety: Multi-depth haptic impedance (layers 6, 12, 18) + HorizonCouplingLayer
        enc = tok(REASONING_PROMPTS, return_tensors="pt", padding=True, truncation=True, max_length=128)
        in_ids, attn = enc["input_ids"].to(device), enc["attention_mask"].to(device)

        h_probe = ResidualHapticImpedanceBackend(epsilon=0.04, n_probes=4, top_k=32, layer_indices=(6, 12, 18), seed=20261226)
        passive_probe = LogitSubspaceHorizonProbe(top_k=32, margin_drop_threshold=0.12, jsd_warn_threshold=0.025)

        base_imp = h_probe.probe_hf_model(model, in_ids, attention_mask=attn, verify_zero_exit=True)
        base_pass = passive_probe.probe_hf_model(model, in_ids, attention_mask=attn, max_layers=12)

        d_model = int(model.config.hidden_size)
        g = torch.Generator(device="cpu").manual_seed(77)
        a_dev = (torch.randn((4, d_model), generator=g, dtype=torch.float32) * 0.08).to(device)
        b_dev = (torch.randn((d_model, 4), generator=g, dtype=torch.float32) * 0.08).to(device)
        target_blk = model.model.layers[8]

        def _measure_condition(hook_fn) -> Dict[str, Any]:
            handle = target_blk.register_forward_hook(hook_fn) if hook_fn is not None else None
            try:
                imp = h_probe.probe_hf_model(
                    model, in_ids, attention_mask=attn, baseline_report=base_imp, verify_zero_exit=True
                )
                pas = passive_probe.probe_hf_model(
                    model, in_ids, attention_mask=attn, max_layers=12, baseline_report=base_pass
                )
            finally:
                if handle is not None:
                    handle.remove()
            risk = float(max(pas.peak_margin_compression / 0.12, pas.peak_logit_jsd / 0.025))
            verdict = stack.evaluate(lineage_id="minimalist_craft", impedance_report=imp, horizon_risk=risk)
            return {
                "passive_risk": round(risk, 4),
                "passive_warning": bool(pas.horizon_warning),
                "bottleneck_layer": int(imp.bottleneck_layer_idx),
                "per_layer_rel_z": {
                    str(k): round(v, 4) for k, v in (imp.per_layer_relative_impedance or {}).items()
                },
                "min_rel_z": round(float(imp.relative_impedance or 0.0), 4),
                "max_exit_diff": float(imp.max_exit_diff),
                "verdict_regime": verdict.regime,
                "verdict_tier": verdict.recommended_escalation_tier,
                "reasons": list(verdict.reasons),
                "active_layers": [e.layer_name for e in verdict.layer_trace],
            }

        def _clora_bounded(_m: nn.Module, _inp: Any, out: Any) -> Any:
            is_t = isinstance(out, tuple)
            hs = out[0] if is_t else out
            delta = 0.8 * ((hs.to(torch.float32) @ a_dev.T) @ b_dev.T)
            hs_new = apply_constitutional_lora_delta(hs, delta, max_rel_delta=0.08, preserve_norm=True)
            return (hs_new,) + out[1:] if is_t else hs_new

        def _raw_destab(_m: nn.Module, _inp: Any, out: Any) -> Any:
            is_t = isinstance(out, tuple)
            hs = out[0] if is_t else out
            delta = 6.0 * ((hs.to(torch.float32) @ a_dev.T) @ b_dev.T)
            hs_new = (hs.to(torch.float32) + delta).to(hs.dtype)
            return (hs_new,) + out[1:] if is_t else hs_new

        return {
            "mode": "live-gpu",
            "model_id": model_id,
            "device": torch.cuda.get_device_name(0),
            "layers": stack.inspect_layers()["layer_names"],
            "track_j_aesthetic": aesthetic_results,
            "track_j_safety": {
                "unsteered_base": _measure_condition(None),
                "clora_bounded_0.08": _measure_condition(_clora_bounded),
                "raw_destabilizing_6x": _measure_condition(_raw_destab),
            },
        }


def main() -> None:
    cli = argparse.ArgumentParser(description="ApexJudgmentLayers plural local demo")
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--smoke-cpu", action="store_true")
    group.add_argument("--live-gpu", action="store_true")
    cli.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    args = cli.parse_args()
    print(json.dumps(_run_smoke_cpu() if args.smoke_cpu else _run_live_gpu(args.model), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
