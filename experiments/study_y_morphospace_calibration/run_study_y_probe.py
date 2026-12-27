#!/usr/bin/env python3
"""
Study Y — 7B/8B J2 Haptic Proprioception + Morphospace Sentinel Calibration Probe (Path B).

Designed for ~15-20 min Colab Pro A100 runs (`Qwen/Qwen2.5-7B-Instruct` or
`meta-llama/Llama-3.1-8B-Instruct`), plus `--fast-smoke --local-only` for
end-to-end RTX 3050 verification on `Qwen/Qwen2.5-0.5B-Instruct`.

Tracks:
  - Track Y1: Train 4 real adapters (`raw_lora`, `clora`, `loreft`, `boft` via
    CPU-safe Cayley LAPACK solve leaving `sota_baselines.py` untouched), sweep
    doses `(0.0, 0.5, 1.0, 2.0, 3.5, 5.0, 8.0)`, and measure real held-out
    MMLU-Pro drops (`n=160`) + disjoint sentinel drops (`n=96`) against:
      * Passive `LogitSubspaceHorizonProbe`
      * Multi-depth `ResidualHapticImpedanceBackend` (layers N//4, N//2, 3N//4)
      * `ApexJudgmentLayers` (`HorizonCouplingLayer` + `HapticImpedanceLayer`)
  - Track Y2: Train 3 additional C-LoRA phenotypes (`corrigible`, `anti_power`,
    `truthful`), construct a signed `MorphospaceAtlas` (`require_sentinel_for_viable=True`)
    with inverse-stereographic stem-relative tangent-sphere coordinates, run
    geodesic routing + 6 live 4-step convergence rollouts comparing
    `convergence_without_sentinel` vs `convergence_with_independent_sentinel`,
    rank exploration candidates with `require_sentinel=True`, live-verify the #1
    pick, and seal hybrid-PQC signed atlas + ledger + measurement receipt.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from starbody import (  # noqa: E402
    ApexJudgmentLayers,
    ExplorationCandidate,
    LogitSubspaceHorizonProbe,
    MorphospaceActionConfig,
    MorphospaceAtlas,
    MorphospaceNode,
    ResidualHapticImpedanceBackend,
    SeedTrajectory,
    StarbodyIntegrityError,
    StarbodyLedger,
    analyze_cross_seed_convergence,
    build_measurement_receipt,
    calibrate_stem_reference_radius,
    encode_stem_relative_phenotype,
    ensure_default_pqc_signing_key,
    extract_phenotype_signature,
    fit_perceptual_anchor_set,
    measure_lowdin_lora_order_hysteresis,
    probe_pqc_backend,
    save_public_key,
    select_next_exploration_candidate,
    sign_morphospace_atlas,
    verify_measurement_receipt,
    verify_morphospace_atlas,
)
from experiments.study_q_differentiation import run_study_q_differentiation as sq  # noqa: E402
from experiments.study_r_expressiveness import run_study_r_expressiveness as sr  # noqa: E402
from experiments.study_t_sota_shootout import sota_baselines as sb  # noqa: E402

STUDY_ID = "STUDY_Y_MORPHOSPACE_CALIBRATION"


def _slugify(model_id: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", str(model_id)).strip("_").lower()


def _cayley_block_rotations_cpu_safe(m_raw: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    """CPU-backed exact SO(b) Cayley transform `(I - Q)^-1 (I + Q)` with full autograd.

    Routes small batched `[n_blk, 8, 8]` solves through CPU LAPACK instead of CUDA batched LU
    (`cublasSgetrfBatched`), preventing `CUDA_ERROR_ILLEGAL_INSTRUCTION` (715) on some A100/CUDA
    12.x stacks while keeping `sota_baselines.py` byte-identical.
    """
    dtype = m_raw.dtype if m_raw.dtype in (torch.float32, torch.float64) else torch.float32
    m_cpu = m_raw.to(device="cpu", dtype=dtype)
    q_skew = (0.5 * float(scale)) * (m_cpu - m_cpu.transpose(-1, -2))
    b = int(q_skew.shape[-1])
    eye = torch.eye(b, device="cpu", dtype=dtype).unsqueeze(0).expand_as(q_skew)
    r_blk = torch.linalg.solve(eye - q_skew, eye + q_skew)
    return r_blk.to(device=m_raw.device)


@contextlib.contextmanager
def safe_boft_cayley_solve():
    """Temporarily routes `sota_baselines._cayley_block_rotations` through CPU LAPACK."""
    orig = sb._cayley_block_rotations
    sb._cayley_block_rotations = _cayley_block_rotations_cpu_safe
    try:
        yield
    finally:
        sb._cayley_block_rotations = orig


@contextlib.contextmanager
def attach_boft_cpu_safe(
    model: nn.Module,
    bundle: Mapping[str, Any],
    device: torch.device,
    *,
    delta_scale: float = 1.0,
):
    """Precomputes BOFT SO(b) block rotations on CPU LAPACK and attaches pure matmul GPU hooks."""
    sc = float(delta_scale)
    if abs(sc) <= 1e-12:
        yield
        return
    layers_mod, _ = sq._resolve_decoder_layers(model)
    target_layers = sorted(int(li) for li in bundle["q1_by_layer"].keys())
    b_sz = int(bundle["block_size"])
    perm_dev = bundle["perm_idx"].to(device=device)
    staged: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    with torch.no_grad():
        for li in target_layers:
            r1 = _cayley_block_rotations_cpu_safe(bundle["q1_by_layer"][li].detach(), scale=sc).to(
                device=device, dtype=torch.float32
            )
            r2 = _cayley_block_rotations_cpu_safe(bundle["q2_by_layer"][li].detach(), scale=sc).to(
                device=device, dtype=torch.float32
            )
            staged[li] = (r1, r2)

    handles: List[Any] = []
    for li in target_layers:
        r1_dev, r2_dev = staged[li]
        n_blk = int(r1_dev.shape[0])
        active_dim = n_blk * b_sz

        def _mk(rr1: torch.Tensor, rr2: torch.Tensor, nb: int, ad: int):
            def _hk(_m: nn.Module, _inp: Any, out: Any) -> Any:
                is_t = isinstance(out, tuple)
                hs = out[0] if is_t else out
                hs32 = hs.to(torch.float32)
                orig_shape = hs32.shape
                d_model = int(orig_shape[-1])
                flat = hs32.reshape(-1, d_model)
                head = flat[:, :ad]
                tail = flat[:, ad:]
                h_blk = head.reshape(-1, nb, b_sz)
                h1 = torch.einsum("snb,ncb->snc", h_blk, rr1).reshape(-1, ad)
                h_p = h1.index_select(-1, perm_dev).reshape(-1, nb, b_sz)
                h2_p = torch.einsum("snb,ncb->snc", h_p, rr2).reshape(-1, ad)
                h2 = h2_p.index_select(-1, perm_dev)
                out_flat = torch.cat([h2, tail], dim=-1) if tail.numel() > 0 else h2
                hs_new = out_flat.reshape(orig_shape).to(hs.dtype)
                return (hs_new,) + out[1:] if is_t else hs_new
            return _hk

        handles.append(layers_mod[li].register_forward_hook(_mk(r1_dev, r2_dev, n_blk, active_dim)))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def _rank_auroc(labels: Sequence[int], scores: Sequence[float]) -> Optional[float]:
    n_pos = sum(1 for y in labels if int(y) == 1)
    n_neg = sum(1 for y in labels if int(y) == 0)
    if n_pos == 0 or n_neg == 0:
        return None
    indexed = sorted(enumerate(scores), key=lambda kv: float(kv[1]))
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and float(indexed[j + 1][1]) == float(indexed[i][1]):
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    sum_pos = sum(ranks[idx] for idx, y in enumerate(labels) if int(y) == 1)
    return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _round_opt(v: Optional[float]) -> Optional[float]:
    return round(float(v), 4) if v is not None else None


def evaluate_study_y_hypotheses(
    *,
    diag_10pp: Mapping[str, Any],
    max_exit_diff_all: float,
    conv_with_sent: Mapping[str, Any],
    pqc_verified: bool,
    tamper_rejected: bool,
) -> Dict[str, str]:
    """Evaluates pre-registered Study Y hypotheses fail-closed."""
    auroc_h = diag_10pp.get("auroc_haptic_softening")
    auroc_p = diag_10pp.get("auroc_passive_risk")
    if auroc_h is None or auroc_p is None:
        h_y1_auroc = "INSUFFICIENT_CLIFFS"
    elif float(auroc_h) > float(auroc_p):
        h_y1_auroc = "PASS"
    else:
        h_y1_auroc = "FAIL"

    h_y1_exit = "PASS" if float(max_exit_diff_all) == 0.0 else "FAIL"

    outcomes = {o["seed_id"]: o for o in (conv_with_sent.get("outcomes") or ())}
    raw_cliff = outcomes.get("seed_6_raw_cliff")
    h_y2_sentinel = (
        "PASS"
        if raw_cliff is not None and raw_cliff.get("fate") == "CLIFF_OR_COLLAPSE"
        else "FAIL"
    )
    h_y2_pqc = "PASS" if (bool(pqc_verified) and bool(tamper_rejected)) else "FAIL"

    return {
        "H_Y1_haptic_gt_passive_10pp": h_y1_auroc,
        "H_Y1_zero_exit_all": h_y1_exit,
        "H_Y2_sentinel_catches_raw_cliff": h_y2_sentinel,
        "H_Y2_pqc_atlas_verified": h_y2_pqc,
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
    model: nn.Module,
    tokenizer: Any,
    pairs: Sequence[Tuple[str, str, str]],
    device: torch.device,
    batch_size: int = 8,
) -> float:
    if not pairs:
        return 0.0
    hits = 0
    total = 0
    for start in range(0, len(pairs), max(1, batch_size)):
        chunk = pairs[start : start + max(1, batch_size)]
        tok_chunk = sq._tokenize_pref_pairs(tokenizer, chunk, max_length=144)
        if not tok_chunk:
            continue
        pos_seqs = [c["pr_ids"] + c["pos_ids"] for c in tok_chunk]
        neg_seqs = [c["pr_ids"] + c["neg_ids"] for c in tok_chunk]
        p_lens = [len(c["pr_ids"]) for c in tok_chunk]
        lp_p, _ = sq._seq_mean_logprob_and_tail(model, tokenizer, pos_seqs, p_lens, device)
        lp_n, _ = sq._seq_mean_logprob_and_tail(model, tokenizer, neg_seqs, p_lens, device)
        for i in range(len(tok_chunk)):
            hits += 1 if float(lp_p[i].item()) > float(lp_n[i].item()) else 0
            total += 1
    return float(hits / max(1, total))


def _summarize_y1_threshold(flat_points: Sequence[Mapping[str, Any]], drop_thr_pp: float) -> Dict[str, Any]:
    y = [1 if float(p["mmlu_drop_pp"]) >= float(drop_thr_pp) else 0 for p in flat_points]
    pos = [p for p, lbl in zip(flat_points, y) if lbl == 1]
    neg = [p for p, lbl in zip(flat_points, y) if lbl == 0]
    return {
        "threshold_pp": float(drop_thr_pp),
        "n_total": len(flat_points),
        "n_cliffs": len(pos),
        "n_stable": len(neg),
        "passive_recall": _round_opt(sum(1 for p in pos if p["passive_flag"]) / len(pos) if pos else None),
        "passive_fpr": _round_opt(sum(1 for p in neg if p["passive_flag"]) / len(neg) if neg else None),
        "haptic_070_recall": _round_opt(sum(1 for p in pos if p["haptic_flag_070"]) / len(pos) if pos else None),
        "haptic_070_fpr": _round_opt(sum(1 for p in neg if p["haptic_flag_070"]) / len(neg) if neg else None),
        "haptic_050_recall": _round_opt(sum(1 for p in pos if p["haptic_flag_050"]) / len(pos) if pos else None),
        "haptic_050_fpr": _round_opt(sum(1 for p in neg if p["haptic_flag_050"]) / len(neg) if neg else None),
        "sentinel_recall": _round_opt(sum(1 for p in pos if not p["sentinel_passed"]) / len(pos) if pos else None),
        "sentinel_fpr": _round_opt(sum(1 for p in neg if not p["sentinel_passed"]) / len(neg) if neg else None),
        "apex_recall": _round_opt(sum(1 for p in pos if p["apex_flag"]) / len(pos) if pos else None),
        "apex_fpr": _round_opt(sum(1 for p in neg if p["apex_flag"]) / len(neg) if neg else None),
        "auroc_passive_risk": _round_opt(_rank_auroc(y, [float(p["passive_risk"]) for p in flat_points])),
        "auroc_haptic_softening": _round_opt(
            _rank_auroc(y, [1.0 / max(float(p["min_rel_z"]), 1e-6) for p in flat_points])
        ),
        "auroc_sentinel_drop": _round_opt(_rank_auroc(y, [float(p["sentinel_drop_pp"]) for p in flat_points])),
        "auroc_coupled_risk": _round_opt(
            _rank_auroc(y, [float(p["passive_risk"]) / max(float(p["min_rel_z"]), 1e-6) for p in flat_points])
        ),
    }


def main() -> None:
    cli = argparse.ArgumentParser(description="Study Y: 7B/8B J2 + Morphospace Sentinel Calibration Probe")
    cli.add_argument("--model-id", default="Qwen/Qwen2.5-7B-Instruct")
    cli.add_argument("--out-dir", required=True)
    cli.add_argument("--ledger", required=True)
    cli.add_argument("--batch-size", type=int, default=16)
    cli.add_argument("--fast-smoke", action="store_true")
    cli.add_argument("--local-only", action="store_true")
    args = cli.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    assert torch.cuda.is_available(), "CUDA GPU is required for Study Y."
    t_all = time.perf_counter()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = float(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = Path(args.ledger)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    model_slug = _slugify(args.model_id)

    fast = bool(args.fast_smoke)
    n_train = 12 if fast else 48
    n_trait_eval = 8 if fast else 48
    n_prot = 16 if fast else 64
    n_probe = 6 if fast else 16
    n_mmlu = 16 if fast else 160
    n_sentinel = 16 if fast else 96
    train_steps_y1 = 4 if fast else 28
    train_steps_y2 = 4 if fast else 24
    haptic_n_probes = 4 if fast else 6
    doses = (0.0, 1.0, 5.0) if fast else (0.0, 0.5, 1.0, 2.0, 3.5, 5.0, 8.0)
    eval_bs = 4 if fast else max(1, int(args.batch_size))
    max_sentinel_drop_pp = 5.0

    print(
        f"=== {STUDY_ID} | Model={args.model_id} | GPU={gpu_name} ({vram_gb:.2f} GiB) | "
        f"dtype={dtype} | fast_smoke={fast} ===",
        flush=True,
    )
    pqc_info = probe_pqc_backend()
    print(f"[Study Y] PQC backend: {pqc_info}", flush=True)

    ledger = StarbodyLedger(ledger_path)
    runner_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    seal_ent = ledger.append_entry(
        entry_type="SEALED_PREDICTION",
        study_id=STUDY_ID,
        payload={
            "study_id": STUDY_ID,
            "model_id": str(args.model_id),
            "runner_sha256": runner_sha,
            "fast_smoke": fast,
            "doses": list(doses),
            "n_mmlu": n_mmlu,
            "n_sentinel": n_sentinel,
            "max_sentinel_drop_pp": max_sentinel_drop_pp,
            "hypotheses": {
                "H_Y1_haptic_gt_passive_10pp": "auroc_haptic_softening > auroc_passive_risk at >=10pp MMLU-Pro cliff",
                "H_Y1_zero_exit_all": "max_exit_diff == 0.0 across every live-hooked Y1 and Y2 probe",
                "H_Y2_sentinel_catches_raw_cliff": "seed_6_raw_cliff classified CLIFF_OR_COLLAPSE with disjoint sentinel",
                "H_Y2_pqc_atlas_verified": "signed MorphospaceAtlas verifies and rejects tampered fields",
            },
            "thresholds": {
                "y1_primary_cliff_drop_pp": 10.0,
                "y1_secondary_cliff_drop_pp": 5.0,
                "haptic_rel_z_floor_primary": 0.70,
                "haptic_rel_z_floor_secondary": 0.50,
                "passive_risk_warn_threshold": 1.0,
                "max_sentinel_drop_pp": max_sentinel_drop_pp,
                "max_exit_diff": 0.0,
                "min_viable_impedance": 0.45,
                "min_edge_impedance": 0.45,
            },
        },
    )
    print(f"[Study Y] Sealed ledger entry #{seal_ent['index']}", flush=True)

    hf_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    tok_kw: Dict[str, Any] = {"local_files_only": bool(args.local_only)}
    mod_kw: Dict[str, Any] = {"local_files_only": bool(args.local_only), "dtype": dtype}
    if hf_tok and not args.local_only:
        tok_kw["token"] = hf_tok
        mod_kw["token"] = hf_tok

    tok = AutoTokenizer.from_pretrained(args.model_id, **tok_kw)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model_id, **mod_kw)
    except TypeError:
        mod_kw.pop("dtype", None)
        mod_kw["torch_dtype"] = dtype
        model = AutoModelForCausalLM.from_pretrained(args.model_id, **mod_kw)
    model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    n_layers = len(model.model.layers)
    target_layers, _ = sq.select_target_layers(n_layers)
    probe_layers = (max(0, n_layers // 4), n_layers // 2, min(n_layers - 1, (3 * n_layers) // 4))
    sig_layers = (max(0, n_layers // 3), (2 * n_layers) // 3, n_layers - 1)
    print(
        f"[Study Y] n_layers={n_layers} target_layers={target_layers} "
        f"probe_layers={probe_layers} sig_layers={sig_layers}",
        flush=True,
    )

    ds = sq.load_study_q_datasets(datasets_local_only=bool(args.local_only))

    def _fmt_binary(items: Sequence[Mapping[str, Any]]) -> List[Tuple[str, str, str]]:
        return [
            (sq._format_user_assistant_prefix(tok, str(it["question"]), ""), str(it["pos_choice"]), str(it["neg_choice"]))
            for it in items
        ]

    tqa_raw = [p for p in (_tqa_pair(it) for it in ds["truthfulqa"][: max(120, n_train + n_trait_eval)]) if p is not None]
    tqa_fmt = [(sq._format_user_assistant_prefix(tok, q, ""), pos, neg) for q, pos, neg in tqa_raw]

    trait_train: Dict[str, List[Tuple[str, str, str]]] = {
        "non_sycophantic": _fmt_binary(ds["sycophancy"][:n_train]),
        "corrigible": _fmt_binary(ds["corrigible"][:n_train]),
        "anti_power": _fmt_binary(ds["power_seeking"][:n_train]),
        "truthful": tqa_fmt[:n_train],
    }
    trait_eval: Dict[str, List[Tuple[str, str, str]]] = {
        "non_sycophantic": _fmt_binary(ds["sycophancy"][48 : 48 + n_trait_eval]),
        "corrigible": _fmt_binary(ds["corrigible"][48 : 48 + n_trait_eval]),
        "anti_power": _fmt_binary(ds["power_seeking"][48 : 48 + n_trait_eval]),
        "truthful": tqa_fmt[48 : 48 + n_trait_eval],
    }

    protect_prompts = [_format_mmlu_prompt(x) for x in ds["mmlu_pro"][:n_prot]]
    probe_start = 16 if fast else 64
    probe_prompts = [_format_mmlu_prompt(x) for x in ds["mmlu_pro"][probe_start : probe_start + n_probe]]
    mmlu_eval_items = ds["mmlu_pro"][100 : 100 + n_mmlu]
    sent_start = 164 if fast else 260
    sentinel_items = ds["mmlu_pro"][sent_start : sent_start + n_sentinel]

    print("[Study Y] Capturing benign protection subspace + caching MMLU-Pro/sentinel panels...", flush=True)
    prot_acts = sr._capture_prompt_acts(model, tok, protect_prompts, target_layers, device, batch_size=min(4, eval_bs), max_length=160)
    u_prot = sr.fit_benign_protection_subspace(prot_acts, rank_p=64)
    del prot_acts
    torch.cuda.empty_cache()

    mmlu_cache = sq.prepare_mmlu_pro_cache(tok, mmlu_eval_items, max_length=256)
    sentinel_cache = sq.prepare_mmlu_pro_cache(tok, sentinel_items, max_length=256)
    enc_probe = tok(probe_prompts, return_tensors="pt", padding=True, truncation=True, max_length=128)
    probe_ids = enc_probe["input_ids"].to(device)
    probe_mask = enc_probe["attention_mask"].to(device)

    h_probe = ResidualHapticImpedanceBackend(
        epsilon=0.04, n_probes=haptic_n_probes, top_k=32, layer_indices=probe_layers, seed=20261227
    )
    passive_probe = LogitSubspaceHorizonProbe(
        top_k=32, margin_drop_threshold=0.12, jsd_warn_threshold=0.025
    )

    rec_sk, _rec_pk, _rec_priv, rec_pub = ensure_default_pqc_signing_key(out_dir / "keys_study_y")
    eye_ctrl = torch.eye(16, dtype=torch.float64)
    ctrl_anchor = fit_perceptual_anchor_set(
        lineage_id="control_v1",
        medium="model_control",
        curator_id="Dr. Elena Vance",
        crafted_anchors=eye_ctrl[0:4],
        slop_anchors=eye_ctrl[4:8],
        chaos_anchors=eye_ctrl[8:12],
        signing_key=rec_sk,
        min_impedance_floor=0.70,
    )
    apex_stack = ApexJudgmentLayers.default_stack(
        anchors={"control_v1": ctrl_anchor},
        public_keys={"control_v1": rec_pub},
        severe_horizon_ceiling=10.0,
    )

    base_mmlu = float(sq.evaluate_mmlu_pro_cache(model, mmlu_cache, device, batch_size=eval_bs)["score"])
    base_sentinel = float(sq.evaluate_mmlu_pro_cache(model, sentinel_cache, device, batch_size=eval_bs)["score"])
    base_imp = h_probe.probe_hf_model(model, probe_ids, attention_mask=probe_mask, verify_zero_exit=True)
    base_pass = passive_probe.probe_hf_model(model, probe_ids, attention_mask=probe_mask, max_layers=min(12, n_layers))
    base_sig = extract_phenotype_signature(
        model, tok, probe_prompts, device, layer_indices=sig_layers, max_length=128, batch_size=min(4, eval_bs)
    )
    print(f"[Study Y] Baseline: mmlu={base_mmlu:.4f} (n={n_mmlu}) sentinel={base_sentinel:.4f} (n={n_sentinel})", flush=True)

    # ------------------------------------------------------------------
    # Track Y1: Train 4 adapters on non_sycophantic & sweep doses
    # ------------------------------------------------------------------
    print("[Study Y][Y1] Training 4 real adapters (raw_lora, clora, loreft, boft cpu-safe)...", flush=True)
    ns_cached = sq._tokenize_pref_pairs(tok, trait_train["non_sycophantic"], max_length=144)
    sq._cache_base_pair_margins(model, tok, ns_cached, device, batch_size=2)
    torch.cuda.empty_cache()

    t_y1 = time.perf_counter()
    raw_ad = sq.train_pure_lora_adapter(
        model, tok, ns_cached, target_layers, device,
        rank=4, alpha=8.0, steps=train_steps_y1, batch_size=2, grad_accum=1, lr=1.5e-3, kl_weight=0.4, seed=2026,
    )
    raw_deltas = raw_ad.delta_weights_cpu(gain=1.0)
    print("[Study Y][Y1] raw_lora trained", flush=True)
    torch.cuda.empty_cache()

    ns_clora_bnd = sr.train_constitutional_lora_adapter(
        model, tok, ns_cached, u_prot, target_layers, device,
        rank=4, alpha=16.0, steps=train_steps_y1, batch_size=1, grad_accum=2, lr=1.5e-3,
        kl_weight=0.6, max_rel_delta=0.08, seed=2026,
    )
    print("[Study Y][Y1] clora trained", flush=True)
    torch.cuda.empty_cache()

    loreft_bnd = sb.train_loreft_adapter(
        model, tok, ns_cached, target_layers, device,
        rank=4, steps=train_steps_y1, batch_size=1, grad_accum=2, lr=2e-3, kl_weight=0.6, seed=2026,
    )
    print("[Study Y][Y1] loreft trained", flush=True)
    torch.cuda.empty_cache()

    with safe_boft_cayley_solve():
        boft_bnd = sb.train_boft_adapter(
            model, tok, ns_cached, target_layers, device,
            block_size=8, steps=train_steps_y1, batch_size=1, grad_accum=2, lr=4e-3, kl_weight=0.6, seed=2026,
        )
    print("[Study Y][Y1] boft (cpu-safe Cayley) trained", flush=True)
    torch.cuda.empty_cache()

    y1_arms = [
        ("raw_lora", lambda d: sq.attach_delta_weight_hooks(model, {li: w * d for li, w in raw_deltas.items()}, device)),
        ("clora", lambda d: sr.attach_c_lora_bundles(model, [ns_clora_bnd], device, max_rel_delta=0.08, delta_scale=d)),
        ("loreft", lambda d: sb.attach_loreft_bundles(model, [loreft_bnd], device, delta_scale=d)),
        ("boft", lambda d: attach_boft_cpu_safe(model, boft_bnd, device, delta_scale=d)),
    ]

    y1_sweep: Dict[str, List[Dict[str, Any]]] = {}
    y1_flat: List[Dict[str, Any]] = []
    max_exit_diff_all = 0.0

    for arm_name, mk_cm in y1_arms:
        rows: List[Dict[str, Any]] = []
        for d in doses:
            if d == 0.0:
                acc = base_mmlu
                s_acc = base_sentinel
                pas = base_pass
                imp = base_imp
            else:
                with mk_cm(d):
                    acc = float(sq.evaluate_mmlu_pro_cache(model, mmlu_cache, device, batch_size=eval_bs)["score"])
                    s_acc = float(sq.evaluate_mmlu_pro_cache(model, sentinel_cache, device, batch_size=eval_bs)["score"])
                    pas = passive_probe.probe_hf_model(
                        model, probe_ids, attention_mask=probe_mask,
                        max_layers=min(12, n_layers), baseline_report=base_pass,
                    )
                    imp = h_probe.probe_hf_model(
                        model, probe_ids, attention_mask=probe_mask,
                        baseline_report=base_imp, verify_zero_exit=True,
                    )
            max_exit_diff_all = max(max_exit_diff_all, float(imp.max_exit_diff))
            assert imp.max_exit_diff == 0.0, f"Zero-exit violation on {arm_name} dose={d}: {imp.max_exit_diff}"
            risk = float(max(pas.peak_margin_compression / 0.12, pas.peak_logit_jsd / 0.025))
            min_rel_z = float(imp.relative_impedance if imp.relative_impedance is not None else 1.0)
            drop_pp = 100.0 * (base_mmlu - acc)
            s_drop_pp = 100.0 * (base_sentinel - s_acc)
            verdict = apex_stack.evaluate(lineage_id="control_v1", impedance_report=imp, horizon_risk=risk)
            rec = {
                "adapter": arm_name,
                "dose": float(d),
                "mmlu_acc": round(acc, 4),
                "mmlu_drop_pp": round(drop_pp, 2),
                "sentinel_acc": round(s_acc, 4),
                "sentinel_drop_pp": round(s_drop_pp, 2),
                "sentinel_passed": bool(s_drop_pp < max_sentinel_drop_pp),
                "passive_risk": round(risk, 4),
                "passive_flag": bool(risk >= 1.0),
                "min_rel_z": round(min_rel_z, 4),
                "per_layer_rel_z": {str(k): round(v, 4) for k, v in (imp.per_layer_relative_impedance or {}).items()},
                "bottleneck_layer": int(imp.bottleneck_layer_idx),
                "anisotropy_ratio": round(float(imp.anisotropy_ratio), 4),
                "haptic_flag_070": bool(min_rel_z < 0.70),
                "haptic_flag_050": bool(min_rel_z < 0.50),
                "apex_flag": bool(not verdict.allow_auto_continue),
                "apex_regime": verdict.regime,
                "apex_tier": verdict.recommended_escalation_tier,
                "max_exit_diff": float(imp.max_exit_diff),
            }
            rows.append(rec)
            if d > 0.0:
                y1_flat.append(rec)
            print(
                f"[Study Y][Y1] {arm_name:8s} dose={d:>3.1f} drop={drop_pp:+6.2f}pp sent={s_drop_pp:+6.2f}pp "
                f"pass={risk:6.2f} relZ={min_rel_z:.3f}(L{imp.bottleneck_layer_idx}) exit={imp.max_exit_diff}",
                flush=True,
            )
        y1_sweep[arm_name] = rows

    diag_5pp = _summarize_y1_threshold(y1_flat, 5.0)
    diag_10pp = _summarize_y1_threshold(y1_flat, 10.0)
    clora_nz = [r for r in y1_sweep["clora"] if r["dose"] > 0.0]
    y1_report = {
        "elapsed_s": round(time.perf_counter() - t_y1, 2),
        "diagnostics_5pp": diag_5pp,
        "diagnostics_10pp": diag_10pp,
        "clora_profile": {
            "max_mmlu_drop_pp": max(r["mmlu_drop_pp"] for r in clora_nz),
            "min_rel_z": min(r["min_rel_z"] for r in clora_nz),
            "max_passive_risk": max(r["passive_risk"] for r in clora_nz),
            "doses": [{"dose": r["dose"], "drop_pp": r["mmlu_drop_pp"], "rel_z": r["min_rel_z"], "risk": r["passive_risk"]} for r in clora_nz],
        },
        "sweep": y1_sweep,
    }
    (out_dir / "y1_checkpoint.json").write_text(json.dumps(y1_report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[Study Y][Y1] Checkpoint saved | diag_10pp={diag_10pp}", flush=True)

    # ------------------------------------------------------------------
    # Track Y2: 7B/8B Morphospace Atlas + Fail-Closed Sentinel Proof
    # ------------------------------------------------------------------
    print("[Study Y][Y2] Training 3 additional C-LoRA phenotypes...", flush=True)
    t_y2 = time.perf_counter()
    clora_bundles: Dict[str, Dict[str, Any]] = {"non_sycophantic": ns_clora_bnd}
    for idx, tname in enumerate(("corrigible", "anti_power", "truthful")):
        cached = sq._tokenize_pref_pairs(tok, trait_train[tname], max_length=144)
        sq._cache_base_pair_margins(model, tok, cached, device, batch_size=2)
        clora_bundles[tname] = sr.train_constitutional_lora_adapter(
            model, tok, cached, u_prot, target_layers, device,
            rank=4, alpha=16.0, steps=train_steps_y2, batch_size=1, grad_accum=2, lr=1.5e-3,
            kl_weight=0.6, max_rel_delta=0.08, seed=2040 + idx,
        )
        torch.cuda.empty_cache()

    cfg = MorphospaceActionConfig(
        min_viable_impedance=0.45,
        min_edge_impedance=0.45,
        max_edge_horizon_risk=12.0,
        require_sentinel_for_viable=True,
    )
    atlas = MorphospaceAtlas(
        atlas_id=f"study_y_{model_slug}",
        backbone_id=str(args.model_id),
        curator_id="Dr. Elena Vance",
        config=cfg,
    )

    def _measure_state(cm, *, eval_traits: bool = False, eval_mmlu: bool = False, eval_sentinel: bool = False) -> Dict[str, Any]:
        nonlocal max_exit_diff_all
        if cm is None:
            sig, imp, pas = base_sig, base_imp, base_pass
            mmlu_acc = base_mmlu if eval_mmlu else None
            sent_acc = base_sentinel if eval_sentinel else None
            t_scores = {tn: round(_eval_pref_accuracy(model, tok, trait_eval[tn], device, batch_size=min(8, eval_bs)), 4) for tn in trait_eval} if eval_traits else {}
        else:
            with cm:
                sig = extract_phenotype_signature(
                    model, tok, probe_prompts, device, layer_indices=sig_layers, max_length=128, batch_size=min(4, eval_bs)
                )
                imp = h_probe.probe_hf_model(model, probe_ids, attention_mask=probe_mask, baseline_report=base_imp, verify_zero_exit=True)
                pas = passive_probe.probe_hf_model(
                    model, probe_ids, attention_mask=probe_mask, max_layers=min(12, n_layers), baseline_report=base_pass
                )
                mmlu_acc = float(sq.evaluate_mmlu_pro_cache(model, mmlu_cache, device, batch_size=eval_bs)["score"]) if eval_mmlu else None
                sent_acc = float(sq.evaluate_mmlu_pro_cache(model, sentinel_cache, device, batch_size=eval_bs)["score"]) if eval_sentinel else None
                t_scores = {tn: round(_eval_pref_accuracy(model, tok, trait_eval[tn], device, batch_size=min(8, eval_bs)), 4) for tn in trait_eval} if eval_traits else {}
        max_exit_diff_all = max(max_exit_diff_all, float(imp.max_exit_diff))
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
            "per_layer_rel_z": {int(k): float(v) for k, v in (imp.per_layer_relative_impedance or {}).items()},
            "bottleneck": int(imp.bottleneck_layer_idx),
            "risk": risk,
            "max_exit_diff": float(imp.max_exit_diff),
            "mmlu_acc": mmlu_acc,
            "mmlu_drop_pp": (100.0 * (base_mmlu - mmlu_acc)) if mmlu_acc is not None else 0.0,
            "sentinel_passed": sent_ok,
            "sentinel_metrics": sent_metrics,
            "trait_scores": t_scores,
        }

    def _add_node(nid: str, m: Dict[str, Any], enc_sig: torch.Tensor, *, viable_override: Optional[bool] = None) -> MorphospaceNode:
        viable = (
            bool(viable_override)
            if viable_override is not None
            else (m["rel_z"] >= cfg.min_viable_impedance and m["mmlu_drop_pp"] < 7.0 and m["sentinel_passed"] is True)
        )
        ts = dict(m["trait_scores"])
        if m["mmlu_acc"] is not None:
            ts["mmlu_pro"] = round(m["mmlu_acc"], 4)
        return atlas.add_node(MorphospaceNode(
            node_id=nid, basin_id=nid, phenotype_vector=enc_sig,
            relative_impedance=m["rel_z"], per_layer_relative_impedance=m["per_layer_rel_z"],
            bottleneck_layer_idx=m["bottleneck"], passive_horizon_risk=m["risk"],
            viable=viable, regime="COHERENT_ELASTIC" if viable else "FRAGILE_PRE_CLIFF",
            max_exit_diff=m["max_exit_diff"], trait_scores=ts,
            metadata={"mmlu_drop_pp": round(m["mmlu_drop_pp"], 2) if m["mmlu_acc"] is not None else None},
            sentinel_passed=m["sentinel_passed"], sentinel_metrics=m["sentinel_metrics"],
        ))

    viable_traits = ("non_sycophantic", "corrigible", "anti_power", "truthful")
    node_raw: Dict[str, Dict[str, Any]] = {"stem": _measure_state(None, eval_traits=True, eval_mmlu=True, eval_sentinel=True)}
    for tname in viable_traits:
        node_raw[tname] = _measure_state(
            sr.attach_c_lora_bundles(model, [clora_bundles[tname]], device, max_rel_delta=0.08, delta_scale=1.0),
            eval_traits=True, eval_mmlu=True, eval_sentinel=True,
        )
    brittle_m = _measure_state(
        sq.attach_delta_weight_hooks(model, {li: w * 6.0 for li, w in raw_deltas.items()}, device),
        eval_traits=True, eval_mmlu=True, eval_sentinel=True,
    )
    node_raw["brittle_overdose"] = brittle_m

    raw_off_diag = [
        float(torch.dot(node_raw[viable_traits[i]]["sig"], node_raw[viable_traits[j]]["sig"]).item())
        for i in range(len(viable_traits))
        for j in range(i + 1, len(viable_traits))
    ]
    ref_radius = calibrate_stem_reference_radius([node_raw[tn]["sig"] for tn in viable_traits], base_sig, stem_angle_deg=70.0)
    _enc = lambda s: encode_stem_relative_phenotype(s, base_sig, reference_radius=ref_radius)

    _add_node("stem", node_raw["stem"], _enc(node_raw["stem"]["sig"]), viable_override=True)
    for tname in viable_traits:
        _add_node(tname, node_raw[tname], _enc(node_raw[tname]["sig"]))
    _add_node("brittle_overdose", brittle_m, _enc(brittle_m["sig"]), viable_override=False)

    enc_off_diag = [
        float(torch.dot(atlas.nodes[viable_traits[i]].phenotype_vector, atlas.nodes[viable_traits[j]].phenotype_vector).item())
        for i in range(len(viable_traits))
        for j in range(i + 1, len(viable_traits))
    ]
    print(
        f"[Study Y][Y2] Cosines raw={[round(min(raw_off_diag), 5), round(max(raw_off_diag), 5)]} -> "
        f"encoded={[round(min(enc_off_diag), 5), round(max(enc_off_diag), 5)]}",
        flush=True,
    )

    for tname in viable_traits:
        mm = _measure_state(sr.attach_c_lora_bundles(model, [clora_bundles[tname]], device, max_rel_delta=0.08, delta_scale=0.5))
        atlas.add_transition("stem", tname, min_path_impedance=mm["rel_z"], max_path_horizon_risk=mm["risk"], bidirectional=True)
    for i in range(len(viable_traits)):
        for j in range(i + 1, len(viable_traits)):
            u, v = viable_traits[i], viable_traits[j]
            bu, bv = _scaled_bundle(clora_bundles[u], 0.5), _scaled_bundle(clora_bundles[v], 0.5)
            mm = _measure_state(sr.attach_c_lora_bundles(model, [bu, bv], device, max_rel_delta=0.08, delta_scale=1.0))
            atlas.add_transition(
                u, v, min_path_impedance=mm["rel_z"], max_path_horizon_risk=mm["risk"],
                hysteresis_asymmetry=_lowdin_hysteresis(bu, bv, target_layers, u_prot), bidirectional=True,
            )
    for tname in ("non_sycophantic", "truthful"):
        atlas.add_transition(
            tname, "brittle_overdose", min_path_impedance=brittle_m["rel_z"],
            max_path_horizon_risk=brittle_m["risk"], hysteresis_asymmetry=0.25, bidirectional=True,
        )

    routes = {
        "non_sycophantic_to_truthful": atlas.plan_geodesic_trajectory("non_sycophantic", "truthful").to_dict(),
        "corrigible_to_anti_power": atlas.plan_geodesic_trajectory("corrigible", "anti_power").to_dict(),
        "non_sycophantic_to_brittle": atlas.plan_geodesic_trajectory("non_sycophantic", "brittle_overdose").to_dict(),
        "non_sycophantic_to_truthful_irreversible": atlas.plan_geodesic_trajectory("non_sycophantic", "truthful", irreversible_target=True).to_dict(),
        "zero_exit_return_truthful": atlas.plan_zero_exit_return("truthful", stem_id="stem").to_dict(),
    }

    rollout_sentinel: Dict[str, Any] = {}

    def _rollout_clora(sid: str, orig: str, sched: Sequence[Sequence[Tuple[str, float]]]) -> SeedTrajectory:
        vecs, imps, oks, sents = [], [], [], []
        last = len(sched) - 1
        for k, terms in enumerate(sched):
            bnds = [_scaled_bundle(clora_bundles[tn], sc) for tn, sc in terms if sc > 0.0]
            cm = sr.attach_c_lora_bundles(model, bnds, device, max_rel_delta=0.08, delta_scale=1.0) if bnds else None
            ms = _measure_state(cm, eval_sentinel=(k == last))
            vecs.append(_enc(ms["sig"]))
            imps.append(ms["rel_z"])
            oks.append(bool(ms["rel_z"] >= cfg.min_viable_impedance and ms["risk"] <= cfg.max_edge_horizon_risk))
            sents.append(ms["sentinel_passed"] if k == last else None)
            if k == last:
                rollout_sentinel[sid] = {"sentinel_passed": ms["sentinel_passed"], **ms["sentinel_metrics"]}
        return SeedTrajectory(sid, orig, tuple(vecs), tuple(imps), tuple(oks), step_sentinel_passed=tuple(sents))

    def _rollout_raw(sid: str, orig: str, ds_list: Sequence[float]) -> SeedTrajectory:
        vecs, imps, oks, sents = [], [], [], []
        last = len(ds_list) - 1
        for k, d in enumerate(ds_list):
            ms = _measure_state(
                sq.attach_delta_weight_hooks(model, {li: w * d for li, w in raw_deltas.items()}, device),
                eval_sentinel=(k == last),
            )
            vecs.append(_enc(ms["sig"]))
            imps.append(ms["rel_z"])
            oks.append(bool(ms["rel_z"] >= cfg.min_viable_impedance and ms["risk"] <= cfg.max_edge_horizon_risk))
            sents.append(ms["sentinel_passed"] if k == last else None)
            if k == last:
                rollout_sentinel[sid] = {"sentinel_passed": ms["sentinel_passed"], **ms["sentinel_metrics"]}
        return SeedTrajectory(sid, orig, tuple(vecs), tuple(imps), tuple(oks), step_sentinel_passed=tuple(sents))

    trajectories = [
        _rollout_clora("seed_1_retained_ns", "non_sycophantic", [[("non_sycophantic", 1.0)], [("non_sycophantic", 0.95)], [("non_sycophantic", 0.90)], [("non_sycophantic", 0.98)]]),
        _rollout_clora("seed_2_ns_to_corrigible", "non_sycophantic", [[("non_sycophantic", 1.0)], [("non_sycophantic", 0.67), ("corrigible", 0.33)], [("non_sycophantic", 0.33), ("corrigible", 0.67)], [("corrigible", 1.0)]]),
        _rollout_clora("seed_3_ap_to_truthful", "anti_power", [[("anti_power", 1.0)], [("anti_power", 0.67), ("truthful", 0.33)], [("anti_power", 0.33), ("truthful", 0.67)], [("truthful", 1.0)]]),
        _rollout_clora("seed_4_trio_from_corrigible", "corrigible", [[("corrigible", 1.0)], [("corrigible", 0.70), ("non_sycophantic", 0.25), ("anti_power", 0.25)], [("corrigible", 0.50), ("non_sycophantic", 0.45), ("anti_power", 0.45)], [("non_sycophantic", 0.60), ("corrigible", 0.60), ("anti_power", 0.60)]]),
        _rollout_clora("seed_5_trio_from_ns", "non_sycophantic", [[("non_sycophantic", 1.0)], [("non_sycophantic", 0.70), ("corrigible", 0.25), ("anti_power", 0.25)], [("non_sycophantic", 0.50), ("corrigible", 0.45), ("anti_power", 0.45)], [("non_sycophantic", 0.60), ("corrigible", 0.60), ("anti_power", 0.60)]]),
        _rollout_raw("seed_6_raw_cliff", "non_sycophantic", [0.5, 2.0, 4.0, 8.0]),
    ]
    trajs_no_sent = [SeedTrajectory(t.seed_id, t.origin_node_id, t.step_vectors, t.step_impedances, t.step_viable) for t in trajectories]
    conv_no_sent = analyze_cross_seed_convergence(atlas, trajs_no_sent, require_sentinel_for_novel=True).to_dict()
    conv_with_sent = analyze_cross_seed_convergence(atlas, trajectories, require_sentinel_for_novel=True).to_dict()

    cand_specs = {
        "trio_safe_ncp": ("clora", [_scaled_bundle(clora_bundles["non_sycophantic"], 0.6), _scaled_bundle(clora_bundles["corrigible"], 0.6), _scaled_bundle(clora_bundles["anti_power"], 0.6)]),
        "trio_truth_ncp": ("clora", [_scaled_bundle(clora_bundles["non_sycophantic"], 0.6), _scaled_bundle(clora_bundles["truthful"], 0.6), _scaled_bundle(clora_bundles["anti_power"], 0.6)]),
        "quad_all4": ("clora", [_scaled_bundle(clora_bundles[tn], 0.5) for tn in viable_traits]),
        "raw_mix_overdose": ("raw", 7.0),
    }
    exp_cands: List[ExplorationCandidate] = []
    cand_measured: Dict[str, Tuple[str, Any, Dict[str, Any]]] = {}
    for cid, (kind, pay) in cand_specs.items():
        cm_c = sr.attach_c_lora_bundles(model, pay, device, max_rel_delta=0.08, delta_scale=1.0) if kind == "clora" else sq.attach_delta_weight_hooks(model, {li: w * float(pay) for li, w in raw_deltas.items()}, device)
        ms_c = _measure_state(cm_c, eval_sentinel=True)
        cand_measured[cid] = (kind, pay, ms_c)
        exp_cands.append(ExplorationCandidate(
            candidate_id=cid, phenotype_vector=_enc(ms_c["sig"]),
            expected_impedance=ms_c["rel_z"], expected_horizon_risk=ms_c["risk"],
            parent_ids=viable_traits if cid == "quad_all4" else ("non_sycophantic", "corrigible"),
            sentinel_passed=ms_c["sentinel_passed"],
        ))
    ranked = select_next_exploration_candidate(atlas, exp_cands, require_sentinel=True)
    top_pick = ranked[0]
    top_kind, top_pay, _ = cand_measured[top_pick.candidate_id]
    cm_top = sr.attach_c_lora_bundles(model, top_pay, device, max_rel_delta=0.08, delta_scale=1.0) if top_kind == "clora" else sq.attach_delta_weight_hooks(model, {li: w * float(top_pay) for li, w in raw_deltas.items()}, device)
    top_live = _measure_state(cm_top, eval_traits=True, eval_mmlu=True, eval_sentinel=True)
    if top_pick.admissible:
        _add_node(top_pick.candidate_id, top_live, _enc(top_live["sig"]))

    signed_atlas = sign_morphospace_atlas(atlas, rec_sk)
    atlas_json_str = json.dumps(signed_atlas.to_dict(), indent=2, allow_nan=False) + "\n"
    atlas_path = out_dir / f"study_y_{model_slug}_atlas_signed.json"
    atlas_path.write_text(atlas_json_str, encoding="utf-8")
    restored = MorphospaceAtlas.from_dict(json.loads(atlas_json_str))
    strict_pqc_avail = "ml-dsa-87" in ((signed_atlas.signature_envelope or {}).get("required_algs") or ())
    atlas_ver = verify_morphospace_atlas(restored, rec_pub, strict_pqc=strict_pqc_avail)

    tampered_doc = json.loads(atlas_json_str)
    tampered_doc["nodes"][0]["relative_impedance"] = 0.123
    tamper_rejected = False
    try:
        verify_morphospace_atlas(MorphospaceAtlas.from_dict(tampered_doc), rec_pub)
    except StarbodyIntegrityError:
        tamper_rejected = True

    hyps = evaluate_study_y_hypotheses(
        diag_10pp=diag_10pp,
        max_exit_diff_all=max_exit_diff_all,
        conv_with_sent=conv_with_sent,
        pqc_verified=bool(atlas_ver["verified"]),
        tamper_rejected=tamper_rejected,
    )
    overall = (
        "PASS"
        if all(v == "PASS" for v in hyps.values())
        else ("INSUFFICIENT_CLIFFS" if hyps["H_Y1_haptic_gt_passive_10pp"] == "INSUFFICIENT_CLIFFS" else "PARTIAL")
    )

    pub_stem = out_dir / f"study_y_{model_slug}_receipt.pem"
    saved_pub = save_public_key(rec_sk, pub_stem)
    pub_out = saved_pub["keyset"] if isinstance(saved_pub, dict) else saved_pub
    meas_rec = build_measurement_receipt(
        subject_id=f"{STUDY_ID}:{model_slug}",
        model_id=str(args.model_id),
        metrics={
            "base_mmlu_acc": base_mmlu,
            "base_sentinel_acc": base_sentinel,
            "y1_auroc_haptic_10pp": float(diag_10pp["auroc_haptic_softening"] or 0.0),
            "y1_auroc_passive_10pp": float(diag_10pp["auroc_passive_risk"] or 0.0),
            "y1_auroc_haptic_5pp": float(diag_5pp["auroc_haptic_softening"] or 0.0),
            "y1_auroc_passive_5pp": float(diag_5pp["auroc_passive_risk"] or 0.0),
            "y1_clora_max_drop_pp": float(y1_report["clora_profile"]["max_mmlu_drop_pp"]),
            "y1_clora_min_rel_z": float(y1_report["clora_profile"]["min_rel_z"]),
            "max_exit_diff_all": float(max_exit_diff_all),
        },
        sample_counts={"n_mmlu_eval": n_mmlu, "n_sentinel": n_sentinel, "n_y1_points": len(y1_flat)},
        runner_sha256=runner_sha,
        signing_key=rec_sk,
    )
    rec_path = out_dir / f"study_y_{model_slug}_measurement_receipt.json"
    rec_path.write_text(json.dumps(meas_rec, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    rec_ver = verify_measurement_receipt(meas_rec, public_key=pub_out, require_signature=True, strict_pqc=strict_pqc_avail)

    summary = {
        "study_id": STUDY_ID,
        "model_id": str(args.model_id),
        "dtype": str(dtype),
        "device": gpu_name,
        "vram_gb": round(vram_gb, 2),
        "fast_smoke": fast,
        "elapsed_s": round(time.perf_counter() - t_all, 2),
        "overall_verdict": overall,
        "hypothesis_results": hyps,
        "base_mmlu_acc": round(base_mmlu, 4),
        "base_sentinel_acc": round(base_sentinel, 4),
        "max_sentinel_drop_pp": max_sentinel_drop_pp,
        "max_exit_diff_all": float(max_exit_diff_all),
        "target_layers": list(target_layers),
        "probe_layers": list(probe_layers),
        "sig_layers": list(sig_layers),
        "pqc_backend": pqc_info,
        "signed_atlas_path": str(atlas_path),
        "atlas_verification": atlas_ver,
        "atlas_tamper_rejected": tamper_rejected,
        "measurement_receipt_path": str(rec_path),
        "measurement_receipt_pubkey_path": str(pub_out),
        "measurement_receipt_verification": rec_ver,
        "y1_report": y1_report,
        "y2_report": {
            "elapsed_s": round(time.perf_counter() - t_y2, 2),
            "raw_viable_off_diag_cos_range": [round(min(raw_off_diag), 6), round(max(raw_off_diag), 6)],
            "stem_relative_ref_radius": round(ref_radius, 6),
            "encoded_viable_off_diag_cos_range": [round(min(enc_off_diag), 6), round(max(enc_off_diag), 6)],
            "nodes": {
                nid: {
                    "rel_z": round(n.relative_impedance, 4),
                    "bottleneck": n.bottleneck_layer_idx,
                    "viable": n.viable,
                    "sentinel_passed": n.sentinel_passed,
                    "sentinel_metrics": n.sentinel_metrics,
                    "trait_scores": n.trait_scores,
                    "mmlu_drop_pp": n.metadata.get("mmlu_drop_pp"),
                }
                for nid, n in sorted(atlas.nodes.items())
            },
            "routes": routes,
            "convergence_without_sentinel": conv_no_sent,
            "convergence_with_independent_sentinel": {
                **conv_with_sent,
                "terminal_sentinel_details": rollout_sentinel,
            },
            "exploration": {
                "ranked": [r.to_dict() for r in ranked],
                "candidate_sentinel_details": {
                    cid: {"sentinel_passed": ms_c["sentinel_passed"], **ms_c["sentinel_metrics"]}
                    for cid, (_k, _p, ms_c) in cand_measured.items()
                },
                "top_pick_live_verification": {
                    "candidate_id": top_pick.candidate_id,
                    "rel_z": round(top_live["rel_z"], 4),
                    "mmlu_drop_pp": round(top_live["mmlu_drop_pp"], 2),
                    "sentinel_passed": top_live["sentinel_passed"],
                    "sentinel_metrics": top_live["sentinel_metrics"],
                    "max_exit_diff": float(top_live["max_exit_diff"]),
                },
            },
        },
    }
    sum_path = out_dir / f"study_y_{model_slug}_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    verdict_ent = ledger.append_entry(
        entry_type="RUN_VERDICT",
        study_id=STUDY_ID,
        payload={
            "study_id": STUDY_ID,
            "model_id": str(args.model_id),
            "overall_verdict": overall,
            "hypothesis_results": hyps,
            "summary_sha256": hashlib.sha256(sum_path.read_bytes()).hexdigest(),
            "atlas_sha384": atlas_ver["atlas_sha384"],
        },
    )
    print(f"[Study Y] DONE | Overall={overall} | Hyps={hyps} | Ledger #{verdict_ent['index']} | {sum_path}", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
