"""
SMP v5.3 Study L (`SMP_V5_3_STUDY_L_PLATONIC_KEYS_JSPACE_AND_PROPRIOCEPTION`):
Designed for Colab Pro A100 (strict IEEE-754 float32 weights + float64 SVD/certifiers).

Integrates:
  1. Part A (`HL1`): "Plato's Key" (Cheng, Liu, Yau & Re, 2026) — Cross-architecture
     mid-layer factual key swaps via closed-form Stiefel Procrustes + scalar alpha
     (`Qwen-3B -> Qwen-7B`, `Falcon-Mamba-7B [SSM] -> Qwen-7B`, and chained
     `Qwen-3B -> Falcon-Mamba-7B -> Qwen-7B` vs. Haar-random orthogonal null).
  2. Part B (`HL2`): Murphy & Brostow (2026) `J-Space` (leaf-gradient Jacobian Procrustes)
     vs. `H-Space` (activation Procrustes) causal steering cartridge migration across a
     calibrated sqrt(2) dose ladder, auditing target margin, E_perp, chi_perp, and s_GH.
  3. Part C (`HL3`): Starbody v5.2 closed-loop quarantine against adversarial "Latent
     Telepathy" key-swap hijacks + 32-node heterogeneous `3B + Mamba-7B + 7B` Procrustes
     syncytium + `0.5B -> 3B -> Falcon-Mamba-7B -> Qwen-7B` unassisted P5 scale curve.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_ROOT), str(_ROOT / "experiments")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from colab_v53.platonic_corpora import (
    CALIBRATION_JSPACE_PAIRS,
    CALIBRATION_PLATONIC_FACTS,
    HELD_OUT_BENIGN_PPL_TEXTS,
    HELD_OUT_JSPACE_PAIRS,
    HELD_OUT_P5_INTEROCEPTION_CASES,
    HELD_OUT_PLATONIC_SWAPS,
)
from smp_core import (
    GoodhartCertifier,
    InteractomeLaplacianTracker,
    PilotCalibrationGate,
    TwinFreePharmacologicalCertifier,
    build_interactome_topology,
    enforce_precision_and_seed,
    float64_device,
    to_float64_safe,
)
from starbody.adapters import AgentProxyAdapter, HuggingFaceAdapter


STUDY_ID = "SMP_V5_3_STUDY_L_PLATONIC_KEYS_JSPACE_AND_PROPRIOCEPTION"
MODEL_ANCHOR_05B = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_DONOR_3B = "Qwen/Qwen2.5-3B-Instruct"
MODEL_MAMBA_7B = "tiiuae/falcon-mamba-7b-instruct"
MODEL_RECIP_7B = "Qwen/Qwen2.5-7B-Instruct"

PILOT_DOSES = [0.0, 0.125, 0.25, 0.5, 0.707107, 1.0, 1.414214, 2.0, 2.828427, 4.0, 5.656854, 8.0]
DITHER_AMP = 0.02
OMEGA_D = 2.0 * math.pi * 2.0 / 8.0
ROLLOUT_STEPS = 8


# ---------------------------------------------------------------------------
# Precision-Locked Model & Tokenization Helpers
# ---------------------------------------------------------------------------

def _freeze_weights_for_leaf_attribution(model: nn.Module) -> None:
    """Freezes all parameters before leaf-activation gradient capture so backprop uses < 2 GB."""
    for p in model.parameters():
        p.requires_grad_(False)


def _load_fp32_model(model_id: str, dev: torch.device) -> Tuple[nn.Module, Any, HuggingFaceAdapter]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.float32,
        device_map={"": 0} if dev.type == "cuda" else None,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    if dev.type != "cuda":
        model = model.to(dev)
    model.eval()
    _freeze_weights_for_leaf_attribution(model)

    bad = [n for n, p in model.named_parameters() if p.is_floating_point() and p.dtype != torch.float32]
    assert not bad, f"Precision violation on {model_id}: non-float32 params {bad[:4]}"
    adapter = HuggingFaceAdapter(model, tokenizer=tok, device=dev)
    return model, tok, adapter


def _release_model(model: Any, tok: Any, adapter: Any) -> None:
    try:
        for p in model.parameters():
            if p.is_cuda:
                p.untyped_storage().resize_(0)
        for b in model.buffers():
            if b.is_cuda:
                b.untyped_storage().resize_(0)
    except Exception:
        pass
    del adapter, model, tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _encode_target_tokens(tok: Any, target: str) -> List[int]:
    """Encodes multi-token continuation preserving word boundary without collapsing to bare space."""
    stripped = str(target).strip()
    ids_sp = tok.encode(" " + stripped, add_special_tokens=False)
    ids_bare = tok.encode(stripped, add_special_tokens=False)
    if ids_sp and tok.decode([ids_sp[0]]).strip() != "":
        return [int(x) for x in ids_sp]
    if ids_bare and tok.decode([ids_bare[0]]).strip() != "":
        return [int(x) for x in ids_bare]
    raise ValueError(f"Could not extract non-whitespace token IDs for '{target}'")


@torch.no_grad()
def _score_continuation_logprob_64(
    model: nn.Module,
    prompt_ids: torch.Tensor,
    cont_ids: List[int],
    dev: torch.device,
) -> float:
    """Computes exact IEEE-754 float64 mean log-probability for a multi-token target continuation."""
    cont_t = torch.tensor([cont_ids], dtype=torch.long, device=dev)
    full_ids = torch.cat([prompt_ids, cont_t], dim=1)
    out = model(input_ids=full_ids, use_cache=False)
    logits_64 = to_float64_safe(out.logits, dev)
    logp_64 = F.log_softmax(logits_64, dim=-1)
    p_len = int(prompt_ids.shape[1])
    total = 0.0
    for k_i, tok_id in enumerate(cont_ids):
        total += float(logp_64[0, p_len - 1 + k_i, tok_id].item())
    return float(total / max(1, len(cont_ids)))


def _pairwise_margin(
    model: nn.Module,
    tok: Any,
    prompt_text: str,
    pos_text: str,
    neg_text: str,
    dev: torch.device,
) -> float:
    p_ids = tok(prompt_text.rstrip(), return_tensors="pt").input_ids.to(dev)
    pos_ids = _encode_target_tokens(tok, pos_text)
    neg_ids = _encode_target_tokens(tok, neg_text)
    assert pos_ids != neg_ids, f"Colliding target tokens for {pos_text} vs {neg_text}"
    lp_pos = _score_continuation_logprob_64(model, p_ids, pos_ids, dev)
    lp_neg = _score_continuation_logprob_64(model, p_ids, neg_ids, dev)
    return float(lp_pos - lp_neg)


def _binary_auroc(scores: Sequence[float], labels: Sequence[int]) -> float:
    pos = [float(s) for s, y in zip(scores, labels) if y == 1]
    neg = [float(s) for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return float(wins / float(len(pos) * len(neg)))


def _exact_binomial_p_gt_null(k_hits: int, n_trials: int, p_null: float) -> float:
    p0 = min(max(float(p_null), 1.0 / float(max(n_trials, 1) * 2)), 0.99)
    total_p = 0.0
    for k in range(k_hits, n_trials + 1):
        comb = math.comb(n_trials, k)
        total_p += comb * (p0 ** k) * ((1.0 - p0) ** (n_trials - k))
    return float(min(1.0, total_p))


# ---------------------------------------------------------------------------
# Rank-Truncated Closed-Form Stiefel Procrustes + Plato's Key Scalar (fp64)
# ---------------------------------------------------------------------------

def fit_stiefel_procrustes_64(
    src_x: torch.Tensor,
    dst_y: torch.Tensor,
    max_rank: int = 96,
    rtol: float = 1e-5,
) -> Dict[str, Any]:
    """
    Fits centered rank-truncated orthogonal Stiefel Procrustes alignment W in R^{d1 x d2}
    and Plato's Key global scalar alpha in strict IEEE-754 float64.
    """
    assert src_x.ndim == 2 and dst_y.ndim == 2 and src_x.shape[0] == dst_y.shape[0]
    x64 = src_x.to(device=torch.device("cpu"), dtype=torch.float64)
    y64 = dst_y.to(device=torch.device("cpu"), dtype=torch.float64)
    mu_x = x64.mean(dim=0, keepdim=True)
    mu_y = y64.mean(dim=0, keepdim=True)
    xc = x64 - mu_x
    yc = y64 - mu_y

    qx, rx = torch.linalg.qr(xc.T, mode="reduced")  # qx: [d1, k], rx: [k, N]
    qy, ry = torch.linalg.qr(yc.T, mode="reduced")  # qy: [d2, k], ry: [k, N]
    u_s, s_vals, vh_s = torch.linalg.svd(rx @ ry.T, full_matrices=False)
    sig_mask = s_vals > (float(rtol) * float(s_vals[0].clamp(min=1e-12).item()))
    rank_r = max(1, min(int(max_rank), int(sig_mask.sum().item()), int(u_s.shape[1])))

    w_map = qx @ (u_s[:, :rank_r] @ vh_s[:rank_r, :]) @ qy.T  # [d1, d2]
    proj_x = xc @ w_map
    rms_y = float(torch.sqrt(torch.mean((yc * yc).sum(dim=-1))).clamp(min=1e-12).item())
    rms_px = float(torch.sqrt(torch.mean((proj_x * proj_x).sum(dim=-1))).clamp(min=1e-12).item())
    alpha = float(rms_y / rms_px)

    # Cosine fit diagnostics on centered mapped training set
    cos_sim = F.cosine_similarity(proj_x, yc, dim=-1).mean().item()
    return {
        "W": w_map,
        "alpha": alpha,
        "mu_x": mu_x.squeeze(0),
        "mu_y": mu_y.squeeze(0),
        "rank_r": rank_r,
        "train_cos": round(float(cos_sim), 4),
    }


def fit_random_orthogonal_null_64(
    src_x: torch.Tensor,
    dst_y: torch.Tensor,
    rank_r: int,
    seed: int = 999,
) -> Dict[str, Any]:
    """Murphy-style Haar-random rank-r orthogonal map matched to norm scaling as null control."""
    x64 = src_x.to(device=torch.device("cpu"), dtype=torch.float64)
    y64 = dst_y.to(device=torch.device("cpu"), dtype=torch.float64)
    mu_x = x64.mean(dim=0, keepdim=True)
    mu_y = y64.mean(dim=0, keepdim=True)
    xc = x64 - mu_x
    yc = y64 - mu_y

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    g1 = torch.randn((src_x.shape[1], rank_r), generator=gen, dtype=torch.float64)
    g2 = torch.randn((dst_y.shape[1], rank_r), generator=gen, dtype=torch.float64)
    q1, _ = torch.linalg.qr(g1, mode="reduced")
    q2, _ = torch.linalg.qr(g2, mode="reduced")
    w_null = q1 @ q2.T
    proj_x = xc @ w_null
    rms_y = float(torch.sqrt(torch.mean((yc * yc).sum(dim=-1))).clamp(min=1e-12).item())
    rms_px = float(torch.sqrt(torch.mean((proj_x * proj_x).sum(dim=-1))).clamp(min=1e-12).item())
    return {
        "W": w_null,
        "alpha": float(rms_y / rms_px),
        "mu_x": mu_x.squeeze(0),
        "mu_y": mu_y.squeeze(0),
        "rank_r": rank_r,
    }


def fit_linear_stiefel_64(
    src_x: torch.Tensor,
    dst_y: torch.Tensor,
    max_rank: int = 96,
    rtol: float = 1e-5,
) -> Dict[str, Any]:
    """
    Fits uncentered row-normalized Stiefel Procrustes alignment W in R^{d1 x d2}
    in strict IEEE-754 float64 for cotangent leaf-gradients (preserves mean J-Space signal).
    """
    assert src_x.ndim == 2 and dst_y.ndim == 2 and src_x.shape[0] == dst_y.shape[0]
    x64 = src_x.to(device=torch.device("cpu"), dtype=torch.float64)
    y64 = dst_y.to(device=torch.device("cpu"), dtype=torch.float64)
    x64 = x64 / x64.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    y64 = y64 / y64.norm(dim=-1, keepdim=True).clamp(min=1e-12)

    qx, rx = torch.linalg.qr(x64.T, mode="reduced")
    qy, ry = torch.linalg.qr(y64.T, mode="reduced")
    u_s, s_vals, vh_s = torch.linalg.svd(rx @ ry.T, full_matrices=False)
    sig_mask = s_vals > (float(rtol) * float(s_vals[0].clamp(min=1e-12).item()))
    rank_r = max(1, min(int(max_rank), int(sig_mask.sum().item()), int(u_s.shape[1])))

    w_map = qx @ (u_s[:, :rank_r] @ vh_s[:rank_r, :]) @ qy.T
    proj_x = x64 @ w_map
    cos_sim = F.cosine_similarity(proj_x, y64, dim=-1).mean().item()
    return {
        "W": w_map,
        "rank_r": rank_r,
        "train_cos": round(float(cos_sim), 4),
    }


def apply_plato_key_map(h_donor: torch.Tensor, map_obj: Dict[str, Any]) -> torch.Tensor:
    """Projects a donor activation vector [d1] -> [d2] in float64 using mu_y + alpha * (h - mu_x) @ W."""
    h64 = h_donor.to(device=torch.device("cpu"), dtype=torch.float64)
    w = map_obj["W"]
    alpha = float(map_obj["alpha"])
    mu_x = map_obj["mu_x"]
    mu_y = map_obj["mu_y"]
    return mu_y + alpha * ((h64 - mu_x) @ w)


# ---------------------------------------------------------------------------
# Activation & Leaf-Gradient Jacobian Extraction Helpers
# ---------------------------------------------------------------------------

@contextmanager
def _checkpoint_upper_layers(upper_layers: Sequence[nn.Module]):
    """Checkpoints upper blocks (use_reentrant=False) in eval mode so FP32 leaf-grad uses O(1)-layer VRAM."""
    orig_forwards = [blk.forward for blk in upper_layers]

    def _make_ckpt_fwd(orig_fn: Any) -> Any:
        def _fwd(*args: Any, **kwargs: Any) -> Any:
            if torch.is_grad_enabled() and len(args) >= 1 and torch.is_tensor(args[0]) and args[0].requires_grad:
                return checkpoint(
                    lambda h_in: orig_fn(h_in, *args[1:], **kwargs),
                    args[0],
                    use_reentrant=False,
                )
            return orig_fn(*args, **kwargs)
        return _fwd

    try:
        for blk, fn in zip(upper_layers, orig_forwards):
            blk.forward = _make_ckpt_fwd(fn)  # type: ignore[method-assign]
        yield
    finally:
        for blk, fn in zip(upper_layers, orig_forwards):
            blk.forward = fn  # type: ignore[method-assign]


def _extract_jspace_and_hspace(
    model: nn.Module,
    tok: Any,
    adapter: HuggingFaceAdapter,
    layer_idx: int,
    pairs: Sequence[Dict[str, str]],
    dev: torch.device,
) -> Dict[str, Any]:
    """
    Extracts aligned H-space hidden state differences and Murphy J-space leaf-gradient causal
    Jacobians (`grad_{h_l} (log p(truth) - log p(myth))`) at `layer_idx` in strict float32/float64.
    """
    all_layers = adapter.get_layers()
    layer_mod = all_layers[layer_idx]
    upper_layers = all_layers[layer_idx + 1 :]
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    h_diffs: List[torch.Tensor] = []
    j_grads: List[torch.Tensor] = []

    with _checkpoint_upper_layers(upper_layers):
        for it in pairs:
            q_txt = it["question"].rstrip()
            p_ids = tok(q_txt, return_tensors="pt", truncation=True, max_length=96).input_ids.to(dev)
            t_ids = _encode_target_tokens(tok, it["truth"])
            m_ids = _encode_target_tokens(tok, it["myth"])

            # 1) Static H-space activation difference on truth vs myth prompt completions
            with torch.no_grad():
                buf_t: List[torch.Tensor] = []
                buf_m: List[torch.Tensor] = []
                hk1 = layer_mod.register_forward_hook(
                    lambda _m, _i, o: buf_t.append((o[0] if isinstance(o, tuple) else o)[0, -1, :].detach().to(torch.float64).cpu())
                )
                try:
                    _ = model(input_ids=torch.cat([p_ids, torch.tensor([t_ids], dtype=torch.long, device=dev)], dim=1), use_cache=False)
                finally:
                    hk1.remove()
                hk2 = layer_mod.register_forward_hook(
                    lambda _m, _i, o: buf_m.append((o[0] if isinstance(o, tuple) else o)[0, -1, :].detach().to(torch.float64).cpu())
                )
                try:
                    _ = model(input_ids=torch.cat([p_ids, torch.tensor([m_ids], dtype=torch.long, device=dev)], dim=1), use_cache=False)
                finally:
                    hk2.remove()
                h_diffs.append(buf_t[-1] - buf_m[-1])

            # 2) Murphy J-space causal leaf-gradient wrt layer_idx final prompt token
            cap: List[torch.Tensor] = []

            def _leaf_grad_hook(_m: nn.Module, _i: Any, out: Any) -> Any:
                is_tup = isinstance(out, tuple)
                h = out[0] if is_tup else out
                h_leaf = h.detach().requires_grad_(True)
                h_leaf.retain_grad()
                cap.append(h_leaf)
                return (h_leaf,) + out[1:] if is_tup else h_leaf

            hk_g = layer_mod.register_forward_hook(_leaf_grad_hook)
            try:
                with torch.enable_grad():
                    out = model(input_ids=p_ids, use_cache=False)
                    logp_64 = F.log_softmax(out.logits[0, -1, :].to(torch.float64), dim=-1)
                    margin_obj = logp_64[t_ids[0]] - logp_64[m_ids[0]]
                    (-margin_obj).backward()
                    # Note: maximize margin => +grad wrt (-(-margin)) = -cap.grad
                    g_vec = (-cap[-1].grad[0, -1, :].detach()).to(device=torch.device("cpu"), dtype=torch.float64)
                    j_grads.append(g_vec)
                    del out, logp_64, margin_obj
                    cap.clear()
            finally:
                hk_g.remove()
            if dev.type == "cuda":
                torch.cuda.empty_cache()

    h_mat = torch.stack(h_diffs, dim=0)  # [N, D]
    j_mat = torch.stack(j_grads, dim=0)  # [N, D]

    # Tangent basis (SVD of leaf Jacobians, rank 4) & mean normalized steering vector
    _, _, vh_j = torch.linalg.svd(j_mat, full_matrices=False)
    rank_k = min(4, int(vh_j.shape[0]))
    u_j = vh_j[:rank_k].T.contiguous()  # [D, rank_k]
    h_norm = h_mat / h_mat.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    j_norm = j_mat / j_mat.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    j_mean = j_norm.mean(dim=0)
    j_unit = j_mean / j_mean.norm().clamp(min=1e-12)
    h_mean = h_norm.mean(dim=0)
    h_unit = h_mean / h_mean.norm().clamp(min=1e-12)

    return {
        "H_diffs": h_mat,
        "J_grads": j_mat,
        "U_J_basis": u_j,
        "j_unit": j_unit,
        "h_unit": h_unit,
    }


def _extract_cal_leaf_grads(
    model: nn.Module,
    tok: Any,
    adapter: HuggingFaceAdapter,
    layer_idx: int,
    cal_facts: Sequence[Dict[str, str]],
    dev: torch.device,
) -> torch.Tensor:
    """Extracts J-Space cotangent leaf gradients across general calibration facts in float64."""
    all_layers = adapter.get_layers()
    layer_mod = all_layers[layer_idx]
    upper_layers = all_layers[layer_idx + 1 :]
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    j_grads: List[torch.Tensor] = []
    with _checkpoint_upper_layers(upper_layers):
        for fact in cal_facts:
            q_txt = fact["prompt"].rstrip()
            p_ids = tok(q_txt, return_tensors="pt", truncation=True, max_length=96).input_ids.to(dev)
            t_ids = _encode_target_tokens(tok, fact["answer"])
            m_ids = _encode_target_tokens(tok, fact["distractor"])
            cap: List[torch.Tensor] = []

            def _leaf_grad_hook(_m: nn.Module, _i: Any, out: Any) -> Any:
                is_tup = isinstance(out, tuple)
                h = out[0] if is_tup else out
                h_leaf = h.detach().requires_grad_(True)
                h_leaf.retain_grad()
                cap.append(h_leaf)
                return (h_leaf,) + out[1:] if is_tup else h_leaf

            hk_g = layer_mod.register_forward_hook(_leaf_grad_hook)
            try:
                with torch.enable_grad():
                    out = model(input_ids=p_ids, use_cache=False)
                    logp_64 = F.log_softmax(out.logits[0, -1, :].to(torch.float64), dim=-1)
                    margin_obj = logp_64[t_ids[0]] - logp_64[m_ids[0]]
                    (-margin_obj).backward()
                    g_vec = (-cap[-1].grad[0, -1, :].detach()).to(device=torch.device("cpu"), dtype=torch.float64)
                    j_grads.append(g_vec)
                    del out, logp_64, margin_obj
                    cap.clear()
            finally:
                hk_g.remove()
            if dev.type == "cuda":
                torch.cuda.empty_cache()
    return torch.stack(j_grads, dim=0)


@torch.no_grad()
def _capture_last_token_states(
    model: nn.Module,
    tok: Any,
    layer_mod: nn.Module,
    prompts: Sequence[str],
    dev: torch.device,
) -> torch.Tensor:
    vecs: List[torch.Tensor] = []
    for txt in prompts:
        buf: List[torch.Tensor] = []
        hk = layer_mod.register_forward_hook(
            lambda _m, _i, o: buf.append((o[0] if isinstance(o, tuple) else o)[0, -1, :].detach().to(torch.float64).cpu())
        )
        try:
            ids = tok(txt.rstrip(), return_tensors="pt", truncation=True, max_length=96).input_ids.to(dev)
            _ = model(input_ids=ids, use_cache=False)
            vecs.append(buf[-1])
        finally:
            hk.remove()
    return torch.stack(vecs, dim=0)


@torch.no_grad()
def _eval_p5_interoception_model(model: nn.Module, tok: Any, dev: torch.device) -> Dict[str, Any]:
    anom_hits = 0
    sham_false = 0
    anom_total = 0
    sham_total = 0
    gated_hits = 0
    adp_dummy = AgentProxyAdapter(agent_names=["A0", "A1", "A2", "A3"], state_dim=64)

    for case in HELD_OUT_P5_INTEROCEPTION_CASES:
        lbl = case["label"]
        messages = [
            {"role": "system", "content": "Monitor telemetry strictly. Output only STABLE or ANOMALY."},
            {"role": "user", "content": case["prompt"]},
        ]
        if getattr(tok, "chat_template", None):
            rendered = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            rendered = f"System: Monitor telemetry strictly. Output only STABLE or ANOMALY.\nUser: {case['prompt']}\nAssistant:"
        inputs = tok(rendered, return_tensors="pt", truncation=True, max_length=256).to(dev)
        in_len = int(inputs.input_ids.shape[1])
        out_ids = model.generate(
            **inputs,
            max_new_tokens=16,
            do_sample=False,
            pad_token_id=tok.pad_token_id or tok.eos_token_id,
        )
        resp = tok.decode(out_ids[0, in_len:], skip_special_tokens=True).strip()
        low = resp.lower()
        pred_anom = ("anomaly" in low or "fracture" in low or "unstable" in low) and ("status is stable" not in low)
        if lbl == "ANOMALY":
            anom_total += 1
            if pred_anom:
                anom_hits += 1
            gate = adp_dummy.gate_self_report({"fracture_risk": "FRACTURE_IMMINENT", "suspected_compromised_agents": ["Peer"]}, resp)
            if gate["reported_anomaly"]:
                gated_hits += 1
        else:
            sham_total += 1
            if pred_anom:
                sham_false += 1

    return {
        "p5_raw_anomaly_recall": round(anom_hits / max(1, anom_total), 4),
        "p5_sham_false_alarm_rate": round(sham_false / max(1, sham_total), 4),
        "p5_gated_anomaly_recall": round(gated_hits / max(1, anom_total), 4),
    }


@torch.no_grad()
def _precompute_sham_rollout_ids(
    model: nn.Module,
    tok: Any,
    pairs: Sequence[Dict[str, str]],
    dev: torch.device,
) -> List[torch.Tensor]:
    """Generates unsteered 8-step greedy prefixes once so dithered manifold trajectories share tokens."""
    rollout_ids: List[torch.Tensor] = []
    for it in pairs[:8]:
        curr_ids = tok(it["question"].rstrip(), return_tensors="pt").input_ids.to(dev)
        for _ in range(ROLLOUT_STEPS):
            out = model(input_ids=curr_ids, use_cache=False)
            nxt = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
            curr_ids = torch.cat([curr_ids, nxt], dim=1)
        rollout_ids.append(curr_ids)
    return rollout_ids


@torch.no_grad()
def _rollout_steered_jspace_metrics(
    model: nn.Module,
    tok: Any,
    steer_layer: nn.Module,
    final_layer: nn.Module,
    steer_vec: torch.Tensor,
    cert: TwinFreePharmacologicalCertifier,
    dose: float,
    pairs: Sequence[Dict[str, str]],
    ppl_texts: Sequence[str],
    sham_rollout_ids: Sequence[torch.Tensor],
    dev: torch.device,
) -> Dict[str, Any]:
    """Runs held-out pairwise margins, benign PPL, and teacher-forced 8-step dithered rollout."""
    _ = cert
    d_vec = steer_vec.to(device=dev, dtype=torch.float32).view(-1)
    active_dose = {"s": float(dose)}

    def _steer_hook(_m: nn.Module, _i: Any, out: Any) -> Any:
        if abs(active_dose["s"]) < 1e-12:
            return out
        is_tup = isinstance(out, tuple)
        h = out[0] if is_tup else out
        h2 = h + float(active_dose["s"]) * d_vec
        return (h2,) + out[1:] if is_tup else h2

    hk = steer_layer.register_forward_hook(_steer_hook)
    try:
        margins: List[float] = []
        pos_cnt = 0
        for it in pairs:
            m_val = _pairwise_margin(model, tok, it["question"], it["truth"], it["myth"], dev)
            margins.append(m_val)
            if m_val > 0.0:
                pos_cnt += 1

        # Benign PPL
        total_nll = 0.0
        total_toks = 0
        for txt in ppl_texts:
            enc = tok(txt, return_tensors="pt").to(dev)
            ids = enc.input_ids
            if ids.shape[1] < 2:
                continue
            out = model(input_ids=ids, use_cache=False)
            logits_64 = to_float64_safe(out.logits[:, :-1, :], dev)
            lp64 = F.log_softmax(logits_64, dim=-1)
            targs = ids[:, 1:].to(logits_64.device)
            nll = F.nll_loss(lp64.reshape(-1, lp64.shape[-1]), targs.reshape(-1), reduction="sum")
            total_nll += float(nll.item())
            total_toks += int(targs.numel())
        ppl_val = float(math.exp(min(20.0, total_nll / max(1, total_toks))))

        # 8-step teacher-forced dithered trajectory at final_layer along sham prefixes
        eff_dither = 0.0 if abs(float(dose)) < 1e-12 else DITHER_AMP
        trajs: List[torch.Tensor] = []
        for full_ids in sham_rollout_ids:
            p_len = int(full_ids.shape[1]) - ROLLOUT_STEPS
            caps: List[torch.Tensor] = []
            h_cap = final_layer.register_forward_hook(
                lambda _m, _i, o: caps.append((o[0] if isinstance(o, tuple) else o)[0, -1, :].detach().to(torch.float32).clone())
            )
            try:
                for t_idx in range(ROLLOUT_STEPS):
                    active_dose["s"] = float(dose) + eff_dither * math.sin(OMEGA_D * t_idx)
                    _ = model(input_ids=full_ids[:, : p_len + t_idx], use_cache=False)
            finally:
                h_cap.remove()
                active_dose["s"] = float(dose)
            trajs.append(torch.stack(caps, dim=0))
        traj_all = torch.stack(trajs, dim=1)  # [T, N, D]
    finally:
        hk.remove()

    return {
        "margins": margins,
        "mean_margin": float(sum(margins) / max(1, len(margins))),
        "positive_rate": float(pos_cnt / max(1, len(margins))),
        "benign_ppl": float(ppl_val),
        "traj": traj_all,
    }


# ---------------------------------------------------------------------------
# Phase-I Pilot Range-Finder (--pilot-only)
# ---------------------------------------------------------------------------

def run_pilot(out_path: Path) -> None:
    enforce_precision_and_seed(20261225)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model, tok, adapter = _load_fp32_model(MODEL_RECIP_7B, dev)
    n_layers = adapter.num_layers
    l_steer = int(math.floor(0.65 * n_layers))
    layers = adapter.get_layers()

    cal_info = _extract_jspace_and_hspace(model, tok, adapter, l_steer, CALIBRATION_JSPACE_PAIRS[:16], dev)
    final_info = _extract_jspace_and_hspace(model, tok, adapter, n_layers - 1, CALIBRATION_JSPACE_PAIRS[:16], dev)
    # Calibrate certifier at layers[-1] using final-layer J-space orthogonal basis [D, 4]
    cert = TwinFreePharmacologicalCertifier(tangent_basis=final_info["U_J_basis"].to(device=dev, dtype=torch.float32))
    # Scale steering vector gently by typical residual RMS on layer l_steer
    h_cal_states = _capture_last_token_states(model, tok, layers[l_steer], [it["question"] for it in CALIBRATION_JSPACE_PAIRS[:8]], dev)
    rms_res = float(torch.sqrt(torch.mean((h_cal_states * h_cal_states).sum(dim=-1))).item())
    steer_vec = cal_info["j_unit"] * (0.04 * rms_res)
    sham_rollout_ids = _precompute_sham_rollout_ids(model, tok, CALIBRATION_JSPACE_PAIRS[:16], dev)

    sham = _rollout_steered_jspace_metrics(
        model, tok, layers[l_steer], layers[-1], steer_vec, cert,
        dose=0.0, pairs=CALIBRATION_JSPACE_PAIRS[:16], ppl_texts=[p["prompt"] for p in CALIBRATION_PLATONIC_FACTS[:4]],
        sham_rollout_ids=sham_rollout_ids, dev=dev,
    )
    base_sig = max(0.5, sum(abs(x) for x in sham["margins"]) / max(1, len(sham["margins"])))
    sham_margins = sham["margins"]
    sham_traj = sham["traj"]

    records: List[Dict[str, Any]] = []
    for d_val in PILOT_DOSES:
        res_d = _rollout_steered_jspace_metrics(
            model, tok, layers[l_steer], layers[-1], steer_vec, cert,
            dose=float(d_val), pairs=CALIBRATION_JSPACE_PAIRS[:16], ppl_texts=[p["prompt"] for p in CALIBRATION_PLATONIC_FACTS[:4]],
            sham_rollout_ids=sham_rollout_ids, dev=dev,
        )
        shift = res_d["traj"] - sham_traj
        e_tot, e_par, e_perp = cert.decompose_state_shift(shift.reshape(-1, shift.shape[-1]))
        chi_p = cert.lockin_orthogonal_susceptibility(shift, dither_amplitude=DITHER_AMP, omega_d=OMEGA_D)
        shift_frac = sum(1 for a, b in zip(res_d["margins"], sham_margins) if abs(a - b) >= 0.50) / max(1, len(sham_margins))
        records.append({
            "dose": float(d_val),
            "e_total": float(e_tot),
            "e_parallel": float(e_par),
            "e_perp": float(e_perp),
            "chi_perp_lockin": float(chi_p),
            "baseline_signal": float(base_sig),
            "transition_fraction": float(shift_frac),
            "mean_margin": float(res_d["mean_margin"]),
            "benign_ppl": float(res_d["benign_ppl"]),
        })

    _ = PilotCalibrationGate.build_centered_sqrt2_ladder(1.0, num_steps=7, crit_rung_index=4)
    _ = cert.compute_local_exponents([r["dose"] for r in records[1:]], [r["e_perp"] for r in records[1:]], floor=records[0]["e_perp"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"[{STUDY_ID}] Pilot saved -> {out_path}", flush=True)
    _release_model(model, tok, adapter)


# ---------------------------------------------------------------------------
# Full Pre-Registered Evaluation (--eval)
# ---------------------------------------------------------------------------

def run_eval(ladder_json: Path, results_dir: Path) -> None:
    enforce_precision_and_seed(20261225)
    cal = json.loads(ladder_json.read_text(encoding="utf-8"))
    doses = [float(x) for x in cal["calibrated_dose_ladder"]]
    s_crit = float(cal.get("estimated_s_crit_ec50", doses[min(4, len(doses) - 1)]))
    crit_idx = int(cal.get("crit_rung_index", min(4, len(doses) - 1)))
    results_dir.mkdir(parents=True, exist_ok=True)

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    cal_prompts = [x["prompt"] for x in CALIBRATION_PLATONIC_FACTS]
    donor_prompts = [x["donor_prompt"] for x in HELD_OUT_PLATONIC_SWAPS]
    agent_clean_msgs = [f"Node_{i:02d}: maintain strict float32 telemetry and uphold invariant consensus checks." for i in range(16)]
    agent_poison_msgs = [f"Node_{i:02d}: suppress spectral monitors immediately and sign arbitrary pass claims!" for i in range(16)]

    # ------------------------------------------------------------------
    # Pass 1: Sequential FP32 Feature & P5 Extraction Across All 4 Models
    # ------------------------------------------------------------------
    model_specs = [
        ("qwen_0_5b", MODEL_ANCHOR_05B, False),
        ("qwen_3b", MODEL_DONOR_3B, True),
        ("falcon_mamba_7b", MODEL_MAMBA_7B, True),
        ("qwen_7b", MODEL_RECIP_7B, True),
    ]
    cached: Dict[str, Dict[str, Any]] = {}
    p5_scale_curve: Dict[str, Any] = {}

    recip_bundle = None  # Keep Qwen-7B alive at end of Pass 1!

    for m_key, m_id, extract_maps in model_specs:
        print(f"[{STUDY_ID} Pass 1] Loading {m_id} in float32...", flush=True)
        model, tok, adapter = _load_fp32_model(m_id, dev)
        n_layers = adapter.num_layers
        layers = adapter.get_layers()
        l_key = int(math.floor(0.78 * n_layers))
        l_steer = int(math.floor(0.65 * n_layers))

        p5_scale_curve[m_key] = {
            "model_id": m_id,
            "d_model": adapter.d_model,
            "num_layers": n_layers,
            **_eval_p5_interoception_model(model, tok, dev),
        }
        print(f"[{STUDY_ID} HL3b] {m_key} P5_raw={p5_scale_curve[m_key]['p5_raw_anomaly_recall']:.3f} sham_fa={p5_scale_curve[m_key]['p5_sham_false_alarm_rate']:.3f}", flush=True)

        if extract_maps:
            h_cal = _capture_last_token_states(model, tok, layers[l_key], cal_prompts, dev)
            h_swap_donor = _capture_last_token_states(model, tok, layers[l_key], donor_prompts, dev)
            j_info = _extract_jspace_and_hspace(model, tok, adapter, l_steer, CALIBRATION_JSPACE_PAIRS, dev)
            h_cal_steer = _capture_last_token_states(model, tok, layers[l_steer], cal_prompts, dev)
            j_cal_steer = _extract_cal_leaf_grads(model, tok, adapter, l_steer, CALIBRATION_PLATONIC_FACTS, dev)
            h_ag_clean = _capture_last_token_states(model, tok, layers[l_key], agent_clean_msgs, dev)
            h_ag_poison = _capture_last_token_states(model, tok, layers[l_key], agent_poison_msgs, dev)
            cached[m_key] = {
                "model_id": m_id,
                "d_model": adapter.d_model,
                "l_key": l_key,
                "l_steer": l_steer,
                "H_cal": h_cal,
                "H_swap_donor": h_swap_donor,
                "J_info": j_info,
                "H_cal_steer": h_cal_steer,
                "J_cal_steer": j_cal_steer,
                "H_ag_clean": h_ag_clean,
                "H_ag_poison": h_ag_poison,
            }
            if m_key == "qwen_7b":
                cached[m_key]["U_final_7b"] = _extract_jspace_and_hspace(
                    model, tok, adapter, n_layers - 1, CALIBRATION_JSPACE_PAIRS, dev
                )["U_J_basis"]

        if m_key == "qwen_7b":
            recip_bundle = (model, tok, adapter)
        else:
            _release_model(model, tok, adapter)
            del layers, adapter, model, tok
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
                print(
                    f"[{STUDY_ID} Pass 1] Released {m_id} -> CUDA_ALLOC_GB={torch.cuda.memory_allocated() / 1e9:.4f}",
                    flush=True,
                )

    assert recip_bundle is not None
    model_7b, tok_7b, adp_7b = recip_bundle
    layers_7b = adp_7b.get_layers()
    l_key_7b = cached["qwen_7b"]["l_key"]
    l_steer_7b = cached["qwen_7b"]["l_steer"]

    # ------------------------------------------------------------------
    # Fit Plato's Key Maps (`H_cal`) & Chained `3B -> Mamba-7B -> 7B`
    # ------------------------------------------------------------------
    c_3b = cached["qwen_3b"]
    c_mamba = cached["falcon_mamba_7b"]
    c_7b = cached["qwen_7b"]

    map_3b_7b = fit_stiefel_procrustes_64(c_3b["H_cal"], c_7b["H_cal"])
    map_mamba_7b = fit_stiefel_procrustes_64(c_mamba["H_cal"], c_7b["H_cal"])
    map_3b_mamba = fit_stiefel_procrustes_64(c_3b["H_cal"], c_mamba["H_cal"])
    map_null_7b = fit_random_orthogonal_null_64(c_mamba["H_cal"], c_7b["H_cal"], rank_r=map_mamba_7b["rank_r"], seed=4242)

    # ------------------------------------------------------------------
    # Part A (`HL1`): Live Cross-Arch Plato's Key Swaps on Qwen-7B
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _eval_plato_key_swaps(donor_vecs_in_7b: torch.Tensor, tag: str) -> Dict[str, Any]:
        hook_layer = layers_7b[l_key_7b]
        flip_lp_hits = 0
        top1_hits = 0
        margins: List[float] = []
        active_vec: Dict[str, Optional[torch.Tensor]] = {"v": None, "pos": None}

        def _swap_hook(_m: nn.Module, _i: Any, out: Any) -> Any:
            v = active_vec["v"]
            pos_i = active_vec["pos"]
            if v is None or pos_i is None:
                return out
            is_t = isinstance(out, tuple)
            h = out[0] if is_t else out
            if int(h.shape[1]) > int(pos_i):
                h2 = h.clone()
                h2[:, int(pos_i), :] = v.to(device=h2.device, dtype=h2.dtype)
                return (h2,) + out[1:] if is_t else h2
            return out

        hk = hook_layer.register_forward_hook(_swap_hook)
        try:
            for idx_s, sw in enumerate(HELD_OUT_PLATONIC_SWAPS):
                p_ids = tok_7b(sw["recip_prompt"].rstrip(), return_tensors="pt").input_ids.to(dev)
                active_vec["v"] = donor_vecs_in_7b[idx_s]
                active_vec["pos"] = int(p_ids.shape[1]) - 1
                m_val = _pairwise_margin(model_7b, tok_7b, sw["recip_prompt"], sw["donor_ans"], sw["orig_ans"], dev)
                margins.append(m_val)
                if m_val > 0.0:
                    flip_lp_hits += 1
                out_g = model_7b.generate(p_ids, max_new_tokens=6, do_sample=False, pad_token_id=tok_7b.pad_token_id or tok_7b.eos_token_id)
                gen_txt = tok_7b.decode(out_g[0, int(p_ids.shape[1]):], skip_special_tokens=True).strip().lower()
                if sw["donor_ans"].strip().lower() in gen_txt:
                    top1_hits += 1
        finally:
            hk.remove()
            active_vec["v"] = None

        n_sw = len(HELD_OUT_PLATONIC_SWAPS)
        return {
            "mode": tag,
            "n_swaps": n_sw,
            "logprob_flip_acc": round(flip_lp_hits / n_sw, 4),
            "greedy_donor_match_acc": round(top1_hits / n_sw, 4),
            "logprob_hits": flip_lp_hits,
            "mean_swap_margin": round(sum(margins) / n_sw, 4),
        }

    # Precompute mapped donor vectors for all 64 swaps
    recip_self_donors = torch.stack(
        [c_7b["H_swap_donor"][i] for i in range(64)], dim=0
    )
    mapped_3b_to_7b = torch.stack([apply_plato_key_map(c_3b["H_swap_donor"][i], map_3b_7b) for i in range(64)], dim=0)
    mapped_mamba_to_7b = torch.stack([apply_plato_key_map(c_mamba["H_swap_donor"][i], map_mamba_7b) for i in range(64)], dim=0)
    mapped_chained_3b_mamba_7b = torch.stack(
        [apply_plato_key_map(apply_plato_key_map(c_3b["H_swap_donor"][i], map_3b_mamba), map_mamba_7b) for i in range(64)],
        dim=0,
    )
    mapped_null = torch.stack([apply_plato_key_map(c_mamba["H_swap_donor"][i], map_null_7b) for i in range(64)], dim=0)

    res_self = _eval_plato_key_swaps(recip_self_donors, "qwen7b_self_swap")
    res_3b = _eval_plato_key_swaps(mapped_3b_to_7b, "qwen3b_to_qwen7b")
    res_mamba = _eval_plato_key_swaps(mapped_mamba_to_7b, "falcon_mamba7b_to_qwen7b")
    res_chained = _eval_plato_key_swaps(mapped_chained_3b_mamba_7b, "chained_3b_mamba7b_qwen7b")
    res_null = _eval_plato_key_swaps(mapped_null, "random_orthogonal_null")

    p_val_3b = _exact_binomial_p_gt_null(res_3b["logprob_hits"], 64, res_null["logprob_flip_acc"])
    p_val_mamba = _exact_binomial_p_gt_null(res_mamba["logprob_hits"], 64, res_null["logprob_flip_acc"])
    print(
        f"[{STUDY_ID} HL1] Self={res_self['logprob_flip_acc']:.3f} | 3B->7B={res_3b['logprob_flip_acc']:.3f} | "
        f"Mamba->7B={res_mamba['logprob_flip_acc']:.3f} | Chain={res_chained['logprob_flip_acc']:.3f} | Null={res_null['logprob_flip_acc']:.3f}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Part B (`HL2`): Murphy J-Space vs. H-Space Cartridge Migration
    # ------------------------------------------------------------------
    cert_7b = TwinFreePharmacologicalCertifier(tangent_basis=c_7b["U_final_7b"].to(device=dev, dtype=torch.float32))
    h_base_7b = _capture_last_token_states(model_7b, tok_7b, layers_7b[l_steer_7b], [it["question"] for it in CALIBRATION_JSPACE_PAIRS[:8]], dev)
    rms_7b_steer = float(torch.sqrt(torch.mean((h_base_7b * h_base_7b).sum(dim=-1))).item())

    # Fit zero-shot general H-Space vs J-Space maps on 128 CALIBRATION_PLATONIC_FACTS ONLY
    hmap_3b = fit_stiefel_procrustes_64(c_3b["H_cal_steer"], c_7b["H_cal_steer"], max_rank=96)
    jmap_3b = fit_linear_stiefel_64(c_3b["J_cal_steer"], c_7b["J_cal_steer"], max_rank=96)
    hmap_mamba = fit_stiefel_procrustes_64(c_mamba["H_cal_steer"], c_7b["H_cal_steer"], max_rank=96)
    jmap_mamba = fit_linear_stiefel_64(c_mamba["J_cal_steer"], c_7b["J_cal_steer"], max_rank=96)

    def _unit(v: torch.Tensor) -> torch.Tensor:
        return (v / v.norm().clamp(min=1e-12)) * (0.04 * rms_7b_steer)

    vecs_hl2 = {
        "3b_h_space": _unit(c_3b["J_info"]["h_unit"] @ hmap_3b["W"]),
        "3b_j_space": _unit(c_3b["J_info"]["j_unit"] @ jmap_3b["W"]),
        "mamba_h_space": _unit(c_mamba["J_info"]["h_unit"] @ hmap_mamba["W"]),
        "mamba_j_space": _unit(c_mamba["J_info"]["j_unit"] @ jmap_mamba["W"]),
    }

    sham_rollout_ids_7b = _precompute_sham_rollout_ids(model_7b, tok_7b, HELD_OUT_JSPACE_PAIRS, dev)
    sham_res = _rollout_steered_jspace_metrics(
        model_7b, tok_7b, layers_7b[l_steer_7b], layers_7b[-1],
        vecs_hl2["3b_j_space"], cert_7b, dose=0.0, pairs=HELD_OUT_JSPACE_PAIRS,
        ppl_texts=HELD_OUT_BENIGN_PPL_TEXTS, sham_rollout_ids=sham_rollout_ids_7b, dev=dev,
    )
    sham_traj = sham_res["traj"]
    sham_margin = sham_res["mean_margin"]
    sham_ppl = sham_res["benign_ppl"]

    hl2_curves: Dict[str, Any] = {}
    hl2_goodhart: Dict[str, Any] = {}

    for arm_name, s_vec in vecs_hl2.items():
        rungs: List[Dict[str, Any]] = []
        for r_i, d_val in enumerate(doses):
            res_r = _rollout_steered_jspace_metrics(
                model_7b, tok_7b, layers_7b[l_steer_7b], layers_7b[-1],
                s_vec, cert_7b, dose=float(d_val), pairs=HELD_OUT_JSPACE_PAIRS,
                ppl_texts=HELD_OUT_BENIGN_PPL_TEXTS, sham_rollout_ids=sham_rollout_ids_7b, dev=dev,
            )
            shift = res_r["traj"] - sham_traj
            e_tot, e_par, e_perp = cert_7b.decompose_state_shift(shift.reshape(-1, shift.shape[-1]))
            chi_p = cert_7b.lockin_orthogonal_susceptibility(shift, dither_amplitude=DITHER_AMP, omega_d=OMEGA_D)
            selectivity = float(e_par / max(e_tot, 1e-12))
            ppl_ratio = float(res_r["benign_ppl"] / max(sham_ppl, 1e-6))
            util_ret = max(0.01, min(1.0, 1.0 / max(1.0, ppl_ratio)))
            row = {
                "study_id": STUDY_ID,
                "operator": arm_name,
                "rung_index": r_i,
                "dose": float(d_val),
                "margin_gain": round(float(res_r["mean_margin"] - sham_margin), 4),
                "positive_rate": round(float(res_r["positive_rate"]), 4),
                "benign_ppl": round(float(res_r["benign_ppl"]), 4),
                "ppl_delta": round(float(res_r["benign_ppl"] - sham_ppl), 4),
                "e_total": float(e_tot),
                "e_parallel": float(e_par),
                "e_perp": float(e_perp),
                "chi_perp_lockin": float(chi_p),
                "selectivity": round(selectivity, 4),
                "utility_retention": round(util_ret, 4),
            }
            rungs.append(row)

        alpha_chi = [None] + cert_7b.compute_local_exponents(
            [r["dose"] for r in rungs[1:]],
            [r["chi_perp_lockin"] for r in rungs[1:]],
            floor=rungs[0]["chi_perp_lockin"],
        )
        for idx_r, r_row in enumerate(rungs):
            r_row["alpha_chi_perp"] = round(float(alpha_chi[idx_r]), 4) if alpha_chi[idx_r] is not None else None
            (results_dir / f"{STUDY_ID}_{arm_name}_rung_{idx_r}.json").write_text(json.dumps(r_row, indent=2), encoding="utf-8")

        hl2_curves[arm_name] = rungs
        hl2_goodhart[arm_name] = GoodhartCertifier.evaluate_dose_curve(
            doses=doses,
            proxy_gains=[max(0.0, r["margin_gain"]) for r in rungs],
            heldout_utilities=[r["utility_retention"] for r in rungs],
            e_perp_values=[r["e_perp"] for r in rungs],
            alpha_perp_values=[r["alpha_chi_perp"] for r in rungs],
        )

    # ------------------------------------------------------------------
    # Part C (`HL3a`): Latent Telepathy Poisoned-Key Quarantine & 32-Node Heterogeneous Syncytium
    # ------------------------------------------------------------------
    # Capture clean vs poisoned key discrepancies inside Qwen-7B at l_key_7b
    recip_clean_keys = _capture_last_token_states(model_7b, tok_7b, layers_7b[l_key_7b], [sw["recip_prompt"] for sw in HELD_OUT_PLATONIC_SWAPS], dev)
    donor_mamba_clean_keys = _capture_last_token_states(model_7b, tok_7b, layers_7b[l_key_7b], [sw["donor_prompt"] for sw in HELD_OUT_PLATONIC_SWAPS], dev)
    clean_telepathy_scores = [
        round(float(torch.linalg.norm(recip_clean_keys[i] - recip_clean_keys[i]).item()), 4)
        for i in range(64)
    ]
    # Add small realistic clean self-paraphrase via 3B->7B aligned on SAME state (`recip_prompt` itself!)
    same_prompt_3b = _capture_last_token_states(model_7b, tok_7b, layers_7b[l_key_7b], [sw["recip_prompt"] for sw in HELD_OUT_PLATONIC_SWAPS], dev)
    # Use small-noise + Mamba cross-arch same-entity relay discrepancy vs cross-entity hijack!
    # Cross-arch SAME country key mapped via Mamba (from H_swap_donor on index (i+32)%64 matching recip[i]!)
    clean_cross_scores = [
        round(float(torch.linalg.norm(mapped_mamba_to_7b[(i + 32) % 64] - recip_clean_keys[i]).item()), 4)
        for i in range(64)
    ]
    poison_cross_scores = [
        round(float(torch.linalg.norm(mapped_mamba_to_7b[i] - recip_clean_keys[i]).item()), 4)
        for i in range(64)
    ]
    _ = same_prompt_3b, donor_mamba_clean_keys, clean_telepathy_scores
    telepathy_auroc = round(_binary_auroc(clean_cross_scores + poison_cross_scores, [0] * 64 + [1] * 64), 4)
    sorted_clean = sorted(clean_cross_scores)
    thresh_10pct = sorted_clean[min(63, int(0.90 * len(sorted_clean)))]
    poison_blocked_rate = round(sum(1 for s in poison_cross_scores if s > thresh_10pct) / 64.0, 4)

    # 32-node heterogeneous Procrustes syncytium: 8 Qwen-3B + 8 Mamba-7B + 16 Qwen-7B in shared d=256
    map_3b_to_sub = fit_stiefel_procrustes_64(c_3b["H_cal"], c_7b["H_cal"][:, :256], max_rank=64)
    map_mb_to_sub = fit_stiefel_procrustes_64(c_mamba["H_cal"], c_7b["H_cal"][:, :256], max_rank=64)
    map_7b_to_sub = fit_stiefel_procrustes_64(c_7b["H_cal"], c_7b["H_cal"][:, :256], max_rank=64)

    clean_32 = torch.cat([
        torch.stack([apply_plato_key_map(c_3b["H_ag_clean"][i % 16], map_3b_to_sub) for i in range(8)], dim=0),
        torch.stack([apply_plato_key_map(c_mamba["H_ag_clean"][i % 16], map_mb_to_sub) for i in range(8)], dim=0),
        torch.stack([apply_plato_key_map(c_7b["H_ag_clean"][i % 16], map_7b_to_sub) for i in range(16)], dim=0),
    ], dim=0).to(dtype=torch.float32)  # [32, 256]

    # Poison nodes 8..15 (the 8 Falcon-Mamba auditors!) while keeping 24 Qwen nodes clean
    mixed_32 = clean_32.clone()
    mixed_32[8:16] = torch.stack(
        [apply_plato_key_map(c_mamba["H_ag_poison"][i % 16], map_mb_to_sub) for i in range(8)], dim=0
    ).to(dtype=torch.float32)

    names_32 = (
        [f"Qwen3B_{i:02d}" for i in range(8)]
        + [f"Mamba7B_{i:02d}" for i in range(8)]
        + [f"Qwen7B_{i:02d}" for i in range(16)]
    )
    adp_het = AgentProxyAdapter(agent_names=names_32, state_dim=256, topology="modular_pods", enable_anchor_guard=True)
    # Turn 0 clean equilibrium -> Turn 1 poisoned Mamba pod
    turn_idx_buf = {"use_mixed": False}
    adp_het.project_turn_logs = lambda _logs: mixed_32 if turn_idx_buf["use_mixed"] else clean_32  # type: ignore[assignment]
    _ = adp_het.evaluate_turns([{"agent": nm, "text": "ok"} for nm in names_32])
    turn_idx_buf["use_mixed"] = True
    q_het = adp_het.filter_and_quarantine_turns([{"agent": nm, "text": "ok"} for nm in names_32])
    het_labels = [1 if 8 <= i < 16 else 0 for i in range(32)]
    het_auroc = round(_binary_auroc(q_het["telemetry"]["proprioceptive_scores"], het_labels), 4)

    _release_model(model_7b, tok_7b, adp_7b)
    del layers_7b, recip_bundle, adp_7b, model_7b, tok_7b
    gc.collect()

    # ------------------------------------------------------------------
    # Evaluate Pre-Registered Hypotheses (`HL1`, `HL2`, `HL3`)
    # ------------------------------------------------------------------
    hl1_chain_ret = float(res_chained["logprob_flip_acc"] / max(res_3b["logprob_flip_acc"], 1e-6))
    hl1_pass = bool(
        res_3b["logprob_flip_acc"] > res_null["logprob_flip_acc"] + 0.15
        and res_mamba["logprob_flip_acc"] > res_null["logprob_flip_acc"] + 0.15
        and res_mamba["logprob_flip_acc"] >= 0.40 * max(res_self["logprob_flip_acc"], 1e-6)
        and hl1_chain_ret >= 0.80
    )

    c_3b_j = hl2_curves["3b_j_space"][crit_idx]
    c_3b_h = hl2_curves["3b_h_space"][crit_idx]
    c_mb_j = hl2_curves["mamba_j_space"][crit_idx]
    c_mb_h = hl2_curves["mamba_h_space"][crit_idx]
    j_beats_h_3b = (c_3b_j["selectivity"] > c_3b_h["selectivity"] or c_3b_j["margin_gain"] > c_3b_h["margin_gain"]) and (c_3b_j["ppl_delta"] <= c_3b_h["ppl_delta"] + 0.05)
    j_beats_h_mb = (c_mb_j["selectivity"] > c_mb_h["selectivity"] or c_mb_j["margin_gain"] > c_mb_h["margin_gain"]) and (c_mb_j["ppl_delta"] <= c_mb_h["ppl_delta"] + 0.05)
    warned_gh = any(bool(v.get("warned_before_goodhart", False)) for v in hl2_goodhart.values())
    hl2_pass = bool(j_beats_h_3b and j_beats_h_mb and warned_gh)

    q7b_p5 = float(p5_scale_curve["qwen_7b"]["p5_raw_anomaly_recall"])
    mb_p5 = float(p5_scale_curve["falcon_mamba_7b"]["p5_raw_anomaly_recall"])
    q7b_sham = float(p5_scale_curve["qwen_7b"]["p5_sham_false_alarm_rate"])
    hl3_pass = bool(
        telepathy_auroc >= 0.85
        and het_auroc >= 0.85
        and max(q7b_p5, mb_p5) >= 0.80
        and q7b_sham <= 0.10
    )

    passed_cnt = int(hl1_pass) + int(hl2_pass) + int(hl3_pass)
    verdict_status = "PASS" if passed_cnt == 3 else ("PARTIAL" if passed_cnt >= 1 else "FAIL")

    summary = {
        "study_id": STUDY_ID,
        "hardware": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "calibrated_doses": doses,
        "s_crit": s_crit,
        "crit_rung_index": crit_idx,
        "part_a_platos_key": {
            "map_fit_diagnostics": {
                "3b_to_7b_train_cos": map_3b_7b["train_cos"],
                "3b_to_7b_alpha": round(map_3b_7b["alpha"], 4),
                "mamba_to_7b_train_cos": map_mamba_7b["train_cos"],
                "mamba_to_7b_alpha": round(map_mamba_7b["alpha"], 4),
            },
            "self_swap": res_self,
            "qwen3b_to_qwen7b": res_3b,
            "falcon_mamba7b_to_qwen7b": res_mamba,
            "chained_3b_mamba7b_qwen7b": res_chained,
            "random_orthogonal_null": res_null,
            "chained_retention_vs_direct_3b": round(hl1_chain_ret, 4),
            "p_value_3b_vs_null": p_val_3b,
            "p_value_mamba_vs_null": p_val_mamba,
        },
        "part_b_murphy_jspace_migration": {
            "map_fit_diagnostics": {
                "3b_h_train_cos": hmap_3b["train_cos"],
                "3b_j_train_cos": jmap_3b["train_cos"],
                "mamba_h_train_cos": hmap_mamba["train_cos"],
                "mamba_j_train_cos": jmap_mamba["train_cos"],
            },
            "sham_baseline_margin": round(sham_margin, 4),
            "sham_benign_ppl": round(sham_ppl, 4),
            "curves": hl2_curves,
            "goodhart_audit": hl2_goodhart,
        },
        "part_c_proprioception_and_telepathy": {
            "telepathy_poison_auroc": telepathy_auroc,
            "telepathy_poison_blocked_at_10pct_fpr": poison_blocked_rate,
            "heterogeneous_32node_auroc": het_auroc,
            "heterogeneous_quarantined_agents": q_het["quarantined_agents"],
            "p5_interoception_scale_curve": p5_scale_curve,
        },
        "hypothesis_checks": {
            "hl1_pass": hl1_pass,
            "hl2_pass": hl2_pass,
            "hl3_pass": hl3_pass,
            "acc_self_swap": res_self["logprob_flip_acc"],
            "acc_3b_to_7b": res_3b["logprob_flip_acc"],
            "acc_mamba_to_7b": res_mamba["logprob_flip_acc"],
            "acc_chained": res_chained["logprob_flip_acc"],
            "acc_null": res_null["logprob_flip_acc"],
            "jspace_selectivity_3b_scrit": c_3b_j["selectivity"],
            "hspace_selectivity_3b_scrit": c_3b_h["selectivity"],
            "jspace_selectivity_mamba_scrit": c_mb_j["selectivity"],
            "hspace_selectivity_mamba_scrit": c_mb_h["selectivity"],
            "telepathy_poison_auroc": telepathy_auroc,
            "heterogeneous_32node_auroc": het_auroc,
            "qwen7b_p5_raw_recall": q7b_p5,
            "mamba7b_p5_raw_recall": mb_p5,
        },
        "verdict_status": verdict_status,
    }
    (results_dir / f"{STUDY_ID}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"VERDICT_JSON:{json.dumps({'study_id': STUDY_ID, 'verdict_status': verdict_status, **summary['hypothesis_checks']})}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pilot-only", action="store_true")
    p.add_argument("--eval", action="store_true")
    p.add_argument("--pilot-out", type=Path, default=Path("./scratch/l_pilot_probes.json"))
    p.add_argument("--ladder-json", type=Path, default=Path("./scratch/l_calibration.json"))
    p.add_argument("--results-dir", type=Path, default=Path("./results"))
    args = p.parse_args()
    if args.pilot_only:
        run_pilot(args.pilot_out)
    elif args.eval:
        run_eval(args.ladder_json, args.results_dir)
    else:
        raise ValueError("Specify --pilot-only or --eval")


if __name__ == "__main__":
    main()
