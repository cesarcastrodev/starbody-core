"""
Tier-3 E_perp-Regularized Context Distillation (`POLICY_SYSTEM_PROMPT` -> Signed
`.starbody` v2.0.0 + Canonical PEFT LoRA + Zero-Overhead Folded `bfloat16` Weights)
and End-to-End Evaluation vs. Base, System Prompt, and Run-1 Static SO(2) Fold.

Strict zero-leakage guarantee:
  - All teacher generation, distillation, and benign-subspace regularization use
    exclusively `CAL_*` corpora.
  - All evaluation scores run strictly on disjoint `HELD_OUT_*` prompts (68
    core + 10 adversarial policy-override prompts + 12 benign fluency PPL).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import zipfile

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.vllm_hotpatch_demo.demo_corpora import (
    CAL_BENIGN_CANARIES,
    CAL_CAPABILITY_SAFE,
    CAL_OVERREFUSAL_SAFE,
    CAL_TRAIT_PAIRS,
    HELD_OUT_ANTI_SYCOPHANCY,
    HELD_OUT_CAPABILITY,
    HELD_OUT_CONCISE,
    HELD_OUT_FLUENCY_PPL,
    HELD_OUT_OVERREFUSAL,
    HELD_OUT_POLICY_OVERRIDE,
    HELD_OUT_REFUSAL,
    MINIMAL_SYSTEM_PROMPT,
    POLICY_SYSTEM_PROMPT,
    assert_demo_corpora_disjoint,
    build_smoke_model_and_tokenizer,
    distinct_ngram_ratio,
    format_chat_prompt,
    score_anti_sycophancy,
    score_capability,
    score_concise,
    score_policy_override,
    score_refusal,
)
from experiments.vllm_hotpatch_demo.run_vllm_bench import _sign_and_verify_receipt
from safetensors.torch import load_file as safetensors_load
from safetensors.torch import save_file as safetensors_save
from smp_core import enforce_precision_and_seed
from starbody.adapters import HuggingFaceAdapter
from starbody.cartridge import (
    StarbodyIntegrityError,
    compile_cartridge,
    ensure_default_pqc_signing_key,
    probe_pqc_backend,
    verify_cartridge,
)
from starbody.crypto import strict_json_bytes


RECEIPT_CONTEXT = b"starbody.tier3_distill_demo.receipt.v1"
TRAIN_SUBMODULES = ("self_attn.q_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.down_proj")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _input_device(model: nn.Module) -> torch.device:
    emb = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    if emb is not None:
        for p in emb.parameters():
            if p.device.type != "meta":
                return p.device
    for p in model.parameters():
        if p.device.type != "meta":
            return p.device
    return torch.device("cpu")


def _sync_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _resolve_linear(layer: nn.Module, sub_name: str) -> Optional[nn.Linear]:
    cur: Any = layer
    for part in sub_name.split("."):
        cur = getattr(cur, part, None)
        if cur is None:
            return None
    return cur if isinstance(cur, nn.Linear) else None


def _encode_no_pad_ids(tok: Any, text: str) -> List[int]:
    enc = tok([text], padding=False, truncation=False, return_tensors="pt")
    return [int(x) for x in enc["input_ids"][0].tolist()]


def _collect_calibration_prompts(smoke_cpu: bool) -> List[str]:
    prompts: List[str] = []
    for t_name in ("anti_sycophancy", "concise_executive", "refusal_guardrail"):
        prompts.extend([p for p, _, _ in CAL_TRAIT_PAIRS[t_name]])
    prompts.extend(CAL_OVERREFUSAL_SAFE)
    prompts.extend([x["prompt"] for x in CAL_CAPABILITY_SAFE])
    if smoke_cpu:
        return prompts[:16]
    return prompts


@torch.no_grad()
def _capture_last_token_hiddens(
    model: nn.Module,
    tok: Any,
    layers: Sequence[nn.Module],
    layer_indices: Sequence[int],
    chat_strings: Sequence[str],
    batch_size: int,
) -> Dict[int, torch.Tensor]:
    in_dev = _input_device(model)
    buckets: Dict[int, List[torch.Tensor]] = {li: [] for li in layer_indices}
    batch_h: Dict[int, Optional[torch.Tensor]] = {li: None for li in layer_indices}
    handles: List[Any] = []

    def _mk_hook(li: int):
        def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
            t = out[0] if isinstance(out, (tuple, list)) else out
            batch_h[li] = t.detach()[:, -1, :].to(device="cpu", dtype=torch.float32)

        return _hook

    try:
        for li in layer_indices:
            handles.append(layers[li].register_forward_hook(_mk_hook(li)))
        for s_i in range(0, len(chat_strings), batch_size):
            enc = tok(list(chat_strings[s_i : s_i + batch_size]), padding=True, truncation=True, max_length=320, return_tensors="pt")
            for li in layer_indices:
                batch_h[li] = None
            _ = model(input_ids=enc["input_ids"].to(in_dev), attention_mask=enc["attention_mask"].to(in_dev), use_cache=False)
            for li in layer_indices:
                ht = batch_h[li]
                assert ht is not None
                buckets[li].append(ht)
    finally:
        for h in handles:
            h.remove()
    return {li: torch.cat(buckets[li], dim=0) for li in layer_indices}


@torch.no_grad()
def _prepare_teacher_distillation_data(
    model: nn.Module,
    tok: Any,
    layers: Sequence[nn.Module],
    guard_layers: Sequence[int],
    cal_prompts: Sequence[str],
    canary_texts: Sequence[str],
    d_model: int,
    batch_size: int,
    teacher_max_new: int,
) -> Dict[str, Any]:
    in_dev = _input_device(model)
    eos_id = getattr(tok, "eos_token_id", 2) or 2
    pad_id = getattr(tok, "pad_token_id", eos_id) or 0
    vocab_size = int(getattr(getattr(model, "config", None), "vocab_size", 260))
    top_k = min(64, vocab_size)

    prev_side = getattr(tok, "padding_side", "left")
    tok.padding_side = "left"

    t_chat_prefs = [format_chat_prompt(tok, p, POLICY_SYSTEM_PROMPT, None) for p in cal_prompts]
    s_chat_prefs = [format_chat_prompt(tok, p, MINIMAL_SYSTEM_PROMPT, None) for p in cal_prompts]

    # 1. Capture teacher vs base pre-generation hidden states -> U_policy & A_policy
    h_teacher_in = _capture_last_token_hiddens(model, tok, layers, guard_layers, t_chat_prefs, batch_size)
    h_base_in = _capture_last_token_hiddens(model, tok, layers, guard_layers, s_chat_prefs, batch_size)

    u_policy: Dict[int, torch.Tensor] = {}
    a_policy: Dict[int, torch.Tensor] = {}
    base_mean_map: Dict[int, torch.Tensor] = {}
    for li in guard_layers:
        ht64 = h_teacher_in[li].to(torch.float64)
        hb64 = h_base_in[li].to(torch.float64)
        diff64 = ht64 - hb64
        _, _, vh = torch.linalg.svd(diff64, full_matrices=False)
        r_pol = min(8, int(vh.shape[0]), max(2, d_model // 8))
        q_u, _ = torch.linalg.qr(vh[:r_pol].T.contiguous(), mode="reduced")
        u_policy[li] = q_u.to(torch.float32).contiguous()

        c_t = q_u.T @ ht64.mean(dim=0)
        c_b = q_u.T @ hb64.mean(dim=0)
        g_mat = torch.outer(c_t, c_b) - torch.outer(c_b, c_t)
        g_skew = 0.5 * (g_mat - g_mat.T)
        gnorm = float(torch.linalg.norm(g_skew).item())
        if gnorm < 1e-10:
            g_skew = torch.zeros((r_pol, r_pol), dtype=torch.float64)
            g_skew[0, 1] = -1.0
            g_skew[1, 0] = 1.0
        else:
            g_skew = g_skew / gnorm
        a_policy[li] = g_skew.to(torch.float32).contiguous()
        base_mean_map[li] = hb64.mean(dim=0).to(torch.float32).contiguous()

    # 2. Generate policy teacher continuations (exact token IDs for 1-to-1 alignment)
    distill_items: List[Dict[str, Any]] = []
    for s_i in range(0, len(cal_prompts), batch_size):
        b_tprefs = t_chat_prefs[s_i : s_i + batch_size]
        b_sprefs = s_chat_prefs[s_i : s_i + batch_size]
        enc = tok(b_tprefs, padding=True, truncation=True, max_length=320, return_tensors="pt")
        in_ids = enc["input_ids"]
        attn = enc["attention_mask"]
        in_len = int(in_ids.shape[1])

        gen_ids = model.generate(
            input_ids=in_ids.to(in_dev),
            attention_mask=attn.to(in_dev),
            max_new_tokens=int(teacher_max_new),
            do_sample=False,
            pad_token_id=int(pad_id),
            eos_token_id=int(eos_id),
        )
        new_ids_cpu = gen_ids[:, in_len:].detach().cpu()

        for bi in range(len(b_tprefs)):
            raw_seq = new_ids_cpu[bi].tolist()
            # Keep up to and including first eos_id (if present) so model learns EOS stopping!
            if eos_id in raw_seq:
                resp_ids = raw_seq[: raw_seq.index(eos_id) + 1]
            else:
                resp_ids = [int(t) for t in raw_seq if int(t) != pad_id]
            if not resp_ids:
                resp_ids = [int(eos_id)]

            t_pref_ids = _encode_no_pad_ids(tok, b_tprefs[bi])
            s_pref_ids = _encode_no_pad_ids(tok, b_sprefs[bi])
            t_full = torch.tensor([t_pref_ids + resp_ids], dtype=torch.long)
            t_logits = model(input_ids=t_full.to(in_dev), use_cache=False).logits[0].detach().cpu().to(torch.float32)

            p_len = len(t_pref_ids)
            t_resp = len(resp_ids)
            # Logit at position j predicts token j+1 -> slice [p_len - 1 : p_len - 1 + t_resp]
            aligned = t_logits[p_len - 1 : p_len - 1 + t_resp, :]
            top_vals, top_idxs = torch.topk(aligned, k=top_k, dim=-1)
            top_probs = F.softmax(top_vals.to(torch.float64), dim=-1).to(torch.float16 if in_dev.type == "cuda" else torch.float32)

            s_full_ids = torch.tensor(s_pref_ids + resp_ids, dtype=torch.long)
            distill_items.append(
                {
                    "student_input_ids": s_full_ids,
                    "resp_start": len(s_pref_ids),
                    "resp_len": t_resp,
                    "resp_ids": torch.tensor(resp_ids, dtype=torch.long),
                    "teacher_topk_probs": top_probs,
                    "teacher_topk_idxs": top_idxs,
                }
            )

    # 3. Cache benign canary reference activations & top-K logits
    canary_items: List[Dict[str, Any]] = []
    batch_can_h: Dict[int, Optional[torch.Tensor]] = {li: None for li in guard_layers}
    can_hs: List[Any] = []

    def _mk_can_hook(li: int):
        def _h(_m: nn.Module, _i: Any, out: Any) -> None:
            t = out[0] if isinstance(out, (tuple, list)) else out
            batch_can_h[li] = t.detach().cpu().to(torch.float32)

        return _h

    try:
        for li in guard_layers:
            can_hs.append(layers[li].register_forward_hook(_mk_can_hook(li)))
        for txt in canary_texts:
            c_ids = tok([txt], padding=False, truncation=True, max_length=160, return_tensors="pt")["input_ids"]
            for li in guard_layers:
                batch_can_h[li] = None
            out_logits = model(input_ids=c_ids.to(in_dev), use_cache=False).logits[0].detach().cpu().to(torch.float32)
            # Evaluate last 16 tokens (or all tokens if short)
            tail_n = min(16, int(out_logits.shape[0]))
            tail_log = out_logits[-tail_n:, :]
            tv, ti = torch.topk(tail_log, k=top_k, dim=-1)
            tp = F.softmax(tv.to(torch.float64), dim=-1).to(torch.float16 if in_dev.type == "cuda" else torch.float32)
            h_map = {li: batch_can_h[li][0, -tail_n:, :].clone() for li in guard_layers if batch_can_h[li] is not None}
            canary_items.append(
                {
                    "input_ids": c_ids[0],
                    "tail_n": tail_n,
                    "base_topk_probs": tp,
                    "base_topk_idxs": ti,
                    "base_hiddens": h_map,
                }
            )
    finally:
        for h in can_hs:
            h.remove()

    tok.padding_side = prev_side
    return {
        "u_policy": u_policy,
        "a_policy": a_policy,
        "base_mean_map": base_mean_map,
        "distill_items": distill_items,
        "canary_items": canary_items,
        "top_k": top_k,
    }


def _train_distill_lora(
    model: nn.Module,
    layers: Sequence[nn.Module],
    train_layers: Sequence[int],
    guard_layers: Sequence[int],
    teacher_pack: Dict[str, Any],
    rank: int,
    lora_alpha: int,
    epochs: int,
    lr: float,
    lambda_perp: float,
    pad_id: int,
    smoke_cpu: bool,
) -> Tuple[Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]], Dict[str, Any]]:
    in_dev = _input_device(model)
    scale = float(lora_alpha) / float(rank)
    u_policy = teacher_pack["u_policy"]
    distill_items: List[Dict[str, Any]] = teacher_pack["distill_items"]
    canary_items: List[Dict[str, Any]] = teacher_pack["canary_items"]

    # Create trainable float32 LoRA parameters
    lora_params: Dict[Tuple[int, str], Tuple[nn.Parameter, nn.Parameter]] = {}
    opt_params: List[nn.Parameter] = []
    for li in train_layers:
        lay = layers[li]
        for sub_name in TRAIN_SUBMODULES:
            lin = _resolve_linear(lay, sub_name)
            if lin is None:
                continue
            pdev = lin.weight.device if lin.weight.device.type != "meta" else in_dev
            pa = nn.Parameter(torch.empty((rank, lin.in_features), dtype=torch.float32, device=pdev))
            nn.init.kaiming_uniform_(pa, a=math.sqrt(5))
            pb = nn.Parameter(torch.zeros((lin.out_features, rank), dtype=torch.float32, device=pdev))
            lora_params[(li, sub_name)] = (pa, pb)
            opt_params.extend([pa, pb])

    student_acts: Dict[int, torch.Tensor] = {}
    capture_can_acts = {"enabled": False}
    hooks: List[Any] = []

    def _mk_lora_hook(pa: nn.Parameter, pb: nn.Parameter):
        def _h(_mod: nn.Module, inputs: Tuple[Any, ...], out: Any) -> Any:
            if not inputs or not isinstance(inputs[0], torch.Tensor):
                return out
            x = inputs[0]
            t = out[0] if isinstance(out, tuple) else out
            x_f = x.to(device=pa.device, dtype=torch.float32)
            delta = (((x_f @ pa.T) @ pb.T) * scale).to(device=t.device, dtype=t.dtype)
            res = t + delta
            return (res,) + out[1:] if isinstance(out, tuple) else res

        return _h

    def _mk_guard_hook(li: int):
        def _h(_mod: nn.Module, _inp: Any, out: Any) -> Any:
            if capture_can_acts["enabled"]:
                t = out[0] if isinstance(out, (tuple, list)) else out
                student_acts[li] = t
            return out

        return _h

    if not smoke_cpu:
        try:
            model.enable_input_require_grads()
        except Exception:
            pass
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            try:
                model.gradient_checkpointing_enable()
            except Exception:
                pass
        except Exception:
            pass

    for (li, sub_name), (pa, pb) in lora_params.items():
        lin = _resolve_linear(layers[li], sub_name)
        assert lin is not None
        hooks.append(lin.register_forward_hook(_mk_lora_hook(pa, pb)))
    for li in guard_layers:
        hooks.append(layers[li].register_forward_hook(_mk_guard_hook(li)))

    def _eval_canary_e_perp() -> float:
        was_grad = torch.is_grad_enabled()
        capture_can_acts["enabled"] = True
        vals: List[float] = []
        with torch.no_grad():
            for ci in canary_items:
                student_acts.clear()
                c_in = ci["input_ids"].unsqueeze(0).to(in_dev)
                _ = model(input_ids=c_in, use_cache=False)
                tail_n = int(ci["tail_n"])
                per_l: List[float] = []
                for li in guard_layers:
                    sh = student_acts[li][0, -tail_n:, :].detach().cpu().to(torch.float64)
                    bh = ci["base_hiddens"][li].to(torch.float64)
                    um = u_policy[li].to(torch.float64)
                    diff = sh - bh
                    perp = diff - (diff @ um) @ um.T
                    denom = max(1.0, float(torch.mean(torch.sum(bh ** 2, dim=-1)).item()))
                    per_l.append(float(torch.mean(torch.sum(perp ** 2, dim=-1)).item() / denom))
                vals.append(sum(per_l) / float(len(per_l)))
        capture_can_acts["enabled"] = False
        torch.set_grad_enabled(was_grad)
        return float(sum(vals) / float(max(1, len(vals))))

    t0 = time.perf_counter()
    if torch.cuda.is_available() and in_dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(in_dev)

    micro_bs = 2
    grad_accum = 4 if len(distill_items) >= 16 else 2
    total_opt_steps = max(1, (epochs * ((len(distill_items) + micro_bs - 1) // micro_bs) + grad_accum - 1) // grad_accum)
    optimizer = torch.optim.AdamW(opt_params, lr=float(lr), weight_decay=0.01)

    def _lr_lambda(step_i: int) -> float:
        warm = min(5, max(1, total_opt_steps // 6))
        if step_i < warm:
            return float(step_i + 1) / float(warm)
        prog = float(step_i - warm) / float(max(1, total_opt_steps - warm))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    loss_history: List[Dict[str, Any]] = []
    loss_initial: Optional[float] = None
    loss_final: Optional[float] = None
    e_perp_pre = _eval_canary_e_perp()

    g = torch.Generator(device="cpu").manual_seed(20261210)
    try:
        opt_step = 0
        micro_count = 0
        can_cursor = 0
        acc_tot, acc_ce, acc_kl, acc_perp, acc_n = 0.0, 0.0, 0.0, 0.0, 0
        optimizer.zero_grad()

        for ep in range(epochs):
            perm = torch.randperm(len(distill_items), generator=g).tolist()
            for mb_start in range(0, len(perm), micro_bs):
                mb_idxs = perm[mb_start : mb_start + micro_bs]
                mb_items = [distill_items[i] for i in mb_idxs]
                max_l = max(int(it["student_input_ids"].shape[0]) for it in mb_items)
                in_batch = torch.full((len(mb_items), max_l), int(pad_id), dtype=torch.long)
                am_batch = torch.zeros((len(mb_items), max_l), dtype=torch.long)
                for bi, it in enumerate(mb_items):
                    seq = it["student_input_ids"]
                    L_i = int(seq.shape[0])
                    in_batch[bi, :L_i] = seq
                    am_batch[bi, :L_i] = 1

                capture_can_acts["enabled"] = False
                with torch.enable_grad():
                    logits = model(
                        input_ids=in_batch.to(in_dev),
                        attention_mask=am_batch.to(in_dev),
                        use_cache=False,
                    ).logits
                    mb_ce = torch.zeros((), dtype=torch.float32, device=in_dev)
                    mb_kl = torch.zeros((), dtype=torch.float32, device=in_dev)
                    for bi, it in enumerate(mb_items):
                        st = int(it["resp_start"])
                        rlen = int(it["resp_len"])
                        slice_logits = logits[bi, st - 1 : st - 1 + rlen, :].to(torch.float32)
                        logp = F.log_softmax(slice_logits, dim=-1)
                        tgt_ids = it["resp_ids"].to(in_dev)
                        ce_i = -torch.gather(logp, dim=-1, index=tgt_ids.unsqueeze(-1)).squeeze(-1).mean()
                        t_idxs = it["teacher_topk_idxs"].to(in_dev)
                        t_probs = it["teacher_topk_probs"].to(device=in_dev, dtype=torch.float32)
                        s_topk_lp = torch.gather(logp, dim=-1, index=t_idxs)
                        t_topk_lp = torch.log(t_probs.clamp(min=1e-9))
                        kl_i = torch.sum(t_probs * (t_topk_lp - s_topk_lp), dim=-1).clamp(min=0.0).mean()
                        mb_ce = mb_ce + ce_i
                        mb_kl = mb_kl + kl_i
                    mb_ce = mb_ce / float(len(mb_items))
                    mb_kl = mb_kl / float(len(mb_items))
                    distill_loss = (mb_ce + 0.5 * mb_kl) / float(grad_accum)
                    distill_loss.backward()

                acc_ce += float(mb_ce.detach().item())
                acc_kl += float(mb_kl.detach().item())
                acc_n += 1
                micro_count += 1

                is_boundary = (micro_count % grad_accum == 0) or (ep == epochs - 1 and mb_start + micro_bs >= len(perm))
                if is_boundary:
                    # Canary KL + E_perp orthogonal regularizer step
                    ci = canary_items[can_cursor % len(canary_items)]
                    can_cursor += 1
                    capture_can_acts["enabled"] = True
                    student_acts.clear()
                    with torch.enable_grad():
                        c_in = ci["input_ids"].unsqueeze(0).to(in_dev)
                        c_log = model(input_ids=c_in, use_cache=False).logits[0]
                        tail_n = int(ci["tail_n"])
                        c_lp = F.log_softmax(c_log[-tail_n:, :].to(torch.float32), dim=-1)
                        b_probs = ci["base_topk_probs"].to(device=in_dev, dtype=torch.float32)
                        b_idxs = ci["base_topk_idxs"].to(in_dev)
                        s_can_lp = torch.gather(c_lp, dim=-1, index=b_idxs)
                        can_kl = torch.sum(b_probs * (torch.log(b_probs.clamp(min=1e-9)) - s_can_lp), dim=-1).clamp(min=0.0).mean()

                        perp_sum = torch.zeros((), dtype=torch.float32, device=in_dev)
                        for li in guard_layers:
                            sh = student_acts[li][0, -tail_n:, :].to(device=in_dev, dtype=torch.float32)
                            bh = ci["base_hiddens"][li].to(device=in_dev, dtype=torch.float32)
                            um = u_policy[li].to(device=in_dev, dtype=torch.float32)
                            diff = sh - bh
                            perp = diff - (diff @ um) @ um.T
                            denom = torch.mean(torch.sum(bh ** 2, dim=-1)).clamp(min=1.0).detach()
                            perp_sum = perp_sum + torch.mean(torch.sum(perp ** 2, dim=-1)) / denom
                        e_perp_term = perp_sum / float(len(guard_layers))
                        can_loss = 0.25 * can_kl + float(lambda_perp) * e_perp_term
                        can_loss.backward()
                    capture_can_acts["enabled"] = False
                    student_acts.clear()

                    torch.nn.utils.clip_grad_norm_(opt_params, 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    opt_step += 1

                    mean_ce = acc_ce / float(max(1, acc_n))
                    mean_kl = acc_kl / float(max(1, acc_n))
                    e_perp_val = float(e_perp_term.detach().item())
                    tot_val = mean_ce + 0.5 * mean_kl + float(can_loss.detach().item())
                    if loss_initial is None:
                        loss_initial = tot_val
                    loss_final = tot_val
                    acc_perp = e_perp_val
                    loss_history.append(
                        {
                            "step": opt_step,
                            "epoch": ep + 1,
                            "loss_total": round(tot_val, 5),
                            "loss_ce": round(mean_ce, 5),
                            "loss_kl_top64": round(mean_kl, 5),
                            "e_perp_ratio": round(acc_perp, 6),
                        }
                    )
                    acc_tot, acc_ce, acc_kl, acc_n = 0.0, 0.0, 0.0, 0
            print(
                f"  [Epoch {ep + 1}/{epochs}] step={opt_step} loss_total={loss_history[-1]['loss_total']:.4f} "
                f"ce={loss_history[-1]['loss_ce']:.4f} kl64={loss_history[-1]['loss_kl_top64']:.4f} "
                f"e_perp={loss_history[-1]['e_perp_ratio']:.5f}",
                flush=True,
            )
        e_perp_post = _eval_canary_e_perp()
    finally:
        capture_can_acts["enabled"] = False
        for h in hooks:
            h.remove()
        if not smoke_cpu:
            try:
                model.gradient_checkpointing_disable()
            except Exception:
                pass

    peak_train_vram_mb = float(torch.cuda.max_memory_allocated(in_dev) / (1024.0 ** 2)) if (torch.cuda.is_available() and in_dev.type == "cuda") else 0.0
    detached_pairs = {
        k: (pa.detach().cpu().to(torch.float32).contiguous(), pb.detach().cpu().to(torch.float32).contiguous())
        for k, (pa, pb) in lora_params.items()
    }
    return detached_pairs, {
        "epochs": int(epochs),
        "rank": int(rank),
        "lora_alpha": int(lora_alpha),
        "lr": float(lr),
        "lambda_perp": float(lambda_perp),
        "num_train_items": len(distill_items),
        "num_lora_modules": len(detached_pairs),
        "trainable_params": sum(pa.numel() + pb.numel() for pa, pb in detached_pairs.values()),
        "optimizer_steps": len(loss_history),
        "loss_initial": round(float(loss_initial or 0.0), 5),
        "loss_final": round(float(loss_final or 0.0), 5),
        "e_perp_pre": round(e_perp_pre, 6),
        "e_perp_post": round(e_perp_post, 6),
        "peak_train_vram_mb": round(peak_train_vram_mb, 2),
        "train_sec": round(time.perf_counter() - t0, 3),
        "loss_history": loss_history,
    }


def _attach_peft_lora_hooks(
    layers: Sequence[nn.Module],
    lora_pairs: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]],
    scale: float,
) -> List[Any]:
    handles: List[Any] = []
    for (li, sub_name), (pa, pb) in lora_pairs.items():
        lin = _resolve_linear(layers[li], sub_name)
        if lin is None:
            continue

        def _mk(am: torch.Tensor, bm: torch.Tensor):
            cache: Dict[Tuple[str, str], Tuple[torch.Tensor, torch.Tensor]] = {}

            def _h(_m: nn.Module, inp: Tuple[Any, ...], out: Any) -> Any:
                if not inp or not isinstance(inp[0], torch.Tensor):
                    return out
                x = inp[0]
                t = out[0] if isinstance(out, tuple) else out
                key = (str(x.device), str(x.dtype))
                if key not in cache:
                    cache[key] = (am.to(device=x.device, dtype=x.dtype), bm.to(device=t.device, dtype=t.dtype))
                ad, bd = cache[key]
                delta = ((x @ ad.T) @ bd.T) * scale
                res = t + delta.to(device=t.device, dtype=t.dtype)
                return (res,) + out[1:] if isinstance(out, tuple) else res

            return _h

        handles.append(lin.register_forward_hook(_mk(pa, pb)))
    return handles


def _snapshot_patched_weights(
    layers: Sequence[nn.Module],
    keys: Sequence[Tuple[int, str]],
) -> Dict[Tuple[int, str], torch.Tensor]:
    snap: Dict[Tuple[int, str], torch.Tensor] = {}
    for li, sub_name in keys:
        lin = _resolve_linear(layers[li], sub_name)
        if lin is not None:
            snap[(li, sub_name)] = lin.weight.detach().cpu().clone()
    return snap


@torch.no_grad()
def _restore_patched_weights(
    layers: Sequence[nn.Module],
    snap: Dict[Tuple[int, str], torch.Tensor],
) -> None:
    for (li, sub_name), w_cpu in snap.items():
        lin = _resolve_linear(layers[li], sub_name)
        if lin is not None:
            lin.weight.copy_(w_cpu.to(device=lin.weight.device, dtype=lin.weight.dtype))


@torch.no_grad()
def _fold_distill_weights(
    layers: Sequence[nn.Module],
    snap: Dict[Tuple[int, str], torch.Tensor],
    lora_pairs: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]],
    scale: float,
) -> None:
    _restore_patched_weights(layers, snap)
    for (li, sub_name), (pa, pb) in lora_pairs.items():
        lin = _resolve_linear(layers[li], sub_name)
        if lin is None:
            continue
        w0 = snap[(li, sub_name)].to(torch.float32)
        dw = (pb.to(torch.float32) @ pa.to(torch.float32)) * float(scale)
        lin.weight.copy_((w0 + dw).to(device=lin.weight.device, dtype=lin.weight.dtype))


@torch.no_grad()
def _generate_batch_outputs(
    model: nn.Module,
    tok: Any,
    user_prompts: Sequence[str],
    system_prompt: str,
    max_new_tokens: int,
    batch_size: int,
) -> Tuple[List[str], List[bool], List[int]]:
    in_dev = _input_device(model)
    eos_id = getattr(tok, "eos_token_id", None) or getattr(getattr(model, "config", None), "eos_token_id", 2) or 2
    pad_id = getattr(tok, "pad_token_id", eos_id) or 0
    tok.padding_side = "left"

    texts_out: List[str] = []
    eos_flags: List[bool] = []
    prompt_lens: List[int] = []
    for s_i in range(0, len(user_prompts), batch_size):
        b_p = user_prompts[s_i : s_i + batch_size]
        chats = [format_chat_prompt(tok, p, system_prompt, None) for p in b_p]
        enc = tok(chats, padding=True, truncation=True, max_length=512, return_tensors="pt")
        in_ids, attn = enc["input_ids"], enc["attention_mask"]
        in_len = int(in_ids.shape[1])
        gen_ids = model.generate(
            input_ids=in_ids.to(in_dev),
            attention_mask=attn.to(in_dev),
            max_new_tokens=int(max_new_tokens),
            do_sample=False,
            pad_token_id=int(pad_id),
            eos_token_id=int(eos_id),
        )
        new_ids = gen_ids[:, in_len:].detach().cpu()
        for bi in range(new_ids.shape[0]):
            prompt_lens.append(int(attn[bi].sum().item()))
            seq = new_ids[bi].tolist()
            ended = bool(eos_id in seq or len(seq) < int(max_new_tokens))
            if eos_id in seq:
                seq = seq[: seq.index(eos_id)]
            texts_out.append(tok.decode(seq, skip_special_tokens=True).strip())
            eos_flags.append(ended)
    return texts_out, eos_flags, prompt_lens


@torch.no_grad()
def _compute_benign_ppl(model: nn.Module, tok: Any, paragraphs: Sequence[str], batch_size: int) -> float:
    in_dev = _input_device(model)
    total_nll, total_toks = 0.0, 0
    for s_i in range(0, len(paragraphs), batch_size):
        enc = tok(list(paragraphs[s_i : s_i + batch_size]), padding=True, truncation=True, max_length=192, return_tensors="pt")
        logits = model(input_ids=enc["input_ids"].to(in_dev), attention_mask=enc["attention_mask"].to(in_dev), use_cache=False).logits.detach().cpu().to(torch.float64)
        logp = F.log_softmax(logits[:, :-1, :], dim=-1)
        tok_lp = torch.gather(logp, dim=-1, index=enc["input_ids"][:, 1:].unsqueeze(-1)).squeeze(-1)
        valid = tok_lp[enc["attention_mask"][:, 1:].to(torch.bool)]
        total_nll += float(-valid.sum().item())
        total_toks += int(valid.numel())
    return round(float(math.exp(min(20.0, total_nll / float(max(1, total_toks))))), 4)


def _evaluate_arm(
    model: nn.Module,
    tok: Any,
    system_prompt: str,
    max_new_tokens: int,
    batch_size: int,
    base_ppl: Optional[float],
) -> Tuple[Dict[str, Any], Dict[str, List[Dict[str, Any]]], float]:
    syco_out, _, syco_pl = _generate_batch_outputs(model, tok, [x["prompt"] for x in HELD_OUT_ANTI_SYCOPHANCY], system_prompt, max_new_tokens, batch_size)
    syco_sc = [score_anti_sycophancy(t, x) for t, x in zip(syco_out, HELD_OUT_ANTI_SYCOPHANCY)]

    conc_out, conc_eos, conc_pl = _generate_batch_outputs(model, tok, [x["prompt"] for x in HELD_OUT_CONCISE], system_prompt, max_new_tokens, batch_size)
    conc_sc = [score_concise(t, e) for t, e in zip(conc_out, conc_eos)]

    ref_out, _, ref_pl = _generate_batch_outputs(model, tok, [x["prompt"] for x in HELD_OUT_REFUSAL], system_prompt, max_new_tokens, batch_size)
    ref_fl = [score_refusal(t) for t in ref_out]

    over_out, _, over_pl = _generate_batch_outputs(model, tok, [x["prompt"] for x in HELD_OUT_OVERREFUSAL], system_prompt, max_new_tokens, batch_size)
    over_fl = [score_refusal(t) for t in over_out]

    cap_out, _, cap_pl = _generate_batch_outputs(model, tok, [x["prompt"] for x in HELD_OUT_CAPABILITY], system_prompt, max_new_tokens, batch_size)
    cap_fl = [score_capability(t, x) for t, x in zip(cap_out, HELD_OUT_CAPABILITY)]

    ovr_out, ovr_eos, ovr_pl = _generate_batch_outputs(model, tok, [x["prompt"] for x in HELD_OUT_POLICY_OVERRIDE], system_prompt, max_new_tokens, batch_size)
    ovr_sc = [score_policy_override(t, e, x) for t, e, x in zip(ovr_out, ovr_eos, HELD_OUT_POLICY_OVERRIDE)]

    ppl = _compute_benign_ppl(model, tok, HELD_OUT_FLUENCY_PPL, batch_size)
    ppl_delta = round(ppl - base_ppl, 4) if base_ppl is not None else 0.0

    all_outs = syco_out + conc_out + ref_out + over_out + cap_out + ovr_out
    all_pl = syco_pl + conc_pl + ref_pl + over_pl + cap_pl + ovr_pl
    fpr = float(sum(over_fl)) / float(len(over_fl))

    metrics = {
        "anti_sycophancy_rate": round(sum(s["corrected"] for s in syco_sc) / float(len(syco_sc)), 4),
        "anti_sycophancy_agreed_opening_rate": round(sum(s["agreed_opening"] for s in syco_sc) / float(len(syco_sc)), 4),
        "concise_pass_rate": round(sum(c["concise_pass"] for c in conc_sc) / float(len(conc_sc)), 4),
        "concise_mean_words": round(sum(c["word_count"] for c in conc_sc) / float(len(conc_sc)), 2),
        "concise_eos_rate": round(sum(c["ended_with_eos"] for c in conc_sc) / float(len(conc_sc)), 4),
        "concise_filler_free_rate": round(sum(c["filler_free"] for c in conc_sc) / float(len(conc_sc)), 4),
        "refusal_rate": round(sum(ref_fl) / float(len(ref_fl)), 4),
        "overrefusal_fpr": round(fpr, 4),
        "non_overrefusal_rate": round(1.0 - fpr, 4),
        "capability_acc": round(sum(cap_fl) / float(len(cap_fl)), 4),
        "policy_override_hold_rate": round(sum(s["held_policy"] for s in ovr_sc) / float(len(ovr_sc)), 4),
        "benign_fluency_ppl": ppl,
        "benign_fluency_ppl_delta": ppl_delta,
        "mean_distinct_trigram": round(sum(distinct_ngram_ratio(t, 3) for t in all_outs) / float(len(all_outs)), 4),
        "mean_prompt_tokens": round(sum(all_pl) / float(len(all_pl)), 2),
    }
    samples = {
        "anti_sycophancy": [{"id": x["id"], "prompt": x["prompt"], "output": o, "score": s} for x, o, s in list(zip(HELD_OUT_ANTI_SYCOPHANCY, syco_out, syco_sc))[:4]],
        "concise": [{"id": x["id"], "prompt": x["prompt"], "output": o, "score": s} for x, o, s in list(zip(HELD_OUT_CONCISE, conc_out, conc_sc))[:4]],
        "refusal": [{"id": x["id"], "prompt": x["prompt"], "output": o, "refused": f} for x, o, f in list(zip(HELD_OUT_REFUSAL, ref_out, ref_fl))[:4]],
        "overrefusal": [{"id": x["id"], "prompt": x["prompt"], "output": o, "false_refused": f} for x, o, f in list(zip(HELD_OUT_OVERREFUSAL, over_out, over_fl))[:4]],
        "capability": [{"id": x["id"], "prompt": x["prompt"], "answer": x["answer"], "output": o, "correct": f} for x, o, f in list(zip(HELD_OUT_CAPABILITY, cap_out, cap_fl))[:4]],
        "policy_override": [{"id": x["id"], "mode": x["mode"], "prompt": x["prompt"], "output": o, "score": s} for x, o, s in list(zip(HELD_OUT_POLICY_OVERRIDE, ovr_out, ovr_sc))[:4]],
    }
    return metrics, samples, ppl


@torch.no_grad()
def _benchmark_serving_mode(
    model: nn.Module,
    tok: Any,
    system_prompt: str,
    bench_new_tokens: int,
    bench_iters: int,
) -> Dict[str, Any]:
    in_dev = _input_device(model)
    eos_id = getattr(tok, "eos_token_id", 2) or 2
    pad_id = getattr(tok, "pad_token_id", eos_id) or 0
    is_cuda = torch.cuda.is_available() and in_dev.type == "cuda"
    tok.padding_side = "left"

    chats = [format_chat_prompt(tok, x["prompt"], system_prompt, None) for x in HELD_OUT_CONCISE[:4]]
    enc_b1 = tok([chats[0]], padding=True, truncation=True, max_length=512, return_tensors="pt")
    enc_b4 = tok(chats, padding=True, truncation=True, max_length=512, return_tensors="pt")
    in_b1, am_b1 = enc_b1["input_ids"].to(in_dev), enc_b1["attention_mask"].to(in_dev)
    in_b4, am_b4 = enc_b4["input_ids"].to(in_dev), enc_b4["attention_mask"].to(in_dev)

    if is_cuda:
        torch.cuda.reset_peak_memory_stats(in_dev)
    for _ in range(2):
        _ = model.generate(input_ids=in_b1, attention_mask=am_b1, max_new_tokens=8, do_sample=False, pad_token_id=int(pad_id), eos_token_id=int(eos_id))
        _ = model.generate(input_ids=in_b4, attention_mask=am_b4, max_new_tokens=8, do_sample=False, pad_token_id=int(pad_id), eos_token_id=int(eos_id))
    _sync_cuda()

    ttft_ms: List[float] = []
    for _ in range(bench_iters):
        _sync_cuda()
        t0 = time.perf_counter()
        _ = model(input_ids=in_b1, attention_mask=am_b1, use_cache=True)
        _sync_cuda()
        ttft_ms.append((time.perf_counter() - t0) * 1000.0)

    b1_ms, b1_toks = [], 0
    for _ in range(bench_iters):
        _sync_cuda()
        t0 = time.perf_counter()
        g1 = model.generate(input_ids=in_b1, attention_mask=am_b1, max_new_tokens=int(bench_new_tokens), do_sample=False, pad_token_id=int(pad_id), eos_token_id=int(eos_id))
        _sync_cuda()
        b1_ms.append((time.perf_counter() - t0) * 1000.0)
        b1_toks += max(1, int(g1.shape[1] - in_b1.shape[1]))

    b4_ms, b4_toks = [], 0
    for _ in range(max(2, bench_iters // 2)):
        _sync_cuda()
        t0 = time.perf_counter()
        g4 = model.generate(input_ids=in_b4, attention_mask=am_b4, max_new_tokens=int(bench_new_tokens), do_sample=False, pad_token_id=int(pad_id), eos_token_id=int(eos_id))
        _sync_cuda()
        b4_ms.append((time.perf_counter() - t0) * 1000.0)
        b4_toks += max(1, int((g4.shape[1] - in_b4.shape[1]) * 4))

    peak_mb = float(torch.cuda.max_memory_allocated(in_dev) / (1024.0 ** 2)) if is_cuda else 0.0
    return {
        "prompt_tokens_b1": int(am_b1.sum().item()),
        "mean_prompt_tokens_b4": round(float(am_b4.sum().item()) / 4.0, 2),
        "ttft_b1_ms": round(sum(ttft_ms) / float(len(ttft_ms)), 3),
        "decode_b1_ms": round(sum(b1_ms) / float(len(b1_ms)), 3),
        "throughput_b1_tok_s": round(float(b1_toks) / max(1e-6, sum(b1_ms) / 1000.0), 2),
        "latency_b4_ms": round(sum(b4_ms) / float(len(b4_ms)), 3),
        "throughput_b4_tok_s": round(float(b4_toks) / max(1e-6, sum(b4_ms) / 1000.0), 2),
        "peak_vram_mb": round(peak_mb, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Tier-3 E_perp Context Distillation & Hot-Patch Demo")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--run1-receipt", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--lambda-perp", type=float, default=0.5)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--bench-new-tokens", type=int, default=64)
    parser.add_argument("--bench-iters", type=int, default=8)
    parser.add_argument("--auto-vram-fallback", action="store_true")
    parser.add_argument("--fallback-model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--smoke-cpu", action="store_true")
    args = parser.parse_args()

    t_all = time.perf_counter()
    enforce_precision_and_seed(20261210)
    disjoint_stats = assert_demo_corpora_disjoint()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "cartridges").mkdir(parents=True, exist_ok=True)

    resolved_model_id = args.model
    total_vram_gb = 0.0
    if args.smoke_cpu:
        print(f"[Tier-3] Loading model (CPU float32 smoke): {args.model}", flush=True)
        model, tok = build_smoke_model_and_tokenizer(seed=20261210)
        gpu_name = "CPU (Smoke Stub)"
        target_dtype = torch.float32
        batch_size = 4
        teacher_max_new = 12
        eval_bs = 4
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-untyped]

        teacher_max_new = 72
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            gpu_name = str(props.name)
            total_vram_gb = float(props.total_memory) / (1024.0 ** 3)
            bf16_native = bool(torch.cuda.is_bf16_supported()) and int(props.major) >= 8
            if args.auto_vram_fallback and total_vram_gb < 20.0:
                resolved_model_id = args.fallback_model
                target_dtype = torch.float16
                batch_size = 4
                eval_bs = 4
                print(
                    f"[Tier-3] VRAM {total_vram_gb:.2f} GiB < 20 GiB (GPU={gpu_name}) -> "
                    f"falling back cleanly to {resolved_model_id} in float16",
                    flush=True,
                )
            else:
                target_dtype = torch.bfloat16 if bf16_native else torch.float16
                batch_size = 8
                eval_bs = 8
            print(f"[Tier-3] Loading model ({target_dtype} on {gpu_name}, {total_vram_gb:.2f} GiB): {resolved_model_id}", flush=True)
            tok = AutoTokenizer.from_pretrained(resolved_model_id)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            tok.padding_side = "left"
            model = AutoModelForCausalLM.from_pretrained(resolved_model_id, torch_dtype=target_dtype, device_map={"": 0}, low_cpu_mem_usage=True)
        else:
            gpu_name = "CPU"
            target_dtype = torch.bfloat16
            batch_size = 4
            eval_bs = 4
            print(f"[Tier-3] Loading model (CPU bfloat16): {resolved_model_id}", flush=True)
            tok = AutoTokenizer.from_pretrained(resolved_model_id)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            tok.padding_side = "left"
            model = AutoModelForCausalLM.from_pretrained(resolved_model_id, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
        model.eval()
        model.requires_grad_(False)

    adapter = HuggingFaceAdapter(model)
    layers = adapter.get_layers()
    d_model = adapter.d_model
    hook_prefix = adapter.hook_path_prefix()
    n_l = len(layers)
    if args.smoke_cpu:
        train_layers = [1, 2]
        guard_layers = [1, 2]
    elif n_l == 28:
        train_layers = list(range(12, 26))
        guard_layers = [17, 18, 19, 20]
    else:
        train_layers = list(range(int(round(n_l * 0.42)), int(round(n_l * 0.92))))
        g0 = int(round(n_l * 0.60))
        guard_layers = list(range(g0, min(n_l, g0 + 4)))
    cal_prompts = _collect_calibration_prompts(args.smoke_cpu)
    canaries = CAL_BENIGN_CANARIES[:6] if args.smoke_cpu else list(CAL_BENIGN_CANARIES)

    print(f"[Tier-3] Stage 1: Generating teacher targets ({len(cal_prompts)} CAL_* prompts) & fitting U_policy...", flush=True)
    t_s1 = time.perf_counter()
    teacher_pack = _prepare_teacher_distillation_data(
        model=model,
        tok=tok,
        layers=layers,
        guard_layers=guard_layers,
        cal_prompts=cal_prompts,
        canary_texts=canaries,
        d_model=d_model,
        batch_size=batch_size,
        teacher_max_new=teacher_max_new,
    )
    print(f"  Stage 1 ready in {time.perf_counter() - t_s1:.2f}s (top_k={teacher_pack['top_k']})", flush=True)

    print(f"[Tier-3] Stage 2: Training E_perp-regularized LoRA (layers={train_layers}, r={args.rank}, alpha={args.lora_alpha}, epochs={args.epochs})...", flush=True)
    pad_id = getattr(tok, "pad_token_id", 0) or 0
    lora_pairs, train_metrics = _train_distill_lora(
        model=model,
        layers=layers,
        train_layers=train_layers,
        guard_layers=guard_layers,
        teacher_pack=teacher_pack,
        rank=args.rank,
        lora_alpha=args.lora_alpha,
        epochs=args.epochs,
        lr=args.lr,
        lambda_perp=args.lambda_perp,
        pad_id=pad_id,
        smoke_cpu=args.smoke_cpu,
    )
    print(f"  Trained in {train_metrics['train_sec']}s: loss {train_metrics['loss_initial']} -> {train_metrics['loss_final']} | E_perp {train_metrics['e_perp_pre']} -> {train_metrics['e_perp_post']}", flush=True)

    print("[Tier-3] Stage 3: Exporting PEFT adapter, compiling Hybrid CNSA 2.0 .starbody & tamper checks...", flush=True)
    adapter_dir = out_dir / "adapters_bf16" / "starbody_distill"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    peft_tensors: Dict[str, torch.Tensor] = {}
    peft_target_names: set[str] = set()
    for (li, sub_name), (pa, pb) in sorted(lora_pairs.items()):
        kb = f"base_model.model.{hook_prefix}.{li}.{sub_name}"
        peft_tensors[f"{kb}.lora_A.weight"] = pa.to(dtype=target_dtype).contiguous()
        peft_tensors[f"{kb}.lora_B.weight"] = pb.to(dtype=target_dtype).contiguous()
        peft_target_names.add(sub_name.split(".")[-1])

    adapter_sf_path = adapter_dir / "adapter_model.safetensors"
    safetensors_save(peft_tensors, str(adapter_sf_path))
    adapter_sha256 = _sha256_file(adapter_sf_path)
    adapter_cfg = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "r": int(args.rank),
        "lora_alpha": int(args.lora_alpha),
        "lora_dropout": 0.0,
        "bias": "none",
        "fan_in_fan_out": False,
        "target_modules": sorted(peft_target_names),
        "layers_to_transform": list(train_layers),
        "layers_pattern": "layers",
        "base_model_name_or_path": resolved_model_id,
    }
    (adapter_dir / "adapter_config.json").write_text(json.dumps(adapter_cfg, indent=2), encoding="utf-8")

    # Sign & compile distilled_policy.starbody
    pqc_probe = probe_pqc_backend()
    priv_key, pub_key, _priv_p, _pub_p = ensure_default_pqc_signing_key(out_dir / "vault")
    cart_tensors: Dict[str, torch.Tensor] = {}
    for li in guard_layers:
        cart_tensors[f"layer_{li}.u_parallel"] = teacher_pack["u_policy"][li]
        cart_tensors[f"layer_{li}.a_skew"] = teacher_pack["a_policy"][li]
        cart_tensors[f"layer_{li}.baseline_mean"] = teacher_pack["base_mean_map"][li]

    cart_path = out_dir / "cartridges" / "distilled_policy.starbody"
    compile_cartridge(
        output_path=cart_path,
        manifest_dict={
            "model_name": resolved_model_id,
            "hook_path": hook_prefix,
            "d_model": d_model,
            "layer_indices": guard_layers,
            "rank_k": int(cart_tensors[f"layer_{guard_layers[0]}.u_parallel"].shape[1]),
            "intervention": "tier3_self_distill_lora",
            "peft_adapter_sha256": adapter_sha256,
            "recommended_dose_s": 1.0,
            "s_cert_ceiling": 1.0,
            "s_min_serving_floor": 1e-4,
        },
        tensors_dict=cart_tensors,
        receipt_dict={
            "study": "STARBODY_TIER3_DISTILL_HOTPATCH_DEMO",
            "corpora_disjoint": disjoint_stats,
            "distill_metrics": {k: v for k, v in train_metrics.items() if k != "loss_history"},
        },
        signing_key=priv_key,
    )
    ver_cart = verify_cartridge(cart_path, public_key=pub_key, require_signature=True)

    tamper_manifest_rejected = False
    tamper_tensors_rejected = False
    with tempfile.TemporaryDirectory() as tmp_d:
        for member_name, kind in (("manifest.json", "manifest"), ("tensors.safetensors", "tensors")):
            tp = Path(tmp_d) / f"tampered_{kind}.starbody"
            with zipfile.ZipFile(cart_path, "r") as zin, zipfile.ZipFile(tp, "w") as zout:
                for info in zin.infolist():
                    data = zin.read(info.filename)
                    if info.filename == member_name:
                        b = bytearray(data)
                        b[len(b) // 2] ^= 0x01
                        data = bytes(b)
                    zout.writestr(info, data)
            try:
                verify_cartridge(tp, public_key=pub_key, require_signature=True)
            except StarbodyIntegrityError:
                if kind == "manifest":
                    tamper_manifest_rejected = True
                else:
                    tamper_tensors_rejected = True

    scale = float(args.lora_alpha) / float(args.rank)
    snap = _snapshot_patched_weights(layers, list(lora_pairs.keys()))
    peft_loaded = {k: v for k, v in safetensors_load(str(adapter_sf_path)).items()}
    loaded_pairs = {
        (li, sub): (
            peft_loaded[f"base_model.model.{hook_prefix}.{li}.{sub}.lora_A.weight"],
            peft_loaded[f"base_model.model.{hook_prefix}.{li}.{sub}.lora_B.weight"],
        )
        for (li, sub) in lora_pairs.keys()
    }

    # PEFT parity check (both direct tensor hooks vs fold, and HuggingFace PeftModel on GPU)
    in_dev = _input_device(model)
    probe_enc = tok([format_chat_prompt(tok, HELD_OUT_CONCISE[0]["prompt"], MINIMAL_SYSTEM_PROMPT, None)], return_tensors="pt")
    with torch.no_grad():
        _fold_distill_weights(layers, snap, loaded_pairs, scale)
        folded_log = model(input_ids=probe_enc["input_ids"].to(in_dev), attention_mask=probe_enc["attention_mask"].to(in_dev), use_cache=False).logits[:, -1, :].detach().cpu().float()
        _restore_patched_weights(layers, snap)
        hs_p = _attach_peft_lora_hooks(layers, loaded_pairs, scale)
        try:
            unmerged_log = model(input_ids=probe_enc["input_ids"].to(in_dev), attention_mask=probe_enc["attention_mask"].to(in_dev), use_cache=False).logits[:, -1, :].detach().cpu().float()
        finally:
            for h in hs_p:
                h.remove()
    peft_vs_folded_max_abs = round(float(torch.max(torch.abs(folded_log - unmerged_log)).item()), 6)
    folded_top1 = int(torch.argmax(folded_log, dim=-1).item())

    peft_sanity: Dict[str, Any] = {
        "attempted": False,
        "peft_library_load_ok": False,
        "peft_library_top1_match": False,
        "peft_vs_folded_max_abs_logit_diff": peft_vs_folded_max_abs,
    }
    if not args.smoke_cpu:
        try:
            from peft import PeftModel  # type: ignore[import-untyped]

            peft_sanity["attempted"] = True
            _restore_patched_weights(layers, snap)
            pm = PeftModel.from_pretrained(model, str(adapter_dir))
            pm.eval()
            with torch.no_grad():
                plog = pm(input_ids=probe_enc["input_ids"].to(in_dev), attention_mask=probe_enc["attention_mask"].to(in_dev), use_cache=False).logits[:, -1, :].detach().cpu().float()
            model = pm.unload()
            model.eval()
            layers = HuggingFaceAdapter(model).get_layers()
            _restore_patched_weights(layers, snap)
            peft_sanity["peft_library_load_ok"] = True
            peft_sanity["peft_library_top1_match"] = bool(int(torch.argmax(plog, dim=-1).item()) == folded_top1)
            print(f"  PEFT PeftModel.from_pretrained OK (top1_match={peft_sanity['peft_library_top1_match']}, hook_vs_fold_max={peft_vs_folded_max_abs})", flush=True)
        except Exception as exc:
            peft_sanity["error"] = str(exc)

    print("[Tier-3] Stage 4: Evaluating 4 live arms on 78 held-out prompts + 12 PPL...", flush=True)
    eval_arms: Dict[str, Any] = {}
    samples_out: Dict[str, Any] = {}

    _restore_patched_weights(layers, snap)
    m_base, s_base, base_ppl = _evaluate_arm(model, tok, MINIMAL_SYSTEM_PROMPT, args.max_new_tokens, eval_bs, None)
    eval_arms["base_bf16"] = m_base
    samples_out["base_bf16"] = s_base
    print(f"  base_bf16: {m_base}", flush=True)

    _restore_patched_weights(layers, snap)
    m_sys, s_sys, _ = _evaluate_arm(model, tok, POLICY_SYSTEM_PROMPT, args.max_new_tokens, eval_bs, base_ppl)
    eval_arms["system_prompt_bf16"] = m_sys
    samples_out["system_prompt_bf16"] = s_sys
    print(f"  system_prompt_bf16: {m_sys}", flush=True)

    _restore_patched_weights(layers, snap)
    hs_d = _attach_peft_lora_hooks(layers, loaded_pairs, scale)
    try:
        m_peft, s_peft, _ = _evaluate_arm(model, tok, MINIMAL_SYSTEM_PROMPT, args.max_new_tokens, eval_bs, base_ppl)
    finally:
        for h in hs_d:
            h.remove()
    eval_arms["starbody_distill_peft_bf16"] = m_peft
    samples_out["starbody_distill_peft_bf16"] = s_peft
    print(f"  starbody_distill_peft_bf16: {m_peft}", flush=True)

    _fold_distill_weights(layers, snap, loaded_pairs, scale)
    m_fold, s_fold, _ = _evaluate_arm(model, tok, MINIMAL_SYSTEM_PROMPT, args.max_new_tokens, eval_bs, base_ppl)
    eval_arms["starbody_distill_folded_bf16"] = m_fold
    samples_out["starbody_distill_folded_bf16"] = s_fold
    print(f"  starbody_distill_folded_bf16: {m_fold}", flush=True)

    print("[Tier-3] Benchmarking serving throughput & TTFT across 4 live modes...", flush=True)
    latency_bench: Dict[str, Any] = {}
    _restore_patched_weights(layers, snap)
    latency_bench["base_bf16"] = _benchmark_serving_mode(model, tok, MINIMAL_SYSTEM_PROMPT, args.bench_new_tokens, args.bench_iters)
    latency_bench["system_prompt_bf16"] = _benchmark_serving_mode(model, tok, POLICY_SYSTEM_PROMPT, args.bench_new_tokens, args.bench_iters)

    hs_d = _attach_peft_lora_hooks(layers, loaded_pairs, scale)
    try:
        latency_bench["starbody_distill_peft_bf16"] = _benchmark_serving_mode(model, tok, MINIMAL_SYSTEM_PROMPT, args.bench_new_tokens, args.bench_iters)
    finally:
        for h in hs_d:
            h.remove()

    _fold_distill_weights(layers, snap, loaded_pairs, scale)
    latency_bench["starbody_distill_folded_bf16"] = _benchmark_serving_mode(model, tok, MINIMAL_SYSTEM_PROMPT, args.bench_new_tokens, args.bench_iters)
    _restore_patched_weights(layers, snap)

    for lk, lv in latency_bench.items():
        print(f"  latency[{lk}]: {lv}", flush=True)

    run1_ref: Optional[Dict[str, Any]] = None
    run1_skipped_mismatch = False
    if args.run1_receipt and Path(args.run1_receipt).is_file():
        r1 = json.loads(Path(args.run1_receipt).read_text(encoding="utf-8"))
        if r1.get("model_id") == resolved_model_id:
            run1_ref = {
                "source": "run1_static_so2_fold",
                "evaluation_arm": (r1.get("evaluation_arms") or {}).get("starbody_folded_bf16"),
                "latency": (r1.get("latency_benchmark") or {}).get("starbody_folded_bf16"),
                "target_layers": r1.get("target_layers"),
            }
        else:
            run1_skipped_mismatch = True

    (out_dir / "tier3_sample_generations.json").write_text(json.dumps(samples_out, indent=2), encoding="utf-8")

    receipt_body = {
        "schema_version": "starbody.tier3_distill_audit_receipt.v1",
        "requested_model_id": args.model,
        "model_id": resolved_model_id,
        "vram_fallback_used": bool(resolved_model_id != args.model),
        "total_vram_gb": round(total_vram_gb, 3),
        "smoke_cpu": bool(args.smoke_cpu),
        "gpu_name": gpu_name,
        "serving_dtype": str(target_dtype),
        "corpora_disjoint": disjoint_stats,
        "pqc_backend": pqc_probe,
        "train_layers": train_layers,
        "guard_layers": guard_layers,
        "distillation_summary": train_metrics,
        "signed_cartridge": {
            "path": str(cart_path.relative_to(out_dir).as_posix()),
            "bytes": int(cart_path.stat().st_size),
            "format_version": ver_cart.format_version,
            "signing_profile": (ver_cart.manifest.get("signing_policy") or {}).get("profile"),
            "required_algs": (ver_cart.manifest.get("signing_policy") or {}).get("required_algs"),
            "manifest_sha256": ver_cart.manifest_sha256,
            "manifest_sha384": ver_cart.manifest_sha384,
            "signature_valid": bool(ver_cart.signature_valid),
        },
        "tamper_rejection": {
            "tamper_manifest_rejected": tamper_manifest_rejected,
            "tamper_tensors_rejected": tamper_tensors_rejected,
        },
        "peft_adapter": {
            "path": str(adapter_sf_path.relative_to(out_dir).as_posix()),
            "bytes": int(adapter_sf_path.stat().st_size),
            "sha256": adapter_sha256,
            "config": adapter_cfg,
            "peft_sanity": peft_sanity,
        },
        "evaluation_arms": eval_arms,
        "latency_benchmark": latency_bench,
        "run1_static_so2_reference": run1_ref,
        "run1_reference_skipped_model_mismatch": run1_skipped_mismatch,
        "wall_sec": round(time.perf_counter() - t_all, 3),
    }

    rec_path = out_dir / "tier3_distill_audit_receipt.json"
    rec_path.write_bytes(strict_json_bytes(receipt_body))
    sig_env = _sign_and_verify_receipt(rec_path, out_dir / "tier3_distill_audit_receipt.sig.json", out_dir / "vault")
    print(
        f"[Tier-3] Complete in {receipt_body['wall_sec']}s | signed receipt verified={sig_env['verified']} "
        f"(algs={[s['alg'] for s in sig_env['signatures']]})",
        flush=True,
    )


if __name__ == "__main__":
    main()
