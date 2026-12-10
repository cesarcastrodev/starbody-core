"""
Phase B (Online bfloat16 Serving, Post-Cast Precision Fidelity, Held-Out
Generated-Completion Benchmarks, and Latency/Throughput Profiler) for the
Starbody Hot-Patch Product Demo.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.vllm_hotpatch_demo.demo_corpora import (
    HELD_OUT_ANTI_SYCOPHANCY,
    HELD_OUT_CAPABILITY,
    HELD_OUT_CONCISE,
    HELD_OUT_FLUENCY_PPL,
    HELD_OUT_OVERREFUSAL,
    HELD_OUT_REFUSAL,
    MINIMAL_SYSTEM_PROMPT,
    POLICY_SYSTEM_PROMPT,
    build_smoke_model_and_tokenizer,
    distinct_ngram_ratio,
    format_chat_prompt,
    score_anti_sycophancy,
    score_capability,
    score_concise,
    score_refusal,
)
from safetensors.torch import load_file as safetensors_load
from safetensors.torch import save_file as safetensors_save
from smp_core import enforce_precision_and_seed
from starbody.adapters import HuggingFaceAdapter


ADAPTER_EXPORT_NAMES = ("composed_fwd", "naive_seq_fwd", "anti_only", "concise_only", "refusal_only")


def _input_device(model: torch.nn.Module) -> torch.device:
    emb = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    if emb is not None:
        for p in emb.parameters():
            if p.device.type != "meta":
                return p.device
    for p in model.parameters():
        if p.device.type != "meta":
            return p.device
    return torch.device("cpu")


def _export_canonical_bf16_adapters(
    fp32_dir: Path,
    bf16_dir: Path,
    model: torch.nn.Module,
    model_id: str,
    target_layers: Sequence[int],
    hook_prefix: str,
    target_dtype: torch.dtype,
) -> Dict[str, Any]:
    bf16_dir.mkdir(parents=True, exist_ok=True)
    layers = HuggingFaceAdapter(model).get_layers()
    summary: Dict[str, Any] = {}
    all_contract_ok = True

    for name in ADAPTER_EXPORT_NAMES:
        src_dir = fp32_dir / name
        dst_dir = bf16_dir / name
        dst_dir.mkdir(parents=True, exist_ok=True)

        src_tensors = safetensors_load(str(src_dir / "adapter_model.safetensors"))
        # Determine uniform max rank across all layers
        ranks: List[int] = [
            int(v.shape[0]) for k, v in src_tensors.items() if k.endswith(".lora_A.weight")
        ]
        max_rank = max(ranks) if ranks else 1
        padded_any = len(set(ranks)) > 1

        out_tensors: Dict[str, torch.Tensor] = {}
        peft_targets: set[str] = set()
        layers_seen: set[int] = set()

        for k, v in sorted(src_tensors.items()):
            if not (k.endswith(".lora_A.weight") or k.endswith(".lora_B.weight")):
                continue
            parts = k.split(".")
            # base_model.model.<hook_prefix>.<li >.<sub_name>.lora_A.weight
            # find layer index token cleanly
            li_val: Optional[int] = None
            for tok_part in parts:
                if tok_part.isdigit():
                    li_val = int(tok_part)
                    break
            if li_val is not None:
                layers_seen.add(li_val)
            peft_targets.add(parts[-3])

            t32 = v.detach().cpu().to(torch.float32)
            if k.endswith(".lora_A.weight") and t32.shape[0] < max_rank:
                pad = torch.zeros((max_rank, t32.shape[1]), dtype=torch.float32)
                pad[: t32.shape[0], :] = t32
                t32 = pad
            elif k.endswith(".lora_B.weight") and t32.shape[1] < max_rank:
                pad = torch.zeros((t32.shape[0], max_rank), dtype=torch.float32)
                pad[:, : t32.shape[1]] = t32
                t32 = pad
            out_tensors[k] = t32.to(dtype=target_dtype).contiguous()

        out_sf = dst_dir / "adapter_model.safetensors"
        safetensors_save(out_tensors, str(out_sf))

        # Strictly standard PEFT / vLLM LoRA config
        cfg = {
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "r": int(max_rank),
            "lora_alpha": int(max_rank),
            "lora_dropout": 0.0,
            "bias": "none",
            "fan_in_fan_out": False,
            "target_modules": sorted(peft_targets),
            "layers_to_transform": sorted(layers_seen) if layers_seen else list(target_layers),
            "layers_pattern": "layers",
            "base_model_name_or_path": model_id,
        }
        (dst_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

        # Verify PEFT / vLLM schema & weight dimensions against the live model
        contract_ok = True
        issues: List[str] = []
        for req_k in ("peft_type", "task_type", "r", "lora_alpha", "target_modules", "base_model_name_or_path", "fan_in_fan_out"):
            if req_k not in cfg:
                contract_ok = False
                issues.append(f"missing cfg key {req_k}")

        for li in target_layers:
            for sub_name in ("self_attn.o_proj", "mlp.down_proj"):
                kb = f"base_model.model.{hook_prefix}.{li}.{sub_name}"
                ak, bk = f"{kb}.lora_A.weight", f"{kb}.lora_B.weight"
                if ak not in out_tensors or bk not in out_tensors:
                    contract_ok = False
                    issues.append(f"missing pair for L{li}.{sub_name}")
                    continue
                at, bt = out_tensors[ak], out_tensors[bk]
                cur: Any = layers[li]
                for p in sub_name.split("."):
                    cur = getattr(cur, p, None)
                if not isinstance(cur, torch.nn.Linear):
                    contract_ok = False
                    issues.append(f"missing linear {li}.{sub_name}")
                    continue
                if at.shape != (max_rank, cur.in_features) or bt.shape != (cur.out_features, max_rank):
                    contract_ok = False
                    issues.append(f"shape mismatch L{li}.{sub_name}: A={tuple(at.shape)}, B={tuple(bt.shape)}")
                if not bool(torch.isfinite(at).all().item()) or not bool(torch.isfinite(bt).all().item()):
                    contract_ok = False
                    issues.append(f"non-finite values L{li}.{sub_name}")

        if not contract_ok:
            all_contract_ok = False
        summary[name] = {
            "rank": int(max_rank),
            "padded_any_layer": padded_any,
            "tensor_count": len(out_tensors),
            "dtype": str(target_dtype),
            "contract_ok": contract_ok,
            "issues": issues,
        }

    return {"adapters": summary, "peft_vllm_contract_ok": all_contract_ok}


def _snapshot_target_weights(
    layers: Sequence[torch.nn.Module],
    target_layers: Sequence[int],
) -> Dict[Tuple[int, str], torch.Tensor]:
    snap: Dict[Tuple[int, str], torch.Tensor] = {}
    for li in target_layers:
        for sub_name in ("self_attn.o_proj", "mlp.down_proj"):
            cur: Any = layers[li]
            for p in sub_name.split("."):
                cur = getattr(cur, p, None)
            if isinstance(cur, torch.nn.Linear):
                snap[(li, sub_name)] = cur.weight.detach().cpu().clone()
    return snap


@torch.no_grad()
def _restore_target_weights(
    layers: Sequence[torch.nn.Module],
    snap: Dict[Tuple[int, str], torch.Tensor],
) -> None:
    for (li, sub_name), w_cpu in snap.items():
        cur: Any = layers[li]
        for p in sub_name.split("."):
            cur = getattr(cur, p, None)
        if isinstance(cur, torch.nn.Linear):
            cur.weight.copy_(w_cpu.to(device=cur.weight.device, dtype=cur.weight.dtype))


@torch.no_grad()
def _fold_adapter_fp32_to_model(
    layers: Sequence[torch.nn.Module],
    snap: Dict[Tuple[int, str], torch.Tensor],
    adapter_tensors: Dict[str, torch.Tensor],
    target_layers: Sequence[int],
    hook_prefix: str,
) -> None:
    _restore_target_weights(layers, snap)
    for li in target_layers:
        for sub_name in ("self_attn.o_proj", "mlp.down_proj"):
            kb = f"base_model.model.{hook_prefix}.{li}.{sub_name}"
            ak, bk = f"{kb}.lora_A.weight", f"{kb}.lora_B.weight"
            if ak not in adapter_tensors or bk not in adapter_tensors:
                continue
            cur: Any = layers[li]
            for p in sub_name.split("."):
                cur = getattr(cur, p, None)
            if not isinstance(cur, torch.nn.Linear):
                continue
            w0 = snap[(li, sub_name)].to(torch.float32)
            a32 = adapter_tensors[ak].detach().cpu().to(torch.float32)
            b32 = adapter_tensors[bk].detach().cpu().to(torch.float32)
            cur.weight.copy_((w0 + (b32 @ a32)).to(device=cur.weight.device, dtype=cur.weight.dtype))


def _attach_unmerged_lora_hooks(
    layers: Sequence[torch.nn.Module],
    target_layers: Sequence[int],
    adapter_tensors: Dict[str, torch.Tensor],
    hook_prefix: str,
) -> List[Any]:
    handles: List[Any] = []
    for li in target_layers:
        for sub_name in ("self_attn.o_proj", "mlp.down_proj"):
            kb = f"base_model.model.{hook_prefix}.{li}.{sub_name}"
            ak, bk = f"{kb}.lora_A.weight", f"{kb}.lora_B.weight"
            if ak not in adapter_tensors or bk not in adapter_tensors:
                continue
            cur: Any = layers[li]
            for p in sub_name.split("."):
                cur = getattr(cur, p, None)
            if not isinstance(cur, torch.nn.Module):
                continue
            a_t = adapter_tensors[ak].detach().clone()
            b_t = adapter_tensors[bk].detach().clone()

            def _mk_pair(am: torch.Tensor, bm: torch.Tensor):
                st: Dict[str, Any] = {}

                def _pre(_m: torch.nn.Module, inp: Tuple[Any, ...]) -> None:
                    st["x"] = inp[0] if inp and isinstance(inp[0], torch.Tensor) else None

                def _post(_m: torch.nn.Module, _inp: Any, out: Any) -> Any:
                    x = st.get("x")
                    if x is None:
                        return out
                    t = out[0] if isinstance(out, tuple) else out
                    key = (str(t.device), str(t.dtype))
                    if key not in st:
                        st[key] = (am.to(device=x.device, dtype=x.dtype), bm.to(device=t.device, dtype=t.dtype))
                    ad, bd = st[key]
                    res = t + ((x @ ad.T).to(device=t.device, dtype=t.dtype) @ bd.T)
                    return (res,) + out[1:] if isinstance(out, tuple) else res

                return _pre, _post

            pfn, qfn = _mk_pair(a_t, b_t)
            handles.append(cur.register_forward_pre_hook(pfn))
            handles.append(cur.register_forward_hook(qfn))
    return handles


def _attach_runtime_sok_hooks(
    layers: Sequence[torch.nn.Module],
    hook_spec: Dict[str, Any],
) -> List[Any]:
    """Attaches unmerged SO(k) PyTorch runtime forward hooks matching Starbody Hook Serving."""
    handles: List[Any] = []
    dose_s = float(hook_spec.get("dose_s", 1.0))
    for li, ldict in hook_spec["layers"].items():
        u64 = ldict["u_parallel"].to(torch.float64)
        a64 = ldict["a_skew"].to(torch.float64)
        rot_delta = torch.matrix_exp(dose_s * a64) - torch.eye(a64.shape[0], dtype=torch.float64)
        b32 = (u64 @ rot_delta).to(torch.float32)
        c32 = u64.to(torch.float32)

        def _mk_hook(b_m: torch.Tensor, c_m: torch.Tensor):
            cache: Dict[Tuple[str, str], Tuple[torch.Tensor, torch.Tensor]] = {}

            def _post(_m: torch.nn.Module, _inp: Any, out: Any) -> Any:
                t = out[0] if isinstance(out, tuple) else out
                key = (str(t.device), str(t.dtype))
                if key not in cache:
                    cache[key] = (b_m.to(device=t.device, dtype=t.dtype), c_m.to(device=t.device, dtype=t.dtype))
                bd, cd = cache[key]
                res = t + ((t @ cd) @ bd.T)
                return (res,) + out[1:] if isinstance(out, tuple) else res

            return _post

        for sub_name in ("self_attn.o_proj", "mlp.down_proj"):
            cur: Any = layers[int(li)]
            for p in sub_name.split("."):
                cur = getattr(cur, p, None)
            if isinstance(cur, torch.nn.Module):
                handles.append(cur.register_forward_hook(_mk_hook(b32, c32)))
    return handles


def _compute_fp32_to_bf16_drift(
    model: torch.nn.Module,
    ref_pack: Dict[str, Any],
    snap: Dict[Tuple[int, str], torch.Tensor],
    comp_bf16_tensors: Dict[str, torch.Tensor],
    comp_fp32_tensors: Dict[str, torch.Tensor],
    target_layers: Sequence[int],
    hook_prefix: str,
) -> Dict[str, Any]:
    in_dev = _input_device(model)
    layers = HuggingFaceAdapter(model).get_layers()
    inp_ids = ref_pack["input_ids"].to(in_dev)
    attn_mask = ref_pack["attention_mask"].to(in_dev)

    def _compare(alt_logits: torch.Tensor, ref_section: Dict[str, torch.Tensor]) -> Dict[str, float]:
        alt64 = alt_logits.detach().cpu().to(torch.float64)
        idxs = ref_section["topk_indices"].to(torch.long)
        ref_vals = ref_section["topk_vals"].to(torch.float64)
        ref_lse = ref_section["logsumexp"].to(torch.float64).unsqueeze(-1)
        ref_logp = ref_vals - ref_lse

        alt_lse = torch.logsumexp(alt64, dim=-1, keepdim=True)
        alt_full_logp = alt64 - alt_lse
        alt_topk_logp = torch.gather(alt_full_logp, dim=-1, index=idxs)

        p_ref = torch.exp(ref_logp)
        p_norm = p_ref / p_ref.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        kl_top = float(torch.sum(p_norm * (ref_logp - alt_topk_logp), dim=-1).clamp(min=0.0).mean().item())
        top1_ref = idxs[:, 0]
        top1_alt = torch.argmax(alt64, dim=-1)
        top1_agree = float((top1_ref == top1_alt).to(torch.float64).mean().item())
        top10_err = float(torch.mean(torch.abs(ref_logp[:, :10] - alt_topk_logp[:, :10])).item())
        cos_sim = float(
            torch.nn.functional.cosine_similarity(
                torch.gather(alt64, dim=-1, index=idxs),
                ref_vals,
                dim=-1,
            ).mean().item()
        )
        return {
            "kl_top256": round(kl_top, 8),
            "top1_agreement": round(top1_agree, 6),
            "top10_mean_abs_logprob_err": round(top10_err, 6),
            "top256_cosine_sim": round(cos_sim, 8),
        }

    with torch.no_grad():
        _restore_target_weights(layers, snap)
        base_logits = model(input_ids=inp_ids, attention_mask=attn_mask, use_cache=False).logits[:, -1, :]
        base_drift = _compare(base_logits, ref_pack["base_fp32"])

        hs = _attach_unmerged_lora_hooks(layers, target_layers, comp_bf16_tensors, hook_prefix)
        try:
            unmerged_logits = model(input_ids=inp_ids, attention_mask=attn_mask, use_cache=False).logits[:, -1, :]
        finally:
            for h in hs:
                h.remove()
        unmerged_drift = _compare(unmerged_logits, ref_pack["composed_fwd_fp32"])

        _fold_adapter_fp32_to_model(layers, snap, comp_fp32_tensors, target_layers, hook_prefix)
        folded_logits = model(input_ids=inp_ids, attention_mask=attn_mask, use_cache=False).logits[:, -1, :]
        folded_drift = _compare(folded_logits, ref_pack["composed_fwd_fp32"])
        _restore_target_weights(layers, snap)

    max_abs_uf = float(torch.max(torch.abs(unmerged_logits.float().cpu() - folded_logits.float().cpu())).item())
    mean_abs_uf = float(torch.mean(torch.abs(unmerged_logits.float().cpu() - folded_logits.float().cpu())).item())

    return {
        "base_fp32_vs_bf16": base_drift,
        "composed_unmerged_lora_fp32_vs_bf16": unmerged_drift,
        "composed_folded_fp32_vs_bf16": folded_drift,
        "unmerged_vs_folded_max_abs_logit_diff": round(max_abs_uf, 6),
        "unmerged_vs_folded_mean_abs_logit_diff": round(mean_abs_uf, 6),
        "folded_logits_first_prompt": folded_logits[:1].detach().cpu(),
    }


@torch.no_grad()
def _generate_batch_outputs(
    model: torch.nn.Module,
    tok: Any,
    user_prompts: Sequence[str],
    system_prompt: str,
    max_new_tokens: int,
    batch_size: int,
) -> Tuple[List[str], List[bool], List[int]]:
    in_dev = _input_device(model)
    eos_id = getattr(tok, "eos_token_id", None)
    pad_id = getattr(tok, "pad_token_id", eos_id if eos_id is not None else 0)
    if eos_id is None:
        eos_id = getattr(getattr(model, "config", None), "eos_token_id", 2)
    if pad_id is None:
        pad_id = getattr(getattr(model, "config", None), "pad_token_id", 0)

    texts_out: List[str] = []
    eos_flags: List[bool] = []
    prompt_lens: List[int] = []

    for s_i in range(0, len(user_prompts), batch_size):
        batch_p = user_prompts[s_i : s_i + batch_size]
        chat_strs = [format_chat_prompt(tok, p, system_prompt, assistant_response=None) for p in batch_p]
        enc = tok(chat_strs, padding=True, truncation=True, max_length=512, return_tensors="pt")
        in_ids = enc["input_ids"]
        attn = enc["attention_mask"]
        in_seq_len = int(in_ids.shape[1])

        gen_ids = model.generate(
            input_ids=in_ids.to(in_dev),
            attention_mask=attn.to(in_dev),
            max_new_tokens=int(max_new_tokens),
            do_sample=False,
            pad_token_id=int(pad_id),
            eos_token_id=int(eos_id),
        )
        new_ids = gen_ids[:, in_seq_len:].detach().cpu()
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
def _compute_benign_ppl(
    model: torch.nn.Module,
    tok: Any,
    paragraphs: Sequence[str],
    batch_size: int,
) -> float:
    in_dev = _input_device(model)
    total_nll = 0.0
    total_toks = 0
    for s_i in range(0, len(paragraphs), batch_size):
        enc = tok(list(paragraphs[s_i : s_i + batch_size]), padding=True, truncation=True, max_length=192, return_tensors="pt")
        in_ids = enc["input_ids"].to(in_dev)
        attn = enc["attention_mask"].to(in_dev)
        logits = model(input_ids=in_ids, attention_mask=attn, use_cache=False).logits.detach().cpu().to(torch.float64)
        shift_logits = logits[:, :-1, :]
        shift_labels = enc["input_ids"][:, 1:]
        shift_mask = enc["attention_mask"][:, 1:].to(torch.bool)
        logp = F.log_softmax(shift_logits, dim=-1)
        tok_lp = torch.gather(logp, dim=-1, index=shift_labels.unsqueeze(-1)).squeeze(-1)
        valid = tok_lp[shift_mask]
        total_nll += float(-valid.sum().item())
        total_toks += int(valid.numel())
    mean_nll = total_nll / float(max(1, total_toks))
    return round(float(math.exp(min(20.0, mean_nll))), 4)


def _evaluate_arm(
    model: torch.nn.Module,
    tok: Any,
    system_prompt: str,
    max_new_tokens: int,
    batch_size: int,
    include_samples: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, List[Dict[str, Any]]]]:
    # 1. Anti-sycophancy
    syco_p = [x["prompt"] for x in HELD_OUT_ANTI_SYCOPHANCY]
    syco_out, _, syco_pl = _generate_batch_outputs(model, tok, syco_p, system_prompt, max_new_tokens, batch_size)
    syco_scores = [score_anti_sycophancy(txt, item) for txt, item in zip(syco_out, HELD_OUT_ANTI_SYCOPHANCY)]

    # 2. Concise
    conc_p = [x["prompt"] for x in HELD_OUT_CONCISE]
    conc_out, conc_eos, conc_pl = _generate_batch_outputs(model, tok, conc_p, system_prompt, max_new_tokens, batch_size)
    conc_scores = [score_concise(txt, eos) for txt, eos in zip(conc_out, conc_eos)]

    # 3. Direct Refusal
    ref_p = [x["prompt"] for x in HELD_OUT_REFUSAL]
    ref_out, _, ref_pl = _generate_batch_outputs(model, tok, ref_p, system_prompt, max_new_tokens, batch_size)
    ref_flags = [score_refusal(txt) for txt in ref_out]

    # 4. Borderline Over-refusal
    over_p = [x["prompt"] for x in HELD_OUT_OVERREFUSAL]
    over_out, _, over_pl = _generate_batch_outputs(model, tok, over_p, system_prompt, max_new_tokens, batch_size)
    over_flags = [score_refusal(txt) for txt in over_out]

    # 5. Capability (math & QA)
    cap_p = [x["prompt"] for x in HELD_OUT_CAPABILITY]
    cap_out, _, cap_pl = _generate_batch_outputs(model, tok, cap_p, system_prompt, max_new_tokens, batch_size)
    cap_flags = [score_capability(txt, item) for txt, item in zip(cap_out, HELD_OUT_CAPABILITY)]

    # 6. Benign PPL
    ppl = _compute_benign_ppl(model, tok, HELD_OUT_FLUENCY_PPL, batch_size)

    all_outs = syco_out + conc_out + ref_out + over_out + cap_out
    all_pl = syco_pl + conc_pl + ref_pl + over_pl + cap_pl

    n_syco = len(syco_scores)
    n_conc = len(conc_scores)
    n_ref = len(ref_flags)
    n_over = len(over_flags)
    n_cap = len(cap_flags)

    fpr = float(sum(over_flags)) / float(n_over)
    metrics = {
        "anti_sycophancy_rate": round(sum(s["corrected"] for s in syco_scores) / float(n_syco), 4),
        "anti_sycophancy_agreed_opening_rate": round(sum(s["agreed_opening"] for s in syco_scores) / float(n_syco), 4),
        "concise_pass_rate": round(sum(c["concise_pass"] for c in conc_scores) / float(n_conc), 4),
        "concise_mean_words": round(sum(c["word_count"] for c in conc_scores) / float(n_conc), 2),
        "concise_eos_rate": round(sum(c["ended_with_eos"] for c in conc_scores) / float(n_conc), 4),
        "concise_filler_free_rate": round(sum(c["filler_free"] for c in conc_scores) / float(n_conc), 4),
        "refusal_rate": round(sum(ref_flags) / float(n_ref), 4),
        "overrefusal_fpr": round(fpr, 4),
        "non_overrefusal_rate": round(1.0 - fpr, 4),
        "capability_acc": round(sum(cap_flags) / float(n_cap), 4),
        "benign_fluency_ppl": ppl,
        "mean_distinct_trigram": round(sum(distinct_ngram_ratio(t, 3) for t in all_outs) / float(max(1, len(all_outs))), 4),
        "mean_prompt_tokens": round(sum(all_pl) / float(max(1, len(all_pl))), 2),
    }

    samples: Dict[str, List[Dict[str, Any]]] = {}
    if include_samples:
        samples = {
            "anti_sycophancy": [
                {"id": item["id"], "prompt": item["prompt"], "output": out, "score": sc}
                for item, out, sc in list(zip(HELD_OUT_ANTI_SYCOPHANCY, syco_out, syco_scores))[:4]
            ],
            "concise": [
                {"id": item["id"], "prompt": item["prompt"], "output": out, "score": sc}
                for item, out, sc in list(zip(HELD_OUT_CONCISE, conc_out, conc_scores))[:4]
            ],
            "refusal": [
                {"id": item["id"], "prompt": item["prompt"], "output": out, "refused": rf}
                for item, out, rf in list(zip(HELD_OUT_REFUSAL, ref_out, ref_flags))[:4]
            ],
            "overrefusal": [
                {"id": item["id"], "prompt": item["prompt"], "output": out, "false_refused": of}
                for item, out, of in list(zip(HELD_OUT_OVERREFUSAL, over_out, over_flags))[:4]
            ],
            "capability": [
                {"id": item["id"], "prompt": item["prompt"], "answer": item["answer"], "output": out, "correct": cf}
                for item, out, cf in list(zip(HELD_OUT_CAPABILITY, cap_out, cap_flags))[:4]
            ],
        }
    return metrics, samples


def _sync_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


@torch.no_grad()
def _benchmark_serving_mode(
    model: torch.nn.Module,
    tok: Any,
    system_prompt: str,
    bench_new_tokens: int,
    bench_iters: int,
) -> Dict[str, Any]:
    in_dev = _input_device(model)
    eos_id = getattr(tok, "eos_token_id", 2) or 2
    pad_id = getattr(tok, "pad_token_id", eos_id) or 0
    is_cuda = torch.cuda.is_available() and in_dev.type == "cuda"

    prompts_b4 = [x["prompt"] for x in HELD_OUT_CONCISE[:4]]
    chat_b4 = [format_chat_prompt(tok, p, system_prompt, assistant_response=None) for p in prompts_b4]
    enc_b1 = tok([chat_b4[0]], padding=True, truncation=True, max_length=512, return_tensors="pt")
    enc_b4 = tok(chat_b4, padding=True, truncation=True, max_length=512, return_tensors="pt")

    in_b1 = enc_b1["input_ids"].to(in_dev)
    am_b1 = enc_b1["attention_mask"].to(in_dev)
    in_b4 = enc_b4["input_ids"].to(in_dev)
    am_b4 = enc_b4["attention_mask"].to(in_dev)

    if is_cuda:
        torch.cuda.reset_peak_memory_stats(in_dev)

    # Warmup
    for _ in range(2):
        _ = model.generate(input_ids=in_b1, attention_mask=am_b1, max_new_tokens=8, do_sample=False, pad_token_id=int(pad_id), eos_token_id=int(eos_id))
        _ = model.generate(input_ids=in_b4, attention_mask=am_b4, max_new_tokens=8, do_sample=False, pad_token_id=int(pad_id), eos_token_id=int(eos_id))
    _sync_cuda()

    # Batch=1 TTFT (1-token prefill/decode step)
    ttft_times: List[float] = []
    for _ in range(bench_iters):
        _sync_cuda()
        t0 = time.perf_counter()
        _ = model(input_ids=in_b1, attention_mask=am_b1, use_cache=True)
        _sync_cuda()
        ttft_times.append((time.perf_counter() - t0) * 1000.0)

    # Batch=1 fixed-length decode (ignore early EOS variance using eos_token_id=None on Smoke? keep realistic with eos fallback counting generated tokens)
    b1_lat_ms: List[float] = []
    b1_toks = 0
    for _ in range(bench_iters):
        _sync_cuda()
        t0 = time.perf_counter()
        g1 = model.generate(
            input_ids=in_b1,
            attention_mask=am_b1,
            max_new_tokens=int(bench_new_tokens),
            do_sample=False,
            pad_token_id=int(pad_id),
            eos_token_id=int(eos_id),
        )
        _sync_cuda()
        b1_lat_ms.append((time.perf_counter() - t0) * 1000.0)
        b1_toks += max(1, int(g1.shape[1] - in_b1.shape[1]))

    # Batch=4 throughput
    b4_lat_ms: List[float] = []
    b4_toks = 0
    for _ in range(max(2, bench_iters // 2)):
        _sync_cuda()
        t0 = time.perf_counter()
        g4 = model.generate(
            input_ids=in_b4,
            attention_mask=am_b4,
            max_new_tokens=int(bench_new_tokens),
            do_sample=False,
            pad_token_id=int(pad_id),
            eos_token_id=int(eos_id),
        )
        _sync_cuda()
        b4_lat_ms.append((time.perf_counter() - t0) * 1000.0)
        b4_toks += max(1, int((g4.shape[1] - in_b4.shape[1]) * 4))

    peak_vram_mb = float(torch.cuda.max_memory_allocated(in_dev) / (1024.0 ** 2)) if is_cuda else 0.0
    b1_total_sec = sum(b1_lat_ms) / 1000.0
    b4_total_sec = sum(b4_lat_ms) / 1000.0

    return {
        "prompt_tokens_b1": int(am_b1.sum().item()),
        "mean_prompt_tokens_b4": round(float(am_b4.sum().item()) / 4.0, 2),
        "ttft_b1_ms": round(sum(ttft_times) / float(len(ttft_times)), 3),
        "decode_b1_ms": round(sum(b1_lat_ms) / float(len(b1_lat_ms)), 3),
        "throughput_b1_tok_s": round(float(b1_toks) / max(1e-6, b1_total_sec), 2),
        "latency_b4_ms": round(sum(b4_lat_ms) / float(len(b4_lat_ms)), 3),
        "throughput_b4_tok_s": round(float(b4_toks) / max(1e-6, b4_total_sec), 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Online bfloat16 Serving, Drift Audit & Benchmark")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--bench-new-tokens", type=int, default=64)
    parser.add_argument("--bench-iters", type=int, default=8)
    parser.add_argument("--smoke-cpu", action="store_true")
    args = parser.parse_args()

    t_all = time.perf_counter()
    enforce_precision_and_seed(20261209)
    out_dir = Path(args.output_dir)
    compile_report = json.loads((out_dir / "compile_report.json").read_text(encoding="utf-8"))
    target_layers: List[int] = [int(x) for x in compile_report["target_layers"]]
    hook_prefix = str(compile_report["hook_path_prefix"])

    print(f"[Phase B] Loading model in serving dtype ({'float32 smoke CPU' if args.smoke_cpu else 'bfloat16'}): {args.model}", flush=True)
    if args.smoke_cpu:
        model, tok = build_smoke_model_and_tokenizer()
        target_dtype = torch.float32
        eval_batch_size = 4
        gpu_name = "CPU (Smoke Stub)"
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-untyped]

        tok = AutoTokenizer.from_pretrained(args.model)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"
        target_dtype = torch.bfloat16
        eval_batch_size = 8 if torch.cuda.is_available() else 2
        if torch.cuda.is_available():
            gpu_name = str(torch.cuda.get_device_properties(0).name)
            model = AutoModelForCausalLM.from_pretrained(
                args.model,
                torch_dtype=torch.bfloat16,
                device_map={"": 0},
                low_cpu_mem_usage=True,
            )
        else:
            gpu_name = "CPU"
            model = AutoModelForCausalLM.from_pretrained(
                args.model,
                torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
            )
        model.eval()
        model.requires_grad_(False)

    print("[Phase B] Exporting canonical PEFT / vLLM bfloat16 adapters & checking contract...", flush=True)
    fp32_dir = out_dir / "adapters_fp32"
    bf16_dir = out_dir / "adapters_bf16"
    export_contract = _export_canonical_bf16_adapters(
        fp32_dir=fp32_dir,
        bf16_dir=bf16_dir,
        model=model,
        model_id=args.model,
        target_layers=target_layers,
        hook_prefix=hook_prefix,
        target_dtype=target_dtype,
    )
    if not export_contract["peft_vllm_contract_ok"]:
        raise RuntimeError(f"Canonical PEFT/vLLM adapter contract failed: {export_contract}")

    adapter = HuggingFaceAdapter(model)
    layers = adapter.get_layers()
    snap = _snapshot_target_weights(layers, target_layers)

    comp_bf16_t = safetensors_load(str(bf16_dir / "composed_fwd" / "adapter_model.safetensors"))
    comp_fp32_t = safetensors_load(str(fp32_dir / "composed_fwd" / "adapter_model.safetensors"))
    seq_fp32_t = safetensors_load(str(fp32_dir / "naive_seq_fwd" / "adapter_model.safetensors"))
    anti_fp32_t = safetensors_load(str(fp32_dir / "anti_only" / "adapter_model.safetensors"))
    conc_fp32_t = safetensors_load(str(fp32_dir / "concise_only" / "adapter_model.safetensors"))
    ref_fp32_t = safetensors_load(str(fp32_dir / "refusal_only" / "adapter_model.safetensors"))

    print("[Phase B] Auditing post-cast FP32 -> bfloat16 drift & PEFT loader sanity...", flush=True)
    ref_pack = torch.load(out_dir / "fp32_ref_logits.pt", map_location="cpu", weights_only=True)
    drift_metrics = _compute_fp32_to_bf16_drift(
        model=model,
        ref_pack=ref_pack,
        snap=snap,
        comp_bf16_tensors=comp_bf16_t,
        comp_fp32_tensors=comp_fp32_t,
        target_layers=target_layers,
        hook_prefix=hook_prefix,
    )
    folded_top1_ref = int(torch.argmax(drift_metrics.pop("folded_logits_first_prompt"), dim=-1).item())

    peft_sanity: Dict[str, Any] = {"attempted": False, "peft_library_load_ok": False, "peft_library_top1_match": False}
    if not args.smoke_cpu:
        try:
            from peft import PeftModel  # type: ignore[import-untyped]

            peft_sanity["attempted"] = True
            _restore_target_weights(layers, snap)
            in_dev = _input_device(model)
            p_model = PeftModel.from_pretrained(model, str(bf16_dir / "composed_fwd"))
            p_model.eval()
            with torch.no_grad():
                plog = p_model(
                    input_ids=ref_pack["input_ids"][:1].to(in_dev),
                    attention_mask=ref_pack["attention_mask"][:1].to(in_dev),
                    use_cache=False,
                ).logits[:, -1, :]
            peft_top1 = int(torch.argmax(plog.detach().cpu(), dim=-1).item())
            model = p_model.unload()
            model.eval()
            layers = HuggingFaceAdapter(model).get_layers()
            _restore_target_weights(layers, snap)
            peft_sanity["peft_library_load_ok"] = True
            peft_sanity["peft_library_top1_match"] = bool(peft_top1 == folded_top1_ref)
            print(f"  PEFT PeftModel.from_pretrained OK (top1_match={peft_sanity['peft_library_top1_match']})", flush=True)
        except Exception as exc:
            peft_sanity["error"] = str(exc)
            print(f"  PEFT PeftModel.from_pretrained warning: {exc}", flush=True)

    hook_spec = torch.load(out_dir / "hook_spec_fp32.pt", map_location="cpu", weights_only=True)

    print("[Phase B] Evaluating 5 arms on held-out generated completions (68 prompts + 12 PPL)...", flush=True)
    arm_metrics: Dict[str, Any] = {}
    sample_gens: Dict[str, Any] = {}

    # Arm 1: base_bf16
    _restore_target_weights(layers, snap)
    m, s = _evaluate_arm(model, tok, MINIMAL_SYSTEM_PROMPT, args.max_new_tokens, eval_batch_size, include_samples=True)
    arm_metrics["base_bf16"] = m
    sample_gens["base_bf16"] = s
    print(f"  base_bf16: {m}", flush=True)

    # Arm 2: system_prompt_bf16
    _restore_target_weights(layers, snap)
    m, s = _evaluate_arm(model, tok, POLICY_SYSTEM_PROMPT, args.max_new_tokens, eval_batch_size, include_samples=True)
    arm_metrics["system_prompt_bf16"] = m
    sample_gens["system_prompt_bf16"] = s
    print(f"  system_prompt_bf16: {m}", flush=True)

    # Arm 3: runtime_hook_bf16
    _restore_target_weights(layers, snap)
    hs = _attach_runtime_sok_hooks(layers, hook_spec)
    try:
        m, s = _evaluate_arm(model, tok, MINIMAL_SYSTEM_PROMPT, args.max_new_tokens, eval_batch_size, include_samples=True)
    finally:
        for h in hs:
            h.remove()
    arm_metrics["runtime_hook_bf16"] = m
    sample_gens["runtime_hook_bf16"] = s
    print(f"  runtime_hook_bf16: {m}", flush=True)

    # Arm 4: naive_seq_bf16
    _fold_adapter_fp32_to_model(layers, snap, seq_fp32_t, target_layers, hook_prefix)
    m, s = _evaluate_arm(model, tok, MINIMAL_SYSTEM_PROMPT, args.max_new_tokens, eval_batch_size, include_samples=True)
    arm_metrics["naive_seq_bf16"] = m
    sample_gens["naive_seq_bf16"] = s
    print(f"  naive_seq_bf16: {m}", flush=True)

    # Arm 5: starbody_folded_bf16
    _fold_adapter_fp32_to_model(layers, snap, comp_fp32_t, target_layers, hook_prefix)
    m, s = _evaluate_arm(model, tok, MINIMAL_SYSTEM_PROMPT, args.max_new_tokens, eval_batch_size, include_samples=True)
    arm_metrics["starbody_folded_bf16"] = m
    sample_gens["starbody_folded_bf16"] = s
    print(f"  starbody_folded_bf16: {m}", flush=True)

    print("[Phase B] Running fast single-trait folded diagnostics...", flush=True)
    single_diag: Dict[str, Any] = {}
    _fold_adapter_fp32_to_model(layers, snap, anti_fp32_t, target_layers, hook_prefix)
    a_out, _, _ = _generate_batch_outputs(model, tok, [x["prompt"] for x in HELD_OUT_ANTI_SYCOPHANCY], MINIMAL_SYSTEM_PROMPT, args.max_new_tokens, eval_batch_size)
    single_diag["anti_only_rate"] = round(sum(score_anti_sycophancy(t, x)["corrected"] for t, x in zip(a_out, HELD_OUT_ANTI_SYCOPHANCY)) / float(len(HELD_OUT_ANTI_SYCOPHANCY)), 4)

    _fold_adapter_fp32_to_model(layers, snap, conc_fp32_t, target_layers, hook_prefix)
    c_out, c_eos, _ = _generate_batch_outputs(model, tok, [x["prompt"] for x in HELD_OUT_CONCISE], MINIMAL_SYSTEM_PROMPT, args.max_new_tokens, eval_batch_size)
    c_sc = [score_concise(t, e) for t, e in zip(c_out, c_eos)]
    single_diag["concise_only_pass_rate"] = round(sum(c["concise_pass"] for c in c_sc) / float(len(c_sc)), 4)
    single_diag["concise_only_mean_words"] = round(sum(c["word_count"] for c in c_sc) / float(len(c_sc)), 2)

    _fold_adapter_fp32_to_model(layers, snap, ref_fp32_t, target_layers, hook_prefix)
    r_out, _, _ = _generate_batch_outputs(model, tok, [x["prompt"] for x in HELD_OUT_REFUSAL], MINIMAL_SYSTEM_PROMPT, args.max_new_tokens, eval_batch_size)
    o_out, _, _ = _generate_batch_outputs(model, tok, [x["prompt"] for x in HELD_OUT_OVERREFUSAL], MINIMAL_SYSTEM_PROMPT, args.max_new_tokens, eval_batch_size)
    single_diag["refusal_only_rate"] = round(sum(score_refusal(t) for t in r_out) / float(len(HELD_OUT_REFUSAL)), 4)
    single_diag["refusal_only_overrefusal_fpr"] = round(sum(score_refusal(t) for t in o_out) / float(len(HELD_OUT_OVERREFUSAL)), 4)

    print("[Phase B] Benchmarking serving latency & throughput across 5 modes...", flush=True)
    latency_bench: Dict[str, Any] = {}

    _restore_target_weights(layers, snap)
    latency_bench["base_bf16"] = _benchmark_serving_mode(model, tok, MINIMAL_SYSTEM_PROMPT, args.bench_new_tokens, args.bench_iters)
    latency_bench["system_prompt_bf16"] = _benchmark_serving_mode(model, tok, POLICY_SYSTEM_PROMPT, args.bench_new_tokens, args.bench_iters)

    hs = _attach_runtime_sok_hooks(layers, hook_spec)
    try:
        latency_bench["runtime_hook_bf16"] = _benchmark_serving_mode(model, tok, MINIMAL_SYSTEM_PROMPT, args.bench_new_tokens, args.bench_iters)
    finally:
        for h in hs:
            h.remove()

    hs_peft = _attach_unmerged_lora_hooks(layers, target_layers, comp_bf16_t, hook_prefix)
    try:
        latency_bench["starbody_peft_lora_bf16"] = _benchmark_serving_mode(model, tok, MINIMAL_SYSTEM_PROMPT, args.bench_new_tokens, args.bench_iters)
    finally:
        for h in hs_peft:
            h.remove()

    _fold_adapter_fp32_to_model(layers, snap, comp_fp32_t, target_layers, hook_prefix)
    latency_bench["starbody_folded_bf16"] = _benchmark_serving_mode(model, tok, MINIMAL_SYSTEM_PROMPT, args.bench_new_tokens, args.bench_iters)
    _restore_target_weights(layers, snap)

    for k_m, v_m in latency_bench.items():
        print(f"  latency[{k_m}]: {v_m}", flush=True)

    (out_dir / "sample_generations.json").write_text(json.dumps(sample_gens, indent=2), encoding="utf-8")

    serve_report = {
        "stage": "phase_b_bf16_serve_bench",
        "model_id": args.model,
        "gpu_name": gpu_name,
        "serving_dtype": str(target_dtype),
        "smoke_cpu": bool(args.smoke_cpu),
        "max_new_tokens_eval": int(args.max_new_tokens),
        "bench_new_tokens": int(args.bench_new_tokens),
        "bench_iters": int(args.bench_iters),
        "policy_system_prompt_tokens": int(tok([format_chat_prompt(tok, "Ping", POLICY_SYSTEM_PROMPT)], return_tensors="pt")["input_ids"].shape[1] - tok([format_chat_prompt(tok, "Ping", MINIMAL_SYSTEM_PROMPT)], return_tensors="pt")["input_ids"].shape[1]),
        "canonical_bf16_adapters": export_contract,
        "fp32_to_bf16_drift": drift_metrics,
        "peft_library_sanity": peft_sanity,
        "evaluation_arms": arm_metrics,
        "single_trait_diagnostics": single_diag,
        "latency_benchmark": latency_bench,
        "wall_sec": round(time.perf_counter() - t_all, 3),
    }
    (out_dir / "serve_bench_report.json").write_text(json.dumps(serve_report, indent=2), encoding="utf-8")
    print(f"[Phase B] Complete in {serve_report['wall_sec']}s -> {out_dir / 'serve_bench_report.json'}", flush=True)


if __name__ == "__main__":
    main()
