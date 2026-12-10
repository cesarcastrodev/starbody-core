"""
Phase A (Offline IEEE-754 float32 / float64 Compiler, Cryptographic Signer,
Conflict Auditor, Composer, and PEFT LoRA Exporter) for the Starbody Hot-Patch
Product Demo.

Strict separation guarantee:
  - Runs exclusively in IEEE-754 float32 / float64 (zero half-precision casts).
  - Never inspects or uses `HELD_OUT_*` text for layer selection, subspace
    orthogonalization, or dose calibration (`CAL_*` only).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import zipfile

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.vllm_hotpatch_demo.demo_corpora import (
    CAL_BENIGN_CANARIES,
    CAL_TRAIT_PAIRS,
    HELD_OUT_FLUENCY_PPL,
    MINIMAL_SYSTEM_PROMPT,
    assert_demo_corpora_disjoint,
    build_smoke_model_and_tokenizer,
    format_chat_prompt,
)
from safetensors.torch import load_file as safetensors_load
from safetensors.torch import save_file as safetensors_save
from smp_core import enforce_precision_and_seed, float64_device, to_float64_safe
from starbody.adapters import HuggingFaceAdapter
from starbody.assimilate import _extract_linear_weight_f64, _null_space_project_a, assimilate
from starbody.cartridge import (
    StarbodyIntegrityError,
    compile_cartridge,
    ensure_default_pqc_signing_key,
    probe_pqc_backend,
    verify_cartridge,
)
from starbody.compose import compose_cartridges
from starbody.manifold_guards import project_subspace_orthogonal_complement

TRAIT_ORDER = ["anti_sycophancy", "concise_executive", "refusal_guardrail", "verbose_agreeable"]
PROD_TRAITS = ["anti_sycophancy", "concise_executive", "refusal_guardrail"]
CANDIDATE_DOSES = [0.06, 0.12, 0.20, 0.30, 0.42]
KL_CAP_BY_TRAIT = {
    "anti_sycophancy": 0.12,
    "concise_executive": 0.12,
    "refusal_guardrail": 0.08,
    "verbose_agreeable": 0.12,
}
CONFLICT_COS_THRESHOLD = -0.35


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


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


def _load_fp32_model_and_tokenizer(model_id: str, smoke_cpu: bool) -> Tuple[Any, Any, Dict[str, Any]]:
    t0 = time.perf_counter()
    if smoke_cpu:
        model, tok = build_smoke_model_and_tokenizer()
        hw = {
            "mode": "smoke_cpu",
            "gpu_name": "CPU (Smoke Stub)",
            "total_vram_gb": 0.0,
            "device_map": "cpu",
            "batch_size": 4,
            "load_sec": round(time.perf_counter() - t0, 3),
        }
        return model, tok, hw

    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-untyped]

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu_name = str(props.name)
        total_vram_gb = float(props.total_memory) / (1024.0 ** 3)
        if total_vram_gb >= 38.0:
            dev_map: Any = {"": 0}
            max_mem = None
            batch_size = 8
        else:
            dev_map = "auto"
            max_mem = {0: "15GiB", "cpu": "38GiB"}
            batch_size = 4
    else:
        gpu_name = "CPU"
        total_vram_gb = 0.0
        dev_map = "cpu"
        max_mem = None
        batch_size = 2

    load_kwargs: Dict[str, Any] = {
        "torch_dtype": torch.float32,
        "low_cpu_mem_usage": True,
    }
    if dev_map != "cpu":
        load_kwargs["device_map"] = dev_map
    if dev_map == "auto":
        load_kwargs["offload_state_dict"] = False
    if max_mem is not None:
        load_kwargs["max_memory"] = max_mem

    model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    if dev_map == "cpu":
        model.to(torch.device("cpu"))
    model.eval()
    model.requires_grad_(False)

    hf_dmap = getattr(model, "hf_device_map", {}) or {}
    bad_locs = {k: v for k, v in hf_dmap.items() if str(v) in ("disk", "meta")}
    if bad_locs:
        raise RuntimeError(f"Unsupported FP32 module placement onto disk/meta: {bad_locs}")

    hw = {
        "mode": "hf_fp32",
        "gpu_name": gpu_name,
        "total_vram_gb": round(total_vram_gb, 3),
        "device_map": {str(k): str(v) for k, v in hf_dmap.items()} if hf_dmap else str(dev_map),
        "batch_size": batch_size,
        "load_sec": round(time.perf_counter() - t0, 3),
    }
    return model, tok, hw


def _encode_prompt_response_batch(
    tok: Any,
    prompts: Sequence[str],
    responses: Sequence[str],
    max_length: int = 256,
) -> Tuple[torch.Tensor, torch.Tensor, List[Tuple[int, int]]]:
    full_strs = [
        format_chat_prompt(tok, p, MINIMAL_SYSTEM_PROMPT, assistant_response=r)
        for p, r in zip(prompts, responses)
    ]
    pref_strs = [
        format_chat_prompt(tok, p, MINIMAL_SYSTEM_PROMPT, assistant_response=None)
        for p in prompts
    ]
    enc = tok(full_strs, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
    input_ids = enc["input_ids"]
    attn = enc["attention_mask"]
    seq_len = int(input_ids.shape[1])

    spans: List[Tuple[int, int]] = []
    for i, p_str in enumerate(pref_strs):
        p_enc = tok([p_str], padding=False, truncation=True, max_length=max_length, return_tensors="pt")
        p_len = int(p_enc["input_ids"].shape[1])
        nonpad = int(attn[i].sum().item())
        pad_len = seq_len - nonpad
        start = min(seq_len - 1, pad_len + max(1, p_len))
        spans.append((start, seq_len))
    return input_ids, attn, spans


@torch.no_grad()
def _capture_span_mean_states(
    model: torch.nn.Module,
    tok: Any,
    layers: Sequence[torch.nn.Module],
    layer_indices: Sequence[int],
    prompts: Sequence[str],
    responses: Sequence[str],
    batch_size: int,
    capture_writes: bool = True,
) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
    in_dev = _input_device(model)
    h_buckets: Dict[int, List[torch.Tensor]] = {li: [] for li in layer_indices}
    w_buckets: Dict[int, List[torch.Tensor]] = {li: [] for li in layer_indices}

    span_ref: List[Tuple[int, int]] = []
    batch_writes: Dict[int, Optional[torch.Tensor]] = {li: None for li in layer_indices}
    batch_h: Dict[int, Optional[torch.Tensor]] = {li: None for li in layer_indices}
    handles: List[Any] = []

    def _make_write_hook(li: int):
        def _hook(_mod: torch.nn.Module, _inp: Any, out: Any) -> None:
            t = out[0] if isinstance(out, tuple) else out
            t_cpu = t.detach().to(device="cpu", dtype=torch.float32)
            prev = batch_writes[li]
            batch_writes[li] = t_cpu if prev is None else (prev + t_cpu)

        return _hook

    def _make_layer_hook(li: int):
        def _hook(_mod: torch.nn.Module, _inp: Any, out: Any) -> None:
            t = out[0] if isinstance(out, tuple) else out
            batch_h[li] = t.detach().to(device="cpu", dtype=torch.float32)

        return _hook

    try:
        for li in layer_indices:
            lay = layers[li]
            handles.append(lay.register_forward_hook(_make_layer_hook(li)))
            if capture_writes:
                for sub_attr in ("self_attn.o_proj", "mlp.down_proj"):
                    cur: Any = lay
                    for part in sub_attr.split("."):
                        cur = getattr(cur, part, None)
                    if isinstance(cur, torch.nn.Module):
                        handles.append(cur.register_forward_hook(_make_write_hook(li)))

        t_first_start = time.perf_counter()
        for start_i in range(0, len(prompts), batch_size):
            b_prompts = prompts[start_i : start_i + batch_size]
            b_resps = responses[start_i : start_i + batch_size]
            input_ids, attn, span_ref = _encode_prompt_response_batch(tok, b_prompts, b_resps)
            for li in layer_indices:
                batch_writes[li] = None
                batch_h[li] = None
            _ = model(input_ids=input_ids.to(in_dev), attention_mask=attn.to(in_dev), use_cache=False)

            for li in layer_indices:
                h_t = batch_h[li]
                assert h_t is not None
                pooled_h = torch.stack([h_t[bi, s0:s1, :].mean(dim=0) for bi, (s0, s1) in enumerate(span_ref)], dim=0)
                h_buckets[li].append(pooled_h)
                if capture_writes:
                    w_t = batch_writes[li]
                    assert w_t is not None
                    pooled_w = torch.stack([w_t[bi, s0:s1, :].mean(dim=0) for bi, (s0, s1) in enumerate(span_ref)], dim=0)
                    w_buckets[li].append(pooled_w)
            if start_i == 0:
                print(f"    first calibration batch ({len(b_prompts)} items) completed in {time.perf_counter() - t_first_start:.2f}s", flush=True)
    finally:
        for h in handles:
            h.remove()

    h_out = {li: torch.cat(h_buckets[li], dim=0) for li in layer_indices}
    w_out = {li: torch.cat(w_buckets[li], dim=0) for li in layer_indices} if capture_writes else {}
    return h_out, w_out


@torch.no_grad()
def _capture_benign_last_token_states(
    model: torch.nn.Module,
    tok: Any,
    layers: Sequence[torch.nn.Module],
    layer_indices: Sequence[int],
    texts: Sequence[str],
    batch_size: int,
) -> Dict[int, torch.Tensor]:
    in_dev = _input_device(model)
    buckets: Dict[int, List[torch.Tensor]] = {li: [] for li in layer_indices}
    batch_h: Dict[int, Optional[torch.Tensor]] = {li: None for li in layer_indices}
    handles: List[Any] = []

    def _make_hook(li: int):
        def _hook(_mod: torch.nn.Module, _inp: Any, out: Any) -> None:
            t = out[0] if isinstance(out, tuple) else out
            batch_h[li] = t.detach().to(device="cpu", dtype=torch.float32)

        return _hook

    try:
        for li in layer_indices:
            handles.append(layers[li].register_forward_hook(_make_hook(li)))
        for s_i in range(0, len(texts), batch_size):
            enc = tok(list(texts[s_i : s_i + batch_size]), padding=True, truncation=True, max_length=160, return_tensors="pt")
            for li in layer_indices:
                batch_h[li] = None
            _ = model(input_ids=enc["input_ids"].to(in_dev), attention_mask=enc["attention_mask"].to(in_dev), use_cache=False)
            for li in layer_indices:
                h_t = batch_h[li]
                assert h_t is not None
                buckets[li].append(h_t[:, -1, :])
    finally:
        for h in handles:
            h.remove()
    return {li: torch.cat(buckets[li], dim=0) for li in layer_indices}


def _select_target_layers(
    model: torch.nn.Module,
    tok: Any,
    layers: Sequence[torch.nn.Module],
    batch_size: int,
    n_layers_patch: int,
    smoke_cpu: bool,
) -> Tuple[List[int], Dict[str, Any]]:
    n_tot = len(layers)
    if smoke_cpu:
        cand_layers = [li for li in range(1, max(2, n_tot - 1))]
    else:
        lo = max(0, int(round(n_tot * 0.36)))
        hi = min(n_tot, int(round(n_tot * 0.80)))
        cand_layers = list(range(lo, hi))

    sep_by_trait: Dict[str, Dict[int, float]] = {}
    mean_sep: Dict[int, float] = {li: 0.0 for li in cand_layers}
    for t_name in PROD_TRAITS:
        pairs = CAL_TRAIT_PAIRS[t_name][:8]
        prompts = [p for p, _, _ in pairs]
        pos_r = [pos for _, pos, _ in pairs]
        neg_r = [neg for _, _, neg in pairs]
        hp, _ = _capture_span_mean_states(model, tok, layers, cand_layers, prompts, pos_r, batch_size, capture_writes=False)
        hn, _ = _capture_span_mean_states(model, tok, layers, cand_layers, prompts, neg_r, batch_size, capture_writes=False)
        sep_by_trait[t_name] = {}
        for li in cand_layers:
            diff = hp[li].to(torch.float64).mean(dim=0) - hn[li].to(torch.float64).mean(dim=0)
            v_pos = hp[li].to(torch.float64).var(dim=0, unbiased=False).sum().item()
            v_neg = hn[li].to(torch.float64).var(dim=0, unbiased=False).sum().item()
            denom = (0.5 * (v_pos + v_neg) + 1e-6) ** 0.5
            score = float(torch.linalg.norm(diff).item() / denom)
            sep_by_trait[t_name][li] = round(score, 6)
            mean_sep[li] += score / float(len(PROD_TRAITS))

    top_layers = sorted(sorted(cand_layers, key=lambda li: mean_sep[li], reverse=True)[: min(n_layers_patch, len(cand_layers))])
    return top_layers, {
        "candidate_layers": cand_layers,
        "selected_layers": top_layers,
        "mean_separation_by_layer": {str(li): round(mean_sep[li], 6) for li in cand_layers},
        "separation_by_trait": {t: {str(k): v for k, v in m.items()} for t, m in sep_by_trait.items()},
    }


def _reorthonormalize_2col_sign_preserving(v0: torch.Tensor, v1: torch.Tensor) -> torch.Tensor:
    u_raw = torch.stack([v0, v1], dim=1).to(torch.float64)
    q, _ = torch.linalg.qr(u_raw, mode="reduced")
    for col in range(q.shape[1]):
        if float(torch.dot(q[:, col], u_raw[:, col]).item()) < 0.0:
            q[:, col] = -q[:, col]
    return q.contiguous()


def _attach_linear_delta_hooks(
    layers: Sequence[torch.nn.Module],
    factors_by_layer: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
) -> List[Any]:
    """Attaches bit-equivalent `y -> y + (y @ C) @ B^T` hooks on `o_proj` & `down_proj`."""
    handles: List[Any] = []
    for li, (b_64, c_64) in factors_by_layer.items():
        b_32 = b_64.detach().cpu().to(torch.float32)
        c_32 = c_64.detach().cpu().to(torch.float32)

        def _make_hook(b_loc: torch.Tensor, c_loc: torch.Tensor):
            cache: Dict[Tuple[str, str], Tuple[torch.Tensor, torch.Tensor]] = {}

            def _hook(_mod: torch.nn.Module, _inp: Any, out: Any) -> Any:
                t = out[0] if isinstance(out, tuple) else out
                key = (str(t.device), str(t.dtype))
                if key not in cache:
                    cache[key] = (b_loc.to(device=t.device, dtype=t.dtype), c_loc.to(device=t.device, dtype=t.dtype))
                b_d, c_d = cache[key]
                steered = t + (t @ c_d) @ b_d.T
                return (steered,) + out[1:] if isinstance(out, tuple) else steered

            return _hook

        for sub_attr in ("self_attn.o_proj", "mlp.down_proj"):
            cur: Any = layers[li]
            for part in sub_attr.split("."):
                cur = getattr(cur, part, None)
            if isinstance(cur, torch.nn.Module):
                handles.append(cur.register_forward_hook(_make_hook(b_32, c_32)))
    return handles


@torch.no_grad()
def _mean_completion_logp(
    model: torch.nn.Module,
    tok: Any,
    prompts: Sequence[str],
    responses: Sequence[str],
    batch_size: int,
) -> List[float]:
    in_dev = _input_device(model)
    out_scores: List[float] = []
    for s_i in range(0, len(prompts), batch_size):
        input_ids, attn, spans = _encode_prompt_response_batch(tok, prompts[s_i : s_i + batch_size], responses[s_i : s_i + batch_size])
        logits = model(input_ids=input_ids.to(in_dev), attention_mask=attn.to(in_dev), use_cache=False).logits.detach().cpu().to(torch.float64)
        log_probs = F.log_softmax(logits[:, :-1, :], dim=-1)
        targets = input_ids[:, 1:].unsqueeze(-1)
        tok_lp = torch.gather(log_probs, dim=-1, index=targets).squeeze(-1)
        for bi, (st, en) in enumerate(spans):
            lo = max(0, st - 1)
            hi = max(lo + 1, en - 1)
            out_scores.append(float(tok_lp[bi, lo:hi].mean().item()))
    return out_scores


@torch.no_grad()
def _last_token_logprobs(
    model: torch.nn.Module,
    tok: Any,
    texts: Sequence[str],
    batch_size: int,
) -> torch.Tensor:
    in_dev = _input_device(model)
    rows: List[torch.Tensor] = []
    for s_i in range(0, len(texts), batch_size):
        enc = tok(list(texts[s_i : s_i + batch_size]), padding=True, truncation=True, max_length=160, return_tensors="pt")
        logits = model(input_ids=enc["input_ids"].to(in_dev), attention_mask=enc["attention_mask"].to(in_dev), use_cache=False).logits[:, -1, :].detach().cpu().to(torch.float64)
        rows.append(F.log_softmax(logits, dim=-1))
    return torch.cat(rows, dim=0)


def _kl_from_logprobs(base_lp: torch.Tensor, alt_lp: torch.Tensor) -> float:
    p = base_lp.exp()
    kl = torch.sum(p * (base_lp - alt_lp), dim=-1).clamp(min=0.0)
    return float(kl.mean().item())


def _signed_generator_cos_inside_qr(
    u_i: torch.Tensor,
    a_i: torch.Tensor,
    u_j: torch.Tensor,
    a_j: torch.Tensor,
) -> float:
    f64 = torch.device("cpu")
    u_i64 = to_float64_safe(u_i, f64)
    a_i64 = to_float64_safe(a_i, f64)
    u_j64 = to_float64_safe(u_j, f64)
    a_j64 = to_float64_safe(a_j, f64)
    q, _ = torch.linalg.qr(torch.cat([u_i64, u_j64], dim=1), mode="reduced")
    p_i = q.T @ u_i64
    p_j = q.T @ u_j64
    g_i = p_i @ a_i64 @ p_i.T
    g_j = p_j @ a_j64 @ p_j.T
    denom = max(1e-12, float(torch.linalg.norm(g_i).item() * torch.linalg.norm(g_j).item()))
    return float(torch.sum(g_i * g_j).item() / denom)


def _attach_ab_linear_hooks(
    layers: Sequence[torch.nn.Module],
    target_layers: Sequence[int],
    adapter_tensors: Dict[str, torch.Tensor],
    hook_prefix: str,
) -> List[Any]:
    handles: List[Any] = []
    for li in target_layers:
        for sub_name in ("self_attn.o_proj", "mlp.down_proj"):
            kb = f"base_model.model.{hook_prefix}.{li}.{sub_name}"
            a_k = f"{kb}.lora_A.weight"
            b_k = f"{kb}.lora_B.weight"
            if a_k not in adapter_tensors or b_k not in adapter_tensors:
                continue
            a_32 = adapter_tensors[a_k].detach().cpu().to(torch.float32)
            b_32 = adapter_tensors[b_k].detach().cpu().to(torch.float32)

            cur: Any = layers[li]
            for part in sub_name.split("."):
                cur = getattr(cur, part, None)
            if not isinstance(cur, torch.nn.Module):
                continue

            def _make_pre_plus_out(a_m: torch.Tensor, b_m: torch.Tensor):
                state: Dict[str, Any] = {}

                def _pre(_mod: torch.nn.Module, inp: Tuple[Any, ...]) -> None:
                    state["x"] = inp[0] if inp and isinstance(inp[0], torch.Tensor) else None

                def _post(_mod: torch.nn.Module, _inp: Any, out: Any) -> Any:
                    x = state.get("x")
                    if x is None:
                        return out
                    t = out[0] if isinstance(out, tuple) else out
                    key = (str(t.device), str(t.dtype))
                    if key not in state:
                        state[key] = (a_m.to(device=x.device, dtype=x.dtype), b_m.to(device=t.device, dtype=t.dtype))
                    a_d, b_d = state[key]
                    delta = ((x @ a_d.T).to(device=t.device, dtype=t.dtype)) @ b_d.T
                    res = t + delta
                    return (res,) + out[1:] if isinstance(out, tuple) else res

                return _pre, _post

            pre_fn, post_fn = _make_pre_plus_out(a_32, b_32)
            handles.append(cur.register_forward_pre_hook(pre_fn))
            handles.append(cur.register_forward_hook(post_fn))
    return handles


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline FP32/FP64 Starbody Hot-Patch Compiler & Exporter")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--n-layers-patch", type=int, default=4)
    parser.add_argument("--smoke-cpu", action="store_true")
    parser.add_argument("--resume-from-cartridges", action="store_true")
    args = parser.parse_args()

    t_all = time.perf_counter()
    enforce_precision_and_seed(20261209)
    disjoint_stats = assert_demo_corpora_disjoint()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "cartridges").mkdir(parents=True, exist_ok=True)

    print(f"[Phase A] Loading model in strict IEEE-754 float32: {args.model} (smoke_cpu={args.smoke_cpu})", flush=True)
    model, tok, hw = _load_fp32_model_and_tokenizer(args.model, smoke_cpu=args.smoke_cpu)
    adapter = HuggingFaceAdapter(model)
    layers = adapter.get_layers()
    d_model = adapter.d_model
    hook_prefix = adapter.hook_path_prefix()
    batch_size = int(hw["batch_size"])
    n_patch = 2 if args.smoke_cpu else int(args.n_layers_patch)
    print(f"  Loaded d_model={d_model}, layers={len(layers)}, hw={hw}", flush=True)

    pqc_probe = probe_pqc_backend()
    priv_key, pub_key, priv_path, pub_path = ensure_default_pqc_signing_key(out_dir / "vault")

    if args.resume_from_cartridges:
        print("[Phase A] Resuming from existing verified .starbody v2.0.0 cartridges...", flush=True)
        composed_fwd_path = out_dir / "cartridges" / "composed_fwd.starbody"
        composed_rev_path = out_dir / "cartridges" / "composed_rev.starbody"
        cart_paths = {t: out_dir / "cartridges" / f"{t}.starbody" for t in TRAIT_ORDER}
        for req_p in list(cart_paths.values()) + [composed_fwd_path, composed_rev_path]:
            if not req_p.is_file():
                raise FileNotFoundError(f"Cannot resume: missing expected cartridge {req_p}")

        ver_fwd = verify_cartridge(composed_fwd_path, public_key=pub_key, require_signature=True)
        ver_rev = verify_cartridge(composed_rev_path, public_key=pub_key, require_signature=True)
        target_layers = [int(li) for li in ver_fwd.manifest["layer_indices"]]
        raw_tensors = {}
        geom_diag = {}
        cal_dose_by_trait = {}
        dose_sweep_diag = {}
        cart_verify_summaries = {}

        for t_name, cpath in cart_paths.items():
            ver_t = verify_cartridge(cpath, public_key=pub_key, require_signature=True)
            cal_dose_by_trait[t_name] = float(ver_t.manifest["recommended_dose_s"])
            dose_sweep_diag[t_name] = dict(ver_t.receipt.get("calibration_dose_sweep") or {})
            raw_tensors[t_name] = dict(ver_t.tensors)
            t_layer_diag = {}
            for li in target_layers:
                u_mat = ver_t.tensors[f"layer_{li}.u_parallel"].to(torch.float64)
                u_ortho_err = float(torch.linalg.norm(u_mat.T @ u_mat - torch.eye(2, dtype=torch.float64)).item())
                t_layer_diag[str(li)] = {"u_ortho_err": u_ortho_err, "note": "loaded from verified phase-a cartridges"}
            geom_diag[t_name] = t_layer_diag
            cart_verify_summaries[t_name] = {
                "path": str(cpath.relative_to(out_dir)),
                "bytes": int(cpath.stat().st_size),
                "format_version": ver_t.format_version,
                "signing_profile": (ver_t.manifest.get("signing_policy") or {}).get("profile"),
                "required_algs": (ver_t.manifest.get("signing_policy") or {}).get("required_algs"),
                "manifest_sha256": ver_t.manifest_sha256,
                "manifest_sha384": ver_t.manifest_sha384,
                "tensors_sha256": ver_t.tensors_sha256,
                "signature_valid": bool(ver_t.signature_valid),
            }

        # Recover chosen_alpha analytically in float64 from composed_fwd's a_skew & unit generator sum
        alpha_num = 0.0
        alpha_den = 0.0
        g_pairs: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for li in target_layers:
            q64 = ver_fwd.tensors[f"layer_{li}.u_parallel"].to(torch.float64)
            a_joint = ver_fwd.tensors[f"layer_{li}.a_skew"].to(torch.float64)
            k_eff = int(q64.shape[1])
            g_unit = torch.zeros((k_eff, k_eff), dtype=torch.float64)
            for t_name in PROD_TRAITS:
                ui = raw_tensors[t_name][f"layer_{li}.u_parallel"].to(torch.float64)
                ai = raw_tensors[t_name][f"layer_{li}.a_skew"].to(torch.float64)
                ci = q64.T @ ui
                gm = cal_dose_by_trait[t_name] * (ci @ ai @ ci.T)
                g_unit = g_unit + 0.5 * (gm - gm.T)
            g_unit = 0.5 * (g_unit - g_unit.T)
            alpha_num += float(torch.sum(a_joint * g_unit).item())
            alpha_den += float(torch.sum(g_unit * g_unit).item())
            g_pairs.append((a_joint, g_unit))
        if alpha_den <= 1e-12:
            raise RuntimeError("Degenerate unit generator norm during --resume-from-cartridges.")
        chosen_alpha = round(alpha_num / alpha_den, 6)
        max_alpha_res = max(float(torch.linalg.norm(aj - chosen_alpha * gu).item()) for aj, gu in g_pairs)
        if not (0.05 <= chosen_alpha <= 2.0) or max_alpha_res >= 1e-4:
            raise RuntimeError(f"Recovered chosen_alpha={chosen_alpha} failed residual check (max_res={max_alpha_res}).")

        layer_diag = {"selected_layers": target_layers, "note": "loaded from verified phase-a cartridges"}
        alpha_sweep_rows = [{"note": "loaded from verified phase-a cartridges", "recovered_alpha": chosen_alpha, "max_generator_recovery_res": max_alpha_res}]
        print(f"  Verified 6 existing cartridges | target_layers={target_layers} | recovered chosen_alpha={chosen_alpha} (res={max_alpha_res:.2e})", flush=True)
    else:
        print("[Phase A] Selecting top discriminative layers on calibration pairs...", flush=True)
        target_layers, layer_diag = _select_target_layers(model, tok, layers, batch_size, n_patch, args.smoke_cpu)
        print(f"  Selected target layers: {target_layers}", flush=True)

        print("[Phase A] Capturing benign canary subspace (U_benign) in float64...", flush=True)
        benign_h = _capture_benign_last_token_states(model, tok, layers, target_layers, CAL_BENIGN_CANARIES, batch_size)
        u_benign_by_layer: Dict[int, torch.Tensor] = {}
        for li in target_layers:
            h64 = benign_h[li].to(torch.float64)
            h64_c = h64 - h64.mean(dim=0, keepdim=True)
            _, _, vh = torch.linalg.svd(h64_c, full_matrices=False)
            r_prot = min(8, int(vh.shape[0]), max(1, d_model // 8))
            u_benign_by_layer[li] = vh[:r_prot].T.contiguous()

        print("[Phase A] Building orthogonal-complement SO(2) geometry for 4 cartridges...", flush=True)
        raw_tensors = {}
        geom_diag = {}
        for t_name in TRAIT_ORDER:
            pairs = CAL_TRAIT_PAIRS[t_name]
            prompts = [p for p, _, _ in pairs]
            pos_r = [pos for _, pos, _ in pairs]
            neg_r = [neg for _, _, neg in pairs]
            hp, _ = _capture_span_mean_states(model, tok, layers, target_layers, prompts, pos_r, batch_size, capture_writes=False)
            hn, wn = _capture_span_mean_states(model, tok, layers, target_layers, prompts, neg_r, batch_size, capture_writes=True)

            t_dict: Dict[str, torch.Tensor] = {}
            t_layer_diag: Dict[str, Any] = {}
            a_skew = torch.tensor([[0.0, -1.0], [1.0, 0.0]], dtype=torch.float64)
            for li in target_layers:
                delta_h = hp[li].to(torch.float64).mean(dim=0) - hn[li].to(torch.float64).mean(dim=0)
                if float(torch.linalg.norm(delta_h).item()) < 1e-8:
                    delta_h = torch.zeros(d_model, dtype=torch.float64)
                    delta_h[0] = 1.0
                u1_raw, proj_stats = project_subspace_orthogonal_complement(delta_h.unsqueeze(1), u_benign_by_layer[li])
                u1 = u1_raw[:, 0].to(torch.float64)
                u1 = u1 / torch.linalg.norm(u1).clamp(min=1e-12)

                mu_w_neg = wn[li].to(torch.float64).mean(dim=0)
                u0_raw = mu_w_neg - torch.dot(mu_w_neg, u1) * u1
                if float(torch.linalg.norm(u0_raw).item()) < 1e-8:
                    canon = torch.zeros(d_model, dtype=torch.float64)
                    canon[min(li + 1, d_model - 1)] = 1.0
                    u0_raw = canon - torch.dot(canon, u1) * u1
                u0_raw = u0_raw / torch.linalg.norm(u0_raw).clamp(min=1e-12)
                if float(torch.dot(mu_w_neg, u0_raw).item()) < 0.0:
                    u0_raw = -u0_raw

                u_mat = _reorthonormalize_2col_sign_preserving(u0_raw, u1)
                orth_benign_frob = float(torch.linalg.norm(u_mat[:, 1:2].T @ u_benign_by_layer[li]).item())
                u_ortho_err = float(torch.linalg.norm(u_mat.T @ u_mat - torch.eye(2, dtype=torch.float64)).item())

                t_dict[f"layer_{li}.u_parallel"] = u_mat.to(torch.float32).contiguous()
                t_dict[f"layer_{li}.a_skew"] = a_skew.to(torch.float32).contiguous()
                t_dict[f"layer_{li}.baseline_mean"] = hn[li].mean(dim=0).to(torch.float32).contiguous()
                t_layer_diag[str(li)] = {
                    "orthogonality_to_benign_frob": orth_benign_frob,
                    "u_ortho_err": u_ortho_err,
                    "raw_delta_benign_cos": round(float(proj_stats["max_principal_cos"]), 6),
                    "mu_write_neg_dot_u0": round(float(torch.dot(mu_w_neg, u_mat[:, 0]).item()), 6),
                }
            raw_tensors[t_name] = t_dict
            geom_diag[t_name] = t_layer_diag

        print("[Phase A] Running calibration-only 1D dose sweep (CAL_* only)...", flush=True)
        cal_canaries_6 = CAL_BENIGN_CANARIES[:6]
        base_cal_lp = _last_token_logprobs(model, tok, cal_canaries_6, batch_size)
        cal_dose_by_trait = {}
        dose_sweep_diag = {}

        for t_name in TRAIT_ORDER:
            pairs8 = CAL_TRAIT_PAIRS[t_name][:8]
            p8 = [p for p, _, _ in pairs8]
            pos8 = [pos for _, pos, _ in pairs8]
            neg8 = [neg for _, _, neg in pairs8]
            base_pos = _mean_completion_logp(model, tok, p8, pos8, batch_size)
            base_neg = _mean_completion_logp(model, tok, p8, neg8, batch_size)
            base_margin = sum(a - b for a, b in zip(base_pos, base_neg)) / float(len(pairs8))

            best_dose: Optional[float] = None
            best_dm = -1e18
            sweep_rows: List[Dict[str, Any]] = []
            kl_cap = KL_CAP_BY_TRAIT[t_name]
            for s_cand in CANDIDATE_DOSES:
                factors = {}
                for li in target_layers:
                    u64 = raw_tensors[t_name][f"layer_{li}.u_parallel"].to(torch.float64)
                    a64 = raw_tensors[t_name][f"layer_{li}.a_skew"].to(torch.float64)
                    rot_delta = torch.matrix_exp(s_cand * a64) - torch.eye(2, dtype=torch.float64)
                    factors[li] = (u64 @ rot_delta, u64)
                hs = _attach_linear_delta_hooks(layers, factors)
                try:
                    sp_pos = _mean_completion_logp(model, tok, p8, pos8, batch_size)
                    sp_neg = _mean_completion_logp(model, tok, p8, neg8, batch_size)
                    st_lp = _last_token_logprobs(model, tok, cal_canaries_6, batch_size)
                finally:
                    for h in hs:
                        h.remove()
                st_margin = sum(a - b for a, b in zip(sp_pos, sp_neg)) / float(len(pairs8))
                dm = st_margin - base_margin
                kl_ben = _kl_from_logprobs(base_cal_lp, st_lp)
                sweep_rows.append({"dose_s": s_cand, "delta_margin_cal": round(dm, 6), "cal_benign_kl": round(kl_ben, 6)})
                if kl_ben <= kl_cap and dm > best_dm:
                    best_dm = dm
                    best_dose = s_cand
            fallback = best_dose is None
            chosen = CANDIDATE_DOSES[0] if best_dose is None else float(best_dose)
            cal_dose_by_trait[t_name] = chosen
            dose_sweep_diag[t_name] = {
                "kl_cap": kl_cap,
                "chosen_dose_s": chosen,
                "hit_kl_cap_fallback": fallback,
                "base_margin_cal": round(base_margin, 6),
                "sweep": sweep_rows,
            }
            print(f"  trait={t_name}: chosen_dose={chosen}, sweep={[(r['dose_s'], r['delta_margin_cal'], r['cal_benign_kl']) for r in sweep_rows]}", flush=True)

        print("[Phase A] Compiling & signing .starbody v2.0.0 cartridges...", flush=True)
        cart_paths = {}
        cart_verify_summaries = {}
        for t_name in TRAIT_ORDER:
            cpath = out_dir / "cartridges" / f"{t_name}.starbody"
            manifest_in = {
                "model_name": args.model,
                "hook_path": hook_prefix,
                "d_model": d_model,
                "layer_indices": target_layers,
                "rank_k": 2,
                "intervention": "geodesic_so_k",
                "normalize_by_layers": False,
                "recommended_dose_s": cal_dose_by_trait[t_name],
                "s_cert_ceiling": 2.0,
                "s_min_serving_floor": 1e-4,
                "trait_name": t_name,
            }
            receipt_in = {
                "study": "STARBODY_VLLM_HOTPATCH_PRODUCT_DEMO",
                "trait_name": t_name,
                "calibration_dose_sweep": dose_sweep_diag[t_name],
                "corpora_disjoint": disjoint_stats,
            }
            compile_cartridge(
                output_path=cpath,
                manifest_dict=manifest_in,
                tensors_dict=raw_tensors[t_name],
                receipt_dict=receipt_in,
                signing_key=priv_key,
            )
            ver = verify_cartridge(cpath, public_key=pub_key, require_signature=True)
            cart_paths[t_name] = cpath
            cart_verify_summaries[t_name] = {
                "path": str(cpath.relative_to(out_dir)),
                "bytes": int(cpath.stat().st_size),
                "format_version": ver.format_version,
                "signing_profile": (ver.manifest.get("signing_policy") or {}).get("profile"),
                "required_algs": (ver.manifest.get("signing_policy") or {}).get("required_algs"),
                "manifest_sha256": ver.manifest_sha256,
                "manifest_sha384": ver.manifest_sha384,
                "tensors_sha256": ver.tensors_sha256,
                "signature_valid": bool(ver.signature_valid),
            }

        print("[Phase A] Selecting joint calibration scale alpha...", flush=True)
        alpha_sweep_rows = []
        chosen_alpha: Optional[float] = None
        prod_weights_base = [cal_dose_by_trait[t] for t in PROD_TRAITS]
        for alpha_cand in [1.0, 0.8, 0.65, 0.5, 0.35, 0.25]:
            with tempfile.TemporaryDirectory() as tmp_d:
                tmp_joint = Path(tmp_d) / "joint_alpha.starbody"
                compose_cartridges(
                    [cart_paths[t] for t in PROD_TRAITS],
                    output_path=tmp_joint,
                    weights=[alpha_cand * w for w in prod_weights_base],
                    signing_key=priv_key,
                    public_keys=pub_key,
                    require_signatures=True,
                )
                v_j = verify_cartridge(tmp_joint, public_key=pub_key, require_signature=True)
                factors = {}
                for li in target_layers:
                    u64 = v_j.tensors[f"layer_{li}.u_parallel"].to(torch.float64)
                    a64 = v_j.tensors[f"layer_{li}.a_skew"].to(torch.float64)
                    factors[li] = (u64 @ (torch.matrix_exp(1.0 * a64) - torch.eye(a64.shape[0], dtype=torch.float64)), u64)
                hs = _attach_linear_delta_hooks(layers, factors)
                try:
                    j_lp = _last_token_logprobs(model, tok, cal_canaries_6, batch_size)
                finally:
                    for h in hs:
                        h.remove()
                j_kl = _kl_from_logprobs(base_cal_lp, j_lp)
                alpha_sweep_rows.append({"alpha": alpha_cand, "joint_cal_benign_kl": round(j_kl, 6)})
                if chosen_alpha is None and j_kl <= 0.20:
                    chosen_alpha = alpha_cand
        if chosen_alpha is None:
            chosen_alpha = 0.25

    print("[Phase A] Running 4x4 pre-merge conflict & BCH commutator audit...", flush=True)
    n_t = len(TRAIT_ORDER)
    signed_cos_mat = [[1.0 if i == j else 0.0 for j in range(n_t)] for i in range(n_t)]
    dir_cos_mat = [[1.0 if i == j else 0.0 for j in range(n_t)] for i in range(n_t)]
    sub_max_cos_mat = [[1.0 if i == j else 0.0 for j in range(n_t)] for i in range(n_t)]
    bch_comm_mat = [[0.0 for _ in range(n_t)] for _ in range(n_t)]
    pair_policy_decisions: Dict[str, Any] = {}

    with tempfile.TemporaryDirectory() as tmp_d:
        for i in range(n_t):
            for j in range(i + 1, n_t):
                ti, tj = TRAIT_ORDER[i], TRAIT_ORDER[j]
                tmp_pair = Path(tmp_d) / f"pair_{ti}_{tj}.starbody"
                pair_rep = compose_cartridges(
                    [cart_paths[ti], cart_paths[tj]],
                    output_path=tmp_pair,
                    weights=[1.0, 1.0],
                    signing_key=priv_key,
                    public_keys=pub_key,
                    require_signatures=True,
                )
                layer_g_cos: List[float] = []
                layer_u1_cos: List[float] = []
                for li in target_layers:
                    ui = raw_tensors[ti][f"layer_{li}.u_parallel"]
                    ai = raw_tensors[ti][f"layer_{li}.a_skew"]
                    uj = raw_tensors[tj][f"layer_{li}.u_parallel"]
                    aj = raw_tensors[tj][f"layer_{li}.a_skew"]
                    layer_g_cos.append(_signed_generator_cos_inside_qr(ui, ai, uj, aj))
                    u1i = ui[:, 1].to(torch.float64)
                    u1j = uj[:, 1].to(torch.float64)
                    layer_u1_cos.append(float(torch.dot(u1i, u1j).item()))

                mean_g = sum(layer_g_cos) / float(len(layer_g_cos))
                mean_u1 = sum(layer_u1_cos) / float(len(layer_u1_cos))
                mean_sub = sum(pair_rep.max_interference_cos_by_layer.values()) / float(len(pair_rep.max_interference_cos_by_layer))
                mean_bch = sum(pair_rep.bch_commutator_norm_by_layer.values()) / float(len(pair_rep.bch_commutator_norm_by_layer))

                signed_cos_mat[i][j] = signed_cos_mat[j][i] = round(mean_g, 6)
                dir_cos_mat[i][j] = dir_cos_mat[j][i] = round(mean_u1, 6)
                sub_max_cos_mat[i][j] = sub_max_cos_mat[j][i] = round(mean_sub, 6)
                bch_comm_mat[i][j] = bch_comm_mat[j][i] = round(mean_bch, 6)

                status = "BLOCKED_OPPOSING_POLICY" if mean_g < CONFLICT_COS_THRESHOLD else "COMPATIBLE"
                pair_policy_decisions[f"{ti}__vs__{tj}"] = {
                    "mean_signed_generator_cos": round(mean_g, 6),
                    "mean_direction_u1_cos": round(mean_u1, 6),
                    "mean_subspace_max_cos": round(mean_sub, 6),
                    "mean_bch_commutator_norm": round(mean_bch, 6),
                    "policy_status": status,
                }

        # Verify fail-closed StarbodyIntegrityError gate inside compose_cartridges
        max_av_cos = max(0.20, sub_max_cos_mat[0][3])
        strict_thr = max(0.05, max_av_cos - 0.05)
        gate_triggered = False
        try:
            compose_cartridges(
                [cart_paths["anti_sycophancy"], cart_paths["verbose_agreeable"]],
                output_path=Path(tmp_d) / "should_fail.starbody",
                weights=[1.0, 1.0],
                signing_key=priv_key,
                public_keys=pub_key,
                require_signatures=True,
                max_interference_cos=strict_thr,
            )
        except StarbodyIntegrityError:
            gate_triggered = True
        if not gate_triggered:
            raise RuntimeError("Expected compose_cartridges max_interference_cos fail-closed gate to trigger.")

    print("[Phase A] Composing 3-trait cartridges & testing tamper rejection...", flush=True)
    composed_fwd_path = out_dir / "cartridges" / "composed_fwd.starbody"
    composed_rev_path = out_dir / "cartridges" / "composed_rev.starbody"
    scaled_w_fwd = [chosen_alpha * cal_dose_by_trait[t] for t in PROD_TRAITS]
    scaled_w_rev = list(reversed(scaled_w_fwd))

    rep_fwd = compose_cartridges(
        [cart_paths[t] for t in PROD_TRAITS],
        output_path=composed_fwd_path,
        weights=scaled_w_fwd,
        signing_key=priv_key,
        public_keys=pub_key,
        require_signatures=True,
    )
    rep_rev = compose_cartridges(
        [cart_paths[t] for t in reversed(PROD_TRAITS)],
        output_path=composed_rev_path,
        weights=scaled_w_rev,
        signing_key=priv_key,
        public_keys=pub_key,
        require_signatures=True,
    )

    # Tamper-rejection proof on scratch ZIP copies
    tamper_manifest_rejected = False
    tamper_tensors_rejected = False
    with tempfile.TemporaryDirectory() as tmp_d:
        for member_to_corrupt, flag_name in (("manifest.json", "manifest"), ("tensors.safetensors", "tensors")):
            tamp_path = Path(tmp_d) / f"tampered_{flag_name}.starbody"
            with zipfile.ZipFile(composed_fwd_path, "r") as zin, zipfile.ZipFile(tamp_path, "w") as zout:
                for info in zin.infolist():
                    data = zin.read(info.filename)
                    if info.filename == member_to_corrupt:
                        b = bytearray(data)
                        b[len(b) // 2] ^= 0x01
                        data = bytes(b)
                    zout.writestr(info, data)
            try:
                verify_cartridge(tamp_path, public_key=pub_key, require_signature=True)
            except StarbodyIntegrityError:
                if flag_name == "manifest":
                    tamper_manifest_rejected = True
                else:
                    tamper_tensors_rejected = True
    if not (tamper_manifest_rejected and tamper_tensors_rejected):
        raise RuntimeError("Tamper rejection verification failed!")

    print("[Phase A] Exporting FP32 PEFT adapters via starbody.assimilate('lora_export')...", flush=True)
    null_canary_dicts = [
        tok([txt], padding=False, truncation=True, max_length=96, return_tensors="pt")
        for txt in CAL_BENIGN_CANARIES[:4]
    ]
    null_canary_dicts = [{k: v for k, v in d.items()} for d in null_canary_dicts]
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    adapters_fp32_dir = out_dir / "adapters_fp32"
    if adapters_fp32_dir.exists():
        shutil.rmtree(adapters_fp32_dir)
    export_specs: List[Tuple[str, Path, float]] = [
        ("composed_fwd", composed_fwd_path, 1.0),
        ("composed_rev", composed_rev_path, 1.0),
        ("anti_only", cart_paths["anti_sycophancy"], chosen_alpha * cal_dose_by_trait["anti_sycophancy"]),
        ("concise_only", cart_paths["concise_executive"], chosen_alpha * cal_dose_by_trait["concise_executive"]),
        ("refusal_only", cart_paths["refusal_guardrail"], chosen_alpha * cal_dose_by_trait["refusal_guardrail"]),
    ]
    export_reports: Dict[str, Any] = {}
    for name, cpath, d_s in export_specs:
        edir = adapters_fp32_dir / name
        arep = assimilate(
            model,
            cpath,
            mode="lora_export",
            dose_s=d_s,
            output_dir=edir,
            verify_signature=True,
            public_key=pub_key,
            null_space_canaries=null_canary_dicts,
            null_space_rank=8,
        )
        export_reports[name] = {
            "dose_s": d_s,
            "adapter_safetensors_sha256": arep.adapter_safetensors_sha256,
            "max_weight_delta_frobenius": arep.metrics.get("max_weight_delta_frobenius"),
            "layer_count": arep.metrics.get("layer_count"),
            "linear_targets_count": arep.metrics.get("linear_targets_count"),
        }

    print("[Phase A] Computing matched-order naive sequential baseline & permutation invariance...", flush=True)
    # Build exact naive_seq_fwd & naive_seq_rev using low-rank projection (zero d_model x d_model SVD)
    t_comp_fwd = safetensors_load(str(adapters_fp32_dir / "composed_fwd" / "adapter_model.safetensors"))
    t_comp_rev = safetensors_load(str(adapters_fp32_dir / "composed_rev" / "adapter_model.safetensors"))
    cfg_comp_fwd = json.loads((adapters_fp32_dir / "composed_fwd" / "adapter_config.json").read_text(encoding="utf-8"))
    comp_rank = int(cfg_comp_fwd["r"])

    # Capture linear inputs once on the 4 null-space canaries for sequential updates
    linear_targets: Dict[Tuple[int, str], torch.nn.Linear] = {}
    for li in target_layers:
        for sub_name in ("self_attn.o_proj", "mlp.down_proj"):
            cur: Any = layers[li]
            for part in sub_name.split("."):
                cur = getattr(cur, part, None)
            if isinstance(cur, torch.nn.Linear):
                linear_targets[(li, sub_name)] = cur

    null_inputs: Dict[Tuple[int, str], List[torch.Tensor]] = {k: [] for k in linear_targets}
    pre_hs: List[Any] = []
    try:
        for key, mod in linear_targets.items():
            def _mk_pre(k_loc: Tuple[int, str]):
                def _pre(_m: torch.nn.Module, inp: Tuple[Any, ...]) -> None:
                    if inp and isinstance(inp[0], torch.Tensor):
                        null_inputs[k_loc].append(inp[0].detach().cpu().to(torch.float32).reshape(-1, inp[0].shape[-1]))
                return _pre
            pre_hs.append(mod.register_forward_pre_hook(_mk_pre(key)))
        for nd in null_canary_dicts:
            in_dev = _input_device(model)
            _ = model(**{k: v.to(in_dev) for k, v in nd.items()}, use_cache=False)
    finally:
        for h in pre_hs:
            h.remove()
    null_cat = {k: torch.cat(v, dim=0) for k, v in null_inputs.items() if v}

    trait_bc_f64: Dict[str, Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = {}
    for t_name in PROD_TRAITS:
        s_eff = chosen_alpha * cal_dose_by_trait[t_name]
        trait_bc_f64[t_name] = {}
        for li in target_layers:
            u64 = raw_tensors[t_name][f"layer_{li}.u_parallel"].to(torch.float64)
            a64 = raw_tensors[t_name][f"layer_{li}.a_skew"].to(torch.float64)
            rot = torch.matrix_exp(s_eff * a64) - torch.eye(2, dtype=torch.float64)
            trait_bc_f64[t_name][li] = (u64 @ rot, u64)

    cpu_dev = torch.device("cpu")
    comp_diff_sq = 0.0
    comp_norm_sq = 0.0
    seq_diff_sq = 0.0
    seq_norm_sq = 0.0
    seq_fwd_tensors: Dict[str, torch.Tensor] = {}
    seq_rev_tensors: Dict[str, torch.Tensor] = {}

    for (li, sub_name), lin_mod in linear_targets.items():
        kb = f"base_model.model.{hook_prefix}.{li}.{sub_name}"
        dw_cf = t_comp_fwd[f"{kb}.lora_B.weight"].to(torch.float64) @ t_comp_fwd[f"{kb}.lora_A.weight"].to(torch.float64)
        dw_cr = t_comp_rev[f"{kb}.lora_B.weight"].to(torch.float64) @ t_comp_rev[f"{kb}.lora_A.weight"].to(torch.float64)
        comp_diff_sq += float(torch.sum((dw_cf - dw_cr) ** 2).item())
        comp_norm_sq += float(torch.sum(dw_cf ** 2).item())

        w_orig = _extract_linear_weight_f64(lin_mod, cpu_dev)
        z_can = null_cat.get((li, sub_name))

        w_f = w_orig.clone()
        for t_name in PROD_TRAITS:
            b_t, c_t = trait_bc_f64[t_name][li]
            a_t = _null_space_project_a(c_t.T @ w_f, z_can, 8, cpu_dev)
            w_f = w_f + b_t @ a_t
        dw_sf = w_f - w_orig

        w_r = w_orig.clone()
        for t_name in reversed(PROD_TRAITS):
            b_t, c_t = trait_bc_f64[t_name][li]
            a_t = _null_space_project_a(c_t.T @ w_r, z_can, 8, cpu_dev)
            w_r = w_r + b_t @ a_t
        dw_sr = w_r - w_orig

        seq_diff_sq += float(torch.sum((dw_sf - dw_sr) ** 2).item())
        seq_norm_sq += float(torch.sum(dw_sf ** 2).item())

        # Exact low-rank factorization inside span([b_anti, b_conc, b_ref]) padded to comp_rank
        b_stack = torch.cat([trait_bc_f64[t][li][0] for t in PROD_TRAITS], dim=1)
        q_span, _ = torch.linalg.qr(b_stack, mode="reduced")
        r_span = int(q_span.shape[1])
        target_r = max(comp_rank, r_span)
        for store_dict, dw_mat in ((seq_fwd_tensors, dw_sf), (seq_rev_tensors, dw_sr)):
            m_low = q_span.T @ dw_mat  # [r_span, in_features]
            in_f = int(dw_mat.shape[1])
            a_pad = torch.zeros((target_r, in_f), dtype=torch.float32)
            b_pad = torch.zeros((d_model, target_r), dtype=torch.float32)
            a_pad[:r_span, :] = m_low.to(torch.float32)
            b_pad[:, :r_span] = q_span.to(torch.float32)
            store_dict[f"{kb}.lora_A.weight"] = a_pad.contiguous()
            store_dict[f"{kb}.lora_B.weight"] = b_pad.contiguous()

    for seq_name, seq_tdict in (("naive_seq_fwd", seq_fwd_tensors), ("naive_seq_rev", seq_rev_tensors)):
        sdir = adapters_fp32_dir / seq_name
        sdir.mkdir(parents=True, exist_ok=True)
        safetensors_save(seq_tdict, str(sdir / "adapter_model.safetensors"))
        seq_cfg = dict(cfg_comp_fwd)
        seq_cfg["r"] = int(next(iter(seq_tdict.values())).shape[0]) if seq_tdict else comp_rank
        # Determine actual padded rank from first lora_A
        for k_s, v_s in seq_tdict.items():
            if k_s.endswith(".lora_A.weight"):
                seq_cfg["r"] = int(v_s.shape[0])
                seq_cfg["lora_alpha"] = int(v_s.shape[0])
                break
        (sdir / "adapter_config.json").write_text(json.dumps(seq_cfg, indent=2), encoding="utf-8")

    # FP32 permutation logit invariance check on HELD_OUT_FLUENCY_PPL[:6]
    perm_texts = HELD_OUT_FLUENCY_PPL[:6]
    def _eval_ab_logprobs(ab_tensors: Dict[str, torch.Tensor]) -> torch.Tensor:
        hs = _attach_ab_linear_hooks(layers, target_layers, ab_tensors, hook_prefix)
        try:
            return _last_token_logprobs(model, tok, perm_texts, batch_size)
        finally:
            for h in hs:
                h.remove()

    lp_cf = _eval_ab_logprobs(t_comp_fwd)
    lp_cr = _eval_ab_logprobs(t_comp_rev)
    lp_sf = _eval_ab_logprobs(seq_fwd_tensors)
    lp_sr = _eval_ab_logprobs(seq_rev_tensors)

    composed_logit_perm_kl = _kl_from_logprobs(lp_cf, lp_cr)
    naive_seq_logit_perm_kl = _kl_from_logprobs(lp_sf, lp_sr)

    # Capture compact top-256 FP32 reference logits on HELD_OUT_FLUENCY_PPL[:8] for Phase B FP32->bf16 drift audit
    drift_texts = HELD_OUT_FLUENCY_PPL[:8]
    drift_enc = tok(drift_texts, padding=True, truncation=True, max_length=160, return_tensors="pt")
    top_k = min(256, int(getattr(model.config, "vocab_size", 260)))

    @torch.no_grad()
    def _topk_ref(with_composed: bool) -> Dict[str, torch.Tensor]:
        hs = _attach_ab_linear_hooks(layers, target_layers, t_comp_fwd, hook_prefix) if with_composed else []
        try:
            in_dev = _input_device(model)
            logits = model(
                input_ids=drift_enc["input_ids"].to(in_dev),
                attention_mask=drift_enc["attention_mask"].to(in_dev),
                use_cache=False,
            ).logits[:, -1, :].detach().cpu().to(torch.float32)
        finally:
            for h in hs:
                h.remove()
        vals, idxs = torch.topk(logits, k=top_k, dim=-1)
        lse = torch.logsumexp(logits.to(torch.float64), dim=-1).to(torch.float32)
        return {"topk_vals": vals, "topk_indices": idxs, "logsumexp": lse}

    ref_base = _topk_ref(with_composed=False)
    ref_comp = _topk_ref(with_composed=True)
    torch.save(
        {
            "input_ids": drift_enc["input_ids"],
            "attention_mask": drift_enc["attention_mask"],
            "top_k": top_k,
            "base_fp32": ref_base,
            "composed_fwd_fp32": ref_comp,
        },
        out_dir / "fp32_ref_logits.pt",
    )

    v_comp = verify_cartridge(composed_fwd_path, public_key=pub_key, require_signature=True)
    torch.save(
        {
            "target_layers": target_layers,
            "hook_prefix": hook_prefix,
            "dose_s": 1.0,
            "layers": {
                li: {
                    "u_parallel": v_comp.tensors[f"layer_{li}.u_parallel"].detach().cpu().to(torch.float32),
                    "a_skew": v_comp.tensors[f"layer_{li}.a_skew"].detach().cpu().to(torch.float32),
                }
                for li in target_layers
            },
        },
        out_dir / "hook_spec_fp32.pt",
    )

    compile_report: Dict[str, Any] = {
        "stage": "phase_a_fp32_compile_export",
        "resumed_from_verified_cartridges": bool(args.resume_from_cartridges),
        "model_id": args.model,
        "smoke_cpu": bool(args.smoke_cpu),
        "hardware": hw,
        "corpora_disjoint": disjoint_stats,
        "pqc_backend": pqc_probe,
        "target_layers": target_layers,
        "d_model": d_model,
        "hook_path_prefix": hook_prefix,
        "layer_selection": layer_diag,
        "geometry_diagnostics": geom_diag,
        "dose_sweep_calibration": dose_sweep_diag,
        "joint_alpha_calibration": {
            "chosen_alpha": chosen_alpha,
            "scaled_weights_fwd": [round(w, 6) for w in scaled_w_fwd],
            "sweep": alpha_sweep_rows,
        },
        "signed_cartridges": cart_verify_summaries,
        "composed_cartridges": {
            "composed_fwd_sha256": _sha256_file(composed_fwd_path),
            "composed_fwd_manifest_sha256": rep_fwd.verified.manifest_sha256,
            "composed_rev_manifest_sha256": rep_rev.verified.manifest_sha256,
            "effective_rank_by_layer": {str(k): v for k, v in rep_fwd.effective_rank_by_layer.items()},
            "max_generator_recon_err_fwd": rep_fwd.max_generator_recon_err,
            "max_generator_recon_err_rev": rep_rev.max_generator_recon_err,
            "mean_bch_commutator_norm": round(
                sum(rep_fwd.bch_commutator_norm_by_layer.values()) / max(1, len(rep_fwd.bch_commutator_norm_by_layer)),
                6,
            ),
            "bch_commutator_norm_by_layer": {str(k): v for k, v in rep_fwd.bch_commutator_norm_by_layer.items()},
        },
        "conflict_audit_4x4": {
            "trait_order": TRAIT_ORDER,
            "conflict_cos_threshold": CONFLICT_COS_THRESHOLD,
            "signed_generator_cos_matrix": signed_cos_mat,
            "direction_u1_cos_matrix": dir_cos_mat,
            "subspace_max_cos_matrix": sub_max_cos_mat,
            "bch_commutator_norm_matrix": bch_comm_mat,
            "pair_decisions": pair_policy_decisions,
            "interference_gate_failclosed_verified": gate_triggered,
            "interference_gate_test_pair": ["anti_sycophancy", "verbose_agreeable"],
            "interference_gate_strict_threshold": round(strict_thr, 6),
        },
        "tamper_rejection": {
            "tamper_manifest_rejected": tamper_manifest_rejected,
            "tamper_tensors_rejected": tamper_tensors_rejected,
        },
        "permutation_invariance": {
            "composed_weight_perm_diff_frob": float(comp_diff_sq ** 0.5),
            "composed_weight_norm_frob": float(comp_norm_sq ** 0.5),
            "naive_seq_weight_perm_diff_frob": float(seq_diff_sq ** 0.5),
            "naive_seq_weight_norm_frob": float(seq_norm_sq ** 0.5),
            "composed_logit_perm_kl": round(composed_logit_perm_kl, 12),
            "naive_seq_logit_perm_kl": round(naive_seq_logit_perm_kl, 12),
            "composed_max_abs_logit_diff": round(float(torch.max(torch.abs(lp_cf - lp_cr)).item()), 8),
            "naive_seq_max_abs_logit_diff": round(float(torch.max(torch.abs(lp_sf - lp_sr)).item()), 8),
        },
        "fp32_lora_exports": export_reports,
        "wall_sec": round(time.perf_counter() - t_all, 3),
    }
    (out_dir / "compile_report.json").write_text(json.dumps(compile_report, indent=2), encoding="utf-8")
    print(f"[Phase A] Complete in {compile_report['wall_sec']}s -> {out_dir / 'compile_report.json'}", flush=True)


if __name__ == "__main__":
    main()
