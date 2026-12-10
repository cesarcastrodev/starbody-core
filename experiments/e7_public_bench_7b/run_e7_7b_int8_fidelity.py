"""
E7 Public-Benchmark 7B Fidelity Pilot (`cais/mmlu` + Third-Party 7B Medical PEFT LoRA).

Validates `wrap_peft_lora(..., quantize_int8=True)` and `unwrap_peft_lora(..., require_signature=True)`
end-to-end against a real third-party `Qwen/Qwen2.5-7B-Instruct` PEFT LoRA adapter (`float16` / `bfloat16`)
across 4 complete official `cais/mmlu` test subjects (`clinical_knowledge`, `medical_genetics`,
`astronomy`, `computer_security`).
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

from safetensors.torch import load_file as safetensors_load, save_file as safetensors_save
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.vllm_hotpatch_demo.demo_corpora import build_smoke_model_and_tokenizer  # noqa: E402
from smp_core import enforce_precision_and_seed  # noqa: E402
from starbody import (  # noqa: E402
    StarbodyIntegrityError,
    ensure_default_pqc_signing_key,
    probe_pqc_backend,
    unwrap_peft_lora,
    wrap_peft_lora,
)


DEFAULT_SUBJECTS = (
    "clinical_knowledge",
    "medical_genetics",
    "astronomy",
    "computer_security",
)


def _format_mmlu_prompt(subject: str, row: Mapping[str, Any]) -> str:
    pretty_subj = subject.replace("_", " ")
    choices = row["choices"]
    labels = ("A", "B", "C", "D")
    lines = [f"The following are multiple choice questions (with answers) about {pretty_subj}.", ""]
    lines.append(str(row["question"]).strip())
    for lbl, ch in zip(labels, choices):
        lines.append(f"{lbl}. {str(ch).strip()}")
    lines.append("Answer:")
    return "\n".join(lines)


def _encode_prompt_ids(tokenizer: Any, text: str, max_length: int, *, add_special_tokens: bool = True) -> List[int]:
    if hasattr(tokenizer, "encode"):
        try:
            ids = tokenizer.encode(text, add_special_tokens=add_special_tokens)
        except TypeError:
            ids = tokenizer.encode(text)
    elif hasattr(tokenizer, "encode_one"):
        raw = tokenizer.encode_one(text, max_length=max_length)
        if not add_special_tokens and len(raw) >= 2 and int(raw[0]) == int(getattr(tokenizer, "bos_token_id", 1)):
            ids = raw[1:]
        else:
            ids = raw
    else:
        raise TypeError("Tokenizer lacks both `encode` and `encode_one`.")
    if len(ids) > max_length:
        ids = ids[-max_length:]
    return [int(x) for x in ids]


def _resolve_choice_token_ids(tokenizer: Any) -> Tuple[List[int], str]:
    for cand_set, label in (
        ([" A", " B", " C", " D"], "leading_space"),
        (["A", "B", "C", "D"], "bare_letter"),
    ):
        ids: List[int] = []
        ok = True
        for text in cand_set:
            toks = _encode_prompt_ids(tokenizer, text, max_length=32, add_special_tokens=False)
            if len(toks) != 1:
                ok = False
                break
            ids.append(int(toks[0]))
        if ok and len(set(ids)) == 4:
            return ids, label
    raise RuntimeError("Could not resolve 4 distinct single-token choice IDs for A/B/C/D.")


@torch.no_grad()
def _evaluate_choice_logits(
    model: torch.nn.Module,
    tokenizer: Any,
    items: Sequence[Dict[str, Any]],
    choice_ids: Sequence[int],
    *,
    batch_size: int,
    max_length: int,
    device: torch.device,
) -> Dict[str, Any]:
    pad_id = int(getattr(tokenizer, "pad_token_id", None) or getattr(tokenizer, "eos_token_id", 0) or 0)
    choice_t = torch.tensor(list(choice_ids), dtype=torch.long, device=device)
    logits_all: List[torch.Tensor] = []
    preds_all: List[int] = []

    with torch.inference_mode():
        for start in range(0, len(items), max(1, int(batch_size))):
            chunk = items[start : start + max(1, int(batch_size))]
            encoded = [_encode_prompt_ids(tokenizer, row["prompt"], max_length=max_length) for row in chunk]
            width = max(len(seq) for seq in encoded)
            input_ids = torch.full((len(chunk), width), pad_id, dtype=torch.long, device=device)
            attn_mask = torch.zeros((len(chunk), width), dtype=torch.long, device=device)
            for row_idx, seq in enumerate(encoded):
                seq_len = len(seq)
                input_ids[row_idx, width - seq_len :] = torch.tensor(seq, dtype=torch.long, device=device)
                attn_mask[row_idx, width - seq_len :] = 1
            out = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
            logits = out.logits if hasattr(out, "logits") else out[0]
            c_logits = logits[:, -1, choice_t].detach().cpu().to(torch.float32)
            logits_all.append(c_logits)
            preds_all.extend(int(x) for x in torch.argmax(c_logits, dim=-1).tolist())

    cat_logits = torch.cat(logits_all, dim=0)
    by_subj: Dict[str, Dict[str, Any]] = {}
    correct_total = 0
    for idx, row in enumerate(items):
        subj = str(row["subject"])
        gold = int(row["answer"])
        pred = preds_all[idx]
        bucket = by_subj.setdefault(subj, {"correct": 0, "total": 0})
        bucket["total"] += 1
        if pred == gold:
            bucket["correct"] += 1
            correct_total += 1
    for bucket in by_subj.values():
        bucket["accuracy"] = round(bucket["correct"] / max(1, bucket["total"]), 4)

    return {
        "micro_accuracy": round(correct_total / max(1, len(items)), 4),
        "correct": correct_total,
        "total": len(items),
        "per_subject": by_subj,
        "preds": preds_all,
        "choice_logits": cat_logits,
    }


def _weight_reconstruction_stats(
    orig: Mapping[str, torch.Tensor],
    restored: Mapping[str, torch.Tensor],
) -> Dict[str, Any]:
    dtypes_match = True
    rel_errs: List[float] = []
    max_err = 0.0
    lora_b_total = 0
    lora_b_nonzero = 0
    for k, t0 in orig.items():
        if k not in restored:
            raise KeyError(f"Restored tensors missing '{k}'.")
        t1 = restored[k]
        if t1.dtype != t0.dtype:
            dtypes_match = False
        denom = float(torch.linalg.norm(t0.float()).item())
        if "lora_B" in k:
            lora_b_total += 1
            if denom > 1e-8:
                lora_b_nonzero += 1
        if denom > 1e-12:
            err = float(torch.linalg.norm(t1.float() - t0.float()).item()) / denom
            rel_errs.append(err)
            if err > max_err:
                max_err = err
    mean_err = sum(rel_errs) / max(1, len(rel_errs))
    return {
        "tensor_count": len(orig),
        "lora_b_nonzero": lora_b_nonzero,
        "lora_b_total": lora_b_total,
        "dtype_match_all": dtypes_match,
        "mean_rel_l2_err": round(mean_err, 6),
        "max_rel_l2_err": round(max_err, 6),
    }


@contextmanager
def _apply_smoke_lora(
    model: torch.nn.Module,
    adapter_dir: Path,
) -> Iterator[torch.nn.Module]:
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    r = max(1, int(cfg.get("r", 4)))
    alpha = float(cfg.get("lora_alpha", r))
    scaling = alpha / float(r)
    weights = safetensors_load(str(adapter_dir / "adapter_model.safetensors"), device="cpu")
    patched: List[Tuple[torch.nn.Linear, torch.Tensor]] = []
    with torch.no_grad():
        for li, layer in enumerate(model.model.layers):
            pref = f"base_model.model.model.layers.{li}.mlp.down_proj"
            ka = f"{pref}.lora_A.weight"
            kb = f"{pref}.lora_B.weight"
            if ka in weights and kb in weights:
                lin = layer.mlp.down_proj
                orig_w = lin.weight.detach().clone()
                dw = (weights[kb].to(torch.float32) @ weights[ka].to(torch.float32)) * scaling
                lin.weight.copy_((orig_w.to(torch.float32) + dw).to(device=lin.weight.device, dtype=lin.weight.dtype))
                patched.append((lin, orig_w))
    try:
        yield model
    finally:
        with torch.no_grad():
            for lin, orig_w in patched:
                lin.weight.copy_(orig_w)


def _create_smoke_fixture(work: Path) -> Tuple[torch.nn.Module, Any, Path, List[Dict[str, Any]]]:
    model, tok = build_smoke_model_and_tokenizer()
    model.eval()
    src_dir = work / "smoke_peft_src"
    src_dir.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator(device="cpu").manual_seed(77)
    tensors: Dict[str, torch.Tensor] = {}
    for li in range(2):
        tensors[f"base_model.model.model.layers.{li}.mlp.down_proj.lora_A.weight"] = (
            0.05 * torch.randn((4, 128), generator=gen, dtype=torch.float32)
        ).to(torch.float16)
        tensors[f"base_model.model.model.layers.{li}.mlp.down_proj.lora_B.weight"] = (
            0.05 * torch.randn((64, 4), generator=gen, dtype=torch.float32)
        ).to(torch.float16)
    safetensors_save(tensors, str(src_dir / "adapter_model.safetensors"))
    (src_dir / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "r": 4, "lora_alpha": 8, "target_modules": ["down_proj"]}, indent=2),
        encoding="utf-8",
    )
    items = [
        {
            "subject": "clinical_knowledge",
            "question": "Which organ produces insulin?",
            "choices": ["Kidney", "Pancreas", "Spleen", "Lung"],
            "answer": 1,
        },
        {
            "subject": "medical_genetics",
            "question": "Which nucleotide pairs with adenine in DNA?",
            "choices": ["Thymine", "Cytosine", "Guanine", "Uracil"],
            "answer": 0,
        },
        {
            "subject": "astronomy",
            "question": "Which planet has the most prominent ring system?",
            "choices": ["Mars", "Venus", "Saturn", "Mercury"],
            "answer": 2,
        },
        {
            "subject": "computer_security",
            "question": "Which hash digest width is SHA-384 in hex chars?",
            "choices": ["32", "48", "64", "96"],
            "answer": 3,
        },
    ]
    for row in items:
        row["prompt"] = _format_mmlu_prompt(row["subject"], row)
    return model, tok, src_dir, items


def _download_hf_adapter(
    primary_id: str,
    fallback_id: Optional[str],
    cache_dir: Path,
) -> Tuple[str, Optional[str], Path]:
    from huggingface_hub import HfApi, snapshot_download  # type: ignore[import-not-found]

    api = HfApi()
    last_exc: Optional[Exception] = None
    cands = [c for c in (primary_id, fallback_id) if c and str(c).strip()]
    for cand in cands:
        try:
            local_dir = Path(
                snapshot_download(
                    repo_id=cand,
                    allow_patterns=["adapter_model.safetensors", "adapter_config.json"],
                    local_dir=str(cache_dir / cand.replace("/", "__")),
                )
            )
            if not (local_dir / "adapter_model.safetensors").is_file():
                raise FileNotFoundError(f"Adapter repo '{cand}' has no adapter_model.safetensors.")
            commit_sha: Optional[str] = None
            try:
                commit_sha = str(api.model_info(cand).sha)
            except Exception:
                commit_sha = None
            return cand, commit_sha, local_dir
        except Exception as exc:
            last_exc = exc
            print(f"[WARN] Failed adapter download '{cand}': {exc}", flush=True)
    raise RuntimeError(f"Both adapter downloads failed; last error: {last_exc}")


def main() -> int:
    parser = argparse.ArgumentParser(description="E7: 7B Medical PEFT LoRA MMLU Fidelity & int8 Compression Pilot")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--adapter-id", type=str, default="namanadep/qwen2.5-7b-instruct-reasoning-lora-bf16")
    parser.add_argument("--fallback-adapter-id", type=str, default=None)
    parser.add_argument("--subjects", nargs="+", default=list(DEFAULT_SUBJECTS))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--output-dir", type=str, default="./e7_7b_out")
    parser.add_argument("--smoke-cpu", action="store_true")
    args = parser.parse_args()

    enforce_precision_and_seed(20261210)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sk, pk, _, _ = ensure_default_pqc_signing_key(out_dir / "vault")
    pqc = probe_pqc_backend()
    can_pqc = bool(pqc.get("can_sign", False))
    sig_prof = "hybrid-cnsa-2.0" if can_pqc else "ed25519-v2"

    if args.smoke_cpu:
        model, tok, adapter_src, eval_items = _create_smoke_fixture(out_dir)
        base_model_id = "smoke_cpu_stub"
        resolved_adapter_id = "synthetic_smoke_lora"
        adapter_sha = None
        device = torch.device("cpu")
        hw_info: Dict[str, Any] = {"device": "cpu", "gpu_name": "cpu", "dtype": "float32"}
    else:
        from datasets import load_dataset  # type: ignore[import-not-found]
        from peft import PeftModel  # type: ignore[import-not-found]
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]

        resolved_adapter_id, adapter_sha, adapter_src = _download_hf_adapter(
            args.adapter_id,
            args.fallback_adapter_id,
            out_dir / "hf_adapters",
        )
        base_model_id = args.base_model
        use_cuda = torch.cuda.is_available()
        device = torch.device("cuda:0" if use_cuda else "cpu")
        model_dtype = torch.bfloat16 if use_cuda else torch.float32

        t_load = time.perf_counter()
        tok = AutoTokenizer.from_pretrained(base_model_id)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"
        model = AutoModelForCausalLM.from_pretrained(
            base_model_id,
            torch_dtype=model_dtype,
            low_cpu_mem_usage=True,
        )
        model.to(device)
        model.eval()
        model.requires_grad_(False)
        props = torch.cuda.get_device_properties(0) if use_cuda else None
        hw_info = {
            "device": str(device),
            "gpu_name": str(props.name) if props else "cpu",
            "total_vram_gb": round(float(props.total_memory) / (1024.0 ** 3), 2) if props else 0.0,
            "dtype": str(model_dtype).replace("torch.", ""),
            "load_sec": round(time.perf_counter() - t_load, 2),
        }

        eval_items = []
        for subj in args.subjects:
            ds = load_dataset("cais/mmlu", subj, split="test")
            for row in ds:
                eval_items.append(
                    {
                        "subject": str(subj),
                        "question": row["question"],
                        "choices": row["choices"],
                        "answer": int(row["answer"]),
                        "prompt": _format_mmlu_prompt(str(subj), row),
                    }
                )

    raw_orig = safetensors_load(str(adapter_src / "adapter_model.safetensors"), device="cpu")
    raw_bytes = int((adapter_src / "adapter_model.safetensors").stat().st_size)
    est_fp32_bytes = int(sum(int(t.numel()) * 4 for t in raw_orig.values()))

    native_cart = out_dir / "adapter_native.starbody"
    int8_cart = out_dir / "adapter_int8.starbody"
    native_uw_dir = out_dir / "unwrapped_native"
    int8_uw_dir = out_dir / "unwrapped_int8"

    t0 = time.perf_counter()
    wrap_nat = wrap_peft_lora(
        adapter_src,
        native_cart,
        signing_key=sk,
        signing_profile=sig_prof,
        quantize_int8=False,
    )
    wrap_nat_sec = round(time.perf_counter() - t0, 4)

    t0 = time.perf_counter()
    wrap_q = wrap_peft_lora(
        adapter_src,
        int8_cart,
        signing_key=sk,
        signing_profile=sig_prof,
        quantize_int8=True,
    )
    wrap_q_sec = round(time.perf_counter() - t0, 4)

    t0 = time.perf_counter()
    unwrap_peft_lora(
        native_cart,
        native_uw_dir,
        public_key=pk,
        require_signature=True,
        strict_pqc=can_pqc,
        expected_archive_sha384=wrap_nat["archive_sha384"],
    )
    unwrap_nat_sec = round(time.perf_counter() - t0, 4)

    t0 = time.perf_counter()
    unwrap_peft_lora(
        int8_cart,
        int8_uw_dir,
        public_key=pk,
        require_signature=True,
        strict_pqc=can_pqc,
        expected_archive_sha384=wrap_q["archive_sha384"],
    )
    unwrap_q_sec = round(time.perf_counter() - t0, 4)

    # Confirm 1-bit ZIP Central Directory flip on int8 cartridge is rejected fail-closed
    raw_zip = bytearray(int8_cart.read_bytes())
    cd_pos = raw_zip.find(b"PK\x01\x02")
    if cd_pos == -1 or cd_pos + 38 >= len(raw_zip):
        raise RuntimeError("Missing ZIP Central Directory in int8 cartridge.")
    raw_zip[cd_pos + 38] ^= 0x01
    cd_bad_cart = out_dir / "tampered_cd.starbody"
    cd_bad_cart.write_bytes(bytes(raw_zip))
    cd_tamper_blocked = False
    try:
        unwrap_peft_lora(
            cd_bad_cart,
            out_dir / "should_not_exist",
            public_key=pk,
            expected_archive_sha384=wrap_q["archive_sha384"],
        )
    except StarbodyIntegrityError:
        cd_tamper_blocked = not (out_dir / "should_not_exist").exists()
    assert cd_tamper_blocked

    restored_nat = safetensors_load(str(native_uw_dir / "adapter_model.safetensors"), device="cpu")
    restored_q = safetensors_load(str(int8_uw_dir / "adapter_model.safetensors"), device="cpu")
    recon_nat = _weight_reconstruction_stats(raw_orig, restored_nat)
    recon_q = _weight_reconstruction_stats(raw_orig, restored_q)

    choice_ids, choice_mode = _resolve_choice_token_ids(tok)
    base_q_proj = model.model.layers[0].self_attn.q_proj.weight if hasattr(model.model.layers[0], "self_attn") else model.model.layers[0].mlp.down_proj.weight
    base_chk = (float(base_q_proj.float().sum().item()), float(torch.linalg.norm(base_q_proj.float()).item()))

    res_base = _evaluate_choice_logits(
        model,
        tok,
        eval_items,
        choice_ids,
        batch_size=args.batch_size,
        max_length=args.max_length,
        device=device,
    )

    if args.smoke_cpu:
        with _apply_smoke_lora(model, native_uw_dir):
            res_nat = _evaluate_choice_logits(
                model, tok, eval_items, choice_ids, batch_size=args.batch_size, max_length=args.max_length, device=device
            )
        with _apply_smoke_lora(model, int8_uw_dir):
            res_q = _evaluate_choice_logits(
                model, tok, eval_items, choice_ids, batch_size=args.batch_size, max_length=args.max_length, device=device
            )
    else:
        peft_nat = PeftModel.from_pretrained(model, str(native_uw_dir), is_trainable=False)
        peft_nat.eval()
        res_nat = _evaluate_choice_logits(
            peft_nat, tok, eval_items, choice_ids, batch_size=args.batch_size, max_length=args.max_length, device=device
        )
        model = peft_nat.unload()
        del peft_nat
        cur_chk = (float(base_q_proj.float().sum().item()), float(torch.linalg.norm(base_q_proj.float()).item()))
        assert abs(cur_chk[0] - base_chk[0]) < 1e-4 and abs(cur_chk[1] - base_chk[1]) < 1e-4

        peft_q = PeftModel.from_pretrained(model, str(int8_uw_dir), is_trainable=False)
        peft_q.eval()
        res_q = _evaluate_choice_logits(
            peft_q, tok, eval_items, choice_ids, batch_size=args.batch_size, max_length=args.max_length, device=device
        )
        model = peft_q.unload()
        del peft_q
        cur_chk2 = (float(base_q_proj.float().sum().item()), float(torch.linalg.norm(base_q_proj.float()).item()))
        assert abs(cur_chk2[0] - base_chk[0]) < 1e-4 and abs(cur_chk2[1] - base_chk[1]) < 1e-4

    flips_nat_vs_base = sum(a != b for a, b in zip(res_nat["preds"], res_base["preds"]))
    agree_q_vs_nat = sum(a == b for a, b in zip(res_q["preds"], res_nat["preds"]))
    logit_l1_nat_vs_base = float(torch.mean(torch.abs(res_nat["choice_logits"] - res_base["choice_logits"])).item())
    logit_l1_q_vs_nat = float(torch.mean(torch.abs(res_q["choice_logits"] - res_nat["choice_logits"])).item())

    report = {
        "experiment": "E7_Public_Benchmark_7B_PEFT_Int8_Fidelity",
        "base_model_id": base_model_id,
        "resolved_adapter_id": resolved_adapter_id,
        "adapter_commit_sha": adapter_sha,
        "hardware": hw_info,
        "signing_profile": sig_prof,
        "subjects": list(args.subjects),
        "num_questions": len(eval_items),
        "choice_token_ids": choice_ids,
        "choice_token_mode": choice_mode,
        "packaging": {
            "tensor_count": len(raw_orig),
            "raw_safetensors_bytes": raw_bytes,
            "est_fp32_bytes": est_fp32_bytes,
            "native_cartridge_bytes": int(wrap_nat["cartridge_bytes"]),
            "int8_cartridge_bytes": int(wrap_q["cartridge_bytes"]),
            "int8_vs_native_ratio": round(wrap_nat["cartridge_bytes"] / wrap_q["cartridge_bytes"], 3),
            "int8_vs_fp32_est_ratio": round(est_fp32_bytes / wrap_q["cartridge_bytes"], 3),
            "wrap_native_sec": wrap_nat_sec,
            "wrap_int8_sec": wrap_q_sec,
            "unwrap_native_sec": unwrap_nat_sec,
            "unwrap_int8_sec": unwrap_q_sec,
            "zip_cd_tamper_blocked": cd_tamper_blocked,
            "reconstruction_native": recon_nat,
            "reconstruction_int8": recon_q,
        },
        "eval": {
            "base": {k: v for k, v in res_base.items() if k not in ("preds", "choice_logits")},
            "wrapped_native": {k: v for k, v in res_nat.items() if k not in ("preds", "choice_logits")},
            "wrapped_int8": {k: v for k, v in res_q.items() if k not in ("preds", "choice_logits")},
            "answer_flips_native_vs_base": flips_nat_vs_base,
            "mean_choice_logit_l1_native_vs_base": round(logit_l1_nat_vs_base, 6),
            "answer_agreement_int8_vs_native": agree_q_vs_nat,
            "answer_agreement_int8_vs_native_rate": round(agree_q_vs_nat / max(1, len(eval_items)), 4),
            "mean_choice_logit_l1_int8_vs_native": round(logit_l1_q_vs_nat, 6),
            "accuracy_delta_int8_vs_native_pp": round(
                (res_q["micro_accuracy"] - res_nat["micro_accuracy"]) * 100.0, 2
            ),
        },
    }

    rep_path = out_dir / "e7_7b_mmlu_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[DONE] wrote {rep_path} | agree_int8_vs_native={report['eval']['answer_agreement_int8_vs_native_rate']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
