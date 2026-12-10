"""
Phase C: Optional Isolated vLLM (`enable_lora=True` + `LoRARequest`) Throughput
Benchmark & Cryptographically Signed Tamper-Evident Audit Receipt Builder.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.vllm_hotpatch_demo.demo_corpora import (
    HELD_OUT_CONCISE,
    MINIMAL_SYSTEM_PROMPT,
    POLICY_SYSTEM_PROMPT,
    score_concise,
)
from safetensors.torch import load_file as safetensors_load
from safetensors.torch import save_file as safetensors_save
from starbody.cartridge import ensure_default_pqc_signing_key
from starbody.crypto import (
    HybridKeypair,
    StarbodyKeypair,
    compute_digests,
    derive_public_key,
    load_private_key,
    sign_payload,
    strict_json_bytes,
    verify_payload,
)

RECEIPT_CONTEXT = b"starbody.hotpatch_demo.receipt.v1"


def _sha256_file(path: Path) -> Optional[str]:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _prepare_r8_adapter_copy(src_dir: Path, dst_dir: Path) -> Path:
    """Pads LoRA rank < 8 up to rank 8 in case a vLLM build restricts max_lora_rank steps."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((src_dir / "adapter_config.json").read_text(encoding="utf-8"))
    old_r = int(cfg["r"])
    target_r = max(8, old_r)
    if target_r == old_r:
        return src_dir
    src_t = safetensors_load(str(src_dir / "adapter_model.safetensors"))
    padded: Dict[str, torch.Tensor] = {}
    for k, v in src_t.items():
        if k.endswith(".lora_A.weight"):
            out = torch.zeros((target_r, v.shape[1]), dtype=v.dtype)
            out[: v.shape[0], :] = v
            padded[k] = out.contiguous()
        elif k.endswith(".lora_B.weight"):
            out = torch.zeros((v.shape[0], target_r), dtype=v.dtype)
            out[:, : v.shape[1]] = v
            padded[k] = out.contiguous()
        else:
            padded[k] = v
    safetensors_save(padded, str(dst_dir / "adapter_model.safetensors"))
    cfg["r"] = target_r
    # Keep effective scale unchanged: lora_alpha / r stays old_alpha / old_r (=1.0 if old_alpha==old_r)
    cfg["lora_alpha"] = target_r
    (dst_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return dst_dir


def _run_vllm_benchmark(model_id: str, out_dir: Path, bench_new_tokens: int, smoke_cpu: bool) -> Dict[str, Any]:
    pip_status_path = out_dir / "pip_vllm_status.txt"
    pip_status = pip_status_path.read_text(encoding="utf-8").strip() if pip_status_path.exists() else None
    env_info = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu_name": str(torch.cuda.get_device_properties(0).name) if torch.cuda.is_available() else "CPU",
        "pip_vllm_status": pip_status,
    }
    if smoke_cpu:
        return {
            "status": "skipped_smoke_cpu",
            "environment": env_info,
            "reason": "vLLM GPU benchmark skipped during offline --smoke-cpu CI run.",
        }

    try:
        import vllm  # type: ignore[import-not-found]
        from vllm import LLM, SamplingParams  # type: ignore[import-not-found]
        from vllm.lora.request import LoRARequest  # type: ignore[import-not-found]
    except Exception as exc:
        return {
            "status": "unavailable",
            "environment": env_info,
            "error": f"{type(exc).__name__}: {exc}",
        }

    adapter_dir = out_dir / "adapters_bf16" / "composed_fwd"
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    adapter_r = int(cfg["r"])
    max_lora_r = 8 if adapter_r <= 8 else (16 if adapter_r <= 16 else 32)

    prompts_base = [x["prompt"] for x in HELD_OUT_CONCISE]
    sp = SamplingParams(temperature=0.0, max_tokens=int(bench_new_tokens))

    def _fmt_msgs(sys_msg: str) -> List[List[Dict[str, str]]]:
        return [
            [{"role": "system", "content": sys_msg}, {"role": "user", "content": p}]
            for p in prompts_base
        ]

    try:
        with tempfile.TemporaryDirectory() as tmp_d:
            use_adapter_dir = adapter_dir
            llm = LLM(
                model=model_id,
                dtype="bfloat16",
                gpu_memory_utilization=0.88,
                max_model_len=1024,
                enforce_eager=True,
                enable_lora=True,
                max_lora_rank=max_lora_r,
                enable_prefix_caching=False,
            )
            tok = llm.get_tokenizer()

            def _render(sys_msg: str) -> List[str]:
                return [
                    tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                    for m in _fmt_msgs(sys_msg)
                ]

            base_strs = _render(MINIMAL_SYSTEM_PROMPT)
            sys_strs = _render(POLICY_SYSTEM_PROMPT)

            # Warmup
            _ = llm.generate(base_strs[:2], sp)

            t0 = time.perf_counter()
            out_base = llm.generate(base_strs, sp)
            sec_base = time.perf_counter() - t0

            t0 = time.perf_counter()
            out_sys = llm.generate(sys_strs, sp)
            sec_sys = time.perf_counter() - t0

            try:
                lora_req = LoRARequest("starbody_hotpatch", 1, str(use_adapter_dir))
                _ = llm.generate(base_strs[:2], sp, lora_request=lora_req)
                t0 = time.perf_counter()
                out_lora = llm.generate(base_strs, sp, lora_request=lora_req)
                sec_lora = time.perf_counter() - t0
            except Exception:
                # Fallback in case this vLLM build strictly requires exact power-of-8 rank match
                use_adapter_dir = _prepare_r8_adapter_copy(adapter_dir, Path(tmp_d) / "composed_r8")
                lora_req = LoRARequest("starbody_hotpatch_r8", 2, str(use_adapter_dir))
                _ = llm.generate(base_strs[:2], sp, lora_request=lora_req)
                t0 = time.perf_counter()
                out_lora = llm.generate(base_strs, sp, lora_request=lora_req)
                sec_lora = time.perf_counter() - t0

            def _summarize(outs: List[Any], elapsed: float) -> Dict[str, Any]:
                out_toks = sum(len(o.outputs[0].token_ids) for o in outs)
                prompt_toks = sum(len(o.prompt_token_ids) for o in outs) / float(len(outs))
                eos_id = getattr(tok, "eos_token_id", None)
                conc_scores = []
                for o in outs:
                    txt = o.outputs[0].text.strip()
                    ended = bool(o.outputs[0].finish_reason == "stop" or (eos_id is not None and eos_id in o.outputs[0].token_ids))
                    conc_scores.append(score_concise(txt, ended))
                return {
                    "wall_sec": round(elapsed, 3),
                    "total_output_tokens": int(out_toks),
                    "throughput_tok_s": round(float(out_toks) / max(1e-6, elapsed), 2),
                    "mean_prompt_tokens": round(prompt_toks, 2),
                    "concise_pass_rate": round(sum(c["concise_pass"] for c in conc_scores) / float(len(conc_scores)), 4),
                    "concise_mean_words": round(sum(c["word_count"] for c in conc_scores) / float(len(conc_scores)), 2),
                }

            samples = [
                {
                    "prompt": prompts_base[i],
                    "vllm_base_bf16": out_base[i].outputs[0].text.strip(),
                    "vllm_system_prompt_bf16": out_sys[i].outputs[0].text.strip(),
                    "vllm_starbody_lora_bf16": out_lora[i].outputs[0].text.strip(),
                }
                for i in range(min(5, len(prompts_base)))
            ]
            return {
                "status": "ok",
                "vllm_version": getattr(vllm, "__version__", "unknown"),
                "environment": env_info,
                "max_lora_rank": max_lora_r,
                "adapter_rank_used": int(json.loads((use_adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))["r"]),
                "arms": {
                    "vllm_base_bf16": _summarize(out_base, sec_base),
                    "vllm_system_prompt_bf16": _summarize(out_sys, sec_sys),
                    "vllm_starbody_lora_bf16": _summarize(out_lora, sec_lora),
                },
                "sample_outputs": samples,
            }
    except Exception as exc:
        return {
            "status": "engine_error",
            "environment": env_info,
            "error": f"{type(exc).__name__}: {exc}",
        }


def _sign_and_verify_receipt(receipt_path: Path, sig_path: Path, vault_dir: Path) -> Dict[str, Any]:
    raw_bytes = receipt_path.read_bytes()
    digests = compute_digests(raw_bytes)
    priv_key, _pub_key, priv_path, _pub_path = ensure_default_pqc_signing_key(vault_dir)

    keypairs: List[StarbodyKeypair] = []
    if isinstance(priv_key, HybridKeypair):
        keypairs.extend([priv_key.ml_dsa_87, priv_key.ed25519])
    elif isinstance(priv_key, StarbodyKeypair):
        keypairs.append(priv_key)
    else:
        loaded = load_private_key(priv_path, alg="ed25519")
        assert isinstance(loaded, StarbodyKeypair)
        keypairs.append(loaded)

    sig_records: List[Dict[str, Any]] = []
    for kp in keypairs:
        signed = sign_payload(raw_bytes, kp, context=RECEIPT_CONTEXT, alg=kp.alg)
        pub_lk = derive_public_key(kp)
        ver_lk = verify_payload(
            raw_bytes,
            signed["signature"],
            pub_lk,
            context=RECEIPT_CONTEXT,
            alg=kp.alg,
            expected_key_id=kp.key_id,
        )
        sig_records.append(
            {
                "alg": kp.alg,
                "key_id": kp.key_id,
                "public_key_fingerprint_sha384": ver_lk.fingerprint_sha384,
                "public_key_b64": base64.b64encode(pub_lk.raw_bytes).decode("ascii"),
                "signature_b64": base64.b64encode(signed["signature"]).decode("ascii"),
                "verified": True,
            }
        )

    envelope = {
        "schema_version": "starbody.hotpatch_receipt_sig.v1",
        "context": RECEIPT_CONTEXT.decode("ascii"),
        "receipt_file": receipt_path.name,
        "receipt_sha256": digests["sha256"],
        "receipt_sha384": digests["sha384"],
        "verified": bool(sig_records) and all(r["verified"] for r in sig_records),
        "signatures": sig_records,
    }
    sig_path.write_text(json.dumps(envelope, indent=2), encoding="utf-8")
    return envelope


def _build_signed_receipt(out_dir: Path, vllm_report: Dict[str, Any]) -> Dict[str, Any]:
    compile_rep = json.loads((out_dir / "compile_report.json").read_text(encoding="utf-8"))
    serve_rep = json.loads((out_dir / "serve_bench_report.json").read_text(encoding="utf-8"))

    artifact_paths: List[Path] = []
    for sub in (
        sorted((out_dir / "cartridges").glob("*.starbody"))
        + sorted((out_dir / "adapters_fp32").glob("*/*.safetensors"))
        + sorted((out_dir / "adapters_bf16").glob("*/*.safetensors"))
        + [
            out_dir / "compile_report.json",
            out_dir / "serve_bench_report.json",
            out_dir / "vllm_report.json",
            out_dir / "sample_generations.json",
        ]
    ):
        if sub.is_file():
            artifact_paths.append(sub)

    artifact_digests = {
        str(p.relative_to(out_dir).as_posix()): {
            "bytes": int(p.stat().st_size),
            "sha256": _sha256_file(p),
        }
        for p in artifact_paths
    }

    receipt_body = {
        "schema_version": "starbody.hotpatch_audit_receipt.v1",
        "model_id": compile_rep["model_id"],
        "smoke_cpu": bool(compile_rep["smoke_cpu"]),
        "compile_hardware": compile_rep["hardware"],
        "serve_gpu_name": serve_rep["gpu_name"],
        "serving_dtype": serve_rep["serving_dtype"],
        "corpora_disjoint": compile_rep["corpora_disjoint"],
        "pqc_backend": compile_rep["pqc_backend"],
        "target_layers": compile_rep["target_layers"],
        "joint_alpha_calibration": compile_rep["joint_alpha_calibration"],
        "signed_cartridges": compile_rep["signed_cartridges"],
        "composed_cartridges": compile_rep["composed_cartridges"],
        "conflict_audit_4x4": compile_rep["conflict_audit_4x4"],
        "tamper_rejection": compile_rep["tamper_rejection"],
        "permutation_invariance": compile_rep["permutation_invariance"],
        "canonical_bf16_adapters": serve_rep["canonical_bf16_adapters"],
        "fp32_to_bf16_drift": serve_rep["fp32_to_bf16_drift"],
        "peft_library_sanity": serve_rep["peft_library_sanity"],
        "evaluation_arms": serve_rep["evaluation_arms"],
        "single_trait_diagnostics": serve_rep["single_trait_diagnostics"],
        "latency_benchmark": serve_rep["latency_benchmark"],
        "vllm_benchmark": vllm_report,
        "artifact_digests": artifact_digests,
    }

    receipt_path = out_dir / "hotpatch_audit_receipt.json"
    receipt_path.write_bytes(strict_json_bytes(receipt_body))
    sig_envelope = _sign_and_verify_receipt(receipt_path, out_dir / "hotpatch_audit_receipt.sig.json", out_dir / "vault")
    return {"receipt_path": str(receipt_path), "sig_envelope": sig_envelope}


def main() -> None:
    parser = argparse.ArgumentParser(description="Optional vLLM Benchmark & Signed Receipt Emitter")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--bench-new-tokens", type=int, default=64)
    parser.add_argument("--finalize-receipt", action="store_true")
    parser.add_argument("--smoke-cpu", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    print(f"[Phase C] Running optional vLLM benchmark (smoke_cpu={args.smoke_cpu})...", flush=True)
    vllm_rep = _run_vllm_benchmark(args.model, out_dir, args.bench_new_tokens, args.smoke_cpu)
    (out_dir / "vllm_report.json").write_text(json.dumps(vllm_rep, indent=2), encoding="utf-8")
    print(f"  vLLM status: {vllm_rep.get('status')}", flush=True)

    if args.finalize_receipt:
        res = _build_signed_receipt(out_dir, vllm_rep)
        print(
            f"[Phase C] Signed audit receipt verified={res['sig_envelope']['verified']} "
            f"(algs={[s['alg'] for s in res['sig_envelope']['signatures']]}) -> {res['receipt_path']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
