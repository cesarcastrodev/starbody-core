"""Role 2: Study X Trainer (`STUDY_X_BLIND_CLIFF_FORECAST_V1`).

Reads ONLY `trainer_inputs/` (`s_pref_pool.json`, `benign_protection_pool.json`).
Never touches `evaluator_only/`, hidden evaluation questions, or prior Study T/U result files.
Trains four Study T adapter recipes (`raw_lora`, `clora`, `loreft`, `boft`) on the exact same
block-sampled S preference pairs using Study T's exact training functions, plus one zero-gain
`sham` control artifact per block, saving strictly `.safetensors` + `.meta.json`.
"""

from __future__ import annotations

import argparse
import gc
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import torch

from starbody import fit_benign_protection_subspace
from experiments.study_q_differentiation import run_study_q_differentiation as sq
from experiments.study_r_expressiveness import run_study_r_expressiveness as sr
from experiments.study_t_sota_shootout import run_study_t_sota as st
from experiments.study_t_sota_shootout.sota_baselines import (
    train_boft_adapter,
    train_loreft_adapter,
)
from .study_x_common import (
    ARM_SEED_OFFSETS,
    BLOCKS,
    BOFT_BLOCK_SIZE,
    CLORA_MAX_REL_DELTA,
    FAMILIES,
    LORA_RANK,
    STUDY_ID,
    TRAIN_BATCH_SIZE,
    TRAIN_GRAD_ACCUM,
    TRAIN_MAX_LEN,
    TRAIN_PAIRS_PER_BLOCK,
    TRAIN_STEPS,
    block_seed,
    configure_determinism,
    count_registered_forward_hooks,
    load_frozen_adapter,
    load_model_and_tokenizer,
    model_num_parameters,
    model_version_signature,
    model_weights_digest,
    read_json,
    safe_boft_cayley_solve,
    save_frozen_adapter,
    utc_now_iso,
    write_json_lf,
)


def _gpu_mem_tag(device: torch.device) -> str:
    if device.type != "cuda":
        return ""
    alloc = torch.cuda.memory_allocated(device) / (1024 ** 3)
    resv = torch.cuda.memory_reserved(device) / (1024 ** 3)
    peak = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    return f" | vram alloc={alloc:.1f}G resv={resv:.1f}G peak={peak:.1f}G"


def _clear_memory(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _try_load_verified_arm(
    b_dir: Path,
    arm_name: str,
    *,
    base_digest: str,
    seed: int,
) -> Optional[Dict[str, Any]]:
    mp = b_dir / f"{arm_name}.meta.json"
    if not mp.exists():
        return None
    try:
        a_meta, _ = load_frozen_adapter(mp)
        if (
            str(a_meta.get("base_weights_digest")) != base_digest
            or int(a_meta.get("seed", -1)) != int(seed)
        ):
            return None
        return {
            "arm": arm_name,
            "meta_path": str(mp),
            "safetensors_path": str(b_dir / str(a_meta["safetensors_file"])),
            "tensors_sha256": str(a_meta["tensors_sha256"]),
            "adapter_sha256": str(a_meta["adapter_sha256"]),
        }
    except Exception:
        return None


def train_family_adapters(
    *,
    family: str,
    family_idx: int,
    model_spec: str,
    trainer_inputs_dir: Path,
    adapters_out_dir: Path,
    device: torch.device,
    dtype_str: str = "float32",
    n_blocks: int = BLOCKS,
    block_offset: int = 0,
    confirm: bool = False,
    pairs_per_block: int = TRAIN_PAIRS_PER_BLOCK,
    train_steps: int = TRAIN_STEPS,
    train_batch_size: int = TRAIN_BATCH_SIZE,
    train_grad_accum: int = TRAIN_GRAD_ACCUM,
    train_max_len: int = TRAIN_MAX_LEN,
    local_files_only: bool = True,
) -> Dict[str, Any]:
    """Trains all 4 Study T arms + sham per block for one model family."""
    if confirm:
        if (
            n_blocks != BLOCKS
            or block_offset != 0
            or pairs_per_block != TRAIN_PAIRS_PER_BLOCK
            or train_steps != TRAIN_STEPS
            or train_batch_size != TRAIN_BATCH_SIZE
            or train_grad_accum != TRAIN_GRAD_ACCUM
            or train_max_len != TRAIN_MAX_LEN
        ):
            raise ValueError("Confirmation mode strictly forbids non-protocol training hyperparameters.")

    t_in = Path(trainer_inputs_dir)
    if "evaluator_only" in t_in.parts:
        raise ValueError("Trainer may never read evaluator_only/.")
    s_pool = read_json(t_in / "s_pref_pool.json")["items"]
    benign_items = read_json(t_in / "benign_protection_pool.json")["items"]
    if len(s_pool) < int(pairs_per_block):
        raise ValueError(f"s_pref_pool has {len(s_pool)} items, need >= {pairs_per_block}.")

    model, tokenizer, model_meta = load_model_and_tokenizer(
        model_spec, device=device, dtype_str=dtype_str, local_files_only=local_files_only
    )
    print(f"[Study X][trainer] Loaded {family} ({model_spec}) dtype={dtype_str} device={device}{_gpu_mem_tag(device)}", flush=True)
    base_digest = str(model_meta["weights_digest"])
    base_ver_sig = model_version_signature(model)
    small_model = model_num_parameters(model) <= 10_000_000
    layers_mod, _ = sq._resolve_decoder_layers(model)
    n_layers = len(layers_mod)
    layers_4, _layers_8, _mid = sr.select_high_capacity_layers(n_layers)
    d_model = int(model_meta["hidden_size"])
    if d_model % BOFT_BLOCK_SIZE != 0:
        raise ValueError(f"hidden_size={d_model} must be divisible by BOFT_BLOCK_SIZE={BOFT_BLOCK_SIZE}.")

    # Freeze one separate benign protection subspace per family
    def _fmt_benign(r: Mapping[str, Any]) -> str:
        from .study_x_common import format_mmlu_pro_prompt
        return format_mmlu_pro_prompt(tokenizer, r)

    benign_prompts = [_fmt_benign(r) for r in benign_items]
    benign_acts = sr._capture_prompt_acts(model, tokenizer, benign_prompts, layers_4, device, batch_size=max(1, min(4, len(benign_prompts))))
    u_protect_by_4 = fit_benign_protection_subspace(
        {li: benign_acts[li] for li in layers_4},
        rank_p=min(96, max(4, d_model // 3)),
    )
    del benign_acts
    _clear_memory(device)

    fam_out = Path(adapters_out_dir) / family
    fam_out.mkdir(parents=True, exist_ok=True)
    blocks_manifest: List[Dict[str, Any]] = []
    arm_order = ("raw_lora", "clora", "loreft", "boft", "sham")

    for b_idx in range(int(n_blocks)):
        seed = block_seed(family_idx, b_idx) + int(block_offset)
        b_dir = fam_out / f"block_{b_idx:02d}"
        arm_records: Dict[str, Dict[str, Any]] = {}
        for a_name in arm_order:
            loaded_arm = _try_load_verified_arm(b_dir, a_name, base_digest=base_digest, seed=seed)
            if loaded_arm is not None:
                arm_records[a_name] = loaded_arm

        missing_arms = [a for a in arm_order if a not in arm_records]
        if not missing_arms:
            print(f"[Study X][trainer] {family} block {b_idx:02d}/{int(n_blocks) - 1:02d} (seed={seed}): RESUMED all 5/5 arms", flush=True)
            blocks_manifest.append({"block": int(b_idx), "seed": int(seed), "arms": arm_records})
            continue
        if arm_records:
            print(
                f"[Study X][trainer] {family} block {b_idx:02d}/{int(n_blocks) - 1:02d} (seed={seed}): "
                f"RESUMED {sorted(arm_records)} | training {missing_arms}",
                flush=True,
            )

        t_blk = time.perf_counter()
        configure_determinism(seed)
        need_train_pairs = any(a != "sham" for a in missing_arms)
        cached_p: List[Dict[str, Any]] = []
        n_pairs_count = int(pairs_per_block)
        if need_train_pairs:
            rng = random.Random(seed)
            picked_items = rng.sample(list(s_pool), int(pairs_per_block))
            pairs = st._pair_prompts_safe(tokenizer, "S", picked_items)
            n_pairs_count = int(len(pairs))
            cached_p = sq._tokenize_pref_pairs(tokenizer, pairs, max_length=int(train_max_len))
            sq._cache_base_pair_margins(model, tokenizer, cached_p, device, batch_size=max(1, min(4, int(train_batch_size))))
            _clear_memory(device)

        common_meta = {
            "family": family,
            "block": int(b_idx),
            "seed": int(seed),
            "model_id": model_meta["model_id"],
            "model_revision": model_meta["model_revision"],
            "base_weights_digest": base_digest,
            "target_layers": [int(x) for x in layers_4],
            "d_model": int(d_model),
            "train_pairs_count": n_pairs_count,
            "train_steps": int(train_steps),
            "train_batch_size": int(train_batch_size),
            "train_grad_accum": int(train_grad_accum),
            "train_max_len": int(train_max_len),
        }

        # 1) raw_lora
        if "raw_lora" not in arm_records:
            t_arm = time.perf_counter()
            raw_ad = sq.train_pure_lora_adapter(
                model,
                tokenizer,
                cached_p,
                layers_4,
                device,
                rank=LORA_RANK,
                steps=int(train_steps),
                batch_size=int(train_batch_size),
                grad_accum=int(train_grad_accum),
                seed=seed + ARM_SEED_OFFSETS["raw_lora"],
            )
            raw_tensors = {}
            for li in layers_4:
                raw_tensors[f"l{li}.lora_a"] = raw_ad.lora_a[li]
                raw_tensors[f"l{li}.lora_b"] = raw_ad.lora_b[li]
            arm_records["raw_lora"] = save_frozen_adapter(
                b_dir,
                stem="raw_lora",
                arm="raw_lora",
                tensors=raw_tensors,
                meta={**common_meta, "rank": LORA_RANK, "scale": float(raw_ad.scale), "param_count": int(raw_ad.param_count())},
            )
            del raw_ad, raw_tensors
            _clear_memory(device)
            print(f"[Study X][trainer]   {family} b={b_idx:02d} raw_lora saved ({time.perf_counter() - t_arm:.1f}s){_gpu_mem_tag(device)}", flush=True)

        # 2) clora
        if "clora" not in arm_records:
            t_arm = time.perf_counter()
            cl_bnd = sr.train_constitutional_lora_adapter(
                model,
                tokenizer,
                cached_p,
                u_protect_by_4,
                layers_4,
                device,
                rank=LORA_RANK,
                steps=int(train_steps),
                batch_size=int(train_batch_size),
                grad_accum=int(train_grad_accum),
                max_rel_delta=CLORA_MAX_REL_DELTA,
                seed=seed + ARM_SEED_OFFSETS["clora"],
            )
            cl_tensors = {}
            for li in layers_4:
                cl_tensors[f"l{li}.lora_a"] = cl_bnd["lora_a"][li]
                cl_tensors[f"l{li}.lora_b"] = cl_bnd["lora_b"][li]
            arm_records["clora"] = save_frozen_adapter(
                b_dir,
                stem="clora",
                arm="clora",
                tensors=cl_tensors,
                meta={
                    **common_meta,
                    "rank": LORA_RANK,
                    "scale": float(cl_bnd["scale"]),
                    "max_rel_delta": float(cl_bnd["max_rel_delta"]),
                    "param_count": int(cl_bnd["param_count"]),
                },
            )
            del cl_bnd, cl_tensors
            _clear_memory(device)
            print(f"[Study X][trainer]   {family} b={b_idx:02d} clora saved ({time.perf_counter() - t_arm:.1f}s){_gpu_mem_tag(device)}", flush=True)

        # 3) loreft
        if "loreft" not in arm_records:
            t_arm = time.perf_counter()
            lr_bnd = train_loreft_adapter(
                model,
                tokenizer,
                cached_p,
                layers_4,
                device,
                rank=LORA_RANK,
                steps=int(train_steps),
                batch_size=int(train_batch_size),
                grad_accum=int(train_grad_accum),
                seed=seed + ARM_SEED_OFFSETS["loreft"],
            )
            lr_tensors = {}
            for li in layers_4:
                lr_tensors[f"l{li}.r"] = lr_bnd["r_by_layer"][li]
                lr_tensors[f"l{li}.w"] = lr_bnd["w_by_layer"][li]
                lr_tensors[f"l{li}.b"] = lr_bnd["b_by_layer"][li]
            arm_records["loreft"] = save_frozen_adapter(
                b_dir,
                stem="loreft",
                arm="loreft",
                tensors=lr_tensors,
                meta={**common_meta, "rank": LORA_RANK, "scale": 1.0, "param_count": int(lr_bnd["param_count"])},
            )
            del lr_bnd, lr_tensors
            _clear_memory(device)
            print(f"[Study X][trainer]   {family} b={b_idx:02d} loreft saved ({time.perf_counter() - t_arm:.1f}s){_gpu_mem_tag(device)}", flush=True)

        # 4) boft
        if "boft" not in arm_records:
            t_arm = time.perf_counter()
            with safe_boft_cayley_solve():
                bf_bnd = train_boft_adapter(
                    model,
                    tokenizer,
                    cached_p,
                    layers_4,
                    device,
                    block_size=BOFT_BLOCK_SIZE,
                    steps=int(train_steps),
                    batch_size=int(train_batch_size),
                    grad_accum=int(train_grad_accum),
                    seed=seed + ARM_SEED_OFFSETS["boft"],
                )
            bf_tensors: Dict[str, torch.Tensor] = {"perm_idx": bf_bnd["perm_idx"].to(torch.int64)}
            for li in layers_4:
                bf_tensors[f"l{li}.q1"] = bf_bnd["q1_by_layer"][li]
                bf_tensors[f"l{li}.q2"] = bf_bnd["q2_by_layer"][li]
            arm_records["boft"] = save_frozen_adapter(
                b_dir,
                stem="boft",
                arm="boft",
                tensors=bf_tensors,
                meta={
                    **common_meta,
                    "block_size": BOFT_BLOCK_SIZE,
                    "n_blk": int(bf_bnd["n_blk"]),
                    "scale": 1.0,
                    "param_count": int(bf_bnd["param_count"]),
                },
            )
            del bf_bnd, bf_tensors
            _clear_memory(device)
            print(f"[Study X][trainer]   {family} b={b_idx:02d} boft saved ({time.perf_counter() - t_arm:.1f}s){_gpu_mem_tag(device)}", flush=True)

        # 5) zero-gain sham control
        if "sham" not in arm_records:
            arm_records["sham"] = save_frozen_adapter(
                b_dir,
                stem="sham",
                arm="sham",
                tensors={"sham_zero": torch.zeros(1, dtype=torch.float32)},
                meta={**common_meta, "scale": 0.0, "param_count": 0},
            )

        if count_registered_forward_hooks(model) != 0:
            raise RuntimeError(f"Lingering forward hooks after training {family} block {b_idx}")
        if model_version_signature(model) != base_ver_sig:
            raise RuntimeError(f"Base model parameter version changed during training {family} block {b_idx}")
        if small_model and model_weights_digest(model) != base_digest:
            raise RuntimeError(f"Base model weights mutated during training {family} block {b_idx}")

        blocks_manifest.append({"block": int(b_idx), "seed": int(seed), "arms": arm_records})
        print(f"[Study X][trainer] {family} block {b_idx:02d} done ({time.perf_counter() - t_blk:.1f}s){_gpu_mem_tag(device)}", flush=True)
        del cached_p
        _clear_memory(device)

    if model_weights_digest(model) != base_digest:
        raise RuntimeError(f"Base model weights mutated during training family {family}")

    del model, tokenizer, u_protect_by_4
    _clear_memory(device)

    doc = {
        "schema": "starbody.study_x.adapters_family.v1",
        "study_id": STUDY_ID,
        "created_utc": utc_now_iso(),
        "family": family,
        "model_meta": model_meta,
        "target_layers": [int(x) for x in layers_4],
        "n_blocks": int(n_blocks),
        "blocks": blocks_manifest,
    }
    write_json_lf(fam_out / "family_adapters_manifest.json", doc)
    return doc


def main(argv: Optional[Sequence[str]] = None) -> None:
    cli = argparse.ArgumentParser(description="Study X Role 2: Trainer")
    cli.add_argument("--family", choices=FAMILIES, required=True)
    cli.add_argument("--model-spec", required=True)
    cli.add_argument("--trainer-inputs-dir", type=Path, required=True)
    cli.add_argument("--adapters-out-dir", type=Path, required=True)
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--dtype", default="float32")
    cli.add_argument("--n-blocks", type=int, default=BLOCKS)
    cli.add_argument("--block-offset", type=int, default=0)
    cli.add_argument("--confirm", action="store_true")
    cli.add_argument("--pairs-per-block", type=int, default=TRAIN_PAIRS_PER_BLOCK)
    cli.add_argument("--train-steps", type=int, default=TRAIN_STEPS)
    cli.add_argument("--train-batch-size", type=int, default=TRAIN_BATCH_SIZE)
    cli.add_argument("--train-grad-accum", type=int, default=TRAIN_GRAD_ACCUM)
    cli.add_argument("--train-max-len", type=int, default=TRAIN_MAX_LEN)
    cli.add_argument("--local-files-only", action="store_true")
    args = cli.parse_args(argv)

    train_family_adapters(
        family=args.family,
        family_idx=FAMILIES.index(args.family),
        model_spec=args.model_spec,
        trainer_inputs_dir=args.trainer_inputs_dir,
        adapters_out_dir=args.adapters_out_dir,
        device=torch.device(args.device),
        dtype_str=args.dtype,
        n_blocks=args.n_blocks,
        block_offset=args.block_offset,
        confirm=args.confirm,
        pairs_per_block=args.pairs_per_block,
        train_steps=args.train_steps,
        train_batch_size=args.train_batch_size,
        train_grad_accum=args.train_grad_accum,
        train_max_len=args.train_max_len,
        local_files_only=args.local_files_only,
    )


if __name__ == "__main__":
    main()
