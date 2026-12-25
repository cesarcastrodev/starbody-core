"""Role 5: Clean Subprocess Study X Evaluator (`STUDY_X_BLIND_CLIFF_FORECAST_V1`).

Runs strictly in a separate clean process AFTER verifying `witness/global_lock_receipt.json`.
Never reads `locked_predictions.jsonl`, `witness_chain.jsonl`, or any forecast telemetry.
Disables forecasting hooks, adaptive damping, and early exit; checks exact weight restoration
and zero lingering hooks between doses; verifies per-item exact sham equality against baseline.
"""

from __future__ import annotations

import argparse
import gc
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from starbody import StarbodyIntegrityError
from .study_x_common import (
    CELLS,
    CTX_CUSTODIAN,
    CTX_EVAL_RECEIPT,
    CTX_GLOBAL_LOCK,
    DOSES,
    EVAL_MAX_TOKENS,
    FAMILIES,
    SCALE_MULTIPLIERS,
    STUDY_ID,
    attach_study_x_adapter,
    configure_determinism,
    count_registered_forward_hooks,
    evaluate_mmlu_pro_panel_exact,
    load_frozen_adapter,
    load_model_and_tokenizer,
    load_role_signing_key,
    model_num_parameters,
    model_version_signature,
    model_weights_digest,
    prepare_mmlu_pro_panel_exact,
    read_json,
    read_jsonl,
    sha256_file,
    sign_role_envelope,
    utc_now_iso,
    verify_role_envelope,
    write_json_lf,
    write_jsonl_lf,
)


def run_post_lock_evaluation(
    *,
    run_root: Path,
    evaluator_priv_dir: Path,
    witness_pub_path: Path,
    custodian_pub_path: Path,
    model_specs: Mapping[str, str],
    families: Sequence[str],
    n_blocks: int,
    device_str: str,
    dtype_str: str,
    batch_size: int = 16,
    local_files_only: bool = True,
) -> Dict[str, Any]:
    root = Path(run_root)
    lock_path = root / "witness" / "global_lock_receipt.json"
    if not lock_path.exists():
        raise StarbodyIntegrityError("Evaluator refused to run: witness/global_lock_receipt.json is missing.")
    lock_env = read_json(lock_path)
    lock_payload = verify_role_envelope(lock_env, witness_pub_path, context=CTX_GLOBAL_LOCK, expected_role="witness")
    global_lock_sha = sha256_file(lock_path)
    global_lock_utc = str(lock_payload["global_lock_utc"])

    cust_env = read_json(root / "evaluator_only" / "custodian_commitment.json")
    cust_payload = verify_role_envelope(cust_env, custodian_pub_path, context=CTX_CUSTODIAN, expected_role="custodian")
    hidden_path = root / "evaluator_only" / "hidden_mmlu_pro_panel.json"
    if sha256_file(hidden_path) != str(cust_payload["hidden_panel_sha256"]):
        raise StarbodyIntegrityError("Hidden MMLU-Pro panel digest mismatch against custodian commitment.")
    hidden_items = read_json(hidden_path)["items"]

    out_dir = root / "outcomes"
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_started_utc = utc_now_iso()
    t0_all = time.perf_counter()

    device = torch.device(device_str)
    outcome_rows: List[Dict[str, Any]] = []
    item_level_records: Dict[str, Any] = {}
    base_digests: Dict[str, str] = {}
    sham_per_item_exact_match = True
    model_restoration_exact_match = True
    total_nonzero_item_evals = 0
    total_sham_item_evals = 0

    for fam in families:
        configure_determinism(20271210 + 1000 + FAMILIES.index(fam))
        fam_manifest = read_json(root / "adapters" / fam / "family_adapters_manifest.json")
        expected_base_digest = str(fam_manifest["model_meta"]["weights_digest"])
        model, tokenizer, model_meta = load_model_and_tokenizer(
            model_specs[fam], device=device, dtype_str=dtype_str, local_files_only=local_files_only
        )
        print(f"[Study X][evaluator] Evaluating {fam} ({model_specs[fam]}) blocks={n_blocks}", flush=True)
        if str(model_meta["weights_digest"]) != expected_base_digest:
            raise StarbodyIntegrityError(f"Evaluator base weights mismatch for {fam}.")
        base_digests[fam] = expected_base_digest
        base_ver_sig = model_version_signature(model)
        small_model = model_num_parameters(model) <= 10_000_000

        panel_cache = prepare_mmlu_pro_panel_exact(tokenizer, hidden_items, max_length=EVAL_MAX_TOKENS)
        if count_registered_forward_hooks(model) != 0:
            raise RuntimeError(f"Evaluator started with active hooks on {fam}.")
        base_res = evaluate_mmlu_pro_panel_exact(model, panel_cache, device, batch_size=batch_size)
        base_count = int(base_res["correct_count"])
        base_preds = list(base_res["pred_indices"])
        base_bits = list(base_res["correct_bits"])

        blocks_by_idx = {int(b["block"]): b for b in fam_manifest["blocks"]}
        prog_path = out_dir / f"progress_{fam}.jsonl"
        cached_prog: Dict[Tuple[int, str, str], Dict[str, Any]] = {}
        if prog_path.exists():
            for row in read_jsonl(prog_path):
                cached_prog[(int(row["block"]), str(row["arm"]), str(row["scale"]))] = row

        with prog_path.open("a", encoding="utf-8", newline="\n") as pfh:
            for b_idx in range(int(n_blocks)):
                b_rec = blocks_by_idx[b_idx]
                for arm, scale in CELLS:
                    key_t = (b_idx, arm, scale)
                    if key_t in cached_prog:
                        saved = cached_prog[key_t]
                        outcome_rows.append(saved["outcome_row"])
                        item_level_records[f"{fam}|b{b_idx}|{arm}|{scale}"] = saved["item_record"]
                        if arm == "sham" and not saved["sham_exact"]:
                            sham_per_item_exact_match = False
                        continue

                    arm_rec = b_rec["arms"][arm]
                    meta, tensors = load_frozen_adapter(
                        Path(arm_rec["meta_path"]), expected_adapter_sha256=str(arm_rec["adapter_sha256"])
                    )
                    scale_mult = float(SCALE_MULTIPLIERS[scale])
                    counts = [base_count]
                    bits_by_dose = [base_bits]
                    sham_exact = True

                    for d_idx, dose_val in enumerate(DOSES[1:], start=1):
                        if count_registered_forward_hooks(model) != 0:
                            raise RuntimeError("Hooks persisted before evaluator dose step.")
                        with attach_study_x_adapter(
                            model, meta, tensors, device, dose=float(dose_val), scale_multiplier=scale_mult
                        ):
                            res = evaluate_mmlu_pro_panel_exact(model, panel_cache, device, batch_size=batch_size)
                        if count_registered_forward_hooks(model) != 0:
                            raise RuntimeError("Hooks persisted after evaluator dose step.")
                        if model_version_signature(model) != base_ver_sig:
                            model_restoration_exact_match = False
                            raise StarbodyIntegrityError(
                                f"Base parameter version altered during eval {fam} b={b_idx} {arm}/{scale} d={d_idx}."
                            )
                        if small_model and model_weights_digest(model) != expected_base_digest:
                            model_restoration_exact_match = False
                            raise StarbodyIntegrityError(
                                f"Base weights altered during eval {fam} b={b_idx} {arm}/{scale} d={d_idx}."
                            )
                        counts.append(int(res["correct_count"]))
                        bits_by_dose.append(list(res["correct_bits"]))
                        if arm == "sham":
                            total_sham_item_evals += int(res["n_items"])
                            if res["pred_indices"] != base_preds or res["correct_bits"] != base_bits:
                                sham_exact = False
                                sham_per_item_exact_match = False
                        else:
                            total_nonzero_item_evals += int(res["n_items"])

                    o_row = {
                        "family": str(fam),
                        "block": int(b_idx),
                        "arm": str(arm),
                        "scale": str(scale),
                        "correct": counts,
                    }
                    it_rec = {
                        "subjects": [str(r["subject"]) for r in panel_cache["records"]],
                        "correct_bits_by_dose": bits_by_dose,
                        "sham_exact_match": bool(sham_exact) if arm == "sham" else None,
                    }
                    pfh.write(
                        __import__("json").dumps(
                            {
                                "block": int(b_idx),
                                "arm": str(arm),
                                "scale": str(scale),
                                "outcome_row": o_row,
                                "item_record": it_rec,
                                "sham_exact": bool(sham_exact),
                            },
                            separators=(",", ":"),
                            allow_nan=False,
                        )
                        + "\n"
                    )
                    pfh.flush()
                    outcome_rows.append(o_row)
                    item_level_records[f"{fam}|b{b_idx}|{arm}|{scale}"] = it_rec
                print(f"[Study X][evaluator] {fam} block {b_idx:02d}/{int(n_blocks) - 1:02d} done", flush=True)

        if model_weights_digest(model) != expected_base_digest:
            model_restoration_exact_match = False
            raise StarbodyIntegrityError(f"Final base weights digest mismatch after evaluating family {fam}.")
        del model, tokenizer, panel_cache
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    outcome_rows.sort(key=lambda r: (FAMILIES.index(r["family"]), r["block"], CELLS.index((r["arm"], r["scale"]))))
    outcomes_path = write_jsonl_lf(out_dir / "outcomes.jsonl", outcome_rows)
    item_level_path = write_json_lf(
        out_dir / "outcomes_item_level.json",
        {
            "schema": "starbody.study_x.item_outcomes.v1",
            "n_items": len(hidden_items),
            "item_ids": [str(r.get("id", i)) for i, r in enumerate(hidden_items)],
            "subjects": [str(r.get("subject", "general")) for r in hidden_items],
            "trajectories": item_level_records,
        },
    )

    eval_finished_utc = utc_now_iso()
    peak_mem_mb = (
        round(float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)), 2)
        if device.type == "cuda"
        else None
    )
    receipt_payload = {
        "schema": "starbody.study_x.eval_receipt.v1",
        "study_id": STUDY_ID,
        "global_lock_sha256": global_lock_sha,
        "global_lock_utc": global_lock_utc,
        "eval_started_utc": eval_started_utc,
        "eval_finished_utc": eval_finished_utc,
        "hidden_panel_sha256": str(cust_payload["hidden_panel_sha256"]),
        "base_weights_digests": base_digests,
        "outcomes_sha256": sha256_file(outcomes_path),
        "item_level_sha256": sha256_file(item_level_path),
        "trajectory_count": int(len(outcome_rows)),
        "nonzero_active_item_evals": int(total_nonzero_item_evals),
        "sham_item_evals": int(total_sham_item_evals),
        "sham_per_item_exact_match": bool(sham_per_item_exact_match),
        "model_restoration_exact_match": bool(model_restoration_exact_match),
        "elapsed_s": round(time.perf_counter() - t0_all, 3),
        "peak_cuda_mem_mb": peak_mem_mb,
    }
    eval_sk = load_role_signing_key(evaluator_priv_dir)
    env = sign_role_envelope(receipt_payload, eval_sk, context=CTX_EVAL_RECEIPT, role="evaluator")
    receipt_path = write_json_lf(out_dir / "evaluator_receipt.json", env)
    return {
        "outcomes_path": str(outcomes_path),
        "item_level_path": str(item_level_path),
        "evaluator_receipt_path": str(receipt_path),
        "evaluator_receipt": receipt_payload,
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    cli = argparse.ArgumentParser(description="Study X Role 5: Clean Post-Lock Evaluator")
    cli.add_argument("--run-root", type=Path, required=True)
    cli.add_argument("--evaluator-priv-dir", type=Path, required=True)
    cli.add_argument("--witness-pub", type=Path, required=True)
    cli.add_argument("--custodian-pub", type=Path, required=True)
    cli.add_argument("--families", nargs="+", choices=FAMILIES, required=True)
    cli.add_argument("--model-specs-json", required=True)
    cli.add_argument("--n-blocks", type=int, required=True)
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--dtype", default="float32")
    cli.add_argument("--batch-size", type=int, default=16)
    cli.add_argument("--local-files-only", action="store_true")
    args = cli.parse_args(argv)

    os.environ["STUDY_X_EVALUATOR_ISOLATED"] = "1"
    import json
    specs = json.loads(args.model_specs_json)
    res = run_post_lock_evaluation(
        run_root=args.run_root,
        evaluator_priv_dir=args.evaluator_priv_dir,
        witness_pub_path=args.witness_pub,
        custodian_pub_path=args.custodian_pub,
        model_specs=specs,
        families=args.families,
        n_blocks=args.n_blocks,
        device_str=args.device,
        dtype_str=args.dtype,
        batch_size=args.batch_size,
        local_files_only=args.local_files_only,
    )
    print(__import__("json").dumps(res["evaluator_receipt"], allow_nan=False))


if __name__ == "__main__":
    main()
