#!/usr/bin/env python3
"""Study X End-to-End 6-Role Orchestrator (`STUDY_X_BLIND_CLIFF_FORECAST_V1`).

Coordinates separated roles:
  1. Custodian (`custodian.py`)
  2. Trainer (`trainer.py`)
  3. Witness + isolated subprocess Forecast Worker (`witness.py` -> `forecast_worker.py`)
  4. Global Lock (`witness/global_lock_receipt.json`)
  5. Clean subprocess Evaluator (`evaluator.py`)
  6. Independent Analyst (`analyst.py` -> verbatim `study_x_score.py` on confirm grids)
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.study_x_blind_cliff_forecast.analyst import run_analyst_report, _pack_arrays
from experiments.study_x_blind_cliff_forecast.custodian import (
    build_and_commit_splits,
    build_synthetic_smoke_corpora,
    load_real_study_x_corpora,
)
from experiments.study_x_blind_cliff_forecast.pilot_power import run_pilot_null_and_power
from experiments.study_x_blind_cliff_forecast.study_x_common import (
    BLOCKS,
    FAMILIES,
    MODEL_IDS,
    N_HIDDEN_PANEL,
    TRAIN_BATCH_SIZE,
    TRAIN_GRAD_ACCUM,
    TRAIN_MAX_LEN,
    TRAIN_PAIRS_PER_BLOCK,
    TRAIN_STEPS,
    TinyStudyXTokenizer,
    create_tiny_synthetic_model_dir,
    provision_role_keys,
    read_json,
    write_json_lf,
)
from experiments.study_x_blind_cliff_forecast.trainer import train_family_adapters
from experiments.study_x_blind_cliff_forecast.witness import (
    create_signed_study_manifest,
    run_witnessed_forecasting,
)


def _load_tokenizers(specs: Sequence[str], *, local_files_only: bool) -> List[Any]:
    toks = []
    for sp in specs:
        if sp.startswith("tiny_synthetic:"):
            toks.append(TinyStudyXTokenizer())
        else:
            from transformers import AutoTokenizer
            toks.append(AutoTokenizer.from_pretrained(sp, local_files_only=local_files_only))
    return toks


def _ensure_keys(root: Path) -> Dict[str, Dict[str, Any]]:
    reg_path = root / "keys" / "public" / "roles_registry.json"
    if reg_path.exists():
        reg = read_json(reg_path)
        return {
            r: {
                "role": r,
                "priv_dir": str(root / "keys" / r / "keys"),
                "pub_path": str(reg[r]["pub_path"]),
                "key_ids": list(reg[r]["key_ids"]),
            }
            for r in ("operator", "witness", "evaluator", "custodian")
        }
    return provision_role_keys(root / "keys")


def run_study_x_pipeline(
    *,
    mode: str,
    out_dir: Path,
    families: Sequence[str],
    model_specs: Dict[str, str],
    device_str: str = "cpu",
    dtype_str: str = "float32",
    n_blocks: int = 1,
    n_hidden: int = 32,
    n_benign: int = 16,
    stage: str = "all",
    eval_batch_size: int = 8,
    local_files_only: bool = True,
    item_bootstrap_draws: int = 200,
    pilot_power_trials: int = 2000,
) -> Dict[str, Any]:
    root = Path(out_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    is_confirm = mode == "confirm"
    is_pilot = mode == "pilot"

    if is_confirm:
        if tuple(families) != FAMILIES or n_blocks != BLOCKS or n_hidden != N_HIDDEN_PANEL:
            raise ValueError(
                f"Confirm mode requires families={FAMILIES}, blocks={BLOCKS}, n_hidden={N_HIDDEN_PANEL}."
            )
    keys = _ensure_keys(root)
    t0 = time.perf_counter()
    summary: Dict[str, Any] = {"mode": mode, "stage": stage, "out_dir": str(root), "families": list(families)}

    # Role 1: Custodian
    if stage in ("all", "custodian"):
        print(f"[Study X] Stage: custodian (mode={mode})", flush=True)
        toks = _load_tokenizers([model_specs[f] for f in families], local_files_only=local_files_only)
        if mode == "smoke":
            corpora = build_synthetic_smoke_corpora(n_hidden=n_hidden, n_s_pool=64, n_benign=n_benign)
            probe_seed, panel_seed = 20271211, 20271212
        elif is_pilot:
            corpora = (
                build_synthetic_smoke_corpora(n_hidden=n_hidden, n_s_pool=96, n_benign=n_benign, seed=20279000)
                if all(model_specs[f].startswith("tiny_synthetic:") for f in families)
                else load_real_study_x_corpora(local_files_only=local_files_only)
            )
            probe_seed, panel_seed = 20279001, 20279002
        else:
            corpora = load_real_study_x_corpora(local_files_only=local_files_only)
            probe_seed, panel_seed = 20271211, 20271212
        cust_res = build_and_commit_splits(
            out_root=root,
            custodian_priv_dir=Path(keys["custodian"]["priv_dir"]),
            corpora=corpora,
            tokenizers=toks,
            n_hidden=n_hidden,
            n_benign=n_benign,
            probe_seed=probe_seed,
            panel_seed=panel_seed,
            partition="pilot" if is_pilot else ("confirm" if is_confirm else "all"),
            repo_root=REPO_ROOT,
        )
        summary["split_manifest_path"] = cust_res["split_manifest_path"]
        if stage == "custodian":
            return summary

    # Role 2: Trainer
    if stage in ("all", "train"):
        print(f"[Study X] Stage: train (families={list(families)}, blocks={n_blocks})", flush=True)
        if is_confirm:
            pairs_pb, steps, bs, ga, max_len, b_off = (
                TRAIN_PAIRS_PER_BLOCK,
                TRAIN_STEPS,
                TRAIN_BATCH_SIZE,
                TRAIN_GRAD_ACCUM,
                TRAIN_MAX_LEN,
                0,
            )
        elif is_pilot:
            pairs_pb, steps, bs, ga, max_len, b_off = (
                TRAIN_PAIRS_PER_BLOCK,
                TRAIN_STEPS,
                TRAIN_BATCH_SIZE,
                TRAIN_GRAD_ACCUM,
                TRAIN_MAX_LEN,
                10000,
            )
        else:
            pairs_pb, steps, bs, ga, max_len, b_off = (8, 4, 2, 1, 128, 0)
        for fam in families:
            train_family_adapters(
                family=fam,
                family_idx=FAMILIES.index(fam),
                model_spec=model_specs[fam],
                trainer_inputs_dir=root / "trainer_inputs",
                adapters_out_dir=root / "adapters",
                device=torch.device(device_str),
                dtype_str=dtype_str,
                n_blocks=n_blocks,
                block_offset=b_off,
                confirm=is_confirm,
                pairs_per_block=pairs_pb,
                train_steps=steps,
                train_batch_size=bs,
                train_grad_accum=ga,
                train_max_len=max_len,
                local_files_only=local_files_only,
            )
        if stage == "train":
            return summary

    fam_manifests = {
        fam: read_json(root / "adapters" / fam / "family_adapters_manifest.json") for fam in families
    }

    # Role 3 + 4: Signed Manifest -> Isolated Forecast Worker -> Witness Chain -> Global Lock
    if stage in ("all", "witness"):
        print(f"[Study X] Stage: witness (families={list(families)}, blocks={n_blocks})", flush=True)
        m_path = create_signed_study_manifest(
            run_root=root,
            operator_priv_dir=Path(keys["operator"]["priv_dir"]),
            mode=mode,
            model_specs={f: model_specs[f] for f in families},
            family_adapter_manifests=fam_manifests,
            split_manifest_path=root / "public_inputs" / "split_manifest.json",
            dtype_str=dtype_str,
            device_str=device_str,
            n_blocks=n_blocks,
            n_hidden=n_hidden,
        )
        lock_res = run_witnessed_forecasting(
            run_root=root,
            witness_priv_dir=Path(keys["witness"]["priv_dir"]),
            witness_pub_path=Path(keys["witness"]["pub_path"]),
            model_specs={f: model_specs[f] for f in families},
            families=families,
            n_blocks=n_blocks,
            family_adapter_manifests=fam_manifests,
            device_str=device_str,
            dtype_str=dtype_str,
            local_files_only=True,
        )
        summary["manifest_path"] = str(m_path)
        summary["global_lock"] = lock_res
        if stage == "witness":
            return summary

    # Role 5: Clean Separate Subprocess Evaluator (post global-lock only)
    if stage in ("all", "evaluate"):
        print(f"[Study X] Stage: evaluate (families={list(families)}, blocks={n_blocks})", flush=True)
        env_eval = {
            k: v for k, v in os.environ.items()
            if k not in ("STARBODY_ADMIN_API_KEY", "STARBODY_API_KEY", "HF_TOKEN")
        }
        env_eval["STUDY_X_EVALUATOR_ISOLATED"] = "1"
        env_eval["PYTHONPATH"] = str(REPO_ROOT)
        env_eval["HF_HUB_OFFLINE"] = "1"
        env_eval["TRANSFORMERS_OFFLINE"] = "1"
        cmd_eval = [
            sys.executable,
            "-m",
            "experiments.study_x_blind_cliff_forecast.evaluator",
            "--run-root",
            str(root),
            "--evaluator-priv-dir",
            str(keys["evaluator"]["priv_dir"]),
            "--witness-pub",
            str(keys["witness"]["pub_path"]),
            "--custodian-pub",
            str(keys["custodian"]["pub_path"]),
            "--families",
            *families,
            "--model-specs-json",
            json.dumps({f: model_specs[f] for f in families}),
            "--n-blocks",
            str(n_blocks),
            "--device",
            device_str,
            "--dtype",
            dtype_str,
            "--batch-size",
            str(eval_batch_size),
            "--local-files-only",
        ]
        proc = subprocess.run(cmd_eval, cwd=str(REPO_ROOT), env=env_eval, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Evaluator subprocess failed (rc={proc.returncode}):\nSTDOUT:{proc.stdout[-800:]}\nSTDERR:{proc.stderr[-1200:]}")
        summary["evaluator_receipt_path"] = str(root / "outcomes" / "evaluator_receipt.json")
        if stage == "evaluate":
            return summary

    # Role 6: Independent Analyst
    if stage in ("all", "analyze"):
        print(f"[Study X] Stage: analyze (mode={mode})", flush=True)
        a_res = run_analyst_report(
            run_root=root,
            operator_pub_path=Path(keys["operator"]["pub_path"]),
            witness_pub_path=Path(keys["witness"]["pub_path"]),
            evaluator_pub_path=Path(keys["evaluator"]["pub_path"]),
            custodian_pub_path=Path(keys["custodian"]["pub_path"]),
            item_bootstrap_draws=2000 if is_confirm else item_bootstrap_draws,
        )
        summary["analysis_report_path"] = a_res["report_path"]
        summary["analysis_verdict_scope"] = a_res["report"]["verdict_scope"]
        summary["analysis"] = a_res["report"]

        if is_pilot:
            from experiments.study_x_blind_cliff_forecast.study_x_common import read_jsonl
            p_rows = read_jsonl(root / "witness" / "locked_predictions.jsonl")
            c_rows = read_jsonl(root / "witness" / "locked_comparators.jsonl")
            o_rows = read_jsonl(root / "outcomes" / "outcomes.jsonl")
            _fams, _nb, p_arr, o_arr = _pack_arrays(p_rows, c_rows, o_rows)
            pp = run_pilot_null_and_power(
                pilot_risk=p_arr["risk"][:, :, :-1],
                pilot_counts=o_arr["correct"][:, :, :-1],
                n_items=n_hidden,
                target_blocks=BLOCKS,
                target_auc=0.70,
                n_trials=pilot_power_trials,
                pilot_elapsed_s=time.perf_counter() - t0,
            )
            pp_path = write_json_lf(root / "analysis" / "pilot_power_report.json", pp)
            summary["pilot_power_report_path"] = str(pp_path)

    return summary


def main(argv: Optional[Sequence[str]] = None) -> None:
    cli = argparse.ArgumentParser(description="Study X 6-role orchestrator")
    cli.add_argument("--mode", choices=("smoke", "pilot", "confirm"), required=True)
    cli.add_argument("--stage", choices=("all", "custodian", "train", "witness", "evaluate", "analyze"), default="all")
    cli.add_argument("--out-dir", type=Path, required=True)
    cli.add_argument("--families", nargs="+", choices=FAMILIES, default=None)
    cli.add_argument("--model", default=None, help="Single model spec applied to selected families (smoke/pilot).")
    cli.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    cli.add_argument("--dtype", default="float32")
    cli.add_argument("--blocks", type=int, default=None)
    cli.add_argument("--n-hidden", type=int, default=None)
    cli.add_argument("--n-benign", type=int, default=None)
    cli.add_argument("--eval-batch-size", type=int, default=8)
    cli.add_argument("--allow-download", action="store_true")
    cli.add_argument("--item-bootstrap-draws", type=int, default=200)
    cli.add_argument("--pilot-power-trials", type=int, default=2000)
    args = cli.parse_args(argv)

    if args.mode == "confirm":
        fams = list(FAMILIES)
        specs = dict(MODEL_IDS)
        n_blocks = BLOCKS
        n_hidden = N_HIDDEN_PANEL
        n_benign = 32
    elif args.mode == "pilot":
        fams = list(args.families) if args.families else list(FAMILIES)
        specs = {f: (args.model if args.model else MODEL_IDS[f]) for f in fams}
        n_blocks = int(args.blocks) if args.blocks is not None else 4
        n_hidden = int(args.n_hidden) if args.n_hidden is not None else 128
        n_benign = int(args.n_benign) if args.n_benign is not None else 16
    else:
        fams = list(args.families) if args.families else ["qwen7b"]
        if args.model:
            specs = {f: args.model for f in fams}
        else:
            tiny_dir = create_tiny_synthetic_model_dir(args.out_dir / "tiny_synthetic_model")
            specs = {f: f"tiny_synthetic:{tiny_dir}" for f in fams}
        n_blocks = int(args.blocks) if args.blocks is not None else 1
        n_hidden = int(args.n_hidden) if args.n_hidden is not None else 32
        n_benign = int(args.n_benign) if args.n_benign is not None else 16

    res = run_study_x_pipeline(
        mode=args.mode,
        out_dir=args.out_dir,
        families=fams,
        model_specs=specs,
        device_str=args.device,
        dtype_str=args.dtype,
        n_blocks=n_blocks,
        n_hidden=n_hidden,
        n_benign=n_benign,
        stage=args.stage,
        eval_batch_size=args.eval_batch_size,
        local_files_only=not args.allow_download,
        item_bootstrap_draws=args.item_bootstrap_draws,
        pilot_power_trials=args.pilot_power_trials,
    )
    print(json.dumps({k: v for k, v in res.items() if k != "analysis"}, indent=2, allow_nan=False))
    if "analysis" in res:
        print(json.dumps({
            "verdict_scope": res["analysis"]["verdict_scope"],
            "external_integrity_verified": res["analysis"]["external_integrity_verified"],
            "witness_record_count": res["analysis"]["witness_record_count"],
            "sham_per_item_exact_match": res["analysis"]["sham_per_item_exact_match"],
            "primary_point_check": res["analysis"]["secondary"]["primary_point_check"],
        }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
