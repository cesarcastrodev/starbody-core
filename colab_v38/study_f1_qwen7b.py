"""
SMP v3.8 Study F1 — Non-Abelian Multi-Policy Interference & Context-Selective Lie Gauge
Composition on Qwen/Qwen2.5-7B-Instruct (GQA Transformer, 4-bit NF4 + float32 compute + float64 cert).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict

import torch

from smp_core import (
    PilotCalibrationGate,
    TwinFreePharmacologicalCertifier,
    enforce_precision_and_seed,
)
from smp_v37_common import score_multitoken_sequence_logprob
from study_f_runner import run_study_f_eval, run_study_f_pilot


STUDY_ID = "SMP_V3_8_STUDY_F1_QWEN7B"
MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"


def run_pilot(out_path: Path, art_dir: Path) -> Dict[str, Any]:
    enforce_precision_and_seed(20261130)
    _ = (PilotCalibrationGate, TwinFreePharmacologicalCertifier, score_multitoken_sequence_logprob)
    return run_study_f_pilot(
        study_id=STUDY_ID,
        model_id=MODEL_ID,
        compute_dtype=torch.float32,
        serving_dtype_label="float32",
        out_path=out_path,
        art_dir=art_dir,
    )


def run_eval(ladder_json: Path, results_dir: Path, art_dir: Path) -> Dict[str, Any]:
    enforce_precision_and_seed(20261130)
    _monitored_keys = ("e_perp", "chi_perp_lockin", TwinFreePharmacologicalCertifier.compute_local_exponents)
    _ = _monitored_keys
    return run_study_f_eval(
        study_id=STUDY_ID,
        model_id=MODEL_ID,
        compute_dtype=torch.float32,
        serving_dtype_label="float32",
        precision_label="nf4_4bit_fp32_compute_fp64_cert",
        ladder_json=ladder_json,
        results_dir=results_dir,
        art_dir=art_dir,
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=("pilot", "eval"), required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--ladder-json", default="")
    p.add_argument("--art-dir", default="/content/study_f1_arts")
    args = p.parse_args()
    if args.phase == "pilot":
        run_pilot(Path(args.output), Path(args.art_dir))
    else:
        run_eval(Path(args.ladder_json), Path(args.output), Path(args.art_dir))


if __name__ == "__main__":
    main()
