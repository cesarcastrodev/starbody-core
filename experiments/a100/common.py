"""Shared execution controls for the Colab studies."""

import json
import os
import subprocess
import time

import numpy as np
import torch

from experiments.study_x_blind_cliff_forecast import study_x_common as c


def save(path, doc):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, allow_nan=False, sort_keys=True, indent=2) + "\n")
    os.replace(tmp, path)


def freeze(path, doc):
    if path.exists():
        if c.read_json(path) != doc:
            raise ValueError(f"Run inputs changed at {path}. Use a fresh directory.")
    else:
        save(path, doc)


def runtime(real):
    if real:
        if not torch.cuda.is_available() or "A100" not in torch.cuda.get_device_name():
            raise RuntimeError("Select an NVIDIA A100 runtime or use offline smoke mode.")
        return torch.device("cuda"), "bfloat16"
    return torch.device("cpu"), "float32"


def runtime_spec(real):
    """Hardware-class spec locked across multi-session Colab A100 resumes."""
    _, dtype = runtime(real)
    return {
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "dtype": dtype,
        "accelerator": "NVIDIA_A100" if real else "cpu",
        "mode": "exploratory" if real else "synthetic_smoke",
    }


def provenance(real):
    device, dtype = runtime(real)
    return {
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "torch": str(torch.__version__),
        "dtype": dtype,
        "hardware": torch.cuda.get_device_name() if real else str(device),
        "mode": "exploratory" if real else "synthetic_smoke",
    }


def models(root, families, real):
    if not real:
        tiny = root / "tiny"
        if not tiny.exists():
            c.create_tiny_synthetic_model_dir(tiny)
        return {f: "tiny_synthetic:" + str(tiny) for f in families}
    from huggingface_hub import model_info, snapshot_download

    path = root / "revisions.json"
    if not path.exists():
        save(path, {f: model_info(c.MODEL_IDS[f]).sha for f in families})
    revisions = c.read_json(path)
    return {
        f: snapshot_download(
            c.MODEL_IDS[f],
            revision=revisions[f],
            allow_patterns=["*.json", "*.model", "*.txt", "*.jinja", "model*.safetensors"],
            ignore_patterns=["original/*"],
        )
        for f in families
    }


def timed(fn, device):
    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    sync()
    start = time.perf_counter()
    result = fn()
    sync()
    return result, time.perf_counter() - start


def metrics(seconds, rows=1):
    return {
        "samples": len(seconds),
        "median_ms": 1000 * float(np.median(seconds)),
        "p95_ms": 1000 * float(np.percentile(seconds, 95)),
        "rows_per_second": rows * len(seconds) / sum(seconds),
        "seconds": sum(seconds),
        "elapsed_hours": sum(seconds) / 3600,
    }


def arc(real, size, seed):
    """ARC Challenge validation, independent of the MMLU-Pro outcome panel."""
    if not real:
        return [
            {
                "id": str(i),
                "question": f"Fixture {i} plus one?",
                "options": [str(i + 1), str(i + 2)],
                "answer_index": 0,
            }
            for i in range(size)
        ]
    from datasets import load_dataset

    data = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="validation").shuffle(seed=seed)
    rows = []
    for r in data:
        options = r["choices"]
        rows.append(
            {
                "id": r["id"],
                "question": r["question"],
                "options": options["text"],
                "answer_index": options["label"].index(r["answerKey"]),
            }
        )
        if len(rows) == size:
            return rows
    raise ValueError("Insufficient ARC panel")


def judgment(sk, pk):
    """Fixed synthetic anchor chart, independent of capability observations."""
    import starbody as sb

    eye = torch.eye(32, dtype=torch.float64)
    anchor = sb.fit_perceptual_anchor_set(
        lineage_id="study",
        medium="model_control",
        curator_id="Research Reviewer",
        crafted_anchors=eye[:4],
        slop_anchors=eye[4:8],
        chaos_anchors=eye[8:12],
        signing_key=sk,
        min_impedance_floor=0.70,
    )
    return sb.ApexJudgmentLayers.default_stack(anchors={"study": anchor}, public_keys={"study": pk})
