"""Colab L4 execution driver for SMP v5.4 Study M Phase-II Confirmatory (UH1-UH5 + PC)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

REPO_DIR = Path(__file__).resolve().parents[2]
os.chdir(str(REPO_DIR))
for _p in (str(REPO_DIR), str(REPO_DIR / "experiments")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _ensure_deps() -> None:
    pkgs = []
    for mod_name, pip_name in (
        ("matplotlib", "matplotlib"),
        ("transformers", "transformers"),
        ("accelerate", "accelerate"),
        ("safetensors", "safetensors"),
        ("einops", "einops"),
    ):
        try:
            __import__(mod_name)
        except ImportError:
            pkgs.append(pip_name)
    if pkgs:
        print("[Colab-Driver] Installing missing packages:", pkgs, flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", ".", "--no-deps"], check=True)


def main() -> int:
    _ensure_deps()
    import torch
    from smp_core import enforce_precision_and_seed
    from starbody.ledger import StarbodyLedger
    from colab_v54.holistic_corpora import assert_corpora_disjoint
    from colab_v54.study_m_holistic_manifold import STUDY_ID, compute_runner_sha256

    enforce_precision_and_seed(20261208)
    print(f"PyTorch: {torch.__version__} | CUDA: {torch.cuda.is_available()}", flush=True)
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(
            f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {props.total_memory / (1024 ** 3):.2f} GB",
            flush=True,
        )
    print(f"allow_tf32={torch.backends.cuda.matmul.allow_tf32}", flush=True)

    disjoint = assert_corpora_disjoint(24)
    assert disjoint["disjoint_ok"] is True and disjoint["overlap_count"] == 0, disjoint

    prereg = json.loads((REPO_DIR / "experiments/colab_v54/prereg_study_m_template.json").read_text(encoding="utf-8"))
    actual_sha = compute_runner_sha256()
    assert actual_sha == prereg["runner_sha256"], f"SHA mismatch: {actual_sha} != {prereg['runner_sha256']}"
    print(f"Pre-reg SHA verified: {actual_sha}", flush=True)

    ledger = StarbodyLedger(REPO_DIR / "ledger_smp_v1.json")
    v_check = ledger.verify_chain()
    assert v_check["chain_ok"] is True, v_check
    entries = ledger.load_entries()
    assert any(
        e.get("index") == 88 and e.get("entry_type") == "SEALED_PREDICTION" and e.get("study_id") == STUDY_ID
        for e in entries
    ), "Missing sealed prediction #88 for Study M v2"
    print(f"Ledger chain verified: {v_check['num_entries']} entries (head={v_check['head_index']})", flush=True)

    out_dir = Path("/content/drive/MyDrive/Colab Notebooks/starbody_v54_study_m/phase2_v2_out")
    out_dir.mkdir(parents=True, exist_ok=True)

    conf_cmd = [
        sys.executable,
        "-u",
        "experiments/colab_v54/study_m_holistic_manifold.py",
        "--mode",
        "confirmatory",
        "--parts",
        "uh1,uh2,uh3,uh4,uh5",
        "--calibrated-ec50",
        "0.125",
        "--bootstrap-samples",
        "2000",
        "--output-dir",
        str(out_dir),
    ]
    print("[Colab-Driver] Starting Study M Phase-II Confirmatory...", flush=True)
    proc = subprocess.Popen(
        conf_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Phase-II Confirmatory runner exited with code {rc}")
    print("PHASE2_CONFIRMATORY_DONE", flush=True)

    verdict_path = out_dir / "study_m_verdict.json"
    verdict_text = verdict_path.read_text(encoding="utf-8")
    verdict_payload = json.loads(verdict_text)

    backup_ledger_path = out_dir / "ledger_smp_v1.json"
    shutil.copy2(REPO_DIR / "ledger_smp_v1.json", backup_ledger_path)
    backup_ledger = StarbodyLedger(backup_ledger_path)
    v_entry = backup_ledger.append_entry("RUN_VERDICT", STUDY_ID, verdict_payload)
    post_check = backup_ledger.verify_chain()
    assert post_check["chain_ok"] is True, post_check
    print(
        f"Recorded RUN_VERDICT #{v_entry['index']} -> overall={verdict_payload['overall_study_verdict']} "
        f"| chain_ok={post_check['chain_ok']}",
        flush=True,
    )

    fig_out = out_dir / "fig_v54_studyM_holistic_manifold.png"
    subprocess.run(
        [
            sys.executable,
            "experiments/colab_v54/plot_v54_studyM.py",
            "--input",
            str(verdict_path),
            "--output",
            str(fig_out),
            "--dpi",
            "200",
        ],
        check=True,
    )
    print(f"Rendered 5-panel figure: {fig_out}", flush=True)
    print("=== STUDY_M_VERDICT_START ===", flush=True)
    print(verdict_text, flush=True)
    print("=== STUDY_M_VERDICT_END ===", flush=True)
    print("PHASE2_ALL_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
