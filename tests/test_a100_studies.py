import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from experiments.a100 import aa, x2, z
from starbody.prehension import _current_token_mask, pool_last_valid_token


def test_decode_mask_uses_only_current_tokens():
    mask = torch.tensor([[0, 1, 1, 0], [1, 1, 0, 1]])
    args = {"input_ids": torch.ones(2, 1), "attention_mask": mask, "past_key_values": object()}
    assert torch.equal(_current_token_mask((), args), mask[:, -1:])
    args["cache_position"] = torch.tensor([2])
    assert torch.equal(_current_token_mask((), args), mask[:, 2:3])
    args["past_key_values"] = None
    with pytest.raises(ValueError, match="token_mask shape"):
        pool_last_valid_token(torch.ones(2, 1, 4), token_mask=_current_token_mask((), args))


def test_a100_only_and_external_review(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="A100"):
        aa.run(tmp_path / "no_gpu", real=True)
    monkeypatch.setattr(aa, "runtime", lambda _: (torch.device("cpu"), "float32"))
    with pytest.raises(ValueError, match="external reviewer"):
        aa.run(tmp_path / "no_keys", real=True)


def test_z_distinguishes_alarms_and_interventions():
    counts = np.array([[[100, 100, 97, 96, 94, 93, 92, 91]]])
    row = {"step": 1, "seconds": 0.1, "tier": "quiet", "halt": False, "drop": None, "audit": False}
    rec = {
        "index": [0, 0],
        "cap": 0.05,
        "no_sentinel": [row],
        "always": [dict(row, drop=0.20)],
        "lazy": [row],
        "audited": [dict(row, drop=0.20, audit=True, tier="red", halt=True)],
    }
    result = z.summarize([rec], counts, 100)
    assert result["always"]["calls"] == 1 and result["always"]["changed_by_sentinel"] == 0
    assert result["audited"]["changed_by_sentinel"] == 1 and result["audited"]["missed"] == 0
    assert result["lazy"]["missed"] == 1


def test_offline_studies_and_lock_tampering(tmp_path):
    root = tmp_path / "x2"

    def execute(module, *args):
        subprocess.run(
            [sys.executable, "-m", "experiments.a100." + module, *map(str, args)],
            cwd=Path(__file__).resolve().parents[1],
            check=True,
            timeout=300,
            env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", HF_HUB_OFFLINE="1"),
        )

    execute("x2", root, "--stage", "lock")
    assert not (root / "outcomes").exists()
    with pytest.raises(ValueError, match="digest"):
        x2.run(root, stage="evaluate", digest="wrong")
    digest = x2.c.sha256_file(root / "x2_lock.json")
    execute("x2", root, "--stage", "evaluate", "--digest", digest)
    assert x2.c.read_json(root / "x2_report.json")["lock_sha256"] == digest
    execute("z", root)
    assert x2.c.read_json(root / "z/z_report.json")["complete"]
    with (root / x2.COMP).open("a") as f:
        f.write(" ")
    with pytest.raises(ValueError, match="Locked input"):
        x2.verified(root)
    execute("aa", tmp_path / "aa")
    report = x2.c.read_json(tmp_path / "aa/aa_report.json")
    assert report["exact_exit"] and report["replay_blocked"] and report["serving"]["stream_halted"]


def test_matched_event_results_and_fixed_thresholds():
    cfg = {
        "families": ["tiny"],
        "items": 100,
        "fit": {"augmented": {"threshold": 0.7}, "drift_only": {"threshold": 0.7}},
    }
    counts = np.full((1, 4, 9, 8), 100)
    counts[:, 0, :8, 2:] = 96
    hi = np.zeros((1, 4, 9, 7))
    hi[:, 0, :8, 1] = 1.0
    raw = {"risk": hi, "final": hi, "geom_drift": 1 - hi}
    report = x2.summarize(cfg, raw, counts, {"augmented": hi, "drift_only": 1 - hi})
    primary = report["pooled"][0]
    assert primary["augmented_auc"] == 1.0 and primary["drift_only_auc"] == 0.0
    assert primary["comparison"]["block_ci95"] is None
    assert primary["status"] == "inconclusive"
    assert primary["augmented"] == {"next_step_recall": 1.0, "stable_interrupted": 0.0}
    assert report["pooled"][1]["events"] == 0
