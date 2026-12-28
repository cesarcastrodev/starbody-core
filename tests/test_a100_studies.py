import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from experiments.a100 import aa, common, x2, z
from starbody import get_domain_profile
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


def test_x2_pilot_fit_uses_10pp_with_positive_weights():
    assert x2.FIT_THRESHOLD_PP == 10.0
    fitted = x2.fit()
    assert set(fitted) == {"drift_only", "augmented"}
    for params in fitted.values():
        assert params["fit_threshold_pp"] == 10.0
        assert all(w > 0.0 for w in params["beta"][1:])


def test_runtime_spec_allows_a100_variant_resume(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "NVIDIA A100-SXM4-40GB")
    spec_40 = common.runtime_spec(True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "NVIDIA A100-SXM4-80GB")
    spec_80 = common.runtime_spec(True)
    assert spec_40 == spec_80
    assert spec_40["accelerator"] == "NVIDIA_A100"
    assert spec_40["dtype"] == "bfloat16"


def test_z_sentinel_discretization_and_haptic_depths():
    cap = get_domain_profile("robotics").counterfactual_drop_cap
    assert z.REAL_SENTINEL_ITEMS == 64
    assert 1.0 / z.REAL_SENTINEL_ITEMS <= cap < 2.0 / z.REAL_SENTINEL_ITEMS
    assert z.haptic_layer_indices(True) is None
    assert z.haptic_layer_indices(False) == (1, 3)


def test_a100_notebooks_valid_json_and_matching_pin():
    nb_dir = Path(__file__).resolve().parents[1] / "experiments" / "a100"
    pins = set()
    for name in (
        "Study_X2_Colab_A100.ipynb",
        "Study_Z_Colab_A100.ipynb",
        "Study_AA_Colab_A100.ipynb",
    ):
        nb = json.loads((nb_dir / name).read_text(encoding="utf-8"))
        src = "\n".join("".join(cell.get("source", [])) for cell in nb["cells"])
        match = re.search(r'^PIN = "([0-9a-f]{40})"$', src, flags=re.MULTILINE)
        assert match is not None, f"Missing 40-hex PIN in {name}"
        assert "--without-pip" in src, f"Missing --without-pip venv setup in {name}"
        assert '"--python",py,"install"' in src, f"Missing pip --python install in {name}"
        assert "protobuf==7.37.1" in src, f"Missing protobuf pin in {name}"
        assert "sentencepiece==0.2.3" in src, f"Missing sentencepiece pin in {name}"
        assert "stderr=subprocess.STDOUT" in src, f"Missing streaming invoke in {name}"
        pins.add(match.group(1))
    assert len(pins) == 1, f"Mismatched notebook PINs: {pins}"
