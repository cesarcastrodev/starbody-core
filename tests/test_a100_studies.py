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
        assert "sentencepiece==0.2.1" in src, f"Missing sentencepiece==0.2.1 pin in {name}"
        assert "stderr=subprocess.STDOUT" in src, f"Missing streaming invoke in {name}"
        pins.add(match.group(1))
    assert len(pins) == 1, f"Mismatched notebook PINs: {pins}"


def test_archived_studies_x2_and_z_dev01_integrity():
    import hashlib

    results_dir = Path(__file__).resolve().parents[1] / "experiments" / "a100" / "results" / "dev01"
    sums_path = results_dir / "SHA256SUMS.txt"
    assert sums_path.is_file()
    raw_sums = sums_path.read_bytes()
    assert b"\r\n" not in raw_sums, "SHA256SUMS.txt must use LF line endings."

    entries = [line.strip().split(None, 1) for line in raw_sums.decode("utf-8").splitlines() if line.strip()]
    assert len(entries) == 3
    names = {name.strip() for _, name in entries}
    assert names == {"SUMMARY.md", "x2_report.json", "z_report.json"}
    for expected_hex, rel_name in entries:
        fp = results_dir / rel_name.strip()
        assert fp.is_file(), f"Missing archived file: {fp}"
        assert hashlib.sha256(fp.read_bytes()).hexdigest() == expected_hex.lower()

    for bad_pat in ("*.pem", "*.seed", "*.key", "*.log"):
        assert list(results_dir.rglob(bad_pat)) == [], f"Forbidden file matched {bad_pat}"

    expected_lock = "5120cdf3bb8c0f9f6aeb90036645594ca55a9d0db76a4c0d915febc3c6ff6bd5"
    expected_commit = "fd0ebbf3e7c8293cdda597485990142903c209d2"
    x2_txt = (results_dir / "x2_report.json").read_text(encoding="utf-8")
    z_txt = (results_dir / "z_report.json").read_text(encoding="utf-8")
    for tok in ("private", "/content/drive", "hf_token"):
        assert tok not in x2_txt.lower(), f"Forbidden token {tok!r} in x2_report.json"
        assert tok not in z_txt.lower(), f"Forbidden token {tok!r} in z_report.json"

    x2_doc = json.loads(x2_txt)
    z_doc = json.loads(z_txt)
    assert x2_doc["lock_sha256"] == z_doc["config"]["lock"] == expected_lock
    assert x2_doc["runtime"]["commit"] == expected_commit
    assert z_doc["runtime_observed"]["commit"] == expected_commit
    assert z_doc["complete"] is True
    assert set(z_doc["results"]) == {"qwen7b", "llama8b", "mistral7b"}
    assert set(x2_doc["results"]) == {"pooled", "qwen7b", "llama8b", "mistral7b"}

    pooled = x2_doc["results"]["pooled"]
    assert len(pooled) == 3
    for row in pooled:
        assert row["comparison"]["valid_draws"] == 10000
        assert row["drift_only_auc"] > row["augmented_auc"]

    for fam, policies in z_doc["results"].items():
        for pol in ("no_sentinel", "always", "lazy", "audited"):
            sham_halts = sum(
                1 for tr in policies[pol]["trajectories"] if tr["index"][1] == 8 and tr["first_halt"] is not None
            )
            assert sham_halts == 0, f"{fam}/{pol} halted on sham"
        assert policies["lazy"]["pilot_screen"] == "fail"
        assert policies["audited"]["pilot_screen"] == "fail"
