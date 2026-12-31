import copy
import json

import pytest
import torch

from experiments.study_ab_morphopotency import run as ab
from experiments.study_ab_morphopotency import probe as probes
from experiments.study_ab_morphopotency.data import split, synthetic, CELLS, digest
from experiments.study_ab_morphopotency.score import summarize
from experiments.study_x_blind_cliff_forecast.study_x_common import TinyStudyXLM, TinyStudyXTokenizer
from starbody.gated_so import apply_constitutional_lora_delta, project_lora_b_nullspace


def test_disjoint_and_outcome_blind():
    corpus = synthetic()
    inputs, held, manifest = split(corpus, 41, False)
    assert len(inputs["probe"]["S"]) == 16 and len(inputs["guard"]) == 8
    for t in ab.TRAITS:
        ids = [
            r["id"]
            for rows in [inputs["probe"][t], inputs["prior"][t], inputs["target"][t], held[t]]
            for r in rows
        ]
        assert len(set(ids)) == len(ids)
    held["S"][0]["pos_choice"] = "changed-outcome"
    new, _, changed = split(corpus, 41, False)
    assert digest(inputs) == digest(new) and manifest != changed


def test_derivative_matches_training_operator():
    rng = torch.Generator().manual_seed(523)

    def rand(*shape):
        return torch.randn(*shape, generator=rng)

    u = torch.linalg.qr(rand(24, 5)).Q
    h, z, test = rand(16, 24), rand(16, 4), rand(16, 24)
    b = torch.zeros(24, 4, requires_grad=True)
    actual = apply_constitutional_lora_delta(
        h, 4 * (z @ project_lora_b_nullspace(b, u).T), max_rel_delta=0.08, preserve_norm=True
    )
    (expected,) = torch.autograd.grad((actual * test).sum(), b)
    estimate = probes.tangent_update(h, z, b)
    assert torch.equal(estimate, h)
    (raw,) = torch.autograd.grad((estimate * test).sum(), b)
    torch.testing.assert_close(project_lora_b_nullspace(raw, u), expected, rtol=2e-5, atol=2e-5)


def test_probe_restores_hooks_on_error():
    inputs, _, _ = split(synthetic(), 7, False)
    model, tok, device = (
        TinyStudyXLM().eval().requires_grad_(False),
        TinyStudyXTokenizer(),
        torch.device("cpu"),
    )
    subspace, _ = probes.protection(model, tok, inputs, device)
    before = ab.c.model_weights_digest(model)
    inputs["guard"][0]["answer_index"] = 700
    with pytest.raises(ValueError, match="Invalid guard"):
        probes.probe(model, tok, device, inputs["probe"]["C"], inputs["guard"], "C", subspace, 7)
    assert ab.c.model_weights_digest(model) == before
    assert all(not m._forward_hooks for m in model.modules())
    assert all(p.grad is None for p in model.parameters())


def test_complete_offline_block_and_resume(tmp_path, monkeypatch):
    def forbidden(*args, **kw):
        raise AssertionError("Unexpected access to target fitting or evaluation")

    with monkeypatch.context() as m:
        original = ab.train

        def train_prior(model, tok, device, rows, trait, subspace, seed, steps):
            assert seed == 20270301 + 10000
            return original(model, tok, device, rows, trait, subspace, seed, steps)

        m.setattr(ab, "evaluate", forbidden)
        m.setattr(ab, "train", train_prior)
        expected = ab.run(tmp_path)
    assert not list(tmp_path.glob("outcome*"))
    lock = ab.c.read_json(tmp_path / "forecast.json")
    assert expected == digest(lock)
    assert len(lock["field"]["samples"]) == len(CELLS) == 9
    assert len(lock["changes"]) == 3
    assert all(len(d["directions"]) == 2 for d in lock["changes"].values())
    with pytest.raises(ValueError, match="digest"):
        ab.run(tmp_path, stage="evaluate", expected="wrong")
    with pytest.raises(ValueError, match="Run inputs"):
        ab.run(tmp_path, seed=8)
    corrupted = copy.deepcopy(lock)
    corrupted["controls"]["stem/T"]["headroom"] = 42
    with pytest.raises(ValueError, match="digest"):
        ab.validate_lock(tmp_path, corrupted, expected)
    result = ab.run(tmp_path, stage="evaluate", expected=expected)
    assert result["mode"] == "synthetic_smoke" and result["paired_comparisons"] == 6
    report = ab.c.read_json(tmp_path / "ab_report.json")
    assert report["forecast_sha256"] == expected and len(report["cells"]) == 9
    with pytest.raises(ValueError, match="incomplete"):
        summarize(lock, {}, expected)
    monkeypatch.setattr(ab, "train", forbidden)
    assert ab.run(tmp_path, stage="evaluate", expected=expected) == result
    outcome = tmp_path / "outcome_stem_T.json"
    changed = ab.c.read_json(outcome)
    changed["result"]["after"]["T"] = 0.8
    outcome.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="Outcome resume mismatch"):
        ab.run(tmp_path, stage="evaluate", expected=expected)
    with (tmp_path / "prior_S.safetensors").open("ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError, match="Prior adapter"):
        ab.run(tmp_path, stage="evaluate", expected=expected)


def test_real_requires_a100(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="A100"):
        ab.run(tmp_path, real=True)


def test_paired_endpoint_and_abstention():
    # The first adapter always helps the target in this fixture. Headroom points the other way.
    lock = {
        "spec": {"mode": "fixture", "family": "test", "seed": 1},
        "controls": {},
        "readings": {},
        "changes": {},
    }
    for state, target in CELLS:
        prior = state != "stem"
        lock["controls"][f"{state}/{target}"] = {
            "headroom": 0.4 if prior else 0.5,
            "raw": None,
            "flipped": None,
            "seconds": 0.1,
        }
        row = dict(
            score=0.4 if prior else 0.1, plasticity=0.4 if prior else 0.2, conflict=0.0 if prior else 0.5
        )
        lock["readings"].setdefault(state, {"directions": {}})["directions"][target] = row
    del lock["readings"]["S"]["directions"]["T"]
    expected = digest(lock)
    results = {}
    for state, target in CELLS:
        k = f"{state}/{target}"
        results[k] = dict(
            cell=k,
            forecast_sha256=expected,
            train_seconds=1.0,
            before=dict(T=0.1, S=0.1, C=0.1, general=0.7),
            after={target: 0.15 if state != "stem" else 0.11, state: 0.1, "general": 0.675},
        )
    summary = summarize(lock, results, expected)["summary"]
    assert summary["coverage"] == pytest.approx(5 / 6)
    assert summary["field_minus_headroom_pp"] == pytest.approx(100 * 5.5 / 6)
    assert summary["rules"]["uniform"]["success"] == 0.5
    assert summary["rules"]["field"]["gain_concordance"] == pytest.approx(5.5 / 6)
    assert summary["conflict_concordance"] is None
    assert summary["probe_to_train_time"] == pytest.approx(0.1)


def test_colab_notebook_is_pinned_and_locks_before_fitting():
    import re
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "experiments/a100/Study_AB_Colab_A100.ipynb"
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    code = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
    for cell in code:
        compile(cell, str(path), "exec")
    assert re.search(r'^PIN = "[a-f0-9]{40}"$', code[0], re.MULTILINE)
    assert "REAL = False" in code[0] and "sentencepiece==0.2.1" in code[0]
    source = "\n".join(code)
    assert (
        source.index('seed,"forecast"')
        < source.index('root/"locks.json"')
        < source.index('seed,"evaluate","--expected"')
    )
