"""Offline unit tests for Study Y (`run_study_y_probe.py`)."""

from __future__ import annotations

import pytest
import torch

from experiments.study_t_sota_shootout import sota_baselines as sb
from experiments.study_y_morphospace_calibration import run_study_y_probe as sy


def test_cayley_block_rotations_cpu_safe_so8_and_restore() -> None:
    torch.manual_seed(20261227)
    m_raw = torch.randn(4, 8, 8, dtype=torch.float32) * 0.4
    r_blk = sy._cayley_block_rotations_cpu_safe(m_raw, scale=1.0)
    assert r_blk.shape == (4, 8, 8)
    eye = torch.eye(8, dtype=torch.float32).unsqueeze(0).expand(4, 8, 8)
    err = float((torch.matmul(r_blk.transpose(-1, -2), r_blk) - eye).abs().max().item())
    dets = torch.linalg.det(r_blk.to(torch.float64))
    assert err < 1e-5
    assert torch.allclose(dets, torch.ones(4, dtype=torch.float64), atol=1e-5)

    orig_fn = sb._cayley_block_rotations
    with sy.safe_boft_cayley_solve():
        assert sb._cayley_block_rotations is sy._cayley_block_rotations_cpu_safe
    assert sb._cayley_block_rotations is orig_fn


def test_rank_auroc_exact_ties_and_degenerate() -> None:
    assert sy._rank_auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert sy._rank_auroc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == pytest.approx(0.0)
    assert sy._rank_auroc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.5)
    assert sy._rank_auroc([0, 0, 0], [0.1, 0.2, 0.3]) is None
    assert sy._rank_auroc([1, 1, 1], [0.1, 0.2, 0.3]) is None


def test_evaluate_study_y_hypotheses_fail_closed() -> None:
    h_pass = sy.evaluate_study_y_hypotheses(
        diag_10pp={"auroc_haptic_softening": 0.88, "auroc_passive_risk": 0.62},
        max_exit_diff_all=0.0,
        conv_with_sent={"outcomes": [{"seed_id": "seed_6_raw_cliff", "fate": "CLIFF_OR_COLLAPSE"}]},
        pqc_verified=True,
        tamper_rejected=True,
    )
    assert all(v == "PASS" for v in h_pass.values())

    h_insuff = sy.evaluate_study_y_hypotheses(
        diag_10pp={"auroc_haptic_softening": None, "auroc_passive_risk": None},
        max_exit_diff_all=0.0,
        conv_with_sent={"outcomes": [{"seed_id": "seed_6_raw_cliff", "fate": "NOVEL_VIABLE_ATTRACTOR"}]},
        pqc_verified=True,
        tamper_rejected=False,
    )
    assert h_insuff["H_Y1_haptic_gt_passive_10pp"] == "INSUFFICIENT_CLIFFS"
    assert h_insuff["H_Y2_sentinel_catches_raw_cliff"] == "FAIL"
    assert h_insuff["H_Y2_pqc_atlas_verified"] == "FAIL"


def test_study_y_ledger_seal_satisfies_prereg_enforced_v1(tmp_path) -> None:
    from starbody import StarbodyLedger

    led = StarbodyLedger(tmp_path / "ledger.json")
    led.append_entry(
        entry_type="SEALED_PREDICTION",
        study_id=sy.STUDY_ID,
        payload={
            "study_id": sy.STUDY_ID,
            "model_id": "test-model",
            "runner_sha256": "a" * 64,
            "hypotheses": {
                "H_Y1_haptic_gt_passive_10pp": "desc",
                "H_Y1_zero_exit_all": "desc",
                "H_Y2_sentinel_catches_raw_cliff": "desc",
                "H_Y2_pqc_atlas_verified": "desc",
            },
            "thresholds": {"y1_primary_cliff_drop_pp": 10.0, "max_exit_diff": 0.0},
        },
    )
    led.append_entry(
        entry_type="RUN_VERDICT",
        study_id=sy.STUDY_ID,
        payload={
            "study_id": sy.STUDY_ID,
            "model_id": "test-model",
            "overall_verdict": "PASS",
            "hypothesis_results": {
                "H_Y1_haptic_gt_passive_10pp": "PASS",
                "H_Y1_zero_exit_all": "PASS",
                "H_Y2_sentinel_catches_raw_cliff": "PASS",
                "H_Y2_pqc_atlas_verified": "PASS",
            },
        },
    )
    ver = led.verify_chain()
    assert ver["chain_ok"] is True
    assert ver["num_entries"] == 2
