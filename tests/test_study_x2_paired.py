import numpy as np
import pytest

from experiments.study_x2_paired import paired_auc, replay


def test_public_pilot_paired_comparisons():
    rows = replay()
    assert [r["matched_pairs"] for r in rows] == [87, 58, 42]
    assert [r["risk_auc"] for r in rows] == pytest.approx([.4023, .5, .6905], abs=5e-5)
    assert [r["drift_auc"] for r in rows] == pytest.approx([.5862, .6207, .7381], abs=5e-5)


def test_paired_ties_censoring_and_strict_boundary():
    counts = np.full((1, 2, 1, 8), 80)
    counts[0, 0, 0, 1:] = 78  # exactly 2.5 points, still at risk
    scores = np.zeros((1, 2, 1, 7))
    with pytest.raises(ValueError, match="No comparable"):
        paired_auc(counts, scores, scores, n_items=80, threshold_pp=2.5)
    counts[0, 0, 0, 2:] = 77
    result = paired_auc(counts, scores, scores, n_items=80, threshold_pp=2.5)
    assert result["matched_pairs"] == 1
    assert result["risk_auc"] == .5
    assert result["paired_delta"] == 0
    assert result["block_ci95"] is None
