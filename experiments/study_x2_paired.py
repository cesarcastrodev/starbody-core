"""Exploratory paired replay of the public Study X pilot. No confirmation inputs."""

import json
from pathlib import Path

import numpy as np

from experiments.study_x_blind_cliff_forecast.analyst import _events_threshold, _pack_arrays
from experiments.study_x_blind_cliff_forecast.study_x_common import read_jsonl, sha256_file
from experiments.study_x_blind_cliff_forecast.study_x_score import pair_matrices, ratio

PILOT = Path(__file__).parent / "study_x_blind_cliff_forecast" / "results" / "pilot_v1"


def paired_auc(counts, risk, drift, *, n_items, threshold_pp, draws=10000, seed=52):
    """Match within family, arm, scale and step. Resample whole seed blocks within families."""
    if (counts.ndim != 4 or counts.shape[-1] != 8 or counts.shape[1] < 2
            or counts[..., 1:].shape != risk.shape or risk.shape != drift.shape
            or not np.issubdtype(counts.dtype, np.integer) or n_items <= 0
            or np.any((counts < 0) | (counts > n_items))
            or not np.isfinite(risk).all() or not np.isfinite(drift).all()):
        raise ValueError("Invalid matched trajectory arrays")
    pos, neg = _events_threshold(counts, n_items, threshold_pp)
    a, pairs = pair_matrices(pos, neg, risk)
    b, _ = pair_matrices(pos, neg, drift)
    if not pairs.sum():
        raise ValueError("No comparable event/control pairs")
    families, blocks = counts.shape[:2]
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(blocks, np.full(blocks, 1 / blocks), size=(draws, families))

    def total(matrix):
        return np.einsum("rfb,fbc,rfc->r", weights, matrix, weights, optimize=True)

    delta = ratio(total(a - b), total(pairs))
    valid = delta[np.isfinite(delta)]
    return {
        "threshold_pp": threshold_pp, "matched_pairs": int(pairs.sum()),
        "risk_auc": float(a.sum() / pairs.sum()), "drift_auc": float(b.sum() / pairs.sum()),
        "paired_delta": float((a - b).sum() / pairs.sum()), "valid_draws": len(valid),
        "block_ci95": np.quantile(valid, [.025, .975]).tolist() if len(valid) >= .99 * draws else None,
    }


def replay():
    hashes = {path: digest for digest, path in (
        line.split(maxsplit=1) for line in (PILOT / "SHA256SUMS.txt").read_text().splitlines() if line.strip()
    )}

    def checked(name):
        if sha256_file(PILOT / name) != hashes[name]:
            raise ValueError(f"Pilot file changed: {name}")
        return read_jsonl(PILOT / name)

    families, blocks, p, o = _pack_arrays(
        checked("witness/locked_predictions.jsonl"), checked("witness/locked_comparators.jsonl"),
        checked("outcomes/outcomes.jsonl"),
    )
    counts = o["correct"]
    if (len(families) != 3 or blocks != 4 or p["warning"][:, :, -1].any()
            or np.any(counts[:, :, -1] != counts[:, :, -1, :1])):
        raise ValueError("Unexpected pilot grid or failed sham control")
    return [paired_auc(counts[:, :, :-1], p["risk"][:, :, :-1], p["geom_drift"][:, :, :-1],
                       n_items=128, threshold_pp=t) for t in (2.5, 5, 10)]


if __name__ == "__main__":
    print(json.dumps({"scope": "PILOT_ONLY_NO_VERDICT", "contrasts": replay()}, indent=2, allow_nan=False))
