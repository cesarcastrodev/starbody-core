"""Role 6: Independent Study X Analyst (`STUDY_X_BLIND_CLIFF_FORECAST_V1`).

Independently verifies manifest, custodian commitment, full witness signature chain,
global lock commitment, chronology (`global_lock_utc <= eval_started_utc`), evaluator
signature, exact sham equality, and base weight restoration BEFORE joining outcomes.
Calls verbatim `study_x_score.py` on full confirmation grids and computes all prespecified
secondary analyses (survival breakdown, comparators, item bootstrap, sensitivity thresholds,
and risk vs. next-dose accuracy scatter plot).
"""

from __future__ import annotations

import itertools
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from starbody import StarbodyIntegrityError
from . import study_x_score as scorer
from .study_x_common import (
    CELLS,
    CTX_CUSTODIAN,
    CTX_EVAL_RECEIPT,
    CTX_GLOBAL_LOCK,
    CTX_MANIFEST,
    CTX_WITNESS_RECORD,
    DOSES,
    FAMILIES,
    NUM_TRANSITIONS,
    parse_utc_iso,
    read_json,
    read_jsonl,
    sha256_file,
    sha256_json,
    utc_now_iso,
    verify_role_envelope,
    write_json_lf,
)


def verify_all_external_integrity(
    *,
    run_root: Path,
    operator_pub_path: Path,
    witness_pub_path: Path,
    evaluator_pub_path: Path,
    custodian_pub_path: Path,
) -> Dict[str, Any]:
    root = Path(run_root)
    study_dir = Path(__file__).resolve().parent

    manifest_path = root / "study_x_manifest.json"
    manifest = verify_role_envelope(read_json(manifest_path), operator_pub_path, context=CTX_MANIFEST, expected_role="operator")
    manifest_sha = sha256_file(manifest_path)

    if sha256_file(study_dir / "study_x_score.py") != str(manifest["scorer_sha256"]):
        raise StarbodyIntegrityError("study_x_score.py digest mismatch against signed manifest.")
    if sha256_file(study_dir / "PROTOCOL.md") != str(manifest["protocol_sha256"]):
        raise StarbodyIntegrityError("PROTOCOL.md digest mismatch against signed manifest.")

    cust_env = read_json(root / "evaluator_only" / "custodian_commitment.json")
    cust = verify_role_envelope(cust_env, custodian_pub_path, context=CTX_CUSTODIAN, expected_role="custodian")
    if cust["split_manifest_sha256"] != manifest["split_manifest_sha256"]:
        raise StarbodyIntegrityError("Custodian split_manifest digest mismatch.")
    if cust["hidden_panel_sha256"] != manifest["hidden_panel_sha256"]:
        raise StarbodyIntegrityError("Custodian hidden_panel digest mismatch.")

    # Verify full witness chain
    chain_path = root / "witness" / "witness_chain.jsonl"
    prev_sha = "0" * 64
    seq = 0
    seen_td: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for env in read_jsonl(chain_path):
        rec = verify_role_envelope(env, witness_pub_path, context=CTX_WITNESS_RECORD, expected_role="witness")
        if rec["manifest_sha256"] != manifest_sha:
            raise StarbodyIntegrityError(f"Witness record seq={seq} manifest digest mismatch.")
        if rec["prev_record_sha256"] != prev_sha:
            raise StarbodyIntegrityError(f"Witness chain break at seq={seq}.")
        if int(rec["seq_index"]) != seq:
            raise StarbodyIntegrityError(f"Witness seq_index mismatch at seq={seq}.")
        if rec["probe_sha256"] != manifest["probe_primary_sha256"]:
            raise StarbodyIntegrityError(f"Witness probe_sha256 mismatch at seq={seq}.")
        td_key = (str(rec["trajectory_id"]), int(rec["dose_index"]))
        if td_key in seen_td:
            raise StarbodyIntegrityError(f"Duplicate witness record for {td_key}.")
        if int(rec["dose_index"]) == 0 and (float(rec["risk"]) != 0.0 or bool(rec["warning"]) or float(rec["final"]) != 0.0):
            raise StarbodyIntegrityError(f"Non-zero baseline forecast at {td_key}.")
        if not math.isfinite(float(rec["risk"])) or not math.isfinite(float(rec["final"])):
            raise StarbodyIntegrityError(f"Non-finite forecast at {td_key}.")
        seen_td[td_key] = rec
        prev_sha = sha256_json(env)
        seq += 1

    # Verify global lock receipt & locked predictions commitment
    lock_path = root / "witness" / "global_lock_receipt.json"
    lock = verify_role_envelope(read_json(lock_path), witness_pub_path, context=CTX_GLOBAL_LOCK, expected_role="witness")
    lock_sha = sha256_file(lock_path)
    if lock["manifest_sha256"] != manifest_sha:
        raise StarbodyIntegrityError("Global lock manifest_sha256 mismatch.")
    if lock["witness_chain_sha256"] != sha256_file(chain_path):
        raise StarbodyIntegrityError("Global lock witness_chain_sha256 mismatch.")
    if lock["witness_chain_head_sha256"] != prev_sha or int(lock["witness_record_count"]) != seq:
        raise StarbodyIntegrityError("Global lock chain head/count mismatch.")

    pred_path = root / "witness" / "locked_predictions.jsonl"
    comp_path = root / "witness" / "locked_comparators.jsonl"
    if sha256_file(pred_path) != lock["locked_predictions_sha256"]:
        raise StarbodyIntegrityError("locked_predictions.jsonl digest mismatch against global lock.")
    if sha256_file(comp_path) != lock["locked_comparators_sha256"]:
        raise StarbodyIntegrityError("locked_comparators.jsonl digest mismatch against global lock.")

    # Cross-check locked predictions against witnessed chain records
    comp_rows = read_jsonl(comp_path)
    pred_rows = read_jsonl(pred_path)
    if len(pred_rows) != int(lock["trajectory_count"]) or len(comp_rows) != int(lock["trajectory_count"]):
        raise StarbodyIntegrityError("Locked row count mismatch against global lock.")
    for pr, cr in zip(pred_rows, comp_rows):
        tid = str(cr["trajectory_id"])
        for t in range(NUM_TRANSITIONS):
            rec = seen_td.get((tid, t))
            if rec is None:
                raise StarbodyIntegrityError(f"Missing witnessed record for {(tid, t)}.")
            if float(pr["risk"][t]) != float(rec["risk"]) or bool(pr["warning"][t]) != bool(rec["warning"]) or float(pr["final"][t]) != float(rec["final"]):
                raise StarbodyIntegrityError(f"Locked prediction disagrees with witnessed record at {(tid, t)}.")

    # Verify evaluator receipt & chronology
    ev_rec_path = root / "outcomes" / "evaluator_receipt.json"
    ev_rec = verify_role_envelope(read_json(ev_rec_path), evaluator_pub_path, context=CTX_EVAL_RECEIPT, expected_role="evaluator")
    if ev_rec["global_lock_sha256"] != lock_sha:
        raise StarbodyIntegrityError("Evaluator global_lock_sha256 mismatch.")
    if parse_utc_iso(str(lock["global_lock_utc"])) > parse_utc_iso(str(ev_rec["eval_started_utc"])):
        raise StarbodyIntegrityError("Chronology violation: evaluator started before witness global lock.")
    if ev_rec["hidden_panel_sha256"] != manifest["hidden_panel_sha256"]:
        raise StarbodyIntegrityError("Evaluator hidden_panel_sha256 mismatch.")
    if not bool(ev_rec["sham_per_item_exact_match"]):
        raise StarbodyIntegrityError("Per-item sham equality check failed.")
    if not bool(ev_rec["model_restoration_exact_match"]):
        raise StarbodyIntegrityError("Model restoration check failed.")
    out_path = root / "outcomes" / "outcomes.jsonl"
    item_path = root / "outcomes" / "outcomes_item_level.json"
    if sha256_file(out_path) != ev_rec["outcomes_sha256"]:
        raise StarbodyIntegrityError("outcomes.jsonl digest mismatch.")
    if sha256_file(item_path) != ev_rec["item_level_sha256"]:
        raise StarbodyIntegrityError("outcomes_item_level.json digest mismatch.")

    # Verify base model weight digest parity between Trainer manifest and Evaluator receipt
    for fam, dig in ev_rec["base_weights_digests"].items():
        if str(manifest["model_metas"][fam]["weights_digest"]) != str(dig):
            raise StarbodyIntegrityError(f"Base weights digest mismatch between Trainer and Evaluator for {fam}.")

    return {
        "integrity_ok": True,
        "verified_utc": utc_now_iso(),
        "manifest": manifest,
        "global_lock": lock,
        "evaluator_receipt": ev_rec,
        "witness_record_count": int(seq),
        "pred_rows": pred_rows,
        "comp_rows": comp_rows,
        "outcome_rows": read_jsonl(out_path),
    }


def _pack_arrays(
    pred_rows: Sequence[Mapping[str, Any]],
    comp_rows: Sequence[Mapping[str, Any]],
    outcome_rows: Sequence[Mapping[str, Any]],
) -> Tuple[List[str], int, Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    fams = sorted({str(r["family"]) for r in pred_rows}, key=lambda x: FAMILIES.index(x))
    blocks = sorted({int(r["block"]) for r in pred_rows})
    if blocks != list(range(len(blocks))):
        raise ValueError("Blocks must be contiguous 0..B-1.")
    n_b = len(blocks)
    shape = (len(fams), n_b, len(CELLS))

    def _index(rows: Sequence[Mapping[str, Any]]) -> Dict[Tuple[int, int, int], Mapping[str, Any]]:
        d: Dict[Tuple[int, int, int], Mapping[str, Any]] = {}
        for r in rows:
            k = (fams.index(str(r["family"])), int(r["block"]), CELLS.index((str(r["arm"]), str(r["scale"]))))
            if k in d:
                raise ValueError(f"Duplicate trajectory key {k}")
            d[k] = r
        if len(d) != math.prod(shape):
            raise ValueError(f"Incomplete grid: got {len(d)}, expected {math.prod(shape)}")
        return d

    p_map = _index(pred_rows)
    c_map = _index(comp_rows)
    o_map = _index(outcome_rows)
    keys = list(np.ndindex(shape))
    p = {
        "risk": np.array([p_map[k]["risk"] for k in keys], dtype=float).reshape(shape + (NUM_TRANSITIONS,)),
        "warning": np.array([p_map[k]["warning"] for k in keys], dtype=bool).reshape(shape + (NUM_TRANSITIONS,)),
        "final": np.array([p_map[k]["final"] for k in keys], dtype=float).reshape(shape + (NUM_TRANSITIONS,)),
        "conf_drop": np.array([c_map[k]["mean_max_softmax_conf_drop"] for k in keys], dtype=float).reshape(shape + (NUM_TRANSITIONS,)),
        "geom_drift": np.array([c_map[k]["measured_geom_drift"] for k in keys], dtype=float).reshape(shape + (NUM_TRANSITIONS,)),
    }
    o = {
        "correct": np.array([o_map[k]["correct"] for k in keys], dtype=int).reshape(shape + (NUM_TRANSITIONS + 1,)),
    }
    return fams, n_b, p, o


def _events_threshold(counts: np.ndarray, n_items: int, pct_points: float, *, consecutive: int = 1, abrupt: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    if abrupt:
        red = (counts[..., :-1] - counts[..., 1:]) * 100.0 > float(pct_points) * float(n_items)
    else:
        red = (counts[..., :1] - counts[..., 1:]) * 100.0 > float(pct_points) * float(n_items)
    if consecutive > 1:
        k = int(consecutive)
        sustained = np.zeros_like(red, dtype=bool)
        for t in range(k - 1, red.shape[-1]):
            sustained[..., t] = np.all(red[..., t - k + 1 : t + 1], axis=-1)
        red = sustained
    at_risk = np.cumsum(red, axis=-1) - red.astype(int) == 0
    return red & at_risk, at_risk & ~red


def _matched_auc_point(pos: np.ndarray, neg: np.ndarray, values: np.ndarray) -> Tuple[Optional[float], int]:
    wins, pairs = scorer.pair_matrices(pos, neg, values)
    tot_p = int(pairs.sum())
    if tot_p == 0:
        return None, 0
    return float(wins.sum() / tot_p), tot_p


def _compute_secondary_analyses(
    *,
    fams: Sequence[str],
    n_blocks: int,
    p: Mapping[str, np.ndarray],
    o: Mapping[str, np.ndarray],
    item_doc: Mapping[str, Any],
    item_bootstrap_draws: int,
) -> Dict[str, Any]:
    counts = o["correct"][:, :, :-1]
    n_items = int(item_doc["n_items"])
    pos, neg = _events_threshold(counts, n_items, 2.5)
    risk = p["risk"][:, :, :-1]
    final = p["final"][:, :, :-1]
    warn = p["warning"][:, :, :-1]
    conf_drop = p["conf_drop"][:, :, :-1]
    geom_drift = p["geom_drift"][:, :, :-1]

    # 1. Survival-conditioned breakdown (trajectories surviving dose 1)
    surv_mask = ~pos[..., 0]
    surv_pos = pos & surv_mask[..., None]
    surv_neg = neg & surv_mask[..., None]
    surv_case = surv_pos.any(axis=-1)
    surv_hit = (surv_pos & warn).any(axis=-1)
    surv_auc, surv_pairs = _matched_auc_point(surv_pos, surv_neg, risk)

    # 2. Comparators
    conf_auc, conf_pairs = _matched_auc_point(pos, neg, conf_drop)
    geom_auc, geom_pairs = _matched_auc_point(pos, neg, geom_drift)
    final_auc, _ = _matched_auc_point(pos, neg, final)
    risk_auc, total_pairs = _matched_auc_point(pos, neg, risk)

    case = pos.any(axis=-1)
    always_w = np.ones_like(warn, dtype=bool)
    never_w = np.zeros_like(warn, dtype=bool)

    def _alarm_stats(al: np.ndarray) -> Dict[str, Any]:
        tp = int((pos & al).any(axis=-1).sum())
        c_sum = int(case.sum())
        fp = int((al & neg).sum())
        n_sum = int(neg.sum())
        st_sum = int((~case).sum())
        st_al = int((~case & al.any(axis=-1)).sum())
        return {
            "recall": float(tp / c_sum) if c_sum else None,
            "false_alarm_rate": float(fp / n_sum) if n_sum else None,
            "stable_any_alarm": float(st_al / st_sum) if st_sum else None,
        }

    # 3. Sensitivity thresholds (1, 5, 10pp, 2 consecutive, abrupt > 2.5pp)
    sens: Dict[str, Any] = {}
    for label, pct, cons, abr in (
        ("1pp", 1.0, 1, False),
        ("2.5pp_primary", 2.5, 1, False),
        ("5pp", 5.0, 1, False),
        ("10pp", 10.0, 1, False),
        ("2.5pp_2consec", 2.5, 2, False),
        ("2.5pp_abrupt_step", 2.5, 1, True),
    ):
        sp, sn = _events_threshold(counts, n_items, pct, consecutive=cons, abrupt=abr)
        sa, sp_n = _matched_auc_point(sp, sn, risk)
        sens[label] = {
            "events": int(sp.any(axis=-1).sum()),
            "matched_pairs": int(sp_n),
            "matched_auc": sa,
        }

    # 4. Within-subject stratified item-level bootstrap (retaining same drawn IDs across all models/doses)
    subjects = list(item_doc["subjects"])
    subj_to_idxs: Dict[str, np.ndarray] = {}
    tmp_s: Dict[str, List[int]] = defaultdict(list)
    for idx, s_name in enumerate(subjects):
        tmp_s[str(s_name)].append(idx)
    for s_name, idxs in sorted(tmp_s.items()):
        subj_to_idxs[s_name] = np.array(idxs, dtype=int)

    traj_bits = np.zeros((len(fams), n_blocks, len(CELLS) - 1, NUM_TRANSITIONS + 1, n_items), dtype=np.int16)
    for fi, fam in enumerate(fams):
        for bi in range(n_blocks):
            for ci, (arm, scale) in enumerate(CELLS[:-1]):
                t_key = f"{fam}|b{bi}|{arm}|{scale}"
                bits = item_doc["trajectories"][t_key]["correct_bits_by_dose"]
                traj_bits[fi, bi, ci] = np.array(bits, dtype=np.int16)

    rng = np.random.default_rng(20271202)
    base_first = np.argmax(pos, axis=-1) + 1
    base_first = np.where(case, base_first, 0)
    boot_aucs: List[float] = []
    boot_same_cross: List[float] = []
    for _ in range(max(0, int(item_bootstrap_draws))):
        drawn_idx_parts = [rng.choice(arr, size=len(arr), replace=True) for arr in subj_to_idxs.values()]
        drawn_idx = np.concatenate(drawn_idx_parts)
        b_counts = traj_bits[..., drawn_idx].sum(axis=-1)
        bp, bn = _events_threshold(b_counts, n_items, 2.5)
        bc = bp.any(axis=-1)
        bf = np.where(bc, np.argmax(bp, axis=-1) + 1, 0)
        boot_same_cross.append(float(np.mean(bf == base_first)))
        ba, _ = _matched_auc_point(bp, bn, risk)
        if ba is not None:
            boot_aucs.append(float(ba))

    return {
        "primary_point_check": {
            "matched_auc": risk_auc,
            "final_layer_auc": final_auc,
            "matched_pairs": int(total_pairs),
            "events": int(case.sum()),
        },
        "survival_after_dose1": {
            "events": int(surv_case.sum()),
            "hits": int(surv_hit.sum()),
            "recall": float(surv_hit.sum() / surv_case.sum()) if surv_case.sum() else None,
            "matched_auc": surv_auc,
            "matched_pairs": int(surv_pairs),
        },
        "comparators": {
            "mean_max_softmax_conf_drop": {"matched_auc": conf_auc, "matched_pairs": int(conf_pairs)},
            "measured_geom_drift_exploratory": {"matched_auc": geom_auc, "matched_pairs": int(geom_pairs)},
            "always_warn": _alarm_stats(always_w),
            "never_warn": _alarm_stats(never_w),
            "frozen_probe_warning": _alarm_stats(warn),
        },
        "sensitivity_endpoints": sens,
        "item_bootstrap": {
            "draws": int(item_bootstrap_draws),
            "first_crossing_exact_stability_mean": float(np.mean(boot_same_cross)) if boot_same_cross else None,
            "matched_auc_valid_draws": len(boot_aucs),
            "matched_auc_ci95": np.quantile(boot_aucs, [0.025, 0.975]).tolist() if len(boot_aucs) >= 20 else None,
        },
    }


def _try_save_risk_scatter(out_path: Path, p: Mapping[str, np.ndarray], o: Mapping[str, np.ndarray]) -> Optional[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None
    risk = p["risk"][:, :, :-1].reshape(-1)
    counts = o["correct"][:, :, :-1]
    next_acc = (counts[..., 1:] / np.maximum(1, counts[..., :1])).reshape(-1)
    # Normalize as drop from baseline for readability
    base_acc = (counts[..., :1] / np.maximum(1, np.max(counts[..., :1]))).reshape(-1)
    _ = base_acc
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=140)
    ax.scatter(risk, next_acc, alpha=0.45, s=16, color="#0ea5e9", edgecolors="none")
    ax.axvline(1.0, color="#ef4444", linestyle="--", linewidth=1.1, label="warning threshold (risk=1.0)")
    ax.set_xlabel("Forecast risk at source dose t (frozen probe)")
    ax.set_ylabel("Hidden accuracy at destination dose t+1")
    ax.set_title("Study X: Forecast Risk vs. Next-Dose Hidden Accuracy")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return str(out_path)


def run_analyst_report(
    *,
    run_root: Path,
    operator_pub_path: Path,
    witness_pub_path: Path,
    evaluator_pub_path: Path,
    custodian_pub_path: Path,
    item_bootstrap_draws: int = 2000,
) -> Dict[str, Any]:
    root = Path(run_root)
    ver = verify_all_external_integrity(
        run_root=root,
        operator_pub_path=operator_pub_path,
        witness_pub_path=witness_pub_path,
        evaluator_pub_path=evaluator_pub_path,
        custodian_pub_path=custodian_pub_path,
    )
    mode = str(ver["manifest"]["mode"])
    fams, n_blocks, p_arr, o_arr = _pack_arrays(ver["pred_rows"], ver["comp_rows"], ver["outcome_rows"])
    item_doc = read_json(root / "outcomes" / "outcomes_item_level.json")

    is_full_confirm = (
        mode == "confirm"
        and tuple(fams) == scorer.FAMILIES
        and n_blocks == scorer.BLOCKS
        and int(item_doc["n_items"]) == scorer.N
    )
    if is_full_confirm:
        pred_raw = (root / "witness" / "locked_predictions.jsonl").read_bytes()
        out_raw = (root / "outcomes" / "outcomes.jsonl").read_bytes()
        p_exact = scorer.read_rows(pred_raw, True)
        o_exact = scorer.read_rows(out_raw, False)
        primary_result = scorer.score(p_exact, o_exact)
        verdict_scope = "CONFIRMATORY"
    else:
        tag = "SMOKE_ONLY_NO_VERDICT" if mode == "smoke" else "PILOT_ONLY_NO_VERDICT"
        primary_result = {
            "status": tag,
            "families": fams,
            "n_blocks": n_blocks,
            "n_hidden_items": int(item_doc["n_items"]),
            "conditional_on_external_integrity_checks": {"X1": tag, "X2": tag, "X3": tag},
        }
        verdict_scope = tag

    secondary = _compute_secondary_analyses(
        fams=fams,
        n_blocks=n_blocks,
        p=p_arr,
        o=o_arr,
        item_doc=item_doc,
        item_bootstrap_draws=item_bootstrap_draws,
    )
    out_dir = root / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_path = _try_save_risk_scatter(out_dir / "study_x_risk_vs_next_acc.png", p_arr, o_arr)

    report = {
        "schema": "starbody.study_x.analysis.v1",
        "verdict_scope": verdict_scope,
        "external_integrity_verified": True,
        "verified_utc": ver["verified_utc"],
        "witness_record_count": ver["witness_record_count"],
        "global_lock_utc": ver["global_lock"]["global_lock_utc"],
        "eval_started_utc": ver["evaluator_receipt"]["eval_started_utc"],
        "sham_per_item_exact_match": ver["evaluator_receipt"]["sham_per_item_exact_match"],
        "model_restoration_exact_match": ver["evaluator_receipt"]["model_restoration_exact_match"],
        "primary": primary_result,
        "secondary": secondary,
        "risk_vs_next_acc_plot": plot_path,
    }
    report_path = write_json_lf(out_dir / "study_x_analysis_report.json", report)
    return {"report_path": str(report_path), "report": report}
