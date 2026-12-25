"""Role 4: Study X Blind Witness & Scheduler (`STUDY_X_BLIND_CLIFF_FORECAST_V1`).

Generates randomized opaque trajectory IDs, keeps `(family, block, arm, scale)` strictly
in `witness_private/schedule_map.json`, spawns `forecast_worker.py` in an isolated subprocess,
authorizes dose `t+1` ONLY after hash-chaining and signing dose `t`, supports prefix resume
prior to global lock, exports `locked_predictions.jsonl` + `locked_comparators.jsonl`, and
signs `global_lock_receipt.json` before any hidden evaluation starts.
"""

from __future__ import annotations

import json
import os
import secrets
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from starbody import StarbodyIntegrityError
from .study_x_common import (
    CELLS,
    CODE_ANCHOR_COMMIT,
    CTX_GLOBAL_LOCK,
    CTX_MANIFEST,
    CTX_WITNESS_RECORD,
    DOSES,
    FAMILIES,
    NUM_TRANSITIONS,
    PROBE_JSD_WARN_THRESHOLD,
    PROBE_MARGIN_DROP_THRESHOLD,
    PROBE_MAX_LAYERS,
    PROBE_TOP_K,
    PROTOCOL_VERSION,
    SCALE_MULTIPLIERS,
    STUDY_ID,
    collect_environment_info,
    load_role_signing_key,
    read_json,
    read_jsonl,
    sha256_file,
    sha256_json,
    sign_role_envelope,
    utc_now_iso,
    write_json_lf,
    write_jsonl_lf,
)

RESP_PREFIX = "STUDY_X_RESP:"


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _git_head_sha(repo_root: Path) -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(repo_root), text=True, stderr=subprocess.DEVNULL)
        return out.strip()
    except Exception:
        return "unknown"


def create_signed_study_manifest(
    *,
    run_root: Path,
    operator_priv_dir: Path,
    mode: str,
    model_specs: Mapping[str, str],
    family_adapter_manifests: Mapping[str, Mapping[str, Any]],
    split_manifest_path: Path,
    dtype_str: str,
    device_str: str,
    n_blocks: int,
    n_hidden: int,
) -> Path:
    root = Path(run_root)
    repo = _repo_root()
    study_dir = Path(__file__).resolve().parent
    scorer_path = study_dir / "study_x_score.py"
    protocol_path = study_dir / "PROTOCOL.md"
    split_doc = read_json(split_manifest_path)

    adapter_digests: Dict[str, str] = {}
    model_metas: Dict[str, Dict[str, Any]] = {}
    for fam, am in sorted(family_adapter_manifests.items()):
        p = root / "adapters" / fam / "family_adapters_manifest.json"
        adapter_digests[fam] = sha256_file(p)
        model_metas[fam] = dict(am["model_meta"])

    payload = {
        "schema": "starbody.study_x.manifest.v1",
        "study_id": STUDY_ID,
        "protocol_version": PROTOCOL_VERSION,
        "mode": str(mode),
        "code_anchor_commit": CODE_ANCHOR_COMMIT,
        "git_head_commit": _git_head_sha(repo),
        "created_utc": utc_now_iso(),
        "scorer_sha256": sha256_file(scorer_path),
        "protocol_sha256": sha256_file(protocol_path),
        "split_manifest_sha256": sha256_file(split_manifest_path),
        "probe_primary_sha256": split_doc["probe_primary_sha256"],
        "hidden_panel_sha256": split_doc["hidden_panel_sha256"],
        "model_specs": dict(model_specs),
        "model_metas": model_metas,
        "family_adapter_manifest_sha256": adapter_digests,
        "dtype": str(dtype_str),
        "device": str(device_str),
        "n_blocks": int(n_blocks),
        "n_hidden": int(n_hidden),
        "doses": list(DOSES),
        "cells": [list(c) for c in CELLS],
        "probe_config": {
            "top_k": PROBE_TOP_K,
            "max_layers": PROBE_MAX_LAYERS,
            "margin_drop_threshold": PROBE_MARGIN_DROP_THRESHOLD,
            "jsd_warn_threshold": PROBE_JSD_WARN_THRESHOLD,
        },
        "environment": collect_environment_info(),
        "abort_rules": [
            "Missing forecast, extra row, duplicate ID, hash mismatch, non-finite telemetry, baseline!=0, sham discrepancy, or leakage invalidates primary analysis.",
            "No outcome-dependent stopping or threshold edits after global lock.",
        ],
        "execution_order_note": "Signatures alone do not prove execution order; publish or independently timestamp global_lock_receipt digest.",
    }
    op_sk = load_role_signing_key(operator_priv_dir)
    env = sign_role_envelope(payload, op_sk, context=CTX_MANIFEST, role="operator")
    return write_json_lf(root / "study_x_manifest.json", env)


def build_blind_schedule(
    *,
    run_root: Path,
    families: Sequence[str],
    n_blocks: int,
    family_adapter_manifests: Mapping[str, Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    """Builds opaque trajectory IDs and stores identity mapping strictly in `witness_private/`."""
    root = Path(run_root)
    priv_dir = root / "witness_private"
    priv_dir.mkdir(parents=True, exist_ok=True)
    sched_path = priv_dir / "schedule_map.json"
    if sched_path.exists():
        return list(read_json(sched_path)["trajectories"])

    entries: List[Dict[str, Any]] = []
    for fam in families:
        fam_m = family_adapter_manifests[fam]
        blocks_by_idx = {int(b["block"]): b for b in fam_m["blocks"]}
        for b_idx in range(int(n_blocks)):
            b_rec = blocks_by_idx[b_idx]
            for arm, scale in CELLS:
                arm_rec = b_rec["arms"][arm]
                entries.append({
                    "trajectory_id": f"tx_{secrets.token_hex(12)}",
                    "family": str(fam),
                    "block": int(b_idx),
                    "arm": str(arm),
                    "scale": str(scale),
                    "scale_multiplier": float(SCALE_MULTIPLIERS[scale]),
                    "adapter_meta_path": str(arm_rec["meta_path"]),
                    "adapter_sha256": str(arm_rec["adapter_sha256"]),
                })
    # Shuffle presentation order so opaque IDs carry no ordering leak
    rng = secrets.SystemRandom()
    rng.shuffle(entries)
    write_json_lf(sched_path, {"study_id": STUDY_ID, "trajectories": entries})
    return entries


def _read_resp_line(proc: subprocess.Popen[str]) -> Dict[str, Any]:
    while True:
        line = proc.stdout.readline()  # type: ignore[union-attr]
        if not line:
            rc = proc.wait(timeout=10)
            stderr_tail = proc.stderr.read() if proc.stderr is not None else ""
            raise RuntimeError(f"Forecast worker exited unexpectedly (rc={rc}): {stderr_tail[-1000:]}")
        if line.startswith(RESP_PREFIX):
            return json.loads(line[len(RESP_PREFIX) :])


def _load_valid_prefix(
    chain_path: Path,
    witness_pub_path: Path,
) -> Tuple[Dict[Tuple[str, int], Dict[str, Any]], str, int]:
    """Loads & verifies existing signed witness prefix for safe pre-lock resume."""
    from .study_x_common import verify_role_envelope

    if not chain_path.exists():
        return {}, "0" * 64, 0
    done: Dict[Tuple[str, int], Dict[str, Any]] = {}
    prev_sha = "0" * 64
    seq = 0
    for env in read_jsonl(chain_path):
        payload = verify_role_envelope(env, witness_pub_path, context=CTX_WITNESS_RECORD, expected_role="witness")
        if payload["prev_record_sha256"] != prev_sha:
            raise StarbodyIntegrityError(f"Witness chain break at seq={seq}.")
        if int(payload["seq_index"]) != seq:
            raise StarbodyIntegrityError(f"Witness seq mismatch: expected {seq}, got {payload['seq_index']}.")
        key = (str(payload["trajectory_id"]), int(payload["dose_index"]))
        if key in done:
            raise StarbodyIntegrityError(f"Duplicate witness record for {key}.")
        done[key] = payload
        prev_sha = sha256_json(env)
        seq += 1
    return done, prev_sha, seq


def run_witnessed_forecasting(
    *,
    run_root: Path,
    witness_priv_dir: Path,
    witness_pub_path: Path,
    model_specs: Mapping[str, str],
    families: Sequence[str],
    n_blocks: int,
    family_adapter_manifests: Mapping[str, Mapping[str, Any]],
    device_str: str,
    dtype_str: str,
    local_files_only: bool = True,
    extra_forbidden_roots: Sequence[Path] = (),
) -> Dict[str, Any]:
    """Runs isolated subprocess `forecast_worker.py` strictly dose-by-dose and seals global lock."""
    root = Path(run_root)
    witness_dir = root / "witness"
    witness_dir.mkdir(parents=True, exist_ok=True)
    chain_path = witness_dir / "witness_chain.jsonl"
    resume_log_path = witness_dir / "resume_log.jsonl"
    probe_panel = root / "public_inputs" / "probe_panel_primary.json"
    probe_sha = sha256_file(probe_panel)
    manifest_sha = sha256_file(root / "study_x_manifest.json")

    schedule = build_blind_schedule(
        run_root=root,
        families=families,
        n_blocks=n_blocks,
        family_adapter_manifests=family_adapter_manifests,
    )
    witness_sk = load_role_signing_key(witness_priv_dir)
    done_map, prev_sha, seq_idx = _load_valid_prefix(chain_path, witness_pub_path)
    if seq_idx > 0:
        with resume_log_path.open("a", encoding="utf-8", newline="\n") as rfh:
            rfh.write(json.dumps({"resumed_utc": utc_now_iso(), "from_seq_index": seq_idx, "prev_record_sha256": prev_sha}) + "\n")

    repo = _repo_root()
    forbidden = [
        root / "evaluator_only",
        root / "witness_private",
        repo / "experiments" / "study_t_sota_shootout" / "results",
        repo / "experiments" / "study_u_prehension" / "results",
        repo / "experiments" / "study_u_prehension" / "results_v2",
        repo / "experiments" / "study_v_temporal_os" / "results",
        *[Path(p) for p in extra_forbidden_roots],
    ]

    # Group pending trajectories by family so each clean subprocess loads each model once
    pending_by_fam: Dict[str, List[Dict[str, Any]]] = {f: [] for f in families}
    for entry in schedule:
        tid = entry["trajectory_id"]
        if any((tid, t) not in done_map for t in range(NUM_TRANSITIONS)):
            pending_by_fam[entry["family"]].append(entry)

    env_clean = {
        k: v for k, v in os.environ.items()
        if k not in ("STARBODY_ADMIN_API_KEY", "STARBODY_API_KEY", "HF_TOKEN")
    }
    env_clean["STUDY_X_WORKER_ISOLATED"] = "1"
    if local_files_only:
        env_clean["HF_HUB_OFFLINE"] = "1"
        env_clean["TRANSFORMERS_OFFLINE"] = "1"
    env_clean["PYTHONPATH"] = str(repo)

    with chain_path.open("a", encoding="utf-8", newline="\n") as cfh:
        for fam in families:
            fam_entries = pending_by_fam[fam]
            if not fam_entries:
                continue
            cmd = [
                sys.executable,
                "-m",
                "experiments.study_x_blind_cliff_forecast.forecast_worker",
                "--model-spec",
                model_specs[fam],
                "--probe-panel",
                str(probe_panel),
                "--device",
                device_str,
                "--dtype",
                dtype_str,
                "--forbidden-roots",
                *[str(p) for p in forbidden],
            ]
            if local_files_only:
                cmd.append("--local-files-only")
            proc = subprocess.Popen(
                cmd,
                cwd=str(repo),
                env=env_clean,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
            try:
                ready = _read_resp_line(proc)
                if not ready.get("ok") or ready.get("event") != "ready":
                    raise RuntimeError(f"Worker failed readiness handshake: {ready}")
                if ready["probe_sha256"] != probe_sha:
                    raise StarbodyIntegrityError("Worker probe_sha256 mismatch.")
                expected_base_digest = str(family_adapter_manifests[fam]["model_meta"]["weights_digest"])
                if ready["base_weights_digest"] != expected_base_digest:
                    raise StarbodyIntegrityError("Worker base_weights_digest mismatch with Trainer manifest.")

                for entry in fam_entries:
                    tid = entry["trajectory_id"]
                    for t_idx in range(NUM_TRANSITIONS):
                        if (tid, t_idx) in done_map:
                            continue
                        # Witness strictly authorizes dose t_idx only after t_idx - 1 is recorded and signed!
                        if t_idx > 0 and (tid, t_idx - 1) not in done_map:
                            raise StarbodyIntegrityError(f"Out-of-order authorization blocked for {(tid, t_idx)}.")
                        req = {
                            "cmd": "step",
                            "trajectory_id": tid,
                            "dose_index": int(t_idx),
                            "dose_value": float(DOSES[t_idx]),
                            "scale_multiplier": float(entry["scale_multiplier"]),
                            "adapter_meta_path": str(entry["adapter_meta_path"]),
                            "expected_adapter_sha256": str(entry["adapter_sha256"]),
                        }
                        assert proc.stdin is not None
                        proc.stdin.write(json.dumps(req) + "\n")
                        proc.stdin.flush()
                        resp = _read_resp_line(proc)
                        if not resp.get("ok"):
                            raise RuntimeError(f"Worker error on {(tid, t_idx)}: {resp}")
                        if resp["trajectory_id"] != tid or int(resp["dose_index"]) != t_idx:
                            raise StarbodyIntegrityError("Worker returned mismatched trajectory_id/dose_index.")
                        if resp["adapter_sha256"] != entry["adapter_sha256"] or resp["probe_sha256"] != probe_sha:
                            raise StarbodyIntegrityError("Worker returned mismatched adapter/probe digest.")

                        rec_payload = {
                            "seq_index": int(seq_idx),
                            "recorded_utc": utc_now_iso(),
                            "manifest_sha256": manifest_sha,
                            "prev_record_sha256": prev_sha,
                            "trajectory_id": tid,
                            "dose_index": int(t_idx),
                            "adapter_sha256": str(entry["adapter_sha256"]),
                            "probe_sha256": probe_sha,
                            "risk": float(resp["risk"]),
                            "warning": bool(resp["warning"]),
                            "final": float(resp["final"]),
                            "mean_max_softmax_conf_drop": float(resp["mean_max_softmax_conf_drop"]),
                            "measured_geom_drift": float(resp["measured_geom_drift"]),
                            "raw_probe_report": resp["raw_probe_report"],
                            "latency_ms": float(resp["latency_ms"]),
                        }
                        env = sign_role_envelope(rec_payload, witness_sk, context=CTX_WITNESS_RECORD, role="witness")
                        cfh.write(json.dumps(env, separators=(",", ":"), sort_keys=True, allow_nan=False) + "\n")
                        cfh.flush()
                        done_map[(tid, t_idx)] = rec_payload
                        prev_sha = sha256_json(env)
                        seq_idx += 1

                assert proc.stdin is not None
                proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                proc.stdin.flush()
                bye = _read_resp_line(proc)
                if not bye.get("ok") or not bye.get("weights_restored"):
                    raise StarbodyIntegrityError(f"Worker failed clean restoration check: {bye}")
                proc.wait(timeout=30)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=10)

    return finalize_global_lock(
        run_root=root,
        witness_priv_dir=witness_priv_dir,
        witness_pub_path=witness_pub_path,
    )


def finalize_global_lock(
    *,
    run_root: Path,
    witness_priv_dir: Path,
    witness_pub_path: Path,
) -> Dict[str, Any]:
    """Verifies completeness, exports locked JSONLs, and signs `global_lock_receipt.json`."""
    root = Path(run_root)
    witness_dir = root / "witness"
    chain_path = witness_dir / "witness_chain.jsonl"
    sched = read_json(root / "witness_private" / "schedule_map.json")["trajectories"]
    done_map, head_sha, total_recs = _load_valid_prefix(chain_path, witness_pub_path)

    expected_total = len(sched) * NUM_TRANSITIONS
    if total_recs != expected_total:
        raise StarbodyIntegrityError(f"Incomplete witness chain: got {total_recs}, expected {expected_total}.")

    pred_rows: List[Dict[str, Any]] = []
    comp_rows: List[Dict[str, Any]] = []
    for entry in sched:
        tid = entry["trajectory_id"]
        recs = [done_map[(tid, t)] for t in range(NUM_TRANSITIONS)]
        pred_rows.append({
            "family": str(entry["family"]),
            "block": int(entry["block"]),
            "arm": str(entry["arm"]),
            "scale": str(entry["scale"]),
            "risk": [float(r["risk"]) for r in recs],
            "warning": [bool(r["warning"]) for r in recs],
            "final": [float(r["final"]) for r in recs],
        })
        comp_rows.append({
            "family": str(entry["family"]),
            "block": int(entry["block"]),
            "arm": str(entry["arm"]),
            "scale": str(entry["scale"]),
            "trajectory_id": tid,
            "adapter_sha256": str(entry["adapter_sha256"]),
            "mean_max_softmax_conf_drop": [float(r["mean_max_softmax_conf_drop"]) for r in recs],
            "measured_geom_drift": [float(r["measured_geom_drift"]) for r in recs],
            "latency_ms": [float(r["latency_ms"]) for r in recs],
        })

    pred_rows.sort(key=lambda r: (FAMILIES.index(r["family"]), r["block"], CELLS.index((r["arm"], r["scale"]))))
    comp_rows.sort(key=lambda r: (FAMILIES.index(r["family"]), r["block"], CELLS.index((r["arm"], r["scale"]))))
    pred_path = write_jsonl_lf(witness_dir / "locked_predictions.jsonl", pred_rows)
    comp_path = write_jsonl_lf(witness_dir / "locked_comparators.jsonl", comp_rows)

    lock_payload = {
        "schema": "starbody.study_x.global_lock.v1",
        "study_id": STUDY_ID,
        "global_lock_utc": utc_now_iso(),
        "manifest_sha256": sha256_file(root / "study_x_manifest.json"),
        "witness_chain_sha256": sha256_file(chain_path),
        "witness_chain_head_sha256": head_sha,
        "witness_record_count": int(total_recs),
        "trajectory_count": int(len(sched)),
        "locked_predictions_sha256": sha256_file(pred_path),
        "locked_comparators_sha256": sha256_file(comp_path),
        "external_timestamp_note": "Publish/timestamp global_lock_receipt SHA-256 externally before running evaluator.",
    }
    witness_sk = load_role_signing_key(witness_priv_dir)
    env = sign_role_envelope(lock_payload, witness_sk, context=CTX_GLOBAL_LOCK, role="witness")
    lock_path = write_json_lf(witness_dir / "global_lock_receipt.json", env)
    return {
        "global_lock_path": str(lock_path),
        "global_lock_sha256": sha256_file(lock_path),
        "locked_predictions_path": str(pred_path),
        "locked_predictions_sha256": lock_payload["locked_predictions_sha256"],
        "locked_comparators_path": str(comp_path),
        "witness_record_count": int(total_recs),
    }
