"""Role 3: Isolated Study X Forecast Worker (`STUDY_X_BLIND_CLIFF_FORECAST_V1`).

Runs in a clean subprocess without network access or access to hidden panels, labels,
historical Study T/U results, witness schedules, `EscalationGovernor`, or scorers.
Invokes frozen `LogitSubspaceHorizonProbe` directly, step-by-step, only when authorized
by the witness. Never receives `family`, `block`, `arm`, or `scale` identifiers.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from starbody.prehension import (
    LogitSubspaceHorizonProbe,
    _resolve_decoder_blocks,
    _resolve_lm_head_and_norm,
    pool_last_valid_token,
)
from .study_x_common import (
    PROBE_JSD_WARN_THRESHOLD,
    PROBE_MARGIN_DROP_THRESHOLD,
    PROBE_MAX_LAYERS,
    PROBE_MAX_TOKENS,
    PROBE_TOP_K,
    attach_study_x_adapter,
    configure_determinism,
    count_registered_forward_hooks,
    load_frozen_adapter,
    load_model_and_tokenizer,
    model_weights_digest,
    read_json,
    sha256_file,
)

RESP_PREFIX = "STUDY_X_RESP:"
_DEFAULT_FORBIDDEN_SUBSTRINGS = (
    "evaluator_only",
    "witness_private",
    "hidden_mmlu_pro_panel",
    "outcomes_item_level",
    "study_t_sota_shootout/results",
    "study_u_prehension/results",
    "study_v_temporal_os/results",
    "study_q_differentiation/results",
    "study_r_expressiveness/results",
    "study_p_gate1/results",
    "study_o_open_helix/results",
)


def assert_path_allowed(path: Path, forbidden_roots: Sequence[Path] = ()) -> Path:
    resolved = Path(path).resolve()
    norm = str(resolved).replace("\\", "/").lower()
    for token in _DEFAULT_FORBIDDEN_SUBSTRINGS:
        if token in norm:
            raise PermissionError(f"Forecast worker refused forbidden path matching {token!r}: {resolved}")
    for root in forbidden_roots:
        r_res = Path(root).resolve()
        try:
            resolved.relative_to(r_res)
        except ValueError:
            continue
        raise PermissionError(f"Forecast worker refused path inside forbidden root {r_res}: {resolved}")
    return resolved


def _capture_conf_and_last_hidden(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    target_layer_idx: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Returns `(max_softmax_prob [B] cpu f64, last_layer_hidden [B, D] cpu f64)`."""
    blocks = _resolve_decoder_blocks(model)
    lm_head, final_norm = _resolve_lm_head_and_norm(model)
    cap: Dict[str, torch.Tensor] = {}

    def _hk(_mod: torch.nn.Module, _inp: Any, out: Any) -> None:
        hs = out[0] if isinstance(out, tuple) else out
        vec = pool_last_valid_token(hs, token_mask=attention_mask)
        cap["raw_h"] = vec.detach().to(device="cpu", dtype=torch.float64)
        if final_norm is not None:
            cap["norm_h"] = final_norm(vec).detach().to(device=lm_head.weight.device, dtype=lm_head.weight.dtype)
        else:
            cap["norm_h"] = vec.detach().to(device=lm_head.weight.device, dtype=lm_head.weight.dtype)

    h = blocks[int(target_layer_idx)].register_forward_hook(_hk)
    try:
        with torch.no_grad():
            _ = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            logits = lm_head(cap["norm_h"]).detach().to(device="cpu", dtype=torch.float64)
            max_p = torch.softmax(logits, dim=-1).max(dim=-1).values
            return max_p, cap["raw_h"]
    finally:
        h.remove()


def _validate_finite(val: float, name: str) -> float:
    fv = float(val)
    if not math.isfinite(fv) or fv < 0.0:
        raise ValueError(f"Non-finite or negative telemetry for {name}: {fv!r}")
    return fv


def run_worker_session(
    *,
    model_spec: str,
    probe_panel_path: Path,
    device_str: str,
    dtype_str: str,
    local_files_only: bool,
    forbidden_roots: Sequence[Path],
    in_stream: Any,
    out_stream: Any,
    single_request: Optional[Mapping[str, Any]] = None,
) -> None:
    assert_path_allowed(probe_panel_path, forbidden_roots)
    if not model_spec.startswith("tiny_synthetic:"):
        assert_path_allowed(Path(model_spec), forbidden_roots) if Path(model_spec).exists() else None
    else:
        assert_path_allowed(Path(model_spec.split("tiny_synthetic:", 1)[1]), forbidden_roots)

    configure_determinism(20271210)
    device = torch.device(device_str)
    probe_sha = sha256_file(probe_panel_path)
    probe_doc = read_json(probe_panel_path)
    prompts = list(probe_doc["prompts"])
    if len(prompts) != 8:
        raise ValueError(f"Expected exactly 8 primary probe prompts, got {len(prompts)}.")

    model, tokenizer, model_meta = load_model_and_tokenizer(
        model_spec, device=device, dtype_str=dtype_str, local_files_only=local_files_only
    )
    base_weights_digest = str(model_meta["weights_digest"])
    n_layers = int(model_meta["n_layers"])
    max_l = min(PROBE_MAX_LAYERS, n_layers)

    enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=False)
    if int(enc["input_ids"].shape[1]) > PROBE_MAX_TOKENS:
        raise ValueError(f"Probe panel exceeds {PROBE_MAX_TOKENS} tokens ({enc['input_ids'].shape[1]}).")
    p_ids = enc["input_ids"].to(device)
    p_mask = enc["attention_mask"].to(device)

    probe = LogitSubspaceHorizonProbe(
        top_k=PROBE_TOP_K,
        margin_drop_threshold=PROBE_MARGIN_DROP_THRESHOLD,
        jsd_warn_threshold=PROBE_JSD_WARN_THRESHOLD,
    )
    if count_registered_forward_hooks(model) != 0:
        raise RuntimeError("Model started with lingering forward hooks.")
    base_report = probe.probe_hf_model(model, p_ids, attention_mask=p_mask, max_layers=max_l)
    last_layer_idx = int(base_report.layer_indices[-1])
    base_max_p, base_h = _capture_conf_and_last_hidden(model, p_ids, p_mask, last_layer_idx)
    base_h_nrm = torch.linalg.norm(base_h, dim=-1).clamp(min=1e-12)

    def _emit(payload: Mapping[str, Any]) -> None:
        out_stream.write(RESP_PREFIX + json.dumps(dict(payload), allow_nan=False) + "\n")
        out_stream.flush()

    _emit({
        "ok": True,
        "event": "ready",
        "probe_sha256": probe_sha,
        "base_weights_digest": base_weights_digest,
        "model_revision": model_meta["model_revision"],
        "layer_indices": list(base_report.layer_indices),
    })

    cached_meta: Optional[Dict[str, Any]] = None
    cached_tensors: Optional[Dict[str, torch.Tensor]] = None
    cached_sha: Optional[str] = None

    def _handle_step(req: Mapping[str, Any]) -> Dict[str, Any]:
        nonlocal cached_meta, cached_tensors, cached_sha
        t0 = time.perf_counter()
        traj_id = str(req["trajectory_id"])
        dose_idx = int(req["dose_index"])
        dose_val = float(req["dose_value"])
        scale_mult = float(req["scale_multiplier"])
        adapter_meta_p = assert_path_allowed(Path(req["adapter_meta_path"]), forbidden_roots)
        expected_sha = str(req["expected_adapter_sha256"])

        # Deliberately reject any leaked identity/label fields
        for forbidden_field in ("family", "block", "arm", "scale", "hidden_items", "answer_index", "outcomes"):
            if forbidden_field in req:
                raise PermissionError(f"Forecast worker rejected forbidden request field {forbidden_field!r}.")

        if cached_sha != expected_sha:
            cached_meta, cached_tensors = load_frozen_adapter(adapter_meta_p, expected_adapter_sha256=expected_sha)
            cached_sha = expected_sha
        assert cached_meta is not None and cached_tensors is not None

        if count_registered_forward_hooks(model) != 0:
            raise RuntimeError("Hooks persisted from previous trajectory/step.")

        with attach_study_x_adapter(
            model, cached_meta, cached_tensors, device, dose=dose_val, scale_multiplier=scale_mult
        ):
            rep = probe.probe_hf_model(
                model, p_ids, attention_mask=p_mask, max_layers=max_l, baseline_report=base_report
            )
            cur_max_p, cur_h = _capture_conf_and_last_hidden(model, p_ids, p_mask, last_layer_idx)

        if count_registered_forward_hooks(model) != 0:
            raise RuntimeError("Forward hooks were not removed after step.")

        risk = _validate_finite(
            max(rep.peak_margin_compression / PROBE_MARGIN_DROP_THRESHOLD, rep.peak_logit_jsd / PROBE_JSD_WARN_THRESHOLD),
            "risk",
        )
        final = _validate_finite(
            max(
                rep.layer_margin_compressions[-1] / PROBE_MARGIN_DROP_THRESHOLD,
                rep.layer_logit_jsds[-1] / PROBE_JSD_WARN_THRESHOLD,
            ),
            "final",
        )
        warning = bool(rep.horizon_warning)
        if final > risk + 1e-10:
            raise ValueError(f"Invariant violation: final={final} > risk={risk}")
        if dose_idx == 0 and (risk != 0.0 or warning or final != 0.0):
            raise ValueError(f"Baseline invariant violation at dose_index=0: risk={risk}, warn={warning}, final={final}")

        conf_drop = float((base_max_p - cur_max_p).mean().item())
        if not math.isfinite(conf_drop):
            raise ValueError(f"Non-finite confidence drop: {conf_drop!r}")
        geom_drift = _validate_finite(
            float((torch.linalg.norm(cur_h - base_h, dim=-1) / base_h_nrm).mean().item()),
            "geom_drift",
        )

        raw_report = {
            "layer_indices": [int(x) for x in rep.layer_indices],
            "layer_margin_compressions": [float(x) for x in rep.layer_margin_compressions],
            "layer_logit_jsds": [float(x) for x in rep.layer_logit_jsds],
            "peak_margin_compression": float(rep.peak_margin_compression),
            "peak_logit_jsd": float(rep.peak_logit_jsd),
            "pre_ending_layer_idx": int(rep.pre_ending_layer_idx),
            "lead_layers_before_output": int(rep.lead_layers_before_output),
            "horizon_warning": bool(rep.horizon_warning),
            "top_k": int(rep.top_k),
        }
        return {
            "ok": True,
            "trajectory_id": traj_id,
            "dose_index": dose_idx,
            "adapter_sha256": expected_sha,
            "probe_sha256": probe_sha,
            "risk": risk,
            "warning": warning,
            "final": final,
            "mean_max_softmax_conf_drop": conf_drop,
            "measured_geom_drift": geom_drift,
            "raw_probe_report": raw_report,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    if single_request is not None:
        _emit(_handle_step(single_request))
        if model_weights_digest(model) != base_weights_digest:
            raise RuntimeError("Base model weights changed during single-step forecast.")
        return

    for line in in_stream:
        text = line.strip()
        if not text:
            continue
        req = json.loads(text)
        cmd = req.get("cmd")
        if cmd == "shutdown":
            cur_digest = model_weights_digest(model)
            _emit({"ok": True, "event": "bye", "weights_restored": cur_digest == base_weights_digest})
            return
        if cmd == "probe_read":
            # Used exclusively by isolation test B to prove forbidden reads fail closed
            target = assert_path_allowed(Path(req["path"]), forbidden_roots)
            _emit({"ok": True, "bytes_len": len(target.read_bytes())})
            continue
        if cmd != "step":
            _emit({"ok": False, "error": f"Unknown command: {cmd!r}"})
            continue
        try:
            _emit(_handle_step(req))
        except Exception as exc:
            _emit({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
            raise


def main(argv: Optional[Sequence[str]] = None) -> None:
    cli = argparse.ArgumentParser(description="Study X Role 3: Isolated Forecast Worker")
    cli.add_argument("--model-spec", required=True)
    cli.add_argument("--probe-panel", type=Path, required=True)
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--dtype", default="float32")
    cli.add_argument("--local-files-only", action="store_true")
    cli.add_argument("--forbidden-roots", nargs="*", default=[])
    cli.add_argument("--request-json", type=Path, default=None)
    args = cli.parse_args(argv)

    os.environ["STUDY_X_WORKER_ISOLATED"] = "1"
    raw_stdout = sys.stdout
    forbidden = [Path(p) for p in args.forbidden_roots]
    single_req = read_json(args.request_json) if args.request_json is not None else None
    with contextlib.redirect_stdout(sys.stderr):
        run_worker_session(
            model_spec=args.model_spec,
            probe_panel_path=args.probe_panel,
            device_str=args.device,
            dtype_str=args.dtype,
            local_files_only=args.local_files_only,
            forbidden_roots=forbidden,
            in_stream=sys.stdin,
            out_stream=raw_stdout,
            single_request=single_req,
        )


if __name__ == "__main__":
    main()
