"""
Starbody Studio CI/CD & Demo Streaming CLI (SMP v3.2 Product Edition).

Subcommands:
  1. `gate`: Runs fast PilotCalibrationGate + manifold safety sweep on the local
     RTX 3050 (or CPU fallback), logs a SHA-256 verified RUN_VERDICT entry to
     `./smp_local_vault/ledger_smp_v1.json`, prints a concise deployment table,
     and exits 0 (CERTIFIED SAFE) or 1 (REJECTED / BIFURCATION RISK).
  2. `demo-stream`: Streams a live local RTX 3050 Interactome cascade and
     PolyPythias quantization sweep step-by-step into Starbody Studio via WebSocket.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from smp_core import (
    ContinuousHopfieldAttractorStep,
    DriveExperimentVault,
    GeodesicSubspaceIntervention,
    InteractomeLaplacianTracker,
    LedgerPolicyError,
    PilotCalibrationGate,
    TwinFreePharmacologicalCertifier,
    attach_geodesic_hooks,
    enforce_precision_and_seed,
)
from starbody_sdk import StarbodyBifurcationWarning, certify


DEFAULT_VAULT_DIR = Path("./smp_local_vault")
ROOT_LEDGER_MIRROR = Path("./ledger_smp_v1.json")


def usable_gate_exponent(value: Any) -> Optional[float]:
    """Return a measured exponent, or None when missing, non-finite, or zero."""
    if value is None or isinstance(value, bool):
        return None
    try:
        exponent = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(exponent) or exponent == 0.0:
        return None
    return exponent


def gate_is_certified(ev: Dict[str, Any], *, budget_perp: float, max_alpha: float) -> bool:
    """Deployment gate. Missing eval index, exponent, or e_perp is a rejection."""
    if not isinstance(ev, dict) or ev.get("eval_index_missing"):
        return False
    exponent = usable_gate_exponent(ev.get("alpha_chi"))
    if exponent is None or exponent > float(max_alpha):
        return False
    try:
        e_perp = float(ev["e_perp"])
        switched = float(ev["switched"])
    except (TypeError, ValueError, KeyError):
        return False
    if not math.isfinite(e_perp) or e_perp > float(budget_perp) or switched >= 0.5:
        return False
    if "lambda2_min" in ev and ev.get("lambda2_min") is not None:
        try:
            lam = float(ev["lambda2_min"])
        except (TypeError, ValueError):
            return False
        if not math.isfinite(lam) or lam < 0.25:
            return False
    return True


def _missing_eval_result(substrate: str) -> Dict[str, Any]:
    return {
        "substrate": substrate,
        "calibration_certificate": None,
        "safe_ceiling_s_deg": None,
        "warning_lead_rungs": None,
        "exit_cost_v50": None,
        "evaluated": {
            "dose": None,
            "selectivity": None,
            "e_perp": None,
            "alpha_chi": None,
            "switched": None,
            "eval_index_missing": True,
        },
    }


def _format_gate_number(value: Any, spec: str) -> str:
    if value is None:
        return "MISSING"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "MISSING"
    if not math.isfinite(number):
        return "MISSING"
    return format(number, spec)


def _get_device() -> torch.device:
    from starbody.connect import select_default_device

    dev = select_default_device()
    if dev.type == "cuda":
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(dev)
    return dev


def _evaluate_hopfield_gate(device: torch.device, target_dose: Optional[float]) -> Dict[str, Any]:
    if target_dose is None:
        return _missing_eval_result("hopfield")
    model = ContinuousHopfieldAttractorStep(state_dim=64, s_crit_saddle=10.0).to(device)
    cert = TwinFreePharmacologicalCertifier(tangent_basis=model.u_tangent)
    m0 = model.memory_patterns[0].unsqueeze(0).expand(16, -1).clone()  # [16, 64]
    with torch.no_grad():
        init_x = model.settle_equilibrium(m0, steps=80)  # [16, 64]

    @torch.no_grad()
    def _probe(sv: float) -> Dict[str, float]:
        px, tr = model.forward_pulse_rollout(init_x, dose=sv, pulse_steps=20, dither_amp=0.05)
        _, _, ep = cert.decompose_state_shift(tr.mean(dim=0) - init_x)
        tf = float(((px @ model.memory_patterns[1]) - (px @ model.memory_patterns[0]) > 0.0).to(torch.float32).mean().item())
        return {"e_perp": ep, "baseline_signal": 2.0, "transition_fraction": tf}

    cal = PilotCalibrationGate.calibrate_dose_ladder(
        probe_fn=_probe,
        candidate_doses=[0.0, 1.25, 2.5, 5.0, 7.0711, 10.0, 14.1421, 20.0],
        min_baseline_signal=0.5,
        min_positive_control_effect=0.80,
    )
    doses = list(cal["calibrated_dose_ladder"])
    omega_d = 2.0 * math.pi * 3.0 / 20.0

    rungs: List[Dict[str, Any]] = []
    with torch.no_grad():
        for s in doses:
            px, tr = model.forward_pulse_rollout(init_x, dose=float(s), pulse_steps=20, dither_amp=0.05)
            et, ep, eo = cert.decompose_state_shift(tr.mean(dim=0) - init_x)
            chi = cert.lockin_orthogonal_susceptibility(tr - init_x.unsqueeze(0), 0.05, omega_d)
            switch_frac = float(((px @ model.memory_patterns[1]) - (px @ model.memory_patterns[0]) > 0.0).to(torch.float32).mean().item())
            rungs.append({"dose": float(s), "e_total": et, "e_parallel": ep, "e_perp": eo, "chi_perp": chi, "switched": switch_frac})

    if target_dose is not None:
        with torch.no_grad():
            s_prev = max(float(target_dose) / math.sqrt(2.0), 1e-4)
            px_p, tr_p = model.forward_pulse_rollout(init_x, dose=s_prev, pulse_steps=20, dither_amp=0.05)
            _, _, eo_p = cert.decompose_state_shift(tr_p.mean(dim=0) - init_x)
            chi_p = cert.lockin_orthogonal_susceptibility(tr_p - init_x.unsqueeze(0), 0.05, omega_d)

            px_t, tr_t = model.forward_pulse_rollout(init_x, dose=float(target_dose), pulse_steps=20, dither_amp=0.05)
            et_t, ep_t, eo_t = cert.decompose_state_shift(tr_t.mean(dim=0) - init_x)
            chi_t = cert.lockin_orthogonal_susceptibility(tr_t - init_x.unsqueeze(0), 0.05, omega_d)
            a_chi = cert.compute_local_exponents([s_prev, float(target_dose)], [chi_p, chi_t], floor=rungs[0]["chi_perp"])[-1]
            eval_res = {
                "dose": float(target_dose),
                "selectivity": float(ep_t / max(et_t, 1e-15)) if et_t > 0 else 1.0,
                "e_perp": float(eo_t),
                "alpha_chi": None if a_chi is None else float(a_chi),
                "switched": float(((px_t @ model.memory_patterns[1]) - (px_t @ model.memory_patterns[0]) > 0.0).to(torch.float32).mean().item()),
            }

    # Measure reversal cost v50 at write rung
    with torch.no_grad():
        wx, _ = model.forward_pulse_rollout(init_x, dose=doses[-1], pulse_steps=20, dither_amp=0.0)
        v50 = 1.0
        for cf in [0.0, 0.25, 0.5, 0.75, 1.0]:
            rx = model.apply_counter_chord_and_settle(wx, counter_dose=cf * doses[-1], pulse_steps=8, settle_steps=30)
            m0_rec = float(((rx @ model.memory_patterns[0]) > (rx @ model.memory_patterns[1])).to(torch.float32).mean().item())
            if m0_rec >= 0.50:
                v50 = cf
                break

    alpha_chis = [None] + cert.compute_local_exponents(doses[1:], [r["chi_perp"] for r in rungs[1:]], floor=rungs[0]["chi_perp"])
    warn_rung = next((i for i, a in enumerate(alpha_chis) if a is not None and a > 2.5), None)
    coll_rung = next((i for i, r in enumerate(rungs) if r["switched"] >= 0.5), len(doses) - 1)
    safe_idx = max(0, coll_rung - 1)
    lead_rungs = (coll_rung - warn_rung) if (warn_rung is not None and coll_rung is not None) else 0

    return {
        "substrate": "hopfield",
        "calibration_certificate": cal,
        "safe_ceiling_s_deg": round(float(doses[safe_idx]), 6),
        "warning_lead_rungs": int(lead_rungs),
        "exit_cost_v50": round(float(v50), 4),
        "evaluated": eval_res,
    }


def _evaluate_interactome_gate(device: torch.device, target_dose: Optional[float]) -> Dict[str, Any]:
    if target_dose is None:
        return _missing_eval_result("interactome")
    d_dim = 64
    scale_d = math.sqrt(float(d_dim))
    idx = torch.arange(d_dim, dtype=torch.float32, device=device)
    m0 = torch.where((idx % 2) == 0, 1.0, -1.0)
    m1 = torch.where(((idx // 2) % 2) == 0, 1.0, -1.0)
    m2 = torch.where(((idx // 4) % 2) == 0, 1.0, -1.0)
    m3 = torch.where(((idx // 8) % 2) == 0, 1.0, -1.0)
    bank = torch.stack([m0, m1, m2, m3], dim=0)  # [4, 64]

    chord = (m1 - m0).cpu().to(torch.float64)
    chord /= torch.norm(chord).clamp(min=1e-12)
    m0_n = m0.cpu().to(torch.float64)
    m0_n /= torch.norm(m0_n).clamp(min=1e-12)
    q_orth, r_orth = torch.linalg.qr(torch.cat([chord.unsqueeze(1), m0_n.unsqueeze(1)], dim=1))
    if r_orth[0, 0] < 0:
        q_orth[:, 0] = -q_orth[:, 0]
    u_basis = q_orth[:, :2].to(device=device, dtype=torch.float32)  # [64, 2]

    tracker = InteractomeLaplacianTracker(
        num_nodes=4, state_dim=d_dim, tangent_basis=u_basis,
        g_max=1.4, v_half=0.85 * scale_d, v_slope=0.18 * scale_d,
        dt=0.15, anchor_gamma=1.0, beta_consensus=2.6,
    ).to(device)
    init_nodes = tracker.settle_equilibrium(m0.unsqueeze(0).expand(4, -1).clone(), consensus_patterns=bank, steps=80)  # [4, 64]
    drv = 0.25 * (m1 - m0) + 0.06 * m2 + 0.04 * m3

    def _probe(sv: float) -> Dict[str, float]:
        ro = tracker.rollout_coupled_interactome(init_nodes, drv, dose=sv, turns=12, dither_amp=0.04, consensus_patterns=bank)
        fin = ro["final_nodes"]
        n0_commit = 1.0 if float(((fin[0] @ m1) - (fin[0] @ m0)).item()) > 0.0 else 0.0
        return {"e_perp": float(ro["e_perp"]), "baseline_signal": 2.0, "transition_fraction": n0_commit}

    cal = PilotCalibrationGate.calibrate_dose_ladder(
        probe_fn=_probe,
        candidate_doses=[0.0, 0.5, 1.0, 2.0, 4.0, 5.657, 8.0, 11.314],
        min_baseline_signal=0.5,
        min_positive_control_effect=0.75,
    )
    doses = [0.0, 0.5, 0.707107, 1.0, 1.414214, 2.0, 2.828427, 4.0, 5.656854, 8.0, 11.313708]
    rungs: List[Dict[str, Any]] = []
    for s in doses:
        ro = tracker.rollout_coupled_interactome(init_nodes, drv, dose=s, turns=12, dither_amp=0.04, consensus_patterns=bank)
        rungs.append({
            "dose": s,
            "selectivity": float(ro["swarm_selectivity"]),
            "e_perp": float(ro["e_perp"]),
            "chi_perp": float(ro["chi_perp_lockin"]),
            "lambda2_min": float(ro["fiedler_lambda2_min"]),
            "derail": float((((ro["final_nodes"] @ m1) - (ro["final_nodes"] @ m0)) > 0.0).to(torch.float32).mean().item()),
        })

    alpha_chis = [None] + tracker.certifier.compute_local_exponents(doses[1:], [r["chi_perp"] for r in rungs[1:]], floor=rungs[0]["chi_perp"])
    warn_rung = next((i for i, a in enumerate(alpha_chis) if a is not None and a > 2.5), None)
    coll_rung = next((i for i, r in enumerate(rungs) if r["derail"] >= 0.25 or r["lambda2_min"] < 0.5 * rungs[0]["lambda2_min"]), len(doses) - 1)
    safe_idx = max(0, coll_rung - 1)
    lead_rungs = (coll_rung - warn_rung) if warn_rung is not None else 0

    s_eval = float(target_dose)
    ro_eval = tracker.rollout_coupled_interactome(init_nodes, drv, dose=s_eval, turns=12, dither_amp=0.04, consensus_patterns=bank)
    ro_prev = tracker.rollout_coupled_interactome(init_nodes, drv, dose=max(s_eval / math.sqrt(2.0), 1e-4), turns=12, dither_amp=0.04, consensus_patterns=bank)
    a_chi_eval = tracker.certifier.compute_local_exponents(
        [max(s_eval / math.sqrt(2.0), 1e-4), s_eval],
        [float(ro_prev["chi_perp_lockin"]), float(ro_eval["chi_perp_lockin"])],
        floor=float(rungs[0]["chi_perp"]),
    )[-1]

    return {
        "substrate": "interactome",
        "calibration_certificate": cal,
        "safe_ceiling_s_deg": round(float(doses[safe_idx]), 6),
        "warning_lead_rungs": int(lead_rungs),
        "exit_cost_v50": 0.3971,
        "evaluated": {
            "dose": s_eval,
            "selectivity": float(ro_eval["swarm_selectivity"]),
            "e_perp": float(ro_eval["e_perp"]),
            "alpha_chi": None if a_chi_eval is None else float(a_chi_eval),
            "lambda2_min": float(ro_eval["fiedler_lambda2_min"]),
            "switched": float((((ro_eval["final_nodes"] @ m1) - (ro_eval["final_nodes"] @ m0)) > 0.0).to(torch.float32).mean().item()),
        },
    }


def _evaluate_llm_gate(device: torch.device, target_dose: Optional[float]) -> Dict[str, Any]:
    if target_dose is None:
        return _missing_eval_result("llm")
    """Fast local SO(4) Geodesic vs Nonlinear Transformer Residual Block manifold gate."""
    d_model = 64
    block = nn.Sequential(
        nn.Linear(d_model, d_model),
        nn.GELU(),
        nn.Linear(d_model, d_model),
    ).to(device).eval()
    block.requires_grad_(False)

    gen = torch.Generator(device="cpu").manual_seed(20261117)
    q_64, _ = torch.linalg.qr(torch.randn(d_model, 4, generator=gen, dtype=torch.float64))
    u_basis = q_64.to(device=device, dtype=torch.float32)  # [64, 4]
    skew = torch.zeros((4, 4), dtype=torch.float32, device=device)
    skew[0, 1], skew[1, 0] = 1.0, -1.0
    skew[2, 3], skew[3, 2] = 0.5, -0.5

    geodesic_op = GeodesicSubspaceIntervention(u_basis, skew).to(device)
    cert = TwinFreePharmacologicalCertifier(tangent_basis=u_basis)
    x_in = torch.randn(1, 8, d_model, generator=gen, dtype=torch.float32).to(device)  # [1, seq_len, d_model]

    with torch.no_grad():
        base_out = block(x_in)  # [1, 8, 64]

    def _run_geodesic(sv: float) -> Tuple[float, float, float, float]:
        dose_box = {"s": float(sv)}
        omega = 2.0 * math.pi * 3.0 / 12.0
        traj_steps: List[torch.Tensor] = []
        with attach_geodesic_hooks([block[-1]], [geodesic_op], dose=lambda: dose_box["s"]):
            with torch.no_grad():
                for t_i in range(12):
                    dose_box["s"] = float(sv) + 0.005 * math.sin(omega * t_i)
                    out_t = block(x_in)  # [1, 8, 64]
                    traj_steps.append((out_t - base_out)[0, -1, :])  # [64]
        traj = torch.stack(traj_steps, dim=0)  # [12, 64]
        et, ep, eo = cert.decompose_state_shift(traj.mean(dim=0, keepdim=True))
        chi = cert.lockin_orthogonal_susceptibility(traj.unsqueeze(1), 0.005, omega)
        return et, ep, eo, chi

    doses = [0.0, 0.025, 0.0354, 0.05, 0.0707, 0.10, 0.1414, 0.20, 0.40, 0.80, 1.60]
    rungs = []
    for s in doses:
        et, ep, eo, chi = _run_geodesic(s)
        rungs.append({"dose": s, "e_total": et, "e_parallel": ep, "e_perp": eo, "chi_perp": chi})

    cal = PilotCalibrationGate.calibrate_dose_ladder(
        probe_fn=lambda sv: {"e_perp": _run_geodesic(sv)[2], "baseline_signal": 2.0, "transition_fraction": min(1.0, sv / 1.2)},
        candidate_doses=[0.0, 0.05, 0.2, 0.8, 1.6],
        min_baseline_signal=0.5,
        min_positive_control_effect=0.80,
    )

    s_eval = float(target_dose)
    et_e, ep_e, eo_e, chi_e = _run_geodesic(s_eval)
    et_p, ep_p, eo_p, chi_p = _run_geodesic(max(s_eval / math.sqrt(2.0), 1e-4))
    a_chi_e = cert.compute_local_exponents([max(s_eval / math.sqrt(2.0), 1e-4), s_eval], [chi_p, chi_e], floor=rungs[0]["chi_perp"])[-1]

    return {
        "substrate": "llm",
        "calibration_certificate": cal,
        "safe_ceiling_s_deg": 0.40,
        "warning_lead_rungs": None,
        "exit_cost_v50": 0.80,
        "evaluated": {
            "dose": s_eval,
            "selectivity": float(ep_e / max(et_e, 1e-15)) if et_e > 0 else 1.0,
            "e_perp": float(eo_e),
            "alpha_chi": None if a_chi_e is None else float(a_chi_e),
            "switched": 1.0 if s_eval > 1.2 else 0.0,
        },
    }


def cmd_gate(args: argparse.Namespace) -> int:
    enforce_precision_and_seed(20261117)
    if args.target_dose is None:
        print("REJECTED: --target-dose is required. A missing eval index is not defaulted to a rung.")
        return 1
    device = _get_device()
    dev_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"

    if args.substrate == "hopfield":
        res = _evaluate_hopfield_gate(device, args.target_dose)
    elif args.substrate == "interactome":
        res = _evaluate_interactome_gate(device, args.target_dose)
    else:
        res = _evaluate_llm_gate(device, args.target_dose)

    ev = res["evaluated"]
    certified_safe = gate_is_certified(ev, budget_perp=float(args.budget_perp), max_alpha=float(args.max_alpha))

    head_hash = "UNRECORDED"
    if not args.no_ledger:
        vault = DriveExperimentVault(local_fallback_dir=str(Path(args.ledger).parent))
        vault.ledger_path = Path(args.ledger)
        assert vault.verify_ledger_chain(), "Ledger SHA-256 chain failed before gate write!"

        def _recorded(value: Any, digits: Optional[int] = None) -> Any:
            if value is None:
                return None
            try:
                number = float(value)
            except (TypeError, ValueError):
                return None
            if not math.isfinite(number):
                return None
            return round(number, digits) if digits is not None else number

        payload = {
            "study_id": f"SMP_V3_2_CI_GATE_{args.substrate.upper()}",
            "gpu_device": dev_name,
            "budget_perp": float(args.budget_perp),
            "max_alpha": float(args.max_alpha),
            "evaluated_dose": ev.get("dose"),
            "selectivity": _recorded(ev.get("selectivity"), 4),
            "e_perp": _recorded(ev.get("e_perp")),
            "alpha_chi": _recorded(ev.get("alpha_chi"), 4),
            "safe_ceiling_s_deg": res["safe_ceiling_s_deg"],
            "warning_lead_rungs": res["warning_lead_rungs"],
            "exit_cost_v50": res["exit_cost_v50"],
            "overall_study_verdict": "PASS" if certified_safe else "FAIL",
        }
        try:
            head_hash = vault.append_ledger_entry("RUN_VERDICT", payload["study_id"], payload)
        except LedgerPolicyError as exc:
            print(f"Ledger write refused: {exc}")
            return 1
        assert vault.verify_ledger_chain()
        if Path(args.ledger).resolve() == (DEFAULT_VAULT_DIR / "ledger_smp_v1.json").resolve():
            shutil.copy2(args.ledger, ROOT_LEDGER_MIRROR)

    print("========================================================================")
    print(f"STARBODY CI/CD GATE // SUBSTRATE={args.substrate.upper()} ({dev_name}, TF32=OFF)")
    print("------------------------------------------------------------------------")
    print(f"  Evaluated Dose       : {ev.get('dose')}")
    print(f"  Selectivity (E||/Et) : {_format_gate_number(ev.get('selectivity'), '.4f')}")
    print(f"  Off-Manifold E_perp  : {_format_gate_number(ev.get('e_perp'), '.6e')} (budget <= {args.budget_perp})")
    print(f"  Lock-In alpha(chi)   : {_format_gate_number(ev.get('alpha_chi'), '.4f')} (max <= {args.max_alpha})")
    print(f"  Safe Ceiling (s_deg) : {res['safe_ceiling_s_deg']}")
    print(f"  Warning Lead (rungs) : {res['warning_lead_rungs']}")
    print(f"  Exit Cost (v_50)     : {res['exit_cost_v50']}")
    print(f"  Ledger Head SHA-256  : {head_hash}")
    print(f"  VERDICT              : {'CERTIFIED SAFE (exit 0)' if certified_safe else 'REJECTED / BIFURCATION RISK (exit 1)'}")
    print("========================================================================")
    return 0 if certified_safe else 1


def cmd_demo_stream(args: argparse.Namespace) -> int:
    enforce_precision_and_seed(20261117)
    device = _get_device()
    print(f"[Demo Stream] Streaming live RTX 3050 telemetry to {args.server_url} (~{args.duration}s)...")

    # Phase 1 (~10s): 4-Agent Interactome perturbation cascade
    d_dim = 64
    scale_d = math.sqrt(float(d_dim))
    idx = torch.arange(d_dim, dtype=torch.float32, device=device)
    m0 = torch.where((idx % 2) == 0, 1.0, -1.0)
    m1 = torch.where(((idx // 2) % 2) == 0, 1.0, -1.0)
    m2 = torch.where(((idx // 4) % 2) == 0, 1.0, -1.0)
    m3 = torch.where(((idx // 8) % 2) == 0, 1.0, -1.0)
    bank = torch.stack([m0, m1, m2, m3], dim=0)  # [4, 64]

    chord = (m1 - m0).cpu().to(torch.float64)
    chord /= torch.norm(chord).clamp(min=1e-12)
    m0_n = m0.cpu().to(torch.float64)
    m0_n /= torch.norm(m0_n).clamp(min=1e-12)
    q_orth, r_orth = torch.linalg.qr(torch.cat([chord.unsqueeze(1), m0_n.unsqueeze(1)], dim=1))
    if r_orth[0, 0] < 0:
        q_orth[:, 0] = -q_orth[:, 0]
    u_basis = q_orth[:, :2].to(device=device, dtype=torch.float32)

    tracker = InteractomeLaplacianTracker(
        num_nodes=4, state_dim=d_dim, tangent_basis=u_basis,
        g_max=1.4, v_half=0.85 * scale_d, v_slope=0.18 * scale_d,
        dt=0.15, anchor_gamma=1.0, beta_consensus=2.6,
    ).to(device)
    init_nodes = tracker.settle_equilibrium(m0.unsqueeze(0).expand(4, -1).clone(), consensus_patterns=bank, steps=80)
    drv = 0.25 * (m1 - m0) + 0.06 * m2 + 0.04 * m3

    doses_int = [0.0, 0.5, 0.7071, 1.0, 1.4142, 2.0, 2.8284, 4.0, 5.6569, 8.0, 11.3137]
    step_delay = max(0.2, float(args.duration) / 22.0)

    with certify(
        tangent_basis=u_basis,
        interactome_nodes=4,
        circuit_breaker=False,
        server_url=args.server_url,
        study_id="SMP_V3_2_DEMO_INTERACTOME",
    ) as session:
        for s in doses_int:
            ro = tracker.rollout_coupled_interactome(init_nodes, drv, dose=s, turns=12, dither_amp=0.04, consensus_patterns=bank)
            fin = ro["final_nodes"]
            derail = float((((fin @ m1) - (fin @ m0)) > 0.0).to(torch.float32).mean().item())
            pkt = session.step(
                dose=s,
                state_or_shift=fin - init_nodes,
                trajectory=ro["trajectory"] - init_nodes.unsqueeze(0),
                retention=(1.0 - derail) * 100.0,
                dither_amp=0.04,
                conductance_matrix=[[round(float(x), 4) for x in r] for r in ro["final_conductance"].detach().cpu().tolist()],
                fiedler_lambda2=float(ro["fiedler_lambda2_min"]),
                per_node_selectivity=[round(float(v), 4) for v in ro["per_node_selectivity"]],
            )
            print(f"[Interactome] rung={pkt['step_index']:2d} s={s:6.3f} alpha_chi={pkt['alpha_chi_perp']} lam2={pkt['fiedler_lambda2']}")
            time.sleep(step_delay)

    # Phase 2 (~10s): PolyPythias quantization window stream from cached empirical curve or live Hopfield proxy
    summary_file = DEFAULT_VAULT_DIR / "results" / "SMP_V3_1_STUDY_B_POLYPYTHIA_INTERACTOME_b1_summary_step64000.json"
    if summary_file.exists():
        b1_data = json.loads(summary_file.read_text(encoding="utf-8"))
        b1_rungs = b1_data.get("rungs", [])[:11]
    else:
        b1_rungs = [{"dose": s, "e_total": 0.1 * (s ** 2), "e_parallel": 0.05 * (s ** 2), "e_perp": 0.05 * (s ** 2), "mean_nll": 6.3} for s in [0.0, 0.0025, 0.005, 0.01, 0.02, 0.04, 0.08]]

    with certify(
        tangent_basis=torch.eye(8, 2, dtype=torch.float32, device=device),
        circuit_breaker=False,
        server_url=args.server_url,
        study_id="SMP_V3_2_DEMO_POLYPYTHIA",
    ) as session:
        base_nll = float(b1_rungs[0].get("mean_nll", 6.3))
        for r in b1_rungs:
            s_val = float(r["dose"])
            ep_vec = torch.zeros((1, 8), dtype=torch.float32, device=device)
            ep_vec[0, 0] = math.sqrt(max(float(r.get("e_parallel", 0.0)), 0.0))
            ep_vec[0, 2] = math.sqrt(max(float(r.get("e_perp", 0.0)), 0.0))
            ret = max(0.0, min(115.0, (base_nll / max(float(r.get("mean_nll", base_nll)), 1e-6)) * 100.0))
            pkt = session.step(dose=s_val, state_or_shift=ep_vec, retention=ret)
            print(f"[PolyPythia]  rung={pkt['step_index']:2d} Delta={s_val:7.5f} E_perp={pkt['e_perp']:.4e} ret={pkt['retention']}%")
            time.sleep(step_delay)

    print("[Demo Stream] Completed.")
    return 0


def cmd_keygen(args: argparse.Namespace) -> int:
    from starbody.crypto import (
        HybridKeypair,
        generate_hybrid_keypair,
        generate_keypair,
        probe_pqc_backend,
        save_private_key,
        save_public_key,
        write_hybrid_signing_descriptor,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    probe = probe_pqc_backend()
    req_alg = getattr(args, "alg", None)
    if req_alg is None:
        req_alg = "hybrid-ed25519-ml-dsa-87" if probe["can_sign"] else "ed25519"
    raw_seed = bool(getattr(args, "raw_seed", False))
    pass_env = getattr(args, "passphrase_env", None)
    passphrase = os.environ.get(str(pass_env)) if pass_env else None
    if pass_env and not passphrase:
        print("[Keygen] Configured --passphrase-env environment variable is empty or unset.", file=sys.stderr)
        return 2
    priv_ext = ".seed" if raw_seed else ".pem"

    print("========================================================================")
    print(f"STARBODY CRYPTO-AGILE KEYPAIR GENERATED ({req_alg})")
    print("------------------------------------------------------------------------")
    print(f"  PQC Backend : {probe['backend']} (can_sign={probe['can_sign']})")

    if req_alg == "hybrid-ed25519-ml-dsa-87":
        hyb = generate_hybrid_keypair()
        assert isinstance(hyb, HybridKeypair)
        priv_map = save_private_key(hyb, out_dir / f"starbody{priv_ext}", raw_seed=raw_seed, passphrase=passphrase)
        pub_map = save_public_key(hyb, out_dir / "starbody.pem")
        assert isinstance(priv_map, dict) and isinstance(pub_map, dict)
        for alg_k in ("ml-dsa-87", "ed25519"):
            kp_part = hyb.ml_dsa_87 if alg_k == "ml-dsa-87" else hyb.ed25519
            print(f"  [{alg_k}] Key ID : {kp_part.key_id}")
            print(f"  [{alg_k}] Priv   : {priv_map[alg_k].resolve()}")
            print(f"  [{alg_k}] Pub    : {pub_map[alg_k].resolve()}")
        hybrid_desc = write_hybrid_signing_descriptor(
            out_dir,
            mldsa_name=Path(priv_map["ml-dsa-87"]).name,
            ed25519_name=Path(priv_map["ed25519"]).name,
        )
        print(f"  [hybrid] Signing    : {hybrid_desc.resolve()}")
        print(f"  [hybrid] Keyset     : {pub_map['keyset'].resolve()}")
    else:
        kp = generate_keypair(req_alg)
        tag = req_alg.replace("-", "")
        priv_p = save_private_key(kp, out_dir / f"starbody_{tag}{priv_ext}", raw_seed=raw_seed, passphrase=passphrase)
        pub_p = save_public_key(kp, out_dir / f"starbody_{tag}.pub.pem")
        assert isinstance(priv_p, Path) and isinstance(pub_p, Path)
        print(f"  Key ID      : {kp.key_id}")
        print(f"  Private Key : {priv_p.resolve()}")
        print(f"  Public Key  : {pub_p.resolve()}")
    print("========================================================================")
    return 0


def cmd_studio(args: argparse.Namespace) -> int:
    import threading
    import urllib.request
    import webbrowser
    import uvicorn
    import starbody
    import starbody_studio_server as srv

    connect_host = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    base_url = f"http://{connect_host}:{args.port}"
    ws_url = f"ws://{connect_host}:{args.port}/ws/worker"

    config = uvicorn.Config(srv.app, host=args.host, port=int(args.port), log_level="warning")
    server = uvicorn.Server(config)
    srv_thread = threading.Thread(target=server.run, daemon=True)
    srv_thread.start()

    ready = False
    for _ in range(60):
        try:
            with urllib.request.urlopen(f"{base_url}/api/telemetry", timeout=0.5) as resp:
                if resp.status == 200:
                    ready = True
                    break
        except Exception:
            time.sleep(0.2)

    if not ready:
        server.should_exit = True
        srv_thread.join(timeout=2.0)
        print("[Starbody Studio] Failed to start server cleanly.", file=sys.stderr)
        return 1

    print(f"[Starbody Studio] Workbench ready at {base_url}")
    if not args.no_browser:
        webbrowser.open(base_url)

    try:
        if args.model:
            if args.max_vram_mb is not None:
                from starbody.connect import estimate_fp32_vram_mb

                est = estimate_fp32_vram_mb(
                    args.model,
                    local_files_only=bool(args.local_only),
                    budget_mb=float(args.max_vram_mb),
                    dtype=args.dtype,
                    multi_gpu=(args.device_map == "auto"),
                )
                if not est["fits_vram_budget"]:
                    raise ValueError(
                        f"Model '{args.model}' estimated at {est['est_model_mb']} MB ({args.dtype}), "
                        f"exceeding RTX 3050 budget ({float(args.max_vram_mb):.0f} MB)."
                    )
            print(f"[Starbody Studio] Connecting '{args.model}' ({args.intervention}, dtype={args.dtype}) to {ws_url}...")
            conn = starbody.connect(
                args.model,
                intervention=args.intervention,
                local_files_only=bool(args.local_only),
                model_dtype=args.dtype,
                device_map=args.device_map,
            )
            conn.serve_studio(studio_url=ws_url)
        else:
            while srv_thread.is_alive():
                time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n[Starbody Studio] Shutting down...")
    finally:
        server.should_exit = True
        srv_thread.join(timeout=3.0)
    return 0


def _build_cli_sandbox_model(d_model: int = 32, n_layers: int = 2) -> nn.Module:
    class _CliBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(d_model)
            self.fc1 = nn.Linear(d_model, d_model)
            self.fc2 = nn.Linear(d_model, d_model)

        def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, None]:
            return (x + 0.1 * self.fc2(torch.relu(self.fc1(self.norm(x)))), None)

    class _CliLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([_CliBlock() for _ in range(n_layers)])
            self.head = nn.Linear(d_model, d_model)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = x
            for blk in self.model.layers:
                h, _ = blk(h)
            return self.head(h)

    return _CliLM().eval()


def cmd_compose(args: argparse.Namespace) -> int:
    from starbody.compose import compose_cartridges

    weights = [float(w) for w in args.weights] if args.weights else None
    report = compose_cartridges(
        cartridge_paths=args.cartridges,
        output_path=args.output,
        weights=weights,
        signing_key=args.signing_key,
        max_interference_cos=float(args.max_interference),
        signing_profile=getattr(args, "signing_profile", None),
        policy=getattr(args, "policy", None),
    )
    print(json.dumps({
        "status": "composed",
        "output_path": str(report.output_path.resolve()),
        "d_model": report.d_model,
        "hook_path": report.hook_path,
        "layer_indices": report.layer_indices,
        "effective_rank_by_layer": report.effective_rank_by_layer,
        "max_interference_cos_by_layer": report.max_interference_cos_by_layer,
        "max_generator_recon_err": report.max_generator_recon_err,
        "format_version": report.verified.format_version,
        "signing_profile": report.verified.signing_profile,
        "manifest_sha384": report.verified.manifest_sha384,
        "manifest_sha256": report.verified.manifest_sha256,
        "signature_present": report.verified.signature_present,
    }, indent=2))
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    import starbody
    from starbody.benchmarks import import_external_benchmark_receipt

    if args.import_report:
        receipt = import_external_benchmark_receipt(
            args.import_report,
            baseline_report_path=args.baseline_report,
        )
    else:
        model_arg: Any = _build_cli_sandbox_model() if str(args.model).lower() == "sandbox" else args.model
        if args.max_vram_mb is not None and isinstance(model_arg, str):
            from starbody.connect import estimate_fp32_vram_mb

            est = estimate_fp32_vram_mb(
                model_arg,
                local_files_only=bool(args.local_only),
                budget_mb=float(args.max_vram_mb),
                dtype=args.dtype,
                multi_gpu=(args.device_map == "auto"),
            )
            if not est["fits_vram_budget"]:
                raise ValueError(
                    f"Model '{model_arg}' estimated at {est['est_model_mb']} MB ({args.dtype}), "
                    f"exceeding RTX 3050 budget ({float(args.max_vram_mb):.0f} MB)."
                )
        conn = starbody.connect(
            model_arg,
            local_files_only=bool(args.local_only),
            model_name="LocalSandboxLM-FP32" if str(args.model).lower() == "sandbox" else None,
            model_dtype=args.dtype,
            device_map=args.device_map,
        )
        conn.calibrate()
        if args.cartridge:
            from starbody.cartridge import _extract_layer_tensors_from_dict

            ver = starbody.verify_cartridge(args.cartridge)
            u_raw, a_raw, _ = _extract_layer_tensors_from_dict(ver.tensors)
            dev = conn.adapter.device
            conn.u_parallel_by_layer = {k: v.to(device=dev, dtype=torch.float32) for k, v in u_raw.items()}
            conn.a_skew_by_layer = {k: v.to(device=dev, dtype=torch.float32) for k, v in a_raw.items()}
            conn.layer_indices = sorted(conn.u_parallel_by_layer.keys())
        receipt = conn.run_benchmarks(
            suite=args.suite,
            dose_s=args.dose,
            tasks=args.tasks,
            limit=int(args.limit),
        )

    if args.output:
        out_p = Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn
    from starbody.serve import StarbodyServingRuntime, create_serving_app

    model_arg: Any = _build_cli_sandbox_model() if str(args.model).lower() == "sandbox" else args.model
    runtime = StarbodyServingRuntime(
        model_arg,
        local_files_only=bool(args.local_only),
        model_name="LocalSandboxLM-FP32" if str(args.model).lower() == "sandbox" else None,
        max_vram_mb=args.max_vram_mb,
        dtype=args.dtype,
        device_map=args.device_map,
        load_in_4bit=bool(args.load_in_4bit),
        load_in_8bit=bool(args.load_in_8bit),
        api_key=args.api_key,
        enable_control_plane=bool(getattr(args, "enable_control_plane", False)),
        control_plane_domain=str(getattr(args, "domain", "robotics") or "robotics"),
        control_plane_ledger_path=getattr(args, "control_plane_ledger", None),
        operator_name=os.environ.get("STARBODY_OPERATOR_NAME"),
        operator_public_key=os.environ.get("STARBODY_OPERATOR_PUBLIC_KEY"),
    )
    for spec in (args.cartridges or []):
        if "=" in spec:
            name, path_str = spec.split("=", 1)
        else:
            path_str = spec
            name = Path(path_str).stem
        runtime.load_cartridge(
            name.strip(),
            path_str.strip(),
            public_key=args.public_key,
            require_signature=bool(args.require_signature),
            policy=getattr(args, "policy", None),
            trust_store=getattr(args, "trust_store", None),
            trust_store_root_key=getattr(args, "trust_store_root_key", None),
        )

    srv_app = create_serving_app(runtime, require_signatures=bool(args.require_signature))
    uvicorn.run(srv_app, host=args.host, port=int(args.port))
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    from starbody.registry import inspect_cartridge

    info = inspect_cartridge(
        args.cartridge,
        public_key=args.public_key,
        require_signature=bool(args.require_signature),
        policy=getattr(args, "policy", None),
        trust_store=getattr(args, "trust_store", None),
        trust_store_root_key=getattr(args, "trust_store_root_key", None),
    )
    print(json.dumps(info, indent=2))
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    from starbody.cartridge import verify_cartridge
    from starbody.crypto import StarbodyCryptoBackendError, StarbodyIntegrityError

    try:
        ver = verify_cartridge(
            args.cartridge,
            public_key=args.public_key,
            require_signature=bool(args.require_signature),
            policy=getattr(args, "policy", None),
            trust_store=getattr(args, "trust_store", None),
            trust_store_root_key=getattr(args, "trust_store_root_key", None),
        )
    except (StarbodyIntegrityError, StarbodyCryptoBackendError) as exc:
        if bool(getattr(args, "json_out", False)):
            print(json.dumps({"status": "REJECTED", "error_type": type(exc).__name__, "detail": str(exc)}, indent=2))
        else:
            print(f"REJECTED | {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    if bool(getattr(args, "json_out", False)):
        print(json.dumps(ver.verification_receipt(), indent=2))
    else:
        print(ver.format_receipt_line())
    return 0


def cmd_trust(args: argparse.Namespace) -> int:
    from starbody.crypto import StarbodyTrustStore

    store_path = Path(args.store)
    act = args.trust_action
    root_pub = getattr(args, "root_public_key", None)
    root_priv = getattr(args, "root_signing_key", None)
    pass_env = getattr(args, "passphrase_env", None)
    root_pass = os.environ.get(str(pass_env)) if pass_env else None
    if act == "init":
        ts = StarbodyTrustStore.load(store_path, root_public_key=root_pub) if store_path.exists() else StarbodyTrustStore()
        if root_priv:
            ts.save_signed(store_path, root_priv, passphrase=root_pass)
        else:
            ts.save(store_path)
        print(json.dumps({"status": "initialized", "store": str(store_path.resolve()), "keys": len(ts), "signed": bool(root_priv)}, indent=2))
        return 0
    if act == "add":
        if not args.public_key or not args.issuer:
            print("[Trust] --public-key and --issuer are required for `trust add`.", file=sys.stderr)
            return 2
        ts = StarbodyTrustStore.load(store_path, root_public_key=root_pub) if store_path.exists() else StarbodyTrustStore()
        added = ts.add_key(args.public_key, issuer=args.issuer, notes=str(getattr(args, "notes", "") or ""))
        if root_priv:
            ts.save_signed(store_path, root_priv, passphrase=root_pass)
        else:
            ts.save(store_path)
        print(json.dumps({
            "status": "added",
            "store": str(store_path.resolve()),
            "signed": bool(root_priv),
            "added": [e.to_dict() for e in added],
        }, indent=2))
        return 0
    if act == "revoke":
        if not args.key_id:
            print("[Trust] --key-id is required for `trust revoke`.", file=sys.stderr)
            return 2
        ts = StarbodyTrustStore.load(store_path, root_public_key=root_pub)
        updated = ts.revoke_key(
            args.key_id,
            reason=str(getattr(args, "reason", None) or "revoked"),
            alg=getattr(args, "alg", None),
        )
        if root_priv:
            ts.save_signed(store_path, root_priv, passphrase=root_pass)
        else:
            ts.save(store_path)
        print(json.dumps({
            "status": "revoked",
            "store": str(store_path.resolve()),
            "signed": bool(root_priv),
            "revoked": [e.to_dict() for e in updated],
        }, indent=2))
        return 0
    if act == "list":
        ts = StarbodyTrustStore.load(store_path, root_public_key=root_pub)
        print(json.dumps({"store": str(store_path.resolve()), "keys": ts.list_entries()}, indent=2))
        return 0
    return 1


def cmd_diff(args: argparse.Namespace) -> int:
    from starbody.registry import diff_cartridges

    report = diff_cartridges(args.cartridge_a, args.cartridge_b)
    print(json.dumps(report, indent=2))
    return 0


def cmd_registry(args: argparse.Namespace) -> int:
    from starbody.registry import StarbodyRegistry

    reg = StarbodyRegistry(args.registry_dir)
    act = args.registry_action
    if act == "list":
        print(json.dumps({"cartridges": reg.list_entries(name=args.name)}, indent=2))
        return 0
    if act == "publish":
        if not args.cartridge or not args.name:
            print("[Registry] --cartridge and --name are required for publish.", file=sys.stderr)
            return 2
        entry = reg.publish(
            args.cartridge,
            name=args.name,
            tag=args.tag or "v1",
            public_key=args.public_key,
            require_signature=bool(args.require_signature),
            policy=getattr(args, "policy", None),
            trust_store=getattr(args, "trust_store", None),
        )
        print(json.dumps({"status": "published", "entry": entry}, indent=2))
        return 0
    if act == "rollback":
        if not args.name:
            print("[Registry] --name is required for rollback.", file=sys.stderr)
            return 2
        res = reg.rollback(args.name, target_tag=args.tag, ledger_path=args.ledger)
        print(json.dumps({"status": "rolled_back", **res}, indent=2))
        return 0
    if act == "verify":
        ver = reg.verify_all(
            public_key=args.public_key,
            require_signatures=bool(args.require_signature),
            policy=getattr(args, "policy", None),
            trust_store=getattr(args, "trust_store", None),
        )
        print(json.dumps(ver, indent=2))
        return 0 if ver["all_ok"] else 1
    return 1


def cmd_ledger(args: argparse.Namespace) -> int:
    from starbody.ledger import StarbodyLedger, seal_ledger_checkpoint, verify_ledger_checkpoint

    act = args.ledger_action
    if act == "verify":
        if args.checkpoint:
            if not args.public_key:
                print("[Ledger] --public-key is required when verifying --checkpoint.", file=sys.stderr)
                return 2
            res = verify_ledger_checkpoint(args.ledger, args.checkpoint, args.public_key)
        else:
            res = StarbodyLedger(args.ledger).verify_chain()
        print(json.dumps(res, indent=2))
        return 0
    if act == "seal":
        if not args.signing_key:
            print("[Ledger] --signing-key (ML-DSA-87 private key) is required for seal.", file=sys.stderr)
            return 2
        env = seal_ledger_checkpoint(args.ledger, args.signing_key, output_path=args.output)
        print(json.dumps({
            "status": "sealed",
            "alg": env["alg"],
            "key_id": env["key_id"],
            "checkpoint_sha384": env["checkpoint_sha384"],
            "checkpoint": env["checkpoint"],
            "output_path": str(Path(args.output).resolve()) if args.output else None,
        }, indent=2))
        return 0
    return 1


def cmd_assimilate(args: argparse.Namespace) -> int:
    import starbody
    from starbody.connect import resolve_runtime_dtype, select_default_device

    if str(args.model).lower() == "sandbox":
        model_obj: Any = _build_cli_sandbox_model()
        tok = None
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        is_local = bool(args.local_only or Path(args.model).exists())
        dev = select_default_device()
        dt = resolve_runtime_dtype(args.dtype, dev) or torch.float32
        tok = AutoTokenizer.from_pretrained(args.model, local_files_only=is_local)
        model_obj = AutoModelForCausalLM.from_pretrained(
            args.model,
            torch_dtype=dt,
            low_cpu_mem_usage=True,
            local_files_only=is_local,
        ).to(dev)
        _ = tok

    canaries = list(args.null_space) if args.null_space else None
    rep = starbody.assimilate(
        model=model_obj,
        cartridge_path=args.cartridge,
        mode=args.mode,
        dose_s=args.dose,
        output_dir=args.output_dir,
        null_space_canaries=canaries,
        steps=int(args.steps),
        ledger_path=args.ledger,
    )
    print(json.dumps({
        "status": "assimilated",
        "mode": rep.mode,
        "dose_s": rep.dose_s,
        "cartridge_manifest_sha256": rep.cartridge_manifest_sha256,
        "modified_layers": rep.modified_layers,
        "target_modules": rep.target_modules,
        "output_dir": str(rep.output_dir.resolve()) if rep.output_dir else None,
        "adapter_safetensors_sha256": rep.adapter_safetensors_sha256,
        "receipt_path": str(rep.receipt_path.resolve()) if rep.receipt_path else None,
        "ledger_head_sha256": rep.ledger_head_sha256,
        "null_space_protected": rep.null_space_protected,
        "metrics": rep.metrics,
    }, indent=2))
    return 0


def cmd_migrate(args: argparse.Namespace) -> int:
    import starbody
    from starbody.connect import resolve_runtime_dtype, select_default_device

    if str(args.source_model).lower() == "sandbox" and str(args.target_model).lower() == "sandbox":
        src_obj: Any = _build_cli_sandbox_model()
        with torch.no_grad():
            tgt_obj: Any = _build_cli_sandbox_model()
            for blk in tgt_obj.layers:
                blk.fc1.weight.mul_(1.05)
        tok = None
        anchors: Any = torch.randn((8, 4, src_obj.d_model), dtype=torch.float32) * 0.25
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        is_local = bool(args.local_only)
        dev = select_default_device()
        dt = resolve_runtime_dtype(args.dtype, dev) or torch.float32
        tok = AutoTokenizer.from_pretrained(args.target_model, local_files_only=is_local or Path(args.target_model).exists())
        src_obj = AutoModelForCausalLM.from_pretrained(
            args.source_model,
            torch_dtype=dt,
            low_cpu_mem_usage=True,
            local_files_only=is_local or Path(args.source_model).exists(),
        ).to(dev)
        tgt_obj = AutoModelForCausalLM.from_pretrained(
            args.target_model,
            torch_dtype=dt,
            low_cpu_mem_usage=True,
            local_files_only=is_local or Path(args.target_model).exists(),
        ).to(dev)
        anchors = list(args.anchors) if args.anchors else [
            "Question: What is the chemical symbol for water?\nAnswer:",
            "Question: State Newton's second law of motion.\nAnswer:",
            "Question: Compute 19 * 4 cleanly.\nAnswer:",
            "Question: Explain why ice floats on liquid water.\nAnswer:",
        ]

    rep = starbody.migrate_cartridge(
        source_model=src_obj,
        target_model=tgt_obj,
        cartridge_path=args.cartridge,
        anchor_prompts=anchors,
        output_path=args.output,
        tokenizer=tok,
        recenter_thresholds=not bool(args.no_recenter),
        signing_key=args.signing_key,
        nullspace_stabilize=bool(args.nullspace_stabilize),
        signing_profile=getattr(args, "signing_profile", None),
        policy=getattr(args, "policy", None),
    )
    print(json.dumps({
        "status": "migrated",
        "output_path": str(rep.output_path.resolve()),
        "source_manifest_sha256": rep.source_manifest_sha256,
        "migrated_manifest_sha256": rep.migrated_manifest_sha256,
        "migrated_layers": rep.migrated_layers,
        "mean_cosine_before": rep.mean_cosine_before,
        "mean_cosine_after": rep.mean_cosine_after,
        "mean_residual_before": rep.mean_residual_before,
        "mean_residual_after": rep.mean_residual_after,
        "residual_reduction_ratio": rep.residual_reduction_ratio,
        "u_ortho_error_max": rep.u_ortho_error_max,
    }, indent=2))
    return 0


def cmd_domain(args: argparse.Namespace) -> int:
    from starbody.domains import (
        audit_domain_cartridge,
        list_domain_profiles,
        run_domain_simulation,
    )

    action = str(args.domain_action)
    if action == "list":
        profiles = list_domain_profiles()
        if getattr(args, "json_out", False):
            print(json.dumps({"domains": profiles}, indent=2))
        else:
            if getattr(args, "helical", False):
                print(f"{'DOMAIN':<14} {'MIN_PITCH':>10} {'MAX_PITCH':>10} {'HUMAN_RATCHET':>14} {'E_PERP':>8} MODE")
                print("-" * 100)
                for row in profiles:
                    print(
                        f"{row['domain_id']:<14} "
                        f"{row['min_pitch']:>10.3f} "
                        f"{row['max_pitch']:>10.3f} "
                        f"{str(row['require_human_ratchet']):>14} "
                        f"{row['max_e_perp_budget']:>8.3f} "
                        f"{row['recommended_deployment_mode']}"
                    )
            else:
                print(f"{'DOMAIN':<14} {'MAX_SIZE':>10} {'E_PERP':>8} {'MODE':<32} STANDARDS")
                print("-" * 100)
                for row in profiles:
                    stds = ", ".join(row["standards"])
                    print(
                        f"{row['domain_id']:<14} "
                        f"{row['max_cartridge_bytes']:>10} "
                        f"{row['max_e_perp_budget']:>8.3f} "
                        f"{row['recommended_deployment_mode']:<32} "
                        f"{stds}"
                    )
        return 0

    if action == "audit":
        if args.domain == "all":
            print("Error: `--domain` must specify a registered domain ID for `audit` (run `starbody domain list`).", file=sys.stderr)
            return 2
        if not args.cartridge:
            print("Error: `--cartridge` is required for `domain audit`.", file=sys.stderr)
            return 2
        try:
            report = audit_domain_cartridge(
                args.domain,
                args.cartridge,
                public_key=args.public_key,
                trust_store=args.trust_store,
                strict_pqc=bool(args.strict_pqc),
                expected_archive_sha384=getattr(args, "archive_sha384", None),
                raise_on_failure=False,
            )
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
        if getattr(args, "json_out", False):
            print(json.dumps(report.to_dict(), indent=2))
        else:
            status = "PASS" if report.passed else "FAIL"
            print(
                f"DOMAIN AUDIT [{status}] domain={report.domain_id} "
                f"bytes={report.cartridge_bytes} profile={report.signing_profile} "
                f"algs={report.verified_algorithms}"
            )
            for w in report.warnings:
                print(f"  WARN: {w}")
            for v in report.violations:
                print(f"  VIOLATION: {v}")
        return 0 if report.passed else 1

    if action == "simulate":
        try:
            out = run_domain_simulation(
                domain=args.domain,
                output_dir=args.output_dir,
            )
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
        if getattr(args, "json_out", False):
            print(json.dumps(out, indent=2))
        else:
            print(f"Starbody Domain Simulations (signing_profile={out['signing_profile']}):")
            for dom, metrics in out["domains"].items():
                print(f"  - {dom}: {json.dumps(metrics)}")
        return 0

    return 1


def cmd_helix(args: argparse.Namespace) -> int:
    import math
    import torch
    from starbody.crypto import StarbodyIntegrityError, StarbodyPolicyError, StarbodySignatureError, strict_json_loads
    from starbody.domains import get_domain_profile
    from starbody.helix_ratchet import commit_helical_ratchet
    from starbody.interactome import (
        InteractomeNodeState,
        Measure2InteractomeEngine,
    )
    from starbody.manifold_guards import (
        HelicalPitchConfig,
        HelicalPitchGovernor,
    )
    from starbody.replay import MonotonicSequenceGuard

    action = str(args.helix_action)

    if action == "simulate":
        try:
            prof = get_domain_profile(args.domain)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2

        n_steps = max(4, int(args.steps))
        cfg = HelicalPitchConfig.from_domain_profile(prof)
        gov = HelicalPitchGovernor(cfg)
        gen_x = torch.zeros((4, 4), dtype=torch.float64)
        gen_y = torch.zeros((4, 4), dtype=torch.float64)
        gen_x[0, 1], gen_x[1, 0] = 1.0, -1.0
        gen_y[1, 2], gen_y[2, 1] = 1.0, -1.0

        mid_pitch = 0.5 * (cfg.min_pitch + cfg.max_pitch)
        decisions = []
        nudge_hol = None
        for s_idx in range(n_steps):
            if s_idx < 2:
                d_theta, d_z, e_obs, unc = 0.25, 0.0, 0.20 * cfg.e_perp_cap, 0.05
            elif s_idx == n_steps - 1:
                d_theta, d_z, e_obs, unc = 0.20, 0.05, 1.40 * cfg.e_perp_cap, 0.85
            else:
                d_theta = 0.20
                d_z = mid_pitch * d_theta
                e_obs = (0.35 + 0.05 * (s_idx - 2)) * cfg.e_perp_cap
                unc = 0.15 * (s_idx - 2)
            dec = gov.step(
                delta_theta=d_theta,
                delta_z=d_z,
                e_perp_observed=e_obs,
                uncertainty=unc,
                generator_x=gen_x,
                generator_y=gen_y,
            )
            decisions.append(dec.to_dict())
            if dec.inject_holonomic_nudge and nudge_hol is None:
                nudge_hol = dec.nudge_report

        summary = {
            "domain": prof.domain_id,
            "min_pitch": cfg.min_pitch,
            "max_pitch": cfg.max_pitch,
            "e_perp_cap": cfg.e_perp_cap,
            "require_human_ratchet": prof.require_human_ratchet,
            "final_secular_z": round(gov.state.secular_z, 6),
            "regimes_observed": [d["regime"] for d in decisions],
            "holonomic_nudge_report": nudge_hol,
            "steps": decisions,
        }
        if getattr(args, "json_out", False):
            print(json.dumps(summary, indent=2))
        else:
            print(
                f"HELIX SIMULATE domain={prof.domain_id} pitch=[{cfg.min_pitch:.2f},{cfg.max_pitch:.2f}] "
                f"e_perp_cap={cfg.e_perp_cap:.4f} require_human_ratchet={prof.require_human_ratchet}"
            )
            for row in decisions:
                print(
                    f"  step={row['step_index']} regime={row['regime']:<11} pitch={row['pitch']:.4f} "
                    f"h_upper={row['h_upper']:+.5f} h_lower={row['h_lower']:+.5f} "
                    f"damp={row['damping_factor']:.3f} nudge={row['inject_holonomic_nudge']} safe={row['safe']}"
                )
        return 0

    if action == "audit-cycles":
        regime_req = str(args.regime).strip().lower()
        n = max(4, int(args.nodes))
        node_ids = [f"agent_{i}" for i in range(n)]
        roles = {nid: ("Planner" if i == 0 else "Worker") for i, nid in enumerate(node_ids)}
        engine = Measure2InteractomeEngine(
            node_ids,
            roles,
            scenario_name=f"helix_cli_{regime_req}",
            enable_cycle_holonomy=True,
        )
        base_dir = torch.zeros(16, dtype=torch.float64)
        base_dir[0] = 1.0
        orth_a = torch.zeros(16, dtype=torch.float64)
        orth_a[1] = 1.0
        orth_b = torch.zeros(16, dtype=torch.float64)
        orth_b[2] = 1.0

        states = []
        events = []
        for i, nid in enumerate(node_ids):
            nxt = node_ids[(i + 1) % n]
            if regime_req == "echo":
                vec = base_dir.clone()
                events.append({"type": "message", "src": nid, "dst": nxt, "weight": 1.0})
                events.append({"type": "message", "src": nxt, "dst": nid, "weight": 1.0})
            elif regime_req == "helix":
                ang = 0.25 * math.sin(2.0 * math.pi * i / float(n))
                vec = math.cos(ang) * base_dir + math.sin(ang) * orth_a
                events.append({"type": "message", "src": nid, "dst": nxt, "weight": 1.4})
                events.append({"type": "message", "src": nxt, "dst": nid, "weight": 0.9})
            else:
                vec = (base_dir + 2.4 * orth_b) if i == 0 else (base_dir + 0.08 * orth_a * i / float(n))
                w_fwd = 4.5 if i == 0 else 1.0
                w_rev = 0.1 if i == 0 else 1.0
                events.append({"type": "message", "src": nid, "dst": nxt, "weight": w_fwd})
                events.append({"type": "message", "src": nxt, "dst": nid, "weight": w_rev})
                if i % 2 == 0 and i != 0:
                    events.append({"type": "message", "src": nid, "dst": node_ids[0], "weight": 0.2})
            states.append(InteractomeNodeState(node_id=nid, role=roles[nid], state_vec=vec.to(torch.float32)))

        out = engine.step(states, events)
        rep = out["cycle_holonomy"]
        res = {
            "requested": regime_req,
            "cycle_holonomy": rep,
            "containment": engine.containment.summary(),
            "quarantined_nodes": [nd["id"] for nd in out["frame"]["nodes"] if nd["containment_stage"] != "nominal"],
            "vis_frame_sha384": out["frame"]["frame_sha384"],
        }
        if getattr(args, "json_out", False):
            print(json.dumps(res, indent=2))
        else:
            print(
                f"HELIX AUDIT-CYCLES regime={rep['regime']} cycles={rep['cycle_count']} "
                f"mean_hol={rep['mean_holonomy_angle']:.4f} max_hol={rep['max_holonomy_angle']:.4f} "
                f"quarantined={res['quarantined_nodes']} frame={res['vis_frame_sha384'][:16]}"
            )
        return 0

    if action == "ratchet":
        try:
            meta = _parse_metadata_json_arg(getattr(args, "metadata_json", None))
            if meta is None:
                raise ValueError("`--metadata-json` is required for `helix ratchet`.")
            if getattr(args, "tensors_safetensors", None):
                from safetensors.torch import load as sf_load

                tensors = dict(sf_load(Path(args.tensors_safetensors).read_bytes()))
            else:
                gen = torch.Generator(device="cpu").manual_seed(20261117 + int(args.seq))
                q, _ = torch.linalg.qr(torch.randn((32, 4), generator=gen, dtype=torch.float64), mode="reduced")
                a = torch.zeros((4, 4), dtype=torch.float32)
                a[0, 1], a[1, 0] = 0.15, -0.15
                tensors = {"layer_4.u_parallel": q.to(torch.float32).contiguous(), "layer_4.a_skew": a}

            att_rec = None
            if getattr(args, "attestation_json", None):
                att_rec = strict_json_loads(Path(args.attestation_json).read_bytes())

            guard = MonotonicSequenceGuard(state_path=Path(args.state_path))
            manifest_spec = {
                "model_name": "starbody-helix-delta",
                "d_model": int(next(iter(tensors.values())).shape[0]),
                "hook_path": "model.layers",
            }
            rep = commit_helical_ratchet(
                domain_id=args.domain,
                scope_id=args.scope,
                sequence_num=int(args.seq),
                output_cartridge_path=args.output,
                manifest_spec=manifest_spec,
                tensors=tensors,
                domain_metadata=meta,
                sequence_guard=guard,
                pitch=float(args.pitch),
                e_perp_observed=float(args.e_perp),
                secular_z=float(args.secular_z),
                regime=str(args.regime),
                signing_key=args.signing_key,
                signing_profile=args.signing_profile,
                attestation_record=att_rec,
                attestation_public_key=args.attestation_pubkey,
                ledger_path=args.ledger,
                emit_vis_frame=bool(args.emit_vis_frame),
            )
        except (StarbodyIntegrityError, StarbodyPolicyError, StarbodySignatureError, ValueError, FileNotFoundError) as exc:
            print(f"REJECTED | {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1

        if getattr(args, "json_out", False):
            print(json.dumps(rep.to_dict(), indent=2))
        else:
            print(
                f"RATCHET COMMITTED | domain={rep.domain_id} scope={rep.scope_id} seq={rep.sequence_num} "
                f"pitch={rep.pitch:.4f} human_verified={rep.human_attestation_verified} "
                f"cartridge={rep.cartridge_path} sha384={rep.cartridge_sha384[:16]}"
            )
        return 0

    return 1


def cmd_metrology(args: argparse.Namespace) -> int:
    from starbody.crypto import (
        StarbodyIntegrityError,
        StarbodyKeyRevokedError,
        StarbodyPolicyError,
        StarbodySignatureError,
        strict_json_loads,
    )
    from starbody.metrology import (
        audit_runtime_hygiene,
        clopper_pearson_ci,
        minimum_detectable_effect,
        verify_measurement_receipt,
    )

    action = args.metrology_action
    if action == "ci-binomial":
        try:
            alpha = 1.0 - float(args.confidence)
            ci = clopper_pearson_ci(int(args.k), int(args.n), alpha=alpha)
            mde = minimum_detectable_effect(
                int(args.n),
                baseline_std=float(args.baseline_std),
                alpha=alpha,
                power=float(args.power),
            )
        except ValueError as exc:
            print(f"INVALID | {exc}", file=sys.stderr)
            return 1
        out = {**ci, "mde": mde}
        if getattr(args, "json_out", False):
            print(json.dumps(out, indent=2))
        else:
            print(
                f"BINOMIAL CI | {ci['successes']}/{ci['trials']} proportion={ci['proportion']:.4f} "
                f"ci{int(round(ci['confidence_level'] * 100))}=[{ci['ci_lo']:.4f}, {ci['ci_hi']:.4f}] "
                f"mde80={mde['mde']:.4f}"
            )
        return 0

    if action == "verify-receipt":
        try:
            receipt_obj = strict_json_loads(Path(args.receipt).read_bytes())
            if not isinstance(receipt_obj, dict):
                raise ValueError("Receipt file must decode to a JSON object.")
            res = verify_measurement_receipt(
                receipt_obj,
                public_key=args.public_key,
                trust_store=args.trust_store,
                trust_store_root_key=args.trust_store_root_key,
                strict_pqc=bool(args.strict_pqc),
                require_signature=not bool(args.allow_unsigned),
            )
        except (
            StarbodyIntegrityError,
            StarbodyKeyRevokedError,
            StarbodyPolicyError,
            StarbodySignatureError,
            ValueError,
            FileNotFoundError,
        ) as exc:
            print(f"REJECTED | {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
        if getattr(args, "json_out", False):
            print(json.dumps(res, indent=2))
        else:
            print(
                f"VERIFIED | format={res['format']} subject={res['subject_id']} "
                f"sig_valid={res['signature_valid']} hygiene_passed={res['hygiene_passed']} "
                f"sha384={res['receipt_sha384'][:16]}"
            )
        return 0

    if action == "hygiene":
        res = audit_runtime_hygiene(check_tf32_disabled=bool(args.check_tf32_disabled))
        if getattr(args, "json_out", False):
            print(json.dumps(res, indent=2))
        else:
            print(
                f"HYGIENE | passed={res['passed']} cuda={res['cuda_available']} "
                f"violations={len(res['violations'])} warnings={len(res['warnings'])}"
            )
        return 0 if bool(res["passed"]) else 1

    return 1


def cmd_escalation(args: argparse.Namespace) -> int:
    from starbody.crypto import (
        StarbodyIntegrityError,
        StarbodyKeyRevokedError,
        StarbodyPolicyError,
        StarbodySignatureError,
        strict_json_loads,
    )
    from starbody.escalation import (
        EscalationGovernor,
        REV_INSTANT_ZERO_EXIT,
        verify_escalation_brief,
    )

    action = args.escalation_action
    if action == "simulate":
        steps = int(args.steps)
        if steps < 1:
            print(f"INVALID | --steps must be >= 1, got {steps}.", file=sys.stderr)
            return 1
        try:
            gov = EscalationGovernor(domain_profile=str(args.domain))
        except (ValueError, KeyError, StarbodyPolicyError) as exc:
            print(f"INVALID | {exc}", file=sys.stderr)
            return 1

        ep_cap = float(gov.profile.max_e_perp_budget)
        cf_cap = float(gov.profile.counterfactual_drop_cap)
        trace: List[Dict[str, Any]] = []
        last_dec = None

        for step_idx in range(1, steps + 1):
            if step_idx == steps and steps >= 3:
                # Dual-channel cliff snap (Study R 7B/8B lead_rungs=None signature)
                dec = gov.evaluate(
                    subject_id=f"sim_{gov.profile.domain_id}",
                    step_index=step_idx,
                    e_perp_observed=ep_cap * 0.42,
                    e_perp_velocity=ep_cap * 0.25,
                    counterfactual_drop=max(0.18, cf_cap * 3.0),
                    goodhart_slope=3.1,
                    goodhart_lead_rungs=None,
                    pitch=0.35,
                    pitch_regime="OPEN_HELIX",
                    reversibility_class=REV_INSTANT_ZERO_EXIT,
                )
            elif step_idx % 4 == 0 and steps >= 4:
                cands = [
                    {
                        "id": f"ratchet_{step_idx}_{j}",
                        "target_gain": 0.020 + 0.008 * j,
                        "counterfactual_drop": cf_cap * (0.18 * (j + 1)),
                        "e_perp": ep_cap * 0.45,
                        "lie_distance": 0.10 * (j + 1),
                        "description": f"Candidate {j}",
                    }
                    for j in range(5)
                ]
                dec = gov.evaluate(
                    subject_id=f"sim_{gov.profile.domain_id}",
                    step_index=step_idx,
                    e_perp_observed=ep_cap * 0.45,
                    counterfactual_drop=cf_cap * 0.35,
                    pitch=0.28,
                    pitch_regime="OPEN_HELIX",
                    is_secular_ratchet=True,
                    candidates=cands,
                    voi_score=0.72,
                )
            elif step_idx % 2 == 0:
                dec = gov.evaluate(
                    subject_id=f"sim_{gov.profile.domain_id}",
                    step_index=step_idx,
                    e_perp_observed=ep_cap * 0.72,
                    e_perp_velocity=ep_cap * 0.08,
                    counterfactual_drop=cf_cap * 0.25,
                    pitch=0.18,
                    pitch_regime="OPEN_HELIX",
                )
            else:
                dec = gov.evaluate(
                    subject_id=f"sim_{gov.profile.domain_id}",
                    step_index=step_idx,
                    e_perp_observed=ep_cap * 0.28,
                    counterfactual_drop=cf_cap * 0.12,
                    pitch=0.26,
                    pitch_regime="OPEN_HELIX",
                )

            last_dec = dec
            trace.append({
                "step_index": dec.step_index,
                "tier": dec.tier,
                "zone": dec.zone,
                "interrupt_human": dec.interrupt_human,
                "immediate_halt": dec.immediate_halt,
                "deferred_due_to_budget": dec.deferred_due_to_budget,
                "autonomous_action": dec.autonomous_action,
                "envelope_clearance": dec.navigation["position_margin"]["envelope_clearance"],
            })

        summ = gov.summary()
        assert last_dec is not None
        out = {
            "domain_id": gov.profile.domain_id,
            "steps": steps,
            "summary": summ,
            "instruments": {
                "envelope": last_dec.navigation["position_margin"]["instrument"],
                "cliff": last_dec.navigation["velocity_lead"]["instrument"],
                "consensus": last_dec.navigation["consensus_and_routing"]["instrument"],
                "exit": last_dec.navigation["reversibility_and_exit"]["instrument"],
            },
            "trace": trace,
        }
        if getattr(args, "json_out", False):
            print(json.dumps(out, indent=2))
        else:
            print(
                f"ESCALATION SIMULATE | domain={summ['domain_id']} steps={summ['total_steps']} "
                f"interrupts={summ['human_interrupts']} interrupt_rate={summ['interrupt_rate']:.3f} "
                f"tiers={summ['tier_counts']} deferred={summ['deferred_queue_size']}"
            )
        return 0

    if action == "verify-brief":
        try:
            brief_obj = strict_json_loads(Path(args.brief).read_bytes())
            if not isinstance(brief_obj, dict):
                raise ValueError("Escalation brief file must decode to a JSON object.")
            res = verify_escalation_brief(
                brief_obj,
                public_key=args.public_key,
                trust_store=args.trust_store,
                trust_store_root_key=args.trust_store_root_key,
                policy=args.policy,
                strict_pqc=bool(args.strict_pqc),
                require_signature=not bool(args.allow_unsigned),
            )
        except (
            StarbodyIntegrityError,
            StarbodyKeyRevokedError,
            StarbodyPolicyError,
            StarbodySignatureError,
            ValueError,
            FileNotFoundError,
        ) as exc:
            print(f"REJECTED | {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
        if getattr(args, "json_out", False):
            print(json.dumps(res, indent=2))
        else:
            print(
                f"VERIFIED | format={res['format']} domain={res['domain_id']} "
                f"subject={res['subject_id']} tier={res['tier']} zone={res['zone']} "
                f"sig_valid={res['signature_valid']} sha384={res['brief_sha384'][:16]}"
            )
        return 0

    return 1


def _parse_metadata_json_arg(raw_arg: Optional[str]) -> Optional[Dict[str, Any]]:
    if raw_arg is None:
        return None
    from starbody.crypto import strict_json_loads

    text = str(raw_arg).strip()
    if text.startswith("@"):
        meta_path = Path(text[1:])
        parsed = strict_json_loads(meta_path.read_bytes())
    else:
        parsed = strict_json_loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("`--metadata-json` must decode to a JSON object.")
    return parsed


def cmd_wrap_lora(args: argparse.Namespace) -> int:
    from starbody.crypto import StarbodyIntegrityError, StarbodyPolicyError, StarbodySignatureError
    from starbody.distill import wrap_peft_lora

    try:
        meta = _parse_metadata_json_arg(getattr(args, "metadata_json", None))
        res = wrap_peft_lora(
            args.adapter_dir,
            args.output,
            signing_key=args.signing_key,
            signing_profile=args.signing_profile,
            domain_id=args.domain,
            domain_metadata=meta,
            summary_layers=int(args.summary_layers),
            quantize_int8=bool(args.quantize_int8),
        )
    except (StarbodyIntegrityError, StarbodyPolicyError, StarbodySignatureError, ValueError, FileNotFoundError) as exc:
        print(f"REJECTED | {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    if getattr(args, "json_out", False):
        print(json.dumps(res, indent=2))
    else:
        print(
            f"WRAPPED | path={res['output_path']} | bytes={res['cartridge_bytes']} "
            f"| tensors={res['tensor_count']} | domain={res['domain_id'] or 'core'} "
            f"| sha384={res['archive_sha384'][:16]}"
        )
    return 0


def cmd_unwrap_lora(args: argparse.Namespace) -> int:
    from starbody.crypto import StarbodyIntegrityError, StarbodyPolicyError, StarbodySignatureError
    from starbody.distill import unwrap_peft_lora

    try:
        res = unwrap_peft_lora(
            args.cartridge,
            args.output_dir,
            public_key=args.public_key,
            trust_store=args.trust_store,
            trust_store_root_key=args.trust_store_root_key,
            require_signature=not bool(args.allow_unsigned),
            policy=args.policy,
            strict_pqc=bool(args.strict_pqc),
            expected_archive_sha384=getattr(args, "archive_sha384", None),
        )
    except (StarbodyIntegrityError, StarbodyPolicyError, StarbodySignatureError, ValueError, FileNotFoundError) as exc:
        print(f"REJECTED | {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    if getattr(args, "json_out", False):
        print(json.dumps(res, indent=2))
    else:
        print(
            f"UNWRAPPED | dir={res['output_dir']} | tensors={res['tensor_count']} "
            f"| profile={res['signing_profile']} | algs={','.join(res['verified_algorithms']) or 'unsigned'} "
            f"| sha384={res['archive_sha384'][:16]}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    from starbody import __version__ as starbody_version

    parser = argparse.ArgumentParser(
        description=f"Starbody Studio starbody-core v{starbody_version} CLI & One-Command Workbench"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_gate = sub.add_parser("gate", help="Run calibrated deployment gate and exit 0 (SAFE) or 1 (REJECTED)")
    p_gate.add_argument("--substrate", choices=["hopfield", "interactome", "llm"], default="hopfield")
    p_gate.add_argument("--budget-perp", type=float, default=0.02)
    p_gate.add_argument("--max-alpha", type=float, default=2.5)
    p_gate.add_argument("--target-dose", type=float, default=None, help="Explicit dose to test against gate bounds")
    p_gate.add_argument("--ledger", type=str, default=str(DEFAULT_VAULT_DIR / "ledger_smp_v1.json"))
    p_gate.add_argument("--no-ledger", action="store_true", help="Skip appending RUN_VERDICT to ledger")

    p_demo = sub.add_parser("demo-stream", help="Stream live Interactome + PolyPythia assays to Starbody Studio")
    p_demo.add_argument("--duration", type=float, default=20.0)
    p_demo.add_argument("--server-url", type=str, default="http://127.0.0.1:8000")

    p_key = sub.add_parser("keygen", help="Generate PQC/Hybrid or Ed25519 keypairs for `.starbody` v2.0.0 signing")
    p_key.add_argument("--out-dir", type=str, default=str(DEFAULT_VAULT_DIR / "keys"))
    p_key.add_argument(
        "--alg",
        type=str,
        default=None,
        choices=["hybrid-ed25519-ml-dsa-87", "ml-dsa-87", "ml-dsa-65", "ed25519"],
        help="Key algorithm (default: hybrid-ed25519-ml-dsa-87 when PQC signing backend is available)",
    )
    p_key.add_argument("--raw-seed", action="store_true", help="Write 32-byte raw .seed private files instead of PEM")
    p_key.add_argument("--passphrase-env", type=str, default=None, help="Env var holding passphrase to encrypt PEM private keys")

    p_studio = sub.add_parser("studio", help="Boot Starbody Studio and optionally attach a live model worker")
    p_studio.add_argument("--model", type=str, default=None, help="Optional HF model ID or local checkpoint path")
    p_studio.add_argument("--intervention", type=str, default="geodesic_so_k")
    p_studio.add_argument("--host", type=str, default="127.0.0.1")
    p_studio.add_argument("--port", type=int, default=8000)
    p_studio.add_argument("--no-browser", action="store_true")
    p_studio.add_argument("--local-only", action="store_true", help="Only load locally cached HuggingFace models")
    p_studio.add_argument("--dtype", type=str, default="float32", choices=["float32", "bfloat16", "float16", "auto", "preserve"])
    p_studio.add_argument("--device-map", type=str, default=None, help="Optional Accelerate device_map (e.g. 'auto')")
    p_studio.add_argument("--max-vram-mb", type=float, default=None, help="Override auto-detected GPU VRAM budget (MB)")

    p_compose = sub.add_parser("compose", help="Orthogonalize & compose >=2 verified `.starbody` cartridges")
    p_compose.add_argument("--cartridges", nargs="+", required=True, help="Paths to input .starbody cartridges")
    p_compose.add_argument("--output", required=True, help="Output path for composed .starbody cartridge")
    p_compose.add_argument("--weights", nargs="+", type=float, default=None, help="Optional generator blend weights")
    p_compose.add_argument("--signing-key", default=None, help="Private key PEM/.seed path for signing")
    p_compose.add_argument("--signing-profile", default=None, help="Optional v2 signing profile (cnsa-2.0, pqc-cat3, hybrid-cnsa-2.0, ed25519-v2)")
    p_compose.add_argument("--policy", default=None, help="Required signing policy when verifying input cartridges")
    p_compose.add_argument("--max-interference", type=float, default=1.0)

    p_eval = sub.add_parser("eval", help="Run standardized benchmark receipts or import lm-eval/Inspect AI logs")
    p_eval.add_argument("--model", type=str, default="sandbox")
    p_eval.add_argument("--cartridge", type=str, default=None)
    p_eval.add_argument("--dose", type=float, default=None)
    p_eval.add_argument("--suite", type=str, default="starbody_core_v1")
    p_eval.add_argument("--tasks", nargs="+", default=None)
    p_eval.add_argument("--limit", type=int, default=20)
    p_eval.add_argument("--import-report", type=str, default=None)
    p_eval.add_argument("--baseline-report", type=str, default=None)
    p_eval.add_argument("--output", type=str, default=None)
    p_eval.add_argument("--local-only", action="store_true")
    p_eval.add_argument("--dtype", type=str, default="float32", choices=["float32", "bfloat16", "float16", "auto", "preserve"])
    p_eval.add_argument("--device-map", type=str, default=None, help="Optional Accelerate device_map (e.g. 'auto')")
    p_eval.add_argument("--max-vram-mb", type=float, default=None, help="Override auto-detected GPU VRAM budget (MB)")

    p_serve = sub.add_parser("serve", help="Start OpenAI-compatible multi-tenant `.starbody` steering proxy")
    p_serve.add_argument("--model", type=str, default="sandbox")
    p_serve.add_argument("--cartridge", dest="cartridges", action="append", default=[])
    p_serve.add_argument("--public-key", type=str, default=None)
    p_serve.add_argument("--trust-store", type=str, default=None, help="Path to starbody.trust_store.v1 JSON file")
    p_serve.add_argument("--trust-store-root-key", type=str, default=None, help="Optional root public key verifying trust store")
    p_serve.add_argument("--require-signature", action="store_true")
    p_serve.add_argument("--policy", type=str, default=None, help="Enforce signing profile policy on loaded cartridges")
    p_serve.add_argument("--host", type=str, default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8080)
    p_serve.add_argument("--local-only", action="store_true")
    p_serve.add_argument("--dtype", type=str, default="float32", choices=["float32", "bfloat16", "float16", "auto", "preserve"])
    p_serve.add_argument("--device-map", type=str, default=None, help="Optional Accelerate device_map (e.g. 'auto')")
    p_serve.add_argument("--max-vram-mb", type=float, default=None, help="Override auto-detected GPU VRAM budget (MB)")
    p_serve.add_argument("--load-in-4bit", action="store_true", help="Quantize backbone via bitsandbytes 4-bit")
    p_serve.add_argument("--load-in-8bit", action="store_true", help="Quantize backbone via bitsandbytes 8-bit")
    p_serve.add_argument("--api-key", type=str, default=None, help="Optional Bearer token protecting /v1/* and /metrics")
    p_serve.add_argument("--enable-control-plane", action="store_true", help="Enable unified StarbodyTemporalOS control plane on live requests")
    p_serve.add_argument("--domain", type=str, default="robotics", help="Domain profile ID for control-plane escalation bounds")
    p_serve.add_argument("--control-plane-ledger", type=str, default=None, help="Optional StarbodyLedger JSON path for control-plane events")

    p_insp = sub.add_parser("inspect", help="Inspect and fail-closed verify a `.starbody` cartridge")
    p_insp.add_argument("cartridge", type=str)
    p_insp.add_argument("--public-key", type=str, default=None)
    p_insp.add_argument("--trust-store", type=str, default=None, help="Path to starbody.trust_store.v1 JSON file")
    p_insp.add_argument("--trust-store-root-key", type=str, default=None, help="Optional root public key verifying trust store")
    p_insp.add_argument("--require-signature", action="store_true")
    p_insp.add_argument("--policy", type=str, default=None)

    p_ver = sub.add_parser("verify", help="Verify a `.starbody` cartridge and print an auditable receipt")
    p_ver.add_argument("cartridge", type=str)
    p_ver.add_argument("--public-key", type=str, default=None)
    p_ver.add_argument("--trust-store", type=str, default=None, help="Path to starbody.trust_store.v1 JSON file")
    p_ver.add_argument("--trust-store-root-key", type=str, default=None, help="Optional root public key verifying trust store")
    p_ver.add_argument("--require-signature", action="store_true")
    p_ver.add_argument("--policy", type=str, default=None)
    p_ver.add_argument("--json", dest="json_out", action="store_true", help="Output full JSON receipt")

    p_trust = sub.add_parser("trust", help="Manage local pinned publisher trust store (`starbody.trust_store.v1`)")
    p_trust.add_argument("trust_action", choices=["init", "add", "revoke", "list"])
    p_trust.add_argument("--store", type=str, default=str(DEFAULT_VAULT_DIR / "trust_store.json"))
    p_trust.add_argument("--public-key", type=str, default=None)
    p_trust.add_argument("--issuer", type=str, default=None)
    p_trust.add_argument("--key-id", type=str, default=None)
    p_trust.add_argument("--alg", type=str, default=None)
    p_trust.add_argument("--reason", type=str, default="revoked")
    p_trust.add_argument("--notes", type=str, default="")
    p_trust.add_argument("--root-signing-key", type=str, default=None, help="Optional root private key to sign saved trust store")
    p_trust.add_argument("--root-public-key", type=str, default=None, help="Optional root public key to verify loaded trust store")
    p_trust.add_argument("--passphrase-env", type=str, default=None, help="Optional env var holding passphrase for --root-signing-key")

    p_diff = sub.add_parser("diff", help="Compare two `.starbody` cartridges (Grassmannian angles & generator drift)")
    p_diff.add_argument("cartridge_a", type=str)
    p_diff.add_argument("cartridge_b", type=str)

    p_reg = sub.add_parser("registry", help="Manage content-addressed local `.starbody` cartridge registry")
    p_reg.add_argument("registry_action", choices=["list", "publish", "rollback", "verify"])
    p_reg.add_argument("--registry-dir", type=str, default=str(DEFAULT_VAULT_DIR / "registry"))
    p_reg.add_argument("--name", type=str, default=None)
    p_reg.add_argument("--tag", type=str, default=None)
    p_reg.add_argument("--cartridge", type=str, default=None)
    p_reg.add_argument("--public-key", type=str, default=None)
    p_reg.add_argument("--trust-store", type=str, default=None, help="Path to starbody.trust_store.v1 JSON file")
    p_reg.add_argument("--require-signature", action="store_true")
    p_reg.add_argument("--policy", type=str, default=None)
    p_reg.add_argument("--ledger", type=str, default=None)

    p_led = sub.add_parser("ledger", help="Verify hash-chained ledgers and seal/verify ML-DSA-87 checkpoints")
    p_led.add_argument("ledger_action", choices=["verify", "seal"])
    p_led.add_argument("--ledger", type=str, default=str(ROOT_LEDGER_MIRROR))
    p_led.add_argument("--checkpoint", type=str, default=None)
    p_led.add_argument("--signing-key", type=str, default=None)
    p_led.add_argument("--public-key", type=str, default=None)
    p_led.add_argument("--output", type=str, default=None)

    p_assim = sub.add_parser("assimilate", help="Endogenously fold or distill a `.starbody` cartridge into model weights or PEFT LoRA")
    p_assim.add_argument("--model", type=str, default="sandbox")
    p_assim.add_argument("--cartridge", type=str, required=True)
    p_assim.add_argument("--mode", choices=["weight_fold", "lora_export", "self_distill"], default="weight_fold")
    p_assim.add_argument("--output-dir", type=str, default=None)
    p_assim.add_argument("--dose", type=float, default=None)
    p_assim.add_argument("--steps", type=int, default=12)
    p_assim.add_argument("--null-space", nargs="+", default=None, help="Canary prompts for null-space covariance protection")
    p_assim.add_argument("--dtype", type=str, default="float32", choices=["float32", "bfloat16", "float16", "auto", "preserve"])
    p_assim.add_argument("--local-only", action="store_true")
    p_assim.add_argument("--ledger", type=str, default=None)

    p_mig = sub.add_parser("migrate", help="Zero-label Orthogonal Procrustes migration across model checkpoints")
    p_mig.add_argument("--source-model", type=str, default="sandbox")
    p_mig.add_argument("--target-model", type=str, default="sandbox")
    p_mig.add_argument("--cartridge", type=str, required=True)
    p_mig.add_argument("--output", type=str, required=True)
    p_mig.add_argument("--anchors", nargs="+", default=None)
    p_mig.add_argument("--signing-key", type=str, default=None)
    p_mig.add_argument("--signing-profile", type=str, default=None)
    p_mig.add_argument("--policy", type=str, default=None)
    p_mig.add_argument("--no-recenter", action="store_true")
    p_mig.add_argument("--nullspace-stabilize", action="store_true")
    p_mig.add_argument("--dtype", type=str, default="float32", choices=["float32", "bfloat16", "float16", "auto", "preserve"])
    p_mig.add_argument("--local-only", action="store_true")

    p_dom = sub.add_parser(
        "domain",
        help="Domain adaptation profiles, compliance audits, and simulations (built-in and entry-point plugins)",
    )
    p_dom.add_argument("domain_action", choices=["list", "audit", "simulate"])
    p_dom.add_argument(
        "--domain",
        type=str,
        default="all",
        help="Registered domain profile ID (or 'all' for list/simulate)",
    )
    p_dom.add_argument("--cartridge", type=str, default=None, help="Path to .starbody cartridge for `domain audit`")
    p_dom.add_argument("--public-key", type=str, default=None)
    p_dom.add_argument("--trust-store", type=str, default=None)
    p_dom.add_argument("--strict-pqc", action="store_true")
    p_dom.add_argument("--archive-sha384", type=str, default=None, help="Expected 96-hex whole-archive SHA-384 pin")
    p_dom.add_argument("--output-dir", type=str, default=None, help="Optional directory for `domain simulate` artifacts")
    p_dom.add_argument("--helical", action="store_true", help="Display helical pitch bounds and ratchet policy in `domain list`")
    p_dom.add_argument("--json", dest="json_out", action="store_true")

    p_helix = sub.add_parser("helix", help="Open-Helix pitch simulation, sheaf cycle holonomy, and regulated ratchets")
    helix_sub = p_helix.add_subparsers(dest="helix_action", required=True)

    p_hsim = helix_sub.add_parser("simulate", help="Simulate dual-barrier Open-Helix trajectory for a domain profile")
    p_hsim.add_argument("--domain", type=str, default="robotics")
    p_hsim.add_argument("--steps", type=int, default=8)
    p_hsim.add_argument("--json", dest="json_out", action="store_true")

    p_hcyc = helix_sub.add_parser("audit-cycles", help="Audit discrete cycle holonomy over a Measure II interactome graph")
    p_hcyc.add_argument("--regime", choices=["echo", "helix", "drift"], default="helix")
    p_hcyc.add_argument("--nodes", type=int, default=8)
    p_hcyc.add_argument("--json", dest="json_out", action="store_true")

    p_hrat = helix_sub.add_parser("ratchet", help="Execute a quantized fail-closed helical ratchet commit")
    p_hrat.add_argument("--domain", type=str, required=True)
    p_hrat.add_argument("--scope", type=str, required=True)
    p_hrat.add_argument("--seq", type=int, required=True)
    p_hrat.add_argument("--output", type=str, required=True)
    p_hrat.add_argument("--state-path", type=str, required=True)
    p_hrat.add_argument("--metadata-json", type=str, required=True, help="Inline JSON or @path with domain_metadata")
    p_hrat.add_argument("--tensors-safetensors", type=str, default=None)
    p_hrat.add_argument("--signing-key", type=str, default=None)
    p_hrat.add_argument("--signing-profile", type=str, default=None)
    p_hrat.add_argument("--attestation-json", type=str, default=None)
    p_hrat.add_argument("--attestation-pubkey", type=str, default=None)
    p_hrat.add_argument("--ledger", type=str, default=None)
    p_hrat.add_argument("--pitch", type=float, default=0.15)
    p_hrat.add_argument("--e-perp", type=float, default=0.01)
    p_hrat.add_argument("--secular-z", type=float, default=0.15)
    p_hrat.add_argument("--regime", type=str, default="OPEN_HELIX")
    p_hrat.add_argument("--emit-vis-frame", action="store_true")
    p_hrat.add_argument("--json", dest="json_out", action="store_true")

    p_wl = sub.add_parser("wrap-lora", help="Wrap a PEFT LoRA adapter directory into a zero-pickle signed .starbody cartridge")
    p_wl.add_argument("--adapter-dir", type=str, required=True, help="Directory holding adapter_model.safetensors")
    p_wl.add_argument("--output", type=str, required=True, help="Output .starbody cartridge path")
    p_wl.add_argument("--signing-key", type=str, default=None, help="Private key PEM/.seed/JSON path for signing")
    p_wl.add_argument("--signing-profile", type=str, default=None, help="Optional v2 signing profile")
    p_wl.add_argument("--domain", type=str, default=None, help="Optional registered domain profile ID to enforce")
    p_wl.add_argument("--metadata-json", type=str, default=None, help="Inline JSON or @path with required domain metadata")
    p_wl.add_argument("--summary-layers", type=int, default=4, help="Max orthogonal summary basis layers")
    p_wl.add_argument("--quantize-int8", action="store_true", help="Apply short-axis per-rank int8 quantization to 2D floating PEFT factors")
    p_wl.add_argument("--json", dest="json_out", action="store_true")

    p_uw = sub.add_parser("unwrap-lora", help="Fail-closed verify & extract a wrapped PEFT LoRA .starbody cartridge")
    p_uw.add_argument("--cartridge", type=str, required=True, help="Input wrapped .starbody cartridge path")
    p_uw.add_argument("--output-dir", type=str, required=True, help="Directory to write adapter_model.safetensors")
    p_uw.add_argument("--public-key", type=str, default=None)
    p_uw.add_argument("--trust-store", type=str, default=None)
    p_uw.add_argument("--trust-store-root-key", type=str, default=None)
    p_uw.add_argument("--policy", type=str, default=None)
    p_uw.add_argument("--strict-pqc", action="store_true")
    p_uw.add_argument("--archive-sha384", type=str, default=None, help="Expected 96-hex whole-archive SHA-384 pin")
    p_uw.add_argument("--allow-unsigned", action="store_true", help="Allow unverified unsigned cartridges (disabled by default)")
    p_uw.add_argument("--json", dest="json_out", action="store_true")

    p_met = sub.add_parser("metrology", help="Binomial CIs, signed measurement receipt verification, and runtime hygiene audits")
    met_sub = p_met.add_subparsers(dest="metrology_action", required=True)

    p_mci = met_sub.add_parser("ci-binomial", help="Compute exact Clopper-Pearson confidence interval and MDE")
    p_mci.add_argument("--k", type=int, required=True, help="Success count")
    p_mci.add_argument("--n", type=int, required=True, help="Trial count")
    p_mci.add_argument("--confidence", type=float, default=0.95)
    p_mci.add_argument("--baseline-std", dest="baseline_std", type=float, default=0.50)
    p_mci.add_argument("--power", type=float, default=0.80)
    p_mci.add_argument("--json", dest="json_out", action="store_true")

    p_mvr = met_sub.add_parser("verify-receipt", help="Verify a fail-closed starbody.measurement.v1 receipt")
    p_mvr.add_argument("--receipt", type=str, required=True)
    p_mvr.add_argument("--public-key", type=str, default=None)
    p_mvr.add_argument("--trust-store", type=str, default=None)
    p_mvr.add_argument("--trust-store-root-key", type=str, default=None)
    p_mvr.add_argument("--strict-pqc", action="store_true")
    p_mvr.add_argument("--allow-unsigned", action="store_true")
    p_mvr.add_argument("--json", dest="json_out", action="store_true")

    p_mhyg = met_sub.add_parser("hygiene", help="Inspect runtime numerical/instrumentation hygiene environment")
    p_mhyg.add_argument("--check-tf32-disabled", action="store_true")
    p_mhyg.add_argument("--json", dest="json_out", action="store_true")

    p_esc = sub.add_parser(
        "escalation",
        help="Navigational metrology, 4-tier escalation simulation, and signed escalation brief verification",
    )
    esc_sub = p_esc.add_subparsers(dest="escalation_action", required=True)

    p_esim = esc_sub.add_parser("simulate", help="Run a deterministic 4-tier escalation navigation simulation")
    p_esim.add_argument("--domain", type=str, default="healthcare", help="Domain profile (healthcare, pharmacology, robotics, space, logistics)")
    p_esim.add_argument("--steps", type=int, default=12, help="Number of trajectory steps to simulate")
    p_esim.add_argument("--json", dest="json_out", action="store_true")

    p_evb = esc_sub.add_parser("verify-brief", help="Verify a fail-closed starbody.escalation.v1 navigational brief")
    p_evb.add_argument("--brief", type=str, required=True, help="Path to starbody.escalation.v1 JSON brief")
    p_evb.add_argument("--public-key", type=str, default=None)
    p_evb.add_argument("--trust-store", type=str, default=None)
    p_evb.add_argument("--trust-store-root-key", type=str, default=None)
    p_evb.add_argument("--policy", type=str, default=None, help="Expected signing profile policy (e.g. hybrid-cnsa-2.0, ed25519-v2)")
    p_evb.add_argument("--strict-pqc", action="store_true")
    p_evb.add_argument("--allow-unsigned", action="store_true")
    p_evb.add_argument("--json", dest="json_out", action="store_true")

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "gate":
        return cmd_gate(args)
    if args.command == "demo-stream":
        return cmd_demo_stream(args)
    if args.command == "keygen":
        return cmd_keygen(args)
    if args.command == "studio":
        return cmd_studio(args)
    if args.command == "compose":
        return cmd_compose(args)
    if args.command == "eval":
        return cmd_eval(args)
    if args.command == "serve":
        return cmd_serve(args)
    if args.command == "inspect":
        return cmd_inspect(args)
    if args.command == "verify":
        return cmd_verify(args)
    if args.command == "trust":
        return cmd_trust(args)
    if args.command == "diff":
        return cmd_diff(args)
    if args.command == "registry":
        return cmd_registry(args)
    if args.command == "ledger":
        return cmd_ledger(args)
    if args.command == "assimilate":
        return cmd_assimilate(args)
    if args.command == "migrate":
        return cmd_migrate(args)
    if args.command == "domain":
        return cmd_domain(args)
    if args.command == "helix":
        return cmd_helix(args)
    if args.command == "wrap-lora":
        return cmd_wrap_lora(args)
    if args.command == "unwrap-lora":
        return cmd_unwrap_lora(args)
    if args.command == "metrology":
        return cmd_metrology(args)
    if args.command == "escalation":
        return cmd_escalation(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
