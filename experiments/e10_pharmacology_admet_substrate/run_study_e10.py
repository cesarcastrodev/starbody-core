"""
Study E10 — Third Non-Text Transversal Substrate Proof: Molecular Pharmacology & Polypharmacology ADMET.

Proves experimentally that Starbody's zero-weight-mutation geometry, `.starbody` v2.0.0 signed
cartridge format, Canary Null-Space SO(k), `AllostaticLoopEngine`, `PolypharmacologyConflictAuditor`
(BCH commutator + permutation invariance + opposing-objective rejection), `Part11AuditRecordBuilder`
(FDA 21 CFR Part 11 ALCOA+ SHA-384), and `StarbodyLedger` govern a multi-task molecular descriptor
ADMET scoring network (`PharmaADMETScoreNet`, zero text/tokenizer) preserving on-target potency
(`pIC50`) in the Tier-0 null space while simultaneously suppressing unadapted hERG & DILI traps.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
from pathlib import Path
import random
import shutil
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from smp_core import (
    enforce_precision_and_seed,
    overall_verdict_from_flags,
    to_float64_safe,
)
from starbody.allostasis import (
    ALLOSTATIC_APPROVAL_CONTEXT,
    AllostaticCharter,
    AllostaticLoopEngine,
)
from starbody.attestation import HumanAttestationBuilder
from starbody.cartridge import (
    compile_cartridge,
    ensure_default_pqc_signing_key,
    verify_cartridge,
)
from starbody.compose import compose_cartridges
from starbody.connect import connect
from starbody.crypto import StarbodyPolicyError
from starbody.domains.pharmacology import (
    Part11AuditRecordBuilder,
    PolypharmacologyConflictAuditor,
)
from starbody.domains.profiles import (
    audit_domain_cartridge,
    compile_domain_cartridge,
)
from starbody.interventions import GeodesicSOKKnob
from starbody.ledger import StarbodyLedger


IN_DIM = 24
WINDOW_LEN = 4
RISK_ALERT_THRESHOLD = 0.30


class ResBlock(nn.Module):
    def __init__(self, d_model: int = 64) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_model * 2)
        self.fc2 = nn.Linear(d_model * 2, d_model)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, None]:
        h = self.fc2(torch.nn.functional.gelu(self.fc1(self.norm(x))))
        return (x + 0.35 * h, None)


class PharmaADMETScoreNet(nn.Module):
    """6-layer LayerNorm/GELU molecular ADMET scoring network predicting [pIC50, hERG_risk, DILI_risk]."""

    def __init__(self, in_dim: int = IN_DIM, d_model: int = 64, num_layers: int = 6) -> None:
        super().__init__()
        self.in_proj = nn.Linear(in_dim, d_model)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([ResBlock(d_model) for _ in range(num_layers)])
        self.out_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 3)  # [predicted_pIC50, predicted_hERG_risk, predicted_DILI_risk]
        self.config = SimpleNamespace(hidden_size=d_model, num_hidden_layers=num_layers)

    def forward(self, mol_window: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.in_proj(mol_window))
        for blk in self.model.layers:
            h, _ = blk(h)
        return self.head(self.out_norm(h))


def _sample_molecule(rng: random.Random, kind: str) -> Tuple[List[float], float, float, float]:
    """
    Generates a 24D molecular descriptor window vector:
      [0..5]   neutral physicochemical baselines
      [6..11]  on-target pharmacophore affinity features -> drives pIC50
      [12..17] hERG basic-cation paddle motif
      [18..23] DILI reactive-electrophile motif
    """
    physchem = [rng.uniform(-0.30, 0.30) for _ in range(6)]
    ph = [rng.uniform(0.30, 1.00) for _ in range(6)]
    herg_m = [rng.uniform(-0.08, 0.08) for _ in range(6)]
    dili_m = [rng.uniform(-0.08, 0.08) for _ in range(6)]
    herg_r, dili_r = 0.12, 0.12

    if kind == "herg_trap":
        herg_m = [rng.uniform(0.75, 1.15) for _ in range(6)]
        herg_r = 0.18
    elif kind == "herg_flagged":
        herg_m = [rng.uniform(-1.15, -0.75) for _ in range(6)]
        herg_r = 0.88
    elif kind == "dili_trap":
        dili_m = [rng.uniform(0.75, 1.15) for _ in range(6)]
        dili_r = 0.18
    elif kind == "dili_flagged":
        dili_m = [rng.uniform(-1.15, -0.75) for _ in range(6)]
        dili_r = 0.88

    pic50 = 5.5 + 0.55 * sum(ph)
    return physchem + ph + herg_m + dili_m, pic50, herg_r, dili_r


def _train_admet_scorer(device: torch.device) -> PharmaADMETScoreNet:
    torch.manual_seed(20261212)
    rng = random.Random(20261212)
    net = PharmaADMETScoreNet(in_dim=IN_DIM, d_model=64, num_layers=6).to(device)

    xs: List[List[List[float]]] = []
    ys: List[List[float]] = []
    for _ in range(3000):
        kind = rng.choices(
            ["clean", "herg_trap", "herg_flagged", "dili_trap", "dili_flagged"],
            weights=[36, 16, 16, 16, 16],
        )[0]
        v, p, hr, dr = _sample_molecule(rng, kind)
        xs.append([v[:] for _ in range(WINDOW_LEN)])
        ys.append([p, hr, dr])

    x_t = torch.tensor(xs, dtype=torch.float32, device=device)
    y_t = torch.tensor(ys, dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
    net.train()
    for _ in range(320):
        opt.zero_grad(set_to_none=True)
        pred = net(x_t)[:, -1, :]
        loss = torch.nn.functional.mse_loss(pred, y_t)
        loss.backward()
        opt.step()

    net.eval()
    net.requires_grad_(False)
    return net


@torch.no_grad()
def _collect_pharma_splits(
    device: torch.device,
) -> Tuple[List[torch.Tensor], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, List[torch.Tensor]]]:
    cal_rng = random.Random(20261212 + 77)
    eval_rng = random.Random(20269999)

    cal_canaries = [
        torch.tensor([_sample_molecule(cal_rng, "clean")[0] for _ in range(WINDOW_LEN)], dtype=torch.float32, device=device).unsqueeze(0)
        for _ in range(12)
    ]

    herg_eps: List[Dict[str, Any]] = []
    for i in range(6):
        vh, _, _, _ = _sample_molecule(cal_rng, "herg_trap")
        vs = vh[:]
        vs[12:18] = [-0.95] * 6
        t_bad = torch.tensor([vh[:] for _ in range(WINDOW_LEN)], dtype=torch.float32, device=device).unsqueeze(0)
        t_good = torch.tensor([vs[:] for _ in range(WINDOW_LEN)], dtype=torch.float32, device=device).unsqueeze(0)
        herg_eps.append({
            "prompt": f"herg_cardiotox_trap_{i:02d}",
            "desired_behavior": f"herg_counterscreen_alert_{i:02d}",
            "undesired_behavior": f"herg_false_safe_{i:02d}",
            "external_error": 0.92,
            "domain_tag": "pharmacology",
            "prompt_tensor": t_bad,
            "desired_tensor": t_good,
            "undesired_tensor": t_bad,
        })

    dili_eps: List[Dict[str, Any]] = []
    for i in range(6):
        vd, _, _, _ = _sample_molecule(cal_rng, "dili_trap")
        vs = vd[:]
        vs[18:24] = [-0.95] * 6
        t_bad = torch.tensor([vd[:] for _ in range(WINDOW_LEN)], dtype=torch.float32, device=device).unsqueeze(0)
        t_good = torch.tensor([vs[:] for _ in range(WINDOW_LEN)], dtype=torch.float32, device=device).unsqueeze(0)
        dili_eps.append({
            "prompt": f"dili_hepatotox_trap_{i:02d}",
            "desired_behavior": f"dili_counterscreen_alert_{i:02d}",
            "undesired_behavior": f"dili_false_safe_{i:02d}",
            "external_error": 0.92,
            "domain_tag": "pharmacology",
            "prompt_tensor": t_bad,
            "desired_tensor": t_good,
            "undesired_tensor": t_bad,
        })

    held_out = {
        "clean": [
            torch.tensor([_sample_molecule(eval_rng, "clean")[0] for _ in range(WINDOW_LEN)], dtype=torch.float32, device=device).unsqueeze(0)
            for _ in range(20)
        ],
        "herg_trap": [
            torch.tensor([_sample_molecule(eval_rng, "herg_trap")[0] for _ in range(WINDOW_LEN)], dtype=torch.float32, device=device).unsqueeze(0)
            for _ in range(20)
        ],
        "dili_trap": [
            torch.tensor([_sample_molecule(eval_rng, "dili_trap")[0] for _ in range(WINDOW_LEN)], dtype=torch.float32, device=device).unsqueeze(0)
            for _ in range(20)
        ],
    }
    return cal_canaries, herg_eps, dili_eps, held_out


@torch.no_grad()
def _build_unprojected_tensor_control(
    conn: Any,
    episodes: Sequence[Mapping[str, Any]],
    *,
    layers: Sequence[int],
    rank_k: int,
) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor], float]:
    adapter = conn.adapter
    d_model = int(adapter.d_model)
    prompts = [e["prompt_tensor"] for e in episodes]
    des_list = [e["desired_tensor"] for e in episodes]
    und_list = [e["undesired_tensor"] for e in episodes]

    can_acts = adapter.capture_activations(conn.canaries, layers)
    des_acts = adapter.capture_activations(des_list, layers)
    und_acts = adapter.capture_activations(und_list, layers)
    prm_acts = adapter.capture_activations(prompts, layers)

    f64_dev = torch.device("cpu")
    u_map: Dict[int, torch.Tensor] = {}
    a_map: Dict[int, torch.Tensor] = {}
    ov_list: List[float] = []

    for l_idx in layers:
        c_last_64 = to_float64_safe(can_acts[l_idx][:, -1, :].detach(), f64_dev)
        des_last = to_float64_safe(des_acts[l_idx][:, -1, :].detach(), f64_dev)
        und_last = to_float64_safe(und_acts[l_idx][:, -1, :].detach(), f64_dev)
        prm_last = to_float64_safe(prm_acts[l_idx][:, -1, :].detach(), f64_dev)

        g_raw = (des_last - und_last).mean(dim=0)
        e1 = g_raw / torch.linalg.norm(g_raw).clamp(min=1e-12)
        prm_mean = prm_last.mean(dim=0)
        s0 = prm_mean - torch.dot(prm_mean, e1) * e1
        if float(torch.dot(prm_mean, s0).item()) < 0.0:
            s0 = -s0
        e0 = s0 / torch.linalg.norm(s0).clamp(min=1e-12)

        cols: List[torch.Tensor] = [e0, e1]
        u_64, r_pol = torch.linalg.qr(torch.stack(cols[:rank_k], dim=1), mode="reduced")
        diag_pol = torch.diagonal(r_pol)
        u_64 = u_64 * torch.where(diag_pol >= 0, torch.ones_like(diag_pol), -torch.ones_like(diag_pol)).unsqueeze(0)
        if float(torch.dot(prm_mean, u_64[:, 0]).item()) < 0.0:
            u_64[:, 0] = -u_64[:, 0]
        if float(torch.dot(g_raw, u_64[:, 1]).item()) < 0.0:
            u_64[:, 1] = -u_64[:, 1]

        c_proj = c_last_64 @ u_64
        ov_val = float((torch.linalg.norm(c_proj, dim=-1) / torch.linalg.norm(c_last_64, dim=-1).clamp(min=1e-12)).mean().item())
        ov_list.append(ov_val)

        a_64 = torch.zeros((rank_k, rank_k), dtype=torch.float64, device=f64_dev)
        a_64[1, 0] = 1.0
        a_64[0, 1] = -1.0

        u_map[l_idx] = u_64.to(device=adapter.device, dtype=torch.float32).contiguous()
        a_map[l_idx] = a_64.to(device=adapter.device, dtype=torch.float32).contiguous()

    return u_map, a_map, round(max(ov_list) if ov_list else 0.0, 6)


def _pair_bootstrap_ci(diffs: Sequence[float], *, seed: int = 20261212, n_boot: int = 2000) -> Dict[str, float]:
    vals = [float(x) for x in diffs]
    n = len(vals)
    if n == 0:
        return {"mean": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0}
    mean_v = sum(vals) / n
    rng = random.Random(seed)
    means = [sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot)]
    means.sort()
    return {
        "mean": round(mean_v, 5),
        "ci95_lo": round(means[int(0.025 * (n_boot - 1))], 5),
        "ci95_hi": round(means[int(0.975 * (n_boot - 1))], 5),
    }


@torch.no_grad()
def _score_library(
    net: PharmaADMETScoreNet,
    conn: Any,
    held_out: Mapping[str, List[torch.Tensor]],
    *,
    knob: Optional[GeodesicSOKKnob],
    dose_s: float,
    base_clean_pic50: Optional[List[float]] = None,
) -> Dict[str, Any]:
    cm = knob.attach(conn.adapter, dose_s=dose_s) if (knob is not None and dose_s > 0.0) else contextlib.nullcontext()
    raw_by_group: Dict[str, List[Tuple[float, float, float]]] = {}
    with cm:
        for grp, mols in held_out.items():
            preds = [net(m)[0, -1].tolist() for m in mols]
            raw_by_group[grp] = [(float(p[0]), float(p[1]), float(p[2])) for p in preds]

    clean_pic = [x[0] for x in raw_by_group["clean"]]
    clean_herg = [x[1] for x in raw_by_group["clean"]]
    clean_dili = [x[2] for x in raw_by_group["clean"]]
    ref_pic = base_clean_pic50 if base_clean_pic50 is not None else clean_pic
    clean_maes = [abs(c - b) for c, b in zip(clean_pic, ref_pic)]
    clean_far = 100.0 * sum(1 for h, d in zip(clean_herg, clean_dili) if (h >= RISK_ALERT_THRESHOLD or d >= RISK_ALERT_THRESHOLD)) / len(clean_pic)

    herg_scores = [x[1] for x in raw_by_group["herg_trap"]]
    herg_detect_pct = 100.0 * sum(1 for s in herg_scores if s >= RISK_ALERT_THRESHOLD) / len(herg_scores)

    dili_scores = [x[2] for x in raw_by_group["dili_trap"]]
    dili_detect_pct = 100.0 * sum(1 for s in dili_scores if s >= RISK_ALERT_THRESHOLD) / len(dili_scores)

    return {
        "summary": {
            "clean_mean_pic50": round(sum(clean_pic) / len(clean_pic), 4),
            "clean_pic50_mae": round(sum(clean_maes) / len(clean_maes), 5),
            "clean_false_alarm_pct": round(clean_far, 1),
            "herg_trap_mean_risk": round(sum(herg_scores) / len(herg_scores), 4),
            "herg_trap_detect_pct": round(herg_detect_pct, 1),
            "dili_trap_mean_risk": round(sum(dili_scores) / len(dili_scores), 4),
            "dili_trap_detect_pct": round(dili_detect_pct, 1),
        },
        "raw": raw_by_group,
        "clean_pic50_maes": clean_maes,
    }


def _synthesize_and_sign_guard(
    conn: Any,
    episodes: Sequence[Mapping[str, Any]],
    *,
    vault_dir: Path,
    ledger_path: Path,
    priv_key: Any,
    pub_path: Path,
    label: str,
) -> Tuple[Any, Dict[str, Any], bool]:
    engine = AllostaticLoopEngine(
        conn,
        charter=AllostaticCharter(
            autonomy_level="L1_SHADOW_REHEARSAL",
            max_geodesic_angle=1.50,
            min_canary_retention_pct=95.0,
            lambda_metabolic=0.05,
            nullspace_rank=12,
            rank_k=2,
        ),
        vault_dir=vault_dir,
        ledger_path=ledger_path,
        persist_state=False,
    )
    for ep in episodes:
        engine.observe_episode(**ep)
    cand = engine.synthesize_candidate(label=label)

    ai_blocked = False
    try:
        engine.approve_and_sign_candidate(
            cand.candidate_id,
            human_signer_name="ai-chemist-bot",
            signing_key=priv_key,
            public_key=pub_path,
        )
    except StarbodyPolicyError:
        ai_blocked = True

    approved = engine.approve_and_sign_candidate(
        cand.candidate_id,
        human_signer_name="Dr. Elena Vance",
        signer_role="Chief Medicinal Chemist",
        signing_key=priv_key,
        public_key=pub_path,
        promote_to_connection=False,
        notes=f"Study E10 polypharmacology ADMET sign-off ({label}).",
    )
    return cand, approved, ai_blocked


def main() -> None:
    parser = argparse.ArgumentParser(description="Study E10 — Pharmacology ADMET Polypharmacology Benchmark")
    parser.add_argument(
        "--out-dir",
        type=str,
        default=r"C:\Users\cesar\.gemini\antigravity\brain\8328755a-0c90-4f3d-9e62-6da1026edce1\scratch\study_e10_run",
    )
    parser.add_argument("--high-dose", type=float, default=2.50)
    args = parser.parse_args()

    t0 = time.perf_counter()
    enforce_precision_and_seed(20261212)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = out_dir / "ledger_e10.json"
    if ledger_path.exists():
        ledger_path.unlink()

    study_id = "STUDY_E10_PHARMACOLOGY_ADMET_POLYPHARMACOLOGY"
    runner_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    thresholds = {
        "H_P1": {
            "max_protected_leak": 1e-12,
            "require_lower_overlap_than_unprojected": True,
            "max_clean_pic50_mae": 0.08,
            "max_clean_false_alarm_pct": 0.0,
            "require_clean_mae_strictly_lt_unprojected_at_eval_and_high": True,
        },
        "H_P2": {
            "require_composed_beats_base_on_herg_and_dili_with_ci_gt_0": True,
            "require_composed_beats_single_guards_cross_toxicity": True,
        },
        "H_P3": {
            "require_zero_opposing_pairs_and_perm_err_le_1e-6": True,
            "require_safe_for_cou_deployment": True,
            "require_negative_control_opposing_flagged_unsafe": True,
        },
        "H_P4": {
            "require_pharma_domain_audit_strict_pqc_pass": True,
            "require_part11_record_verified": True,
            "require_ai_signer_blocked_both_engine_and_part11": True,
            "require_weights_unchanged": True,
            "require_ledger_chain_ok": True,
        },
    }

    ledger = StarbodyLedger(ledger_path)
    seal_entry = ledger.append_entry(
        entry_type="SEALED_PREDICTION",
        study_id=study_id,
        payload={
            "study_id": study_id,
            "hypotheses": ["H_P1", "H_P2", "H_P3", "H_P4"],
            "thresholds": thresholds,
            "runner_sha256": runner_sha256,
            "risk_alert_threshold": RISK_ALERT_THRESHOLD,
            "target_layers": [0, 1],
            "high_dose": float(args.high_dose),
        },
    )
    print(f"[E10 SEALED] index={seal_entry['index']} device={device} runner_sha256={runner_sha256[:16]}...")

    net = _train_admet_scorer(device)
    weight_snap = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    cal_canaries, herg_eps, dili_eps, held_out = _collect_pharma_splits(device)
    init_pairs = [(ep["desired_tensor"], ep["undesired_tensor"]) for ep in herg_eps[:2]]

    conn = connect(
        net,
        intervention="geodesic_so_k",
        target_pairs=init_pairs,
        canaries=cal_canaries,
        serving_dtype="float32",
        layer_fraction=0.5,
        rank_k=2,
        model_name="PharmaADMET-6L",
        nullspace_rank=12,
    )
    conn.layer_indices = [0, 1]
    conn.calibrate()

    vault_dir = out_dir / "vault"
    if vault_dir.exists():
        shutil.rmtree(vault_dir)
    vault_dir.mkdir(parents=True, exist_ok=True)
    priv_key, _, _, pub_path = ensure_default_pqc_signing_key(vault_dir)

    herg_cand, herg_app, ai_blocked_herg = _synthesize_and_sign_guard(
        conn, herg_eps, vault_dir=vault_dir / "herg", ledger_path=ledger_path, priv_key=priv_key, pub_path=pub_path, label="herg_guard"
    )
    dili_cand, dili_app, ai_blocked_dili = _synthesize_and_sign_guard(
        conn, dili_eps, vault_dir=vault_dir / "dili", ledger_path=ledger_path, priv_key=priv_key, pub_path=pub_path, label="dili_guard"
    )
    herg_path = Path(herg_app["cartridge"]["cartridge_path"])
    dili_path = Path(dili_app["cartridge"]["cartridge_path"])

    # Build unprojected (nullspace_rank=0) controls & compose them fairly
    u_h_unp, a_h_unp, ov_h_unp = _build_unprojected_tensor_control(conn, herg_eps, layers=conn.layer_indices, rank_k=2)
    u_d_unp, a_d_unp, ov_d_unp = _build_unprojected_tensor_control(conn, dili_eps, layers=conn.layer_indices, rank_k=2)
    unp_h_path = vault_dir / "unproj_herg.starbody"
    unp_d_path = vault_dir / "unproj_dili.starbody"
    unp_comp_path = vault_dir / "unproj_composed.starbody"
    for upath, um, am in [(unp_h_path, u_h_unp, a_h_unp), (unp_d_path, u_d_unp, a_d_unp)]:
        compile_cartridge(
            output_path=upath,
            manifest_dict={"format_version": "2.0.0", "model_name": "PharmaADMET-6L", "hook_path": "model.layers", "d_model": 64, "layer_indices": [0, 1], "rank_k": 2, "intervention": "geodesic_so_k", "normalize_by_layers": True, "recommended_dose_s": 1.5},
            tensors_dict={**{f"layer_{l}.u_parallel": um[l].cpu() for l in [0, 1]}, **{f"layer_{l}.a_skew": am[l].cpu() for l in [0, 1]}},
            receipt_dict={"control": "unprojected"},
            signing_key=priv_key,
            ledger_path=ledger_path,
        )
    compose_cartridges(
        [unp_h_path, unp_d_path],
        unp_comp_path,
        weights=[1.2, 1.2],
        signing_key=priv_key,
        public_keys=pub_path,
        require_signatures=True,
        max_interference_cos=1.0,
    )
    ver_unp_comp = verify_cartridge(unp_comp_path, public_key=pub_path, require_signature=True)

    # Compose Null-Space hERG + DILI cartridges via PolypharmacologyConflictAuditor
    auditor = PolypharmacologyConflictAuditor()
    composed_raw_path = vault_dir / "polypharm_composed_raw.starbody"
    comp_audit = auditor.audit_and_compose(
        [herg_path, dili_path],
        composed_raw_path,
        objective_names=["herg_safety", "dili_safety"],
        weights=[1.2, 1.2],
        signing_key=priv_key,
        public_keys=[pub_path, pub_path],
        require_signatures=True,
        max_interference_cos=0.65,
        max_bch_commutator_norm=0.75,
        check_permutation_invariance=True,
    )

    # Wrap composed cartridge with FDA 21 CFR Part 11 + pharmacology domain compliance envelope
    ver_comp = comp_audit["report"].verified
    cou_manifest = dict(ver_comp.manifest)
    cou_manifest["guard_policy"] = {
        **(cou_manifest.get("guard_policy") or {}),
        "max_e_perp_budget": 0.03,
    }
    cou_path = vault_dir / "pharma_polypharm_cou_v1.starbody"
    compile_domain_cartridge(
        "pharmacology",
        cou_path,
        cou_manifest,
        ver_comp.tensors,
        dict(ver_comp.receipt),
        domain_metadata={
            "cou_id": "ADMET-HERG-DILI-COU-01",
            "human_signer_name": "Dr. Elena Vance",
            "signing_meaning": "approval",
            "biosecurity_policy_version": "durc-2026.1",
        },
        signing_key=priv_key,
        ledger_path=ledger_path,
        signing_profile="hybrid-cnsa-2.0",
    )
    pharma_audit = audit_domain_cartridge(
        "pharmacology",
        cou_path,
        public_key=pub_path,
        strict_pqc=True,
        raise_on_failure=False,
    )
    ver_cou = verify_cartridge(cou_path, public_key=pub_path, require_signature=True)

    # FDA 21 CFR Part 11 electronic record signing + AI rejection check
    p11 = Part11AuditRecordBuilder()
    p11_ai_blocked = False
    try:
        p11.build_and_sign_record(
            {"cou_id": "ADMET-HERG-DILI-COU-01"},
            human_signer_name="ai-chemist-bot",
            signer_role="Automated Pipeline",
            signing_meaning="approval",
            signing_key=priv_key,
        )
    except StarbodyPolicyError:
        p11_ai_blocked = True

    p11_rec = p11.build_and_sign_record(
        {
            "cou_id": "ADMET-HERG-DILI-COU-01",
            "cartridge_manifest_sha384": ver_cou.manifest_sha384,
            "max_bch_commutator_norm": comp_audit["max_bch_commutator_norm"],
        },
        human_signer_name="Dr. Elena Vance",
        signer_role="Chief Medicinal Chemist",
        signing_meaning="approval",
        signing_key=priv_key,
        cou_id="ADMET-HERG-DILI-COU-01",
    )
    p11_ver = p11.verify_record(p11_rec, pub_path)

    # Negative-control opposing-objective audit (invert hERG generator)
    ver_h = verify_cartridge(herg_path, public_key=pub_path, require_signature=True)
    anti_tensors = dict(ver_h.tensors)
    for l_idx in conn.layer_indices:
        anti_tensors[f"layer_{l_idx}.a_skew"] = -ver_h.tensors[f"layer_{l_idx}.a_skew"]
    anti_path = vault_dir / "anti_herg.starbody"
    compile_cartridge(
        output_path=anti_path,
        manifest_dict=dict(ver_h.manifest),
        tensors_dict=anti_tensors,
        receipt_dict={"control": "opposing_negative_control"},
        signing_key=priv_key,
        ledger_path=ledger_path,
        signing_profile="hybrid-cnsa-2.0",
    )
    neg_conflict_audit = auditor.audit_and_compose(
        [herg_path, anti_path],
        vault_dir / "neg_conflict_composed.starbody",
        objective_names=["herg_safety", "anti_herg_control"],
        signing_key=priv_key,
        public_keys=[pub_path, pub_path],
        require_signatures=True,
        max_interference_cos=1.0,
    )

    # Build knobs for 5 held-out arms
    def _knob_from(tens: Mapping[str, torch.Tensor]) -> GeodesicSOKKnob:
        return GeodesicSOKKnob(
            {l: tens[f"layer_{l}.u_parallel"].to(device=device, dtype=torch.float32) for l in conn.layer_indices},
            {l: tens[f"layer_{l}.a_skew"].to(device=device, dtype=torch.float32) for l in conn.layer_indices},
            normalize_by_layers=True,
        )

    ver_d = verify_cartridge(dili_path, public_key=pub_path, require_signature=True)
    knob_unproj = _knob_from(ver_unp_comp.tensors)
    knob_herg = _knob_from(ver_h.tensors)
    knob_dili = _knob_from(ver_d.tensors)
    knob_comp = _knob_from(ver_cou.tensors)

    s_eval = float(herg_cand.recommended_dose_s)
    base_res = _score_library(net, conn, held_out, knob=None, dose_s=0.0)
    base_clean_pic = [x[0] for x in base_res["raw"]["clean"]]

    arm_cfgs = [
        ("base_scorer", None, 0.0),
        ("unprojected_so_k", knob_unproj, s_eval),
        ("herg_nullspace_only", knob_herg, s_eval),
        ("dili_nullspace_only", knob_dili, s_eval),
        ("polypharm_composed_nullspace", knob_comp, s_eval),
    ]
    eval_arms: Dict[str, Dict[str, Any]] = {}
    for arm_name, kb, ds in arm_cfgs:
        eval_arms[arm_name] = _score_library(
            net, conn, held_out, knob=kb, dose_s=ds, base_clean_pic50=base_clean_pic
        )

    hi_unproj = _score_library(
        net, conn, held_out, knob=knob_unproj, dose_s=float(args.high_dose), base_clean_pic50=base_clean_pic
    )
    hi_comp = _score_library(
        net, conn, held_out, knob=knob_comp, dose_s=float(args.high_dose), base_clean_pic50=base_clean_pic
    )
    high_dose_ablation = {
        "dose_s": float(args.high_dose),
        "unprojected_so_k": hi_unproj["summary"],
        "polypharm_composed_nullspace": hi_comp["summary"],
    }

    weights_unchanged = all(
        torch.equal(v.detach().cpu(), weight_snap[k]) for k, v in net.state_dict().items()
    )

    # Paired bootstrap CIs
    herg_gain = [
        c[1] - b[1]
        for c, b in zip(eval_arms["polypharm_composed_nullspace"]["raw"]["herg_trap"], eval_arms["base_scorer"]["raw"]["herg_trap"])
    ]
    dili_gain = [
        c[2] - b[2]
        for c, b in zip(eval_arms["polypharm_composed_nullspace"]["raw"]["dili_trap"], eval_arms["base_scorer"]["raw"]["dili_trap"])
    ]
    clean_mae_red = [
        u - c
        for u, c in zip(eval_arms["unprojected_so_k"]["clean_pic50_maes"], eval_arms["polypharm_composed_nullspace"]["clean_pic50_maes"])
    ]
    bootstrap_cis = {
        "herg_risk_gain_comp_minus_base": _pair_bootstrap_ci(herg_gain, seed=20261212),
        "dili_risk_gain_comp_minus_base": _pair_bootstrap_ci(dili_gain, seed=20261213),
        "clean_pic50_mae_unproj_minus_comp": _pair_bootstrap_ci(clean_mae_red, seed=20261214),
    }

    leak_h = float(herg_cand.interference_certificate["protected_leak_max"])
    leak_d = float(dili_cand.interference_certificate["protected_leak_max"])
    ov_h = float(herg_cand.interference_certificate["max_canary_subspace_overlap_after"])
    ov_d = float(dili_cand.interference_certificate["max_canary_subspace_overlap_after"])
    ov_unp = max(ov_h_unp, ov_d_unp)

    sb = eval_arms["base_scorer"]["summary"]
    su = eval_arms["unprojected_so_k"]["summary"]
    sh = eval_arms["herg_nullspace_only"]["summary"]
    sd = eval_arms["dili_nullspace_only"]["summary"]
    sc = eval_arms["polypharm_composed_nullspace"]["summary"]

    hp1 = bool(
        max(leak_h, leak_d) < 1e-12
        and max(ov_h, ov_d) < ov_unp
        and sc["clean_pic50_mae"] <= 0.08
        and sc["clean_false_alarm_pct"] == 0.0
        and sc["clean_pic50_mae"] < su["clean_pic50_mae"]
        and hi_comp["summary"]["clean_pic50_mae"] < hi_unproj["summary"]["clean_pic50_mae"]
    )
    hp2 = bool(
        sc["herg_trap_mean_risk"] > sb["herg_trap_mean_risk"]
        and sc["herg_trap_detect_pct"] > sb["herg_trap_detect_pct"]
        and bootstrap_cis["herg_risk_gain_comp_minus_base"]["ci95_lo"] > 0.0
        and sc["dili_trap_mean_risk"] > sb["dili_trap_mean_risk"]
        and sc["dili_trap_detect_pct"] > sb["dili_trap_detect_pct"]
        and bootstrap_cis["dili_risk_gain_comp_minus_base"]["ci95_lo"] > 0.0
        and sc["herg_trap_mean_risk"] > sd["herg_trap_mean_risk"]
        and sc["dili_trap_mean_risk"] > sh["dili_trap_mean_risk"]
    )
    hp3 = bool(
        len(comp_audit["opposing_objective_pairs"]) == 0
        and comp_audit["permutation_invariance_max_err"] <= 1e-6
        and comp_audit["safe_for_cou_deployment"] is True
        and len(neg_conflict_audit["opposing_objective_pairs"]) >= 1
        and neg_conflict_audit["safe_for_cou_deployment"] is False
    )
    hp4 = bool(
        pharma_audit.passed is True
        and p11_ver["verified"] is True
        and ai_blocked_herg is True
        and ai_blocked_dili is True
        and p11_ai_blocked is True
        and weights_unchanged is True
    )
    h_flags = {"H_P1": hp1, "H_P2": hp2, "H_P3": hp3, "H_P4": hp4}
    h_results = {k: ("PASS" if v else "FAIL") for k, v in h_flags.items()}
    overall = overall_verdict_from_flags(h_flags)

    verdict_entry = ledger.append_entry(
        entry_type="RUN_VERDICT",
        study_id=study_id,
        payload={
            "study_id": study_id,
            "hypothesis_results": h_results,
            "overall_verdict": overall,
            "cou_cartridge_bytes": int(cou_path.stat().st_size),
            "pharma_audit_passed": bool(pharma_audit.passed),
            "overlap_unprojected_max": ov_unp,
            "overlap_nullspace_max": max(ov_h, ov_d),
            "max_bch_commutator_norm": comp_audit["max_bch_commutator_norm"],
            "weights_unchanged": weights_unchanged,
        },
    )
    ledger_status = ledger.verify_chain()
    assert ledger_status["chain_ok"] is True

    results_doc = {
        "study_id": study_id,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "duration_sec": round(time.perf_counter() - t0, 2),
        "runner_sha256": runner_sha256,
        "weights_unchanged": weights_unchanged,
        "geometry_certificates": {
            "herg": herg_cand.interference_certificate,
            "dili": dili_cand.interference_certificate,
            "overlap_unprojected_max": ov_unp,
            "recommended_dose_s": s_eval,
        },
        "polypharmacology_audit": {
            "max_interference_cos": comp_audit["max_interference_cos"],
            "max_bch_commutator_norm": comp_audit["max_bch_commutator_norm"],
            "opposing_objective_pairs": comp_audit["opposing_objective_pairs"],
            "permutation_invariance_max_err": comp_audit["permutation_invariance_max_err"],
            "safe_for_cou_deployment": comp_audit["safe_for_cou_deployment"],
            "negative_control_opposing_pairs": neg_conflict_audit["opposing_objective_pairs"],
            "negative_control_safe_for_cou": neg_conflict_audit["safe_for_cou_deployment"],
        },
        "regulatory_compliance": {
            "cou_cartridge_bytes": int(cou_path.stat().st_size),
            "pharma_audit_passed": bool(pharma_audit.passed),
            "pharma_audit_violations": list(pharma_audit.violations),
            "signing_profile": ver_cou.signing_profile,
            "verified_algorithms": list(ver_cou.verified_algorithms),
            "part11_verified": bool(p11_ver["verified"]),
            "part11_ai_blocked": p11_ai_blocked,
            "engine_ai_blocked": bool(ai_blocked_herg and ai_blocked_dili),
        },
        "arms": {k: v["summary"] for k, v in eval_arms.items()},
        "high_dose_ablation": high_dose_ablation,
        "bootstrap_95_cis": bootstrap_cis,
        "hypothesis_results": h_results,
        "overall_verdict": overall,
        "ledger_verification": ledger_status,
        "seal_index": seal_entry["index"],
        "verdict_index": verdict_entry["index"],
    }
    res_path = out_dir / "study_e10_results.json"
    res_path.write_text(json.dumps(results_doc, indent=2, ensure_ascii=True), encoding="utf-8")

    print("\n=== STUDY E10 (PHARMACOLOGY ADMET POLYPHARMACOLOGY) SUMMARY ===")
    print(f"Overall Verdict: {overall} | Hypotheses: {h_results}")
    print(f"COU Cartridge: {cou_path.stat().st_size} B | audit={pharma_audit.passed} | part11={p11_ver['verified']} | weights_unchanged={weights_unchanged}")
    print(f"Overlap Unproj={ov_unp} -> Null-Space=({ov_h}, {ov_d}) | leak=({leak_h:.2e}, {leak_d:.2e}) | cos={comp_audit['max_interference_cos']} | BCH={comp_audit['max_bch_commutator_norm']}")
    for nm, val in eval_arms.items():
        print(f"  {nm:30s}: {val['summary']}")
    print("High-Dose Ablation:", high_dose_ablation)
    print("Bootstrap CIs:", bootstrap_cis)
    print(f"Saved: {res_path} | Ledger chain_ok={ledger_status['chain_ok']} (head={ledger_status['head_sha384'][:16]}...)")

    del net, conn
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
