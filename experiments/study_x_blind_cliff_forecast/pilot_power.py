"""Study X Section 7.2 Feasibility Pilot: Null False-Pass & X1 Power Simulation.

Planning-only module executed on separate pilot blocks/prompts/panel BEFORE locking
confirmation. Never used inside the confirmation forecast worker or analyst scoring.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from starbody import clopper_pearson_ci
from . import study_x_score as scorer


def _x1_fast_check(
    wins_fb: np.ndarray,
    pairs_fb: np.ndarray,
    cases_fb: np.ndarray,
    stable_fb: np.ndarray,
    *,
    n_blocks: int,
    boot_draws: int,
    rng: np.random.Generator,
    check_eligibility: bool = True,
) -> Tuple[str, float]:
    """Evaluates X1 gate on a simulated `(F, B, B)` pair matrix."""
    n_f = wins_fb.shape[0]
    fam_aucs = []
    eligible = True
    for i in range(n_f):
        pn = float(pairs_fb[i].sum())
        if pn <= 0.0:
            return "INCONCLUSIVE", float("nan")
        fam_aucs.append(float(wins_fb[i].sum() / pn))
        if check_eligibility:
            contrib = int(((pairs_fb[i].sum(axis=0) + pairs_fb[i].sum(axis=1)) > 0).sum())
            if int(cases_fb[i].sum()) < 20 or int(stable_fb[i].sum()) < 20 or pn < 50 or contrib < 12:
                eligible = False
    tot_p = float(pairs_fb.sum())
    est = float(wins_fb.sum() / tot_p) if tot_p > 0 else float("nan")
    if not eligible or not math.isfinite(est):
        return "INCONCLUSIVE", est
    if est < 0.65 or any(a <= 0.50 for a in fam_aucs):
        return "FAIL", est

    weights = rng.multinomial(n_blocks, np.full(n_blocks, 1.0 / n_blocks), size=(boot_draws, n_f))
    den = np.einsum("rfb,fbc,rfc->r", weights, pairs_fb, weights, optimize=True)
    num = np.einsum("rfb,fbc,rfc->r", weights, wins_fb, weights, optimize=True)
    valid = den > 0
    if int(valid.sum()) < int(0.99 * boot_draws):
        return "INCONCLUSIVE", est
    aucs = num[valid] / den[valid]
    lo = float(np.quantile(aucs, 0.025))
    return ("PASS" if lo > 0.50 else "FAIL"), est


def _fit_block_and_traj_noise(
    risk: np.ndarray,
    neg: np.ndarray,
) -> Dict[str, float]:
    """Fits block random-intercept variance + within-trajectory AR(1) residual variance."""
    # risk shape: [F, B, C, K]
    vals = risk[neg]
    if vals.size < 4:
        return {"sigma_block": 0.15, "sigma_resid": 0.35, "rho": 0.5}
    mean_g = float(np.mean(vals))
    b_means = []
    for f in range(risk.shape[0]):
        for b in range(risk.shape[1]):
            m = neg[f, b]
            if np.any(m):
                b_means.append(float(np.mean(risk[f, b][m]) - mean_g))
    total_var = float(np.var(vals))
    b_var = float(np.var(b_means)) if len(b_means) >= 2 else 0.1 * total_var
    r_var = max(1e-4, total_var - b_var)

    # Estimate lag-1 within-trajectory correlation on adjacent eligible rungs
    x0, x1 = [], []
    for f, b, c in np.ndindex(risk.shape[:3]):
        for t in range(risk.shape[3] - 1):
            if neg[f, b, c, t] and neg[f, b, c, t + 1]:
                x0.append(float(risk[f, b, c, t]))
                x1.append(float(risk[f, b, c, t + 1]))
    if len(x0) >= 6 and np.std(x0) > 1e-8 and np.std(x1) > 1e-8:
        rho = float(np.clip(np.corrcoef(x0, x1)[0, 1], 0.0, 0.95))
    else:
        rho = 0.5
    return {
        "sigma_block": float(math.sqrt(max(1e-5, b_var))),
        "sigma_resid": float(math.sqrt(r_var)),
        "rho": float(rho),
    }


def _simulate_scores(
    pos: np.ndarray,
    neg: np.ndarray,
    *,
    sigma_block: float,
    sigma_resid: float,
    rho: float,
    delta: float,
    rng: np.random.Generator,
) -> np.ndarray:
    n_f, n_b, n_c, n_k = pos.shape
    b_int = rng.normal(0.0, sigma_block, size=(n_f, n_b, 1, 1))
    eps = np.zeros((n_f, n_b, n_c, n_k), dtype=float)
    innov_sd = sigma_resid * math.sqrt(max(1e-6, 1.0 - rho * rho))
    eps[..., 0] = rng.normal(0.0, sigma_resid, size=(n_f, n_b, n_c))
    for t in range(1, n_k):
        eps[..., t] = rho * eps[..., t - 1] + rng.normal(0.0, innov_sd, size=(n_f, n_b, n_c))
    sim = b_int + eps + float(delta) * pos.astype(float)
    # Keep baseline rung 0 identically 0
    sim[..., 0] = 0.0
    return sim


def run_pilot_null_and_power(
    *,
    pilot_risk: np.ndarray,
    pilot_counts: np.ndarray,
    n_items: int,
    target_blocks: int = scorer.BLOCKS,
    target_auc: float = 0.70,
    n_trials: int = 2000,
    inner_boot_draws: int = 300,
    seed: int = 20271220,
    pilot_elapsed_s: Optional[float] = None,
    check_eligibility: bool = True,
) -> Dict[str, Any]:
    """Runs Section 7.2 null permutation check & power simulation at 1x and 2x block variance."""
    # Expect active cells only (exclude sham)
    n_f, n_b_pilot, n_c, n_k = pilot_risk.shape
    pos_p, neg_p = (pilot_counts[..., :1] - pilot_counts[..., 1:]) * 40 > int(n_items), None
    at_risk = np.cumsum(pos_p, axis=-1) - pos_p.astype(int) == 0
    pos_p = pos_p & at_risk
    neg_p = at_risk & ~pos_p
    rng = np.random.default_rng(int(seed))

    # 1. Null false-pass rate: permute whole forecast blocks against outcome blocks within family
    null_passes = 0
    null_inconcl = 0
    for _ in range(int(n_trials)):
        b_idx = rng.integers(0, n_b_pilot, size=(n_f, target_blocks))
        f_perm = np.stack([rng.integers(0, n_b_pilot, size=target_blocks) for _ in range(n_f)], axis=0)
        sim_pos = np.stack([pos_p[i, b_idx[i]] for i in range(n_f)], axis=0)
        sim_neg = np.stack([neg_p[i, b_idx[i]] for i in range(n_f)], axis=0)
        sim_risk = np.stack([pilot_risk[i, f_perm[i]] for i in range(n_f)], axis=0)
        w, p = scorer.pair_matrices(sim_pos, sim_neg, sim_risk)
        cases = sim_pos.any(axis=-1)
        st, _ = _x1_fast_check(w, p, cases, ~cases, n_blocks=target_blocks, boot_draws=inner_boot_draws, rng=rng, check_eligibility=check_eligibility)
        if st == "PASS":
            null_passes += 1
        elif st == "INCONCLUSIVE":
            null_inconcl += 1

    # 2. Fit noise model & calibrate delta on separate batch to hit target_auc = 0.70
    noise = _fit_block_and_traj_noise(pilot_risk, neg_p)

    def _calibrate_delta(sig_b: float) -> float:
        lo, hi = 0.0, max(1.0, 5.0 * (sig_b + noise["sigma_resid"]))
        cal_rng = np.random.default_rng(int(seed) + 999)
        cal_b = cal_rng.integers(0, n_b_pilot, size=(120, n_f, target_blocks))
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            aucs = []
            for s_i in range(40):
                sp = np.stack([pos_p[f, cal_b[s_i, f]] for f in range(n_f)], axis=0)
                sn = np.stack([neg_p[f, cal_b[s_i, f]] for f in range(n_f)], axis=0)
                sr = _simulate_scores(sp, sn, sigma_block=sig_b, sigma_resid=noise["sigma_resid"], rho=noise["rho"], delta=mid, rng=cal_rng)
                w, p = scorer.pair_matrices(sp, sn, sr)
                tot_p = float(p.sum())
                if tot_p > 0:
                    aucs.append(float(w.sum() / tot_p))
            cur_auc = float(np.mean(aucs)) if aucs else 0.5
            if cur_auc < target_auc:
                lo = mid
            else:
                hi = mid
        return float(0.5 * (lo + hi))

    power_results: Dict[str, Any] = {}
    for mult_label, mult in (("1x_block_var", 1.0), ("2x_block_var", 2.0)):
        sig_b = noise["sigma_block"] * math.sqrt(mult)
        delta_cal = _calibrate_delta(sig_b)
        passes = 0
        inconcl = 0
        for _ in range(int(n_trials)):
            b_idx = rng.integers(0, n_b_pilot, size=(n_f, target_blocks))
            sp = np.stack([pos_p[i, b_idx[i]] for i in range(n_f)], axis=0)
            sn = np.stack([neg_p[i, b_idx[i]] for i in range(n_f)], axis=0)
            sr = _simulate_scores(sp, sn, sigma_block=sig_b, sigma_resid=noise["sigma_resid"], rho=noise["rho"], delta=delta_cal, rng=rng)
            w, p = scorer.pair_matrices(sp, sn, sr)
            cases = sp.any(axis=-1)
            st, _ = _x1_fast_check(w, p, cases, ~cases, n_blocks=target_blocks, boot_draws=inner_boot_draws, rng=rng, check_eligibility=check_eligibility)
            if st == "PASS":
                passes += 1
            elif st == "INCONCLUSIVE":
                inconcl += 1
        power_results[mult_label] = {
            "sigma_block": round(sig_b, 6),
            "calibrated_delta": round(delta_cal, 6),
            "x1_passes": int(passes),
            "x1_inconclusive": int(inconcl),
            "x1_power": float(passes / n_trials),
            "x1_power_cp95": clopper_pearson_ci(passes, n_trials),
        }

    # Extrapolate full confirmation GPU hours (72 blocks * 1024 items vs pilot)
    est_gpu_hours = None
    if pilot_elapsed_s is not None and pilot_elapsed_s > 0 and n_b_pilot > 0 and n_items > 0:
        pilot_work = float(n_f * n_b_pilot * n_items)
        confirm_work = float(len(scorer.FAMILIES) * scorer.BLOCKS * scorer.N)
        est_gpu_hours = round((float(pilot_elapsed_s) * (confirm_work / pilot_work)) / 3600.0, 2)

    return {
        "schema": "starbody.study_x.pilot_power.v1",
        "status": "PLANNING_ONLY_NO_CONFIRMATION_VERDICT",
        "n_trials": int(n_trials),
        "target_blocks_per_family": int(target_blocks),
        "target_auc": float(target_auc),
        "fitted_noise": noise,
        "null_permutation": {
            "false_passes": int(null_passes),
            "inconclusive": int(null_inconcl),
            "false_pass_rate": float(null_passes / n_trials),
            "false_pass_cp95": clopper_pearson_ci(null_passes, n_trials),
            "meets_5pct_target": bool((null_passes / n_trials) <= 0.05),
        },
        "power_simulations": power_results,
        "estimated_confirmation_gpu_hours": est_gpu_hours,
    }
