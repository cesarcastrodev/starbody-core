"""
Core Instrumentation Metrology, Uncertainty Quantification & Signed Measurement Receipts (v5.8.0).

Promotes Study O/P experimental discipline into first-class reusable kernel primitives:
  1. Exact float64 perturbation metrology (`measure_relative_perturbation`,
     `calibrate_gain_for_target_delta`, `verify_so_k_invariants`).
  2. Zero-dependency statistical uncertainty & power (`clopper_pearson_ci`,
     `paired_bootstrap_ci`, `minimum_detectable_effect`).
  3. Runtime instrumentation hygiene auditing (`audit_runtime_hygiene`: eval mode,
     lingering forward hooks, TF32 flags, padding side, chat template hash).
  4. Canonical SHA-384 + optional PQC/Ed25519 signed `starbody.measurement.v1` receipts
     (`build_measurement_receipt`, `verify_measurement_receipt`).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from smp_core import float64_device, to_float64_safe
from starbody.crypto import (
    SIGNING_PROFILES,
    HybridKeypair,
    LoadedPublicKey,
    StarbodyIntegrityError,
    StarbodyPolicyError,
    StarbodySignatureError,
    StarbodyTrustStore,
    compute_digests,
    load_private_key,
    load_public_key,
    load_trust_store,
    normalize_alg_name,
    resolve_signing_profile,
    sign_payload,
    strict_json_bytes,
    verify_payload,
)

MEASUREMENT_RECEIPT_FORMAT = "starbody.measurement.v1"
MEASUREMENT_SIGN_CONTEXT = b"starbody.measurement.v1"


# ---------------------------------------------------------------------------
# Pure-Python Special Functions (Zero External SciPy Dependency)
# ---------------------------------------------------------------------------


def _betacf(a: float, b: float, x: float) -> float:
    """Evaluates continued fraction for regularized incomplete beta I_x(a, b)."""
    max_iter = 200
    eps = 3e-15
    fpmin = 1e-300

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """Computes I_x(a, b) cleanly for a > 0, b > 0, 0 <= x <= 1."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return max(0.0, min(1.0, bt * _betacf(a, b, x) / a))
    return max(0.0, min(1.0, 1.0 - bt * _betacf(b, a, 1.0 - x) / b))


def _norm_ppf(p: float) -> float:
    """Acklam inverse standard normal CDF accurate to < 1.15e-9 on (0, 1)."""
    if not (0.0 < p < 1.0):
        raise ValueError(f"Probability p must lie in (0, 1), got {p!r}.")

    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )

    p_low = 0.02425
    p_high = 1.0 - p_low
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        return (
            (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
            / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        )
    if p <= p_high:
        q = p - 0.5
        r = q * q
        return (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
            * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(
        (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
        / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    )


# ---------------------------------------------------------------------------
# Uncertainty Quantification & Power Diagnostics
# ---------------------------------------------------------------------------


def observed_proportion(successes: int, trials: int) -> Optional[float]:
    """Returns an observed binomial proportion, or ``None`` when no trials exist.

    A zero-denominator measurement is not evaluable and must never be converted to
    a perfect recall, zero false-positive rate, or any other favourable value.
    """
    if isinstance(successes, bool) or isinstance(trials, bool):
        raise ValueError("successes and trials must be integers, not bool.")
    if not isinstance(successes, (int, np.integer)) or not isinstance(trials, (int, np.integer)):
        raise ValueError("successes and trials must be integers.")
    k, n = int(successes), int(trials)
    if n < 0 or k < 0 or k > n:
        raise ValueError(f"Require 0 <= successes <= trials; got successes={k}, trials={n}.")
    if n == 0:
        return None
    return float(k) / float(n)


def proportion_gate(
    successes: int,
    trials: int,
    *,
    lower: Optional[float] = None,
    upper: Optional[float] = None,
    min_trials: int = 1,
) -> bool:
    """Fail-closed threshold gate for an observed proportion.

    Invalid counts raise a programming/data error. Insufficient coverage, including
    an empty denominator, returns ``False`` rather than manufacturing a PASS.
    """
    if isinstance(min_trials, bool) or not isinstance(min_trials, (int, np.integer)) or int(min_trials) < 1:
        raise ValueError("min_trials must be an integer >= 1.")
    if lower is None and upper is None:
        raise ValueError("At least one of lower or upper must be supplied.")
    lo = -math.inf if lower is None else float(lower)
    hi = math.inf if upper is None else float(upper)
    if not math.isfinite(lo) and lower is not None:
        raise ValueError("lower must be finite when supplied.")
    if not math.isfinite(hi) and upper is not None:
        raise ValueError("upper must be finite when supplied.")
    if lo > hi:
        raise ValueError("lower cannot exceed upper.")
    rate = observed_proportion(successes, trials)
    return bool(rate is not None and int(trials) >= int(min_trials) and lo <= rate <= hi)


def finite_metric_at_most(value: Any, upper: float) -> bool:
    """Returns whether a required numeric metric is present, finite, and within cap."""
    if value is None or isinstance(value, bool):
        return False
    try:
        observed = float(value)
        cap = float(upper)
    except (TypeError, ValueError, OverflowError):
        return False
    return bool(math.isfinite(observed) and math.isfinite(cap) and observed <= cap)


def clopper_pearson_ci(
    successes: int,
    trials: int,
    *,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """
    Computes exact two-sided Clopper-Pearson binomial confidence interval [ci_lo, ci_hi]
    at level (1 - alpha) without external dependencies.
    """
    if isinstance(successes, bool) or isinstance(trials, bool):
        raise ValueError("successes and trials must be integers, not bool.")
    k = int(successes)
    n = int(trials)
    alp = float(alpha)
    if n <= 0:
        raise ValueError(f"trials must be > 0, got {n}.")
    if k < 0 or k > n:
        raise ValueError(f"successes must satisfy 0 <= k <= n ({n}), got {k}.")
    if not math.isfinite(alp) or not (0.0 < alp < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha!r}.")

    p_hat = float(k) / float(n)
    half_alp = 0.5 * alp

    if k == 0:
        lo = 0.0
    elif k == n:
        lo = half_alp ** (1.0 / float(n))
    else:
        lo_a, lo_b = 0.0, p_hat
        for _ in range(72):
            mid = 0.5 * (lo_a + lo_b)
            if _regularized_incomplete_beta(float(k), float(n - k + 1), mid) < half_alp:
                lo_a = mid
            else:
                lo_b = mid
        lo = 0.5 * (lo_a + lo_b)

    if k == n:
        hi = 1.0
    elif k == 0:
        hi = 1.0 - (half_alp ** (1.0 / float(n)))
    else:
        hi_a, hi_b = p_hat, 1.0
        for _ in range(72):
            mid = 0.5 * (hi_a + hi_b)
            if _regularized_incomplete_beta(float(k + 1), float(n - k), mid) < 1.0 - half_alp:
                hi_a = mid
            else:
                hi_b = mid
        hi = 0.5 * (hi_a + hi_b)

    lo = max(0.0, min(p_hat, float(lo)))
    hi = min(1.0, max(p_hat, float(hi)))
    out: Dict[str, Any] = {
        "successes": k,
        "trials": n,
        "proportion": round(p_hat, 8),
        "alpha": alp,
        "confidence_level": round(1.0 - alp, 6),
        "ci_lo": round(lo, 8),
        "ci_hi": round(hi, 8),
    }
    if abs(alp - 0.05) < 1e-9:
        out["ci95_lo"] = out["ci_lo"]
        out["ci95_hi"] = out["ci_hi"]
    return out


def paired_bootstrap_ci(
    a_vals: Sequence[float],
    b_vals: Sequence[float],
    *,
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 20261221,
) -> Dict[str, Any]:
    """
    Computes deterministic paired percentile bootstrap CI for `mean(a_vals - b_vals)`.
    """
    a = np.asarray(list(a_vals), dtype=np.float64)
    b = np.asarray(list(b_vals), dtype=np.float64)
    if a.ndim != 1 or b.ndim != 1 or a.shape != b.shape or a.size == 0:
        raise ValueError(f"Expected non-empty 1D equal-length sequences, got shapes {a.shape} vs {b.shape}.")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("Non-finite value passed to paired_bootstrap_ci.")
    alp = float(alpha)
    if not math.isfinite(alp) or not (0.0 < alp < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha!r}.")

    diff = a - b
    mean_d = float(np.mean(diff))
    if diff.size == 1:
        lo = mean_d
        hi = mean_d
        se = 0.0
    else:
        n_boot = max(100, int(n_resamples))
        rng = np.random.default_rng(int(seed))
        idx = rng.integers(0, diff.size, size=(n_boot, diff.size))
        boot = diff[idx].mean(axis=1)
        lo = float(np.percentile(boot, 50.0 * alp))
        hi = float(np.percentile(boot, 100.0 * (1.0 - 0.5 * alp)))
        se = float(np.std(boot, ddof=1))

    out: Dict[str, Any] = {
        "mean_diff": float(mean_d),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "std_err": float(se),
        "n_pairs": int(diff.size),
        "alpha": alp,
        "confidence_level": round(1.0 - alp, 6),
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }
    if abs(alp - 0.05) < 1e-9:
        out["ci95_lo"] = float(lo)
        out["ci95_hi"] = float(hi)
    return out


def minimum_detectable_effect(
    n_samples: int,
    baseline_std: float = 0.5,
    *,
    alpha: float = 0.05,
    power: float = 0.80,
    paired: bool = True,
    min_recommended_n: int = 30,
) -> Dict[str, Any]:
    """
    Computes two-sided minimum detectable effect (MDE) and small-sample power flag.
    """
    n = int(n_samples)
    sd = float(baseline_std)
    alp = float(alpha)
    pwr = float(power)
    if n <= 0:
        raise ValueError(f"n_samples must be > 0, got {n}.")
    if not math.isfinite(sd) or sd < 0.0:
        raise ValueError(f"baseline_std must be finite and >= 0, got {baseline_std!r}.")
    if not (0.0 < alp < 1.0) or not (0.5 < pwr < 1.0):
        raise ValueError(f"Expected alpha in (0, 1) and power in (0.5, 1), got alpha={alp}, power={pwr}.")

    z_alpha = _norm_ppf(1.0 - 0.5 * alp)
    z_power = _norm_ppf(pwr)
    factor = math.sqrt((1.0 if paired else 2.0) / float(n))
    mde = (z_alpha + z_power) * sd * factor
    return {
        "n_samples": n,
        "baseline_std": float(sd),
        "alpha": alp,
        "power": pwr,
        "paired": bool(paired),
        "z_alpha": round(z_alpha, 6),
        "z_power": round(z_power, 6),
        "mde": float(mde),
        "min_recommended_n": int(min_recommended_n),
        "underpowered_warning": bool(n < int(min_recommended_n)),
    }


# ---------------------------------------------------------------------------
# Float64 Perturbation & SO(k) Geometry Metrology
# ---------------------------------------------------------------------------


def _apply_layer_spec_single(h_vec: torch.Tensor, spec: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """Applies a steering spec (`rot_mat`+`u_sub`, `norm_add_vec`, or `add_vec`) in float64."""
    h64 = to_float64_safe(h_vec, torch.device("cpu"))
    if "rot_mat" in spec and "u_sub" in spec:
        u = to_float64_safe(spec["u_sub"], torch.device("cpu"))
        r = to_float64_safe(spec["rot_mat"], torch.device("cpu"))
        c = h64 @ u
        return h64 + (c @ r.T - c) @ u.T
    if "norm_add_vec" in spec:
        v = to_float64_safe(spec["norm_add_vec"], torch.device("cpu")).reshape(1, -1)
        n_before = torch.linalg.norm(h64, dim=-1, keepdim=True).clamp(min=1e-12)
        shifted = h64 + v
        n_after = torch.linalg.norm(shifted, dim=-1, keepdim=True).clamp(min=1e-12)
        return shifted * (n_before / n_after)
    if "add_vec" in spec:
        v = to_float64_safe(spec["add_vec"], torch.device("cpu")).reshape(1, -1)
        return h64 + v
    return h64


def measure_relative_perturbation(
    acts_before: Mapping[int, torch.Tensor],
    acts_after: Mapping[int, torch.Tensor],
) -> Dict[str, Any]:
    """
    Measures matched perturbation `E[||h' - h||_2 / ||h||_2]`, percentiles, cosine shift,
    and relative L2 norm drift in float64 across shared layers.
    """
    common_layers = sorted(set(int(k) for k in acts_before.keys()) & set(int(k) for k in acts_after.keys()))
    if not common_layers:
        raise ValueError("acts_before and acts_after share no layer indices.")

    rel_deltas: List[float] = []
    rel_norm_drifts: List[float] = []
    cos_sims: List[float] = []
    per_layer: Dict[str, Dict[str, float]] = {}

    for li in common_layers:
        hb_raw = acts_before[li].detach()
        ha_raw = acts_after[li].detach()
        if hb_raw.shape != ha_raw.shape:
            raise ValueError(f"Layer {li} shape mismatch: {tuple(hb_raw.shape)} vs {tuple(ha_raw.shape)}.")
        if hb_raw.numel() == 0:
            raise ValueError(f"Layer {li} contains empty tensor.")

        hb = to_float64_safe(hb_raw, torch.device("cpu")).reshape(-1, int(hb_raw.shape[-1]))
        ha = to_float64_safe(ha_raw, torch.device("cpu")).reshape(-1, int(ha_raw.shape[-1]))
        if not (bool(torch.isfinite(hb).all().item()) and bool(torch.isfinite(ha).all().item())):
            raise ValueError(f"Non-finite activations encountered at layer {li}.")

        nb = torch.linalg.norm(hb, dim=-1).clamp(min=1e-12)
        na = torch.linalg.norm(ha, dim=-1).clamp(min=1e-12)
        diff_n = torch.linalg.norm(ha - hb, dim=-1)

        rel_l = diff_n / nb
        norm_drift_l = torch.abs(na - nb) / nb
        cos_l = (torch.sum(hb * ha, dim=-1) / (nb * na)).clamp(-1.0, 1.0)

        rel_vals = [float(x) for x in rel_l.tolist()]
        nd_vals = [float(x) for x in norm_drift_l.tolist()]
        cs_vals = [float(x) for x in cos_l.tolist()]
        rel_deltas.extend(rel_vals)
        rel_norm_drifts.extend(nd_vals)
        cos_sims.extend(cs_vals)
        per_layer[str(li)] = {
            "mean_relative_delta": float(np.mean(rel_vals)),
            "max_relative_delta": float(np.max(rel_vals)),
            "max_rel_norm_drift": float(np.max(nd_vals)),
            "mean_cosine_sim": float(np.mean(cs_vals)),
        }

    arr_d = np.asarray(rel_deltas, dtype=np.float64)
    arr_n = np.asarray(rel_norm_drifts, dtype=np.float64)
    arr_c = np.asarray(cos_sims, dtype=np.float64)
    return {
        "mean_relative_delta": float(np.mean(arr_d)),
        "p95_relative_delta": float(np.percentile(arr_d, 95.0)),
        "max_relative_delta": float(np.max(arr_d)),
        "max_rel_norm_drift": float(np.max(arr_n)),
        "mean_cosine_sim": float(np.mean(arr_c)),
        "layers_measured": common_layers,
        "per_layer": per_layer,
    }


def calibrate_gain_for_target_delta(
    calib_acts: Mapping[int, torch.Tensor],
    spec_fn: Callable[[float], Mapping[int, Mapping[str, torch.Tensor]]],
    target_delta: float,
    *,
    gain_hi: float = math.pi,
    tol: float = 1e-4,
    max_iter: int = 32,
) -> Dict[str, Any]:
    """
    Bisects gain `g in [0, gain_hi]` so `spec_fn(g)` matches `target_delta` on `calib_acts`.
    """
    tgt = float(target_delta)
    if not math.isfinite(tgt) or tgt < 0.0:
        raise ValueError(f"target_delta must be finite and >= 0, got {target_delta!r}.")
    if tgt == 0.0:
        return {
            "gain": 0.0,
            "target_delta": 0.0,
            "calibrated_delta": 0.0,
            "budget_saturated": False,
            "max_rel_norm_drift": 0.0,
            "iterations": 0,
        }

    acts_cpu: Dict[int, torch.Tensor] = {}
    for li, mat in calib_acts.items():
        t64 = to_float64_safe(mat.detach(), torch.device("cpu"))
        acts_cpu[int(li)] = t64.reshape(-1, int(mat.shape[-1]))

    def _eval(gain: float) -> Tuple[float, float]:
        specs = spec_fn(float(gain))
        after_map: Dict[int, torch.Tensor] = {}
        for li, h in acts_cpu.items():
            sp = specs.get(li)
            after_map[li] = _apply_layer_spec_single(h, sp) if sp is not None else h
        rep = measure_relative_perturbation(acts_cpu, after_map)
        return float(rep["mean_relative_delta"]), float(rep["max_rel_norm_drift"])

    lo = 0.0
    hi = float(gain_hi)
    d_hi, nd_hi = _eval(hi)
    if d_hi <= tgt:
        return {
            "gain": hi,
            "target_delta": tgt,
            "calibrated_delta": d_hi,
            "budget_saturated": True,
            "max_rel_norm_drift": nd_hi,
            "iterations": 1,
        }

    iters = 0
    best_g = 0.5 * hi
    best_d = 0.0
    best_nd = 0.0
    for _ in range(max(1, int(max_iter))):
        iters += 1
        mid = 0.5 * (lo + hi)
        d_mid, nd_mid = _eval(mid)
        best_g, best_d, best_nd = mid, d_mid, nd_mid
        if abs(d_mid - tgt) <= float(tol):
            break
        if d_mid < tgt:
            lo = mid
        else:
            hi = mid

    return {
        "gain": float(best_g),
        "target_delta": tgt,
        "calibrated_delta": float(best_d),
        "budget_saturated": False,
        "max_rel_norm_drift": float(best_nd),
        "iterations": iters,
    }


def verify_so_k_invariants(
    rotations_or_specs: Mapping[int, Any],
    *,
    ortho_tol: float = 1e-6,
    det_tol: float = 1e-6,
    basis_tol: float = 1e-5,
    skew_tol: float = 1e-6,
) -> Dict[str, Any]:
    """
    Verifies float64 `SO(k)` invariants across layers:
      - `||R^T R - I||_F <= ortho_tol`
      - `|det(R) - 1| <= det_tol`
      - Optional `u_sub`: `||U^T U - I||_F <= basis_tol`
      - Optional `a_skew`: `||A + A^T||_F <= skew_tol`
    """
    if not rotations_or_specs:
        raise ValueError("rotations_or_specs must contain at least one layer.")

    max_ortho = 0.0
    max_det = 0.0
    max_basis = 0.0
    max_skew = 0.0
    per_layer: Dict[str, Dict[str, float]] = {}

    for raw_k, entry in sorted(rotations_or_specs.items(), key=lambda kv: int(kv[0])):
        li = int(raw_k)
        row_stats: Dict[str, float] = {}
        if isinstance(entry, torch.Tensor):
            rot = entry
            u_sub = None
            a_skew = None
        elif isinstance(entry, Mapping):
            rot = entry.get("rot_mat")
            u_sub = entry.get("u_sub")
            a_skew = entry.get("a_skew")
        else:
            raise TypeError(f"Unsupported entry type at layer {li}: {type(entry).__name__}.")

        if rot is not None:
            r64 = to_float64_safe(rot.detach(), torch.device("cpu"))
            if r64.ndim != 2 or r64.shape[0] != r64.shape[1]:
                raise ValueError(f"Layer {li} rot_mat must be square 2D, got {tuple(r64.shape)}.")
            eye = torch.eye(r64.shape[0], dtype=torch.float64)
            o_err = float(torch.linalg.norm(r64.T @ r64 - eye, ord="fro").item())
            d_err = abs(float(torch.linalg.det(r64).item()) - 1.0)
            row_stats["ortho_err"] = o_err
            row_stats["det_err"] = d_err
            if math.isfinite(o_err):
                max_ortho = max(max_ortho, o_err)
            else:
                max_ortho = float("inf")
            if math.isfinite(d_err):
                max_det = max(max_det, d_err)
            else:
                max_det = float("inf")

        if u_sub is not None:
            u64 = to_float64_safe(u_sub.detach(), torch.device("cpu"))
            if u64.ndim != 2 or u64.shape[1] == 0:
                raise ValueError(f"Layer {li} u_sub must be 2D [d, k>=1], got {tuple(u64.shape)}.")
            eye_k = torch.eye(u64.shape[1], dtype=torch.float64)
            b_err = float(torch.linalg.norm(u64.T @ u64 - eye_k, ord="fro").item())
            row_stats["basis_ortho_err"] = b_err
            max_basis = max(max_basis, b_err) if math.isfinite(b_err) else float("inf")

        if a_skew is not None:
            a64 = to_float64_safe(a_skew.detach(), torch.device("cpu"))
            if a64.ndim != 2 or a64.shape[0] != a64.shape[1]:
                raise ValueError(f"Layer {li} a_skew must be square 2D, got {tuple(a64.shape)}.")
            s_err = float(torch.linalg.norm(a64 + a64.T, ord="fro").item())
            row_stats["skew_err"] = s_err
            max_skew = max(max_skew, s_err) if math.isfinite(s_err) else float("inf")

        per_layer[str(li)] = row_stats

    passed = (
        math.isfinite(max_ortho)
        and math.isfinite(max_det)
        and math.isfinite(max_basis)
        and math.isfinite(max_skew)
        and max_ortho <= float(ortho_tol)
        and max_det <= float(det_tol)
        and max_basis <= float(basis_tol)
        and max_skew <= float(skew_tol)
    )
    return {
        "max_ortho_err": float(max_ortho),
        "max_det_err": float(max_det),
        "max_basis_ortho_err": float(max_basis),
        "max_skew_err": float(max_skew),
        "passed": bool(passed),
        "per_layer": per_layer,
    }


# ---------------------------------------------------------------------------
# Runtime Instrumentation Hygiene Audit
# ---------------------------------------------------------------------------


def audit_runtime_hygiene(
    model: Optional[torch.nn.Module] = None,
    *,
    tokenizer: Optional[Any] = None,
    expected_eval: bool = True,
    expected_no_grad_params: bool = False,
    check_tf32_disabled: bool = False,
    expected_padding_side: Optional[str] = None,
    allow_active_hooks: bool = False,
) -> Dict[str, Any]:
    """
    Checks runtime instrumentation hygiene prior to evaluation/sealing:
      - `model.training` mode (`eval` vs `train`)
      - lingering forward / forward-pre hooks across all modules
      - trainable parameter count (`requires_grad=True`)
      - parameter dtypes & devices
      - CUDA TF32 flags (`matmul` and `cudnn`) when CUDA is active
      - tokenizer `padding_side`, `pad_token_id`, and `chat_template_sha256`
    """
    violations: List[str] = []
    warnings: List[str] = []

    training_mode: Optional[bool] = None
    active_forward_hooks = 0
    active_pre_hooks = 0
    grad_param_count = 0
    total_param_count = 0
    dtypes: List[str] = []
    devices: List[str] = []

    if model is not None:
        training_mode = bool(model.training)
        if expected_eval and training_mode:
            violations.append("Model is in training mode (`model.training=True`); call `model.eval()`.")
        dtype_set = set()
        dev_set = set()
        for p in model.parameters():
            total_param_count += 1
            if p.requires_grad:
                grad_param_count += 1
            dtype_set.add(str(p.dtype))
            dev_set.add(str(p.device))
        dtypes = sorted(dtype_set)
        devices = sorted(dev_set)

        if expected_no_grad_params and grad_param_count > 0:
            violations.append(
                f"Expected frozen backbone (`requires_grad=False`), found {grad_param_count} trainable parameters."
            )

        for mod in model.modules():
            fh = getattr(mod, "_forward_hooks", None)
            if isinstance(fh, dict):
                active_forward_hooks += len(fh)
            ph = getattr(mod, "_forward_pre_hooks", None)
            if isinstance(ph, dict):
                active_pre_hooks += len(ph)
        if not allow_active_hooks and (active_forward_hooks + active_pre_hooks) > 0:
            violations.append(
                f"Detected {active_forward_hooks} active forward hooks and {active_pre_hooks} pre-hooks."
            )

    cuda_avail = bool(torch.cuda.is_available())
    tf32_matmul = bool(torch.backends.cuda.matmul.allow_tf32) if hasattr(torch.backends, "cuda") else None
    tf32_cudnn = bool(torch.backends.cudnn.allow_tf32) if hasattr(torch.backends, "cudnn") else None
    if check_tf32_disabled and cuda_avail:
        if tf32_matmul or tf32_cudnn:
            violations.append(
                f"TF32 enabled under strict precision audit (matmul={tf32_matmul}, cudnn={tf32_cudnn})."
            )

    padding_side: Optional[str] = None
    pad_token_id: Optional[int] = None
    chat_template_sha256: Optional[str] = None
    if tokenizer is not None:
        raw_ps = getattr(tokenizer, "padding_side", None)
        padding_side = str(raw_ps) if raw_ps is not None else None
        raw_pid = getattr(tokenizer, "pad_token_id", None)
        pad_token_id = int(raw_pid) if isinstance(raw_pid, int) else None
        if pad_token_id is None:
            warnings.append("Tokenizer `pad_token_id` is None; batched generation requires explicit pad fallback.")
        if expected_padding_side is not None and padding_side != str(expected_padding_side):
            violations.append(
                f"Tokenizer padding_side mismatch: expected '{expected_padding_side}', got '{padding_side}'."
            )
        tmpl = getattr(tokenizer, "chat_template", None)
        if tmpl:
            chat_template_sha256 = hashlib.sha256(str(tmpl).encode("utf-8")).hexdigest()

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "warnings": warnings,
        "model_training": training_mode,
        "active_forward_hooks": int(active_forward_hooks),
        "active_forward_pre_hooks": int(active_pre_hooks),
        "trainable_param_tensors": int(grad_param_count),
        "total_param_tensors": int(total_param_count),
        "param_dtypes": dtypes,
        "param_devices": devices,
        "cuda_available": cuda_avail,
        "tf32_matmul_allowed": tf32_matmul,
        "tf32_cudnn_allowed": tf32_cudnn,
        "tokenizer_padding_side": padding_side,
        "tokenizer_pad_token_id": pad_token_id,
        "chat_template_sha256": chat_template_sha256,
    }


# ---------------------------------------------------------------------------
# Canonical SHA-384 & Signed Measurement Receipts (`starbody.measurement.v1`)
# ---------------------------------------------------------------------------


def _normalize_metrics_dict(metrics: Mapping[str, float]) -> Dict[str, float]:
    if not isinstance(metrics, Mapping) or not metrics:
        raise StarbodyIntegrityError("Measurement receipt requires non-empty finite numeric `metrics`.")
    cleaned: Dict[str, float] = {}
    for k, v in metrics.items():
        if isinstance(v, bool):
            raise StarbodyPolicyError(f"Non-numeric bool metric '{k}' rejected.")
        val = float(v)
        if not math.isfinite(val):
            raise StarbodyPolicyError(f"Non-finite validation metric '{k}': {v!r}.")
        cleaned[str(k)] = val
    return cleaned


def _sign_measurement_body(body_bytes: bytes, signing_key: Any, signing_profile: Optional[str]) -> Dict[str, Any]:
    prof = resolve_signing_profile(signing_key, signing_profile=signing_profile)
    req_algs = tuple(prof["required_algs"])
    sigs_out: Dict[str, Any] = {}

    if isinstance(signing_key, HybridKeypair):
        key_map: Dict[str, Any] = {
            "ml-dsa-87": signing_key.ml_dsa_87,
            "ed25519": signing_key.ed25519,
        }
    elif isinstance(signing_key, Mapping):
        key_map = {normalize_alg_name(str(k)): v for k, v in signing_key.items()}
    else:
        kp = signing_key if hasattr(signing_key, "alg") and hasattr(signing_key, "seed_bytes_raw") else load_private_key(signing_key)
        assert isinstance(req_algs, tuple) and len(req_algs) == 1
        key_map = {req_algs[0]: kp}

    for alg in req_algs:
        if alg not in key_map:
            raise StarbodyPolicyError(f"Signing key for '{alg}' missing from measurement signing credentials.")
        res = sign_payload(body_bytes, key_map[alg], context=MEASUREMENT_SIGN_CONTEXT, alg=alg)
        sigs_out[alg] = {
            "alg": res["alg"],
            "key_id": res["key_id"],
            "signature_b64": base64.b64encode(res["signature"]).decode("ascii"),
        }
    return {"profile": str(prof["profile"]), "entries": sigs_out}


def build_measurement_receipt(
    *,
    subject_id: str,
    model_id: str,
    metrics: Mapping[str, float],
    sample_counts: Optional[Mapping[str, int]] = None,
    intervals: Optional[Mapping[str, Mapping[str, Any]]] = None,
    perturbation_summary: Optional[Mapping[str, Any]] = None,
    hygiene_audit: Optional[Mapping[str, Any]] = None,
    dataset_sha256: Optional[str] = None,
    runner_sha256: Optional[str] = None,
    min_recommended_n: int = 30,
    signing_key: Any = None,
    signing_profile: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Builds a canonical `starbody.measurement.v1` receipt binding metrics (`validation_metrics_sha384`),
    sample sizes, uncertainty intervals, perturbation/hygiene telemetry, and optional PQC/Ed25519
    detached signatures over raw UTF-8 canonical body bytes.
    """
    clean_metrics = _normalize_metrics_dict(metrics)
    metrics_sha384 = compute_digests(strict_json_bytes(clean_metrics))["sha384"]

    counts_clean: Dict[str, int] = {}
    small_warnings: List[str] = []
    if sample_counts is not None:
        for k, raw_n in sample_counts.items():
            n_val = int(raw_n)
            if n_val <= 0:
                raise ValueError(f"sample_counts['{k}'] must be > 0, got {n_val}.")
            counts_clean[str(k)] = n_val
            if n_val < int(min_recommended_n):
                small_warnings.append(
                    f"Split '{k}' has n={n_val} < min_recommended_n={int(min_recommended_n)}; report confidence intervals."
                )

    body: Dict[str, Any] = {
        "format": MEASUREMENT_RECEIPT_FORMAT,
        "subject_id": str(subject_id),
        "model_id": str(model_id),
        "metrics": clean_metrics,
        "validation_metrics_sha384": metrics_sha384,
        "sample_counts": counts_clean,
        "intervals": {str(k): dict(v) for k, v in (intervals or {}).items()},
        "perturbation_summary": dict(perturbation_summary) if perturbation_summary is not None else None,
        "hygiene_audit": dict(hygiene_audit) if hygiene_audit is not None else None,
        "dataset_sha256": str(dataset_sha256).lower() if dataset_sha256 is not None else None,
        "runner_sha256": str(runner_sha256).lower() if runner_sha256 is not None else None,
        "small_sample_warnings": small_warnings,
    }
    body_bytes = strict_json_bytes(body)
    body["receipt_sha384"] = compute_digests(body_bytes)["sha384"]

    if signing_key is not None:
        sig_block = _sign_measurement_body(body_bytes, signing_key, signing_profile)
        body["signing_profile"] = sig_block["profile"]
        body["signatures"] = sig_block["entries"]
    return body


def verify_measurement_receipt(
    receipt: Mapping[str, Any],
    *,
    public_key: Any = None,
    trust_store: Any = None,
    trust_store_root_key: Any = None,
    require_signature: bool = False,
    policy: Optional[str] = None,
    strict_pqc: bool = False,
) -> Dict[str, Any]:
    """
    Fail-closed verification of a `starbody.measurement.v1` receipt:
      - validates schema + finite metrics + `validation_metrics_sha384`
      - validates canonical `receipt_sha384` (excluding `receipt_sha384`, `signatures`, `signing_profile`)
      - verifies detached signature(s) against pinned `public_key` or `StarbodyTrustStore`
        when present or when `require_signature=True`.
    """
    if not isinstance(receipt, Mapping) or receipt.get("format") != MEASUREMENT_RECEIPT_FORMAT:
        raise StarbodyIntegrityError(
            f"Unsupported measurement receipt format: expected '{MEASUREMENT_RECEIPT_FORMAT}', got {receipt.get('format')!r}."
        )

    clean_metrics = _normalize_metrics_dict(receipt.get("metrics"))  # type: ignore[arg-type]
    actual_metrics_sha384 = compute_digests(strict_json_bytes(clean_metrics))["sha384"]
    recorded_m_sha384 = str(receipt.get("validation_metrics_sha384", "")).strip().lower()
    if len(recorded_m_sha384) != 96 or not hmac.compare_digest(actual_metrics_sha384, recorded_m_sha384):
        raise StarbodyIntegrityError(
            f"Measurement receipt `validation_metrics_sha384` mismatch: recorded '{recorded_m_sha384}', computed '{actual_metrics_sha384}'."
        )

    core_body = {
        k: v
        for k, v in receipt.items()
        if k not in ("receipt_sha384", "signatures", "signing_profile")
    }
    body_bytes = strict_json_bytes(core_body)
    actual_r_sha384 = compute_digests(body_bytes)["sha384"]
    recorded_r_sha384 = str(receipt.get("receipt_sha384", "")).strip().lower()
    if len(recorded_r_sha384) != 96 or not hmac.compare_digest(actual_r_sha384, recorded_r_sha384):
        raise StarbodyIntegrityError(
            f"Measurement receipt `receipt_sha384` mismatch: recorded '{recorded_r_sha384}', computed '{actual_r_sha384}'."
        )

    raw_sigs = receipt.get("signatures")
    sig_present = isinstance(raw_sigs, Mapping) and len(raw_sigs) > 0
    if require_signature and not sig_present:
        raise StarbodySignatureError("Measurement receipt is unsigned while `require_signature=True`.")

    store_obj: Optional[StarbodyTrustStore] = None
    if trust_store is not None:
        store_obj = load_trust_store(trust_store, root_public_key=trust_store_root_key)

    pub_loaded: Optional[Union[LoadedPublicKey, Dict[str, LoadedPublicKey]]] = None
    if public_key is not None:
        pub_loaded = load_public_key(public_key)

    verified_algs: List[str] = []
    verified_issuers: Dict[str, str] = {}
    sig_valid: Optional[bool] = None

    if sig_present or require_signature or policy is not None or strict_pqc:
        if not sig_present:
            raise StarbodySignatureError(
                "Measurement receipt is unsigned while signature, policy, or strict_pqc verification was requested."
            )
        if pub_loaded is None and store_obj is None:
            raise StarbodySignatureError(
                "Measurement receipt carries signatures (or requires verification) without pinned `public_key` or `trust_store`."
            )
        assert isinstance(raw_sigs, Mapping)
        sig_algs = {normalize_alg_name(str(k)): v for k, v in raw_sigs.items()}
        if policy is not None:
            if policy not in SIGNING_PROFILES:
                raise StarbodyPolicyError(f"Unknown signing policy '{policy}'.")
            req_algs = set(SIGNING_PROFILES[policy]["required_algs"])
            if set(sig_algs.keys()) != req_algs:
                raise StarbodyPolicyError(
                    f"Measurement receipt signature algorithms {sorted(sig_algs)} do not match policy '{policy}' ({sorted(req_algs)})."
                )
        for alg, sig_entry in sorted(sig_algs.items()):
            if not isinstance(sig_entry, Mapping):
                raise StarbodySignatureError(f"Malformed signature entry for {alg}.")
            try:
                sig_bytes = base64.b64decode(str(sig_entry.get("signature_b64", "")), validate=True)
            except Exception as exc:
                raise StarbodySignatureError(f"Malformed base64 signature for {alg}: {exc}") from exc
            exp_kid = str(sig_entry.get("key_id", "")).strip() or None
            if store_obj is not None:
                if exp_kid is None:
                    raise StarbodySignatureError(f"Measurement receipt {alg} signature missing key_id for trust-store lookup.")
                pinned_lk, store_entry = store_obj.resolve_active_key(alg, exp_kid)
                verify_payload(
                    body_bytes,
                    sig_bytes,
                    pinned_lk,
                    context=MEASUREMENT_SIGN_CONTEXT,
                    alg=alg,
                    expected_key_id=exp_kid,
                )
                verified_issuers[alg] = store_entry.issuer
            else:
                assert pub_loaded is not None
                verify_payload(
                    body_bytes,
                    sig_bytes,
                    pub_loaded,
                    context=MEASUREMENT_SIGN_CONTEXT,
                    alg=alg,
                    expected_key_id=exp_kid,
                )
            verified_algs.append(alg)
        sig_valid = True
        if strict_pqc and not any(a in ("ml-dsa-87", "ml-dsa-65") for a in verified_algs):
            raise StarbodyPolicyError(
                f"strict_pqc=True requires verified ML-DSA-87 or ML-DSA-65 signature; got {verified_algs}."
            )

    hyg = receipt.get("hygiene_audit")
    hygiene_ok = True if not isinstance(hyg, Mapping) else bool(hyg.get("passed", True))
    return {
        "verified": True,
        "format": MEASUREMENT_RECEIPT_FORMAT,
        "subject_id": str(receipt.get("subject_id", "")),
        "model_id": str(receipt.get("model_id", "")),
        "validation_metrics_sha384": actual_metrics_sha384,
        "receipt_sha384": actual_r_sha384,
        "signature_present": sig_present,
        "signature_valid": sig_valid,
        "verified_algorithms": verified_algs,
        "verified_issuers": verified_issuers,
        "hygiene_passed": hygiene_ok,
        "small_sample_warnings": list(receipt.get("small_sample_warnings") or ()),
    }


__all__ = [
    "MEASUREMENT_RECEIPT_FORMAT",
    "MEASUREMENT_SIGN_CONTEXT",
    "audit_runtime_hygiene",
    "build_measurement_receipt",
    "calibrate_gain_for_target_delta",
    "clopper_pearson_ci",
    "finite_metric_at_most",
    "measure_relative_perturbation",
    "minimum_detectable_effect",
    "observed_proportion",
    "paired_bootstrap_ci",
    "proportion_gate",
    "verify_measurement_receipt",
    "verify_so_k_invariants",
]
