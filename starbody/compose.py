"""
Multi-Cartridge Subspace Orthogonalizer & Verified Composer (SMP v3.3 Sprint 2).

Combines two or more verified `.starbody` cartridges targeting the same backbone
architecture (`d_model`, `hook_path`) into a single interference-audited, fail-closed
joint `.starbody` cartridge:
  - Computes pairwise principal-angle cosine interference matrices per layer in float64.
  - Orthonormalizes the union subspace U_joint via thin SVD + reduced QR without
    materializing d_model x d_model matrices.
  - Projects the weighted Lie-algebra generator sum A_joint = sum_i w_i (C_i A_i C_i^T)
    inside U_joint, anti-symmetrizes in float64, and reports exact generator
    reconstruction error ||U_joint A_joint U_joint^T - sum_i w_i U_i A_i U_i^T||_F.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch

from smp_core import enforce_precision_and_seed, float64_device, to_float64_safe
from starbody.cartridge import (
    StarbodyIntegrityError,
    VerifiedCartridge,
    compile_cartridge,
    verify_cartridge,
)
from starbody.controllers import ControllerSpec
from starbody.crypto import StarbodyPolicyError


@dataclass
class HolonomicCommutatorReport:
    """Telemetry & E_perp compliance audit emitted by `synthesize_holonomic_commutator()`."""

    mode: str
    theta_a: float
    theta_b: float
    effective_theta_a: float
    effective_theta_b: float
    alpha: float
    commutator_frobenius_norm: float
    holonomic_displacement_angle: float
    geodesic_angle_norm: float
    bch_residual_frobenius: float
    orthogonality_error: float
    determinant: float
    estimated_e_perp: float
    e_perp_budget: Optional[float]
    interference_cos: float
    clamped: bool
    rejected: bool
    effective_scale: float
    policy_violations: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "theta_a": float(self.theta_a),
            "theta_b": float(self.theta_b),
            "effective_theta_a": float(self.effective_theta_a),
            "effective_theta_b": float(self.effective_theta_b),
            "alpha": float(self.alpha),
            "commutator_frobenius_norm": float(self.commutator_frobenius_norm),
            "holonomic_displacement_angle": float(self.holonomic_displacement_angle),
            "geodesic_angle_norm": float(self.geodesic_angle_norm),
            "bch_residual_frobenius": float(self.bch_residual_frobenius),
            "orthogonality_error": float(self.orthogonality_error),
            "determinant": float(self.determinant),
            "estimated_e_perp": float(self.estimated_e_perp),
            "e_perp_budget": float(self.e_perp_budget) if self.e_perp_budget is not None else None,
            "interference_cos": float(self.interference_cos),
            "clamped": bool(self.clamped),
            "rejected": bool(self.rejected),
            "effective_scale": float(self.effective_scale),
            "policy_violations": list(self.policy_violations),
        }


def _resolve_optional_profile(profile: Optional[Any]) -> Optional[Any]:
    if profile is None:
        return None
    from starbody.domains.profiles import DomainProfile, get_domain_profile

    if isinstance(profile, DomainProfile):
        return profile
    if isinstance(profile, str):
        return get_domain_profile(profile)
    raise TypeError(f"Expected DomainProfile or domain_id string, got {type(profile).__name__}.")


def _validate_skew_generator(mat: torch.Tensor, name: str, tol: float = 1e-6) -> torch.Tensor:
    """Validates square skew-symmetric Lie algebra generator in float64."""
    if not isinstance(mat, torch.Tensor):
        mat = torch.as_tensor(mat)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1] or mat.shape[0] < 2:
        raise ValueError(f"{name} must be a square [k, k] matrix with k >= 2, got shape {tuple(mat.shape)}.")
    mat_64 = to_float64_safe(mat.detach(), float64_device(mat.device))
    if not bool(torch.isfinite(mat_64).all().item()):
        raise ValueError(f"{name} contains non-finite values.")
    mat_norm = float(torch.linalg.norm(mat_64, ord="fro").item())
    skew_err = float(torch.linalg.norm(mat_64 + mat_64.T, ord="fro").item())
    if skew_err > tol * max(1.0, mat_norm):
        raise ValueError(f"{name} must be skew-symmetric (||A + A^T||_F = {skew_err:.3e}).")
    return 0.5 * (mat_64 - mat_64.T)


def _cayley_so_k_log(r_mat: torch.Tensor) -> torch.Tensor:
    """Computes principal matrix logarithm of R in SO(k) via Hermitian Cayley spectral decomposition."""
    k = int(r_mat.shape[0])
    dev = r_mat.device
    ident = torch.eye(k, dtype=torch.float64, device=dev)
    if float(torch.linalg.norm(r_mat - ident, ord="fro").item()) <= 1e-12:
        return torch.zeros((k, k), dtype=torch.float64, device=dev)

    ipr = ident + r_mat
    cayley_skew = torch.linalg.solve(ipr.T, (r_mat - ident).T).T
    cayley_skew = 0.5 * (cayley_skew - cayley_skew.T)
    herm = (-1j * cayley_skew.to(torch.complex128))
    herm = 0.5 * (herm + herm.conj().T)
    mu, u_vecs = torch.linalg.eigh(herm)
    angles = 2.0 * torch.atan(mu)
    log_c = (u_vecs * (1j * angles).unsqueeze(0)) @ u_vecs.conj().T
    a_log = log_c.real.to(dtype=torch.float64)
    return 0.5 * (a_log - a_log.T)


def _so_k_matrix_log(r_mat: torch.Tensor) -> torch.Tensor:
    """
    Computes skew-symmetric A_hol in so(k) such that exp(A_hol) == R_hol in float64,
    handling degenerate eigenvalues at +1 and pi rotations safely.
    """
    k = int(r_mat.shape[0])
    dev = r_mat.device
    r_64 = to_float64_safe(r_mat.detach(), float64_device(dev))
    ident = torch.eye(k, dtype=torch.float64, device=dev)
    if float(torch.linalg.norm(r_64 - ident, ord="fro").item()) <= 1e-12:
        return torch.zeros((k, k), dtype=torch.float64, device=dev)

    min_sv = float(torch.linalg.svdvals(ident + r_64)[-1].item())
    if min_sv > 1e-4:
        a_log = _cayley_so_k_log(r_64)
    else:
        # Rotate away from eigenvalue -1 eigenspace using a commuting canonical 2-plane generator
        sym_r = 0.5 * (r_64 + r_64.T)
        evals_sym, evecs_sym = torch.linalg.eigh(sym_r)
        neg_cols = [i for i, v in enumerate(evals_sym.tolist()) if v < -0.999]
        j_minus = torch.zeros((k, k), dtype=torch.float64, device=dev)
        for p in range(0, len(neg_cols) - 1, 2):
            v0 = evecs_sym[:, neg_cols[p]]
            v1 = evecs_sym[:, neg_cols[p + 1]]
            j_minus = j_minus + (torch.outer(v1, v0) - torch.outer(v0, v1))
        shift_ang = 0.15
        r_shifted = torch.matrix_exp(-shift_ang * j_minus) @ r_64
        a_log = _cayley_so_k_log(r_shifted) + shift_ang * j_minus
        a_log = 0.5 * (a_log - a_log.T)

    recon_err = float(torch.linalg.norm(torch.matrix_exp(a_log) - r_64, ord="fro").item())
    if recon_err >= 1e-6:
        raise StarbodyIntegrityError(f"SO(k) matrix_log reconstruction error exceeded 1e-6 ({recon_err:.3e}).")
    return a_log


def synthesize_holonomic_commutator(
    generator_x: torch.Tensor,
    generator_y: torch.Tensor,
    theta_a: float,
    theta_b: float,
    *,
    mode: str = "exact_4stroke",
    alpha: float = 1.0,
    u_parallel_a: Optional[torch.Tensor] = None,
    u_parallel_b: Optional[torch.Tensor] = None,
    profile: Optional[Any] = None,
    domain_metadata: Optional[Mapping[str, Any]] = None,
    max_e_perp_budget: Optional[float] = None,
    transverse_coupling: float = 0.0,
    clamp_to_budget: bool = True,
    enforce_policy: bool = True,
) -> Tuple[torch.Tensor, HolonomicCommutatorReport]:
    """
    Synthesizes a second-order holonomic SO(k) commutator rotation from non-commuting
    skew-symmetric Lie algebra generators X, Y in so(k):
      - `exact_4stroke`: R_hol = exp(theta_a * X) @ exp(theta_b * Y) @ exp(-theta_a * X) @ exp(-theta_b * Y)
      - `bch_calibrated`: R_bch = exp(alpha * theta_a * theta_b * [X, Y])
    """
    mode_norm = str(mode).strip().lower()
    if mode_norm not in ("exact_4stroke", "bch_calibrated"):
        raise ValueError(f"Unsupported holonomic mode {mode!r}; expected 'exact_4stroke' or 'bch_calibrated'.")

    ta_req = float(theta_a)
    tb_req = float(theta_b)
    alpha_f = float(alpha)
    coupling_f = float(transverse_coupling)
    if not (math.isfinite(ta_req) and math.isfinite(tb_req) and math.isfinite(alpha_f) and math.isfinite(coupling_f)):
        raise ValueError("theta_a, theta_b, alpha, and transverse_coupling must be finite.")
    if coupling_f < 0.0:
        raise ValueError(f"transverse_coupling must be >= 0.0, got {coupling_f}.")

    prof = _resolve_optional_profile(profile)
    budget: Optional[float]
    if max_e_perp_budget is not None:
        budget = float(max_e_perp_budget)
        if not math.isfinite(budget) or budget <= 0.0:
            raise ValueError(f"max_e_perp_budget must be finite and > 0, got {budget}.")
        if prof is not None and budget > prof.max_e_perp_budget:
            if enforce_policy:
                raise StarbodyPolicyError(
                    f"Requested max_e_perp_budget={budget:.6f} exceeds profile '{prof.domain_id}' cap {prof.max_e_perp_budget:.6f}."
                )
    elif prof is not None:
        budget = float(prof.max_e_perp_budget)
    else:
        budget = None

    x_64 = _validate_skew_generator(generator_x, "generator_x")
    y_64 = _validate_skew_generator(generator_y, "generator_y")
    if x_64.shape != y_64.shape:
        raise ValueError(f"Generator shape mismatch: {tuple(x_64.shape)} vs {tuple(y_64.shape)}.")
    y_64 = y_64.to(device=x_64.device)
    k = int(x_64.shape[0])
    ident_k = torch.eye(k, dtype=torch.float64, device=x_64.device)

    z_comm = x_64 @ y_64 - y_64 @ x_64
    z_comm = 0.5 * (z_comm - z_comm.T)
    comm_norm = float(torch.linalg.norm(z_comm, ord="fro").item())

    interference_cos = 0.0
    sin_max = 0.0
    policy_violations: List[str] = []
    if u_parallel_a is not None and u_parallel_b is not None:
        ua_64 = to_float64_safe(u_parallel_a.detach(), x_64.device)
        ub_64 = to_float64_safe(u_parallel_b.detach(), x_64.device)
        if ua_64.ndim != 2 or ub_64.ndim != 2 or ua_64.shape[0] != ub_64.shape[0]:
            raise ValueError(
                f"Subspace bases u_parallel_a {tuple(ua_64.shape)} and u_parallel_b {tuple(ub_64.shape)} must share d_model."
            )
        qa, _ = torch.linalg.qr(ua_64, mode="reduced")
        qb, _ = torch.linalg.qr(ub_64, mode="reduced")
        sv_cross = torch.linalg.svdvals(qa.T @ qb)
        interference_cos = float(sv_cross[0].clamp(min=0.0, max=1.0).item()) if sv_cross.numel() > 0 else 0.0
        resid_proj = qb - qa @ (qa.T @ qb)
        sv_perp = torch.linalg.svdvals(resid_proj)
        sin_max = float(sv_perp[0].clamp(min=0.0, max=1.0).item()) if sv_perp.numel() > 0 else 0.0
        if prof is not None and interference_cos > prof.max_interference_cos:
            msg = (
                f"Cross-subspace interference_cos={interference_cos:.4f} exceeds '{prof.domain_id}' "
                f"policy cap {prof.max_interference_cos:.4f}."
            )
            policy_violations.append(msg)
            if enforce_policy:
                raise StarbodyPolicyError(msg)

    leak_coeff = max(sin_max * sin_max, coupling_f)

    def _eval(ta: float, tb: float) -> Dict[str, Any]:
        r_a = torch.matrix_exp(ta * x_64)
        r_b = torch.matrix_exp(tb * y_64)
        r_4stroke = r_a @ r_b @ r_a.T @ r_b.T
        r_bch_ref = torch.matrix_exp((ta * tb) * z_comm)
        r_bch_cal = torch.matrix_exp((alpha_f * ta * tb) * z_comm)
        r_out = r_4stroke if mode_norm == "exact_4stroke" else r_bch_cal

        bch_res = float(torch.linalg.norm(r_4stroke - r_bch_ref, ord="fro").item())
        ortho_err = float(torch.linalg.norm(r_out.T @ r_out - ident_k, ord="fro").item())
        det_val = float(torch.linalg.det(r_out).item())
        eigvals = torch.linalg.eigvals(r_out)
        angles = torch.angle(eigvals)
        disp_angle = float(torch.max(torch.abs(angles)).item()) if angles.numel() > 0 else 0.0
        geo_norm = float(torch.sqrt(0.5 * torch.sum(angles * angles)).item()) if angles.numel() > 0 else 0.0
        est_e_perp = ortho_err + leak_coeff * (geo_norm * geo_norm)
        return {
            "r_out": r_out,
            "bch_res": bch_res,
            "ortho_err": ortho_err,
            "det_val": det_val,
            "disp_angle": disp_angle,
            "geo_norm": geo_norm,
            "est_e_perp": est_e_perp,
        }

    scale = 1.0
    clamped = False
    rejected = False
    ev = _eval(ta_req, tb_req)

    if budget is not None and ev["est_e_perp"] > budget:
        if clamp_to_budget:
            clamped = True
            est_cur = max(ev["est_e_perp"], 1e-18)
            scale = min(1.0, 0.92 * ((budget / est_cur) ** 0.25))
            for _ in range(10):
                ev = _eval(scale * ta_req, scale * tb_req)
                if ev["est_e_perp"] <= budget:
                    break
                scale *= max(0.5, 0.90 * ((budget / max(ev["est_e_perp"], 1e-18)) ** 0.25))
            if ev["est_e_perp"] > budget:
                scale = 0.0
                ev = _eval(0.0, 0.0)
        else:
            rejected = True
            msg = f"Holonomic estimated_e_perp={ev['est_e_perp']:.6f} exceeds E_perp budget {budget:.6f}."
            policy_violations.append(msg)
            if enforce_policy:
                raise StarbodyPolicyError(msg)

    r_out = ev["r_out"]
    if ev["ortho_err"] >= 1e-6 or abs(ev["det_val"] - 1.0) >= 1e-6:
        raise StarbodyIntegrityError(
            f"Holonomic SO(k) orthogonality invariant failed: ortho_err={ev['ortho_err']:.3e}, det={ev['det_val']:.6f}."
        )

    report = HolonomicCommutatorReport(
        mode=mode_norm,
        theta_a=ta_req,
        theta_b=tb_req,
        effective_theta_a=scale * ta_req,
        effective_theta_b=scale * tb_req,
        alpha=alpha_f,
        commutator_frobenius_norm=comm_norm,
        holonomic_displacement_angle=ev["disp_angle"],
        geodesic_angle_norm=ev["geo_norm"],
        bch_residual_frobenius=ev["bch_res"],
        orthogonality_error=ev["ortho_err"],
        determinant=ev["det_val"],
        estimated_e_perp=ev["est_e_perp"],
        e_perp_budget=budget,
        interference_cos=interference_cos,
        clamped=clamped,
        rejected=rejected,
        effective_scale=scale,
        policy_violations=policy_violations,
    )
    return r_out, report


def compose_holonomic_cartridges(
    cartridge_a: Union[str, Path],
    cartridge_b: Union[str, Path],
    output_path: Union[str, Path],
    *,
    theta_a: float = 0.25,
    theta_b: float = 0.25,
    mode: str = "exact_4stroke",
    alpha: float = 1.0,
    public_keys: Any = None,
    signing_key: Any = None,
    signing_profile: Optional[str] = None,
    require_signatures: bool = False,
    profile: Optional[Any] = None,
    domain_metadata: Optional[Mapping[str, Any]] = None,
    max_e_perp_budget: Optional[float] = None,
    clamp_to_budget: bool = True,
    ledger_path: Optional[Union[str, Path]] = None,
    policy: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Lifts two verified `.starbody` cartridges into a shared orthonormal union subspace per
    common layer, synthesizes the holonomic SO(k) commutator rotation `[X_l, Y_l]`, and
    compiles a new `.starbody` v2.0.0 delta cartridge with full float64 compliance receipts.
    """
    enforce_precision_and_seed(20261117)
    if isinstance(public_keys, (list, tuple)):
        if len(public_keys) != 2:
            raise ValueError("public_keys sequence must have length 2 for compose_holonomic_cartridges.")
        pk_a, pk_b = public_keys[0], public_keys[1]
    else:
        pk_a = pk_b = public_keys

    ver_a = verify_cartridge(cartridge_a, public_key=pk_a, require_signature=require_signatures, policy=policy)
    ver_b = verify_cartridge(cartridge_b, public_key=pk_b, require_signature=require_signatures, policy=policy)
    ua_map, aa_map, ba_map = _extract_layer_maps(ver_a.tensors)
    ub_map, ab_map, bb_map = _extract_layer_maps(ver_b.tensors)

    common_layers = sorted(set(ua_map.keys()) & set(ub_map.keys()))
    if not common_layers:
        raise StarbodyIntegrityError("No overlapping layer indices between source cartridges for holonomic synthesis.")

    d_a = int(ver_a.manifest.get("d_model") or next(iter(ua_map.values())).shape[0])
    d_b = int(ver_b.manifest.get("d_model") or next(iter(ub_map.values())).shape[0])
    if d_a != d_b:
        raise StarbodyIntegrityError(f"d_model mismatch: {d_a} vs {d_b}.")
    hp_a = str(ver_a.manifest.get("hook_path") or "model.layers")
    hp_b = str(ver_b.manifest.get("hook_path") or "model.layers")
    if hp_a != hp_b:
        raise StarbodyIntegrityError(f"hook_path mismatch: '{hp_a}' vs '{hp_b}'.")

    prof = _resolve_optional_profile(profile)
    hol_tensors: Dict[str, torch.Tensor] = {}
    layer_reports: Dict[int, Dict[str, Any]] = {}
    effective_ranks: Dict[int, int] = {}

    for l_idx in common_layers:
        ua_64 = ua_map[l_idx].detach().cpu().to(torch.float64)
        ub_64 = ub_map[l_idx].detach().cpu().to(torch.float64)
        aa_64 = aa_map[l_idx].detach().cpu().to(torch.float64)
        ab_64 = ab_map[l_idx].detach().cpu().to(torch.float64)

        m_cat = torch.cat([ua_64, ub_64], dim=1)
        u_svd, s_svd, _ = torch.linalg.svd(m_cat, full_matrices=False)
        thresh = 1e-7 * max(float(s_svd[0].item()), 1e-12)
        keep_mask = s_svd > thresh
        if not bool(torch.any(keep_mask).item()):
            keep_mask[0] = True
        q_64, _ = torch.linalg.qr(u_svd[:, keep_mask], mode="reduced")
        k_eff = int(q_64.shape[1])

        c_a = q_64.T @ ua_64
        c_b = q_64.T @ ub_64
        x_l = 0.5 * ((c_a @ aa_64 @ c_a.T) - (c_a @ aa_64 @ c_a.T).T)
        y_l = 0.5 * ((c_b @ ab_64 @ c_b.T) - (c_b @ ab_64 @ c_b.T).T)

        r_hol, rep = synthesize_holonomic_commutator(
            x_l,
            y_l,
            theta_a,
            theta_b,
            mode=mode,
            alpha=alpha,
            u_parallel_a=ua_64,
            u_parallel_b=ub_64,
            profile=prof,
            max_e_perp_budget=max_e_perp_budget,
            clamp_to_budget=clamp_to_budget,
            enforce_policy=True,
        )
        if rep.mode == "bch_calibrated":
            z_l = 0.5 * ((x_l @ y_l - y_l @ x_l) - (x_l @ y_l - y_l @ x_l).T)
            a_hol = (rep.alpha * rep.effective_theta_a * rep.effective_theta_b) * z_l
            a_hol = 0.5 * (a_hol - a_hol.T)
        else:
            a_hol = _so_k_matrix_log(r_hol)

        hol_tensors[f"layer_{l_idx}.u_parallel"] = q_64.to(torch.float32).contiguous()
        hol_tensors[f"layer_{l_idx}.a_skew"] = a_hol.to(torch.float32).contiguous()
        if l_idx in ba_map or l_idx in bb_map:
            b_vecs = [m[l_idx].detach().cpu().to(torch.float64) for m in (ba_map, bb_map) if l_idx in m]
            hol_tensors[f"layer_{l_idx}.baseline_mean"] = torch.stack(b_vecs, dim=0).mean(dim=0).to(torch.float32).contiguous()

        effective_ranks[l_idx] = k_eff
        layer_reports[l_idx] = rep.to_dict()

    budget_val = float(
        max_e_perp_budget
        if max_e_perp_budget is not None
        else (prof.max_e_perp_budget if prof is not None else min(
            float((ver_a.manifest.get("guard_policy") or {}).get("max_e_perp_budget", 0.02)),
            float((ver_b.manifest.get("guard_policy") or {}).get("max_e_perp_budget", 0.02)),
        ))
    )
    manifest: Dict[str, Any] = {
        "format_version": "2.0.0",
        "model_name": str(ver_a.manifest.get("model_name", "holonomic-composed")),
        "hook_path": hp_a,
        "d_model": d_a,
        "layer_indices": common_layers,
        "rank_k": max(effective_ranks.values()),
        "intervention": "holonomic_commutator_so_k",
        "normalize_by_layers": False,
        "recommended_dose_s": 1.0,
        "s_cert_ceiling": 1.0,
        "s_min_serving_floor": 1e-4,
        "guard_policy": {
            "max_e_perp_budget": budget_val,
            "attenuation_factor": 0.5,
            "normalization": "baseline_energy",
            "min_dose_floor_ratio": 0.05,
        },
        "composed_from": sorted([ver_a.manifest_sha256, ver_b.manifest_sha256]),
    }
    if prof is not None:
        manifest["domain_profile"] = prof.domain_id
    if domain_metadata is not None:
        manifest["domain_metadata"] = dict(domain_metadata)
    receipt: Dict[str, Any] = {
        "protocol": "SMP v5.7 Holonomic SO(k) Commutator Cartridge",
        "holonomic_commutator": {
            "mode": str(mode),
            "theta_a": float(theta_a),
            "theta_b": float(theta_b),
            "alpha": float(alpha),
            "domain_profile": prof.domain_id if prof is not None else None,
            "layer_reports": {str(k): v for k, v in layer_reports.items()},
        },
    }

    from starbody.cartridge import public_key_from_signing_key

    out_file = compile_cartridge(
        output_path=output_path,
        manifest_dict=manifest,
        tensors_dict=hol_tensors,
        receipt_dict=receipt,
        signing_key=signing_key,
        ledger_path=ledger_path,
        signing_profile=signing_profile,
    )
    out_pk = public_key_from_signing_key(signing_key) if signing_key is not None else None
    verified_out = verify_cartridge(out_file, public_key=out_pk, require_signature=bool(signing_key is not None))
    return {
        "output_path": str(out_file),
        "verified": verified_out,
        "layer_indices": common_layers,
        "layer_reports": layer_reports,
    }


@dataclass
class ComposedCartridgeReport:
    """Audit report & verified archive handle returned by `compose_cartridges()`."""

    output_path: Path
    source_cartridges: List[Dict[str, Any]]
    d_model: int
    hook_path: str
    layer_indices: List[int]
    effective_rank_by_layer: Dict[int, int]
    max_interference_cos_by_layer: Dict[int, float]
    interference_matrix_by_layer: Dict[int, List[List[float]]]
    max_generator_recon_err: float
    verified: VerifiedCartridge
    bch_commutator_norm_by_layer: Dict[int, float] = field(default_factory=dict)


def _extract_layer_maps(
    tensors: Dict[str, torch.Tensor],
) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
    u_map: Dict[int, torch.Tensor] = {}
    a_map: Dict[int, torch.Tensor] = {}
    base_map: Dict[int, torch.Tensor] = {}
    for k, v in tensors.items():
        if k.startswith("layer_") and k.endswith(".u_parallel"):
            idx = int(k.split(".")[0].split("_")[1])
            u_map[idx] = v
        elif k.startswith("layer_") and k.endswith(".a_skew"):
            idx = int(k.split(".")[0].split("_")[1])
            a_map[idx] = v
        elif k.startswith("layer_") and k.endswith(".baseline_mean"):
            idx = int(k.split(".")[0].split("_")[1])
            base_map[idx] = v
    return u_map, a_map, base_map


def compose_cartridges(
    cartridge_paths: Sequence[Union[str, Path]],
    output_path: Union[str, Path],
    weights: Optional[Sequence[float]] = None,
    signing_key: Any = None,
    public_keys: Any = None,
    require_signatures: bool = False,
    max_interference_cos: float = 1.0,
    ledger_path: Optional[Union[str, Path]] = None,
    selective_gauge: bool = False,
    signing_profile: Optional[str] = None,
    policy: Optional[str] = None,
) -> ComposedCartridgeReport:
    """
    Verifies and orthogonalizes `cartridge_paths` into a joint `.starbody` cartridge
    at `output_path` with zero d_model x d_model allocations and full float64 audits.
    """
    enforce_precision_and_seed(20261117)
    if len(cartridge_paths) < 2:
        raise ValueError("compose_cartridges requires at least 2 source `.starbody` cartridges.")

    if weights is None:
        resolved_weights = [1.0] * len(cartridge_paths)
    else:
        if len(weights) != len(cartridge_paths):
            raise ValueError(f"weights length ({len(weights)}) must match cartridge_paths ({len(cartridge_paths)}).")
        resolved_weights = [float(w) for w in weights]
    for w in resolved_weights:
        if not math.isfinite(w) or abs(w) <= 1e-12:
            raise ValueError(f"Each composition weight must be finite and non-zero, got {w}.")

    pub_list: List[Any]
    if isinstance(public_keys, (list, tuple)):
        if len(public_keys) != len(cartridge_paths):
            raise ValueError("public_keys sequence length must match cartridge_paths.")
        pub_list = list(public_keys)
    else:
        pub_list = [public_keys] * len(cartridge_paths)

    verified_sources: List[VerifiedCartridge] = []
    source_meta: List[Dict[str, Any]] = []
    parsed_maps: List[Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor], Dict[int, torch.Tensor]]] = []

    ref_d_model: Optional[int] = None
    ref_hook_path: Optional[str] = None
    union_layers: set[int] = set()

    for idx, (cpath, pk) in enumerate(zip(cartridge_paths, pub_list)):
        ver = verify_cartridge(cpath, public_key=pk, require_signature=require_signatures, policy=policy)
        u_map, a_map, base_map = _extract_layer_maps(ver.tensors)
        if not u_map:
            raise StarbodyIntegrityError(f"Source cartridge '{cpath}' has no layer tangent bases.")
        d_mod = int(ver.manifest.get("d_model") or next(iter(u_map.values())).shape[0])
        h_path = str(ver.manifest.get("hook_path") or "model.layers")
        if ref_d_model is None:
            ref_d_model = d_mod
            ref_hook_path = h_path
        else:
            if d_mod != ref_d_model:
                raise StarbodyIntegrityError(
                    f"d_model mismatch during composition: source 0 has {ref_d_model}, source {idx} has {d_mod}"
                )
            if h_path != ref_hook_path:
                raise StarbodyIntegrityError(
                    f"hook_path mismatch during composition: source 0 uses '{ref_hook_path}', source {idx} uses '{h_path}'"
                )

        verified_sources.append(ver)
        parsed_maps.append((u_map, a_map, base_map))
        union_layers.update(u_map.keys())
        source_meta.append({
            "path": str(Path(cpath).name),
            "weight": resolved_weights[idx],
            "model_name": str(ver.manifest.get("model_name", "unknown")),
            "manifest_sha256": ver.manifest_sha256,
            "recommended_dose_s": float(ver.manifest.get("recommended_dose_s", 0.1)),
            "s_cert_ceiling": float(ver.manifest.get("s_cert_ceiling", 0.2828)),
            "s_min_serving_floor": float(ver.manifest.get("s_min_serving_floor", 1e-4)),
            "layer_indices": sorted(u_map.keys()),
        })

    assert ref_d_model is not None and ref_hook_path is not None
    sorted_layers = sorted(union_layers)
    n_src = len(verified_sources)

    composed_tensors: Dict[str, torch.Tensor] = {}
    effective_rank_by_layer: Dict[int, int] = {}
    max_interference_cos_by_layer: Dict[int, float] = {}
    interference_matrix_by_layer: Dict[int, List[List[float]]] = {}
    bch_commutator_norm_by_layer: Dict[int, float] = {}
    baseline_energy_by_layer: Dict[str, float] = {}
    baseline_rel_spread_by_layer: Dict[str, float] = {}
    sae_layers_present: List[int] = []
    sae_latent_indices_by_source: Dict[str, List[int]] = {}
    max_generator_recon_err = 0.0

    for l_idx in sorted_layers:
        active: List[Tuple[int, float, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]] = []
        for src_idx, (u_map, a_map, base_map) in enumerate(parsed_maps):
            if l_idx in u_map:
                u_64 = u_map[l_idx].detach().cpu().to(torch.float64)  # [d_model, k_i]
                a_64 = a_map[l_idx].detach().cpu().to(torch.float64)  # [k_i, k_i]
                b_64 = base_map[l_idx].detach().cpu().to(torch.float64) if l_idx in base_map else None
                active.append((src_idx, resolved_weights[src_idx], u_64, a_64, b_64))

        mat: List[List[float]] = [[1.0 if i == j else 0.0 for j in range(n_src)] for i in range(n_src)]
        layer_max_cos = 0.0
        for a_i in range(len(active)):
            s_i, _, u_i, _, _ = active[a_i]
            for a_j in range(a_i + 1, len(active)):
                s_j, _, u_j, _, _ = active[a_j]
                sv = torch.linalg.svdvals(u_i.T @ u_j)
                c_val = float(sv[0].clamp(min=0.0, max=1.0).item()) if sv.numel() > 0 else 0.0
                mat[s_i][s_j] = round(c_val, 6)
                mat[s_j][s_i] = round(c_val, 6)
                if c_val > layer_max_cos:
                    layer_max_cos = c_val

        if max_interference_cos < 1.0 and layer_max_cos > float(max_interference_cos):
            raise StarbodyIntegrityError(
                f"Subspace interference cosine {layer_max_cos:.5f} at layer {l_idx} "
                f"exceeds threshold {max_interference_cos:.5f}."
            )

        interference_matrix_by_layer[l_idx] = mat
        max_interference_cos_by_layer[l_idx] = round(layer_max_cos, 6)

        # Canonical source ordering ensures permutation-invariant QR bases & gauge stacks
        ordered_active = sorted(active, key=lambda entry: (verified_sources[entry[0]].manifest_sha256, entry[0]))
        m_cat = torch.cat([entry[2] for entry in ordered_active], dim=1)  # [d_model, sum_k]
        u_svd, s_svd, _ = torch.linalg.svd(m_cat, full_matrices=False)
        thresh = 1e-7 * max(float(s_svd[0].item()), 1e-12)
        keep_mask = s_svd > thresh
        if not bool(torch.any(keep_mask).item()):
            keep_mask[0] = True
        q_64, _ = torch.linalg.qr(u_svd[:, keep_mask], mode="reduced")  # [d_model, K_eff]
        k_eff = int(q_64.shape[1])

        a_joint_64 = torch.zeros((k_eff, k_eff), dtype=torch.float64)
        projected_gens_64: List[torch.Tensor] = []
        for _, w_i, u_i, a_i, _ in ordered_active:
            c_i = q_64.T @ u_i  # [K_eff, k_i]
            g_m = w_i * (c_i @ a_i @ c_i.T)
            g_m = 0.5 * (g_m - g_m.T)
            projected_gens_64.append(g_m)
            a_joint_64 = a_joint_64 + g_m
        a_joint_64 = 0.5 * (a_joint_64 - a_joint_64.T)

        layer_max_comm = 0.0
        for gi in range(len(projected_gens_64)):
            for gj in range(gi + 1, len(projected_gens_64)):
                comm = projected_gens_64[gi] @ projected_gens_64[gj] - projected_gens_64[gj] @ projected_gens_64[gi]
                cnorm = float(torch.linalg.norm(comm).item())
                if cnorm > layer_max_comm:
                    layer_max_comm = cnorm
        bch_commutator_norm_by_layer[l_idx] = round(layer_max_comm, 6)

        # Verify exact generator reconstruction inside joint span Q_all without d_model x d_model allocation
        q_all, _ = torch.linalg.qr(torch.cat([q_64, m_cat], dim=1), mode="reduced")  # [d_model, r]
        p_q = q_all.T @ q_64  # [r, K_eff]
        g_rec_r = p_q @ a_joint_64 @ p_q.T  # [r, r]
        g_ref_r = torch.zeros_like(g_rec_r)
        for _, w_i, u_i, a_i, _ in ordered_active:
            p_i = q_all.T @ u_i  # [r, k_i]
            g_ref_r = g_ref_r + w_i * (p_i @ a_i @ p_i.T)
        recon_err = float(torch.linalg.norm(g_rec_r - g_ref_r).item())
        if recon_err > max_generator_recon_err:
            max_generator_recon_err = recon_err

        ident_k = torch.eye(k_eff, dtype=torch.float64)
        ortho_err = float(torch.linalg.norm(q_64.T @ q_64 - ident_k).item())
        skew_err = float(torch.linalg.norm(a_joint_64 + a_joint_64.T).item())
        if ortho_err >= 1e-5:
            raise StarbodyIntegrityError(f"Composed U_parallel at layer {l_idx} failed QR check: {ortho_err}")
        if skew_err >= 1e-6:
            raise StarbodyIntegrityError(f"Composed A_skew at layer {l_idx} failed skew check: {skew_err}")

        composed_tensors[f"layer_{l_idx}.u_parallel"] = q_64.to(torch.float32).contiguous()
        composed_tensors[f"layer_{l_idx}.a_skew"] = a_joint_64.to(torch.float32).contiguous()
        effective_rank_by_layer[l_idx] = k_eff

        if selective_gauge:
            sens_list: List[torch.Tensor] = []
            thr_list: List[float] = []
            sh_list: List[float] = []
            ramp_list: List[float] = []

            sae_w_list: List[torch.Tensor] = []
            sae_b_list: List[torch.Tensor] = []
            sae_j_list: List[torch.Tensor] = []
            sae_fw_list: List[torch.Tensor] = []
            sae_idx_list: List[torch.Tensor] = []
            sae_bdec_list: List[torch.Tensor] = []
            all_have_sae = True

            for src_idx, _, u_i, _, _ in ordered_active:
                ver = verified_sources[src_idx]
                cond = ver.tensors.get(f"layer_{l_idx}.cond_vec")
                if cond is not None:
                    c32 = cond.detach().cpu().to(torch.float32).reshape(-1)
                else:
                    c32 = u_i[:, 0].detach().cpu().to(torch.float32).reshape(-1)
                c32 = c32 / torch.linalg.norm(c32).clamp(min=1e-12)
                sens_list.append(c32)

                c_spec = ver.manifest.get("controller_spec") or {}
                c_gate = c_spec.get("cast_gate") or {}
                thr_t = ver.tensors.get(f"layer_{l_idx}.sensor_threshold")
                thr_val = float(thr_t.reshape(-1)[0].item()) if thr_t is not None else float(c_gate.get("threshold", 0.15))
                sh_t = ver.tensors.get(f"layer_{l_idx}.sensor_sharpness")
                sh_val = float(sh_t.reshape(-1)[0].item()) if sh_t is not None else float(c_gate.get("sharpness", 20.0))
                ramp_t = ver.tensors.get(f"layer_{l_idx}.sensor_ramp")
                ramp_val = float(ramp_t.reshape(-1)[0].item()) if ramp_t is not None else float(c_gate.get("ramp", 0.05))
                thr_list.append(thr_val)
                sh_list.append(sh_val)
                ramp_list.append(max(1e-6, ramp_val))

                sw = ver.tensors.get(f"layer_{l_idx}.sae_w_enc")
                if sw is not None:
                    sb = ver.tensors.get(f"layer_{l_idx}.sae_b_enc")
                    sj = ver.tensors.get(f"layer_{l_idx}.sae_jumprelu_thr")
                    sbdec = ver.tensors.get(f"layer_{l_idx}.sae_b_dec")
                    sfw = ver.tensors.get(f"layer_{l_idx}.sae_feature_weights")
                    sidx = ver.tensors.get(f"layer_{l_idx}.sae_latent_indices")
                    r_m = int(sw.shape[1])
                    sae_w_list.append(sw.detach().cpu().to(torch.float32))
                    sae_b_list.append(sb.detach().cpu().to(torch.float32).reshape(-1) if sb is not None else torch.zeros(r_m, dtype=torch.float32))
                    sae_j_list.append(sj.detach().cpu().to(torch.float32).reshape(-1) if sj is not None else torch.zeros(r_m, dtype=torch.float32))
                    if sfw is not None:
                        fw_vec = sfw.detach().cpu().to(torch.float32).reshape(-1)
                    else:
                        fw_vec = torch.full((r_m,), 1.0 / max(1, r_m), dtype=torch.float32)
                    sae_fw_list.append(fw_vec)
                    if sidx is not None:
                        idx_vec = sidx.detach().cpu().to(torch.float32).reshape(-1)
                        sae_idx_list.append(idx_vec)
                        sae_latent_indices_by_source[f"src_{src_idx}_L{l_idx}"] = [int(round(v)) for v in idx_vec.tolist()]
                    if sbdec is not None:
                        sae_bdec_list.append(sbdec.detach().cpu().to(torch.float32).reshape(-1))
                else:
                    all_have_sae = False

            composed_tensors[f"layer_{l_idx}.gauge_generators"] = torch.stack(projected_gens_64, dim=0).to(torch.float32).contiguous()
            composed_tensors[f"layer_{l_idx}.gauge_sensors"] = torch.stack(sens_list, dim=0).to(torch.float32).contiguous()
            composed_tensors[f"layer_{l_idx}.gauge_thresholds"] = torch.tensor(thr_list, dtype=torch.float32).contiguous()
            composed_tensors[f"layer_{l_idx}.gauge_sharpness"] = torch.tensor(sh_list, dtype=torch.float32).contiguous()
            composed_tensors[f"layer_{l_idx}.gauge_ramps"] = torch.tensor(ramp_list, dtype=torch.float32).contiguous()

            if all_have_sae and len(sae_w_list) == len(ordered_active):
                total_r = sum(int(w.shape[1]) for w in sae_w_list)
                pol_w_mat = torch.zeros((len(sae_w_list), total_r), dtype=torch.float32)
                col_off = 0
                for p_i, fw in enumerate(sae_fw_list):
                    r_p = int(sae_w_list[p_i].shape[1])
                    pol_w_mat[p_i, col_off : col_off + r_p] = fw[:r_p]
                    col_off += r_p
                composed_tensors[f"layer_{l_idx}.sae_w_enc"] = torch.cat(sae_w_list, dim=1).contiguous()
                composed_tensors[f"layer_{l_idx}.sae_b_enc"] = torch.cat(sae_b_list, dim=0).contiguous()
                composed_tensors[f"layer_{l_idx}.sae_jumprelu_thr"] = torch.cat(sae_j_list, dim=0).contiguous()
                composed_tensors[f"layer_{l_idx}.sae_policy_weights"] = pol_w_mat.contiguous()
                if sae_bdec_list:
                    composed_tensors[f"layer_{l_idx}.sae_b_dec"] = sae_bdec_list[0].contiguous()
                if sae_idx_list:
                    composed_tensors[f"layer_{l_idx}.sae_latent_indices"] = torch.cat(sae_idx_list, dim=0).contiguous()
                sae_layers_present.append(l_idx)

        base_vecs = [entry[4] for entry in active if entry[4] is not None]
        if base_vecs:
            mean_b = torch.stack(base_vecs, dim=0).mean(dim=0).to(torch.float32).contiguous()
            composed_tensors[f"layer_{l_idx}.baseline_mean"] = mean_b

        # Preserve & orthogonalize Autopilot closed-loop tensors when present on sources
        ap_risks = [
            verified_sources[src_idx].tensors[f"layer_{l_idx}.autopilot_risk_vec"].detach().to(torch.float64)
            for src_idx, _, _, _, _ in active
            if f"layer_{l_idx}.autopilot_risk_vec" in verified_sources[src_idx].tensors
        ]
        if ap_risks:
            r_sum = sum(ap_risks)
            r_u = r_sum / torch.linalg.norm(r_sum).clamp(min=1e-12)
            composed_tensors[f"layer_{l_idx}.autopilot_risk_vec"] = r_u.to(torch.float32).contiguous()
        for src_idx, _, _, _, _ in active:
            if f"layer_{l_idx}.autopilot_benign_mean" in verified_sources[src_idx].tensors:
                composed_tensors[f"layer_{l_idx}.autopilot_benign_mean"] = (
                    verified_sources[src_idx].tensors[f"layer_{l_idx}.autopilot_benign_mean"].detach().cpu().to(torch.float32).contiguous()
                )
                break
        for src_idx, _, _, _, _ in active:
            cb_raw = verified_sources[src_idx].tensors.get(f"layer_{l_idx}.autopilot_canary_basis")
            cs_raw = verified_sources[src_idx].tensors.get(f"layer_{l_idx}.autopilot_canary_scale")
            if cb_raw is not None:
                cb64 = cb_raw.detach().to(device=q_64.device, dtype=torch.float64)
                cb_orth = cb64 - q_64 @ (q_64.T @ cb64)
                qc, rc = torch.linalg.qr(cb_orth, mode="reduced")
                diag_ok = torch.abs(torch.diagonal(rc)) > 1e-8
                cb_clean = qc[:, diag_ok] if bool(torch.any(diag_ok).item()) else qc[:, :1]
                composed_tensors[f"layer_{l_idx}.autopilot_canary_basis"] = cb_clean.cpu().to(torch.float32).contiguous()
                if cs_raw is not None:
                    composed_tensors[f"layer_{l_idx}.autopilot_canary_scale"] = cs_raw.detach().cpu().to(torch.float32).contiguous()
                break

        l_key = str(l_idx)
        src_energies: List[float] = []
        src_spreads: List[float] = []
        for src_idx, _, _, _, _ in active:
            gp = verified_sources[src_idx].manifest.get("guard_policy") or {}
            e_map = gp.get("baseline_energy_by_layer") or {}
            s_map = gp.get("baseline_rel_spread_by_layer") or {}
            if l_key in e_map:
                src_energies.append(float(e_map[l_key]))
            if l_key in s_map:
                src_spreads.append(float(s_map[l_key]))
        if src_energies:
            baseline_energy_by_layer[l_key] = round(sum(src_energies) / len(src_energies), 6)
        if src_spreads:
            baseline_rel_spread_by_layer[l_key] = round(max(src_spreads), 6)

    s_cert_ceiling = min(float(v.manifest.get("s_cert_ceiling", 0.2828)) for v in verified_sources)
    rec_dose = min(
        s_cert_ceiling,
        min(float(v.manifest.get("recommended_dose_s", 0.1)) for v in verified_sources),
    )
    s_min_floor = max(float(v.manifest.get("s_min_serving_floor", 1e-4)) for v in verified_sources)
    max_budget = min(
        float((v.manifest.get("guard_policy") or {}).get("max_e_perp_budget", 0.02)) for v in verified_sources
    )
    normalize_by_layers = any(bool(v.manifest.get("normalize_by_layers", False)) for v in verified_sources)
    src_models = [str(v.manifest.get("model_name", "model")) for v in verified_sources]
    model_name = src_models[0] if len(set(src_models)) == 1 else f"composed({len(verified_sources)})"

    manifest: Dict[str, Any] = {
        "format_version": "2.0.0",
        "model_name": model_name,
        "hook_path": ref_hook_path,
        "d_model": ref_d_model,
        "layer_indices": sorted_layers,
        "rank_k": max(effective_rank_by_layer.values()) if effective_rank_by_layer else 4,
        "intervention": "selective_gauge_so_k" if selective_gauge else "geodesic_so_k",
        "normalize_by_layers": normalize_by_layers,
        "recommended_dose_s": rec_dose,
        "s_cert_ceiling": s_cert_ceiling,
        "s_min_serving_floor": s_min_floor,
        "guard_policy": {
            "max_e_perp_budget": max_budget,
            "attenuation_factor": 0.5,
            "normalization": "baseline_energy",
            "spread_safety_multiplier": 2.5,
            "min_dose_floor_ratio": 0.05,
            "baseline_energy_by_layer": baseline_energy_by_layer,
            "baseline_rel_spread_by_layer": baseline_rel_spread_by_layer,
        },
        "composed_from": sorted(s["manifest_sha256"] for s in source_meta),
    }
    resolved_gate_mode = "sigmoid"
    sae_anchor_layer: Optional[int] = None
    if selective_gauge:
        src_modes = [
            str(((v.manifest.get("controller_spec") or {}).get("custom_params") or {}).get("gate_mode", "sigmoid")).lower().strip()
            for v in verified_sources
        ]
        if sae_layers_present:
            resolved_gate_mode = "sae_relu" if all(m == "sae_relu" for m in src_modes) else "sae_jumprelu"
            sae_anchor_layer = min(sae_layers_present)
        elif any(m == "hard_deadband" for m in src_modes):
            resolved_gate_mode = "hard_deadband"

        c_params: Dict[str, Any] = {"gate_mode": resolved_gate_mode}
        if any(
            not bool(((v.manifest.get("controller_spec") or {}).get("custom_params") or {}).get("record_gate_telemetry", True))
            for v in verified_sources
        ):
            c_params["record_gate_telemetry"] = False
        if any(
            bool(((v.manifest.get("controller_spec") or {}).get("custom_params") or {}).get("sync_free", False))
            for v in verified_sources
        ):
            c_params["sync_free"] = True
        for cp_key in (
            "cudagraph_decode",
            "autopilot",
            "phase_clamp",
            "autopilot_max_angle",
            "autopilot_risk_gain",
            "autopilot_risk_sharpness",
            "autopilot_risk_threshold",
            "autopilot_drift_brake_lambda",
            "autopilot_drift_brake_budget",
            "autopilot_lyapunov_lambda",
            "autopilot_lyapunov_budget",
            "autopilot_canary_rank",
        ):
            for v in verified_sources:
                src_cp = (v.manifest.get("controller_spec") or {}).get("custom_params") or {}
                if cp_key in src_cp:
                    c_params[cp_key] = src_cp[cp_key]
                    break
        if sae_anchor_layer is not None:
            c_params["sae_anchor_layer"] = int(sae_anchor_layer)
        manifest["controller_spec"] = ControllerSpec(
            operator="selective_gauge_so_k",
            normalize_by_layers=normalize_by_layers,
            custom_params=c_params,
        ).to_dict()
    protocol_lbl = "SMP v3.3 Composed Cartridge"
    if selective_gauge:
        protocol_lbl = (
            "SMP v3.9 SAE Selective Gauge Cartridge"
            if sae_layers_present
            else "SMP v3.8 Selective Gauge Composed Cartridge"
        )
    receipt: Dict[str, Any] = {
        "protocol": protocol_lbl,
        "composition": {
            "source_cartridges": source_meta,
            "selective_gauge": bool(selective_gauge),
            "gate_mode": resolved_gate_mode if selective_gauge else "static",
            "sae_anchor_layer": sae_anchor_layer,
            "sae_latent_indices_by_source": sae_latent_indices_by_source,
            "effective_rank_by_layer": {str(k): v for k, v in effective_rank_by_layer.items()},
            "max_interference_cos_by_layer": {str(k): v for k, v in max_interference_cos_by_layer.items()},
            "interference_matrix_by_layer": {str(k): v for k, v in interference_matrix_by_layer.items()},
            "bch_commutator_norm_by_layer": {str(k): v for k, v in bch_commutator_norm_by_layer.items()},
            "max_generator_recon_err": max_generator_recon_err,
        },
    }

    from starbody.cartridge import public_key_from_signing_key

    out_file = compile_cartridge(
        output_path=output_path,
        manifest_dict=manifest,
        tensors_dict=composed_tensors,
        receipt_dict=receipt,
        signing_key=signing_key,
        ledger_path=ledger_path,
        signing_profile=signing_profile,
    )
    out_public_key = public_key_from_signing_key(signing_key) if signing_key is not None else None
    verified_out = verify_cartridge(
        out_file,
        public_key=out_public_key,
        require_signature=bool(signing_key is not None),
    )

    return ComposedCartridgeReport(
        output_path=out_file,
        source_cartridges=source_meta,
        d_model=ref_d_model,
        hook_path=ref_hook_path,
        layer_indices=sorted_layers,
        effective_rank_by_layer=effective_rank_by_layer,
        max_interference_cos_by_layer=max_interference_cos_by_layer,
        interference_matrix_by_layer=interference_matrix_by_layer,
        max_generator_recon_err=max_generator_recon_err,
        verified=verified_out,
        bch_commutator_norm_by_layer=bch_commutator_norm_by_layer,
    )


compose = compose_cartridges
