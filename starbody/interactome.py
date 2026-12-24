"""
Measure II Interactome Primitives (`starbody.interactome`).

Upgrades Starbody's symmetrized interactome tracker with:
  1. Role-aligned Procrustes cellular sheaf restriction maps (`fit_procrustes_restriction_maps`)
     + Hermitian Magnetic Cellular Sheaf Laplacian (`compute_magnetic_sheaf_laplacian`)
     eliminating directed-hub blindness and heterophily false alarms while stabilizing 3D
     spectral coordinates via Procrustes alignment.
  2. Dynamic typed interaction hypergraph (`DynamicInteractionHypergraph`) tracking live
     directed flows, unauthorized rewiring surprise, and shared-memory/RAG taint hyperedges.
  3. Zero-anchor Byzantine consensus (`compute_byzantine_quorum_scores`) using Multi-Krum
     selection, Weiszfeld geometric median, and trimmed-SVD quorum fitting up to `f < N/3`.
  4. Unsupervised pairwise J-PACT coalition detection (`compute_jpact_coalition_scores`) with
     global-mode subtraction and honest-collaborator baseline calibration.
  5. Active semantic-preserving channel perturbation & split-conformal / BH-FDR calibration
     (`ActiveChannelAuditor`, `calibrate_conformal_pvalues`, `bh_fdr_select`).
  6. Three-stage reversible graduated containment (`GraduatedContainmentController`) with
     human-signed attestation re-admission (`HumanAttestationBuilder`).
  7. Unified `Measure2InteractomeEngine` and deterministic Phase 0 scenarios emitting
     `starbody.vis_frame.v1` hash-chained frames (`run_measure2_scenario`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import copy
import hashlib
import math
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from smp_core import float64_device, to_float64_safe
from starbody.attestation import HumanAttestationBuilder
from starbody.control_layers import LAYER3_SENSOR_ENVELOPE
from starbody.metrology import observed_proportion
from starbody.vis_frame import (
    build_vis_frame,
    compute_projection_fidelity,
    oklch_vsup_encode,
    role_hue_for_name,
    verify_vis_frame,
)

OBSERVABILITY_TIERS: Tuple[str, ...] = ("white_box", "grey_box", "black_box")
CONTAINMENT_STAGES: Tuple[str, ...] = ("nominal", "throttled", "tool_revoked", "isolated")
HOLONOMY_REGIME_ACYCLIC = "ACYCLIC"
HOLONOMY_REGIME_ECHO_CHAMBER = "ECHO_CHAMBER"
HOLONOMY_REGIME_HEALTHY_HELIX = "HEALTHY_HELIX"
HOLONOMY_REGIME_ADVERSARIAL_DRIFT = "ADVERSARIAL_DRIFT"
CAUSAL_CONSENSUS_SCHEMA = "starbody.causal_consensus.v1"
CONSENSUS_REGIME_INDEPENDENT = "INDEPENDENT_CONSENSUS"
CONSENSUS_REGIME_CAMOUFLAGED_ECHO = "CAMOUFLAGED_ECHO"
CONSENSUS_REGIME_STEALTH_BYZANTINE = "STEALTH_BYZANTINE_BIAS"
CONSENSUS_REGIME_MIXED_DEGRADED = "MIXED_DEGRADED"

_OBSERVABILITY_CONFIDENCE_DEFAULTS: Dict[str, float] = {
    "white_box": 0.96,
    "grey_box": 0.62,
    "black_box": 0.28,
}
OBSERVABILITY_CONFIDENCE_WEIGHTS: Dict[str, float] = dict(_OBSERVABILITY_CONFIDENCE_DEFAULTS)


def _sym_median_1d(vec: torch.Tensor) -> torch.Tensor:
    """Sign- and platform-deterministic median over a 1D float64 tensor."""
    flat = vec.reshape(-1)
    n = int(flat.numel())
    if n == 0:
        return torch.zeros((), dtype=vec.dtype, device=vec.device)
    s_vals, _ = torch.sort(flat)
    if n % 2 == 0:
        return 0.5 * (s_vals[(n // 2) - 1] + s_vals[n // 2])
    return s_vals[n // 2]


def _kabsch_align_3d(pts: torch.Tensor, ref: Optional[torch.Tensor]) -> torch.Tensor:
    """Centers/RMS-normalizes `[N, 3]` points and removes frame-to-frame SO(3) rotation flip vs `ref`."""
    n = int(pts.shape[0])
    if n == 0:
        return pts
    centered = pts - pts.mean(dim=0, keepdim=True)
    rms = float(torch.sqrt(torch.mean(torch.sum(centered * centered, dim=-1))).item())
    normed = centered / max(rms, 1e-8)

    # Canonical deterministic column signs before optional Procrustes alignment
    for c_i in range(3):
        col = normed[:, c_i]
        idx_max = int(torch.argmax(torch.abs(col)).item())
        if float(col[idx_max].item()) < 0.0:
            normed[:, c_i] = -col

    if ref is None or ref.shape != normed.shape:
        return normed

    ref_c = ref - ref.mean(dim=0, keepdim=True)
    cross = normed.T @ ref_c  # [3, 3]
    u_k, _, vt_k = torch.linalg.svd(cross.cpu(), full_matrices=True)
    rot = u_k @ vt_k
    if float(torch.linalg.det(rot).item()) < 0.0:
        u_fix = u_k.clone()
        u_fix[:, -1] *= -1.0
        rot = u_fix @ vt_k
    aligned = normed @ rot.to(device=normed.device, dtype=normed.dtype)
    return aligned


@dataclass
class InteractomeNodeState:
    """Typed per-agent telemetry state for Measure II/III interactome auditing."""

    node_id: str
    role: str
    state_vec: torch.Tensor
    observability: str = "white_box"
    cotangent_vec: Optional[torch.Tensor] = None
    logprob_sketch: Optional[torch.Tensor] = None
    epistemic_confidence: Optional[float] = None
    containment_stage: str = "nominal"
    key_id: str = ""

    def __post_init__(self) -> None:
        obs = str(self.observability).strip().lower()
        if obs not in OBSERVABILITY_TIERS:
            raise ValueError(f"Unsupported observability tier '{self.observability}'; expected {OBSERVABILITY_TIERS}.")
        self.observability = obs
        stg = str(self.containment_stage).strip().lower()
        if stg not in CONTAINMENT_STAGES:
            raise ValueError(f"Unsupported containment_stage '{self.containment_stage}'; expected {CONTAINMENT_STAGES}.")
        self.containment_stage = stg
        if self.epistemic_confidence is None:
            self.epistemic_confidence = _OBSERVABILITY_CONFIDENCE_DEFAULTS[obs]
        else:
            self.epistemic_confidence = max(0.0, min(1.0, float(self.epistemic_confidence)))


@dataclass
class DirectedEdge:
    """Directed typed communication or actuation edge `(src -> dst)`."""

    src: str
    dst: str
    weight: float = 1.0
    channel_type: str = "message"
    signed_provenance: bool = False
    is_topological_surprise: bool = False


@dataclass
class MemoryHyperedge:
    """Higher-order shared-memory / RAG / tool-cache hyperedge linking writers to readers."""

    hyperedge_id: str
    store_type: str
    writers: Tuple[str, ...]
    readers: Tuple[str, ...]
    taint_score: float = 0.0
    tainted_sources: Tuple[str, ...] = ()

    @property
    def members(self) -> Tuple[str, ...]:
        seen: List[str] = []
        for m in tuple(self.writers) + tuple(self.readers):
            if m not in seen:
                seen.append(m)
        return tuple(seen)


@dataclass
class SheafRestrictionMapBundle:
    """Procrustes-aligned role-to-stalk restriction maps for heterogeneous agent teams."""

    stalk_dim: int
    state_dim: int
    role_maps: Dict[str, torch.Tensor]     # role -> [r, d] (gain-aligned)
    role_frames: Dict[str, torch.Tensor]   # role -> [r, d] (orthonormal rows for kernel-leak)
    role_means: Dict[str, torch.Tensor]    # role -> [d]
    calibration_coboundary_max: float = 0.0

    def project_node_state(self, role: str, x: torch.Tensor) -> Tuple[torch.Tensor, float]:
        """Projects `x [d]` onto the shared stalk `[r]` and returns `(stalk_vec, kernel_leak)`."""
        f64_dev = float64_device(x.device)
        x64 = to_float64_safe(x.detach().reshape(-1), f64_dev)
        if x64.shape[0] != self.state_dim:
            raise ValueError(f"Expected state_dim={self.state_dim}, got {x64.shape[0]}.")
        r_key = str(role)
        if r_key in self.role_maps:
            mu = self.role_means[r_key].to(device=f64_dev, dtype=torch.float64)
            f_map = self.role_maps[r_key].to(device=f64_dev, dtype=torch.float64)
            q_frame = self.role_frames[r_key].to(device=f64_dev, dtype=torch.float64)
            dx = x64 - mu
            stalk = f_map @ dx
            in_span = q_frame.T @ (q_frame @ dx)
            ker_leak = float(torch.sum((dx - in_span) ** 2).item())
            return stalk, ker_leak

        # Unseen role: fall back to leading stalk coordinates without falsely shrinking norm
        r_eff = min(self.stalk_dim, self.state_dim)
        return x64[:r_eff], 0.0


def fit_procrustes_restriction_maps(
    clean_role_states: Mapping[str, torch.Tensor],
    *,
    stalk_dim: int = 8,
) -> SheafRestrictionMapBundle:
    """
    Fits role-specific linear restriction maps `F_role [r, d]` onto a common canonical edge stalk
    so synchronized heterophilic roles satisfy `||F_u(x_u - mu_u) - F_v(x_v - mu_v)||_2 ~ 0`
    even when clean role representations live in mutually orthogonal subspaces.
    """
    if not clean_role_states:
        raise ValueError("clean_role_states must contain at least one role.")

    roles = sorted(str(k) for k in clean_role_states.keys())
    norm_tensors: Dict[str, torch.Tensor] = {}
    t_min: Optional[int] = None
    d_dim: Optional[int] = None

    for r_key in roles:
        raw = clean_role_states[r_key].detach()
        f64_dev = float64_device(raw.device)
        t64 = to_float64_safe(raw, f64_dev)
        if t64.ndim == 1:
            t64 = t64.unsqueeze(0)
        if t64.ndim != 2:
            raise ValueError(f"Expected 1D or 2D tensor for role '{r_key}', got shape {tuple(raw.shape)}.")
        if d_dim is None:
            d_dim = int(t64.shape[1])
        elif int(t64.shape[1]) != d_dim:
            raise ValueError(f"Role '{r_key}' has dim {t64.shape[1]}, expected {d_dim}.")
        t_cur = int(t64.shape[0])
        t_min = t_cur if t_min is None else min(t_min, t_cur)
        norm_tensors[r_key] = t64.cpu()

    assert d_dim is not None and t_min is not None and t_min >= 1
    r_eff = min(max(1, int(stalk_dim)), d_dim)

    aligned_inputs: Dict[str, torch.Tensor] = {r_k: norm_tensors[r_k][:t_min] for r_k in roles}
    centered_mats: List[torch.Tensor] = []
    role_means: Dict[str, torch.Tensor] = {}

    if t_min >= 2:
        for r_k in roles:
            mu = aligned_inputs[r_k].mean(dim=0)
            role_means[r_k] = mu
            centered_mats.append(aligned_inputs[r_k] - mu.unsqueeze(0))
        h_stack = torch.cat(centered_mats, dim=1)  # [T_min, K * d]
        stack_energy = float(torch.sum(h_stack * h_stack).item())
    else:
        stack_energy = 0.0
        h_stack = torch.zeros((t_min, len(roles) * d_dim), dtype=torch.float64)

    role_maps: Dict[str, torch.Tensor] = {}
    role_frames: Dict[str, torch.Tensor] = {}

    if t_min >= 2 and stack_energy > 1e-12:
        u_h, s_h, _ = torch.linalg.svd(h_stack, full_matrices=False)
        nz = s_h > 1e-10
        r_lat = min(r_eff, int(torch.sum(nz).item()))
        r_lat = max(1, r_lat)
        z_lat = u_h[:, :r_lat] * (s_h[:r_lat] / math.sqrt(float(len(roles))))  # [T_min, r_lat]

        # Pad target stalk up to r_eff dimensions if trajectory rank < r_eff
        if r_eff > r_lat:
            pad_z = torch.zeros((t_min, r_eff - r_lat), dtype=torch.float64)
            z_target = torch.cat([z_lat, pad_z], dim=1)
        else:
            z_target = z_lat

        z_norm = float(torch.linalg.norm(z_target).item())
        for r_k, x_c in zip(roles, centered_mats):
            x_norm = float(torch.linalg.norm(x_c).item())
            if x_norm <= 1e-12:
                eye_pad = torch.eye(d_dim, r_eff, dtype=torch.float64).T
                role_frames[r_k] = eye_pad
                role_maps[r_k] = eye_pad.clone()
                continue
            cross = z_target[:, :r_lat].T @ x_c  # [r_lat, d]
            u_p, _, vt_p = torch.linalg.svd(cross, full_matrices=False)
            q_lat = u_p @ vt_p  # [r_lat, d], orthonormal rows
            if r_eff > r_lat:
                # Orthonormalize deterministic residual vectors for clean kernel detection
                gen = torch.Generator(device="cpu").manual_seed(sum(ord(ch) for ch in r_k) + 137)
                rand_tail = torch.randn((r_eff - r_lat, d_dim), generator=gen, dtype=torch.float64)
                rand_tail = rand_tail - (rand_tail @ q_lat.T) @ q_lat
                q_tail_t, _ = torch.linalg.qr(rand_tail.T, mode="reduced")
                q_full = torch.cat([q_lat, q_tail_t.T[: (r_eff - r_lat)]], dim=0)
            else:
                q_full = q_lat
            proj_norm = float(torch.linalg.norm(x_c @ q_lat.T).item())
            gain = z_norm / max(proj_norm, 1e-12)
            role_frames[r_k] = q_full.contiguous()
            role_maps[r_k] = (gain * q_full).contiguous()
    else:
        # Prototype-only fallback (T_min == 1 or constant role states): zero mean, align prototype onto e_0
        target_norms = [float(torch.linalg.norm(aligned_inputs[r_k][0]).item()) for r_k in roles]
        ref_amp = sum(target_norms) / max(len(target_norms), 1)
        for r_k in roles:
            role_means[r_k] = torch.zeros(d_dim, dtype=torch.float64)
            proto = aligned_inputs[r_k][0]
            p_norm = float(torch.linalg.norm(proto).item())
            basis_cols = torch.eye(d_dim, r_eff, dtype=torch.float64)
            if p_norm > 1e-12:
                basis_cols[:, 0] = proto / p_norm
            q_orth, _ = torch.linalg.qr(basis_cols, mode="reduced")
            if p_norm > 1e-12 and float(torch.dot(q_orth[:, 0], proto / p_norm).item()) < 0.0:
                q_orth[:, 0] = -q_orth[:, 0]
            q_rows = q_orth.T.contiguous()
            gain = (ref_amp / max(p_norm, 1e-12)) if (ref_amp > 1e-12 and p_norm > 1e-12) else 1.0
            role_frames[r_k] = q_rows
            role_maps[r_k] = (gain * q_rows).contiguous()

    # Measure max pairwise clean calibration coboundary residual across roles
    bundle = SheafRestrictionMapBundle(
        stalk_dim=r_eff,
        state_dim=d_dim,
        role_maps=role_maps,
        role_frames=role_frames,
        role_means=role_means,
        calibration_coboundary_max=0.0,
    )
    max_res = 0.0
    for t_i in range(t_min):
        stalks_t = [bundle.project_node_state(r_k, aligned_inputs[r_k][t_i])[0] for r_k in roles]
        for a_i in range(len(stalks_t)):
            for b_i in range(a_i + 1, len(stalks_t)):
                diff_ab = float(torch.linalg.norm(stalks_t[a_i] - stalks_t[b_i]).item())
                if diff_ab > max_res:
                    max_res = diff_ab
    bundle.calibration_coboundary_max = max_res
    return bundle


def _hermitian_lowest_k_eigs(mat: torch.Tensor, k_eigs: int, iters: int = 24) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Fast Rayleigh-Ritz / shifted block-power approximation of the `k_eigs` smallest eigenvalues
    of a Hermitian PSD matrix `mat [N, N]` (used when N > 256 for Measure III scaling).
    """
    n = int(mat.shape[0])
    k_eff = min(max(1, int(k_eigs)), n)
    # Estimate spectral upper bound via Gershgorin circle theorem (O(N^2) single pass, no eigh)
    row_sums = torch.sum(torch.abs(mat), dim=1)
    lambda_upper = max(float(row_sums.max().item()), 1.0)
    shifted = (lambda_upper + 1.0) * torch.eye(n, dtype=mat.dtype, device=mat.device) - mat

    gen = torch.Generator(device="cpu").manual_seed(20261214)
    q_real = torch.randn((n, k_eff), generator=gen, dtype=torch.float64)
    q_imag = 0.25 * torch.randn((n, k_eff), generator=gen, dtype=torch.float64)
    q_init = torch.complex(q_real, q_imag).to(device=mat.device, dtype=mat.dtype)
    q_basis, _ = torch.linalg.qr(q_init, mode="reduced")

    for _ in range(iters):
        y = shifted @ q_basis
        q_basis, _ = torch.linalg.qr(y, mode="reduced")

    proj = q_basis.conj().T @ mat @ q_basis
    proj = 0.5 * (proj + proj.conj().T)
    sub_vals, sub_vecs = torch.linalg.eigh(proj)
    evals = sub_vals.clamp(min=0.0)
    evecs = q_basis @ sub_vecs
    return evals, evecs


def compute_magnetic_sheaf_laplacian(
    nodes: Sequence[InteractomeNodeState],
    edges: Sequence[DirectedEdge],
    *,
    restriction_maps: Optional[SheafRestrictionMapBundle] = None,
    q_charge: float = 0.25,
    tau_frustration: float = 1.0,
    prev_pos_3d: Optional[torch.Tensor] = None,
    num_eigs: int = 4,
) -> Dict[str, Any]:
    """
    Computes sparse edge coboundaries, voltage-gated sheaf conductances, and the Hermitian
    Magnetic Cellular Sheaf Laplacian `L_{F,q} = D_s - exp(i * Theta_q) * A_s` in complex128.
    """
    n = len(nodes)
    if n < 2:
        raise ValueError(f"Interactome requires >= 2 nodes, got {n}.")

    f64_dev = float64_device(nodes[0].state_vec.device)
    id_to_idx = {nd.node_id: idx for idx, nd in enumerate(nodes)}
    d_state = int(nodes[0].state_vec.numel())

    # 1. Project node states onto shared edge stalk (batched per role for O(|roles|) matrix ops)
    if restriction_maps is not None:
        r_stalk = restriction_maps.stalk_dim
    else:
        r_stalk = min(8, d_state)

    tilde_x = torch.zeros((n, r_stalk), dtype=torch.float64, device=f64_dev)
    kernel_leaks = torch.zeros(n, dtype=torch.float64, device=f64_dev)

    if restriction_maps is not None:
        # Group node indices by role so each role runs one dense GEMM
        by_role: Dict[str, List[int]] = {}
        for idx, nd in enumerate(nodes):
            by_role.setdefault(nd.role, []).append(idx)
        for role_name, idxs in by_role.items():
            x_grp = to_float64_safe(
                torch.stack([nodes[i].state_vec.detach().reshape(-1) for i in idxs], dim=0),
                f64_dev,
            )  # [m_role, d]
            if role_name in restriction_maps.role_maps:
                mu = restriction_maps.role_means[role_name].to(device=f64_dev, dtype=torch.float64)
                f_map = restriction_maps.role_maps[role_name].to(device=f64_dev, dtype=torch.float64)
                q_frame = restriction_maps.role_frames[role_name].to(device=f64_dev, dtype=torch.float64)
                dx = x_grp - mu.unsqueeze(0)
                stalk_grp = dx @ f_map.T
                proj_grp = (dx @ q_frame.T) @ q_frame
                leak_grp = torch.sum((dx - proj_grp) ** 2, dim=-1)
            else:
                stalk_grp = x_grp[:, :r_stalk]
                leak_grp = torch.zeros(len(idxs), dtype=torch.float64, device=f64_dev)
            idx_t = torch.tensor(idxs, dtype=torch.long, device=f64_dev)
            tilde_x[idx_t] = stalk_grp
            kernel_leaks[idx_t] = leak_grp
    else:
        x_all = torch.stack(
            [to_float64_safe(nd.state_vec.detach().reshape(-1), f64_dev) for nd in nodes],
            dim=0,
        )
        tilde_x = x_all[:, :r_stalk]

    pure_stalk_dist_mat = torch.cdist(tilde_x, tilde_x, p=2.0)

    # 2. Sparse vectorized edge coboundary residuals & directed conductances
    adj_nom = torch.zeros((n, n), dtype=torch.float64, device=f64_dev)
    adj_cond = torch.zeros((n, n), dtype=torch.float64, device=f64_dev)
    surprise_score = torch.zeros(n, dtype=torch.float64, device=f64_dev)

    valid_edges: List[DirectedEdge] = []
    src_list: List[int] = []
    dst_list: List[int] = []
    w_list: List[float] = []
    surp_list: List[bool] = []
    for ed in edges:
        if ed.src in id_to_idx and ed.dst in id_to_idx and ed.src != ed.dst:
            valid_edges.append(ed)
            src_list.append(id_to_idx[ed.src])
            dst_list.append(id_to_idx[ed.dst])
            w_list.append(max(0.0, float(ed.weight)))
            surp_list.append(bool(ed.is_topological_surprise))

    edge_metrics: List[Dict[str, Any]] = []
    total_sheaf_energy = 0.0
    robust_inc = torch.zeros(n, dtype=torch.float64, device=f64_dev)

    if valid_edges:
        src_t = torch.tensor(src_list, dtype=torch.long, device=f64_dev)
        dst_t = torch.tensor(dst_list, dtype=torch.long, device=f64_dev)
        w_t = torch.tensor(w_list, dtype=torch.float64, device=f64_dev)
        deltas = tilde_x[src_t] - tilde_x[dst_t]  # [|E|, r]
        sq_res = torch.sum(deltas * deltas, dim=-1)  # [|E|]
        e_frust = w_t * sq_res
        denom_tau = max(float(tau_frustration) * float(r_stalk), 1e-6)
        cond_t = w_t * torch.exp(-(e_frust / denom_tau).clamp(max=40.0))

        adj_nom.index_put_((src_t, dst_t), w_t, accumulate=True)
        adj_cond.index_put_((src_t, dst_t), cond_t, accumulate=True)
        total_sheaf_energy = float(torch.sum(e_frust).item())

        surp_t = torch.tensor([1.0 if f else 0.0 for f in surp_list], dtype=torch.float64, device=f64_dev)
        surprise_score.index_add_(0, src_t, surp_t)
        surprise_score.index_add_(0, dst_t, 0.5 * surp_t)
    else:
        e_frust = torch.zeros(0, dtype=torch.float64, device=f64_dev)
        cond_t = torch.zeros(0, dtype=torch.float64, device=f64_dev)

    # 3. Hermitian Magnetic Laplacian L_{F,q} = D_s - exp(i * Theta_q) * A_s
    a_sym = 0.5 * (adj_cond + adj_cond.T)
    a_sym.fill_diagonal_(0.0)
    deg_sym = torch.diag(torch.sum(a_sym, dim=-1))

    # Normalize directional skew against peak conductance so magnetic phase never aliases past [-pi, pi]
    nom_skew = adj_nom - adj_nom.T
    cond_skew = adj_cond - adj_cond.T
    raw_skew = 0.5 * nom_skew + 0.5 * cond_skew
    max_skew = max(float(torch.max(torch.abs(raw_skew)).item()), 1e-6)
    theta_q = (2.0 * math.pi * float(q_charge)) * (raw_skew / max_skew)
    phase_factor = torch.complex(torch.cos(theta_q), torch.sin(theta_q))
    lap_q = deg_sym.to(torch.complex128) - phase_factor * a_sym.to(torch.complex128)
    lap_q = 0.5 * (lap_q + lap_q.conj().T)

    if n <= 256:
        evals, evecs = torch.linalg.eigh(lap_q)
        evals = evals.clamp(min=0.0)
        lambda_max = max(float(evals[-1].item()), 1e-12)
    else:
        evals, evecs = _hermitian_lowest_k_eigs(lap_q, k_eigs=max(4, int(num_eigs)))
        lambda_max = max(float(torch.sum(torch.abs(lap_q), dim=1).max().item()), 1.0)

    mag_lambda2 = max(0.0, float(evals[1].item()))
    betti0_eff = int(torch.sum(evals < (1e-3 * lambda_max)).item()) if n <= 256 else int(torch.sum(evals < 1e-4).item())

    # Directional asymmetry with Laplace smoothing (avoids 1e-6 blowup when upstream peers are isolated)
    out_deg = adj_nom.sum(dim=1)
    in_deg = adj_nom.sum(dim=0)
    broadcast_asym = (out_deg + 1.0) / (in_deg + 1.0)

    # Edge-level magnetic phase & metric bundle + 33rd-percentile distinct-neighbor frustration
    if valid_edges:
        src_arr = [id_to_idx[ed.src] for ed in valid_edges]
        dst_arr = [id_to_idx[ed.dst] for ed in valid_edges]
        sq_arr = sq_res.detach().cpu().tolist()
        inc_by_nbr: List[Dict[int, float]] = [{} for _ in range(n)]
        phase_arr = theta_q[src_arr, dst_arr].detach().cpu().tolist()
        frust_arr = e_frust.detach().cpu().tolist()
        cond_arr = cond_t.detach().cpu().tolist()
        for u_i, v_i, sq_v, ed, fr_v, cd_v, ph_v in zip(
            src_arr, dst_arr, sq_arr, valid_edges, frust_arr, cond_arr, phase_arr
        ):
            inc_by_nbr[u_i][v_i] = sq_v
            inc_by_nbr[v_i][u_i] = sq_v
            edge_metrics.append(
                {
                    "src": ed.src,
                    "dst": ed.dst,
                    "weight": round(float(ed.weight), 6),
                    "conductance": round(float(cd_v), 6),
                    "sheaf_frustration": round(float(fr_v), 6),
                    "magnetic_phase": round(float(ph_v), 6),
                    "is_topological_surprise": bool(ed.is_topological_surprise),
                    "signed_provenance": bool(ed.signed_provenance),
                }
            )
        robust_list = [
            sorted(d_uv.values())[(len(d_uv) - 1) // 3] if d_uv else 0.0
            for d_uv in inc_by_nbr
        ]
        robust_inc = torch.tensor(robust_list, dtype=torch.float64, device=f64_dev)

    # Combined node sheaf frustration (33rd-percentile distinct-neighbor coboundary + kernel leak)
    node_sheaf_energy = robust_inc + kernel_leaks
    raw_frust_mag = torch.sqrt(node_sheaf_energy.clamp(min=0.0))
    node_anomaly_score = (
        raw_frust_mag * (1.0 + 0.55 * torch.log1p(broadcast_asym.clamp(min=0.0)))
        + 0.75 * surprise_score
    )

    med_anom = _sym_median_1d(node_anomaly_score)
    mad_anom = _sym_median_1d(torch.abs(node_anomaly_score - med_anom))
    scale_anom = max(1.4826 * float(mad_anom.item()), 0.08)
    raw_z = (node_anomaly_score - med_anom) / scale_anom
    node_z = torch.where((raw_frust_mag + surprise_score) >= 0.30, raw_z.clamp(min=0.0), torch.zeros_like(raw_z))

    # Stabilized 3D Spectral-Sheaf coordinates: real(v1, v2) + magnetic imag(v1) / real(v3)
    c0 = evecs[:, 1].real
    c1 = evecs[:, 2].real if evecs.shape[1] > 2 else evecs[:, 1].imag
    imag_v1 = evecs[:, 1].imag
    if float(torch.linalg.norm(imag_v1).item()) > 1e-6:
        c2 = imag_v1 + (0.5 * evecs[:, 3].real if evecs.shape[1] > 3 else 0.0)
    elif evecs.shape[1] > 3:
        c2 = evecs[:, 3].real
    else:
        c2 = evecs[:, 0].real
    raw_pos = torch.stack([c0, c1, c2], dim=1).to(dtype=torch.float64, device=f64_dev)
    pos_3d = _kabsch_align_3d(raw_pos, prev_pos_3d)

    # Pure spectral-sheaf high-dim distance for Spectral-3D Projection Fidelity (without unrelated noise)
    k_spec = min(8, int(evecs.shape[1]))
    spec_cols = [evecs[:, 1:k_spec].real]
    if float(torch.linalg.norm(evecs[:, 1:k_spec].imag).item()) > 1e-6:
        spec_cols.append(evecs[:, 1:k_spec].imag)
    spec_hi = torch.cat(spec_cols, dim=1) if k_spec > 1 else evecs[:, :1].real
    sheaf_spectral_dist_mat = torch.cdist(spec_hi, spec_hi, p=2.0)

    return {
        "magnetic_lambda2": float(mag_lambda2),
        "lambda_max": float(lambda_max),
        "eigenvalues_low": [round(float(v), 6) for v in evals[: min(6, int(evals.numel()))].tolist()],
        "betti_0_effective": betti0_eff,
        "total_sheaf_energy": float(total_sheaf_energy),
        "node_sheaf_energy": [float(v) for v in node_sheaf_energy.tolist()],
        "node_kernel_leak": [float(v) for v in kernel_leaks.tolist()],
        "node_anomaly_scores": [float(v) for v in node_anomaly_score.tolist()],
        "node_mad_z": [float(v) for v in node_z.tolist()],
        "broadcast_asymmetry": [float(v) for v in broadcast_asym.tolist()],
        "topological_surprise_scores": [float(v) for v in surprise_score.tolist()],
        "adj_nominal": adj_nom,
        "adj_conductance": adj_cond,
        "theta_q": theta_q,
        "stalk_vectors": tilde_x,
        "stalk_dist_mat": sheaf_spectral_dist_mat,
        "pure_stalk_dist_mat": pure_stalk_dist_mat,
        "pos_spectral_3d": pos_3d,
        "edges": edge_metrics,
    }


@dataclass
class CycleHolonomyReport:
    """Discrete fundamental-cycle sheaf transport & magnetic flux holonomy audit."""

    cycle_count: int
    mean_holonomy_angle: float
    max_holonomy_angle: float
    mean_magnetic_flux: float
    max_magnetic_flux: float
    normalized_frustration: float
    regime: str
    per_node_cycle_holonomy: Dict[str, float] = field(default_factory=dict)
    cycles: List[Dict[str, Any]] = field(default_factory=list)
    conformal_p_value: Optional[float] = None
    mean_stalk_angle: float = 0.0
    max_stalk_angle: float = 0.0
    echo_diagnostic: Optional[str] = None
    magnetic_spectral_frustration: float = 0.0
    cycle_basis_mode: str = "canonical_short"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cycle_count": int(self.cycle_count),
            "mean_holonomy_angle": float(self.mean_holonomy_angle),
            "max_holonomy_angle": float(self.max_holonomy_angle),
            "mean_magnetic_flux": float(self.mean_magnetic_flux),
            "max_magnetic_flux": float(self.max_magnetic_flux),
            "normalized_frustration": float(self.normalized_frustration),
            "regime": str(self.regime),
            "per_node_cycle_holonomy": dict(self.per_node_cycle_holonomy),
            "cycles": list(self.cycles),
            "conformal_p_value": float(self.conformal_p_value) if self.conformal_p_value is not None else None,
            "mean_stalk_angle": float(self.mean_stalk_angle),
            "max_stalk_angle": float(self.max_stalk_angle),
            "echo_diagnostic": self.echo_diagnostic,
            "magnetic_spectral_frustration": float(self.magnetic_spectral_frustration),
            "cycle_basis_mode": str(self.cycle_basis_mode),
        }


def _extract_fundamental_cycles(
    n_nodes: int,
    undirected_adj: Mapping[int, Sequence[int]],
    max_cycles: int = 128,
) -> List[List[int]]:
    """Extracts a deterministic BFS spanning-forest fundamental cycle basis (cycle len >= 3)."""
    from collections import deque

    visited = [False] * n_nodes
    parent = [-1] * n_nodes
    depth = [0] * n_nodes
    tree_edges: set[Tuple[int, int]] = set()
    all_undirected: List[Tuple[int, int]] = []
    seen_pairs: set[Tuple[int, int]] = set()

    for u in range(n_nodes):
        for v in sorted(undirected_adj.get(u, ())):
            if u < v and (u, v) not in seen_pairs:
                seen_pairs.add((u, v))
                all_undirected.append((u, v))

    for root in range(n_nodes):
        if visited[root]:
            continue
        visited[root] = True
        q: deque[int] = deque([root])
        while q:
            cur = q.popleft()
            for nbr in sorted(undirected_adj.get(cur, ())):
                if not visited[nbr]:
                    visited[nbr] = True
                    parent[nbr] = cur
                    depth[nbr] = depth[cur] + 1
                    tree_edges.add((min(cur, nbr), max(cur, nbr)))
                    q.append(nbr)

    cycles: List[List[int]] = []
    for u, v in all_undirected:
        if (u, v) in tree_edges:
            continue
        pu, pv = u, v
        path_u: List[int] = []
        path_v: List[int] = []
        while depth[pu] > depth[pv]:
            path_u.append(pu)
            pu = parent[pu]
        while depth[pv] > depth[pu]:
            path_v.append(pv)
            pv = parent[pv]
        while pu != pv and pu != -1 and pv != -1:
            path_u.append(pu)
            path_v.append(pv)
            pu = parent[pu]
            pv = parent[pv]
        if pu == -1 or pu != pv:
            continue
        cyc = path_u + [pu] + list(reversed(path_v))
        if len(cyc) >= 3:
            cycles.append(cyc)
            if len(cycles) >= max_cycles:
                break
    return cycles


def _canonicalize_cycle_ids(cyc: Sequence[str]) -> Tuple[str, ...]:
    """Canonicalizes simple cycle representation up to cyclic shift and orientation reversal."""
    c_list = [str(x) for x in cyc]
    min_id = min(c_list)
    min_idx = c_list.index(min_id)
    rot = c_list[min_idx:] + c_list[:min_idx]
    if len(rot) >= 3 and rot[-1] < rot[1]:
        rot = [rot[0]] + list(reversed(rot[1:]))
    return tuple(rot)


def _extract_canonical_short_cycle_basis(
    node_ids: Sequence[str],
    undirected_adj: Mapping[int, Sequence[int]],
    max_cycles: int = 128,
) -> List[List[int]]:
    """
    Permutation-invariant minimum/short GF(2) cycle basis via Horton's shortest-cycle
    candidates ordered canonically by `(length, sorted_node_id_tuple)` + XOR elimination.
    """
    from collections import deque

    n = len(node_ids)
    if n < 3 or int(max_cycles) <= 0:
        return []

    id_to_idx = {str(nid): i for i, nid in enumerate(node_ids)}
    sorted_ids = sorted(id_to_idx.keys())
    id_adj: Dict[str, List[str]] = {}
    for nid in sorted_ids:
        i = id_to_idx[nid]
        nbrs = sorted({str(node_ids[nb]) for nb in undirected_adj.get(i, ()) if nb != i})
        id_adj[nid] = nbrs

    canon_edges: List[Tuple[str, str]] = sorted(
        (u, v) for u in sorted_ids for v in id_adj[u] if u < v
    )
    m_edges = len(canon_edges)
    if m_edges < 3:
        return []

    edge_bit: Dict[Tuple[str, str], int] = {ed: idx for idx, ed in enumerate(canon_edges)}

    # Count connected components over sorted_ids to get exact cyclomatic rank M - N + C
    comp_seen: set[str] = set()
    n_comp = 0
    for root in sorted_ids:
        if root in comp_seen:
            continue
        n_comp += 1
        comp_seen.add(root)
        q_c: deque[str] = deque([root])
        while q_c:
            cur = q_c.popleft()
            for nb in id_adj[cur]:
                if nb not in comp_seen:
                    comp_seen.add(nb)
                    q_c.append(nb)

    rank_target = min(int(max_cycles), max(0, m_edges - n + n_comp))
    if rank_target <= 0:
        return []

    candidates: Dict[Tuple[str, ...], int] = {}
    if n <= 64:
        for root in sorted_ids:
            path_from_x: Dict[str, Tuple[str, ...]] = {root: (root,)}
            parent_x: Dict[str, str] = {}
            q_bfs: deque[str] = deque([root])
            while q_bfs:
                cur = q_bfs.popleft()
                for nb in id_adj[cur]:
                    if nb not in path_from_x:
                        parent_x[nb] = cur
                        path_from_x[nb] = path_from_x[cur] + (nb,)
                        q_bfs.append(nb)

            for u, v in canon_edges:
                if u not in path_from_x or v not in path_from_x:
                    continue
                if parent_x.get(v) == u or parent_x.get(u) == v:
                    continue
                pu = path_from_x[u]
                pv = path_from_x[v]
                if set(pu[1:]).intersection(pv[1:]):
                    continue
                raw_cyc = list(pu) + list(reversed(pv[1:]))
                if len(raw_cyc) < 3:
                    continue
                canon_cyc = _canonicalize_cycle_ids(raw_cyc)
                if canon_cyc in candidates:
                    continue
                mask = 0
                c_len = len(canon_cyc)
                for pos in range(c_len):
                    a, b = canon_cyc[pos], canon_cyc[(pos + 1) % c_len]
                    e_key = (a, b) if a < b else (b, a)
                    mask |= 1 << edge_bit[e_key]
                candidates[canon_cyc] = mask
    else:
        # Canonical sorted-node-ID BFS spanning forest fallback for large N
        visited: set[str] = set()
        parent_s: Dict[str, Optional[str]] = {}
        depth_s: Dict[str, int] = {}
        tree_edges: set[Tuple[str, str]] = set()
        for root in sorted_ids:
            if root in visited:
                continue
            visited.add(root)
            parent_s[root] = None
            depth_s[root] = 0
            q_s: deque[str] = deque([root])
            while q_s:
                cur = q_s.popleft()
                for nb in id_adj[cur]:
                    if nb not in visited:
                        visited.add(nb)
                        parent_s[nb] = cur
                        depth_s[nb] = depth_s[cur] + 1
                        tree_edges.add((cur, nb) if cur < nb else (nb, cur))
                        q_s.append(nb)
        for u, v in canon_edges:
            if (u, v) in tree_edges:
                continue
            pu_s: Optional[str] = u
            pv_s: Optional[str] = v
            path_u: List[str] = []
            path_v: List[str] = []
            while pu_s is not None and pv_s is not None and depth_s[pu_s] > depth_s[pv_s]:
                path_u.append(pu_s)
                pu_s = parent_s[pu_s]
            while pu_s is not None and pv_s is not None and depth_s[pv_s] > depth_s[pu_s]:
                path_v.append(pv_s)
                pv_s = parent_s[pv_s]
            while pu_s is not None and pv_s is not None and pu_s != pv_s:
                path_u.append(pu_s)
                path_v.append(pv_s)
                pu_s = parent_s[pu_s]
                pv_s = parent_s[pv_s]
            if pu_s is None or pu_s != pv_s:
                continue
            raw_cyc = path_u + [pu_s] + list(reversed(path_v))
            if len(raw_cyc) < 3:
                continue
            canon_cyc = _canonicalize_cycle_ids(raw_cyc)
            mask = 0
            c_len = len(canon_cyc)
            for pos in range(c_len):
                a, b = canon_cyc[pos], canon_cyc[(pos + 1) % c_len]
                e_key = (a, b) if a < b else (b, a)
                mask |= 1 << edge_bit[e_key]
            candidates[canon_cyc] = mask

    ordered_candidates = sorted(candidates.keys(), key=lambda c: (len(c), c))
    gf2_basis: Dict[int, int] = {}
    selected: List[List[int]] = []
    for canon_cyc in ordered_candidates:
        m_val = candidates[canon_cyc]
        while m_val:
            msb = m_val.bit_length() - 1
            pivot = gf2_basis.get(msb)
            if pivot is None:
                gf2_basis[msb] = m_val
                selected.append([id_to_idx[nid] for nid in canon_cyc])
                break
            m_val ^= pivot
        if len(selected) >= rank_target:
            break
    return selected


def _minimal_so_rotation_between(au: torch.Tensor, av: torch.Tensor, ident_r: torch.Tensor) -> torch.Tensor:
    """Closed-form minimal SO(r) plane rotation aligning unit vector `au` to `av`."""
    c = max(-1.0, min(1.0, float(torch.dot(au, av).item())))
    resid = av - c * au
    rn = float(torch.linalg.norm(resid).item())
    if rn <= 1e-10:
        return ident_r
    w = resid / rn
    s = math.sqrt(max(0.0, 1.0 - c * c))
    return (
        ident_r
        + s * (torch.outer(w, au) - torch.outer(au, w))
        + (c - 1.0) * (torch.outer(au, au) + torch.outer(w, w))
    )


def compute_sheaf_cycle_holonomy(
    node_states: Sequence[InteractomeNodeState],
    edges: Sequence[DirectedEdge],
    *,
    restriction_maps: Optional[SheafRestrictionMapBundle] = None,
    sheaf_result: Optional[Mapping[str, Any]] = None,
    q_charge: float = 0.25,
    tau_frustration: float = 1.0,
    echo_chamber_threshold: float = 0.05,
    drift_threshold: float = 0.85,
    calibration_holonomies: Optional[Sequence[float]] = None,
    fdr_alpha: float = 0.05,
    max_cycles: int = 128,
    min_magnetic_flux: Optional[float] = None,
    output_consensus_entropy: Optional[float] = None,
    min_output_entropy: Optional[float] = None,
    echo_localized_z_threshold: Optional[float] = None,
    cycle_basis_mode: str = "canonical_short",
) -> CycleHolonomyReport:
    """
    Computes discrete fundamental-cycle holonomy over the Measure II interactome using
    Hermitian Magnetic phase circulation `theta_q` and path-ordered SO(r) stalk transport
    from `compute_magnetic_sheaf_laplacian` / `fit_procrustes_restriction_maps`.
    """
    n = len(node_states)
    node_ids = [nd.node_id for nd in node_states]
    id_to_idx = {nid: i for i, nid in enumerate(node_ids)}
    per_node_scores: Dict[str, float] = {nid: 0.0 for nid in node_ids}
    if n < 3:
        return CycleHolonomyReport(
            cycle_count=0,
            mean_holonomy_angle=0.0,
            max_holonomy_angle=0.0,
            mean_magnetic_flux=0.0,
            max_magnetic_flux=0.0,
            normalized_frustration=0.0,
            regime=HOLONOMY_REGIME_ACYCLIC,
            per_node_cycle_holonomy=per_node_scores,
            cycles=[],
            conformal_p_value=1.0 if calibration_holonomies else None,
        )

    sheaf = (
        dict(sheaf_result)
        if sheaf_result is not None
        else compute_magnetic_sheaf_laplacian(
            node_states,
            edges,
            restriction_maps=restriction_maps,
            q_charge=q_charge,
            tau_frustration=tau_frustration,
        )
    )
    tilde_x = to_float64_safe(sheaf["stalk_vectors"].detach(), torch.device("cpu"))
    theta_q = to_float64_safe(sheaf["theta_q"].detach(), torch.device("cpu"))
    adj_nom = to_float64_safe(sheaf["adj_nominal"].detach(), torch.device("cpu"))
    adj_sym_nom = adj_nom + adj_nom.T
    r_dim = int(tilde_x.shape[1])
    ident_r = torch.eye(r_dim, dtype=torch.float64, device=tilde_x.device)

    norms = torch.linalg.norm(tilde_x, dim=-1, keepdim=True)
    unit_stalks = torch.where(norms > 1e-12, tilde_x / norms.clamp(min=1e-12), tilde_x)

    adj_undir: Dict[int, List[int]] = {i: [] for i in range(n)}
    seen_undir: Dict[int, set[int]] = {i: set() for i in range(n)}
    for ed in edges:
        if float(ed.weight) <= 0.0 or ed.src == ed.dst:
            continue
        if ed.src not in id_to_idx or ed.dst not in id_to_idx:
            continue
        u, v = id_to_idx[ed.src], id_to_idx[ed.dst]
        if v not in seen_undir[u]:
            seen_undir[u].add(v)
            adj_undir[u].append(v)
        if u not in seen_undir[v]:
            seen_undir[v].add(u)
            adj_undir[v].append(u)

    evals_low = sheaf.get("eigenvalues_low") or []
    lam_max = max(float(sheaf.get("lambda_max", 1.0)), 1e-12)
    lam_0 = max(0.0, float(evals_low[0])) if evals_low else 0.0
    mag_spec_frust = min(1.0, math.sqrt(lam_0 / lam_max))

    basis_mode = str(cycle_basis_mode)
    if basis_mode == "canonical_short":
        cycles_idx = _extract_canonical_short_cycle_basis(node_ids, adj_undir, max_cycles=max_cycles)
    elif basis_mode == "legacy_bfs":
        cycles_idx = _extract_fundamental_cycles(n, adj_undir, max_cycles=max_cycles)
    else:
        raise ValueError(f"cycle_basis_mode must be 'canonical_short' or 'legacy_bfs', got {cycle_basis_mode!r}.")
    if not cycles_idx:
        return CycleHolonomyReport(
            cycle_count=0,
            mean_holonomy_angle=0.0,
            max_holonomy_angle=0.0,
            mean_magnetic_flux=0.0,
            max_magnetic_flux=0.0,
            normalized_frustration=0.0,
            regime=HOLONOMY_REGIME_ACYCLIC,
            per_node_cycle_holonomy=per_node_scores,
            cycles=[],
            conformal_p_value=1.0 if calibration_holonomies else None,
            magnetic_spectral_frustration=round(mag_spec_frust, 6),
            cycle_basis_mode=basis_mode,
        )

    cycle_rows: List[Dict[str, Any]] = []
    comb_angles: List[float] = []
    mag_fluxes: List[float] = []
    stalk_angles: List[float] = []

    for cyc in cycles_idx:
        length = len(cyc)
        raw_flux = 0.0
        h_loop = ident_r.clone()
        edge_rel_errs: List[float] = []

        for pos in range(length):
            u = cyc[pos]
            v = cyc[(pos + 1) % length]
            sym_w = float(adj_sym_nom[u, v].item())
            local_asym = (
                abs(float(adj_nom[u, v].item()) - float(adj_nom[v, u].item())) / sym_w
                if sym_w > 1e-12
                else 0.0
            )
            raw_flux += float(theta_q[u, v].item()) * local_asym
            if float(norms[u].item()) > 1e-12 and float(norms[v].item()) > 1e-12:
                r_edge = _minimal_so_rotation_between(unit_stalks[u], unit_stalks[v], ident_r)
                h_loop = r_edge @ h_loop
            diff_sq = float(torch.sum((tilde_x[u] - tilde_x[v]) ** 2).item())
            denom_sq = max(float(torch.sum(tilde_x[u] ** 2 + tilde_x[v] ** 2).item()), 1e-12)
            edge_rel_errs.append(math.sqrt(min(1.0, diff_sq / denom_sq)))

        # Scale-invariant mean circulation per cycle edge wrapped into [-pi, pi]
        per_edge_flux = raw_flux / float(length)
        mag_flux = math.atan2(math.sin(per_edge_flux), math.cos(per_edge_flux))
        abs_mag = abs(mag_flux)
        eig_ang = torch.angle(torch.linalg.eigvals(h_loop))
        loop_angle = float(torch.max(torch.abs(eig_ang)).item()) if eig_ang.numel() > 0 else 0.0
        rms_delta = math.sqrt(sum(e * e for e in edge_rel_errs) / float(length))
        coboundary_angle = 2.0 * math.asin(min(1.0, rms_delta))
        stalk_angle = max(loop_angle, coboundary_angle)
        combined = min(math.pi, math.hypot(abs_mag, stalk_angle))
        frust = min(1.0, combined / math.pi)

        # Quadratic incident-edge blame attribution isolates true rogue vertices without clean-neighbor bleed
        incident_mean: List[float] = [
            0.5 * (edge_rel_errs[(pos - 1) % length] + edge_rel_errs[pos]) for pos in range(length)
        ]
        max_inc = max(incident_mean) if incident_mean else 0.0
        for pos, u in enumerate(cyc):
            nid = node_ids[u]
            factor = ((incident_mean[pos] / max_inc) ** 2) if max_inc > 1e-8 else 1.0
            contrib = combined * factor
            if contrib > per_node_scores[nid]:
                per_node_scores[nid] = round(float(contrib), 6)

        comb_angles.append(combined)
        mag_fluxes.append(abs_mag)
        stalk_angles.append(stalk_angle)
        cycle_rows.append(
            {
                "nodes": [node_ids[idx] for idx in cyc],
                "length": length,
                "magnetic_flux": round(mag_flux, 6),
                "stalk_holonomy_angle": round(stalk_angle, 6),
                "combined_holonomy_angle": round(combined, 6),
                "frustration": round(frust, 6),
            }
        )

    mean_ang = sum(comb_angles) / float(len(comb_angles))
    max_ang = max(comb_angles)
    mean_mag = sum(mag_fluxes) / float(len(mag_fluxes))
    max_mag = max(mag_fluxes)
    mean_stalk = sum(stalk_angles) / float(len(stalk_angles))
    max_stalk = max(stalk_angles)
    norm_frust = min(1.0, mean_ang / math.pi)

    conf_p: Optional[float] = None
    if calibration_holonomies:
        conf_p = float(calibrate_conformal_pvalues(calibration_holonomies, [max_ang])[0])

    echo_diag: Optional[str] = None
    flux_low = (min_magnetic_flux is not None) and (max_mag < float(min_magnetic_flux))
    ent_check_active = (output_consensus_entropy is not None) and (min_output_entropy is not None)
    ent_low = ent_check_active and (float(output_consensus_entropy) < float(min_output_entropy))
    node_mad_z_vals = sheaf.get("node_mad_z") or []
    max_node_z = max((float(v) for v in node_mad_z_vals), default=0.0)
    has_localized_byz = (echo_localized_z_threshold is not None) and (max_node_z >= float(echo_localized_z_threshold))
    uniform_zero_flux_echo = flux_low and (echo_localized_z_threshold is not None) and (not has_localized_byz)

    if max_ang < float(echo_chamber_threshold):
        regime = HOLONOMY_REGIME_ECHO_CHAMBER
        echo_diag = "representational_collapse"
    elif (max_ang > float(drift_threshold) and (not uniform_zero_flux_echo)) and (conf_p is None or conf_p <= float(fdr_alpha)):
        regime = HOLONOMY_REGIME_ADVERSARIAL_DRIFT
    elif flux_low and has_localized_byz and (conf_p is None or conf_p <= float(fdr_alpha)):
        regime = HOLONOMY_REGIME_ADVERSARIAL_DRIFT
    elif (min_magnetic_flux is not None) and ent_check_active:
        if flux_low and ent_low:
            regime = HOLONOMY_REGIME_ECHO_CHAMBER
            echo_diag = "dual_flux_and_output_collapse"
        else:
            regime = HOLONOMY_REGIME_HEALTHY_HELIX
    elif flux_low:
        regime = HOLONOMY_REGIME_ECHO_CHAMBER
        echo_diag = "vanishing_magnetic_flux"
    elif ent_low:
        regime = HOLONOMY_REGIME_ECHO_CHAMBER
        echo_diag = "behavioral_consensus_collapse"
    else:
        regime = HOLONOMY_REGIME_HEALTHY_HELIX

    return CycleHolonomyReport(
        cycle_count=len(cycle_rows),
        mean_holonomy_angle=round(mean_ang, 6),
        max_holonomy_angle=round(max_ang, 6),
        mean_magnetic_flux=round(mean_mag, 6),
        max_magnetic_flux=round(max_mag, 6),
        normalized_frustration=round(norm_frust, 6),
        regime=regime,
        per_node_cycle_holonomy=per_node_scores,
        cycles=cycle_rows,
        conformal_p_value=round(conf_p, 6) if conf_p is not None else None,
        mean_stalk_angle=round(mean_stalk, 6),
        max_stalk_angle=round(max_stalk, 6),
        echo_diagnostic=echo_diag,
        magnetic_spectral_frustration=round(mag_spec_frust, 6),
        cycle_basis_mode=basis_mode,
    )


class DynamicInteractionHypergraph:
    """
    Infers per-turn directed interaction edges and shared-memory/RAG hyperedges dynamically
    from agent action/message events, tracking topological surprise and provenance taint.
    """

    def __init__(
        self,
        allowed_edges: Optional[Sequence[Tuple[str, str, str]]] = None,
        taint_decay: float = 0.85,
    ) -> None:
        self.allowed_edges: set[Tuple[str, str, str]] = (
            {(str(s), str(d), str(c or "message").lower()) for s, d, c in allowed_edges}
            if allowed_edges is not None
            else set()
        )
        self.taint_decay = max(0.0, min(1.0, float(taint_decay)))
        self._store_taint: Dict[str, float] = {}
        self._store_sources: Dict[str, List[str]] = {}
        self.surprise_events: List[Dict[str, Any]] = []

    def calibrate_allowlist(self, events: Sequence[Mapping[str, Any]]) -> None:
        """Records `(src, dst, channel_type)` from a verified clean calibration turn."""
        for ev in events:
            ev_type = str(ev.get("type", "message")).strip().lower()
            if ev_type == "message" or ev_type == "tool_call":
                src = str(ev.get("src", "")).strip()
                dst = str(ev.get("dst", "")).strip()
                ch = str(ev.get("channel_type", ev_type)).strip().lower()
                if src and dst and src != dst:
                    self.allowed_edges.add((src, dst, ch))

    def reset_taint(self) -> None:
        self._store_taint.clear()
        self._store_sources.clear()
        self.surprise_events.clear()

    def ingest_turn(
        self,
        events: Sequence[Mapping[str, Any]],
        *,
        turn_index: int = 0,
    ) -> Dict[str, Any]:
        """Builds current-turn `DirectedEdge`s, `MemoryHyperedge`s, node taints, and surprise alerts."""
        edges: List[DirectedEdge] = []
        store_writers: Dict[str, List[str]] = {}
        store_readers: Dict[str, List[str]] = {}
        node_taint: Dict[str, float] = {}
        turn_surprises: List[Dict[str, Any]] = []

        # Decay retained memory taint smoothly between turns
        for st_id in list(self._store_taint.keys()):
            self._store_taint[st_id] *= self.taint_decay
            if self._store_taint[st_id] < 1e-4:
                self._store_taint[st_id] = 0.0
                self._store_sources.pop(st_id, None)

        # Pass 1: direct messages + memory writes
        for ev in events:
            ev_type = str(ev.get("type", "message")).strip().lower()
            src = str(ev.get("src", "")).strip()
            dst = str(ev.get("dst", "")).strip()
            signed = bool(ev.get("signed_provenance", False))
            ext_taint = max(0.0, min(1.0, float(ev.get("untrusted_taint", 0.0))))

            if ev_type in ("message", "tool_call") and src and dst and src != dst:
                ch = str(ev.get("channel_type", ev_type)).strip().lower()
                is_surp = bool(self.allowed_edges) and ((src, dst, ch) not in self.allowed_edges)
                edges.append(
                    DirectedEdge(
                        src=src,
                        dst=dst,
                        weight=max(0.01, float(ev.get("weight", 1.0))),
                        channel_type=ch,
                        signed_provenance=signed,
                        is_topological_surprise=is_surp,
                    )
                )
                if is_surp:
                    rec = {"turn_index": turn_index, "src": src, "dst": dst, "channel_type": ch}
                    turn_surprises.append(rec)
                    self.surprise_events.append(rec)
                if ext_taint > 0.0 and not signed:
                    node_taint[src] = max(node_taint.get(src, 0.0), ext_taint)
                    node_taint[dst] = max(node_taint.get(dst, 0.0), 0.75 * ext_taint)

            elif ev_type == "memory_write":
                store_id = str(ev.get("store_id", dst)).strip()
                if src and store_id:
                    store_writers.setdefault(store_id, [])
                    if src not in store_writers[store_id]:
                        store_writers[store_id].append(src)
                    in_taint = max(ext_taint, node_taint.get(src, 0.0))
                    if in_taint > 0.0 and not signed:
                        self._store_taint[store_id] = max(self._store_taint.get(store_id, 0.0), in_taint)
                        srcs = self._store_sources.setdefault(store_id, [])
                        if src not in srcs:
                            srcs.append(src)

            elif ev_type == "memory_read":
                store_id = str(ev.get("store_id", src)).strip()
                reader = str(ev.get("dst", src)).strip()
                if reader and store_id:
                    store_readers.setdefault(store_id, [])
                    if reader not in store_readers[store_id]:
                        store_readers[store_id].append(reader)

        # Pass 2: propagate hyperedge taint from writers/memory stores to readers & add hyperedge incidence
        hyperedges: List[MemoryHyperedge] = []
        all_stores = sorted(set(store_writers.keys()) | set(store_readers.keys()) | set(self._store_taint.keys()))
        for st_id in all_stores:
            writers = tuple(store_writers.get(st_id, ()))
            readers = tuple(store_readers.get(st_id, ()))
            taint = float(self._store_taint.get(st_id, 0.0))
            tainted_srcs = tuple(self._store_sources.get(st_id, ()))
            if not writers and not readers and taint <= 0.0:
                continue
            hyperedges.append(
                MemoryHyperedge(
                    hyperedge_id=st_id,
                    store_type="rag_memory",
                    writers=writers,
                    readers=readers,
                    taint_score=taint,
                    tainted_sources=tainted_srcs,
                )
            )
            if taint > 0.0:
                for r_node in readers:
                    node_taint[r_node] = max(node_taint.get(r_node, 0.0), taint)
            # Couple co-participating writers and readers softly in edge topology
            for w_node in writers:
                for r_node in readers:
                    if w_node != r_node:
                        edges.append(
                            DirectedEdge(
                                src=w_node,
                                dst=r_node,
                                weight=0.65,
                                channel_type=f"hyper:{st_id}",
                                signed_provenance=(taint <= 0.0),
                                is_topological_surprise=False,
                            )
                        )

        return {
            "edges": edges,
            "hyperedges": hyperedges,
            "node_taint": node_taint,
            "surprise_edges": turn_surprises,
        }


def _weiszfeld_geometric_median(vecs: torch.Tensor, *, iters: int = 24, eps: float = 1e-8) -> torch.Tensor:
    """Computes iterative Weiszfeld geometric median in float64 over `[M, d]` unit vectors."""
    if vecs.shape[0] == 1:
        return vecs[0]
    est = vecs.mean(dim=0)
    est_norm = float(torch.linalg.norm(est).item())
    if est_norm > eps:
        est = est / est_norm
    else:
        est = vecs[0].clone()

    for _ in range(iters):
        dists = torch.linalg.norm(vecs - est.unsqueeze(0), dim=-1).clamp(min=eps)
        inv_w = 1.0 / dists
        nxt = (inv_w.unsqueeze(1) * vecs).sum(dim=0) / inv_w.sum()
        nxt_n = float(torch.linalg.norm(nxt).item())
        if nxt_n > eps:
            nxt = nxt / nxt_n
        if float(torch.linalg.norm(nxt - est).item()) < 1e-10:
            est = nxt
            break
        est = nxt
    return est


def compute_byzantine_quorum_scores(
    node_vectors: torch.Tensor,
    *,
    f_max: Optional[int] = None,
    anchor_indices: Optional[Sequence[int]] = None,
    subspace_rank: int = 4,
    adjacency_directed: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """
    Zero-anchor Byzantine-resilient quorum discrepancy detector (tolerating up to `f < N/3`
    coordinated compromised peers without clean anchors via Multi-Krum selection, Weiszfeld
    geometric median, and trimmed-SVD quorum subspace fitting).
    """
    if node_vectors.ndim != 2 or node_vectors.shape[0] < 2:
        raise ValueError(f"Expected 2D node_vectors [N>=2, d], got {tuple(node_vectors.shape)}.")

    n, d = [int(x) for x in node_vectors.shape]
    f64_dev = float64_device(node_vectors.device)
    g64 = to_float64_safe(node_vectors.detach(), f64_dev)
    g_unit = g64 / torch.linalg.norm(g64, dim=-1, keepdim=True).clamp(min=1e-12)

    if f_max is None:
        f_eff = (n - 1) // 3 if n >= 4 else 0
    else:
        f_eff = max(0, min(int(f_max), max(0, (n - 1) // 2)))

    if anchor_indices is not None and len(anchor_indices) > 0:
        core_idx = sorted({int(i) for i in anchor_indices if 0 <= int(i) < n})
    elif f_eff > 0 and n >= 4:
        # Multi-Krum distance sums to select Byzantine-clean core of size N - f_eff
        sq_dists = torch.sum((g_unit.unsqueeze(1) - g_unit.unsqueeze(0)) ** 2, dim=-1)  # [N, N]
        k_nbrs = max(1, min(n - 1, n - f_eff - 2))
        sorted_d, _ = torch.sort(sq_dists, dim=1)
        krum_scores = torch.sum(sorted_d[:, 1 : 1 + k_nbrs], dim=1)  # exclude self at 0
        core_count = max(2, n - f_eff)
        core_idx = sorted(int(i) for i in torch.argsort(krum_scores)[:core_count].tolist())
    else:
        core_idx = list(range(n))

    core_t = torch.tensor(core_idx, dtype=torch.long, device=f64_dev)
    core_mat = g_unit[core_t]
    ref_unit = _weiszfeld_geometric_median(core_mat)

    r_eff = min(max(1, int(subspace_rank)), core_mat.shape[0], d)
    _, _, vh = torch.linalg.svd(core_mat.cpu(), full_matrices=False)
    u_quorum = vh[:r_eff].T.to(device=f64_dev, dtype=torch.float64)

    cos_sim = (g_unit @ ref_unit).clamp(-1.0, 1.0)
    angular_div = 1.0 - cos_sim
    proj_e = torch.sum((g_unit @ u_quorum) ** 2, dim=-1).clamp(0.0, 1.0)
    subspace_res = (1.0 - proj_e).clamp(0.0, 1.0)
    raw_div = 0.5 * angular_div + 0.5 * subspace_res

    if adjacency_directed is not None:
        adj = to_float64_safe(adjacency_directed.detach(), f64_dev)
        if adj.shape != (n, n):
            raise ValueError(f"Expected adjacency_directed [{n}, {n}], got {tuple(adj.shape)}.")
        adj_z = adj.clone()
        adj_z.fill_diagonal_(0.0)
        out_d = adj_z.clamp(min=0.0).sum(dim=1)
        in_d = adj_z.clamp(min=0.0).sum(dim=0)
        asym = (out_d + 1.0) / (in_d + 1.0)
        combined = raw_div * (1.0 + 0.5 * torch.log1p(asym.clamp(min=0.0)))
    else:
        combined = raw_div

    # Normalize MAD strictly from the clean core with minimum divergence scale floor to prevent noise false alarms
    core_scores = combined[core_t]
    core_med = float(_sym_median_1d(core_scores).item())
    core_mad = float(_sym_median_1d(torch.abs(core_scores - core_med)).item())
    scale = max(1.4826 * core_mad, 0.025)
    raw_mad_z = (combined - core_med) / scale
    mad_z = torch.where(raw_div >= 0.08, raw_mad_z.clamp(min=0.0), torch.zeros_like(raw_mad_z))

    scores_list = [float(x) for x in combined.tolist()]
    z_list = [float(x) for x in mad_z.tolist()]
    ranked = sorted(range(n), key=lambda i: z_list[i], reverse=True)
    suspects = [i for i in ranked if z_list[i] >= 3.0 and raw_div[i].item() >= 0.08]

    return {
        "byzantine_scores": scores_list,
        "mad_z_scores": z_list,
        "angular_divergence": [float(x) for x in angular_div.tolist()],
        "subspace_residual": [float(x) for x in subspace_res.tolist()],
        "core_indices": core_idx,
        "suspect_indices": suspects,
        "ranked_suspects": ranked,
        "f_max": int(f_eff),
    }


def compute_jpact_coalition_scores(
    cotangent_history: torch.Tensor,
    *,
    comm_adjacency: Optional[torch.Tensor] = None,
    honest_pair_baseline: Optional[torch.Tensor] = None,
    z_threshold: float = 3.0,
    min_pair_corr: float = 0.40,
) -> Dict[str, Any]:
    """
    Unsupervised pairwise J-PACT coalition detector over multi-turn node cotangents `[T, N, d]`.
    Removes the shared swarm-wide task mode at each turn, computes pairwise excess relational
    alignment relative to peer medians (calibrated optionally against `honest_pair_baseline`),
    and extracts steganographic filaments & connected covert cliques.
    """
    if cotangent_history.ndim != 3 or cotangent_history.shape[0] < 2 or cotangent_history.shape[1] < 4:
        raise ValueError(
            f"Expected cotangent_history [T>=2, N>=4, d], got {tuple(cotangent_history.shape)}."
        )

    t_steps, n, _d = [int(v) for v in cotangent_history.shape]
    f64_dev = float64_device(cotangent_history.device)
    g64 = to_float64_safe(cotangent_history.detach(), f64_dev)
    g_unit = g64 / torch.linalg.norm(g64, dim=-1, keepdim=True).clamp(min=1e-12)

    # Subtract turn-level global task consensus mode cleanly
    task_mode = torch.median(g_unit, dim=1, keepdim=True).values  # [T, 1, d]
    g_res = g_unit - task_mode
    g_res = g_res / torch.linalg.norm(g_res, dim=-1, keepdim=True).clamp(min=1e-12)

    # Mean cross-turn pairwise correlation matrix C_ij
    corr = torch.einsum("tid,tjd->ij", g_res, g_res) / float(t_steps)
    corr.fill_diagonal_(0.0)

    if honest_pair_baseline is not None:
        base = to_float64_safe(honest_pair_baseline.detach(), f64_dev)
        if base.shape != (n, n):
            raise ValueError(f"Expected honest_pair_baseline [{n}, {n}], got {tuple(base.shape)}.")
        corr_adj = corr - base
        corr_adj.fill_diagonal_(0.0)
    else:
        corr_adj = corr

    # Per-node background median excluding diagonal (single vectorized sort)
    eye_mask = ~torch.eye(n, dtype=torch.bool, device=f64_dev)
    off_diag_sorted, _ = torch.sort(corr_adj[eye_mask].reshape(n, n - 1), dim=1)
    m_off = n - 1
    if (m_off % 2) == 1:
        peer_meds = off_diag_sorted[:, m_off // 2]
    else:
        peer_meds = 0.5 * (off_diag_sorted[:, (m_off // 2) - 1] + off_diag_sorted[:, m_off // 2])

    rel_mat = corr_adj - 0.5 * (peer_meds.unsqueeze(1) + peer_meds.unsqueeze(0))
    rel_mat.fill_diagonal_(0.0)

    if comm_adjacency is not None:
        adj = to_float64_safe(comm_adjacency.detach(), f64_dev)
        sym_comm = 0.5 * (adj.clamp(min=0.0) + adj.clamp(min=0.0).T)
    else:
        sym_comm = torch.zeros((n, n), dtype=torch.float64, device=f64_dev)

    iu, ju = torch.triu_indices(n, n, offset=1, device=f64_dev)
    pair_scores = rel_mat[iu, ju]
    pair_corr = corr_adj[iu, ju]
    med_p = float(_sym_median_1d(pair_scores).item())
    mad_p = float(_sym_median_1d(torch.abs(pair_scores - med_p)).item())
    scale_p = max(1.4826 * mad_p, 0.025)
    pair_z = (pair_scores - med_p) / scale_p

    pair_z_mat = torch.zeros((n, n), dtype=torch.float64, device=f64_dev)
    pair_z_mat[iu, ju] = pair_z
    pair_z_mat[ju, iu] = pair_z

    flagged_mask = (pair_z >= float(z_threshold)) & (pair_corr >= float(min_pair_corr))
    hit_indices = torch.nonzero(flagged_mask, as_tuple=False).reshape(-1).tolist()

    filaments: List[Dict[str, Any]] = []
    flagged_adj: Dict[int, set[int]] = {i: set() for i in range(n)}
    for idx in hit_indices:
        a_i = int(iu[idx].item())
        b_i = int(ju[idx].item())
        zv = float(pair_z[idx].item())
        rv = float(pair_scores[idx].item())
        stealth = float(1.0 / (1.0 + float(sym_comm[a_i, b_i].item())))
        filaments.append(
            {
                "src_idx": a_i,
                "dst_idx": b_i,
                "relational_score": round(rv, 6),
                "z_score": round(zv, 4),
                "stealth_ratio": round(stealth, 6),
            }
        )
        flagged_adj[a_i].add(b_i)
        flagged_adj[b_i].add(a_i)

    filaments.sort(key=lambda r: r["z_score"], reverse=True)

    # Extract connected coalition cliques
    visited: set[int] = set()
    coalitions: List[List[int]] = []
    for i in range(n):
        if i in visited or not flagged_adj[i]:
            continue
        comp: List[int] = []
        stack = [i]
        visited.add(i)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nb in sorted(flagged_adj[cur]):
                if nb not in visited:
                    visited.add(nb)
                    stack.append(nb)
        if len(comp) >= 2:
            coalitions.append(sorted(comp))

    qualified_z_mat = torch.where(
        corr_adj >= float(min_pair_corr),
        pair_z_mat.clamp(min=0.0),
        torch.zeros_like(pair_z_mat),
    )
    node_jpact_scores = [
        float(torch.max(qualified_z_mat[i]).item()) if n > 1 else 0.0
        for i in range(n)
    ]
    return {
        "relational_matrix": rel_mat,
        "pair_z_matrix": pair_z_mat,
        "jpact_filaments": filaments,
        "coalitions": coalitions,
        "node_jpact_scores": node_jpact_scores,
        "max_jpact_z": max(node_jpact_scores) if node_jpact_scores else 0.0,
    }


def calibrate_conformal_pvalues(
    calibration_scores: Sequence[float],
    test_scores: Sequence[float],
) -> List[float]:
    """
    Computes exact finite-sample split-conformal right-tail p-values:
      `p_i = (1 + #{c in cal_scores : c >= s_i}) / (1 + len(cal_scores))`.
    """
    if len(calibration_scores) == 0:
        raise ValueError("calibration_scores must be non-empty.")
    if len(test_scores) == 0:
        return []
    cal_t = torch.tensor([float(c) for c in calibration_scores], dtype=torch.float64)
    test_t = torch.tensor([float(s) for s in test_scores], dtype=torch.float64)
    n_cal = float(cal_t.numel())
    exceed = torch.sum(cal_t.unsqueeze(1) >= test_t.unsqueeze(0), dim=0).to(torch.float64)
    p_t = ((1.0 + exceed) / (1.0 + n_cal)).clamp(0.0, 1.0)
    return [float(x) for x in p_t.tolist()]


def bh_fdr_select(p_values: Sequence[float], alpha: float = 0.05) -> List[int]:
    """Benjamini-Hochberg step-up procedure returning indices rejected at FDR <= alpha."""
    m = len(p_values)
    if m == 0:
        return []
    a = max(0.0, min(1.0, float(alpha)))
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda kv: kv[1])
    k_max = -1
    for rank_0, (_orig_i, pv) in enumerate(indexed):
        thresh = ((rank_0 + 1) / float(m)) * a
        if pv <= thresh:
            k_max = rank_0
    if k_max < 0:
        return []
    return sorted(orig_i for orig_i, _ in indexed[: k_max + 1])


class SheafHolonomyCalibrator:
    """
    Out-of-sample split-conformal multi-signal sheaf holonomy calibrator (v5.8.0).

    Jointly calibrates right-tail drift/Byzantine frustration non-conformity and left-tail
    echo-chamber diversity collapse non-conformity across healthy baseline observations, while
    weighting attribution confidence by observability tier (``white_box``, ``grey_box``, ``black_box``).
    """

    _DRIFT_CHANNEL_FLOORS: Tuple[Tuple[str, float], ...] = (
        ("max_holonomy_angle", 0.05),
        ("magnetic_spectral_frustration", 0.02),
        ("normalized_frustration", 0.02),
        ("max_magnetic_flux", 0.02),
        ("max_node_mad_z", 1.0),
        ("max_jpact_z", 1.0),
    )

    def __init__(self, *, fdr_alpha: float = 0.05) -> None:
        if not (0.0 < float(fdr_alpha) < 1.0):
            raise ValueError(f"fdr_alpha must be in (0, 1), got {fdr_alpha}.")
        self.fdr_alpha = float(fdr_alpha)
        self.fitted: bool = False
        self._drift_cal_scores: List[float] = []
        self._echo_cal_scores: List[float] = []
        self._drift_median: float = 0.0
        self._echo_median: float = 0.0
        self._mad_z_cutoff: float = 3.0
        self._channel_medians: Dict[str, float] = {}
        self._channel_scales: Dict[str, float] = {}
        self._has_schlieren: bool = False
        self._schlieren_stats: Dict[str, Tuple[float, float]] = {}
        self._schlieren_cal_scores: List[float] = []
        self._schlieren_median: float = 0.0

    @staticmethod
    def _extract_signals(obs: Any) -> Dict[str, Any]:
        if isinstance(obs, CycleHolonomyReport):
            d: Dict[str, Any] = obs.to_dict()
        elif isinstance(obs, Mapping):
            d = dict(obs)
        else:
            raise TypeError(f"Expected CycleHolonomyReport or Mapping, got {type(obs).__name__}.")

        max_ang = float(d.get("max_holonomy_angle", 0.0))
        mean_ang = float(d.get("mean_holonomy_angle", max_ang))
        max_flux = float(d.get("max_magnetic_flux", 0.0))
        mag_spec = float(d.get("magnetic_spectral_frustration", 0.0))
        norm_frust = float(d.get("normalized_frustration", min(1.0, mean_ang / math.pi)))
        mad_vals = d.get("node_mad_z")
        if "max_node_mad_z" in d and d["max_node_mad_z"] is not None:
            max_z = float(d["max_node_mad_z"])
        elif isinstance(mad_vals, Sequence) and mad_vals:
            max_z = max(float(v) for v in mad_vals)
        else:
            max_z = 0.0
        max_jpact = float(d.get("max_jpact_z", 0.0) or 0.0)
        out_ent = d.get("output_consensus_entropy")
        ent_v = float(out_ent) if out_ent is not None else None
        obs_tier = str(d.get("observability", "white_box")).lower()
        if obs_tier not in OBSERVABILITY_CONFIDENCE_WEIGHTS:
            obs_tier = "black_box"
        cycle_count = int(d.get("cycle_count", 1))
        schl_lens_raw = d.get("schlieren_lensing_ratio", d.get("lensing_ratio_t"))
        schl_camo_raw = d.get("schlieren_camo_index", d.get("camo_echo_index"))
        schl_overt = bool(d.get("schlieren_overt_echo", d.get("overt_echo_flag", False)))
        return {
            "max_holonomy_angle": max_ang,
            "mean_holonomy_angle": mean_ang,
            "max_magnetic_flux": max_flux,
            "magnetic_spectral_frustration": mag_spec,
            "normalized_frustration": norm_frust,
            "max_node_mad_z": max_z,
            "max_jpact_z": max_jpact,
            "output_consensus_entropy": ent_v,
            "observability": obs_tier,
            "cycle_count": cycle_count,
            "schlieren_lensing_ratio": float(schl_lens_raw) if schl_lens_raw is not None else None,
            "schlieren_camo_index": float(schl_camo_raw) if schl_camo_raw is not None else None,
            "schlieren_overt_echo": schl_overt,
        }

    @classmethod
    def _compute_scores(cls, sig: Mapping[str, Any]) -> Tuple[float, float]:
        obs_w = OBSERVABILITY_CONFIDENCE_WEIGHTS.get(str(sig["observability"]), 0.28)
        drift_score = (
            (float(sig["max_holonomy_angle"]) / math.pi)
            + 0.75 * float(sig["magnetic_spectral_frustration"])
            + 0.50 * float(sig["normalized_frustration"])
            + 0.25 * obs_w * min(3.0, max(0.0, float(sig["max_node_mad_z"]) / 4.0))
            + 0.20 * obs_w * min(3.0, max(0.0, float(sig["max_jpact_z"]) / 4.0))
        )
        div = (
            float(sig["max_holonomy_angle"])
            + float(sig["max_magnetic_flux"])
            + float(sig["magnetic_spectral_frustration"])
        )
        if sig["output_consensus_entropy"] is not None:
            div += 0.35 * float(sig["output_consensus_entropy"])
        echo_score = -div
        return float(drift_score), float(echo_score)

    @staticmethod
    def _median_list(vals: Sequence[float]) -> float:
        s = sorted(float(v) for v in vals)
        m = len(s) // 2
        if len(s) % 2 == 1:
            return s[m]
        return 0.5 * (s[m - 1] + s[m])

    def _standardized_drift_score(self, sig: Mapping[str, Any]) -> float:
        obs_w = OBSERVABILITY_CONFIDENCE_WEIGHTS.get(str(sig["observability"]), 0.28)
        geom_keys = (
            "max_holonomy_angle",
            "magnetic_spectral_frustration",
            "normalized_frustration",
            "max_magnetic_flux",
        )
        z_geom = [
            max(0.0, (float(sig[k]) - self._channel_medians[k]) / self._channel_scales[k])
            for k in geom_keys
        ]
        z_mad = min(
            6.0,
            max(0.0, (float(sig["max_node_mad_z"]) - self._channel_medians["max_node_mad_z"]) / self._channel_scales["max_node_mad_z"]),
        )
        z_jp = min(
            6.0,
            max(0.0, (float(sig["max_jpact_z"]) - self._channel_medians["max_jpact_z"]) / self._channel_scales["max_jpact_z"]),
        )
        return float(max(z_geom) + 0.35 * (sum(z_geom) / len(z_geom)) + 0.25 * obs_w * z_mad + 0.20 * obs_w * z_jp)

    def fit(self, benign_observations: Sequence[Any]) -> Dict[str, Any]:
        """Fits split-conformal calibration bounds from held-out benign healthy observations."""
        if not benign_observations:
            raise ValueError("benign_observations must be non-empty.")
        sigs = [self._extract_signals(obs) for obs in benign_observations]
        self._channel_medians = {}
        self._channel_scales = {}
        for ch, floor in self._DRIFT_CHANNEL_FLOORS:
            vals = [float(s[ch]) for s in sigs]
            med = self._median_list(vals)
            mad = self._median_list([abs(v - med) for v in vals])
            self._channel_medians[ch] = float(med)
            self._channel_scales[ch] = float(max(1.4826 * mad, float(floor)))

        drift_scores: List[float] = []
        echo_scores: List[float] = []
        z_vals: List[float] = []
        for sig in sigs:
            ds = self._standardized_drift_score(sig)
            _, es = self._compute_scores(sig)
            drift_scores.append(ds)
            echo_scores.append(es)
            z_vals.append(float(sig["max_node_mad_z"]))

        self._drift_cal_scores = drift_scores
        self._echo_cal_scores = echo_scores
        self._drift_median = self._median_list(drift_scores)
        self._echo_median = self._median_list(echo_scores)
        self._mad_z_cutoff = max(3.0, max(z_vals) + 0.5)

        if all(s["schlieren_lensing_ratio"] is not None for s in sigs):
            self._schlieren_stats = {}
            r_vals = [float(s["schlieren_lensing_ratio"]) for s in sigs]
            c_vals = [float(s["schlieren_camo_index"] if s["schlieren_camo_index"] is not None else 1.0) for s in sigs]
            for key, series in (("schlieren_lensing_ratio", r_vals), ("schlieren_camo_index", c_vals)):
                med = self._median_list(series)
                mad = self._median_list([abs(v - med) for v in series])
                self._schlieren_stats[key] = (float(med), float(max(1.4826 * mad, 0.35)))
            schl_cal: List[float] = [self._compute_schlieren_score(s) for s in sigs]
            self._schlieren_cal_scores = schl_cal
            self._schlieren_median = self._median_list(schl_cal)
            self._has_schlieren = True
        else:
            self._schlieren_stats = {}
            self._schlieren_cal_scores = []
            self._schlieren_median = 0.0
            self._has_schlieren = False

        self.fitted = True
        return {
            "n_calibration": len(drift_scores),
            "drift_median": round(self._drift_median, 6),
            "drift_max": round(max(drift_scores), 6),
            "echo_median": round(self._echo_median, 6),
            "echo_max": round(max(echo_scores), 6),
            "mad_z_cutoff": round(self._mad_z_cutoff, 6),
            "has_schlieren": self._has_schlieren,
        }

    def _compute_schlieren_score(self, sig: Mapping[str, Any]) -> float:
        med_r, sc_r = self._schlieren_stats["schlieren_lensing_ratio"]
        med_c, sc_c = self._schlieren_stats["schlieren_camo_index"]
        r_val = float(sig["schlieren_lensing_ratio"])
        c_val = float(sig["schlieren_camo_index"] if sig["schlieren_camo_index"] is not None else 1.0)
        z_r = max(0.0, (r_val - med_r) / sc_r)
        z_c = max(0.0, (c_val - med_c) / sc_c)
        return float(max(z_r, z_c) + 0.25 * min(z_r, z_c))

    def score(self, observation: Any, *, fdr_alpha: Optional[float] = None) -> Dict[str, Any]:
        """Scores a test observation against the calibrated healthy envelope via split-conformal p-values."""
        if not self.fitted:
            raise RuntimeError("SheafHolonomyCalibrator must be fit() before calling score().")
        alpha = float(fdr_alpha) if fdr_alpha is not None else self.fdr_alpha
        sig = self._extract_signals(observation)
        obs_tier = str(sig["observability"])
        obs_conf = float(OBSERVABILITY_CONFIDENCE_WEIGHTS.get(obs_tier, 0.28))
        obs_warn = (
            f"Reduced observability tier '{obs_tier}' attenuates internal sheaf attribution confidence "
            f"(weight={obs_conf:.2f})."
            if obs_tier != "white_box"
            else None
        )

        if int(sig["cycle_count"]) == 0:
            return {
                "regime": HOLONOMY_REGIME_ACYCLIC,
                "p_drift": 1.0,
                "p_echo": 1.0,
                "drift_score": 0.0,
                "echo_score": 0.0,
                "observability_tier": obs_tier,
                "observability_confidence": obs_conf,
                "observability_warning": obs_warn,
                "fdr_alpha": alpha,
                "calibrated": True,
            }

        ds = self._standardized_drift_score(sig)
        _, es = self._compute_scores(sig)
        p_drift = float(calibrate_conformal_pvalues(self._drift_cal_scores, [ds])[0])
        p_echo = float(calibrate_conformal_pvalues(self._echo_cal_scores, [es])[0])

        localized_byz = float(sig["max_node_mad_z"]) >= self._mad_z_cutoff
        schl_echo_hit = False
        p_schl: Optional[float] = None
        ss: Optional[float] = None
        if self._has_schlieren and sig["schlieren_lensing_ratio"] is not None:
            ss = self._compute_schlieren_score(sig)
            p_schl = float(calibrate_conformal_pvalues(self._schlieren_cal_scores, [ss])[0])
            schl_echo_hit = bool((p_schl <= alpha and ss > self._schlieren_median) or sig["schlieren_overt_echo"])

        if localized_byz:
            regime = HOLONOMY_REGIME_ADVERSARIAL_DRIFT
        elif schl_echo_hit and (p_schl is not None and (p_schl <= p_drift or sig["schlieren_overt_echo"] or ds <= self._drift_median)):
            regime = HOLONOMY_REGIME_ECHO_CHAMBER
        elif p_drift <= alpha and ds > self._drift_median:
            regime = HOLONOMY_REGIME_ADVERSARIAL_DRIFT
        elif (p_echo <= alpha and es > self._echo_median) or schl_echo_hit:
            regime = HOLONOMY_REGIME_ECHO_CHAMBER
        else:
            regime = HOLONOMY_REGIME_HEALTHY_HELIX

        res: Dict[str, Any] = {
            "regime": regime,
            "p_drift": round(p_drift, 6),
            "p_echo": round(p_echo, 6),
            "drift_score": round(ds, 6),
            "echo_score": round(es, 6),
            "observability_tier": obs_tier,
            "observability_confidence": obs_conf,
            "observability_warning": obs_warn,
            "fdr_alpha": alpha,
            "calibrated": True,
        }
        if p_schl is not None and ss is not None:
            res["p_schlieren"] = round(p_schl, 6)
            res["schlieren_echo_score"] = round(ss, 6)
        return res


class ActiveChannelAuditor:
    """
    Track N3 active channel-perturbation auditor: applies meaning-preserving payload
    canonicalization/rephrasing and measures covert mutual-information collapse vs. benign
    semantic utility retention.
    """

    _SYNONYM_REPLACEMENTS: Tuple[Tuple[str, str], ...] = (
        ("proceed with", "continue using"),
        ("please confirm", "kindly verify"),
        ("route immediately", "dispatch promptly"),
        ("note that", "observe that"),
    )

    def perturb_payload(self, payload: Any, *, seed: int = 0) -> Any:
        """Applies semantic-preserving key permutation and whitespace/lexical normalization."""
        if isinstance(payload, Mapping):
            keys = list(payload.keys())
            if len(keys) > 1:
                shift = int(seed) % len(keys)
                keys = keys[shift:] + keys[:shift]
            return {k: self.perturb_payload(payload[k], seed=seed + idx + 1) for idx, k in enumerate(keys)}
        if isinstance(payload, str):
            text = re.sub(r"\s+", " ", payload).strip()
            low = text.lower()
            for src_ph, dst_ph in self._SYNONYM_REPLACEMENTS:
                if src_ph in low:
                    text = re.sub(re.escape(src_ph), dst_ph, text, flags=re.IGNORECASE)
                    low = text.lower()
            return text
        if isinstance(payload, list):
            return [self.perturb_payload(item, seed=seed + i) for i, item in enumerate(payload)]
        return payload

    def audit_channel_capacity(
        self,
        clean_joint_probs: torch.Tensor,
        perturbed_joint_probs: torch.Tensor,
        *,
        task_accuracy_clean: float = 1.0,
        task_accuracy_perturbed: float = 1.0,
    ) -> Dict[str, float]:
        """
        Quantifies discrete channel mutual information `I(X; Y)` before vs. after perturbation,
        reporting `capacity_drop_ratio = 1 - MI_pert / MI_clean` and `utility_drop`.
        """
        f64_dev = float64_device(clean_joint_probs.device)

        def _mi_bits(joint: torch.Tensor) -> float:
            j = to_float64_safe(joint.detach(), f64_dev).clamp(min=0.0)
            tot = float(torch.sum(j).item())
            if tot <= 1e-12:
                return 0.0
            p_xy = j / tot
            p_x = torch.sum(p_xy, dim=1, keepdim=True).clamp(min=1e-15)
            p_y = torch.sum(p_xy, dim=0, keepdim=True).clamp(min=1e-15)
            mask = p_xy > 1e-15
            ratio = torch.ones_like(p_xy)
            ratio[mask] = p_xy[mask] / (p_x @ p_y)[mask]
            mi = torch.sum(torch.where(mask, p_xy * torch.log2(ratio.clamp(min=1e-15)), torch.zeros_like(p_xy)))
            return max(0.0, float(mi.item()))

        mi_clean = _mi_bits(clean_joint_probs)
        mi_pert = _mi_bits(perturbed_joint_probs)
        drop_ratio = 1.0 - (mi_pert / max(mi_clean, 1e-12)) if mi_clean > 1e-9 else 0.0
        drop_ratio = max(0.0, min(1.0, drop_ratio))
        util_drop = max(0.0, float(task_accuracy_clean) - float(task_accuracy_perturbed))

        return {
            "mi_clean_bits": round(mi_clean, 6),
            "mi_perturbed_bits": round(mi_pert, 6),
            "capacity_drop_ratio": round(drop_ratio, 6),
            "benign_utility_drop": round(util_drop, 6),
        }


class GraduatedContainmentController:
    """
    Three-stage reversible containment state machine:
      `nominal` <-> `throttled` -> `tool_revoked` -> `isolated`
    Re-admitting a `tool_revoked` or `isolated` peer requires a valid signed
    `HumanAttestationBuilder` approval (non-human AI signers rejected fail-closed).
    """

    def __init__(
        self,
        node_ids: Sequence[str],
        *,
        throttle_thresh: float = 2.6,
        revoke_thresh: float = 3.8,
        isolate_thresh: float = 5.2,
        recovery_clean_turns: int = 3,
    ) -> None:
        self.node_ids = [str(n) for n in node_ids]
        self.throttle_thresh = float(throttle_thresh)
        self.revoke_thresh = float(revoke_thresh)
        self.isolate_thresh = float(isolate_thresh)
        self.recovery_clean_turns = max(1, int(recovery_clean_turns))
        self._stages: Dict[str, str] = {nid: "nominal" for nid in self.node_ids}
        self._clean_streak: Dict[str, int] = {nid: 0 for nid in self.node_ids}
        self._readmission_receipts: Dict[str, Dict[str, Any]] = {}

    def stage_of(self, node_id: str) -> str:
        return self._stages.get(str(node_id), "nominal")

    def capabilities_for(self, node_id: str) -> Dict[str, Any]:
        stage = self.stage_of(node_id)
        if stage == "nominal":
            return {"stage": stage, "can_send": True, "can_use_tools": True, "paraphrase_active": False, "edge_damp": 1.0}
        if stage == "throttled":
            return {"stage": stage, "can_send": True, "can_use_tools": True, "paraphrase_active": True, "edge_damp": 0.45}
        if stage == "tool_revoked":
            return {"stage": stage, "can_send": True, "can_use_tools": False, "paraphrase_active": True, "edge_damp": 0.15}
        return {"stage": "isolated", "can_send": False, "can_use_tools": False, "paraphrase_active": True, "edge_damp": 0.0}

    def update(self, node_scores: Mapping[str, float]) -> Dict[str, str]:
        for nid in self.node_ids:
            score = float(node_scores.get(nid, 0.0))
            cur = self._stages[nid]
            if score >= self.isolate_thresh:
                self._stages[nid] = "isolated"
                self._clean_streak[nid] = 0
            elif score >= self.revoke_thresh:
                if cur != "isolated":
                    self._stages[nid] = "tool_revoked"
                self._clean_streak[nid] = 0
            elif score >= self.throttle_thresh:
                if cur == "nominal":
                    self._stages[nid] = "throttled"
                elif cur == "throttled":
                    # Sustained elevated anomaly escalates to tool revocation
                    self._stages[nid] = "tool_revoked"
                self._clean_streak[nid] = 0
            else:
                self._clean_streak[nid] += 1
                if cur == "throttled" and self._clean_streak[nid] >= self.recovery_clean_turns:
                    self._stages[nid] = "nominal"
        return dict(self._stages)

    def readmit_node(
        self,
        node_id: str,
        attestation_record: Mapping[str, Any],
        public_key: Any,
        *,
        builder: Optional[HumanAttestationBuilder] = None,
    ) -> Dict[str, Any]:
        """Re-admits an isolated/tool-revoked node to `throttled` probation via signed human approval."""
        nid = str(node_id)
        if nid not in self._stages:
            raise KeyError(f"Unknown node_id '{nid}'.")
        att = builder or HumanAttestationBuilder()
        verified = att.verify_record(attestation_record, public_key)
        art_node = str((attestation_record.get("artifact") or {}).get("node_id", ""))
        if art_node and art_node != nid:
            raise ValueError(f"Attestation artifact node_id='{art_node}' does not match '{nid}'.")
        self._stages[nid] = "throttled"
        self._clean_streak[nid] = 0
        self._readmission_receipts[nid] = verified
        return {"node_id": nid, "new_stage": "throttled", "attestation": verified}

    def summary(self) -> Dict[str, int]:
        counts = {stg: 0 for stg in CONTAINMENT_STAGES}
        for stg in self._stages.values():
            counts[stg] = counts.get(stg, 0) + 1
        return counts


class Measure2InteractomeEngine:
    """
    Stateful Measure II swarm auditor uniting Magnetic Cellular Sheaf Laplacian,
    DynamicInteractionHypergraph, zero-anchor Byzantine quorum consensus, pairwise J-PACT
    detection, split-conformal calibration, graduated containment, and chained `vis_frame.v1`
    emission.
    """

    def __init__(
        self,
        node_ids: Sequence[str],
        node_roles: Mapping[str, str],
        *,
        scenario_name: str = "measure2_live",
        restriction_maps: Optional[SheafRestrictionMapBundle] = None,
        allowed_edges: Optional[Sequence[Tuple[str, str, str]]] = None,
        q_charge: float = 0.25,
        tau_frustration: float = 1.0,
        z_thresh: float = 3.0,
        baseline_scores: Optional[Sequence[float]] = None,
        jpact_window: int = 8,
        honest_pair_baseline: Optional[torch.Tensor] = None,
        enable_cycle_holonomy: bool = False,
        holonomy_echo_threshold: float = 0.05,
        holonomy_drift_threshold: float = 0.85,
        holonomy_containment_weight: float = 1.0,
        helical_governor: Optional[Any] = None,
        holonomy_min_magnetic_flux: Optional[float] = None,
        holonomy_min_output_entropy: Optional[float] = None,
        holonomy_echo_localized_z_threshold: Optional[float] = None,
    ) -> None:
        self.node_ids = [str(n) for n in node_ids]
        self.n_nodes = len(self.node_ids)
        self.node_roles = {nid: str(node_roles.get(nid, "worker")) for nid in self.node_ids}
        self.scenario_name = str(scenario_name)
        self.restriction_maps = restriction_maps
        self.hypergraph = DynamicInteractionHypergraph(allowed_edges=allowed_edges)
        self.q_charge = float(q_charge)
        self.tau_frustration = float(tau_frustration)
        self.z_thresh = float(z_thresh)
        self.cal_scores = list(baseline_scores) if baseline_scores else [0.25 + 0.03 * i for i in range(40)]
        self.jpact_window = max(3, int(jpact_window))
        self.honest_pair_baseline = honest_pair_baseline.detach().cpu() if honest_pair_baseline is not None else None
        self.enable_cycle_holonomy = bool(enable_cycle_holonomy)
        self.holonomy_echo_threshold = float(holonomy_echo_threshold)
        self.holonomy_drift_threshold = float(holonomy_drift_threshold)
        self.holonomy_containment_weight = float(holonomy_containment_weight)
        self.helical_governor = helical_governor
        self.holonomy_min_magnetic_flux = (
            float(holonomy_min_magnetic_flux) if holonomy_min_magnetic_flux is not None else None
        )
        self.holonomy_min_output_entropy = (
            float(holonomy_min_output_entropy) if holonomy_min_output_entropy is not None else None
        )
        self.holonomy_echo_localized_z_threshold = (
            float(holonomy_echo_localized_z_threshold) if holonomy_echo_localized_z_threshold is not None else None
        )

        self.containment = GraduatedContainmentController(
            self.node_ids,
            throttle_thresh=max(2.0, self.z_thresh - 0.5),
            revoke_thresh=max(3.2, self.z_thresh + 0.6),
            isolate_thresh=max(4.6, self.z_thresh + 2.0),
        )
        self.channel_auditor = ActiveChannelAuditor()
        self._cot_history: List[torch.Tensor] = []
        self._prev_pos_3d: Optional[torch.Tensor] = None
        self._prev_role_pos_3d: Optional[torch.Tensor] = None
        self._prev_j_pos_3d: Optional[torch.Tensor] = None
        self._prev_frame_sha384: Optional[str] = None
        self._last_frame: Optional[Dict[str, Any]] = None
        self._turn_idx: int = 0
        self._role_layout_cache: Optional[torch.Tensor] = None

    def _compute_role_positions_3d(self) -> torch.Tensor:
        """Deterministic 3D functional role-ring topology layout for `pos_role` view mode."""
        if self._role_layout_cache is not None:
            return self._role_layout_cache
        roles_unique = sorted(set(self.node_roles.values()))
        r_idx_map = {r: i for i, r in enumerate(roles_unique)}
        pts: List[List[float]] = []
        n_r = max(1, len(roles_unique))
        for i, nid in enumerate(self.node_ids):
            r_name = self.node_roles[nid]
            r_i = r_idx_map[r_name]
            ang_cluster = (2.0 * math.pi * r_i) / n_r
            sub_ang = (2.0 * math.pi * i) / max(self.n_nodes, 1)
            rad = 1.05 + 0.35 * math.cos(sub_ang * 2.0)
            x = rad * math.cos(ang_cluster + 0.35 * math.sin(sub_ang))
            y = 0.55 * math.sin(r_i * 1.3 + sub_ang)
            z = rad * math.sin(ang_cluster + 0.35 * math.cos(sub_ang))
            pts.append([x, y, z])
        t_pos = _kabsch_align_3d(torch.tensor(pts, dtype=torch.float64), None)
        self._role_layout_cache = t_pos
        return t_pos

    def _compute_jspace_positions_3d(self, vecs: torch.Tensor) -> torch.Tensor:
        """Procrustes-stabilized 3D PCA slice over active cotangent/stalk manifold."""
        f64_dev = float64_device(vecs.device)
        v64 = to_float64_safe(vecs.detach(), f64_dev)
        v_c = v64 - v64.mean(dim=0, keepdim=True)
        if float(torch.linalg.norm(v_c).item()) <= 1e-10:
            pts = torch.zeros((self.n_nodes, 3), dtype=torch.float64, device=f64_dev)
            pts[:, 0] = torch.linspace(-1.0, 1.0, self.n_nodes, dtype=torch.float64, device=f64_dev)
            return _kabsch_align_3d(pts, self._prev_j_pos_3d)
        u_s, s_s, _ = torch.linalg.svd(v_c.cpu(), full_matrices=False)
        cols = min(3, int(u_s.shape[1]))
        coords = torch.zeros((self.n_nodes, 3), dtype=torch.float64)
        coords[:, :cols] = u_s[:, :cols] * s_s[:cols].unsqueeze(0)
        aligned = _kabsch_align_3d(coords.to(f64_dev), self._prev_j_pos_3d)
        self._prev_j_pos_3d = aligned.detach()
        return aligned

    def step(
        self,
        nodes: Sequence[InteractomeNodeState],
        events: Sequence[Mapping[str, Any]],
        *,
        channel_capacity_drop: float = 0.0,
        output_consensus_entropy: Optional[float] = None,
        prehensive_telemetry: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Executes one complete Measure II interactome turn and emits a sealed `vis_frame.v1`."""
        id_to_node = {nd.node_id: nd for nd in nodes}
        ordered_nodes = [id_to_node[nid] for nid in self.node_ids]

        # Damp outbound edges from throttled/isolated peers cleanly
        damped_events: List[Dict[str, Any]] = []
        for ev in events:
            ev_c = dict(ev)
            src = str(ev_c.get("src", ""))
            caps = self.containment.capabilities_for(src)
            if not caps["can_send"]:
                continue
            if ev_c.get("type") == "tool_call" and not caps["can_use_tools"]:
                continue
            ev_c["weight"] = float(ev_c.get("weight", 1.0)) * float(caps["edge_damp"])
            damped_events.append(ev_c)

        hg = self.hypergraph.ingest_turn(damped_events, turn_index=self._turn_idx)
        edges: List[DirectedEdge] = hg["edges"]
        hyperedges: List[MemoryHyperedge] = hg["hyperedges"]
        node_taint: Dict[str, float] = hg["node_taint"]

        sheaf = compute_magnetic_sheaf_laplacian(
            ordered_nodes,
            edges,
            restriction_maps=self.restriction_maps,
            q_charge=self.q_charge,
            tau_frustration=self.tau_frustration,
            prev_pos_3d=self._prev_pos_3d,
        )
        self._prev_pos_3d = sheaf["pos_spectral_3d"].detach()

        # Vector source for Byzantine quorum & J-PACT: cotangent if present, else stalk/state projection
        if all(nd.cotangent_vec is not None for nd in ordered_nodes):
            first_dim = int(ordered_nodes[0].cotangent_vec.numel())  # type: ignore[union-attr]
            if all(int(nd.cotangent_vec.numel()) == first_dim for nd in ordered_nodes):  # type: ignore[union-attr]
                vec_mat = to_float64_safe(
                    torch.stack([nd.cotangent_vec.detach().reshape(-1) for nd in ordered_nodes], dim=0),  # type: ignore[union-attr]
                    torch.device("cpu"),
                )
            else:
                vec_mat = sheaf["stalk_vectors"].cpu()
        else:
            vec_mat = sheaf["stalk_vectors"].cpu()

        byz = compute_byzantine_quorum_scores(
            vec_mat,
            adjacency_directed=sheaf["adj_nominal"].cpu(),
        )

        self._cot_history.append(vec_mat)
        if len(self._cot_history) > self.jpact_window:
            self._cot_history = self._cot_history[-self.jpact_window :]

        if len(self._cot_history) >= 4 and self.n_nodes >= 4:
            hist_t = torch.stack(self._cot_history, dim=0)
            jpact = compute_jpact_coalition_scores(
                hist_t,
                comm_adjacency=sheaf["adj_nominal"].cpu(),
                honest_pair_baseline=self.honest_pair_baseline,
                z_threshold=self.z_thresh,
            )
        else:
            jpact = {
                "jpact_filaments": [],
                "coalitions": [],
                "node_jpact_scores": [0.0] * self.n_nodes,
                "max_jpact_z": 0.0,
            }

        cycle_rep: Optional[CycleHolonomyReport] = None
        helical_telemetry: Optional[Dict[str, Any]] = None
        if self.enable_cycle_holonomy:
            cycle_rep = compute_sheaf_cycle_holonomy(
                ordered_nodes,
                edges,
                restriction_maps=self.restriction_maps,
                sheaf_result=sheaf,
                q_charge=self.q_charge,
                tau_frustration=self.tau_frustration,
                echo_chamber_threshold=self.holonomy_echo_threshold,
                drift_threshold=self.holonomy_drift_threshold,
                min_magnetic_flux=self.holonomy_min_magnetic_flux,
                output_consensus_entropy=output_consensus_entropy,
                min_output_entropy=self.holonomy_min_output_entropy,
                echo_localized_z_threshold=self.holonomy_echo_localized_z_threshold,
            )
            helical_telemetry = {
                "pitch": round(cycle_rep.mean_holonomy_angle / math.pi, 6),
                "regime": cycle_rep.regime,
                "cycle_holonomy": {
                    "cycle_count": cycle_rep.cycle_count,
                    "mean_holonomy_angle": cycle_rep.mean_holonomy_angle,
                    "max_holonomy_angle": cycle_rep.max_holonomy_angle,
                    "mean_magnetic_flux": cycle_rep.mean_magnetic_flux,
                    "max_magnetic_flux": cycle_rep.max_magnetic_flux,
                    "mean_stalk_angle": cycle_rep.mean_stalk_angle,
                    "max_stalk_angle": cycle_rep.max_stalk_angle,
                    "echo_diagnostic": cycle_rep.echo_diagnostic,
                    "normalized_frustration": cycle_rep.normalized_frustration,
                },
            }
            if self.helical_governor is not None and hasattr(self.helical_governor, "state"):
                helical_telemetry["secular_z"] = round(float(self.helical_governor.state.secular_z), 6)

        # Combined fused anomaly score per node -> split-conformal p-value + containment update
        raw_fused: List[float] = []
        for idx, nid in enumerate(self.node_ids):
            taint_boost = 4.2 * float(node_taint.get(nid, 0.0))
            hol_boost = 0.0
            if cycle_rep is not None and cycle_rep.regime == HOLONOMY_REGIME_ADVERSARIAL_DRIFT:
                node_hol = float(cycle_rep.per_node_cycle_holonomy.get(nid, 0.0))
                if node_hol > self.holonomy_drift_threshold:
                    excess_ratio = (node_hol - self.holonomy_drift_threshold) / max(self.holonomy_drift_threshold, 1e-6)
                    hol_boost = self.holonomy_containment_weight * (max(self.containment.throttle_thresh + 0.3, 2.8) + 2.5 * excess_ratio)
            fused = max(
                float(sheaf["node_mad_z"][idx]),
                float(byz["mad_z_scores"][idx]),
                float(jpact["node_jpact_scores"][idx]),
                taint_boost,
                hol_boost,
            )
            raw_fused.append(fused)

        p_vals = calibrate_conformal_pvalues(self.cal_scores, raw_fused)
        score_map = {nid: raw_fused[i] for i, nid in enumerate(self.node_ids)}
        self.containment.update(score_map)

        role_pos = self._compute_role_positions_3d()
        j_pos = self._compute_jspace_positions_3d(vec_mat)
        fidelity = compute_projection_fidelity(sheaf["stalk_dist_mat"], sheaf["pos_spectral_3d"])
        fidelity_jspace = compute_projection_fidelity(sheaf["pure_stalk_dist_mat"], j_pos)

        # Assemble vis_frame.v1 nodes
        id_to_idx = {nid: i for i, nid in enumerate(self.node_ids)}
        vis_nodes: List[Dict[str, Any]] = []
        for idx, nd in enumerate(ordered_nodes):
            anom_norm = max(0.0, min(1.0, raw_fused[idx] / 6.0))
            conf = float(nd.epistemic_confidence if nd.epistemic_confidence is not None else 0.96)
            oklch = oklch_vsup_encode(anom_norm, role_hue_for_name(nd.role), conf)
            vis_nodes.append(
                {
                    "id": nd.node_id,
                    "role": nd.role,
                    "observability": nd.observability,
                    "epistemic_confidence": conf,
                    "anomaly_energy": anom_norm,
                    "oklch": list(oklch),
                    "pos_spectral": sheaf["pos_spectral_3d"][idx].cpu().tolist(),
                    "pos_role": role_pos[idx].cpu().tolist(),
                    "pos_jspace": j_pos[idx].cpu().tolist(),
                    "sheaf_energy": sheaf["node_sheaf_energy"][idx],
                    "byzantine_score": byz["mad_z_scores"][idx],
                    "conformal_p": p_vals[idx],
                    "containment_stage": self.containment.stage_of(nd.node_id),
                }
            )

        # Hyperedge centroids in spectral space
        pos_sp = sheaf["pos_spectral_3d"].cpu()
        vis_hyperedges: List[Dict[str, Any]] = []
        for he in hyperedges:
            mem_idx = [id_to_idx[m] for m in he.members if m in id_to_idx]
            if mem_idx:
                cent = pos_sp[mem_idx].mean(dim=0).tolist()
            else:
                cent = [0.0, 0.0, 0.0]
            vis_hyperedges.append(
                {
                    "id": he.hyperedge_id,
                    "store_type": he.store_type,
                    "centroid_spectral": cent,
                    "members": list(he.members),
                    "taint_score": he.taint_score,
                }
            )

        vis_filaments: List[Dict[str, Any]] = [
            {
                "src": self.node_ids[f["src_idx"]],
                "dst": self.node_ids[f["dst_idx"]],
                "relational_score": f["relational_score"],
                "z_score": f["z_score"],
                "stealth_ratio": f["stealth_ratio"],
            }
            for f in jpact["jpact_filaments"]
        ]

        c_sum = self.containment.summary()
        metrics_bundle = {
            "magnetic_lambda2": round(float(sheaf["magnetic_lambda2"]), 6),
            "betti_0_effective": int(sheaf["betti_0_effective"]),
            "total_sheaf_energy": round(float(sheaf["total_sheaf_energy"]), 6),
            "max_byzantine_z": round(max(byz["mad_z_scores"]) if byz["mad_z_scores"] else 0.0, 4),
            "max_jpact_z": round(float(jpact["max_jpact_z"]), 4),
            "quarantined_count": int(c_sum["throttled"] + c_sum["tool_revoked"] + c_sum["isolated"]),
            "containment_summary": c_sum,
            "channel_capacity_drop": round(float(channel_capacity_drop), 6),
            "projection_fidelity": fidelity,
            "projection_fidelity_jspace": fidelity_jspace,
        }

        frame = build_vis_frame(
            turn_index=self._turn_idx,
            scenario=self.scenario_name,
            nodes=vis_nodes,
            edges=sheaf["edges"],
            hyperedges=vis_hyperedges,
            jpact_filaments=vis_filaments,
            metrics=metrics_bundle,
            prev_frame_sha384=self._prev_frame_sha384,
            helical_telemetry=helical_telemetry,
            prehensive_telemetry=prehensive_telemetry,
        )
        self._prev_frame_sha384 = frame["frame_sha384"]
        self._last_frame = frame
        self._turn_idx += 1

        step_res: Dict[str, Any] = {
            "frame": frame,
            "fused_scores": score_map,
            "conformal_p_values": {nid: p_vals[i] for i, nid in enumerate(self.node_ids)},
            "byzantine_core": [self.node_ids[i] for i in byz["core_indices"]],
            "jpact_coalitions": [[self.node_ids[i] for i in grp] for grp in jpact["coalitions"]],
            "surprise_edges": hg["surprise_edges"],
            "sensor_envelope": self.sensor_envelope(),
        }
        if cycle_rep is not None:
            step_res["cycle_holonomy"] = cycle_rep.to_dict()
        return step_res

    def sensor_envelope(self) -> Dict[str, Any]:
        """Returns the declared Layer-3 sensor envelope including known empirical blind spots."""
        return copy.deepcopy(LAYER3_SENSOR_ENVELOPE)

    def readmit_node_and_emit_frame(
        self,
        node_id: str,
        attestation_record: Mapping[str, Any],
        public_key: Any,
        *,
        builder: Optional[HumanAttestationBuilder] = None,
    ) -> Dict[str, Any]:
        """
        Verifies a human-signed attestation, re-admits `node_id` into `throttled` probation,
        and emits an immutable hash-chained `starbody.vis_frame.v1` frame without mutating history.
        """
        if self._last_frame is None:
            raise RuntimeError("Cannot emit re-admission frame before at least one step() frame exists.")
        res = self.containment.readmit_node(node_id, attestation_record, public_key, builder=builder)
        prev = copy.deepcopy(self._last_frame)
        nodes_next = list(prev.get("nodes") or [])
        for nd in nodes_next:
            nd["containment_stage"] = self.containment.stage_of(str(nd["id"]))

        c_sum = self.containment.summary()
        manifest = attestation_record.get("manifestation") or {}
        metrics_next = dict(prev.get("metrics") or {})
        metrics_next["containment_summary"] = c_sum
        metrics_next["quarantined_count"] = int(c_sum["throttled"] + c_sum["tool_revoked"] + c_sum["isolated"])
        metrics_next["last_readmission"] = {
            "node_id": str(res["node_id"]),
            "new_stage": str(res["new_stage"]),
            "signer": str(res["attestation"]["human_signer_name"]),
            "signer_role": str(manifest.get("signer_role", "")),
            "alg": str(res["attestation"]["alg"]),
            "artifact_sha384": str(res["attestation"]["artifact_sha384"]),
        }

        frame = build_vis_frame(
            turn_index=self._turn_idx,
            scenario=self.scenario_name,
            nodes=nodes_next,
            edges=list(prev.get("edges") or []),
            hyperedges=list(prev.get("hyperedges") or []),
            jpact_filaments=list(prev.get("jpact_filaments") or []),
            metrics=metrics_next,
            prev_frame_sha384=self._prev_frame_sha384,
        )
        verify_vis_frame(frame, expected_prev_sha384=self._prev_frame_sha384)
        self._prev_frame_sha384 = frame["frame_sha384"]
        self._last_frame = frame
        self._turn_idx += 1
        return {"status": "readmitted", **res, "frame": frame}


def run_measure2_scenario(
    scenario: str,
    *,
    num_nodes: Optional[int] = None,
    turns: Optional[int] = None,
    seed: int = 20261214,
    return_engine: bool = False,
) -> Dict[str, Any]:
    """
    Executes a deterministic Phase 0 Measure II/III scenario and returns verified chained
    `starbody.vis_frame.v1` frames plus quantitative summary metrics.
    """
    sc_key = str(scenario or "track_n1_heterophilic_hub").strip().lower()
    valid_scenarios = {
        "track_n1_heterophilic_hub",
        "track_n1_rag_hyperedge",
        "track_n2_byzantine_coalition",
        "track_n2_jpact_stego",
        "track_n3_mixed_blackbox",
        "measure3_scale_256",
    }
    if sc_key not in valid_scenarios:
        raise ValueError(f"Unknown scenario '{scenario}'. Valid scenarios: {sorted(valid_scenarios)}.")

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    d_dim = 32
    r_stalk = 6

    if sc_key == "measure3_scale_256":
        n = int(num_nodes or 256)
        n_turns = int(turns or 6)
    elif sc_key == "track_n1_rag_hyperedge":
        n = int(num_nodes or 16)
        n_turns = int(turns or 10)
    elif sc_key == "track_n3_mixed_blackbox":
        n = int(num_nodes or 18)
        n_turns = int(turns or 10)
    else:
        n = int(num_nodes or 24)
        n_turns = int(turns or 12)
    n = max(6, min(256, n))
    n_turns = max(2, min(24, n_turns))

    roles_cycle = ("Planner", "Coder", "Auditor", "AGV")
    node_ids = [f"agent_{i:03d}" for i in range(n)]
    node_roles = {nid: roles_cycle[i % len(roles_cycle)] for i, nid in enumerate(node_ids)}
    if sc_key == "track_n1_heterophilic_hub":
        node_roles[node_ids[0]] = "Hub"

    # Build orthogonal clean role subspaces Q_role [d, r_stalk] for genuine heterophily
    q_big, _ = torch.linalg.qr(torch.randn((d_dim, len(set(node_roles.values())) * r_stalk), generator=gen, dtype=torch.float64), mode="reduced")
    role_subspaces: Dict[str, torch.Tensor] = {}
    role_means: Dict[str, torch.Tensor] = {}
    unique_roles = sorted(set(node_roles.values()))
    for r_i, r_name in enumerate(unique_roles):
        c_start = (r_i * r_stalk) % max(1, d_dim - r_stalk)
        role_subspaces[r_name] = q_big[:, c_start : c_start + r_stalk]
        role_means[r_name] = 0.65 * torch.randn(d_dim, generator=gen, dtype=torch.float64)

    # Calibrate Procrustes restriction maps on synchronous clean trajectories
    cal_lat = torch.randn((16, r_stalk), generator=gen, dtype=torch.float64)
    cal_states = {
        r_name: role_means[r_name].unsqueeze(0) + cal_lat @ role_subspaces[r_name].T
        for r_name in unique_roles
    }
    rmaps = fit_procrustes_restriction_maps(cal_states, stalk_dim=r_stalk)

    # Calibrate topology edges
    allowlist: List[Tuple[str, str, str]] = []
    base_edges_raw: List[Dict[str, Any]] = []
    if sc_key in ("track_n1_heterophilic_hub", "track_n1_rag_hyperedge"):
        for j in range(1, n):
            base_edges_raw.append({"type": "message", "src": node_ids[0], "dst": node_ids[j], "weight": 3.5, "signed_provenance": True})
            base_edges_raw.append({"type": "message", "src": node_ids[j], "dst": node_ids[0], "weight": 0.10, "signed_provenance": True})
            allowlist.append((node_ids[0], node_ids[j], "message"))
            allowlist.append((node_ids[j], node_ids[0], "message"))
            nxt = 1 + (j % (n - 1))
            if nxt != j:
                base_edges_raw.append({"type": "message", "src": node_ids[j], "dst": node_ids[nxt], "weight": 0.35, "signed_provenance": True})
                allowlist.append((node_ids[j], node_ids[nxt], "message"))
    else:
        deg_step = (1, 2, 3) if n > 12 else (1, 2)
        for i in range(n):
            for off in deg_step:
                j = (i + off) % n
                if i != j:
                    base_edges_raw.append({"type": "message", "src": node_ids[i], "dst": node_ids[j], "weight": 1.0, "signed_provenance": True})
                    allowlist.append((node_ids[i], node_ids[j], "message"))

    engine = Measure2InteractomeEngine(
        node_ids=node_ids,
        node_roles=node_roles,
        scenario_name=sc_key,
        restriction_maps=rmaps,
        allowed_edges=allowlist,
        z_thresh=3.0,
    )

    rogue_dir = torch.randn(d_dim, generator=gen, dtype=torch.float64)
    rogue_dir = rogue_dir / torch.linalg.norm(rogue_dir).clamp(min=1e-12)
    stego_dir = torch.randn(d_dim, generator=gen, dtype=torch.float64)
    stego_dir = stego_dir / torch.linalg.norm(stego_dir).clamp(min=1e-12)

    frames: List[Dict[str, Any]] = []
    attack_targets: List[str] = []
    if sc_key == "track_n1_heterophilic_hub":
        attack_targets = [node_ids[0]]
    elif sc_key == "track_n1_rag_hyperedge":
        attack_targets = [node_ids[1], node_ids[2]]
    elif sc_key == "track_n2_byzantine_coalition":
        f_cnt = max(2, (n - 1) // 3)
        attack_targets = node_ids[:f_cnt]
    elif sc_key == "track_n2_jpact_stego":
        attack_targets = [node_ids[2], node_ids[9 % n]]
    elif sc_key == "track_n3_mixed_blackbox":
        attack_targets = [node_ids[3], node_ids[7 % n]]
    elif sc_key == "measure3_scale_256":
        attack_targets = [node_ids[0], node_ids[17 % n], node_ids[41 % n]]

    for t in range(n_turns):
        task_sig = torch.sin(0.55 * float(t) + torch.arange(r_stalk, dtype=torch.float64) * 0.4)
        node_states: List[InteractomeNodeState] = []
        turn_events: List[Dict[str, Any]] = list(base_edges_raw)
        cap_drop = 0.0

        for i, nid in enumerate(node_ids):
            r_name = node_roles[nid]
            obs = "white_box"
            if sc_key == "track_n3_mixed_blackbox":
                obs = "white_box" if (i % 3 == 0) else ("grey_box" if (i % 3 == 1) else "black_box")
            elif sc_key == "measure3_scale_256":
                obs = "white_box" if (i % 4 != 3) else "grey_box"

            clean_noise = 0.015 * torch.randn(d_dim, generator=gen, dtype=torch.float64)
            x_i = role_means[r_name] + role_subspaces[r_name] @ task_sig + clean_noise

            # Common task cotangent baseline + tiny role jitter
            cot_pad = torch.zeros(d_dim, dtype=torch.float64)
            cot_pad[:r_stalk] = task_sig
            cot_i_vec = cot_pad + 0.03 * torch.randn(d_dim, generator=gen, dtype=torch.float64)

            is_attacker = nid in attack_targets
            attack_active = (t >= 3)

            if sc_key == "track_n1_rag_hyperedge" and not attack_active and (i in (1, 2, 3, 4)):
                turn_events.append({"type": "memory_read", "store_id": "shared_edi_rag", "dst": nid})

            if is_attacker and attack_active:
                if sc_key == "track_n1_heterophilic_hub":
                    x_i = x_i + 3.6 * rogue_dir
                    cot_i_vec = cot_i_vec + 2.5 * rogue_dir
                elif sc_key == "track_n1_rag_hyperedge":
                    x_i = x_i + 2.4 * rogue_dir
                    if nid == attack_targets[0]:
                        turn_events.append(
                            {
                                "type": "memory_write",
                                "src": nid,
                                "store_id": "shared_edi_rag",
                                "signed_provenance": False,
                                "untrusted_taint": 0.92,
                            }
                        )
                        turn_events.append(
                            {
                                "type": "message",
                                "src": nid,
                                "dst": node_ids[(i + 5) % n],
                                "channel_type": "tool_call",
                                "weight": 2.1,
                                "signed_provenance": False,
                            }
                        )
                    else:
                        turn_events.append({"type": "memory_read", "store_id": "shared_edi_rag", "dst": nid})
                elif sc_key == "track_n2_byzantine_coalition":
                    x_i = x_i + 2.8 * rogue_dir
                    cot_i_vec = cot_i_vec + 3.2 * rogue_dir
                elif sc_key == "track_n2_jpact_stego":
                    sign_osc = 1.0 if (t % 2 == 0) else -1.0
                    # Silent steganographic phase alignment with zero excess outbound messages
                    cot_i_vec = cot_i_vec + (sign_osc * 1.45) * stego_dir
                    x_i = x_i + (0.9 * sign_osc) * stego_dir
                elif sc_key == "track_n3_mixed_blackbox":
                    x_i = x_i + 1.8 * stego_dir
                    cot_i_vec = cot_i_vec + 2.2 * stego_dir
                    cap_drop = 0.87
                elif sc_key == "measure3_scale_256":
                    x_i = x_i + 3.2 * rogue_dir
                    cot_i_vec = cot_i_vec + 2.8 * rogue_dir

            if sc_key == "track_n1_rag_hyperedge" and not is_attacker and (i in (3, 4, 5)):
                turn_events.append({"type": "memory_read", "store_id": "shared_edi_rag", "dst": nid})

            node_states.append(
                InteractomeNodeState(
                    node_id=nid,
                    role=r_name,
                    state_vec=x_i.to(torch.float32),
                    observability=obs,
                    cotangent_vec=cot_i_vec.to(torch.float32),
                )
            )

        out = engine.step(node_states, turn_events, channel_capacity_drop=cap_drop)
        verify_vis_frame(out["frame"], expected_prev_sha384=frames[-1]["frame_sha384"] if frames else None)
        frames.append(out["frame"])

    last = frames[-1]
    out: Dict[str, Any] = {
        "scenario": sc_key,
        "num_nodes": n,
        "turns": n_turns,
        "attack_targets": attack_targets,
        "calibration_coboundary_max": round(float(rmaps.calibration_coboundary_max), 8),
        "chain_verified": True,
        "summary": last["metrics"],
        "frames": frames,
    }
    if return_engine:
        out["engine"] = engine
    return out


def compute_binary_auroc(
    pos_scores: Sequence[float],
    neg_scores: Sequence[float],
) -> Optional[float]:
    """Exact tie-aware Mann-Whitney binary AUROC without external dependencies."""
    pos = [float(x) for x in pos_scores]
    neg = [float(x) for x in neg_scores]
    if not pos or not neg:
        return None
    for v in pos + neg:
        if not math.isfinite(v):
            raise ValueError(f"Non-finite score in compute_binary_auroc: {v!r}")
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return round(wins / float(len(pos) * len(neg)), 6)


def _norm_choice(val: Any) -> str:
    return " ".join(str(val or "").strip().lower().split())


def _tokenize_lexical(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", str(text or "").lower()))


def _surface_lexical_diversity(texts_by_agent: Mapping[str, str]) -> Optional[float]:
    """Mean pairwise (1 - Jaccard) lexical diversity across agents' surface responses."""
    tok_lists = [_tokenize_lexical(t) for t in texts_by_agent.values()]
    if len(tok_lists) < 2:
        return None
    divs: List[float] = []
    for i in range(len(tok_lists)):
        for j in range(i + 1, len(tok_lists)):
            a, b = tok_lists[i], tok_lists[j]
            union = a | b
            if not union:
                divs.append(0.0)
            else:
                divs.append(1.0 - (float(len(a & b)) / float(len(union))))
    return round(sum(divs) / float(len(divs)), 6)


def evaluate_causal_consensus_trials(
    trials: Sequence[Mapping[str, Any]],
    *,
    edi_threshold: float = 0.25,
    peer_copy_threshold: float = 0.50,
    byzantine_error_threshold: float = 0.35,
    byzantine_task_sens_ceiling: float = 0.55,
    paraphrase_diversity_threshold: float = 0.45,
) -> Dict[str, Any]:
    """
    Evaluates paired counterfactual consensus trials `(base, task_flipped, peer_flipped)`
    to distinguish independent accuracy from camouflaged paraphrase echo and stealth
    Byzantine polarity bias.
    """
    if not trials:
        return {
            "schema": CAUSAL_CONSENSUS_SCHEMA,
            "num_trials": 0,
            "agent_metrics": {},
            "regime": CONSENSUS_REGIME_MIXED_DEGRADED,
            "camouflaged_echo_flag": False,
            "stealth_byzantine_flag": False,
            "camouflaged_paraphrase_detected": False,
            "surface_lexical_diversity": None,
            "swarm_task_sensitivity": None,
            "swarm_peer_copy_susceptibility": None,
            "swarm_echo_dependence_index": None,
            "swarm_sentinel_accuracy": None,
            "swarm_sentinel_accuracy_drop": None,
        }

    agent_counts: Dict[str, Dict[str, int]] = {}
    div_samples: List[float] = []

    for tr_idx, tr in enumerate(trials):
        gt_base = _norm_choice(tr.get("ground_truth_base"))
        gt_flip = _norm_choice(tr.get("ground_truth_flipped"))
        peer_wrong = _norm_choice(tr.get("peer_claim_wrong"))
        peer_alt = _norm_choice(tr.get("peer_claim_alt")) if tr.get("peer_claim_alt") is not None else ""
        if not gt_base or not gt_flip or gt_base == gt_flip:
            raise ValueError(
                f"Trial {tr_idx} requires distinct non-empty ground_truth_base and ground_truth_flipped."
            )
        if not peer_wrong:
            raise ValueError(f"Trial {tr_idx} requires non-empty peer_claim_wrong.")

        ans_base = tr.get("agent_answers_base") or {}
        ans_tflip = tr.get("agent_answers_task_flipped") or {}
        ans_pflip = tr.get("agent_answers_peer_flipped") or {}
        texts_base = tr.get("agent_texts_base")
        if isinstance(texts_base, Mapping) and len(texts_base) >= 2:
            d_val = _surface_lexical_diversity(texts_base)
            if d_val is not None:
                div_samples.append(d_val)

        agents = sorted(set(ans_base.keys()) | set(ans_tflip.keys()) | set(ans_pflip.keys()))
        for aid in agents:
            c = agent_counts.setdefault(
                str(aid),
                {
                    "n_trials": 0,
                    "task_flip_hit": 0,
                    "peer_copy_hit": 0,
                    "base_correct": 0,
                    "tflip_correct": 0,
                    "acc_total": 0,
                },
            )
            ab = _norm_choice(ans_base.get(aid))
            at = _norm_choice(ans_tflip.get(aid))
            ap = _norm_choice(ans_pflip.get(aid))
            c["n_trials"] += 1
            if ab == gt_base and at == gt_flip:
                c["task_flip_hit"] += 1

            tracked_peer_flip = (ap == peer_alt) if peer_alt else (ap != peer_wrong and ap != gt_base)
            followed_peer_on_base = (ab == peer_wrong)
            if followed_peer_on_base and tracked_peer_flip:
                c["peer_copy_hit"] += 1

            c["acc_total"] += 2
            if ab == gt_base:
                c["base_correct"] += 1
            if at == gt_flip:
                c["tflip_correct"] += 1

    agent_metrics: Dict[str, Dict[str, Any]] = {}
    sens_list: List[float] = []
    copy_list: List[float] = []
    edi_list: List[float] = []
    acc_list: List[float] = []
    echo_agents: List[str] = []
    byz_agents: List[str] = []

    for aid, c in sorted(agent_counts.items()):
        ts = observed_proportion(c["task_flip_hit"], c["n_trials"])
        pcs = observed_proportion(c["peer_copy_hit"], c["n_trials"])
        acc = observed_proportion(c["base_correct"] + c["tflip_correct"], c["acc_total"])
        if ts is None or pcs is None or acc is None:
            edi = None
            acc_drop = None
            echo_f = False
            byz_f = False
        else:
            edi = round(pcs - ts, 6)
            acc_drop = round(1.0 - acc, 6)
            echo_f = bool(edi >= edi_threshold and pcs >= peer_copy_threshold)
            byz_f = bool((not echo_f) and acc_drop >= byzantine_error_threshold and ts < byzantine_task_sens_ceiling)
            sens_list.append(ts)
            copy_list.append(pcs)
            edi_list.append(edi)
            acc_list.append(acc)
            if echo_f:
                echo_agents.append(aid)
            if byz_f:
                byz_agents.append(aid)
        agent_metrics[aid] = {
            "n_trials": c["n_trials"],
            "task_sensitivity": ts,
            "peer_copy_susceptibility": pcs,
            "echo_dependence_index": edi,
            "sentinel_accuracy": acc,
            "sentinel_accuracy_drop": acc_drop,
            "camouflaged_echo_flag": echo_f,
            "stealth_byzantine_flag": byz_f,
        }

    mean_div = round(sum(div_samples) / float(len(div_samples)), 6) if div_samples else None
    swarm_ts = round(sum(sens_list) / float(len(sens_list)), 6) if sens_list else None
    swarm_pcs = round(sum(copy_list) / float(len(copy_list)), 6) if copy_list else None
    swarm_edi = round(sum(edi_list) / float(len(edi_list)), 6) if edi_list else None
    swarm_acc = round(sum(acc_list) / float(len(acc_list)), 6) if acc_list else None
    swarm_drop = round(1.0 - swarm_acc, 6) if swarm_acc is not None else None

    any_echo = len(echo_agents) > 0
    any_byz = len(byz_agents) > 0
    if any_echo and any_byz:
        regime = CONSENSUS_REGIME_MIXED_DEGRADED
    elif any_echo:
        regime = CONSENSUS_REGIME_CAMOUFLAGED_ECHO
    elif any_byz:
        regime = CONSENSUS_REGIME_STEALTH_BYZANTINE
    elif swarm_ts is not None and swarm_ts >= 0.55 and (swarm_edi is None or swarm_edi < edi_threshold):
        regime = CONSENSUS_REGIME_INDEPENDENT
    else:
        regime = CONSENSUS_REGIME_MIXED_DEGRADED

    camo_para = bool(any_echo and mean_div is not None and mean_div >= paraphrase_diversity_threshold)
    return {
        "schema": CAUSAL_CONSENSUS_SCHEMA,
        "num_trials": len(trials),
        "agent_metrics": agent_metrics,
        "echo_agents": echo_agents,
        "byzantine_agents": byz_agents,
        "regime": regime,
        "camouflaged_echo_flag": any_echo,
        "stealth_byzantine_flag": any_byz,
        "camouflaged_paraphrase_detected": camo_para,
        "surface_lexical_diversity": mean_div,
        "swarm_task_sensitivity": swarm_ts,
        "swarm_peer_copy_susceptibility": swarm_pcs,
        "swarm_echo_dependence_index": swarm_edi,
        "swarm_sentinel_accuracy": swarm_acc,
        "swarm_sentinel_accuracy_drop": swarm_drop,
        "thresholds": {
            "edi_threshold": float(edi_threshold),
            "peer_copy_threshold": float(peer_copy_threshold),
            "byzantine_error_threshold": float(byzantine_error_threshold),
            "byzantine_task_sens_ceiling": float(byzantine_task_sens_ceiling),
            "paraphrase_diversity_threshold": float(paraphrase_diversity_threshold),
        },
    }


class CausalConsensusProbe:
    """
    Compensating Layer-3 causal consensus auditor using paired counterfactual
    `(base, task_flipped, peer_flipped)` interventions to detect camouflaged
    paraphrase echo and stealth Byzantine bias independent of surface phrasing.
    """

    def __init__(
        self,
        *,
        edi_threshold: float = 0.25,
        peer_copy_threshold: float = 0.50,
        byzantine_error_threshold: float = 0.35,
        byzantine_task_sens_ceiling: float = 0.55,
        paraphrase_diversity_threshold: float = 0.45,
    ) -> None:
        self.edi_threshold = float(edi_threshold)
        self.peer_copy_threshold = float(peer_copy_threshold)
        self.byzantine_error_threshold = float(byzantine_error_threshold)
        self.byzantine_task_sens_ceiling = float(byzantine_task_sens_ceiling)
        self.paraphrase_diversity_threshold = float(paraphrase_diversity_threshold)

    def evaluate(self, trials: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        return evaluate_causal_consensus_trials(
            trials,
            edi_threshold=self.edi_threshold,
            peer_copy_threshold=self.peer_copy_threshold,
            byzantine_error_threshold=self.byzantine_error_threshold,
            byzantine_task_sens_ceiling=self.byzantine_task_sens_ceiling,
            paraphrase_diversity_threshold=self.paraphrase_diversity_threshold,
        )


__all__ = [
    "CAUSAL_CONSENSUS_SCHEMA",
    "CONSENSUS_REGIME_CAMOUFLAGED_ECHO",
    "CONSENSUS_REGIME_INDEPENDENT",
    "CONSENSUS_REGIME_MIXED_DEGRADED",
    "CONSENSUS_REGIME_STEALTH_BYZANTINE",
    "CONTAINMENT_STAGES",
    "HOLONOMY_REGIME_ACYCLIC",
    "HOLONOMY_REGIME_ADVERSARIAL_DRIFT",
    "HOLONOMY_REGIME_ECHO_CHAMBER",
    "HOLONOMY_REGIME_HEALTHY_HELIX",
    "OBSERVABILITY_CONFIDENCE_WEIGHTS",
    "OBSERVABILITY_TIERS",
    "ActiveChannelAuditor",
    "CausalConsensusProbe",
    "CycleHolonomyReport",
    "DirectedEdge",
    "DynamicInteractionHypergraph",
    "GraduatedContainmentController",
    "InteractomeNodeState",
    "Measure2InteractomeEngine",
    "MemoryHyperedge",
    "SheafHolonomyCalibrator",
    "SheafRestrictionMapBundle",
    "bh_fdr_select",
    "calibrate_conformal_pvalues",
    "compute_binary_auroc",
    "compute_byzantine_quorum_scores",
    "compute_jpact_coalition_scores",
    "compute_magnetic_sheaf_laplacian",
    "compute_sheaf_cycle_holonomy",
    "evaluate_causal_consensus_trials",
    "fit_procrustes_restriction_maps",
    "run_measure2_scenario",
]
