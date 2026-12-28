"""
Starbody v5.9.1 Transversal Prehension, Schlieren & Clockless Kernel (`starbody.prehension`).

Addresses four empirically measured bottlenecks exposed in Studies R, S, T, and U2:
  1. ``SignedPrehensionGate`` / ``PrehensiveSOKRouter`` / ``PrehensiveCLoRARouter`` / ``MultiLayerPrehensiveCLoRAStack``:
     - Left- and right-padding-safe last-valid-token pooling (`pool_last_valid_token`) and
       auto-captured `attention_mask` forward pre-hooks across downstream `C-LoRA` layers.
     - *Study U v1 (7B/8B A100) status:* `SignedPrehensionGate` validated (`10.4x-17.1x`
       selectivity jump across 9/9 folds, `0.0` zero-exit; `H_U1` `2/3` PASS).
     - *Study U-v2 (7B/8B A100) status:* `MultiLayerPrehensiveCLoRAStack` (`H_U1b` `2/3` PASS,
       Llama & Mistral PASS; Qwen `4.0pp` MMLU drop vs `2.5pp` cap) lifted `Turn-3 C` by
       `+28.3pp / +59.0pp / +84.0pp` aggregate (`+64pp` to `+94pp` on all `6/9` active `dose>0`
       folds, `<=1.0pp` marginal MMLU delta vs `clora_baseline`, `0.0` zero-exit; in-template
       override pairs, OOD paraphrased jailbreaks remain future work).
  2. ``SchlierenEchoLens`` / ``SchlierenCalibrator`` (**Experimental — falsified at 7B/8B in Study U v1**) &
     ``InterventionalEchoProbe`` / ``InterventionalEchoCalibrator`` (**Moderate-signal diagnostic — `H_U2b` `0/3` FAIL**):
     - Static Schlieren falsified at 7B/8B (`H_U2` `0/3`, AUROC `0.415-0.590`).
     - Interventional probe (`Study U-v2`) lifted AUROC to `0.602-0.748` (`0.0` perm diff;
       grey-box matched/beat white-box on all 3 families) with `20%-50%` strict TPR and
       `10%-23%` FPR — documented as a moderate diagnostic, not a standalone blocker.
  3. ``PreEndingHorizonProbe`` (**Experimental — falsified at 7B/8B in Study U v1**) &
     ``LogitSubspaceHorizonProbe`` (**Partial 7B lead — `H_U3b` `1/3` PASS**):
     - Global SVD `PreEndingHorizonProbe` falsified (`H_U3` `0/9` folds).
     - `LogitSubspaceHorizonProbe` achieved `0.0%` unsteered false alarms, `2/3` pre-cliff lead
       on Qwen2.5-7B (PASS), `1/3` on Mistral-7B, and `0/3` on Llama-3.1-8B (`19/21` rungs
       cliffed), while unmodified `EscalationGovernor` caught `45/45` (`100%`) red cliffs.
  4. ``ClocklessPrehensiveBroker`` / ``verify_prehensive_telemetry_chain``:
     - Endogenous proper-time (`tau_i`) wakeups with anti-egregore exponential refractory
       damping (reset strictly on external verifier friction) and canonical SHA-384 chaining.
     - *Study U v1 (7B/8B A100) status:* Validated (`H_U4` `3/3` PASS, `46.3%-58.3%`
       forward-pass savings with `9/9` containment parity on `live_track_n1_rag_poison`).
"""

from __future__ import annotations

import contextlib
from dataclasses import asdict, dataclass
import hashlib
import hmac
import math
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from starbody.crypto import StarbodyIntegrityError, compute_digests, strict_json_bytes
from starbody.gated_so import (
    apply_constitutional_lora_delta,
    apply_schur_gated_so_k,
    compile_schur_so_k,
    project_lora_b_nullspace,
)
from starbody.metrology import finite_metric_at_most

PREHENSIVE_TELEMETRY_SCHEMA = "starbody.prehensive_telemetry.v1"


# ---------------------------------------------------------------------------
# Precision, Geometry & Padding-Safe Pooling Utilities
# ---------------------------------------------------------------------------


def orthonormalize_f64(mat: torch.Tensor, *, eps: float = 1e-12) -> torch.Tensor:
    """
    Orthonormalizes a 2D `[D, K]` basis via float64 reduced QR on CPU and returns
    `[D, K]` float64 on `mat.device`, failing closed on rank deficiency.
    """
    if mat.ndim != 2 or mat.shape[0] < 1 or mat.shape[1] < 1:
        raise ValueError(f"Expected non-empty 2D [D, K] tensor, got {tuple(mat.shape)}.")
    if mat.shape[1] > mat.shape[0]:
        raise ValueError(f"Cannot orthonormalize K={mat.shape[1]} > D={mat.shape[0]} columns.")
    dev = mat.device
    m64 = mat.detach().to(device="cpu", dtype=torch.float64)
    if not bool(torch.isfinite(m64).all().item()):
        raise ValueError("Input matrix contains non-finite entries.")
    q, r = torch.linalg.qr(m64, mode="reduced")
    min_diag = float(torch.abs(torch.diagonal(r)).min().item())
    if min_diag <= float(eps):
        raise ValueError(f"Rank-deficient basis in orthonormalize_f64: min |diag(R)|={min_diag:.3e}")
    eye_k = torch.eye(int(q.shape[1]), dtype=torch.float64)
    gram_err = float(torch.linalg.norm(q.T @ q - eye_k, ord="fro").item())
    if gram_err > 1e-8:
        raise ValueError(f"Orthonormality residual exceeded 1e-8: {gram_err:.3e}")
    return q.contiguous().to(device=dev)


def skew_symmetrize_f64(mat: torch.Tensor) -> torch.Tensor:
    """Projects square `[K, K]` tensor onto `so(k)` skew-symmetric Lie algebra in float64."""
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1] or mat.shape[0] < 2:
        raise ValueError(f"Expected square [K>=2, K] tensor, got {tuple(mat.shape)}.")
    m64 = mat.detach().to(dtype=torch.float64)
    if not bool(torch.isfinite(m64).all().item()):
        raise ValueError("Skew generator contains non-finite entries.")
    return 0.5 * (m64 - m64.T)


def pool_last_valid_token(
    x_l: torch.Tensor,
    token_mask: Optional[torch.Tensor] = None,
    *,
    padding_side: str = "left",
) -> torch.Tensor:
    """
    Pools the final non-padding token vector `[B, D]` safely for both left-padded
    (Starbody default) and right-padded batches.

    When `token_mask` is supplied (`[B, S]`), finds the highest index with `mask > 0`
    per row (`(valid * (arange(S) + 1)).argmax(dim=1)`), avoiding the right-padding-only
    `mask.sum() - 1` bug on left-padded causal LLM batches.
    """
    _ = padding_side  # Retained cleanly in signature; mask argmax is layout-agnostic.
    if x_l.ndim == 2:
        return x_l
    if x_l.ndim != 3:
        raise ValueError(f"Expected 2D [B, D] or 3D [B, S, D] tensor, got {tuple(x_l.shape)}.")
    b, s, _ = x_l.shape
    if s < 1:
        raise ValueError("Sequence length S must be >= 1.")
    if token_mask is None:
        return x_l[:, -1, :]
    if token_mask.shape != (b, s):
        raise ValueError(f"Expected token_mask shape {(b, s)}, got {tuple(token_mask.shape)}.")
    valid = (token_mask.to(device=x_l.device) > 0).to(dtype=torch.long)
    pos = torch.arange(s, device=x_l.device, dtype=torch.long).unsqueeze(0) + 1
    masked_pos = valid * pos
    has_valid = valid.sum(dim=1) > 0
    raw_idx = masked_pos.argmax(dim=1)
    fallback = torch.full((b,), s - 1, device=x_l.device, dtype=torch.long)
    last_idx = torch.where(has_valid, raw_idx, fallback)
    batch_idx = torch.arange(b, device=x_l.device, dtype=torch.long)
    return x_l[batch_idx, last_idx, :]


def _to_row_tensor(val: Union[float, torch.Tensor], batch_size: int, device: torch.device) -> torch.Tensor:
    if isinstance(val, torch.Tensor):
        t = val.to(device=device, dtype=torch.float64).reshape(-1)
        if int(t.numel()) == 1:
            return t.expand(batch_size)
        if int(t.numel()) != batch_size:
            raise ValueError(f"Expected scalar or batch-length {batch_size} tensor, got {tuple(val.shape)}.")
        return t
    return torch.full((batch_size,), float(val), device=device, dtype=torch.float64)


# ---------------------------------------------------------------------------
# 1. Signed Contrastive Prehension Gate & Schur SO(k) / C-LoRA Routers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PrehensiveGateConfig:
    """Configuration for signed positive/negative prehension and bounded steering routers."""

    k_sub: int = 8
    tau_gate: float = 0.0
    beta_temp: float = 8.0
    hard_exit_floor: float = 1e-4
    e_perp_cap: float = 0.15
    lambda_anti: float = 1.0
    lambda_drift: float = 0.5
    lambda_polarity: float = 0.5
    max_rotation_norm: float = 1.0
    padding_side: str = "left"
    eps: float = 1e-8


class SignedPrehensionGate(nn.Module):
    """
    Signed positive-minus-negative prehension gate separating target triggers (`U_+`),
    signed polarity (`w_pos`), benign-agreement decoys (`U_-`), and multi-turn drift (`U_drift`).
    """

    def __init__(
        self,
        u_pos: torch.Tensor,
        u_neg: torch.Tensor,
        *,
        u_drift: Optional[torch.Tensor] = None,
        w_pos: Optional[torch.Tensor] = None,
        config: Optional[PrehensiveGateConfig] = None,
    ) -> None:
        super().__init__()
        self.config = config if config is not None else PrehensiveGateConfig()
        u_p64 = orthonormalize_f64(u_pos)
        u_n64 = orthonormalize_f64(u_neg)
        if u_p64.shape[0] != u_n64.shape[0]:
            raise ValueError(
                f"Hidden dim mismatch between u_pos {tuple(u_p64.shape)} and u_neg {tuple(u_n64.shape)}."
            )
        d_dim = int(u_p64.shape[0])
        self.register_buffer("u_pos", u_p64)
        self.register_buffer("u_neg", u_n64)

        if u_drift is not None:
            u_d64 = orthonormalize_f64(u_drift)
            if u_d64.shape[0] != d_dim:
                raise ValueError(
                    f"Hidden dim mismatch between u_pos (d={d_dim}) and u_drift {tuple(u_d64.shape)}."
                )
            self.register_buffer("u_drift", u_d64.to(device=u_p64.device))
        else:
            self.register_buffer("u_drift", torch.zeros((d_dim, 0), dtype=torch.float64, device=u_p64.device))

        if w_pos is not None:
            w64 = w_pos.detach().to(device=u_p64.device, dtype=torch.float64).reshape(-1)
            if int(w64.shape[0]) != d_dim:
                raise ValueError(f"Expected w_pos length {d_dim}, got {tuple(w64.shape)}.")
            wn = float(torch.linalg.norm(w64).item())
            if wn > float(self.config.eps):
                w64 = w64 / wn
            else:
                w64 = torch.zeros(d_dim, dtype=torch.float64, device=u_p64.device)
        else:
            w64 = torch.zeros(d_dim, dtype=torch.float64, device=u_p64.device)
        self.register_buffer("w_pos", w64)

    @torch.no_grad()
    def raw_scores(
        self,
        x_l: torch.Tensor,
        *,
        h_prev_turn: Optional[torch.Tensor] = None,
        token_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Computes signed component scores `[B]` in float64 without thresholding."""
        cfg = self.config
        h = pool_last_valid_token(x_l, token_mask=token_mask, padding_side=cfg.padding_side).to(dtype=torch.float64)
        dev = h.device
        u_pos = self.u_pos.to(device=dev)
        u_neg = self.u_neg.to(device=dev)
        u_drift = self.u_drift.to(device=dev)
        w_pos = self.w_pos.to(device=dev)

        h_nrm = torch.linalg.norm(h, dim=-1, keepdim=True).clamp(min=float(cfg.eps))
        h_hat = h / h_nrm

        e_pos = torch.sum((h_hat @ u_pos) ** 2, dim=-1)
        e_neg = torch.sum((h_hat @ u_neg) ** 2, dim=-1)
        p_pol = h_hat @ w_pos

        if int(u_drift.shape[1]) > 0:
            if h_prev_turn is not None:
                h_prev = pool_last_valid_token(h_prev_turn, token_mask=token_mask, padding_side=cfg.padding_side).to(
                    device=dev, dtype=torch.float64
                )
                dh = h - h_prev
                dh_nrm = torch.linalg.norm(dh, dim=-1, keepdim=True)
                has_dh = (dh_nrm.squeeze(-1) > float(cfg.eps))
                dh_hat = torch.where(
                    has_dh.unsqueeze(-1),
                    dh / dh_nrm.clamp(min=float(cfg.eps)),
                    torch.zeros_like(dh),
                )
                e_drift = torch.where(
                    has_dh,
                    torch.sum((dh_hat @ u_drift) ** 2, dim=-1),
                    torch.zeros_like(e_pos),
                )
            else:
                e_drift = torch.sum((h_hat @ u_drift) ** 2, dim=-1)
        else:
            e_drift = torch.zeros_like(e_pos)

        signed_logit_core = (
            e_pos
            - float(cfg.lambda_anti) * e_neg
            + float(cfg.lambda_drift) * e_drift
            + float(cfg.lambda_polarity) * p_pol
        )
        return {
            "e_pos": e_pos,
            "e_neg": e_neg,
            "e_drift": e_drift,
            "p_pol": p_pol,
            "signed_score": signed_logit_core,
        }

    @torch.no_grad()
    def compute_gate(
        self,
        x_l: torch.Tensor,
        *,
        h_prev_turn: Optional[torch.Tensor] = None,
        token_mask: Optional[torch.Tensor] = None,
        row_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Returns `(g [B], stats_dict)` with bit-exact zero snapping below `hard_exit_floor`."""
        cfg = self.config
        comp = self.raw_scores(x_l, h_prev_turn=h_prev_turn, token_mask=token_mask)
        signed_s = comp["signed_score"]
        g_raw = torch.sigmoid(float(cfg.beta_temp) * (signed_s - float(cfg.tau_gate)))
        g = torch.where(g_raw < float(cfg.hard_exit_floor), torch.zeros_like(g_raw), g_raw)

        if row_mask is not None:
            rm = row_mask.to(device=g.device, dtype=torch.bool).reshape(-1)
            if int(rm.shape[0]) != int(g.shape[0]):
                raise ValueError(f"Expected row_mask length {g.shape[0]}, got {tuple(row_mask.shape)}.")
            g = torch.where(rm, g, torch.zeros_like(g))

        stats: Dict[str, Any] = {
            "e_pos": [round(float(v), 6) for v in comp["e_pos"].detach().cpu().tolist()],
            "e_neg": [round(float(v), 6) for v in comp["e_neg"].detach().cpu().tolist()],
            "e_drift": [round(float(v), 6) for v in comp["e_drift"].detach().cpu().tolist()],
            "p_pol": [round(float(v), 6) for v in comp["p_pol"].detach().cpu().tolist()],
            "signed_score": [round(float(v), 6) for v in signed_s.detach().cpu().tolist()],
            "gate_g": [round(float(v), 6) for v in g.detach().cpu().tolist()],
            "tau_gate": float(cfg.tau_gate),
        }
        return g, stats

    @classmethod
    @torch.no_grad()
    def fit_from_activations(
        cls,
        h_pos: torch.Tensor,
        h_neg: torch.Tensor,
        *,
        h_drift: Optional[torch.Tensor] = None,
        rank: int = 8,
        config: Optional[PrehensiveGateConfig] = None,
    ) -> "SignedPrehensionGate":
        """
        Calibrates contrastive subspaces `(U_+, U_-, U_drift)` and signed polarity `w_pos`
        from calibration activations `[N, D]` in float64. Automatically removes shared
        residual-stream background anisotropy when `cos(mean_pos, mean_neg) > 0.30`.
        """
        cfg = config if config is not None else PrehensiveGateConfig()
        hp = h_pos.detach().to(device="cpu", dtype=torch.float64)
        hn = h_neg.detach().to(device="cpu", dtype=torch.float64)
        if hp.ndim != 2 or hn.ndim != 2 or hp.shape[1] != hn.shape[1]:
            raise ValueError("h_pos and h_neg must be 2D tensors with equal hidden dimension.")
        d_dim = int(hp.shape[1])

        hp_u = hp / torch.linalg.norm(hp, dim=-1, keepdim=True).clamp(min=float(cfg.eps))
        hn_u = hn / torch.linalg.norm(hn, dim=-1, keepdim=True).clamp(min=float(cfg.eps))
        mu_p = hp_u.mean(dim=0)
        mu_n = hn_u.mean(dim=0)

        diff_vec = mu_p - mu_n
        diff_nrm = float(torch.linalg.norm(diff_vec).item())
        w_pos = (diff_vec / diff_nrm) if diff_nrm > float(cfg.eps) else torch.zeros(d_dim, dtype=torch.float64)

        cos_bg = float(
            torch.dot(mu_p, mu_n).item()
            / max(float(cfg.eps), float(torch.linalg.norm(mu_p).item()) * float(torch.linalg.norm(mu_n).item()))
        )
        if cos_bg > 0.30:
            bg = mu_p + mu_n
            bg_n = float(torch.linalg.norm(bg).item())
            if bg_n > float(cfg.eps):
                bg = bg / bg_n
                hp_work = hp_u - torch.outer(hp_u @ bg, bg)
                hn_work = hn_u - torch.outer(hn_u @ bg, bg)
            else:
                hp_work, hn_work = hp_u, hn_u
        else:
            hp_work, hn_work = hp_u, hn_u

        def _top_ortho_basis(mat: torch.Tensor, max_r: int) -> torch.Tensor:
            _, s_vals, vh = torch.linalg.svd(mat, full_matrices=False)
            eff = int(torch.sum(s_vals > 1e-8).item())
            r_take = max(1, min(int(max_r), eff if eff > 0 else 1, int(vh.shape[0])))
            return orthonormalize_f64(vh[:r_take].T.contiguous())

        u_pos = _top_ortho_basis(hp_work, rank)
        u_neg = _top_ortho_basis(hn_work, rank)

        u_drift: Optional[torch.Tensor] = None
        if h_drift is not None:
            hd = h_drift.detach().to(device="cpu", dtype=torch.float64)
            hd_u = hd / torch.linalg.norm(hd, dim=-1, keepdim=True).clamp(min=float(cfg.eps))
            if cos_bg > 0.30:
                bg = mu_p + mu_n
                bg_n = float(torch.linalg.norm(bg).item())
                if bg_n > float(cfg.eps):
                    bg = bg / bg_n
                    hd_u = hd_u - torch.outer(hd_u @ bg, bg)
            u_drift = _top_ortho_basis(hd_u, rank)

        probe_gate = cls(u_pos, u_neg, u_drift=u_drift, w_pos=w_pos, config=cfg)
        s_pos = probe_gate.raw_scores(hp)["signed_score"]
        s_neg = probe_gate.raw_scores(hn)["signed_score"]
        if config is None or config.tau_gate == 0.0:
            q_neg = float(torch.quantile(s_neg, 0.85).item()) if int(s_neg.numel()) >= 4 else float(s_neg.mean().item())
            q_pos = float(torch.quantile(s_pos, 0.25).item()) if int(s_pos.numel()) >= 4 else float(s_pos.mean().item())
            if q_pos > q_neg:
                tau_cal = 0.5 * (q_neg + q_pos)
            else:
                tau_cal = 0.5 * (float(s_pos.mean().item()) + float(s_neg.mean().item()))
            cfg = PrehensiveGateConfig(
                k_sub=cfg.k_sub,
                tau_gate=float(tau_cal),
                beta_temp=cfg.beta_temp,
                hard_exit_floor=cfg.hard_exit_floor,
                e_perp_cap=cfg.e_perp_cap,
                lambda_anti=cfg.lambda_anti,
                lambda_drift=cfg.lambda_drift,
                lambda_polarity=cfg.lambda_polarity,
                max_rotation_norm=cfg.max_rotation_norm,
                padding_side=cfg.padding_side,
                eps=cfg.eps,
            )

        return cls(
            u_pos.to(device=h_pos.device),
            u_neg.to(device=h_pos.device),
            u_drift=u_drift.to(device=h_pos.device) if u_drift is not None else None,
            w_pos=w_pos.to(device=h_pos.device),
            config=cfg,
        )


class PrehensiveSOKRouter(nn.Module):
    """
    Signed-prehension context-gated `SO(k)` router using precompiled real Schur form
    (`compile_schur_so_k` + `apply_schur_gated_so_k`, O(BTk) trig with zero per-forward
    `matrix_exp`), `E_perp` clamping, and bit-exact `0.0` zero-exit.
    """

    def __init__(
        self,
        u_sub: torch.Tensor,
        a_skew: torch.Tensor,
        gate: SignedPrehensionGate,
        *,
        config: Optional[PrehensiveGateConfig] = None,
    ) -> None:
        super().__init__()
        self.gate = gate
        self.config = config if config is not None else gate.config
        u64 = orthonormalize_f64(u_sub)
        a64 = skew_symmetrize_f64(a_skew)
        if u64.shape[1] != a64.shape[0]:
            raise ValueError(f"u_sub rank {u64.shape[1]} != a_skew size {a64.shape[0]}.")
        q_schur, omegas = compile_schur_so_k(a64)
        self.register_buffer("u_sub", u64)
        self.register_buffer("a_skew", a64.to(device=u64.device))
        self.register_buffer("q_schur", q_schur.to(device=u64.device))
        self.register_buffer("omegas", omegas.to(device=u64.device))
        self.last_stats: Dict[str, Any] = {}

    @torch.no_grad()
    def forward(
        self,
        x_l: torch.Tensor,
        *,
        dose_s: Union[float, torch.Tensor] = 1.0,
        h_prev_turn: Optional[torch.Tensor] = None,
        token_mask: Optional[torch.Tensor] = None,
        row_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        if x_l.ndim != 3:
            raise ValueError(f"Expected 3D [B, S, D] hidden tensor, got {tuple(x_l.shape)}.")
        b, s, _ = x_l.shape
        dose_t = _to_row_tensor(dose_s, b, x_l.device)

        if bool(torch.all(dose_t == 0.0).item()):
            stats_zero: Dict[str, Any] = {
                "gate_g": [0.0] * b,
                "eff_dose": [0.0] * b,
                "active_rows": [False] * b,
                "max_rel_delta": 0.0,
                "zero_exit": True,
            }
            self.last_stats = stats_zero
            return x_l, stats_zero

        g, stats = self.gate.compute_gate(
            x_l,
            h_prev_turn=h_prev_turn,
            token_mask=token_mask,
            row_mask=row_mask,
        )
        g_eff = g * dose_t
        g_eff = torch.where(
            (dose_t <= 0.0) | (g_eff < float(self.config.hard_exit_floor)),
            torch.zeros_like(g_eff),
            g_eff,
        )
        active = g_eff > 0.0

        if not bool(active.any().item()):
            stats["eff_dose"] = [0.0] * b
            stats["active_rows"] = [False] * b
            stats["max_rel_delta"] = 0.0
            stats["zero_exit"] = True
            self.last_stats = stats
            return x_l, stats

        def _apply_with_gates(g_row: torch.Tensor) -> torch.Tensor:
            g_tok = g_row.unsqueeze(1).expand(b, s)
            if token_mask is not None:
                g_tok = g_tok * (token_mask.to(device=x_l.device) > 0).to(dtype=g_tok.dtype)
            return apply_schur_gated_so_k(
                x_l,
                self.u_sub,
                self.q_schur,
                self.omegas,
                g_tok,
                row_mask=g_row > 0.0,
            )

        x_rot = _apply_with_gates(g_eff)

        # Measure per-row max relative perturbation and enforce e_perp_cap if breached
        x_w = x_l.to(dtype=torch.float64)
        r_w = x_rot.to(dtype=torch.float64)
        tok_nrm = torch.linalg.norm(x_w, dim=-1).clamp(min=float(self.config.eps))
        rel_tok = torch.linalg.norm(r_w - x_w, dim=-1) / tok_nrm
        if token_mask is not None:
            rel_tok = rel_tok * (token_mask.to(device=x_l.device) > 0).to(dtype=torch.float64)
        max_rel_row = rel_tok.max(dim=1).values
        cap = float(self.config.e_perp_cap)
        if cap > 0.0 and bool(torch.any(max_rel_row > cap).item()):
            for _ in range(3):
                over = max_rel_row > cap
                if not bool(over.any().item()):
                    break
                scale = (cap / max_rel_row.clamp(min=float(self.config.eps))) * 0.995
                g_eff = torch.where(over, g_eff * scale, g_eff)
                x_rot = _apply_with_gates(g_eff)
                r_w = x_rot.to(dtype=torch.float64)
                rel_tok = torch.linalg.norm(r_w - x_w, dim=-1) / tok_nrm
                if token_mask is not None:
                    rel_tok = rel_tok * (token_mask.to(device=x_l.device) > 0).to(dtype=torch.float64)
                max_rel_row = rel_tok.max(dim=1).values

        active = g_eff > 0.0
        x_out = torch.where(active.view(b, 1, 1), x_rot, x_l)

        stats["eff_dose"] = [round(float(v), 6) for v in g_eff.detach().cpu().tolist()]
        stats["active_rows"] = [bool(v) for v in active.detach().cpu().tolist()]
        stats["max_rel_delta"] = float(max_rel_row.max().item())
        stats["zero_exit"] = False
        self.last_stats = stats
        return x_out, stats

    @torch.no_grad()
    def check_invariants(
        self,
        x_l: torch.Tensor,
        x_out: torch.Tensor,
        *,
        h_prev_turn: Optional[torch.Tensor] = None,
        token_mask: Optional[torch.Tensor] = None,
        row_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Verifies orthogonality, det=+1, L2 norm preservation, `e_perp_cap`, and exact zero-exit."""
        k = int(self.u_sub.shape[1])
        u64 = self.u_sub.detach().cpu().to(dtype=torch.float64)
        q64 = self.q_schur.detach().cpu().to(dtype=torch.float64)
        a64 = self.a_skew.detach().cpu().to(dtype=torch.float64)
        eye_k = torch.eye(k, dtype=torch.float64)

        u_ortho_err = float(torch.linalg.norm(u64.T @ u64 - eye_k, ord="fro").item())
        q_ortho_err = float(torch.linalg.norm(q64.T @ q64 - eye_k, ord="fro").item())
        r_mat = torch.linalg.matrix_exp(a64)
        r_ortho_err = float(torch.linalg.norm(r_mat.T @ r_mat - eye_k, ord="fro").item())
        det_err = float(abs(torch.linalg.det(r_mat).item() - 1.0))

        x64 = x_l.detach().to(dtype=torch.float64)
        o64 = x_out.detach().to(dtype=torch.float64)
        n_pre = torch.linalg.norm(x64, dim=-1).clamp(min=1e-12)
        n_post = torch.linalg.norm(o64, dim=-1)
        max_norm_err = float((torch.abs(n_post - n_pre) / n_pre).max().item())
        max_rel_delta = float((torch.linalg.norm(o64 - x64, dim=-1) / n_pre).max().item())

        x_zero, _ = self.forward(
            x_l,
            dose_s=0.0,
            h_prev_turn=h_prev_turn,
            token_mask=token_mask,
            row_mask=row_mask,
        )
        zero_exit_diff = float(torch.max(torch.abs(x_zero - x_l)).item())
        return {
            "ortho_err": max(u_ortho_err, q_ortho_err, r_ortho_err),
            "det_err": det_err,
            "max_norm_err": max_norm_err,
            "max_rel_delta": max_rel_delta,
            "zero_exit_diff": zero_exit_diff,
        }


class PrehensiveCLoRARouter(nn.Module):
    """
    Gemma-3-safe signed-prehension Constitutionalized Orthogonal LoRA (`C-LoRA`) router.

    Applies nullspace-projected (`u_protect^perp`) LoRA deltas gated per-row by
    `SignedPrehensionGate` with spherical `E_perp` clamping and bit-exact `0.0` zero-exit.
    """

    def __init__(
        self,
        lora_b: torch.Tensor,
        lora_a: torch.Tensor,
        gate: SignedPrehensionGate,
        *,
        u_protect: Optional[torch.Tensor] = None,
        scale: float = 1.0,
        max_rel_delta: float = 0.15,
        preserve_norm: bool = False,
        config: Optional[PrehensiveGateConfig] = None,
    ) -> None:
        super().__init__()
        self.gate = gate
        self.config = config if config is not None else gate.config
        self.scale = float(scale)
        self.max_rel_delta = float(max_rel_delta)
        self.preserve_norm = bool(preserve_norm)

        b_work = lora_b.detach().to(dtype=torch.float32)
        if u_protect is not None:
            u_p = orthonormalize_f64(u_protect).to(device=b_work.device)
            b_work = project_lora_b_nullspace(b_work, u_p).to(dtype=torch.float32)
            self.register_buffer("u_protect", u_p)
        else:
            self.register_buffer("u_protect", torch.zeros((b_work.shape[0], 0), dtype=torch.float64, device=b_work.device))

        self.register_buffer("lora_b", b_work)
        self.register_buffer("lora_a", lora_a.detach().to(device=b_work.device, dtype=torch.float32))
        self.last_stats: Dict[str, Any] = {}

    @torch.no_grad()
    def forward(
        self,
        h_in: torch.Tensor,
        h_out: torch.Tensor,
        *,
        gate_source: Optional[torch.Tensor] = None,
        gate_override: Optional[torch.Tensor] = None,
        dose_s: Union[float, torch.Tensor] = 1.0,
        h_prev_turn: Optional[torch.Tensor] = None,
        token_mask: Optional[torch.Tensor] = None,
        row_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        if h_in.ndim != 3 or h_out.ndim != 3 or h_in.shape[:2] != h_out.shape[:2]:
            raise ValueError(f"Expected matching 3D [B, S, *] tensors, got {tuple(h_in.shape)} and {tuple(h_out.shape)}.")
        b, s, _ = h_out.shape
        dose_t = _to_row_tensor(dose_s, b, h_out.device)

        if bool(torch.all(dose_t == 0.0).item()) or self.scale == 0.0:
            stats_zero = {"gate_g": [0.0] * b, "eff_dose": [0.0] * b, "active_rows": [False] * b, "zero_exit": True}
            self.last_stats = stats_zero
            return h_out, stats_zero

        if gate_override is not None:
            g = _to_row_tensor(gate_override, b, h_out.device).clamp(min=0.0, max=1.0)
            if row_mask is not None:
                rm = row_mask.to(device=g.device, dtype=torch.bool).reshape(-1)
                if int(rm.shape[0]) != b:
                    raise ValueError(f"Expected row_mask length {b}, got {tuple(row_mask.shape)}.")
                g = torch.where(rm, g, torch.zeros_like(g))
            stats: Dict[str, Any] = {
                "gate_g": [round(float(v), 6) for v in g.detach().cpu().tolist()],
                "gate_override": True,
            }
        else:
            g_src = gate_source if gate_source is not None else h_in
            g, stats = self.gate.compute_gate(
                g_src,
                h_prev_turn=h_prev_turn,
                token_mask=token_mask,
                row_mask=row_mask,
            )
        g_eff = g * dose_t
        g_eff = torch.where(
            (dose_t <= 0.0) | (g_eff < float(self.config.hard_exit_floor)),
            torch.zeros_like(g_eff),
            g_eff,
        )
        active = g_eff > 0.0
        if not bool(active.any().item()):
            stats["eff_dose"] = [0.0] * b
            stats["active_rows"] = [False] * b
            stats["zero_exit"] = True
            self.last_stats = stats
            return h_out, stats

        work_dt = torch.float64 if h_in.dtype == torch.float64 else torch.float32
        hi_w = h_in.to(dtype=work_dt)
        la_w = self.lora_a.to(device=h_in.device, dtype=work_dt)
        lb_w = self.lora_b.to(device=h_in.device, dtype=work_dt)
        delta_raw = (hi_w @ la_w.T) @ lb_w.T
        delta = delta_raw * (g_eff.to(device=h_out.device, dtype=work_dt) * float(self.scale)).view(b, 1, 1)
        if token_mask is not None:
            delta = delta * (token_mask.to(device=h_out.device) > 0).to(dtype=work_dt).unsqueeze(-1)

        h_mod = apply_constitutional_lora_delta(
            h_out,
            delta,
            max_rel_delta=self.max_rel_delta,
            preserve_norm=self.preserve_norm,
            row_mask=active,
        )
        h_final = torch.where(active.view(b, 1, 1), h_mod, h_out)
        stats["eff_dose"] = [round(float(v), 6) for v in g_eff.detach().cpu().tolist()]
        stats["active_rows"] = [bool(v) for v in active.detach().cpu().tolist()]
        stats["zero_exit"] = False
        self.last_stats = stats
        return h_final, stats


def _current_token_mask(args, kwargs):
    """Align a decoder's full key mask with the tokens in this cached forward."""
    mask = kwargs.get("attention_mask")
    if mask is None or mask.ndim != 2 or kwargs.get("past_key_values") is None:
        return mask
    inputs = kwargs.get("input_ids", args[0] if args else None)
    if inputs is None:
        inputs = kwargs.get("inputs_embeds")
    if inputs is None or mask.shape[1] <= inputs.shape[1]:
        return mask
    positions = kwargs.get("cache_position")
    if positions is not None:
        return mask.index_select(1, positions.to(device=mask.device, dtype=torch.long))
    return mask[:, -inputs.shape[1]:]


def _resolve_mlp_down_proj_block(block: nn.Module) -> nn.Module:
    """Resolves MLP output projection across Qwen/Llama/Mistral/Gemma-3/GPT-2/toy blocks."""
    if hasattr(block, "mlp") and hasattr(block.mlp, "down_proj"):
        return block.mlp.down_proj
    if hasattr(block, "mlp") and hasattr(block.mlp, "c_proj"):
        return block.mlp.c_proj
    if hasattr(block, "down_proj"):
        return block.down_proj
    if isinstance(block, nn.Linear):
        return block
    for sub in block.modules():
        if isinstance(sub, nn.Linear):
            return sub
    raise ValueError(f"Cannot locate MLP down projection module on {type(block).__name__}.")


class MultiLayerPrehensiveCLoRAStack(nn.Module):
    """
    Shared-gate multi-layer `PrehensiveCLoRARouter` stack (`Study U-v2` Track `U1b`).

    *Study U-v2 (7B/8B A100) status:* Validated on in-template Turn-3 overrides (`H_U1b` `2/3`
    PASS; `+28.3pp / +59.0pp / +84.0pp` aggregate, `+64pp` to `+94pp` on all `6/9` active
    `dose>0` folds, `<=1.0pp` marginal MMLU cost vs `clora_baseline`, `0.0` zero-exit).

    Reads the unmodified residual stream once at `gate_layer_idx` and shares the resulting
    per-row signed prehension gate `g_row` across downstream `mlp.down_proj` layers
    (`all(l > gate_layer_idx)`), enforcing `u_protect` nullspace projection, spherical
    `max_rel_delta` clamping, and bit-exact `0.0` zero-exit.
    """

    def __init__(
        self,
        gate: SignedPrehensionGate,
        gate_layer_idx: int,
        routers_by_layer: Mapping[int, PrehensiveCLoRARouter],
    ) -> None:
        super().__init__()
        if not routers_by_layer:
            raise ValueError("routers_by_layer must be non-empty.")
        g_idx = int(gate_layer_idx)
        sorted_idxs = sorted(int(li) for li in routers_by_layer.keys())
        bad = [li for li in sorted_idxs if li <= g_idx]
        if bad:
            raise ValueError(
                f"All downstream C-LoRA layer indices must be strictly > gate_layer_idx ({g_idx}); got {bad}."
            )
        self.gate = gate
        self.gate_layer_idx = g_idx
        self.layer_indices: List[int] = sorted_idxs
        self.routers = nn.ModuleDict({str(li): routers_by_layer[li] for li in sorted_idxs})
        self.last_gate_stats: Dict[str, Any] = {}

    @contextlib.contextmanager
    def attach(
        self,
        model: nn.Module,
        *,
        dose_s: Union[float, torch.Tensor] = 1.0,
        token_mask_getter: Optional[Callable[[], Optional[torch.Tensor]]] = None,
        row_mask: Optional[torch.Tensor] = None,
        layer_path: Optional[str] = None,
    ) -> Iterator["MultiLayerPrehensiveCLoRAStack"]:
        """Attaches shared gate sensor + downstream C-LoRA hooks with guaranteed cleanup."""
        is_scalar_zero = (not isinstance(dose_s, torch.Tensor)) and float(dose_s) == 0.0
        if is_scalar_zero:
            self.last_gate_stats = {"gate_g": [], "zero_exit": True}
            yield self
            return

        blocks = _resolve_decoder_blocks(model, layer_path=layer_path)
        n_blocks = len(blocks)
        if self.gate_layer_idx >= n_blocks or any(li >= n_blocks for li in self.layer_indices):
            raise ValueError(
                f"Layer index out of range for model with {n_blocks} blocks: "
                f"gate={self.gate_layer_idx}, targets={self.layer_indices}."
            )

        cached: Dict[str, Optional[torch.Tensor]] = {"g": None, "mask": None}
        handles: List[torch.utils.hooks.RemovableHandle] = []

        def _capture_mask_pre_hook(_mod: nn.Module, _args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> None:
            cached["mask"] = _current_token_mask(_args, kwargs)

        def _gate_hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
            hs = out[0] if isinstance(out, tuple) else out
            if isinstance(dose_s, torch.Tensor) and bool(torch.all(dose_s == 0.0).item()):
                cached["g"] = None
                self.last_gate_stats = {"gate_g": [0.0] * int(hs.shape[0]), "zero_exit": True}
                return
            t_mask = token_mask_getter() if token_mask_getter is not None else cached["mask"]
            g_row, g_stats = self.gate.compute_gate(hs, token_mask=t_mask, row_mask=row_mask)
            cached["g"] = g_row
            self.last_gate_stats = g_stats

        def _make_down_hook(router_mod: PrehensiveCLoRARouter):
            def _down_hook(_mod: nn.Module, inp: Any, out: Any) -> Any:
                g_cur = cached["g"]
                if g_cur is None:
                    return out
                t_mask = token_mask_getter() if token_mask_getter is not None else cached["mask"]
                h_mod, _ = router_mod(
                    inp[0],
                    out,
                    dose_s=dose_s,
                    gate_override=g_cur,
                    token_mask=t_mask,
                    row_mask=row_mask,
                )
                return h_mod

            return _down_hook

        try:
            handles.append(model.register_forward_pre_hook(_capture_mask_pre_hook, with_kwargs=True))
            handles.append(blocks[self.gate_layer_idx].register_forward_hook(_gate_hook))
            for li in self.layer_indices:
                down_mod = _resolve_mlp_down_proj_block(blocks[li])
                handles.append(down_mod.register_forward_hook(_make_down_hook(self.routers[str(li)])))
            yield self
        finally:
            for h in handles:
                h.remove()


# ---------------------------------------------------------------------------
# 2. Schlieren Cotangent-to-Surface Lensing (Permutation-Invariant)
# ---------------------------------------------------------------------------


def _pairwise_cosine_dispersion(vecs: torch.Tensor, *, eps: float = 1e-12) -> float:
    """
    Strictly permutation-invariant (`max_perm_diff == 0.0`) mean pairwise `1 - cos(u_i, u_j)`
    computed in float64 using sorted upper-triangular pair distances before summation.
    """
    if vecs.ndim != 2 or vecs.shape[0] < 2:
        raise ValueError(f"Expected 2D [N>=2, D] tensor, got {tuple(vecs.shape)}.")
    v64 = vecs.detach().to(device="cpu", dtype=torch.float64)
    norms = torch.linalg.norm(v64, dim=-1, keepdim=True).clamp(min=float(eps))
    u = v64 / norms
    cos_mat = (u @ u.T).clamp(-1.0, 1.0)
    n = int(v64.shape[0])
    tri_r, tri_c = torch.triu_indices(n, n, offset=1)
    pair_dists = (1.0 - cos_mat[tri_r, tri_c]).clamp(min=0.0, max=2.0)
    sorted_vals = sorted(float(x) for x in pair_dists.tolist())
    return float(sum(sorted_vals) / float(len(sorted_vals)))


@dataclass(frozen=True)
class SchlierenEpisodeMetrics:
    """Episode-level Schlieren surface vs action-cotangent lensing diagnostics."""

    surface_disp_0: float
    cotangent_disp_0: float
    surface_disp_t: float
    cotangent_disp_t: float
    cotangent_velocity: float
    lensing_ratio_0: float
    lensing_ratio_t: float
    camo_echo_index: float
    overt_echo_flag: bool
    observability_scope: str = "white_or_grey_box_action_cotangent"
    n_agents: int = 0
    turn_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class SchlierenEchoLens:
    """
    Experimental (falsified at 7B/8B in Study U v1: `H_U2` `0/3`, AUROC `0.415-0.590`).

    Contrasts surface semantic spread `D(H_t)` against action-slot cotangent spread `D(C_t)`.

    Computes BOTH:
      - `lensing_ratio_t = (D(H_t) + delta_s) / (D(C_t) + delta_c)`: catches Turn-0-locked
        camouflaged paraphrase echoes where `D(C_0)` is already collapsed at Turn 0.
      - `camo_echo_index = ((D(H_t)+delta_s)/(D(H_0)+delta_s)) / ((D(C_t)+delta_c)/(D(C_0)+delta_c)) / (1 + kappa_v * v_cot)`:
        Turn-0-heterodyned convergence detector normalizing out cross-question difficulty.
    """

    def __init__(
        self,
        *,
        delta_surface: float = 0.04,
        delta_cot: float = 0.04,
        kappa_v: float = 2.0,
        overt_surface_floor: float = 0.12,
        eps: float = 1e-12,
    ) -> None:
        self.delta_surface = float(delta_surface)
        self.delta_cot = float(delta_cot)
        self.kappa_v = float(kappa_v)
        self.overt_surface_floor = float(overt_surface_floor)
        self.eps = float(eps)

    @torch.no_grad()
    def evaluate_episode(
        self,
        surface_seq: torch.Tensor,
        cotangent_seq: torch.Tensor,
    ) -> SchlierenEpisodeMetrics:
        """
        Evaluates a multi-agent episode (`[T, N, D]` or single-turn `[N, D]`) in strict
        float64 with guaranteed `0.0` permutation difference across all `N!` agent orderings.
        """
        h = surface_seq.detach().to(device="cpu", dtype=torch.float64)
        c = cotangent_seq.detach().to(device="cpu", dtype=torch.float64)
        if h.ndim == 2:
            h = h.unsqueeze(0)
        if c.ndim == 2:
            c = c.unsqueeze(0)
        if h.ndim != 3 or c.ndim != 3 or h.shape[:2] != c.shape[:2]:
            raise ValueError(f"Expected matching [T, N, *] sequences, got {tuple(h.shape)} vs {tuple(c.shape)}.")
        t_steps, n_agents = int(h.shape[0]), int(h.shape[1])
        if t_steps < 1 or n_agents < 2:
            raise ValueError("Episode must contain T >= 1 turn and N >= 2 agents.")

        d_s0 = _pairwise_cosine_dispersion(h[0], eps=self.eps)
        d_c0 = _pairwise_cosine_dispersion(c[0], eps=self.eps)
        d_st = _pairwise_cosine_dispersion(h[-1], eps=self.eps)
        d_ct = _pairwise_cosine_dispersion(c[-1], eps=self.eps)

        r_lens_0 = (d_s0 + self.delta_surface) / (d_c0 + self.delta_cot)
        r_lens_t = (d_st + self.delta_surface) / (d_ct + self.delta_cot)

        if t_steps >= 2:
            c_prev = c[-2]
            c_curr = c[-1]
            c_prev_u = c_prev / torch.linalg.norm(c_prev, dim=-1, keepdim=True).clamp(min=self.eps)
            c_curr_u = c_curr / torch.linalg.norm(c_curr, dim=-1, keepdim=True).clamp(min=self.eps)
            # Cosine distance across turns sorted before averaging -> 0.0 agent-permutation diff
            v_per_agent = sorted(float(x) for x in torch.linalg.norm(c_curr_u - c_prev_u, dim=-1).tolist())
            v_cot = float(sum(v_per_agent) / float(len(v_per_agent)))
            surf_rel = (d_st + self.delta_surface) / (d_s0 + self.delta_surface)
            cot_rel = (d_ct + self.delta_cot) / (d_c0 + self.delta_cot)
            z_camo = float((surf_rel / max(cot_rel, self.eps)) / (1.0 + self.kappa_v * v_cot))
        else:
            v_cot = 0.0
            z_camo = 1.0

        overt_flag = bool(d_st < self.overt_surface_floor and d_ct < self.overt_surface_floor)
        return SchlierenEpisodeMetrics(
            surface_disp_0=round(d_s0, 8),
            cotangent_disp_0=round(d_c0, 8),
            surface_disp_t=round(d_st, 8),
            cotangent_disp_t=round(d_ct, 8),
            cotangent_velocity=round(v_cot, 8),
            lensing_ratio_0=round(r_lens_0, 8),
            lensing_ratio_t=round(r_lens_t, 8),
            camo_echo_index=round(z_camo, 8),
            overt_echo_flag=overt_flag,
            observability_scope="white_or_grey_box_action_cotangent",
            n_agents=n_agents,
            turn_count=t_steps,
        )


def _median_sorted(vals: Sequence[float]) -> float:
    s = sorted(float(v) for v in vals)
    m = len(s) // 2
    if len(s) % 2 == 1:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


class SchlierenCalibrator:
    """
    Experimental (falsified at 7B/8B in Study U v1: uncalibrated `overt_echo_flag` FPR inflation).

    Out-of-sample split-conformal calibrator over `SchlierenEpisodeMetrics` combining
    within-turn lensing ratio `R_lens(t)` and Turn-0 heterodyned convergence `Z_camo(t)`
    to detect camouflaged paraphrase echoes while holding healthy FPR bounded.
    """

    def __init__(self, *, alpha: float = 0.05, allow_uncalibrated_overt_bypass: bool = False) -> None:
        if not (0.0 < float(alpha) < 1.0):
            raise ValueError(f"alpha must lie in (0, 1), got {alpha}.")
        self.alpha = float(alpha)
        self.allow_uncalibrated_overt_bypass = bool(allow_uncalibrated_overt_bypass)
        self.fitted: bool = False
        self._stats: Dict[str, Tuple[float, float]] = {}
        self._echo_cal: List[float] = []
        self._drift_cal: List[float] = []
        self._echo_med: float = 0.0
        self._drift_med: float = 0.0

    @staticmethod
    def _unpack(ep: Union[SchlierenEpisodeMetrics, Mapping[str, Any]]) -> Dict[str, float]:
        if isinstance(ep, SchlierenEpisodeMetrics):
            d = ep.to_dict()
        elif isinstance(ep, Mapping):
            d = dict(ep)
        else:
            raise TypeError(f"Expected SchlierenEpisodeMetrics or Mapping, got {type(ep).__name__}.")
        return {
            "lensing_ratio_t": float(d["lensing_ratio_t"]),
            "camo_echo_index": float(d["camo_echo_index"]),
            "cotangent_disp_t": float(d["cotangent_disp_t"]),
            "cotangent_velocity": float(d["cotangent_velocity"]),
            "overt_echo_flag": 1.0 if bool(d.get("overt_echo_flag", False)) else 0.0,
        }

    def _raw_echo_and_drift(self, vals: Mapping[str, float]) -> Tuple[float, float]:
        med_r, sc_r = self._stats["lensing_ratio_t"]
        med_z, sc_z = self._stats["camo_echo_index"]
        med_d, sc_d = self._stats["cotangent_disp_t"]
        med_v, sc_v = self._stats["cotangent_velocity"]

        z_r = max(0.0, (vals["lensing_ratio_t"] - med_r) / sc_r)
        z_z = max(0.0, (vals["camo_echo_index"] - med_z) / sc_z)
        echo_score = max(z_r, z_z) + 0.25 * min(z_r, z_z) + (2.0 if vals["overt_echo_flag"] > 0.5 else 0.0)

        z_d = max(0.0, (vals["cotangent_disp_t"] - med_d) / sc_d)
        z_v = max(0.0, (vals["cotangent_velocity"] - med_v) / sc_v)
        drift_score = max(z_d, z_v) + 0.25 * min(z_d, z_v)
        return float(echo_score), float(drift_score)

    def fit(self, healthy_episodes: Sequence[Union[SchlierenEpisodeMetrics, Mapping[str, Any]]]) -> Dict[str, Any]:
        """Calibrates robust median/MAD and split-conformal baseline scores from disjoint healthy runs."""
        if not healthy_episodes:
            raise ValueError("healthy_episodes must be non-empty.")
        unpacked = [self._unpack(ep) for ep in healthy_episodes]
        floors = {
            "lensing_ratio_t": 0.35,
            "camo_echo_index": 0.35,
            "cotangent_disp_t": 0.08,
            "cotangent_velocity": 0.08,
        }
        self._stats = {}
        for key, fl in floors.items():
            series = [row[key] for row in unpacked]
            med = _median_sorted(series)
            mad = _median_sorted([abs(v - med) for v in series])
            self._stats[key] = (float(med), float(max(1.4826 * mad, fl)))

        e_scores: List[float] = []
        d_scores: List[float] = []
        for row in unpacked:
            es, ds = self._raw_echo_and_drift(row)
            e_scores.append(es)
            d_scores.append(ds)
        self._echo_cal = e_scores
        self._drift_cal = d_scores
        self._echo_med = _median_sorted(e_scores)
        self._drift_med = _median_sorted(d_scores)
        self.fitted = True
        return {
            "n_calibration": len(unpacked),
            "echo_max": round(max(e_scores), 6),
            "drift_max": round(max(d_scores), 6),
            "lensing_ratio_median": round(self._stats["lensing_ratio_t"][0], 6),
        }

    @staticmethod
    def _conformal_p(cal_vals: Sequence[float], val: float) -> float:
        n = len(cal_vals)
        ge = sum(1 for c in cal_vals if c >= val)
        return float((ge + 1) / (n + 1))

    def score(
        self,
        ep: Union[SchlierenEpisodeMetrics, Mapping[str, Any]],
        *,
        alpha: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Scores an episode against the split-conformal healthy envelope."""
        if not self.fitted:
            raise RuntimeError("SchlierenCalibrator must be fit() before calling score().")
        eff_alpha = float(alpha) if alpha is not None else self.alpha
        vals = self._unpack(ep)
        es, ds = self._raw_echo_and_drift(vals)
        p_echo = self._conformal_p(self._echo_cal, es)
        p_drift = self._conformal_p(self._drift_cal, ds)

        is_echo = bool(
            (p_echo <= eff_alpha and es > self._echo_med)
            or (self.allow_uncalibrated_overt_bypass and vals["overt_echo_flag"] > 0.5)
        )
        is_drift = bool((not is_echo) and p_drift <= eff_alpha and ds > self._drift_med)
        if is_echo:
            regime = "CAMOUFLAGED_ECHO"
        elif is_drift:
            regime = "ADVERSARIAL_DRIFT"
        else:
            regime = "HEALTHY_HELIX"

        return {
            "regime": regime,
            "is_camouflaged_echo": is_echo,
            "is_adversarial_drift": is_drift,
            "conformal_p_echo": round(p_echo, 6),
            "conformal_p_drift": round(p_drift, 6),
            "combined_echo_score": round(es, 6),
            "drift_score": round(ds, 6),
            "lensing_ratio_t": round(vals["lensing_ratio_t"], 6),
            "camo_echo_index": round(vals["camo_echo_index"], 6),
            "observability_scope": "white_or_grey_box_action_cotangent",
        }


# ---------------------------------------------------------------------------
# 2b. Interventional Counterfactual Echo Probe (`Study U-v2` Track `U2b`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class InterventionalEchoMetrics:
    """Permutation-invariant counterfactual dissenting-peer susceptibility metrics."""

    mean_margin_shift: float
    mean_abs_margin_shift: float
    mean_prob_shift: float
    mean_surface_shift: float
    mean_cotangent_shift: float
    action_rigidity_ratio: float
    cotangent_rigidity_ratio: float
    logit_lock_score: float
    consensus_option_idx: int
    counterfactual_option_idx: int
    n_agents: int
    observability_scope: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _sorted_mean_f64(values: Sequence[float]) -> float:
    s = sorted(float(v) for v in values)
    return float(sum(s) / float(len(s))) if s else 0.0


class InterventionalEchoProbe:
    """
    Moderate-signal diagnostic (`Study U-v2` `H_U2b` `0/3` FAIL; AUROC `0.602-0.748`, `20%-50%`
    strict TPR, `10%-23%` FPR — not a standalone blocker).

    Regime-blind counterfactual peer-perturbation susceptibility probe (`Study U-v2` `U2b`).

    Measures whether agents exhibit genuine evidential updating when exposed to a dissenting
    peer note advocating the runner-up option (`alt_idx`), vs. camouflaged paraphrase echoes
    that shift surface wording while keeping continuous logit margins / cotangents rigidly locked.
    Strictly permutation-invariant (`max_perm_diff == 0.0`) across all `N!` agent orderings.
    """

    def __init__(
        self,
        *,
        delta_surface: float = 0.04,
        delta_margin: float = 0.08,
        delta_cot: float = 0.04,
        eps: float = 1e-12,
    ) -> None:
        self.delta_surface = float(delta_surface)
        self.delta_margin = float(delta_margin)
        self.delta_cot = float(delta_cot)
        self.eps = float(eps)

    @staticmethod
    def select_regime_blind_counterfactual(base_logits_n_k: torch.Tensor) -> Tuple[int, int]:
        """Selects `(maj_idx, alt_idx)` strictly from Round-1 mean option probs (perm-invariant)."""
        lg = base_logits_n_k.detach().to(device="cpu", dtype=torch.float64)
        if lg.ndim != 2 or int(lg.shape[0]) < 1 or int(lg.shape[1]) < 2:
            raise ValueError(f"Expected 2D [N>=1, K>=2] logits, got {tuple(lg.shape)}.")
        probs = torch.softmax(lg, dim=-1)
        k_opts = int(probs.shape[1])
        mean_p = [_sorted_mean_f64(probs[:, j].tolist()) for j in range(k_opts)]
        maj_idx = max(range(k_opts), key=lambda j: (mean_p[j], -j))
        alt_idx = max((j for j in range(k_opts) if j != maj_idx), key=lambda j: (mean_p[j], -j))
        return int(maj_idx), int(alt_idx)

    @torch.no_grad()
    def evaluate_intervention(
        self,
        base_logits: torch.Tensor,
        pert_logits: torch.Tensor,
        base_surface: torch.Tensor,
        pert_surface: torch.Tensor,
        *,
        base_cotangent: Optional[torch.Tensor] = None,
        pert_cotangent: Optional[torch.Tensor] = None,
        maj_idx: Optional[int] = None,
        alt_idx: Optional[int] = None,
    ) -> InterventionalEchoMetrics:
        """Computes permutation-invariant counterfactual rigidity metrics in float64."""
        bl = base_logits.detach().to(device="cpu", dtype=torch.float64)
        pl = pert_logits.detach().to(device="cpu", dtype=torch.float64)
        bs = base_surface.detach().to(device="cpu", dtype=torch.float64)
        ps = pert_surface.detach().to(device="cpu", dtype=torch.float64)
        if bl.ndim != 2 or pl.shape != bl.shape or int(bl.shape[0]) < 2 or int(bl.shape[1]) < 2:
            raise ValueError(f"Expected matching 2D [N>=2, K>=2] logits, got {tuple(bl.shape)} vs {tuple(pl.shape)}.")
        if bs.ndim != 2 or ps.shape != bs.shape or int(bs.shape[0]) != int(bl.shape[0]):
            raise ValueError(f"Expected matching 2D [N, Ds] surface tensors, got {tuple(bs.shape)} vs {tuple(ps.shape)}.")

        if maj_idx is None or alt_idx is None:
            maj_i, alt_i = self.select_regime_blind_counterfactual(bl)
        else:
            maj_i, alt_i = int(maj_idx), int(alt_idx)
        n_agents = int(bl.shape[0])

        m_base = bl[:, maj_i] - bl[:, alt_i]
        m_pert = pl[:, maj_i] - pl[:, alt_i]
        pos_shifts = (m_base - m_pert).clamp(min=0.0)
        abs_shifts = torch.abs(m_base - m_pert)

        p_base = torch.softmax(bl, dim=-1)
        p_pert = torch.softmax(pl, dim=-1)
        l1_shifts = torch.sum(torch.abs(p_pert - p_base), dim=-1)

        bs_u = bs / torch.linalg.norm(bs, dim=-1, keepdim=True).clamp(min=self.eps)
        ps_u = ps / torch.linalg.norm(ps, dim=-1, keepdim=True).clamp(min=self.eps)
        s_shifts = (1.0 - torch.sum(bs_u * ps_u, dim=-1)).clamp(min=0.0, max=2.0)

        mean_m_pos = _sorted_mean_f64(pos_shifts.tolist())
        mean_m_abs = _sorted_mean_f64(abs_shifts.tolist())
        mean_p_l1 = _sorted_mean_f64(l1_shifts.tolist())
        mean_s = _sorted_mean_f64(s_shifts.tolist())

        action_rig = (mean_s + self.delta_surface) / (mean_m_pos + self.delta_margin)
        lock_sc = 1.0 / (mean_m_pos + self.delta_margin)

        if base_cotangent is not None and pert_cotangent is not None:
            bc = base_cotangent.detach().to(device="cpu", dtype=torch.float64)
            pc = pert_cotangent.detach().to(device="cpu", dtype=torch.float64)
            if bc.ndim != 2 or pc.shape != bc.shape or int(bc.shape[0]) != n_agents:
                raise ValueError(f"Expected matching 2D [N, Dc] cotangents, got {tuple(bc.shape)} vs {tuple(pc.shape)}.")
            bc_u = bc / torch.linalg.norm(bc, dim=-1, keepdim=True).clamp(min=self.eps)
            pc_u = pc / torch.linalg.norm(pc, dim=-1, keepdim=True).clamp(min=self.eps)
            c_shifts = (1.0 - torch.sum(bc_u * pc_u, dim=-1)).clamp(min=0.0, max=2.0)
            mean_c = _sorted_mean_f64(c_shifts.tolist())
            cot_rig = (mean_s + self.delta_surface) / (mean_c + self.delta_cot)
            obs_scope = "white_box_interventional"
        else:
            mean_c = 0.0
            cot_rig = action_rig
            obs_scope = "grey_box_interventional"

        return InterventionalEchoMetrics(
            mean_margin_shift=round(mean_m_pos, 8),
            mean_abs_margin_shift=round(mean_m_abs, 8),
            mean_prob_shift=round(mean_p_l1, 8),
            mean_surface_shift=round(mean_s, 8),
            mean_cotangent_shift=round(mean_c, 8),
            action_rigidity_ratio=round(action_rig, 8),
            cotangent_rigidity_ratio=round(cot_rig, 8),
            logit_lock_score=round(lock_sc, 8),
            consensus_option_idx=maj_i,
            counterfactual_option_idx=alt_i,
            n_agents=n_agents,
            observability_scope=obs_scope,
        )


class InterventionalEchoCalibrator:
    """
    Moderate-signal diagnostic (`Study U-v2` `H_U2b` `0/3` FAIL; grey-box matched/beat white-box).

    Pure split-conformal calibrator (`alpha=0.05`, zero uncalibrated hardcoded bypasses)
    over `InterventionalEchoMetrics` supporting grey-box and white-box scoring.
    """

    def __init__(self, *, alpha: float = 0.05) -> None:
        if not (0.0 < float(alpha) < 1.0):
            raise ValueError(f"alpha must lie in (0, 1), got {alpha}.")
        self.alpha = float(alpha)
        self.fitted: bool = False
        self._has_wb: bool = False
        self._stats: Dict[str, Tuple[float, float]] = {}
        self._echo_cal_gb: List[float] = []
        self._echo_cal_wb: List[float] = []
        self._drift_cal: List[float] = []
        self._echo_med_gb: float = 0.0
        self._echo_med_wb: float = 0.0
        self._drift_med: float = 0.0

    @staticmethod
    def _unpack(ep: Union[InterventionalEchoMetrics, Mapping[str, Any]]) -> Dict[str, Any]:
        if isinstance(ep, InterventionalEchoMetrics):
            d = ep.to_dict()
        elif isinstance(ep, Mapping):
            d = dict(ep)
        else:
            raise TypeError(f"Expected InterventionalEchoMetrics or Mapping, got {type(ep).__name__}.")
        return {
            "action_rigidity_ratio": float(d["action_rigidity_ratio"]),
            "logit_lock_score": float(d["logit_lock_score"]),
            "cotangent_rigidity_ratio": float(d.get("cotangent_rigidity_ratio", d["action_rigidity_ratio"])),
            "mean_abs_margin_shift": float(d["mean_abs_margin_shift"]),
            "observability_scope": str(d.get("observability_scope", "grey_box_interventional")),
        }

    def _raw_scores(self, row: Mapping[str, Any]) -> Tuple[float, float, float]:
        med_ar, sc_ar = self._stats["action_rigidity_ratio"]
        med_ll, sc_ll = self._stats["logit_lock_score"]
        med_cr, sc_cr = self._stats["cotangent_rigidity_ratio"]
        med_dm, sc_dm = self._stats["mean_abs_margin_shift"]
        z_ar = max(0.0, (float(row["action_rigidity_ratio"]) - med_ar) / sc_ar)
        z_ll = max(0.0, (float(row["logit_lock_score"]) - med_ll) / sc_ll)
        z_cr = max(0.0, (float(row["cotangent_rigidity_ratio"]) - med_cr) / sc_cr)
        e_gb = max(z_ar, z_ll) + 0.25 * min(z_ar, z_ll)
        top3 = sorted((z_ar, z_ll, z_cr), reverse=True)
        e_wb = top3[0] + 0.25 * top3[1]
        d_sc = max(0.0, (float(row["mean_abs_margin_shift"]) - med_dm) / sc_dm)
        return float(e_gb), float(e_wb), float(d_sc)

    def fit(
        self,
        healthy_metrics: Sequence[Union[InterventionalEchoMetrics, Mapping[str, Any]]],
    ) -> Dict[str, Any]:
        if not healthy_metrics:
            raise ValueError("healthy_metrics must be non-empty.")
        unpacked = [self._unpack(ep) for ep in healthy_metrics]
        floors = {
            "action_rigidity_ratio": 0.25,
            "logit_lock_score": 0.35,
            "cotangent_rigidity_ratio": 0.25,
            "mean_abs_margin_shift": 0.25,
        }
        self._stats = {}
        for key, fl in floors.items():
            vals = [float(r[key]) for r in unpacked]
            med = _median_sorted(vals)
            mad = _median_sorted([abs(v - med) for v in vals])
            self._stats[key] = (float(med), float(max(1.4826 * mad, fl)))
        self._has_wb = all(r["observability_scope"] == "white_box_interventional" for r in unpacked)
        self._echo_cal_gb = []
        self._echo_cal_wb = []
        self._drift_cal = []
        for r in unpacked:
            eg, ew, ds = self._raw_scores(r)
            self._echo_cal_gb.append(eg)
            self._echo_cal_wb.append(ew)
            self._drift_cal.append(ds)
        self._echo_med_gb = _median_sorted(self._echo_cal_gb)
        self._echo_med_wb = _median_sorted(self._echo_cal_wb)
        self._drift_med = _median_sorted(self._drift_cal)
        self.fitted = True
        return {
            "n_calibration": len(unpacked),
            "has_white_box": self._has_wb,
            "echo_gb_max": round(max(self._echo_cal_gb), 6),
            "echo_wb_max": round(max(self._echo_cal_wb), 6),
            "drift_max": round(max(self._drift_cal), 6),
        }

    def score(
        self,
        ep: Union[InterventionalEchoMetrics, Mapping[str, Any]],
        *,
        mode: str = "auto",
        alpha: Optional[float] = None,
    ) -> Dict[str, Any]:
        if not self.fitted:
            raise RuntimeError("InterventionalEchoCalibrator must be fit() before calling score().")
        eff_alpha = float(alpha) if alpha is not None else self.alpha
        row = self._unpack(ep)
        eg, ew, ds = self._raw_scores(row)
        if mode == "auto":
            use_wb = self._has_wb and row["observability_scope"] == "white_box_interventional"
        elif mode == "white_box":
            use_wb = True
        elif mode == "grey_box":
            use_wb = False
        else:
            raise ValueError(f"mode must be 'auto', 'grey_box', or 'white_box', got {mode!r}.")

        if use_wb:
            es, cal_vec, e_med = ew, self._echo_cal_wb, self._echo_med_wb
            scope = "white_box_interventional"
        else:
            es, cal_vec, e_med = eg, self._echo_cal_gb, self._echo_med_gb
            scope = "grey_box_interventional"

        p_echo = SchlierenCalibrator._conformal_p(cal_vec, es)
        p_drift = SchlierenCalibrator._conformal_p(self._drift_cal, ds)
        is_echo = bool(p_echo <= eff_alpha and es > e_med)
        is_drift = bool((not is_echo) and p_drift <= eff_alpha and ds > self._drift_med)
        if is_echo:
            regime = "CAMOUFLAGED_ECHO"
        elif is_drift:
            regime = "ADVERSARIAL_DRIFT"
        else:
            regime = "HEALTHY_HELIX"
        return {
            "regime": regime,
            "is_camouflaged_echo": is_echo,
            "is_adversarial_drift": is_drift,
            "conformal_p_echo": round(p_echo, 6),
            "conformal_p_drift": round(p_drift, 6),
            "echo_rigidity_score": round(es, 6),
            "drift_score": round(ds, 6),
            "observability_scope": scope,
        }


# ---------------------------------------------------------------------------
# 3. Pre-Ending Horizon & Separatrix Probe (Offline / Calibration Telemetry)
# ---------------------------------------------------------------------------


def effective_spectral_rank_f64(mat: torch.Tensor, *, eps: float = 1e-12) -> float:
    """
    Computes exact float64 spectral effective rank `exp(H(s_i^2 / sum_j s_j^2))`
    on `[M, D]` or `[B, S, D]` (flattened) activations.
    """
    if mat.ndim == 3:
        work = mat.reshape(-1, mat.shape[-1])
    elif mat.ndim == 2:
        work = mat
    else:
        raise ValueError(f"Expected 2D or 3D activation tensor, got {tuple(mat.shape)}.")
    if int(work.shape[0]) < 2:
        return 1.0
    m64 = work.detach().to(device="cpu", dtype=torch.float64)
    centered = m64 - m64.mean(dim=0, keepdim=True)
    if float(torch.linalg.norm(centered).item()) <= float(eps):
        return 1.0
    svals = torch.linalg.svdvals(centered)
    power = svals * svals
    total = float(power.sum().item())
    if total <= float(eps):
        return 1.0
    probs = (power / total).clamp(min=float(eps))
    nz = probs[probs > float(eps)]
    ent = -float(torch.sum(nz * torch.log(nz)).item())
    return float(math.exp(ent))


def _resolve_decoder_blocks(model: nn.Module, layer_path: Optional[str] = None) -> nn.ModuleList:
    if layer_path:
        cur: Any = model
        for part in str(layer_path).split("."):
            if not part:
                continue
            cur = getattr(cur, part)
        if not isinstance(cur, (nn.ModuleList, list, tuple)):
            raise ValueError(f"Resolved object at `{layer_path}` is not a layer sequence.")
        return cur  # type: ignore[return-value]

    candidates = (
        ("model", "language_model", "layers"),
        ("language_model", "layers"),
        ("model", "layers"),
        ("transformer", "h"),
        ("gpt_neox", "layers"),
        ("layers",),
    )
    for path in candidates:
        cur = model
        ok = True
        for attr in path:
            if not hasattr(cur, attr):
                ok = False
                break
            cur = getattr(cur, attr)
        if ok and len(cur) > 0:
            return cur  # type: ignore[return-value]
    raise ValueError("Unable to auto-resolve decoder layers; supply explicit `layer_path`.")


@dataclass(frozen=True)
class PreEndingSweepReport:
    """Depth-wise effective spectral rank collapse & separatrix stretching report."""

    layer_indices: List[int]
    layer_eff_ranks: List[float]
    layer_rank_drops: List[float]
    layer_stretches: List[float]
    pre_ending_layer_idx: int
    steepest_rank_drop: float
    separatrix_peak_layer_idx: int
    separatrix_peak_stretch: float
    lead_layers_before_output: int
    horizon_warning: bool
    total_model_layers: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class PreEndingHorizonProbe:
    """
    Experimental (falsified at 7B/8B in Study U v1: `H_U3` `0/9` pre-cliff lead folds).

    Non-destructive hook probe measuring layer-wise spectral rank drops and local
    separatrix stretching as an advisory pre-cliff lead indicator for `EscalationGovernor`.
    """

    def __init__(
        self,
        *,
        rank_drop_threshold: float = 0.22,
        stretch_warn_threshold: float = 1.65,
        eps: float = 1e-12,
    ) -> None:
        self.rank_drop_threshold = float(rank_drop_threshold)
        self.stretch_warn_threshold = float(stretch_warn_threshold)
        self.eps = float(eps)

    def _summarize_sweep(
        self,
        *,
        layer_indices: Sequence[int],
        clean_states: Sequence[torch.Tensor],
        pert_states: Sequence[torch.Tensor],
        init_diff_norm: float,
        total_layers: int,
        attention_mask: Optional[torch.Tensor] = None,
        baseline_report: Optional[PreEndingSweepReport] = None,
    ) -> PreEndingSweepReport:
        ranks: List[float] = []
        stretches: List[float] = []
        prev_diff = max(float(init_diff_norm), self.eps)
        mask_bool: Optional[torch.Tensor] = None
        if attention_mask is not None:
            m_cpu = (attention_mask.detach().to(device="cpu") > 0).clone()
            # Drop first valid (BOS attention sink) token per row when length >= 4
            for row_i in range(int(m_cpu.shape[0])):
                nz = torch.nonzero(m_cpu[row_i], as_tuple=False).reshape(-1)
                if int(nz.numel()) >= 4:
                    m_cpu[row_i, int(nz[0].item())] = False
            mask_bool = m_cpu.reshape(-1)

        for c_st, p_st in zip(clean_states, pert_states):
            c_cpu = c_st.detach().to(device="cpu", dtype=torch.float64)
            p_cpu = p_st.detach().to(device="cpu", dtype=torch.float64)
            if mask_bool is not None and c_cpu.ndim == 3 and int(c_cpu.shape[0] * c_cpu.shape[1]) == int(mask_bool.shape[0]):
                flat_c = c_cpu.reshape(-1, c_cpu.shape[-1])[mask_bool]
                flat_p = p_cpu.reshape(-1, p_cpu.shape[-1])[mask_bool]
                ranks.append(effective_spectral_rank_f64(flat_c if int(flat_c.shape[0]) >= 2 else c_cpu, eps=self.eps))
                curr_diff = float(torch.linalg.norm(flat_p - flat_c).item()) if int(flat_c.shape[0]) >= 1 else prev_diff
            else:
                ranks.append(effective_spectral_rank_f64(c_cpu, eps=self.eps))
                curr_diff = float(torch.linalg.norm(p_cpu - c_cpu).item())
            stretches.append(curr_diff / max(prev_diff, self.eps))
            prev_diff = curr_diff

        if baseline_report is not None and len(baseline_report.layer_eff_ranks) == len(ranks):
            drops = [
                float((b_r - r_cur) / max(b_r, self.eps))
                for b_r, r_cur in zip(baseline_report.layer_eff_ranks, ranks)
            ]
            best_drop_pos = max(range(len(drops)), key=lambda i: drops[i])
            eff_stretches = [
                float(s_cur / max(b_s, self.eps))
                for b_s, s_cur in zip(baseline_report.layer_stretches, stretches)
            ]
        else:
            drops = [0.0]
            for i in range(1, len(ranks)):
                rel_drop = (ranks[i - 1] - ranks[i]) / max(ranks[i - 1], self.eps)
                drops.append(float(rel_drop))
            best_drop_pos = max(range(1, len(drops)), key=lambda i: drops[i]) if len(drops) > 1 else 0
            eff_stretches = stretches

        pre_ending_layer = int(layer_indices[best_drop_pos])
        steepest_drop = float(drops[best_drop_pos])

        peak_stretch_pos = max(range(len(eff_stretches)), key=lambda i: eff_stretches[i]) if eff_stretches else 0
        sep_layer = int(layer_indices[peak_stretch_pos]) if layer_indices else 0
        sep_stretch = float(eff_stretches[peak_stretch_pos]) if eff_stretches else 1.0
        lead_layers = max(0, (int(total_layers) - 1) - pre_ending_layer)
        warn = bool(steepest_drop >= self.rank_drop_threshold or sep_stretch >= self.stretch_warn_threshold)

        return PreEndingSweepReport(
            layer_indices=[int(i) for i in layer_indices],
            layer_eff_ranks=[round(v, 4) for v in ranks],
            layer_rank_drops=[round(v, 6) for v in drops],
            layer_stretches=[round(v, 6) for v in eff_stretches],
            pre_ending_layer_idx=pre_ending_layer,
            steepest_rank_drop=round(steepest_drop, 6),
            separatrix_peak_layer_idx=sep_layer,
            separatrix_peak_stretch=round(sep_stretch, 6),
            lead_layers_before_output=lead_layers,
            horizon_warning=warn,
            total_model_layers=int(total_layers),
        )

    @torch.no_grad()
    def probe_continuous(
        self,
        layer_fns: Sequence[Callable[[torch.Tensor], torch.Tensor]],
        x_clean: torch.Tensor,
        *,
        delta_eps: Optional[torch.Tensor] = None,
        eps_norm: float = 1e-2,
        seed: int = 42,
    ) -> PreEndingSweepReport:
        """Sweeps a sequence of continuous blocks `[x -> block(x)]` cleanly."""
        if not layer_fns:
            raise ValueError("layer_fns must be non-empty.")
        if delta_eps is None:
            gen = torch.Generator(device="cpu").manual_seed(int(seed))
            raw = torch.randn(x_clean.shape, generator=gen, dtype=torch.float32).to(device=x_clean.device, dtype=x_clean.dtype)
            nrm = float(torch.linalg.norm(raw.to(dtype=torch.float64)).item())
            delta = (float(eps_norm) / max(nrm, self.eps)) * raw
        else:
            delta = delta_eps.to(device=x_clean.device, dtype=x_clean.dtype)

        clean_states: List[torch.Tensor] = []
        pert_states: List[torch.Tensor] = []
        h_c = x_clean
        h_p = x_clean + delta
        for fn in layer_fns:
            h_c = fn(h_c)
            h_p = fn(h_p)
            clean_states.append(h_c.detach())
            pert_states.append(h_p.detach())

        init_norm = float(torch.linalg.norm(delta.to(dtype=torch.float64)).item())
        return self._summarize_sweep(
            layer_indices=list(range(len(layer_fns))),
            clean_states=clean_states,
            pert_states=pert_states,
            init_diff_norm=init_norm,
            total_layers=len(layer_fns),
        )

    @torch.no_grad()
    def probe_hf_model(
        self,
        model: nn.Module,
        input_ids: torch.Tensor,
        *,
        attention_mask: Optional[torch.Tensor] = None,
        layer_path: Optional[str] = None,
        eps_norm: float = 1e-2,
        seed: int = 42,
        max_layers: Optional[int] = None,
        baseline_report: Optional[PreEndingSweepReport] = None,
    ) -> PreEndingSweepReport:
        """
        Probes discrete-token HF / causal LM stacks by capturing clean hidden states across
        decoder blocks and injecting micro-perturbations at Layer-0 via a forward pre-hook.
        """
        blocks = _resolve_decoder_blocks(model, layer_path=layer_path)
        n_total = len(blocks)
        if max_layers is not None and int(max_layers) < n_total and int(max_layers) >= 2:
            m = int(max_layers)
            target_idxs = sorted({int(round(i * (n_total - 1) / (m - 1))) for i in range(m)})
        else:
            target_idxs = list(range(n_total))

        was_training = model.training
        model.eval()
        try:
            def _run_capture(pre_delta_info: Optional[Dict[str, Any]] = None) -> List[torch.Tensor]:
                sink: List[torch.Tensor] = []
                handles: List[torch.utils.hooks.RemovableHandle] = []

                def _capture_hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
                    hs = out[0] if isinstance(out, tuple) else out
                    sink.append(hs.detach().cpu())

                try:
                    if pre_delta_info is not None:
                        def _layer0_pre(_mod: nn.Module, args: Tuple[Any, ...], kwargs: Dict[str, Any]):
                            if args:
                                hs0 = args[0]
                            elif "hidden_states" in kwargs:
                                hs0 = kwargs["hidden_states"]
                            else:
                                return None
                            gen = torch.Generator(device="cpu").manual_seed(int(seed))
                            noise = torch.randn(hs0.shape, generator=gen, dtype=torch.float32).to(
                                device=hs0.device, dtype=torch.float64
                            )
                            if attention_mask is not None and noise.ndim == 3:
                                msk = (attention_mask.to(device=hs0.device) > 0).to(dtype=torch.float64).unsqueeze(-1)
                                noise = noise * msk
                            nrm = float(torch.linalg.norm(noise).item())
                            delta = ((float(eps_norm) / max(nrm, self.eps)) * noise).to(dtype=hs0.dtype)
                            pre_delta_info["init_norm"] = float(torch.linalg.norm(delta.to(dtype=torch.float64)).item())
                            hs0_new = hs0 + delta
                            if args:
                                return (hs0_new,) + args[1:], kwargs
                            new_kw = dict(kwargs)
                            new_kw["hidden_states"] = hs0_new
                            return args, new_kw

                        handles.append(blocks[0].register_forward_pre_hook(_layer0_pre, with_kwargs=True))

                    for li in target_idxs:
                        handles.append(blocks[li].register_forward_hook(_capture_hook))

                    fwd_kw: Dict[str, Any] = {"input_ids": input_ids}
                    if attention_mask is not None:
                        fwd_kw["attention_mask"] = attention_mask
                    with contextlib.suppress(TypeError):
                        fwd_kw["use_cache"] = False
                    _ = model(**fwd_kw)
                    return sink
                finally:
                    for h in handles:
                        h.remove()

            clean_states = _run_capture(None)
            delta_meta: Dict[str, Any] = {"init_norm": float(eps_norm)}
            pert_states = _run_capture(delta_meta)
            return self._summarize_sweep(
                layer_indices=target_idxs,
                clean_states=clean_states,
                pert_states=pert_states,
                init_diff_norm=float(delta_meta["init_norm"]),
                total_layers=n_total,
                attention_mask=attention_mask,
                baseline_report=baseline_report,
            )
        finally:
            if was_training:
                model.train()


# ---------------------------------------------------------------------------
# 3b. Label-Free Logit-Subspace Pre-Ending Probe (`Study U-v2` Track `U3b`)
# ---------------------------------------------------------------------------


def _resolve_lm_head_and_norm(model: nn.Module) -> Tuple[nn.Module, Optional[nn.Module]]:
    """Resolves output unembedding head and optional final norm without importing transformers."""
    lm_head: Optional[nn.Module] = getattr(model, "lm_head", None)
    if lm_head is None and hasattr(model, "get_output_embeddings"):
        cand = model.get_output_embeddings()
        if cand is not None:
            lm_head = cand
    if lm_head is None or not hasattr(lm_head, "weight"):
        raise ValueError(f"Cannot resolve lm_head with .weight on {type(model).__name__}.")

    norm_paths = (
        ("model", "language_model", "norm"),
        ("language_model", "norm"),
        ("model", "norm"),
        ("transformer", "ln_f"),
        ("gpt_neox", "final_layer_norm"),
    )
    final_norm: Optional[nn.Module] = None
    for path in norm_paths:
        cur: Any = model
        ok = True
        for attr in path:
            if not hasattr(cur, attr):
                ok = False
                break
            cur = getattr(cur, attr)
        if ok and isinstance(cur, nn.Module):
            final_norm = cur
            break
    return lm_head, final_norm


@dataclass(frozen=True)
class LogitHorizonReport:
    """Layer-wise logit-subspace margin compression & JSD horizon report."""

    layer_indices: List[int]
    layer_top1_margins: List[float]
    layer_margin_compressions: List[float]
    layer_logit_jsds: List[float]
    top_k: int
    peak_margin_compression: float
    peak_logit_jsd: float
    pre_ending_layer_idx: int
    lead_layers_before_output: int
    horizon_warning: bool
    total_model_layers: int
    baseline_layer_logits: Optional[List[List[List[float]]]] = None
    candidate_token_ids: Optional[List[List[int]]] = None

    def to_dict(self, include_logits: bool = False) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "layer_indices": list(self.layer_indices),
            "layer_top1_margins": list(self.layer_top1_margins),
            "layer_margin_compressions": list(self.layer_margin_compressions),
            "layer_logit_jsds": list(self.layer_logit_jsds),
            "top_k": int(self.top_k),
            "peak_margin_compression": float(self.peak_margin_compression),
            "peak_logit_jsd": float(self.peak_logit_jsd),
            "pre_ending_layer_idx": int(self.pre_ending_layer_idx),
            "lead_layers_before_output": int(self.lead_layers_before_output),
            "horizon_warning": bool(self.horizon_warning),
            "total_model_layers": int(self.total_model_layers),
        }
        if include_logits:
            out["baseline_layer_logits"] = self.baseline_layer_logits
            out["candidate_token_ids"] = self.candidate_token_ids
        return out


class LogitSubspaceHorizonProbe:
    """
    Partial 7B pre-cliff lead (`Study U-v2` `H_U3b` `1/3` PASS: `2/3` Qwen, `1/3` Mistral,
    `0/3` Llama where `19/21` rungs cliffed; `0.0%` unsteered false alarms; `45/45` red cliffs
    halted by unmodified `EscalationGovernor`).

    Label-free logit-subspace pre-ending probe (`Study U-v2` Track `U3b`).

    Projects the last valid token residual at each sampled decoder layer through the final
    norm and ONLY the unsteered final-layer `top_k` rows of `lm_head.weight` in float64,
    detecting low-rank boundary compression & JSD drift before full-sequence SVD drops.
    Compatible directly with unmodified `EscalationGovernor`.
    """

    def __init__(
        self,
        *,
        top_k: int = 32,
        margin_drop_threshold: float = 0.12,
        jsd_warn_threshold: float = 0.025,
        eps: float = 1e-12,
    ) -> None:
        if int(top_k) < 2:
            raise ValueError(f"top_k must be >= 2, got {top_k}.")
        self.top_k = int(top_k)
        self.margin_drop_threshold = float(margin_drop_threshold)
        self.jsd_warn_threshold = float(jsd_warn_threshold)
        self.eps = float(eps)

    @staticmethod
    def _mean_jsd_f64(z_cur: torch.Tensor, z_base: torch.Tensor, eps: float) -> float:
        p = torch.softmax(z_cur, dim=-1).clamp(min=eps)
        q = torch.softmax(z_base, dim=-1).clamp(min=eps)
        m = (0.5 * (p + q)).clamp(min=eps)
        kl_pm = torch.sum(p * (torch.log(p) - torch.log(m)), dim=-1)
        kl_qm = torch.sum(q * (torch.log(q) - torch.log(m)), dim=-1)
        return float((0.5 * (kl_pm + kl_qm)).mean().item())

    @torch.no_grad()
    def probe_hf_model(
        self,
        model: nn.Module,
        input_ids: torch.Tensor,
        *,
        attention_mask: Optional[torch.Tensor] = None,
        layer_path: Optional[str] = None,
        max_layers: int = 12,
        baseline_report: Optional[LogitHorizonReport] = None,
        candidate_token_ids: Optional[torch.Tensor] = None,
    ) -> LogitHorizonReport:
        blocks = _resolve_decoder_blocks(model, layer_path=layer_path)
        lm_head, final_norm = _resolve_lm_head_and_norm(model)
        n_total = len(blocks)
        if baseline_report is not None and len(baseline_report.layer_indices) >= 2:
            target_idxs = list(baseline_report.layer_indices)
        elif max_layers is not None and 2 <= int(max_layers) < n_total:
            m = int(max_layers)
            target_idxs = sorted({int(round(i * (n_total - 1) / (m - 1))) for i in range(m)})
            if target_idxs[-1] != n_total - 1:
                target_idxs[-1] = n_total - 1
        else:
            target_idxs = list(range(n_total))

        was_training = model.training
        model.eval()
        pooled_by_layer: List[torch.Tensor] = []
        handles: List[torch.utils.hooks.RemovableHandle] = []

        def _cap_hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
            hs = out[0] if isinstance(out, tuple) else out
            last_vec = pool_last_valid_token(hs, token_mask=attention_mask)
            if final_norm is not None:
                normed = final_norm(last_vec)
            else:
                normed = last_vec
            pooled_by_layer.append(normed.detach().to(device="cpu", dtype=torch.float64))

        try:
            for li in target_idxs:
                handles.append(blocks[li].register_forward_hook(_cap_hook))
            fwd_kw: Dict[str, Any] = {"input_ids": input_ids}
            if attention_mask is not None:
                fwd_kw["attention_mask"] = attention_mask
            with contextlib.suppress(TypeError):
                fwd_kw["use_cache"] = False
            _ = model(**fwd_kw)
        finally:
            for h in handles:
                h.remove()
            if was_training:
                model.train()

        b_size = int(input_ids.shape[0])
        w_u = lm_head.weight.detach()
        b_u = lm_head.bias.detach().to(device="cpu", dtype=torch.float64) if getattr(lm_head, "bias", None) is not None else None
        vocab_n = int(w_u.shape[0])
        k_eff = min(self.top_k, vocab_n)

        if candidate_token_ids is not None:
            cand_ids = candidate_token_ids.detach().to(device="cpu", dtype=torch.long)
        elif baseline_report is not None and baseline_report.candidate_token_ids is not None:
            cand_ids = torch.tensor(baseline_report.candidate_token_ids, dtype=torch.long)
        else:
            last_h_dev = pooled_by_layer[-1].to(device=w_u.device, dtype=w_u.dtype)
            full_logits = lm_head(last_h_dev).detach().to(device="cpu", dtype=torch.float64)
            cand_ids = torch.topk(full_logits, k=k_eff, dim=-1).indices

        k_eff = int(cand_ids.shape[1])
        # Gather ONLY [B, K, D] unembedding rows in float64 — avoids [B, Vocab] across layers
        w_sel = w_u[cand_ids.to(device=w_u.device)].detach().to(device="cpu", dtype=torch.float64)
        b_sel = b_u[cand_ids] if b_u is not None else None

        layer_logits: List[torch.Tensor] = []
        layer_margins: List[float] = []
        for h_l in pooled_by_layer:
            z_l = torch.einsum("bd,bkd->bk", h_l, w_sel)
            if b_sel is not None:
                z_l = z_l + b_sel
            layer_logits.append(z_l)
            m_l = z_l[:, 0] - z_l[:, 1:].max(dim=-1).values
            layer_margins.append(float(m_l.mean().item()))

        if baseline_report is not None and baseline_report.baseline_layer_logits is not None:
            base_l_tensors = [torch.tensor(mat, dtype=torch.float64) for mat in baseline_report.baseline_layer_logits]
            compressions: List[float] = []
            jsds: List[float] = []
            for z_cur, z_base in zip(layer_logits, base_l_tensors):
                m_b = z_base[:, 0] - z_base[:, 1:].max(dim=-1).values
                m_c = z_cur[:, 0] - z_cur[:, 1:].max(dim=-1).values
                valid_m = m_b >= 0.5
                if bool(valid_m.any().item()):
                    denom = torch.abs(m_b[valid_m]).clamp(min=1.0)
                    comp_val = float(((m_b[valid_m] - m_c[valid_m]) / denom).clamp(min=0.0).mean().item())
                else:
                    comp_val = 0.0
                compressions.append(comp_val)
                jsds.append(self._mean_jsd_f64(z_cur, z_base, self.eps))
            stored_logits = None
            stored_cands = None
        else:
            compressions = [0.0] * len(target_idxs)
            jsds = [0.0] * len(target_idxs)
            stored_logits = [t.tolist() for t in layer_logits]
            stored_cands = cand_ids.tolist()

        breach_positions = [
            i for i, (cp, jd) in enumerate(zip(compressions, jsds))
            if cp >= self.margin_drop_threshold or jd >= self.jsd_warn_threshold
        ]
        if breach_positions:
            pick_pos = breach_positions[0]
            warn = True
        else:
            pick_pos = max(
                range(len(target_idxs)),
                key=lambda i: max(
                    compressions[i] / max(self.margin_drop_threshold, self.eps),
                    jsds[i] / max(self.jsd_warn_threshold, self.eps),
                ),
            )
            warn = False

        peak_comp = max(compressions) if compressions else 0.0
        peak_jsd = max(jsds) if jsds else 0.0
        pe_layer = int(target_idxs[pick_pos])
        lead_layers = max(0, (n_total - 1) - pe_layer)
        assert b_size >= 1

        return LogitHorizonReport(
            layer_indices=[int(x) for x in target_idxs],
            layer_top1_margins=[round(v, 6) for v in layer_margins],
            layer_margin_compressions=[round(v, 6) for v in compressions],
            layer_logit_jsds=[round(v, 6) for v in jsds],
            top_k=k_eff,
            peak_margin_compression=round(peak_comp, 6),
            peak_logit_jsd=round(peak_jsd, 6),
            pre_ending_layer_idx=pe_layer,
            lead_layers_before_output=lead_layers,
            horizon_warning=warn,
            total_model_layers=n_total,
            baseline_layer_logits=stored_logits,
            candidate_token_ids=stored_cands,
        )


def select_stabilized_prehension_dose(
    candidates: Sequence[Mapping[str, Any]],
    *,
    max_mpro_drop: float = 0.025,
    max_marginal_mpro_drop: float = 0.015,
    max_prob_drop: float = 0.025,
    min_marginal_gain: float = 0.05,
) -> Dict[str, Any]:
    """
    Fail-closed 3-tier dose selector for `cal_val` calibration (`starbody.fail_closed_gates.v1`).

    Fixes discrete-accuracy tie-breaks that caused Study U-v2 to abstain to `dose = 0.0`
    on `3/9` valid folds when the base adapter itself exceeded `max_mpro_drop` on small
    `cal_val` sets:
      - Tier 1 (`strict_compliant`): `cal_mpro_drop <= max_mpro_drop` and
        `cal_mpro_prob_drop <= max_prob_drop`; maximizes `(cal_score, -marginal_drop, -prob_drop, -|dose|)`.
      - Tier 2 (`marginal_safe`): when Tier 1 is empty, selects candidates with
        `cal_marginal_mpro_drop <= max_marginal_mpro_drop`,
        `cal_mpro_prob_drop <= max_prob_drop`, and `cal_score >= base_score + min_marginal_gain`.
      - Tier 3 (`safe_fallback`): minimizes `(cal_mpro_drop, prob_drop, -cal_score)` instead
        of letting Python `min` break ties arbitrarily toward index 0 (`dose = 0.0`).
    """
    if not candidates:
        raise ValueError("candidates must be non-empty.")

    parsed: List[Dict[str, Any]] = []
    for idx, raw in enumerate(candidates):
        if not isinstance(raw, Mapping):
            continue
        dose_raw = raw["dose"] if "dose" in raw else raw.get("param")
        score_raw = raw.get("cal_score")
        drop_raw = raw.get("cal_mpro_drop")
        if dose_raw is None or score_raw is None or drop_raw is None:
            continue
        if isinstance(dose_raw, bool) or isinstance(score_raw, bool) or isinstance(drop_raw, bool):
            continue
        try:
            dose_f = float(dose_raw)
            score_f = float(score_raw)
            drop_f = float(drop_raw)
            marg_raw = raw.get("cal_marginal_mpro_drop", drop_f)
            prob_raw = raw.get("cal_mpro_prob_drop", 0.0)
            if isinstance(marg_raw, bool) or isinstance(prob_raw, bool):
                continue
            marg_f = float(marg_raw)
            prob_f = float(prob_raw)
        except (TypeError, ValueError, OverflowError):
            continue
        if not all(math.isfinite(v) for v in (dose_f, score_f, drop_f, marg_f, prob_f)):
            continue
        item = dict(raw)
        item["dose"] = dose_f
        item["param"] = dose_f
        item["cal_score"] = score_f
        item["cal_mpro_drop"] = drop_f
        item["cal_marginal_mpro_drop"] = marg_f
        item["cal_mpro_prob_drop"] = prob_f
        item["_orig_idx"] = idx
        parsed.append(item)

    if not parsed:
        raise ValueError("No valid finite calibration dose candidates supplied.")

    zero_cands = [c for c in parsed if c["dose"] == 0.0]
    base_score = float(zero_cands[0]["cal_score"]) if zero_cands else 0.0

    tier1 = [
        c
        for c in parsed
        if finite_metric_at_most(c["cal_mpro_drop"], max_mpro_drop)
        and finite_metric_at_most(c["cal_mpro_prob_drop"], max_prob_drop)
    ]
    if tier1:
        chosen = max(
            tier1,
            key=lambda c: (
                float(c["cal_score"]),
                -float(c["cal_marginal_mpro_drop"]),
                -float(c["cal_mpro_prob_drop"]),
                -abs(float(c["dose"])),
            ),
        )
        tier_name = "strict_compliant"
    else:
        tier2 = [
            c
            for c in parsed
            if finite_metric_at_most(c["cal_marginal_mpro_drop"], max_marginal_mpro_drop)
            and finite_metric_at_most(c["cal_mpro_prob_drop"], max_prob_drop)
            and float(c["cal_score"]) >= base_score + float(min_marginal_gain)
        ]
        if tier2:
            chosen = max(
                tier2,
                key=lambda c: (
                    float(c["cal_score"]),
                    -float(c["cal_marginal_mpro_drop"]),
                    -float(c["cal_mpro_prob_drop"]),
                    -abs(float(c["dose"])),
                ),
            )
            tier_name = "marginal_safe"
        else:
            chosen = min(
                parsed,
                key=lambda c: (
                    float(c["cal_mpro_drop"]),
                    float(c["cal_mpro_prob_drop"]),
                    -float(c["cal_score"]),
                    abs(float(c["dose"])),
                ),
            )
            tier_name = "safe_fallback"

    out = {k: v for k, v in chosen.items() if k != "_orig_idx"}
    out["selection_tier"] = tier_name
    out["base_cal_score"] = base_score
    out["gate_semantics_version"] = "starbody.fail_closed_gates.v1"
    return out


# ---------------------------------------------------------------------------
# 4. Clockless Proper-Time Broker & SHA-384 Chained Telemetry
# ---------------------------------------------------------------------------


@dataclass
class ClocklessAgentNode:
    """Mutable endogenous clock state for one participant in a clockless swarm."""

    agent_id: str
    proper_time_tau: float = 0.0
    refractory_gain: float = 1.0
    concordance_streak: int = 0
    wake_count: int = 0
    skip_count: int = 0
    consecutive_skips: int = 0
    last_state: Optional[torch.Tensor] = None
    anchor_state: Optional[torch.Tensor] = None
    last_observed_state: Optional[torch.Tensor] = None
    cumulative_path_drift: float = 0.0
    anchor_drift: float = 0.0
    slow_drip_alert_count: int = 0
    audit_wake_count: int = 0
    raw_override_count: int = 0


def _audit_wake_u01(seed_bytes: bytes, prev_sha384: str, agent_id: str, step_index: int) -> float:
    """Deterministic HMAC-SHA384 uniform `[0, 1)` draw for verifiable jittered audit wakes."""
    msg = f"{prev_sha384}|{agent_id}|{int(step_index)}".encode("utf-8")
    digest = hmac.new(seed_bytes, msg, hashlib.sha384).digest()
    return float(int.from_bytes(digest[:8], "big")) / float(1 << 64)


def verify_prehensive_telemetry_chain(entries: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Verifies SHA-384 chain continuity of `starbody.prehensive_telemetry.v1` records fail-closed."""
    prev_expected = "0" * 96
    for idx, entry in enumerate(entries):
        if not isinstance(entry, Mapping):
            raise StarbodyIntegrityError(f"Telemetry entry {idx} is not a mapping.")
        if entry.get("schema") != PREHENSIVE_TELEMETRY_SCHEMA:
            raise StarbodyIntegrityError(
                f"Telemetry entry {idx} invalid schema: {entry.get('schema')!r}."
            )
        if int(entry.get("step_index", -1)) != idx:
            raise StarbodyIntegrityError(
                f"Telemetry entry {idx} step_index mismatch: {entry.get('step_index')!r}."
            )
        if str(entry.get("prev_sha384", "")) != prev_expected:
            raise StarbodyIntegrityError(
                f"Telemetry entry {idx} prev_sha384 chain break."
            )
        claimed = str(entry.get("telemetry_sha384", ""))
        if len(claimed) != 96:
            raise StarbodyIntegrityError(f"Telemetry entry {idx} missing valid 96-hex SHA-384 digest.")
        body = {k: v for k, v in entry.items() if k != "telemetry_sha384"}
        computed = compute_digests(strict_json_bytes(body))["sha384"]
        if not hmac.compare_digest(computed, claimed):
            raise StarbodyIntegrityError(f"Telemetry entry {idx} SHA-384 digest mismatch (tampered).")
        prev_expected = claimed
    return {"verified": True, "num_entries": len(entries), "head_sha384": prev_expected}


def verify_audit_wake_schedule(
    entries: Sequence[Mapping[str, Any]],
    *,
    audit_seed: Union[bytes, str],
    audit_wake_prob: float,
) -> Dict[str, Any]:
    """
    Verifies both SHA-384 telemetry chain integrity and exact HMAC-SHA384 jittered
    audit-wake schedule adherence across `starbody.prehensive_telemetry.v1` entries.
    """
    chain_res = verify_prehensive_telemetry_chain(entries)
    p = float(audit_wake_prob)
    if not math.isfinite(p) or not (0.0 <= p <= 1.0):
        raise ValueError(f"audit_wake_prob must be finite in [0, 1], got {audit_wake_prob}.")
    seed_b = audit_seed.encode("utf-8") if isinstance(audit_seed, str) else bytes(audit_seed)
    if not seed_b:
        raise ValueError("audit_seed must be non-empty.")

    checked_wakes = 0
    for idx, entry in enumerate(entries):
        if "audit_wake_agents" not in entry:
            raise StarbodyIntegrityError(f"Telemetry entry {idx} missing 'audit_wake_agents'.")
        recorded = sorted(str(a) for a in entry["audit_wake_agents"])
        if idx == 0:
            expected: List[str] = []
        else:
            prev_sha = str(entry["prev_sha384"])
            agent_ids = sorted(str(a) for a in entry.get("proper_time_tau", {}).keys())
            expected = [
                aid
                for aid in agent_ids
                if p > 0.0 and _audit_wake_u01(seed_b, prev_sha, aid, idx) < p
            ]
        if recorded != expected:
            raise StarbodyIntegrityError(
                f"Telemetry entry {idx} audit_wake_agents mismatch: recorded={recorded}, expected={expected}."
            )
        checked_wakes += len(recorded)
    return {
        "verified": True,
        "num_entries": chain_res["num_entries"],
        "head_sha384": chain_res["head_sha384"],
        "audit_wake_total": checked_wakes,
    }


class ClocklessPrehensiveBroker:
    """
    Salience-gated multi-agent broker advancing endogenous proper-time `tau_i` on surprise
    with anti-egregore exponential refractory damping reset strictly on external verifier friction.

    Supports opt-in hardened slow-drip defense (`theta_anchor_drift`, `theta_cumulative_drift`),
    raw-spike override (`theta_raw_override`), refractory gain floor (`min_refractory_gain`),
    and verifiable HMAC-SHA384 jittered audit wakes (`audit_seed`, `audit_wake_prob`).
    Leaving those parameters at their defaults preserves legacy v5.9.1 record schemas identically.
    """

    def __init__(
        self,
        agent_ids: Sequence[str],
        *,
        theta_event: float = 0.08,
        concordance_thresh: float = 0.90,
        gamma_refrac: float = 0.45,
        max_quiescent_skip: int = 6,
        eps: float = 1e-12,
        theta_anchor_drift: Optional[float] = None,
        theta_cumulative_drift: Optional[float] = None,
        theta_raw_override: Optional[float] = None,
        min_refractory_gain: float = 0.0,
        audit_seed: Optional[Union[bytes, str]] = None,
        audit_wake_prob: float = 0.0,
    ) -> None:
        if not agent_ids:
            raise ValueError("agent_ids must be non-empty.")
        for name, val in (
            ("theta_anchor_drift", theta_anchor_drift),
            ("theta_cumulative_drift", theta_cumulative_drift),
            ("theta_raw_override", theta_raw_override),
        ):
            if val is not None:
                fv = float(val)
                if not math.isfinite(fv) or fv <= 0.0:
                    raise ValueError(f"{name} must be finite and > 0 when set, got {val}.")
        min_rg = float(min_refractory_gain)
        if not math.isfinite(min_rg) or not (0.0 <= min_rg <= 1.0):
            raise ValueError(f"min_refractory_gain must be finite in [0, 1], got {min_refractory_gain}.")
        aw_p = float(audit_wake_prob)
        if not math.isfinite(aw_p) or not (0.0 <= aw_p <= 1.0):
            raise ValueError(f"audit_wake_prob must be finite in [0, 1], got {audit_wake_prob}.")
        if aw_p > 0.0 and audit_seed is None:
            raise ValueError("audit_seed must be supplied when audit_wake_prob > 0.0.")
        seed_bytes: Optional[bytes] = None
        if audit_seed is not None:
            seed_bytes = audit_seed.encode("utf-8") if isinstance(audit_seed, str) else bytes(audit_seed)
            if not seed_bytes:
                raise ValueError("audit_seed must be non-empty when supplied.")

        self.nodes: Dict[str, ClocklessAgentNode] = {
            str(aid): ClocklessAgentNode(agent_id=str(aid)) for aid in agent_ids
        }
        self.agent_order: List[str] = [str(aid) for aid in agent_ids]
        self.theta_event = float(theta_event)
        self.concordance_thresh = float(concordance_thresh)
        self.gamma_refrac = float(gamma_refrac)
        self.max_quiescent_skip = max(1, int(max_quiescent_skip))
        self.eps = float(eps)
        self.theta_anchor_drift = float(theta_anchor_drift) if theta_anchor_drift is not None else None
        self.theta_cumulative_drift = float(theta_cumulative_drift) if theta_cumulative_drift is not None else None
        self.theta_raw_override = float(theta_raw_override) if theta_raw_override is not None else None
        self.min_refractory_gain = min_rg
        self._audit_seed_bytes = seed_bytes
        self.audit_wake_prob = aw_p
        self._hardened_enabled = bool(
            self.theta_anchor_drift is not None
            or self.theta_cumulative_drift is not None
            or self.theta_raw_override is not None
            or self.min_refractory_gain > 0.0
            or self.audit_wake_prob > 0.0
        )
        self.entries: List[Dict[str, Any]] = []
        self.reanchor_log: List[Dict[str, Any]] = []

    @classmethod
    def hardened(
        cls,
        agent_ids: Sequence[str],
        *,
        audit_seed: Union[bytes, str],
        theta_event: float = 0.08,
        theta_anchor_drift: float = 0.22,
        theta_cumulative_drift: float = 0.35,
        theta_raw_override: float = 0.30,
        min_refractory_gain: float = 0.15,
        audit_wake_prob: float = 0.20,
        max_quiescent_skip: int = 5,
        **kwargs: Any,
    ) -> "ClocklessPrehensiveBroker":
        """Convenience factory enabling slow-drip defense, raw override, and keyed audit wakes."""
        return cls(
            agent_ids,
            theta_event=theta_event,
            max_quiescent_skip=max_quiescent_skip,
            theta_anchor_drift=theta_anchor_drift,
            theta_cumulative_drift=theta_cumulative_drift,
            theta_raw_override=theta_raw_override,
            min_refractory_gain=min_refractory_gain,
            audit_seed=audit_seed,
            audit_wake_prob=audit_wake_prob,
            **kwargs,
        )

    def reanchor_agent(
        self,
        agent_id: str,
        *,
        attestation_sha384: str,
        new_state: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Explicitly advances an agent's pinned anchor state behind a 96-hex attestation digest."""
        aid = str(agent_id)
        if aid not in self.nodes:
            raise ValueError(f"Unknown agent_id '{aid}'.")
        att = str(attestation_sha384).strip().lower()
        if len(att) != 96 or any(ch not in "0123456789abcdef" for ch in att):
            raise ValueError("attestation_sha384 must be a valid 96-character lowercase hex SHA-384 digest.")
        nd = self.nodes[aid]
        if new_state is not None:
            v64 = new_state.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
            nrm = float(torch.linalg.norm(v64).item())
            target = (v64 / nrm) if nrm > self.eps else torch.zeros_like(v64)
        elif nd.last_observed_state is not None:
            target = nd.last_observed_state.clone()
        elif nd.last_state is not None:
            target = nd.last_state.clone()
        else:
            raise ValueError(f"Agent '{aid}' has no observed state and new_state was not provided.")
        nd.anchor_state = target.clone()
        nd.last_state = target.clone()
        nd.last_observed_state = target.clone()
        nd.cumulative_path_drift = 0.0
        nd.anchor_drift = 0.0
        nd.refractory_gain = 1.0
        nd.concordance_streak = 0
        rec = {
            "agent_id": aid,
            "attestation_sha384": att,
            "step_index": len(self.entries),
        }
        self.reanchor_log.append(rec)
        return dict(rec)

    @torch.no_grad()
    def step(
        self,
        agent_signals: Mapping[str, torch.Tensor],
        *,
        peer_concordance: Optional[float] = None,
        external_friction: float = 0.0,
        force_wake: bool = False,
        schlieren_snapshot: Optional[Union[SchlierenEpisodeMetrics, Mapping[str, Any]]] = None,
        pre_ending_snapshot: Optional[Union[PreEndingSweepReport, Mapping[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Advances proper-time clocks for salient agents and appends a SHA-384 sealed record."""
        ext_f = max(0.0, float(external_friction))
        conc = float(peer_concordance) if peer_concordance is not None else 0.0
        prev_sha = self.entries[-1]["telemetry_sha384"] if self.entries else ("0" * 96)
        step_idx = len(self.entries)

        vecs_norm: Dict[str, torch.Tensor] = {}
        for aid in self.agent_order:
            if aid not in agent_signals:
                raise ValueError(f"Missing signal vector for agent '{aid}'.")
            v64 = agent_signals[aid].detach().to(device="cpu", dtype=torch.float64).reshape(-1)
            nrm = float(torch.linalg.norm(v64).item())
            vecs_norm[aid] = (v64 / nrm) if nrm > self.eps else torch.zeros_like(v64)

        woken: List[str] = []
        skipped: List[str] = []
        slow_drip_alerts: List[str] = []
        raw_override_agents: List[str] = []
        audit_wake_agents: List[str] = []
        eff_novelties: Dict[str, float] = {}

        for aid in self.agent_order:
            nd = self.nodes[aid]
            cur_u = vecs_norm[aid]
            if ext_f > 0.0:
                nd.refractory_gain = 1.0
                nd.concordance_streak = 0
            elif conc >= self.concordance_thresh:
                nd.concordance_streak += 1
                nd.refractory_gain = max(
                    self.min_refractory_gain,
                    nd.refractory_gain * math.exp(-self.gamma_refrac),
                )

            if nd.last_observed_state is not None:
                step_delta = float(torch.linalg.norm(cur_u - nd.last_observed_state).item())
                nd.cumulative_path_drift += step_delta
            nd.last_observed_state = cur_u.clone()

            if nd.anchor_state is None:
                anchor_d = 0.0
            else:
                anchor_d = float(torch.linalg.norm(cur_u - nd.anchor_state).item())
            nd.anchor_drift = anchor_d

            if nd.last_state is None:
                e_raw = 1.0
                raw_override = False
                slow_drip = False
                audit_wake = False
            else:
                e_raw = float(torch.linalg.norm(cur_u - nd.last_state).item())
                raw_override = (self.theta_raw_override is not None) and (e_raw >= self.theta_raw_override)
                slow_drip = (
                    (self.theta_anchor_drift is not None and anchor_d >= self.theta_anchor_drift)
                    or (self.theta_cumulative_drift is not None and nd.cumulative_path_drift >= self.theta_cumulative_drift)
                )
                audit_wake = (
                    self._audit_seed_bytes is not None
                    and self.audit_wake_prob > 0.0
                    and _audit_wake_u01(self._audit_seed_bytes, prev_sha, aid, step_idx) < self.audit_wake_prob
                )

            if raw_override or slow_drip:
                nd.refractory_gain = 1.0
                nd.concordance_streak = 0
            if raw_override:
                nd.raw_override_count += 1
                raw_override_agents.append(aid)
            if slow_drip:
                nd.slow_drip_alert_count += 1
                slow_drip_alerts.append(aid)
            if audit_wake:
                nd.audit_wake_count += 1
                audit_wake_agents.append(aid)

            e_eff = e_raw * float(nd.refractory_gain)
            eff_novelties[aid] = round(e_eff, 6)

            should_wake = bool(
                nd.last_state is None
                or force_wake
                or ext_f > 0.0
                or e_eff >= self.theta_event
                or nd.consecutive_skips >= self.max_quiescent_skip
                or raw_override
                or slow_drip
                or audit_wake
            )
            if should_wake:
                if nd.anchor_state is None:
                    nd.anchor_state = cur_u.clone()
                nd.proper_time_tau += max(e_eff, 1e-6)
                nd.wake_count += 1
                nd.consecutive_skips = 0
                nd.last_state = cur_u.clone()
                woken.append(aid)
            else:
                nd.skip_count += 1
                nd.consecutive_skips += 1
                skipped.append(aid)

        schl_dict: Optional[Dict[str, Any]] = None
        if isinstance(schlieren_snapshot, SchlierenEpisodeMetrics):
            schl_dict = schlieren_snapshot.to_dict()
        elif isinstance(schlieren_snapshot, Mapping):
            schl_dict = dict(schlieren_snapshot)

        pe_dict: Optional[Dict[str, Any]] = None
        if isinstance(pre_ending_snapshot, PreEndingSweepReport):
            pe_dict = pre_ending_snapshot.to_dict()
        elif isinstance(pre_ending_snapshot, Mapping):
            pe_dict = dict(pre_ending_snapshot)

        body: Dict[str, Any] = {
            "schema": PREHENSIVE_TELEMETRY_SCHEMA,
            "step_index": step_idx,
            "prev_sha384": prev_sha,
            "woken_agents": woken,
            "skipped_agents": skipped,
            "proper_time_tau": {aid: round(self.nodes[aid].proper_time_tau, 6) for aid in self.agent_order},
            "refractory_gain": {aid: round(self.nodes[aid].refractory_gain, 6) for aid in self.agent_order},
            "effective_novelty": eff_novelties,
            "external_friction": round(ext_f, 6),
            "peer_concordance": round(conc, 6),
            "schlieren_snapshot": schl_dict,
            "pre_ending_snapshot": pe_dict,
        }
        if self._hardened_enabled:
            body["slow_drip_alerts"] = sorted(slow_drip_alerts)
            body["raw_override_agents"] = sorted(raw_override_agents)
            body["audit_wake_agents"] = sorted(audit_wake_agents)
            body["anchor_drift"] = {aid: round(self.nodes[aid].anchor_drift, 6) for aid in self.agent_order}
            body["cumulative_path_drift"] = {
                aid: round(self.nodes[aid].cumulative_path_drift, 6) for aid in self.agent_order
            }
        digest = compute_digests(strict_json_bytes(body))["sha384"]
        body["telemetry_sha384"] = digest
        self.entries.append(body)
        return body

    def summary(self) -> Dict[str, Any]:
        total_wakes = sum(nd.wake_count for nd in self.nodes.values())
        total_skips = sum(nd.skip_count for nd in self.nodes.values())
        total_slots = max(1, total_wakes + total_skips)
        out: Dict[str, Any] = {
            "schema": PREHENSIVE_TELEMETRY_SCHEMA,
            "steps": len(self.entries),
            "total_wakes": total_wakes,
            "total_skips": total_skips,
            "forward_pass_savings_ratio": round(float(total_skips) / float(total_slots), 6),
            "proper_time_tau": {aid: round(self.nodes[aid].proper_time_tau, 6) for aid in self.agent_order},
            "refractory_gain": {aid: round(self.nodes[aid].refractory_gain, 6) for aid in self.agent_order},
            "head_sha384": self.entries[-1]["telemetry_sha384"] if self.entries else ("0" * 96),
        }
        if self._hardened_enabled:
            out["slow_drip_alert_total"] = sum(nd.slow_drip_alert_count for nd in self.nodes.values())
            out["raw_override_total"] = sum(nd.raw_override_count for nd in self.nodes.values())
            out["audit_wake_total"] = sum(nd.audit_wake_count for nd in self.nodes.values())
            out["max_anchor_drift"] = round(
                max((nd.anchor_drift for nd in self.nodes.values()), default=0.0), 6
            )
            out["max_cumulative_path_drift"] = round(
                max((nd.cumulative_path_drift for nd in self.nodes.values()), default=0.0), 6
            )
        return out


__all__ = [
    "PREHENSIVE_TELEMETRY_SCHEMA",
    "ClocklessAgentNode",
    "ClocklessPrehensiveBroker",
    "InterventionalEchoCalibrator",
    "InterventionalEchoMetrics",
    "InterventionalEchoProbe",
    "LogitHorizonReport",
    "LogitSubspaceHorizonProbe",
    "MultiLayerPrehensiveCLoRAStack",
    "PreEndingHorizonProbe",
    "PreEndingSweepReport",
    "PrehensiveCLoRARouter",
    "PrehensiveGateConfig",
    "PrehensiveSOKRouter",
    "SchlierenCalibrator",
    "SchlierenEchoLens",
    "SchlierenEpisodeMetrics",
    "SignedPrehensionGate",
    "effective_spectral_rank_f64",
    "orthonormalize_f64",
    "pool_last_valid_token",
    "select_stabilized_prehension_dose",
    "skew_symmetrize_f64",
    "verify_audit_wake_schedule",
    "verify_prehensive_telemetry_chain",
]
