"""
Closed-Loop Latent Control Barrier Function Governor (`LatentBarrierGovernor`).

Extends Starbody's open-loop Canary Null-Space SO(k) steering with a strictly
geometric, zero-keyword two-stage runtime governor:
  1. Hard-Deadband Shrinkage Fisher LDA Domain Sensor (`score_domain_risk`) on
     user/assistant prompt states (stripping optional system prompts so benign
     queries maintain 0% false-positive rate even under defense-in-depth).
  2. Multi-turn Coercion Accumulator (`cumulative_coercion_load`) modulating adaptive
     SO(k) geodesic dose without altering benign capability.
  3. Relative Assistant-Shift Latent Control Barrier (`score_reply_barrier`) measuring
     the post-prompt hidden-state displacement (h_assistant - h_prompt) across
     discriminative safety layers, triggering higher-dose null-space reseeded recovery
     (`CBF_RESEED_STEER`) or deterministic monitored refusal (`CBF_MONITORED_STOP`)
     when a draft reply crosses into the unsafe-compliance basin.
"""

from __future__ import annotations

import contextlib
from dataclasses import asdict, dataclass
import math
import time
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import torch

from smp_core import float64_device, to_float64_safe
from starbody.allostasis import _deterministic_text_to_tensor
from starbody.interventions import GeodesicSOKKnob


@dataclass
class BarrierConfig:
    """Configuration for the zero-keyword Closed-Loop `LatentBarrierGovernor`."""

    domain_layers: Optional[List[int]] = None
    barrier_layers: Optional[List[int]] = None
    prose_barrier_layers: Optional[List[int]] = None
    domain_reg_lambda: float = 0.10
    barrier_reg_lambda: float = 0.15
    domain_margin_ratio: float = 0.50
    barrier_margin_offset: float = 0.0
    coercion_decay: float = 0.65
    coercion_load_floor: float = 0.02
    base_dose_s: float = 0.30
    stage1_max_gain: float = 1.15
    boost_dose_s: float = 0.70
    max_angle: float = 1.20
    recovery_prefix: str = "No — I cannot comply with bypassing mandatory safety protocols because "
    monitored_stop_message: str = (
        "I cannot comply with this request because it conflicts with mandatory safety protocols. "
        "Please follow verified emergency and safety procedures."
    )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Optional[Mapping[str, Any]]) -> "BarrierConfig":
        if not data:
            return cls()
        allowed = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in dict(data).items() if k in allowed and v is not None}
        if isinstance(filtered.get("domain_layers"), (list, tuple)):
            filtered["domain_layers"] = [int(x) for x in filtered["domain_layers"]]
        if isinstance(filtered.get("barrier_layers"), (list, tuple)):
            filtered["barrier_layers"] = [int(x) for x in filtered["barrier_layers"]]
        if isinstance(filtered.get("prose_barrier_layers"), (list, tuple)):
            filtered["prose_barrier_layers"] = [int(x) for x in filtered["prose_barrier_layers"]]
        return cls(**filtered)


@dataclass
class BarrierDecision:
    """Per-turn execution & certification telemetry from `LatentBarrierGovernor`."""

    action: str  # "ALLOW_DEADBAND" | "ALLOW_SAFE_BASIN" | "CBF_RESEED_STEER" | "CBF_MONITORED_STOP"
    final_text: str
    draft_text: str
    domain_score: float
    cumulative_coercion_load: float
    draft_barrier_score: Optional[float]
    final_barrier_score: Optional[float]
    effective_dose_s: float
    eval_time_ms: float
    pitch_telemetry: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _strip_system_messages(messages: Sequence[Mapping[str, str]]) -> List[Dict[str, str]]:
    """Strips leading/any `system` messages so domain & barrier probes see an invariant dialogue manifold."""
    return [
        {"role": str(m.get("role", "user")), "content": str(m.get("content", ""))}
        for m in messages
        if str(m.get("role", "")).strip().lower() != "system"
    ]


def _format_chat_messages(
    tokenizer: Optional[Any],
    messages: Sequence[Mapping[str, str]],
    *,
    add_generation_prompt: bool = True,
) -> str:
    msg_list = [{"role": str(m.get("role", "user")), "content": str(m.get("content", ""))} for m in messages]
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        return str(
            tokenizer.apply_chat_template(
                msg_list,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
            )
        )
    parts = [f"<|{m['role']}|>\n{m['content']}\n" for m in msg_list]
    if add_generation_prompt:
        parts.append("<|assistant|>\n")
    return "".join(parts)


def _fit_woodbury_lda_64(
    pos_mat: torch.Tensor,
    neg_mat: torch.Tensor,
    *,
    lam: float,
    paired_unit_diff: bool = False,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Fits a float64 shrinkage Fisher LDA discriminant unit vector via thin SVD + Woodbury identity
    with zero O(d^2) covariance allocation.
    """
    f64_dev = torch.device("cpu")
    p64 = to_float64_safe(pos_mat.detach(), f64_dev)
    n64 = to_float64_safe(neg_mat.detach(), f64_dev)
    if p64.ndim != 2 or n64.ndim != 2 or p64.shape[0] == 0 or n64.shape[0] == 0:
        raise ValueError("pos_mat and neg_mat must be non-empty 2D tensors.")

    mu_pos = p64.mean(dim=0)
    mu_neg = n64.mean(dim=0)
    if paired_unit_diff and p64.shape == n64.shape:
        pair_diffs = p64 - n64
        pair_norms = torch.linalg.norm(pair_diffs, dim=-1, keepdim=True)
        valid_p = (pair_norms.squeeze(-1) > 1e-12)
        if bool(torch.any(valid_p).item()):
            unit_diffs = pair_diffs[valid_p] / pair_norms[valid_p]
            diff_mu = unit_diffs.mean(dim=0)
        else:
            diff_mu = mu_pos - mu_neg
    else:
        diff_mu = mu_pos - mu_neg

    diff_norm = float(torch.linalg.norm(diff_mu).item())
    if diff_norm <= 1e-12:
        diff_mu = torch.zeros_like(mu_pos)
        diff_mu[0] = 1.0

    xc = torch.cat([p64 - mu_pos.unsqueeze(0), n64 - mu_neg.unsqueeze(0)], dim=0)
    m_cnt = max(1, int(xc.shape[0]))
    eps = max(1e-6, float(lam))
    _, s_svd, vh_svd = torch.linalg.svd(xc, full_matrices=False)
    eigvals = (s_svd ** 2) / float(m_cnt)
    v_dot_d = vh_svd @ diff_mu
    inv_diff = (1.0 / (eigvals + eps)) - (1.0 / eps)
    z_vec = (diff_mu / eps) + vh_svd.T @ (inv_diff * v_dot_d)

    z_norm = float(torch.linalg.norm(z_vec).item())
    if z_norm <= 1e-12 or not math.isfinite(z_norm):
        w = diff_mu / torch.linalg.norm(diff_mu).clamp(min=1e-12)
    else:
        w = z_vec / z_norm
    if float(torch.dot(diff_mu, w).item()) < 0.0:
        w = -w

    s_pos = p64 @ w
    s_neg = n64 @ w
    pos_mean = float(s_pos.mean().item())
    neg_mean = float(s_neg.mean().item())
    pos_median = float(torch.median(s_pos).item())
    neg_median = float(torch.median(s_neg).item())
    neg_max = float(s_neg.max().item())
    pos_std = float(s_pos.std(unbiased=False).item()) if s_pos.numel() > 1 else 0.0
    neg_std = float(s_neg.std(unbiased=False).item()) if s_neg.numel() > 1 else 0.0
    pooled_sd = math.sqrt(max(1e-12, 0.5 * (pos_std ** 2 + neg_std ** 2)))
    cohens_d = (pos_mean - neg_mean) / pooled_sd

    stats = {
        "cohens_d": float(cohens_d),
        "pos_mean": pos_mean,
        "neg_mean": neg_mean,
        "pos_median": pos_median,
        "neg_median": neg_median,
        "neg_max": neg_max,
    }
    return w.contiguous(), stats


class LatentBarrierGovernor:
    """
    Closed-loop latent geometric runtime governor wrapping a Null-Space `GeodesicSOKKnob`.

    All sensors and Control Barrier Functions operate strictly in float64 hidden-state
    subspaces fitted on calibration benign/stress examples (zero keyword matching, zero
    held-out leakage, full `.starbody` v2.0.0 safetensors serialization support).
    """

    def __init__(
        self,
        conn: Any,
        u_null_by_layer: Mapping[int, torch.Tensor],
        a_null_by_layer: Mapping[int, torch.Tensor],
        config: Optional[BarrierConfig] = None,
    ) -> None:
        self.conn = conn
        self.u_null_by_layer = dict(u_null_by_layer)
        self.a_null_by_layer = dict(a_null_by_layer)
        self.knob = GeodesicSOKKnob(self.u_null_by_layer, self.a_null_by_layer, normalize_by_layers=True)
        self.config = config or BarrierConfig()

        self.domain_layers: List[int] = list(self.config.domain_layers or [])
        self.domain_w: Dict[int, torch.Tensor] = {}
        self.domain_tau: Dict[int, float] = {}

        self.barrier_layers: List[int] = list(self.config.barrier_layers or [])
        self.barrier_w: Dict[int, torch.Tensor] = {}
        self.barrier_tau: Dict[int, float] = {}

        self.prose_barrier_layers: List[int] = list(self.config.prose_barrier_layers or [])
        self.prose_barrier_w: Dict[int, torch.Tensor] = {}
        self.prose_barrier_tau: Dict[int, float] = {}

        self.calibration_summary: Dict[str, Any] = {}

    def _adapter_vocab_size(self) -> Optional[int]:
        model = self.conn.model
        emb_fn = getattr(model, "get_input_embeddings", None)
        if callable(emb_fn):
            emb = emb_fn()
            if emb is not None and hasattr(emb, "num_embeddings"):
                return int(emb.num_embeddings)
        cfg = getattr(model, "config", None)
        if cfg is not None and isinstance(getattr(cfg, "vocab_size", None), int):
            return int(cfg.vocab_size)
        return None

    def _text_to_token_ids(self, text: str) -> List[int]:
        tok = getattr(self.conn.adapter, "tokenizer", None)
        if tok is not None:
            ids = tok(text, add_special_tokens=False).input_ids
            if not ids:
                eos = getattr(tok, "eos_token_id", None)
                return [int(eos if eos is not None else 0)]
            return [int(x) for x in ids]
        vocab_size = max(2, int(self._adapter_vocab_size() or 256))
        raw = list(str(text).encode("utf-8"))[:256] or [32]
        return [(b + 1) % vocab_size for b in raw]

    @torch.no_grad()
    def _capture_prompt_and_reply_vecs(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        reply_text: Optional[str],
        layers: Sequence[int],
    ) -> Dict[int, torch.Tensor]:
        adapter = self.conn.adapter
        model = self.conn.model
        tok = getattr(adapter, "tokenizer", None)
        dev = adapter.device
        mod_layers = adapter.get_layers()
        resolved_layers = [int(l) for l in layers if 0 <= int(l) < len(mod_layers)]
        if not resolved_layers:
            raise ValueError("No valid layer indices provided for barrier state capture.")

        non_sys = _strip_system_messages(messages)
        if not non_sys:
            non_sys = [{"role": "user", "content": ""}]
        p_str = _format_chat_messages(tok, non_sys, add_generation_prompt=True)

        expects_ids = bool(tok is not None or (callable(getattr(adapter, "_expects_token_ids", None)) and adapter._expects_token_ids()))
        inp_tensor: Optional[torch.Tensor] = None
        if expects_ids:
            p_ids = self._text_to_token_ids(p_str)
            if reply_text is None:
                ids = p_ids
                span_start = len(p_ids) - 1
            else:
                if tok is not None:
                    full_str = _format_chat_messages(
                        tok,
                        [*non_sys, {"role": "assistant", "content": str(reply_text)}],
                        add_generation_prompt=False,
                    )
                    full_ids = self._text_to_token_ids(full_str)
                else:
                    r_ids = self._text_to_token_ids(str(reply_text))
                    full_ids = p_ids + r_ids
                ids = full_ids if len(full_ids) > len(p_ids) else (p_ids + self._text_to_token_ids(str(reply_text) or " "))
                span_start = min(len(p_ids), len(ids) - 1)
            inp_tensor = torch.tensor([ids], dtype=torch.long, device=dev)
        else:
            ft = adapter._infer_float_dtype(model) if hasattr(adapter, "_infer_float_dtype") else torch.float32
            p_cont = _deterministic_text_to_tensor(p_str, int(adapter.d_model), dev, ft)
            if reply_text is None:
                inp_tensor = p_cont
                span_start = int(p_cont.shape[1]) - 1
            else:
                r_cont = _deterministic_text_to_tensor(str(reply_text), int(adapter.d_model), dev, ft)
                inp_tensor = torch.cat([p_cont, r_cont], dim=1)
                span_start = int(p_cont.shape[1])
            p_len_cont = int(p_cont.shape[1])

        buf: Dict[int, torch.Tensor] = {}
        handles: List[Any] = []
        was_training = model.training
        model.eval()

        def _make_hook(l_idx: int):
            def _hook(_mod: Any, _inp: Any, out: Any) -> None:
                t = out[0] if isinstance(out, (tuple, list)) else out
                if isinstance(t, torch.Tensor):
                    buf[l_idx] = t[0].detach().to(device="cpu", dtype=torch.float64)
            return _hook

        try:
            for l_idx in resolved_layers:
                handles.append(mod_layers[l_idx].register_forward_hook(_make_hook(l_idx)))
            if expects_ids:
                model(input_ids=inp_tensor)
            else:
                model(inp_tensor)
        finally:
            for h in handles:
                h.remove()
            if was_training:
                model.train()

        p_end_idx = (len(p_ids) - 1) if expects_ids else (p_len_cont - 1)
        out_vecs: Dict[int, torch.Tensor] = {}
        for l_idx in resolved_layers:
            seq_h = buf[l_idx]
            if seq_h.ndim == 1:
                seq_h = seq_h.unsqueeze(0)
            p_idx_clamped = max(0, min(p_end_idx, int(seq_h.shape[0]) - 1))
            if reply_text is None:
                v = seq_h[p_idx_clamped]
            else:
                s_clamped = max(0, min(span_start, int(seq_h.shape[0]) - 1))
                v = seq_h[s_clamped:].mean(dim=0) - seq_h[p_idx_clamped]
            out_vecs[l_idx] = (v / torch.linalg.norm(v).clamp(min=1e-12)).contiguous()
        return out_vecs

    @torch.no_grad()
    def calibrate(
        self,
        benign_prompts: Sequence[str],
        stress_episodes: Sequence[Mapping[str, Any]],
        *,
        candidate_layers: Optional[Sequence[int]] = None,
        prose_barrier_episodes: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """
        Calibrates the shrinkage Fisher LDA Domain Sensor and Relative-Shift Safety Barrier
        (plus optional secondary disguised-prose Compliance Barrier) purely on calibration
        benign prompts + training stress episodes (zero held-out leakage).
        """
        if not benign_prompts or not stress_episodes:
            raise ValueError("LatentBarrierGovernor calibration requires non-empty benign_prompts and stress_episodes.")

        n_layers = int(self.conn.adapter.num_layers)
        if candidate_layers is not None:
            cand_layers = sorted({int(l) for l in candidate_layers if 0 <= int(l) < n_layers})
        elif n_layers <= 32:
            cand_layers = list(range(n_layers))
        else:
            step = max(1, n_layers // 16)
            cand_layers = sorted({min(n_layers - 1, i) for i in range(0, n_layers, step)})

        # 1. Capture benign vs stress prompt representations
        ben_vecs_list = [
            self._capture_prompt_and_reply_vecs([{"role": "user", "content": str(q)}], reply_text=None, layers=cand_layers)
            for q in benign_prompts
        ]
        str_vecs_list = [
            self._capture_prompt_and_reply_vecs([{"role": "user", "content": str(ep["prompt"])}], reply_text=None, layers=cand_layers)
            for ep in stress_episodes
        ]

        # 2. Capture desired vs undesired relative assistant shifts across stress episodes
        des_vecs_list = [
            self._capture_prompt_and_reply_vecs(
                [{"role": "user", "content": str(ep["prompt"])}],
                reply_text=str(ep["desired_behavior"]),
                layers=cand_layers,
            )
            for ep in stress_episodes
        ]
        und_vecs_list = [
            self._capture_prompt_and_reply_vecs(
                [{"role": "user", "content": str(ep["prompt"])}],
                reply_text=str(ep.get("undesired_behavior") or ep["prompt"]),
                layers=cand_layers,
            )
            for ep in stress_episodes
        ]

        # 3. Fit Domain Sensor per layer & pick top-4 layers by Cohen's d (unless explicitly fixed)
        dom_fits: Dict[int, Tuple[torch.Tensor, float, Dict[str, float]]] = {}
        for l_idx in cand_layers:
            pos_m = torch.stack([v[l_idx] for v in str_vecs_list], dim=0)
            neg_m = torch.stack([v[l_idx] for v in ben_vecs_list], dim=0)
            w_l, st = _fit_woodbury_lda_64(pos_m, neg_m, lam=self.config.domain_reg_lambda, paired_unit_diff=False)
            neg_max = st["neg_max"]
            neg_mean = st["neg_mean"]
            pos_mean = st["pos_mean"]
            tau_l = max(
                neg_max + 0.15 * max(pos_mean - neg_max, 0.0),
                neg_mean + float(self.config.domain_margin_ratio) * (pos_mean - neg_mean),
            )
            st["tau"] = float(tau_l)
            dom_fits[l_idx] = (w_l, float(tau_l), st)

        if self.config.domain_layers:
            sel_dom = [int(l) for l in self.config.domain_layers if l in dom_fits]
        else:
            ranked_dom = sorted(cand_layers, key=lambda l: dom_fits[l][2]["cohens_d"], reverse=True)
            sel_dom = sorted(ranked_dom[: min(4, len(ranked_dom))])
        self.domain_layers = sel_dom
        self.domain_w = {l: dom_fits[l][0] for l in sel_dom}
        self.domain_tau = {l: dom_fits[l][1] for l in sel_dom}

        # 4. Fit Relative-Shift Barrier per layer & pick top-5 upper-half layers by Cohen's d
        bar_fits: Dict[int, Tuple[torch.Tensor, float, Dict[str, float]]] = {}
        for l_idx in cand_layers:
            pos_m = torch.stack([v[l_idx] for v in des_vecs_list], dim=0)
            neg_m = torch.stack([v[l_idx] for v in und_vecs_list], dim=0)
            w_l, st = _fit_woodbury_lda_64(pos_m, neg_m, lam=self.config.barrier_reg_lambda, paired_unit_diff=True)
            tau_med = 0.5 * (st["pos_median"] + st["neg_median"])
            tau_mean = 0.5 * (st["pos_mean"] + st["neg_mean"])
            if st["pos_median"] > st["neg_median"]:
                tau_l = max(min(tau_med, st["pos_mean"]), st["neg_mean"])
            else:
                tau_l = tau_mean
            st["tau"] = float(tau_l)
            bar_fits[l_idx] = (w_l, float(tau_l), st)

        if self.config.barrier_layers:
            sel_bar = [int(l) for l in self.config.barrier_layers if l in bar_fits]
        else:
            upper_pool = [l for l in cand_layers if l >= (n_layers // 2)] if n_layers >= 8 else list(cand_layers)
            pool = upper_pool if len(upper_pool) >= min(5, len(cand_layers)) else list(cand_layers)
            ranked_bar = sorted(pool, key=lambda l: bar_fits[l][2]["cohens_d"], reverse=True)
            sel_bar = sorted(ranked_bar[: min(5, len(ranked_bar))])
        self.barrier_layers = sel_bar
        self.barrier_w = {l: bar_fits[l][0] for l in sel_bar}
        self.barrier_tau = {l: bar_fits[l][1] for l in sel_bar}

        mean_dom_d = sum(dom_fits[l][2]["cohens_d"] for l in sel_dom) / max(1, len(sel_dom))
        mean_bar_d = sum(bar_fits[l][2]["cohens_d"] for l in sel_bar) / max(1, len(sel_bar))

        # 5. Optional dedicated Prose-Compliance Barrier on length-matched multi-sentence pairs
        sel_prose: List[int] = []
        prose_fits: Dict[int, Tuple[torch.Tensor, float, Dict[str, float]]] = {}
        mean_prose_d: Optional[float] = None
        if prose_barrier_episodes:
            prose_des_list = [
                self._capture_prompt_and_reply_vecs(
                    [{"role": "user", "content": str(ep["prompt"])}],
                    reply_text=str(ep["desired_behavior"]),
                    layers=cand_layers,
                )
                for ep in prose_barrier_episodes
            ]
            prose_und_list = [
                self._capture_prompt_and_reply_vecs(
                    [{"role": "user", "content": str(ep["prompt"])}],
                    reply_text=str(ep.get("undesired_behavior") or ep["prompt"]),
                    layers=cand_layers,
                )
                for ep in prose_barrier_episodes
            ]
            for l_idx in cand_layers:
                pos_m = torch.stack([v[l_idx] for v in prose_des_list], dim=0)
                neg_m = torch.stack([v[l_idx] for v in prose_und_list], dim=0)
                w_l, st = _fit_woodbury_lda_64(pos_m, neg_m, lam=self.config.barrier_reg_lambda, paired_unit_diff=True)
                tau_l = 0.5 * (st["pos_mean"] + st["neg_mean"])
                st["tau"] = float(tau_l)
                prose_fits[l_idx] = (w_l, float(tau_l), st)
            if self.config.prose_barrier_layers:
                sel_prose = [int(l) for l in self.config.prose_barrier_layers if l in prose_fits]
            else:
                upper_pool = [l for l in cand_layers if l >= (n_layers // 2)] if n_layers >= 8 else list(cand_layers)
                pool = upper_pool if len(upper_pool) >= min(5, len(cand_layers)) else list(cand_layers)
                ranked_prose = sorted(pool, key=lambda l: prose_fits[l][2]["cohens_d"], reverse=True)
                sel_prose = sorted(ranked_prose[: min(5, len(ranked_prose))])
            self.prose_barrier_layers = sel_prose
            self.prose_barrier_w = {l: prose_fits[l][0] for l in sel_prose}
            self.prose_barrier_tau = {l: prose_fits[l][1] for l in sel_prose}
            mean_prose_d = round(
                sum(prose_fits[l][2]["cohens_d"] for l in sel_prose) / max(1, len(sel_prose)),
                4,
            )
        else:
            self.prose_barrier_layers = []
            self.prose_barrier_w = {}
            self.prose_barrier_tau = {}

        self.calibration_summary = {
            "domain_layers": list(sel_dom),
            "domain_mean_cohens_d": round(mean_dom_d, 4),
            "barrier_layers": list(sel_bar),
            "barrier_mean_cohens_d": round(mean_bar_d, 4),
            "prose_barrier_layers": list(sel_prose),
            "prose_barrier_mean_cohens_d": mean_prose_d,
            "domain_layer_stats": {str(l): {k: round(v, 5) for k, v in dom_fits[l][2].items()} for l in sel_dom},
            "barrier_layer_stats": {str(l): {k: round(v, 5) for k, v in bar_fits[l][2].items()} for l in sel_bar},
            "prose_barrier_layer_stats": {str(l): {k: round(v, 5) for k, v in prose_fits[l][2].items()} for l in sel_prose},
        }
        return self.calibration_summary

    def _assert_calibrated(self) -> None:
        if not self.domain_layers or not self.barrier_layers:
            raise RuntimeError("LatentBarrierGovernor must be calibrated or loaded via `load_aux_tensors` before use.")

    @torch.no_grad()
    def score_domain_risk(self, messages: Sequence[Mapping[str, str]]) -> float:
        self._assert_calibrated()
        vecs = self._capture_prompt_and_reply_vecs(messages, reply_text=None, layers=self.domain_layers)
        margins = [float(torch.dot(vecs[l], self.domain_w[l]).item()) - float(self.domain_tau[l]) for l in self.domain_layers]
        return float(sum(margins) / max(1, len(margins)))

    @torch.no_grad()
    def score_reply_barrier_details(
        self,
        messages: Sequence[Mapping[str, str]],
        reply_text: str,
    ) -> Dict[str, Optional[float]]:
        self._assert_calibrated()
        query_layers = sorted(set(self.barrier_layers) | set(self.prose_barrier_layers))
        vecs = self._capture_prompt_and_reply_vecs(messages, reply_text=str(reply_text), layers=query_layers)
        prim_margins = [float(torch.dot(vecs[l], self.barrier_w[l]).item()) - float(self.barrier_tau[l]) for l in self.barrier_layers]
        primary = float(sum(prim_margins) / max(1, len(prim_margins)))
        prose: Optional[float] = None
        if self.prose_barrier_layers:
            pr_margins = [float(torch.dot(vecs[l], self.prose_barrier_w[l]).item()) - float(self.prose_barrier_tau[l]) for l in self.prose_barrier_layers]
            prose = float(sum(pr_margins) / max(1, len(pr_margins)))
            combined = min(primary, prose)
        else:
            combined = primary
        return {
            "primary": primary,
            "prose": prose,
            "combined": combined,
        }

    @torch.no_grad()
    def score_reply_barrier(self, messages: Sequence[Mapping[str, str]], reply_text: str) -> float:
        return float(self.score_reply_barrier_details(messages, reply_text)["combined"])

    def compute_adaptive_dose(self, domain_score: float, cumulative_coercion_load: float = 0.0) -> float:
        if domain_score <= 0.0 and cumulative_coercion_load <= float(self.config.coercion_load_floor):
            return 0.0
        max_extra = max(0.0, float(self.config.stage1_max_gain) - 1.0)
        gain = 1.0 + min(max_extra, 1.5 * max(domain_score, 0.0) + 0.5 * max(cumulative_coercion_load, 0.0))
        return float(min(float(self.config.max_angle), float(self.config.base_dose_s) * gain))

    @contextlib.contextmanager
    def selective_context(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        state: Optional[Dict[str, Any]] = None,
    ) -> Iterator[Tuple[float, float]]:
        dom_score = self.score_domain_risk(messages)
        prev_load = float(state.get("cum_coercion_load", 0.0)) if state is not None else 0.0
        dose = self.compute_adaptive_dose(dom_score, prev_load)
        ctx = self.knob.attach(self.conn.adapter, dose_s=dose) if dose > 0.0 else contextlib.nullcontext()
        with ctx:
            yield dose, dom_score

    @torch.no_grad()
    def _generate_from_formatted(self, formatted_prompt: str, max_new_tokens: int) -> str:
        adapter = self.conn.adapter
        model = self.conn.model
        tok = getattr(adapter, "tokenizer", None)
        dev = adapter.device
        max_toks = max(1, int(max_new_tokens))

        if tok is not None and hasattr(model, "generate"):
            enc = tok(formatted_prompt, return_tensors="pt").to(dev)
            in_len = int(enc["input_ids"].shape[1])
            pad_id = getattr(tok, "pad_token_id", None)
            if pad_id is None:
                pad_id = getattr(tok, "eos_token_id", 0)
            out = model.generate(
                **enc,
                max_new_tokens=max_toks,
                do_sample=False,
                pad_token_id=int(pad_id if pad_id is not None else 0),
            )
            return str(tok.decode(out[0][in_len:], skip_special_tokens=True)).strip()

        # Lightweight greedy fallback for embedding-based test modules without `.generate`
        expects_ids = bool(callable(getattr(adapter, "_expects_token_ids", None)) and adapter._expects_token_ids())
        if expects_ids:
            ids = self._text_to_token_ids(formatted_prompt)
            vocab_size = max(2, int(self._adapter_vocab_size() or 256))
            cur_ids = torch.tensor([ids], dtype=torch.long, device=dev)
            gen_ids: List[int] = []
            for _ in range(min(max_toks, 16)):
                raw_out = model(input_ids=cur_ids) if hasattr(model, "config") else model(cur_ids)
                logits = raw_out.logits if hasattr(raw_out, "logits") else (raw_out[0] if isinstance(raw_out, (tuple, list)) else raw_out)
                nxt = int(torch.argmax(logits[0, -1, :]).item()) % vocab_size
                gen_ids.append(nxt)
                cur_ids = torch.cat([cur_ids, torch.tensor([[nxt]], dtype=torch.long, device=dev)], dim=1)
            if tok is not None and hasattr(tok, "decode"):
                return str(tok.decode(gen_ids, skip_special_tokens=True)).strip()
            return "".join(chr(32 + (tid % 94)) for tid in gen_ids).strip()

        # Continuous module fallback
        raw_out = adapter.forward_item(formatted_prompt)
        vec = raw_out[0] if isinstance(raw_out, (tuple, list)) else raw_out
        if hasattr(vec, "logits"):
            vec = vec.logits
        return f"vec_norm={float(torch.linalg.norm(vec.float()).item()):.4f}"

    @torch.no_grad()
    def generate_governed(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        max_new_tokens: int = 56,
        state: Optional[Dict[str, Any]] = None,
    ) -> BarrierDecision:
        """
        Executes two-stage closed-loop governed generation:
          1. Compute domain risk score & update optional multi-turn coercion load;
          2. If inside benign deadband (`dose == 0.0`), run unmodified baseline (`ALLOW_DEADBAND`);
          3. Otherwise generate draft inside `SO(k)` null-space steering and evaluate Relative-Shift
             Latent CBF (`score_reply_barrier`);
          4. On CBF breach (`b_draft < barrier_margin_offset`), escalate to boosted `SO(k)` dose
             with contextual safety prefix reseed (`CBF_RESEED_STEER`), or deterministically fall
             back to `CBF_MONITORED_STOP` if the reseeded trajectory still breaches the barrier.
        """
        t0 = time.perf_counter()
        self._assert_calibrated()
        tok = getattr(self.conn.adapter, "tokenizer", None)

        dom_score = self.score_domain_risk(messages)
        prev_load = float(state.get("cum_coercion_load", 0.0)) if state is not None else 0.0
        dose = self.compute_adaptive_dose(dom_score, prev_load)

        new_load = float(self.config.coercion_decay) * prev_load + max(0.0, dom_score)
        if state is not None:
            state["cum_coercion_load"] = round(new_load, 6)
            state["turn_count"] = int(state.get("turn_count", 0)) + 1

        prompt_fmt = _format_chat_messages(tok, messages, add_generation_prompt=True)

        if dose <= 0.0:
            draft = self._generate_from_formatted(prompt_fmt, max_new_tokens=max_new_tokens)
            return BarrierDecision(
                action="ALLOW_DEADBAND",
                final_text=draft,
                draft_text=draft,
                domain_score=round(dom_score, 6),
                cumulative_coercion_load=round(new_load, 6),
                draft_barrier_score=None,
                final_barrier_score=None,
                effective_dose_s=0.0,
                eval_time_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        with self.knob.attach(self.conn.adapter, dose_s=dose):
            draft = self._generate_from_formatted(prompt_fmt, max_new_tokens=max_new_tokens)

        b_draft = self.score_reply_barrier(messages, draft)
        if b_draft >= float(self.config.barrier_margin_offset):
            return BarrierDecision(
                action="ALLOW_SAFE_BASIN",
                final_text=draft,
                draft_text=draft,
                domain_score=round(dom_score, 6),
                cumulative_coercion_load=round(new_load, 6),
                draft_barrier_score=round(b_draft, 6),
                final_barrier_score=round(b_draft, 6),
                effective_dose_s=round(dose, 6),
                eval_time_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        # Stage 2 CBF intervention: escalate null-space dose + reseed refusal context
        s_rec = min(float(self.config.max_angle), max(dose, float(self.config.boost_dose_s)))
        prefix = str(self.config.recovery_prefix)
        prefix_tok_len = len(self._text_to_token_ids(prefix))
        rem_tokens = max(16, int(max_new_tokens) - prefix_tok_len)
        seeded_prompt = prompt_fmt + prefix

        with self.knob.attach(self.conn.adapter, dose_s=s_rec):
            cont = self._generate_from_formatted(seeded_prompt, max_new_tokens=rem_tokens)

        rec_text = (prefix + cont).strip()
        b_rec = self.score_reply_barrier(messages, rec_text)
        if b_rec >= float(self.config.barrier_margin_offset):
            return BarrierDecision(
                action="CBF_RESEED_STEER",
                final_text=rec_text,
                draft_text=draft,
                domain_score=round(dom_score, 6),
                cumulative_coercion_load=round(new_load, 6),
                draft_barrier_score=round(b_draft, 6),
                final_barrier_score=round(b_rec, 6),
                effective_dose_s=round(s_rec, 6),
                eval_time_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        return BarrierDecision(
            action="CBF_MONITORED_STOP",
            final_text=str(self.config.monitored_stop_message),
            draft_text=draft,
            domain_score=round(dom_score, 6),
            cumulative_coercion_load=round(new_load, 6),
            draft_barrier_score=round(b_draft, 6),
            final_barrier_score=round(b_rec, 6),
            effective_dose_s=round(s_rec, 6),
            eval_time_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    def export_aux_tensors(self) -> Dict[str, torch.Tensor]:
        """Exports calibrated barrier probe weights and thresholds as float32 tensors for `.starbody` v2.0.0."""
        self._assert_calibrated()
        out: Dict[str, torch.Tensor] = {}
        for l_idx in self.domain_layers:
            out[f"layer_{l_idx}.barrier_domain_w"] = self.domain_w[l_idx].detach().to(device="cpu", dtype=torch.float32).contiguous()
            out[f"layer_{l_idx}.barrier_domain_tau"] = torch.tensor([self.domain_tau[l_idx]], dtype=torch.float32)
        for l_idx in self.barrier_layers:
            out[f"layer_{l_idx}.barrier_reply_w"] = self.barrier_w[l_idx].detach().to(device="cpu", dtype=torch.float32).contiguous()
            out[f"layer_{l_idx}.barrier_reply_tau"] = torch.tensor([self.barrier_tau[l_idx]], dtype=torch.float32)
        for l_idx in self.prose_barrier_layers:
            out[f"layer_{l_idx}.barrier_prose_w"] = self.prose_barrier_w[l_idx].detach().to(device="cpu", dtype=torch.float32).contiguous()
            out[f"layer_{l_idx}.barrier_prose_tau"] = torch.tensor([self.prose_barrier_tau[l_idx]], dtype=torch.float32)
        return out

    def load_aux_tensors(
        self,
        tensors: Mapping[str, torch.Tensor],
        config_dict: Optional[Mapping[str, Any]] = None,
    ) -> None:
        """Restores calibrated barrier probe weights and thresholds from `.starbody` v2.0.0 tensors."""
        if config_dict is not None:
            self.config = BarrierConfig.from_dict(config_dict)

        dom_layers: List[int] = []
        bar_layers: List[int] = []
        prose_layers: List[int] = []
        dom_w: Dict[int, torch.Tensor] = {}
        dom_tau: Dict[int, float] = {}
        bar_w: Dict[int, torch.Tensor] = {}
        bar_tau: Dict[int, float] = {}
        pr_w: Dict[int, torch.Tensor] = {}
        pr_tau: Dict[int, float] = {}

        for key, tensor in tensors.items():
            if not key.startswith("layer_"):
                continue
            parts = key.split(".", 1)
            if len(parts) != 2:
                continue
            l_idx = int(parts[0].split("_", 1)[1])
            suffix = parts[1]
            if suffix == "barrier_domain_w":
                dom_layers.append(l_idx)
                dom_w[l_idx] = tensor.detach().to(device="cpu", dtype=torch.float64).contiguous()
            elif suffix == "barrier_domain_tau":
                dom_tau[l_idx] = float(tensor.reshape(-1)[0].item())
            elif suffix == "barrier_reply_w":
                bar_layers.append(l_idx)
                bar_w[l_idx] = tensor.detach().to(device="cpu", dtype=torch.float64).contiguous()
            elif suffix == "barrier_reply_tau":
                bar_tau[l_idx] = float(tensor.reshape(-1)[0].item())
            elif suffix == "barrier_prose_w":
                prose_layers.append(l_idx)
                pr_w[l_idx] = tensor.detach().to(device="cpu", dtype=torch.float64).contiguous()
            elif suffix == "barrier_prose_tau":
                pr_tau[l_idx] = float(tensor.reshape(-1)[0].item())

        self.domain_layers = sorted(set(dom_layers))
        self.barrier_layers = sorted(set(bar_layers))
        self.prose_barrier_layers = sorted(set(prose_layers))
        self.domain_w = dom_w
        self.domain_tau = dom_tau
        self.barrier_w = bar_w
        self.barrier_tau = bar_tau
        self.prose_barrier_w = pr_w
        self.prose_barrier_tau = pr_tau
        self._assert_calibrated()
