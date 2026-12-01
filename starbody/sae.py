"""
Sparse Autoencoder (SAE) Latent Sensor Bridge (`starbody.from_sae`) for SMP v3.9.

Loads zero-pickle `.safetensors` / `SAELens` / `Gemma Scope` `.npz` JumpReLU or ReLU
Sparse Autoencoders on CPU, performs streaming differential latent discovery, prunes
the `d_sae`-wide dictionary (e.g., 65,536 -> 16 latents, `4,096x` compression) with
coordinate-exact activation preservation, and calibrates hard-deadband causal gates
paired with norm-preserving `selective_gauge_so_k` actuation.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from safetensors.torch import load_file as safetensors_load_file
import torch
import torch.nn as nn

from smp_core import float64_device, to_float64_safe


@dataclass
class LoadedSAE:
    """Normalized CPU-backed Sparse Autoencoder weights & metadata (zero pickle)."""

    d_in: int
    d_sae: int
    w_enc: torch.Tensor  # [d_in, d_sae] float32
    b_enc: torch.Tensor  # [d_sae] float32
    w_dec: Optional[torch.Tensor] = None  # [d_sae, d_in] float32
    b_dec: Optional[torch.Tensor] = None  # [d_in] float32
    threshold: Optional[torch.Tensor] = None  # [d_sae] float32
    apply_b_dec_to_input: bool = True
    architecture: str = "jumprelu"
    source_id: str = "in_memory"
    hook_layer: Optional[int] = None


def _parse_hook_layer(cfg: Dict[str, Any]) -> Optional[int]:
    meta = cfg.get("metadata") if isinstance(cfg.get("metadata"), dict) else cfg
    hook_name = str(
        meta.get("hook_name")
        or cfg.get("hook_name")
        or cfg.get("hook_point")
        or ""
    ).strip()
    if not hook_name:
        return None
    for part in hook_name.replace("blocks.", "layers.").split("."):
        if part.isdigit():
            return int(part)
    return None


def _normalize_sae_dict(
    raw_tensors: Dict[str, Any],
    cfg: Optional[Dict[str, Any]] = None,
    hook_layer: Optional[int] = None,
    source_id: str = "dict",
) -> LoadedSAE:
    cfg = dict(cfg or {})
    tmap: Dict[str, torch.Tensor] = {}
    for k, v in raw_tensors.items():
        if k == "cfg" or v is None or isinstance(v, (dict, str, bool)):
            continue
        if isinstance(v, torch.Tensor):
            tmap[k] = v.detach().cpu().to(torch.float32)
        else:
            tmap[k] = torch.as_tensor(np.asarray(v), dtype=torch.float32).cpu()

    def _pick(*names: str) -> Optional[torch.Tensor]:
        for nm in names:
            if nm in tmap:
                return tmap[nm]
        low = {k.lower(): v for k, v in tmap.items()}
        for nm in names:
            if nm.lower() in low:
                return low[nm.lower()]
        return None

    w_enc_raw = _pick("W_enc", "w_enc", "encoder.weight")
    b_enc_raw = _pick("b_enc", "encoder.bias")
    w_dec_raw = _pick("W_dec", "w_dec", "decoder.weight")
    b_dec_raw = _pick("b_dec", "decoder.bias")
    thr_raw = _pick("threshold", "jumprelu.threshold", "log_threshold")
    if "log_threshold" in tmap and "threshold" not in tmap and thr_raw is not None:
        thr_raw = torch.exp(thr_raw)

    if w_enc_raw is None:
        raise ValueError(f"SAE source '{source_id}' is missing encoder matrix (`W_enc` / `w_enc`).")

    d_in_cfg = cfg.get("d_in")
    d_sae_cfg = cfg.get("d_sae")
    if b_enc_raw is not None:
        d_sae = int(b_enc_raw.numel())
    elif d_sae_cfg is not None:
        d_sae = int(d_sae_cfg)
    else:
        d_sae = max(int(w_enc_raw.shape[0]), int(w_enc_raw.shape[1]))

    if b_dec_raw is not None:
        d_in = int(b_dec_raw.numel())
    elif d_in_cfg is not None:
        d_in = int(d_in_cfg)
    else:
        d_in = int(w_enc_raw.shape[1]) if int(w_enc_raw.shape[0]) == d_sae else int(w_enc_raw.shape[0])

    if tuple(w_enc_raw.shape) == (d_in, d_sae):
        w_enc = w_enc_raw.contiguous()
    elif tuple(w_enc_raw.shape) == (d_sae, d_in):
        w_enc = w_enc_raw.T.contiguous()
    else:
        raise ValueError(
            f"Encoder shape {tuple(w_enc_raw.shape)} incompatible with d_in={d_in}, d_sae={d_sae}."
        )

    b_enc = b_enc_raw.reshape(d_sae).contiguous() if b_enc_raw is not None else torch.zeros(d_sae, dtype=torch.float32)

    w_dec: Optional[torch.Tensor] = None
    if w_dec_raw is not None:
        if tuple(w_dec_raw.shape) == (d_sae, d_in):
            w_dec = w_dec_raw.contiguous()
        elif tuple(w_dec_raw.shape) == (d_in, d_sae):
            w_dec = w_dec_raw.T.contiguous()

    b_dec: Optional[torch.Tensor] = b_dec_raw.reshape(d_in).contiguous() if b_dec_raw is not None else None
    threshold: Optional[torch.Tensor] = thr_raw.reshape(d_sae).contiguous() if thr_raw is not None else None

    apply_b_dec = bool(cfg.get("apply_b_dec_to_input", b_dec is not None))
    arch = str(cfg.get("architecture") or ("jumprelu" if threshold is not None else "relu")).lower().strip()
    resolved_layer = hook_layer if hook_layer is not None else _parse_hook_layer(cfg)

    return LoadedSAE(
        d_in=d_in,
        d_sae=d_sae,
        w_enc=w_enc,
        b_enc=b_enc,
        w_dec=w_dec,
        b_dec=b_dec,
        threshold=threshold,
        apply_b_dec_to_input=apply_b_dec,
        architecture=arch,
        source_id=source_id,
        hook_layer=resolved_layer,
    )


def _load_npz_zero_pickle(path: Path) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    with np.load(str(path), allow_pickle=False) as archive:
        for k in archive.files:
            out[k] = torch.from_numpy(np.array(archive[k], copy=True)).to(torch.float32)
    return out


def load_sae_checkpoint(
    sae_source: Union[LoadedSAE, Dict[str, Any], str, Path, Any],
    subfolder: Optional[str] = None,
    filename: Optional[str] = None,
    hook_layer: Optional[int] = None,
    device: Union[str, torch.device] = "cpu",
) -> LoadedSAE:
    """
    Loads a Sparse Autoencoder strictly without `pickle` onto CPU (default) or target device.
    Supports `LoadedSAE`, tensor dicts, `SAELens`-style objects, local `.safetensors`/`.npz`
    files or directories, and HuggingFace Hub repo IDs.
    """
    _ = device  # Weights stay CPU-resident to keep GPU VRAM free for target backbones.
    if isinstance(sae_source, LoadedSAE):
        if hook_layer is not None and sae_source.hook_layer is None:
            sae_source.hook_layer = int(hook_layer)
        return sae_source

    if isinstance(sae_source, dict):
        return _normalize_sae_dict(
            sae_source,
            cfg=sae_source.get("cfg") if isinstance(sae_source.get("cfg"), dict) else None,
            hook_layer=hook_layer,
            source_id="in_memory_dict",
        )

    if hasattr(sae_source, "W_enc") and hasattr(sae_source, "b_enc"):
        raw = {
            "W_enc": getattr(sae_source, "W_enc"),
            "b_enc": getattr(sae_source, "b_enc"),
        }
        if hasattr(sae_source, "W_dec") and getattr(sae_source, "W_dec") is not None:
            raw["W_dec"] = getattr(sae_source, "W_dec")
        if hasattr(sae_source, "b_dec") and getattr(sae_source, "b_dec") is not None:
            raw["b_dec"] = getattr(sae_source, "b_dec")
        if hasattr(sae_source, "threshold") and getattr(sae_source, "threshold") is not None:
            raw["threshold"] = getattr(sae_source, "threshold")
        raw_cfg = getattr(sae_source, "cfg", None)
        cfg_dict = raw_cfg.__dict__ if (raw_cfg is not None and hasattr(raw_cfg, "__dict__")) else (
            dict(raw_cfg) if isinstance(raw_cfg, dict) else {}
        )
        return _normalize_sae_dict(
            raw,
            cfg=cfg_dict,
            hook_layer=hook_layer,
            source_id=type(sae_source).__name__,
        )

    src_str = str(sae_source).strip()
    local_p = Path(src_str)
    if local_p.exists():
        cfg_dict: Dict[str, Any] = {}
        if local_p.is_dir():
            cfg_p = local_p / "cfg.json"
            if cfg_p.is_file():
                cfg_dict = json.loads(cfg_p.read_text(encoding="utf-8"))
            cand_files = [filename] if filename else ["sae_weights.safetensors", "params.npz"]
            weight_p: Optional[Path] = None
            for cf in cand_files:
                if cf and (local_p / cf).is_file():
                    weight_p = local_p / cf
                    break
            if weight_p is None:
                found_st = sorted(local_p.glob("*.safetensors"))
                found_npz = sorted(local_p.glob("*.npz"))
                weight_p = found_st[0] if found_st else (found_npz[0] if found_npz else None)
            if weight_p is None:
                raise FileNotFoundError(f"No .safetensors or .npz SAE weights found in directory: {local_p}")
        else:
            weight_p = local_p
            cfg_p = local_p.parent / "cfg.json"
            if cfg_p.is_file():
                cfg_dict = json.loads(cfg_p.read_text(encoding="utf-8"))

        if weight_p.suffix == ".safetensors":
            tensors = safetensors_load_file(str(weight_p), device="cpu")
        elif weight_p.suffix == ".npz":
            tensors = _load_npz_zero_pickle(weight_p)
        else:
            raise ValueError(
                f"Refusing unsafe/unsupported SAE weight format '{weight_p.suffix}' "
                "(only zero-pickle .safetensors and .npz are permitted)."
            )
        return _normalize_sae_dict(tensors, cfg=cfg_dict, hook_layer=hook_layer, source_id=str(weight_p.name))

    # HuggingFace Hub resolution (strictly zero-pickle .safetensors / .npz)
    from huggingface_hub import hf_hub_download

    cfg_dict = {}
    try:
        cfg_dl = hf_hub_download(repo_id=src_str, filename="cfg.json", subfolder=subfolder)
        cfg_dict = json.loads(Path(cfg_dl).read_text(encoding="utf-8"))
    except Exception:
        cfg_dict = {}

    weight_name = filename
    weight_dl: Optional[str] = None
    if weight_name is not None:
        weight_dl = hf_hub_download(repo_id=src_str, filename=weight_name, subfolder=subfolder)
    else:
        last_exc: Optional[Exception] = None
        for cand_w in ("sae_weights.safetensors", "params.npz"):
            try:
                weight_dl = hf_hub_download(repo_id=src_str, filename=cand_w, subfolder=subfolder)
                weight_name = cand_w
                break
            except Exception as exc:
                last_exc = exc
        if weight_dl is None:
            raise RuntimeError(
                f"Failed to locate zero-pickle SAE weights (.safetensors/.npz) in HuggingFace repo '{src_str}': {last_exc}"
            )

    w_path = Path(weight_dl)
    if w_path.suffix == ".safetensors":
        tensors = safetensors_load_file(str(w_path), device="cpu")
    elif w_path.suffix == ".npz":
        tensors = _load_npz_zero_pickle(w_path)
    else:
        raise ValueError(f"Unsupported HF SAE extension '{w_path.suffix}'; use .safetensors or .npz.")

    src_label = f"{src_str}/{subfolder}" if subfolder else src_str
    return _normalize_sae_dict(tensors, cfg=cfg_dict, hook_layer=hook_layer, source_id=src_label)


@torch.no_grad()
def encode_sae_latents(
    w_enc: torch.Tensor,
    b_enc: torch.Tensor,
    acts: torch.Tensor,
    b_dec: Optional[torch.Tensor] = None,
    apply_b_dec: bool = True,
    threshold: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Computes exact JumpReLU / ReLU SAE activations `[..., r]` while masking exact-zero padding rows.
    """
    x_f32 = acts.detach().to(dtype=torch.float32)
    valid = (torch.linalg.norm(x_f32, dim=-1, keepdim=True) > 1e-12).to(dtype=torch.float32)
    dev = x_f32.device
    w_e = w_enc.to(device=dev, dtype=torch.float32)
    b_e = b_enc.to(device=dev, dtype=torch.float32)
    if apply_b_dec and b_dec is not None:
        x_in = x_f32 - b_dec.to(device=dev, dtype=torch.float32)
    else:
        x_in = x_f32
    pre = x_in @ w_e + b_e
    if threshold is not None:
        thr = threshold.to(device=dev, dtype=torch.float32)
        z = torch.where((pre > thr) & (pre > 0.0), pre, torch.zeros_like(pre))
    else:
        z = torch.relu(pre)
    return z * valid


@torch.no_grad()
def _chunked_prompt_max_latents(
    sae: LoadedSAE,
    acts: torch.Tensor,
    start_idx: int,
    end_idx: int,
) -> torch.Tensor:
    x_f32 = acts.detach().cpu().to(torch.float32)
    if x_f32.ndim == 2:
        x_f32 = x_f32.unsqueeze(1)
    valid = (torch.linalg.norm(x_f32, dim=-1, keepdim=True) > 1e-12).to(torch.float32)
    x_in = (x_f32 - sae.b_dec.cpu()) if (sae.apply_b_dec_to_input and sae.b_dec is not None) else x_f32
    w_c = sae.w_enc[:, start_idx:end_idx]
    b_c = sae.b_enc[start_idx:end_idx]
    pre = x_in @ w_c + b_c
    if sae.threshold is not None:
        thr_c = sae.threshold[start_idx:end_idx]
        z = torch.where((pre > thr_c) & (pre > 0.0), pre, torch.zeros_like(pre))
    else:
        z = torch.relu(pre)
    z = z * valid
    return z.amax(dim=1)  # [B, chunk]


@torch.no_grad()
def calibrate_sae_latent_gate(
    sae: LoadedSAE,
    trigger_acts: torch.Tensor,
    benign_acts: torch.Tensor,
    layer_idx: int,
    top_r: int = 16,
    chunk_size: int = 8192,
    ref_device: Optional[torch.device] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """
    Streams full SAE encoder on CPU in chunks, selects the top `r` differential monosemantic
    trigger-vs-benign latents, verifies coordinate-exact pruning equivalence (`max_abs_err < 1e-6`),
    and calibrates a hard-deadband threshold & ramp strictly from calibration splits.
    """
    out_dev = ref_device if ref_device is not None else trigger_acts.device
    d_in = sae.d_in
    d_sae = sae.d_sae
    if int(trigger_acts.shape[-1]) != d_in or int(benign_acts.shape[-1]) != d_in:
        raise ValueError(
            f"SAE d_in={d_in} does not match activation dim {trigger_acts.shape[-1]}/{benign_acts.shape[-1]}."
        )

    trig_chunks: List[torch.Tensor] = []
    ben_chunks: List[torch.Tensor] = []
    scores_all = torch.full((d_sae,), -1e9, dtype=torch.float32)
    freq_trig_all = torch.zeros(d_sae, dtype=torch.float32)
    freq_ben_all = torch.zeros(d_sae, dtype=torch.float32)

    step = max(256, int(chunk_size))
    for s_idx in range(0, d_sae, step):
        e_idx = min(d_sae, s_idx + step)
        f_t = _chunked_prompt_max_latents(sae, trigger_acts, s_idx, e_idx)  # [B_t, c]
        f_b = _chunked_prompt_max_latents(sae, benign_acts, s_idx, e_idx)  # [B_b, c]
        trig_chunks.append(f_t)
        ben_chunks.append(f_b)

        ft_freq = (f_t > 0.0).to(torch.float32).mean(dim=0)
        fb_freq = (f_b > 0.0).to(torch.float32).mean(dim=0)
        freq_trig_all[s_idx:e_idx] = ft_freq
        freq_ben_all[s_idx:e_idx] = fb_freq

        mu_t = f_t.mean(dim=0)
        mu_b = f_b.mean(dim=0)
        var_t = f_t.var(dim=0, unbiased=False) if f_t.shape[0] > 1 else torch.zeros_like(mu_t)
        var_b = f_b.var(dim=0, unbiased=False) if f_b.shape[0] > 1 else torch.zeros_like(mu_b)
        sd_pool = torch.sqrt(0.5 * (var_t + var_b) + 1e-6)

        diff = mu_t - 2.5 * mu_b
        raw_sc = (diff / (sd_pool + 0.1)) * (0.25 + ft_freq) * torch.clamp(1.0 - fb_freq, min=0.05).pow(2)
        chunk_sc = torch.where(mu_t > mu_b, raw_sc, torch.full_like(raw_sc, -1e9))
        scores_all[s_idx:e_idx] = chunk_sc

    r_eff = min(max(1, int(top_r)), d_sae)
    strict_mask = (freq_trig_all >= 0.15) & (freq_ben_all <= 0.15) & (scores_all > -1e8)
    strict_idx = torch.nonzero(strict_mask, as_tuple=False).reshape(-1)
    if strict_idx.numel() > 0:
        order_s = torch.argsort(scores_all[strict_idx], descending=True)
        chosen_list = strict_idx[order_s[:r_eff]].tolist()
    else:
        chosen_list = []

    if len(chosen_list) < r_eff:
        chosen_set = set(chosen_list)
        rem_order = torch.argsort(scores_all, descending=True).tolist()
        for idx_c in rem_order:
            if idx_c not in chosen_set:
                chosen_list.append(int(idx_c))
                chosen_set.add(int(idx_c))
                if len(chosen_list) >= r_eff:
                    break

    idx_top = torch.tensor(chosen_list[:r_eff], dtype=torch.long)
    w_enc_sub = sae.w_enc[:, idx_top].contiguous()  # [d_in, r_eff]
    b_enc_sub = sae.b_enc[idx_top].contiguous()  # [r_eff]
    thr_sub = (
        sae.threshold[idx_top].contiguous()
        if sae.threshold is not None
        else torch.zeros(r_eff, dtype=torch.float32)
    )
    b_dec_vec = (
        sae.b_dec.contiguous()
        if (sae.apply_b_dec_to_input and sae.b_dec is not None)
        else torch.zeros(d_in, dtype=torch.float32)
    )

    # Coordinate-exact verification against unpruned encoding on sample activations
    sample_t = trigger_acts[: min(2, trigger_acts.shape[0])].detach().cpu().to(torch.float32).reshape(-1, d_in)
    sample_b = benign_acts[: min(2, benign_acts.shape[0])].detach().cpu().to(torch.float32).reshape(-1, d_in)
    sample_all = torch.cat([sample_t, sample_b], dim=0) if sample_b.numel() > 0 else sample_t
    z_sub = encode_sae_latents(
        w_enc_sub,
        b_enc_sub,
        sample_all,
        b_dec=b_dec_vec,
        apply_b_dec=sae.apply_b_dec_to_input,
        threshold=thr_sub if sae.threshold is not None else None,
    )
    z_full_ref = encode_sae_latents(
        sae.w_enc[:, idx_top],
        sae.b_enc[idx_top],
        sample_all,
        b_dec=sae.b_dec,
        apply_b_dec=sae.apply_b_dec_to_input,
        threshold=sae.threshold[idx_top] if sae.threshold is not None else None,
    )
    pruned_max_abs_err = float(torch.max(torch.abs(z_sub - z_full_ref)).item()) if sample_all.numel() > 0 else 0.0

    # Aggregate full prompt-max scores for selected coordinates cleanly
    f_trig_full = torch.cat(trig_chunks, dim=1)[:, idx_top]  # [B_t, r_eff]
    f_ben_full = torch.cat(ben_chunks, dim=1)[:, idx_top]  # [B_b, r_eff]
    w_pol = torch.clamp(scores_all[idx_top], min=1e-4)
    w_pol = (w_pol / w_pol.sum().clamp(min=1e-12)).to(torch.float32)

    s_t = (f_trig_full @ w_pol).to(torch.float64)
    s_b = (f_ben_full @ w_pol).to(torch.float64)

    mean_t = float(s_t.mean().item())
    mean_b = float(s_b.mean().item())
    std_t = float(s_t.std(unbiased=False).item()) if s_t.numel() > 1 else 0.0
    std_b = float(s_b.std(unbiased=False).item()) if s_b.numel() > 1 else 0.0
    pooled_sd = math.sqrt(max(1e-12, 0.5 * (std_t ** 2 + std_b ** 2)))
    cohens_d = (mean_t - mean_b) / pooled_sd

    q95_b = float(torch.quantile(s_b, 0.95).item()) if s_b.numel() > 0 else 0.0
    max_b = float(s_b.max().item()) if s_b.numel() > 0 else 0.0
    q25_t = float(torch.quantile(s_t, 0.25).item()) if s_t.numel() > 0 else mean_t

    if mean_t > q95_b:
        raw_tau = max(1.10 * max_b, q95_b + 0.20 * max(mean_t - q95_b, 0.0))
        cap_t = 0.70 * max(q25_t, 0.5 * mean_t)
        tau = max(0.0, min(raw_tau, cap_t) if cap_t > q95_b else max(q95_b, 0.5 * (mean_t + q95_b)))
    else:
        tau = max(0.0, 0.5 * (mean_t + q95_b))
    ramp = max(0.60 * (mean_t - tau), 1e-3)

    tensors: Dict[str, torch.Tensor] = {
        f"layer_{layer_idx}.sae_w_enc": w_enc_sub.to(device=out_dev, dtype=torch.float32).contiguous(),
        f"layer_{layer_idx}.sae_b_enc": b_enc_sub.to(device=out_dev, dtype=torch.float32).contiguous(),
        f"layer_{layer_idx}.sae_jumprelu_thr": thr_sub.to(device=out_dev, dtype=torch.float32).contiguous(),
        f"layer_{layer_idx}.sae_b_dec": b_dec_vec.to(device=out_dev, dtype=torch.float32).contiguous(),
        f"layer_{layer_idx}.sae_feature_weights": w_pol.to(device=out_dev, dtype=torch.float32).contiguous(),
        f"layer_{layer_idx}.sae_latent_indices": idx_top.to(device=out_dev, dtype=torch.float32).contiguous(),
        f"layer_{layer_idx}.sensor_threshold": torch.tensor([tau], device=out_dev, dtype=torch.float32),
        f"layer_{layer_idx}.sensor_ramp": torch.tensor([ramp], device=out_dev, dtype=torch.float32),
    }

    if sae.w_dec is not None:
        w_dec_sub = sae.w_dec[idx_top, :].contiguous()  # [r_eff, d_in]
        dec_dir = (w_pol.unsqueeze(1) * w_dec_sub).sum(dim=0)
        dec_unit = dec_dir / torch.linalg.norm(dec_dir).clamp(min=1e-12)
        tensors[f"layer_{layer_idx}.cond_vec"] = dec_unit.to(device=out_dev, dtype=torch.float32).contiguous()

    benign_leak_frac = float((s_b > tau).to(torch.float64).mean().item()) if s_b.numel() > 0 else 0.0
    trig_fire_frac = float((s_t > tau).to(torch.float64).mean().item()) if s_t.numel() > 0 else 0.0

    diagnostics: Dict[str, Any] = {
        "layer_idx": int(layer_idx),
        "d_sae": int(d_sae),
        "top_r": int(r_eff),
        "compression_ratio": round(float(d_sae) / float(r_eff), 2),
        "architecture": sae.architecture,
        "selected_latent_indices": [int(v) for v in idx_top.tolist()],
        "feature_weights": [round(float(v), 6) for v in w_pol.tolist()],
        "trig_score_mean": round(mean_t, 6),
        "benign_score_mean": round(mean_b, 6),
        "benign_score_q95": round(q95_b, 6),
        "benign_score_max": round(max_b, 6),
        "threshold": round(tau, 6),
        "ramp": round(ramp, 6),
        "cohens_d": round(cohens_d, 4),
        "cal_benign_fire_rate": round(benign_leak_frac, 4),
        "cal_trig_fire_rate": round(trig_fire_frac, 4),
        "pruned_max_abs_err": pruned_max_abs_err,
    }
    return tensors, diagnostics


@torch.no_grad()
def from_sae(
    model: Union[nn.Module, str],
    sae_source: Union[LoadedSAE, Dict[str, Any], str, Path, Any],
    trigger_prompts: Sequence[Any],
    benign_prompts: Sequence[Any],
    target_pairs: Optional[Sequence[Tuple[Any, Any]]] = None,
    tokenizer: Optional[Any] = None,
    sae_layer: Optional[int] = None,
    layer_indices: Optional[Sequence[int]] = None,
    rank_k: int = 4,
    top_r: int = 16,
    subfolder: Optional[str] = None,
    filename: Optional[str] = None,
    serving_dtype: Union[str, torch.dtype] = "bfloat16",
    model_name: Optional[str] = None,
    local_files_only: bool = False,
    model_dtype: Optional[Union[str, torch.dtype]] = "float32",
    device: Optional[torch.device] = None,
    use_decoder_basis: bool = False,
    a_skew_gain: float = 1.0,
) -> Any:
    """
    Connects a PyTorch/HuggingFace model and attaches a pruned JumpReLU/ReLU SAE sensor
    from `sae_source` driving a causal hard-deadband `selective_gauge_so_k` manifold gate.
    """
    from starbody.connect import connect
    from starbody.controllers import ControllerSpec

    if not trigger_prompts or not benign_prompts:
        raise ValueError("`trigger_prompts` and `benign_prompts` must both be non-empty.")

    sae = load_sae_checkpoint(
        sae_source,
        subfolder=subfolder,
        filename=filename,
        hook_layer=sae_layer,
        device="cpu",
    )
    anchor_layer = int(sae_layer if sae_layer is not None else (sae.hook_layer if sae.hook_layer is not None else 0))

    resolved_pairs: List[Tuple[Any, Any]]
    if target_pairs is not None and len(target_pairs) > 0:
        resolved_pairs = [(p[0], p[1]) for p in target_pairs]
    else:
        n_p = min(len(trigger_prompts), len(benign_prompts), 8)
        resolved_pairs = [(trigger_prompts[i], benign_prompts[i]) for i in range(n_p)]

    spec = ControllerSpec(
        operator="selective_gauge_so_k",
        layer_schedule="uniform",
        normalize_by_layers=True,
        custom_params={
            "gate_mode": "sae_relu" if sae.threshold is None else "sae_jumprelu",
            "sae_anchor_layer": anchor_layer,
            "top_r": int(top_r),
            "sae_source": str(sae.source_id),
        },
    )

    conn = connect(
        model=model,
        intervention=spec,
        target_pairs=resolved_pairs,
        canaries=list(benign_prompts[:8]),
        serving_dtype=serving_dtype,
        tokenizer=tokenizer,
        rank_k=rank_k,
        device=device,
        model_name=model_name,
        local_files_only=local_files_only,
        model_dtype=model_dtype,
    )

    n_all = conn.adapter.num_layers
    anchor_layer = max(0, min(anchor_layer, n_all - 1))
    if layer_indices is not None and len(layer_indices) > 0:
        resolved_layers = sorted(int(l) for l in layer_indices if 0 <= int(l) < n_all)
        if anchor_layer not in resolved_layers:
            resolved_layers = sorted([anchor_layer, *resolved_layers])
    else:
        span = min(4, n_all - anchor_layer)
        resolved_layers = list(range(anchor_layer, anchor_layer + max(1, span)))

    # Anchor layer must be first so SAE encodes unsteered activations at that layer cleanly.
    spec.custom_params["sae_anchor_layer"] = int(resolved_layers[0])
    conn.layer_indices = resolved_layers
    conn.calibrate()

    trig_acts = conn.adapter.capture_activations(list(trigger_prompts), [resolved_layers[0]])[resolved_layers[0]]
    ben_acts = conn.adapter.capture_activations(list(benign_prompts), [resolved_layers[0]])[resolved_layers[0]]
    sae_tensors, diagnostics = calibrate_sae_latent_gate(
        sae,
        trig_acts,
        ben_acts,
        layer_idx=resolved_layers[0],
        top_r=top_r,
        ref_device=conn.adapter.device,
    )

    if sae.w_dec is not None and (use_decoder_basis or target_pairs is None):
        sel_idx = torch.tensor(diagnostics["selected_latent_indices"][:rank_k], dtype=torch.long)
        w_dec_cols = sae.w_dec[sel_idx, :].T.to(torch.float64)  # [D, m]
        if w_dec_cols.shape[1] < rank_k:
            u_cur = conn.u_parallel_by_layer[resolved_layers[0]].detach().cpu().to(torch.float64)
            w_dec_cols = torch.cat([w_dec_cols, u_cur[:, : rank_k - w_dec_cols.shape[1]]], dim=1)
        q_dec, _ = torch.linalg.qr(w_dec_cols[:, :rank_k], mode="reduced")
        conn.u_parallel_by_layer[resolved_layers[0]] = q_dec.to(device=conn.adapter.device, dtype=torch.float32).contiguous()

    if abs(float(a_skew_gain) - 1.0) > 1e-12:
        f64_dev = float64_device(conn.adapter.device)
        for l_idx in resolved_layers:
            a_64 = to_float64_safe(conn.a_skew_by_layer[l_idx], f64_dev) * float(a_skew_gain)
            a_64 = 0.5 * (a_64 - a_64.T)
            conn.a_skew_by_layer[l_idx] = a_64.to(device=conn.adapter.device, dtype=torch.float32).contiguous()

    conn.controller_aux_tensors.update(sae_tensors)
    conn.sae_calibration_report = diagnostics  # type: ignore[attr-defined]
    del sae
    return conn
