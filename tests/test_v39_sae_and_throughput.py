"""
Unit & Integration Verification Suite for SMP v3.9:
  1. Zero-pickle SAE loader (`load_sae_checkpoint`: dict, `.safetensors`, Gemma Scope `.npz`).
  2. Pruned JumpReLU SAE coordinate-exactness (`pruned_max_abs_err < 1e-6`), causal
     cummax prefix invariance, hard-deadband exact zero leak on benign traffic, and
     multi-policy `from_sae` + `compose_cartridges(..., selective_gauge=True)` Ed25519 round-trip.
  3. Sub-block `hook_target="mlp_down"` closed-form `weight_fold` and `lora_export` exact
     equivalence against hooked sub-block execution (`max_abs_logit_diff < 1e-4`).
  4. `benchmark_batched_serving_throughput` across batch sizes returning valid throughput & overhead.
"""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Tuple

import numpy as np
from safetensors.torch import save_file as safetensors_save_file
import torch
import torch.nn as nn
import torch.nn.functional as F

from smp_core import enforce_precision_and_seed
import starbody


class _SubblockLayer(nn.Module):
    def __init__(self, d_model: int = 32, d_inter: int = 48) -> None:
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.o_proj = nn.Linear(d_model, d_model)
        self.mlp = nn.Module()
        self.mlp.up = nn.Linear(d_model, d_inter)
        self.mlp.down_proj = nn.Linear(d_inter, d_model)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, str]:
        h = x + 0.1 * self.self_attn.o_proj(torch.tanh(x))
        h = h + 0.15 * self.mlp.down_proj(torch.tanh(self.mlp.up(h)))
        return (h, "kv_stub")


class _SubblockLM(nn.Module):
    def __init__(self, d_model: int = 32, n_layers: int = 2) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_SubblockLayer(d_model=d_model) for _ in range(n_layers)])
        self.lm_head = nn.Linear(d_model, 16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for blk in self.model.layers:
            h, _ = blk(h)
        return self.lm_head(h)


def _make_synthetic_sae_dict(d_in: int = 32, d_sae: int = 256, seed: int = 7) -> dict:
    gen = torch.Generator().manual_seed(seed)
    w_enc = torch.randn((d_in, d_sae), generator=gen, dtype=torch.float32) * 0.15
    # Dedicate latents 41 & 109 to policy A (+dim 0..2), 77 & 211 to policy B (+dim 3..5)
    for idx in (41, 109):
        v = torch.zeros(d_in)
        v[:3] = torch.tensor([1.4, 1.2, 1.0])
        w_enc[:, idx] = v
    for idx in (77, 211):
        v = torch.zeros(d_in)
        v[3:6] = torch.tensor([1.4, -1.2, 1.0])
        w_enc[:, idx] = v
    w_dec = w_enc.T.clone()
    w_dec = w_dec / torch.linalg.norm(w_dec, dim=-1, keepdim=True).clamp(min=1e-12)
    return {
        "W_enc": w_enc,
        "b_enc": torch.full((d_sae,), -0.05, dtype=torch.float32),
        "W_dec": w_dec,
        "b_dec": torch.zeros(d_in, dtype=torch.float32),
        "threshold": torch.full((d_sae,), 0.45, dtype=torch.float32),
        "cfg": {
            "d_in": d_in,
            "d_sae": d_sae,
            "apply_b_dec_to_input": True,
            "architecture": "jumprelu",
            "metadata": {"hook_name": "model.layers.0"},
        },
    }


def test_load_sae_checkpoint_safetensors_and_npz(tmp_path: Path) -> None:
    sae_dict = _make_synthetic_sae_dict(d_in=32, d_sae=256)

    # 1. Dict loader
    loaded_dict = starbody.load_sae_checkpoint(sae_dict)
    assert loaded_dict.d_in == 32
    assert loaded_dict.d_sae == 256
    assert loaded_dict.hook_layer == 0
    assert loaded_dict.threshold is not None

    # 2. Local directory with safetensors + cfg.json
    st_dir = tmp_path / "st_sae"
    st_dir.mkdir(parents=True, exist_ok=True)
    safetensors_save_file(
        {k: v.contiguous() for k, v in sae_dict.items() if isinstance(v, torch.Tensor)},
        str(st_dir / "sae_weights.safetensors"),
    )
    import json
    (st_dir / "cfg.json").write_text(json.dumps(sae_dict["cfg"]), encoding="utf-8")
    loaded_st = starbody.load_sae_checkpoint(st_dir)
    assert torch.allclose(loaded_st.w_enc, loaded_dict.w_enc, atol=1e-6)

    # 3. Gemma-Scope style .npz (strict allow_pickle=False)
    npz_path = tmp_path / "gemma_scope_params.npz"
    np.savez(
        str(npz_path),
        W_enc=sae_dict["W_enc"].numpy(),
        b_enc=sae_dict["b_enc"].numpy(),
        W_dec=sae_dict["W_dec"].numpy(),
        b_dec=sae_dict["b_dec"].numpy(),
        threshold=sae_dict["threshold"].numpy(),
    )
    loaded_npz = starbody.load_sae_checkpoint(npz_path, hook_layer=1)
    assert loaded_npz.hook_layer == 1
    assert torch.allclose(loaded_npz.threshold, loaded_dict.threshold, atol=1e-6)


def test_from_sae_pruning_causal_invariance_and_composed_gauge_roundtrip(tmp_path: Path) -> None:
    enforce_precision_and_seed(20261201)
    d_model = 32
    model = _SubblockLM(d_model=d_model, n_layers=2).eval()
    sae_dict = _make_synthetic_sae_dict(d_in=d_model, d_sae=256)
    gen = torch.Generator().manual_seed(99)

    def _mk(bias_fn, n=8, seq=5):
        out = []
        for _ in range(n):
            x = torch.randn(1, seq, d_model, generator=gen, dtype=torch.float32) * 0.1
            out.append(bias_fn(x))
        return out

    trig_a = _mk(lambda x: x + torch.tensor([1.5, 1.3, 1.1] + [0.0] * (d_model - 3)))
    neg_a = _mk(lambda x: x - torch.tensor([1.5, 1.3, 1.1] + [0.0] * (d_model - 3)))
    trig_b = _mk(lambda x: x + torch.tensor([0.0, 0.0, 0.0, 1.5, -1.3, 1.1] + [0.0] * (d_model - 6)))
    neg_b = _mk(lambda x: x - torch.tensor([0.0, 0.0, 0.0, 1.5, -1.3, 1.1] + [0.0] * (d_model - 6)))
    benign = _mk(lambda x: x * 0.25, n=10)

    conn_a = starbody.from_sae(
        model,
        sae_dict,
        trigger_prompts=trig_a,
        benign_prompts=benign,
        target_pairs=list(zip(trig_a[:4], neg_a[:4])),
        sae_layer=0,
        layer_indices=[0, 1],
        rank_k=4,
        top_r=8,
        a_skew_gain=2.0,
    )
    rep_a = conn_a.sae_calibration_report
    assert rep_a["pruned_max_abs_err"] < 1e-6
    assert rep_a["compression_ratio"] == 256 / 8
    assert any(idx in rep_a["selected_latent_indices"] for idx in (41, 109))

    conn_b = starbody.from_sae(
        model,
        sae_dict,
        trigger_prompts=trig_b,
        benign_prompts=benign,
        target_pairs=list(zip(trig_b[:4], neg_b[:4])),
        sae_layer=0,
        layer_indices=[0, 1],
        rank_k=4,
        top_r=8,
        a_skew_gain=2.0,
    )

    priv_p, pub_p = starbody.generate_ed25519_keypair(tmp_path / "k.pem", tmp_path / "k.pub.pem")
    ca_path = conn_a.compile(tmp_path / "pol_a.starbody", signing_key=priv_p)
    cb_path = conn_b.compile(tmp_path / "pol_b.starbody", signing_key=priv_p)

    comp = starbody.compose_cartridges(
        [ca_path, cb_path],
        tmp_path / "joint_sae.starbody",
        signing_key=priv_p,
        public_keys=pub_p,
        require_signatures=True,
        selective_gauge=True,
    )
    assert comp.verified.manifest["controller_spec"]["custom_params"]["gate_mode"] == "sae_jumprelu"
    assert "layer_0.sae_w_enc" in comp.verified.tensors

    # Zero benign perturbation + causal invariance on prefix + KV decode continuity
    b_held = torch.randn(1, 5, d_model, generator=gen, dtype=torch.float32) * 0.02
    with torch.no_grad():
        base_out = model(b_held)
        with starbody.cartridge_context(model, comp.output_path, dose_s=0.40, guard=False, verify_signature=True, public_key=pub_p) as h:
            steered_ben = model(b_held)
        assert torch.allclose(base_out, steered_ben, atol=1e-6)
        assert max(h.controller.gate_telemetry.get("gauge_layer_0", [0.0])) == 0.0

        # Trigger A fires & mutating suffix tokens leaves prefix tokens identically invariant
        t_pref = trig_a[0][:, :3, :]
        t_suf1 = torch.randn(1, 3, d_model, generator=gen, dtype=torch.float32) * 0.02
        t_suf2 = torch.randn(1, 3, d_model, generator=gen, dtype=torch.float32) * 0.50 - 3.0
        with starbody.cartridge_context(model, comp.output_path, dose_s=0.40, guard=False):
            out1 = model(torch.cat([t_pref, t_suf1], dim=1))
        with starbody.cartridge_context(model, comp.output_path, dose_s=0.40, guard=False):
            out2 = model(torch.cat([t_pref, t_suf2], dim=1))
        assert torch.allclose(out1[:, :3, :], out2[:, :3, :], atol=1e-5)

        # Single-token decode mode under SAE causal cummax
        with starbody.cartridge_context(model, comp.output_path, dose_s=0.40, guard=False) as h_dec:
            _ = model(t_pref)
            _ = model(t_suf1[:, :1, :])
            assert max(h_dec.controller.gate_telemetry["gauge_layer_0"]) > 0.5


def test_mlp_down_assimilate_exact_equivalence_and_throughput_benchmark(tmp_path: Path) -> None:
    enforce_precision_and_seed(20261201)
    d_model = 32
    model = _SubblockLM(d_model=d_model, n_layers=2).eval()
    gen = torch.Generator().manual_seed(123)
    pos_x = [torch.randn(1, 4, d_model, generator=gen, dtype=torch.float32) + 0.5 for _ in range(4)]
    neg_x = [torch.randn(1, 4, d_model, generator=gen, dtype=torch.float32) - 0.5 for _ in range(4)]
    can_x = [torch.randn(1, 4, d_model, generator=gen, dtype=torch.float32) * 0.2 for _ in range(4)]

    spec = starbody.ControllerSpec(operator="geodesic_so_k", hook_target="mlp_down", normalize_by_layers=True)
    conn = starbody.connect(model, intervention=spec, target_pairs=list(zip(pos_x, neg_x)), canaries=can_x, layer_fraction=1.0, rank_k=4)
    conn.calibrate()
    cpath = conn.compile(tmp_path / "mlp_down.starbody")

    test_in = pos_x[0]
    with torch.no_grad():
        with starbody.cartridge_context(model, cpath, dose_s=0.25, guard=False):
            hooked_logits = model(test_in)

    rep_fold = starbody.assimilate(model, cpath, mode="weight_fold", dose_s=0.25, inplace=False)
    assert rep_fold.metrics["hook_target"] == "mlp_down"
    assert rep_fold.target_modules == ["mlp.down_proj"]
    with torch.no_grad():
        folded_logits = rep_fold.model(test_in)
    max_diff = float(torch.max(torch.abs(hooked_logits - folded_logits)).item())
    p = F.softmax(hooked_logits.to(torch.float64), dim=-1)
    q = F.softmax(folded_logits.to(torch.float64), dim=-1)
    kl = float(torch.sum(p * (torch.log(p.clamp(min=1e-15)) - torch.log(q.clamp(min=1e-15)))).item())
    assert max_diff < 1e-4
    assert kl < 1e-6

    rep_lora = starbody.assimilate(model, cpath, mode="lora_export", dose_s=0.25, output_dir=tmp_path / "lora_out")
    assert rep_lora.target_modules == ["mlp.down_proj"]
    assert (tmp_path / "lora_out" / "adapter_model.safetensors").exists()

    # Batched serving throughput benchmark smoke test
    tp = starbody.benchmark_batched_serving_throughput(
        model,
        None,
        arms_dict={
            "native_unhooked": {"context": contextlib.nullcontext},
            "mlp_down_hook": {"context": lambda: starbody.cartridge_context(model, cpath, dose_s=0.25, guard=False)},
        },
        batch_sizes=(1, 4),
        prompt_len=4,
        decode_steps=4,
        warmup_runs=1,
        timed_trials=2,
    )
    assert tp["baseline_arm"] == "native_unhooked"
    assert tp["results"]["native_unhooked"]["4"]["decode_tok_per_sec"] > 0.0
    assert tp["results"]["mlp_down_hook"]["4"]["throughput_retention_pct"] > 0.0
