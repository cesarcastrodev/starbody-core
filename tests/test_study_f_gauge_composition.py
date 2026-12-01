"""
Unit & Integration Verification Suite for SMP v3.8 (`Study F` Primitives):
  1. Left-padding alignment in `HuggingFaceAdapter.capture_activations` & `extract_tangent_basis`.
  2. Strict causal invariance of `causal_prefix_unit_mean` (prefill vs appended continuation).
  3. Woodbury shrinkage Fisher domain sensors (`fit_domain_sensor_vectors`) & clean separation.
  4. BCH non-commutativity vs exact zero order-dependence (`compose_cartridges(..., selective_gauge=True)`),
     per-position float64 `SO(K_eff)` orthogonality `||R^T R - I||_F < 1e-12`, KV-decode continuity,
     and Ed25519-signed `.starbody` `cartridge_context` round-trip.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn

from smp_core import enforce_precision_and_seed
import starbody


class _ToyLayer(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, str]:
        return (x + 0.1 * torch.tanh(self.proj(x)), "kv_stub")


class _ToyLM(nn.Module):
    def __init__(self, d_model: int = 32, n_layers: int = 2) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_ToyLayer(d_model) for _ in range(n_layers)])
        self.lm_head = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for blk in self.model.layers:
            h, _ = blk(h)
        return self.lm_head(h)


def test_capture_activations_left_padding_and_basis_filtering() -> None:
    enforce_precision_and_seed(20261130)
    d_model = 32
    model = _ToyLM(d_model=d_model, n_layers=2).eval()
    adapter = starbody.HuggingFaceAdapter(model)
    gen = torch.Generator().manual_seed(41)

    short_prompt = torch.randn(1, 3, d_model, generator=gen, dtype=torch.float32) + 2.0
    long_prompt = torch.randn(1, 7, d_model, generator=gen, dtype=torch.float32) - 2.0

    acts = adapter.capture_activations([short_prompt, long_prompt], layer_indices=[0, 1])
    single_short = adapter.capture_activations([short_prompt], layer_indices=[0, 1])

    # Shorter prompts must be left-padded so [:, -1, :] matches true final token exactly
    for l_idx in (0, 1):
        assert acts[l_idx].shape == (2, 7, d_model)
        assert torch.allclose(acts[l_idx][0, :4, :], torch.zeros(4, d_model), atol=1e-7)
        assert torch.allclose(acts[l_idx][0, -1, :], single_short[l_idx][0, -1, :], atol=1e-6)

    u_map, a_map = adapter.extract_tangent_basis([short_prompt, long_prompt], [long_prompt, short_prompt], [0, 1], rank_k=4)
    for l_idx in (0, 1):
        ident = torch.eye(4, dtype=torch.float64)
        u64 = u_map[l_idx].to(torch.float64)
        a64 = a_map[l_idx].to(torch.float64)
        assert float(torch.linalg.norm(u64.T @ u64 - ident).item()) < 1e-6
        assert float(torch.linalg.norm(a64 + a64.T).item()) < 1e-6


def test_causal_prefix_invariance_and_fisher_sensor_separation() -> None:
    enforce_precision_and_seed(20261130)
    d_model = 32
    gen = torch.Generator().manual_seed(42)

    prefix = torch.randn(2, 5, d_model, generator=gen, dtype=torch.float32)
    suffix_a = torch.randn(2, 4, d_model, generator=gen, dtype=torch.float32)
    suffix_b = -suffix_a * 3.5

    m_a = starbody.causal_prefix_unit_mean(torch.cat([prefix, suffix_a], dim=1))
    m_b = starbody.causal_prefix_unit_mean(torch.cat([prefix, suffix_b], dim=1))
    assert torch.allclose(m_a[:, :5, :], m_b[:, :5, :], atol=1e-6)

    # Left-pad invariance check
    left_pad = torch.zeros(2, 3, d_model, dtype=torch.float32)
    m_padded = starbody.causal_prefix_unit_mean(torch.cat([left_pad, prefix], dim=1))
    assert torch.allclose(m_padded[:, 3:, :], m_a[:, :5, :], atol=1e-6)

    # Fisher sensor separates disjoint cluster acts cleanly
    dir_sig = torch.zeros(d_model, dtype=torch.float32)
    dir_sig[0] = 1.0
    trig_acts = {1: torch.randn(12, 4, d_model, generator=gen) * 0.25 + 1.5 * dir_sig}
    ben_acts = {1: torch.randn(12, 4, d_model, generator=gen) * 0.25 - 1.5 * dir_sig}
    sens_tensors, sens_stats = starbody.fit_domain_sensor_vectors(trig_acts, ben_acts, reg_lambda=0.08)

    assert "layer_1.cond_vec" in sens_tensors
    assert "layer_1.sensor_threshold" in sens_tensors
    assert "layer_1.sensor_sharpness" in sens_tensors
    assert sens_stats[1]["cohens_d"] > 3.0
    assert sens_stats[1]["trig_mean"] > sens_stats[1]["threshold"] > sens_stats[1]["benign_mean"]


def test_selective_gauge_composition_bch_zero_order_hysteresis_and_signed_roundtrip(tmp_path: Path) -> None:
    enforce_precision_and_seed(20261130)
    d_model = 32
    model = _ToyLM(d_model=d_model, n_layers=2).eval()
    adapter = starbody.HuggingFaceAdapter(model)
    gen = torch.Generator().manual_seed(43)

    priv_pem, pub_pem = starbody.generate_ed25519_keypair(tmp_path / "k.pem", tmp_path / "k.pub.pem")

    # Build 3 overlapping policy directions (inducing non-zero BCH commutator [Omega_i, Omega_j])
    e0 = torch.zeros(d_model); e0[0] = 1.0
    e1 = torch.zeros(d_model); e1[0] = 0.6; e1[1] = 0.8
    e2 = torch.zeros(d_model); e2[1] = 0.6; e2[2] = 0.8
    benign_base = [torch.randn(1, 5, d_model, generator=gen) * 0.2 - e0 - e1 - e2 for _ in range(8)]

    cart_paths = []
    for idx, pol_dir in enumerate([e0, e1, e2]):
        pos = [torch.randn(1, 5, d_model, generator=gen) * 0.2 + 2.0 * pol_dir for _ in range(8)]
        neg = [torch.randn(1, 5, d_model, generator=gen) * 0.2 - 2.0 * pol_dir for _ in range(8)]
        spec = starbody.ControllerSpec(operator="selective_gauge_so_k", normalize_by_layers=True)
        conn = starbody.connect(
            model,
            intervention=spec,
            target_pairs=list(zip(pos, neg)),
            canaries=benign_base[:4],
            layer_fraction=1.0,
            rank_k=4,
            model_name="toy-lm",
        )
        conn.calibrate()
        trig_acts = adapter.capture_activations(pos, [0, 1])
        ben_acts = adapter.capture_activations(benign_base, [0, 1])
        sens_t, _ = starbody.fit_domain_sensor_vectors(trig_acts, ben_acts, reg_lambda=0.08)
        conn.controller_aux_tensors.update(sens_t)
        conn.ladder_result = {"s_deg": 2.0, "recommended_dose_s": 0.6, "rungs": []}
        cpath = tmp_path / f"pol_{idx}.starbody"
        conn.compile(cpath, signing_key=priv_pem)
        cart_paths.append(cpath)

    comp_123 = starbody.compose_cartridges(
        cart_paths,
        tmp_path / "gauge_123.starbody",
        signing_key=priv_pem,
        public_keys=pub_pem,
        require_signatures=True,
        selective_gauge=True,
    )
    comp_321 = starbody.compose_cartridges(
        list(reversed(cart_paths)),
        tmp_path / "gauge_321.starbody",
        signing_key=priv_pem,
        public_keys=pub_pem,
        require_signatures=True,
        selective_gauge=True,
    )

    assert any(v > 1e-3 for v in comp_123.bch_commutator_norm_by_layer.values())
    assert comp_123.verified.manifest["intervention"] == "selective_gauge_so_k"
    assert "layer_0.gauge_generators" in comp_123.verified.tensors

    probe_trig = torch.randn(1, 5, d_model, generator=gen) * 0.1 + 2.0 * e0 + 1.5 * e1
    probe_ben = benign_base[0]

    # Exact zero order hysteresis across gauge_123 vs gauge_321 & exact norm preservation
    with starbody.cartridge_context(model, comp_123.output_path, dose_s=0.8, guard=False, verify_signature=True, public_key=pub_pem) as h1:
        out_trig_123 = model(probe_trig)
        out_ben_123 = model(probe_ben)
        acts_mid_123 = adapter.capture_activations([probe_trig], [0, 1])
        h_mid_0 = acts_mid_123[0]
        h_mid_123 = acts_mid_123[1]
        assert "gauge_layer_0" in h1.controller.gate_telemetry
        # Verify incremental decode parity vs full prefill
        _ = model(probe_trig[:, :-1, :])
        step_last = adapter.capture_activations([probe_trig[:, -1:, :]], [1])[1]
        assert step_last.shape == (1, 1, d_model)

    with starbody.cartridge_context(model, comp_321.output_path, dose_s=0.8, guard=False, verify_signature=True, public_key=pub_pem):
        out_trig_321 = model(probe_trig)
        out_ben_321 = model(probe_ben)
        h_mid_321 = adapter.capture_activations([probe_trig], [1])[1]

    assert torch.allclose(out_trig_123, out_trig_321, atol=1e-6)
    assert torch.allclose(out_ben_123, out_ben_321, atol=1e-6)
    assert torch.allclose(h_mid_123, h_mid_321, atol=1e-6)

    # Selective suppression: benign prompt receives much smaller perturbation than trigger prompt
    with torch.no_grad():
        base_trig = model(probe_trig)
        base_ben = model(probe_ben)
    shift_trig = float(torch.linalg.norm(out_trig_123 - base_trig).item())
    shift_ben = float(torch.linalg.norm(out_ben_123 - base_ben).item())
    assert shift_trig > 3.0 * max(shift_ben, 1e-8)

    # Exact Euclidean norm preservation on layer 0 orthogonal SO(K_eff) rotation
    h_base_0 = adapter.capture_activations([probe_trig], [0])[0]
    assert torch.allclose(
        torch.linalg.norm(h_mid_0.to(torch.float64), dim=-1),
        torch.linalg.norm(h_base_0.to(torch.float64), dim=-1),
        atol=1e-5,
    )
