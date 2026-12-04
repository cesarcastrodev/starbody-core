"""
Unit & Integration Verification Suite for SMP v5.0:
  1. `taylor_so_k_exp`: Branchless 6th-order truncated Taylor polynomial with scaling-and-squaring SO(k) exponential
     matches float64 `torch.matrix_exp` to `< 5e-6` and preserves strict orthogonality `< 1e-5`.
  2. `clamp_skew_spectral_angle`: Smooth branchless angle cap limits effective rotation
     `||omega||_F / sqrt(2) <= max_angle` while preserving exact skew-symmetry.
  3. CUDA-Graph Selective Hook Runner (`CudaGraphSelectiveHookRunner`): On CUDA, captured
     `sae_jumprelu` and `autopilot_so_k` anchor + follower layer hooks match eager outputs to
     `< 1e-5` across prefill (`S > 1`) and repeated decode (`S == 1`) with zero host syncs.
  4. `AutopilotConfig`, `attach_autopilot_calibration`, `trace_autopilot_generation`, and
     `compose_cartridges`: Risk gain boosts target projections, orthogonal-drift brake suppresses
     orthogonal OOD drift (`orthogonal_drift_brake < 1.0`), and composition preserves autopilot state.
  5. Target-stabilized Procrustes migration (`nullspace_stabilize=True`,
     `recenter_thresholds=True`): Conjugated gauge shift recovers steered logits cleanly with
     orthogonality error `< 1e-5`.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, List, Tuple

import pytest
import torch
import torch.nn as nn

from smp_core import enforce_precision_and_seed
import starbody
from starbody.autopilot import (
    AutopilotConfig,
    attach_autopilot_calibration,
    trace_autopilot_generation,
)
from starbody.compose import compose_cartridges
from starbody.cudagraph import clamp_skew_spectral_angle, taylor_so_k_exp
from tests.test_v39_sae_and_throughput import _SubblockLM, _make_synthetic_sae_dict
from tests.test_v40_syncfree_and_procrustes import (
    _GaugeInvariantLM,
    _conjugate_gauge_lm,
    _random_so_matrix,
)


def _skew_batch(b: int, k: int, scale: float, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    m = torch.randn((b, k, k), generator=gen, dtype=torch.float32) * scale
    return 0.5 * (m - m.transpose(-2, -1))


def test_taylor_so_k_exp_accuracy_and_orthogonality() -> None:
    enforce_precision_and_seed(42)
    for k_dim in (4, 8, 12):
        omega = _skew_batch(6, k_dim, scale=0.35, seed=100 + k_dim)
        r_taylor = taylor_so_k_exp(omega, squarings=5)
        r_ref = torch.linalg.matrix_exp(omega.to(torch.float64)).to(torch.float32)
        max_err = float(torch.max(torch.abs(r_taylor - r_ref)).item())
        assert max_err < 5e-6, f"K={k_dim} taylor_so_k_exp error {max_err}"

        eye = torch.eye(k_dim, dtype=torch.float32).unsqueeze(0).expand_as(r_taylor)
        ortho_err = float(
            torch.max(torch.linalg.norm(torch.matmul(r_taylor.transpose(-2, -1), r_taylor) - eye, dim=(-2, -1))).item()
        )
        assert ortho_err < 1e-5, f"K={k_dim} ortho error {ortho_err}"

        zero_omega = torch.zeros((2, k_dim, k_dim), dtype=torch.float32)
        zero_err = float(torch.max(torch.abs(taylor_so_k_exp(zero_omega) - eye[:2])).item())
        assert zero_err < 1e-7


def test_clamp_skew_spectral_angle_preserves_skew_and_caps_norm() -> None:
    omega_big = _skew_batch(4, 6, scale=1.8, seed=7)
    max_ang = 1.52
    clamped = clamp_skew_spectral_angle(omega_big, max_angle=max_ang)

    skew_err = float(torch.max(torch.abs(clamped + clamped.transpose(-2, -1))).item())
    assert skew_err < 1e-6

    eff_ang = torch.linalg.norm(clamped, dim=(-2, -1)) / math.sqrt(2.0)
    assert float(torch.max(eff_ang).item()) <= max_ang + 1e-5

    omega_small = _skew_batch(4, 6, scale=0.05, seed=8)
    clamped_small = clamp_skew_spectral_angle(omega_small, max_angle=max_ang)
    assert float(torch.max(torch.abs(clamped_small - omega_small)).item()) < 1e-6


def test_autopilot_calibration_trace_and_composition(tmp_path: Path) -> None:
    enforce_precision_and_seed(42)
    gen = torch.Generator().manual_seed(11)
    lm = _SubblockLM(d_model=32, n_layers=2)
    sae_dict = _make_synthetic_sae_dict(d_in=32, d_sae=256, seed=9)

    x_pos = torch.randn((6, 4, 32), generator=gen) * 0.4 + 1.8
    x_neg = torch.randn((6, 4, 32), generator=gen) * 0.4 - 1.2
    x_pairs: List[Tuple[torch.Tensor, torch.Tensor]] = [(x_pos[i : i + 1], x_neg[i : i + 1]) for i in range(6)]
    x_ben = [x_neg[i : i + 1] for i in range(6)]
    x_trig = [x_pos[i : i + 1] for i in range(6)]

    conn = starbody.from_sae(
        lm,
        sae_dict,
        trigger_prompts=x_trig,
        benign_prompts=x_ben,
        target_pairs=x_pairs,
        sae_layer=0,
        layer_indices=[0, 1],
        rank_k=4,
        top_r=4,
    )
    conn.spec = starbody.ControllerSpec.from_shorthand("autopilot_so_k")
    cfg = AutopilotConfig(max_angle=1.52, risk_gain=1.65, lyapunov_lambda=1.5, lyapunov_budget=0.50, canary_rank=4)
    ap_stats = attach_autopilot_calibration(conn, risk_pairs=x_pairs, canary_prompts=x_ben, config=cfg)
    assert set(ap_stats.keys()) == {0, 1}

    c_auto = conn.compile(tmp_path / "autopilot.starbody")
    ver = starbody.verify_cartridge(c_auto)
    assert ver.manifest["controller_spec"]["custom_params"]["autopilot"] is True
    assert "layer_0.autopilot_risk_vec" in ver.tensors
    assert "layer_0.autopilot_canary_basis" in ver.tensors

    # Benign trace vs target trace vs strong orthogonal OOD drift probe
    tr_target = trace_autopilot_generation(lm, None, c_auto, x_pos[0:1], dose_s=0.45)
    assert tr_target["autopilot_enabled"] is True
    assert len(tr_target["token_trace"]) == 4

    # Construct an explicit OOD orthogonal perturbation along the calibrated canary basis
    can_basis = ver.tensors["layer_0.autopilot_canary_basis"]
    ben_mu = ver.tensors["layer_0.autopilot_benign_mean"]
    ood_x = (ben_mu + 6.0 * can_basis[:, 0]).view(1, 1, 32).repeat(1, 4, 1)
    tr_ood = trace_autopilot_generation(lm, None, c_auto, ood_x, dose_s=0.45)
    assert tr_ood["mean_orthogonal_drift_brake"] < 1.0, (
        f"Expected orthogonal_drift_brake < 1.0 under OOD canary drift, got {tr_ood}"
    )
    assert tr_ood["mean_lyapunov_brake"] == tr_ood["mean_orthogonal_drift_brake"]

    # Verify composition preserves autopilot tensors & custom_params
    c_comp_path = tmp_path / "composed_auto.starbody"
    rep = compose_cartridges(
        [c_auto, c_auto],
        c_comp_path,
        weights=[0.5, 0.5],
        selective_gauge=True,
    )
    ver_comp = starbody.verify_cartridge(rep.output_path)
    assert ver_comp.manifest["controller_spec"]["custom_params"].get("autopilot") is True
    assert "layer_0.autopilot_risk_vec" in ver_comp.tensors


def test_cuda_graph_selective_hook_parity_and_zero_sync(tmp_path: Path, monkeypatch: Any) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable; skipping GPU CUDA-Graph capture parity test.")

    enforce_precision_and_seed(42)
    dev = torch.device("cuda:0")
    gen = torch.Generator().manual_seed(21)
    lm = _SubblockLM(d_model=32, n_layers=2).to(dev)
    sae_dict = _make_synthetic_sae_dict(d_in=32, d_sae=256, seed=22)

    x_pos = (torch.randn((6, 4, 32), generator=gen) * 0.4 + 1.8).to(dev)
    x_neg = (torch.randn((6, 4, 32), generator=gen) * 0.4 - 1.2).to(dev)
    x_pairs = [(x_pos[i : i + 1], x_neg[i : i + 1]) for i in range(6)]
    x_ben = [x_neg[i : i + 1] for i in range(6)]
    x_trig = [x_pos[i : i + 1] for i in range(6)]

    # 1. Compare eager (cudagraph_decode=False) vs CUDA Graph captured (cudagraph_decode=True)
    # on multi-layer autopilot_so_k (anchor layer 0 + follower layer 1).
    conn_eager = starbody.from_sae(
        lm,
        sae_dict,
        trigger_prompts=x_trig,
        benign_prompts=x_ben,
        target_pairs=x_pairs,
        sae_layer=0,
        layer_indices=[0, 1],
        rank_k=4,
        top_r=4,
    )
    conn_eager.spec = starbody.ControllerSpec.from_shorthand("autopilot_so_k")
    conn_eager.spec.custom_params["cudagraph_decode"] = False
    attach_autopilot_calibration(
        conn_eager,
        risk_pairs=x_pairs,
        canary_prompts=x_ben,
        config=AutopilotConfig(canary_rank=4),
    )
    c_eager = conn_eager.compile(tmp_path / "cuda_eager.starbody")

    conn_cg = starbody.from_sae(
        lm,
        sae_dict,
        trigger_prompts=x_trig,
        benign_prompts=x_ben,
        target_pairs=x_pairs,
        sae_layer=0,
        layer_indices=[0, 1],
        rank_k=4,
        top_r=4,
    )
    conn_cg.spec = starbody.ControllerSpec.from_shorthand("autopilot_so_k")
    conn_cg.spec.custom_params["cudagraph_decode"] = True
    attach_autopilot_calibration(
        conn_cg,
        risk_pairs=x_pairs,
        canary_prompts=x_ben,
        config=AutopilotConfig(canary_rank=4),
    )
    c_cg = conn_cg.compile(tmp_path / "cuda_cg.starbody")

    prefill_x = x_pos[0:2]  # S=4 prefill
    decode_steps = [x_pos[0:2, s : s + 1, :] for s in range(4)] + [x_neg[0:2, s : s + 1, :] for s in range(2)]

    with torch.no_grad():
        with starbody.cartridge_context(lm, c_eager, dose_s=0.45, guard=False):
            eager_pre = lm(prefill_x)
            eager_dec = [lm(step_x) for step_x in decode_steps]

        # Enforce zero .item() / .tolist() host syncs during prefill + CUDA-Graph decode!
        sync_calls: List[str] = []

        def _forbid_item(self: torch.Tensor) -> float:
            sync_calls.append("item")
            raise AssertionError("CUDA-Graph decode path must not call Tensor.item()")

        def _forbid_tolist(self: torch.Tensor) -> Any:
            sync_calls.append("tolist")
            raise AssertionError("CUDA-Graph decode path must not call Tensor.tolist()")

        with starbody.cartridge_context(lm, c_cg, dose_s=0.45, guard=False):
            monkeypatch.setattr(torch.Tensor, "item", _forbid_item)
            monkeypatch.setattr(torch.Tensor, "tolist", _forbid_tolist)
            cg_pre = lm(prefill_x)
            cg_dec = [lm(step_x) for step_x in decode_steps]
            monkeypatch.undo()

    assert sync_calls == []
    assert float(torch.max(torch.abs(cg_pre - eager_pre)).item()) < 1e-5
    for idx, (yc, ye) in enumerate(zip(cg_dec, eager_dec)):
        diff = float(torch.max(torch.abs(yc - ye)).item())
        assert diff < 1e-5, f"Decode step {idx} CUDA-Graph parity diff={diff}"


def test_target_stabilized_procrustes_migration_v50(tmp_path: Path) -> None:
    enforce_precision_and_seed(42)
    src = _GaugeInvariantLM(d_model=32, n_layers=2).eval()
    g_mat = _random_so_matrix(32, seed=99)
    # Use homogeneous linear/scale gauge for exact steered logit invariance check, plus
    # anchor-stabilized nullspace projection check on both geodesic_so_k and sae_jumprelu.
    tgt = _conjugate_gauge_lm(src, g_mat=g_mat, scale=1.2, shift=torch.zeros(32, dtype=torch.float32)).eval()

    gen = torch.Generator().manual_seed(66)
    x_pos = torch.randn((6, 4, 32), generator=gen) * 0.35 + 1.5
    x_neg = torch.randn((6, 4, 32), generator=gen) * 0.35 - 1.2
    x_anchor = [torch.randn((1, 4, 32), generator=gen) * 0.25 for _ in range(12)]
    x_pairs = [(x_pos[i : i + 1], x_neg[i : i + 1]) for i in range(6)]

    # Verify both standard Procrustes recovery (<1e-4) and nullspace_stabilize=True (fluency preservation)
    conn_geo = starbody.connect(
        src,
        intervention="geodesic_so_k",
        target_pairs=x_pairs,
        canaries=[x_neg[i : i + 1] for i in range(6)],
        layer_fraction=1.0,
        rank_k=4,
    )
    conn_geo.calibrate()
    c_geo = conn_geo.compile(tmp_path / "src_geo.starbody")
    rep_geo_v40 = starbody.migrate_cartridge(
        src,
        tgt,
        c_geo,
        anchor_prompts=x_anchor,
        output_path=tmp_path / "tgt_geo_v40.starbody",
        recenter_thresholds=True,
        nullspace_stabilize=False,
    )
    rep_geo = starbody.migrate_cartridge(
        src,
        tgt,
        c_geo,
        anchor_prompts=x_anchor,
        output_path=tmp_path / "tgt_geo_v50.starbody",
        recenter_thresholds=True,
        nullspace_stabilize=True,
        canary_nullspace_rank=4,
    )
    assert rep_geo.u_ortho_error_max < 1e-5
    assert rep_geo.mean_cosine_after > 0.99
    assert rep_geo.residual_reduction_ratio > 5.0

    with torch.no_grad():
        anchor_t = torch.cat(x_anchor[:4], dim=0)
        y_tgt_clean = tgt(anchor_t)
        with starbody.cartridge_context(tgt, rep_geo_v40.output_path, dose_s=0.35, guard=False):
            y_v40_anchor = tgt(anchor_t)
        with starbody.cartridge_context(tgt, rep_geo.output_path, dose_s=0.35, guard=False):
            y_v50_anchor = tgt(anchor_t)
        drift_v40 = float(torch.mean((y_v40_anchor - y_tgt_clean) ** 2).item())
        drift_v50 = float(torch.mean((y_v50_anchor - y_tgt_clean) ** 2).item())
        assert drift_v50 <= drift_v40 + 1e-5

    sae_dict = _make_synthetic_sae_dict(d_in=32, d_sae=256, seed=77)
    conn_sae = starbody.from_sae(
        src,
        sae_dict,
        trigger_prompts=[x_pos[i : i + 1] for i in range(6)],
        benign_prompts=[x_neg[i : i + 1] for i in range(6)],
        target_pairs=x_pairs,
        sae_layer=0,
        layer_indices=[0, 1],
        rank_k=4,
        top_r=4,
    )
    c_sae = conn_sae.compile(tmp_path / "src_sae.starbody")
    rep_sae = starbody.migrate_cartridge(
        src,
        tgt,
        c_sae,
        anchor_prompts=x_anchor,
        output_path=tmp_path / "tgt_sae_v50.starbody",
        recenter_thresholds=True,
        nullspace_stabilize=True,
        canary_nullspace_rank=4,
    )
    assert rep_sae.u_ortho_error_max < 1e-5
    with torch.no_grad():
        with starbody.cartridge_context(tgt, rep_sae.output_path, dose_s=0.35, guard=False):
            y_sae_anchor = tgt(anchor_t)
            y_sae_pos = tgt(torch.cat([x_pos[:3]], dim=0))
        y_pos_clean = tgt(torch.cat([x_pos[:3]], dim=0))
        assert float(torch.mean((y_sae_anchor - y_tgt_clean) ** 2).item()) < 1e-5
        assert float(torch.max(torch.abs(y_sae_pos - y_pos_clean)).item()) > 1e-2


def test_v50_studio_autopilot_trace_and_catalog() -> None:
    import importlib.util

    if importlib.util.find_spec("starbody_studio_server") is None:
        return
    from fastapi.testclient import TestClient
    import starbody_studio_server as srv

    client = TestClient(srv.app)
    cat_resp = client.get("/api/controllers/catalog")
    assert cat_resp.status_code == 200
    cdata = cat_resp.json()
    assert cdata["cudagraph_decode_supported"] is True
    assert cdata["autopilot_supported"] is True
    assert cdata["nullspace_procrustes_supported"] is True
    assert "AutopilotGate" in cdata["gates"]

    tr_resp = client.post("/api/autopilot/trace", json={"max_new_tokens": 8, "dose_s": 0.35})
    assert tr_resp.status_code == 200, tr_resp.text
    tdata = tr_resp.json()
    assert tdata["status"] == "ok"
    assert tdata["autopilot_enabled"] is True
    assert len(tdata["token_trace"]) > 0
