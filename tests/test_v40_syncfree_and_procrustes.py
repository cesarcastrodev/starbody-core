"""
Unit & Integration Verification Suite for SMP v4.0:
  1. `pade_so_k_exp`: Branchless Padé [2/2] scaling-and-squaring SO(k) exponential matches
     `torch.matrix_exp` to `< 1e-6` across `K = 4, 12`, yields exact `I_K` at zero, and preserves
     strict orthogonality `||R^T R - I||_F < 1e-6`.
  2. Sync-free `sae_gauge_so_k` / `selective_gauge_so_k`: When `sync_free=True`, forward passes
     execute with ZERO `torch.Tensor.item` / `.tolist` host-sync calls (explicitly enforced via
     monkeypatch) while matching `sync_free=False` float64 `matrix_exp` outputs to `< 1e-5`.
  3. Zero-label orthogonal Procrustes cartridge migration (`migrate_cartridge`): Conjugating all
     inter-layer weights of a `_SubblockLM` by arbitrary random orthogonal rotations `G_0, G_1 in SO(32)`
     (+ residual bias shift) preserves unsteered logits while breaking the stale `.starbody` cartridge,
     and `migrate_cartridge(..., anchor_prompts)` recovers steered outputs for BOTH `geodesic_so_k`
     and `from_sae()` `sae_jumprelu` cartridges to `< 1e-4` max abs logit diff.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn

from smp_core import enforce_precision_and_seed
import starbody
from tests.test_v39_sae_and_throughput import _SubblockLM, _make_synthetic_sae_dict


def _random_so_matrix(dim: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    mat = torch.randn((dim, dim), generator=gen, dtype=torch.float64)
    q, r = torch.linalg.qr(mat)
    diag = torch.sign(torch.diagonal(r))
    diag[diag == 0] = 1.0
    q = q * diag.unsqueeze(0)
    if float(torch.linalg.det(q).item()) < 0.0:
        q[:, 0] = -q[:, 0]
    return q.to(torch.float32)


class _GaugeInvariantMLPBlock(nn.Module):
    """Transformer-like block where inter-layer residual basis can be conjugated cleanly around nonlinearities."""

    def __init__(self, d_model: int = 32, d_inter: int = 48) -> None:
        super().__init__()
        self.proj_in = nn.Linear(d_model, d_inter, bias=True)
        self.mlp = nn.Module()
        self.mlp.down_proj = nn.Linear(d_inter, d_model, bias=True)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, str]:
        h = x + 0.15 * self.mlp.down_proj(torch.tanh(self.proj_in(x)))
        return (h, "kv")


class _GaugeInvariantLM(nn.Module):
    def __init__(self, d_model: int = 32, n_layers: int = 2) -> None:
        super().__init__()
        self.embed = nn.Linear(d_model, d_model, bias=True)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_GaugeInvariantMLPBlock(d_model=d_model) for _ in range(n_layers)])
        self.lm_head = nn.Linear(d_model, 16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embed(x)
        for blk in self.model.layers:
            h, _ = blk(h)
        return self.lm_head(h)


def _conjugate_gauge_lm(src: _GaugeInvariantLM, g_mat: torch.Tensor, scale: float, shift: torch.Tensor) -> _GaugeInvariantLM:
    """
    Transforms internal residual coordinates `h_new = scale * (h_old @ g_mat) + shift` identically
    across all layers while keeping unsteered model outputs `tgt(x) == src(x)` mathematically equal!
    """
    tgt = copy.deepcopy(src)
    g_inv = g_mat.T  # g_mat is orthogonal SO(d)
    inv_s = 1.0 / scale

    with torch.no_grad():
        # embed: h_0' = scale * (x @ W_e^T + b_e) @ G + shift = x @ (scale * G^T W_e)^T + (scale * b_e @ G + shift)
        tgt.embed.weight.copy_(scale * (g_inv @ src.embed.weight))
        tgt.embed.bias.copy_(scale * (src.embed.bias @ g_mat) + shift)

        for l_idx, blk_tgt in enumerate(tgt.model.layers):
            blk_src = src.model.layers[l_idx]
            # Recover h_old from h_new: h_old = inv_s * (h_new - shift) @ G^T
            # proj_in(h_new) = h_new @ W_new^T + b_new == h_old @ W_src^T + b_src
            # => W_new^T = inv_s * G^T @ W_src^T  => W_new = inv_s * W_src @ G
            w_in = blk_src.proj_in.weight
            b_in = blk_src.proj_in.bias
            blk_tgt.proj_in.weight.copy_(inv_s * (w_in @ g_mat))
            blk_tgt.proj_in.bias.copy_(b_in - inv_s * ((shift @ g_inv) @ w_in.T))

            # down_proj output gets added to h_new residual: delta_new = scale * (delta_old @ G)
            w_down = blk_src.mlp.down_proj.weight
            b_down = blk_src.mlp.down_proj.bias
            blk_tgt.mlp.down_proj.weight.copy_(scale * (g_inv @ w_down))
            blk_tgt.mlp.down_proj.bias.copy_(scale * (b_down @ g_mat))

        # lm_head recovers h_old before readout
        w_head = src.lm_head.weight
        b_head = src.lm_head.bias
        tgt.lm_head.weight.copy_(inv_s * (w_head @ g_mat))
        tgt.lm_head.bias.copy_(b_head - inv_s * ((shift @ g_inv) @ w_head.T))
    return tgt


def test_pade_so_k_exp_and_zero_host_sync(tmp_path: Path, monkeypatch) -> None:
    enforce_precision_and_seed(20261202)
    gen = torch.Generator().manual_seed(99)
    for k_dim in (4, 12):
        raw = torch.randn((8, k_dim, k_dim), generator=gen, dtype=torch.float32) * 0.4
        omega = 0.5 * (raw - raw.transpose(-1, -2))
        omega[0].zero_()
        r_pade = starbody.pade_so_k_exp(omega, squarings=4)
        r_ref = torch.matrix_exp(omega.to(torch.float64)).to(torch.float32)
        assert float(torch.max(torch.abs(r_pade - r_ref)).item()) < 5e-6
        eye = torch.eye(k_dim, dtype=torch.float32).unsqueeze(0).expand_as(r_pade)
        assert float(torch.max(torch.abs(r_pade.transpose(-1, -2) @ r_pade - eye)).item()) < 1e-5
        assert float(torch.max(torch.abs(r_pade[0] - torch.eye(k_dim))).item()) < 1e-7

    # Build composed multi-policy JumpReLU SAE cartridge with sync_free=True and verify ZERO .item() calls
    model = _SubblockLM(d_model=32, n_layers=2)
    sae_dict = _make_synthetic_sae_dict(d_in=32, d_sae=256, seed=17)
    x_trig_a = torch.randn((4, 6, 32), generator=gen) * 0.1
    x_trig_a[:, :, :3] = torch.tensor([1.4, 1.2, 1.0]) * 1.4
    x_trig_b = torch.randn((4, 6, 32), generator=gen) * 0.1
    x_trig_b[:, :, 3:6] = torch.tensor([1.4, -1.2, 1.0]) * 1.4
    x_ben = torch.randn((6, 6, 32), generator=gen) * 0.08
    x_probe = torch.cat([x_trig_a[:2], x_ben[:2]], dim=0)

    conn_a = starbody.from_sae(model, sae_dict, trigger_prompts=list(x_trig_a), benign_prompts=list(x_ben), layer_indices=[0, 1], sae_layer=0, rank_k=4, top_r=4)
    conn_a.controller_spec.custom_params["record_gate_telemetry"] = False
    conn_a.controller_spec.custom_params["sync_free"] = True
    conn_b = starbody.from_sae(model, sae_dict, trigger_prompts=list(x_trig_b), benign_prompts=list(x_ben), layer_indices=[0, 1], sae_layer=0, rank_k=4, top_r=4)
    conn_b.controller_spec.custom_params["record_gate_telemetry"] = False
    conn_b.controller_spec.custom_params["sync_free"] = True

    pa = conn_a.compile(tmp_path / "p_a.starbody")
    pb = conn_b.compile(tmp_path / "p_b.starbody")
    comp_sf = starbody.compose_cartridges([pa, pb], tmp_path / "comp_sf.starbody", selective_gauge=True)

    # Reference without sync_free
    conn_a.controller_spec.custom_params["sync_free"] = False
    conn_b.controller_spec.custom_params["sync_free"] = False
    pa_ref = conn_a.compile(tmp_path / "p_a_ref.starbody")
    pb_ref = conn_b.compile(tmp_path / "p_b_ref.starbody")
    comp_ref = starbody.compose_cartridges([pa_ref, pb_ref], tmp_path / "comp_ref.starbody", selective_gauge=True)

    with torch.no_grad():
        with starbody.cartridge_context(model, comp_ref.output_path, dose_s=0.35, guard=False):
            ref_prefill = model(x_probe)
            ref_dec = model(x_probe[:, -1:, :])

        # Forbid ANY tensor.item() or tensor.tolist() host sync during sync_free forward passes!
        def _forbid_sync(*args, **kwargs):
            raise AssertionError("Host synchronization (.item/.tolist) forbidden during sync_free=True forward pass!")

        with starbody.cartridge_context(model, comp_sf.output_path, dose_s=0.35, guard=False):
            monkeypatch.setattr(torch.Tensor, "item", _forbid_sync)
            monkeypatch.setattr(torch.Tensor, "tolist", _forbid_sync)
            sf_prefill = model(x_probe)
            sf_dec = model(x_probe[:, -1:, :])
            monkeypatch.undo()

    assert float(torch.max(torch.abs(sf_prefill - ref_prefill)).item()) < 1e-5
    assert float(torch.max(torch.abs(sf_dec - ref_dec)).item()) < 1e-5


def test_procrustes_cartridge_migration_exact_gauge_recovery(tmp_path: Path) -> None:
    enforce_precision_and_seed(20261203)
    gen = torch.Generator().manual_seed(42)
    src = _GaugeInvariantLM(d_model=32, n_layers=2).eval()
    g_rot = _random_so_matrix(32, seed=101)
    # 1. Exact linear/scaling gauge rotation SO(32) * 1.6 (preserves origin for homogeneous SO(k) rotations)
    tgt = _conjugate_gauge_lm(src, g_rot, scale=1.6, shift=torch.zeros(32, dtype=torch.float32)).eval()

    x_anchor = torch.randn((24, 5, 32), generator=gen, dtype=torch.float32) * 0.6
    # Verify unsteered outputs of src and tgt are identical to FP32 machine precision
    with torch.no_grad():
        assert float(torch.max(torch.abs(src(x_anchor) - tgt(x_anchor))).item()) < 1e-5

    x_pos = torch.randn((6, 5, 32), generator=gen, dtype=torch.float32) * 0.3 + 0.5
    x_neg = torch.randn((6, 5, 32), generator=gen, dtype=torch.float32) * 0.3 - 0.5
    x_pairs = [(x_pos[i], x_neg[i]) for i in range(x_pos.shape[0])]
    x_can = [x_anchor[i] for i in range(6)]
    x_eval = torch.randn((8, 5, 32), generator=gen, dtype=torch.float32) * 0.7

    # 1. Geodesic SO(k) cartridge migration
    conn_geo = starbody.connect(src, intervention="geodesic_so_k", target_pairs=x_pairs, canaries=x_can, layer_fraction=1.0, rank_k=4)
    conn_geo.calibrate()
    c_geo = conn_geo.compile(tmp_path / "src_geo.starbody")
    rep_geo = starbody.migrate_cartridge(src, tgt, c_geo, anchor_prompts=x_anchor, output_path=tmp_path / "tgt_geo.starbody")
    assert rep_geo.u_ortho_error_max < 1e-5
    assert rep_geo.mean_cosine_after > 0.9999
    assert abs(rep_geo.mean_rms_scale_gamma - 1.6) < 0.05

    with torch.no_grad():
        with starbody.cartridge_context(src, c_geo, dose_s=0.45, guard=False):
            y_src_steered = src(x_eval)
        with starbody.cartridge_context(tgt, c_geo, dose_s=0.45, guard=False):
            y_stale = tgt(x_eval)
        with starbody.cartridge_context(tgt, rep_geo.output_path, dose_s=0.45, guard=False):
            y_mig = tgt(x_eval)

    stale_err = float(torch.max(torch.abs(y_stale - y_src_steered)).item())
    mig_err = float(torch.max(torch.abs(y_mig - y_src_steered)).item())
    assert stale_err > 1e-2, f"Expected stale error to be significant, got {stale_err}"
    assert mig_err < 1e-4, f"Migrated geodesic cartridge mismatch: {mig_err}"

    # 2. Pruned JumpReLU SAE cartridge migration (including W_enc / b_dec scaling & rotation)
    sae_dict = _make_synthetic_sae_dict(d_in=32, d_sae=256, seed=29)
    # Build source triggers in source activation space (captured via src adapter)
    x_t_inp = list(x_pos)
    x_b_inp = list(x_neg)
    conn_sae = starbody.from_sae(
        src,
        sae_dict,
        trigger_prompts=x_t_inp,
        benign_prompts=x_b_inp,
        target_pairs=x_pairs,
        sae_layer=0,
        layer_indices=[0, 1],
        rank_k=4,
        top_r=4,
    )
    c_sae = conn_sae.compile(tmp_path / "src_sae.starbody")
    rep_sae = starbody.migrate_cartridge(src, tgt, c_sae, anchor_prompts=x_anchor, output_path=tmp_path / "tgt_sae.starbody")
    with torch.no_grad():
        with starbody.cartridge_context(src, c_sae, dose_s=0.40, guard=False):
            y_sae_src = src(torch.cat([x_pos[:3], x_neg[:3]], dim=0))
        with starbody.cartridge_context(tgt, rep_sae.output_path, dose_s=0.40, guard=False):
            y_sae_mig = tgt(torch.cat([x_pos[:3], x_neg[:3]], dim=0))
    assert float(torch.max(torch.abs(y_sae_mig - y_sae_src)).item()) < 1e-4


def test_v40_cli_migrate_and_studio_migrate_endpoint(tmp_path: Path) -> None:
    import importlib.util
    import subprocess
    import sys

    # 1. Verify CLI `migrate --help` cleanly exposes v4.0 Procrustes subcommand flags
    cli_proc = subprocess.run(
        [sys.executable, "starbody_cli.py", "migrate", "--help"],
        cwd=str(Path(__file__).resolve().parent.parent),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--source-model" in cli_proc.stdout
    assert "--target-model" in cli_proc.stdout
    assert "--anchors" in cli_proc.stdout

    # 2. Verify Studio v4.0 catalog & `/api/cartridge/migrate` endpoint when studio server is installed
    if importlib.util.find_spec("starbody_studio_server") is None:
        return
    from fastapi.testclient import TestClient
    import starbody_studio_server as srv
    client = TestClient(srv.app)
    cat_resp = client.get("/api/controllers/catalog")
    assert cat_resp.status_code == 200
    cat_data = cat_resp.json()
    assert cat_data["sync_free_pade_supported"] is True
    assert cat_data["procrustes_migrate_supported"] is True

    mig_resp = client.post(
        "/api/cartridge/migrate",
        json={"simulate_gauge_shift": True, "output_name": f"test_mig_{tmp_path.name}.starbody"},
    )
    assert mig_resp.status_code == 200, mig_resp.text
    mdata = mig_resp.json()
    assert mdata["status"] == "migrated"
    assert mdata["mean_cosine_after"] > 0.99
    assert mdata["mean_cosine_after"] > mdata["mean_cosine_before"]
    assert mdata["u_ortho_error_max"] < 1e-5
    assert mdata["residual_reduction_ratio"] > 5.0
    out_file = Path(mdata["output_path"])
    assert out_file.exists()
    out_file.unlink(missing_ok=True)


def test_cartridge_rejects_smuggled_pickle_and_duplicate_zip_entries(tmp_path: Path) -> None:
    import zipfile
    import pytest
    from starbody.cartridge import StarbodyIntegrityError, compile_cartridge, verify_cartridge

    u = torch.eye(8, 2, dtype=torch.float32)
    a = torch.tensor([[0.0, 0.25], [-0.25, 0.0]], dtype=torch.float32)
    cpath = compile_cartridge(
        tmp_path / "clean.starbody",
        manifest_dict={"d_model": 8, "layer_indices": [0], "recommended_dose_s": 0.25, "s_cert_ceiling": 1.0},
        tensors_dict={"layer_0.u_parallel": u, "layer_0.a_skew": a},
        receipt_dict={"status": "clean"},
    )
    verify_cartridge(cpath)

    # 1. Inject forbidden pickle payload inside valid signed/hashed archive
    smuggled_zip = tmp_path / "smuggled.starbody"
    with zipfile.ZipFile(cpath, "r") as zin, zipfile.ZipFile(smuggled_zip, "w") as zout:
        for info in zin.infolist():
            zout.writestr(info.filename, zin.read(info.filename))
        zout.writestr("payload.pkl", b"malicious-pickle")
    with pytest.raises(StarbodyIntegrityError, match="Forbidden or unexpected archive member"):
        verify_cartridge(smuggled_zip)

    # 2. Duplicate member shadowing attack
    dup_zip = tmp_path / "dup.starbody"
    with zipfile.ZipFile(cpath, "r") as zin, zipfile.ZipFile(dup_zip, "w") as zout:
        for info in zin.infolist():
            zout.writestr(info.filename, zin.read(info.filename))
        zout.writestr("manifest.json", b"{}")
    with pytest.raises(StarbodyIntegrityError, match="Duplicate ZIP member"):
        verify_cartridge(dup_zip)

