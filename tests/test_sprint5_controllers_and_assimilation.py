"""
Verification Suite for SMP v3.7 Sprint 5 — Varied/Customizable Controllers & Endogenous Assimilation:
  1. Spatial operators: Generalized SO(6) custom plane_weights, Householder reflection (norm-preserving & involutive),
     closed-form LEACE concept erasure (>99.9% mean difference collapse), Affine LoReFT/ACE, and Spherical Slerp.
  2. Dynamic gating & plugin extensibility: CASTGate conditional selectivity, HomeostaticPIDGate setpoint regulation,
     PhaseSchedule (`think`/`answer`), `hook_target="mlp_down"`, and `@starbody.register_controller`.
  3. Endogenous assimilation (`starbody.assimilate()`): `weight_fold` (non-destructive copy + null-space canary protection),
     `lora_export` (PEFT safetensors exact numerical equivalence), and `self_distill` (KL + E_perp-barrier loss drop & ledger seal).
  4. CLI `assimilate` subcommand, Studio `/api/controllers/catalog` & `/api/cartridge/assimilate`, and synced HTML verification.
  5. Live `HuggingFaceTB/SmolLM2-135M` (`bfloat16` on RTX 3050) `lora_export` & `weight_fold` assimilation without runtime hooks.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
import shutil
from typing import Any, Dict, List, Tuple

import pytest
import torch
import torch.nn as nn

try:
    import fastapi  # noqa: F401
    from starlette.testclient import TestClient
except ImportError:
    TestClient = None  # type: ignore[assignment]

try:
    import starbody_studio_server as srv
except ImportError:
    srv = None  # type: ignore[assignment]

from safetensors.torch import load_file as safetensors_load_file

from smp_core import DriveExperimentVault, enforce_precision_and_seed
import starbody
import starbody_cli


class _MLPSubBlock(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.down_proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.tanh(x))


class _RichBlock(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.mlp = _MLPSubBlock(d_model)
        self.fc2 = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, str]:
        h = self.norm(x)
        return (x + 0.15 * self.fc2(self.mlp(h)), "kv")


class _Sprint5ToyLM(nn.Module):
    def __init__(self, d_model: int = 24, n_layers: int = 2) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_RichBlock(d_model) for _ in range(n_layers)])
        self.lm_head = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for blk in self.model.layers:
            h, _ = blk(h)
        return self.lm_head(h)


def test_varied_spatial_controllers_norm_involutive_and_leace_erasure() -> None:
    enforce_precision_and_seed(20261117)
    d_model = 24
    model = _Sprint5ToyLM(d_model=d_model, n_layers=2).eval()
    adapter = starbody.HuggingFaceAdapter(model)
    gen = torch.Generator().manual_seed(701)

    pos = [torch.randn(1, 5, d_model, generator=gen, dtype=torch.float32) + 1.2 for _ in range(4)]
    neg = [torch.randn(1, 5, d_model, generator=gen, dtype=torch.float32) - 1.2 for _ in range(4)]
    probe = torch.randn(2, 5, d_model, generator=gen, dtype=torch.float32)

    # 1. Generalized SO(6) with custom multi-plane weights
    spec_so6 = starbody.ControllerSpec(
        operator="geodesic_so_k",
        plane_weights=[1.0, 0.7, 0.3],
        layer_schedule="gaussian_mid_band",
    )
    conn_so6 = starbody.connect(
        model,
        intervention=spec_so6,
        target_pairs=list(zip(pos, neg)),
        canaries=neg[:2],
        rank_k=6,
        layer_fraction=1.0,
    )
    cal_so6 = conn_so6.calibrate()
    assert cal_so6["rank_k"] == 6 and cal_so6["gates"]["ortho_ok"] is True
    knob_so6 = conn_so6._build_knob()
    base_act = adapter.capture_activations([probe], [0])[0]
    with knob_so6.attach(adapter, dose_s=0.35):
        rot_act = adapter.capture_activations([probe], [0])[0]
    n_b = torch.linalg.norm(base_act.to(torch.float64), dim=-1)
    n_r = torch.linalg.norm(rot_act.to(torch.float64), dim=-1)
    assert float(torch.max(torch.abs(n_r - n_b) / n_b.clamp(min=1e-12)).item()) < 1e-5

    # 2. Householder Reflection: exact O(k) L2 norm preservation + involutive H(H(x)) == x at s=1.0
    u_vec = torch.randn(d_model, generator=gen, dtype=torch.float32)
    h_knob = starbody.HouseholderReflectionKnob({0: u_vec}, normalize_by_layers=False)
    with h_knob.attach(adapter, dose_s=1.0):
        h1_out = adapter.capture_activations([probe], [0])[0]
        # Apply second Householder flip inside hook on original state norm check
    h_norm_b = torch.linalg.norm(adapter.capture_activations([probe], [0])[0].to(torch.float64), dim=-1)
    h_norm_1 = torch.linalg.norm(h1_out.to(torch.float64), dim=-1)
    assert float(torch.max(torch.abs(h_norm_1 - h_norm_b) / h_norm_b.clamp(min=1e-12)).item()) < 1e-5
    # Verify algebraic involutive property directly on layer output hook
    single_blk = _RichBlock(d_model).eval()
    class _DirectLayer(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.config = type("_Cfg", (), {"hidden_size": d})()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([nn.Identity()])
            self.head = nn.Identity()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(self.model.layers[0](x))

    id_lm = _DirectLayer(d_model).eval()
    id_adp = starbody.HuggingFaceAdapter(id_lm)
    hk = starbody.HouseholderReflectionKnob({0: u_vec}, normalize_by_layers=False)
    with hk.attach(id_adp, dose_s=1.0):
        flipped = id_lm(probe)
        assert float(torch.linalg.norm(flipped - probe).item()) > 1e-2
        flipped_twice = id_lm(flipped)
    assert torch.allclose(flipped_twice, probe, atol=1e-5)

    # 3. Closed-form LEACE concept erasure collapses > 99.9% of positive-vs-negative mean diff at s=1.0
    pos_acts = id_adp.capture_activations(pos, [0])
    neg_acts = id_adp.capture_activations(neg, [0])
    u_id, a_id = id_adp.extract_tangent_basis(pos, neg, layer_indices=[0], rank_k=2)
    spec_leace = starbody.ControllerSpec(operator="leace_erase", normalize_by_layers=False)
    aux_leace = starbody.controllers.fit_controller_aux_tensors(pos_acts, neg_acts, u_id, a_id, spec_leace)
    eknob = starbody.ConceptErasureKnob(u_id, a_id, aux_leace)

    diff_before = float(torch.linalg.norm(torch.cat(pos, 0)[:, -1, :].mean(0) - torch.cat(neg, 0)[:, -1, :].mean(0)).item())
    with eknob.attach(id_adp, dose_s=1.0):
        p_erased = torch.cat([id_lm(x)[:, -1, :] for x in pos], dim=0).mean(dim=0)
        n_erased = torch.cat([id_lm(x)[:, -1, :] for x in neg], dim=0).mean(dim=0)
    diff_after = float(torch.linalg.norm(p_erased - n_erased).item())
    assert diff_after < 1e-3 * diff_before

    # 4. Affine LoReFT & Spherical Slerp (exact L2 preservation + moves toward positive prototype)
    spec_aff = starbody.ControllerSpec(operator="affine_loreft", normalize_by_layers=False)
    aux_aff = starbody.controllers.fit_controller_aux_tensors(pos_acts, neg_acts, u_id, a_id, spec_aff)
    aknob = starbody.AffineSteerKnob(u_id, a_id, aux_aff)
    with aknob.attach(id_adp, dose_s=0.5):
        aff_out = id_lm(probe)
    assert float(torch.linalg.norm(aff_out - probe).item()) > 1e-2

    spec_sl = starbody.ControllerSpec(operator="slerp", normalize_by_layers=False)
    aux_sl = starbody.controllers.fit_controller_aux_tensors(pos_acts, neg_acts, u_id, a_id, spec_sl)
    sknob = starbody.SphericalSlerpKnob(u_id, a_id, aux_sl, normalize_by_layers=False)
    with sknob.attach(id_adp, dose_s=0.6):
        sl_out = id_lm(probe)
    sl_nb = torch.linalg.norm(probe.to(torch.float64), dim=-1)
    sl_na = torch.linalg.norm(sl_out.to(torch.float64), dim=-1)
    assert float(torch.max(torch.abs(sl_na - sl_nb) / sl_nb.clamp(min=1e-12)).item()) < 1e-5
    proto = aux_sl["layer_0.slerp_proto"]
    cos_before = float(torch.nn.functional.cosine_similarity(probe[:, -1, :], proto.unsqueeze(0)).mean().item())
    cos_after = float(torch.nn.functional.cosine_similarity(sl_out[:, -1, :], proto.unsqueeze(0)).mean().item())
    assert cos_after > cos_before


def test_cast_gate_homeostatic_pid_subblock_targets_and_custom_registry(tmp_path: Path) -> None:
    enforce_precision_and_seed(20261117)
    d_model = 24
    model = _Sprint5ToyLM(d_model=d_model, n_layers=2).eval()
    gen = torch.Generator().manual_seed(702)

    # Trigger distribution aligned with +v0 vs orthogonal benign distribution
    v0 = torch.zeros(d_model, dtype=torch.float32)
    v0[0] = 1.0
    pos = [torch.randn(1, 4, d_model, generator=gen) * 0.05 + 2.0 * v0.view(1, 1, -1) for _ in range(4)]
    neg = [torch.randn(1, 4, d_model, generator=gen) * 0.05 - 2.0 * v0.view(1, 1, -1) for _ in range(4)]

    # 1. CASTGate selectivity + full .starbody round-trip into apply_cartridge & StarbodyServingRuntime
    cast_spec = starbody.ControllerSpec(
        operator="geodesic_so_k",
        cast_gate=starbody.CASTGate(threshold=0.35, sharpness=25.0),
        phase_schedule=starbody.PhaseSchedule(prefill_scale=1.0, decode_scale=0.8, think_scale=1.5, answer_scale=0.5),
        hook_target="mlp_down",
        layer_schedule="linear_ramp",
    )
    conn = starbody.connect(
        model,
        intervention=cast_spec,
        target_pairs=list(zip(pos, neg)),
        canaries=neg[:2],
        layer_fraction=1.0,
        model_name="CastToyLM",
    )
    cal = conn.calibrate()
    assert cal["gates"]["ortho_ok"] is True
    cart_p = tmp_path / "cast_mlp.starbody"
    conn.compile(cart_p)

    # Verify hook fires on `mlp.down_proj` & CAST discriminates triggered vs anti-triggered/benign
    trigger_in = pos[0]
    benign_in = neg[0]
    with torch.no_grad():
        base_trig = model(trigger_in)
        base_ben = model(benign_in)

    handle = starbody.apply_cartridge(model, cart_p, dose_s=0.40, guard=False)
    try:
        assert len(model.model.layers[0].mlp.down_proj._forward_hooks) == 1
        assert len(model.model.layers[0]._forward_hooks) == 0
        with torch.no_grad():
            s_trig = model(trigger_in)
            s_ben = model(benign_in)
            handle.controller.current_phase = "answer"
            _ = model(trigger_in)
    finally:
        model.starbody_detach()
    assert len(model.model.layers[0].mlp.down_proj._forward_hooks) == 0

    delta_trig = float(torch.linalg.norm(s_trig - base_trig).item())
    delta_ben = float(torch.linalg.norm(s_ben - base_ben).item())
    assert delta_trig > 5.0 * max(delta_ben, 1e-6)

    # Mount CAST cartridge in StarbodyServingRuntime
    rt = starbody.StarbodyServingRuntime(model, model_name="CastToyLM")
    rt.load_cartridge("cast", cart_p)
    rt_out = rt.generate_single("cast test", steering={"cartridge": "cast", "dose_s": 0.25, "guard": True})
    assert "starbody[cast" in rt_out["text"]

    # 2. Homeostatic PID closed-loop controller
    pid_spec = starbody.ControllerSpec(
        operator="geodesic_so_k",
        pid_gate=starbody.HomeostaticPIDGate(target_setpoint=0.40, kp=0.9, ki=0.2, kd=0.05, max_dose=0.35),
    )
    conn_pid = starbody.connect(model, intervention=pid_spec, target_pairs=list(zip(pos, neg)), canaries=neg[:2], layer_fraction=1.0)
    knob_pid = conn_pid._build_knob()
    with knob_pid.attach(conn_pid.adapter, dose_s=0.0) as ctrl_pid:
        _ = conn_pid.adapter.forward_item(benign_in)
        _ = conn_pid.adapter.forward_item(benign_in)
        assert "pid_layer_0" in ctrl_pid.gate_telemetry
        assert abs(ctrl_pid.gate_telemetry["pid_layer_0"]["dose"]) <= 0.35

    # 3. User-registered `@starbody.register_controller` plugin
    @starbody.register_controller("unit_scale_test_v37")
    def _custom_op(x_slice: torch.Tensor, u_mat: torch.Tensor, s_eff: Any, ctx: Dict[str, Any]) -> torch.Tensor:
        s_val = float(s_eff) if not isinstance(s_eff, torch.Tensor) else 0.1
        proj = (x_slice @ u_mat) @ u_mat.T
        return x_slice + 0.05 * s_val * proj

    assert "unit_scale_test_v37" in starbody.list_registered_controllers()
    conn_c = starbody.connect(model, intervention="unit_scale_test_v37", target_pairs=list(zip(pos, neg)), canaries=neg[:2], layer_fraction=1.0)
    c_knob = conn_c._build_knob()
    with c_knob.attach(conn_c.adapter, dose_s=0.5):
        with torch.no_grad():
            custom_out = model(trigger_in)
    assert float(torch.linalg.norm(custom_out - base_trig).item()) > 1e-4


def test_endogenous_assimilation_weight_fold_lora_export_and_self_distill(tmp_path: Path) -> None:
    enforce_precision_and_seed(20261117)
    d_model = 24
    model = _Sprint5ToyLM(d_model=d_model, n_layers=2).eval()
    gen = torch.Generator().manual_seed(703)
    pairs = [
        (torch.randn(1, 5, d_model, generator=gen) + 0.8, torch.randn(1, 5, d_model, generator=gen) - 0.8)
        for _ in range(4)
    ]
    canaries = [torch.randn(1, 5, d_model, generator=gen) for _ in range(3)]
    probe = torch.randn(1, 5, d_model, generator=gen)

    conn = starbody.connect(model, target_pairs=pairs, canaries=canaries, layer_fraction=1.0, model_name="AssimToy")
    cart_p = tmp_path / "assim.starbody"
    conn.compile(cart_p)

    # 1. weight_fold (non-destructive inplace=False + zero hooks) & null_space_canaries comparison
    fold_dir = tmp_path / "fold_out"
    orig_w0 = model.model.layers[0].mlp.down_proj.weight.detach().clone()
    rep_plain = starbody.assimilate(model, cart_p, mode="weight_fold", dose_s=0.25, output_dir=fold_dir)
    rep_null = starbody.assimilate(
        model,
        cart_p,
        mode="weight_fold",
        dose_s=0.25,
        null_space_canaries=canaries,
        null_space_rank=4,
    )
    assert rep_plain.model is not None and rep_null.model is not None
    # Original model untouched when inplace=False
    assert torch.equal(model.model.layers[0].mlp.down_proj.weight, orig_w0)
    # Folded weights changed cleanly with zero hooks attached
    assert not torch.equal(rep_plain.model.model.layers[0].mlp.down_proj.weight, orig_w0)
    assert len(rep_plain.model.model.layers[0]._forward_hooks) == 0
    assert (fold_dir / "assimilation_receipt.json").exists()
    with torch.no_grad():
        out_orig_c = model(canaries[0])
        out_plain_c = rep_plain.model(canaries[0])
        out_null_c = rep_null.model(canaries[0])
    drift_plain = float(torch.linalg.norm((out_plain_c - out_orig_c).to(torch.float64)).item())
    drift_null = float(torch.linalg.norm((out_null_c - out_orig_c).to(torch.float64)).item())
    assert drift_null <= drift_plain + 1e-6

    # 2. lora_export produces valid PEFT adapter_model.safetensors matching weight_fold delta identically
    lora_dir = tmp_path / "lora_out"
    rep_lora = starbody.assimilate(model, cart_p, mode="lora_export", dose_s=0.25, output_dir=lora_dir)
    assert (lora_dir / "adapter_model.safetensors").exists()
    assert (lora_dir / "adapter_config.json").exists()
    cfg = json.loads((lora_dir / "adapter_config.json").read_text(encoding="utf-8"))
    assert cfg["peft_type"] == "LORA" and "down_proj" in cfg["target_modules"]

    sd = safetensors_load_file(str(lora_dir / "adapter_model.safetensors"))
    la = sd["base_model.model.model.layers.0.mlp.down_proj.lora_A.weight"]
    lb = sd["base_model.model.model.layers.0.mlp.down_proj.lora_B.weight"]
    folded_delta = rep_plain.model.model.layers[0].mlp.down_proj.weight - orig_w0
    assert torch.allclose(orig_w0 + (lb @ la), orig_w0 + folded_delta, atol=1e-5)

    # 3. self_distill on CASTGate cartridge decreases loss cleanly & writes ledger receipt
    cast_conn = starbody.connect(
        model,
        intervention=starbody.ControllerSpec(operator="geodesic_so_k", cast_gate=starbody.CASTGate(threshold=0.1)),
        target_pairs=pairs,
        canaries=canaries,
        layer_fraction=1.0,
    )
    cast_cart = tmp_path / "cast_distill.starbody"
    cast_conn.compile(cast_cart)

    ledger_p = tmp_path / "ledger.json"
    distill_dir = tmp_path / "distill_out"
    rep_sd = starbody.assimilate(
        model,
        cast_cart,
        mode="self_distill",
        dose_s=0.25,
        distill_prompts=[probe, canaries[0]],
        steps=10,
        lr=1e-2,
        output_dir=distill_dir,
        ledger_path=ledger_p,
    )
    assert rep_sd.metrics["distill_loss_final"] < rep_sd.metrics["distill_loss_initial"]
    assert len(rep_sd.model.model.layers[0]._forward_hooks) == 0
    assert (distill_dir / "adapter_model.safetensors").exists()
    assert rep_sd.ledger_head_sha256 is not None and len(rep_sd.ledger_head_sha256) == 64
    vault = DriveExperimentVault(local_fallback_dir=str(tmp_path))
    vault.ledger_path = ledger_p
    assert vault.verify_ledger_chain() is True

    # 4. Unmerged self_distill preserves base weights while measuring live adapter e_perp_post > 0
    unmerged_pre_w0 = model.model.layers[0].mlp.down_proj.weight.detach().clone()
    rep_sd_unmerged = starbody.assimilate(
        model,
        cast_cart,
        mode="self_distill",
        dose_s=0.25,
        distill_prompts=[probe, canaries[0]],
        steps=4,
        lr=1e-2,
        merge_weights=False,
    )
    assert torch.equal(model.model.layers[0].mlp.down_proj.weight, unmerged_pre_w0)
    assert rep_sd_unmerged.metrics["e_perp_eval_mode"] == "unmerged_adapter_hook"
    assert rep_sd_unmerged.metrics["e_perp_post"] > 0.0
    assert len(model.model.layers[0].mlp.down_proj._forward_hooks) == 0


def test_cli_assimilate_and_studio_v37_endpoints_and_html_sync(tmp_path: Path) -> None:
    enforce_precision_and_seed(20261117)
    model = starbody_cli._build_cli_sandbox_model()
    conn = starbody.connect(model, layer_fraction=1.0, model_name="CliAssim")
    cart_p = tmp_path / "cli_cart.starbody"
    conn.compile(cart_p)

    cli_dir = tmp_path / "cli_lora"
    rc = starbody_cli.main([
        "assimilate",
        "--model", "sandbox",
        "--cartridge", str(cart_p),
        "--mode", "lora_export",
        "--output-dir", str(cli_dir),
        "--dose", "0.10",
    ])
    assert rc == 0
    assert (cli_dir / "adapter_model.safetensors").exists()
    assert (cli_dir / "assimilation_receipt.json").exists()

    if srv is None or TestClient is None:
        return

    with TestClient(srv.app) as client:
        cat = client.get("/api/controllers/catalog")
        assert cat.status_code == 200
        cat_j = cat.json()
        assert "householder" in cat_j["builtin_operators"]
        assert "cast_so_k" in cat_j["shorthands"]
        assert "CASTGate" in cat_j["gates"]

        # Ensure sandbox connection is initialized & run Studio assimilate endpoint
        _ = client.post("/api/worker/command", json={"command": "COMPILE_CARTRIDGE", "params": {"output_path": str(tmp_path / "st.starbody")}})
        assim_r = client.post(
            "/api/cartridge/assimilate",
            json={
                "mode": "lora_export",
                "output_dir": str(tmp_path / "st_lora"),
                "cartridge_path": str(tmp_path / "st.starbody"),
                "ledger_path": str(tmp_path / "studio_assimilate_ledger.json"),
            },
        )
        assert assim_r.status_code == 200, assim_r.text
        aj = assim_r.json()
        assert aj["status"] == "assimilated" and aj["mode"] == "lora_export"
        assert (tmp_path / "st_lora" / "adapter_model.safetensors").exists()

        html_resp = client.get("/")
        assert html_resp.status_code == 200
        html_txt = html_resp.text
        assert "https://" not in html_txt
        assert "assimilateBtn" in html_txt
        assert "cast_so_k" in html_txt
        assert "leace_erase" in html_txt

    root_dir = Path(__file__).resolve().parent.parent
    h1 = root_dir / "starbody_studio_v3.html"
    h2 = root_dir / "starbody_studio" / "starbody_studio_v3.html"
    if h1.exists() and h2.exists():
        assert h1.read_bytes() == h2.read_bytes()


def test_real_smollm2_rtx3050_lora_export_and_weight_fold(tmp_path: Path) -> None:
    hf_cache = starbody.resolve_hf_hub_cache_dir() / "models--HuggingFaceTB--SmolLM2-135M"
    if not hf_cache.exists():
        pytest.skip("HuggingFaceTB/SmolLM2-135M not cached locally")

    dev = starbody.select_default_device()
    dt_mode = "bfloat16" if (dev.type == "cuda" and hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported()) else "float32"

    conn: Any = None
    rep_fold: Any = None
    try:
        conn = starbody.connect(
            "HuggingFaceTB/SmolLM2-135M",
            model_dtype=dt_mode,
            device=dev,
            local_files_only=True,
        )
        conn.calibrate()
        conn.sweep_ladder([0.0, 0.05, 0.10])
        cart_p = tmp_path / "smol_v37.starbody"
        conn.compile(cart_p)

        lora_dir = tmp_path / "smol_lora"
        rep_lora = conn.assimilate(mode="lora_export", dose_s=0.10, output_dir=lora_dir)
        assert "self_attn.o_proj" in rep_lora.target_modules
        assert "mlp.down_proj" in rep_lora.target_modules
        sd = safetensors_load_file(str(lora_dir / "adapter_model.safetensors"))
        sample_b = next(v for k, v in sd.items() if k.endswith(".lora_B.weight"))
        assert sample_b.shape == (576, 4)

        rep_fold = conn.assimilate(mode="weight_fold", dose_s=0.10, inplace=False)
        assert rep_fold.model is not None
        enc = conn.adapter._encode_string_prompt("2 + 2 equals")
        with torch.no_grad():
            out_fold = rep_fold.model(**enc)
        assert out_fold.logits.shape[-1] > 1000
        for layer in starbody.HuggingFaceAdapter(rep_fold.model).get_layers():
            assert len(layer._forward_hooks) == 0
    finally:
        rep_fold = None
        conn = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def test_extract_linear_weight_f64_and_work_device_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types
    from starbody.assimilate import _extract_linear_weight_f64, _select_weight_work_device

    # 1. Standard nn.Linear extraction -> exact float64 dense weights
    lin = nn.Linear(4, 3, bias=False).to(dtype=torch.float32)
    w_f64 = _extract_linear_weight_f64(lin, torch.device("cpu"))
    assert w_f64.dtype == torch.float64 and w_f64.shape == (3, 4)
    assert torch.allclose(w_f64, lin.weight.detach().to(torch.float64))

    # 2. Simulated 4-bit bitsandbytes quant_state extraction path
    expected_deq = torch.arange(12, dtype=torch.float16).reshape(3, 4) * 0.25
    fake_bnb = types.ModuleType("bitsandbytes")
    fake_bnb_f = types.ModuleType("bitsandbytes.functional")
    fake_bnb_f.dequantize_4bit = lambda data, qstate: expected_deq  # type: ignore[attr-defined]
    fake_bnb.functional = fake_bnb_f  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "bitsandbytes", fake_bnb)
    monkeypatch.setitem(sys.modules, "bitsandbytes.functional", fake_bnb_f)

    class _QuantLin(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = types.SimpleNamespace(
                data=torch.zeros((6, 1), dtype=torch.uint8),
                quant_state={"absmax": torch.ones(1)},
                device=torch.device("cpu"),
                is_floating_point=lambda: False,
            )

    w_q = _extract_linear_weight_f64(_QuantLin(), torch.device("cpu"))
    assert w_q.dtype == torch.float64
    assert torch.allclose(w_q, expected_deq.to(torch.float64))

    # 3. _select_weight_work_device routes quantized layers to CPU & respects default device otherwise
    assert _select_weight_work_device(lin, torch.device("cpu"), is_quant=True) == torch.device("cpu")
    assert _select_weight_work_device(lin, torch.device("cpu"), is_quant=False) == torch.device("cpu")
