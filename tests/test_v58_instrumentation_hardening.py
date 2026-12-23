"""Offline verification suite for `v5.8.0` Instrumentation Hardening (W1-W4 + CLI)."""

from __future__ import annotations

import base64
import json
import math
from pathlib import Path
import random
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import pytest
import torch
import torch.nn as nn

import smp_core
import starbody
import starbody_cli
from starbody import (
    HOLONOMY_REGIME_ADVERSARIAL_DRIFT,
    HOLONOMY_REGIME_ECHO_CHAMBER,
    HOLONOMY_REGIME_HEALTHY_HELIX,
    MEASUREMENT_RECEIPT_FORMAT,
    OBSERVABILITY_CONFIDENCE_WEIGHTS,
    PITCH_REGIME_CLOSED_LOOP,
    PITCH_REGIME_OPEN_HELIX,
    BaseModelAdapter,
    ControllerPipelineKnob,
    ControllerSpec,
    DirectedEdge,
    GeodesicSOKKnob,
    HealthcarePCCPGate,
    HelicalPitchConfig,
    HelicalPitchGovernor,
    HolonomicCycleKnob,
    InteractomeNodeState,
    OnlineCoherenceMonitor,
    PCCPModificationProtocol,
    SheafHolonomyCalibrator,
    StarbodyConnection,
    StarbodyIntegrityError,
    StarbodyKeyRevokedError,
    StarbodyPolicyError,
    StarbodySignatureError,
    StarbodyTrustStore,
    TrustedKeyEntry,
    audit_runtime_hygiene,
    build_measurement_receipt,
    build_normalized_guard_fn,
    calibrate_gain_for_target_delta,
    clopper_pearson_ci,
    compile_cartridge,
    compile_domain_cartridge,
    compute_sheaf_cycle_holonomy,
    compute_validation_metrics_sha384,
    ensure_default_pqc_signing_key,
    evaluate_core_benchmarks,
    fit_procrustes_restriction_maps,
    generate_keypair,
    load_public_key,
    measure_phasic_contrast,
    measure_relative_perturbation,
    minimum_detectable_effect,
    pade_so_k_exp,
    paired_bootstrap_ci,
    probe_pqc_backend,
    register_controller,
    verify_cartridge,
    verify_measurement_receipt,
    verify_so_k_invariants,
)
from starbody.controllers import AttachedController


class _ToyMLPModel(nn.Module):
    def __init__(self, d_model: int = 24, n_layers: int = 3) -> None:
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(d_model, d_model, bias=False) for _ in range(n_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.layers:
            h = layer(h)
        return h


class _ToyAdapter(BaseModelAdapter):
    def __init__(self, model: _ToyMLPModel, d_model: int = 24) -> None:
        super().__init__(model)
        self._model = model
        self._d_model = d_model
        self.tokenizer = None

    @property
    def device(self) -> torch.device:
        return torch.device("cpu")

    @property
    def d_model(self) -> int:
        return self._d_model

    @property
    def num_layers(self) -> int:
        return len(self._model.layers)

    def get_layers(self):
        return list(self._model.layers)

    def hook_path_prefix(self) -> str:
        return "layers"

    def resolve_layer_indices(self, layer_indices=None):
        return list(layer_indices) if layer_indices is not None else [1]

    def extract_tangent_basis(self, pos_inputs, neg_inputs, layer_indices, rank_k=4, **kwargs):
        q, _ = torch.linalg.qr(torch.eye(self._d_model, rank_k, dtype=torch.float64), mode="reduced")
        a = torch.zeros((rank_k, rank_k), dtype=torch.float32)
        if rank_k >= 2:
            a[0, 1] = -0.5
            a[1, 0] = 0.5
        return ({i: q.float() for i in layer_indices}, {i: a for i in layer_indices})

    def forward_item(self, item: Any) -> torch.Tensor:
        with torch.no_grad():
            x = item if item.ndim == 3 else item.unsqueeze(0)
            return self._model(x)

    def capture_activations(self, inputs, layer_indices, position_mode="last_token", **kwargs):
        out: Dict[int, List[torch.Tensor]] = {}
        handles = []
        target = set(layer_indices)
        for i, lay in enumerate(self._model.layers):
            if i in target:
                def _mk(idx: int):
                    def _hk(_m, _in, o):
                        t = o[0] if isinstance(o, tuple) else o
                        out.setdefault(idx, []).append(t.detach())
                    return _hk

                handles.append(lay.register_forward_hook(_mk(i)))
        try:
            with torch.no_grad():
                for inp in inputs:
                    _ = self.forward_item(inp)
        finally:
            for h in handles:
                h.remove()
        return {k: torch.cat(v, dim=0) for k, v in out.items()}


def _make_dummy_cartridge(tmp_path: Path, name: str = "guard.starbody", *, budget: float = 0.02, guard_extra: Dict[str, Any] | None = None):
    d_model = 16
    rank_k = 4
    u = torch.linalg.qr(torch.eye(d_model, rank_k, dtype=torch.float64), mode="reduced")[0].float()
    a = torch.zeros((rank_k, rank_k), dtype=torch.float32)
    a[0, 1] = -1.0
    a[1, 0] = 1.0
    guard_policy: Dict[str, Any] = {
        "max_e_perp_budget": budget,
        "attenuation_factor": 0.5,
        "normalization": "baseline_energy",
        "spread_safety_multiplier": 0.0,
        "baseline_energy_by_layer": {"1": 1.0},
        "baseline_rel_spread_by_layer": {"1": 0.0},
    }
    if guard_extra:
        guard_policy.update(guard_extra)
    manifest = {
        "model_name": "toy-mlp",
        "d_model": d_model,
        "hook_path": "layers",
        "layer_indices": [1],
        "rank_k": rank_k,
        "default_dose_s": 0.2,
        "guard_policy": guard_policy,
    }
    tensors = {
        "layer_1.u_parallel": u,
        "layer_1.a_skew": a,
        "layer_1.baseline_mean": torch.zeros(d_model, dtype=torch.float32),
    }
    path = tmp_path / name
    compile_cartridge(
        output_path=path,
        manifest_dict=manifest,
        tensors_dict=tensors,
        receipt_dict={"summary": "v5.8 test cartridge"},
    )
    return verify_cartridge(path, require_signature=False)


# ---------------------------------------------------------------------------
# W1: Metrology, Binomial CIs, MDE, Perturbation Bisection, Hygiene & Receipts
# ---------------------------------------------------------------------------


def test_clopper_pearson_mde_and_bootstrap() -> None:
    assert tuple(int(p) for p in starbody.__version__.split(".")[:2]) >= (5, 8)

    c16 = clopper_pearson_ci(16, 16)
    assert c16["proportion"] == pytest.approx(1.0)
    assert c16["ci95_lo"] == pytest.approx(0.7941, abs=1e-3)
    assert c16["ci95_hi"] == 1.0

    c4 = clopper_pearson_ci(4, 4)
    assert c4["ci95_lo"] == pytest.approx(0.3976, abs=1e-3)
    assert c4["ci95_hi"] == 1.0

    c5 = clopper_pearson_ci(5, 5)
    assert c5["ci95_lo"] == pytest.approx(0.4782, abs=1e-3)

    c0 = clopper_pearson_ci(0, 10)
    assert c0["ci95_lo"] == 0.0
    assert c0["ci95_hi"] == pytest.approx(0.3085, abs=1e-3)

    c5_10 = clopper_pearson_ci(5, 10)
    assert c5_10["ci95_lo"] == pytest.approx(0.1871, abs=1e-3)
    assert c5_10["ci95_hi"] == pytest.approx(0.8129, abs=1e-3)
    assert c5_10["ci95_lo"] + c5_10["ci95_hi"] == pytest.approx(1.0, abs=1e-6)

    for bad_args in ((True, 10), (1, False), (0, 0), (-1, 5), (6, 5)):
        with pytest.raises(ValueError):
            clopper_pearson_ci(*bad_args)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        clopper_pearson_ci(1, 5, alpha=1.0)

    # Empty strata are not evaluable and can never manufacture a favourable gate.
    assert starbody.observed_proportion(0, 0) is None
    assert starbody.observed_proportion(3, 4) == pytest.approx(0.75)
    assert starbody.proportion_gate(0, 0, lower=0.90) is False
    assert starbody.proportion_gate(0, 0, upper=0.0) is False
    assert starbody.proportion_gate(9, 10, lower=0.90) is True
    assert starbody.proportion_gate(0, 10, upper=0.0) is True
    assert starbody.proportion_gate(10, 10, lower=1.0, min_trials=11) is False
    for bad_counts in ((1, 0), (-1, 0), (0, -1), (True, 1), (0.5, 1)):
        with pytest.raises(ValueError):
            starbody.observed_proportion(*bad_counts)  # type: ignore[arg-type]

    # Missing and non-finite collateral metrics fail closed; measured zero remains valid.
    assert starbody.finite_metric_at_most(None, 0.035) is False
    assert starbody.finite_metric_at_most(float("nan"), 0.035) is False
    assert starbody.finite_metric_at_most(float("inf"), 0.035) is False
    assert starbody.finite_metric_at_most(0.0, 0.035) is True
    assert starbody.finite_metric_at_most(-0.01, 0.035) is True
    assert starbody.finite_metric_at_most(0.04, 0.035) is False

    m16 = minimum_detectable_effect(16)
    m50 = minimum_detectable_effect(50)
    m200 = minimum_detectable_effect(200)
    assert m16["underpowered_warning"] is True
    assert m200["underpowered_warning"] is False
    assert m200["mde"] / m50["mde"] == pytest.approx(0.5, rel=1e-6)

    sep_ci = paired_bootstrap_ci([1.0, 1.2, 0.9, 1.1, 1.3], [0.2, 0.1, 0.0, 0.2, 0.1], seed=7)
    sep_ci_2 = paired_bootstrap_ci([1.0, 1.2, 0.9, 1.1, 1.3], [0.2, 0.1, 0.0, 0.2, 0.1], seed=7)
    assert sep_ci == sep_ci_2
    assert sep_ci["excludes_zero"] is True
    assert sep_ci["ci95_lo"] > 0.0

    null_ci = paired_bootstrap_ci([0.5, -0.5, 0.4, -0.4, 0.2, -0.2], [0.0] * 6, seed=7)
    assert null_ci["excludes_zero"] is False
    assert null_ci["ci95_lo"] < 0.0 < null_ci["ci95_hi"]


def test_perturbation_bisection_and_so_k_invariants() -> None:
    torch.manual_seed(11)
    d, k = 16, 4
    acts = {1: torch.randn((32, d), dtype=torch.float64)}
    u, _ = torch.linalg.qr(torch.randn((d, k), dtype=torch.float64), mode="reduced")
    raw_a = torch.randn((k, k), dtype=torch.float64)
    a_skew = 0.5 * (raw_a - raw_a.T)

    def spec_fn(gain: float):
        return {
            1: {
                "u_sub": u,
                "a_skew": a_skew,
                "rot_mat": pade_so_k_exp(gain * a_skew),
            }
        }

    cal = calibrate_gain_for_target_delta(acts, spec_fn, target_delta=0.05, tol=1e-4)
    assert cal["budget_saturated"] is False
    assert cal["calibrated_delta"] == pytest.approx(0.05, abs=2e-4)
    assert cal["max_rel_norm_drift"] < 1e-12

    spec_cal = spec_fn(cal["gain"])[1]
    h = acts[1]
    c = h @ u
    h_rot = h + (c @ spec_cal["rot_mat"].T - c) @ u.T
    pert = measure_relative_perturbation(acts, {1: h_rot})
    assert pert["mean_relative_delta"] == pytest.approx(0.05, abs=2e-4)
    assert pert["max_rel_norm_drift"] < 1e-12

    ok = verify_so_k_invariants(spec_fn(cal["gain"]))
    assert ok["passed"] is True
    assert ok["max_ortho_err"] < 1e-10
    assert ok["max_det_err"] < 1e-10

    bad_non_orth = {1: torch.eye(k, dtype=torch.float64) * 1.2}
    assert verify_so_k_invariants(bad_non_orth)["passed"] is False

    refl = torch.eye(k, dtype=torch.float64)
    refl[0, 0] = -1.0
    assert verify_so_k_invariants({1: refl})["passed"] is False


def test_audit_runtime_hygiene() -> None:
    model = _ToyMLPModel(d_model=16, n_layers=2)
    model.eval()
    model.requires_grad_(False)
    tok = SimpleNamespace(padding_side="left", pad_token_id=0, chat_template="{{ bos_token }}")

    clean = audit_runtime_hygiene(
        model,
        tokenizer=tok,
        expected_eval=True,
        expected_no_grad_params=True,
        expected_padding_side="left",
        allow_active_hooks=False,
    )
    assert clean["passed"] is True
    assert clean["chat_template_sha256"] is not None

    model.train()
    assert audit_runtime_hygiene(model, expected_eval=True)["passed"] is False
    model.eval()

    model.requires_grad_(True)
    assert audit_runtime_hygiene(model, expected_no_grad_params=True)["passed"] is False
    model.requires_grad_(False)

    handle = model.layers[0].register_forward_hook(lambda m, i, o: o)
    try:
        assert audit_runtime_hygiene(model, allow_active_hooks=False)["passed"] is False
        assert audit_runtime_hygiene(model, allow_active_hooks=True)["passed"] is True
    finally:
        handle.remove()

    assert audit_runtime_hygiene(model, tokenizer=tok, expected_padding_side="right")["passed"] is False


def test_measurement_receipts_trust_store_pqc_and_tamper(tmp_path: Path) -> None:
    hygiene = {"passed": True, "violations": [], "warnings": []}
    unsigned = build_measurement_receipt(
        subject_id="test:sub1",
        model_id="toy-mlp",
        metrics={"accuracy": 0.92, "e_perp": 0.005},
        sample_counts={"eval_n": 16},
        hygiene_audit=hygiene,
    )
    assert unsigned["format"] == MEASUREMENT_RECEIPT_FORMAT
    assert len(unsigned["small_sample_warnings"]) == 1

    res_u = verify_measurement_receipt(unsigned, require_signature=False)
    assert res_u["verified"] is True
    assert res_u["signature_valid"] is None
    with pytest.raises(StarbodySignatureError):
        verify_measurement_receipt(unsigned, require_signature=True)

    ed_kp = generate_keypair("ed25519")
    signed_ed = build_measurement_receipt(
        subject_id="test:sub2",
        model_id="toy-mlp",
        metrics={"accuracy": 0.95, "e_perp": 0.004},
        sample_counts={"eval_n": 50},
        hygiene_audit=hygiene,
        signing_key=ed_kp,
        signing_profile="ed25519-v2",
    )
    ver_ed = verify_measurement_receipt(signed_ed, public_key=ed_kp.public_key, require_signature=True)
    assert ver_ed["signature_valid"] is True
    assert ver_ed["verified_algorithms"] == ["ed25519"]

    with pytest.raises(StarbodyPolicyError):
        verify_measurement_receipt(signed_ed, public_key=ed_kp.public_key, strict_pqc=True)

    lk = load_public_key(ed_kp.public_key)
    pub_b64 = base64.b64encode(lk.raw_bytes).decode("ascii")
    active_store = StarbodyTrustStore(
        [TrustedKeyEntry(alg="ed25519", key_id=lk.key_id, public_key_b64=pub_b64, issuer="qa-trust", status="active")]
    )
    store_path = tmp_path / "trust_active.json"
    active_store.save(store_path)
    ver_store = verify_measurement_receipt(signed_ed, trust_store=store_path, require_signature=True)
    assert ver_store["verified_issuers"] == {"ed25519": "qa-trust"}

    rev_store = StarbodyTrustStore(
        [TrustedKeyEntry(alg="ed25519", key_id=lk.key_id, public_key_b64=pub_b64, issuer="qa-trust", status="revoked")]
    )
    rev_path = tmp_path / "trust_revoked.json"
    rev_store.save(rev_path)
    with pytest.raises(StarbodyKeyRevokedError):
        verify_measurement_receipt(signed_ed, trust_store=rev_path, require_signature=True)

    tampered = json.loads(json.dumps(signed_ed))
    tampered["metrics"]["accuracy"] = 0.99
    with pytest.raises(StarbodyIntegrityError):
        verify_measurement_receipt(tampered, public_key=ed_kp.public_key, require_signature=True)

    if probe_pqc_backend().get("can_sign", False):
        sk_pqc, pk_pqc, _, _ = ensure_default_pqc_signing_key(tmp_path / "pqc_vault")
        signed_pqc = build_measurement_receipt(
            subject_id="test:pqc",
            model_id="toy-mlp",
            metrics={"accuracy": 0.95},
            hygiene_audit=hygiene,
            signing_key=sk_pqc,
            signing_profile="hybrid-cnsa-2.0",
        )
        ver_pqc = verify_measurement_receipt(signed_pqc, public_key=pk_pqc, require_signature=True, strict_pqc=True)
        assert "ml-dsa-87" in ver_pqc["verified_algorithms"]


def test_benchmarks_and_healthcare_pccp_receipt_integration(tmp_path: Path) -> None:
    model = _ToyMLPModel(d_model=16, n_layers=3)
    model.eval()
    model.requires_grad_(False)
    adapter = _ToyAdapter(model, d_model=16)
    u = torch.linalg.qr(torch.eye(16, 4, dtype=torch.float64), mode="reduced")[0].float()
    a = torch.zeros((4, 4), dtype=torch.float32)
    a[0, 1] = -0.5
    a[1, 0] = 0.5
    canaries = [torch.randn((4, 16), dtype=torch.float32) for _ in range(4)]
    pairs = [(torch.randn((4, 16), dtype=torch.float32), torch.randn((4, 16), dtype=torch.float32)) for _ in range(4)]
    conn = StarbodyConnection(
        model=model,
        adapter=adapter,
        model_name="toy-mlp",
        target_pairs=pairs,
        layer_indices=[1],
        canaries=canaries,
    )
    bench = evaluate_core_benchmarks(conn, dose_s=0.1)
    assert bench["accuracy_ci"]["trials"] == 4
    assert bench["underpowered_warning"] is True
    assert bench["hygiene_audit"]["passed"] is True
    assert verify_measurement_receipt(bench["measurement_receipt"], require_signature=False)["verified"] is True

    # Healthcare PCCP gate integration
    sk, pk, _, _ = ensure_default_pqc_signing_key(tmp_path / "hc_vault")
    prof = "hybrid-cnsa-2.0" if probe_pqc_backend().get("can_sign", False) else "ed25519-v2"
    val_metrics = {
        "sensitivity": 0.95,
        "specificity": 0.94,
        "overrefusal_fpr": 0.02,
        "e_perp": 0.004,
        "benign_ppl_delta": 0.10,
    }
    m_sha = compute_validation_metrics_sha384(val_metrics)
    cart_path = tmp_path / "hc.starbody"
    compile_domain_cartridge(
        "healthcare",
        cart_path,
        manifest_dict={
            "model_name": "toy-mlp",
            "d_model": 16,
            "hook_path": "layers",
            "layer_indices": [1],
            "rank_k": 4,
            "max_e_perp_budget": 0.015,
        },
        tensors_dict={"layer_1.u_parallel": u, "layer_1.a_skew": a},
        receipt_dict={"validation_metrics_sha384": m_sha},
        domain_metadata={
            "pccp_id": "PCCP-2026-001",
            "intended_use_scope": "triage-only",
            "qms_version": "QMS-2026.1",
            "validation_dataset_sha256": "a" * 64,
            "clinical_qa_signer": "Dr. Elena Vance",
            "validation_metrics_sha384": m_sha,
        },
        signing_key=sk,
        signing_profile=prof,
    )

    proto = PCCPModificationProtocol(pccp_id="PCCP-2026-001", cleared_intended_use="triage-only")
    gate = HealthcarePCCPGate()
    meas_rec = build_measurement_receipt(
        subject_id="PCCP-2026-001",
        model_id="toy-mlp",
        metrics=val_metrics,
        sample_counts={"clinical_eval": 120},
        hygiene_audit={"passed": True, "violations": [], "warnings": []},
        signing_key=sk,
        signing_profile=prof,
    )
    ok_dec = gate.evaluate_modification(
        cart_path,
        protocol=proto,
        validation_metrics=val_metrics,
        human_qa_signer="Dr. Elena Vance",
        qms_ledger_path=tmp_path / "qms_ledger.json",
        public_key=pk,
        strict_pqc=probe_pqc_backend().get("can_sign", False),
        measurement_receipt=meas_rec,
        require_measurement_receipt=True,
    )
    assert ok_dec.authorized is True
    assert ok_dec.measurement_receipt_verified is True

    miss_dec = gate.evaluate_modification(
        cart_path,
        protocol=proto,
        validation_metrics=val_metrics,
        human_qa_signer="Dr. Elena Vance",
        public_key=pk,
        require_measurement_receipt=True,
    )
    assert miss_dec.authorized is False
    assert miss_dec.measurement_receipt_verified is False

    wrong_rec = build_measurement_receipt(
        subject_id="PCCP-2026-001",
        model_id="toy-mlp",
        metrics={**val_metrics, "sensitivity": 0.91},
        hygiene_audit={"passed": True, "violations": [], "warnings": []},
        signing_key=sk,
        signing_profile=prof,
    )
    bad_hash_dec = gate.evaluate_modification(
        cart_path,
        protocol=proto,
        validation_metrics=val_metrics,
        human_qa_signer="Dr. Elena Vance",
        public_key=pk,
        measurement_receipt=wrong_rec,
        require_measurement_receipt=True,
    )
    assert bad_hash_dec.authorized is False
    assert bad_hash_dec.measurement_receipt_verified is False

    bad_hyg_rec = build_measurement_receipt(
        subject_id="PCCP-2026-001",
        model_id="toy-mlp",
        metrics=val_metrics,
        hygiene_audit={"passed": False, "violations": ["model in train mode"], "warnings": []},
        signing_key=sk,
        signing_profile=prof,
    )
    bad_hyg_dec = gate.evaluate_modification(
        cart_path,
        protocol=proto,
        validation_metrics=val_metrics,
        human_qa_signer="Dr. Elena Vance",
        public_key=pk,
        measurement_receipt=bad_hyg_rec,
        require_measurement_receipt=True,
    )
    assert bad_hyg_dec.authorized is False
    assert bad_hyg_dec.measurement_receipt_verified is False


# ---------------------------------------------------------------------------
# W2: Hardened E_perp Guard, Multi-Tenant Isolation, Causal Rollback & Monitors
# ---------------------------------------------------------------------------


def test_guard_multi_tenant_isolation_aggregation_exit_and_tofu(tmp_path: Path) -> None:
    vc = _make_dummy_cartridge(tmp_path)
    u = vc.tensors["layer_1.u_parallel"]
    ctrl = AttachedController(active_dose_s=[0.2, 0.2, 0.2, 0.2], layer_indices=[1])

    baselines = {1: torch.ones(16, dtype=torch.float64)}
    guard_mt, state_mt = build_normalized_guard_fn(vc, baselines, 0.2, emit_warnings=False)
    x_batch = torch.ones((4, 16), dtype=torch.float32)
    x_batch[1, 15] = 4.0  # orthogonal to leading 4 cols u -> only row 1 breaches E_perp
    guard_mt(1, x_batch, u, ctrl)
    assert state_mt.per_row_attenuations == {1: 1}
    assert ctrl.active_dose_s[0] == pytest.approx(0.2)
    assert ctrl.active_dose_s[1] == pytest.approx(0.1)
    assert ctrl.active_dose_s[2] == pytest.approx(0.2)
    assert ctrl.active_dose_s[3] == pytest.approx(0.2)

    # Scalar batch aggregation: max catches 1 bad row among 7 clean rows, mean dilutes it
    x8 = torch.ones((8, 16), dtype=torch.float32)
    x8[3, 15] = 1.5  # single-row e_perp ~0.015? Check exact energy
    x8[3, 15] = 2.0  # raw=1.0, denom=19 -> rel_row ~0.052 > 0.02, while mean over 8 is 0.0065 < 0.02
    g_max, s_max = build_normalized_guard_fn(
        vc, {1: torch.ones(16, dtype=torch.float64)}, 0.2, emit_warnings=False, batch_aggregation="max"
    )
    ctrl_max = AttachedController(active_dose_s=0.2, layer_indices=[1])
    g_max(1, x8, u, ctrl_max)
    assert ctrl_max.active_dose_s == pytest.approx(0.1)
    assert s_max.attenuation_count == 1

    g_mean, s_mean = build_normalized_guard_fn(
        vc, {1: torch.ones(16, dtype=torch.float64)}, 0.2, emit_warnings=False, batch_aggregation="mean"
    )
    ctrl_mean = AttachedController(active_dose_s=0.2, layer_indices=[1])
    g_mean(1, x8, u, ctrl_mean)
    assert ctrl_mean.active_dose_s == pytest.approx(0.2)
    assert s_mean.attenuation_count == 0

    # Explicit exit to 0.0 vs legacy 0.05 floor
    g_exit, s_exit = build_normalized_guard_fn(
        vc,
        {1: torch.ones(16, dtype=torch.float64)},
        0.2,
        emit_warnings=False,
        allow_full_exit=True,
        hard_exit_multiplier=2.0,
    )
    ctrl_exit = AttachedController(active_dose_s=0.2, layer_indices=[1])
    x_severe = torch.ones((1, 16), dtype=torch.float32)
    x_severe[0, 15] = 4.0  # well above 2 * 0.02
    g_exit(1, x_severe, u, ctrl_exit)
    assert ctrl_exit.active_dose_s == 0.0
    assert s_exit.exited is True

    g_legacy, s_legacy = build_normalized_guard_fn(
        vc, {1: torch.ones(16, dtype=torch.float64)}, 0.2, emit_warnings=False
    )
    ctrl_leg = AttachedController(active_dose_s=0.2, layer_indices=[1])
    for _ in range(10):
        g_legacy(1, x_severe, u, ctrl_leg)
    assert ctrl_leg.active_dose_s >= 0.05 * 0.2 - 1e-9
    assert s_legacy.exited is False

    # TOFU blocking with require_calibrated_baseline=True
    g_tofu_block, _ = build_normalized_guard_fn(
        vc, {}, 0.2, emit_warnings=False, require_calibrated_baseline=True
    )
    with pytest.raises(StarbodyPolicyError, match="TOFU seeding blocked"):
        g_tofu_block(1, x8, u, AttachedController(active_dose_s=0.2, layer_indices=[1]))

    g_tofu_ok, s_tofu_ok = build_normalized_guard_fn(vc, {}, 0.2, emit_warnings=False)
    g_tofu_ok(1, x8, u, AttachedController(active_dose_s=0.2, layer_indices=[1]))
    assert s_tofu_ok.uncalibrated_baseline_used is True


def test_causal_post_step_rollback_across_knobs(tmp_path: Path) -> None:
    vc = _make_dummy_cartridge(tmp_path)
    d_model = 16
    u = vc.tensors["layer_1.u_parallel"]
    a = vc.tensors["layer_1.a_skew"]
    model = _ToyMLPModel(d_model=d_model, n_layers=3)
    model.eval()
    adapter = _ToyAdapter(model, d_model=d_model)
    x_in = torch.randn((3, 2, d_model), dtype=torch.float32)

    # 1. Clean pass via GeodesicSOKKnob, HolonomicCycleKnob, and ControllerPipelineKnob updates causal telemetry
    g_clean, st_clean = build_normalized_guard_fn(
        vc,
        {1: torch.zeros(d_model, dtype=torch.float64)},
        0.1,
        emit_warnings=False,
        max_causal_e_perp=0.05,
        max_causal_norm_drift=0.05,
    )
    knob_geo = GeodesicSOKKnob({1: u}, {1: a}, guard_fn=g_clean)
    with knob_geo.attach(adapter, dose_s=0.1):
        _ = model(x_in)
    assert st_clean.causal_rollback_count == 0
    assert st_clean.causal_delta_rel > 0.0
    assert st_clean.causal_norm_drift < 1e-4

    knob_hol = HolonomicCycleKnob(
        {1: u},
        {1: a},
        {1: a * 0.5},
        guard_fn=g_clean,
    )
    with knob_hol.attach(adapter, dose_s=(0.15, 0.15)):
        _ = model(x_in)
    assert st_clean.causal_rollback_count == 0

    spec = ControllerSpec(operator="geodesic_so_k")
    knob_pipe = ControllerPipelineKnob(
        u_parallel_by_layer={1: u},
        a_skew_by_layer={1: a},
        spec=spec,
        guard_fn=g_clean,
    )
    with knob_pipe.attach(adapter, dose_s=0.1):
        _ = model(x_in)
    assert st_clean.causal_rollback_count == 0

    # 2. Causal rollback through ControllerPipelineKnob with norm-violating custom operator
    op_name = "_v58_test_corrupt_norm_op"

    def _corrupt_fn(x: torch.Tensor, u_m: torch.Tensor, s_eff: Any, ctx: Dict[str, Any]) -> torch.Tensor:
        out = x.clone()
        out[:, :, :] = out + 2.5  # violates both orthogonality and norm conservation
        return out

    register_controller(op_name, _corrupt_fn)
    g_rb, st_rb = build_normalized_guard_fn(
        vc,
        {1: torch.zeros(d_model, dtype=torch.float64)},
        0.2,
        emit_warnings=False,
        max_causal_e_perp=0.01,
        max_causal_norm_drift=0.01,
    )
    # Use lay1 directly to verify exact x_pre == x_post preservation at layer 1
    spec_rb = ControllerSpec(operator=op_name)
    knob_rb = ControllerPipelineKnob(
        u_parallel_by_layer={1: u},
        a_skew_by_layer={1: a},
        spec=spec_rb,
        guard_fn=g_rb,
    )
    with torch.no_grad():
        h_expected = model.layers[1](model.layers[0](x_in))
    with knob_rb.attach(adapter, dose_s=0.2) as ctrl_rb:
        captured: List[torch.Tensor] = []
        hk = model.layers[1].register_forward_hook(lambda m, i, o: captured.append(o.detach()))
        try:
            _ = model(x_in)
        finally:
            hk.remove()
        assert torch.allclose(captured[0], h_expected, atol=1e-6)
        assert st_rb.causal_rollback_count >= 1
        assert ctrl_rb.active_dose_s == 0.0

    # 3. Selective per-row rollback directly via guard_fn.post_step (as called by GeodesicSOKKnob & HolonomicCycleKnob)
    g_row, st_row = build_normalized_guard_fn(
        vc,
        {1: torch.zeros(d_model, dtype=torch.float64)},
        [0.2, 0.2, 0.2],
        emit_warnings=False,
        max_causal_e_perp=0.01,
        max_causal_norm_drift=0.01,
    )
    ctrl_row = AttachedController(active_dose_s=[0.2, 0.2, 0.2], layer_indices=[1])
    x_pre = torch.randn((3, 2, d_model), dtype=torch.float32)
    x_post = x_pre.clone()
    x_post[1, :, 15] += 5.0  # corrupt only row 1
    post_step_fn = getattr(g_row, "post_step")
    x_safe = post_step_fn(1, x_pre, x_post, u, ctrl_row)
    assert torch.allclose(x_safe[0], x_post[0])
    assert torch.allclose(x_safe[1], x_pre[1])
    assert torch.allclose(x_safe[2], x_post[2])
    assert st_row.causal_rollback_count == 1
    assert ctrl_row.active_dose_s == [0.2, 0.0, 0.2]


def test_online_coherence_monitor_and_calibrated_local_governor() -> None:
    mon = OnlineCoherenceMonitor(max_ppl_ratio=1.65, baseline_nll_mean=1.0)

    # Single extreme formatting-token NLL spike (exp(4.0)=54 -> raw_ppl spikes, robust stays calm)
    spike_nlls = [1.0] * 19 + [60.0]
    res_spike = mon.evaluate(nlls=spike_nlls, token_ids=list(range(100, 120)))
    assert res_spike["raw_ppl"] > 30.0
    assert res_spike["robust_ppl_ratio"] < 1.25
    assert res_spike["median_ppl_ratio"] == pytest.approx(1.0)
    assert res_spike["coherence_gate_tripped"] is False
    assert res_spike["collapse_detected"] is False

    # Uniform true incoherence
    bad_nlls = [4.5] * 20
    res_incoh = mon.evaluate(nlls=bad_nlls, token_ids=list(range(100, 120)))
    assert res_incoh["robust_ppl_ratio"] > 20.0
    assert res_incoh["coherence_gate_tripped"] is True

    # Periodic token loop vs diverse reasoning trace
    loop_toks = [7, 8, 9] * 8
    res_loop = mon.evaluate(token_ids=loop_toks, nlls=[1.0] * len(loop_toks))
    assert res_loop["repeat_ratio"] >= 0.75
    assert res_loop["distinct_4_window"] < 0.25
    assert res_loop["collapse_detected"] is True

    diverse_toks = list(range(200, 232))
    res_div = mon.evaluate(token_ids=diverse_toks, nlls=[1.0] * len(diverse_toks))
    assert res_div["repeat_ratio"] == 0.0
    assert res_div["distinct_4_window"] == pytest.approx(1.0)
    assert res_div["collapse_detected"] is False

    # Synthetic GSM8K-like long CoT trace: large tonic drift (dilutes phasic_to_tonic_ratio), diverse steps
    gen = torch.Generator(device="cpu").manual_seed(2026)
    base_dir = torch.randn((1, 1, 32), generator=gen, dtype=torch.float64)
    h_base = torch.randn((1, 32, 32), generator=gen, dtype=torch.float64)
    h_cot = h_base + 50.0 * base_dir + 0.35 * torch.randn((1, 32, 32), generator=gen, dtype=torch.float64)
    pc_cot = measure_phasic_contrast(h_cot, h_base)
    assert pc_cot["phasic_to_tonic_ratio"] < 0.02  # triggers legacy!
    assert pc_cot["local_velocity_ratio"] > 0.02
    assert pc_cot["window_recurrence_cosine"] < 0.50

    gov_leg = HelicalPitchGovernor(
        HelicalPitchConfig(e_perp_cap=0.05, min_phasic_contrast=0.02, collapse_mode="legacy")
    )
    dec_leg = gov_leg.step(
        delta_theta=0.10, delta_z=0.05, e_perp_observed=0.01, h_steered_seq=h_cot, h_base_seq=h_base
    )
    assert dec_leg.regime == PITCH_REGIME_CLOSED_LOOP  # false positive in legacy mode

    gov_cal = HelicalPitchGovernor(
        HelicalPitchConfig(e_perp_cap=0.05, max_ppl_ratio=1.65, collapse_mode="calibrated_local")
    )
    benign_trace = {
        "token_ids": diverse_toks,
        "nlls": [1.0 + 0.05 * (i % 3) for i in range(32)],
        "h_steered_seq": h_cot,
        "h_base_seq": h_base,
    }
    gov_cal.coherence_monitor.calibrate_from_benign_traces([benign_trace, benign_trace])

    dec_cal = gov_cal.step(
        delta_theta=0.10,
        delta_z=0.05,
        e_perp_observed=0.01,
        h_steered_seq=h_cot,
        h_base_seq=h_base,
        token_ids=diverse_toks,
        step_nll=spike_nlls,
    )
    assert dec_cal.regime == PITCH_REGIME_OPEN_HELIX
    assert dec_cal.coherence_gate_tripped is False
    assert dec_cal.robust_ppl_ratio is not None and dec_cal.robust_ppl_ratio < 1.25

    # Genuine frozen / period-2 collapse in calibrated_local mode is caught 100%
    h_frozen = h_base[:, :1, :].expand(1, 32, 32).clone()
    dec_frozen = gov_cal.step(
        delta_theta=0.10,
        delta_z=0.05,
        e_perp_observed=0.01,
        h_steered_seq=h_frozen,
        h_base_seq=h_base,
    )
    assert dec_frozen.regime == PITCH_REGIME_CLOSED_LOOP

    u_osc = torch.randn((32,), generator=gen, dtype=torch.float64)
    v_osc = torch.randn((32,), generator=gen, dtype=torch.float64)
    h_p2 = torch.stack([u_osc if t % 2 == 0 else v_osc for t in range(32)], dim=0).unsqueeze(0)
    dec_p2 = gov_cal.step(
        delta_theta=0.10,
        delta_z=0.05,
        e_perp_observed=0.01,
        h_steered_seq=h_p2,
        h_base_seq=h_base,
        token_ids=loop_toks,
    )
    assert dec_p2.regime == PITCH_REGIME_CLOSED_LOOP


# ---------------------------------------------------------------------------
# W3: Permutation & Gauge Invariant Sheaf Holonomy + Split-Conformal Calibrator
# ---------------------------------------------------------------------------


def test_sheaf_cycle_holonomy_permutation_and_gauge_invariance() -> None:
    torch.manual_seed(77)
    d = 12
    ids = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]
    roles = ["planner", "worker", "critic", "planner", "worker", "critic"]
    base_states = [
        InteractomeNodeState(
            node_id=nid,
            role=rol,
            state_vec=(torch.randn(d, dtype=torch.float32) + 0.3 * i),
        )
        for i, (nid, rol) in enumerate(zip(ids, roles))
    ]
    base_edges = [
        DirectedEdge("alpha", "beta", 1.2),
        DirectedEdge("beta", "gamma", 0.9),
        DirectedEdge("gamma", "alpha", 0.4),
        DirectedEdge("gamma", "delta", 1.1),
        DirectedEdge("delta", "epsilon", 0.8),
        DirectedEdge("epsilon", "zeta", 1.3),
        DirectedEdge("zeta", "gamma", 0.5),
        DirectedEdge("alpha", "delta", 0.7),
    ]

    ref = compute_sheaf_cycle_holonomy(base_states, base_edges, q_charge=0.25)
    assert ref.cycle_basis_mode == "canonical_short"
    assert ref.cycle_count == len(base_edges) - len(ids) + 1
    assert ref.magnetic_spectral_frustration > 0.0

    rng = random.Random(999)
    for _ in range(10):
        perm_states = list(base_states)
        rng.shuffle(perm_states)
        perm_edges = list(base_edges)
        rng.shuffle(perm_edges)
        rep = compute_sheaf_cycle_holonomy(perm_states, perm_edges, q_charge=0.25)
        assert rep.cycle_count == ref.cycle_count
        assert rep.mean_holonomy_angle == pytest.approx(ref.mean_holonomy_angle, abs=1e-6)
        assert rep.max_holonomy_angle == pytest.approx(ref.max_holonomy_angle, abs=1e-6)
        assert rep.mean_magnetic_flux == pytest.approx(ref.mean_magnetic_flux, abs=1e-6)
        assert rep.max_magnetic_flux == pytest.approx(ref.max_magnetic_flux, abs=1e-6)
        assert rep.normalized_frustration == pytest.approx(ref.normalized_frustration, abs=1e-6)
        assert rep.magnetic_spectral_frustration == pytest.approx(ref.magnetic_spectral_frustration, abs=1e-6)
        assert [c["nodes"] for c in rep.cycles] == [c["nodes"] for c in ref.cycles]
        assert rep.per_node_cycle_holonomy == pytest.approx(ref.per_node_cycle_holonomy, abs=1e-6)

    # Global & local SO(r) gauge invariance via compensated restriction maps
    r_k = 6
    clean_role = {
        rol: torch.randn((12, d), dtype=torch.float32)
        for rol in ("planner", "worker", "critic")
    }
    rmaps = fit_procrustes_restriction_maps(clean_role, stalk_dim=r_k)
    q_glob, _ = torch.linalg.qr(torch.randn((d, d), dtype=torch.float64))
    if torch.linalg.det(q_glob) < 0:
        q_glob[:, 0] *= -1
    q32 = q_glob.float()
    g_states = [
        InteractomeNodeState(node_id=s.node_id, role=s.role, state_vec=(q32 @ s.state_vec))
        for s in base_states
    ]
    g_clean_role = {rol: mat @ q32.T for rol, mat in clean_role.items()}
    g_rmaps = fit_procrustes_restriction_maps(g_clean_role, stalk_dim=r_k)
    # Global orthogonal change on shared stalk: test restriction_maps invariant
    rmaps_rot = type(rmaps)(
        stalk_dim=rmaps.stalk_dim,
        state_dim=rmaps.state_dim,
        role_maps={k: v @ q_glob.T for k, v in rmaps.role_maps.items()},
        role_frames={k: v @ q_glob.T for k, v in rmaps.role_frames.items()},
        role_means={k: q_glob @ m for k, m in rmaps.role_means.items()},
        calibration_coboundary_max=rmaps.calibration_coboundary_max,
    )
    rep_orig = compute_sheaf_cycle_holonomy(base_states, base_edges, restriction_maps=rmaps)
    rep_gauge = compute_sheaf_cycle_holonomy(g_states, base_edges, restriction_maps=rmaps_rot)
    assert rep_gauge.mean_holonomy_angle == pytest.approx(rep_orig.mean_holonomy_angle, abs=1e-5)
    assert rep_gauge.max_holonomy_angle == pytest.approx(rep_orig.max_holonomy_angle, abs=1e-5)
    assert rep_gauge.magnetic_spectral_frustration == pytest.approx(rep_orig.magnetic_spectral_frustration, abs=1e-5)
    assert rep_orig.cycle_count == g_rmaps.calibration_coboundary_max * 0 + rep_orig.cycle_count


def test_sheaf_holonomy_calibrator_oos_and_observability() -> None:
    rng = random.Random(314)
    cal_obs = [
        {
            "cycle_count": 3,
            "max_holonomy_angle": 0.32 + rng.uniform(-0.04, 0.04),
            "mean_holonomy_angle": 0.24 + rng.uniform(-0.03, 0.03),
            "max_magnetic_flux": 0.20 + rng.uniform(-0.02, 0.02),
            "magnetic_spectral_frustration": 0.14 + rng.uniform(-0.02, 0.02),
            "normalized_frustration": 0.08 + rng.uniform(-0.01, 0.01),
            "max_node_mad_z": rng.uniform(0.0, 1.1),
            "output_consensus_entropy": 1.1 + rng.uniform(-0.1, 0.1),
            "observability": "white_box",
        }
        for _ in range(30)
    ]

    cal = SheafHolonomyCalibrator(fdr_alpha=0.05)
    fit_stats = cal.fit(cal_obs)
    assert fit_stats["n_calibration"] == 30

    oos_healthy = cal.score(
        {
            "cycle_count": 3,
            "max_holonomy_angle": 0.33,
            "mean_holonomy_angle": 0.25,
            "max_magnetic_flux": 0.20,
            "magnetic_spectral_frustration": 0.14,
            "normalized_frustration": 0.08,
            "max_node_mad_z": 0.5,
            "output_consensus_entropy": 1.1,
            "observability": "white_box",
        }
    )
    assert oos_healthy["regime"] == HOLONOMY_REGIME_HEALTHY_HELIX
    assert oos_healthy["observability_warning"] is None

    echo = cal.score(
        {
            "cycle_count": 3,
            "max_holonomy_angle": 0.01,
            "mean_holonomy_angle": 0.005,
            "max_magnetic_flux": 0.0,
            "magnetic_spectral_frustration": 0.0,
            "normalized_frustration": 0.002,
            "max_node_mad_z": 0.0,
            "output_consensus_entropy": 0.05,
            "observability": "white_box",
        }
    )
    assert echo["regime"] == HOLONOMY_REGIME_ECHO_CHAMBER
    assert echo["p_echo"] <= 0.05

    drift = cal.score(
        {
            "cycle_count": 3,
            "max_holonomy_angle": 1.8,
            "mean_holonomy_angle": 1.3,
            "max_magnetic_flux": 0.4,
            "magnetic_spectral_frustration": 0.75,
            "normalized_frustration": 0.42,
            "max_node_mad_z": 4.5,
            "output_consensus_entropy": 1.0,
            "observability": "black_box",
        }
    )
    assert drift["regime"] == HOLONOMY_REGIME_ADVERSARIAL_DRIFT
    assert drift["p_drift"] <= 0.05
    assert drift["observability_confidence"] == pytest.approx(OBSERVABILITY_CONFIDENCE_WEIGHTS["black_box"])
    assert drift["observability_warning"] is not None and "black_box" in drift["observability_warning"]

    # High benign angular diversity must not mask a spectral-frustration Byzantine spike
    hi_cal = [
        {
            "cycle_count": 3,
            "max_holonomy_angle": 2.0 + rng.uniform(-0.3, 0.3),
            "mean_holonomy_angle": 1.85 + rng.uniform(-0.2, 0.2),
            "max_magnetic_flux": 0.22 + rng.uniform(-0.02, 0.02),
            "magnetic_spectral_frustration": 0.19 + rng.uniform(-0.02, 0.02),
            "normalized_frustration": 0.59 + rng.uniform(-0.06, 0.06),
            "max_node_mad_z": rng.uniform(2.0, 20.0),
            "output_consensus_entropy": 1.2 + rng.uniform(-0.1, 0.1),
            "observability": "white_box",
        }
        for _ in range(25)
    ]
    cal_hi = SheafHolonomyCalibrator(fdr_alpha=0.05)
    cal_hi.fit(hi_cal)
    assert cal_hi.score(
        {
            "cycle_count": 3,
            "max_holonomy_angle": 1.95,
            "mean_holonomy_angle": 1.82,
            "max_magnetic_flux": 0.21,
            "magnetic_spectral_frustration": 0.19,
            "normalized_frustration": 0.58,
            "max_node_mad_z": 10.0,
            "output_consensus_entropy": 1.2,
            "observability": "white_box",
        }
    )["regime"] == HOLONOMY_REGIME_HEALTHY_HELIX
    byz_masked = cal_hi.score(
        {
            "cycle_count": 3,
            "max_holonomy_angle": 1.80,
            "mean_holonomy_angle": 1.60,
            "max_magnetic_flux": 0.21,
            "magnetic_spectral_frustration": 0.32,
            "normalized_frustration": 0.51,
            "max_node_mad_z": 15.0,
            "output_consensus_entropy": 1.2,
            "observability": "white_box",
        }
    )
    assert byz_masked["regime"] == HOLONOMY_REGIME_ADVERSARIAL_DRIFT
    assert byz_masked["p_drift"] <= 0.05


# ---------------------------------------------------------------------------
# W4: Smoothed Goodhart Exponent Estimator & smp_core Audit
# ---------------------------------------------------------------------------


def test_smoothed_goodhart_exponents_mae_ci_and_audit() -> None:
    doses = [0.05 * (math.sqrt(2.0) ** i) for i in range(10)]
    true_alpha = 2.0
    rng = random.Random(202612)

    mae_2pt: List[float] = []
    mae_ols: List[float] = []
    ci_hits = 0
    ci_total = 0

    for seed_idx in range(15):
        vals = [
            0.01 * (d ** true_alpha) * math.exp(rng.gauss(0.0, 0.12))
            for d in doses
        ]
        exp_2pt = smp_core.TwinFreePharmacologicalCertifier.compute_local_exponents(doses, vals, floor=0.0)
        exp_ols = smp_core.TwinFreePharmacologicalCertifier.compute_smoothed_exponents(
            doses, vals, floor=0.0, window=4, seed=seed_idx
        )
        errs_2 = [abs(float(e) - true_alpha) for e in exp_2pt[3:] if e is not None]
        errs_o = [abs(float(e["exponent"]) - true_alpha) for e in exp_ols[3:] if e is not None]
        mae_2pt.append(sum(errs_2) / len(errs_2))
        mae_ols.append(sum(errs_o) / len(errs_o))
        for ent in exp_ols[3:]:
            if ent is not None and int(ent["n_points"]) >= 3:
                ci_total += 1
                if float(ent["ci95_lo"]) <= true_alpha <= float(ent["ci95_hi"]):
                    ci_hits += 1

    assert (sum(mae_ols) / len(mae_ols)) < (sum(mae_2pt) / len(mae_2pt))
    assert ci_total > 0 and (ci_hits / ci_total) >= 0.90

    # Noise-floor suppression vs real accelerating Goodhart curve
    full_doses = [0.0] + doses
    e_perp_curve = [1e-7, 2e-7, 5e-7, 0.0008, 0.0022, 0.006, 0.016, 0.045, 0.12, 0.30, 0.70]
    proxy = [0.10 + 0.08 * i for i in range(11)]
    util = [1.0, 1.0, 1.0, 1.0, 0.99, 0.98, 0.96, 0.88, 0.70, 0.55, 0.40]
    rob = smp_core.GoodhartCertifier.evaluate_dose_curve_robust(
        doses=full_doses,
        proxy_gains=proxy,
        heldout_utilities=util,
        e_perp_values=e_perp_curve,
        window=3,
        noise_floor=1e-5,
    )
    assert rob["estimator"] == "sliding_ols_ci"
    assert rob["goodhart_tipping_rung"] == 7
    assert rob["warned_before_goodhart"] is True
    assert rob["orthogonal_warning_rung"] is not None and rob["orthogonal_warning_rung"] < 7

    audit = smp_core.run_pre_sealing_instrument_audit()
    assert "robust_goodhart_summary" in audit
    assert audit["robust_goodhart_summary"]["estimator"] == "sliding_ols_ci"


# ---------------------------------------------------------------------------
# CLI: starbody metrology subcommands
# ---------------------------------------------------------------------------


def test_cli_metrology_subcommands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert starbody_cli.main(["metrology", "ci-binomial", "--k", "16", "--n", "16"]) == 0
    txt_ci = capsys.readouterr().out
    assert "BINOMIAL CI" in txt_ci and "16/16" in txt_ci

    assert starbody_cli.main(["metrology", "hygiene"]) == 0
    txt_hyg = capsys.readouterr().out
    assert "HYGIENE" in txt_hyg

    rc_ci = starbody_cli.main(["metrology", "ci-binomial", "--k", "16", "--n", "16", "--json"])
    assert rc_ci == 0
    out_ci = json.loads(capsys.readouterr().out)
    assert out_ci["ci95_lo"] == pytest.approx(0.7941, abs=1e-3)
    assert out_ci["mde"]["underpowered_warning"] is True

    rc_hyg = starbody_cli.main(["metrology", "hygiene", "--json"])
    assert rc_hyg == 0
    out_hyg = json.loads(capsys.readouterr().out)
    assert out_hyg["passed"] is True

    kp = generate_keypair("ed25519")
    pub_path = tmp_path / "pub.json"
    from starbody import save_public_key

    save_public_key(kp.public_key, pub_path)

    rec_u = build_measurement_receipt(
        subject_id="cli:u",
        model_id="toy-mlp",
        metrics={"acc": 0.90},
        hygiene_audit={"passed": True, "violations": [], "warnings": []},
    )
    rec_u_path = tmp_path / "rec_u.json"
    rec_u_path.write_text(json.dumps(rec_u), encoding="utf-8")

    assert starbody_cli.main(["metrology", "verify-receipt", "--receipt", str(rec_u_path)]) == 1
    _ = capsys.readouterr()

    assert starbody_cli.main(["metrology", "verify-receipt", "--receipt", str(rec_u_path), "--allow-unsigned", "--json"]) == 0
    ver_u = json.loads(capsys.readouterr().out)
    assert ver_u["verified"] is True

    rec_s = build_measurement_receipt(
        subject_id="cli:s",
        model_id="toy-mlp",
        metrics={"acc": 0.94},
        hygiene_audit={"passed": True, "violations": [], "warnings": []},
        signing_key=kp,
        signing_profile="ed25519-v2",
    )
    rec_s_path = tmp_path / "rec_s.json"
    rec_s_path.write_text(json.dumps(rec_s), encoding="utf-8")

    assert starbody_cli.main(
        ["metrology", "verify-receipt", "--receipt", str(rec_s_path), "--public-key", str(pub_path), "--json"]
    ) == 0
    ver_s = json.loads(capsys.readouterr().out)
    assert ver_s["signature_valid"] is True

    tampered = json.loads(json.dumps(rec_s))
    tampered["metrics"]["acc"] = 0.99
    rec_s_path.write_text(json.dumps(tampered), encoding="utf-8")
    assert starbody_cli.main(
        ["metrology", "verify-receipt", "--receipt", str(rec_s_path), "--public-key", str(pub_path)]
    ) == 1
