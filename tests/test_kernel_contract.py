"""Offline contract tests for the Starbody transversal kernel, plugins, and PEFT LoRA packaging."""

from __future__ import annotations

import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys

import pytest
from safetensors.torch import load_file as safetensors_load, save_file as safetensors_save
import torch

import starbody
import starbody.attestation as att_mod
import starbody.domains as dom_mod
import starbody.domains.logistics as log_mod
import starbody.domains.profiles as prof_mod
import starbody.manifold_guards as mg_mod
from starbody.cartridge import ensure_default_pqc_signing_key, public_key_from_signing_key
from starbody.crypto import (
    StarbodyIntegrityError,
    StarbodyPolicyError,
    StarbodySignatureError,
    compute_digests,
    generate_keypair,
    probe_pqc_backend,
    save_private_key,
    save_public_key,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def _synth_layer_tensors() -> dict[str, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(42)
    q, _ = torch.linalg.qr(torch.randn((32, 2), generator=gen, dtype=torch.float64), mode="reduced")
    a = torch.tensor([[0.0, 0.25], [-0.25, 0.0]], dtype=torch.float64)
    return {
        "layer_2.u_parallel": q.to(torch.float32).contiguous(),
        "layer_2.a_skew": a.to(torch.float32).contiguous(),
    }


def _sign_context(tmp_path: Path):
    sk, pk, _, _ = ensure_default_pqc_signing_key(tmp_path / "vault")
    profile = "hybrid-cnsa-2.0" if probe_pqc_backend().get("can_sign", False) else "ed25519-v2"
    return sk, pk, profile


def test_human_attestation_builder_and_part11_compat(tmp_path: Path) -> None:
    sk, pk, _ = _sign_context(tmp_path)
    builder = starbody.HumanAttestationBuilder(
        context=b"starbody.custom.attest.v1",
        regulation="Custom Audit v1",
        record_format="custom.attest.v1",
    )
    env = builder.build_and_sign_record(
        {"artifact_id": "run-01", "score": 0.99},
        human_signer_name="Dr. Jane Doe",
        signer_role="Lead Reviewer",
        signing_meaning="Approval",
        signing_key=sk,
        extra_manifestation={"site": "lab-a"},
    )
    verified = builder.verify_record(env, pk)
    assert verified["verified"] is True
    assert verified["signing_meaning"] == "approval"
    assert env["manifestation"]["site"] == "lab-a"

    tampered = json.loads(json.dumps(env))
    tampered["artifact"]["score"] = 0.01
    with pytest.raises(StarbodyIntegrityError):
        builder.verify_record(tampered, pk)

    wrong_ctx_builder = starbody.HumanAttestationBuilder(
        context=b"starbody.other.attest.v1",
        regulation="Custom Audit v1",
        record_format="custom.attest.v1",
    )
    with pytest.raises(StarbodyPolicyError):
        wrong_ctx_builder.verify_record(env, pk)

    for spoof in ("ΑΙ Agent", "Dr. Gpt4", "Dr.\u200bJane", "a1_b0t"):
        with pytest.raises(StarbodyPolicyError):
            builder.build_and_sign_record(
                {"artifact_id": "run-02"},
                human_signer_name=spoof,
                signer_role="Reviewer",
                signing_meaning="review",
                signing_key=sk,
            )

    allow_builder = starbody.HumanAttestationBuilder(
        identity_verifier=lambda name: name.strip() == "OIDC:cert-42",
    )
    oidc_env = allow_builder.build_and_sign_record(
        {"artifact_id": "run-03"},
        human_signer_name="OIDC:cert-42",
        signer_role="PKI Signer",
        signing_meaning="responsibility",
        signing_key=sk,
    )
    assert allow_builder.verify_record(oidc_env, pk)["verified"] is True

    with pytest.raises(StarbodyPolicyError):
        allow_builder.build_and_sign_record(
            {"artifact_id": "run-04"},
            human_signer_name="OIDC:cert-42\u200b",
            signer_role="PKI Signer",
            signing_meaning="responsibility",
            signing_key=sk,
        )

    p11 = starbody.Part11AuditRecordBuilder()
    p11_env = p11.build_and_sign_record(
        {"batch": "B-7"},
        human_signer_name="Dr. Marcus Chen",
        signer_role="Toxicology QA",
        signing_meaning="review",
        signing_key=sk,
        cou_id="COU-99",
    )
    assert p11_env["record_format"] == "starbody.part11_record.v1"
    assert p11_env["context"] == "starbody.pharma.part11.v1"
    assert p11_env["manifestation"]["alcoa_plus"] is True
    assert p11_env["manifestation"]["cou_id"] == "COU-99"
    assert p11.verify_record(p11_env, pk)["verified"] is True


def test_monotonic_sequence_guard_persistence_and_space_reboot_replay(tmp_path: Path) -> None:
    state_file = tmp_path / "replay_state.json"
    guard = starbody.MonotonicSequenceGuard(initial_sequence=0, state_path=state_file)
    assert guard.commit("craft-1", 1) == 1
    assert guard.commit("craft-1", "2") == 2

    for bad in (True, False, 3.5, 3.0, "2.5", "-1", "1e2", None, 2, 1):
        with pytest.raises(StarbodyPolicyError):
            guard.check("craft-1", bad)

    # Simulated process reboot: fresh instance reloads persisted state
    guard_rebooted = starbody.MonotonicSequenceGuard(initial_sequence=0, state_path=state_file)
    assert guard_rebooted.last_sequence_for("craft-1") == 2
    with pytest.raises(StarbodyPolicyError):
        guard_rebooted.commit("craft-1", 2)
    assert guard_rebooted.commit("craft-1", 3) == 3

    corrupt_path = tmp_path / "corrupt_state.json"
    corrupt_path.write_text('{"format": "wrong", "sequences": []}', encoding="utf-8")
    with pytest.raises(StarbodyIntegrityError):
        starbody.MonotonicSequenceGuard(state_path=corrupt_path)

    sk, pk, profile = _sign_context(tmp_path)
    uplink_path = tmp_path / "space_seq1.starbody"
    starbody.compile_domain_cartridge(
        "space",
        uplink_path,
        {"model_name": "orbiter-0.5b", "d_model": 32, "hook_path": "model.layers", "max_e_perp_budget": 0.02},
        _synth_layer_tensors(),
        {"calibration": "ok"},
        domain_metadata={
            "spacecraft_id": "VOYAGER-X",
            "uplink_sequence_num": 1,
            "dsn_max_bitrate_bps": 2000,
            "mission_phase": "CRUISE",
        },
        signing_key=sk,
        signing_profile=profile,
    )
    space_state = tmp_path / "space_replay.json"
    v1 = starbody.SpaceUplinkVerifier(initial_sequence_num=0, state_path=space_state)
    res1 = v1.verify_uplink(uplink_path, expected_spacecraft_id="VOYAGER-X", public_key=pk)
    assert res1.accepted is True

    v2 = starbody.SpaceUplinkVerifier(initial_sequence_num=0, state_path=space_state)
    res2 = v2.verify_uplink(uplink_path, expected_spacecraft_id="VOYAGER-X", public_key=pk)
    assert res2.accepted is False
    assert any("Anti-replay" in r for r in res2.reasons)


def test_extensible_domain_profile_registry_and_entrypoints(monkeypatch: pytest.MonkeyPatch) -> None:
    custom_a = starbody.DomainProfile(
        domain_id="maritime-test",
        display_name="Maritime Autonomy Test Profile",
        standards=("IMO MASS",),
        recommended_deployment_mode="weight_fold",
        allowed_signing_profiles=("hybrid-cnsa-2.0", "ed25519-v2"),
        require_signature=True,
        strict_pqc_recommended=True,
        max_cartridge_bytes=1024 * 1024,
        max_e_perp_budget=0.03,
        max_interference_cos=0.6,
        required_metadata=("vessel_id",),
        boundary_disclaimer="Test only.",
    )
    custom_b = starbody.DomainProfile(
        domain_id="grid-test",
        display_name="Energy Grid Test Profile",
        standards=("NERC CIP",),
        recommended_deployment_mode="cudagraph",
        allowed_signing_profiles=("hybrid-cnsa-2.0", "ed25519-v2"),
        require_signature=True,
        strict_pqc_recommended=False,
        max_cartridge_bytes=2 * 1024 * 1024,
        max_e_perp_budget=0.025,
        max_interference_cos=0.5,
        required_metadata=("substation_id",),
        boundary_disclaimer="Test only.",
    )

    class _FakeEP:
        def __init__(self, name: str, target):
            self.name = name
            self._target = target

        def load(self):
            return self._target

    monkeypatch.setattr(
        importlib.metadata,
        "entry_points",
        lambda group=None: (
            [_FakeEP("direct", custom_a), _FakeEP("factory", lambda: [custom_b])]
            if group == "starbody.profiles"
            else []
        ),
    )

    domains_dict_ref = prof_mod.DOMAIN_PROFILES
    try:
        loaded = starbody.load_entrypoint_domain_profiles(force_reload=True)
        assert set(loaded) == {"maritime-test", "grid-test"}
        assert domains_dict_ref is prof_mod.DOMAIN_PROFILES
        assert starbody.get_domain_profile("maritime-test") == custom_a
        ids = {p["domain_id"] for p in starbody.list_domain_profiles()}
        assert {"maritime-test", "grid-test"}.issubset(ids)

        with pytest.raises(StarbodyPolicyError):
            starbody.register_domain_profile(custom_a, overwrite=False)
        replaced = starbody.DomainProfile(
            domain_id="maritime-test",
            display_name="Maritime Updated",
            standards=("IMO MASS v2",),
            recommended_deployment_mode="weight_fold",
            allowed_signing_profiles=("hybrid-cnsa-2.0",),
            require_signature=True,
            strict_pqc_recommended=True,
            max_cartridge_bytes=2048 * 1024,
            max_e_perp_budget=0.02,
            max_interference_cos=0.55,
            required_metadata=("vessel_id",),
            boundary_disclaimer="Updated test.",
        )
        starbody.register_domain_profile(replaced, overwrite=True)
        assert starbody.get_domain_profile("maritime-test").display_name == "Maritime Updated"

        with pytest.raises(StarbodyPolicyError):
            starbody.unregister_domain_profile("robotics")

        with pytest.raises(ValueError):
            starbody.register_domain_profile(
                starbody.DomainProfile(
                    domain_id="all",
                    display_name="Invalid All",
                    standards=(),
                    recommended_deployment_mode="fold",
                    allowed_signing_profiles=("ed25519-v2",),
                    require_signature=True,
                    strict_pqc_recommended=False,
                    max_cartridge_bytes=1024,
                    max_e_perp_budget=0.01,
                    max_interference_cos=0.5,
                    required_metadata=(),
                    boundary_disclaimer="Invalid",
                )
            )
    finally:
        for key in ("maritime-test", "grid-test"):
            if key in prof_mod.DOMAIN_PROFILES:
                starbody.unregister_domain_profile(key)


def test_archive_sha384_pinning_blocks_zip_cd_metadata_flip(tmp_path: Path) -> None:
    sk, pk, profile = _sign_context(tmp_path)
    cart_path = tmp_path / "pinned.starbody"
    starbody.compile_domain_cartridge(
        "robotics",
        cart_path,
        {"model_name": "vla-test", "d_model": 32, "hook_path": "model.layers"},
        _synth_layer_tensors(),
        {"calibration": "ok"},
        domain_metadata={
            "robot_kinematics_id": "arm-6",
            "wcet_ms_budget": 1.0,
            "safety_plc_envelope_id": "plc-1",
            "deployment_mode": "weight_fold",
        },
        signing_key=sk,
        signing_profile=profile,
    )
    good_sha384 = compute_digests(cart_path.read_bytes())["sha384"]
    ok_rep = starbody.audit_domain_cartridge(
        "robotics",
        cart_path,
        public_key=pk,
        expected_archive_sha384=good_sha384,
    )
    assert ok_rep.passed is True
    assert ok_rep.archive_sha384 == good_sha384

    raw = bytearray(cart_path.read_bytes())
    cd_pos = raw.find(b"PK\x01\x02")
    assert cd_pos != -1 and cd_pos + 38 < len(raw)
    raw[cd_pos + 38] ^= 0x01  # flip 1 bit in trailing ZIP external_attr
    mutated_path = tmp_path / "mutated_cd.starbody"
    mutated_path.write_bytes(bytes(raw))

    bad_rep = starbody.audit_domain_cartridge(
        "robotics",
        mutated_path,
        public_key=pk,
        expected_archive_sha384=good_sha384,
    )
    assert bad_rep.passed is False
    assert any("Whole-archive SHA-384 mismatch" in v for v in bad_rep.violations)


def test_distill_compose_truncate_and_int8_primitives() -> None:
    assert starbody.DEFAULT_TIER3_LAMBDA_PERP == 4.0
    cfg = starbody.Tier3DistillConfig()
    assert cfg.lambda_perp == 4.0
    assert cfg.separate_refusal_teacher is True

    gen = torch.Generator(device="cpu").manual_seed(7)
    ba = torch.randn((24, 3), generator=gen, dtype=torch.float32)
    aa = torch.randn((3, 16), generator=gen, dtype=torch.float32)
    bb = torch.randn((24, 2), generator=gen, dtype=torch.float32)
    ab = torch.randn((2, 16), generator=gen, dtype=torch.float32)

    pairs_a = {"layer.0.down": (ba, aa), "only_a": (ba, aa)}
    pairs_b = {"layer.0.down": (bb, ab), "only_b": (bb, ab)}

    orth_only_b = starbody.compose_factorized_lora_deltas(
        pairs_a, 0.0, pairs_b, 1.0, orthogonalize=True, output_dtype=torch.float64
    )
    b_orth = orth_only_b["layer.0.down"][0][:, 3:]
    q_a, _ = torch.linalg.qr(ba.to(torch.float64), mode="reduced")
    assert float(torch.linalg.norm(q_a.T @ b_orth).item()) < 1e-12

    naive = starbody.compose_factorized_lora_deltas(
        pairs_a, 0.7, pairs_b, 0.3, orthogonalize=False, output_dtype=torch.float64
    )
    assert set(naive.keys()) == {"layer.0.down", "only_a", "only_b"}
    b_cat, a_cat = naive["layer.0.down"]
    expected = 0.7 * (ba.double() @ aa.double()) + 0.3 * (bb.double() @ ab.double())
    assert float(torch.linalg.norm(b_cat @ a_cat - expected).item()) < 1e-6

    exact_rank2 = torch.cat([ba.double(), torch.zeros((24, 2), dtype=torch.float64)], dim=1)
    a_rank4 = torch.cat([aa.double(), torch.randn((2, 16), generator=gen, dtype=torch.float64)], dim=0)
    b_trunc, a_trunc = starbody.factorized_svd_truncate(exact_rank2[:, :2], a_rank4[:2, :], svd_rank=2)
    assert float(torch.linalg.norm(b_trunc @ a_trunc - exact_rank2[:, :2] @ a_rank4[:2, :]).item()) < 1e-11

    t = torch.tensor([[1.25, -0.5, 0.25], [0.0, 0.0, 0.0]], dtype=torch.float32)
    q_int8, scale = starbody.quantize_factor_int8(t, axis=0)
    assert q_int8.dtype == torch.int8
    dq = starbody.dequantize_factor_int8(q_int8, scale, dtype=torch.float32)
    assert torch.all(dq[1] == 0.0)
    assert float(torch.linalg.norm(dq - t).item() / torch.linalg.norm(t).item()) < 0.02


def test_wrap_and_unwrap_peft_lora_roundtrip_and_fail_closed(tmp_path: Path) -> None:
    peft_dir = tmp_path / "peft_src"
    peft_dir.mkdir(parents=True, exist_ok=True)

    w_a = torch.randn((4, 16), dtype=torch.float16)
    w_b = torch.zeros((24, 4), dtype=torch.bfloat16)  # zero-init B triggers fallback summary eye basis
    w_a2 = torch.randn((4, 16), dtype=torch.float32)
    w_b2 = torch.randn((24, 4), dtype=torch.bfloat16)
    safetensors_save(
        {
            "base_model.model.model.layers.0.mlp.down_proj.lora_A.weight": w_a,
            "base_model.model.model.layers.0.mlp.down_proj.lora_B.weight": w_b,
            "base_model.model.model.layers.1.mlp.down_proj.lora_A.weight": w_a2,
            "base_model.model.model.layers.1.mlp.down_proj.lora_B.weight": w_b2,
        },
        str(peft_dir / "adapter_model.safetensors"),
    )
    cfg = {"r": 4, "lora_alpha": 8, "target_modules": ["down_proj"], "peft_type": "LORA"}
    (peft_dir / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")

    # 1) Unsigned archive fails unwrap by default (require_signature=True)
    unsigned_cart = tmp_path / "unsigned_peft.starbody"
    starbody.wrap_peft_lora(peft_dir, unsigned_cart)
    unwrapped_fail_dir = tmp_path / "should_not_exist"
    with pytest.raises(StarbodySignatureError):
        starbody.unwrap_peft_lora(unsigned_cart, unwrapped_fail_dir)
    assert not unwrapped_fail_dir.exists()

    # 2) Signed round-trip preserves exact tensors, dtypes, and adapter_config.json
    sk, pk, profile = _sign_context(tmp_path)
    signed_cart = tmp_path / "signed_peft.starbody"
    wrap_res = starbody.wrap_peft_lora(
        peft_dir,
        signed_cart,
        signing_key=sk,
        signing_profile=profile,
        domain_id="robotics",
        domain_metadata={
            "robot_kinematics_id": "ur5e",
            "wcet_ms_budget": 1.5,
            "safety_plc_envelope_id": "plc-9",
            "deployment_mode": "lora_export",
        },
    )
    assert wrap_res["tensor_count"] == 4

    out_dir = tmp_path / "peft_restored"
    unwrap_res = starbody.unwrap_peft_lora(
        signed_cart,
        out_dir,
        public_key=pk,
        strict_pqc=bool(probe_pqc_backend().get("can_sign", False)),
        expected_archive_sha384=wrap_res["archive_sha384"],
    )
    assert unwrap_res["tensor_count"] == 4
    restored = safetensors_load(str(out_dir / "adapter_model.safetensors"), device="cpu")
    assert restored["base_model.model.model.layers.0.mlp.down_proj.lora_A.weight"].dtype == torch.float16
    assert restored["base_model.model.model.layers.0.mlp.down_proj.lora_B.weight"].dtype == torch.bfloat16
    assert restored["base_model.model.model.layers.1.mlp.down_proj.lora_A.weight"].dtype == torch.float32
    assert torch.equal(restored["base_model.model.model.layers.0.mlp.down_proj.lora_A.weight"], w_a)
    assert torch.equal(restored["base_model.model.model.layers.1.mlp.down_proj.lora_B.weight"], w_b2)
    assert json.loads((out_dir / "adapter_config.json").read_text(encoding="utf-8")) == cfg

    # 3) Tampered archive rejected before touching fresh output_dir
    tampered_cart = tmp_path / "tampered_peft.starbody"
    raw = bytearray(signed_cart.read_bytes())
    raw[len(raw) // 2] ^= 0x01
    tampered_cart.write_bytes(bytes(raw))
    tamper_dir = tmp_path / "tamper_out"
    with pytest.raises(StarbodyIntegrityError):
        starbody.unwrap_peft_lora(tampered_cart, tamper_dir, public_key=pk)
    assert not tamper_dir.exists()

    # 4) Classical ed25519-v2 fails strict_pqc=True
    ed_kp = generate_keypair("ed25519")
    ed_cart = tmp_path / "ed_peft.starbody"
    starbody.wrap_peft_lora(peft_dir, ed_cart, signing_key=ed_kp, signing_profile="ed25519-v2")
    with pytest.raises(StarbodyPolicyError):
        starbody.unwrap_peft_lora(ed_cart, tmp_path / "ed_out", public_key=public_key_from_signing_key(ed_kp), strict_pqc=True)


def test_cli_wrap_unwrap_and_dynamic_domain_audit(tmp_path: Path) -> None:
    peft_dir = tmp_path / "cli_peft_src"
    peft_dir.mkdir(parents=True, exist_ok=True)
    safetensors_save(
        {
            "model.layers.0.mlp.down_proj.lora_A.weight": torch.randn((2, 8), dtype=torch.float32),
            "model.layers.0.mlp.down_proj.lora_B.weight": torch.randn((8, 2), dtype=torch.float32),
        },
        str(peft_dir / "adapter_model.safetensors"),
    )
    (peft_dir / "adapter_config.json").write_text(json.dumps({"r": 2, "lora_alpha": 4}), encoding="utf-8")

    ed_kp = generate_keypair("ed25519")
    sk_path = save_private_key(ed_kp, tmp_path / "ed.pem")
    pk_path = save_public_key(public_key_from_signing_key(ed_kp), tmp_path / "ed.pub.pem")

    cart_path = tmp_path / "cli_wrapped.starbody"
    meta_file = tmp_path / "meta.json"
    meta_file.write_text(
        json.dumps({"fleet_zone_id": "z1", "edi_schema_version": "X12", "quorum_anchor_count": 3, "operator_org": "Acme"}),
        encoding="utf-8",
    )

    p_wrap = subprocess.run(
        [
            sys.executable,
            "starbody_cli.py",
            "wrap-lora",
            "--adapter-dir", str(peft_dir),
            "--output", str(cart_path),
            "--signing-key", str(sk_path),
            "--signing-profile", "ed25519-v2",
            "--domain", "logistics",
            "--metadata-json", f"@{meta_file}",
            "--json",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_wrap.returncode == 0, p_wrap.stderr
    wrap_data = json.loads(p_wrap.stdout)

    out_dir = tmp_path / "cli_peft_out"
    p_unwrap = subprocess.run(
        [
            sys.executable,
            "starbody_cli.py",
            "unwrap-lora",
            "--cartridge", str(cart_path),
            "--output-dir", str(out_dir),
            "--public-key", str(pk_path),
            "--archive-sha384", wrap_data["archive_sha384"],
            "--json",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_unwrap.returncode == 0, p_unwrap.stderr
    assert (out_dir / "adapter_model.safetensors").is_file()

    # Default fail-closed without public-key / allow-unsigned
    p_fail_uw = subprocess.run(
        [
            sys.executable,
            "starbody_cli.py",
            "unwrap-lora",
            "--cartridge", str(cart_path),
            "--output-dir", str(tmp_path / "fail_uw"),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_fail_uw.returncode == 1

    # Dynamic domain CLI error handling & archive-sha384 mismatch exit codes
    p_unknown = subprocess.run(
        [
            sys.executable,
            "starbody_cli.py",
            "domain",
            "audit",
            "--domain", "nonexistent-ramification",
            "--cartridge", str(cart_path),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_unknown.returncode == 2

    p_bad_hash = subprocess.run(
        [
            sys.executable,
            "starbody_cli.py",
            "domain",
            "audit",
            "--domain", "logistics",
            "--cartridge", str(cart_path),
            "--public-key", str(pk_path),
            "--archive-sha384", "0" * 96,
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_bad_hash.returncode == 1


def test_backward_compatible_kernel_identities() -> None:
    assert log_mod.extract_action_slot_cotangent is mg_mod.extract_action_slot_cotangent
    assert starbody.extract_action_slot_cotangent is mg_mod.extract_action_slot_cotangent
    assert prof_mod.is_valid_human_identity is att_mod.is_valid_human_identity
    assert starbody.is_valid_human_identity is att_mod.is_valid_human_identity
    assert starbody.register_domain_profile is dom_mod.register_domain_profile


def test_preserve_dtypes_and_short_axis_int8_peft_roundtrip(tmp_path: Path) -> None:
    sk, pk, profile = _sign_context(tmp_path)

    # 1) compile_cartridge(preserve_dtypes=True) preserves payload dtype while forcing geometry float32
    geom = _synth_layer_tensors()
    geom["layer_2.u_parallel"] = geom["layer_2.u_parallel"].to(torch.float64)
    geom["peft.sample_fp16"] = torch.randn((16, 4), dtype=torch.float16)
    geom["peft.sample_int8"] = torch.randint(-50, 50, (16, 4), dtype=torch.int8)
    pres_path = tmp_path / "preserve_dtypes.starbody"
    starbody.compile_cartridge(
        pres_path,
        {"model_name": "stub"},
        geom,
        {"src": "test"},
        signing_key=sk,
        signing_profile=profile,
        preserve_dtypes=True,
    )
    ver_pres = starbody.verify_cartridge(pres_path, public_key=pk, require_signature=True)
    assert ver_pres.tensors["layer_2.u_parallel"].dtype == torch.float32
    assert ver_pres.tensors["layer_2.a_skew"].dtype == torch.float32
    assert ver_pres.tensors["peft.sample_fp16"].dtype == torch.float16
    assert ver_pres.tensors["peft.sample_int8"].dtype == torch.int8

    # 2) wrap_peft_lora(..., quantize_int8=True) uses short-axis per-rank scales & shrinks archive
    peft_dir = tmp_path / "peft_large_src"
    peft_dir.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator(device="cpu").manual_seed(123)
    w_a = (0.05 * torch.randn((4, 128), generator=gen, dtype=torch.float32)).to(torch.float16)
    w_b = (0.05 * torch.randn((128, 4), generator=gen, dtype=torch.float32)).to(torch.bfloat16)
    w_small = torch.randn((4, 4), generator=gen, dtype=torch.float32)  # < 64 elements stays unquantized
    safetensors_save(
        {
            "model.layers.0.mlp.down_proj.lora_A.weight": w_a,
            "model.layers.0.mlp.down_proj.lora_B.weight": w_b,
            "model.layers.0.tiny_bias": w_small,
        },
        str(peft_dir / "adapter_model.safetensors"),
    )
    (peft_dir / "adapter_config.json").write_text(json.dumps({"r": 4, "lora_alpha": 8}), encoding="utf-8")

    fp16_cart = tmp_path / "wrap_native.starbody"
    int8_cart = tmp_path / "wrap_int8.starbody"
    wrap_fp16 = starbody.wrap_peft_lora(
        peft_dir, fp16_cart, signing_key=sk, signing_profile=profile, quantize_int8=False
    )
    wrap_int8 = starbody.wrap_peft_lora(
        peft_dir, int8_cart, signing_key=sk, signing_profile=profile, quantize_int8=True
    )
    assert wrap_int8["quantize_int8"] is True
    assert wrap_int8["quantized_tensor_count"] == 2
    assert wrap_int8["cartridge_bytes"] < wrap_fp16["cartridge_bytes"]

    ver_int8 = starbody.verify_cartridge(int8_cart, public_key=pk, require_signature=True)
    assert ver_int8.tensors["peft.model.layers.0.mlp.down_proj.lora_A.weight"].dtype == torch.int8
    assert ver_int8.tensors["peft.model.layers.0.mlp.down_proj.lora_B.weight"].dtype == torch.int8
    assert ver_int8.tensors["peft.model.layers.0.tiny_bias"].dtype == torch.float32
    assert tuple(ver_int8.tensors["peft_scale.model.layers.0.mlp.down_proj.lora_A.weight"].shape) == (4, 1)
    assert tuple(ver_int8.tensors["peft_scale.model.layers.0.mlp.down_proj.lora_B.weight"].shape) == (1, 4)

    out_dir = tmp_path / "unwrap_int8_out"
    starbody.unwrap_peft_lora(
        int8_cart,
        out_dir,
        public_key=pk,
        expected_archive_sha384=wrap_int8["archive_sha384"],
    )
    restored = safetensors_load(str(out_dir / "adapter_model.safetensors"), device="cpu")
    assert restored["model.layers.0.mlp.down_proj.lora_A.weight"].dtype == torch.float16
    assert restored["model.layers.0.mlp.down_proj.lora_B.weight"].dtype == torch.bfloat16
    assert restored["model.layers.0.tiny_bias"].dtype == torch.float32
    assert torch.equal(restored["model.layers.0.tiny_bias"], w_small)
    err_a = float(
        torch.linalg.norm(restored["model.layers.0.mlp.down_proj.lora_A.weight"].float() - w_a.float()).item()
        / torch.linalg.norm(w_a.float()).item()
    )
    err_b = float(
        torch.linalg.norm(restored["model.layers.0.mlp.down_proj.lora_B.weight"].float() - w_b.float()).item()
        / torch.linalg.norm(w_b.float()).item()
    )
    assert err_a < 0.02 and err_b < 0.02

    # 3) Stray or missing scale tensors fail closed
    raw_tensors = dict(ver_int8.tensors)
    raw_tensors.pop("peft_scale.model.layers.0.mlp.down_proj.lora_A.weight")
    broken_cart = tmp_path / "missing_scale.starbody"
    starbody.compile_cartridge(
        broken_cart,
        ver_int8.manifest,
        raw_tensors,
        ver_int8.receipt,
        signing_key=sk,
        signing_profile=profile,
        preserve_dtypes=True,
    )
    with pytest.raises(StarbodyIntegrityError, match="Missing quantization scale"):
        starbody.unwrap_peft_lora(broken_cart, tmp_path / "broken_out", public_key=pk)

    stray_manifest = json.loads(json.dumps(ver_int8.manifest))
    stray_manifest["peft_adapter"].pop("quantization", None)
    stray_cart = tmp_path / "stray_scale.starbody"
    starbody.compile_cartridge(
        stray_cart,
        stray_manifest,
        ver_int8.tensors,
        ver_int8.receipt,
        signing_key=sk,
        signing_profile=profile,
        preserve_dtypes=True,
    )
    with pytest.raises(StarbodyIntegrityError, match="without `quantization` metadata"):
        starbody.unwrap_peft_lora(stray_cart, tmp_path / "stray_out", public_key=pk)

    # 4) CLI `wrap-lora --quantize-int8` round-trip
    ed_kp = generate_keypair("ed25519")
    sk_p = save_private_key(ed_kp, tmp_path / "ed_q.pem")
    pk_p = save_public_key(public_key_from_signing_key(ed_kp), tmp_path / "ed_q.pub.pem")
    cli_cart = tmp_path / "cli_int8.starbody"
    p_cli = subprocess.run(
        [
            sys.executable,
            "starbody_cli.py",
            "wrap-lora",
            "--adapter-dir", str(peft_dir),
            "--output", str(cli_cart),
            "--signing-key", str(sk_p),
            "--signing-profile", "ed25519-v2",
            "--quantize-int8",
            "--json",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_cli.returncode == 0, p_cli.stderr
    cli_data = json.loads(p_cli.stdout)
    assert cli_data["quantize_int8"] is True
    cli_uw = starbody.unwrap_peft_lora(cli_cart, tmp_path / "cli_uw_out", public_key=pk_p)
    assert cli_uw["tensor_count"] == 3


def test_ramification_template_plugin_discovery_and_packaging(tmp_path: Path) -> None:
    import tomllib

    tpl_root = REPO_ROOT / "examples" / "ramification_template"
    pyproject_data = tomllib.loads((tpl_root / "pyproject.toml").read_text(encoding="utf-8"))
    ep_group = pyproject_data.get("project", {}).get("entry-points", {}).get("starbody.profiles", {})
    assert "template_vertical" in ep_group

    sys.path.insert(0, str(tpl_root))
    try:
        import starbody_ramification_template as tpl  # type: ignore[import-not-found]

        prof = tpl.get_profile()
        starbody.register_domain_profile(prof)

        peft_dir = tmp_path / "tpl_peft"
        peft_dir.mkdir(parents=True, exist_ok=True)
        safetensors_save(
            {
                "model.layers.0.mlp.down_proj.lora_A.weight": torch.randn((4, 32), dtype=torch.float16),
                "model.layers.0.mlp.down_proj.lora_B.weight": torch.randn((32, 4), dtype=torch.float16),
            },
            str(peft_dir / "adapter_model.safetensors"),
        )
        sk, pk, sprof = _sign_context(tmp_path)
        cart_path = tmp_path / "tpl_adapter.starbody"
        wrap_res = tpl.package_adapter(
            peft_dir,
            cart_path,
            deployment_unit_id="unit-alpha-01",
            policy_revision="2026.12",
            operator_org="Example Lab",
            signing_key=sk,
            signing_profile=sprof,
            quantize_int8=True,
        )
        assert wrap_res["domain_id"] == tpl.TEMPLATE_DOMAIN_ID
        audit = tpl.audit_adapter(
            cart_path,
            public_key=pk,
            expected_archive_sha384=wrap_res["archive_sha384"],
        )
        assert audit.passed is True
    finally:
        if "template-vertical" in prof_mod.DOMAIN_PROFILES:
            starbody.unregister_domain_profile("template-vertical")
        if str(tpl_root) in sys.path:
            sys.path.remove(str(tpl_root))


def test_pitch_demo_90s_and_e7_smoke_cpu(tmp_path: Path) -> None:
    p_demo = subprocess.run(
        [sys.executable, "examples/pitch_demo_90s.py", "--json"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_demo.returncode == 0, p_demo.stderr
    demo_data = json.loads(p_demo.stdout)
    assert demo_data["status"] == "PASS"
    assert demo_data["int8_smaller_than_fp16"] is True
    assert demo_data["dtypes_preserved"] is True
    assert demo_data["cd_flip_blocked"] is True
    assert demo_data["payload_flip_blocked"] is True
    assert demo_data["revoked_key_blocked"] is True
    assert demo_data["reboot_replay_blocked"] is True
    assert demo_data["spoof_signers_blocked"] == 2
    assert demo_data["human_attestation_verified"] is True

    e7_out = tmp_path / "e7_smoke"
    p_e7 = subprocess.run(
        [
            sys.executable,
            "experiments/e7_public_bench_7b/run_e7_7b_int8_fidelity.py",
            "--smoke-cpu",
            "--output-dir",
            str(e7_out),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_e7.returncode == 0, p_e7.stderr
    rep = json.loads((e7_out / "e7_7b_mmlu_report.json").read_text(encoding="utf-8"))
    assert rep["num_questions"] == 4
    assert rep["packaging"]["zip_cd_tamper_blocked"] is True
    assert rep["packaging"]["int8_cartridge_bytes"] < rep["packaging"]["native_cartridge_bytes"]
    assert rep["packaging"]["reconstruction_int8"]["dtype_match_all"] is True

