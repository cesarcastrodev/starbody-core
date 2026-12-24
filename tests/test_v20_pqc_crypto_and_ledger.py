"""
Tests for `starbody-core` v2.0.0 Security-Hardened, Crypto-Agile Layer:
  - NIST FIPS 204 ML-DSA-87 / ML-DSA-65 + Ed25519 + Hybrid CNSA 2.0
  - 32-byte seed-only serialization & non-leakage invariants
  - Runtime PQC backend probe & `mldsa-py` verify-only fallback
  - Signature-free canonical `manifest.json` + detached `signatures.json`
  - Anti-downgrade, cross-profile context replay, NaN/Inf, and smuggling defense
  - Unbroken 78-entry `ledger_smp_v1.json` chain verification + ML-DSA-87 checkpoint sealing
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
from pathlib import Path
import zipfile

import pytest
import torch
from safetensors.torch import save as safetensors_save

import starbody
import starbody.crypto as scrypto
from starbody.cartridge import compile_cartridge, verify_cartridge
from starbody.crypto import (
    ALG_SPECS,
    LEDGER_CHECKPOINT_CONTEXT,
    SIGNING_PROFILES,
    StarbodyCryptoBackendError,
    StarbodyIntegrityError,
    StarbodyPolicyError,
    StarbodySignatureError,
    compute_digests,
    compute_key_id,
    generate_hybrid_keypair,
    generate_keypair,
    load_private_key,
    load_public_key,
    probe_pqc_backend,
    save_private_key,
    save_public_key,
    sign_payload,
    strict_json_bytes,
    verify_payload,
)
from starbody.ledger import (
    StarbodyLedger,
    seal_ledger_checkpoint,
    verify_ledger_checkpoint,
)
from smp_core import DriveExperimentVault
import starbody_cli


REPO_ROOT = Path(__file__).resolve().parent.parent
LEDGER_78_PATH = REPO_ROOT / "ledger_smp_v1.json"


def _sample_manifest_and_tensors() -> tuple[dict, dict, dict]:
    q, _ = torch.linalg.qr(torch.randn(16, 4, dtype=torch.float64))
    u = q.to(torch.float32).contiguous()
    skew = torch.zeros((4, 4), dtype=torch.float32)
    skew[0, 1], skew[1, 0] = 0.75, -0.75
    tensors = {"layer_0.u_parallel": u, "layer_0.a_skew": skew}
    manifest = {
        "d_model": 16,
        "layer_indices": [0],
        "intervention": "geodesic_so_k",
        "safe_ceiling_s_deg": 0.40,
        "study_id": "TEST_V20_PQC",
    }
    receipt = {
        "calibration": {"max_ortho_err": 1e-7, "max_skew_err": 0.0},
        "overall_study_verdict": "PASS",
    }
    return manifest, tensors, receipt


@pytest.fixture
def reset_crypto_probe():
    orig_c = scrypto._FORCE_DISABLE_CRYPTOGRAPHY_MLDSA
    orig_m = scrypto._FORCE_DISABLE_MLDSA_PY
    try:
        yield
    finally:
        scrypto._FORCE_DISABLE_CRYPTOGRAPHY_MLDSA = orig_c
        scrypto._FORCE_DISABLE_MLDSA_PY = orig_m
        probe_pqc_backend(force_refresh=True)


def test_fips204_exact_sizes_seed_only_and_key_id(tmp_path: Path) -> None:
    probe = probe_pqc_backend(force_refresh=True)
    if not probe["can_sign"]:
        pytest.skip("Native OpenSSL ML-DSA signing unavailable in current environment")

    expected_sizes = {
        "ml-dsa-87": (2592, 4627, 32),
        "ml-dsa-65": (1952, 3309, 32),
        "ed25519": (32, 64, 32),
    }

    for alg, (pub_len, sig_len, seed_len) in expected_sizes.items():
        kp = generate_keypair(alg)
        assert len(kp.public_bytes) == pub_len
        assert len(kp.seed_bytes_raw()) == seed_len
        assert ALG_SPECS[alg]["pub_bytes"] == pub_len
        assert ALG_SPECS[alg]["sig_bytes"] == sig_len

        exp_kid = hashlib.sha384(alg.encode("ascii") + b":" + kp.public_bytes).hexdigest()[:16]
        assert kp.key_id == exp_kid
        assert compute_key_id(alg, kp.public_bytes) == exp_kid

        # Repr must redact secrets/seeds
        seed_hex = kp.seed_bytes_raw().hex()
        assert seed_hex not in repr(kp)

        # Save & reload raw 32-byte seed AND seed-only PKCS#8 PEM (< 256B, never ~4.9KB expanded key)
        seed_p = save_private_key(kp, tmp_path / f"{alg}.seed", raw_seed=True)
        pem_p = save_private_key(kp, tmp_path / f"{alg}.pem", raw_seed=False)
        pub_pem_p = save_public_key(kp, tmp_path / f"{alg}.pub.pem", raw_bytes=False)
        pub_raw_p = save_public_key(kp, tmp_path / f"{alg}.pub", raw_bytes=True)

        assert seed_p.read_bytes().__len__() == 32
        assert len(pem_p.read_bytes()) < 256
        assert len(pub_raw_p.read_bytes()) == pub_len

        kp_from_seed = load_private_key(seed_p, alg=alg)
        kp_from_pem = load_private_key(pem_p)
        assert kp_from_seed.key_id == kp.key_id
        assert kp_from_pem.key_id == kp.key_id
        assert kp_from_seed.public_bytes == kp.public_bytes
        assert kp_from_pem.public_bytes == kp.public_bytes

        pub_from_pem = load_public_key(pub_pem_p)
        pub_from_raw = load_public_key(pub_raw_p)
        assert pub_from_pem.key_id == kp.key_id
        assert pub_from_raw.key_id == kp.key_id

        payload = b"canonical-manifest-bytes"
        ctx = b"starbody.test.context"
        signed = sign_payload(payload, kp_from_seed, context=ctx, alg=alg)
        assert len(signed["signature"]) == sig_len
        verified = verify_payload(payload, signed["signature"], pub_from_pem, context=ctx, alg=alg)
        assert verified.key_id == kp.key_id

        # Wrong context & malformed signature length must both raise StarbodySignatureError
        with pytest.raises(StarbodySignatureError):
            verify_payload(payload, signed["signature"], pub_from_pem, context=b"wrong.ctx", alg=alg)
        with pytest.raises(StarbodySignatureError):
            verify_payload(payload, signed["signature"][:-1], pub_from_pem, context=ctx, alg=alg)

    # Regression guard: raw 32-byte Ed25519 public keys starting with byte 0x7b ('{') must not be misread as JSON
    brace_raw = b"{" + bytes(range(1, 32))
    brace_p = tmp_path / "brace_ed25519.pub"
    brace_p.write_bytes(brace_raw)
    loaded_brace = load_public_key(brace_p, alg="ed25519")
    assert loaded_brace.alg == "ed25519" and loaded_brace.raw_bytes == brace_raw


def test_runtime_probe_and_mldsa_py_verify_fallback(tmp_path: Path, reset_crypto_probe) -> None:
    native_probe = probe_pqc_backend(force_refresh=True)
    if not native_probe["can_sign"]:
        pytest.skip("Native ML-DSA keygen unavailable to prepare test bundle")

    manifest, tensors, receipt = _sample_manifest_and_tensors()
    kp87 = generate_keypair("ml-dsa-87")
    kp65 = generate_keypair("ml-dsa-65")
    pub87_pem = save_public_key(kp87, tmp_path / "mldsa87.pub.pem")
    pub87_raw = save_public_key(kp87, tmp_path / "mldsa87.pub", raw_bytes=True)
    pub65_pem = save_public_key(kp65, tmp_path / "mldsa65.pub.pem")

    cart87 = tmp_path / "cat5.starbody"
    cart65 = tmp_path / "cat3.starbody"
    compile_cartridge(cart87, manifest, tensors, receipt, signing_key=kp87, signing_profile="cnsa-2.0")
    compile_cartridge(cart65, manifest, tensors, receipt, signing_key=kp65, signing_profile="pqc-cat3")

    # Disable cryptography ML-DSA -> signing/keygen MUST raise StarbodyCryptoBackendError
    scrypto._FORCE_DISABLE_CRYPTOGRAPHY_MLDSA = True
    fallback_probe = probe_pqc_backend(force_refresh=True)
    assert fallback_probe["can_sign"] is False

    with pytest.raises(StarbodyCryptoBackendError):
        generate_keypair("ml-dsa-87")
    with pytest.raises(StarbodyCryptoBackendError):
        sign_payload(b"hello", kp87, context=b"ctx")

    if importlib.util.find_spec("mldsa") is not None:
        assert fallback_probe["backend"] == "mldsa-py"

    if fallback_probe["backend"] == "mldsa-py":
        assert fallback_probe["can_verify"] is True
        v87_pem = verify_cartridge(cart87, public_key=pub87_pem, require_signature=True, policy="cnsa-2.0")
        v87_raw = verify_cartridge(cart87, public_key=pub87_raw, require_signature=True, policy="cnsa-2.0")
        v65_pem = verify_cartridge(cart65, public_key=pub65_pem, require_signature=True, policy="pqc-cat3")
        assert v87_pem.signature_valid is True
        assert v87_raw.signature_valid is True
        assert v65_pem.signature_valid is True
    else:
        assert fallback_probe["backend"] == "none"

    # Disable both native cryptography AND mldsa-py -> verification MUST fail with StarbodyCryptoBackendError
    scrypto._FORCE_DISABLE_MLDSA_PY = True
    none_probe = probe_pqc_backend(force_refresh=True)
    assert none_probe == {"backend": "none", "can_sign": False, "can_verify": False, "algorithms": ["ed25519"]}
    with pytest.raises(StarbodyCryptoBackendError):
        verify_cartridge(cart87, public_key=pub87_raw, require_signature=True, policy="cnsa-2.0")


def test_v2_cartridge_profiles_raw_manifest_signing_and_no_seed_leak(tmp_path: Path) -> None:
    if not probe_pqc_backend(force_refresh=True)["can_sign"]:
        pytest.skip("Native ML-DSA signing unavailable")

    manifest, tensors, receipt = _sample_manifest_and_tensors()
    hyb = generate_hybrid_keypair()
    kp87 = hyb.ml_dsa_87
    kp65 = generate_keypair("ml-dsa-65")
    kped = hyb.ed25519

    # Ensure compile defaults to hybrid-cnsa-2.0 when HybridKeypair passed
    cart_hyb = tmp_path / "hyb.starbody"
    compile_cartridge(cart_hyb, manifest, tensors, receipt, signing_key=hyb, ledger_path=LEDGER_78_PATH)
    res = verify_cartridge(cart_hyb, public_key=hyb.public_key_map(), require_signature=True, policy="hybrid-cnsa-2.0")
    assert res.format_version == "2.0.0"
    assert res.signing_profile == "hybrid-cnsa-2.0"
    assert res.signature_present is True and res.signature_valid is True
    assert res.verified_algorithms == ["ml-dsa-87", "ed25519"]
    expected_entries = len(json.loads(LEDGER_78_PATH.read_text(encoding="utf-8")))
    assert expected_entries >= 89
    assert res.ledger_entry_index == expected_entries
    assert len(res.ledger_head_sha384) == 96

    # Inspect raw ZIP structure & assert zero private key / seed leakage anywhere in archive
    seed87_hex = kp87.seed_bytes_raw().hex().encode("ascii")
    seeded_hex = kped.seed_bytes_raw().hex().encode("ascii")
    with zipfile.ZipFile(cart_hyb, "r") as zf:
        names = set(zf.namelist())
        assert "manifest.json" in names
        assert "signatures.json" in names
        assert f"signatures/ml-dsa-87_{kp87.key_id}.sig" in names
        assert f"signatures/ed25519_{kped.key_id}.sig" in names
        assert "signature.ed25519" not in names

        raw_manifest = zf.read("manifest.json")
        m_obj = json.loads(raw_manifest.decode("utf-8"))
        # Strictly signature-free manifest.json
        assert "signatures" not in m_obj
        assert "signature_present" not in m_obj
        assert m_obj["signing_policy"]["context"] == "starbody.cartridge.v2.hybrid-ed25519-ml-dsa-87"
        assert m_obj["integrity"]["primary_hash_alg"] == "sha384"

        for member in names:
            blob = zf.read(member)
            assert kp87.seed_bytes_raw() not in blob
            assert kped.seed_bytes_raw() not in blob
            assert seed87_hex not in blob
            assert seeded_hex not in blob
            assert b"BEGIN PRIVATE KEY" not in blob

    # Formatting / whitespace edit inside manifest.json without re-signing MUST fail (raw bytes are signed)
    reformatted_cart = tmp_path / "reformatted_unsig.starbody"
    pretty_manifest = json.dumps(json.loads(raw_manifest), indent=2, sort_keys=True).encode("utf-8")
    with zipfile.ZipFile(cart_hyb, "r") as zin, zipfile.ZipFile(reformatted_cart, "w") as zout:
        for item in zin.infolist():
            raw = pretty_manifest if item.filename == "manifest.json" else zin.read(item.filename)
            zout.writestr(item.filename, raw)
    with pytest.raises(StarbodySignatureError):
        verify_cartridge(reformatted_cart, public_key=hyb.public_key_map(), require_signature=True)

    # Re-signing exact custom/pretty raw UTF-8 manifest bytes MUST verify WITHOUT canonical re-serialization
    ctx = SIGNING_PROFILES["hybrid-cnsa-2.0"]["context"]
    new_sig87 = sign_payload(pretty_manifest, kp87, context=ctx, alg="ml-dsa-87")["signature"]
    new_siged = sign_payload(pretty_manifest, kped, context=ctx, alg="ed25519")["signature"]
    sigs_env_pretty = strict_json_bytes({
        "manifest_sha384": compute_digests(pretty_manifest)["sha384"],
        "signatures": [
            {"alg": "ml-dsa-87", "key_id": kp87.key_id, "file": f"signatures/ml-dsa-87_{kp87.key_id}.sig"},
            {"alg": "ed25519", "key_id": kped.key_id, "file": f"signatures/ed25519_{kped.key_id}.sig"},
        ],
    })
    resigned_pretty_cart = tmp_path / "pretty_signed.starbody"
    with zipfile.ZipFile(reformatted_cart, "r") as zin, zipfile.ZipFile(resigned_pretty_cart, "w") as zout:
        for item in zin.infolist():
            fn = item.filename
            if fn == "signatures.json":
                zout.writestr(fn, sigs_env_pretty)
            elif fn.endswith(".sig") and "ml-dsa-87" in fn:
                zout.writestr(fn, new_sig87)
            elif fn.endswith(".sig") and "ed25519" in fn:
                zout.writestr(fn, new_siged)
            else:
                zout.writestr(fn, zin.read(fn))
    res_pretty = verify_cartridge(resigned_pretty_cart, public_key=hyb.public_key_map(), require_signature=True, policy="hybrid-cnsa-2.0")
    assert res_pretty.signature_valid is True

    # Other v2 profiles work cleanly
    cart_cat5 = tmp_path / "cat5.starbody"
    compile_cartridge(cart_cat5, manifest, tensors, receipt, signing_key=kp87, signing_profile="cnsa-2.0")
    assert verify_cartridge(cart_cat5, public_key=kp87.public_key, require_signature=True, policy="cnsa-2.0").signature_valid is True

    # CLI inspect with --policy enforcement
    pub87_p = save_public_key(kp87, tmp_path / "cat5_cli.pub.pem")
    assert starbody_cli.main([
        "inspect", str(cart_cat5),
        "--public-key", str(pub87_p),
        "--require-signature",
        "--policy", "cnsa-2.0",
    ]) == 0

    cart_cat3 = tmp_path / "cat3.starbody"
    compile_cartridge(cart_cat3, manifest, tensors, receipt, signing_key=kp65, signing_profile="pqc-cat3")
    assert verify_cartridge(cart_cat3, public_key=kp65.public_key, require_signature=True, policy="pqc-cat3").signature_valid is True


def test_v2_security_defenses_downgrade_nan_smuggling_and_context_replay(tmp_path: Path) -> None:
    if not probe_pqc_backend(force_refresh=True)["can_sign"]:
        pytest.skip("Native ML-DSA signing unavailable")

    manifest, tensors, receipt = _sample_manifest_and_tensors()
    hyb = generate_hybrid_keypair()
    kp65 = generate_keypair("ml-dsa-65")

    # 1. NaN / Infinity rejected at compile time & verify time
    bad_manifest = dict(manifest, bad_val=float("nan"))
    with pytest.raises(StarbodyIntegrityError):
        compile_cartridge(tmp_path / "nan.starbody", bad_manifest, tensors, receipt, signing_key=hyb)

    cart_hyb = tmp_path / "hyb.starbody"
    compile_cartridge(cart_hyb, manifest, tensors, receipt, signing_key=hyb, signing_profile="hybrid-cnsa-2.0")
    cart_cat3 = tmp_path / "cat3.starbody"
    compile_cartridge(cart_cat3, manifest, tensors, receipt, signing_key=kp65, signing_profile="pqc-cat3")
    cart_v1 = tmp_path / "legacy_v1.starbody"
    compile_cartridge(cart_v1, dict(manifest, format_version="starbody.v1"), tensors, receipt, signing_key=hyb.ed25519)

    # Inject raw JSON `NaN` inside receipt.json -> verify_cartridge must reject
    nan_receipt_cart = tmp_path / "nan_receipt.starbody"
    with zipfile.ZipFile(cart_cat3, "r") as zin, zipfile.ZipFile(nan_receipt_cart, "w") as zout:
        for item in zin.infolist():
            raw = b'{"x": NaN}' if item.filename == "receipt.json" else zin.read(item.filename)
            zout.writestr(item.filename, raw)
    with pytest.raises(StarbodyIntegrityError, match="non-finite JSON constant"):
        verify_cartridge(nan_receipt_cart)

    # 2. Policy downgrade / cross-profile rejection
    with pytest.raises(StarbodyPolicyError):
        verify_cartridge(cart_cat3, public_key=kp65.public_key, require_signature=True, policy="cnsa-2.0")
    with pytest.raises(StarbodyPolicyError):
        verify_cartridge(cart_v1, public_key=hyb.ed25519.public_key, require_signature=True, policy="cnsa-2.0")

    # 3. Legacy v1 verification still passes without v2 policy
    v1_res = verify_cartridge(cart_v1, public_key=hyb.ed25519.public_key, require_signature=True)
    assert v1_res.format_version == "starbody.v1" and v1_res.signature_valid is True

    # 4. Hybrid downgrade defense: strip ed25519 signature from signatures.json -> StarbodyPolicyError
    stripped_hyb = tmp_path / "stripped_hyb.starbody"
    with zipfile.ZipFile(cart_hyb, "r") as zin, zipfile.ZipFile(stripped_hyb, "w") as zout:
        sigs_obj = json.loads(zin.read("signatures.json").decode("utf-8"))
        sigs_obj["signatures"] = [s for s in sigs_obj["signatures"] if s["alg"] == "ml-dsa-87"]
        for item in zin.infolist():
            if item.filename == "signatures.json":
                zout.writestr(item.filename, strict_json_bytes(sigs_obj))
            elif "ed25519" in item.filename and item.filename.endswith(".sig"):
                continue
            else:
                zout.writestr(item.filename, zin.read(item.filename))
    with pytest.raises(StarbodyPolicyError):
        verify_cartridge(stripped_hyb, public_key=hyb.public_key_map(), require_signature=False)

    # 5. Tampered signing_policy inside manifest -> StarbodyPolicyError
    tampered_policy_cart = tmp_path / "tampered_policy.starbody"
    with zipfile.ZipFile(cart_hyb, "r") as zin, zipfile.ZipFile(tampered_policy_cart, "w") as zout:
        m_obj = json.loads(zin.read("manifest.json").decode("utf-8"))
        m_obj["signing_policy"]["required_algs"] = ["ed25519"]
        for item in zin.infolist():
            zout.writestr(item.filename, strict_json_bytes(m_obj) if item.filename == "manifest.json" else zin.read(item.filename))
    with pytest.raises(StarbodyPolicyError):
        verify_cartridge(tampered_policy_cart)

    # 6. Cross-profile context replay defense: sign `cnsa-2.0` manifest bytes using `hybrid-cnsa-2.0` domain separator
    cross_ctx_cart = tmp_path / "cross_ctx.starbody"
    kp87 = generate_keypair("ml-dsa-87")
    compile_cartridge(cross_ctx_cart, manifest, tensors, receipt, signing_key=kp87, signing_profile="cnsa-2.0")
    replayed_cart = tmp_path / "replayed.starbody"
    with zipfile.ZipFile(cross_ctx_cart, "r") as zin, zipfile.ZipFile(replayed_cart, "w") as zout:
        m_bytes = zin.read("manifest.json")
        wrong_ctx_sig = sign_payload(m_bytes, kp87, context=SIGNING_PROFILES["hybrid-cnsa-2.0"]["context"], alg="ml-dsa-87")["signature"]
        for item in zin.infolist():
            if item.filename.startswith("signatures/") and item.filename.endswith(".sig"):
                zout.writestr(item.filename, wrong_ctx_sig)
            else:
                zout.writestr(item.filename, zin.read(item.filename))
    with pytest.raises(StarbodySignatureError):
        verify_cartridge(replayed_cart, public_key=kp87.public_key, require_signature=True)

    # 7. Unreferenced `.sig` smuggling & legacy `signature.ed25519` inside v2
    smuggled_sig_cart = tmp_path / "smuggled_sig.starbody"
    with zipfile.ZipFile(cart_cat3, "r") as zin, zipfile.ZipFile(smuggled_sig_cart, "w") as zout:
        for item in zin.infolist():
            zout.writestr(item.filename, zin.read(item.filename))
        zout.writestr("signatures/extra_rogue.sig", b"rogue")
    with pytest.raises(StarbodyIntegrityError, match="Unreferenced"):
        verify_cartridge(smuggled_sig_cart)

    legacy_in_v2_cart = tmp_path / "legacy_in_v2.starbody"
    with zipfile.ZipFile(cart_cat3, "r") as zin, zipfile.ZipFile(legacy_in_v2_cart, "w") as zout:
        for item in zin.infolist():
            zout.writestr(item.filename, zin.read(item.filename))
        zout.writestr("signature.ed25519", b"\x00" * 64)
    with pytest.raises(StarbodyPolicyError, match="signature.ed25519"):
        verify_cartridge(legacy_in_v2_cart)


def test_ledger_78_chain_mldsa87_checkpoint_and_cli_roundtrip(tmp_path: Path) -> None:
    # 1. Verify unbroken real ledger READ-ONLY without mutating it
    before_bytes = LEDGER_78_PATH.read_bytes()
    expected_entries = len(json.loads(before_bytes.decode("utf-8")))
    assert expected_entries >= 89
    ledger = StarbodyLedger(LEDGER_78_PATH)
    status = ledger.verify_chain()
    assert status["chain_ok"] is True
    assert status["num_entries"] == expected_entries
    assert status["head_index"] == expected_entries
    assert len(status["head_sha256"]) == 64
    assert len(status["head_sha384"]) == 96
    assert len(status["chain_cumulative_sha384"]) == 96
    assert LEDGER_78_PATH.read_bytes() == before_bytes

    if not probe_pqc_backend(force_refresh=True)["can_sign"]:
        pytest.skip("Native ML-DSA signing unavailable")

    # 2. Detached ML-DSA-87 ledger checkpoint sealing on tmp_path copy
    tmp_ledger = tmp_path / "ledger_copy.json"
    shutil.copy2(LEDGER_78_PATH, tmp_ledger)
    kp87 = generate_keypair("ml-dsa-87")
    cp_path = tmp_path / "ledger.checkpoint.json"
    env = seal_ledger_checkpoint(tmp_ledger, kp87, output_path=cp_path)
    assert env["checkpoint"]["context"] == LEDGER_CHECKPOINT_CONTEXT.decode("ascii")
    assert env["checkpoint"]["entry_count"] == expected_entries

    ver = verify_ledger_checkpoint(tmp_ledger, cp_path, kp87.public_key)
    assert ver["checkpoint_valid"] is True and ver["entry_count"] == expected_entries

    # Reject wrong-key, wrong-context, tampered entry_count, and stale post-append ledger
    other_kp87 = generate_keypair("ml-dsa-87")
    with pytest.raises(StarbodySignatureError):
        verify_ledger_checkpoint(tmp_ledger, cp_path, other_kp87.public_key)

    tampered_cp = json.loads(cp_path.read_text(encoding="utf-8"))
    tampered_cp["checkpoint"]["entry_count"] = expected_entries + 1
    with pytest.raises(StarbodySignatureError):
        verify_ledger_checkpoint(tmp_ledger, tampered_cp, kp87.public_key)

    # Append qualifying SEALED_PREDICTION + RUN_VERDICT on tmp_path copy ->
    # old checkpoint MUST reject mismatch, while DriveExperimentVault & StarbodyLedger verify!
    vault = DriveExperimentVault(local_fallback_dir=str(tmp_path))
    vault.ledger_path = tmp_ledger
    _ = vault.append_ledger_entry(
        "SEALED_PREDICTION",
        "TEST_PQC_V86",
        {
            "hypotheses": {"H1": "Test v2 ledger append"},
            "thresholds": {"min_score": 0.5},
            "runner_sha256": "ab" * 32,
        },
    )
    head_next = vault.append_ledger_entry(
        "RUN_VERDICT",
        "TEST_PQC_V86",
        {"overall_study_verdict": "PASS", "hypothesis_results": {"H1": "PASS"}, "pqc": True},
    )
    assert len(head_next) == 64
    assert vault.verify_ledger_chain() is True
    assert StarbodyLedger(tmp_ledger).verify_chain()["num_entries"] == expected_entries + 2

    with pytest.raises(StarbodyIntegrityError, match="does not match current ledger state"):
        verify_ledger_checkpoint(tmp_ledger, cp_path, kp87.public_key)

    # 3. End-to-end CLI commands: keygen (--alg + --raw-seed), ledger verify & seal
    key_dir = tmp_path / "cli_keys"
    assert starbody_cli.main(["keygen", "--alg", "ml-dsa-87", "--raw-seed", "--out-dir", str(key_dir)]) == 0
    assert (key_dir / "starbody_mldsa87.seed").exists()
    assert len((key_dir / "starbody_mldsa87.seed").read_bytes()) == 32
    assert (key_dir / "starbody_mldsa87.pub.pem").exists()

    cp_cli = tmp_path / "cli_checkpoint.json"
    assert starbody_cli.main(["ledger", "verify", "--ledger", str(tmp_ledger)]) == 0
    assert starbody_cli.main([
        "ledger", "seal",
        "--ledger", str(tmp_ledger),
        "--signing-key", str(key_dir / "starbody_mldsa87.seed"),
        "--output", str(cp_cli),
    ]) == 0
    assert starbody_cli.main([
        "ledger", "verify",
        "--ledger", str(tmp_ledger),
        "--checkpoint", str(cp_cli),
        "--public-key", str(key_dir / "starbody_mldsa87.pub.pem"),
    ]) == 0

    # Verify original 78-entry ledger is completely untouched
    assert LEDGER_78_PATH.read_bytes() == before_bytes


def test_studio_v20_pqc_upload_migrate_and_path_traversal_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    if importlib.util.find_spec("starbody_studio_server") is None:
        pytest.skip("starbody_studio_server unavailable in standalone starbody-core")
    if not probe_pqc_backend(force_refresh=True)["can_sign"]:
        pytest.skip("Native ML-DSA signing unavailable")

    import base64
    from fastapi.testclient import TestClient
    import starbody_studio_server as srv

    vault_dir = tmp_path / "studio_vault"
    vault_dir.mkdir(parents=True, exist_ok=True)
    ledger_copy = vault_dir / "ledger_smp_v1.json"
    shutil.copy2(LEDGER_78_PATH, ledger_copy)
    monkeypatch.setattr(srv, "VAULT_DIR", vault_dir)
    monkeypatch.setattr(srv, "LEDGER_PATH", ledger_copy)
    monkeypatch.setitem(srv._WORKER_STATE, "last_compiled_cartridge", None)
    monkeypatch.setitem(srv._WORKER_STATE, "uploaded_cartridge", None)

    with TestClient(srv.app) as client:
        # 1. Catalog exposes PQC v2.0.0 runtime capability & ledger head #78
        cat_resp = client.get("/api/controllers/catalog")
        assert cat_resp.status_code == 200
        cat = cat_resp.json()
        assert cat["crypto_v2_supported"] is True
        assert cat["pqc_backend"]["can_sign"] is True
        assert cat["ledger_head"]["ledger_entry_index"] == 85

        # 2. COMPILE_CARTRIDGE emits a Hybrid CNSA 2.0 v2.0.0 archive signed by PQC keys
        cmp_out = tmp_path / "studio_pqc.starbody"
        cmp_resp = client.post(
            "/api/worker/command",
            json={"command": "COMPILE_CARTRIDGE", "params": {"output_path": str(cmp_out)}},
        )
        assert cmp_resp.status_code == 200, cmp_resp.text
        assert cmp_out.exists()
        assert (vault_dir / "keys" / "starbody_hybrid_pub.json").exists()

        # 3. Upload + verify v2.0.0 hybrid signature under strict policy="hybrid-cnsa-2.0"
        b64_cart = base64.b64encode(cmp_out.read_bytes()).decode("ascii")
        up_resp = client.post(
            "/api/cartridge/upload",
            json={
                "filename": "studio_pqc.starbody",
                "content_b64": b64_cart,
                "require_signature": True,
                "policy": "hybrid-cnsa-2.0",
            },
        )
        assert up_resp.status_code == 200, up_resp.text
        up_cart = up_resp.json()["cartridge"]
        assert up_cart["format_version"] == "2.0.0"
        assert up_cart["signing_profile"] == "hybrid-cnsa-2.0"
        assert up_cart["signature_present"] is True
        assert up_cart["signature_valid"] is True
        assert up_cart["verified_algorithms"] == ["ml-dsa-87", "ed25519"]
        assert len(up_cart["manifest_sha384"]) == 96

        # 4. Publish to Studio registry enforcing policy="hybrid-cnsa-2.0"
        pub_resp = client.post(
            "/api/registry/publish",
            json={
                "name": "pqc_studio_policy",
                "tag": "v2",
                "cartridge_path": str(cmp_out),
                "require_signature": True,
                "policy": "hybrid-cnsa-2.0",
            },
        )
        assert pub_resp.status_code == 200, pub_resp.text
        entry = pub_resp.json()["entry"]
        assert entry["format_version"] == "2.0.0"
        assert entry["signing_profile"] == "hybrid-cnsa-2.0"
        assert entry["verified_algorithms"] == ["ml-dsa-87", "ed25519"]

        # 5. Path-traversal guard on /api/cartridge/migrate blocks "../../evil.starbody" escape
        mig_resp = client.post(
            "/api/cartridge/migrate",
            json={"simulate_gauge_shift": True, "output_name": "../../evil.starbody"},
        )
        assert mig_resp.status_code == 200, mig_resp.text
        out_p = Path(mig_resp.json()["output_path"]).resolve()
        assert out_p.parent == vault_dir.resolve()
        assert not (tmp_path / "evil.starbody").exists()
        assert not (vault_dir.parent.parent / "evil.starbody").exists()


def test_encrypted_seed_pems_context_bounds_verify_before_decompress_and_exact_sig_set(
    tmp_path: Path,
) -> None:
    if not probe_pqc_backend(force_refresh=True)["can_sign"]:
        pytest.skip("Native ML-DSA signing unavailable")

    manifest, tensors, receipt = _sample_manifest_and_tensors()

    # 1. Passphrase-encrypted seed-only PEM roundtrip + failure modes + 384-bit fingerprint
    for alg in ("ml-dsa-87", "ml-dsa-65", "ed25519"):
        kp = generate_keypair(alg)
        assert len(kp.fingerprint_sha384) == 96
        assert kp.fingerprint_sha384.startswith(kp.key_id)

        enc_p = save_private_key(kp, tmp_path / f"{alg}_enc.pem", passphrase="strong-secret-passphrase")
        assert len(enc_p.read_bytes()) < 640
        loaded_ok = load_private_key(enc_p, passphrase="strong-secret-passphrase")
        assert loaded_ok.key_id == kp.key_id
        assert loaded_ok.fingerprint_sha384 == kp.fingerprint_sha384

        with pytest.raises(StarbodyCryptoBackendError):
            load_private_key(enc_p, passphrase="wrong-password")
        with pytest.raises(ValueError):
            save_private_key(kp, tmp_path / f"{alg}.seed", raw_seed=True, passphrase="abc")

    # 2. Strict domain-separation context bounds (>255 bytes or NUL in Ed25519 context rejected)
    ed_kp = generate_keypair("ed25519")
    pq_kp = generate_keypair("ml-dsa-87")
    with pytest.raises(StarbodyPolicyError, match="NUL"):
        sign_payload(b"msg", ed_kp, context=b"bad\x00ctx")
    with pytest.raises(StarbodyPolicyError, match="255"):
        sign_payload(b"msg", pq_kp, context=b"a" * 256)

    # 3. Verify-before-decompress: corrupted tensor digest + forged sig -> MUST raise SignatureError first
    good_cart = tmp_path / "good.starbody"
    stranger = generate_keypair("ml-dsa-87")
    compile_cartridge(good_cart, manifest, tensors, receipt, signing_key=pq_kp, signing_profile="cnsa-2.0")

    ver_ok = verify_cartridge(good_cart, public_key=pq_kp.public_key, require_signature=True)
    assert ver_ok.verification_receipt()["signer_key_fingerprints"]["ml-dsa-87"] == pq_kp.fingerprint_sha384

    bad_tensors_cart = tmp_path / "bad_tensors_first.starbody"
    with zipfile.ZipFile(good_cart, "r") as src_z, zipfile.ZipFile(bad_tensors_cart, "w") as dst_z:
        for item in src_z.infolist():
            data = b"CORRUPT_TENSOR_STREAM" if item.filename == "tensors.safetensors" else src_z.read(item.filename)
            dst_z.writestr(item.filename, data)
    with pytest.raises(StarbodySignatureError):
        verify_cartridge(bad_tensors_cart, public_key=stranger.public_key, require_signature=True)

    # Oversized tensor stream blocked cleanly via max_tensors_bytes
    with pytest.raises(StarbodyIntegrityError, match="zip bomb"):
        verify_cartridge(good_cart, public_key=pq_kp.public_key, require_signature=True, max_tensors_bytes=32)

    # 4. Extra unverified algorithm in signatures.json MUST be rejected fail-closed
    extra_sig_cart = tmp_path / "extra_sig.starbody"
    extra_sig_bytes = sign_payload(
        ver_ok.manifest and zipfile.ZipFile(good_cart).read("manifest.json"),
        ed_kp,
        context=SIGNING_PROFILES["cnsa-2.0"]["context"],
        alg="ed25519",
    )["signature"]
    with zipfile.ZipFile(good_cart, "r") as src_z, zipfile.ZipFile(extra_sig_cart, "w") as dst_z:
        for item in src_z.infolist():
            data = src_z.read(item.filename)
            if item.filename == "signatures.json":
                s_obj = json.loads(data.decode("utf-8"))
                s_obj["signatures"].append(
                    {"alg": "ed25519", "key_id": ed_kp.key_id, "file": f"signatures/ed25519_{ed_kp.key_id}.sig"}
                )
                data = strict_json_bytes(s_obj)
            dst_z.writestr(item.filename, data)
        dst_z.writestr(f"signatures/ed25519_{ed_kp.key_id}.sig", extra_sig_bytes)
    with pytest.raises(StarbodyPolicyError, match="Unexpected extra signature"):
        verify_cartridge(extra_sig_cart, public_key=pq_kp.public_key, require_signature=True)


def test_load_private_key_32byte_seed_starting_with_brace(tmp_path: Path) -> None:
    seed_brace = b"{\xe9" + b"\x11" * 30
    seed_ws_brace = b" {\xe9" + b"\x22" * 29
    assert len(seed_brace) == 32 and len(seed_ws_brace) == 32

    ed_seed_path = tmp_path / "starbody_ed25519.seed"
    ed_seed_path.write_bytes(seed_brace)
    ed_kp = load_private_key(ed_seed_path)
    assert ed_kp.alg == "ed25519" and ed_kp.seed_bytes_raw() == seed_brace

    ed_ws_path = tmp_path / "starbody_ed25519_ws.seed"
    ed_ws_path.write_bytes(seed_ws_brace)
    ed_ws_kp = load_private_key(ed_ws_path)
    assert ed_ws_kp.alg == "ed25519" and ed_ws_kp.seed_bytes_raw() == seed_ws_brace

    if probe_pqc_backend(force_refresh=True)["can_sign"]:
        pq_seed_path = tmp_path / "starbody_mldsa87.seed"
        pq_seed_path.write_bytes(seed_brace)
        pq_kp = load_private_key(pq_seed_path)
        assert pq_kp.alg == "ml-dsa-87" and pq_kp.seed_bytes_raw() == seed_brace

    bad_json_bytes = b'{"bad":"json_descriptor_32byte"}'
    assert len(bad_json_bytes) == 32
    bad_json_path = tmp_path / "starbody_hybrid.json"
    bad_json_path.write_bytes(bad_json_bytes)
    with pytest.raises(StarbodyIntegrityError):
        load_private_key(bad_json_path)


