"""
Tests for Local Pinned Trust Store (`starbody.trust_store.v1`), Key Revocation,
and Auditable Load-Time Verification Receipts across verify/apply/serve/CLI.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Tuple

try:
    import fastapi  # noqa: F401
    from starlette.testclient import TestClient
except ImportError:
    TestClient = None  # type: ignore[assignment]
import pytest
import torch
import torch.nn as nn

from starbody.cartridge import apply_cartridge, compile_cartridge, verify_cartridge
from starbody.crypto import (
    StarbodyIntegrityError,
    StarbodyKeyRevokedError,
    StarbodyPolicyError,
    StarbodySignatureError,
    StarbodyTrustStore,
    generate_hybrid_keypair,
    generate_keypair,
    probe_pqc_backend,
    save_private_key,
    save_public_key,
)
from starbody.serve import StarbodyServingRuntime, create_serving_app
import starbody_cli


class _MiniBlock(nn.Module):
    def __init__(self, d_model: int = 16) -> None:
        super().__init__()
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, None]:
        return (x + 0.1 * self.proj(x), None)


class _MiniLM(nn.Module):
    def __init__(self, d_model: int = 16) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_MiniBlock(d_model)])
        self.head = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.model.layers[0](x)
        return self.head(h)


def _sample_cartridge_inputs(d_model: int = 16) -> tuple[dict, dict, dict]:
    q, _ = torch.linalg.qr(torch.randn(d_model, 2, dtype=torch.float64))
    u = q.to(torch.float32).contiguous()
    skew = torch.zeros((2, 2), dtype=torch.float32)
    skew[0, 1], skew[1, 0] = 0.5, -0.5
    tensors = {"layer_0.u_parallel": u, "layer_0.a_skew": skew}
    manifest = {
        "model_name": "MiniLM",
        "d_model": d_model,
        "hook_path": "model.layers",
        "layer_indices": [0],
        "rank_k": 2,
        "intervention": "geodesic_so_k",
        "recommended_dose_s": 0.25,
        "s_cert_ceiling": 0.80,
    }
    receipt = {"overall_study_verdict": "PASS"}
    return manifest, tensors, receipt


def test_trust_store_roundtrip_tamper_and_revocation(tmp_path: Path) -> None:
    kp = generate_keypair("ed25519")
    store_path = tmp_path / "trust_store.json"

    ts = StarbodyTrustStore()
    added = ts.add_key(kp.public_key, issuer="neuroratio-release", notes="offline root")
    assert len(added) == 1
    assert added[0].alg == "ed25519"
    assert added[0].key_id == kp.key_id
    assert added[0].status == "active"

    ts.save(store_path)
    reloaded = StarbodyTrustStore.load(store_path)
    lk, entry = reloaded.resolve_active_key("ed25519", kp.key_id)
    assert lk.key_id == kp.key_id
    assert entry.issuer == "neuroratio-release"

    # Unpinned key fails closed
    unpinned = generate_keypair("ed25519")
    with pytest.raises(StarbodySignatureError, match="not pinned"):
        reloaded.resolve_active_key("ed25519", unpinned.key_id)

    # Tampered key_id inside trust_store.json fails closed
    tampered_data = json.loads(store_path.read_text(encoding="utf-8"))
    tampered_data["keys"][0]["key_id"] = "0000000000000000"
    tampered_path = tmp_path / "tampered_store.json"
    tampered_path.write_text(json.dumps(tampered_data), encoding="utf-8")
    with pytest.raises(StarbodyIntegrityError, match="tamper detected"):
        StarbodyTrustStore.load(tampered_path)

    # Revoking key rejects subsequent resolution with StarbodyKeyRevokedError
    revoked = reloaded.revoke_key(kp.key_id, reason="key rotation Q4")
    assert len(revoked) == 1
    assert revoked[0].status == "revoked"
    reloaded.save(store_path)

    ts2 = StarbodyTrustStore.load(store_path)
    with pytest.raises(StarbodyKeyRevokedError, match="revoked"):
        ts2.resolve_active_key("ed25519", kp.key_id)


def test_verify_cartridge_trust_store_enforcement_and_receipts(tmp_path: Path) -> None:
    manifest, tensors, receipt = _sample_cartridge_inputs()
    trusted_kp = generate_keypair("ed25519")
    stranger_kp = generate_keypair("ed25519")

    ts = StarbodyTrustStore()
    ts.add_key(trusted_kp.public_key, issuer="neuroratio-ci")

    signed_path = compile_cartridge(
        tmp_path / "trusted.starbody",
        manifest,
        tensors,
        receipt,
        signing_key=trusted_kp,
    )
    stranger_path = compile_cartridge(
        tmp_path / "stranger.starbody",
        manifest,
        tensors,
        receipt,
        signing_key=stranger_kp,
    )
    unsigned_path = compile_cartridge(
        tmp_path / "unsigned.starbody",
        manifest,
        tensors,
        receipt,
        signing_key=None,
    )

    # Reject passing both public_key and trust_store
    with pytest.raises(StarbodyPolicyError, match="not both"):
        verify_cartridge(signed_path, public_key=trusted_kp.public_key, trust_store=ts)

    # Reject unsigned or unpinned cartridge when trust_store is supplied
    with pytest.raises(StarbodySignatureError, match="unsigned"):
        verify_cartridge(unsigned_path, trust_store=ts)
    with pytest.raises(StarbodySignatureError, match="not pinned"):
        verify_cartridge(stranger_path, trust_store=ts)

    # Active pinned key passes and populates issuer + receipt line
    ver = verify_cartridge(signed_path, trust_store=ts)
    assert ver.signature_valid is True
    assert ver.trust_store_used is True
    assert ver.zero_pickle is True
    assert ver.verified_issuers == {"ed25519": "neuroratio-ci"}

    rec = ver.verification_receipt()
    assert rec["status"] == "VERIFIED"
    assert rec["serialization_format"] == "safetensors"
    assert rec["zero_pickle"] is True
    assert rec["signer_key_ids"] == {"ed25519": trusted_kp.key_id}
    assert rec["verified_issuers"] == {"ed25519": "neuroratio-ci"}

    line = ver.format_receipt_line()
    assert line.startswith("VERIFIED | v2.0.0 | profile=ed25519-v2 |")
    assert f"keys=ed25519:{trusted_kp.key_id}" in line
    assert "issuer=neuroratio-ci" in line
    assert "format=safetensors (0 pickle)" in line

    # Revoking key rejects verification cleanly
    ts.revoke_key(trusted_kp.key_id, reason="compromised")
    with pytest.raises(StarbodyKeyRevokedError, match="compromised"):
        verify_cartridge(signed_path, trust_store=ts)

    # Hybrid CNSA 2.0 (ML-DSA-87 + Ed25519) when native OpenSSL PQC is present
    if probe_pqc_backend().get("can_sign"):
        hyb = generate_hybrid_keypair()
        ts_hyb = StarbodyTrustStore()
        ts_hyb.add_key(hyb.public_key_map(), issuer="neuroratio-cnsa")
        hyb_path = compile_cartridge(
            tmp_path / "hybrid.starbody",
            manifest,
            tensors,
            receipt,
            signing_key=hyb,
            signing_profile="hybrid-cnsa-2.0",
        )
        ver_hyb = verify_cartridge(hyb_path, trust_store=ts_hyb, policy="hybrid-cnsa-2.0")
        assert set(ver_hyb.verified_algorithms) == {"ml-dsa-87", "ed25519"}
        assert ver_hyb.verified_issuers == {
            "ml-dsa-87": "neuroratio-cnsa",
            "ed25519": "neuroratio-cnsa",
        }
        hyb_line = ver_hyb.format_receipt_line()
        assert "profile=hybrid-cnsa-2.0" in hyb_line
        assert f"ml-dsa-87:{hyb.ml_dsa_87.key_id}" in hyb_line


def test_apply_cartridge_and_serve_expose_trust_store_and_receipt(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    manifest, tensors, receipt = _sample_cartridge_inputs()
    kp = generate_keypair("ed25519")
    ts = StarbodyTrustStore()
    ts.add_key(kp.public_key, issuer="neuroratio-prod")
    cart_path = compile_cartridge(tmp_path / "prod.starbody", manifest, tensors, receipt, signing_key=kp)

    model = _MiniLM().eval()
    with caplog.at_level(logging.INFO, logger="starbody.cartridge"):
        handle = apply_cartridge(model, cart_path, dose_s=0.2, guard=False, trust_store=ts)
    try:
        assert handle.verification_receipt["status"] == "VERIFIED"
        assert "issuer=neuroratio-prod" in handle.verification_receipt_line
        assert any("[Starbody Verify] VERIFIED |" in rec.message for rec in caplog.records)
    finally:
        handle.detach()

    rt = StarbodyServingRuntime(_MiniLM().eval(), model_name="MiniLM", dtype="float32")
    store_path = tmp_path / "serve_trust.json"
    ts.save(store_path)

    direct_ver = rt.load_cartridge("prod_direct", cart_path, trust_store=store_path)
    assert direct_ver.verified_issuers == {"ed25519": "neuroratio-prod"}
    assert direct_ver.trust_store_used is True

    if TestClient is not None:
        app = create_serving_app(rt, admin_api_key="test-admin")
        client = TestClient(app)
        client.headers["X-Starbody-Admin-Key"] = "test-admin"

        load_resp = client.post(
            "/v1/starbody/cartridges/load",
            json={"name": "prod", "path": str(cart_path), "trust_store": str(store_path)},
        )
        assert load_resp.status_code == 200
        load_data = load_resp.json()
        assert load_data["verified_issuers"] == {"ed25519": "neuroratio-prod"}
        assert load_data["trust_store_used"] is True
        assert "format=safetensors (0 pickle)" in load_data["verification_receipt_line"]

        list_resp = client.get("/v1/starbody/cartridges")
        assert list_resp.status_code == 200
        items = [c for c in list_resp.json()["cartridges"] if c["name"] == "prod"]
        assert len(items) == 1
        item = items[0]
        assert item["signer_key_ids"] == {"ed25519": kp.key_id}
        assert item["verified_issuers"] == {"ed25519": "neuroratio-prod"}
        assert "VERIFIED |" in item["verification_receipt_line"]


def test_cli_trust_and_verify_end_to_end(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest, tensors, receipt = _sample_cartridge_inputs()
    use_pqc = bool(probe_pqc_backend().get("can_sign"))
    kp = generate_hybrid_keypair() if use_pqc else generate_keypair("ed25519")

    priv_out = save_private_key(kp, tmp_path / "keys" / "issuer.pem")
    pub_out = save_public_key(kp, tmp_path / "keys" / "issuer.pem")
    pub_arg = str(pub_out["keyset"] if isinstance(pub_out, dict) else pub_out)
    cart_path = compile_cartridge(tmp_path / "cli.starbody", manifest, tensors, receipt, signing_key=kp)
    store_path = tmp_path / "trust_store.json"

    assert starbody_cli.main(["trust", "init", "--store", str(store_path)]) == 0
    assert (
        starbody_cli.main(
            [
                "trust",
                "add",
                "--store",
                str(store_path),
                "--public-key",
                pub_arg,
                "--issuer",
                "neuroratio-release",
            ]
        )
        == 0
    )
    capsys.readouterr()

    rc_ok = starbody_cli.main(["verify", str(cart_path), "--trust-store", str(store_path)])
    out_ok = capsys.readouterr().out.strip()
    assert rc_ok == 0
    assert out_ok.startswith("VERIFIED |")
    assert "issuer=neuroratio-release" in out_ok
    assert "format=safetensors (0 pickle)" in out_ok

    assert starbody_cli.main(["trust", "list", "--store", str(store_path)]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert len(listed["keys"]) == (2 if use_pqc else 1)

    revoke_kid = kp.ml_dsa_87.key_id if use_pqc else kp.key_id
    assert (
        starbody_cli.main(
            [
                "trust",
                "revoke",
                "--store",
                str(store_path),
                "--key-id",
                revoke_kid,
                "--reason",
                "decommissioned",
            ]
        )
        == 0
    )
    capsys.readouterr()

    rc_rev = starbody_cli.main(["verify", str(cart_path), "--trust-store", str(store_path)])
    err_rev = capsys.readouterr().err.strip()
    assert rc_rev == 1
    assert "REJECTED | StarbodyKeyRevokedError:" in err_rev
    _ = priv_out


def test_signed_trust_store_root_verification_and_collision_guard(tmp_path: Path) -> None:
    use_pqc = bool(probe_pqc_backend().get("can_sign"))
    root_kp = generate_keypair("ml-dsa-87" if use_pqc else "ed25519")
    pub_kp = generate_keypair("ed25519")
    other_root = generate_keypair("ed25519")

    ts = StarbodyTrustStore()
    added = ts.add_key(pub_kp.public_key, issuer="neuroratio-root-managed")
    assert len(added[0].to_dict()["fingerprint_sha384"]) == 96

    signed_store = tmp_path / "signed_trust_store.json"
    ts.save_signed(signed_store, root_kp)

    loaded_ok = StarbodyTrustStore.load(signed_store, root_public_key=root_kp.public_key)
    assert len(loaded_ok) == 1

    # Wrong root public key must fail closed
    with pytest.raises(StarbodySignatureError):
        StarbodyTrustStore.load(signed_store, root_public_key=other_root.public_key)

    # Unsigned trust store rejected when root_public_key is enforced
    unsigned_store = tmp_path / "unsigned_trust_store.json"
    ts.save(unsigned_store)
    with pytest.raises(StarbodySignatureError, match="root_signature"):
        StarbodyTrustStore.load(unsigned_store, root_public_key=root_kp.public_key)

    # Tampering (e.g., flipping a revoked key back to active) caught by root_signature
    ts.revoke_key(pub_kp.key_id, reason="compromised")
    ts.save_signed(signed_store, root_kp)
    raw = json.loads(signed_store.read_text(encoding="utf-8"))
    raw["keys"][0]["status"] = "active"
    raw["keys"][0]["revoked_at"] = None
    tampered_signed = tmp_path / "tampered_signed_store.json"
    tampered_signed.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(StarbodySignatureError):
        StarbodyTrustStore.load(tampered_signed, root_public_key=root_kp.public_key)

    # Cartridge verify fails closed when trust_store_root_key mismatches
    manifest, tensors, receipt = _sample_cartridge_inputs()
    cart_p = compile_cartridge(tmp_path / "signed_store_cart.starbody", manifest, tensors, receipt, signing_key=pub_kp)
    with pytest.raises(StarbodySignatureError):
        verify_cartridge(cart_p, trust_store=tampered_signed, trust_store_root_key=root_kp.public_key)

