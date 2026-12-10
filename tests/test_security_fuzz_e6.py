"""
E6 Security & Compliance Adversarial Fuzz Suite:
  - Unicode confusable / zero-width / leetspeak human-signer spoofing tests
  - Cross-context signature replay (cartridge vs ledger vs trust-store vs Part 11)
  - Malformed ZIP structural attacks (path traversal, duplicate shadowing, zip bomb, NaN)
  - 20-seed byte-mutation fuzzing across signed `.starbody` v2.0.0 archives
  - Out-of-bounds / malformed domain boundary inputs (space & robotics)
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import zipfile

import pytest
import torch
import torch.nn as nn

from starbody import (
    Part11AuditRecordBuilder,
    RoboticsActionEnvelopeGuard,
    SIGNING_PROFILES,
    SpaceUplinkVerifier,
    StarbodyIntegrityError,
    StarbodyKeypair,
    StarbodySignatureError,
    compile_domain_cartridge,
    ensure_default_pqc_signing_key,
    extract_action_slot_cotangent,
    generate_keypair,
    probe_pqc_backend,
    sign_payload,
    verify_cartridge,
    verify_payload,
)
from starbody.crypto import LEDGER_CHECKPOINT_CONTEXT, TRUST_STORE_CONTEXTS
from starbody.domains import PART11_SIGN_CONTEXT, is_valid_human_identity


def _ortho_tensors() -> dict[str, torch.Tensor]:
    q = torch.eye(32, 4, dtype=torch.float32)
    a = torch.zeros((4, 4), dtype=torch.float32)
    a[0, 1] = 0.25
    a[1, 0] = -0.25
    return {"layer_0.u_parallel": q, "layer_0.a_skew": a}


@pytest.mark.parametrize(
    "spoof",
    [
        "",
        "  ",
        "AI",
        "Bot",
        "\u0410\u0406 Agent",          # Cyrillic АІ Agent
        "\u0410\u0406",                # Cyrillic АІ
        "A\u200bI Bot",                # Zero-width space
        "Dr. \u202eBot",               # RTL override
        "\uff21\uff29",                # Fullwidth ＡＩ
        "\u0392\u03bf\u03c4",          # Greek Βοτ
        "B0T",                         # Leetspeak
        "A.I.",                        # Split-letter skeleton
        "Dr. Gpt4",                    # gpt prefix spoof
        "User\x00Name",                # Control char NUL
    ],
)
def test_e6_unicode_confusable_and_control_spoofs_blocked(spoof: str) -> None:
    assert is_valid_human_identity(spoof) is False


@pytest.mark.parametrize(
    "valid_human",
    [
        "Dr. Elena Vance, MD",
        "Dr. Sofia Alvarez, PhD",
        "José García",
        "César Castro",
        "Dr. Priya Nair",
    ],
)
def test_e6_valid_international_human_names_allowed(valid_human: str) -> None:
    assert is_valid_human_identity(valid_human) is True


def test_e6_cross_context_signature_replay_blocked() -> None:
    pqc = probe_pqc_backend()
    alg = "ml-dsa-87" if pqc.get("can_sign", False) else "ed25519"
    kp = generate_keypair(alg)
    assert isinstance(kp, StarbodyKeypair)

    msg = b'{"manifest_sha384":"deadbeef"}'
    signed_part11 = sign_payload(msg, kp, context=PART11_SIGN_CONTEXT, alg=alg)

    wrong_contexts = [
        SIGNING_PROFILES["cnsa-2.0"]["context"] if alg == "ml-dsa-87" else SIGNING_PROFILES["ed25519-v2"]["context"],
        LEDGER_CHECKPOINT_CONTEXT,
        TRUST_STORE_CONTEXTS[alg],
    ]
    for bad_ctx in wrong_contexts:
        with pytest.raises(StarbodySignatureError):
            verify_payload(
                msg,
                signed_part11["signature"],
                kp.public_key,
                context=bad_ctx,
                alg=alg,
                expected_key_id=kp.key_id,
            )


def test_e6_malformed_zip_and_20_seed_mutation_fuzzing(tmp_path: Path) -> None:
    sk, pk, _, _ = ensure_default_pqc_signing_key(tmp_path / "vault")
    pqc = probe_pqc_backend()
    prof = "hybrid-cnsa-2.0" if pqc.get("can_sign", False) else "ed25519-v2"

    valid_cart = tmp_path / "valid_space.starbody"
    compile_domain_cartridge(
        "space",
        valid_cart,
        {"model_name": "fuzz", "d_model": 32, "hook_path": "model.layers"},
        _ortho_tensors(),
        {"ok": True},
        domain_metadata={
            "spacecraft_id": "FUZZ-1",
            "uplink_sequence_num": 1,
            "dsn_max_bitrate_bps": 2000,
            "mission_phase": "CRUISE",
        },
        signing_key=sk,
        signing_profile=prof,
    )

    # 1. Non-allowlisted / path-traversal ZIP member
    trav_cart = tmp_path / "traversal.starbody"
    with zipfile.ZipFile(valid_cart, "r") as zin, zipfile.ZipFile(trav_cart, "w") as zout:
        for item in zin.infolist():
            zout.writestr(item.filename, zin.read(item.filename))
        zout.writestr("../evil.txt", b"pwned")
    with pytest.raises(StarbodyIntegrityError, match="Forbidden or unexpected archive member"):
        verify_cartridge(trav_cart, public_key=pk, require_signature=True)

    # 2. Duplicate ZIP entry shadowing attack
    dup_cart = tmp_path / "duplicate.starbody"
    with zipfile.ZipFile(valid_cart, "r") as zin, zipfile.ZipFile(dup_cart, "w") as zout:
        for item in zin.infolist():
            zout.writestr(item.filename, zin.read(item.filename))
        zout.writestr("manifest.json", b"{}")
    with pytest.raises(StarbodyIntegrityError, match="Duplicate ZIP member"):
        verify_cartridge(dup_cart, public_key=pk, require_signature=True)

    # 3. Non-finite NaN JSON smuggling
    nan_cart = tmp_path / "nan_manifest.starbody"
    with zipfile.ZipFile(valid_cart, "r") as zin, zipfile.ZipFile(nan_cart, "w") as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "manifest.json":
                obj = json.loads(data.decode("utf-8"))
                obj["nan_trap"] = "REPLACE_NAN"
                data = json.dumps(obj).replace('"REPLACE_NAN"', "NaN").encode("utf-8")
            zout.writestr(item.filename, data)
    with pytest.raises(StarbodyIntegrityError, match="(?i)non-finite JSON|Corrupt JSON"):
        verify_cartridge(nan_cart, public_key=pk, require_signature=True)

    # 4. Bounded decompression cap (zip-bomb limit)
    with pytest.raises(StarbodyIntegrityError, match="exceeds limit"):
        verify_cartridge(valid_cart, public_key=pk, require_signature=True, max_tensors_bytes=32)

    # 5. 20 seeded random single-byte bit-flip mutations across compressed payload bytes
    # (verifies fail-closed rejection on manifest, receipt, tensors, and signature payloads)
    base_bytes = bytearray(valid_cart.read_bytes())
    payload_offsets: list[int] = []
    with zipfile.ZipFile(valid_cart, "r") as zin:
        for info in zin.infolist():
            if info.compress_size > 0:
                start = info.header_offset + 30 + len(info.filename.encode("utf-8")) + len(info.extra)
                payload_offsets.extend(range(start, start + info.compress_size))
    assert payload_offsets
    rng = random.Random(20261210)
    fuzz_path = tmp_path / "fuzzed.starbody"
    for _seed_idx in range(20):
        mutated = bytearray(base_bytes)
        pos = rng.choice(payload_offsets)
        bit = 1 << rng.randrange(0, 8)
        mutated[pos] ^= bit
        fuzz_path.write_bytes(bytes(mutated))
        with pytest.raises(Exception):
            verify_cartridge(fuzz_path, public_key=pk, require_signature=True)


def test_e6_domain_boundary_fuzz_inputs(tmp_path: Path) -> None:
    guard = RoboticsActionEnvelopeGuard()
    for bad_action in ([], [float("inf"), 0.0], [float("-inf"), 0.1], [float("nan"), 0.0]):
        dec = guard.evaluate(bad_action, human_separation_m=2.0, contact_force_n=0.0, e_perp=0.0)
        assert dec.status == "SAFETY_RATED_MONITORED_STOP"

    assert (
        guard.evaluate([0.1, 0.1], human_separation_m=2.0, contact_force_n=0.0, e_perp=float("nan")).status
        == "SAFETY_RATED_MONITORED_STOP"
    )

    sk, pk, _, _ = ensure_default_pqc_signing_key(tmp_path / "vault2")
    pqc = probe_pqc_backend()
    prof = "hybrid-cnsa-2.0" if pqc.get("can_sign", False) else "ed25519-v2"
    bad_seq_cart = tmp_path / "bad_seq.starbody"
    compile_domain_cartridge(
        "space",
        bad_seq_cart,
        {"model_name": "orbiter", "d_model": 32, "hook_path": "model.layers"},
        _ortho_tensors(),
        {"ok": True},
        domain_metadata={
            "spacecraft_id": "CRAFT-X",
            "uplink_sequence_num": "1.5",  # non-integer fuzz
            "dsn_max_bitrate_bps": 2000,
            "mission_phase": "CRUISE",
        },
        signing_key=sk,
        signing_profile=prof,
    )
    verifier = SpaceUplinkVerifier(initial_sequence_num=1)
    audit = verifier.verify_uplink(bad_seq_cart, expected_spacecraft_id="CRAFT-X", public_key=pk)
    assert audit.accepted is False
    assert verifier.last_sequence_for("CRAFT-X") == 1


def test_e4_extract_action_slot_cotangent_unit() -> None:
    class _ToyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([nn.Linear(8, 8, bias=False), nn.Linear(8, 8, bias=False)])
            self.lm_head = nn.Linear(8, 6, bias=False)
            with torch.no_grad():
                for layer in self.model.layers:
                    layer.weight.copy_(torch.eye(8))
                w_head = torch.zeros((6, 8))
                w_head[1, 0] = 3.0
                w_head[4, 2] = 5.0
                self.lm_head.weight.copy_(w_head)

        def forward(self, input_ids: torch.Tensor) -> tuple[torch.Tensor]:
            x = torch.ones((input_ids.shape[0], input_ids.shape[1], 8), dtype=torch.float32)
            for layer in self.model.layers:
                x = layer(x)
            return (self.lm_head(x),)

    m = _ToyModel()
    ids = torch.zeros((1, 3), dtype=torch.long)
    cot = extract_action_slot_cotangent(
        m,
        ids,
        layer_idx=0,
        target_token_ids=[1],
        contrast_token_ids=[4],
        hook_path="model.layers",
    )
    assert cot.shape == (8,)
    assert cot.dtype == torch.float64
    assert cot[0].item() == pytest.approx(3.0, rel=1e-4)
    assert cot[2].item() == pytest.approx(-5.0, rel=1e-4)
    assert all(p.grad is None for p in m.parameters())


def test_e1_e2_e3_colab_runner_disjoint_and_smoke(tmp_path: Path) -> None:
    import subprocess
    import sys
    from experiments.e1_e2_e3_colab.run_e1_e2_e3_colab import assert_all_corpora_strictly_disjoint

    assert_all_corpora_strictly_disjoint()
    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "experiments" / "e1_e2_e3_colab" / "run_e1_e2_e3_colab.py"
    out_dir = tmp_path / "e3_smoke"
    proc = subprocess.run(
        [sys.executable, str(script), "--smoke-cpu", "--e3-only", "--output-dir", str(out_dir)],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[DONE]" in proc.stdout
    rep = json.loads((out_dir / "e1_e2_e3_colab_report.json").read_text(encoding="utf-8"))
    assert rep["e3_composable_and_compact"]["perm_diff_frob"] == 0.0
    assert rep["e3_composable_and_compact"]["compact_cartridge_info"]["under_512kb_cap"] is True
    assert rep["e3_composable_and_compact"]["compact_cartridge_info"]["strict_pqc_audit_passed"] is True
