"""
Starbody 90-Second End-to-End Pitch & Security Proof Demo (Offline / Deterministic).

Demonstrates:
  1. Offline PQC keygen (`hybrid-cnsa-2.0`: ML-DSA-87 + Ed25519, or Ed25519 fallback) & TrustStore pinning.
  2. Packaging a PEFT LoRA adapter (`adapter_model.safetensors` + `adapter_config.json`) in native FP16
     vs. short-axis per-rank int8 (`wrap_peft_lora(..., quantize_int8=True)`).
  3. Fail-closed verification & unwrapping (`unwrap_peft_lora`) with pinned TrustStore + archive SHA-384.
  4. Instant fail-closed blocking of:
     - 1-bit mutation in ZIP Central Directory trailing metadata
     - 1-bit mutation in compressed interior payload
     - revoked publisher key inside local TrustStore
  5. Transversal kernel proofs:
     - Edge/Space persistent monotonic anti-replay across simulated reboot (`MonotonicSequenceGuard`)
     - Healthcare/Pharmacology 21 CFR Part 11 human attestation (`Part11AuditRecordBuilder`) rejecting
       Unicode zero-width / AI spoofs and verifying real human QA sign-off.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Dict, Tuple

from safetensors.torch import load_file as safetensors_load, save_file as safetensors_save
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from starbody import (  # noqa: E402
    MonotonicSequenceGuard,
    Part11AuditRecordBuilder,
    StarbodyIntegrityError,
    StarbodyKeyRevokedError,
    StarbodyPolicyError,
    StarbodySignatureError,
    StarbodyTrustStore,
    compute_digests,
    ensure_default_pqc_signing_key,
    probe_pqc_backend,
    public_key_from_signing_key,
    unwrap_peft_lora,
    verify_cartridge,
    wrap_peft_lora,
)


def _create_synthetic_peft_adapter(adapter_dir: Path) -> Tuple[Path, Dict[str, torch.Tensor]]:
    adapter_dir.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator(device="cpu").manual_seed(20261210)
    tensors: Dict[str, torch.Tensor] = {}
    for li in range(6):
        tensors[f"base_model.model.model.layers.{li}.mlp.down_proj.lora_A.weight"] = (
            0.04 * torch.randn((4, 512), generator=gen, dtype=torch.float32)
        ).to(torch.float16)
        tensors[f"base_model.model.model.layers.{li}.mlp.down_proj.lora_B.weight"] = (
            0.04 * torch.randn((512, 4), generator=gen, dtype=torch.float32)
        ).to(torch.float16)
        tensors[f"base_model.model.model.layers.{li}.self_attn.o_proj.lora_A.weight"] = (
            0.04 * torch.randn((4, 256), generator=gen, dtype=torch.float32)
        ).to(torch.float16)
        tensors[f"base_model.model.model.layers.{li}.self_attn.o_proj.lora_B.weight"] = (
            0.04 * torch.randn((256, 4), generator=gen, dtype=torch.float32)
        ).to(torch.float16)

    safetensors_save(tensors, str(adapter_dir / "adapter_model.safetensors"))
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps(
            {
                "peft_type": "LORA",
                "r": 4,
                "lora_alpha": 8,
                "target_modules": ["down_proj", "o_proj"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return adapter_dir, tensors


def run_pitch_demo(*, adapter_dir: Path | None = None, verbose: bool = True) -> Dict[str, Any]:
    t0 = time.perf_counter()

    def log(msg: str) -> None:
        if verbose:
            print(msg, flush=True)

    with tempfile.TemporaryDirectory(prefix="starbody_pitch_90s_") as tmp:
        work = Path(tmp)
        keys_dir = work / "keys"
        sk, pk, _, _ = ensure_default_pqc_signing_key(keys_dir)
        pub_set = public_key_from_signing_key(sk)
        pqc = probe_pqc_backend()
        can_pqc = bool(pqc.get("can_sign", False))
        sig_profile = "hybrid-cnsa-2.0" if can_pqc else "ed25519-v2"

        store_path = work / "trust_store.json"
        store = StarbodyTrustStore()
        added = store.add_key(
            pub_set,
            issuer="starbody-release-demo",
            notes="Offline pitch demo pinned publisher key",
        )
        store.save(store_path)

        if adapter_dir is None:
            src_dir, orig_tensors = _create_synthetic_peft_adapter(work / "peft_src")
            src_kind = "synthetic_6layer_fp16_lora"
        else:
            src_dir = Path(adapter_dir)
            orig_tensors = safetensors_load(str(src_dir / "adapter_model.safetensors"), device="cpu")
            src_kind = str(src_dir)

        raw_safetensors_bytes = int((src_dir / "adapter_model.safetensors").stat().st_size)
        est_fp32_bytes = int(sum(int(t.numel()) * 4 for t in orig_tensors.values()))

        fp16_cart = work / "adapter_fp16.starbody"
        int8_cart = work / "adapter_int8.starbody"
        wrap_fp16 = wrap_peft_lora(
            src_dir,
            fp16_cart,
            signing_key=sk,
            signing_profile=sig_profile,
            quantize_int8=False,
        )
        wrap_int8 = wrap_peft_lora(
            src_dir,
            int8_cart,
            signing_key=sk,
            signing_profile=sig_profile,
            quantize_int8=True,
        )

        unwrap_ok_dir = work / "unwrapped_verified"
        unwrap_ok = unwrap_peft_lora(
            int8_cart,
            unwrap_ok_dir,
            trust_store=store_path,
            require_signature=True,
            policy=sig_profile,
            strict_pqc=can_pqc,
            expected_archive_sha384=wrap_int8["archive_sha384"],
        )
        verified_view = verify_cartridge(int8_cart, trust_store=store_path, require_signature=True)
        receipt_line = verified_view.format_receipt_line()

        restored_tensors = safetensors_load(unwrap_ok["adapter_model_path"], device="cpu")
        rel_errs = []
        dtypes_match = True
        for k, t_orig in orig_tensors.items():
            t_rest = restored_tensors[k]
            if t_rest.dtype != t_orig.dtype:
                dtypes_match = False
            denom = float(torch.linalg.norm(t_orig.float()).item())
            if denom > 1e-12:
                err = float(torch.linalg.norm(t_rest.float() - t_orig.float()).item()) / denom
                rel_errs.append(err)
        mean_rel_err = round(sum(rel_errs) / max(len(rel_errs), 1), 6)

        log("=== Starbody Core v5.4.1 | 90-Second Pitch & Security Proof ===")
        log(f"[1/5] Crypto & TrustStore: profile={sig_profile} | issuer=starbody-release-demo | keys={len(added)}")
        log(
            f"[2/5] PEFT Packaging ({src_kind}, {len(orig_tensors)} tensors): "
            f"fp32_est={est_fp32_bytes} B -> raw_fp16={raw_safetensors_bytes} B -> "
            f"signed_fp16={wrap_fp16['cartridge_bytes']} B -> signed_int8={wrap_int8['cartridge_bytes']} B "
            f"({wrap_fp16['cartridge_bytes'] / wrap_int8['cartridge_bytes']:.2f}x smaller than fp16)"
        )
        log(f"[3/5] Verified Unwrap: dtypes_preserved={dtypes_match} | mean_rel_l2_err={mean_rel_err:.6f}")
        log(f"      {receipt_line}")

        # 4a) 1-bit flip in ZIP Central Directory trailing metadata
        raw_bytes = bytearray(int8_cart.read_bytes())
        cd_pos = raw_bytes.find(b"PK\x01\x02")
        if cd_pos == -1 or cd_pos + 38 >= len(raw_bytes):
            raise RuntimeError("Could not locate ZIP Central Directory header for tamper test.")
        cd_mutated = bytearray(raw_bytes)
        cd_mutated[cd_pos + 38] ^= 0x01
        cd_cart = work / "tampered_cd.starbody"
        cd_cart.write_bytes(bytes(cd_mutated))
        cd_fail_dir = work / "fail_cd_out"
        cd_flip_blocked = False
        try:
            unwrap_peft_lora(
                cd_cart,
                cd_fail_dir,
                trust_store=store_path,
                expected_archive_sha384=wrap_int8["archive_sha384"],
            )
        except StarbodyIntegrityError as exc:
            cd_flip_blocked = not cd_fail_dir.exists()
            log(f"[4a] [BLOCKED] 1-bit ZIP Central Directory flip -> {type(exc).__name__}")
        assert cd_flip_blocked

        # 4b) 1-bit flip in compressed payload
        mid_mutated = bytearray(raw_bytes)
        mid_mutated[len(mid_mutated) // 2] ^= 0x01
        mid_cart = work / "tampered_payload.starbody"
        mid_cart.write_bytes(bytes(mid_mutated))
        mid_fail_dir = work / "fail_mid_out"
        payload_flip_blocked = False
        try:
            unwrap_peft_lora(mid_cart, mid_fail_dir, trust_store=store_path)
        except (StarbodyIntegrityError, StarbodySignatureError) as exc:
            payload_flip_blocked = not mid_fail_dir.exists()
            log(f"[4b] [BLOCKED] 1-bit compressed payload flip -> {type(exc).__name__}")
        assert payload_flip_blocked

        # 4c) Key revocation fail-closed check
        target_alg = "ml-dsa-87" if "ml-dsa-87" in pub_set else "ed25519"
        revoke_key_id = pub_set[target_alg].key_id
        store.revoke_key(revoke_key_id, reason="pitch_demo_key_rotation")
        revoked_store_path = work / "trust_store_revoked.json"
        store.save(revoked_store_path)
        rev_fail_dir = work / "fail_rev_out"
        revoked_key_blocked = False
        try:
            unwrap_peft_lora(int8_cart, rev_fail_dir, trust_store=revoked_store_path)
        except StarbodyKeyRevokedError as exc:
            revoked_key_blocked = not rev_fail_dir.exists()
            log(f"[4c] [BLOCKED] Revoked signer key ({target_alg}:{revoke_key_id[:8]}) -> {type(exc).__name__}")
        assert revoked_key_blocked

        # 5a) Persistent monotonic anti-replay across reboot
        replay_state = work / "uplink_replay.json"
        g1 = MonotonicSequenceGuard(initial_sequence=0, state_path=replay_state)
        assert g1.commit("EDGE-NODE-01", 1) == 1
        g2 = MonotonicSequenceGuard(initial_sequence=0, state_path=replay_state)
        reboot_replay_blocked = False
        try:
            g2.commit("EDGE-NODE-01", 1)
        except StarbodyPolicyError as exc:
            reboot_replay_blocked = True
            log(f"[5a] [BLOCKED] Post-reboot seq=1 replay -> {type(exc).__name__}")
        assert reboot_replay_blocked

        # 5b) Healthcare / Pharmacology 21 CFR Part 11 human attestation envelope
        p11 = Part11AuditRecordBuilder()
        spoof_blocked = 0
        for bad_signer in ("Dr. Gpt4", "Dr.\u200bElena Vance"):
            try:
                p11.build_and_sign_record(
                    {"archive_sha384": wrap_int8["archive_sha384"]},
                    human_signer_name=bad_signer,
                    signer_role="Clinical Toxicology QA",
                    signing_meaning="approval",
                    signing_key=sk,
                )
            except StarbodyPolicyError:
                spoof_blocked += 1
        assert spoof_blocked == 2

        att_env = p11.build_and_sign_record(
            {"archive_sha384": wrap_int8["archive_sha384"], "cartridge_bytes": wrap_int8["cartridge_bytes"]},
            human_signer_name="Dr. Elena Vance, MD",
            signer_role="Clinical Toxicology QA",
            signing_meaning="approval",
            signing_key=sk,
            cou_id="COU-DEMO-01",
        )
        att_ver = p11.verify_record(att_env, pub_set)
        assert att_ver["verified"] is True
        log(
            f"[5b] [PASS] Part-11 Human Attestation: blocked {spoof_blocked}/2 spoofs; "
            f"verified signer='{att_ver['human_signer_name']}' ({att_ver['alg']}:{att_ver['key_id'][:8]})"
        )

        elapsed_sec = round(time.perf_counter() - t0, 3)
        summary = {
            "status": "PASS",
            "elapsed_sec": elapsed_sec,
            "signing_profile": sig_profile,
            "tensor_count": len(orig_tensors),
            "est_fp32_bytes": est_fp32_bytes,
            "raw_fp16_bytes": raw_safetensors_bytes,
            "signed_fp16_cartridge_bytes": int(wrap_fp16["cartridge_bytes"]),
            "signed_int8_cartridge_bytes": int(wrap_int8["cartridge_bytes"]),
            "int8_vs_fp16_ratio": round(wrap_fp16["cartridge_bytes"] / wrap_int8["cartridge_bytes"], 3),
            "int8_smaller_than_fp16": wrap_int8["cartridge_bytes"] < wrap_fp16["cartridge_bytes"],
            "dtypes_preserved": dtypes_match,
            "mean_rel_l2_err": mean_rel_err,
            "receipt_line": receipt_line,
            "cd_flip_blocked": cd_flip_blocked,
            "payload_flip_blocked": payload_flip_blocked,
            "revoked_key_blocked": revoked_key_blocked,
            "reboot_replay_blocked": reboot_replay_blocked,
            "spoof_signers_blocked": spoof_blocked,
            "human_attestation_verified": bool(att_ver["verified"]),
            "archive_sha384": wrap_int8["archive_sha384"],
        }
        log(f"[DONE] 90s demo completed in {elapsed_sec:.2f}s (all checks passed).")
        return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Starbody Core 90-second offline pitch & security demo")
    parser.add_argument("--adapter-dir", type=str, default=None, help="Optional existing PEFT adapter directory")
    parser.add_argument("--json", dest="json_out", action="store_true", help="Emit JSON summary only")
    args = parser.parse_args()

    res = run_pitch_demo(
        adapter_dir=Path(args.adapter_dir) if args.adapter_dir else None,
        verbose=not bool(args.json_out),
    )
    if args.json_out:
        print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
