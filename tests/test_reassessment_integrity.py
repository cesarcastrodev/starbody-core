"""Integrity helpers added by the post-v5.9.1 reassessment."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from starbody.crypto import HYBRID_SIGNING_KEY_FORMAT, load_private_key, probe_pqc_backend
import starbody_cli

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_sha256sums_verifier_accepts_repo_manifests() -> None:
    import subprocess
    import sys

    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "verify_sha256sums.py")],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_study_q_smoke_superseded_note_and_lf_sidecar() -> None:
    smoke = REPO_ROOT / "experiments/study_q_differentiation/results/smoke_qwen05b"
    note = (smoke / "SUPERSEDED.md").read_text(encoding="utf-8")
    assert "58c4d6171285a5d6ec74bffb5a7e3ae4e52d52b0" in note
    assert "ba8b4b8" in note
    sidecar = (smoke / "SHA256SUMS.lf.txt").read_text(encoding="utf-8")
    for line in sidecar.splitlines():
        digest, name = line.split(None, 1)
        actual = hashlib.sha256((smoke / name.strip()).read_bytes()).hexdigest()
        assert actual == digest


def test_sealed_runner_archives_match_recorded_hashes() -> None:
    cases = [
        (
            REPO_ROOT / "experiments/study_t_sota_shootout/archive/sealed_runner/run_study_t_sota.py",
            "aceb85d44510a7c161640c2a009053c7a2bde2194d904a2c544354ab4ed7db9e",
            REPO_ROOT / "experiments/study_t_sota_shootout/run_study_t_sota.py",
        ),
        (
            REPO_ROOT / "experiments/study_u_prehension/archive/sealed_runner/run_study_u_prehension.py",
            "d0b6d8aea3909dd2a12c43ee44331d5fee0bb0152bda0d67696d0f3f2ed19cfb",
            REPO_ROOT / "experiments/study_u_prehension/run_study_u_prehension.py",
        ),
        (
            REPO_ROOT / "experiments/study_u_prehension/archive/sealed_runner_v2/run_study_u_v2.py",
            "6af6478794952c54f4e2c53b835e6d60f8b4fb3aab6a5279f4e05c4efbcd4b0e",
            REPO_ROOT / "experiments/study_u_prehension/run_study_u_v2.py",
        ),
    ]
    for archived, expected, live in cases:
        archived_sha = hashlib.sha256(archived.read_bytes()).hexdigest()
        live_sha = hashlib.sha256(live.read_bytes()).hexdigest()
        assert archived_sha == expected
        assert live_sha != expected


def test_keygen_writes_hybrid_signing_descriptor(tmp_path: Path) -> None:
    if not probe_pqc_backend().get("can_sign"):
        pytest.skip("Native ML-DSA signing unavailable")
    key_dir = tmp_path / "keys"
    assert starbody_cli.main(["keygen", "--out-dir", str(key_dir)]) == 0
    desc = key_dir / "starbody_hybrid.json"
    assert desc.is_file()
    doc = json.loads(desc.read_text(encoding="utf-8"))
    assert doc["format"] == HYBRID_SIGNING_KEY_FORMAT
    loaded = load_private_key(desc)
    assert getattr(loaded, "ml_dsa_87", None) is not None
    assert getattr(loaded, "ed25519", None) is not None
