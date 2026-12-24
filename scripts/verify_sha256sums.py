#!/usr/bin/env python3
"""Verify every SHA256SUMS manifest in the repository.

Manifests in this repo use two path bases:
  - filenames relative to the manifest directory
  - paths relative to the repository root

Study Q Stage Q-0 smoke (`experiments/study_q_differentiation/results/smoke_qwen05b/`)
is a documented exception: `SHA256SUMS.txt` was generated from CRLF working-tree
bytes, while git stores LF (`*.json -text`). Verification therefore accepts a
CRLF-normalized digest for that folder only, and also checks the LF sidecar
`SHA256SUMS.lf.txt` against the committed bytes.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CRLF_EXCEPTION_MANIFESTS = {
    Path("experiments/study_q_differentiation/results/smoke_qwen05b/SHA256SUMS.txt"),
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def candidate_digests(path: Path, *, allow_crlf: bool) -> dict[str, str]:
    raw = path.read_bytes()
    digests = {sha256_bytes(raw): "raw"}
    if allow_crlf and b"\r\n" not in raw and b"\n" in raw:
        digests[sha256_bytes(raw.replace(b"\n", b"\r\n"))] = "crlf"
    return digests


def resolve_entry(manifest: Path, name: str) -> Path | None:
    rel = Path(name)
    candidates = [
        (manifest.parent / rel),
        (REPO_ROOT / rel),
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def parse_manifest(path: Path) -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = []
    for lineno, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2 or len(parts[0]) != 64:
            raise ValueError(f"{path}:{lineno}: expected '<sha256>  <path>', got {raw_line!r}")
        entries.append((parts[0].lower(), parts[1].strip()))
    return entries


def verify_manifest(manifest: Path) -> list[str]:
    errors: list[str] = []
    rel_manifest = manifest.relative_to(REPO_ROOT)
    allow_crlf = rel_manifest in CRLF_EXCEPTION_MANIFESTS
    try:
        entries = parse_manifest(manifest)
    except ValueError as exc:
        return [str(exc)]
    if not entries:
        return [f"{rel_manifest}: manifest is empty"]
    for expected, name in entries:
        target = resolve_entry(manifest, name)
        if target is None:
            errors.append(f"{rel_manifest}: missing file for entry {name}")
            continue
        digests = candidate_digests(target, allow_crlf=allow_crlf)
        if expected not in digests:
            errors.append(
                f"{rel_manifest}: {name} digest mismatch "
                f"(expected {expected}, got {sha256_bytes(target.read_bytes())})"
            )
        elif digests[expected] == "crlf":
            print(f"{rel_manifest}: {name}: OK (CRLF-normalized digest)")
        else:
            print(f"{rel_manifest}: {name}: OK")
    return errors


def main() -> int:
    manifests = sorted(REPO_ROOT.rglob("SHA256SUMS.txt"))
    sidecar = REPO_ROOT / "experiments/study_q_differentiation/results/smoke_qwen05b/SHA256SUMS.lf.txt"
    if sidecar.is_file():
        manifests.append(sidecar)
    if not manifests:
        print("No SHA256SUMS manifests found.", file=sys.stderr)
        return 1

    errors: list[str] = []
    print(f"Verifying {len(manifests)} checksum manifests under {REPO_ROOT}")
    for manifest in manifests:
        errors.extend(verify_manifest(manifest))

    if errors:
        print("SHA256SUMS verification failed:", file=sys.stderr)
        for err in errors:
            print(f"  {err}", file=sys.stderr)
        return 1
    print(f"All {len(manifests)} manifests verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
