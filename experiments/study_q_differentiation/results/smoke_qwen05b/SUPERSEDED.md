# SUPERSEDED — Study Q Stage Q-0 smoke artifacts

This note is append-only documentation. It does not rewrite the ledger, result JSON, measurement receipt, public-key files, or `SHA256SUMS.txt` in this folder.

## What happened

Commit `58c4d6171285a5d6ec74bffb5a7e3ae4e52d52b0` (18 Dec 2026, `fix(interactome,study-q): MAD-standardize SheafHolonomyCalibrator drift score & align Q1/Q2/Q4b`) replaced the Stage Q-0 smoke ledger and result files in place:

- `ledger_study_q_smoke.json`
- `study_q_qwen_qwen2.5-0.5b-instruct_measurement_receipt.json`
- `study_q_qwen_qwen2.5-0.5b-instruct_receipt_hybrid_pub.json`
- `study_q_qwen_qwen2.5-0.5b-instruct_receipt_ed25519.pub.pem`
- `study_q_qwen_qwen2.5-0.5b-instruct_receipt_mldsa87.pub.pem`
- `study_q_qwen_qwen2.5-0.5b-instruct_seed_20261226.json`
- `study_q_qwen_qwen2.5-0.5b-instruct_seed_20261227.json`
- `study_q_qwen_qwen2.5-0.5b-instruct_summary.json`
- `SHA256SUMS.txt`

The earlier Stage Q-0 bytes from commit `ba8b4b830b36cd8b614b2ad490e39dc886676d9e` remain recoverable from git history (`git show ba8b4b8:experiments/study_q_differentiation/results/smoke_qwen05b/<file>`).

The rewrite changed sealed prediction and verdict hashes, runner SHA-256 (`13afb56e…` → `6fea7515…`), timestamps, duration, and the recorded hypothesis outcomes. The current folder is the post-rewrite tree. Verdicts and numbers in the current files are left unchanged by this note.

## Why `SHA256SUMS.txt` fails `sha256sum -c`

The mismatch is not a path-base error. Entries are filenames relative to this folder, which is the correct base for `sha256sum -c` when run here.

The recorded digests match the **CRLF** encoding of the JSON files, while git stores those files as LF (`.gitattributes`: `*.json -text`). That was already true at the original commit `ba8b4b8` and again after the rewrite at `58c4d61`. A Linux checkout therefore fails verification for 6 of 6 listed files even though the CRLF digests correspond to the same JSON content.

Fixing `SHA256SUMS.txt` in place would rewrite a sealed checksum artifact. The original manifest is therefore left byte-identical. Current committed LF bytes are pinned separately in [`SHA256SUMS.lf.txt`](SHA256SUMS.lf.txt). Repository CI verifies every `SHA256SUMS.txt`, accepts the documented CRLF digests for this folder only, and also checks the LF sidecar.

## Recovery

```bash
git show ba8b4b8:experiments/study_q_differentiation/results/smoke_qwen05b/ledger_study_q_smoke.json
git show 58c4d61:experiments/study_q_differentiation/results/smoke_qwen05b/ledger_study_q_smoke.json
```
