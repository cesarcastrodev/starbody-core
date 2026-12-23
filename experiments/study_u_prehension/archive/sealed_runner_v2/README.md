# Sealed Study U-v2 runner

PR #42 (`df43f7b`, merged as `b10d804`) changed `experiments/study_u_prehension/run_study_u_v2.py` after the A100/RTX archives were sealed. The live runner is the fail-closed version. This folder keeps the exact sealed bytes so a fresh checkout can recover the runner that produced the archived receipts.

| Item | Value |
| :--- | :--- |
| Sealed runner SHA-256 | `6af6478794952c54f4e2c53b835e6d60f8b4fb3aab6a5279f4e05c4efbcd4b0e` |
| Recovered from | `3635aaa:experiments/study_u_prehension/run_study_u_v2.py` |
| Current fail-closed runner | `experiments/study_u_prehension/run_study_u_v2.py` |

Verify:

```bash
sha256sum -c experiments/study_u_prehension/archive/sealed_runner_v2/SHA256SUMS.txt
```

Archived verdicts and numbers are unchanged. New runs use the fail-closed runner.
