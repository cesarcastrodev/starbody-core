# Sealed Study U v1 runner

PR #42 (`df43f7b`, merged as `b10d804`) changed `experiments/study_u_prehension/run_study_u_prehension.py` after the A100/RTX archives were sealed. The live runner is the fail-closed version. This folder keeps the exact sealed bytes so a fresh checkout can recover the runner that produced the archived receipts.

| Item | Value |
| :--- | :--- |
| Sealed runner SHA-256 | `d0b6d8aea3909dd2a12c43ee44331d5fee0bb0152bda0d67696d0f3f2ed19cfb` |
| Recovered from | `3635aaa:experiments/study_u_prehension/run_study_u_prehension.py` |
| Current fail-closed runner | `experiments/study_u_prehension/run_study_u_prehension.py` |

Verify:

```bash
sha256sum -c experiments/study_u_prehension/archive/sealed_runner/SHA256SUMS.txt
```

Archived verdicts and numbers are unchanged. New runs use the fail-closed runner.
