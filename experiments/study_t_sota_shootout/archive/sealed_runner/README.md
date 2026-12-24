# Sealed Study T runner

PR #42 (`df43f7b`, merged as `b10d804`) changed `experiments/study_t_sota_shootout/run_study_t_sota.py` after the A100/RTX archives were sealed. The live runner is the fail-closed version. This folder keeps the exact sealed bytes so a fresh checkout can recover the runner that produced the archived receipts.

| Item | Value |
| :--- | :--- |
| Sealed runner SHA-256 | `aceb85d44510a7c161640c2a009053c7a2bde2194d904a2c544354ab4ed7db9e` |
| Recovered from | `3635aaa:experiments/study_t_sota_shootout/run_study_t_sota.py` |
| Current fail-closed runner | `experiments/study_t_sota_shootout/run_study_t_sota.py` |

Verify:

```bash
sha256sum -c experiments/study_t_sota_shootout/archive/sealed_runner/SHA256SUMS.txt
```

Archived verdicts and numbers are unchanged. New runs use the fail-closed runner.
