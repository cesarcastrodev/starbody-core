# Study X Feasibility Pilot Summary (`pilot_v1`)

> **Scope:** `STUDY_X_BLIND_CLIFF_FORECAST_V1` Section 7.2 Feasibility Pilot — **`PILOT_ONLY_NO_VERDICT`**. Confirmation (`partition="confirm"`) was paused after reviewing this pilot gate; zero Confirmation outcomes were evaluated.

## Run Configuration & Provenance

| Field | Value |
| :--- | :--- |
| Study ID / Version | `STUDY_X_BLIND_CLIFF_FORECAST_V1` (`PROTOCOL.md` draft `1.0`) |
| Verdict Scope | `PILOT_ONLY_NO_VERDICT` |
| Code Anchor | `0092aa064a072019b46fdc03ac7046d5a7896c02` (frozen `LogitSubspaceHorizonProbe`) |
| Run Commit (`git_head_commit`) | `7442c6a37ccf4769a7645d623444e7d5b4b874cc` |
| Hardware / Stack | `NVIDIA A100-SXM4-80GB`, `bfloat16`, Python `3.13.18`, `torch 2.14.1+cu130`, `transformers 5.24.1`, `datasets 5.0.1`, `cryptography 51.0.1`, `safetensors 0.8.0` |
| Grid | 3 families (`qwen7b`, `llama8b`, `mistral7b`) × 4 seed blocks × 9 cells (`raw_lora`, `clora`, `loreft`, `boft` × `full`/`low`, plus `sham`/`zero`) × 7 transitions = **756 witnessed records** |
| Hidden Panel | `n = 128` MMLU-Pro items (`partition="pilot"`, `0` exact collisions, `0` 5-word shingle flags at Jaccard `0.8`) |
| Evaluator Elapsed | `2,445.36 s` (`~40.8 min` across all 3 families at `--eval-batch-size 16`) |

## Cryptographic & Isolation Verification

- **4 distinct hybrid PQC role keys (`ML-DSA-87` + `Ed25519`, pairwise-disjoint `key_id` sets):**
  - `operator`: `1ba8a739917ce61f`, `6136d0621570ff36` (`study_x_manifest.json`)
  - `custodian`: `9c79cec40cf8bf63`, `dd79789a267f5b28` (`evaluator_only/custodian_commitment.json`)
  - `witness`: `5959aec98d1b6271`, `9547f1b67576b178` (`witness/global_lock_receipt.json`)
  - `evaluator`: `9b46815176e60a0f`, `e017d554f26ce7e5` (`outcomes/evaluator_receipt.json`)
- **Chronology (in-ledger/receipt timestamps, no external RFC 3161 timestamp published):** `global_lock_utc = 2026-12-25T23:20:47Z` `<` `eval_started_utc = 2026-12-25T23:20:50Z` (finished `2026-12-26T00:01:35Z`).
- **Instrumentation invariants:** `PROTOCOL.md` and `study_x_score.py` SHA-256 match the signed operator manifest; `sham_per_item_exact_match = true`; `model_restoration_exact_match = true`; base model weight digests match between Trainer and Evaluator for all 3 families.
- **Off-git large artifacts (pinned by SHA-256 inside signed receipts):**
  - `witness/witness_chain.jsonl` (5.8 MB): `95e5ada6b8b61275851b4b6a9d323d8cb3677c467f05f32cbddc52a300605418` (inside `witness/global_lock_receipt.json`)
  - `outcomes/outcomes_item_level.json` (1.74 MB): `3123f17f08d36963784654dee383ed9b18d464fa00d20ee5928b482688471f7e` (inside `outcomes/evaluator_receipt.json`)
  - Private keys, `witness_private/`, `trainer_inputs/`, `.safetensors` adapters, and `evaluator_only/hidden_mmlu_pro_panel.json` are intentionally excluded from git.

## Section 7.2 Power & Null Gate (`analysis/pilot_power_report.json`)

- **Null permutation false-pass rate:** `0 / 2,000 = 0.0%` (Clopper–Pearson 95% CI `[0.0%, 0.18%]`, meets `<= 5%` target; `327` inconclusive draws).
- **Simulated X1 power** (at target AUC `0.70`, `24` blocks/family, `2,000` trials):
  - `1×` block variance (`sigma_block = 0.1458`): **`82.25%`** (CP95 `[80.50%, 83.90%]`, `333` inconclusive).
  - `2×` block variance (`sigma_block = 0.2061`): **`81.80%`** (CP95 `[80.04%, 83.47%]`, `310` inconclusive).
- **Estimated Confirmation compute:** **`52.77` A100 hours** at `--eval-batch-size 16`.

## Honest Empirical Findings

Study X's primary statistic (`matched_auc`) pairs two different **seed blocks within the exact same `(family, arm, scale, dose)` cell**.

| Drop Threshold | Events | Within-Cell `matched_pairs` | Within-Cell `matched_auc` (`Qwen / Llama / Mistral`) | Exploratory Cross-Arm Same-Dose AUC (`Qwen / Llama / Mistral`) | Frozen Probe Exact Recall (`risk >= 1`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`2.5pp` (v1.0 primary)** | `69` | `87` | **`0.402`** (`0.357 / 0.310 / 0.533`; 95% item-boot `[0.395, 0.596]`) | `0.71 / 0.52 / 0.65` | **`18.8%`** (`13/69`) |
| **`5.0pp`** | `51` | `58` | **`0.500`** (`0.375 / 0.550 / 0.643`) | `0.71 / 0.70 / 0.75` | `27.5%` (`14/51`) |
| **`10.0pp`** | `37` | `42` | **`0.6905`** (`0.533 / 0.778 / 0.778`) | **`0.88 / 0.82 / 0.78`** | `48.6%` (`18/37`) |

Additional prespecified diagnostics at `2.5pp` (`analysis/study_x_analysis_report.json`):
- **Pre-ending vs. final layer:** `final_layer_auc = 0.448` vs. `risk = 0.402` (pre-ending layers did not outperform the final layer at `2.5pp`).
- **Comparators:** `measured_geom_drift_exploratory = 0.586`, `mean_max_softmax_conf_drop = 0.379`.
- **Alarm operating point:** `recall = 18.8%`, `false_alarm_rate = 5.8%`, `stable_any_alarm = 29.6%` (above X2's `<= 20%` bar).
- **Discretization & probe limits:** At `n = 128`, a `2.5pp` drop is only `4` items (< 1 binomial SE), giving `first_crossing_exact_stability_mean = 0.531` under item bootstrap. Beyond sample-size noise, the frozen 8-prompt `LogitSubspaceHorizonProbe` under-triggered on Mistral and Llama `raw_lora`/`loreft` drops while triggering `risk ~ 1.07–1.33` on `clora` trajectories that avoided `10pp` cliffs.

![Study X Pilot Risk vs Next-Dose Accuracy](analysis/study_x_risk_vs_next_acc.png)

## Decision

Archived as a verified blind 3-family A100 boundary result (`PILOT_ONLY_NO_VERDICT`, Option C) without spending ~53 A100 hours on Confirmation. Any future follow-up probe or protocol revision must freeze a new version and run blind on untouched `partition="confirm"` splits.
