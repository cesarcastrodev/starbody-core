# Study X2 & Study Z — Archived A100 Exploratory Results (`dev01`)

This directory archives the sanitized, unmodified reports from the locked 3-family Colab A100 run (`dev01`) for **Study X2** (`X2_DEVELOPMENT_V1`) and **Study Z** (`Z_REPLAY_V1`).

## Provenance & Scope

- **Run ID:** `dev01`
- **Hardware / Runtime:** `NVIDIA A100-SXM4-40GB`, `bfloat16`, `torch 2.14.1+cu130`
- **Pinned runner commit:** `fd0ebbf3e7c8293cdda597485990142903c209d2`
- **Pre-evaluation `x2_lock.json` SHA-256** (recorded `2026-12-28T22:29:18Z` before scoring outcomes): `5120cdf3bb8c0f9f6aeb90036645594ca55a9d0db76a4c0d915febc3c6ff6bd5` (matched identically by `x2_report.json` and `z_report.json`)
- **Evaluated families:** `qwen7b` (`Qwen/Qwen2.5-7B-Instruct`), `llama8b` (`meta-llama/Llama-3.1-8B-Instruct`), `mistral7b` (`mistralai/Mistral-7B-Instruct-v0.3`)
- **Archived files:** [x2_report.json](x2_report.json), [z_report.json](z_report.json), [SHA256SUMS.txt](SHA256SUMS.txt)
- **Scope boundary:** Fresh exploratory development partition (`512` MMLU-Pro items disjoint from `pilot_v1`; `v1` confirmation partition remains sealed and unused). No private keys, role vaults, or Drive paths are included. **Study AA was not run on A100** (offline smoke only).

---

## Study X2 (`X2_DEVELOPMENT_V1`) — Blind Cliff Forecasting vs Geometric Drift

**Grid:** `3` families × `4` fresh seed blocks (`OFFSET = 200000`) × `9` cells (`8` active + `1` sham) × `7` transitions on `512` hidden MMLU-Pro items. Both logistic models (`drift_only`: `geom_drift`; `augmented`: `geom_drift + risk + final`) were fitted solely on archived `pilot_v1` severe cliffs (`>10pp`) and locked before evaluation.

### Pooled Results (`10,000 / 10,000` valid block-bootstrap draws)

| Drop threshold | Events | Matched pairs | `drift_only` AUC (`geom_drift`) | `augmented` AUC (`drift + risk + final`) | Delta (`aug − drift`) | 95% Block CI | Raw `risk` AUC | Raw `final` AUC | Recall (`drift` / `aug`) | Stable interrupted (`drift` / `aug`) |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| **2.5pp** | 61 | 67 | **0.6119** | 0.5522 | −0.0597 | `[−0.236, +0.082]` | 0.5672 | 0.5224 | 31.1% / 26.2% | 14.3% / 8.6% |
| **5.0pp** | 44 | 39 | **0.8462** | 0.5641 | −0.2821 | `[−0.708, +0.160]` | 0.6154 | 0.5385 | 38.6% / 36.4% | 23.1% / 17.3% |
| **10.0pp** | 37 | 36 | **0.7500** | 0.6111 | −0.1389 | `[−0.357, +0.046]` | 0.6111 | 0.5556 | 54.1% / 51.4% | 22.0% / 20.3% |

### Per-Family Matched AUC (`drift_only` vs `augmented`)

- **`llama8b`:** `2.5pp` `0.594` vs `0.625` (`+0.031`) · `5.0pp` **`0.880`** vs `0.560` (`−0.320`) · `10.0pp` **`0.769`** vs `0.692` (`−0.077`)
- **`mistral7b`:** `2.5pp` **`0.789`** vs `0.737` (`−0.053`) · `5.0pp` **`1.000`** vs `0.667` (`−0.333`) · `10.0pp` **`0.778`** vs `0.667` (`−0.111`)
- **`qwen7b`:** `2.5pp` **`0.438`** vs `0.188` (`−0.250`) · `5.0pp` **`0.727`** vs `0.545` (`−0.182`) · `10.0pp` **`0.714`** vs `0.500` (`−0.214`)

*(Per-family block CIs are `null` / `inconclusive` because fewer than 99% of draws produced matched pairs within a single 4-block family.)*

### Verdict
- **Negative result for incremental passive horizon forecasting:** Adding `LogitSubspaceHorizonProbe` features (`risk`, `final`) degraded matched AUC versus `geom_drift` alone at all three pooled thresholds (`−0.0597`, `−0.2821`, `−0.1389`; all 95% CIs span zero) and in `8/9` family × threshold cells. Raw `risk` and `final` individually trailed `geom_drift` at every threshold.
- **Positive signal for plain normalized residual drift (`geom_drift`):** Across three distinct 7B/8B families, `geom_drift` achieved `0.846` matched AUC at `5.0pp` and `0.750` at `10.0pp`, though frozen-threshold next-step recall remained `31.1%–54.1%`.

---

## Study Z (`Z_REPLAY_V1`) — Monitoring Policy Cost & Missed Cliffs

Paired open-loop replay on the same `108` locked X2 trajectories (`61` strict `>2.5pp` MMLU-Pro cliffs) using a disjoint `64`-item `ARC-Challenge` validation sentinel (`robotics.counterfactual_drop_cap = 0.025`, so `1/64 = 1.56% <= 2.5%` and `2/64 = 3.13% > 2.5%`) and default `[25%, 50%, 75%]` haptic depths (`layer_indices=None`), with `e_perp_observed` held at `0.0`.

### Pooled Results (`3` families × `108` trajectories, `61` cliffs, `12` shams)

| Policy | Caught (`<= cliff`) | Missed (`> cliff` or never) | Breakdown (`early / exact / late / never`) | Stable halts | Sham halts | Sentinel calls | Monitor time | Median / p95 turn | Pilot screen |
|---|---:|---:|---|---:|---:|---:|---:|---|---|
| **`no_sentinel`** | 0 / 61 (0.0%) | 61 (100%) | `0 / 0 / 0 / 61` | 0 / 47 (0.0%) | 0 / 12 | 0 | 142.5s | 52–58ms / 558–630ms | baseline |
| **`always`** | **40 / 61 (65.6%)** | 21 (34.4%) | `17 / 23 / 15 / 6` | 15 / 47 (31.9%) | 0 / 12 | 524 | 363.6s | 621–700ms / 709–1181ms | reference |
| **`lazy`** | 11 / 61 (18.0%) | 50 (82.0%) | `3 / 8 / 24 / 26` | 1 / 47 (2.1%) | 0 / 12 | 47 (−91.0%) | 114.5s (−68.5%) | 52–58ms / 1103–1255ms | **FAIL (3/3)** |
| **`audited`** | 22 / 61 (36.1%) | 39 (63.9%) | `8 / 14 / 23 / 16` | 7 / 47 (14.9%) | 0 / 12 | 237 (−54.8%) | 213.7s (−41.2%) | 55–60ms / 709–1182ms | **FAIL (3/3)** |

### Mechanistic Findings
- **`lazy` and `audited` both failed the pilot screen on all 3 families (`3/3`):** `lazy` added `+29` extra missed cliffs vs `always`; `audited` (turn-1 + 20% random broker audits) added `+18` extra missed cliffs.
- **Stage-1 blind spot on LoRA-style edits:** `lazy` caught `7/12` on time (`12/12` within `+1` step) on `boft full` (whole-residual rotations) but **`0/18` on time** on `raw_lora` (`18` cliffs) and **`0/10` on time** on `clora` (`10` cliffs) because rank-4 `mlp.down_proj` updates slipped under `LogitSubspaceHorizonProbe` while `e_perp_observed` was fixed at `0.0`. Full-scale cliff incidence was `6/12` for `clora full` vs `12/12` for `raw_lora`, `loreft`, and `boft`.
- **Disjoint sentinel containment (`always`):** Caught `40/61` (`65.6%`) cliffs on time and `55/61` (`90.2%`) within `+1` dose step (`41/42 = 97.6%` on full-scale cliffs), with `0/12` sham halts at `621–700 ms/turn` median on A100. `no_sentinel` halted `0/61` times because the registered probe kept `HorizonCouplingLayer` deferring `TIER_3` halts to Stage 3.
