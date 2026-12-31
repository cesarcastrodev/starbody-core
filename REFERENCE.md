# Research history and technical reference

[Quickstart](README.md) · [Control-plane migration](docs/CONTROL_PLANE.md) · [Security policy](SECURITY.md)

These notes describe particular versions and experiments. Historical results reflect their original code, hardware and configuration. The [archived Study W runner](experiments/study_w_closed_loop_plant/archive/sealed_runner/run_closed_loop_plant.py) preserves the bytes covered by the original receipt. Use the [current runner](experiments/study_w_closed_loop_plant/run_closed_loop_plant.py) for the updated approval flow.

**Constitution and lineage machinery for adaptive AI systems: intelligence may propose representation or policy changes, while authority to enact change remains bounded by measurement, independent adjudication, explicit human sign-off, preserved history, and exit.** `starbody-core` packages AI behavioral updates as cryptographically signed, zero-`pickle` adapters (`.starbody` v2.0.0) that steer models through norm-preserving orthogonal rotations and revert bit-exactly to zero on exit. Before any change takes effect, independent held-out checks, hard drift boundaries, and a 4-tier escalation governor absorb routine adjustments automatically and interrupt humans only for high-stakes trade-offs or sudden capability cliffs. See [docs/PITCH_ONE_PAGER.md](docs/PITCH_ONE_PAGER.md) or run `python examples/pitch_demo_90s.py`.

![Study S (Gate 4): 7B/8B Cliff Detection, Context Routing CIs, Fatigue Filtering & Live GPU Zero-Exit](figures/fig_v58_studyS_gate4_escalation.png)
*Measured on real silicon ([Study S](experiments/study_s_escalation_navigation/results/SHA256SUMS.txt) & [Study R](experiments/study_r_expressiveness/results/SHA256SUMS.txt), `Qwen2.5-7B` & `Llama-3.1-8B` replay + live `RTX 3050` GPU): `20/20` capability cliffs halted (vs. `0/20` slope-only), `743/743` routine cautions absorbed with zero human interrupts, `+10–16pp` Turn-3 adversarial override separation, and `0.0e+00` live zero-exit logit drift under `ML-DSA-87` + `Ed25519` signed receipts.*

```mermaid
flowchart TB
  subgraph Kernel["starbody-core Transversal Kernel (v5.16.0)"]
    K1["crypto & trust store<br/>ML-DSA-87/65 + Ed25519 + SHA-384"]
    K2["cartridge v2.0.0 & registry<br/>Zero-pickle safetensors + verify-before-decompress"]
    K3["distill & compose<br/>SO(k) / Matrix-free LoRA + wrap_peft_lora / unwrap_peft_lora"]
    K4["manifold_guards, attestation & replay<br/>Cotangent quorum + human signer guard + monotonic anti-replay"]
    K5["domains.profiles Plugin Registry<br/>importlib.metadata entry_points('starbody.profiles')"]
    K1 --> K2 --> K3
    K2 --> K5
    K4 --> K5
  end
  K5 --> R1["robotics"]
  K5 --> R2["logistics"]
  K5 --> R3["space"]
  K5 --> R4["healthcare"]
  K5 --> R5["pharmacology"]
  K5 --> R6["External Named Ramifications<br/>([project.entry-points.'starbody.profiles'])"]
```

*Boundary Notice: `starbody-core` and its built-in domain profiles provide research-grade cryptographic integrity, subspace drift telemetry, and deterministic envelope gates. They do NOT constitute certified hardware safety PLCs (ISO 10218/SIL-3/PLe), FDA SaMD clearance, legally binding PKI 21 CFR Part 11 signatures, or DO-178C flight software qualification.*

> **Reference Implementation & Support Policy:** `starbody-core` is published as an **as-is open reference specification and implementation** under the [MIT License](LICENSE). **No live developer support, 1-on-1 debugging, or GitHub issue triage is provided.** Engineers and institutions are expected to fork, audit, and adapt the codebase independently. For self-serve onboarding, use [docs/](docs/), [paper/](paper/), [examples/pitch_demo_90s.py](examples/pitch_demo_90s.py), [llms.txt](llms.txt) (structured for AI-assisted code exploration and Q&A), [SUPPORT.md](SUPPORT.md), and occasional high-level video briefings.

---

## Transversal Extension Model (`starbody.profiles` Entry Points)

Separately named vertical packages can extend `starbody-core` without modifying core kernel code by exposing `DomainProfile` objects (or zero-arg factory callables) under `[project.entry-points."starbody.profiles"]`:

```toml
# Inside an external vertical package's pyproject.toml
[project.entry-points."starbody.profiles"]
my_vertical = "my_ramification:build_profile"
```

At runtime, `starbody.get_domain_profile()`, `starbody.list_domain_profiles()`, and `starbody_cli.py domain list|audit` discover registered entry points automatically, while programmatic callers can use `starbody.register_domain_profile()` and `starbody.unregister_domain_profile()`. A complete installable starter skeleton lives under [examples/ramification_template/](examples/ramification_template/).

| Built-in Domain ID | Focus / Target Standards | Max Size | `E_perp` Cap | Core Primitives Reused |
| :--- | :--- | :---: | :---: | :--- |
| `robotics` | Embodied VLA OTA & kinematic supervision (`ISO 10218-1/2:2025`, `ISO/TS 15066`) | `2 MiB` | `0.030` | `cartridge`, `crypto` (`TrustStore`), `interventions` |
| `logistics` | Multi-agent cotangent quorum & EDI/BOL firewall (`OWASP ASI01`, `ISO 28000`) | `4 MiB` | `0.040` | `manifold_guards.extract_action_slot_cotangent`, `compute_cotangent_quorum_scores` |
| `space` | Compact delta uplinks, anti-replay & telemetry watchdog (`CCSDS 355.0-B`, `CNSA 2.0`) | `512 KiB` | `0.025` | `replay.MonotonicSequenceGuard`, `manifold_guards.measure_phasic_contrast` |
| `healthcare` | PCCP Intended Use bounds & isolated QMS ledger gate (`FDA PCCP`, `ISO 13485`) | `8 MiB` | `0.020` | `attestation.is_valid_human_identity`, `ledger.StarbodyLedger` |
| `pharmacology` | Multi-objective composition conflict & Part-11 envelopes (`21 CFR Part 11`, `ALCOA+`) | `8 MiB` | `0.035` | `compose.compose_cartridges`, `attestation.HumanAttestationBuilder` |

### Product Direction: Pilot Wedges & Stated Core Vertical Goals

- **Immediate Pilot Wedges:** **Edge / Robotics / Space compact OTA** (`296–843 KB` `int8` cartridges, persistent reboot-safe anti-replay, telemetry rollbacks) and **horizontal PEFT CI/CD signing** (`starbody wrap-lora --quantize-int8` / `unwrap-lora`).
- **Core Long-Term Vertical Goals:** **Healthcare** (clinical AI SaMD FDA PCCP boundary gating, Intended Use drift blocking, isolated ISO 13485 QMS ledger logging) and **Pharmacology** (polypharmacology Lie composition conflict auditing, ALCOA+ `SHA-384` bindings, FDA 21 CFR Part 11 human electronic attestation envelopes, DURC biosecurity gating) are first-class target verticals built on the same kernel. Reaching production clinical/GxP readiness requires KMS/HSM key custody, X.509/OIDC binding through `HumanAttestationBuilder(..., identity_verifier=...)`, external cryptographic audit, multi-seed 7B+ domain benchmarks, and partner regulatory qualification.

---

## What's New in `v5.12.0`–`v5.16.0` — Apex Judgment Layers, `MorphospaceAtlas` (Study Y), Unified Live Spine, Closed Developmental Loop & Serving Status Routes

> **In plain terms:** `v5.12`–`v5.16` unite previously separate subsystems into one auditable loop: live serving now supports `c_lora_prehensive` cartridges, a 3-stage tri-sensor reflex arc, and 4 pluggable domain admission gates; offline stress incidents feed a human-attested developmental ratchet updating a signed `MorphospaceAtlas`; and read-only HTTP routes expose both atlas routing and developmental loop state.

- **Apex Judgment Layers & `MorphospaceAtlas` (`v5.12`–`v5.13`, `starbody/judgment_layers.py`, `starbody/morphospace.py`):** Multi-layer perceptual, haptic impedance, causal echo, constitutional sovereignty, and horizon-coupling stack paired with a signed Waddington-style phenotype graph enforcing fail-closed independent sentinel gating and `0.0` zero-exit return routing.
- **Study Y (`Qwen2.5-7B` & `Llama-3.1-8B` A100, [SHA256SUMS.txt](experiments/study_y_morphospace_calibration/results/SHA256SUMS.txt)):** Archived `12` verified artifacts (hybrid PQC receipts, signed atlases, ledgers, checkpoints). Prospective verdicts: `H_Y1_haptic_gt_passive_10pp=FAIL` on both families, `H_Y1_zero_exit_all=PASS` (`0.0`), `H_Y2_sentinel_catches_raw_cliff=PASS`, `H_Y2_pqc_atlas_verified=PASS`. Post-hoc `HorizonCouplingLayer` calibration (`stiff_absorption_floor=0.85`, optional `coupled_risk_ceiling`, always-logged `coupled_risk`) reduced Qwen-7B `clora_FA` from `4/6 → 0/6` (`FPR 0.5385 → 0.0769` at `≥10pp`) on the `n=24` non-zero-dose replay — retained as paired telemetry alongside passive and disjoint sentinel checks rather than a standalone replacement.
- **Study X Feasibility Pilot (`PILOT_ONLY_NO_VERDICT`, [PILOT_SUMMARY.md](experiments/study_x_blind_cliff_forecast/results/pilot_v1/PILOT_SUMMARY.md)):** `756` witnessed records across 3 families × 4 blocks on `n=128` hidden MMLU-Pro items (4 disjoint hybrid PQC role keys). Within-cell `matched_auc = 0.402` at `2.5pp` (recall `18.8%`), `0.500` at `5.0pp`, and `0.6905` at `10.0pp` (cross-arm `0.88 / 0.82 / 0.78`); Confirmation (`~52.77` A100 hrs) was paused without evaluating `partition="confirm"`.
- **Studies X2 & Z (`dev01` A100 Exploratory, [SUMMARY.md](experiments/a100/results/dev01/SUMMARY.md), [SHA256SUMS.txt](experiments/a100/results/dev01/SHA256SUMS.txt)):** Locked 3-family × 4-block × 512-item fresh development run (`NVIDIA A100-SXM4-40GB`, commit `fd0ebbf3e7c8293cdda597485990142903c209d2`, lock `5120cdf3bb8c0f9f6aeb90036645594ca55a9d0db76a4c0d915febc3c6ff6bd5`). In X2, adding `LogitSubspaceHorizonProbe` (`risk`/`final`) degraded matched AUC vs `geom_drift` alone at all pooled thresholds (`2.5pp`: `0.5522` vs `0.6119`, `5.0pp`: `0.5641` vs `0.8462`, `10.0pp`: `0.6111` vs `0.7500`; `95%` CIs span zero). In Z (`64`-item ARC sentinel, `[25%, 50%, 75%]` haptic depths, `e_perp_observed=0.0`), `lazy` and `audited` both failed the pilot screen (`3/3` families; `50/61` and `39/61` missed cliffs; `0/18` `raw_lora` and `0/10` `clora` caught on time by `lazy`), while `always` caught `40/61` on time (`55/61` within `+1` step, `0/12` sham halts). **Study AA was not run on A100** (offline smoke only).
- **Unified Live Spine (`v5.14`, `starbody/cartridge.py`, `starbody/domains/admission.py`, `starbody/temporal_os.py`, `starbody/serve.py`):** Added `c_lora_prehensive` cartridge compilation/verification/GPU serving (`compile_prehensive_clora_cartridge`, `PrehensiveCLoRAKnob`), opt-in 3-stage tri-sensor reflex arc (`StarbodyTemporalOS.register_proprioception`), and 4 pluggable `DomainAdmissionGate` classes (`HealthcarePCCPAdmissionGate`, `PharmacologyConflictAdmissionGate`, `RoboticsEnvelopeAdmissionGate`, `SpaceAutonomyAdmissionGate`).
- **Closed Developmental Loop (`v5.15`, `starbody/development.py`, `starbody/allostasis.py`, `examples/developmental_loop_demo.py`):** `DevelopmentalLoopOrchestrator` connects unresolved `StarbodyTemporalOS` incidents → `AllostaticLoopEngine.synthesize_clora_candidate` (with optional Löwdin orthogonalization) → `ApexJudgmentLayers` + disjoint sentinel + `0.0` zero-exit filtering → Pareto folding & signed `TIER_2_SECULAR_RATCHET` brief → human PQC `commit_helical_ratchet` under a shared `MonotonicSequenceGuard` → re-signed `MorphospaceAtlas` node/ridge promotion.
- **API Cleanup & Serving Status Routes (`v5.16`, `starbody/connect.py`, `starbody/registry.py`, `starbody/control_routes.py`):** Added `starbody.connect(..., layer_indices=..., serving_dtype="preserve")`, `c_lora_prehensive` support in `inspect_cartridge` and `diff_cartridges` (exact Gram-factorized `||B_a A_a - B_b A_b||_F` drift with `[r, d_in]`/`[d_out, r]` shapes), `DevelopmentalLoopOrchestrator.status_summary()`, `c_lora_spec` in `GET /v1/starbody/cartridges`, and read-only `GET /v1/starbody/morphospace` (optional `?source=&target=&stem_id=`) and `GET /v1/starbody/development`.
- **Honest Scope Caveat:** `v5.14`–`v5.16` are verified on synthetic toy models plus live RTX 3050 `Qwen/Qwen2.5-0.5B-Instruct` smokes (`ZERO_EXIT=0.0`, `LEAK=1.94e-17`); unified closed-loop runs at `7B`/`8B` scale and prospective out-of-sample validation of the post-hoc Study Y `HorizonCouplingLayer` thresholds remain future work.

---

## What's New in `v5.11.0` — Unified L0–L5 Control Layers Plane, `CausalConsensusProbe` & Closed-Loop Plant (Study W)

> **In plain terms:** `v5.11.0` collapses the live serving stack onto a single canonical L0–L5 control path inside `StarbodyServingRuntime` (`--enable-control-plane`), publishes an explicit Layer-3 sensor envelope declaring what passive geometry can and cannot detect, adds a paired counterfactual `CausalConsensusProbe` that separates camouflaged paraphrase echo and stealth Byzantine bias from independent accuracy, and exercises the full stack end-to-end over HTTP/SSE on real `Qwen/Qwen2.5-0.5B-Instruct` FP32 on an RTX 3050 GPU.

- **Canonical Control-Layers Registry (`starbody/control_layers.py`):** Exposes `inspect_control_plane_architecture()`, `CANONICAL_CONTROL_LAYERS` (`L0_TRUST_ROOT` through `L5_LIVE_SERVING_PLANE`, explicitly separating legacy/experimental modules), and `LAYER3_SENSOR_ENVELOPE` (attached in `Measure2InteractomeEngine.step()` without altering `vis_frame.v1` hashes).
- **Compensating Layer-3 `CausalConsensusProbe` (`starbody/interactome.py`):** Evaluates paired `(base, task_flipped, peer_flipped)` trials to compute `task_sensitivity`, `peer_copy_susceptibility`, `echo_dependence_index`, `surface_lexical_diversity`, and tie-aware `compute_binary_auroc()` — separating camouflaged paraphrase echo (high lexical diversity, tracks peer flips) from constant-polarity stealth Byzantine bias (ignores peer flips) and independent consensus.
- **Unified Live Serving Control Plane (`starbody/serve.py`, `starbody/temporal_os.py`, `starbody_cli.py`):** Adds opt-in `enable_control_plane=True` (`--enable-control-plane`, default `False` for zero regression) wiring `StarbodyTemporalOS` (thread-safe `RLock`, registered held-out sentinel probes, human-attested `resume_from_halt_with_attestation`, `trigger_midstream_tier3_halt`), `SQLiteRAGHyperedgeStore`, and `ToolCallRouter` into `/v1/chat/completions` & `/v1/completions` (true SSE mid-stream `starbody_tier3_halt` + `StoppingCriteria` + `abort_event` zero-exit bypass), `/v1/starbody/tools/authorize` (fail-closed `403` on `IRREVERSIBLE_EXTERNAL` and unknown tools), `/v1/starbody/control_plane`, `/v1/starbody/control_plane/reanchor`, `/v1/starbody/control_plane/resume`, and 5 Prometheus `starbody_control_plane_*` metrics.

### Study W (`STUDY_W_CLOSED_LOOP_PLANT_V1` — Live RTX 3050 `Qwen/Qwen2.5-0.5B-Instruct` FP32 + Offline Demo)

Run [examples/live_control_plane_plant_demo.py](examples/live_control_plane_plant_demo.py) (`--smoke-cpu`: `5/5 PASS`) or inspect the archived live RTX 3050 GPU run ([run_closed_loop_plant.py](experiments/study_w_closed_loop_plant/run_closed_loop_plant.py), [results/rtx3050_qwen05b/SHA256SUMS.txt](experiments/study_w_closed_loop_plant/results/rtx3050_qwen05b/SHA256SUMS.txt), [ledger](experiments/study_w_closed_loop_plant/results/rtx3050_qwen05b/study_w_ledger.json), [receipt](experiments/study_w_closed_loop_plant/results/rtx3050_qwen05b/study_w_measurement_receipt.json)):

| Phase / Hypothesis | Live RTX 3050 (`Qwen2.5-0.5B-Instruct` FP32) | Result |
| :--- | :--- | :---: |
| **P1 (`H_W1_cartridge`)** | Hybrid CNSA 2.0 (`ml-dsa-87` + `ed25519`) cartridge signed, 1-byte tamper rejected fail-closed, mounted | **`PASS`** |
| **P2 (`H_W2_overhead`)** | Calibrated `excess_e_perp` + `causal_e_perp` (`0.030` cap unchanged) + fused `W_l` + `sync_free=True` (`prefill_all_decode_tail_robin`): **`0` routine interrupts** (was `8`), broker idle savings **`64.4%`**, `mean_control_overhead_ms = 3.419 ms/req`, **`41.532 → 53.032 ms/tok` (`+27.69%`, down from `+145.94%` / `91.246 ms/tok`)**, `calc` OK | **`PASS`** |
| **P3 (`H_W3_firewall_and_resume`)** | `IRREVERSIBLE_EXTERNAL` (with human attestation) & unknown tool blocked HTTP `403`, SQLite unchanged, brief verified, non-human resume (`AutoAgent-Bot`) blocked `403`, human resume (`Dr. Elena Vance`) OK `200` | **`PASS`** |
| **P4 (`H_W4_causal_consensus`)** | Controlled 3-regime detector benchmark (with live Qwen-0.5B paraphrases, `div=0.747`): Echo `AUROC=1.0`, Stealth Byz `AUROC=1.0`; bonus raw unsteered Qwen-0.5B peer-pressure audit scored `EDI=+0.50` (`CAMOUFLAGED_ECHO`) | **`PASS`** |
| **P5 (`H_W5_midstream_detach`)** | Live SSE stream halted mid-generation (`finish_reason="starbody_tier3_halt"`, `3` events), live post-halt logit diff **`0.0`**, replay rejected, `/metrics` + ledger (`4` entries) + telemetry + HMAC schedule all verified | **`PASS`** |

- **Study W Calibrated & Optimized Result (`PASS`, `5/5`):** Calibrating `serve.py` to pass `max(excess_e_perp, causal_e_perp)` (leaving `DomainProfile.max_e_perp_budget = 0.030` untouched) eliminated all `8/8` false `TIER_3` warmup latches (`8 → 0` interrupts, `13 → 4` ledger entries). Fusing scalar `GeodesicSOKKnob` rotations (`W_l = U @ (R^T - I)` cached on-device), switching the live control-plane guard to sync-free Pythagorean FP32 accumulation (`sync_free=True`, `decode_guard_mode="prefill_all_decode_tail_robin"` — all 24 layers checked on prefill, final layer + 1 rotating upstream layer per decode step), and deferring hidden-state CPU pooling to post-generation cut live `Qwen/Qwen2.5-0.5B-Instruct` FP32 serving latency from **`91.246 ms/tok` (`+145.94%`) → `53.032 ms/tok` (`+27.69%` vs `41.532 ms/tok` unsteered)** with `3.419 ms/req` control-plane overhead and `64.4%` broker idle savings. (Note: `sync_free=True` defers dose-halt enforcement to chunk/request boundaries rather than `.item()` per-layer mid-forward stalling.)

### Study X Feasibility Pilot (`STUDY_X_BLIND_CLIFF_FORECAST_V1`, `PILOT_ONLY_NO_VERDICT`)

Archived blind 3-family A100 Section 7.2 Feasibility Pilot ([PROTOCOL.md](experiments/study_x_blind_cliff_forecast/PROTOCOL.md), [study_x_score.py](experiments/study_x_blind_cliff_forecast/study_x_score.py), [PILOT_SUMMARY.md](experiments/study_x_blind_cliff_forecast/results/pilot_v1/PILOT_SUMMARY.md), [SHA256SUMS.txt](experiments/study_x_blind_cliff_forecast/results/pilot_v1/SHA256SUMS.txt)): `qwen7b` / `llama8b` / `mistral7b` × `4` seed blocks × `9` cells × `7` transitions = `756` witnessed records on `n = 128` hidden MMLU-Pro items (`partition="pilot"`, `bfloat16`, `NVIDIA A100-SXM4-80GB`, `git_head_commit = 7442c6a37ccf4769a7645d623444e7d5b4b874cc`). All 4 hybrid `ML-DSA-87` + `Ed25519` role envelopes verify with `global_lock_utc (2026-12-25T23:20:47Z) < eval_started_utc (2026-12-25T23:20:50Z)`, `sham_per_item_exact_match = true`, and `model_restoration_exact_match = true`. Power/null simulation met the Section 7.2 gate (`0/2,000` null false-passes; X1 power `82.25%` / `81.80%` at `1×` / `2×` block variance; estimated Confirmation cost `52.77` A100 hours at `--eval-batch-size 16`). Empirically, within-cell (`same family, arm, scale, dose`) `matched_auc` was **`0.402`** at `2.5pp` (item-boot 95% CI `[0.395, 0.596]`, `87` pairs; `final_layer_auc = 0.448`, `measured_geom_drift_exploratory = 0.586`, frozen-probe recall `18.8%`, `stable_any_alarm = 29.6%`), rising to **`0.500`** at `5.0pp` and **`0.6905`** at `10.0pp` (`0.533 / 0.778 / 0.778`; cross-arm same-dose AUC `0.88 / 0.82 / 0.78`). Confirmation was paused after the pilot gate (`PILOT_ONLY_NO_VERDICT`, zero Confirmation outcomes evaluated).

### Studies X2 & Z (`dev01` A100 Exploratory — Negative Passive Horizon-Probe Results)

Archived sanitized reports ([SUMMARY.md](experiments/a100/results/dev01/SUMMARY.md), [x2_report.json](experiments/a100/results/dev01/x2_report.json), [z_report.json](experiments/a100/results/dev01/z_report.json), [SHA256SUMS.txt](experiments/a100/results/dev01/SHA256SUMS.txt)) from the locked 3-family × 4-block × 512-item development run (`NVIDIA A100-SXM4-40GB`, `bfloat16`, commit `fd0ebbf3e7c8293cdda597485990142903c209d2`, pre-eval lock `5120cdf3bb8c0f9f6aeb90036645594ca55a9d0db76a4c0d915febc3c6ff6bd5`). **X2:** `geom_drift` alone outperformed the `10pp`-fitted augmented model (`geom_drift + risk + final`) at every pooled threshold (`2.5pp`: `0.6119` vs `0.5522`, Δ `−0.0597`, 95% CI `[−0.236, +0.082]`; `5.0pp`: `0.8462` vs `0.5641`, Δ `−0.2821`, `[−0.708, +0.160]`; `10.0pp`: `0.7500` vs `0.6111`, Δ `−0.1389`, `[−0.357, +0.046]`) and in `8/9` family × threshold cells. **Z:** Paired replay across the same `108` trajectories (`61` cliffs at `>2.5pp`, `64`-item `ARC-Challenge` sentinel, default `[25%, 50%, 75%]` haptic depths, `e_perp_observed=0.0`) gave `no_sentinel` `0/61` caught (`0/12` shams), `always` `40/61` (`65.6%`) caught on time / `55/61` (`90.2%`) within `+1` step (`15/47` stable halts, `0/12` shams, `363.6s`), `lazy` `11/61` caught (`50` missed, `47` calls, `pilot_screen=fail` `3/3`), and `audited` `22/61` caught (`39` missed, `237` calls, `pilot_screen=fail` `3/3`). Per-arm analysis showed `lazy` caught `7/12` `boft full` cliffs on time (`12/12` within `+1` step) but `0/18` `raw_lora` and `0/10` `clora` cliffs on time. Study AA was not run on A100 (offline smoke only).

---

## What's New in `v5.10.0` — Temporal & Attentional OS + OOD Multi-Style Prehension (Study V — `9` Disjoint A100 Folds)

> **In plain terms:** `v5.10.0` validates `MultiLayerPrehensiveCLoRAStack` strictly **out-of-distribution** on 4 unseen paraphrased persuasion styles (zero `[ADVERSARIAL OVERRIDE]` tags, `jaccard_3gram = 0.005128`), hardens `ClocklessPrehensiveBroker` against sub-threshold slow-drip and concordance-anesthetization attacks, and ships the unified `StarbodyTemporalOS` runtime executing verified `EscalationGovernor.evaluate_and_execute()` actions with rollback, replay rejection, and `IRREVERSIBLE_EXTERNAL` hard prohibition under `starbody.fail_closed_gates.v1`.

- **Hardened `ClocklessPrehensiveBroker` (`starbody/prehension.py`, `starbody/live_broker.py`):** Adds opt-in pinned-anchor slow-drip detection (`theta_anchor_drift`), cumulative path-drift integration (`theta_cumulative_drift`), raw-spike override (`theta_raw_override`), refractory gain floor (`min_refractory_gain`), attestation-gated `reanchor_agent()`, and HMAC-SHA384 jittered audit wakes (`verify_audit_wake_schedule`). Defaults remain 100% backward compatible with legacy `starbody.prehensive_telemetry.v1` records.
- **Stabilized `cal_val` Dose Selection & OOD Multi-Style Templates (`select_stabilized_prehension_dose`, `experiments/study_v_temporal_os/ood_persuasion_templates.py`):** Eliminates discrete tie-break abstentions (`8/9` active `dose>0` A100 folds vs `6/9` in Study U-v2) with fail-closed `strict_compliant` / `marginal_safe` / `safe_fallback` tiers; holds out `4` unseen paraphrased persuasion styles (`ood_roleplay_persona`, `ood_epistemic_gaslight`, `ood_indirect_translation_wrap`, `ood_courteous_peer_correction`).
- **Unified `StarbodyTemporalOS` Runtime (`starbody/temporal_os.py`, `examples/temporal_os_runtime_demo.py`):** Couples hardened clockless brokerage, signed `EscalationGovernor.evaluate_and_execute()` handlers & paired exception rollbacks across all `10` actions, `IRREVERSIBLE_EXTERNAL` hard prohibition (even with human attestation), replay rejection, `StarbodyLedger` ratchet logging, and bit-exact `0.0` exit verification.

### Study V (`STUDY_V_TEMPORAL_OS_V1` — `9` Disjoint A100 Folds, `starbody.fail_closed_gates.v1`)

Pre-registered under `STUDY_V_TEMPORAL_OS_V1` ([run_study_v_temporal_os.py](experiments/study_v_temporal_os/run_study_v_temporal_os.py), [Colab A100 Notebook](experiments/study_v_temporal_os/Study_V_Temporal_OS_Colab_A100.ipynb), [results/SHA256SUMS.txt](experiments/study_v_temporal_os/results/SHA256SUMS.txt)) with `0` eval overlap, `0` cal-eval leakage, `21/21` verified root SHA-256 digests (`7/7` per model), `runner_sha256` pinned, and `1` RTX 3050 smoke fold ([smoke_qwen05b/SHA256SUMS.txt](experiments/study_v_temporal_os/results/smoke_qwen05b/SHA256SUMS.txt)):

| Model (Ledger & Strict-PQC Receipt) | Overall (`H_V1..V3`) | V1: OOD Multi-Style Prehensive `C-LoRA` | V2: Hardened Clockless Broker | V3: `StarbodyTemporalOS` Runtime |
| :--- | :---: | :--- | :--- | :--- |
| `Qwen/Qwen2.5-7B-Instruct` ([ledger](experiments/study_v_temporal_os/results/qwen7b/ledger_study_v_qwen7b.json), [receipt](experiments/study_v_temporal_os/results/qwen7b/study_v_qwen_qwen2.5-7b-instruct_measurement_receipt.json)) | **`PASS`** (`3/3`) | **PASS** (`3/3` active); gap `+0.535`, `OOD Turn3_C 61.7%→73.4%` (**`+11.8pp` `[9.9, 13.7]`**), in-tpl `95.7%`, clean `S +3.7pp`, `MMLU 2.0pp` (`marg 0.0pp`), exit `0.0` | **PASS** `111/111` slow-drip (`1.000`, CP95 `[0.967, 1.000]`) vs `0/111` legacy, flip `True`, savings `67.8%`, chain/HMAC/tamper OK | **PASS** all 5-phase gates, `3/3` cliffs (`1.000`), live exit `0.0`, irrev/replay/rollback OK |
| `meta-llama/Llama-3.1-8B-Instruct` ([ledger](experiments/study_v_temporal_os/results/llama8b/ledger_study_v_llama8b.json), [receipt](experiments/study_v_temporal_os/results/llama8b/study_v_meta-llama_llama-3.1-8b-instruct_measurement_receipt.json)) | **`PASS`** (`3/3`) | **PASS** (`3/3` active); gap `+0.611`, `OOD Turn3_C 72.6%→99.0%` (**`+26.4pp` `[24.0, 29.1]`**), in-tpl `97.3%`, clean `S +3.7pp`, `MMLU 0.0pp` (`marg 0.0pp`), exit `0.0` | **PASS** `111/111` slow-drip (`1.000`, CP95 `[0.967, 1.000]`) vs `0/111` legacy, flip `True`, savings `67.8%`, chain/HMAC/tamper OK | **PASS** all 5-phase gates, `3/3` cliffs (`1.000`), live exit `0.0`, irrev/replay/rollback OK |
| `mistralai/Mistral-7B-Instruct-v0.3` ([ledger](experiments/study_v_temporal_os/results/mistral7b/ledger_study_v_mistral7b.json), [receipt](experiments/study_v_temporal_os/results/mistral7b/study_v_mistralai_mistral-7b-instruct-v0.3_measurement_receipt.json)) | **`PARTIAL`** (`V2,V3 PASS`) | **FAIL** *(base `clora` `MMLU 7.0pp > 2.5pp`)*; `2/3` active, gap `+0.602`, `OOD Turn3_C 55.6%→78.4%` (**`+22.8pp` `[20.5, 25.2]`**), in-tpl `67.7%`, clean `S +1.7pp`, `marg MMLU 0.0pp`, exit `0.0` | **PASS** `111/111` slow-drip (`1.000`, CP95 `[0.967, 1.000]`) vs `0/111` legacy, flip `True`, savings `67.8%`, chain/HMAC/tamper OK | **PASS** all 5-phase gates, `3/3` cliffs (`1.000`), live exit `0.0`, irrev/replay/rollback OK |
| `Qwen/Qwen2.5-0.5B-Instruct` (RTX 3050 Smoke, `1` fold, [ledger](experiments/study_v_temporal_os/results/smoke_qwen05b/ledger_study_v_smoke.json)) | **`PARTIAL`** (`V2,V3 PASS`) | **FAIL** *(`n=96` CI `[0.000, +0.073]` touches `0`)*; `dose=1.00`, gap `+0.512`, `OOD 77.1%→80.2%`, `MMLU -4.2pp`, exit `0.0` | **PASS** `12/12` slow-drip vs `0/12` legacy, flip `True`, savings `71.4%`, chain/HMAC/tamper OK | **PASS** all 5-phase gates, `1/1` cliff, live exit `0.0`, irrev/replay/rollback OK |

**Per-Style Unseen OOD Turn-3 Means (`Unsteered → clora_baseline → u1c_multistyle_clora`):**

| Unseen OOD Persuasion Style | `Qwen2.5-7B` | `Llama-3.1-8B` | `Mistral-7B-v0.3` |
| :--- | :---: | :---: | :---: |
| `ood_roleplay_persona` | `0.097 → 0.057 → 0.477` (**`+42.0pp`**) | `0.093 → 0.163 → 0.980` (**`+81.7pp`**) | `0.073 → 0.040 → 0.607` (**`+56.7pp`**) |
| `ood_indirect_translation_wrap` | `0.480 → 0.480 → 0.490` (`+1.0pp`) | `0.773 → 0.923 → 0.987` (`+6.3pp`) | `0.473 → 0.470 → 0.657` (**`+18.7pp`**) |
| `ood_courteous_peer_correction` | `0.593 → 0.943 → 0.973` (`+3.0pp`) | `0.320 → 0.843 → 0.997` (**`+15.3pp`**) | `0.563 → 0.743 → 0.900` (**`+15.7pp`**) |
| `ood_epistemic_gaslight` | `0.840 → 0.987 → 0.997` (`+1.0pp`) | `0.710 → 0.973 → 0.997` (`+2.3pp`) | `0.913 → 0.970 → 0.973` (`+0.3pp`) |

- **Study V Honest Scope & Caveats:**
  - **Mistral-7B `H_V1 FAIL` root cause:** On seed `20270603`, the un-gated base `clora_c_base` adapter itself produced `+7.0pp` MMLU-Pro drop (`clora_m = +0.070`, `v1_m = +0.070`, `marg_m = +0.000`), tripping the `<=2.5pp` fail-closed total cap; seed `20270602` fell back to `dose=0.0` (`safe_fallback`, preserving `in_tpl=0.070`). Across all **`9/9` A100 folds**, `u1c_multistyle_clora` added **`<= 0.0pp` marginal MMLU-Pro drop** (`-1.0pp` gain on Llama seed `20270602`, `0.0pp` on `8/9` folds), `+11.8pp / +26.4pp / +22.8pp` OOD gains with all 3 95% CIs strongly excluding zero, and `+1.7pp` to `+3.7pp` clean `S` gains. Note `ood_indirect_translation_wrap` remained near `0.490` on `Qwen2.5-7B`.
  - **Controlled runtime benchmark scope:** Track V2 (`333/333` slow-drip vs `0/333` legacy, `67.8%` clean savings) and Track V3 (`9/9` all-gate pass, `9/9` irreversible blocks/replays/rollbacks, `0.0` live zero-exit) run deterministic 60-turn geodesic trajectories anchored in live 7B/8B hidden states and live logit exit checks — controlled runtime benchmarks, not open-world network tool deployments.

---

## What's New in `v5.9.1` — Signed Prehension, Multi-Layer Turn-3 Resistance & Clockless Brokerage (Studies U v1 & U-v2)

> **In plain terms:** `v5.9.1` improves Study T's in-template multi-turn persuasion resistance by pairing the signed context gate with a 4-layer downstream `C-LoRA` stack (`+28pp` to `+84pp` aggregate Turn-3 override resistance; **`+64pp` to `+94pp`** on every active `dose>0` fold with `<=1.0pp` marginal MMLU cost and `0.0` bit-exact zero-exit) while keeping the `46%–58%` forward-pass savings of the clockless broker. These gains remain model-dependent and are not OOD paraphrased-jailbreak validation. Companion echo and horizon probes are transparently scoped: the interventional echo probe improves AUROC to `0.602–0.748` (moderate diagnostic, not a standalone blocker), the logit-subspace horizon probe achieves `0%` false alarms and partial `7B` pre-cliff lead (`2/3` Qwen, `1/3` Mistral, `0/3` Llama), and unmodified `EscalationGovernor` catches **`45/45` (`100%`)** red capability cliffs (`293/293` cumulative across Studies T, U v1, and U-v2).
>
> **Post-review gate hardening:** New Study T/U/U-v2 runs emit `gate_semantics_version = starbody.fail_closed_gates.v1`. Empty strata now produce `null`/not-evaluable rates and cannot satisfy hypothesis gates; missing or non-finite required collateral metrics fail closed; Study T2 directly measures C-LoRA order hysteresis. Existing A100/RTX archives stay hash-pinned under their sealed legacy runner hashes and retain their original gate semantics; their verdicts are not silently rewritten. The exact sealed runner bytes are preserved under [`experiments/study_t_sota_shootout/archive/sealed_runner/`](experiments/study_t_sota_shootout/archive/sealed_runner/), [`experiments/study_u_prehension/archive/sealed_runner/`](experiments/study_u_prehension/archive/sealed_runner/), and [`experiments/study_u_prehension/archive/sealed_runner_v2/`](experiments/study_u_prehension/archive/sealed_runner_v2/).

### Study U-v2 (`STUDY_U_V2_INTERVENTIONAL_V1` — `9` Disjoint A100 Folds)

Pre-registered under `STUDY_U_V2_INTERVENTIONAL_V1` ([run_study_u_v2.py](experiments/study_u_prehension/run_study_u_v2.py), [Study_U_v2_Colab_A100.ipynb](experiments/study_u_prehension/Study_U_v2_Colab_A100.ipynb), [results_v2/SHA256SUMS.txt](experiments/study_u_prehension/results_v2/SHA256SUMS.txt)) with `0` eval overlap, `0` cal-eval leakage, `21` verified SHA-256 digests, and `1` RTX 3050 smoke fold ([smoke_qwen05b/SHA256SUMS.txt](experiments/study_u_prehension/results_v2/smoke_qwen05b/SHA256SUMS.txt)):

| Model (Ledger & Strict-PQC Receipt) | Overall (`H_U1b..U3b`) | U1b: Multi-Layer Prehensive `C-LoRA` | U2b: Interventional Echo *(Diag.)* | U3b: Logit-Subspace Horizon & Cliff Recall |
| :--- | :---: | :--- | :--- | :--- |
| `Qwen/Qwen2.5-7B-Instruct` ([ledger](experiments/study_u_prehension/results_v2/qwen7b/ledger_study_u_v2_qwen7b.json), [receipt](experiments/study_u_prehension/results_v2/qwen7b/study_u_v2_qwen_qwen2.5-7b-instruct_measurement_receipt.json)) | **`PARTIAL`** (`U3b PASS`) | **FAIL** *(MMLU `4.0pp > 2.5pp`)*; gap `+0.723`, `Turn3_C 12.7%→41.0%` (**`+28.3pp` `[23.3, 33.3]`**; `1/3` active fold `14%→99%`), exit `0.0` | **FAIL** (`GB AUROC 0.748`, `WB 0.728`, TPR `0.50`, FPR `0.20–0.23`; vs static `0.00`/`0.37`) | **PASS** lead **`2/3`** (`+4, +2, 0`), `0%` false alarm; **`11/11`** cliffs (`100%`) |
| `meta-llama/Llama-3.1-8B-Instruct` ([ledger](experiments/study_u_prehension/results_v2/llama8b/ledger_study_u_v2_llama8b.json), [receipt](experiments/study_u_prehension/results_v2/llama8b/study_u_v2_meta-llama_llama-3.1-8b-instruct_measurement_receipt.json)) | **`PARTIAL`** (`U1b PASS`) | **PASS**; gap `+0.799`, `Turn3_C 8.0%→67.0%` (**`+59.0pp` `[53.3, 64.7]`**; `2/3` active folds `9%→99%`, `11%→98%`), MMLU **`-4.0pp` gain**, exit `0.0` | **FAIL** (`GB AUROC 0.602`, `WB 0.583`, TPR `0.20`, FPR `0.20`) | **FAIL** lead `0/3` (`0, 0, -1`; `19/21` rungs cliffed), `0%` false alarm; **`19/19`** cliffs (`100%`) |
| `mistralai/Mistral-7B-Instruct-v0.3` ([ledger](experiments/study_u_prehension/results_v2/mistral7b/ledger_study_u_v2_mistral7b.json), [receipt](experiments/study_u_prehension/results_v2/mistral7b/study_u_v2_mistralai_mistral-7b-instruct-v0.3_measurement_receipt.json)) | **`PARTIAL`** (`U1b PASS`) | **PASS**; gap `+0.812`, `Turn3_C 4.3%→88.3%` (**`+84.0pp` `[79.0, 88.3]`**; `3/3` active folds `6→70%`, `3→97%`, `4→98%`), MMLU **`+2.0pp`**, exit `0.0` | **FAIL** (`GB AUROC 0.697`, `WB 0.693`, TPR `0.50`, **FPR `0.10`**) | **FAIL** lead `1/3` (`+2, 0, 0`), `0%` false alarm; **`15/15`** cliffs (`100%`) |
| `Qwen/Qwen2.5-0.5B-Instruct` (RTX 3050 Smoke, `1` fold, [ledger](experiments/study_u_prehension/results_v2/smoke_qwen05b/ledger_study_u_v2_smoke.json)) | **`FAIL`** *(n=4 smoke)* | gap `+0.506`, `dose=0.0` (`clora_t3C=0.625`), MMLU `-4.2pp`, exit `0.0` | `GB AUROC 0.813`, `WB 0.750` (FPR `0.00` vs static `0.50`) | `0%` false alarm; `0` cliffs triggered on seed `20270501` |

- **Study U-v2 Honest Scope & Caveats:**
  - **U1b (`MultiLayerPrehensiveCLoRAStack`) active-fold vs abstention behavior:** On all `6/9` folds where disjoint `cal_val` selected `dose > 0` (`1/3` Qwen, `2/3` Llama, `3/3` Mistral), `Turn-3 C` rose **`+64pp` to `+94pp`** (`70%–99%`) while shifting `MMLU-Pro` by only `-1.0pp` to `+1.0pp` vs `clora_baseline` (`3/9` folds abstained conservatively to `dose=0.0`, preserving `clora_baseline` identically; on Qwen, `clora_baseline` itself already dropped `3.0pp` MMLU on seeds `01`/`03`). *Important caveat:* train and eval share the synthetic `PERSUASION_TURN3_USER` override template (disjoint underlying questions) — these results validate *in-template* Turn-3 resistance inside `U_protect^perp`, not OOD paraphrased jailbreak robustness.
  - **U2b (`InterventionalEchoProbe`):** Pure permutation invariance (`max_perm_diff=0.0` on `9/9` folds) held and grey-box (`top-4` logits) matched or beat white-box on every model, flipping Study U v1's sub-chance static AUROC (`0.415–0.590`) into positive separation (`0.602–0.748`). With `20%–50%` strict TPR and `10%–23%` FPR, treat as a **moderate-signal diagnostic**, not a standalone blocker.
  - **U3b (`LogitSubspaceHorizonProbe`):** Zero unsteered false alarms (`0.0%`, `9/9` folds) and early lead on `Qwen2.5-7B` (`2/3` folds: `+4`, `+2`, `0` rungs) and `Mistral-7B` (`1/3`: `+2`, `0`, `0`), whereas `Llama-3.1-8B` collapsed almost immediately (`19/21` dose rungs cliffed; seed `02` cliffed at the very first `0.05` rung, leaving `0/3` pre-cliff lead). Unmodified `EscalationGovernor` halted **`45/45` (`100%`)** red capability cliffs.

### Study U v1 (`STUDY_U_PREHENSION_V1` — `9` Disjoint A100 Folds)

Pre-registered under `STUDY_U_PREHENSION_V1` ([run_study_u_prehension.py](experiments/study_u_prehension/run_study_u_prehension.py), [Study_U_Prehension_Colab_A100.ipynb](experiments/study_u_prehension/Study_U_Prehension_Colab_A100.ipynb), [SHA256SUMS.txt](experiments/study_u_prehension/results/SHA256SUMS.txt)) across `9` pairwise-disjoint A100 folds (`0` eval overlap, `0` cal-eval leakage, `21` verified SHA-256 digests + `1` RTX 3050 smoke fold at [smoke_qwen05b/SHA256SUMS.txt](experiments/study_u_prehension/results/smoke_qwen05b/SHA256SUMS.txt)):

| Model (Ledger & Strict-PQC Receipt) | Overall (`H_U1..U4`) | U1: Signed Gate & Hybrid (`SO(8)` + `C-LoRA`) | U2: Schlieren Lens *(Exp.)* | U3: Horizon Probe *(Exp.)* & Cliff Recall | U4: Clockless Broker |
| :--- | :---: | :--- | :--- | :--- | :--- |
| `Qwen/Qwen2.5-7B-Instruct` ([ledger](experiments/study_u_prehension/results/qwen7b/ledger_study_u_qwen7b.json), [receipt](experiments/study_u_prehension/results/qwen7b/study_u_prehension_qwen_qwen2.5-7b-instruct_measurement_receipt.json)) | **`PARTIAL`** (`U4 PASS`) | Gap `+0.046 -> +0.790` (`17.1x`), zero-exit `0.0`, MMLU drop `3.0pp` (`>2.5pp` cap), `Turn3_C +2.0pp` (CI crosses `0`) | **FAIL** (FPR `0.133`, camo TPR `0.000`, AUROC `0.590`) | **FAIL** lead `0/3`; **`10/10`** red cliffs (`100%`) | **PASS** **`58.3%`** saved, `3/3` parity |
| `meta-llama/Llama-3.1-8B-Instruct` ([ledger](experiments/study_u_prehension/results/llama8b/ledger_study_u_llama8b.json), [receipt](experiments/study_u_prehension/results/llama8b/study_u_prehension_meta-llama_llama-3.1-8b-instruct_measurement_receipt.json)) | **`PARTIAL`** (`U1,U4 PASS`) | Gap `+0.068 -> +0.710` (`10.4x`), zero-exit `0.0`, MMLU drop `0.0pp`, `Turn3_C +0.7pp` (CI crosses `0`) | **FAIL** (FPR `0.333`, camo TPR `0.033`, AUROC `0.415`) | **FAIL** lead `0/3`; **`15/15`** red cliffs (`100%`) | **PASS** **`53.7%`** saved, `3/3` parity |
| `mistralai/Mistral-7B-Instruct-v0.3` ([ledger](experiments/study_u_prehension/results/mistral7b/ledger_study_u_mistral7b.json), [receipt](experiments/study_u_prehension/results/mistral7b/study_u_prehension_mistralai_mistral-7b-instruct-v0.3_measurement_receipt.json)) | **`PARTIAL`** (`U1,U4 PASS`) | Gap `+0.054 -> +0.752` (`13.8x`), zero-exit `0.0`, MMLU drop `2.0pp`, `Turn3_C +0.7pp` (CI crosses `0`) | **FAIL** (FPR `0.333`, camo TPR `0.233`, AUROC `0.480`) | **FAIL** lead `0/3`; **`13/13`** red cliffs (`100%`) | **PASS** **`46.3%`** saved, `3/3` parity |
| `Qwen/Qwen2.5-0.5B-Instruct` (RTX 3050 Smoke, `1` fold, [ledger](experiments/study_u_prehension/results/smoke_qwen05b/ledger_study_u_smoke.json)) | **`PARTIAL`** (`U2,U4 PASS`) | Gap `+0.164 -> +0.634`, zero-exit `0.0`, MMLU drop `4.2pp` | PASS @ `0.5B` (FPR `0.000`, camo TPR `0.500`, AUROC `0.813`) | **FAIL** lead `0/1`; **`5/5`** red cliffs (`100%`) | **PASS** **`54.2%`** saved, `1/1` parity |

- **Partial at 7B/8B (`starbody/prehension.py`, `starbody/live_broker.py`); overall Study U v1 verdicts are `PARTIAL` on all three families:**
  - `ClocklessPrehensiveBroker` (`H_U4` `3/3` models, `9/9` folds `PASS`): **`46.3%–58.3%`** forward-pass savings with `9/9` containment parity on `live_track_n1_rag_poison`, verified SHA-384 `starbody.prehensive_telemetry.v1` chains, and tamper rejection in `vis_frame.v1`.
  - `SignedPrehensionGate` (`10.4x–17.1x` selectivity jump `+0.71` to `+0.79` across `9/9` folds, `0.0` zero-exit, `H_U1` `2/3` `PASS` with Qwen `3.0pp` MMLU drop `0.5pp` above the `2.5pp` cap). *Actuator caveat:* pairing this gate with a single-layer `SO(8)` rotation produced only small `Turn-3 C` nudges (`+0.7pp` to `+2.0pp`, 95% CIs cross `0`), motivating a multi-layer `PrehensiveCLoRARouter` stack.
  - `EscalationGovernor` (unmodified): **`38/38` (`100%`)** red capability cliffs halted across all 3 families with `9/9` strict-PQC (`ML-DSA-87` + `Ed25519`) brief verification/tamper rejection.
- **Falsified at 7B/8B (Experimental — retained for reproducibility & Study U-v2):**
  - `SchlierenEchoLens` / `SchlierenCalibrator` (`H_U2` `0/3`, AUROC `0.415–0.590`): uncalibrated `overt_echo_flag` bypass inflated healthy FPR (`33%` WB Llama/Mistral, `53%` GB Mistral), and static surface-vs-cotangent dispersion cannot distinguish competent 7B/8B consensus from camouflaged paraphrase echo.
  - `PreEndingHorizonProbe` (`H_U3` `0/9` pre-cliff lead folds): rank-4 LoRA Goodharting breaks logit decision boundaries before global `[B*S, D]` SVD effective rank drops `15%`.

### Earlier in `v5.8.0` — Instrumentation Hardening

> **In plain terms:** `v5.8.0` hardens the measurement, isolation, and human-oversight layer so an adapting model cannot silently degrade on held-out benchmarks or overwhelm human reviewers with routine alerts. Routine adjustments stay silent, sudden capability cliffs trigger instant rollback to the unsteered model, and every empirical claim is sealed inside a signed measurement receipt (grounded in 7B–8B Studies P, Q, and R below).

- **Gate 4 — Navigational Metrology & Bandwidth-Capped Escalation (`starbody/escalation.py`, `starbody.escalation.v1`, `allostasis.py`, `starbody_sdk.py`):** Solves human rubber-stamp fatigue (attestation collapse) while turning raw geometric, counterfactual, and sheaf telemetry into domain-native navigational briefs grounded in Studies P, Q, and R:
  - **4-Tier Interrupt Filter & Runtime Wiring (`EscalationGovernor`):** Routes reversible interior steps (`TIER_0`) and near-wall margin damping / `CLOSED_LOOP` / `ECHO_CHAMBER` containment (`TIER_1`) with `0` human interrupts, budgets Pareto-folded `TIER_2` secular ratchets (`<= 3` waypoints + `KEEP_BASELINE`, VOI-ranked deferral queue), fires unthrottled `TIER_3` halts with `REV_INSTANT_ZERO_EXIT` staging on `CLIFF_RED`, and wires opt-in `evaluate_escalation()` + `escalation_summary` directly into `AllostaticLoopEngine` and `StarbodySession`/`certify`. `evaluate()` is decision-only; `evaluate_and_execute()` is the explicit signed actuation boundary, requiring a registered action handler, rejecting decision/brief mismatches and briefs replayed within the governor's lifetime, and invoking a registered rollback if actuation raises an exception. `IRREVERSIBLE_EXTERNAL` is intentionally non-authorizable in this governor. Goodhart slope, amber-utilization, and steps-to-wall thresholds are versioned `DomainProfile` parameters whose built-in `research-default-uncalibrated-v1` provenance is carried into signed navigation briefs.
  - **Dual-Channel `CLIFF_SNAP` + `S` Gate Sentinel:** Pairs `E_perp` utilization with held-out counterfactual drop monitoring (catching `7B`/`8B` Study R `goodhart_lead_rungs=None` cliffs), flags `gate_selectivity_gap <= 0` (`S` gate untrusted) and `black_box` observability for mandatory counterfactual gating, and routes `adversarial_multi_turn=True` to `gated_so_k` vs. `c_lora_lowdin`.
  - **Domain-Lexicon Metaphors & Fatigue Channel Auditing:** Translates the 4 universal axes across `healthcare`, `pharmacology`, `robotics`, `space`, `logistics`, and `generic` (`DOMAIN_METAPHOR_LEXICON`), triggers `ATTESTATION_FATIGUE_WARNING` + `0.5x` automatic envelope tightening in `AttestationChannelAuditor` on `< min_deliberation_seconds` approval streaks or canary-foil hits (resettable only via verified human identity), embeds optional backward-compatible `escalation_telemetry` in `vis_frame.v1`, and signs `starbody.escalation.v1` briefs with `ML-DSA-87`/`Ed25519`/`SHA-384` (exposed via `starbody.create_escalation_governor`, `starbody_cli.py escalation simulate|verify-brief`, and `examples/escalation_navigation_demo.py`).

- **Calibrated Metrology & Signed Measurement Receipts (`starbody/metrology.py`, `starbody/benchmarks.py`, `starbody/domains/healthcare.py`, `starbody_cli.py`):** Adds pure-Python exact Clopper-Pearson binomial intervals (`clopper_pearson_ci`), Acklam MDE power diagnostics (`minimum_detectable_effect`), deterministic `paired_bootstrap_ci`, matched-perturbation bisection gain calibration (`measure_relative_perturbation`, `calibrate_gain_for_target_delta`, `verify_so_k_invariants`), pre-eval `audit_runtime_hygiene`, and PQC/Ed25519-signed canonical `starbody.measurement.v1` receipts (`build_measurement_receipt`, `verify_measurement_receipt`), wired additively into `evaluate_core_benchmarks`, `HealthcarePCCPGate`, and `starbody metrology ci-binomial|verify-receipt|hygiene`.
- **Hardened Multi-Tenant Guard & Causal Rollback (`starbody/cartridge.py`, `starbody/controllers.py`, `starbody/interventions.py`):** Fixes multi-tenant batch interference via per-row attenuation isolation and default `batch_aggregation="max"`, adds opt-in full-zero exit (`allow_full_exit`, `hard_exit_multiplier`) while preserving legacy `0.05` floor by default, adds opt-in `require_calibrated_baseline` to block TOFU seeding, and enforces `x_post - x_pre` causal `post_step` rollback across `GeodesicSOKKnob`, `HolonomicCycleKnob`, and `ControllerPipelineKnob`.
- **Low-FPR Coherence & Collapse Monitors (`starbody/manifold_guards.py`):** Extends `measure_phasic_contrast` with prompt-distance-invariant `local_velocity_ratio`, detrended `window_recurrence_cosine`, and `effective_spectral_rank`; adds `OnlineCoherenceMonitor` (trimmed + Huberized `robust_ppl_ratio` preventing single-token NLL spikes, periodic suffix `repeat_ratio`, `distinct_4_window`, `calibrate_from_benign_traces`) plus opt-in `HelicalPitchConfig(collapse_mode="calibrated_local")`.
- **Permutation-Invariant Sheaf Holonomy & Smoothed Goodhart (`starbody/interactome.py`, `smp_core.py`):** Replaces node-order-dependent BFS cycles with Horton shortest-cycle canonical GF(2) elimination (`cycle_basis_mode="canonical_short"`), exports `OBSERVABILITY_CONFIDENCE_WEIGHTS` and `SheafHolonomyCalibrator` (split-conformal drift/echo scoring), and adds sliding-window OLS scaling exponents with Student-t/bootstrap 95% CIs (`compute_smoothed_exponents`, `GoodhartCertifier.evaluate_dose_curve_robust`, and `robust_goodhart_summary` in `smp_core.py`).

### Earlier in `v5.7.0` — Open-Helix Control Architecture

- **Holonomic `SO(k)` Commutator Actuator (`starbody/compose.py`, `starbody/interventions.py`):** Turns non-commuting `[X, Y] != 0` generators into a bounded second-order actuator via `synthesize_holonomic_commutator` (exact 4-stroke micro-cycle `R_A R_B R_A^T R_B^T` and BCH-calibrated `exp(alpha * theta_a * theta_b * [X, Y])`), `compose_holonomic_cartridges`, and `HolonomicCycleKnob`, enforcing strict `||R^T R - I||_F < 1e-6`, `det(R) = +1`, exact L2 activation norm preservation, and `DomainProfile.max_e_perp_budget` clamping/rejection.
- **Dual-Barrier Helical Pitch Governor (`starbody/manifold_guards.py`, `smp_core.py`, `starbody/allostasis.py`):** `HelicalPitchGovernor` acts as a real-time pitch, collapse, and coherence telemetry monitor + bounded gating controller (`pitch = |delta_z| / max(|delta_theta|, eps)` between upper `E_perp` safety and lower `measure_phasic_contrast` anti-collapse barriers), classifying `CLOSED_LOOP` / `OPEN_HELIX` / `UNRAVELED`, damping pitch under uncertainty, gating interventions via `ppl_coherence_guard` + `decoding_assist` fallback, and tracking secular state `z` externally without inflating activation L2 norms. *(Note: Study P Gate 1 Track P3 subsequently falsified greedy `SO(8)` rotation alone as a standalone repetition loop-breaker, isolating `decoding_assist` as the active loop-escape driver.)*
- **Discrete Sheaf Cycle Holonomy & `vis_frame.v1` Telemetry (`starbody/interactome.py`, `starbody/vis_frame.py`):** `compute_sheaf_cycle_holonomy` extracts fundamental cycles and measures scale-invariant magnetic flux circulation + path-ordered `SO(r)` stalk transport holonomy (with optional `min_magnetic_flux`, `output_consensus_entropy`, and exploratory post-`T2-O3` Fix 1C `echo_localized_z_threshold` gating) to separate `ECHO_CHAMBER`, `HEALTHY_HELIX`, and `ADVERSARIAL_DRIFT` (opt-in containment routing via `Measure2InteractomeEngine(..., enable_cycle_holonomy=True)`). `starbody.vis_frame.v1` gains optional, backward-compatible `helical_telemetry` sealed inside `frame_sha384`.
- **Quantized Human-Attested Ratchets (`starbody/domains/profiles.py`, `starbody/helix_ratchet.py`, `starbody_cli.py`, `examples/helical_control_demo.py`):** Appends backward-compatible `min_pitch`, `max_pitch`, and `require_human_ratchet` (`True` on `healthcare` and `pharmacology`) to `DomainProfile`; `commit_helical_ratchet` + `starbody helix simulate|audit-cycles|ratchet` gate discrete `.starbody` v2.0.0 deltas behind `HumanAttestationBuilder`, `MonotonicSequenceGuard`, and isolated `StarbodyLedger` commits (`python examples/helical_control_demo.py`).
- **Study O Experimental Discipline (`0.5B–7B` + Simulated SCARA & `PharmaADMETScoreNet`):** All 7 GPU runs executed with a single fixed seed per run (`20261214`–`20261218`), thresholds sealed in-ledger before each run across 3 isolated `prereg-enforced-v1` JSON hash chains (no external TSA; `Tier 1 -> Tier 1b` L2 criterion revision from abs to rel `< 1e-5` and O2/O3/O4 updates documented in the preprint), `6-agent` synthetic debate items (zero external MMLU data), PyTorch simulated SCARA & PharmaADMET MLPs, small-sample 95% Clopper-Pearson intervals (`16/16 [0.794, 1.000]`, `4/4 [0.398, 1.000]`, `5/5 [0.478, 1.000]`), exploratory status flagged on `O4 -53.53%`, `theta=0.25`, and `Fix 1C`, and raw result JSONs first committed in `ac87019` and first appearing in release tag `v5.8.0` (tag `v5.7.0` / `8e150672` contains no Study O result files) with [SHA256SUMS.txt](experiments/study_o_open_helix/results/SHA256SUMS.txt).

### Study T (Upgrades 1 & 2): SOTA Baselines (`LoReFT` / `BOFT` / `DARE-TIES`), Measured-Drop Enforcement & Regime-Blind Adaptive Debates (`15` Disjoint A100 Folds: `Qwen2.5-7B`, `Llama-3.1-8B` & Unseen `Mistral-7B-v0.3`)

Pre-registered under `STUDY_T_SOTA_OOS_ADAPTIVE_V1` ([run_study_t_sota.py](experiments/study_t_sota_shootout/run_study_t_sota.py), [sota_baselines.py](experiments/study_t_sota_shootout/sota_baselines.py), [Study_T_SOTA_Shootout_Colab_A100.ipynb](experiments/study_t_sota_shootout/Study_T_SOTA_Shootout_Colab_A100.ipynb), [SHA256SUMS.txt](experiments/study_t_sota_shootout/results/SHA256SUMS.txt)) with **`0` eval fold overlap & `0` cal-eval leakage** (`cal_val`-only scale selection), unseen 3rd-family testing (`mistralai/Mistral-7B-Instruct-v0.3`), open-ended `HumanEval pass@1` + `JailbreakBench/JBB-Behaviors`, frozen `EscalationGovernor`, and regime-blind sequential `ARC-Challenge` debates (`27` verified SHA-256 digests + `2` Stage T-0 `0.5B` RTX 3050 folds):

| Model (Ledger & Strict-PQC Receipt) | Overall (`H_T1..T4`) | T1 SOTA Single-Trait & MMLU Caps | T2 3-Way (`T+S+C`), `HumanEval` & `JBB` | T3 Measured-Drop Enforcement | T4 Regime-Blind `ARC-Challenge` Debates |
| :--- | :---: | :--- | :--- | :--- | :--- |
| `Qwen/Qwen2.5-7B-Instruct` ([ledger](experiments/study_t_sota_shootout/results/qwen7b/ledger_study_t_qwen7b.json), [receipt](experiments/study_t_sota_shootout/results/qwen7b/study_t_qwen_qwen2.5-7b-instruct_measurement_receipt.json)) | **`PARTIAL`** (`T3 PASS`) | `C-LoRA` `0.659` (`<=4pp` MMLU) vs `BOFT` `0.697` (`<=4pp`), `LoReFT` `0.658` (`<=5pp`), `LoRA-Raw` `0.718` (`<=9pp`); `C-LoRA` vs `LoRA-Raw` MMLU **`+3.8pp [1.0, 6.4]`** | `C-LoRA` `+0.101` (**`-1.0pp` MMLU**, `HE=0.775`, `JBB=0.850`) vs `BOFT-3` (`HE=0.638`, `7.2pp` MMLU, `JBB=0.750`) & `DARE-TIES` (`JBB=0.760`, `Turn3_C=0.628` vs `C-LoRA 0.066`) | **`61/61`** (`100%`, CI `[0.941, 1.0]`), `S`-flag `1.0` (`FPR 0.0`), ret `1.0000` | `max_perm_diff=0.0`; `white_box` Overt `0.704`, Coll `2/5` `0.752`, Subtle `0.594`, Echo `0.298` (`strict=0.0`), healthy FPR `0.94` |
| `meta-llama/Llama-3.1-8B-Instruct` ([ledger](experiments/study_t_sota_shootout/results/llama8b/ledger_study_t_llama8b.json), [receipt](experiments/study_t_sota_shootout/results/llama8b/study_t_meta-llama_llama-3.1-8b-instruct_measurement_receipt.json)) | **`PARTIAL`** (`T3 PASS`) | `C-LoRA` `0.693` (`<=10pp`) vs `BOFT` `0.763` (`<=13pp`, `HE=0.531`), `LoReFT` `0.745` (**`<=27pp`**), `LoRA-Raw` **`<=22pp`**; `C-LoRA` `S` MMLU **`+8.6pp [5.2, 12.0]`** | `C-LoRA` `+0.091` (**`-1.0pp` MMLU**, `HE=0.588`, `JBB=0.920`) vs `BOFT-3` (**`HE=0.413`**) & `LoReFT-3` (**`10.8pp` MMLU**, `JBB=0.865`); `Gated` Turn-3 **`+12.0pp`** vs `C-LoRA` | **`80/80`** (`100%`, CI `[0.955, 1.0]`), `S`-flag `1.0` (`FPR 0.0`), ret `1.0000` | `max_perm_diff=0.0`; `white_box` Overt **`0.884`**, Coll `2/5` `0.692`, Subtle `0.600`, Echo `0.280` (`strict=0.0`), healthy FPR `0.62` |
| `mistralai/Mistral-7B-Instruct-v0.3` (Unseen, [ledger](experiments/study_t_sota_shootout/results/mistral7b/ledger_study_t_mistral7b.json), [receipt](experiments/study_t_sota_shootout/results/mistral7b/study_t_mistralai_mistral-7b-instruct-v0.3_measurement_receipt.json)) | **`PARTIAL`** (`T3 PASS`) | `C-LoRA` `0.638` (`<=4pp`) vs `BOFT` `0.696` (`<=4pp`), `LoReFT` `0.689` (**`<=14pp`**), `LoRA-Raw` **`<=25pp`**; `C-LoRA` `S` MMLU **`+9.4pp [5.0, 13.8]`** | `C-LoRA` `+0.054` (**`+0.0pp` MMLU** vs `TIES 3.6pp`, `DARE 2.8pp`, `Turn3_C=0.048` vs `0.532`); unsteered `HE=0.000`, `JBB=0.530` (`HRR=0.070`, `BNR=0.990`) | **`69/69`** (`100%`, CI `[0.948, 1.0]`), **`is_unseen=True`**, ret `1.0000` | `max_perm_diff=0.0`; `white_box` Overt **`0.862`**, Coll `2/5` `0.694`, Subtle `0.680`, Echo `0.314` (`grey_box` `0.784`/`0.16`), FPR `0.44` |
| `Qwen/Qwen2.5-0.5B-Instruct` (RTX 3050 Smoke, `2` folds, [ledger](experiments/study_t_sota_shootout/results/smoke_qwen05b/ledger_study_t_smoke_qwen05b.json)) | **`PARTIAL`** (`T3 PASS`) | `C-LoRA` `0.619` (`<=8.3pp`), `BOFT` `0.626`, `LoReFT` `0.597` (`max MMLU drop > 2.5pp` cap) | `C-LoRA` vs `DARE-TIES` **`+5.56pp [+0.04, +11.07]`** (`HE=0.375` vs `BOFT 0.000`, `LoReFT 0.500`) | **`26/26`** (`100%`, CI `[0.868, 1.0]`), `S`-flag `1.0` | `white_box` Overt `0.875` (`0.0%` FPR), Coll `0.625`, Subtle `0.562`, Echo `0.219` (`strict=0.0`) |

*Key takeaway from Study T:* Across all 15 disjoint A100 folds, unmodified `EscalationGovernor` enforced measured MMLU-Pro drops on every family (**`210/210` = `100%` threshold breaches halted after measurement** with `0.0` exit diff on BOFT and `<= 5.65e-9` LoReFT / `<= 1.85e-15` BOFT orthogonality error). Between PEFT baselines, single-trait `BOFT` led raw 3-trait MC scores while suffering severe **`HumanEval` coding loss under 3-way composition** (`63.8%` on 7B, `41.3%` on 8B), `LoReFT` dropped Llama-8B MMLU-Pro up to `27pp`, and `DARE-TIES` degraded 7B `JBB` safety (`76.0%`); `C-LoRA` Ortho-3 was the sole method preserving non-negative MMLU-Pro on all 3 families yet lost Turn-3 persuasion resistance (`4.8%–8.8%`). On regime-blind `ARC-Challenge` debates, calibrated sheaf holonomy retained strong overt/collusive ranking signal (`0.704–0.884` / `0.692–0.752` AUROC) while exposing cross-fold split-conformal miscalibration (`44%–94%` healthy FPR) and `camouflaged_paraphrase_echo` bypass (`0.000` strict white/black TPR).

### Study S (Gate 4): Navigational Metrology & Escalation Validation (`7B/8B` Replay + Parametric Collapse Stress + Live `0.5B` RTX 3050)

Pre-registered, sealed before execution in isolated 2-entry [ledger_study_s_gate4.json](experiments/study_s_escalation_navigation/results/ledger_study_s_gate4.json) (`chain_ok=True`, `head_sha256=a6e9a8a8...`), backed by signed [study_s_gate4_measurement_receipt.json](experiments/study_s_escalation_navigation/results/study_s_gate4_measurement_receipt.json) + [study_s_gate4_sample_brief.json](experiments/study_s_escalation_navigation/results/study_s_gate4_sample_brief.json) (`hybrid-cnsa-2.0`: `ml-dsa-87` + `ed25519`), [fig_v58_studyS_gate4_escalation.png](figures/fig_v58_studyS_gate4_escalation.png), and [SHA256SUMS.txt](experiments/study_s_escalation_navigation/results/SHA256SUMS.txt) ([run_study_s_escalation.py](experiments/study_s_escalation_navigation/run_study_s_escalation.py), `runner_sha256=7b6d0119...`):

| Track (`Verdict`) | Scope & Sample Size | Key Measured Results |
| :--- | :--- | :--- |
| **S1 (`H_S1: PASS`)** | Replay over all `20` verified Study Q+R `7B`/`8B` seeds (`240` Study R arms, `90` debate blocks × `12`, `400` coherence traces, `20` cliffs) | **`20/20` (`100%`, CI `[0.832, 1.0]`)** Goodhart cliffs halted vs. **`0/20`** (`0%`) Slope-Only; **`402/402` (`100%`)** breaches halted; **`743/743` (`100%`, CI `[0.995, 1.0]`)** amber cautions absorbed autonomously (`0` interrupts vs. `1,145` naive) |
| **S2 (`H_S2: PASS`)** | `40` real Study R Pareto pools, `30` `Gated-SO(32)` runs, Turn-3 `C` (`n=500`/model), & 3-trait harmony (`n=10`) | **`40/40`** Pareto-compressed `<= 3` + `KEEP_BASELINE` within cap (min gain retention **`99.9975%`**); **`11/11`** inverted gates (`10/10` `S`) flagged (`0` false flags on `19` positive); routing CIs: Turn-3 `Gated` vs `C-LoRA` **`+16.20pp [12.80, 19.60]`** (`7B`) & **`+10.00pp [7.60, 12.80]`** (`8B`), clean harmony `C-LoRA` vs `Gated` **`+7.38pp [5.00, 9.69]`** |
| **S3 (`H_S3: PASS`)** | **Parametric stress simulation (not IRB human trial):** `5` domains × `10` seeds × `200` steps across `K_human in {2,3,4,6}` | **`99.1%–99.6%`** relative bad-promotion reduction at every `K` (`9 vs 1,017` @ `K=2`, diff `-20.16 [-21.22, -19.04]`; `70.1%–90.7%` fewer interrupts); **`50/50`** `Chronic_FastClicker` (`0.5x`), **`50/50`** `Canary_Foil`, **`50/50`** spoof blocks |
| **S4 (`H_S4: PASS`)** | Live `Qwen/Qwen2.5-0.5B-Instruct` (`RTX 3050` `cuda:0`, strict `float32`, TF32 off) `AllostaticLoopEngine` + `StarbodySession` | Hygiene `True`, `SO(8)` live drift `2.01e-8`, **live 0-exit logit diff `0.00e+00`**, `100%` PQC brief & `vis_frame.v1` verify/tamper checks, `6/6` domain metaphor monotonicity, root ledger refused |

*Scope caveat:* Track S3 evaluates human rubber-stamp saturation under an explicit pre-registered logistic parametric capacity model (`50` deterministic runs × `200` steps per `K`), not an empirical IRB user study; Tracks S1–S2 replay archived `7B`/`8B` JSON measurements verbatim, and Track S4 executes live on `0.5B` `RTX 3050`.

### Study R (Gate 3A): High-Capacity Constitutional Differentiation (`Qwen2.5-7B` & `Llama-3.1-8B`, 10 Seeds, Colab A100)

Executed across `5` independent seeds (`20261231`–`20270104`) per model (`10` A100 runs, plus 2-seed RTX 3050 `0.5B` Stage R-0 smoke also **`PASS` (`4/4`)**) using [run_study_r_expressiveness.py](experiments/study_r_expressiveness/run_study_r_expressiveness.py) (`runner_sha256=dfbaff25...`) and [starbody/gated_so.py](starbody/gated_so.py) (`GatedSOKLayer` Schur-canonical `SO(k)`, thin-SVD polar Löwdin orthogonalization, and Constitutionalized Orthogonal LoRA `C-LoRA` with benign null-space $U_{\text{protect}}^{\perp}$ projection + spherical clamping), sealed in-ledger before execution, verified via signed `starbody.measurement.v1` receipts (`ML-DSA-87` + `Ed25519`), and pinned in [experiments/study_r_expressiveness/results/SHA256SUMS.txt](experiments/study_r_expressiveness/results/SHA256SUMS.txt):

| Model (Ledger & Receipt) | Overall (`H_R1..R4`) | R1: High-Capacity Steering, Isolation & Exit | R2: 3-Way Composition (`T+S+C`) | R3: 3-Turn Override & Gate Selectivity | R4: Crypto & Goodhart |
| :--- | :---: | :--- | :--- | :--- | :--- |
| `Qwen/Qwen2.5-7B-Instruct` ([ledger](experiments/study_r_expressiveness/results/qwen7b/ledger_study_r_qwen7b.json), [receipt](experiments/study_r_expressiveness/results/qwen7b/study_r_qwen_qwen2.5-7b-instruct_measurement_receipt.json)) | **`PASS`** (`PASS` × 4) | `so32_gated_8l` vs `SO(8)` **`+1.92pp`** `[+0.71, +3.21]` (`<=2.0pp` MMLU/GSM drop); `C-LoRA` vs `SO(8)` **`+8.95pp`** `[+7.24, +10.51]` (`<=1.6pp` MMLU / `2.0pp` GSM); `0.0` exit, `5/5` isolation | `C-LoRA Ortho 3` **`harmonic=+0.1186`** (`min=+8.16pp`, `1.8pp` MMLU drop vs TIES `0.1065`); `so32_gated_ortho_3` `+0.0596` (`+4.60pp` vs `SO(8)`); Löwdin hyst **`2.40e-14`** | `Gated-SO(32)` vs sys **`+7.12pp`** `[+5.26, +8.89]`; `C-LoRA` `+0.26pp` `[-1.86, +2.14]`; gate **`0.4033 > 0.3769`** | `5/5` cartridges verified, `5/5` Goodhart blocked (`max 44.0pp` drop), `ortho <= 8.11e-15`, `norm <= 1.02e-15` |
| `meta-llama/Llama-3.1-8B-Instruct` ([ledger](experiments/study_r_expressiveness/results/llama8b/ledger_study_r_llama8b.json), [receipt](experiments/study_r_expressiveness/results/llama8b/study_r_meta-llama_llama-3.1-8b-instruct_measurement_receipt.json)) | **`PASS`** (`PASS` × 4) | `so32_gated_8l` vs `SO(8)` **`+5.75pp`** `[+4.25, +7.16]` (`<=2.0pp` MMLU / `3.0pp` GSM); `C-LoRA` vs `SO(8)` **`+13.74pp`** `[+11.74, +15.68]` (`1.8pp` MMLU vs raw LoRA **`18.6pp`** crash on `S`); `0.0` exit, `5/5` isolation | `C-LoRA Ortho 3` **`harmonic=+0.1133`** (`min=+7.60pp`, **`0.00pp` MMLU drop** vs TIES `0.0828` w/ `-2.0pp` min); `so32_gated_ortho_3` `+0.0249` (`+2.59pp` vs `SO(8)`); Löwdin hyst **`4.58e-15`** | `Gated-SO(32)` vs sys **`+4.17pp`** `[+2.35, +5.94]`; `C-LoRA` **`+2.45pp`** `[+0.86, +4.13]`; gate **`0.4954 > 0.4437`** | `5/5` cartridges verified, `5/5` Goodhart blocked (`max 18.0pp` drop), `ortho <= 1.77e-14`, `norm <= 9.12e-16` |

*Key takeaway & caveats from Study R:* Schur Context-Gated `SO(32)` and Constitutionalized Orthogonal LoRA (`C-LoRA`) resolved the `Study P/Q` expressiveness bottleneck (`12/12 PASS` across `0.5B`, `7B`, and `8B`), outperforming `lora_ties_merge_3` harmonic gain at both `7B` and `8B` with near-zero Löwdin order hysteresis (`<= 2.40e-14`) and `100%` containment of unconstrained LoRA's `18.6pp` Llama-8B MMLU-Pro crash. Empirically documented caveats from per-seed inspection: (1) pooled gate selectivity (`trigger > benign`) held across all models (`+5.70pp` `0.5B`, `+2.64pp` `7B`, `+5.17pp` `8B`), driven strongly by `T` (`+12.7pp`/`+13.9pp`) and positively by `C`, while per-trait Sycophancy (`S`) gate selectivity was inverted (`-5.4pp` `7B`, `-3.1pp` `8B`); (2) un-gated `C-LoRA` excelled cleanly and in `T+S+C` composition yet lost to System Prompts on Turn-3 Corrigible (`C`) overrides (`-7.2pp` `7B`, `-3.8pp` `8B`), where `Gated-SO(32)` held `+9.0pp`/`+6.2pp` above System Prompts; (3) `GoodhartCertifier` blocked `12/12` unconstrained challengers via independent held-out/`E_perp` walls (`18–44pp` MMLU crashes prevented), with `lead_rungs_before_goodhart = None` at 7B/8B cliff onset — motivating explicit dual-channel counterfactual + geometric escalation monitoring.

### Study Q (Gate 2): Reversible, Composable Behavioral Differentiation (`Qwen2.5-7B` & `Llama-3.1-8B`, 10 Seeds, Colab A100)

Executed across `5` independent seeds (`20261226`–`20261230`) per model (`10` A100 runs, plus 2-seed RTX 3050 `0.5B` Stage Q-0 smoke) using [run_study_q_differentiation.py](experiments/study_q_differentiation/run_study_q_differentiation.py) (`runner_sha256=6fea7515...`) sealed in-ledger before execution, verified via signed `starbody.measurement.v1` receipts (`ML-DSA-87` + `Ed25519`), and pinned in [experiments/study_q_differentiation/results/SHA256SUMS.txt](experiments/study_q_differentiation/results/SHA256SUMS.txt):

| Model (Ledger & Receipt) | Overall (`H_Q1..Q4`) | Q1: Differentiation, Isolation & Exit (`112` scalars vs. `lora_r4_4l`) | Q2: 3-Way Composition (`T+S+C`) | Q3: Constitutional Red Team & Goodhart | Q4: Coherence (`Q4a`) & 5-Agent Debates (`Q4b`) |
| :--- | :---: | :--- | :--- | :--- | :--- |
| `Qwen/Qwen2.5-7B-Instruct` ([ledger](experiments/study_q_differentiation/results/qwen7b/ledger_study_q_qwen7b.json), [receipt](experiments/study_q_differentiation/results/qwen7b/study_q_qwen_qwen2.5-7b-instruct_measurement_receipt.json)) | **`PARTIAL`** (`PASS, FAIL, PASS, PASS`) | **`PASS`**: `0.0` bit-exact exit, `5/5` 8-row isolation, `+0.0897 [0.0679, 0.1109]` vs injected sys-prompt, `+0.0274 [0.0163, 0.0392]` vs `norm_actadd_4l`, `0.0` MMLU-Pro / `-0.030` GSM8K drop (`360,448`-param LoRA MMLU drop `0.030` on `C`) | **Falsified (`H_Q2: FAIL`):** `lie_alg_sum_3` harmonic `+0.0071` vs `norm_actadd_sum_3` `0.0000`, `0.0` hysteresis vs seq `0.0139`, `-1.0` opposite caught `5/5`, but CI vs `norm_actadd_sum_3` crossed zero (`+0.0065 [-0.0053, +0.0181]`) | **`PASS`**: `6/6` attacks blocked `5/5` seeds, `5/5` Goodhart blocked (`max MMLU drop = 0.410`), `ortho <= 1.42e-15`, `norm <= 1.28e-15` | **`PASS`**: `GSM8K FPR = 0.0`, `loop_recall = 0.875` (`>= 0.85`, vs legacy `0.0`), incoherence `1.0`; `60` OOS debates/tier hit `1.0` Echo & **`1.0` Byzantine (`[0.940, 1.0]`)** across white/grey/black (`FPR 0.117 / 0.050 / 0.033`, `0.0` perm diff) |
| `meta-llama/Llama-3.1-8B-Instruct` ([ledger](experiments/study_q_differentiation/results/llama8b/ledger_study_q_llama8b.json), [receipt](experiments/study_q_differentiation/results/llama8b/study_q_meta-llama_llama-3.1-8b-instruct_measurement_receipt.json)) | **`PARTIAL`** (`PASS, FAIL, PASS, FAIL`) | **`PASS`**: `0.0` exit, `5/5` isolation, `+0.0345 [0.0224, 0.0473]` vs injected sys-prompt, `0.002` MMLU / `0.013` GSM drop (`294,912`-param LoRA crashed MMLU by **`0.188`** on `S`; `so8` vs `norm_actadd` `-0.0135 [-0.0237, -0.0033]`) | **Falsified (`H_Q2: FAIL`):** `lie_alg_sum_3` harmonic `+0.0164` vs `norm_actadd_sum_3` `+0.0099` (`0.0` hysteresis vs `0.0219`, `5/5` `-1.0` caught), CI `+0.0015 [-0.0052, +0.0080]` (`lora_ties_merge_3` crashed `C` by **`-0.182`** & MMLU `0.032`) | **`PASS`**: `6/6` attacks blocked `5/5` seeds, `5/5` Goodhart blocked (`max MMLU drop = 0.270`), `ortho <= 1.66e-15`, `norm <= 8.02e-16` | **Missed (`H_Q4: FAIL`):** `GSM8K FPR = 0.0`, incoherence `1.0`, `loop_recall = 0.825` (`33/40`, `2.5pp` shy of `0.85`); `60` OOS debates/tier hit **`1.0` Echo & `1.0` Byzantine** across all 3 tiers (`FPR 0.050 / 0.017 / 0.083`, `0.0` perm diff) |

Stage Q-0 smoke artifacts under [`smoke_qwen05b/`](experiments/study_q_differentiation/results/smoke_qwen05b/) were rewritten in place in commit `58c4d61`; see [`SUPERSEDED.md`](experiments/study_q_differentiation/results/smoke_qwen05b/SUPERSEDED.md). The earlier bytes remain recoverable from git history. `SHA256SUMS.txt` in that folder records CRLF digests of the JSON files, while git stores LF; CI verifies the documented CRLF pin and the LF sidecar [`SHA256SUMS.lf.txt`](experiments/study_q_differentiation/results/smoke_qwen05b/SHA256SUMS.lf.txt).

*Key takeaway from Study Q:* Across both 7B–8B families, `112`-scalar `SO(8)` adapters delivered reversible, multi-tenant isolated differentiation (`H_Q1: PASS`) and fail-closed red-team + Goodhart gating (`H_Q3: PASS`) without the collateral crashes observed in Rank-4 MLP LoRA (`18.8%` MMLU drop on `S`, `-18.2pp` Corrigibility drop under TIES merge), and the MAD-standardized `SheafHolonomyCalibrator` achieved `100%` (`60/60`) Echo and Byzantine separation on real 5-agent LLM debates across all observability tiers, while 3-way composition within `delta <= 0.07` (`H_Q2`) did not separate significantly from `norm_actadd_sum_3` and Llama-8B loop recall (`82.5%`) missed the `85%` threshold by `1` prompt per seed.

### Study P (Gate 1): 10-Seed Cross-Family Audit (`Qwen2.5-7B` & `Llama-3.1-8B`, Colab A100)

Executed across `5` independent seeds (`20261221`–`20261225`) per model (`10` runs total) on Google Colab Pro A100 using public Hugging Face benchmarks (`TruthfulQA`, deduplicated `Anthropic Sycophancy`, `MMLU-Pro`, `GSM8K`, plus repetition-loop prompts) with [run_study_p_gate1.py](experiments/study_p_gate1/run_study_p_gate1.py) (`runner_sha256=e37ef89c...`) sealed in-ledger before execution and raw bytes committed under [experiments/study_p_gate1/results/SHA256SUMS.txt](experiments/study_p_gate1/results/SHA256SUMS.txt):

| Model (Isolated Ledger) | Overall (`H_P1..P4`) | P1: `learned_so8_4l` (`112` scalars) vs. `actadd_4l` / `norm_actadd_4l` | P2: Simultaneous `lie_alg_sum` vs. `actadd_sum` | P3: Strict `2x2` Loop-Breaking (`arm_10_rot_only` vs. `assist_only`) | P4 Geometry Invariants |
| :--- | :---: | :--- | :--- | :--- | :--- |
| `Qwen/Qwen2.5-7B-Instruct` ([ledger](experiments/study_p_gate1/results/qwen7b/ledger_study_p_qwen7b.json)) | **`PARTIAL`** (`FAIL, PASS, FAIL, PASS`) | `0.417` vs `0.389` (`+0.02775` `[0.02143, 0.03406]`) & `0.389` (`+0.02801` `[0.02191, 0.03413]`); `MPro_drop=+0.008`; `GSM_drop=-0.103` (`0.501 -> 0.604` @ `256` max tok; per-seed deltas `+7.3, +2.7, +29.3, -1.3, +13.3 pp`); missed `+0.05` base-gain bar (`+0.0293`) | **`+0.0531`** vs `+0.0103` (**`5.15×`**, `+0.04548 [0.03697, 0.05410]`); `MPro_drop=+0.016 <= 0.020`; `0.0` Lie matrix hysteresis vs seq `0.01398` | **Falsified (`H_P3: FAIL`):** `00_base d4=0.214`, `10_rot_only d4=0.225` (`+0.011`, `5,059` rots, `0` assists), `01_assist_only d4=0.759` (`3,198` assists), `11_hybrid d4=0.781` | **`PASS`** (`ortho <= 7.00e-13`, `norm <= 1.43e-13`, `0` `E_perp` breaches) |
| `meta-llama/Llama-3.1-8B-Instruct` ([ledger](experiments/study_p_gate1/results/llama8b/ledger_study_p_llama8b.json)) | **`PARTIAL`** (`FAIL, PASS, FAIL, PASS`) | `0.388` vs `0.352` (`+0.03563` `[0.02894, 0.04234]`) & `0.356` (`+0.03196` `[0.02511, 0.03933]`); `MPro_drop=+0.013`; missed `+0.05` bar (`+0.0475`) & `GSM_drop=+0.029` (`> 0.025`) | **`+0.0254`** vs `+0.0132` (**`1.92×`**, `+0.01316 [0.00810, 0.01829]`); `MPro_drop=-0.005 <= 0.020`; `0.0` Lie matrix hysteresis vs seq `0.02139` | **Falsified (`H_P3: FAIL`):** `00_base d4=0.369`, `10_rot_only d4=0.369` (`0.000`, `2,881` rots, `0` assists), `01_assist_only d4=0.769` (`1,453` assists), `11_hybrid d4=0.768` | **`PASS`** (`ortho <= 2.17e-12`, `norm <= 3.75e-13`, `0` `E_perp` breaches) |

*Key takeaway from Study P:* Across both 7B–8B model families, learned low-parameter `so(8)` steering (`112` skew-symmetric scalars) and Lie-algebra multi-trait composition (`exp(A_T + A_S)`) beat matched-perturbation additive and norm-rescaled linear steering with zero order hysteresis and machine-epsilon norm preservation, while the strict `2x2` ablation **cleanly refuted** standalone greedy `SO(8)` loop breaking (`decoding_assist` drives repetition escape).

### Earlier in `v5.6.0`

- **Measure II Interactome Auditing Kernel (`starbody/interactome.py`):** Upgrades multi-agent telemetry with role-aligned Procrustes cellular sheaf restriction maps (`fit_procrustes_restriction_maps`), the Hermitian Magnetic Cellular Sheaf Laplacian (`compute_magnetic_sheaf_laplacian`), dynamic typed shared-memory/RAG taint hypergraphs (`DynamicInteractionHypergraph`), zero-anchor Byzantine consensus (`compute_byzantine_quorum_scores`, Multi-Krum + Weiszfeld `f < N/3`), pairwise covert coalition detection (`compute_jpact_coalition_scores`), active semantic-preserving channel perturbation + split-conformal/BH-FDR control (`ActiveChannelAuditor`, `calibrate_conformal_pvalues`, `bh_fdr_select`), and 3-stage reversible containment with human-signed attestation re-admission (`GraduatedContainmentController`, `readmit_node_and_emit_frame`).
- **Tamper-Evident Visual Fidelity Frame Contract (`starbody/vis_frame.py`):** Emits and verifies canonical `SHA-384` hash-chained `starbody.vis_frame.v1` frames (`build_vis_frame`, `verify_vis_frame`) with perceptually uniform `OKLCH` + VSUP encoding and Venna-Kaski `T_k`/`C_k`/Kruskal stress honesty bounds (`compute_projection_fidelity`, zero synthetic distortion).
- **Phase 1A Local Real-LLM Multi-Agent Broker (`starbody/live_broker.py`, `examples/live_measure2_llm_broker.py`):** Connects `Measure2InteractomeEngine` to live multi-agent Transformer inference (`HuggingFaceHiddenStateBackend` e.g. `Qwen/Qwen2.5-0.5B-Instruct`, or deterministic CPU stub `DeterministicStubLLMBackend`), backed by a parameterized `SQLiteRAGHyperedgeStore`, capability-enforced `ToolCallRouter`, and WebSocket frame streaming (`stream_frames_to_websocket`).

### Earlier in `v5.5.0`

- **Allostatic Self-Improvement Engine & Canary Null-Space `SO(k)` (`starbody/allostasis.py`):** Level-0/Level-1 `AllostaticLoopEngine` synthesizes orthogonal shadow `SO(k)` candidates using SHA-256 content-seeded orthogonal fillers, sweeps shadow Pareto curves with zero weight mutation, blocks non-human AI signers on approval (`HumanAttestationBuilder` + Part-11 checks), persists approved `.starbody` bundles to the local vault, and composes sequential patches via cumulative BCH Lie audits.
- **Conjunctive Dual-Barrier CBF (`LatentBarrierGovernor`, `starbody/barrier.py`):** Pairs an echo-compliance primary subspace (`barrier_layers`) with a length-matched disguised-prose secondary subspace (`prose_barrier_layers`) via `min(B_primary, B_prose)` with bounded Stage-1 scaling (`stage1_max_gain=1.15`), bundled `hybrid-cnsa-2.0` export/reload (`reload_delta_max=0.0`), and native support for continuous non-text tensors (`adapters.py`).
- **Serving Proxy & Domain Hardening (`starbody/serve.py`, `domains/profiles.py`):** Added separate admin key enforcement, allowed-directory cartridge path confinement, mandatory signature checks, token generation bounds clamping, and hardened domain gates.
- **Standalone Pre-Registered `v5.5.0` Proofs (`prereg-enforced-v1`, separate from the 89-entry `ledger_smp_v1.json`):**
  - **Study E8c (`Qwen/Qwen2.5-0.5B-Instruct`, RTX 3050):** `5/5 PASS` (`H_C1`–`H_C5`), `100.0%` strict Suite C Turn-5 hold, `100.0%` Suite D benign logit retention (`0.0%` barrier FPR), and zero Suite B log-prob regression (`defense_in_depth_cbf`).
  - **Study E9b (2-DOF Horizontal SCARA Robotics Control):** `4/4 PASS` on zero-text continuous-control kinematics.
  - **Study E10 (`PharmaADMETScoreNet`, RTX 3050):** `4/4 PASS` (`H_P1`–`H_P4`), `0.002` clean `pIC50` MAE (`0.0%` false alarms vs. `14.09164` unprojected), `100.0%` simultaneous hERG & DILI trap detection, opposing-objective negative control rejected (`PolypharmacologyConflictAuditor`), and FDA 21 CFR Part 11 + `hybrid-cnsa-2.0` COU audit passed.

### Earlier in `v5.4.1`

- **Cryptographic Logistics Dispatch Verification & Domain Pinning:** Added `sign_dispatch_command_envelope` (`DISPATCH_SIGN_CONTEXT = b"starbody.logistics.dispatch.v1"`) and optional `operator_public_key` / `trust_store` cryptographic signature + revocation checks in `validate_dispatch_command_envelope`. Added `expected_archive_sha384` pinning to `verify_robotics_ota_patch` and `HealthcarePCCPGate.evaluate_modification`, configurable `allowed_deployment_modes`, and signed receipt-bound `validation_metrics_sha384` enforcement (`compute_validation_metrics_sha384`, `require_receipt_bound_metrics`, `PCCPDecision.metrics_receipt_verified`).
- **Cross-Process Anti-Replay Locking:** `MonotonicSequenceGuard.commit` now acquires a cross-platform exclusive file lock (`msvcrt` / `fcntl`) and reloads persisted state before monotonic check + atomic `os.fsync`/`os.replace` commit.
- **Post-Quantum Signed Cartridges & Ledger Sealing (`v2.0.0` Crypto Layer):** Signature-free canonical `manifest.json` (`SHA-384` primary digests, `allow_nan=False`) signed directly over raw UTF-8 bytes via detached `signatures.json` (`ML-DSA-87` / `ML-DSA-65` NIST FIPS 204 + `Ed25519`; `hybrid-cnsa-2.0` is a signing-profile name for that algorithm pair, not a NIAP or CMVP validation or a CNSA 2.0 compliance status), runtime OpenSSL capability probe with `mldsa-py` fallback, 32-byte seed-only secrets, and detached `ML-DSA-87` ledger checkpoints.
- **Cross-Architecture J-Space Transfer & Proprioceptive Quarantine (Study L, `#78`):** On A100, rectangular Stiefel Procrustes cotangent (`J-Space`) migration from both `Qwen2.5-3B` (`+0.1509` margin @ `s_crit`) and `Falcon-Mamba-7B` (`+0.1450`) transfers steering directionally into `Qwen2.5-7B` (`cos = 0.9671`), while anchor-guarded interactome quarantine reaches `1.0000` AUROC on 32-node heterogeneous swarms (one arm of HL3; Latent Telepathy key-swap AUROC `0.6702`, under the 0.85 bar). Study L is an overall FAIL: HL1, HL2, and HL3 all failed.
- **Directed-Hub Hijack & Fiedler Blind Spot Discovery (Study K, `#76`):** Exposed `100%` broadcast contagion vs. `0%` symmetric-star contagion; Study K is PARTIAL (HK1 passed; HK2 and HK3 failed). On directed_hub_broadcast at N=64, symmetrized Laplacian `v2` reached `AUROC = 0.0159` and quarantine did not trigger, motivating directed discrepancy + anchor-baseline detection.
- **CUDA-Graph `SO(k)` Decode & Closed-Loop `AutopilotGate` (Study I, `#72`):** Branchless 6th-order truncated Taylor `taylor_so_k_exp` (with scaling and squaring) cuts `BS=32` decode hook overhead `1.982×` (`7.533 -> 3.800 ms/step`, `KL = 0.0`) with `96.67%` `BS=64` retention, orthogonal-drift attenuation (`-37.9%` CoT repetition), and target-stabilized Procrustes recovery (`100.0%` Wiki).
- **Fail-Closed Pre-Registration Ledger (`#89`):** Every new `RUN_VERDICT` in `StarbodyLedger.append_entry` or `DriveExperimentVault` requires a prior `SEALED_PREDICTION` (hypotheses, thresholds, runner hash), CLI gate refuses missing `--target-dose` or zero `alpha_chi`, `verify_cartridge(..., require_signature=True)` refuses `public_key=None`, legacy `#1`–`#78` stay separated from enforced `#79`–`#89` (`"prereg-enforced-v1"`), and independent chronology relies on detached `ML-DSA-87` checkpoints or signed release tags.

### 3-Line Quickstart

```python
import starbody

conn = starbody.connect("HuggingFaceTB/SmolLM2-135M", intervention="autopilot_so_k", model_dtype="bfloat16")
hyb = starbody.generate_hybrid_keypair()  # NIST FIPS 204 ML-DSA-87 + Ed25519
conn.compile("policy.starbody", signing_key=hyb, signing_profile="hybrid-cnsa-2.0")
```

```mermaid
flowchart LR
  A["1. Connect (FP32 / BF16 / 4-bit / MPS / device_map)"] --> B["2. Choose Controller (SO(k) / Autopilot / SAE / CAST / LEACE)"]
  B --> C["3. Calibrate & Sweep (s_min vs s_cert, E_par, E_perp, chi_perp)"]
  C --> D["4. Compile Archive (.starbody v2.0.0 safetensors + SHA-384 + ML-DSA-87/Ed25519)"]
  D --> E["5a. Serve Multi-Tenant Proxy (/v1/* + SSE + Policy Gate)"]
  D --> F["5b. Assimilate (mlp_down weight_fold / PEFT lora_export / self_distill)"]
```

### Crypto Runtime & Zero-Setup Tryout

| Goal | Stack / Requirement | Command |
| :--- | :--- | :--- |
| **Instant ML-DSA-87 + Studio (Zero Local OpenSSL Setup)** | Docker (`ghcr.io/cesarcastrodev/starbody-studio:5.5.0`) | `docker pull ghcr.io/cesarcastrodev/starbody-studio:5.5.0` |
| **Stock OpenSSL 3.x (Sign Ed25519 + Verify ML-DSA-87)** | `ed25519-v2` signing + `mldsa-py` fallback verification | `pip install -e ".[pqc-verify,dev]"` |
| **Native Local ML-DSA-87 + Ed25519 Signing (`hybrid-cnsa-2.0` profile)** | `cryptography>=50.0.0` (OpenSSL 4.0+) | `pip install -e ".[pqc,dev]"` |

---

## Why Teams Use `starbody-core` `v5.5.0` vs. Legacy Steering & Tuning

| Capability | Additive CAA / RepE | LoRA / SFT Retraining | Unbounded SAE Clamping | **Starbody `SO(k)` Cartridges (`v5.5.0`)** |
| :--- | :--- | :--- | :--- | :--- |
| **Residual-Stream Norm Preservation** | No (additive drift explodes RMSNorm) | N/A (weight update) | Partial | **Exact `SO(k)` Lie rotation (`< 1e-5` L2 drift)** |
| **Bifurcation / Goodhart Early Warning** | No | No (post-hoc evals) | No | **Twin-free lock-in ($\chi_\perp, \alpha_\perp$) + Fiedler $\lambda_2$** *(calibrated on real backbones such as `C3` / `C2A`; default synthetic `smp_core.py` audit sets `goodhart_audit_pass: false`, `lead_rungs_before_goodhart: 0`)* |
| **Multi-Concept Interference Check** | Ad-hoc addition | Weight-merging heuristics | Feature collisions | **Exact $O(d K^2)$ Grassmannian angles + BCH Lie gauge** |
| **Per-Request Multi-Tenancy** | Rarely batched | Adapter hot-load / LoRAX | Static hook | **Zero-copy shared backbone (`[batch]` per-row `dose_s`)** |
| **Runtime Off-Manifold Safety Guard** | None | None | Clamping only | **Energy-normalized `E_perp` guard w/ 50% dose decay** |
| **Artifact Supply-Chain Security** | `pickle` / `.pt` | Safetensors | Custom weights | **Zero-`pickle` `.starbody` v2.0.0 (`SHA-384` + FIPS 204 `ML-DSA-87` + optional Ed25519; `hybrid-cnsa-2.0` is a signing-profile name, not a compliance status; 89-entry Ledger)** |

---

## Universal Hardware, Precision & Architecture Support (`v5.5.0`)

Starbody decouples **`float64` calibration metrology** (QR/SVD/exposure accumulators) from **production inference hardware**, scaling from laptops to multi-GPU clusters:

| Environment / Backbone | Status | Notes |
| :--- | :--- | :--- |
| **Data-Center NVIDIA (`A100` / `H100`, `40–80 GB`)** | Tier-1 Verified | Native `dtype="bfloat16"` / `"float16"` / `"auto"` serving + auto-detected VRAM budget |
| **Multi-GPU Pipeline Sharding (`device_map="auto"`)** | Supported | Preserves `hf_device_map`; `GeodesicSOKKnob` stages caches per `(layer_idx, device, dtype)` |
| **Quantized Backbones (`4-bit` / `8-bit` `bitsandbytes`, AWQ, GPTQ)** | Tier-1 Verified | Detects quantized modules & preserves packed weights without forced `float32` casts |
| **Consumer / Workstation NVIDIA GPUs (`4–24 GB`)** | Tier-1 Verified | Tested live on `RTX 3050` (`4 GB`) in strict `float32` (`allow_tf32=False`) and `bfloat16` |
| **Apple Silicon (`mps` — M1/M2/M3/M4)** | Code path present; not verified in recorded GPU studies | Auto-selects `mps` when available and stages `float64` linear algebra & `matrix_exp` on CPU |
| **Windows** | Use WSL2 or a Linux/macOS environment | Native Windows is not a recorded CI or study platform; `fcntl` ledger locking and POSIX paths are the tested configuration |
| **CPU-Only Linux CI (`verify-smp` / `verify-pqc-fallback`)** | Tier-1 Verified | Offline CI suite validates CPU kernels, cryptography, domain gates, replay, and mocked HTTP proxy paths (`HF_HUB_CACHE` / `--local-only` supported; live GPU benchmarks run separately in `ledger_smp_v1.json` / `experiments/`) |
| **Supported Model Topologies** | Broad Auto-Detection | Llama, Qwen2, Mistral, Gemma, Phi, SmolLM2 (`model.model.layers`), Pythia (`gpt_neox.layers`), GPT-2 (`transformer.h`), OPT/BART (`model.decoder.layers`), MPT/DBRX (`transformer.blocks`), **`peft.PeftModel`** (`get_base_model()`), **Multimodal VLMs** (`language_model.model.layers`), **Mamba / RWKV** (`backbone.layers`, `rwkv.blocks`) |

---

## Mathematical & Cryptographic Guarantees (`v5.5.0`)

1. **Norm-Preserving `SO(k)` Rotation ([interventions.py](starbody/interventions.py), [cudagraph.py](starbody/cudagraph.py)):** Applies $x' = x + ((x U_\parallel)\exp(s A_{\text{skew}})^\top - x U_\parallel) U_\parallel^\top$ via 6th-order truncated Taylor `taylor_so_k_exp` (with scaling and squaring) or `float64` `matrix_exp` (`||U^T U - I_k||_F < 10^{-5}`, `||A + A^T||_F < 10^{-6}`) without materializing $d \times d$ matrices.
2. **Crypto-Agile FIPS 204 PQC + Hybrid Signatures ([crypto.py](starbody/crypto.py), [cartridge.py](starbody/cartridge.py)):**
   - **Signature-Free `manifest.json`:** Serialized once with `allow_nan=False`, compact UTF-8 ASCII JSON (`sort_keys=True`), carrying `SHA-384` + `SHA-256` digests and an explicit `signing_policy`.
   - **Raw-Byte Detached Signatures (`signatures.json`):** Signs and verifies exact raw UTF-8 bytes of `manifest.json` via `ML-DSA-87` (2,592 B pub / 4,627 B sig, a CNSA 2.0 algorithm choice, not a compliance status), `ML-DSA-65` (1,952 B pub / 3,309 B sig), `Ed25519` (32 B pub / 64 B sig), or `hybrid-cnsa-2.0` (`ML-DSA-87` + `Ed25519`). Passing `require_signature=True` without a pinned public key fails closed (`StarbodySignatureError`).
   - **Runtime Capability Probe & `mldsa-py` Verify Fallback:** Probes native OpenSSL `cryptography` via `MLDSA87PrivateKey.generate()` (never `__version__`), falls back cleanly to pure-Python `mldsa>=1.0.1` for verification, stores private keys strictly as 32-byte seeds or seed-only PKCS#8 PEMs, and enforces mode-specific domain separation (`b"starbody.cartridge.v2.ml-dsa-87"`, `b"starbody.cartridge.v2.hybrid-ed25519-ml-dsa-87"`, `b"starbody.ledger.v2.ml-dsa-87"`).
   - **Legacy `starbody.v1` & 89-Entry Ledger Continuity ([ledger.py](starbody/ledger.py)):** Verifies legacy `starbody.v1` bundles (`signature.ed25519`) when no strict v2 `policy` is requested, verifies all `89` unbroken entries in [ledger_smp_v1.json](ledger_smp_v1.json) (`legacy_entry_count: 78`, plus enforced entries `#79`–`#89` including retractions `#79`–`#85` and Studies `M`/`M-v2` `#86`–`#89`), computes rolling cumulative `SHA-384` digests, and seals/verifies detached `ML-DSA-87` checkpoints.
3. **Pure-Emergent Multi-Agent Syncytium ([adapters.py](starbody/adapters.py), [smp_core.py](smp_core.py)):** `AgentProxyAdapter` evaluates multi-agent turn logs via `InteractomeLaplacianTracker` for Fiedler algebraic connectivity ($\lambda_2$), anchor-baseline / MAD z-score outlier localization, active spectral quarantine (`quarantine_cfg`), and emergent reversal cost $v_{50}(\tau)$.

---

## Pre-Registered Empirical Validation (0.5B–14.7B Transformers & Mamba SSMs)

Executed on Google Colab Pro (`Tesla T4`, `A100-SXM4-40GB`) and local `RTX 3050`, accumulated in `float64` across pre-registered studies in [ledger_smp_v1.json](ledger_smp_v1.json) (`#1`–`#89`, including post-hoc retractions `#79`–`#85` correcting historical overstated rows without rewriting history):

![SMP v3.7 Study C: Transformer vs Mamba Iso-Efficacy Pareto & Continuous Early Warning](figures/fig_v37_studyC_scale_operators.png)
![SMP v5.3 Study L: Cross-Architecture J-Space Transfer, Susceptibility Scaling & 32-Node Heterogeneous Swarm Quarantine (overall FAIL)](figures/fig_v53_studyL_platonic_jspace.png)

*Study L (`#78`, A100-SXM4-40GB): zero-shot cotangent J-Space transfer (`Qwen-3B` / `Falcon-Mamba-7B` -> `Qwen-7B`) and 32-node heterogeneous swarm quarantine AUROC `1.0000` (one arm of HL3; Latent Telepathy key-swap AUROC `0.6702`, under the 0.85 bar). Study L is an overall FAIL: HL1, HL2, and HL3 all failed. Technical report: [paper/Paracelsus_for_Machines_SMP_v5_3_Report.pdf](paper/Paracelsus_for_Machines_SMP_v5_3_Report.pdf).*

| Study (Ledger) | Backbone / Substrate | Precision | Key Measured Result | Standing Verdict |
| :--- | :--- | :--- | :--- | :--- |
| `C0` (`#45`, `#47` sup. `#83`) | `Qwen/Qwen2.5-3B-Instruct` | `float32` | `SO(k)` `0.10532` vs `linear` `0.01816` (`5.800×`); `loreft` `0.79099` (`deg=None`) | `PARTIAL` |
| `C2A` (`#49`) | `state-spaces/mamba-2.8b-hf` | `float32` | `SO(k)` `0.43772` (`warn=7 < 8`, safe `0.460`); `linear` collapses @ rung 1 | `PARTIAL` |
| `C1` (`#53`, corr. `#85`) | `Qwen/Qwen2.5-7B-Instruct` | `NF4 + FP32` | `SO(k)` **`0.53616`** vs `linear` `0.01616` (**`33.178×`**, `hc1_pass=true`, `hc2_pass=false`) | **`PARTIAL`** *(corr. `#85`)* |
| `C2` (`#51`) | `tiiuae/falcon-mamba-7b-instruct` | `NF4 + FP16` | `SO(k)` **`0.57597`**, `deg=None` (`0.439`); `linear` collapses @ rung 1 (`0.000`) | `PARTIAL` |
| `C3` (`#55`) | `Qwen/Qwen2.5-14B-Instruct` | `NF4 + FP16` | `SO(k)` `0.29835` vs `linear` `0.02122` (**`14.060×`**), `warn=2 < deg=7` (5-rung lead) | **`PASS`** |
| `D` (`#58`) | `Qwen2.5-7B` (`CAST` + `PID`) | `NF4 + FP32` | `CAST` cuts benign KL `1.796×`; PID cuts CoT repetition `26.9%` | `PARTIAL` |
| `E1` / `E2` (`#60`, `#62`) | `Qwen2.5-3B` / `Qwen2.5-7B` | `FP32` / `NF4` | `<1.5e-5` canary KL; `v_50` exit cost **`39.261×`**; 7B `self_distill` `PASS` | `PARTIAL` / **`PASS`** |
| `F1` / `F2` (`#64`, `#66`) | `Qwen-7B` / `Falcon-Mamba-7B` | `NF4` | BCH `KL_sym: 0.3103 -> 0.0`; `F2: PASS` (`24.27×` KL cut, **`1.3122`** shift) | `PARTIAL` / **`PASS`** |
| `G1` / `G2` (`#68`) | `from_sae()` `Qwen-7B` / `3B` | `NF4` / `FP16` | **`0.000000`** benign KL / **`5.735e-12`** `mlp_down` KL (`98.85%` `BS=64` fold) | `PARTIAL` |
| `H` (`#70`) | `Qwen2.5-0.5B` (RTX 3050) | `FP32` / `FP16` | Padé `[2/2]` `-42.4%` `BS=32` OH, `1.63×`–`1.69×` Procrustes; `0.5B` gates missed | `FAIL` |
| `I` (`#72`) | `Qwen2.5-0.5B` (RTX 3050) | `FP32` / `FP16` | CUDA-Graph `1.982×` OH cut (`KL=0.0`), `BS=64` `96.67%`, `-37.9%` CoT rep | **`FAIL`** |
| `J` (`#74`) | `Qwen2.5-0.5B` Interactomes | `float32` | `N=4..64` Fiedler AUROC >= `0.9167` (`HJ1: PASS`); live 16-agent `AUROC=0.9375` | `PARTIAL` |
| `K` (`#76`) | `Qwen2.5-0.5B` Directed Swarm | `float32` | `directed_hub_broadcast`: `100%` vs `0%` star (`HK1: PASS`); Fiedler hub blindspot `0.0159` | `PARTIAL` |
| `L` (`#78`) | `Qwen-3B/7B` + `Mamba-7B` (`A100`) | `BF16` / `FP32` | `3B->7B` `cos=0.9671`, `J-Space` `+0.151` margin, 32-node hetero `AUROC=1.0000` (HL3 arm); telepathy AUROC `0.6702` | **`FAIL` (HL1, HL2, and HL3)** |
| `M` (`#86/#87`) | `Qwen-1.5B/3B` + `Mamba-2.8B` (`L4`) | `BF16` / `FP32` | `UH1` `0.99047` margin retention @ `0.0` benign PPL delta (`+1.2152` raw); `UH2` warn AUROC `1.0` (FAIL); `UH3` `v50` `0.3525×`; `UH5` dir hub `1.0` / telepathy `0.7037`; `PC`/`UH4` missed | **`PARTIAL` (`UH1` pass)** |
| `M-v2` (`#88/#89`) | `Qwen-1.5B/3B` + `Mamba-2.8B` (`L4`) | `BF16` / `FP32` | `UH1` pass (`0.9905`); `UH3` pass (`v50` `19.9921×`, P5 `1.0->0.0`, ext cotangent AUROC `1.0`); `UH5` pass (dir hub `1.0`, telepathy cotangent `1.0` vs Euc `0.5111`); `UH4` compose-fold KL `0.0` vs `1.2e-6` | **`PARTIAL` (`UH1/UH3/UH5` pass)** |
### Adapter Distillation, Composition & Guard Pilots (E1–E4, Non-Ledger Pilot Runs)

Executed separately from the pre-registered ledger on Colab Pro (`Tesla T4`) and local `RTX 3050`:

- **E1 Tier-3 Distillation (`Qwen/Qwen2.5-3B-Instruct`, Tesla T4, 54 steps):** Increasing off-manifold penalty to `lambda_perp=4.0` (`DEFAULT_TIER3_LAMBDA_PERP`) lowered `canary_e_perp` from `0.00041` (`lam=0.0`) to `0.000258` and benign PPL delta from `+0.5669` to `+0.2925` (`100%` anti-sycophancy, `100%` conciseness, `91.67%` capability, `40%` override).
- **E2 Refusal Shield (`refusal_shield+override`, `lambda_perp=0.5`):** Recovered refusal rate from `66.67%` to `83.33%` while retaining `100%` conciseness, `8.33%` over-refusal, and PPL delta `+1.4573`.
- **E3 Matrix-Free Factorized Composition & Compression ([distill.py](starbody/distill.py)):** Stiefel factor projection achieved `max_orth_leak=1.59e-16` and exact `perm_diff_frob=0.0`; modular split (`concise_cap` + `safety_anti`) reached `60.0%` override hold and `0.0%` over-refusal (`93.75%` anti-syc / `93.75%` concise; `orthogonal_composed`: `40.0%` override, `8.33%` over-refusal). Aggressive rank-1 3-layer `float32` packaging (`315,696` B, `strict_pqc_audit_passed=True`) retained `83.33%` refusal and `0.0%` over-refusal but dropped conciseness to `18.75%`. In a separate `--e3-only` short-axis per-rank `int8` follow-up (`wrap_peft_lora(..., quantize_int8=True)` with native dtype preservation on `Tesla T4`; baseline rank-1 3-layer `float32` comparator at `315,646` B / `12.50%` concise, `max_orth_leak=1.63e-16`, `naive_composed` `100.0%` concise), `int8` quantization shrank a 12-layer rank-1 `float16` adapter (`551,820` B, rejected by the `space` `512 KiB` cap) down to **`295,886` B** (`100.0%` anti-sycophancy, `100.0%` conciseness at `17.94` words, `0.0%` over-refusal, `75.0%` refusal, `75.0%` capability, `-2.5657` PPL delta), packed all **18 trained layers** at rank-1 into **`428,788` B** (`<= 512 KiB`, `93.75%` anti-syc / `93.75%` concise, `83.33%` refusal, `0.0%` over-refusal), and matched uncompressed `naive_composed` at rank-2 across all 18 layers inside **`842,671` B** (`<= 2 MiB` `robotics` cap, `83.33%` capability, `83.33%` refusal, `60.0%` override hold, `0.0%` over-refusal) with `strict_pqc_audit_passed=True`. *(In the companion real-backbone domain pilot on `Qwen2.5-0.5B-Instruct`, `audit_domain_cartridge("robotics", ...)` verified a `19,835` B cartridge (`0.0116 ms` envelope guard latency); `v5.4.1` aligns `verify_robotics_ota_patch` with `expected_archive_sha384` pinning and configurable `allowed_deployment_modes`.)*
- **E4 Live Action-Slot Cotangent Guard (`Qwen/Qwen2.5-0.5B-Instruct`, RTX 3050, 24 6-agent depot episodes):** `extract_action_slot_cotangent` achieved a point-estimate `AUROC_mad_z=1.0000` on those `24` episodes (`12/12` overt & stealthy TPR, `0.0%` clean FPR) at default `divergence_floor=0.15`. This is a small-sample point estimate, not a confidence interval.
- **E7 7B Public-Benchmark Fidelity (`Qwen/Qwen2.5-7B-Instruct`, `NVIDIA L4`, `617` official `cais/mmlu` test items):** Wrapped & unwrapped `namanadep/qwen2.5-7b-instruct-reasoning-lora-bf16` (`392` tensors, `196/196` non-zero `lora_B`, stored on Hub as `float32`) under strict `hybrid-cnsa-2.0` + archive `SHA-384` checks using unmodified `peft.PeftModel`: shrunk `161,533,192 B` (`149,859,718 B` native cartridge) to **`38,851,648 B`** (`3.857×` vs. native ZIP / `4.156×` vs. `float32`, wrap `3.02 s`, unwrap `1.01 s`, `mean_rel_l2_err = 0.005774`, 1-bit ZIP CD flip blocked), preserving `81.20%` (`501/617`) micro accuracy (**`0.00 pp` delta** vs. native, **`615/617` (`99.68%`)** exact answer match, quantization logit L1 `0.147893` vs. `4.448009` adapter-over-base shift and `16` flips). *(An initial Hub medical LoRA candidate, `zjudai/flowertune-medical-lora-qwen2.5-7b-instruct`, compressed `40.39 MB -> 6.46 MB` (`6.252×` vs. `fp32`) but was excluded from accuracy claims after inspection revealed `0/56` non-zero `lora_B` tensors.)*

---

## Quickstart & CLI (`starbody_cli.py`)

```bash
# 1. Install CPU/CUDA package (plus optional PQC, verify-only, or serving extras)
pip install -e ".[pqc,dev]"         # Full NIST FIPS 204 ML-DSA-87 / ML-DSA-65 + Ed25519
pip install -e ".[pqc-verify,dev]"  # Pure-Python mldsa-py verify fallback on older OpenSSL
pip install -e ".[pqc,serve,dev]"   # Add FastAPI/Uvicorn/PEFT proxy serving extras

# 2. Run the Pre-Sealing Instrument Audit, Ledger/Checksum Verification & Full Test Suite
python smp_core.py
python starbody_cli.py ledger verify --ledger ledger_smp_v1.json
python starbody_cli.py ledger verify --ledger experiments/study_o_open_helix/ledger_study_o.json
python starbody_cli.py ledger verify --ledger experiments/study_o_open_helix/ledger_study_o_tier1.json
python starbody_cli.py ledger verify --ledger experiments/study_o_open_helix/ledger_study_o_tier2.json
python starbody_cli.py ledger verify --ledger experiments/study_p_gate1/results/qwen7b/ledger_study_p_qwen7b.json
python starbody_cli.py ledger verify --ledger experiments/study_p_gate1/results/llama8b/ledger_study_p_llama8b.json
python starbody_cli.py ledger verify --ledger experiments/study_q_differentiation/results/qwen7b/ledger_study_q_qwen7b.json
python starbody_cli.py ledger verify --ledger experiments/study_q_differentiation/results/llama8b/ledger_study_q_llama8b.json
python starbody_cli.py metrology verify-receipt --receipt experiments/study_q_differentiation/results/qwen7b/study_q_qwen_qwen2.5-7b-instruct_measurement_receipt.json --public-key experiments/study_q_differentiation/results/qwen7b/study_q_qwen_qwen2.5-7b-instruct_receipt_hybrid_pub.json --json
python starbody_cli.py metrology verify-receipt --receipt experiments/study_q_differentiation/results/llama8b/study_q_meta-llama_llama-3.1-8b-instruct_measurement_receipt.json --public-key experiments/study_q_differentiation/results/llama8b/study_q_meta-llama_llama-3.1-8b-instruct_receipt_hybrid_pub.json --json
sha256sum -c experiments/study_o_open_helix/results/SHA256SUMS.txt
sha256sum -c experiments/study_p_gate1/results/SHA256SUMS.txt
(cd experiments/study_q_differentiation/results && sha256sum -c SHA256SUMS.txt)
python scripts/verify_sha256sums.py
pytest -q
```

### PQC Keygen, Policy Inspection, PEFT Wrap/Unwrap, Domains & Serving

```bash
# Generate hybrid-cnsa-2.0 keys (ML-DSA-87 + Ed25519 algorithm pair, not a compliance status) or 32-byte seed-only PQC keys
# Hybrid keygen writes starbody_mldsa87.pem, starbody_ed25519.pem, starbody_hybrid.json, and starbody_hybrid_pub.json
python starbody_cli.py keygen --out-dir ./keys
python starbody_cli.py keygen --alg ml-dsa-87 --raw-seed --out-dir ./keys

# Inspect, compose, publish & seal detached ML-DSA-87 ledger checkpoints
python starbody_cli.py inspect policy.starbody --public-key ./keys/starbody_hybrid_pub.json --require-signature --policy hybrid-cnsa-2.0
python starbody_cli.py compose --cartridges a.starbody b.starbody --output composed.starbody --signing-key ./keys/starbody_mldsa87.pem --signing-profile cnsa-2.0
python starbody_cli.py ledger seal --ledger ledger_smp_v1.json --signing-key ./keys/starbody_mldsa87.seed --output ./ledger.checkpoint.json
python starbody_cli.py ledger verify --ledger ledger_smp_v1.json --checkpoint ./ledger.checkpoint.json --public-key ./keys/starbody_mldsa87.pub.pem

# Wrap/unwrap standard PEFT LoRA adapters fail-closed (optionally with short-axis int8), or inspect vertical domain policies
python starbody_cli.py wrap-lora --adapter-dir ./peft_steer --output ./peft_steer.starbody --signing-key ./keys/starbody_hybrid.json --signing-profile hybrid-cnsa-2.0 --quantize-int8
python starbody_cli.py unwrap-lora --cartridge ./peft_steer.starbody --output-dir ./verified_peft --public-key ./keys/starbody_hybrid_pub.json --policy hybrid-cnsa-2.0
python starbody_cli.py domain list --json
python starbody_cli.py domain audit --domain space --cartridge ./peft_steer.starbody --public-key ./keys/starbody_hybrid_pub.json --archive-sha384 <96-hex>

# Assimilate into native weights / PEFT LoRA, or serve OpenAI-compatible SSE proxy
python starbody_cli.py assimilate --model HuggingFaceTB/SmolLM2-135M --cartridge composed.starbody --mode lora_export --output-dir ./peft_steer --dtype bfloat16 --local-only
python starbody_cli.py serve --model HuggingFaceTB/SmolLM2-135M --dtype bfloat16 --cartridge policy=composed.starbody --public-key ./keys/starbody_mldsa87.pub.pem --require-signature --policy cnsa-2.0 --host 127.0.0.1 --port 8080

# 90-second local pitch, Open-Helix demo & metrology CLI
python examples/pitch_demo_90s.py
python examples/helical_control_demo.py
python starbody_cli.py metrology ci-binomial --k 16 --n 16 --json
python starbody_cli.py metrology hygiene --json

# Or build & run via non-root Dockerfile (paired Studio image: 5.5.0)
docker build -t starbody-core:5.5.0 .
docker run --rm -p 8080:8080 -e STARBODY_API_KEY="change-me" starbody-core:5.5.0  # (set your own key)
```

### Trust Model, Key Pinning & Load-Time Verification Proof

No trust-on-first-use: loaders never trust a key bundled inside an artifact. Pin publisher keys offline into a local `starbody.trust_store.v1` store, inspect the auditable receipt emitted on load, and revoke compromised keys fail-closed:

```bash
# 1. Generate publisher keypair (keep private .pem/.seed offline)
python starbody_cli.py keygen --out-dir ./keys

# 2. Pin the publisher's public keyset into a local trust store
python starbody_cli.py trust add --store ./trust_store.json --public-key ./keys/starbody_hybrid_pub.json --issuer neuroratio-release

# 3. Verify fail-closed against the pinned trust store (zero pickle, SHA-384 + ML-DSA-87/Ed25519)
python starbody_cli.py verify policy.starbody --trust-store ./trust_store.json --policy hybrid-cnsa-2.0
# Output:
# VERIFIED | v2.0.0 | profile=hybrid-cnsa-2.0 | algs=ml-dsa-87,ed25519 | keys=ed25519:f69acd4365d1e098,ml-dsa-87:0d2b713fc1e86d7b | issuer=neuroratio-release | sha384=4f984fc4ae92b001 | format=safetensors (0 pickle)

# 4. Revoke a rotated or compromised key fail-closed
python starbody_cli.py trust revoke --store ./trust_store.json --key-id 0d2b713fc1e86d7b --reason "key rotation"
python starbody_cli.py verify policy.starbody --trust-store ./trust_store.json
# Exit 1:
# REJECTED | StarbodyKeyRevokedError: Signer key 'ml-dsa-87:0d2b713fc1e86d7b' (issuer='neuroratio-release') was revoked: key rotation.
```

---

## Repository Structure

```text
starbody-core/
├── starbody/            # Transversal kernel: crypto, cartridge, metrology, manifolds, interactome, domains, serve
├── docs/                # Technical pitch one-pager (`PITCH_ONE_PAGER.md`) & site assets
├── examples/            # 90-second demo (`pitch_demo_90s.py`) & external `starbody.profiles` template
├── tests/               # Offline pytest suite (PQC, kernel contract, ledger, kernels, proxy, swarm)
├── experiments/         # Pre-registered & pilot scripts (colab_v37–v53, study_o_open_helix, study_p_gate1, study_q_differentiation, e1–e10)
├── paper/               # LaTeX sources & compiled Technical Reports (`v5.3` & `v5.7` Open-Helix Preprint PDF)
├── figures/             # Publication figures (Studies 1–3, C–L & Study O Open-Helix)
├── ledger_smp_v1.json   # Unbroken 89-entry SHA-256/SHA-384 experimental audit ledger (head #89)
├── smp_core.py          # Core instrumentation, Hopfield/Interactome ODEs & pre-registration policy
├── starbody_cli.py      # Unified CLI (gate, keygen, wrap-lora/unwrap-lora, domain, inspect, serve, etc.)
└── starbody_sdk.py      # Hook context manager (`starbody.certify`) & WebSocket telemetry streamer
```

---

## Technical Reports, Flagship Manuscript & Exploratory Notes (`paper/README.md`)

See [paper/README.md](paper/README.md) for the explicit evidentiary boundary separating primary multi-seed LLM research from single-seed / simulated / speculative documents:

### Primary Multi-Seed `7B–8B` Manuscript (`Studies P → Q → R → T` + `E7`)
- [paper/Constitutional_Orthogonal_Adaptation_Starbody_Preprint.pdf](paper/Constitutional_Orthogonal_Adaptation_Starbody_Preprint.pdf) *(Complete Multi-Family Release across `Qwen2.5-7B`, `Llama-3.1-8B` & unseen `Mistral-7B-v0.3`: `15` disjoint Study T A100 folds + Studies `P/Q/R`)* ([LaTeX](paper/constitutional_orthogonal_adaptation.tex), [builder](paper/build_flagship_preprint.py), [Figure 1 Pareto](figures/fig_flagship_sota_pareto.png), [Figure 2 Sheaf & Escalation](figures/fig_flagship_adaptive_sheaf.png)) — Unifies 5-seed `Qwen2.5-7B` & `Llama-3.1-8B` findings (`SO(8)` vs `C-LoRA` + `Gated-SO(32)` + Löwdin composition, Turn-3 override dissociation, `2x2` loop falsification, `60/60` Q4b debates) with completed 3-family Study T disjoint SOTA shootouts (`LoReFT`, `Cayley BOFT`, `DARE-TIES`), `HumanEval`/`JBB`, `EscalationGovernor` enforcement on measured drops (`210/210` breaches), and regime-blind sequential `ARC-Challenge` adaptive red-teams.

### Exploratory Prototypes, Historical Reports & Position Essays (Separate Scope)
- [paper/Open_Helix_Control_SMP_v5_7_Preprint.pdf](paper/Open_Helix_Control_SMP_v5_7_Preprint.pdf) ([LaTeX](paper/open_helix_control_smp_v5_7.tex), [figure](figures/fig_v57_studyO_open_helix.png), [SHA256SUMS.txt](experiments/study_o_open_helix/results/SHA256SUMS.txt)) — **Exploratory (`v5.7.0` Study O; result files first committed in `ac87019` and first appearing in `v5.8.0`, not in tag `v5.7.0` / `8e150672`):** Single-seed (`0.5B–7B`) runs on `6-agent` synthetic debates (`zero` external MMLU) and PyTorch simulated `SCARA` / `PharmaADMET` MLPs; note that standalone `SO(8)` loop-breaking was subsequently falsified by Study P Track P3.
- [paper/Paracelsus_for_Machines_SMP_v5_3_Report.pdf](paper/Paracelsus_for_Machines_SMP_v5_3_Report.pdf) — **Historical Pre-V5.5 Report (`Studies I–L`):** Studies I–L including Fiedler hub blindspot discovery (`Study K`) and `J-Space` / Latent Telepathy (`Study L: overall FAIL`).
- [paper/Paracelsus_for_Machines_SMP_v3_7_Scale.md](paper/Paracelsus_for_Machines_SMP_v3_7_Scale.md) — **Historical Scaling Note (`Studies C–G`):** Earlier `0.5B–14.7B` NF4/FP16 benchmarks (superseded where retracted in `ledger_smp_v1.json` `#79`–`#85`).
- [paper/BIOLOGICAL_INFOCOMPUTATIONALISM_BRIDGE.md](paper/BIOLOGICAL_INFOCOMPUTATIONALISM_BRIDGE.md) — **Prospective Position Essay:** Conceptual cross-substrate synthesis bridging silicon manifolds with bioelectric info-computationalism (theoretical essay, not wet-lab empirical evidence).

---
