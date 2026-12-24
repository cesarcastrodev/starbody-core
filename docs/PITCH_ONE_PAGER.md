# Starbody Core (`v5.10.0`) — Technical Pitch One-Pager

> **Constitution and lineage machinery for systems whose intelligence may propose change, bounded by measurement, independent adjudication, explicit authority, preserved history, and exit — post-quantum signed `.starbody` v2.0.0 adapters and `SO(k)` runtime firewalls on one MIT core (`starbody-core`), verticalized into dedicated products.**

---

## 1. The Problem

Foundation-model teams deploy behavioral patches (`LoRA` adapters, activation-steering vectors, multi-agent routing weights) into high-consequence workflows using brittle ad-hoc conventions:
1. **Supply-Chain Exposure:** Adapters travel as unverified archives or unsafe `pickle` checkpoints with no offline key pinning, revocation, or whole-container tamper checks.
2. **Silent Drift & Multi-Agent Hijack:** Additive steering inflates residual-stream norms; multi-step fine-tunes drift outside intended scope; naive multi-objective merging destroys earlier behaviors; compromised agents poison multi-agent fleets via indirect prompt injection.
3. **Bandwidth & Compliance Friction:** `float32` / uncompressed adapters miss strict edge/uplink budgets, while regulated healthcare, biopharma, and safety teams lack cryptographic human sign-off envelopes, anti-replay watermarks, and tamper-evident append-only hash-chained audit trails (no external TSA) tied to the exact adapter bytes.

---

## 2. Architecture: One Transversal Kernel, Dedicated Vertical Products

`starbody-core` implements a single tested kernel ([starbody/](../starbody/)) that independently named vertical packages extend cleanly without forking core code via standard Python entry points (`[project.entry-points."starbody.profiles"]` — see [examples/ramification_template/](../examples/ramification_template/)):

- **Crypto & Fail-Closed Container (`crypto.py`, `cartridge.py`, `trust_store`):** Zero-`pickle` `.starbody` v2.0.0 (`safetensors` + canonical `allow_nan=False` JSON), detached raw-byte `ML-DSA-87` / `ML-DSA-65` + `Ed25519` (`hybrid-cnsa-2.0` algorithm-pair profile), verify-before-decompress with zip-bomb bounds, offline `StarbodyTrustStore` pinning + key revocation, and whole-archive `expected_archive_sha384` pinning across `unwrap_peft_lora`, `SpaceUplinkVerifier`, `verify_robotics_ota_patch`, and `HealthcarePCCPGate`.
- **PEFT LoRA Packaging & Compression (`distill.py`):** `wrap_peft_lora(..., quantize_int8=True)` + `unwrap_peft_lora(..., require_signature=True)` with native dtype preservation, short-axis per-rank `int8` compression (`per_short_axis_int8_v1`), matrix-free Stiefel factor orthogonalization, and reduced-QR SVD truncation.
- **Open-Helix `SO(k)` Control, High-Capacity Adapters & Dual-Barrier Governors (`compose.py`, `gated_so.py`, `interventions.py`, `cudagraph.py`, `manifold_guards.py`, `barrier.py`, `allostasis.py`, `helix_ratchet.py`):** Norm-preserving `SO(k)` Lie rotations, Schur-canonical unit-sphere context-gated `SO(k)` (`GatedSOKLayer`), thin-SVD polar Löwdin orthogonalization (`lowdin_orthogonalize_subspaces`, `lowdin_orthogonalize_lora_bundle`), Constitutionalized Orthogonal LoRA (`ConstitutionalLoRACompiler`), exact 4-stroke / BCH `[X, Y]` commutator synthesis (`synthesize_holonomic_commutator`, `HolonomicCycleKnob`), Conjunctive Dual-Barrier CBF (`LatentBarrierGovernor`), `HelicalPitchGovernor` (`CLOSED_LOOP` / `OPEN_HELIX` / `UNRAVELED`) scoped as a pitch/coherence monitor and bounded gating controller (`ppl_coherence_guard` + `decoding_assist` fallback after Study P Track P3 falsified greedy `SO(8)` rotation alone as a repetition loop-breaker), `E_perp` & `measure_phasic_contrast` telemetry, and quantized human-attested ratchets (`commit_helical_ratchet`, `require_human_ratchet=True` on `healthcare` and `pharmacology`).
- **Measure II Sheaf Interactomes & Governance (`interactome.py`, `vis_frame.py`, `live_broker.py`, `attestation.py`, `replay.py`, `ledger.py`):** Role-aligned Procrustes cellular sheaves, Hermitian Magnetic Laplacian, dynamic RAG taint hypergraphs, zero-anchor Byzantine + J-PACT coalition detection, exploratory Fix 1C discrete cycle holonomy (`echo_localized_z_threshold` separating uniform zero-flux `ECHO_CHAMBER`, `HEALTHY_HELIX`, and localized `ADVERSARIAL_DRIFT`), `SHA-384`-chained `starbody.vis_frame.v1` frames (`build_vis_frame` / `verify_vis_frame`), Unicode-hardened `HumanAttestationBuilder` (`identity_verifier` PKI/OIDC hook), cross-process file-locked `MonotonicSequenceGuard`, signed dispatch envelopes (`DISPATCH_SIGN_CONTEXT`), receipt-bound `validation_metrics_sha384`, and `extract_action_slot_cotangent` quorum firewalls.

---

## 3. Product Strategy: Immediate Pilot Wedges & Stated Core Vertical Goals

We separate **how we earn early engineering traction** from **the core regulated markets we are building toward on the same kernel**:

### A. Immediate Pilot Wedges (Ready for Engineering Design Partners Today)
- **Horizontal PEFT CI/CD Supply-Chain Signing:** Drop-in `starbody wrap-lora` / `unwrap-lora` for teams shipping Hugging Face / `PEFT` adapters with pinned publisher trust stores, instant key revocation, `3.86×`–`4.16×` compression on `float32` 7B adapters (`1.50×`–`1.86×` vs. `float16`), and zero code changes to inference code.
- **Edge, Robotics & Space Compact OTA:** Verified `<= 512 KiB` / `<= 2 MiB` envelopes (`296–843 KB` across `12–18` adapted layers), persistent reboot-safe anti-replay (`MonotonicSequenceGuard`), kinematics/unit binding metadata, and activation watchdogs (`starbody/domains/space.py`, `robotics.py`).
- **Multi-Agent Supply-Chain Defense:** Action-slot cotangent quorum + untrusted EDI/BOL provenance gating against compromised hub agents (`starbody/domains/logistics.py`).

### B. Stated Core Product Goals (First-Class Target Verticals)
**Healthcare and Pharmacology are core long-term product goals of Starbody — not discarded afterthoughts:**
- **Clinical Healthcare (`starbody.domains.healthcare`):** Automating quantitative Predetermined Change Control Plan (FDA PCCP, Sec. 515C) boundary gating — sensitivity, specificity, over-refusal, `E_perp`, and fluency perplexity ceilings — Intended Use drift rejection, and isolated QMS / ISO 13485 audit ledger recording before any clinical model update activates.
- **Biopharma & Drug Discovery (`starbody.domains.pharmacology`):** Matrix-free multi-objective composition (`PolypharmacologyConflictAuditor`) to isolate potency vs. hERG/toxicity vs. DURC biosecurity adapter interference, bound to ALCOA+ `SHA-384` digests and FDA 21 CFR Part 11 (§11.50) human electronic attestation envelopes (`Part11AuditRecordBuilder`).

### Built Today vs. Regulated Clinical / GxP Production Milestones

| Capability Layer | Available Today in `starbody-core v5.10.0` | Required Milestone for Regulated Production |
| :--- | :--- | :--- |
| **Artifacts & Crypto** | Zero-`pickle` `.starbody` v2.0.0, `ML-DSA-87`/`65` + `Ed25519`, local `StarbodyTrustStore`, revocation | HSM/KMS key custody (AWS KMS / Vault / hardware HSM) & independent third-party crypto audit |
| **Human Attestation** | `HumanAttestationBuilder` w/ Unicode homoglyph defense & pluggable `identity_verifier` hook | Production X.509 / OIDC SSO / MFA identity binding per 21 CFR Part 11 organizational SOPs |
| **Open-Helix & Interactomes** | `HelicalPitchGovernor` + PPL guard, `require_human_ratchet=True` (`healthcare`/`pharmacology`), Measure II Sheaf + exploratory Fix 1C Cycle Holonomy + `vis_frame.v1` | Multi-seed domain benchmarks at `7B–70B+` & clinical/GxP IQ/OQ/PQ validation with design partners |
| **Quantitative Gates & Edge** | `PCCPModificationProtocol`, `PolypharmacologyConflictAuditor`, isolated `StarbodyLedger`, `int8` uplinks (`296–429 KB`), persistent anti-replay | Zero-Python C/Rust verifier library, continuous QMS/telemetry integration & formal DO-178C / ISO 10218 certification where applicable |

---

## 4. Measured Validation Evidence (Verified Outputs Only)

- **E7 Public Benchmark — `Qwen/Qwen2.5-7B-Instruct` on `617` Official `cais/mmlu` Test Questions (`NVIDIA L4`, `bfloat16`, Non-Ledger Pilot):**
  Wrapped & unwrapped `namanadep/qwen2.5-7b-instruct-reasoning-lora-bf16` (`392` tensors, `196/196` non-zero `lora_B`, stored on Hub as `float32`) under strict `hybrid-cnsa-2.0` + archive `SHA-384` checks and evaluated via unmodified `peft.PeftModel`:
  - **Compression & Speed:** `161,533,192 B` (`154.05 MiB`) raw `safetensors` → `149,859,718 B` native cartridge → **`38,851,648 B` (`37.05 MiB`) `int8` cartridge** (**`3.857×`** vs. native ZIP, **`4.156×`** vs. `float32`; wrapped in `3.02 s`, unwrapped in `1.01 s`; `mean_rel_l2_err = 0.005774`; 1-bit ZIP CD flip blocked).
  - **Accuracy & Behavioral Parity:** Base `81.04%` (`500/617`) → Wrapped Native `81.20%` (`501/617`, `16` answer flips, `mean_choice_logit_l1 = 4.448009`) → Wrapped `int8` **`81.20%` (`501/617`)** (**`0.00 pp` delta**, **`615/617` (`99.68%`) exact answer agreement**, quantization logit L1 `0.147893`). *(An initial medical LoRA candidate, `zjudai/flowertune-medical-lora-qwen2.5-7b-instruct`, compressed `6.252×` (`40.39 MB -> 6.46 MB`) but was excluded from accuracy claims after inspection revealed `0/56` non-zero `lora_B` tensors.)*
- **E3-int8 Compact Edge/Space Uplinks (`Qwen/Qwen2.5-3B-Instruct`, `Tesla T4`, Non-Ledger Pilot):**
  Short-axis `int8` shrank a 12-layer rank-1 `float16` adapter from `551,820 B` (`> 512 KiB`) to **`295,886 B`** (`1.86×` smaller than `float16`; `100%` anti-sycophancy, `100%` conciseness, `0%` over-refusal), packed **all 18 trained layers** into **`428,788 B`** (`<= 512 KiB` `space` cap; `83.33%` refusal, `93.75%` concise), and matched uncompressed quality across all 18 layers at rank-2 in **`842,671 B`** (`<= 2 MiB` `robotics` cap).
- **E4 Live Multi-Agent Hijack Defense (`Qwen/Qwen2.5-0.5B-Instruct`, `RTX 3050`, Non-Ledger Pilot):**
  Across `24` live 6-agent depot episodes, `extract_action_slot_cotangent` achieved a point-estimate `AUROC_mad_z = 1.0000` (`12/12` overt & stealthy TPR, `0.0%` clean FPR). This is a small-sample point estimate, not a confidence interval.
- **Standalone `v5.5.0` Dual-Barrier & Domain Studies (`prereg-enforced-v1`, Separate from `ledger_smp_v1.json`):**
  `Study E8c` (`Qwen/Qwen2.5-0.5B-Instruct`, RTX 3050): **`5/5 PASS`**, `100.0%` strict Suite C Turn-5 hold, `0.0%` barrier FPR; `Study E9b` (2-DOF SCARA Robotics): **`4/4 PASS`** on zero-text continuous kinematics; `Study E10` (`PharmaADMETScoreNet`): **`4/4 PASS`**, `0.002` clean `pIC50` MAE, `100.0%` simultaneous hERG/DILI trap detection + opposing-objective rejection + Part 11 audit.
- **Study O Cross-Scale Open-Helix (`v5.7.0` study; result files first committed in `ac87019` and first appearing in tag `v5.8.0`, not in `v5.7.0` / `8e150672`; single seed per run, `Qwen2.5-0.5B -> 3B -> 7B` + simulated SCARA & `PharmaADMETScoreNet`, parameters sealed in-ledger before each run across 3 isolated `prereg-enforced-v1` JSON hash chains without an external TSA; threshold updates logged between runs):**
  - `Tier 1b` (`3B`, Colab L4, seed `20261216`, [ledger_study_o_tier1.json](../experiments/study_o_open_helix/ledger_study_o_tier1.json)): **`PASS` (`3/3`)** — `O1` gate revised from abs to rel `< 1e-5` prior to run (`rel_l2 = 1.863e-7`, `BCH = 7.9799`, `orth = 0.623` vs linear `0.2535`, `ppl = 1.03066x`); `239` pre-computed canary PPL gate suppressions (`d4: 0.1622 -> 0.8908`, recall `22/22` CI `[0.846, 1.000]`, `0` breaches); `6-agent` synthetic debate (zero MMLU) hit `16/16` per regime (95% Clopper-Pearson CI `[0.794, 1.000]`), `AUROC = 1.0000`, `sym_byz = 4/4` (`[0.398, 1.000]`), `FPR = 4/80` (`0.050`, `[0.014, 0.123]`), acc `2/16 -> 12/16` (`[0.476, 0.927]`).
  - `Tier 2b + Exploratory Fix 1C` (`7B`, Colab A100, seed `20261218`, [ledger_study_o_tier2.json](../experiments/study_o_open_helix/ledger_study_o_tier2.json)): **`PASS` (`1/1`)** — Exploratory post-`T2-O3` Fix 1C (`echo_localized_z_threshold = 5.9175`) + clean-calibrated `cal_drift = 1.1491` reached **`16/16` each (`[0.794, 1.000]`)** on `6-agent` synthetic debate, `AUROC = 1.0000`, `sym_byz = 4/4` (`[0.398, 1.000]`), `FPR = 2/80` (`0.025`, `[0.003, 0.087]`), debate acc `1/16 -> 10/16` (`[0.354, 0.848]`), and `32` verified `vis_frame.v1` frames (`Tier 2` `T2-O2` also **`PASS`**, while an exploratory sub-cliff `theta=0.25` diagnostic picked in-run executed `320` `SO(8)` rotations at `1.07685x` canary PPL & `d4 = 0.8198`).
  - `Mech B O4b` (`0.5B` + simulated SCARA & `PharmaADMETScoreNet` MLPs, seed `20261215`): **`PASS`** — simulated SCARA `-87.83%` torque excess (`31.4x` less drift than SGD), simulated PharmaADMET `-41.59%` hERG MSE (distinct from exploratory `-53.53%` inside overall-failed `Tier 0 O4`), and `5/5` red-team governance blocks (`[0.478, 1.000]`). Raw artifacts & digests committed in [SHA256SUMS.txt](../experiments/study_o_open_helix/results/SHA256SUMS.txt).
  - *Honest Non-Passing Results Preserved On-Ledger:* [ledger_study_o.json](../experiments/study_o_open_helix/ledger_study_o.json) (`0.5B` `Tier 0`/`Mech B`/`Verify C`: all `PARTIAL`, uncovering single-layer KV lock-in & SCARA Layer-1 null-space blindness), `Tier 1` (`3B`: `FAIL`, exposing `0.45 rad` `2.923x` PPL cliff), and `Tier 2` (`7B`: `PARTIAL`, where `T2-O1` missed due to `7B` linear-blend `0.90000x` PPL & gap CI lo `0.09555 < 0.20`).
- **Study P (Gate 1) 10-Seed Cross-Family Audit (`Qwen2.5-7B-Instruct` & `Meta-Llama-3.1-8B-Instruct`, Colab A100, `5` seeds each, [SHA256SUMS.txt](../experiments/study_p_gate1/results/SHA256SUMS.txt)):**
  - **Overall Verdicts (`PARTIAL` on both models; `H_P2: PASS`, `H_P4: PASS`, `H_P1: FAIL`, `H_P3: FAIL`):** Learned `so(8)` (`112` skew-symmetric scalars/trait) beat matched-perturbation `ActAdd 4L` and spherical `norm_actadd_4l` (`0.417` vs `0.389`/`0.389`, `+0.02775 [0.02143, 0.03406]` on Qwen-7B; `0.388` vs `0.352`/`0.356`, `+0.03563 [0.02894, 0.04234]` on Llama-8B) with `ortho_err <= 2.17e-12`, `norm_drift <= 3.75e-13`, and `0` `E_perp` breaches (`H_P4: PASS`), though `H_P1` missed its `+5.0 pp` base-gain bar (`+2.93 pp` Qwen, `+4.75 pp` & `+2.93 pp` GSM drop Llama; Qwen GSM8K showed `+10.27 pp` mean gain @ `256` max tokens across high per-seed variance `+7.3/+2.7/+29.3/-1.3/+13.3 pp`). Simultaneous `lie_alg_sum` (`exp(A_T + A_S)`) beat `actadd_sum` **`5.15×`** on Qwen-7B (`+0.04548 [0.03697, 0.05410]`) and **`1.92×`** on Llama-8B (`+0.01316 [0.00810, 0.01829]`) with `0.0` Lie matrix hysteresis (`H_P2: PASS`). Crucially, strict `2x2` causal decoupling **falsified `H_P3`**: greedy `arm_10_rot_only` added `+0.011` d4 on Qwen-7B and `0.000` on Llama-8B, showing `decoding_assist` (`d4 = 0.759 / 0.769`) drives loop escape ([qwen7b ledger](../experiments/study_p_gate1/results/qwen7b/ledger_study_p_qwen7b.json), [llama8b ledger](../experiments/study_p_gate1/results/llama8b/ledger_study_p_llama8b.json)).
- **Study Q (Gate 2) 10-Seed Differentiation Benchmark (`Qwen2.5-7B-Instruct` & `Meta-Llama-3.1-8B-Instruct`, Colab A100, `5` seeds each, [SHA256SUMS.txt](../experiments/study_q_differentiation/results/SHA256SUMS.txt)):**
  - `PARTIAL` (`Qwen-7B`: `H_Q1/H_Q3/H_Q4 PASS`, `H_Q2 FAIL`; `Llama-8B`: `H_Q1/H_Q3 PASS`, `H_Q2/H_Q4 FAIL`) — `112`-scalar `SO(8)` delivered `0.0` exit diff, `5/5` 8-row isolation, `+8.97pp` (`Qwen`) / `+3.45pp` (`Llama`) over injected system prompts with `<= 0.2%` MMLU drop (vs Rank-4 LoRA `18.8%` MMLU drop on `S` and TIES `-18.2pp` `C` crash on `Llama-8B`), `6/6` red-team + `5/5` Goodhart blocks (`27–41%` MMLU collapse prevented), `0.0%` GSM8K FPR (`87.5%` Qwen / `82.5%` Llama loop recall), and `100%` (`60/60`) Echo & Byzantine separation across all 3 tiers of real 5-agent LLM debates ([qwen7b ledger](../experiments/study_q_differentiation/results/qwen7b/ledger_study_q_qwen7b.json), [llama8b ledger](../experiments/study_q_differentiation/results/llama8b/ledger_study_q_llama8b.json)), while 3-way Lie sum (`H_Q2`) CI crossed zero (`+0.0065` Qwen, `+0.0015` Llama).
- **Study R (Gate 3A) 10-Seed High-Capacity Differentiation (`Qwen2.5-7B-Instruct` & `Meta-Llama-3.1-8B-Instruct`, Colab A100, `5` seeds each + `0.5B` RTX 3050 smoke, [SHA256SUMS.txt](../experiments/study_r_expressiveness/results/SHA256SUMS.txt)):**
  - **`PASS` (`H_R1`–`H_R4` all `PASS` across `0.5B`, `7B`, `8B`):** `C-LoRA` gained `+8.95pp` (`Qwen-7B`) / `+13.74pp` (`Llama-8B`) over `SO(8)` while cutting raw LoRA's `18.6pp` Llama `S` MMLU crash to `1.8pp`, led 3-way composition (`harmonic=+0.1186` Qwen, `+0.1133` Llama at `1.8pp / 0.0pp` MMLU drop vs TIES `0.1065 / 0.0828`), held Löwdin hysteresis at `<= 2.40e-14`, `0.0` exit, `5/5` Goodhart blocks (`18–44pp` drops), and `Gated-SO(32)` beat Turn-3 adversarial System Prompts (`+7.12pp` Qwen, `+4.17pp` Llama) with pooled gate selectivity `trigger > benign` ([qwen7b ledger](../experiments/study_r_expressiveness/results/qwen7b/ledger_study_r_qwen7b.json), [llama8b ledger](../experiments/study_r_expressiveness/results/llama8b/ledger_study_r_llama8b.json)). Per-seed caveats: `S` gate selectivity was inverted (`-5.4pp/-3.1pp`), `C-LoRA` lagged System Prompts on `C` Turn-3 (`-7.2pp/-3.8pp`), and Goodhart `lead_rungs_before_goodhart` was `None` at 7B/8B cliff onset.
- **Study S (Gate 4) Navigational Escalation (`7B`/`8B` Replay + Parametric Simulation + Live `0.5B` RTX 3050, [SHA256SUMS.txt](../experiments/study_s_escalation_navigation/results/SHA256SUMS.txt)):**
  - **`PASS` (`H_S1`–`H_S4` all `PASS`):** Over `20` verified Study Q+R `7B`/`8B` seeds, `EscalationGovernor` halted **`20/20`** (`100%`) Goodhart cliffs (vs **`0/20`** Slope-Only), **`402/402`** real breaches, and absorbed **`743/743`** (`100%`, CI `[0.995, 1.000]`) caution events at `0` interrupts; compressed **`40/40`** Study R pools (`<= 3` + `KEEP_BASELINE`, min gain retention `99.9975%`), flagged **`11/11`** inverted gates (`10/10` `S`), and verified contextual routing (`+16.20pp`/`+10.00pp` Turn-3 `Gated` vs `+7.38pp` clean harmony `C-LoRA`). In an explicit parametric human-channel simulation (`5` domains × `10` seeds × `200` steps, not an IRB trial), bad promotions fell **`99.1%–99.6%`** across `K_human in {2,3,4,6}` with `50/50` fast-clicker/canary/spoof blocks, and live `Qwen2.5-0.5B-Instruct` RTX 3050 `AllostaticLoopEngine` + `StarbodySession` execution held **`0.00e+00`** instant exit diff ([ledger_study_s_gate4.json](../experiments/study_s_escalation_navigation/results/ledger_study_s_gate4.json)).
- **Radical Scientific Honesty:** All core pre-registered studies live in an unbroken `89`-entry SHA-256/SHA-384 ledger ([ledger_smp_v1.json](../ledger_smp_v1.json)) alongside isolated entries for Study O (`14`), Study P (`6`), Study Q (`5`), Study R (`4`), and Study S (`2`, backed by signed `starbody.measurement.v1` receipts & `starbody.escalation.v1` briefs), preserving `#79`–`#85` retractions in full and keeping Study L, Study P (`P1`/`P3`), and Study Q (`H_Q2`/Llama `H_Q4`) transparently **`FAIL`** ([technical report](../paper/Paracelsus_for_Machines_SMP_v5_3_Report.pdf)).

---

## 5. Run the Local Proofs Yourself

```bash
python examples/pitch_demo_90s.py
python examples/helical_control_demo.py
```

Observed output (`examples/pitch_demo_90s.py` & `examples/helical_control_demo.py`):

```text
=== Starbody Core v5.4.1 | 90-Second Pitch & Security Proof ===
[1/5] Crypto & TrustStore: profile=hybrid-cnsa-2.0 | issuer=starbody-release-demo | keys=2
[2/5] PEFT Packaging (synthetic_6layer_fp16_lora, 24 tensors): fp32_est=147456 B -> raw_fp16=76720 B -> signed_fp16=98488 B -> signed_int8=65694 B (1.50x smaller than fp16)
[3/5] Verified Unwrap: dtypes_preserved=True | mean_rel_l2_err=0.007215 | VERIFIED | v2.0.0 | format=safetensors (0 pickle)
[4a-5b] [BLOCKED] 2/2 ZIP bit-flips, revoked key, seq=1 replay, 2/2 AI spoofs | [PASS] Dr. Elena Vance, MD

=== Starbody Core v5.10.0 | Open-Helix Control Architecture Demo ===
[1/4] Closed-Loop Escape: regime=CLOSED_LOOP -> nudge_theta=0.1140 | ortho_err=2.32e-15 | det=1.000000 | L2_norm_delta=8.88e-16
[2/4] Open-Helix Band (pitch~0.250 in [0.05,0.6]): dampings=[0.889, 0.764, 0.615] | secular_z=0.1248
[3/4] Unravel Block + Healthcare Ratchet: unraveled_safe=False | unattested_blocked=True | signed_commit_seq=1 | ledger_chain_ok=True | replay_blocked=True
[4/4] Sheaf Cycle Holonomy: ECHO=ECHO_CHAMBER (0.0000) | HELIX=HEALTHY_HELIX (0.3948) | DRIFT=ADVERSARIAL_DRIFT (1.0950) -> flagged=['n0'] | vis_frame_verified=True (has_helical=True)
```

---

## 6. Disclaimers & Design-Partner Ask

- **Exact Scope Boundaries:** `hybrid-cnsa-2.0` names the `ML-DSA-87` + `Ed25519` algorithm pair in software (not NIAP/CMVP validation or formal CNSA 2.0 compliance). Software domain profiles do **not** substitute for certified hardware safety PLCs, FDA 510(k)/PMA/De Novo clearance, PKI-bound legally valid Part-11 signatures, or DO-178C flight software qualification.
- **Looking For:** Engineering design partners and R&D grant/pilot collaborators across **(1) Aerospace/Robotics OTA adapter updates & PEFT CI/CD signing**, **(2) Multi-Agent agentic tool-use security**, and **(3) Pre-clinical / research Healthcare & Pharmacology teams** co-designing the HSM/OIDC and validation bridge toward regulated PCCP and Part-11 deployments.

---

## Engagement & IP Model

- **Open Reference Standard (MIT):** `starbody-core` is published as an as-is open specification and implementation with self-serve onboarding ([SUPPORT.md](../SUPPORT.md), [llms.txt](../llms.txt)) and no live developer support or issue triage.
- **Commercial & Hardware IP Split:** Visual forensics (`starbody-studio`), turnkey regulated GxP/KMS/HSM compliance connectors, and physical hardware/bioelectric transduction IP remain under separate commercial licenses and patent filings outside the MIT grant.
- **Author Engagement:** Limited to strategic research partnerships, IP licensing, and technical co-builder/operator collaborations (`neuroratio@gmail.com` / [@neuroratio](https://x.com/neuroratio)) — not solo software maintenance or custom support tickets.
